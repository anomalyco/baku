// Frame-exact reference video for the Anim Studio picture-in-picture. Short
// reference clips (up to 360 frames) pre-decode sequentially once through
// AVAssetReader / VideoToolbox into a contiguous RGBA8 cache so 60 FPS lockstep
// playback and timeline scrubbing run in ~0.03 ms with zero GOP re-seeks.
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreGraphics/CoreGraphics.h>
#import <string.h>

@interface BakuRefVideo : NSObject
@property(nonatomic, strong) AVURLAsset *asset;
@property(nonatomic, strong) AVAssetTrack *track;
@property(nonatomic, strong) AVAssetImageGenerator *generator;
@property(nonatomic, assign) double fps;
@property(nonatomic, assign) uint32_t frameCount;
@property(nonatomic, assign) uint32_t cachedW;
@property(nonatomic, assign) uint32_t cachedH;
@property(nonatomic, assign) uint32_t cachedCount;
@property(nonatomic, assign) BOOL cacheAttempted;
@property(nonatomic, strong) NSMutableData *cache;
@end
@implementation BakuRefVideo
@end

static NSMutableDictionary<NSNumber *, BakuRefVideo *> *decoders(void) {
    static NSMutableDictionary *all;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ all = [NSMutableDictionary dictionary]; });
    return all;
}

static void populate_cache(BakuRefVideo *video, uint32_t w, uint32_t h) {
    video.cacheAttempted = YES;
    if (!video.asset || !video.track || video.frameCount == 0 || video.frameCount > 360) return;
    size_t stride = 4ull * w * h;
    if (stride == 0 || stride > (1ull << 24)) return;
    NSError *err = nil;
    AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:video.asset error:&err];
    if (!reader || err) return;
    NSDictionary *settings = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
        (id)kCVPixelBufferWidthKey: @(w),
        (id)kCVPixelBufferHeightKey: @(h),
    };
    AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:video.track outputSettings:settings];
    output.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:output]) return;
    [reader addOutput:output];
    if (![reader startReading]) return;

    NSMutableData *buf = [NSMutableData dataWithLength:stride * (size_t)video.frameCount];
    if (!buf) { [reader cancelReading]; return; }
    uint8_t *dstBase = (uint8_t *)buf.mutableBytes;
    uint32_t decoded = 0;
    while (decoded < video.frameCount) {
        CMSampleBufferRef sample = [output copyNextSampleBuffer];
        if (!sample) break;
        CVImageBufferRef pix = CMSampleBufferGetImageBuffer(sample);
        if (pix) {
            CVPixelBufferLockBaseAddress(pix, kCVPixelBufferLock_ReadOnly);
            size_t pw = CVPixelBufferGetWidth(pix);
            size_t ph = CVPixelBufferGetHeight(pix);
            size_t rowBytes = CVPixelBufferGetBytesPerRow(pix);
            const uint8_t *src = (const uint8_t *)CVPixelBufferGetBaseAddress(pix);
            if (src && pw == w && ph == h) {
                uint8_t *dst = dstBase + (size_t)decoded * stride;
                for (uint32_t y = 0; y < h; y++) {
                    const uint8_t *srow = src + (size_t)y * rowBytes;
                    uint8_t *drow = dst + (size_t)y * 4ull * w;
                    for (uint32_t x = 0; x < w; x++) {
                        drow[4 * x + 0] = srow[4 * x + 2];
                        drow[4 * x + 1] = srow[4 * x + 1];
                        drow[4 * x + 2] = srow[4 * x + 0];
                        drow[4 * x + 3] = 255;
                    }
                }
                decoded++;
            }
            CVPixelBufferUnlockBaseAddress(pix, kCVPixelBufferLock_ReadOnly);
        }
        CFRelease(sample);
    }
    if (decoded == 0) return;
    while (decoded < video.frameCount) {
        memcpy(dstBase + (size_t)decoded * stride, dstBase + (size_t)(decoded - 1) * stride, stride);
        decoded++;
    }
    video.cachedW = w;
    video.cachedH = h;
    video.cachedCount = decoded;
    video.cache = buf;
}

// info: width, height, fps * 1000, frame count. Returns 0 on failure.
uint64_t baku_ref_video_open(const uint8_t *path, size_t n, uint32_t *info, size_t count) {
    if (!path || !n || !info || count < 4) return 0;
    @autoreleasepool {
        NSString *file = [[NSString alloc] initWithBytes:path length:n encoding:NSUTF8StringEncoding];
        if (!file) return 0;
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:file]
            options:@{AVURLAssetPreferPreciseDurationAndTimingKey: @YES}];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block NSArray<AVAssetTrack *> *tracks = nil;
        [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *> *found, NSError *error) {
            tracks = found;
            dispatch_semaphore_signal(done);
        }];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) != 0) return 0;
        AVAssetTrack *track = tracks.firstObject;
        if (!track) return 0;
        CGSize size = CGSizeApplyAffineTransform(track.naturalSize, track.preferredTransform);
        double fps = track.nominalFrameRate > 0 ? track.nominalFrameRate : 24.0;
        double seconds = CMTimeGetSeconds(track.timeRange.duration);
        if (!(seconds > 0) || size.width == 0 || size.height == 0) return 0;
        uint32_t frames = (uint32_t)(seconds * fps + 0.5);
        AVAssetImageGenerator *generator = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        generator.appliesPreferredTrackTransform = YES;
        generator.requestedTimeToleranceBefore = CMTimeMake(1, (int32_t)(fps * 2.0 + 1.0));
        generator.requestedTimeToleranceAfter = CMTimeMake(1, (int32_t)(fps * 2.0 + 1.0));
        BakuRefVideo *video = [BakuRefVideo new];
        video.asset = asset;
        video.track = track;
        video.generator = generator;
        video.fps = fps;
        video.frameCount = frames;
        static uint64_t serial = 0;
        uint64_t handle = ++serial;
        decoders()[@(handle)] = video;
        info[0] = (uint32_t)fabs(size.width);
        info[1] = (uint32_t)fabs(size.height);
        info[2] = (uint32_t)(fps * 1000.0 + 0.5);
        info[3] = frames;
        return handle;
    }
}

// Scale the frame at `seconds` into a w x h opaque RGBA buffer. 1 on success.
int32_t baku_ref_video_frame(uint64_t handle, double seconds, uint8_t *out, size_t capacity, uint32_t w, uint32_t h) {
    size_t stride = 4ull * w * h;
    if (!out || !w || !h || capacity < stride) return 0;
    @autoreleasepool {
        BakuRefVideo *video = decoders()[@(handle)];
        if (!video) return 0;
        if (!video.cacheAttempted || (video.cache && (video.cachedW != w || video.cachedH != h))) {
            video.cache = nil;
            video.cachedCount = 0;
            populate_cache(video, w, h);
        }
        if (video.cache && video.cachedCount > 0 && video.cachedW == w && video.cachedH == h) {
            int64_t idx = (int64_t)llround(seconds * video.fps);
            if (idx < 0) idx = 0;
            if ((uint64_t)idx >= video.cachedCount) idx = (int64_t)video.cachedCount - 1;
            const uint8_t *src = (const uint8_t *)video.cache.bytes + (size_t)idx * stride;
            memcpy(out, src, stride);
            return 1;
        }
        NSError *error = nil;
        CGImageRef image = [video.generator copyCGImageAtTime:CMTimeMakeWithSeconds(seconds, 600000) actualTime:NULL error:&error];
        if (!image) return 0;
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef target = CGBitmapContextCreate(out, w, h, 8, 4ull * w, space,
            kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(space);
        if (target) {
            CGContextSetInterpolationQuality(target, kCGInterpolationMedium);
            CGContextDrawImage(target, CGRectMake(0, 0, w, h), image);
            CGContextRelease(target);
        }
        CGImageRelease(image);
        return target != NULL;
    }
}

void baku_ref_video_close(uint64_t handle) {
    @autoreleasepool { [decoders() removeObjectForKey:@(handle)]; }
}