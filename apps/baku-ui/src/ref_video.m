// Frame-exact reference video for the Anim Studio picture-in-picture. One
// AVAssetImageGenerator per file with zero tolerance either side, so frame N
// of the clip is the image at N/fps exactly; the caller owns the RGBA buffer.
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreGraphics/CoreGraphics.h>

@interface BakuRefVideo : NSObject
@property(nonatomic, strong) AVAssetImageGenerator *generator;
@end
@implementation BakuRefVideo
@end

static NSMutableDictionary<NSNumber *, BakuRefVideo *> *decoders(void) {
    static NSMutableDictionary *all;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ all = [NSMutableDictionary dictionary]; });
    return all;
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
        AVAssetImageGenerator *generator = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        generator.appliesPreferredTrackTransform = YES;
        generator.requestedTimeToleranceBefore = kCMTimeZero;
        generator.requestedTimeToleranceAfter = kCMTimeZero;
        BakuRefVideo *video = [BakuRefVideo new];
        video.generator = generator;
        static uint64_t serial = 0;
        uint64_t handle = ++serial;
        decoders()[@(handle)] = video;
        info[0] = (uint32_t)fabs(size.width);
        info[1] = (uint32_t)fabs(size.height);
        info[2] = (uint32_t)(fps * 1000.0 + 0.5);
        info[3] = (uint32_t)(seconds * fps + 0.5);
        return handle;
    }
}

// Scale the frame at `seconds` into a w x h opaque RGBA buffer. 1 on success.
int32_t baku_ref_video_frame(uint64_t handle, double seconds, uint8_t *out, size_t capacity, uint32_t w, uint32_t h) {
    if (!out || !w || !h || capacity < 4ull * w * h) return 0;
    @autoreleasepool {
        BakuRefVideo *video = decoders()[@(handle)];
        if (!video) return 0;
        NSError *error = nil;
        CGImageRef image = [video.generator copyCGImageAtTime:CMTimeMakeWithSeconds(seconds, 600000) actualTime:NULL error:&error];
        if (!image) return 0;
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef target = CGBitmapContextCreate(out, w, h, 8, 4ull * w, space,
            kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(space);
        if (target) {
            CGContextSetInterpolationQuality(target, kCGInterpolationHigh);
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