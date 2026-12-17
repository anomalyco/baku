// Two independent opaque plates, with caller-owned storage. dispatch_apply
// joins both workers before returning; no Blood memory escapes this call.
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <dispatch/dispatch.h>

static bool decode(const uint8_t *bytes, size_t size, uint8_t *out, size_t capacity, uint32_t width) {
    if (!size || !width || !capacity) return false;
    CFDataRef data = CFDataCreateWithBytesNoCopy(NULL, bytes, size, kCFAllocatorNull);
    if (!data) return false;
    CGImageSourceRef source = CGImageSourceCreateWithData(data, NULL);
    CFRelease(data);
    if (!source) return false;
    CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, NULL);
    bool valid = image && CGImageSourceGetStatusAtIndex(source, 0) == kCGImageStatusComplete &&
        CGImageGetWidth(image) == width && CGImageGetHeight(image) == capacity / (4ull * width);
    CFRelease(source);
    if (!valid) {
        if (image) CGImageRelease(image);
        return false;
    }
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGRect bounds = CGRectMake(0, 0, width, CGImageGetHeight(image));
    CGContextRef target = CGBitmapContextCreate(out, width, CGImageGetHeight(image), 8, 4ull * width,
        space, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(space);
    if (target) {
        CGContextSetBlendMode(target, kCGBlendModeCopy);
        CGContextDrawImage(target, bounds, image);
        CGContextRelease(target);
    }
    CGImageRelease(image);
    return target != NULL;
}

uint32_t baku_decode_pair(const uint8_t *a, size_t an, uint8_t *ao, size_t ac, uint32_t aw,
                          const uint8_t *b, size_t bn, uint8_t *bo, size_t bc, uint32_t bw) {
    __block bool left = false, right = false;
    dispatch_apply(2, DISPATCH_APPLY_AUTO, ^(size_t i) {
        if (i == 0) left = decode(a, an, ao, ac, aw);
        else right = decode(b, bn, bo, bc, bw);
    });
    return left && right;
}
