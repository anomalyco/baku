#include "bsg_reader.h"
#include "device/metal/device_impl.h"

#include <Metal/Metal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ba
{
// ba-fluid-gpu's Metal export waits on the producer shared event before
// publishing its descriptor. The parent sends the descriptor only once that
// wait succeeds, and keeps the allocation immutable until release.
std::shared_ptr<void> metal_buffer(ccl::Device *device, int fd, uint64_t bytes, uint64_t registry)
{
  @autoreleasepool {
    auto *metal = static_cast<ccl::MetalDevice *>(device);
    require(registry && metal->mtlDevice.registryID == registry, "wrong Metal device");
    struct stat st{};
    // Darwin shm_open descriptors have permission bits but no S_IFREG.
    require(bytes % 16384 == 0 && !fstat(fd, &st) &&
                (S_ISREG(st.st_mode) || !(st.st_mode & S_IFMT)) && st.st_size > 0 &&
                uint64_t(st.st_size) == bytes,
            "invalid Metal lease size or alignment");
    void *data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    require(data != MAP_FAILED, "mapping Metal lease failed");
    if (uintptr_t(data) % 16384) {
      munmap(data, bytes);
      throw std::runtime_error("unaligned Metal mapping");
    }
    id<MTLBuffer> buffer =
        [metal->mtlDevice newBufferWithBytesNoCopy:data
                                            length:bytes
                                           options:MTLResourceStorageModeShared
                                       deallocator:^(void *address, NSUInteger length) {
                                         munmap(address, length);
                                       }];
    if (!buffer) {
      munmap(data, bytes);
      throw std::runtime_error("creating no-copy Metal lease failed");
    }
    return {reinterpret_cast<void *>(buffer),
            [](void *p) { [reinterpret_cast<id<MTLBuffer>>(p) release]; }};
  }
}
} // namespace ba
