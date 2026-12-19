#pragma once

#ifdef __linux__
#  include <cuew.h>
#  include <atomic>
#  include <algorithm>
#  include <cstdint>

namespace ba
{
// Cycles uses CUEW's sync and async DtoH entry points for CUDA readbacks.
// Count overlap with the actual mapped lease, excluding unrelated transfers
// such as the final film. Install before starting work on the single worker
// session, and restore only after Session::wait().
class ReadbackAudit
{
  inline static tcuMemcpyDtoH_v2 *sync;
  inline static tcuMemcpyDtoHAsync_v2 *async;
  inline static CUdeviceptr base;
  inline static size_t size;
  inline static std::atomic<uint64_t> bytes;

  static void account(CUdeviceptr src, size_t n)
  {
    if (src < base) {
      if (base - src >= n)
        return;
      n -= base - src;
      src = base;
    }
    if (src - base < size)
      bytes.fetch_add(std::min(n, size - size_t(src - base)), std::memory_order_relaxed);
  }

public:
  ReadbackAudit(CUdeviceptr ptr, size_t length)
  {
    base = ptr;
    size = length;
    bytes = 0;
    sync = cuMemcpyDtoH;
    async = cuMemcpyDtoHAsync;
    cuMemcpyDtoH = [](void *dst, CUdeviceptr src, size_t n) {
      account(src, n);
      return sync(dst, src, n);
    };
    cuMemcpyDtoHAsync = [](void *dst, CUdeviceptr src, size_t n, CUstream stream) {
      account(src, n);
      return async(dst, src, n, stream);
    };
  }

  ReadbackAudit(const ReadbackAudit &) = delete;
  ReadbackAudit &operator=(const ReadbackAudit &) = delete;
  ~ReadbackAudit()
  {
    cuMemcpyDtoH = sync;
    cuMemcpyDtoHAsync = async;
  }
  uint64_t total() const { return bytes.load(std::memory_order_relaxed); }
};
} // namespace ba
#endif
