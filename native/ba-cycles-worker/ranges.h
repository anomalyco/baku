#pragma once

#include <atomic>

namespace ba
{
inline std::atomic<size_t> vertex_bytes = 0;
}

#ifdef BA_ATTRIBUTE_BUILDER
#include "device/cuda/device_impl.h"
#include "device/cuda/util.h"

namespace ba
{
struct Ranges {
  size_t start = 0, count = 0;
  bool split = false;

  void add(size_t offset, size_t n)
  {
    if (!count)
      start = offset;
    if (start + count != offset)
      split = true;
    count += n;
  }

  template <class T> void upload(ccl::device_vector<T> &data, bool vertices) const
  {
    if (!data.is_modified())
      return;
    auto *device = data.device;
    if (!split && count && count < data.size() && start <= data.size() - count &&
        !data.need_realloc() && data.device_pointer && data.device_size == data.memory_size() &&
        device->info.type == ccl::DEVICE_OPTIX && !data.shared_pointer &&
        data.is_resident(device)) {
      // Same allocation, layout and kernel pointer. Only overwrite the
      // dirty mesh; initial uploads and repacks use Cycles' normal path.
      ccl::CUDAContextScope scope(static_cast<ccl::CUDADevice *>(device));
      if (cuMemcpyHtoD(data.device_pointer + start * sizeof(T), data.data() + start,
                       count * sizeof(T)) != CUDA_SUCCESS)
        device->set_error("Cycles partial attribute upload failed");
      if (vertices)
        vertex_bytes += count * sizeof(T);
    } else {
      data.copy_to_device();
      if (vertices)
        vertex_bytes += data.memory_size();
    }
  }
};
} // namespace ba
#endif
