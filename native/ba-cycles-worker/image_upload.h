#pragma once
#include <cstdint>
#include <semaphore>

namespace ba
{
// Keep large, simultaneously decoded full images bounded. A permit spans
// allocation, decoding and the synchronous upload. No device mutex is held
// while waiting. All exits, including loader failures, release the permit.
class ImageUpload {
 public:
  static constexpr int limit = 5;

  ImageUpload(bool optix, bool atlas, int width, int height)
      : stream_(optix && !atlas && width > 0 && height > 0 && int64_t(width) * height >= 262144)
  {
    if (stream_)
      capacity.acquire();
  }

  ImageUpload(const ImageUpload &) = delete;
  ImageUpload &operator=(const ImageUpload &) = delete;

  ~ImageUpload()
  {
    if (stream_)
      capacity.release();
  }

  bool stream() const { return stream_; }

 private:
  inline static std::counting_semaphore<limit> capacity{limit};
  const bool stream_;
};
} // namespace ba
