#include "../image_upload.h"
#include "../plate.h"

#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <random>
#include <thread>

// Exercise the production gate concurrently, including decoder failure
// unwinding, non-OptiX callers, small images and external atlas ownership.
int main()
{
  using namespace ba;
  std::atomic<int> active{0}, trials{0};
  std::vector<std::thread> threads;
  for (unsigned lane = 0; lane < 8; ++lane) {
    threads.emplace_back([&, lane] {
      std::mt19937 rng(0x6b31u + lane);
      for (int i = 0; i < 128; ++i) {
        const float background = float(rng() % 65505);
        const float x = std::bit_cast<float>(uint32_t(rng()));
        const float z = plate_depth(x, background);
        assert(std::isfinite(z) && z >= 0 && z <= 65504);
        if (std::isfinite(x) && x >= 0 && x <= 65504)
          assert(z == x);
        if (!std::isfinite(x) || x >= 1e10f)
          assert(z == background);
        assert(plate_depth(INFINITY, background) == background);
        assert(plate_depth(NAN, background) == background);
        const std::vector<std::string> rgb{"normal.R", "normal.G", "normal.B"};
        assert(channel_names(AovKind::Normal, "normal") == rgb);
        assert(channel_names(AovKind::Depth, "depth") == std::vector<std::string>{"depth"});
        const bool gpu = rng() % 4 != 0, atlas = rng() % 8 == 0;
        const int w = 1 + rng() % 8192, h = 1 + rng() % 1024;
        try {
          ImageUpload upload(gpu, atlas, w, h);
          assert(upload.stream() == (gpu && !atlas && w * h >= 512 * 512));
          if (upload.stream()) {
            const int held = ++active;
            assert(held <= ImageUpload::limit);
            std::this_thread::yield();
            --active;
            if (rng() & 1)
              throw i;
          }
        } catch (int failure) {
          assert(failure == i);
        }
        ++trials;
      }
    });
  }
  for (auto &thread : threads)
    thread.join();
  assert(active == 0 && trials == 1024);
}
