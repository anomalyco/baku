#include "../work_size.h"

#include <cassert>

// The interval scan must agree with trying every batch size, and the
// product must match Cycles for shapes whose int result wraps.
int main()
{
  using namespace ba;
  assert(work_tiles(1920, 1080, 4096, 131072) == 480 * 270 * 64);
  assert(work_tiles(32000, 31250, 4096, 131072) == 4000256000ll);
  assert(work_tiles(1920, 1080, 16777216, 131072) == 8493465600ll);
  assert(work_tiles(64, 64, 16, 65536) == 1);
  assert(work_tiles(64, 64, 16, 1) == 64 * 64 * 16);
  for (const int64_t states : {1, 2, 3, 7, 128, 1000, 8192, 65536, 131072, 522240}) {
    for (const auto [width, height] : {std::pair{1, 1}, {7, 3}, {64, 64}, {1920, 1080}}) {
      int64_t worst = 0;
      for (int64_t samples = 1; samples <= 6000; ++samples) {
        worst = std::max(worst, work_tiles(width, height, samples, states));
        if (samples < 40 || samples % 997 == 0 || samples == 6000)
          assert(max_work_tiles(width, height, samples, states) == worst);
      }
    }
  }
  assert(max_work_tiles(4096, 4096, 65536, 261120) <= INT32_MAX);
  assert(max_work_tiles(4096, 4096, 65536, 65536) > INT32_MAX);
  assert(max_work_tiles(1920, 1080, 16777216, 261120) > INT32_MAX);
}