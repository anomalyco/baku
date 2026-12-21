#pragma once
// Cycles 5.3 WorkTileScheduler::reset_scheduler_state multiplies the number
// of GPU work tiles by the sample ranges per tile in a signed int. These
// mirror tile_calculate_best_size (scrambling distance 1) and that product.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace ba
{
struct WorkTile {
  int64_t side = 0, samples = 0;
  // The whole image and sample range fit into the path states.
  bool whole = false;
  bool operator==(const WorkTile &) const = default;
};

inline WorkTile work_tile(int64_t pixels, int64_t samples, int64_t states)
{
  if (states == 1)
    return {1, 1};
  if (states >= pixels * samples)
    return {0, 0, true};
  const int64_t per_sample = states / samples;
  const int64_t side = per_sample ?
                           int64_t(std::bit_floor(uint64_t(std::lround(std::sqrt(double(per_sample)))))) :
                           1;
  int64_t range = 1;
  if (samples != 1) {
    range = std::min<int64_t>(
        std::bit_ceil(uint64_t(std::lround(std::sqrt(double(samples / 2))))), samples);
    range = std::min(range, states / (side * side));
  }
  return {side, range};
}

inline int64_t work_tiles(int64_t width, int64_t height, int64_t samples, int64_t states)
{
  const auto tile = work_tile(width * height, samples, states);
  if (tile.whole)
    return 1;
  // Cycles divides by the sample range.
  if (!tile.samples)
    return INT64_MAX;
  const auto up = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
  return up(width, tile.side) * up(height, tile.side) * up(samples, tile.samples);
}

// The render scheduler chooses each batch at run time, up to all samples.
// Tile sides only shrink and sample ranges only grow with the batch, so a
// tile shape covers one interval of batch sizes and peaks at its end.
inline int64_t max_work_tiles(int64_t width, int64_t height, int64_t samples, int64_t states)
{
  int64_t worst = 0;
  for (int64_t first = 1; first <= samples;) {
    const auto tile = work_tile(width * height, first, states);
    int64_t last = first, end = samples;
    while (last < end) {
      const int64_t middle = last + (end - last + 1) / 2;
      if (work_tile(width * height, middle, states) == tile)
        last = middle;
      else
        end = middle - 1;
    }
    worst = std::max(worst, work_tiles(width, height, last, states));
    first = last + 1;
  }
  return worst;
}
} // namespace ba