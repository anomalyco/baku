#pragma once
#include "bsg_reader.h"

#include <cmath>
#include <locale>
#include <sstream>

namespace ba
{
// Optional source settings recorded by the Blender importer. A legacy/native
// snapshot retains the worker defaults. Do not accept sample counts, paths,
// devices, shader data or other job overrides from this record.
struct CyclesProfile {
  int total = 12, diffuse = 4, glossy = 4, transmission = 12, transparent = 8, volume = 0;
  float direct = 0, indirect = 10, filter = 1, exposure = 1;
  bool light_tree = true, transparent_film = false, world_mis = true;
  int map_resolution = 0;
  bool reflective = true, refractive = true, ray_marching = false;
  int volume_steps = 1024;
  float step_rate = 1.0f;
  bool sobol = false;
  int pixel_filter = 2;
  float filter_width = 1.5f, light_threshold = 0.01f;

  bool operator==(const CyclesProfile &) const = default;

  static CyclesProfile read(const std::string &source)
  {
    CyclesProfile p;
    if (!source.starts_with("ba-blend "))
      return p;
    std::istringstream in(source.substr(9));
    in.imbue(std::locale::classic());
    int version;
    std::string tag;
    if (!(in >> version >> tag) || tag != "cycles-v1")
      return p;
    in >> p.total >> p.diffuse >> p.glossy >> p.transmission >> p.transparent >> p.volume >>
        p.direct >> p.indirect >> p.filter >> p.exposure >> p.light_tree >> p.transparent_film >>
        p.world_mis >> p.map_resolution;
    require(in && in.eof(), "invalid Cycles profile");
    for (int count : {p.total, p.diffuse, p.glossy, p.transmission, p.transparent, p.volume})
      require(count >= 0 && count < INT32_MAX, "invalid bounce count");
    auto valid = [](float n, float max) { return std::isfinite(n) && n >= 0 && n <= max; };
    // Cycles uses signed row offsets into its (width + 1) x height CDF.
    const int64_t width = p.map_resolution;
    require(width == 0 || (width >= 4 && (width + 1) * (width / 2) <= INT32_MAX),
            "invalid environment map resolution");
    require(valid(p.direct, 1e8f) && valid(p.indirect, 1e8f) && valid(p.filter, 100) &&
                valid(p.exposure, 1e6f),
            "invalid Cycles settings");
    return p;
  }
};
} // namespace ba
