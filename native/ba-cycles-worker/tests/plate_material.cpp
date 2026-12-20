#include "../plate.h"
#include <bit>
#include <cassert>
#include <cstdint>
#include <random>
#include <set>

// P-PC-40: the blood-motion compositor consumes named, finite EXR planes.
int main()
{
  using namespace ba;
  std::mt19937 rng(0x7b40u);
  for (int i = 0; i < 1024; ++i) {
    const float coverage = std::generate_canonical<float, 24>(rng);
    assert(plate_transmittance(coverage) + coverage == 1.0f);
    const float x = std::bit_cast<float>(uint32_t(rng()));
    const float t = plate_transmittance(x);
    assert(t >= 0 && t <= 1);
    if (std::isfinite(x)) {
      if (x <= 0) assert(t == 1);
      if (x >= 1) assert(t == 0);
    }
    else {
      assert(t == 0);
    }
    const float z = plate_depth(x, coverage);
    assert(std::isfinite(z) && z >= 0 && z <= 65504);
    if (x >= 1e10f || !std::isfinite(x)) assert(z == coverage);

    const std::string prefix = "view" + std::to_string(rng()) + ".";
    std::set<std::string> names;
    auto add = [&](AovKind kind, const std::string &name) {
      for (const auto &s : channel_names(kind, prefix + name))
        assert(names.insert(s).second);
    };
    add(AovKind::Beauty, "beauty");
    add(AovKind::Normal, "normal");
    add(AovKind::Alpha, "alpha");
    add(AovKind::Depth, "depth");
    add(AovKind::Transmittance, "transmittance");
    add(AovKind::Holdout, "holdout");
    assert(names.size() == 11);
    for (auto name : {"beauty.R", "beauty.G", "beauty.B", "beauty.A", "alpha", "normal.R",
                      "normal.G", "normal.B", "depth", "transmittance", "holdout"})
      assert(names.contains(prefix + name));
  }
}
