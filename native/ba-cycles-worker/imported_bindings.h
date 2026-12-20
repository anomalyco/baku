#pragma once
#include "bsg_reader.h"
#include "scene/hair.h"
#include <algorithm>
#include <map>
#include <set>

namespace ba
{
// Optional metadata applies only to a matching imported actor. No file
// references or node descriptions are accepted from either record.
struct ImportedBindings {
  bool blender = false;
  struct UV {
    Hash asset, indices;
    Bytes values;
  };
  std::map<std::string, UV> uv;
  Hash fallback{};
  std::map<std::string, std::map<uint32_t, Id>> slots;
  std::set<std::string> poly, split_normals;
  bool has_curves = false;
  uint8_t shape = 0, subdivisions = 2;

  void read_links(Reader r)
  {
    require(fallback == Hash{}, "duplicate linked material table");
    fallback = r.hash();
    require(fallback != Hash{}, "invalid fallback graph");
    for (size_t n = 0; !r.bytes.empty(); ++n) {
      const auto name = r.text();
      const auto slot = r.u32();
      const auto material = r.id();
      require(n < 65536 && !name.empty() && name.size() <= 255 && slot < 4096 &&
                  material != Id{} && slots[name].emplace(slot, material).second,
              "invalid linked material");
    }
  }

  void read_curves(Reader r)
  {
    require(!has_curves, "duplicate curve settings");
    has_curves = true;
    shape = r.u8();
    subdivisions = r.u8();
    require(shape < ccl::CURVE_NUM_SHAPE_TYPES && subdivisions <= 24, "invalid curve settings");
    for (size_t n = 0; !r.bytes.empty(); ++n) {
      const auto name = r.text();
      require(n < 65536 && !name.empty() && name.size() <= 255, "invalid curve owner");
      poly.insert(name);
    }
  }
};
// Mesh::pack_shaders always smooth-shades meshes with a corner normal
// attribute. Blender uses the triangle normal for face-domain shading.
// A non-planar polygon can have a constant shading normal different
// from either triangle. Check the domain, not coplanarity.
inline bool geometric_faces(const Mesh &m)
{
  if (!m.corner_normals || std::any_of(m.flags.begin(), m.flags.end(),
                                         [](auto flags) { return flags & 1; }))
    return false;
  Reader normals{m.n};
  for (size_t i = 0; i < m.triangles; ++i) {
    auto value = [&]() {
      const float x = normals.f32(), y = normals.f32(), z = normals.f32();
      require(x * x + y * y + z * z > 0, "zero mesh normal");
      return ccl::make_float3(x, y, z);
    };
    const auto n = value();
    if (n != value() || n != value())
      return false;
  }
  return true;
}
} // namespace ba
