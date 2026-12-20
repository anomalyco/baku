#pragma once
#include "bsg_reader.h"
#include "scene/hair.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "util/hash.h"

namespace ba
{
struct StrandKeys {
  Hash hash;
  Bytes keys;
};

// A saved Curves data-block supplies the original control points. Retain
// the triangle proxy for authoring, but use Cycles curve intersections.
inline ccl::Geometry *sync_strands(ccl::Scene &scene, Reader r, uint64_t &budget,
                                   ccl::Geometry *existing, ccl::Shader *shader, bool changed)
{
  using namespace ccl;
  const auto keys = r.u32(), count = r.u32();
  require(count && keys <= 500000 && count <= keys / 2 && keys + count <= budget,
          "invalid imported curve count");
  budget -= keys + count;
  if (!changed)
    return existing;
  auto *hair = existing ? static_cast<Hair *>(existing) : scene.create_node<Hair>();
  if (existing)
    hair->clear(true);
  scene.params.hair_shape = hair->curve_shape = CURVE_RIBBON;
  scene.params.hair_subdivisions = 2;
  hair->resize_curves(count, keys);
  auto *p = hair->get_position_for_write();
  auto *radius = hair->get_radius_for_write();
  for (uint32_t i = 0; i < keys; ++i) {
    const float x = r.f32(), y = r.f32(), z = r.f32();
    require(std::max({std::abs(x), std::abs(y), std::abs(z)}) <= 1e10f,
            "invalid strand position");
    p[i] = make_float3(x, y, z);
  }
  for (uint32_t i = 0; i < keys; ++i) {
    radius[i] = r.f32();
    require(radius[i] >= 0 && radius[i] <= 1e10f, "invalid strand radius");
  }
  uint32_t start = r.u32();
  require(start == 0, "missing first strand");
  auto *random = hair->attributes.add(ATTR_STD_CURVE_RANDOM)->data_for_write<float>();
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t end = r.u32();
    require(end >= start + 2 && end <= keys, "invalid strand range");
    hair->get_curve_first_key()[i] = int(start);
    hair->get_curve_shader()[i] = 0;
    random[i] = hash_uint2_to_float(i, 0);
    start = end;
  }
  require(start == keys, "incomplete strands");
  r.end();
  shader->tag_used(&scene);
  ccl::array<Node *> shaders;
  shaders.push_back_slow(shader);
  hair->set_used_shaders(shaders);
  hair->tag_update(&scene, true);
  return hair;
}
} // namespace ba
