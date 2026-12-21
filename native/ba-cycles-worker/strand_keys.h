#pragma once
#include "bsg_reader.h"
#include "curves.h"
#include "hair_attributes.h"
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
inline ccl::Geometry *sync_strands(ccl::Scene &scene, Reader r,
                                   ccl::Geometry *existing, ccl::Shader *shader, bool changed,
                                   ccl::CurveShapeType shape, bool poly)
{
  using namespace ccl;
  const auto keys = r.u32(), count = r.u32();
  require(count && keys <= INT32_MAX && count <= keys / 2 &&
              r.bytes.size() == uint64_t(keys) * 16 + (uint64_t(count) + 1) * 4,
          "invalid imported curve count");
  if (!changed)
    return existing;
  auto *hair = existing ? static_cast<Hair *>(existing) : scene.create_node<Hair>();
  if (existing)
    hair->clear(true);
  hair->curve_shape = shape;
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
  sync_hair_info(hair);
  if (hair->need_attribute(&scene, ATTR_STD_VERTEX_NORMAL)) {
    // Huang's elliptical cross-section needs the transported curve frame.
    std::vector<std::array<float, 3>> positions(keys);
    std::vector<uint32_t> offsets(count + 1);
    for (uint32_t i = 0; i < keys; ++i)
      positions[i] = {p[i].x, p[i].y, p[i].z};
    for (uint32_t i = 0; i < count; ++i)
      offsets[i] = hair->get_curve_first_key()[i];
    offsets[count] = keys;
    const auto normals = hair_detail::point_normals(positions, offsets, poly);
    auto *attr = hair->attributes.add(ATTR_STD_VERTEX_NORMAL)->data_for_write<packed_normal>();
    for (uint32_t i = 0; i < keys; ++i)
      attr[i] = packed_normal(make_float3(normals[i][0], normals[i][1], normals[i][2]));
  }
  hair->tag_update(&scene, true);
  return hair;
}
} // namespace ba
