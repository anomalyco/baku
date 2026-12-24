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

// Named values for one Curves geometry, addressed by its geometry ID so a
// static table keeps its bytes while the strands deform.
struct StrandAttributes {
  Hash hash{};
  uint32_t keys = 0, strands = 0;
  bool has_active_uv = false;
  Bytes body;
};

inline StrandAttributes read_strand_attributes(Hash hash, Reader r)
{
  StrandAttributes result;
  result.hash = hash;
  result.keys = r.u32();
  result.strands = r.u32();
  result.body = r.bytes;
  require(result.strands && result.keys <= INT32_MAX && result.strands <= result.keys / 2,
          "invalid strand attribute counts");
  // Validate table headers and payload extents upfront so malformed BAHAIR03
  // records fail loudly even when no shader requests a given attribute.
  Reader scan{result.body};
  const auto count = scan.u32();
  for (uint32_t a = 0; a < count; ++a) {
    const auto name = scan.text();
    const auto domain = scan.u8(), width = scan.u8(), active_uv = scan.u8();
    scan.u8();
    require(!name.empty() && domain <= 1 && width >= 1 && width <= 4 && active_uv <= 1,
            "invalid strand attribute");
    if (active_uv) {
      require(domain == 1 && width == 2, "strand UVs need one pair per strand");
      result.has_active_uv = true;
    }
    const size_t n = domain ? size_t(result.strands) : size_t(result.keys);
    const size_t stride = size_t(width) * 4;
    require(n <= scan.bytes.size() / stride, "truncated strand attribute");
    scan.take(n * stride);
  }
  scan.end();
  return result;
}

// Shader graphs name attributes in the "ba:" namespace. A mesh sharing the
// material may have moved the request to a ".cycles." alias, so offer both.
inline void sync_strand_attributes(ccl::Scene &scene, ccl::Hair *hair, const StrandAttributes &table)
{
  using namespace ccl;
  require(table.keys == hair->num_keys() && table.strands == hair->num_curves(),
          "strand attribute counts do not match the geometry");
  Reader r{table.body};
  const auto count = r.u32();
  for (uint32_t a = 0; a < count; ++a) {
    const auto name = r.text();
    const auto domain = r.u8(), width = r.u8(), active_uv = r.u8();
    r.u8();
    require(!name.empty() && domain <= 1 && width >= 1 && width <= 4 && active_uv <= 1,
            "invalid strand attribute");
    const size_t n = domain ? hair->num_curves() : hair->num_keys();
    require(n <= r.bytes.size() / (size_t(width) * 4), "truncated strand attribute");
    const Bytes data = r.take(n * size_t(width) * 4);
    const auto element = domain ? ATTR_ELEMENT_CURVE : ATTR_ELEMENT_CURVE_KEY;
    const auto fill = [&](Attribute *attr) {
      Reader values{data};
      if (width == 1) {
        auto *out = attr->data_for_write<float>();
        for (size_t i = 0; i < n; ++i)
          out[i] = values.f32();
      } else if (width == 2) {
        auto *out = attr->data_for_write<float2>();
        for (size_t i = 0; i < n; ++i) {
          const float x = values.f32(), y = values.f32();
          out[i] = make_float2(x, y);
        }
      } else if (width == 3) {
        auto *out = attr->data_for_write<packed_float3>();
        for (size_t i = 0; i < n; ++i) {
          const float x = values.f32(), y = values.f32(), z = values.f32();
          out[i] = make_float3(x, y, z);
        }
      } else {
        auto *out = attr->data_for_write<float4>();
        for (size_t i = 0; i < n; ++i) {
          const float x = values.f32(), y = values.f32(), z = values.f32(), w = values.f32();
          out[i] = make_float4(x, y, z, w);
        }
      }
    };
    const TypeDesc type = width == 1 ? TypeFloat : width == 2 ? TypeFloat2 :
                          width == 3 ? TypeVector : TypeRGBA;
    for (const char *prefix : {"ba:", "ba:.cycles.attr.", "ba:.cycles.uv."}) {
      const ustring label((prefix + name).c_str());
      if (hair->need_attribute(&scene, label) && !hair->attributes.find(label))
        fill(hair->attributes.add(label, type, element));
    }
    if (active_uv) {
      require(domain == 1 && width == 2, "strand UVs need one pair per strand");
      if (hair->need_attribute(&scene, ATTR_STD_UV))
        fill(hair->attributes.add(ATTR_STD_UV, ustring(name.c_str())));
    }
  }
  r.end();
}

// A saved Curves data-block supplies the original control points. Retain
// the triangle proxy for authoring, but use Cycles curve intersections.
inline ccl::Geometry *sync_strands(ccl::Scene &scene, Reader r,
                                   ccl::Geometry *existing, ccl::Shader *shader, bool changed,
                                   ccl::CurveShapeType shape, bool poly,
                                   const StrandAttributes *table, bool refit)
{
  using namespace ccl;
  const auto keys = r.u32(), count = r.u32();
  require(count && keys <= INT32_MAX && count <= keys / 2 &&
              r.bytes.size() == uint64_t(keys) * 16 + (uint64_t(count) + 1) * 4,
          "invalid imported curve count");
  if (!changed)
    return existing;
  auto *hair = existing ? static_cast<Hair *>(existing) : scene.create_node<Hair>();
  // A pose edit keeps the strand layout, its attributes and the resident BVH.
  refit = refit && existing && hair->num_keys() == keys && hair->num_curves() == count &&
          hair->curve_shape == shape && !hair->get_use_motion_blur() &&
          !hair->attributes.find(ATTR_STD_VERTEX_NORMAL);
  if (refit) {
    Reader offsets{r.bytes.subspan(size_t(keys) * 16)};
    for (uint32_t i = 0; i < count && refit; ++i)
      refit = offsets.u32() == uint32_t(hair->get_curve_first_key()[i]);
  }
  if (refit) {
    auto *p = hair->get_position_for_write();
    auto *radius = hair->get_radius_for_write();
    for (uint32_t i = 0; i < keys; ++i) {
      const float x = r.f32(), y = r.f32(), z = r.f32();
      p[i] = make_float3(x, y, z);
    }
    for (uint32_t i = 0; i < keys; ++i) {
      radius[i] = r.f32();
      require(radius[i] >= 0, "invalid strand radius");
    }
    hair->tag_position_modified();
    hair->tag_radius_modified();
    sync_hair_info(hair);
    hair->attributes.find(ATTR_STD_CURVE_INTERCEPT)->modified = true;
    hair->attributes.find(ATTR_STD_CURVE_LENGTH)->modified = true;
    hair->tag_update(&scene, false);
    return hair;
  }
  if (existing)
    hair->clear(true);
  hair->curve_shape = shape;
  hair->resize_curves(count, keys);
  auto *p = hair->get_position_for_write();
  auto *radius = hair->get_radius_for_write();
  for (uint32_t i = 0; i < keys; ++i) {
    const float x = r.f32(), y = r.f32(), z = r.f32();
    p[i] = make_float3(x, y, z);
  }
  for (uint32_t i = 0; i < keys; ++i) {
    radius[i] = r.f32();
    require(radius[i] >= 0, "invalid strand radius");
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
  if (table)
    sync_strand_attributes(scene, hair, *table);
  if (hair->need_attribute(&scene, ATTR_STD_VERTEX_NORMAL)) {
    // Huang's elliptical cross-section needs the transported curve frame.
    std::vector<std::array<float, 3>> positions(keys);
    std::vector<uint32_t> offsets(size_t(count) + 1);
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
