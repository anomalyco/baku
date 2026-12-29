#include "curves.h"
#include "motion.h"
#include "scene/hair.h"
#include "scene/pointcloud.h"
#include "util/hash.h"
#include "scene/shader.h"
#include "scene/scene.h"
namespace ba
{
using namespace ccl;

// Match Blender's curve length and normalized per-key intercept attributes.
void sync_hair_info(Hair *hair)
{
  const auto *keys = hair->get_position();
  const auto channel = [&](AttributeStandard std) {
    auto *attr = hair->attributes.find(std);
    return (attr ? attr : hair->attributes.add(std))->data_for_write<float>();
  };
  auto *intercept = channel(ATTR_STD_CURVE_INTERCEPT);
  auto *length = channel(ATTR_STD_CURVE_LENGTH);
  for (size_t i = 0; i < hair->num_curves(); ++i) {
    const auto curve = hair->get_curve(i);
    const int start = curve.first_key, end = start + curve.num_keys;
    float distance = 0;
    intercept[start] = 0;
    for (int j = start + 1; j < end; ++j) {
      distance += len(float3(keys[j]) - float3(keys[j - 1]));
      intercept[j] = distance;
    }
    length[i] = distance;
    if (distance > 0)
      for (int j = start + 1; j < end; ++j)
        intercept[j] /= distance;
  }
}

Geometry *sync_curves(Scene &scene, Store &store, Reader &r,
                      const std::map<Id, Material> &materials, Geometry *node,
                      bool changed)
{
  const auto shape = r.u32(), keys = r.u32(), strands = r.u32();
  require(shape <= 1 && strands && keys <= INT32_MAX && strands <= keys / 2,
          "invalid strand counts");
  auto positions = store.stream(r.hash(), 7, keys), radii = store.stream(r.hash(), 5, keys),
       off = store.stream(r.hash(), 3, size_t(strands) + 1);
  auto mat = materials.at(r.id());
  require(!mat.generated && !mat.uv, "unsupported curve texture coordinates");
  if (!changed)
    return node;
  auto *hair = node ? static_cast<Hair *>(node) : scene.create_node<Hair>();
  if (node)
    hair->clear(true);
  hair->curve_shape = shape ? CURVE_THICK : CURVE_RIBBON;
  scene.params.hair_shape = hair->curve_shape;
  if (!scene.params.hair_subdivisions)
    scene.params.hair_subdivisions = 2;
  hair->resize_curves(strands, keys);
  auto *p = hair->attributes.find(ATTR_STD_POSITION)->data_for_write<packed_float3>();
  auto *rad = hair->attributes.find(ATTR_STD_RADIUS)->data_for_write<float>();
  for (uint32_t i = 0; i < keys; i++) {
    float x = positions.f32(), y = positions.f32(), z = positions.f32();
    p[i] = make_float3(x, y, z);
    rad[i] = radii.f32();
    require(rad[i] >= 0, "invalid radius");
  }
  uint32_t prev = off.u32();
  require(prev == 0, "first strand must start at zero");
  auto *random = hair->attributes.add(ATTR_STD_CURVE_RANDOM)->data_for_write<float>();
  for (uint32_t i = 0; i < strands; i++) {
    random[i] = hash_uint2_to_float(i, 0);
    auto next = off.u32();
    require(next <= keys && next >= prev + 2, "invalid strand offset");
    hair->get_curve_first_key()[i] = int(prev);
    hair->get_curve_shader()[i] = 0;
    prev = next;
  }
  require(prev == keys, "incomplete strand data");
  ccl::array<Node *> shaders;
  mat.shader->tag_used(&scene);
  shaders.push_back_slow(mat.shader);
  hair->set_used_shaders(shaders);
  sync_hair_info(hair);
  hair->tag_update(&scene, true);
  return hair;
}

void sync_particle_hair(Scene &scene, Reader &r, Hair *&hair, Shader *shader, bool rebuild,
                        bool shader_changed, uint32_t shape, uint32_t curves, uint32_t keys)
{
  require(shape < CURVE_NUM_SHAPE_TYPES && curves && keys <= INT32_MAX && curves <= keys / 2,
          "invalid particle hair counts");
  if (!hair)
    hair = scene.create_node<Hair>();
  if (rebuild) {
    hair->clear(true);
    hair->curve_shape = CurveShapeType(shape);
    hair->resize_curves(curves, keys);
    auto *p = hair->get_position_for_write();
    auto *rad = hair->get_radius_for_write();
    for (uint32_t i = 0; i < keys; ++i) {
      const float x = r.f32(), y = r.f32(), z = r.f32(), radius = r.f32();
      require(radius >= 0, "invalid particle hair key");
      p[i] = make_float3(x, y, z);
      rad[i] = radius;
    }
    uint32_t prev = r.u32();
    require(prev == 0, "first particle strand must start at zero");
    auto *random = hair->attributes.add(ATTR_STD_CURVE_RANDOM)->data_for_write<float>();
    for (uint32_t i = 0; i < curves; ++i) {
      const auto next = r.u32();
      require(next <= keys && next >= prev + 2, "invalid particle strand offset");
      hair->get_curve_first_key()[i] = int(prev);
      hair->get_curve_shader()[i] = 0;
      random[i] = hash_uint2_to_float(i, 0);
      prev = next;
    }
    require(prev == keys, "incomplete particle strand data");
    const auto color_count = r.u32();
    for (uint32_t a = 0; a < color_count; ++a) {
      const auto name = r.text();
      require(!name.empty(), "invalid hair color name");
      auto *attr = hair->attributes.add(ustring(("ba:" + name).c_str()), TypeRGBA,
                                        ATTR_ELEMENT_CURVE);
      auto *data = attr->data_for_write<float4>();
      for (uint32_t i = 0; i < curves; ++i) {
        const float c0 = r.f32(), c1 = r.f32(), c2 = r.f32(), c3 = r.f32();
        require(std::isfinite(c0) && std::isfinite(c1) && std::isfinite(c2) && std::isfinite(c3),
                "invalid hair color");
        data[i] = make_float4(c0, c1, c2, c3);
      }
    }
    {
      auto *attr = hair->attributes.add(ATTR_STD_GENERATED);
      auto *data = attr->data_for_write<packed_float3>();
      for (uint32_t i = 0; i < curves; ++i) {
        const float x = r.f32(), y = r.f32(), z = r.f32();
        data[i] = make_float3(x, y, z);
      }
    }
    if (!r.bytes.empty()) {
      const auto has_active_uv = r.u32();
      require(has_active_uv <= 1, "invalid hair active UV flag");
      if (has_active_uv) {
        auto *attr = hair->attributes.add(ATTR_STD_UV, ustring("UVMap"));
        auto *data = attr->data_for_write<float2>();
        for (uint32_t i = 0; i < curves; ++i) {
          const float u = r.f32(), v = r.f32();
          require(std::isfinite(u) && std::isfinite(v), "invalid hair UV");
          data[i] = make_float2(u, v);
        }
      }
      const auto uv_count = r.u32();
      for (uint32_t a = 0; a < uv_count; ++a) {
        const auto name = r.text();
        require(!name.empty(), "invalid hair UV layer name");
        auto *attr = hair->attributes.add(ustring(("ba:.cycles.uv." + name).c_str()),
                                          TypeFloat2, ATTR_ELEMENT_CURVE);
        auto *data = attr->data_for_write<float2>();
        for (uint32_t i = 0; i < curves; ++i) {
          const float u = r.f32(), v = r.f32();
          require(std::isfinite(u) && std::isfinite(v), "invalid hair named UV");
          data[i] = make_float2(u, v);
        }
      }
    }
    r.end();
    sync_hair_info(hair);
    hair->tag_update(&scene, true);
  }
  if (rebuild || shader_changed) {
    shader->tag_used(&scene);
    ccl::array<Node *> shaders;
    shaders.push_back_slow(shader);
    hair->set_used_shaders(shaders);
    hair->tag_update(&scene, false);
  }
}

void sync_particle_pointcloud(Scene &scene, Reader &r, PointCloud *&pc, Shader *shader,
                              bool rebuild, bool shader_changed, uint32_t points)
{
  require(points && points <= INT32_MAX, "invalid particle pointcloud count");
  if (!pc)
    pc = scene.create_node<PointCloud>();
  if (rebuild) {
    pc->clear(true);
    pc->resize(int(points));
    auto *p = pc->get_position_for_write();
    auto *rad = pc->get_radius_for_write();
    int *sh = pc->get_shader().data();
    auto *random = pc->attributes.add(ATTR_STD_POINT_RANDOM)->data_for_write<float>();
    for (uint32_t i = 0; i < points; ++i) {
      const float x = r.f32(), y = r.f32(), z = r.f32(), radius = r.f32();
      require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && std::isfinite(radius) &&
                  radius >= 0,
              "invalid particle pointcloud point");
      p[i] = make_float3(x, y, z);
      rad[i] = radius;
      sh[i] = 0;
      random[i] = hash_uint2_to_float(i, 0);
    }
    r.end();
    pc->tag_position_modified();
    pc->tag_radius_modified();
    pc->tag_update(&scene, true);
  }
  if (rebuild || shader_changed) {
    shader->tag_used(&scene);
    ccl::array<Node *> shaders;
    shaders.push_back_slow(shader);
    pc->set_used_shaders(shaders);
    pc->tag_update(&scene, false);
  }
}

void sync_native_pointcloud(Scene &scene, Reader &r, PointCloud *&pc, Shader *shader, bool rebuild,
                            bool shader_changed, uint32_t flags, uint32_t points,
                            const Shutter &shutter)
{
  require(points && points <= INT32_MAX, "invalid native pointcloud count");
  require(!(flags & ~7u), "invalid native pointcloud flags");
  if (!pc)
    pc = scene.create_node<PointCloud>();
  if (rebuild) {
    pc->clear(true);
    pc->set_use_motion_blur(false);
    pc->set_motion_steps(0);
    pc->resize(int(points));
    auto *p = pc->get_position_for_write();
    auto *rad = pc->get_radius_for_write();
    int *sh = pc->get_shader().data();
    for (uint32_t i = 0; i < points; ++i) {
      const float x = r.f32(), y = r.f32(), z = r.f32(), radius = r.f32();
      require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && std::isfinite(radius) &&
                  radius >= 0,
              "invalid native pointcloud point");
      p[i] = make_float3(x, y, z);
      rad[i] = radius;
      sh[i] = 0;
    }
    auto *random = pc->attributes.add(ATTR_STD_POINT_RANDOM)->data_for_write<float>();
    if (flags & 2) {
      for (uint32_t i = 0; i < points; ++i) {
        const float value = r.f32();
        require(std::isfinite(value), "invalid native pointcloud random value");
        random[i] = value;
      }
    } else {
      for (uint32_t i = 0; i < points; ++i)
        random[i] = hash_uint2_to_float(i, 0);
    }
    bool any_nonzero_vel = false;
    if (flags & 4) {
      auto *attr = pc->attributes.add(ustring("ba:velocity"), TypeVector, ATTR_ELEMENT_VERTEX);
      auto *data = attr->data_for_write<packed_float3>();
      for (uint32_t i = 0; i < points; ++i) {
        const float x = r.f32(), y = r.f32(), z = r.f32();
        require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z),
                "invalid native pointcloud velocity");
        data[i] = make_float3(x, y, z);
        any_nonzero_vel |= x != 0.0f || y != 0.0f || z != 0.0f;
      }
    }
    const bool use_vel_motion =
        (flags & 4u) != 0 && any_nonzero_vel && (shutter.close > shutter.open) &&
        shutter.seconds_per_frame > 0.0f && std::isfinite(shutter.open) &&
        std::isfinite(shutter.close) && std::isfinite(shutter.seconds_per_frame);
    if (use_vel_motion) {
      pc->set_use_motion_blur(true);
      pc->set_motion_steps(3);
      auto *attr_P = pc->attributes.find(ATTR_STD_POSITION);
      auto *attr_R = pc->attributes.find(ATTR_STD_RADIUS);
      attr_P->add_motion(pc);
      attr_R->add_motion(pc);
      const float start = shutter.open * shutter.seconds_per_frame;
      const float end = shutter.close * shutter.seconds_per_frame;
      const float mid = 0.5f * (start + end);
      const float times[3] = {start, mid, end};
      const packed_float3 *P0 = pc->get_position();
      const float *R0 = pc->get_radius();
      auto *vel_attr = pc->attributes.find(ustring("ba:velocity"));
      const auto *V = vel_attr->data<packed_float3>();
      for (int s = 0; s < 3; ++s) {
        if (s == 1)
          continue;
        const int attr_step = attr_P->time_step_to_attr_step(s, 3);
        auto *dst_P = attr_P->data_for_write<packed_float3>(attr_step);
        auto *dst_R = attr_R->data_for_write<float>(attr_step);
        for (uint32_t i = 0; i < points; ++i) {
          dst_P[i] = float3(P0[i]) + float3(V[i]) * times[s];
          dst_R[i] = R0[i];
        }
      }
      if (mid != 0.0f) {
        auto *dst_P = attr_P->data_for_write<packed_float3>(0);
        for (uint32_t i = 0; i < points; ++i)
          dst_P[i] = float3(P0[i]) + float3(V[i]) * mid;
      }
      attr_P->modified = true;
      attr_R->modified = true;
    } else {
      pc->set_use_motion_blur(false);
      pc->set_motion_steps(0);
      for (const auto standard : {ATTR_STD_POSITION, ATTR_STD_RADIUS})
        if (auto *attr = pc->attributes.find(standard); attr && attr->has_motion())
          attr->remove_motion();
    }
    const auto attr_count = r.u32();
    for (uint32_t a = 0; a < attr_count; ++a) {
      const auto name = r.text();
      require(!name.empty(), "invalid native pointcloud attribute name");
      const auto components = r.u32();
      require(components == 1 || components == 3 || components == 4,
              "invalid native pointcloud attribute width");
      const auto type = components == 1 ? TypeFloat : components == 3 ? TypeVector : TypeRGBA;
      const bool velocity_alias = (flags & 4u) && name == "velocity";
      Attribute *attr = nullptr;
      if (!velocity_alias)
        attr = pc->attributes.add(ustring(("ba:" + name).c_str()), type, ATTR_ELEMENT_VERTEX);
      if (components == 1) {
        float *data = attr ? attr->data_for_write<float>() : nullptr;
        for (uint32_t i = 0; i < points; ++i) {
          const float value = r.f32();
          require(std::isfinite(value), "invalid native pointcloud attribute value");
          if (data)
            data[i] = value;
        }
      } else if (components == 3) {
        packed_float3 *data = attr ? attr->data_for_write<packed_float3>() : nullptr;
        for (uint32_t i = 0; i < points; ++i) {
          const float x = r.f32(), y = r.f32(), z = r.f32();
          require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z),
                  "invalid native pointcloud attribute value");
          if (data)
            data[i] = make_float3(x, y, z);
        }
      } else {
        float4 *data = attr ? attr->data_for_write<float4>() : nullptr;
        for (uint32_t i = 0; i < points; ++i) {
          const float x = r.f32(), y = r.f32(), z = r.f32(), w = r.f32();
          require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
                      std::isfinite(w),
                  "invalid native pointcloud attribute value");
          if (data)
            data[i] = make_float4(x, y, z, w);
        }
      }
    }
    r.end();
    pc->tag_position_modified();
    pc->tag_radius_modified();
    pc->tag_update(&scene, true);
  }
  if (rebuild || shader_changed) {
    shader->tag_used(&scene);
    ccl::array<Node *> shaders;
    shaders.push_back_slow(shader);
    pc->set_used_shaders(shaders);
    pc->tag_update(&scene, false);
  }
}

} // namespace ba
