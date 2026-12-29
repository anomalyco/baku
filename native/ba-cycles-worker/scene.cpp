#include "bsg_reader.h"
#include "light_settings.h"
#include "motion.h"

// Complete Shader before the Background socket macro resolves Node::set.
#include "scene/shader.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader_nodes.h"
#include "util/hash.h"
#include "util/param.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <set>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace ba
{
using namespace ccl;
namespace
{
// Allocate and tag Cycles nodes on the sync thread. Only disjoint ranges
// of already-sized arrays are writable by the tasks below.
template<class F>
void populate_ranges(size_t count, size_t stride, bool parallel, const F &body)
{
  const tbb::blocked_range<size_t> all(0, count, (64 << 10) / stride);
  if (parallel && count * stride >= (1u << 20))
    tbb::parallel_for(all, body);
  else
    body(all);
}

void copy_buffer(void *dst, const void *src, size_t bytes, bool parallel)
{
  if (!bytes)
    return;
  populate_ranges(bytes, 1, parallel, [&](const auto &range) {
    std::memcpy(static_cast<char *>(dst) + range.begin(),
                static_cast<const char *>(src) + range.begin(), range.size());
  });
}

void write_normals(packed_normal *normals, Bytes bytes, bool parallel)
{
  require(bytes.size() % 12 == 0, "incomplete mesh normals");
  populate_ranges(bytes.size() / 12, 12, parallel, [&](const auto &range) {
    Reader r{bytes.subspan(range.begin() * 12, range.size() * 12)};
    for (size_t i = range.begin(); i != range.end(); ++i) {
      const float x = r.f32(), y = r.f32(), z = r.f32();
      require(x * x + y * y + z * z > 0, "zero mesh normal");
      const auto n = make_float3(x, y, z);
      normals[i] = packed_normal(std::abs(len_squared(n) - 1.0f) < 1e-6f ? n : normalize(n));
    }
  });
}

Transform transform(const Matrix &m)
{
  return make_transform(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11]);
}

uint32_t ray_mask(uint32_t bits)
{
  constexpr uint32_t flags[] = {PATH_RAY_VISIBILITY_CAMERA,         PATH_RAY_VISIBILITY_DIFFUSE,
                                PATH_RAY_VISIBILITY_GLOSSY,         PATH_RAY_VISIBILITY_TRANSMIT,
                                PATH_RAY_VISIBILITY_VOLUME_SCATTER, PATH_RAY_VISIBILITY_SHADOW};
  uint32_t result = 0;
  for (unsigned i = 0; i < std::size(flags); ++i)
    if (bits & (1u << i))
      result |= flags[i];
  return result;
}

Object *instance(Scene &scene, Geometry *geometry, const Instance &i, Object *existing = nullptr)
{
  auto *object = existing ? existing : scene.create_node<Object>();
  // Rebinding an instance can change its BLAS without changing its pose.
  if (existing && object->get_geometry() != geometry)
    object->tag_tfm_modified();
  object->set_geometry(geometry);
  object->name = ustring(i.name.c_str());
  object->set_color(make_float3(i.color[0], i.color[1], i.color[2]));
  object->set_alpha(i.color[3]);
  object->set_random_id(i.has_random_id ? i.random_id
                                      : hash_uint2(hash_string(i.name.c_str()), 0));
  object->set_dupli_generated(
      make_float3(i.dupli_generated[0], i.dupli_generated[1], i.dupli_generated[2]));
  object->set_tfm(transform(i.transform));
  object->set_visibility(ray_mask(i.visibility) | PATH_RAY_VISIBILITY_RAYCAST);
  object->attributes.clear();
  for (const auto &[attr_name, rgba] : i.object_attrs)
    object->attributes.emplace_back(ustring(attr_name.c_str()), TypeFloat4, 1, rgba.data());
  object->tag_update(&scene);
  return object;
}

// Blender's automatic texture space: center and half-extent in local space.
// Keep zero-width axes centered, including on planar meshes.
void generated(ccl::Mesh &mesh,
               const packed_float3 *positions,
               size_t count,
               bool parallel)
{
  float3 lo = positions[0], hi = positions[0];
  for (size_t i = 1; i < count; ++i) {
    lo = min(lo, float3(positions[i]));
    hi = max(hi, float3(positions[i]));
  }
  float3 scale = (hi - lo) * 0.5f;
  for (int axis = 0; axis < 3; ++axis)
    scale[axis] = 0.5f / (scale[axis] == 0 ? 1.0f : std::max(scale[axis], 1e-5f));
  const auto offset = (hi + lo) * 0.5f * scale - make_float3(0.5f);
  // Volume shaders normalize object-space positions at the ray sample,
  // rather than interpolating a surface vertex attribute.
  auto *matrix = mesh.attributes.add(ATTR_STD_GENERATED_TRANSFORM)->data_for_write<Transform>();
  *matrix = transform_translate(-offset) * transform_scale(scale);
  auto *out = mesh.attributes.add(ATTR_STD_GENERATED)->data_for_write<packed_float3>();
  populate_ranges(count, sizeof(packed_float3), parallel, [&](const auto &range) {
    for (size_t i = range.begin(); i != range.end(); ++i)
      out[i] = float3(positions[i]) * scale - offset;
  });
}

void light_shader(Scene &scene, ccl::Light *light, Shader *shader)
{
  shader->tag_used(&scene);
  ccl::array<Node *> shaders;
  shaders.push_back_slow(shader);
  light->set_used_shaders(shaders);
  light->set_use_mis(true);
  light->tag_update(&scene);
}

struct PreparedCloudAttribute {
  const NamedAttribute *source;
  ustring instancer;
  ustring object;
  ustring plain;
};

struct PreparedCloudAttributes {
  std::vector<std::pair<ustring, std::array<float, 4>>> parent;
  std::vector<PreparedCloudAttribute> extra;
  bool velocity = false;
  ustring velocity_instancer;
  ustring velocity_object;
  ustring velocity_plain;
};

PreparedCloudAttributes prepare_cloud_attributes(const InstanceCloudAsset &asset,
                                                 const Instance &parent)
{
  PreparedCloudAttributes result;
  for (const auto &[name, rgba] : parent.object_attrs)
    result.parent.emplace_back(ustring(name.c_str()), rgba);
  for (const auto &attr : asset.attributes) {
    result.extra.push_back({&attr,
                            ustring(("ba:.cycles.inst." + attr.name).c_str()),
                            ustring(("ba:.cycles.obj." + attr.name).c_str()),
                            ustring(("ba:" + attr.name).c_str())});
  }
  if (asset.flags & 4) {
    result.velocity = true;
    result.velocity_instancer = ustring("ba:.cycles.inst.velocity");
    result.velocity_object = ustring("ba:.cycles.obj.velocity");
    result.velocity_plain = ustring("ba:velocity");
  }
  return result;
}

Matrix read_local_matrix(Reader &r)
{
  Matrix m;
  for (auto &v : m)
    v = r.f32();
  return m;
}

void set_cloud_attributes(Object *object,
                          const PreparedCloudAttributes &prepared,
                          std::vector<Reader> &values,
                          float vx,
                          float vy,
                          float vz)
{
  object->attributes.clear();
  for (const auto &[name, rgba] : prepared.parent)
    object->attributes.emplace_back(name, TypeFloat4, 1, rgba.data());
  if (prepared.velocity) {
    std::array<float, 4> rgba{vx, vy, vz, 0.0f};
    object->attributes.emplace_back(prepared.velocity_instancer, TypeFloat4, 1, rgba.data());
    object->attributes.emplace_back(prepared.velocity_object, TypeFloat4, 1, rgba.data());
    object->attributes.emplace_back(prepared.velocity_plain, TypeFloat4, 1, rgba.data());
  }
  for (size_t i = 0; i < prepared.extra.size(); ++i) {
    const uint32_t components = prepared.extra[i].source->components;
    Reader &r = values[i];
    std::array<float, 4> rgba{};
    if (components == 1) {
      const float v = r.f32();
      require(std::isfinite(v), "invalid instance attribute value");
      rgba = {v, v, v, 1.0f};
    } else if (components == 3) {
      const float x = r.f32(), y = r.f32(), z = r.f32();
      require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z),
              "invalid instance attribute value");
      rgba = {x, y, z, 1.0f};
    } else {
      const float x = r.f32(), y = r.f32(), z = r.f32(), w = r.f32();
      require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && std::isfinite(w),
              "invalid instance attribute value");
      rgba = {x, y, z, w};
    }
    object->attributes.emplace_back(prepared.extra[i].instancer, TypeFloat4, 1, rgba.data());
    object->attributes.emplace_back(prepared.extra[i].object, TypeFloat4, 1, rgba.data());
    object->attributes.emplace_back(prepared.extra[i].plain, TypeFloat4, 1, rgba.data());
  }
}
} // namespace

Object *sync_instance(Scene &scene, Geometry *geometry, const Instance &i, Object *existing)
{
  return instance(scene, geometry, i, existing);
}

void clear_shader(Scene &scene, Shader *shader)
{
  shader->set_graph(std::make_unique<ShaderGraph>());
  shader->tag_update(&scene);
}

void remove_object(Scene &scene, Object *object)
{
  scene.delete_node(object);
}
void remove_geometry(Scene &scene, Geometry *geometry)
{
  scene.delete_node(geometry);
}
void remove_light(Scene &scene, Object *object)
{
  auto *light = static_cast<ccl::Light *>(object->get_geometry());
  scene.delete_node(object);
  scene.delete_node(light);
}

void remove_objects(Scene &scene, std::span<Object *const> objects)
{
  if (objects.empty())
    return;
  std::set<Object *> nodes;
  nodes.insert(objects.begin(), objects.end());
  scene.delete_nodes(nodes);
}

void sync_instance_cloud(Scene &scene,
                         Store &store,
                         const InstanceCloudAsset &asset,
                         Geometry *geometry,
                         const Instance &parent,
                         const Instance &previous,
                         const std::vector<float> *asset_times,
                         const std::vector<Matrix> *asset_transforms,
                         const Shutter &shutter,
                         bool rebuild,
                         bool motion_changed,
                         std::vector<Object *> &objects,
                         InstanceCloudChanges &changes)
{
  require(geometry != nullptr, "missing instance prototype geometry");
  const size_t count = asset.count;
  require(count > 0 && (rebuild || objects.size() == count), "invalid instance cloud count");
  const ustring shared_name(parent.name.c_str());
  const Transform parent_tfm = transform(parent.transform);
  const uint32_t visibility = ray_mask(parent.visibility) | PATH_RAY_VISIBILITY_RAYCAST;
  const float3 parent_color = make_float3(parent.color[0], parent.color[1], parent.color[2]);
  const float parent_alpha = parent.color[3];
  const uint32_t seed =
      parent.has_random_id ? parent.random_id : hash_string(parent.name.c_str());

  ccl::array<Transform> parent_motion;
  std::vector<float> time_offsets;
  bool motion_active = false;
  if (rebuild || motion_changed) {
    if (shutter.close > shutter.open) {
      if (asset_times && asset_transforms)
        parent_motion = asset_motion_poses(*asset_times, *asset_transforms, shutter);
      else
        parent_motion = motion_poses(store, parent.motion, shutter);
      if (parent_motion.size() < 2 && (asset.flags & 4)) {
        parent_motion.clear();
        parent_motion.resize(3);
        for (size_t i = 0; i < 3; ++i)
          parent_motion[i] = parent_tfm;
      }
      motion_active = parent_motion.size() > 1;
      if (motion_active) {
        const size_t steps = parent_motion.size();
        const float start = shutter.open * shutter.seconds_per_frame;
        const float end = shutter.close * shutter.seconds_per_frame;
        time_offsets.resize(steps);
        for (size_t i = 0; i < steps; ++i)
          time_offsets[i] = std::lerp(start, end, float(i) / float(steps - 1));
      }
    }
  }
  const bool visibility_changed = previous.visibility != parent.visibility;
  const bool rays_changed = previous.rays != parent.rays;
  if (visibility_changed || rays_changed)
    changes.structural = true;

  if (rebuild) {
    if (objects.size() > count) {
      remove_objects(scene,
                     std::span<Object *const>(objects.data() + count, objects.size() - count));
      changes.removed = uint32_t(objects.size() - count);
      changes.structural = true;
      objects.resize(count);
    }
    const size_t kept = objects.size();
    if (objects.size() < count) {
      objects.resize(count);
      for (size_t i = kept; i < count; ++i)
        objects[i] = scene.create_node<Object>();
      changes.added = uint32_t(count - kept);
      changes.structural = true;
    }
    const bool flags_random = asset.flags & 1;
    const bool flags_color = asset.flags & 2;
    const bool flags_velocity = asset.flags & 4;
    PreparedCloudAttributes prepared = prepare_cloud_attributes(asset, parent);
    std::vector<Reader> attr_values;
    attr_values.reserve(prepared.extra.size());
    for (const auto &attr : prepared.extra)
      attr_values.push_back(Reader{attr.source->values});
    Reader transforms{asset.transforms};
    Reader random_ids{asset.random_ids};
    Reader colors{asset.colors};
    Reader velocities{asset.velocities};
    bool rebound = false;
    bool motion_resized = false;
    for (size_t i = 0; i < count; ++i) {
      Object *object = objects[i];
      const Matrix local = read_local_matrix(transforms);
      const Transform local_tfm = transform(local);
      if (object->get_geometry() != geometry) {
        if (i < kept)
          object->tag_tfm_modified();
        object->set_geometry(geometry);
        if (i < kept)
          rebound = true;
      }
      object->name = shared_name;
      object->set_tfm(parent_tfm * local_tfm);
      float vx = 0.0f, vy = 0.0f, vz = 0.0f;
      if (flags_velocity) {
        vx = velocities.f32();
        vy = velocities.f32();
        vz = velocities.f32();
        require(std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz),
                "invalid instance velocity");
      }
      if (flags_color) {
        const float r = colors.f32(), g = colors.f32(), b = colors.f32(), a = colors.f32();
        require(std::isfinite(r) && std::isfinite(g) && std::isfinite(b) && std::isfinite(a),
                "invalid instance color");
        object->set_color(make_float3(r, g, b));
        object->set_alpha(a);
      } else {
        object->set_color(parent_color);
        object->set_alpha(parent_alpha);
      }
      object->set_random_id(flags_random ? random_ids.u32() : hash_uint2(seed, uint32_t(i)));
      object->set_dupli_generated(make_float3(0, 0, 0));
      object->set_visibility(visibility);
      set_cloud_attributes(object, prepared, attr_values, vx, vy, vz);
      if (motion_active) {
        ccl::array<Transform> inst_motion(parent_motion.size());
        for (size_t s = 0; s < parent_motion.size(); ++s) {
          Matrix shifted = local;
          if (flags_velocity) {
            shifted[3] += vx * time_offsets[s];
            shifted[7] += vy * time_offsets[s];
            shifted[11] += vz * time_offsets[s];
          }
          inst_motion[s] = parent_motion[s] * transform(shifted);
        }
        if (object->get_motion() != inst_motion) {
          if (object->get_motion().size() != inst_motion.size())
            motion_resized = true;
          object->set_motion(inst_motion);
        }
      } else if (!object->get_motion().empty()) {
        if (object->get_motion().size() != 0)
          motion_resized = true;
        ccl::array<Transform> inst_motion;
        object->set_motion(inst_motion);
      }
      apply_rays(scene, object, parent.rays, false);
      object->tag_update(&scene);
    }
    if (motion_resized)
      scene.object_manager->tag_update(&scene, ObjectManager::UPDATE_ALL);
    if (rebound)
      changes.structural = true;
    changes.updated = uint32_t(kept);
    return;
  }

  const bool tfm_changed = previous.transform != parent.transform;
  const bool color_changed = !(asset.flags & 2) && previous.color != parent.color;
  const bool name_changed = previous.name != parent.name;
  const bool random_changed = !(asset.flags & 1) &&
                              (previous.has_random_id != parent.has_random_id ||
                               previous.random_id != parent.random_id ||
                               previous.name != parent.name);
  const bool attrs_changed = previous.object_attrs != parent.object_attrs;
  const bool read_transforms = tfm_changed || (motion_changed && motion_active);
  const bool need_velocity =
      (asset.flags & 4) && (attrs_changed || (motion_changed && motion_active));
  if (!tfm_changed && !visibility_changed && !rays_changed && !color_changed &&
      !name_changed && !random_changed && !attrs_changed && !motion_changed)
    return;
  PreparedCloudAttributes prepared;
  std::vector<Reader> attr_values;
  if (attrs_changed) {
    prepared = prepare_cloud_attributes(asset, parent);
    attr_values.reserve(prepared.extra.size());
    for (const auto &attr : prepared.extra)
      attr_values.push_back(Reader{attr.source->values});
  }
  Reader transforms{read_transforms ? asset.transforms : Bytes{}};
  Reader velocities{need_velocity ? asset.velocities : Bytes{}};
  bool motion_resized = false;
  for (size_t i = 0; i < count; ++i) {
    Object *object = objects[i];
    Matrix local{};
    if (read_transforms)
      local = read_local_matrix(transforms);
    if (tfm_changed)
      object->set_tfm(parent_tfm * transform(local));
    if (visibility_changed)
      object->set_visibility(visibility);
    if (rays_changed)
      apply_rays(scene, object, parent.rays, false);
    if (color_changed) {
      object->set_color(parent_color);
      object->set_alpha(parent_alpha);
    }
    if (name_changed)
      object->name = shared_name;
    if (random_changed)
      object->set_random_id(hash_uint2(seed, uint32_t(i)));
    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    if (need_velocity) {
      vx = velocities.f32();
      vy = velocities.f32();
      vz = velocities.f32();
      require(std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz),
              "invalid instance velocity");
    }
    if (attrs_changed)
      set_cloud_attributes(object, prepared, attr_values, vx, vy, vz);
    if (motion_changed) {
      if (motion_active) {
        ccl::array<Transform> inst_motion(parent_motion.size());
        for (size_t s = 0; s < parent_motion.size(); ++s) {
          Matrix shifted = local;
          if (asset.flags & 4) {
            shifted[3] += vx * time_offsets[s];
            shifted[7] += vy * time_offsets[s];
            shifted[11] += vz * time_offsets[s];
          }
          inst_motion[s] = parent_motion[s] * transform(shifted);
        }
        if (object->get_motion() != inst_motion) {
          if (object->get_motion().size() != inst_motion.size())
            motion_resized = true;
          object->set_motion(inst_motion);
        }
      } else if (!object->get_motion().empty()) {
        motion_resized = true;
        ccl::array<Transform> inst_motion;
        object->set_motion(inst_motion);
      }
    }
    object->tag_update(&scene);
  }
  if (motion_resized)
    scene.object_manager->tag_update(&scene, ObjectManager::UPDATE_ALL);
  changes.updated = uint32_t(objects.size());
}

ccl::Mesh *sync_mesh(Scene &scene, const Mesh &m, ccl::Mesh *existing,
                     const MeshUpdateMask &update)
{
  auto *mesh = existing ? existing : scene.create_node<ccl::Mesh>();
  const bool parallel = !std::getenv("BA_CYCLES_SERIAL");
  if (update.in_place && existing) {
    auto *verts = mesh->get_position_for_write();
    copy_buffer(verts, m.p.data(), m.p.size(), parallel);
    mesh->tag_position_modified();
    if (update.normals_changed) {
      const AttributeStandard std_kind =
          m.corner_normals ? ATTR_STD_CORNER_NORMAL : ATTR_STD_VERTEX_NORMAL;
      if (m.n.empty()) {
        mesh->attributes.remove(ATTR_STD_VERTEX_NORMAL);
        mesh->attributes.remove(ATTR_STD_CORNER_NORMAL);
      } else {
        auto *attr = mesh->attributes.find(std_kind);
        if (!attr)
          attr = mesh->attributes.add(std_kind);
        write_normals(attr->data_for_write<packed_normal>(), m.n, parallel);
        attr->modified = true;
      }
    }
    for (const auto &name : update.changed_colors) {
      const auto it = m.colors.find(name);
      if (it == m.colors.end())
        continue;
      const auto &[corners, data, _hash] = it->second;
      auto *attr = mesh->attributes.find(ustring(name.c_str()));
      if (!attr)
        continue;
      if (corners && name.starts_with("ba:.cycles.uv.")) {
        require(data.size() % 16 == 0, "invalid UV attribute size");
        auto *dst = attr->data_for_write<float2>();
        const size_t count = data.size() / 16;
        populate_ranges(count, sizeof(float2), parallel, [&](const auto &range) {
          Reader r{data.subspan(range.begin() * 16, range.size() * 16)};
          for (size_t i = range.begin(); i != range.end(); ++i) {
            const float x = r.f32(), y = r.f32();
            r.f32();
            r.f32();
            dst[i] = make_float2(x, y);
          }
        });
      } else {
        copy_buffer(attr->data_for_write<float4>(), data.data(), data.size(), parallel);
      }
      attr->modified = true;
    }
    if (m.generated) {
      generated(*mesh, verts, m.vertices, parallel);
      mesh->attributes.find(ATTR_STD_GENERATED)->modified = true;
    }
    mesh->tag_update(&scene, false);
    return mesh;
  }
  if (existing)
    mesh->clear(true);
  ccl::array<Node *> shaders;
  for (auto *shader : m.shaders) {
    shader->tag_used(&scene);
    shaders.push_back_slow(shader);
  }
  mesh->set_used_shaders(shaders);
  mesh->resize_mesh(m.vertices, m.triangles);
  auto *verts = mesh->attributes.find(ATTR_STD_POSITION)->data_for_write<packed_float3>();
  static_assert(sizeof(packed_float3) == 12 && sizeof(float2) == 8 && sizeof(int) == 4);
  copy_buffer(verts, m.p.data(), m.p.size(), parallel);
  copy_buffer(mesh->get_triangles().data(), m.i.data(), m.i.size(), parallel);
  auto *material = mesh->get_shader().data();
  if (m.material.empty())
    std::fill_n(material, m.triangles, 0);
  else
    copy_buffer(material, m.material.data(), m.material.size(), parallel);
  auto *smooth = mesh->get_smooth().data();
  populate_ranges(m.triangles, 1, parallel, [&](const auto &range) {
    for (size_t i = range.begin(); i != range.end(); ++i)
      smooth[i] = !m.flags.empty() && (m.flags[i] & 1);
  });
  if (!m.n.empty()) {
    auto *normals =
        mesh->attributes.add(m.corner_normals ? ATTR_STD_CORNER_NORMAL : ATTR_STD_VERTEX_NORMAL)
            ->data_for_write<packed_normal>();
    // Blender packs its already normalized mesh normals directly. A
    // second normalization can round to the adjacent octahedral cell.
    write_normals(normals, m.n, parallel);
  }
  if (!m.uv.empty()) {
    auto *uv = mesh->attributes.add(ATTR_STD_UV, ustring("UVMap"))->data_for_write<float2>();
    copy_buffer(uv, m.uv.data(), m.uv.size(), parallel);
  }
  for (const auto &[name, color] : m.colors) {
    const auto &[corners, data, _content_hash] = color;
    if (corners && name.starts_with("ba:.cycles.uv.")) {
      require(data.size() % 16 == 0, "invalid UV attribute size");
      auto *attr = mesh->attributes.add(ustring(name.c_str()), TypeFloat2, ATTR_ELEMENT_CORNER);
      auto *dst = attr->data_for_write<float2>();
      const size_t count = data.size() / 16;
      populate_ranges(count, sizeof(float2), parallel, [&](const auto &range) {
        Reader r{data.subspan(range.begin() * 16, range.size() * 16)};
        for (size_t i = range.begin(); i != range.end(); ++i) {
          const float x = r.f32(), y = r.f32();
          r.f32();
          r.f32();
          dst[i] = make_float2(x, y);
        }
      });
    } else {
      auto *attr = mesh->attributes.add(ustring(name.c_str()), TypeRGBA,
                                        corners ? ATTR_ELEMENT_CORNER : ATTR_ELEMENT_VERTEX);
      static_assert(sizeof(float4) == 16);
      copy_buffer(attr->data_for_write<float4>(), data.data(), data.size(), parallel);
    }
  }
  if (m.generated)
    generated(*mesh, verts, m.vertices, parallel);
  // Always tag both newly created and updated meshes in persistent live sessions
  // so Cycles refreshes custom attributes and geometry buffers across scene swaps.
  mesh->tag_update(&scene, true);
  return mesh;
}

void add_camera(Scene &scene, const Camera &c, const Matrix &m, int w, int h,
                float pixel_aspect_x, float pixel_aspect_y, bool is_pano, uint8_t pano_type,
                float fisheye_fov, float fisheye_lens)
{
  auto *cam = scene.camera;
  cam->set_full_width(w);
  cam->set_full_height(h);
  const float aw = float(w) * pixel_aspect_x;
  const float ah = float(h) * pixel_aspect_y;
  const bool horizontal = c.fit == 0 ? aw > ah : c.fit == 1;
  const float sensor = c.fit == 2 ? c.sensor_y : c.sensor_x;
  float ratio = horizontal ? aw / ah : ah / aw;
  float2 extent = horizontal ? make_float2(ratio, 1) : make_float2(1, ratio);
  cam->set_camera_type(CAMERA_PERSPECTIVE);
  const bool ortho = c.projection == 2;
  if (ortho) {
    extent *= c.ortho / (ratio * 2);
    ratio = c.ortho / 2;
    cam->set_camera_type(CAMERA_ORTHOGRAPHIC);
  } else if (is_pano) {
    cam->set_camera_type(CAMERA_PANORAMA);
    cam->set_panorama_type(PanoramaType(pano_type));
    cam->set_fisheye_fov(fisheye_fov);
    cam->set_fisheye_lens(fisheye_lens);
    cam->set_sensorwidth(c.sensor_x);
    cam->set_sensorheight(c.sensor_y);
  }
  const auto offset = 2 * ratio * make_float2(c.shift_x, c.shift_y);
  cam->set_viewplane_left(offset.x - extent.x);
  cam->set_viewplane_right(offset.x + extent.x);
  cam->set_viewplane_bottom(offset.y - extent.y);
  cam->set_viewplane_top(offset.y + extent.y);
  cam->set_fov(2 * atanf((.5f * sensor) / c.lens / ratio));
  if (c.fstop > 0) {
    const float fstop = std::max(c.fstop, 1e-5f);
    const float aperture = ortho ? 1.0f / (2.0f * fstop) : (c.lens * 1e-3f) / (2.0f * fstop);
    require(std::isfinite(aperture) && std::isfinite(aperture / c.aperture_ratio), "invalid camera aperture");
    cam->set_aperturesize(aperture);
    cam->set_focaldistance(std::max(c.focus, 1e-5f));
    cam->set_blades(c.blades);
    cam->set_bladesrotation(c.blade_rotation);
    cam->set_aperture_ratio(c.aperture_ratio);
  } else {
    cam->set_aperturesize(0.0f);
    cam->set_focaldistance(0.0f);
    cam->set_blades(0);
    cam->set_bladesrotation(0.0f);
    cam->set_aperture_ratio(1.0f);
  }
  cam->set_matrix(transform_clear_scale(transform(m) * transform_scale(1, 1, -1)));
  cam->set_nearclip(c.near_clip);
  cam->set_farclip(c.far_clip);
  cam->tag_modified();
}

Object *add_light(Scene &scene, const Light &l, const Instance &i, Shader *&shader)
{
  ccl::Light *light;
  if (l.kind == 2) {
    auto *sun = scene.create_light_node<SunLight>();
    sun->set_angle(l.sun_angle);
    light = sun;
  } else if (l.kind == 4) {
    auto *area = scene.create_light_node<AreaLight>();
    area->set_sizeu(l.size_x);
    area->set_sizev(l.size_y);
    area->set_ellipse(l.flags & 1);
    light = area;
  } else {
    PointLight *point;
    if (l.kind == 3) {
      auto *spot = scene.create_light_node<SpotLight>();
      spot->set_angle(l.spot_angle);
      spot->set_smooth(l.blend);
      point = spot;
    } else {
      point = scene.create_light_node<PointLight>();
    }
    point->set_radius(l.radius);
    // Blender's default LA_USE_SOFT_FALLOFF mode turns off sphere emission.
    point->set_is_sphere(!(l.flags & 1));
    light = point;
  }
  // Cycles converts power (sun: irradiance) in copy_to_kernel. Its default
  // light shader is dark, so install BlenderSync's unit white emission.
  light->set_strength(make_float3(l.rgb[0], l.rgb[1], l.rgb[2]) * l.energy);
  light->set_normalize(!(l.flags & 2));
  if (!shader) {
    auto g = std::make_unique<ShaderGraph>();
    auto *e = g->create_node<EmissionNode>();
    e->set_strength(1);
    e->set_color(one_float3());
    g->connect(e->output("Emission"), g->output()->input("Surface"));
    shader = scene.create_node<Shader>();
    shader->set_graph(std::move(g));
    shader->tag_update(&scene);
  }
  light_shader(scene, light, shader);
  return instance(scene, light, i);
}

Object *add_world(Scene &scene, Shader *sh, uint32_t visibility, bool mis, int resolution,
                  bool cast_shadow, int max_bounces, bool use_caustics)
{
  if (sh)
    sh->tag_used(&scene);
  scene.background->set_shader(sh);
  scene.background->set_visibility(ray_mask(visibility));
  scene.background->tag_update(&scene);
  if (!sh)
    return nullptr;
  auto *light = scene.create_light_node<BackgroundLight>();
  light->set_map_resolution(resolution);
  light_shader(scene, light, sh);
  light->set_use_mis(mis);
  light->set_cast_shadow(cast_shadow);
  light->set_max_bounces(max_bounces);
  light->set_use_caustics(use_caustics);
  auto *object = instance(scene, light, Instance{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, visibility});
  object->set_is_shadow_catcher(true);
  return object;
}
} // namespace ba
