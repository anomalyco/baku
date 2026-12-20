#include "bsg_reader.h"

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

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ba
{
using namespace ccl;
namespace
{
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
  object->set_random_id(hash_uint2(hash_string(i.name.c_str()), 0));
  object->set_tfm(transform(i.transform));
  object->set_visibility(ray_mask(i.visibility) | PATH_RAY_VISIBILITY_RAYCAST);
  object->tag_update(&scene);
  return object;
}

// Blender's automatic texture space: center and half-extent in local space.
// Keep zero-width axes centered, including on planar meshes.
void generated(ccl::Mesh &mesh, const packed_float3 *positions, size_t count)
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
  for (size_t i = 0; i < count; ++i)
    out[i] = float3(positions[i]) * scale - offset;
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

ccl::Mesh *sync_mesh(Scene &scene, const Mesh &m, ccl::Mesh *existing, bool positions_only)
{
  auto *mesh = existing ? existing : scene.create_node<ccl::Mesh>();
  if (positions_only) {
    auto *verts = mesh->get_position_for_write();
    std::memcpy(verts, m.p.data(), m.p.size());
    if (m.n.empty())
      mesh->attributes.remove(ATTR_STD_VERTEX_NORMAL);
    if (m.generated) {
      generated(*mesh, verts, m.vertices);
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
  std::memcpy(verts, m.p.data(), m.p.size());
  std::memcpy(mesh->get_triangles().data(), m.i.data(), m.i.size());
  auto *material = mesh->get_shader().data();
  if (m.material.empty())
    std::fill_n(material, m.triangles, 0);
  else
    std::memcpy(material, m.material.data(), m.material.size());
  auto *smooth = mesh->get_smooth().data();
  for (size_t i = 0; i < m.triangles; ++i)
    smooth[i] = !m.flags.empty() && (m.flags[i] & 1);
  if (!m.n.empty()) {
    auto *normals =
        mesh->attributes.add(m.corner_normals ? ATTR_STD_CORNER_NORMAL : ATTR_STD_VERTEX_NORMAL)
            ->data_for_write<packed_normal>();
    Reader r{m.n};
    while (!r.bytes.empty()) {
      const float x = r.f32(), y = r.f32(), z = r.f32();
      require(x * x + y * y + z * z > 0, "zero mesh normal");
      // Blender packs its already normalized mesh normals directly. A
      // second normalization can round to the adjacent octahedral cell.
      const auto n = make_float3(x, y, z);
      *normals++ = packed_normal(std::abs(len_squared(n) - 1.0f) < 1e-6f ? n : normalize(n));
    }
  }
  if (!m.uv.empty()) {
    auto *uv = mesh->attributes.add(ATTR_STD_UV, ustring("UVMap"))->data_for_write<float2>();
    std::memcpy(uv, m.uv.data(), m.uv.size());
  }
  for (const auto &[name, color] : m.colors) {
    const auto &[corners, data] = color;
    auto *attr = mesh->attributes.add(ustring(name.c_str()), TypeRGBA,
                                      corners ? ATTR_ELEMENT_CORNER : ATTR_ELEMENT_VERTEX);
    static_assert(sizeof(float4) == 16);
    std::memcpy(attr->data_for_write<float4>(), data.data(), data.size());
  }
  if (m.generated)
    generated(*mesh, verts, m.vertices);
  if (existing)
    mesh->tag_update(&scene, true);
  return mesh;
}

void add_camera(Scene &scene, const Camera &c, const Matrix &m, int w, int h)
{
  auto *cam = scene.camera;
  cam->set_full_width(w);
  cam->set_full_height(h);
  const bool horizontal = c.fit == 0 ? w > h : c.fit == 1;
  const float sensor = c.fit == 2 ? c.sensor_y : c.sensor_x;
  float ratio = horizontal ? float(w) / h : float(h) / w;
  float2 extent = horizontal ? make_float2(ratio, 1) : make_float2(1, ratio);
  cam->set_camera_type(CAMERA_PERSPECTIVE);
  const bool ortho = c.projection == 2;
  if (ortho) {
    extent *= c.ortho / (ratio * 2);
    ratio = c.ortho / 2;
    cam->set_camera_type(CAMERA_ORTHOGRAPHIC);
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

Object *add_world(Scene &scene, Shader *sh, uint32_t visibility, bool mis, int resolution)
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
  auto *object = instance(scene, light, Instance{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, 63});
  object->set_is_shadow_catcher(true);
  return object;
}
} // namespace ba
