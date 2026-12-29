#include "motion.h"

#include "scene/camera.h"
#include "scene/hair.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ba
{
using namespace ccl;
namespace
{
struct Step {
  uint32_t a, b;
  float weight;
};

std::vector<Step> steps_for(const std::vector<float> &samples, Shutter shutter)
{
  require(samples.size() >= 1 && samples.size() <= Object::MAX_MOTION_STEPS,
          "invalid motion sample count");
  std::vector<Step> steps;
  if (shutter.open == shutter.close || samples.size() == 1)
    return steps;
  const float start = shutter.open * shutter.seconds_per_frame;
  const float end = shutter.close * shutter.seconds_per_frame;
  const float eps = (end - start) * 1e-5f;
  require(samples.front() <= start + eps && samples.back() >= end - eps,
          "motion does not span shutter");
  const uint32_t count = uint32_t(samples.size());
  const uint32_t n = count | 1u;
  for (uint32_t i = 0; i < n; ++i) {
    const float time = std::lerp(start, end, float(i) / (n - 1));
    auto it = std::lower_bound(samples.begin(), samples.end(), time);
    uint32_t b = std::clamp<uint32_t>(it - samples.begin(), 1, count - 1), a = b - 1;
    float weight = std::clamp((time - samples[a]) / (samples[b] - samples[a]), 0.f, 1.f);
    steps.push_back({a, b, weight});
  }
  return steps;
}

// Cycles consumes uniformly spaced samples with an actual middle step. BSG1
// stores sample times in seconds; the render shutter is expressed in frames.
struct Motion {
  std::vector<Step> steps;
  Reader values;

  Motion(Store &store, Hash hash, Shutter shutter, uint32_t mode)
  {
    auto r = store.get(hash, 12);
    const auto count = r.u32();
    require(count && count <= Object::MAX_MOTION_STEPS && r.u32() == mode,
            "invalid motion mode or count");
    const auto open = r.f32(), close = r.f32();
    require(open <= 0 && close >= 0, "invalid motion interval");
    auto times = store.stream(r.hash(), 5, count);
    std::vector<float> samples;
    for (uint32_t i = 0; i < count; ++i) {
      float time = times.f32();
      require(time >= open && time <= close && (i == 0 || time > samples.back()),
              "invalid motion sample order");
      samples.push_back(time);
    }
    require(std::binary_search(samples.begin(), samples.end(), 0.f), "motion missing time zero");
    values = mode == 1 ? store.stream(r.hash(), 10, count) : store.stream(r.hash(), 1, count * 32);
    r.end();
    steps = steps_for(samples, shutter);
  }
};

// Matches ba_scene_graph::validate::determinant: the three affine rows are
// taken from the linear 3x3 part of the row-major 3x4 matrices.
double determinant(const Matrix &r0, const Matrix &r1, const Matrix &r2)
{
  const double a = r0[0], b = r0[1], c = r0[2];
  const double d = r1[4], e = r1[5], f = r1[6];
  const double g = r2[8], h = r2[9], i = r2[10];
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

void certify_interpolation(const Matrix &a, const Matrix &b)
{
  const double start = determinant(a, a, a);
  const double end = determinant(b, b, b);
  const double first = determinant(b, a, a) + determinant(a, b, a) + determinant(a, a, b);
  const double second = determinant(a, b, b) + determinant(b, a, b) + determinant(b, b, a);
  const double sign = start < 0.0 ? -1.0 : 1.0;
  require(end * sign > 0.0 && first * sign >= 0.0 && second * sign >= 0.0,
          "uncertified motion interpolation");
}

ccl::array<Transform> interpolate_poses(const std::vector<Matrix> &samples,
                                         const std::vector<Step> &steps, bool camera)
{
  ccl::array<Transform> result;
  for (auto [a, b, w] : steps) {
    Matrix m;
    for (size_t i = 0; i < m.size(); ++i)
      m[i] = std::lerp(samples[a][i], samples[b][i], w);
    auto tfm =
        make_transform(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11]);
    if (camera)
      tfm = transform_clear_scale(tfm * transform_scale(1, 1, -1));
    result.push_back_slow(tfm);
  }
  return result;
}

ccl::array<Transform> poses(Store &store, Hash h, Shutter s, bool camera)
{
  if (h == Hash{})
    return {};
  Motion motion(store, h, s, 1);
  std::vector<Matrix> samples;
  while (!motion.values.bytes.empty()) {
    auto matrix = motion.values.matrix();
    if (!samples.empty())
      certify_interpolation(samples.back(), matrix);
    samples.push_back(matrix);
  }
  return interpolate_poses(samples, motion.steps, camera);
}

ccl::array<Transform> asset_poses(const std::vector<float> &times,
                                  const std::vector<Matrix> &samples, Shutter s, bool camera)
{
  require(times.size() == samples.size() && times.size() >= 2 && times.size() <= Object::MAX_MOTION_STEPS,
          "invalid asset motion samples");
  return interpolate_poses(samples, steps_for(times, s), camera);
}
} // namespace

void certify_motion_transform(const Matrix &a, const Matrix &b)
{
  certify_interpolation(a, b);
}

void sync_shutter(Scene &scene, Shutter s)
{
  require(s.open <= 0 && s.close >= 0 && (s.open == 0 || s.close == 0 || s.open == -s.close),
          "invalid shutter position or duration");
  scene.integrator->set_motion_blur(s.open != s.close);
  scene.camera->set_shuttertime(s.close - s.open);
  scene.camera->set_motion_position(s.open == s.close ? MOTION_POSITION_CENTER
                                    : s.open == 0     ? MOTION_POSITION_START
                                    : s.close == 0    ? MOTION_POSITION_END
                                                      : MOTION_POSITION_CENTER);
}

static void set_object_motion(Scene &scene, Object *obj, ccl::array<Transform> transforms)
{
  if (obj->get_motion() == transforms)
    return;
  // Cycles packs all transforms into one buffer. Changing this count
  // moves the offsets of otherwise untouched objects. Rebuild the table
  // so they are decomposed again at their new offsets.
  if (obj->get_motion().size() != transforms.size())
    scene.object_manager->tag_update(&scene, ObjectManager::UPDATE_ALL);
  obj->set_motion(transforms);
  obj->tag_update(&scene);
}

ccl::array<Transform> motion_poses(Store &store, Hash h, Shutter s)
{
  return poses(store, h, s, false);
}

ccl::array<Transform> asset_motion_poses(const std::vector<float> &times,
                                         const std::vector<Matrix> &samples, Shutter s)
{
  return asset_poses(times, samples, s, false);
}

void sync_motion(Scene &scene, Object *obj, Store &store, Hash h, Shutter s)
{
  set_object_motion(scene, obj, poses(store, h, s, false));
}

void sync_camera_motion(Scene &scene, Store &store, Hash h, Shutter s)
{
  auto transforms = poses(store, h, s, true);
  if (scene.camera->get_motion() != transforms) {
    scene.camera->set_motion(transforms);
    scene.camera->tag_modified();
  }
}

void sync_deform(Scene &scene, ccl::Mesh *mesh, Store &store, Hash h, uint32_t vertices, Shutter s,
                 bool changed)
{
  auto *position = mesh->attributes.find(ATTR_STD_POSITION);
  if (h == Hash{}) {
    if (mesh->get_use_motion_blur()) {
      mesh->set_use_motion_blur(false);
      position->remove_motion();
      if (auto *normal = mesh->attributes.find(ATTR_STD_VERTEX_NORMAL))
        normal->remove_motion();
      mesh->tag_update(&scene, true);
    }
    return;
  }
  Motion motion(store, h, s, 2);
  std::vector<Bytes> streams;
  while (!motion.values.bytes.empty()) {
    auto input = store.stream(motion.values.hash(), 7, vertices);
    streams.push_back(input.bytes);
    if (changed)
      while (!input.bytes.empty())
        input.f32();
  }
  if (!changed)
    return;
  // Since Cycles 5.3 the center and off-center positions belong to the
  // same attribute. Its storage order differs from chronological order.
  position->remove_motion();
  const auto n = uint32_t(motion.steps.size());
  mesh->set_use_motion_blur(n > 1);
  mesh->set_motion_steps(std::max(n, 1u));
  if (n) {
    position->add_motion(mesh);
    for (uint32_t i = 0; i < n; ++i) {
      auto [a, b, w] = motion.steps[i];
      auto *dst = position->data_for_write<packed_float3>(position->time_step_to_attr_step(i, n));
      if (w == 0 || w == 1) {
        std::memcpy(dst, streams[w == 0 ? a : b].data(), size_t(vertices) * 12);
      } else {
        Reader left{streams[a]}, right{streams[b]};
        for (uint32_t j = 0; j < vertices; j++) {
          auto component = [&] { return std::lerp(left.f32(), right.f32(), w); };
          float x = component(), y = component(), z = component();
          dst[j] = make_float3(x, y, z);
        }
      }
    }
  }
  mesh->tag_update(&scene, true);
}

void sync_strand_deform(Scene &scene, Hair *hair, Store &store, Hash h, uint32_t vertices, Shutter s)
{
  const size_t keys = hair->num_keys();
  require(size_t(vertices) == keys * 2, "strand motion does not match its proxy");
  Motion motion(store, h, s, 2);
  std::vector<Bytes> streams;
  while (!motion.values.bytes.empty())
    streams.push_back(store.stream(motion.values.hash(), 7, vertices).bytes);
  auto *position = hair->attributes.find(ATTR_STD_POSITION);
  position->remove_motion();
  const auto n = uint32_t(motion.steps.size());
  hair->set_use_motion_blur(n > 1);
  hair->set_motion_steps(std::max(n, 1u));
  if (n) {
    position->add_motion(hair);
    for (uint32_t i = 0; i < n; ++i) {
      auto [a, b, w] = motion.steps[i];
      auto *dst = position->data_for_write<packed_float3>(position->time_step_to_attr_step(i, n));
      Reader left{streams[a]}, right{streams[b]};
      const auto point = [](Reader &r) {
        const float x0 = r.f32(), y0 = r.f32(), z0 = r.f32();
        const float x1 = r.f32(), y1 = r.f32(), z1 = r.f32();
        return make_float3((x0 + x1) * 0.5f, (y0 + y1) * 0.5f, (z0 + z1) * 0.5f);
      };
      for (size_t j = 0; j < keys; ++j) {
        const float3 p = point(left), q = point(right);
        dst[j] = p + (q - p) * w;
      }
    }
  }
  hair->tag_update(&scene, true);
}

void sync_asset_motion(Scene &scene, Object *obj, const std::vector<float> &times,
                       const std::vector<Matrix> &samples, Shutter s)
{
  set_object_motion(scene, obj, asset_poses(times, samples, s, false));
}

void sync_asset_camera_motion(Scene &scene, const std::vector<float> &times,
                              const std::vector<Matrix> &samples, Shutter s)
{
  auto transforms = asset_poses(times, samples, s, true);
  if (scene.camera->get_motion() != transforms) {
    scene.camera->set_motion(transforms);
    scene.camera->tag_modified();
  }
}

void sync_asset_deform(Scene &scene, ccl::Geometry *mesh, const std::vector<float> &times,
                       const std::vector<float> &positions, const std::vector<float> &normals,
                       uint32_t vertices, uint32_t corners, Shutter s)
{
  require(times.size() >= 2 && times.size() <= Object::MAX_MOTION_STEPS && vertices > 0 &&
              positions.size() == times.size() * size_t(vertices) * 3,
          "invalid asset deformation samples");
  auto steps = steps_for(times, s);
  auto *position = mesh->attributes.find(ATTR_STD_POSITION);
  require(position != nullptr, "missing mesh positions");
  if (!steps.empty())
    for (float v : positions)
      require(std::isfinite(v), "invalid deformation coordinate");
  position->remove_motion();
  const auto n = uint32_t(steps.size());
  mesh->set_use_motion_blur(n > 1);
  mesh->set_motion_steps(std::max(n, 1u));
  // Blender moves whichever normal domain the mesh shades with. Cycles
  // drops static corner normals that have no motion steps of their own.
  for (auto type : {ATTR_STD_VERTEX_NORMAL, ATTR_STD_CORNER_NORMAL})
    if (auto *attr = mesh->attributes.find(type))
      attr->remove_motion();
  auto *normal = mesh->attributes.find(corners ? ATTR_STD_CORNER_NORMAL : ATTR_STD_VERTEX_NORMAL);
  const uint32_t shaded = corners ? corners : vertices;
  if (corners && (!normal || !mesh->is_mesh() ||
                  size_t(corners) != static_cast<ccl::Mesh *>(mesh)->num_triangles() * 3))
    normal = nullptr;
  if (n) {
    position->add_motion(mesh);
    if (normal && !normals.empty()) {
      require(normals.size() == times.size() * size_t(shaded) * 3,
              "invalid motion normals");
      normal->add_motion(mesh);
    } else {
      normal = nullptr;
    }
    for (uint32_t i = 0; i < n; ++i) {
      auto [a, b, w] = steps[i];
      const auto step = position->time_step_to_attr_step(i, n);
      auto *dst = position->data_for_write<packed_float3>(step);
      auto *dst_n = normal ? normal->data_for_write<packed_normal>(step) : nullptr;
      auto sample = [&](const std::vector<float> &data, size_t count, size_t j) {
        auto value = [&](size_t c) {
          return std::lerp(data[(size_t(a) * count + j) * 3 + c],
                           data[(size_t(b) * count + j) * 3 + c], w);
        };
        return make_float3(value(0), value(1), value(2));
      };
      for (uint32_t j = 0; j < vertices; ++j)
        dst[j] = sample(positions, vertices, j);
      if (dst_n)
        for (uint32_t j = 0; j < shaded; ++j)
          dst_n[j] = packed_normal(sample(normals, shaded, j));
    }
  }
  mesh->tag_update(&scene, true);
}
} // namespace ba
