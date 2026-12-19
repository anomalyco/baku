#include "motion.h"

#include "scene/camera.h"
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
    if (shutter.open == shutter.close || count == 1)
      return;

    const float start = shutter.open * shutter.seconds_per_frame;
    const float end = shutter.close * shutter.seconds_per_frame;
    const float eps = (end - start) * 1e-5f;
    require(samples.front() <= start + eps && samples.back() >= end - eps,
            "motion does not span shutter");
    const uint32_t n = count | 1u;
    for (uint32_t i = 0; i < n; ++i) {
      const float time = std::lerp(start, end, float(i) / (n - 1));
      auto it = std::lower_bound(samples.begin(), samples.end(), time);
      uint32_t b = std::clamp<uint32_t>(it - samples.begin(), 1, count - 1), a = b - 1;
      float weight = std::clamp((time - samples[a]) / (samples[b] - samples[a]), 0.f, 1.f);
      steps.push_back({a, b, weight});
    }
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
  ccl::array<Transform> result;
  for (auto [a, b, w] : motion.steps) {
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
} // namespace

void sync_shutter(Scene &scene, Shutter s)
{
  require(s.open <= 0 && s.close >= 0 && (s.open == 0 || s.close == 0 || s.open == -s.close) &&
              s.close - s.open <= 1024.f,
          "invalid shutter position or duration");
  scene.integrator->set_motion_blur(s.open != s.close);
  scene.camera->set_shuttertime(s.close - s.open);
  scene.camera->set_motion_position(s.open == s.close ? MOTION_POSITION_CENTER
                                    : s.open == 0     ? MOTION_POSITION_START
                                    : s.close == 0    ? MOTION_POSITION_END
                                                      : MOTION_POSITION_CENTER);
}

void sync_motion(Scene &scene, Object *obj, Store &store, Hash h, Shutter s)
{
  auto transforms = poses(store, h, s, false);
  if (obj->get_motion() != transforms) {
    obj->set_motion(transforms);
    obj->tag_update(&scene);
  }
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
                 bool changed, uint64_t &budget)
{
  auto *position = mesh->attributes.find(ATTR_STD_POSITION);
  if (h == Hash{}) {
    if (mesh->get_use_motion_blur()) {
      mesh->set_use_motion_blur(false);
      position->remove_motion();
      mesh->tag_update(&scene, true);
    }
    return;
  }
  Motion motion(store, h, s, 2);
  // The same small position slab can be referenced at every step of many
  // geometries. Charge the expanded storage, not just the on-wire payload.
  const uint64_t extra = motion.steps.empty() ? 0 : (motion.steps.size() - 1) * uint64_t(vertices);
  require(extra <= budget, "deformation budget exceeded");
  budget -= extra;
  std::vector<Bytes> streams;
  while (!motion.values.bytes.empty()) {
    auto input = store.stream(motion.values.hash(), 7, vertices);
    streams.push_back(input.bytes);
    if (changed)
      while (!input.bytes.empty())
        require(std::abs(input.f32()) <= 1e10f, "invalid deformation coordinate");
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
} // namespace ba
