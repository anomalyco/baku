#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace ba
{
namespace hair_detail
{
// Mirrors Blender 5.3 bke::curves_normals_point_domain_calc for the default
// curves settings used by saved Curves datablocks: resolution 12, non-cyclic,
// MINIMUM_TWIST normals. Knots/cyclic/tilt are not carried by BSG yet.
struct V3
{
  float x, y, z;
};

inline V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 mul(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 divide(V3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b)
{
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 normalize(V3 a)
{
  const float n = len(a);
  return n > 1e-17f ? divide(a, n) : V3{0, 0, 0};
}
inline bool is_zero(V3 a) { return a.x == 0.0f && a.y == 0.0f && a.z == 0.0f; }
inline bool is_zero_eps(V3 a, float eps)
{
  return std::abs(a.x) <= eps && std::abs(a.y) <= eps && std::abs(a.z) <= eps;
}
inline float safe_asinf(float x)
{
  return std::asin(std::max(-1.0f, std::min(1.0f, x)));
}
inline float angle_normalized(V3 v1, V3 v2)
{
  if (dot(v1, v2) >= 0.0f)
    return 2.0f * safe_asinf(len(sub(v1, v2)) / 2.0f);
  return 3.14159265358979323846f - 2.0f * safe_asinf(len(add(v1, v2)) / 2.0f);
}
inline V3 rotate_direction_around_axis(V3 direction, V3 axis, float angle)
{
  if (angle == 0.0f || is_zero_eps(direction, std::numeric_limits<float>::epsilon()))
    return direction;
  const V3 axis_scaled = mul(axis, dot(direction, axis));
  const V3 diff = sub(direction, axis_scaled);
  const V3 cr = cross(axis, diff);
  return add(add(axis_scaled, mul(diff, std::cos(angle))), mul(cr, std::sin(angle)));
}
inline V3 next_normal(V3 last_normal, V3 last_tangent, V3 current_tangent)
{
  if (is_zero(last_tangent) || is_zero(current_tangent))
    return last_normal;
  const float angle = angle_normalized(last_tangent, current_tangent);
  if (angle != 0.0f) {
    const V3 axis = normalize(cross(last_tangent, current_tangent));
    if (!is_zero(axis))
      return normalize(rotate_direction_around_axis(last_normal, axis, angle));
  }
  return last_normal;
}
inline bool delta_dir(V3 pos, V3 next, V3 &out)
{
  constexpr float eps = 1.0e-9f;
  const V3 delta = sub(next, pos);
  const float norm = len(delta);
  if (norm < eps)
    return false;
  out = divide(delta, norm);
  return true;
}
inline V3 direction_bisect(V3 pos, V3 next, V3 &other_dir, bool &is_equal)
{
  constexpr float eps = 1.0e-9f;
  const bool prev_equal = is_equal;
  const V3 next_delta = sub(next, pos);
  const float next_norm = len(next_delta);
  is_equal = next_norm < eps;
  if (is_equal)
    return other_dir;
  const V3 prev_dir = other_dir;
  other_dir = divide(next_delta, next_norm);
  if (prev_equal)
    return other_dir;
  const V3 tangent = add(prev_dir, other_dir);
  const float norm = len(tangent);
  if (norm < 0.6627619f) {
    if (norm < 2e-7f)
      return other_dir;
    const V3 binormal = cross(other_dir, prev_dir);
    const V3 normal = sub(other_dir, prev_dir);
    return normalize(cross(binormal, normal));
  }
  return divide(tangent, norm);
}
inline void calculate_tangents(const std::vector<V3> &positions, std::vector<V3> &tangents)
{
  const size_t n = positions.size();
  tangents.assign(n, V3{0, 0, 0});
  if (n == 0)
    return;
  if (n == 1) {
    tangents[0] = {0, 0, 1};
    return;
  }
  int first = -1;
  for (size_t i = 0; i + 1 < n; ++i) {
    if (delta_dir(positions[i], positions[i + 1], tangents[i])) {
      first = int(i);
      break;
    }
  }
  if (first == -1) {
    std::fill(tangents.begin(), tangents.end(), V3{0, 0, 1});
    return;
  }
  for (int i = 0; i < first; ++i)
    tangents[i] = tangents[first];
  V3 prev_delta = tangents[first];
  bool prev_equal = false;
  for (size_t i = size_t(first) + 1; i + 1 < n; ++i)
    tangents[i] = direction_bisect(positions[i], positions[i + 1], prev_delta, prev_equal);
  if (!delta_dir(positions[n - 2], positions[n - 1], tangents[n - 1]))
    tangents[n - 1] = prev_delta;
}
inline void calculate_normals_minimum(const std::vector<V3> &tangents,
                                      std::vector<V3> &normals)
{
  const size_t n = tangents.size();
  normals.resize(n);
  if (n == 0)
    return;
  const V3 first = tangents[0];
  if (std::abs(first.x) + std::abs(first.y) < 1e-4f)
    normals[0] = {1, 0, 0};
  else
    normals[0] = normalize(V3{first.y, -first.x, 0});
  for (size_t i = 1; i < n; ++i)
    normals[i] = next_normal(normals[i - 1], tangents[i - 1], tangents[i]);
}
inline V3 catmull_interpolate(V3 a, V3 b, V3 c, V3 d, float t)
{
  const float s = 1.0f - t;
  const float w0 = -t * s * s;
  const float w1 = 2.0f + t * t * (3.0f * t - 5.0f);
  const float w2 = 2.0f + s * s * (3.0f * s - 5.0f);
  const float w3 = -s * t * t;
  const V3 mixed = add(add(add(mul(a, w0), mul(b, w1)), mul(c, w2)), mul(d, w3));
  return mul(mixed, 0.5f);
}
inline void catmull_evaluated(const std::vector<V3> &src, std::vector<V3> &dst)
{
  constexpr size_t resolution = 12;
  const size_t n = src.size();
  if (n == 0) {
    dst.clear();
    return;
  }
  if (n == 1) {
    dst = src;
    return;
  }
  dst.resize((n - 1) * resolution + 1);
  auto segment = [&](V3 a, V3 b, V3 c, V3 d, V3 *out) {
    const float step = 1.0f / float(resolution);
    out[0] = b;
    for (size_t i = 1; i < resolution; ++i)
      out[i] = catmull_interpolate(a, b, c, d, float(i) * step);
  };
  if (n == 2) {
    segment(src[0], src[0], src[1], src[1], &dst[0]);
    dst.back() = src.back();
    return;
  }
  segment(src[0], src[0], src[1], src[2], &dst[0]);
  segment(src[n - 3], src[n - 2], src[n - 1], src[n - 1], &dst[(n - 2) * resolution]);
  for (size_t i = 1; i + 2 < n; ++i)
    segment(src[i - 1], src[i], src[i + 1], src[i + 2], &dst[i * resolution]);
  dst.back() = src.back();
}
inline std::vector<std::array<float, 3>> point_normals(
    const std::vector<std::array<float, 3>> &positions,
    const std::vector<uint32_t> &offsets,
    bool poly)
{
  std::vector<std::array<float, 3>> out(positions.size(), {0.0f, 0.0f, 0.0f});
  for (size_t curve = 0; curve + 1 < offsets.size(); ++curve) {
    const uint32_t start = offsets[curve], end = offsets[curve + 1];
    if (end <= start || end > positions.size())
      continue;
    const size_t n = end - start;
    std::vector<V3> control(n);
    for (size_t i = 0; i < n; ++i)
      control[i] = {positions[start + i][0], positions[start + i][1], positions[start + i][2]};
    const bool catmull = !poly && n >= 2;
    std::vector<V3> evaluated;
    if (catmull)
      catmull_evaluated(control, evaluated);
    else
      evaluated = control;
    std::vector<V3> tangents, normals;
    calculate_tangents(evaluated, tangents);
    calculate_normals_minimum(tangents, normals);
    for (size_t i = 0; i < n; ++i) {
      const V3 normal = catmull ? normals[i * 12] : normals[i];
      out[start + i] = {normal.x, normal.y, normal.z};
    }
  }
  return out;
}
} // namespace hair_detail
} // namespace ba
