#include "bake.h"
#include "snapshot.h"
#include "cycles_limits.h"
#include "scene/shader.h"
#include "scene/background.h"
#include "scene/bake.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "session/output_driver.h"
#include "session/session.h"
#ifdef _MSC_VER
using uint = unsigned int;
#endif
#include "mikktspace.hh"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace ba
{
using namespace ccl;
namespace
{

struct SwizzleAxis {
  int index;
  float sign;
};

SwizzleAxis parse_swizzle(const std::string &token)
{
  if (token == "POS_X")
    return {0, +1.0f};
  if (token == "POS_Y")
    return {1, +1.0f};
  if (token == "POS_Z")
    return {2, +1.0f};
  if (token == "NEG_X")
    return {0, -1.0f};
  if (token == "NEG_Y")
    return {1, -1.0f};
  if (token == "NEG_Z")
    return {2, -1.0f};
  require(false, "invalid bake normal swizzle");
  return {0, +1.0f};
}

std::vector<float3> compute_smooth_vertex_normals(const ccl::Mesh *mesh)
{
  const auto *verts = mesh->get_position();
  const auto &tris = mesh->get_triangles();
  const int num_verts = int(mesh->num_verts());
  const int num_tris = mesh->num_triangles();
  std::vector<float3> accum(num_verts, zero_float3());
  for (int t = 0; t < num_tris; ++t) {
    const int i0 = tris[t * 3 + 0];
    const int i1 = tris[t * 3 + 1];
    const int i2 = tris[t * 3 + 2];
    const float3 p0 = float3(verts[i0]);
    const float3 p1 = float3(verts[i1]);
    const float3 p2 = float3(verts[i2]);
    const float3 fn = cross(p1 - p0, p2 - p0);
    accum[i0] += fn;
    accum[i1] += fn;
    accum[i2] += fn;
  }
  for (auto &n : accum) {
    const float l = len(n);
    n = l > 1e-12f ? (n / l) : make_float3(0.0f, 0.0f, 1.0f);
  }
  return accum;
}

float3 tri_face_normal(const ccl::Mesh *mesh, int tri)
{
  const auto *verts = mesh->get_position();
  const auto &tris = mesh->get_triangles();
  const float3 p0 = float3(verts[tris[tri * 3 + 0]]);
  const float3 p1 = float3(verts[tris[tri * 3 + 1]]);
  const float3 p2 = float3(verts[tris[tri * 3 + 2]]);
  const float3 fn = cross(p1 - p0, p2 - p0);
  const float l = len(fn);
  return l > 1e-12f ? (fn / l) : make_float3(0.0f, 0.0f, 1.0f);
}

struct BakeNormals {
  const packed_normal *vertex_normal = nullptr;
  const packed_normal *corner_normal = nullptr;
  std::vector<float3> fallback_vertex;

  explicit BakeNormals(const ccl::Mesh *mesh)
  {
    if (auto *attr = mesh->attributes.find(ATTR_STD_CORNER_NORMAL))
      corner_normal = attr->data<packed_normal>();
    if (auto *attr = mesh->attributes.find(ATTR_STD_VERTEX_NORMAL))
      vertex_normal = attr->data<packed_normal>();
    if (!vertex_normal)
      fallback_vertex = compute_smooth_vertex_normals(mesh);
  }

  float3 corner(const ccl::Mesh *mesh, int tri, int vert_in_tri, bool force_smooth) const
  {
    const bool smooth = force_smooth || mesh->get_smooth()[tri];
    if (!smooth)
      return tri_face_normal(mesh, tri);
    if (!force_smooth && corner_normal)
      return corner_normal[tri * 3 + vert_in_tri].decode();
    const int vi = mesh->get_triangles()[tri * 3 + vert_in_tri];
    if (vertex_normal)
      return vertex_normal[vi].decode();
    return fallback_vertex[vi];
  }
};

struct MikkBakeWrapper {
  const ccl::Mesh *mesh;
  const BakeNormals &normals;
  const float2 *uv;
  std::vector<float3> &tangents;
  std::vector<float> &signs;

  int GetNumFaces() { return mesh->num_triangles(); }
  int GetNumVerticesOfFace(const int) { return 3; }
  bool has_uv() const { return uv != nullptr; }

  mikk::float3 GetPosition(const int face_num, const int vert_num)
  {
    const int vi = mesh->get_triangles()[face_num * 3 + vert_num];
    const float3 p = float3(mesh->get_position()[vi]);
    return mikk::float3(p.x, p.y, p.z);
  }

  mikk::float3 GetTexCoord(const int face_num, const int vert_num)
  {
    if (uv) {
      const float2 st = uv[face_num * 3 + vert_num];
      return mikk::float3(st.x, st.y, 1.0f);
    }
    const int vi = mesh->get_triangles()[face_num * 3 + vert_num];
    const float3 p = float3(mesh->get_position()[vi]);
    return mikk::float3(p.x, p.y, 1.0f);
  }

  mikk::float3 GetNormal(const int face_num, const int vert_num)
  {
    const float3 n = normals.corner(mesh, face_num, vert_num, false);
    return mikk::float3(n.x, n.y, n.z);
  }

  void SetTangentSpace(const int face_num, const int vert_num, mikk::float3 T, bool orientation)
  {
    const int ci = face_num * 3 + vert_num;
    tangents[ci] = make_float3(T.x, T.y, T.z);
    signs[ci] = orientation ? 1.0f : -1.0f;
  }
};

// Fast local-space triangle AABB BVH for selected-to-active ray projection.
struct TriBvh {
  struct Node {
    float3 bmin, bmax;
    int left = -1;
    int right = -1;
    int start = 0;
    int count = 0;
  };

  const ccl::Mesh *mesh = nullptr;
  std::vector<int> order;
  std::vector<Node> nodes;

  void build(const ccl::Mesh *m)
  {
    mesh = m;
    const int n = m->num_triangles();
    order.resize(n);
    std::iota(order.begin(), order.end(), 0);
    nodes.clear();
    if (n == 0)
      return;
    nodes.reserve(size_t(n) * 2);
    const auto *verts = m->get_position();
    const auto &tris = m->get_triangles();
    std::vector<float3> tmin(n), tmax(n), tcen(n);
    for (int t = 0; t < n; ++t) {
      const float3 p0 = float3(verts[tris[t * 3 + 0]]);
      const float3 p1 = float3(verts[tris[t * 3 + 1]]);
      const float3 p2 = float3(verts[tris[t * 3 + 2]]);
      tmin[t] = min(p0, min(p1, p2));
      tmax[t] = max(p0, max(p1, p2));
      tcen[t] = (tmin[t] + tmax[t]) * 0.5f;
    }
    auto build_rec = [&](auto &&self, int start, int count) -> int {
      const int idx = int(nodes.size());
      nodes.push_back({});
      float3 bmin = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
      float3 bmax = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
      float3 cmin = bmin, cmax = bmax;
      for (int i = start; i < start + count; ++i) {
        const int t = order[i];
        bmin = min(bmin, tmin[t]);
        bmax = max(bmax, tmax[t]);
        cmin = min(cmin, tcen[t]);
        cmax = max(cmax, tcen[t]);
      }
      nodes[idx].bmin = bmin;
      nodes[idx].bmax = bmax;
      if (count <= 4) {
        nodes[idx].start = start;
        nodes[idx].count = count;
        return idx;
      }
      const float3 ext = cmax - cmin;
      int axis = 0;
      if (ext.y > ext.x)
        axis = 1;
      if (ext.z > (axis == 0 ? ext.x : ext.y))
        axis = 2;
      const float span = axis == 0 ? ext.x : (axis == 1 ? ext.y : ext.z);
      if (span <= 1e-12f) {
        nodes[idx].start = start;
        nodes[idx].count = count;
        return idx;
      }
      const int mid = start + count / 2;
      std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + start + count,
                       [&](int a, int b) {
                         const float ca = axis == 0 ? tcen[a].x : (axis == 1 ? tcen[a].y : tcen[a].z);
                         const float cb = axis == 0 ? tcen[b].x : (axis == 1 ? tcen[b].y : tcen[b].z);
                         return ca < cb;
                       });
      const int left = self(self, start, mid - start);
      const int right = self(self, mid, start + count - mid);
      nodes[idx].left = left;
      nodes[idx].right = right;
      return idx;
    };
    build_rec(build_rec, 0, n);
  }

  static bool slab_hit(const float3 &bmin, const float3 &bmax, const float3 &org,
                       const float3 &inv_dir, float tmax)
  {
    const float3 t0 = (bmin - org) * inv_dir;
    const float3 t1 = (bmax - org) * inv_dir;
    const float3 lo = min(t0, t1);
    const float3 hi = max(t0, t1);
    const float t_enter = std::max({lo.x, lo.y, lo.z, -1e-5f});
    const float t_exit = std::min({hi.x, hi.y, hi.z, tmax});
    return t_exit >= t_enter;
  }

  struct Hit {
    int tri = -1;
    float t = FLT_MAX;
    float u = 0.0f; // Blender bake convention: P = u*v0 + v*v1 + (1-u-v)*v2
    float v = 0.0f;
  };

  bool intersect(const float3 &org, const float3 &dir, Hit &best) const
  {
    if (nodes.empty())
      return false;
    const float3 inv_dir = make_float3(
        std::abs(dir.x) > 1e-20f ? 1.0f / dir.x : std::copysign(1e20f, dir.x),
        std::abs(dir.y) > 1e-20f ? 1.0f / dir.y : std::copysign(1e20f, dir.y),
        std::abs(dir.z) > 1e-20f ? 1.0f / dir.z : std::copysign(1e20f, dir.z));
    const auto *verts = mesh->get_position();
    const auto &tris = mesh->get_triangles();
    bool hit_any = false;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
      const Node &node = nodes[stack[--sp]];
      if (!slab_hit(node.bmin, node.bmax, org, inv_dir, best.t))
        continue;
      if (node.count > 0) {
        for (int i = node.start; i < node.start + node.count; ++i) {
          const int tri = order[i];
          const float3 v0 = float3(verts[tris[tri * 3 + 0]]);
          const float3 v1 = float3(verts[tris[tri * 3 + 1]]);
          const float3 v2 = float3(verts[tris[tri * 3 + 2]]);
          const float3 e1 = v1 - v0;
          const float3 e2 = v2 - v0;
          const float3 pvec = cross(dir, e2);
          const float det = dot(e1, pvec);
          if (std::abs(det) < 1e-12f)
            continue;
          const float inv_det = 1.0f / det;
          const float3 tvec = org - v0;
          const float s = dot(tvec, pvec) * inv_det;
          if (s < -1e-6f || s > 1.0f + 1e-6f)
            continue;
          const float3 qvec = cross(tvec, e1);
          const float q = dot(dir, qvec) * inv_det;
          if (q < -1e-6f || s + q > 1.0f + 1e-6f)
            continue;
          const float t = dot(e2, qvec) * inv_det;
          if (t < -1e-5f || t >= best.t)
            continue;
          best.t = t;
          best.tri = tri;
          const float sc = std::clamp(s, 0.0f, 1.0f);
          const float qc = std::clamp(q, 0.0f, 1.0f - sc);
          best.u = std::clamp(1.0f - sc - qc, 0.0f, 1.0f);
          best.v = sc;
          hit_any = true;
        }
      } else {
        if (sp + 2 <= 64) {
          stack[sp++] = node.left;
          stack[sp++] = node.right;
        }
      }
    }
    return hit_any;
  }
};

void barycentric_differentials_from_position(const float3 &co, const float3 &v1, const float3 &v2,
                                             const float3 &v3, const float3 &dxco,
                                             const float3 &dyco, const float3 &facenor,
                                             float &out_u, float &out_v, float &dx_u, float &dx_v,
                                             float &dy_u, float &dy_v)
{
  const float ax = std::abs(facenor.x), ay = std::abs(facenor.y), az = std::abs(facenor.z);
  int axis1 = 0, axis2 = 1;
  if (ax >= ay && ax >= az) {
    axis1 = 1;
    axis2 = 2;
  } else if (ay >= az) {
    axis1 = 0;
    axis2 = 2;
  }
  auto comp = [](const float3 &v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); };
  float t00 = comp(v3, axis1) - comp(v1, axis1);
  float t01 = comp(v3, axis2) - comp(v1, axis2);
  float t10 = comp(v3, axis1) - comp(v2, axis1);
  float t11 = comp(v3, axis2) - comp(v2, axis2);
  float detsh = t00 * t11 - t10 * t01;
  detsh = std::abs(detsh) > 1e-12f ? 1.0f / detsh : 0.0f;
  t00 *= detsh;
  t01 *= detsh;
  t10 *= detsh;
  t11 *= detsh;
  out_u = (comp(v3, axis1) - comp(co, axis1)) * t11 - (comp(v3, axis2) - comp(co, axis2)) * t10;
  out_v = (comp(v3, axis2) - comp(co, axis2)) * t00 - (comp(v3, axis1) - comp(co, axis1)) * t01;
  out_u = std::clamp(out_u, 0.0f, 1.0f);
  out_v = std::clamp(out_v, 0.0f, 1.0f - out_u);
  dx_u = comp(dxco, axis1) * t11 - comp(dxco, axis2) * t10;
  dx_v = comp(dxco, axis2) * t00 - comp(dxco, axis1) * t01;
  dy_u = comp(dyco, axis1) * t11 - comp(dyco, axis2) * t10;
  dy_v = comp(dyco, axis2) * t00 - comp(dyco, axis1) * t01;
}

struct Atlas : OutputDriver {
  int width, height;
  std::vector<float> primitive, differential, pixels;
  std::vector<uint8_t> covered;
  // One vertex per texel in a corner bake, else empty.
  std::vector<float> seed;
  bool read = false, written = false;
  Atlas(int w, int h)
      : width(w), height(h), primitive(3 * size_t(w) * h, std::bit_cast<float>(-1)),
        differential(4 * size_t(w) * h), pixels(4 * size_t(w) * h), covered(size_t(w) * h)
  {
  }
  bool read_render_tile(const Tile &tile) override
  {
    read = tile.size == tile.full_size && tile.size.x == width && tile.size.y == height &&
           tile.set_pass_pixels("BakePrimitive", 3, primitive.data()) &&
           tile.set_pass_pixels("BakeDifferential", 4, differential.data()) &&
           (seed.empty() || tile.set_pass_pixels("BakeSeed", 1, seed.data()));
    return read;
  }
  void write_render_tile(const Tile &tile) override
  {
    written = tile.size == tile.full_size && tile.size.x == width && tile.size.y == height &&
              tile.get_pass_pixels("Combined", 4, pixels.data());
  }

  // Texel i samples triangle corner corners[i], as Blender bakes colour attributes: exactly
  // there, since the differentials stay zero, and with noise that is the same for every
  // corner of a vertex. A texel of ~0 is left empty.
  size_t place_corners(ccl::Mesh *mesh, std::span<const uint8_t> corners)
  {
    require(corners.size() % 4 == 0 && corners.size() / 4 <= covered.size(),
            "invalid bake corner list");
    seed.assign(covered.size(), 0.f);
    const auto &vertices = mesh->get_triangles();
    size_t count = 0;
    for (size_t i = 0; i < corners.size() / 4; ++i) {
      uint32_t corner;
      std::memcpy(&corner, corners.data() + 4 * i, 4);
      if (corner == ~0u)
        continue;
      require(corner < vertices.size(), "bake corner out of range");
      primitive[3 * i] = corner % 3 == 0;
      primitive[3 * i + 1] = corner % 3 == 1;
      primitive[3 * i + 2] = std::bit_cast<float>(corner / 3);
      seed[i] = std::bit_cast<float>(vertices[corner]);
      covered[i] = 1;
      ++count;
    }
    return count;
  }

  size_t rasterize(ccl::Mesh *mesh, const std::unordered_set<int> *slot_filter = nullptr)
  {
    auto *attr = mesh->attributes.find(ATTR_STD_UV);
    require(attr, "bake target has no active UV map");
    auto *uv = attr->data<float2>();
    const auto &shader_indices = mesh->get_shader();
    const int max_slot = std::max(0, int(mesh->get_used_shaders().size()) - 1);
    size_t centers = 0;
    // Edge coverage is needed for filtering, but is not proof that any
    // triangle actually covers a texel center. Interiors win over edges.
    for (bool fill : {false, true})
      for (int tri = 0; tri < mesh->num_triangles(); ++tri) {
        if (slot_filter && !slot_filter->empty()) {
          int slot = tri < int(shader_indices.size()) ? shader_indices[tri] : 0;
          slot = std::clamp(slot, 0, max_slot);
          if (!slot_filter->contains(slot))
            continue;
        }
        struct Point {
          double x, y;
        };
        Point center[3];
        float2 p[3];
        for (int i = 0; i < 3; ++i) {
          auto st = uv[tri * 3 + i];
          center[i] = {double(st.x) * width - .5, double(st.y) * height - .5};
          p[i] = st * make_float2(width, height);
        }
        const auto [a, b, c] = center;
        const double det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if (det == 0)
          continue;
        const double inv = std::abs(det) > FLT_EPSILON ? 1.0 / det : 0;
        const float du = (b.y - c.y) * inv, dv = (c.y - a.y) * inv;
        const float eu = (c.x - b.x) * inv, ev = (a.x - c.x) * inv;
        auto store = [&](int x, int y, float u, float v) {
          const size_t i = size_t(y) * width + x;
          primitive[3 * i] = u;
          primitive[3 * i + 1] = v;
          primitive[3 * i + 2] = std::bit_cast<float>(tri);
          differential[4 * i] = du;
          differential[4 * i + 1] = eu;
          differential[4 * i + 2] = dv;
          differential[4 * i + 3] = ev;
          if (!covered[i])
            covered[i] = 1;
        };
        // Cycles' authoring rasterizer nudges coincident pixel/edge ties.
        for (auto &v : p)
          v = v - make_float2(0.501f, 0.502f);
        auto bound = [](float v, int n) {
          return int(std::clamp(std::floor(double(v)), 0., double(n)));
        };
        if (!fill) {
          const float2 bary[3] = {{1, 0}, {0, 1}, {0, 0}};
          for (int k = 0; k < 3; ++k) {
            auto j = (k + 1) % 3;
            auto start = p[k], end = p[j], dir = end - start;
            float l2 = dot(dir, dir);
            if (l2 > FLT_EPSILON)
              dir /= l2;
            if (start.y > end.y)
              std::swap(start, end);
            const auto at = [&](float y) {
              return std::lerp(start.x, end.x,
                               std::clamp((y - start.y) / (end.y - start.y), 0.f, 1.f));
            };
            for (int y = bound(start.y + .5f, height);
                 y <= std::min(height - 1, bound(end.y + .5f, height)); y++) {
              float x0 = start.y == end.y ? start.x : at(y - .5f),
                    x1 = start.y == end.y ? end.x : at(y + .5f);
              if (x0 > x1)
                std::swap(x0, x1);
              if (x1 < -.5f || end.y < -.5f)
                continue;
              for (int x = bound(x0 + .5f, width); x <= std::min(width - 1, bound(x1 + .5f, width));
                   ++x) {
                auto t = std::clamp(dot(make_float2(x, y) - p[k], dir), 0.f, 1.f);
                auto q = (1 - t) * bary[k] + t * bary[j];
                store(x, y, q.x, q.y);
              }
            }
          }
          continue;
        }
        // Match render_bake::covers: intersect the unshifted triangle with
        // each integer center scan line in double precision. In particular,
        // a corner exactly on a center counts, even if the tie-break nudge
        // puts it outside the triangle. Never count the conservative fringe.
        const double lo = std::max(0., std::ceil(std::min({a.y, b.y, c.y})));
        const double hi = std::min(height - 1., std::floor(std::max({a.y, b.y, c.y})));
        if (lo > hi)
          continue;
        for (int y = int(lo); y <= hi; ++y) {
          double left = INFINITY, right = -INFINITY;
          for (int k = 0; k < 3; ++k) {
            const auto &v = center[k], &w = center[(k + 1) % 3];
            if (v.y == w.y || y < std::min(v.y, w.y) || y > std::max(v.y, w.y))
              continue;
            const double x = v.x + (y - v.y) / (w.y - v.y) * (w.x - v.x);
            left = std::min(left, x);
            right = std::max(right, x);
          }
          left = std::max(0., std::ceil(left));
          right = std::min(width - 1., right);
          if (left > right)
            continue;
          for (int x = int(left); x <= right; ++x) {
            const auto d = make_float2(x, y) - p[2];
            const float u = d.x * du + d.y * eu, v = d.x * dv + d.y * ev;
            if (u >= 0 && v >= 0 && u + v <= 1 && inv != 0)
              store(x, y, u, v);
            else if (!covered[size_t(y) * width + x])
              store(x, y, float(((x - c.x) * (b.y - c.y) - (y - c.y) * (b.x - c.x)) / det),
                    float(((y - c.y) * (a.x - c.x) - (x - c.x) * (a.y - c.y)) / det));
            if (covered[size_t(y) * width + x] != 2) {
              ++centers;
              covered[size_t(y) * width + x] = 2;
            }
          }
        }
      }
    return centers;
  }

  void extend(int margin)
  {
    // Match Blender 5.3 RE_bake_mask_fill + IMB_filter_extend: seed margin expansion
    // from interior texel centers (covered == 2, i.e. !px->is_margin), not from the
    // 1 px conservative raster fringe (covered == 1), so island coverage matches stock
    // Blender instead of over-expanding by an extra ring around every UV island.
    const size_t total = size_t(width) * height;
    bool has_centers = false;
    for (size_t i = 0; i < total; ++i) {
      if (covered[i] == 2) {
        has_centers = true;
        break;
      }
    }
    std::vector<uint8_t> mask(total, 0);
    for (size_t i = 0; i < total; ++i) {
      if (has_centers ? (covered[i] == 2) : (covered[i] != 0)) {
        mask[i] = 1;
      } else {
        std::fill_n(&pixels[i * 4], 4, 0.0f);
      }
    }
    std::vector<int> frontier;
    auto visit = [&](int i, auto fn) {
      const int x = i % width, y = i / width;
      for (int b = std::max(y - 1, 0); b <= std::min(y + 1, height - 1); ++b)
        for (int a = std::max(x - 1, 0); a <= std::min(x + 1, width - 1); ++a)
          if (a != x || b != y)
            fn(b * width + a, (a == x || b == y) ? 2.0f : 1.0f);
    };
    for (int i = 0; i < int(total); ++i) {
      if (!mask[i])
        continue;
      bool boundary = false;
      visit(i, [&](int j, float) { boundary |= !mask[j]; });
      if (boundary)
        frontier.push_back(i);
    }
    std::vector<uint8_t> queued(total, 0);
    while (margin-- > 0 && !frontier.empty()) {
      std::vector<int> candidates;
      for (int i : frontier) {
        visit(i, [&](int j, float) {
          if (!mask[j] && !queued[j]) {
            queued[j] = 1;
            candidates.push_back(j);
          }
        });
      }
      if (candidates.empty())
        break;
      std::vector<float> vals(candidates.size() * 4, 0.0f);
      for (size_t idx = 0; idx < candidates.size(); ++idx) {
        const int j = candidates[idx];
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float wsum = 0.0f;
        visit(j, [&](int k, float w) {
          if (mask[k]) {
            for (int c = 0; c < 4; ++c)
              sum[c] += pixels[size_t(k) * 4 + c] * w;
            wsum += w;
          }
        });
        if (wsum > 0.0f) {
          for (int c = 0; c < 4; ++c)
            vals[idx * 4 + c] = sum[c] / wsum;
        }
      }
      for (size_t idx = 0; idx < candidates.size(); ++idx) {
        const int j = candidates[idx];
        mask[j] = 1;
        covered[j] = 1;
        std::copy_n(&vals[idx * 4], 4, &pixels[size_t(j) * 4]);
      }
      frontier.swap(candidates);
    }
  }
};

struct PassFilter {
  bool present = false;
  bool none = false;
  bool direct = false;
  bool indirect = false;
  bool color = false;
  bool diffuse = false;
  bool glossy = false;
  bool transmission = false;
  bool subsurface = false;
  bool ao = false;
  bool emit = false;
  bool has_closure = false;
  bool has_light = false;
};

PassFilter parse_pass_filter(const std::string &pass_filter)
{
  PassFilter f;
  if (pass_filter.empty())
    return f;
  f.present = true;
  size_t start = 0;
  for (;;) {
    const auto comma = pass_filter.find(',', start);
    const auto token = pass_filter.substr(
        start, comma == std::string::npos ? std::string::npos : comma - start);
    if (token == "DIRECT") {
      f.direct = true;
      f.has_light = true;
    } else if (token == "INDIRECT") {
      f.indirect = true;
      f.has_light = true;
    } else if (token == "COLOR") {
      f.color = true;
      f.has_light = true;
    } else if (token == "DIFFUSE") {
      f.diffuse = true;
      f.has_closure = true;
    } else if (token == "GLOSSY") {
      f.glossy = true;
      f.has_closure = true;
    } else if (token == "TRANSMISSION") {
      f.transmission = true;
      f.has_closure = true;
    } else if (token == "SUBSURFACE") {
      f.subsurface = true;
      f.has_closure = true;
    } else if (token == "AO") {
      f.ao = true;
      f.has_closure = true;
    } else if (token == "EMIT") {
      f.emit = true;
      f.has_closure = true;
    } else if (token == "NONE") {
      f.none = true;
      f.has_closure = true;
      f.has_light = true;
    } else {
      require(false, "invalid bake pass filter");
    }
    if (comma == std::string::npos)
      break;
    start = comma + 1;
  }
  return f;
}

void configure_bake_pass(Scene &scene, Object *bake_target, const std::string &type,
                         const PassFilter &filter)
{
  PassType pass_type = PASS_NONE;
  bool use_direct = false;
  bool use_indirect = false;
  bool include_albedo = false;

  if (type == "POSITION") {
    pass_type = PASS_POSITION;
  } else if (type == "NORMAL") {
    pass_type = PASS_NORMAL;
  } else if (type == "UV") {
    pass_type = PASS_UV;
  } else if (type == "ROUGHNESS") {
    pass_type = PASS_ROUGHNESS;
  } else if (type == "EMIT") {
    pass_type = PASS_EMISSION;
  } else if (type == "ENVIRONMENT") {
    pass_type = PASS_BACKGROUND;
  } else if (type == "AO") {
    pass_type = PASS_AO;
  } else if (type == "SHADOW") {
    pass_type = PASS_SHADOW_CATCHER;
    scene.film->set_use_approximate_shadow_catcher(true);
    use_direct = true;
    use_indirect = true;
    include_albedo = true;
    scene.integrator->set_use_diffuse(true);
    scene.integrator->set_use_glossy(true);
    scene.integrator->set_use_transmission(true);
    scene.integrator->set_use_emission(true);
    bake_target->set_is_shadow_catcher(true);
  } else if (type == "COMBINED") {
    pass_type = PASS_COMBINED;
    scene.film->set_use_approximate_shadow_catcher(true);
    if (!filter.present) {
      use_direct = true;
      use_indirect = true;
      include_albedo = true;
      scene.integrator->set_use_diffuse(true);
      scene.integrator->set_use_glossy(true);
      scene.integrator->set_use_transmission(true);
      scene.integrator->set_use_emission(true);
    } else if (filter.none) {
      use_direct = false;
      use_indirect = false;
      include_albedo = false;
      scene.integrator->set_use_diffuse(false);
      scene.integrator->set_use_glossy(false);
      scene.integrator->set_use_transmission(false);
      scene.integrator->set_use_emission(false);
    } else {
      use_direct = filter.has_light ? filter.direct : true;
      use_indirect = filter.has_light ? filter.indirect : true;
      include_albedo = filter.has_light ? filter.color : true;
      if (filter.has_closure) {
        scene.integrator->set_use_diffuse(filter.diffuse || filter.subsurface);
        scene.integrator->set_use_glossy(filter.glossy);
        scene.integrator->set_use_transmission(filter.transmission);
        scene.integrator->set_use_emission(filter.emit);
      } else {
        scene.integrator->set_use_diffuse(true);
        scene.integrator->set_use_glossy(true);
        scene.integrator->set_use_transmission(true);
        scene.integrator->set_use_emission(true);
      }
    }
  } else if (type == "DIFFUSE" || type == "GLOSSY" || type == "TRANSMISSION") {
    const bool direct = filter.present ? filter.direct : true;
    const bool indirect = filter.present ? filter.indirect : true;
    const bool color = filter.present ? filter.color : true;
    use_direct = direct;
    use_indirect = indirect;
    include_albedo = color;
    scene.integrator->set_use_diffuse(type == "DIFFUSE");
    scene.integrator->set_use_glossy(type == "GLOSSY");
    scene.integrator->set_use_transmission(type == "TRANSMISSION");
    if (type == "DIFFUSE") {
      if (direct && indirect)
        pass_type = PASS_DIFFUSE;
      else if (direct)
        pass_type = PASS_DIFFUSE_DIRECT;
      else if (indirect)
        pass_type = PASS_DIFFUSE_INDIRECT;
      else {
        pass_type = PASS_DIFFUSE_COLOR;
        include_albedo = true;
      }
    } else if (type == "GLOSSY") {
      if (direct && indirect)
        pass_type = PASS_GLOSSY;
      else if (direct)
        pass_type = PASS_GLOSSY_DIRECT;
      else if (indirect)
        pass_type = PASS_GLOSSY_INDIRECT;
      else {
        pass_type = PASS_GLOSSY_COLOR;
        include_albedo = true;
      }
    } else {
      if (direct && indirect)
        pass_type = PASS_TRANSMISSION;
      else if (direct)
        pass_type = PASS_TRANSMISSION_DIRECT;
      else if (indirect)
        pass_type = PASS_TRANSMISSION_INDIRECT;
      else {
        pass_type = PASS_TRANSMISSION_COLOR;
        include_albedo = true;
      }
    }
  } else {
    require(false, "invalid bake type");
  }
  // configure() creates Combined before the session is reset.
  auto *pass = scene.passes.back();
  pass->set_type(pass_type);
  pass->set_include_albedo(include_albedo);
  scene.integrator->set_use_direct_light(use_direct);
  scene.integrator->set_use_indirect_light(use_indirect);
}

void convert_normals(const Atlas &low_atlas, std::vector<float> &pixels,
                     const std::vector<uint8_t> &valid, const ccl::Object *low_obj,
                     const BakeOptions &opts)
{
  const SwizzleAxis sw[3] = {
      parse_swizzle(opts.normal_r),
      parse_swizzle(opts.normal_g),
      parse_swizzle(opts.normal_b),
  };
  const bool tangent_space = opts.normal_space == "TANGENT";
  const bool object_space = opts.normal_space == "OBJECT";
  const bool world_space = opts.normal_space == "WORLD";
  require(tangent_space || object_space || world_space, "invalid bake normal space");

  const auto *low_mesh = static_cast<const ccl::Mesh *>(low_obj->get_geometry());
  const Transform tfm_low = low_obj->get_tfm();
  const Transform itfm_low = transform_inverse(tfm_low);

  BakeNormals low_normals(low_mesh);
  std::vector<float3> tangents;
  std::vector<float> signs;
  if (tangent_space) {
    const size_t corners = size_t(low_mesh->num_triangles()) * 3;
    tangents.assign(corners, make_float3(1.0f, 0.0f, 0.0f));
    signs.assign(corners, 1.0f);
    auto *uv_attr = low_mesh->attributes.find(ATTR_STD_UV);
    const float2 *uv = uv_attr ? uv_attr->data<float2>() : nullptr;
    MikkBakeWrapper wrapper{low_mesh, low_normals, uv, tangents, signs};
    mikk::Mikktspace(wrapper).genTangSpace();
  }

  for (size_t i = 0; i < valid.size(); ++i) {
    if (!valid[i])
      continue;
    auto *rgba = pixels.data() + 4 * i;
    const float3 n_world = make_float3(rgba[0], rgba[1], rgba[2]);
    float3 n_out = n_world;
    if (tangent_space) {
      const int tri = std::bit_cast<int>(low_atlas.primitive[3 * i + 2]);
      if (tri >= 0 && tri < low_mesh->num_triangles()) {
        const float u = low_atlas.primitive[3 * i + 0];
        const float v = low_atlas.primitive[3 * i + 1];
        const float w = 1.0f - u - v;
        const bool is_smooth = low_mesh->get_smooth()[tri];
        float3 n_surf;
        if (is_smooth) {
          const float3 n0 = low_normals.corner(low_mesh, tri, 0, false);
          const float3 n1 = low_normals.corner(low_mesh, tri, 1, false);
          const float3 n2 = low_normals.corner(low_mesh, tri, 2, false);
          n_surf = n0 * u + n1 * v + n2 * w;
        } else {
          n_surf = tri_face_normal(low_mesh, tri);
        }
        const float3 t0 = tangents[tri * 3 + 0];
        const float3 t1 = tangents[tri * 3 + 1];
        const float3 t2 = tangents[tri * 3 + 2];
        const float3 tangent = t0 * u + t1 * v + t2 * w;
        const float sign_interp = signs[tri * 3 + 0] * u + signs[tri * 3 + 1] * v +
                                  signs[tri * 3 + 2] * w;
        const float sign = sign_interp < 0.0f ? -1.0f : 1.0f;
        const float3 binormal = cross(n_surf, tangent) * sign;

        // If Cycles already baked tfm_low into low_mesh, tangent/normal are in world space.
        const float3 n_local = low_mesh->transform_applied
                                   ? n_world
                                   : transform_direction_transposed(&tfm_low, n_world);
        // Solve [tangent, binormal, n_surf] * n_ts = n_local.
        const float3 r0 = cross(binormal, n_surf);
        const float3 r1 = cross(n_surf, tangent);
        const float3 r2 = cross(tangent, binormal);
        const float det = dot(tangent, r0);
        if (std::abs(det) > 1e-12f) {
          float3 n_ts = make_float3(dot(r0, n_local), dot(r1, n_local), dot(r2, n_local)) / det;
          const float l = len(n_ts);
          n_out = l > 1e-12f ? (n_ts / l) : make_float3(0.0f, 0.0f, 1.0f);
        } else {
          n_out = make_float3(0.0f, 0.0f, 1.0f);
        }
      } else {
        n_out = make_float3(0.0f, 0.0f, 1.0f);
      }
    } else if (object_space) {
      float3 n_obj = transform_direction(&itfm_low, n_world);
      const float l = len(n_obj);
      n_out = l > 1e-12f ? (n_obj / l) : make_float3(0.0f, 0.0f, 1.0f);
    } else {
      const float l = len(n_out);
      if (l > 1e-12f)
        n_out /= l;
    }

    const float comps[3] = {n_out.x, n_out.y, n_out.z};
    for (int c = 0; c < 3; ++c)
      rgba[c] = sw[c].sign * comps[sw[c].index] * 0.5f + 0.5f + 1e-5f;
  }
}

void run_single_bake(Session &session, SessionParams params, Object *bake_target,
                     const Settings &job, const std::string &type, const PassFilter &filter,
                     bool use_seed, std::unique_ptr<Atlas> driver)
{
  auto &scene = *session.scene;
  auto *atlas = driver.get();
  for (auto *ob : scene.objects)
    ob->set_is_bake_target(ob == bake_target);
  scene.bake_manager->set_baking(&scene, true);
  scene.bake_manager->set_use_seed(use_seed);
  // Neighbouring texels are unrelated corners, which blue noise would not suit.
  if (use_seed)
    scene.integrator->set_sampling_pattern(SAMPLING_PATTERN_TABULATED_SOBOL);
  scene.background->set_transparent(true);
  const bool was_shadow = bake_target->get_is_shadow_catcher();
  configure_bake_pass(scene, bake_target, type, filter);
  params.samples = (type == "POSITION") ? 1 : job.samples;
  BufferParams buffer;
  buffer.width = buffer.full_width = job.width;
  buffer.height = buffer.full_height = job.height;
  session.set_output_driver(std::move(driver));
  session.reset(params, buffer);
  session.start();
  session.wait();
  bake_target->set_is_shadow_catcher(was_shadow);
  if (session.progress.get_error())
    throw std::runtime_error(session.progress.get_error_message());
  require(!session.progress.get_cancel() && !session.device->have_error() && atlas->read &&
              atlas->written,
          "incomplete Cycles bake");
}

} // namespace

size_t bake(Session &session, SessionParams params, Object *target, const Settings &job,
            const BakeOptions &opts, const std::string &exr, const std::string &png)
{
  auto &scene = *session.scene;
  require(scene.need_motion() == Scene::MOTION_NONE, "baking requires a still snapshot");
  require(opts.margin_type == "EXTEND" || opts.margin_type == "ADJACENT_FACES",
          "invalid bake margin type");
  const PassFilter filter = parse_pass_filter(opts.pass_filter);
  check_gpu_work(gpu_work_states(*session.device), job.width, job.height, job.samples);

  const bool corner_bake = !opts.corners.empty();
  std::unordered_set<int> slot_filter(opts.material_slots.begin(), opts.material_slots.end());
  auto low_atlas = std::make_unique<Atlas>(job.width, job.height);
  auto *low_mesh = static_cast<ccl::Mesh *>(target->get_geometry());
  const size_t low_centers = corner_bake ? low_atlas->place_corners(low_mesh, opts.corners)
                                         : low_atlas->rasterize(low_mesh, &slot_filter);
  require(low_centers > 0, corner_bake ? "bake wrote 0 texels: no face corners"
                                       : "bake wrote 0 texels: no UV triangle covers a texel center");

  const size_t total_pixels = size_t(job.width) * job.height;
  std::vector<float> final_pixels(4 * total_pixels, 0.0f);
  std::vector<uint8_t> final_covered(total_pixels, 0);
  size_t baked_centers = 0;

  if (!opts.selected_to_active || corner_bake) {
    // Keep a lightweight copy of low_atlas primitives for normal conversion if needed.
    Atlas low_ref(job.width, job.height);
    if (opts.type == "NORMAL" && !corner_bake) {
      low_ref.primitive = low_atlas->primitive;
      low_ref.covered = low_atlas->covered;
    }
    auto *atlas_ptr = low_atlas.get();
    run_single_bake(session, params, target, job, opts.type, filter, corner_bake,
                    std::move(low_atlas));
    final_pixels = atlas_ptr->pixels;
    final_covered = atlas_ptr->covered;
    baked_centers = low_centers;
    const bool keep_alpha = opts.type == "COMBINED";
    for (size_t i = 0; i < total_pixels; ++i) {
      auto *rgba = final_pixels.data() + 4 * i;
      if (!final_covered[i]) {
        std::fill_n(rgba, 4, 0.0f);
      } else {
        if (!keep_alpha || corner_bake)
          rgba[3] = 1.0f;
        else if (!(rgba[3] >= 0.0f))
          rgba[3] = 0.0f;
        if (corner_bake && opts.type == "NORMAL")
          for (int c = 0; c < 3; ++c)
            rgba[c] = rgba[c] * 0.5f + 0.5f;
      }
    }
    if (opts.type == "NORMAL" && !corner_bake)
      convert_normals(low_ref, final_pixels, final_covered, target, opts);
  } else {
    require(!opts.sources.empty(),
            "bake wrote 0 texels: selected-to-active requires at least one source object");
    const bool is_custom_cage = opts.use_cage && opts.cage != nullptr;
    const ccl::Mesh *cage_mesh =
        is_custom_cage ? static_cast<const ccl::Mesh *>(opts.cage->get_geometry()) : nullptr;
    if (is_custom_cage) {
      require(cage_mesh && cage_mesh->num_triangles() == low_mesh->num_triangles(),
              "cage object topology does not match active target mesh");
    }

    const int num_sources = int(opts.sources.size());
    std::vector<TriBvh> bvhs(num_sources);
    std::vector<Transform> src_tfms(num_sources), src_itfms(num_sources);
    for (int s = 0; s < num_sources; ++s) {
      auto *src_mesh = static_cast<const ccl::Mesh *>(opts.sources[s]->get_geometry());
      require(src_mesh != nullptr, "selected-to-active source is not a mesh");
      bvhs[s].build(src_mesh);
      src_tfms[s] = opts.sources[s]->get_tfm();
      src_itfms[s] = transform_inverse(src_tfms[s]);
    }

    const Transform tfm_low = target->get_tfm();
    const Transform itfm_low = transform_inverse(tfm_low);
    const Transform tfm_cage = is_custom_cage ? opts.cage->get_tfm() : tfm_low;
    const BakeNormals low_normals(low_mesh);
    const auto *low_verts = low_mesh->get_position();
    const auto &low_tris = low_mesh->get_triangles();
    const auto *cage_verts = is_custom_cage ? cage_mesh->get_position() : nullptr;
    const auto &cage_tris = is_custom_cage ? cage_mesh->get_triangles() : low_tris;
    const float max_dist_sq =
        opts.max_ray_distance > 0.0f ? opts.max_ray_distance * opts.max_ray_distance : FLT_MAX;

    std::vector<int> hit_source(total_pixels, -1);
    std::vector<float> high_prim(3 * total_pixels, std::bit_cast<float>(-1));
    std::vector<float> high_diff(4 * total_pixels, 0.0f);
    std::vector<size_t> hits_per_source(num_sources, 0);

    for (size_t i = 0; i < total_pixels; ++i) {
      if (!low_atlas->covered[i])
        continue;
      const int tri_low = std::bit_cast<int>(low_atlas->primitive[3 * i + 2]);
      if (tri_low < 0 || tri_low >= low_mesh->num_triangles())
        continue;
      const float u = low_atlas->primitive[3 * i + 0];
      const float v = low_atlas->primitive[3 * i + 1];
      const float w = 1.0f - u - v;

      const float3 lv0 = float3(low_verts[low_tris[tri_low * 3 + 0]]);
      const float3 lv1 = float3(low_verts[low_tris[tri_low * 3 + 1]]);
      const float3 lv2 = float3(low_verts[low_tris[tri_low * 3 + 2]]);
      const float3 p_low_local = lv0 * u + lv1 * v + lv2 * w;

      float3 co_world, dir_world;
      float3 diff_v0 = lv0, diff_v1 = lv1, diff_v2 = lv2;
      Transform diff_tfm = tfm_low;
      if (is_custom_cage) {
        const float3 cv0 = float3(cage_verts[cage_tris[tri_low * 3 + 0]]);
        const float3 cv1 = float3(cage_verts[cage_tris[tri_low * 3 + 1]]);
        const float3 cv2 = float3(cage_verts[cage_tris[tri_low * 3 + 2]]);
        const float3 p_cage_local = cv0 * u + cv1 * v + cv2 * w;
        const float3 p_low_world = transform_point(&tfm_low, p_low_local);
        const float3 p_cage_world = transform_point(&tfm_cage, p_cage_local);
        co_world = p_cage_world;
        const float3 delta = p_low_world - p_cage_world;
        const float dl = len(delta);
        if (dl > 1e-12f) {
          dir_world = delta / dl;
        } else {
          const float3 n_local = low_normals.corner(low_mesh, tri_low, 0, true);
          dir_world = normalize(transform_direction_transposed(&itfm_low, -n_local));
        }
        diff_v0 = cv0;
        diff_v1 = cv1;
        diff_v2 = cv2;
        diff_tfm = tfm_cage;
      } else {
        const bool smooth_ray = opts.use_cage || low_mesh->get_smooth()[tri_low];
        float3 n_local;
        if (smooth_ray) {
          const float3 n0 = low_normals.corner(low_mesh, tri_low, 0, opts.use_cage);
          const float3 n1 = low_normals.corner(low_mesh, tri_low, 1, opts.use_cage);
          const float3 n2 = low_normals.corner(low_mesh, tri_low, 2, opts.use_cage);
          n_local = n0 * u + n1 * v + n2 * w;
          const float nl = len(n_local);
          n_local = nl > 1e-12f ? (n_local / nl) : tri_face_normal(low_mesh, tri_low);
        } else {
          n_local = tri_face_normal(low_mesh, tri_low);
        }
        const float3 co_local = p_low_local + n_local * opts.cage_extrusion;
        co_world = transform_point(&tfm_low, co_local);
        const float3 d_world = transform_direction_transposed(&itfm_low, -n_local);
        const float dl = len(d_world);
        dir_world = dl > 1e-12f ? (d_world / dl) : make_float3(0.0f, 0.0f, -1.0f);
      }

      int best_src = -1;
      TriBvh::Hit best_hit;
      float best_dist_sq = max_dist_sq;
      float3 best_hit_local = zero_float3();
      float3 best_dir_high = zero_float3();

      for (int s = 0; s < num_sources; ++s) {
        const float3 co_high = transform_point(&src_itfms[s], co_world);
        float3 dir_high = transform_direction(&src_itfms[s], dir_world);
        const float hl = len(dir_high);
        if (hl <= 1e-12f)
          continue;
        dir_high /= hl;
        TriBvh::Hit h;
        if (!bvhs[s].intersect(co_high, dir_high, h))
          continue;
        const float3 hit_local = co_high + dir_high * h.t;
        const float3 hit_world = transform_point(&src_tfms[s], hit_local);
        const float d2 = len_squared(hit_world - co_world);
        if (d2 < best_dist_sq) {
          best_dist_sq = d2;
          best_src = s;
          best_hit = h;
          best_hit_local = hit_local;
          best_dir_high = dir_high;
        }
      }

      if (best_src < 0)
        continue;

      hit_source[i] = best_src;
      hits_per_source[best_src]++;
      final_covered[i] = low_atlas->covered[i];
      if (low_atlas->covered[i] == 2)
        baked_centers++;

      // Transfer position differentials from low-poly/cage to hit high-poly triangle.
      const auto *src_mesh = static_cast<const ccl::Mesh *>(opts.sources[best_src]->get_geometry());
      const auto *hverts = src_mesh->get_position();
      const auto &htris = src_mesh->get_triangles();
      const float3 hv0 = float3(hverts[htris[best_hit.tri * 3 + 0]]);
      const float3 hv1 = float3(hverts[htris[best_hit.tri * 3 + 1]]);
      const float3 hv2 = float3(hverts[htris[best_hit.tri * 3 + 2]]);
      const float3 hfn = tri_face_normal(src_mesh, best_hit.tri);

      const float3 duco_low = diff_v0 - diff_v2;
      const float3 dvco_low = diff_v1 - diff_v2;
      const float du_dx = low_atlas->differential[4 * i + 0];
      const float du_dy = low_atlas->differential[4 * i + 1];
      const float dv_dx = low_atlas->differential[4 * i + 2];
      const float dv_dy = low_atlas->differential[4 * i + 3];
      float3 dxco = duco_low * du_dx + dvco_low * dv_dx;
      float3 dyco = duco_low * du_dy + dvco_low * dv_dy;
      dxco = transform_direction(&src_itfms[best_src], transform_direction(&diff_tfm, dxco));
      dyco = transform_direction(&src_itfms[best_src], transform_direction(&diff_tfm, dyco));
      const float denom = dot(best_dir_high, hfn);
      if (std::abs(denom) > 1e-8f) {
        const float3 proj = best_dir_high / denom;
        dxco -= proj * dot(dxco, hfn);
        dyco -= proj * dot(dyco, hfn);
      }

      float hu = best_hit.u, hv = best_hit.v;
      float h_du_dx = 0.0f, h_dv_dx = 0.0f, h_du_dy = 0.0f, h_dv_dy = 0.0f;
      barycentric_differentials_from_position(best_hit_local, hv0, hv1, hv2, dxco, dyco, hfn, hu,
                                              hv, h_du_dx, h_dv_dx, h_du_dy, h_dv_dy);
      high_prim[3 * i + 0] = hu;
      high_prim[3 * i + 1] = hv;
      high_prim[3 * i + 2] = std::bit_cast<float>(best_hit.tri);
      high_diff[4 * i + 0] = h_du_dx;
      high_diff[4 * i + 1] = h_du_dy;
      high_diff[4 * i + 2] = h_dv_dx;
      high_diff[4 * i + 3] = h_dv_dy;
    }

    require(baked_centers > 0,
            "bake wrote 0 texels: no projection rays hit; check selected sources, cage and ray "
            "distance");

    // Hide the active low-poly mesh (and custom cage if present) during high-poly shading.
    const uint saved_target_vis = target->get_visibility();
    const uint saved_cage_vis = opts.cage ? opts.cage->get_visibility() : 0;
    target->set_visibility(0);
    if (opts.cage && opts.cage != target)
      opts.cage->set_visibility(0);

    const bool keep_alpha = opts.type == "COMBINED";
    try {
      for (int s = 0; s < num_sources; ++s) {
        if (hits_per_source[s] == 0)
          continue;
        auto src_atlas = std::make_unique<Atlas>(job.width, job.height);
        for (size_t i = 0; i < total_pixels; ++i) {
          if (hit_source[i] != s)
            continue;
          src_atlas->primitive[3 * i + 0] = high_prim[3 * i + 0];
          src_atlas->primitive[3 * i + 1] = high_prim[3 * i + 1];
          src_atlas->primitive[3 * i + 2] = high_prim[3 * i + 2];
          src_atlas->differential[4 * i + 0] = high_diff[4 * i + 0];
          src_atlas->differential[4 * i + 1] = high_diff[4 * i + 1];
          src_atlas->differential[4 * i + 2] = high_diff[4 * i + 2];
          src_atlas->differential[4 * i + 3] = high_diff[4 * i + 3];
          src_atlas->covered[i] = final_covered[i];
        }
        auto *src_ptr = src_atlas.get();
        run_single_bake(session, params, opts.sources[s], job, opts.type, filter, false,
                        std::move(src_atlas));
        for (size_t i = 0; i < total_pixels; ++i) {
          if (hit_source[i] != s)
            continue;
          const auto *src_rgba = src_ptr->pixels.data() + 4 * i;
          auto *dst_rgba = final_pixels.data() + 4 * i;
          dst_rgba[0] = src_rgba[0];
          dst_rgba[1] = src_rgba[1];
          dst_rgba[2] = src_rgba[2];
          dst_rgba[3] = keep_alpha ? (src_rgba[3] >= 0.0f ? src_rgba[3] : 0.0f) : 1.0f;
        }
      }
    } catch (...) {
      target->set_visibility(saved_target_vis);
      if (opts.cage && opts.cage != target)
        opts.cage->set_visibility(saved_cage_vis);
      throw;
    }
    target->set_visibility(saved_target_vis);
    if (opts.cage && opts.cage != target)
      opts.cage->set_visibility(saved_cage_vis);

    if (opts.type == "NORMAL")
      convert_normals(*low_atlas, final_pixels, final_covered, target, opts);
  }

  Atlas out_atlas(job.width, job.height);
  out_atlas.pixels = std::move(final_pixels);
  out_atlas.covered = std::move(final_covered);
  if (opts.margin > 0)
    out_atlas.extend(opts.margin);

  if (!exr.empty())
    write_images(out_atlas.pixels, job.width, job.height, job.display, exr, "");
  if (!png.empty()) {
    auto out = OIIO::ImageOutput::create(png);
    OIIO::ImageSpec spec(job.width, job.height, 4, OIIO::TypeDesc::UINT16);
    require(out && out->open(png, spec), "cannot open bake PNG");
    for (int y = 0; y < job.height; y++)
      require(out->write_scanline(y, 0, OIIO::TypeDesc::FLOAT,
                                  out_atlas.pixels.data() +
                                      4 * size_t(job.width) * (job.height - 1 - y)),
              "bake PNG write failed");
    require(out->close(), "bake PNG close failed");
  }
  return baked_centers;
}
} // namespace ba