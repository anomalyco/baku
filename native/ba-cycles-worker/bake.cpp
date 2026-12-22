#include "bake.h"
#include "snapshot.h"
#include "cycles_limits.h"
#include "scene/shader.h"
#include "scene/background.h"
#include "scene/bake.h"
#include "scene/integrator.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "session/output_driver.h"
#include "session/session.h"
#include <bit>

namespace ba
{
using namespace ccl;
namespace
{
struct Atlas : OutputDriver {
  int width, height;
  std::vector<float> primitive, differential, pixels;
  std::vector<uint8_t> covered;
  bool read = false, written = false;
  Atlas(int w, int h)
      : width(w), height(h), primitive(3 * size_t(w) * h, std::bit_cast<float>(-1)),
        differential(4 * size_t(w) * h), pixels(4 * size_t(w) * h), covered(w * h)
  {
  }
  bool read_render_tile(const Tile &tile) override
  {
    read = tile.size == tile.full_size && tile.size.x == width && tile.size.y == height &&
           tile.set_pass_pixels("BakePrimitive", 3, primitive.data()) &&
           tile.set_pass_pixels("BakeDifferential", 4, differential.data());
    return read;
  }
  void write_render_tile(const Tile &tile) override
  {
    written = tile.size == tile.full_size && tile.size.x == width && tile.size.y == height &&
              tile.get_pass_pixels("Combined", 4, pixels.data());
  }

  size_t rasterize(ccl::Mesh *mesh)
  {
    auto *attr = mesh->attributes.find(ATTR_STD_UV);
    require(attr, "bake target has no active UV map");
    auto *uv = attr->data<float2>();
    size_t centers = 0;
    // Edge coverage is needed for filtering, but is not proof that any
    // triangle actually covers a texel center. Interiors win over edges.
    for (bool fill : {false, true})
      for (int tri = 0; tri < mesh->num_triangles(); ++tri) {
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
        auto bound = [](float v, int n) { return int(std::clamp(std::floor(double(v)), 0., double(n))); };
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
            else if (!covered[y * width + x])
              store(x, y, float(((x - c.x) * (b.y - c.y) - (y - c.y) * (b.x - c.x)) / det),
                    float(((y - c.y) * (a.x - c.x) - (x - c.x) * (a.y - c.y)) / det));
            if (covered[y * width + x] != 2) {
              ++centers;
              covered[y * width + x] = 2;
            }
          }
        }
      }
    return centers;
  }

  void extend(int margin)
  {
    std::vector<int> edge;
    auto visit = [&](int i, auto fn) {
      int x = i % width, y = i / width;
      for (int b = std::max(y - 1, 0); b <= std::min(y + 1, height - 1); ++b)
        for (int a = std::max(x - 1, 0); a <= std::min(x + 1, width - 1); ++a)
          fn(b * width + a);
    };
    for (int i = 0; i < width * height; ++i) {
      if (!covered[i])
        continue;
      bool boundary = false;
      visit(i, [&](int j) { boundary |= !covered[j]; });
      if (boundary)
        edge.push_back(i);
    }
    while (margin-- && !edge.empty()) {
      std::vector<int> next;
      for (int i : edge)
        visit(i, [&](int j) {
          if (!covered[j]) {
            covered[j] = 1;
            std::copy_n(&pixels[size_t(i) * 4], 4, &pixels[size_t(j) * 4]);
            next.push_back(j);
          }
        });
      edge.swap(next);
    }
  }
};
} // namespace

size_t bake(Session &session, SessionParams params, Object *target, const Settings &job,
            const std::string &type, const std::string &pass_filter, int margin,
            const std::string &exr, const std::string &png)
{
  auto &scene = *session.scene;
  require(scene.need_motion() == Scene::MOTION_NONE, "baking requires a still snapshot");
  const std::map<std::string, PassType> types{{"COMBINED", PASS_COMBINED},
                                              {"DIFFUSE", PASS_DIFFUSE},
                                              {"GLOSSY", PASS_GLOSSY},
                                              {"TRANSMISSION", PASS_TRANSMISSION},
                                              {"EMIT", PASS_EMISSION},
                                              {"NORMAL", PASS_NORMAL},
                                              {"AO", PASS_AO},
                                              {"ROUGHNESS", PASS_ROUGHNESS},
                                              {"SHADOW", PASS_SHADOW_CATCHER},
                                              {"UV", PASS_UV},
                                              {"ENVIRONMENT", PASS_BACKGROUND}};
  require(types.contains(type), "invalid bake type");
  bool filter_direct = false, filter_indirect = false, filter_color = false;
  if (!pass_filter.empty()) {
    size_t start = 0;
    for (;;) {
      const auto comma = pass_filter.find(',', start);
      const auto token = pass_filter.substr(
          start, comma == std::string::npos ? std::string::npos : comma - start);
      if (token == "DIRECT")
        filter_direct = true;
      else if (token == "INDIRECT")
        filter_indirect = true;
      else if (token == "COLOR")
        filter_color = true;
      else
        require(false, "invalid bake pass filter");
      if (comma == std::string::npos)
        break;
      start = comma + 1;
    }
  }
  check_gpu_work(gpu_work_states(*session.device), job.width, job.height, job.samples);
  auto driver = std::make_unique<Atlas>(job.width, job.height);
  auto *atlas = driver.get();
  auto count = atlas->rasterize(static_cast<ccl::Mesh *>(target->get_geometry()));
  require(count, "bake wrote 0 texels: no UV triangle covers a texel center");
  target->set_is_bake_target(true);
  scene.bake_manager->set_baking(&scene, true);
  scene.background->set_transparent(true);
  scene.film->set_use_approximate_shadow_catcher(true);
  // configure() creates Combined before the session is reset.
  auto *pass = scene.passes.back();
  pass->set_type(types.at(type));
  const bool lit = type == "COMBINED" || type == "DIFFUSE" || type == "GLOSSY" ||
                   type == "TRANSMISSION" || type == "SHADOW";
  const bool filtered = !pass_filter.empty();
  pass->set_include_albedo(filtered ? filter_color : lit);
  scene.integrator->set_use_direct_light(filtered ? filter_direct : lit);
  scene.integrator->set_use_indirect_light(filtered ? filter_indirect : lit);
  if (type == "SHADOW") {
    target->set_is_shadow_catcher(true);
    scene.integrator->set_use_diffuse(true);
    scene.integrator->set_use_glossy(true);
    scene.integrator->set_use_transmission(true);
    scene.integrator->set_use_emission(true);
  }
  if (type == "DIFFUSE") {
    scene.integrator->set_use_glossy(false);
    scene.integrator->set_use_transmission(false);
  }
  params.samples = job.samples;
  BufferParams buffer;
  buffer.width = buffer.full_width = job.width;
  buffer.height = buffer.full_height = job.height;
  session.set_output_driver(std::move(driver));
  session.reset(params, buffer);
  session.start();
  session.wait();
  if (session.progress.get_error())
    throw std::runtime_error(session.progress.get_error_message());
  require(!session.progress.get_cancel() && !session.device->have_error() && atlas->read &&
              atlas->written,
          "incomplete Cycles bake");
  for (size_t i = 0; i < atlas->covered.size(); ++i) {
    auto *rgba = atlas->pixels.data() + 4 * i;
    if (!atlas->covered[i])
      std::fill_n(rgba, 4, 0.f);
    else {
      rgba[3] = 1;
      if (type == "NORMAL")
        for (int c = 0; c < 3; ++c)
          rgba[c] = rgba[c] * .5f + .5f;
    }
  }
  if (margin)
    atlas->extend(margin);
  if (!exr.empty())
    write_images(atlas->pixels, job.width, job.height, job.display, exr, "");
  if (!png.empty()) {
    auto out = OIIO::ImageOutput::create(png);
    OIIO::ImageSpec spec(job.width, job.height, 4, OIIO::TypeDesc::UINT16);
    require(out && out->open(png, spec), "cannot open bake PNG");
    for (int y = 0; y < job.height; y++)
      require(out->write_scanline(y, 0, OIIO::TypeDesc::FLOAT,
                                  atlas->pixels.data() + 4 * size_t(job.width) * (job.height - 1 - y)),
              "bake PNG write failed");
    require(out->close(), "bake PNG close failed");
  }
  return count;
}
} // namespace ba
