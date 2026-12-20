#include "aovs.h"

#include "output.h"
#include "scene/pass.h"
#include "scene/scene.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace ba
{
using namespace ccl;

namespace
{

struct Definition {
  std::string_view name;
  AovKind kind;
};

constexpr Definition definitions[] = {
    {"beauty", AovKind::Beauty},
    {"alpha", AovKind::Alpha},
    {"normal", AovKind::Normal},
    {"depth", AovKind::Depth},
    {"albedo", AovKind::Albedo},
    {"emission", AovKind::Emission},
    {"diffuse_direct", AovKind::DiffuseDirect},
    {"glossy_direct", AovKind::GlossyDirect},
    {"transmittance", AovKind::Transmittance},
    {"holdout", AovKind::Holdout},
};

int components(AovKind kind)
{
  switch (kind) {
    case AovKind::Beauty:
      return 4;
    case AovKind::Normal:
    case AovKind::Albedo:
    case AovKind::Emission:
    case AovKind::DiffuseDirect:
    case AovKind::GlossyDirect:
      return 3;
    case AovKind::Alpha:
    case AovKind::Depth:
    case AovKind::Transmittance:
    case AovKind::Holdout:
      return 1;
  }
  return 0;
}

std::vector<std::string> channel_names(AovKind kind, const std::string &name)
{
  switch (kind) {
    case AovKind::Beauty:
      return {name + ".R", name + ".G", name + ".B", name + ".A"};
    case AovKind::Normal:
    case AovKind::Albedo:
    case AovKind::Emission:
    case AovKind::DiffuseDirect:
    case AovKind::GlossyDirect:
      return {name + ".R", name + ".G", name + ".B"};
    case AovKind::Alpha:
    case AovKind::Depth:
    case AovKind::Transmittance:
    case AovKind::Holdout:
      return {name};
  }
  return {};
}

float bound(float value, float lo, float hi)
{
  if (!std::isfinite(value)) {
    return (lo <= 0.0f && hi >= 0.0f) ? 0.0f : lo;
  }
  return std::clamp(value, lo, hi);
}

void add_pass(Scene &scene, PassType type, const char *name)
{
  auto *pass = scene.create_node<Pass>();
  pass->set_type(type);
  pass->set_name(ustring(name));
}

} // namespace

AovPlan AovPlan::parse(std::string_view text)
{
  if (text.empty()) {
    throw std::runtime_error("--aovs requires a non-empty comma-separated pass list");
  }
  AovPlan plan;
  size_t start = 0;
  while (start <= text.size()) {
    const auto comma = text.find(',', start);
    const auto token = text.substr(start, comma == std::string_view::npos ? text.size() - start
                                                                      : comma - start);
    if (token.empty()) {
      throw std::runtime_error("empty --aovs pass name");
    }
    const Definition *match = nullptr;
    for (const auto &def : definitions) {
      if (def.name == token) {
        match = &def;
        break;
      }
    }
    if (!match) {
      throw std::runtime_error("unknown --aovs pass: " + std::string(token));
    }
    if (plan.has(match->kind)) {
      throw std::runtime_error("duplicate --aovs pass: " + std::string(token));
    }
    plan.requests_.push_back({match->kind, std::string(token)});
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  return plan;
}

bool AovPlan::has(AovKind kind) const
{
  return std::any_of(requests_.begin(), requests_.end(),
                     [kind](const AovRequest &request) { return request.kind == kind; });
}

void add_aov_passes(Scene &scene, const AovPlan &plan)
{
  const bool combined = plan.has(AovKind::Beauty) || plan.has(AovKind::Alpha) ||
                        plan.has(AovKind::Transmittance) || plan.has(AovKind::Holdout);
  if (combined) {
    add_pass(scene, PASS_COMBINED, "Combined");
  }
  if (plan.has(AovKind::Normal)) {
    add_pass(scene, PASS_NORMAL, "normal");
  }
  if (plan.has(AovKind::Depth)) {
    add_pass(scene, PASS_DEPTH, "depth");
  }
  if (plan.has(AovKind::Albedo)) {
    add_pass(scene, PASS_DIFFUSE_COLOR, "albedo");
  }
  if (plan.has(AovKind::Emission)) {
    add_pass(scene, PASS_EMISSION, "emission");
  }
  if (plan.has(AovKind::DiffuseDirect)) {
    add_pass(scene, PASS_DIFFUSE_DIRECT, "diffuse_direct");
  }
  if (plan.has(AovKind::GlossyDirect)) {
    add_pass(scene, PASS_GLOSSY_DIRECT, "glossy_direct");
  }
}

AovDriver::AovDriver(const AovPlan &plan, size_t pixel_count, bool holdout, float depth_bg)
    : pixel_count_(pixel_count), holdout_(holdout), depth_bg_(depth_bg)
{
  needs_combined_ = plan.has(AovKind::Beauty) || plan.has(AovKind::Alpha) ||
                    plan.has(AovKind::Transmittance) || plan.has(AovKind::Holdout);
  if (needs_combined_) {
    combined_.resize(pixel_count * 4);
  }
  for (const auto &request : plan.requests()) {
    const int count = components(request.kind);
    outputs_.push_back({request.kind, count, std::vector<float>(pixel_count * size_t(count))});
  }
}

const std::vector<float> &AovDriver::beauty_pixels() const
{
  for (const auto &output : outputs_) {
    if (output.kind == AovKind::Beauty) {
      return output.pixels;
    }
  }
  throw std::runtime_error("ba: beauty was not requested");
}

void AovDriver::write_render_tile(const Tile &tile)
{
  if (tile.size != tile.full_size || size_t(tile.size.x) * size_t(tile.size.y) != pixel_count_) {
    complete_ = false;
    return;
  }
  complete_ = true;
  if (needs_combined_ && !combined_ready_) {
    if (!tile.get_pass_pixels("Combined", 4, combined_.data())) {
      complete_ = false;
      return;
    }
    combined_ready_ = true;
  }

  for (auto &output : outputs_) {
    switch (output.kind) {
      case AovKind::Beauty: {
        const size_t count = pixel_count_ * 4;
        for (size_t i = 0; i < count; i += 4) {
          output.pixels[i + 0] = bound(combined_[i + 0], 0.0f, FLT_MAX);
          output.pixels[i + 1] = bound(combined_[i + 1], 0.0f, FLT_MAX);
          output.pixels[i + 2] = bound(combined_[i + 2], 0.0f, FLT_MAX);
          output.pixels[i + 3] = bound(combined_[i + 3], 0.0f, 1.0f);
        }
        break;
      }
      case AovKind::Alpha:
        for (size_t i = 0; i < pixel_count_; ++i) {
          output.pixels[i] = bound(combined_[i * 4 + 3], 0.0f, 1.0f);
        }
        break;
      case AovKind::Holdout:
        // Empty sky on transparent film is not a held-out object. The
        // zero-initialized plane stays empty unless an instance was marked.
        if (!holdout_)
          break;
        [[fallthrough]];
      case AovKind::Transmittance:
        for (size_t i = 0; i < pixel_count_; ++i) {
          output.pixels[i] = bound(1.0f - combined_[i * 4 + 3], 0.0f, 1.0f);
        }
        break;
      case AovKind::Normal: {
        if (!tile.get_pass_pixels("normal", 3, output.pixels.data())) {
          complete_ = false;
          return;
        }
        for (float &value : output.pixels) {
          value = bound(value, -1.0f, 1.0f);
        }
        break;
      }
      case AovKind::Depth: {
        if (!tile.get_pass_pixels("depth", 1, output.pixels.data())) {
          complete_ = false;
          return;
        }
        for (float &value : output.pixels) {
          // Cycles returns 1e10 for sky. Even FLOAT plates are often read as HALF.
          value = !std::isfinite(value) || value >= 1.0e10f ? depth_bg_
                                                            : std::clamp(value, 0.0f, 65504.0f);
        }
        break;
      }
      case AovKind::Albedo:
      case AovKind::Emission:
      case AovKind::DiffuseDirect:
      case AovKind::GlossyDirect: {
        const char *pass_name = nullptr;
        switch (output.kind) {
          case AovKind::Albedo:
            pass_name = "albedo";
            break;
          case AovKind::Emission:
            pass_name = "emission";
            break;
          case AovKind::DiffuseDirect:
            pass_name = "diffuse_direct";
            break;
          case AovKind::GlossyDirect:
            pass_name = "glossy_direct";
            break;
          default:
            break;
        }
        if (!tile.get_pass_pixels(pass_name, 3, output.pixels.data())) {
          complete_ = false;
          return;
        }
        for (float &value : output.pixels) {
          value = bound(value, 0.0f, FLT_MAX);
        }
        break;
      }
    }
  }
}

void AovDriver::write_exr(int width, int height, const std::string &path) const
{
  if (width <= 0 || height <= 0 || size_t(width) * size_t(height) != pixel_count_) {
    throw std::runtime_error("ba: invalid AOV image dimensions");
  }
  std::vector<std::string> names;
  std::vector<NamedExrChannel> channels;
  for (const auto &output : outputs_) {
    const char *name = nullptr;
    switch (output.kind) {
      case AovKind::Beauty:
        name = "beauty";
        break;
      case AovKind::Alpha:
        name = "alpha";
        break;
      case AovKind::Normal:
        name = "normal";
        break;
      case AovKind::Depth:
        name = "depth";
        break;
      case AovKind::Albedo:
        name = "albedo";
        break;
      case AovKind::Emission:
        name = "emission";
        break;
      case AovKind::DiffuseDirect:
        name = "diffuse_direct";
        break;
      case AovKind::GlossyDirect:
        name = "glossy_direct";
        break;
      case AovKind::Transmittance:
        name = "transmittance";
        break;
      case AovKind::Holdout:
        name = "holdout";
        break;
    }
    auto pass_channels = channel_names(output.kind, name);
    for (int i = 0; i < output.components; ++i) {
      names.push_back(std::move(pass_channels[size_t(i)]));
      channels.push_back({output.pixels.data(), output.components, i});
    }
  }
  write_named_exr(width, height, path, names, channels);
}

} // namespace ba
