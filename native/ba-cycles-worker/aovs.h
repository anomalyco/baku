#pragma once

#include "session/output_driver.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace ccl {
class Scene;
}

namespace ba
{

enum class AovKind {
  Beauty,
  Alpha,
  Normal,
  Depth,
  Albedo,
  Emission,
  DiffuseDirect,
  GlossyDirect,
  Transmittance,
  Holdout,
};

struct AovRequest {
  AovKind kind;
  std::string name;
};

class AovPlan {
 public:
  static AovPlan parse(std::string_view text);

  bool has(AovKind kind) const;
  const std::vector<AovRequest> &requests() const { return requests_; }

 private:
  std::vector<AovRequest> requests_;
};

void add_aov_passes(ccl::Scene &scene, const AovPlan &plan);

class AovDriver final : public ccl::OutputDriver {
 public:
  AovDriver(const AovPlan &plan, size_t pixel_count, bool holdout, float depth_bg);

  void write_render_tile(const Tile &tile) override;
  void write_exr(int width, int height, const std::string &path) const;
  const std::vector<float> &beauty_pixels() const;

  bool complete() const { return complete_; }

 private:
  struct Output {
    AovKind kind;
    int components;
    std::vector<float> pixels;
  };

  std::vector<Output> outputs_;
  std::vector<float> combined_;
  size_t pixel_count_ = 0;
  bool holdout_;
  float depth_bg_;
  bool needs_combined_ = false;
  bool combined_ready_ = false;
  bool complete_ = false;
};

} // namespace ba
