#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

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

inline std::vector<std::string> channel_names(AovKind kind, const std::string &name)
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

inline float plate_transmittance(float alpha)
{
  return std::isfinite(alpha) ? std::clamp(1.0f - alpha, 0.0f, 1.0f) : 0.0f;
}

// Cycles returns 1e10 for sky. Even FLOAT plates are often read as HALF.
inline float plate_depth(float value, float background)
{
  return !std::isfinite(value) || value >= 1.0e10f ? background :
                                                      std::clamp(value, 0.0f, 65504.0f);
}
} // namespace ba
