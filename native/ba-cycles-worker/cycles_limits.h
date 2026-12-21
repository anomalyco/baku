#pragma once
// Shapes the pinned single-tile Cycles session can address. Each check
// follows an int product in Cycles 5.3; none is a resource budget.
#include "bsg_reader.h"
#include "work_size.h"

#include "device/device.h"
#include "device/queue.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"

#include <limits>
#include <set>
#include <utility>
#include <vector>

namespace ba
{
// The fewest path states WorkTileScheduler can receive on this device, or
// -1 for the CPU integrator, which has no such scheduler.
inline int gpu_work_states(ccl::Device &device)
{
  if (device.info.type == ccl::DEVICE_CPU)
    return -1;
  const auto queue = device.gpu_queue_create();
  require(queue != nullptr, "missing Cycles GPU queue");
  // No state of unbounded size fits, which yields the fewest states the
  // queue can report. PathTraceWorkGPU schedules an eighth of its states.
  return queue->num_concurrent_states(std::numeric_limits<size_t>::max()) / 8;
}

// GPU path tracing schedules the frame through WorkTileScheduler.
inline void check_gpu_work(int states, int width, int height, int samples)
{
  require(states < 0 ||
              (states > 0 && max_work_tiles(width, height, samples, states) <= INT32_MAX),
          "Cycles GPU work tile count overflow");
}

// An upper bound of the render buffer pass stride after Film::update_passes
// with denoising: the current passes and every pass it can add for them.
inline int denoise_pass_stride(ccl::Scene &scene)
{
  using namespace ccl;
  std::set<std::pair<PassType, PassMode>> seen;
  std::vector<std::pair<PassType, PassMode>> pending;
  int stride = 0;
  const auto key = [](PassType type, PassMode mode) {
    return std::pair{type, Pass::get_info(type, mode).support_denoise ? mode : PassMode::NOISY};
  };
  // Unnamed automatic passes merge into a pass of the same type and mode.
  const auto add = [&](PassType type, PassMode mode = PassMode::NOISY) {
    const auto pass = key(type, mode);
    if (!seen.insert(pass).second)
      return;
    const auto info = Pass::get_info(pass.first, pass.second);
    if (info.is_written)
      stride += info.num_components;
    pending.push_back(pass);
  };
  for (const Pass *pass : scene.passes) {
    const auto info = pass->get_info();
    if (info.is_written)
      stride += info.num_components;
    const auto current = key(pass->get_type(), pass->get_mode());
    if (seen.insert(current).second)
      pending.push_back(current);
  }
  add(scene.film->get_display_pass());
  add(PASS_COMBINED);
  if (scene.integrator->get_adaptive_sampling().use) {
    add(PASS_SAMPLE_COUNT);
    add(PASS_ADAPTIVE_AUX_BUFFER);
  }
  const auto guides = scene.integrator->get_denoiser_passes();
  for (const auto [mask, type] :
       {std::pair{DENOISER_PASS_ALBEDO, PASS_DENOISING_ALBEDO},
        std::pair{DENOISER_PASS_SPECULAR_ALBEDO, PASS_DENOISING_SPECULAR_ALBEDO},
        std::pair{DENOISER_PASS_NORMAL, PASS_DENOISING_NORMAL},
        std::pair{DENOISER_PASS_ROUGHNESS, PASS_DENOISING_ROUGHNESS},
        std::pair{DENOISER_PASS_DEPTH, PASS_DENOISING_DEPTH},
        std::pair{DENOISER_PASS_BACKWARD_MOTION, PASS_DENOISING_BACKWARD_MOTION},
        std::pair{DENOISER_PASS_SPECULAR_MOTION, PASS_DENOISING_SPECULAR_MOTION}})
    if (guides & mask)
      add(type);
  if (scene.has_shadow_catcher() || Pass::contains(scene.passes, PASS_SHADOW_CATCHER)) {
    add(PASS_SHADOW_CATCHER);
    add(PASS_SHADOW_CATCHER_SAMPLE_COUNT);
    add(PASS_SHADOW_CATCHER_MATTE);
    add(PASS_BACKGROUND);
  }
  // Cycles enables volume passes for referenced shaders with a volume link.
  bool volume = false;
  for (const Shader *shader : scene.shaders)
    volume |= shader->reference_count() && shader->has_volume;
  if (volume) {
    for (const auto mode : {PassMode::NOISY, PassMode::DENOISED}) {
      add(PASS_VOLUME_SCATTER, mode);
      add(PASS_VOLUME_TRANSMIT, mode);
    }
    add(PASS_SAMPLE_COUNT);
    add(PASS_VOLUME_MAJORANT);
    add(PASS_VOLUME_MAJORANT_SAMPLE_COUNT);
  }
  while (!pending.empty()) {
    const auto [type, mode] = pending.back();
    pending.pop_back();
    const auto info = Pass::get_info(type, mode);
    for (const auto part : {info.divide_type, info.direct_type, info.indirect_type})
      if (part != PASS_NONE)
        add(part);
    if (info.support_denoise)
      add(type, PassMode::DENOISED);
  }
  return stride;
}

// DenoiserGPU offsets into the render buffer by int products of pixel
// count and pass stride. OIDN indexes its float3 scratch pass by int.
inline void check_denoise(ccl::Scene &scene, int width, int height, bool gpu)
{
  const int components = gpu ? denoise_pass_stride(scene) : 3;
  require(components > 0 && int64_t(width) * height <= INT32_MAX / components,
          "Cycles denoiser buffer offset overflow");
}
} // namespace ba