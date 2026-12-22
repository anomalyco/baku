#pragma once

#include "snapshot.h"

#include "device/denoise.h"
#include "device/device.h"

namespace ccl
{
class Session;
class SessionParams;
} // namespace ccl

namespace ba
{
std::vector<uint8_t> load(const std::string &path);
void configure(ccl::Scene &scene, const Settings &job);
void apply_profile(ccl::Scene &scene, const CyclesProfile &profile);
ccl::DenoiserType effective_denoiser_type(const ccl::DeviceInfo &dev, const CyclesProfile &profile,
                                          bool force_oidn);
bool effective_denoise_use_gpu(const ccl::DeviceInfo &dev, const CyclesProfile &profile,
                               ccl::DenoiserType dtype);
int serve(ccl::Session &session, ccl::SessionParams params, const fs::path &scratch, bool oidn);
} // namespace ba
