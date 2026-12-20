#pragma once

#include "snapshot.h"

namespace ccl
{
class Session;
class SessionParams;
} // namespace ccl

namespace ba
{
std::vector<uint8_t> load(const std::string &path, size_t limit);
void configure(ccl::Scene &scene, const Settings &job);
void apply_profile(ccl::Scene &scene, const CyclesProfile &profile);
int serve(ccl::Session &session, ccl::SessionParams params, const fs::path &scratch, bool oidn);
} // namespace ba
