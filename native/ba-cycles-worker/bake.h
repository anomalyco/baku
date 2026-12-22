#pragma once
#include "bsg_reader.h"
namespace ccl
{
class Session;
class SessionParams;
} // namespace ccl
namespace ba
{
struct Settings;
size_t bake(ccl::Session &, ccl::SessionParams, ccl::Object *, const Settings &,
            const std::string &, const std::string &, int, const std::string &,
            const std::string &);
} // namespace ba
