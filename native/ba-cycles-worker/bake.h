#pragma once
#include "bsg_reader.h"
#include <span>
#include <string>
#include <vector>
namespace ccl
{
class Object;
class Session;
class SessionParams;
} // namespace ccl
namespace ba
{
struct Settings;

struct BakeOptions {
  std::string type;
  std::string pass_filter;
  int margin = 0;
  std::string margin_type = "EXTEND";
  std::vector<int> material_slots;
  std::string normal_space = "TANGENT";
  std::string normal_r = "POS_X";
  std::string normal_g = "POS_Y";
  std::string normal_b = "POS_Z";
  bool selected_to_active = false;
  std::vector<ccl::Object *> sources;
  bool use_cage = false;
  ccl::Object *cage = nullptr;
  float cage_extrusion = 0.0f;
  float max_ray_distance = 0.0f;
  std::span<const uint8_t> corners = {};
};

size_t bake(ccl::Session &, ccl::SessionParams, ccl::Object *, const Settings &,
            const BakeOptions &, const std::string &, const std::string &);
} // namespace ba