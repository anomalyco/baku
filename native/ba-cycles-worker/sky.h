#pragma once
#include "bsg_reader.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

namespace ba
{
// BASKY001: model, sun disc and 13 little-endian f32 values. Only a
// color/vector environment interface is exposed to the compact graph.
inline ccl::SkyTextureNode *sky_node(ccl::ShaderGraph &graph, Bytes data)
{
  using namespace ccl;
  Reader r{data.subspan(8)};
  const auto model = r.u32(), disc = r.u32();
  require(model <= NODE_SKY_MULTIPLE_SCATTERING && disc <= 1, "invalid sky model");
  auto *sky = graph.create_node<SkyTextureNode>();
  sky->set_sky_type(NodeSkyType(model));
  sky->set_sun_disc(disc);
  const float x = r.f32(), y = r.f32(), z = r.f32();
  const auto direction = make_float3(x, y, z);
  require(len_squared(direction) <= 1e16f, "invalid sun direction");
  sky->set_sun_direction(safe_normalize(direction));
  auto parameter = [&](float low, float high) {
    const float v = r.f32();
    require(v >= low && v <= high, "sky parameter out of bounds");
    return v;
  };
  sky->set_turbidity(parameter(1, 10));
  sky->set_ground_albedo(parameter(0, 1));
  sky->set_sun_size(parameter(0, 6.284f));
  auto finite = [&]() {
    const float v = r.f32();
    require(std::isfinite(v), "sky parameter out of bounds");
    return v;
  };
  auto non_negative = [&]() {
    const float v = r.f32();
    require(std::isfinite(v) && v >= 0.0f, "sky parameter out of bounds");
    return v;
  };
  sky->set_sun_intensity(non_negative());
  sky->set_sun_elevation(finite());
  sky->set_sun_rotation(finite());
  sky->set_altitude(parameter(0, 1e5f));
  sky->set_air_density(parameter(0, 1000));
  sky->set_aerosol_density(parameter(0, 1000));
  sky->set_ozone_density(parameter(0, 1000));
  r.end();
  return sky;
}
} // namespace ba
