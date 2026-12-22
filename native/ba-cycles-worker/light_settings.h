#pragma once
#include "cycles_profile.h"
#include "scene/light.h"
#include "scene/object.h"

#include <cmath>

namespace ba
{
inline void read_light_settings_header(Reader &r, CyclesProfile &p)
{
  const auto mode = r.u32(), steps = r.u32();
  const float rate = r.f32();
  require(mode <= 7 && steps >= 2 && steps <= INT32_MAX &&
              std::isfinite(rate) && rate > 0.0f,
          "invalid volume and caustic settings");
  p.reflective = mode & 1;
  p.refractive = mode & 2;
  p.ray_marching = mode & 4;
  p.volume_steps = int(steps);
  p.step_rate = rate;
  const auto sobol = r.u32(), filter = r.u32();
  p.filter_width = r.f32();
  p.light_threshold = r.f32();
  require(sobol <= 1 && filter <= 2 && p.filter_width >= 0.0f &&
              p.light_threshold >= 0.f && p.light_threshold <= 1.f, "invalid sampler settings");
  p.sobol = sobol;
  p.pixel_filter = int(filter);
}

inline RaySettings read_ray_settings(Reader &r)
{
  RaySettings a;
  a.flags = r.u32();
  a.pass = r.u32();
  a.spread = r.f32();
  a.receiver = r.u8();
  a.lights = r.u64();
  a.blocker = r.u8();
  a.shadows = r.u64();
  a.light_flags = r.u32();
  a.max_bounces = r.u32();
  require(a.flags < 1024 && a.pass <= 32767 &&
              a.spread >= 0 && a.spread <= 3.141593f && a.receiver < 64 && a.blocker < 64 &&
              a.light_flags < 4 && a.max_bounces <= INT32_MAX,
          "invalid object ray settings");
  return a;
}

inline void read_light_settings(Reader r, CyclesProfile &p, std::map<std::string, RaySettings> &rays)
{
  read_light_settings_header(r, p);
  while (!r.bytes.empty()) {
    auto name = r.text();
    auto a = read_ray_settings(r);
    require(!name.empty() && rays.emplace(std::move(name), a).second,
            "invalid object ray settings");
  }
}

inline void read_light_settings_v2(Reader r, CyclesProfile &p, std::map<Id, RaySettings> &rays)
{
  read_light_settings_header(r, p);
  while (!r.bytes.empty()) {
    const auto entity = r.id();
    auto a = read_ray_settings(r);
    require(entity != Id{} && rays.emplace(entity, a).second, "invalid object ray settings");
  }
}

inline void apply_rays(ccl::Scene &scene, ccl::Object *obj, const RaySettings &a, bool emitter)
{
  obj->set_use_holdout(a.flags & 1);
  obj->set_is_shadow_catcher(a.flags & 2);
  obj->set_pass_id(int(a.pass));
  obj->set_receiver_light_set(a.receiver);
  obj->set_light_set_membership(a.lights);
  obj->set_blocker_shadow_set(a.blocker);
  obj->set_shadow_set_membership(a.shadows);
  if (obj->is_modified())
    obj->tag_update(&scene);
  if (emitter) {
    auto *light = static_cast<ccl::Light *>(obj->get_geometry());
    light->set_cast_shadow(!(a.flags & 4));
    light->set_use_mis(!(a.flags & 8));
    light->set_use_caustics(a.light_flags & 2);
    light->set_max_bounces(int(a.max_bounces));
    if (auto *area = dynamic_cast<ccl::AreaLight *>(light)) {
      area->set_spread(a.spread);
      area->set_is_portal(a.light_flags & 1);
    }
    light->tag_update(&scene);
  }
}
} // namespace ba
