#pragma once
#include "bsg_reader.h"

#include <cmath>
#include <locale>
#include <sstream>

namespace ba
{
// Optional source settings recorded by the Blender importer. A legacy/native
// snapshot retains the worker defaults. Do not accept sample counts, paths,
// devices, shader data or other job overrides from this record.
struct CyclesProfile {
  int total = 12, diffuse = 4, glossy = 4, transmission = 12, transparent = 8, volume = 0;
  float direct = 0, indirect = 10, filter = 1, exposure = 1;
  bool light_tree = true, transparent_film = false, world_mis = true;
  int map_resolution = 0;
  bool reflective = true, refractive = true, ray_marching = false;
  int volume_steps = 1024;
  float step_rate = 1.0f;
  bool sobol = false;
  int pixel_filter = 2;
  float filter_width = 1.5f, light_threshold = 0.01f;
  bool fast_gi = false;
  int ao_bounces = 1, fast_gi_method = 0;
  float ao_energy = 1.0f, ao_distance = 10.0f;
  bool adaptive_sampling = false;
  float adaptive_threshold = 0.01f;
  int adaptive_min_samples = 0;
  float dither = 0.0f;
  int min_bounce = 0;
  int transparent_min_bounce = 0;
  bool use_pixel_jitter = false;
  int sampling_pattern = -1; // -1 = use legacy bool sobol; 0..=5 = SamplingPattern
  float scrambling_distance = 1.0f;
  bool auto_scrambling_distance = false;
  bool film_transparent_glass = false;
  float film_transparent_roughness = 0.1f;
  int denoiser_type = 0;
  uint8_t denoise_use_gpu = 0;
  int denoiser_prefilter = 3;
  int denoiser_quality = 1;
  int denoiser_input_passes = 3;
  bool use_animated_seed = false;
  std::string display_device;
  float pixel_aspect_x = 1.0f, pixel_aspect_y = 1.0f;
  bool world_use_shadows = true, world_use_caustics = false;
  int world_max_bounces = 1024;
  bool cam_is_pano = false;
  uint8_t pano_type = 2;
  float fisheye_fov = 3.14159265f, fisheye_lens = 10.5f;

  bool operator==(const CyclesProfile &) const = default;

  static CyclesProfile read(const std::string &source)
  {
    CyclesProfile p;
    if (!source.starts_with("ba-blend "))
      return p;
    std::istringstream in(source.substr(9));
    in.imbue(std::locale::classic());
    int version;
    std::string tag;
    if (!(in >> version >> tag) || tag != "cycles-v1")
      return p;
    int fast_gi = 0, method = 0;
    in >> p.total >> p.diffuse >> p.glossy >> p.transmission >> p.transparent >> p.volume >>
        p.direct >> p.indirect >> p.filter >> p.exposure >> p.light_tree >> p.transparent_film >>
        p.world_mis >> p.map_resolution >> fast_gi >> p.ao_bounces >> method >> p.ao_energy >>
        p.ao_distance;
    require(bool(in), "invalid Cycles profile");
    std::string extra_tag;
    if (in >> extra_tag) {
      require(extra_tag == "cycles-v2", "invalid Cycles profile");
      int adaptive = 0;
      require(bool(in >> adaptive >> p.adaptive_threshold >> p.adaptive_min_samples) &&
                  adaptive >= 0 && adaptive <= 1 &&
                  std::isfinite(p.adaptive_threshold) && p.adaptive_threshold >= 0.0f &&
                  p.adaptive_threshold <= 1.0f &&
                  p.adaptive_min_samples >= 0 && p.adaptive_min_samples <= INT32_MAX,
              "invalid adaptive sampling settings");
      p.adaptive_sampling = adaptive != 0;
      if (!in.eof()) {
        float dither = 0.0f;
        if (in >> dither) {
          require(std::isfinite(dither) && dither >= 0.0f,
                  "invalid dither settings");
          p.dither = dither;
        }
      }
    }
    require(in.eof(), "invalid Cycles profile");
    require(fast_gi >= 0 && fast_gi <= 1 && method >= 0 && method <= 1 && p.ao_bounces >= 0 &&
                p.ao_bounces < INT32_MAX,
            "invalid Fast GI settings");
    p.fast_gi = fast_gi != 0;
    p.fast_gi_method = method;
    for (int count : {p.total, p.diffuse, p.glossy, p.transmission, p.transparent, p.volume})
      require(count >= 0 && count < INT32_MAX, "invalid bounce count");
    auto valid = [](float n) { return std::isfinite(n) && n >= 0.0f; };
    // Cycles uses signed row offsets into its (width + 1) x height CDF.
    const int64_t width = p.map_resolution;
    require(width == 0 || (width >= 4 && (width + 1) * (width / 2) <= INT32_MAX),
            "invalid environment map resolution");
    require(valid(p.direct) && valid(p.indirect) && valid(p.filter) &&
                valid(p.exposure) && valid(p.ao_energy) &&
                std::isfinite(p.ao_distance) && p.ao_distance >= 0,
            "invalid Cycles settings");
    return p;
  }
};

inline void read_cycles_profile_v2(Reader r, CyclesProfile &p)
{
  const uint32_t version = r.u32();
  require(version == 1 || version == 2, "unsupported Cycles profile version");
  const uint32_t flags = r.u32();
  require(flags <= 31, "invalid Cycles profile flags");
  const float adaptive_threshold = r.f32();
  const uint32_t adaptive_min_samples = r.u32();
  const uint32_t min_bounce = r.u32();
  const uint32_t transparent_min_bounce = r.u32();
  const uint32_t sampling_pattern = r.u32();
  const float scrambling_distance = r.f32();
  const float film_transparent_roughness = r.f32();
  const uint32_t denoiser_type = r.u32();
  const uint8_t denoise_use_gpu = r.u8();
  const uint8_t denoiser_prefilter = r.u8();
  const uint8_t denoiser_quality = r.u8();
  const uint8_t denoiser_input_passes = r.u8();
  const float dither_intensity = r.f32();
  std::string display_device = r.text();
  float pixel_aspect_x = 1.0f, pixel_aspect_y = 1.0f;
  bool world_use_shadows = true, world_use_caustics = false;
  uint32_t world_max_bounces = 1024;
  bool cam_is_pano = false;
  uint8_t pano_type = 2;
  float fisheye_fov = 3.14159265f, fisheye_lens = 10.5f;
  if (version == 2) {
    pixel_aspect_x = r.f32();
    pixel_aspect_y = r.f32();
    const uint8_t world_flags = r.u8();
    world_max_bounces = r.u32();
    const uint8_t pano_flag = r.u8();
    pano_type = r.u8();
    fisheye_fov = r.f32();
    fisheye_lens = r.f32();
    require(std::isfinite(pixel_aspect_x) && pixel_aspect_x > 0.0f &&
                std::isfinite(pixel_aspect_y) && pixel_aspect_y > 0.0f,
            "invalid pixel aspect ratio");
    require(world_flags <= 3 && world_max_bounces < INT32_MAX, "invalid world Cycles settings");
    require(pano_flag <= 1 && pano_type <= 6 && std::isfinite(fisheye_fov) && fisheye_fov > 0.0f &&
                std::isfinite(fisheye_lens) && fisheye_lens > 0.0f,
            "invalid panorama camera settings");
    world_use_shadows = (world_flags & 1u) != 0;
    world_use_caustics = (world_flags & 2u) != 0;
    cam_is_pano = pano_flag != 0;
  }
  r.end();
  auto valid = [](float n) { return std::isfinite(n) && n >= 0.0f; };
  require(valid(adaptive_threshold) && valid(scrambling_distance) &&
              valid(film_transparent_roughness) && valid(dither_intensity),
          "invalid Cycles profile float");
  require(adaptive_min_samples <= INT32_MAX && min_bounce < INT32_MAX &&
              transparent_min_bounce < INT32_MAX,
          "invalid Cycles profile bounce count");
  require(sampling_pattern <= 5, "invalid Cycles sampling pattern");
  require(denoiser_type == 0 || denoiser_type == 2 || denoiser_type == 4 || denoiser_type == 8,
          "invalid Cycles denoiser type");
  require(denoise_use_gpu <= 2 && denoiser_prefilter >= 1 && denoiser_prefilter <= 3 &&
              denoiser_quality >= 1 && denoiser_quality <= 3 &&
              denoiser_input_passes >= 1 && denoiser_input_passes <= 3,
          "invalid Cycles denoiser settings");
  p.adaptive_sampling = (flags & 1u) != 0;
  p.use_pixel_jitter = (flags & 2u) != 0;
  p.auto_scrambling_distance = (flags & 4u) != 0;
  p.film_transparent_glass = (flags & 8u) != 0;
  p.use_animated_seed = (flags & 16u) != 0;
  p.adaptive_threshold = adaptive_threshold;
  p.adaptive_min_samples = int(adaptive_min_samples);
  p.min_bounce = int(min_bounce);
  p.transparent_min_bounce = int(transparent_min_bounce);
  p.sampling_pattern = int(sampling_pattern);
  p.scrambling_distance = scrambling_distance;
  p.film_transparent_roughness = film_transparent_roughness;
  p.denoiser_type = int(denoiser_type);
  p.denoise_use_gpu = denoise_use_gpu;
  p.denoiser_prefilter = int(denoiser_prefilter);
  p.denoiser_quality = int(denoiser_quality);
  p.denoiser_input_passes = int(denoiser_input_passes);
  p.dither = dither_intensity;
  p.display_device = display_device;
  p.pixel_aspect_x = pixel_aspect_x;
  p.pixel_aspect_y = pixel_aspect_y;
  p.world_use_shadows = world_use_shadows;
  p.world_use_caustics = world_use_caustics;
  p.world_max_bounces = int(world_max_bounces);
  p.cam_is_pano = cam_is_pano;
  p.pano_type = pano_type;
  p.fisheye_fov = fisheye_fov;
  p.fisheye_lens = fisheye_lens;
}
} // namespace ba
