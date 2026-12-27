#include "live.h"
#include "aovs.h"
#include "bake.h"
#include "external.h"
#include "cycles_limits.h"

#include "device/device.h"
#include "scene/background.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "session/output_driver.h"
#include "session/session.h"
#include "util/log.h"
#include "util/path.h"

#include <OpenImageIO/sysutil.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ba
{
using namespace ccl;

struct Scratch {
  fs::path path;
  Scratch()
  {
    std::random_device rng;
    path = fs::temp_directory_path() /
           ("ba-cycles-" + std::to_string(rng()) + "-" + std::to_string(rng()));
#ifdef _WIN32
    require(fs::create_directory(path), "creating scratch directory failed");
#else
    require(::mkdir(path.c_str(), 0700) == 0, "creating scratch directory failed");
#endif
  }
  ~Scratch()
  {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

// Snapshot both inputs before verifying the bytes. A read-only mapping alone
// would not freeze the contents of a file still held by another process.
std::vector<uint8_t> load(const std::string &path)
{
#ifndef _WIN32
  int fd;
  if (path.starts_with("fd:")) {
    auto end = path.data() + path.size();
    auto parsed = std::from_chars(path.data() + 3, end, fd);
    require(parsed.ec == std::errc{} && parsed.ptr == end && fd >= 0, "invalid file descriptor");
    fd = dup(fd);
  } else {
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  }
  require(fd >= 0, "cannot open input");
  struct Close {
    int fd;
    ~Close() { close(fd); }
  } guard{fd};
  struct stat st{};
  require(!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
              uint64_t(st.st_size) <= std::vector<uint8_t>().max_size(),
          "invalid input file size or type");
  std::vector<uint8_t> data(st.st_size);
  for (size_t i = 0; i < data.size();) {
    auto n = pread(fd, data.data() + i, std::min(data.size() - i, size_t(1) << 26), i);
    if (n < 0 && errno == EINTR)
      continue;
    require(n > 0, "short input read");
    i += n;
  }
#else
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  auto len = in.tellg();
  require(len >= 0 && uint64_t(len) <= std::vector<uint8_t>().max_size(), "invalid input size");
  std::vector<uint8_t> data(static_cast<size_t>(len));
  require(bool(in.seekg(0).read(reinterpret_cast<char *>(data.data()), len)), "short input read");
#endif
  return data;
}

struct Combined final : OutputDriver {
  std::vector<float> pixels;
  bool complete = false;
  explicit Combined(size_t count) : pixels(count * 4) {}
  void write_render_tile(const Tile &tile) override
  {
    complete = tile.size == tile.full_size &&
               size_t(tile.size.x) * tile.size.y * 4 == pixels.size() &&
               tile.get_pass_pixels("Combined", 4, pixels.data());
  }
};

void checkpoint(const char *phase)
{
#ifdef __linux__
  using namespace std::chrono;
  auto now = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
  long long start = 0;
  if (auto *s = std::getenv("BA_START_NS"))
    start = std::strtoll(s, nullptr, 10);
  long pages = 0, rss = 0;
  std::ifstream("/proc/self/statm") >> pages >> rss;
  std::cerr << phase << " rss=" << rss * sysconf(_SC_PAGESIZE);
  if (start)
    std::cerr << " ms=" << (now - start) / 1e6;
  std::cerr << '\n';
#else
  (void)phase;
#endif
}

bool available_device(DeviceType type, DeviceInfo &result)
{
  for (auto info : Device::available_devices(DEVICE_MASK(type))) {
    if (info.type == type && info.error_msg.empty() && info.meets_driver_requirement) {
      result = info;
      return true;
    }
  }
  return false;
}

constexpr DeviceType device_priority[] = {
    DEVICE_METAL, DEVICE_OPTIX, DEVICE_CUDA, DEVICE_HIP, DEVICE_ONEAPI, DEVICE_CPU};

std::string available_devices()
{
  std::string out;
  std::vector<std::string> seen;
  for (DeviceType type : device_priority) {
    DeviceInfo info;
    if (!available_device(type, info))
      continue;
    const std::string name = Device::string_from_type(info.type);
    if (name.empty() || std::find(seen.begin(), seen.end(), name) != seen.end())
      continue;
    seen.push_back(name);
    if (!out.empty())
      out += ',';
    out += name;
  }
  return out;
}

DeviceInfo select_device(const std::string &name)
{
  if (name == "AUTO" || name == "GPU") {
    for (DeviceType type : device_priority) {
      DeviceInfo info;
      if (available_device(type, info))
        return info;
    }
    throw std::runtime_error("no Cycles device available");
  }
  const auto type = Device::type_from_string(name.c_str());
  require(type == DEVICE_CPU || type == DEVICE_CUDA || type == DEVICE_OPTIX || type == DEVICE_HIP ||
              type == DEVICE_METAL || type == DEVICE_ONEAPI,
          "unsupported device");
  DeviceInfo info;
  if (available_device(type, info))
    return info;
  throw std::runtime_error("requested device unavailable: " + name);
}

DenoiserType effective_denoiser_type(const DeviceInfo &dev, const CyclesProfile &profile,
                                     bool force_oidn)
{
  if (force_oidn)
    return DENOISER_OPENIMAGEDENOISE;
  const auto type = DenoiserType(profile.denoiser_type);
  if (type == DENOISER_OPTIX || type == DENOISER_DLSS) {
    if (dev.type != DEVICE_CPU && (dev.denoisers & type) != 0)
      return type;
  }
  return DENOISER_OPENIMAGEDENOISE;
}

bool effective_denoise_use_gpu(const DeviceInfo &dev, const CyclesProfile &profile,
                               DenoiserType dtype)
{
  if (dtype == DENOISER_OPTIX || dtype == DENOISER_DLSS)
    return dev.type != DEVICE_CPU && (dev.denoisers & dtype) != 0;
  if (profile.denoise_use_gpu == 1 || dev.type == DEVICE_CPU)
    return false;
  return (dev.denoisers & DENOISER_OPENIMAGEDENOISE) != 0;
}

void apply_profile(Scene &scene, const CyclesProfile &profile)
{
  auto *integrator = scene.integrator;
  SamplingPattern pattern;
  if (profile.sampling_pattern >= 0) {
    pattern = profile.sampling_pattern == SAMPLING_PATTERN_AUTOMATIC ?
                  SAMPLING_PATTERN_BLUE_NOISE_PURE :
                  SamplingPattern(profile.sampling_pattern);
  } else {
    pattern = profile.sobol ? SAMPLING_PATTERN_TABULATED_SOBOL :
                              SAMPLING_PATTERN_BLUE_NOISE_PURE;
  }
  integrator->set_sampling_pattern(pattern);
  integrator->set_use_adaptive_sampling(profile.adaptive_sampling);
  integrator->set_adaptive_threshold(profile.adaptive_threshold);
  integrator->set_adaptive_min_samples(profile.adaptive_min_samples);
  integrator->set_use_pixel_jitter(profile.use_pixel_jitter);
  integrator->set_min_bounce(profile.min_bounce);
  integrator->set_transparent_min_bounce(profile.transparent_min_bounce);
  integrator->set_light_sampling_threshold(profile.light_threshold);
  scene.film->set_filter_type(FilterType(profile.pixel_filter));
  scene.film->set_filter_width(profile.filter_width);
  integrator->set_max_bounce(profile.total);
  integrator->set_max_diffuse_bounce(profile.diffuse);
  integrator->set_max_glossy_bounce(profile.glossy);
  integrator->set_max_transmission_bounce(profile.transmission);
  integrator->set_transparent_max_bounce(profile.transparent);
  integrator->set_max_volume_bounce(profile.volume);
  integrator->set_caustics_reflective(profile.reflective);
  integrator->set_caustics_refractive(profile.refractive);
  integrator->set_volume_ray_marching(profile.ray_marching);
  integrator->set_volume_max_steps(profile.volume_steps);
  integrator->set_volume_step_rate(profile.step_rate);
  integrator->set_sample_clamp_direct(profile.direct);
  integrator->set_sample_clamp_indirect(profile.indirect);
  integrator->set_filter_glossy(profile.filter);
  integrator->set_ao_bounces(profile.fast_gi ? profile.ao_bounces : 0);
  integrator->set_ao_factor(profile.fast_gi && profile.fast_gi_method == 0 ? profile.ao_energy : 0.0f);
  integrator->set_ao_additive_factor(profile.fast_gi && profile.fast_gi_method == 1 ? profile.ao_energy :
                                                                                      0.0f);
  integrator->set_ao_distance(profile.ao_distance);
  integrator->set_use_light_tree(profile.light_tree);
  if (integrator->use_light_tree_is_modified())
    scene.light_manager->tag_update(&scene, LightManager::UPDATE_ALL);

  float scrambling_distance = profile.scrambling_distance;
  if (profile.auto_scrambling_distance) {
    int samples = integrator->get_aa_samples();
    if (samples == 0)
      samples = 4096;
    if (profile.adaptive_sampling) {
      const AdaptiveSampling adaptive_sampling = integrator->get_adaptive_sampling();
      if (adaptive_sampling.min_samples > 0)
        samples = std::min(samples, adaptive_sampling.min_samples);
    }
    if (samples > 0)
      scrambling_distance *= 4.0f / std::sqrt(float(samples));
  }
  if (pattern != SAMPLING_PATTERN_TABULATED_SOBOL)
    scrambling_distance = 1.0f;
  integrator->set_scrambling_distance(scrambling_distance);

  const auto &device = scene.device->info;
  const auto denoiser_type = effective_denoiser_type(device, profile, false);
  integrator->set_denoiser_type(denoiser_type);
  integrator->set_denoise_use_gpu(effective_denoise_use_gpu(device, profile, denoiser_type));
  integrator->set_denoiser_prefilter(DenoiserPrefilter(profile.denoiser_prefilter));
  integrator->set_denoiser_quality(DenoiserQuality(profile.denoiser_quality));
  const auto passes = profile.denoiser_input_passes == 1 ? DENOISER_PASS_NONE :
                      profile.denoiser_input_passes == 2 ? DENOISER_PASS_ALBEDO :
                                                           DENOISER_PASS_ALBEDO | DENOISER_PASS_NORMAL;
  integrator->set_denoiser_passes(passes);
  integrator->tag_update(&scene, Integrator::UPDATE_NONE);
  scene.film->set_exposure(profile.exposure);
  // Light roulette without the light tree also depends on film exposure.
  if (scene.film->exposure_is_modified())
    integrator->tag_modified();
  scene.background->set_transparent(profile.transparent_film);
  scene.background->set_transparent_glass(profile.film_transparent_glass);
  scene.background->set_transparent_roughness_threshold(profile.film_transparent_roughness);
  scene.background->tag_update(&scene);
}

void configure(Scene &scene, const Settings &job, const AovPlan *aovs)
{
  auto *integrator = scene.integrator;
  integrator->set_seed(job.seed);
  integrator->set_aa_samples(job.samples);
  apply_profile(scene, job.profile);
  // Match Blender's combined-pass catcher compositing. Explicit AOV
  // plates retain their separate coverage and transparent-film contract.
  scene.film->set_use_approximate_shadow_catcher(aovs == nullptr);
  integrator->set_use_denoise(job.denoise);
  if (aovs) {
    add_aov_passes(scene, *aovs);
  } else {
    auto *pass = scene.create_node<Pass>();
    pass->set_type(PASS_COMBINED);
    pass->set_name(ustring("Combined"));
  }
}

void configure(Scene &scene, const Settings &job)
{
  configure(scene, job, nullptr);
}

int run(int argc, char **argv)
{
  const std::string_view arg1 = argc > 1 ? argv[1] : "";
  if (argc == 2 && (arg1 == "--help" || arg1 == "-h")) {
    std::cout << R"(ba-cycles-worker --scene FILE --arena FILE [--device AUTO|GPU|CPU|CUDA|OPTIX|HIP|METAL|ONEAPI]
  --validate | --out-exr FILE [--out-png FILE] | --out-png FILE
  --oidn (alias --denoise)
  --aovs beauty,alpha,normal,depth,albedo,emission,diffuse_direct,glossy_direct,transmittance,holdout
    [--transparent-film | --holdout-object HEX_ID] [--depth-bg 0..65504]
  --bake-object HEX_ID --bake-type TYPE [--bake-margin PX] [--bake-pass-filter CSV]
    [--bake-corners FILE]
  --lease-object HEX_ID --lease JSON
ba-cycles-worker --serve stdio [--device AUTO|GPU|CPU|CUDA|OPTIX|HIP|METAL|ONEAPI] [--oidn]
ba-cycles-worker --dump-node-registry | --version [--features] | --features | --list-devices | -h | --help
)";
    return 0;
  }
  bool want_version = false, want_features = false, want_list_devices = false;
  bool metadata = argc > 1;
  for (int i = 1; i < argc && metadata; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--version")
      want_version = true;
    else if (arg == "--features")
      want_features = true;
    else if (arg == "--list-devices")
      want_list_devices = true;
    else
      metadata = false;
  }
  if (metadata) {
    if (want_version)
      std::cout << "ba-cycles-worker BSG1 Cycles 5.3.0\n";
    if (want_features)
      std::cout << "features=aovs,bake,bake_corners,serve,motion,hair,"
#ifdef WITH_OPENVDB
                   "volume,"
#endif
                   "external_lease,profile_v2,request_id,gpu_oidn,delta_arena\n";
    if (!want_list_devices)
      return 0;
    log_init(nullptr);
    const auto devices = available_devices();
    std::cout << "devices=" << devices << '\n';
    return 0;
  }
  log_init(nullptr);
  const auto base = fs::path(OIIO::Sysutil::this_program_path()).parent_path();
  const auto config = (base / "colormanagement" / "config.ocio").string();
  // Blender 5.3 sRGB/AgX uses this config and a tetrahedral display LUT.
  auto pinned = [&](const fs::path &file, std::string_view expected) {
    auto bytes = load(file.string());
    require(hex(digest({reinterpret_cast<const char *>(bytes.data()), bytes.size()})) == expected,
            "OCIO resource mismatch");
  };
  pinned(config, "1dfe785b6f59ac04860153646bcd1f39b7d90c2ccf27bf66df720fac452f9286");
  pinned(base / "colormanagement/luts/AgX_Base_sRGB.cube",
         "91f6d8a1db553d95621b93cc634e9086bfc66b8a31075257f0bc0e70ab1914d3");
#ifdef _WIN32
  require(!_putenv_s("OCIO", config.c_str()), "setting OCIO failed");
#else
  require(!setenv("OCIO", config.c_str(), 1), "setting OCIO failed");
#endif
  Scratch scratch;
  path_init(base.string(), scratch.path.string());
  if (argc == 2 && std::string_view(argv[1]) == "--dump-node-registry") {
    std::cout << registry_json() << '\n';
    return 0;
  }
  std::map<std::string, std::string> options;
  bool validate = false, denoise = false, transparent_film = false, bake_use_cage = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--transparent-film") {
      require(!transparent_film, "duplicate --transparent-film");
      transparent_film = true;
      continue;
    }
    if (arg == "--bake-use-cage") {
      require(!bake_use_cage, "duplicate --bake-use-cage");
      bake_use_cage = true;
      continue;
    }
    if (arg == "--oidn" || arg == "--denoise") {
      denoise = true;
      continue;
    }
    if (arg == "--validate") {
      validate = true;
      continue;
    }
    require(i + 1 < argc && (arg == "--scene" || arg == "--arena" || arg == "--out-exr" ||
                             arg == "--out-png" || arg == "--device" || arg == "--serve" ||
                             arg == "--aovs" || arg == "--holdout-object" ||
                             arg == "--depth-bg" || arg == "--bake-object" ||
                             arg == "--bake-type" || arg == "--bake-margin" ||
                             arg == "--bake-margin-type" || arg == "--bake-pass-filter" ||
                             arg == "--bake-corners" ||
                             arg == "--bake-material-slots" || arg == "--bake-normal-space" ||
                             arg == "--bake-normal-swizzle" || arg == "--bake-sources" ||
                             arg == "--bake-cage-object" || arg == "--bake-cage-extrusion" ||
                             arg == "--bake-max-ray-distance" ||
                             arg == "--lease" || arg == "--lease-object"),
            "invalid worker arguments");
    require(options.emplace(arg, argv[++i]).second, "duplicate option");
  }
  const bool live = options.contains("--serve");
  if (live)
    require(options.at("--serve") == "stdio" && !validate && !bake_use_cage &&
                options.size() == 1 + options.count("--device"),
            "usage: ba-cycles-worker --serve stdio [--device CPU|CUDA|OPTIX|HIP|METAL|ONEAPI] "
            "[--oidn]");
  const bool baking = options.contains("--bake-object");
  const bool leased = options.contains("--lease");
  const bool has_bake_extras =
      bake_use_cage || options.contains("--bake-margin") ||
      options.contains("--bake-margin-type") || options.contains("--bake-pass-filter") ||
      options.contains("--bake-corners") ||
      options.contains("--bake-material-slots") || options.contains("--bake-normal-space") ||
      options.contains("--bake-normal-swizzle") || options.contains("--bake-sources") ||
      options.contains("--bake-cage-object") || options.contains("--bake-cage-extrusion") ||
      options.contains("--bake-max-ray-distance");
  require(baking == options.contains("--bake-type") &&
              (baking || !has_bake_extras) &&
              (!baking || (!leased && !validate && !denoise)),
          "expected --bake-object ID --bake-type TYPE [--bake-margin PX] without OIDN");
  require(leased == options.contains("--lease-object") && (!leased || !validate),
          "expected --lease-object ID --lease JSON");
  int margin = 0;
  if (options.contains("--bake-margin")) {
    const auto &arg = options.at("--bake-margin");
    auto end = arg.data() + arg.size();
    auto value = std::from_chars(arg.data(), end, margin);
    require(value.ec == std::errc{} && value.ptr == end && margin >= 0 && margin <= 32767,
            "invalid bake margin");
  }
  auto exr = options["--out-exr"], png = options["--out-png"];
  require(live || (!options["--scene"].empty() && !options["--arena"].empty() &&
                   (validate ? exr.empty() && png.empty() : exr != png)),
          "usage: ba-cycles-worker --scene FILE --arena FILE [--device "
          "AUTO|GPU|CPU|CUDA|OPTIX|HIP|METAL|ONEAPI] [--oidn] "
          "(--validate | --out-exr FILE | --out-png FILE | both outputs)");

  const bool aov_mode = options.contains("--aovs");
  require(!aov_mode || (!live && !validate && !baking && !exr.empty()),
          "--aovs requires a one-shot --out-exr render");
  AovPlan aovs;
  if (aov_mode) {
    aovs = AovPlan::parse(options.at("--aovs"));
    require(png.empty() || aovs.has(AovKind::Beauty),
            "--out-png with --aovs requires beauty");
  }

  float depth_bg = 65504.0f;
  if (options.contains("--depth-bg")) {
    const auto &arg = options.at("--depth-bg");
    size_t end = 0;
    depth_bg = std::stof(arg, &end);
    require(aovs.has(AovKind::Depth) && end == arg.size() && depth_bg >= 0 && depth_bg <= 65504,
            "--depth-bg requires the depth AOV and a value in 0..65504");
  }
  const bool holdout = options.contains("--holdout-object");
  require(!transparent_film || (aov_mode && !holdout),
          "--transparent-film requires --aovs and cannot isolate a holdout object");
  require(!holdout || aovs.has(AovKind::Holdout),
          "--holdout-object requires the holdout AOV");

  require((exr.empty() || fs::path(exr).extension() == ".exr") &&
              (png.empty() || fs::path(png).extension() == ".png"),
          "output format mismatch");

#if defined(__GLIBC__)
  // Large sync allocations move between TBB threads on successive frames.
  // Limit stranded free space in per-thread arenas on long-lived GPU workers.
  // Leave explicit allocator policies and CPU renders alone.
  if (live && options.contains("--device") && options.at("--device") == "OPTIX" &&
      !std::getenv("MALLOC_ARENA_MAX") && !std::getenv("GLIBC_TUNABLES"))
    mallopt(M_ARENA_MAX, 4);
#endif
  SessionParams params;
  params.device = select_device(options.contains("--device") ? options.at("--device") : "CPU");
  if (params.device.type == DEVICE_METAL) {
    // Persistent and animated Metal renders change KernelData light/emission constants between
    // frames. PSO_SPECIALIZED_* bakes kernel_data_ into MTLFunctionConstantValues, forcing
    // MTLCompilerService to re-specialize PSOs on every animated plate (and can crash on complex
    // shaders). Match Blender's preview path (blender/device.cpp) with KERNEL_OPTIMIZATION_LEVEL_OFF
    // (PSO_GENERIC); CYCLES_METAL_SPECIALIZATION_LEVEL still overrides inside Cycles if set.
    params.device.kernel_optimization_level = KERNEL_OPTIMIZATION_LEVEL_OFF;
  }
  params.denoise_device = params.device;
  params.background = params.headless = true;
  params.use_auto_tile = false;
  SceneParams scene_params;
  // A lease supplies local-space positions. Keep transforms on the TLAS.
  scene_params.bvh_type = (live || leased) ? BVH_TYPE_DYNAMIC : BVH_TYPE_STATIC;
  scene_params.use_texture_cache = false;
  std::vector<uint8_t> pre_descriptor;
  MappedArena pre_arena;
  std::unique_ptr<Store> pre_store;
  if (!live) {
    pre_descriptor = load(options.at("--scene"));
    pre_arena = MappedArena::open(options.at("--arena"));
    pre_store = std::make_unique<Store>(pre_descriptor, pre_arena.bytes());
    if (pre_store->has_osl_asset()) {
#ifdef WITH_OSL
      scene_params.shadingsystem = SHADINGSYSTEM_OSL;
#else
      throw std::runtime_error("OSL ShaderNodeScript requires ba-cycles-worker built with WITH_CYCLES_OSL");
#endif
    }
  }
  Session session(params, scene_params);
  require(!session.device->have_error(), "Cycles device initialization failed");
  checkpoint("session");
  std::cerr << "device=" << params.device.description << " id=" << params.device.id << '\n';

  if (live)
    return serve(session, params, scratch.path, denoise);
  Settings settings;
  Sync sync;
  {
    Store &store = *pre_store;
    settings = populate(*session.scene, store, scratch.path, sync);
    check_gpu_work(gpu_work_states(*session.device), settings.width, settings.height,
                   settings.samples);
    if (denoise) {
      const auto denoiser_type =
          effective_denoiser_type(session.device->info, settings.profile, false);
      check_denoise(*session.scene, settings.width, settings.height,
                    effective_denoise_use_gpu(session.device->info, settings.profile,
                                              denoiser_type));
    }
    validate_display(settings.display);
    std::cout << "{\"root\":\"" << hex(store.root) << "\",\"revision\":" << store.revision
              << ",\"slabs\":" << store.entries.size() << "}\n";
    pre_store.reset();
    pre_descriptor.clear();
    pre_descriptor.shrink_to_fit();
    pre_arena = MappedArena{};
  }
  if (validate)
    return 0;

  // AOV coverage is defined against an opaque world unless the caller
  // explicitly selects transparent film, regardless of source settings.
  if (aov_mode)
    settings.profile.transparent_film = transparent_film;
  // With the worker's opaque world, Cycles accumulates holdout coverage
  // in Combined transparency. An entity ID selects one instance, not its
  // shared geometry, so other copies remain visible.
  if (holdout)
    sync.target(options.at("--holdout-object")).node->set_use_holdout(true);
  settings.denoise = denoise;
  configure(*session.scene, settings, aov_mode ? &aovs : nullptr);
  if (baking) {
    auto *target = sync.target(options.at("--bake-object")).node;
    BakeOptions bake_opts;
    bake_opts.type = options.at("--bake-type");
    bake_opts.pass_filter =
        options.contains("--bake-pass-filter") ? options.at("--bake-pass-filter") : "";
    std::vector<uint8_t> corners;
    if (options.contains("--bake-corners")) {
      require(!margin, "a corner bake has no margin");
      corners = load(options.at("--bake-corners"));
      require(!corners.empty(), "empty bake corner list");
      bake_opts.corners = corners;
    }
    bake_opts.margin = margin;
    if (options.contains("--bake-margin-type"))
      bake_opts.margin_type = options.at("--bake-margin-type");
    if (options.contains("--bake-material-slots")) {
      const auto &csv = options.at("--bake-material-slots");
      size_t pos = 0;
      while (pos < csv.size()) {
        const auto comma = csv.find(',', pos);
        const auto token = csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!token.empty()) {
          int slot = 0;
          auto res = std::from_chars(token.data(), token.data() + token.size(), slot);
          require(res.ec == std::errc{} && res.ptr == token.data() + token.size() && slot >= 0,
                  "invalid bake material slot");
          bake_opts.material_slots.push_back(slot);
        }
        if (comma == std::string::npos)
          break;
        pos = comma + 1;
      }
    }
    if (options.contains("--bake-normal-space"))
      bake_opts.normal_space = options.at("--bake-normal-space");
    if (options.contains("--bake-normal-swizzle")) {
      const auto &csv = options.at("--bake-normal-swizzle");
      std::vector<std::string> parts;
      size_t pos = 0;
      while (true) {
        const auto comma = csv.find(',', pos);
        parts.push_back(csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
        if (comma == std::string::npos)
          break;
        pos = comma + 1;
      }
      require(parts.size() == 3, "expected 3 comma-separated normal swizzle axes");
      bake_opts.normal_r = parts[0];
      bake_opts.normal_g = parts[1];
      bake_opts.normal_b = parts[2];
    }
    if (options.contains("--bake-sources")) {
      bake_opts.selected_to_active = true;
      const auto &csv = options.at("--bake-sources");
      size_t pos = 0;
      while (pos < csv.size()) {
        const auto comma = csv.find(',', pos);
        const auto token = csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!token.empty())
          bake_opts.sources.push_back(sync.target(token).node);
        if (comma == std::string::npos)
          break;
        pos = comma + 1;
      }
    }
    bake_opts.use_cage = bake_use_cage;
    if (options.contains("--bake-cage-object"))
      bake_opts.cage = sync.target(options.at("--bake-cage-object")).node;
    if (options.contains("--bake-cage-extrusion")) {
      const auto &arg = options.at("--bake-cage-extrusion");
      char *end = nullptr;
      const float val = std::strtof(arg.c_str(), &end);
      require(end && *end == '\0' && std::isfinite(val) && val >= 0.0f,
              "invalid bake cage extrusion");
      bake_opts.cage_extrusion = val;
    }
    if (options.contains("--bake-max-ray-distance")) {
      const auto &arg = options.at("--bake-max-ray-distance");
      char *end = nullptr;
      const float val = std::strtof(arg.c_str(), &end);
      require(end && *end == '\0' && std::isfinite(val) && val >= 0.0f,
              "invalid bake max ray distance");
      bake_opts.max_ray_distance = val;
    }
    auto texels = bake(session, params, target, settings, bake_opts, exr, png);
    std::cout << "{\"texels\":" << texels << "}\n";
    return 0;
  }
  ExternalLease lease;
  if (leased) {
    auto &object = sync.target(options.at("--lease-object"));
    lease.attach(session, static_cast<ccl::Mesh *>(sync.shapes.at(object.mesh).node),
                 options.at("--lease"));
  }
  params.samples = settings.samples;
  BufferParams buffer;
  buffer.width = buffer.full_width = settings.width;
  buffer.height = buffer.full_height = settings.height;
  AovDriver *aov_result = nullptr;
  Combined *combined_result = nullptr;
  if (aov_mode) {
    auto driver = std::make_unique<AovDriver>(aovs, size_t(settings.width) * settings.height, holdout, depth_bg);
    aov_result = driver.get();
    session.set_output_driver(std::move(driver));
  } else {
    auto driver = std::make_unique<Combined>(size_t(settings.width) * settings.height);
    combined_result = driver.get();
    session.set_output_driver(std::move(driver));
  }
  session.reset(params, buffer);
  session.start();
  session.wait();
  if (session.progress.get_error())
    throw std::runtime_error(session.progress.get_error_message());
  require(!session.progress.get_cancel() && !session.device->have_error(),
          "incomplete Cycles render");
  if (aov_mode) {
    require(aov_result->complete(), "incomplete Cycles AOV render");
    if (leased)
      std::cout << lease.stats() << '\n';
    aov_result->write_exr(settings.width, settings.height, exr);
    if (!png.empty()) {
      write_images(aov_result->beauty_pixels(), settings.width, settings.height, settings.display,
                   std::string(), png);
    }
  } else {
    require(combined_result->complete, "incomplete Cycles render");
    if (leased)
      std::cout << lease.stats() << '\n';
    write_images(combined_result->pixels, settings.width, settings.height, settings.display, exr,
                 png);
  }
  checkpoint("rendered");
  return 0;
}
} // namespace ba

int main(int argc, char **argv)
{
  try {
    return ba::run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "ba-cycles-worker: " << e.what() << '\n';
    return 1;
  }
}
