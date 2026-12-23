#include "control.h"
#include "scene/integrator.h"
#include "bsg_reader.h"
#include "optix_sync.h"
#include "ranges.h"

#include <json.hpp>

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <memory>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ba
{
using Json = nlohmann::json;

static uint64_t number(const Json &value, uint64_t limit)
{
  require(value.is_number_unsigned() && value.get<uint64_t>() <= limit, "invalid unsigned field");
  return value.get<uint64_t>();
}

bool receive(Request &job)
{
  std::string line;
  if (!std::getline(std::cin, line)) {
    require(std::cin.eof() && !std::cin.bad(), "invalid control line");
    return false;
  }
  job = {};
  job.received = Clock::now();
  require(line.find('\0') == std::string::npos,
          "NUL in control frame");
  const auto msg = Json::parse(line, [](int depth, Json::parse_event_t, Json &) {
    require(depth <= 3, "nested control object");
    return true;
  });
  job.revision = number(msg.at("revision"), UINT64_MAX);
  job.request_id = msg.contains("request_id") ? number(msg.at("request_id"), UINT64_MAX) :
                                                job.revision;
  if (msg.contains("denoise")) {
    require(msg.at("denoise").is_boolean(), "invalid denoise field");
    job.denoise = msg.at("denoise").get<bool>();
  }
  if (msg.contains("delta_arena")) {
    require(msg.at("delta_arena").is_boolean(), "invalid delta_arena field");
    job.delta_arena = msg.at("delta_arena").get<bool>();
  }
  job.width = number(msg.at("width"), INT32_MAX);
  job.height = number(msg.at("height"), INT32_MAX);
  check_frame_shape(job.width, job.height);
  job.scene = msg.at("bsg_path").get<std::string>();
  job.arena = msg.at("arena_path").get<std::string>();
  for (auto *path : {&job.scene, &job.arena})
    require(!path->empty() && path->find('\0') == std::string::npos, "bad input path");
  const auto command = msg.value("command", "render");
  if (command == "bake") {
    job.bake_object = msg.at("bake_object").get<std::string>();
    job.bake_type = msg.at("bake_type").get<std::string>();
    job.bake_pass_filter = msg.contains("bake_pass_filter")
                               ? msg.at("bake_pass_filter").get<std::string>()
                               : "";
    job.margin = msg.contains("bake_margin") ? number(msg.at("bake_margin"), 32767) : 0;
    job.bake_margin_type = msg.value("bake_margin_type", "EXTEND");
    job.bake_material_slots.clear();
    if (msg.contains("bake_material_slots") && msg.at("bake_material_slots").is_array()) {
      for (const auto &slot : msg.at("bake_material_slots"))
        job.bake_material_slots.push_back(int(number(slot, INT32_MAX)));
    }
    job.bake_normal_space = msg.value("bake_normal_space", "TANGENT");
    job.bake_normal_r = msg.value("bake_normal_r", "POS_X");
    job.bake_normal_g = msg.value("bake_normal_g", "POS_Y");
    job.bake_normal_b = msg.value("bake_normal_b", "POS_Z");
    job.bake_sources.clear();
    if (msg.contains("bake_sources") && msg.at("bake_sources").is_array()) {
      for (const auto &src : msg.at("bake_sources"))
        job.bake_sources.push_back(src.get<std::string>());
    }
    job.bake_use_cage = msg.value("bake_use_cage", false);
    job.bake_cage_object = msg.value("bake_cage_object", "");
    job.bake_cage_extrusion = msg.value("bake_cage_extrusion", 0.0f);
    job.bake_max_ray_distance = msg.value("bake_max_ray_distance", 0.0f);
    job.exr = msg.value("out_exr", "");
    job.png = msg.value("out_png", "");
    require(!job.bake_object.empty() && job.exr != job.png &&
                job.exr.find('\0') == std::string::npos &&
                job.png.find('\0') == std::string::npos &&
                (job.exr.empty() || std::filesystem::path(job.exr).extension() == ".exr") &&
                (job.png.empty() || std::filesystem::path(job.png).extension() == ".png"),
            "invalid bake request");
    return true;
  }
  if (command == "lease") {
    job.lease_object = msg.at("lease_object").get<std::string>();
    require(!job.lease_object.empty() && msg.at("lease").is_object(), "invalid lease");
    job.lease = msg.at("lease").dump();
    job.milestones = {int(number(msg.at("samples"), ccl::Integrator::MAX_SAMPLES))};
    require(job.milestones.front() > 0, "invalid sample count");
    job.denoise_start = 0;
    return true;
  }
  require(command == "render", "unknown command");
  require(msg.at("cancel_previous") == true, "latest-only service requires cancel_previous");
  job.denoise_start = number(msg.at("denoise_start_sample"), ccl::Integrator::MAX_SAMPLES);
  const auto &samples = msg.at("progressive_samples");
  require(samples.is_array() && !samples.empty(), "bad milestones");
  job.milestones.clear();
  for (const auto &value : samples) {
    const int spp = number(value, ccl::Integrator::MAX_SAMPLES);
    require(spp > (job.milestones.empty() ? 0 : job.milestones.back()), "unordered milestones");
    job.milestones.push_back(spp);
  }
  return true;
}

void failure(const std::string &message)
{
  std::cout << Json{{"error", message}}.dump(-1, ' ', false, Json::error_handler_t::replace)
            << std::endl;
}

void notify(const Header &h, const std::filesystem::path &path, unsigned meshes, unsigned shaders,
            unsigned objects, unsigned camera)
{
  Json msg = {{"frame_seq", h.frame_seq},
              {"revision", h.revision},
              {"request_id", h.request_id},
              {"samples_done", h.samples_done},
              {"width", h.width},
              {"height", h.height},
              {"denoised", bool(h.denoised)},
              {"elapsed_ms", h.elapsed_ms},
              {"shm_path", path.string()},
              {"meshes", meshes},
              {"shaders", shaders},
              {"objects", objects},
              {"camera", camera},
              {"vertex_bytes", vertex_bytes.load()},
              {"blas_builds", blas_builds.load()},
              {"tlas_builds", tlas_builds.load()},
              {"tlas_refits", tlas_refits.load()}};
  std::cout << msg.dump() << std::endl;
  require(bool(std::cout), "frame notification failed");
}

void Slot::close()
{
  if (data_) {
#ifdef _WIN32
    UnmapViewOfFile(data_);
#else
    munmap(data_, size_);
#endif
    data_ = nullptr;
  }
  if (!path_.empty()) {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
    path_.clear();
  }
}

Header *Slot::prepare(size_t pixels)
{
  require(pixels <= (SIZE_MAX - sizeof(Header)) / 20, "frame size overflow");
  const size_t bytes = sizeof(Header) + pixels * 20;
  if (size_ != bytes) {
    // Replace the file instead of truncating it under a mapped reader.
    close();
#ifdef _WIN32
    wchar_t file[MAX_PATH];
    require(GetTempFileNameW(std::filesystem::temp_directory_path().c_str(), L"baf", 0, file),
            "frame file creation failed");
    path_ = file;
    auto fd = CreateFileW(file, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE,
                          nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_TEMPORARY, nullptr);
    require(fd != INVALID_HANDLE_VALUE, "opening frame file failed");
    auto map = CreateFileMappingW(fd, nullptr, PAGE_READWRITE, DWORD(uint64_t(bytes) >> 32), DWORD(bytes), nullptr);
    CloseHandle(fd);
    require(map, "creating frame mapping failed");
    data_ = static_cast<Header *>(MapViewOfFile(map, FILE_MAP_WRITE, 0, 0, bytes));
    CloseHandle(map);
    require(data_, "mapping frame failed");
#else
#ifdef __linux__
    // A farm parent owns the private temp directory and can reap abandoned
    // slots even after SIGKILL. Interactive viewers keep the shared-memory path.
    const auto *private_slots = std::getenv("BA_CYCLES_PRIVATE_SLOTS");
    const auto dir = private_slots && std::string_view(private_slots) == "1" ?
                         std::filesystem::temp_directory_path() :
                         std::filesystem::path("/dev/shm");
    std::string name = (dir / "ba-frame-XXXXXX").string();
#else
    std::string name = (std::filesystem::temp_directory_path() / "ba-frame-XXXXXX").string();
#endif
    int fd = mkstemp(name.data());
    require(fd >= 0, "frame file creation failed");
    struct Close {
      int fd;
      ~Close() { ::close(fd); }
    } guard{fd};
    path_ = name;
    require(!fchmod(fd, 0400) && !ftruncate(fd, bytes), "sizing frame failed");
#ifdef __linux__
    require(!posix_fallocate(fd, 0, bytes), "insufficient shared memory");
#endif
    auto *map = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    require(map != MAP_FAILED, "mapping frame failed");
    data_ = static_cast<Header *>(map);
#endif
    size_ = bytes;
    std::construct_at(data_);
  }
  // Readers copy only when both acquire loads equal the announced sequence.
  static_assert(std::atomic_ref<uint64_t>::is_always_lock_free);
  std::atomic_ref(data_->frame_seq).exchange(0, std::memory_order_acq_rel);
  return data_;
}

void Slot::commit(uint64_t seq)
{
  std::atomic_ref(data_->frame_seq).store(seq, std::memory_order_release);
}
} // namespace ba
