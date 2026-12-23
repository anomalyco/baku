#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ba
{
using Clock = std::chrono::steady_clock;

struct Request {
  Clock::time_point received;
  uint64_t revision;
  uint64_t request_id = 0;
  std::string scene, arena;
  int width, height, denoise_start;
  std::optional<bool> denoise;
  bool delta_arena = false;
  std::vector<int> milestones;
  std::string bake_object, bake_type, bake_pass_filter, exr, png;
  int margin = 0;
  std::string bake_margin_type = "EXTEND";
  std::vector<int> bake_material_slots;
  std::string bake_normal_space = "TANGENT";
  std::string bake_normal_r = "POS_X";
  std::string bake_normal_g = "POS_Y";
  std::string bake_normal_b = "POS_Z";
  std::vector<std::string> bake_sources;
  bool bake_use_cage = false;
  std::string bake_cage_object;
  float bake_cage_extrusion = 0.0f;
  float bake_max_ray_distance = 0.0f;
  std::string lease_object, lease;
};

bool receive(Request &request);
void failure(const std::string &message);

struct Header {
  uint64_t frame_seq, revision;
  uint32_t samples_done, width, height, denoised;
  double elapsed_ms;
  uint64_t request_id;
  uint8_t reserved[16];
};
static_assert(sizeof(Header) == 64);

void notify(const Header &header, const std::filesystem::path &path, unsigned meshes,
            unsigned shaders, unsigned objects, unsigned camera);

class Slot
{
  std::filesystem::path path_;
  Header *data_ = nullptr;
  size_t size_ = 0;
  void close();

public:
  Slot() = default;
  Slot(const Slot &) = delete;
  Slot &operator=(const Slot &) = delete;
  ~Slot() { close(); }
  const std::filesystem::path &path() const { return path_; }
  Header *prepare(size_t pixels);
  void commit(uint64_t seq);
};
} // namespace ba
