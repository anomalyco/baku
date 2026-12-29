#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ccl
{
class Scene;
class Shader;
class Mesh;
class Geometry;
class Object;
} // namespace ccl

namespace ba
{
using Bytes = std::span<const uint8_t>;
using Hash = std::array<uint8_t, 32>;
using Id = std::array<uint8_t, 16>;
using Matrix = std::array<float, 12>;

struct Shutter;

inline void require(bool ok, const char *why)
{
  if (!ok)
    throw std::runtime_error(why);
}

// Blender 5.3 RNA resolution_x/y have a maximum of 65536. Cycles
// computes both row strides and single-tile work sizes as signed ints.
inline void check_frame_shape(uint32_t width, uint32_t height)
{
  require(width && height && width <= 65536 && height <= 65536 &&
              uint64_t(width) * height <= INT32_MAX,
          "invalid Cycles frame dimensions");
}

std::string hex(Bytes bytes);
Hash digest(std::string_view data);

struct Reader {
  Bytes bytes;
  Bytes take(size_t n);
  uint8_t u8();
  uint16_t u16();
  uint32_t u32();
  uint64_t u64();
  float f32();
  Id id();
  Hash hash();
  std::string text();
  Matrix matrix();
  void end() const;
};

/// Read-only memory-mapped BSG1 arena file. Keeps multi-gigabyte `scene.bin`
/// payloads backed by clean file pages instead of anonymous heap RAM.
class MappedArena {
public:
  MappedArena() = default;
  ~MappedArena();
  MappedArena(const MappedArena &) = delete;
  MappedArena &operator=(const MappedArena &) = delete;
  MappedArena(MappedArena &&other) noexcept;
  MappedArena &operator=(MappedArena &&other) noexcept;

  static MappedArena open(const std::string &path);

  const uint8_t *data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  Bytes bytes() const noexcept { return size_ ? Bytes{data_, size_} : Bytes{}; }

  /// Advise the kernel that clean mapped pages are no longer needed in RSS
  /// after upload, while preserving the read-only mapping for future deltas.
  void release_pages() const noexcept;

private:
  MappedArena(const uint8_t *data, size_t size) noexcept : data_(data), size_(size) {}
  const uint8_t *data_ = nullptr;
  size_t size_ = 0;
};

struct Store {
  struct Entry {
    uint16_t kind, format;
    uint32_t stride;
    uint64_t count;
    Bytes payload;
    bool used = false;
  };
  std::map<Hash, Entry> entries;
  std::vector<Hash> visited;
  Hash root;
  struct ResidentSlab {
    uint16_t kind = 0, format = 0;
    uint32_t stride = 0;
    uint64_t count = 0;
    size_t offset = 0, size = 0;
    std::shared_ptr<const MappedArena> owner;
  };
  using ResidentCache = std::map<Hash, ResidentSlab>;

  uint64_t revision, required;
  Store(Bytes descriptor, Bytes arena);
  Store(Bytes descriptor, std::shared_ptr<const MappedArena> arena_owner,
        ResidentCache *resident, bool delta_arena);

  /// Repack surviving slabs out of stale `MappedArena` mappings (>50% obsolete,
  /// >=1 MiB dead in a single arena, or >=1 MiB dead accumulated across arenas)
  /// into a compact read-only mapped file inside `scratch_dir`, so dead
  /// previous-frame slabs are unmapped immediately across animated sequences.
  static void compact_resident(ResidentCache &resident, const std::string &scratch_dir);
  /// Release clean resident pages from every distinct arena in `resident`.
  static void release_resident_pages(const ResidentCache &resident) noexcept;

private:
  void init(Bytes descriptor, Bytes arena, std::shared_ptr<const MappedArena> arena_owner,
            ResidentCache *resident, bool delta_arena);
public:
  Reader get(const Hash &h, uint16_t kind, uint16_t format = 1, uint32_t stride = 1);
  Reader stream(const Hash &h, uint16_t format, size_t count);
  void finish() const;
  bool has_osl_asset() const
  {
    for (const auto &[_, e] : entries) {
      if (e.kind == 13 && e.payload.size() >= 8 &&
          std::equal(e.payload.begin(), e.payload.begin() + 8, "BAOSL001"))
        return true;
    }
    return false;
  }
};

struct MeshColor {
  bool corners = false;
  Bytes data{};
  Hash content_hash{};
};
struct MeshUpdateMask {
  bool in_place = false;
  bool normals_changed = false;
  std::vector<std::string> changed_colors;
};
struct Mesh {
  uint32_t vertices, triangles;
  bool corner_normals;
  Bytes p, i, n, uv, material, flags;
  std::map<std::string, MeshColor> colors;
  std::vector<ccl::Shader *> shaders;
  bool generated = false;
};
struct RaySettings {
  uint32_t flags = 0, pass = 0;
  float spread = 3.14159265f;
  uint8_t receiver = 0, blocker = 0;
  uint64_t lights = UINT64_MAX, shadows = UINT64_MAX;
  uint32_t light_flags = 0, max_bounces = 1024;
  bool operator==(const RaySettings &) const = default;
};
struct Instance {
  Matrix transform;
  uint32_t visibility;
  Hash motion{};
  std::string name;
  std::array<float, 4> color{1, 1, 1, 1};
  uint32_t random_id = 0;
  bool has_random_id = false;
  std::array<float, 3> dupli_generated{0, 0, 0};
  std::vector<std::pair<std::string, std::array<float, 4>>> object_attrs;
  RaySettings rays{};
  bool operator==(const Instance &) const = default;
};
struct NamedAttribute {
  std::string name;
  uint32_t components = 0;
  Bytes values;
};
struct InstanceCloudAsset {
  Id entity{}, geometry{};
  Hash hash{};
  uint32_t flags = 0, count = 0;
  Bytes transforms, random_ids, colors, velocities;
  std::vector<NamedAttribute> attributes;
};
struct InstanceCloudChanges {
  uint32_t added = 0, removed = 0, updated = 0;
  bool structural = false;
};
struct Camera {
  uint32_t projection, fit;
  float lens, sensor_x, sensor_y, shift_x, shift_y, ortho, near_clip, far_clip;
  float focus, fstop, aperture_ratio, blade_rotation;
  uint32_t blades;
};
struct Light {
  uint32_t kind, flags;
  std::array<float, 3> rgb;
  float energy, size_x, size_y, radius, spot_angle, blend, sun_angle;
};
ccl::Mesh *sync_mesh(ccl::Scene &scene, const Mesh &mesh, ccl::Mesh *existing,
                     const MeshUpdateMask &update);
ccl::Object *sync_instance(ccl::Scene &scene, ccl::Geometry *geometry, const Instance &i,
                           ccl::Object *existing);
void clear_shader(ccl::Scene &scene, ccl::Shader *shader);
void remove_object(ccl::Scene &scene, ccl::Object *object);
void remove_objects(ccl::Scene &scene, std::span<ccl::Object *const> objects);
void remove_geometry(ccl::Scene &scene, ccl::Geometry *geometry);
void sync_instance_cloud(ccl::Scene &scene, Store &store, const InstanceCloudAsset &asset,
                         ccl::Geometry *geometry, const Instance &parent,
                         const Instance &previous, const std::vector<float> *asset_times,
                         const std::vector<Matrix> *asset_transforms, const Shutter &shutter,
                         bool rebuild, bool motion_changed, std::vector<ccl::Object *> &objects,
                         InstanceCloudChanges &changes);
void remove_light(ccl::Scene &scene, ccl::Object *object);
void add_camera(ccl::Scene &scene, const Camera &camera, const Matrix &matrix, int width,
                int height, float pixel_aspect_x = 1.0f, float pixel_aspect_y = 1.0f,
                bool is_pano = false, uint8_t pano_type = 2, float fisheye_fov = 3.14159265f,
                float fisheye_lens = 10.5f);
ccl::Object *add_light(ccl::Scene &scene, const Light &light, const Instance &instance,
                       ccl::Shader *&emission);
ccl::Object *add_world(ccl::Scene &scene, ccl::Shader *shader, uint32_t visibility,
                      bool mis, int resolution, bool cast_shadow = true,
                      int max_bounces = 1024, bool use_caustics = false);
std::string registry_json();
Hash registry_hash();
struct Material {
  ccl::Shader *shader;
  bool generated, uv, has_assets;
  Hash volume_marker{};
  // Cycles moves the vertices of meshes with true displacement in place.
  bool displaced = false;
  std::vector<Hash> asset_hashes;
};
struct PixelTile {
  uint32_t number, width, height, component_bytes;
  std::shared_ptr<const std::vector<uint8_t>> data;
  bool operator==(const PixelTile &) const = default;
};
struct TextureAsset {
  std::vector<PixelTile> pixels;
  std::string path, ies;
  std::vector<int> tiles;
  std::vector<uint8_t> sky, closure, curve, osl;
  Hash volume_binding{};
  uint32_t alpha = 0;
  bool operator==(const TextureAsset &) const = default;
};
using Assets = std::map<Hash, TextureAsset>;
Material shader(ccl::Scene &scene, Store &store, Hash graph, const Assets &assets, bool world,
                ccl::Shader *existing);
} // namespace ba
