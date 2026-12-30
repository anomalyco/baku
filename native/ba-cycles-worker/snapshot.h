#pragma once

#include "bsg_reader.h"
#include "output.h"
#include "cycles_profile.h"
#include "light_settings.h"
#include "motion.h"
#include "motion_asset.h"
#include "curves.h"
#include "strand_keys.h"
#include "imported_bindings.h"
#include "volume.h"
#include "scene/mesh.h"
#include "scene/pointcloud.h"
#include "scene/integrator.h"
#include "util/hash.h"

#include <OpenImageIO/imageio.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

namespace ba
{
namespace fs = std::filesystem;

struct Settings {
  int width, height, samples, seed;
  bool denoise;
  Display display;
  CyclesProfile profile;
};

struct ParticleHairAsset {
  Id entity{}, material{};
  Hash hash{};
  uint8_t shape = 0, vis_override = 0;
  uint32_t curves = 0, keys = 0;
  Bytes body;
};
struct ParticlePointCloudAsset {
  Id entity{}, material{};
  Hash hash{};
  uint8_t vis_override = 0, flags = 0;
  uint32_t points = 0;
  Bytes body;
};
struct NativePointCloudAsset {
  Id entity{}, material{};
  Hash hash{};
  uint32_t flags = 0, points = 0;
  Bytes body;
};
using Directory = std::map<Id, Hash>;
static Directory directory(Store &store, Hash h, bool assets = false)
{
  Directory dir;
  if (h != Hash{}) {
    auto r = assets ? store.get(h, 11) : store.get(h, 2, 1, 48);
    Id previous{};
    while (!r.bytes.empty()) {
      auto id = r.id();
      require(id > previous, "noncanonical directory");
      auto target = r.hash();
      require(target != Hash{}, "null directory target");
      dir.emplace(id, target);
      previous = id;
    }
  }
  return dir;
}

static void absent(Reader &r, int count)
{
  while (count--)
    require(r.hash() == Hash{}, "unsupported BSG1 extension");
}

// Texture names are derived from verified content only. Validate image headers
// up front; Cycles' ImageManager decodes the pixels in parallel.
static void texture(Bytes bytes, const fs::path &path, bool hdr, bool jpeg, bool exr = false)
{
  constexpr uint8_t signature[]{137, 80, 78, 71, 13, 10, 26, 10};
  require(bytes.size() >= 33 &&
              (hdr || jpeg || exr || std::equal(std::begin(signature), std::end(signature), bytes.begin())),
          "expected PNG, JPEG, EXR or Radiance asset");
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  out.close();
  require(bool(out), "cannot stage image asset");
  auto image = OIIO::ImageInput::open(path.string());
  const char *format = exr ? "openexr" : hdr ? "hdr" : (jpeg ? "jpeg" : "png");
  require(image && std::string_view(image->format_name()) == format, "invalid image");
  const auto &s = image->spec();
  require(s.width > 0 && s.height > 0 && s.nchannels >= 1 &&
              s.depth == 1 && !s.deep &&
              (exr ? s.format == OIIO::TypeDesc::HALF || s.format == OIIO::TypeDesc::FLOAT :
               hdr ? s.format == OIIO::TypeDesc::FLOAT :
                     s.format == OIIO::TypeDesc::UINT8 || s.format == OIIO::TypeDesc::UINT16),
          "unsupported texture format");
  const size_t pixel_bytes = s.format.size() * size_t(s.nchannels);
  require(size_t(s.width) <= PTRDIFF_MAX / pixel_bytes / size_t(s.height),
          "texture size overflow");
}

// Only content hashes and numeric tile identifiers can become paths.
static std::string tile_path(const std::string &pattern, int tile)
{
  auto result = pattern;
  result.replace(result.find("<UDIM>"), 6, std::to_string(tile));
  return result;
}

static TextureAsset stage_texture(Bytes data, const fs::path &scratch, const Hash &hash)
{
  TextureAsset result;
  const auto starts = [](Bytes bytes, std::string_view magic) {
    return bytes.size() >= magic.size() && std::equal(magic.begin(), magic.end(), bytes.begin());
  };
  const auto stem = scratch / hex(hash);
  if (starts(data, "BACL0002")) {
    require(data.size() >= 56, "invalid bound volume closure");
    result.volume_binding = Reader{data.last(32)}.hash();
    require(result.volume_binding != Hash{}, "empty volume binding");
    result.closure.assign(data.begin(), data.end() - 32);
    return result;
  }
  if (starts(data, "BACL0001") || starts(data, "BACRV001")) {
    const bool curve = starts(data, "BACRV001");
    auto &payload = curve ? result.curve : result.closure;
    payload.assign(data.begin(), data.end());
    return result;
  }
  if (starts(data, "BAOSL001")) {
    result.osl.assign(data.begin(), data.end());
    return result;
  }
  if (starts(data, "BASKY001")) {
    require(data.size() == 68, "invalid sky asset");
    result.sky.assign(data.begin(), data.end());
    return result;
  }
  if (starts(data, "BAIES001")) {
    result.ies.assign(data.begin() + 8, data.end());
    return result;
  }
  if (starts(data, "BAALPH01")) {
    Reader r{data.subspan(8)};
    result.alpha = r.u32();
    require(result.alpha == 2 || result.alpha == 3, "invalid packed image alpha mode");
    data = r.bytes;
  }
  if (starts(data, "BARGBA01")) {
    Reader r{data.subspan(8)};
    const auto count = r.u32();
    require(count > 0, "empty pixel asset");
    result.path = "memory:" + hex(hash);
    for (uint32_t i = 0; i < count; ++i) {
      const auto tile = r.u32(), width = r.u32(), height = r.u32(), size = r.u32();
      require((!tile && count == 1) ||
                  (tile >= 1001 && tile <= INT32_MAX && (!i || tile > result.pixels.back().number)),
              "invalid raw tile number");
      require(width && height && (size == 1 || size == 4) &&
                  uint64_t(width) * height <= r.bytes.size() / (size * 4),
              "invalid raw image shape");
      const auto bytes = r.take(size_t(width) * height * 4 * size);
      // ImageManager can outlive the snapshot arena, including across live edits.
      result.pixels.push_back({tile, width, height, size,
          std::make_shared<const std::vector<uint8_t>>(bytes.begin(), bytes.end())});
    }
    r.end();
    return result;
  }
  if (starts(data, "BAUDIM01")) {
    Reader r{data.subspan(8)};
    const auto count = r.u32();
    require(count > 0, "invalid UDIM tile count");
    std::string extension;
    for (uint32_t i = 0; i < count; ++i) {
      const auto tile = r.u32();
      require(tile >= 1001 && tile <= INT32_MAX && (!i || tile > uint32_t(result.tiles.back())),
              "invalid UDIM tile number");
      const auto bytes = r.take(r.u32());
      constexpr uint8_t png[]{137, 80, 78, 71, 13, 10, 26, 10};
      const bool hdr = starts(bytes, "#?RADIANCE\n");
      const bool jpeg = bytes.size() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 &&
                        bytes[2] == 0xff;
      const bool exr = bytes.size() >= 4 && bytes[0] == 0x76 && bytes[1] == 0x2f &&
                       bytes[2] == 0x31 && bytes[3] == 0x01;
      const bool png_tile = bytes.size() >= 8 &&
                            std::equal(std::begin(png), std::end(png), bytes.begin());
      const std::string_view ext =
          exr ? ".exr" : hdr ? ".hdr" : jpeg ? ".jpg" : png_tile ? ".png" : "";
      require(!ext.empty(), "expected PNG, JPEG, EXR or Radiance UDIM tile");
      if (i == 0) {
        extension = std::string(ext);
        result.path = stem.string() + ".<UDIM>" + extension;
      } else {
        require(ext == std::string_view(extension), "mixed UDIM tile formats");
      }
      result.tiles.push_back(int(tile));
      texture(bytes, tile_path(result.path, tile), hdr, jpeg, exr);
    }
    r.end();
    return result;
  }
  const bool hdr = starts(data, "#?RADIANCE\n");
  const bool jpeg = data.size() >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff;
  const bool exr = data.size() >= 4 && data[0] == 0x76 && data[1] == 0x2f &&
                   data[2] == 0x31 && data[3] == 0x01;
  result.path = stem.string() + (exr ? ".exr" : hdr ? ".hdr" : jpeg ? ".jpg" : ".png");
  texture(data, result.path, hdr, jpeg, exr);
  return result;
}

// The renderer projection can drop helper objects and unused meshes.
// Match imported attributes to both an owner and the exact vertex/corner order.
struct ExtraAttribute {
  Hash hash, positions, indices;
  std::string name;
  bool corners;
  Bytes values;
};
using ExtraAttributes = std::multimap<std::string, ExtraAttribute>;
using ExtraAttributesById = std::multimap<Id, ExtraAttribute>;

static void read_attribute(ExtraAttributes &attributes, Hash hash, Reader r)
{
  const auto positions = r.hash(), indices = r.hash();
  auto owner = r.text(), name = r.text();
  const auto corners = r.u8();
  require(!owner.empty() && name.starts_with(".cycles.") &&
              corners <= 1 &&
              r.bytes.size() % 16 == 0, "invalid auxiliary attribute");
  attributes.emplace(owner, ExtraAttribute{hash, positions, indices, "ba:" + name,
                                            bool(corners), r.bytes});
}

static void read_attribute_v2(ExtraAttributesById &attributes, Hash hash, Reader r)
{
  const auto positions = r.hash(), indices = r.hash();
  const auto owner = r.id();
  auto name = r.text();
  const auto corners = r.u8();
  require(owner != Id{} && name.starts_with(".cycles.") &&
              corners <= 1 &&
              r.bytes.size() % 16 == 0, "invalid auxiliary attribute");
  attributes.emplace(owner, ExtraAttribute{hash, positions, indices, "ba:" + name,
                                           bool(corners), r.bytes});
}

static uint64_t checked_mul(uint64_t a, uint64_t b, const char *why)
{
  require(a == 0 || b <= UINT64_MAX / a, why);
  return a * b;
}

static Bytes take_floats(Reader &r, uint64_t floats, const char *why)
{
  const uint64_t bytes = checked_mul(floats, 4, why);
  require(bytes <= r.bytes.size(), why);
  return r.take(size_t(bytes));
}

static NamedAttribute read_named_attribute(Reader &r, uint32_t count, const char *why)
{
  const auto name = r.text();
  require(!name.empty(), why);
  const auto components = r.u32();
  require(components == 1 || components == 3 || components == 4, why);
  return NamedAttribute{name, components,
                        take_floats(r, checked_mul(count, components, why), why)};
}

static NativePointCloudAsset parse_native_pointcloud(Hash hash, Bytes data)
{
  Reader r{data.subspan(8)};
  NativePointCloudAsset asset;
  asset.hash = hash;
  asset.entity = r.id();
  asset.material = r.id();
  asset.flags = r.u32();
  asset.points = r.u32();
  require(!(asset.flags & ~7u), "unsupported native pointcloud flags");
  require(asset.points && asset.points <= INT32_MAX, "invalid native pointcloud count");
  asset.body = r.bytes;
  Reader scan{r.bytes};
  const uint64_t count = asset.points;
  take_floats(scan, checked_mul(count, 4, "native pointcloud size overflow"),
              "truncated native pointcloud points");
  if (asset.flags & 2)
    take_floats(scan, count, "truncated native pointcloud random");
  if (asset.flags & 4)
    take_floats(scan, checked_mul(count, 3, "native pointcloud size overflow"),
                "truncated native pointcloud velocity");
  const auto attributes = scan.u32();
  for (uint32_t i = 0; i < attributes; ++i)
    read_named_attribute(scan, uint32_t(count), "invalid native pointcloud attribute");
  scan.end();
  return asset;
}

static InstanceCloudAsset parse_instance_cloud(Hash hash, Bytes data)
{
  Reader r{data.subspan(8)};
  InstanceCloudAsset asset;
  asset.hash = hash;
  asset.entity = r.id();
  asset.geometry = r.id();
  asset.flags = r.u32();
  asset.count = r.u32();
  require(!(asset.flags & ~0xFu), "unsupported instance cloud flags");
  require(asset.count && asset.count <= INT32_MAX, "invalid instance cloud count");
  const uint64_t count = asset.count;
  asset.transforms = take_floats(r, checked_mul(count, 12, "instance cloud size overflow"),
                                 "truncated instance transforms");
  if (asset.flags & 1) {
    const uint64_t bytes = checked_mul(count, 4, "instance cloud size overflow");
    require(bytes <= r.bytes.size(), "truncated instance random ids");
    asset.random_ids = r.take(size_t(bytes));
  }
  if (asset.flags & 2)
    asset.colors = take_floats(r, checked_mul(count, 4, "instance cloud size overflow"),
                               "truncated instance colors");
  if (asset.flags & 4)
    asset.velocities = take_floats(r, checked_mul(count, 3, "instance cloud size overflow"),
                                   "truncated instance velocities");
  if (asset.flags & 8) {
    const auto attributes = r.u32();
    for (uint32_t i = 0; i < attributes; ++i)
      asset.attributes.push_back(
          read_named_attribute(r, uint32_t(count), "invalid instance cloud attribute"));
  }
  r.end();
  return asset;
}

struct Entities {
  std::map<Id, Instance> standalone;
  std::map<Id, std::map<Id, Instance>> meshes;
};

static Entities entities(Store &store, Hash h)
{
  Entities result;
  auto pages = store.get(h, 17);
  for (int page = 0; page < 256; ++page) {
    auto hash = pages.hash();
    if (hash == Hash{})
      continue;
    auto entries = directory(store, hash);
    require(!entries.empty(), "empty entity page");
    for (const auto &[id, record] : entries) {
      auto r = store.get(record, 3);
      require(r.id() == id && id.front() == page, "invalid entity page");
      require(r.id() == Id{}, "parenting unsupported");
      const auto geometry = r.id();
      absent(r, 1);
      const auto visibility = r.u32();
      // Bit 0 preserves authored render-hidden objects for scene export.
      // Cycles continues to use the ray visibility mask exclusively.
      require(visibility < 64 && r.u32() <= 1, "unsupported entity flags");
      Instance instance{r.matrix(), visibility, r.hash()};
      if (auto attrs = r.hash(); attrs != Hash{}) {
        auto records = store.get(attrs, 5, 1, 80);
        while (!records.bytes.empty()) {
          auto label = store.get(records.hash(), 14);
          require(label.u32() == 1, "invalid instance attribute name");
          const auto name = label.text();
          label.end();
          const auto domain = records.u16(), format = records.u16();
          const auto semantic = records.u16(), flags = records.u16();
          const auto count = records.u64();
          const auto data = records.hash();
          require(domain == 9 && format == 8 && !semantic && !flags && count == 1,
                  "unsupported instance attribute layout");
          auto stream = store.stream(data, 8, 1);
          if (name == "color") {
            for (auto &channel : instance.color)
              channel = stream.f32();
          }
          else if (name == "dupli") {
            const auto low = stream.f32(), high = stream.f32();
            require(low >= 0 && low <= 65535 && high >= 0 && high <= 65535,
                    "invalid instance dupli id");
            instance.random_id = uint32_t(low) | (uint32_t(high) << 16);
            instance.has_random_id = true;
            instance.dupli_generated = {-0.5f, -0.5f, -0.5f};
            stream.f32();
            stream.f32();
          }
          else if (name.starts_with(".cycles.obj.") || name.starts_with(".cycles.inst.")) {
            std::array<float, 4> rgba{};
            for (auto &channel : rgba)
              channel = stream.f32();
            instance.object_attrs.emplace_back("ba:" + name, rgba);
          }
          else {
            require(false, "unsupported instance attribute");
          }
          stream.end();
        }
        records.end();
      }
      if (auto name = r.hash(); name != Hash{}) {
        auto table = store.get(name, 14);
        require(table.u32() == 1, "invalid entity name");
        instance.name = table.text();
        table.end();
      }
      r.end();
      if (geometry == Id{})
        result.standalone.emplace(id, instance);
      else
        result.meshes[geometry].emplace(id, instance);
    }
  }
  pages.end();
  return result;
}

// Only own values and scene-owned node handles here. Snapshot bytes are
// released as soon as sync finishes. No cache hit bypasses BSG1 verification.
struct Sync {
  struct Graph {
    Hash hash{};
    Material material{};
    std::vector<Hash> dependencies;
    std::vector<Hash> asset_hashes;
  };
  struct Shape {
    Hash hash{}, layout{};
    ccl::Geometry *node = nullptr;
    uint32_t vertices = 0, triangles = 0;
    bool generated = false, corner_normals = false, displaced = false;
    uint32_t subtype = 1;
    ccl::Shader *volume_shader = nullptr;
    std::vector<Hash> attributes;
    std::vector<Id> bindings;
    bool use_face_normals = false;
    bool normals_empty = false;
    Hash imported_motion{};
    Id motion_owner{};
    Hash indices_hash{}, normals_hash{}, uv_hash{}, material_hash{}, flags_hash{}, slots_hash{};
    std::map<std::string, std::pair<bool, Hash>> color_hashes;
  };
  struct Actor {
    Instance pose{};
    ccl::Object *node = nullptr;
    Id mesh{};
    Hash light{};
  };
  std::map<Id, Graph> graphs;
  std::map<Id, Shape> shapes;
  std::map<Id, Actor> objects, lights;
  std::map<Id, Graph> light_graphs;
  struct ParticleHair {
    Hash hash{};
    Id entity{}, material{};
    uint8_t shape = 0;
    ccl::Hair *node = nullptr;
    ccl::Object *object = nullptr;
    Instance pose{};
    bool has_object = false, active = false;
  };
  std::map<Id, ParticleHair> particle_hair;
  struct ParticlePointCloud {
    Hash hash{};
    Id entity{}, material{};
    ccl::PointCloud *node = nullptr;
    ccl::Object *object = nullptr;
    Instance pose{};
    bool has_object = false, active = false;
  };
  std::map<Id, ParticlePointCloud> particle_pointclouds;
  struct NativePointCloud {
    Hash hash{};
    Id entity{}, material{};
    ccl::PointCloud *node = nullptr;
    ccl::Object *object = nullptr;
    Instance pose{};
    Shutter shutter{};
    bool has_object = false, has_shutter = false, active = false;
  };
  std::map<Id, NativePointCloud> native_pointclouds;
  struct InstanceCloud {
    Hash hash{};
    Id geometry{};
    ccl::Geometry *geom_node = nullptr;
    Instance parent_pose{};
    Hash motion_asset{};
    Shutter shutter{};
    bool has_pose = false, active = false;
    std::vector<ccl::Object *> objects;
  };
  std::map<Id, InstanceCloud> instance_clouds;
  // Cycles doesn't support shader deletion. Reuse vacated slots.
  std::vector<ccl::Shader *> spare;
  Assets images;
  VolumeState volumes;
  Graph world;
  CyclesProfile profile;
  ccl::Object *background = nullptr;
  ccl::Shader *emission = nullptr;
  uint32_t visibility = 63;
  Actor &target(const std::string &entity)
  {
    for (auto &[id, actor] : objects) {
      if (hex(id) == entity) {
        require(shapes.at(actor.mesh).subtype == 1, "expected triangle mesh target");
        return actor;
      }
    }
    throw std::runtime_error("unknown mesh entity id");
  }
  Shutter shutter{};
  Hash camera{};
  Matrix matrix{};
  int width = 0, height = 0;
  struct Changes {
    unsigned meshes = 0, shaders = 0, objects = 0, camera = 0;
    bool structural = false;
  } changes;

  Material graph(ccl::Scene &scene, Store &store, Hash hash, Graph &slot, const Assets &assets,
                 bool is_world, bool same_assets)
  {
    (void)same_assets;
    bool reusable = slot.material.shader && slot.hash == hash;
    if (reusable) {
      for (const Hash &h : slot.asset_hashes) {
        const auto old_it = images.find(h);
        const auto new_it = assets.find(h);
        if (old_it == images.end() || new_it == assets.end() ||
            old_it->second != new_it->second) {
          reusable = false;
          break;
        }
      }
    }
    if (reusable) {
      // Each dependency was type checked on first use. A slab's digest
      // includes its kind, stride, count, format, schema and payload.
      for (auto &dep : slot.dependencies)
        store.entries.at(dep).used = true;
    } else {
      auto *node = slot.material.shader;
      if (!node && !spare.empty()) {
        node = spare.back();
        spare.pop_back();
      }
      const auto begin = store.visited.size();
      slot.material = shader(scene, store, hash, assets, is_world, node);
      slot.dependencies.assign(store.visited.begin() + begin, store.visited.end());
      slot.asset_hashes = slot.material.asset_hashes;
      slot.hash = hash;
      ++changes.shaders;
    }
    return slot.material;
  }
};

static void validate_floats_parallel(Bytes bytes, bool parallel)
{
  require(bytes.size() % 4 == 0, "truncated float stream");
  const size_t count = bytes.size() / 4;
  if (!count)
    return;
  auto check_range = [&](size_t begin, size_t end) {
    bool bad = false;
    const uint8_t *ptr = bytes.data() + begin * 4;
    for (size_t i = begin; i < end; ++i, ptr += 4) {
      uint32_t bits = 0;
      std::memcpy(&bits, ptr, 4);
      float f = 0.0f;
      std::memcpy(&f, &bits, 4);
      bad |= !std::isfinite(f) || (bits == 0x80000000u);
    }
    return !bad;
  };
  if (parallel && bytes.size() >= (1u << 20)) {
    std::atomic<bool> ok{true};
    constexpr size_t kChunk = 1u << 16;
    const size_t chunks = (count + kChunk - 1) / kChunk;
    tbb::parallel_for(size_t(0), chunks, [&](size_t c) {
      if (!ok.load(std::memory_order_relaxed))
        return;
      const size_t begin = c * kChunk;
      const size_t end = std::min(begin + kChunk, count);
      if (!check_range(begin, end))
        ok.store(false, std::memory_order_relaxed);
    });
    require(ok.load(std::memory_order_relaxed), "noncanonical float");
  } else {
    require(check_range(0, count), "noncanonical float");
  }
}

static void geometry(ccl::Scene &scene, Store &store, Hash hash, Reader r, Shutter shutter,
                     const std::map<Id, Material> &materials, Sync::Shape &slot,
                     Sync::Changes &changes, const ExtraAttributes &attributes,
                     const ExtraAttributesById &attributes_by_id,
                     const std::map<Id, Instance> &instances, const StrandKeys *keys,
                     const StrandAttributes *strand_attributes, bool retime,
                     const MotionAssetRecord *sample, Hash motion_hash,
                     const ImportedBindings &imported, const Directory &graphs)
{
  const bool parallel = !std::getenv("BA_CYCLES_SERIAL");
  const auto flags = r.u32(), v = r.u32(), t = r.u32();
  require(flags <= 1 && v && t && v <= INT32_MAX && t <= INT32_MAX / 3, "unsupported mesh size or flags");
  Mesh m{};
  m.vertices = v;
  m.triangles = t;
  m.corner_normals = flags;
  auto optional_with_hash = [&](uint16_t format, size_t n, Hash &out_hash) {
    out_hash = r.hash();
    return out_hash == Hash{} ? Bytes{} : store.stream(out_hash, format, n).bytes;
  };
  const auto positions = r.hash(), indices_hash = r.hash();
  Hash normals_hash{}, uv_hash{}, material_hash{}, flags_hash{};
  m.p = store.stream(positions, 7, v).bytes;
  m.i = store.stream(indices_hash, 9, t).bytes;
  m.n = optional_with_hash(7, flags ? size_t(t) * 3 : v, normals_hash);
  m.uv = optional_with_hash(6, size_t(t) * 3, uv_hash);
  m.material = optional_with_hash(3, t, material_hash);
  m.flags = optional_with_hash(1, t, flags_hash);
  if (const auto attr_table_hash = r.hash(); attr_table_hash != Hash{}) {
    auto table = store.get(attr_table_hash, 5, 1, 80);
    Hash previous{};
    while (!table.bytes.empty()) {
      const auto name = table.hash();
      const auto domain = table.u16();
      const size_t count = domain == 4 ? 3 * size_t(t) : v;
      require(name > previous && (domain == 1 || domain == 4) && table.u16() == 8 &&
                  !table.u16() && !table.u16() && table.u64() == count,
              "invalid color attribute");
      previous = name;
      auto strings = store.get(name, 14);
      require(strings.u32() == 1, "invalid color name table");
      auto label = strings.text();
      strings.end();
      const auto color_data_hash = table.hash();
      auto colors = store.stream(color_data_hash, 8, count);
      const std::string full_name = "ba:" + label;
      const bool corners = (domain == 4);
      require(!label.empty() &&
                  m.colors.emplace(full_name, MeshColor{corners, colors.bytes, color_data_hash}).second,
              "invalid color name");
      const auto prev_c = slot.color_hashes.find(full_name);
      const bool color_trusted = prev_c != slot.color_hashes.end() &&
                                 prev_c->second.first == corners &&
                                 prev_c->second.second == color_data_hash;
      if (!color_trusted)
        validate_floats_parallel(colors.bytes, parallel);
    }
  }
  std::vector<Hash> attribute_hashes;
  std::vector<const ExtraAttribute *> matched_extra;
  if (!attributes.empty() || !attributes_by_id.empty()) {
    std::set<std::string> seen_names;
    for (const auto &[id, instance] : instances) {
      auto collect = [&](const ExtraAttribute &a) {
        if (a.positions != positions || a.indices != indices_hash || m.colors.contains(a.name) ||
            !seen_names.insert(a.name).second)
          return;
        const size_t n = a.corners ? 3 * size_t(t) : v;
        require(a.values.size() == n * 16, "invalid auxiliary attribute count");
        matched_extra.push_back(&a);
        attribute_hashes.push_back(a.hash);
      };
      const auto [begin_id, end_id] = attributes_by_id.equal_range(id);
      for (auto it = begin_id; it != end_id; ++it)
        collect(it->second);
      const auto [begin, end] = attributes.equal_range(instance.name);
      for (auto it = begin; it != end; ++it)
        collect(it->second);
    }
    // Hash & validate matched BAATTR02 value payloads in parallel (hashing ONLY a.values
    // so static point attributes on shape-key meshes match slot.color_hashes!).
    std::vector<Hash> extra_val_hashes(matched_extra.size());
    auto process_extra = [&](size_t idx) {
      const auto &a = *matched_extra[idx];
      const Hash vh = digest(
          {reinterpret_cast<const char *>(a.values.data()), a.values.size()});
      extra_val_hashes[idx] = vh;
      const auto prev_c = slot.color_hashes.find(a.name);
      const bool trusted = prev_c != slot.color_hashes.end() &&
                           prev_c->second.first == a.corners &&
                           prev_c->second.second == vh;
      if (!trusted)
        validate_floats_parallel(a.values, false);
    };
    if (parallel && matched_extra.size() > 1) {
      tbb::parallel_for(size_t(0), matched_extra.size(), process_extra);
    } else {
      for (size_t idx = 0; idx < matched_extra.size(); ++idx)
        process_extra(idx);
    }
    for (size_t idx = 0; idx < matched_extra.size(); ++idx) {
      const auto &a = *matched_extra[idx];
      m.colors.emplace(a.name, MeshColor{a.corners, a.values, extra_val_hashes[idx]});
    }
  }
  const auto slots_hash = r.hash();
  auto slots = store.get(slots_hash, 13);
  require(!slots.bytes.empty(), "invalid material slots");
  std::vector<Id> bindings;
  bool displaced = false;
  const auto owner = imported.slots.find(instances.begin()->second.name);
  const bool bound = owner != imported.slots.end() &&
      std::all_of(instances.begin(), instances.end(), [&](const auto &item) {
        const auto other = imported.slots.find(item.second.name);
        return other != imported.slots.end() && other->second == owner->second;
      });
  while (!slots.bytes.empty()) {
    bool linked = false;
    auto id = slots.id();
    if (bound && graphs.at(id) == imported.fallback) {
      const auto it = owner->second.find(m.shaders.size());
      if (it != owner->second.end() && materials.contains(it->second)) {
        id = it->second;
        linked = true;
      }
    }
    if (bound)
      bindings.push_back(id);
    auto mat = materials.at(id);
    m.shaders.push_back(mat.shader);
    m.generated |= mat.generated;
    displaced |= mat.displaced;
    if (linked && mat.uv && m.uv.empty()) {
      auto it = imported.uv.find(owner->first);
      if (it != imported.uv.end() && it->second.indices == indices_hash) {
        require(it->second.values.size() == size_t(t) * 24, "invalid linked UV size");
        m.uv = it->second.values;
        uv_hash = it->second.asset;
        attribute_hashes.push_back(it->second.asset);
      }
      // With no source layer Cycles supplies its zero UV default.
    }
    require(linked || !mat.uv || !m.uv.empty() ||
                (keys && strand_attributes && strand_attributes->has_active_uv),
            "texture requires UVs");
  }
  const bool use_face_normals = imported.blender && m.corner_normals &&
      std::none_of(instances.begin(), instances.end(), [&](const auto &user) {
        return imported.split_normals.contains(user.second.name);
      });
  const bool meta_changed =
      slot.bindings != bindings || slot.use_face_normals != use_face_normals;
  if (meta_changed || slot.attributes != attribute_hashes) {
    slot.hash = {};
    slot.layout = {};
  }
  absent(r, 1);
  const auto deform = r.hash();
  r.end();
  require(!flags || !m.n.empty(), "missing corner normals");
  require(!t || (!m.material.empty() && !m.flags.empty()), "missing triangle material or flags");
  if (deform != Hash{})
    sample = nullptr;
  // Rehydrate the original center and normals when a source sample
  // becomes stale, is removed, or is superseded by explicit BSG1 motion.
  const bool motion_reset = slot.imported_motion != Hash{} &&
      (!sample || slot.imported_motion != motion_hash ||
       slot.motion_owner != instances.begin()->first || slot.hash != hash);
  if (motion_reset) {
    slot.hash = {};
    slot.layout = {};
  }
  // Cycles displaces resident vertices and normals in place whenever the
  // mesh or its shader updates. Upload the authored mesh for every revision
  // so it never displaces, or keeps, an already displaced surface.
  if (displaced || slot.displaced) {
    slot.hash = {};
    slot.layout = {};
  }
  auto *existing = keys ? nullptr : static_cast<ccl::Mesh *>(slot.node);
  if (!keys && slot.hash == hash && slot.generated == m.generated) {
    if (slot.imported_motion == Hash{}) {
      sync_deform(scene, existing, store, deform, v, shutter, false);
      if (sample && MotionBinding::apply_deform(scene, existing, sample, shutter)) {
        slot.imported_motion = motion_hash;
        slot.motion_owner = instances.begin()->first;
        ++changes.meshes;
      }
    }
    return;
  }
  // Content-hash-gated topology trust check: skip re-validating unchanged UV / index /
  // material / flag buffers whose exact BLAKE3 digests were already verified on `slot`.
  const bool topo_trusted = existing != nullptr && slot.vertices == v && slot.triangles == t &&
                            slot.indices_hash == indices_hash &&
                            slot.material_hash == material_hash &&
                            slot.flags_hash == flags_hash && slot.slots_hash == slots_hash &&
                            !meta_changed && !motion_reset && !displaced && !slot.displaced;
  validate_floats_parallel(m.p, parallel);
  if (!(existing != nullptr && slot.uv_hash == uv_hash && !meta_changed))
    validate_floats_parallel(m.uv, parallel);
  if (!(existing != nullptr && slot.normals_hash == normals_hash &&
        slot.corner_normals == m.corner_normals && !meta_changed))
    validate_floats_parallel(m.n, parallel);
  if (!topo_trusted) {
    Reader indices{m.i}, materials_by_face{m.material};
    for (uint32_t j = 0; j < t; ++j) {
      const auto a = indices.u32(), b = indices.u32(), c = indices.u32();
      require(a < v && b < v && c < v && a != b && b != c && a != c, "invalid triangle");
      if (!m.material.empty())
        require(materials_by_face.u32() < m.shaders.size(), "invalid material index");
      if (!m.flags.empty())
        require(m.flags[j] < 16, "unsupported triangle flags");
    }
  }
  if (keys) {
    require(m.shaders.size() == 1, "unsupported strand proxy binding");
    const bool poly = imported.poly.contains(instances.begin()->second.name);
    const auto shape = poly ?
                           ccl::CURVE_THICK_LINEAR : ccl::CurveShapeType(imported.shape);
    const Hash table = strand_attributes ? strand_attributes->hash : Hash{};
    const Hash moving = sample ? motion_hash : Hash{};
    const bool same_layout = slot.node && !changes.shaders && slot.uv_hash == table &&
                             slot.slots_hash == slots_hash && slot.bindings == bindings;
    const bool changed = !same_layout || slot.hash != hash || slot.layout != keys->hash ||
                         slot.imported_motion != moving ||
                         static_cast<ccl::Hair *>(slot.node)->curve_shape != shape;
    slot.node = sync_strands(scene, {keys->keys}, slot.node, m.shaders[0], changed, shape, poly,
                             strand_attributes,
                             same_layout && moving == Hash{} && deform == Hash{} && !retime);
    if (changed) {
      if (deform != Hash{})
        sync_strand_deform(scene, static_cast<ccl::Hair *>(slot.node), store, deform, v, shutter);
      else if (sample)
        MotionBinding::apply_deform(scene, slot.node, sample, shutter);
    }
    slot.uv_hash = table;
    slot.slots_hash = slots_hash;
    slot.imported_motion = moving;
    scene.params.hair_shape = ccl::CurveShapeType(imported.shape);
    scene.params.hair_subdivisions = imported.subdivisions;
    slot.use_face_normals = use_face_normals;
    slot.bindings = std::move(bindings);
    slot.subtype = 4;
    slot.hash = hash;
    slot.layout = keys->hash;
    slot.displaced = false;
    changes.meshes += changed;
    return;
  }
  if (use_face_normals && geometric_faces(m)) {
    m.n = {};
    m.corner_normals = false;
  }
  // Exclude the position stream from the mesh's fixed slab references.
  const auto refs = store.entries.at(hash).payload.subspan(16 + 32);
  auto layout = digest({reinterpret_cast<const char *>(refs.data()), refs.size()});
  MeshUpdateMask update{};
  const bool can_in_place = topo_trusted && slot.uv_hash == uv_hash &&
                            slot.generated == m.generated &&
                            slot.corner_normals == m.corner_normals &&
                            deform == Hash{} && !sample && slot.imported_motion == Hash{} &&
                            m.colors.size() == slot.color_hashes.size();
  if (can_in_place) {
    bool schema_match = true;
    for (const auto &[cname, mc] : m.colors) {
      const auto it = slot.color_hashes.find(cname);
      if (it == slot.color_hashes.end() || it->second.first != mc.corners) {
        schema_match = false;
        break;
      }
      if (it->second.second != mc.content_hash)
        update.changed_colors.push_back(cname);
    }
    if (schema_match) {
      update.in_place = true;
      update.normals_changed =
          (slot.normals_hash != normals_hash) || (slot.normals_empty != m.n.empty());
    }
  }
  auto *mesh = sync_mesh(scene, m, existing, update);
  sync_deform(scene, mesh, store, deform, v, shutter, true);
  std::map<std::string, std::pair<bool, Hash>> next_colors;
  for (const auto &[cname, mc] : m.colors)
    next_colors.emplace(cname, std::pair{mc.corners, mc.content_hash});
  slot = {};
  slot.hash = hash;
  slot.layout = layout;
  slot.node = mesh;
  slot.vertices = v;
  slot.triangles = t;
  slot.generated = m.generated;
  slot.corner_normals = m.corner_normals;
  slot.displaced = displaced;
  slot.use_face_normals = use_face_normals;
  slot.normals_empty = m.n.empty();
  slot.attributes = std::move(attribute_hashes);
  slot.bindings = std::move(bindings);
  slot.indices_hash = indices_hash;
  slot.normals_hash = normals_hash;
  slot.uv_hash = uv_hash;
  slot.material_hash = material_hash;
  slot.flags_hash = flags_hash;
  slot.slots_hash = slots_hash;
  slot.color_hashes = std::move(next_colors);
  if (sample && MotionBinding::apply_deform(scene, mesh, sample, shutter)) {
    slot.imported_motion = motion_hash;
    slot.motion_owner = instances.begin()->first;
  }
  ++changes.meshes;
}

static Settings populate(ccl::Scene &scene, Store &store, const fs::path &scratch, Sync &sync,
                         int target_width = 0, int target_height = 0, bool allow_static = false)
{
  sync.changes = {};
  auto &changes = sync.changes;
  auto root = store.get(store.root, 1);
  require(root.id() != Id{} && root.id() != Id{}, "null document or scene");
  const auto frame = root.u32();
  const auto fraction = root.f32();
  const auto fps_num = root.u32(), fps_den = root.u32();
  require(fraction >= 0 && fraction < 1 && fps_num && fps_den && root.u64() == store.required,
          "invalid scene timing or features");
  auto objects = entities(store, root.hash());
  auto shapes = directory(store, root.hash());
  auto graphs = directory(store, root.hash());
  auto cameras = directory(store, root.hash());
  auto lights = directory(store, root.hash());
  auto world = store.get(root.hash(), 9);
  auto render = store.get(root.hash(), 10);
  auto color = store.get(root.hash(), 16);
  auto images = directory(store, root.hash(), true);
  auto provenance = store.get(root.hash(), 15);
  const auto source = provenance.text();
  auto profile = CyclesProfile::read(source);
  provenance.end();
  root.end();

  const auto width = render.u32(), height = render.u32();
  for (float expected : {1.f, 1.f, 0.f, 0.f, 1.f, 1.f})
    require(render.f32() == expected, "unsupported pixel aspect or crop");
  Shutter shutter{render.f32(), render.f32(), float(fps_den) / fps_num};
  const bool retime = sync.shutter != shutter;
  sync.shutter = shutter;
  sync_shutter(scene, shutter);
  const auto spp = render.u32(), seed = render.u32();
  auto camera_id = render.id();
  require(camera_id == Id{} || cameras.contains(camera_id), "missing active camera");
  absent(render, 1);
  check_frame_shape(width, height);
  require(spp && spp <= ccl::Integrator::MAX_SAMPLES && seed <= INT32_MAX,
          "unsupported render settings");
  render.end();
  Settings settings{int(width), int(height), int(spp), int(seed), false, {}, profile};
  settings.display.dither = profile.dither;
  auto name = [&](Hash h) {
    auto table = store.get(h, 14);
    require(table.u32() == 1, "expected one color name");
    auto result = table.text();
    table.end();
    return result;
  };
  absent(color, 1); // Pinned build configuration, no per-job overrides.
  require(name(color.hash()) == "scene_linear", "unsupported color management");
  settings.display.display = name(color.hash());
  settings.display.view = name(color.hash());
  require(!settings.display.display.empty() && !settings.display.view.empty(),
          "unsupported color management");
  if (auto look = color.hash(); look != Hash{})
    settings.display.look = name(look);
  settings.display.exposure = color.f32();
  settings.display.gamma = color.f32();
  color.end();
  require(std::abs(settings.display.exposure) <= 32 && settings.display.gamma > 0 &&
              settings.display.gamma <= 5,
          "unsupported display settings");

  if (target_width) {
    settings.width = target_width;
    settings.height = target_height;
  }
  Assets assets;
  struct PendingTexture {
    Hash hash;
    Bytes data;
    TextureAsset *target;
  };
  std::vector<PendingTexture> textures;
  MotionAsset motion_asset;
  Hash motion_hash{};
  std::map<std::string, RaySettings> rays;
  std::map<Id, RaySettings> rays_by_id;
  bool has_lighting = false;
  bool has_profile_v2 = false;
  ExtraAttributes attributes;
  ExtraAttributesById attributes_by_id;
  ImportedBindings imported;
  imported.blender = source.starts_with("ba-blend ");
  std::string camera_owner;
  Matrix authored{}, evaluated{};
  std::map<Hash, Bytes> grids;
  std::map<std::pair<Hash,Hash>,StrandKeys> strands;
  std::map<Id, StrandAttributes> strand_tables;
  std::map<Id, ParticleHairAsset> particle_hair_assets;
  std::map<Id, ParticlePointCloudAsset> particle_pointcloud_assets;
  std::map<Id, NativePointCloudAsset> native_pointcloud_assets;
  std::map<Id, InstanceCloudAsset> instance_cloud_assets;
  std::set<Id> instance_cloud_prototypes;
  std::map<Id, uint32_t> actor_order;
  for (auto &[id, h] : images) {
    auto data = store.get(h, 13).bytes;
    if (data.size() >= 12 && std::equal(data.begin(), data.begin() + 8, "BAORD001")) {
      Reader ord{data.subspan(8)};
      const auto cnt = ord.u32();
      require(ord.bytes.size() == uint64_t(cnt) * 16, "invalid object order table");
      for (uint32_t rank_i = 0; rank_i < cnt; ++rank_i) {
        actor_order.try_emplace(ord.id(), rank_i);
      }
      ord.end();
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAHAIR01")) {
      Reader keys{data.subspan(8)};
      const auto p = keys.hash(), t = keys.hash();
      require(strands.emplace(std::pair{p,t}, StrandKeys{h, keys.bytes}).second,
              "ambiguous curve proxy");
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAHAIR03")) {
      Reader table{data.subspan(8)};
      const auto owner = table.id();
      require(strand_tables.emplace(owner, read_strand_attributes(h, table)).second,
              "duplicate strand attributes");
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BALINK01")) {
      imported.read_links({data.subspan(8)});
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAHAIR02")) {
      imported.read_curves({data.subspan(8)});
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAPHAR01")) {
      Reader ph{data.subspan(8)};
      const auto entity = ph.id(), material = ph.id();
      const auto shape = ph.u8(), vis_override = ph.u8();
      ph.take(2);
      const auto curves = ph.u32(), keys = ph.u32();
      require(shape < ccl::CURVE_NUM_SHAPE_TYPES && curves && keys <= INT32_MAX &&
                  curves <= keys / 2 &&
                  ph.bytes.size() >=
                      uint64_t(keys) * 16 + (uint64_t(curves) + 1) * 4 + 4 + uint64_t(curves) * 12,
              "invalid particle hair asset");
      require(particle_hair_assets.emplace(
                  id, ParticleHairAsset{entity, material, h, shape, vis_override, curves, keys,
                                        ph.bytes}).second,
              "duplicate particle hair asset");
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAPCLD01")) {
      Reader pc{data.subspan(8)};
      const auto entity = pc.id(), material = pc.id();
      const auto vis_override = pc.u8(), flags = pc.u8();
      pc.take(2);
      const auto points = pc.u32();
      require(points && points <= INT32_MAX && pc.bytes.size() == uint64_t(points) * 16,
              "invalid particle pointcloud asset");
      require(particle_pointcloud_assets.emplace(
                  id, ParticlePointCloudAsset{entity, material, h, vis_override, flags, points,
                                              pc.bytes}).second,
              "duplicate particle pointcloud asset");
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAPCLD02")) {
      require(native_pointcloud_assets.emplace(id, parse_native_pointcloud(h, data)).second,
              "duplicate native pointcloud asset");
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAINST01")) {
      auto asset = parse_instance_cloud(h, data);
      instance_cloud_prototypes.insert(asset.geometry);
      require(instance_cloud_assets.emplace(id, std::move(asset)).second,
              "duplicate instance cloud asset");
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BACAM001")) {
      Reader camera_pose{data.subspan(8)};
      require(camera_owner.empty(), "duplicate tracked camera");
      camera_owner = camera_pose.text();
      require(!camera_owner.empty(), "invalid tracked camera");
      authored = camera_pose.matrix();
      evaluated = camera_pose.matrix();
      camera_pose.end();
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BACNR001")) {
      Reader owners{data.subspan(8)};
      require(imported.split_normals.empty(), "duplicate normal settings");
      while (!owners.bytes.empty()) {
        const auto name = owners.text();
        require(!name.empty(), "invalid split normal owner");
        imported.split_normals.insert(name);
      }
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BALUV001")) {
      Reader uv{data.subspan(8)};
      const auto indices = uv.hash();
      const auto name = uv.text();
      require(!name.empty() && uv.bytes.size() % 24 == 0 &&
                  imported.uv.emplace(name, ImportedBindings::UV{h, indices, uv.bytes}).second,
              "invalid linked UV binding");
      continue;
    }
    if (is_volume_asset(data)) {
      grids.emplace(h, data);
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAVIEW01")) {
      Reader curves{data.subspan(8)};
      const auto tone = curves.u32();
      require(tone <= 1 && settings.display.curves.empty(), "invalid display curve");
      settings.display.film_like = tone;
      settings.display.curves.resize(3);
      auto value = [&]() { return curves.f32(); };
      for (auto &c : settings.display.curves) {
        c.black = value();
        c.multiplier = value();
        c.low = value();
        c.high = value();
        c.left = value();
        c.right = value();
        require(c.high > c.low && c.multiplier > 0, "invalid display curve bounds");
        for (float &y : c.table)
          y = value();
      }
      curves.end();
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAATTR01")) {
      read_attribute(attributes, h, {data.subspan(8)});
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAATTR02")) {
      read_attribute_v2(attributes_by_id, h, {data.subspan(8)});
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BALIT001")) {
      require(!has_lighting, "duplicate light settings");
      has_lighting = true;
      read_light_settings({data.subspan(8)}, profile, rays);
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BALIT002")) {
      require(!has_lighting, "duplicate light settings");
      has_lighting = true;
      read_light_settings_v2({data.subspan(8)}, profile, rays_by_id);
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BACYC001")) {
      require(!has_profile_v2, "duplicate Cycles profile");
      has_profile_v2 = true;
      read_cycles_profile_v2({data.subspan(8)}, profile);
      continue;
    }
    if (data.size() >= 8 && std::equal(data.begin(), data.begin() + 8, "BAMOT001")) {
      read_motion_asset({data.subspan(8)}, shutter, motion_asset, frame, fraction);
      motion_hash = h;
      continue;
    }
    const bool procedural = data.size() >= 8 &&
        (std::equal(data.begin(), data.begin() + 8, "BACRV001") ||
         std::equal(data.begin(), data.begin() + 8, "BACL0001") ||
         std::equal(data.begin(), data.begin() + 8, "BACL0002") ||
         std::equal(data.begin(), data.begin() + 8, "BASKY001") ||
         std::equal(data.begin(), data.begin() + 8, "BAOSL001"));
    auto [slot, inserted] = assets.try_emplace(h);
    require(inserted, "duplicate asset");
    if (auto found = sync.images.find(h); found != sync.images.end())
      slot->second = found->second;
    else if (procedural)
      slot->second = stage_texture(data, scratch, h);
    else
      textures.push_back({h, data, &slot->second});
  }
  {
    std::set<Id> entities;
    for (const auto &[id, asset] : native_pointcloud_assets)
      require(entities.insert(asset.entity).second, "duplicate native pointcloud entity");
    entities.clear();
    for (const auto &[id, asset] : instance_cloud_assets)
      require(entities.insert(asset.entity).second, "duplicate instance cloud entity");
    for (const auto &[id, asset] : instance_cloud_assets)
      require(shapes.contains(asset.geometry), "missing instance prototype geometry");
  }
  // Paths and destinations are settled before dispatch. Each
  // decoder owns one hash-derived file set and one stable map value.
  auto stage = [&](size_t i) {
    const auto &job = textures[i];
    *job.target = stage_texture(job.data, scratch, job.hash);
  };
  if (textures.size() > 1 && !std::getenv("BA_CYCLES_SERIAL")) {
    tbb::parallel_for(size_t(0), textures.size(), stage);
  } else {
    for (size_t i = 0; i < textures.size(); ++i)
      stage(i);
  }
  // Compare once per revision, not once per textured material.
  const bool same_assets = sync.images == assets;
  MotionBinding motions(motion_asset, objects);
  settings.profile = profile;
  if (!profile.display_device.empty())
    settings.display.display = profile.display_device;
  settings.display.dither = profile.dither;
  if (profile.use_animated_seed) {
    uint32_t s = ccl::hash_uint2(frame, uint32_t(settings.seed));
    if (fraction != 0.0f)
      s += ccl::hash_uint2(uint32_t(int(fraction * float(INT_MAX))), uint32_t(settings.seed));
    settings.seed = int(s);
  }
  if (!rays.empty() || !rays_by_id.empty()) {
    auto resolve = [&](auto &actors) {
      for (auto &[id, actor] : actors) {
        if (auto by_id = rays_by_id.find(id); by_id != rays_by_id.end()) {
          actor.rays = by_id->second;
          actor.visibility &= ~(actor.rays.flags >> 4);
        } else if (auto it = rays.find(actor.name); it != rays.end()) {
          actor.rays = it->second;
          actor.visibility &= ~(actor.rays.flags >> 4);
        }
      }
    };
    resolve(objects.standalone);
    for (auto &[id, actors] : objects.meshes)
      resolve(actors);
  }
  std::erase_if(sync.graphs, [&](const auto &item) {
    if (graphs.contains(item.first))
      return false;
    if (auto *sh = item.second.material.shader) {
      clear_shader(scene, sh);
      sync.spare.push_back(sh);
    }
    changes.structural = true;
    return true;
  });
  std::map<Id, Material> materials;
  for (auto &[id, h] : graphs)
    materials.emplace(id, sync.graph(scene, store, h, sync.graphs[id], assets, false, same_assets));
  for (const auto &[id, h] : shapes)
    require(objects.meshes.contains(id) || instance_cloud_prototypes.contains(id),
            "unbound geometry");
  for (const auto &[id, actors] : objects.meshes)
    require(shapes.contains(id), "unbound geometry");
  if (imported.has_curves) {
    scene.params.hair_shape = ccl::CurveShapeType(imported.shape);
    scene.params.hair_subdivisions = imported.subdivisions;
  }
  // Blender background renders bake single-user meshes into world space.
  // Reproduce that rounding and emitter sampling for imported jobs. Native
  // live jobs and external leases keep local-space, refittable BLASes.
  if (target_width) {
    bool bake = allow_static && imported.blender &&
                source.find("\ncycles-v1 ") != std::string::npos;
    for (const auto &[id, h] : shapes)
      bake &= store.entries.at(h).payload.size() >= 4 && store.entries.at(h).payload[0] == 1;
    scene.params.bvh_type = bake ? ccl::BVH_TYPE_STATIC : ccl::BVH_TYPE_DYNAMIC;
  }
  if (!grids.empty() || !sync.volumes.entries.empty()) {
    // Several actors can share one verified grid slab.
    VolumePayloads actors;
    for (const auto &[id, h] : images)
      if (const auto payload = grids.find(h); payload != grids.end())
        actors.emplace(id, std::pair{h, payload->second});
    const auto delta = sync_volume_assets(scene, actors, materials, graphs, sync.volumes,
        (shutter.close - shutter.open) * shutter.seconds_per_frame);
    changes.meshes += delta.meshes;
    changes.objects += delta.objects;
    changes.structural |= delta.structural;
  }
  std::set<Id> active;
  std::vector<ccl::Geometry *> retired;
  uint32_t curve_shape = UINT32_MAX;
  for (auto &[id, h] : shapes) {
    auto &shape = sync.shapes[id];
    auto r = store.get(h, 4);
    const auto subtype = r.u32();
    require(subtype >= 1 && subtype <= 3, "unknown geometry subtype");
    auto *previous = shape.node;
    const auto mesh_users = objects.meshes.find(id);
    std::map<Id, Instance> prototype_users;
    const bool has_users = mesh_users != objects.meshes.end() && !mesh_users->second.empty();
    if (!has_users) {
      Instance user{};
      user.transform = Matrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
      user.visibility = 63;
      prototype_users.emplace(Id{}, user);
    }
    const auto &users = has_users ? mesh_users->second : prototype_users;
    const StrandKeys *keys = nullptr;
    const StrandAttributes *table = nullptr;
    if (subtype == 1 && !strands.empty()) {
      auto peek = r;
      peek.take(12);
      const auto p = peek.hash(), t = peek.hash();
      if (auto it = strands.find({p,t}); it != strands.end()) {
        peek.take(32 * 5);
        const auto slots = peek.hash();
        require(store.entries.at(slots).payload.size() == 16 && peek.hash() == Hash{},
                "unsupported strand proxy binding");
        keys = &it->second;
      }
    }
    if (auto it = strand_tables.find(id); it != strand_tables.end()) {
      require(keys != nullptr, "strand attributes missing matching curve keys");
      table = &it->second;
    }
    const auto resident_type = keys ? 4u : subtype;
    if (previous && resident_type != shape.subtype) {
      if (shape.volume_shader)
        sync.spare.push_back(shape.volume_shader);
      retired.push_back(previous);
      shape = {};
      changes.structural = true;
    }
    if (subtype == 1) {
      // After a static build the resident vertices and normals can be in
      // world space. Restore from verified slabs before a pose, membership,
      // shader, geometry or lease transition. Position-only updates cannot
      // overwrite baked normals. A camera-only edit keeps the resident BLAS.
      if (shape.node && shape.node->transform_applied) {
        bool restore = !has_users;
        if (!restore) {
          const auto previous_actor = sync.objects.find(users.begin()->first);
          restore = scene.params.bvh_type != ccl::BVH_TYPE_STATIC || users.size() != 1 ||
                    previous_actor == sync.objects.end() || previous_actor->second.mesh != id ||
                    previous_actor->second.pose != users.begin()->second || shape.hash != h ||
                    changes.shaders || motions.present() || retime;
        }
        if (restore) {
          shape.hash = {};
          shape.layout = {};
          changes.structural = true;
        }
      }
      if (retime) {
        shape.hash = {};
        shape.layout = {};
      }
      geometry(scene, store, h, r, shutter, materials, shape, changes, attributes,
               attributes_by_id, users, keys, table, retime, motions.deformation(users),
               motion_hash, imported, graphs);
    } else {
      const bool changed = shape.hash != h;
      if (subtype == 2) {
        auto peek = r;
        auto kind = peek.u32();
        require(curve_shape == UINT32_MAX || curve_shape == kind, "mixed curve shapes");
        curve_shape = kind;
        shape.node = sync_curves(scene, store, r, materials, shape.node, changed);
      } else {
        if (!shape.volume_shader && !sync.spare.empty()) {
          shape.volume_shader = sync.spare.back();
          sync.spare.pop_back();
        }
        const float seconds = (shutter.close - shutter.open) * shutter.seconds_per_frame;
        shape.node = sync_volume(scene, store, r, shape.node, changed, shape.volume_shader,
                                 seconds);
      }
      r.end();
      shape.subtype = subtype;
      shape.hash = h;
      changes.meshes += changed;
    }
    if (has_users) {
      for (const auto &[key, pose] : mesh_users->second) {
        active.insert(key);
        auto &obj = sync.objects[key];
        if (!obj.node || obj.mesh != id || obj.pose != pose || previous != shape.node) {
          changes.structural |= !obj.node || obj.mesh != id || obj.pose.visibility != pose.visibility;
          changes.structural |= obj.pose.rays != pose.rays;
          obj = {pose, sync_instance(scene, shape.node, pose, obj.node), id};
          apply_rays(scene, obj.node, pose.rays, false);
          ++changes.objects;
        }
        if (auto *sample = motions.match(pose); sample && sample->transform && pose.motion == Hash{})
          sync_asset_motion(scene, obj.node, sample->times, sample->transforms, shutter);
        else
          sync_motion(scene, obj.node, store, pose.motion, shutter);
      }
    }
  }
  std::set<Id> consumed_standalone;
  auto find_entity = [&](Id entity, Instance &pose) {
    if (auto it = objects.standalone.find(entity); it != objects.standalone.end()) {
      pose = it->second;
      consumed_standalone.insert(entity);
      return true;
    }
    for (const auto &[geometry_id, actors] : objects.meshes) {
      if (auto it = actors.find(entity); it != actors.end()) {
        pose = it->second;
        return true;
      }
    }
    return false;
  };
  for (auto &[entity_id, slot] : sync.instance_clouds)
    slot.active = false;
  for (const auto &[asset_id, asset] : instance_cloud_assets) {
    auto &slot = sync.instance_clouds[asset.entity];
    require(!slot.active, "duplicate instance cloud entity");
    slot.active = true;
    const auto shape = sync.shapes.find(asset.geometry);
    require(shape != sync.shapes.end() && shape->second.node != nullptr,
            "missing instance prototype geometry");
    auto *geometry = shape->second.node;
    Instance pose{};
    const bool found = find_entity(asset.entity, pose);
    if (!found || pose.visibility == 0) {
      if (!slot.objects.empty()) {
        remove_objects(scene,
                       std::span<ccl::Object *const>(slot.objects.data(), slot.objects.size()));
        changes.structural = true;
        changes.objects += uint32_t(slot.objects.size());
        slot.objects.clear();
      }
      slot.has_pose = false;
      continue;
    }
    const MotionAssetRecord *sample = motions.match(pose);
    const bool use_asset_motion = sample && sample->transform && pose.motion == Hash{};
    const Hash cloud_motion = use_asset_motion ? motion_hash : Hash{};
    const std::vector<float> *asset_times = use_asset_motion ? &sample->times : nullptr;
    const std::vector<Matrix> *asset_transforms =
        use_asset_motion ? &sample->transforms : nullptr;
    const bool geometry_changed =
        slot.geometry != asset.geometry || slot.geom_node != geometry;
    const bool rebuild = slot.objects.empty() || !slot.has_pose || slot.hash != asset.hash ||
                         geometry_changed;
    const bool pose_changed = !slot.has_pose || slot.parent_pose != pose;
    const bool motion_source_changed =
        slot.motion_asset != cloud_motion || !(slot.shutter == shutter);
    if (!rebuild && !pose_changed && !motion_source_changed)
      continue;
    const bool motion_changed =
        rebuild || motion_source_changed || slot.parent_pose.motion != pose.motion ||
        slot.parent_pose.transform != pose.transform;
    InstanceCloudChanges delta;
    sync_instance_cloud(scene, store, asset, geometry, pose, slot.parent_pose, asset_times,
                        asset_transforms, shutter, rebuild, motion_changed, slot.objects, delta);
    changes.structural |= delta.structural;
    changes.objects += delta.added + delta.removed + delta.updated;
    slot.hash = asset.hash;
    slot.geometry = asset.geometry;
    slot.geom_node = geometry;
    slot.parent_pose = pose;
    slot.motion_asset = cloud_motion;
    slot.shutter = shutter;
    slot.has_pose = true;
  }
  std::erase_if(sync.instance_clouds, [&](const auto &item) {
    if (item.second.active)
      return false;
    if (!item.second.objects.empty()) {
      remove_objects(scene, std::span<ccl::Object *const>(item.second.objects.data(),
                                                         item.second.objects.size()));
      changes.structural = true;
      changes.objects += uint32_t(item.second.objects.size());
    }
    return true;
  });
  // Unlink ordinary instances before freeing the geometry they reference.
  // The instance-cloud pass above only retires its own objects.
  std::erase_if(sync.objects, [&](const auto &item) {
    if (active.count(item.first))
      return false;
    remove_object(scene, item.second.node);
    changes.structural = true;
    ++changes.objects;
    return true;
  });
  for (auto *node : retired)
    remove_geometry(scene, node);
  std::erase_if(sync.shapes, [&](const auto &item) {
    if (shapes.contains(item.first))
      return false;
    if (item.second.volume_shader)
      sync.spare.push_back(item.second.volume_shader);
    remove_geometry(scene, item.second.node);
    changes.structural = true;
    return true;
  });

  for (auto &entry : sync.particle_hair)
    entry.second.active = false;
  for (auto &[asset_id, asset] : particle_hair_assets) {
    auto &slot = sync.particle_hair[asset_id];
    slot.active = true;
    const bool rebuild = !slot.node || slot.hash != asset.hash || slot.shape != asset.shape ||
                         slot.entity != asset.entity || slot.material != asset.material;
    const bool shader_changed = !slot.node || changes.shaders || slot.material != asset.material;
    if (rebuild || shader_changed) {
      auto mat = materials.find(asset.material);
      require(mat != materials.end(), "missing particle hair material");
      Reader r{asset.body};
      sync_particle_hair(scene, r, slot.node, mat->second.shader, rebuild, shader_changed,
                         asset.shape, asset.curves, asset.keys);
      slot.hash = asset.hash;
      slot.shape = asset.shape;
      slot.entity = asset.entity;
      slot.material = asset.material;
      ++changes.meshes;
    }
    bool found = false;
    for (auto &[geometry_id, actors] : objects.meshes) {
      auto it = actors.find(asset.entity);
      if (it == actors.end())
        continue;
      found = true;
      const Instance &pose = it->second;
      Instance hair_pose = pose;
      if (asset.vis_override & 0x80)
        hair_pose.visibility = uint32_t(asset.vis_override & 0x3f) & ~(pose.rays.flags >> 4);
      if (!slot.has_object || !slot.object || slot.pose != hair_pose) {
        changes.structural |= !slot.has_object || slot.pose.visibility != hair_pose.visibility ||
                              slot.pose.rays != hair_pose.rays;
        slot.object = sync_instance(scene, slot.node, hair_pose, slot.object);
        apply_rays(scene, slot.object, hair_pose.rays, false);
        slot.pose = hair_pose;
        slot.has_object = true;
        ++changes.objects;
      }
      if (auto *sample = motions.match(pose); sample && sample->transform && pose.motion == Hash{})
        sync_asset_motion(scene, slot.object, sample->times, sample->transforms, shutter);
      else
        sync_motion(scene, slot.object, store, pose.motion, shutter);
      break;
    }
    if (!found && slot.has_object) {
      remove_object(scene, slot.object);
      slot.object = nullptr;
      slot.has_object = false;
      changes.structural = true;
      ++changes.objects;
    }
  }
  std::erase_if(sync.particle_hair, [&](const auto &item) {
    if (item.second.active)
      return false;
    if (item.second.object)
      remove_object(scene, item.second.object);
    if (item.second.node)
      remove_geometry(scene, item.second.node);
    changes.structural = true;
    ++changes.objects;
    return true;
  });

  for (auto &entry : sync.particle_pointclouds)
    entry.second.active = false;
  for (auto &[asset_id, asset] : particle_pointcloud_assets) {
    auto &slot = sync.particle_pointclouds[asset_id];
    slot.active = true;
    const bool rebuild = !slot.node || slot.hash != asset.hash || slot.entity != asset.entity ||
                         slot.material != asset.material;
    const bool shader_changed = !slot.node || changes.shaders || slot.material != asset.material;
    if (rebuild || shader_changed) {
      auto mat = materials.find(asset.material);
      require(mat != materials.end(), "missing particle pointcloud material");
      Reader r{asset.body};
      sync_particle_pointcloud(scene, r, slot.node, mat->second.shader, rebuild, shader_changed,
                               asset.points);
      slot.hash = asset.hash;
      slot.entity = asset.entity;
      slot.material = asset.material;
      ++changes.meshes;
    }
    bool found = false;
    for (auto &[geometry_id, actors] : objects.meshes) {
      auto it = actors.find(asset.entity);
      if (it == actors.end())
        continue;
      found = true;
      Instance pc_pose = it->second;
      if (asset.flags & 1) {
        pc_pose.transform = Matrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        pc_pose.motion = Hash{};
      }
      if (asset.vis_override & 0x80)
        pc_pose.visibility = uint32_t(asset.vis_override & 0x3f) & ~(it->second.rays.flags >> 4);
      if (!slot.has_object || !slot.object || slot.pose != pc_pose) {
        changes.structural |= !slot.has_object || slot.pose.visibility != pc_pose.visibility ||
                              slot.pose.rays != pc_pose.rays;
        slot.object = sync_instance(scene, slot.node, pc_pose,
                                    slot.object);
        apply_rays(scene, slot.object, pc_pose.rays, false);
        slot.pose = pc_pose;
        slot.has_object = true;
        ++changes.objects;
      }
      break;
    }
    if (!found && slot.has_object) {
      remove_object(scene, slot.object);
      slot.object = nullptr;
      slot.has_object = false;
      changes.structural = true;
      ++changes.objects;
    }
  }
  std::erase_if(sync.particle_pointclouds, [&](const auto &item) {
    if (item.second.active)
      return false;
    if (item.second.object)
      remove_object(scene, item.second.object);
    if (item.second.node)
      remove_geometry(scene, item.second.node);
    changes.structural = true;
    ++changes.objects;
    return true;
  });

  for (auto &entry : sync.native_pointclouds)
    entry.second.active = false;
  for (const auto &[asset_id, asset] : native_pointcloud_assets) {
    auto &slot = sync.native_pointclouds[asset.entity];
    require(!slot.active, "duplicate native pointcloud entity");
    slot.active = true;
    const bool shutter_changed =
        (asset.flags & 4u) != 0 && (!slot.has_shutter || !(slot.shutter == shutter));
    const bool rebuild = !slot.node || slot.hash != asset.hash || slot.entity != asset.entity ||
                         slot.material != asset.material || shutter_changed;
    const bool shader_changed = !slot.node || changes.shaders || slot.material != asset.material;
    if (rebuild || shader_changed) {
      auto mat = materials.find(asset.material);
      require(mat != materials.end(), "missing native pointcloud material");
      Reader r{asset.body};
      sync_native_pointcloud(scene, r, slot.node, mat->second.shader, rebuild, shader_changed,
                             asset.flags, asset.points, shutter);
      slot.hash = asset.hash;
      slot.entity = asset.entity;
      slot.material = asset.material;
      if (rebuild) {
        slot.shutter = shutter;
        slot.has_shutter = true;
      }
      ++changes.meshes;
    }
    Instance pose{};
    if (find_entity(asset.entity, pose)) {
      Instance pc_pose = pose;
      if (asset.flags & 1) {
        pc_pose.transform = Matrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        pc_pose.motion = Hash{};
      }
      if (!slot.has_object || !slot.object || slot.pose != pc_pose) {
        changes.structural |= !slot.has_object || slot.pose.visibility != pc_pose.visibility ||
                              slot.pose.rays != pc_pose.rays;
        slot.object = sync_instance(scene, slot.node, pc_pose, slot.object);
        apply_rays(scene, slot.object, pc_pose.rays, false);
        slot.pose = pc_pose;
        slot.has_object = true;
        ++changes.objects;
      }
      if (auto *sample = motions.match(pose);
          sample && sample->transform && pose.motion == Hash{} && !(asset.flags & 1))
        sync_asset_motion(scene, slot.object, sample->times, sample->transforms, shutter);
      else
        sync_motion(scene, slot.object, store, pc_pose.motion, shutter);
    } else if (slot.has_object) {
      remove_object(scene, slot.object);
      slot.object = nullptr;
      slot.has_object = false;
      changes.structural = true;
      ++changes.objects;
    }
  }
  std::erase_if(sync.native_pointclouds, [&](const auto &item) {
    if (item.second.active)
      return false;
    if (item.second.object)
      remove_object(scene, item.second.object);
    if (item.second.node)
      remove_geometry(scene, item.second.node);
    changes.structural = true;
    ++changes.objects;
    return true;
  });
  for (const auto &id : consumed_standalone)
    objects.standalone.erase(id);

  auto actor = [&](Id id) {
    auto entry = objects.standalone.extract(id);
    require(!entry.empty(), "missing light or camera entity");
    return entry.mapped();
  };
  require(!cameras.empty(), "expected an active camera");
  const Id active_cam_id = camera_id != Id{} ? camera_id : cameras.begin()->first;
  auto camera = store.get(cameras.at(active_cam_id), 7);
  auto pose = actor(camera.id());
  for (const auto &[other_id, h] : cameras) {
    if (other_id == active_cam_id)
      continue;
    auto other = store.get(h, 7);
    require(!objects.standalone.extract(other.id()).empty(), "missing camera entity");
  }
  Camera c{camera.u32(), camera.u32(), camera.f32(), camera.f32(), camera.f32(),
           camera.f32(), camera.f32(), camera.f32(), camera.f32(), camera.f32(),
           camera.f32(), camera.f32(), camera.f32(), camera.f32(), camera.u32()};
  require((c.projection == 1 || c.projection == 2) && c.fit <= 2 && c.lens > 0 && c.sensor_x > 0 &&
              c.sensor_y > 0 && c.ortho > 0 && c.near_clip > 0 && c.far_clip > c.near_clip &&
              c.focus >= 0 && c.fstop >= 0 && c.aperture_ratio > 0 &&
              std::isfinite(1.0f / c.aperture_ratio) &&
              (c.fstop == 0 || c.blades == 0 || (c.blades >= 3 && c.blades <= 16)),
          "invalid camera");
  absent(camera, 1);
  camera.end();
  if (!camera_owner.empty() && camera_owner == pose.name && authored == pose.transform &&
      pose.motion == Hash{} && !motions.match(pose))
    pose.transform = evaluated;
  if (sync.camera != cameras.at(active_cam_id) || sync.matrix != pose.transform ||
      sync.width != settings.width || sync.height != settings.height ||
      sync.profile.pixel_aspect_x != profile.pixel_aspect_x ||
      sync.profile.pixel_aspect_y != profile.pixel_aspect_y ||
      sync.profile.cam_is_pano != profile.cam_is_pano ||
      sync.profile.pano_type != profile.pano_type ||
      sync.profile.fisheye_fov != profile.fisheye_fov ||
      sync.profile.fisheye_lens != profile.fisheye_lens) {
    sync.camera = cameras.at(active_cam_id);
    sync.matrix = pose.transform;
    sync.width = settings.width;
    sync.height = settings.height;
    Matrix camera_matrix = sync.matrix;
    if (imported.blender) {
      // BKE_camera_multiview_model_matrix normalizes each basis vector
      // before Cycles applies its own transform_clear_scale. These round
      // differently: BLI multiplies by the reciprocal of the length.
      for (size_t i = 0; i < 3; ++i) {
        const float x = camera_matrix[i], y = camera_matrix[i + 4], z = camera_matrix[i + 8];
        const float inv = 1.0f / std::sqrt(x * x + y * y + z * z);
        for (size_t j = i; j < 12; j += 4)
          camera_matrix[j] *= inv;
      }
    }
    add_camera(scene, c, camera_matrix, sync.width, sync.height, profile.pixel_aspect_x,
               profile.pixel_aspect_y, profile.cam_is_pano, profile.pano_type,
               profile.fisheye_fov, profile.fisheye_lens);
    ++changes.camera;
  }

  if (auto *sample = motions.match(pose); sample && sample->transform && pose.motion == Hash{})
    sync_asset_camera_motion(scene, sample->times, sample->transforms, shutter);
  else
    sync_camera_motion(scene, store, pose.motion, shutter);

  std::erase_if(sync.lights, [&](const auto &item) {
    if (lights.contains(item.first))
      return false;
    if (auto graph = sync.light_graphs.find(item.first); graph != sync.light_graphs.end()) {
      if (graph->second.material.shader) {
        clear_shader(scene, graph->second.material.shader);
        sync.spare.push_back(graph->second.material.shader);
      }
      sync.light_graphs.erase(graph);
    }
    remove_light(scene, item.second.node);
    changes.structural = true;
    return true;
  });
  for (auto &[id, h] : lights) {
    auto l = store.get(h, 8);
    auto instance = actor(l.id());
    require(instance.motion == Hash{}, "light motion unsupported");
    Light light{
        l.u32(), l.u32(), {l.f32(), l.f32(), l.f32()}, l.f32(), l.f32(), l.f32(), l.f32(), l.f32(),
        l.f32(), l.f32()};
    require(light.kind >= 1 && light.kind <= 4 && light.flags < 4 && light.radius >= 0 &&
                light.energy >= 0 && light.sun_angle >= 0 && light.sun_angle <= 3.141593f &&
                light.blend >= 0 && light.blend <= 1 &&
                (light.kind != 3 || (light.spot_angle > 0 && light.spot_angle <= 3.141593f)) &&
                (light.kind != 4 || (light.size_x > 0 && light.size_y > 0)),
            "invalid light");
    const auto shader_hash = l.hash();
    require(l.hash() == Hash{}, "unsupported light options");
    l.end();
    auto &shader_slot = sync.light_graphs[id];
    ccl::Shader *custom = nullptr;
    if (shader_hash != Hash{})
      custom = sync.graph(scene, store, shader_hash, shader_slot, assets, false, same_assets).shader;
    else if (shader_slot.material.shader) {
      clear_shader(scene, shader_slot.material.shader);
      sync.spare.push_back(shader_slot.material.shader);
      shader_slot = {};
      changes.structural = true;
    }
    auto &slot = sync.lights[id];
    if (slot.light != h || slot.pose != instance) {
      if (slot.node)
        remove_light(scene, slot.node);
      if (custom) {
        ccl::Shader *installed = custom;
        slot = {instance, add_light(scene, light, instance, installed), {}, h};
      } else {
        slot = {instance, add_light(scene, light, instance, sync.emission), {}, h};
      }
      apply_rays(scene, slot.node, instance.rays, true);
      changes.structural = true;
    }
  }
  require(objects.standalone.empty(), "unbound entity");
  auto world_graph = world.hash();

  absent(world, 1);
  world.matrix();
  require(world.f32() == 1, "world strength must be lowered into background shader");
  const auto visibility = world.u32();
  require(visibility < 64, "invalid world visibility");
  absent(world, 1);
  world.end();
  require(world_graph != Hash{} || visibility == 63, "unsupported visibility on empty world");
  bool replace = world_graph != sync.world.hash || visibility != sync.visibility ||
                 profile.world_mis != sync.profile.world_mis ||
                 profile.map_resolution != sync.profile.map_resolution ||
                 profile.world_use_shadows != sync.profile.world_use_shadows ||
                 profile.world_max_bounces != sync.profile.world_max_bounces ||
                 profile.world_use_caustics != sync.profile.world_use_caustics;
  if (sync.profile != profile) {
    changes.structural = true;
    sync.profile = profile;
  }
  auto *background = world_graph == Hash{}
                         ? nullptr
                         : sync.graph(scene, store, world_graph, sync.world, assets, true, same_assets).shader;
  if (replace) {
    if (sync.background)
      remove_light(scene, sync.background);
    sync.background = add_world(scene, background, visibility, profile.world_mis,
                                profile.map_resolution, profile.world_use_shadows,
                                profile.world_max_bounces, profile.world_use_caustics);
    sync.visibility = visibility;
    sync.world.hash = world_graph;
    changes.structural = true;
  }
  if (!actor_order.empty()) {
    std::map<ccl::Object *, std::pair<uint32_t, uint32_t>> rank;
    constexpr uint32_t kUnranked = 0x7ffffffeu;
    for (const auto &[id, actor] : sync.objects) {
      if (actor.node) {
        auto it = actor_order.find(id);
        rank.emplace(actor.node, std::pair{it != actor_order.end() ? it->second : kUnranked, 0u});
      }
    }
    uint32_t hair_sub = 1;
    for (const auto &[asset_id, slot] : sync.particle_hair) {
      if (slot.object) {
        auto it = actor_order.find(slot.entity);
        rank.emplace(slot.object,
                     std::pair{it != actor_order.end() ? it->second : kUnranked, hair_sub++});
      }
    }
    for (const auto &[asset_id, slot] : sync.particle_pointclouds) {
      if (slot.object) {
        auto it = actor_order.find(slot.entity);
        rank.emplace(slot.object,
                     std::pair{it != actor_order.end() ? it->second : kUnranked, hair_sub++});
      }
    }
    for (const auto &[entity_id, slot] : sync.instance_clouds) {
      auto it = actor_order.find(entity_id);
      const auto base = it != actor_order.end() ? it->second : kUnranked;
      for (ccl::Object *object : slot.objects)
        if (object)
          rank.emplace(object, std::pair{base, hair_sub++});
    }
    for (const auto &[id, slot] : sync.lights) {
      if (slot.node) {
        auto it = actor_order.find(id);
        rank.emplace(slot.node, std::pair{it != actor_order.end() ? it->second : kUnranked, 0u});
      }
    }
    if (sync.background) {
      rank.emplace(sync.background, std::pair{0xffffffffu, 0u});
    }
    auto key_of = [&](ccl::Object *obj) {
      auto it = rank.find(obj);
      return it != rank.end() ? it->second : std::pair{kUnranked, 0u};
    };
    const size_t n = scene.objects.size();
    std::vector<std::pair<uint32_t, uint32_t>> keys(n);
    for (size_t i = 0; i < n; ++i)
      keys[i] = key_of(scene.objects[i]);
    bool sorted = true;
    for (size_t i = 1; i < n; ++i) {
      if (keys[i] < keys[i - 1]) {
        sorted = false;
        break;
      }
    }
    if (!sorted) {
      std::vector<size_t> perm(n);
      for (size_t i = 0; i < n; ++i)
        perm[i] = i;
      std::stable_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
        return keys[a] < keys[b];
      });
      std::vector<ccl::unique_ptr<ccl::Object>> owned(n);
      for (size_t i = 0; i < n; ++i)
        owned[i] = scene.objects.steal(i);
      for (size_t i = 0; i < n; ++i)
        scene.objects.replace(i, std::move(owned[perm[i]]));
      changes.structural = true;
      ++changes.objects;
      scene.object_manager->tag_update(&scene, ccl::ObjectManager::UPDATE_ALL);
      scene.light_manager->tag_update(&scene, ccl::LightManager::UPDATE_ALL);
    }
  }
  store.finish();
  for (const auto &[hash, asset] : sync.images) {
    if (!assets.contains(hash) && !asset.path.empty() && asset.pixels.empty()) {
      if (asset.tiles.empty())
        fs::remove(asset.path);
      for (int tile : asset.tiles)
        fs::remove(tile_path(asset.path, tile));
    }
  }
  sync.images = std::move(assets);
  return settings;
}
} // namespace ba
