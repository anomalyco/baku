#pragma once

#include "bsg_reader.h"
#include "output.h"
#include "cycles_profile.h"
#include "motion.h"
#include "curves.h"
#include "volume.h"
#include "scene/mesh.h"

#include <OpenImageIO/imageio.h>

#include <algorithm>
#include <cmath>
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

using Directory = std::map<Id, Hash>;
static Directory directory(Store &store, Hash h, size_t limit, bool assets = false)
{
  Directory dir;
  if (h != Hash{}) {
    auto r = assets ? store.get(h, 11) : store.get(h, 2, 1, 48);
    require(r.bytes.size() <= limit * 48, "directory too large");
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

// Texture names are derived from verified content only. Fully decode up front:
// Cycles otherwise silently replaces an unreadable texture with magenta.
static uint64_t texture(Bytes bytes, const fs::path &path, bool hdr, bool jpeg, bool exr = false)
{
  constexpr uint8_t signature[]{137, 80, 78, 71, 13, 10, 26, 10};
  require(bytes.size() >= 33 && bytes.size() <= (64 << 20) &&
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
  require(s.width > 0 && s.height > 0 && s.width <= 8192 && s.height <= 8192 && s.nchannels >= 1 &&
              s.nchannels <= 4 && s.depth == 1 && !s.deep && s.image_bytes() <= (256 << 20) &&
              (exr ? s.format == OIIO::TypeDesc::HALF || s.format == OIIO::TypeDesc::FLOAT :
               hdr ? s.format == OIIO::TypeDesc::FLOAT :
                     s.format == OIIO::TypeDesc::UINT8 || s.format == OIIO::TypeDesc::UINT16),
          "unsupported texture format");
  std::vector<uint8_t> pixels(s.image_bytes());
  require(image->read_image(0, 0, 0, s.nchannels, s.format, pixels.data()),
          "invalid texture pixels");
  return s.image_bytes();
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
  if (starts(data, "BASKY001")) {
    require(data.size() == 68, "invalid sky asset");
    result.sky.assign(data.begin(), data.end());
    return result;
  }
  if (starts(data, "BAALPH01")) {
    Reader r{data.subspan(8)};
    result.alpha = r.u32();
    require(result.alpha == 2 || result.alpha == 3, "invalid packed image alpha mode");
    data = r.bytes;
  }
  if (starts(data, "BAUDIM01")) {
    Reader r{data.subspan(8)};
    const auto count = r.u32();
    require(count > 0 && count <= 128, "invalid UDIM tile count");
    result.path = stem.string() + ".<UDIM>.png";
    uint64_t decoded = 0;
    for (uint32_t i = 0; i < count; ++i) {
      const auto tile = r.u32();
      require(tile >= 1001 && tile <= 2000 && (!i || tile > uint32_t(result.tiles.back())),
              "invalid UDIM tile number");
      result.tiles.push_back(int(tile));
      decoded += texture(r.take(r.u32()), tile_path(result.path, tile), false, false);
      require(decoded <= (256ull << 20), "UDIM decoded size exceeded");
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

struct Entities {
  std::map<Id, Instance> standalone;
  std::map<Id, std::map<Id, Instance>> meshes;
};

static Entities entities(Store &store, Hash h)
{
  Entities result;
  auto pages = store.get(h, 17);
  size_t count = 0;
  for (int page = 0; page < 256; ++page) {
    auto hash = pages.hash();
    if (hash == Hash{})
      continue;
    auto entries = directory(store, hash, 65536 - count);
    require(!entries.empty(), "empty entity page");
    count += entries.size();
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
        auto attr = store.get(attrs, 5, 1, 80);
        auto label = store.get(attr.hash(), 14);
        require(store.extended_registry && label.u32() == 1 && label.text() == "color" &&
                    attr.u16() == 9 && attr.u16() == 8 && !attr.u16() && !attr.u16() &&
                    attr.u64() == 1, "unsupported instance attribute");
        label.end();
        auto color = store.stream(attr.hash(), 8, 1);
        for (auto &channel : instance.color)
          channel = color.f32();
        attr.end();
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
  };
  struct Shape {
    Hash hash{}, layout{};
    ccl::Geometry *node = nullptr;
    uint32_t vertices = 0;
    bool generated = false, corner_normals = false;
    uint32_t subtype = 1;
    uint64_t voxels = 0;
    ccl::Shader *volume_shader = nullptr;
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
  // Cycles doesn't support shader deletion. Reuse vacated slots.
  std::vector<ccl::Shader *> spare;
  Assets images;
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
                 bool is_world)
  {
    if (slot.material.shader && slot.hash == hash && (!slot.material.has_assets || images == assets)) {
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
      slot.hash = hash;
      ++changes.shaders;
    }
    return slot.material;
  }
};

static void geometry(ccl::Scene &scene, Store &store, Hash hash, Reader r, Shutter shutter,
                     const std::map<Id, Material> &materials, Sync::Shape &slot,
                     Sync::Changes &changes, uint64_t &budget)
{
  const auto flags = r.u32(), v = r.u32(), t = r.u32();
  require(flags <= 1 && v && t && uint64_t(v) + t <= budget, "unsupported mesh size or flags");
  budget -= uint64_t(v) + t;
  Mesh m{};
  m.vertices = v;
  m.triangles = t;
  m.corner_normals = flags;
  auto optional = [&](uint16_t format, size_t n) {
    auto h = r.hash();
    return h == Hash{} ? Bytes{} : store.stream(h, format, n).bytes;
  };
  m.p = store.stream(r.hash(), 7, v).bytes;
  m.i = store.stream(r.hash(), 9, t).bytes;
  m.n = optional(7, flags ? 3 * t : v);
  m.uv = optional(6, 3 * t);
  m.material = optional(3, t);
  m.flags = optional(1, t);
  if (const auto attributes = r.hash(); attributes != Hash{}) {
    auto table = store.get(attributes, 5, 1, 80);
    require(store.extended_registry && table.bytes.size() <= 16 * 80, "unsupported mesh attributes");
    Hash previous{};
    while (!table.bytes.empty()) {
      const auto name = table.hash();
      const auto domain = table.u16();
      const size_t count = domain == 4 ? 3 * size_t(t) : v;
      require(name > previous && (domain == 1 || domain == 4) && table.u16() == 8 &&
                  !table.u16() && !table.u16() && table.u64() == count && count <= budget,
              "invalid color attribute");
      previous = name;
      budget -= count;
      auto strings = store.get(name, 14);
      require(strings.u32() == 1, "invalid color name table");
      auto label = strings.text();
      strings.end();
      auto colors = store.stream(table.hash(), 8, count);
      require(!label.empty() && label.size() <= 255 &&
                  m.colors.emplace("ba:" + label, std::pair{domain == 4, colors.bytes}).second, "invalid color name");
      while (!colors.bytes.empty())
        colors.f32();
    }
  }
  auto slots = store.get(r.hash(), 13);
  require(!slots.bytes.empty() && slots.bytes.size() <= 4096 * 16, "invalid material slots");
  while (!slots.bytes.empty()) {
    auto mat = materials.at(slots.id());
    m.shaders.push_back(mat.shader);
    m.generated |= mat.generated;
    require(!mat.uv || !m.uv.empty(), "texture requires UVs");
  }
  absent(r, 1);
  const auto deform = r.hash();
  r.end();
  require(!flags || !m.n.empty(), "missing corner normals");
  require(!m.material.empty() && !m.flags.empty(), "missing triangle material or flags");
  auto *existing = static_cast<ccl::Mesh *>(slot.node);
  if (slot.hash == hash && slot.generated == m.generated) {
    sync_deform(scene, existing, store, deform, v, shutter, false, budget);
    return;
  }
  for (auto bytes : {m.p, m.uv, m.n}) {
    Reader values{bytes};
    while (!values.bytes.empty())
      require(std::abs(values.f32()) <= 1e10f, "mesh coordinate out of range");
  }
  Reader indices{m.i}, materials_by_face{m.material};
  for (uint32_t j = 0; j < t; ++j) {
    const auto a = indices.u32(), b = indices.u32(), c = indices.u32();
    require(a < v && b < v && c < v && a != b && b != c && a != c, "invalid triangle");
    if (!m.material.empty())
      require(materials_by_face.u32() < m.shaders.size(), "invalid material index");
    if (!m.flags.empty())
      require(m.flags[j] < 16, "unsupported triangle flags");
  }
  // Exclude the position stream from the mesh's fixed slab references.
  const auto refs = store.entries.at(hash).payload.subspan(16 + 32);
  auto layout = digest({reinterpret_cast<const char *>(refs.data()), refs.size()});
  const bool positions_only = slot.node && slot.vertices == v && slot.layout == layout &&
                              slot.generated == m.generated &&
                              slot.corner_normals == m.corner_normals;
  auto *mesh = sync_mesh(scene, m, existing, positions_only);
  sync_deform(scene, mesh, store, deform, v, shutter, true, budget);
  slot = {hash, layout, mesh, v, m.generated, m.corner_normals};
  ++changes.meshes;
}

static Settings populate(ccl::Scene &scene, Store &store, const fs::path &scratch, Sync &sync,
                         int target_width = 0, int target_height = 0)
{
  sync.changes = {};
  auto &changes = sync.changes;
  auto root = store.get(store.root, 1);
  require(root.id() != Id{} && root.id() != Id{}, "null document or scene");
  root.u32(); // Frame: the snapshot is already evaluated.
  const auto fraction = root.f32();
  const auto fps_num = root.u32(), fps_den = root.u32();
  require(fraction >= 0 && fraction < 1 && fps_num && fps_den && root.u64() == store.required,
          "invalid scene timing or features");
  auto objects = entities(store, root.hash());
  auto shapes = directory(store, root.hash(), 4096);
  auto graphs = directory(store, root.hash(), 1024);
  auto cameras = directory(store, root.hash(), 1);
  auto lights = directory(store, root.hash(), 4096);
  auto world = store.get(root.hash(), 9);
  auto render = store.get(root.hash(), 10);
  auto color = store.get(root.hash(), 16);
  auto images = directory(store, root.hash(), 256, true);
  auto provenance = store.get(root.hash(), 15);
  const auto profile = CyclesProfile::read(provenance.text());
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
  require(width && height && uint64_t(width) * height <= (16u << 20) && width <= 16384 &&
              height <= 16384 && spp && spp <= 65536 && seed <= INT32_MAX,
          "unsupported render settings");
  render.end();
  Settings settings{int(width), int(height), int(spp), int(seed), false, {}, profile};
  auto name = [&](Hash h) {
    auto table = store.get(h, 14);
    require(table.u32() == 1, "expected one color name");
    auto result = table.text();
    table.end();
    return result;
  };
  absent(color, 1); // Pinned build configuration, no per-job overrides.
  require(name(color.hash()) == "scene_linear" && name(color.hash()) == "sRGB",
          "unsupported color management");
  settings.display.view = name(color.hash());
  const auto &view = settings.display.view;
  require(view == "AgX" || view == "Standard" || view == "Filmic" || view == "Khronos PBR Neutral",
          "unsupported display view");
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
  // Permit larger sets of small images without increasing the old
  // aggregate byte budget (32 images of at most 64 MiB each).
  uint64_t texture_budget = 32ull * (64 << 20);
  for (auto &[id, h] : images) {
    auto data = store.get(h, 13).bytes;
    require(data.size() <= texture_budget, "texture byte budget exceeded");
    texture_budget -= data.size();
    auto found = sync.images.find(h);
    require(assets.emplace(h, found == sync.images.end() ? stage_texture(data, scratch, h) :
                                                         found->second).second,
            "duplicate asset");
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
    materials.emplace(id, sync.graph(scene, store, h, sync.graphs[id], assets, false));
  require(shapes.size() == objects.meshes.size(), "unbound geometry");
  uint64_t budget = 32000000;
  std::set<Id> active;
  std::vector<ccl::Geometry *> retired;
  uint32_t curve_shape = UINT32_MAX;
  for (auto &[id, h] : shapes) {
    auto &shape = sync.shapes[id];
    auto r = store.get(h, 4);
    const auto subtype = r.u32();
    require(subtype >= 1 && subtype <= 3, "unknown geometry subtype");
    auto *previous = shape.node;
    if (previous && subtype != shape.subtype) {
      if (shape.volume_shader)
        sync.spare.push_back(shape.volume_shader);
      retired.push_back(previous);
      shape = {};
      changes.structural = true;
    }
    if (subtype == 1) {
      if (retime) {
        shape.hash = {};
        shape.layout = {};
      }
      geometry(scene, store, h, r, shutter, materials, shape, changes, budget);
    } else {
      const bool changed = shape.hash != h;
      if (subtype == 2) {
        auto peek = r;
        auto kind = peek.u32();
        require(curve_shape == UINT32_MAX || curve_shape == kind, "mixed curve shapes");
        curve_shape = kind;
        shape.node = sync_curves(scene, store, r, materials, budget, shape.node, changed);
      } else {
        if (!shape.volume_shader && !sync.spare.empty()) {
          shape.volume_shader = sync.spare.back();
          sync.spare.pop_back();
        }
        const float seconds = (shutter.close - shutter.open) * shutter.seconds_per_frame;
        shape.node = sync_volume(scene, store, r, budget, shape.node, changed, shape.volume_shader,
                                 shape.voxels, seconds);
      }
      r.end();
      shape.subtype = subtype;
      shape.hash = h;
      changes.meshes += changed;
    }
    for (const auto &[key, pose] : objects.meshes.at(id)) {
      active.insert(key);
      auto &obj = sync.objects[key];
      if (!obj.node || obj.mesh != id || obj.pose != pose || previous != shape.node) {
        changes.structural |= !obj.node || obj.mesh != id || obj.pose.visibility != pose.visibility;
        obj = {pose, sync_instance(scene, shape.node, pose, obj.node), id};
        ++changes.objects;
      }
      sync_motion(scene, obj.node, store, pose.motion, shutter);
    }
  }
  std::erase_if(sync.objects, [&](const auto &item) {
    if (active.contains(item.first))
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

  auto actor = [&](Id id) {
    auto entry = objects.standalone.extract(id);
    require(!entry.empty(), "missing light or camera entity");
    return entry.mapped();
  };
  require(cameras.size() == 1, "expected one active camera");
  auto camera = store.get(cameras.begin()->second, 7);
  auto pose = actor(camera.id());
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
  if (sync.camera != cameras.begin()->second || sync.matrix != pose.transform ||
      sync.width != settings.width || sync.height != settings.height) {
    sync.camera = cameras.begin()->second;
    sync.matrix = pose.transform;
    sync.width = settings.width;
    sync.height = settings.height;
    add_camera(scene, c, sync.matrix, sync.width, sync.height);
    ++changes.camera;
  }

  sync_camera_motion(scene, store, pose.motion, shutter);

  std::erase_if(sync.lights, [&](const auto &item) {
    if (lights.contains(item.first))
      return false;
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
    absent(l, 2);
    l.end();
    auto &slot = sync.lights[id];
    if (slot.light != h || slot.pose != instance) {
      if (slot.node)
        remove_light(scene, slot.node);
      slot = {instance, add_light(scene, light, instance, sync.emission), {}, h};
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
                 profile.map_resolution != sync.profile.map_resolution;
  if (sync.profile != profile) {
    changes.structural = true;
    sync.profile = profile;
  }
  auto *background = world_graph == Hash{}
                         ? nullptr
                         : sync.graph(scene, store, world_graph, sync.world, assets, true).shader;
  if (replace) {
    if (sync.background)
      remove_light(scene, sync.background);
    sync.background = add_world(scene, background, visibility, profile.world_mis,
                                profile.map_resolution);
    sync.visibility = visibility;
    sync.world.hash = world_graph;
    changes.structural = true;
  }
  store.finish();
  for (const auto &[hash, asset] : sync.images) {
    if (!assets.contains(hash) && !asset.path.empty()) {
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
