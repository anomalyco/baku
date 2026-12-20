#include "volume.h"
#include "scene/attribute.h"
#include "scene/image.h"
#include "scene/image_vdb.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_nodes.h"
#include "scene/volume.h"
#include "util/hash.h"
#include "util/transform.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#ifdef WITH_OPENVDB
#  include <openvdb/io/Stream.h>
#  include <openvdb/openvdb.h>
#  include <sstream>
#endif
namespace ba
{
using namespace ccl;
#ifdef WITH_OPENVDB
Geometry *sync_volume(Scene &scene, Store &store, Reader &r, uint64_t &budget, Geometry *node,
                      bool changed, Shader *&shader, uint64_t &voxels, float seconds)
{
  auto file = store.get(r.hash(), 13).bytes;
  const auto density = r.text(), velocity = r.text();
  const auto scale = r.f32(), x = r.f32(), y = r.f32(), z = r.f32();
  require(!density.empty() && velocity != density && scale >= 0 && x >= 0 && y >= 0 && z >= 0 &&
              file.size() <= (128u << 20),
          "invalid volume");
  if (!changed) {
    require(voxels <= budget, "volume exceeds voxel budget");
    budget -= voxels;
    auto *volume = static_cast<Volume *>(node);
    if (volume->get_velocity_scale() != seconds) {
      volume->set_velocity_scale(seconds);
      volume->tag_update(&scene, true);
    }
    return node;
  }
  const auto before = budget;
  openvdb::initialize();
  std::istringstream input(std::string(reinterpret_cast<const char *>(file.data()), file.size()),
                           std::ios::binary);
  auto grids = openvdb::io::Stream(input, false).getGrids();
  auto *volume = node ? static_cast<Volume *>(node) : scene.create_node<Volume>();
  if (!shader)
    shader = scene.create_node<Shader>();
  if (node) {
    // Volume::clear preserves voxel data for internal tessellation. A new
    // file or a removed velocity grid must start with fresh image handles.
    volume->ccl::Mesh::clear(true);
  }
  auto graph = std::make_unique<ShaderGraph>();
  auto *principled = graph->create_node<PrincipledVolumeNode>();
  principled->set_density(scale);
  principled->set_color(make_float3(x, y, z));
  principled->set_density_attribute(ustring(density));
  graph->connect(principled->output("Volume"), graph->output()->input("Volume"));
  shader->set_graph(std::move(graph));
  shader->set_volume_sampling_method(VOLUME_SAMPLING_MULTIPLE_IMPORTANCE);
  shader->tag_used(&scene);
  shader->tag_update(&scene);
  ccl::array<Node *> shaders;
  shaders.push_back_slow(shader);
  volume->set_used_shaders(shaders);
  volume->set_object_space(true);
  volume->set_step_size(0);
  volume->set_velocity_scale(seconds);
  auto add = [&](const std::string &name, AttributeStandard kind) {
    auto found =
        std::find_if(grids->begin(), grids->end(), [&](auto &g) { return g->getName() == name; });
    require(found != grids->end(), "missing VDB grid");
    auto grid = *found;
    require(grid->transform().isLinear(), "nonlinear VDB transform");
    const auto bounds = grid->evalActiveVoxelBoundingBox();
    for (const auto &point : {bounds.min(), bounds.max()}) {
      const auto world = grid->transform().indexToWorld(point);
      for (int axis = 0; axis < 3; ++axis)
        require(std::isfinite(world[axis]) && std::abs(world[axis]) <= 1e10, "invalid VDB bounds");
    }
    auto n = grid->activeVoxelCount();
    require(n && n <= budget, "invalid active voxel count");
    budget -= n;
    require(kind == ATTR_STD_VOLUME_DENSITY ? grid->isType<openvdb::FloatGrid>()
                                            : grid->isType<openvdb::Vec3SGrid>(),
            "invalid grid type");
    auto loader = std::make_unique<VDBImageLoader>(grid, name);
    volume->attributes.add(kind, ustring(name))->data_voxel_for_write() =
        scene.image_manager->add_image(std::move(loader), ImageParams(), false);
  };
  add(density, ATTR_STD_VOLUME_DENSITY);
  if (!velocity.empty())
    add(velocity, ATTR_STD_VOLUME_VELOCITY);
  voxels = before - budget;
  volume->tag_update(&scene, true);
  return volume;
}
#else
Geometry *sync_volume(Scene &, Store &, Reader &, uint64_t &, Geometry *, bool, Shader *&,
                      uint64_t &, float)
{
  throw std::runtime_error("volume support requires OpenVDB");
}
#endif

#ifdef WITH_OPENVDB
namespace
{
class VolumeGridLoader : public VDBImageLoader {
 public:
  VolumeGridLoader(openvdb::GridBase::ConstPtr grid,
                   const std::string &name,
                   int precision,
                   float clipping)
      : VDBImageLoader(grid, name, clipping)
  {
#ifdef WITH_NANOVDB
    this->precision = precision;
#else
    (void)precision;
#endif
  }
};

int grid_channels(const openvdb::GridBase::ConstPtr &grid)
{
  if (grid->isType<openvdb::FloatGrid>() || grid->isType<openvdb::DoubleGrid>() ||
      grid->isType<openvdb::BoolGrid>() || grid->isType<openvdb::Int32Grid>() ||
      grid->isType<openvdb::Int64Grid>())
    return 1;
  if (grid->isType<openvdb::Vec3fGrid>() || grid->isType<openvdb::Vec3IGrid>() ||
      grid->isType<openvdb::Vec3dGrid>())
    return 3;
  return 0;
}

struct ParsedVolume {
  Hash asset{};
  Hash binding{};
  Id material{};
  std::string name;
  std::string velocity_grid;
  Matrix transform{};
  Bytes vdb{};
  uint32_t flags = 0, precision = 0, velocity_unit = 0, visibility = 0;
  float clipping = 0.0f, step_size = 0.0f, velocity_scale = 0.0f;
};

ParsedVolume parse_volume(const Hash &asset, Bytes payload)
{
  require(is_volume_asset(payload), "invalid volume asset");
  Reader r{payload.subspan(8)};
  ParsedVolume p;
  p.asset = asset;
  p.binding = r.hash();
  p.flags = r.u32();
  require(p.flags <= 1, "unsupported volume flags");
  p.precision = r.u32();
  require(p.precision <= 2, "invalid volume precision");
  p.clipping = r.f32();
  require(p.clipping >= 0.0f && p.clipping <= 1e10f, "invalid volume clipping");
  p.step_size = r.f32();
  require(p.step_size >= 0.0f && p.step_size <= 1e10f, "invalid volume step size");
  p.velocity_scale = r.f32();
  require(std::abs(p.velocity_scale) <= 1e10f, "invalid volume velocity scale");
  p.velocity_unit = r.u32();
  require(p.velocity_unit <= 1, "invalid volume velocity unit");
  p.visibility = r.u32();
  require(p.visibility < 64, "invalid volume visibility");
  p.transform = r.matrix();
  p.name = r.text();
  require(!p.name.empty() && p.name.size() <= 1024, "invalid volume name");
  p.velocity_grid = r.text();
  require(p.velocity_grid.size() <= 256, "invalid velocity grid name");
  const auto n = r.u32();
  require(n > 4 && n <= (128u << 20), "invalid VDB asset length");
  p.vdb = r.take(n);
  require(p.vdb[0] == 0x20 && p.vdb[1] == 0x42 && p.vdb[2] == 0x44 && p.vdb[3] == 0x56,
          "invalid VDB asset magic");
  r.end();
  return p;
}

void load_volume_grids(Scene &scene,
                       Volume &volume,
                       const ParsedVolume &p,
                       uint64_t &budget,
                       uint64_t &voxels)
{
  openvdb::initialize();
  std::istringstream input(std::string(reinterpret_cast<const char *>(p.vdb.data()), p.vdb.size()),
                           std::ios::binary);
  auto grids = openvdb::io::Stream(input, false).getGrids();
  require(grids && grids->size() <= 256, "invalid VDB grid list");
  const int precision = p.precision == 0 ? 16 : (p.precision == 1 ? 32 : 0);
  uint64_t count = 0;
  std::set<std::string> added;
  for (const auto &grid : *grids) {
    if (!grid)
      continue;
    const std::string name = grid->getName();
    require(!name.empty() && name.size() <= 255, "invalid VDB grid name");
    AttributeStandard std = Attribute::name_volume_standard(ustring(name.c_str()));
    if (std == ATTR_STD_NONE && !p.velocity_grid.empty() && name == p.velocity_grid)
      std = ATTR_STD_VOLUME_VELOCITY;
    const bool need_std = std != ATTR_STD_NONE && volume.need_attribute(&scene, std);
    const bool need_named = volume.need_attribute(&scene, ustring(name.c_str()));
    if (!need_std && !need_named)
      continue;
    // Empty grids have sentinel min/max coordinates, not spatial bounds.
    const uint64_t n = grid->activeVoxelCount();
    if (!n)
      continue;
    require(grid->transform().isLinear(), "nonlinear VDB transform");
    const auto bounds = grid->evalActiveVoxelBoundingBox();
    for (const auto &point : {bounds.min(), bounds.max()}) {
      const auto world = grid->transform().indexToWorld(point);
      for (int axis = 0; axis < 3; ++axis)
        require(std::isfinite(world[axis]) && std::abs(world[axis]) <= 1e10, "invalid VDB bounds");
    }
    require(n <= budget, "volume exceeds voxel budget");
    const int channels = grid_channels(grid);
    require(channels == 1 || channels == 3, "unsupported VDB grid type");
    budget -= n;
    count += n;
    Attribute *attr;
    if (need_std) {
      attr = volume.attributes.add(std, ustring(name.c_str()));
    } else {
      const TypeDesc type = channels == 3 ? TypeVector : TypeFloat;
      attr = volume.attributes.add(ustring(name.c_str()), type, ATTR_ELEMENT_VOXEL);
    }
    require(attr && added.insert(name).second, "duplicate volume attribute");
    auto loader = std::make_unique<VolumeGridLoader>(grid, name, precision, p.clipping);
    attr->data_voxel_for_write() =
        scene.image_manager->add_image(std::move(loader), ImageParams(), false);
  }
  voxels = count;
}
} // namespace

VolumeDelta sync_volume_assets(Scene &scene,
                               const VolumePayloads &payloads,
                               const std::map<Id, Material> &materials,
                               const std::map<Id, Hash> &graphs,
                               uint64_t &budget,
                               VolumeState &state,
                               float shutter_seconds)
{
  VolumeDelta delta;
  require(std::isfinite(shutter_seconds) && shutter_seconds >= 0.0f, "invalid shutter time");
  require(payloads.size() <= 1024, "too many volume assets");
  const bool motion = scene.need_motion() != Scene::MOTION_NONE;
  std::map<Hash, Id> slots;
  for (const auto &[id, material] : materials)
    if (material.volume_marker != Hash{})
      slots.emplace(material.volume_marker, id);
  std::map<Id, ParsedVolume> active;
  for (const auto &[actor, source] : payloads) {
    auto p = parse_volume(source.first, source.second);
    // Resolve the original binding once, then follow that BSG1 slot. Graph
    // replacement may reuse the Shader pointer but change grid requests.
    const auto previous = state.entries.find(actor);
    if (previous != state.entries.end() && previous->second.binding == p.binding)
      p.material = previous->second.material;
    else if (auto slot = slots.find(p.binding); slot != slots.end())
      p.material = slot->second;
    else
      continue;
    auto bound = materials.find(p.material);
    if (bound != materials.end() && bound->second.volume_marker != Hash{})
      active.emplace(actor, std::move(p));
  }
  for (auto it = state.entries.begin(); it != state.entries.end();) {
    if (!active.contains(it->first)) {
      auto &entry = it->second;
      if (entry.object) {
        remove_object(scene, entry.object);
        ++delta.objects;
      }
      if (entry.geometry)
        remove_geometry(scene, entry.geometry);
      delta.structural = true;
      it = state.entries.erase(it);
    } else {
      ++it;
    }
  }
  for (auto &[actor, p] : active) {
    auto *shader = materials.at(p.material).shader;
    const auto graph = graphs.at(p.material);
    auto &entry = state.entries[actor];
    auto *volume = static_cast<Volume *>(entry.geometry);
    if (!volume || entry.asset != p.asset || entry.shader != shader ||
        entry.graph != graph || entry.motion != motion) {
      // Build into a fresh geometry. Never clear an actor's current grids
      // before the replacement is validated, uploaded and merged.
      auto *next = scene.create_node<Volume>();
      uint64_t voxels = 0;
      try {
        ccl::array<ccl::Node *> used;
        shader->tag_used(&scene);
        used.push_back_slow(shader);
        next->set_used_shaders(used);
        next->set_step_size(p.step_size);
        next->set_object_space(p.flags & 1);
        load_volume_grids(scene, *next, p, budget, voxels);
        next->merge_grids(&scene);
        next->tag_update(&scene, true);
      } catch (...) {
        remove_geometry(scene, next);
        throw;
      }
      Instance pose{p.transform, p.visibility};
      pose.name = p.name;
      entry.object = sync_instance(scene, next, pose, entry.object);
      if (volume)
        remove_geometry(scene, volume);
      volume = next;
      entry.geometry = next;
      entry.voxels = voxels;
      entry.asset = p.asset;
      entry.shader = shader;
      entry.binding = p.binding;
      entry.material = p.material;
      entry.graph = graph;
      entry.motion = motion;
      ++delta.meshes;
      ++delta.objects;
      delta.structural = true;
    } else {
      require(entry.voxels <= budget, "volume exceeds voxel budget");
      budget -= entry.voxels;
    }
    const float velocity = p.velocity_scale * (p.velocity_unit ? shutter_seconds : 1.0f);
    require(std::isfinite(velocity) && std::abs(velocity) <= 1e10f, "invalid volume velocity");
    if (volume->get_velocity_scale() != velocity) {
      volume->set_velocity_scale(velocity);
      volume->tag_update(&scene, true);
      delta.structural = true;
    }
  }
  return delta;
}
#else
VolumeDelta sync_volume_assets(Scene &,
                               const VolumePayloads &,
                               const std::map<Id, Material> &,
                               const std::map<Id, Hash> &,
                               uint64_t &,
                               VolumeState &,
                               float)
{
  throw std::runtime_error("volume support requires OpenVDB");
}
#endif
} // namespace ba
