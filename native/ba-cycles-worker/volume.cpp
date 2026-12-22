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
namespace
{
// BKE_volume_min_max merges the padded leaf bounds of all grids, not
// just active density voxels. Transform the entire box for rotated grids.
template<typename Grids> void add_generated_transform(Scene &scene, Volume &volume, const Grids &grids)
{
  if (!volume.need_attribute(&scene, ATTR_STD_GENERATED_TRANSFORM))
    return;
  BoundBox box;
  for (const auto &grid : grids) {
    openvdb::CoordBBox bounds;
    if (!grid || !grid->baseTree().evalLeafBoundingBox(bounds))
      continue;
    require(grid->transform().isLinear(), "nonlinear VDB transform");
    openvdb::BBoxd index(bounds.min().asVec3d(), bounds.max().asVec3d());
    index.expand(0.5);
    const auto world = grid->transform().indexToWorld(index);
    for (const auto &p : {world.min(), world.max()}) {
      for (int axis = 0; axis < 3; ++axis)
        require(std::isfinite(p[axis]), "invalid VDB bounds");
      box.grow(make_float3(float(p[0]), float(p[1]), float(p[2])));
    }
  }
  if (box.valid()) {
    auto *attr = volume.attributes.add(ATTR_STD_GENERATED_TRANSFORM);
    *attr->data_for_write<Transform>() =
        transform_scale(safe_divide(one_float3(), box.size())) * transform_translate(-box.min);
  }
}
} // namespace

Geometry *sync_volume(Scene &scene, Store &store, Reader &r, Geometry *node,
                      bool changed, Shader *&shader, float seconds)
{
  auto file = store.get(r.hash(), 13).bytes;
  const auto density = r.text(), velocity = r.text();
  const auto scale = r.f32(), x = r.f32(), y = r.f32(), z = r.f32();
  require(!density.empty() && velocity != density && scale >= 0 && x >= 0 && y >= 0 && z >= 0,
          "invalid volume");
  if (!changed) {
    auto *volume = static_cast<Volume *>(node);
    if (volume->get_velocity_scale() != seconds) {
      volume->set_velocity_scale(seconds);
      volume->tag_update(&scene, true);
    }
    return node;
  }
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
        require(std::isfinite(world[axis]), "invalid VDB bounds");
    }
    auto n = grid->activeVoxelCount();
    require(n, "invalid active voxel count");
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
  volume->tag_update(&scene, true);
  return volume;
}
#else
Geometry *sync_volume(Scene &, Store &, Reader &, Geometry *, bool, Shader *&,
                      float)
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
  VolumeState::GridKey asset;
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
  p.asset.payload = asset;
  p.binding = r.hash();
  p.flags = r.u32();
  require(p.flags <= 1, "unsupported volume flags");
  p.precision = r.u32();
  require(p.precision <= 2, "invalid volume precision");
  p.clipping = r.f32();
  require(p.clipping >= 0.0f, "invalid volume clipping");
  p.step_size = r.f32();
  require(p.step_size >= 0.0f, "invalid volume step size");
  p.velocity_scale = r.f32();
  require(std::isfinite(p.velocity_scale), "invalid volume velocity scale");
  p.velocity_unit = r.u32();
  require(p.velocity_unit <= 1, "invalid volume velocity unit");
  p.visibility = r.u32();
  require(p.visibility < 64, "invalid volume visibility");
  p.transform = r.matrix();
  p.name = r.text();
  require(!p.name.empty(), "invalid volume name");
  p.velocity_grid = r.text();
  const auto n = r.u32();
  require(n > 4, "invalid VDB asset length");
  p.vdb = r.take(n);
  require(p.vdb[0] == 0x20 && p.vdb[1] == 0x42 && p.vdb[2] == 0x44 && p.vdb[3] == 0x56,
          "invalid VDB asset magic");
  r.end();
  return p;
}

void load_volume_grids(Scene &scene,
                       Volume &volume,
                       const ParsedVolume &p)
{
  openvdb::initialize();
  std::istringstream input(std::string(reinterpret_cast<const char *>(p.vdb.data()), p.vdb.size()),
                           std::ios::binary);
  auto grids = openvdb::io::Stream(input, false).getGrids();
  require(bool(grids), "invalid VDB grid list");
  const int precision = p.precision == 0 ? 16 : (p.precision == 1 ? 32 : 0);
  std::set<std::string> added;
  for (const auto &grid : *grids) {
    if (!grid)
      continue;
    const std::string name = grid->getName();
    require(!name.empty(), "invalid VDB grid name");
    AttributeStandard std = Attribute::name_volume_standard(ustring(name.c_str()));
    if (std == ATTR_STD_NONE && !p.velocity_grid.empty() && name == p.velocity_grid)
      std = ATTR_STD_VOLUME_VELOCITY;
    const bool need_std = std != ATTR_STD_NONE && volume.need_attribute(&scene, std);
    const bool need_named = volume.need_attribute(&scene, ustring(name.c_str()));
    const std::string ba_name = "ba:" + name;
    const bool need_ba = volume.need_attribute(&scene, ustring(ba_name.c_str()));
    if (!need_std && !need_named && !need_ba)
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
        require(std::isfinite(world[axis]), "invalid VDB bounds");
    }
    const int channels = grid_channels(grid);
    require(channels == 1 || channels == 3, "unsupported VDB grid type");
    require(added.insert(name).second, "duplicate volume attribute");
    const TypeDesc type = channels == 3 ? TypeVector : TypeFloat;
    if (need_std || need_named) {
      Attribute *attr = need_std ? volume.attributes.add(std, ustring(name.c_str()))
                                 : volume.attributes.add(ustring(name.c_str()), type, ATTR_ELEMENT_VOXEL);
      require(attr, "failed to allocate volume attribute");
      auto loader = std::make_unique<VolumeGridLoader>(grid, name, precision, p.clipping);
      attr->data_voxel_for_write() =
          scene.image_manager->add_image(std::move(loader), ImageParams(), false);
    }
    if (need_ba) {
      Attribute *attr = volume.attributes.add(ustring(ba_name.c_str()), type, ATTR_ELEMENT_VOXEL);
      require(attr, "failed to allocate named volume attribute");
      auto loader = std::make_unique<VolumeGridLoader>(grid, name, precision, p.clipping);
      attr->data_voxel_for_write() =
          scene.image_manager->add_image(std::move(loader), ImageParams(), false);
    }
  }
  add_generated_transform(scene, volume, *grids);
}

Hash volume_grid_key(const ParsedVolume &p)
{
  std::string key(reinterpret_cast<const char *>(p.asset.payload.data()), p.asset.payload.size());
  auto append = [&](const auto &value) {
    key.append(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  append(p.flags);
  append(p.precision);
  append(p.clipping);
  append(p.step_size);
  append(p.velocity_scale);
  append(p.velocity_unit);
  append(uint64_t(p.velocity_grid.size()));
  key.append(p.velocity_grid);
  return digest(key);
}

Transform volume_transform(const Matrix &m)
{
  return make_transform(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10],
                        m[11]);
}

uint32_t volume_visibility(uint32_t bits)
{
  constexpr uint32_t flags[] = {PATH_RAY_VISIBILITY_CAMERA, PATH_RAY_VISIBILITY_DIFFUSE,
                                PATH_RAY_VISIBILITY_GLOSSY, PATH_RAY_VISIBILITY_TRANSMIT,
                                PATH_RAY_VISIBILITY_VOLUME_SCATTER, PATH_RAY_VISIBILITY_SHADOW};
  uint32_t result = 0;
  for (unsigned i = 0; i < std::size(flags); ++i)
    if (bits & (1u << i))
      result |= flags[i];
  return result | PATH_RAY_VISIBILITY_RAYCAST;
}
} // namespace

VolumeDelta sync_volume_assets(Scene &scene,
                               const VolumePayloads &payloads,
                               const std::map<Id, Material> &materials,
                               const std::map<Id, Hash> &graphs,
                               VolumeState &state,
                               float shutter_seconds)
{
  VolumeDelta delta;
  require(std::isfinite(shutter_seconds) && shutter_seconds >= 0.0f, "invalid shutter time");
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
    p.asset.payload = volume_grid_key(p);
    p.asset.graph = graphs.at(p.material);
    p.asset.motion = motion;
    auto &entry = state.entries[actor];
    auto *volume = static_cast<Volume *>(entry.geometry);
    const bool reload = !volume || entry.asset.payload != p.asset.payload ||
                        (volume->transform_applied && scene.params.bvh_type != BVH_TYPE_STATIC);
    Instance pose{p.transform, p.visibility};
    pose.name = p.name;
    if (reload) {
      if (!volume)
        delta.structural = true;
      // Build into a fresh geometry. Never clear an actor's current grids
      // before the replacement is validated, uploaded and merged.
      auto *next = scene.create_node<Volume>();
      try {
        ccl::array<ccl::Node *> used;
        shader->tag_used(&scene);
        used.push_back_slow(shader);
        next->set_used_shaders(used);
        next->set_step_size(p.step_size);
        next->set_object_space(p.flags & 1);
        load_volume_grids(scene, *next, p);
        next->merge_grids(&scene);
        next->tag_update(&scene, true);
      } catch (...) {
        remove_geometry(scene, next);
        throw;
      }
      entry.object = sync_instance(scene, next, pose, entry.object);
      if (volume)
        remove_geometry(scene, volume);
      volume = next;
      entry.geometry = next;
      entry.asset = p.asset;
      entry.shader = shader;
      entry.binding = p.binding;
      entry.material = p.material;
      ++delta.meshes;
      ++delta.objects;
    } else {
      if (entry.shader != shader || entry.asset.graph != p.asset.graph) {
        ccl::array<ccl::Node *> used;
        shader->tag_used(&scene);
        used.push_back_slow(shader);
        volume->set_used_shaders(used);
        volume->tag_update(&scene, false);
        entry.shader = shader;
      }
      const uint32_t visibility = volume_visibility(p.visibility);
      const bool visibility_changed =
          !entry.object || entry.object->get_visibility() != visibility;
      if (!entry.object || entry.object->get_geometry() != volume ||
          entry.object->get_tfm() != volume_transform(p.transform) ||
          entry.object->name != ustring(p.name.c_str()) || visibility_changed) {
        entry.object = sync_instance(scene, volume, pose, entry.object);
        ++delta.objects;
        delta.structural |= visibility_changed;
      }
      entry.asset = p.asset;
      entry.binding = p.binding;
      entry.material = p.material;
    }
    const float velocity = p.velocity_scale * (p.velocity_unit ? shutter_seconds : 1.0f);
    require(std::isfinite(velocity), "invalid volume velocity");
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
                               VolumeState &,
                               float)
{
  throw std::runtime_error("volume support requires OpenVDB");
}
#endif
} // namespace ba
