#include "volume.h"
#include "scene/volume.h"
#include "scene/scene.h"
#include "scene/image_vdb.h"
#include "scene/shader.h"
#include "scene/shader_nodes.h"
#ifdef WITH_OPENVDB
#  include <openvdb/io/Stream.h>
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
} // namespace ba
