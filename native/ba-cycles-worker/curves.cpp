#include "curves.h"
#include "scene/hair.h"
#include "util/hash.h"
#include "scene/shader.h"
#include "scene/scene.h"
namespace ba
{
using namespace ccl;
Geometry *sync_curves(Scene &scene, Store &store, Reader &r,
                      const std::map<Id, Material> &materials, uint64_t &budget, Geometry *node,
                      bool changed)
{
  const auto shape = r.u32(), keys = r.u32(), strands = r.u32();
  require(shape <= 1 && strands && uint64_t(keys) + strands <= budget && keys >= 2 * strands,
          "invalid strand counts");
  budget -= uint64_t(keys) + strands;
  auto positions = store.stream(r.hash(), 7, keys), radii = store.stream(r.hash(), 5, keys),
       off = store.stream(r.hash(), 3, strands + 1);
  auto mat = materials.at(r.id());
  require(!mat.generated && !mat.uv, "unsupported curve texture coordinates");
  if (!changed)
    return node;
  auto *hair = node ? static_cast<Hair *>(node) : scene.create_node<Hair>();
  if (node)
    hair->clear(true);
  hair->curve_shape = shape ? CURVE_THICK : CURVE_RIBBON;
  scene.params.hair_shape = hair->curve_shape;
  scene.params.hair_subdivisions = 2;
  hair->resize_curves(strands, keys);
  auto *p = hair->attributes.find(ATTR_STD_POSITION)->data_for_write<packed_float3>();
  auto *rad = hair->attributes.find(ATTR_STD_RADIUS)->data_for_write<float>();
  for (uint32_t i = 0; i < keys; i++) {
    float x = positions.f32(), y = positions.f32(), z = positions.f32();
    require(std::max({std::abs(x), std::abs(y), std::abs(z)}) <= 1e10f, "hair key outside range");
    p[i] = make_float3(x, y, z);
    rad[i] = radii.f32();
    require(rad[i] >= 0 && rad[i] <= 1e10f, "invalid radius");
  }
  uint32_t prev = off.u32();
  require(prev == 0, "first strand must start at zero");
  auto *random = hair->attributes.add(ATTR_STD_CURVE_RANDOM)->data_for_write<float>();
  for (uint32_t i = 0; i < strands; i++) {
    random[i] = hash_uint2_to_float(i, 0);
    auto next = off.u32();
    require(next <= keys && next >= prev + 2, "invalid strand offset");
    hair->get_curve_first_key()[i] = int(prev);
    hair->get_curve_shader()[i] = 0;
    prev = next;
  }
  require(prev == keys, "incomplete strand data");
  ccl::array<Node *> shaders;
  mat.shader->tag_used(&scene);
  shaders.push_back_slow(mat.shader);
  hair->set_used_shaders(shaders);
  hair->tag_update(&scene, true);
  return hair;
}
} // namespace ba
