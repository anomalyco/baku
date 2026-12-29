#pragma once

#include "bsg_reader.h"

#include "util/array.h"
#include "util/transform.h"

#include <cstdint>
#include <vector>

namespace ccl
{
class Scene;
class Object;
class Geometry;
class Hair;
class Mesh;
} // namespace ccl

namespace ba
{
struct Shutter {
  float open, close, seconds_per_frame;
  bool operator==(const Shutter &) const = default;
};

void sync_shutter(ccl::Scene &scene, Shutter shutter);
void sync_motion(ccl::Scene &scene, ccl::Object *object, Store &store, Hash motion,
                 Shutter shutter);
ccl::array<ccl::Transform> motion_poses(Store &store, Hash motion, Shutter shutter);
ccl::array<ccl::Transform> asset_motion_poses(const std::vector<float> &times,
                                              const std::vector<Matrix> &samples,
                                              Shutter shutter);
void sync_camera_motion(ccl::Scene &scene, Store &store, Hash motion, Shutter shutter);
void sync_deform(ccl::Scene &scene, ccl::Mesh *mesh, Store &store, Hash deform, uint32_t vertices,
                 Shutter shutter, bool changed);
// Deformed strand keys, given as the two proxy vertices on either side of each key.
void sync_strand_deform(ccl::Scene &scene, ccl::Hair *hair, Store &store, Hash deform,
                        uint32_t vertices, Shutter shutter);
void certify_motion_transform(const Matrix &a, const Matrix &b);
void sync_asset_motion(ccl::Scene &scene, ccl::Object *object, const std::vector<float> &times,
                       const std::vector<Matrix> &samples, Shutter shutter);
void sync_asset_camera_motion(ccl::Scene &scene, const std::vector<float> &times,
                              const std::vector<Matrix> &samples, Shutter shutter);
void sync_asset_deform(ccl::Scene &scene, ccl::Geometry *mesh, const std::vector<float> &times,
                       const std::vector<float> &positions, const std::vector<float> &normals,
                       uint32_t vertices, uint32_t corners, Shutter shutter);
} // namespace ba
