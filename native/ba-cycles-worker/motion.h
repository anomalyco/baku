#pragma once

#include "bsg_reader.h"

#include <cstdint>

namespace ccl
{
class Scene;
class Object;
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
void sync_camera_motion(ccl::Scene &scene, Store &store, Hash motion, Shutter shutter);
void sync_deform(ccl::Scene &scene, ccl::Mesh *mesh, Store &store, Hash deform, uint32_t vertices,
                 Shutter shutter, bool changed, uint64_t &budget);
} // namespace ba
