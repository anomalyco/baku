#pragma once
#include "bsg_reader.h"
namespace ccl
{
class Geometry;
class Hair;
class PointCloud;
}
namespace ba
{
void sync_hair_info(ccl::Hair *hair);
void sync_particle_hair(ccl::Scene &scene, Reader &r, ccl::Hair *&hair, ccl::Shader *shader,
                        bool rebuild, bool shader_changed, uint32_t shape, uint32_t curves,
                        uint32_t keys);
void sync_particle_pointcloud(ccl::Scene &scene, Reader &r, ccl::PointCloud *&pc,
                              ccl::Shader *shader, bool rebuild, bool shader_changed,
                              uint32_t points);
void sync_native_pointcloud(ccl::Scene &scene, Reader &r, ccl::PointCloud *&pc,
                            ccl::Shader *shader, bool rebuild, bool shader_changed,
                            uint32_t flags, uint32_t points, const Shutter &shutter);
ccl::Geometry *sync_curves(ccl::Scene &, Store &, Reader &, const std::map<Id, Material> &,
                           ccl::Geometry *, bool);
}
