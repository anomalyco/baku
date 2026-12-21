#pragma once
#include "bsg_reader.h"
namespace ccl
{
class Geometry;
class Hair;
}
namespace ba
{
void sync_hair_info(ccl::Hair *hair);
void sync_particle_hair(ccl::Scene &scene, Reader &r, ccl::Hair *&hair, ccl::Shader *shader,
                        bool rebuild, bool shader_changed, uint32_t shape, uint32_t curves,
                        uint32_t keys);
ccl::Geometry *sync_curves(ccl::Scene &, Store &, Reader &, const std::map<Id, Material> &,
                           ccl::Geometry *, bool);
}
