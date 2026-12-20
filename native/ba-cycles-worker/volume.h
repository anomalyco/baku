#pragma once
#include "bsg_reader.h"
#include "volume_binding.h"
namespace ba
{
ccl::Geometry *sync_volume(ccl::Scene &, Store &, Reader &, uint64_t &budget, ccl::Geometry *node,
                           bool changed, ccl::Shader *&shader, uint64_t &voxels, float seconds);
}
