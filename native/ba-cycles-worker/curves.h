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
ccl::Geometry *sync_curves(ccl::Scene &, Store &, Reader &, const std::map<Id, Material> &,
                           ccl::Geometry *, bool);
}
