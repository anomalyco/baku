#pragma once
#include "bsg_reader.h"
namespace ccl
{
class Geometry;
}
namespace ba
{
ccl::Geometry *sync_curves(ccl::Scene &, Store &, Reader &, const std::map<Id, Material> &,
                           uint64_t &, ccl::Geometry *, bool);
}
