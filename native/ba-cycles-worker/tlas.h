#pragma once

#include "optix_sync.h"

#include <vector>

namespace ba
{
// One render thread, one device, one TLAS. Remember only the last instance
// layout. Cycles also passes refit=true for non-transform updates, so check
// the actual BLAS handles, order and flags before reusing the allocation.
struct Tlas {
  struct Key {
    OptixTraversableHandle blas;
    unsigned id, mask, offset, flags;
    bool operator==(const Key &) const = default;
  };
  std::vector<Key> keys;
  OptixTraversableHandle handle = 0;

  bool sync(ccl::BVHOptiX *bvh, ccl::device_vector<OptixInstance> &instances, bool refit)
  {
    bool update = refit && transform_only && handle && handle == bvh->traversable_handle &&
                  bvh->as_data->device_pointer && keys.size() == instances.size();
    keys.resize(instances.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto &inst = instances[i];
      Key key{inst.traversableHandle, inst.instanceId, inst.visibilityMask, inst.sbtOffset,
              inst.flags};
      update &= keys[i] == key;
      keys[i] = key;
    }
    return update;
  }
};
} // namespace ba
