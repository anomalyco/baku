#pragma once

#include "bsg_reader.h"

#include <algorithm>
#include <map>
#include <string>

namespace ba
{
inline bool is_volume_asset(Bytes bytes)
{
  return bytes.size() >= 8 && std::equal(bytes.begin(), bytes.begin() + 7, "BAVDB00") &&
         (bytes[7] == '1' || bytes[7] == '2');
}

// Persistent worker-side state for one Sync/session. Owns no Cycles nodes:
// the Scene owns them and remove_object/remove_geometry clean them up.
struct VolumeState {
  struct GridKey {
    Hash payload{}, graph{};
    bool motion = false;
    bool operator==(const GridKey &) const = default;
  };
  struct Entry {
    ccl::Geometry *geometry = nullptr;
    ccl::Object *object = nullptr;
    ccl::Shader *shader = nullptr;
    GridKey asset;
    Hash binding{};
    Id material{};
    uint64_t voxels = 0;
  };
  std::map<Id, Entry> entries;
};

struct VolumeDelta {
  unsigned objects = 0;
  unsigned meshes = 0;
  bool structural = false;
};

// Actor ID -> verified asset digest and raw bytes. V1 bindings used the
// initial graph digest. V2 uses the stable source node-tree identity.
using VolumePayloads = std::map<Id, std::pair<Hash, Bytes>>;
VolumeDelta sync_volume_assets(ccl::Scene &scene,
                               const VolumePayloads &payloads,
                               const std::map<Id, Material> &materials,
                               const std::map<Id, Hash> &graphs,
                               uint64_t &budget,
                               VolumeState &state,
                               float shutter_seconds);
} // namespace ba
