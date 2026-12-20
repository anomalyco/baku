#pragma once

#include "bsg_reader.h"

#include <algorithm>
#include <map>
#include <string>

namespace ba
{
inline bool is_volume_asset(Bytes bytes)
{
  return bytes.size() >= 8 && std::equal(bytes.begin(), bytes.begin() + 8, "BAVDB001");
}

// Persistent worker-side state for one Sync/session. Owns no Cycles nodes:
// the Scene owns them and remove_object/remove_geometry clean them up.
struct VolumeState {
  struct Entry {
    ccl::Geometry *geometry = nullptr;
    ccl::Object *object = nullptr;
    ccl::Shader *shader = nullptr;
    Hash asset{};
    uint64_t voxels = 0;
  };
  std::map<std::string, Entry> entries;
};

struct VolumeDelta {
  unsigned objects = 0;
  unsigned meshes = 0;
  bool structural = false;
};

// payloads: BAVDB001 assets from the current snapshot keyed by asset hash.
// shaders: current material shaders keyed by their material graph slab hash.
VolumeDelta sync_volume_assets(ccl::Scene &scene,
                               const std::map<Hash, Bytes> &payloads,
                               const std::map<Hash, ccl::Shader *> &shaders,
                               uint64_t &budget,
                               VolumeState &state,
                               float shutter_seconds);
} // namespace ba
