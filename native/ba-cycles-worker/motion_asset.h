#pragma once

#include "motion.h"

#include "scene/hair.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ba
{
struct MotionAssetRecord {
  Matrix center{};
  bool transform = false;
  bool deform = false;
  std::vector<Matrix> transforms;
  uint32_t vertices = 0;
  // Triangle corners per step, or zero for one normal per vertex.
  uint32_t corners = 0;
  std::vector<float> positions, normals, times;
  size_t zero = 0;
};

struct MotionAsset {
  bool present = false;
  std::vector<float> times;
  size_t zero = 0;
  std::map<std::string, MotionAssetRecord> records;
};

inline bool same_matrix(const Matrix &a, const Matrix &b)
{
  return std::equal(a.begin(), a.end(), b.begin());
}

inline void read_motion_asset(Reader r, Shutter shutter, MotionAsset &asset, uint32_t frame, float subframe)
{
  require(!asset.present, "duplicate motion asset");
  const auto source_frame = r.u32();
  const auto fraction = r.f32();
  const auto count = r.u32();
  require(count >= 2 && count <= ccl::Object::MAX_MOTION_STEPS, "invalid motion asset sample count");
  asset.times.resize(count);
  for (auto &time : asset.times)
    time = r.f32();
  for (uint32_t i = 1; i < count; ++i)
    require(asset.times[i] > asset.times[i - 1], "motion asset sample order");
  asset.zero = count;
  for (uint32_t i = 0; i < count; ++i)
    if (asset.times[i] == 0.f)
      asset.zero = i;
  require(asset.zero < count, "motion asset missing time zero");
  const float start = shutter.open * shutter.seconds_per_frame;
  const float end = shutter.close * shutter.seconds_per_frame;
  const float eps = (end - start) * 1e-5f;
  const bool matches = start < end && std::abs(asset.times.front() - start) <= eps &&
                       std::abs(asset.times.back() - end) <= eps;
  const auto records = r.u32();
  require(records > 0, "invalid motion asset record count");
  for (uint32_t i = 0; i < records; ++i) {
    auto name = r.text();
    require(!name.empty(), "invalid motion asset name");
    const auto flags = r.u8();
    require(flags == 1 || flags == 2 || flags == 3 || flags == 6 || flags == 7 || flags == 14 ||
                flags == 15,
            "invalid motion asset flags");
    const auto stride = r.u8();
    require(stride && (count - 1) % stride == 0 && asset.zero % stride == 0 &&
                (count - 1) / stride >= 2, "invalid motion stride");
    MotionAssetRecord record;
    record.zero = asset.zero / stride;
    for (size_t j = 0; j < count; j += stride)
      record.times.push_back(asset.times[j]);
    const auto steps = record.times.size();
    record.transform = flags & 1;
    record.deform = flags & 2;
    record.center = r.matrix();
    if (record.transform) {
      record.transforms.resize(steps);
      for (uint32_t sample = 0; sample < steps; ++sample)
        record.transforms[sample] = r.matrix();
      require(same_matrix(record.transforms[record.zero], record.center),
              "motion asset center pose mismatch");
      for (uint32_t sample = 1; sample < steps; ++sample)
        certify_motion_transform(record.transforms[sample - 1], record.transforms[sample]);
    }
    if (record.deform) {
      record.vertices = r.u32();
      require(record.vertices > 0,
              "invalid motion asset vertex count");
      const uint64_t total = uint64_t(steps) * record.vertices * 3;
      require(total <= r.bytes.size() / 4, "motion asset positions truncated");
      record.positions.resize(size_t(total));
      for (auto &value : record.positions)
        value = r.f32();
      if (flags & 4) {
        uint64_t total = uint64_t(steps) * record.vertices * 3;
        if (flags & 8) {
          record.corners = r.u32();
          require(record.corners > 0 && record.corners % 3 == 0,
                  "invalid motion asset corner count");
          total = uint64_t(steps) * record.corners * 3;
        }
        require(total <= r.bytes.size() / 4, "truncated motion normals");
        record.normals.resize(size_t(total));
        for (auto &v : record.normals) {
          v = r.f32();
          require(std::abs(v) <= 1.001f, "invalid motion normal");
        }
      }
    }
    require(asset.records.emplace(std::move(name), std::move(record)).second,
            "duplicate motion asset name");
  }
  r.end();
  asset.present = true;
  if (!matches || source_frame != frame || fraction != subframe)
    asset.records.clear();
}

class MotionBinding {
 public:
  template<typename Entities>
  MotionBinding(const MotionAsset &asset, const Entities &objects) : asset_(asset)
  {
    if (!present())
      return;
    for (const auto &entry : objects.standalone)
      ++counts_[entry.second.name];
    for (const auto &page : objects.meshes)
      for (const auto &entry : page.second)
        ++counts_[entry.second.name];
  }
  bool present() const
  {
    return asset_.present && !asset_.records.empty();
  }
  const MotionAssetRecord *deformation(const std::map<Id,Instance> &users) const
  {
    if (users.size() != 1)
      return nullptr;
    const auto *record = match(users.begin()->second);
    return record && record->deform ? record : nullptr;
  }
  static bool apply_deform(ccl::Scene &scene, ccl::Geometry *mesh, const MotionAssetRecord *record,
                           Shutter shutter)
  {
    auto *position = mesh->attributes.find(ccl::ATTR_STD_POSITION);
    const size_t points = mesh->is_hair() ?
                              static_cast<ccl::Hair *>(mesh)->num_keys() :
                              size_t(static_cast<ccl::Mesh *>(mesh)->num_verts());
    if (!position || points != record->vertices)
      return false;
    const auto *center = position->data<ccl::packed_float3>(0);
    const float *base = record->positions.data() + record->zero * size_t(record->vertices) * 3;
    // The saved rig is evaluated on the CPU. A live GPU skin can differ
    // by several ulps even at the same frame. Reject actual mesh edits.
    auto agrees = [](float a, float b) {
      return std::abs(a - b) <= 1e-5f * std::max(1.f, std::abs(b));
    };
    for (uint32_t i = 0; i < record->vertices; ++i) {
      const size_t o = size_t(i) * 3;
      if (!agrees(center[i].x, base[o]) || !agrees(center[i].y, base[o + 1]) ||
          !agrees(center[i].z, base[o + 2]))
        return false;
    }
    sync_asset_deform(
        scene, mesh, record->times, record->positions, record->normals, record->vertices,
        record->corners, shutter);
    return true;
  }

  const MotionAssetRecord *match(const Instance &pose) const
  {
    if (!present() || pose.name.empty())
      return nullptr;
    auto count = counts_.find(pose.name);
    if (count == counts_.end() || count->second != 1)
      return nullptr;
    auto found = asset_.records.find(pose.name);
    if (found == asset_.records.end() || !same_matrix(found->second.center, pose.transform))
      return nullptr;
    return &found->second;
  }
 private:
  const MotionAsset &asset_;
  std::map<std::string, uint32_t> counts_;
};
} // namespace ba
