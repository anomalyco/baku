#include "bsg_reader.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <tbb/parallel_for.h>
#include <cstring>

#include <blake3.h>

namespace ba
{
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

std::string hex(Bytes bytes)
{
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  for (auto b : bytes) {
    result += digits[b >> 4];
    result += digits[b & 15];
  }
  return result;
}

static Hash hash_parts(std::string_view domain, std::initializer_list<Bytes> parts)
{
  blake3_hasher state;
  blake3_hasher_init(&state);
  blake3_hasher_update(&state, domain.data(), domain.size());
  for (auto part : parts)
    blake3_hasher_update(&state, part.data(), part.size());
  Hash result;
  blake3_hasher_finalize(&state, result.data(), result.size());
  return result;
}

Hash digest(std::string_view data) { return hash_parts(data, {}); }

Bytes Reader::take(size_t n)
{
  require(n <= bytes.size(), "truncated BSG1 record");
  auto result = bytes.first(n);
  bytes = bytes.subspan(n);
  return result;
}

template <class T> static T read(Reader &reader)
{
  T value;
  std::memcpy(&value, reader.take(sizeof(T)).data(), sizeof(T));
  return value;
}

uint8_t Reader::u8() { return read<uint8_t>(*this); }
uint16_t Reader::u16() { return read<uint16_t>(*this); }
uint32_t Reader::u32() { return read<uint32_t>(*this); }
uint64_t Reader::u64() { return read<uint64_t>(*this); }
Id Reader::id() { return read<Id>(*this); }
Hash Reader::hash() { return read<Hash>(*this); }
void Reader::end() const { require(bytes.empty(), "trailing BSG1 data"); }

float Reader::f32()
{
  const auto bits = u32();
  require(bits != 0x80000000 && (bits & 0x7f800000) != 0x7f800000, "noncanonical BSG1 float");
  return std::bit_cast<float>(bits);
}

Matrix Reader::matrix()
{
  Matrix m;
  for (auto &v : m) {
    v = f32();
    require(std::abs(v) <= 1e10f, "transform out of range");
  }
  const float det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
                    m[2] * (m[4] * m[9] - m[5] * m[8]);
  // A uniformly scaled object at 1e-6 has determinant 1e-18 but a
  // perfectly conditioned basis. Distinguish this from a collapsed axis.
  if (std::abs(det) <= 1e-12f) {
    float scale = 0;
    for (int i = 0; i < 12; ++i)
      if (i % 4 != 3)
        scale = std::max(scale, std::abs(m[i]));
    require(std::abs(det) > std::max(1e-24f, 1e-6f * scale * scale * scale),
            "singular transform");
  }
  return m;
}

std::string Reader::text()
{
  const auto raw = take(u32());
  Reader r{raw};
  while (!r.bytes.empty()) {
    const auto first = r.u8();
    require(first && first < 0xf5 && (first < 128 || first >= 0xc2), "invalid UTF-8");
    if (first < 128)
      continue;
    const int n = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
    unsigned value = first & (0x3f >> n);
    for (int i = 0; i < n; ++i) {
      const auto next = r.u8();
      require((next & 0xc0) == 0x80, "invalid UTF-8 continuation");
      value = (value << 6) | (next & 0x3f);
    }
    require((n == 1 || value >= (n == 2 ? 0x800u : 0x10000u)) &&
                (value < 0xd800 || value > 0xdfff) && value <= 0x10ffff,
            "invalid UTF-8 scalar");
  }
  return {reinterpret_cast<const char *>(raw.data()), raw.size()};
}

// The file transport is one immutable, tightly packed arena in descriptor order.
// Alignment bytes belong to the transport only and never enter a slab digest.
Store::Store(Bytes descriptor, Bytes arena)
{
  Reader r{descriptor}, data{arena};
  require(r.u32() == 0x31475342 && r.u16() == 1 && r.u16() == 0, "expected BSG1 v1.0");
  required = r.u64();
  require(required == 0, "unsupported BSG1 required feature");
  revision = r.u64();
  const auto count = r.u32();
  require(count && r.u32() == 64 &&
              descriptor.size() == 128 + uint64_t(count) * 64,
          "invalid descriptor length");
  root = r.hash();
  const auto schema = r.hash();
  const auto registry = registry_hash();
  // The compact v1 producer fingerprints its layout + reduced socket vocabulary.
  // Require the corresponding graph fingerprint as well; never infer a dialect
  // from a socket that failed to resolve.
  // The light_falloff/ies_light vocabulary extends the pinned schema; the
  // previous fingerprint stays readable for existing snapshots.
  extended_registry = hex(schema) == "9a8ef3380e70643bb12dd43435820518a28d6d6770476feeac02a2a7f3349bd4" ||
      hex(schema) == "13505b81a9dacc0fb6c5aa8ba2f2480b111f99ff02afe3b054bc61d61ee837a8";
  compact_registry = extended_registry ||
      hex(schema) == "ad6a2330d40d50ae7cc03d1aed12ea804522791d3bf0f8983d04660e2a270e1f";
  require(compact_registry || schema == hash_parts("BSG1/3B/1", {registry}),
          "BSG1 schema mismatch");
  require(r.hash() == hash_parts("BSG1/table", {descriptor.first(96), descriptor.subspan(128)}),
          "BSG1 table digest mismatch");
  // Only queue large streams. Small metadata records are cheaper to hash
  // while the descriptor is hot. Both inputs stay immutable until the join.
  struct Pending {
    Hash hash;
    Bytes identity, payload;
  };
  std::vector<Pending> pending;
  Hash previous{};
  for (uint32_t i = 0; i < count; ++i) {
    const auto h = r.hash();
    require(h > previous, "duplicate or unsorted slab");
    previous = h;
    const auto identity = r.bytes.first(24);
    Entry e{};
    e.kind = r.u16();
    e.format = r.u16();
    e.stride = r.u32();
    e.count = r.u64();
    const auto size = r.u64();
    require(!r.u64() && e.stride && size % e.stride == 0 && size / e.stride == e.count &&
                size <= data.bytes.size(),
            "invalid slab extent");
    e.payload = data.take(size);
    // CPU lease allocations are rounded independently, including empty slabs.
    // Also accept a tightly trimmed final allocation in a file transport.
    size_t padding = size ? (64 - size % 64) % 64 : 64;
    if (i + 1 < count || !data.bytes.empty())
      for (auto byte : data.take(padding))
        require(!byte, "nonzero alignment padding");
    if (size >= (1u << 20))
      pending.push_back({h, identity, e.payload});
    else
      require(hash_parts("BSG1/slab", {schema, identity, e.payload}) == h,
              "BSG1 slab digest mismatch");
    entries.emplace(h, e);
  }
  data.end();
  auto verify = [&](size_t i) {
    const auto &p = pending[i];
    require(hash_parts("BSG1/slab", {schema, p.identity, p.payload}) == p.hash,
            "BSG1 slab digest mismatch");
  };
  if (pending.size() > 1 && !std::getenv("BA_CYCLES_SERIAL"))
    tbb::parallel_for(size_t(0), pending.size(), verify);
  else
    for (size_t i = 0; i < pending.size(); ++i)
      verify(i);
}

Reader Store::get(const Hash &h, uint16_t kind, uint16_t format, uint32_t stride)
{
  auto it = entries.find(h);
  require(it != entries.end(), "missing slab");
  auto &e = it->second;
  require(e.kind == kind && e.format == format && e.stride == stride, "incompatible slab layout");
  visited.push_back(h);
  e.used = true;
  return {e.payload};
}

Reader Store::stream(const Hash &h, uint16_t format, size_t count)
{
  static constexpr uint32_t strides[]{0, 1, 2, 4, 4, 4, 8, 12, 16, 12, 48};
  require(format && format < std::size(strides), "invalid stream format");
  auto r = get(h, 13, format, strides[format]);
  require(r.bytes.size() / strides[format] == count, "stream count mismatch");
  return r;
}

void Store::finish() const
{
  for (const auto &[_, entry] : entries)
    require(entry.used, "unreachable BSG1 slab");
}
} // namespace ba
