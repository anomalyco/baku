#include "bsg_reader.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <tbb/parallel_for.h>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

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
  for (auto &v : m)
    v = f32();
  const float det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
                    m[2] * (m[4] * m[9] - m[5] * m[8]);
  require(std::isfinite(det), "singular transform");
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

MappedArena::~MappedArena()
{
  if (data_ && size_) {
#ifdef _WIN32
    UnmapViewOfFile(data_);
#else
    munmap(const_cast<uint8_t *>(data_), size_);
#endif
  }
}

MappedArena::MappedArena(MappedArena &&other) noexcept : data_(other.data_), size_(other.size_)
{
  other.data_ = nullptr;
  other.size_ = 0;
}

MappedArena &MappedArena::operator=(MappedArena &&other) noexcept
{
  if (this != &other) {
    if (data_ && size_) {
#ifdef _WIN32
      UnmapViewOfFile(data_);
#else
      munmap(const_cast<uint8_t *>(data_), size_);
#endif
    }
    data_ = other.data_;
    size_ = other.size_;
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

MappedArena MappedArena::open(const std::string &path)
{
#ifdef _WIN32
  const std::wstring wide = std::filesystem::path(path).wstring();
  HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  require(file != INVALID_HANDLE_VALUE, "cannot open arena input");
  struct CloseHandleGuard {
    HANDLE h;
    ~CloseHandleGuard()
    {
      if (h && h != INVALID_HANDLE_VALUE)
        CloseHandle(h);
    }
  } file_guard{file};
  LARGE_INTEGER file_size{};
  require(GetFileSizeEx(file, &file_size) && file_size.QuadPart >= 0 &&
              uint64_t(file_size.QuadPart) <= std::numeric_limits<size_t>::max(),
          "invalid arena file size");
  const size_t size = static_cast<size_t>(file_size.QuadPart);
  if (size == 0)
    return {};
  HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  require(mapping != nullptr, "cannot create arena file mapping");
  CloseHandleGuard map_guard{mapping};
  const void *view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
  require(view != nullptr, "cannot map arena input");
  return MappedArena{static_cast<const uint8_t *>(view), size};
#else
  int fd = -1;
  if (path.starts_with("fd:")) {
    auto end = path.data() + path.size();
    auto parsed = std::from_chars(path.data() + 3, end, fd);
    require(parsed.ec == std::errc{} && parsed.ptr == end && fd >= 0, "invalid file descriptor");
    fd = dup(fd);
  } else {
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  }
  require(fd >= 0, "cannot open arena input");
  struct Close {
    int fd;
    ~Close() { close(fd); }
  } guard{fd};
  struct stat st{};
  require(!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
              uint64_t(st.st_size) <= std::numeric_limits<size_t>::max(),
          "invalid arena file size or type");
  const size_t size = static_cast<size_t>(st.st_size);
  if (size == 0)
    return {};
  void *ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  require(ptr != MAP_FAILED, "cannot mmap arena input");
  return MappedArena{static_cast<const uint8_t *>(ptr), size};
#endif
}

void MappedArena::release_pages() const noexcept
{
#ifndef _WIN32
  if (data_ && size_)
    (void)madvise(const_cast<uint8_t *>(data_), size_, MADV_DONTNEED);
#endif
}

void Store::release_resident_pages(const ResidentCache &resident) noexcept
{
  std::set<const MappedArena *> seen;
  for (const auto &[_, slab] : resident) {
    if (slab.owner && seen.insert(slab.owner.get()).second)
      slab.owner->release_pages();
  }
}

void Store::compact_resident(ResidentCache &resident, const std::string &scratch_dir)
{
  if (resident.empty() || scratch_dir.empty())
    return;
  constexpr size_t kPageBytes = 4096;
  constexpr size_t kDeadReclaimBytes = 1u << 20;
  std::map<const MappedArena *, std::pair<size_t, size_t>> live_bytes;
  for (const auto &[_, slab] : resident) {
    if (slab.owner) {
      auto &[raw_live, aligned_live] = live_bytes[slab.owner.get()];
      raw_live += slab.size;
      aligned_live += slab.size ? ((slab.size + 63) & ~size_t(63)) : 64;
    }
  }
  size_t total_dead = 0;
  for (const auto &[owner, counts] : live_bytes) {
    if (owner->size() > kPageBytes) {
      const size_t aligned = std::min(counts.second, owner->size());
      const size_t dead = owner->size() - aligned;
      if (dead > kPageBytes)
        total_dead += dead;
    }
  }
  const bool reclaim_all_dead = total_dead >= kDeadReclaimBytes;
  std::set<const MappedArena *> stale;
  size_t total_repack = 0;
  for (const auto &[owner, counts] : live_bytes) {
    if (owner->size() <= kPageBytes)
      continue;
    const size_t aligned = std::min(counts.second, owner->size());
    const size_t dead = owner->size() - aligned;
    if (dead > kPageBytes &&
        (aligned < owner->size() / 2 || dead >= kDeadReclaimBytes || reclaim_all_dead)) {
      stale.insert(owner);
      total_repack += counts.first;
    }
  }
  if (stale.empty())
    return;
  if (total_repack == 0) {
    auto empty_owner = std::make_shared<const MappedArena>();
    for (auto &[_, slab] : resident) {
      if (slab.owner && stale.contains(slab.owner.get())) {
        slab.offset = 0;
        slab.owner = empty_owner;
      }
    }
    return;
  }
  static std::atomic<uint64_t> seq{0};
  const auto tmp =
      std::filesystem::path(scratch_dir) / ("resident-" + std::to_string(++seq) + ".bin");
  std::vector<std::pair<ResidentSlab *, size_t>> relocations;
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out)
      return;
    size_t cursor = 0;
    for (auto &[_, slab] : resident) {
      if (!slab.owner || !stale.contains(slab.owner.get()))
        continue;
      relocations.emplace_back(&slab, cursor);
      if (slab.size) {
        out.write(reinterpret_cast<const char *>(slab.owner->data() + slab.offset),
                  static_cast<std::streamsize>(slab.size));
        cursor += slab.size;
        const size_t pad = (64 - (cursor % 64)) % 64;
        if (pad) {
          static constexpr char zeros[64]{};
          out.write(zeros, static_cast<std::streamsize>(pad));
          cursor += pad;
        }
      }
    }
    out.flush();
    if (!out) {
      std::error_code ec;
      std::filesystem::remove(tmp, ec);
      return;
    }
  }
  auto compacted = std::make_shared<const MappedArena>(MappedArena::open(tmp.string()));
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  for (auto [slab, new_offset] : relocations) {
    slab->offset = new_offset;
    slab->owner = compacted;
  }
}

// The file transport is one immutable, tightly packed arena in descriptor order.
// Alignment bytes belong to the transport only and never enter a slab digest.
Store::Store(Bytes descriptor, Bytes arena)
{
  init(descriptor, arena, nullptr, nullptr, false);
}

Store::Store(Bytes descriptor, std::shared_ptr<const MappedArena> arena_owner,
             ResidentCache *resident, bool delta_arena)
{
  Bytes arena = arena_owner ? arena_owner->bytes() : Bytes{};
  init(descriptor, arena, std::move(arena_owner), resident, delta_arena);
}

void Store::init(Bytes descriptor, Bytes arena, std::shared_ptr<const MappedArena> arena_owner,
                 ResidentCache *resident, bool delta_arena)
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
  // Matches ba_scene_graph::wire::SCHEMA; shader.cpp checks the matching
  // ba_scene_graph::shader::REGISTRY digest.
  require(hex(schema) == "6e9887d3e7bf01514940c55d1ed7b753f9bb5712c0ae7d9b94b9d3810f93141d",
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
  ResidentCache next_resident;
  const uint8_t *arena_base = arena.data();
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
    require(!r.u64() && e.stride && size % e.stride == 0 && size / e.stride == e.count,
            "invalid slab extent");
    if (delta_arena && resident) {
      if (auto it = resident->find(h); it != resident->end()) {
        const auto &cached = it->second;
        require(cached.kind == e.kind && cached.format == e.format &&
                    cached.stride == e.stride && cached.count == e.count &&
                    cached.size == size && cached.owner &&
                    cached.offset <= cached.owner->size() &&
                    cached.size <= cached.owner->size() - cached.offset,
                "resident slab metadata mismatch");
        e.payload =
            cached.size ? Bytes{cached.owner->data() + cached.offset, cached.size} : Bytes{};
        next_resident.emplace(h, cached);
        entries.emplace(h, e);
        continue;
      }
    }
    require(size <= data.bytes.size(), "invalid slab extent");
    e.payload = data.take(size);
    // CPU lease allocations are rounded independently, including empty slabs.
    // Also accept a tightly trimmed final allocation in a file transport.
    size_t padding = size ? (64 - size % 64) % 64 : 64;
    if (!data.bytes.empty()) {
      require(padding <= data.bytes.size(), "truncated slab padding");
      for (auto byte : data.take(padding))
        require(!byte, "nonzero alignment padding");
    }
    if (size >= (1u << 20))
      pending.push_back({h, identity, e.payload});
    else
      require(hash_parts("BSG1/slab", {schema, identity, e.payload}) == h,
              "BSG1 slab digest mismatch");
    if (resident && arena_owner) {
      const size_t offset = size ? static_cast<size_t>(e.payload.data() - arena_base) : 0;
      next_resident.emplace(
          h, ResidentSlab{e.kind, e.format, e.stride, e.count, offset, size_t(size), arena_owner});
    }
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
  if (resident && arena_owner)
    *resident = std::move(next_resident);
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
