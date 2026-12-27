#include "../bsg_reader.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

#ifndef _WIN32
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace fs = std::filesystem;

static void write_file(const fs::path &p, const std::vector<uint8_t> &data)
{
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  assert(bool(out));
  if (!data.empty())
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
  out.flush();
  assert(bool(out));
}

int main()
{
  const fs::path dir = fs::temp_directory_path() / "ba-mapped-arena-test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);

  // 1. Empty file maps cleanly without error or allocation.
  const fs::path empty_path = dir / "empty.bin";
  write_file(empty_path, {});
  {
    auto empty = ba::MappedArena::open(empty_path.string());
    assert(empty.empty());
    assert(empty.size() == 0);
    assert(empty.bytes().empty());
    empty.release_pages();
  }

  // 2. Non-empty file (4 MiB) maps read-only, survives unlink, and re-faults
  //    identically after release_pages() (MADV_DONTNEED).
  const size_t big_size = 4u << 20;
  std::vector<uint8_t> big(big_size);
  for (size_t i = 0; i < big_size; ++i)
    big[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
  const fs::path big_path = dir / "big.bin";
  write_file(big_path, big);

#ifndef _WIN32
  // Also verify fd:<n> syntax.
  {
    int fd = ::open(big_path.c_str(), O_RDONLY | O_CLOEXEC);
    assert(fd >= 0);
    auto by_fd = ba::MappedArena::open("fd:" + std::to_string(fd));
    ::close(fd);
    assert(by_fd.size() == big_size);
    assert(std::memcmp(by_fd.data(), big.data(), big_size) == 0);
  }
#endif

  auto big_owner = std::make_shared<const ba::MappedArena>(ba::MappedArena::open(big_path.string()));
  std::weak_ptr<const ba::MappedArena> big_weak = big_owner;
  fs::remove(big_path, ec);
  assert(big_owner->size() == big_size);
  big_owner->release_pages();
  assert(std::memcmp(big_owner->data(), big.data(), big_size) == 0);

  // 3. ResidentCache compaction: a single 100-byte slab + 13-byte slab + 0-byte
  //    slab surviving out of a 4 MiB arena must repack into a compact 64-byte-
  //    aligned mapping and immediately release (unmap) the 4 MiB arena.
  ba::Store::ResidentCache cache;
  ba::Hash h1{}, h2{}, h3{};
  h1[0] = 1;
  h2[0] = 2;
  h3[0] = 3;
  const size_t off1 = 1024;
  const size_t len1 = 100;
  const size_t off2 = (3u << 20) + 64;
  const size_t len2 = 13;
  cache.emplace(h1, ba::Store::ResidentSlab{13, 1, 1, len1, off1, len1, big_owner});
  cache.emplace(h2, ba::Store::ResidentSlab{13, 1, 1, len2, off2, len2, big_owner});
  cache.emplace(h3, ba::Store::ResidentSlab{13, 1, 1, 0, 0, 0, big_owner});
  big_owner.reset();
  assert(!big_weak.expired());

  ba::Store::compact_resident(cache, dir.string());
  assert(big_weak.expired() && "stale 4 MiB arena must be unmapped after compaction");

  ba::Store::release_resident_pages(cache);
  const auto &s1 = cache.at(h1);
  const auto &s2 = cache.at(h2);
  const auto &s3 = cache.at(h3);
  assert(s1.owner && s1.owner->size() <= 256);
  assert(s1.offset % 64 == 0);
  assert(s2.offset % 64 == 0);
  assert(std::memcmp(s1.owner->data() + s1.offset, big.data() + off1, len1) == 0);
  assert(std::memcmp(s2.owner->data() + s2.offset, big.data() + off2, len2) == 0);
  assert(s3.size == 0);

  // 4. Move semantics transfer ownership without double-unmap.
  const fs::path small_path = dir / "small.bin";
  std::vector<uint8_t> small = {1, 2, 3, 4, 5};
  write_file(small_path, small);
  ba::MappedArena a = ba::MappedArena::open(small_path.string());
  ba::MappedArena b = std::move(a);
  assert(a.empty() && b.size() == 5 && b.data()[4] == 5);
  ba::MappedArena c;
  c = std::move(b);
  assert(b.empty() && c.size() == 5 && c.data()[0] == 1);

  // 5. Mostly-live (>50%) arena with >= 1 MiB of dead previous-frame deforming
  //    slab bytes (3 MiB static live + 1 MiB dead = 75% live) must compact and
  //    unmap immediately instead of waiting for <50% live across a sequence.
  {
    const fs::path mixed_path = dir / "mixed.bin";
    write_file(mixed_path, big); // 4 MiB
    auto mixed = std::make_shared<const ba::MappedArena>(ba::MappedArena::open(mixed_path.string()));
    std::weak_ptr<const ba::MappedArena> mixed_weak = mixed;
    fs::remove(mixed_path, ec);
    ba::Store::ResidentCache seq_cache;
    ba::Hash hs{};
    hs[0] = 0x51;
    const size_t static_len = 3u << 20; // 75% live, 1 MiB dead
    seq_cache.emplace(hs, ba::Store::ResidentSlab{13, 1, 1, static_len, 0, static_len, mixed});
    mixed.reset();
    assert(!mixed_weak.expired());
    ba::Store::compact_resident(seq_cache, dir.string());
    assert(mixed_weak.expired() && "75%-live arena with 1 MiB dead must be compacted immediately");
    const auto &kept = seq_cache.at(hs);
    assert(kept.owner && kept.owner->size() == static_len);
    assert(std::memcmp(kept.owner->data() + kept.offset, big.data(), static_len) == 0);
  }

  // 6. Multi-frame accumulated dead bytes: 4 arenas each 600 KiB (320 KiB live
  //    = 53% live, 280 KiB dead; total dead = 1120 KiB >= 1 MiB) must all be
  //    compacted into one tightly packed mapping and unmapped immediately.
  {
    ba::Store::ResidentCache acc_cache;
    std::vector<std::weak_ptr<const ba::MappedArena>> weaks;
    const size_t arena_sz = 600u * 1024u;
    const size_t live_sz = 320u * 1024u;
    for (uint8_t f = 0; f < 4; ++f) {
      std::vector<uint8_t> buf(arena_sz, static_cast<uint8_t>(0xA0 + f));
      const fs::path fp = dir / ("frame-" + std::to_string(f) + ".bin");
      write_file(fp, buf);
      auto owner = std::make_shared<const ba::MappedArena>(ba::MappedArena::open(fp.string()));
      weaks.push_back(owner);
      fs::remove(fp, ec);
      ba::Hash hf{};
      hf[0] = static_cast<uint8_t>(0x80 + f);
      acc_cache.emplace(hf, ba::Store::ResidentSlab{13, 1, 1, live_sz, 0, live_sz, owner});
    }
    ba::Store::compact_resident(acc_cache, dir.string());
    for (const auto &w : weaks)
      assert(w.expired() && "accumulated dead arenas must be unmapped");
    for (uint8_t f = 0; f < 4; ++f) {
      ba::Hash hf{};
      hf[0] = static_cast<uint8_t>(0x80 + f);
      const auto &s = acc_cache.at(hf);
      assert(s.owner && s.owner->size() == 4 * live_sz);
      assert(s.owner->data()[s.offset] == static_cast<uint8_t>(0xA0 + f));
    }
  }

  cache.clear();
  fs::remove_all(dir, ec);
  std::cout << "mapped_arena: ok\n";
  return 0;
}