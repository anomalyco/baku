# `ba-scene-graph`

A library-only evaluated scene snapshot. No daemon, renderer, document undo
journal, device handles or Blender ABI. `Scene::build` produces revision zero;
use `SceneStore` for live editing, `Snapshot::descriptor` and `Snapshot::slabs`
for transport. **Never use an evaluated snapshot to reconstruct the authoring
document.** IDs are nonzero stable bytes, not names or addresses.

## Compatibility

`wire::SCHEMA` pins the v1 record field lists and shader registry. All scalars
are little-endian, all counts and lengths are logical, and every `H` is 32
bytes. Strings are UTF-8; a name points at a one-element string table.
Descriptors are exactly `128 + n*64` bytes:

```
BSG1  major:u16=1 minor:u16=0 required:u64=0 revision:u64 n:u32 stride:u32=64
root:H schema:H table_hash:H
repeat n (strict hash order):
  hash:H kind:u16 format:u16 stride:u32 count:u64 byte_len:u64 reserved:u64=0
```

* `table_hash = BLAKE3("BSG1/table" || descriptor[..96] || descriptor[128..])`
* `hash = BLAKE3("BSG1/slab" || schema || entry[32..56] || payload)`
* Kinds 1–17: root, directory, entity, mesh, attributes, shader, camera, light,
  world, render, assets, motion, raw, strings, provenance, color, page directory.
  Records use format 1, stride 1 except directories (48) and attributes (80).
  Raw formats 1–10: u8, u16, u32, i32, f32, f32×2, f32×3, f32×4, u32×3, f32×12.
* `src/types.rs` lists the exact field order. `Id` is 16 bytes. `Affine` is 12
  floats, world-space rows, column vectors, Z up, metres. Parents are editing
  references only. `PageDirectory` holds 256 hashes, indexed by the first ID
  byte. Directories and the asset index contain sorted `(Id,H)` pairs; asset
  contents and packed material IDs use raw u8. Provenance is a u32 length and
  UTF-8. A zero color digest means no external OCIO configuration was supplied.
* Motion mode 1 stores transform samples; 2 stores packed position-stream hashes.
  Times are seconds, strictly increasing with explicit zero. This static mesh
  profile declines nonzero author topology, unknown capabilities, option blocks
  and unsupported semantics. Shader inputs are validated against the pinned
  subset; no file paths are opened. Validation does not imply render parity.

## Lifetime and cost

`Snapshot` owns persistent immutable indices. Descriptor materialization, initial
validation and full arena export are explicit linear operations, separate from
the edit path. A transform edit rewrites an entity, one **whole** page, the
8 KiB page directory and a root. Cost depends on page occupancy (distribute
IDs across first bytes) and persistent index paths. A reference-changing
transaction additionally checks graph reachability and drops detached resources.

A subscriber reads committed deltas by cursor; no per-reader queue in a writer.
Undo history retains logical roots for time travel. OS mappings are separate:
`Epoch::lease` packs the immutable payloads, and `LeaseGuard::map` validates
once. `Epoch::publish` atomically swaps a process-local handle. Each reader
keeps an `Arc<ReadLease>` until its last access. Send the lease descriptor,
BSG1 descriptor and a read capability over a private authenticated transport.
The supervisor owns a `LeaseGuard` until completion or confirmed child exit;
`track`/`reap` handle one-shot children. Never release on timeout or while a
device could still access the region. Across trust boundaries copy into
private immutable backing before mapping; RO permissions alone cannot revoke
another process's writable aliases.
