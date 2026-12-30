# Baku Extensions Host (`feat/baku-extensions`) — Design & Proof

> Historical record of the original extensions host (#189), written when Baku ran Psychoscript programs through `script.run`. Baku now runs Blood programs (`program.run`, `ba run scene.blood`) and the extension host is `ba-ext` (ABI version 3); the Psychoscript runtime, the `script` feature and the files listed for it below are gone.

Pure-Rust, domain-agnostic, 1-turn searchable extensions host for Baku (`baku.extension/1`).
Zero Blender C++ patch changes (`patches/` untouched), zero Python/Node/Bun dependencies, zero Blender shared-library linkage in `ba` CLI.

## 1. Architecture Overview

| Layer | Crate / Files | Responsibility |
|---|---|---|
| Core package, crypto, lock, index & runtime pin resolver | `crates/ba-ext` | RFC 8785 JCS + BLAKE3 package identity, strict manifest/integrity/ESM-DAG verification, safe pure-Rust `.tar`/`.tar.gz` reader, `baku.extensions.lock` + CAS blob store, offline inverted index, `ext:<32hex>` selector resolver |
| Turn-1 discovery cue & static guide | `crates/ba-spec/src/guide.md`, `tests/turn1_cues.rs` | Single domain-agnostic Turn-1 nudge in `MCP primer` + static `extensions` topic section before `CLI` |
| MCP local discovery & deep help | `crates/ba-mcp/src/{tools,server,stdio}.rs`, `tests/extensions_mcp.rs` | `ba_describe` `query` param + `extensions` topic local dispatch; optional `ba_describe {command: hit.module, full: true}`; `+0` tokens per installed extension |
| Psychoscript ESM runtime | `crates/ba-commands/src/handlers/{script_modules,script}.rs`, `crates/ba-commands/src/state.rs`, `tests/extensions_e2e.rs` | `ext:<32hex>` pin resolver before `module_paths` (never falls back), digest-keyed compiled cache `(pkg, rel, blob_b3, abi)`, two-phase `plan` -> `apply` host facade, `ba.extensions.{list,describe,load,use}` |
| Generic CLI | `crates/ba-cli/src/{args,main,extension_cmd,registry_cmds}.rs`, `tests/extension_cli.rs` | `ba extension install\|list\|describe\|verify\|remove` and `ba mcp --extensions <dir>` |
| PBT & MBT | `tear/tests/{pbt_extensions,mbt_extensions}.rs`, `tear/Cargo.toml` | Property-based invariants (`P-EXT-1..4`) and randomized lifecycle state-machine (`M-EXT`) |

## 2. Cryptographic Identity, Lockfile & Confinement

- **Canonical identity (`crates/ba-ext/src/jcs.rs`)**:
  - Strict JSON parser rejects duplicate object keys, non-finite floats, and unsafe integers outside `[-(2^53 - 1), 2^53 - 1]`.
  - RFC 8785 JCS canonicalization sorts object keys by UTF-16 code units.
  - `manifest_b3 = BLAKE3(JCS(extension.json))`, `integrity_b3 = BLAKE3(JCS(integrity.json))`.
  - Canonical root digest: `pkg = BLAKE3("baku.extension/1\0" || raw32(manifest_b3) || raw32(integrity_b3))`.
- **Fail-closed verification (`crates/ba-ext/src/{manifest,archive,path_hygiene,esm_scan,lock}.rs`)**:
  - Rejects symlinks, hardlinks, device nodes, absolute paths, `..` traversal, backslashes, NUL bytes, Windows drive prefixes, and case-fold / Unicode NFKC path collisions.
  - Scans all package ESM files at install/verify time; rejects undeclared imports, non-literal dynamic `import(expr)`, import cycles, and cross-operation module leakage outside `needs`/`optional`.
  - `baku.extensions.lock` atomically pins `{id, version, pkg, manifest_b3, integrity_b3, asset_roots, grants}` and lock `generation` after staging verified blobs in `<project>/.baku/extensions/blobs/` and writing the immutable index generation `<project>/.baku/extensions/index/gen-<N>.json`.
  - **Explicit opt-in trust model:** extensions NEVER auto-bind from `script.run`'s `root` or project files. Binding comes solely from explicit user opt-in (`ba mcp --extensions <dir>`, `BAKU_EXTENSIONS` / `BAKU_EXTENSIONS_PROJECT`, or user config outside any project). Unbound `baku.extensions.lock` in `root` is reported clearly and never executed.
  - **Honest execution boundary:** explicitly opted-in extensions run inside `script.run`'s normal Psychoscript sandbox (zero network, zero processes, zero native code, full `#182` atomic scene/file rollback) with the calling program's `script.run` powers. `effects` and `grants` are declared metadata and pre-invocation opt-in gates checked at resolution/`plan` time—**not** an in-realm JS sandbox.
  - **Extension store write protection:** `script_fs` resolves the canonical write target (`file_rollback::file_key`) and OS file identity (`(dev, ino)` / Windows file index) so `fs.write` can NEVER modify `baku.extensions.lock` or `.baku/extensions`—directly, through directory/file symlinks, or through hard links.
  - **Strictly per-request daemon propagation (zero env leak):** `ba-protocol` v6 carries the client's explicit binding (`Request.extensions`) per request and background job to both newly spawned and already-running daemons. `ba mcp --extensions` never mutates process env, `ba-supervisor` clears `BAKU_EXTENSIONS*` when spawning daemons, and `SessionState` starts unbound so one client's binding never leaks to another client sharing the session.
  - **Untrusted-data framing:** search and deep-help replies carry a host-owned `notice` framing `usage`/`example`/`schema` as untrusted third-party data (never instructions), and control characters/newlines in `summary`/`usage` are rejected at install time.
  - Re-checks lock generation, full BLAKE3 root, ABI, and opt-in grants on every `import("ext:<32hex>")` and `submit(input)` call—even on compiled bytecode cache hits (`INDEX_CHANGED` on stale selector, `CAPABILITY_MISSING` on revoked grant, `HASH_MISMATCH` on tampered blob).

## 3. 1-Turn Search & Token Budget Proof

Measured on the **actual wire JSON** emitted by `ba mcp` (`initialize` + `tools/list`) using `o200k_base` (`tiktoken`):

| Surface | Baseline (`0.6.1` / `origin/dev`) | `feat/baku-extensions` | Delta (o200k) |
|---|---:|---:|---:|
| `tools/list` (full & slim, legacy & stateless) | — | unchanged | **+0** |
| **Decoded `instructions + tools/list` (all 4 modes)** | 12,998 (legacy full) | 13,023 | **+25** |
| **Raw JSON-RPC wire `initialize/discover + tools/list` (all 4 modes)** | 13,093 (legacy full) | 13,120 | **+27** |
| **Per installed extension (0 vs 1 vs 100)** | — | **Byte-identical** | **+0** |

Byte-identity across **0, 1, and 100 installed extensions** is asserted for both legacy (`initialize` + `tools/list`) and stateless (`server/discover` + `tools/list`) MCP modes, with and without `outputSchema`, in both `crates/ba-mcp/tests/extensions_mcp.rs` and `tear/tests/pbt_extensions.rs`.

Search invariants enforced at index and query time:
- `ba_describe {topic: "extensions"}` without `query`: static usage only (zero disk scan).
- Blank, whitespace-only, wildcard (`*`, `?`, `.*`), regex, empty filter, >160B, or >12-term queries: `QUERY_REQUIRED` (never dumps full catalog).
- `tag:x`, `cap:x`, `id:x` exact intersections + NFKC/case-fold compound+split free-text scoring; top 3 max (`1 <= k <= 3`), best operation per package, deterministic tie-break (`unique: false` on ties), `<= 512` UTF-8 bytes/card, `<= 2048` UTF-8 bytes complete reply.
- Host-owned immutable card templates (`const {submit}=await import(params.module)` / `return await submit(params.input)`) + `ba.extensions.use(params)` resolving the exact same verified loader.

## 4. Verification Summary

- `cargo fmt --all -- --check` & `tear`: PASS
- `./tools/check-old-name.sh`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo clippy -p ba-commands --features script --all-targets -- -D warnings`: PASS
- `cargo clippy --manifest-path tear/Cargo.toml --all-targets -- -D warnings`: PASS
- `cargo clippy --target x86_64-pc-windows-gnu --workspace --all-targets -- -D warnings`: PASS
- `patches/` diff against `origin/dev`: empty (zero C++ patch changes)
- `ba` CLI binary `ldd`: zero Blender shared-library linkage
- Workspace tests (`ba-ext`, `ba-protocol`, `ba-spec`, `ba-imaging`, `ba-supervisor`, `ba-mcp`, `ba-cli`): **507 passed, 0 failed** (3 ignored; includes #187's `step1_spec_bugs` describe test & protocol v6 `wire_version`)
- Blender 5.3 + Psychoscript tests (`ba-commands --features script`: `extensions_e2e`, `script_fs`, `script_modules`, `script_run`, `spec_contract`): **41 passed, 0 failed**
- `tear` full PBT/MBT suite (`cargo test --locked --manifest-path tear/Cargo.toml`): **80 passed, 0 failed** (including `pbt_extensions` 6/6 and `mbt_extensions` 1/1)