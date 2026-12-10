# Platforms: building and running blender-agent beyond Linux

Status: **plan**. Linux x86_64 with an NVIDIA GPU is the only platform built and measured
today. This page lists what it takes to build and run blender-agent with the in-process
Blender library on macOS (Apple silicon) and Windows, step by step, with an effort
estimate per step. Effort assumes one engineer who knows the code base: S = under a day,
M = 1-3 days, L = about a week, XL = more than a week or open-ended.

Target machines: `mac-mini`, `macbook-m4`, `macbook-m5` (Apple silicon, Metal) and
`windows` (x86_64).

## What is already portable

The Rust side keeps platform differences in two modules, so most code is shared:

| Concern | Where | Linux | macOS | Windows |
| --- | --- | --- | --- | --- |
| Client/daemon transport | `ba_protocol::transport` | Unix socket | Unix socket | loopback TCP + endpoint file (named pipes planned) |
| Runtime folder (records, life locks, sockets, logs) | `ba_protocol::platform::runtime_dir` | `~/.blender-agent` | `~/.blender-agent` | `%USERPROFILE%\.blender-agent` |
| Scratch (snapshots, mesh buffers, renders) | `ba_protocol::platform::scratch_dir` | `<runtime folder>/scratch` | `<runtime folder>/scratch` | `<runtime folder>\scratch` |
| Config file | `ba_protocol::platform::config_dir` | `$XDG_CONFIG_HOME` or `~/.config` | `~/.config/blender-agent` | `%APPDATA%\blender-agent` |
| Owner-only files | `platform::OwnerOnly` | mode 0600 | mode 0600 | profile ACL (default) |
| NVIDIA driver detection | `platform::nvidia_driver_present` | `/proc/driver/nvidia/version` | never | `nvapi64.dll` in System32 |
| NVIDIA-only env (`__GL_SHADER_DISK_CACHE_SIZE`) | `ba-daemon` | only with NVIDIA driver | never | only with NVIDIA driver |
| GPU memory probe (pool VRAM guard) | `ba_supervisor::vram::GpuMemoryBackend` | nvidia-smi or none | none (`VRAM_UNKNOWN`) | nvidia-smi or none |
| Cycles device | `cycles_device: AUTO` (default) | OPTIX > CUDA > HIP > ONEAPI > CPU | METAL > CPU | OPTIX > CUDA > HIP > ONEAPI > CPU |
| Library name / search path | `blender-sys` | `libblender_agent.so`, rpath | `libblender_agent.dylib`, rpath | `blender_agent.dll`, no rpath (PATH / next to exe) |

Every location can be overridden: `BLENDER_AGENT_RUNTIME_DIR`,
`BLENDER_AGENT_CONFIG`, `BLENDER_AGENT_LIB_DIR`, `BLENDER_AGENT_GPU_MEMORY_PROBE`.

`ba-protocol` already builds and passes clippy for `x86_64-pc-windows-gnu`
(`cargo clippy -p ba-protocol --target x86_64-pc-windows-gnu`).

## Known Linux-only code (to port)

| Code | Linux-only part | macOS | Windows |
| --- | --- | --- | --- |
| `ba-supervisor/src/liveness.rs`, `process.rs` | `flock`, `pthread_atfork`; signal by `pidfd_open`/`pidfd_send_signal` | works; signals with `kill` right after the lock check | `LockFileEx`; `OpenProcess`/`TerminateProcess` |
| `ba-supervisor/src/gpu_slot.rs` (GPU slots) | `flock` on `<prefix>-<n>.lock`, default prefix `~/.blender-agent/gpu-slot` | works (POSIX) | `File::try_lock` (`LockFileEx`) path is compiled in; default prefix needs a Windows location |
| `ba-supervisor/src/session.rs` | `pre_exec` + `setsid`, socket chmod | works | `CREATE_NEW_PROCESS_GROUP`/`DETACHED_PROCESS`; Job Object so workers die with the owner |
| `ba-supervisor/src/paths.rs` | `statfs` `f_type` (network filesystem report) | `statfs` `f_fstypename`; `sun_path` is 104 bytes, `MAX_SOCKET_PATH_BYTES` is 100 | no Unix sockets |
| `ba-daemon` socket chmod | `PermissionsExt` | works | ACLs |
| `ba-mcp/src/client.rs` | `OsStrExt` on paths | works | `OsStr::to_string_lossy` or `encode_wide` |
| `ba-commands/src/handlers/render_console.rs` | `memfd_create` + `dup2` on fds 1/2 to capture Blender's console | needs a temp file instead of memfd | CRT `_dup`/`_dup2` on a temp file (Blender's CLOG writes through the CRT) |
| Shim `ba_init` (`source/creator/ba_shim.cc`) | sets `XDG_CACHE_HOME`, `OPTIX_CACHE_PATH`, `CUDA_CACHE_PATH` from `HOME`; resource discovery for the Linux install layout | Metal caches are OS-managed; resources live in the bundle-like layout | `%LOCALAPPDATA%`; DLL-relative resources |
| `patches/blender-5.3-ba-lib.patch` CMake | install rules only under `if(UNIX AND NOT APPLE)`; `INSTALL_RPATH "$ORIGIN:$ORIGIN/lib"` | `@loader_path` rpath, APPLE install branch | `.dll` + import `.lib`, `BA_API` must be `__declspec(dllexport)` |
| `tools/build-blender.sh` | Linux libs, lld, CUDA/OptiX flags | macOS variant | `build-blender.ps1` / `make.bat` variant |
| Test harnesses (`tear`, stub daemons, `~/work/gpu-slot.sh`) | `flock`, `nvidia-smi`; `rs16_cli`'s stub uses Linux syscall numbers | partial | rewrite needed |

## macOS (Apple silicon, Metal)

1. **Blender library build** (L). Blender builds natively on macOS arm64 with its
   precompiled `lib/macos_arm64` (`make update`). The lib target in our patch mirrors
   `WITH_PYTHON_MODULE`, which Blender already supports on macOS (it builds `bpy.so` there),
   so the CMake changes are: `OUTPUT_NAME blender_agent` as a `.dylib`,
   `INSTALL_RPATH "@loader_path;@loader_path/lib"`, an APPLE install branch that copies the
   Python runtime, datafiles and `ba_shim.h` next to the dylib, and the shim's
   resource discovery for that layout. Flags: `WITH_METAL_BACKEND=ON` (default on macOS),
   `WITH_VULKAN_BACKEND=OFF`, `WITH_CYCLES_DEVICE_METAL=ON`, CUDA/OptiX/HIP/oneAPI off.
   Code signing: an ad-hoc signature is enough for local use; the dylib and the
   `ba-daemon` binary must be signed with matching team IDs if hardened runtime is on.
2. **Headless GPU context** (M, highest risk; spike first). `WITH_HEADLESS` builds
   `GHOST_SystemHeadless`, which on Linux gets its context from Vulkan/EGL. On macOS a Metal
   context must come from `GHOST_SystemCocoa`/`GHOST_ContextMTL` without a window, as
   `blender -b` does in a normal macOS build. Plan: build without `WITH_HEADLESS` (keep
   Cocoa), run `ba_init` in background mode, and verify that EEVEE and Workbench render
   offscreen from the daemon's main thread, also from a launchd/ssh session without a
   logged-in GUI session. The daemon's single-main-thread actor already matches AppKit's
   main-thread rule.
3. **Cycles** (S). `METAL` is accepted by `render.configure` / `config.set`, and `AUTO`
   picks it. Check MetalRT on M3+ (`use_metalrt` preference) and kernel compile times
   (first render compiles Metal kernels; the shared cache dir matters less because the
   OS caches Metal pipelines). Cycles' `kernel_optimization_level` preference is read
   only by the Metal device; ba leaves it at Blender's default (`FULL`), as stock does.
4. **Rust portability** (M). The transport (Unix sockets) and process code are POSIX and
   should compile. Port `render_console.rs` from `memfd_create` to an unlinked temp file.
   Verify
   that `ba` links only `libSystem` (`otool -L`) and keeps sub-millisecond
   `ba --version`.
5. **GPU memory probe** (S-M, optional). Apple silicon has unified memory; a Metal
   backend for `GpuMemoryBackend` can read `MTLDevice.recommendedMaxWorkingSetSize` and
   `currentAllocatedSize` (per process) through a tiny Objective-C or `objc2` helper in
   the daemon (not the CLI). Until then pools report `VRAM_UNKNOWN` and `max_workers`
   is the only limit.
6. **Tests and benchmarks** (M). Workspace tests are platform-neutral except the
   stub daemon in `rs16_cli` (Linux syscall numbers) and Linux-only GPU checks (`/dev/nvidia*`,
   `nvidia-smi`) in `gpu_free_render`; gate those with `cfg(target_os = "linux")`. Port
   `tear/run.sh` (uses `flock` and `nvidia-smi` through `gpu-slot.sh`).

Rough total for a working macOS build with Metal EEVEE and Cycles: 2-3 weeks, dominated
by steps 1-2.

## Windows (x86_64)

1. **Blender library build** (L-XL). MSVC 2022 with Blender's precompiled
   `lib/windows_x64` (`make.bat update`, then CMake/Ninja or the VS generator).
   `WITH_PYTHON_MODULE` is supported on Windows (`bpy.pyd`), so the lib target follows it:
   build `blender_agent.dll` plus its import library `blender_agent.lib`, define
   `BA_API` as `__declspec(dllexport)` when building the DLL, install the Python runtime,
   datafiles and Blender's dependency DLLs (TBB, OpenImageIO, USD, ...) next to it.
   `blender-sys` already picks `blender_agent.dll` and skips rpath; `ba-daemon.exe` must
   find the DLLs: either install them next to the exe or call `SetDefaultDllDirectories`
   / `AddDllDirectory` with `BLENDER_AGENT_LIB_DIR` before the first Blender call (needs
   delay-loading the DLL, `/DELAYLOAD:blender_agent.dll`).
2. **GPU backend** (M). Blender's GPU module has OpenGL, Vulkan and Metal backends; there is
   no Direct3D backend, so "D3D" is not an option for EEVEE/Workbench. Use Vulkan
   (`WITH_VULKAN_BACKEND=ON`, the same headless path as Linux) with OpenGL as fallback.
   Verify a headless Vulkan context works from a service/ssh session (no interactive
   desktop): NVIDIA and AMD drivers allow it; Intel iGPU drivers may need a session.
   `__GL_SHADER_DISK_CACHE_SIZE` is only exported with an NVIDIA driver; on Windows the
   NVIDIA cache size is normally a driver-panel setting, so treat the variable as best-effort.
3. **Cycles** (M). CUDA/OptiX (NVIDIA; OptiX SDK headers at build time, as on Linux), HIP
   (AMD; HIP SDK), oneAPI (Intel Arc; oneAPI DPC++ toolchain). Enable the ones the
   `windows` machine's GPU needs; `AUTO` picks the first that has a device.
4. **Transport** (M). Today: loopback TCP with an endpoint file holding
   `tcp 127.0.0.1:<port>`. Loopback ports are open to other local users, so the
   supervisor must always set a token on Windows (`BLENDER_AGENT_TOKEN`, which the daemon
   already checks). Better: a named-pipe backend (`\\.\pipe\blender-agent-<user>-<session>`)
   with a DACL limited to the current user, implemented in `ba_protocol::transport`'s
   `imp` module with `windows-sys` (bindings only, keeps the CLI small). Callers do not
   change.
5. **Supervisor and daemon process model** (L). Port `process.rs` (liveness, terminate,
   wait, file lock), auto-start without `setsid` (`CREATE_NEW_PROCESS_GROUP`,
   `DETACHED_PROCESS`, redirect output to the log), put pool workers in a Job Object with
   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so they die with the session, runtime dir under
   `%LOCALAPPDATA%`, and replace chmod with ACLs (or rely on the profile directory).
6. **Console capture** (S-M). `render_console.rs` captures Blender's stdout/stderr with
   `memfd` + `dup2`; on Windows use the CRT (`_dup`, `_dup2`, `_fileno`) on a temp
   file, and also capture `SetStdHandle` handles for code that writes through Win32.
7. **CLI** (S). `ba.exe` should depend only on system DLLs (kernel32, ntdll, the UCRT);
   check with `dumpbin /dependents` and measure `ba --version` (process start on Windows is
   slower; target a few milliseconds).
8. **Tests** (M-L). Gate Unix-only tests, port the stub daemon, replace `gpu-slot.sh`
   (`flock`, `nvidia-smi`) with a portable lock, and run tear's GPU-free suites.

Rough total for a working Windows build: 4-6 weeks, dominated by steps 1, 4 and 5.

## Suggested order

1. macOS spike: build the lib on `mac-mini`, confirm an offscreen Metal EEVEE render from
   `ba_init` in background mode (step 2 above). This decides whether macOS needs Cocoa
   instead of `WITH_HEADLESS`.
2. Rust portability sweep for macOS (small) and CI `cargo check` for
   `aarch64-apple-darwin` and `x86_64-pc-windows-msvc` on the GPU-free crates.
3. Windows lib build on `windows`, then the named-pipe transport and process model.
