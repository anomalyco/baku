# Platforms

Status: Linux x86_64 (NVIDIA: EEVEE on Vulkan, Cycles on CUDA/OptiX) and macOS on Apple
silicon (EEVEE, Workbench and Cycles on Metal) are built and pass the same gates. Windows is
planned; its section below lists the steps, with an effort estimate per step for one engineer
who knows the code base: S = under a day, M = 1-3 days, L = about a week, XL = more than a week.

Machines: `linux`; `mac-mini`, `macbook-m4`, `macbook-m5` (Apple silicon); `windows` (x86_64).

## Where the platforms differ

The Rust side keeps platform differences in a few modules; everything else is shared.

| Concern | Where | Linux | macOS | Windows |
| --- | --- | --- | --- | --- |
| Client/daemon transport | `ba_protocol::transport` | Unix socket | Unix socket | loopback TCP + endpoint file (named pipes planned) |
| Socket path limit | `ba_supervisor::paths` | 100 bytes (`MAX_SOCKET_PATH_BYTES`) | the same; `sun_path` is 104 | no Unix sockets |
| Runtime folder (records, life locks, sockets, logs) | `ba_protocol::platform::runtime_dir` | `~/.blender-agent` | `~/.blender-agent` | `%USERPROFILE%\.blender-agent` |
| Scratch (snapshots, mesh buffers, renders) | `ba_protocol::platform::scratch_dir` | `<runtime folder>/scratch` | `<runtime folder>/scratch` | `<runtime folder>\scratch` |
| Config file | `ba_protocol::platform::config_dir` | `$XDG_CONFIG_HOME` or `~/.config` | `~/.config/blender-agent` | `%APPDATA%\blender-agent` |
| Owner-only files | `platform::OwnerOnly` | mode 0600 | mode 0600 | profile ACL (default) |
| Session and GPU-slot locks | `ba_supervisor::{process, liveness, gpu_slot}` | `flock`; `pthread_atfork` closes them in forked children | the same | `File::try_lock` (`LockFileEx`) |
| Signalling a lock holder | `ba_supervisor::liveness::send` | `pidfd_open` + `pidfd_send_signal` | `kill` right after the lock check | `OpenProcess`/`TerminateProcess` |
| Network filesystem report | `ba_supervisor::paths` | `statfs` `f_type` | `statfs` `f_fstypename` | none |
| Which GPU devices a process holds open (tests only) | `ba_test_support::gpu_devices_open` | `/dev/nvidia*`, `/dev/dri/*` in `/proc/<pid>/fd` | `IOGPUDeviceUserClient`s the pid created (IOKit registry) | none |
| NVIDIA driver detection | `platform::nvidia_driver_present` | `/proc/driver/nvidia/version` | never | `nvapi64.dll` in System32 |
| GPU memory probe (admission headroom, pool VRAM guard) | `ba_supervisor::vram::GpuMemoryBackend` | NVML (dlopen) or none | none (`VRAM_UNKNOWN`; `max_workers` is the only limit) | NVML (dlopen) or none |
| Cycles device | `cycles_device: AUTO` (default) | OPTIX > CUDA > HIP > ONEAPI > CPU | METAL > CPU | OPTIX > CUDA > HIP > ONEAPI > CPU |
| Cycles kernels | Blender | CUDA cubins and OptiX PTX installed with the lib | compiled from source on first use; a GPU session compiles them in the background from its start (`gpu.cycles_kernels`) | as Linux |
| Library name / search path | `blender-sys` | `libblender_agent.so`, rpath `$ORIGIN` | `libblender_agent.dylib`, rpath `@loader_path` | `blender_agent.dll`, no rpath (PATH / next to exe) |
| Headless GPU context | patch, GHOST headless system | Vulkan | Metal offscreen context, no `NSApplication` | Vulkan |
| Console capture | `ba-commands/src/handlers/render_console.rs` | `dup2` on fds 1/2 onto an unlinked scratch file | the same | CRT `_dup`/`_dup2` on a temp file |
| GPU cache folders | `ba-daemon` sets `XDG_CACHE_HOME` to the shared shader cache (`config.cache_dir`, default `<runtime folder>/shader-cache`), trimmed to `config.shader_cache_size` | NVIDIA's `nvidia/`, Blender's `blender/vk-spirv-cache` and `blender/vk-pipeline-cache`, Cycles' `optix/` and `cuda/` | Cycles' Metal kernels only: Blender's own cache folder is `~/Library/Caches/Blender` whatever `XDG_CACHE_HOME` says, and compiled Metal shaders go to the system's Metal cache (`$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal`), which macOS bounds itself | `%LOCALAPPDATA%` |

Only Metal gets the background kernel warm-up: OptiX's base kernels load in 0.4-0.7 s cold, and
its one costly kernel (raytrace, for Bevel and AO nodes: 71-90 s cold, compiled and cached by the
NVIDIA driver) isn't among the base kernels a warm-up loads, so on Linux it would only add GPU work
outside the slots.

Every location can be overridden: `BLENDER_AGENT_RUNTIME_DIR`, `BLENDER_AGENT_CONFIG`,
`BLENDER_AGENT_LIB_DIR`, `BLENDER_AGENT_GPU_MEMORY_PROBE`.

`ba-protocol` builds and passes clippy for `x86_64-pc-windows-gnu`
(`cargo clippy -p ba-protocol --target x86_64-pc-windows-gnu`).

## macOS (Apple silicon, Metal)

1. Install Xcode (or the Command Line Tools), Homebrew's `cmake`, `ninja` and `git-lfs`, and
   Rust (`rustup`). `ffmpeg` (Homebrew) is needed only for `render.sequence` to video.
2. Build and install the lib: `tools/build-blender.sh`. It clones Blender 5.3.0 and
   `lib/macos_arm64`, applies `patches/blender-5.3-ba-lib.patch` and installs
   `libblender_agent.dylib` with its resources into `~/opt/blender-agent-lib`
   (`BLENDER_AGENT_LIB_DIR`). It builds `WITH_HEADLESS`, so the daemon needs no GUI login and
   works over ssh. It pins `SDKROOT` to `xcrun`'s SDK: the compiler and Blender's CMake would
   otherwise pick different SDKs when both Xcode and the Command Line Tools are installed.
   About 15 minutes cold on an M4 Max (`JOBS=16`). An ad-hoc signature (the linker's) is
   enough.
3. Build ba: `cargo build --release`. `ba` links only `libSystem` and `libiconv`.
4. Tests and gates, the same commands as on Linux: `cargo test --workspace`, `tear/check.sh`,
   and `tools/gpu-check.sh` (its parity checks run when `BA_STOCK_BLENDER` names stock Blender
   5.3.0, `Blender.app/Contents/MacOS/Blender`).

On macOS, keep in mind:
- `$TMPDIR` is 53 bytes long, so a session socket under it rarely fits in 100 bytes. Tests and
  tear put daemons under `/tmp`.
- The first Cycles render on a machine compiles the Metal kernels: about 150 s when macOS's
  Metal cache is empty too (a new machine, macOS update or Blender version), and under a
  second after that.
- Workbench on Metal renders an opaque pixel with alpha 511/512, not 1.0. Cycles and EEVEE
  write 1.0. Stock Blender does the same.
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
   `__GL_SHADER_DISK_CACHE_SIZE` is only set with an NVIDIA driver; on Windows the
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
5. **Supervisor and daemon process model** (L). Port the locks and lock-holder
   signalling (`process.rs`, `liveness.rs`; `pthread_atfork` has no Windows
   equivalent, handles are not inherited unless asked), auto-start without `setsid` (`CREATE_NEW_PROCESS_GROUP`,
   `DETACHED_PROCESS`, redirect output to the log), put pool workers in a Job Object with
   `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so they die with the session, runtime dir under
   `%LOCALAPPDATA%`, and replace chmod with ACLs (or rely on the profile directory).
6. **Console capture** (S-M). `render_console.rs` captures Blender's stdout/stderr with
   `dup2` onto an unlinked scratch file; on Windows use the CRT (`_dup`, `_dup2`,
   `_fileno`) on a temp file, and also capture `SetStdHandle` handles for code that writes through Win32.
7. **CLI** (S). `ba.exe` should depend only on system DLLs (kernel32, ntdll, the UCRT);
   check with `dumpbin /dependents` and measure `ba --version` (process start on Windows is
   slower; target a few milliseconds).
8. **Tests** (M-L). Gate Unix-only tests, port the stub daemon
   and run tear's GPU-free suites.

Rough total for a working Windows build: 4-6 weeks, dominated by steps 1, 4 and 5.

## Suggested order (Windows)

1. Windows lib build on `windows` (step 1), then a headless Vulkan render from a service or
   ssh session (step 2).
2. CI `cargo check` for `x86_64-pc-windows-msvc` on the GPU-free crates.
3. The named-pipe transport (step 4) and the process model (step 5).
