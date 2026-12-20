# Render workers

`ba` and `ba-daemon` in a standard build include the worker commands. A normal
session checks the existing host configuration's `farm` bit. Pairing and the
two internal broker modes own the network, not the editor or the MCP server.

## Pair two machines

1. On the worker run `ba worker join`. Send its printed **public ID** to the
   home operator. Leave the hidden input prompt open.
2. On home run `ba --session film worker host <public-id>`. Omit `--session`
   for the normal default. The grant shares that logical session's entire
   exact scene with that machine, including unused datablocks, packed media,
   texts and source path strings. Use separate sessions for separate trust
   groups.
3. Deliver the one-use `bakuwrk…` line through a trusted private channel. Paste
   it at the prompt and compare the displayed home ID. The ticket is bound to
   this worker's Ed25519 ID and expires in five minutes or on a home restart.
   A provisioner can pipe a single private line into `ba worker join -`;
   the worker ID goes to stderr. Keep the ticket out of command arguments,
   shell history, logs, task messages and environment variables.
4. Check `ba status` on home. `warming` includes the contained reference
   render. `idle` means a peer can pull a lease. A normal `render.sequence`
   or `render.contact_sheet` can now use that capacity. No shared filesystem is required.
5. `ba worker revoke <public-id>` removes that machine's grants and fences
   its in-flight work. The invite ID also works before redemption. On a
   worker, revoke the home ID to remove the pairing and its local cache.
   Previously disclosed bytes cannot be recalled.

Repeat `host` for each allowed session. Render grants follow the exact name across
shutdown and restart in this runtime, configuration and state directory. Use
`ba --session film worker unhost <public-id>` before reusing the name for an
unrelated document. Watch and control still expire with the document; explicitly
host again to authorize them. Already paired peers don't need another ticket.
An automatic sequence can start locally while a connected worker warms. It
can pull remaining work only after advertising credit and passing the configured
calibration. A pinned worker must already be idle.
`ba worker join` resumes the pinned home. On default persistent roots the
administrator also provisions a same-user login service; a private override
of the runtime/config/state tree stays private to that invocation. A stopped
broker preserves trust. The last revoke disables the role.

Direct installs follow the atomic `current` switch on `ba update`. Home finishes
existing runs and the worker finishes its current lease before restarting.
The update receipt reports `farm_restarted` or a `farm_deferred` reason.
Brokers predating this handover need a one-time restart when idle.

## One worker

`ba render.sequence --worker linux --device GPU --out_dir shots/s01/frames/optix01`
pins the whole sequence to one connected worker authorized for the session.
Use the exact hostname or platform label from `ba status`, a home-configured
`peer_names` alias, or at least eight hex digits of a unique ID. Matching
ignores ASCII case. Use `home` or `local` for the submitting machine.
Explicit routes bypass frame reuse and never switch lanes. Single-worker
runs skip pixel comparison; strict requires an exact profile because the
home lane cannot render a comparison frame. The home session verifies and
publishes the PNGs and registers project takes as usual.

## What can run

GPU sequences on clean builds can use different native profiles after a
shared-frame comparison. Strict profiles require the same executable, Blender
library, shim patch, platform, colour profile and Cycles device class. CPU profiling includes the
model and instruction flags on Linux. Persistent Linux workers require a working,
verified root-owned bubblewrap (such as `/usr/bin/bwrap` on FHS distributions or
the system profile's `bwrap` on NixOS and Guix), user namespaces and seccomp.
Hosts without FHS library directories get only the individual root-owned files
the renderer's ELF dependency closure needs, never a whole store. OptiX and CUDA
use the assigned NVIDIA cards. AMD HIP requires bubblewrap even on a disposable
worker, a working Vulkan driver and a ROCm runtime in `/opt/rocm`, the system
library directories or `/run/opengl-driver/lib` (with its verified ELF closure,
Radeon Vulkan ICD and `amdgpu.ids` bound file by file on non-FHS hosts). The
worker needs read and write access to `/dev/kfd` and the matching DRM render
node. KFD must report exactly one GPU, including integrated GPUs. Only HIP
exposes the read-only KFD topology and the selected GPU's PCI attributes to the
child. Every GPU must pass a contained Cycles reference render. No device
substitution occurs on retry.

On Apple silicon, Seatbelt limits the process to the read-only install, system
libraries, a sealed input and the current job's private output. Metal uses
only the GPU and system compiler services in the policy. The renderer warms
against a factory scene, opens a single sealed job and exits before another.
The account-wide Metal binary archive cache is disabled, so first use and
rearming can take several minutes. An unavailable boundary or failed
reference render gives `no_sandbox`, never a desktop-user fallback.

Windows probes OptiX, CUDA, HIP or oneAPI inside the same boundary as CPU.
The broker creates a
per-job AppContainer with no network capabilities, a restricted token and
a kill-on-close Job Object. The renderer gets its own noninteractive window
station and desktop for the Blender DLL's Win32 dependencies, including
when launched in a service session. A private runtime copy and the sealed scene
are read-only to the child; the writable scratch tree is separate. Jobs
therefore need local disk space for a copy of the runtime. A Windows
GPU request does not silently switch to the CPU lane.

The supported input is an uncompressed exact copy and its referenced fluid
samples (64 GiB combined). The exporter checks live RNA, packed state, the native BPath walk
and reload identity. Other external assets, linked libraries, simulations, scene
actions, dirty image data or unsafe output nodes stay local. Pack external
assets before retrying. The supported output is 8-bit RGB/RGBA PNG, up to
64 MP and 256 MiB. Small previews, explicit per-cell camera overrides, shader
warmups, image-only sheets, stills, other engines and bakes keep the existing
local path. Missing eligible sheet cells retain their order and duplicates.

For `render.sequence`, `.bfluid` means **Baku Fluid**. On a mesh object set
`baku_fluid_sequence_dir` to `//take` and `baku_fluid_layer` to `liquid`,
`spray`, `wetting`, `thin_film` or `shallow_water`. Spray also supports native
point clouds and carries foam, bubbles and indexed optical attributes. A `baku_fluid_path` such as `//take/frame_0001.bfluid` also
works for numbered liquid files. A different filename pattern selects that
take even beside an unrelated `sequence.json`. Native Volume `.vdb` sequences follow
Blender's start, offset, duration and repeat mode. Local playback reads the
active scene's samples, including collection instances, one frame at a time
without packing an export. For distribution, keep files beneath the
saved scene directory or set `BAKU_FARM_FLUID_ROOT` on home to the absolute
project directory. Links and escaping paths are refused. Requested samples,
the sequence index and referenced scalar companions share the scene's
verified transfer. Workers fetch only the samples in their current lease
and bind one frame at a time. No shared mount is
needed. These takes bypass the frame store to avoid stale proxy geometry.

Host render settings and output names never become remote commands. The
numeric recipe, exact scene and image receipts travel on `baku/render/1`
or its negotiated `baku/render+swarm/1` extension.
After authorization the worker requests only the missing leaves of one
manifest, verified by SHA-256 and BLAKE3. For concurrent offers, Home
signs a short-lived grant binding the run, participating endpoint keys and
the exact shared leaves. Workers exchange only those leaves on the existing
endpoint, verifying Bao before caching. A failed peer read falls back to
Home. Check `farm.jobs[]` for `home_bytes_sent` (input including descriptors),
`peer_bytes_transferred` (verified payload reported by prepared workers) and
`cache_hit_bytes`. No public blob tickets are issued. There is one independently
admitted render child per worker. Foreground requests, queue priority and
residency pressure take precedence. The home actor also takes leases, verifies
every result and owns final publication, labels, image statistics and MP4/audio.
Failed or lost attempts can be recomputed; only the first verified receipt
for an ordinal counts. After two lost worker attempts, home keeps the final
attempt for that frame. A broker or actor crash ends live run authority; retry
the public render. A hash proves byte identity, not that an untrusted operator
rendered honest pixels.

## Local settings and inspection

Direct addresses are the default. Optional `farm-policy.json` in Baku's
configuration directory is read by the broker on activation. For example:

```json
{"relay":true,"mdns":false,"device":"CPU"}
```

To limit one worker to 8 GiB per scene, set `"max_scene_bytes":8589934592`
in its policy. Omit it for the 64 GiB protocol envelope. Home maps private
copies and workers stream verified leaves (up to 4 MiB) into a private spool.
The independent `iroh-blobs` retention budget defaults to 32 GiB. Set
`"cache_budget_gb":16` in `farm-policy.json` or override it with
`BAKU_FARM_CACHE_GB` (integer 1–2048 GiB). It is capped at 70% of free
plus retained space, reserving at least 4 GiB for other uses; old leaves can be
evicted while a larger scene is staged. Workers check free disk for the spool,
cold cache and, on macOS and Windows, a private sandbox copy. Windows also
counts the private runtime copy. Allow additional space for outputs. Staging time scales with input size.

Check `ba status` → `farm.jobs[].ineligibility` and the render receipt's
`farm_ineligibility` when all frames stayed home. `worker_quota` and
`insufficient_disk` include `required_bytes` and `available_bytes`.
`transfer_slower_than_local` includes the estimated times. Sequence receipts
also report `frame_reuse.enabled` and its first disabling `reason`.

`relay` permits the built-in iroh relay origins. Enable it on both sides
for relay fallback; `relay_bytes` tracks usage including results. `mdns`
opts in to local-IP discovery, never trust. `device` can pin a local profile;
when absent the broker considers the normal GPU policy and supported devices.
`loopback:true` is an isolated test mode, incompatible with relay and mDNS.

### Cross-platform Cycles previews

Use the same clean Baku revision, Blender patch and OCIO configuration.
Wait for `idle` on home and use `render.sequence --device GPU` or `--device AUTO`
(follows the scene). A GPU sequence can distribute across paired GPU workers
automatically. A scene with OptiX denoising enabled uses OpenImageDenoise on
non-OptiX backends for that render only. The saved scene keeps its original setting.

Worker policy `device` can pin one backend. Remove a `"CPU"` pin to restore
GPU-first discovery. `gpu: "off"`, zero GPU slots or `--farm-worker --resume --cpu`
disable GPU use. Local contention yields the same device until capacity returns.
`GPU` tries platform GPU candidates;
`AUTO` can also advertise a CPU lane if no GPU probe succeeds. A worker gets
credit only after its contained reference render passes. A CPU lane never takes
a GPU lease. Set `"mixed":false` on both ends for strict matching, or
`"mixed":true` on both to also allow calibration between CPU profiles.

`ba render.sequence --farm-calibration default` asks each mixed profile
to compute the first actual frame too. Home accepts a mean absolute error
of at most 2 and at least 99.99% of decoded RGB or RGBA channel differences
within 32 on the 0–255 scale. `strict` requires every sample within 32
and the same mean bound. `off` skips this comparison on trusted fleets;
it still checks build compatibility, device readiness and image integrity.
Mixed-profile results never populate the exact Home frame cache, even
when both machines use the same backend.
`ba status` shows `farm.jobs[].calibration[]` with the mean in thousandths
(`mae_milli`), `max`, `p99_99`, `outliers_gt32` and `accepted`. The
extra check never counts as a second accepted frame. Drift keeps the
candidate out of the sequence. `device: "MIXED"` and a warning mean
both GPU backends contributed. A CPU request stays CPU even with this
policy; matching CPU builds can also compare across platforms. Stills
and sheet cells retain the default matching rules. See the
[live Linux/M4 validation](../../CROSS-OS-VALIDATION.md) for results.

If a worker fails to render a calibration or production frame, check
`farm.jobs[].ineligibility` and the lane's `ineligibility` in `ba status`.
For `worker_render_failed`, `error_code` and `detail` identify the failed step
without copying child stderr. For example, `scene_digest_mismatch` means
the reopened scene differed from the sealed input before rendering.
A new offer clears the lane's previous failure.

`workers.json` holds public identities, grants, revocations and invite digests.
Linux and macOS store the private key in `identity.key` (0600) in the private
config directory (0700, normally `~/.config/baku`). Windows uses user-scope DPAPI.
On macOS, only a missing key with an old `identity.id` triggers a non-interactive
login Keychain read. If it fails, run `security unlock-keychain` and retry. If
access is still denied, stop the broker, back up and move aside `identity.id`
and `workers.json`, then re-pair with a new invitation and `ba worker join`.

The CAS and journals live under the local state
directory's `farm` folder. The bounded status snapshot is stale after 10 s.
`ba status` can display just the farm with tasks disabled. MCP status reports
ID prefixes; there are no worker MCP tools.

## Replaying the farm checks

Run the generated properties and the seeded three-worker model from the
repository root with the usual local Blender runtime available:

```sh
cargo test --manifest-path tear/Cargo.toml --locked --test pbt_farm --test mbt_farm
```

`PBT_SEED` overrides the fixed seeds. The tests use private stores, a
logical lease clock and a process rendezvous for the mid-frame kill.
See [the property catalogue](../../tear/PROPERTIES.md) for the invariants.
`cargo test --locked -p ba-farm --test loopback` exercises the real QUIC path.

## Evaluated frames (BSG1)

The standalone lane is opt-in through the farm library. Use
`Worker::bind` with `cycles::CyclesRenderer` and a backend matching the lane's
cohort. The renderer computes `bsg::ocio_hash` from the installed package.
This lane is for a trusted, paired producer on the LAN. It launches the local
Cycles executable directly; it does not provide the daemon's Blender sandbox.
The home supplies bytes, never executable names, paths or device handles.

The `baku/render+bsg1/1` ALPN adds a `Bsg1Caps` frame after `Caps`. The schema
hash identifies the compact BSG1 v1 registry. The worker also advertises the
live protocol version, OCIO tree digest and selected backend. Legacy ALPNs
keep their original frames and descriptor versions. On a selected worker,
`Home::start_negotiated` invokes the supplied `.blend` save callback only for
a legacy peer. `Home::start_bsg1` requires a native lane. A mismatch returns
`None` before a lease, without sending scene data.

Submit one `Product::Sequence` frame per evaluated snapshot. Wait for the
worker to be idle before its next submission; different workers can proceed
concurrently. Use increasing descriptor revisions to retain the warm process.
The live protocol accepts at most 1 GiB of arena data, 16,384 pixels per side,
and 16,777,216 pixels total. The home verifies and journals the returned PNG.

Manifest v4 starts with byte `4`, a 32-byte OCIO digest and the unchanged
postcard body. Its payload is `BSGF`, little-endian u16 version 1 and u16
flags 0, descriptor and arena lengths (u64 each), then the two exact byte
strings. The prefix and each slab allocation have independent 4 MiB leaf
boundaries. A translation therefore changes the descriptor and affected
records without shifting texture or geometry leaves. Cache hits and misses
are verified with BLAKE3 and SHA-256 before the assembled payload, BSG1 table,
padding and slab hashes are checked. `input_bytes_sent` includes the encoded
manifest; subtract its size to measure CAS payload bytes alone.
