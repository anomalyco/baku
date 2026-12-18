# Disposable Baku GPU worker

One Linux x86-64 image runs one foreground `ba worker join --token --ephemeral`
against one home. It requires a **stable release containing disposable workers**
on both ends. Building this checkout does not add features to an older release.

## Build from a trusted checkout

From the repository root, using the home installation's version:

```sh
version=$(ba --version | awk 'NR == 1 && $1 == "ba" { print $2 }')
docker buildx build --platform linux/amd64 --pull --load \
  --build-arg BAKU_VERSION="$version" \
  -f docker/baku-worker/Dockerfile -t "baku-worker:$version" .
```

The build defaults to the `stable` channel; pass `--build-arg BAKU_CHANNEL=dev` for a signed `dev` release. Like the
[CLI updater](../../crates/ba-cli/src/update/release.rs), it checks the
Ed25519 signature on `SHA256SUMS` with the repository's release key and
requires one matching signed checksum for `baku-<version>-linux-x64.tar.zst`
before extraction. It keeps the [release layout](../../tools/release-build.sh),
including both executables, Blender resources, Cycles kernels and licenses.
The final stage checks the versions, resources and ephemeral join command as
the worker user. No installer or update runs on startup.

The default policy pins **OPTIX**. For a CUDA lane build a separate image
with `--build-arg BAKU_DEVICE=CUDA`. Neither admits a CPU fallback. Publish
the reviewed image to a trusted registry and set `ba farm provider add
--image` to its immutable `registry/path@sha256:…` digest. The release
signature authenticates the Baku archive; the OCI digest pins the complete
image. Keep it with the corresponding home release.

## Host requirements

* Assign exactly one full GPU to a disposable VM or isolated container.
  Its `/proc/driver/nvidia/gpus` must show exactly that card, with a
  `Device Minor: N` matching the sole numbered node `/dev/nvidiaN` (195:N).
  The worker also checks `/dev/nvidiactl` (195:255) and `/dev/nvidia-uvm`
  (the `nvidia-uvm` major in `/proc/devices`, minor 0). All three must be
  usable by UID/GID 10001. A visibility variable alone is insufficient.
  A host-wide GPU listing, MIG slices and multi-card workers are unsupported.
* Supply matching NVIDIA driver libraries via the runtime, accessible in
  the sandbox's read-only `/usr/lib` or `/usr/lib64` loader paths. Allow
  compute and headless graphics, including CUDA, the Vulkan ICD and, for
  OptiX, `libnvoptix` and any driver model data. A private `LD_LIBRARY_PATH`
  outside those paths won't reach the renderer. The image bundles kernels,
  not a host driver.
* Keep the image user and drop outer capabilities. The runtime must allow
  unprivileged nested user, mount, PID, IPC, network and UTS namespaces,
  a private proc mount, tmpfs, `close_range`, seccomp and bubblewrap's
  namespace reaper. Some default container policies block these. Use a
  compatible host; never grant privileged mode, mount host `/dev`, `/proc`
  or `/sys`, or expose control sockets, SSH keys or account roles. A failed
  sandbox or contained Cycles reference render yields no GPU credit.
* Enable relay on **home** in `farm-policy.json` and allow outbound DNS,
  UDP and relay HTTPS traffic. Publish no ports. The five-minute redemption
  window includes provisioning and image pull; pre-pull the pinned image
  where possible. Test sandbox admission, a real frame and deletion on each
  intended provider/SKU before scaling. A preset alone cannot certify a host.

## Bootstrap and storage

Use a private provider secret named `BAKU_JOIN_TOKEN` or a private stdin
pipe, one fresh invitation per instance. The entrypoint accepts no arguments,
passes an environment ticket via stdin and clears the environment before
executing `ba`. Do not log, snapshot or put the ticket in command text or
image layers. The infrastructure operator can still observe it and the
scene. Keep provider API keys on the controller.

For a pairing check with an existing `film` session and an already qualified
local GPU runtime, set `GPU_UUID` to the assigned full GPU UUID:

```sh
ba --session film worker invite --lifetime 900 |
  docker run --rm -i --cap-drop ALL --security-opt no-new-privileges \
    --gpus "device=${GPU_UUID:?select one GPU}" "baku-worker:$version"
```

An invitation permits pairing and probing. A cloud render also needs a
per-run permit from the controller. The worker exits on disconnect or
revocation. Container exit does not settle billing; keep provider-side
expiry and controller reconciliation in place.

Use fresh, private, writable local `/tmp` (temporary identity) and
`/home/baku/run` (runtime locks). Keep `/var/lib/baku` on disposable local
disk, preferably NVMe, with space for the scene spool, frame scratch and
the 8 GiB retention budget. The content-addressed cache in
`/var/lib/baku/farm/cloud-*` can reuse verified leaves while this worker
lives. Destroy that storage with the lease, including after a crash.

Each Linux render child gets a fresh bounded `/jobs` tmpfs with
`XDG_CACHE_HOME=/jobs/cache` and `HOME=/jobs/home`. Driver and shader
caches there vanish with the child. `BAKU_CACHE_DIR` and external CUDA or
OptiX cache paths are not forwarded. A warm worker can save transfers but
does not guarantee warm shaders. See [render workers](../../crates/ba-farm/README.md)
in [docs/cloud-farm.md](../../docs/cloud-farm.md).
