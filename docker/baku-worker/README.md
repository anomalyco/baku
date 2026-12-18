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

* Assign one or more full GPUs. The worker uses every accessible `/dev/nvidiaN` (195:N) plus control and UVM devices; host-wide PCI listings are fine.
* Inject NVIDIA compute, graphics and utility libraries (including `libnvoptix`) in system loader paths or `/usr/local/nvidia/lib{,64}`, plus the Vulkan ICD and EGL vendor manifests.
* Keep UID/GID 10001, drop capabilities and isolate the container. If nested user namespaces are denied, only `--ephemeral` can use a private PID namespace with outer seccomp, a child syscall filter and Landlock. Never mount secrets or host control sockets.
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
the cache (32 GiB default). Set `BAKU_FARM_CACHE_GB` (1–2048 GiB) to override
`cache_budget_gb` in `farm-policy.json`. Retention is capped at 70% of free
plus retained space and leaves 4 GiB headroom. The content-addressed cache in
`/var/lib/baku/farm/cloud-*` can reuse verified leaves while this worker
lives. Destroy that storage with the lease, including after a crash.

Each child gets private job scratch for `HOME` and `XDG_CACHE_HOME` (a bounded `/jobs` tmpfs under bubblewrap). Driver and shader
caches there vanish with the child. `BAKU_CACHE_DIR` and external CUDA or
OptiX cache paths are not forwarded. A warm worker can save transfers but
does not guarantee warm shaders. See [render workers](../../crates/ba-farm/README.md)
in [docs/cloud-farm.md](../../docs/cloud-farm.md).
