# Run a sequence with rented lanes

The machine hosting the scene is the publisher. It verifies returned frames, writes the
numbered PNGs and handles encoding. A provider API creates and returns capacity; **it is
never a job submission target**. Local and rented workers use the same release checks,
calibration, background warming, content store, network and fenced leases.

## One-time setup

1. Use the same signed Baku release on home and in the [worker image](../docker/baku-worker/README.md).
   Push the image and copy its **immutable digest reference** into `WORKER_IMAGE`.
   Test the host profile before scaling: one isolated GPU, matching driver, usable nested
   sandbox, no injected service identity or host mounts, outbound iroh. A GPU-less
   home cannot certify a mixed GPU run. Do not disable the sandbox to make a host work.
2. On home set `"relay":true` in `$XDG_CONFIG_HOME/baku/farm-policy.json` (default
   `~/.config/baku/farm-policy.json` on Unix) **before** starting the home broker.
   Preserve other settings. Both endpoints initiate outbound connections. Allow outbound
   UDP for direct QUIC and HTTPS/WebSockets for rendezvous and fallback. No SSH server,
   Docker socket, open cloud ports or shared filesystem. For isolated testing on a single
   machine set `"loopback":true` instead on all nodes.
3. Use a private project with its own **independent** account spend cutoff or capped prepaid
   balance, no automatic recharge and no other users of that budget. Scope the key to read
   catalog, create, inspect, list and terminate only. Inject it via an environment variable
   such as `BAKU_STUDIO_API_KEY`, never by argument. The config records the variable name
   and a private one-way binding to prevent accidental account switches. `--funding-project`
   and `--funding-cap-usd` attest to that external limit, they do not set vendor billing
   preferences. `--sandbox-ready` confirms the runtime prerequisite. Use a separate
   session for confidential assets; any selected worker can read the entire sealed scene.

```sh
ba farm provider list
ba farm provider add studio --builtin runpod \
  --api-key-env BAKU_STUDIO_API_KEY --image "$WORKER_IMAGE" \
  --funding-project studio-prepaid --funding-cap-usd 20 --sandbox-ready \
  --max-instances 6 --max-usd-per-hour 15 --max-total-usd 20 \
  --idle-shutdown-s 600 --max-lifetime-s 3600
ba farm provider show studio
```

`runpod` targets secure-cloud Pods. `shadeform` uses a specific cloud and region in the
`l40s` preset; edit via `provider preset` when capacity moves. `huggingface` requires
`--namespace YOUR_OWNER`; use the `l40s` preset. Use `provider show` to see the installed
SKUs, VRAM, disk and rate ceilings. Availability and price are checked at admission.
See [the provider comparison](cloud-farm-research.md) for limitations and source URLs.

## Render

Start with an existing Cycles session. The example assumes a shot named `film`.

```sh
ba --session film farm up --provider studio --preset rtx5090 --count 6 --dry-run
ba --session film render.sequence --provider studio --preset rtx5090 --count 6 \
  --keep-warm 10m --max-usd 16 --out_dir frames --frame_start 1 --frame_end 120 --chunk_size 2
ba farm status --provider studio
ba status
ba farm down --provider studio
ba farm reconcile --provider studio
```

* `--count` is the desired number of rented workers, **in addition** to home and ordinary
  LAN workers. `farm up` without `--dry-run` prewarms this many. A subsequent explicit
  render in the same session reuses free machines of the same provider and preset.
  Standalone `up` defaults to the idle limit. A render defaults to returning the selected
  machines immediately. The warm timer starts again after the render, never past hard
  expiry. Content-addressed input leaves persist for the life of the lane. Changes to the
  serialized scene still transfer. Closing a session invalidates its cloud grants.
* `farm status` reads the local ledger. `ba status` reports broker jobs and per-lane
  verification counts. A connected machine does **not** imply that every scene distributes:
  use supported Cycles sequences, packed dependencies, enough frames and compatible profiles.
  Cloud admission is for foreground `render.sequence` only. `--worker`, asynchronous jobs,
  or calibration `off` are incompatible. If a lane disappears, the existing broker can
  redistribute its unfinished units; an explicit single-worker pin is a different policy.
* `--dry-run` uses policy ceilings, never a live quote. All `_micro` fields are integer
  millionths of one US dollar. Six $2.50/h machines for at most one hour require $15/hour
  and $15.500004 of additional reservation: a two-minute stop allowance per worker and
  per-machine upward rounding. `--max-usd` can only tighten the new reservation. Existing
  liabilities and already charged usage count against the installed total. The home
  controller cannot guarantee the final invoice: storage, bandwidth, price changes and
  delayed stops require independent financial limits.
* `down` revokes grants and requests termination, including warm lanes for other sessions
  on that registration. `reconcile` actively inspects ownership and returns orphans and
  expired machines. The automatic reaper is a separate local process. If the entire home
  goes offline the provider's creation deadline is the fallback; Runpod stops compute,
  so still run `reconcile` on return to remove the Pod. Verify `instances` is empty.
  A missing create response is **not** permission to retry it. An unresolved liability is
  retained; restore the same credential and roots, check the provider account and run
  `reconcile`. Never delete the ledger to clear a reservation.
* Registry: `<config>/farm/providers/`. The controller binds each installation to a
  ledger under `<state>/farm/cloud/`, using `BAKU_STATE_DIR` when supplied. Preserve
  these roots across calls. `ba farm provider rm studio` requires an empty pool.
  Removing a registration does not erase its spending ledger.

### Bring your own gateway

Use [custom.json](../crates/ba-cli/src/cloud/providers/custom.json) as a template. Change
the origin to your own trusted public HTTPS service and register with `--file gateway.json
--origin https://gateway.your-domain.com` in place of `--builtin runpod`. Use the same
credential, image and funding options. No build or shell plugin is involved. The gateway
can own a Voyager snapshot, Kubernetes Job or other SDK integration. The gateway must
guarantee the requested deadline, price, single GPU, ownership marker, isolated worker
environment and cleanup. It must not log private request bodies.

* Version 1 has `adapter`, `presets` and `limits`. Installation supplies the credential
  variable and image separately. To install another preset, pass one preset object in a
  file to `ba farm provider preset studio mygpu preset.json` while the pool is empty.
  Use USD decimal **strings**, at most six fractional digits. Example for a Runpod card:
  `{"gpu":"NVIDIA GeForce RTX 4090","vram_gb":24,"cloud":"SECURE","disk_gb":50,"max_usd_per_hour":"1.20"}`.
* Auth is `bearer` or `x-api-key`. All paths share one fixed origin. GET `quote` selects
  a unique row using the exact GPU, optional cloud and regional availability, VRAM and
  `require` comparisons. Units: `usd_per_hour`, `cents_per_hour`, `micro_usd_per_hour`,
  `micro_usd_per_minute`. Optional path slots are whole segments or query values, e.g.
  `{gpu}`, `{namespace}`, `{region}`, `{cloud}`, `{tag}` or `{id}` where applicable.
* POST `create` writes typed data at JSON Pointers: tag, GPU, image, optional placement,
  disk, scalar constants, a bounded deadline and optional budget. `private_env` is a
  map or name/value list with one `BAKU_JOIN_TOKEN`. Return a resource or an asynchronous
  receipt with an immutable ID and state. Never put credentials or the bearer in tags.
* GET `list` and GET `status` use `resource` pointers to correlate ID, exact tag, namespace
  and state. Only documented terminal states release billing. Use `complete` for a full
  collection, `cursor` for an envelope with complete pagination metadata or `total` for a
  count-checked envelope. Partial responses fail closed. Keep the funded project small
  enough for one complete response. Termination can be `DELETE` or `POST` by ID.
* Manual bootstrap: `ba --session film worker invite --lifetime 3600` writes a single-use
  secret to a **pipe**, and the public ID to stderr. Transport it privately to
  `ba worker join --token --ephemeral` on the remote worker (stdin or `BAKU_JOIN_TOKEN`).
  Redeem within five minutes. Select it with `ba --session film render.sequence --invite
  PUBLIC_ID --out_dir frames`; `ba worker revoke PUBLIC_ID` ends access. You own billing
  for manually provisioned machines.

[Design decisions and threat model](cloud-farm-architecture.md)

## Reproduce the local proof

Run on a local disk with the matching Blender runtime (`BAKU_LIB_DIR`). This uses only
a loopback HTTP listener, isolated short-lived command roots and the literal test
credential built into the fixture. Production builds have no HTTP override.

```sh
cargo build --locked -p ba-cli -p ba-daemon --features test-hooks
cargo test --locked -p ba-cli --features test-hooks --test cloud_farm -- \
    --ignored --nocapture --test-threads=1
# Optional: on Linux with an isolated NVIDIA GPU and two free GPU slots
BAKU_CLOUD_OPTIX=1 cargo test --locked -p ba-cli --features test-hooks \
    --test cloud_farm -- --ignored --exact optix_lane --nocapture
# Tear CLI 0.4.0, from the repository root
CARGO_TARGET_DIR="$PWD/target" cargo build --locked --manifest-path tear/Cargo.toml --bin ba-tear
BA_TEAR_BIN_DIR="$PWD/target/debug" BA_TEAR_GPU=0 tear test \
    --host "$PWD/target/debug/ba-tear" --test cloud_farm --runs 100
```

The command-level proof starts real `ba worker join` processes and a real broker. The
mock replaces only the commercial control plane. The following are observed runs, not
throughput guarantees. Each 256 × 144 PNG was decoded, checked for dimensions, and
counted against a completed broker receipt.

| Trial | Verified | Home | Workers | Retries | Input sent | Cache hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| macOS CPU, cold | 24 | 13 | 11 (two) | 0 | 890,940 B | 0 B |
| macOS CPU, warm | 24 | 12 | 12 (two) | 0 | 67,502 B | 823,438 B |
| macOS CPU, worker killed mid-lease | 24 | 17 | 7 (one survivor) | 1 | 67,502 B | 823,438 B |
| Linux OptiX, cold | 24 | 22 | 2 | 0 | 445,470 B | 0 B |
| Linux OptiX, warm | 24 | 23 | 1 | 0 | 33,751 B | 411,719 B |

The first three calls shared two original launches. The GPU pair used one real RTX 5090
shared between two processes, **not** two physical GPUs. The macOS fixture also checked
ordinary renders without permits, replay refusal, idle cleanup, broker loss, over-budget
and over-count refusals before any provider request, and changed credentials or state
roots. Each provider shape exercised provisioning, reuse, deletion and a lost create
response with delayed list visibility. Two independent first-use trials using only
`ba guide` each verified 24 frames (13 home, 11 workers) and confirmed both deletions.
The separate Tear model drives production grant, ledger and broker code with controlled
transport and time; see [M-CLOUD](../tear/PROPERTIES.md). Neither test certifies a live
provider, container host, public relay path or the size and cold-start time of a release
image. Those are canary checks once a signed release with this worker is available.
