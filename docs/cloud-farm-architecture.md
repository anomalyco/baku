# Cloud render farm: design and boundaries

A provider supplies an expiring machine. It does not own a renderer, scheduler, project,
asset store or output bucket. `ba` manages machines locally; `ba-daemon` alone issues
grants. There is no paid operation on the MCP surface or in a scene, script, extension,
remote session or provider response. Only an explicit local CLI invocation can opt in.

## A render

1. `ba farm provider add` installs an operator-trusted, versioned JSON description under
   the private Baku config directory (`farm/providers`). Built-in descriptions go through
   exactly the same decoder and request evaluator. Installation binds the operator-chosen
   credential variable and HTTPS origin independently of downloaded templates. Reject
   collisions and overwrites; changing or removing a config with live liabilities is unsafe.
   A digest-pinned worker image must correspond to the home release. Operator-owned specs
   are code-equivalent trust (they choose who receives a scene); never import one from a
   project, MCP request or network automatically.
2. `ba render.sequence --provider runpod --preset rtx5090 --count 6 --keep-warm 10m`
   extracts local flags and validates ordinary render parameters before spending. Resolve
   the *named local* session; reject ambiguous remote/pinned or asynchronous dispatch.
   Dry run does not create a session, contact a provider, mint a grant or start a watcher.
   Acquire a controller lock, check the whole requested pool against outstanding liabilities
   and all hard limits, reconcile, reuse only matching live leases, and allocate the deficit.
   Wait for authenticated lanes (not just HTTP success), with a bounded cold-start deadline.
3. The actor refreshes `config.farm`; the existing session IPC streams the sealed bundle,
   including external fluid dependencies, into the same `ba-farm` broker. Its current ABI,
   mixed-profile calibration, probe/warming admission, CAS and BKU1 chunk leases apply.
   A disconnected owner loses its leases, stale attempts cannot publish, survivors including
   home take the work. Only the home publishes after bounded PNG decode, geometry, digest
   and attempt validation. A hash proves integrity, not honest rendering by a hostile host.
   Blank images may be intentional. Use trusted hosts for sensitive assets and QA.
4. `ba farm up`, `status`, `down` and `reconcile` operate on the same pool. A separate
   local reaper survives CLI/actor/broker failure. It checks the private broker's grant
   state for activity, updates the last-use and bounded warm deadline, revokes before
   termination and retries uncertain operations. A broker restart loses ephemeral authority,
   so old machines become orphans. Reconcile at controller startup and periodically while
   obligations remain. Never remove a resource by name prefix alone.

## Pairing without a reusable credential

* Issue one independent `bkt1_` capability per instance, not N copies of a bearer. Sign a
  bounded canonical envelope with the existing home Ed25519 key: version/domain, home
  endpoint and permitted routes, fresh public invite ID and 256-bit nonce, opaque
  named-session scope, short redemption deadline and absolute grant deadline. Keep only
  a digest plus local scope/lease information at home. Enforce wall and monotonic deadlines.
  Never distribute a private key, including a deterministic worker key derived from a ticket.
* The worker creates its own identity and initiates iroh to the pinned home. Relay is opt-in
  on the home, mandatory for NAT-only deployments without a usable direct route. No public
  TCP/UDP listener or provider port mapping is required. Keep existing LAN ticket binding;
  permit bounded first-contact pairing only while an ephemeral invitation is live, through
  existing handshake concurrency/time limits. Under the broker lock, consume once and bind
  the authenticated peer to the one named render grant. Reject collisions with permanent
  peers. Keep cloud authority in memory only: no durable pairing on the home, no watch,
  edit, session control or peer enumeration. Resume requires the authenticated worker's own
  key and a live lease. Revoke by invite ID before or after redemption, fence links and
  outstanding work. Expire grants even without a reaper. Fail closed after broker restart.
* `ba worker invite` writes a ticket only to its explicit output pipe. `ba worker join
  --token --ephemeral` reads `BAKU_JOIN_TOKEN` or bounded stdin, never a token argument.
  Remove it before launching children; no service installation. Use disposable identity
  storage separate from NVMe state. A provider and host can observe bootstrap data and
  rendered inputs. Treat them as trusted for these; a stolen unused bearer can win first
  redemption. Do not include the ticket in names, labels, scripts, logs or receipts.

## One HTTP adapter

Declarative requests use fixed verbs, relative path templates, typed JSON value slots,
JSON Pointer extractors and bounded selection/filtering. Interpolate untrusted IDs only
as checked single segments, never as hosts or raw URLs. One origin per config, HTTPS/443,
ordinary certificate verification, public DNS only with validated addresses pinned through
connect, no proxy, redirect, ambient auth, URL userinfo, fragments or provider-supplied
follow URLs. Bound bodies, pages and timeouts. Only a compile-time test harness may
substitute a loopback HTTP server with dummy credentials. Error messages are fixed; never
print a request/response, auth header, provider-supplied error or bearer. No shell hooks.
Custom Slurm/Kubernetes or SDK-only vendors can expose the small HTTP contract at a trusted
gateway. The API credential is looked up by variable name only and sent only as an auth
header; the ticket is a typed create-body slot for a private environment variable/secret.

Built-ins: Runpod REST **v2** (v1 retired), Shadeform (native auto-delete) and Hugging Face
Jobs (GPU Docker, secrets, single attempt, timeout). Use live prices in documented units,
reject missing/ambiguous/over-ceiling quotes. Runpod `stopAt` plus no restarts and no
persistent volumes; Shadeform `auto_delete`; Jobs `timeoutSeconds` and bounded scheduling.
Do not silently substitute a different SKU or cloud, spot bid or billing unit. Vast's offer
expiry can be extended by the host; a native customer deadline was not established.
Use a gateway enforcing a finite lease for it and for unverified Voyager contracts.

## Billing invariants

* Limits belong to the installed provider, not to an agent's request. Positive bounded
  `max_instances`, `max_usd_per_hour`, cumulative `max_total_usd`, `idle_shutdown_s`
  and `max_lifetime_s` are mandatory. All admission math is checked integer micro-USD,
  rounding costs up. Reserve the preset ceiling for the full maximum billable period per
  new machine, including billing granularity and any specified stop allowance. `--max-usd`
  can only tighten. Reuse cannot move the hard deadline. Reject an over-budget batch
  before any HTTP request. Account for earlier spend even after `down`.
* Serialize operations across processes in owner-only local state (`BAKU_STATE_DIR`).
  Write and sync a reservation with a random installation/provider tag and unique launch
  suffix **before** each create. Persist validated IDs immediately. On interruption, a
  timed-out POST, or corrupt/unexpected responses, keep the liability and never retry the
  create. Discover by exact tag, never assume an incomplete list proves absence, reconcile
  duplicate IDs/tags conservatively, and confirm terminal status/deletion before freeing
  capacity. Roll back failures from a batch without harming existing warm or LAN workers.
  Treat missing credentials, stale config fingerprints, invalid state, time regression
  and unknown provider outcomes as blocks on new spend, never a reason to reset a ledger.
* Require provider-side expiry in the initial create. A local process cannot enforce a
  vendor invoice while offline. Hard caps here bound admitted **compute reservations**;
  vendors can lag at shutdown, change rates after a quote, meter network/storage separately
  or ignore a custom template. For a hard invoice ceiling require a separate capped
  project/prepaid balance with automatic recharge disabled or a metering gateway enforcing
  those ceilings. No claim of an atomic vendor price lock where the API lacks one. Fail
  closed for unconfigured funding boundaries. `down` deletes resources, not merely stops
  the worker. Reconciliation remains necessary even with provider expiry.

## Proof plan

Use isolated config, runtime and state for every process. Exercise all built-in shapes and
a custom one via loopback HTTP, real worker processes, iroh, sandboxed Cycles, verified
files, a second warm run, one mid-lease death, home loss, lost-create recovery, replay and
idle deletion. Distinguish measured cache hits from fresh scene bytes and simulated
provider APIs from paid GPU execution. Model the lifecycle with Tear and run strict
cross-platform Clippy and MCP wire comparisons. Keep proofs and limitations in the PR.

## Design decisions after cross-review

**Pool membership is not scene authority.** A signed invite scopes a machine to one home,
configuration and session incarnation (the supervisor's document generation). A machine
from `farm up` may probe or remain warm but cannot fetch any project bytes by default.
On each explicit synchronous cloud render the CLI asks private admin IPC to issue a
fresh random single-use operation ID bound to the current generation, name, exact set
of ready invite IDs and a short deadline. Pass it on the authenticated *local* request ID,
propagate only for a top-level `render.sequence` through actor and replica to private
`Open::Start`. No schema, scene parameter or public tool can mint this. The broker
consumes it atomically when starting one run; the run owns its participant set, checked
again on every transfer/commit. Use the ephemeral generation for cloud-only names,
retain ordinary named grants for LAN membership on that run. A completed or cancelled
run, superseded document, expired lease, or revoked participant cannot authorize another
scene. A warm machine may serve another shot only via a new authorized operation within
that scope. A different session needs another scoped lease. Pending and paired cloud
leases keep the broker active; an upgrade either drains then fences them or loses them
on restart; the reaper returns the machines. No watch multiplexing over cloud links.
A lost ACK cannot redeem twice: only a separate authenticated resume using the worker's
own key may resume; otherwise destroy on cold-start timeout. Fail closed for unsupported
cohorts (e.g. native CPU home and GPU-only worker); no false mixed-ABI admission.

**Billing scope and custody.** Bind registration to the private canonical state root,
runtime, random ledger ID, operator-declared dedicated funded project and a one-way
credential fingerprint. Reject aliases sharing that funding scope, changed credentials,
mismatched roots and a missing ledger. Serialize installation changes under a separate
config-root lock. No dynamic selection of a different billing account from a preset.
An operator must bind an independent project-level/prepaid spending ceiling during
installation. Recheck this binding before admission, not just when parsing setup. Use
a reaper-start handshake before first create. Restrict provider key variable names to
a dedicated prefix. Capture keys in the single-threaded CLI before any unrelated work,
remove them from the environment before starting daemons, extensions or session code;
give the reaper only its bound credential and a minimal environment. Worker bootstrap
uses a clean environment allowlist: no inherited provider-injected account credentials,
service mounts or ambient tokens. Account and worker image must allow this deployment;
no privileged mode, host control socket, injected SSH/admin key or cloud IAM role.

**Deployment envelope.** Use a single isolated GPU/VM or container exposing only the
assigned GPU, device files and a matching `/proc/driver/nvidia/gpus` view. Require
unprivileged nested user/mount, IPC, network and PID namespaces, proc mount, seccomp,
read-only libraries, local scratch and one verified driver. NVIDIA discovery must map
the actual assigned minor (not assume card 0); refuse ambiguous or unisolated topologies
and failed reference renders. Do not weaken the Linux sandbox to support a restricted
provider. A provider preset identifies a desired SKU and API shape, not a certification
of every host. Require explicit compatible-runtime attestation at setup; readiness
failure triggers bounded cleanup. The Docker image is for this profile, not a substitute
for containment. Each built-in needs a paid deployment canary before production rollout.

**API semantics.** Use generated unique `name` on Runpod and Shadeform, `labels` on HF;
correlate these with the exact pre-committed launch tag. Reject partial pages, including
HTTP Link next pages; never follow a response URL. Shadeform requires `shade_cloud:true`
and a retryable pending-delete state on 409. Jobs cancellation is POST, not DELETE;
limit scheduling time and total attempt timeout so they fit the lease. Private provider
responses can echo bootstrap environment: no body or error logging. Bootstrap data
is visible to trusted infrastructure admins. Never put an account key in an instance.
The five-minute redemption window bounds startup; readiness times out at that boundary.
A backend too slow to join must be torn down. Limit WAN staging by bounded BKU1 credit
windows, per-run relay byte ceiling and existing transfer deadlines. Receipts distinguish
CAS hits, transferred bytes and worker contributions. Relay is a fallback, not an SLA.
