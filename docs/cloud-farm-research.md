# Renting GPU render workers — 18 December 2026

Research scope: public API documentation, published schemas, the public HF hardware
catalog, and Baku `6891622e`. No paid instances, production API keys or claims about
current capacity. This is a shortlist by usefulness to a Blender farm, **not** a market
share ranking. A GPU in a catalog is not proof of OptiX, UDP reachability, a compatible
host driver or permission to run Baku's Linux sandbox. Measure cold start from create to
**farm credit**, not to a provider's `running` state.

## Provider shortlist

| Provider | Provision / return | What matters to this farm |
| --- | --- | --- |
| **[Runpod](https://docs.runpod.io/api-reference-v2/pods/create-a-pod)** | Bearer, `api.runpod.io/v2`; `POST /pods`, list/get, `DELETE /pods/{id}`. Custom image, `gpu.id/count`, `env`, disk, optional data centers. [Catalog](https://docs.runpod.io/api-reference-v2/catalog/get-a-gpu-type) lists single-GPU USD/hour by cloud. | Good fit for RTX 4090/5090 and L40S, subject to stock. Use v2, **not** deprecated v1, no queue, no ports, no persistent volumes. [stopAt](https://docs.runpod.io/pods/pod-lifecycle) releases GPU usually within ~90 s, not an atomic delete. Set restart policy explicitly. Container disk is disposable. |
| **[Shadeform](https://docs.shadeform.ai/api-reference/instances/instances-create)** | `X-API-KEY`; `/v1/instances/types`, `POST /v1/instances/create`, `/{id}/info`, `POST /{id}/delete`. `launch_configuration.docker_configuration` wraps image and envs. | One API across clouds. Match `cloud`, region and `shade_instance_type`; [on-demand price is cents/hour](https://docs.shadeform.ai/api-reference/instances/instances-types), spot can also be listed. `auto_delete.date_threshold` and `spend_threshold`; delete can conflict during creation. Never equate VM active with container ready. |
| **[Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-reference)** | Bearer; `POST /api/jobs/{namespace}`, list by label, get by ID, `POST /cancel` on the job. [OpenAPI](https://huggingface.co/.well-known/openapi.json) defines Docker, secrets, scheduling timeout, attempt count and per-attempt timeout. | Explicit bounded single-attempt compute, no VM setup. [Public hardware](https://huggingface.co/api/jobs/hardware) returned L4 24 GB `l4x1` 13,333 and L40S 48 GB `l40sx1` 30,000 micro-USD **per minute**. Account for rounding; verify [job networking](https://huggingface.co/docs/hub/jobs-configuration) and nested sandbox availability before use. |
| [Vast.ai](https://docs.vast.ai/api-reference/search/search-offers) | Search verified rentable single-GPU fixed-price offers, then [PUT /api/v0/asks/{offer_id}/](https://docs.vast.ai/api-reference/instances/create-instance), Docker image, label, disk, env; list, destroy. | Attractive consumer RTX supply. Price includes more than GPU: disk, network and interruption matter. [Host may extend rental expiry](https://docs.vast.ai/guides/reference/faq/instances); `onstart`, a bid and guest shutdown do not enforce a renter's deadline. Require a separately bounded gateway. Verified does not mean confidential. |
| [Voyager](https://docs.voyager.so/api/machines/reference) | [Schema](https://api.voyager.so/v1/openapi.json): bearer, `POST /v1/machines` + UUID idempotency key, get/wait, `DELETE /v1/machines/{id}`. `render` RTX PRO 6000, `render-lite` L4, `compute` H100. | Strong render fit. Prefer `budget_credits`/`budget_ceiling_credits`; do not confuse credits with USD. Idle timeout does not stop a busy GPU. Budget sampling is not instantaneous. A ready machine still needs private bootstrap: use a gateway to run a pinned snapshot and deliver a pipe, never a token in command text. |
| [Lambda](https://docs.lambda.com/api/cloud) | `/api/v1/instance-types` gives cents/hour **per instance**, then `/instance-operations/launch` and `/terminate`. `region_name`, `instance_type_name`, SSH key, optional image and [cloud-init](https://docs.lambda.com/products/instances/launching-instance/). | VM control and local scratch, but no verified hard create deadline. Cloud-init is observable; do not put a ticket or key in it. |
| [Prime Intellect](https://docs.primeintellect.ai/api-reference/pods/get-pods) | Aggregated inventory. `/api/v1/pods/` pages and history, get by UUID, [delete](https://docs.primeintellect.ai/api-reference/pods/delete-pod). | Do not infer create or hard timeout support from old SDK fields or hosted-training billing. Require a verified current launch contract, unique ownership and finite lease. |
| [Modal](https://modal.com/docs/guide/sandbox-lifecycle) | GPU Sandbox SDK, image and filesystem snapshots, timeout up to 24 h and idle timeout. | Good warm-pool primitives. SDK-only lifecycle needs a gateway. Verify [outbound policy](https://modal.com/docs/guide/outbound-policies) for UDP and relay WebSockets. Snapshots must exclude credentials, worker identity and project data. |
| [TensorDock](https://dashboard.tensordock.com/api/docs) | v2 instances, host/location selection, storage and structured `cloud_init`. | Marketplace VM with configurable storage; host trust and network differ. No confirmed immutable lifetime or total-spend limit. Use prebuilt VM/service plus independent termination. |
| [CoreWeave](https://docs.coreweave.com/) / enterprise pools | CKS node pools plus Kubernetes Jobs, GPU requests, `activeDeadlineSeconds`, `backoffLimit: 0`, ephemeral storage and secrets. | A Job deadline does not return a paid node. Pair with autoscaler, quota and independent billing policy. [Hyperstack](https://docs.hyperstack.cloud/docs/api-reference/introduction/) uses flavors and VM `user_data`; [Nebius](https://docs.nebius.com/) separates disks/node groups; [Vultr](https://www.vultr.com/api/) uses plan, region and startup data. Verify attached disk cleanup. |

A public Shadeform inventory check on 18 December returned an available Massed Compute L40S
in `desmoines-usa-1` (48 GB, 98 cents/hour), plus RTX 4090 in Oslo and A100 80 GB in
Montréal. These are placement examples, not reserved stock.

The first three have a documented HTTP Docker path, a price source, initial expiry controls
and inspectable per-instance identity. A crew needs **one** provider account, not all three.
Commercial APIs can change. Price ceilings are policy, not promises of a particular offer.
OptiX needs an appropriate NVIDIA host stack including `libnvoptix`, and compatible shader
binaries. High memory or CUDA support alone does not imply RT cores. A managed container
may forbid user namespaces or the required device/driver views; refuse that lane rather
than weakening isolation. A paid canary must verify these prerequisites on each intended SKU.

## What carries over from production farms

[Deadline Cloud](https://docs.aws.amazon.com/deadline-cloud/latest/userguide/) separates
queues, fleets, task attempts and budgets; a budget notification is not a transactional
cutoff. [Conductor](https://docs.conductortech.com/) separates asset transfer and
submission. [Flamenco](https://flamenco.blender.org/development/flamenco-api/) illustrates
a manager assigning tasks to workers with explicit state. [SheepIt](https://www.sheepit-renderfarm.com/)
has a different trust model (volunteer machines and restrictions on executable content).
[GarageFarm](https://garagefarm.net/) and [Ranch](https://ranchcomputing.com/prices) offer
packaging/sync and queue tiers or prepaid capacity. Their public products are not evidence
of a particular internal deduplication or preemption algorithm.

For Baku the unit of rental is a **lane**, not a job. Reuse `ba-farm`'s verified BLAKE3
store on a live worker; do not upload a duplicate bundle to an unrelated bucket. Keep
`ba-commands` sealing, `ba-daemon` sandbox, lease epochs, requeue and home receipts.
Existing [cross-OS measurements](../CROSS-OS-VALIDATION.md) show why "warm" does not imply
zero bytes: immutable leaves hit while newly serialized scene bytes may change.

## Key findings from cross-review

* Treat a lost create response as money potentially spent. Write intent before sending,
  use independent cleanup and require a terminal observation before releasing capacity.
* `stop`, container exit, worker revoke, idle timeout and instance deletion are different
  operations. Never rely on a worker to enforce billing. A vendor account must independently
  bound financial exposure, including costs the catalog omits.
* Do not reuse a seed as a join token: a replay could impersonate the worker on resume.
  Bind one redemption to a worker-minted endpoint. Keep operator credentials off workers.
* Test a blocked direct path separately. iroh relay must be enabled at both ends; it is
  not an unlimited free data plane. Verify image pull, DNS, outbound paths, GPU probe,
  sandbox, asset egress, output integrity and deletion on a funded canary before scaling.

See [the architecture](cloud-farm-architecture.md) for the trust and billing boundaries.

### Voyager gateway mapping

The [live schema](https://api.voyager.so/v1/openapi.json) exposes a useful rate lock:
`GET /machines/quote` then `max_credits_per_minute` on create (409 if exceeded).
A gateway can combine that with a private `from_snapshot`, per-lease `tags`,
`budget_credits`, `budget_ceiling_credits`, and explicit `idle_timeout`. Its
`image` is a Voyager family or pin (e.g. `creative@29`), not an arbitrary OCI URL.
After readiness, use `POST /machines/{machine}/run` with fixed argv, the ticket in
`env`, `wait:false` and bounded timeout. Keep a deadline outside that guest and
release with DELETE even after job failure or machine replacement; never automatically
re-run a consumed invitation. The gateway must supply the credit-to-USD conversion,
including any applicable tier, and return one immutable lease ID. This is an integration
recipe, not a claim that the vanilla Docker templates can address Voyager directly.
