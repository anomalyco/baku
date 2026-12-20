# Native scene sessions

`ba-core` is a host library. A scene, its authoring file and a running
renderer have separate lifetimes. Neither the broker nor the worker needs
the input file after import.

```rust,no_run
use ba_core::{SceneStore, CoreBroker, blend_bridge::*, cycles_live::LiveConfig,
              geonodes_bridge::evaluate_stack};
use ba_geonodes_gpu::{Engine, Modifier, Subsurf};
use ba_scene_graph::Scene;
use std::{path::PathBuf, time::Duration};

fn evaluate() -> anyhow::Result<()> {
    let mut store = SceneStore::new(Scene::default().build()?);
    let loaded = load_blend_to_store("input.blend", &mut store)?;
    let id = loaded.sidecar.object_id("Tri").expect("mesh object");
    let broker = CoreBroker::start_stores([("shot".into(), store.clone())])?;
    let session = broker.session("shot").unwrap();
    let live = session.start_cycles(LiveConfig::new(
        PathBuf::new(), 640, 480, vec![1, 4, 16],
    ))?;
    let edit = evaluate_stack(&store, loaded.revision, id, &Engine::gpu()?,
        &[Modifier::Subsurf(Subsurf { levels: 1, simple: true })])?;
    let frame = live.recv_timeout(Duration::from_secs(30))?;
    assert_eq!(frame.revision, edit.revision);
    save_store_to_blend(&store, edit.revision, &loaded.sidecar, "edited.blend")?;
    Ok(())
}
```

* `SceneStore` in **ba-core** wraps the BSG1 entity editor. Ordinary edits
  retain its optimistic disjoint-writer rebase. `scene::rebuild` and
  `publish` replace resource directories from one exact base. A racing
  writer invalidates the evaluation. Subscriptions and pinning span these
  editor changes. History is retained for the life of the store. The v1
  graph API only retags through empty commits, so whole-resource publication
  costs a scene rebuild plus work proportional to the revision number.
* Load into the core store to share changes. A bare
  `ba_scene_graph::SceneStore` is also accepted for initialization only,
  before cloning or subscribing. Use `CoreBroker::start_stores` to share an
  existing store, or `Session::store` to evaluate inside an existing session.
* `evaluate_stack` accepts the typed modifier list; `evaluate_graph` and
  `try_evaluate_graph` build a typed DAG from the pinned input. These are
  explicit evaluation calls. Saved Blender modifier stacks and node groups
  remain in the sidecar; loading a file does not execute them. A resident
  backend can still use host topology planning. Realize instances before
  writing them into a single authoring mesh.
* Use `Session::start_cycles` with a trusted packaged executable. An empty
  path enables discovery, including `BA_CORE_CYCLES_WORKER` and
  `BA_CYCLES_WORKER`. A session shares one receiver; distribute its owned
  frames to consumers as needed. Each worker control message references a
  full immutable descriptor and aligned arena. Cycles uses the slab hashes
  for incremental sync. Pending requests and old previews can be superseded.
  The worker profile (one camera, AgX, static triangle meshes and supported
  shader registry) is documented in `native/ba-cycles-worker/LIVE.md`.
* A sidecar retains the decoded SDNA file. Unchanged exports preserve all
  uncompressed bytes. Transform and supported socket edits patch only the
  affected blocks. Topology replacement uses compatible 64-bit little-endian
  5.3 `AttributeStorage`; it regenerates the evaluated streams, not arbitrary
  authoring attributes. The importer handles explicit float normals and
  sharp-edge fans; nonzero encoded short-pair custom normals are rejected.
  Saving with `None` uses the narrower 5.3
  `ba_blend::writer::Scene` profile (mesh instances, one camera, one point
  light and Principled/procedural materials). Keep the original when UI,
  other authoring data or arbitrary node arrangements matter.
* The evaluated shader graph is the pinned BSG1 subset. It folds constant
  Mix inputs and represents Emission with Principled emission inputs.
  Unsupported links, procedural world inputs and missing images retain their
  authoring data and use defaults for evaluation. PNGs must be packed or
  relative to the document directory. This is not a full Blender depsgraph.

Run the native tests and the separate dev-76 oracle using
[`tear/PROPERTIES.md`](../../tear/PROPERTIES.md#native-blend-loop-mbt_native_e2e).

## Live sessions and tandem writes

A host gives a local client `broker.client(name, false)` for observation,
`broker.client(name, true)` for interactive editing, or `broker.agent(name)`
for a trusted agent. `Client::uri` describes the Unix socket or pipe.
`Client::live(id, Call::ListSessions)?.recv()?` returns just the session
in scope. `active_actors` lists writers seen in the last five minutes.
`Subscribe` sends `Ready` with the pinned cursor, then ordered revision
deltas and any `UiFieldSuperseded` notices for that revision. Use the
entity ID and `previous_value` to offer a compensating edit against that
revision. There is no need to roll the whole scene back. The existing
shared-memory renderer path and the original snapshot/watch calls remain
available.

Use `Session::commit_as` for host-selected roles. A free-form actor name
is never authority. `Session::agent_batch` optionally reserves `(Id, field)`
pairs until the guard drops. An agent can commit without a reservation:
disjoint writes merge; only a collision against an intervening interactive
writer gives the agent priority. Conflicts with other agents, deleted IDs
and whole-document replacement still fail atomically. `external_edits`
is omitted in the absence of other writers. Repeated changes by one actor
collapse to a sorted set of display names and fields at the latest revision.
Names are for display only; address edits by stable IDs.

The optional `remote/` workspace links the same session and BKU1 codec
to iroh. Run `cargo test --release --locked --manifest-path crates/ba-core/remote/Cargo.toml`
from the repository root. The separate workspace keeps networking
dependencies out of the local coordinator's build.

A remote host passes a dedicated iroh endpoint and the existing
`broker.session(name)` handles to `ba_core_iroh::RemoteServer::start`.
Use `Grant::issue(endpoint.secret_key(), peer_id, name, actor, role, rights, ttl)`
on the host. Deliver the signed bytes to that peer. Keep the endpoint key
on the host. A client calls `RemoteClient::connect` with its own endpoint,
the host's `EndpointAddr` (or `peer("iroh://…")?` with discovery enabled),
session name and grant. Each stream carries a u32 LE grant length, the
signed grant and a single token-free BKU1 request followed by FIN. Replies
use the same request ID. Dropping the subscription stops that stream.

* `Watch` permits deltas, viewport and read-only slab fetches; `Edit` permits
  commits; `Render` permits frame and slab reads. `FarmAdmin` is a separate
  right, not an implicit scene edit or render grant. This endpoint exposes
  no farm management operations. Every valid grant can list its own session.
* Start a `Subscribe` stream before fetching the initial snapshot. Use the
  revision in `Ready` with `SlabCache::fetch`; subsequent fetches transfer
  only missing BSG1 slabs. The cache holds up to 256 MiB of payloads; this
  profile supports individual slabs up to 128 MiB. Treat heartbeats as idle.
* `Viewport` is latest-only. An attached viewer consumes the live renderer's
  milestones or externally published frames. PNG preserves RGBA8 at every
  milestone. Bandwidth depends on scene noise and resolution; the frame
  budget is measured at 320×180. The raw local receiver stays independent.
