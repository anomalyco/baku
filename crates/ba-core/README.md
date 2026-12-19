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
