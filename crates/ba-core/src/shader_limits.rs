//! Cycles' fixed shader limits, explained per material.
//!
//! Upstream Cycles compiles two limits into its kernels: [`MAX_CLOSURE`] closures per shading
//! point and [`SVM_STACK_SIZE`] stack slots per shader. Past either it only writes one line to
//! its log, without naming the material, and renders on. [`Ledger`] turns those lines into
//! warnings that name the material, what happened to the image and the fix. Nothing here caps
//! or refuses a render.

use crate::cycles_live::{LiveRenderer, StagedInput};
use crate::scene;
use anyhow::{Context, Result, bail};
use ba_scene_graph::{
    Camera, Entity, H, Id, MaterialGraph, Mesh, NULL, Resources, Scene, Snapshot,
    shader::{LinkKind, Value},
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// `MAX_CLOSURE` in Cycles' `kernel/types.h`.
const MAX_CLOSURE: u32 = 64;
/// `SVM_STACK_SIZE` in Cycles' `kernel/svm/types.h`.
const SVM_STACK_SIZE: u64 = 255;
/// Slots a node can hold for unlinked inputs while it runs, on top of the linked values
/// [`stack_slots`] sums.
const NODE_TEMPORARIES: u64 = 48;
/// Suspects named when the culprit cannot be told apart.
const SUSPECTS: usize = 3;
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

const CLOSURE_FIX: &str = "Fix: mix base color, roughness, and normal inputs before a single Principled BSDF instead of chaining Mix Shader / Add Shader across multiple Principled BSDF nodes.";
const STACK_FIX: &str = "Fix: simplify or share intermediate texture/math nodes so fewer values stay live at once (keep per-material live values under 255).";

/// Limit messages found in a worker's stderr.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Notices {
    /// `(used, limit)` of the largest shader.
    closures: Option<(u32, u32)>,
    stack: bool,
}

impl Notices {
    /// Read whole lines of worker stderr (`scene/scene.cpp` and `scene/svm.cpp` print these).
    pub fn read(&mut self, text: &str) {
        for line in text.lines() {
            if let Some((_, counts)) = line.split_once("Maximum number of closures exceeded: ")
                && let Some((used, limit)) = counts.split_once('>')
                && let (Ok(used), Ok(limit)) = (used.trim().parse(), limit.trim().parse())
            {
                self.merge(Self {
                    closures: Some((used, limit)),
                    stack: false,
                });
            } else if line.contains("out of SVM stack space") {
                self.stack = true;
            }
        }
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.closures = self.closures.max(other.closures);
        self.stack |= other.stack;
    }

    pub(crate) fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Owner {
    Material(Id),
    World,
    Light,
}

/// One shader the worker compiles for a snapshot.
#[derive(Clone, Debug)]
struct Shader {
    owner: Owner,
    /// The object or light using it, for a shader without a name of its own.
    user: Option<String>,
    hash: H,
    graph: MaterialGraph,
    closures: u32,
    slots: u64,
}

impl Shader {
    fn new(s: &Snapshot, owner: Owner, user: Option<String>, hash: H) -> Option<Self> {
        let bytes = s.bytes(hash)?;
        let strings: H = bytes.get(32..64)?.try_into().ok()?;
        let graph = MaterialGraph::decode(bytes, s.bytes(strings)?).ok()?;
        Some(Self {
            owner,
            user,
            hash,
            closures: closures(s, &graph),
            slots: stack_slots(&graph),
            graph,
        })
    }

    fn may_overflow_stack(&self) -> bool {
        self.slots + NODE_TEMPORARIES > SVM_STACK_SIZE
    }

    fn displaced(&self) -> bool {
        self.graph
            .links
            .iter()
            .any(|l| l.dst == 0 && l.inlet == "displacement")
    }

    /// Node types and wiring without values, so an animated value keeps its verdict.
    fn shape(&self) -> H {
        let mut h = blake3::Hasher::new();
        for (id, node) in &self.graph.nodes {
            h.update(&id.to_le_bytes()).update(node.ty.as_bytes());
        }
        for l in &self.graph.links {
            h.update(&l.src.to_le_bytes())
                .update(l.out.as_bytes())
                .update(&l.dst.to_le_bytes())
                .update(l.inlet.as_bytes());
        }
        h.finalize().into()
    }

    fn label(&self, names: &HashMap<Id, String>) -> String {
        match (self.owner, &self.user) {
            (Owner::Material(id), user) => match (names.get(&id), user) {
                (Some(name), _) => format!("material '{name}'"),
                (None, Some(user)) => format!("the material on object '{user}'"),
                (None, None) => "an unnamed material".into(),
            },
            (Owner::World, _) => "the world shader".into(),
            (Owner::Light, Some(user)) => format!("the shader of light '{user}'"),
            (Owner::Light, None) => "a light shader".into(),
        }
    }
}

/// The nodes that reach the output, each with how many copies of it Cycles keeps: bump evaluates
/// its height three times, and displacement also drives a three-tap bump.
fn reachable(graph: &MaterialGraph) -> BTreeMap<u32, u64> {
    let mut incoming: HashMap<u32, Vec<&ba_scene_graph::shader::Link>> = HashMap::new();
    for link in &graph.links {
        incoming.entry(link.dst).or_default().push(link);
    }
    let mut copies = BTreeMap::new();
    let mut stack = vec![(0, 1u64)];
    while let Some((id, n)) = stack.pop() {
        if copies.get(&id).is_some_and(|&seen| seen >= n) {
            continue;
        }
        copies.insert(id, n);
        for link in incoming.get(&id).into_iter().flatten() {
            let factor = match (id, link.inlet) {
                (0, "displacement") => 4,
                (_, "height") if graph.nodes.get(&id).is_some_and(|n| n.ty == "bump") => 3,
                _ => 1,
            };
            stack.push((link.src, n.saturating_mul(factor)));
        }
    }
    copies.remove(&0);
    copies
}

/// Separate surface and volume closure totals of one material graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClosureCounts {
    /// Surface closures (BSDFs, BSSRDFs, surface emission, transparent/translucent).
    pub surface: u32,
    /// Volume closures (absorption, scatter, Principled Volume, coefficients, carried media).
    pub volume: u32,
    /// Conservative Cycles 5.3 sum of every closure in the graph.
    pub total: u32,
    /// Cycles main separate-volume count: `max(surface, min(volume, MAX_CLOSURE))`.
    pub cycles_main: u32,
}

/// Closure counts for `graph`, splitting surface and volume closures.
pub fn closure_counts(s: &Snapshot, graph: &MaterialGraph) -> ClosureCounts {
    let mut surface = 0u32;
    let mut volume = 0u32;
    for id in reachable(graph).keys() {
        if let Some(node) = graph.nodes.get(id) {
            let (count, is_volume) = closure_weight(s, graph, *id, node);
            if is_volume {
                volume = volume.saturating_add(count);
            } else {
                surface = surface.saturating_add(count);
            }
        }
    }
    ClosureCounts {
        surface,
        volume,
        total: surface.saturating_add(volume),
        cycles_main: surface.max(volume.min(MAX_CLOSURE)),
    }
}

/// Total conservative closure count of `graph` (Cycles 5.3 sum).
pub fn graph_closure_count(s: &Snapshot, graph: &MaterialGraph) -> u32 {
    closure_counts(s, graph).total
}

/// The count `ShaderGraph::get_num_closures` makes in Cycles.
fn closures(s: &Snapshot, graph: &MaterialGraph) -> u32 {
    reachable(graph)
        .keys()
        .filter_map(|id| Some((id, graph.nodes.get(id)?)))
        .map(|(&id, node)| closure_weight(s, graph, id, node).0)
        .sum()
}

/// Closures a single node contributes, and whether they are volume closures.
fn closure_weight(
    s: &Snapshot,
    graph: &MaterialGraph,
    id: u32,
    node: &ba_scene_graph::shader::Node,
) -> (u32, bool) {
    match node.ty {
        "mix_closure" | "add_closure" => (0, false),
        "principled_bsdf" => (12, false),
        "absorption_volume" | "scatter_volume" | "principled_volume"
        | "volume_coefficients" => (32, true),
        "subsurface_scattering" => (3, false),
        "glass_bsdf" | "metallic_bsdf" | "principled_hair_bsdf" => (2, false),
        "glossy_bsdf"
            if matches!(node.params.get("distribution"), Some(Value::Enum(d)) if d == "multi_ggx") =>
        {
            (2, false)
        }
        "emission" => match carried_closure_kind(s, graph, id) {
            Some(1..=3) => (32, true),
            Some(4) => (2, false),
            _ => (1, false),
        },
        _ => (
            u32::from(
                node.output_names()
                    .iter()
                    .any(|out| node.output_kind(out) == Some(LinkKind::Closure)),
            ),
            false,
        ),
    }
}

/// An emission node can stand in for a closure the graph carries as an asset
/// (`blend_bridge/shader_closure.rs`); the worker restores it before Cycles counts.
fn carried_closure_kind(s: &Snapshot, graph: &MaterialGraph, emission: u32) -> Option<u32> {
    graph
        .links
        .iter()
        .find(|l| l.dst == emission && l.inlet == "color")
        .and_then(|l| graph.nodes.get(&l.src))
        .into_iter()
        .flat_map(|marker| marker.params.values())
        .find_map(|value| match value {
            Value::Asset(hash) => {
                let bytes = s.bytes(*hash)?;
                bytes.starts_with(b"BACL000").then(|| bytes.get(8..12))?
            }
            _ => None,
        })
        .map(|kind| u32::from_le_bytes(kind.try_into().expect("four bytes")))
}

/// Stack slots of every linked value together: what the graph would need with all of them live
/// at once. Cycles frees values it no longer needs, so its own peak is lower.
pub fn graph_stack_slots(graph: &MaterialGraph) -> u64 {
    stack_slots(graph)
}

/// Stack slots of every linked value together: what the graph would need with all of them live
/// at once. Cycles frees values it no longer needs, so its own peak is lower.
fn stack_slots(graph: &MaterialGraph) -> u64 {
    let size = |kind| match kind {
        Some(LinkKind::Color | LinkKind::Vector) => 3,
        Some(LinkKind::Float | LinkKind::Integer) => 1,
        Some(LinkKind::Closure) | None => 0,
    };
    let copies = reachable(graph);
    let mut seen = HashSet::new();
    let mut slots = 0u64;
    for link in &graph.links {
        let (Some(&n), Some(src)) = (copies.get(&link.src), graph.nodes.get(&link.src)) else {
            continue;
        };
        let out = src.output_kind(link.out);
        let mut need = 0;
        if seen.insert((link.src, link.out)) {
            need += size(out);
        }
        match graph.nodes.get(&link.dst) {
            // Every closure input of a mix carries a weight.
            Some(_) if out == Some(LinkKind::Closure) => need += 1,
            // A mismatched link gets a conversion node.
            Some(dst) if size(dst.input_kind(link.inlet)) != size(out) => {
                need += size(dst.input_kind(link.inlet));
            }
            _ => {}
        }
        slots = slots.saturating_add(n.saturating_mul(need));
    }
    slots
}

fn entity_name(s: &Snapshot, entity: &Entity) -> Option<String> {
    scene::decode_string(s.bytes(entity.name)?, "entity name").ok()
}

/// Every shader in use: one entry per material, world, or light, even when two owners
/// share an identical graph hash.
fn shaders(s: &Snapshot) -> Vec<Shader> {
    let root = s.root_record();
    let actors = crate::cycles_live::render_view_actors(s);
    let mut users: BTreeMap<Id, Option<String>> = BTreeMap::new();
    for entity in scene::entities(s) {
        if !actors.contains(&entity.id)
            && (entity.visibility == 0 || entity.geometry == [0; 16])
        {
            continue;
        }
        let slots = if entity.override_slots == NULL {
            s.mesh(entity.geometry).map(|mesh| mesh.slots)
        } else {
            Some(entity.override_slots)
        };
        for id in slots
            .and_then(|slots| s.bytes(slots))
            .into_iter()
            .flat_map(|rows| rows.as_chunks::<16>().0)
        {
            users.entry(*id).or_insert_with(|| entity_name(s, &entity));
        }
    }
    // Point clouds and particle strands name their material in the asset header.
    let headers: Vec<&[u8]> = scene::ids(s, root.assets)
        .filter_map(|id| s.asset(id))
        .filter(|data| data.starts_with(b"BAPCLD") || data.starts_with(b"BAPHAR"))
        .filter(|data| {
            let Some(bytes) = data.get(8..24) else {
                return true;
            };
            let Ok(id): Result<Id, _> = bytes.try_into() else {
                return true;
            };
            s.entity(id)
                .is_none_or(|entity| entity.visibility != 0 || actors.contains(&id))
        })
        .map(|data| &data[..data.len().min(128)])
        .collect();
    let mut found = Vec::new();
    for (id, hash) in s.directory_hashes(root.materials).unwrap_or_default() {
        let user = match users.remove(&id) {
            Some(user) => user,
            None if headers.iter().any(|h| h.windows(16).any(|w| *w == id)) => None,
            None => continue,
        };
        found.push((Owner::Material(id), user, hash));
    }
    found.push((Owner::World, None, s.world().shader));
    for light in scene::ids(s, root.lights).filter_map(|id| s.light(id)) {
        let user = s.entity(light.entity).and_then(|e| entity_name(s, &e));
        found.push((Owner::Light, user, light.shader));
    }
    found
        .into_iter()
        .filter(|(_, _, hash)| *hash != NULL)
        .filter_map(|(owner, user, hash)| Shader::new(s, owner, user, hash))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Limit {
    Closures { used: u32, limit: u32 },
    Stack,
}

/// A limit the worker reported and the shaders behind it.
#[derive(Clone, Debug)]
struct Finding {
    limit: Limit,
    shaders: Vec<Shader>,
    /// Whether `shaders` are known to be over the limit, or only the likeliest.
    certain: bool,
}

impl Finding {
    fn suspects(limit: Limit, all: &[Shader], weight: impl Fn(&Shader) -> u64) -> Self {
        let mut shaders = all.to_vec();
        shaders.sort_by_key(|s| std::cmp::Reverse(weight(s)));
        shaders.truncate(SUSPECTS);
        Self {
            limit,
            shaders,
            certain: false,
        }
    }

    /// The part of this finding that still holds for the shaders now in use. The worker only
    /// reports a shader when it compiles it, so a warm render of the same material is silent.
    fn still_in_use(&self, all: &[Shader]) -> Option<Self> {
        let mut shaders = self.shaders.clone();
        shaders.retain(|s| {
            all.iter().any(|now| {
                now.hash == s.hash
                    && now.owner == s.owner
                    && (now.owner != Owner::Light || now.user == s.user)
            })
        });
        let limit = match self.limit {
            Limit::Closures { limit, .. } if self.certain => Limit::Closures {
                used: shaders.iter().map(|s| s.closures).max()?,
                limit,
            },
            other => other,
        };
        (!shaders.is_empty()).then_some(Self {
            limit,
            shaders,
            certain: self.certain,
        })
    }

    fn text(&self, names: &HashMap<Id, String>) -> String {
        let labels: Vec<String> = self.shaders.iter().map(|s| s.label(names)).collect();
        let (who, exceeds) = match labels.as_slice() {
            [] => ("a shader in this scene".to_owned(), "exceeds"),
            _ if !self.certain => (
                format!(
                    "a shader in this scene (most likely {})",
                    labels.join(", then ")
                ),
                "exceeds",
            ),
            [one] => (one.clone(), "exceeds"),
            [rest @ .., last] => (format!("{} and {last}", rest.join(", ")), "exceed"),
        };
        let who = who[..1].to_uppercase() + &who[1..];
        match self.limit {
            Limit::Closures { used, limit } => format!(
                "{who} {exceeds} Cycles' shader closure limit ({used} > {limit} closures): Cycles keeps at most {limit} closures at each shading point and drops the rest, so shading layers can be missing from the image. The limit is compiled into upstream Cycles' render kernels; no scene or Baku setting raises it. {CLOSURE_FIX}"
            ),
            Limit::Stack => {
                let part = if self.shaders.iter().any(Shader::displaced) {
                    " (when only its displacement or bump overflows, Cycles skips that part instead)"
                } else {
                    ""
                };
                format!(
                    "{who} {exceeds} Cycles' shader stack (SVM stack > {SVM_STACK_SIZE} slots): Cycles skips shading and renders the surface black{part}. The limit is compiled into upstream Cycles' render kernels; no scene or Baku setting raises it. {STACK_FIX}"
                )
            }
        }
    }
}

/// What the worker has reported about the shaders of one engine or renderer.
#[derive(Debug, Default)]
pub struct Ledger {
    closures: Option<Finding>,
    stack: Option<Finding>,
    /// Whether a graph shape overflows the stack.
    shapes: BTreeMap<H, bool>,
    /// Graphs [`Self::check`] has compiled.
    checked: BTreeSet<H>,
    pending: Vec<Finding>,
}

impl Ledger {
    /// Collect what `live`'s worker reported while it rendered `snapshot`.
    pub fn observe(&mut self, live: &LiveRenderer, snapshot: &Snapshot) {
        self.record(live.take_shader_limits(), snapshot, |suspects| {
            compile(live.binary(), snapshot, suspects)
        });
    }

    /// The same for a one-shot worker's stderr.
    pub(crate) fn observe_stderr(&mut self, stderr: &[u8], snapshot: &Snapshot, worker: &Path) {
        let mut fresh = Notices::default();
        fresh.read(&String::from_utf8_lossy(stderr));
        self.record(fresh, snapshot, |suspects| {
            compile(worker, snapshot, suspects)
        });
    }

    /// For frames another machine rendered: its worker's log stays there, so compile the shaders
    /// large enough to be over a limit with the local worker, once per graph.
    pub(crate) fn check(&mut self, snapshot: &Snapshot, worker: &Path) {
        let all = shaders(snapshot);
        let large: Vec<&Shader> = all
            .iter()
            .filter(|s| s.closures > MAX_CLOSURE || s.may_overflow_stack())
            .collect();
        let mut fresh = Notices::default();
        if large.iter().any(|s| !self.checked.contains(&s.hash)) {
            match compile(worker, snapshot, &large) {
                Ok(notices) => {
                    fresh = notices;
                    self.checked.extend(large.iter().map(|s| s.hash));
                }
                Err(e) => eprintln!("[baku] shader limit check: {e:#}"),
            }
        }
        self.record(fresh, snapshot, |suspects| {
            compile(worker, snapshot, suspects)
        });
    }

    fn record(
        &mut self,
        fresh: Notices,
        snapshot: &Snapshot,
        compile: impl Fn(&[&Shader]) -> Result<Notices>,
    ) {
        if fresh.is_empty() && self.closures.is_none() && self.stack.is_none() {
            return;
        }
        let all = shaders(snapshot);
        self.closures = match fresh.closures {
            Some((used, limit)) => {
                let limit = Limit::Closures { used, limit };
                Some(over_closures(limit, used, &all))
            }
            None => self.closures.as_ref().and_then(|f| f.still_in_use(&all)),
        };
        self.stack = if fresh.stack {
            Some(self.over_stack(&all, compile))
        } else {
            self.stack.as_ref().and_then(|f| f.still_in_use(&all))
        };
        self.pending
            .extend(self.closures.iter().chain(&self.stack).cloned());
    }

    fn over_stack(
        &mut self,
        all: &[Shader],
        compile: impl Fn(&[&Shader]) -> Result<Notices>,
    ) -> Finding {
        let large: Vec<&Shader> = all.iter().filter(|s| s.may_overflow_stack()).collect();
        if let [only] = large.as_slice() {
            self.shapes.insert(only.shape(), true);
        }
        let mut groups = vec![
            large
                .iter()
                .copied()
                .filter(|s| !self.shapes.contains_key(&s.shape()))
                .collect::<Vec<_>>(),
        ];
        while let Some(group) = groups.pop() {
            if group.is_empty() {
                continue;
            }
            match compile(&group) {
                Ok(notices) if notices.stack && group.len() > 1 => {
                    let (a, b) = group.split_at(group.len() / 2);
                    groups.extend([a.to_vec(), b.to_vec()]);
                }
                Ok(notices) => {
                    for s in group {
                        self.shapes.insert(s.shape(), notices.stack);
                    }
                }
                Err(e) => eprintln!("[baku] shader limit check: {e:#}"),
            }
        }
        let over: Vec<Shader> = large
            .into_iter()
            .filter(|s| self.shapes.get(&s.shape()) == Some(&true))
            .cloned()
            .collect();
        if over.is_empty() {
            return Finding::suspects(Limit::Stack, all, |s| s.slots);
        }
        Finding {
            limit: Limit::Stack,
            shaders: over,
            certain: true,
        }
    }

    /// Warnings since the last call. `names` maps material IDs to names and is only read when
    /// there are any.
    pub fn take_warnings(&mut self, names: impl FnOnce() -> HashMap<Id, String>) -> Vec<String> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let names = names();
        let mut out = Vec::new();
        for finding in self.pending.drain(..) {
            let text = finding.text(&names);
            if !out.contains(&text) {
                out.push(text);
            }
        }
        out
    }
}

/// Cycles logs only the largest count. Our count of that shader must match it before the
/// materials over the limit are named as certain.
fn over_closures(limit: Limit, used: u32, all: &[Shader]) -> Finding {
    let mut shaders: Vec<Shader> = all
        .iter()
        .filter(|s| (MAX_CLOSURE + 1..=used).contains(&s.closures))
        .cloned()
        .collect();
    shaders.sort_by_key(|s| std::cmp::Reverse(s.closures));
    if shaders.first().is_none_or(|s| s.closures != used) {
        return Finding::suspects(limit, all, |s| u64::from(s.closures));
    }
    Finding {
        limit,
        shaders,
        certain: true,
    }
}

/// Compile `shaders` alone, on one small triangle each, with a one-sample 8x8 CPU render, and
/// return what Cycles reports about them.
fn compile(worker: &Path, snapshot: &Snapshot, shaders: &[&Shader]) -> Result<Notices> {
    let mut resources = Resources::reusing(snapshot);
    let mut view = Scene::default();
    for (i, shader) in shaders.iter().enumerate() {
        scene::copy_graph_resources(snapshot, &mut resources, &shader.graph)?;
        let id = (i as u128 + 2).to_le_bytes();
        let x = i as f32;
        view.materials.insert(id, shader.graph.clone());
        view.meshes.insert(
            id,
            Mesh {
                positions: vec![[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]],
                indices: vec![[0, 1, 2]],
                uv: vec![[0., 0.], [1., 0.], [0., 1.]],
                tri_material: vec![0],
                tri_flags: vec![0],
                slots: vec![id],
                ..Default::default()
            },
        );
        let mut entity = Entity::new(id);
        entity.geometry = id;
        view.entities.insert(id, entity);
    }
    let id = 1u128.to_le_bytes();
    let mut eye = Entity::new(id);
    eye.transform[11] = 10.;
    view.entities.insert(id, eye);
    view.cameras.insert(
        id,
        Camera {
            entity: id,
            projection: 1,
            fit: 0,
            lens_mm: 50.,
            sensor_x_mm: 36.,
            sensor_y_mm: 24.,
            shift_x: 0.,
            shift_y: 0.,
            ortho_scale: 1.,
            near: 0.1,
            far: 100.,
            focus_m: 10.,
            fstop: 0.,
            aperture_ratio: 1.,
            blade_rotation: 0.,
            blades: 0,
            options: NULL,
        },
    );
    view.render.camera = id;
    view.render.width = 8;
    view.render.height = 8;
    view.render.samples = 1;
    resources.extend_from(std::mem::take(&mut view.resources));
    view.resources = resources;
    let staged = StagedInput::create(&view.build()?)?;
    let dir = tempfile::tempdir()?;
    let log = dir.path().join("stderr");
    let mut child = Command::new(worker)
        .arg("--scene")
        .arg(&staged.bsg)
        .arg("--arena")
        .arg(&staged.arena)
        .args(["--device", "CPU", "--out-exr"])
        .arg(dir.path().join("out.exr"))
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&log)?)
        .spawn()
        .with_context(|| format!("starting {}", worker.display()))?;
    let deadline = Instant::now() + PROBE_TIMEOUT;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let text = String::from_utf8_lossy(&std::fs::read(&log)?).into_owned();
    let mut notices = Notices::default();
    notices.read(&text);
    if notices.is_empty() && !status.is_some_and(|s| s.success()) {
        let status = status.map_or_else(|| "timed out".to_owned(), |s| s.to_string());
        bail!("Cycles worker {status}: {}", text.trim());
    }
    Ok(notices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_scene_graph::shader::Node;

    #[test]
    fn reads_the_lines_cycles_logs() {
        let mut notices = Notices::default();
        notices.read(
            "session rss=97153024\n\
             00:00.01 | WARNING: Maximum number of closures exceeded: 72 > 64\n\
             00:00.08 | WARNING: Maximum number of closures exceeded: 96 > 64\n\
             00:00.09 | WARNING: Maximum number of closures exceeded: many\n",
        );
        assert_eq!(notices.closures, Some((96, 64)));
        assert!(!notices.stack);
        notices.read(
            "00:00.01 | ERROR: Shader graph: out of SVM stack space, shader \"shader\" too big.",
        );
        assert!(notices.stack);

        let mut other = Notices::default();
        other.read("Out of memory in optix_denoiser\nMaximum closures\n");
        assert!(other.is_empty());
    }

    fn material(id: u8, bsdfs: u32) -> Shader {
        let mut graph = MaterialGraph::principled([0.8; 3]);
        graph.nodes.clear();
        graph.links.clear();
        for node in 1..=bsdfs {
            graph
                .nodes
                .insert(node, Node::named("principled_bsdf").unwrap());
        }
        Shader {
            owner: Owner::Material([id; 16]),
            user: None,
            hash: [id; 32],
            graph,
            closures: 12 * bsdfs,
            slots: 0,
        }
    }

    #[test]
    fn a_count_no_shader_matches_only_lists_suspects() {
        let all = [material(1, 1), material(2, 7), material(3, 6)];
        let limit = |used| Limit::Closures { used, limit: 64 };
        let sure = over_closures(limit(84), 84, &all);
        assert!(sure.certain);
        assert_eq!(
            sure.shaders.iter().map(|s| s.hash[0]).collect::<Vec<_>>(),
            [2, 3]
        );
        // The worker counted a shader this scene does not explain.
        let unsure = over_closures(limit(100), 100, &all);
        assert!(!unsure.certain);
        assert_eq!(unsure.shaders[0].hash, [2; 32]);

        // Fixing the largest material leaves the other one, with its own count.
        let rest = sure.still_in_use(&all[2..]).unwrap();
        assert_eq!(rest.limit, limit(72));
        assert!(sure.still_in_use(&all[..1]).is_none());
    }

    #[test]
    fn identical_graphs_keep_every_owner() {
        let first = material(1, 8);
        let mut second = material(2, 8);
        second.hash = first.hash;
        let shared = first.hash;
        let all = [first, second];
        let sure = over_closures(Limit::Closures { used: 96, limit: 64 }, 96, &all);
        assert!(sure.certain);
        assert_eq!(sure.shaders.len(), 2);
        let names = HashMap::from([
            ([1; 16], "M0".to_owned()),
            ([2; 16], "M1".to_owned()),
        ]);
        let text = sure.text(&names);
        assert!(text.starts_with(
            "Material 'M0' and material 'M1' exceed Cycles' shader closure limit (96 > 64 closures):"
        ));

        // Editing one of two identical-graph materials keeps only the untouched one named.
        let mut edited = material(1, 1);
        edited.hash = [9; 32];
        let mut remaining = material(2, 8);
        remaining.hash = shared;
        let rest = sure.still_in_use(&[edited, remaining]).unwrap();
        assert_eq!(rest.shaders.len(), 1);
        assert_eq!(rest.shaders[0].owner, Owner::Material([2; 16]));
    }

    #[test]
    fn hidden_entity_material_is_not_in_use() {
        let visible = [1u8; 16];
        let hidden = [2u8; 16];
        let mut scene = Scene::default();
        scene
            .materials
            .insert(visible, MaterialGraph::principled([0.8; 3]));
        scene
            .materials
            .insert(hidden, MaterialGraph::principled([0.2; 3]));
        for (entity_id, mesh_id, material, visibility) in [
            ([3u8; 16], [10u8; 16], visible, 63u32),
            ([4u8; 16], [11u8; 16], hidden, 0u32),
        ] {
            scene.meshes.insert(
                mesh_id,
                Mesh {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    indices: vec![[0, 1, 2]],
                    tri_material: vec![0],
                    tri_flags: vec![0],
                    slots: vec![material],
                    ..Default::default()
                },
            );
            let mut entity = Entity::new(entity_id);
            entity.geometry = mesh_id;
            entity.visibility = visibility;
            scene.entities.insert(entity_id, entity);
        }
        let snapshot = scene.build().unwrap();
        let used: Vec<_> = shaders(&snapshot).into_iter().map(|s| s.owner).collect();
        assert!(used.contains(&Owner::Material(visible)));
        assert!(!used.contains(&Owner::Material(hidden)));
    }
}
