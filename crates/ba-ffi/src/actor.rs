//! Extension actors: an object bound to an evaluator, a state slot and keyable
//! channels, with the evaluator's output kept as real data-blocks.
//!
//! The binding is one byte property on the object, so it saves with the file and
//! follows undo. `ba-core` calls [`ActorHost`] on every frame change and flush;
//! nothing is evaluated while the fingerprint of frame, state and channels
//! still matches what the document already holds.

use crate::engine::{self, EngineCtx, shim_err};
use crate::ext::native_ext_registry;
use crate::*;
use ba_core::dom::frame_data::{
    self, BINDING_KEY, BoneSampleMap, BoneSpec, DeformSample, EXT_META_KEY, FrameEvaluator,
};
use ba_core::dom::{Handle, Kind, NativeEngine, ShimError};
use ba_data_abi::ext::eval_v3::{
    BA_EXT_ACTOR_PLACED, BA_EXT_ACTOR_RIG, ChannelKind, ChannelValue, EvalOutput, channel_hash,
    decode_eval, encode_inputs_ex,
};
use std::collections::BTreeSet;
use std::path::Path;
use ba_core::engine_abi::ext_meta::{
    ExtProvenance, ExtRequirement, decode_provenance, encode_provenance,
};
use ba_data_abi::ext::native_v2::{
    NativeActorInfo, NativeExtError, NativeExtManifest, host_target_triple,
};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_char;
use std::sync::{Arc, Mutex, PoisonError};

mod bake;
mod bake_cache;
mod channels;
mod library;
mod parts;
pub use bake::*;
pub use channels::*;
pub use library::*;

type DomResult<T> = ba_core::dom::Result<T>;

const BINDING_MAGIC: u32 = 0x5443_4142; // "BACT"

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartKind {
    Mesh,
    Curves,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Part {
    pub name: String,
    pub object: String,
    pub kind: PartKind,
    pub points: u32,
    pub topology: u64,
    /// Digest of attributes and non-look settings, to skip equal writes.
    pub extras: u64,
    /// Whether the evaluator last hid the part; None in a binding that does not say.
    pub hidden: Option<bool>,
    /// Digest of what decides the look (material names, colour, roughness, metallic);
    /// None in an older binding that did not store it separately.
    pub look: Option<u64>,
}

/// The document side of a bound actor.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Binding {
    /// Digest of everything the current parts were computed from; 0 is stale.
    pub applied: u64,
    pub eval_id: String,
    pub slot_id: String,
    /// Channels set or keyed on the object, in first-use order.
    pub channels: Vec<(String, u32)>,
    pub parts: Vec<Part>,
    pub(crate) bake: Option<bake::Bake>,
    /// Parts the scene deleted; omitted until the evaluator stops sending them.
    pub deleted: Vec<(String, PartKind)>,
    /// Parts hidden because the actor itself was hidden (not already hidden by the scene).
    pub actor_hidden: Vec<(String, PartKind)>,
}

fn fail(message: impl Into<String>) -> ShimError {
    ShimError::invalid(message.into())
}

fn failure((_, message): Failure) -> ShimError {
    fail(message)
}

impl Binding {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let u32s = |out: &mut Vec<u8>, v: usize| out.extend((v as u32).to_le_bytes());
        let text = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u32).to_le_bytes());
            out.extend(s.as_bytes());
        };
        out.extend(BINDING_MAGIC.to_le_bytes());
        out.extend(2u32.to_le_bytes());
        out.extend(self.applied.to_le_bytes());
        text(&mut out, &self.eval_id);
        text(&mut out, &self.slot_id);
        u32s(&mut out, self.channels.len());
        for (name, kind) in &self.channels {
            text(&mut out, name);
            out.extend(kind.to_le_bytes());
        }
        u32s(&mut out, self.parts.len());
        for p in &self.parts {
            text(&mut out, &p.name);
            text(&mut out, &p.object);
            u32s(&mut out, usize::from(p.kind == PartKind::Curves));
            out.extend(p.points.to_le_bytes());
            out.extend(p.topology.to_le_bytes());
            out.extend(p.extras.to_le_bytes());
        }
        u32s(&mut out, usize::from(self.bake.is_some()));
        if let Some(bake) = &self.bake {
            text(&mut out, &bake.path);
            out.extend(bake.key.to_le_bytes());
            out.extend(bake.inputs.to_le_bytes());
            out.extend(bake.first.to_le_bytes());
            out.extend(bake.last.to_le_bytes());
        }
        // Trailing sections, where older readers stop.
        u32s(&mut out, self.parts.len());
        out.extend(self.parts.iter().map(|p| p.hidden.map_or(2, u8::from)));
        u32s(&mut out, self.parts.len());
        for p in &self.parts {
            out.extend(p.look.unwrap_or(0).to_le_bytes());
        }
        u32s(&mut out, self.deleted.len());
        for (name, kind) in &self.deleted {
            text(&mut out, name);
            u32s(&mut out, usize::from(*kind == PartKind::Curves));
        }
        u32s(&mut out, self.actor_hidden.len());
        for (name, kind) in &self.actor_hidden {
            text(&mut out, name);
            u32s(&mut out, usize::from(*kind == PartKind::Curves));
        }
        out
    }

    fn decode(bytes: &[u8]) -> DomResult<Self> {
        struct R<'a>(&'a [u8]);
        impl<'a> R<'a> {
            fn take(&mut self, n: usize) -> DomResult<&'a [u8]> {
                let (head, tail) = self
                    .0
                    .split_at_checked(n)
                    .ok_or_else(|| fail("truncated actor binding"))?;
                self.0 = tail;
                Ok(head)
            }
            fn u32(&mut self) -> DomResult<u32> {
                Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            fn u64(&mut self) -> DomResult<u64> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            fn text(&mut self) -> DomResult<String> {
                let n = self.u32()? as usize;
                String::from_utf8(self.take(n)?.to_vec())
                    .map_err(|_| fail("actor binding holds invalid UTF-8"))
            }
        }
        let mut r = R(bytes);
        let (magic, version) = (r.u32()?, r.u32()?);
        if magic != BINDING_MAGIC || !(1..=2).contains(&version) {
            return Err(fail(format!("unsupported actor binding version {version}")));
        }
        let mut out = Self {
            applied: r.u64()?,
            eval_id: r.text()?,
            slot_id: r.text()?,
            ..Self::default()
        };
        for _ in 0..r.u32()? {
            out.channels.push((r.text()?, r.u32()?));
        }
        for _ in 0..r.u32()? {
            out.parts.push(Part {
                name: r.text()?,
                object: r.text()?,
                kind: if r.u32()? == 0 {
                    PartKind::Mesh
                } else {
                    PartKind::Curves
                },
                points: r.u32()?,
                topology: r.u64()?,
                extras: r.u64()?,
                hidden: None,
                look: None,
            });
        }
        if version >= 2 && r.u32()? != 0 {
            out.bake = Some(bake::Bake {
                path: r.text()?,
                key: r.u64()?,
                inputs: r.u64()?,
                first: r.u32()? as i32,
                last: r.u32()? as i32,
            });
        }
        if !r.0.is_empty() {
            let n = r.u32()? as usize;
            for (part, &hidden) in out.parts.iter_mut().zip(r.take(n)?) {
                part.hidden = (hidden < 2).then_some(hidden == 1);
            }
        }
        if !r.0.is_empty() {
            let n = r.u32()? as usize;
            for i in 0..n {
                let look = r.u64()?;
                if let Some(part) = out.parts.get_mut(i) {
                    part.look = (look != 0).then_some(look);
                }
            }
        }
        if !r.0.is_empty() {
            for _ in 0..r.u32()? {
                let name = r.text()?;
                let kind = if r.u32()? == 0 {
                    PartKind::Mesh
                } else {
                    PartKind::Curves
                };
                out.deleted.push((name, kind));
            }
        }
        if !r.0.is_empty() {
            for _ in 0..r.u32()? {
                let name = r.text()?;
                let kind = if r.u32()? == 0 {
                    PartKind::Mesh
                } else {
                    PartKind::Curves
                };
                out.actor_hidden.push((name, kind));
            }
        }
        Ok(out)
    }
}

pub(crate) fn digest(parts: &[&[u8]]) -> u64 {
    let mut h = blake3::Hasher::new();
    for part in parts {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

fn ext_error(error: NativeExtError) -> ShimError {
    fail(error.to_string())
}

/// Whether a bound actor drives this object's armature bones.
pub(crate) fn rig_bones_enabled(engine: &NativeEngine, object: Handle) -> bool {
    let Ok(value) = engine.value(object) else {
        return true;
    };
    let Some(bytes) = frame_data::binding(value) else {
        return true;
    };
    let Ok(binding) = Binding::decode(bytes) else {
        return true;
    };
    describe(&binding.eval_id).is_ok_and(|actor| actor.flags & BA_EXT_ACTOR_RIG != 0)
}

/// Find an evaluator's actor description, discovering installed extensions once
/// if a saved scene names one this process has not loaded yet.
fn describe(eval_id: &str) -> DomResult<NativeActorInfo> {
    let registry = native_ext_registry();
    if registry.slot_id_for_evaluator(eval_id).is_none() {
        // SAFETY: the host API table is static.
        let (_, errors) = unsafe { registry.discover_and_load(&[], None) };
        if registry.slot_id_for_evaluator(eval_id).is_none() {
            let detail = errors
                .first()
                .map(|e| format!(" ({e})"))
                .unwrap_or_default();
            return Err(fail(format!(
                "evaluator '{eval_id}' is not loaded: install its extension or unbind the actor{detail}"
            )));
        }
    }
    Ok(registry.actor(eval_id).unwrap_or_else(|| NativeActorInfo {
        eval_id: eval_id.to_owned(),
        ..NativeActorInfo::default()
    }))
}

/// Everything one evaluation reads, gathered from the document.
struct Request {
    state: Vec<u8>,
    inputs: Vec<ChannelValue>,
    frame: f32,
    fps: f32,
    world: Option<[f32; 12]>,
    key: u64,
}

fn scene_fps(blend: &ba_data_abi::blend::Blend<'_>) -> f32 {
    let scene = blend
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| blend.ids("SC").next());
    let Some(scene) = scene else { return 24. };
    let fps = scene.int("r.frs_sec") as f32 / scene.float("r.frs_sec_base").max(1e-6);
    if fps.is_finite() && fps > 0. { fps } else { 24. }
}

fn id_bytes(object: ba_data_abi::blend::Value<'_>, key: &str) -> Option<Vec<u8>> {
    ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|field| object.follow(field))
        .flat_map(|root| root.list("data.group"))
        .find(|item| item.string("name") == key)
        .and_then(|item| {
            let len = usize::try_from(item.int("len")).ok()?;
            if len == 0 {
                return Some(Vec::new());
            }
            Some(item.data("data.pointer")?.get(..len)?.to_vec())
        })
}

/// Whether a blend object carries an actor part's mark.
pub(crate) fn is_actor_part_object(object: ba_data_abi::blend::Value<'_>) -> bool {
    parts::is_marked(object)
}

fn request(
    blend: &ba_data_abi::blend::Blend<'_>,
    object: ba_data_abi::blend::Value<'_>,
    binding: &Binding,
    actor: &NativeActorInfo,
    frame: f32,
    world: Option<[f32; 12]>,
) -> DomResult<Request> {
    let registry = native_ext_registry();
    let state = if binding.slot_id.is_empty() {
        Vec::new()
    } else {
        match id_bytes(object, &host::ext_state_idprop_key(&binding.slot_id)) {
            Some(bytes) => bytes,
            None => registry.default_state(&binding.slot_id).map_err(ext_error)?,
        }
    };
    let fps = scene_fps(blend);
    let inputs = channels::sample(blend, object, binding, actor, frame, fps)?;
    let named = encode_inputs_ex(frame, fps, &inputs, &[], world);
    let version = registry
        .list()
        .into_iter()
        .find(|ext| ext.evaluators.iter().any(|e| e.eval_id == binding.eval_id))
        .map(|ext| format!("{}\0{}", ext.library_path, ext.version))
        .unwrap_or_default();
    let key = digest(&[
        binding.eval_id.as_bytes(),
        version.as_bytes(),
        &state,
        &named,
    ])
    .max(1);
    Ok(Request {
        state,
        inputs,
        frame,
        fps,
        world,
        key,
    })
}

/// Object-to-world row-major 3x4 at `frame` for an actor with `PLACED`.
fn placed_world_engine(engine: &NativeEngine, object: Handle, frame: f32) -> Option<[f32; 12]> {
    let world = engine
        .sample_world_matrices(&[object], &[frame])
        .ok()?
        .into_iter()
        .next()
        .flatten()
        .and_then(|mut worlds| worlds.drain(..).next())?;
    Some(frame_data::mat4_to_row3x4(world))
}

fn placed_world_blend(
    blend: &ba_data_abi::blend::Blend<'_>,
    object_old: u64,
    frame: f32,
) -> Option<[f32; 12]> {
    let world = ba_core::blend_bridge::sample_object_world_matrices(
        blend,
        Path::new("."),
        &[object_old],
        &[frame],
    )
    .into_iter()
    .next()
    .flatten()
    .and_then(|mut worlds| worlds.drain(..).next());
    world.map(frame_data::mat4_to_row3x4)
}

fn actor_world_engine(
    engine: &NativeEngine,
    object: Handle,
    actor: &NativeActorInfo,
    frame: f32,
) -> Option<[f32; 12]> {
    (actor.flags & BA_EXT_ACTOR_PLACED != 0).then(|| placed_world_engine(engine, object, frame))?
}

fn actor_world_blend(
    blend: &ba_data_abi::blend::Blend<'_>,
    object_old: u64,
    actor: &NativeActorInfo,
    frame: f32,
) -> Option<[f32; 12]> {
    (actor.flags & BA_EXT_ACTOR_PLACED != 0)
        .then(|| placed_world_blend(blend, object_old, frame))?
}

/// Order actors so any carrier (an object or part in the parent chain) runs
/// before the actors riding it, keeping document order among independents.
fn topological_order<T: Copy>(
    items: &[T],
    old_of: impl Fn(T) -> u64,
    name_of: impl Fn(T) -> String,
    parent_of_old: impl Fn(u64) -> u64,
    part_owner: impl Fn(u64) -> Option<usize>,
) -> DomResult<Vec<T>> {
    let index: HashMap<u64, usize> = items
        .iter()
        .enumerate()
        .map(|(i, &item)| (old_of(item), i))
        .collect();
    let mut deps: Vec<Option<usize>> = vec![None; items.len()];
    for (i, &item) in items.iter().enumerate() {
        let mut parent = parent_of_old(old_of(item));
        let mut seen = HashSet::new();
        while parent != 0 && seen.insert(parent) {
            let carrier = index.get(&parent).copied().or_else(|| part_owner(parent));
            if let Some(carrier) = carrier
                && carrier != i
            {
                deps[i] = Some(carrier);
                break;
            }
            parent = parent_of_old(parent);
        }
    }
    let mut dependents = vec![Vec::new(); items.len()];
    let mut indegree = vec![0usize; items.len()];
    for (i, dep) in deps.iter().enumerate() {
        if let Some(carrier) = dep {
            dependents[*carrier].push(i);
            indegree[i] += 1;
        }
    }
    let mut ready: BTreeSet<usize> = (0..items.len())
        .filter(|&i| indegree[i] == 0)
        .collect();
    let mut order = Vec::with_capacity(items.len());
    while let Some(&i) = ready.iter().next() {
        ready.remove(&i);
        order.push(items[i]);
        for &next in &dependents[i] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                ready.insert(next);
            }
        }
    }
    if order.len() == items.len() {
        return Ok(order);
    }
    let start = (0..items.len())
        .find(|&i| indegree[i] > 0)
        .unwrap_or_default();
    let mut ring = Vec::new();
    let mut position = HashMap::new();
    let mut current = start;
    loop {
        if let Some(&at) = position.get(&current) {
            let names: Vec<String> = ring[at..].iter().map(|&i| name_of(items[i])).collect();
            let mut names = names;
            if let Some(first) = names.first().cloned() {
                names.push(first);
            }
            return Err(fail(format!(
                "actor dependency cycle: {}",
                names.join(" -> ")
            )));
        }
        position.insert(current, ring.len());
        ring.push(current);
        current = deps[current].unwrap_or(current);
    }
}

/// What outputs are asked for. The scene and the exposure of a frame need different ones,
/// each again and again.
#[derive(Clone, Copy)]
enum Need {
    Scene,
    Exposure,
}

struct Kept {
    /// The last round of each need that used it, counted from 1.
    used: [u64; 2],
    output: Arc<EvalOutput>,
}

/// Outputs that the last two rounds of a need used. A still with motion blur, a restore
/// after rendering and a repeated frame all reuse them. A round that asks for nothing but
/// what the last one used counts as the same.
#[derive(Default)]
struct Cache {
    rounds: [u64; 2],
    outputs: HashMap<(u64, u64), Kept>,
}

impl Cache {
    /// An output, and whether the last round of this need did without it.
    fn get(&mut self, need: Need, key: (u64, u64)) -> Option<(Arc<EvalOutput>, bool)> {
        let kept = self.outputs.get_mut(&key)?;
        let (used, rounds) = (&mut kept.used[need as usize], self.rounds[need as usize]);
        let new = *used == 0 || *used < rounds;
        *used = rounds + 1;
        Some((Arc::clone(&kept.output), new))
    }

    fn insert(&mut self, need: Need, key: (u64, u64), output: Arc<EvalOutput>) {
        let mut used = [0; 2];
        used[need as usize] = self.rounds[need as usize] + 1;
        self.outputs.insert(key, Kept { used, output });
    }

    fn end_round(&mut self, need: Need) {
        self.rounds[need as usize] += 1;
        let rounds = self.rounds;
        self.outputs
            .retain(|_, kept| (0..2).any(|n| kept.used[n] != 0 && kept.used[n] + 1 >= rounds[n]));
    }
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn with_cache<T>(f: impl FnOnce(&mut Cache) -> T) -> T {
    let mut guard = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    f(guard.get_or_insert_default())
}

/// One refresh of the scene or one exposure. Every evaluation belongs to one. When it ends,
/// also by an error, what is no longer used goes.
struct Round {
    need: Need,
    /// Whether it used anything that the last one did not.
    new: Cell<bool>,
}

// A rig can serialize calls on its scratch space. Split a track into
// contiguous ranges, paying for just one private workspace per range.
fn sample_ranges<T: Sync, U: Send, E: Send>(
    jobs: &[T],
    workers: usize,
    evaluate: impl Fn(&[T]) -> std::result::Result<Vec<U>, E> + Sync + Send,
) -> std::result::Result<Vec<U>, E> {
    use rayon::prelude::*;
    let width = jobs.len().div_ceil(workers.max(1)).max(1);
    let groups = jobs
        .par_chunks(width)
        .map(evaluate)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(groups.into_iter().flatten().collect())
}

impl Round {
    fn new(need: Need) -> Self {
        let new = Cell::new(false);
        Self { need, new }
    }

    fn evaluate(
        &self,
        eval_id: &str,
        request: &Request,
        resident: &[u64],
    ) -> DomResult<Arc<EvalOutput>> {
        let key = output_key(request, resident);
        if let Some(output) = self.held(key) {
            return Ok(output);
        }
        let inputs =
            encode_inputs_ex(request.frame, request.fps, &request.inputs, resident, request.world);
        let bytes = native_ext_registry()
            .eval(eval_id, &request.state, request.frame, &inputs)
            .map_err(ext_error)?;
        let output = Arc::new(decode_eval(&bytes).map_err(ext_error)?);
        self.new.set(true);
        with_cache(|cache| cache.insert(self.need, key, Arc::clone(&output)));
        Ok(output)
    }

    fn prefetch_track(
        &self,
        eval_id: &str,
        requests: &[Request],
        resident: &[u64],
    ) -> DomResult<()> {
        // Some native extensions have singleton state. Multiple contexts are
        // opt-in; the caller also controls the memory budget for resident rigs.
        let workers = std::env::var("BAKU_ACTOR_EVAL_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .min(rayon::current_num_threads());
        if workers < 2 {
            return Ok(());
        }
        let mut seen = HashSet::new();
        let missing: Vec<_> = requests
            .iter()
            .filter_map(|req| {
                let key = output_key(req, resident);
                (seen.insert(key) && self.held(key).is_none()).then_some((key, req))
            })
            .collect();
        if missing.len() < 2 {
            return Ok(());
        }
        let outputs = sample_ranges(&missing, workers, |chunk| {
            let (instance, index) = native_ext_registry().evaluator_instance(eval_id)?;
            chunk
                .iter()
                .map(|&(key, req)| {
                    let inputs =
                        encode_inputs_ex(req.frame, req.fps, &req.inputs, resident, req.world);
                    let bytes = instance.eval(index, &req.state, req.frame, &inputs)?;
                    Ok((key, Arc::new(decode_eval(&bytes)?)))
                })
                .collect()
        })
        .map_err(ext_error)?;
        self.new.set(true);
        with_cache(|cache| {
            for (key, output) in outputs {
                cache.insert(self.need, key, output);
            }
        });
        Ok(())
    }

    fn held(&self, key: (u64, u64)) -> Option<Arc<EvalOutput>> {
        let (output, new) = with_cache(|cache| cache.get(self.need, key))?;
        self.new.set(self.new.get() || new);
        Some(output)
    }

    /// The scene already shows this output, and may ask for it again.
    fn keep(&self, request: &Request, resident: &[u64]) {
        self.held(output_key(request, resident));
    }
}

impl Drop for Round {
    fn drop(&mut self) {
        if self.new.get() {
            with_cache(|cache| cache.end_round(self.need));
        }
    }
}

fn output_key(request: &Request, resident: &[u64]) -> (u64, u64) {
    let held: Vec<u8> = resident.iter().flat_map(|h| h.to_le_bytes()).collect();
    (request.key, digest(&[&held]))
}

fn resident(binding: &Binding, holds: impl Fn(usize) -> bool) -> Vec<u64> {
    binding
        .parts
        .iter()
        .enumerate()
        .filter(|&(i, part)| part.topology != 0 && holds(i))
        .map(|(_, part)| part.topology)
        .collect()
}

pub(crate) fn read_binding(engine: &NativeEngine, object: Handle) -> DomResult<Option<Binding>> {
    frame_data::binding(engine.value(object)?)
        .map(Binding::decode)
        .transpose()
}

pub(crate) fn write_binding(
    engine: &mut NativeEngine,
    object: Handle,
    binding: &Binding,
) -> DomResult<()> {
    engine.idprop_set_bytes(object, BINDING_KEY, &binding.encode())
}

fn refresh_object(engine: &mut NativeEngine, object: Handle, round: &Round) -> DomResult<()> {
    let Some(mut binding) = read_binding(engine, object)? else {
        return Ok(());
    };
    let entity = engine.value(object)?.id_name().to_owned();
    let named = |error: ShimError| fail(format!("actor '{entity}': {}", error.message));
    let actor = describe(&binding.eval_id).map_err(named)?;
    let time = engine.frame() as f32 + engine.subframe();
    let world = actor_world_engine(engine, object, &actor, time);
    let request = {
        let blend = engine.document();
        let value = engine.value(object)?;
        request(blend, value, &binding, &actor, time, world).map_err(named)?
    };
    let bake = binding.bake.as_ref().map_or(0, |bake| bake.key);
    let applied = digest(&[&request.key.to_le_bytes(), &bake.to_le_bytes()]).max(1);
    let objects = parts::resolve(engine.document(), object.old(), &binding);
    let intact = objects.iter().all(Option::is_some);
    let held = resident(&binding, |part| objects[part].is_some());
    if intact && binding.applied == applied {
        round.keep(&request, &held);
        return Ok(());
    }
    let output = round.evaluate(&binding.eval_id, &request, &held).map_err(named)?;
    let output = bake::displace(&binding, output, time).map_err(named)?;
    if parts::lacks_materials(engine, &output) {
        // An actor brought over from another file without its parts has none of them.
        let eval_id = &binding.eval_id;
        let (outcome, _) = engine::with_engine_scene(engine, |scene| {
            run_setup(eval_id, scene, &entity, &request.state)
        });
        outcome.map_err(failure).map_err(named)?;
    }
    if actor.flags & BA_EXT_ACTOR_RIG != 0 {
        apply_actor_bones(engine, object, &output).map_err(named)?;
    }
    parts::apply(engine, object, &entity, &mut binding, &output).map_err(named)?;
    binding.applied = applied;
    write_binding(engine, object, &binding)
}

/// Turn the actor's returned skeleton into the bound object's armature,
/// store its `BAB1` pose and mirror the matrices onto `bPoseChannel.pose_mat`.
fn apply_actor_bones(
    engine: &mut NativeEngine,
    object: Handle,
    output: &EvalOutput,
) -> DomResult<()> {
    if output.bones.is_empty() {
        return Ok(());
    }
    let kind = engine.value(object)?.int("type");
    if kind == 0 {
        let specs: Vec<BoneSpec> = output
            .bones
            .iter()
            .enumerate()
            .map(|(index, bone)| BoneSpec {
                name: bone.name.clone(),
                parent: (bone.parent_idx >= 0
                    && bone.parent_idx as usize != index
                    && (bone.parent_idx as usize) < output.bones.len())
                .then_some(bone.parent_idx as usize),
                head: bone.head,
                tail: bone.tail,
                roll: 0.0,
            })
            .collect();
        engine.armature_put(object.old(), &specs)?;
    }
    let rows: Vec<(String, [f32; 12])> = output
        .bones
        .iter()
        .map(|bone| (bone.name.clone(), bone.world_mat3x4))
        .collect();
    engine.set_actor_bones(object, &rows)?;
    let mut matrices: frame_data::BoneMatrices = HashMap::with_capacity(output.bones.len());
    for bone in &output.bones {
        matrices.insert(
            bone.name.clone(),
            frame_data::mat4_from_row3x4(bone.world_mat3x4),
        );
    }
    engine.set_pose_channel_matrices(object, &matrices)
}

/// The process-wide evaluator installed into `ba-core`.
pub struct ActorHost;

/// `OB` addresses linked into any scene's collection hierarchy (or legacy base list).
pub(super) fn scene_object_olds(blend: &ba_data_abi::blend::Blend<'_>) -> HashSet<u64> {
    let mut objects = HashSet::new();
    for scene in blend.ids("SC") {
        if let Some(root) = scene.follow("master_collection") {
            let mut pending = vec![root];
            let mut visited = HashSet::new();
            while let Some(collection) = pending.pop() {
                if !visited.insert(collection.old()) {
                    continue;
                }
                for link in collection.list("gobject") {
                    let ob = link.ptr("ob");
                    if ob != 0 {
                        objects.insert(ob);
                    }
                }
                for child in collection.list("children") {
                    if let Some(sub) = child
                        .follow("collection")
                        .or_else(|| blend.get(child.ptr("collection")))
                    {
                        pending.push(sub);
                    }
                }
            }
        } else if scene.field("base").is_some() {
            for base in scene.list("base") {
                let ob = base.ptr("object");
                if ob != 0 {
                    objects.insert(ob);
                }
            }
        }
    }
    objects
}

/// Unlinked library reference shadows (`id.lib != 0` and not in any scene collection)
/// exist only as `IDOverrideLibrary.reference` targets and must not be evaluated.
pub(super) fn is_library_shadow(object: ba_data_abi::blend::Value<'_>, in_scene: &HashSet<u64>) -> bool {
    object.ptr("id.lib") != 0 && !in_scene.contains(&object.old())
}

impl FrameEvaluator for ActorHost {
    fn apply(&self, engine: &mut NativeEngine) -> DomResult<()> {
        let in_scene = scene_object_olds(engine.document());
        // Refreshing one actor may add and remove part objects.
        let bound: Vec<_> = engine
            .items(Kind::Object)
            .into_iter()
            .filter(|&object| {
                engine.value(object).is_ok_and(|value| {
                    !is_library_shadow(value, &in_scene) && frame_data::binding(value).is_some()
                })
            })
            .collect();
        let part_owners: HashMap<u64, usize> = {
            let document = engine.document();
            let mut owners = HashMap::new();
            for (i, &object) in bound.iter().enumerate() {
                if let Ok(Some(binding)) = read_binding(engine, object) {
                    for old in parts::resolve(document, object.old(), &binding)
                        .into_iter()
                        .flatten()
                    {
                        owners.entry(old).or_insert(i);
                    }
                }
            }
            owners
        };
        let bound = {
            let document = engine.document();
            topological_order(
                &bound,
                |object| object.old(),
                |object| {
                    document
                        .get(object.old())
                        .map(|value| value.id_name().to_owned())
                        .unwrap_or_default()
                },
                |old| {
                    document
                        .get(old)
                        .map(|value| value.ptr("parent"))
                        .unwrap_or(0)
                },
                |old| part_owners.get(&old).copied(),
            )?
        };
        let round = Round::new(Need::Scene);
        for object in bound {
            refresh_object(engine, object, &round)?;
        }
        Ok(())
    }

    fn sample(&self, blend: &ba_data_abi::blend::Blend<'_>, frames: &[f32]) -> DomResult<Vec<DeformSample>> {
        let round = Round::new(Need::Exposure);
        frames
            .iter()
            .map(|&frame| sample_at(blend, frame, &round, None))
            .collect()
    }

    fn sample_targets(
        &self,
        blend: &ba_data_abi::blend::Blend<'_>,
        targets: &[u64],
        frames: &[f32],
    ) -> DomResult<Vec<DeformSample>> {
        let round = Round::new(Need::Exposure);
        frames
            .iter()
            .map(|&frame| sample_at(blend, frame, &round, Some(targets)))
            .collect()
    }

    fn sample_bones(
        &self,
        blend: &ba_data_abi::blend::Blend<'_>,
        frame: f32,
    ) -> BoneSampleMap {
        sample_bones_at(blend, frame, None)
    }

    fn sample_bones_for(
        &self,
        blend: &ba_data_abi::blend::Blend<'_>,
        targets: &[u64],
        frame: f32,
    ) -> BoneSampleMap {
        if targets.is_empty() {
            BoneSampleMap::new()
        } else {
            sample_bones_at(blend, frame, Some(targets))
        }
    }

    fn sync_metadata(&self, engine: &mut NativeEngine) -> DomResult<()> {
        record_scene_extensions(engine)
    }
}

fn sample_at(
    blend: &ba_data_abi::blend::Blend<'_>,
    frame: f32,
    round: &Round,
    only: Option<&[u64]>,
) -> DomResult<DeformSample> {
    let in_scene = scene_object_olds(blend);
    let mut out = DeformSample::new();
    let bound: Vec<_> = blend
        .ids("OB")
        .filter(|object| {
            !is_library_shadow(*object, &in_scene) && frame_data::binding(*object).is_some()
        })
        .collect();
    let mut part_owners: HashMap<u64, usize> = HashMap::new();
    for (i, &object) in bound.iter().enumerate() {
        if let Some(bytes) = frame_data::binding(object)
            && let Ok(binding) = Binding::decode(bytes)
        {
            for old in parts::resolve(blend, object.old(), &binding)
                .into_iter()
                .flatten()
            {
                part_owners.entry(old).or_insert(i);
            }
        }
    }
    let bound = topological_order(
        &bound,
        |object| object.old(),
        |object| object.id_name().to_owned(),
        |old| blend.get(old).map(|value| value.ptr("parent")).unwrap_or(0),
        |old| part_owners.get(&old).copied(),
    )?;
    for object in bound {
        let Some(bytes) = frame_data::binding(object) else {
            continue;
        };
        if let Some(only) = only
            && !only.contains(&object.old())
            && !only
                .iter()
                .any(|&t| blend.get(t).is_some_and(|v| v.ptr("parent") == object.old()))
        {
            continue;
        }
        let entity = object.id_name();
        let named = |error: ShimError| fail(format!("actor '{entity}': {}", error.message));
        let binding = Binding::decode(bytes).map_err(named)?;
        let targets = parts::resolve(blend, object.old(), &binding);
        if let Some(only) = only
            && !only.contains(&object.old())
            && !targets.iter().flatten().any(|t| only.contains(t))
        {
            continue;
        }
        let actor = describe(&binding.eval_id).map_err(named)?;
        let world = actor_world_blend(blend, object.old(), &actor, frame);
        let request = request(blend, object, &binding, &actor, frame, world).map_err(named)?;
        let held = resident(&binding, |_| true);
        let output = round.evaluate(&binding.eval_id, &request, &held).map_err(named)?;
        let output = bake::displace(&binding, output, frame).map_err(named)?;
        for (part, target) in binding.parts.iter().zip(targets) {
            let points = match part.kind {
                PartKind::Mesh => output
                    .meshes
                    .iter()
                    .find(|m| m.name == part.name)
                    .map(|m| &m.positions),
                PartKind::Curves => output
                    .curves
                    .iter()
                    .find(|c| c.name == part.name)
                    .map(|c| &c.positions),
            };
            let Some(points) = points.filter(|p| p.len() == part.points as usize) else {
                continue;
            };
            if let Some(target) = target {
                out.insert(target, Arc::new(points.clone()));
            }
        }
    }
    Ok(out)
}

/// Armature-space bone poses of every bound armature at `frame` (or only
/// `targets`), reusing the exposure cache.
fn sample_bones_at(
    blend: &ba_data_abi::blend::Blend<'_>,
    frame: f32,
    targets: Option<&[u64]>,
) -> BoneSampleMap {
    let in_scene = scene_object_olds(blend);
    let bound: Vec<_> = blend
        .ids("OB")
        .filter(|object| {
            if is_library_shadow(*object, &in_scene) || frame_data::binding(*object).is_none() {
                return false;
            }
            targets.is_none_or(|targets| targets.contains(&object.old()))
        })
        .collect();
    let mut part_owners: HashMap<u64, usize> = HashMap::new();
    for (i, &object) in bound.iter().enumerate() {
        if let Some(bytes) = frame_data::binding(object)
            && let Ok(binding) = Binding::decode(bytes)
        {
            for old in parts::resolve(blend, object.old(), &binding)
                .into_iter()
                .flatten()
            {
                part_owners.entry(old).or_insert(i);
            }
        }
    }
    let Ok(bound) = topological_order(
        &bound,
        |object| object.old(),
        |object| object.id_name().to_owned(),
        |old| blend.get(old).map(|value| value.ptr("parent")).unwrap_or(0),
        |old| part_owners.get(&old).copied(),
    ) else {
        return BoneSampleMap::new();
    };
    let round = Round::new(Need::Exposure);
    let mut out = BoneSampleMap::new();
    for object in bound {
        let Some(bytes) = frame_data::binding(object) else {
            continue;
        };
        let Ok(binding) = Binding::decode(bytes) else {
            continue;
        };
        let Ok(actor) = describe(&binding.eval_id) else {
            continue;
        };
        if actor.flags & BA_EXT_ACTOR_RIG == 0 {
            continue;
        }
        let world = actor_world_blend(blend, object.old(), &actor, frame);
        let Ok(request) = request(blend, object, &binding, &actor, frame, world) else {
            continue;
        };
        let held = resident(&binding, |_| true);
        let Ok(output) = round.evaluate(&binding.eval_id, &request, &held) else {
            continue;
        };
        if output.bones.is_empty() {
            continue;
        }
        let mut matrices: frame_data::BoneMatrices =
            HashMap::with_capacity(output.bones.len());
        for bone in &output.bones {
            matrices.insert(
                bone.name.clone(),
                frame_data::mat4_from_row3x4(bone.world_mat3x4),
            );
        }
        out.insert(object.old(), Arc::new(matrices));
    }
    out
}

/// Install the actor evaluator. Every entry point that hosts extensions calls it.
pub fn install_actors() {
    frame_data::install(&ActorHost);
}

/// Packed LE envelope prefix used by [`capture_frame_eval`] when an actor also
/// carries a `ba_actor_bake` secondary-motion displacement on top of its raw
/// `eval_v3` bytes.
const CAPTURED_BAKE_MAGIC: &[u8; 8] = b"BAAF0001";

/// Names of all scene objects carrying a `ba_actor` binding, in document order.
pub fn bound_entities(engine: &NativeEngine) -> Vec<String> {
    let in_scene = scene_object_olds(engine.document());
    engine
        .items(Kind::Object)
        .into_iter()
        .filter_map(|object| {
            let value = engine.value(object).ok()?;
            if is_library_shadow(value, &in_scene) {
                return None;
            }
            frame_data::binding(value)?;
            Some(value.id_name().to_owned())
        })
        .collect()
}

/// Whether the native extension evaluator `eval_id` is currently loaded (or
/// discoverable from the process's configured extension search paths).
pub fn is_evaluator_available(eval_id: &str) -> bool {
    describe(eval_id).is_ok()
}

/// Evaluate one bound actor at `frame` into a self-contained packed binary
/// payload (`eval_v3`, or `BAAF0001` wrapping `eval_v3` plus baked secondary
/// motion positions) so a remote farm worker without the extension installed
/// can apply the exact pose via [`apply_captured_eval`].
///
/// Returns `Ok(None)` when the document already stores this exact evaluated
/// pose with all part objects intact.
pub fn capture_frame_eval(
    engine: &NativeEngine,
    entity: &str,
    frame: i32,
) -> DomResult<Option<Vec<u8>>> {
    let object = engine.find(Kind::Object, entity)?;
    let Some(binding) = read_binding(engine, object)? else {
        return Ok(None);
    };
    let named = |error: ShimError| fail(format!("actor '{entity}': {}", error.message));
    let actor = describe(&binding.eval_id).map_err(named)?;
    let time = frame as f32;
    let world = actor_world_engine(engine, object, &actor, time);
    let req = {
        let blend = engine.document();
        let value = engine.value(object)?;
        request(blend, value, &binding, &actor, time, world).map_err(named)?
    };
    let bake_key = binding.bake.as_ref().map_or(0, |b| b.key);
    let applied = digest(&[&req.key.to_le_bytes(), &bake_key.to_le_bytes()]).max(1);
    let objects = parts::resolve(engine.document(), object.old(), &binding);
    let intact = objects.iter().all(Option::is_some);
    if intact && binding.applied == applied {
        return Ok(None);
    }
    let held = resident(&binding, |part| objects[part].is_some());
    let inputs = encode_inputs_ex(req.frame, req.fps, &req.inputs, &held, req.world);
    let raw = native_ext_registry()
        .eval(&binding.eval_id, &req.state, req.frame, &inputs)
        .map_err(ext_error)
        .map_err(named)?;
    if binding.bake.is_none() {
        return Ok(Some(raw));
    }
    let decoded = Arc::new(decode_eval(&raw).map_err(ext_error).map_err(named)?);
    let displaced = bake::displace(&binding, decoded, time).map_err(named)?;
    let mut out = Vec::with_capacity(16 + raw.len());
    out.extend_from_slice(CAPTURED_BAKE_MAGIC);
    let raw_len = u32::try_from(raw.len()).map_err(|_| fail("actor eval payload exceeds u32"))?;
    out.extend_from_slice(&raw_len.to_le_bytes());
    out.extend_from_slice(&raw);
    let count = displaced.meshes.len() + displaced.curves.len();
    out.extend_from_slice(&(count as u32).to_le_bytes());
    let write_points = |out: &mut Vec<u8>, kind: u8, name: &str, pts: &[[f32; 3]]| {
        out.push(kind);
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(pts.len() as u32).to_le_bytes());
        for p in pts {
            out.extend_from_slice(&p[0].to_le_bytes());
            out.extend_from_slice(&p[1].to_le_bytes());
            out.extend_from_slice(&p[2].to_le_bytes());
        }
    };
    for m in &displaced.meshes {
        write_points(&mut out, 0, &m.name, &m.positions);
    }
    for c in &displaced.curves {
        write_points(&mut out, 1, &c.name, &c.positions);
    }
    Ok(Some(out))
}

fn decode_captured_eval(bytes: &[u8]) -> DomResult<EvalOutput> {
    let Some(mut rest) = bytes.strip_prefix(CAPTURED_BAKE_MAGIC) else {
        return decode_eval(bytes).map_err(ext_error);
    };
    fn take<'a>(rest: &mut &'a [u8], n: usize) -> DomResult<&'a [u8]> {
        let (head, tail) = rest
            .split_at_checked(n)
            .ok_or_else(|| fail("truncated BAAF0001 actor payload"))?;
        *rest = tail;
        Ok(head)
    }
    let raw_len = u32::from_le_bytes(take(&mut rest, 4)?.try_into().unwrap()) as usize;
    let raw = take(&mut rest, raw_len)?;
    let mut output = decode_eval(raw).map_err(ext_error)?;
    let count = u32::from_le_bytes(take(&mut rest, 4)?.try_into().unwrap()) as usize;
    for _ in 0..count {
        let kind = take(&mut rest, 1)?[0];
        let name_len = u32::from_le_bytes(take(&mut rest, 4)?.try_into().unwrap()) as usize;
        let name = std::str::from_utf8(take(&mut rest, name_len)?)
            .map_err(|_| fail("invalid UTF-8 part name in BAAF0001"))?;
        let n_pts = u32::from_le_bytes(take(&mut rest, 4)?.try_into().unwrap()) as usize;
        let pt_bytes = take(
            &mut rest,
            n_pts
                .checked_mul(12)
                .ok_or_else(|| fail("BAAF0001 point count overflow"))?,
        )?;
        let mut pts = Vec::with_capacity(n_pts);
        for chunk in pt_bytes.as_chunks::<12>().0 {
            pts.push([
                f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
            ]);
        }
        match kind {
            0 => {
                if let Some(m) = output.meshes.iter_mut().find(|m| m.name == name) {
                    m.positions = pts;
                }
            }
            1 => {
                if let Some(c) = output.curves.iter_mut().find(|c| c.name == name) {
                    c.positions = pts;
                }
            }
            other => return Err(fail(format!("unknown BAAF0001 part kind {other}"))),
        }
    }
    if !rest.is_empty() {
        return Err(fail("trailing bytes in BAAF0001 actor payload"));
    }
    Ok(output)
}

/// Apply a pre-evaluated actor frame payload (from [`capture_frame_eval`]) to
/// `engine` without requiring the native extension to be installed, and remove
/// the `ba_actor` binding on that object so rendering uses the applied geometry
/// directly. `payload == None` keeps the already-stored pose and removes the
/// binding.
pub fn apply_captured_eval(
    engine: &mut NativeEngine,
    entity: &str,
    payload: Option<&[u8]>,
) -> DomResult<()> {
    let object = engine.find(Kind::Object, entity)?;
    let Some(mut binding) = read_binding(engine, object)? else {
        return Ok(());
    };
    let decoded = payload.map(decode_captured_eval).transpose()?;
    engine.defer_edit_no_flush(|engine| {
        if let Some(output) = &decoded {
            if !output.bones.is_empty() {
                apply_actor_bones(engine, object, output)?;
            }
            parts::apply(engine, object, entity, &mut binding, output)?;
        }
        engine.idprop_remove(object, BINDING_KEY)?;
        Ok(())
    })
}

fn active_scene_handle(engine: &NativeEngine) -> Option<Handle> {
    let cur_addr = engine
        .document()
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .map(|v| v.old());
    let scenes = engine.items(Kind::Scene);
    if let Some(addr) = cur_addr
        && let Some(&h) = scenes.iter().find(|h| h.old() == addr)
    {
        return Some(h);
    }
    scenes.into_iter().next()
}

fn provenance_from_manifest(m: &NativeExtManifest, eval_id: &str) -> ExtProvenance {
    let mut eval_ids = m.capabilities.evaluators.clone();
    if !eval_id.is_empty() && !eval_ids.iter().any(|e| e == eval_id) {
        eval_ids.push(eval_id.to_owned());
    }
    eval_ids.sort();
    eval_ids.dedup();
    let blake3 = m
        .library_path
        .as_ref()
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| *blake3::hash(&b).as_bytes());
    let source = m
        .source
        .clone()
        .or_else(|| m.homepage.clone())
        .unwrap_or_default();
    ExtProvenance {
        id: m.id.clone(),
        version: m.version.clone(),
        eval_ids,
        source,
        repository: m.repository.clone().unwrap_or_default(),
        commit: m.commit.clone().unwrap_or_default(),
        blake3,
        releases: m.releases.clone(),
    }
}

fn merge_provenance(dst: &mut ExtProvenance, src: &ExtProvenance) {
    if dst.version.is_empty() {
        dst.version.clone_from(&src.version);
    }
    if dst.source.is_empty() {
        dst.source.clone_from(&src.source);
    }
    if dst.repository.is_empty() {
        dst.repository.clone_from(&src.repository);
    }
    if dst.commit.is_empty() {
        dst.commit.clone_from(&src.commit);
    }
    if dst.blake3.is_none() {
        dst.blake3 = src.blake3;
    }
    for (k, v) in &src.releases {
        dst.releases.entry(k.clone()).or_insert_with(|| v.clone());
    }
    for ev in &src.eval_ids {
        if !dst.eval_ids.contains(ev) {
            dst.eval_ids.push(ev.clone());
        }
    }
    dst.eval_ids.sort();
}

/// Read packed `BAEXTM01` extension provenance stored in the `.blend`'s `Scene`
/// `ba_extensions` IDProperty (standard Blender 5.3+ byte-array IDProperty, zero JSON).
pub fn read_scene_extensions(engine: &NativeEngine) -> Vec<ExtProvenance> {
    let mut by_id: std::collections::BTreeMap<String, ExtProvenance> = Default::default();
    for scene in engine.document().ids("SC") {
        let Some(bytes) = frame_data::ext_meta(scene) else {
            continue;
        };
        let Ok(entries) = decode_provenance(bytes) else {
            continue;
        };
        for entry in entries {
            by_id
                .entry(entry.id.clone())
                .and_modify(|existing| merge_provenance(existing, &entry))
                .or_insert(entry);
        }
    }
    by_id.into_values().collect()
}

/// Write packed `BAEXTM01` extension provenance directly onto the active `Scene`
/// `ba_extensions` IDProperty.
pub fn write_scene_extensions(
    engine: &mut NativeEngine,
    entries: &[ExtProvenance],
) -> DomResult<()> {
    let Some(scene) = active_scene_handle(engine) else {
        return Ok(());
    };
    let encoded = encode_provenance(entries);
    if let Ok(val) = engine.value(scene)
        && frame_data::ext_meta(val) == Some(encoded.as_slice())
    {
        return Ok(());
    }
    engine.defer_edit_no_flush(|engine| engine.idprop_set_bytes(scene, EXT_META_KEY, &encoded))
}

/// Collect every native v2 extension required by bound `ba_actor` objects in
/// `engine`, resolving `eval_id` -> extension `id` and merging provenance from
/// loaded extensions, discovered local `extension.toml` manifests, and the
/// `.blend`'s stored `ba_extensions` `Scene` IDProperty.
pub fn required_extensions(engine: &NativeEngine) -> Vec<ExtRequirement> {
    let in_scene = scene_object_olds(engine.document());
    let mut eval_ids = std::collections::BTreeSet::new();
    for object in engine.items(Kind::Object) {
        if engine
            .value(object)
            .is_ok_and(|value| is_library_shadow(value, &in_scene))
        {
            continue;
        }
        if let Ok(Some(binding)) = read_binding(engine, object)
            && !binding.eval_id.is_empty()
        {
            eval_ids.insert(binding.eval_id);
        }
    }
    if eval_ids.is_empty() {
        return Vec::new();
    }
    let stored = read_scene_extensions(engine);
    let registry = native_ext_registry();
    let (discovered, _) = ba_data_abi::ext::native_v2::discover_manifests(&[], None);

    let mut by_id: std::collections::BTreeMap<String, ExtRequirement> = Default::default();
    for eval_id in eval_ids {
        let loaded_manifest = registry.manifest_for_evaluator(&eval_id);
        let loaded_id = registry.extension_id_for_evaluator(&eval_id);
        let disc_manifest = discovered.iter().find(|m| {
            m.capabilities.evaluators.iter().any(|e| e == &eval_id)
                || loaded_id.as_deref() == Some(m.id.as_str())
        });
        let stored_prov = stored
            .iter()
            .find(|p| p.eval_ids.iter().any(|e| e == &eval_id))
            .or_else(|| {
                loaded_id
                    .as_deref()
                    .and_then(|id| stored.iter().find(|p| p.id == id))
            });

        let manifest = loaded_manifest.as_ref().or(disc_manifest);
        let ext_id = loaded_id
            .or_else(|| manifest.map(|m| m.id.clone()))
            .or_else(|| stored_prov.map(|p| p.id.clone()))
            .unwrap_or_else(|| eval_id.clone());

        let mut prov: Option<ExtProvenance> = manifest.map(|m| provenance_from_manifest(m, &eval_id));
        if let Some(sp) = stored_prov.or_else(|| stored.iter().find(|p| p.id == ext_id)) {
            match &mut prov {
                Some(p) => merge_provenance(p, sp),
                None => {
                    let mut p = sp.clone();
                    if !p.eval_ids.contains(&eval_id) {
                        p.eval_ids.push(eval_id.clone());
                        p.eval_ids.sort();
                    }
                    prov = Some(p);
                }
            }
        }
        let req = by_id.entry(ext_id.clone()).or_insert_with(|| ExtRequirement {
            id: ext_id,
            eval_ids: Vec::new(),
            provenance: None,
        });
        if !req.eval_ids.contains(&eval_id) {
            req.eval_ids.push(eval_id);
        }
        if let Some(p) = prov {
            match &mut req.provenance {
                Some(existing) => merge_provenance(existing, &p),
                None => req.provenance = Some(p),
            }
        }
    }
    by_id.into_values().collect()
}

/// Record provenance metadata (`BAEXTM01`) for every currently bound native v2
/// extension into the active `Scene`'s `ba_extensions` IDProperty. Preserves
/// previously stored provenance for extensions that are not installed locally,
/// and leaves the document untouched when nothing changed.
pub fn record_scene_extensions(engine: &mut NativeEngine) -> DomResult<()> {
    let reqs = required_extensions(engine);
    if reqs.is_empty() {
        return Ok(());
    }
    let entries: Vec<ExtProvenance> = reqs
        .into_iter()
        .filter_map(|r| r.provenance)
        .collect();
    if entries.is_empty() {
        return Ok(());
    }
    write_scene_extensions(engine, &entries)
}

/// Verify that every remaining `ba_actor` binding in `engine` has its native
/// extension evaluator available in this process. Never drops or silently
/// skips a missing extension — fails loudly with the exact entity, evaluator,
/// extension ID, target triple, and remediation command.
pub fn verify_bound_evaluators(engine: &NativeEngine) -> DomResult<()> {
    let in_scene = scene_object_olds(engine.document());
    let stored = read_scene_extensions(engine);
    let mut missing = Vec::new();
    for object in engine.items(Kind::Object) {
        if is_library_shadow(engine.value(object)?, &in_scene) {
            continue;
        }
        let Some(binding) = read_binding(engine, object)? else {
            continue;
        };
        if let Err(err) = describe(&binding.eval_id) {
            let entity = engine.value(object)?.id_name().to_owned();
            let ext_id = stored
                .iter()
                .find(|p| p.eval_ids.iter().any(|e| e == &binding.eval_id))
                .map(|p| p.id.clone())
                .unwrap_or_else(|| binding.eval_id.clone());
            missing.push((entity, binding.eval_id, ext_id, err.message));
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    let target = host_target_triple();
    let mut lines = vec![format!(
        "missing required native extension(s) on worker target '{target}' (refusing to render stale/unbound actor geometry):"
    )];
    for (entity, eval_id, ext_id, detail) in missing {
        lines.push(format!(
            "  - actor '{entity}' requires evaluator '{eval_id}' (extension '{ext_id}'): {detail}"
        ));
        lines.push(format!(
            "    fix: ba farm ext add {ext_id} --source <path|url> --target {target} (or --ext-source {ext_id}=<path|url>)"
        ));
    }
    Err(fail(lines.join("\n")))
}

fn engine_only(scene: u64) -> Result {
    if engine::is_engine_scene(scene) {
        return Ok(());
    }
    Err(invalid(
        "actors need an engine-backed scene: use `ba run` or ba_scene_open_native",
    ))
}

fn bound(ctx: &EngineCtx<'_>, entity: &str) -> Result<(Handle, Binding)> {
    let object = ctx.engine.find(Kind::Object, entity).map_err(shim_err)?;
    let binding = read_binding(ctx.engine, object)
        .map_err(shim_err)?
        .ok_or_else(|| invalid(&format!("'{entity}' is not a bound actor")))?;
    Ok((object, binding))
}

/// Mark an actor stale and rerun its setup when the extension asks for that
/// after a state change. Does nothing for an entity that is not bound.
pub(crate) fn state_changed(scene: u64, entity: &str, slot_id: &str, state: &[u8]) -> Result {
    let eval_id = engine::with_engine(scene, |ctx| {
        let Ok(object) = ctx.engine.find(Kind::Object, entity) else {
            return Ok(None);
        };
        let binding = read_binding(ctx.engine, object).map_err(shim_err)?;
        Ok(binding
            .filter(|b| b.slot_id == slot_id)
            .map(|b| b.eval_id))
    })?;
    let Some(eval_id) = eval_id else {
        return Ok(());
    };
    let actor = describe(&eval_id).map_err(shim_err)?;
    if actor.flags & ba_data_abi::ext::native_v2::BA_EXT_ACTOR_SETUP_ON_STATE != 0 {
        run_setup(&eval_id, scene, entity, state)?;
    }
    engine::with_engine(scene, |ctx| bake::drop_misfit(ctx, entity))
}

/// Report the host call that made a setup callback give up, not only its status.
fn run_setup(eval_id: &str, scene: u64, entity: &str, state: &[u8]) -> Result {
    clear_last_error();
    let before = engine::with_engine(scene, |ctx| Ok(parts::looks(ctx.engine)))?;
    let outcome = native_ext_registry().actor_setup(eval_id, scene, entity, state);
    engine::with_engine(scene, |ctx| parts::claim(ctx.engine, &before).map_err(shim_err))?;
    outcome
        .map(|_| ())
        .map_err(|error| {
            let cause = last_error_string();
            if cause.is_empty() {
                crate::engine(error)
            } else {
                crate::engine(format!("{error}: {cause}"))
            }
        })
}

/// Apply a state slot written outside the C ABI to a live engine.
pub fn engine_state_changed(
    engine: &mut NativeEngine,
    entity: &str,
    slot_id: &str,
    state: &[u8],
) -> std::result::Result<(), String> {
    let (outcome, _) =
        engine::with_engine_scene(engine, |scene| state_changed(scene, entity, slot_id, state));
    outcome.map_err(|(_, message)| message)?;
    engine.refresh_frame_data().map_err(|e| e.message)
}

/// # Safety
/// Strings are NUL-terminated UTF-8. state has state_len bytes or is empty to keep
/// the slot's current or default value. out_object is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_bind(
    scene: u64,
    entity: *const c_char,
    eval_id: *const c_char,
    state: *const u8,
    state_len: usize,
    out_object: *mut u32,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        install_actors();
        let entity = unsafe { text(entity)? };
        let eval_id = unsafe { text(eval_id)? };
        let state = if state.is_null() || state_len == 0 {
            None
        } else {
            Some(unsafe { slice(state, state_len)? })
        };
        if entity.is_empty() {
            return Err(invalid("an actor needs an object name"));
        }
        describe(&eval_id).map_err(shim_err)?;
        let registry = native_ext_registry();
        let slot_id = registry.slot_id_for_evaluator(&eval_id).unwrap_or_default();
        if let Some(state) = state {
            if slot_id.is_empty() {
                return Err(invalid("this evaluator has no state slot"));
            }
            registry.validate_state(&slot_id, state).map_err(crate::engine)?;
        }
        let (created, previous, state) = engine::with_engine(scene, |ctx| {
            let (object, created) = match ctx.engine.find(Kind::Object, &entity) {
                Ok(object) => (object, false),
                Err(_) => (
                    ctx.engine.create_object(&entity, None).map_err(shim_err)?,
                    true,
                ),
            };
            let previous = read_binding(ctx.engine, object).map_err(shim_err)?;
            let mut binding = Binding {
                eval_id: eval_id.clone(),
                slot_id: slot_id.clone(),
                ..previous.clone().unwrap_or_default()
            };
            binding.applied = 0;
            binding.bake = None;
            let key = host::ext_state_idprop_key(&slot_id);
            if let Some(state) = state {
                ctx.engine
                    .idprop_set_bytes(object, &key, state)
                    .map_err(shim_err)?;
            }
            // Hold the setup call's state here: it runs without the engine borrow.
            let state = if slot_id.is_empty() {
                Vec::new()
            } else {
                match id_bytes(ctx.engine.value(object).map_err(shim_err)?, &key) {
                    Some(bytes) => bytes,
                    None => {
                        let bytes = registry.default_state(&slot_id).map_err(crate::engine)?;
                        ctx.engine
                            .idprop_set_bytes(object, &key, &bytes)
                            .map_err(shim_err)?;
                        bytes
                    }
                }
            };
            write_binding(ctx.engine, object, &binding).map_err(shim_err)?;
            ctx.mark_edited();
            Ok((created, previous, state))
        })?;
        let outcome = run_setup(&eval_id, scene, &entity, &state)
            .and_then(|()| {
                engine::with_engine(scene, |ctx| {
                    let object = ctx.engine.find(Kind::Object, &entity).map_err(shim_err)?;
                    ctx.engine.refresh_frame_data().map_err(shim_err)?;
                    record_scene_extensions(ctx.engine).map_err(shim_err)?;
                    ctx.mark_edited();
                    Ok(ctx.intern_object(object))
                })
            });
        match outcome {
            Ok(id) => {
                if !out_object.is_null() {
                    unsafe { out_object.write(id) };
                }
                Ok(())
            }
            Err(error) => {
                // A failed bind must not leave an actor that fails every frame.
                engine::with_engine(scene, |ctx| {
                    let object = ctx.engine.find(Kind::Object, &entity).map_err(shim_err)?;
                    if created {
                        ctx.engine
                            .remove_object_unlinking(object)
                            .map(|_| ())
                            .map_err(shim_err)
                    } else if let Some(previous) = previous {
                        write_binding(ctx.engine, object, &previous).map_err(shim_err)
                    } else {
                        ctx.engine
                            .idprop_remove(object, BINDING_KEY)
                            .map_err(shim_err)
                    }
                })
                .map_err(|(status, cleanup)| {
                    (status, format!("{}; rollback failed: {cleanup}", error.1))
                })?;
                Err(error)
            }
        }
    })
}

/// # Safety
/// entity is a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_unbind(
    scene: u64,
    entity: *const c_char,
    keep_parts: u32,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let entity = unsafe { text(entity)? };
        engine::with_engine(scene, |ctx| {
            let (object, binding) = bound(ctx, &entity)?;
            let held = parts::find(ctx.engine, object, &binding);
            ctx.engine
                .idprop_remove(object, BINDING_KEY)
                .map_err(shim_err)?;
            for part in held.into_iter().flatten() {
                if keep_parts == 0 {
                    parts::remove(ctx.engine, part).map_err(shim_err)?;
                } else {
                    parts::release(ctx.engine, part.0).map_err(shim_err)?;
                }
            }
            ctx.mark_edited();
            Ok(())
        })
    })
}

/// # Safety
/// entity is null for every actor, or a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_update(scene: u64, entity: *const c_char) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        install_actors();
        let entity = if entity.is_null() {
            None
        } else {
            Some(unsafe { text(entity)? })
        };
        engine::with_engine(scene, |ctx| {
            if let Some(entity) = &entity {
                bound(ctx, entity)?;
            }
            ctx.engine.refresh_frame_data().map_err(shim_err)?;
            ctx.mark_edited();
            Ok(())
        })
    })
}

/// # Safety
/// Length-query protocol: out may be null; out_len is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_parts(
    scene: u64,
    entity: *const c_char,
    out: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let entity = unsafe { text(entity)? };
        let ids = engine::with_engine(scene, |ctx| {
            let (object, binding) = bound(ctx, &entity)?;
            let held = parts::find(ctx.engine, object, &binding);
            let objects = held.into_iter().flatten();
            Ok(objects.map(|(object, _)| ctx.intern_object(object)).collect::<Vec<_>>())
        })?;
        unsafe { engine::write_u32_buf(&ids, out, cap, out_len) }
    })
}

/// # Safety
/// Strings are NUL-terminated UTF-8; out is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_part(
    scene: u64,
    entity: *const c_char,
    part: *const c_char,
    out: *mut u32,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        let out = pointer(out)?;
        let (entity, name) = unsafe { (text(entity)?, text(part)?) };
        let id = engine::with_engine(scene, |ctx| {
            let (object, binding) = bound(ctx, &entity)?;
            let held = parts::find(ctx.engine, object, &binding);
            let object = (binding.parts.iter().zip(held))
                .find(|(part, _)| part.name == name)
                .and_then(|(_, held)| Some(held?.0))
                .ok_or_else(|| invalid(&format!("actor '{entity}' has no part '{name}'")))?;
            Ok(ctx.intern_object(object))
        })?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// Evaluate an actor at any time without touching the scene. Returns complete
/// `BEV2` bytes: nothing is treated as resident.
///
/// # Safety
/// Length-query protocol: out may be null; out_len is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_actor_eval(
    scene: u64,
    entity: *const c_char,
    frame: f32,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> BaStatus {
    boundary(|| {
        engine_only(scene)?;
        engine::check_finite(frame, "frame")?;
        let entity = unsafe { text(entity)? };
        let bytes = engine::with_engine(scene, |ctx| {
            let (object, binding) = bound(ctx, &entity)?;
            let actor = describe(&binding.eval_id).map_err(shim_err)?;
            let value = ctx.engine.value(object).map_err(shim_err)?;
            let world = actor_world_engine(ctx.engine, object, &actor, frame);
            let request = request(ctx.engine.document(), value, &binding, &actor, frame, world)
                .map_err(shim_err)?;
            let inputs = encode_inputs_ex(request.frame, request.fps, &request.inputs, &[], request.world);
            native_ext_registry()
                .eval(&binding.eval_id, &request.state, frame, &inputs)
                .map_err(crate::engine)
        })?;
        unsafe { engine::write_bytes_buf(&bytes, out, cap, out_len) }
    })
}


/// One mesh object slice inside a concatenated [`SampledDeformingMesh`].
#[derive(Debug, Clone)]
pub(crate) struct SampledDeformingPart {
    pub object_id: u32,
    pub object_name: String,
    pub vertex_offset: usize,
    pub vertex_count: usize,
}

/// Fixed-topology deforming mesh sampled across `0..=last_frame` in world space.
#[derive(Debug, Clone)]
pub(crate) struct SampledDeformingMesh {
    pub mesh: ba_fluid_gpu::collider::DeformingMeshData,
    pub parts: Vec<SampledDeformingPart>,
}

fn triangulate_dom_geo(dom_geo: &ba_core::dom::mesh::MeshGeometry, flip_winding: bool) -> Vec<[u32; 3]> {
    let writer_geo = engine::mesh_ops::dom_to_writer_geo(dom_geo);
    let mut tris = crate::model::unpack(&writer_geo).indices;
    if flip_winding {
        for tri in &mut tris {
            tri.swap(0, 1);
        }
    }
    tris
}

fn slice_sampled_mesh(src: &SampledDeformingMesh, last_frame: u32) -> SampledDeformingMesh {
    let want = last_frame as usize + 1;
    if src.mesh.frames.len() <= want {
        return src.clone();
    }
    SampledDeformingMesh {
        mesh: ba_fluid_gpu::collider::DeformingMeshData::new(
            src.mesh.triangles.clone(),
            src.mesh.frames[..want].to_vec(),
        ),
        parts: src.parts.clone(),
    }
}

/// Finds the owning bound actor and matching mesh part name if `part_obj` is a
/// mesh part owned by a bound extension actor.
fn owning_actor_part(
    engine: &NativeEngine,
    part_obj: Handle,
) -> DomResult<Option<(Handle, String)>> {
    let Some(parent) = engine.ptr(part_obj, "parent")? else {
        return Ok(None);
    };
    if engine.kind(parent).ok() != Some(Kind::Object) {
        return Ok(None);
    }
    let Some(binding) = read_binding(engine, parent)? else {
        return Ok(None);
    };
    let held = parts::find(engine, parent, &binding);
    for (part, slot) in binding.parts.iter().zip(held) {
        if part.kind == PartKind::Mesh && slot.is_some_and(|(h, _)| h == part_obj) {
            return Ok(Some((parent, part.name.clone())));
        }
    }
    Ok(None)
}

/// Samples deforming mesh objects and bound extension actors across
/// `0..=last_frame` directly in memory without mutating the document, running
/// unrelated actors, rebuilding BSG1 snapshots, or triggering simulation
/// overlays. Results are cached on `ctx.overlay` per `authored_rev` so coupled
/// `s.snow` + `s.liquid` calls referencing the same actor share one sample.
#[allow(clippy::type_complexity)]
pub(crate) fn sample_engine_deforming_batch(
    ctx: &mut EngineCtx<'_>,
    mesh_ids: &[u32],
    actor_ids: &[u32],
    last_frame: u32,
) -> Result<(
    HashMap<u32, SampledDeformingMesh>,
    HashMap<u32, SampledDeformingMesh>,
)> {
    use ba_fluid_gpu::collider::{DeformingMeshData, DeformingMeshFrame};

    if mesh_ids.is_empty() && actor_ids.is_empty() {
        return Ok((HashMap::new(), HashMap::new()));
    }
    let _ = i32::try_from(last_frame)
        .map_err(|_| invalid("deforming collider last_frame exceeds scene frame range"))?;

    let frame_count = last_frame as usize + 1;
    let frames_f32: Vec<f32> = (0..=last_frame).map(|f| f as f32).collect();
    let rev = ctx.engine.authored_rev();

    // Purge stale cache entries from earlier document revisions.
    ctx.overlay
        .sampled_deforming_cache
        .retain(|&(r, _, _), _| r == rev);

    let mut mesh_out = HashMap::with_capacity(mesh_ids.len());
    let mut actor_out = HashMap::with_capacity(actor_ids.len());

    // 1. Collect uncached actor targets and verify bindings.
    let mut pending_actors: Vec<(u32, Handle, String)> = Vec::new();
    let mut seen_a = HashSet::new();
    for &id in actor_ids {
        if !seen_a.insert(id) {
            continue;
        }
        if let Some((cached_last, entry)) = ctx.overlay.sampled_deforming_cache.get(&(rev, id, true))
            && *cached_last >= last_frame
        {
            actor_out.insert(id, slice_sampled_mesh(entry, last_frame));
            continue;
        }
        let obj = ctx.resolve_object(id)?;
        let name = ctx.object_name_str(obj);
        if read_binding(ctx.engine, obj).map_err(shim_err)?.is_none() {
            return Err(invalid(&format!("object '{name}' is not a bound actor")));
        }
        pending_actors.push((id, obj, name));
    }

    // 2. Collect uncached deforming mesh targets (separating actor-owned parts
    //    from standalone meshes so actor parts also skip .blend mutation).
    struct PendingStandaloneMesh {
        id: u32,
        obj: Handle,
        mesh_h: Handle,
        name: String,
    }
    struct PendingActorPartMesh {
        id: u32,
        part_obj: Handle,
        mesh_h: Handle,
        name: String,
        actor_obj: Handle,
        part_name: String,
    }
    let mut pending_standalone: Vec<PendingStandaloneMesh> = Vec::new();
    let mut pending_actor_parts: Vec<PendingActorPartMesh> = Vec::new();
    let mut seen_m = HashSet::new();
    for &id in mesh_ids {
        if !seen_m.insert(id) {
            continue;
        }
        if let Some((cached_last, entry)) =
            ctx.overlay.sampled_deforming_cache.get(&(rev, id, false))
            && *cached_last >= last_frame
        {
            mesh_out.insert(id, slice_sampled_mesh(entry, last_frame));
            continue;
        }
        let (obj, mesh_h) = ctx.resolve_mesh_object(id)?;
        let name = ctx.object_name_str(obj);
        if let Some((actor_obj, part_name)) = owning_actor_part(ctx.engine, obj).map_err(shim_err)?
        {
            pending_actor_parts.push(PendingActorPartMesh {
                id,
                part_obj: obj,
                mesh_h,
                name,
                actor_obj,
                part_name,
            });
        } else {
            pending_standalone.push(PendingStandaloneMesh {
                id,
                obj,
                mesh_h,
                name,
            });
        }
    }

    // 3. Ensure each pending actor has its frame-0 part objects materialized once
    //    (only if missing — a bound actor that already ran setup/bind needs 0 writes).
    for &(_, actor_obj, _) in &pending_actors {
        let needs_init = {
            let Some(binding) = read_binding(ctx.engine, actor_obj).map_err(shim_err)? else {
                continue;
            };
            if binding.parts.is_empty() {
                true
            } else {
                parts::find(ctx.engine, actor_obj, &binding)
                    .iter()
                    .zip(&binding.parts)
                    .any(|(slot, p)| p.kind == PartKind::Mesh && p.hidden != Some(true) && slot.is_none())
            }
        };
        if needs_init {
            let round = Round::new(Need::Scene);
            ctx.engine
                .defer_edit_no_flush(|eng| refresh_object(eng, actor_obj, &round))
                .map_err(shim_err)?;
        }
    }

    // 4. Sample bound extension actors directly in memory (zero .blend writes,
    //    zero BSG1 flushes, zero hair curves, zero unrelated actor evaluation).
    if !pending_actors.is_empty() {
        struct ActorPlan {
            id: u32,
            obj: Handle,
            name: String,
            binding: Binding,
            actor_info: NativeActorInfo,
            held_topos: Vec<u64>,
            part_names: Vec<String>,
            part_handles: Vec<Handle>,
            parts: Vec<SampledDeformingPart>,
            triangles: Vec<[u32; 3]>,
            vertex_count: usize,
            world_matrices: Vec<Vec<glam::Mat4>>,
        }

        let mut plans = Vec::with_capacity(pending_actors.len());
        let mut all_part_handles = Vec::new();
        for (id, obj, name) in pending_actors {
            let binding = read_binding(ctx.engine, obj)
                .map_err(shim_err)?
                .ok_or_else(|| invalid(&format!("actor '{name}' lost its binding")))?;
            let actor_info = describe(&binding.eval_id).map_err(shim_err)?;
            let held = parts::find(ctx.engine, obj, &binding);
            let held_topos = resident(&binding, |_| true);

            let mut part_names = Vec::new();
            let mut part_handles = Vec::new();
            let mut parts_meta = Vec::new();
            let mut triangles = Vec::new();
            let mut vertex_count = 0usize;
            for (part, slot) in binding.parts.iter().zip(held) {
                if part.kind != PartKind::Mesh || part.hidden == Some(true) {
                    continue;
                }
                let Some((part_obj, mesh_h)) = slot else {
                    continue;
                };
                let dom_geo = ctx.engine.mesh_geometry(mesh_h).map_err(shim_err)?;
                let tris = triangulate_dom_geo(&dom_geo, false);
                if dom_geo.positions.is_empty() || tris.is_empty() {
                    continue;
                }
                let offset = vertex_count;
                let offset_u32 = u32::try_from(offset)
                    .map_err(|_| invalid(&format!("actor '{name}' exceeds 32-bit vertex count")))?;
                let count = dom_geo.positions.len();
                for tri in tris {
                    triangles.push([tri[0] + offset_u32, tri[1] + offset_u32, tri[2] + offset_u32]);
                }
                let object_id = ctx.intern_object(part_obj);
                let object_name = ctx.object_name_str(part_obj);
                part_names.push(part.name.clone());
                part_handles.push(part_obj);
                all_part_handles.push(part_obj);
                parts_meta.push(SampledDeformingPart {
                    object_id,
                    object_name,
                    vertex_offset: offset,
                    vertex_count: count,
                });
                vertex_count += count;
            }
            if vertex_count == 0 || triangles.is_empty() {
                return Err(invalid(&format!(
                    "actor '{name}' has no visible mesh parts at frame 0"
                )));
            }
            plans.push(ActorPlan {
                id,
                obj,
                name,
                binding,
                actor_info,
                held_topos,
                part_names,
                part_handles,
                parts: parts_meta,
                triangles,
                vertex_count,
                world_matrices: Vec::new(),
            });
        }

        // Single batched world-matrix query for all mesh parts of all actors.
        let flat_matrices = ctx
            .engine
            .sample_world_matrices(&all_part_handles, &frames_f32)
            .map_err(shim_err)?;
        let mut mat_cursor = 0usize;
        for plan in &mut plans {
            let nparts = plan.part_handles.len();
            plan.world_matrices = Vec::with_capacity(nparts);
            for pi in 0..nparts {
                let poses = flat_matrices[mat_cursor + pi].clone().ok_or_else(|| {
                    invalid(&format!(
                        "actor '{}' part '{}' is missing from the evaluated frame",
                        plan.name, plan.part_names[pi]
                    ))
                })?;
                if poses.len() != frame_count {
                    return Err(invalid(&format!(
                        "actor '{}' part '{}' world-matrix sample count mismatch",
                        plan.name, plan.part_names[pi]
                    )));
                }
                // Flip triangle winding if frame-0 world transform has negative determinant.
                if poses[0].determinant() < 0.0 {
                    let lo = plan.parts[pi].vertex_offset as u32;
                    let hi = (plan.parts[pi].vertex_offset + plan.parts[pi].vertex_count) as u32;
                    for tri in &mut plan.triangles {
                        if tri[0] >= lo && tri[0] < hi {
                            tri.swap(0, 1);
                        }
                    }
                }
                plan.world_matrices.push(poses);
            }
            mat_cursor += nparts;
        }

        let round = Round::new(Need::Exposure);
        let blend = ctx.engine.document();
        for plan in plans {
            let actor_val = ctx.engine.value(plan.obj).map_err(shim_err)?;
            let mut frames = Vec::with_capacity(frame_count);
            for frame in 0..=last_frame {
                let fi = frame as i32;
                let world =
                    actor_world_blend(blend, actor_val.old(), &plan.actor_info, frame as f32);
                let req = request(
                    blend,
                    actor_val,
                    &plan.binding,
                    &plan.actor_info,
                    frame as f32,
                    world,
                )
                .map_err(shim_err)?;
                let output = round
                    .evaluate(&plan.binding.eval_id, &req, &plan.held_topos)
                    .map_err(shim_err)?;
                let output =
                    bake::displace(&plan.binding, output, frame as f32).map_err(shim_err)?;

                let mut verts = Vec::with_capacity(plan.vertex_count);
                for (pi, (pname, pinfo)) in plan.part_names.iter().zip(&plan.parts).enumerate() {
                    let mesh = output
                        .meshes
                        .iter()
                        .find(|m| &m.name == pname)
                        .ok_or_else(|| {
                            invalid(&format!(
                                "actor '{}' is missing mesh part '{pname}' at frame {frame}",
                                plan.name
                            ))
                        })?;
                    if mesh.positions.len() != pinfo.vertex_count {
                        return Err(invalid(&format!(
                            "actor '{}' part '{pname}' changed vertex count at frame {frame} ({} != {})",
                            plan.name,
                            mesh.positions.len(),
                            pinfo.vertex_count
                        )));
                    }
                    let mat = plan.world_matrices[pi][frame as usize];
                    for &p in &mesh.positions {
                        verts.push(mat.transform_point3(glam::Vec3::from(p)).to_array());
                    }
                }
                frames.push(DeformingMeshFrame {
                    frame: fi,
                    vertices: verts,
                });
            }
            let sampled = SampledDeformingMesh {
                mesh: DeformingMeshData::new(plan.triangles, frames),
                parts: plan.parts,
            };
            ctx.overlay.sampled_deforming_cache.insert(
                (rev, plan.id, true),
                (last_frame, Arc::new(sampled.clone())),
            );
            actor_out.insert(plan.id, sampled);
        }
    }

    // 5. Sample actor-owned deforming mesh parts directly in memory too.
    if !pending_actor_parts.is_empty() {
        let handles: Vec<Handle> = pending_actor_parts.iter().map(|p| p.part_obj).collect();
        let matrices = ctx
            .engine
            .sample_world_matrices(&handles, &frames_f32)
            .map_err(shim_err)?;
        let round = Round::new(Need::Exposure);
        let blend = ctx.engine.document();
        for (item, poses_opt) in pending_actor_parts.into_iter().zip(matrices) {
            let poses = poses_opt.ok_or_else(|| {
                invalid(&format!(
                    "deforming collider mesh '{}' is missing from the evaluated frame",
                    item.name
                ))
            })?;
            let dom_geo = ctx.engine.mesh_geometry(item.mesh_h).map_err(shim_err)?;
            let flip = poses[0].determinant() < 0.0;
            let triangles = triangulate_dom_geo(&dom_geo, flip);
            let vertex_count = dom_geo.positions.len();
            if vertex_count == 0 || triangles.is_empty() {
                return Err(invalid(&format!(
                    "deforming collider mesh '{}' is empty at frame 0",
                    item.name
                )));
            }
            let binding = read_binding(ctx.engine, item.actor_obj)
                .map_err(shim_err)?
                .ok_or_else(|| invalid("actor binding disappeared"))?;
            let actor_info = describe(&binding.eval_id).map_err(shim_err)?;
            let held_topos = resident(&binding, |_| true);
            let actor_val = ctx.engine.value(item.actor_obj).map_err(shim_err)?;

            let requests = frames_f32
                .iter()
                .map(|&frame| {
                    let world = actor_world_blend(blend, actor_val.old(), &actor_info, frame);
                    request(blend, actor_val, &binding, &actor_info, frame, world)
                })
                .collect::<DomResult<Vec<_>>>()
                .map_err(shim_err)?;
            round
                .prefetch_track(&binding.eval_id, &requests, &held_topos)
                .map_err(shim_err)?;
            let mut frames = Vec::with_capacity(frame_count);
            for (frame, req) in requests.iter().enumerate() {
                let output = round
                    .evaluate(&binding.eval_id, req, &held_topos)
                    .map_err(shim_err)?;
                let output = bake::displace(&binding, output, frame as f32).map_err(shim_err)?;
                let mesh = output
                    .meshes
                    .iter()
                    .find(|m| m.name == item.part_name)
                    .ok_or_else(|| {
                        invalid(&format!(
                            "deforming collider mesh '{}' missing part '{}' at frame {frame}",
                            item.name, item.part_name
                        ))
                    })?;
                if mesh.positions.len() != vertex_count {
                    return Err(invalid(&format!(
                        "deforming collider mesh '{}' changed vertex count at frame {frame} ({} != {vertex_count})",
                        item.name,
                        mesh.positions.len()
                    )));
                }
                let mat = poses[frame];
                let vertices = mesh
                    .positions
                    .iter()
                    .map(|&p| mat.transform_point3(glam::Vec3::from(p)).to_array())
                    .collect();
                frames.push(DeformingMeshFrame {
                    frame: frame as i32,
                    vertices,
                });
            }
            let sampled = SampledDeformingMesh {
                mesh: DeformingMeshData::new(triangles, frames),
                parts: vec![SampledDeformingPart {
                    object_id: item.id,
                    object_name: item.name,
                    vertex_offset: 0,
                    vertex_count,
                }],
            };
            ctx.overlay.sampled_deforming_cache.insert(
                (rev, item.id, false),
                (last_frame, Arc::new(sampled.clone())),
            );
            mesh_out.insert(item.id, sampled);
        }
    }

    // 6. Sample standalone deforming meshes via evaluated_polygon_mesh_at +
    //    sample_world_matrices (zero frame_set, zero refresh_frame_data, zero BSG1 flush).
    if !pending_standalone.is_empty() {
        let handles: Vec<Handle> = pending_standalone.iter().map(|m| m.obj).collect();
        let matrices = ctx
            .engine
            .sample_world_matrices(&handles, &frames_f32)
            .map_err(shim_err)?;
        for (item, poses_opt) in pending_standalone.into_iter().zip(matrices) {
            let poses = poses_opt.ok_or_else(|| {
                invalid(&format!(
                    "deforming collider mesh '{}' is missing from the evaluated frame",
                    item.name
                ))
            })?;
            let has_modifiers = !ctx.engine.modifiers(item.obj).map_err(shim_err)?.is_empty();
            let has_shape_keys = ctx
                .engine
                .value(item.mesh_h)
                .map_err(shim_err)?
                .ptr("key")
                != 0;
            let flip = poses[0].determinant() < 0.0;
            let (triangles, vertex_count, frames) = if !has_modifiers && !has_shape_keys {
                let dom_geo = ctx.engine.mesh_geometry(item.mesh_h).map_err(shim_err)?;
                let tris = triangulate_dom_geo(&dom_geo, flip);
                if dom_geo.positions.is_empty() || tris.is_empty() {
                    return Err(invalid(&format!(
                        "deforming collider mesh '{}' is empty at frame 0",
                        item.name
                    )));
                }
                let vcount = dom_geo.positions.len();
                let mut frames = Vec::with_capacity(frame_count);
                for (frame, &mat) in poses.iter().enumerate() {
                    let vertices = dom_geo
                        .positions
                        .iter()
                        .map(|&p| mat.transform_point3(glam::Vec3::from(p)).to_array())
                        .collect();
                    frames.push(DeformingMeshFrame {
                        frame: frame as i32,
                        vertices,
                    });
                }
                (tris, vcount, frames)
            } else if !has_modifiers
                && has_shape_keys
                && let Some(local_frames) = ctx
                    .engine
                    .sample_shape_key_positions(item.obj, &frames_f32)
                    .map_err(shim_err)?
            {
                let dom_geo = ctx.engine.mesh_geometry(item.mesh_h).map_err(shim_err)?;
                let tris = triangulate_dom_geo(&dom_geo, flip);
                if dom_geo.positions.is_empty() || tris.is_empty() {
                    return Err(invalid(&format!(
                        "deforming collider mesh '{}' is empty at frame 0",
                        item.name
                    )));
                }
                let vcount = dom_geo.positions.len();
                let mut frames = Vec::with_capacity(frame_count);
                for (frame, (local_pos, &mat)) in
                    local_frames.into_iter().zip(&poses).enumerate()
                {
                    if local_pos.len() != vcount {
                        return Err(invalid(&format!(
                            "deforming collider mesh '{}' changed vertex count at frame {frame} ({} != {vcount})",
                            item.name,
                            local_pos.len()
                        )));
                    }
                    let vertices = local_pos
                        .iter()
                        .map(|&p| mat.transform_point3(glam::Vec3::from(p)).to_array())
                        .collect();
                    frames.push(DeformingMeshFrame {
                        frame: frame as i32,
                        vertices,
                    });
                }
                (tris, vcount, frames)
            } else {
                let mut triangles = Vec::new();
                let mut vertex_count = 0usize;
                let mut frames = Vec::with_capacity(frame_count);
                for frame in 0..=last_frame {
                    let dom_geo = match ctx
                        .engine
                        .evaluated_polygon_mesh_at(item.obj, frame as f32)
                    {
                        Ok(Some(mesh)) => ba_core::dom::mesh::MeshGeometry {
                            positions: mesh.positions,
                            edges: mesh.edges,
                            face_offsets: mesh.face_offsets,
                            corner_verts: mesh.corner_verts,
                            uvs: mesh.uvs.as_ref().to_vec(),
                            material_indices: mesh.material_indices,
                            sharp_face: mesh.sharp_face,
                            sharp_edge: mesh.sharp_edge,
                        },
                        Ok(None) | Err(_) => {
                            ctx.engine.mesh_geometry(item.mesh_h).map_err(shim_err)?
                        }
                    };
                    if frame == 0 {
                        let tris = triangulate_dom_geo(&dom_geo, flip);
                        if dom_geo.positions.is_empty() || tris.is_empty() {
                            return Err(invalid(&format!(
                                "deforming collider mesh '{}' is empty at frame 0",
                                item.name
                            )));
                        }
                        vertex_count = dom_geo.positions.len();
                        triangles = tris;
                    } else if dom_geo.positions.len() != vertex_count {
                        return Err(invalid(&format!(
                            "deforming collider mesh '{}' changed vertex count at frame {frame} ({} != {vertex_count})",
                            item.name,
                            dom_geo.positions.len()
                        )));
                    }
                    let mat = poses[frame as usize];
                    let vertices = dom_geo
                        .positions
                        .iter()
                        .map(|&p| mat.transform_point3(glam::Vec3::from(p)).to_array())
                        .collect();
                    frames.push(DeformingMeshFrame {
                        frame: frame as i32,
                        vertices,
                    });
                }
                (triangles, vertex_count, frames)
            };
            let sampled = SampledDeformingMesh {
                mesh: DeformingMeshData::new(triangles, frames),
                parts: vec![SampledDeformingPart {
                    object_id: item.id,
                    object_name: item.name,
                    vertex_offset: 0,
                    vertex_count,
                }],
            };
            ctx.overlay.sampled_deforming_cache.insert(
                (rev, item.id, false),
                (last_frame, Arc::new(sampled.clone())),
            );
            mesh_out.insert(item.id, sampled);
        }
    }

    Ok((mesh_out, actor_out))
}

/// Samples a `Document`-mode mesh across `0..=last_frame` (including shape keys,
/// per-frame film deformation, and animated location/rotation/scale).
pub(crate) fn sample_doc_deforming_mesh(
    d: &mut Document,
    id: u32,
    last_frame: u32,
) -> Result<ba_fluid_gpu::collider::DeformingMeshData> {
    use ba_fluid_gpu::collider::{DeformingMeshData, DeformingMeshFrame};
    let _ = i32::try_from(last_frame)
        .map_err(|_| invalid("deforming collider last_frame exceeds keyframe range"))?;
    if d.scene.meshes.get(id as usize).is_none() {
        return Err(invalid("deforming collider mesh index"));
    }
    let mut triangles = Vec::new();
    let mut vertex_count = 0usize;
    let mut frames = Vec::with_capacity(last_frame as usize + 1);
    for frame in 0..=last_frame {
        let s = d.film.geometry(&d.scene, frame)?;
        let obj = s
            .meshes
            .get(id as usize)
            .ok_or_else(|| invalid("deforming collider mesh index"))?;
        let matrix = crate::scene::mat4_from_transform(&obj.transform).map_err(crate::engine)?;
        let local = crate::model::unpack(&obj.geometry);
        let vertices: Vec<[f32; 3]> = local
            .positions
            .iter()
            .map(|&p| matrix.transform_point3(glam::Vec3::from(p)).to_array())
            .collect();
        if frame == 0 {
            if vertices.is_empty() || local.indices.is_empty() {
                return Err(invalid("deforming collider mesh is empty at frame 0"));
            }
            vertex_count = vertices.len();
            triangles = local.indices;
            if matrix.determinant() < 0.0 {
                for tri in &mut triangles {
                    tri.swap(0, 1);
                }
            }
        } else if vertices.len() != vertex_count {
            return Err(invalid(&format!(
                "deforming collider mesh changed vertex count at frame {frame} ({} != {vertex_count})",
                vertices.len()
            )));
        }
        frames.push(DeformingMeshFrame {
            frame: frame as i32,
            vertices,
        });
    }
    Ok(DeformingMeshData::new(triangles, frames))
}
pub(super) fn object_is_hidden(engine: &NativeEngine, object: Handle) -> DomResult<bool> {
    let render = engine
        .get_json(object, "hide_render")?
        .as_bool()
        .unwrap_or(false);
    if render {
        return Ok(true);
    }
    Ok(engine
        .get_json(object, "hide_viewport")?
        .as_bool()
        .unwrap_or(false))
}

pub(super) fn set_hide_flags(engine: &mut NativeEngine, object: Handle, hidden: bool) -> DomResult<()> {
    engine.set_json(object, "hide_viewport", serde_json::Value::Bool(hidden))?;
    engine.set_json(object, "hide_render", serde_json::Value::Bool(hidden))
}

/// Find the bound actor that owns `object` as one of its parts, if any.
fn find_owning_actor(
    engine: &NativeEngine,
    object: Handle,
) -> DomResult<Option<(Handle, Binding, usize)>> {
    let target = object.old();
    if let Some(parent) = engine.ptr(object, "parent")?
        && let Some(binding) = read_binding(engine, parent)?
    {
        let resolved = parts::resolve(engine.document(), parent.old(), &binding);
        if let Some(index) = resolved.iter().position(|&o| o == Some(target)) {
            return Ok(Some((parent, binding, index)));
        }
    }
    let in_scene = scene_object_olds(engine.document());
    for candidate in engine.items(Kind::Object) {
        if is_library_shadow(engine.value(candidate)?, &in_scene) {
            continue;
        }
        let Some(binding) = read_binding(engine, candidate)? else {
            continue;
        };
        let resolved = parts::resolve(engine.document(), candidate.old(), &binding);
        if let Some(index) = resolved.iter().position(|&o| o == Some(target)) {
            return Ok(Some((candidate, binding, index)));
        }
    }
    Ok(None)
}

/// Actor-aware object deletion:
/// - Deleting a bound actor removes its parts along with it (like `ba_actor_unbind(..., keep_parts=0)`).
/// - Deleting an actor part records it in the actor's binding so later frames leave it out until
///   the evaluator stops sending it.
///
/// Returns `Ok(true)` if handled, `Ok(false)` for an ordinary non-actor object.
pub(crate) fn delete_object(engine: &mut NativeEngine, object: Handle) -> DomResult<bool> {
    if let Some(binding) = read_binding(engine, object)? {
        let held = parts::find(engine, object, &binding);
        for part in held.into_iter().flatten() {
            parts::remove(engine, part)?;
        }
        engine.remove_object_unlinking(object)?;
        return Ok(true);
    }
    if let Some((actor, mut binding, index)) = find_owning_actor(engine, object)? {
        let part = binding.parts.remove(index);
        let key = (part.name, part.kind);
        if !binding.deleted.contains(&key) {
            binding.deleted.push(key.clone());
        }
        binding.actor_hidden.retain(|item| item != &key);
        write_binding(engine, actor, &binding)?;
        if let Some(data) = engine.ptr(object, "data")? {
            parts::remove(engine, (object, data))?;
        } else {
            engine.remove_object_unlinking(object)?;
        }
        return Ok(true);
    }
    Ok(false)
}

/// Actor-aware visibility change:
/// - Hiding a bound actor hides its currently visible parts and remembers which ones it hid.
/// - Showing a bound actor shows only the parts it hid (preserving parts hidden by the scene or evaluator).
/// - Explicitly hiding or showing an individual part takes it out of `actor_hidden`.
pub(crate) fn set_object_hidden(
    engine: &mut NativeEngine,
    object: Handle,
    hidden: bool,
) -> DomResult<()> {
    set_hide_flags(engine, object, hidden)?;
    if let Some(mut binding) = read_binding(engine, object)? {
        let held = parts::find(engine, object, &binding);
        if hidden {
            for (part, slot) in binding.parts.iter().zip(held) {
                let Some((part_obj, _)) = slot else {
                    continue;
                };
                if !object_is_hidden(engine, part_obj)? {
                    set_hide_flags(engine, part_obj, true)?;
                    let key = (part.name.clone(), part.kind);
                    if !binding.actor_hidden.contains(&key) {
                        binding.actor_hidden.push(key);
                    }
                }
            }
            write_binding(engine, object, &binding)?;
        } else {
            for (part, slot) in binding.parts.iter().zip(held) {
                let Some((part_obj, _)) = slot else {
                    continue;
                };
                let key = (part.name.clone(), part.kind);
                if binding.actor_hidden.contains(&key) {
                    if part.hidden == Some(true) {
                        engine.set_json(part_obj, "hide_viewport", serde_json::Value::Bool(false))?;
                        engine.set_json(part_obj, "hide_render", serde_json::Value::Bool(true))?;
                    } else {
                        set_hide_flags(engine, part_obj, false)?;
                    }
                }
            }
            binding.actor_hidden.clear();
            write_binding(engine, object, &binding)?;
        }
    } else if let Some((actor, mut binding, index)) = find_owning_actor(engine, object)? {
        let key = (binding.parts[index].name.clone(), binding.parts[index].kind);
        let before = binding.actor_hidden.len();
        binding.actor_hidden.retain(|item| item != &key);
        if binding.actor_hidden.len() != before {
            write_binding(engine, actor, &binding)?;
        }
    }
    Ok(())
}

/// Names of the objects an actor owns, for callers that must not edit them.
pub fn actor_part_objects(engine: &NativeEngine) -> std::result::Result<HashSet<String>, String> {
    let in_scene = scene_object_olds(engine.document());
    let mut names = HashSet::new();
    for object in engine.items(Kind::Object) {
        if engine
            .value(object)
            .is_ok_and(|value| is_library_shadow(value, &in_scene))
        {
            continue;
        }
        if let Some(binding) = read_binding(engine, object).map_err(|e| e.message)? {
            for (object, _) in parts::find(engine, object, &binding).into_iter().flatten() {
                names.insert(engine.value(object).map_err(|e| e.message)?.id_name().to_owned());
            }
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actor_bones_convert_empty_store_bab1_and_mirror_pose_mat() {
        let mut engine = NativeEngine::new().unwrap();
        let object = engine.create_object("Rig", None).unwrap();
        let root = glam::Mat4::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 1.0,
        ]);
        let tip = glam::Mat4::from_cols_array(&[
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
        ]);
        let output = EvalOutput {
            bones: vec![
                ba_data_abi::ext::native_v2::EvalBoneV2 {
                    name: "Root".into(),
                    parent_idx: -1,
                    head: [0., 0., 0.],
                    tail: [0., 1., 0.],
                    world_mat3x4: frame_data::mat4_to_row3x4(root),
                },
                ba_data_abi::ext::native_v2::EvalBoneV2 {
                    name: "Tip".into(),
                    parent_idx: 0,
                    head: [0., 1., 0.],
                    tail: [0., 2., 0.],
                    world_mat3x4: frame_data::mat4_to_row3x4(tip),
                },
            ],
            ..EvalOutput::default()
        };
        apply_actor_bones(&mut engine, object, &output).unwrap();
        engine.flush_deferred().unwrap();
        let value = engine.value(object).unwrap();
        assert_eq!(value.int("type"), 25);
        let data = engine.ptr(object, "data").unwrap().unwrap();
        assert_eq!(engine.bones(data).unwrap().len(), 2);
        let bytes = frame_data::actor_bones(value).unwrap();
        let decoded = frame_data::decode_actor_bones(bytes).unwrap();
        assert!(decoded["Root"].abs_diff_eq(root, 1e-6));
        assert!(decoded["Tip"].abs_diff_eq(tip, 1e-6));
        let pose = engine.evaluated_bone_matrices(object).unwrap();
        assert!(pose.bones[0].matrix.abs_diff_eq(root, 1e-6));
        assert!(pose.bones[1].matrix.abs_diff_eq(tip, 1e-6));
        let pose_handle = engine.ptr(object, "pose").unwrap().unwrap();
        let channels: Vec<_> = engine.value(pose_handle).unwrap().list("chanbase").collect();
        for channel in channels {
            let stored = glam::Mat4::from_cols_array(&channel.floats::<16>("pose_mat"));
            let expected = if channel.string("name") == "Root" {
                root
            } else {
                tip
            };
            assert!(stored.abs_diff_eq(expected, 1e-6));
        }
    }

    #[test]
    fn binding_round_trips_and_rejects_truncation() {
        let binding = Binding {
            applied: 7,
            eval_id: "a.eval".into(),
            slot_id: "a.slot".into(),
            channels: vec![("sway".into(), 0)],
            parts: vec![Part {
                name: "Body".into(),
                object: "A.Body".into(),
                kind: PartKind::Curves,
                points: 9,
                topology: 3,
                extras: 4,
                hidden: Some(true),
                look: Some(11),
            }],
            bake: Some(bake::Bake {
                path: "/tmp/a.bsc".into(),
                key: 5,
                inputs: 6,
                first: -3,
                last: 9,
            }),
            deleted: vec![("Hat".into(), PartKind::Mesh)],
            actor_hidden: vec![("Body".into(), PartKind::Curves)],
        };
        let bytes = binding.encode();
        assert_eq!(Binding::decode(&bytes).unwrap(), binding);
        assert!(Binding::decode(&bytes[..bytes.len() - 1]).is_err());

        // Old format without deleted/actor_hidden/look/hidden still decodes cleanly.
        let empty_lists = Binding {
            deleted: Vec::new(),
            actor_hidden: Vec::new(),
            ..binding.clone()
        };
        let empty_bytes = empty_lists.encode();
        assert_eq!(
            Binding::decode(&empty_bytes[..empty_bytes.len() - 8]).unwrap(),
            empty_lists
        );
        let mut pre_look = empty_lists.clone();
        pre_look.parts[0].look = None;
        assert_eq!(
            Binding::decode(&empty_bytes[..empty_bytes.len() - 20]).unwrap(),
            pre_look
        );
        let mut pre_hidden = pre_look;
        pre_hidden.parts[0].hidden = None;
        assert_eq!(
            Binding::decode(&empty_bytes[..empty_bytes.len() - 25]).unwrap(),
            pre_hidden
        );
    }

    #[test]
    fn snow_collider_track_amortizes_rig_setup_and_preserves_frame_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let setups = AtomicUsize::new(0);
        let jobs: Vec<_> = (0..121).collect();
        let frames = pool
            .install(|| {
                sample_ranges(&jobs, 4, |chunk| {
                    setups.fetch_add(1, Ordering::Relaxed);
                    Ok::<_, ()>(chunk.iter().map(|i| i * i).collect())
                })
            })
            .unwrap();
        assert_eq!(frames, jobs.iter().map(|i| i * i).collect::<Vec<_>>());
        assert_eq!(setups.load(Ordering::Relaxed), 4);
    }

    /// Run with BA_EXTENSIONS_DIR pointing at a trusted installed actor package.
    #[test]
    #[ignore = "requires an installed actor and BAKU_ACTOR_EVAL_WORKERS > 1"]
    fn snow_collider_track_matches_serial_native_poses() {
        let id = std::env::var("BAKU_TEST_ACTOR").expect("supply the evaluator ID");
        let workers: usize = std::env::var("BAKU_ACTOR_EVAL_WORKERS")
            .unwrap()
            .parse()
            .unwrap();
        assert!(workers > 1 && rayon::current_num_threads() > 1);
        describe(&id).unwrap();
        let registry = native_ext_registry();
        let slot = registry.slot_id_for_evaluator(&id).unwrap();
        let state = registry.default_state(&slot).unwrap();
        let eval = |frame| {
            let bytes = registry
                .eval(
                    &id,
                    &state,
                    frame,
                    &encode_inputs_ex(frame, 24., &[], &[], None),
                )
                .unwrap();
            decode_eval(&bytes).unwrap()
        };
        let rest = eval(0.);
        assert!(!rest.meshes.is_empty());
        let resident: Vec<_> = rest.meshes.iter().map(|m| m.topology_hash).collect();
        let jobs: Vec<_> = (1..=24)
            .map(|i| Request {
                state: state.clone(),
                inputs: Vec::new(),
                frame: i as f32,
                fps: 24.,
                world: None,
                key: digest(&[id.as_bytes(), &state, &i32::to_le_bytes(i)]),
            })
            .collect();
        let serial = std::time::Instant::now();
        let reference: Vec<_> = jobs
            .iter()
            .map(|job| {
                let inputs = encode_inputs_ex(job.frame, job.fps, &[], &resident, None);
                let bytes = registry.eval(&id, &state, job.frame, &inputs).unwrap();
                decode_eval(&bytes).unwrap().meshes
            })
            .collect();
        let serial = serial.elapsed();
        let batch = Round::new(Need::Exposure);
        let started = std::time::Instant::now();
        batch.prefetch_track(&id, &jobs, &resident).unwrap();
        let cold = started.elapsed();
        let started = std::time::Instant::now();
        batch.prefetch_track(&id, &jobs, &resident).unwrap();
        let warm = started.elapsed();
        eprintln!("collider track: serial {serial:?}, {workers} workers {cold:?}, cached {warm:?}");
        for (job, expected) in jobs.iter().zip(reference) {
            let got = batch
                .held(output_key(job, &resident))
                .expect("prefetched pose");
            assert_eq!(got.meshes.len(), expected.len());
            for (a, b) in got.meshes.iter().zip(expected) {
                assert_eq!(a.name, b.name);
                assert_eq!(a.topology_hash, b.topology_hash);
                assert!(
                    a.positions == b.positions,
                    "pose mismatch at frame {}",
                    job.frame
                );
            }
        }
        assert!(
            warm < cold,
            "reusing the track should skip native evaluation"
        );
    }

    /// Runs a round that needs `wanted` and says how many of them were not there any more.
    fn round(cache: &mut Cache, need: Need, wanted: &[u64]) -> usize {
        let (mut evaluated, mut changed) = (0, false);
        for &key in wanted {
            if let Some((_, new)) = cache.get(need, (key, 0)) {
                changed |= new;
            } else {
                cache.insert(need, (key, 0), Arc::default());
                evaluated += 1;
            }
        }
        if changed || evaluated > 0 {
            cache.end_round(need);
        }
        evaluated
    }

    #[test]
    fn outputs_stay_while_they_are_used_and_no_longer() {
        let cache = &mut Cache::default();
        // Two actors at frame 1, rendered with an open shutter, twice.
        assert_eq!(round(cache, Need::Scene, &[1, 2]), 2);
        assert_eq!(round(cache, Need::Exposure, &[10, 1, 11, 20, 2, 21]), 4);
        assert_eq!(round(cache, Need::Exposure, &[10, 1, 11, 20, 2, 21]), 0);
        // Another frame, and back.
        assert_eq!(round(cache, Need::Scene, &[3, 4]), 2);
        assert_eq!(round(cache, Need::Exposure, &[30, 3, 31, 40, 4, 41]), 4);
        assert_eq!(round(cache, Need::Scene, &[1, 2]), 0);
        // One actor changes at that frame, and the other keeps what it needs. Which of the
        // two asks first makes no difference.
        for state in 100..200 {
            let needs = [(Need::Scene, vec![state, 2]), (Need::Exposure, vec![state + 1000, state, 20, 2])];
            let first = (state % 3 == 0) as usize;
            let evaluated = [first, 1 - first].map(|n| round(cache, needs[n].0, &needs[n].1));
            assert_eq!(evaluated.iter().sum::<usize>(), 2);
        }
        assert_eq!(cache.outputs.len(), 6, "two states and their exposures, and the other actor");
        // Nothing changes but the shutter.
        for open in 5000..5100 {
            assert_eq!(round(cache, Need::Exposure, &[open, 199, 2]), 1);
        }
        assert_eq!(cache.outputs.len(), 5, "two shutters, both actors, one state before");
    }

    #[test]
    fn missing_evaluator_fails_loudly_and_explicit_captured_eval_applies() {
        install_actors();
        let mut engine = NativeEngine::init_default(false).unwrap();
        let obj = engine.create(Kind::Object, "Hero").unwrap();
        let binding = Binding {
            eval_id: "nonexistent.test.eval".into(),
            slot_id: "nonexistent.test.slot".into(),
            ..Binding::default()
        };
        write_binding(&mut engine, obj, &binding).unwrap();
        assert_eq!(bound_entities(&engine), vec!["Hero".to_string()]);
        assert!(engine.refresh_frame_data().is_err());

        let err = verify_bound_evaluators(&engine).unwrap_err();
        assert!(err.message.contains("Hero"), "{}", err.message);
        assert!(err.message.contains("nonexistent.test.eval"), "{}", err.message);
        assert!(err.message.contains(&host_target_triple()), "{}", err.message);
        assert!(err.message.contains("ba farm ext add"), "{}", err.message);
        // Binding is NEVER silently removed.
        assert_eq!(bound_entities(&engine), vec!["Hero".to_string()]);

        // Explicit --bake-actors captured payload still applies and clears the binding.
        apply_captured_eval(&mut engine, "Hero", None).unwrap();
        assert!(bound_entities(&engine).is_empty());
        assert!(verify_bound_evaluators(&engine).is_ok());
        assert!(decode_captured_eval(b"BAAF0001\xff").is_err());
    }

    #[test]
    fn blend_save_reload_preserves_extension_provenance_without_json() {
        install_actors();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prov.blend");
        let mut engine = NativeEngine::init_default(false).unwrap();
        let obj = engine.create(Kind::Object, "Hero").unwrap();
        let binding = Binding {
            eval_id: "baku.demo.eval".into(),
            slot_id: "baku.demo.slot".into(),
            ..Binding::default()
        };
        write_binding(&mut engine, obj, &binding).unwrap();
        let mut releases = std::collections::BTreeMap::new();
        releases.insert(
            "linux-x86_64".to_owned(),
            "https://example.invalid/baku.demo-linux-x86_64.baext".to_owned(),
        );
        let prov = ExtProvenance {
            id: "baku.demo".into(),
            version: "1.4.2".into(),
            eval_ids: vec!["baku.demo.eval".into()],
            source: "https://example.invalid/baku.demo.tar.gz".into(),
            repository: "https://github.com/anomalyco/baku-demo".into(),
            commit: "0123456789abcdef".into(),
            blake3: Some([0x42; 32]),
            releases,
        };
        write_scene_extensions(&mut engine, std::slice::from_ref(&prov)).unwrap();
        engine.save(&path).unwrap();

        let mut reopened = NativeEngine::init_default(false).unwrap();
        reopened.file_open(&path).unwrap();
        let raw = reopened
            .document()
            .ids("SC")
            .find_map(frame_data::ext_meta)
            .expect("ba_extensions IDProperty persisted in .blend");
        assert!(raw.starts_with(ba_core::engine_abi::ext_meta::PROVENANCE_MAGIC));
        assert!(!raw.starts_with(b"{") && !raw.starts_with(b"["));
        assert_eq!(read_scene_extensions(&reopened), vec![prov.clone()]);

        let reqs = required_extensions(&reopened);
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].id, "baku.demo");
        assert_eq!(reqs[0].eval_ids, vec!["baku.demo.eval".to_string()]);
        assert_eq!(reqs[0].provenance.as_ref(), Some(&prov));
    }
}
