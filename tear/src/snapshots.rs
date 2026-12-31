//! The `snapshots` test: **M-SNAP-1, M-SNAP-2, M-SNAP-3 and M-SNAP-5**
//! (tear/PROPERTIES.md) against one real daemon per trial.
//!
//! Random sequences interleave cheap scene edits through `script.run` JS (create an object,
//! transform it, custom props, hide flags, render-visibility flags, a zero-user material, a
//! Principled Roughness value, delete, two rotation keys written the bulk way, a driver, and a
//! mesh rebuilt with `from_pydata`) with the snapshot commands (`snapshot.save` named,
//! auto-named and re-saved, `snapshot.restore` by name (former undo words such as `-1` are
//! plain names), by `steps` and the current snapshot, `snapshot.diff`) and `session.save` -> `session.open`.
//!
//! The model keeps each snapshot's saved scene, its parent and creation order. `snapshot.save`
//! hashes every datablock in the saved file, so `snapshot.diff` compares datablocks by content:
//! objects and materials by name, every other kind by counts with its name lists. The model
//! predicts the object and material changes exactly and the meshes it rebuilt; the totals of
//! the other kinds are checked for internal consistency and against `summary`.
//!
//! After every step:
//! - the live scene equals the model through the bpy probe (after a restore that's **M-SNAP-1**,
//!   after session.open **M-SNAP-5**, otherwise the model's own tracking);
//! - `snapshot.diff` against the current snapshot reports the model's object/material/mesh
//!   changes and a consistent summary (**M-SNAP-2**; right after a restore or save it must be
//!   empty, **M-SNAP-1**);
//! - the session's scratch dir holds exactly one .blend per snapshot the model has;
//! - undo by steps lands where the model's history says, or fails NOT_FOUND at the root
//!   (**M-SNAP-3**);
//! - an edit of a missing object fails with SCRIPT_ERROR and changes nothing.
//!
//! `snapshot.branch` and `snapshot.list` were removed with the command cut, so the old
//! M-SNAP-4 does not apply to the 34-command surface.

use crate::harness::probe::probe;
use crate::harness::{AppTest, Choice, Client, Ctx, Daemon, DaemonOpts, Reply, test};
use crate::model::{self, FCurve, MeshCounts, Obj, Scene, Source};
use ba_core::engine_abi::ErrorCode;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use tear_host::{ErasedTest, Failure, GenDesc, TestInfo, g};

const OBJ_NAMES: [&str; 4] = ["A", "B", "C", "D"];
const MATS: [&str; 3] = ["M0", "M1", "M2"];
/// "x y" and "x_y" map to the same file (a VALIDATION_ERROR); "snap-0002" collides with an
/// auto name, which then skips it.
const SNAP_NAMES: [&str; 6] = ["s1", "s2", "base", "snap-0002", "x y", "x_y"];
/// Undo words agents reach for; snapshot.restore looks them up as names like any other.
const UNDO_WORDS: [&str; 4] = ["-1", "undo", "previous", "prev"];
const PROP_KEYS: [&str; 2] = ["p", "q"];
/// A fresh material's Principled BSDF Roughness, in tenths.
const ROUGH_DEFAULT: i64 = 5;
/// Render-visibility properties, with the value that is away from their default (set means
/// away, cleared means back to the default).
const VIS_PROPS: [(&str, bool); 4] = [
    ("visible_shadow", false),
    ("visible_camera", false),
    ("is_holdout", true),
    ("is_shadow_catcher", true),
];
const EXPRS: [&str; 4] = ["0.5", "1 + 1", "0.25 * 2", "2 - 1"];
const ROT: &str = "rotation_euler";
const DRIVEN: &str = "color";
/// Action ids the model allocates for keyed objects; distinct from data-block ids.
const ACTION_BASE: u32 = 1 << 30;

/// The planted bug `--plant-bug` selects: the model's undo walks creation order only.
const BUG: &str = "undo-ignores-parents";
const BUG_RESTORE: &str = "restore-keeps-live";
const BUG_OPEN: &str = "open-keeps-live";

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum PropVal {
    Int(i64),
    /// (2n+1)/20: never integral, so a float never digests like an int.
    Float(i64),
    Str(String),
    /// Tenths.
    Vec([i64; 3]),
    /// `null`: bpy's None, a property whose value is None.
    Null,
}

impl PropVal {
    fn json(&self) -> Value {
        match self {
            PropVal::Int(i) => json!(i),
            PropVal::Float(n) => json!((2 * n + 1) as f64 / 20.0),
            PropVal::Str(s) => json!(s),
            PropVal::Vec(v) => json!(v.map(|x| x as f64 / 10.0)),
            PropVal::Null => Value::Null,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Restore {
    Name(String),
    Steps(i64),
    /// Neither name nor steps: reload the current snapshot.
    Current,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum Op {
    /// Location in tenths.
    Create {
        name: String,
        kind: String,
        loc: [i64; 3],
    },
    /// Tenths; scale 1..=30.
    Transform {
        name: String,
        loc: [i64; 3],
        rot: [i64; 3],
        scale: [i64; 3],
    },
    /// `ob[key] = val`, or with None `ob.pop(key)` (bpy: KeyError on a missing key, so the
    /// atomic script fails and changes nothing). Keys are shared across value types: the JSON
    /// type decides the property's type.
    Prop {
        name: String,
        key: String,
        val: Option<PropVal>,
    },
    Hide {
        name: String,
        viewport: bool,
        on: bool,
    },
    /// One render-visibility property (VIS_PROPS index), away from its default or back.
    Vis {
        name: String,
        prop: usize,
        away: bool,
    },
    /// A material's Principled BSDF Roughness socket, in tenths.
    MatRough {
        mat: String,
        value: i64,
    },
    /// A new zero-user material with nodes.
    MatCreate {
        mat: String,
    },
    Delete {
        name: String,
    },
    /// Keys rotation_euler[index] at frame 1 (v1) and f2 (v2), tenths of a radian, through the
    /// bpy binding's bulk path.
    Keyframe {
        name: String,
        index: i64,
        v1: i64,
        f2: i64,
        v2: i64,
    },
    Drive {
        name: String,
        index: i64,
        expr: String,
    },
    /// Replaces a mesh's geometry (`clear_geometry` then `from_pydata`): a triangle or a square
    /// pyramid.
    Remesh {
        name: String,
        tri: bool,
    },
    Save {
        name: Option<String>,
    },
    Restore {
        by: Restore,
    },
    Diff {
        name: Option<String>,
    },
    FileSave {
        slot: u32,
    },
    FileOpen {
        slot: u32,
    },
}

impl Op {
    fn is_snapshot_op(&self) -> bool {
        matches!(
            self,
            Op::Save { .. }
                | Op::Restore { .. }
                | Op::Diff { .. }
                | Op::FileSave { .. }
                | Op::FileOpen { .. }
        )
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// A scene as the model knows it: the reference scene plus the parts the digest sees that
/// `scene.inspect`/the probe do not report directly.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Live {
    pub scene: Scene,
    /// object -> rotation_euler index -> frame -> value in tenths.
    pub keys: BTreeMap<String, BTreeMap<i64, BTreeMap<i64, i64>>>,
    /// material -> its Principled Roughness socket in tenths, where it was written.
    pub rough: BTreeMap<String, i64>,
    /// object -> the render-visibility properties away from their default. The probe and
    /// scene.inspect do not report them, but the digest hashes them.
    pub vis: BTreeMap<String, BTreeMap<String, bool>>,
    /// data-block id -> the mesh's name. Blender keeps a deleted object's mesh as an orphan
    /// until a purge (deleting an object purges nothing), so names stay taken and the next
    /// object of that name gets a suffixed mesh; entries are therefore never removed by a delete.
    pub data_names: BTreeMap<u32, String>,
    /// Counter behind [`Live::new_action`].
    pub action_seq: u32,
}

impl Live {
    fn is_mesh(&self, name: &str) -> bool {
        self.scene.obj(name).is_some_and(|o| o.kind == "MESH")
    }

    fn rot_keyed(&self, name: &str) -> bool {
        self.keys.get(name).is_some_and(|k| !k.is_empty())
    }

    fn new_action(&mut self) -> u32 {
        self.action_seq += 1;
        ACTION_BASE + self.action_seq
    }

    fn sync_fcurves(&mut self, name: &str) {
        let keys = self.keys.get(name).cloned().unwrap_or_default();
        if let Some(o) = self.scene.objects.get_mut(name) {
            o.fcurves = keys
                .iter()
                .map(|(i, k)| FCurve {
                    data_path: ROT.into(),
                    index: *i,
                    frames: k.keys().copied().collect(),
                    modifiers: Vec::new(),
                })
                .collect();
        }
    }

    fn delete_obj(&mut self, name: &str) {
        self.scene.objects.remove(name);
        self.keys.remove(name);
        self.vis.remove(name);
    }

    /// What session.save writes and session.open gives back ([`Scene::saved`]): a dropped mesh's
    /// name is free again after the open, a dropped material's Roughness is gone.
    fn saved(&self) -> Live {
        let mut saved = self.clone();
        saved.scene = self.scene.saved();
        saved
            .data_names
            .retain(|id, _| saved.scene.datas.contains_key(id));
        saved.rough.retain(|m, _| saved.scene.materials.contains(m));
        saved
    }
}

#[derive(Clone, Debug)]
pub struct Snap {
    pub live: Live,
    pub parent: Option<String>,
}

/// The snapshot history and the live scene.
#[derive(Clone, Debug, Default)]
pub struct Model {
    pub live: Live,
    pub snaps: BTreeMap<String, Snap>,
    /// Creation order (a re-save keeps its place).
    pub order: Vec<String>,
    pub current: Option<String>,
    pub seq: u64,
    /// session.save slots.
    pub files: BTreeMap<u32, Live>,
    pub bug: Option<String>,
}

/// The trial's state as tear shows it with each step.
#[derive(Default)]
pub struct St(pub Model);

impl Serialize for St {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let m = &self.0;
        json!({
            "live": m.live.scene.view(Source::Probe),
            "snapshots": m.order.iter().map(|n| json!([n, m.snaps[n].parent])).collect::<Vec<_>>(),
            "current": m.current,
            "files": m.files.keys().collect::<Vec<_>>(),
        })
        .serialize(s)
    }
}

/// handlers/snapshot.rs `safe_filename`: the file stem of a snapshot name.
pub fn safe_filename(name: &str) -> String {
    let mut out = String::new();
    let mut last_sep = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
            out.push(ch);
            last_sep = false;
        } else if !last_sep {
            out.push('_');
            last_sep = true;
        }
    }
    let t = out.trim_matches(|c| c == '.' || c == '_');
    if t.is_empty() {
        "snap".into()
    } else {
        t.into()
    }
}

impl Model {
    fn bug(&self, name: &str) -> bool {
        self.bug.as_deref() == Some(name)
    }

    fn snapshot_path(dir: &Path, name: &str) -> String {
        dir.join(format!("{}.blend", safe_filename(name)))
            .to_string_lossy()
            .into_owned()
    }

    /// One step back from `current`: its parent when that still exists, else the newest
    /// snapshot created before it ("along parents then creation order").
    fn find_previous(&self, current: Option<&str>) -> Option<String> {
        if !self.bug(BUG)
            && let Some(c) = current
            && let Some(p) = self.snaps.get(c).and_then(|s| s.parent.as_deref())
            && self.snaps.contains_key(p)
        {
            return Some(p.to_string());
        }
        let start = current.and_then(|c| self.order.iter().position(|n| n == c));
        let before: Vec<&String> = match start {
            Some(i) => self.order[..i].iter().rev().collect(),
            None => self.order.iter().rev().collect(),
        };
        before
            .into_iter()
            .find(|n| Some(n.as_str()) != current && self.snaps.contains_key(*n))
            .cloned()
    }

    fn walk_back(&self, steps: i64) -> Result<String, ErrorCode> {
        let steps = steps.max(1);
        let mut cursor = match &self.current {
            Some(c) => c.clone(),
            None => {
                let newest = self.order.last().cloned().ok_or(ErrorCode::NotFound)?;
                if steps == 1 {
                    return Ok(newest);
                }
                newest
            }
        };
        let remaining = if self.current.is_some() {
            steps
        } else {
            steps - 1
        };
        for _ in 0..remaining {
            cursor = self
                .find_previous(Some(&cursor))
                .ok_or(ErrorCode::NotFound)?;
        }
        Ok(cursor)
    }

    /// snapshot.save: (name, parent).
    fn save(&mut self, requested: Option<&str>) -> Result<(String, Option<String>), ErrorCode> {
        let name = match requested {
            Some(n) => n.to_string(),
            None => loop {
                self.seq += 1;
                let c = format!("snap-{:04}", self.seq);
                if !self.snaps.contains_key(&c) {
                    break c;
                }
            },
        };
        let stem = safe_filename(&name);
        if self
            .snaps
            .keys()
            .any(|o| *o != name && safe_filename(o) == stem)
        {
            return Err(ErrorCode::ValidationError);
        }
        let parent = match self.snaps.get(&name) {
            Some(s) => s.parent.clone(),
            None => self.current.clone(),
        };
        self.snaps.insert(
            name.clone(),
            Snap {
                live: self.live.clone(),
                parent: parent.clone(),
            },
        );
        if !self.order.contains(&name) {
            self.order.push(name.clone());
        }
        self.current = Some(name.clone());
        if requested.is_none()
            && let Some((_, suffix)) = name.rsplit_once('-')
            && let Ok(seq) = suffix.parse::<u64>()
        {
            self.seq = self.seq.max(seq);
        }
        Ok((name, parent))
    }

    fn restore_to(&mut self, name: &str) {
        if !self.bug(BUG_RESTORE) {
            self.live = self.snaps[name].live.clone();
        }
        self.current = Some(name.into());
    }

    /// snapshot.restore: the restored name.
    fn restore(&mut self, by: &Restore) -> Result<String, ErrorCode> {
        let target = match by {
            Restore::Name(n) if self.snaps.contains_key(n) => n.clone(),
            Restore::Name(_) => return Err(ErrorCode::NotFound),
            Restore::Steps(s) => self.walk_back(-s)?,
            Restore::Current => self.current.clone().ok_or(ErrorCode::InvalidState)?,
        };
        self.restore_to(&target);
        Ok(target)
    }

    /// The snapshot snapshot.diff compares against.
    fn diff_target(&self, name: Option<&str>) -> Result<String, ErrorCode> {
        let n = name
            .map(str::to_string)
            .or_else(|| self.current.clone())
            .ok_or(ErrorCode::InvalidState)?;
        if self.snaps.contains_key(&n) {
            Ok(n)
        } else {
            Err(ErrorCode::NotFound)
        }
    }
}

// ---------------------------------------------------------------------------
// The model's diff (M-SNAP-2)
// ---------------------------------------------------------------------------

/// Names of one kind that the digest diff must report.
#[derive(Debug, Default, PartialEq)]
pub struct Names {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub changed: Vec<String>,
}

#[derive(Debug, Default)]
pub struct ModelDiff {
    pub objects: Names,
    pub materials: Names,
    /// Mesh data-blocks created since the snapshot.
    pub meshes_added: Vec<String>,
    /// Mesh data-blocks whose geometry the model rebuilt.
    pub meshes_changed: Vec<String>,
}

fn sorted_names<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut out: Vec<String> = names.cloned().collect();
    out.sort();
    out
}

fn mesh_names(live: &Live) -> BTreeMap<String, MeshCounts> {
    live.data_names
        .iter()
        .filter_map(|(id, name)| {
            live.scene
                .datas
                .get(id)
                .and_then(|d| d.mesh)
                .map(|m| (name.clone(), m))
        })
        .collect()
}

fn material_value(live: &Live, mat: &str) -> i64 {
    live.rough.get(mat).copied().unwrap_or(ROUGH_DEFAULT)
}

/// What the documented snapshot.diff must report between two scenes.
pub fn model_diff(before: &Live, after: &Live) -> ModelDiff {
    let b = &before.scene;
    let a = &after.scene;
    let bn: BTreeSet<&String> = b.objects.keys().collect();
    let an: BTreeSet<&String> = a.objects.keys().collect();
    let mut changed = Vec::new();
    for name in bn.intersection(&an) {
        let name = *name;
        if b.objects[name] != a.objects[name] || before.vis.get(name) != after.vis.get(name) {
            changed.push(name.clone());
        }
    }
    changed.sort();
    let mut d = ModelDiff {
        objects: Names {
            added: sorted_names(an.difference(&bn).copied()),
            removed: sorted_names(bn.difference(&an).copied()),
            changed,
        },
        ..Default::default()
    };
    d.materials = Names {
        added: sorted_names(a.materials.difference(&b.materials)),
        removed: sorted_names(b.materials.difference(&a.materials)),
        changed: sorted_names(
            b.materials
                .intersection(&a.materials)
                .filter(|m| material_value(before, m) != material_value(after, m)),
        ),
    };
    let bm = mesh_names(before);
    let am = mesh_names(after);
    d.meshes_added = sorted_names(am.keys().filter(|n| !bm.contains_key(*n)));
    d.meshes_changed = sorted_names(
        am.keys()
            .filter(|n| bm.get(*n).is_some_and(|old| old != &am[*n])),
    );
    d
}

/// Numbers within the model epsilon, everything else exactly.
fn same(e: &Value, o: &Value) -> bool {
    model::compare(e, o).is_ok()
}

fn strings(v: &Value) -> Vec<String> {
    let mut out: Vec<String> = v
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| x.as_str().map(str::to_string))
        .collect();
    out.sort();
    out
}

fn block_names(block: &Value, key: &str) -> Vec<String> {
    strings(&block[key])
}

/// Checks a names block's counts and lists, returning (added, removed, changed) lengths.
fn check_block(prop: &str, name: &str, block: &Value) -> Result<(usize, usize, usize), Failure> {
    let mut counts = [0usize; 3];
    for (i, key) in ["added", "removed", "changed"].iter().enumerate() {
        let list = block_names(block, &format!("{key}_names"));
        let count = block[*key].as_u64().unwrap_or(u64::MAX) as usize;
        if count != list.len() {
            return Err(Failure::mismatch(
                format!("{prop}@datablocks.{name}.{key}"),
                json!(list.len()),
                json!(count),
            ));
        }
        if list.iter().collect::<BTreeSet<_>>().len() != list.len() {
            return Err(Failure::assert(
                format!("{prop}@datablocks.{name}.{key}.duplicate"),
                format!("{name}.{key} lists a name twice: {list:?}"),
            ));
        }
        counts[i] = count;
    }
    Ok((counts[0], counts[1], counts[2]))
}

/// Checks snapshot.diff against the model. `prop` names the property.
pub fn check_diff(prop: &str, obs: &Value, exp: &ModelDiff) -> Result<(), Failure> {
    let mm = |what: &str, e: Value, o: Value| Failure::mismatch(format!("{prop}@{what}"), e, o);
    let objects = &obs["objects"];
    for (key, want) in [
        ("added", &exp.objects.added),
        ("removed", &exp.objects.removed),
        ("changed", &exp.objects.changed),
    ] {
        if &strings(&objects[key]) != want {
            return Err(mm(
                &format!("objects.{key}"),
                json!(want),
                objects[key].clone(),
            ));
        }
    }
    let materials = &obs["materials"];
    for (key, want) in [
        ("added", &exp.materials.added),
        ("removed", &exp.materials.removed),
        ("changed", &exp.materials.changed),
    ] {
        if &strings(&materials[key]) != want {
            return Err(mm(
                &format!("materials.{key}"),
                json!(want),
                materials[key].clone(),
            ));
        }
    }

    let datablocks = obs["datablocks"]
        .as_object()
        .ok_or_else(|| Failure::assert(format!("{prop}@datablocks"), "missing datablocks"))?;
    let expected_kinds = [
        "scenes",
        "lights",
        "cameras",
        "meshes",
        "actions",
        "worlds",
        "collections",
        "armatures",
        "node_trees",
        "other",
    ];
    let got: BTreeSet<String> = datablocks.keys().cloned().collect();
    let want: BTreeSet<String> = expected_kinds.iter().map(|k| (*k).to_string()).collect();
    if got != want {
        return Err(mm("datablocks.kinds", json!(want), json!(got)));
    }
    let (mut added, mut removed, mut changed) = (0usize, 0usize, 0usize);
    for kind in expected_kinds {
        let (a, r, c) = check_block(prop, kind, &datablocks[kind])?;
        added += a;
        removed += r;
        changed += c;
    }
    let meshes = &datablocks["meshes"];
    for name in &exp.meshes_added {
        if !block_names(meshes, "added_names").contains(name) {
            return Err(mm(
                "datablocks.meshes.added",
                json!(name),
                meshes["added_names"].clone(),
            ));
        }
    }
    for name in &exp.meshes_changed {
        if !block_names(meshes, "changed_names").contains(name) {
            return Err(mm(
                "datablocks.meshes.changed",
                json!(name),
                meshes["changed_names"].clone(),
            ));
        }
        if block_names(meshes, "removed_names").contains(name) {
            return Err(mm("datablocks.meshes.removed", Value::Null, json!(name)));
        }
    }
    added += exp.objects.added.len() + exp.materials.added.len();
    removed += exp.objects.removed.len() + exp.materials.removed.len();
    changed += exp.objects.changed.len() + exp.materials.changed.len();
    let summary = &obs["summary"];
    for (key, total) in [("added", added), ("removed", removed), ("changed", changed)] {
        if summary[key].as_u64() != Some(total as u64) {
            return Err(mm(
                &format!("summary.{key}"),
                json!(total),
                summary[key].clone(),
            ));
        }
    }
    let unchanged = obs["unchanged"].as_u64().unwrap_or(u64::MAX);
    if summary["unchanged"].as_u64() != Some(unchanged) {
        return Err(mm(
            "summary.unchanged",
            json!(unchanged),
            summary["unchanged"].clone(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The test
// ---------------------------------------------------------------------------

pub struct SnapshotsTest;

pub struct App {
    d: Daemon,
    c: Client,
}

fn tenths(v: [i64; 3]) -> [f64; 3] {
    v.map(|x| x as f64 / 10.0)
}

/// Ok, or the error codes the reply may carry.
type Expect = Result<(), Vec<ErrorCode>>;

fn codes<T>(r: &Result<T, ErrorCode>) -> Expect {
    match r {
        Ok(_) => Ok(()),
        Err(c) => Err(vec![*c]),
    }
}

/// The reply must be ok when `exp` is, or fail with one of `exp`'s codes.
fn expect(prop: &str, r: Reply, exp: &Expect) -> Result<Value, Failure> {
    match exp {
        Ok(()) => r.expect_ok(prop),
        Err(codes) => match r.code() {
            Some(c) if codes.contains(&c) => Ok(Value::Null),
            _ => r.expect_err(prop, codes[0]).map(|_| Value::Null),
        },
    }
}

fn check_eq(prop: &str, what: &str, e: Value, o: &Value) -> Result<(), Failure> {
    if same(&e, o) {
        Ok(())
    } else {
        Err(Failure::mismatch(format!("{prop}@{what}"), e, o.clone()))
    }
}

fn vec3(min: i64, max: i64) -> GenDesc {
    g::tuple([g::int(min, max), g::int(min, max), g::int(min, max)])
}

fn op(tag: &str, fields: Vec<(&str, GenDesc)>) -> GenDesc {
    g::object([(tag, g::object(fields))])
}

fn names_gen(live: &Live) -> GenDesc {
    let existing: Vec<&String> = live.scene.objects.keys().collect();
    if existing.is_empty() {
        g::element(OBJ_NAMES)
    } else {
        g::frequency([(9, g::element(existing)), (1, g::element(OBJ_NAMES))])
    }
}

/// The free object names, so a generated create never collides.
fn free_names(live: &Live) -> Vec<&'static str> {
    OBJ_NAMES
        .iter()
        .copied()
        .filter(|n| !live.scene.objects.contains_key(*n))
        .collect()
}

fn free_mats(live: &Live) -> Vec<&'static str> {
    MATS.iter()
        .copied()
        .filter(|m| !live.scene.materials.contains(*m))
        .collect()
}

/// `name`, or the first free `name.001`, `name.002`, ... as Blender suffixes a data-block
/// whose name is taken (an orphan mesh of a deleted object still holds its name).
fn free_data_name(taken: &BTreeMap<u32, String>, name: &str) -> String {
    let used: BTreeSet<&String> = taken.values().collect();
    let mut candidate = name.to_string();
    let mut n = 1;
    while used.contains(&candidate) {
        candidate = format!("{name}.{n:03}");
        n += 1;
    }
    candidate
}

/// `script.run` params that key `name`'s rotation_euler[index], the bulk way `ba guide` writes
/// keys: a fresh action per call (so the channel holds exactly these keys),
/// `fcurve_ensure_for_datablock`, `keyframe_points.add`, one `foreach_set('co')`, one `update()`.
fn key_rotation(name: &str, index: i64, keys: &[(i64, f64)]) -> Value {
    let n = keys.len();
    let co = keys
        .iter()
        .map(|(f, v)| format!("{f}, {v}"))
        .collect::<Vec<_>>()
        .join(", ");
    json!({"code": format!(
        "const ob = D.objects.get('{name}')\n\
         ob.animation_data_create()\n\
         ob.animation_data.action = D.actions.new('{name}Anim')\n\
         const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, '{ROT}', {{index: {index}}})\n\
         fc.keyframe_points.add({n})\n\
         fc.keyframe_points.foreach_set('co', new Float32Array([{co}]))\n\
         fc.update()"
    )})
}

/// Runs one scene edit; the reply when the model expects it to apply, None when it must fail
/// with `found`'s code.
fn run_edit(app: &mut App, code: &str, found: &Expect) -> Result<Option<Value>, Failure> {
    let r = app.c.call("script.run", json!({ "code": code }))?;
    let v = expect("model", r, found)?;
    Ok(found.is_ok().then_some(v))
}

fn mesh_arrays(tri: bool) -> (String, String) {
    if tri {
        (
            "[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]".into(),
            "[[0, 1, 2]]".into(),
        )
    } else {
        (
            "[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]".into(),
            "[[0, 1, 2, 3], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]".into(),
        )
    }
}

impl SnapshotsTest {
    fn snap_pool(m: &Model) -> Vec<String> {
        let mut p: BTreeSet<String> = SNAP_NAMES.iter().map(|s| s.to_string()).collect();
        p.extend(m.snaps.keys().cloned());
        p.into_iter().collect()
    }

    /// Applies a scene edit to the daemon and the model. Returns the reply.
    fn scene_op(&self, app: &mut App, m: &mut Model, op: &Op) -> Result<Value, Failure> {
        let live = &mut m.live;
        // An edit of a missing object reads `D.objects.get(name)`, which is null: the script
        // throws (SCRIPT_ERROR) and its atomic run leaves the scene as it was; so does popping a
        // missing property (KeyError). Creates only take free names and material edits only
        // existing materials.
        let exists = match op {
            Op::Transform { name, .. }
            | Op::Prop { name, .. }
            | Op::Hide { name, .. }
            | Op::Vis { name, .. }
            | Op::Delete { name }
            | Op::Keyframe { name, .. }
            | Op::Drive { name, .. }
            | Op::Remesh { name, .. } => live.scene.objects.contains_key(name),
            Op::Create { .. } | Op::MatRough { .. } | Op::MatCreate { .. } => true,
            _ => unreachable!("not a scene edit"),
        } && match op {
            Op::Prop {
                name,
                key,
                val: None,
            } => live.scene.objects[name].custom_props.contains_key(key),
            _ => true,
        };
        let found: Expect = if exists {
            Ok(())
        } else {
            Err(vec![ErrorCode::ScriptError])
        };
        match op {
            Op::Create { name, kind, loc } => {
                let (t, mesh) = match kind.as_str() {
                    "cube" => (
                        "MESH",
                        Some(MeshCounts {
                            v: 8,
                            e: 12,
                            f: 6,
                            l: 24,
                        }),
                    ),
                    "plane" => (
                        "MESH",
                        Some(MeshCounts {
                            v: 4,
                            e: 4,
                            f: 1,
                            l: 4,
                        }),
                    ),
                    _ => ("EMPTY", None),
                };
                let data = mesh.map(|c| live.scene.new_data(Some(c)));
                let code = match kind.as_str() {
                    "cube" => format!(
                        "const me = D.meshes.new('{name}')\n\
                         me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], \
                         [[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]])\n\
                         const ob = D.objects.new('{name}', me)\n\
                         C.scene.collection.objects.link(ob)\n\
                         ob.location = [{}, {}, {}]",
                        tenths(*loc)[0],
                        tenths(*loc)[1],
                        tenths(*loc)[2]
                    ),
                    "plane" => format!(
                        "const me = D.meshes.new('{name}')\n\
                         me.from_pydata([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]], [], [[0,1,2,3]])\n\
                         const ob = D.objects.new('{name}', me)\n\
                         C.scene.collection.objects.link(ob)\n\
                         ob.location = [{}, {}, {}]",
                        tenths(*loc)[0],
                        tenths(*loc)[1],
                        tenths(*loc)[2]
                    ),
                    _ => format!(
                        "const ob = D.objects.new('{name}', null)\n\
                         C.scene.collection.objects.link(ob)\n\
                         ob.location = [{}, {}, {}]",
                        tenths(*loc)[0],
                        tenths(*loc)[1],
                        tenths(*loc)[2]
                    ),
                };
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                let data_name = data.map(|id| {
                    let n = free_data_name(&live.data_names, name);
                    live.data_names.insert(id, n.clone());
                    n
                });
                let _ = data_name;
                let mut o = Obj::new(t, data);
                o.location = tenths(*loc);
                live.scene.objects.insert(name.clone(), o);
                Ok(v)
            }
            Op::Transform {
                name,
                loc,
                rot,
                scale,
            } => {
                // A keyed channel follows its F-curve, so rotations of keyed objects stay put.
                let keyed = live.rot_keyed(name);
                let rot_set = if keyed {
                    String::new()
                } else {
                    format!(
                        "ob.rotation_euler = [{}, {}, {}]\n",
                        tenths(*rot)[0],
                        tenths(*rot)[1],
                        tenths(*rot)[2]
                    )
                };
                let code = format!(
                    "const ob = D.objects.get('{name}')\n\
                     ob.location = [{}, {}, {}]\n\
                     ob.scale = [{}, {}, {}]\n{rot_set}",
                    tenths(*loc)[0],
                    tenths(*loc)[1],
                    tenths(*loc)[2],
                    tenths(*scale)[0],
                    tenths(*scale)[1],
                    tenths(*scale)[2],
                );
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                let o = live.scene.objects.get_mut(name).unwrap();
                o.location = tenths(*loc);
                o.scale = tenths(*scale);
                if !keyed {
                    o.rotation = tenths(*rot);
                }
                Ok(v)
            }
            Op::Prop { name, key, val } => {
                let value = val.as_ref().map(PropVal::json).unwrap_or(Value::Null);
                let code = match val {
                    Some(_) => format!(
                        "D.objects.get('{name}')['{key}'] = {}",
                        serde_json::to_string(&value).unwrap()
                    ),
                    None => format!("D.objects.get('{name}').pop('{key}')"),
                };
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                let o = live.scene.objects.get_mut(name).unwrap();
                match val {
                    Some(_) => o.custom_props.insert(key.clone(), value),
                    None => o.custom_props.remove(key),
                };
                Ok(v)
            }
            Op::Hide { name, viewport, on } => {
                let field = if *viewport {
                    "hide_viewport"
                } else {
                    "hide_render"
                };
                let code = format!("D.objects.get('{name}').{field} = {on}");
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                let o = live.scene.objects.get_mut(name).unwrap();
                if *viewport {
                    o.hide_viewport = *on;
                } else {
                    o.hide_render = *on;
                }
                Ok(v)
            }
            Op::Vis { name, prop, away } => {
                let (field, default_away) = VIS_PROPS[*prop % VIS_PROPS.len()];
                // Away from the default means writing default_away; back means its opposite.
                let value = if *away { default_away } else { !default_away };
                let code = format!("D.objects.get('{name}').{field} = {value}");
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                let props = live.vis.entry(name.clone()).or_default();
                if *away {
                    props.insert(field.to_string(), default_away);
                } else {
                    props.remove(field);
                }
                if props.is_empty() {
                    live.vis.remove(name);
                }
                Ok(v)
            }
            Op::MatCreate { mat } => {
                let code = format!("const m = D.materials.new('{mat}')\nm.use_nodes = true");
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                live.scene.materials.insert(mat.clone());
                Ok(v)
            }
            Op::MatRough { mat, value } => {
                let path =
                    "node_tree.nodes.get('Principled BSDF').inputs.get('Roughness').default_value";
                let code = format!(
                    "D.materials.get('{mat}').{path} = {}",
                    (*value as f64) / 10.0
                );
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                live.rough.insert(mat.clone(), *value);
                Ok(v)
            }
            Op::Delete { name } => {
                let code = format!("D.objects.remove(D.objects.get('{name}'))");
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                live.delete_obj(name);
                Ok(v)
            }
            Op::Keyframe {
                name,
                index,
                v1,
                f2,
                v2,
            } => {
                let (a, b) = (*v1 as f64 / 10.0, *v2 as f64 / 10.0);
                let keys = vec![(1, a), (*f2, b)];
                let r = app
                    .c
                    .call("script.run", key_rotation(name, *index, &keys))?;
                let v = expect("model", r, &found)?;
                if !exists {
                    return Ok(v);
                }
                let action = live.new_action();
                let per_object = live.keys.entry(name.clone()).or_default();
                per_object.clear();
                let k = per_object.entry(*index).or_default();
                k.insert(1, *v1);
                k.insert(*f2, *v2);
                live.sync_fcurves(name);
                live.scene.objects.get_mut(name).unwrap().action = Some(action);
                // The scene stays on frame 1, where the first key puts the rotation. A
                // viewport-hidden object keeps its own value instead (the tagged update skips
                // objects disabled in viewports).
                if !live.scene.objects[name].hide_viewport {
                    live.scene.objects.get_mut(name).unwrap().rotation[*index as usize] = a;
                }
                Ok(v)
            }
            Op::Drive { name, index, expr } => {
                let code = format!(
                    "const ob = D.objects.get('{name}')\n\
                     ob.driver_remove('{DRIVEN}', {index})\n\
                     ob.driver_add('{DRIVEN}', {index})\n\
                     const d = ob.animation_data.drivers.filter(\
                     (x) => x.data_path === '{DRIVEN}' && x.array_index === {index})[0]\n\
                     d.driver.type = 'SCRIPTED'\n\
                     d.driver.expression = '{expr}'"
                );
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                live.scene
                    .objects
                    .get_mut(name)
                    .unwrap()
                    .set_driver(DRIVEN, *index, expr);
                Ok(v)
            }
            Op::Remesh { name, tri } => {
                let (verts, faces) = mesh_arrays(*tri);
                // from_pydata appends (vertices.add, then foreach_set over every vertex), so the
                // old geometry goes first.
                let code = format!(
                    "const me = D.objects.get('{name}').data\nme.clear_geometry()\nme.from_pydata({verts}, [], {faces})"
                );
                let Some(v) = run_edit(app, &code, &found)? else {
                    return Ok(Value::Null);
                };
                let d = live.scene.objects[name].data.unwrap();
                live.scene.datas.get_mut(&d).unwrap().mesh = Some(if *tri {
                    MeshCounts {
                        v: 3,
                        e: 3,
                        f: 1,
                        l: 3,
                    }
                } else {
                    // A quad base plus four triangles: 5 faces, 4 base + 4 side edges.
                    MeshCounts {
                        v: 5,
                        e: 8,
                        f: 5,
                        l: 16,
                    }
                });
                Ok(v)
            }
            _ => unreachable!("not a scene edit"),
        }
    }

    /// The live scene equals the model through the bpy probe.
    fn check_live(&self, app: &mut App, m: &Model, prop: &str) -> Result<(), Failure> {
        let expected = m.live.scene.view(Source::Probe);
        let mut observed = model::probe_view(&probe(&mut app.c)?);
        model::align_rotations(&expected, &mut observed);
        if let Err(mm) = model::compare(&expected, &observed) {
            return Err(Failure::assert(
                format!("{prop}@{}", mm.field),
                mm.message(),
            ));
        }
        Ok(())
    }

    /// One .blend per model snapshot in the session's scratch dir, and Blender's session temp dir
    /// (`blender_*`, which ba-daemon keeps there), nothing else.
    fn check_files(&self, app: &App, m: &Model) -> Result<(), Failure> {
        let mut obs: BTreeSet<String> = BTreeSet::new();
        let mut blender_tmp = 0;
        if let Ok(rd) = std::fs::read_dir(app.d.scratch_dir()) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with("blender_") && e.path().is_dir() {
                    blender_tmp += 1;
                } else {
                    obs.insert(name);
                }
            }
        }
        if blender_tmp != 1 {
            return Err(Failure::assert(
                "M-SNAP-2@files",
                format!(
                    "{} holds {blender_tmp} Blender session temp dirs (blender_*), not one",
                    app.d.scratch_dir().display()
                ),
            ));
        }
        let exp: BTreeSet<String> = m
            .snaps
            .keys()
            .map(|n| format!("{}.blend", safe_filename(n)))
            .collect();
        if exp != obs {
            return Err(Failure::mismatch("M-SNAP-2@files", exp, obs));
        }
        Ok(())
    }

    fn check_current_diff(
        &self,
        app: &mut App,
        m: &Model,
        prop: &str,
        exact: bool,
    ) -> Result<(), Failure> {
        let Some(cur) = m.current.clone() else {
            return Ok(());
        };
        let obs = app
            .c
            .call("snapshot.diff", json!({"name": cur}))?
            .expect_ok(prop)?;
        check_eq(prop, "diff.snapshot", json!(cur), &obs["snapshot"])?;
        let exp = model_diff(&m.snaps[&cur].live, &m.live);
        check_diff(prop, &obs, &exp)?;
        // Every object, material and mesh datablock the snapshot saved hashes identically right
        // after a restore or save, so unchanged is at least their number.
        let same = exact
            && exp.objects.added.is_empty()
            && exp.objects.removed.is_empty()
            && exp.objects.changed.is_empty()
            && exp.materials.added.is_empty()
            && exp.materials.removed.is_empty()
            && exp.materials.changed.is_empty()
            && exp.meshes_added.is_empty()
            && exp.meshes_changed.is_empty();
        if same {
            let snap = &m.snaps[&cur].live;
            let minimum =
                snap.scene.objects.len() + snap.scene.materials.len() + snap.data_names.len();
            let unchanged = obs["unchanged"].as_u64().unwrap_or(0) as usize;
            if unchanged < minimum {
                return Err(Failure::mismatch(
                    format!("{prop}@unchanged"),
                    json!(minimum),
                    json!(unchanged),
                ));
            }
            if obs["summary"]["added"] != json!(0)
                || obs["summary"]["removed"] != json!(0)
                || obs["summary"]["changed"] != json!(0)
            {
                return Err(Failure::assert(
                    format!("{prop}@empty"),
                    format!("snapshot.diff after a restore/save is not empty: {obs}"),
                ));
            }
        }
        Ok(())
    }

    fn verify(&self, app: &mut App, m: &Model, live_prop: &str) -> Result<(), Failure> {
        self.check_live(app, m, live_prop)?;
        self.check_files(app, m)?;
        let diff_prop = if live_prop == "M-SNAP-1" {
            "M-SNAP-1"
        } else {
            "M-SNAP-2"
        };
        self.check_current_diff(app, m, diff_prop, live_prop == "M-SNAP-1")
    }

    /// Applies a snapshot or file command; returns the reply and the property the live-scene
    /// check after it belongs to.
    fn snapshot_op(
        &self,
        app: &mut App,
        m: &mut Model,
        op: &Op,
    ) -> Result<(Value, &'static str), Failure> {
        match op {
            Op::Save { name } => {
                let p = "model";
                let mut next = m.clone();
                let res = next.save(name.as_deref());
                let params = match name {
                    Some(n) => json!({"name": n}),
                    None => json!({}),
                };
                let v = expect(p, app.c.call("snapshot.save", params)?, &codes(&res))?;
                if let Ok((n, parent)) = res {
                    check_eq(p, "save.name", json!(n), &v["name"])?;
                    check_eq(p, "save.parent", json!(parent), &v["parent"])?;
                    let objects = next.live.scene.objects.len();
                    check_eq(p, "save.object_count", json!(objects), &v["object_count"])?;
                    let path = Model::snapshot_path(&app.d.scratch_dir(), &n);
                    check_eq(p, "save.path", json!(path), &v["path"])?;
                    check_eq(p, "save.note", Value::Null, &v["note"])?;
                    if !v["created_at"].is_string() || v["bytes"].as_u64().unwrap_or(0) == 0 {
                        return Err(Failure::assert(
                            format!("{p}@save.meta"),
                            format!("snapshot.save returned no usable timestamp/bytes: {v}"),
                        ));
                    }
                    *m = next;
                    return Ok((v, "M-SNAP-1"));
                }
                Ok((v, "model"))
            }
            Op::Restore { by } => {
                let p = match by {
                    Restore::Steps(_) => "M-SNAP-3",
                    _ => "M-SNAP-1",
                };
                let mut next = m.clone();
                let res = next.restore(by);
                let exp = codes(&res);
                let params = match by {
                    Restore::Name(n) => json!({"name": n}),
                    Restore::Steps(s) => json!({"steps": s}),
                    Restore::Current => json!({}),
                };
                let r = app.c.call("snapshot.restore", params)?;
                let v = expect(p, r, &exp)?;
                if let Ok(n) = res {
                    check_eq(p, "restore.name", json!(n), &v["name"])?;
                    let objects = next.live.scene.objects.len();
                    check_eq(
                        p,
                        "restore.object_count",
                        json!(objects),
                        &v["object_count"],
                    )?;
                    *m = next;
                    return Ok((v, "M-SNAP-1"));
                }
                Ok((v, "model"))
            }
            Op::Diff { name } => {
                let p = "M-SNAP-2";
                let res = m.diff_target(name.as_deref());
                let exp = codes(&res);
                let params = match name {
                    Some(n) => json!({"name": n}),
                    None => json!({}),
                };
                let r = app.c.call("snapshot.diff", params)?;
                let v = expect(p, r, &exp)?;
                if let Ok(n) = res {
                    let s = &m.snaps[&n];
                    check_eq(p, "diff.snapshot", json!(n), &v["snapshot"])?;
                    check_diff(p, &v, &model_diff(&s.live, &m.live))?;
                }
                Ok((v, "model"))
            }
            Op::FileSave { slot } => {
                let path = app.d.dir().join(format!("f{slot}.blend"));
                let v = app
                    .c
                    .call("session.save", json!({"path": path.to_string_lossy()}))?
                    .expect_ok("M-SNAP-5")?;
                check_eq(
                    "M-SNAP-5",
                    "save.path",
                    json!(path.to_string_lossy()),
                    &v["path"],
                )?;
                if v["bytes"].as_u64().unwrap_or(0) == 0 {
                    return Err(Failure::assert(
                        "M-SNAP-5@save.bytes",
                        format!("session.save wrote no bytes: {v}"),
                    ));
                }
                m.files.insert(*slot, m.live.saved());
                Ok((v, "model"))
            }
            Op::FileOpen { slot } => {
                let path = app.d.dir().join(format!("f{slot}.blend"));
                let v = app
                    .c
                    .call("session.open", json!({"path": path.to_string_lossy()}))?
                    .expect_ok("M-SNAP-5")?;
                if !m.bug(BUG_OPEN) {
                    m.live = m.files[slot].clone();
                }
                let objects = m.live.scene.objects.len();
                check_eq(
                    "M-SNAP-5",
                    "open.object_count",
                    json!(objects),
                    &v["object_count"],
                )?;
                Ok((v, "M-SNAP-5"))
            }
            _ => unreachable!("not a snapshot op"),
        }
    }
}

impl AppTest for SnapshotsTest {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = St;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "snapshots".into(),
            description: Some(
                "Snapshot save/restore/undo/diff over script.run scene edits, and session.save/open (M-SNAP-1..3, 5)"
                    .into(),
            ),
            max_steps: Some(30),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<St>) -> Result<App, Failure> {
        let d = Daemon::start(&ctx.host, DaemonOpts::direct("snapshots"))?;
        let mut c = d.client()?;
        c.call("session.reset", json!({"clear_snapshots": true}))?
            .expect_ok("open")?;
        ctx.state.0.bug = ctx.bug.clone();
        let mut app = App { d, c };
        self.verify(&mut app, &ctx.state.0, "model")?;
        Ok(app)
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.d]
    }

    fn choices(&self, _app: &App, ctx: &Ctx<St>) -> Vec<Choice<Op>> {
        let m = &ctx.state.0;
        let pool = Self::snap_pool(m);
        let names = names_gen(&m.live);
        let none = || g::constant(Value::Null);
        let mut out = vec![
            Choice::generated(
                "save",
                op("Save", vec![("name", g::option(g::element(SNAP_NAMES)))]),
            )
            .weight(5),
            Choice::generated(
                "restore",
                op(
                    "Restore",
                    vec![(
                        "by",
                        g::frequency([
                            (9, g::object([("Name", g::element(pool.clone()))])),
                            (2, g::object([("Name", g::element(UNDO_WORDS))])),
                            (9, g::object([("Steps", g::int(-4, -1))])),
                            (1, g::constant("Current")),
                        ]),
                    )],
                ),
            )
            .weight(5),
            Choice::generated(
                "diff",
                op(
                    "Diff",
                    vec![("name", g::frequency([(1, none()), (9, g::element(pool))]))],
                ),
            )
            .weight(2),
            Choice::generated("file_save", op("FileSave", vec![("slot", g::int(0, 1))])).weight(2),
        ];
        let free = free_names(&m.live);
        if !free.is_empty() {
            out.push(
                Choice::generated(
                    "create",
                    op(
                        "Create",
                        vec![
                            ("name", g::element(free)),
                            ("kind", g::element(["cube", "plane", "empty"])),
                            ("loc", vec3(-30, 30)),
                        ],
                    ),
                )
                .weight(4),
            );
        }
        if !m.files.is_empty() {
            let slots: Vec<u32> = m.files.keys().copied().collect();
            out.push(
                Choice::generated(
                    "file_open",
                    op("FileOpen", vec![("slot", g::element(slots))]),
                )
                .weight(3),
            );
        }
        let mats_free = free_mats(&m.live);
        if !mats_free.is_empty() {
            out.push(
                Choice::generated(
                    "mat_create",
                    op("MatCreate", vec![("mat", g::element(mats_free))]),
                )
                .weight(2),
            );
        }
        if !m.live.scene.objects.is_empty() {
            out.extend([
                Choice::generated(
                    "transform",
                    op(
                        "Transform",
                        vec![
                            ("name", names.clone()),
                            ("loc", vec3(-30, 30)),
                            ("rot", vec3(-30, 30)),
                            ("scale", vec3(1, 30)),
                        ],
                    ),
                )
                .weight(4),
                Choice::generated(
                    "prop",
                    op(
                        "Prop",
                        vec![
                            ("name", names.clone()),
                            ("key", g::element(PROP_KEYS)),
                            (
                                "val",
                                g::frequency([
                                    (3, g::object([("Int", g::int(-5, 5))])),
                                    (3, g::object([("Float", g::int(-20, 20))])),
                                    (2, g::object([("Str", g::element(["x", "y"]))])),
                                    (2, g::object([("Vec", vec3(-10, 10))])),
                                    (1, g::constant("Null")),
                                    (2, none()),
                                ]),
                            ),
                        ],
                    ),
                )
                .weight(3),
                Choice::generated(
                    "vis",
                    op(
                        "Vis",
                        vec![
                            ("name", names.clone()),
                            ("prop", g::int(0, VIS_PROPS.len() as i64 - 1)),
                            ("away", g::boolean()),
                        ],
                    ),
                )
                .weight(3),
                Choice::generated(
                    "hide",
                    op(
                        "Hide",
                        vec![
                            ("name", names.clone()),
                            ("viewport", g::boolean()),
                            ("on", g::boolean()),
                        ],
                    ),
                )
                .weight(2),
                Choice::generated("delete", op("Delete", vec![("name", names.clone())])).weight(2),
                Choice::generated(
                    "keyframe",
                    op(
                        "Keyframe",
                        vec![
                            ("name", names.clone()),
                            ("index", g::int(0, 2)),
                            ("v1", g::int(-30, 30)),
                            ("f2", g::int(2, 20)),
                            ("v2", g::int(-30, 30)),
                        ],
                    ),
                )
                .weight(2),
                Choice::generated(
                    "drive",
                    op(
                        "Drive",
                        vec![
                            ("name", names),
                            ("index", g::int(0, 3)),
                            ("expr", g::element(EXPRS)),
                        ],
                    ),
                )
                .weight(2),
            ]);
        }
        if !m.live.scene.materials.is_empty() {
            let mats: Vec<&String> = m.live.scene.materials.iter().collect();
            out.push(
                Choice::generated(
                    "mat_rough",
                    op(
                        "MatRough",
                        vec![("mat", g::element(mats)), ("value", g::int(0, 10))],
                    ),
                )
                .weight(3),
            );
        }
        let meshes: Vec<&String> = m
            .live
            .scene
            .objects
            .keys()
            .filter(|n| m.live.is_mesh(n))
            .collect();
        if !meshes.is_empty() {
            out.push(Choice::generated(
                "remesh",
                op(
                    "Remesh",
                    vec![("name", g::element(meshes)), ("tri", g::boolean())],
                ),
            ));
        }
        out
    }

    fn act(&self, app: &mut App, op: Op, ctx: &mut Ctx<St>) -> Result<Value, Failure> {
        let m = &mut ctx.state.0;
        let (v, live_prop) = if op.is_snapshot_op() {
            self.snapshot_op(app, m, &op)?
        } else {
            (self.scene_op(app, m, &op)?, "model")
        };
        self.verify(app, m, live_prop)?;
        Ok(v)
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    vec![test(SnapshotsTest)]
}
