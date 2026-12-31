//! authoring: scene authoring through script.run (bpy-identical JavaScript) against the scene
//! model (tear/PROPERTIES.md).
//!
//! **M-AUTH-1** after every op, scene.inspect + scene.object_inspect agree with the model
//! (objects, types, local transforms, parents, collections, visibility, material slots,
//! modifiers, constraints, custom props incl. arrays, drivers, keyframes, mesh counts).
//! **M-AUTH-2** the independent bpy.data probe (script.run) agrees with the model, material node
//! graphs included. **M-AUTH-3** a program that makes a valid edit and then one Blender refuses
//! fails with the documented code and rolls the scene back (both oracles). M-ALL-1/2/3 come from
//! the harness. Every check is enforced: there are no known-bug masks.
//!
//! Each op is the program an agent would write with bpy (ba guide): primitives through
//! bpy.ops.mesh, other objects through D.objects.new, Object.parent and matrix_parent_inverse,
//! ob.copy(), bpy.ops.object.join and modifier_apply with a context override, D.materials,
//! node_tree, modifiers/constraints.new, ID properties with id_properties_ui, driver_add, and
//! session.reset/save/open. The model follows Blender's semantics for them, checked against
//! stock Blender 5.3: a taken name gets the lowest free numbered variant (objects, materials,
//! modifiers, constraints); assigning a parent resets the parent inverse and a parent that would
//! make a loop is ignored; D.objects.remove and join leave children unparented at their local
//! transform; join merges material slots as mesh_join.cc does and ignores non-mesh selections;
//! modifiers.new returns null for a type the object can't take; applying one modifier evaluates
//! it alone (shown or not), and a subdivision with no levels can't be applied. Values are
//! generated on tear's tape (names, indices, tenths) so they shrink; an index picks the object
//! at that position modulo the object count.
//!
//! World matrices: programs that read an object's world matrix (keep-transform reparenting,
//! parenting on create, look_at, joining a parent into its child) read Blender's *evaluated*
//! matrix_world, which includes constraint effects. The model doesn't evaluate constraints, so
//! such an op is skipped when an active constraint (unmuted, influence > 0, with a target) sits
//! on an object whose world matrix it reads.
//!
//! Not modelled: delta rotation on an object whose Euler triple came from a matrix decomposition
//! (several triples are equal; which one Blender holds isn't defined), which modifier types
//! curve/text objects accept (the return value decides; a refusal must leave the scene
//! unchanged), applying a curve or text object's modifiers, joining curves, look_at straight
//! up/down (the up-axis fallback) or at the object's own origin, the default node tree of a new
//! material.

use crate::harness::client::check_error;
use crate::harness::{self, AppTest, Choice, Client, Ctx, Daemon, DaemonOpts};
use crate::model::{self, Constraint, FCurve, Graph, MeshCounts, Modifier, Obj, Scene, Source, V3};
use ba_core::engine_abi::ErrorCode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tear_host::{ErasedTest, Failure, GenDesc, TestInfo, g};

/// The planted bug --plant-bug selects: the model forgets renames (M-AUTH-1).
const BUG: &str = "skip-rename";
/// Other plants (--bug-name): linked duplicates modelled as deep copies (M-AUTH-2 only: the probe
/// sees data sharing), the wrong expected code for a missing object (M-AUTH-3), an error checked
/// without its fix hint (M-ALL-2), a mesh buffer of the daemon left in its scratch dir (M-ALL-3).
const BUG_LINKED: &str = "linked-as-deep";
const BUG_CODE: &str = "wrong-error-code";
const BUG_HINT: &str = "drop-fix-hint";
const BUG_LEAK: &str = "leak-mesh-buffer";
/// Planted: the last requested frame is not keyed, so the channel is missing it.
const BUG_KEYS: &str = "key-skips-last";
/// Planted: the F-modifier is added twice, so each curve carries one more than the model knows.
const BUG_FMOD: &str = "fmod-added-twice";
const MAX_OBJECTS: usize = 8;

const COLLECTIONS: [&str; 2] = ["ColA", "ColB"];
const MATERIALS: [&str; 3] = ["Mat", "Red", "Blue"];
const KINDS: [&str; 9] = [
    "cube",
    "plane",
    "ico_sphere",
    "monkey",
    "empty",
    "camera",
    "light",
    "curve",
    "text",
];
const MOD_KINDS: [&str; 3] = ["SUBSURF", "SMOOTH", "DISPLACE"];
const CON_KINDS: [&str; 4] = ["COPY_LOCATION", "LIMIT_LOCATION", "TRACK_TO", "COPY_SCALE"];
const PROP_KEYS: [&str; 3] = ["p", "q", "r"];
/// (track_axis, up_axis) pairs look_at is driven with.
const LOOK_AXES: [(&str, &str); 4] = [("-Z", "Y"), ("Y", "Z"), ("X", "Z"), ("-Y", "Z")];
/// Shader nodes nodegraph.apply builds: (name, type).
const GNODES: [(&str, &str); 3] = [
    ("Output", "ShaderNodeOutputMaterial"),
    ("Principled", "ShaderNodeBsdfPrincipled"),
    ("Noise", "ShaderNodeTexNoise"),
];
/// Links between them: (from node, from socket identifier, to node, to socket identifier).
const GLINKS: [(&str, &str, &str, &str); 2] = [
    ("Principled", "BSDF", "Output", "Surface"),
    ("Noise", "Fac", "Principled", "Roughness"),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PropVal {
    /// 0 float, 1 float array, 2 {default,min,max} metadata, 3 delete (pop), 4 None (null).
    pub kind: i64,
    pub v: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bad {
    pub kind: i64,
    pub a: i64,
    pub b: i64,
    pub name: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Op {
    Create {
        kind: String,
        name: Option<String>,
        loc: [i64; 3],
        parent: Option<i64>,
        collection: Option<String>,
    },
    FromData {
        name: Option<String>,
        shape: i64,
        replace: Option<i64>,
        loc: [i64; 3],
    },
    MatCreate {
        name: String,
    },
    Reset,
    SaveOpen,
    Invalid(Bad),
    Transform {
        obj: i64,
        loc: [i64; 3],
        rot: Option<[i64; 3]>,
        scale: Option<i64>,
        delta: bool,
    },
    LookAt {
        obj: i64,
        target: [i64; 3],
        axes: i64,
    },
    Bake {
        obj: i64,
    },
    Rename {
        obj: i64,
        new_name: String,
    },
    Reparent {
        obj: i64,
        parent: Option<i64>,
        keep: bool,
    },
    Hide {
        obj: i64,
        viewport: Option<bool>,
        render: Option<bool>,
    },
    Prop {
        obj: i64,
        key: String,
        val: PropVal,
    },
    MoveCollection {
        obj: i64,
        collection: String,
    },
    Delete {
        objs: Vec<i64>,
    },
    Duplicate {
        obj: i64,
        new_name: Option<String>,
        linked: bool,
        offset: [i64; 3],
    },
    Join {
        target: i64,
        sources: Vec<i64>,
        keep: bool,
    },
    MatAssign {
        obj: i64,
        mat: i64,
        slot: i64,
    },
    NodeGraph {
        mat: String,
        nodes: [bool; 3],
        links: bool,
        patch: bool,
    },
    ModAdd {
        obj: i64,
        kind: String,
        name: Option<String>,
        levels: i64,
    },
    ModSet {
        obj: i64,
        m: i64,
        show: Option<bool>,
        levels: Option<i64>,
        index: Option<i64>,
    },
    ModRemove {
        obj: i64,
        m: i64,
    },
    ModApply {
        obj: i64,
        m: Option<i64>,
    },
    ConAdd {
        obj: i64,
        kind: String,
        name: Option<String>,
        target: Option<i64>,
        influence: i64,
    },
    ConSet {
        obj: i64,
        c: i64,
        influence: Option<i64>,
        mute: Option<bool>,
        target: Option<i64>,
    },
    ConRemove {
        obj: i64,
        c: i64,
    },
    Controls {
        obj: i64,
        name: String,
        default: i64,
    },
    Drive {
        obj: i64,
        index: i64,
        target: i64,
        k: i64,
    },
    Undrive {
        obj: i64,
        index: Option<i64>,
    },
    /// Keys color[index] at `frames` (value 0.5), through the bpy binding's bulk path;
    /// `stepped` adds the channel's STEPPED F-modifier.
    Key {
        obj: i64,
        index: i64,
        frames: Vec<i64>,
        stepped: bool,
    },
    /// Adds an F-modifier to every F-curve of the object's action.
    FMod {
        obj: i64,
        kind: String,
    },
}

pub struct App {
    d: Daemon,
    c: Client,
    planted: Option<PathBuf>,
}

fn tenth(v: i64) -> f64 {
    v as f64 / 10.0
}

fn v3(v: [i64; 3]) -> [f64; 3] {
    [tenth(v[0]), tenth(v[1]), tenth(v[2])]
}

fn idx() -> GenDesc {
    g::int(0, MAX_OBJECTS as i64 - 1)
}

fn name_gen() -> GenDesc {
    g::alphanumeric().min_len(1).max_len(5)
}

fn tup(lo: i64, hi: i64) -> GenDesc {
    g::tuple([g::int(lo, hi), g::int(lo, hi), g::int(lo, hi)])
}

fn op(tag: &str, fields: Vec<(&str, GenDesc)>) -> GenDesc {
    g::object([(tag, g::object(fields))])
}

/// A program that keys `name`'s color[index] the bulk way `ba guide` shows. The
/// object's action is kept (a linked copy shares it), so the channel's existing points are read
/// back with `foreach_get` and written again together with `add` in one `foreach_set`, then the
/// curve is updated once. `stepped` adds the channel's STEPPED modifier.
fn key_color(name: &str, index: i64, add: &[i64], stepped: bool) -> String {
    let mut code = format!(
        "const ob = D.objects.get('{name}')\n\
         ob.animation_data_create()\n\
         if (!ob.animation_data.action) ob.animation_data.action = D.actions.new('{name}Anim')\n\
         const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'color', {{index: {index}}})"
    );
    if !add.is_empty() {
        let n = add.len();
        let co = add
            .iter()
            .map(|f| format!("{f}, 0.5"))
            .collect::<Vec<_>>()
            .join(", ");
        code.push_str(&format!(
            "\nconst have = fc.keyframe_points.length\n\
             const co = new Float32Array((have + {n}) * 2)\n\
             if (have) fc.keyframe_points.foreach_get('co', co.subarray(0, have * 2))\n\
             co.set([{co}], have * 2)\n\
             fc.keyframe_points.add({n})\n\
             fc.keyframe_points.foreach_set('co', co)\n\
             fc.update()"
        ));
    }
    if stepped {
        code.push_str("\nfc.modifiers.new('STEPPED')");
    }
    code
}

/// A program that adds `times` F-modifiers of `kind` to every F-curve of `name`'s action.
fn fmod_all(name: &str, kind: &str, times: usize) -> String {
    format!(
        "const ob = D.objects.get('{name}')\n\
         const ad = ob.animation_data\n\
         const act = ad ? ad.action : null\n\
         if (act) for (const layer of act.layers) for (const strip of layer.strips) {{\n\
         const bag = strip.channelbag(ad.action_slot)\n\
         if (bag) for (const fc of bag.fcurves) for (let i = 0; i < {times}; i++) fc.modifiers.new('{kind}')\n\
         }}"
    )
}

/// Whether a modifiers.new call must add the modifier, must return null (the object type takes
/// no modifiers), or either (Blender decides per type).
#[derive(Clone, Copy)]
enum Added {
    Always,
    Never,
    Either,
}

/// A JavaScript string literal.
fn q(s: &str) -> String {
    json!(s).to_string()
}

fn js_v3(v: V3) -> String {
    json!(v).to_string()
}

/// Script helpers: `coll(name)` gets or makes a collection linked under the scene's, and
/// `relink(ob, to)` makes `to` the object's only collection.
const COLL_JS: &str = "function collections() { const out = [C.scene.collection]; for (const c of D.collections) out.push(c); return out }\n\
function coll(n) { let c = D.collections.get(n); if (!c) { c = D.collections.new(n); C.scene.collection.children.link(c) } return c }\n\
function relink(ob, to) { for (const c of collections()) if (c.objects.get(ob.name)) c.objects.unlink(ob); to.objects.link(ob) }\n";

/// The bpy.ops.mesh call that adds a mesh primitive (None: not a mesh kind).
fn primitive_op(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "cube" => "primitive_cube_add()",
        "plane" => "primitive_plane_add()",
        "ico_sphere" => "primitive_ico_sphere_add({subdivisions: 1})",
        "monkey" => "primitive_monkey_add()",
        _ => return None,
    })
}

/// The data-block expression D.objects.new takes for a non-mesh kind.
fn object_data_js(kind: &str, name: &str) -> String {
    let n = q(name);
    match kind {
        "camera" => format!("D.cameras.new({n})"),
        "light" => format!("D.lights.new({n}, 'POINT')"),
        "curve" => format!("D.curves.new({n}, 'CURVE')"),
        "text" => format!("D.curves.new({n}, 'FONT')"),
        _ => "null".into(),
    }
}

/// Removes objects the way D.objects.remove does: children lose the parent but keep their local
/// transform and parent inverse (so they move to it), and constraint targets on them clear.
fn remove(s: &mut Scene, names: &[String]) {
    for o in s.objects.values_mut() {
        if o.parent.as_ref().is_some_and(|p| names.contains(p)) {
            o.parent = None;
        }
        for c in &mut o.constraints {
            if c.target.as_ref().is_some_and(|t| names.contains(t)) {
                c.target = None;
            }
        }
    }
    for n in names {
        s.objects.remove(n);
    }
    s.gc_datas();
}

/// Object.parent assignment (object_relations.cc parent_set): the object itself is refused
/// (PROP_ID_SELF_CHECK, nothing changes); otherwise the parent inverse resets and a parent that
/// would make a loop clears the parent. With `keep` the program then sets the parent inverse to
/// the requested parent's inverted world (identity for none) and matrix_world back to the old
/// world matrix.
fn reparent(s: &mut Scene, name: &str, parent: Option<&str>, keep: bool) {
    let w = s.world(name);
    let pinv = parent
        .map(|p| model::inv(&s.world(p)).unwrap_or_else(model::ident))
        .unwrap_or_else(model::ident);
    if parent != Some(name) {
        let looped = parent.is_some_and(|p| s.is_ancestor(name, p));
        let o = s.objects.get_mut(name).unwrap();
        o.parent = parent.filter(|_| !looped).map(str::to_string);
        o.parent_inverse = model::ident();
    }
    if !keep {
        return;
    }
    let o = s.objects.get_mut(name).unwrap();
    o.parent_inverse = pinv;
    let pw = match o.parent.clone().filter(|p| s.objects.contains_key(p)) {
        Some(p) => model::mul(&s.world(&p), &pinv),
        None => model::ident(),
    };
    let local = model::mul(&model::inv(&pw).unwrap_or_else(model::ident), &w);
    s.objects.get_mut(name).unwrap().set_local_matrix(&local);
}

/// bpy.ops.object.join of mesh `source` into mesh `target` (mesh_join.cc): the counts add up,
/// the material slots become the distinct slots of target then source (an object with none
/// counts as one empty slot, and slots that are all empty disappear when the target had none),
/// a joined parent of the target leaves it at its world matrix, and the source is removed
/// (`keep`: a full copy of it was joined instead).
fn join(s: &mut Scene, target: &str, source: &str, keep: bool) {
    let mut slots: Vec<Option<String>> = Vec::new();
    for x in [target, source] {
        let own = s.slots(x);
        let own = if own.is_empty() { vec![None] } else { own };
        for m in own {
            if !slots.contains(&m) {
                slots.push(m);
            }
        }
    }
    if s.slots(target).is_empty() && slots == [None] {
        slots.clear();
    }
    let counts = s.mesh(target).unwrap().add(s.mesh(source).unwrap());
    let d = s.objects[target].data.unwrap();
    let data = s.datas.get_mut(&d).unwrap();
    data.mesh = Some(counts);
    data.materials = slots;
    if keep {
        return;
    }
    if s.objects[target].parent.as_deref() == Some(source) {
        let w = s.world(target);
        let o = s.objects.get_mut(target).unwrap();
        o.parent = None;
        o.set_local_matrix(&w);
    }
    remove(s, &[source.to_string()]);
}

fn strs(v: &[&str]) -> GenDesc {
    g::element(v.iter().map(|s| s.to_string()).collect::<Vec<_>>())
}

/// Blender's unique naming: base itself when free, else stem.001, stem.002, ...
fn unique(base: &str, taken: &dyn Fn(&str) -> bool) -> String {
    if !taken(base) {
        return base.to_string();
    }
    let stem = match base.rsplit_once('.') {
        Some((s, n)) if n.len() == 3 && n.chars().all(|c| c.is_ascii_digit()) => s,
        _ => base,
    };
    (1..)
        .map(|i| format!("{stem}.{i:03}"))
        .find(|n| !taken(n))
        .unwrap()
}

fn object_type(kind: &str) -> &'static str {
    match kind {
        "empty" => "EMPTY",
        "camera" => "CAMERA",
        "light" => "LIGHT",
        "curve" => "CURVE",
        "text" => "FONT",
        _ => "MESH",
    }
}

fn default_name(kind: &str) -> &'static str {
    match kind {
        "cube" => "Cube",
        "plane" => "Plane",
        "ico_sphere" => "Icosphere",
        "monkey" => "Monkey",
        "empty" => "Empty",
        "camera" => "Camera",
        "light" => "Light",
        "curve" => "Curve",
        _ => "Text",
    }
}

/// Counts of the primitives this test creates (ico_sphere with subdivisions=1 is the
/// icosahedron; monkey is Blender's Suzanne: 507 verts, 1005 edges, 500 faces of which 32 tris).
fn primitive(kind: &str) -> Option<MeshCounts> {
    Some(match kind {
        "cube" => MeshCounts {
            v: 8,
            e: 12,
            f: 6,
            l: 24,
        },
        "plane" => MeshCounts {
            v: 4,
            e: 4,
            f: 1,
            l: 4,
        },
        "ico_sphere" => MeshCounts {
            v: 12,
            e: 30,
            f: 20,
            l: 60,
        },
        "monkey" => MeshCounts {
            v: 507,
            e: 1005,
            f: 500,
            l: 1968,
        },
        _ => return None,
    })
}

fn supports_materials(kind: &str) -> bool {
    matches!(kind, "MESH" | "CURVE" | "FONT")
}

fn con_default(kind: &str) -> &'static str {
    match kind {
        "COPY_LOCATION" => "Copy Location",
        "LIMIT_LOCATION" => "Limit Location",
        "TRACK_TO" => "Track To",
        _ => "Copy Scale",
    }
}

fn con_has_target(kind: &str) -> bool {
    kind != "LIMIT_LOCATION"
}

fn mod_default(kind: &str) -> &'static str {
    match kind {
        "SUBSURF" => "Subsurf",
        "SMOOTH" => "Smooth",
        _ => "Displace",
    }
}

type Shape = (Vec<[f64; 3]>, Vec<Vec<u32>>, Vec<[u32; 2]>);

/// Explicit geometry for mesh.from_data: (vertices, faces, wire edges).
fn shape(i: i64) -> Shape {
    let quad = vec![
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    match i.rem_euclid(5) {
        0 => (quad, vec![vec![0, 1, 2, 3]], vec![]),
        1 => (quad[..3].to_vec(), vec![vec![0, 1, 2]], vec![]),
        2 => {
            let mut v = quad;
            v.push([0.0, 0.0, 1.5]);
            (
                v,
                vec![
                    vec![0, 1, 2, 3],
                    vec![0, 1, 4],
                    vec![1, 2, 4],
                    vec![2, 3, 4],
                    vec![3, 0, 4],
                ],
                vec![],
            )
        }
        3 => (quad, vec![vec![0, 1, 2]], vec![[2, 3]]),
        // Wire-only: edges and no faces.
        _ => (quad, vec![], vec![[0, 1], [1, 2], [2, 3]]),
    }
}

fn prop_json(p: &PropVal) -> Value {
    match p.kind.rem_euclid(5) {
        0 => json!(tenth(p.v)),
        1 => json!([tenth(p.v), tenth(p.v + 1), tenth(p.v + 2)]),
        2 => json!({"default": tenth(p.v), "min": -100.0, "max": 100.0}),
        _ => Value::Null,
    }
}

/// What a custom prop holds after the Prop action (None: deleted). Assigning null stores a None
/// property (an empty data-block pointer), as bpy does; pop removes.
fn prop_value(p: &PropVal) -> Option<Value> {
    match p.kind.rem_euclid(5) {
        2 => Some(json!(tenth(p.v))),
        3 => None,
        _ => Some(prop_json(p)),
    }
}

fn names_of(s: &Scene) -> Vec<String> {
    s.objects.keys().cloned().collect()
}

fn at(names: &[String], i: i64) -> String {
    names[i.rem_euclid(names.len().max(1) as i64) as usize].clone()
}

fn dedup(names: &[String], v: &[i64]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for i in v {
        let n = at(names, *i);
        if !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// Gives the object its own copy of a shared data-block.
fn unshare(s: &mut Scene, n: &str) {
    if s.sharers(n).is_empty() {
        return;
    }
    let d = s.objects[n].data.unwrap();
    let copy = s.datas[&d].clone();
    s.next_data += 1;
    let id = s.next_data;
    s.datas.insert(id, copy);
    s.objects.get_mut(n).unwrap().data = Some(id);
}

/// Copies `name`'s F-curves to every object sharing its action.
fn share_action(s: &mut Scene, name: &str) {
    let (act, fc) = (s.objects[name].action, s.objects[name].fcurves.clone());
    for o in s.objects.values_mut() {
        if act.is_some() && o.action == act {
            o.fcurves = fc.clone();
        }
    }
}

/// True when `name` or one of its ancestors has a constraint that changes its evaluated world
/// matrix (unmuted, influence > 0, and a target for the types that need one).
fn constrained(s: &Scene, name: &str) -> bool {
    let mut cur = Some(name.to_string());
    while let Some(c) = cur {
        let Some(o) = s.objects.get(&c) else {
            return false;
        };
        if o.constraints.iter().any(|k| {
            !k.mute && k.influence > 0.0 && (k.target.is_some() || !con_has_target(&k.kind))
        }) {
            return true;
        }
        cur = o.parent.clone();
    }
    false
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn axis(a: &str) -> (usize, f64) {
    let sign = if a.starts_with('-') { -1.0 } else { 1.0 };
    let i = match a.trim_start_matches('-') {
        "X" => 0,
        "Y" => 1,
        _ => 2,
    };
    (i, sign)
}

/// The local Euler rotation look_at gives `name` as documented: the local track axis points at
/// the world-space target and the up axis at world +Z projected off the aim direction (the camera
/// convention), relative to the parent's rotation. None when the case isn't modelled (target at
/// the origin or straight above/below it).
fn look_rotation(s: &Scene, name: &str, target: V3, track: &str, up: &str) -> Option<V3> {
    let w = s.world(name);
    let d = [
        target[0] - w[0][3],
        target[1] - w[1][3],
        target[2] - w[2][3],
    ];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len < 1e-3 {
        return None;
    }
    let dn = [d[0] / len, d[1] / len, d[2] / len];
    if dn[2].abs() > 0.999 {
        return None;
    }
    let up_raw = [-dn[2] * dn[0], -dn[2] * dn[1], 1.0 - dn[2] * dn[2]];
    let ul = (up_raw[0] * up_raw[0] + up_raw[1] * up_raw[1] + up_raw[2] * up_raw[2]).sqrt();
    let upv = [up_raw[0] / ul, up_raw[1] / ul, up_raw[2] / ul];
    let (t, ts) = axis(track);
    let (u, _) = axis(up);
    let mut cols = [[0.0; 3]; 3];
    cols[t] = [ts * dn[0], ts * dn[1], ts * dn[2]];
    cols[u] = upv;
    let k = 3 - t - u;
    cols[k] = cross(cols[(k + 1) % 3], cols[(k + 2) % 3]);
    let mut rw = [[0.0; 3]; 3];
    for (i, row) in rw.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = cols[j][i];
        }
    }
    let o = &s.objects[name];
    let rl = match o.parent.as_deref().filter(|p| s.objects.contains_key(*p)) {
        Some(p) => {
            let base = model::mul(&s.world(p), &o.parent_inverse);
            let (_, e, _) = model::decompose(&base);
            let b = model::euler_m3(e);
            let mut m = [[0.0; 3]; 3];
            for (i, row) in m.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = (0..3).map(|q| b[q][i] * rw[q][j]).sum();
                }
            }
            m
        }
        None => rw,
    };
    let mut m4 = model::ident();
    for i in 0..3 {
        m4[i][..3].copy_from_slice(&rl[i]);
    }
    Some(model::decompose(&m4).1)
}

/// The node-graph request for `nodes`/`links` and the graph it leaves, given the known graph
/// before (None: unknown). Links are requested only when both ends surely exist afterwards.
fn graph_request(
    before: Option<&Graph>,
    nodes: [bool; 3],
    links: bool,
    patch: bool,
) -> (Value, Value, Option<Graph>) {
    let picked: Vec<&str> = GNODES
        .iter()
        .zip(nodes)
        .filter(|(_, on)| *on)
        .map(|((n, _), _)| *n)
        .collect();
    let specs: Vec<Value> = GNODES
        .iter()
        .zip(nodes)
        .filter(|(_, on)| *on)
        .map(|((n, t), _)| json!({"name": n, "type": t}))
        .collect();
    let mut after = match (patch, before) {
        (false, _) => Some(Graph::default()),
        (true, Some(b)) => Some(b.clone()),
        (true, None) => None,
    };
    let exists = |n: &str, after: &Option<Graph>| {
        picked.contains(&n) || after.as_ref().is_some_and(|g| g.nodes.contains(n))
    };
    let mut req_links = Vec::new();
    if links {
        for (fnode, fs, tnode, ts) in GLINKS {
            if exists(fnode, &after) && exists(tnode, &after) {
                req_links.push((format!("{fnode}.{fs}"), format!("{tnode}.{ts}")));
            }
        }
    }
    if let Some(g) = after.as_mut() {
        g.nodes.extend(picked.iter().map(|n| n.to_string()));
        for (f, t) in &req_links {
            // An input socket takes one link: a new link replaces the old one.
            g.links.retain(|(_, to)| to != t);
            g.links.insert((f.clone(), t.clone()));
        }
    }
    let lj: Vec<Value> = req_links
        .iter()
        .map(|(f, t)| json!({"from": f, "to": t}))
        .collect();
    (json!(specs), json!(lj), after)
}

const GRAPH_PROBE: &str = r#"
const out = {};
for (const name of params.materials) {
  const m = D.materials.get(name);
  const t = m ? m.node_tree : null;
  if (!t) { out[name] = null; continue; }
  const nodes = [], links = [];
  for (const n of t.nodes) nodes.push(n.name);
  for (const l of t.links) {
    links.push(l.from_node.name + '.' + l.from_socket.identifier + '->' + l.to_node.name + '.' + l.to_socket.identifier);
  }
  out[name] = {nodes: nodes.sort(), links: links.sort()};
}
return out;
"#;

/// Compares the known node graphs with a bpy probe (M-AUTH-2; scene.inspect doesn't report node
/// trees).
fn verify_graphs(app: &mut App, s: &Scene, prop: Option<&str>) -> Result<(), Failure> {
    if s.graphs.is_empty() {
        return Ok(());
    }
    let names: Vec<&String> = s.graphs.keys().collect();
    let probe = app
        .c
        .call(
            "script.run",
            json!({"code": GRAPH_PROBE, "params": {"materials": names}, "timeout_ms": 120_000}),
        )?
        .expect_ok("probe")?;
    let probe = crate::harness::script_value(&probe)?;
    for (name, g) in &s.graphs {
        let exp = g.view();
        let pv = &probe[name];
        if *pv != exp {
            return Err(Failure::mismatch(
                format!("{}@graphs", prop.unwrap_or("M-AUTH-2")),
                json!({name: exp}),
                json!({name: pv}),
            ));
        }
    }
    Ok(())
}

/// Compares the model with both oracles; prop names the failure for each (M-AUTH-1 for inspect
/// and M-AUTH-2 for the probe, or M-AUTH-3 for both after an invalid op).
fn verify(app: &mut App, s: &Scene, prop: Option<&str>) -> Result<(), Failure> {
    let mut ins = app.c.ok("scene.inspect", json!({"detail": true}))?;
    // A whole-scene inspect lists materials as {name, slots}; the model's view holds names.
    if let Some(ms) = ins.get_mut("materials").and_then(Value::as_array_mut) {
        for m in ms.iter_mut() {
            if let Some(n) = m.get("name").cloned() {
                *m = n;
            }
        }
    }
    let mut details = BTreeMap::new();
    for row in ins["objects"].as_array().into_iter().flatten() {
        let n = row["name"].as_str().unwrap_or_default().to_string();
        let d = app.c.ok("scene.object_inspect", json!({ "name": n }))?;
        details.insert(n, d);
    }
    let probe = harness::probe::probe(&mut app.c)?;
    for (src, mut obs, p) in [
        (
            Source::Inspect,
            model::inspect_view(&ins, &details),
            prop.unwrap_or("M-AUTH-1"),
        ),
        (
            Source::Probe,
            model::probe_view(&probe),
            prop.unwrap_or("M-AUTH-2"),
        ),
    ] {
        let exp = s.view(src);
        model::align_rotations(&exp, &mut obs);
        if let Err(m) = model::compare(&exp, &obs) {
            return Err(Failure::assert(format!("{p}@{}", m.field), m.message()));
        }
    }
    verify_graphs(app, s, prop)
}

/// Runs a call the model expects to fail (code None: any structured error) and checks M-AUTH-3.
fn expect_failure(
    app: &mut App,
    s: &Scene,
    cmd: &str,
    params: &Value,
    code: Option<ErrorCode>,
    drop_hint: bool,
) -> Result<Value, Failure> {
    let r = app.c.call(cmd, params.clone())?;
    if drop_hint && let Some(mut e) = r.raw.get("error").cloned() {
        if let Some(o) = e.as_object_mut() {
            o.remove("fix_hint");
        }
        check_error(cmd, params, &e)?;
    }
    let got = r.code();
    match code {
        Some(code) => {
            r.expect_err("M-AUTH-3", code)?;
        }
        None if r.is_ok() => {
            return Err(Failure::assert(
                format!("M-AUTH-3@{cmd}"),
                format!("{cmd} {params} succeeded: {}", r.result),
            ));
        }
        None => {}
    }
    verify(app, s, Some("M-AUTH-3"))?;
    Ok(json!({"expected_error": cmd, "params": params, "code": got.map(|c| c.as_str())}))
}

pub struct AuthoringTest;

impl AuthoringTest {
    /// An op Blender refuses, after a valid edit in the same program: the run must fail and the
    /// scene roll back to before it (both oracles, M-AUTH-3).
    fn invalid(&self, app: &mut App, b: &Bad, ctx: &mut Ctx<Scene>) -> Result<Value, Failure> {
        let s = ctx.state.clone();
        let names = names_of(&s);
        let gone = format!("{}_gone", b.name);
        let filt = |f: &dyn Fn(&Obj) -> bool| -> Vec<String> {
            s.objects
                .iter()
                .filter(|(_, o)| f(o))
                .map(|(k, _)| k.clone())
                .collect()
        };
        let meshes = filt(&|o| o.kind == "MESH");
        // object.join's poll refuses these as the active object.
        let unjoinable = filt(&|o| !matches!(o.kind.as_str(), "MESH" | "CURVE"));
        let with_con = filt(&|o| !o.constraints.is_empty());
        let with_mod = filt(&|o| !o.modifiers.is_empty());
        let no_slots = filt(&|o| !supports_materials(&o.kind));
        let a = (!names.is_empty()).then(|| at(&names, b.a));
        let bb = (!names.is_empty()).then(|| at(&names, b.b));
        let missing_code = if ctx.bug(BUG_CODE) {
            ErrorCode::InvalidState
        } else {
            ErrorCode::ScriptError
        };
        let ob = |n: &str| format!("D.objects.get({})", q(n));
        // (the refused statements, expected code; None = some structured error)
        let (bad, expected): (String, Option<ErrorCode>) = match (b.kind.rem_euclid(18), &a, &bb) {
            (0, _, _) => (
                format!("{}.hide_render = true", ob(&gone)),
                Some(missing_code),
            ),
            (1, Some(a), _) => (
                format!(
                    "D.objects.remove({})\nD.objects.remove({})",
                    ob(a),
                    ob(&gone)
                ),
                Some(ErrorCode::ScriptError),
            ),
            (2, Some(a), _) => (
                format!(
                    "const o = D.objects.new({}, null)\nC.scene.collection.objects.link(o)\nC.scene.collection.objects.link(o)",
                    q(a)
                ),
                Some(ErrorCode::ScriptError),
            ),
            (3, Some(a), Some(b2)) if a != b2 => (
                format!("const o = {}\no.name = {}\no.type = 'EMPTY'", ob(a), q(b2)),
                Some(ErrorCode::ScriptError),
            ),
            (4, Some(a), _) => {
                let child = s.children(a).into_iter().next().unwrap_or(a.clone());
                (
                    format!(
                        "const o = {}\no.parent = {}\no.parent_type = 'NOT_A_TYPE'",
                        ob(a),
                        ob(&child)
                    ),
                    Some(ErrorCode::ScriptError),
                )
            }
            (5, _, _) if !unjoinable.is_empty() && !meshes.is_empty() => {
                let t = at(&unjoinable, b.a);
                (
                    format!(
                        "bpy.ops.object.join({{}}, {{active_object: {}, selected_objects: [{}, {}]}})",
                        ob(&t),
                        ob(&t),
                        ob(&at(&meshes, b.b))
                    ),
                    Some(ErrorCode::InvalidState),
                )
            }
            (6, _, _) if !meshes.is_empty() => {
                let t = ob(&at(&meshes, b.a));
                (
                    format!(
                        "bpy.ops.object.join({{}}, {{active_object: {t}, selected_objects: [{t}], mode: 'EDIT'}})"
                    ),
                    Some(ErrorCode::ValidationError),
                )
            }
            (7, _, _) if !with_con.is_empty() => {
                let o = at(&with_con, b.a);
                let c = &s.objects[&o].constraints[0].name;
                (
                    format!(
                        "const c = {}.constraints.new('COPY_LOCATION')\nc.name = {}\nc.owner_space = 'NOPE'",
                        ob(&o),
                        q(c)
                    ),
                    Some(ErrorCode::ScriptError),
                )
            }
            (8, Some(a), _) => (
                format!("{}.constraints.new('NOT_A_CONSTRAINT')", ob(a)),
                Some(ErrorCode::ScriptError),
            ),
            (9, Some(a), Some(b2)) => (
                format!(
                    "const c = {}.copy()\nC.scene.collection.objects.link(c)\nc.name = {}\nc.data = D.materials.new({})",
                    ob(a),
                    q(b2),
                    q(&gone)
                ),
                Some(ErrorCode::ScriptError),
            ),
            (13, _, _) => (
                format!("{}.location = 'x'", ob(a.as_deref().unwrap_or(&gone))),
                Some(ErrorCode::ScriptError),
            ),
            (14, Some(a), _) => (
                format!(
                    "const o = {}\no.modifiers.remove(o.modifiers.get({}))",
                    ob(a),
                    q(&gone)
                ),
                Some(ErrorCode::ScriptError),
            ),
            (15, _, _) if !no_slots.is_empty() && !s.materials.is_empty() => {
                let m = s.materials.iter().next().unwrap();
                (
                    format!(
                        "{}.data.materials.append(D.materials.get({}))",
                        ob(&at(&no_slots, b.a)),
                        q(m)
                    ),
                    Some(ErrorCode::ScriptError),
                )
            }
            (16, _, _) if !with_mod.is_empty() => {
                let o = at(&with_mod, b.a);
                let m = &s.objects[&o].modifiers[0].name;
                (
                    format!("{}.modifiers.new({}, 'NOT_A_MODIFIER')", ob(&o), q(m)),
                    Some(ErrorCode::ScriptError),
                )
            }
            (17, Some(a), _) => (
                format!(
                    "const o = {}\no.constraints.remove(o.constraints.get({}))",
                    ob(a),
                    q(&gone)
                ),
                Some(ErrorCode::ScriptError),
            ),
            _ => (
                format!(
                    "D.objects.new({{name: {}, object_data: null, bogus: 1}})",
                    q(&gone)
                ),
                Some(ErrorCode::ScriptError),
            ),
        };
        // The valid edit first: a new object, and a moved one when there is one.
        let mut code = format!(
            "C.scene.collection.objects.link(D.objects.new({}, null))\n",
            q(&format!("{gone}_tmp"))
        );
        if let Some(a) = &a {
            code.push_str(&format!("{}.location[0] += 1\n", ob(a)));
        }
        code.push_str(&bad);
        expect_failure(
            app,
            &s,
            "script.run",
            &json!({ "code": code }),
            expected,
            ctx.bug(BUG_HINT),
        )
    }
}

impl AppTest for AuthoringTest {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Scene;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "authoring".into(),
            description: Some("Scene authoring ops against the scene model, checked through scene.inspect and a bpy.data probe".into()),
            max_steps: Some(24),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Scene>) -> Result<App, Failure> {
        let d = Daemon::start(&ctx.host, DaemonOpts::direct("authoring"))?;
        let mut c = d.client()?;
        c.ok("session.reset", json!({}))?;
        let mut app = App {
            d,
            c,
            planted: None,
        };
        ctx.state = Scene::default();
        let s = ctx.state.clone();
        verify(&mut app, &s, None)?;
        Ok(app)
    }

    fn choices(&self, _app: &App, ctx: &Ctx<Scene>) -> Vec<Choice<Op>> {
        let n = ctx.state.objects.len();
        let mut c = vec![
            Choice::generated(
                "create",
                op(
                    "Create",
                    vec![
                        ("kind", strs(&KINDS)),
                        ("name", g::option(name_gen())),
                        ("loc", tup(-30, 30)),
                        ("parent", g::option(idx())),
                        ("collection", g::option(strs(&COLLECTIONS))),
                    ],
                ),
            )
            .weight(if n < MAX_OBJECTS { 6 } else { 1 }),
            Choice::generated(
                "from_data",
                op(
                    "FromData",
                    vec![
                        ("name", g::option(name_gen())),
                        ("shape", g::int(0, 4)),
                        ("replace", g::option(idx())),
                        ("loc", tup(-30, 30)),
                    ],
                ),
            ),
            Choice::generated(
                "mat_create",
                op("MatCreate", vec![("name", strs(&MATERIALS))]),
            ),
            Choice::exact(Op::Reset),
            Choice::exact(Op::SaveOpen),
            Choice::generated(
                "invalid",
                op(
                    "Invalid",
                    vec![
                        ("kind", g::int(0, 17)),
                        ("a", idx()),
                        ("b", idx()),
                        ("name", name_gen()),
                    ],
                ),
            )
            .weight(3),
            Choice::generated(
                "nodegraph",
                op(
                    "NodeGraph",
                    vec![
                        ("mat", strs(&MATERIALS)),
                        (
                            "nodes",
                            g::tuple([g::boolean(), g::boolean(), g::boolean()]),
                        ),
                        ("links", g::boolean()),
                        ("patch", g::boolean()),
                    ],
                ),
            )
            .weight(2),
        ];
        if n == 0 {
            return c;
        }
        c.extend([
            Choice::generated(
                "transform",
                op(
                    "Transform",
                    vec![
                        ("obj", idx()),
                        ("loc", tup(-30, 30)),
                        ("rot", g::option(tup(-31, 31))),
                        ("scale", g::option(g::int(5, 30))),
                        ("delta", g::boolean()),
                    ],
                ),
            )
            .weight(3),
            Choice::generated(
                "look_at",
                op(
                    "LookAt",
                    vec![
                        ("obj", idx()),
                        ("target", tup(-50, 50)),
                        ("axes", g::int(0, LOOK_AXES.len() as i64 - 1)),
                    ],
                ),
            ),
            Choice::generated("bake", op("Bake", vec![("obj", idx())])),
            Choice::generated(
                "rename",
                op("Rename", vec![("obj", idx()), ("new_name", name_gen())]),
            ),
            Choice::generated(
                "reparent",
                op(
                    "Reparent",
                    vec![
                        ("obj", idx()),
                        ("parent", g::option(idx())),
                        ("keep", g::boolean()),
                    ],
                ),
            )
            .weight(3),
            Choice::generated(
                "hide",
                op(
                    "Hide",
                    vec![
                        ("obj", idx()),
                        ("viewport", g::option(g::boolean())),
                        ("render", g::option(g::boolean())),
                    ],
                ),
            ),
            Choice::generated(
                "prop",
                op(
                    "Prop",
                    vec![
                        ("obj", idx()),
                        ("key", strs(&PROP_KEYS)),
                        (
                            "val",
                            g::object([("kind", g::int(0, 4)), ("v", g::int(-50, 50))]),
                        ),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "move_collection",
                op(
                    "MoveCollection",
                    vec![("obj", idx()), ("collection", strs(&COLLECTIONS))],
                ),
            ),
            Choice::generated(
                "delete",
                op(
                    "Delete",
                    vec![("objs", g::array(idx()).min_len(1).max_len(3))],
                ),
            )
            .weight(2),
            Choice::generated(
                "duplicate",
                op(
                    "Duplicate",
                    vec![
                        ("obj", idx()),
                        ("new_name", g::option(name_gen())),
                        ("linked", g::boolean()),
                        ("offset", tup(-20, 20)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "join",
                op(
                    "Join",
                    vec![
                        ("target", idx()),
                        ("sources", g::array(idx()).min_len(1).max_len(2)),
                        ("keep", g::boolean()),
                    ],
                ),
            ),
            Choice::generated(
                "mat_assign",
                op(
                    "MatAssign",
                    vec![
                        ("obj", idx()),
                        ("mat", g::int(0, 2)),
                        ("slot", g::int(0, 2)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "mod_add",
                op(
                    "ModAdd",
                    vec![
                        ("obj", idx()),
                        ("kind", strs(&MOD_KINDS)),
                        ("name", g::option(strs(&["A", "B"]))),
                        ("levels", g::int(0, 2)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "mod_set",
                op(
                    "ModSet",
                    vec![
                        ("obj", idx()),
                        ("m", g::int(0, 3)),
                        ("show", g::option(g::boolean())),
                        ("levels", g::option(g::int(0, 2))),
                        ("index", g::option(g::int(0, 3))),
                    ],
                ),
            ),
            Choice::generated(
                "mod_remove",
                op("ModRemove", vec![("obj", idx()), ("m", g::int(0, 3))]),
            ),
            Choice::generated(
                "mod_apply",
                op(
                    "ModApply",
                    vec![("obj", idx()), ("m", g::option(g::int(0, 3)))],
                ),
            ),
            Choice::generated(
                "con_add",
                op(
                    "ConAdd",
                    vec![
                        ("obj", idx()),
                        ("kind", strs(&CON_KINDS)),
                        ("name", g::option(strs(&["C1", "C2"]))),
                        ("target", g::option(idx())),
                        ("influence", g::int(0, 10)),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "con_set",
                op(
                    "ConSet",
                    vec![
                        ("obj", idx()),
                        ("c", g::int(0, 3)),
                        ("influence", g::option(g::int(0, 10))),
                        ("mute", g::option(g::boolean())),
                        ("target", g::option(g::int(-1, MAX_OBJECTS as i64 - 1))),
                    ],
                ),
            ),
            Choice::generated(
                "con_remove",
                op("ConRemove", vec![("obj", idx()), ("c", g::int(0, 3))]),
            ),
            Choice::generated(
                "controls",
                op(
                    "Controls",
                    vec![
                        ("obj", idx()),
                        ("name", strs(&["jaw", "brow"])),
                        ("default", g::int(-10, 10)),
                    ],
                ),
            ),
            Choice::generated(
                "drive",
                op(
                    "Drive",
                    vec![
                        ("obj", idx()),
                        ("index", g::int(0, 3)),
                        ("target", idx()),
                        ("k", g::int(1, 5)),
                    ],
                ),
            ),
            Choice::generated(
                "undrive",
                op(
                    "Undrive",
                    vec![("obj", idx()), ("index", g::option(g::int(0, 3)))],
                ),
            ),
            Choice::generated(
                "key",
                op(
                    "Key",
                    vec![
                        ("obj", idx()),
                        ("index", g::int(0, 3)),
                        ("frames", g::array(g::int(1, 30)).min_len(1).max_len(4)),
                        ("stepped", g::boolean()),
                    ],
                ),
            )
            .weight(2),
            Choice::generated(
                "fmod",
                op(
                    "FMod",
                    vec![("obj", idx()), ("kind", strs(&["NOISE", "CYCLES"]))],
                ),
            ),
        ]);
        c
    }

    fn act(&self, app: &mut App, action: Op, ctx: &mut Ctx<Scene>) -> Result<Value, Failure> {
        if let Op::Invalid(b) = &action {
            return self.invalid(app, b, ctx);
        }
        let bug_rename = ctx.bug(BUG);
        let bug_linked = ctx.bug(BUG_LINKED);
        let plant_keys = ctx.bug(BUG_KEYS);
        let plant_fmod = ctx.bug(BUG_FMOD);
        let before = ctx.state.clone();
        let s = &before;
        let names = names_of(s);
        let get = |i: i64| at(&names, i);
        // The model expects the request to fail (Some(code), None = any code), or skips it
        // (behaviour it doesn't model), or lets the program's return value decide whether a
        // modifier was added (`added`).
        let mut expect: Option<Option<ErrorCode>> = None;
        let mut skip: Option<&str> = None;
        let mut added: Option<Added> = None;
        const WORLD: &str =
            "the op reads an evaluated world matrix that an active constraint changes";
        let code: String = match &action {
            Op::Create {
                kind,
                name,
                loc,
                parent,
                collection,
            } => {
                let base = name.clone().unwrap_or_else(|| default_name(kind).into());
                let mut c = String::from(COLL_JS);
                c.push_str(&match primitive_op(kind) {
                    Some(add) => format!(
                        "bpy.ops.mesh.{add}\nconst ob = C.active_object\nob.name = {}\n",
                        q(&base)
                    ),
                    None => format!(
                        "const ob = D.objects.new({}, {})\n",
                        q(&base),
                        object_data_js(kind, &base)
                    ),
                });
                let to = match collection {
                    Some(cn) => format!("coll({})", q(cn)),
                    None => "C.scene.collection".into(),
                };
                c.push_str(&format!(
                    "relink(ob, {to})\nob.location = {}\n",
                    js_v3(v3(*loc))
                ));
                if let Some(i) = parent.filter(|_| !names.is_empty()) {
                    if constrained(s, &get(i)) {
                        skip = Some(WORLD);
                    }
                    c.push_str(&format!(
                        "const p = D.objects.get({})\nC.view_layer.update()\nob.parent = p\nob.matrix_parent_inverse = p.matrix_world.inverted()\n",
                        q(&get(i))
                    ));
                }
                c + "return ob.name"
            }
            Op::FromData {
                name,
                shape: sh,
                replace,
                loc,
            } => {
                let (v, f, e) = shape(*sh);
                let geo = format!(
                    "me.from_pydata({}, {}, {})\nme.update()\n",
                    json!(v),
                    json!(e),
                    json!(f)
                );
                let target = replace
                    .filter(|_| !names.is_empty())
                    .map(get)
                    .filter(|t| s.objects[t].kind == "MESH");
                match &target {
                    Some(t) => format!(
                        "const ob = D.objects.get({})\nconst me = ob.data\nme.clear_geometry()\n{geo}return ob.name",
                        q(t)
                    ),
                    None => {
                        let nm = q(name.as_deref().unwrap_or("Mesh"));
                        format!(
                            "const me = D.meshes.new({nm})\n{geo}const ob = D.objects.new({nm}, me)\nC.scene.collection.objects.link(ob)\nob.location = {}\nreturn ob.name",
                            js_v3(v3(*loc))
                        )
                    }
                }
            }
            Op::MatCreate { name } => format!("return D.materials.new({}).name", q(name)),
            Op::Reset | Op::SaveOpen => String::new(),
            Op::Invalid(_) => unreachable!(),
            Op::Transform {
                obj,
                loc,
                rot,
                scale,
                delta,
            } => {
                let n = get(*obj);
                let rot = rot.filter(|_| !(*delta && !s.objects[&n].rot_exact));
                let mut c = format!("const ob = D.objects.get({})\n", q(&n));
                if *delta {
                    c.push_str(&format!(
                        "const d = {}\nfor (let i = 0; i < 3; i++) ob.location[i] += d[i]\n",
                        js_v3(v3(*loc))
                    ));
                    if let Some(r) = rot {
                        c.push_str(&format!(
                            "const r = {}\nfor (let i = 0; i < 3; i++) ob.rotation_euler[i] += r[i]\n",
                            js_v3(v3(r))
                        ));
                    }
                    if let Some(k) = scale {
                        c.push_str(&format!(
                            "for (let i = 0; i < 3; i++) ob.scale[i] *= {}\n",
                            json!(tenth(*k))
                        ));
                    }
                } else {
                    c.push_str(&format!("ob.location = {}\n", js_v3(v3(*loc))));
                    if let Some(r) = rot {
                        c.push_str(&format!("ob.rotation_euler = {}\n", js_v3(v3(r))));
                    }
                    if let Some(k) = scale {
                        c.push_str(&format!("ob.scale = {}\n", js_v3([tenth(*k); 3])));
                    }
                }
                c
            }
            Op::LookAt { obj, target, axes } => {
                let n = get(*obj);
                let (t, u) = LOOK_AXES[axes.rem_euclid(LOOK_AXES.len() as i64) as usize];
                if constrained(s, &n) {
                    skip = Some(WORLD);
                } else if look_rotation(s, &n, v3(*target), t, u).is_none() {
                    skip = Some("look_at at the origin or straight up/down isn't modelled");
                }
                // The parent's rotation is taken out so the world rotation is the aim.
                format!(
                    "const ob = D.objects.get({})\n\
                     C.view_layer.update()\n\
                     const aim = Vector({}).sub(ob.matrix_world.translation).to_track_quat({}, {})\n\
                     const r = ob.parent ? ob.parent.matrix_world.matmul(ob.matrix_parent_inverse).to_quaternion().inverted().matmul(aim) : aim\n\
                     ob.rotation_euler = r.to_euler()",
                    q(&n),
                    js_v3(v3(*target)),
                    q(t),
                    q(u)
                )
            }
            Op::Bake { obj } => {
                let n = get(*obj);
                // Only geometry data has a transform to bake into: an empty has no data, a
                // camera or light data no transform().
                if !matches!(s.objects[&n].kind.as_str(), "MESH" | "CURVE" | "FONT") {
                    expect = Some(Some(ErrorCode::ScriptError));
                }
                format!(
                    "const ob = D.objects.get({})\n\
                     if (ob.data.users > 1) ob.data = ob.data.copy()\n\
                     ob.data.transform(ob.matrix_basis)\n\
                     ob.matrix_basis = Matrix.Identity(4)",
                    q(&n)
                )
            }
            Op::Rename { obj, new_name } => format!(
                "const ob = D.objects.get({})\nob.name = {}\nreturn ob.name",
                q(&get(*obj)),
                q(new_name)
            ),
            Op::Reparent { obj, parent, keep } => {
                let n = get(*obj);
                let p = parent.map(get);
                if *keep && (constrained(s, &n) || p.as_deref().is_some_and(|p| constrained(s, p)))
                {
                    skip = Some(WORLD);
                }
                let pj = match &p {
                    Some(p) => format!("D.objects.get({})", q(p)),
                    None => "null".into(),
                };
                if *keep {
                    format!(
                        "const ob = D.objects.get({})\n\
                         C.view_layer.update()\n\
                         const mw = Matrix(ob.matrix_world)\n\
                         const p = {pj}\n\
                         ob.parent = p\n\
                         ob.matrix_parent_inverse = p ? p.matrix_world.inverted() : Matrix.Identity(4)\n\
                         ob.matrix_world = mw",
                        q(&n)
                    )
                } else {
                    format!("D.objects.get({}).parent = {pj}", q(&n))
                }
            }
            Op::Hide {
                obj,
                viewport,
                render,
            } => {
                let mut c = format!("const ob = D.objects.get({})\n", q(&get(*obj)));
                if let Some(v) = viewport {
                    c.push_str(&format!("ob.hide_viewport = {v}\n"));
                }
                if let Some(r) = render {
                    c.push_str(&format!("ob.hide_render = {r}\n"));
                }
                c
            }
            Op::Prop { obj, key, val } => {
                let k = q(key);
                let set = match prop_value(val) {
                    Some(v) => format!("ob[{k}] = {v}"),
                    None => {
                        // pop of a missing key raises KeyError and changes nothing.
                        if !s.objects[&get(*obj)].custom_props.contains_key(key) {
                            expect = Some(Some(ErrorCode::ScriptError));
                        }
                        format!("ob.pop({k})")
                    }
                };
                let ui = if val.kind.rem_euclid(5) == 2 {
                    format!(
                        "\nob.id_properties_ui({k}).update({{default: {}, min: -100, max: 100}})",
                        json!(tenth(val.v))
                    )
                } else {
                    String::new()
                };
                format!("const ob = D.objects.get({})\n{set}{ui}", q(&get(*obj)))
            }
            Op::MoveCollection { obj, collection } => format!(
                "{COLL_JS}relink(D.objects.get({}), coll({}))",
                q(&get(*obj)),
                q(collection)
            ),
            Op::Delete { objs } => format!(
                "for (const n of {}) D.objects.remove(D.objects.get(n))",
                json!(dedup(&names, objs))
            ),
            Op::Duplicate {
                obj,
                new_name,
                linked,
                offset,
            } => {
                let n = get(*obj);
                // ob.copy() shares the data and the action (Alt+D); a full copy copies both.
                let mut c = format!(
                    "{COLL_JS}const ob = D.objects.get({})\n\
                     const c = ob.copy()\n\
                     if (!{linked}) {{\n\
                     if (c.data) c.data = c.data.copy()\n\
                     if (c.animation_data && c.animation_data.action) c.animation_data.action = c.animation_data.action.copy()\n\
                     }}\n\
                     for (const col of collections()) if (col.objects.get(ob.name)) col.objects.link(c)\n\
                     const d = {}\n\
                     for (let i = 0; i < 3; i++) c.location[i] += d[i]\n",
                    q(&n),
                    js_v3(v3(*offset))
                );
                if let Some(nn) = new_name {
                    c.push_str(&format!("c.name = {}\n", q(nn)));
                }
                c + "return c.name"
            }
            Op::Join {
                target,
                sources,
                keep,
            } => {
                let t = get(*target);
                let src: Vec<String> = dedup(&names, sources)
                    .into_iter()
                    .filter(|x| *x != t)
                    .collect();
                match s.objects[&t].kind.as_str() {
                    "MESH" => {
                        let joined: Vec<&String> = src
                            .iter()
                            .filter(|x| s.objects[*x].kind == "MESH")
                            .collect();
                        // Joining a parent into its child applies the evaluated world matrix.
                        if !keep
                            && s.objects[&t]
                                .parent
                                .as_ref()
                                .is_some_and(|p| joined.contains(&p))
                            && constrained(s, &t)
                        {
                            skip = Some(WORLD);
                        }
                    }
                    // No other object: the program makes no join call.
                    _ if src.is_empty() => {}
                    _ if *keep && s.objects[&t].hide_viewport => {
                        skip = Some(
                            "keeping sources while joining into a hidden object (the copies stay) isn't modelled",
                        );
                    }
                    "CURVE" if src.iter().any(|x| s.objects[x].kind == "CURVE") => {
                        skip = Some("joining curves isn't modelled");
                    }
                    // A curve joins only curves: with none selected nothing happens.
                    "CURVE" => {}
                    // object.join's poll refuses any other active type.
                    _ => expect = Some(Some(ErrorCode::InvalidState)),
                }
                // One source at a time, so the slot order follows the given order (one join
                // walks the view layer's order). Keeping the sources joins visible full copies.
                format!(
                    "const t = D.objects.get({})\n\
                     const out = []\n\
                     for (const n of {}) {{\n\
                     let o = D.objects.get(n)\n\
                     if ({keep} && t.type === 'MESH' && o.type === 'MESH') {{ const c = o.copy(); c.data = o.data.copy(); c.hide_viewport = false; C.scene.collection.objects.link(c); o = c }}\n\
                     out.push(bpy.ops.object.join({{}}, {{active_object: t, selected_objects: [t, o]}}))\n\
                     }}\n\
                     return out",
                    q(&t),
                    json!(src)
                )
            }
            Op::MatAssign { obj, mat, slot } => {
                let n = get(*obj);
                let mats: Vec<&String> = s.materials.iter().collect();
                if mats.is_empty() {
                    skip = Some("no material yet");
                    String::new()
                } else {
                    // An empty has no data; camera and light data have no materials.
                    if !supports_materials(&s.objects[&n].kind) {
                        expect = Some(Some(ErrorCode::ScriptError));
                    }
                    format!(
                        "const me = D.objects.get({}).data\n\
                         while (me.materials.length <= {slot}) me.materials.append(null)\n\
                         me.materials[{slot}] = D.materials.get({})",
                        q(&n),
                        q(mats[mat.rem_euclid(mats.len() as i64) as usize])
                    )
                }
            }
            Op::NodeGraph {
                mat,
                nodes,
                links,
                patch,
            } => {
                let (specs, lj, _) = graph_request(s.graphs.get(mat), *nodes, *links, *patch);
                format!(
                    "let m = D.materials.get({0})\n\
                     if (!m) m = D.materials.new({0})\n\
                     const t = m.node_tree\n\
                     if (!{patch}) t.nodes.clear()\n\
                     for (const s of {specs}) if (!t.nodes.get(s.name)) t.nodes.new(s.type).name = s.name\n\
                     for (const l of {lj}) {{\n\
                     const [fn, fs] = l.from.split('.'), [tn, ts] = l.to.split('.')\n\
                     t.links.new(t.nodes.get(fn).outputs[fs], t.nodes.get(tn).inputs[ts])\n\
                     }}",
                    q(mat)
                )
            }
            Op::ModAdd {
                obj,
                kind,
                name,
                levels,
            } => {
                let n = get(*obj);
                added = Some(match s.objects[&n].kind.as_str() {
                    "MESH" => Added::Always,
                    // Which modifier types a curve or text object takes is Blender's call.
                    "CURVE" | "FONT" => Added::Either,
                    _ => Added::Never,
                });
                let nm = name.clone().unwrap_or_else(|| mod_default(kind).into());
                let mut c = format!(
                    "const m = D.objects.get({}).modifiers.new({}, {})\n",
                    q(&n),
                    q(&nm),
                    q(kind)
                );
                if kind == "SUBSURF" {
                    c.push_str(&format!(
                        "if (m) {{ m.levels = {levels}; m.render_levels = {levels} }}\n"
                    ));
                }
                c + "return m ? m.name : null"
            }
            Op::ModSet { obj, .. }
            | Op::ModRemove { obj, .. }
            | Op::ModApply { obj, m: Some(_) }
                if s.objects[&get(*obj)].modifiers.is_empty() =>
            {
                skip = Some("no modifier");
                String::new()
            }
            Op::ModSet {
                obj,
                m,
                show,
                levels,
                index,
            } => {
                let n = get(*obj);
                let mods = &s.objects[&n].modifiers;
                let i = m.rem_euclid(mods.len() as i64);
                let md = &mods[i as usize];
                let mut c = format!(
                    "const ob = D.objects.get({})\nconst m = ob.modifiers.get({})\n",
                    q(&n),
                    q(&md.name)
                );
                if let Some(v) = show {
                    c.push_str(&format!("m.show_viewport = {v}\n"));
                }
                if let Some(l) = levels.filter(|_| md.kind == "SUBSURF") {
                    c.push_str(&format!("m.levels = {l}\nm.render_levels = {l}\n"));
                }
                if let Some(to) = index {
                    c.push_str(&format!(
                        "ob.modifiers.move({i}, {})\n",
                        to.rem_euclid(mods.len() as i64)
                    ));
                }
                c
            }
            Op::ModRemove { obj, m } => {
                let n = get(*obj);
                let mods = &s.objects[&n].modifiers;
                format!(
                    "const ob = D.objects.get({})\nob.modifiers.remove(ob.modifiers.get({}))",
                    q(&n),
                    q(&mods[m.rem_euclid(mods.len() as i64) as usize].name)
                )
            }
            Op::ModApply { obj, m } => {
                let n = get(*obj);
                let o = &s.objects[&n];
                // A subdivision with no levels is disabled: its apply reports an error ("Modifier
                // is disabled, skipping apply"), whatever show_viewport says, so the call fails.
                let dead = |md: &Modifier| md.kind == "SUBSURF" && md.levels == 0;
                if o.kind != "MESH" {
                    skip = Some("applying a curve or text object's modifiers isn't modelled");
                }
                let apply = "bpy.ops.object.modifier_apply({modifier: n, single_user: true}, {object: ob, active_object: ob})";
                match m {
                    Some(i) => {
                        let md = &o.modifiers[i.rem_euclid(o.modifiers.len() as i64) as usize];
                        if dead(md) {
                            expect = Some(Some(ErrorCode::BlenderError));
                        }
                        format!(
                            "const ob = D.objects.get({})\nconst n = {}\n{apply}",
                            q(&n),
                            q(&md.name)
                        )
                    }
                    None => {
                        if o.modifiers.iter().any(|md| md.show_viewport && dead(md)) {
                            expect = Some(Some(ErrorCode::BlenderError));
                        }
                        format!(
                            "const ob = D.objects.get({})\n\
                             const names = []\n\
                             for (const m of ob.modifiers) if (m.show_viewport) names.push(m.name)\n\
                             for (const n of names) {apply}",
                            q(&n)
                        )
                    }
                }
            }
            Op::ConAdd {
                obj,
                kind,
                name,
                target,
                influence,
            } => {
                let n = get(*obj);
                let mut c = format!(
                    "const c = D.objects.get({}).constraints.new({})\nc.influence = {}\n",
                    q(&n),
                    q(kind),
                    json!(tenth(*influence))
                );
                if let Some(nm) = name {
                    c.push_str(&format!("c.name = {}\n", q(nm)));
                }
                if con_has_target(kind)
                    && let Some(t) = target.map(get).filter(|t| *t != n)
                {
                    c.push_str(&format!("c.target = D.objects.get({})\n", q(&t)));
                }
                c + "return c.name"
            }
            Op::ConSet { obj, .. } | Op::ConRemove { obj, .. }
                if s.objects[&get(*obj)].constraints.is_empty() =>
            {
                skip = Some("no constraint");
                String::new()
            }
            Op::ConSet {
                obj,
                c,
                influence,
                mute,
                target,
            } => {
                let n = get(*obj);
                let cs = &s.objects[&n].constraints;
                let con = &cs[c.rem_euclid(cs.len() as i64) as usize];
                let mut code = format!(
                    "const c = D.objects.get({}).constraints.get({})\n",
                    q(&n),
                    q(&con.name)
                );
                if let Some(i) = influence {
                    code.push_str(&format!("c.influence = {}\n", json!(tenth(*i))));
                }
                if let Some(m) = mute {
                    code.push_str(&format!("c.mute = {m}\n"));
                }
                if con_has_target(&con.kind)
                    && let Some(t) = target
                {
                    let tn = if *t < 0 {
                        None
                    } else {
                        Some(get(*t)).filter(|t| *t != n)
                    };
                    code.push_str(&match tn {
                        Some(t) => format!("c.target = D.objects.get({})\n", q(&t)),
                        None => "c.target = null\n".into(),
                    });
                }
                code
            }
            Op::ConRemove { obj, c } => {
                let n = get(*obj);
                let cs = &s.objects[&n].constraints;
                format!(
                    "const ob = D.objects.get({})\nob.constraints.remove(ob.constraints.get({}))",
                    q(&n),
                    q(&cs[c.rem_euclid(cs.len() as i64) as usize].name)
                )
            }
            Op::Controls { obj, name, default } => {
                let (k, v) = (q(name), json!(tenth(*default)));
                format!(
                    "const ob = D.objects.get({})\nob[{k}] = {v}\nob.id_properties_ui({k}).update({{default: {v}, min: -10, max: 10}})",
                    q(&get(*obj))
                )
            }
            Op::Drive {
                obj,
                index,
                target,
                k,
            } => format!(
                "const d = D.objects.get({}).driver_add('color', {index}).driver\n\
                 d.type = 'SCRIPTED'\n\
                 while (d.variables.length) d.variables.remove(d.variables[0])\n\
                 const v = d.variables.new()\n\
                 v.name = 'var'\n\
                 v.type = 'TRANSFORMS'\n\
                 v.targets[0].id = D.objects.get({})\n\
                 v.targets[0].transform_type = 'LOC_X'\n\
                 d.expression = 'var * {k}'",
                q(&get(*obj)),
                q(&get(*target))
            ),
            Op::Undrive { obj, index } => match index {
                Some(i) => format!(
                    "D.objects.get({}).driver_remove('color', {i})",
                    q(&get(*obj))
                ),
                None => format!("D.objects.get({}).driver_remove('color')", q(&get(*obj))),
            },
            Op::Key {
                obj,
                index,
                frames,
                stepped,
            } => {
                let n = get(*obj);
                let channel = s.objects.get(&n).and_then(|o| {
                    o.fcurves
                        .iter()
                        .find(|f| f.data_path == "color" && f.index == *index)
                });
                let have = channel.map(|f| &f.frames);
                let mut add: Vec<i64> = frames
                    .iter()
                    .copied()
                    .filter(|f| !have.is_some_and(|h| h.contains(f)))
                    .collect();
                add.sort_unstable();
                add.dedup();
                if plant_keys {
                    add.pop();
                }
                let want_stepped = *stepped
                    && !channel.is_some_and(|f| f.modifiers.iter().any(|m| m == "STEPPED"));
                key_color(&n, *index, &add, want_stepped)
            }
            // Planted: the same modifier is added twice, which Blender allows and the model
            // does not expect.
            Op::FMod { obj, kind } => fmod_all(&get(*obj), kind, if plant_fmod { 2 } else { 1 }),
        };
        if let Some(why) = skip
            && expect.is_none()
        {
            return Ok(json!({"skipped": why}));
        }
        let (cmd, params): (&str, Value) = match &action {
            Op::Reset => ("session.reset", json!({})),
            Op::SaveOpen => {
                let path = app.d.dir().join("scene.blend");
                app.c.ok("session.save", json!({"path": path}))?;
                ("session.open", json!({"path": path}))
            }
            _ => ("script.run", json!({ "code": code })),
        };
        if let Some(code) = expect {
            return expect_failure(app, &before, cmd, &params, code, false);
        }
        let res = app.c.call(cmd, params.clone())?.expect_ok("M-AUTH-1")?;
        if let (Some(rule), Op::ModAdd { obj, .. }) = (added, &action) {
            let got = &res["result"];
            match (rule, got.is_null()) {
                (Added::Always, true) | (Added::Never, false) => {
                    return Err(Failure::assert(
                        "M-AUTH-1@modifiers.new",
                        format!(
                            "modifiers.new on a {} object returned {got}",
                            s.objects[&get(*obj)].kind
                        ),
                    ));
                }
                // Refused (null): nothing may have changed.
                (_, true) => {
                    verify(app, &before, None)?;
                    return Ok(json!({"refused": params, "result": res}));
                }
                _ => {}
            }
        }
        let s = &mut ctx.state;
        match action {
            Op::Create {
                kind,
                name,
                loc,
                parent,
                collection,
            } => {
                let base = name.unwrap_or_else(|| default_name(&kind).into());
                let nm = unique(&base, &|x| s.objects.contains_key(x));
                let ty = object_type(&kind);
                let data = if ty == "EMPTY" {
                    None
                } else {
                    Some(s.new_data(primitive(&kind)))
                };
                let mut o = Obj::new(ty, data);
                o.location = v3(loc);
                if let Some(i) = parent.filter(|_| !names.is_empty()) {
                    let p = get(i);
                    o.parent_inverse = model::inv(&s.world(&p)).unwrap_or_else(model::ident);
                    o.parent = Some(p);
                }
                if let Some(cn) = collection {
                    o.collections = [cn].into();
                }
                s.objects.insert(nm, o);
            }
            Op::FromData {
                name,
                shape: sh,
                replace,
                loc,
            } => {
                let (v, f, e) = shape(sh);
                let counts = MeshCounts::of(v.len(), &f, &e);
                let target = replace
                    .filter(|_| !names.is_empty())
                    .map(get)
                    .filter(|t| s.objects[t].kind == "MESH");
                match target {
                    // Replacing keeps the object's transform and material slots (and every
                    // object sharing the mesh sees the new geometry).
                    Some(t) => {
                        let d = s.objects[&t].data.unwrap();
                        s.datas.get_mut(&d).unwrap().mesh = Some(counts);
                    }
                    None => {
                        let nm = unique(name.as_deref().unwrap_or("Mesh"), &|x| {
                            s.objects.contains_key(x)
                        });
                        let d = s.new_data(Some(counts));
                        let mut o = Obj::new("MESH", Some(d));
                        o.location = v3(loc);
                        s.objects.insert(nm, o);
                    }
                }
            }
            Op::MatCreate { name } => {
                // A new material's default node tree isn't modelled.
                let nm = unique(&name, &|x| s.materials.contains(x));
                s.materials.insert(nm);
            }
            Op::Reset => *s = Scene::default(),
            Op::SaveOpen => *s = s.saved(),
            Op::Invalid(_) => {}
            Op::Transform {
                obj,
                loc,
                rot,
                scale,
                delta,
            } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                let rot = rot.filter(|_| !(delta && !o.rot_exact));
                if delta {
                    for (x, d) in o.location.iter_mut().zip(v3(loc)) {
                        *x += d;
                    }
                    if let Some(r) = rot {
                        for (x, d) in o.rotation.iter_mut().zip(v3(r)) {
                            *x += d;
                        }
                    }
                    if let Some(k) = scale {
                        for x in o.scale.iter_mut() {
                            *x *= tenth(k);
                        }
                    }
                } else {
                    o.location = v3(loc);
                    if let Some(r) = rot {
                        o.rotation = v3(r);
                        o.rot_exact = true;
                    }
                    if let Some(k) = scale {
                        o.scale = [tenth(k); 3];
                    }
                }
            }
            Op::LookAt { obj, target, axes } => {
                let n = get(obj);
                let (t, u) = LOOK_AXES[axes.rem_euclid(LOOK_AXES.len() as i64) as usize];
                let r = look_rotation(s, &n, v3(target), t, u).unwrap();
                let o = s.objects.get_mut(&n).unwrap();
                o.rotation = r;
                o.rot_exact = false;
            }
            Op::Bake { obj } => {
                // Children keep their local transform and parent inverse, so they move with
                // the parent's matrix becoming the identity.
                let n = get(obj);
                unshare(s, &n);
                let o = s.objects.get_mut(&n).unwrap();
                o.location = [0.0; 3];
                o.rotation = [0.0; 3];
                o.rot_exact = true;
                o.scale = [1.0; 3];
            }
            Op::Rename { obj, new_name } => {
                let n = get(obj);
                // A taken name gets Blender's numbered variant (the object's own name is free).
                let nm = unique(&new_name, &|x| x != n && s.objects.contains_key(x));
                if !bug_rename && nm != n {
                    let o = s.objects.remove(&n).unwrap();
                    s.objects.insert(nm.clone(), o);
                    for o in s.objects.values_mut() {
                        if o.parent.as_deref() == Some(n.as_str()) {
                            o.parent = Some(nm.clone());
                        }
                        for c in &mut o.constraints {
                            if c.target.as_deref() == Some(n.as_str()) {
                                c.target = Some(nm.clone());
                            }
                        }
                    }
                }
            }
            Op::Reparent { obj, parent, keep } => {
                let n = get(obj);
                reparent(s, &n, parent.map(get).as_deref(), keep);
            }
            Op::Hide {
                obj,
                viewport,
                render,
            } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                if let Some(v) = viewport {
                    o.hide_viewport = v;
                }
                if let Some(r) = render {
                    o.hide_render = r;
                }
            }
            Op::Prop { obj, key, val } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                match prop_value(&val) {
                    Some(v) => o.custom_props.insert(key, v),
                    None => o.custom_props.remove(&key),
                };
            }
            Op::MoveCollection { obj, collection } => {
                s.objects.get_mut(&get(obj)).unwrap().collections = [collection].into();
            }
            Op::Delete { objs } => remove(s, &dedup(&names, &objs)),
            Op::Duplicate {
                obj,
                new_name,
                linked,
                offset,
            } => {
                let n = get(obj);
                let nm = unique(new_name.as_deref().unwrap_or(&n), &|x| {
                    s.objects.contains_key(x)
                });
                // A linked copy shares the data-block and, like Blender's Alt+D, the action; a
                // full copy copies both.
                let mut o = s.objects[&n].clone();
                if !linked || bug_linked {
                    if let Some(d) = o.data {
                        let copy = s.datas[&d].clone();
                        s.next_data += 1;
                        s.datas.insert(s.next_data, copy);
                        o.data = Some(s.next_data);
                    }
                    if o.action.is_some() {
                        s.next_data += 1;
                        o.action = Some(s.next_data);
                    }
                }
                for (x, d) in o.location.iter_mut().zip(v3(offset)) {
                    *x += d;
                }
                s.objects.insert(nm, o);
            }
            Op::Join {
                target,
                sources,
                keep,
            } => {
                let t = get(target);
                // object.join takes the selected *editable* objects: a hidden one is left out
                // (a kept source's copy is visible), and so is a hidden target.
                let src: Vec<String> = dedup(&names, &sources)
                    .into_iter()
                    .filter(|x| {
                        *x != t
                            && s.objects[x].kind == "MESH"
                            && (keep || !s.objects[x].hide_viewport)
                    })
                    .collect();
                if s.objects[&t].kind == "MESH" && !s.objects[&t].hide_viewport {
                    for x in &src {
                        join(s, &t, x, keep);
                    }
                }
            }
            Op::MatAssign { obj, mat, slot } => {
                let n = get(obj);
                let mats: Vec<String> = s.materials.iter().cloned().collect();
                let m = mats[mat.rem_euclid(mats.len() as i64) as usize].clone();
                let d = s.objects[&n].data.unwrap();
                let slots = &mut s.datas.get_mut(&d).unwrap().materials;
                let slot = slot as usize;
                while slots.len() <= slot {
                    slots.push(None);
                }
                slots[slot] = Some(m);
            }
            Op::NodeGraph {
                mat,
                nodes,
                links,
                patch,
            } => {
                let (_, _, after) = graph_request(s.graphs.get(&mat), nodes, links, patch);
                match after {
                    Some(g) => s.graphs.insert(mat.clone(), g),
                    None => s.graphs.remove(&mat),
                };
                s.materials.insert(mat);
            }
            Op::ModAdd {
                obj,
                kind,
                name,
                levels,
            } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                let base = name.unwrap_or_else(|| mod_default(&kind).into());
                let nm = unique(&base, &|x| o.modifiers.iter().any(|m| m.name == x));
                let levels = if kind == "SUBSURF" { levels as u32 } else { 0 };
                o.modifiers.push(Modifier {
                    name: nm,
                    kind,
                    show_viewport: true,
                    show_render: true,
                    levels,
                });
            }
            Op::ModSet {
                obj,
                m,
                show,
                levels,
                index,
            } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                let i = m.rem_euclid(o.modifiers.len() as i64) as usize;
                if let Some(v) = show {
                    o.modifiers[i].show_viewport = v;
                }
                if let Some(l) = levels.filter(|_| o.modifiers[i].kind == "SUBSURF") {
                    o.modifiers[i].levels = l as u32;
                }
                if let Some(to) = index {
                    let to = to.rem_euclid(o.modifiers.len() as i64) as usize;
                    let md = o.modifiers.remove(i);
                    o.modifiers.insert(to, md);
                }
            }
            Op::ModRemove { obj, m } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                let i = m.rem_euclid(o.modifiers.len() as i64) as usize;
                o.modifiers.remove(i);
            }
            Op::ModApply { obj, m } => {
                // Applying one modifier evaluates it alone on the base mesh (shown or not) and
                // removes it; applying all applies the shown ones in stack order. Shared data
                // gets its own copy first (single_user).
                let n = get(obj);
                let mods = s.objects[&n].modifiers.clone();
                let applied: Vec<usize> = match m {
                    Some(i) => vec![i.rem_euclid(mods.len() as i64) as usize],
                    None => (0..mods.len()).filter(|&i| mods[i].show_viewport).collect(),
                };
                if !applied.is_empty() {
                    let mut counts = s.mesh(&n).unwrap();
                    for &i in &applied {
                        for _ in 0..mods[i].levels {
                            counts = counts.subdivided();
                        }
                    }
                    unshare(s, &n);
                    let d = s.objects[&n].data.unwrap();
                    s.datas.get_mut(&d).unwrap().mesh = Some(counts);
                    s.objects.get_mut(&n).unwrap().modifiers = mods
                        .into_iter()
                        .enumerate()
                        .filter(|(i, _)| !applied.contains(i))
                        .map(|(_, md)| md)
                        .collect();
                }
            }
            Op::ConAdd {
                obj,
                kind,
                name,
                target,
                influence,
            } => {
                let n = get(obj);
                let tgt = if con_has_target(&kind) {
                    target.map(get).filter(|t| *t != n)
                } else {
                    None
                };
                let o = s.objects.get_mut(&n).unwrap();
                let base = name.unwrap_or_else(|| con_default(&kind).into());
                let nm = unique(&base, &|x| o.constraints.iter().any(|c| c.name == x));
                o.constraints.push(Constraint {
                    name: nm,
                    kind,
                    target: tgt,
                    influence: tenth(influence),
                    mute: false,
                });
            }
            Op::ConSet {
                obj,
                c,
                influence,
                mute,
                target,
            } => {
                let n = get(obj);
                let tn = target.map(|t| {
                    if t < 0 {
                        None
                    } else {
                        Some(get(t)).filter(|t| *t != n)
                    }
                });
                let o = s.objects.get_mut(&n).unwrap();
                let i = c.rem_euclid(o.constraints.len() as i64) as usize;
                let con = &mut o.constraints[i];
                if let Some(v) = influence {
                    con.influence = tenth(v);
                }
                if let Some(m) = mute {
                    con.mute = m;
                }
                if con_has_target(&con.kind)
                    && let Some(t) = tn
                {
                    con.target = t;
                }
            }
            Op::ConRemove { obj, c } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                let i = c.rem_euclid(o.constraints.len() as i64) as usize;
                o.constraints.remove(i);
            }
            Op::Controls { obj, name, default } => {
                s.objects
                    .get_mut(&get(obj))
                    .unwrap()
                    .custom_props
                    .insert(name, json!(tenth(default)));
            }
            Op::Drive { obj, index, k, .. } => {
                s.objects.get_mut(&get(obj)).unwrap().set_driver(
                    "color",
                    index,
                    &format!("var * {k}"),
                );
            }
            Op::Undrive { obj, index } => {
                let o = s.objects.get_mut(&get(obj)).unwrap();
                o.drivers
                    .retain(|d| !(d.data_path == "color" && index.is_none_or(|x| x == d.index)));
            }
            Op::Key {
                obj,
                index,
                frames,
                stepped,
            } => {
                let n = get(obj);
                if s.objects[&n].action.is_none() {
                    s.next_data += 1;
                    let id = s.next_data;
                    s.objects.get_mut(&n).unwrap().action = Some(id);
                }
                let o = s.objects.get_mut(&n).unwrap();
                let i = match o
                    .fcurves
                    .iter()
                    .position(|f| f.data_path == "color" && f.index == index)
                {
                    Some(i) => i,
                    None => {
                        o.fcurves.push(FCurve {
                            data_path: "color".into(),
                            index,
                            frames: Default::default(),
                            modifiers: Vec::new(),
                        });
                        o.fcurves.len() - 1
                    }
                };
                o.fcurves[i].frames.extend(frames);
                // stepped configures the channel's STEPPED modifier, adding one only when the
                // channel has none.
                if stepped && !o.fcurves[i].modifiers.iter().any(|m| m == "STEPPED") {
                    o.fcurves[i].modifiers.push("STEPPED".into());
                }
                share_action(s, &n);
            }
            Op::FMod { obj, kind } => {
                let n = get(obj);
                for f in &mut s.objects.get_mut(&n).unwrap().fcurves {
                    f.modifiers.push(kind.clone());
                }
                share_action(s, &n);
            }
        }
        s.gc_datas();
        let snap = ctx.state.clone();
        verify(app, &snap, None)?;
        Ok(json!({"cmd": cmd, "params": params, "result": res}))
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.d]
    }

    fn finish(&self, app: &mut App, ctx: &mut Ctx<Scene>) -> Result<(), Failure> {
        if ctx.bug(BUG_LEAK) {
            let p = app
                .d
                .scratch()
                .join(format!("mesh-teartest-{}.bin", app.d.pid()));
            std::fs::write(&p, b"planted").map_err(|e| Failure::assert("plant", e.to_string()))?;
            app.planted = Some(p);
        }
        Ok(())
    }

    fn close(&self, app: App) {
        if let Some(p) = &app.planted {
            let _ = std::fs::remove_file(p);
        }
        drop(app);
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    vec![harness::test(AuthoringTest)]
}
