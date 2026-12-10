//! The scene reference model: what a sequence of documented authoring operations must leave in
//! the scene, independent of blender-agent's code. Shared by every test that keeps a scene
//! (authoring, snapshots, frontdoors, render).
//!
//! [`Scene`] holds objects by name (type, parent, local transform and parent-inverse, visibility,
//! collections, modifiers, constraints, custom props, drivers, F-curves) and data-blocks by
//! internal id (mesh counts, material slots), so linked duplicates share both. World matrices are
//! computed the way Blender does (`world = parent_world · parent_inverse · T·R·S`, Euler XYZ =
//! Rz·Ry·Rx) for parenting with `keep_transform`.
//!
//! [`Scene::view`] renders the model in the shape one oracle reports ([`Source`]):
//! `scene.inspect` + `scene.object_inspect` ([`inspect_view`]) or the bpy probe
//! ([`probe_view`]). [`compare`] walks the two views: discrete fields exactly, floats within
//! [`ABS_EPS`] + [`REL_EPS`]·|x|. Why that epsilon: Blender stores transforms as f32 (relative
//! error ~6e-8 per value, a few ulps more after a matrix decomposition), and scene.inspect rounds
//! transforms and custom props to 5 decimals (±5e-6); 1e-5 absolute plus 1e-5 relative covers
//! both while any real modelling difference (a wrong axis, a lost offset, generated values are
//! multiples of 0.1) is ≥ 1e-2. Rotations the model only knows as a matrix (after a decomposition,
//! where several Euler triples are equal) are compared as rotation matrices.

use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const ABS_EPS: f64 = 1e-5;
pub const REL_EPS: f64 = 1e-5;
pub const SCENE_COLLECTION: &str = "Scene Collection";

pub type M4 = [[f64; 4]; 4];
pub type V3 = [f64; 3];

pub fn ident() -> M4 {
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

pub fn mul(a: &M4, b: &M4) -> M4 {
    let mut m = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

/// Gauss-Jordan inverse; None when singular.
pub fn inv(m: &M4) -> Option<M4> {
    let mut a = *m;
    let mut r = ident();
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        r.swap(c, p);
        let d = a[c][c];
        for j in 0..4 {
            a[c][j] /= d;
            r[c][j] /= d;
        }
        for i in 0..4 {
            if i != c {
                let f = a[i][c];
                for j in 0..4 {
                    a[i][j] -= f * a[c][j];
                    r[i][j] -= f * r[c][j];
                }
            }
        }
    }
    Some(r)
}

/// Blender's XYZ Euler rotation matrix: Rz·Ry·Rx.
pub fn euler_m3(e: V3) -> [[f64; 3]; 3] {
    let (sa, ca) = e[0].sin_cos();
    let (sb, cb) = e[1].sin_cos();
    let (sc, cc) = e[2].sin_cos();
    [
        [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
        [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
        [-sb, cb * sa, cb * ca],
    ]
}

pub fn basis(loc: V3, rot: V3, scale: V3) -> M4 {
    let r = euler_m3(rot);
    let mut m = ident();
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[i][j] * scale[j];
        }
        m[i][3] = loc[i];
    }
    m
}

/// Location, one XYZ Euler triple and positive scale of a shear-free matrix.
pub fn decompose(m: &M4) -> (V3, V3, V3) {
    let loc = [m[0][3], m[1][3], m[2][3]];
    let mut s = [0.0; 3];
    for (j, sj) in s.iter_mut().enumerate() {
        *sj = (0..3).map(|i| m[i][j] * m[i][j]).sum::<f64>().sqrt();
    }
    let r = |i: usize, j: usize| m[i][j] / s[j];
    let b = (-r(2, 0)).clamp(-1.0, 1.0).asin();
    let a = r(2, 1).atan2(r(2, 2));
    let c = r(1, 0).atan2(r(0, 0));
    (loc, [a, b, c], s)
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Modifier {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub show_viewport: bool,
    pub show_render: bool,
    /// SUBSURF levels (viewport and render are always set together).
    pub levels: u32,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Constraint {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub target: Option<String>,
    pub influence: f64,
    pub mute: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Driver {
    pub data_path: String,
    pub index: i64,
    pub expression: String,
}

impl Obj {
    /// Adds or replaces the driver on (data_path, index), keeping the list sorted.
    pub fn set_driver(&mut self, data_path: &str, index: i64, expression: &str) {
        self.drivers
            .retain(|d| !(d.data_path == data_path && d.index == index));
        self.drivers.push(Driver {
            data_path: data_path.into(),
            index,
            expression: expression.into(),
        });
        self.drivers
            .sort_by(|a, b| (&a.data_path, a.index).cmp(&(&b.data_path, b.index)));
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct FCurve {
    pub data_path: String,
    pub index: i64,
    /// Keyed frames (distinct).
    pub frames: BTreeSet<i64>,
    /// F-modifier types in order added.
    pub modifiers: Vec<String>,
}

/// Mesh counts: vertices, edges, faces and face corners (loops, for subdivision counts).
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct MeshCounts {
    pub v: u64,
    pub e: u64,
    pub f: u64,
    pub l: u64,
}

impl MeshCounts {
    /// One Catmull-Clark level: a vertex per edge and per face, every edge split, a quad per corner.
    pub fn subdivided(self) -> Self {
        Self {
            v: self.v + self.e + self.f,
            e: 2 * self.e + self.l,
            f: self.l,
            l: 4 * self.l,
        }
    }

    pub fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            e: self.e + o.e,
            f: self.f + o.f,
            l: self.l + o.l,
        }
    }

    /// Counts of explicit geometry: faces' unique edges plus explicit wire edges.
    pub fn of(verts: usize, faces: &[Vec<u32>], wire: &[[u32; 2]]) -> Self {
        let mut edges = BTreeSet::new();
        let mut l = 0;
        for f in faces {
            l += f.len() as u64;
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                edges.insert((a.min(b), a.max(b)));
            }
        }
        for e in wire {
            edges.insert((e[0].min(e[1]), e[0].max(e[1])));
        }
        Self {
            v: verts as u64,
            e: edges.len() as u64,
            f: faces.len() as u64,
            l,
        }
    }
}

/// An object data-block (mesh, curve, camera, ...), shared by linked duplicates.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Data {
    pub mesh: Option<MeshCounts>,
    pub materials: Vec<Option<String>>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Obj {
    /// Blender type: MESH, EMPTY, CAMERA, LIGHT, CURVE, FONT.
    #[serde(rename = "type")]
    pub kind: String,
    pub parent: Option<String>,
    pub location: V3,
    pub rotation: V3,
    /// False when the rotation came out of a matrix decomposition (compare it as a matrix).
    pub rot_exact: bool,
    pub scale: V3,
    pub parent_inverse: M4,
    pub hide_viewport: bool,
    pub hide_render: bool,
    pub collections: BTreeSet<String>,
    pub data: Option<u32>,
    pub modifiers: Vec<Modifier>,
    pub constraints: Vec<Constraint>,
    pub custom_props: BTreeMap<String, Value>,
    /// Drivers sorted by (data_path, index), one per channel.
    pub drivers: Vec<Driver>,
    pub fcurves: Vec<FCurve>,
    /// The action holding the F-curves (None: not animated). Objects with the same id share one
    /// action (linked duplicates), so keys on one show on all of them.
    pub action: Option<u32>,
}

impl Obj {
    pub fn new(kind: &str, data: Option<u32>) -> Self {
        Self {
            kind: kind.into(),
            parent: None,
            location: [0.0; 3],
            rotation: [0.0; 3],
            rot_exact: true,
            scale: [1.0; 3],
            parent_inverse: ident(),
            hide_viewport: false,
            hide_render: false,
            collections: [SCENE_COLLECTION.to_string()].into(),
            data,
            modifiers: Vec::new(),
            constraints: Vec::new(),
            custom_props: BTreeMap::new(),
            drivers: Vec::new(),
            fcurves: Vec::new(),
            action: None,
        }
    }

    pub fn basis(&self) -> M4 {
        basis(self.location, self.rotation, self.scale)
    }

    /// Sets the local transform from a matrix (Blender's matrix setters decompose).
    pub fn set_local_matrix(&mut self, m: &M4) {
        let (l, r, s) = decompose(m);
        self.location = l;
        self.rotation = r;
        self.scale = s;
        self.rot_exact = false;
    }
}

/// Which oracle a view is shaped for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// scene.inspect rows plus scene.object_inspect per object.
    Inspect,
    /// The bpy.data probe (crate::harness::probe).
    Probe,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Scene {
    pub objects: BTreeMap<String, Obj>,
    pub datas: BTreeMap<u32, Data>,
    pub materials: BTreeSet<String>,
    pub next_data: u32,
    /// Material node trees whose content the model knows (set by a nodegraph.apply replace).
    pub graphs: BTreeMap<String, Graph>,
}

/// A material's node tree: node names and links as ("Node.socket_identifier", "Node.socket_identifier").
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Graph {
    pub nodes: BTreeSet<String>,
    pub links: BTreeSet<(String, String)>,
}

impl Graph {
    /// The shape graph oracles report: sorted node names and sorted "from->to" link strings.
    pub fn view(&self) -> Value {
        json!({"nodes": self.nodes, "links": self.links.iter().map(|(a, b)| format!("{a}->{b}")).collect::<Vec<_>>()})
    }
}

impl Scene {
    /// The scene session.save writes and session.open gives back, as Blender's save: data-blocks
    /// nothing uses are left out (object data no object holds, a material no object data holds).
    pub fn saved(&self) -> Scene {
        let mut saved = self.clone();
        let held: BTreeSet<u32> = saved.objects.values().filter_map(|o| o.data).collect();
        saved.datas.retain(|id, _| held.contains(id));
        let used: BTreeSet<String> = saved
            .datas
            .values()
            .flat_map(|d| d.materials.iter().flatten().cloned())
            .collect();
        saved.materials.retain(|m| used.contains(m));
        saved.graphs.retain(|m, _| used.contains(m));
        saved
    }

    pub fn new_data(&mut self, mesh: Option<MeshCounts>) -> u32 {
        self.next_data += 1;
        self.datas.insert(
            self.next_data,
            Data {
                mesh,
                materials: Vec::new(),
            },
        );
        self.next_data
    }

    pub fn obj(&self, name: &str) -> Option<&Obj> {
        self.objects.get(name)
    }

    pub fn world(&self, name: &str) -> M4 {
        let o = &self.objects[name];
        let local = o.basis();
        match o
            .parent
            .as_deref()
            .filter(|p| self.objects.contains_key(*p))
        {
            Some(p) => mul(&mul(&self.world(p), &o.parent_inverse), &local),
            None => local,
        }
    }

    pub fn children(&self, name: &str) -> Vec<String> {
        self.objects
            .iter()
            .filter(|(_, o)| o.parent.as_deref() == Some(name))
            .map(|(n, _)| n.clone())
            .collect()
    }

    /// True when `anc` is `name` or one of its ancestors.
    pub fn is_ancestor(&self, anc: &str, name: &str) -> bool {
        let mut cur = Some(name.to_string());
        while let Some(c) = cur {
            if c == anc {
                return true;
            }
            cur = self.objects.get(&c).and_then(|o| o.parent.clone());
        }
        false
    }

    /// Names of the other objects sharing `name`'s data-block.
    pub fn sharers(&self, name: &str) -> Vec<String> {
        let d = self.objects[name].data;
        if d.is_none() {
            return Vec::new();
        }
        self.objects
            .iter()
            .filter(|(n, o)| n.as_str() != name && o.data == d)
            .map(|(n, _)| n.clone())
            .collect()
    }

    pub fn mesh(&self, name: &str) -> Option<MeshCounts> {
        self.objects[name].data.and_then(|d| self.datas[&d].mesh)
    }

    pub fn slots(&self, name: &str) -> Vec<Option<String>> {
        self.objects[name]
            .data
            .map(|d| self.datas[&d].materials.clone())
            .unwrap_or_default()
    }

    /// Re-parents keeping the world transform the way object.set does: the parent-inverse becomes
    /// the new parent's inverted world (identity when unparenting) and the local transform is
    /// set to the old world matrix.
    pub fn reparent_keep(&mut self, name: &str, parent: Option<&str>) {
        let w = self.world(name);
        let pinv = match parent {
            Some(p) => inv(&self.world(p)).unwrap_or_else(ident),
            None => ident(),
        };
        let o = self.objects.get_mut(name).unwrap();
        o.parent = parent.map(str::to_string);
        o.parent_inverse = pinv;
        let pw = match parent {
            Some(p) => mul(&self.world(p), &pinv),
            None => ident(),
        };
        let local = mul(&inv(&pw).unwrap_or_else(ident), &w);
        self.objects.get_mut(name).unwrap().set_local_matrix(&local);
    }

    /// Removes objects; as documented, their children are left unparented but in place.
    pub fn delete(&mut self, names: &[String]) {
        for n in names {
            for c in self.children(n) {
                if !names.contains(&c) {
                    self.reparent_keep(&c, None);
                }
            }
        }
        for n in names {
            self.objects.remove(n);
        }
        self.gc_datas();
    }

    /// Drops data-blocks no object uses (Blender keeps orphans until purge, but nothing the
    /// oracles report can see them).
    pub fn gc_datas(&mut self) {
        let used: BTreeSet<u32> = self.objects.values().filter_map(|o| o.data).collect();
        self.datas.retain(|k, _| used.contains(k));
    }

    /// The model in the shape `src` reports.
    pub fn view(&self, src: Source) -> Value {
        let mut objs = Map::new();
        for (name, o) in &self.objects {
            let mut v = Map::new();
            v.insert("type".into(), json!(o.kind));
            v.insert("parent".into(), json!(o.parent));
            v.insert("location".into(), json!(o.location));
            if o.rot_exact {
                v.insert("rotation_euler".into(), json!(o.rotation));
            } else {
                v.insert("rotation_matrix".into(), json!(euler_m3(o.rotation)));
            }
            v.insert("scale".into(), json!(o.scale));
            v.insert("hide_viewport".into(), json!(o.hide_viewport));
            v.insert("hide_render".into(), json!(o.hide_render));
            v.insert("collections".into(), json!(o.collections));
            v.insert("materials".into(), json!(self.slots(name)));
            v.insert("custom_props".into(), json!(o.custom_props));
            v.insert(
                "drivers".into(),
                json!(
                    o.drivers
                        .iter()
                        .map(|d| json!([d.data_path, d.index, d.expression]))
                        .collect::<Vec<_>>()
                ),
            );
            let mut fc: Vec<&FCurve> = o.fcurves.iter().collect();
            fc.sort_by(|a, b| (&a.data_path, a.index).cmp(&(&b.data_path, b.index)));
            v.insert(
                "mesh".into(),
                match self.mesh(name) {
                    Some(m) => json!([m.v, m.e, m.f]),
                    None => Value::Null,
                },
            );
            match src {
                Source::Probe => {
                    v.insert("modifiers".into(), json!(o.modifiers.iter().map(|m| json!({"name": m.name, "type": m.kind, "show_viewport": m.show_viewport, "show_render": m.show_render})).collect::<Vec<_>>()));
                    v.insert("constraints".into(), json!(o.constraints.iter().map(|c| json!({"name": c.name, "type": c.kind, "target": c.target, "influence": c.influence, "mute": c.mute})).collect::<Vec<_>>()));
                    v.insert(
                        "fcurves".into(),
                        json!(
                            fc.iter()
                                .map(|f| {
                                    let mut m = f.modifiers.clone();
                                    m.sort();
                                    json!([f.data_path, f.index, f.frames.len(), m])
                                })
                                .collect::<Vec<_>>()
                        ),
                    );
                    v.insert("shares_data".into(), json!(self.sharers(name)));
                }
                Source::Inspect => {
                    v.insert("modifiers".into(), json!(o.modifiers.iter().map(|m| json!({"name": m.name, "show_viewport": m.show_viewport, "show_render": m.show_render})).collect::<Vec<_>>()));
                    v.insert(
                        "modifier_names".into(),
                        // scene.inspect lists modifiers as {name, type} (8ff3a66, its result schema).
                        json!(
                            o.modifiers
                                .iter()
                                .map(|m| json!({"name": m.name, "type": m.kind}))
                                .collect::<Vec<_>>()
                        ),
                    );
                    v.insert("constraints".into(), json!(o.constraints.iter().map(|c| json!({"name": c.name, "influence": c.influence, "mute": c.mute})).collect::<Vec<_>>()));
                    v.insert(
                        "constraint_names".into(),
                        json!(
                            o.constraints
                                .iter()
                                .map(|c| json!({"name": c.name, "type": c.kind}))
                                .collect::<Vec<_>>()
                        ),
                    );
                    v.insert(
                        "fcurves".into(),
                        json!(
                            fc.iter()
                                .map(|f| json!([f.data_path, f.index, f.frames.len()]))
                                .collect::<Vec<_>>()
                        ),
                    );
                    v.insert("custom_props_deep".into(), json!(o.custom_props));
                }
            }
            objs.insert(name.clone(), Value::Object(v));
        }
        json!({ "objects": objs, "materials": self.materials })
    }
}

/// The scene as scene.inspect + scene.object_inspect report it, in [`Scene::view`]'s Inspect shape.
pub fn inspect_view(inspect: &Value, details: &BTreeMap<String, Value>) -> Value {
    let mut objs = Map::new();
    for row in inspect["objects"].as_array().into_iter().flatten() {
        let name = row["name"].as_str().unwrap_or_default().to_string();
        let d = details.get(&name).cloned().unwrap_or(Value::Null);
        let mut v = Map::new();
        for k in [
            "type",
            "parent",
            "location",
            "rotation_euler",
            "scale",
            "hide_viewport",
            "hide_render",
            "custom_props",
        ] {
            v.insert(k.into(), row[k].clone());
        }
        let mut cols: Vec<String> = d["collections"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|c| c.as_str().map(str::to_string))
            .collect();
        cols.sort();
        v.insert("collections".into(), json!(cols));
        v.insert("materials".into(), d["materials"].clone());
        v.insert("modifiers".into(), json!(d["modifiers"].as_array().into_iter().flatten().map(|m| json!({"name": m["name"], "show_viewport": m["show_viewport"], "show_render": m["show_render"]})).collect::<Vec<_>>()));
        v.insert("modifier_names".into(), row["modifiers"].clone());
        v.insert("constraints".into(), json!(d["constraints"].as_array().into_iter().flatten().map(|c| json!({"name": c["name"], "influence": c["influence"], "mute": c["mute"]})).collect::<Vec<_>>()));
        v.insert("constraint_names".into(), row["constraints"].clone());
        let mut drivers: Vec<Value> = d["drivers"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|x| json!([x["data_path"], x["index"], x["expression"]]))
            .collect();
        drivers.sort_by_key(|x| x.to_string());
        v.insert("drivers".into(), json!(drivers));
        let mut fc: Vec<Value> = d["fcurves"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|x| json!([x["data_path"], x["index"], x["keyframe_count"]]))
            .collect();
        fc.sort_by_key(|x| x.to_string());
        v.insert("fcurves".into(), json!(fc));
        v.insert(
            "custom_props_deep".into(),
            json!(
                d["custom_props"]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(k, p)| (k.clone(), p["value"].clone()))
                    .collect::<Map<_, _>>()
            ),
        );
        v.insert(
            "mesh".into(),
            match d["mesh"].as_object() {
                Some(m) => json!([m.get("vertices"), m.get("edges"), m.get("polygons")]),
                None => Value::Null,
            },
        );
        objs.insert(name, Value::Object(v));
    }
    json!({ "objects": objs, "materials": inspect["materials"] })
}

/// The probe's result in [`Scene::view`]'s Probe shape (data names become `shares_data`).
pub fn probe_view(probe: &Value) -> Value {
    let mut objs = Map::new();
    let empty = Map::new();
    let all = probe["objects"].as_object().unwrap_or(&empty);
    for (name, o) in all {
        let mut v = o.as_object().cloned().unwrap_or_default();
        let data = v.remove("data").unwrap_or(Value::Null);
        let sharers: Vec<&String> = if data.is_null() {
            Vec::new()
        } else {
            all.iter()
                .filter(|(n, x)| *n != name && x["data"] == data)
                .map(|(n, _)| n)
                .collect()
        };
        v.insert("shares_data".into(), json!(sharers));
        objs.insert(name.clone(), Value::Object(v));
    }
    json!({ "objects": objs, "materials": probe["materials"] })
}

/// Turns `observed`'s Euler rotations into matrices where `expected` has a rotation_matrix.
pub fn align_rotations(expected: &Value, observed: &mut Value) {
    let Some(eo) = expected["objects"].as_object() else {
        return;
    };
    let Some(oo) = observed.get_mut("objects").and_then(Value::as_object_mut) else {
        return;
    };
    for (name, e) in eo {
        if e.get("rotation_matrix").is_some()
            && let Some(o) = oo.get_mut(name).and_then(Value::as_object_mut)
            && let Some(r) = o.remove("rotation_euler")
        {
            let r: Vec<f64> = r
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_f64)
                .collect();
            if r.len() == 3 {
                o.insert(
                    "rotation_matrix".into(),
                    json!(euler_m3([r[0], r[1], r[2]])),
                );
            }
        }
    }
}

/// The first difference between two views.
#[derive(Clone, Debug)]
pub struct Mismatch {
    /// Name-free location for the failure identity: `objects`, `objects.location`, `materials`.
    pub field: String,
    /// Full path with names, for the message.
    pub path: String,
    /// The object the difference is in, if any.
    pub object: Option<String>,
    pub expected: Value,
    pub observed: Value,
}

impl Mismatch {
    pub fn message(&self) -> String {
        format!(
            "at {}: expected {}, observed {}",
            self.path, self.expected, self.observed
        )
    }
}

pub fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= ABS_EPS + REL_EPS * a.abs().max(b.abs())
}

/// Compares two views (after [`align_rotations`]): maps by key set then key, arrays by length
/// then element, numbers within the epsilon, everything else exactly.
pub fn compare(expected: &Value, observed: &Value) -> Result<(), Box<Mismatch>> {
    walk(expected, observed, &mut Vec::new())
}

fn mismatch(path: &[String], e: &Value, o: &Value) -> Box<Mismatch> {
    let field = if path.first().map(String::as_str) == Some("objects") {
        match path.get(2) {
            Some(f) => format!("objects.{f}"),
            None => "objects".to_string(),
        }
    } else {
        path.first().cloned().unwrap_or_default()
    };
    Box::new(Mismatch {
        field,
        path: path.join("."),
        object: if path.first().map(String::as_str) == Some("objects") {
            path.get(1).cloned()
        } else {
            None
        },
        expected: e.clone(),
        observed: o.clone(),
    })
}

fn walk(e: &Value, o: &Value, path: &mut Vec<String>) -> Result<(), Box<Mismatch>> {
    match (e, o) {
        (Value::Object(a), Value::Object(b)) => {
            let ka: Vec<&String> = a.keys().collect();
            let kb: Vec<&String> = b.keys().collect();
            let (sa, sb): (BTreeSet<_>, BTreeSet<_>) = (ka.iter().collect(), kb.iter().collect());
            if sa != sb {
                let missing: Vec<_> = sa.difference(&sb).collect();
                let extra: Vec<_> = sb.difference(&sa).collect();
                return Err(mismatch(
                    path,
                    &json!({"keys": ka, "missing": missing}),
                    &json!({"keys": kb, "extra": extra}),
                ));
            }
            for (k, va) in a {
                path.push(k.clone());
                walk(va, &b[k], path)?;
                path.pop();
            }
            Ok(())
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Err(mismatch(path, e, o));
            }
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                path.push(i.to_string());
                if let Err(mut m) = walk(x, y, path) {
                    // Report the whole array (a vector or list) rather than one element.
                    if m.path == path.join(".") {
                        path.pop();
                        m = mismatch(path, e, o);
                        return Err(m);
                    }
                    return Err(m);
                }
                path.pop();
            }
            Ok(())
        }
        (Value::Number(a), Value::Number(b)) => {
            if close(
                a.as_f64().unwrap_or(f64::NAN),
                b.as_f64().unwrap_or(f64::NAN),
            ) {
                Ok(())
            } else {
                Err(mismatch(path, e, o))
            }
        }
        _ if e == o => Ok(()),
        _ => Err(mismatch(path, e, o)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decompose_inverts_basis() {
        let m = basis([1.0, -2.0, 3.0], [0.3, -0.4, 1.2], [2.0, 2.0, 2.0]);
        let (l, r, s) = decompose(&m);
        let back = basis(l, r, s);
        for i in 0..4 {
            for j in 0..4 {
                assert!(close(m[i][j], back[i][j]));
            }
        }
    }

    #[test]
    fn subdivided_cube() {
        let cube = MeshCounts {
            v: 8,
            e: 12,
            f: 6,
            l: 24,
        };
        assert_eq!(
            cube.subdivided(),
            MeshCounts {
                v: 26,
                e: 48,
                f: 24,
                l: 96
            }
        );
    }
}
