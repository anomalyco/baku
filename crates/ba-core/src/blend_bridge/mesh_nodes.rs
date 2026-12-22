//! Mesh geometry with generic attributes, and ports of the Blender mesh
//! operations the geometry-nodes interpreter needs: attribute domain
//! interpolation, normals, `mesh_copy_selection`, face-region extrusion and
//! mesh joining. Element order follows Blender exactly.

use anyhow::{Context, Result, bail, ensure};
use ba_blend::{
    Blend,
    mesh::{AttributeValues, Mesh as BlendMesh, MeshDomain},
};
use glam::Mat4;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(super) enum Domain {
    Point,
    Edge,
    Face,
    Corner,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub(super) enum Kind {
    Bool,
    Int,
    Float,
    Vector,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Data {
    Bool(Vec<bool>),
    Int(Vec<i32>),
    Float(Vec<f32>),
    Vector(Vec<[f32; 3]>),
}

macro_rules! map_data {
    ($data:expr, $v:ident => $body:expr) => {
        match $data {
            Data::Bool($v) => Data::Bool($body),
            Data::Int($v) => Data::Int($body),
            Data::Float($v) => Data::Float($body),
            Data::Vector($v) => Data::Vector($body),
        }
    };
}

/// How a boolean is combined where Blender special-cases it.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum BoolRule {
    All,
    Any,
}

impl Data {
    pub(super) fn kind(&self) -> Kind {
        match self {
            Data::Bool(_) => Kind::Bool,
            Data::Int(_) => Kind::Int,
            Data::Float(_) => Kind::Float,
            Data::Vector(_) => Kind::Vector,
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Data::Bool(v) => v.len(),
            Data::Int(v) => v.len(),
            Data::Float(v) => v.len(),
            Data::Vector(v) => v.len(),
        }
    }

    pub(super) fn zeros(kind: Kind, len: usize) -> Self {
        match kind {
            Kind::Bool => Data::Bool(vec![false; len]),
            Kind::Int => Data::Int(vec![0; len]),
            Kind::Float => Data::Float(vec![0.0; len]),
            Kind::Vector => Data::Vector(vec![[0.0; 3]; len]),
        }
    }

    /// Whether there are elements and they all hold one value.
    pub(super) fn is_uniform(&self) -> bool {
        fn same<T: PartialEq>(values: &[T]) -> bool {
            values
                .split_first()
                .is_some_and(|(first, rest)| rest.iter().all(|v| v == first))
        }
        match self {
            Data::Bool(v) => same(v),
            Data::Int(v) => same(v),
            Data::Float(v) => same(v),
            Data::Vector(v) => same(v),
        }
    }

    pub(super) fn gather(&self, indices: &[usize]) -> Self {
        map_data!(self, v => indices.iter().map(|&i| v[i]).collect())
    }

    /// Copy `source[from]` into each element that names a source.
    pub(super) fn fill_from(&mut self, source: &Data, from: &[Option<usize>]) {
        fn fill<T: Copy>(dst: &mut [T], src: &[T], from: &[Option<usize>]) {
            for (value, from) in dst.iter_mut().zip(from) {
                if let Some(from) = from {
                    *value = src[*from];
                }
            }
        }
        match (self, source) {
            (Data::Bool(d), Data::Bool(s)) => fill(d, s, from),
            (Data::Int(d), Data::Int(s)) => fill(d, s, from),
            (Data::Float(d), Data::Float(s)) => fill(d, s, from),
            (Data::Vector(d), Data::Vector(s)) => fill(d, s, from),
            _ => unreachable!("same attribute kind"),
        }
    }

    /// `attribute_math::mix_groups` without weights: `mix_indices` on each
    /// group, which accumulates `value / count`; an empty group is zero.
    fn mix_indices<'g>(&self, count: usize, group: impl Fn(usize) -> &'g [usize]) -> Self {
        let weight = |g: &[usize]| 1.0 / g.len() as f32;
        match self {
            Data::Bool(v) => {
                Data::Bool((0..count).map(|i| group(i).iter().any(|&j| v[j])).collect())
            }
            Data::Int(v) => Data::Int(
                (0..count)
                    .map(|i| {
                        let g = group(i);
                        let w = f64::from(weight(g));
                        g.iter()
                            .fold(0.0f64, |sum, &j| sum + f64::from(v[j]) * w)
                            .round() as i32
                    })
                    .collect(),
            ),
            Data::Float(v) => Data::Float(
                (0..count)
                    .map(|i| {
                        let g = group(i);
                        g.iter().fold(0.0f32, |sum, &j| sum + v[j] * weight(g))
                    })
                    .collect(),
            ),
            Data::Vector(v) => Data::Vector(
                (0..count)
                    .map(|i| {
                        let g = group(i);
                        g.iter()
                            .fold([0.0f32; 3], |sum, &j| add(sum, scale(v[j], weight(g))))
                    })
                    .collect(),
            ),
        }
    }

    fn append(&mut self, other: &Data) {
        match (self, other) {
            (Data::Bool(a), Data::Bool(b)) => a.extend_from_slice(b),
            (Data::Int(a), Data::Int(b)) => a.extend_from_slice(b),
            (Data::Float(a), Data::Float(b)) => a.extend_from_slice(b),
            (Data::Vector(a), Data::Vector(b)) => a.extend_from_slice(b),
            _ => unreachable!("joined attribute kinds are unified first"),
        }
    }

    /// Blender's implicit conversions (`type_conversions.cc`).
    pub(super) fn convert(&self, kind: Kind) -> Self {
        let mean = |v: &[f32; 3]| (v[0] + v[1] + v[2]) / 3.0;
        match (self, kind) {
            (Data::Bool(v), Kind::Int) => Data::Int(v.iter().map(|&b| i32::from(b)).collect()),
            (Data::Bool(v), Kind::Float) => {
                Data::Float(v.iter().map(|&b| f32::from(u8::from(b))).collect())
            }
            (Data::Bool(v), Kind::Vector) => {
                Data::Vector(v.iter().map(|&b| [f32::from(u8::from(b)); 3]).collect())
            }
            (Data::Int(v), Kind::Bool) => Data::Bool(v.iter().map(|&i| i > 0).collect()),
            (Data::Int(v), Kind::Float) => Data::Float(v.iter().map(|&i| i as f32).collect()),
            (Data::Int(v), Kind::Vector) => {
                Data::Vector(v.iter().map(|&i| [i as f32; 3]).collect())
            }
            (Data::Float(v), Kind::Bool) => Data::Bool(v.iter().map(|&f| f > 0.0).collect()),
            (Data::Float(v), Kind::Int) => Data::Int(v.iter().map(|&f| f as i32).collect()),
            (Data::Float(v), Kind::Vector) => Data::Vector(v.iter().map(|&f| [f; 3]).collect()),
            (Data::Vector(v), Kind::Bool) => Data::Bool(v.iter().map(|v| *v != [0.0; 3]).collect()),
            (Data::Vector(v), Kind::Int) => Data::Int(v.iter().map(|v| mean(v) as i32).collect()),
            (Data::Vector(v), Kind::Float) => Data::Float(v.iter().map(mean).collect()),
            _ => self.clone(),
        }
    }

    /// `attribute_math::DefaultMixer` with unit weights over each group.
    fn mix_groups<'g>(
        &self,
        count: usize,
        rule: BoolRule,
        group: impl Fn(usize) -> &'g [usize],
    ) -> Self {
        match self {
            Data::Float(v) => Data::Float(
                (0..count)
                    .map(|i| {
                        let (mut sum, mut weight) = (0.0f32, 0.0f32);
                        for &j in group(i) {
                            sum += v[j];
                            weight += 1.0;
                        }
                        if weight > 0.0 {
                            sum * (1.0 / weight)
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            ),
            Data::Vector(v) => Data::Vector(mix_vectors(v, count, group)),
            Data::Int(v) => Data::Int(
                (0..count)
                    .map(|i| {
                        let (mut sum, mut weight) = (0.0f64, 0.0f32);
                        for &j in group(i) {
                            sum += f64::from(v[j]);
                            weight += 1.0;
                        }
                        if weight > 0.0 {
                            (sum * f64::from(1.0 / weight)).round() as i32
                        } else {
                            0
                        }
                    })
                    .collect(),
            ),
            Data::Bool(v) => Data::Bool(
                (0..count)
                    .map(|i| {
                        let g = group(i);
                        match rule {
                            BoolRule::All => g.iter().all(|&j| v[j]),
                            BoolRule::Any => g.iter().any(|&j| v[j]),
                        }
                    })
                    .collect(),
            ),
        }
    }
}

/// `DefaultMixer<float3>` with unit weights over each group.
fn mix_vectors<'g>(
    values: &[[f32; 3]],
    count: usize,
    group: impl Fn(usize) -> &'g [usize],
) -> Vec<[f32; 3]> {
    (0..count)
        .map(|i| {
            let (mut sum, mut weight) = ([0.0f32; 3], 0.0f32);
            for &j in group(i) {
                sum = add(sum, values[j]);
                weight += 1.0;
            }
            if weight > 0.0 {
                scale(sum, 1.0 / weight)
            } else {
                [0.0; 3]
            }
        })
        .collect()
}

pub(super) fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(super) fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(super) fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub(super) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `math::cross_high_precision`: the products are taken in double precision.
pub(super) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    let term = |i: usize, j: usize| {
        (f64::from(a[i]) * f64::from(b[j]) - f64::from(a[j]) * f64::from(b[i])) as f32
    };
    [term(1, 2), term(2, 0), term(0, 1)]
}

/// `math::normalize`: divides by the length.
pub(super) fn normalize(v: [f32; 3]) -> [f32; 3] {
    let d = dot(v, v);
    if d > 1.0e-35 {
        let d = d.sqrt();
        [v[0] / d, v[1] / d, v[2] / d]
    } else {
        [0.0; 3]
    }
}

/// `normalize_v3`: multiplies by the reciprocal length.
fn normalize_v3(v: [f32; 3]) -> [f32; 3] {
    let d = dot(v, v);
    if d > 1.0e-35 {
        scale(v, 1.0 / d.sqrt())
    } else {
        [0.0; 3]
    }
}

fn safe_acos_approx(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { 1.0 - (1.0 - f) } else { 1.0 };
    let a = (1.0 - m).sqrt()
        * (std::f32::consts::FRAC_PI_2
            + m * (-0.213_300_99 + m * (0.077_980_48 + m * -0.021_640_95)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

/// How Blender keeps an attribute: a value per element, or one value for
/// the whole domain. One value is handed to another domain as it is, and
/// makes a Separate Geometry selection constant, where equal values in an
/// array are interpolated and selected element by element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Storage {
    Array,
    Single,
    /// Written by an operation whose storage is not followed.
    Unsure,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Attr {
    pub name: String,
    pub domain: Domain,
    pub data: Data,
    pub storage: Storage,
}

/// What a selection keeps of a mesh.
pub(super) enum Kept {
    Nothing,
    /// Every element: the mesh is left as it is.
    Everything,
    Part(Box<Geo>),
}

/// Offsets and items of a grouped index list.
pub(super) struct Groups {
    offsets: Vec<usize>,
    items: Vec<usize>,
}

impl Groups {
    fn build(count: usize, pairs: impl Iterator<Item = (usize, usize)> + Clone) -> Self {
        let mut offsets = vec![0usize; count + 1];
        for (key, _) in pairs.clone() {
            offsets[key + 1] += 1;
        }
        for i in 0..count {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets.clone();
        let mut items = vec![0usize; offsets[count]];
        for (key, item) in pairs {
            items[cursor[key]] = item;
            cursor[key] += 1;
        }
        Self { offsets, items }
    }

    pub(super) fn get(&self, index: usize) -> &[usize] {
        &self.items[self.offsets[index]..self.offsets[index + 1]]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Instances {
    /// Each reference is the full geometry a handle instances; `None` is empty.
    pub references: Vec<Option<Rc<Geo>>>,
    pub handles: Vec<i32>,
    pub transforms: Vec<Mat4>,
    /// Attributes of the instance domain; their `domain` field is a placeholder.
    pub attrs: Vec<Attr>,
}

#[derive(Clone, Default, Debug, PartialEq)]
pub(super) struct Geo {
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[i32; 2]>,
    pub corner_verts: Vec<i32>,
    pub corner_edges: Vec<i32>,
    /// One more entry than faces, or empty for a mesh without faces.
    pub face_offsets: Vec<i32>,
    pub attrs: Vec<Attr>,
    pub groups: Vec<String>,
    /// Per-vertex `(group, weight)` lists; empty when no vertex has weights.
    pub weights: Vec<Vec<(u32, f32)>>,
    /// Material IDs addressed by the face `material_index` attribute.
    pub materials: Vec<u64>,
    /// False when the source carried attributes this model cannot hold, so a
    /// lookup of an unknown name must decline instead of reading zeros.
    pub complete: bool,
    /// Names of the input's UV, float2 and color layers, which only the
    /// lowered mesh carries.
    pub unmodeled: Vec<String>,
    pub active_uv: Option<String>,
    /// True while the points, edges, faces and corners are the modifier
    /// input's own, in its order: only then do the `unmodeled` layers
    /// still belong to them.
    pub source: bool,
    /// The input has a custom normal layer (of zeros), which makes the
    /// Normal field follow corner fans; that is not modelled.
    pub custom_normals: bool,
    /// A point cloud component: only the point domain exists.
    pub cloud: bool,
    /// An instances component without mesh data.
    pub instances: Option<Instances>,
}

impl Geo {
    /// The size the modifier stack charges for a mesh: its largest domain.
    pub(super) fn size(&self) -> usize {
        self.positions
            .len()
            .max(self.edges.len())
            .max(self.corner_verts.len())
            .max(
                self.instances
                    .as_ref()
                    .map_or(0, |instances| instances.handles.len()),
            )
    }

    pub(super) fn face_count(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }

    pub(super) fn face(&self, face: usize) -> std::ops::Range<usize> {
        self.face_offsets[face] as usize..self.face_offsets[face + 1] as usize
    }

    pub(super) fn domain_size(&self, domain: Domain) -> usize {
        match domain {
            Domain::Point => self.positions.len(),
            Domain::Edge => self.edges.len(),
            Domain::Face => self.face_count(),
            Domain::Corner => self.corner_verts.len(),
        }
    }

    pub(super) fn attr(&self, name: &str) -> Option<&Attr> {
        self.attrs.iter().find(|a| a.name == name)
    }

    pub(super) fn set_attr(&mut self, name: &str, domain: Domain, data: Data, storage: Storage) {
        debug_assert_eq!(data.len(), self.domain_size(domain));
        if let Some(attr) = self.attrs.iter_mut().find(|a| a.name == name) {
            attr.domain = domain;
            attr.data = data;
            attr.storage = storage;
        } else {
            self.attrs.push(Attr {
                name: name.to_owned(),
                domain,
                data,
                storage,
            });
        }
    }

    pub(super) fn check(&self) -> Result<()> {
        let verts = self.positions.len() as i32;
        let edges = self.edges.len() as i32;
        ensure!(
            self.corner_edges.len() == self.corner_verts.len()
                && self.corner_verts.iter().all(|&v| (0..verts).contains(&v))
                && self.corner_edges.iter().all(|&e| (0..edges).contains(&e))
                && self
                    .edges
                    .iter()
                    .all(|e| (0..verts).contains(&e[0]) && (0..verts).contains(&e[1])),
            "invalid mesh topology"
        );
        if self.face_offsets.is_empty() {
            ensure!(self.corner_verts.is_empty(), "corners without faces");
        } else {
            ensure!(
                self.face_offsets[0] == 0
                    && self.face_offsets.windows(2).all(|w| w[1] - w[0] >= 3)
                    && *self.face_offsets.last().unwrap_or(&0) as usize == self.corner_verts.len(),
                "invalid face offsets"
            );
        }
        // Each corner's edge must join its vertex to the face's next one.
        for face in 0..self.face_count() {
            let range = self.face(face);
            for corner in range.clone() {
                let next = if corner + 1 == range.end {
                    range.start
                } else {
                    corner + 1
                };
                let (a, b) = (self.corner_verts[corner], self.corner_verts[next]);
                let edge = self.edges[self.corner_edges[corner] as usize];
                ensure!(
                    a != b && (edge == [a, b] || edge == [b, a]),
                    "inconsistent corner edges"
                );
            }
        }
        ensure!(
            self.weights.is_empty() || self.weights.len() == self.positions.len(),
            "invalid vertex weights"
        );
        if self.cloud {
            ensure!(
                self.edges.is_empty()
                    && self.corner_verts.is_empty()
                    && self.corner_edges.is_empty()
                    && self.face_offsets.is_empty(),
                "point cloud with mesh topology"
            );
        }
        if let Some(instances) = &self.instances {
            ensure!(
                self.positions.is_empty()
                    && self.edges.is_empty()
                    && self.corner_verts.is_empty()
                    && self.face_offsets.is_empty(),
                "instances mixed with mesh data"
            );
            ensure!(
                instances.handles.len() == instances.transforms.len()
                    && instances
                        .attrs
                        .iter()
                        .all(|a| a.data.len() == instances.handles.len())
                    && instances.handles.iter().all(|&h| {
                        usize::try_from(h).is_ok_and(|h| h < instances.references.len())
                    }),
                "invalid instances"
            );
        }
        for attr in &self.attrs {
            ensure!(
                attr.data.len() == self.domain_size(attr.domain),
                "invalid attribute size"
            );
        }
        Ok(())
    }

    /// Build the attribute model of a modifier input. `authored` says the
    /// mesh still has the topology stored in the file, so its named
    /// attributes can be read from there.
    pub(super) fn from_mesh(
        file: &Blend<'_>,
        mesh: &BlendMesh,
        materials: &[u64],
        authored: bool,
    ) -> Result<Self> {
        ensure!(
            mesh.positions.iter().flatten().all(|v| v.is_finite()),
            "non-finite geometry-nodes input position"
        );
        ensure!(
            mesh.corner_verts.is_empty() || !mesh.edges.is_empty(),
            "geometry-nodes input without edges"
        );
        // Custom normals are not carried. A layer of zeros shades like no
        // layer, but still changes what the Normal field reads.
        let custom_normals = match &mesh.custom_normals {
            None => false,
            Some(ba_blend::mesh::CustomNormals::Encoded(_, v))
                if v.iter().all(|n| *n == [0, 0]) =>
            {
                true
            }
            Some(_) => bail!("unsupported custom-normal propagation"),
        };
        let mut geo = Geo {
            positions: mesh.positions.clone(),
            edges: mesh.edges.clone(),
            corner_verts: mesh.corner_verts.clone(),
            corner_edges: mesh.corner_edges.clone(),
            face_offsets: if mesh.corner_verts.is_empty() {
                Vec::new()
            } else {
                mesh.face_offsets.clone()
            },
            groups: mesh.vertex_groups.clone(),
            weights: if mesh.weights.iter().all(Vec::is_empty) {
                Vec::new()
            } else {
                mesh.weights.clone()
            },
            materials: materials.to_vec(),
            complete: false,
            unmodeled: mesh
                .uv_maps
                .iter()
                .chain(&mesh.float2_attributes)
                .map(|layer| layer.name.clone())
                .chain(
                    mesh.colors
                        .iter()
                        .filter(|layer| !layer.name.starts_with(".ba_"))
                        .map(|layer| layer.name.clone()),
                )
                .collect(),
            active_uv: mesh
                .uv_maps
                .iter()
                .find(|l| std::sync::Arc::ptr_eq(&mesh.uvs, &l.values))
                .map(|l| l.name.clone())
                .or_else(|| (!mesh.uvs.is_empty()).then(|| "UVMap".to_owned())),
            custom_normals,
            ..Geo::default()
        };
        geo.weights.resize(
            if geo.weights.is_empty() {
                0
            } else {
                geo.positions.len()
            },
            Vec::new(),
        );
        let faces = geo.face_count();
        if authored {
            let (attrs, complete) = file.generic_attributes(mesh)?;
            geo.complete = complete;
            for attr in attrs {
                let storage = if attr.single {
                    Storage::Single
                } else {
                    Storage::Array
                };
                let domain = match attr.domain {
                    MeshDomain::Point => Domain::Point,
                    MeshDomain::Edge => Domain::Edge,
                    MeshDomain::Face => Domain::Face,
                    MeshDomain::Corner => Domain::Corner,
                    MeshDomain::Other => continue,
                };
                if matches!(
                    attr.name.as_str(),
                    "position" | ".edge_verts" | ".corner_vert" | ".corner_edge"
                ) {
                    continue;
                }
                // The attributes the stack mesh also holds as lists are
                // taken as the file has them: the lists drop one of zeros
                // and clamp material indices to the mesh's own slots.
                let builtin = match attr.name.as_str() {
                    "material_index" => Some((Domain::Face, Kind::Int)),
                    "sharp_face" => Some((Domain::Face, Kind::Bool)),
                    "sharp_edge" => Some((Domain::Edge, Kind::Bool)),
                    _ => None,
                };
                let data = match attr.values {
                    AttributeValues::Bool(v) => Data::Bool(v),
                    AttributeValues::Int(v) => Data::Int(v),
                    AttributeValues::Float(v) => Data::Float(v),
                    AttributeValues::Vector(v) => Data::Vector(v),
                };
                ensure!(
                    data.len() == geo.domain_size(domain),
                    "attribute size mismatch"
                );
                ensure!(
                    builtin.is_none_or(|b| b == (domain, data.kind())),
                    "unsupported builtin attribute"
                );
                geo.attrs.push(Attr {
                    name: attr.name,
                    domain,
                    data,
                    storage,
                });
            }
        } else if mesh.old == 0
            || file
                .mesh(mesh.old)
                .ok()
                .and_then(|orig| file.generic_attributes(&orig).ok())
                .is_some_and(|(_, complete)| complete)
        {
            geo.complete = true;
        }
        // Without them in the file's list, whether the attribute exists and
        // how it is stored is not known; one of zeros is left out.
        let listed = |name: &str| geo.attrs.iter().any(|attr| attr.name == name);
        let (indexed, sharp_faces, sharp_edges) = (
            listed("material_index"),
            listed("sharp_face"),
            listed("sharp_edge"),
        );
        if !indexed && mesh.material_indices.iter().any(|&m| m != 0) {
            ensure!(mesh.material_indices.len() == faces, "material index count");
            geo.attrs.push(Attr {
                name: "material_index".into(),
                domain: Domain::Face,
                data: Data::Int(mesh.material_indices.clone()),
                storage: Storage::Unsure,
            });
        }
        if !sharp_faces && mesh.sharp_face.contains(&true) {
            ensure!(mesh.sharp_face.len() == faces, "sharp face count");
            geo.attrs.push(Attr {
                name: "sharp_face".into(),
                domain: Domain::Face,
                data: Data::Bool(mesh.sharp_face.clone()),
                storage: Storage::Unsure,
            });
        }
        if !sharp_edges && mesh.sharp_edge.contains(&true) {
            ensure!(mesh.sharp_edge.len() == geo.edges.len(), "sharp edge count");
            geo.attrs.push(Attr {
                name: "sharp_edge".into(),
                domain: Domain::Edge,
                data: Data::Bool(mesh.sharp_edge.clone()),
                storage: Storage::Unsure,
            });
        }
        let corners_n = geo.corner_verts.len();
        if mesh.uv_maps.is_empty() && mesh.uvs.len() == corners_n && corners_n > 0 {
            geo.attrs.push(Attr {
                name: ".ba_uv.UVMap".into(),
                domain: Domain::Corner,
                data: Data::Vector(mesh.uvs.iter().map(|&[u, v]| [u, v, 0.0]).collect()),
                storage: Storage::Array,
            });
        }
        for layer in &mesh.uv_maps {
            if layer.domain == MeshDomain::Corner && layer.values.len() == corners_n {
                let v3: Vec<[f32; 3]> = layer.values.iter().map(|&[u, v]| [u, v, 0.0]).collect();
                if !geo.attrs.iter().any(|a| a.name == layer.name) {
                    geo.attrs.push(Attr {
                        name: layer.name.clone(),
                        domain: Domain::Corner,
                        data: Data::Vector(v3.clone()),
                        storage: Storage::Array,
                    });
                }
                geo.attrs.push(Attr {
                    name: format!(".ba_uv.{}", layer.name),
                    domain: Domain::Corner,
                    data: Data::Vector(v3),
                    storage: Storage::Array,
                });
            }
        }
        for layer in &mesh.float2_attributes {
            if mesh
                .uv_maps
                .iter()
                .any(|u| u.name == layer.name && u.domain == layer.domain)
            {
                continue;
            }
            let dom = match layer.domain {
                MeshDomain::Point => Domain::Point,
                MeshDomain::Edge => Domain::Edge,
                MeshDomain::Face => Domain::Face,
                MeshDomain::Corner => Domain::Corner,
                MeshDomain::Other => continue,
            };
            if layer.values.len() == geo.domain_size(dom) {
                let v3: Vec<[f32; 3]> = layer.values.iter().map(|&[u, v]| [u, v, 0.0]).collect();
                if !geo.attrs.iter().any(|a| a.name == layer.name) {
                    geo.attrs.push(Attr {
                        name: layer.name.clone(),
                        domain: dom,
                        data: Data::Vector(v3.clone()),
                        storage: Storage::Array,
                    });
                }
                geo.attrs.push(Attr {
                    name: format!(".ba_f2.{}", layer.name),
                    domain: dom,
                    data: Data::Vector(v3),
                    storage: Storage::Array,
                });
            }
        }
        // Unpack typed `.ba_p*` point/face/corner attributes first so typed
        // Float/Int/Bool attributes take precedence over shader RGBA copies.
        for col in mesh.colors.iter().filter(|c| c.name.starts_with(".ba_p")) {
            let dom = match col.domain {
                MeshDomain::Point => Domain::Point,
                MeshDomain::Edge => Domain::Edge,
                MeshDomain::Face => Domain::Face,
                MeshDomain::Corner => Domain::Corner,
                MeshDomain::Other => continue,
            };
            if col.values.len() != geo.domain_size(dom) {
                continue;
            }
            if let Some(name) = col.name.strip_prefix(".ba_pf.") {
                if !geo.attrs.iter().any(|a| a.name == name) {
                    geo.attrs.push(Attr {
                        name: name.to_owned(),
                        domain: dom,
                        data: Data::Float(col.values.iter().map(|c| c[0]).collect()),
                        storage: Storage::Array,
                    });
                }
            } else if let Some(name) = col.name.strip_prefix(".ba_pv.") {
                if !geo.attrs.iter().any(|a| a.name == name) {
                    geo.attrs.push(Attr {
                        name: name.to_owned(),
                        domain: dom,
                        data: Data::Vector(
                            col.values.iter().map(|&[x, y, z, _]| [x, y, z]).collect(),
                        ),
                        storage: Storage::Array,
                    });
                }
            } else if let Some(name) = col.name.strip_prefix(".ba_pi.") {
                if !geo.attrs.iter().any(|a| a.name == name) {
                    geo.attrs.push(Attr {
                        name: name.to_owned(),
                        domain: dom,
                        data: Data::Int(col.values.iter().map(|c| c[0].to_bits() as i32).collect()),
                        storage: Storage::Array,
                    });
                }
            } else if let Some(name) = col.name.strip_prefix(".ba_pb.")
                && !geo.attrs.iter().any(|a| a.name == name)
            {
                geo.attrs.push(Attr {
                    name: name.to_owned(),
                    domain: dom,
                    data: Data::Bool(col.values.iter().map(|c| c[0] != 0.0).collect()),
                    storage: Storage::Array,
                });
            }
        }
        let has_ba_typed: std::collections::HashSet<&str> = mesh
            .colors
            .iter()
            .filter_map(|c| {
                c.name
                    .strip_prefix(".ba_pf.")
                    .or_else(|| c.name.strip_prefix(".ba_pv."))
                    .or_else(|| c.name.strip_prefix(".ba_pi."))
                    .or_else(|| c.name.strip_prefix(".ba_pb."))
            })
            .collect();
        for col in mesh.colors.iter().filter(|c| !c.name.starts_with(".ba_p")) {
            if has_ba_typed.contains(col.name.as_str()) {
                continue;
            }
            let dom = match col.domain {
                MeshDomain::Point => Domain::Point,
                MeshDomain::Edge => Domain::Edge,
                MeshDomain::Face => Domain::Face,
                MeshDomain::Corner => Domain::Corner,
                MeshDomain::Other => continue,
            };
            if col.values.len() != geo.domain_size(dom) {
                continue;
            }
            let rgb: Vec<[f32; 3]> = col.values.iter().map(|&[r, g, b, _]| [r, g, b]).collect();
            if !geo.attrs.iter().any(|a| a.name == col.name) {
                geo.attrs.push(Attr {
                    name: col.name.clone(),
                    domain: dom,
                    data: Data::Vector(rgb.clone()),
                    storage: Storage::Array,
                });
            }
            geo.attrs.push(Attr {
                name: format!(".ba_col_rgb.{}", col.name),
                domain: dom,
                data: Data::Vector(rgb),
                storage: Storage::Array,
            });
            geo.attrs.push(Attr {
                name: format!(".ba_col_a.{}", col.name),
                domain: dom,
                data: Data::Float(col.values.iter().map(|&[_, _, _, a]| a).collect()),
                storage: Storage::Array,
            });
        }
        geo.check()?;
        Ok(geo)
    }

    /// Lower to the modifier-stack mesh. `materials` are the materials the
    /// evaluated slots show and `slots` the object's material slot IDs;
    /// every material used by a face must be bound to one.
    pub(super) fn to_mesh(&self, materials: &[u64], slots: &[u64]) -> Result<BlendMesh> {
        ensure!(!self.cloud, "point cloud lowered to mesh");
        ensure!(self.instances.is_none(), "instances lowered to mesh");
        self.check()?;
        let faces = self.face_count();
        let material_indices = match self.attr("material_index") {
            Some(Attr {
                domain: Domain::Face,
                data: Data::Int(indices),
                ..
            }) => {
                let map: Vec<Option<i32>> = materials
                    .iter()
                    .map(|id| slots.iter().position(|slot| slot == id).map(|i| i as i32))
                    .collect();
                let last = materials.len().saturating_sub(1) as i32;
                indices
                    .iter()
                    .map(|&index| {
                        if map.is_empty() {
                            return Ok(0);
                        }
                        map[index.clamp(0, last) as usize]
                            .context("geometry-nodes material slot is not bound")
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            Some(_) => bail!("unsupported material index attribute"),
            None => {
                let slot = match materials.first() {
                    Some(id) if faces > 0 => slots
                        .iter()
                        .position(|slot| slot == id)
                        .context("geometry-nodes material slot is not bound")?,
                    _ => 0,
                };
                vec![slot as i32; faces]
            }
        };
        let flags = |name: &str, domain: Domain, count: usize| match self.attr(name) {
            Some(Attr {
                domain: d,
                data: Data::Bool(v),
                ..
            }) if *d == domain => Ok(v.clone()),
            Some(_) => bail!("unsupported sharpness attribute"),
            None => Ok(vec![false; count]),
        };
        let mut weights = self.weights.clone();
        weights.resize(self.positions.len(), Vec::new());
        let to_mesh_dom = |d: Domain| match d {
            Domain::Point => MeshDomain::Point,
            Domain::Edge => MeshDomain::Edge,
            Domain::Face => MeshDomain::Face,
            Domain::Corner => MeshDomain::Corner,
        };
        let mut uv_maps = Vec::new();
        let mut float2_attributes = Vec::new();
        let mut colors = Vec::new();
        for attr in &self.attrs {
            if let Some(name) = attr.name.strip_prefix(".ba_uv.")
                && attr.domain == Domain::Corner
                && let Data::Vector(v) = &attr.data
            {
                let arc: std::sync::Arc<[[f32; 2]]> =
                    v.iter().map(|&[x, y, _]| [x, y]).collect::<Vec<_>>().into();
                uv_maps.push(ba_blend::mesh::Float2Attribute {
                    name: name.to_owned(),
                    domain: MeshDomain::Corner,
                    values: arc.clone(),
                });
                float2_attributes.push(ba_blend::mesh::Float2Attribute {
                    name: name.to_owned(),
                    domain: MeshDomain::Corner,
                    values: arc,
                });
            } else if let Some(name) = attr.name.strip_prefix(".ba_f2.")
                && let Data::Vector(v) = &attr.data
            {
                let arc: std::sync::Arc<[[f32; 2]]> =
                    v.iter().map(|&[x, y, _]| [x, y]).collect::<Vec<_>>().into();
                float2_attributes.push(ba_blend::mesh::Float2Attribute {
                    name: name.to_owned(),
                    domain: to_mesh_dom(attr.domain),
                    values: arc,
                });
            } else if let Some(name) = attr.name.strip_prefix(".ba_col_rgb.")
                && let Data::Vector(rgb) = &attr.data
            {
                let a_name = format!(".ba_col_a.{name}");
                let alpha = self.attr(&a_name).and_then(|a| match &a.data {
                    Data::Float(f) if a.domain == attr.domain && f.len() == rgb.len() => {
                        Some(f.as_slice())
                    }
                    _ => None,
                });
                let vals: Vec<[f32; 4]> = rgb
                    .iter()
                    .enumerate()
                    .map(|(i, &[r, g, b])| [r, g, b, alpha.map_or(1.0, |f| f[i])])
                    .collect();
                colors.push(ba_blend::mesh::ColorAttribute {
                    name: name.to_owned(),
                    domain: to_mesh_dom(attr.domain),
                    values: vals,
                });
            }
        }
        for attr in &self.attrs {
            if attr.name.starts_with('.')
                || attr.domain == Domain::Edge
                || matches!(
                    attr.name.as_str(),
                    "position" | "material_index" | "sharp_face" | "sharp_edge"
                )
                || colors.iter().any(|c| c.name == attr.name)
                || float2_attributes.iter().any(|f| f.name == attr.name)
            {
                continue;
            }
            let dom = to_mesh_dom(attr.domain);
            let n = self.domain_size(attr.domain);
            match &attr.data {
                Data::Float(f) if f.len() == n => {
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: format!(".ba_pf.{}", attr.name),
                        domain: dom,
                        values: f.iter().map(|&v| [v, 0.0, 0.0, 1.0]).collect(),
                    });
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: attr.name.clone(),
                        domain: dom,
                        values: f.iter().map(|&v| [v, v, v, 1.0]).collect(),
                    });
                }
                Data::Vector(v) if v.len() == n => {
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: format!(".ba_pv.{}", attr.name),
                        domain: dom,
                        values: v.iter().map(|&[x, y, z]| [x, y, z, 1.0]).collect(),
                    });
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: attr.name.clone(),
                        domain: dom,
                        values: v.iter().map(|&[x, y, z]| [x, y, z, 1.0]).collect(),
                    });
                }
                Data::Int(ints) if ints.len() == n => {
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: format!(".ba_pi.{}", attr.name),
                        domain: dom,
                        values: ints
                            .iter()
                            .map(|&v| [f32::from_bits(v as u32), 0.0, 0.0, 1.0])
                            .collect(),
                    });
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: attr.name.clone(),
                        domain: dom,
                        values: ints
                            .iter()
                            .map(|&i| {
                                let v = i as f32;
                                [v, v, v, 1.0]
                            })
                            .collect(),
                    });
                }
                Data::Bool(bools) if bools.len() == n => {
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: format!(".ba_pb.{}", attr.name),
                        domain: dom,
                        values: bools
                            .iter()
                            .map(|&b| [if b { 1.0 } else { 0.0 }, 0.0, 0.0, 1.0])
                            .collect(),
                    });
                    colors.push(ba_blend::mesh::ColorAttribute {
                        name: attr.name.clone(),
                        domain: dom,
                        values: bools
                            .iter()
                            .map(|&b| {
                                let v = if b { 1.0 } else { 0.0 };
                                [v, v, v, 1.0]
                            })
                            .collect(),
                    });
                }
                _ => {}
            }
        }
        let uvs = self
            .active_uv
            .as_deref()
            .and_then(|act| uv_maps.iter().find(|u| u.name == act))
            .or_else(|| uv_maps.first())
            .map_or_else(|| Vec::<[f32; 2]>::new().into(), |u| u.values.clone());
        Ok(BlendMesh {
            positions: self.positions.clone(),
            edges: self.edges.clone(),
            corner_verts: self.corner_verts.clone(),
            corner_edges: self.corner_edges.clone(),
            face_offsets: if faces == 0 {
                vec![0]
            } else {
                self.face_offsets.clone()
            },
            material_indices,
            sharp_face: flags("sharp_face", Domain::Face, faces)?,
            sharp_edge: flags("sharp_edge", Domain::Edge, self.edges.len())?,
            vertex_groups: self.groups.clone(),
            weights,
            uvs,
            uv_maps,
            float2_attributes,
            colors,
            ..BlendMesh::default()
        })
    }

    pub(super) fn vert_to_face(&self) -> Groups {
        let faces = self.face_count();
        Groups::build(
            self.positions.len(),
            (0..faces).flat_map(|f| {
                self.face(f)
                    .map(move |c| (self.corner_verts[c] as usize, f))
            }),
        )
    }

    pub(super) fn face_normals(&self) -> Vec<[f32; 3]> {
        (0..self.face_count())
            .map(|f| {
                let verts = &self.corner_verts[self.face(f)];
                let p = |i: usize| self.positions[verts[i] as usize];
                // `normals_calc_faces` uses Newell's method for every face size.
                let mut sum = [0.0f32; 3];
                let mut prev = p(verts.len() - 1);
                for i in 0..verts.len() {
                    let curr = p(i);
                    sum[0] += (prev[1] - curr[1]) * (prev[2] + curr[2]);
                    sum[1] += (prev[2] - curr[2]) * (prev[0] + curr[0]);
                    sum[2] += (prev[0] - curr[0]) * (prev[1] + curr[1]);
                    prev = curr;
                }
                let mut normal = normalize_v3(sum);
                if normal == [0.0; 3] {
                    normal[2] = 1.0;
                }
                normal
            })
            .collect()
    }

    pub(super) fn vert_normals(&self) -> Vec<[f32; 3]> {
        let face_normals = self.face_normals();
        let map = self.vert_to_face();
        (0..self.positions.len())
            .map(|vert| {
                let faces = map.get(vert);
                let position = self.positions[vert];
                if faces.is_empty() {
                    return normalize(position);
                }
                let mut normal = [0.0f32; 3];
                for &f in faces {
                    let range = self.face(f);
                    let verts = &self.corner_verts[range];
                    let n = verts.len();
                    let Some(i) = verts.iter().position(|&v| v as usize == vert) else {
                        continue;
                    };
                    let prev = self.positions[verts[(i + n - 1) % n] as usize];
                    let next = self.positions[verts[(i + 1) % n] as usize];
                    let dir_prev = normalize(sub(prev, position));
                    let dir_next = normalize(sub(next, position));
                    let factor = safe_acos_approx(dot(dir_prev, dir_next));
                    normal = add(normal, scale(face_normals[f], factor));
                }
                normalize(normal)
            })
            .collect()
    }

    /// Positions on `to`, as `adapt` gives them, reading only the points
    /// the elements of `to` use.
    pub(super) fn positions_on(&self, to: Domain) -> Data {
        let point = |v: i32| self.positions[v as usize];
        Data::Vector(match to {
            Domain::Point => self.positions.clone(),
            Domain::Corner => self.corner_verts.iter().map(|&v| point(v)).collect(),
            Domain::Face => {
                let verts: Vec<usize> = self.corner_verts.iter().map(|&v| v as usize).collect();
                mix_vectors(&self.positions, self.face_count(), |f| &verts[self.face(f)])
            }
            Domain::Edge => self
                .edges
                .iter()
                .map(|e| add(scale(point(e[0]), 0.5), scale(point(e[1]), 0.5)))
                .collect(),
        })
    }

    /// How the positions are stored: an array whenever two points differ.
    pub(super) fn position_storage(&self) -> Storage {
        if self.positions.windows(2).all(|pair| pair[0] == pair[1]) {
            Storage::Unsure
        } else {
            Storage::Array
        }
    }

    /// The index lists `adapt` builds and walks besides its result.
    pub(super) fn adapt_work(&self, from: Domain, to: Domain) -> [usize; 3] {
        let points = self.positions.len();
        let edges = self.edges.len();
        let corners = self.corner_verts.len();
        match (from, to) {
            _ if from == to => [0; 3],
            (Domain::Point, Domain::Edge) => [edges, 0, 0],
            (Domain::Point | Domain::Face, Domain::Corner)
            | (Domain::Point | Domain::Corner, Domain::Face) => [corners, 0, 0],
            (Domain::Face, Domain::Point) => [points, corners, 0],
            (Domain::Corner, Domain::Point) => [points, corners, corners],
            (Domain::Edge, Domain::Point) => [points, edges, edges],
            _ => [0; 3],
        }
    }

    /// `can_simple_adapt_for_single`: every element of `to` touches one of
    /// `from`, so a single value reaches all of them.
    fn single_adapts(&self, from: Domain, to: Domain) -> bool {
        let covers = |count: usize, used: &mut dyn Iterator<Item = i32>| {
            let mut seen = vec![false; count];
            used.for_each(|i| seen[i as usize] = true);
            !seen.contains(&false)
        };
        match (from, to) {
            (Domain::Edge, Domain::Point) => covers(
                self.positions.len(),
                &mut self.edges.iter().flatten().copied(),
            ),
            (Domain::Face | Domain::Corner, Domain::Point) => {
                covers(self.positions.len(), &mut self.corner_verts.iter().copied())
            }
            (Domain::Face | Domain::Corner, Domain::Edge) => {
                covers(self.edges.len(), &mut self.corner_edges.iter().copied())
            }
            _ => true,
        }
    }

    /// The values of `attr` on `to` (`AttributeAccessor::lookup` with a
    /// domain), and how the result is stored. A single value goes to a
    /// domain without loose elements unchanged; anything else is
    /// interpolated.
    pub(super) fn read_attr(&self, attr: &Attr, to: Domain) -> Result<(Data, Storage)> {
        if attr.domain == to {
            return Ok((attr.data.clone(), attr.storage));
        }
        if attr.storage != Storage::Array
            && attr.data.is_uniform()
            && self.single_adapts(attr.domain, to)
        {
            let single = attr.data.gather(&vec![0; self.domain_size(to)]);
            if attr.storage == Storage::Single {
                return Ok((single, Storage::Single));
            }
            let adapted = self.adapt(&attr.data, attr.domain, to)?;
            ensure!(single == adapted, "unsupported attribute storage");
            return Ok((adapted, Storage::Unsure));
        }
        Ok((self.adapt(&attr.data, attr.domain, to)?, Storage::Array))
    }

    /// `adapt_mesh_attribute_domain` for a value per element.
    pub(super) fn adapt(&self, data: &Data, from: Domain, to: Domain) -> Result<Data> {
        if from == to {
            return Ok(data.clone());
        }
        let faces = self.face_count();
        let verts = || -> Vec<usize> { self.corner_verts.iter().map(|&v| v as usize).collect() };
        Ok(match (from, to) {
            (Domain::Point, Domain::Corner) => data.gather(&verts()),
            (Domain::Point, Domain::Face) => {
                let verts = verts();
                data.mix_groups(faces, BoolRule::All, |f| &verts[self.face(f)])
            }
            (Domain::Point, Domain::Edge) => {
                let pair = |e: usize| (self.edges[e][0] as usize, self.edges[e][1] as usize);
                let count = self.edges.len();
                match data {
                    Data::Bool(v) => Data::Bool(
                        (0..count)
                            .map(|e| {
                                let (a, b) = pair(e);
                                v[a] && v[b]
                            })
                            .collect(),
                    ),
                    Data::Int(v) => Data::Int(
                        (0..count)
                            .map(|e| {
                                let (a, b) = pair(e);
                                (0.5f32 * v[a] as f32 + 0.5 * v[b] as f32).round() as i32
                            })
                            .collect(),
                    ),
                    Data::Float(v) => Data::Float(
                        (0..count)
                            .map(|e| {
                                let (a, b) = pair(e);
                                0.5f32 * v[a] + 0.5 * v[b]
                            })
                            .collect(),
                    ),
                    Data::Vector(v) => Data::Vector(
                        (0..count)
                            .map(|e| {
                                let (a, b) = pair(e);
                                add(scale(v[a], 0.5), scale(v[b], 0.5))
                            })
                            .collect(),
                    ),
                }
            }
            (Domain::Face, Domain::Corner) => {
                let owner: Vec<usize> = (0..faces)
                    .flat_map(|f| std::iter::repeat_n(f, self.face(f).len()))
                    .collect();
                data.gather(&owner)
            }
            (Domain::Face, Domain::Point) => {
                let map = self.vert_to_face();
                data.mix_groups(self.positions.len(), BoolRule::Any, |v| map.get(v))
            }
            (Domain::Corner, Domain::Face) => {
                let corners: Vec<usize> = (0..self.corner_verts.len()).collect();
                data.mix_groups(faces, BoolRule::All, |f| &corners[self.face(f)])
            }
            (Domain::Corner, Domain::Point) => {
                let verts = verts();
                let map = Groups::build(
                    self.positions.len(),
                    verts.iter().enumerate().map(|(corner, &v)| (v, corner)),
                );
                let mut out = data.mix_groups(self.positions.len(), BoolRule::All, |v| map.get(v));
                if let Data::Bool(values) = &mut out {
                    for (v, value) in values.iter_mut().enumerate() {
                        *value &= !map.get(v).is_empty();
                    }
                }
                out
            }
            (Domain::Edge, Domain::Point) => {
                let map = Groups::build(
                    self.positions.len(),
                    self.edges
                        .iter()
                        .enumerate()
                        .flat_map(|(e, pair)| [(pair[0] as usize, e), (pair[1] as usize, e)]),
                );
                data.mix_groups(self.positions.len(), BoolRule::Any, |v| map.get(v))
            }
            _ => bail!("unsupported attribute domain interpolation"),
        })
    }

    /// `geometry::mesh_copy_selection`. The copy is charged to `budget`
    /// once its size is known.
    pub(super) fn copy_selection(
        &self,
        selection: &[bool],
        domain: Domain,
        budget: &mut usize,
    ) -> Result<Kept> {
        let faces = self.face_count();
        let mut keep_vert = vec![false; self.positions.len()];
        let mut keep_edge = vec![false; self.edges.len()];
        let mut keep_face = vec![false; faces];
        match domain {
            Domain::Point => {
                keep_vert.copy_from_slice(selection);
                for (e, pair) in self.edges.iter().enumerate() {
                    keep_edge[e] = selection[pair[0] as usize] && selection[pair[1] as usize];
                }
                for (f, keep) in keep_face.iter_mut().enumerate() {
                    *keep = self.corner_verts[self.face(f)]
                        .iter()
                        .all(|&v| selection[v as usize]);
                }
            }
            Domain::Edge => {
                keep_edge.copy_from_slice(selection);
                for (e, pair) in self.edges.iter().enumerate() {
                    if selection[e] {
                        keep_vert[pair[0] as usize] = true;
                        keep_vert[pair[1] as usize] = true;
                    }
                }
                for (f, keep) in keep_face.iter_mut().enumerate() {
                    *keep = self.corner_edges[self.face(f)]
                        .iter()
                        .all(|&e| selection[e as usize]);
                }
            }
            Domain::Face => {
                keep_face.copy_from_slice(selection);
                for f in (0..faces).filter(|&f| selection[f]) {
                    for c in self.face(f) {
                        keep_vert[self.corner_verts[c] as usize] = true;
                        keep_edge[self.corner_edges[c] as usize] = true;
                    }
                }
            }
            Domain::Corner => bail!("unsupported selection domain"),
        }
        let indices = |keep: &[bool]| -> Vec<usize> {
            keep.iter()
                .enumerate()
                .filter_map(|(i, &k)| k.then_some(i))
                .collect()
        };
        let (verts, edges, kept) = (
            indices(&keep_vert),
            indices(&keep_edge),
            indices(&keep_face),
        );
        if verts.is_empty() {
            return Ok(Kept::Nothing);
        }
        if verts.len() == keep_vert.len() && edges.len() == keep_edge.len() && kept.len() == faces {
            return Ok(Kept::Everything);
        }
        let corner_count: usize = kept.iter().map(|&f| self.face(f).len()).sum();
        super::charge(budget, verts.len().max(edges.len()).max(corner_count))?;
        let reverse = |indices: &[usize], count: usize| {
            let mut map = vec![-1i32; count];
            for (new, &old) in indices.iter().enumerate() {
                map[old] = new as i32;
            }
            map
        };
        let vert_map = reverse(&verts, keep_vert.len());
        let edge_map = reverse(&edges, keep_edge.len());
        let mut out = Geo {
            positions: verts.iter().map(|&v| self.positions[v]).collect(),
            edges: edges
                .iter()
                .map(|&e| {
                    [
                        vert_map[self.edges[e][0] as usize],
                        vert_map[self.edges[e][1] as usize],
                    ]
                })
                .collect(),
            groups: self.groups.clone(),
            weights: if self.weights.is_empty() {
                Vec::new()
            } else {
                verts.iter().map(|&v| self.weights[v].clone()).collect()
            },
            materials: self.materials.clone(),
            complete: self.complete,
            unmodeled: self.unmodeled.clone(),
            active_uv: self.active_uv.clone(),
            custom_normals: self.custom_normals,
            cloud: self.cloud,
            ..Geo::default()
        };
        let mut corners = Vec::new();
        if !kept.is_empty() {
            out.face_offsets.push(0);
        }
        for &f in &kept {
            for c in self.face(f) {
                corners.push(c);
                out.corner_verts
                    .push(vert_map[self.corner_verts[c] as usize]);
                out.corner_edges
                    .push(edge_map[self.corner_edges[c] as usize]);
            }
            out.face_offsets.push(out.corner_verts.len() as i32);
        }
        for attr in &self.attrs {
            let indices = match attr.domain {
                Domain::Point => &verts,
                Domain::Edge => &edges,
                Domain::Face => &kept,
                Domain::Corner => &corners,
            };
            // `gather_attributes` keeps a single value single.
            out.attrs.push(Attr {
                name: attr.name.clone(),
                domain: attr.domain,
                data: attr.data.gather(indices),
                storage: attr.storage,
            });
        }
        Ok(Kept::Part(Box::new(out)))
    }

    /// `extrude_mesh_face_regions`. `offsets` holds one vector per face;
    /// `single` says they come from a constant field. `top` and `side` name
    /// the boolean face attributes to store for the node outputs.
    pub(super) fn extrude_face_regions(
        &mut self,
        selection: &[bool],
        offsets: &[[f32; 3]],
        single: bool,
        top: Option<&str>,
        side: Option<&str>,
        budget: &mut usize,
    ) -> Result<()> {
        let orig_verts = self.positions.len();
        let orig_edges = self.edges.len();
        let orig_faces = self.face_count();
        let orig_corners = self.corner_verts.len();
        ensure!(
            self.attrs.iter().all(|a| a.domain != Domain::Corner),
            "unsupported corner attribute extrusion"
        );
        if !selection.contains(&true) {
            return Ok(());
        }
        self.source = false;
        let mut vert_offsets = Vec::new();
        if !single {
            let mut sums = vec![([0.0f32; 3], 0.0f32); orig_verts];
            for f in (0..orig_faces).filter(|&f| selection[f]) {
                for c in self.face(f) {
                    let item = &mut sums[self.corner_verts[c] as usize];
                    item.0 = add(item.0, offsets[f]);
                    item.1 += 1.0;
                }
            }
            vert_offsets = sums
                .into_iter()
                .map(|(sum, weight)| {
                    if weight > 0.0 {
                        scale(sum, 1.0 / weight)
                    } else {
                        [0.0; 3]
                    }
                })
                .collect();
        }
        let edge_faces: Vec<(usize, usize)> = (0..orig_faces)
            .flat_map(|f| self.face(f).map(move |c| (c, f)))
            .map(|(c, f)| (self.corner_edges[c] as usize, f))
            .collect();
        let edge_to_face = Groups::build(orig_edges, edge_faces.into_iter());
        let mut selected_vert = vec![false; orig_verts];
        for f in (0..orig_faces).filter(|&f| selection[f]) {
            for c in self.face(f) {
                selected_vert[self.corner_verts[c] as usize] = true;
            }
        }
        let mut new_inner_edges = Vec::new();
        let mut inner_edges = Vec::new();
        let mut boundary_edges = Vec::new();
        let mut extruded_faces = Vec::new();
        for edge in 0..orig_edges {
            let (mut selected, mut deselected, mut face) = (0, 0, 0);
            for &f in edge_to_face.get(edge) {
                if selection[f] {
                    selected += 1;
                    face = f;
                } else {
                    deselected += 1;
                }
            }
            if selected == 1 {
                boundary_edges.push(edge);
                extruded_faces.push(face);
            } else if selected > 1 {
                if deselected > 0 {
                    new_inner_edges.push(edge);
                } else {
                    inner_edges.push(edge);
                }
            }
        }
        let mut new_verts: Vec<usize> = Vec::new();
        let mut new_index = vec![usize::MAX; orig_verts];
        let mut add_vert = |v: usize, list: &mut Vec<usize>| {
            if new_index[v] == usize::MAX {
                new_index[v] = list.len();
                list.push(v);
            }
        };
        for &e in &boundary_edges {
            add_vert(self.edges[e][0] as usize, &mut new_verts);
            add_vert(self.edges[e][1] as usize, &mut new_verts);
        }
        let extruded = new_verts.len();
        for &e in &new_inner_edges {
            add_vert(self.edges[e][0] as usize, &mut new_verts);
            add_vert(self.edges[e][1] as usize, &mut new_verts);
        }
        let connect_start = orig_edges;
        let boundary_start = connect_start + extruded;
        let inner_start = boundary_start + boundary_edges.len();
        let boundary_index: HashMap<usize, usize> = boundary_edges
            .iter()
            .enumerate()
            .map(|(i, &e)| (e, i))
            .collect();
        let inner_index: HashMap<usize, usize> = new_inner_edges
            .iter()
            .enumerate()
            .map(|(i, &e)| (e, i))
            .collect();
        let moved = |v: i32| -> i32 {
            match new_index[v as usize] {
                usize::MAX => v,
                i => (orig_verts + i) as i32,
            }
        };
        let duplicate = |v: i32| (orig_verts + new_index[v as usize]) as i32;

        let new_edges = extruded + boundary_edges.len() + new_inner_edges.len();
        let size = |verts: usize, edges: usize, corners: usize| verts.max(edges).max(corners);
        super::charge(
            budget,
            size(
                orig_verts + new_verts.len(),
                orig_edges + new_edges,
                orig_corners + 4 * boundary_edges.len(),
            ) - size(orig_verts, orig_edges, orig_corners),
        )?;
        for (i, &v) in new_verts[..extruded].iter().enumerate() {
            self.edges.push([v as i32, (orig_verts + i) as i32]);
        }
        for &e in &boundary_edges {
            let [a, b] = self.edges[e];
            self.edges.push([duplicate(a), duplicate(b)]);
        }
        for &e in &new_inner_edges {
            let [a, b] = self.edges[e];
            self.edges.push([duplicate(a), duplicate(b)]);
        }
        for &e in &inner_edges {
            let [a, b] = self.edges[e];
            self.edges[e] = [moved(a), moved(b)];
        }
        for f in (0..orig_faces).filter(|&f| selection[f]) {
            for c in self.face(f) {
                self.corner_verts[c] = moved(self.corner_verts[c]);
                let edge = self.corner_edges[c] as usize;
                if let Some(&i) = boundary_index.get(&edge) {
                    self.corner_edges[c] = (boundary_start + i) as i32;
                } else if let Some(&i) = inner_index.get(&edge) {
                    self.corner_edges[c] = (inner_start + i) as i32;
                }
            }
        }
        if !boundary_edges.is_empty() && self.face_offsets.is_empty() {
            self.face_offsets.push(0);
        }
        for (i, &orig_edge) in boundary_edges.iter().enumerate() {
            let [new_1, new_2] = self.edges[boundary_start + i];
            let extrude_1 = new_1 as usize - orig_verts;
            let extrude_2 = new_2 as usize - orig_verts;
            let (orig_1, orig_2) = (new_verts[extrude_1] as i32, new_verts[extrude_2] as i32);
            let boundary = (boundary_start + i) as i32;
            let connect_1 = (connect_start + extrude_1) as i32;
            let connect_2 = (connect_start + extrude_2) as i32;
            let range = self.face(extruded_faces[i]);
            let start_with_connecting = range
                .clone()
                .find(|&c| self.corner_edges[c] == boundary)
                .is_none_or(|c| self.corner_verts[c] == new_1);
            let (verts, edges) = if start_with_connecting {
                (
                    [new_1, orig_1, orig_2, new_2],
                    [connect_1, orig_edge as i32, connect_2, boundary],
                )
            } else {
                (
                    [new_1, new_2, orig_2, orig_1],
                    [boundary, connect_2, orig_edge as i32, connect_1],
                )
            };
            self.corner_verts.extend(verts);
            self.corner_edges.extend(edges);
            self.face_offsets.push(self.corner_verts.len() as i32);
        }

        let connect_groups = {
            let mut pairs = Vec::new();
            for &e in &boundary_edges {
                for v in self.edges[e] {
                    let i = new_index[v as usize];
                    if i < extruded {
                        pairs.push((i, e));
                    }
                }
            }
            Groups::build(extruded, pairs.into_iter())
        };
        let (edge_total, face_total) = (self.edges.len(), self.face_count());
        for attr in &mut self.attrs {
            match attr.domain {
                Domain::Point => {
                    let copied = attr.data.gather(&new_verts);
                    attr.data.append(&copied);
                }
                Domain::Face => {
                    let copied = attr.data.gather(&extruded_faces);
                    attr.data.append(&copied);
                }
                Domain::Edge => {
                    let connect = attr.data.mix_indices(extruded, |i| connect_groups.get(i));
                    let boundary = attr.data.gather(&boundary_edges);
                    let inner = attr.data.gather(&new_inner_edges);
                    attr.data.append(&connect);
                    attr.data.append(&boundary);
                    attr.data.append(&inner);
                    debug_assert_eq!(attr.data.len(), edge_total);
                }
                Domain::Corner => {}
            }
            attr.storage = Storage::Unsure;
        }
        if !self.weights.is_empty() {
            let copied: Vec<_> = new_verts.iter().map(|&v| self.weights[v].clone()).collect();
            self.weights.extend(copied);
        }
        let copied: Vec<_> = new_verts.iter().map(|&v| self.positions[v]).collect();
        self.positions.extend(copied);
        for v in (0..orig_verts).filter(|&v| selected_vert[v]) {
            let offset = if single { offsets[0] } else { vert_offsets[v] };
            let target = match new_index[v] {
                usize::MAX => v,
                i => orig_verts + i,
            };
            self.positions[target] = add(self.positions[target], offset);
        }
        if let Some(name) = top {
            let mut data = vec![false; face_total];
            data[..orig_faces].copy_from_slice(selection);
            self.set_attr(name, Domain::Face, Data::Bool(data), Storage::Unsure);
        }
        if let Some(name) = side {
            let mut data = vec![false; face_total];
            data[orig_faces..].fill(true);
            self.set_attr(name, Domain::Face, Data::Bool(data), Storage::Unsure);
        }
        debug_assert_eq!(
            self.corner_verts.len(),
            orig_corners + 4 * boundary_edges.len()
        );
        self.check()
    }

    /// `assign_material_to_id_geometry` for a face selection.
    pub(super) fn set_material(&mut self, selection: &[bool], material: u64) {
        let faces = self.face_count();
        let all = selection.iter().all(|&s| s);
        if !all && self.materials.is_empty() {
            self.materials.push(0);
        }
        let index = match self.materials.iter().position(|&m| m == material) {
            Some(index) => index,
            None => {
                self.materials.push(material);
                self.materials.len() - 1
            }
        } as i32;
        let mut indices = match self.attr("material_index") {
            Some(Attr {
                domain: Domain::Face,
                data: Data::Int(v),
                ..
            }) if !all => v.clone(),
            _ => vec![0; faces],
        };
        for (f, value) in indices.iter_mut().enumerate() {
            if selection[f] {
                *value = index;
            }
        }
        // A full selection replaces the attribute by one value.
        let storage = if all { Storage::Single } else { Storage::Array };
        self.set_attr("material_index", Domain::Face, Data::Int(indices), storage);
    }

    /// Join meshes in order, as `geometry::join_geometries` realizes them.
    pub(super) fn join(parts: &[&Geo], budget: &mut usize) -> Result<Geo> {
        let mut out = Geo {
            complete: parts.iter().all(|p| p.complete),
            active_uv: parts.iter().find_map(|p| p.active_uv.clone()),
            custom_normals: parts.iter().any(|p| p.custom_normals),
            ..Geo::default()
        };
        let mut names: Vec<(String, Domain, Kind)> = Vec::new();
        // `gather_meshes_to_realize` leaves out a mesh without vertices, so
        // it gives the result neither materials nor vertex groups; its
        // attributes are still propagated.
        let realized = |part: &Geo| !part.positions.is_empty();
        let any_material = parts.iter().any(|p| realized(p) && !p.materials.is_empty());
        for part in parts {
            // A mesh without materials uses the default (empty) slot.
            let empty = [0];
            let ids = if !realized(part) {
                &[][..]
            } else if part.materials.is_empty() && any_material {
                &empty[..]
            } else {
                &part.materials[..]
            };
            for id in ids {
                if !out.materials.contains(id) {
                    out.materials.push(*id);
                }
            }
            for group in part.groups.iter().filter(|_| realized(part)) {
                if !out.groups.contains(group) {
                    out.groups.push(group.clone());
                }
            }
            for name in &part.unmodeled {
                if !out.unmodeled.contains(name) {
                    out.unmodeled.push(name.clone());
                }
            }
            for attr in &part.attrs {
                match names.iter_mut().find(|n| n.0 == attr.name) {
                    Some(entry) => {
                        ensure!(entry.1 == attr.domain, "joined attribute domains differ");
                        entry.2 = entry.2.max(attr.data.kind());
                    }
                    None => names.push((attr.name.clone(), attr.domain, attr.data.kind())),
                }
            }
        }
        // `join_mesh_material_indices` writes no material index for a
        // single slot, whatever the inputs carried.
        names.retain(|n| n.0 != "material_index");
        if out.materials.len() > 1 {
            names.push(("material_index".into(), Domain::Face, Kind::Int));
        }
        let has_weights = parts.iter().any(|p| !p.weights.is_empty());
        let total = |domain: Domain| {
            parts
                .iter()
                .try_fold(0usize, |sum, p| sum.checked_add(p.domain_size(domain)))
                .context("joined geometry limit")
        };
        let totals = [
            total(Domain::Point)?,
            total(Domain::Edge)?,
            total(Domain::Face)?,
            total(Domain::Corner)?,
        ];
        super::charge(budget, totals[0].max(totals[1]).max(totals[3]))?;
        let mut columns: Vec<Data> = names.iter().map(|n| Data::zeros(n.2, 0)).collect();
        for part in parts {
            let vert_offset = out.positions.len() as i32;
            let edge_offset = out.edges.len() as i32;
            let corner_offset = out.corner_verts.len() as i32;
            out.positions.extend_from_slice(&part.positions);
            out.edges.extend(
                part.edges
                    .iter()
                    .map(|e| [e[0] + vert_offset, e[1] + vert_offset]),
            );
            out.corner_verts
                .extend(part.corner_verts.iter().map(|v| v + vert_offset));
            out.corner_edges
                .extend(part.corner_edges.iter().map(|e| e + edge_offset));
            if part.face_count() > 0 {
                if out.face_offsets.is_empty() {
                    out.face_offsets.push(0);
                }
                out.face_offsets
                    .extend(part.face_offsets[1..].iter().map(|o| o + corner_offset));
            }
            if has_weights {
                let map: Vec<u32> = part
                    .groups
                    .iter()
                    .map(|g| out.groups.iter().position(|o| o == g).unwrap_or(0) as u32)
                    .collect();
                for v in 0..part.positions.len() {
                    out.weights.push(match part.weights.get(v) {
                        Some(list) => list
                            .iter()
                            .filter(|w| (w.0 as usize) < map.len())
                            .map(|&(g, w)| (map[g as usize], w))
                            .collect(),
                        None => Vec::new(),
                    });
                }
            }
            for ((name, domain, kind), column) in names.iter().zip(&mut columns) {
                let count = part.domain_size(*domain);
                let data = if name == "material_index" {
                    let map: Vec<i32> = part
                        .materials
                        .iter()
                        .map(|id| out.materials.iter().position(|m| m == id).unwrap_or(0) as i32)
                        .collect();
                    let default = out.materials.iter().position(|&m| m == 0).unwrap_or(0) as i32;
                    // An index outside the mesh's slots becomes the mesh's
                    // first slot when the indices are stored as one value
                    // (`get_mapped_material_index`) and slot zero of the
                    // result when they are an array.
                    let remap = |index: i32, stray: Option<i32>| {
                        if map.is_empty() {
                            return Ok(default);
                        }
                        let mapped = usize::try_from(index)
                            .ok()
                            .and_then(|i| map.get(i).copied());
                        mapped.or(stray).context("unsupported attribute storage")
                    };
                    match part.attr(name) {
                        Some(Attr {
                            data: Data::Int(v),
                            storage,
                            ..
                        }) => {
                            let stray = match storage {
                                Storage::Single => Some(map.first().copied().unwrap_or(0)),
                                Storage::Array => Some(0),
                                Storage::Unsure => map.first().copied().filter(|&slot| slot == 0),
                            };
                            Data::Int(
                                v.iter()
                                    .map(|&i| remap(i, stray))
                                    .collect::<Result<Vec<_>>>()?,
                            )
                        }
                        Some(_) => bail!("unsupported material index attribute"),
                        None => Data::Int(vec![remap(0, Some(0))?; count]),
                    }
                } else {
                    match part.attr(name) {
                        Some(attr) => attr.data.convert(*kind),
                        None => Data::zeros(*kind, count),
                    }
                };
                column.append(&data);
            }
        }
        out.attrs = names
            .into_iter()
            .zip(columns)
            .map(|((name, domain, _), data)| Attr {
                name,
                domain,
                data,
                storage: Storage::Unsure,
            })
            .collect();
        out.check()?;
        Ok(out)
    }
}

/// Nearest-point query over the triangles of a geometry, using the
/// closest-point and barycentric rules of `closest_on_tri_to_point_v3`
/// and `interp_weights_tri_v3`.
#[derive(Debug)]
pub(super) struct SurfaceTree {
    positions: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    order: Vec<u32>,
    nodes: Vec<SurfaceNode>,
}

#[derive(Debug)]
struct SurfaceNode {
    min: [f32; 3],
    max: [f32; 3],
    left: u32,
    right: u32,
    start: u32,
    end: u32,
}

pub(super) struct ClosestPoint {
    pub position: [f32; 3],
    pub distance: f32,
    pub tri: usize,
    pub bary: [f32; 3],
}

fn box_distance_sq(min: [f32; 3], max: [f32; 3], p: [f32; 3]) -> f32 {
    let mut sum = 0.0f32;
    for axis in 0..3 {
        let d = if p[axis] < min[axis] {
            min[axis] - p[axis]
        } else if p[axis] > max[axis] {
            p[axis] - max[axis]
        } else {
            0.0
        };
        sum += d * d;
    }
    sum
}

impl SurfaceTree {
    pub(super) fn from_triangles(positions: Vec<[f32; 3]>, tris: Vec<[u32; 3]>) -> Option<Self> {
        if tris.is_empty() {
            return None;
        }
        let mut order: Vec<u32> = (0..u32::try_from(tris.len()).ok()?).collect();
        let mut nodes = Vec::new();
        let mut stack = vec![(0usize, order.len(), u32::MAX, false)];
        let mut built: Vec<(u32, usize, usize)> = Vec::new();
        while let Some((start, end, parent, right)) = stack.pop() {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for &ti in &order[start..end] {
                for &vi in &tris[ti as usize] {
                    let p = positions[vi as usize];
                    for axis in 0..3 {
                        min[axis] = min[axis].min(p[axis]);
                        max[axis] = max[axis].max(p[axis]);
                    }
                }
            }
            let index = nodes.len() as u32;
            nodes.push(SurfaceNode {
                min,
                max,
                left: u32::MAX,
                right: u32::MAX,
                start: start as u32,
                end: end as u32,
            });
            if parent != u32::MAX {
                if right {
                    nodes[parent as usize].right = index;
                } else {
                    nodes[parent as usize].left = index;
                }
            }
            built.push((index, start, end));
            if end - start > 8 {
                let mut extent = [0.0f32; 3];
                for axis in 0..3 {
                    extent[axis] = max[axis] - min[axis];
                }
                let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
                    0
                } else if extent[1] >= extent[2] {
                    1
                } else {
                    2
                };
                let centroid = |ti: u32| -> f32 {
                    let t = tris[ti as usize];
                    (positions[t[0] as usize][axis]
                        + positions[t[1] as usize][axis]
                        + positions[t[2] as usize][axis])
                        / 3.0
                };
                order[start..end].sort_by(|&a, &b| centroid(a).total_cmp(&centroid(b)));
                let mid = start + (end - start) / 2;
                stack.push((mid, end, index, true));
                stack.push((start, mid, index, false));
            }
        }
        Some(Self {
            positions,
            tris,
            order,
            nodes,
        })
    }

    pub(super) fn triangle(&self, tri: usize) -> [u32; 3] {
        self.tris[tri]
    }

    pub(super) fn nearest(&self, p: [f32; 3]) -> Option<ClosestPoint> {
        let mut best: Option<ClosestPoint> = None;
        let mut best_sq = f32::INFINITY;
        let mut stack = vec![0u32];
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if box_distance_sq(node.min, node.max, p) > best_sq {
                continue;
            }
            if node.left == u32::MAX {
                for &ti in &self.order[node.start as usize..node.end as usize] {
                    let tri = self.tris[ti as usize];
                    let v1 = self.positions[tri[0] as usize];
                    let v2 = self.positions[tri[1] as usize];
                    let v3 = self.positions[tri[2] as usize];
                    let (position, bary) = closest_on_tri(p, v1, v2, v3);
                    let d = sub(p, position);
                    let d2 = dot(d, d);
                    if d2 < best_sq {
                        best_sq = d2;
                        let (position, bary) = if d2 == 0.0 {
                            (position, interp_weights_tri(v1, v2, v3, position))
                        } else {
                            (position, bary)
                        };
                        best = Some(ClosestPoint {
                            position,
                            distance: d2.sqrt(),
                            tri: ti as usize,
                            bary,
                        });
                    }
                }
            } else {
                let l = &self.nodes[node.left as usize];
                let r = &self.nodes[node.right as usize];
                let dl = box_distance_sq(l.min, l.max, p);
                let dr = box_distance_sq(r.min, r.max, p);
                if dl <= dr {
                    stack.push(node.right);
                    stack.push(node.left);
                } else {
                    stack.push(node.left);
                    stack.push(node.right);
                }
            }
        }
        best
    }
}

fn closest_on_tri(p: [f32; 3], v1: [f32; 3], v2: [f32; 3], v3: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ab = sub(v2, v1);
    let ac = sub(v3, v1);
    let ap = sub(p, v1);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (v1, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, v2);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (v2, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let ab_squared = d1 - d3;
        if ab_squared == 0.0 {
            return (v1, [1.0, 0.0, 0.0]);
        }
        let v = d1 / ab_squared;
        return (add(v1, scale(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, v3);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (v3, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let ac_squared = d2 - d6;
        if ac_squared == 0.0 {
            return (v1, [1.0, 0.0, 0.0]);
        }
        let w = d2 / ac_squared;
        return (add(v1, scale(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let bc_squared = (d4 - d3) + (d5 - d6);
        if bc_squared == 0.0 {
            return (v2, [0.0, 1.0, 0.0]);
        }
        let w = (d4 - d3) / bc_squared;
        return (add(v2, scale(sub(v3, v2), w)), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (
        add(add(v1, scale(ab, v)), scale(ac, w)),
        [1.0 - v - w, v, w],
    )
}

fn tri_signed_area(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], i: usize, j: usize) -> f32 {
    0.5 * ((v1[i] - v2[i]) * (v2[j] - v3[j]) + (v1[j] - v2[j]) * (v3[i] - v2[i]))
}

fn interp_weights_tri(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], co: [f32; 3]) -> [f32; 3] {
    let n = cross(sub(v2, v1), sub(v3, v1));
    let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
    let (i, j) = if az >= ax && az >= ay {
        (0, 1)
    } else if ay >= ax && ay >= az {
        (0, 2)
    } else {
        (1, 2)
    };
    let mut w = [
        tri_signed_area(v2, v3, co, i, j),
        tri_signed_area(v3, v1, co, i, j),
        tri_signed_area(v1, v2, co, i, j),
    ];
    let wtot = w[0] + w[1] + w[2];
    if wtot != 0.0 {
        let inv = 1.0 / wtot;
        for value in &mut w {
            *value *= inv;
        }
        if w.iter().all(|x| x.is_finite()) {
            return w;
        }
    }
    [1.0 / 3.0; 3]
}

/// `create_uv_sphere_mesh`: vertex, edge, face and corner order of
/// `geometry/intern/mesh_primitive_uv_sphere.cc`.
pub(super) fn uv_sphere(radius: f32, segments: usize, rings: usize) -> Geo {
    let verts_num = segments * (rings - 1) + 2;
    let delta_theta = (std::f64::consts::PI / rings as f64) as f32;
    let delta_phi = (2.0 * std::f64::consts::PI / segments as f64) as f32;
    let mut cosines = vec![0.0f32; segments + 1];
    let mut sines = vec![0.0f32; segments + 1];
    for segment in 1..=segments {
        let phi = segment as f32 * delta_phi;
        cosines[segment] = phi.cos();
        sines[segment] = phi.sin();
    }
    let mut positions = vec![[0.0f32; 3]; verts_num];
    positions[0] = [0.0, 0.0, radius];
    let mut vert_index = 1usize;
    for ring in 1..rings {
        let theta = ring as f32 * delta_theta;
        let sin_theta = theta.sin();
        let z = theta.cos();
        for segment in 1..=segments {
            let x = sin_theta * cosines[segment];
            let y = sin_theta * sines[segment];
            positions[vert_index] = [x * radius, y * radius, z * radius];
            vert_index += 1;
        }
    }
    positions[verts_num - 1] = [0.0, 0.0, -radius];
    let mut edges = Vec::with_capacity(segments * (rings * 2 - 1));
    for segment in 0..segments {
        edges.push([0, 1 + segment as i32]);
    }
    let mut ring_vert_start = 1usize;
    for ring in 0..rings - 1 {
        let next_ring_start = ring_vert_start + segments;
        for segment in 0..segments {
            edges.push([
                (ring_vert_start + segment) as i32,
                (ring_vert_start + (segment + 1) % segments) as i32,
            ]);
        }
        if ring < rings - 2 {
            for segment in 0..segments {
                edges.push([
                    (ring_vert_start + segment) as i32,
                    (next_ring_start + segment) as i32,
                ]);
            }
        }
        ring_vert_start += segments;
    }
    let last_vert = verts_num - 1;
    let last_ring_start = last_vert - segments;
    for segment in 0..segments {
        edges.push([last_vert as i32, (last_ring_start + segment) as i32]);
    }
    let mut face_sizes = Vec::with_capacity(segments * rings);
    face_sizes.extend(std::iter::repeat_n(3usize, segments));
    face_sizes.extend(std::iter::repeat_n(4usize, segments * (rings - 2)));
    face_sizes.extend(std::iter::repeat_n(3usize, segments));
    let mut face_offsets = Vec::with_capacity(face_sizes.len() + 1);
    face_offsets.push(0);
    let mut acc = 0i32;
    for size in face_sizes {
        acc += size as i32;
        face_offsets.push(acc);
    }
    let corner_total = acc as usize;
    let mut corner_verts = vec![0i32; corner_total];
    let mut corner_edges = vec![0i32; corner_total];
    let seg_next = |segment: usize| {
        if segment + 1 == segments {
            0
        } else {
            segment + 1
        }
    };
    let first_ring = 1usize;
    for segment in 0..segments {
        let loop_start = segment * 3;
        let sn = seg_next(segment);
        corner_verts[loop_start] = 0;
        corner_edges[loop_start] = segment as i32;
        corner_verts[loop_start + 1] = (first_ring + segment) as i32;
        corner_edges[loop_start + 1] = (segments + segment) as i32;
        corner_verts[loop_start + 2] = (first_ring + sn) as i32;
        corner_edges[loop_start + 2] = sn as i32;
    }
    let rings_vert_start = 1usize;
    let rings_edge_start = segments;
    let rings_loop_start = segments * 3;
    for ring in 1..=rings - 2 {
        let ring_vert_start = rings_vert_start + (ring - 1) * segments;
        let ring_edge_start = rings_edge_start + (ring - 1) * segments * 2;
        let ring_loop_start = rings_loop_start + (ring - 1) * segments * 4;
        let next_ring_vert_start = ring_vert_start + segments;
        let next_ring_edge_start = ring_edge_start + segments * 2;
        let ring_vertical_edge_start = ring_edge_start + segments;
        for segment in 0..segments {
            let loop_start = ring_loop_start + segment * 4;
            let sn = seg_next(segment);
            corner_verts[loop_start] = (ring_vert_start + segment) as i32;
            corner_edges[loop_start] = (ring_vertical_edge_start + segment) as i32;
            corner_verts[loop_start + 1] = (next_ring_vert_start + segment) as i32;
            corner_edges[loop_start + 1] = (next_ring_edge_start + segment) as i32;
            corner_verts[loop_start + 2] = (next_ring_vert_start + sn) as i32;
            corner_edges[loop_start + 2] = (ring_vertical_edge_start + sn) as i32;
            corner_verts[loop_start + 3] = (ring_vert_start + sn) as i32;
            corner_edges[loop_start + 3] = (ring_edge_start + segment) as i32;
        }
    }
    let bottom_loop_start = rings_loop_start + segments * (rings - 2) * 4;
    let last_edge_ring_start = segments * (rings - 2) * 2 + segments;
    let bottom_edge_fan_start = last_edge_ring_start + segments;
    let last_index = verts_num - 1;
    let last_ring_start = last_index - segments;
    for segment in 0..segments {
        let loop_start = bottom_loop_start + segment * 3;
        let sn = seg_next(segment);
        corner_verts[loop_start] = last_index as i32;
        corner_edges[loop_start] = (bottom_edge_fan_start + sn) as i32;
        corner_verts[loop_start + 1] = (last_ring_start + sn) as i32;
        corner_edges[loop_start + 1] = (last_edge_ring_start + segment) as i32;
        corner_verts[loop_start + 2] = (last_ring_start + segment) as i32;
        corner_edges[loop_start + 2] = (bottom_edge_fan_start + segment) as i32;
    }
    let faces = face_offsets.len() - 1;
    let mut geo = Geo {
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        ..Geo::default()
    };
    geo.set_attr(
        "sharp_face",
        Domain::Face,
        Data::Bool(vec![true; faces]),
        Storage::Single,
    );
    geo
}
