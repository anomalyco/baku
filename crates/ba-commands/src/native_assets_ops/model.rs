//! The polygon scene every exchange format is read into and written from.
//!
//! Coordinates are Blender's: right-handed, Z up, metres. Normals and UVs are
//! per face corner, so a format's own seams survive; UV v points up.
use glam::{DMat3, Mat4, Vec3};
use std::collections::BTreeMap;

pub const IDENTITY: [f32; 12] = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];

/// UV transform (KHR_texture_transform) on a material texture slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvTransform {
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
}

impl Default for UvTransform {
    fn default() -> Self {
        Self {
            offset: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    /// The colour attribute of the meshes that is multiplied into the base colour.
    pub vertex_color: Option<String>,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    /// Index into [`Model::textures`] of the base colour image.
    pub texture: Option<usize>,
    /// Whether the base colour image's alpha is the surface's.
    pub alpha_texture: bool,
    /// The image holding roughness in green and metallic in blue.
    pub metallic_roughness_texture: Option<usize>,
    /// Standalone roughness / metallic / bump / alpha maps (OBJ .mtl / FBX).
    pub roughness_texture: Option<usize>,
    pub metallic_texture: Option<usize>,
    pub bump_texture: Option<usize>,
    pub alpha_map_texture: Option<usize>,
    /// The tangent-space normal map and how strongly it bends the normal.
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub occlusion_texture: Option<usize>,
    pub occlusion_strength: f32,
    pub emissive_texture: Option<usize>,
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    /// Per-slot KHR_texture_transform keyed by slot name ("base_color", "normal", etc.).
    pub uv_transforms: BTreeMap<String, UvTransform>,
    /// Per-slot TEXCOORD_n index keyed by slot name.
    pub tex_coords: BTreeMap<String, u32>,
    /// KHR_materials_* extensions
    pub unlit: bool,
    pub ior: Option<f32>,
    pub clearcoat_factor: Option<f32>,
    pub clearcoat_roughness: Option<f32>,
    pub clearcoat_texture: Option<usize>,
    pub clearcoat_roughness_texture: Option<usize>,
    pub clearcoat_normal_texture: Option<usize>,
    pub transmission_factor: Option<f32>,
    pub transmission_texture: Option<usize>,
    pub sheen_color: Option<[f32; 3]>,
    pub sheen_roughness: Option<f32>,
    pub sheen_color_texture: Option<usize>,
    pub sheen_roughness_texture: Option<usize>,
    pub specular_factor: Option<f32>,
    pub specular_color: Option<[f32; 3]>,
    pub specular_texture: Option<usize>,
    pub specular_color_texture: Option<usize>,
    pub volume_thickness: Option<f32>,
    pub volume_attenuation_distance: Option<f32>,
    pub volume_attenuation_color: Option<[f32; 3]>,
    pub anisotropy_strength: Option<f32>,
    pub anisotropy_rotation: Option<f32>,
    pub iridescence_factor: Option<f32>,
    pub iridescence_ior: Option<f32>,
    pub iridescence_thickness_min: Option<f32>,
    pub iridescence_thickness_max: Option<f32>,
    pub dispersion: Option<f32>,
}

impl Material {
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            vertex_color: None,
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            texture: None,
            alpha_texture: false,
            metallic_roughness_texture: None,
            roughness_texture: None,
            metallic_texture: None,
            bump_texture: None,
            alpha_map_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            occlusion_texture: None,
            occlusion_strength: 1.0,
            emissive_texture: None,
            alpha_mode: "OPAQUE".into(),
            alpha_cutoff: 0.5,
            double_sided: true,
            uv_transforms: BTreeMap::new(),
            tex_coords: BTreeMap::new(),
            unlit: false,
            ior: None,
            clearcoat_factor: None,
            clearcoat_roughness: None,
            clearcoat_texture: None,
            clearcoat_roughness_texture: None,
            clearcoat_normal_texture: None,
            transmission_factor: None,
            transmission_texture: None,
            sheen_color: None,
            sheen_roughness: None,
            sheen_color_texture: None,
            sheen_roughness_texture: None,
            specular_factor: None,
            specular_color: None,
            specular_texture: None,
            specular_color_texture: None,
            volume_thickness: None,
            volume_attenuation_distance: None,
            volume_attenuation_color: None,
            anisotropy_strength: None,
            anisotropy_rotation: None,
            iridescence_factor: None,
            iridescence_ior: None,
            iridescence_thickness_min: None,
            iridescence_thickness_max: None,
            dispersion: None,
        }
    }

    /// Every image the material samples.
    pub fn images(&self) -> impl Iterator<Item = usize> {
        [
            self.texture,
            self.metallic_roughness_texture,
            self.roughness_texture,
            self.metallic_texture,
            self.bump_texture,
            self.alpha_map_texture,
            self.normal_texture,
            self.occlusion_texture,
            self.emissive_texture,
            self.clearcoat_texture,
            self.clearcoat_roughness_texture,
            self.clearcoat_normal_texture,
            self.transmission_texture,
            self.sheen_color_texture,
            self.sheen_roughness_texture,
            self.specular_texture,
            self.specular_color_texture,
        ]
        .into_iter()
        .flatten()
    }
}

/// An encoded image (PNG, JPEG or WebP) as the source file held it.
#[derive(Clone, Debug, PartialEq)]
pub struct Texture {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// A relative shape key / morph target: per-position delta vectors and default weight.
#[derive(Clone, Debug, PartialEq)]
pub struct MorphTarget {
    pub name: String,
    /// One [dx, dy, dz] displacement per mesh position.
    pub deltas: Vec<[f32; 3]>,
    pub default_weight: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub name: String,
    /// Object to world, three rows of four.
    pub transform: [f32; 12],
    pub positions: Vec<[f32; 3]>,
    /// Explicit loose/line edges (for glTF LINES/LINE_LOOP/LINE_STRIP).
    pub edges: Vec<[u32; 2]>,
    /// One more entry than faces; empty for a mesh without faces.
    pub face_offsets: Vec<u32>,
    pub corners: Vec<u32>,
    /// Per corner, or empty.
    pub normals: Vec<[f32; 3]>,
    /// Per corner, or empty.
    pub uvs: Vec<[f32; 2]>,
    /// Additional UV sets (TEXCOORD_1+) per corner: (name, values).
    pub extra_uvs: Vec<(String, Vec<[f32; 2]>)>,
    /// Vertex color attributes (COLOR_0+) per corner: (name, RGBA).
    pub colors: Vec<(String, Vec<[f32; 4]>)>,
    /// Custom per-corner float attributes (_ATTR): (name, width, flattened floats).
    pub custom_attrs: Vec<(String, usize, Vec<f32>)>,
    /// Slot per face, or empty when every face uses slot 0.
    pub face_slots: Vec<u32>,
    /// Index into [`Model::materials`] per slot.
    pub slots: Vec<Option<usize>>,
    /// Index into [`Model::skins`] of the skin that deforms the mesh.
    pub skin: Option<usize>,
    /// Per position, the joints that hold it and by how much; empty for a
    /// mesh without a skin.
    pub weights: Weights,
    /// Relative morph targets / shape keys.
    pub morph_targets: Vec<MorphTarget>,
    /// KHR_materials_variants per-variant slot material overrides: (variant_name, slots).
    pub variant_materials: Vec<(String, Vec<Option<usize>>)>,
}

impl Mesh {
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transform: IDENTITY,
            positions: Vec::new(),
            edges: Vec::new(),
            face_offsets: Vec::new(),
            corners: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            extra_uvs: Vec::new(),
            colors: Vec::new(),
            custom_attrs: Vec::new(),
            face_slots: Vec::new(),
            slots: Vec::new(),
            skin: None,
            weights: Vec::new(),
            morph_targets: Vec::new(),
            variant_materials: Vec::new(),
        }
    }

    pub fn face_count(&self) -> usize {
        self.face_offsets.len().saturating_sub(1)
    }

    pub fn faces(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.face_offsets
            .windows(2)
            .map(|pair| pair[0] as usize..pair[1] as usize)
    }

    pub fn slot_of(&self, face: usize) -> u32 {
        self.face_slots.get(face).copied().unwrap_or(0)
    }

    /// Triangles a fan triangulation draws.
    pub fn triangle_count(&self) -> usize {
        self.faces().map(|face| face.len().saturating_sub(2)).sum()
    }

    pub fn push_face(&mut self, corners: &[u32]) {
        if self.face_offsets.is_empty() {
            self.face_offsets.push(0);
        }
        self.corners.extend_from_slice(corners);
        self.face_offsets.push(self.corners.len() as u32);
    }

    pub fn matrix(&self) -> Mat4 {
        let t = &self.transform;
        Mat4::from_cols_array(&[
            t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11],
            1.,
        ])
    }

    pub fn set_matrix(&mut self, m: Mat4) {
        let c = m.to_cols_array();
        self.transform = [
            c[0], c[4], c[8], c[12], c[1], c[5], c[9], c[13], c[2], c[6], c[10], c[14],
        ];
    }

    /// Move the transform into the vertices, leaving the identity.
    pub fn bake(&mut self) {
        if self.transform == IDENTITY {
            return;
        }
        self.apply(self.matrix());
        self.transform = IDENTITY;
    }

    /// Transform positions and normals in place. A mirroring matrix reverses
    /// each face so its winding still faces outward.
    pub fn apply(&mut self, m: Mat4) {
        for p in &mut self.positions {
            *p = m.transform_point3(Vec3::from_array(*p)).to_array();
        }
        for target in &mut self.morph_targets {
            for d in &mut target.deltas {
                *d = m.transform_vector3(Vec3::from_array(*d)).to_array();
            }
        }
        // Normals follow the cofactor matrix: the inverse transpose without its
        // division, so a millimetre scale does not underflow.
        let linear = DMat3::from_mat4(m.as_dmat4());
        let det = linear.determinant();
        if !self.normals.is_empty() {
            let (x, y, z) = (linear.x_axis, linear.y_axis, linear.z_axis);
            let sign = if det < 0. { -1.0 } else { 1.0 };
            let normal = DMat3::from_cols(y.cross(z), z.cross(x), x.cross(y)) * sign;
            for n in &mut self.normals {
                *n = (normal * Vec3::from_array(*n).as_dvec3())
                    .normalize_or_zero()
                    .as_vec3()
                    .to_array();
            }
        }
        if det < 0. {
            for face in self.face_offsets.windows(2) {
                let (start, end) = (face[0] as usize + 1, face[1] as usize);
                if start < end {
                    self.corners[start..end].reverse();
                    if !self.normals.is_empty() {
                        self.normals[start..end].reverse();
                    }
                    if !self.uvs.is_empty() {
                        self.uvs[start..end].reverse();
                    }
                    for (_, uvs) in &mut self.extra_uvs {
                        if uvs.len() == self.corners.len() {
                            uvs[start..end].reverse();
                        }
                    }
                    for (_, cols) in &mut self.colors {
                        if cols.len() == self.corners.len() {
                            cols[start..end].reverse();
                        }
                    }
                }
            }
        }
    }

    /// Geometric normal of a face (Newell), unit length or zero.
    pub fn face_normal(&self, face: std::ops::Range<usize>) -> Vec3 {
        let ring = &self.corners[face];
        let mut n = Vec3::ZERO;
        for (i, &a) in ring.iter().enumerate() {
            let a = Vec3::from_array(self.positions[a as usize]);
            let b = Vec3::from_array(self.positions[ring[(i + 1) % ring.len()] as usize]);
            n += Vec3::new(
                (a.y - b.y) * (a.z + b.z),
                (a.z - b.z) * (a.x + b.x),
                (a.x - b.x) * (a.y + b.y),
            );
        }
        n.normalize_or_zero()
    }

    /// Reject what no format may carry and drop what no mesh may hold: a face
    /// with fewer than three distinct vertices.
    pub fn sanitize(&mut self) -> Result<usize, String> {
        if self.positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("mesh '{}' has a non-finite position", self.name));
        }
        if self.transform.iter().any(|v| !v.is_finite()) {
            return Err(format!("mesh '{}' has a non-finite transform", self.name));
        }
        if self.normals.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("mesh '{}' has a non-finite normal", self.name));
        }
        if self.slots.is_empty() {
            self.face_slots.clear();
        } else if let Some(slot) = self
            .face_slots
            .iter()
            .find(|&&slot| slot as usize >= self.slots.len())
        {
            return Err(format!(
                "mesh '{}' uses material slot {slot} of {}",
                self.name,
                self.slots.len()
            ));
        }
        for n in &mut self.normals {
            *n = Vec3::from_array(*n)
                .as_dvec3()
                .normalize_or_zero()
                .as_vec3()
                .to_array();
        }
        if self.face_offsets.is_empty() && !self.corners.is_empty() {
            return Err(format!("mesh '{}' has corners without faces", self.name));
        }
        if self.face_offsets.first().is_some_and(|&first| first != 0)
            || self.face_offsets.windows(2).any(|pair| pair[1] < pair[0])
            || self
                .face_offsets
                .last()
                .is_some_and(|&end| end as usize != self.corners.len())
        {
            return Err(format!("mesh '{}' has invalid face offsets", self.name));
        }
        if self
            .corners
            .iter()
            .any(|&v| v as usize >= self.positions.len())
        {
            return Err(format!(
                "mesh '{}' indexes a vertex it has not got",
                self.name
            ));
        }
        for (what, len) in [("normal", self.normals.len()), ("UV", self.uvs.len())] {
            if len != 0 && len != self.corners.len() {
                return Err(format!(
                    "mesh '{}' has {len} {what}s for {} corners",
                    self.name,
                    self.corners.len()
                ));
            }
        }
        if !self.face_slots.is_empty() && self.face_slots.len() != self.face_count() {
            return Err(format!(
                "mesh '{}' has material indices for another face count",
                self.name
            ));
        }
        if self.uvs.iter().flatten().any(|v| !v.is_finite()) {
            return Err(format!("mesh '{}' has a non-finite UV", self.name));
        }
        let mut kept = Mesh::named(std::mem::take(&mut self.name));
        let mut dropped = 0;
        for (index, face) in self.faces().enumerate() {
            let ring = &self.corners[face.clone()];
            // A long ring is checked through a set, not against itself.
            let distinct = ring.len() >= 3
                && if ring.len() > 32 {
                    let mut seen = std::collections::HashSet::with_capacity(ring.len());
                    ring.iter().all(|v| seen.insert(*v))
                } else {
                    ring.iter().enumerate().all(|(i, v)| !ring[..i].contains(v))
                };
            if !distinct {
                dropped += 1;
                continue;
            }
            kept.push_face(ring);
            if !self.normals.is_empty() {
                kept.normals.extend_from_slice(&self.normals[face.clone()]);
            }
            if !self.uvs.is_empty() {
                kept.uvs.extend_from_slice(&self.uvs[face]);
            }
            if !self.face_slots.is_empty() {
                kept.face_slots.push(self.face_slots[index]);
            }
        }
        kept.transform = self.transform;
        kept.positions = std::mem::take(&mut self.positions);
        kept.edges = std::mem::take(&mut self.edges);
        kept.slots = std::mem::take(&mut self.slots);
        kept.skin = self.skin;
        kept.weights = std::mem::take(&mut self.weights);
        kept.morph_targets = std::mem::take(&mut self.morph_targets);
        kept.variant_materials = std::mem::take(&mut self.variant_materials);
        if dropped == 0 {
            kept.extra_uvs = std::mem::take(&mut self.extra_uvs);
            kept.colors = std::mem::take(&mut self.colors);
            kept.custom_attrs = std::mem::take(&mut self.custom_attrs);
        }
        *self = kept;
        Ok(dropped)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection {
    /// The vertical field of view in radians.
    Perspective { yfov: f32 },
    /// Half the view's width and height.
    Orthographic { xmag: f32, ymag: f32 },
}

/// A camera looking down its local -Z with +Y up, as glTF and Blender agree.
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub name: String,
    /// Object to world, three rows of four.
    pub transform: [f32; 12],
    pub projection: Projection,
    pub near: f32,
    pub far: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightKind {
    Point,
    Sun,
    /// Cone half-angles in radians.
    Spot {
        inner: f32,
        outer: f32,
    },
    /// A lit surface; only FBX carries one.
    Area,
}

/// A node with no mesh, camera or light: a glTF empty, kept so a skeleton
/// or clip library can round-trip without a skinned mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct Empty {
    pub name: String,
    /// Object to world, three rows of four.
    pub transform: [f32; 12],
}

/// A light shining down its local -Z.
#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    pub name: String,
    /// Object to world, three rows of four.
    pub transform: [f32; 12],
    pub kind: LightKind,
    pub color: [f32; 3],
    /// Candela for a point or spot light, lux for a sun.
    pub intensity: f32,
    pub range: Option<f32>,
}

/// Per position of a mesh, the joints that hold it and by how much.
pub type Weights = Vec<Vec<(u32, f32)>>;

/// A bone of a skin at rest, in world space.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    pub name: String,
    pub head: [f32; 3],
    pub tail: [f32; 3],
    /// Index of the parent joint in the skin.
    pub parent: Option<usize>,
    /// The joint's own axes at rest, where they are not those of the bone.
    pub axes: Option<[f32; 4]>,
}

/// The joints a skinned mesh's weights name by index.
#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    pub name: String,
    pub joints: Vec<Joint>,
}

/// The object a motion moves, by its index in the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Mesh(usize),
    Camera(usize),
    Light(usize),
    Empty(usize),
}

/// An object's world transform at each whole frame from `first_frame` on.
#[derive(Clone, Debug, PartialEq)]
pub struct Motion {
    /// Index into [`Model::animations`].
    pub animation: usize,
    pub target: Target,
    pub first_frame: i32,
    /// Object to world, three rows of four, one per frame.
    pub transforms: Vec<[f32; 12]>,
}

/// One bone's pose animation over whole frames from `first_frame` on.
/// `transforms` are world-space bone matrices in Blender Z-up coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct BoneMotion {
    pub animation: usize,
    pub skin: usize,
    pub joint: usize,
    pub first_frame: i32,
    pub transforms: Vec<[f32; 12]>,
}

/// One morph target's weight animation over whole frames from `first_frame` on.
#[derive(Clone, Debug, PartialEq)]
pub struct MorphMotion {
    pub animation: usize,
    pub mesh: usize,
    pub target: usize,
    pub first_frame: i32,
    pub weights: Vec<f32>,
}

/// Three rows of four from a column-major matrix.
pub fn rows(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array();
    [
        c[0], c[4], c[8], c[12], c[1], c[5], c[9], c[13], c[2], c[6], c[10], c[14],
    ]
}

/// The column-major matrix of three rows of four.
pub fn matrix(t: &[f32; 12]) -> Mat4 {
    Mat4::from_cols_array(&[
        t[0], t[4], t[8], 0., t[1], t[5], t[9], 0., t[2], t[6], t[10], 0., t[3], t[7], t[11], 1.,
    ])
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Model {
    pub meshes: Vec<Mesh>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
    pub empties: Vec<Empty>,
    pub skins: Vec<Skin>,
    /// The name of each animation the motions belong to; the first is the
    /// one the objects play.
    pub animations: Vec<String>,
    pub motions: Vec<Motion>,
    pub bone_motions: Vec<BoneMotion>,
    pub morph_motions: Vec<MorphMotion>,
    pub variants: Vec<String>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub warnings: Vec<String>,
    /// Material index by name, for [`Model::material`].
    pub(super) by_name: std::collections::HashMap<String, usize>,
}

impl Model {
    /// The material's index, added when the name is new.
    pub fn material(&mut self, name: &str) -> usize {
        // Materials are also pushed directly: the index follows them.
        if self.by_name.len() != self.materials.len() {
            self.by_name.clear();
            for (index, material) in self.materials.iter().enumerate() {
                self.by_name.entry(material.name.clone()).or_insert(index);
            }
        }
        if let Some(&index) = self.by_name.get(name) {
            return index;
        }
        self.materials.push(Material::named(name));
        self.by_name
            .insert(name.to_owned(), self.materials.len() - 1);
        self.materials.len() - 1
    }

    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(Mesh::triangle_count).sum()
    }

    pub fn vertex_count(&self) -> usize {
        self.meshes.iter().map(|mesh| mesh.positions.len()).sum()
    }

    pub fn sanitize(&mut self) -> Result<(), String> {
        if let Some(material) = self
            .materials
            .iter()
            .find(|m| m.images().any(|t| t >= self.textures.len()))
        {
            return Err(format!(
                "material '{}' names a texture the file has not got",
                material.name
            ));
        }
        for mesh in &mut self.meshes {
            let dropped = mesh.sanitize()?;
            if dropped > 0 {
                self.warnings.push(format!(
                    "{}: dropped {dropped} face(s) with fewer than three distinct vertices",
                    mesh.name
                ));
            }
            if let Some(slot) = mesh
                .slots
                .iter()
                .flatten()
                .find(|&&m| m >= self.materials.len())
            {
                return Err(format!(
                    "mesh '{}' names material {slot}, which the file has not got",
                    mesh.name
                ));
            }
        }
        Ok(())
    }
}

/// glTF, OBJ and FBX Y-up to Blender Z-up: (x, y, z) becomes (x, -z, y).
pub fn y_up_to_z_up() -> Mat4 {
    Mat4::from_cols_array(&[
        1., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 1.,
    ])
}

/// Blender Z-up to Y-up: (x, y, z) becomes (x, z, -y).
pub fn z_up_to_y_up() -> Mat4 {
    y_up_to_z_up().transpose()
}
