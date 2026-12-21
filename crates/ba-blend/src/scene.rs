//! Typed scene objects, cameras, lights and worlds over SDNA values.
//!
//! All records are snapshots copied from the file; edits go through the
//! fixed-size transform setters on [`Blend`].

use crate::{Blend, Endian, Error, Result, Value};
use std::collections::HashSet;
use std::fmt;

mod instances;
pub use instances::{Collection, Instance, InstanceLimits, InstanceMode, LinkedFiles};

/// 4x4 matrix in Blender's stored row-major layout: translation is row 3
/// (`m[3][0..3]`) and points are transformed as row vectors `p * m`.
pub type Mat4 = [[f32; 4]; 4];

/// Identity transform in [`Mat4`] layout.
pub fn mat4_identity() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Standard row-vector product of two [`Mat4`] values.
pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j];
        }
    }
    out
}

/// Apply an affine [`Mat4`] to a point.
pub fn mat4_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        p[0] * m[0][0] + p[1] * m[1][0] + p[2] * m[2][0] + m[3][0],
        p[0] * m[0][1] + p[1] * m[1][1] + p[2] * m[2][1] + m[3][1],
        p[0] * m[0][2] + p[1] * m[1][2] + p[2] * m[2][2] + m[3][2],
    ]
}

/// Translation stored in row 3 of a [`Mat4`].
pub fn mat4_translation(m: &Mat4) -> [f32; 3] {
    [m[3][0], m[3][1], m[3][2]]
}

/// Build a local matrix from XYZ Euler rotation (radians), scale and location.
pub fn mat4_from_trs(loc: [f32; 3], rot: [f32; 3], scale: [f32; 3]) -> Mat4 {
    local_from_parts(loc, scale, euler_matrix(rot, 1))
}

type Mat3 = [[f32; 3]; 3];

fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0f32; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn local_from_parts(loc: [f32; 3], scale: [f32; 3], rot: Mat3) -> Mat4 {
    let mut m = [[0.0f32; 4]; 4];
    for (i, row) in m.iter_mut().take(3).enumerate() {
        for (j, cell) in row.iter_mut().take(3).enumerate() {
            *cell = scale[i] * rot[i][j];
        }
    }
    m[3][0] = loc[0];
    m[3][1] = loc[1];
    m[3][2] = loc[2];
    m[3][3] = 1.0;
    m
}

fn euler_matrix(rot: [f32; 3], mode: i32) -> Mat3 {
    let (axes, parity) = match mode {
        2 => ([0usize, 2, 1], true), // XZY
        3 => ([1, 0, 2], true),      // YXZ
        4 => ([1, 2, 0], false),     // YZX
        5 => ([2, 0, 1], false),     // ZXY
        6 => ([2, 1, 0], true),      // ZYX
        _ => ([0, 1, 2], false),     // XYZ (ROT_MODE_EUL)
    };
    let (i, j, k) = (axes[0], axes[1], axes[2]);
    let (ti, tj, th) = if parity {
        (-f64::from(rot[i]), -f64::from(rot[j]), -f64::from(rot[k]))
    } else {
        (f64::from(rot[i]), f64::from(rot[j]), f64::from(rot[k]))
    };
    let (si, ci) = ti.sin_cos();
    let (sj, cj) = tj.sin_cos();
    let (sh, ch) = th.sin_cos();
    let cc = ci * ch;
    let cs = ci * sh;
    let sc = si * ch;
    let ss = si * sh;
    let mut m = [[0.0f32; 3]; 3];
    m[i][i] = (cj * ch) as f32;
    m[j][i] = (sj * sc - cs) as f32;
    m[k][i] = (sj * cc + ss) as f32;
    m[i][j] = (cj * sh) as f32;
    m[j][j] = (sj * ss + cc) as f32;
    m[k][j] = (sj * cs - sc) as f32;
    m[i][k] = (-sj) as f32;
    m[j][k] = (cj * si) as f32;
    m[k][k] = (cj * ci) as f32;
    m
}

fn quat_matrix(q: [f32; 4]) -> Mat3 {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let n = if norm.is_finite() && norm > 1.0e-12 {
        [
            f64::from(q[0] / norm),
            f64::from(q[1] / norm),
            f64::from(q[2] / norm),
            f64::from(q[3] / norm),
        ]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    };
    let s = std::f64::consts::SQRT_2;
    let q0 = s * n[0];
    let q1 = s * n[1];
    let q2 = s * n[2];
    let q3 = s * n[3];
    let qda = q0 * q1;
    let qdb = q0 * q2;
    let qdc = q0 * q3;
    let qaa = q1 * q1;
    let qab = q1 * q2;
    let qac = q1 * q3;
    let qbb = q2 * q2;
    let qbc = q2 * q3;
    let qcc = q3 * q3;
    [
        [
            (1.0 - qbb - qcc) as f32,
            (qdc + qab) as f32,
            (-qdb + qac) as f32,
        ],
        [
            (-qdc + qab) as f32,
            (1.0 - qaa - qcc) as f32,
            (qda + qbc) as f32,
        ],
        [
            (qdb + qac) as f32,
            (-qda + qbc) as f32,
            (1.0 - qaa - qbb) as f32,
        ],
    ]
}

fn axis_angle_matrix(axis: [f32; 3], angle: f32) -> Mat3 {
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if !len.is_finite() || len <= 1.0e-12 || angle == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let half = angle * 0.5;
    let s = half.sin() / len;
    quat_matrix([half.cos(), axis[0] * s, axis[1] * s, axis[2] * s])
}

fn floats_or<const N: usize>(v: Value<'_>, name: &str, default: [f32; N]) -> [f32; N] {
    if v.field(name).is_some() {
        v.floats::<N>(name)
    } else {
        default
    }
}

fn float_or(v: Value<'_>, name: &str, default: f32) -> f32 {
    if v.field(name).is_some() {
        v.float(name)
    } else {
        default
    }
}

fn f32_any(v: Value<'_>, names: &[&str], default: f32) -> f32 {
    for name in names {
        if let Some(f) = v.field(name) {
            return f.floats::<1>("")[0];
        }
    }
    default
}

fn int_any(v: Value<'_>, names: &[&str], default: i64) -> i64 {
    for name in names {
        if let Some(f) = v.field(name) {
            return f.int("");
        }
    }
    default
}

fn read_rotation(v: Value<'_>, delta: bool) -> Mat3 {
    let mode = if v.field("rotmode").is_some() {
        v.int("rotmode") as i32
    } else {
        1
    };
    if mode == 0 {
        let q = if delta {
            floats_or::<4>(v, "dquat", [1.0, 0.0, 0.0, 0.0])
        } else {
            floats_or::<4>(v, "quat", [1.0, 0.0, 0.0, 0.0])
        };
        quat_matrix(q)
    } else if mode < 0 {
        let axis = if delta {
            floats_or::<3>(v, "drotAxis", [0.0, 1.0, 0.0])
        } else {
            floats_or::<3>(v, "rotAxis", [0.0, 1.0, 0.0])
        };
        let angle = if delta {
            float_or(v, "drotAngle", 0.0)
        } else {
            float_or(v, "rotAngle", 0.0)
        };
        axis_angle_matrix(axis, angle)
    } else {
        let e = if delta {
            floats_or::<3>(v, "drot", [0.0; 3])
        } else {
            floats_or::<3>(v, "rot", [0.0; 3])
        };
        euler_matrix(e, mode)
    }
}

pub(crate) fn local_matrix(v: Value<'_>) -> Mat4 {
    let loc = floats_or::<3>(v, "loc", [0.0; 3]);
    let dloc = floats_or::<3>(v, "dloc", [0.0; 3]);
    let scale = if v.field("scale").is_some() {
        v.floats::<3>("scale")
    } else if v.field("size").is_some() {
        v.floats::<3>("size")
    } else {
        [1.0; 3]
    };
    let dscale = floats_or::<3>(v, "dscale", [1.0; 3]);
    let rot = mat3_mul(&read_rotation(v, false), &read_rotation(v, true));
    let mut loc = [loc[0] + dloc[0], loc[1] + dloc[1], loc[2] + dloc[2]];
    if !loc.iter().all(|x| x.is_finite()) {
        loc = [0.0; 3];
    }
    let scale = [
        scale[0] * dscale[0],
        scale[1] * dscale[1],
        scale[2] * dscale[2],
    ];
    local_from_parts(loc, scale, rot)
}

pub(crate) fn read_parent_inverse(v: Value<'_>) -> Mat4 {
    let Some(f) = v.field("parentinv") else {
        return mat4_identity();
    };
    let values = f.floats::<16>("");
    if values.iter().all(|x| *x == 0.0) {
        return mat4_identity();
    }
    let mut m = [[0.0f32; 4]; 4];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = values[r * 4 + c];
        }
    }
    m
}

fn world_matrix(blend: &Blend<'_>, v: Value<'_>, path: &mut HashSet<u64>) -> Mat4 {
    // BKE solve_parenting: (parent * parentinv) * local, each entry adding
    // its four products as two pairs like `mul_m4_m4m4`.
    let mul = |a: &Mat4, b: &Mat4| -> Mat4 {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (b[i][0] * a[0][j] + b[i][1] * a[1][j]) + (b[i][2] * a[2][j] + b[i][3] * a[3][j])
            })
        })
    };
    let mut chain = Vec::new();
    let mut current = v;
    let world = loop {
        let local = local_matrix(current);
        let parent = current.ptr("parent");
        let here = current.old();
        if parent == 0 || parent == here || path.contains(&parent) {
            break local;
        }
        let Some(parent_value) = blend.get(parent).filter(|p| p.ty() == "Object") else {
            break local;
        };
        path.insert(here);
        chain.push((local, read_parent_inverse(current)));
        current = parent_value;
    };
    let mut world = world;
    for (local, parent_inverse) in chain.into_iter().rev() {
        world = mul(&mul(&world, &parent_inverse), &local);
    }
    world
}

/// Object type from `Object.type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectType {
    Empty,
    Mesh,
    Curve,
    Surface,
    Font,
    Metaball,
    Light,
    Camera,
    Speaker,
    LightProbe,
    Lattice,
    Armature,
    GreasePencilLegacy,
    Curves,
    PointCloud,
    Volume,
    GreasePencil,
    Other(i16),
}

impl ObjectType {
    /// Decode the stored numeric type.
    pub fn from_raw(raw: i16) -> Self {
        match raw {
            0 => Self::Empty,
            1 => Self::Mesh,
            2 => Self::Curve,
            3 => Self::Surface,
            4 => Self::Font,
            5 => Self::Metaball,
            10 => Self::Light,
            11 => Self::Camera,
            12 => Self::Speaker,
            13 => Self::LightProbe,
            22 => Self::Lattice,
            25 => Self::Armature,
            26 => Self::GreasePencilLegacy,
            27 => Self::Curves,
            28 => Self::PointCloud,
            29 => Self::Volume,
            30 => Self::GreasePencil,
            other => Self::Other(other),
        }
    }

    /// Blender RNA-style type name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "EMPTY",
            Self::Mesh => "MESH",
            Self::Curve => "CURVE",
            Self::Surface => "SURFACE",
            Self::Font => "FONT",
            Self::Metaball => "META",
            Self::Light => "LIGHT",
            Self::Camera => "CAMERA",
            Self::Speaker => "SPEAKER",
            Self::LightProbe => "LIGHT_PROBE",
            Self::Lattice => "LATTICE",
            Self::Armature => "ARMATURE",
            Self::GreasePencilLegacy => "GPENCIL",
            Self::Curves => "CURVES",
            Self::PointCloud => "POINTCLOUD",
            Self::Volume => "VOLUME",
            Self::GreasePencil => "GREASEPENCIL",
            Self::Other(_) => "OTHER",
        }
    }

    /// Stored numeric type.
    pub fn raw(self) -> i16 {
        match self {
            Self::Empty => 0,
            Self::Mesh => 1,
            Self::Curve => 2,
            Self::Surface => 3,
            Self::Font => 4,
            Self::Metaball => 5,
            Self::Light => 10,
            Self::Camera => 11,
            Self::Speaker => 12,
            Self::LightProbe => 13,
            Self::Lattice => 22,
            Self::Armature => 25,
            Self::GreasePencilLegacy => 26,
            Self::Curves => 27,
            Self::PointCloud => 28,
            Self::Volume => 29,
            Self::GreasePencil => 30,
            Self::Other(v) => v,
        }
    }
}

impl ObjectType {
    fn eq_name(self, other: &str) -> bool {
        let upper = other.to_ascii_uppercase();
        self.as_str().eq_ignore_ascii_case(other)
            || (matches!(self, Self::Light) && upper == "LAMP")
            || (matches!(self, Self::Metaball) && upper == "MBALL")
    }
}

impl PartialEq<&str> for ObjectType {
    fn eq(&self, other: &&str) -> bool {
        self.eq_name(other)
    }
}

impl PartialEq<str> for ObjectType {
    fn eq(&self, other: &str) -> bool {
        self.eq_name(other)
    }
}

impl fmt::Display for ObjectType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Object display/render visibility flags from `Object.visibility_flag`
/// (stored as `restrictflag` in older 5.x files).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Visibility {
    pub hide_viewport: bool,
    pub hide_select: bool,
    pub hide_render: bool,
    pub hide_camera: bool,
    pub hide_diffuse: bool,
    pub hide_glossy: bool,
    pub hide_transmission: bool,
    pub hide_volume_scatter: bool,
    pub hide_shadow: bool,
    pub holdout: bool,
    pub shadow_catcher: bool,
    pub hide_probe_volume: bool,
    pub hide_probe_cubemap: bool,
    pub hide_probe_planar: bool,
    pub hide_surface_pick: bool,
    pub hide_raycast: bool,
}

impl Visibility {
    fn from_bits(bits: i64) -> Self {
        let bit = |n: u32| (bits & (1i64 << n)) != 0;
        Self {
            hide_viewport: bit(0),
            hide_select: bit(1),
            hide_render: bit(2),
            hide_camera: bit(3),
            hide_diffuse: bit(4),
            hide_glossy: bit(5),
            hide_transmission: bit(6),
            hide_volume_scatter: bit(7),
            hide_shadow: bit(8),
            holdout: bit(9),
            shadow_catcher: bit(10),
            hide_probe_volume: bit(11),
            hide_probe_cubemap: bit(12),
            hide_probe_planar: bit(13),
            hide_surface_pick: bit(14),
            hide_raycast: bit(15),
        }
    }

    /// Not hidden in the viewport.
    pub fn viewport(self) -> bool {
        !self.hide_viewport
    }

    /// Not hidden in renders.
    pub fn render(self) -> bool {
        !self.hide_render
    }

    /// Visible to camera rays unless it is a holdout.
    pub fn camera(self) -> bool {
        !self.hide_camera && !self.holdout
    }
}

/// One resolved object material slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialSlot {
    pub index: usize,
    /// Material ID address, or 0 for an empty slot.
    pub material: u64,
    pub name: String,
    /// True when the slot is linked to the object rather than its data.
    pub linked_to_object: bool,
}

impl MaterialSlot {
    pub fn is_empty(&self) -> bool {
        self.material == 0
    }
}

fn read_material_slots(blend: &Blend<'_>, v: Value<'_>) -> Vec<MaterialSlot> {
    let totcol = v.int("totcol");
    if totcol <= 0 {
        return Vec::new();
    }
    let obj_ptrs: Vec<u64> = v.pointers("mat").collect();
    let matbits = v.data("matbits").unwrap_or_default();
    let data_value = v.follow("data");
    let data_ptrs: Vec<u64> = data_value
        .map(|d| d.pointers("mat").collect())
        .unwrap_or_default();
    let available = obj_ptrs.len().max(data_ptrs.len()).max(matbits.len());
    let count = usize::try_from(totcol).unwrap_or(available).min(available);
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let obj_mat = obj_ptrs.get(index).copied().unwrap_or(0);
        let data_mat = data_ptrs.get(index).copied().unwrap_or(0);
        let linked = matbits.get(index).copied().unwrap_or(0) != 0;
        let material = if linked { obj_mat } else { data_mat };
        let name = if material == 0 {
            String::new()
        } else {
            blend
                .get(material)
                .map(|m| m.id_name().to_string())
                .unwrap_or_default()
        };
        out.push(MaterialSlot {
            index,
            material,
            name,
            linked_to_object: linked,
        });
    }
    out
}

/// Concise modifier summary with common settings decoded when present.
#[derive(Debug, Clone, PartialEq)]
pub struct ModifierSummary {
    /// Address of the modifier record.
    pub old: u64,
    pub name: String,
    /// Modifier type name, e.g. `SUBSURF`, `ARRAY`, `MIRROR`.
    pub kind: String,
    /// Alias of [`Self::kind`].
    pub ty: String,
    pub type_id: i32,
    pub mode: u32,
    /// Viewport and render evaluation are both enabled.
    pub enabled: bool,
    pub show_viewport: bool,
    pub show_render: bool,
    pub show_in_editmode: bool,
    pub show_on_cage: bool,
    pub persistent_uid: i32,
    pub error: String,
    /// Object target for modifiers that reference one.
    pub target: Option<u64>,
    /// Node group for a geometry-nodes modifier.
    pub node_group: Option<u64>,
    /// Subdivision levels (viewport) for SUBSURF.
    pub levels: Option<u32>,
    /// Subdivision levels (render) for SUBSURF.
    pub render_levels: Option<u32>,
    /// True for simple (non-Catmull-Clark) subdivision.
    pub simple: bool,
    /// Duplicate count for ARRAY.
    pub count: Option<u32>,
    /// Bevel width for BEVEL.
    pub width: Option<f32>,
    /// Bevel segments for BEVEL.
    pub segments: Option<u32>,
    /// Thickness for SOLIDIFY.
    pub thickness: Option<f32>,
    /// Relative/constant offset vector for ARRAY.
    pub offset: Option<[f32; 3]>,
    /// Enabled mirror axes (X, Y, Z) for MIRROR.
    pub axes: Option<[bool; 3]>,
    /// Mirror clipping flag.
    pub clipping: bool,
}

pub type Modifier = ModifierSummary;

fn modifier_kind(id: i32) -> &'static str {
    match id {
        1 => "SUBSURF",
        2 => "LATTICE",
        3 => "CURVE",
        4 => "BUILD",
        5 => "MIRROR",
        6 => "DECIMATE",
        7 => "WAVE",
        8 => "ARMATURE",
        9 => "HOOK",
        10 => "SOFT_BODY",
        11 => "BOOLEAN",
        12 => "ARRAY",
        13 => "EDGE_SPLIT",
        14 => "DISPLACE",
        15 => "UV_PROJECT",
        16 => "SMOOTH",
        17 => "CAST",
        18 => "MESH_DEFORM",
        19 => "PARTICLE_SYSTEM",
        20 => "PARTICLE_INSTANCE",
        21 => "EXPLODE",
        22 => "CLOTH",
        23 => "COLLISION",
        24 => "BEVEL",
        25 => "SHRINKWRAP",
        26 => "FLUID_SIM",
        27 => "MASK",
        28 => "SIMPLE_DEFORM",
        29 => "MULTIRES",
        30 => "SURFACE",
        32 => "SHAPE_KEY",
        33 => "SOLIDIFY",
        34 => "SCREW",
        35 => "WARP",
        36 => "WEIGHT_VG_EDIT",
        37 => "WEIGHT_VG_MIX",
        38 => "WEIGHT_VG_PROXIMITY",
        39 => "OCEAN",
        40 => "DYNAMIC_PAINT",
        41 => "REMESH",
        42 => "SKIN",
        43 => "LAPLACIAN_SMOOTH",
        44 => "TRIANGULATE",
        45 => "UV_WARP",
        46 => "MESH_CACHE",
        47 => "LAPLACIAN_DEFORM",
        48 => "WIREFRAME",
        49 => "DATA_TRANSFER",
        50 => "NORMAL_EDIT",
        51 => "CORRECTIVE_SMOOTH",
        52 => "MESH_SEQUENCE_CACHE",
        53 => "SURFACE_DEFORM",
        54 => "WEIGHTED_NORMAL",
        55 => "WELD",
        56 => "FLUID",
        57 => "NODES",
        58 => "MESH_TO_VOLUME",
        59 => "VOLUME_DISPLACE",
        60 => "VOLUME_TO_MESH",
        61 => "GP_OPACITY",
        62 => "GP_SUBDIV",
        63 => "GP_COLOR",
        64 => "GP_TINT",
        65 => "GP_SMOOTH",
        66 => "GP_OFFSET",
        67 => "GP_NOISE",
        68 => "GP_MIRROR",
        69 => "GP_THICKNESS",
        70 => "GP_LATTICE",
        71 => "GP_DASH",
        72 => "GP_MULTIPLY",
        73 => "GP_LENGTH",
        74 => "GP_WEIGHT_ANGLE",
        75 => "GP_ARRAY",
        76 => "GP_WEIGHT_PROXIMITY",
        77 => "GP_HOOK",
        78 => "GP_LINEART",
        79 => "GP_ARMATURE",
        80 => "GP_TIME",
        81 => "GP_ENVELOPE",
        82 => "GP_OUTLINE",
        83 => "GP_SHRINKWRAP",
        84 => "GP_BUILD",
        85 => "GP_SIMPLIFY",
        86 => "GP_TEXTURE",
        _ => "OTHER",
    }
}

fn modifier_f32(v: Value<'_>, name: &str) -> Option<f32> {
    v.field(name).map(|f| f.floats::<1>("")[0])
}

fn modifier_i64(v: Value<'_>, name: &str) -> Option<i64> {
    v.field(name).map(|f| f.int(""))
}

fn modifier_ptr(v: Value<'_>, name: &str) -> Option<u64> {
    let p = v.ptr(name);
    if p == 0 { None } else { Some(p) }
}

fn modifier_summary(v: Value<'_>) -> ModifierSummary {
    let base = v.field("modifier").unwrap_or(v);
    let name = base.string("name").to_string();
    let type_id = base.int("type") as i32;
    let kind = modifier_kind(type_id).to_string();
    let mode = base.int("mode") as u32;
    let temporary = mode & (1u32 << 31) != 0;
    let show_viewport = !temporary && (mode & 1 != 0);
    let show_render = !temporary && (mode & 2 != 0);
    let show_in_editmode = mode & 4 != 0;
    let show_on_cage = mode & 8 != 0;
    let persistent_uid = base.int("persistent_uid") as i32;
    let error = base.string("error").to_string();
    let target = match kind.as_str() {
        "MIRROR" => modifier_ptr(v, "mirror_ob"),
        "NODES" => None,
        _ => modifier_ptr(v, "object"),
    };
    let node_group = if kind == "NODES" {
        modifier_ptr(v, "node_group")
    } else {
        None
    };
    let levels = if kind == "SUBSURF" {
        modifier_i64(v, "levels").map(|x| x.clamp(0, u32::MAX as i64) as u32)
    } else {
        None
    };
    let render_levels = if kind == "SUBSURF" {
        modifier_i64(v, "renderLevels")
            .or_else(|| modifier_i64(v, "render_levels"))
            .map(|x| x.clamp(0, u32::MAX as i64) as u32)
    } else {
        None
    };
    let simple = kind == "SUBSURF" && modifier_i64(v, "subdivType").unwrap_or(0) == 1;
    let count = if kind == "ARRAY" {
        modifier_i64(v, "count").map(|x| x.clamp(0, u32::MAX as i64) as u32)
    } else {
        None
    };
    let width = if kind == "BEVEL" {
        modifier_f32(v, "value")
    } else {
        None
    };
    let segments = if kind == "BEVEL" {
        modifier_i64(v, "res").map(|x| x.clamp(0, u32::MAX as i64) as u32)
    } else {
        None
    };
    let thickness = if kind == "SOLIDIFY" {
        modifier_f32(v, "thickness").or_else(|| modifier_f32(v, "offset"))
    } else {
        None
    };
    let offset = if kind == "ARRAY" {
        v.field("offset").map(|f| f.floats::<3>(""))
    } else {
        None
    };
    let (axes, clipping) = if kind == "MIRROR" {
        let flag = modifier_i64(v, "flag").unwrap_or(0);
        (
            Some([
                flag & (1 << 3) != 0,
                flag & (1 << 4) != 0,
                flag & (1 << 5) != 0,
            ]),
            flag & 1 != 0,
        )
    } else {
        (None, false)
    };
    ModifierSummary {
        old: v.old(),
        name,
        kind: kind.clone(),
        ty: kind,
        type_id,
        mode,
        enabled: show_viewport && show_render,
        show_viewport,
        show_render,
        show_in_editmode,
        show_on_cage,
        persistent_uid,
        error,
        target,
        node_group,
        levels,
        render_levels,
        simple,
        count,
        width,
        segments,
        thickness,
        offset,
        axes,
        clipping,
    }
}

fn read_modifiers(v: Value<'_>) -> Vec<ModifierSummary> {
    v.list("modifiers").map(modifier_summary).collect()
}

/// Typed object record copied from an `OB` block.
///
/// `matrix_world` is evaluated from stored location, rotation, scale, delta
/// transforms, object parent and `parentinv` in that order; constraints,
/// drivers, animation, modifiers and bone/vertex/curve parent spaces are not
/// evaluated (non-object parent spaces fall back to the parent's world matrix).
#[derive(Debug, Clone)]
pub struct Object {
    pub old: u64,
    pub name: String,
    pub kind: String,
    pub ty: ObjectType,
    pub object_type: i32,
    pub parent: Option<u64>,
    /// Raw parent address (0 when unparented).
    pub parent_old: u64,
    pub matrix_world: Mat4,
    pub loc: [f32; 3],
    pub rot: [f32; 3],
    pub quat: [f32; 4],
    pub scale: [f32; 3],
    pub rotmode: i32,
    pub visibility: Visibility,
    pub hide_viewport: bool,
    pub hide_select: bool,
    pub hide_render: bool,
    pub hide_camera: bool,
    pub holdout: bool,
    pub shadow_catcher: bool,
    /// Visible in both viewport and render.
    pub visible: bool,
    /// Effective data block address. Collection-instancing Empties use
    /// their collection ID instead of the null `Object.data` pointer.
    /// Use `Value::ptr("data")` for the exact authored pointer.
    pub data: u64,
    pub data_name: Option<String>,
    pub material_slots: Vec<MaterialSlot>,
    pub modifiers: Vec<ModifierSummary>,
    /// Raw Object.transflag bits (e.g. collection instancing).
    pub transflag: i16,
    /// Raw Object.duplicator_visibility_flag bits.
    pub duplicator_visibility_flag: u8,
    /// Object.instance_collection address, or 0.
    pub instance_collection: u64,
    /// Legacy Object.instance_type, or -1 when the field is absent.
    pub instance_type: i32,
}

impl Object {
    fn from_value(blend: &Blend<'_>, v: Value<'_>) -> Self {
        let old = v.old();
        let name = v.id_name().to_string();
        let raw_type = v.int("type") as i16;
        let ty = ObjectType::from_raw(raw_type);
        let kind = ty.as_str().to_string();
        let parent_ptr = v.ptr("parent");
        let parent = if parent_ptr == 0 {
            None
        } else {
            Some(parent_ptr)
        };
        let loc = floats_or::<3>(v, "loc", [0.0; 3]);
        let rot = floats_or::<3>(v, "rot", [0.0; 3]);
        let quat = floats_or::<4>(v, "quat", [1.0, 0.0, 0.0, 0.0]);
        let scale = if v.field("scale").is_some() {
            v.floats::<3>("scale")
        } else if v.field("size").is_some() {
            v.floats::<3>("size")
        } else {
            [1.0; 3]
        };
        let rotmode = int_any(v, &["rotmode"], 1) as i32;
        let raw_bits = if v.field("visibility_flag").is_some() {
            v.int("visibility_flag")
        } else {
            v.int("restrictflag")
        };
        let visibility = if file_version(blend) < (300, 17) {
            let mut vis = Visibility::from_bits(raw_bits & 7);
            let props = v.follow("id.properties");
            let find_group = |gname: &str| {
                props.and_then(|root| {
                    root.list("data.group")
                        .find(|p| p.int("type") == 6 && p.string("name") == gname)
                })
            };
            let prop_bool = |grp: Option<Value<'_>>, key: &str, default: bool| -> bool {
                grp.and_then(|g| g.list("data.group").find(|p| p.string("name") == key))
                    .map_or(default, |p| p.int("data.val") != 0)
            };
            let cvis = find_group("cycles_visibility");
            if cvis.is_some() {
                vis.hide_camera = !prop_bool(cvis, "camera", true);
                vis.hide_diffuse = !prop_bool(cvis, "diffuse", true);
                vis.hide_glossy = !prop_bool(cvis, "glossy", true);
                vis.hide_transmission = !prop_bool(cvis, "transmission", true);
                vis.hide_volume_scatter = !prop_bool(cvis, "scatter", true);
                vis.hide_shadow = !prop_bool(cvis, "shadow", true);
            }
            let cobj = find_group("cycles");
            if cobj.is_some() {
                vis.holdout = prop_bool(cobj, "is_holdout", false);
                vis.shadow_catcher = prop_bool(cobj, "is_shadow_catcher", false);
            }
            if raw_type == 10 {
                vis.hide_camera = true;
                vis.shadow_catcher = true;
            }
            vis
        } else {
            Visibility::from_bits(raw_bits)
        };
        let visible = visibility.viewport() && visibility.render();
        let data = v.ptr("data");
        let data_name = if data == 0 {
            None
        } else {
            blend
                .get(data)
                .map(|d| d.id_name().to_string())
                .filter(|n| !n.is_empty())
        };
        let material_slots = read_material_slots(blend, v);
        let modifiers = read_modifiers(v);
        let transflag = int_any(v, &["transflag"], 0) as i16;
        let duplicator_visibility_flag = if file_version(blend) < (280, 4) {
            const PART_DRAW_EMITTER: i64 = 1 << 3;
            let mut systems = v.list("particlesystem").peekable();
            let emitter = systems.peek().is_some().then(|| {
                systems.any(|psys| {
                    psys.follow("part")
                        .is_some_and(|part| part.int("draw") & PART_DRAW_EMITTER != 0)
                })
            });
            legacy_instancer_visibility(emitter, transflag)
        } else {
            int_any(v, &["duplicator_visibility_flag"], 3) as u8
        };
        let instance_collection = ["instance_collection", "dup_group", "dupli_group"]
            .into_iter()
            .map(|name| v.ptr(name))
            .find(|&ptr| ptr != 0)
            .unwrap_or(0);
        // Keep distinct collection prototypes distinct when a sidecar
        // groups geometry by data ID. These are never Mesh IDs: both
        // fixed-position writes and topology replacement must reject them.
        let data = if ty == ObjectType::Empty
            && data == 0
            && transflag & instances::OB_DUPLICOLLECTION != 0
        {
            instance_collection
        } else {
            data
        };
        let instance_type = if v.field("instance_type").is_some() {
            v.int("instance_type") as i32
        } else {
            -1
        };
        let mut path = HashSet::new();
        let matrix_world = world_matrix(blend, v, &mut path);
        Self {
            old,
            name,
            kind,
            ty,
            object_type: i32::from(raw_type),
            parent,
            parent_old: parent_ptr,
            matrix_world,
            loc,
            rot,
            quat,
            scale,
            rotmode,
            visibility,
            hide_viewport: visibility.hide_viewport,
            hide_select: visibility.hide_select,
            hide_render: visibility.hide_render,
            hide_camera: visibility.hide_camera,
            holdout: visibility.holdout,
            shadow_catcher: visibility.shadow_catcher,
            visible,
            data,
            data_name,
            material_slots,
            modifiers,
            transflag,
            duplicator_visibility_flag,
            instance_collection,
            instance_type,
        }
    }

    /// True for an Empty that Blender expands as a collection instance.
    pub fn is_collection_instance(&self) -> bool {
        self.object_type == 0
            && self.instance_collection != 0
            && self.transflag & instances::OB_DUPLICOLLECTION != 0
            && (self.instance_type < 0 || self.instance_type == 3)
    }
}

/// Camera sensor fit mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SensorFit {
    Auto,
    Horizontal,
    Vertical,
}

impl SensorFit {
    fn from_raw(raw: i64) -> Self {
        match raw {
            1 => Self::Horizontal,
            2 => Self::Vertical,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Horizontal => "HORIZONTAL",
            Self::Vertical => "VERTICAL",
        }
    }
}

impl PartialEq<&str> for SensorFit {
    fn eq(&self, other: &&str) -> bool {
        self.as_str().eq_ignore_ascii_case(other)
    }
}

impl PartialEq<str> for SensorFit {
    fn eq(&self, other: &str) -> bool {
        self.as_str().eq_ignore_ascii_case(other)
    }
}

impl fmt::Display for SensorFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `versioning_280.cc`: before 2.80.4 the emitter was drawn at render time
/// only when a particle system asked for it.
fn legacy_instancer_visibility(emitter_draw: Option<bool>, transflag: i16) -> u8 {
    const OB_DUPLI: i16 = (1 << 4) | (1 << 8) | (1 << 9) | (1 << 11);
    match emitter_draw {
        Some(render) => 1 | (u8::from(render) << 1),
        None if transflag & OB_DUPLI != 0 => 1,
        None => 3,
    }
}
/// File version and subversion, ordered like `MAIN_VERSION_FILE_ATLEAST`.
fn file_version(blend: &Blend<'_>) -> (u16, i64) {
    (
        blend.header().version,
        blend.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
    )
}

/// The Cycles add-on's ID property group of a data-block saved before its
/// settings moved into DNA.
fn cycles_properties(id: Value<'_>) -> Option<Value<'_>> {
    let root = id.follow("id.properties")?;
    root.list("data.group")
        .find(|p| p.int("type") == 6 && p.string("name") == "cycles")
}

// `version_cycles_property_int` and `_float`: only a property of exactly
// that type counts.
fn cycles_number(group: Value<'_>, name: &str, float: bool) -> Option<f64> {
    let p = group
        .list("data.group")
        .find(|p| p.string("name") == name)?;
    match (p.int("type"), float) {
        (1, false) => Some(p.int("data.val") as f64),
        (2, true) => Some(f64::from(p.float("data.val"))),
        _ => None,
    }
}

fn first_scene_is_cycles(blend: &Blend<'_>) -> bool {
    blend
        .ids("SC")
        .next()
        .is_none_or(|scene| scene.string("r.engine") == "CYCLES")
}

/// `do_versions_after_linking_280`: depth of field moved from the Cycles
/// add-on properties and the GPU settings into `Camera.dof` in 2.80.69.
fn legacy_dof(
    cycles_engine: bool,
    eevee_dof: bool,
    ortho: bool,
    lens: f32,
    gpu: [f32; 3],
    gpu_blades: i32,
    cycles: Option<[Option<f64>; 6]>,
) -> (bool, f32, f32, f32, i32) {
    let [fstop, rotation, ratio] = gpu;
    if !cycles_engine {
        return (eevee_dof, fstop, rotation, ratio, gpu_blades);
    }
    if let Some([kind, fstop, blades, rotation, ratio, size]) = cycles {
        let blades = blades.unwrap_or(0.) as i32;
        let rotation = rotation.unwrap_or(0.) as f32;
        let ratio = ratio.unwrap_or(1.) as f32;
        let size = size.unwrap_or(0.) as f32;
        if kind.unwrap_or(0.) as i32 == 1 {
            return (true, fstop.unwrap_or(5.6) as f32, rotation, ratio, blades);
        }
        if size > 0. {
            let fstop = if ortho {
                1. / (2. * size)
            } else {
                (lens * 1e-3) / (2. * size)
            };
            return (true, fstop, rotation, ratio, blades);
        }
    }
    (false, 2.8, 0., 1., 0)
}
/// Depth-of-field settings from `CameraDOFSettings`.
#[derive(Debug, Clone, PartialEq)]
pub struct DofSettings {
    pub enabled: bool,
    pub focus_object: Option<u64>,
    pub focus_object_name: Option<String>,
    pub focus_subtarget: String,
    pub focus_distance: f32,
    pub aperture_fstop: f32,
    pub aperture_rotation: f32,
    pub aperture_ratio: f32,
    pub aperture_blades: i32,
}

/// Typed camera record copied from a `CA` block.
#[derive(Debug, Clone)]
pub struct Camera {
    pub old: u64,
    pub name: String,
    /// `PERSP`, `ORTHO`, `PANO` or `CUSTOM`.
    pub kind: String,
    /// Alias of [`Self::kind`].
    pub ty: String,
    pub camera_type: i32,
    pub lens: f32,
    pub sensor_x: f32,
    pub sensor_y: f32,
    /// Alias of [`Self::sensor_x`].
    pub sensor_width: f32,
    /// Alias of [`Self::sensor_y`].
    pub sensor_height: f32,
    pub sensor_fit: SensorFit,
    pub shift_x: f32,
    pub shift_y: f32,
    /// Alias of [`Self::shift_x`].
    pub shiftx: f32,
    /// Alias of [`Self::shift_y`].
    pub shifty: f32,
    pub clip_start: f32,
    pub clip_end: f32,
    /// Alias of [`Self::clip_start`].
    pub clipsta: f32,
    /// Alias of [`Self::clip_end`].
    pub clipend: f32,
    pub ortho_scale: f32,
    pub use_dof: bool,
    pub focus_object: Option<u64>,
    pub focus_object_name: Option<String>,
    pub focus_subtarget: String,
    pub focus_distance: f32,
    pub aperture_fstop: f32,
    pub aperture_rotation: f32,
    pub aperture_ratio: f32,
    pub aperture_blades: i32,
    pub dof: DofSettings,
}

impl Camera {
    fn from_value(blend: &Blend<'_>, v: Value<'_>) -> Self {
        let camera_type = v.int("type") as i32;
        let kind = match camera_type {
            0 => "PERSP",
            1 => "ORTHO",
            2 => "PANO",
            3 => "CUSTOM",
            _ => "OTHER",
        }
        .to_string();
        let ty = kind.clone();
        let sensor_x = f32_any(v, &["sensor_x"], 36.0);
        let sensor_y = f32_any(v, &["sensor_y"], 24.0);
        let sensor_fit = SensorFit::from_raw(v.int("sensor_fit"));
        let shift_x = f32_any(v, &["shift_x", "shiftx"], 0.0);
        let shift_y = f32_any(v, &["shift_y", "shifty"], 0.0);
        let clip_start = f32_any(v, &["clip_start", "clipsta"], 0.1);
        let clip_end = f32_any(v, &["clip_end", "clipend"], 100.0);
        let dof_value = v.field("dof");
        let flag = dof_value.map(|d| d.int("flag")).unwrap_or(0);
        let use_dof = flag & 1 != 0;
        let focus_object_ptr = dof_value.map(|d| d.ptr("focus_object")).unwrap_or(0);
        let focus_object = if focus_object_ptr == 0 {
            None
        } else {
            Some(focus_object_ptr)
        };
        let focus_object_name = focus_object.and_then(|old| {
            blend
                .get(old)
                .map(|o| o.id_name().to_string())
                .filter(|n| !n.is_empty())
        });
        let focus_subtarget = dof_value
            .map(|d| d.string("focus_subtarget").to_string())
            .unwrap_or_default();
        let focus_distance = dof_value
            .map(|d| f32_any(d, &["focus_distance"], 10.0))
            .unwrap_or(10.0);
        let aperture_fstop = dof_value
            .map(|d| f32_any(d, &["aperture_fstop"], 2.8))
            .unwrap_or(2.8);
        let aperture_rotation = dof_value
            .map(|d| f32_any(d, &["aperture_rotation"], 0.0))
            .unwrap_or(0.0);
        let aperture_ratio = dof_value
            .map(|d| f32_any(d, &["aperture_ratio"], 1.0))
            .unwrap_or(1.0);
        let aperture_blades = dof_value
            .map(|d| d.int("aperture_blades") as i32)
            .unwrap_or(0);
        let lens = f32_any(v, &["lens"], 50.0);
        let version = file_version(blend);
        let legacy = version < (280, 69);
        let (use_dof, aperture_fstop, aperture_rotation, aperture_ratio, aperture_blades) =
            if legacy {
                let gpu = v.field("gpu_dof");
                // `versioning_270.cc` and `versioning_280.cc` fill the members
                // older files lack and clamp the ratio.
                let fstop = gpu.map_or(128., |g| f32_any(g, &["fstop"], 0.));
                let rotation = gpu.map_or(0., |g| f32_any(g, &["rotation"], 0.));
                let missing = if version < (280, 1) { 1. } else { 0. };
                let ratio = gpu.map_or(missing, |g| f32_any(g, &["ratio"], missing));
                let ratio = if version < (280, 40) {
                    ratio.max(0.01)
                } else {
                    ratio
                };
                // The EEVEE scene flag enabled depth of field on its camera.
                let eevee_dof = blend.ids("SC").any(|scene| {
                    scene.string("r.engine") == "BLENDER_EEVEE"
                        && scene.int("eevee.flag") & (1 << 7) != 0
                        && scene
                            .follow("camera")
                            .is_some_and(|ob| ob.int("type") == 11 && ob.ptr("data") == v.old())
                });
                let cycles = cycles_properties(v).map(|group| {
                    [
                        ("aperture_type", false),
                        ("aperture_fstop", true),
                        ("aperture_blades", false),
                        ("aperture_rotation", true),
                        ("aperture_ratio", true),
                        ("aperture_size", true),
                    ]
                    .map(|(name, float)| cycles_number(group, name, float))
                });
                legacy_dof(
                    first_scene_is_cycles(blend),
                    eevee_dof,
                    camera_type == 1,
                    lens,
                    [fstop, rotation, ratio],
                    gpu.map_or(0, |g| g.int("num_blades") as i32),
                    cycles,
                )
            } else {
                (
                    use_dof,
                    aperture_fstop,
                    aperture_rotation,
                    aperture_ratio,
                    aperture_blades,
                )
            };
        let (focus_object, focus_object_name, focus_distance) = if legacy {
            let old = v.ptr("dof_ob");
            let name = blend
                .get(old)
                .map(|o| o.id_name().to_string())
                .filter(|n| !n.is_empty());
            (
                (old != 0).then_some(old),
                name,
                f32_any(v, &["YF_dofdist", "dof_distance"], 0.),
            )
        } else {
            (focus_object, focus_object_name, focus_distance)
        };
        let dof = DofSettings {
            enabled: use_dof,
            focus_object,
            focus_object_name: focus_object_name.clone(),
            focus_subtarget: focus_subtarget.clone(),
            focus_distance,
            aperture_fstop,
            aperture_rotation,
            aperture_ratio,
            aperture_blades,
        };
        Self {
            old: v.old(),
            name: v.id_name().to_string(),
            kind,
            ty,
            camera_type,
            lens,
            sensor_x,
            sensor_y,
            sensor_width: sensor_x,
            sensor_height: sensor_y,
            sensor_fit,
            shift_x,
            shift_y,
            shiftx: shift_x,
            shifty: shift_y,
            clip_start,
            clip_end,
            clipsta: clip_start,
            clipend: clip_end,
            ortho_scale: f32_any(v, &["ortho_scale"], 6.0),
            use_dof,
            focus_object,
            focus_object_name,
            focus_subtarget,
            focus_distance,
            aperture_fstop,
            aperture_rotation,
            aperture_ratio,
            aperture_blades,
            dof,
        }
    }

    /// True for orthographic cameras.
    pub fn is_ortho(&self) -> bool {
        self.camera_type == 1
    }
}

/// Light type from `Lamp.type` / `Light.type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LightType {
    Point,
    Sun,
    Spot,
    Area,
    Other(i32),
}

impl LightType {
    pub fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Point,
            1 => Self::Sun,
            2 => Self::Spot,
            4 => Self::Area,
            other => Self::Other(other),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Point => "POINT",
            Self::Sun => "SUN",
            Self::Spot => "SPOT",
            Self::Area => "AREA",
            Self::Other(_) => "OTHER",
        }
    }

    pub fn raw(self) -> i32 {
        match self {
            Self::Point => 0,
            Self::Sun => 1,
            Self::Spot => 2,
            Self::Area => 4,
            Self::Other(v) => v,
        }
    }

    fn eq_name(self, other: &str) -> bool {
        let upper = other.to_ascii_uppercase();
        self.as_str().eq_ignore_ascii_case(other)
            || (matches!(self, Self::Point) && upper == "LOCAL")
            || (matches!(self, Self::Area) && upper == "RECT")
            || (matches!(self, Self::Sun) && upper == "DIRECTIONAL")
    }
}

impl PartialEq<&str> for LightType {
    fn eq(&self, other: &&str) -> bool {
        self.eq_name(other)
    }
}

impl PartialEq<str> for LightType {
    fn eq(&self, other: &str) -> bool {
        self.eq_name(other)
    }
}

impl fmt::Display for LightType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `light_emission_node_to_energy`: a constant Emission node on the light
/// output becomes the light's own energy and colour.
fn light_emission(light: Value<'_>) -> Option<(f32, [f32; 3])> {
    let tree = light.follow("nodetree")?;
    if tree.ptr("adt") != 0 {
        return None;
    }
    let nodes: Vec<_> = tree.list("nodes").collect();
    let mut output: Option<Value<'_>> = None;
    for &node in &nodes {
        if !matches!(
            node.string("idname"),
            "ShaderNodeOutputMaterial"
                | "ShaderNodeOutputWorld"
                | "ShaderNodeOutputLamp"
                | "ShaderNodeOutputLight"
        ) {
            continue;
        }
        let active = |n: Value<'_>| n.int("flag") & 0x40 != 0;
        let replace = match (node.int("custom1"), output.map(|o| o.int("custom1"))) {
            (0 | 2, None) | (2, Some(0)) => true,
            (0, Some(0)) | (2, Some(_)) => active(node) && !output.is_some_and(active),
            _ => false,
        };
        if replace {
            output = Some(node);
        }
    }
    let output = output?.old();
    let links: Vec<_> = tree.list("links").collect();
    let emission = links.iter().find_map(|link| {
        let from = link.follow("fromnode")?;
        (link.ptr("tonode") == output && from.string("idname") == "ShaderNodeEmission")
            .then_some(from)
    })?;
    let input = |name: &str| {
        let socket = emission
            .list("inputs")
            .find(|s| s.string("identifier") == name)?;
        let linked = socket.int("flag") & 4 != 0
            || links.iter().any(|link| link.ptr("tosock") == socket.old());
        (!linked).then_some(socket)
    };
    let strength = input("Strength")?;
    let color = input("Color")?;
    let endian = light.header().endian;
    let floats = |socket: Value<'_>, typed: bool, at: usize| {
        if let Some(value) = socket.follow("default_value").filter(|_| typed) {
            return Some(value.floats::<4>("value"));
        }
        let bytes = socket.data("default_value")?.get(at..at + 12)?;
        Some(std::array::from_fn(|i| {
            if i < 3 {
                endian.f32(bytes[4 * i..4 * i + 4].try_into().unwrap())
            } else {
                0.
            }
        }))
    };
    let typed = |socket: Value<'_>| socket.follow("default_value").is_some();
    let energy = floats(strength, typed(strength), 4)?[0];
    let [r, g, b, _] = floats(color, typed(color), 0)?;
    Some((energy, [r, g, b]))
}

/// `light_emission_unify`: energy and colour of a light saved before 2.80.64.
fn legacy_light_energy(
    cycles_engine: bool,
    sun: bool,
    use_nodes: bool,
    emission: Option<(f32, [f32; 3])>,
    energy: f32,
    color: [f32; 3],
) -> (f32, [f32; 3], bool) {
    let energy = if sun { energy } else { energy * 100. };
    if !cycles_engine {
        return (energy, color, false);
    }
    if use_nodes {
        let (energy, color) = emission.unwrap_or((1., [1.; 3]));
        return (energy, color, emission.is_none());
    }
    (if sun { 1. } else { 100. }, color, false)
}
/// Typed light record copied from an `LA` (`Lamp`) block.
///
/// Energy prefers the 5.3 `energy_new` field and otherwise reads the current
/// `energy` field, so both 5.3 and renamed 5.4 SDNA layouts are handled.
#[derive(Debug, Clone)]
pub struct Light {
    pub old: u64,
    pub name: String,
    pub kind: String,
    pub ty: LightType,
    pub light_type: i32,
    pub energy: f32,
    pub exposure: f32,
    pub temperature: f32,
    pub color: [f32; 3],
    pub rgb: [f32; 3],
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub radius: f32,
    pub spot_size: f32,
    pub spot_blend: f32,
    pub spotsize: f32,
    pub spotblend: f32,
    pub sun_angle: f32,
    pub area_shape: String,
    pub area_shape_id: i32,
    pub area_size: f32,
    pub area_size_x: f32,
    pub area_size_y: f32,
    pub area_size_z: f32,
    pub area_spread: f32,
    pub use_shadow: bool,
    pub use_soft_falloff: bool,
    pub use_temperature: bool,
    pub normalized: bool,
    pub use_nodes: bool,
    pub mode: u32,
}

impl Light {
    fn from_value(v: Value<'_>) -> Self {
        let light_type = v.int("type") as i32;
        let ty = LightType::from_raw(light_type);
        let kind = ty.as_str().to_string();
        let energy = if v.field("energy_new").is_some() {
            v.float("energy_new")
        } else if v.field("energy").is_some() {
            v.float("energy")
        } else {
            v.float("energy_deprecated")
        };
        let r = f32_any(v, &["r"], 1.0);
        let g = f32_any(v, &["g"], 1.0);
        let b = f32_any(v, &["b"], 1.0);
        let use_nodes = v.int("use_nodes") != 0;
        let (energy, [r, g, b], use_nodes) = if file_version(v.file()) < (280, 64) {
            legacy_light_energy(
                first_scene_is_cycles(v.file()),
                ty == LightType::Sun,
                use_nodes,
                light_emission(v),
                energy,
                [r, g, b],
            )
        } else {
            (energy, [r, g, b], use_nodes)
        };
        // Blender 4.0.9 changed the area emitter's power convention.
        // Earlier SDNA has only the old energy field; later writers keep
        // both for compatibility. Never rescale a modern value twice.
        let version = v.header().version;
        let energy = if ty == LightType::Area
            && (version < 400 || (version == 400 && v.field("energy_new").is_none()))
        {
            (f64::from(energy) * std::f64::consts::FRAC_PI_4) as f32
        } else {
            energy
        };
        let mut mode = v.int("mode") as u32;
        if version < 400 && matches!(ty, LightType::Point | LightType::Spot) {
            mode |= 1 << 21;
        }
        let spot_size = f32_any(v, &["spot_size", "spotsize"], std::f32::consts::FRAC_PI_4);
        let spot_blend = f32_any(v, &["spot_blend", "spotblend"], 0.15);
        let area_shape_id = v.int("area_shape") as i32;
        let area_shape = match area_shape_id {
            0 => "SQUARE",
            1 => "RECTANGLE",
            4 => "DISK",
            5 => "ELLIPSE",
            _ => "OTHER",
        }
        .to_string();
        let area_size = f32_any(v, &["area_size", "size"], 0.25);
        let area_size_y = f32_any(v, &["area_size_y", "area_sizey", "size_y"], area_size);
        let area_size_z = f32_any(v, &["area_size_z", "area_sizez", "size_z"], area_size);
        Self {
            old: v.old(),
            name: v.id_name().to_string(),
            kind,
            ty,
            light_type,
            energy,
            exposure: f32_any(v, &["exposure"], 0.0),
            temperature: f32_any(v, &["temperature"], 6500.0),
            color: [r, g, b],
            rgb: [r, g, b],
            r,
            g,
            b,
            // Until 3.5.7, point/spot shadow radius shared area_size.
            radius: f32_any(v, &["radius"], if version <= 305 { area_size } else { 0. }),
            spot_size,
            spot_blend,
            spotsize: spot_size,
            spotblend: spot_blend,
            // `versioning_280.cc`: the angular diameter replaces the soft size.
            sun_angle: f32_any(v, &["sun_angle"], 2. * area_size.atan()),
            area_shape,
            area_shape_id,
            area_size,
            area_size_x: area_size,
            area_size_y,
            area_size_z,
            area_spread: f32_any(v, &["area_spread"], std::f32::consts::PI),
            use_shadow: mode & 1 != 0,
            use_soft_falloff: mode & (1 << 21) != 0,
            use_temperature: mode & (1 << 24) != 0,
            normalized: mode & (1 << 25) == 0,
            use_nodes,
            mode,
        }
    }

    pub fn is_point(&self) -> bool {
        matches!(self.ty, LightType::Point)
    }

    pub fn is_sun(&self) -> bool {
        matches!(self.ty, LightType::Sun)
    }

    pub fn is_spot(&self) -> bool {
        matches!(self.ty, LightType::Spot)
    }

    pub fn is_area(&self) -> bool {
        matches!(self.ty, LightType::Area)
    }
}

/// Typed world record copied from a `WO` block.
#[derive(Debug, Clone)]
pub struct World {
    pub old: u64,
    pub name: String,
    pub color: [f32; 3],
    pub rgb: [f32; 3],
    pub horr: f32,
    pub horg: f32,
    pub horb: f32,
    pub exposure: f32,
    pub exp: f32,
    pub range: f32,
    pub mode: i32,
    pub flag: i32,
    pub use_nodes: bool,
    pub use_mist: bool,
    pub mist_type: String,
    pub mist_intensity: f32,
    pub mist_start: f32,
    pub mist_depth: f32,
    pub mist_height: f32,
    pub ao_distance: f32,
    pub ao_energy: f32,
    pub probe_resolution: i32,
    pub sun_threshold: f32,
    pub sun_angle: f32,
    pub sun_shadow_maximum_resolution: f32,
    pub sun_shadow_jitter_overblur: f32,
    pub sun_shadow_filter_radius: f32,
    pub use_sun_shadow: bool,
}

impl World {
    fn from_value(v: Value<'_>) -> Self {
        let horr = f32_any(v, &["horr"], 0.05);
        let horg = f32_any(v, &["horg"], 0.05);
        let horb = f32_any(v, &["horb"], 0.05);
        let mode = v.int("mode") as i32;
        let flag = v.int("flag") as i32;
        let mist_type = match v.int("mistype") {
            1 => "LINEAR",
            2 => "INVERSE_QUADRATIC",
            _ => "QUADRATIC",
        }
        .to_string();
        Self {
            old: v.old(),
            name: v.id_name().to_string(),
            color: [horr, horg, horb],
            rgb: [horr, horg, horb],
            horr,
            horg,
            horb,
            exposure: f32_any(v, &["exposure"], 0.0),
            exp: f32_any(v, &["exp"], 0.0),
            range: f32_any(v, &["range"], 0.0),
            mode,
            flag,
            use_nodes: v.int("use_nodes") != 0,
            use_mist: mode & 1 != 0,
            mist_type,
            mist_intensity: f32_any(v, &["misi"], 0.0),
            mist_start: f32_any(v, &["miststa"], 5.0),
            mist_depth: f32_any(v, &["mistdist"], 25.0),
            mist_height: f32_any(v, &["misthi"], 0.0),
            ao_distance: f32_any(v, &["aodist"], 10.0),
            ao_energy: f32_any(v, &["aoenergy"], 1.0),
            probe_resolution: v.int("probe_resolution") as i32,
            sun_threshold: f32_any(v, &["sun_threshold"], 10.0),
            sun_angle: f32_any(v, &["sun_angle"], 0.009_180_433),
            sun_shadow_maximum_resolution: f32_any(v, &["sun_shadow_maximum_resolution"], 0.001),
            sun_shadow_jitter_overblur: f32_any(v, &["sun_shadow_jitter_overblur"], 0.0),
            sun_shadow_filter_radius: f32_any(v, &["sun_shadow_filter_radius"], 1.0),
            use_sun_shadow: flag & (1 << 4) != 0,
        }
    }
}

impl<'a> Blend<'a> {
    /// Iterate typed objects in file order.
    pub fn objects(&self) -> impl Iterator<Item = Object> + '_ {
        self.ids("OB").map(|v| Object::from_value(self, v))
    }

    /// Decode a single object by BHead address. Do not rescan and decode
    /// every other object's modifiers and parent hierarchy for each target.
    pub fn object(&self, old: u64) -> Option<Object> {
        let block = self.global(old)?;
        if &block.code[..2] != b"OB" {
            return None;
        }
        let value = self.get(old).filter(|v| v.ty() == "Object")?;
        Some(Object::from_value(self, value))
    }

    /// Resolve a static modifier reference without scanning the entire scene.
    pub fn object_world(&self, old: u64) -> Option<Mat4> {
        let v = self.get(old).filter(|v| v.ty() == "Object")?;
        let mut parent = Some(v);
        let mut seen = HashSet::new();
        while let Some(node) = parent {
            if !seen.insert(node.old())
                || node.ptr("id.lib") != 0
                || node.ptr("adt") != 0
                || node.ptr("constraints.first") != 0
                || node.int("partype") & 15 != 0
            {
                return None;
            }
            parent = if node.ptr("parent") == 0 {
                None
            } else {
                Some(node.follow("parent").filter(|v| v.ty() == "Object")?)
            };
        }
        Some(world_matrix(self, v, &mut HashSet::new()))
    }

    /// Iterate typed cameras in file order.
    pub fn cameras(&self) -> impl Iterator<Item = Camera> + '_ {
        self.ids("CA").map(|v| Camera::from_value(self, v))
    }

    /// Iterate typed lights in file order.
    pub fn lights(&self) -> impl Iterator<Item = Light> + '_ {
        self.ids("LA").map(Light::from_value)
    }

    /// Decode one light datablock by ID address.
    pub fn light(&self, old: u64) -> Option<Light> {
        let value = self
            .get(old)
            .filter(|v| matches!(v.ty(), "Light" | "Lamp"))?;
        Some(Light::from_value(value))
    }

    /// Iterate typed worlds in file order.
    pub fn worlds(&self) -> impl Iterator<Item = World> + '_ {
        self.ids("WO").map(World::from_value)
    }

    /// Write an object's `loc` field in place.
    pub fn set_location(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_object_floats(old, &["loc"], 3, &xyz)
    }

    /// Alias of [`Self::set_location`].
    pub fn set_translation(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_location(old, xyz)
    }

    /// Write an object's stored Euler rotation `rot` field in radians.
    pub fn set_rotation(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_object_floats(old, &["rot"], 3, &xyz)
    }

    /// Alias of [`Self::set_rotation`].
    pub fn set_rotation_euler(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_rotation(old, xyz)
    }

    /// Alias of [`Self::set_rotation`].
    pub fn set_rot(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_rotation(old, xyz)
    }

    /// Write an object's scale array (`scale` in 5.4, `size` in 5.3 SDNA).
    pub fn set_scale(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_object_floats(old, &["scale", "size"], 3, &xyz)
    }

    /// Write `quat` (WXYZ) and switch the object to quaternion rotation mode.
    pub fn set_rotation_quat(&mut self, old: u64, wxyz: [f32; 4]) -> Result<()> {
        self.set_object_floats(old, &["quat"], 4, &wxyz)?;
        self.write_i16_field(old, &["rotmode"], 0)
    }

    /// Alias of [`Self::set_rotation_quat`].
    pub fn set_quat(&mut self, old: u64, wxyz: [f32; 4]) -> Result<()> {
        self.set_rotation_quat(old, wxyz)
    }

    /// Write axis-angle rotation and switch to axis-angle mode.
    pub fn set_rotation_axis_angle(&mut self, old: u64, axis: [f32; 3], angle: f32) -> Result<()> {
        if !angle.is_finite() {
            return Err(Error::Invalid("non-finite transform value"));
        }
        self.set_object_floats(old, &["rotAxis"], 3, &axis)?;
        self.set_object_floats(old, &["rotAngle"], 1, &[angle])?;
        self.write_i16_field(old, &["rotmode"], -1)
    }

    /// Set location, Euler rotation and scale together.
    pub fn set_transform(
        &mut self,
        old: u64,
        loc: [f32; 3],
        rot: [f32; 3],
        scale: [f32; 3],
    ) -> Result<()> {
        if loc.iter().chain(&rot).chain(&scale).any(|x| !x.is_finite()) {
            return Err(Error::Invalid("non-finite transform"));
        }
        self.set_location(old, loc)?;
        self.set_rotation(old, rot)?;
        self.set_scale(old, scale)
    }

    /// Write the raw `rotmode` value.
    pub fn set_rotation_mode(&mut self, old: u64, mode: i16) -> Result<()> {
        self.write_i16_field(old, &["rotmode"], mode)
    }

    fn set_object_floats(
        &mut self,
        old: u64,
        names: &[&str],
        count: usize,
        values: &[f32],
    ) -> Result<()> {
        if values.len() != count || values.iter().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("invalid transform value"));
        }
        let (offset, size) = {
            let v = self
                .get(old)
                .ok_or(Error::Invalid("missing object block"))?;
            if v.ty() != "Object" {
                return Err(Error::Invalid("not an object block"));
            }
            let f = names
                .iter()
                .find_map(|name| v.field(name))
                .ok_or(Error::Invalid("missing transform field"))?;
            (f.offset(), f.bytes().len())
        };
        if size != count.saturating_mul(4) {
            return Err(Error::Invalid("unexpected transform field size"));
        }
        self.patch_f32(old, offset, values)
    }

    fn write_i16_field(&mut self, old: u64, names: &[&str], value: i16) -> Result<()> {
        let (offset, endian) = {
            let v = self
                .get(old)
                .ok_or(Error::Invalid("missing object block"))?;
            if v.ty() != "Object" {
                return Err(Error::Invalid("not an object block"));
            }
            let f = names
                .iter()
                .find_map(|name| v.field(name))
                .ok_or(Error::Invalid("missing object field"))?;
            if f.bytes().len() != 2 {
                return Err(Error::Invalid("unexpected object field size"));
            }
            (f.offset(), self.header().endian)
        };
        let dest = self
            .data_mut(old)?
            .get_mut(offset..offset + 2)
            .ok_or(Error::Invalid("edit outside block"))?;
        let bytes = match endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        };
        dest.copy_from_slice(&bytes);
        Ok(())
    }
}
