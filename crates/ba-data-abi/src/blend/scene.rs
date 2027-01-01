//! Typed scene objects, cameras, lights and worlds over SDNA values.
//!
//! All records are snapshots copied from the file; edits go through the
//! fixed-size transform setters on [`Blend`].

use std::collections::HashSet;
use std::fmt;
use std::path::Path;

use super::core::decode_err;
use super::{Blend, Error, Result, Value};
use crate::hook;
use crate::wire::{R, W};

const OP_OBJECTS: u32 = 0x0200;
const OP_OBJECT: u32 = 0x0201;
const OP_OBJECT_WORLD: u32 = 0x0202;
const OP_CAMERAS: u32 = 0x0203;
const OP_CAMERA: u32 = 0x0204;
const OP_LIGHTS: u32 = 0x0205;
const OP_LIGHT: u32 = 0x0206;
const OP_WORLDS: u32 = 0x0207;
const OP_SET_FLOATS: u32 = 0x0208;
const OP_SET_I16: u32 = 0x0209;
const OP_COLLECTIONS: u32 = 0x020B;
const OP_COLLECTION_INSTANCES: u32 = 0x020C;
const OP_LINKED_COLLECTION_INSTANCES: u32 = 0x020D;
const OP_OPEN_LINKED_FILES: u32 = 0x020E;
const OP_LINKED_RESOLVE: u32 = 0x020F;
const OP_CAMERA_FROM_VALUE: u32 = 0x0211;
const OP_LIGHT_FROM_VALUE: u32 = 0x0212;
const OP_WORLD_FROM_VALUE: u32 = 0x0213;
const OP_COLLECTION_FROM_VALUE: u32 = 0x0214;
const OP_LINKED_DROP: u32 = 0x0215;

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
            *cell = a[i][0] * b[0][j]
                + a[i][1] * b[1][j]
                + a[i][2] * b[2][j]
                + a[i][3] * b[3][j];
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
    let m = euler_matrix(rot, 1);
    local_from_parts(loc, scale, m)
}

type Mat3 = [[f32; 3]; 3];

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
        2 => ([0usize, 2, 1], true),
        3 => ([1, 0, 2], true),
        4 => ([1, 2, 0], false),
        5 => ([2, 0, 1], false),
        6 => ([2, 1, 0], true),
        _ => ([0, 1, 2], false),
    };
    let (i, j, k) = (axes[0], axes[1], axes[2]);
    let (ti, tj, th) = if parity {
        (
            -f64::from(rot[i]),
            -f64::from(rot[j]),
            -f64::from(rot[k]),
        )
    } else {
        (
            f64::from(rot[i]),
            f64::from(rot[j]),
            f64::from(rot[k]),
        )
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

fn invalid(msg: &str) -> Error {
    Error::Invalid(msg.to_owned())
}

fn call_ok(blend: &Blend<'_>, op: u32, input: &[u8]) -> Result<Vec<u8>> {
    let (rc, out) = blend.call(op, input);
    if rc == 0 {
        Ok(out)
    } else {
        Err(decode_err(rc, &out))
    }
}

fn decode<T>(
    out: &[u8],
    f: impl FnOnce(&mut R<'_>) -> std::result::Result<T, String>,
) -> Result<T> {
    let mut r = R::new(out);
    f(&mut r).map_err(Error::Invalid)
}

fn decode_lossy<T>(
    blend: &Blend<'_>,
    op: u32,
    input: &[u8],
    f: impl FnOnce(&mut R<'_>) -> std::result::Result<T, String>,
) -> Option<T> {
    let (rc, out) = blend.call(op, input);
    if rc != 0 {
        return None;
    }
    decode(&out, f).ok()
}

fn read_visibility(r: &mut R<'_>) -> std::result::Result<Visibility, String> {
    Ok(Visibility::from_bits(r.i64()?))
}

fn write_visibility(w: &mut W, v: &Visibility) {
    let mut bits: i64 = 0;
    let flags = [
        v.hide_viewport,
        v.hide_select,
        v.hide_render,
        v.hide_camera,
        v.hide_diffuse,
        v.hide_glossy,
        v.hide_transmission,
        v.hide_volume_scatter,
        v.hide_shadow,
        v.holdout,
        v.shadow_catcher,
        v.hide_probe_volume,
        v.hide_probe_cubemap,
        v.hide_probe_planar,
        v.hide_surface_pick,
        v.hide_raycast,
    ];
    for (n, flag) in flags.into_iter().enumerate() {
        if flag {
            bits |= 1i64 << n;
        }
    }
    w.i64(bits);
}

fn write_opt_u32(w: &mut W, v: Option<u32>) {
    match v {
        Some(x) => {
            w.bool(true);
            w.u32(x);
        }
        None => w.bool(false),
    }
}

fn read_opt_u32(r: &mut R<'_>) -> std::result::Result<Option<u32>, String> {
    if r.bool()? {
        Ok(Some(r.u32()?))
    } else {
        Ok(None)
    }
}

fn write_opt_f32_3(w: &mut W, v: Option<[f32; 3]>) {
    match v {
        Some(x) => {
            w.bool(true);
            w.f32_3(x);
        }
        None => w.bool(false),
    }
}

fn read_opt_f32_3(r: &mut R<'_>) -> std::result::Result<Option<[f32; 3]>, String> {
    if r.bool()? {
        Ok(Some(r.f32_3()?))
    } else {
        Ok(None)
    }
}

fn write_opt_bool_3(w: &mut W, v: Option<[bool; 3]>) {
    match v {
        Some(x) => {
            w.bool(true);
            w.bool(x[0]);
            w.bool(x[1]);
            w.bool(x[2]);
        }
        None => w.bool(false),
    }
}

fn read_opt_bool_3(r: &mut R<'_>) -> std::result::Result<Option<[bool; 3]>, String> {
    if r.bool()? {
        Ok(Some([r.bool()?, r.bool()?, r.bool()?]))
    } else {
        Ok(None)
    }
}

fn write_slot(w: &mut W, s: &MaterialSlot) {
    w.u64(s.index as u64);
    w.u64(s.material);
    w.str(&s.name);
    w.bool(s.linked_to_object);
}

fn read_slot(r: &mut R<'_>) -> std::result::Result<MaterialSlot, String> {
    let index = r.usize()?;
    let material = r.u64()?;
    let name = r.str()?;
    let linked_to_object = r.bool()?;
    Ok(MaterialSlot {
        index,
        material,
        name,
        linked_to_object,
    })
}

fn write_modifier(w: &mut W, m: &ModifierSummary) {
    w.u64(m.old);
    w.str(&m.name);
    w.str(&m.kind);
    w.str(&m.ty);
    w.i32(m.type_id);
    w.u32(m.mode);
    w.bool(m.enabled);
    w.bool(m.show_viewport);
    w.bool(m.show_render);
    w.bool(m.show_in_editmode);
    w.bool(m.show_on_cage);
    w.i32(m.persistent_uid);
    w.str(&m.error);
    w.opt_u64(m.target);
    w.opt_u64(m.node_group);
    write_opt_u32(w, m.levels);
    write_opt_u32(w, m.render_levels);
    w.bool(m.simple);
    write_opt_u32(w, m.count);
    w.opt_f32(m.width);
    write_opt_u32(w, m.segments);
    w.opt_f32(m.thickness);
    write_opt_f32_3(w, m.offset);
    write_opt_bool_3(w, m.axes);
    w.bool(m.clipping);
}

fn read_modifier(r: &mut R<'_>) -> std::result::Result<ModifierSummary, String> {
    Ok(ModifierSummary {
        old: r.u64()?,
        name: r.str()?,
        kind: r.str()?,
        ty: r.str()?,
        type_id: r.i32()?,
        mode: r.u32()?,
        enabled: r.bool()?,
        show_viewport: r.bool()?,
        show_render: r.bool()?,
        show_in_editmode: r.bool()?,
        show_on_cage: r.bool()?,
        persistent_uid: r.i32()?,
        error: r.str()?,
        target: r.opt_u64()?,
        node_group: r.opt_u64()?,
        levels: read_opt_u32(r)?,
        render_levels: read_opt_u32(r)?,
        simple: r.bool()?,
        count: read_opt_u32(r)?,
        width: r.opt_f32()?,
        segments: read_opt_u32(r)?,
        thickness: r.opt_f32()?,
        offset: read_opt_f32_3(r)?,
        axes: read_opt_bool_3(r)?,
        clipping: r.bool()?,
    })
}

fn object_type_raw(t: ObjectType) -> i16 {
    t.raw()
}

fn write_object(w: &mut W, o: &Object) {
    w.u64(o.old);
    w.str(&o.name);
    w.str(&o.kind);
    w.i16(object_type_raw(o.ty));
    w.i32(o.object_type);
    w.opt_u64(o.parent);
    w.u64(o.parent_old);
    w.mat4(&o.matrix_world);
    w.f32_3(o.loc);
    w.f32_3(o.rot);
    w.f32_4(o.quat);
    w.f32_3(o.scale);
    w.i32(o.rotmode);
    write_visibility(w, &o.visibility);
    w.bool(o.hide_viewport);
    w.bool(o.hide_select);
    w.bool(o.hide_render);
    w.bool(o.hide_camera);
    w.bool(o.holdout);
    w.bool(o.shadow_catcher);
    w.bool(o.visible);
    w.u64(o.data);
    w.opt_str(o.data_name.as_deref());
    w.u64(o.material_slots.len() as u64);
    for s in &o.material_slots {
        write_slot(w, s);
    }
    w.u64(o.modifiers.len() as u64);
    for m in &o.modifiers {
        write_modifier(w, m);
    }
    w.i16(o.transflag);
    w.u8(o.duplicator_visibility_flag);
    w.u64(o.instance_collection);
    w.i32(o.instance_type);
}

fn read_object(r: &mut R<'_>) -> std::result::Result<Object, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let kind = r.str()?;
    let ty = ObjectType::from_raw(r.i16()?);
    let object_type = r.i32()?;
    let parent = r.opt_u64()?;
    let parent_old = r.u64()?;
    let matrix_world = r.mat4()?;
    let loc = r.f32_3()?;
    let rot = r.f32_3()?;
    let quat = r.f32_4()?;
    let scale = r.f32_3()?;
    let rotmode = r.i32()?;
    let visibility = read_visibility(r)?;
    let hide_viewport = r.bool()?;
    let hide_select = r.bool()?;
    let hide_render = r.bool()?;
    let hide_camera = r.bool()?;
    let holdout = r.bool()?;
    let shadow_catcher = r.bool()?;
    let visible = r.bool()?;
    let data = r.u64()?;
    let data_name = r.opt_str()?;
    let nslots = r.usize()?;
    let mut material_slots = Vec::with_capacity(nslots);
    for _ in 0..nslots {
        material_slots.push(read_slot(r)?);
    }
    let nmods = r.usize()?;
    let mut modifiers = Vec::with_capacity(nmods);
    for _ in 0..nmods {
        modifiers.push(read_modifier(r)?);
    }
    let transflag = r.i16()?;
    let duplicator_visibility_flag = r.u8()?;
    let instance_collection = r.u64()?;
    let instance_type = r.i32()?;
    Ok(Object {
        old,
        name,
        kind,
        ty,
        object_type,
        parent,
        parent_old,
        matrix_world,
        loc,
        rot,
        quat,
        scale,
        rotmode,
        visibility,
        hide_viewport,
        hide_select,
        hide_render,
        hide_camera,
        holdout,
        shadow_catcher,
        visible,
        data,
        data_name,
        material_slots,
        modifiers,
        transflag,
        duplicator_visibility_flag,
        instance_collection,
        instance_type,
    })
}

fn read_objects(r: &mut R<'_>) -> std::result::Result<Vec<Object>, String> {
    let n = r.count(1)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_object(r)?);
    }
    Ok(out)
}

fn read_dof(r: &mut R<'_>) -> std::result::Result<DofSettings, String> {
    Ok(DofSettings {
        enabled: r.bool()?,
        focus_object: r.opt_u64()?,
        focus_object_name: r.opt_str()?,
        focus_subtarget: r.str()?,
        focus_distance: r.f32()?,
        aperture_fstop: r.f32()?,
        aperture_rotation: r.f32()?,
        aperture_ratio: r.f32()?,
        aperture_blades: r.i32()?,
    })
}

fn read_camera(r: &mut R<'_>) -> std::result::Result<Camera, String> {
    Ok(Camera {
        old: r.u64()?,
        name: r.str()?,
        kind: r.str()?,
        ty: r.str()?,
        camera_type: r.i32()?,
        lens: r.f32()?,
        sensor_x: r.f32()?,
        sensor_y: r.f32()?,
        sensor_width: r.f32()?,
        sensor_height: r.f32()?,
        sensor_fit: SensorFit::from_raw(r.u8()? as i64),
        shift_x: r.f32()?,
        shift_y: r.f32()?,
        shiftx: r.f32()?,
        shifty: r.f32()?,
        clip_start: r.f32()?,
        clip_end: r.f32()?,
        clipsta: r.f32()?,
        clipend: r.f32()?,
        ortho_scale: r.f32()?,
        use_dof: r.bool()?,
        focus_object: r.opt_u64()?,
        focus_object_name: r.opt_str()?,
        focus_subtarget: r.str()?,
        focus_distance: r.f32()?,
        aperture_fstop: r.f32()?,
        aperture_rotation: r.f32()?,
        aperture_ratio: r.f32()?,
        aperture_blades: r.i32()?,
        dof: read_dof(r)?,
    })
}

fn read_light(r: &mut R<'_>) -> std::result::Result<Light, String> {
    Ok(Light {
        old: r.u64()?,
        name: r.str()?,
        kind: r.str()?,
        ty: LightType::from_raw(r.i32()?),
        light_type: r.i32()?,
        energy: r.f32()?,
        exposure: r.f32()?,
        temperature: r.f32()?,
        color: r.f32_3()?,
        rgb: r.f32_3()?,
        r: r.f32()?,
        g: r.f32()?,
        b: r.f32()?,
        radius: r.f32()?,
        spot_size: r.f32()?,
        spot_blend: r.f32()?,
        spotsize: r.f32()?,
        spotblend: r.f32()?,
        sun_angle: r.f32()?,
        area_shape: r.str()?,
        area_shape_id: r.i32()?,
        area_size: r.f32()?,
        area_size_x: r.f32()?,
        area_size_y: r.f32()?,
        area_size_z: r.f32()?,
        area_spread: r.f32()?,
        use_shadow: r.bool()?,
        use_soft_falloff: r.bool()?,
        use_temperature: r.bool()?,
        normalized: r.bool()?,
        use_nodes: r.bool()?,
        mode: r.u32()?,
    })
}

fn read_world(r: &mut R<'_>) -> std::result::Result<World, String> {
    Ok(World {
        old: r.u64()?,
        name: r.str()?,
        color: r.f32_3()?,
        rgb: r.f32_3()?,
        horr: r.f32()?,
        horg: r.f32()?,
        horb: r.f32()?,
        exposure: r.f32()?,
        exp: r.f32()?,
        range: r.f32()?,
        mode: r.i32()?,
        flag: r.i32()?,
        use_nodes: r.bool()?,
        use_mist: r.bool()?,
        mist_type: r.str()?,
        mist_intensity: r.f32()?,
        mist_start: r.f32()?,
        mist_depth: r.f32()?,
        mist_height: r.f32()?,
        ao_distance: r.f32()?,
        ao_energy: r.f32()?,
        probe_resolution: r.i32()?,
        sun_threshold: r.f32()?,
        sun_angle: r.f32()?,
        sun_shadow_maximum_resolution: r.f32()?,
        sun_shadow_jitter_overblur: r.f32()?,
        sun_shadow_filter_radius: r.f32()?,
        use_sun_shadow: r.bool()?,
    })
}

fn read_collection(r: &mut R<'_>) -> std::result::Result<Collection, String> {
    Ok(Collection {
        old: r.u64()?,
        name: r.str()?,
        flag: r.i64()?,
        instance_offset: r.f32_3()?,
    })
}

fn read_instance(r: &mut R<'_>) -> std::result::Result<Instance, String> {
    let object = read_object(r)?;
    let matrix = r.mat4()?;
    let path = r.u64s()?;
    let path_files_u64 = r.u64s()?;
    let mut path_files = Vec::with_capacity(path_files_u64.len());
    for v in path_files_u64 {
        path_files.push(usize::try_from(v).map_err(|_| "path_files exceeds usize".to_owned())?);
    }
    let visibility = read_visibility(r)?;
    let file = r.usize()?;
    let indices = r.u32s()?;
    Ok(Instance {
        object,
        matrix,
        path,
        path_files,
        visibility,
        file,
        indices,
    })
}

fn read_instances(r: &mut R<'_>) -> std::result::Result<Vec<Instance>, String> {
    let n = r.count(1)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_instance(r)?);
    }
    Ok(out)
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

/// Concise modifier summary with common settings decoded when present.
#[derive(Debug, Clone, PartialEq)]
pub struct ModifierSummary {
    pub old: u64,
    pub name: String,
    pub kind: String,
    pub ty: String,
    pub type_id: i32,
    pub mode: u32,
    pub enabled: bool,
    pub show_viewport: bool,
    pub show_render: bool,
    pub show_in_editmode: bool,
    pub show_on_cage: bool,
    pub persistent_uid: i32,
    pub error: String,
    pub target: Option<u64>,
    pub node_group: Option<u64>,
    pub levels: Option<u32>,
    pub render_levels: Option<u32>,
    pub simple: bool,
    pub count: Option<u32>,
    pub width: Option<f32>,
    pub segments: Option<u32>,
    pub thickness: Option<f32>,
    pub offset: Option<[f32; 3]>,
    pub axes: Option<[bool; 3]>,
    pub clipping: bool,
}

pub type Modifier = ModifierSummary;

/// Typed object record copied from an `OB` block.
#[derive(Debug, Clone)]
pub struct Object {
    pub old: u64,
    pub name: String,
    pub kind: String,
    pub ty: ObjectType,
    pub object_type: i32,
    pub parent: Option<u64>,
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
    pub visible: bool,
    pub data: u64,
    pub data_name: Option<String>,
    pub material_slots: Vec<MaterialSlot>,
    pub modifiers: Vec<ModifierSummary>,
    pub transflag: i16,
    pub duplicator_visibility_flag: u8,
    pub instance_collection: u64,
    pub instance_type: i32,
}

impl Object {
    /// True for an Empty that Blender expands as a collection instance.
    pub fn is_collection_instance(&self) -> bool {
        self.object_type == 0
            && self.instance_collection != 0
            && self.transflag & OB_DUPLICOLLECTION != 0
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
    pub kind: String,
    pub ty: String,
    pub camera_type: i32,
    pub lens: f32,
    pub sensor_x: f32,
    pub sensor_y: f32,
    pub sensor_width: f32,
    pub sensor_height: f32,
    pub sensor_fit: SensorFit,
    pub shift_x: f32,
    pub shift_y: f32,
    pub shiftx: f32,
    pub shifty: f32,
    pub clip_start: f32,
    pub clip_end: f32,
    pub clipsta: f32,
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
    fn empty(old: u64) -> Self {
        Self {
            old,
            name: String::new(),
            kind: String::new(),
            ty: String::new(),
            camera_type: 0,
            lens: 0.0,
            sensor_x: 0.0,
            sensor_y: 0.0,
            sensor_width: 0.0,
            sensor_height: 0.0,
            sensor_fit: SensorFit::Auto,
            shift_x: 0.0,
            shift_y: 0.0,
            shiftx: 0.0,
            shifty: 0.0,
            clip_start: 0.0,
            clip_end: 0.0,
            clipsta: 0.0,
            clipend: 0.0,
            ortho_scale: 0.0,
            use_dof: false,
            focus_object: None,
            focus_object_name: None,
            focus_subtarget: String::new(),
            focus_distance: 0.0,
            aperture_fstop: 0.0,
            aperture_rotation: 0.0,
            aperture_ratio: 0.0,
            aperture_blades: 0,
            dof: DofSettings {
                enabled: false,
                focus_object: None,
                focus_object_name: None,
                focus_subtarget: String::new(),
                focus_distance: 0.0,
                aperture_fstop: 0.0,
                aperture_rotation: 0.0,
                aperture_ratio: 0.0,
                aperture_blades: 0,
            },
        }
    }

    pub fn from_value(blend: &Blend<'_>, v: Value<'_>) -> Self {
        let mut w = W::new();
        w.u64(blend.handle());
        v.write_ref(&mut w);
        match call_ok(blend, OP_CAMERA_FROM_VALUE, &w.buf) {
            Ok(out) => decode(&out, read_camera).unwrap_or_else(|_| Self::empty(v.old())),
            Err(_) => Self::empty(v.old()),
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

/// Typed light record copied from an `LA` (`Lamp`) block.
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
    fn empty() -> Self {
        Self {
            old: 0,
            name: String::new(),
            kind: String::new(),
            ty: LightType::Point,
            light_type: 0,
            energy: 0.0,
            exposure: 0.0,
            temperature: 0.0,
            color: [0.0; 3],
            rgb: [0.0; 3],
            r: 0.0,
            g: 0.0,
            b: 0.0,
            radius: 0.0,
            spot_size: 0.0,
            spot_blend: 0.0,
            spotsize: 0.0,
            spotblend: 0.0,
            sun_angle: 0.0,
            area_shape: String::new(),
            area_shape_id: 0,
            area_size: 0.0,
            area_size_x: 0.0,
            area_size_y: 0.0,
            area_size_z: 0.0,
            area_spread: 0.0,
            use_shadow: false,
            use_soft_falloff: false,
            use_temperature: false,
            normalized: false,
            use_nodes: false,
            mode: 0,
        }
    }

    pub fn from_value(v: Value<'_>) -> Self {
        let blend = v.file();
        let mut w = W::new();
        w.u64(blend.handle());
        v.write_ref(&mut w);
        match call_ok(blend, OP_LIGHT_FROM_VALUE, &w.buf) {
            Ok(out) => decode(&out, read_light).unwrap_or_else(|_| Self::empty()),
            Err(_) => Self::empty(),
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
    fn empty() -> Self {
        Self {
            old: 0,
            name: String::new(),
            color: [0.0; 3],
            rgb: [0.0; 3],
            horr: 0.0,
            horg: 0.0,
            horb: 0.0,
            exposure: 0.0,
            exp: 0.0,
            range: 0.0,
            mode: 0,
            flag: 0,
            use_nodes: false,
            use_mist: false,
            mist_type: String::new(),
            mist_intensity: 0.0,
            mist_start: 0.0,
            mist_depth: 0.0,
            mist_height: 0.0,
            ao_distance: 0.0,
            ao_energy: 0.0,
            probe_resolution: 0,
            sun_threshold: 0.0,
            sun_angle: 0.0,
            sun_shadow_maximum_resolution: 0.0,
            sun_shadow_jitter_overblur: 0.0,
            sun_shadow_filter_radius: 0.0,
            use_sun_shadow: false,
        }
    }

    pub fn from_value(v: Value<'_>) -> Self {
        let blend = v.file();
        let mut w = W::new();
        w.u64(blend.handle());
        v.write_ref(&mut w);
        match call_ok(blend, OP_WORLD_FROM_VALUE, &w.buf) {
            Ok(out) => decode(&out, read_world).unwrap_or_else(|_| Self::empty()),
            Err(_) => Self::empty(),
        }
    }
}

/// Which visibility flags select instanced objects, as in Blender's dupli pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceMode {
    Render,
    Viewport,
}

/// Resource bounds for malformed or pathologically nested instance graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceLimits {
    pub max_depth: usize,
    pub max_instances: usize,
    pub max_work: usize,
}

impl Default for InstanceLimits {
    fn default() -> Self {
        Self {
            max_depth: 8,
            max_instances: usize::MAX,
            max_work: usize::MAX,
        }
    }
}

/// Collection flags from `Collection.flag`.
pub const COLLECTION_HIDE_VIEWPORT: i64 = 1 << 0;
pub const COLLECTION_HIDE_SELECT: i64 = 1 << 1;
pub const COLLECTION_HIDE_RENDER: i64 = 1 << 3;

/// `Object.transflag` bit enabling collection instancing.
pub const OB_DUPLICOLLECTION: i16 = 1 << 8;

/// Typed `Collection` record (`GR` ID).
#[derive(Debug, Clone)]
pub struct Collection {
    pub old: u64,
    pub name: String,
    pub flag: i64,
    pub instance_offset: [f32; 3],
}

impl Collection {
    fn empty() -> Self {
        Self {
            old: 0,
            name: String::new(),
            flag: 0,
            instance_offset: [0.0; 3],
        }
    }

    pub fn from_value(v: Value<'_>) -> Self {
        let blend = v.file();
        let mut w = W::new();
        w.u64(blend.handle());
        v.write_ref(&mut w);
        match call_ok(blend, OP_COLLECTION_FROM_VALUE, &w.buf) {
            Ok(out) => decode(&out, read_collection).unwrap_or_else(|_| Self::empty()),
            Err(_) => Self::empty(),
        }
    }

    pub fn hide_viewport(&self) -> bool {
        self.flag & COLLECTION_HIDE_VIEWPORT != 0
    }

    pub fn hide_render(&self) -> bool {
        self.flag & COLLECTION_HIDE_RENDER != 0
    }

    pub fn hide_select(&self) -> bool {
        self.flag & COLLECTION_HIDE_SELECT != 0
    }
}

/// One resolved object instance produced by an Empty collection instance.
#[derive(Debug, Clone)]
pub struct Instance {
    pub object: Object,
    pub matrix: Mat4,
    pub path: Vec<u64>,
    pub path_files: Vec<usize>,
    pub visibility: Visibility,
    pub file: usize,
    pub indices: Vec<u32>,
}

impl Instance {
    pub fn object_old(&self) -> u64 {
        self.object.old
    }
}

/// Owned Blood handle to the linked-files table entry behind a [`LinkedFiles`] view.
struct LinkedFilesHandle(u64);

impl Drop for LinkedFilesHandle {
    fn drop(&mut self) {
        if self.0 != 0 && hook::is_installed() {
            let _ = hook::call(OP_LINKED_DROP, &self.0.to_le_bytes(), &[], &[]);
        }
    }
}

/// File-backed collection view.
pub struct LinkedFiles<'a> {
    root: &'a Blend<'a>,
    children: Vec<Blend<'a>>,
    linked_id: LinkedFilesHandle,
    paths: Vec<Option<String>>,
}

impl<'a> LinkedFiles<'a> {
    /// Borrow a document by its graph ordinal.
    pub fn blend(&self, index: usize) -> Option<&Blend<'a>> {
        if index == 0 {
            Some(self.root)
        } else {
            self.children.get(index - 1)
        }
    }

    /// Only ID placeholders cross a file boundary.
    pub fn resolve(&self, file: usize, old: u64) -> Option<(usize, u64)> {
        if old == 0 {
            return None;
        }
        if self.blend(file)?.get(old)?.ty() != "ID" {
            return Some((file, old));
        }
        let mut w = W::new();
        w.u64(self.root.handle());
        w.u64(self.linked_id.0);
        w.u64(file as u64);
        w.u64(old);
        let (rc, out) = self.root.call(OP_LINKED_RESOLVE, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        Some((r.usize().ok()?, r.u64().ok()?))
    }

    /// Lexically resolved path of a graph file, relative to the root document directory.
    pub fn path(&self, index: usize) -> Option<&str> {
        self.paths.get(index).and_then(|p| p.as_deref())
    }

    /// Number of documents in this view (root plus loaded libraries).
    pub fn document_count(&self) -> usize {
        self.children.len() + 1
    }

    /// Resolve nested collection instances over this root and its linked files.
    pub fn collection_instances_with(
        &self,
        objects: &[Object],
        roots: &HashSet<u64>,
        mode: InstanceMode,
        limits: InstanceLimits,
    ) -> Result<Vec<Instance>> {
        let mut w = W::new();
        w.u64(self.root.handle());
        w.u64(self.linked_id.0);
        write_scene_query(&mut w, objects, roots, mode, limits);
        let out = call_ok(self.root, OP_LINKED_COLLECTION_INSTANCES, &w.buf)?;
        decode(&out, read_instances)
    }
}

fn write_scene_query(
    w: &mut W,
    objects: &[Object],
    roots: &HashSet<u64>,
    mode: InstanceMode,
    limits: InstanceLimits,
) {
    w.u64(objects.len() as u64);
    for o in objects {
        write_object(w, o);
    }
    let mut sorted: Vec<u64> = roots.iter().copied().collect();
    sorted.sort_unstable();
    w.u64s(&sorted);
    w.u8(match mode {
        InstanceMode::Render => 0,
        InstanceMode::Viewport => 1,
    });
    w.u64(limits.max_depth as u64);
    w.u64(limits.max_instances as u64);
    w.u64(limits.max_work as u64);
}

type FieldPatch = (u64, u64, u64, Vec<u8>);

fn read_patches(r: &mut R<'_>) -> std::result::Result<Vec<FieldPatch>, String> {
    let n = r.count(32)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let owner = r.u64()?;
        let old = r.u64()?;
        let offset = r.u64()?;
        let data = r.bytes()?;
        out.push((owner, old, offset, data));
    }
    Ok(out)
}

fn apply_patches(blend: &mut Blend<'_>, patches: &[FieldPatch]) -> Result<()> {
    for (owner, old, offset, data) in patches {
        let off = usize::try_from(*offset).map_err(|_| invalid("edit outside block"))?;
        let dest = blend.data_mut_in(*owner, *old)?;
        let end = off
            .checked_add(data.len())
            .ok_or_else(|| invalid("edit outside block"))?;
        let dst = dest
            .get_mut(off..end)
            .ok_or_else(|| invalid("edit outside block"))?;
        dst.copy_from_slice(data);
    }
    Ok(())
}

impl<'a> Blend<'a> {
    /// Iterate typed objects in file order.
    pub fn objects(&self) -> impl Iterator<Item = Object> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let items = decode_lossy(self, OP_OBJECTS, &w.buf, read_objects).unwrap_or_default();
        items.into_iter()
    }

    /// Decode a single object by BHead address.
    pub fn object(&self, old: u64) -> Option<Object> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        let (rc, out) = self.call(OP_OBJECT, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        read_object(&mut r).ok()
    }

    /// Resolve a static modifier reference without scanning the entire scene.
    pub fn object_world(&self, old: u64) -> Option<Mat4> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        let (rc, out) = self.call(OP_OBJECT_WORLD, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        r.mat4().ok()
    }

    /// Iterate typed cameras in file order.
    pub fn cameras(&self) -> impl Iterator<Item = Camera> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let items = decode_lossy(self, OP_CAMERAS, &w.buf, |r| {
            let n = r.count(1)?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(read_camera(r)?);
            }
            Ok(out)
        })
        .unwrap_or_default();
        items.into_iter()
    }

    /// Decode one camera datablock by ID address.
    pub fn camera(&self, old: u64) -> Option<Camera> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        let (rc, out) = self.call(OP_CAMERA, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        read_camera(&mut r).ok()
    }

    /// Iterate typed lights in file order.
    pub fn lights(&self) -> impl Iterator<Item = Light> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let items = decode_lossy(self, OP_LIGHTS, &w.buf, |r| {
            let n = r.count(1)?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(read_light(r)?);
            }
            Ok(out)
        })
        .unwrap_or_default();
        items.into_iter()
    }

    /// Decode one light datablock by ID address.
    pub fn light(&self, old: u64) -> Option<Light> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        let (rc, out) = self.call(OP_LIGHT, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        read_light(&mut r).ok()
    }

    /// Iterate typed worlds in file order.
    pub fn worlds(&self) -> impl Iterator<Item = World> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let items = decode_lossy(self, OP_WORLDS, &w.buf, |r| {
            let n = r.count(1)?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(read_world(r)?);
            }
            Ok(out)
        })
        .unwrap_or_default();
        items.into_iter()
    }

    /// Write an object's `loc` field in place.
    pub fn set_location(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_object_floats(old, &["loc"], &xyz)
    }

    /// Alias of [`Self::set_location`].
    pub fn set_translation(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_location(old, xyz)
    }

    /// Write an object's stored Euler rotation `rot` field in radians.
    pub fn set_rotation(&mut self, old: u64, xyz: [f32; 3]) -> Result<()> {
        self.set_object_floats(old, &["rot"], &xyz)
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
        self.set_object_floats(old, &["scale", "size"], &xyz)
    }

    /// Write `quat` (WXYZ) and switch the object to quaternion rotation mode.
    pub fn set_rotation_quat(&mut self, old: u64, wxyz: [f32; 4]) -> Result<()> {
        self.set_object_floats(old, &["quat"], &wxyz)?;
        self.set_i16_field(old, &["rotmode"], 0)
    }

    /// Alias of [`Self::set_rotation_quat`].
    pub fn set_quat(&mut self, old: u64, wxyz: [f32; 4]) -> Result<()> {
        self.set_rotation_quat(old, wxyz)
    }

    /// Write axis-angle rotation and switch to axis-angle mode.
    pub fn set_rotation_axis_angle(&mut self, old: u64, axis: [f32; 3], angle: f32) -> Result<()> {
        if !angle.is_finite() {
            return Err(invalid("non-finite transform value"));
        }
        self.set_object_floats(old, &["rotAxis"], &axis)?;
        self.set_object_floats(old, &["rotAngle"], &[angle])?;
        self.set_i16_field(old, &["rotmode"], -1)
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
            return Err(invalid("non-finite transform"));
        }
        self.set_location(old, loc)?;
        self.set_rotation(old, rot)?;
        self.set_scale(old, scale)
    }

    /// Write the raw `rotmode` value.
    pub fn set_rotation_mode(&mut self, old: u64, mode: i16) -> Result<()> {
        self.set_i16_field(old, &["rotmode"], mode)
    }

    fn set_object_floats(&mut self, old: u64, names: &[&str], values: &[f32]) -> Result<()> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        w.strs(names);
        w.f32s(values);
        let out = call_ok(self, OP_SET_FLOATS, &w.buf)?;
        let patches = decode(&out, read_patches)?;
        apply_patches(self, &patches)
    }

    fn set_i16_field(&mut self, old: u64, names: &[&str], value: i16) -> Result<()> {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(old);
        w.strs(names);
        w.i16(value);
        let out = call_ok(self, OP_SET_I16, &w.buf)?;
        let patches = decode(&out, read_patches)?;
        apply_patches(self, &patches)
    }

    /// Expand linked collection IDs relative to this document's location.
    pub fn open_linked_files(&self, location: &Path) -> LinkedFiles<'_> {
        let mut w = W::new();
        w.u64(self.handle());
        if w.try_path(location).is_err() {
            return LinkedFiles {
                root: self,
                children: Vec::new(),
                linked_id: LinkedFilesHandle(0),
                paths: Vec::new(),
            };
        }
        let (rc, out) = self.call(OP_OPEN_LINKED_FILES, &w.buf);
        let mut linked_id = LinkedFilesHandle(0);
        let mut paths = Vec::new();
        let mut children: Vec<Blend<'_>> = Vec::new();
        if rc == 0 {
            let mut r = R::new(&out);
            if let Ok(id) = r.u64() {
                linked_id = LinkedFilesHandle(id);
                if let Ok(path_count) = r.usize() {
                    for _ in 0..path_count {
                        match r.opt_str() {
                            Ok(p) => paths.push(p),
                            Err(_) => break,
                        }
                    }
                }
                if let Ok(child_count) = r.usize() {
                    for _ in 0..child_count {
                        match r.bytes_ref() {
                            Ok(bs) => {
                                let mut mr = R::new(bs);
                                if let Ok(child) = Blend::from_blood_meta(&mut mr) {
                                    children.push(child);
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        }
        LinkedFiles {
            root: self,
            children,
            linked_id,
            paths,
        }
    }

    /// Iterate typed collections (`GR` IDs) in file order.
    pub fn collections(&self) -> impl Iterator<Item = Collection> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        let items = decode_lossy(self, OP_COLLECTIONS, &w.buf, |r| {
            let n = r.count(1)?;
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(read_collection(r)?);
            }
            Ok(out)
        })
        .unwrap_or_default();
        items.into_iter()
    }

    /// Resolve nested Empty collection instances reachable from `roots`.
    pub fn collection_instances(
        &self,
        objects: &[Object],
        roots: &HashSet<u64>,
    ) -> Result<Vec<Instance>> {
        self.collection_instances_with(
            objects,
            roots,
            InstanceMode::Render,
            InstanceLimits::default(),
        )
    }

    /// Like [`Self::collection_instances`] with an explicit visibility mode and bounds.
    pub fn collection_instances_with(
        &self,
        objects: &[Object],
        roots: &HashSet<u64>,
        mode: InstanceMode,
        limits: InstanceLimits,
    ) -> Result<Vec<Instance>> {
        let mut w = W::new();
        w.u64(self.handle());
        write_scene_query(&mut w, objects, roots, mode, limits);
        let out = call_ok(self, OP_COLLECTION_INSTANCES, &w.buf)?;
        decode(&out, read_instances)
    }
}