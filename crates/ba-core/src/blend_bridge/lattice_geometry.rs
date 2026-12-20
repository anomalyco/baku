//! Native Lattice modifier deformation over stored SDNA lattice data.
//!
//! The control cage, interpolation types and modifier options are read from the
//! saved file records. Only options whose effect is fully represented by the
//! authored lattice are accepted; unsupported features return `None` instead of
//! applying a partial or different deformation.

use ba_blend::{Blend, mesh::Mesh, scene::Object};
use glam::{Mat4, Vec4};

const MAX_ELEMENTS: usize = 2_000_000;
const MAX_LATTICE_POINTS: usize = 2_000_000;
const MAX_WORK: usize = 128_000_000;
const OB_LATTICE: i64 = 22;
const LATTICE_INVERT_VGROUP: i64 = 1;
const KEY_LINEAR: i64 = 0;
const KEY_CARDINAL: i64 = 1;
const KEY_BSPLINE: i64 = 2;
const KEY_CATMULL_ROM: i64 = 3;

/// Apply a Lattice modifier to an authored mesh.
///
/// A modifier without a lattice object (or with a non-lattice object) is
/// disabled and leaves the mesh unchanged, matching Blender's modifier check.
pub(super) fn apply(file: &Blend<'_>, owner: &Object, old: u64, mesh: &Mesh) -> Option<Mesh> {
    let value = file.get(old)?;
    if value.ty() != "LatticeModifierData" {
        return None;
    }
    let flags = value.int("flag");
    if flags & !LATTICE_INVERT_VGROUP != 0 {
        return None;
    }
    let strength = value.float("strength");
    if !strength.is_finite() {
        return None;
    }
    let group_name = value.string("name").to_owned();
    let object_ptr = value.ptr("object");
    if object_ptr == 0 {
        return Some(mesh.clone());
    }
    let lattice_object = file.get(object_ptr).filter(|v| v.ty() == "Object")?;
    if lattice_object.int("type") != OB_LATTICE {
        return Some(mesh.clone());
    }
    if lattice_object.list("modifiers").next().is_some() {
        return None;
    }
    let data_ptr = lattice_object.ptr("data");
    if data_ptr == 0 {
        return None;
    }
    let lattice = file.get(data_ptr).filter(|v| v.ty() == "Lattice")?;
    if lattice.ptr("id.lib") != 0
        || lattice.ptr("adt") != 0
        || lattice.ptr("editlatt") != 0
        || !lattice.string("vgroup").is_empty()
    {
        return None;
    }

    let pntsu = lattice.int("pntsu");
    let pntsv = lattice.int("pntsv");
    let pntsw = lattice.int("pntsw");
    if !(1..=MAX_LATTICE_POINTS as i64).contains(&pntsu)
        || !(1..=MAX_LATTICE_POINTS as i64).contains(&pntsv)
        || !(1..=MAX_LATTICE_POINTS as i64).contains(&pntsw)
    {
        return None;
    }
    let (pntsu, pntsv, pntsw) = (pntsu as usize, pntsv as usize, pntsw as usize);
    let total_points = pntsu
        .checked_mul(pntsv)
        .and_then(|n| n.checked_mul(pntsw))?;
    if total_points == 0 || total_points > MAX_LATTICE_POINTS {
        return None;
    }
    let typeu = lattice.int("typeu");
    let typev = lattice.int("typev");
    let typew = lattice.int("typew");
    if ![typeu, typev, typew]
        .iter()
        .all(|t| (KEY_LINEAR..=KEY_CATMULL_ROM).contains(t))
    {
        return None;
    }
    let fu = lattice.float("fu");
    let fv = lattice.float("fv");
    let fw = lattice.float("fw");
    let du = lattice.float("du");
    let dv = lattice.float("dv");
    let dw = lattice.float("dw");
    if ![fu, fv, fw, du, dv, dw].iter().all(|v| v.is_finite()) {
        return None;
    }
    if lattice.ptr("def") == 0 {
        return None;
    }
    let mut control = Vec::with_capacity(total_points);
    for point in lattice.array("def").take(total_points + 1) {
        if point.ty() != "BPoint" {
            return None;
        }
        let co = point.floats::<3>("vec");
        if co.iter().any(|v| !v.is_finite()) {
            return None;
        }
        control.push(co);
    }
    if control.len() != total_points {
        return None;
    }

    if lattice.ptr("key") != 0 {
        // Lattices store one float3 per control point, just like mesh
        // keys. Do not bind vertex masks against the deformed object.
        use ba_anim::shape;
        let key = lattice.follow("key")?;
        if key.ptr("adt") != 0
            || usize::try_from(key.int("totkey"))
                .ok()?
                .checked_mul(total_points)?
                > MAX_LATTICE_POINTS
        {
            return None;
        }
        let keys = shape::shape_keys(lattice).ok()??;
        if keys.blocks.iter().any(|b| !b.vertex_group.is_empty()) {
            return None;
        }
        let prepared = shape::prepare(
            &keys,
            &Mesh {
                positions: control,
                ..Mesh::default()
            },
        )
        .ok()?;
        let weights = keys.blocks.iter().map(|b| b.value).collect::<Vec<_>>();
        let coefficients = shape::coefficients(&keys, &weights, keys.time).ok()?;
        control = shape::blend(&prepared, &coefficients)
            .ok()?
            .into_iter()
            .map(|p| p.to_array())
            .collect();
    }

    if mesh.positions.len() > MAX_ELEMENTS
        || mesh.corner_verts.len() > MAX_ELEMENTS
        || mesh.face_offsets.len() > MAX_ELEMENTS
    {
        return None;
    }
    if mesh
        .positions
        .iter()
        .any(|p| p.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let work = mesh.positions.len().checked_mul(64)?;
    if work > MAX_WORK {
        return None;
    }

    // The owner has already been sampled for the current frame. A parent
    // with a pose action is not a static reference, but ordinary object
    // parenting still supplies a valid world transform here. Bone parents
    // and object constraints are resolved later and cannot use this path.
    let mut parent = file.get(owner.old)?;
    for depth in 0..64 {
        if parent.int("partype") & 15 != 0
            || parent.ptr("constraints.first") != 0
            || parent.ptr("id.lib") != 0
        {
            return None;
        }
        if parent.ptr("parent") == 0 {
            break;
        }
        if depth == 63 {
            return None;
        }
        parent = parent.follow("parent").filter(|v| v.ty() == "Object")?;
    }
    let target_world = affine_matrix(&owner.matrix_world)?;
    let lattice_world = affine_matrix(&file.object_world(object_ptr)?)?;
    let inv_lattice = invert(lattice_world)?;
    let latmat = inv_lattice * target_world;
    if !latmat.is_finite() {
        return None;
    }
    let imat = invert(latmat)?;

    let mut lattice_data = Vec::with_capacity(total_points);
    for (i, [x, y, z]) in control.into_iter().enumerate() {
        let [u, v, w] = [i % pntsu, (i / pntsu) % pntsv, i / (pntsu * pntsv)];
        let delta = Vec4::new(
            x - (fu + u as f32 * du),
            y - (fv + v as f32 * dv),
            z - (fw + w as f32 * dw),
            0.,
        );
        let out = imat * delta;
        let vector = [out.x, out.y, out.z];
        if vector.iter().any(|v| !v.is_finite()) {
            return None;
        }
        lattice_data.push(vector);
    }

    if mesh.positions.is_empty() {
        return Some(mesh.clone());
    }

    let group_index = if group_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|name| name == &group_name)
    };
    if !group_name.is_empty()
        && (group_index.is_none() || mesh.weights.len() != mesh.positions.len())
    {
        return None;
    }
    let use_mesh_weights = group_index.is_some();
    let invert = flags & LATTICE_INVERT_VGROUP != 0;
    let grid = LatticeGrid {
        pntsu,
        pntsv,
        pntsw,
        fu,
        fv,
        fw,
        du,
        dv,
        dw,
        typeu,
        typev,
        typew,
        latmat,
        data: &lattice_data,
    };

    let mut positions = Vec::with_capacity(mesh.positions.len());
    for (index, &original) in mesh.positions.iter().enumerate() {
        let mut co = original;
        let weight = if use_mesh_weights {
            let group = group_index?;
            let raw = mesh.weights[index]
                .iter()
                .find(|&&(id, _)| id as usize == group)
                .map(|&(_, w)| w)
                .unwrap_or(0.0);
            let weight = if invert { 1.0 - raw } else { raw };
            if weight > 0.0 {
                Some(weight * strength)
            } else {
                None
            }
        } else {
            Some(strength)
        };
        if let Some(weight) = weight {
            co = grid.eval(original, weight)?;
            if co.iter().any(|v| !v.is_finite()) {
                return None;
            }
        }
        positions.push(co);
    }

    let mut out = mesh.clone();
    out.positions = positions;
    out.custom_normals = None;
    out.normals.clear();
    Some(out)
}

struct LatticeGrid<'a> {
    pntsu: usize,
    pntsv: usize,
    pntsw: usize,
    fu: f32,
    fv: f32,
    fw: f32,
    du: f32,
    dv: f32,
    dw: f32,
    typeu: i64,
    typev: i64,
    typew: i64,
    latmat: Mat4,
    data: &'a [[f32; 3]],
}

impl LatticeGrid<'_> {
    fn eval(&self, co: [f32; 3], weight: f32) -> Option<[f32; 3]> {
        let vec = self.latmat * Vec4::new(co[0], co[1], co[2], 1.0);
        let (ui, tu) = axis_sample(vec.x, self.pntsu, self.fu, self.du, self.typeu)?;
        let (vi, tv) = axis_sample(vec.y, self.pntsv, self.fv, self.dv, self.typev)?;
        let (wi, tw) = axis_sample(vec.z, self.pntsw, self.fw, self.dw, self.typew)?;
        let w_stride = (self.pntsu * self.pntsv) as i64;
        let idx_w_max = ((self.pntsw - 1) * self.pntsu * self.pntsv) as i64;
        let idx_v_max = ((self.pntsv - 1) * self.pntsu) as i64;
        let idx_u_max = (self.pntsu - 1) as i64;
        let mut out = co;
        for (k_w, &tw_value) in tw.iter().enumerate() {
            let ww = wi - 1 + k_w as i64;
            let idx_w = (ww * w_stride).clamp(0, idx_w_max);
            let w_weight = weight * tw_value;
            for (k_v, &tv_value) in tv.iter().enumerate() {
                let vv = vi - 1 + k_v as i64;
                let idx_v = (vv * self.pntsu as i64).clamp(0, idx_v_max);
                let v_weight = w_weight * tv_value;
                for (k_u, &tu_value) in tu.iter().enumerate() {
                    let uu = ui - 1 + k_u as i64;
                    let idx_u = uu.clamp(0, idx_u_max);
                    let u_weight = v_weight * tu_value;
                    let idx = (idx_w + idx_v + idx_u) as usize;
                    let point = self.data.get(idx)?;
                    out[0] += point[0] * u_weight;
                    out[1] += point[1] * u_weight;
                    out[2] += point[2] * u_weight;
                }
            }
        }
        Some(out)
    }
}

fn axis_sample(
    coord: f32,
    points: usize,
    offset: f32,
    step: f32,
    ty: i64,
) -> Option<(i64, [f32; 4])> {
    if points <= 1 {
        return Some((0, [0.0, 1.0, 0.0, 0.0]));
    }
    let limit = points as f32;
    if !coord.is_finite() || step == 0. {
        return None;
    }
    let mut value = (coord - offset) / step;
    if value <= -2.0 {
        value = -2.0;
    } else if value >= limit {
        value = limit;
    }
    let index = value.floor() as i64;
    let t = value - index as f32;
    Some((index, curve_position_weights(t, ty)?))
}

fn curve_position_weights(t: f32, ty: i64) -> Option<[f32; 4]> {
    let t2 = t * t;
    let t3 = t2 * t;
    Some(match ty {
        KEY_LINEAR => [0.0, -t + 1.0, t, 0.0],
        KEY_CARDINAL => {
            let fc = 0.71;
            [
                -fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2,
            ]
        }
        KEY_BSPLINE => [
            -0.166_666_66 * t3 + 0.5 * t2 - 0.5 * t + 0.166_666_66,
            0.5 * t3 - t2 + 0.666_666_7,
            -0.5 * t3 + 0.5 * t2 + 0.5 * t + 0.166_666_66,
            0.166_666_66 * t3,
        ],
        KEY_CATMULL_ROM => {
            let fc = 0.5;
            [
                -fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2,
            ]
        }
        _ => return None,
    })
}

fn affine_matrix(matrix: &ba_blend::scene::Mat4) -> Option<Mat4> {
    let matrix = Mat4::from_cols_array_2d(matrix);
    if !matrix.is_finite() || !matrix.row(3).abs_diff_eq(Vec4::W, 1e-4) {
        return None;
    }
    Some(matrix)
}

fn invert(matrix: Mat4) -> Option<Mat4> {
    let determinant = matrix.determinant();
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let inverse = matrix.inverse();
    (inverse.is_finite() && affine_mat4(inverse)).then_some(inverse)
}

fn affine_mat4(matrix: Mat4) -> bool {
    matrix.row(3).abs_diff_eq(Vec4::W, 1e-4)
}
