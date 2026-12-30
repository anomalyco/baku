//! Scene-free raw GPU cloth settle and generic bend-fold entry points.
//!
//! These calls borrow caller buffers for the duration of one invocation. The
//! settle call always uses the real wgpu cloth solver in `ba-cloth-gpu`; there
//! is no CPU fallback.

use super::*;
use ba_cloth_gpu::garment::folds::{BendHinge, bend_folds, vertex_fold_delta};
use ba_cloth_gpu::garment::{Body, Config, Frame, Garment, Material, Rest, RestFold, Simulation};
use ba_cloth_gpu::{Face, Point};
use std::ffi::c_char;

/// Flag for [`BaClothRawInput::flags`]: enable cloth self-collision.
pub const BA_CLOTH_RAW_SELF_COLLIDE: u32 = 1;
/// Flag for [`BaClothRawInput::flags`]: fold to a flat rest shape instead of the
/// angles of `rest_positions`.
pub const BA_CLOTH_RAW_FLAT_BEND: u32 = 2;
/// Open colliders are wound outward. Recover local initial overlap on their front side.
pub const BA_CLOTH_RAW_EXTERIOR: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaClothRawInput {
    pub struct_size: u32,
    pub flags: u32,
    pub rest_positions: *const f32,
    pub initial_positions: *const f32,
    pub vert_count: usize,
    pub tris: *const u32,
    pub tri_count: usize,
    pub pins: *const f32,
    pub target_positions: *const f32,
    pub collider_verts: *const f32,
    pub collider_vert_count: usize,
    pub collider_tris: *const u32,
    pub collider_tri_count: usize,
    pub layer_ids: *const u32,
    pub stiffness: f32,
    pub bend_stiffness: f32,
    pub damping: f32,
    pub gravity: [f32; 3],
    pub thickness: f32,
    pub friction: f32,
    pub mass: f32,
    pub substeps: u32,
    pub settle_steps: u32,
    pub settle_tol: f32,
    pub dt: f32,
    pub material_name: *const c_char,
}

/// Optional tail of a raw settle request. Pass `&input.base` with the size of
/// the complete descriptor. A null field keeps the original material policy.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaClothRawFit {
    pub base: BaClothRawInput,
    /// Extra distance to keep from colliders, in metres, independent of fabric thickness.
    pub gap: f32,
    /// Frames over which to close the paired edges (zero starts welded).
    pub seam_frames: u32,
    /// Six floats per input triangle: three (weft, warp) coordinates in metres.
    pub pattern: *const [[f32; 2]; 3],
    /// Explicit spring constant in N/m per vertex. Zero uses the base pin weights.
    pub pin_stiffness: *const f32,
    /// Warp and weft rest-length multiplier per vertex.
    pub elastic: *const [f32; 2],
    /// Bending stiffness multiplier per vertex.
    pub bend_scale: *const f32,
    pub seam_pairs: *const [u32; 2],
    pub seam_count: usize,
}

impl Default for BaClothRawFit {
    fn default() -> Self {
        Self {
            base: BaClothRawInput {
                struct_size: size_of::<Self>() as u32,
                ..Default::default()
            },
            gap: 0.,
            seam_frames: 0,
            pattern: std::ptr::null(),
            pin_stiffness: std::ptr::null(),
            elastic: std::ptr::null(),
            bend_scale: std::ptr::null(),
            seam_pairs: std::ptr::null(),
            seam_count: 0,
        }
    }
}

impl Default for BaClothRawInput {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            flags: 0,
            rest_positions: std::ptr::null(),
            initial_positions: std::ptr::null(),
            vert_count: 0,
            tris: std::ptr::null(),
            tri_count: 0,
            pins: std::ptr::null(),
            target_positions: std::ptr::null(),
            collider_verts: std::ptr::null(),
            collider_vert_count: 0,
            collider_tris: std::ptr::null(),
            collider_tri_count: 0,
            layer_ids: std::ptr::null(),
            stiffness: 0.,
            bend_stiffness: 0.,
            damping: 0.,
            gravity: [0., 0., -9.81],
            thickness: 0.,
            friction: 0.,
            mass: 0.,
            substeps: 0,
            settle_steps: 1,
            settle_tol: 1e-4,
            dt: 1. / 24.,
            material_name: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaClothBendHinge {
    pub origin: [f32; 3],
    pub axis: [f32; 3],
    pub limb_dir: [f32; 3],
    pub bend_rad: f32,
    pub radius: f32,
    pub span: f32,
    pub amplitude: f32,
    pub frequency: f32,
    pub sharpness: f32,
}

impl Default for BaClothBendHinge {
    fn default() -> Self {
        Self {
            origin: [0.; 3],
            axis: [0., 0., 1.],
            limb_dir: [0., 1., 0.],
            bend_rad: 0.,
            radius: 0.1,
            span: 0.2,
            amplitude: 0.,
            frequency: 10.,
            sharpness: 1.,
        }
    }
}

impl From<BaClothBendHinge> for BendHinge {
    fn from(h: BaClothBendHinge) -> Self {
        Self {
            origin: h.origin,
            axis: h.axis,
            limb_dir: h.limb_dir,
            bend_rad: h.bend_rad,
            radius: h.radius,
            span: h.span,
            amplitude: h.amplitude,
            frequency: h.frequency,
            sharpness: h.sharpness,
        }
    }
}

unsafe fn slice_mut<'a, T>(p: *mut T, n: usize) -> Result<&'a mut [T]> {
    if n == 0 {
        return Ok(unsafe {
            std::slice::from_raw_parts_mut(std::ptr::NonNull::<T>::dangling().as_ptr(), 0)
        });
    }
    if n > isize::MAX as usize / std::mem::size_of::<T>() {
        return Err(invalid("slice size overflow"));
    }
    unsafe { Ok(std::slice::from_raw_parts_mut(pointer(p)?.as_ptr(), n)) }
}

unsafe fn read_points(p: *const f32, count: usize, what: &str) -> Result<Vec<Point>> {
    if count == 0 {
        return Err(invalid(&format!("{what} count must be positive")));
    }
    let len = count
        .checked_mul(3)
        .ok_or_else(|| invalid(&format!("{what} count overflow")))?;
    let raw = unsafe { slice(p, len) }?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<3>().0 {
        let point = *chunk;
        if !point.iter().all(|v| v.is_finite()) {
            return Err(invalid(&format!("{what} has a non-finite value")));
        }
        out.push(point);
    }
    Ok(out)
}

unsafe fn read_faces(
    p: *const u32,
    count: usize,
    vert_count: usize,
    what: &str,
) -> Result<Vec<Face>> {
    if count == 0 {
        return Err(invalid(&format!("{what} count must be positive")));
    }
    let len = count
        .checked_mul(3)
        .ok_or_else(|| invalid(&format!("{what} count overflow")))?;
    let raw = unsafe { slice(p, len) }?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<3>().0 {
        let face = *chunk;
        if face.iter().any(|&i| i as usize >= vert_count) {
            return Err(invalid(&format!("{what} has an out-of-range index")));
        }
        out.push(face);
    }
    Ok(out)
}

/// Moves vertices that were pinned only because every triangle they touch is a
/// sliver by the displacement of the solved cloth around them. A sliver lip on
/// a moving hem would otherwise stay frozen in its initial place and tear away
/// from its neighbours instead of riding along with them.
fn propagate_pinned_slivers(
    points: &mut [Point],
    initial: &[Point],
    tris: &[Face],
    sliver: &[bool],
) {
    let n = points.len();
    if sliver.len() != n || !sliver.iter().any(|&s| s) {
        return;
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &[a, b, c] in tris {
        for [x, y] in [[a, b], [b, c], [c, a]] {
            let (x, y) = (x as usize, y as usize);
            if !adj[x].contains(&(y as u32)) {
                adj[x].push(y as u32);
            }
            if !adj[y].contains(&(x as u32)) {
                adj[y].push(x as u32);
            }
        }
    }
    let mut delta: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            if sliver[i] {
                [0.; 3]
            } else {
                [
                    points[i][0] - initial[i][0],
                    points[i][1] - initial[i][1],
                    points[i][2] - initial[i][2],
                ]
            }
        })
        .collect();
    // Harmonic extension from the active neighbours: Gauss-Seidel converges
    // quickly for the short sliver strips that occur on real meshes.
    for _ in 0..128 {
        let mut max_change = 0f32;
        for v in 0..n {
            if !sliver[v] || adj[v].is_empty() {
                continue;
            }
            let mut sum = [0f32; 3];
            let count = adj[v].len() as f32;
            for &u in &adj[v] {
                let d = delta[u as usize];
                sum[0] += d[0];
                sum[1] += d[1];
                sum[2] += d[2];
            }
            let next = [sum[0] / count, sum[1] / count, sum[2] / count];
            let change = (next[0] - delta[v][0]).abs()
                + (next[1] - delta[v][1]).abs()
                + (next[2] - delta[v][2]).abs();
            max_change = max_change.max(change);
            delta[v] = next;
        }
        if max_change < 1e-7 {
            break;
        }
    }
    for v in 0..n {
        if sliver[v] {
            points[v] = [
                initial[v][0] + delta[v][0],
                initial[v][1] + delta[v][1],
                initial[v][2] + delta[v][2],
            ];
        }
    }
}

// Setup and evaluation can request exactly the same fit on the same thread.
// Retain only the last successful result, never a device or caller pointer.
struct LastFit {
    key: [u8; 32],
    points: Vec<Point>,
}

thread_local! {
    static LAST_FIT: std::cell::RefCell<Option<LastFit>> = const { std::cell::RefCell::new(None) };
}

/// # Safety
/// The descriptor (including [`BaClothRawFit`] when its size is supplied)
/// and all referenced arrays must be readable for their declared
/// sizes. `out_positions` must hold `vert_count * 3` writable floats, and
/// `out_folds` when non-null must hold `vert_count` writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_cloth_settle_raw(
    input: *const BaClothRawInput,
    out_positions: *mut f32,
    out_folds: *mut f32,
) -> BaStatus {
    boundary(|| unsafe {
        let raw = pointer(input.cast_mut())?;
        let size = std::ptr::read(raw.as_ptr().cast::<u32>()) as usize;
        let fit = if size == size_of::<BaClothRawFit>() {
            raw.cast::<BaClothRawFit>().read()
        } else if size == 0 || size == size_of::<BaClothRawInput>() {
            BaClothRawFit {
                base: raw.read(),
                ..Default::default()
            }
        } else {
            return Err(invalid("BaClothRawInput struct_size mismatch"));
        };
        if !fit.gap.is_finite() || fit.gap < 0. {
            return Err(invalid(
                "cloth collider gap must be finite and non-negative",
            ));
        }
        let c = fit.base;
        if c.flags & !(BA_CLOTH_RAW_SELF_COLLIDE | BA_CLOTH_RAW_FLAT_BEND | BA_CLOTH_RAW_EXTERIOR)
            != 0
        {
            return Err(invalid("unknown cloth raw flags"));
        }
        if c.vert_count == 0 || c.tri_count == 0 {
            return Err(invalid("cloth needs vertices and triangles"));
        }
        let scalar_values = [
            c.stiffness,
            c.bend_stiffness,
            c.damping,
            c.gravity[0],
            c.gravity[1],
            c.gravity[2],
            c.thickness,
            c.friction,
            c.mass,
            c.settle_tol,
            c.dt,
        ];
        if !scalar_values.iter().all(|v| v.is_finite()) {
            return Err(invalid("cloth raw input has a non-finite scalar"));
        }
        if c.dt <= 0. || c.settle_tol < 0. || c.damping < 0. {
            return Err(invalid("cloth raw dt and tolerances are invalid"));
        }
        if c.settle_steps == 0 {
            return Err(invalid("cloth raw settle_steps must be positive"));
        }
        let rest = read_points(c.rest_positions, c.vert_count, "rest positions")?;
        let initial = if c.initial_positions.is_null() {
            rest.clone()
        } else {
            read_points(c.initial_positions, c.vert_count, "initial positions")?
        };
        let all_tris = read_faces(c.tris, c.tri_count, c.vert_count, "cloth triangles")?;
        let pattern = if fit.pattern.is_null() {
            &[][..]
        } else {
            slice(fit.pattern, c.tri_count)?
        };
        let mut corners = Vec::with_capacity(pattern.len());
        let pins = if c.pins.is_null() {
            vec![]
        } else {
            let p = slice(c.pins, c.vert_count)?;
            if !p.iter().all(|v| v.is_finite() && (0. ..=1.).contains(v)) {
                return Err(invalid("cloth pins must be finite and in 0..1"));
            }
            p.to_vec()
        };
        let targets = if c.target_positions.is_null() {
            initial.clone()
        } else {
            read_points(c.target_positions, c.vert_count, "target positions")?
        };
        let mut layer_ids = if c.layer_ids.is_null() {
            vec![]
        } else {
            slice(c.layer_ids, c.tri_count)?.to_vec()
        };
        // Keep vertex numbering 1:1 with the input, but drop triangles that have
        // repeated indices or no area at rest: they have no bending hinge and
        // would make a zero-area rest constraint.
        let mut tris = Vec::with_capacity(all_tris.len());
        let mut kept_layers = Vec::with_capacity(layer_ids.len());
        for (t, &[a, b, c]) in all_tris.iter().enumerate() {
            if a == b || b == c || a == c {
                continue;
            }
            let pa = rest[a as usize];
            let pb = rest[b as usize];
            let pc = rest[c as usize];
            let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let area2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
            let longest2 = [ab, ac, [pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]]]
                .map(|d| d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                .into_iter()
                .fold(0f32, f32::max);
            if !area2.is_finite() || area2 <= 1e-24 * longest2 * longest2 {
                continue;
            }
            tris.push([a, b, c]);
            if !pattern.is_empty() {
                corners.push(pattern[t]);
            }
            if !layer_ids.is_empty() {
                kept_layers.push(layer_ids[t]);
            }
        }
        if tris.is_empty() {
            return Err(invalid("cloth has no non-degenerate triangles"));
        }
        if !layer_ids.is_empty() {
            layer_ids = kept_layers;
        }
        let material_name = if c.material_name.is_null() {
            None
        } else {
            let name = raw_cstr(c.material_name).map_err(|_| invalid("invalid material_name"))?;
            if name.is_empty() { None } else { Some(name) }
        };
        let mut material = match material_name.as_deref() {
            Some(name) => Material::named(name).map_err(|e| invalid(&e))?,
            None => {
                let mut m = Material::named("cotton_poplin").map_err(|e| invalid(&e))?;
                m.name = "raw".into();
                m
            }
        };
        if c.mass > 0. {
            material.kg_m2 = c.mass;
        }
        if c.thickness > 0. {
            material.thickness = c.thickness;
        }
        if c.friction > 0. {
            let f = c.friction;
            material.friction = [f, f * 0.85];
            material.body_friction = [f * 0.8, f * 0.7];
        }
        if c.stiffness > 0. {
            let s = c.stiffness;
            let ratio = if material.stretch[0] > 0. {
                (material.shear / material.stretch[0]).clamp(0.005, 0.5)
            } else {
                0.03
            };
            material.stretch = [s, s * 0.85];
            material.shear = (s * ratio).max(1e-6);
        }
        if c.bend_stiffness > 0. {
            let b = c.bend_stiffness;
            material.bend = [b, b * 0.85, b * 0.62];
        }
        material.validate().map_err(|e| invalid(&e))?;
        let mut g = Garment::new("raw cloth", initial.clone(), tris.clone(), material);
        g.rest = if corners.is_empty() {
            Rest::Shape {
                positions: rest.clone(),
                warp: [0., 0., 1.],
            }
        } else {
            Rest::Pattern { corners }
        };
        if !fit.pin_stiffness.is_null() {
            g.pin_stiffness = slice(fit.pin_stiffness, c.vert_count)?.to_vec();
            if g.pin_stiffness.iter().any(|k| k.is_nan() || *k < 0.) {
                return Err(invalid("pin stiffness must be non-negative"));
            }
        }
        if !fit.elastic.is_null() {
            g.elastic = slice(fit.elastic, c.vert_count)?.to_vec();
        }
        if !fit.bend_scale.is_null() {
            g.stiffness = slice(fit.bend_scale, c.vert_count)?.to_vec();
        }
        let mut scales = g.elastic.iter().flatten().chain(&g.stiffness);
        if scales.any(|k| !k.is_finite() || *k <= 0.) {
            return Err(invalid(
                "elastic and bend scales must be finite and positive",
            ));
        }
        if fit.seam_count != 0 {
            let pairs = slice(fit.seam_pairs, fit.seam_count)?;
            if pairs
                .iter()
                .any(|&[a, b]| a == b || a.max(b) as usize >= c.vert_count)
            {
                return Err(invalid("a stitch requires two distinct cloth vertices"));
            }
            g.seams.push(ba_cloth_gpu::garment::Seam {
                pairs: pairs.to_vec(),
                start_frame: 0,
                frames: fit.seam_frames,
            });
        }
        g.folds = if c.flags & BA_CLOTH_RAW_FLAT_BEND != 0 {
            RestFold::Flat
        } else {
            RestFold::FromShape
        };
        g.pins = pins;
        g.triangle_layer = layer_ids;
        let (collider_positions, collider_triangles) =
            match (c.collider_vert_count, c.collider_tri_count) {
                (0, 0) => (vec![], vec![]),
                (v, t) if v > 0 && t > 0 => (
                    read_points(c.collider_verts, v, "collider vertices")?,
                    read_faces(c.collider_tris, t, v, "collider triangles")?,
                ),
                _ => {
                    return Err(invalid(
                        "collider vertices and triangles must both be present",
                    ));
                }
            };
        // Preserve whole shells: clipping individual triangles opens a closed
        // volume and changes its contact side. The GPU BVH culls distant faces.
        let bodies = if collider_triangles.is_empty() {
            vec![]
        } else {
            vec![Body {
                name: "raw collider".into(),
                positions: collider_positions,
                triangles: collider_triangles,
                friction: 1.,
                gap: fit.gap,
            }]
        };
        let config = Config {
            fps: 1. / c.dt,
            gravity: c.gravity,
            damping: c.damping,
            substeps: (c.substeps > 0).then_some(c.substeps),
            self_collision: c.flags & BA_CLOTH_RAW_SELF_COLLIDE != 0,
            exterior_contact: c.flags & BA_CLOTH_RAW_EXTERIOR != 0,
            ..Default::default()
        };
        let garments = [g];
        let key = (size == size_of::<BaClothRawFit>()).then(|| {
            ba_cloth_gpu::garment::cache::settle_key(
                &config,
                &garments,
                &bodies,
                &targets,
                c.settle_steps,
                c.settle_tol,
            )
        });
        let previous = key.and_then(|key| {
            LAST_FIT.with_borrow(|last| {
                last.as_ref()
                    .filter(|fit| fit.key == key)
                    .map(|fit| fit.points.clone())
            })
        });
        let points = if let Some(points) = previous {
            points
        } else {
            let mut sim = Simulation::new(config, &garments, &bodies).map_err(|e| engine(&e))?;
            let frame = Frame {
                targets: &targets,
                ..Default::default()
            };
            let (mut points, _) = sim
                .settle(&frame, c.settle_steps, c.settle_tol)
                .map_err(|e| engine(&e))?;
            propagate_pinned_slivers(&mut points, &initial, &tris, &sim.pinned_slivers());
            if points.len() != c.vert_count || !points.iter().flatten().all(|v| v.is_finite()) {
                return Err(engine("cloth solver returned an invalid result"));
            }
            if let Some(key) = key {
                LAST_FIT.set(Some(LastFit {
                    key,
                    points: points.clone(),
                }));
            }
            points
        };
        let dst_len = c
            .vert_count
            .checked_mul(3)
            .ok_or_else(|| invalid("out_positions size overflow"))?;
        let dst = slice_mut(out_positions, dst_len)?;
        for (i, p) in points.iter().enumerate() {
            dst[i * 3..i * 3 + 3].copy_from_slice(p);
        }
        if !out_folds.is_null() {
            let folds = vertex_fold_delta(&rest, &points, &tris).map_err(|e| engine(&e))?;
            let dst = slice_mut(out_folds, c.vert_count)?;
            dst.copy_from_slice(&folds);
        }
        Ok(())
    })
}

/// # Safety
/// `rest_pos` and `posed_pos` must hold `vert_count` xyz triples, `tris` must
/// hold `tri_count` index triples, and `hinges` must hold `hinge_count` records.
/// Non-null `out_pos` must hold `vert_count * 3` writable floats and non-null
/// `out_slack` must hold `vert_count` writable floats, disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_cloth_folds_raw(
    rest_pos: *const f32,
    posed_pos: *const f32,
    vert_count: usize,
    tris: *const u32,
    tri_count: usize,
    hinges: *const BaClothBendHinge,
    hinge_count: usize,
    out_pos: *mut f32,
    out_slack: *mut f32,
) -> BaStatus {
    boundary(|| unsafe {
        if vert_count == 0 || tri_count == 0 {
            return Err(invalid("fold mesh needs vertices and triangles"));
        }
        let rest = read_points(rest_pos, vert_count, "rest positions")?;
        let posed = read_points(posed_pos, vert_count, "posed positions")?;
        let faces = read_faces(tris, tri_count, vert_count, "fold triangles")?;
        let raw_hinges = slice(hinges, hinge_count)?;
        let parsed: Vec<BendHinge> = raw_hinges.iter().copied().map(Into::into).collect();
        let (positions, slack) =
            bend_folds(&rest, &posed, &faces, &parsed).map_err(|e| invalid(&e))?;
        if !out_pos.is_null() {
            let dst_len = vert_count
                .checked_mul(3)
                .ok_or_else(|| invalid("out_pos size overflow"))?;
            let dst = slice_mut(out_pos, dst_len)?;
            for (i, p) in positions.iter().enumerate() {
                dst[i * 3..i * 3 + 3].copy_from_slice(p);
            }
        }
        if !out_slack.is_null() {
            let dst = slice_mut(out_slack, vert_count)?;
            dst.copy_from_slice(&slack);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn grid(nx: usize, ny: usize, size: f32, z: f32) -> (Vec<Point>, Vec<Face>) {
        let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
        let mut points = Vec::new();
        for j in 0..=ny {
            for i in 0..=nx {
                points.push([
                    (i as f32 / nx as f32 - 0.5) * size,
                    (j as f32 / ny as f32 - 0.5) * size,
                    z,
                ]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                tris.extend([[a, b, c], [a, c, d]]);
            }
        }
        (points, tris)
    }

    #[test]
    fn raw_settle_accepts_flat_bend_and_disconnected_collider() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let (rest, mut tris) = grid(4, 4, 0.2, 0.1);
        // A repeated-index degenerate triangle must be skipped, not rejected.
        tris.push([0, 0, 1]);
        // Open shell collider, plus a far triangle that AABB culling drops.
        let collider = [
            [-0.3, -0.3, 0.],
            [0.3, -0.3, 0.],
            [0.3, 0.3, 0.],
            [-0.3, 0.3, 0.],
            [10., 10., 10.],
            [11., 10., 10.],
            [10., 11., 10.],
        ];
        let collider_tris = [[0, 1, 2], [0, 2, 3], [4, 5, 6]];
        let name = CString::new("suiting").unwrap();
        let mut out = vec![0f32; rest.len() * 3];
        let input = BaClothRawInput {
            flags: BA_CLOTH_RAW_FLAT_BEND,
            rest_positions: rest.as_ptr().cast(),
            initial_positions: rest.as_ptr().cast(),
            vert_count: rest.len(),
            tris: tris.as_ptr().cast(),
            tri_count: tris.len(),
            collider_verts: collider.as_ptr().cast(),
            collider_vert_count: collider.len(),
            collider_tris: collider_tris.as_ptr().cast(),
            collider_tri_count: collider_tris.len(),
            stiffness: 1200.,
            bend_stiffness: 1e-5,
            damping: 0.05,
            gravity: [0., 0., -9.81],
            thickness: 0.0007,
            friction: 0.45,
            mass: 0.2,
            substeps: 8,
            settle_steps: 4,
            settle_tol: 1e-4,
            dt: 1. / 60.,
            material_name: name.as_ptr(),
            ..Default::default()
        };
        let status = unsafe { ba_cloth_settle_raw(&input, out.as_mut_ptr(), std::ptr::null_mut()) };
        assert_eq!(status, BaStatus::Ok, "{}", crate::last_error_string());
        assert!(out.iter().all(|v| v.is_finite()));
        // Preset values survive when every override is zero.
        let zero = BaClothRawInput {
            flags: BA_CLOTH_RAW_FLAT_BEND,
            rest_positions: rest.as_ptr().cast(),
            vert_count: rest.len(),
            tris: tris.as_ptr().cast(),
            tri_count: tris.len(),
            material_name: name.as_ptr(),
            settle_steps: 1,
            ..Default::default()
        };
        let status = unsafe { ba_cloth_settle_raw(&zero, out.as_mut_ptr(), std::ptr::null_mut()) };
        assert_eq!(status, BaStatus::Ok, "{}", crate::last_error_string());
        let bad = BaClothRawInput { flags: 4, ..zero };
        let status = unsafe { ba_cloth_settle_raw(&bad, out.as_mut_ptr(), std::ptr::null_mut()) };
        assert_eq!(status, BaStatus::InvalidArgument);
    }

    #[test]
    fn cloth_fit_accepts_a_pattern_and_stitches_without_changing_the_base() {
        let mut fit = BaClothRawFit::default();
        if cfg!(target_pointer_width = "64") {
            assert_eq!(size_of::<BaClothRawInput>(), 168);
            assert_eq!(size_of::<BaClothRawFit>(), 224);
        }
        let mut out = [0f32; 18];
        let settle = |fit: &BaClothRawFit, out: &mut [f32; 18]| unsafe {
            ba_cloth_settle_raw(&fit.base, out.as_mut_ptr(), std::ptr::null_mut())
        };
        let rest = [
            [0f32, 0., 0.],
            [0.1, 0., 0.],
            [0., 0.1, 0.],
            [0.1, 0., 0.],
            [0.1, 0.1, 0.],
            [0., 0.1, 0.],
        ];
        let triangles = [[0u32, 1, 2], [1, 1, 2], [3, 4, 5]];
        let pattern = [
            [[0f32, 0.], [0.1, 0.], [0., 0.1]],
            [[0.; 2]; 3],
            [[0.1, 0.], [0.1, 0.1], [0., 0.1]],
        ];
        let pairs = [[1u32, 3], [2, 5]];
        let elastic = [[1f32, 1.]; 6];
        let bend = [1f32, 1., 1., 2., 2., 2.];
        let pins = [1f32, 0., 0., 0., 0., 0.];
        fit.base.rest_positions = rest.as_ptr().cast();
        fit.base.vert_count = rest.len();
        fit.base.tris = triangles.as_ptr().cast();
        fit.base.tri_count = triangles.len();
        fit.pattern = pattern.as_ptr();
        fit.seam_count = pairs.len();
        fit.elastic = elastic.as_ptr();
        fit.bend_scale = bend.as_ptr();
        fit.pin_stiffness = pins.as_ptr();
        assert_eq!(settle(&fit, &mut out), BaStatus::InvalidArgument);
        fit.seam_pairs = pairs.as_ptr();
        fit.gap = f32::NAN;
        assert_eq!(settle(&fit, &mut out), BaStatus::InvalidArgument);
        fit.gap = 0.002;
        let bad_pairs = [[1u32, 3], [2, 6]];
        fit.seam_pairs = bad_pairs.as_ptr();
        assert_eq!(settle(&fit, &mut out), BaStatus::InvalidArgument);
        fit.seam_pairs = pairs.as_ptr();
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        assert_eq!(
            settle(&fit, &mut out),
            BaStatus::Ok,
            "{}",
            crate::last_error_string()
        );
        assert_eq!(out[3..6], out[9..12]);
        assert_eq!(out[6..9], out[15..18]);
        assert!(out[14] < 0.);
        let original = out;
        out.fill(f32::NAN);
        assert_eq!(settle(&fit, &mut out), BaStatus::Ok);
        assert_eq!(out, original);
        fit.base.gravity[2] = 9.81;
        assert_eq!(settle(&fit, &mut out), BaStatus::Ok);
        assert!(out[14] > 0.);
    }
}
