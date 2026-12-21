//! camera.fit's solves from 2D-3D correspondences: the camera pose (and focal length) that
//! minimises the reprojection error in pixels. The projection is camera.project's (the camera's
//! view plane, frame coordinates, pixels from the image's top-left corner), so a residual is the
//! distance between where camera.project would put a point and the pixel it was matched to.
//!
//! Initial poses: the current camera, a DLT (6+ points off one plane) or a plane homography
//! (pose only, points on one plane); each is refined by Levenberg-Marquardt and the lowest
//! error with every point in front of the camera wins. Configurations that do not determine
//! the solve (too few points, all on a line, all on one plane with the lens free, a singular
//! fit) are refused with the reason instead of returning an arbitrary pose.

use crate::native_core_ops::camera::project::view::Camera;
use crate::native_core_ops::geom::math::{
    M4, V3, add, cross, dot, invert, length, mat_mul, normalized_axes, scale, sub, transform_point,
};

pub(super) type M3 = [[f64; 3]; 3];

/// What the solve changes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Solve {
    Pose,
    PoseLens,
    Lens,
}

impl Solve {
    pub(super) fn parse(name: &str) -> Option<Solve> {
        match name {
            "pose" => Some(Solve::Pose),
            "pose_lens" => Some(Solve::PoseLens),
            "lens" => Some(Solve::Lens),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Solve::Pose => "pose",
            Solve::PoseLens => "pose_lens",
            Solve::Lens => "lens",
        }
    }

    /// Fewest correspondences that determine the solve: 6 DOF from 2 equations per point
    /// (4 for a unique pose), 7 for the pose and lens (and a DLT start), 1 DOF for the lens.
    fn min_points(self) -> usize {
        match self {
            Solve::Pose => 4,
            Solve::PoseLens => 6,
            Solve::Lens => 2,
        }
    }

    fn params(self) -> usize {
        match self {
            Solve::Pose => 6,
            Solve::PoseLens => 7,
            Solve::Lens => 1,
        }
    }
}

/// A world point and the pixel it shows at (x right, y down from the image's top-left corner).
#[derive(Clone, Copy, Debug)]
pub(super) struct Pair {
    pub(super) world: V3,
    pub(super) pixel: [f64; 2],
}

/// The image the pixels are in: the render size in pixels.
#[derive(Clone, Copy)]
pub(super) struct Image {
    pub(super) width: f64,
    pub(super) height: f64,
}

/// A camera pose: axes (columns: camera x, y, z in world space), location and focal length.
#[derive(Clone, Copy, Debug)]
struct Pose {
    axes: M3,
    location: V3,
    lens: f64,
}

pub(super) struct Solution {
    pub(super) camera: Camera,
    /// Per pair, in pixels.
    pub(super) residual_px: Vec<f64>,
    pub(super) rms_px: f64,
    pub(super) converged: bool,
}

/// A refusal: the reason, in words that name what to change.
#[derive(Debug, PartialEq)]
pub(super) struct Refusal(pub(super) String);

/// Where camera.project puts a world point, in pixels; None behind the camera.
pub(super) fn project_px(cam: &Camera, image: Image, p: V3) -> Option<[f64; 2]> {
    let c = transform_point(&cam.view, p);
    let depth = -c[2];
    if depth <= 0.0 {
        return None;
    }
    let (u, v) = cam.to_frame(c[0] / depth, c[1] / depth);
    Some([u * image.width, (1.0 - v) * image.height])
}

/// Per-pair reprojection error in pixels; None when a point is behind the camera.
pub(super) fn residuals_px(cam: &Camera, image: Image, pairs: &[Pair]) -> Option<Vec<f64>> {
    pairs
        .iter()
        .map(|p| {
            project_px(cam, image, p.world)
                .map(|q| ((q[0] - p.pixel[0]).powi(2) + (q[1] - p.pixel[1]).powi(2)).sqrt())
        })
        .collect()
}

pub(super) fn rms(residuals: &[f64]) -> f64 {
    if residuals.is_empty() {
        return 0.0;
    }
    (residuals.iter().map(|r| r * r).sum::<f64>() / residuals.len() as f64).sqrt()
}

/// The camera at a pose: the current camera's scale, sensor, shift and clip, `pose`'s axes,
/// location and focal length.
fn camera_at(base: &Camera, pose: &Pose) -> Camera {
    let sx = length([base.matrix[0][0], base.matrix[1][0], base.matrix[2][0]]);
    let sy = length([base.matrix[0][1], base.matrix[1][1], base.matrix[2][1]]);
    let sz = length([base.matrix[0][2], base.matrix[1][2], base.matrix[2][2]]);
    let s = [sx, sy, sz];
    let mut matrix = [[0.0; 4]; 4];
    for (r, row) in matrix.iter_mut().take(3).enumerate() {
        for (c, scale) in s.iter().enumerate() {
            row[c] = pose.axes[r][c] * scale;
        }
        row[3] = pose.location[r];
    }
    matrix[3][3] = 1.0;
    let zoomed = base.zoomed(pose.lens / base.lens);
    Camera {
        view: invert(&normalized_axes(&matrix)).unwrap_or(zoomed.view),
        matrix,
        ..zoomed
    }
}

fn pose_of(cam: &Camera) -> Pose {
    let n = normalized_axes(&cam.matrix);
    Pose {
        axes: [
            [n[0][0], n[0][1], n[0][2]],
            [n[1][0], n[1][1], n[1][2]],
            [n[2][0], n[2][1], n[2][2]],
        ],
        location: [cam.matrix[0][3], cam.matrix[1][3], cam.matrix[2][3]],
        lens: cam.lens,
    }
}

// ---------------------------------------------------------------------------
// Small linear algebra
// ---------------------------------------------------------------------------

pub(super) fn m3_mul(a: &M3, b: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = (0..3).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

fn m3_t(a: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[c][r];
        }
    }
    out
}

fn m3_det(a: &M3) -> f64 {
    dot(a[0], cross(a[1], a[2]))
}

fn m3_inv(a: &M3) -> Option<M3> {
    let det = m3_det(a);
    if det.abs() < 1e-300 {
        return None;
    }
    let c = |r: usize, k: usize| a[r % 3][k % 3];
    // The adjugate (transposed cofactors) over the determinant.
    Some([0, 1, 2].map(|k| {
        [0, 1, 2]
            .map(|r| (c(r + 1, k + 1) * c(r + 2, k + 2) - c(r + 1, k + 2) * c(r + 2, k + 1)) / det)
    }))
}

fn m3_vec(a: &M3, v: V3) -> V3 {
    [dot(a[0], v), dot(a[1], v), dot(a[2], v)]
}

/// The rotation nearest to `a` (polar decomposition by Newton iteration); None when `a` is
/// singular or a reflection.
fn nearest_rotation(a: &M3) -> Option<M3> {
    if m3_det(a) <= 0.0 {
        return None;
    }
    let mut x = *a;
    for _ in 0..60 {
        let inv_t = m3_t(&m3_inv(&x)?);
        let next = [0, 1, 2].map(|r| [0, 1, 2].map(|c| 0.5 * (x[r][c] + inv_t[r][c])));
        let change: f64 = (0..3)
            .flat_map(|r| (0..3).map(move |c| (r, c)))
            .map(|(r, c)| (next[r][c] - x[r][c]).abs())
            .sum();
        x = next;
        if change < 1e-15 {
            break;
        }
    }
    Some(x)
}

/// Rotation by the vector `w` (axis times angle).
fn rotation_vector(w: V3) -> M3 {
    let angle = length(w);
    if angle < 1e-300 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let [x, y, z] = scale(w, 1.0 / angle);
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

/// Eigenvalues (ascending) and eigenvectors (columns, same order) of a symmetric matrix, by
/// cyclic Jacobi rotations.
fn symmetric_eigen(a: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = a.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|r| (0..n).map(|c| if r == c { 1.0 } else { 0.0 }).collect())
        .collect();
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|r| (0..n).filter(move |&c| c != r).map(move |c| (r, c)))
            .map(|(r, c)| m[r][c] * m[r][c])
            .sum();
        let diag: f64 = (0..n).map(|r| m[r][r] * m[r][r]).sum();
        if off <= 1e-30 * diag.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if m[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in m.iter_mut() {
                    let (mkp, mkq) = (row[p], row[q]);
                    row[p] = c * mkp - s * mkq;
                    row[q] = s * mkp + c * mkq;
                }
                let (before, after) = m.split_at_mut(q);
                for (mpk, mqk) in before[p].iter_mut().zip(&mut after[0]) {
                    (*mpk, *mqk) = (c * *mpk - s * *mqk, s * *mpk + c * *mqk);
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| m[x][x].total_cmp(&m[y][y]));
    let values = order.iter().map(|&i| m[i][i]).collect();
    let vectors = (0..n)
        .map(|r| order.iter().map(|&i| v[r][i]).collect())
        .collect();
    (values, vectors)
}

/// The unit vector minimising |A x| for the rows given (the null space of a homogeneous system).
fn null_vector(rows: &[Vec<f64>]) -> Vec<f64> {
    let n = rows[0].len();
    let mut ata = vec![vec![0.0; n]; n];
    for row in rows {
        for r in 0..n {
            for c in 0..n {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    let (_, vectors) = symmetric_eigen(&ata);
    (0..n).map(|r| vectors[r][0]).collect()
}

/// Solve `a x = b` (Gaussian elimination, partial pivoting); None when singular.
fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if a[pivot][col].abs() < 1e-300 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for r in col + 1..n {
            let f = a[r][col] / a[col][col];
            let (before, after) = a.split_at_mut(r);
            for (value, coefficient) in after[0][col..].iter_mut().zip(&before[col][col..]) {
                *value -= f * coefficient;
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|c| a[r][c] * x[c]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

// ---------------------------------------------------------------------------
// Configuration checks
// ---------------------------------------------------------------------------

/// The spread of the world points: centroid, principal axes (columns, largest first) and their
/// variances (largest first).
fn principal_axes(points: &[V3]) -> (V3, M3, V3) {
    let n = points.len() as f64;
    let centroid = scale(points.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / n);
    let mut cov = vec![vec![0.0; 3]; 3];
    for p in points {
        let d = sub(*p, centroid);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c] / n;
            }
        }
    }
    let (values, vectors) = symmetric_eigen(&cov);
    let axes = [0, 1, 2].map(|r| [vectors[r][2], vectors[r][1], vectors[r][0]]);
    (centroid, axes, [values[2], values[1], values[0]])
}

/// Relative variance below which the points count as lying on a line or plane: the spread
/// across it is a millionth of the spread along it, far below anything a pixel can measure.
const FLAT: f64 = 1e-12;

fn check_configuration(pairs: &[Pair], solve: Solve) -> Result<(), Refusal> {
    let need = solve.min_points();
    if pairs.len() < need {
        return Err(Refusal(format!(
            "solve '{}' needs at least {need} points, got {}",
            solve.name(),
            pairs.len()
        )));
    }
    if solve == Solve::Lens {
        return Ok(());
    }
    let world: Vec<V3> = pairs.iter().map(|p| p.world).collect();
    let (_, _, spread) = principal_axes(&world);
    if spread[1] <= FLAT * spread[0] {
        return Err(Refusal(
            "all points lie on one line, which does not determine the camera's rotation about it"
                .into(),
        ));
    }
    if solve == Solve::PoseLens && spread[2] <= FLAT * spread[0] {
        return Err(Refusal(
            "all points lie on one plane, which does not determine the focal length together with the pose; add points off the plane or solve 'pose' with the camera's lens".into(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Initial poses
// ---------------------------------------------------------------------------

/// The view-plane coordinates (x/depth, y/depth at the camera's lens) of a pixel.
fn ray_of(cam: &Camera, image: Image, pixel: [f64; 2]) -> [f64; 2] {
    let [x0, x1, y0, y1] = cam.plane;
    let u = pixel[0] / image.width;
    let v = 1.0 - pixel[1] / image.height;
    [x0 + u * (x1 - x0), y0 + v * (y1 - y0)]
}

/// The world-space ray (origin, direction) through a pixel: where camera.project's pixel is.
pub(super) fn ray_px(cam: &Camera, image: Image, pixel: [f64; 2]) -> (V3, V3) {
    let [rx, ry] = ray_of(cam, image, pixel);
    let n = normalized_axes(&cam.matrix);
    let dir = [0, 1, 2].map(|r| n[r][0] * rx + n[r][1] * ry - n[r][2]);
    (cam.location(), dir)
}

/// Translation and scale that centre 2D points at the origin with mean distance sqrt(2).
fn normalize2(points: &[[f64; 2]]) -> (f64, [f64; 2]) {
    let n = points.len() as f64;
    let c = [
        points.iter().map(|p| p[0]).sum::<f64>() / n,
        points.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    let mean = points
        .iter()
        .map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt())
        .sum::<f64>()
        / n;
    (std::f64::consts::SQRT_2 / mean.max(1e-300), c)
}

/// The camera-space depth sign flip: Blender cameras look down -Z, so a point in front has
/// view-plane coordinates (x, y) / -z; D maps camera space to (x, y, depth).
const D: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];

/// Direct linear transform: the 3x4 projection to view-plane coordinates, decomposed into a
/// pose and (with `free_lens`) the focal length. Points must not lie on one plane.
fn dlt_start(cam: &Camera, image: Image, pairs: &[Pair], free_lens: bool) -> Option<Pose> {
    let rays: Vec<[f64; 2]> = pairs.iter().map(|p| ray_of(cam, image, p.pixel)).collect();
    let (si, ci) = normalize2(&rays);
    let world: Vec<V3> = pairs.iter().map(|p| p.world).collect();
    let n = world.len() as f64;
    let cw = scale(world.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / n);
    let sw = 3f64.sqrt() / (world.iter().map(|p| length(sub(*p, cw))).sum::<f64>() / n).max(1e-300);
    let mut rows = Vec::with_capacity(2 * pairs.len());
    for (q, x) in rays.iter().zip(&world) {
        let (qx, qy) = ((q[0] - ci[0]) * si, (q[1] - ci[1]) * si);
        let xn = sub(*x, cw);
        let h = [xn[0] * sw, xn[1] * sw, xn[2] * sw, 1.0];
        let mut r1 = vec![0.0; 12];
        let mut r2 = vec![0.0; 12];
        for k in 0..4 {
            r1[k] = h[k];
            r1[8 + k] = -qx * h[k];
            r2[4 + k] = h[k];
            r2[8 + k] = -qy * h[k];
        }
        rows.push(r1);
        rows.push(r2);
    }
    let m = null_vector(&rows);
    // Undo the normalisations: M = Ti^-1 Mn Tw.
    let mn = [0, 1, 2].map(|r| [0, 1, 2, 3].map(|c| m[4 * r + c]));
    let tw = [
        [sw, 0.0, 0.0, -sw * cw[0]],
        [0.0, sw, 0.0, -sw * cw[1]],
        [0.0, 0.0, sw, -sw * cw[2]],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let ti_inv = [
        [1.0 / si, 0.0, ci[0]],
        [0.0, 1.0 / si, ci[1]],
        [0.0, 0.0, 1.0],
    ];
    let mut mw = [[0.0; 4]; 3];
    for r in 0..3 {
        for c in 0..4 {
            mw[r][c] = (0..4).map(|k| mn[r][k] * tw[k][c]).sum();
        }
    }
    let mut p = [[0.0; 4]; 3];
    for r in 0..3 {
        for c in 0..4 {
            p[r][c] = (0..3).map(|k| ti_inv[r][k] * mw[k][c]).sum();
        }
    }
    // Points in front have a positive depth row.
    let front = world
        .iter()
        .filter(|x| dot([p[2][0], p[2][1], p[2][2]], **x) + p[2][3] > 0.0)
        .count();
    if 2 * front < world.len() {
        p = p.map(|row| row.map(|v| -v));
    }
    let a: M3 = [0, 1, 2].map(|r| [p[r][0], p[r][1], p[r][2]]);
    let b = [p[0][3], p[1][3], p[2][3]];
    let norm = |r: usize| length(a[r]);
    let s = norm(2);
    let k = if free_lens {
        (norm(0) + norm(1)) / (2.0 * s)
    } else {
        1.0
    };
    if !(s > 0.0 && k.is_finite() && k > 0.0) {
        return None;
    }
    // A = s diag(k, k, 1) D R^T.
    let scaled = [0, 1, 2].map(|r| {
        let f = if r < 2 { 1.0 / (k * s) } else { 1.0 / s };
        a[r].map(|v| v * f)
    });
    let rt = nearest_rotation(&m3_mul(&D, &scaled))?;
    let location = scale(m3_vec(&m3_inv(&a)?, b), -1.0);
    Some(Pose {
        axes: m3_t(&rt),
        location,
        lens: cam.lens * k,
    })
}

/// Plane homography: the pose from points on one plane at the camera's lens.
fn homography_start(cam: &Camera, image: Image, pairs: &[Pair]) -> Option<Pose> {
    let world: Vec<V3> = pairs.iter().map(|p| p.world).collect();
    let (origin, axes, _) = principal_axes(&world);
    let e1 = [axes[0][0], axes[1][0], axes[2][0]];
    let e2 = [axes[0][1], axes[1][1], axes[2][1]];
    let normal = cross(e1, e2);
    let plane: Vec<[f64; 2]> = world
        .iter()
        .map(|x| [dot(sub(*x, origin), e1), dot(sub(*x, origin), e2)])
        .collect();
    let rays: Vec<[f64; 2]> = pairs.iter().map(|p| ray_of(cam, image, p.pixel)).collect();
    let (si, ci) = normalize2(&rays);
    let (sp, cp) = normalize2(&plane);
    let mut rows = Vec::with_capacity(2 * pairs.len());
    for (q, a) in rays.iter().zip(&plane) {
        let (qx, qy) = ((q[0] - ci[0]) * si, (q[1] - ci[1]) * si);
        let h = [(a[0] - cp[0]) * sp, (a[1] - cp[1]) * sp, 1.0];
        rows.push(vec![
            h[0],
            h[1],
            h[2],
            0.0,
            0.0,
            0.0,
            -qx * h[0],
            -qx * h[1],
            -qx * h[2],
        ]);
        rows.push(vec![
            0.0,
            0.0,
            0.0,
            h[0],
            h[1],
            h[2],
            -qy * h[0],
            -qy * h[1],
            -qy * h[2],
        ]);
    }
    let v = null_vector(&rows);
    let hn: M3 = [0, 1, 2].map(|r| [v[3 * r], v[3 * r + 1], v[3 * r + 2]]);
    let tp = [
        [sp, 0.0, -sp * cp[0]],
        [0.0, sp, -sp * cp[1]],
        [0.0, 0.0, 1.0],
    ];
    let ti_inv = [
        [1.0 / si, 0.0, ci[0]],
        [0.0, 1.0 / si, ci[1]],
        [0.0, 0.0, 1.0],
    ];
    let mut h = m3_mul(&ti_inv, &m3_mul(&hn, &tp));
    let front = plane
        .iter()
        .filter(|a| h[2][0] * a[0] + h[2][1] * a[1] + h[2][2] > 0.0)
        .count();
    if 2 * front < plane.len() {
        h = h.map(|row| row.map(|x| -x));
    }
    let col = |c: usize| [h[0][c], h[1][c], h[2][c]];
    let lambda = 0.5 * (length(col(0)) + length(col(1)));
    if lambda <= 0.0 {
        return None;
    }
    let (c1, c2, c3) = (
        scale(col(0), 1.0 / lambda),
        scale(col(1), 1.0 / lambda),
        scale(col(2), 1.0 / lambda),
    );
    // B = D R^T maps e1, e2 to c1, c2 and (B being a reflection) the normal to -(c1 x c2).
    let u1 = m3_vec(&D, c1);
    let u2 = m3_vec(&D, c2);
    let u3 = m3_vec(&D, scale(cross(c1, c2), -1.0));
    let u: M3 = [0, 1, 2].map(|r| [u1[r], u2[r], u3[r]]);
    let e: M3 = [0, 1, 2].map(|r| [e1[r], e2[r], normal[r]]);
    let rt = nearest_rotation(&m3_mul(&u, &m3_t(&e)))?;
    let r = m3_t(&rt);
    // B (origin - t) = c3, B^-1 = R D.
    let location = sub(origin, m3_vec(&m3_mul(&r, &D), c3));
    Some(Pose {
        axes: r,
        location,
        lens: cam.lens,
    })
}

// ---------------------------------------------------------------------------
// Levenberg-Marquardt
// ---------------------------------------------------------------------------

struct Problem<'a> {
    base: &'a Camera,
    image: Image,
    pairs: &'a [Pair],
    /// Per pair: the square root of its weight, scaling its pixel errors.
    sqrt_weights: Vec<f64>,
    solve: Solve,
    /// Scene length scale for translation steps.
    unit: f64,
}

impl Problem<'_> {
    /// The pose moved by `d`: a rotation vector in camera axes, a translation, log of the lens.
    fn step(&self, p: &Pose, d: &[f64]) -> Pose {
        match self.solve {
            Solve::Lens => Pose {
                lens: p.lens * d[0].exp(),
                ..*p
            },
            Solve::Pose | Solve::PoseLens => Pose {
                axes: m3_mul(&p.axes, &rotation_vector([d[0], d[1], d[2]])),
                location: add(p.location, [d[3], d[4], d[5]]),
                lens: if self.solve == Solve::PoseLens {
                    p.lens * d[6].exp()
                } else {
                    p.lens
                },
            },
        }
    }

    /// Weighted signed pixel errors, two per pair; None when a point is behind the camera.
    fn residuals(&self, p: &Pose) -> Option<Vec<f64>> {
        let cam = camera_at(self.base, p);
        let mut out = Vec::with_capacity(2 * self.pairs.len());
        for (pair, w) in self.pairs.iter().zip(&self.sqrt_weights) {
            let q = project_px(&cam, self.image, pair.world)?;
            out.push(w * (q[0] - pair.pixel[0]));
            out.push(w * (q[1] - pair.pixel[1]));
        }
        Some(out)
    }

    fn deltas(&self) -> Vec<f64> {
        let k = self.solve.params();
        (0..k)
            .map(|i| match (self.solve, i) {
                (Solve::Lens, _) | (_, 6) => 1e-6,
                (_, 0..=2) => 1e-6,
                _ => 1e-6 * self.unit,
            })
            .collect()
    }

    /// Central-difference Jacobian, one column (all residuals) per parameter.
    fn jacobian(&self, p: &Pose) -> Option<Vec<Vec<f64>>> {
        let k = self.solve.params();
        let mut j = Vec::with_capacity(k);
        for (c, h) in self.deltas().into_iter().enumerate() {
            let mut d = vec![0.0; k];
            d[c] = h;
            let mut plus = self.residuals(&self.step(p, &d))?;
            d[c] = -h;
            let minus = self.residuals(&self.step(p, &d))?;
            for (v, m) in plus.iter_mut().zip(&minus) {
                *v = (*v - m) / (2.0 * h);
            }
            j.push(plus);
        }
        Some(j)
    }

    /// The normal matrix J^T J and, with residuals, J^T r, from [`Self::jacobian`]'s columns.
    fn normal(j: &[Vec<f64>], r: Option<&[f64]>) -> (Vec<Vec<f64>>, Vec<f64>) {
        let k = j.len();
        let m = j.first().map_or(0, Vec::len);
        let mut a = vec![vec![0.0; k]; k];
        let mut g = vec![0.0; k];
        for i in 0..m {
            for x in 0..k {
                if let Some(r) = r {
                    g[x] += j[x][i] * r[i];
                }
                for y in 0..k {
                    a[x][y] += j[x][i] * j[y][i];
                }
            }
        }
        (a, g)
    }

    /// Refine `start`: the pose, its signed residuals and whether the steps converged.
    fn refine(&self, start: Pose) -> Option<(Pose, Vec<f64>, bool)> {
        let k = self.solve.params();
        let mut pose = start;
        let mut r = self.residuals(&pose)?;
        let mut cost: f64 = r.iter().map(|x| x * x).sum();
        let mut lambda = 1e-3;
        for _ in 0..200 {
            let Some(j) = self.jacobian(&pose) else {
                return Some((pose, r, false));
            };
            let (a, g) = Self::normal(&j, Some(&r));
            let floor = 1e-12 * (0..k).map(|i| a[i][i]).fold(0.0, f64::max).max(1e-300);
            let mut improved = false;
            while lambda < 1e12 {
                let mut damped = a.clone();
                for i in 0..k {
                    damped[i][i] += lambda * a[i][i].max(floor);
                }
                let Some(d) = solve_linear(damped, g.iter().map(|x| -x).collect()) else {
                    lambda *= 4.0;
                    continue;
                };
                let candidate = self.step(&pose, &d);
                if let Some(rc) = self.residuals(&candidate) {
                    let cc: f64 = rc.iter().map(|x| x * x).sum();
                    if cc < cost {
                        let gain = cost - cc;
                        pose = candidate;
                        r = rc;
                        cost = cc;
                        lambda = (lambda / 3.0).max(1e-12);
                        improved = true;
                        if gain <= 1e-14 * cost + 1e-24 {
                            return Some((pose, r, true));
                        }
                        break;
                    }
                }
                lambda *= 4.0;
            }
            if !improved {
                // No step lowers the error: a minimum.
                return Some((pose, r, true));
            }
        }
        Some((pose, r, false))
    }

    /// Whether the fit determines every parameter: the smallest eigenvalue of the normal
    /// matrix, each parameter scaled to unit sensitivity, against the largest.
    fn determined(&self, p: &Pose) -> bool {
        let Some(j) = self.jacobian(p) else {
            return false;
        };
        let k = self.solve.params();
        let (a, _) = Self::normal(&j, None);
        let d: Vec<f64> = (0..k).map(|i| a[i][i].sqrt()).collect();
        if d.iter().any(|v| *v <= 0.0) {
            return false;
        }
        let corr: Vec<Vec<f64>> = (0..k)
            .map(|x| (0..k).map(|y| a[x][y] / (d[x] * d[y])).collect())
            .collect();
        let (values, _) = symmetric_eigen(&corr);
        values[0] > 1e-10 * values[k - 1]
    }
}

/// The least-squares camera for `pairs`, starting from `cam` (a perspective camera).
pub(super) fn solve(
    cam: &Camera,
    image: Image,
    pairs: &[Pair],
    solve: Solve,
) -> Result<Solution, Refusal> {
    solve_weighted(cam, image, pairs, &vec![1.0; pairs.len()], solve)
}

/// The precision of a matched pixel: ba_imaging::align's per-cell shifts are within a quarter
/// pixel of the true shift. The residuals' spread is never taken as finer than that.
const MATCH_PRECISION_PX: f64 = 0.25;

/// The robust scale of pixel residuals: the standard deviation of an isotropic 2D Gaussian
/// error whose residual lengths have this median (a Rayleigh distribution's median is 1.1774
/// sigma), never finer than the match precision.
pub(super) fn robust_sigma(residuals: &[f64]) -> f64 {
    let mut sorted = residuals.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[sorted.len() / 2] / 1.1774).max(MATCH_PRECISION_PX)
}

/// The Cauchy weight function's scale for 95% efficiency on Gaussian errors, in robust sigmas.
const CAUCHY_SCALE: f64 = 2.3849;

/// Chauvenet's criterion for n residual lengths of an isotropic 2D Gaussian error: a length the
/// Gaussian exceeds with probability 1/(2n) (Rayleigh tail exp(-r^2 / 2 sigma^2)), so about half
/// a residual of n is flagged by chance. Lengths beyond it are outliers.
pub(super) fn outlier_limit(sigma: f64, n: usize) -> f64 {
    sigma * (2.0 * (2.0 * n.max(1) as f64).ln()).sqrt()
}

/// The robust camera for matched pairs with weights (a match's correlation): iteratively
/// reweighted least squares with Cauchy weights whose scale is CAUCHY_SCALE robust sigmas of
/// the residuals themselves ([`robust_sigma`]), so wrong matches barely pull the pose. Also
/// returns, per pair, whether it is an outlier ([`outlier_limit`]).
pub(super) fn solve_robust(
    cam: &Camera,
    image: Image,
    pairs: &[Pair],
    weights: &[f64],
    solve: Solve,
) -> Result<(Solution, Vec<bool>), Refusal> {
    let mut solution = solve_weighted(cam, image, pairs, weights, solve)?;
    let mut outlier = vec![false; pairs.len()];
    for _ in 0..8 {
        let sigma = robust_sigma(&solution.residual_px);
        let c = CAUCHY_SCALE * sigma;
        let limit = outlier_limit(sigma, pairs.len());
        let robust: Vec<f64> = weights
            .iter()
            .zip(&solution.residual_px)
            .map(|(w, r)| w / (1.0 + (r / c).powi(2)))
            .collect();
        outlier = solution.residual_px.iter().map(|r| *r > limit).collect();
        let next = solve_weighted(&solution.camera, image, pairs, &robust, solve)?;
        let moved = length(sub(next.camera.location(), solution.camera.location()))
            + (next.camera.lens - solution.camera.lens).abs() * 1e-3;
        solution = next;
        if moved < 1e-9 {
            break;
        }
    }
    Ok((solution, outlier))
}

/// A matched cell: its weight (the match's correlation) and the 2D-3D pairs it may stand for,
/// one per ray cast inside its patch (the centre first), each pixel moved by the cell's shift.
/// A patch straddling a near and a far surface moves with the one whose texture dominates it,
/// which need not be the surface at its centre.
pub(super) struct Cell {
    pub(super) candidates: Vec<Pair>,
    pub(super) weight: f64,
}

/// The robust camera for matched cells: each cell stands for the candidate whose reprojection
/// through the current solve agrees best with its match (at the start, its centre; another
/// candidate only when better by more than a match's precision), solved as [`solve_robust`];
/// the choice and the solve repeat until the choice stops changing. Returns the solution, each
/// cell's chosen candidate and whether it is an outlier.
pub(super) fn solve_cells(
    start: &Camera,
    image: Image,
    cells: &[Cell],
    solve: Solve,
) -> Result<(Solution, Vec<usize>, Vec<bool>), Refusal> {
    let weights: Vec<f64> = cells.iter().map(|c| c.weight).collect();
    let mut chosen = vec![0usize; cells.len()];
    let mut cam = start.clone();
    let mut result = None;
    for _ in 0..6 {
        let pairs: Vec<Pair> = cells
            .iter()
            .zip(&chosen)
            .map(|(c, &k)| c.candidates[k])
            .collect();
        let (solution, outlier) = solve_robust(&cam, image, &pairs, &weights, solve)?;
        // A cell moves to another candidate only when it agrees better by more than a match's
        // precision: candidates on one surface agree equally, and swapping between them is noise.
        let next: Vec<usize> = cells
            .iter()
            .zip(&chosen)
            .map(|(c, &now)| {
                let err = |p: &Pair| {
                    project_px(&solution.camera, image, p.world).map_or(f64::INFINITY, |q| {
                        (q[0] - p.pixel[0]).hypot(q[1] - p.pixel[1])
                    })
                };
                let best = (0..c.candidates.len())
                    .min_by(|&a, &b| err(&c.candidates[a]).total_cmp(&err(&c.candidates[b])))
                    .unwrap_or(now);
                if err(&c.candidates[best]) < err(&c.candidates[now]) - MATCH_PRECISION_PX {
                    best
                } else {
                    now
                }
            })
            .collect();
        cam = solution.camera.clone();
        result = Some((solution, outlier));
        if next == chosen {
            break;
        }
        chosen = next;
    }
    let (solution, outlier) = result.expect("one solve ran");
    Ok((solution, chosen, outlier))
}

/// `cam` itself as a solution for `pairs`: its residuals and outliers by the rule
/// [`solve_robust`] uses. None when a point is behind it.
pub(super) fn evaluate(
    cam: &Camera,
    image: Image,
    pairs: &[Pair],
    converged: bool,
) -> Option<(Solution, Vec<bool>)> {
    let residual_px = residuals_px(cam, image, pairs)?;
    let limit = outlier_limit(robust_sigma(&residual_px), pairs.len());
    let outlier = residual_px.iter().map(|r| *r > limit).collect();
    let rms_px = rms(&residual_px);
    Some((
        Solution {
            camera: cam.clone(),
            residual_px,
            rms_px,
            converged,
        },
        outlier,
    ))
}

/// The weighted least-squares camera; weights scale each pair's squared pixel error.
fn solve_weighted(
    cam: &Camera,
    image: Image,
    pairs: &[Pair],
    weights: &[f64],
    solve: Solve,
) -> Result<Solution, Refusal> {
    check_configuration(pairs, solve)?;
    if solve == Solve::Lens {
        let behind: Vec<String> = pairs
            .iter()
            .enumerate()
            .filter(|(_, p)| project_px(cam, image, p.world).is_none())
            .map(|(i, _)| i.to_string())
            .collect();
        if !behind.is_empty() {
            return Err(Refusal(format!(
                "points {} are behind the camera, and solve 'lens' keeps its pose; solve 'pose' or 'pose_lens'",
                behind.join(", ")
            )));
        }
    }
    let world: Vec<V3> = pairs.iter().map(|p| p.world).collect();
    let (centroid, _, spread) = principal_axes(&world);
    let unit = spread[0]
        .sqrt()
        .max(length(sub(
            centroid,
            [cam.matrix[0][3], cam.matrix[1][3], cam.matrix[2][3]],
        )))
        .max(1e-6);
    let problem = Problem {
        base: cam,
        image,
        pairs,
        sqrt_weights: weights.iter().map(|w| w.max(0.0).sqrt()).collect(),
        solve,
        unit,
    };
    let mut starts = vec![pose_of(cam)];
    if solve != Solve::Lens {
        let planar = spread[2] <= FLAT * spread[0];
        if planar {
            starts.extend(homography_start(cam, image, pairs));
        } else if pairs.len() >= 6 {
            starts.extend(dlt_start(cam, image, pairs, solve == Solve::PoseLens));
        }
    }
    let best = starts
        .into_iter()
        .filter_map(|s| problem.refine(s))
        .filter(|(p, _, _)| p.lens.is_finite() && p.lens > 0.0)
        .min_by(|a, b| {
            let ca: f64 = a.1.iter().map(|x| x * x).sum();
            let cb: f64 = b.1.iter().map(|x| x * x).sum();
            ca.total_cmp(&cb)
        });
    let Some((pose, _, converged)) = best else {
        return Err(Refusal(
            "no camera pose puts every point in front of the camera; check that each pixel matches its point".into(),
        ));
    };
    if !problem.determined(&pose) {
        return Err(Refusal(format!(
            "the points do not determine solve '{}': the fit is singular (points too close together, or the lens and the distance trade off)",
            solve.name()
        )));
    }
    let camera = camera_at(cam, &pose);
    let residual_px = residuals_px(&camera, image, pairs)
        .ok_or_else(|| Refusal("a point is behind the solved camera".into()))?;
    let rms_px = rms(&residual_px);
    Ok(Solution {
        camera,
        residual_px,
        rms_px,
        converged,
    })
}

// ---------------------------------------------------------------------------
// The camera's own properties, as Blender's matrix_world setter writes them
// ---------------------------------------------------------------------------

/// Blender's rotation orders (math_rotation_c.cc rotOrders): the axes i, j, k and the parity.
fn rot_order(mode: &str) -> Option<([usize; 3], bool)> {
    Some(match mode {
        "XYZ" => ([0, 1, 2], false),
        "XZY" => ([0, 2, 1], true),
        "YXZ" => ([1, 0, 2], true),
        "YZX" => ([1, 2, 0], false),
        "ZXY" => ([2, 0, 1], false),
        "ZYX" => ([2, 1, 0], true),
        _ => return None,
    })
}

/// eulO_to_mat3. Blender indexes matrices [column][row]; `m` here is [row][column].
pub(super) fn euler_to_mat3(e: V3, mode: &str) -> M3 {
    let Some(([i, j, k], parity)) = rot_order(mode) else {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    };
    let sign = if parity { -1.0 } else { 1.0 };
    let (ti, tj, th) = (sign * e[i], sign * e[j], sign * e[k]);
    let (ci, cj, ch) = (ti.cos(), tj.cos(), th.cos());
    let (si, sj, sh) = (ti.sin(), tj.sin(), th.sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    let mut m = [[0.0; 3]; 3];
    m[i][i] = cj * ch;
    m[i][j] = sj * sc - cs;
    m[i][k] = sj * cc + ss;
    m[j][i] = cj * sh;
    m[j][j] = sj * ss + cc;
    m[j][k] = sj * cs - sc;
    m[k][i] = -sj;
    m[k][j] = cj * si;
    m[k][k] = cj * ci;
    m
}

/// Blender's EULER_HYPOT_EPSILON.
const EULER_HYPOT_EPSILON: f64 = 0.0000375;

/// mat3_normalized_to_eulO: of the two Euler solutions, the one with the smaller sum of
/// absolute angles.
fn mat3_to_euler(m: &M3, mode: &str) -> V3 {
    let Some(([i, j, k], parity)) = rot_order(mode) else {
        return [0.0; 3];
    };
    // Blender's mat[a][b] is row b, column a.
    let b = |a: usize, c: usize| m[c][a];
    let cy = b(i, i).hypot(b(i, j));
    let mut e1 = [0.0; 3];
    let mut e2 = [0.0; 3];
    if cy > EULER_HYPOT_EPSILON {
        e1[i] = b(j, k).atan2(b(k, k));
        e1[j] = (-b(i, k)).atan2(cy);
        e1[k] = b(i, j).atan2(b(i, i));
        e2[i] = (-b(j, k)).atan2(-b(k, k));
        e2[j] = (-b(i, k)).atan2(-cy);
        e2[k] = (-b(i, j)).atan2(-b(i, i));
    } else {
        e1[i] = (-b(k, j)).atan2(b(j, j));
        e1[j] = (-b(i, k)).atan2(cy);
        e1[k] = 0.0;
        e2 = e1;
    }
    if parity {
        e1 = e1.map(|v| -v);
        e2 = e2.map(|v| -v);
    }
    let sum = |e: &V3| e.iter().map(|v| v.abs()).sum::<f64>();
    if sum(&e1) > sum(&e2) { e2 } else { e1 }
}

/// mat3_normalized_to_quat_fast (Mike Day's method, W non-negative), [w, x, y, z].
fn mat3_to_quat(m: &M3) -> [f64; 4] {
    let b = |a: usize, c: usize| m[c][a];
    let mut q = [0.0; 4];
    if b(2, 2) < 0.0 {
        if b(0, 0) > b(1, 1) {
            let trace = 1.0 + b(0, 0) - b(1, 1) - b(2, 2);
            let mut s = 2.0 * trace.sqrt();
            if b(1, 2) < b(2, 1) {
                s = -s;
            }
            q[1] = 0.25 * s;
            let s = 1.0 / s;
            q[0] = (b(1, 2) - b(2, 1)) * s;
            q[2] = (b(0, 1) + b(1, 0)) * s;
            q[3] = (b(2, 0) + b(0, 2)) * s;
        } else {
            let trace = 1.0 - b(0, 0) + b(1, 1) - b(2, 2);
            let mut s = 2.0 * trace.sqrt();
            if b(2, 0) < b(0, 2) {
                s = -s;
            }
            q[2] = 0.25 * s;
            let s = 1.0 / s;
            q[0] = (b(2, 0) - b(0, 2)) * s;
            q[1] = (b(0, 1) + b(1, 0)) * s;
            q[3] = (b(1, 2) + b(2, 1)) * s;
        }
    } else if b(0, 0) < -b(1, 1) {
        let trace = 1.0 - b(0, 0) - b(1, 1) + b(2, 2);
        let mut s = 2.0 * trace.sqrt();
        if b(0, 1) < b(1, 0) {
            s = -s;
        }
        q[3] = 0.25 * s;
        let s = 1.0 / s;
        q[0] = (b(0, 1) - b(1, 0)) * s;
        q[1] = (b(2, 0) + b(0, 2)) * s;
        q[2] = (b(1, 2) + b(2, 1)) * s;
    } else {
        let trace = 1.0 + b(0, 0) + b(1, 1) + b(2, 2);
        let s = 2.0 * trace.sqrt();
        q[0] = 0.25 * s;
        let s = 1.0 / s;
        q[1] = (b(1, 2) - b(2, 1)) * s;
        q[2] = (b(2, 0) - b(0, 2)) * s;
        q[3] = (b(0, 1) - b(1, 0)) * s;
    }
    let l = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q.map(|v| v / l)
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// The camera object's own transform properties after `matrix_world` is set to `world`, as
/// Blender's setter derives them (BKE_object_apply_mat4 without compatibility): the local
/// matrix is `world` in the space the object's parent leaves it (`to_parent`), less the
/// delta transforms, its rotation in the object's rotation mode.
pub(super) struct Local {
    pub(super) location: V3,
    /// The rotation property's name and value: rotation_euler, rotation_quaternion
    /// ([w, x, y, z]) or rotation_axis_angle ([angle, x, y, z]).
    pub(super) rotation: (&'static str, Vec<f64>),
}

pub(super) struct Deltas {
    pub(super) location: V3,
    pub(super) rotation_euler: V3,
    pub(super) rotation_quaternion: [f64; 4],
}

pub(super) fn local_transform(to_parent: &M4, world: &M4, mode: &str, deltas: &Deltas) -> Local {
    let local = mat_mul(to_parent, world);
    let location = sub([local[0][3], local[1][3], local[2][3]], deltas.location);
    let n = normalized_axes(&local);
    let rot: M3 = [0, 1, 2].map(|r| [n[r][0], n[r][1], n[r][2]]);
    let rotation = match mode {
        "QUATERNION" => {
            let d = deltas.rotation_quaternion;
            let l = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            // A delta of zero length is no rotation.
            let d_inv = if l > 1e-300 && l.is_finite() {
                [d[0] / l, -d[1] / l, -d[2] / l, -d[3] / l]
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            (
                "rotation_quaternion",
                quat_mul(d_inv, mat3_to_quat(&rot)).to_vec(),
            )
        }
        "AXIS_ANGLE" => {
            let q = mat3_to_quat(&rot);
            // quat_to_axis_angle.
            let ha = q[0].clamp(-1.0, 1.0).acos();
            let mut si = ha.sin();
            if si.abs() < 0.0005 {
                si = 1.0;
            }
            let mut axis = [q[1] / si, q[2] / si, q[3] / si];
            if axis == [0.0; 3] {
                axis[1] = 1.0;
            }
            (
                "rotation_axis_angle",
                vec![2.0 * ha, axis[0], axis[1], axis[2]],
            )
        }
        euler => {
            let d = euler_to_mat3(deltas.rotation_euler, euler);
            let own = m3_mul(&m3_t(&d), &rot);
            ("rotation_euler", mat3_to_euler(&own, euler).to_vec())
        }
    };
    Local { location, rotation }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::math::{identity, normalize};
    use crate::native_core_ops::geom::{CameraView, SensorFit};

    /// A 1920x1080 camera like Blender's default: 50 mm, 36 mm sensor, AUTO fit.
    fn camera(lens: f64, shift: [f64; 2], fit: &str, res: [f64; 2]) -> Camera {
        Camera::of(&CameraView {
            name: "Camera".into(),
            matrix_world: identity(),
            view: identity(),
            kind: "PERSP".into(),
            perspective: true,
            lens_mm: lens,
            sensor_x_mm: 36.0,
            sensor_y_mm: 24.0,
            sensor_fit: match fit {
                "HORIZONTAL" => SensorFit::Horizontal,
                "VERTICAL" => SensorFit::Vertical,
                _ => SensorFit::Auto,
            },
            shift_x: shift[0],
            shift_y: shift[1],
            clip_start: 0.1,
            clip_end: 1000.0,
            ortho_scale: 6.0,
            resolution: res.map(|side| side as u32),
            resolution_base: res.map(|side| side as u32),
            pixel_aspect: [1.0, 1.0],
        })
    }

    fn look_at(cam: &Camera, location: V3, target: V3, roll: f64, lens: f64) -> Camera {
        let back = normalize(sub(location, target));
        let right0 = normalize(cross([0.0, 0.0, 1.0], back));
        let up0 = cross(back, right0);
        let (s, c) = roll.sin_cos();
        let right = add(scale(right0, c), scale(up0, s));
        let up = cross(back, right);
        let axes = [0, 1, 2].map(|r| [right[r], up[r], back[r]]);
        camera_at(
            cam,
            &Pose {
                axes,
                location,
                lens,
            },
        )
    }

    /// Deterministic points in a box around the origin (none on one plane).
    fn cloud(n: usize) -> Vec<V3> {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        (0..n)
            .map(|_| [2.0 * next(), 2.0 * next(), next()])
            .collect()
    }

    fn pairs_for(cam: &Camera, image: Image, world: &[V3]) -> Vec<Pair> {
        world
            .iter()
            .map(|w| Pair {
                world: *w,
                pixel: project_px(cam, image, *w).unwrap(),
            })
            .collect()
    }

    fn angle_between(a: &Camera, b: &Camera) -> f64 {
        let ra = pose_of(a).axes;
        let rb = pose_of(b).axes;
        let rel = m3_mul(&m3_t(&ra), &rb);
        (((rel[0][0] + rel[1][1] + rel[2][2]) - 1.0) / 2.0)
            .clamp(-1.0, 1.0)
            .acos()
    }

    #[test]
    fn recovers_pose_and_lens_with_shift_and_sensor_fits() {
        for (fit, res, shift) in [
            ("AUTO", [1920.0, 1080.0], [0.0, 0.0]),
            ("HORIZONTAL", [1080.0, 1920.0], [0.1, -0.05]),
            ("VERTICAL", [1280.0, 720.0], [-0.08, 0.12]),
        ] {
            let image = Image {
                width: res[0],
                height: res[1],
            };
            let base = camera(35.0, shift, fit, res);
            let truth = look_at(&base, [6.0, -7.0, 3.5], [0.2, 0.1, 0.0], 0.15, 42.0);
            let pairs = pairs_for(&truth, image, &cloud(20));
            let start = look_at(&base, [5.0, -8.0, 2.0], [0.0, 0.0, 0.5], 0.0, 35.0);
            let s = solve(&start, image, &pairs, Solve::PoseLens).unwrap();
            assert!(s.rms_px < 1e-6, "{fit}: rms {}", s.rms_px);
            assert!(
                length(sub(s.camera.location(), truth.location())) < 1e-6,
                "{fit}"
            );
            assert!(angle_between(&s.camera, &truth) < 1e-8, "{fit}");
            assert!(
                (s.camera.lens - 42.0).abs() < 1e-6,
                "{fit}: lens {}",
                s.camera.lens
            );
        }
    }

    #[test]
    fn coplanar_pose_from_a_far_start() {
        let res = [1024.0, 768.0];
        let image = Image {
            width: res[0],
            height: res[1],
        };
        let base = camera(28.0, [0.0, 0.0], "AUTO", res);
        let truth = look_at(&base, [3.0, -5.0, 4.0], [0.0, 0.0, 0.0], -0.1, 28.0);
        let floor: Vec<V3> = (0..12)
            .map(|i| [(i % 4) as f64 - 1.5, (i / 4) as f64 - 1.0, 0.0])
            .collect();
        let pairs = pairs_for(&truth, image, &floor);
        // Behind the floor's other side, looking away from it.
        let start = look_at(&base, [-4.0, 6.0, 1.0], [-8.0, 12.0, 1.0], 0.0, 28.0);
        let s = solve(&start, image, &pairs, Solve::Pose).unwrap();
        assert!(s.rms_px < 1e-6, "rms {}", s.rms_px);
        assert!(length(sub(s.camera.location(), truth.location())) < 1e-6);
        // The lens with a plane is refused, naming the plane.
        let refused = solve(&start, image, &pairs, Solve::PoseLens).err().unwrap();
        assert!(refused.0.contains("one plane"), "{refused:?}");
    }

    #[test]
    fn refuses_what_does_not_determine_a_camera() {
        let res = [800.0, 600.0];
        let image = Image {
            width: res[0],
            height: res[1],
        };
        let base = camera(50.0, [0.0, 0.0], "AUTO", res);
        let truth = look_at(&base, [0.0, -10.0, 2.0], [0.0, 0.0, 0.0], 0.0, 50.0);
        let few = pairs_for(&truth, image, &cloud(3));
        assert!(
            solve(&truth, image, &few, Solve::Pose)
                .err()
                .unwrap()
                .0
                .contains("at least 4")
        );
        let line: Vec<V3> = (0..6).map(|i| [i as f64 * 0.3, 0.0, 0.0]).collect();
        let pairs = pairs_for(&truth, image, &line);
        assert!(
            solve(&truth, image, &pairs, Solve::Pose)
                .err()
                .unwrap()
                .0
                .contains("one line")
        );
        // A lens solve keeps the pose, so a point behind the camera cannot be fitted.
        let mut behind = pairs_for(&truth, image, &cloud(5));
        behind[3].world = [0.0, -12.0, 2.0];
        let refused = solve(&truth, image, &behind, Solve::Lens).err().unwrap();
        assert!(
            refused.0.contains("points 3 are behind the camera"),
            "{refused:?}"
        );
    }

    #[test]
    fn blender_euler_and_quaternion_round_trip() {
        for mode in ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"] {
            let e = [0.3, -1.1, 2.4];
            let m = euler_to_mat3(e, mode);
            let back = euler_to_mat3(mat3_to_euler(&m, mode), mode);
            for r in 0..3 {
                for c in 0..3 {
                    assert!((m[r][c] - back[r][c]).abs() < 1e-12, "{mode}");
                }
            }
            let q = mat3_to_quat(&m);
            assert!(q[0] >= 0.0);
        }
    }

    /// Box-Muller normal deviates from a fixed seed.
    fn gaussian(seed: &mut u64) -> f64 {
        let mut uniform = || {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (u, v) = (uniform(), uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    /// A benchmark-like shot: 512x512, 36 mm sensor, 28 mm lens, the camera 6 m from 15
    /// points spread over a 6 x 6 x 2.5 m room.
    fn room_shot() -> (Camera, Image, Vec<V3>, Camera) {
        let res = [512.0, 512.0];
        let image = Image {
            width: res[0],
            height: res[1],
        };
        let base = camera(28.0, [0.0, 0.0], "AUTO", res);
        let truth = look_at(&base, [4.0, -4.0, 1.7], [0.0, 0.0, 1.0], 0.02, 28.0);
        let room: Vec<V3> = cloud(15)
            .iter()
            .map(|p| [1.5 * p[0], 1.5 * p[1], 1.25 * (p[2] + 1.0)])
            .collect();
        let start = look_at(&base, [3.0, -5.0, 1.2], [0.5, 0.5, 1.2], 0.0, 24.0);
        (start, image, room, truth)
    }

    /// 1 px of Gaussian noise on every pixel (x and y), 200 seeded trials.
    #[test]
    fn one_pixel_noise_degrades_within_stated_bounds() {
        let (start, image, room, truth) = room_shot();
        let clean = pairs_for(&truth, image, &room);
        let mut seed = 11u64;
        let (mut pos, mut ang, mut lens) = (Vec::new(), Vec::new(), Vec::new());
        let (mut pos_l, mut ang_l) = (Vec::new(), Vec::new());
        for _ in 0..200 {
            let noisy: Vec<Pair> = clean
                .iter()
                .map(|p| Pair {
                    world: p.world,
                    pixel: [
                        p.pixel[0] + gaussian(&mut seed),
                        p.pixel[1] + gaussian(&mut seed),
                    ],
                })
                .collect();
            // A pose solve keeps the camera's lens: the true one here.
            let s = solve(&start.zoomed(28.0 / start.lens), image, &noisy, Solve::Pose).unwrap();
            pos.push(1000.0 * length(sub(s.camera.location(), truth.location())));
            ang.push(angle_between(&s.camera, &truth).to_degrees());
            let s = solve(&start, image, &noisy, Solve::PoseLens).unwrap();
            pos_l.push(1000.0 * length(sub(s.camera.location(), truth.location())));
            ang_l.push(angle_between(&s.camera, &truth).to_degrees());
            lens.push((s.camera.lens - 28.0).abs());
        }
        let p95 = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[(v.len() * 95) / 100]
        };
        // The stated degradation (camera.fit's learnings): at the 95th percentile, 40 mm and
        // 0.4 degrees for the pose; 110 mm, 0.4 degrees and 0.7 mm of lens with the lens free.
        let (p, a) = (p95(&mut pos), p95(&mut ang));
        assert!(p < 40.0 && a < 0.4, "pose: {p} mm {a} deg");
        let (p, a, l) = (p95(&mut pos_l), p95(&mut ang_l), p95(&mut lens));
        assert!(
            p < 110.0 && a < 0.4 && l < 0.7,
            "pose_lens: {p} mm {a} deg {l} mm lens"
        );
    }

    #[test]
    fn rays_go_through_their_pixels() {
        let res = [640.0, 360.0];
        let image = Image {
            width: res[0],
            height: res[1],
        };
        let base = camera(24.0, [0.07, -0.03], "VERTICAL", res);
        let cam = look_at(&base, [2.0, -3.0, 1.5], [0.0, 0.0, 0.5], 0.2, 24.0);
        for pixel in [[0.0, 0.0], [320.0, 180.0], [612.5, 17.25]] {
            let (o, d) = ray_px(&cam, image, pixel);
            let q = project_px(&cam, image, add(o, scale(d, 7.0))).unwrap();
            assert!(
                (q[0] - pixel[0]).abs() < 1e-9 && (q[1] - pixel[1]).abs() < 1e-9,
                "{pixel:?} -> {q:?}"
            );
        }
    }

    #[test]
    fn wrong_matches_are_flagged_and_do_not_pull_the_pose() {
        let (start, image, _, truth) = room_shot();
        let start = start.zoomed(28.0 / start.lens);
        let world: Vec<V3> = cloud(40)
            .iter()
            .map(|p| [1.5 * p[0], 1.5 * p[1], 1.25 * (p[2] + 1.0)])
            .collect();
        let mut seed = 5u64;
        let mut pairs: Vec<Pair> = pairs_for(&truth, image, &world)
            .into_iter()
            .map(|p| Pair {
                pixel: [
                    p.pixel[0] + 0.25 * gaussian(&mut seed),
                    p.pixel[1] + 0.25 * gaussian(&mut seed),
                ],
                ..p
            })
            .collect();
        for i in [3, 11, 19, 27, 35] {
            pairs[i].pixel[0] += 40.0;
            pairs[i].pixel[1] -= 25.0;
        }
        let weights = vec![1.0; pairs.len()];
        let (s, outlier) = solve_robust(&start, image, &pairs, &weights, Solve::Pose).unwrap();
        let flagged: Vec<usize> = (0..pairs.len()).filter(|&i| outlier[i]).collect();
        assert_eq!(flagged, vec![3, 11, 19, 27, 35]);
        // As close as the matches' own quarter-pixel noise allows (see the noise test's scale).
        assert!(length(sub(s.camera.location(), truth.location())) < 0.02);
        assert!(angle_between(&s.camera, &truth).to_degrees() < 0.1);
    }
}
