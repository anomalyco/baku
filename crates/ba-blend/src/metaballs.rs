//! Native implicit metaball tessellation for standalone ball primitives.
//!
//! The density field follows Blender's Metaball formula
//! `(1 - r^2 / R^2)^3 * s` with the stored threshold, radius, stiffness and
//! negative flags. The polygonizer uses Blender's cubical edge tables on a
//! uniform lattice derived from the stored render resolution, with a bounded
//! cell budget. Vertices are shared by edge identity, so the result is
//! watertight.

use crate::mesh::Mesh;
use crate::{Blend, Value};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const MB_BALL: i64 = 0;
const MB_NEGATIVE: i64 = 1 << 1;
const MB_HIDE: i64 = 1 << 3;
const MAX_CELLS: usize = 131_072;

const L: usize = 0;
const R: usize = 1;
const B: usize = 2;
const T: usize = 3;
const N: usize = 4;
const F: usize = 5;

const LB: usize = 0;
const LT: usize = 1;
const LN: usize = 2;
const LF: usize = 3;
const RB: usize = 4;
const RT: usize = 5;
const RN: usize = 6;
const RF: usize = 7;
const BN: usize = 8;
const BF: usize = 9;
const TN: usize = 10;
const TF: usize = 11;

const CORNER1: [usize; 12] = [0, 2, 0, 1, 4, 6, 4, 5, 0, 1, 2, 3];
const CORNER2: [usize; 12] = [1, 3, 2, 3, 5, 7, 6, 7, 4, 5, 6, 7];
const LEFTFACE: [usize; 12] = [B, L, L, F, R, T, N, R, N, B, T, F];
const RIGHTFACE: [usize; 12] = [L, T, N, L, B, R, R, F, B, F, N, T];

#[derive(Clone, Copy)]
struct Ball {
    center: [f32; 3],
    rad2: f32,
    s: f32,
}

#[derive(Clone, Copy)]
struct Face {
    v: [usize; 4],
    n: u8,
}

struct CubeTable {
    loops: Vec<Vec<Vec<usize>>>,
}

type CornerKey = (i64, i64, i64);
type EdgeKey = (i64, i64, i64, i64, i64, i64);

fn next_cwedge(edge: usize, face: usize) -> usize {
    match edge {
        LB => {
            if face == L {
                LF
            } else {
                BN
            }
        }
        LT => {
            if face == L {
                LN
            } else {
                TF
            }
        }
        LN => {
            if face == L {
                LB
            } else {
                TN
            }
        }
        LF => {
            if face == L {
                LT
            } else {
                BF
            }
        }
        RB => {
            if face == R {
                RN
            } else {
                BF
            }
        }
        RT => {
            if face == R {
                RF
            } else {
                TN
            }
        }
        RN => {
            if face == R {
                RT
            } else {
                BN
            }
        }
        RF => {
            if face == R {
                RB
            } else {
                TF
            }
        }
        BN => {
            if face == B {
                RB
            } else {
                LN
            }
        }
        BF => {
            if face == B {
                LB
            } else {
                RF
            }
        }
        TN => {
            if face == T {
                LT
            } else {
                RN
            }
        }
        TF => {
            if face == T {
                RT
            } else {
                LF
            }
        }
        _ => 0,
    }
}

fn other_face(edge: usize, face: usize) -> usize {
    let other = LEFTFACE[edge];
    if face == other {
        RIGHTFACE[edge]
    } else {
        other
    }
}

fn build_cube_table() -> CubeTable {
    let mut loops: Vec<Vec<Vec<usize>>> = vec![Vec::new(); 256];
    for (case, case_loops) in loops.iter_mut().enumerate() {
        let mut pos = [false; 8];
        for (c, p) in pos.iter_mut().enumerate() {
            *p = (case >> c) & 1 != 0;
        }
        let mut done = [false; 12];
        for e in 0..12 {
            if done[e] || pos[CORNER1[e]] == pos[CORNER2[e]] {
                continue;
            }
            let start = e;
            let mut edge = e;
            let mut face = if pos[CORNER1[e]] {
                RIGHTFACE[e]
            } else {
                LEFTFACE[e]
            };
            let mut ints = Vec::new();
            loop {
                edge = next_cwedge(edge, face);
                done[edge] = true;
                if pos[CORNER1[edge]] != pos[CORNER2[edge]] {
                    ints.insert(0, edge);
                    if edge == start {
                        break;
                    }
                    face = other_face(edge, face);
                }
            }
            case_loops.insert(0, ints);
        }
    }
    CubeTable { loops }
}

fn cube_table() -> &'static CubeTable {
    static TABLE: OnceLock<CubeTable> = OnceLock::new();
    TABLE.get_or_init(build_cube_table)
}

fn field(balls: &[Ball], thresh: f32, x: f32, y: f32, z: f32) -> f32 {
    let mut dens = 0.0f32;
    for b in balls {
        let dx = x - b.center[0];
        let dy = y - b.center[1];
        let dz = z - b.center[2];
        let d2 = 1.0 - (dx * dx + dy * dy + dz * dz) * b.rad2;
        if d2 > 0.0 {
            dens += b.s * d2 * d2 * d2;
        }
    }
    thresh - dens
}

fn converge(
    balls: &[Ball],
    thresh: f32,
    res: u32,
    a_co: [f32; 3],
    b_co: [f32; 3],
    a_val: f32,
    b_val: f32,
) -> [f32; 3] {
    let (mut c1v, mut c1c, mut c2v, mut c2c) = if a_val < b_val {
        (b_val, b_co, a_val, a_co)
    } else {
        (a_val, a_co, b_val, b_co)
    };
    for _ in 0..res {
        let mid = [
            (c1c[0] + c2c[0]) * 0.5,
            (c1c[1] + c2c[1]) * 0.5,
            (c1c[2] + c2c[2]) * 0.5,
        ];
        let d = field(balls, thresh, mid[0], mid[1], mid[2]);
        if d > 0.0 {
            c1v = d;
            c1c = mid;
        } else {
            c2v = d;
            c2c = mid;
        }
    }
    let denom = c2v - c1v;
    let t = if denom != 0.0 && denom.is_finite() {
        (-c1v / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let p = [
        c1c[0] + (c2c[0] - c1c[0]) * t,
        c1c[1] + (c2c[1] - c1c[1]) * t,
        c1c[2] + (c2c[2] - c1c[2]) * t,
    ];
    if p.iter().all(|x| x.is_finite()) {
        p
    } else if c1c.iter().all(|x| x.is_finite()) {
        c1c
    } else {
        a_co
    }
}

fn collect_cubes(balls: &[Ball], step: f64, cap: usize) -> Option<Vec<CornerKey>> {
    let mut set = HashSet::new();
    for b in balls {
        if b.s <= 0.0 {
            continue;
        }
        let c = [
            f64::from(b.center[0]),
            f64::from(b.center[1]),
            f64::from(b.center[2]),
        ];
        let r = (1.0 / f64::from(b.rad2)).sqrt();
        let range = |center: f64| -> Option<(i64, i64)> {
            let lo = ((center - r) / step - 0.5).floor();
            let hi = ((center + r) / step + 0.5).ceil();
            if !lo.is_finite() || !hi.is_finite() || lo.abs() > 9.0e15 || hi.abs() > 9.0e15 {
                return None;
            }
            Some((lo as i64 - 1, hi as i64 + 1))
        };
        let (x0, x1) = range(c[0])?;
        let (y0, y1) = range(c[1])?;
        let (z0, z1) = range(c[2])?;
        let nx = (x1 - x0 + 1) as u128;
        let ny = (y1 - y0 + 1) as u128;
        let nz = (z1 - z0 + 1) as u128;
        if nx.saturating_mul(ny).saturating_mul(nz) > cap as u128 {
            return None;
        }
        for i in x0..=x1 {
            for j in y0..=y1 {
                for k in z0..=z1 {
                    set.insert((i, j, k));
                    if set.len() > cap {
                        return None;
                    }
                }
            }
        }
    }
    let mut cubes: Vec<CornerKey> = set.into_iter().collect();
    cubes.sort_unstable();
    Some(cubes)
}

fn push_quad(faces: &mut Vec<Face>, a: usize, b: usize, c: usize, d: usize) {
    faces.push(Face {
        v: [a, b, c, d],
        n: 4,
    });
}

fn push_tri(faces: &mut Vec<Face>, a: usize, b: usize, c: usize) {
    faces.push(Face {
        v: [a, b, c, 0],
        n: 3,
    });
}

fn read_ball(elem: Value<'_>) -> Option<Ball> {
    if elem.ty() != "MetaElem" {
        return None;
    }
    let flag = elem.int("flag");
    if flag & MB_HIDE != 0 || elem.int("type") != MB_BALL {
        return None;
    }
    let center = [elem.float("x"), elem.float("y"), elem.float("z")];
    let rad = elem.float("rad");
    let mut s = elem.float("s");
    if s > 10.0 {
        s = 10.0;
    }
    if flag & MB_NEGATIVE != 0 {
        s = -s;
    }
    if !center.iter().all(|v| v.is_finite())
        || !rad.is_finite()
        || rad <= 0.0
        || !s.is_finite()
        || s == 0.0
    {
        return None;
    }
    Some(Ball {
        center,
        rad2: 1.0 / (rad * rad),
        s,
    })
}

fn build_mesh(old: u64, name: String, positions: Vec<[f32; 3]>, faces: &[Face]) -> Option<Mesh> {
    if positions.is_empty() || faces.is_empty() {
        return None;
    }
    let face_count = faces.len();
    let mut corner_verts = Vec::new();
    let mut corner_edges = Vec::new();
    let mut face_offsets = Vec::with_capacity(face_count + 1);
    face_offsets.push(0);
    let mut edge_lookup: HashMap<(u32, u32), i32> = HashMap::new();
    let mut edges: Vec<[i32; 2]> = Vec::new();
    for face in faces {
        let n = face.n as usize;
        for k in 0..n {
            let a = face.v[k] as i32;
            let b = face.v[(k + 1) % n] as i32;
            corner_verts.push(a);
            let key = if a < b {
                (a as u32, b as u32)
            } else {
                (b as u32, a as u32)
            };
            let edge = if let Some(&idx) = edge_lookup.get(&key) {
                idx
            } else {
                let idx = edges.len() as i32;
                edges.push([key.0 as i32, key.1 as i32]);
                edge_lookup.insert(key, idx);
                idx
            };
            corner_edges.push(edge);
        }
        face_offsets.push(corner_verts.len() as i32);
    }

    let mut acc = vec![[0.0f64; 3]; positions.len()];
    for face in faces {
        let n = face.n as usize;
        let base = positions[face.v[0]];
        let mut normal = [0.0f64; 3];
        for i in 1..n - 1 {
            let a = positions[face.v[i]];
            let b = positions[face.v[i + 1]];
            let ax = f64::from(a[0]) - f64::from(base[0]);
            let ay = f64::from(a[1]) - f64::from(base[1]);
            let az = f64::from(a[2]) - f64::from(base[2]);
            let bx = f64::from(b[0]) - f64::from(base[0]);
            let by = f64::from(b[1]) - f64::from(base[1]);
            let bz = f64::from(b[2]) - f64::from(base[2]);
            normal[0] += ay * bz - az * by;
            normal[1] += az * bx - ax * bz;
            normal[2] += ax * by - ay * bx;
        }
        for &v in &face.v[..n] {
            for k in 0..3 {
                acc[v][k] += normal[k];
            }
        }
    }
    let normals = acc
        .into_iter()
        .map(|v| {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if len > 0.0 && len.is_finite() {
                [
                    (v[0] / len) as f32,
                    (v[1] / len) as f32,
                    (v[2] / len) as f32,
                ]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();

    let edge_count = edges.len();
    Some(Mesh {
        old,
        name,
        positions,
        edges,
        corner_verts,
        corner_edges,
        face_offsets,
        material_indices: vec![0; face_count],
        sharp_face: vec![false; face_count],
        sharp_edge: vec![false; edge_count],
        normals,
        ..Mesh::default()
    })
}

fn tessellate_balls(
    old: u64,
    name: String,
    balls: &[Ball],
    thresh: f32,
    resolution: f32,
) -> Option<Mesh> {
    if balls.is_empty() || balls.len() > 256 || !thresh.is_finite() || thresh <= 0.0 {
        return None;
    }
    let base = if resolution.is_finite() && resolution > 0.0 {
        resolution as f64
    } else {
        0.2
    };
    let mut step = base.max(1.0e-4);
    let cubes = loop {
        if let Some(cubes) = collect_cubes(balls, step, MAX_CELLS.min(4_000_000 / balls.len())) {
            break cubes;
        }
        step *= 1.5;
        if !step.is_finite() || step > 1.0e30 {
            return None;
        }
    };
    if cubes.is_empty() {
        return None;
    }

    let converge_res = if thresh < 0.001 {
        16
    } else if thresh < 0.01 {
        8
    } else if thresh < 0.1 {
        4
    } else {
        2
    };
    let table = cube_table();
    let step_f32 = step as f32;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut vert_edges: HashMap<EdgeKey, usize> = HashMap::new();
    let mut corner_values: HashMap<CornerKey, f32> = HashMap::new();
    let mut faces: Vec<Face> = Vec::new();

    for (ci, cj, ck) in cubes {
        let mut idx = [[0i64; 3]; 8];
        let mut co = [[0.0f32; 3]; 8];
        let mut val = [0.0f32; 8];
        let mut case = 0usize;
        for n in 0..8 {
            let ii = ci + ((n >> 2) & 1) as i64;
            let jj = cj + ((n >> 1) & 1) as i64;
            let kk = ck + (n & 1) as i64;
            let c = [
                (ii as f32 - 0.5) * step_f32,
                (jj as f32 - 0.5) * step_f32,
                (kk as f32 - 0.5) * step_f32,
            ];
            let v = *corner_values
                .entry((ii, jj, kk))
                .or_insert_with(|| field(balls, thresh, c[0], c[1], c[2]));
            idx[n] = [ii, jj, kk];
            co[n] = c;
            val[n] = v;
            if v > 0.0 {
                case |= 1 << n;
            }
        }
        if case == 0 || case == 255 {
            continue;
        }
        for poly in &table.loops[case] {
            let mut ids = Vec::with_capacity(poly.len());
            for &e in poly {
                let ca = CORNER1[e];
                let cb = CORNER2[e];
                let pa = (idx[ca][0], idx[ca][1], idx[ca][2]);
                let pb = (idx[cb][0], idx[cb][1], idx[cb][2]);
                let key = if pa <= pb { (pa, pb) } else { (pb, pa) };
                let key = (key.0.0, key.0.1, key.0.2, key.1.0, key.1.1, key.1.2);
                let vid = if let Some(&vid) = vert_edges.get(&key) {
                    vid
                } else {
                    let p = converge(
                        balls,
                        thresh,
                        converge_res,
                        co[ca],
                        co[cb],
                        val[ca],
                        val[cb],
                    );
                    let vid = positions.len();
                    positions.push(p);
                    vert_edges.insert(key, vid);
                    vid
                };
                ids.push(vid);
            }
            match ids.len() {
                3 => push_tri(&mut faces, ids[2], ids[1], ids[0]),
                4 => push_quad(&mut faces, ids[3], ids[2], ids[1], ids[0]),
                5 => {
                    push_quad(&mut faces, ids[3], ids[2], ids[1], ids[0]);
                    push_tri(&mut faces, ids[4], ids[3], ids[0]);
                }
                6 => {
                    push_quad(&mut faces, ids[3], ids[2], ids[1], ids[0]);
                    push_quad(&mut faces, ids[5], ids[4], ids[3], ids[0]);
                }
                7 => {
                    push_quad(&mut faces, ids[3], ids[2], ids[1], ids[0]);
                    push_quad(&mut faces, ids[5], ids[4], ids[3], ids[0]);
                    push_tri(&mut faces, ids[6], ids[5], ids[0]);
                }
                _ => {}
            }
        }
    }
    build_mesh(old, name, positions, &faces)
}

/// Tessellate a standalone metaball datablock into a polygon mesh.
///
/// `old` may be a `MetaBall` ID block or an object whose data is a `MetaBall`.
/// Only ball elements are emitted; hidden and non-ball elements are skipped.
pub fn tessellate(file: &Blend<'_>, old: u64) -> Option<Mesh> {
    let value = file.get(old)?;
    let mb = if value.ty() == "MetaBall" {
        value
    } else if value.ty() == "Object"
        && crate::scene::ObjectType::from_raw(value.int("type") as i16)
            == crate::scene::ObjectType::Metaball
    {
        let data = value.ptr("data");
        file.get(data).filter(|v| v.ty() == "MetaBall")?
    } else {
        return None;
    };

    let thresh = if mb.field("thresh").is_some() {
        mb.float("thresh")
    } else {
        0.6
    };
    let resolution = if mb.field("rendersize").is_some() {
        mb.float("rendersize")
    } else if mb.field("wiresize").is_some() {
        mb.float("wiresize")
    } else {
        0.2
    };
    let balls: Vec<Ball> = mb.list("elems").filter_map(read_ball).collect();
    let name = mb.id_name().to_string();
    tessellate_balls(old, name, &balls, thresh, resolution)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(center: [f32; 3], rad: f32, s: f32) -> Ball {
        Ball {
            center,
            rad2: 1.0 / (rad * rad),
            s,
        }
    }

    fn check_watertight(mesh: &Mesh) {
        assert!(!mesh.positions.is_empty());
        assert!(mesh.positions.iter().flatten().all(|x| x.is_finite()));
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert_eq!(mesh.face_count() + 1, mesh.face_offsets.len());
        assert_eq!(mesh.corner_verts.len(), mesh.corner_edges.len());
        let mut directed: HashMap<(i32, i32), usize> = HashMap::new();
        let mut undirected: HashMap<(i32, i32), usize> = HashMap::new();
        for f in 0..mesh.face_count() {
            let vs = mesh.face_verts(f).unwrap();
            assert!(vs.len() == 3 || vs.len() == 4);
            for &v in vs {
                assert!(v >= 0 && (v as usize) < mesh.positions.len());
            }
            for k in 0..vs.len() {
                let a = vs[k];
                let b = vs[(k + 1) % vs.len()];
                *directed.entry((a, b)).or_default() += 1;
                let key = if a < b { (a, b) } else { (b, a) };
                *undirected.entry(key).or_default() += 1;
            }
        }
        for (edge, count) in undirected {
            assert_eq!(count, 2, "edge {edge:?} is not shared by two faces");
            assert_eq!(*directed.get(&edge).unwrap_or(&0), 1);
            assert_eq!(*directed.get(&(edge.1, edge.0)).unwrap_or(&0), 1);
        }
        // Every vertex must be referenced.
        let mut used = vec![false; mesh.positions.len()];
        for &v in &mesh.corner_verts {
            used[v as usize] = true;
        }
        assert!(used.into_iter().all(|x| x));
    }

    fn volume(mesh: &Mesh) -> f64 {
        let mut sum = 0.0f64;
        for f in 0..mesh.face_count() {
            let vs = mesh.face_verts(f).unwrap();
            let p0 = mesh.positions[vs[0] as usize];
            for i in 1..vs.len() - 1 {
                let a = mesh.positions[vs[i] as usize];
                let b = mesh.positions[vs[i + 1] as usize];
                let ax = f64::from(a[0]) - f64::from(p0[0]);
                let ay = f64::from(a[1]) - f64::from(p0[1]);
                let az = f64::from(a[2]) - f64::from(p0[2]);
                let bx = f64::from(b[0]) - f64::from(p0[0]);
                let by = f64::from(b[1]) - f64::from(p0[1]);
                let bz = f64::from(b[2]) - f64::from(p0[2]);
                let cx = ay * bz - az * by;
                let cy = az * bx - ax * bz;
                let cz = ax * by - ay * bx;
                sum += f64::from(p0[0]) * cx + f64::from(p0[1]) * cy + f64::from(p0[2]) * cz;
            }
        }
        sum / 6.0
    }

    #[test]
    fn single_ball_is_closed_and_deduplicated() {
        let balls = [ball([0.0, 0.0, 0.0], 1.0, 2.0)];
        let mesh = tessellate_balls(7, "mb".into(), &balls, 0.6, 0.25).unwrap();
        assert_eq!(mesh.old, 7);
        check_watertight(&mesh);
        let r = (1.0 - (0.6f64 / 2.0).powf(1.0 / 3.0)).sqrt();
        let expected = 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
        let got = volume(&mesh);
        assert!(got > 0.0);
        assert!(
            (got - expected).abs() < expected * 0.15,
            "{got} vs {expected}"
        );
        let bounds = mesh.positions.iter().fold([f32::MAX; 3], |mut m, p| {
            for k in 0..3 {
                m[k] = m[k].min(p[k]);
            }
            m
        });
        assert!(bounds[0] < -0.4 && bounds[0] > -0.8);
    }

    #[test]
    fn negative_ball_reduces_surface() {
        let positive = [ball([0.0, 0.0, 0.0], 1.0, 2.0)];
        let carved = [
            ball([0.0, 0.0, 0.0], 1.0, 2.0),
            ball([0.0, 0.0, 0.0], 1.0, -1.0),
        ];
        let a = tessellate_balls(1, "a".into(), &positive, 0.6, 0.25).unwrap();
        let b = tessellate_balls(2, "b".into(), &carved, 0.6, 0.25).unwrap();
        check_watertight(&b);
        let va = volume(&a);
        let vb = volume(&b);
        assert!(vb > 0.0 && vb < va * 0.65, "{vb} vs {va}");
    }

    #[test]
    fn resolution_controls_vertex_count() {
        let balls = [ball([0.0, 0.0, 0.0], 1.0, 2.0)];
        let coarse = tessellate_balls(1, "c".into(), &balls, 0.6, 0.4).unwrap();
        let fine = tessellate_balls(1, "f".into(), &balls, 0.6, 0.15).unwrap();
        check_watertight(&coarse);
        check_watertight(&fine);
        assert!(fine.positions.len() > coarse.positions.len());
        assert!((volume(&fine) - volume(&coarse)).abs() < volume(&coarse) * 0.5);
    }

    #[test]
    fn misses_and_empty_shapes_return_none() {
        assert!(tessellate_balls(1, "e".into(), &[], 0.6, 0.2).is_none());
        let negative_only = [ball([0.0, 0.0, 0.0], 1.0, -1.0)];
        assert!(tessellate_balls(1, "n".into(), &negative_only, 0.6, 0.2).is_none());
        let too_thick = [ball([0.0, 0.0, 0.0], 1.0, 0.1)];
        assert!(tessellate_balls(1, "t".into(), &too_thick, 0.6, 0.2).is_none());
    }

    #[test]
    fn multiple_balls_form_connected_or_separate_closed_surface() {
        let balls = [
            ball([0.0, 0.0, 0.0], 1.0, 2.0),
            ball([1.1, 0.0, 0.0], 1.0, 2.0),
            ball([-3.0, 0.0, 0.0], 1.0, 2.0),
        ];
        let mesh = tessellate_balls(3, "m".into(), &balls, 0.6, 0.25).unwrap();
        check_watertight(&mesh);
        assert!(volume(&mesh) > 0.0);
    }
}
