//! Triangulation in corner space. Preserve all noncoincident boundary samples;
//! removing a collinear corner can introduce a T junction on an adjacent face.
use crate::{Error, Result};

type Point = [f64; 3];
fn cross(a: Point, b: Point, c: Point) -> Point {
    let [x, y, z] = std::array::from_fn(|i| b[i] - a[i]);
    let [u, v, w] = std::array::from_fn(|i| c[i] - a[i]);
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

/// Fill `out` with local corner indices, retaining input winding. A collapsed
/// ring can produce no triangles. Positions must be finite and stable.
pub fn triangles(
    count: usize,
    point: impl Fn(usize) -> [f32; 3],
    out: &mut Vec<[usize; 3]>,
) -> Result<()> {
    out.clear();
    if count < 3 {
        return Err(Error::Invalid("invalid polygon"));
    }
    let p = |i| point(i).map(f64::from);
    let origin = p(0);
    let mut area = [0.; 3];
    // Origin-relative Newell vector avoids cancellation at large translations.
    for i in 1..count - 1 {
        let v = cross(origin, p(i), p(i + 1));
        for k in 0..3 {
            area[k] += v[k];
        }
    }
    if !area.iter().all(|x| x.is_finite()) {
        return Err(Error::Invalid("non-finite polygon"));
    }
    let axis = (0..3)
        .max_by(|&a, &b| area[a].abs().total_cmp(&area[b].abs()))
        .unwrap();
    let orientation = area[axis].signum();
    let turn = |a, b, c| cross(p(a), p(b), p(c))[axis] * orientation;
    let mut emit = |a, b, c| {
        if cross(p(a), p(b), p(c)) != [0.; 3] {
            out.push([a, b, c]);
        }
    };
    if count == 3 {
        emit(0, 1, 2);
        return Ok(());
    }
    if count == 4 {
        // A folded quad may cross in projection even though neither triangle
        // collapses in 3D. Prefer Blender's 0-2 diagonal unless 1-3 is interior.
        if (turn(0, 1, 2) <= 0. || turn(0, 2, 3) <= 0.) && turn(0, 1, 3) > 0. && turn(1, 2, 3) > 0.
        {
            emit(0, 1, 3);
            emit(1, 2, 3);
        } else {
            emit(0, 1, 2);
            emit(0, 2, 3);
        }
        return Ok(());
    }
    if (0..count).all(|i| turn(i, (i + 1) % count, (i + 2) % count) > 0.)
        && (2..count).all(|i| turn(0, 1, i) > 0.)
        && (1..count - 1).all(|i| turn(0, i, i + 1) > 0.)
    {
        convex_ears(count, |tri| out.push(tri));
        return Ok(());
    }
    if area == [0.; 3] && (1..count - 1).all(|i| cross(origin, p(i), p(i + 1)) == [0.; 3]) {
        return Ok(());
    }
    if count > 8192 {
        return Err(Error::Invalid("non-convex polygon exceeds clipping budget"));
    }
    let mut ring: Vec<_> = (0..count).filter(|&i| p(i) != p((i + 1) % count)).collect();
    let mut budget = 32_000_000usize;
    let mut cursor = 0;
    while ring.len() > 3 {
        let n = ring.len();
        let mut fallback = None;
        let mut ear = None;
        for j in 0..n {
            let i = (cursor + j) % n;
            let [a, b, c] = [ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]];
            let winding = turn(a, b, c);
            if winding <= 0. {
                if winding == 0. && fallback.is_none() {
                    fallback = Some(i);
                }
                continue;
            }
            budget = budget
                .checked_sub(n)
                .ok_or(Error::Invalid("polygon clipping budget exhausted"))?;
            let occupied = ring.iter().any(|&q| {
                q != a
                    && q != b
                    && q != c
                    && turn(a, b, q) >= 0.
                    && turn(b, c, q) >= 0.
                    && turn(c, a, q) >= 0.
            });
            if !occupied {
                ear = Some(i);
                break;
            }
        }
        // Malformed/overlapping rings have no unique interior. Progress in
        // boundary order only after exhausting all legal ears.
        let i = ear.or(fallback).unwrap_or(cursor % n);
        emit(ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        ring.remove(i);
        cursor = i % (n - 1);
    }
    if let [a, b, c] = ring[..] {
        emit(a, b, c);
    }
    Ok(())
}

/// Emit local corner triples for a strictly convex n-gon in Blender
/// polyfill order. After clipping an ear, skip its neighbor, retaining
/// the original winding and spreading diagonals around the boundary.
pub fn convex_ears(count: usize, mut emit: impl FnMut([usize; 3])) {
    if count < 3 {
        return;
    }
    let mut ring: std::collections::VecDeque<_> = (0..count).collect();
    while ring.len() > 3 {
        let ear = ring.pop_front().unwrap();
        emit([ring[ring.len() - 1], ear, ring[0]]);
        ring.rotate_left(1);
    }
    emit([ring[0], ring[1], ring[2]]);
}
