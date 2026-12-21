//! All placement happens in scene coordinates; we bake the transform once
//! so subsequent booleans, alignment, and inspection agree on the bounds.
use super::{bounds, check_size, count, num, point, positive};
use crate::Geometry;
use anyhow::{Context, Result, bail, ensure};
use glam::{EulerRot, Quat, Vec3};
use serde_json::Value;

fn axis(v: &Value) -> Result<usize> {
    match v.as_str() {
        Some("x") => Ok(0),
        Some("y") => Ok(1),
        Some("z") => Ok(2),
        _ => bail!("choose axis 'x', 'y' or 'z'"),
    }
}

fn map(g: &mut Geometry, f: impl Fn(Vec3) -> Vec3) {
    for p in &mut g.positions {
        *p = f(Vec3::from_array(*p)).to_array();
    }
}

fn rotate(g: &mut Geometry, degrees: Vec3, origin: Vec3) {
    let [x, y, z] = degrees.to_array().map(f32::to_radians);
    let q = Quat::from_euler(EulerRot::ZYX, z, y, x);
    map(g, |v| origin + q * (v - origin));
}

fn translate(g: &mut Geometry, offset: Vec3) {
    map(g, |v| v + offset);
}

fn ground(g: &mut Geometry, z: f32) {
    let bottom = bounds(g).0.z;
    map(g, |v| Vec3::new(v.x, v.y, (v.z - bottom) + z));
}

fn append(out: &mut Geometry, g: &Geometry, rot: Quat, offset: Vec3) {
    let base = out.positions.len() as u32;
    out.positions.extend(
        g.positions
            .iter()
            .map(|p| (rot * Vec3::from_array(*p) + offset).to_array()),
    );
    out.indices
        .extend(g.indices.iter().map(|t| t.map(|v| v + base)));
}

pub(super) fn join(parts: &[&Geometry]) -> Result<Geometry> {
    let mut out = Geometry::default();
    for g in parts {
        check_size(
            out.positions.len() + g.positions.len(),
            out.indices.len() + g.indices.len(),
        )?;
        append(&mut out, g, Quat::IDENTITY, Vec3::ZERO);
    }
    Ok(out)
}

fn copies(g: &Geometry, n: usize, f: impl Fn(usize) -> Result<(Quat, Vec3)>) -> Result<Geometry> {
    let verts = g.positions.len().saturating_mul(n);
    let tris = g.indices.len().saturating_mul(n);
    check_size(verts, tris)?;
    let mut out = Geometry {
        positions: Vec::with_capacity(verts),
        indices: Vec::with_capacity(tris),
    };
    for i in 0..n {
        let (rot, offset) = f(i)?;
        append(&mut out, g, rot, offset);
    }
    Ok(out)
}

pub(super) fn place(mut g: Geometry, o: &Value) -> Result<Geometry> {
    if let Some(v) = o.get("rot") {
        rotate(&mut g, point(v, "rot")?, Vec3::ZERO);
    }
    if let Some(v) = o.get("z0") {
        ground(&mut g, num(v, "z0")?);
    }
    if let Some(at) = o.get("at") {
        let list = at
            .as_array()
            .filter(|a| !a.is_empty())
            .context("use at:[x,y,z] or at:[[x,y,z],...]")?;
        if list[0].is_array() {
            return copies(&g, list.len(), |i| {
                Ok((Quat::IDENTITY, point(&list[i], "at")?))
            });
        }
        translate(&mut g, point(at, "at")?);
    }
    Ok(g)
}

pub(super) fn apply(
    g: &Geometry,
    kind: &str,
    a: &[Value],
    target: Option<&Geometry>,
    o: &Value,
) -> Result<Geometry> {
    if matches!(kind, "array" | "radial") {
        let n = count(&a[0], 0, 1, 1_000_000, "copies")?;
        ensure!(n > 0, "use a positive copy count");
        if kind == "array" {
            let step = point(&a[1], "step")?;
            ensure!(
                n == 1 || step != Vec3::ZERO,
                "use a nonzero step for multiple copies"
            );
            return copies(g, n, |i| Ok((Quat::IDENTITY, step * i as f32)));
        }
        let r = a
            .get(1)
            .map(|v| num(v, "radius"))
            .transpose()?
            .unwrap_or_default();
        ensure!(r >= 0., "use a nonnegative radius");
        let ax = a.get(2).map(axis).transpose()?.unwrap_or(2);
        let start = Vec3::AXES[(ax + 1) % 3] * r;
        return copies(g, n, |i| {
            let q =
                Quat::from_axis_angle(Vec3::AXES[ax], std::f32::consts::TAU * i as f32 / n as f32);
            Ok((q, q * start))
        });
    }
    let mut out = g.clone();
    match kind {
        "move" | "rot" => {
            let xyz = Vec3::new(num(&a[0], "x")?, num(&a[1], "y")?, num(&a[2], "z")?);
            if kind == "move" {
                translate(&mut out, xyz);
            } else {
                let origin = a
                    .get(3)
                    .map(|v| point(v, "origin"))
                    .transpose()?
                    .unwrap_or_default();
                rotate(&mut out, xyz, origin);
            }
        }
        "scale" => {
            let x = positive(&a[0], "sx")?;
            let y = a
                .get(1)
                .map(|v| positive(v, "sy"))
                .transpose()?
                .unwrap_or(x);
            let z = a
                .get(2)
                .map(|v| positive(v, "sz"))
                .transpose()?
                .unwrap_or(y);
            map(&mut out, |v| v * Vec3::new(x, y, z));
        }
        "mirror" => {
            let i = axis(&a[0])?;
            for v in &mut out.positions {
                v[i] = -v[i];
            }
            for t in &mut out.indices {
                t.swap(1, 2);
            }
        }
        "z0" => ground(&mut out, num(&a[0], "z0")?),
        "on" => {
            let gap = o
                .get("gap")
                .map(|v| num(v, "gap"))
                .transpose()?
                .unwrap_or_default();
            let top = bounds(target.context("supply a base shape")?).1.z;
            ground(&mut out, top + gap);
        }
        "align" => {
            let i = axis(&a[0])?;
            let anchor = |mesh: &Geometry| -> Result<f32> {
                let (lo, hi) = bounds(mesh);
                match a[1].as_str() {
                    Some("min") => Ok(lo[i]),
                    Some("max") => Ok(hi[i]),
                    Some("center") => Ok(lo[i] * 0.5 + hi[i] * 0.5),
                    _ => bail!("use 'min', 'center' or 'max'"),
                }
            };
            let dst = match target {
                Some(t) => anchor(t)?,
                None => num(&a[2], "target")?,
            };
            let src = anchor(g)?;
            for v in &mut out.positions {
                v[i] = (v[i] - src) + dst;
            }
        }
        _ => bail!("use a transform from ba guide shape"),
    }
    Ok(out)
}
