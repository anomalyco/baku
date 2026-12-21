//! All placement happens in scene coordinates; we bake the transform once
//! so subsequent booleans, alignment, and inspection agree on the bounds.
use super::{bounds, check_size, count, num, point, positive};
use crate::{Geometry, Object, boolean};
use anyhow::{Context, Result, bail, ensure};
use glam::{EulerRot, Mat4, Quat, Vec3};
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

fn append(out: &mut Geometry, g: &Geometry, matrix: Mat4) -> Result<()> {
    check_size(
        out.positions.len().checked_add(g.positions.len()).context("vertex count overflow")?,
        out.indices.len().checked_add(g.indices.len()).context("triangle count overflow")?,
    )?;
    let base = out.positions.len() as u32;
    out.positions.extend(
        g.positions
            .iter()
            .map(|p| matrix.transform_point3(Vec3::from_array(*p)).to_array()),
    );
    out.indices
        .extend(g.indices.iter().map(|t| t.map(|v| v + base)));
    Ok(())
}

pub(super) fn join(parts: &[&Geometry]) -> Result<Geometry> {
    let mut out = Geometry::default();
    for g in parts {
        append(&mut out, g, Mat4::IDENTITY)?;
    }
    Ok(out)
}

fn is_closed(g: &Geometry) -> Result<bool> {
    let obj = Object {
        geometry: g.clone(),
        ..Default::default()
    };
    Ok(crate::topology::inspect(&obj)?["watertight"] == true)
}

fn copies(g: &Geometry, n: usize, f: impl Fn(usize) -> Result<Mat4>) -> Result<Geometry> {
    let verts = g.positions.len().checked_mul(n).context("vertex count overflow")?;
    let tris = g.indices.len().checked_mul(n).context("triangle count overflow")?;
    check_size(verts, tris)?;
    let mut out = Geometry {
        positions: Vec::with_capacity(verts),
        indices: Vec::with_capacity(tris),
    };
    let transforms = (0..n).map(f).collect::<Result<Vec<_>>>()?;
    // Only inspect a mesh for solid connectivity if a union is needed.
    // Open surfaces such as uncapped sweeps have no interior to merge.
    let groups = boolean::copy_groups(g, &transforms);
    if groups.as_ref().is_ok_and(|groups| groups.disjoint) || !is_closed(g)? {
        for matrix in transforms {
            append(&mut out, g, matrix)?;
        }
        return Ok(out);
    }
    for group in groups?.iter() {
        if let &[i] = group {
            append(&mut out, g, transforms[i])?;
        } else {
            let merged = boolean::union_copies(g, &transforms, group)
                .and_then(|s| super::require_solid(s, "coplanar overlap"));
            if let Ok(solid) = merged {
                append(&mut out, &solid, Mat4::IDENTITY)?;
            } else {
                for &idx in group {
                    append(&mut out, g, transforms[idx])?;
                }
            }
        }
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
                Ok(Mat4::from_translation(point(&list[i], "at")?))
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
        let n = count(&a[0], 0, 1, usize::MAX, "copies")?;
        ensure!(n > 0, "use a positive copy count");
        if kind == "array" {
            let step = point(&a[1], "step")?;
            ensure!(
                n == 1 || step != Vec3::ZERO,
                "use a nonzero step for multiple copies"
            );
            return copies(g, n, |i| Ok(Mat4::from_translation(step * i as f32)));
        }
        let r = a
            .get(1)
            .map(|v| num(v, "radius"))
            .transpose()?
            .unwrap_or_default();
        ensure!(r >= 0., "use a nonnegative radius");
        let ax = a.get(2).map(axis).transpose()?.unwrap_or(2);
        let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
        return copies(g, n, |i| {
            // Compute only the first quadrant so opposite copies agree
            // exactly. Tiny residual rotations create sliver faces in CSG.
            let angle = std::f64::consts::FRAC_PI_2 * (4 * i % n) as f64 / n as f64;
            let (s, c) = angle.sin_cos();
            let (s, c) = match 4 * i / n {
                0 => (s, c),
                1 => (c, -s),
                2 => (-s, -c),
                _ => (-c, s),
            };
            let mut m = Mat4::IDENTITY;
            m.col_mut(u)[u] = c as f32;
            m.col_mut(u)[v] = s as f32;
            m.col_mut(v)[u] = -s as f32;
            m.col_mut(v)[v] = c as f32;
            m.w_axis += m.col(u) * r;
            Ok(m)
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

#[cfg(test)]
mod tests {
    use crate::{Draft, vm};
    use anyhow::Result;
    use serde_json::{Value, json};

    fn stats(code: &str) -> Result<Value> {
        let result = vm::run(&mut Draft::default(), &json!({"code":code}))?;
        Ok(result["result"].clone())
    }

    fn solid_volume(s: &Value) -> f64 {
        assert_eq!(s["watertight"], true, "{s}");
        assert_eq!(s["degenerate"], 0, "{s}");
        s["volume"].as_f64().unwrap()
    }

    #[test]
    fn radial_union_accepts_a_through_cut() -> Result<()> {
        let t = stats(
            r#"
            const s=ba.shape, bars=s.box(2,.4,.4).radial(3);
            return [bars.stats(), bars.cut(s.cyl(.1,1)).stats(), s.box(2,.4,.4).radial(4).stats()];
        "#,
        )?;
        let volume = solid_volume(&t[0]);
        assert!((0.7..0.96).contains(&volume), "{t}");
        assert!((solid_volume(&t[2]) - 0.576).abs() < 1e-5, "{t}");
        let removed = volume - solid_volume(&t[1]);
        assert!(
            (removed - 0.004 * std::f64::consts::PI).abs() < 0.0001,
            "{t}"
        );
        Ok(())
    }

    #[test]
    fn overlapping_placed_cutters_remove_their_union_once() -> Result<()> {
        let t = stats(
            r#"
            const s=ba.shape, at=[[0,0,0],[.3,0,0]];
            return [s.cyl(.4,3,{at}).stats(),s.box(2).cut(s.cyl(.4,3),{at}).stats()];
        "#,
        )?;
        let area = solid_volume(&t[0]) / 3.;
        assert!((0.73..0.74).contains(&area), "{t}");
        assert!((solid_volume(&t[1]) - (8. - 2. * area)).abs() < 1e-5, "{t}");
        Ok(())
    }

    #[test]
    fn arrays_merge_only_solid_clusters_and_join_stays_explicit() -> Result<()> {
        let t = stats(
            r#"
            const s=ba.shape, box=s.box(1), row=box.array(3,[0,0,.5]);
            const mixed=s.box(1,{at:[[0,0,0],[4,0,0],[0,0,.5],[0,0,1]]});
            return [row,mixed,row.add(box.move(0,0,1.5)),row.intersect(box),
                box.join(box.move(0,0,.5)),s.plane(1,1).array(2,[0,.5,0])].map(x=>x.stats());
        "#,
        )?;
        for (i, expected) in [2., 3., 2.5, 1., 2.].into_iter().enumerate() {
            assert!((solid_volume(&t[i]) - expected).abs() < 1e-5, "{t}");
        }
        assert_eq!(t[5]["tris"], 4);
        Ok(())
    }

    #[test]
    fn touching_faces_do_not_leave_an_internal_partition() -> Result<()> {
        let g = super::super::solids::build("box", &[json!(1)], &json!({}))?;
        let geometry = super::place(g, &json!({"at":[[0,0,0],[1,0,0],[4,0,0]]}))?;
        let t = crate::topology::inspect(&crate::Object {
            geometry,
            ..Default::default()
        })?;
        assert_eq!(t["connected_components"], 2);
        assert_eq!(t["watertight"], true);
        Ok(())
    }

    #[test]
    fn large_disjoint_column_bypasses_the_overlap_budget() -> Result<()> {
        let g = super::super::solids::build("box", &[json!(1)], &json!({}))?;
        let column = super::copies(&g, 8192, |i| {
            Ok(glam::Mat4::from_translation(glam::Vec3::Y * (i * 2) as f32))
        })?;
        assert_eq!(column.indices.len(), 8192 * g.indices.len());
        let err = super::copies(&g, 8192, |_| Ok(glam::Mat4::IDENTITY)).unwrap_err();
        assert!(
            err.to_string().contains("reduce overlapping copies"),
            "{err}"
        );
        Ok(())
    }
}
