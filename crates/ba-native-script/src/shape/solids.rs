//! A common lathe for turned solids. A pole owns one vertex regardless
//! of the radial resolution. Caps are just profile segments to the axis.
use super::{check_size, count, num, orient, positive};
use crate::Geometry;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::f32::consts::{PI, TAU};

fn lathe(mut profile: Vec<[f32; 2]>, n: usize, mut closed: bool) -> Result<Geometry> {
    ensure!(profile.len() >= 2, "provide at least two [radius,z] points");
    if closed && profile.iter().any(|p| p[0] == 0.) {
        // Cut the ring along the axis segment, never invent a horizontal
        // cap at a non-pole. A single isolated pole pinches two shells.
        let start = (0..profile.len())
            .find(|&i| profile[i][0] == 0. && profile[(i + 1) % profile.len()][0] > 0.)
            .context("include a positive profile radius")?;
        profile.rotate_left(start);
        ensure!(
            profile.last().unwrap()[0] == 0.,
            "a closed ring touching the axis needs two adjacent poles; use distinct bottom and top heights"
        );
        closed = false;
    }
    if closed {
        ensure!(
            profile.len() >= 3,
            "provide three or more distinct points for a ring"
        );
    } else {
        let first = profile[0];
        let last = *profile.last().unwrap();
        if first[0] > 0. {
            profile.insert(0, [0., first[1]]);
        }
        if last[0] > 0. {
            profile.push([0., last[1]]);
        }
        ensure!(
            profile.len() >= 3 && profile[1..profile.len() - 1].iter().all(|p| p[0] > 0.),
            "keep zero radius only at profile ends"
        );
    }
    ensure!(
        profile.windows(2).all(|w| w[0] != w[1]),
        "remove duplicate adjacent profile points"
    );
    let rings = profile.len() - if closed { 0 } else { 2 };
    check_size(n * rings + 2, 2 * n * rings)?;
    let mut g = Geometry::default();
    let mut starts = Vec::with_capacity(profile.len());
    for &[radius, z] in &profile {
        starts.push(g.positions.len() as u32);
        if radius == 0. {
            g.positions.push([0., 0., z]);
        } else {
            for i in 0..n {
                let (s, c) = (TAU * i as f32 / n as f32).sin_cos();
                g.positions.push([radius * c, radius * s, z]);
            }
        }
    }
    for i in 0..profile.len() - usize::from(!closed) {
        let j = (i + 1) % profile.len();
        let (a, b) = (starts[i], starts[j]);
        for k in 0..n as u32 {
            let l = (k + 1) % n as u32;
            if profile[i][0] == 0. {
                g.indices.push([a, b + l, b + k]);
            } else if profile[j][0] == 0. {
                g.indices.push([a + k, a + l, b]);
            } else {
                g.indices
                    .extend([[a + k, a + l, b + l], [a + k, b + l, b + k]]);
            }
        }
    }
    orient(&mut g);
    Ok(g)
}

pub(super) fn build(kind: &str, a: &[Value], o: &Value) -> Result<Geometry> {
    let n = count(&o["segs"], 48, 3, 4096, "segs")?;
    let rings = count(&o["rings"], 24, 3, 1024, "rings")?;
    match kind {
        "box" | "plane" => {
            let sx = positive(&a[0], "width")?;
            let sy = a
                .get(1)
                .map(|v| positive(v, "depth"))
                .transpose()?
                .unwrap_or(sx);
            let sz = a
                .get(2)
                .map(|v| positive(v, "height"))
                .transpose()?
                .unwrap_or(sy);
            let cmd = if kind == "box" {
                "mesh.primitive_cube_add"
            } else {
                "mesh.primitive_plane_add"
            };
            let (_, mut g) = crate::commands::primitive(cmd, &json!({"size":1.}))?;
            for [x, y, z] in &mut g.positions {
                *x *= sx;
                *y *= sy;
                *z *= sz;
            }
            Ok(g)
        }
        "icosphere" => {
            let radius = positive(&a[0], "radius")?;
            let subdiv = count(a.get(1).unwrap_or(&Value::Null), 2, 1, 8, "subdiv")?;
            Ok(crate::primitives::primitive(
                "mesh.primitive_ico_sphere_add",
                &json!({"radius":radius,"subdivisions":subdiv}),
            )?
            .1)
        }
        "sphere" => {
            let r = positive(&a[0], "radius")?;
            let mut profile = vec![[0., -r]];
            for i in 1..rings {
                let (s, c) = (PI * i as f32 / rings as f32).sin_cos();
                profile.push([r * s, -r * c]);
            }
            profile.push([0., r]);
            lathe(profile, n, false)
        }
        "torus" => {
            let major = positive(&a[0], "major radius")?;
            let minor = positive(&a[1], "minor radius")?;
            ensure!(major > minor, "use major radius > minor radius");
            let profile = (0..rings)
                .map(|i| {
                    let (s, c) = (TAU * i as f32 / rings as f32).sin_cos();
                    [major + minor * c, minor * s]
                })
                .collect();
            lathe(profile, n, true)
        }
        "pipe" => {
            let ro = positive(&a[0], "outer radius")?;
            let ri = positive(&a[1], "inner radius")?;
            let z = positive(&a[2], "height")? / 2.;
            ensure!(ro > ri, "use outer radius > inner radius");
            lathe(vec![[ro, -z], [ro, z], [ri, z], [ri, -z]], n, true)
        }
        "polygon" | "cyl" => {
            let skip = usize::from(kind == "polygon");
            let n = if skip == 1 {
                count(&a[0], 0, 3, 4096, "sides")?
            } else {
                n
            };
            ensure!(n >= 3, "supply at least 3 sides");
            let r = positive(&a[skip], "radius")?;
            let z = positive(&a[skip + 1], "height")? / 2.;
            let mut g = lathe(vec![[r, -z], [r, z]], n, false)?;
            match o.get("axis").map(Value::as_str) {
                Some(Some("x")) => {
                    for p in &mut g.positions {
                        p.rotate_right(1);
                    }
                }
                Some(Some("y")) => {
                    for p in &mut g.positions {
                        p.rotate_left(1);
                    }
                }
                None | Some(Some("z")) => {}
                _ => bail!("use axis 'x', 'y' or 'z'"),
            }
            Ok(g)
        }
        "cone" => {
            let r0 = num(&a[0], "bottom radius")?;
            let r1 = num(&a[1], "top radius")?;
            let z = positive(&a[2], "height")? / 2.;
            ensure!(
                r0 >= 0. && r1 >= 0. && r0 + r1 > 0.,
                "use nonnegative radii with at least one positive"
            );
            lathe(vec![[r0, -z], [r1, z]], n, false)
        }
        "revolve" => {
            let pts = a[0]
                .as_array()
                .context("use an array of [radius,z] points")?;
            ensure!(
                (2..=4096).contains(&pts.len()),
                "provide 2..4096 [radius,z] profile points"
            );
            let mut profile = Vec::with_capacity(pts.len());
            for p in pts {
                ensure!(
                    p.as_array().is_some_and(|v| v.len() == 2),
                    "use [radius,z] profile points"
                );
                let r = num(&p[0], "radius")?;
                ensure!(r >= 0., "use nonnegative profile radii");
                profile.push([r, num(&p[1], "z")?]);
            }
            let closed = profile.first() == profile.last();
            if closed {
                profile.pop();
            }
            let mut contour = profile.clone();
            if !closed {
                if contour[0][0] > 0. {
                    contour.insert(0, [0., contour[0][1]]);
                }
                let last = *contour.last().unwrap();
                if last[0] > 0. {
                    contour.push([0., last[1]]);
                }
            }
            super::extrude::triangulate(&contour).context("use a simple nonzero-area profile")?;
            lathe(profile, n, closed)
        }
        _ => bail!("use a solid from ba guide shape"),
    }
}
