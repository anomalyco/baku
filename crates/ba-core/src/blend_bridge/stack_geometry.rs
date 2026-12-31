//! Domain boundaries between the polygon planner and mesh modifiers.
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::mesh::{CustomNormals, Mesh, MeshDomain};
use glam::Vec3;
use std::collections::HashMap;

/// A generated cage has corner vertices but no edge indices. Reconstruct
/// undirected edges in encounter order, without welding coincident vertices.
pub(super) fn edges(mesh: &mut Mesh) -> Result<()> {
    if mesh.corner_edges.len() == mesh.corner_verts.len() {
        return Ok(());
    }
    ensure!(
        mesh.edges.is_empty() && mesh.corner_edges.is_empty(),
        "incomplete edge domain"
    );
    let mut indices = HashMap::new();
    for pair in mesh.face_offsets.windows(2) {
        let face = &mesh.corner_verts[pair[0] as usize..pair[1] as usize];
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            ensure!(a != b, "collapsed polygon edge");
            let id = indices.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let index = mesh.edges.len() as i32;
                mesh.edges.push([a, b]);
                index
            });
            mesh.corner_edges.push(*id);
        }
    }
    Ok(())
}

/// Compute hardened split normals for a beveled mesh.
///
/// On a closed all-edge bevel without sharp edges or prior custom normals, the
/// planner emits the inset faces first, then `segments` quads per edge and
/// finally the corner patches, so one normal per vertex suffices. On partial
/// bevel masks, open meshes, sharp edges, or meshes with prior custom normals,
/// per-corner split normals are emitted: rebuilt faces keep their own face
/// normal, bevel corners touching a single rebuilt face inherit that face's
/// normal, and remaining bevel corners bisect adjacent strip normals or use
/// angle-weighted vertex normals.
pub(super) fn harden(src: &Mesh, mesh: &mut Mesh, segments: usize) -> Result<()> {
    let rebuilt = src.face_count().min(mesh.face_count());
    let strips = rebuilt.saturating_add(src.edges.len().saturating_mul(segments));
    let face_count = mesh.face_count();
    let vert_count = mesh.positions.len();
    if face_count == 0 || vert_count == 0 {
        return Ok(());
    }
    let mut face_normals = Vec::with_capacity(face_count);
    for i in 0..face_count {
        let face = mesh.face_verts(i).context("missing bevel face")?;
        let n = face.len();
        let point = |k: usize| Vec3::from(mesh.positions[face[k % n] as usize]);
        let normal = (1..n.saturating_sub(1))
            .map(|k| (point(k) - point(0)).cross(point(k + 1) - point(0)))
            .sum::<Vec3>()
            .try_normalize()
            .unwrap_or(Vec3::Z);
        face_normals.push(normal);
    }

    let mut original: Vec<Option<Vec3>> = vec![None; vert_count];
    let mut multi_original = vec![false; vert_count];
    let mut profile = vec![Vec3::ZERO; vert_count];
    let mut interior = vec![Vec3::ZERO; vert_count];
    let strip_end = strips.min(face_count);
    for (i, &normal) in face_normals.iter().enumerate() {
        let face = mesh.face_verts(i).context("missing bevel face")?;
        let n = face.len();
        let point = |k: usize| Vec3::from(mesh.positions[face[k % n] as usize]);
        for (k, &index) in face.iter().enumerate() {
            let v = index as usize;
            if i < rebuilt {
                if let Some(prev) = original[v] {
                    if prev.dot(normal) < 1.0 - 1e-6 {
                        multi_original[v] = true;
                    }
                    original[v] = Some((prev + normal).try_normalize().unwrap_or(normal));
                } else {
                    original[v] = Some(normal);
                }
            } else if i < strip_end {
                profile[v] += normal;
            } else {
                let prev = point(k + n - 1) - point(k);
                let next = point(k + 1) - point(k);
                interior[v] += normal * prev.cross(next).length().atan2(prev.dot(next));
            }
        }
    }

    let fast_point = src.edges.len() * 2 == src.corner_verts.len()
        && src.custom_normals.is_none()
        && !src.sharp_edge.contains(&true)
        && strips <= face_count
        && !multi_original.iter().any(|&m| m);
    if fast_point {
        let values = original
            .into_iter()
            .zip(profile)
            .zip(interior)
            .map(|((face, row), cap)| {
                face.or_else(|| row.try_normalize())
                    .or_else(|| cap.try_normalize())
                    .unwrap_or(Vec3::Z)
                    .to_array()
            })
            .collect::<Vec<_>>();
        mesh.custom_normals = Some(CustomNormals::Float(MeshDomain::Point, values));
        return Ok(());
    }

    let mut corner_normals = Vec::with_capacity(mesh.corner_verts.len());
    for (i, &fno) in face_normals.iter().enumerate() {
        let face = mesh.face_verts(i).context("missing bevel face")?;
        for &index in face {
            let v = index as usize;
            let n = if i < rebuilt {
                fno
            } else if !multi_original[v]
                && let Some(orig) = original[v]
            {
                orig
            } else {
                profile[v]
                    .try_normalize()
                    .or_else(|| interior[v].try_normalize())
                    .or(original[v])
                    .unwrap_or(fno)
            };
            corner_normals.push(n.to_array());
        }
    }
    mesh.custom_normals = Some(CustomNormals::Float(MeshDomain::Corner, corner_normals));
    Ok(())
}

/// A non-welded Array preserves the disk order of each authored copy.
/// Recover that order for the adjacent corner planner, using the actual
/// transformed positions rather than recomputing the offset accumulation.
pub(super) fn array_source(mesh: &Mesh, cage: &super::Cage, copies: usize) -> Option<Mesh> {
    let n = mesh.positions.len();
    if n == 0
        || n.checked_mul(copies)? != cage.vertex_count()
        || mesh.edges.len().checked_mul(2)? != 3 * n
        || mesh.corner_verts.len() != 3 * n
        || cage.topology.indices.len() != 3 * cage.vertex_count()
    {
        return None;
    }
    let mut edges = Vec::with_capacity(mesh.edges.len() * copies);
    for i in 0..copies {
        let start = i32::try_from(n * i).ok()?;
        for &[a, b] in &mesh.edges {
            edges.push([start.checked_add(a)?, start.checked_add(b)?]);
        }
    }
    Some(Mesh {
        positions: cage
            .positions
            .cpu()
            .ok()?
            .iter()
            .map(|p| p.truncate().to_array())
            .collect(),
        face_offsets: cage
            .topology
            .face_offsets
            .iter()
            .map(|&i| i as i32)
            .collect(),
        corner_verts: cage.topology.indices.iter().map(|&i| i as i32).collect(),
        edges,
        ..Default::default()
    })
}

fn safe_acos_approx(x: f32) -> f32 {
    let f = x.abs();
    let m = if f < 1.0 { f } else { 1.0 };
    let a = (1.0 - m).sqrt()
        * (std::f32::consts::FRAC_PI_2
            + m * (-0.213_300_99 + m * (0.077_980_48 - m * 0.021_640_95)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

fn calc_tangent_loop(prev: Vec3, next: Vec3) -> Option<glam::Mat3> {
    let eps = f32::EPSILON * 10.0;
    if (prev.x - next.x).abs() <= eps
        && (prev.y - next.y).abs() <= eps
        && (prev.z - next.z).abs() <= eps
    {
        return None;
    }
    let t2 = prev.cross(next).normalize_or_zero();
    let t0 = (prev + next).normalize_or_zero();
    let t1 = t2.cross(t0);
    Some(glam::Mat3::from_cols(t0, t1, t2))
}

fn calc_tangent_spaces(
    mesh: &Mesh,
    coords: &[[f32; 3]],
    with_weights: bool,
) -> (Vec<glam::Mat3>, Vec<f32>, Vec<f32>) {
    let nc = mesh.corner_verts.len();
    let nv = coords.len();
    let mut spaces = vec![glam::Mat3::IDENTITY; nc];
    let mut weights = if with_weights {
        vec![0.0f32; nc]
    } else {
        Vec::new()
    };
    let mut per_vert = if with_weights {
        vec![0.0f32; nv]
    } else {
        Vec::new()
    };
    for pair in mesh.face_offsets.windows(2) {
        let start = pair[0] as usize;
        let term = pair[1] as usize;
        if term < start + 3 || term > nc {
            continue;
        }
        let mut prev_c = term - 2;
        let mut curr_c = term - 1;
        let mut v_prev = (Vec3::from(coords[mesh.corner_verts[prev_c] as usize])
            - Vec3::from(coords[mesh.corner_verts[curr_c] as usize]))
        .normalize_or_zero();
        for next_c in start..term {
            let v_curr_idx = mesh.corner_verts[curr_c] as usize;
            let v_next_idx = mesh.corner_verts[next_c] as usize;
            let v_next = (Vec3::from(coords[v_curr_idx]) - Vec3::from(coords[v_next_idx]))
                .normalize_or_zero();
            if let Some(ts) = calc_tangent_loop(v_prev, v_next) {
                spaces[curr_c] = ts;
                if with_weights {
                    let w = safe_acos_approx(v_next.dot(v_prev)).abs();
                    weights[curr_c] = w;
                    per_vert[v_curr_idx] += w;
                }
            }
            v_prev = v_next;
            let _ = prev_c;
            prev_c = curr_c;
            curr_c = next_c;
        }
    }
    (spaces, weights, per_vert)
}

fn smooth_positions(
    edges: &[[i32; 2]],
    coords: &mut [[f32; 3]],
    degree: &[f32],
    smooth_weights: Option<&[f32]>,
    weighted: bool,
    factor: f32,
    iterations: usize,
) -> Result<()> {
    let n = coords.len();
    if weighted {
        let lambda = factor * 2.0;
        let mut delta = vec![glam::Vec4::ZERO; n];
        for _ in 0..iterations {
            for &[a, b] in edges {
                let (a, b) = (a as usize, b as usize);
                let diff = Vec3::from(coords[b]) - Vec3::from(coords[a]);
                let dist = diff.length();
                let d = diff * dist;
                delta[a] += d.extend(dist);
                delta[b] += (-d).extend(dist);
            }
            for (i, ((p, &count), sum)) in coords.iter_mut().zip(degree).zip(&mut delta).enumerate()
            {
                let div = count * sum.w;
                if div > 10.0 * f32::EPSILON {
                    let w = smooth_weights.map_or(lambda, |sw| lambda * sw[i]);
                    let q = Vec3::from(*p) + sum.truncate() * (w / div);
                    ensure!(q.is_finite(), "non-finite smoothing result");
                    *p = q.to_array();
                }
                *sum = glam::Vec4::ZERO;
            }
        }
    } else {
        let div: Vec<f32> = (0..n)
            .map(|i| {
                let inv = if degree[i] != 0.0 {
                    1.0 / degree[i]
                } else {
                    1.0
                };
                smooth_weights.map_or(factor * inv, |sw| sw[i] * factor * inv)
            })
            .collect();
        let mut delta = vec![Vec3::ZERO; n];
        for _ in 0..iterations {
            for &[a, b] in edges {
                let (a, b) = (a as usize, b as usize);
                let diff = Vec3::from(coords[b]) - Vec3::from(coords[a]);
                delta[a] += diff;
                delta[b] -= diff;
            }
            for ((p, &d_scale), sum) in coords.iter_mut().zip(&div).zip(&mut delta) {
                let q = Vec3::from(*p) + *sum * d_scale;
                ensure!(q.is_finite(), "non-finite smoothing result");
                *p = q.to_array();
                *sum = Vec3::ZERO;
            }
        }
    }
    Ok(())
}

/// Port of Blender 5.3 `MOD_correctivesmooth.cc`: supports Only Smooth as well
/// as `ORCO` / `BIND` tangent-space rest-delta ("delta-mush"), vertex groups,
/// group inversion, boundary pinning and scale.
pub(super) fn corrective(
    file: &ba_data_abi::blend::Blend<'_>,
    object: &ba_data_abi::blend::scene::Object,
    raw: ba_data_abi::blend::Value<'_>,
    mesh: &mut Mesh,
    remaining: &mut usize,
) -> Result<()> {
    let flag = raw.int("flag");
    let smooth_type = raw.int("smooth_type");
    let rest_source = raw.field("rest_source").map_or(0, |f| f.int(""));
    ensure!(
        raw.ty() == "CorrectiveSmoothModifierData"
            && flag & !7 == 0
            && matches!(smooth_type, 0 | 1)
            && matches!(rest_source, 0 | 1),
        "invalid corrective smooth modifier settings"
    );
    let invert_vgroup = flag & 1 != 0;
    let only_smooth = flag & 2 != 0;
    let pin_boundary = flag & 4 != 0;
    let weighted = smooth_type == 1;
    let iterations = usize::try_from(raw.int("repeat").max(0))?;
    let factor = raw.float("lambda");
    let scale = raw.field("scale").map_or(1.0, |f| f.float(""));
    ensure!(
        factor.is_finite() && scale.is_finite(),
        "invalid corrective smooth settings"
    );
    if iterations == 0 || factor == 0.0 || mesh.positions.is_empty() {
        return Ok(());
    }
    edges(mesh)?;
    let n = mesh.positions.len();
    for &cv in &mesh.corner_verts {
        ensure!(
            cv >= 0 && (cv as usize) < n,
            "corrective smooth corner vertex out of range"
        );
    }
    super::charge(
        remaining,
        iterations
            .saturating_add(2)
            .saturating_mul(n.max(mesh.edges.len()).max(mesh.corner_verts.len())),
    )?;

    let mut degree = vec![0f32; n];
    for &[a, b] in &mesh.edges {
        for v in [a, b] {
            *degree.get_mut(v as usize).context("bad smooth edge")? += 1.;
        }
    }

    let defgrp_name = raw.string("defgrp_name");
    let vgroup = if defgrp_name.is_empty() || mesh.weights.len() != n {
        None
    } else {
        mesh.vertex_groups.iter().position(|g| g == defgrp_name)
    };
    let smooth_weights = if vgroup.is_some() || pin_boundary {
        let mut sw = if let Some(grp) = vgroup {
            mesh.weights
                .iter()
                .map(|list| {
                    let w = list
                        .iter()
                        .find(|&&(g, _)| g as usize == grp)
                        .map_or(0.0, |&(_, v)| v);
                    if invert_vgroup { 1.0 - w } else { w }
                })
                .collect::<Vec<f32>>()
        } else {
            vec![1.0f32; n]
        };
        if pin_boundary {
            let mut boundaries = vec![0u8; mesh.edges.len()];
            for &ce in &mesh.corner_edges {
                if let Some(b) = boundaries.get_mut(ce as usize) {
                    *b |= b.wrapping_add(1);
                }
            }
            for (ei, &b) in boundaries.iter().enumerate() {
                if b == 1 {
                    let [u, v] = mesh.edges[ei];
                    sw[u as usize] = 0.0;
                    sw[v as usize] = 0.0;
                }
            }
        }
        Some(sw)
    } else {
        None
    };

    if only_smooth {
        smooth_positions(
            &mesh.edges,
            &mut mesh.positions,
            &degree,
            smooth_weights.as_deref(),
            weighted,
            factor,
            iterations,
        )?;
        mesh.normals.clear();
        return Ok(());
    }

    let rest_coords: Vec<[f32; 3]> = if rest_source == 0 {
        let orig = file
            .mesh(object.data)
            .context("missing corrective smooth rest mesh")?;
        if orig.positions.len() != n {
            // Match Blender's BKE_modifier_set_error(..., "Original vertex count mismatch"):
            // leave vertexCos unchanged when topology changed upstream.
            return Ok(());
        }
        orig.positions
    } else {
        let bind_num = usize::try_from(raw.int("bind_coords_num")).unwrap_or(0);
        let Some(bytes) = raw.data("bind_coords") else {
            return Ok(());
        };
        if bind_num != n || bytes.len() < n.saturating_mul(12) {
            return Ok(());
        }
        let endian = file.header().endian;
        let mut coords = Vec::with_capacity(n);
        for i in 0..n {
            let base = i * 12;
            let p = [
                endian.f32(bytes[base..base + 4].try_into().unwrap()),
                endian.f32(bytes[base + 4..base + 8].try_into().unwrap()),
                endian.f32(bytes[base + 8..base + 12].try_into().unwrap()),
            ];
            ensure!(
                p.iter().all(|v| v.is_finite()),
                "non-finite corrective bind coord"
            );
            coords.push(p);
        }
        coords
    };

    let mut smooth_rest = rest_coords.clone();
    smooth_positions(
        &mesh.edges,
        &mut smooth_rest,
        &degree,
        smooth_weights.as_deref(),
        weighted,
        factor,
        iterations,
    )?;
    let (rest_tangents, _, _) = calc_tangent_spaces(mesh, &smooth_rest, false);
    let nc = mesh.corner_verts.len();
    let compute_delta = |(&cv, &ts): (&i32, &glam::Mat3)| {
        let v_idx = cv as usize;
        let delta = Vec3::from(rest_coords[v_idx]) - Vec3::from(smooth_rest[v_idx]);
        let imat = if ts.determinant().abs() > 1e-12 {
            ts.inverse()
        } else {
            ts.transpose()
        };
        imat * delta
    };
    let rest_deltas: Vec<Vec3> = if nc >= 4096 {
        use rayon::prelude::*;
        mesh.corner_verts[..nc]
            .par_iter()
            .zip(&rest_tangents[..nc])
            .map(compute_delta)
            .collect()
    } else {
        mesh.corner_verts[..nc]
            .iter()
            .zip(&rest_tangents[..nc])
            .map(compute_delta)
            .collect()
    };

    smooth_positions(
        &mesh.edges,
        &mut mesh.positions,
        &degree,
        smooth_weights.as_deref(),
        weighted,
        factor,
        iterations,
    )?;
    let (posed_tangents, tangent_weights, weights_per_vert) =
        calc_tangent_spaces(mesh, &mesh.positions, true);
    for (l_idx, &cv) in mesh.corner_verts.iter().enumerate().take(nc) {
        let v_idx = cv as usize;
        let denom = weights_per_vert[v_idx];
        let weight = if denom > 0.0 {
            tangent_weights[l_idx] / denom
        } else {
            0.0
        };
        if weight <= 0.0 || !weight.is_finite() {
            continue;
        }
        let d = (posed_tangents[l_idx] * rest_deltas[l_idx]) * (weight * scale);
        let q = Vec3::from(mesh.positions[v_idx]) + d;
        ensure!(q.is_finite(), "non-finite corrective smooth output");
        mesh.positions[v_idx] = q.to_array();
    }
    mesh.normals.clear();
    Ok(())
}
