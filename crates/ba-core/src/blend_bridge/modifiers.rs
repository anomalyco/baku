//! Decode only the render settings represented by ba-geonodes-gpu.
//! Unsupported options abort this object's stack rather than applying a prefix.
use ba_blend::{
    Blend,
    scene::{ModifierSummary, Object},
};
use ba_geonodes_gpu::{
    Array, Bevel, Direction, Displace, Mirror, Modifier, Solidify, Subsurf, Texture,
};
use glam::{Mat4, Vec3};

#[path = "modifier_geometry.rs"]
mod modifier_geometry;
use modifier_geometry::{
    bounds_size, fit_length_count, is_axis_flip, mirror_axis_matrix, object_offset_matrix,
};

pub(super) fn decode_stack(
    file: &Blend<'_>,
    owner: &Object,
    mesh: &ba_blend::mesh::Mesh,
    m: &ModifierSummary,
) -> Option<Vec<Modifier>> {
    let v = file.get(m.old)?;
    let flags = if m.kind == "ARRAY" {
        v.int("flags")
    } else {
        v.int("flag")
    };
    Some(match v.ty() {
        "SubsurfModifierData"
            if matches!(v.int("subdivType"), 0 | 1)
                && v.int("flags") & (32 | 64 | 128) == 0
                && v.int("boundary_smooth") == 0 =>
        {
            vec![Modifier::Subsurf(Subsurf {
                levels: m.render_levels?,
                simple: m.simple,
            })]
        }
        "ArrayModifierData"
            if matches!(v.int("fit_type"), 0 | 1)
                && v.ptr("start_cap") == 0
                && v.ptr("end_cap") == 0
                && v.floats::<2>("uv_offset") == [0.; 2]
                && flags & 2 == 0
                && v.int("offset_type") & !7 == 0 =>
        {
            let offset_type = v.int("offset_type");
            let offset = |bit, field| {
                if offset_type & bit != 0 {
                    Vec3::from(v.floats::<3>(field))
                } else {
                    Vec3::ZERO
                }
            };
            let constant = offset(1, "offset");
            let relative = offset(2, "scale");
            let offset_ptr = if offset_type & 4 != 0 {
                v.ptr("offset_ob")
            } else {
                0
            };
            let object = if offset_ptr != 0 {
                object_offset_matrix(
                    Mat4::from_cols_array_2d(&owner.matrix_world),
                    Mat4::from_cols_array_2d(&file.object_world(offset_ptr)?),
                )?
            } else {
                Mat4::IDENTITY
            };
            let count = if v.int("fit_type") == 0 {
                m.count?
            } else {
                // Later stack entries need bounds from the evaluated cage.
                if owner.modifiers.iter().find(|v| v.show_render)?.old != m.old {
                    return None;
                }
                let size = bounds_size(mesh)?;
                fit_length_count(
                    v.float("length"),
                    constant + relative * size,
                    object,
                    mesh.positions.len(),
                )?
            };
            vec![Modifier::Array(Array {
                count,
                constant,
                relative,
                object,
                merge: (flags & 1 != 0).then(|| v.float("merge_dist")),
            })]
        }
        "MirrorModifierData"
            if v.floats::<2>("uv_offset") == [0.; 2]
                && v.floats::<2>("uv_offset_copy") == [0.; 2]
                && flags & (6 | (7 << 8) | (1 << 14)) == 0 =>
        {
            let axes = m.axes?;
            let merge = (flags & 128 == 0).then(|| v.float("tolerance"));
            let mirror_ptr = v.ptr("mirror_ob");
            if mirror_ptr == 0 {
                vec![Modifier::Mirror(Mirror {
                    axes,
                    bisect: false,
                    merge,
                })]
            } else {
                mirror_ops(file, owner, axes, merge, mirror_ptr)?
            }
        }
        "SolidifyModifierData"
            if v.int("mode") == 0
                && flags & !(3 | 32) == 0
                && v.string("defgrp_name").is_empty()
                && v.int("mat_ofs") == 0
                && v.int("mat_ofs_rim") == 0
                && v.float("offset_clamp") == 0. =>
        {
            vec![Modifier::Solidify(Solidify {
                thickness: m.thickness?,
                offset: v.float("offset_fac"),
                rim: flags & 1 != 0,
            })]
        }
        "BevelModifierData"
            if v.int("val_flags") == 0
                && v.int("profile_type") == 0
                && v.int("lim_flags") & !8 == 0
                && v.int("mat") < 0
                && v.int("miter_inner") == 0
                && v.int("miter_outer") == 0
                && v.int("flags") & !4 == 0
                && v.float("profile") == 0.5
                && (1..=64).contains(&m.segments?) =>
        {
            vec![Modifier::Bevel(
                if v.field("affect_type").is_some() && v.int("affect_type") == 0 {
                    Bevel::vertices(m.width?, m.segments?)
                } else {
                    Bevel::edges(m.width?, m.segments?)
                },
            )]
        }
        "DisplaceModifierData"
            if v.int("texmapping") == 0
                && v.int("space") == 0
                && v.string("defgrp_name").is_empty() =>
        {
            vec![Modifier::Displace(Displace {
                direction: match v.int("direction") {
                    0 => Direction::X,
                    1 => Direction::Y,
                    2 => Direction::Z,
                    3 => Direction::Normal,
                    _ => return None,
                },
                texture: if v.ptr("texture") == 0 {
                    Texture::Height {
                        size: [1, 1],
                        pixels: vec![1.],
                    }
                } else {
                    texture(v.follow("texture")?)?
                },
                strength: v.float("strength"),
                midlevel: v.float("midlevel"),
            })]
        }
        _ => return None,
    })
}

/// Mirror around a reference object's local axes. The conjugated reflection is
/// exact for a single axis as a two-copy Array. Multiple axes are returned as
/// sequential one-axis operations, matching Blender's per-axis expansion and
/// merge order.
fn mirror_ops(
    file: &Blend<'_>,
    owner: &Object,
    axes: [bool; 3],
    merge: Option<f32>,
    mirror_ptr: u64,
) -> Option<Vec<Modifier>> {
    let target_world = Mat4::from_cols_array_2d(&owner.matrix_world);
    let mirror_world = Mat4::from_cols_array_2d(&file.object_world(mirror_ptr)?);
    let active: Vec<usize> = axes
        .iter()
        .enumerate()
        .filter_map(|(axis, &enabled)| enabled.then_some(axis))
        .collect();
    if active.is_empty() {
        return Some(vec![Modifier::Mirror(Mirror {
            axes,
            bisect: false,
            merge,
        })]);
    }
    let mut matrices = Vec::with_capacity(active.len());
    for &axis in &active {
        matrices.push(mirror_axis_matrix(target_world, mirror_world, axis)?);
    }
    let mut combined = [false; 3];
    let simple = |axis: usize, matrix: Mat4| {
        let mut one = [false; 3];
        one[axis] = true;
        is_axis_flip(matrix, one)
    };
    let all_simple = active
        .iter()
        .enumerate()
        .all(|(index, &axis)| simple(axis, matrices[index]));
    if all_simple {
        for &axis in &active {
            combined[axis] = true;
        }
        return Some(vec![Modifier::Mirror(Mirror {
            axes: combined,
            bisect: false,
            merge,
        })]);
    }
    let mut ops = Vec::with_capacity(active.len());
    for (index, &axis) in active.iter().enumerate() {
        let matrix = matrices[index];
        if simple(axis, matrix) {
            let mut one = [false; 3];
            one[axis] = true;
            ops.push(Modifier::Mirror(Mirror {
                axes: one,
                bisect: false,
                merge,
            }));
        } else {
            let threshold = match merge {
                Some(t) if t.is_finite() && t > 0.0 => Some(t),
                Some(_) => return None,
                None => None,
            };
            ops.push(Modifier::Array(Array {
                count: 2,
                constant: Vec3::ZERO,
                relative: Vec3::ZERO,
                object: matrix,
                merge: threshold,
            }));
        }
    }
    Some(ops)
}

// Only local-space procedural inputs with a matching scalar field are
// representable. Image maps require a separate sampling and UV domain.
fn texture(tex: ba_blend::Value<'_>) -> Option<Texture> {
    if tex.ty() != "Tex"
        || tex.int("use_nodes") != 0
        || tex.int("flag") & 1 != 0
        || ["bright", "contrast", "saturation"]
            .iter()
            .any(|name| tex.float(name) != 1.)
    {
        return None;
    }
    let scale = tex.float("noisesize").recip();
    if !scale.is_finite() || scale <= 0. {
        return None;
    }
    match tex.int("type") {
        1 if tex.int("noisetype") == 0 && (0..=15).contains(&tex.int("noisedepth")) => {
            Some(Texture::Noise {
                scale,
                detail: tex.int("noisedepth") as u32,
                roughness: 0.5,
            })
        }
        12 if tex.int("vn_distm") == 0
            && tex.int("vn_coltype") == 0
            && tex.float("vn_w1") == 1.
            && ["vn_w2", "vn_w3", "vn_w4"]
                .iter()
                .all(|key| tex.float(key) == 0.) =>
        {
            Some(Texture::Voronoi { scale })
        }
        _ => None,
    }
}
