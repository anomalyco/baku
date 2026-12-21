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
pub(super) use modifier_geometry::mirror_axis_matrix;
use modifier_geometry::{bounds_size, fit_length_count, object_offset_matrix};

pub(super) fn decode(
    file: &Blend<'_>,
    owner: &Object,
    mesh: &ba_blend::mesh::Mesh,
    m: &ModifierSummary,
) -> Option<Modifier> {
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
            Modifier::Subsurf(Subsurf {
                levels: m.render_levels?,
                simple: m.simple,
            })
        }
        "ArrayModifierData"
            if matches!(v.int("fit_type"), 0..=2)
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
                    Mat4::from_cols_array_2d(&file.object_world(owner.old)?),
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
                let length = if v.int("fit_type") == 2 {
                    let curve = v.ptr("curve_ob");
                    let matrix = Mat4::from_cols_array_2d(&file.object_world(curve)?);
                    let scale = matrix
                        .transform_vector3(Vec3::splat(1. / 3f32.sqrt()))
                        .length();
                    ba_blend::curves::DeformPath::read(file, curve)?.length() * scale
                } else {
                    v.float("length")
                };
                fit_length_count(
                    length,
                    constant + relative * size,
                    object,
                    mesh.positions.len(),
                )?
            };
            Modifier::Array(Array {
                count,
                constant,
                relative,
                object,
                merge: (flags & 1 != 0).then(|| v.float("merge_dist")),
            })
        }
        "MirrorModifierData"
            if v.floats::<2>("uv_offset") == [0.; 2]
                && v.floats::<2>("uv_offset_copy") == [0.; 2]
                && flags & (6 | (7 << 8) | (1 << 14)) == 0 =>
        {
            let axes = m.axes?;
            let merge = (flags & 128 == 0).then(|| v.float("tolerance"));
            Modifier::Mirror(Mirror {
                axes,
                bisect: false,
                merge,
            })
        }
        "SolidifyModifierData"
            if v.int("mode") == 0
                && flags & !(7 | 32) == 0
                && v.string("defgrp_name").is_empty()
                && v.int("mat_ofs") == 0
                && v.int("mat_ofs_rim") == 0
                && v.float("offset_clamp") == 0. =>
        {
            Modifier::Solidify(Solidify {
                thickness: m.thickness?,
                offset: v.float("offset_fac"),
                rim: flags & 1 != 0,
            })
        }
        "BevelModifierData"
            if v.int("val_flags") == 0
                && v.int("profile_type") == 0
                && matches!(v.int("lim_flags"), 0 | 8 | 16)
                && (v.int("mat") < 0 || (v.int("lim_flags")==8 && v.int("affect_type")!=0))
                && v.int("miter_inner") == 0
                && matches!(v.int("miter_outer"),0 | 2) && v.int("vmesh_method")==0
                // DNA stores the harden bit in a signed short. It affects
                // the generated loop normals, not the selected edges.
                && (v.int("flags") as u16) & !(4 | (1 << 13) | (1 << 15)) == 0
                && (0.0..=1.0).contains(&v.float("profile"))
                && (1..=1000).contains(&m.segments?) =>
        {
            Modifier::Bevel(
                if v.field("affect_type").is_some() && v.int("affect_type") == 0 {
                    Bevel::vertices(m.width?, m.segments?)
                } else {
                    Bevel::edges(m.width?, m.segments?)
                },
            )
        }
        "DisplaceModifierData"
            if v.int("texmapping") == 0
                && v.int("space") == 0
                && v.string("defgrp_name").is_empty() =>
        {
            Modifier::Displace(Displace {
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
            })
        }
        _ => return None,
    })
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
        1 if tex.int("noisetype") == 0 && (0..=30).contains(&tex.int("noisedepth")) => {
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
