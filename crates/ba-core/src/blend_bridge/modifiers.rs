//! Decode only the render settings represented by ba-geonodes-gpu.
//! Unsupported options abort this object's stack rather than applying a prefix.
use ba_data_abi::blend::{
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

#[derive(Clone, Debug)]
pub(super) struct Wave {
    pub flag: i64,
    pub startx: f32,
    pub starty: f32,
    pub height: f32,
    pub width: f32,
    pub narrow: f32,
    pub speed: f32,
    pub damp: f32,
    pub falloff: f32,
    pub timeoffs: f32,
    pub lifetime: f32,
    pub defgrp_name: String,
    pub objectcenter: u64,
}

pub(super) fn decode_wave(v: ba_data_abi::blend::Value<'_>) -> Option<Wave> {
    if v.ty() != "WaveModifierData" || v.ptr("texture") != 0 {
        return None;
    }
    let flag = v.int("flag");
    let values = [
        v.float("startx"),
        v.float("starty"),
        v.float("height"),
        v.float("width"),
        v.float("narrow"),
        v.float("speed"),
        v.float("damp"),
        v.float("falloff"),
        v.float("timeoffs"),
        v.float("lifetime"),
    ];
    if !values.iter().all(|value| value.is_finite()) {
        return None;
    }
    Some(Wave {
        flag,
        startx: values[0],
        starty: values[1],
        height: values[2],
        width: values[3],
        narrow: values[4],
        speed: values[5],
        damp: values[6],
        falloff: values[7],
        timeoffs: values[8],
        lifetime: values[9],
        defgrp_name: v.string("defgrp_name").to_owned(),
        objectcenter: v.ptr("objectcenter"),
    })
}

#[allow(dead_code)]
pub(super) fn decode(
    file: &Blend<'_>,
    owner: &Object,
    mesh: &ba_data_abi::blend::mesh::Mesh,
    m: &ModifierSummary,
) -> Option<Modifier> {
    decode_checked(file, owner, mesh, m).ok()
}

pub(super) fn decode_checked(
    file: &Blend<'_>,
    owner: &Object,
    mesh: &ba_data_abi::blend::mesh::Mesh,
    m: &ModifierSummary,
) -> Result<Modifier, String> {
    let Some(v) = file.get(m.old) else {
        return Err(format!("{} is unsupported", m.kind));
    };
    let ty = v.ty();
    let flags = if m.kind == "ARRAY" {
        v.int("flags")
    } else {
        v.int("flag")
    };
    match ty {
        "SubsurfModifierData" => {
            if !(matches!(v.int("subdivType"), 0 | 1)
                && v.int("flags") & (32 | 64 | 128) == 0
                && v.int("boundary_smooth") == 0)
            {
                return Err(
                    "SubsurfModifierData option (custom normals or boundary_smooth != ALL) is unsupported"
                        .to_string(),
                );
            }
            let mut levels = m.render_levels.ok_or_else(|| {
                "SubsurfModifierData render levels are missing".to_string()
            })?;
            if let Some(cap) = super::simplify_subdiv_cap(file) {
                levels = levels.min(cap);
            }
            Ok(Modifier::Subsurf(Subsurf {
                levels,
                simple: m.simple,
            }))
        }
        "ArrayModifierData" => {
            if !(matches!(v.int("fit_type"), 0..=2)
                && v.ptr("start_cap") == 0
                && v.ptr("end_cap") == 0
                && v.floats::<2>("uv_offset") == [0.; 2]
                && flags & 2 == 0
                && v.int("offset_type") & !7 == 0)
            {
                return Err(
                    "ArrayModifierData option (caps, uv_offset, merge_first_last, or non-leading fit) is unsupported"
                        .to_string(),
                );
            }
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
                let owner_world = file.object_world(owner.old).ok_or_else(|| {
                    "ArrayModifierData owner transform is unavailable".to_string()
                })?;
                let offset_world = file.object_world(offset_ptr).ok_or_else(|| {
                    "ArrayModifierData offset object transform is unavailable".to_string()
                })?;
                object_offset_matrix(
                    Mat4::from_cols_array_2d(&owner_world),
                    Mat4::from_cols_array_2d(&offset_world),
                )
                .ok_or_else(|| "ArrayModifierData offset transform is unsupported".to_string())?
            } else {
                Mat4::IDENTITY
            };
            let fit_type = v.int("fit_type");
            let count = if fit_type == 0 {
                m.count.ok_or_else(|| "ArrayModifierData count is missing".to_string())?
            } else {
                let size = bounds_size(mesh)
                    .ok_or_else(|| "ArrayModifierData fit bounds are unsupported".to_string())?;
                let length = if fit_type == 2 {
                    let curve = v.ptr("curve_ob");
                    let matrix = Mat4::from_cols_array_2d(&file.object_world(curve).ok_or_else(
                        || "ArrayModifierData curve transform is unavailable".to_string(),
                    )?);
                    let scale = matrix
                        .transform_vector3(Vec3::splat(1. / 3f32.sqrt()))
                        .length();
                    ba_data_abi::blend::curves::DeformPath::read(file, curve)
                        .ok_or_else(|| {
                            "ArrayModifierData fit curve is unsupported".to_string()
                        })?
                        .length()
                        * scale
                } else {
                    v.float("length")
                };
                fit_length_count(
                    length,
                    constant + relative * size,
                    object,
                    mesh.positions.len(),
                )
                .ok_or_else(|| "ArrayModifierData fit length is unsupported".to_string())?
            };
            Ok(Modifier::Array(Array {
                count,
                constant,
                relative,
                object,
                merge: (flags & 1 != 0).then(|| v.float("merge_dist")),
            }))
        }
        "MirrorModifierData" => {
            if !(v.floats::<2>("uv_offset") == [0.; 2]
                && v.floats::<2>("uv_offset_copy") == [0.; 2]
                && flags & (6 | (7 << 8) | (1 << 14)) == 0)
            {
                return Err(
                    "MirrorModifierData option (bisect or uv_offset) is unsupported".to_string(),
                );
            }
            let axes = m
                .axes
                .ok_or_else(|| "MirrorModifierData axes are missing".to_string())?;
            let merge = (flags & 128 == 0).then(|| v.float("tolerance"));
            Ok(Modifier::Mirror(Mirror {
                axes,
                bisect: false,
                merge,
            }))
        }
        "SolidifyModifierData" => {
            if !(v.int("mode") == 0
                && flags & !(7 | 32) == 0
                && v.string("defgrp_name").is_empty()
                && v.int("mat_ofs") == 0
                && v.int("mat_ofs_rim") == 0
                && v.float("offset_clamp") == 0.)
            {
                return Err(
                    "SolidifyModifierData option (complex mode, vertex group, material offset, or clamp) is unsupported"
                        .to_string(),
                );
            }
            let thickness = m
                .thickness
                .ok_or_else(|| "SolidifyModifierData thickness is missing".to_string())?;
            Ok(Modifier::Solidify(Solidify {
                thickness,
                offset: v.float("offset_fac"),
                rim: flags & 1 != 0,
            }))
        }
        "BevelModifierData" => {
            if !(v.int("val_flags") == 0
                && v.int("profile_type") == 0
                && matches!(v.int("lim_flags"), 0 | 8 | 16)
                && (v.int("mat") < 0 || (v.int("lim_flags") == 8 && v.int("affect_type") != 0))
                && v.int("miter_inner") == 0
                && matches!(v.int("miter_outer"), 0 | 2)
                && v.int("vmesh_method") == 0
                // DNA stores the harden bit in a signed short. It affects
                // the generated loop normals, not the selected edges.
                && (v.int("flags") as u16) & !(4 | (1 << 13) | (1 << 15)) == 0
                && (0.0..=1.0).contains(&v.float("profile"))
                && matches!(m.segments, Some(1..=1000)))
            {
                return Err("BevelModifierData option is unsupported".to_string());
            }
            let width = m
                .width
                .ok_or_else(|| "BevelModifierData width is missing".to_string())?;
            let segments = m
                .segments
                .ok_or_else(|| "BevelModifierData segments are missing".to_string())?;
            Ok(Modifier::Bevel(
                if v.field("affect_type").is_some() && v.int("affect_type") == 0 {
                    Bevel::vertices(width, segments)
                } else {
                    Bevel::edges(width, segments)
                },
            ))
        }
        "DisplaceModifierData" => {
            if !(v.int("texmapping") == 0
                && v.int("space") == 0
                && v.string("defgrp_name").is_empty())
            {
                return Err("DisplaceModifierData option is unsupported".to_string());
            }
            let direction = match v.int("direction") {
                0 => Direction::X,
                1 => Direction::Y,
                2 => Direction::Z,
                3 => Direction::Normal,
                _ => return Err("DisplaceModifierData option is unsupported".to_string()),
            };
            let texture = if v.ptr("texture") == 0 {
                Texture::Height {
                    size: [1, 1],
                    pixels: vec![1.],
                }
            } else {
                let raw = v.follow("texture").ok_or_else(|| {
                    "DisplaceModifierData texture is unavailable".to_string()
                })?;
                texture(raw)
                    .ok_or_else(|| "DisplaceModifierData option is unsupported".to_string())?
            };
            Ok(Modifier::Displace(Displace {
                direction,
                texture,
                strength: v.float("strength"),
                midlevel: v.float("midlevel"),
            }))
        }
        _ => Err(format!("{ty} is unsupported")),
    }
}

// Only local-space procedural inputs with a matching scalar field are
// representable. Image maps require a separate sampling and UV domain.
fn texture(tex: ba_data_abi::blend::Value<'_>) -> Option<Texture> {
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
