//! Blender 5.3 `MOD_displace.cc` evaluator for packed image textures and
//! vertex-group-masked normal/axis displacement.
use ba_data_abi::blend::{Blend, Value, mesh::Mesh};
use glam::Vec3;

const DIR_X: i64 = 0;
const DIR_Y: i64 = 1;
const DIR_Z: i64 = 2;
const DIR_NORMAL: i64 = 3;

const MAP_LOCAL: i64 = 0;
const MAP_UV: i64 = 3;

const INVERT_VGROUP: i64 = 1 << 0;

fn packed_image_bytes<'a>(image: Value<'a>) -> Option<&'a [u8]> {
    if let Some(pf) = image
        .list("packedfiles")
        .next()
        .and_then(|item| item.follow("packedfile"))
        .or_else(|| image.follow("packedfile"))
    {
        let size = usize::try_from(pf.int("size")).ok()?;
        let data = pf.data("data")?;
        return data.get(..size);
    }
    None
}

fn sample_image_intensity(img: &image::RgbaImage, mut u: f32, mut v: f32, extend: bool) -> f32 {
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return 0.0;
    }
    if extend {
        u = u.clamp(0.0, 1.0);
        v = v.clamp(0.0, 1.0);
    } else {
        u = u.rem_euclid(1.0);
        v = v.rem_euclid(1.0);
    }
    // Image buffer in `image` crate has row 0 at top; Blender UV v=0 is bottom.
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = ((1.0 - v) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let lum = |x: u32, y: u32| -> f32 {
        let p = img.get_pixel(x, y).0;
        let r = p[0] as f32 / 255.0;
        let g = p[1] as f32 / 255.0;
        let b = p[2] as f32 / 255.0;
        0.2126 * r + 0.7152 * g + 0.0722 * b
    };
    let c00 = lum(x0, y0);
    let c10 = lum(x1, y0);
    let c01 = lum(x0, y1);
    let c11 = lum(x1, y1);
    let c0 = c00 + (c10 - c00) * tx;
    let c1 = c01 + (c11 - c01) * tx;
    c0 + (c1 - c0) * ty
}

pub(super) fn apply(file: &Blend<'_>, old: u64, mesh: &Mesh) -> Option<Mesh> {
    let raw = file.get(old).filter(|v| v.ty() == "DisplaceModifierData")?;
    let direction = raw.int("direction");
    let texmapping = raw.int("texmapping");
    let space = raw.int("space");
    if !matches!(direction, DIR_X | DIR_Y | DIR_Z | DIR_NORMAL)
        || !matches!(texmapping, MAP_LOCAL | MAP_UV)
        || space != 0
    {
        return None;
    }
    let strength_orig = raw.float("strength");
    let midlevel = raw.float("midlevel");
    if !strength_orig.is_finite() || !midlevel.is_finite() {
        return None;
    }
    let verts_num = mesh.positions.len();
    if verts_num == 0 {
        return Some(mesh.clone());
    }

    let decoded_img = if raw.ptr("texture") != 0 {
        let tex = raw.follow("texture").filter(|v| v.ty() == "Tex")?;
        if tex.int("type") != 8 || tex.int("use_nodes") != 0 {
            return None;
        }
        let ima = tex.follow("ima").filter(|v| v.ty() == "Image")?;
        let bytes = packed_image_bytes(ima)?;
        let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .ok()?;
        reader.limits(image::Limits::no_limits());
        let img = reader.decode().ok()?.to_rgba8();
        let extend = tex.int("extend") == 1;
        let bright = tex.float("bright");
        let contrast = tex.float("contrast");
        Some((img, extend, bright, contrast))
    } else {
        None
    };

    let vert_uvs: Option<Vec<[f32; 2]>> = if texmapping == MAP_UV {
        let uv_name = raw.string("uvlayer_name");
        let layer = if uv_name.is_empty() {
            mesh.uv_maps.first()
        } else {
            mesh.uv_maps
                .iter()
                .find(|l| l.name == uv_name)
                .or_else(|| mesh.uv_maps.first())
        };
        let values: &[[f32; 2]] = match layer {
            Some(l) if l.values.len() == mesh.corner_verts.len() => &l.values,
            _ if mesh.uvs.len() == mesh.corner_verts.len() => &mesh.uvs,
            _ => return None,
        };
        let mut sum = vec![[0.0f32; 2]; verts_num];
        let mut cnt = vec![0u32; verts_num];
        for (&vi, &uv) in mesh.corner_verts.iter().zip(values) {
            let u = usize::try_from(vi).ok()?;
            if u < verts_num {
                sum[u][0] += uv[0];
                sum[u][1] += uv[1];
                cnt[u] += 1;
            }
        }
        for (s, &c) in sum.iter_mut().zip(&cnt) {
            if c > 1 {
                s[0] /= c as f32;
                s[1] /= c as f32;
            }
        }
        Some(sum)
    } else {
        None
    };

    let vert_normals: Option<Vec<[f32; 3]>> = if direction == DIR_NORMAL {
        if mesh.normals.len() == verts_num {
            Some(mesh.normals.clone())
        } else {
            let mut smooth = mesh.clone();
            smooth.sharp_face.clear();
            smooth.sharp_edge.clear();
            smooth.custom_normals = None;
            let lowered = super::geometry::lower(&smooth, vec![[1; 16]]).ok()?;
            if lowered.normals.len() != verts_num {
                return None;
            }
            Some(lowered.normals)
        }
    } else {
        None
    };

    let defgrp_name = raw.string("defgrp_name");
    let invert_vg = raw.int("flag") & INVERT_VGROUP != 0;
    let group_idx = if defgrp_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|g| g == defgrp_name)
            .and_then(|i| u32::try_from(i).ok())
    };
    let use_dvert = group_idx.is_some() && !mesh.weights.is_empty();

    let mut out = mesh.clone();
    out.normals.clear();
    out.custom_normals = None;

    for (i, pos_slot) in out.positions.iter_mut().enumerate() {
        let mut weight = 1.0f32;
        if use_dvert && let Some(g) = group_idx {
            let raw_w = out
                .weights
                .get(i)
                .and_then(|l| l.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                .unwrap_or(0.0);
            weight = if invert_vg { 1.0 - raw_w } else { raw_w };
            if weight == 0.0 {
                continue;
            }
        }
        let tin = if let Some((ref img, extend, bright, contrast)) = decoded_img {
            let (u, v) = if let Some(ref uvs) = vert_uvs {
                (uvs[i][0], uvs[i][1])
            } else {
                ((pos_slot[0] + 1.0) * 0.5, (pos_slot[1] + 1.0) * 0.5)
            };
            let raw_i = sample_image_intensity(img, u, v, extend);
            ((raw_i - 0.5) * contrast + 0.5) * bright
        } else {
            1.0
        };
        let mut delta = (tin - midlevel) * (strength_orig * weight);
        if !delta.is_finite() {
            delta = 0.0;
        }
        let dir = match direction {
            DIR_X => Vec3::X,
            DIR_Y => Vec3::Y,
            DIR_Z => Vec3::Z,
            _ => Vec3::from(vert_normals.as_ref()?[i]),
        };
        let next_p = Vec3::from(*pos_slot) + dir * delta;
        if !next_p.is_finite() {
            return None;
        }
        *pos_slot = next_p.to_array();
    }
    Some(out)
}
