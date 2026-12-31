//! Particle PATH hair systems are separate Cycles Hair geometries. The emitter
//! mesh keeps its evaluated modifier stack; each hair system is attached to
//! the emitter entity by asset.
#![allow(clippy::needless_range_loop)]
use super::geometry::color_bytes;
use crate::blend_bridge::{ObjectType, key};
use anyhow::Result;
use ba_data_abi::blend::{Blend, mesh::MeshDomain};
use ba_data_abi::scene_graph::{Id, MaterialGraph, Scene, wire};
use std::path::Path;

fn srgb_to_linear(byte: u8) -> f32 {
    let v = f32::from(byte) / 255.;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn color_byte(value: f32, lut: &[f32; 256]) -> Option<u8> {
    let mut lo = 0usize;
    let mut hi = 255usize;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if lut[mid] < value {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let mut best = lo;
    if lo > 0 && (lut[lo - 1] - value).abs() < (lut[lo] - value).abs() {
        best = lo - 1;
    }
    ((lut[best] - value).abs() < 1e-6).then_some(best as u8)
}

fn cycles_srgb_to_linear(c: f32) -> f32 {
    if c < 0.04045 {
        if c < 0.0 { 0.0 } else { c * (1.0 / 12.92) }
    } else {
        ((c + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

struct HairMtexSlot {
    img: image::RgbaImage,
    extend: bool,
    bright: f32,
    contrast: f32,
    uv_layer: Option<usize>,
    mapto: i64,
    def_var: f32,
    blendtype: i64,
    dens_fac: f32,
    len_fac: f32,
}

fn tex_value_blend(def: f32, out: f32, tex: f32, fac: f32, blend: i64) -> f32 {
    let mut fac = fac.abs().clamp(0.0, 1.0);
    match blend {
        0 => tex * fac + out * (1.0 - fac),
        1 => out + (tex * fac),
        2 => out - (tex * fac),
        3 => (1.0 - fac + tex * fac) * out,
        4 => {
            let t = 1.0 - (1.0 - tex) * (1.0 - out);
            t * fac + out * (1.0 - fac)
        }
        _ => {
            let _ = def;
            fac = fac.clamp(0.0, 1.0);
            tex * fac + out * (1.0 - fac)
        }
    }
}

fn load_mtex_image(ima: ba_data_abi::blend::Value<'_>, dir: &Path) -> Option<image::RgbaImage> {
    if let Some(pf) = ima
        .list("packedfiles")
        .next()
        .and_then(|item| item.follow("packedfile"))
        .or_else(|| ima.follow("packedfile"))
        && let Ok(size) = usize::try_from(pf.int("size"))
        && let Some(bytes) = pf.data("data").and_then(|d| d.get(..size))
        && let Ok(img) = image::load_from_memory(bytes)
    {
        return Some(img.to_rgba8());
    }
    let raw = if ima.field("filepath").is_some() {
        ima.string("filepath")
    } else {
        ima.string("name")
    };
    if raw.is_empty() {
        return None;
    }
    let path = if let Some(rel) = raw.strip_prefix("//") {
        dir.join(rel)
    } else {
        let p = Path::new(&raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            dir.join(p)
        }
    };
    image::open(path).ok().map(|i| i.to_rgba8())
}

fn build_hair_mtex(
    part: ba_data_abi::blend::Value<'_>,
    mesh: &ba_data_abi::blend::mesh::Mesh,
    dir: &Path,
) -> Vec<HairMtexSlot> {
    let mut slots = Vec::new();
    for m_idx in 0..18 {
        let Some(sf) = part.field("mtex").and_then(|f| f.at(m_idx)) else {
            break;
        };
        let ptr = sf.ptr("");
        if ptr == 0 {
            continue;
        }
        let Some(mtex) = part.get(ptr).filter(|v| v.ty() == "MTex") else {
            continue;
        };
        if mtex.ptr("tex") == 0 {
            continue;
        }
        let mapto = mtex.int("mapto");
        if mapto & ((1 << 2) | (1 << 4)) == 0 {
            continue;
        }
        let Some(tex) = mtex.follow("tex").filter(|v| v.ty() == "Tex") else {
            continue;
        };
        if tex.int("type") != 8 || tex.int("use_nodes") != 0 {
            continue;
        }
        let Some(ima) = tex.follow("ima").filter(|v| v.ty() == "Image") else {
            continue;
        };
        let Some(img) = load_mtex_image(ima, dir) else {
            continue;
        };
        let uvname = mtex.string("uvname");
        let uv_layer = if uvname.is_empty() {
            (!mesh.uv_maps.is_empty()).then_some(0)
        } else {
            mesh.uv_maps
                .iter()
                .position(|l| l.name == uvname)
                .or_else(|| (!mesh.uv_maps.is_empty()).then_some(0))
        };
        slots.push(HairMtexSlot {
            img,
            extend: tex.int("extend") == 1,
            bright: tex.float("bright"),
            contrast: tex.float("contrast"),
            uv_layer,
            mapto,
            def_var: mtex.float("def_var"),
            blendtype: mtex.int("blendtype"),
            dens_fac: mtex.float("padensfac"),
            len_fac: mtex.float("lengthfac"),
        });
    }
    slots
}

fn sample_hair_mtex(
    slots: &[HairMtexSlot],
    mesh: &ba_data_abi::blend::mesh::Mesh,
    face: usize,
    fuv: &[f32; 4],
) -> (f32, f32) {
    let mut exist = 1.0f32;
    let mut length = 1.0f32;
    let start = mesh.face_offsets.get(face).copied().unwrap_or(0) as usize;
    let end = mesh.face_offsets.get(face + 1).copied().unwrap_or(0) as usize;
    let n = (end.saturating_sub(start)).min(4);
    for slot in slots {
        let uvs: &[[f32; 2]] = match slot.uv_layer.and_then(|idx| mesh.uv_maps.get(idx)) {
            Some(l) if l.values.len() >= end => &l.values,
            _ if mesh.uvs.len() >= end => &mesh.uvs,
            _ => continue,
        };
        let (mut u, mut v) = (0.0f32, 0.0f32);
        for k in 0..n {
            u += fuv[k] * uvs[start + k][0];
            v += fuv[k] * uvs[start + k][1];
        }
        let (w, h) = (slot.img.width(), slot.img.height());
        if w == 0 || h == 0 {
            continue;
        }
        let su = if slot.extend {
            u.clamp(0.0, 1.0)
        } else {
            u.rem_euclid(1.0)
        };
        let sv = if slot.extend {
            v.clamp(0.0, 1.0)
        } else {
            v.rem_euclid(1.0)
        };
        let fx = (su * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let fy = ((1.0 - sv) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (fx.floor() as u32, fy.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let lum = |x: u32, y: u32| -> f32 {
            let p = slot.img.get_pixel(x, y).0;
            (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0
        };
        let c0 = lum(x0, y0) + (lum(x1, y0) - lum(x0, y0)) * tx;
        let c1 = lum(x0, y1) + (lum(x1, y1) - lum(x0, y1)) * tx;
        let raw_i = c0 + (c1 - c0) * ty;
        let val = (((raw_i - 0.5) * slot.contrast + 0.5) * slot.bright).clamp(0.0, 1.0);
        if slot.mapto & (1 << 2) != 0 {
            exist = tex_value_blend(slot.def_var, exist, val, slot.dens_fac, slot.blendtype);
        }
        if slot.mapto & (1 << 4) != 0 {
            length = tex_value_blend(slot.def_var, length, val, slot.len_fac, slot.blendtype);
        }
    }
    (exist.clamp(0.0, 1.0), length.max(0.0))
}

#[inline]
fn corner_indices(
    mesh: &ba_data_abi::blend::mesh::Mesh,
    face: usize,
    explicit: Option<[u32; 4]>,
) -> [u32; 4] {
    if let Some(cs) = explicit
        && cs[0] != u32::MAX
    {
        return cs;
    }
    let start = mesh.face_offsets.get(face).copied().unwrap_or(0).max(0) as usize;
    let end = mesh
        .face_offsets
        .get(face + 1)
        .copied()
        .unwrap_or(0)
        .max(0) as usize;
    let n = end.saturating_sub(start).min(4);
    let mut out = [u32::MAX; 4];
    for k in 0..n {
        if let Ok(c) = u32::try_from(start + k) {
            out[k] = c;
        }
    }
    out
}

/// Stage a native Cycles `Hair` (`BAPHAR01`) asset attached to `entity`.
/// `positions` are in the emitter's object space.
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_curves_asset(
    file: &Blend<'_>,
    scene: &mut Scene,
    entity: Id,
    material: Id,
    owner: &ba_data_abi::blend::scene::Object,
    shape: u8,
    mesh: &ba_data_abi::blend::mesh::Mesh,
    rest_mesh: &ba_data_abi::blend::mesh::Mesh,
    positions: &[[f32; 3]],
    radii: &[f32],
    offsets: &[u32],
    emission: &[(usize, [f32; 4])],
    emission_corners: &[[u32; 4]],
) {
    let curves = offsets.len().saturating_sub(1);
    let keys = positions.len();
    if curves == 0 || keys > i32::MAX as usize || curves > keys / 2 || radii.len() != keys {
        return;
    }
    scene
        .materials
        .entry(material)
        .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
    let colors: Vec<_> = mesh
        .colors
        .iter()
        .filter(|c| c.domain == MeshDomain::Corner && c.values.len() >= mesh.corner_verts.len())
        .collect();
    let has_active_uv = !mesh.uvs.is_empty() && mesh.uvs.len() >= mesh.corner_verts.len();
    let uv_layers: Vec<_> = mesh
        .uv_maps
        .iter()
        .filter(|l| {
            l.domain == MeshDomain::Corner
                && l.values.len() >= mesh.corner_verts.len()
                && !l.name.is_empty()
        })
        .collect();
    let color_bytes_len: usize = colors
        .iter()
        .map(|a| 4 + a.name.len() + curves * 16)
        .sum();
    let uv_bytes_len: usize = 4
        + if has_active_uv { curves * 8 } else { 0 }
        + 4
        + uv_layers
            .iter()
            .map(|l| 4 + l.name.len() + curves * 8)
            .sum::<usize>();
    let capacity = 8
        + 32
        + 4
        + 8
        + keys * 16
        + (curves + 1) * 4
        + 4
        + color_bytes_len
        + curves * 12
        + uv_bytes_len;
    let mut data = Vec::with_capacity(capacity);
    data.extend_from_slice(b"BAPHAR01");
    data.extend_from_slice(&entity);
    data.extend_from_slice(&material);
    let vis_byte = 0x80u8 | ((crate::blend_bridge::visibility(owner) as u8) & 0x3f);
    data.extend_from_slice(&[shape, vis_byte, 0, 0]);
    data.extend_from_slice(&(curves as u32).to_le_bytes());
    data.extend_from_slice(&(keys as u32).to_le_bytes());
    for (p, r) in positions.iter().zip(radii) {
        for v in [p[0], p[1], p[2], *r] {
            data.extend_from_slice(&color_bytes(v));
        }
    }
    for &off in offsets {
        data.extend_from_slice(&off.to_le_bytes());
    }
    data.extend_from_slice(&(colors.len() as u32).to_le_bytes());
    if !colors.is_empty() {
        let lut: [f32; 256] = std::array::from_fn(|i| srgb_to_linear(i as u8));
        for attr in colors {
            data.extend_from_slice(&(attr.name.len() as u32).to_le_bytes());
            data.extend_from_slice(attr.name.as_bytes());
            for (ci, &(face, fuv)) in emission.iter().enumerate() {
                let cs = corner_indices(mesh, face, emission_corners.get(ci).copied());
                let mut rgba = [1f32; 4];
                for j in 0..3 {
                    let mut acc = 0f32;
                    for k in 0..4 {
                        if cs[k] == u32::MAX {
                            continue;
                        }
                        if let Some(cv) = attr.values.get(cs[k] as usize) {
                            let c = cv[j];
                            let byte = color_byte(c, &lut)
                                .unwrap_or_else(|| (c.clamp(0., 1.) * 255.) as u8);
                            acc += fuv[k] * f32::from(byte);
                        }
                    }
                    let byte = (acc as i32).clamp(0, 255) as u8;
                    rgba[j] = cycles_srgb_to_linear(f32::from(byte) / 255.);
                }
                for v in rgba {
                    data.extend_from_slice(&color_bytes(v));
                }
            }
        }
    }
    // Hair generated coordinates follow Cycles' mesh_texture_space on the rest cage.
    let (loc, size) = match file.get(owner.data) {
        Some(id) => {
            let loc = if id.field("texspace_location").is_some() {
                id.floats::<3>("texspace_location")
            } else {
                id.floats::<3>("loc")
            };
            let size = if id.field("texspace_size").is_some() {
                id.floats::<3>("texspace_size")
            } else {
                id.floats::<3>("size")
            };
            (loc, size)
        }
        None => ([0.; 3], [1.; 3]),
    };
    let inv = size.map(|s| if s != 0. && s.is_finite() { 0.5 / s } else { 0. });
    let gloc = std::array::from_fn::<f32, 3, _>(|i| loc[i] * inv[i] - 0.5);
    let same_rest = rest_mesh.face_offsets == mesh.face_offsets
        && rest_mesh.corner_verts.len() == mesh.corner_verts.len();
    for curve in 0..curves {
        let (face, fuv) = emission.get(curve).copied().unwrap_or((0, [0.; 4]));
        let cs = corner_indices(mesh, face, emission_corners.get(curve).copied());
        let co = if same_rest && cs[0] != u32::MAX {
            let mut p = [0.0f32; 3];
            for k in 0..4 {
                if cs[k] == u32::MAX {
                    continue;
                }
                if let Some(&vi) = rest_mesh.corner_verts.get(cs[k] as usize)
                    && let Some(rp) = rest_mesh.positions.get(vi as usize)
                {
                    p[0] += fuv[k] * rp[0];
                    p[1] += fuv[k] * rp[1];
                    p[2] += fuv[k] * rp[2];
                }
            }
            p
        } else {
            positions[offsets[curve] as usize]
        };
        for i in 0..3 {
            let g = co[i] * inv[i] - gloc[i];
            data.extend_from_slice(&color_bytes(if g.is_finite() { g } else { 0.0 }));
        }
    }
    let interp_uv =
        |uv_values: &[[f32; 2]], ci: usize, face: usize, fuv: &[f32; 4]| -> [f32; 2] {
            let cs = corner_indices(mesh, face, emission_corners.get(ci).copied());
            let mut uv = [0.0f32; 2];
            for k in 0..4 {
                if cs[k] == u32::MAX {
                    continue;
                }
                if let Some(&cuv) = uv_values.get(cs[k] as usize) {
                    uv[0] += fuv[k] * cuv[0];
                    uv[1] += fuv[k] * cuv[1];
                }
            }
            uv
        };
    data.extend_from_slice(&u32::from(has_active_uv).to_le_bytes());
    if has_active_uv {
        for (ci, &(face, fuv)) in emission.iter().enumerate() {
            let [u, v] = interp_uv(&mesh.uvs, ci, face, &fuv);
            data.extend_from_slice(&color_bytes(u));
            data.extend_from_slice(&color_bytes(v));
        }
    }
    data.extend_from_slice(&(uv_layers.len() as u32).to_le_bytes());
    for layer in uv_layers {
        data.extend_from_slice(&(layer.name.len() as u32).to_le_bytes());
        data.extend_from_slice(layer.name.as_bytes());
        for (ci, &(face, fuv)) in emission.iter().enumerate() {
            let [u, v] = interp_uv(&layer.values, ci, face, &fuv);
            data.extend_from_slice(&color_bytes(u));
            data.extend_from_slice(&color_bytes(v));
        }
    }
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    scene
        .assets
        .0
        .entry(hash[..16].try_into().unwrap())
        .or_insert(data);
}

/// Stage a native Cycles `PointCloud` (`BAPCLD01`) asset for `HALO` particles.
/// `points` are `(x, y, z, radius)` in world space (`flags = 1`).
pub(super) fn stage_pointcloud_asset(
    scene: &mut Scene,
    entity: Id,
    material: Id,
    owner: &ba_data_abi::blend::scene::Object,
    points: &[[f32; 4]],
) {
    if points.is_empty() || points.len() > i32::MAX as usize {
        return;
    }
    scene
        .materials
        .entry(material)
        .or_insert_with(|| MaterialGraph::principled([0.8; 3]));
    let mut data = Vec::with_capacity(8 + 32 + 4 + 4 + points.len() * 16);
    data.extend_from_slice(b"BAPCLD01");
    data.extend_from_slice(&entity);
    data.extend_from_slice(&material);
    let vis_byte = 0x80u8 | ((crate::blend_bridge::visibility(owner) as u8) & 0x3f);
    // flags bit 0 = world-space coordinates (identity object transform).
    data.extend_from_slice(&[vis_byte, 1, 0, 0]);
    data.extend_from_slice(&(points.len() as u32).to_le_bytes());
    for p in points {
        for &v in p {
            data.extend_from_slice(&color_bytes(v));
        }
    }
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    scene
        .assets
        .0
        .entry(hash[..16].try_into().unwrap())
        .or_insert(data);
}

#[allow(clippy::too_many_arguments)]
pub(in crate::blend_bridge) fn stage(
    file: &Blend<'_>,
    dir: &Path,
    scene: &mut Scene,
    objects: &[ba_data_abi::blend::scene::Object],
    namespace: ba_data_abi::scene_graph::Id,
    frame: f32,
    remaining: &mut usize,
    nodes: &super::nodes_mesh::NodesContext,
) -> Result<()> {
    if file.evaluation() != ba_data_abi::blend::scene::InstanceMode::Render {
        return Ok(());
    }
    let render = file
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .or_else(|| file.ids("SC").next())
        .and_then(|sc| sc.field("r"));
    let (use_simplify, simplify_child) = match render {
        Some(r) => (
            r.int("mode") & (1 << 24) != 0,
            if r.field("simplify_particles_render").is_some() {
                r.float("simplify_particles_render")
            } else {
                0.
            },
        ),
        None => (false, 0.),
    };
    let shape = super::super::surface::hair_shape::shape(file);
    let mut rest_meshes = std::collections::HashMap::new();
    for o in objects {
        if o.ty != ObjectType::Mesh || o.hide_render {
            continue;
        }
        let entity = key(namespace, b"OB", o.old);
        if !scene.entities.contains_key(&entity) {
            continue;
        }
        let Some(data) = file.get(o.data) else {
            continue;
        };
        if data.ty() != "Mesh" {
            continue;
        }
        for m in o.modifiers.iter().filter(|m| m.show_render) {
            if m.kind != "PARTICLE_SYSTEM" {
                continue;
            }
            let Some(raw) = file.get(m.old) else { continue };
            let Some(part) = raw.follow("psys").and_then(|s| s.follow("part")) else {
                continue;
            };
            if part.ty() != "ParticleSettings" || part.int("type") != 2 || part.int("ren_as") != 6 {
                continue;
            }
            let rest_entry = rest_meshes
                .entry(o.data)
                .or_insert_with(|| file.mesh(o.data).ok());
            let Some(rest_mesh) = rest_entry.as_ref() else {
                continue;
            };
            // Keep the true rest mesh for orco/child distribution while applying
            // shape keys to the deformed source mesh.
            let shaped_mesh = if data.ptr("key") != 0
                && !nodes.skins.contains_key(&o.old)
                && let Ok(pos) = crate::blend_bridge::shapes::positions(file, rest_mesh, frame)
            {
                let mut m_src = rest_mesh.clone();
                m_src.positions = pos;
                m_src.normals.clear();
                m_src.custom_normals = None;
                Some(m_src)
            } else {
                None
            };
            let source_mesh = shaped_mesh.as_ref().unwrap_or(rest_mesh);
            let use_mod_stack = part.int("use_modifier_stack") != 0;
            let Ok((emit_mesh, deformed_only)) = super::hair_emitter_pair(
                file,
                source_mesh,
                o,
                m.old,
                use_mod_stack,
                remaining,
                nodes,
            ) else {
                continue;
            };
            let mesh = &emit_mesh;
            let mtex_slots = build_hair_mtex(part, mesh, dir);
            let ow = nodes
                .worlds
                .get(&o.old)
                .copied()
                .unwrap_or_else(|| glam::Mat4::from_cols_array_2d(&o.matrix_world));
            let obmat_rot = [
                ow.x_axis.truncate().to_array(),
                ow.y_axis.truncate().to_array(),
                ow.z_axis.truncate().to_array(),
            ];
            let ow_inv = ow.inverse();
            let obmat_inv = (ow_inv.is_finite() && ow.determinant() != 0.0)
                .then(|| ow_inv.to_cols_array_2d());
            let sampler_fn =
                |face: usize, fuv: &[f32; 4]| sample_hair_mtex(&mtex_slots, mesh, face, fuv);
            let sampler_opt: Option<ba_data_abi::blend::hair::HairTexSampler<'_>> =
                (!mtex_slots.is_empty()).then_some(&sampler_fn);
            let Some(strands) = ba_data_abi::blend::hair::particle_strands_with_options(
                raw,
                mesh,
                rest_mesh,
                deformed_only,
                ba_data_abi::blend::hair::HairEvalOptions {
                    simplify_child,
                    use_simplify,
                    use_render_params: true,
                    obmat_rot: &obmat_rot,
                    obmat_inv: obmat_inv.as_ref(),
                    frame: Some(frame),
                    tex_sampler: sampler_opt,
                    for_dupli: false,
                },
            ) else {
                continue;
            };
            let slot = if o.material_slots.is_empty() {
                0
            } else {
                strands.material_slot.min(o.material_slots.len() - 1)
            };
            let mat_old = o.material_slots.get(slot).map_or(0, |s| s.material);
            let material = key(namespace, b"MA", mat_old);
            stage_curves_asset(
                file,
                scene,
                entity,
                material,
                o,
                shape,
                mesh,
                rest_mesh,
                &strands.positions,
                &strands.radii,
                &strands.offsets,
                &strands.emission,
                &strands.emission_corners,
            );
        }
    }
    Ok(())
}
