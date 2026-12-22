//! Particle PATH hair systems are separate Cycles Hair geometries. The emitter
//! mesh keeps its evaluated modifier stack; each hair system is attached to
//! the emitter entity by asset.
#![allow(clippy::needless_range_loop)]
use super::geometry::color_bytes;
use crate::blend_bridge::{ObjectType, key};
use anyhow::Result;
use ba_blend::{Blend, mesh::MeshDomain};
use ba_scene_graph::{Scene, wire};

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

fn build_hair_mtex(
    part: ba_blend::Value<'_>,
    mesh: &ba_blend::mesh::Mesh,
) -> Option<Vec<HairMtexSlot>> {
    let mut slots = Vec::new();
    for m_idx in 0..18 {
        let Some(sf) = part.field("mtex").and_then(|f| f.at(m_idx)) else {
            break;
        };
        let ptr = sf.ptr("");
        if ptr == 0 {
            continue;
        }
        let mtex = part.get(ptr).filter(|v| v.ty() == "MTex")?;
        if mtex.ptr("tex") == 0 {
            continue;
        }
        let mapto = mtex.int("mapto");
        if mapto == 0 {
            continue;
        }
        let tex = mtex.follow("tex").filter(|v| v.ty() == "Tex")?;
        if tex.int("type") != 8 || tex.int("use_nodes") != 0 {
            return None;
        }
        let ima = tex.follow("ima").filter(|v| v.ty() == "Image")?;
        let pf = ima
            .list("packedfiles")
            .next()
            .and_then(|item| item.follow("packedfile"))
            .or_else(|| ima.follow("packedfile"))?;
        let size = usize::try_from(pf.int("size")).ok()?;
        let bytes = pf.data("data")?.get(..size)?;
        let img = image::load_from_memory(bytes).ok()?.to_rgba8();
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
    Some(slots)
}

fn sample_hair_mtex(
    slots: &[HairMtexSlot],
    mesh: &ba_blend::mesh::Mesh,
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

pub(in crate::blend_bridge) fn stage(
    file: &Blend<'_>,
    scene: &mut Scene,
    objects: &[ba_blend::scene::Object],
    namespace: ba_scene_graph::Id,
    frame: f32,
    remaining: &mut usize,
    nodes: &super::nodes_mesh::NodesContext,
) -> Result<()> {
    if file.evaluation() != ba_blend::scene::InstanceMode::Render {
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
    let mut meshes = std::collections::HashMap::new();
    for o in objects {
        if o.ty != ObjectType::Mesh {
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
            let rest_entry = match meshes.entry(o.data) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let loaded = file.mesh(o.data).ok().and_then(|mut m_src| {
                        crate::blend_bridge::legacy::restore(file, &mut m_src).ok()?;
                        if data.ptr("key") != 0
                            && !nodes.skins.contains_key(&o.old)
                            && let Ok(pos) =
                                crate::blend_bridge::shapes::positions(file, &m_src, frame)
                        {
                            m_src.positions = pos;
                            m_src.normals.clear();
                            m_src.custom_normals = None;
                        }
                        Some(m_src)
                    });
                    e.insert(loaded)
                }
            };
            let Some(rest_mesh) = rest_entry.as_ref() else {
                continue;
            };
            let use_mod_stack = part.int("use_modifier_stack") != 0;
            let Ok((emit_mesh, deformed_only)) = super::hair_emitter_pair(
                file,
                rest_mesh,
                o,
                m.old,
                use_mod_stack,
                remaining,
                nodes,
            ) else {
                continue;
            };
            let mesh = &emit_mesh;
            let Some(mtex_slots) = build_hair_mtex(part, mesh) else {
                continue;
            };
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
            let sampler_fn =
                |face: usize, fuv: &[f32; 4]| sample_hair_mtex(&mtex_slots, mesh, face, fuv);
            let sampler_opt: Option<ba_blend::hair::HairTexSampler<'_>> =
                (!mtex_slots.is_empty()).then_some(&sampler_fn);
            let Some(strands) = ba_blend::hair::particle_strands_with_sampler(
                raw,
                mesh,
                rest_mesh,
                deformed_only,
                simplify_child,
                use_simplify,
                &obmat_rot,
                sampler_opt,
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
            if !scene.materials.contains_key(&material) {
                continue;
            }
            let curves = strands.offsets.len().saturating_sub(1);
            let keys = strands.positions.len();
            if curves == 0 || keys > i32::MAX as usize || curves > keys / 2 {
                continue;
            }
            let mut data = b"BAPHAR01".to_vec();
            data.extend(entity);
            data.extend(material);
            data.extend([shape, 0, 0, 0]);
            data.extend((curves as u32).to_le_bytes());
            data.extend((keys as u32).to_le_bytes());
            for (p, r) in strands.positions.iter().zip(&strands.radii) {
                for v in [p[0], p[1], p[2], *r] {
                    data.extend(color_bytes(v));
                }
            }
            for &off in &strands.offsets {
                data.extend(off.to_le_bytes());
            }
            let lut: [f32; 256] = std::array::from_fn(|i| srgb_to_linear(i as u8));
            let colors: Vec<_> = mesh
                .colors
                .iter()
                .filter(|c| {
                    c.domain == MeshDomain::Corner && c.values.len() >= mesh.corner_verts.len()
                })
                .collect();
            data.extend((colors.len() as u32).to_le_bytes());
            for attr in colors {
                data.extend((attr.name.len() as u32).to_le_bytes());
                data.extend(attr.name.as_bytes());
                for &(face, fuv) in &strands.emission {
                    let start = mesh.face_offsets[face] as usize;
                    let n = (mesh.face_offsets[face + 1] - mesh.face_offsets[face]) as usize;
                    let mut rgba = [1f32; 4];
                    for j in 0..3 {
                        let mut acc = 0f32;
                        for k in 0..n.min(4) {
                            let c = attr.values[start + k][j];
                            let byte = color_byte(c, &lut)
                                .unwrap_or_else(|| (c.clamp(0., 1.) * 255.) as u8);
                            acc += fuv[k] * f32::from(byte);
                        }
                        let byte = (acc as i32).clamp(0, 255) as u8;
                        rgba[j] = cycles_srgb_to_linear(f32::from(byte) / 255.);
                    }
                    for v in rgba {
                        data.extend(color_bytes(v));
                    }
                }
            }
            // Hair generated coordinates follow Cycles' mesh_texture_space on the rest cage.
            let id = file.get(o.data).unwrap();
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
            let inv = size.map(|s| if s != 0. { 0.5 / s } else { s });
            let gloc = std::array::from_fn::<f32, 3, _>(|i| loc[i] * inv[i] - 0.5);
            let same_rest = rest_mesh.face_offsets == mesh.face_offsets
                && rest_mesh.corner_verts.len() == mesh.corner_verts.len();
            for curve in 0..curves {
                let (face, fuv) = strands.emission[curve];
                let co = if same_rest && let Some(verts) = rest_mesh.face_verts(face) {
                    let mut p = [0.0f32; 3];
                    for (k, &vi) in verts.iter().take(4).enumerate() {
                        if let Some(rp) = rest_mesh.positions.get(vi as usize) {
                            p[0] += fuv[k] * rp[0];
                            p[1] += fuv[k] * rp[1];
                            p[2] += fuv[k] * rp[2];
                        }
                    }
                    p
                } else {
                    strands.positions[strands.offsets[curve] as usize]
                };
                for i in 0..3 {
                    data.extend(color_bytes(co[i] * inv[i] - gloc[i]));
                }
            }
            let interp_uv = |uv_values: &[[f32; 2]], face: usize, fuv: &[f32; 4]| -> [f32; 2] {
                let start = mesh.face_offsets.get(face).copied().unwrap_or(0) as usize;
                let end = mesh.face_offsets.get(face + 1).copied().unwrap_or(0) as usize;
                let n = end.saturating_sub(start).min(4);
                let mut uv = [0.0f32; 2];
                for k in 0..n {
                    if let Some(&cuv) = uv_values.get(start + k) {
                        uv[0] += fuv[k] * cuv[0];
                        uv[1] += fuv[k] * cuv[1];
                    }
                }
                uv
            };
            let has_active_uv = !mesh.uvs.is_empty() && mesh.uvs.len() >= mesh.corner_verts.len();
            data.extend(u32::from(has_active_uv).to_le_bytes());
            if has_active_uv {
                for &(face, fuv) in &strands.emission {
                    let [u, v] = interp_uv(&mesh.uvs, face, &fuv);
                    data.extend(color_bytes(u));
                    data.extend(color_bytes(v));
                }
            }
            let uv_layers: Vec<_> = mesh
                .uv_maps
                .iter()
                .filter(|l| {
                    l.domain == MeshDomain::Corner
                        && l.values.len() >= mesh.corner_verts.len()
                        && !l.name.is_empty()
                })
                .collect();
            data.extend((uv_layers.len() as u32).to_le_bytes());
            for layer in uv_layers {
                data.extend((layer.name.len() as u32).to_le_bytes());
                data.extend(layer.name.as_bytes());
                for &(face, fuv) in &strands.emission {
                    let [u, v] = interp_uv(&layer.values, face, &fuv);
                    data.extend(color_bytes(u));
                    data.extend(color_bytes(v));
                }
            }
            let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
            scene
                .assets
                .0
                .entry(hash[..16].try_into().unwrap())
                .or_insert(data);
        }
    }
    Ok(())
}
