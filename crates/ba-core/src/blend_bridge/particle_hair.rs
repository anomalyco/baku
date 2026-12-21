//! Particle PATH hair systems are separate Cycles Hair geometries. The emitter
//! mesh keeps its evaluated modifier stack; each hair system is attached to
//! the emitter entity by asset.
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

pub(in crate::blend_bridge) fn stage(
    file: &Blend<'_>,
    scene: &mut Scene,
    objects: &[ba_blend::scene::Object],
    namespace: ba_scene_graph::Id,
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
        let mut prefix = false;
        for m in o.modifiers.iter().filter(|m| m.show_render) {
            if m.kind == "COLLISION" {
                continue;
            }
            if m.kind != "PARTICLE_SYSTEM" {
                prefix = true;
                continue;
            }
            if prefix {
                continue;
            }
            let Some(raw) = file.get(m.old) else { continue };
            let Some(part) = raw.follow("psys").and_then(|s| s.follow("part")) else {
                continue;
            };
            if part.ty() != "ParticleSettings" || part.int("type") != 2 || part.int("ren_as") != 6 {
                continue;
            }
            let mesh = match meshes.entry(o.data) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => match file.mesh(o.data) {
                    Ok(mesh) => e.insert(Some(mesh)),
                    Err(_) => e.insert(None),
                },
            };
            let Some(mesh) = mesh.as_ref() else { continue };
            let Some(strands) =
                ba_blend::hair::particle_strands(raw, mesh, simplify_child, use_simplify)
            else {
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
            // Hair generated coordinates follow Cycles' mesh_texture_space.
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
            for curve in 0..curves {
                let co = strands.positions[strands.offsets[curve] as usize];
                for i in 0..3 {
                    data.extend(color_bytes(co[i] * inv[i] - gloc[i]));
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
