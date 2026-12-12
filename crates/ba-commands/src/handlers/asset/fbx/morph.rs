//! FBX blend shapes (shape keys), built on shared extraction in `asset::scene::morph`.

use ufbx_write::{BlendChannel, Mesh, Vec3};

use super::super::scene::{Result, morph::RawMorph, rna::R};
use super::FbxCtx;

pub(super) struct FbxMorphChannel {
    pub key: R,
    pub channel: BlendChannel,
}

pub(super) fn write(
    ctx: &mut FbxCtx<'_>,
    ob: R,
    mesh: R,
    fbx_mesh: Mesh,
    morphs: &[RawMorph],
) -> Result<Vec<FbxMorphChannel>> {
    if morphs.is_empty() {
        return Ok(Vec::new());
    }
    let vert_count = mesh.ptr("vertices")?.len()?;
    let loop_verts = mesh.ptr("loops")?.ints("vertex_index", 1)?;

    let vgroups = ob.ptr("vertex_groups")?.items()?;
    let mut vg_index_by_name = std::collections::HashMap::new();
    for (idx, g) in vgroups.iter().enumerate() {
        vg_index_by_name.insert(g.string("name")?, idx as i32);
    }

    let deformer = ctx.fbx.create_blend_deformer(fbx_mesh, "BlendShape");
    let mut out = Vec::with_capacity(morphs.len());

    for m in morphs {
        if m.delta.len() != vert_count {
            return Err(format!(
                "shape key '{}' has {} vertices, expected {vert_count}",
                m.name,
                m.delta.len()
            ));
        }

        let mut vn_sum = vec![[0.0f64; 3]; vert_count];
        let mut vn_cnt = vec![0u32; vert_count];
        for (&vi, cn) in loop_verts.iter().zip(&m.corner_normals) {
            if let Some(slot) = vn_sum.get_mut(vi as usize) {
                slot[0] += cn[0] as f64;
                slot[1] += cn[1] as f64;
                slot[2] += cn[2] as f64;
                vn_cnt[vi as usize] += 1;
            }
        }
        let mut vert_normal_deltas = vec![Vec3::default(); vert_count];
        for i in 0..vert_count {
            if vn_cnt[i] > 0 {
                let inv = 1.0 / (vn_cnt[i] as f64);
                vert_normal_deltas[i] = Vec3 {
                    x: vn_sum[i][0] * inv,
                    y: vn_sum[i][1] * inv,
                    z: vn_sum[i][2] * inv,
                };
            }
        }

        let mut indices = Vec::new();
        let mut offsets = Vec::new();
        let mut normals = Vec::new();
        for (i, (&d, &n)) in m.delta.iter().zip(&vert_normal_deltas).enumerate() {
            let pos_moved = d[0].abs() > 1e-6 || d[1].abs() > 1e-6 || d[2].abs() > 1e-6;
            let nor_moved = n.x.abs() > 1e-4 || n.y.abs() > 1e-4 || n.z.abs() > 1e-4;
            if pos_moved || nor_moved {
                indices.push(i as i32);
                offsets.push(Vec3 {
                    x: d[0] as f64,
                    y: d[1] as f64,
                    z: d[2] as f64,
                });
                normals.push(n);
            }
        }
        if indices.is_empty() && vert_count > 0 {
            indices.push(0);
            offsets.push(Vec3::default());
            normals.push(Vec3::default());
        }

        let shape = ctx.fbx.create_blend_shape(&m.name);
        ctx.fbx.blend_shape_set_offsets(shape, &indices, &offsets);
        ctx.fbx.blend_shape_set_normals(shape, &normals);

        let channel = ctx.fbx.create_blend_channel(deformer, &m.name);
        ctx.fbx.blend_channel_set_shape(channel, shape);
        ctx.fbx
            .blend_channel_set_weight(channel, (m.weight as f64) * 100.0);

        if !m.vertex_group.is_empty()
            && let Some(&vg_idx) = vg_index_by_name.get(&m.vertex_group)
        {
            let verts = mesh.ptr("vertices")?.items()?;
            let mut full_weights = Vec::with_capacity(indices.len());
            for &vi in &indices {
                let mut w = 0.0f64;
                if let Some(v_el) = verts.get(vi as usize) {
                    for g in v_el.ptr("groups")?.items()? {
                        if g.int("group")? == vg_idx {
                            w = (g.num("weight")? as f64) * 100.0;
                            break;
                        }
                    }
                }
                full_weights.push(w);
            }
            ctx.fbx
                .blend_channel_set_custom_full_weights(channel, &full_weights);
        }

        out.push(FbxMorphChannel {
            key: m.key,
            channel,
        });
    }

    Ok(out)
}
