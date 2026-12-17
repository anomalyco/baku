//! Match watch's indexed evaluated vertices, not source vertices or loop
//! corners. Keep the full stack for the hash; mute only armature deformation
//! for weights, rest positions and normals.
use super::{
    Layout, Mat4, R, Result, Rig, TOO_LARGE, TOTAL, Track, Value, check_cancel, floats, json, watch,
};
use crate::handlers::asset::read_vertex_weights;
use glam::Vec3;

pub(super) struct Skin {
    ob: R,
    name: String,
    hash: String,
    armature: usize,
    bind: Mat4,
    to_rig: Mat4,
    count: usize,
    topology: blake3::Hash,
    preserve_volume: bool,
    data: Vec<Vertex>,
}

struct Vertex {
    joints: [u16; 4],
    weights: [f32; 4],
    position: [f32; 3],
    normal: [f32; 3],
}

fn topology(mesh: R) -> Result<blake3::Hash> {
    // Tessellation diagonals can change with pose; compare original ordered
    // polygon corners instead. Draw with the snapshot's triangle indices.
    let mut h = blake3::Hasher::new();
    for values in [
        mesh.ptr("polygons")?.ints("loop_total", 1)?,
        mesh.ptr("loops")?.ints("vertex_index", 1)?,
    ] {
        h.update(&values.len().to_le_bytes());
        h.update(bytemuck::cast_slice(&values));
    }
    Ok(h.finalize())
}

pub(super) fn collect(graph: R, tracks: &[Track], rigs: &[Rig]) -> Result<Vec<Skin>> {
    let mut out = vec![];
    let mut vertices = 0;
    for t in tracks.iter().filter(|t| t.mesh && t.initial.visible) {
        check_cancel()?;
        let mut found = false;
        for m in t.object.ptr("modifiers")?.items()? {
            if m.string("type")? != "ARMATURE" || !m.boolean("show_viewport")? {
                continue;
            }
            let Some(target) = m.opt("object")? else {
                continue;
            };
            if found
                || !m.boolean("use_vertex_groups")?
                || !m.string("vertex_group")?.is_empty()
                || m.boolean("use_bone_envelopes")?
            {
                return Err(format!(
                    "{}: unsupported armature stack, mask or envelopes",
                    t.name
                ));
            }
            found = true;
            let name = target.string("name_full")?;
            let armature = rigs
                .iter()
                .position(|r| r.name == name)
                .ok_or("armature outside scene")?;
            let mesh = t.object.call("evaluated_get", &[graph])?.ptr("data")?;
            let count = mesh.ptr("vertices")?.len()?;
            vertices += count;
            if vertices > TOTAL / 48 {
                return Err(TOO_LARGE.into());
            }
            let bytes = watch::geometry(mesh)?;
            let bind = t.initial.matrix;
            let to_rig = target
                .call("evaluated_get", &[graph])?
                .matrix("matrix_world")?
                .inverse()
                * bind;
            if !to_rig.inverse().is_finite() {
                return Err("singular bind transform".into());
            }
            out.push(Skin {
                ob: t.object,
                name: t.name.clone(),
                hash: blake3::hash(&bytes).to_hex().to_string(),
                armature,
                bind,
                to_rig,
                count,
                topology: topology(mesh)?,
                preserve_volume: m.boolean("use_deform_preserve_volume")?,
                data: vec![],
            });
        }
    }
    Ok(out)
}

pub(in crate::handlers) fn top_four(
    weights: &mut [(usize, f32)],
    rigid: u16,
) -> ([u16; 4], [f32; 4]) {
    weights.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut joints = [0; 4];
    let mut values = [0.; 4];
    let sum = weights.iter().take(4).map(|w| w.1).sum::<f32>();
    if sum > 0. {
        for (i, &(bone, w)) in weights.iter().take(4).enumerate() {
            joints[i] = bone as u16;
            values[i] = w / sum;
        }
    } else {
        // A vertex with no deform groups follows the undeformed mesh.
        joints[0] = rigid;
        values[0] = 1.;
    }
    (joints, values)
}

impl Skin {
    pub(super) fn vertices(&self) -> usize {
        self.count
    }
    pub(super) fn read_rest(&mut self, graph: R, rigs: &[Rig]) -> Result<()> {
        let eval = self.ob.call("evaluated_get", &[graph])?;
        let mesh = eval.ptr("data")?;
        let vertices = mesh.ptr("vertices")?;
        if vertices.len()? != self.count || topology(mesh)? != self.topology {
            return Err(format!("{}: armature changes mesh topology", self.name));
        }
        let bones = rigs[self.armature]
            .bones
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let weights = read_vertex_weights(eval, mesh, &bones, 0.)?;
        let positions = vertices.floats("co", 3)?;
        let normals = mesh.ptr("vertex_normals")?.floats("vector", 3)?;
        if positions.len() != self.count * 3
            || normals.len() != positions.len()
            || weights.len() != self.count
        {
            return Err("invalid bind data".into());
        }
        // Bake mesh -> armature into the rest attributes once, so even
        // different mesh origins can share one world-space bone palette.
        let normal_matrix = self.to_rig.inverse().transpose();
        for (i, mut groups) in weights.into_iter().enumerate() {
            let (joints, weights) = top_four(&mut groups, bones.len() as u16);
            let p = Vec3::from_slice(&positions[3 * i..]);
            let n = Vec3::from_slice(&normals[3 * i..]);
            self.data.push(Vertex {
                joints,
                weights,
                position: self.to_rig.transform_point3(p).to_array(),
                normal: normal_matrix
                    .transform_vector3(n)
                    .normalize_or_zero()
                    .to_array(),
            });
        }
        Ok(())
    }
    pub(super) fn write(&self, bytes: &mut [u8], layout: Layout, first: usize) -> Value {
        let joints = layout.skin_joints + first * 8;
        let weights = layout.skin_weights + first * 16;
        let positions = layout.rest_positions + first * 12;
        let normals = layout.rest_normals + first * 12;
        for (i, v) in self.data.iter().enumerate() {
            for (k, j) in v.joints.iter().enumerate() {
                let at = joints + i * 8 + k * 2;
                bytes[at..at + 2].copy_from_slice(&j.to_le_bytes());
            }
            floats(bytes, weights + i * 16, v.weights);
            floats(bytes, positions + i * 12, v.position);
            floats(bytes, normals + i * 12, v.normal);
        }
        json!({"object_name":self.name,"mesh_hash":self.hash,"armature_index":self.armature,"vertex_count":self.count,
            "bind_world_matrix":self.bind.to_cols_array(),"mesh_to_armature":self.to_rig.to_cols_array(),
            "joints_offset":joints,"weights_offset":weights,"positions_offset":positions,"normals_offset":normals,
            "preserve_volume":self.preserve_volume})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strongest_four_only_and_unweighted_fallback() {
        let (j, w) = top_four(&mut [(4, 0.05), (3, 0.3), (8, 0.1), (1, 0.3), (6, 0.2)], 9);
        assert_eq!(j, [1, 3, 6, 8]);
        assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert_eq!(top_four(&mut [], 9), ([9, 0, 0, 0], [1., 0., 0., 0.]));
    }
}
