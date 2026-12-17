//! Snapshot fixed topology once. Only the object matrix and deformation
//! palette may change on a GPU track; keep the dependency graph for others.
use super::{Mesh, Point, R, Restore, Result};
use crate::handlers::playback::{Rig, skin::top_four};
use ba_cloth_gpu::{BindVertex, Face, PaletteMatrix};
use serde_json::{Value, json};

enum Driver {
    Rigid,
    Armature { rig: Rig },
    Evaluated(&'static str),
}
struct Track {
    object: R,
    driver: Driver,
    mute: Vec<R>,
}

impl Track {
    fn classify(object: R) -> Result<Self> {
        let data = object.ptr("data")?;
        let fallback = |reason| Self {
            object,
            driver: Driver::Evaluated(reason),
            mute: vec![],
        };
        if data.opt("shape_keys")?.is_some() {
            return Ok(fallback("shape keys"));
        }
        let mut mute = vec![];
        let mut armature = None;
        let mut geometry = false;
        for m in object.ptr("modifiers")?.items()? {
            if !m.boolean("show_viewport")? {
                continue;
            }
            let kind = m.string("type")?;
            match kind.as_str() {
                "COLLISION" | "WEIGHTED_NORMAL" => {}
                "SUBSURF" | "SOLIDIFY" | "BEVEL" => {
                    geometry = true;
                }
                "ARMATURE" => {
                    if armature.is_some()
                        || m.boolean("use_bone_envelopes")?
                        || !m.boolean("use_vertex_groups")?
                        || !m.string("vertex_group")?.is_empty()
                        || m.boolean("use_deform_preserve_volume")?
                    {
                        return Ok(fallback("nonlinear or masked armature"));
                    }
                    let Some(rig) = m.opt("object")? else {
                        return Ok(fallback("unbound armature"));
                    };
                    if rig
                        .ptr("data")?
                        .ptr("bones")?
                        .items()?
                        .iter()
                        .any(|b| b.int("bbone_segments").is_ok_and(|n| n > 1))
                    {
                        return Ok(fallback("segmented bones"));
                    }
                    armature = Some(Rig::read(rig, rig.string("name_full")?)?);
                }
                _ => return Ok(fallback("deforming modifier")),
            }
            mute.push(m);
        }
        // Never treat changing tessellation or an animated modifier property
        // as a rigid matrix. Transform-only actions need no per-frame mesh.
        if geometry && (armature.is_some() || object.opt("animation_data")?.is_some()) {
            return Ok(fallback("animated geometry stack"));
        }
        Ok(Self {
            object,
            mute,
            driver: armature.map_or(Driver::Rigid, |rig| Driver::Armature { rig }),
        })
    }

    fn palette(&self, graph: R, out: &mut Vec<PaletteMatrix>) -> Result<()> {
        let world = self
            .object
            .call("evaluated_get", &[graph])?
            .matrix("matrix_world")?;
        if !world.inverse().is_finite() {
            return Err("singular collider transform".into());
        }
        if let Driver::Armature { rig } = &self.driver {
            let to_rig = rig
                .object
                .call("evaluated_get", &[graph])?
                .matrix("matrix_world")?
                .inverse()
                * world;
            let mut matrices = Vec::with_capacity(rig.bones.len());
            rig.sample(graph, &mut matrices)?;
            out.extend(matrices.into_iter().map(|m| (m * to_rig).to_cols_array()));
        }
        // Also the fallback joint for any unweighted vertex.
        out.push(world.to_cols_array());
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Colliders {
    tracks: Vec<Track>,
    animated: Vec<Mesh>,
    pub vertices: Vec<BindVertex>,
    pub palette: Vec<PaletteMatrix>,
    pub receipt: Vec<Value>,
}
impl Colliders {
    pub fn read(
        engine: &blender_sys::BlenderEngine,
        objects: Vec<R>,
        graph: R,
        positions: &mut Vec<Point>,
        faces: &mut Vec<Face>,
    ) -> Result<Self> {
        let mut tracks = objects
            .into_iter()
            .map(Track::classify)
            .collect::<Result<Vec<_>>>()?;
        tracks.sort_by_key(|t| matches!(t.driver, Driver::Evaluated(_)));
        let mut result = Self::default();
        for track in tracks {
            let ob = track.object;
            let name = ob.string("name")?;
            let mesh = Mesh::read(ob, graph)?;
            mesh.append(faces, positions.len());
            mesh.sample(graph, positions)?;
            if let Driver::Evaluated(reason) = track.driver {
                result
                    .receipt
                    .push(json!({"object":name,"sampling":"EVALUATED","reason":reason}));
                result.animated.push(mesh);
                continue;
            }
            let start = result.palette.len() as u32;
            track.palette(graph, &mut result.palette)?;
            if let Driver::Armature { rig } = &track.driver {
                let rest = ob.ptr("data")?;
                let vertices = rest.ptr("vertices")?;
                if vertices.len()? != mesh.n {
                    return Err(format!("{name}: armature changes topology"));
                }
                // One bulk read per assigned group rather than one RNA
                // traversal per vertex. Bone order breaks equal-weight ties.
                let groups = ob.ptr("vertex_groups")?;
                let bones = &rig.bones;
                let mut weights = vec![[(0usize, 0f32); 4]; mesh.n];
                for (index, bone) in bones.iter().enumerate() {
                    if groups.named(bone)?.is_none() {
                        continue;
                    }
                    let column = engine
                        .vertex_group_weights(&name, bone, mesh.n)
                        .map_err(|e| e.message)?;
                    for (row, value) in weights.iter_mut().zip(column) {
                        if value > row[3].1 {
                            row[3] = (index, value);
                            for k in (1..4).rev() {
                                if row[k].1 <= row[k - 1].1 {
                                    break;
                                }
                                row.swap(k - 1, k);
                            }
                        }
                    }
                }
                let positions = vertices.floats("co", 3)?;
                for (p, mut group) in positions.as_chunks::<3>().0.iter().zip(weights) {
                    let (joints, weights) = top_four(&mut group, bones.len() as u16);
                    result.vertices.push(BindVertex::new(
                        *p,
                        joints.map(|i| start + u32::from(i)),
                        weights,
                    ));
                }
                result
                    .receipt
                    .push(json!({"object":name,"sampling":"GPU_SKIN","bones":bones.len()}));
            } else {
                // Read local coordinates directly instead of inverting a
                // possibly large world translation with single precision.
                let eval = ob.call("evaluated_get", &[graph])?;
                let rest = eval.ptr("data")?.ptr("vertices")?.floats("co", 3)?;
                result.vertices.extend(
                    rest.as_chunks::<3>()
                        .0
                        .iter()
                        .map(|&p| BindVertex::rigid(p, start)),
                );
                result
                    .receipt
                    .push(json!({"object":name,"sampling":"GPU_RIGID"}));
            }
            result.tracks.push(track);
        }
        Ok(result)
    }
    // A collider can also be a live deformation target of the garment or
    // another evaluated mesh. Muting it in that case changes the input to
    // the other modifier. Keep Blender's dependency alive while still
    // uploading only the palette for the collider itself.
    fn live_targets(scene: R) -> Result<std::collections::HashSet<String>> {
        let mut names = std::collections::HashSet::new();
        for ob in scene.ptr("objects")?.items()? {
            if ob.string("type")? != "MESH" {
                continue;
            }
            for m in ob.ptr("modifiers")?.items()? {
                if !m.boolean("show_viewport")? {
                    continue;
                }
                let keys: &[&str] = match m.string("type")?.as_str() {
                    "SHRINKWRAP" => &["target", "auxiliary_target"],
                    "SURFACE_DEFORM" | "VERTEX_WEIGHT_PROXIMITY" => &["target"],
                    "MESH_DEFORM" | "DATA_TRANSFER" | "BOOLEAN" | "HOOK" => &["object"],
                    _ => continue,
                };
                for key in keys {
                    if let Some(target) = m.opt(key)? {
                        names.insert(target.string("name")?);
                    }
                }
            }
        }
        Ok(names)
    }

    pub fn mute(&self, guard: &mut Restore) -> Result<()> {
        if self.tracks.is_empty() {
            return Ok(());
        }
        let live = Self::live_targets(guard.scene)?;
        for track in &self.tracks {
            if live.contains(&track.object.string("name")?) {
                continue;
            }
            for &m in &track.mute {
                guard
                    .flags
                    .push((m, true, m.boolean("show_render")?, false));
                m.set_bool("show_viewport", false)?;
            }
        }
        Ok(())
    }
    pub fn sample(&mut self, graph: R, positions: &mut Vec<Point>) -> Result<()> {
        self.palette.clear();
        for track in &self.tracks {
            track.palette(graph, &mut self.palette)?;
        }
        for mesh in &self.animated {
            mesh.sample(graph, positions)?;
        }
        Ok(())
    }
}
