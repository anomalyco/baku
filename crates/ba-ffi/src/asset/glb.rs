//! glTF skin matrices are world-space joint transforms times inverse bind.
//! Apply the Y-up conversion once after skinning, including static nodes.
use super::*;
use gltf::{buffer::Source, image::Source as Image, mesh::Mode};

struct Joint {
    name: String,
    local: Mat4,
    parent: Option<usize>,
}
struct Skin {
    mesh: usize,
    bones: Vec<(usize, Mat4)>,
    weights: Vec<Vec<(u16, f32)>>,
}
#[derive(Default)]
pub(super) struct Skeleton {
    nodes: Vec<Joint>,
    skins: Vec<Skin>,
}

fn z_up() -> Mat4 {
    Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)
}

impl Skeleton {
    pub fn joint(&self, name: &str) -> bool {
        self.nodes.iter().any(|j| j.name == name)
    }
    pub fn rigged(&self) -> bool {
        !self.skins.is_empty()
    }
    fn matrices(&self, pose: &HashMap<&str, Quat>) -> Vec<Mat4> {
        let mut world = vec![Mat4::IDENTITY; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            let mut local = node.local;
            if let Some(q) = pose.get(node.name.as_str()) {
                local *= Mat4::from_quat(*q);
            }
            world[i] = node.parent.map_or(z_up(), |p| world[p]) * local;
        }
        world
    }
    pub fn sample(
        &self,
        meshes: &mut [MeshObject],
        pose: &HashMap<&str, Quat>,
    ) -> anyhow::Result<()> {
        let world = self.matrices(pose);
        for skin in &self.skins {
            let palette: Vec<_> = skin.bones.iter().map(|&(i, m)| world[i] * m).collect();
            let obj = &mut meshes[skin.mesh];
            ensure!(
                obj.geometry.positions.len() == skin.weights.len(),
                "skin topology changed"
            );
            for (p, influences) in obj.geometry.positions.iter_mut().zip(&skin.weights) {
                let mut sum = Vec3::ZERO;
                for &(joint, weight) in influences {
                    if weight != 0. {
                        sum += palette
                            .get(joint as usize)
                            .context("skin joint")?
                            .transform_point3((*p).into())
                            * weight;
                    }
                }
                *p = sum.to_array();
            }
            obj.transform = Transform::default();
        }
        Ok(())
    }
}

impl Import {
    pub(super) fn glb(path: &Path) -> anyhow::Result<Self> {
        let file = gltf::Gltf::open(path)?;
        let bytes = file.blob.as_deref().context("expected a binary GLB")?;
        let buffer = |b: gltf::Buffer<'_>| matches!(b.source(), Source::Bin).then_some(bytes);
        let mut out = Self::default();
        for m in file.materials() {
            let p = m.pbr_metallic_roughness();
            let shader = Shader {
                base_color: p.base_color_factor(),
                roughness: p.roughness_factor(),
                metallic: p.metallic_factor(),
                emission_color: m.emissive_factor(),
                emission_strength: 1.,
                bump_strength: 0.,
                ..Default::default()
            };
            let mut graph = scene::material_graph(&shader)?;
            let mut texture =
                |tex: gltf::Texture<'_>, uv: u32, channel, strength| -> anyhow::Result<()> {
                    ensure!(uv == 0, "expected TEXCOORD_0");
                    // Workspace builds may enable gltf allow_empty_texture.
                    let source: Option<gltf::Image<'_>> = tex.source().into();
                    let Image::View { view, .. } = source.context("missing GLB image")?.source()
                    else {
                        anyhow::bail!("embed GLB textures")
                    };
                    let image = buffer(view.buffer())
                        .context("external buffer")?
                        .get(view.offset()..view.offset() + view.length())
                        .context("GLB image bounds")?;
                    let hash = out.graph.assets.intern_encoded(vec![image.into()])?;
                    physical::map(&mut graph, hash, channel, strength)
                };
            if let Some(t) = p.base_color_texture() {
                texture(t.texture(), t.tex_coord(), 0, 1.)?;
            }
            if let Some(t) = m.normal_texture() {
                texture(t.texture(), t.tex_coord(), 1, t.scale())?;
            }
            if let Some(t) = m.emissive_texture() {
                texture(t.texture(), t.tex_coord(), 4, 1.)?;
            }
            if let Some(t) = p.metallic_roughness_texture() {
                for channel in [5, 6] {
                    texture(t.texture(), t.tex_coord(), channel, 1.)?;
                }
            }
            out.graph
                .materials
                .insert(scene::id(5, out.materials.len()), graph);
            out.materials.push(shader);
        }
        let fallback = out.materials.len();
        out.materials.push(Shader {
            bump_strength: 0.,
            ..Default::default()
        });
        let mut g = Skeleton::default();
        let mut order = vec![];
        let mut ids = HashMap::new();
        let main = file
            .default_scene()
            .or_else(|| file.scenes().next())
            .context("missing GLB scene")?;
        let mut stack: Vec<_> = main.nodes().map(|n| (n, None)).collect();
        while let Some((node, parent)) = stack.pop() {
            let i = g.nodes.len();
            ensure!(ids.insert(node.index(), i).is_none(), "repeated GLB node");
            g.nodes.push(Joint {
                name: node.name().unwrap_or_default().into(),
                local: Mat4::from_cols_array_2d(&node.transform().matrix()),
                parent,
            });
            stack.extend(node.children().map(|c| (c, Some(i))));
            order.push(node);
        }
        let world = g.matrices(&HashMap::new());
        for (i, node) in order.iter().enumerate() {
            let Some(mesh) = node.mesh() else { continue };
            for p in mesh.primitives() {
                ensure!(p.mode() == Mode::Triangles, "triangulate GLB meshes");
                let reader = p.reader(buffer);
                let positions: Vec<_> = reader.read_positions().context("GLB positions")?.collect();
                let indices = reader
                    .read_indices()
                    .map(|x| x.into_u32().collect())
                    .unwrap_or_else(|| (0..positions.len() as u32).collect());
                let mut geo =
                    film::triangles(positions, indices).map_err(|(_, m)| anyhow::anyhow!(m))?;
                if let Some(values) = reader.read_tex_coords(0) {
                    let uv: Vec<_> = values.into_f32().map(|[u, v]| [u, 1. - v]).collect();
                    ensure!(uv.len() == geo.positions.len(), "GLB UV count");
                    geo.uvs = geo.corner_verts.iter().map(|&i| uv[i as usize]).collect();
                }
                geo.material_indices = vec![
                    p.material().index().unwrap_or(fallback) as i32;
                    geo.face_offsets.len() - 1
                ];
                if let Some(skin) = node.skin() {
                    let bind: Vec<_> = skin
                        .reader(buffer)
                        .read_inverse_bind_matrices()
                        .map(|m| m.map(|v| Mat4::from_cols_array_2d(&v)).collect())
                        .unwrap_or_else(|| vec![Mat4::IDENTITY; skin.joints().len()]);
                    ensure!(bind.len() == skin.joints().len(), "inverse bind count");
                    let bones = skin
                        .joints()
                        .zip(bind)
                        .map(|(n, m)| Ok((*ids.get(&n.index()).context("missing joint")?, m)))
                        .collect::<anyhow::Result<_>>()?;
                    let mut weights = vec![vec![]; geo.positions.len()];
                    let mut set = 0;
                    while let Some(joints) = reader.read_joints(set) {
                        let values = reader
                            .read_weights(set)
                            .context("missing skin weights")?
                            .into_f32();
                        let joints = joints.into_u16();
                        ensure!(
                            joints.len() == weights.len() && values.len() == weights.len(),
                            "skin vertex count"
                        );
                        for ((dst, j), w) in weights.iter_mut().zip(joints).zip(values) {
                            dst.extend(j.into_iter().zip(w).filter(|&(_, weight)| weight > 0.));
                        }
                        set += 1;
                    }
                    for influences in &mut weights {
                        let sum: f32 = influences.iter().map(|(_, w)| w).sum();
                        ensure!(sum.is_finite() && sum > 0., "unweighted GLB vertex");
                        for (_, weight) in influences {
                            *weight /= sum;
                        }
                    }
                    g.skins.push(Skin {
                        mesh: out.objects.len(),
                        bones,
                        weights,
                    });
                }
                let base = node.name().or(mesh.name()).unwrap_or("Mesh");
                let name = if p.index() == 0 {
                    base.to_owned()
                } else {
                    format!("{base}.{}", p.index())
                };
                out.objects.push(MeshObject {
                    name,
                    geometry: geo,
                    transform: scene::transform_from_mat4(world[i])?,
                });
            }
        }
        out.asset.glb = Some(g);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_anim::bmot::RigKind;
    use serde_json::json;

    #[test]
    fn glb_skin_samples_motion_from_bind_pose_on_reverse_seeks() -> anyhow::Result<()> {
        // One skinned triangle. A Y-up quarter turn should carry +X to +Z.
        let mut bin: Vec<_> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        bin.extend([0u8; 12]);
        for _ in 0..3 {
            bin.extend([1f32, 0., 0., 0.].into_iter().flat_map(f32::to_le_bytes));
        }
        bin.extend(
            [0f32, 0., 1., 0., 0., 1.]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        let mut doc = serde_json::to_vec(&json!({
          "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1]}],
          "nodes":[{"name":"Root"},{"name":"Suit","mesh":0,"skin":0}],
          "skins":[{"joints":[0]}], "buffers":[{"byteLength":bin.len()}],
          "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12},
             {"buffer":0,"byteOffset":48,"byteLength":48},{"buffer":0,"byteOffset":96,"byteLength":24}],
          "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
             {"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},
             {"bufferView":2,"componentType":5126,"count":3,"type":"VEC4"},
             {"bufferView":3,"componentType":5126,"count":3,"type":"VEC2"}],
          "meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2,"TEXCOORD_0":3}}]}]
        }))?;
        doc.resize(doc.len().next_multiple_of(4), b' ');
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(((28 + doc.len() + bin.len()) as u32).to_le_bytes());
        for (tag, chunk) in [(b"JSON", doc), (b"BIN\0", bin)] {
            bytes.extend((chunk.len() as u32).to_le_bytes());
            bytes.extend(tag);
            bytes.extend(chunk);
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("test.glb");
        fs::write(&path, bytes)?;
        let mut d = Document {
            scene: Scene::default(),
            film: Default::default(),
            textures: Default::default(),
            source: None,
            edited: false,
        };
        Import::glb(&path)?.install(&mut d, true)?;
        let clip = BmotClip {
            fps: 24.,
            rig_kind: RigKind::Canonical,
            looping: false,
            joint_names: vec!["Root".into()],
            parent_indices: vec![-1],
            rest_offsets: vec![[0.; 3]],
            root_pos: vec![[0.; 3]; 2],
            joint_rot: vec![
                Quat::IDENTITY.to_array(),
                Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array(),
            ],
            blendshape_names: vec![],
            blendshapes: vec![],
            foot_contacts: None,
            key_author: None,
        };
        d.film.assets[0].clip = Some((3, BmotClip::decode(&clip.encode()?)?));
        for (frame, expected) in [(4, Vec3::Z), (3, Vec3::X), (4, Vec3::Z)] {
            let scene = d.film.geometry(&d.scene, frame).unwrap();
            let g = &scene.meshes[0].geometry;
            assert!(Vec3::from(g.positions[1]).distance(expected) < 1e-5);
            assert_eq!(g.uvs, [[0., 1.], [1., 1.], [0., 0.]]);
        }
        Ok(())
    }
}
