//! The writer stores snapshot values. Rich Cycles graphs belong to BSG1.
use super::*;
use ba_data_abi::blend::writer::Shader;
use ba_data_abi::scene_graph::{
    MaterialGraph,
    shader::{Link, Node, Value::*},
};
use std::collections::BTreeMap;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BaPbr {
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub ior: f32,
    pub specular: f32,
    pub coat: f32,
    pub coat_roughness: f32,
    pub transmission: f32,
    pub sss: f32,
    pub aniso: f32,
    pub emission: [f32; 3],
    pub emission_strength: f32,
    pub volume_absorption_color: [f32; 3],
    pub volume_absorption_density: f32,
    pub volume_scatter_color: [f32; 3],
    pub volume_scatter_density: f32,
    pub volume_anisotropy: f32,
    pub thin_wall: u32,
    pub bump: f32,
    pub noise_scale: f32,
}

impl BaPbr {
    pub(super) fn shader(self, name: String) -> Shader {
        let [r, g, b] = self.base_color;
        Shader {
            name,
            base_color: [r, g, b, 1.],
            metallic: self.metallic,
            roughness: self.roughness,
            transmission: self.transmission,
            emission_color: self.emission,
            emission_strength: self.emission_strength,
            bump_strength: self.bump,
            noise_scale: self.noise_scale,
        }
    }
    pub(super) fn graph(
        self,
        assets: &mut ba_data_abi::scene_graph::AssetIndex,
    ) -> anyhow::Result<MaterialGraph> {
        let p = self;
        anyhow::ensure!(
            p.ior >= 1.
                && p.ior.is_finite()
                && p.thin_wall <= 1
                && (-1.0..=1.).contains(&p.volume_anisotropy)
                && [
                    p.roughness,
                    p.metallic,
                    p.specular,
                    p.coat,
                    p.coat_roughness,
                    p.transmission,
                    p.sss,
                    p.aniso,
                    p.bump
                ]
                .into_iter()
                .chain(p.volume_absorption_color)
                .chain(p.volume_scatter_color)
                .all(|x| (0.0..=1.).contains(&x))
                && p.base_color
                    .into_iter()
                    .chain(p.emission)
                    .chain([
                        p.emission_strength,
                        p.volume_scatter_density,
                        p.volume_absorption_density,
                        p.noise_scale
                    ])
                    .all(|x| x.is_finite() && x >= 0.),
            "invalid physical material"
        );
        let mut graph = scene::material_graph(&p.shader(String::new()))?;
        graph.nodes.get_mut(&1).unwrap().params.extend([
            ("ior", F32(p.ior)),
            ("specular_ior_level", F32(p.specular)),
            ("coat", F32(p.coat)),
            ("coat_roughness", F32(p.coat_roughness)),
            ("subsurface_weight", F32(p.sss)),
            ("anisotropic", F32(p.aniso)),
            ("thin_wall", I32(p.thin_wall as i32)),
        ]);
        ba_core::blend_bridge::add_medium(
            &mut graph,
            assets,
            p.volume_absorption_color
                .map(|c| (1. - c) * p.volume_absorption_density),
            p.volume_scatter_color.map(|c| c * p.volume_scatter_density),
            p.volume_anisotropy,
        )?;
        Ok(graph)
    }
}

/// # Safety
/// spec points to one initialized BaPbr; out receives a scene-local id.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_pbr(
    scene: u64,
    name: *const c_char,
    spec: *const BaPbr,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = pointer(out)?;
            let name = unsafe { text(name)? };
            let p = unsafe { pointer(spec.cast_mut())?.read() };
            let id = crate::engine::with_engine(scene, |ctx| {
                let existing = ctx.engine.items(ba_core::dom::Kind::Material);
                for material in existing {
                    ctx.intern_material(material);
                }
                crate::engine::shader_ops::create_pbr(ctx, &name, &p)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    film::edit(scene, |d| {
        let (name, p, out) =
            unsafe { (text(name)?, pointer(spec.cast_mut())?.read(), pointer(out)?) };
        if name.is_empty() || name.contains('\0') {
            return Err(invalid("the material name is empty | fix: pass a non-empty name"));
        }
        if d.scene.materials.iter().any(|m| m.name == name) {
            return Err(invalid(&format!(
                "duplicate material name '{name}': this scene already has it | fix: edit it with s.find_material(\"{name}\")?.update(...), or start from an empty scene with `ba run --reset`"
            )));
        }
        let graph = p
            .graph(&mut d.textures.assets)
            .map_err(|e| invalid(&e.to_string()))?;
        let id = d.scene.materials.len();
        d.textures.graphs.insert(id, graph);
        d.scene.materials.push(p.shader(name));
        unsafe { out.write(id as u32) };
        Ok(())
    })
}

pub(super) fn map(
    graph: &mut MaterialGraph,
    hash: ba_data_abi::scene_graph::H,
    channel: u32,
    strength: f32,
) -> anyhow::Result<()> {
    map_node(graph, hash, channel, strength).map(|_| ())
}

pub(super) fn map_node(
    graph: &mut MaterialGraph,
    hash: ba_data_abi::scene_graph::H,
    channel: u32,
    strength: f32,
) -> anyhow::Result<u32> {
    let inlet = match channel {
        0 => "base_color",
        1 => "normal",
        2 | 5 => "roughness",
        3 | 6 => "metallic",
        4 => "emission_color",
        _ => anyhow::bail!("unknown texture channel"),
    };
    let color = matches!(channel, 0 | 4);
    let dst = if channel == 1 && graph.nodes.get(&3).is_some_and(|n| n.ty == "bump") {
        3
    } else {
        1
    };
    anyhow::ensure!(
        !graph.links.iter().any(|l| l.dst == dst && l.inlet == inlet),
        "duplicate texture channel"
    );
    let src = graph.nodes.keys().next_back().copied().unwrap() + 1;
    graph.nodes.insert(
        src,
        Node {
            ty: "image_texture",
            params: BTreeMap::from([
                ("filename", Asset(hash)),
                (
                    "colorspace",
                    Str(if color { "sRGB" } else { "Non-Color" }.into()),
                ),
                ("alpha_type", Enum("auto".into())),
            ]),
        },
    );
    let image = src;
    let (src, out) = match channel {
        1 => {
            graph.nodes.insert(
                src + 1,
                Node {
                    ty: "normal_map",
                    params: BTreeMap::from([
                        ("strength", F32(strength)),
                        ("space", Enum("tangent".into())),
                    ]),
                },
            );
            graph.links.push(Link {
                src,
                out: "color",
                dst: src + 1,
                inlet: "color",
            });
            (src + 1, "normal")
        }
        5 | 6 => {
            graph.nodes.insert(
                src + 1,
                Node {
                    ty: "separate_color",
                    params: BTreeMap::from([("color_type", Enum("rgb".into()))]),
                },
            );
            graph.links.push(Link {
                src,
                out: "color",
                dst: src + 1,
                inlet: "color",
            });
            (src + 1, if channel == 5 { "g" } else { "b" })
        }
        _ => (src, "color"),
    };
    graph.nodes.get_mut(&dst).unwrap().params.remove(inlet);
    graph.links.push(Link {
        src,
        out,
        dst,
        inlet,
    });
    Ok(image)
}

/// # Safety
/// path is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_map(
    scene: u64,
    mat: u32,
    channel: u32,
    path: *const c_char,
    strength: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let path = unsafe { text(path)? };
            crate::engine::with_engine(scene, |ctx| {
                let existing = ctx.engine.items(ba_core::dom::Kind::Image);
                for image in existing {
                    ctx.intern_image(image);
                }
                crate::engine::shader_ops::scene_map(ctx, mat, channel, &path, strength)
            })
        });
    }
    film::edit(scene, |d| {
        film::check_material(d, mat)?;
        if !strength.is_finite() || strength < 0. || channel > 4 {
            return Err(invalid("map channel or strength"));
        }
        let key = mat as usize;
        let bytes = fs::read(unsafe { path_text(path)? }).map_err(io)?;
        let hash = d
            .textures
            .assets
            .intern_encoded(vec![bytes.into()])
            .map_err(engine)?;
        let graph = d
            .textures
            .graphs
            .entry(key)
            .or_insert(scene::material_graph(&d.scene.materials[key]).map_err(engine)?);
        map(graph, hash, channel, strength).map_err(engine)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_uv_scale(scene: u64, mat: u32, u: f32, v: f32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::scene_uv_scale(ctx, mat, u, v)
            })
        });
    }
    film::edit(scene, |d| {
        film::check_material(d, mat)?;
        if !(u.is_finite() && v.is_finite()) {
            return Err(invalid("nonfinite UV scale"));
        }
        d.textures.scale.insert(mat as usize, [u, v]);
        Ok(())
    })
}

/// # Safety
/// path names a readable linear environment map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_hdri(
    scene: u64,
    path: *const c_char,
    strength: f32,
    rotation: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let path = unsafe { path_text(path)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::scene_ops::world_hdri(ctx, &path, strength, rotation, [1.0; 3])
            })
        });
    }
    film::edit(scene, |d| {
        if !(rotation.is_finite() && strength.is_finite() && strength >= 0.) {
            return Err(invalid("invalid environment"));
        }
        let bytes = fs::read(unsafe { path_text(path)? }).map_err(io)?;
        let hash = d
            .textures
            .assets
            .intern_encoded(vec![bytes.into()])
            .map_err(engine)?;
        let mut sky = scene::background_graph([1.; 3]);
        let bg = &mut sky.nodes.get_mut(&1).unwrap().params;
        bg.remove("color");
        bg.insert("strength", F32(strength));
        sky.nodes.insert(
            2,
            Node {
                ty: "environment_texture",
                params: BTreeMap::from([
                    ("filename", Asset(hash)),
                    ("colorspace", Str("Linear Rec.709".into())),
                    ("alpha_type", Enum("auto".into())),
                ]),
            },
        );
        sky.nodes.insert(
            3,
            Node {
                ty: "mapping",
                params: BTreeMap::from([
                    ("rotation", F3([0., 0., rotation])),
                    ("mapping_type", Enum("vector".into())),
                ]),
            },
        );
        sky.nodes.insert(
            4,
            Node {
                ty: "texture_coordinate",
                params: BTreeMap::new(),
            },
        );
        sky.links.extend([
            Link {
                src: 4,
                out: "generated",
                dst: 3,
                inlet: "vector",
            },
            Link {
                src: 3,
                out: "vector",
                dst: 2,
                inlet: "vector",
            },
            Link {
                src: 2,
                out: "color",
                dst: 1,
                inlet: "color",
            },
        ]);
        d.film.hdri = Some(sky);
        d.film.atmosphere = None;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_channels_keep_data_linear_and_compose_with_bump() -> anyhow::Result<()> {
        let mut m = BaPbr {
            ior: 1.5,
            bump: 0.1,
            noise_scale: 4.,
            ..Default::default()
        }
        .graph(&mut Default::default())?;
        for i in 0..5 {
            map(&mut m, [(i + 1) as u8; 32], i, 0.4)?;
        }
        let images: Vec<_> = m
            .nodes
            .values()
            .filter(|n| n.ty == "image_texture")
            .collect();
        for (image, space) in
            images
                .iter()
                .zip(["sRGB", "Non-Color", "Non-Color", "Non-Color", "sRGB"])
        {
            assert_eq!(image.params["colorspace"], Str(space.into()));
        }
        assert!(
            m.links
                .iter()
                .any(|l| l.dst == 3 && l.inlet == "normal" && m.nodes[&l.src].ty == "normal_map")
        );
        m.encode()?;
        Ok(())
    }
}
