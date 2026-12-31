//! Direct editing of the material stored in the scene. Node zero is the
//! implicit output. Unconnected work-in-progress branches stay editable.
use super::*;
use ba_data_abi::scene_graph::{
    MaterialGraph,
    shader::{Link, LinkKind, Node, Value},
};
use std::collections::{BTreeMap, HashSet};

pub(super) fn graph(d: &mut Document, mat: u32) -> Result<&mut MaterialGraph> {
    film::check_material(d, mat)?;
    let i = mat as usize;
    Ok(match d.textures.graphs.entry(i) {
        std::collections::hash_map::Entry::Occupied(g) => g.into_mut(),
        std::collections::hash_map::Entry::Vacant(g) => {
            g.insert(scene::material_graph(&d.scene.materials[i]).map_err(engine)?)
        }
    })
}

pub(super) fn reachable(g: &MaterialGraph) -> MaterialGraph {
    let mut incoming: HashMap<u32, Vec<u32>> = HashMap::new();
    for l in &g.links {
        incoming.entry(l.dst).or_default().push(l.src)
    }
    let mut pending = vec![0];
    let mut seen = HashSet::new();
    while let Some(i) = pending.pop() {
        if seen.insert(i)
            && let Some(inputs) = incoming.get(&i)
        {
            pending.extend(inputs)
        }
    }
    MaterialGraph {
        nodes: g
            .nodes
            .iter()
            .filter(|(id, _)| seen.contains(id))
            .map(|(&id, n)| (id, n.clone()))
            .collect(),
        links: g
            .links
            .iter()
            .filter(|l| seen.contains(&l.dst))
            .cloned()
            .collect(),
    }
}

pub(super) fn add(g: &mut MaterialGraph, name: &str) -> Result<u32> {
    use Value::*;
    let ty = match name {
        "principled" => "principled_bsdf",
        "principled_hair" => "principled_hair_bsdf",
        "glass" => "glass_bsdf",
        "transparent" => "transparent_bsdf",
        "noise" => "noise_texture",
        "voronoi" => "voronoi_texture",
        "wave" => "wave_texture",
        "brick" => "brick_texture",
        "checker" => "checker_texture",
        "white_noise" => "white_noise_texture",
        "gabor" => "gabor_texture",
        "color_ramp" => "rgb_ramp",
        "curve_rgb" => "rgb_curves",
        "curve_float" => "float_curve",
        "ao" => "ambient_occlusion",
        "bevel_node" => "bevel",
        "tex_coord" => "texture_coordinate",
        "image_tex" => "image_texture",
        "mix_shader" => "mix_closure",
        "add_shader" => "add_closure",
        "volume_scatter" => "scatter_volume",
        "volume_absorption" => "absorption_volume",
        "bright_contrast" => "brightness_contrast",
        n => n,
    };
    let mut node =
        Node::named(ty).ok_or_else(|| invalid(&format!("unknown Cycles node: {name}")))?;
    node.params = match ty {
        "principled_bsdf" => {
            MaterialGraph::principled([0.8; 3])
                .nodes
                .remove(&1)
                .unwrap()
                .params
        }
        "principled_volume" => BTreeMap::from([
            ("color", F3([0.5; 3])),
            ("density", F32(1.0)),
            ("anisotropy", F32(0.0)),
            ("absorption_color", F3([0.0; 3])),
            ("emission_strength", F32(0.0)),
            ("emission_color", F3([1.0; 3])),
            ("blackbody_intensity", F32(0.0)),
            ("blackbody_tint", F3([1.0; 3])),
            ("temperature", F32(1000.0)),
        ]),
        "principled_hair_bsdf" => BTreeMap::from([
            ("melanin", F32(0.8)),
            ("melanin_redness", F32(1.0)),
            ("roughness", F32(0.3)),
            ("radial_roughness", F32(0.3)),
            ("ior", F32(1.55)),
        ]),
        "glass_bsdf" => BTreeMap::from([
            ("color", F3([1.0; 3])),
            ("roughness", F32(0.0)),
            ("IOR", F32(1.45)),
        ]),
        "emission" => BTreeMap::from([("color", F3([1.0; 3])), ("strength", F32(1.0))]),
        "transparent_bsdf" => BTreeMap::from([("color", F3([1.0; 3]))]),
        "mix_closure" => BTreeMap::from([("fac", F32(0.5))]),
        "background_shader" => BTreeMap::from([("color", F3([0.8; 3])), ("strength", F32(1.))]),
        "noise_texture" => BTreeMap::from([
            ("detail", F32(2.)),
            ("scale", F32(5.)),
            ("roughness", F32(0.5)),
            ("dimensions", Enum("3D".into())),
        ]),
        "voronoi_texture" => BTreeMap::from([
            ("scale", F32(5.0)),
            ("dimensions", Enum("3D".into())),
            ("feature", Enum("f1".into())),
            ("metric", Enum("euclidean".into())),
        ]),
        "wave_texture" => BTreeMap::from([
            ("scale", F32(5.0)),
            ("wave_type", Enum("bands".into())),
        ]),
        "brick_texture" => BTreeMap::from([
            ("scale", F32(5.0)),
            ("mortar_size", F32(0.02)),
            ("brick_width", F32(0.5)),
            ("row_height", F32(0.25)),
        ]),
        "checker_texture" => BTreeMap::from([("scale", F32(5.0))]),
        "white_noise_texture" => BTreeMap::from([("dimensions", Enum("3D".into()))]),
        "gabor_texture" => BTreeMap::from([
            ("scale", F32(5.0)),
            ("frequency", F32(2.0)),
            ("type", Enum("3D".into())),
        ]),
        "image_texture" | "environment_texture" => BTreeMap::from([
            ("colorspace", Str("sRGB".into())),
            ("alpha_type", Enum("auto".into())),
        ]),
        "bump" => BTreeMap::from([
            ("height", F32(0.)),
            ("strength", F32(1.)),
            ("distance", F32(0.1)),
        ]),
        "displacement" => BTreeMap::from([
            ("height", F32(0.0)),
            ("midlevel", F32(0.5)),
            ("scale", F32(1.0)),
            ("space", Enum("object".into())),
        ]),
        "normal_map" => BTreeMap::from([
            ("strength", F32(1.0)),
            ("space", Enum("tangent".into())),
        ]),
        "ambient_occlusion" => BTreeMap::from([
            ("distance", F32(1.0)),
            ("samples", I32(16)),
        ]),
        "bevel" => BTreeMap::from([("radius", F32(0.05)), ("samples", I32(4))]),
        "mapping" => BTreeMap::from([
            ("mapping_type", Enum("point".into())),
            ("scale", F3([1.0; 3])),
        ]),
        "math" => BTreeMap::from([("math_type", Enum("add".into()))]),
        "vector_math" => BTreeMap::from([("math_type", Enum("add".into()))]),
        "mix_color" => BTreeMap::from([
            ("blend_type", Enum("mix".into())),
            ("fac", F32(0.5)),
        ]),
        "map_range" => BTreeMap::from([
            ("from_min", F32(0.0)),
            ("from_max", F32(1.0)),
            ("to_min", F32(0.0)),
            ("to_max", F32(1.0)),
            ("clamp", Bool(true)),
        ]),
        "clamp" => BTreeMap::from([("min", F32(0.0)), ("max", F32(1.0))]),
        "fresnel" => BTreeMap::from([("IOR", F32(1.45))]),
        "layer_weight" => BTreeMap::from([("blend", F32(0.5))]),
        "blackbody" => BTreeMap::from([("temperature", F32(6500.0))]),
        "rgb_ramp" => BTreeMap::from([("fac", F32(0.5)), ("interpolate", Bool(true))]),
        _ => BTreeMap::new(),
    };
    let id = g
        .nodes
        .keys()
        .next_back()
        .copied()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| invalid("node id overflow"))?;
    g.nodes.insert(id, node);
    Ok(id)
}

fn node(g: &MaterialGraph, id: u32) -> Result<&Node> {
    g.nodes
        .get(&id)
        .ok_or_else(|| invalid("unknown shader node"))
}

pub(super) fn set(g: &mut MaterialGraph, id: u32, name: &str, v: Value) -> Result {
    let n = node(g, id)?;
    let (key, value) = n.constant(name, v).ok_or_else(|| {
        let valid = n.input_names().join(", ");
        invalid(&format!(
            "node {id} ({}) has no input/parameter {name:?} or invalid value; valid inputs: [{valid}]",
            n.ty
        ))
    })?;
    g.links.retain(|l| l.dst != id || l.inlet != key);
    g.nodes.get_mut(&id).unwrap().params.insert(key, value);
    Ok(())
}

pub(super) fn link(g: &mut MaterialGraph, src: u32, output: &str, dst: u32, input: &str) -> Result {
    let a = node(g, src)?;
    let out = a.output_name(output).ok_or_else(|| {
        let valid = a.output_names().join(", ");
        invalid(&format!(
            "node {src} ({}) has no output {output:?}; valid outputs: [{valid}]",
            a.ty
        ))
    })?;
    let closure = a.output_kind(out) == Some(LinkKind::Closure);
    let inlet = if dst == 0 {
        match (input, closure) {
            ("surface", true) => "surface",
            ("volume", true) => "volume",
            ("displacement", false) => "displacement",
            _ => {
                return Err(invalid(&format!(
                    "material output has no compatible slot {input:?} for {} output {out:?}; valid slots: [surface (closure), volume (closure), displacement (data)]",
                    a.ty
                )));
            }
        }
    } else {
        let b = node(g, dst)?;
        let kind = b.input_kind(input).ok_or_else(|| {
            let valid = b.linkable_input_names().join(", ");
            invalid(&format!(
                "node {dst} ({}) has no input {input:?}; valid inputs: [{valid}]",
                b.ty
            ))
        })?;
        if closure != (kind == LinkKind::Closure) {
            return Err(invalid("incompatible shader sockets"));
        }
        let mut stack = vec![src];
        let mut seen = HashSet::new();
        while let Some(i) = stack.pop() {
            if i == dst {
                return Err(invalid("shader cycle"));
            }
            if seen.insert(i) {
                stack.extend(g.links.iter().filter(|l| l.dst == i).map(|l| l.src))
            }
        }
        let key = b.input_name(input).unwrap();
        g.nodes.get_mut(&dst).unwrap().params.remove(key);
        key
    };
    g.links.retain(|l| l.dst != dst || l.inlet != inlet);
    g.links.push(Link {
        src,
        out,
        dst,
        inlet,
    });
    Ok(())
}

/// # Safety
/// See baku.h for string and output lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_shader_node_add(
    scene: u64,
    mat: u32,
    ty: *const c_char,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = pointer(out)?;
            let ty = unsafe { text(ty)? };
            let id = crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::shader_node_add(ctx, mat, &ty)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    film::edit(scene, |d| unsafe {
        pointer(out)?.write(add(graph(d, mat)?, &text(ty)?)?);
        Ok(())
    })
}

macro_rules! setter {
    ($name:ident,$t:ty,$value:ty,$convert:expr,$to_value:expr,$engine:ident) => {
        /// # Safety
        /// See baku.h. Socket name and any pointer value must be readable.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            scene: u64,
            mat: u32,
            id: u32,
            name: *const c_char,
            value: $t,
        ) -> BaStatus {
            if crate::engine::is_engine_scene(scene) {
                return boundary(|| {
                    let key = unsafe { text(name)? };
                    let value: $value = ($convert)(value)?;
                    crate::engine::with_engine(scene, |ctx| {
                        crate::engine::shader_ops::$engine(ctx, mat, id, &key, value)
                    })
                });
            }
            film::edit(scene, |d| {
                let key = unsafe { text(name)? };
                let value: $value = ($convert)(value)?;
                let value: Value = ($to_value)(value);
                set(graph(d, mat)?, id, &key, value)
            })
        }
    };
}
setter!(
    ba_shader_set_float,
    f32,
    f32,
    |x: f32| x
        .is_finite()
        .then_some(x)
        .ok_or_else(|| invalid("nonfinite float")),
    Value::F32,
    shader_set_float
);
setter!(
    ba_shader_set_int,
    i32,
    i32,
    |x: i32| -> Result<i32> { Ok(x) },
    Value::I32,
    shader_set_int
);
setter!(
    ba_shader_set_bool,
    u32,
    bool,
    |x: u32| (x <= 1)
        .then_some(x == 1)
        .ok_or_else(|| invalid("expected boolean")),
    Value::Bool,
    shader_set_bool
);
setter!(
    ba_shader_set_vec,
    *const f32,
    [f32; 3],
    |p: *const f32| {
        let v = unsafe { pointer(p.cast_mut().cast::<[f32; 3]>())?.read() };
        v.into_iter()
            .all(f32::is_finite)
            .then_some(v)
            .ok_or_else(|| invalid("nonfinite vector"))
    },
    Value::F3,
    shader_set_vec
);

/// # Safety
/// See baku.h. Socket name and string value must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_shader_set_str(
    scene: u64,
    mat: u32,
    id: u32,
    name: *const c_char,
    value: *const c_char,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let key = unsafe { text(name)? };
            let value = unsafe { text(value)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::shader_set_str(ctx, mat, id, &key, &value)
            })
        });
    }
    film::edit(scene, |d| {
        let key = unsafe { text(name)? };
        let value = Value::Str(unsafe { text(value)? });
        set(graph(d, mat)?, id, &key, value)
    })
}

/// # Safety
/// path is a readable UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_shader_set_image(
    scene: u64,
    mat: u32,
    id: u32,
    path: *const c_char,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let path = unsafe { text(path)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::shader_set_image(ctx, mat, id, &path)
            })
        });
    }
    film::edit(scene, |d| {
        let ty = node(graph(d, mat)?, id)?.ty;
        let bytes = fs::read(unsafe { path_text(path)? }).map_err(io)?;
        let (key, data) = match ty {
            "ies_light" => ("ies", [b"BAIES001".as_slice(), &bytes].concat()),
            "image_texture" | "environment_texture" => ("filename", bytes),
            _ => return Err(invalid("not an image or IES node")),
        };
        let hash = d
            .textures
            .assets
            .intern_encoded(vec![data.into()])
            .map_err(engine)?;
        set(graph(d, mat)?, id, key, Value::Asset(hash))
    })
}

// Arbitrary stop list -> the worker's canonical 257-sample RGBA LUT.
pub(super) fn ramp(pos: &[f32], rgba: &[[f32; 4]]) -> Result<Vec<u8>> {
    if pos.is_empty()
        || pos.iter().any(|x| !(0.0..=1.).contains(x))
        || pos.windows(2).any(|w| w[0] > w[1])
        || !rgba.iter().flatten().all(|v| v.is_finite())
    {
        return Err(invalid(
            "expected sorted ramp positions [0,1] and finite RGBA",
        ));
    }
    let mut bytes = Vec::with_capacity(257 * 16);
    let mut j = 0;
    for i in 0..=256 {
        let x = i as f32 / 256.;
        while j < pos.len() && pos[j] <= x {
            j += 1
        }
        let color = if j == 0 {
            rgba[0]
        } else if j == pos.len() {
            rgba[j - 1]
        } else {
            let t = (x - pos[j - 1]) / (pos[j] - pos[j - 1]);
            std::array::from_fn(|k| rgba[j - 1][k] * (1. - t) + rgba[j][k] * t)
        };
        bytes.extend(color.into_iter().flat_map(scene::color_bytes));
    }
    Ok(bytes)
}

/// # Safety
/// pos and rgba point to count positions and count RGBA tuples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_shader_set_ramp(
    scene: u64,
    mat: u32,
    id: u32,
    pos: *const f32,
    rgba: *const f32,
    count: usize,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let pos = unsafe { slice(pos, count)? };
            let rgba = unsafe { slice(rgba.cast::<[f32; 4]>(), count)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::shader_set_ramp(ctx, mat, id, pos, rgba)
            })
        });
    }
    film::edit(scene, |d| {
        let data = unsafe { ramp(slice(pos, count)?, slice(rgba.cast(), count)?)? };
        if matches!(
            node(graph(d, mat)?, id)?.ty,
            "rgb_curves" | "float_curve" | "vector_curves"
        ) {
            d.textures.curves.insert((mat as usize, id), data);
            return Ok(());
        }
        let hash = ba_data_abi::scene_graph::wire::slab_hash(13, 8, 16, 257, &data);
        set(graph(d, mat)?, id, "color_ramp", Value::Array(hash))?;
        d.textures.arrays.insert(hash, data);
        Ok(())
    })
}

/// # Safety
/// Both socket names are readable UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_shader_link(
    scene: u64,
    mat: u32,
    src: u32,
    out: *const c_char,
    dst: u32,
    input: *const c_char,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = unsafe { text(out)? };
            let input = unsafe { text(input)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::shader_link(ctx, mat, src, &out, dst, &input)
            })
        });
    }
    film::edit(scene, |d| unsafe {
        link(graph(d, mat)?, src, &text(out)?, dst, &text(input)?)
    })
}

/// # Safety
/// Both socket names are readable UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_shader_output(
    scene: u64,
    mat: u32,
    slot: *const c_char,
    src: u32,
    out: *const c_char,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let slot = unsafe { text(slot)? };
            let out = unsafe { text(out)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::shader_output(ctx, mat, &slot, src, &out)
            })
        });
    }
    unsafe { ba_shader_link(scene, mat, src, out, 0, slot) }
}

// Cycles curve nodes use a different wire container than RGB ramps. Keep
// editable sockets on the authoring node; lower only the exported copy to the
// same marker and factor/value links as ba-core's native material importer.
pub(super) fn publish(
    g: &MaterialGraph,
    mat: usize,
    textures: &scene::Textures,
    assets: &mut ba_data_abi::scene_graph::AssetIndex,
) -> anyhow::Result<MaterialGraph> {
    let mut graph = reachable(g);
    let curves: Vec<_> = graph
        .nodes
        .iter()
        .filter_map(|(&id, n)| {
            let kind = match n.ty {
                "rgb_curves" => 0u32,
                "vector_curves" => 1,
                "float_curve" => 2,
                _ => return None,
            };
            Some((id, kind))
        })
        .collect();
    for (id, kind) in curves {
        let n = graph.nodes.get_mut(&id).unwrap();
        let lo = match n.params.remove("min_x") {
            Some(Value::F32(v)) => v,
            _ => 0.,
        };
        let hi = match n.params.remove("max_x") {
            Some(Value::F32(v)) => v,
            _ => 1.,
        };
        anyhow::ensure!(lo < hi, "invalid shader curve interval");
        let extend = matches!(n.params.remove("extrapolate"), Some(Value::Bool(true)));
        let mut marker = b"BACRV001".to_vec();
        marker.extend(kind.to_le_bytes());
        marker.extend(u32::from(extend).to_le_bytes());
        marker.extend(scene::color_bytes(lo));
        marker.extend(scene::color_bytes(hi));
        let channels = if kind == 2 { 1 } else { 3 };
        if let Some(lut) = textures.curves.get(&(mat, id)) {
            for row in lut.as_chunks::<16>().0 {
                marker.extend(&row[..channels * 4]);
            }
        } else {
            for i in 0..=256 {
                let x = lo + (hi - lo) * (i as f32 / 256.);
                for _ in 0..channels {
                    marker.extend(scene::color_bytes(x));
                }
            }
        }
        n.ty = if kind == 2 { "mix_float" } else { "mix_color" };
        if let Some(v) = n.params.remove("value") {
            n.params.insert("a", v);
        }
        for l in &mut graph.links {
            if l.dst == id && l.inlet == "value" {
                l.inlet = "a";
            }
            if l.src == id {
                l.out = "result";
            }
        }
        let hash = assets.intern_encoded(vec![marker.into()])?;
        let texture =
            add(&mut graph, "environment_texture").map_err(|(_, e)| anyhow::anyhow!(e))?;
        graph.nodes.get_mut(&texture).unwrap().params.extend([
            ("filename", Value::Asset(hash)),
            ("colorspace", Value::Str("Linear".into())),
        ]);
        graph.links.push(Link {
            src: texture,
            out: if kind == 2 { "alpha" } else { "color" },
            dst: id,
            inlet: "b",
        });
    }
    Ok(graph)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_ramp_reaches_last_stop_and_preserves_alpha() {
        let pos: Vec<_> = (0..=4096).map(|i| i as f32 / 4096.).collect();
        let colors: Vec<_> = pos.iter().map(|&x| [x, 0., 1. - x, x * x]).collect();
        let bytes = ramp(&pos, &colors).unwrap();
        let floats: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(&floats[512..516], &[0.5, 0., 0.5, 0.25]);
        assert_eq!(&floats[1024..], &[1., 0., 0., 1.]);
        assert!(ramp(&[1., 0.], &[[0.; 4]; 2]).is_err());
    }

    #[test]
    fn switching_outputs_prunes_drafts_and_keeps_independent_volume() {
        let mut g = MaterialGraph::principled([1.; 3]);
        let unused = add(&mut g, "image_texture").unwrap();
        let hair = add(&mut g, "hair_bsdf").unwrap();
        let volume = add(&mut g, "volume_absorption").unwrap();
        link(&mut g, hair, "BSDF", 0, "surface").unwrap();
        link(&mut g, volume, "volume", 0, "volume").unwrap();
        let out = reachable(&g);
        assert!(!out.nodes.contains_key(&unused));
        assert_eq!(out.nodes.len(), 2);
        let (graph, strings) = out.encode().unwrap();
        let roundtrip = MaterialGraph::decode(&graph, &strings).unwrap();
        assert!(
            roundtrip
                .links
                .iter()
                .any(|l| l.inlet == "volume" && l.src == volume)
        );
        assert!(set(&mut g, hair, "component", Value::Str("invalid".into())).is_err());
        assert!(link(&mut g, hair, "BSDF", volume, "density").is_err());
        assert_eq!(out, reachable(&g));
    }

    #[test]
    fn socket_errors_name_node_type_id_and_valid_sockets() {
        let mut g = MaterialGraph::principled([0.8; 3]);
        let noise = add(&mut g, "noise").unwrap();
        let (_, out_err) = link(&mut g, noise, "value", 1, "roughness").unwrap_err();
        assert!(out_err.contains("noise_texture"), "{out_err}");
        assert!(out_err.contains(&format!("node {noise}")), "{out_err}");
        assert!(out_err.contains("fac"), "{out_err}");
        assert!(out_err.contains("color"), "{out_err}");

        let (_, in_err) = link(&mut g, noise, "fac", 1, "glossiness").unwrap_err();
        assert!(in_err.contains("principled_bsdf"), "{in_err}");
        assert!(in_err.contains("node 1"), "{in_err}");
        assert!(in_err.contains("roughness"), "{in_err}");
        assert!(in_err.contains("base_color"), "{in_err}");
    }
}
