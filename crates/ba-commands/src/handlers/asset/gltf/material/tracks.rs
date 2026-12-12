//! Bind KHR_animation_pointer targets to editable Blender material sockets.
//! Both directions use the same graph traversal. A texture can share a
//! Mapping node with other textures, even across material extensions.
use super::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(crate) enum Source {
    Scalar(R, f32),
    Inverse(R),
    Complement(R),
    Color(R),
    Base(Option<R>, Option<R>),
    Emission(Option<R>, Option<R>, bool),
    Transform(R, usize),
}
impl Source {
    fn sample(self) -> Result<Vec<f32>> {
        let color = |s: Option<R>| s.and_then(default_color).unwrap_or([1.; 3]);
        let scalar = |s: Option<R>| s.and_then(|v| v.num("default_value").ok()).unwrap_or(1.);
        Ok(match self {
            Self::Scalar(s, m) => vec![s.num("default_value")? * m],
            Self::Inverse(s) => {
                let n = s.num("default_value")?;
                vec![if n > 0. { 1. / n } else { 0. }]
            }
            Self::Complement(s) => vec![1. - s.num("default_value")?],
            Self::Color(s) => color(Some(s)).to_vec(),
            Self::Base(c, a) => {
                let mut v = color(c).to_vec();
                v.push(scalar(a));
                v
            }
            Self::Emission(c, s, strength) => {
                let rgb = color(c).map(|v| v * scalar(s));
                let max = rgb.into_iter().fold(1f32, f32::max);
                if strength {
                    vec![max]
                } else {
                    rgb.map(|v| v / max).to_vec()
                }
            }
            Self::Transform(n, i) => {
                let value = |key| {
                    input(n, key)
                        .ok_or("missing Mapping input")?
                        .array("default_value")
                };
                let scale = value("Scale")?;
                match i {
                    0 => {
                        let l = value("Location")?;
                        let angle = value("Rotation")?[2];
                        let (sin, cos) = angle.sin_cos();
                        vec![l[0] - scale[1] * sin, 1. - l[1] - scale[1] * cos]
                    }
                    1 => vec![value("Rotation")?[2]],
                    _ => scale[..2].to_vec(),
                }
            }
        })
    }
}

fn factor(s: R) -> Option<R> {
    if !is_linked(s) {
        return Some(s);
    }
    let feed = trace_back(s)?;
    match node_kind(feed.node).as_str() {
        "ShaderNodeValue" | "ShaderNodeRGB" => Some(feed.socket),
        "ShaderNodeMath" if feed.node.string("operation").ok()? == "MULTIPLY" => [1, 0]
            .into_iter()
            .filter_map(|i| input_at(feed.node, i))
            .find(|v| !is_linked(*v)),
        "ShaderNodeMix" => [7, 6]
            .into_iter()
            .filter_map(|i| input_at(feed.node, i))
            .find(|v| !is_linked(*v)),
        _ => None,
    }
}
pub(crate) struct Binding {
    pub path: String,
    pub source: Source,
    aliases: Vec<String>,
    samples: Vec<f32>,
}
#[derive(Default)]
struct Graph {
    fields: Vec<Binding>,
    maps: HashMap<(u64, usize), usize>,
}
impl Graph {
    fn add(&mut self, path: &str, source: Source) {
        self.fields.push(Binding {
            path: path.to_owned(),
            source,
            aliases: vec![],
            samples: vec![],
        });
    }
    fn scalar(&mut self, path: &str, s: Option<R>) {
        if let Some(s) = s.and_then(factor) {
            self.add(path, Source::Scalar(s, 1.));
        }
    }
    fn texture(&mut self, tree: R, path: &str, s: Option<R>) {
        let Some(mapping) = s
            .and_then(find_texture)
            .and_then(|n| mapping(n, Some(tree)))
        else {
            return;
        };
        for (component, key) in ["offset", "rotation", "scale"].iter().enumerate() {
            let path = format!("{path}/extensions/KHR_texture_transform/{key}");
            let id = (mapping.0.to_bits(), component);
            if let Some(&idx) = self.maps.get(&id) {
                self.fields[idx].aliases.push(path);
            } else {
                self.maps.insert(id, self.fields.len());
                self.add(&path, Source::Transform(mapping, component));
            }
        }
    }
    fn normal(&mut self, path: &str, s: Option<R>) {
        if let Some(n) = s.and_then(|s| find_back(s, "ShaderNodeNormalMap")) {
            self.scalar(&format!("{path}/scale"), input(n, "Strength"));
        }
    }
}

pub(crate) fn bindings(tree: R) -> Vec<Binding> {
    let mut graph = Graph::default();
    let g = &mut graph;
    let p = surface_shaders(tree).0;
    let socket = |name| p.and_then(|p| input(p, name));
    let settings = |name| gltf_socket(tree, name);
    let ext = |extension: &str, key: &str| format!("extensions/KHR_materials_{extension}/{key}");
    let pbr = |key: &str| format!("pbrMetallicRoughness/{key}");
    let normal = socket("Normal");
    g.texture(tree, "normalTexture", normal);
    g.normal("normalTexture", normal);
    let occlusion = settings("Occlusion");
    if let Some(mix) = occlusion
        .and_then(trace_back)
        .filter(|f| node_kind(f.node) == "ShaderNodeMix")
        && let Some(s) = input_at(mix.node, 0)
    {
        g.add(
            "occlusionTexture/strength",
            if input_at(mix.node, 6).is_some_and(is_linked) {
                Source::Complement(s)
            } else {
                Source::Scalar(s, 1.)
            },
        );
    }
    g.texture(tree, "occlusionTexture", occlusion);
    if let Some(c) = socket("Emission Color") {
        let color = factor(c);
        let strength = socket("Emission Strength").and_then(factor);
        g.add("emissiveFactor", Source::Emission(color, strength, false));
        g.add(
            &ext("emissive_strength", "emissiveStrength"),
            Source::Emission(color, strength, true),
        );
        g.texture(tree, "emissiveTexture", Some(c));
    }
    let coat = |key: &str| ext("clearcoat", key);
    g.scalar(&coat("clearcoatFactor"), socket("Coat Weight"));
    g.scalar(&coat("clearcoatRoughnessFactor"), socket("Coat Roughness"));
    g.texture(tree, &coat("clearcoatTexture"), socket("Coat Weight"));
    g.texture(
        tree,
        &coat("clearcoatRoughnessTexture"),
        socket("Coat Roughness"),
    );
    g.normal(&coat("clearcoatNormalTexture"), socket("Coat Normal"));
    g.texture(tree, &coat("clearcoatNormalTexture"), socket("Coat Normal"));
    g.scalar(
        &ext("transmission", "transmissionFactor"),
        socket("Transmission Weight"),
    );
    g.texture(
        tree,
        &ext("transmission", "transmissionTexture"),
        socket("Transmission Weight"),
    );
    if let Some(volume) = sockets(tree, "nodes")
        .into_iter()
        .find(|n| node_kind(*n) == "ShaderNodeVolumeAbsorption")
    {
        if let Some(s) = input(volume, "Color") {
            g.add(&ext("volume", "attenuationColor"), Source::Color(s));
        }
        if let Some(s) = input(volume, "Density") {
            g.add(&ext("volume", "attenuationDistance"), Source::Inverse(s));
        }
    }
    g.scalar(&ext("volume", "thicknessFactor"), settings("Thickness"));
    g.texture(
        tree,
        &ext("volume", "thicknessTexture"),
        settings("Thickness"),
    );
    if let Some(s) = socket("Specular IOR Level").and_then(factor) {
        g.add(&ext("specular", "specularFactor"), Source::Scalar(s, 2.));
    }
    g.texture(
        tree,
        &ext("specular", "specularTexture"),
        socket("Specular IOR Level"),
    );
    if let Some(s) = socket("Specular Tint").and_then(factor) {
        g.add(&ext("specular", "specularColorFactor"), Source::Color(s));
    }
    g.texture(
        tree,
        &ext("specular", "specularColorTexture"),
        socket("Specular Tint"),
    );
    if let Some(s) = socket("Sheen Tint").and_then(factor) {
        g.add(&ext("sheen", "sheenColorFactor"), Source::Color(s));
    }
    g.texture(
        tree,
        &ext("sheen", "sheenColorTexture"),
        socket("Sheen Tint"),
    );
    g.scalar(
        &ext("sheen", "sheenRoughnessFactor"),
        socket("Sheen Roughness"),
    );
    g.texture(
        tree,
        &ext("sheen", "sheenRoughnessTexture"),
        socket("Sheen Roughness"),
    );
    g.scalar(
        &ext("anisotropy", "anisotropyStrength"),
        socket("Anisotropic"),
    );
    if let Some(s) = socket("Anisotropic Rotation") {
        let path = ext("anisotropy", "anisotropyRotation");
        if !is_linked(s) {
            g.add(&path, Source::Scalar(s, 1.));
        } else if let Some(add) = find_back_math(s, "ADD")
            && let Some(s) = [1, 0]
                .into_iter()
                .filter_map(|i| input_at(add, i))
                .find(|s| !is_linked(*s))
        {
            g.add(&path, Source::Scalar(s, 1.));
        }
    }
    g.texture(
        tree,
        &ext("anisotropy", "anisotropyTexture"),
        socket("Anisotropic"),
    );
    let iri = |key: &str| ext("iridescence", key);
    g.scalar(&iri("iridescenceIor"), socket("Thin Film IOR"));
    g.scalar(&iri("iridescenceFactor"), settings("Iridescence Factor"));
    g.texture(
        tree,
        &iri("iridescenceTexture"),
        settings("Iridescence Factor"),
    );
    let film = socket("Thin Film Thickness");
    let mix = film
        .and_then(trace_back)
        .filter(|f| node_kind(f.node) == "ShaderNodeMix");
    g.scalar(
        &iri("iridescenceThicknessMaximum"),
        mix.as_ref().and_then(|f| input_at(f.node, 3)).or(film),
    );
    if mix.is_some() {
        g.scalar(
            &iri("iridescenceThicknessMinimum"),
            settings("Iridescence Thickness Minimum"),
        );
    }
    g.texture(tree, &iri("iridescenceThicknessTexture"), film);
    g.scalar(&ext("dispersion", "dispersion"), settings("Dispersion"));
    g.scalar(&ext("ior", "ior"), socket("IOR"));
    let base = socket("Base Color").or_else(|| unlit_surface(tree));
    let alpha = socket("Alpha").or_else(|| {
        let n = trace_back(input(active_output(tree)?, "Surface")?)?.node;
        (node_kind(n) == "ShaderNodeMixShader")
            .then(|| input_at(n, 0))
            .flatten()
    });
    g.texture(tree, &pbr("baseColorTexture"), base);
    if let Some(compare) = alpha.and_then(|s| find_back_math(s, "LESS_THAN")) {
        g.scalar("alphaCutoff", input_at(compare, 1));
    }
    g.add(
        &pbr("baseColorFactor"),
        Source::Base(base.and_then(factor), alpha.and_then(factor)),
    );
    g.texture(
        tree,
        &pbr("metallicRoughnessTexture"),
        socket("Metallic")
            .filter(|s| is_linked(*s))
            .or_else(|| socket("Roughness")),
    );
    g.scalar(&pbr("metallicFactor"), socket("Metallic"));
    g.scalar(&pbr("roughnessFactor"), socket("Roughness"));
    graph.fields
}
fn find_back_math(socket: R, op: &str) -> Option<R> {
    let mut stack = vec![socket];
    for _ in 0..MAX_STEPS {
        let Some(s) = stack.pop() else { break };
        let Some(f) = trace_back(s) else { continue };
        if node_kind(f.node) != "ShaderNodeMath" {
            continue;
        }
        if f.node.string("operation").ok()? == op {
            return Some(f.node);
        }
        stack.extend(
            sockets(f.node, "inputs")
                .into_iter()
                .filter(|s| is_linked(*s)),
        );
    }
    None
}
pub(crate) fn animate(doc: &mut Doc, engine: &blender_sys::BlenderEngine, scene: R) -> Result<()> {
    let mut tracks = vec![];
    let materials = R::data()?.ptr("materials")?;
    for (id, m) in doc.root["materials"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let Some(name) = m["name"].as_str() else {
            continue;
        };
        let Some(mat) = materials.named(name)? else {
            continue;
        };
        let Some(tree) = mat.opt("node_tree")? else {
            continue;
        };
        if tree.opt("animation_data")?.is_none() {
            continue;
        }
        tracks.push((id, name.to_owned(), bindings(tree)));
    }
    if tracks.is_empty() {
        return Ok(());
    }
    let start = scene.int("frame_start")?;
    let end = scene.int("frame_end")?;
    let fps = super::super::animation::frames_per_second(scene);
    let step = doc
        .setting("export_frame_step", "1")
        .parse::<usize>()
        .unwrap_or(1)
        .clamp(1, 120);
    let mut times = vec![];
    for frame in (start..=end).step_by(step) {
        engine.scene_set_frame(frame).map_err(|e| e.message)?;
        times.push((frame - start.min(0)) as f32 / fps);
        for (_, _, fields) in &mut tracks {
            for field in fields {
                field.samples.extend(field.source.sample()?);
            }
        }
    }
    if times.is_empty() {
        return Ok(());
    }
    let mut outputs = HashMap::new();
    let mut channels = vec![];
    let mut samplers = vec![];
    let mut clip = String::new();
    let mut input = doc
        .animation_times
        .get(&times.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        .copied();
    let mut extensions = HashSet::new();
    let mut animated = HashSet::new();
    for (id, name, fields) in tracks {
        for field in fields {
            let values = &field.samples;
            let width = values.len() / times.len();
            if width == 0 || values.chunks_exact(width).all(|v| v == &values[..width]) {
                continue;
            }
            // Blender names the merged scene clip before removing inactive
            // extension channels, including dispersion without a volume.
            clip.clone_from(&name);
            let kind = ["", "SCALAR", "VEC2", "VEC3", "VEC4"][width];
            let path = &field.path;
            if path.ends_with("/baseColorFactor") {
                let m = &mut doc.root["materials"][id];
                if values.as_chunks::<4>().0.iter().any(|v| v[3] != values[3]) {
                    m["alphaMode"] = json!("BLEND");
                    m.as_object_mut().unwrap().remove("alphaCutoff");
                }
                if m["alphaMode"] == "BLEND"
                    && m["pbrMetallicRoughness"]["baseColorFactor"].is_null()
                    && !doc.settings["export_convert_animation_pointer"]
                        .as_bool()
                        .unwrap_or(false)
                {
                    m["pbrMetallicRoughness"]["baseColorFactor"] = json!(&values[..4]);
                }
            }
            if input.is_none() {
                input = Some(doc.floats("SCALAR", &times, true, false)?);
            }
            for (i, path) in std::iter::once(path).chain(&field.aliases).enumerate() {
                let input = if i == 0 {
                    input.unwrap()
                } else {
                    doc.floats("SCALAR", &times, true, false)?
                };
                let key = (kind, values.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                let output = if i == 0
                    && let Some(&out) = outputs.get(&key)
                {
                    out
                } else {
                    let out = doc.floats(kind, values, false, false)?;
                    if i == 0 {
                        outputs.insert(key, out);
                    }
                    out
                };
                if let Some(ext) = path
                    .strip_prefix("extensions/")
                    .and_then(|p| p.split('/').next())
                {
                    if ext == "KHR_materials_iridescence"
                        && !doc.root["materials"][id]["extensions"][ext].is_object()
                    {
                        continue;
                    }
                    if ext == "KHR_materials_dispersion"
                        && !doc.root["materials"][id]["extensions"][ext].is_object()
                    {
                        samplers
                            .push(json!({"input":input,"output":output,"interpolation":"LINEAR"}));
                        continue;
                    }
                    extensions.insert(ext.to_owned());
                    animated.insert((id, ext.to_owned()));
                }
                let pointer = format!("/materials/{id}/{path}");
                channels.push(json!({"sampler":samplers.len(),"target":{"path":"pointer","extensions":{"KHR_animation_pointer":{"pointer":pointer}}}}));
                samplers.push(json!({"input":input,"output":output,"interpolation":"LINEAR"}));
            }
        }
    }
    if !channels.is_empty() {
        for ext in [
            "KHR_materials_clearcoat",
            "KHR_materials_transmission",
            "KHR_materials_emissive_strength",
            "KHR_materials_specular",
            "KHR_materials_anisotropy",
            "KHR_materials_ior",
        ] {
            if !extensions.contains(ext) {
                continue;
            }
            doc.extension(ext);
            for m in doc.root["materials"].as_array_mut().unwrap() {
                if m["extensions"].get("KHR_materials_unlit").is_none()
                    && m["extensions"].get(ext).is_none()
                {
                    m["extensions"][ext] = json!({});
                }
            }
        }
        for ext in ["KHR_materials_dispersion", "KHR_materials_iridescence"] {
            let mut used = false;
            for (idx, m) in doc.root["materials"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                if m["extensions"][ext]
                    .as_object()
                    .is_some_and(|e| e.is_empty())
                    && !(ext == "KHR_materials_dispersion" && extensions.contains(ext))
                    && !animated.contains(&(idx, ext.to_owned()))
                {
                    m["extensions"].as_object_mut().unwrap().remove(ext);
                }
                used |= m["extensions"].get(ext).is_some();
            }
            if !used
                && let Some(used) = doc
                    .root
                    .get_mut("extensionsUsed")
                    .and_then(Value::as_array_mut)
            {
                used.retain(|v| v != ext);
            }
        }
        doc.extension("KHR_animation_pointer");
        doc.push(
            "animations",
            json!({"name":clip,"channels":channels,"samplers":samplers}),
        );
    }
    Ok(())
}
