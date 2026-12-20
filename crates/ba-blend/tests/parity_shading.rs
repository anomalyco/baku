//! P-PB-5: randomized shading scene parity through the public writer and typed extractors.
use ba_blend::{
    Blend, Compression,
    material::SocketValue,
    writer::{Geometry, MeshObject, Scene, Shader, Transform},
};
use std::env;

struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(if seed == 0 { 0x9e37_79b9 } else { seed })
    }

    fn next_u32(&mut self) -> u32 {
        let mut state = self.0;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        self.0 = state;
        state
    }

    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_215.0
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn rgb(&mut self) -> [f32; 3] {
        [self.unit(), self.unit(), self.unit()]
    }

    fn transform(&mut self) -> Transform {
        Transform {
            location: [
                self.range(-4.0, 4.0),
                self.range(-4.0, 4.0),
                self.range(0.5, 6.0),
            ],
            rotation: [
                self.range(-1.5, 1.5),
                self.range(-1.5, 1.5),
                self.range(-1.5, 1.5),
            ],
            scale: [
                self.range(0.25, 2.0),
                self.range(0.25, 2.0),
                self.range(0.25, 2.0),
            ],
        }
    }
}

fn assert_vec_finite(values: &[f32], what: &str) {
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{what} contains a non-finite value: {values:?}"
    );
}

fn assert_socket_finite(socket: &ba_blend::material::Socket) {
    match socket.default_value() {
        SocketValue::Float(value) => assert_vec_finite(&[*value], "socket float"),
        SocketValue::Vector(value) | SocketValue::Color(value) => {
            assert_vec_finite(value, "socket vector")
        }
        SocketValue::None
        | SocketValue::Int(_)
        | SocketValue::Bool(_)
        | SocketValue::String(_)
        | SocketValue::Image(_)
        | SocketValue::Object(_)
        | SocketValue::Material(_)
        | SocketValue::Texture(_)
        | SocketValue::Menu(_) => {}
    }
}

#[test]
fn shading() {
    let seed = env::var("BLEND_CASE")
        .unwrap_or_default()
        .parse::<u32>()
        .unwrap_or(42);
    let mut rng = Rng::new(seed);

    let material_count = 1 + (rng.next_u32() % 3) as usize;
    let names = ["Glaze", "Backing", "Coat"];
    let mut materials = Vec::with_capacity(material_count);
    for name in &names[..material_count] {
        materials.push(Shader {
            name: (*name).to_owned(),
            base_color: [rng.unit(), rng.unit(), rng.unit(), rng.unit()],
            roughness: rng.unit(),
            metallic: rng.unit(),
            bump_strength: rng.range(0.0, 2.0),
            noise_scale: rng.range(0.1, 25.0),
            ..Default::default()
        });
    }

    let camera = rng.transform();
    let light = rng.transform();
    let lens = rng.range(18.0, 85.0);
    let energy = rng.range(10.0, 5000.0);
    let light_color = rng.rgb();
    let world_color = rng.rgb();
    let scene = Scene {
        materials,
        meshes: vec![MeshObject {
            name: "Panel".into(),
            transform: Transform::default(),
            geometry: Geometry {
                positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]],
                face_offsets: vec![0, 3],
                corner_verts: vec![0, 1, 2],
                material_indices: vec![(seed as usize % material_count) as i32],
                ..Default::default()
            },
        }],
        camera: camera.clone(),
        lens,
        light: light.clone(),
        energy,
        light_color,
        world_color,
    };

    let compression = if seed & 1 == 0 {
        Compression::Raw
    } else {
        Compression::Zstd
    };
    let bytes = scene.encode(compression).unwrap();
    let file = Blend::parse(&bytes).unwrap();
    variants(&file, seed, scene.materials[0].bump_strength);

    // Typed materials and all supported shader node parameters round-trip.
    let extracted: Vec<_> = file.materials().collect();
    assert_eq!(extracted.len(), scene.materials.len());
    for (material, shader) in extracted.iter().zip(&scene.materials) {
        assert_eq!(material.name, shader.name);
        assert_eq!(material.r, shader.base_color[0]);
        assert_eq!(material.g, shader.base_color[1]);
        assert_eq!(material.b, shader.base_color[2]);
        assert_eq!(material.a, shader.base_color[3]);
        assert_eq!(material.base_color(), shader.base_color);
        assert_eq!(material.roughness, shader.roughness);
        assert_eq!(material.metallic, shader.metallic);
        assert!(material.use_nodes);
        assert_vec_finite(&material.base_color(), "material base color");

        let tree = material.node_tree().expect("material node tree");
        let names: Vec<&str> = tree.nodes.iter().map(|node| node.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Material Output",
                "Principled BSDF",
                "Noise Texture",
                "Color Ramp",
                "Bump",
            ]
        );
        let idnames: Vec<&str> = tree.nodes.iter().map(|node| node.idname.as_str()).collect();
        assert_eq!(
            idnames,
            [
                "ShaderNodeOutputMaterial",
                "ShaderNodeBsdfPrincipled",
                "ShaderNodeTexNoise",
                "ShaderNodeValToRGB",
                "ShaderNodeBump",
            ]
        );
        for node in &tree.nodes {
            assert_vec_finite(&node.location, "node location");
            assert!(node.width.is_finite());
            assert!(node.height.is_finite());
            for socket in node.inputs.iter().chain(&node.outputs) {
                assert_socket_finite(socket);
            }
        }

        let bsdf = tree.bsdf().expect("Principled BSDF");
        assert_eq!(bsdf.base_color, shader.base_color);
        assert_eq!(bsdf.roughness, shader.roughness);
        assert_eq!(bsdf.metallic, shader.metallic);
        assert_eq!(bsdf.ior, 1.5);
        assert_eq!(bsdf.alpha, 1.0);
        assert_eq!(bsdf.weight, 0.0);
        assert_eq!(bsdf.specular_ior_level, 0.5);
        assert_eq!(bsdf.subsurface_scale, 0.005);
        assert_eq!(bsdf.subsurface_ior, 1.4);
        assert_eq!(bsdf.transmission_dispersion_abbe_number, 20.0);
        assert_eq!(bsdf.coat_roughness, 0.03);
        assert_eq!(bsdf.coat_ior, 1.5);
        assert_eq!(bsdf.sheen_roughness, 0.5);
        assert_eq!(bsdf.thin_film_ior, 1.33);
        assert!(!bsdf.input("Base Color").unwrap().is_linked());
        assert!(bsdf.input("Normal").unwrap().is_linked());

        let noise = tree
            .node_by_idname("ShaderNodeTexNoise")
            .and_then(|node| node.noise())
            .expect("Noise Texture typed data");
        assert_eq!(noise.name, "Noise Texture");
        assert_eq!(noise.scale, shader.noise_scale);
        assert_eq!(noise.detail, 2.0);
        assert_eq!(noise.roughness, 0.5);
        assert_eq!(noise.lacunarity, 2.0);
        assert_eq!(noise.gain, 1.0);
        assert_vec_finite(&noise.vector, "noise vector");

        let ramp_node = tree.node_by_idname("ShaderNodeValToRGB").unwrap();
        let ramp = ramp_node.color_ramp().expect("Color Ramp typed data");
        assert_eq!(ramp.name, "Color Ramp");
        assert_eq!(ramp.interpolation_name(), "Linear");
        assert_eq!(ramp.color_mode_name(), "RGB");
        for stop in &ramp.stops {
            assert!(stop.pos.is_finite());
            assert_vec_finite(&stop.color, "ramp stop color");
        }
        let ramp_color = ramp_node.output("Color").expect("ramp Color output");
        assert_eq!(ramp_color.color(), [0.8, 0.8, 0.8, 1.0]);
        assert_eq!(ramp_node.input("Fac").unwrap().float(), 0.5);
        assert!(ramp_node.input("Fac").unwrap().is_linked());

        let bump = tree
            .node_by_idname("ShaderNodeBump")
            .and_then(|node| node.bump())
            .expect("Bump typed data");
        assert_eq!(bump.name, "Bump");
        assert_eq!(bump.strength, shader.bump_strength);
        assert_eq!(bump.distance, 0.001);
        assert_eq!(bump.filter_width, 0.1);
        assert!(!bump.invert);
        assert_vec_finite(&bump.normal, "bump normal");
        assert!(
            tree.node_by_idname("ShaderNodeBump")
                .unwrap()
                .input("Height")
                .unwrap()
                .is_linked()
        );

        let expected_links = [
            ("Principled BSDF", "BSDF", "Material Output", "Surface"),
            ("Noise Texture", "Factor", "Color Ramp", "Factor"),
            ("Color Ramp", "Color", "Bump", "Height"),
            ("Bump", "Normal", "Principled BSDF", "Normal"),
        ];
        assert_eq!(tree.links.len(), expected_links.len());
        for (link, (from_node, from_socket, to_node, to_socket)) in
            tree.links.iter().zip(expected_links)
        {
            assert_eq!(link.from_node_name, from_node);
            assert_eq!(link.from_socket_name, from_socket);
            assert_eq!(link.to_node_name, to_node);
            assert_eq!(link.to_socket_name, to_socket);
            assert!(!link.muted);
            let source = tree
                .node(from_node)
                .and_then(|node| node.output(from_socket))
                .expect("source socket");
            let target = tree
                .node(to_node)
                .and_then(|node| node.input(to_socket))
                .expect("target socket");
            assert_eq!(link.from_socket, source.old);
            assert_eq!(link.to_socket, target.old);
            assert!(source.is_linked());
            assert!(target.is_linked());
        }
    }

    // Perspective camera parameters and transform.
    let cameras: Vec<_> = file.cameras().collect();
    assert_eq!(cameras.len(), 1);
    let cam = &cameras[0];
    assert_eq!(cam.name, "Camera");
    assert_eq!(cam.kind, "PERSP");
    assert_eq!(cam.camera_type, 0);
    assert!(!cam.is_ortho());
    assert_eq!(cam.lens, lens);
    assert_vec_finite(&[cam.lens, cam.ortho_scale], "camera lens");
    assert_vec_finite(
        &[
            cam.sensor_x,
            cam.sensor_y,
            cam.shift_x,
            cam.shift_y,
            cam.clip_start,
            cam.clip_end,
            cam.focus_distance,
            cam.aperture_fstop,
            cam.aperture_rotation,
            cam.aperture_ratio,
        ],
        "camera fields",
    );

    // Point light parameters and transform.
    let lights: Vec<_> = file.lights().collect();
    assert_eq!(lights.len(), 1);
    let lamp = &lights[0];
    assert_eq!(lamp.name, "Light");
    assert_eq!(lamp.kind, "POINT");
    assert!(lamp.is_point());
    assert!(!lamp.is_sun());
    assert!(!lamp.is_spot());
    assert!(!lamp.is_area());
    assert_eq!(lamp.energy, energy);
    assert_eq!(lamp.color, light_color);
    assert_eq!(lamp.rgb, light_color);
    assert_vec_finite(
        &[
            lamp.energy,
            lamp.exposure,
            lamp.temperature,
            lamp.r,
            lamp.g,
            lamp.b,
            lamp.radius,
            lamp.spot_size,
            lamp.spot_blend,
            lamp.sun_angle,
            lamp.area_size_x,
            lamp.area_size_y,
            lamp.area_size_z,
            lamp.area_spread,
        ],
        "light fields",
    );

    // Objects reference their data and material slots resolve in order.
    let camera_object = file
        .objects()
        .find(|object| object.name == "Camera")
        .expect("camera object");
    assert_eq!(camera_object.data_name.as_deref(), Some("Camera"));
    assert_eq!(camera_object.loc, camera.location);
    assert_eq!(camera_object.rot, camera.rotation);
    assert_eq!(camera_object.scale, camera.scale);
    assert_vec_finite(&camera_object.matrix_world.concat(), "camera matrix");

    let light_object = file
        .objects()
        .find(|object| object.name == "Light")
        .expect("light object");
    assert_eq!(light_object.data_name.as_deref(), Some("Light"));
    assert_eq!(light_object.loc, light.location);
    assert_eq!(light_object.rot, light.rotation);
    assert_eq!(light_object.scale, light.scale);
    assert_vec_finite(&light_object.matrix_world.concat(), "light matrix");

    let panel = file
        .objects()
        .find(|object| object.name == "Panel")
        .expect("mesh object");
    assert_eq!(panel.material_slots.len(), scene.materials.len());
    for (slot, shader) in panel.material_slots.iter().zip(&scene.materials) {
        assert!(!slot.is_empty());
        assert_eq!(slot.name, shader.name);
    }

    // World color reaches the typed world view.
    let world = file.worlds().next().expect("world");
    assert_eq!(world.color, world_color);
    assert_vec_finite(&world.color, "world color");
}

// The writer creates a perspective camera and point light. Exercise the other
// variants and two extra node storage records through the file's own SDNA.
fn variants(file: &Blend<'_>, seed: u32, factor: f32) {
    let mut raw = file.as_bytes().to_vec();
    let camera = file.ids("CA").next().unwrap();
    let light = file.ids("LA").next().unwrap();
    let lt = [0, 1, 2, 4][(seed as usize >> 1) & 3];
    let scale = 1. + factor;
    let shader = file.materials().next().unwrap();
    let tree = shader.node_tree().unwrap();
    let image = tree.node_by_idname("ShaderNodeTexNoise").unwrap();
    let mix = tree.node_by_idname("ShaderNodeBump").unwrap();
    let mut patch = |old, key: &str, data: &[u8]| {
        let f = file.get(old).unwrap().field(key).unwrap();
        let start = file.block(old).unwrap().start + f.offset();
        let dst = &mut raw[start..start + f.bytes().len()];
        dst.fill(0);
        dst[..data.len()].copy_from_slice(data);
    };
    patch(camera.old(), "type", &[1]);
    patch(camera.old(), "ortho_scale", &scale.to_le_bytes());
    patch(light.old(), "type", &[lt]);
    patch(image.old, "idname", b"ShaderNodeTexImage");
    patch(image.old, "storage", &0x8050_u64.to_le_bytes());
    patch(mix.old, "idname", b"ShaderNodeMix");
    patch(mix.old, "storage", &0x8060_u64.to_le_bytes());
    patch(
        mix.input("Strength").unwrap().old,
        "identifier",
        b"Factor_Float",
    );
    let mut storage = Vec::new();
    for (old, ty, field, value) in [
        (0x8050, "NodeTexImage", "interpolation", (seed >> 3) % 4),
        (0x8060, "NodeShaderMix", "blend_type", (seed >> 5) % 8),
    ] {
        let dna = file.dna();
        let sdna = dna.find(ty).unwrap();
        let len = dna.structure(sdna).unwrap().size;
        let block = ba_blend::Block {
            code: *b"DATA",
            old,
            sdna,
            count: 1,
            len,
            start: 0,
        };
        storage.extend(block.encode(file.header()).unwrap());
        let start = storage.len();
        storage.resize(start + len, 0);
        let offset = dna.field(sdna, field).unwrap().offset;
        storage[start + offset] = value as u8;
    }
    let insert = file.block(image.old).unwrap().start - file.header().block_size();
    raw.splice(insert..insert, storage);
    let edited = Blend::parse(&raw).unwrap();
    let cam = edited.cameras().next().unwrap();
    assert!(cam.is_ortho());
    assert_eq!(cam.ortho_scale, scale);
    let lamp = edited.lights().next().unwrap();
    assert_eq!(lamp.ty.raw(), i32::from(lt));
    assert_eq!(
        lamp.kind,
        ["POINT", "SUN", "SPOT", "AREA"][(seed as usize >> 1) & 3]
    );
    let material = edited.materials().next().unwrap();
    let graph = material.node_tree().unwrap();
    assert_eq!(graph.links.len(), tree.links.len());
    let image = graph
        .node_by_idname("ShaderNodeTexImage")
        .unwrap()
        .image()
        .unwrap();
    assert_eq!(image.interpolation, ((seed >> 3) % 4) as i32);
    let mix = graph
        .node_by_idname("ShaderNodeMix")
        .unwrap()
        .mix()
        .unwrap();
    assert_eq!(mix.factor, factor);
    assert_eq!(mix.blend_type, ((seed >> 5) % 8) as i32);
}
