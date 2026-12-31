//! Run against ba-core's private importer, including real SDNA namespaces.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track7b() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--lib",
                "pbt_parity_track7b"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    use super::super::*;
    use ba_data_abi::blend::Block;

    const N: usize = 1024;
    const SOURCE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");

    struct Rng(u32);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / 16777216.
        }
    }

    // Insert whole BHeads before ENDB, preserving the fixture's 5.3 DNA.
    // DATA must immediately follow the ID that owns its pointer namespace.
    struct Fixture {
        file: Blend<'static>,
        bytes: Vec<u8>,
    }
    impl Fixture {
        fn new() -> Result<Self> {
            let file = Blend::parse(SOURCE)?;
            let end = file.as_bytes().len() - file.header().block_size();
            let bytes = file.as_bytes()[..end].to_vec();
            Ok(Self { file, bytes })
        }
        fn block(&mut self, code: &[u8; 4], old: u64, ty: &str, count: usize) -> Result<()> {
            let sdna = if ty.is_empty() {
                0
            } else {
                self.file.dna().find(ty).context("type")?
            };
            let (len, count) = if sdna == 0 {
                (count, 1)
            } else {
                (self.file.dna().structure(sdna).unwrap().size * count, count)
            };
            self.bytes.extend(
                Block {
                    code: *code,
                    old,
                    sdna,
                    count,
                    len,
                    start: 0,
                }
                .encode(self.file.header())?,
            );
            self.bytes.resize(self.bytes.len() + len, 0);
            Ok(())
        }
        fn build(mut self) -> Result<Blend<'static>> {
            self.bytes.extend(
                &self.file.as_bytes()
                    [self.file.as_bytes().len() - self.file.header().block_size()..],
            );
            Ok(Blend::from_reader(self.bytes.as_slice(), 16 << 20)?)
        }
    }
    fn field(file: &mut Blend<'_>, old: u64, name: &str, bytes: &[u8]) -> Result<()> {
        let f = file
            .get(old)
            .context("block")?
            .field(name)
            .with_context(|| name.to_string())?;
        let at = f.offset();
        let n = f.bytes().len();
        let dst = &mut file.data_mut(old)?[at..at + n];
        dst.fill(0);
        dst[..bytes.len().min(n)].copy_from_slice(&bytes[..bytes.len().min(n)]);
        Ok(())
    }
    fn int(file: &mut Blend<'_>, old: u64, name: &str, value: u64) -> Result<()> {
        field(file, old, name, &value.to_le_bytes())
    }
    fn read(b: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
    }
    fn float(b: &[u8], i: usize) -> f32 {
        f32::from_bits(read(b, i))
    }
    fn material(file: &Blend<'_>, name: &str) -> Material {
        file.materials().find(|m| m.name == name).unwrap()
    }
    fn input(n: &mut BlenderNode, key: &str, v: SocketValue) {
        let mut socket = n.inputs[0].clone();
        socket.old = 10000 + n.inputs.len() as u64;
        socket.name = key.to_owned();
        socket.identifier = key.to_owned();
        socket.default = v;
        socket.linked = false;
        n.inputs.push(socket);
    }
    fn template(file: &Blend<'_>) -> BlenderNode {
        material(file, "BumpMat")
            .node_tree()
            .unwrap()
            .node_by_idname("ShaderNodeBsdfPrincipled")
            .unwrap()
            .clone()
    }

    #[test]
    fn p_pc_37_linked_material_group_and_image() -> Result<()> {
        use image::ImageEncoder;
        let mut rng = Rng(0x7b37);
        let dir = tempfile::tempdir()?;
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png).write_image(
            &[11, 53, 117, 255],
            1,
            1,
            image::ExtendedColorType::Rgba8,
        )?;
        let mut b = Fixture::new()?;
        b.block(b"IM\0\0", 1, "Image", 1)?;
        b.block(b"DATA", 2, "PackedFile", 1)?;
        b.block(b"DATA", 3, "", png.len())?;
        let mut child = b.build()?;
        field(&mut child, 1, "id.name", b"IMSwatch")?;
        int(&mut child, 1, "packedfile", 2)?;
        int(&mut child, 2, "data", 3)?;
        int(&mut child, 2, "size", png.len() as u64)?;
        child.data_mut(3)?.copy_from_slice(&png);
        let mut b = Fixture::new()?;
        b.block(b"LI\0\0", 1, "Library", 1)?;
        b.block(b"DATA", 2, "PackedFile", 1)?;
        b.block(b"DATA", 3, "", child.as_bytes().len())?;
        for id in 4..=6 {
            b.block(b"ID\0\0", id, "ID", 1)?;
        }
        let mut file = b.build()?;
        field(&mut file, 1, "name", b"//shading.blend")?;
        int(&mut file, 1, "packedfile", 2)?;
        int(&mut file, 2, "data", 3)?;
        int(&mut file, 2, "size", child.as_bytes().len() as u64)?;
        for (id, name) in [(4, "MAGrouped"), (5, "NTSurface"), (6, "IMSwatch")] {
            field(&mut file, id, "name", name.as_bytes())?;
            int(&mut file, id, "lib", 1)?;
        }
        let obj = file.objects().find(|o| o.name == "Original").unwrap();
        let mat = file.get(obj.data).unwrap().ptr("mat");
        file.data_mut(mat)?[..8].copy_from_slice(&4u64.to_le_bytes());
        let mut tree = material(&file, "Grouped").node_tree.unwrap();
        // Keep the disconnected group: it must not invalidate the linked instance.
        let instance = tree.node("Group.001").unwrap().clone();
        let default = child
            .get(instance.inputs[0].old)
            .unwrap()
            .ptr("default_value");
        let mut tex = template(&file);
        tex.idname = "ShaderNodeTexImage".into();
        tex.id = 6;
        tex.old = 0;
        tree.nodes.push(tex.clone());
        for i in 0..N {
            let rough = rng.unit();
            field(&mut child, default, "value", &rough.to_le_bytes())?;
            int(&mut child, 1, "alpha_mode", (i % 4) as u64)?;
            file.data_mut(3)?.copy_from_slice(child.as_bytes());
            let mut scene = Scene::default();
            linked_material::stage(&file, &mut scene, dir.path())?;
            let binding = scene
                .assets
                .0
                .values()
                .find(|v| v.starts_with(b"BALINK01"))
                .context("binding")?;
            let len = read(binding, 40) as usize;
            let id: [u8; 16] = binding[48 + len..64 + len].try_into()?;
            assert_eq!(
                scene.materials[&id].nodes[&1].params["roughness"],
                Value::F32(rough)
            );
            let outer = tree
                .nodes
                .iter_mut()
                .find(|n| n.old == instance.old)
                .unwrap();
            outer.id = 5;
            outer.inputs[0].default = SocketValue::Float(1. - rough);
            let sources = linked_material::Sources::for_tree(&file, dir.path(), &tree);
            let (owner, base, image) = sources.image(&file, 6).context("image")?;
            let h = crate::blend_bridge::image::texture(owner, base, image, &mut scene.assets)?;
            let asset = &scene.assets.0[&<[u8; 16]>::try_from(&h[..16])?];
            assert!(asset.ends_with(&png));
            assert_eq!(asset.starts_with(b"BAALPH01"), i % 4 >= 2);
            let g = graph(
                &file,
                &tree,
                &mut scene,
                dir.path(),
                "ShaderNodeOutputMaterial",
            )?
            .context("group")?;
            assert_eq!(g.nodes[&1].params["roughness"], Value::F32(1. - rough));
        }
        Ok(())
    }

    #[test]
    fn p_pc_38_volume_grid_transform_clipping() -> Result<()> {
        let mut rng = Rng(0x7b38);
        let mut b = Fixture::new()?;
        b.block(b"VO\0\0", 1, "Volume", 1)?;
        b.block(b"DATA", 2, "", 8)?;
        b.block(b"DATA", 3, "PackedFile", 1)?;
        b.block(b"DATA", 4, "", 16)?;
        let mut f = b.build()?;
        let m = material(&f, "BumpMat");
        let obj = f.objects().find(|o| o.name == "Original").unwrap().old;
        int(&mut f, obj, "type", 29)?;
        int(&mut f, obj, "data", 1)?;
        int(&mut f, 1, "mat", 2)?;
        int(&mut f, 1, "totcol", 1)?;
        f.data_mut(2)?.copy_from_slice(&m.old.to_le_bytes());
        int(&mut f, 1, "packedfile", 3)?;
        int(&mut f, 3, "data", 4)?;
        int(&mut f, 3, "size", 16)?;
        f.data_mut(4)?[..4].copy_from_slice(b" BDV");
        let mut node = template(&f);
        node.idname = "ShaderNodeVolumePrincipled".into();
        node.inputs.truncate(1);
        for i in 0..N {
            let clip = if i % 7 == 0 { -1. } else { rng.unit() };
            let step = 0.001 + rng.unit();
            let x = rng.unit() * 20. - 10.;
            let temperature = rng.unit() * 9000.;
            field(&mut f, obj, "loc", &x.to_le_bytes())?;
            field(&mut f, 1, "render.clipping", &clip.to_le_bytes())?;
            field(&mut f, 1, "render.step_size", &step.to_le_bytes())?;
            int(&mut f, 1, "render.precision", (i % 3) as u64)?;
            int(&mut f, 1, "render.space", (i % 2) as u64)?;
            let mut scene = Scene::default();
            let h = [(i % 255 + 1) as u8; 32];
            volume_grid::import(&f, &m, &mut scene, Path::new("."), h)?;
            let asset = scene.assets.0.values().find(|v| v.starts_with(b"BAVDB002"));
            if clip < 0. {
                assert!(asset.is_none());
            } else {
                let asset = asset.context("volume")?;
                assert_eq!(&asset[8..40], &h);
                assert_eq!(read(asset, 40), 1 - (i % 2) as u32);
                assert_eq!(read(asset, 44), (i % 3) as u32);
                assert_eq!(float(asset, 48), clip);
                assert_eq!(float(asset, 52), step);
                assert_eq!(float(asset, 80), x);
                assert!(asset.ends_with(f.data_mut(4)?));
            }
            node.inputs.truncate(1);
            input(&mut node, "Temperature", SocketValue::Float(temperature));
            input(&mut node, "Blackbody Intensity", SocketValue::Float(step));
            let density = format!("smoke_{i}");
            input(
                &mut node,
                "Density Attribute",
                SocketValue::String(density.clone()),
            );
            let bytes = shader_closure::describe(&f, &node)
                .unwrap()
                .closure
                .unwrap();
            assert_eq!(float(&bytes, 32), step);
            assert_eq!(float(&bytes, 36), temperature);
            assert_eq!(&bytes[80..80 + density.len()], density.as_bytes());
        }
        Ok(())
    }

    #[test]
    fn p_pc_39_strand_keys_and_hair_parameters() -> Result<()> {
        let mut rng = Rng(0x7b39);
        let mut b = Fixture::new()?;
        b.block(b"CV\0\0", 1, "Curves", 1)?;
        b.block(b"DATA", 2, "Attribute", 3)?;
        b.block(b"DATA", 3, "", 12)?;
        for i in 0..3 {
            b.block(b"DATA", 10 + i, "AttributeArray", 1)?;
            b.block(b"DATA", 20 + i, "", 16)?;
            b.block(b"DATA", 30 + i, "", [72, 24, 2][i as usize])?;
        }
        b.block(b"DATA", 40, "bNode", 1)?;
        b.block(b"DATA", 41, "NodeShaderHairPrincipled", 1)?;
        let mut f = b.build()?;
        let object = f.objects().find(|o| o.name == "Original").unwrap().old;
        int(&mut f, object, "data", 1)?;
        int(&mut f, object, "type", 27)?;
        int(&mut f, 1, "geometry.point_size", 6)?;
        int(&mut f, 1, "geometry.curve_size", 2)?;
        int(&mut f, 1, "geometry.curve_offsets", 3)?;
        int(&mut f, 1, "geometry.attribute_storage.dna_attributes", 2)?;
        int(
            &mut f,
            1,
            "geometry.attribute_storage.dna_attributes_num",
            3,
        )?;
        f.data_mut(3)?
            .copy_from_slice(&[0u32, 3, 6].map(u32::to_le_bytes).concat());
        for (i, name) in ["position", "radius", "curve_type"].into_iter().enumerate() {
            let n = i as u64;
            f.data_mut(20 + n)?[..name.len()].copy_from_slice(name.as_bytes());
            int(&mut f, 10 + n, "size", if i == 2 { 2 } else { 6 })?;
            int(&mut f, 10 + n, "data", 30 + n)?;
            for (key, val) in [
                ("name", 20 + n),
                ("data_type", [7, 5, 1][i]),
                ("domain", if i == 2 { 4 } else { 0 }),
                ("data", 10 + n),
            ] {
                let field = f.array(2).nth(i).unwrap().field(key).unwrap();
                let at = field.offset();
                let len = field.bytes().len();
                f.data_mut(2)?[at..at + len].copy_from_slice(&val.to_le_bytes()[..len]);
            }
        }
        for (i, p) in f
            .data_mut(30)?
            .as_chunks_mut::<12>()
            .0
            .iter_mut()
            .enumerate()
        {
            p[..4].copy_from_slice(&((i / 3) as f32).to_le_bytes());
            p[8..].copy_from_slice(&((i % 3) as f32).to_le_bytes());
        }
        int(&mut f, 40, "storage", 41)?;
        let mut n = template(&f);
        n.idname = "ShaderNodeBsdfHairPrincipled".into();
        n.old = 40;
        for i in 0..N {
            let r = 0.001 + rng.unit() * 0.05;
            let melanin = rng.unit();
            let red = rng.unit();
            let rough = rng.unit();
            for (j, b) in f
                .data_mut(31)?
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .enumerate()
            {
                b.copy_from_slice(&(r / (1 + j % 3) as f32).to_le_bytes());
            }
            f.data_mut(32)?[0] = (i % 2) as u8;
            let mut scene = Scene::default();
            shader_hair::stage(&f, &mut scene)?;
            hair_shape::stage(&f, &mut scene);
            let keys = scene
                .assets
                .0
                .values()
                .find(|v| v.starts_with(b"BAHAIR01"))
                .context("keys")?;
            assert_eq!(read(keys, 72), 6);
            assert_eq!(read(keys, 76), 2);
            assert_eq!(float(keys, 152), r);
            assert_eq!(float(keys, 160), r / 3.);
            assert_eq!(read(keys, 180), 3);
            assert_eq!(
                scene.assets.0.values().any(|v| v.starts_with(b"BAHAIR02")),
                i % 2 == 1
            );
            int(&mut f, 41, "model", (i % 2) as u64)?;
            int(&mut f, 41, "parametrization", (i % 3) as u64)?;
            n.inputs.truncate(1);
            input(&mut n, "Melanin", SocketValue::Float(melanin));
            input(&mut n, "Melanin Redness", SocketValue::Float(red));
            input(&mut n, "Radial Roughness", SocketValue::Float(rough));
            let hair = shader_closure::describe(&f, &n).unwrap();
            for (key, value) in [
                ("melanin", melanin),
                ("melanin_redness", red),
                ("radial_roughness", rough),
            ] {
                let (port, _) = hair.inputs.iter().find(|(_, k)| *k == key).unwrap();
                assert_eq!(port.resolve(&n.inputs).unwrap().float(), value);
            }
            assert_eq!(
                hair.node.params["model"],
                Value::Enum(["Chiang", "Huang"][i % 2].into())
            );
            assert_eq!(
                hair.node.params["parametrization"],
                Value::Enum(
                    [
                        "Direct coloring",
                        "Melanin concentration",
                        "Absorption coefficient",
                    ][i % 3]
                        .into()
                )
            );
        }
        Ok(())
    }

    #[test]
    fn p_pc_40_sss_glass_transmission_and_film() -> Result<()> {
        let mut rng = Rng(0x7b40);
        let file = Blend::parse(SOURCE)?;
        let mut tree = material(&file, "BumpMat").node_tree.unwrap();
        let bsdf = template(&file);
        tree.links.retain(|l| l.from_node == bsdf.old);
        tree.nodes
            .retain(|n| n.old == bsdf.old || n.idname == "ShaderNodeOutputMaterial");
        for i in 0..N {
            let rough = rng.unit();
            let ior = 1.1 + rng.unit();
            let scale = rng.unit();
            let film = rng.unit() * 800.;
            let radius = [rng.unit(), rng.unit(), rng.unit(), 0.];
            let weight = rng.unit();
            let anisotropy = rng.unit();
            for kind in ["ShaderNodeBsdfPrincipled", "ShaderNodeBsdfGlass"] {
                let node = tree.nodes.iter_mut().find(|n| n.old == bsdf.old).unwrap();
                *node = bsdf.clone();
                node.idname = kind.into();
                node.custom1 = if i % 2 == 0 { 2 } else { 4 };
                node.custom2 = 3 + (i % 4) as i16;
                for (key, val) in [
                    ("Roughness", rough),
                    ("IOR", ior),
                    ("Subsurface Weight", weight),
                    ("Subsurface Scale", scale),
                    ("Subsurface IOR", ior),
                    ("Subsurface Anisotropy", anisotropy),
                    ("Transmission Weight", weight),
                    ("Thin Film Thickness", film),
                    ("Thin Film IOR", ior),
                ] {
                    let s = node
                        .inputs
                        .iter_mut()
                        .find(|s| s.identifier == key)
                        .with_context(|| key.to_owned())?;
                    s.default = SocketValue::Float(val);
                }
                node.inputs
                    .iter_mut()
                    .find(|s| s.identifier == "Subsurface Radius")
                    .unwrap()
                    .default = SocketValue::Vector(radius);
                let g = graph(
                    &file,
                    &tree,
                    &mut Scene::default(),
                    Path::new("."),
                    "ShaderNodeOutputMaterial",
                )?
                .context("BSDF")?;
                let (g, strings) = g.encode()?;
                let decoded = MaterialGraph::decode(&g, &strings)?;
                let p = &decoded.nodes[&1].params;
                assert_eq!(p["roughness"], Value::F32(rough));
                assert_eq!(p["thin_film_thickness"], Value::F32(film));
                assert_eq!(p["thin_film_ior"], Value::F32(ior));
                if kind == "ShaderNodeBsdfPrincipled" {
                    assert_eq!(p["transmission"], Value::F32(weight));
                    assert_eq!(
                        p["subsurface_radius"],
                        Value::F3([radius[0], radius[1], radius[2]])
                    );
                    assert_eq!(p["subsurface_scale"], Value::F32(scale));
                    assert_eq!(p["subsurface_ior"], Value::F32(ior));
                    assert_eq!(p["subsurface_anisotropy"], Value::F32(anisotropy));
                } else {
                    assert_eq!(p["IOR"], Value::F32(ior));
                }
            }
        }
        use std::process::Command;
        let dir = tempfile::tempdir()?;
        let bin = dir
            .path()
            .join(format!("plate{}", std::env::consts::EXE_SUFFIX));
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../native/ba-cycles-worker/tests/plate_material.cpp");
        let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| {
            if cfg!(target_env = "msvc") {
                "cl".into()
            } else {
                "c++".into()
            }
        }));
        cmd.current_dir(dir.path());
        if cfg!(target_env = "msvc") {
            cmd.args(["/EHsc", "/std:c++20"])
                .arg(format!("/Fe:{}", bin.display()))
                .arg(source);
        } else {
            cmd.args(["-std=c++20", "-pthread"])
                .arg(source)
                .arg("-o")
                .arg(&bin);
        }
        ensure!(cmd.status()?.success(), "P-PC-40 compile native assertions");
        ensure!(
            Command::new(bin).status()?.success(),
            "P-PC-40 worker invariants"
        );
        Ok(())
    }
}
