use ba_blend::{
    Blend, Block, Compression, Dna,
    writer::{Geometry, MeshObject, Scene, Shader, Transform},
};
use serde_json::{Value, json};
use std::{env, fs, process::Command};

fn seed() -> u32 {
    env::var("BLEND_CASE")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(42)
}
fn scene() -> Scene {
    let n = seed();
    let a = (n & 255) as f32 / 256.;
    let b = ((n >> 8) & 255) as f32 / 256.;
    let z = ((n >> 16) & 255) as f32 / 1024.;
    let mesh = MeshObject {
        name: "Panel".into(),
        transform: Transform {
            location: [a - 0.5, b - 0.5, 0.],
            rotation: [0., 0., z],
            scale: [1., 0.75, 1.],
        },
        geometry: Geometry {
            positions: vec![[-1., -1., z], [1., -1., 0.], [1., 1., z], [-1., 1., 0.]],
            face_offsets: vec![0, 3, 6],
            corner_verts: vec![0, 1, 2, 0, 2, 3],
            material_indices: vec![0, 1],
            uvs: vec![[a, b], [1., 0.], [1., 1.], [a, b], [1., 1.], [0., 1.]],
            ..Default::default()
        },
    };
    Scene {
        meshes: vec![mesh],
        materials: vec![
            Shader {
                name: "Glaze".into(),
                base_color: [a, b, 0.25, 1.],
                ..Default::default()
            },
            Shader {
                name: "Backing".into(),
                ..Default::default()
            },
        ],
        lens: 40. + b,
        energy: 800. + a,
        ..Default::default()
    }
}

#[test]
fn malformed() {
    let n = seed() as usize;
    let raw = scene().encode(Compression::Raw).unwrap();
    let file = Blend::parse(&raw).unwrap();
    let dna = file.blocks().iter().find(|b| b.code == *b"DNA1").unwrap();
    let mut schema = file.payload(dna).to_vec();
    assert!(Blend::parse(&raw[..n % raw.len()]).is_err());
    assert!(Dna::parse(&schema[..n % (schema.len() - 4)], file.header()).is_err());
    schema[8..12].fill(255);
    assert!(Dna::parse(&schema, file.header()).is_err());
    let mut broken = raw.clone();
    let b = &file.blocks()[n % file.blocks().len()];
    let offset = b.start - 16;
    broken[offset..offset + 8].fill(255);
    assert!(Blend::parse(&broken).is_err());
    // Payload mutations may be legal. Exercise parsing either way.
    let mut state = seed();
    for _ in 0..12 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let i = state as usize % raw.len();
        broken.clone_from(&raw);
        broken[i] ^= 0xff;
        let _ = Blend::parse(&broken);
    }
    let mut compressed = file.to_bytes(Compression::Zstd).unwrap();
    // Deliberate bit damage may still produce a valid zstd stream.
    // Use a tight expansion budget even if a frame's size was corrupted.
    let i = n % compressed.len();
    compressed[i] ^= 0xff;
    let _ = Blend::parse_with_limit(&compressed, raw.len());
    compressed[i] ^= 0xff;
    assert!(Blend::parse_with_limit(&compressed, 1024).is_err());
    compressed.truncate(n % compressed.len());
    assert!(Blend::parse(&compressed).is_err());
}

#[test]
fn preservation() {
    let scene = scene();
    let mut raw = scene.encode(Compression::Raw).unwrap();
    assert_eq!(raw, scene.encode(Compression::Raw).unwrap());
    let file = Blend::parse(&raw).unwrap();
    let payload = seed().to_le_bytes();
    let opaque = Block {
        code: *b"MYST",
        old: u64::MAX - 1,
        count: 1,
        sdna: 0,
        len: payload.len(),
        start: 0,
    };
    let mut added = opaque.encode(file.header()).unwrap();
    added.extend(payload);
    let offset = file.blocks()[1].start - file.header().block_size();
    raw.splice(offset..offset, added);
    let mut file = Blend::parse(&raw).unwrap();
    assert!(std::ptr::eq(file.as_bytes().as_ptr(), raw.as_ptr()));
    assert_eq!(file.data(opaque.old), Some(&payload[..]));
    let bytes = file.to_bytes(Compression::Zstd).unwrap();
    let inflated = Blend::parse(&bytes).unwrap();
    assert_eq!(inflated.as_bytes(), raw);
    assert_eq!(inflated.to_bytes(Compression::Zstd).unwrap(), bytes);
    let ob = file.ids("OB").find(|v| v.id_name() == "Panel").unwrap();
    let start = file.block(ob.old()).unwrap().start + ob.field("loc").unwrap().offset();
    let id = ob.old();
    file.set_location(id, [3., 2., 1.]).unwrap();
    assert_eq!(&file.as_bytes()[..start], &raw[..start]);
    assert_eq!(&file.as_bytes()[start + 12..], &raw[start + 12..]);
    assert_eq!(file.get(id).unwrap().floats::<3>("loc"), [3., 2., 1.]);
    let mesh = file.meshes().next().unwrap().unwrap();
    assert_eq!(mesh.positions, scene.meshes[0].geometry.positions);
    assert_eq!(mesh.corner_verts, scene.meshes[0].geometry.corner_verts);
    assert_eq!(mesh.edges.len(), 5);
}

struct Ba(String);
impl Ba {
    fn command(&self) -> Command {
        let mut c = Command::new(env::var_os("BA_BLEND_ORACLE").unwrap_or_else(|| "ba".into()));
        c.args(["--session", &self.0]);
        c
    }
    fn run(&self, args: &[&str]) -> Value {
        let output = self.command().args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
    fn query(&self, code: &str) -> Value {
        self.run(&["script.run", "--code", code])["result"].take()
    }
}
impl Drop for Ba {
    fn drop(&mut self) {
        let _ = self.command().arg("session.shutdown").output();
    }
}
const QUERY: &str = r#"
const o=D.objects.get('Panel'),m=o.data,t=m.materials[0].node_tree,p=t.nodes.get('Principled BSDF');
return {loc:Array.from(o.location),rot:Array.from(o.rotation_euler),scale:Array.from(o.scale),
  verts:Array.from(m.vertices,v=>Array.from(v.co)),faces:Array.from(m.polygons,f=>Array.from(f.vertices)),
  uv:Array.from(m.uv_layers[0].data,v=>Array.from(v.uv)),indices:Array.from(m.polygons,f=>f.material_index),
  camera:C.scene.camera.data.lens,energy:D.objects.get('Light').data.energy,
  color:Array.from(p.inputs.get('Base Color').default_value),slots:m.materials.length,
  nodes:Array.from(t.nodes,n=>n.bl_idname).sort(),links:t.links.length,
  modifiers:Array.from(o.modifiers,x=>x.name),edges:m.edges.length};
"#;

#[test]
#[ignore = "uses the real Blender 5.3 ba CLI and Cycles"]
fn blender() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
    let ba = Ba(format!("blcodec{}", std::process::id()));
    let scene = scene();
    let input = path("new.blend");
    fs::write(
        &input,
        scene
            .encode(if seed().is_multiple_of(2) {
                Compression::Raw
            } else {
                Compression::Zstd
            })
            .unwrap(),
    )
    .unwrap();
    ba.run(&["session.open", "--path", &input]);
    let mesh = &scene.meshes[0];
    let mut expected = json!({
        "loc":mesh.transform.location,"rot":mesh.transform.rotation,"scale":mesh.transform.scale,
        "verts":mesh.geometry.positions,"faces":[[0,1,2],[0,2,3]],"edges":5,
        "uv":mesh.geometry.uvs,"indices":[0,1],"slots":2,
        "camera":scene.lens,"energy":scene.energy,"color":scene.materials[0].base_color,
        "nodes":["ShaderNodeBsdfPrincipled","ShaderNodeBump","ShaderNodeOutputMaterial","ShaderNodeTexNoise","ShaderNodeValToRGB"],
        "links":4,"modifiers":[]
    });
    assert_rna(&ba.query(QUERY), &expected);
    let render = ba.run(&[
        "render.frame",
        "--engine",
        "CYCLES",
        "--samples",
        "2",
        "--device",
        "CPU",
        "--width",
        "96",
        "--height",
        "96",
        "--path",
        &path("frame.png"),
    ]);
    assert!(render["bytes"].as_u64().unwrap() > 0);
    ba.query(
        "D.objects.get('Panel').modifiers.new('Keep','BEVEL');
         const o=D.objects.get('Light'); o.keyframe_insert('location',{frame:1});
         o.keyframe_insert('location',{frame:7}); return true",
    );
    let saved = path("saved.blend");
    ba.run(&["session.save", "--path", &saved, "--compress"]);
    let bytes = fs::read(saved).unwrap();
    let mut file = Blend::parse(&bytes).unwrap();
    // The legacy list in this save aliases the first slot's three curves.
    // Check the channel bag still owns them and neither view double counts.
    let action = file.actions().next().unwrap();
    assert_eq!(action.all_fcurves().count(), 3);
    let channels = action.slots[0].channels(&action).collect::<Vec<_>>();
    assert_eq!(channels.len(), 3);
    for fc in channels {
        assert_eq!(fc.path(), "location");
        assert_eq!(
            fc.keys().iter().map(|k| k.frame).collect::<Vec<_>>(),
            [1., 7.]
        );
    }
    let mut parsed = file.meshes().next().unwrap().unwrap();
    assert_eq!(parsed.positions, mesh.geometry.positions);
    assert_eq!(parsed.corner_verts, mesh.geometry.corner_verts);
    let object = file.objects().find(|o| o.name == "Panel").unwrap();
    let material = file.materials().find(|m| m.name == "Glaze").unwrap();
    assert_eq!(object.loc, mesh.transform.location);
    assert_eq!(object.rot, mesh.transform.rotation);
    assert_eq!(object.scale, mesh.transform.scale);
    assert_eq!(object.material_slots.len(), 2);
    assert_eq!(object.modifiers[0].name, "Keep");
    assert_eq!(file.cameras().next().unwrap().lens, scene.lens);
    assert_eq!(file.lights().next().unwrap().energy, scene.energy);
    assert_eq!(material.base_color, scene.materials[0].base_color);
    assert_eq!(
        file.mesh_buffers()
            .next()
            .unwrap()
            .unwrap()
            .uvs
            .unwrap()
            .len,
        6
    );
    let xyz = [0.25, 0.75, 0.5];
    let rgba = [0.25, 0.5, 0.75, 1.];
    parsed.positions[0][2] = 0.5;
    file.set_location(object.old, xyz).unwrap();
    file.set_positions(parsed.old, &parsed.positions).unwrap();
    file.set_base_color(material.old, rgba).unwrap();
    let edited = path("edited.blend");
    file.write(fs::File::create(&edited).unwrap(), Compression::Zstd)
        .unwrap();
    ba.run(&["session.open", "--path", &edited]);
    expected["loc"] = json!(xyz);
    expected["verts"] = json!(parsed.positions);
    expected["color"] = json!(rgba);
    expected["modifiers"] = json!(["Keep"]);
    assert_rna(&ba.query(QUERY), &expected);
}
// RNA JSON may spell an integral float as an integer. Compare numeric
// values in Blender's stored f32 representation and every key/array length.
fn assert_rna(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            assert_eq!(a.as_f64().unwrap() as f32, b.as_f64().unwrap() as f32)
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_rna(x, y)
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len());
            for (key, v) in b {
                assert_rna(&a[key], v)
            }
        }
        _ => assert_eq!(actual, expected),
    }
}

/// Differential oracle for the benchmark scene; BA_BLEND_DENSE can retain
/// both inputs for `cargo run --release -p ba-blend --example extract`.
#[test]
#[ignore = "generates the 100k-triangle oracle in the real ba"]
fn dense() {
    let dir = tempfile::tempdir().unwrap();
    let root = env::var_os("BA_BLEND_DENSE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| dir.path().into());
    let ba = Ba(format!("bldense{}", std::process::id()));
    ba.run(&["session.reset"]);
    let expected = ba.query(include_str!("dense.js"));
    let hash = |bytes: &[u8]| {
        format!(
            "{:08x}",
            bytes.iter().fold(0x811c9dc5u32, |h, b| (h ^ (*b as u32))
                .wrapping_mul(0x01000193))
        )
    };
    for (name, compressed) in [("dense.blend", false), ("densez.blend", true)] {
        let path = root.join(name);
        assert!(!path.exists(), "provide an empty output directory");
        let mut args = vec!["session.save", "--path", path.to_str().unwrap(), "--copy"];
        if compressed {
            args.push("--compress")
        }
        ba.run(&args);
        let raw = fs::read(path).unwrap();
        let file = Blend::parse(&raw).unwrap();
        assert_eq!(file.objects().count(), 5);
        let owned = file.meshes().collect::<ba_blend::Result<Vec<_>>>().unwrap();
        assert_eq!(owned.len(), 2);
        let dense = owned.iter().find(|m| m.name == "DenseMesh").unwrap();
        assert_eq!(dense.positions.len(), 50451);
        assert_eq!(dense.face_offsets.len(), 100001);
        assert_eq!(dense.corner_verts.len(), 300000);
        assert_eq!(file.cameras().next().unwrap().lens, 50.);
        assert_eq!(
            file.lights().find(|l| l.name == "KeyLight").unwrap().energy,
            850.
        );
        assert_eq!(
            file.lights()
                .find(|l| l.name == "SunLight")
                .unwrap()
                .sun_angle,
            0.09
        );
        for (id, view) in file.ids("ME").zip(file.mesh_buffers()) {
            let view = view.unwrap();
            let colors = id
                .array("attribute_storage.dna_attributes")
                .find(|a| a.string("name") == "Color")
                .unwrap()
                .follow("data")
                .unwrap()
                .data("data")
                .unwrap();
            let sizes: Vec<_> = view
                .face_offsets
                .items
                .windows(2)
                .flat_map(|v| (i32::from_le_bytes(v[1]) - i32::from_le_bytes(v[0])).to_le_bytes())
                .collect();
            let actual = [
                view.positions.items.as_flattened(),
                view.corner_verts.items.as_flattened(),
                &sizes,
                view.uvs.unwrap().items.as_flattened(),
                view.material_indices.unwrap().items.as_flattened(),
                colors,
            ]
            .map(hash);
            assert_eq!(
                actual.as_slice(),
                &expected[view.name].as_array().unwrap()[..6]
            );
            let mesh = owned.iter().find(|m| m.name == view.name).unwrap();
            let bytes = mesh
                .normals
                .as_flattened()
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(hash(&bytes), expected[view.name][6]);
        }
        let mat = file.materials().find(|m| m.name == "DenseMat").unwrap();
        assert_eq!(mat.base_color(), [0.12, 0.34, 0.78, 1.]);
        let tree = mat.node_tree().unwrap();
        assert_eq!((tree.nodes.len(), tree.links.len()), (4, 3));
        assert_eq!(tree.input("Noise Texture", "Scale").unwrap().float(), 7.5);
        assert_eq!(tree.input("Bump", "Strength").unwrap().float(), 0.45);
    }
}
