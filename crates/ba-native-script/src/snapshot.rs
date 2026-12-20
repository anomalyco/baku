//! Pinned read-only saved frames. Store the BSG1 descriptor followed by
//! its ordered slabs. No library or texture paths are reopened at export.
//! The same atomic scene.bin replacement publishes both document kinds.
use super::Document;
use anyhow::{Context, Result, bail, ensure};
use ba_core::{SceneStore, blend_bridge, glb, scene};
use ba_scene_graph::{Scene, Snapshot, wire};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};

const MAGIC: &[u8; 5] = b"BANS4";
const LIMIT: u64 = 2 << 30;

pub(super) enum Head {
    Editable(Box<Document>),
    Pinned {
        revision: u64,
        input: BufReader<File>,
    },
}

pub(super) fn read(path: &Path) -> Result<Head> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Head::Editable(Box::default()));
        }
        Err(e) => return Err(e.into()),
    };
    let mut input = BufReader::new(file);
    if input.fill_buf()?.starts_with(MAGIC) {
        input.consume(MAGIC.len());
        let mut rev = [0; 8];
        input.read_exact(&mut rev)?;
        return Ok(Head::Pinned {
            revision: u64::from_le_bytes(rev),
            input,
        });
    }
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    let doc = if let Some(data) = bytes.strip_prefix(b"BANS3") {
        let (mut doc, studio): (Document, &str) =
            postcard::from_bytes(data).map_err(|e| anyhow::anyhow!("native document: {e}"))?;
        doc.studio = serde_json::from_str(studio)?;
        doc
    } else {
        postcard::from_bytes(
            bytes
                .strip_prefix(b"BANS2")
                .context("unknown native document version")?,
        )
        .map_err(|e| anyhow::anyhow!("native document: {e}"))?
    };
    Ok(Head::Editable(Box::new(doc)))
}

pub(super) fn open(path: &Path, head: Head, params: &Value) -> Result<Value> {
    ensure!(
        params
            .as_object()
            .is_some_and(|obj| obj.iter().all(|(k, v)| match k.as_str() {
                "path" => true,
                "read_only" => v.is_boolean(),
                "run_scripts" => v == false,
                _ => false,
            })),
        "unsupported snapshot open options"
    );
    let source = std::path::absolute(params["path"].as_str().context("path required")?)?;
    ensure!(
        source.is_file()
            && source
                .extension()
                .is_some_and(|v| v.eq_ignore_ascii_case("blend")),
        "expected a .blend file"
    );
    let revision = match head {
        Head::Editable(d) => d.revision,
        Head::Pinned { revision, input } => {
            // Windows cannot atomically replace a still-open scene.bin.
            // The writer lock remains held while the old handle is closed.
            drop(input);
            revision
        }
    }
    .checked_add(1)
    .context("revision exhausted")?;
    let mut store = SceneStore::new(Scene::default().build()?);
    blend_bridge::load_blend_to_store(&source, &mut store)?;
    let snap = store.head();
    let count = scene::entities(&snap).count();
    let descriptor = snap.descriptor();
    let len: u64 = snap.slabs().map(|s| s.entry.byte_len).sum();
    ensure!(len <= LIMIT, "native snapshot exceeds 2 GiB");
    let mut tmp =
        tempfile::NamedTempFile::new_in(path.parent().context("missing session directory")?)?;
    {
        let mut out = BufWriter::new(tmp.as_file_mut());
        out.write_all(MAGIC)?;
        out.write_all(&revision.to_le_bytes())?;
        out.write_all(&u32::try_from(count)?.to_le_bytes())?;
        out.write_all(&u32::try_from(descriptor.len())?.to_le_bytes())?;
        out.write_all(&descriptor)?;
        for slab in snap.slabs() {
            out.write_all(slab.bytes())?;
        }
        out.flush()?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(
        json!({"revision":revision,"object_count":count,"path":source,"dirty":false,"read_only":true}),
    )
}

pub(super) fn execute(
    mut input: BufReader<File>,
    revision: u64,
    root: Option<&Path>,
    command: &str,
    params: &Value,
) -> Result<Value> {
    if !matches!(command, "session.info" | "session.ping" | "export.glb") {
        bail!("snapshot session is read-only: {command} requires reset or reopen");
    }
    let mut word = [0; 4];
    input.read_exact(&mut word)?;
    let entities = u32::from_le_bytes(word);
    input.read_exact(&mut word)?;
    let size = u32::from_le_bytes(word) as usize;
    ensure!(
        (wire::HEADER..=wire::HEADER + wire::ENTRY * wire::MAX_ENTRIES).contains(&size),
        "invalid snapshot descriptor size"
    );
    let mut desc = vec![0; size];
    input.read_exact(&mut desc)?;
    if command != "export.glb" {
        let (_, hash, _) = wire::parse(&desc)?;
        let digest = hash.iter().map(|b| format!("{b:02x}")).collect::<String>();
        return Ok(
            json!({"revision":revision,"engine":"ba-core","libbaku_loaded":false,
            "entities":entities,"subscribers":0,"root":digest,"read_only":true}),
        );
    }
    ensure!(
        params
            .as_object()
            .is_some_and(|obj| obj.iter().all(|(k, v)| match k.as_str() {
                "path" => true,
                "overwrite" => v.is_boolean(),
                "apply_modifiers" => v == true,
                "selected_only" => v == false,
                _ => false,
            })),
        "unsupported snapshot export options"
    );
    let raw = Path::new(params["path"].as_str().context("path required")?);
    let path = if let Some(root) = root {
        let target = root.join(raw);
        let parent = target.parent().context("invalid output")?.canonicalize()?;
        ensure!(parent.starts_with(root), "output escapes script root");
        parent.join(target.file_name().context("missing filename")?)
    } else {
        std::path::absolute(raw)?
    };
    ensure!(
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("glb")),
        "expected .glb path"
    );
    let overwrite = params["overwrite"] != false;
    ensure!(
        overwrite || !path.try_exists()?,
        "output exists: {}",
        path.display()
    );
    let len = input
        .get_ref()
        .metadata()?
        .len()
        .checked_sub((MAGIC.len() + 16 + size) as u64)
        .context("truncated snapshot")?;
    ensure!(len <= LIMIT, "oversized snapshot");
    let evaluated = scene::rebuild(&Snapshot::read_payloads(&desc, input, len)?)?;
    let mut report = glb::export(&evaluated, &path, overwrite)?;
    report["revision"] = json!(revision);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use ba_blend::{
        Compression,
        writer::{Geometry, MeshObject, Scene as BlendScene, Shader, Transform},
    };
    use std::fs;

    fn sample_blend(marker: f32) -> Vec<u8> {
        let geometry = Geometry {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            edges: vec![],
            face_offsets: vec![0, 3],
            corner_verts: vec![0, 1, 2],
            uvs: vec![],
            material_indices: vec![0],
        };
        let scene = BlendScene {
            materials: vec![Shader {
                name: "Paint".into(),
                base_color: [marker, 0.5, 0.5, 1.0],
                ..Default::default()
            }],
            meshes: vec![MeshObject {
                name: "Tri".into(),
                transform: Transform {
                    location: [marker, 0., 0.],
                    ..Default::default()
                },
                geometry,
            }],
            ..Default::default()
        };
        scene.encode(Compression::Raw).expect("encode sample blend")
    }

    fn open(dir: &Path, source: &Path) -> Value {
        crate::execute(dir, "session.open", &json!({"path": source})).unwrap()
    }

    #[test]
    fn open_export_is_self_contained_and_read_only() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path().join("session");
        let source = tmp.path().join("scene.blend");
        fs::write(&source, sample_blend(0.25))?;
        let opened = open(&dir, &source);
        assert!(opened["object_count"].as_u64().unwrap() >= 1);
        assert_eq!(opened["revision"], 1);
        assert_eq!(opened["dirty"], false);
        assert!(dir.join("scene.bin").is_file());

        let info = crate::execute(&dir, "session.info", &json!({}))?;
        assert_eq!(info["revision"], 1);
        assert_eq!(info["engine"], "ba-core");
        assert_eq!(info["entities"], opened["object_count"]);
        let first = tmp.path().join("one.glb");
        let report = crate::execute(&dir, "export.glb", &json!({"path": first}))?;
        assert!(fs::read(&first)?.starts_with(b"glTF"));
        assert!(report["triangles"].as_u64().unwrap() >= 1);
        assert!(report["bytes"].as_u64().unwrap() > 0);
        let snapshot_bytes = fs::read(dir.join("scene.bin"))?;
        for (command, params) in [
            ("script.run", json!({"code": "ba.session.reset()"})),
            (
                "mesh.from_buffers",
                json!({"positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "indices": [[0, 1, 2]]}),
            ),
            (
                "object.transform",
                json!({"object": "Tri", "location": [9, 9, 9]}),
            ),
            (
                "session.save",
                json!({"path": tmp.path().join("save.blend")}),
            ),
        ] {
            let error = crate::execute(&dir, command, &params).unwrap_err();
            assert!(
                error.downcast_ref::<crate::FallbackRequired>().is_none(),
                "{command}: {error:#}"
            );
            assert!(
                error.to_string().contains("read-only"),
                "{command}: {error:#}"
            );
        }
        assert_eq!(fs::read(dir.join("scene.bin"))?, snapshot_bytes);
        fs::remove_file(&source)?;
        let second = tmp.path().join("two.glb");
        let report2 = crate::execute(&dir, "export.glb", &json!({"path": second}))?;
        assert_eq!(report2["triangles"], report["triangles"]);
        assert_eq!(fs::read(&first)?, fs::read(&second)?);
        let error = crate::execute(
            &dir,
            "export.glb",
            &json!({"path": second, "overwrite": false}),
        )
        .unwrap_err();
        assert!(error.to_string().contains("output exists"));
        Ok(())
    }

    #[test]
    fn reopen_failed_open_reset_and_sessions_are_isolated() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let a = tmp.path().join("a");
        let b = tmp.path().join("b");
        let source_a = tmp.path().join("a.blend");
        let source_b = tmp.path().join("b.blend");
        fs::write(&source_a, sample_blend(0.25))?;
        fs::write(&source_b, sample_blend(0.75))?;
        let _ = open(&a, &source_a);
        let _ = open(&b, &source_a);
        let bad = tmp.path().join("bad.blend");
        fs::write(&bad, b"not a blend")?;
        let before = fs::read(a.join("scene.bin"))?;
        assert!(crate::execute(&a, "session.open", &json!({"path": bad})).is_err());
        assert_eq!(fs::read(a.join("scene.bin"))?, before);
        let reopened = open(&a, &source_b);
        assert_eq!(reopened["revision"], 2);

        let glb_a = tmp.path().join("a.glb");
        let glb_b = tmp.path().join("b.glb");
        crate::execute(&a, "export.glb", &json!({"path": glb_a}))?;
        crate::execute(&b, "export.glb", &json!({"path": glb_b}))?;
        let bytes_a = fs::read(&glb_a)?;
        let bytes_b = fs::read(&glb_b)?;
        assert!(bytes_a.starts_with(b"glTF"));
        assert!(bytes_b.starts_with(b"glTF"));
        assert_ne!(bytes_a, bytes_b);
        let reset = crate::execute(&a, "session.reset", &json!({}))?;
        assert_eq!(reset["revision"], 3);

        assert!(a.join("scene.bin").is_file());
        let wrote = crate::execute(
            &a,
            "script.run",
            &json!({"code": "ba.mesh.from_buffers({name:'T',positions:[[0,0,0],[1,0,0],[0,1,0]],indices:[[0,1,2]]});"}),
        )?;
        assert_eq!(wrote["revision"], 4);
        let out = tmp.path().join("reset.glb");
        crate::execute(&a, "export.glb", &json!({"path": out}))?;
        assert!(fs::read(&out)?.starts_with(b"glTF"));
        let glb_b2 = tmp.path().join("b2.glb");
        crate::execute(&b, "export.glb", &json!({"path": glb_b2}))?;
        assert_eq!(fs::read(&glb_b2)?, bytes_b);
        Ok(())
    }
}
