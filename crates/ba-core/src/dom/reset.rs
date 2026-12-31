//! Fresh Blender 5.3 documents for `session.reset`.
//!
//! The writer profile always emits a camera and a point light. An empty reset
//! returns a document with no scene objects at all, while a factory reset adds
//! the default Cube mesh beside Camera and Light. Both carry the requested
//! render resolution, EEVEE samples and frame rate.

use super::{Edit, Key, Result, ShimError};
use ba_data_abi::blend::{Blend, Compression, writer};

const MIN_SIZE: i32 = 4;
const MAX_SIZE: i32 = 65_536;
const MIN_SAMPLES: i32 = 1;
const MAX_SAMPLES: i32 = 16_777_216;
const MIN_FPS: i32 = 1;
const MAX_FPS: i32 = 32_767;

/// Parameters of a fresh authoring document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResetSpec {
    pub width: i32,
    pub height: i32,
    pub samples: i32,
    pub fps: i32,
    pub factory: bool,
}

impl Default for ResetSpec {
    /// The documented `session.reset` defaults, producing an empty scene.
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            samples: 16,
            fps: 24,
            factory: false,
        }
    }
}

impl ResetSpec {
    /// Encode a complete uncompressed Blender 5.3 document.
    pub fn encode(&self) -> Result<Vec<u8>> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<ResetSpec, Vec<u8>>>> = OnceLock::new();
        self.validate()?;
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(bytes) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(self) {
            return Ok(bytes.clone());
        }
        let encoded = self.encode_uncached()?;
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < 32 {
            guard.insert(*self, encoded.clone());
        }
        Ok(encoded)
    }

    fn encode_uncached(&self) -> Result<Vec<u8>> {
        let mut scene = writer::Scene::default();
        if self.factory {
            scene.meshes.push(writer::MeshObject {
                name: "Cube".into(),
                geometry: cube(),
                ..Default::default()
            });
        }
        let bytes = scene.encode(Compression::Raw)?;
        let file = Blend::from_reader(bytes.as_slice(), 2 << 30)?;
        let mut e = Edit::new(&file);
        let scene = file
            .ids("SC")
            .next()
            .ok_or_else(|| ShimError::missing("reset scene"))?;
        let sc = Key::id(scene.old());
        for (path, n) in [
            ("r.xsch", self.width),
            ("r.ysch", self.height),
            ("r.size", 100),
            ("r.frs_sec", self.fps),
            ("eevee.taa_render_samples", self.samples),
        ] {
            e.int(sc, path, i64::from(n))?;
        }
        e.floats(sc, "r.frs_sec_base", &[1.])?;
        if file.dna().find("BakeData").is_some() && scene.int("r.bake.pass_filter") == 0 {
            e.int(sc, "r.bake.margin", 16)?;
            e.int(sc, "r.bake.width", 512)?;
            e.int(sc, "r.bake.height", 512)?;
            e.int(sc, "r.bake.flag", 1)?;
            e.int(sc, "r.bake.pass_filter", 478)?;
            e.int(sc, "r.bake.normal_space", 3)?;
            e.int(sc, "r.bake.displacement_space", 2)?;
            if let Ok(bytes) = e.field(sc, "r.bake.normal_swizzle")
                && bytes.len() >= 3
                && bytes[..3] == [0, 0, 0]
            {
                bytes[..3].copy_from_slice(&[0, 1, 2]);
            }
            e.string(sc, "r.bake.filepath", "//")?;
        }
        if !self.factory {
            let master = scene
                .follow("master_collection")
                .ok_or_else(|| ShimError::missing("reset master collection"))?;
            for (parent, list) in std::iter::once((master, "gobject"))
                .chain(scene.list("view_layers").map(|view| (view, "object_bases")))
            {
                let key = Key::data(scene.old(), parent.old());
                for item in parent.list(list) {
                    e.delete(Key::data(scene.old(), item.old()))?;
                }
                e.ptr(key, &format!("{list}.first"), 0)?;
                e.ptr(key, &format!("{list}.last"), 0)?;
                if parent.ty() == "ViewLayer" {
                    e.ptr(key, "basact", 0)?;
                }
            }
            e.ptr(sc, "camera", 0)?;
            for screen in file.ids("SN").chain(file.ids("SR")) {
                for area in screen.list("areabase") {
                    for space in area
                        .list("spacedata")
                        .filter(|space| space.ty() == "View3D")
                    {
                        e.ptr(Key::data(screen.old(), space.old()), "camera", 0)?;
                    }
                }
            }
            for code in ["OB", "CA", "LA"] {
                for id in file.ids(code) {
                    e.delete(Key::id(id.old()))?;
                }
            }
        }
        e.finish()
    }
    fn validate(&self) -> Result<()> {
        if !(MIN_SIZE..=MAX_SIZE).contains(&self.width) {
            return Err(ShimError::range(format!(
                "width must be between {MIN_SIZE} and {MAX_SIZE}"
            )));
        }
        if !(MIN_SIZE..=MAX_SIZE).contains(&self.height) {
            return Err(ShimError::range(format!(
                "height must be between {MIN_SIZE} and {MAX_SIZE}"
            )));
        }
        if !(MIN_SAMPLES..=MAX_SAMPLES).contains(&self.samples) {
            return Err(ShimError::range(format!(
                "samples must be between {MIN_SAMPLES} and {MAX_SAMPLES}"
            )));
        }
        if !(MIN_FPS..=MAX_FPS).contains(&self.fps) {
            return Err(ShimError::range(format!(
                "fps must be between {MIN_FPS} and {MAX_FPS}"
            )));
        }
        Ok(())
    }
}

fn cube() -> writer::Geometry {
    let mut positions = Vec::with_capacity(8);
    for z in [-1.0f32, 1.0] {
        for y in [-1.0f32, 1.0] {
            for x in [-1.0f32, 1.0] {
                positions.push([x, y, z]);
            }
        }
    }
    let edges = vec![
        [0, 1],
        [1, 3],
        [3, 2],
        [2, 0],
        [4, 5],
        [5, 7],
        [7, 6],
        [6, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ];
    let faces: [[i32; 4]; 6] = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let corner_verts = faces.iter().flat_map(|face| face.iter().copied()).collect();
    let face_offsets = (0..=faces.len() as i32).map(|i| i * 4).collect();
    let uvs = faces
        .iter()
        .flat_map(|_| [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        .collect();
    writer::Geometry {
        positions,
        edges,
        face_offsets,
        corner_verts,
        uvs,
        material_indices: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SceneStore, blend_bridge::load_blend_to_store, scene as core_scene};
    use ba_data_abi::blend::scene::ObjectType;
    use ba_data_abi::scene_graph::Scene;

    fn scene_field(file: &Blend<'_>, field: &str) -> i64 {
        file.ids("SC").next().unwrap().int(field)
    }

    #[test]
    fn default_is_empty_and_valid_53() {
        let bytes = ResetSpec::default().encode().unwrap();
        assert!(bytes.starts_with(b"BLENDER17-01v0503"));
        let file = Blend::parse(&bytes).unwrap();
        assert_eq!(file.header().version, 503);
        assert_eq!(file.objects().count(), 0);
        assert_eq!(file.meshes().count(), 0);
        assert_eq!(file.cameras().count(), 0);
        assert_eq!(file.lights().count(), 0);
        assert_eq!(scene_field(&file, "r.xsch"), 1920);
        assert_eq!(scene_field(&file, "r.ysch"), 1080);
        assert_eq!(scene_field(&file, "r.frs_sec"), 24);
        assert_eq!(scene_field(&file, "r.size"), 100);
        assert_eq!(scene_field(&file, "eevee.taa_render_samples"), 16);
        let scene = file.ids("SC").next().unwrap();
        assert_eq!(scene.ptr("camera"), 0);
        let master = scene.follow("master_collection").unwrap();
        assert_eq!(master.list("gobject").count(), 0);
        let view = scene.list("view_layers").next().unwrap();
        assert_eq!(view.list("object_bases").count(), 0);
        assert_eq!(view.ptr("basact"), 0);
    }

    #[test]
    fn factory_has_cube_camera_light_and_honors_settings() {
        let spec = ResetSpec {
            width: 640,
            height: 360,
            samples: 4,
            fps: 30,
            factory: true,
        };
        let bytes = spec.encode().unwrap();
        let file = Blend::parse(&bytes).unwrap();
        assert_eq!(scene_field(&file, "r.xsch"), 640);
        assert_eq!(scene_field(&file, "r.ysch"), 360);
        assert_eq!(scene_field(&file, "r.frs_sec"), 30);
        assert_eq!(scene_field(&file, "r.size"), 100);
        assert_eq!(scene_field(&file, "eevee.taa_render_samples"), 4);
        let names: Vec<_> = file.objects().map(|o| (o.name, o.ty)).collect();
        assert_eq!(names.len(), 3);
        assert!(names.contains(&("Cube".into(), ObjectType::Mesh)));
        assert!(names.contains(&("Camera".into(), ObjectType::Camera)));
        assert!(names.contains(&("Light".into(), ObjectType::Light)));
        let meshes: Vec<_> = file
            .meshes()
            .collect::<std::result::Result<_, _>>()
            .unwrap();
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].positions.len(), 8);
        assert_eq!(meshes[0].face_count(), 6);
        assert_eq!(meshes[0].corner_verts.len(), 24);
        assert_eq!(file.cameras().count(), 1);
        assert_eq!(file.lights().count(), 1);
        let scene = file.ids("SC").next().unwrap();
        assert_ne!(scene.ptr("camera"), 0);
        assert_eq!(
            scene
                .follow("master_collection")
                .unwrap()
                .list("gobject")
                .count(),
            3
        );
    }

    #[test]
    fn settings_are_validated() {
        for spec in [
            ResetSpec {
                width: 3,
                ..Default::default()
            },
            ResetSpec {
                height: 3,
                ..Default::default()
            },
            ResetSpec {
                samples: 0,
                ..Default::default()
            },
            ResetSpec {
                fps: 0,
                ..Default::default()
            },
        ] {
            assert!(spec.encode().is_err());
        }
    }

    fn bridge(bytes: &[u8]) -> SceneStore {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("reset.blend");
        std::fs::write(&path, bytes).unwrap();
        let mut store = SceneStore::new(Scene::default().build().unwrap());
        load_blend_to_store(&path, &mut store).unwrap();
        store
    }

    #[test]
    fn bsg1_bridge_empty_and_factory() {
        let bytes = ResetSpec {
            width: 320,
            height: 180,
            samples: 8,
            fps: 25,
            factory: false,
        }
        .encode()
        .unwrap();
        let store = bridge(&bytes);
        let snapshot = store.head();
        let root = snapshot.root_record();
        assert_eq!(core_scene::entities(&snapshot).count(), 0);
        assert_eq!(core_scene::ids(&snapshot, root.cameras).count(), 0);
        assert_eq!(core_scene::ids(&snapshot, root.lights).count(), 0);
        assert_eq!(root.fps_num, 25_000);
        assert_eq!(root.fps_den, 1_000);
        let render = snapshot.render_settings();
        assert_eq!((render.width, render.height), (320, 180));
        assert_eq!(render.camera, [0; 16]);

        let bytes = ResetSpec {
            width: 512,
            height: 288,
            samples: 2,
            fps: 30,
            factory: true,
        }
        .encode()
        .unwrap();
        let store = bridge(&bytes);
        let snapshot = store.head();
        let root = snapshot.root_record();
        assert_eq!(core_scene::entities(&snapshot).count(), 3);
        assert_eq!(core_scene::ids(&snapshot, root.cameras).count(), 1);
        assert_eq!(core_scene::ids(&snapshot, root.lights).count(), 1);
        assert_eq!(core_scene::ids(&snapshot, root.geometry).count(), 1);
        let render = snapshot.render_settings();
        assert_eq!((render.width, render.height), (512, 288));
        assert_ne!(render.camera, [0; 16]);
        assert!(snapshot.camera(render.camera).is_some());
        assert_eq!(root.fps_num, 30_000);
        assert_eq!(root.fps_den, 1_000);
        let named: Vec<_> = core_scene::entities(&snapshot)
            .filter_map(|e| {
                snapshot
                    .bytes(e.name)
                    .map(|b| core_scene::decode_string(b, "name").unwrap())
            })
            .collect();
        assert!(named.iter().any(|name| name == "Cube"));
        assert!(named.iter().any(|name| name == "Camera"));
        assert!(named.iter().any(|name| name == "Light"));
    }
}
