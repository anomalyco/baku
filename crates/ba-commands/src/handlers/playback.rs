//! Sample an inclusive timeline range on the actor. Only owned bytes leave the
//! transaction; no evaluated pointer survives a depsgraph update.
use super::{
    asset::{Handles, rna::R},
    jobs, watch,
};
use ba_protocol::watch::{
    TOTAL,
    playback::{Layout, Range, SCHEMA},
};
use blender_sys::BlenderEngine;
use glam::Mat4;
use serde_json::{Value, json};

pub(super) mod skin;
type Result<T> = std::result::Result<T, String>;
const TOO_LARGE: &str = "playback pack too large; request a shorter range";

/// Keep original (not evaluated) RNA handles under the caller's Handles scope.
/// Record before writing, and attempt *all* restores even after the first error.
pub(super) struct Restore<'a> {
    engine: &'a BlenderEngine,
    scene: R,
    frame: i32,
    subframe: f32,
    flags: Vec<(R, bool)>,
    pending: bool,
}

impl<'a> Restore<'a> {
    pub(super) fn capture(engine: &'a BlenderEngine, scene: R) -> Result<Self> {
        Ok(Self {
            engine,
            scene,
            frame: scene.int("frame_current")?,
            subframe: scene.num("frame_subframe")?,
            flags: vec![],
            pending: true,
        })
    }
    pub(super) fn mute(&mut self, modifier: R) -> Result<()> {
        let enabled = modifier.boolean("show_viewport")?;
        self.flags.push((modifier, enabled));
        if enabled {
            modifier.set_bool("show_viewport", false)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        let mut errors = Vec::new();
        // Return to the requested time while the expensive stacks are still
        // muted. Re-evaluate the restored stacks only once.
        let seek = if self.subframe == 0. {
            self.engine
                .scene_set_frame(self.frame)
                .map_err(|e| e.message)
        } else {
            self.scene.frame_set(self.frame, self.subframe)
        };
        if let Err(e) = seek {
            errors.push(e);
        }
        for &(modifier, original) in self.flags.iter().rev() {
            if modifier.boolean("show_viewport") != Ok(original)
                && let Err(e) = modifier.set_bool("show_viewport", original)
            {
                errors.push(e);
            }
        }
        if let Err(e) = self.engine.depsgraph_update() {
            errors.push(e.message);
        }
        if self.scene.int("frame_current") != Ok(self.frame)
            || self.scene.num("frame_subframe").map(f32::to_bits) != Ok(self.subframe.to_bits())
            || self
                .flags
                .iter()
                .any(|&(m, v)| m.boolean("show_viewport") != Ok(v))
        {
            errors.push("playback state restoration mismatch".into());
        }
        self.pending = !errors.is_empty();
        if self.pending {
            return Err(errors.join("; "));
        }
        Ok(())
    }
}
impl Drop for Restore<'_> {
    fn drop(&mut self) {
        if self.pending
            && let Err(e) = self.finish()
        {
            eprintln!("playback restore: {e}");
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Pose {
    matrix: Mat4,
    visible: bool,
}

fn pose(ob: R, eval: R, mesh: bool) -> Result<Pose> {
    let visible = !ob.boolean("hide_viewport")?
        && !ob.boolean("hide_render")?
        && (!mesh || !matches!(ob.string("display_type")?.as_str(), "WIRE" | "BOUNDS"))
        && ob.call_bool("visible_get")?;
    Ok(Pose {
        matrix: eval.matrix("matrix_world")?,
        visible,
    })
}

struct Track {
    object: R,
    name: String,
    mesh: bool,
    camera: bool,
    initial: Pose,
    samples: Option<Vec<Pose>>,
    lenses: Vec<[f32; 2]>,
}

pub(super) struct Rig {
    pub(super) object: R,
    name: String,
    pub(super) bones: Vec<String>,
    indices: Vec<usize>,
}

impl Rig {
    pub(super) fn read(object: R, name: String) -> Result<Self> {
        let mut bones = vec![];
        let mut indices = vec![];
        for (i, p) in object
            .ptr("pose")?
            .ptr("bones")?
            .items()?
            .into_iter()
            .enumerate()
        {
            if p.ptr("bone")?.boolean("use_deform")? {
                bones.push(p.string("name")?);
                indices.push(i);
            }
        }
        if bones.len() > u16::MAX as usize {
            return Err("too many deform bones".into());
        }
        Ok(Self {
            object,
            name,
            bones,
            indices,
        })
    }
    pub(super) fn sample(&self, graph: R, out: &mut Vec<Mat4>) -> Result<()> {
        let eval = self.object.call("evaluated_get", &[graph])?;
        let world = eval.matrix("matrix_world")?;
        let pose = eval.ptr("pose")?.ptr("bones")?.items()?;
        for &i in &self.indices {
            let bone = pose.get(i).ok_or("missing pose bone")?;
            // Blender's channel matrix includes the inverse rest transform.
            out.push(world * bone.matrix("matrix_channel")?);
        }
        Ok(())
    }
}

fn check_cancel() -> Result<()> {
    if jobs::is_cancelled() {
        Err("playback cancelled".into())
    } else {
        Ok(())
    }
}

pub fn capture(engine: &BlenderEngine, range: Range, revision: u64) -> Result<(Value, Vec<u8>)> {
    let _handles = Handles::acquire()?;
    let context = R::context()?;
    let scene = context.ptr("scene")?;
    let (start, end, skin) = range
        .resolve(scene.int("frame_start")?, scene.int("frame_end")?)
        .ok_or("invalid playback range")?;
    let render = scene.ptr("render")?;
    let fps = render.num("fps")? / render.num("fps_base")?;
    let graph = context.call("evaluated_depsgraph_get", &[])?;
    let objects = scene.ptr("objects")?;
    if objects.len()? > 32768 {
        return Err("too many objects".into());
    }
    let entries = objects
        .items()?
        .into_iter()
        .map(|o| Ok((o, o.string("type")?, o.string("name_full")?)))
        .collect::<Result<Vec<_>>>()?;
    watch::check_sources(graph, &entries)?;
    let mut rigs = vec![];
    let mut tracks = vec![];
    let mut heavy = vec![];
    let mut arms = vec![];
    for (ob, kind, name) in entries {
        let mesh = kind == "MESH";
        let camera = kind == "CAMERA";
        let rig = kind == "ARMATURE";
        if rig {
            rigs.push(Rig::read(ob, name.clone())?);
        }
        if mesh {
            if ob.ptr("data")?.boolean("is_editmode")? {
                return Err("exit mesh edit mode before playback".into());
            }
            for m in ob.ptr("modifiers")?.items()? {
                match m.string("type")?.as_str() {
                    "ARMATURE" => arms.push(m),
                    "NODES" | "BEVEL" | "WEIGHTED_NORMAL" | "SUBSURF" | "SOLIDIFY" => heavy.push(m),
                    _ => (),
                }
            }
        }
        let initial = pose(ob, ob.call("evaluated_get", &[graph])?, mesh)?;
        let always = camera || rig || ob.string("parent_type")? == "BONE";
        tracks.push(Track {
            object: ob,
            name,
            mesh,
            camera,
            initial,
            samples: always.then(Vec::new),
            lenses: vec![],
        });
    }
    let frames = (end - start + 1) as usize;
    let bones = rigs.iter().map(|r| r.bones.len()).sum();
    let cameras = tracks.iter().filter(|t| t.camera).count();
    let mut active = tracks.iter().filter(|t| t.samples.is_some()).count();
    Layout::new(frames, active, cameras, bones, 0).ok_or(TOO_LARGE)?;
    let mut skins = if skin {
        skin::collect(graph, &tracks, &rigs)?
    } else {
        vec![]
    };
    let vertices = skins.iter().map(|s| s.vertices()).sum();
    let layout = |n| Layout::new(frames, n, cameras, bones, vertices).ok_or(TOO_LARGE);
    layout(active)?;
    let mut restore = Restore::capture(engine, scene)?;
    for m in arms {
        restore.mute(m)?;
    }
    if !skins.is_empty() {
        let graph = context.call("evaluated_depsgraph_get", &[])?;
        for skin in &mut skins {
            check_cancel()?;
            skin.read_rest(graph, &rigs)?;
        }
    }
    for m in heavy {
        restore.mute(m)?;
    }
    let mut palettes = Vec::with_capacity(frames * bones);
    for (f, frame) in (start..=end).enumerate() {
        check_cancel()?;
        engine.scene_set_frame(frame).map_err(|e| e.message)?;
        let graph = context.call("evaluated_depsgraph_get", &[])?;
        for t in &mut tracks {
            let eval = t.object.call("evaluated_get", &[graph])?;
            let sample = pose(t.object, eval, t.mesh)?;
            // Compare with the snapshot too: a single-frame chunk may be
            // constant within its range but different from the bind frame.
            if t.samples.is_none() && sample != t.initial {
                active += 1;
                layout(active)?;
                let mut v = Vec::with_capacity(frames);
                v.resize(f, t.initial);
                t.samples = Some(v);
            }
            if let Some(v) = &mut t.samples {
                v.push(sample);
            }
            if t.camera {
                let data = eval.ptr("data")?;
                t.lenses.push([data.num("lens")?, data.num("ortho_scale")?]);
            }
        }
        for rig in &rigs {
            rig.sample(graph, &mut palettes)?;
        }
    }
    restore.finish()?;
    let offsets = layout(active)?;
    let mut bytes = vec![0; offsets.bytes];
    let mut animated_objects = vec![];
    let mut animated_cameras = vec![];
    for t in tracks {
        let Some(samples) = t.samples else { continue };
        let index = animated_objects.len();
        let row = json!({"name":t.name,"index":index});
        if t.camera {
            for (f, lens) in t.lenses.into_iter().enumerate() {
                floats(
                    &mut bytes,
                    offsets.camera_lenses + (f * cameras + animated_cameras.len()) * 8,
                    lens,
                );
            }
            animated_cameras.push(row.clone());
        }
        for (f, sample) in samples.into_iter().enumerate() {
            let i = f * active + index;
            floats(&mut bytes, i * 64, sample.matrix.to_cols_array());
            bytes[offsets.visibility + i] = u8::from(sample.visible);
        }
        animated_objects.push(row);
    }
    for (i, m) in palettes.into_iter().enumerate() {
        floats(
            &mut bytes,
            offsets.bone_palettes + i * 64,
            m.to_cols_array(),
        );
    }
    let armatures = rigs
        .iter()
        .map(|r| json!({"name":r.name,"bone_names":r.bones,"bone_count":r.bones.len()}))
        .collect::<Vec<_>>();
    let mut first = 0;
    let mut skinned_meshes = vec![];
    for skin in skins {
        skinned_meshes.push(skin.write(&mut bytes, offsets, first));
        first += skin.vertices();
    }
    let header = json!({"schema":SCHEMA,"scene_revision":revision,"frame_start":start,"frame_end":end,
        "frame_count":frames,"fps":fps,"include_skin":skin,"animated_objects":animated_objects,
        "animated_cameras":animated_cameras,"armatures":armatures,"skinned_meshes":skinned_meshes,
        "binary_bytes":bytes.len(),"offsets":offsets});
    Ok((header, bytes))
}

fn floats<const N: usize>(out: &mut [u8], at: usize, values: [f32; N]) {
    for (chunk, v) in out[at..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

#[test]
fn unwind_after_a_seek_restores_both_modifier_states() {
    use super::asset::rna::Arg;
    blender_sys::shared_engine(|engine| {
        engine.file_reset(320, 240, 1, 24).unwrap();
        engine
            .op_call_json("mesh.primitive_cube_add", "{}", None)
            .unwrap();
        engine.scene_set_frame(7).unwrap();
        let _handles = Handles::acquire().unwrap();
        let context = R::context().unwrap();
        let scene = context.ptr("scene").unwrap();
        let modifiers = context
            .ptr("view_layer")
            .unwrap()
            .ptr("objects")
            .unwrap()
            .ptr("active")
            .unwrap()
            .ptr("modifiers")
            .unwrap();
        let make = |name| {
            modifiers
                .make("new", &[Arg::Str(name), Arg::Str("BEVEL")])
                .unwrap()
        };
        let on = make("On");
        let off = make("Off");
        off.set_bool("show_viewport", false).unwrap();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut guard = Restore::capture(engine, scene).unwrap();
            guard.mute(on).unwrap();
            guard.mute(off).unwrap();
            engine.scene_set_frame(14).unwrap();
            assert!(!on.boolean("show_viewport").unwrap());
            panic!("interrupted sample");
        }))
        .unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"interrupted sample"));
        assert_eq!(scene.int("frame_current").unwrap(), 7);
        assert!(on.boolean("show_viewport").unwrap());
        assert!(!off.boolean("show_viewport").unwrap());
    });
}
