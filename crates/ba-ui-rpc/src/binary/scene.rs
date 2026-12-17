use super::*;

record!(Camera {
    name: u32,
    matrix_world: [f32; 16],
    lens_mm: f32,
    sensor_width_mm: f32,
    ortho_scale: f32,
    clip_start: f32,
    clip_end: f32,
    flags: u8
});
record!(Entity { name: u32, kind: u8, parent: u32, collections: Vec<u32> });
#[derive(Clone, Debug, PartialEq)]
pub struct Object {
    pub name: u32,
    pub matrix: Option<[f32; 16]>,
    pub hash: Option<[u8; 32]>,
    pub color: Option<[f32; 4]>,
    pub visible: bool,
    pub polygons: Option<u32>,
}
impl Wire for Object {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        let name = d.get()?;
        let flags = d.get::<u8>()?;
        check(flags < 32)?;
        Ok(Self {
            name,
            matrix: (flags & 1 != 0).then(|| d.get()).transpose()?,
            hash: (flags & 2 != 0).then(|| d.get()).transpose()?,
            color: (flags & 4 != 0).then(|| d.get()).transpose()?,
            visible: flags & 8 != 0,
            polygons: (flags & 16 != 0).then(|| d.get()).transpose()?,
        })
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.put(&self.name)?;
        let flags = u8::from(self.matrix.is_some())
            | u8::from(self.hash.is_some()) << 1
            | u8::from(self.color.is_some()) << 2
            | u8::from(self.visible) << 3
            | u8::from(self.polygons.is_some()) << 4;
        e.put(&flags)?;
        if let Some(x) = &self.matrix {
            e.put(x)?;
        }
        if let Some(x) = &self.hash {
            e.put(x)?;
        }
        if let Some(x) = &self.color {
            e.put(x)?;
        }
        if let Some(x) = &self.polygons {
            e.put(x)?;
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Delta {
    pub revision: u64,
    pub frame: i32,
    pub start: i32,
    pub end: i32,
    pub fps: f32,
    pub sections: u32,
    pub strings: Vec<String>,
    pub camera: Option<Camera>,
    pub cameras: Vec<Camera>,
    pub objects: Vec<Object>,
    pub removed: Vec<u32>,
    pub entities: Vec<Entity>,
    pub blend_path: Option<u32>,
    pub subscription: Option<u64>,
    pub meshes: u32,
}
impl Delta {
    fn validate(&self) -> Result<()> {
        let sid = |&id: &u32| (id as usize) < self.strings.len();
        let f = self.sections;
        check(
            f < 512
                && (f & 1 != 0 || self.entities.is_empty())
                && (f & 2 != 0 || self.frame == 0)
                && (f & 4 != 0 || self.start == 0)
                && (f & 8 != 0 || self.end == 0)
                && (f & 16 != 0 || self.fps == 0.)
                && (f & 32 != 0 || self.camera.is_none())
                && (f & 64 != 0 || self.cameras.is_empty())
                && (f & 128 != 0) == self.blend_path.is_some()
                && (f & 256 != 0) == self.subscription.is_some()
                && self.blend_path.as_ref().is_none_or(sid)
                && self
                    .camera
                    .iter()
                    .chain(&self.cameras)
                    .all(|x| sid(&x.name) && x.flags < 4)
                && self.objects.iter().all(|x| sid(&x.name))
                && self.removed.iter().all(sid)
                && self.entities.iter().all(|x| {
                    sid(&x.name)
                        && x.kind <= 9
                        && (x.parent == u32::MAX || sid(&x.parent))
                        && x.collections.iter().all(sid)
                })
                && self.meshes as usize <= MAX_COUNT,
        )
    }
}
impl Wire for Delta {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        let revision = d.get()?;
        let frame = d.get()?;
        let start = d.get()?;
        let end = d.get()?;
        let fps = d.get()?;
        let has_camera = d.get::<bool>()?;
        let sections = d.get::<u32>()?;
        let v = Self {
            revision,
            frame,
            start,
            end,
            fps,
            sections,
            strings: d.get()?,
            camera: has_camera.then(|| d.get()).transpose()?,
            cameras: d.get()?,
            objects: d.get()?,
            removed: d.get()?,
            entities: if sections & 1 != 0 { d.get()? } else { vec![] },
            blend_path: (sections & 128 != 0).then(|| d.get()).transpose()?,
            subscription: (sections & 256 != 0).then(|| d.get()).transpose()?,
            meshes: d.get()?,
        };
        v.validate()?;
        Ok(v)
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        self.validate()?;
        e.put(&self.revision)?;
        e.put(&self.frame)?;
        e.put(&self.start)?;
        e.put(&self.end)?;
        e.put(&self.fps)?;
        e.put(&self.camera.is_some())?;
        e.put(&self.sections)?;
        e.put(&self.strings)?;
        if let Some(camera) = &self.camera {
            e.put(camera)?;
        }
        e.put(&self.cameras)?;
        e.put(&self.objects)?;
        e.put(&self.removed)?;
        if self.sections & 1 != 0 {
            e.put(&self.entities)?;
        }
        if let Some(v) = self.blend_path {
            e.put(&v)?;
        }
        if let Some(v) = self.subscription {
            e.put(&v)?;
        }
        e.put(&self.meshes)
    }
}
record!(Rig { name: u32, bones: Vec<u32> });
record!(Skin {
    object: u32,
    hash: [u8; 32],
    rig: u32,
    vertices: u32,
    bind: [f32; 16],
    mesh_to_rig: [f32; 16],
    preserve_volume: bool
});
record!(Pack{
    revision: u64, start: i32, end: i32, fps: f32, frames: u32, strings: Vec<String>,
    objects: Vec<u32>, cameras: Vec<u32>, rigs: Vec<Rig>, skins: Vec<Skin>, include_skin: bool
});
impl Pack {
    pub fn layout(&self) -> Result<playback::Layout> {
        let sid = |&id: &u32| (id as usize) < self.strings.len();
        check(
            i64::from(self.end) - i64::from(self.start) + 1 == i64::from(self.frames)
                && self.objects.iter().all(sid)
                && self
                    .cameras
                    .iter()
                    .all(|&i| (i as usize) < self.objects.len())
                && self
                    .rigs
                    .iter()
                    .all(|r| sid(&r.name) && r.bones.iter().all(sid))
                && self
                    .skins
                    .iter()
                    .all(|s| sid(&s.object) && (s.rig as usize) < self.rigs.len()),
        )?;
        let bones = self
            .rigs
            .iter()
            .try_fold(0usize, |n, r| n.checked_add(r.bones.len()))
            .ok_or_else(invalid)?;
        let vertices = self
            .skins
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.vertices as usize))
            .ok_or_else(invalid)?;
        playback::Layout::new(
            self.frames as usize,
            self.objects.len(),
            self.cameras.len(),
            bones,
            vertices,
        )
        .ok_or_else(invalid)
    }
}
