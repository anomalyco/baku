//! Construct a 5.3 scene from typed data, without an input file or Blender.
//!
//! `dna.bin.gz` is the little-endian DNA1 payload from ba dev-75 (503.31).
//! `defaults.bin.gz` holds individual struct initializers from the same build:
//! `(u32 SDNA index, TLEN bytes)*`, with pointers cleared, no file paths,
//! session IDs or ID names. Neither contains BHeads, geometry or a scene graph.
//! All references, arrays, lists, shader connections and IDs are constructed here.
use crate::{
    Block, Compression, Dna, Error, Header, Result, compression, write_mesh, write_shader,
};
pub use crate::{write_mesh::Geometry, write_shader::Shader};
use std::{
    collections::{HashMap, HashSet},
    rc::Rc,
};

#[derive(Debug, Clone)]
pub struct Transform {
    pub location: [f32; 3],
    /// XYZ Euler angles, radians.
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
}
impl Default for Transform {
    fn default() -> Self {
        Self {
            location: [0.; 3],
            rotation: [0.; 3],
            scale: [1.; 3],
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MeshObject {
    pub name: String,
    pub transform: Transform,
    pub geometry: Geometry,
}

#[derive(Debug, Clone)]
pub struct Scene {
    /// Every mesh sees the shader slots in this order.
    pub materials: Vec<Shader>,
    pub meshes: Vec<MeshObject>,
    pub camera: Transform,
    pub lens: f32,
    pub light: Transform,
    pub energy: f32,
    pub light_color: [f32; 3],
    pub world_color: [f32; 3],
}
impl Default for Scene {
    fn default() -> Self {
        Self {
            materials: vec![],
            meshes: vec![],
            camera: Transform {
                location: [0., 0., 6.],
                ..Default::default()
            },
            lens: 50.,
            light: Transform {
                location: [2., -2., 4.],
                ..Default::default()
            },
            energy: 1000.,
            light_color: [1.; 3],
            world_color: [0.05; 3],
        }
    }
}

impl Scene {
    pub fn encode(&self, mode: Compression) -> Result<Vec<u8>> {
        self.encode_shared(mode, &[])
    }

    /// Encode the scene, optionally naming the shared mesh datablock of each
    /// mesh object. Objects with the same name share one `ME` datablock and
    /// its `id.us` user count; an absent name means the object owns its mesh.
    pub fn encode_shared(
        &self,
        mode: Compression,
        data_names: &[Option<String>],
    ) -> Result<Vec<u8>> {
        if self.materials.len() > i16::MAX as usize || self.lens <= 0. || self.energy < 0. {
            return Err(Error::Invalid("invalid scene parameters"));
        }
        let mut names = HashSet::from(["Camera", "Light"]);
        for mesh in &self.meshes {
            if !names.insert(&mesh.name) {
                return Err(Error::Invalid("duplicate object name"));
            }
        }
        names.clear();
        for shader in &self.materials {
            if !names.insert(&shader.name) {
                return Err(Error::Invalid("duplicate material name"));
            }
        }
        // Unique mesh datablocks in first-use order: (name, canonical mesh, users).
        let mut groups: Vec<(String, usize, usize)> = Vec::new();
        let mut group_of = Vec::with_capacity(self.meshes.len());
        let mut by_key: HashMap<String, usize> = HashMap::new();
        for (i, mesh) in self.meshes.iter().enumerate() {
            let key = data_names
                .get(i)
                .and_then(|name| name.clone())
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| mesh.name.clone());
            if let Some(&group) = by_key.get(&key) {
                groups[group].2 += 1;
                group_of.push(group);
            } else {
                let group = groups.len();
                by_key.insert(key.clone(), group);
                groups.push((key, i, 1));
                group_of.push(group);
            }
        }
        let mut w = Writer::new()?;
        let objects = w.ids(2 + self.meshes.len());
        let data = w.ids(2 + groups.len());
        let materials = w.ids(self.materials.len());
        let world = w.alloc();
        w.scene(&objects, world)?;
        w.object(objects[0], data[0], "Camera", 11, &self.camera, 0)?;
        w.object(objects[1], data[1], "Light", 10, &self.light, 0)?;
        for (i, m) in self.meshes.iter().enumerate() {
            w.object(
                objects[i + 2],
                data[2 + group_of[i]],
                &m.name,
                1,
                &m.transform,
                materials.len(),
            )?;
        }
        let mut camera = w.record("Camera")?;
        camera.id("CA", "Camera")?;
        camera.floats("lens", &[self.lens])?;
        w.emit("CA", data[0], camera);
        let mut lamp = w.record("Lamp")?;
        lamp.id("LA", "Light")?;
        lamp.floats("energy_new", &[self.energy])?;
        lamp.floats("energy", &[self.energy])?;
        for (field, c) in ["r", "g", "b"].into_iter().zip(self.light_color) {
            lamp.floats(field, &[c])?
        }
        w.emit("LA", data[1], lamp);
        for (group, (name, canonical, users)) in groups.iter().enumerate() {
            let id = data[2 + group];
            write_mesh::emit(
                &mut w,
                id,
                name,
                &self.meshes[*canonical].geometry,
                &materials,
            )?;
            let users = i32::try_from(*users).map_err(|_| Error::Invalid("too many mesh users"))?;
            w.patch_int(id, "id.us", users)?;
        }
        write_shader::world(&mut w, world, self.world_color)?;
        for (shader, id) in self.materials.iter().zip(materials) {
            write_shader::emit(&mut w, id, shader)?;
        }
        w.finish(mode)
    }
}

/// Only internal records from the pinned, validated schema reach the emitter.
pub(crate) struct Record {
    dna: Rc<Dna>,
    sdna: usize,
    bytes: Vec<u8>,
}
impl Record {
    fn field(&mut self, path: &str) -> Result<&mut [u8]> {
        let mut index = self.sdna;
        let mut data = &mut self.bytes[..];
        let mut fields = path.split('.').peekable();
        while let Some(key) = fields.next() {
            let f = self
                .dna
                .field(index, key)
                .ok_or(Error::Invalid("unknown writer field"))?;
            data = &mut data[f.offset..f.offset + f.size];
            if fields.peek().is_some() {
                index = self
                    .dna
                    .find(self.dna.type_name(f.ty))
                    .ok_or(Error::Invalid("not a struct"))?;
            }
        }
        Ok(data)
    }
    pub(crate) fn ptr(&mut self, path: &str, v: u64) -> Result<()> {
        let field = self.field(path)?;
        if field.len() != 8 {
            return Err(Error::Invalid("wrong pointer width"));
        }
        field.copy_from_slice(&v.to_le_bytes());
        Ok(())
    }
    pub(crate) fn int(&mut self, path: &str, v: i32) -> Result<()> {
        let field = self.field(path)?;
        if !matches!(field.len(), 1 | 2 | 4 | 8) {
            return Err(Error::Invalid("wrong integer width"));
        }
        field.copy_from_slice(&(v as i64).to_le_bytes()[..field.len()]);
        Ok(())
    }
    pub(crate) fn floats(&mut self, path: &str, v: &[f32]) -> Result<()> {
        let field = self.field(path)?;
        if field.len() != v.len() * 4 || v.iter().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("invalid float field"));
        }
        for (dst, x) in field.as_chunks_mut::<4>().0.iter_mut().zip(v) {
            dst.copy_from_slice(&x.to_le_bytes())
        }
        Ok(())
    }
    pub(crate) fn text(&mut self, path: &str, v: &str) -> Result<()> {
        let field = self.field(path)?;
        if v.len() >= field.len() || v.contains('\0') {
            return Err(Error::Invalid("invalid text field"));
        }
        field.fill(0);
        field[..v.len()].copy_from_slice(v.as_bytes());
        Ok(())
    }
    pub(crate) fn id(&mut self, code: &str, name: &str) -> Result<()> {
        if name.is_empty() {
            return Err(Error::Invalid("empty ID name"));
        }
        self.text("id.name", &format!("{code}{name}"))
    }
    pub(crate) fn list(&mut self, path: &str, ids: &[u64]) -> Result<()> {
        self.ptr(
            &format!("{path}.first"),
            ids.first().copied().unwrap_or_default(),
        )?;
        self.ptr(
            &format!("{path}.last"),
            ids.last().copied().unwrap_or_default(),
        )
    }
    pub(crate) fn link(&mut self, ids: &[u64], i: usize) -> Result<()> {
        self.ptr("next", ids.get(i + 1).copied().unwrap_or_default())?;
        self.ptr(
            "prev",
            ids.get(i.wrapping_sub(1)).copied().unwrap_or_default(),
        )
    }
}

pub(crate) struct Writer {
    header: Header,
    dna: Rc<Dna>,
    defaults: HashMap<usize, Vec<u8>>,
    next: u64,
    blocks: Vec<(Block, Vec<u8>)>,
}
impl Writer {
    fn new() -> Result<Self> {
        let header = Header::parse(b"BLENDER17-01v0503")?;
        let bytes = compression::decode(include_bytes!("dna.bin.gz"), 1 << 20)?;
        let dna = Rc::new(Dna::parse(&bytes, header)?);
        let bytes = compression::decode(include_bytes!("defaults.bin.gz"), 1 << 20)?;
        let mut rest = &bytes[..];
        let mut defaults = HashMap::new();
        while !rest.is_empty() {
            let key = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            let n = dna
                .structure(key)
                .ok_or(Error::Invalid("bad defaults"))?
                .size;
            defaults.insert(key, rest[4..4 + n].to_vec());
            rest = &rest[4 + n..];
        }
        Ok(Self {
            header,
            dna,
            defaults,
            next: 0x1000,
            blocks: vec![],
        })
    }
    pub(crate) fn alloc(&mut self) -> u64 {
        self.next += 16;
        self.next
    }
    pub(crate) fn ids(&mut self, n: usize) -> Vec<u64> {
        (0..n).map(|_| self.alloc()).collect()
    }
    pub(crate) fn record(&self, ty: &str) -> Result<Record> {
        let sdna = self
            .dna
            .find(ty)
            .ok_or(Error::Invalid("missing writer type"))?;
        let size = self.dna.structure(sdna).unwrap().size;
        let bytes = self
            .defaults
            .get(&sdna)
            .cloned()
            .unwrap_or_else(|| vec![0; size]);
        Ok(Record {
            dna: self.dna.clone(),
            sdna,
            bytes,
        })
    }
    fn push(&mut self, key: &str, old: u64, sdna: usize, count: usize, bytes: Vec<u8>) {
        let mut code = [0; 4];
        code[..key.len()].copy_from_slice(key.as_bytes());
        self.blocks.push((
            Block {
                code,
                old,
                sdna,
                count,
                len: bytes.len(),
                start: 0,
            },
            bytes,
        ));
    }
    pub(crate) fn emit(&mut self, code: &str, id: u64, record: Record) {
        self.push(code, id, record.sdna, 1, record.bytes);
    }
    pub(crate) fn reserve(&mut self, code: &str, id: u64, ty: &str) -> Result<usize> {
        let slot = self.blocks.len();
        self.emit(code, id, self.record(ty)?);
        Ok(slot)
    }
    pub(crate) fn fill(&mut self, slot: usize, record: Record) {
        debug_assert_eq!(self.blocks[slot].0.sdna, record.sdna);
        self.blocks[slot].1 = record.bytes;
    }
    pub(crate) fn raw(&mut self, bytes: Vec<u8>) -> u64 {
        if bytes.is_empty() {
            return 0;
        }
        let id = self.alloc();
        self.push("DATA", id, 0, 1, bytes);
        id
    }
    pub(crate) fn array(&mut self, records: Vec<Record>) -> Result<u64> {
        let Some(first) = records.first() else {
            return Ok(0);
        };
        let sdna = first.sdna;
        if records.iter().any(|r| r.sdna != sdna) {
            return Err(Error::Invalid("mixed array types"));
        }
        let id = self.alloc();
        self.push(
            "DATA",
            id,
            sdna,
            records.len(),
            records.into_iter().flat_map(|r| r.bytes).collect(),
        );
        Ok(id)
    }
    // A current scene without a screen is treated as a library. Give the
    // window one workspace with a single rectangular 3D viewport.
    fn layout(&mut self, screen: u64, scene: u64, camera: u64) -> Result<()> {
        let manager = self.alloc();
        let win = self.alloc();
        let hook = self.alloc();
        let stereo = self.alloc();
        let workspace = self.alloc();
        let layout = self.alloc();
        let relation = self.alloc();
        let mut wm = self.record("wmWindowManager")?;
        wm.id("WM", "WinMan")?;
        wm.list("windows", &[win])?;
        self.emit("WM", manager, wm);
        let mut window = self.record("wmWindow")?;
        window.ptr("scene", scene)?;
        window.ptr("unpinned_scene", scene)?;
        window.ptr("screen", screen)?;
        window.text("view_layer_name", "ViewLayer")?;
        window.ptr("workspace_hook", hook)?;
        window.ptr("stereo3d_format", stereo)?;
        window.int("winid", 1)?;
        self.emit("DATA", win, window);
        let mut active = self.record("WorkSpaceInstanceHook")?;
        active.ptr("active", workspace)?;
        active.ptr("act_layout", layout)?;
        self.emit("DATA", hook, active);
        self.emit("DATA", stereo, self.record("Stereo3dFormat")?);
        let mut ws = self.record("WorkSpace")?;
        ws.id("WS", "Layout")?;
        ws.list("layouts", &[layout])?;
        ws.list("hook_layout_relations", &[relation])?;
        self.emit("WS", workspace, ws);
        let mut item = self.record("WorkSpaceLayout")?;
        item.ptr("screen", screen)?;
        item.text("name", "Layout")?;
        self.emit("DATA", layout, item);
        let mut rel = self.record("WorkSpaceDataRelation")?;
        rel.ptr("parent", hook)?;
        rel.ptr("value", layout)?;
        rel.int("parentid", 1)?;
        self.emit("DATA", relation, rel);

        let verts = self.ids(4);
        let edges = self.ids(4);
        let area = self.alloc();
        let space = self.alloc();
        let region = self.alloc();
        let rv = self.alloc();
        let mut layout = self.record("bScreen")?;
        layout.id("SR", "Layout")?;
        layout.int("winid", 1)?;
        layout.list("vertbase", &verts)?;
        layout.list("edgebase", &edges)?;
        layout.list("areabase", &[area])?;
        self.emit("SN", screen, layout);
        for (i, (x, y)) in [(0, 0), (0, 719), (1279, 719), (1279, 0)]
            .into_iter()
            .enumerate()
        {
            let mut corner = self.record("ScrVert")?;
            corner.link(&verts, i)?;
            corner.int("vec.x", x)?;
            corner.int("vec.y", y)?;
            self.emit("DATA", verts[i], corner);
        }
        for i in 0..4 {
            let mut edge = self.record("ScrEdge")?;
            edge.link(&edges, i)?;
            edge.ptr("v1", verts[i])?;
            edge.ptr("v2", verts[(i + 1) % 4])?;
            self.emit("DATA", edges[i], edge);
        }
        let mut viewport = self.record("ScrArea")?;
        for (key, v) in ["v1", "v2", "v3", "v4"].into_iter().zip(verts) {
            viewport.ptr(key, v)?;
        }
        viewport.int("spacetype", 1)?;
        viewport.list("spacedata", &[space])?;
        viewport.list("regionbase", &[region])?;
        self.emit("DATA", area, viewport);
        let mut window_region = self.record("ARegion")?;
        window_region.ptr("regiondata", rv)?;
        self.emit("DATA", region, window_region);
        self.emit("DATA", rv, self.record("RegionView3D")?);
        let mut view = self.record("View3D")?;
        view.ptr("camera", camera)?;
        self.emit("DATA", space, view);
        Ok(())
    }
    fn scene(&mut self, objects: &[u64], world: u64) -> Result<()> {
        let scene = self.alloc();
        let view = self.alloc();
        let tools = self.alloc();
        let layer = self.alloc();
        let master = self.alloc();
        let bases = self.ids(objects.len());
        let members = self.ids(objects.len());
        let mut global = self.record("FileGlobal")?;
        let screen = self.alloc();
        global.ptr("curscreen", screen)?;
        global.ptr("curscene", scene)?;
        global.ptr("cur_view_layer", view)?;
        self.emit("GLOB", 16, global);
        self.layout(screen, scene, objects[0])?;
        let mut sc = self.record("Scene")?;
        sc.id("SC", "Scene")?;
        sc.ptr("camera", objects[0])?;
        sc.ptr("world", world)?;
        sc.ptr("toolsettings", tools)?;
        sc.list("view_layers", &[view])?;
        sc.ptr("master_collection", master)?;
        // Cycles samples the default shutter curve even with motion blur
        // disabled. Its inline CurveMap stores a count of three, but the
        // samples themselves live in a separate DATA array.
        let slot = self.reserve("SC", scene, "Scene")?;
        let mut points = Vec::new();
        for x in [0., 0.5, 1.] {
            let mut point = self.record("CurveMapPoint")?;
            point.floats("x", &[x])?;
            point.floats("y", &[1.])?;
            points.push(point);
        }
        sc.ptr("r.mblur_shutter_curve.cm.curve", self.array(points)?)?;
        self.fill(slot, sc);
        self.emit("DATA", tools, self.record("ToolSettings")?);
        let mut vl = self.record("ViewLayer")?;
        vl.list("object_bases", &bases)?;
        vl.ptr("basact", bases[0])?;
        vl.list("layer_collections", &[layer])?;
        vl.ptr("active_collection", layer)?;
        self.emit("DATA", view, vl);
        for (i, &object) in objects.iter().enumerate() {
            let mut base = self.record("Base")?;
            base.link(&bases, i)?;
            base.ptr("object", object)?;
            self.emit("DATA", bases[i], base);
        }
        let mut lc = self.record("LayerCollection")?;
        lc.ptr("collection", master)?;
        self.emit("DATA", layer, lc);
        let mut coll = self.record("Collection")?;
        coll.id("GR", "Scene Collection")?;
        coll.ptr("owner_id", scene)?;
        coll.list("gobject", &members)?;
        self.emit("DATA", master, coll);
        for (i, &object) in objects.iter().enumerate() {
            let mut member = self.record("CollectionObject")?;
            member.link(&members, i)?;
            member.ptr("ob", object)?;
            self.emit("DATA", members[i], member);
        }
        Ok(())
    }
    fn object(
        &mut self,
        id: u64,
        data: u64,
        name: &str,
        kind: i32,
        t: &Transform,
        slots: usize,
    ) -> Result<()> {
        let slot = self.reserve("OB", id, "Object")?;
        let mut ob = self.record("Object")?;
        ob.id("OB", name)?;
        ob.int("type", kind)?;
        ob.ptr("data", data)?;
        ob.floats("loc", &t.location)?;
        ob.floats("rot", &t.rotation)?;
        ob.floats("size", &t.scale)?;
        ob.int("totcol", slots as i32)?;
        ob.int("actcol", i32::from(slots != 0))?;
        ob.ptr("mat", self.raw(vec![0; slots * 8]))?;
        ob.ptr("matbits", self.raw(vec![0; slots]))?;
        self.fill(slot, ob);
        Ok(())
    }
    /// Replace one integer field of an already emitted record.
    fn patch_int(&mut self, old: u64, path: &str, value: i32) -> Result<()> {
        let dna = self.dna.clone();
        let (block, bytes) = self
            .blocks
            .iter_mut()
            .find(|(block, _)| block.old == old)
            .ok_or(Error::Invalid("missing emitted record"))?;
        let mut index = block.sdna;
        let mut base = 0usize;
        let segments = path.split('.').collect::<Vec<_>>();
        for (position, key) in segments.iter().enumerate() {
            let f = dna.field(index, key).ok_or(Error::Invalid("unknown writer field"))?;
            base += f.offset;
            if position + 1 == segments.len() {
                let dst = bytes
                    .get_mut(base..base + f.size)
                    .ok_or(Error::Invalid("field outside record"))?;
                let fits = match dst.len() {
                    1 => i8::try_from(value).is_ok(),
                    2 => i16::try_from(value).is_ok(),
                    4 | 8 => true,
                    _ => false,
                };
                if !fits {
                    return Err(Error::Invalid("wrong integer width"));
                }
                dst.copy_from_slice(&i64::from(value).to_le_bytes()[..dst.len()]);
                return Ok(());
            }
            index = dna
                .find(dna.type_name(f.ty))
                .ok_or(Error::Invalid("not a struct"))?;
        }
        Err(Error::Invalid("unknown writer field"))
    }
    fn finish(mut self, mode: Compression) -> Result<Vec<u8>> {
        let id = self.alloc();
        self.push("DNA1", id, 0, 1, self.dna.encode()?);
        self.push("ENDB", 0, 0, 0, vec![]);
        let mut out = self.header.encode()?;
        for (block, bytes) in self.blocks {
            out.extend(block.encode(self.header)?);
            out.extend(bytes);
        }
        match mode {
            Compression::Raw => Ok(out),
            Compression::Zstd => compression::encode(&out, mode),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Blend;

    #[test]
    fn shared_mesh_objects_emit_one_mesh_with_user_count() {
        let mesh = |name: &str, x: f32| MeshObject {
            name: name.into(),
            transform: Transform {
                location: [x, 0., 0.],
                ..Default::default()
            },
            geometry: Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                corner_verts: vec![0, 1, 2],
                face_offsets: vec![0, 3],
                ..Default::default()
            },
        };
        let scene = Scene {
            meshes: vec![mesh("Proto", 0.), mesh("Inst_0", 2.), mesh("Inst_1", 4.)],
            ..Default::default()
        };
        let names = vec![
            Some("Proto".into()),
            Some("Proto".into()),
            Some("Proto".into()),
        ];
        let bytes = scene.encode_shared(Compression::Raw, &names).unwrap();
        let file = Blend::parse(&bytes).unwrap();
        let meshes: Vec<_> = file.ids("ME").collect();
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].int("id.us"), 3);
        let objects: Vec<_> = file.objects().collect();
        let mesh_objects: Vec<_> = objects
            .iter()
            .filter(|object| object.kind == "MESH")
            .collect();
        assert_eq!(mesh_objects.len(), 3);
        assert_eq!(mesh_objects[0].data, meshes[0].old());
        assert_eq!(mesh_objects[1].data, meshes[0].old());
        assert_eq!(mesh_objects[2].data, meshes[0].old());
        assert_eq!(mesh_objects[1].loc, [2., 0., 0.]);
        assert_eq!(mesh_objects[2].loc, [4., 0., 0.]);
    }
}
