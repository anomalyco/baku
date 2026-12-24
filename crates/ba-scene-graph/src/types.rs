use crate::{Error, H, Id, MaterialGraph, NULL, wire::Codec};
use std::collections::BTreeMap;

pub type Affine = [f32; 12];
pub const IDENTITY: Affine = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
pub type Directory = BTreeMap<Id, H>;
pub type PageDirectory = [H; 256];

// The schema and the codec are derived from the same ordered field list.
// stringify! is applied per token so formatting isn't part of the fingerprint.
macro_rules! records {
    ($($name:ident { $($field:ident:$ty:ty),* $(,)? })*)=>{
        pub(crate) const LAYOUT:&str=concat!($(stringify!($name),"{",$(stringify!($field),":",stringify!($ty),",",)*"}",)*);
        $(
        #[derive(Clone,Debug,PartialEq)]
        pub struct $name { $(pub $field:$ty,)* }
        impl Codec for $name {
            fn put(&self,b:&mut Vec<u8>){$(self.$field.put(b);)*}
            fn read(c:&mut &[u8])->Result<Self,Error>{Ok(Self{$($field:Codec::read(c)?,)*})}
        }
        )*
    }
}
records! {
    Root {document_id:Id,scene_id:Id,frame:i32,subframe:f32,fps_num:u32,fps_den:u32,required:u64,
        pages:H,geometry:H,materials:H,cameras:H,lights:H,world:H,render:H,color:H,assets:H,provenance:H}
    MeshRecord {subtype:u32,flags:u32,vertices:u32,triangles:u32,
        positions:H,indices:H,normals:H,uv:H,tri_material:H,tri_flags:H,attrs:H,slots:H,author_topology:H,deform:H}
    Attribute {name:H,domain:u16,format:u16,semantic:u16,flags:u16,count:u64,data:H}
    Entity {id:Id,parent:Id,geometry:Id,override_slots:H,visibility:u32,flags:u32,transform:Affine,motion:H,attrs:H,name:H}
    Motion {n:u32,mode:u32,open:f32,close:f32,times:H,values:H}
    Camera {entity:Id,projection:u32,fit:u32,lens_mm:f32,sensor_x_mm:f32,sensor_y_mm:f32,
        shift_x:f32,shift_y:f32,ortho_scale:f32,near:f32,far:f32,focus_m:f32,fstop:f32,
        aperture_ratio:f32,blade_rotation:f32,blades:u32,options:H}
    Light {entity:Id,kind:u32,flags:u32,rgb:[f32;3],energy:f32,size_x:f32,size_y:f32,radius:f32,
        spot_angle:f32,blend:f32,sun_angle:f32,shader:H,options:H}
    World {shader:H,environment:H,rotation:Affine,strength:f32,visibility:u32,options:H}
    RenderSettings {width:u32,height:u32,aspect:[f32;2],border:[f32;4],shutter:[f32;2],
        samples:u32,seed:u32,camera:Id,options:H}
    ColorConfig {ocio_digest:H,linear_space:H,display:H,view:H,look:H,exposure:f32,gamma:f32}
}

impl Entity {
    /// A real object with all render rays disabled still participates in a
    /// Blender full-scene export. Synthetic invisible emitters/proxies do not.
    pub const AUTHORED_HIDDEN: u32 = 1;

    pub fn new(id: Id) -> Self {
        Self {
            id,
            parent: [0; 16],
            geometry: [0; 16],
            override_slots: NULL,
            visibility: 63,
            flags: 0,
            transform: IDENTITY,
            motion: NULL,
            attrs: NULL,
            name: NULL,
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub corner_normals: bool,
    pub uv: Vec<[f32; 2]>,
    pub tri_material: Vec<u32>,
    pub tri_flags: Vec<u8>,
    pub attrs: Vec<Attribute>,
    pub slots: Vec<Id>,
    pub author_topology: H,
    pub deform: H,
}

#[derive(Default, Clone, Debug)]
pub struct AssetIndex(pub BTreeMap<Id, Vec<u8>>);

impl AssetIndex {
    /// Hash the encoded container before joining borrowed tiles. The asset ID
    /// is a truncated digest; never silently alias another value at that ID.
    pub fn intern_encoded(
        &mut self,
        mut parts: Vec<std::borrow::Cow<'_, [u8]>>,
    ) -> Result<H, Error> {
        let len = parts
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.len()))
            .ok_or(Error::Size)?;
        let count = i32::try_from(len).map_err(|_| Error::Size)? as u64;
        let mut hasher = crate::wire::slab_hasher(13, 1, 1, count, count);
        for part in &parts {
            crate::wire::update_bytes(&mut hasher, part);
        }
        let hash: H = hasher.finalize().into();
        let id = hash[..16].try_into().unwrap();
        match self.0.entry(id) {
            std::collections::btree_map::Entry::Occupied(entry) => {
                let mut remaining = entry.get().as_slice();
                for part in parts {
                    remaining = remaining.strip_prefix(part.as_ref()).ok_or(Error::Digest)?;
                }
                if !remaining.is_empty() {
                    return Err(Error::Digest);
                }
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                if parts.len() == 1 {
                    entry.insert(parts.pop().unwrap().into_owned());
                } else {
                    let mut bytes = Vec::with_capacity(len);
                    for part in parts {
                        bytes.extend_from_slice(&part);
                    }
                    entry.insert(bytes);
                }
            }
        }
        Ok(hash)
    }
}

/// Builder inputs. BTreeMap order is the raw ID byte order, independent of
/// insertion sequence. Extra streams can be interned in `resources` by hash.
#[derive(Clone)]
pub struct Scene {
    pub document_id: Id,
    pub scene_id: Id,
    pub frame: i32,
    pub subframe: f32,
    pub fps: [u32; 2],
    pub entities: BTreeMap<Id, Entity>,
    pub meshes: BTreeMap<Id, Mesh>,
    pub materials: BTreeMap<Id, MaterialGraph>,
    pub cameras: BTreeMap<Id, Camera>,
    pub lights: BTreeMap<Id, Light>,
    pub world: World,
    pub render: RenderSettings,
    pub color: ColorConfig,
    pub assets: AssetIndex,
    pub provenance: String,
    pub resources: crate::Resources,
}
impl Default for Scene {
    fn default() -> Self {
        let mut resources = crate::Resources::default();
        let linear_space = resources.string("scene_linear").unwrap();
        let display = resources.string("sRGB").unwrap();
        let view = resources.string("Standard").unwrap();
        Self {
            document_id: [1; 16],
            scene_id: [2; 16],
            frame: 1,
            subframe: 0.,
            fps: [24, 1],
            entities: BTreeMap::new(),
            meshes: BTreeMap::new(),
            materials: BTreeMap::new(),
            cameras: BTreeMap::new(),
            lights: BTreeMap::new(),
            assets: AssetIndex::default(),
            world: World {
                shader: NULL,
                environment: NULL,
                rotation: IDENTITY,
                strength: 1.,
                visibility: 63,
                options: NULL,
            },
            render: RenderSettings {
                width: 1920,
                height: 1080,
                aspect: [1., 1.],
                border: [0., 0., 1., 1.],
                shutter: [0., 0.],
                samples: 1,
                seed: 0,
                camera: [0; 16],
                options: NULL,
            },
            color: ColorConfig {
                ocio_digest: NULL,
                linear_space,
                display,
                view,
                look: NULL,
                exposure: 0.,
                gamma: 1.,
            },
            provenance: "native".into(),
            resources,
        }
    }
}
