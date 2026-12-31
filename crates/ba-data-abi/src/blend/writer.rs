//! Construct a 5.3 scene from typed data, without an input file or Blender.

use super::core::decode_err;
use super::{Compression, Result};
use crate::hook;
use crate::wire::W;

const OP_WRITER_ENCODE: u32 = 0x0299;

fn len_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// Object transform: location, XYZ Euler rotation in radians and scale.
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

/// One mesh object in a generated scene.
#[derive(Debug, Clone, Default)]
pub struct MeshObject {
    pub name: String,
    pub transform: Transform,
    pub geometry: Geometry,
}

/// Complete generated scene description.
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
        let mut w = W::new();
        let mode_tag = match mode {
            Compression::Raw => 0u8,
            Compression::Zstd => 1u8,
        };
        w.u8(mode_tag);
        w.u64(len_u64(self.materials.len()));
        for shader in &self.materials {
            w.str(&shader.name);
            w.f32_4(shader.base_color);
            w.f32(shader.roughness);
            w.f32(shader.metallic);
            w.f32_3(shader.emission_color);
            w.f32(shader.emission_strength);
            w.f32(shader.transmission);
            w.f32(shader.bump_strength);
            w.f32(shader.noise_scale);
        }
        w.u64(len_u64(self.meshes.len()));
        for mesh in &self.meshes {
            w.str(&mesh.name);
            w.f32_3(mesh.transform.location);
            w.f32_3(mesh.transform.rotation);
            w.f32_3(mesh.transform.scale);
            w.f32_3s(&mesh.geometry.positions);
            w.u64(len_u64(mesh.geometry.edges.len()));
            for edge in &mesh.geometry.edges {
                w.i32(edge[0]);
                w.i32(edge[1]);
            }
            w.i32s(&mesh.geometry.face_offsets);
            w.i32s(&mesh.geometry.corner_verts);
            w.f32_2s(&mesh.geometry.uvs);
            w.i32s(&mesh.geometry.material_indices);
        }
        w.f32_3(self.camera.location);
        w.f32_3(self.camera.rotation);
        w.f32_3(self.camera.scale);
        w.f32(self.lens);
        w.f32_3(self.light.location);
        w.f32_3(self.light.rotation);
        w.f32_3(self.light.scale);
        w.f32(self.energy);
        w.f32_3(self.light_color);
        w.f32_3(self.world_color);
        w.u64(len_u64(data_names.len()));
        for name in data_names {
            w.opt_str(name.as_deref());
        }
        let (rc, out) = hook::call(OP_WRITER_ENCODE, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        Ok(out)
    }
}

/// Indexed polygon mesh data in Blender's face-offset (CSR) form.
#[derive(Debug, Clone, Default)]
pub struct Geometry {
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[i32; 2]>,
    pub face_offsets: Vec<i32>,
    pub corner_verts: Vec<i32>,
    pub uvs: Vec<[f32; 2]>,
    pub material_indices: Vec<i32>,
}

/// Procedural material parameters.
#[derive(Debug, Clone)]
pub struct Shader {
    /// Material ID name.
    pub name: String,
    /// Linear RGBA base color of the Principled BSDF.
    pub base_color: [f32; 4],
    /// Principled BSDF roughness factor.
    pub roughness: f32,
    /// Principled BSDF metallic factor.
    pub metallic: f32,
    /// Linear RGB and multiplier of the Principled emission sockets.
    pub emission_color: [f32; 3],
    pub emission_strength: f32,
    /// Principled transmission weight.
    pub transmission: f32,
    /// Bump node strength.
    pub bump_strength: f32,
    /// Noise Texture scale.
    pub noise_scale: f32,
}

impl Default for Shader {
    fn default() -> Self {
        Self {
            name: "Material".to_owned(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            roughness: 0.5,
            metallic: 0.0,
            emission_color: [1.; 3],
            emission_strength: 0.,
            transmission: 0.,
            bump_strength: 1.0,
            noise_scale: 5.0,
        }
    }
}
