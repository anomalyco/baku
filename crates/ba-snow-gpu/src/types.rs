use bytemuck::{Pod, Zeroable};

/// One material point as authored by the host. Positions are world metres.
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SnowParticle {
    pub position: [f32; 3],
    /// Share of a full particle volume (`spacing^3`) this point carries, in `(0, 1]`.
    pub fill: f32,
    pub velocity: [f32; 3],
    /// Index into the session's material table.
    pub material: u32,
    /// Plastic volumetric log strain: positive compacted, negative loosened.
    pub compaction: f32,
    /// Broken bond share: 0 intact, 1 cohesionless.
    pub damage: f32,
    /// Snow resting above this point, metres. Seeds the resting stress.
    pub overburden: f32,
    pub reserved: u32,
}

/// Extracted snow surface for one frame, world metres.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SnowMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    /// Per vertex: compaction 0..1, broken bonds 0..1, wetness 0..1, exposure 0..1.
    pub surface: Vec<[f32; 4]>,
    /// Metres per second.
    pub velocities: Vec<[f32; 3]>,
    /// Optional per-vertex liquid pigment stain: `[r, g, b, stain_amount]` in `0..1`.
    /// Empty when snow-liquid coupling is not active (zero overhead).
    pub stain: Vec<[f32; 4]>,
    /// Optional per-vertex refrozen ice glaze fraction in `0..1`.
    /// Empty when snow-liquid coupling is not active (zero overhead).
    pub glaze: Vec<f32>,
}

/// Airborne crystal, aggregate or powder grain.
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AirborneSnow {
    pub position: [f32; 3],
    /// Half of the maximum dimension, metres.
    pub radius: f32,
    pub velocity: [f32; 3],
    /// See [`AirKind`].
    pub kind: u32,
    /// Unit quaternion, xyzw.
    pub rotation: [f32; 4],
    /// Snow mass this element stands for, kilograms.
    pub mass: f32,
    /// Seconds since birth.
    pub age: f32,
    /// Stable for the lifetime of the element.
    pub id: u32,
    /// Powder and fragments store the donor material in the upper byte.
    pub seed: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum AirKind {
    Dendrite = 0,
    Plate = 1,
    Graupel = 2,
    Aggregate = 3,
    Powder = 4,
    /// Released porous clod. Shares powder shading but retains its orientation.
    Fragment = 5,
}

/// Accumulated per-vertex snow contact feedback on a tracked solid or actor mesh.
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct SolidVertexContact {
    /// Packed snow adherence in `[0, 1]`.
    pub snow_pack: f32,
    /// Surface wetness / moisture darkening in `[0, 1]`.
    pub snow_wet: f32,
    /// Alignment padding (always zero).
    pub _pad: [f32; 2],
    /// Accumulated pigment stain `[r, g, b, a]` in `[0, 1]`.
    pub snow_stain: [f32; 4],
}

/// All per-vertex contact feedback for one tracked collider mesh in a frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SolidContactFrame {
    pub collider_index: u32,
    pub vertices: Vec<SolidVertexContact>,
}

/// A snow clump that clings to a tracked solid surface and is carried by it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ClingPoint {
    pub position: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
    pub collider_index: u32,
    pub tri_index: u32,
    pub bary_u: f32,
    pub bary_v: f32,
    pub normal_offset: f32,
    pub pack: f32,
    pub wet: f32,
    pub random: f32,
    pub id: u32,
}

const _: () = assert!(core::mem::size_of::<ClingPoint>() == 64);

/// Everything one frame hands to a renderer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SnowFrame {
    pub frame: u32,
    pub mesh: SnowMesh,
    pub air: Vec<AirborneSnow>,
    pub contacts: Vec<SolidContactFrame>,
    pub cling: Vec<ClingPoint>,
}
