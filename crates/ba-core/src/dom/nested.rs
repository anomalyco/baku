//! Nested typed CRUD for modifiers, constraints, shader node trees and
//! armature bones. Every record is written with the real SDNA layouts and is
//! owned by its enclosing ID; mutations stage through [`Edit`] and publish
//! atomically through [`NativeEngine`].

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use std::collections::{HashMap, HashSet};

const MAX_TEXT: usize = 63;
const SOCK_COLLAPSED: i64 = 1 << 6;
const SOCK_IS_LINKED: i64 = 1 << 2;
const NODE_FLAG_DEFAULT: i64 = 65539;
const NODE_FLAG_OUTPUT: i64 = 65619;

/// Socket type codes stored in `bNodeSocket.type`.
pub const SOCKET_FLOAT: i16 = 0;
pub const SOCKET_VECTOR: i16 = 1;
pub const SOCKET_RGBA: i16 = 2;
pub const SOCKET_SHADER: i16 = 3;
pub const SOCKET_BOOLEAN: i16 = 4;
pub const SOCKET_INT: i16 = 6;
pub const SOCKET_STRING: i16 = 7;
pub const SOCKET_OBJECT: i16 = 8;
pub const SOCKET_IMAGE: i16 = 9;
pub const SOCKET_GEOMETRY: i16 = 10;
pub const SOCKET_COLLECTION: i16 = 11;
pub const SOCKET_TEXTURE: i16 = 12;
pub const SOCKET_MATERIAL: i16 = 13;
pub const SOCKET_ROTATION: i16 = 14;
pub const SOCKET_MENU: i16 = 15;
pub const SOCKET_MATRIX: i16 = 16;
pub const SOCKET_BUNDLE: i16 = 17;
pub const SOCKET_CLOSURE: i16 = 18;

#[derive(Clone, Copy)]
struct ModifierSpec {
    name: &'static str,
    id: i32,
    ty: &'static str,
}

const MODIFIER_SPECS: &[ModifierSpec] = &[
    ModifierSpec {
        name: "SUBSURF",
        id: 1,
        ty: "SubsurfModifierData",
    },
    ModifierSpec {
        name: "LATTICE",
        id: 2,
        ty: "LatticeModifierData",
    },
    ModifierSpec {
        name: "CURVE",
        id: 3,
        ty: "CurveModifierData",
    },
    ModifierSpec {
        name: "BUILD",
        id: 4,
        ty: "BuildModifierData",
    },
    ModifierSpec {
        name: "MIRROR",
        id: 5,
        ty: "MirrorModifierData",
    },
    ModifierSpec {
        name: "DECIMATE",
        id: 6,
        ty: "DecimateModifierData",
    },
    ModifierSpec {
        name: "WAVE",
        id: 7,
        ty: "WaveModifierData",
    },
    ModifierSpec {
        name: "ARMATURE",
        id: 8,
        ty: "ArmatureModifierData",
    },
    ModifierSpec {
        name: "HOOK",
        id: 9,
        ty: "HookModifierData",
    },
    ModifierSpec {
        name: "SOFT_BODY",
        id: 10,
        ty: "SoftbodyModifierData",
    },
    ModifierSpec {
        name: "BOOLEAN",
        id: 11,
        ty: "BooleanModifierData",
    },
    ModifierSpec {
        name: "ARRAY",
        id: 12,
        ty: "ArrayModifierData",
    },
    ModifierSpec {
        name: "EDGE_SPLIT",
        id: 13,
        ty: "EdgeSplitModifierData",
    },
    ModifierSpec {
        name: "DISPLACE",
        id: 14,
        ty: "DisplaceModifierData",
    },
    ModifierSpec {
        name: "UV_PROJECT",
        id: 15,
        ty: "UVProjectModifierData",
    },
    ModifierSpec {
        name: "SMOOTH",
        id: 16,
        ty: "SmoothModifierData",
    },
    ModifierSpec {
        name: "CAST",
        id: 17,
        ty: "CastModifierData",
    },
    ModifierSpec {
        name: "MESH_DEFORM",
        id: 18,
        ty: "MeshDeformModifierData",
    },
    ModifierSpec {
        name: "PARTICLE_SYSTEM",
        id: 19,
        ty: "ParticleSystemModifierData",
    },
    ModifierSpec {
        name: "PARTICLE_INSTANCE",
        id: 20,
        ty: "ParticleInstanceModifierData",
    },
    ModifierSpec {
        name: "EXPLODE",
        id: 21,
        ty: "ExplodeModifierData",
    },
    ModifierSpec {
        name: "CLOTH",
        id: 22,
        ty: "ClothModifierData",
    },
    ModifierSpec {
        name: "COLLISION",
        id: 23,
        ty: "CollisionModifierData",
    },
    ModifierSpec {
        name: "BEVEL",
        id: 24,
        ty: "BevelModifierData",
    },
    ModifierSpec {
        name: "SHRINKWRAP",
        id: 25,
        ty: "ShrinkwrapModifierData",
    },
    ModifierSpec {
        name: "FLUID_SIM",
        id: 26,
        ty: "FluidsimModifierData",
    },
    ModifierSpec {
        name: "MASK",
        id: 27,
        ty: "MaskModifierData",
    },
    ModifierSpec {
        name: "SIMPLE_DEFORM",
        id: 28,
        ty: "SimpleDeformModifierData",
    },
    ModifierSpec {
        name: "MULTIRES",
        id: 29,
        ty: "MultiresModifierData",
    },
    ModifierSpec {
        name: "SURFACE",
        id: 30,
        ty: "SurfaceModifierData",
    },
    ModifierSpec {
        name: "SHAPE_KEY",
        id: 32,
        ty: "ShapeKeyModifierData",
    },
    ModifierSpec {
        name: "SOLIDIFY",
        id: 33,
        ty: "SolidifyModifierData",
    },
    ModifierSpec {
        name: "SCREW",
        id: 34,
        ty: "ScrewModifierData",
    },
    ModifierSpec {
        name: "WARP",
        id: 35,
        ty: "WarpModifierData",
    },
    ModifierSpec {
        name: "WEIGHT_VG_EDIT",
        id: 36,
        ty: "WeightVGEditModifierData",
    },
    ModifierSpec {
        name: "WEIGHT_VG_MIX",
        id: 37,
        ty: "WeightVGMixModifierData",
    },
    ModifierSpec {
        name: "WEIGHT_VG_PROXIMITY",
        id: 38,
        ty: "WeightVGProximityModifierData",
    },
    ModifierSpec {
        name: "OCEAN",
        id: 39,
        ty: "OceanModifierData",
    },
    ModifierSpec {
        name: "DYNAMIC_PAINT",
        id: 40,
        ty: "DynamicPaintModifierData",
    },
    ModifierSpec {
        name: "REMESH",
        id: 41,
        ty: "RemeshModifierData",
    },
    ModifierSpec {
        name: "SKIN",
        id: 42,
        ty: "SkinModifierData",
    },
    ModifierSpec {
        name: "LAPLACIAN_SMOOTH",
        id: 43,
        ty: "LaplacianSmoothModifierData",
    },
    ModifierSpec {
        name: "TRIANGULATE",
        id: 44,
        ty: "TriangulateModifierData",
    },
    ModifierSpec {
        name: "UV_WARP",
        id: 45,
        ty: "UVWarpModifierData",
    },
    ModifierSpec {
        name: "MESH_CACHE",
        id: 46,
        ty: "MeshCacheModifierData",
    },
    ModifierSpec {
        name: "LAPLACIAN_DEFORM",
        id: 47,
        ty: "LaplacianDeformModifierData",
    },
    ModifierSpec {
        name: "WIREFRAME",
        id: 48,
        ty: "WireframeModifierData",
    },
    ModifierSpec {
        name: "DATA_TRANSFER",
        id: 49,
        ty: "DataTransferModifierData",
    },
    ModifierSpec {
        name: "NORMAL_EDIT",
        id: 50,
        ty: "NormalEditModifierData",
    },
    ModifierSpec {
        name: "CORRECTIVE_SMOOTH",
        id: 51,
        ty: "CorrectiveSmoothModifierData",
    },
    ModifierSpec {
        name: "MESH_SEQUENCE_CACHE",
        id: 52,
        ty: "MeshSeqCacheModifierData",
    },
    ModifierSpec {
        name: "SURFACE_DEFORM",
        id: 53,
        ty: "SurfaceDeformModifierData",
    },
    ModifierSpec {
        name: "WEIGHTED_NORMAL",
        id: 54,
        ty: "WeightedNormalModifierData",
    },
    ModifierSpec {
        name: "WELD",
        id: 55,
        ty: "WeldModifierData",
    },
    ModifierSpec {
        name: "FLUID",
        id: 56,
        ty: "FluidModifierData",
    },
    ModifierSpec {
        name: "NODES",
        id: 57,
        ty: "NodesModifierData",
    },
    ModifierSpec {
        name: "MESH_TO_VOLUME",
        id: 58,
        ty: "MeshToVolumeModifierData",
    },
    ModifierSpec {
        name: "VOLUME_DISPLACE",
        id: 59,
        ty: "VolumeDisplaceModifierData",
    },
    ModifierSpec {
        name: "VOLUME_TO_MESH",
        id: 60,
        ty: "VolumeToMeshModifierData",
    },
];

fn modifier_spec(kind: &str) -> Result<ModifierSpec> {
    let key = normalize_kind(kind);
    MODIFIER_SPECS
        .iter()
        .find(|spec| spec.name == key)
        .copied()
        .ok_or_else(|| ShimError::unsupported(format!("unsupported modifier kind {kind:?}")))
}

fn modifier_kind_name(id: i32) -> &'static str {
    MODIFIER_SPECS
        .iter()
        .find(|spec| spec.id == id)
        .map_or("OTHER", |spec| spec.name)
}

#[derive(Clone, Copy)]
struct ConstraintSpec {
    name: &'static str,
    id: i32,
    ty: &'static str,
}

const CONSTRAINT_SPECS: &[ConstraintSpec] = &[
    ConstraintSpec {
        name: "CHILD_OF",
        id: 1,
        ty: "bChildOfConstraint",
    },
    ConstraintSpec {
        name: "TRACK_TO",
        id: 2,
        ty: "bTrackToConstraint",
    },
    ConstraintSpec {
        name: "IK",
        id: 3,
        ty: "bKinematicConstraint",
    },
    ConstraintSpec {
        name: "FOLLOW_PATH",
        id: 4,
        ty: "bFollowPathConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_ROTATION",
        id: 5,
        ty: "bRotLimitConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_LOCATION",
        id: 6,
        ty: "bLocLimitConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_SCALE",
        id: 7,
        ty: "bSizeLimitConstraint",
    },
    ConstraintSpec {
        name: "COPY_ROTATION",
        id: 8,
        ty: "bRotateLikeConstraint",
    },
    ConstraintSpec {
        name: "COPY_LOCATION",
        id: 9,
        ty: "bLocateLikeConstraint",
    },
    ConstraintSpec {
        name: "COPY_SCALE",
        id: 10,
        ty: "bSizeLikeConstraint",
    },
    ConstraintSpec {
        name: "ACTION",
        id: 12,
        ty: "bActionConstraint",
    },
    ConstraintSpec {
        name: "LOCKED_TRACK",
        id: 13,
        ty: "bLockTrackConstraint",
    },
    ConstraintSpec {
        name: "LOCK_TRACK",
        id: 13,
        ty: "bLockTrackConstraint",
    },
    ConstraintSpec {
        name: "LIMIT_DISTANCE",
        id: 14,
        ty: "bDistLimitConstraint",
    },
    ConstraintSpec {
        name: "STRETCH_TO",
        id: 15,
        ty: "bStretchToConstraint",
    },
    ConstraintSpec {
        name: "FLOOR",
        id: 16,
        ty: "bMinMaxConstraint",
    },
    ConstraintSpec {
        name: "MIN_MAX",
        id: 16,
        ty: "bMinMaxConstraint",
    },
    ConstraintSpec {
        name: "CLAMP_TO",
        id: 18,
        ty: "bClampToConstraint",
    },
    ConstraintSpec {
        name: "TRANSFORM",
        id: 19,
        ty: "bTransformConstraint",
    },
    ConstraintSpec {
        name: "SHRINKWRAP",
        id: 20,
        ty: "bShrinkwrapConstraint",
    },
    ConstraintSpec {
        name: "DAMPED_TRACK",
        id: 21,
        ty: "bDampTrackConstraint",
    },
    ConstraintSpec {
        name: "SPLINE_IK",
        id: 22,
        ty: "bSplineIKConstraint",
    },
    ConstraintSpec {
        name: "COPY_TRANSFORMS",
        id: 23,
        ty: "bTransLikeConstraint",
    },
    ConstraintSpec {
        name: "MAINTAIN_VOLUME",
        id: 24,
        ty: "bSameVolumeConstraint",
    },
    ConstraintSpec {
        name: "SAME_VOLUME",
        id: 24,
        ty: "bSameVolumeConstraint",
    },
    ConstraintSpec {
        name: "PIVOT",
        id: 25,
        ty: "bPivotConstraint",
    },
    ConstraintSpec {
        name: "FOLLOW_TRACK",
        id: 26,
        ty: "bFollowTrackConstraint",
    },
    ConstraintSpec {
        name: "CAMERA_SOLVER",
        id: 27,
        ty: "bCameraSolverConstraint",
    },
    ConstraintSpec {
        name: "OBJECT_SOLVER",
        id: 28,
        ty: "bObjectSolverConstraint",
    },
    ConstraintSpec {
        name: "TRANSFORM_CACHE",
        id: 29,
        ty: "bTransformCacheConstraint",
    },
    ConstraintSpec {
        name: "ARMATURE",
        id: 30,
        ty: "bArmatureConstraint",
    },
    ConstraintSpec {
        name: "GEOMETRY_ATTRIBUTE",
        id: 31,
        ty: "bGeometryAttributeConstraint",
    },
];

fn constraint_spec(kind: &str) -> Result<ConstraintSpec> {
    let key = normalize_kind(kind);
    CONSTRAINT_SPECS
        .iter()
        .find(|spec| spec.name == key)
        .copied()
        .ok_or_else(|| ShimError::unsupported(format!("unsupported constraint kind {kind:?}")))
}

fn constraint_kind_name(id: i32) -> &'static str {
    CONSTRAINT_SPECS
        .iter()
        .find(|spec| spec.id == id)
        .map_or("OTHER", |spec| spec.name)
}

fn normalize_kind(kind: &str) -> String {
    kind.trim()
        .chars()
        .map(|ch| match ch {
            '-' | ' ' => '_',
            other => other.to_ascii_uppercase(),
        })
        .collect()
}

fn text_arg(value: &str, max: usize, what: &str) -> Result<()> {
    if value.is_empty() {
        return Err(ShimError::value(format!("empty {what}")));
    }
    if value.len() > max {
        return Err(ShimError::value(format!("{what} too long")));
    }
    if value.contains('\0') {
        return Err(ShimError::value(format!("NUL in {what}")));
    }
    Ok(())
}

fn fit_prefix(value: &str, max: usize) -> &str {
    if value.len() <= max {
        return value;
    }
    let mut end = max;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

fn unique_child_name(base: &str, max: usize, existing: &[String]) -> String {
    if !existing.iter().any(|name| name == base) {
        return base.to_owned();
    }
    let mut index = 1usize;
    loop {
        let suffix = format!(".{index:03}");
        let prefix = fit_prefix(base, max.saturating_sub(suffix.len()));
        let candidate = format!("{prefix}{suffix}");
        if !existing.iter().any(|name| name == &candidate) {
            return candidate;
        }
        index += 1;
    }
}

fn finite3(values: [f32; 3], what: &str) -> Result<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(ShimError::value(format!("non-finite {what}")))
    }
}

fn legacy_node_type(idname: &str) -> i16 {
    match idname {
        "ShaderNodeValToRGB" => 104,
        "ShaderNodeOutputMaterial" => 124,
        "ShaderNodeOutputWorld" => 125,
        "ShaderNodeBackground" => 130,
        "ShaderNodeBsdfGlass" => 132,
        "ShaderNodeEmission" => 133,
        "ShaderNodeTexImage" => 143,
        "ShaderNodeTexNoise" => 150,
        "ShaderNodeTexCoord" => 155,
        "ShaderNodeBump" => 170,
        "ShaderNodeBsdfPrincipled" => 193,
        _ => 0,
    }
}

fn socket_type_from_idname(idname: &str) -> Result<i16> {
    match idname {
        "NodeSocketFloat"
        | "NodeSocketFloatFactor"
        | "NodeSocketFloatPercentage"
        | "NodeSocketFloatAngle"
        | "NodeSocketFloatDistance"
        | "NodeSocketFloatTime"
        | "NodeSocketFloatUnsigned" => return Ok(SOCKET_FLOAT),
        "NodeSocketVector"
        | "NodeSocketVectorXYZ"
        | "NodeSocketVectorDirection"
        | "NodeSocketVectorEuler"
        | "NodeSocketVectorTranslation"
        | "NodeSocketVectorVelocity"
        | "NodeSocketVectorAcceleration"
        | "NodeSocketVectorFactor" => return Ok(SOCKET_VECTOR),
        "NodeSocketColor" | "NodeSocketRGBA" => return Ok(SOCKET_RGBA),
        "NodeSocketShader" => return Ok(SOCKET_SHADER),
        "NodeSocketBool" | "NodeSocketBoolean" => return Ok(SOCKET_BOOLEAN),
        "NodeSocketInt"
        | "NodeSocketIntFactor"
        | "NodeSocketIntPercentage"
        | "NodeSocketIntUnsigned" => return Ok(SOCKET_INT),
        "NodeSocketString" => return Ok(SOCKET_STRING),
        "NodeSocketObject" => return Ok(SOCKET_OBJECT),
        "NodeSocketImage" => return Ok(SOCKET_IMAGE),
        "NodeSocketGeometry" => return Ok(SOCKET_GEOMETRY),
        "NodeSocketCollection" => return Ok(SOCKET_COLLECTION),
        "NodeSocketTexture" => return Ok(SOCKET_TEXTURE),
        "NodeSocketMaterial" => return Ok(SOCKET_MATERIAL),
        "NodeSocketRotation" => return Ok(SOCKET_ROTATION),
        "NodeSocketMenu" => return Ok(SOCKET_MENU),
        "NodeSocketMatrix" => return Ok(SOCKET_MATRIX),
        "NodeSocketBundle" => return Ok(SOCKET_BUNDLE),
        "NodeSocketClosure" => return Ok(SOCKET_CLOSURE),
        _ => {}
    }
    if idname.starts_with("NodeSocketFloat") {
        Ok(SOCKET_FLOAT)
    } else if idname.starts_with("NodeSocketInt") {
        Ok(SOCKET_INT)
    } else if idname.starts_with("NodeSocketBool") {
        Ok(SOCKET_BOOLEAN)
    } else if idname.starts_with("NodeSocketVector") {
        Ok(SOCKET_VECTOR)
    } else if idname.starts_with("NodeSocketColor") || idname.starts_with("NodeSocketRGBA") {
        Ok(SOCKET_RGBA)
    } else if idname.starts_with("NodeSocketShader") {
        Ok(SOCKET_SHADER)
    } else if idname.starts_with("NodeSocketString") {
        Ok(SOCKET_STRING)
    } else if idname.starts_with("NodeSocketObject") {
        Ok(SOCKET_OBJECT)
    } else if idname.starts_with("NodeSocketImage") {
        Ok(SOCKET_IMAGE)
    } else if idname.starts_with("NodeSocketGeometry") {
        Ok(SOCKET_GEOMETRY)
    } else if idname.starts_with("NodeSocketCollection") {
        Ok(SOCKET_COLLECTION)
    } else if idname.starts_with("NodeSocketTexture") {
        Ok(SOCKET_TEXTURE)
    } else if idname.starts_with("NodeSocketMaterial") {
        Ok(SOCKET_MATERIAL)
    } else if idname.starts_with("NodeSocketRotation") {
        Ok(SOCKET_ROTATION)
    } else if idname.starts_with("NodeSocketMenu") {
        Ok(SOCKET_MENU)
    } else if idname.starts_with("NodeSocketMatrix") {
        Ok(SOCKET_MATRIX)
    } else if idname.starts_with("NodeSocketBundle") {
        Ok(SOCKET_BUNDLE)
    } else if idname.starts_with("NodeSocketClosure") {
        Ok(SOCKET_CLOSURE)
    } else {
        Err(ShimError::unsupported(format!(
            "unsupported node socket idname {idname:?}"
        )))
    }
}

fn socket_default_type(socket_type: i16) -> Option<&'static str> {
    match socket_type {
        SOCKET_FLOAT => Some("bNodeSocketValueFloat"),
        SOCKET_VECTOR => Some("bNodeSocketValueVector"),
        SOCKET_RGBA => Some("bNodeSocketValueRGBA"),
        SOCKET_BOOLEAN => Some("bNodeSocketValueBoolean"),
        SOCKET_INT => Some("bNodeSocketValueInt"),
        SOCKET_STRING => Some("bNodeSocketValueString"),
        SOCKET_OBJECT => Some("bNodeSocketValueObject"),
        SOCKET_IMAGE => Some("bNodeSocketValueImage"),
        SOCKET_COLLECTION => Some("bNodeSocketValueCollection"),
        SOCKET_TEXTURE => Some("bNodeSocketValueTexture"),
        SOCKET_MATERIAL => Some("bNodeSocketValueMaterial"),
        SOCKET_ROTATION => Some("bNodeSocketValueRotation"),
        SOCKET_MENU => Some("bNodeSocketValueMenu"),
        _ => None,
    }
}

fn init_socket_value(e: &mut Edit<'_>, key: Key, socket_type: i16) -> Result<()> {
    match socket_type {
        SOCKET_FLOAT => {
            e.int(key, "subtype", 0)?;
            e.floats(key, "value", &[0.0_f32])?;
            e.floats(key, "min", &[f32::MIN])?;
            e.floats(key, "max", &[f32::MAX])?;
        }
        SOCKET_INT => {
            e.int(key, "subtype", 0)?;
            e.int(key, "value", 0)?;
            e.int(key, "min", i64::from(i32::MIN))?;
            e.int(key, "max", i64::from(i32::MAX))?;
        }
        SOCKET_BOOLEAN => {
            e.int(key, "value", 0)?;
        }
        SOCKET_VECTOR => {
            e.int(key, "subtype", 0)?;
            e.floats(key, "value", &[0.0_f32; 4])?;
            e.floats(key, "min", &[f32::MIN])?;
            e.floats(key, "max", &[f32::MAX])?;
            e.int(key, "dimensions", 3)?;
        }
        SOCKET_RGBA => {
            e.floats(key, "value", &[0.0_f32, 0.0, 0.0, 1.0])?;
        }
        SOCKET_STRING => {
            e.int(key, "subtype", 0)?;
            e.string(key, "value", "")?;
        }
        SOCKET_ROTATION => {
            e.floats(key, "value_euler", &[0.0_f32; 3])?;
        }
        SOCKET_MENU => {
            e.int(key, "value", 0)?;
        }
        SOCKET_OBJECT | SOCKET_IMAGE | SOCKET_COLLECTION | SOCKET_TEXTURE | SOCKET_MATERIAL => {}
        _ => {}
    }
    Ok(())
}

fn init_modifier_defaults(e: &mut Edit<'_>, key: Key, kind_id: i32) -> Result<()> {
    match kind_id {
        1 => {
            e.int(key, "subdivType", 0)?;
            e.int(key, "levels", 1)?;
            e.int(key, "renderLevels", 2)?;
            e.int(key, "quality", 3)?;
        }
        5 => {
            e.int(key, "axis", 1)?;
            e.int(key, "flag", 1 << 3)?;
        }
        12 => {
            e.int(key, "count", 2)?;
        }
        24 => {
            e.floats(key, "value", &[0.1_f32])?;
            e.int(key, "res", 1)?;
        }
        _ => {}
    }
    Ok(())
}

fn init_constraint_defaults(e: &mut Edit<'_>, key: Key, kind_id: i32) -> Result<()> {
    match kind_id {
        1 => {
            e.int(key, "flag", 511)?;
        }
        2 => {
            e.int(key, "reserved1", 4)?;
            e.int(key, "reserved2", 1)?;
        }
        8..=10 => {
            e.int(key, "flag", 7)?;
        }
        21 => {
            e.int(key, "trackflag", 1)?;
        }
        _ => {}
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct LinkInfo {
    key: Key,
    fromnode: u64,
    tonode: u64,
    fromsock: u64,
    tosock: u64,
}

struct SocketUpdate {
    key: Key,
    link: Option<u64>,
    flag: i64,
}

struct NodeRemovalPlan {
    tree: Key,
    links: Vec<Key>,
    sockets: Vec<(Key, &'static str, Key)>,
    nodes: Vec<Key>,
    data_delete: Vec<Key>,
    socket_updates: Vec<SocketUpdate>,
}

impl NativeEngine {
    fn tree_link_infos(&self, tree: Handle) -> Result<Vec<LinkInfo>> {
        let mut infos = Vec::new();
        for handle in self.collection_items(tree, "links")? {
            let value = self.value(handle)?;
            if value.ty() != "bNodeLink" {
                return Err(ShimError::invalid("tree links contain a non-link record"));
            }
            infos.push(LinkInfo {
                key: handle.key,
                fromnode: value.ptr("fromnode"),
                tonode: value.ptr("tonode"),
                fromsock: value.ptr("fromsock"),
                tosock: value.ptr("tosock"),
            });
        }
        Ok(infos)
    }

    fn socket_updates_for_removed_links(
        &self,
        tree: Handle,
        infos: &[LinkInfo],
        removed: &HashSet<Key>,
        removed_sockets: &HashSet<Key>,
    ) -> Result<Vec<SocketUpdate>> {
        let owner = tree.key.owner;
        let mut remaining_first: HashMap<Key, u64> = HashMap::new();
        let mut affected: HashSet<Key> = HashSet::new();
        for info in infos {
            if removed.contains(&info.key) {
                for old in [info.fromsock, info.tosock] {
                    if old == 0 {
                        continue;
                    }
                    let key = Key::data(owner, old);
                    if !removed_sockets.contains(&key) {
                        affected.insert(key);
                    }
                }
            } else {
                for old in [info.fromsock, info.tosock] {
                    if old == 0 {
                        continue;
                    }
                    let key = Key::data(owner, old);
                    remaining_first.entry(key).or_insert(info.key.old);
                }
            }
        }
        let mut updates = Vec::new();
        for key in affected {
            let Ok(handle) = self.handle(key) else {
                continue;
            };
            let value = self.value(handle)?;
            if value.ty() != "bNodeSocket" {
                continue;
            }
            let old_link = value.ptr("link");
            let old_flag = value.int("flag");
            let replacement = remaining_first.get(&key).copied().unwrap_or(0);
            let flag = if replacement != 0 {
                old_flag | SOCK_IS_LINKED
            } else {
                old_flag & !SOCK_IS_LINKED
            };
            updates.push(SocketUpdate {
                key,
                link: (old_link != 0).then_some(replacement),
                flag,
            });
        }
        Ok(updates)
    }

    fn node_removal_plan(
        &self,
        tree: Handle,
        nodes: &[Handle],
        remove_all_links: bool,
    ) -> Result<NodeRemovalPlan> {
        let owner = tree.key.owner;
        let mut node_keys = Vec::with_capacity(nodes.len());
        let node_set: HashSet<Key> = nodes.iter().map(|node| node.key).collect();
        let mut sockets = Vec::new();
        let mut socket_set = HashSet::new();
        let mut data_delete = HashSet::new();
        for &node in nodes {
            let value = self.value(node)?;
            if value.ty() != "bNode" {
                return Err(ShimError::invalid("expected a node"));
            }
            node_keys.push(node.key);
            let storage = value.ptr("storage");
            if storage != 0 {
                data_delete.insert(Key::data(owner, storage));
            }
            for list in ["inputs", "outputs"] {
                for socket in self.collection_items(node, list)? {
                    let socket_value = self.value(socket)?;
                    if socket_value.ty() != "bNodeSocket" {
                        return Err(ShimError::invalid(
                            "node socket list contains a non-socket record",
                        ));
                    }
                    let default_value = socket_value.ptr("default_value");
                    if default_value != 0 {
                        data_delete.insert(Key::data(owner, default_value));
                    }
                    sockets.push((node.key, list, socket.key));
                    socket_set.insert(socket.key);
                }
            }
        }
        let infos = self.tree_link_infos(tree)?;
        let mut removed_links = HashSet::new();
        for info in &infos {
            let from_node = Key::data(owner, info.fromnode);
            let to_node = Key::data(owner, info.tonode);
            let from_sock = Key::data(owner, info.fromsock);
            let to_sock = Key::data(owner, info.tosock);
            if remove_all_links
                || node_set.contains(&from_node)
                || node_set.contains(&to_node)
                || socket_set.contains(&from_sock)
                || socket_set.contains(&to_sock)
            {
                removed_links.insert(info.key);
            }
        }
        let socket_updates =
            self.socket_updates_for_removed_links(tree, &infos, &removed_links, &socket_set)?;
        Ok(NodeRemovalPlan {
            tree: tree.key,
            links: removed_links.into_iter().collect(),
            sockets,
            nodes: node_keys,
            data_delete: data_delete.into_iter().collect(),
            socket_updates,
        })
    }

    fn collect_bone_tree(&self, armature: Handle) -> Result<Vec<Handle>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut stack: Vec<Handle> = self.root_bones(armature)?;
        stack.reverse();
        while let Some(handle) = stack.pop() {
            if !seen.insert(handle.key) {
                continue;
            }
            let value = self.value(handle)?;
            if value.ty() != "Bone" {
                return Err(ShimError::invalid(
                    "armature bone list contains a non-bone record",
                ));
            }
            out.push(handle);
            let children = self.bone_children(handle)?;
            for child in children.into_iter().rev() {
                stack.push(child);
            }
        }
        Ok(out)
    }

    /// List an object's modifier records in ListBase order.
    pub fn modifiers(&self, object: Handle) -> Result<Vec<Handle>> {
        if self.value(object)?.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.collection_items(object, "modifiers")
    }

    /// Find a modifier on an object by its (unique) name.
    pub fn find_modifier(&self, object: Handle, name: &str) -> Result<Handle> {
        for handle in self.modifiers(object)? {
            if self.value(handle)?.string("modifier.name") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("modifier {name:?}")))
    }

    /// Return the canonical modifier kind name for a modifier record.
    pub fn modifier_kind(&self, modifier: Handle) -> Result<&'static str> {
        let value = self.value(modifier)?;
        let base = value
            .field("modifier")
            .ok_or_else(|| ShimError::invalid("expected a modifier record"))?;
        Ok(modifier_kind_name(base.int("type") as i32))
    }

    /// Create a real SDNA modifier record under an object and append it to
    /// `Object.modifiers`. Names are made unique within the object.
    pub fn create_modifier(&mut self, object: Handle, kind: &str, name: &str) -> Result<Handle> {
        let spec = modifier_spec(kind)?;
        text_arg(name, MAX_TEXT, "modifier name")?;
        if self.value(object)?.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        let owner = object.key.owner;
        let object_key = object.key;
        let name = name.to_owned();
        let key = self.edit(move |e| {
            let existing: Vec<String> = e
                .value(object_key)?
                .list("modifiers")
                .map(|item| item.string("modifier.name").to_owned())
                .collect();
            let unique = unique_child_name(&name, MAX_TEXT, &existing);
            let item = e.add(owner, spec.ty, 1)?;
            e.string(item, "modifier.name", &unique)?;
            e.int(item, "modifier.type", i64::from(spec.id))?;
            e.int(item, "modifier.mode", 3)?;
            e.int(item, "modifier.flag", 0)?;
            init_modifier_defaults(e, item, spec.id)?;
            e.push(object_key, "modifiers", item)?;
            Ok(item)
        })?;
        self.handle(key)
    }

    /// Unlink and delete one modifier record from an object.
    pub fn remove_modifier(&mut self, object: Handle, modifier: Handle) -> Result<()> {
        if self.value(object)?.ty() != "Object" {
            return Err(ShimError::invalid("expected an Object"));
        }
        self.writable(object)?;
        if self.kind(modifier)? != Kind::Modifier {
            return Err(ShimError::invalid("expected a modifier"));
        }
        if !self
            .collection_items(object, "modifiers")?
            .iter()
            .any(|handle| handle.key == modifier.key)
        {
            return Err(ShimError::missing("modifier is not on this object"));
        }
        let object_key = object.key;
        let modifier_key = modifier.key;
        self.edit(move |e| {
            e.unlink(object_key, "modifiers", modifier_key)?;
            e.delete(modifier_key)
        })
    }

    /// List an Object's or pose channel's constraint records.
    pub fn constraints(&self, owner: Handle) -> Result<Vec<Handle>> {
        let ty = self.value(owner)?.ty();
        if !matches!(ty, "Object" | "bPoseChannel") {
            return Err(ShimError::invalid("expected an Object or pose channel"));
        }
        self.collection_items(owner, "constraints")
    }

    /// Find a constraint on an Object or pose channel by name.
    pub fn find_constraint(&self, owner: Handle, name: &str) -> Result<Handle> {
        for handle in self.constraints(owner)? {
            if self.value(handle)?.string("name") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("constraint {name:?}")))
    }

    /// Return the canonical constraint kind name.
    pub fn constraint_kind(&self, constraint: Handle) -> Result<&'static str> {
        let value = self.value(constraint)?;
        if value.ty() != "bConstraint" {
            return Err(ShimError::invalid("expected a constraint"));
        }
        Ok(constraint_kind_name(value.int("type") as i32))
    }

    /// Create a constraint and its real typed data block under an Object or
    /// pose channel. Names are made unique within the owner.
    pub fn create_constraint(
        &mut self,
        owner_handle: Handle,
        kind: &str,
        name: &str,
    ) -> Result<Handle> {
        let spec = constraint_spec(kind)?;
        text_arg(name, MAX_TEXT, "constraint name")?;
        let owner_ty = self.value(owner_handle)?.ty();
        if !matches!(owner_ty, "Object" | "bPoseChannel") {
            return Err(ShimError::invalid("expected an Object or pose channel"));
        }
        self.writable(owner_handle)?;
        let id_owner = owner_handle.key.owner;
        let owner_key = owner_handle.key;
        let name = name.to_owned();
        let key = self.edit(move |e| {
            let existing: Vec<String> = e
                .value(owner_key)?
                .list("constraints")
                .map(|item| item.string("name").to_owned())
                .collect();
            let unique = unique_child_name(&name, MAX_TEXT, &existing);
            let constraint = e.add(id_owner, "bConstraint", 1)?;
            let data = e.add(id_owner, spec.ty, 1)?;
            e.ptr(constraint, "data", data.old)?;
            e.int(constraint, "type", i64::from(spec.id))?;
            e.int(constraint, "flag", 0)?;
            e.int(constraint, "ownspace", 0)?;
            e.int(constraint, "tarspace", 0)?;
            e.int(constraint, "ui_expand_flag", 0)?;
            e.floats(constraint, "enforce", &[1.0_f32])?;
            e.floats(constraint, "headtail", &[0.0_f32])?;
            e.string(constraint, "name", &unique)?;
            init_constraint_defaults(e, data, spec.id)?;
            e.push(owner_key, "constraints", constraint)?;
            Ok(constraint)
        })?;
        self.handle(key)
    }

    /// Unlink and delete a constraint and its typed data block.
    pub fn remove_constraint(&mut self, owner_handle: Handle, constraint: Handle) -> Result<()> {
        let owner_ty = self.value(owner_handle)?.ty();
        if !matches!(owner_ty, "Object" | "bPoseChannel") {
            return Err(ShimError::invalid("expected an Object or pose channel"));
        }
        self.writable(owner_handle)?;
        let value = self.value(constraint)?;
        if value.ty() != "bConstraint" {
            return Err(ShimError::invalid("expected a constraint"));
        }
        let data_old = value.ptr("data");
        if !self
            .collection_items(owner_handle, "constraints")?
            .iter()
            .any(|handle| handle.key == constraint.key)
        {
            return Err(ShimError::missing("constraint is not on this owner"));
        }
        let owner_key = owner_handle.key;
        let constraint_key = constraint.key;
        let id_owner = owner_handle.key.owner;
        self.edit(move |e| {
            e.unlink(owner_key, "constraints", constraint_key)?;
            if data_old != 0 {
                let data_key = Key::data(id_owner, data_old);
                if e.bytes(data_key).is_ok() {
                    e.delete(data_key)?;
                }
            }
            e.delete(constraint_key)
        })
    }

    /// Return the embedded shader node tree of a Material or World, if present.
    pub fn node_tree(&self, owner: Handle) -> Result<Option<Handle>> {
        let ty = self.value(owner)?.ty();
        if !matches!(ty, "Material" | "World") {
            return Err(ShimError::invalid("expected a Material or World"));
        }
        self.ptr(owner, "nodetree")
    }

    /// Create an embedded shader `bNodeTree` and attach it to a Material or
    /// World through `nodetree`, enabling `use_nodes`.
    pub fn create_node_tree(&mut self, owner: Handle, name: &str) -> Result<Handle> {
        text_arg(name, 255, "node tree name")?;
        let owner_ty = self.value(owner)?.ty();
        if !matches!(owner_ty, "Material" | "World") {
            return Err(ShimError::invalid("expected a Material or World"));
        }
        self.writable(owner)?;
        if self.value(owner)?.ptr("nodetree") != 0 {
            return Err(ShimError::value("owner already has a node tree"));
        }
        let id_owner = owner.key.owner;
        let owner_key = owner.key;
        let owner_old = owner.key.old;
        let full_name = format!("NT{name}");
        let key = self.edit(move |e| {
            let tree = e.add(id_owner, "bNodeTree", 1)?;
            e.string(tree, "id.name", &full_name)?;
            e.int(tree, "id.us", 1)?;
            e.string(tree, "idname", "ShaderNodeTree")?;
            e.int(tree, "type", 0)?;
            e.int(tree, "next_node_identifier_seed", 1)?;
            e.int(tree, "default_group_node_width", 140)?;
            e.ptr(tree, "owner_id", owner_old)?;
            e.ptr(owner_key, "nodetree", tree.old)?;
            e.int(owner_key, "use_nodes", 1)?;
            Ok(tree)
        })?;
        self.handle(key)
    }

    /// Return an existing embedded tree or create one when absent.
    pub fn ensure_node_tree(&mut self, owner: Handle, name: &str) -> Result<Handle> {
        if let Some(tree) = self.node_tree(owner)? {
            return Ok(tree);
        }
        self.create_node_tree(owner, name)
    }

    /// List a tree's nodes in ListBase order.
    pub fn nodes(&self, tree: Handle) -> Result<Vec<Handle>> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.collection_items(tree, "nodes")
    }

    /// List a tree's links in ListBase order.
    pub fn links(&self, tree: Handle) -> Result<Vec<Handle>> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.collection_items(tree, "links")
    }

    /// Find a node by name (or user label).
    pub fn find_node(&self, tree: Handle, name: &str) -> Result<Handle> {
        for handle in self.nodes(tree)? {
            let value = self.value(handle)?;
            if value.string("name") == name || value.string("label") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("node {name:?}")))
    }

    /// List a node's input sockets.
    pub fn inputs(&self, node: Handle) -> Result<Vec<Handle>> {
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        self.collection_items(node, "inputs")
    }

    /// List a node's output sockets.
    pub fn outputs(&self, node: Handle) -> Result<Vec<Handle>> {
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        self.collection_items(node, "outputs")
    }

    /// List all sockets of a node: inputs first, then outputs.
    pub fn sockets(&self, node: Handle) -> Result<Vec<Handle>> {
        let mut all = self.inputs(node)?;
        all.extend(self.outputs(node)?);
        Ok(all)
    }

    /// Find a socket on a node by identifier, display name, or idname.
    pub fn find_socket(&self, node: Handle, name: &str) -> Result<Handle> {
        for handle in self.sockets(node)? {
            let value = self.value(handle)?;
            if value.string("identifier") == name
                || value.string("name") == name
                || value.string("idname") == name
            {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("socket {name:?}")))
    }

    /// Create a node record in a tree, at the origin.
    pub fn create_node(&mut self, tree: Handle, idname: &str, name: &str) -> Result<Handle> {
        self.create_node_at(tree, idname, name, [0.0, 0.0])
    }

    /// Create a node record at a UI location. The node name is made unique in
    /// the tree and its identifier is allocated monotonically.
    pub fn create_node_at(
        &mut self,
        tree: Handle,
        idname: &str,
        name: &str,
        location: [f32; 2],
    ) -> Result<Handle> {
        text_arg(idname, MAX_TEXT, "node idname")?;
        text_arg(name, MAX_TEXT, "node name")?;
        if !location.iter().all(|value| value.is_finite()) {
            return Err(ShimError::value("non-finite node location"));
        }
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        let owner = tree.key.owner;
        let tree_key = tree.key;
        let idname = idname.to_owned();
        let name = name.to_owned();
        let key = self.edit(move |e| {
            let view = e.value(tree_key)?;
            let mut existing = Vec::new();
            let mut max_identifier = 0i64;
            let mut count = 0i64;
            let has_seed = view.field("next_node_identifier_seed").is_some();
            for item in view.list("nodes") {
                existing.push(item.string("name").to_owned());
                max_identifier = max_identifier.max(item.int("identifier"));
                count += 1;
            }
            if max_identifier >= i64::from(i32::MAX) {
                return Err(ShimError::range("node identifier space exhausted"));
            }
            let unique = unique_child_name(&name, MAX_TEXT, &existing);
            let identifier = max_identifier.saturating_add(1).max(1);
            let node = e.add(owner, "bNode", 1)?;
            e.string(node, "name", &unique)?;
            e.string(node, "idname", &idname)?;
            e.int(node, "type", i64::from(legacy_node_type(&idname)))?;
            e.int(node, "identifier", identifier)?;
            let flag = if idname.starts_with("ShaderNodeOutput") {
                NODE_FLAG_OUTPUT
            } else {
                NODE_FLAG_DEFAULT
            };
            e.int(node, "flag", flag)?;
            e.int(node, "ui_order", count)?;
            e.int(node, "custom1", 0)?;
            e.int(node, "custom2", 0)?;
            e.floats(node, "location", &location)?;
            e.floats(node, "locx", &[location[0]])?;
            e.floats(node, "locy", &[location[1]])?;
            e.floats(node, "width", &[160.0_f32])?;
            e.floats(node, "height", &[100.0_f32])?;
            e.floats(node, "color", &[0.608_f32, 0.608, 0.608])?;
            if has_seed {
                e.int(
                    tree_key,
                    "next_node_identifier_seed",
                    identifier.saturating_add(1).min(i64::from(i32::MAX)),
                )?;
            }
            e.push(tree_key, "nodes", node)?;
            Ok(node)
        })?;
        self.handle(key)
    }

    /// Create a typed node socket. The type code must be one of the
    /// `SOCKET_*` constants. The identifier is made unique on the node.
    pub fn create_socket_typed(
        &mut self,
        node: Handle,
        input: bool,
        socket_type: i16,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        if !(0..=SOCKET_CLOSURE).contains(&socket_type) || socket_type == 5 {
            return Err(ShimError::value(format!(
                "invalid socket type {socket_type}"
            )));
        }
        text_arg(idname, MAX_TEXT, "socket idname")?;
        text_arg(identifier, MAX_TEXT, "socket identifier")?;
        text_arg(name, MAX_TEXT, "socket name")?;
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        self.writable(node)?;
        let owner = node.key.owner;
        let node_key = node.key;
        let idname = idname.to_owned();
        let identifier = identifier.to_owned();
        let name = name.to_owned();
        let list = if input { "inputs" } else { "outputs" };
        let key = self.edit(move |e| {
            let view = e.value(node_key)?;
            let mut existing = Vec::new();
            for item in view.list("inputs").chain(view.list("outputs")) {
                existing.push(item.string("identifier").to_owned());
            }
            let unique_id = unique_child_name(&identifier, MAX_TEXT, &existing);
            let socket = e.add(owner, "bNodeSocket", 1)?;
            e.string(socket, "identifier", &unique_id)?;
            e.string(socket, "name", &name)?;
            e.string(socket, "idname", &idname)?;
            e.int(socket, "type", i64::from(socket_type))?;
            e.int(socket, "flag", SOCK_COLLAPSED)?;
            e.int(socket, "limit", if input { 1 } else { 4095 })?;
            e.int(socket, "in_out", if input { 1 } else { 2 })?;
            if let Some(value_ty) = socket_default_type(socket_type) {
                let value = e.add(owner, value_ty, 1)?;
                e.ptr(socket, "default_value", value.old)?;
                init_socket_value(e, value, socket_type)?;
            }
            e.push(node_key, list, socket)?;
            Ok(socket)
        })?;
        self.handle(key)
    }

    /// Infer the socket type from its `NodeSocket*` idname and create it.
    pub fn create_socket(
        &mut self,
        node: Handle,
        input: bool,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        let socket_type = socket_type_from_idname(idname)?;
        self.create_socket_typed(node, input, socket_type, idname, identifier, name)
    }

    pub fn create_input_socket(
        &mut self,
        node: Handle,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        self.create_socket(node, true, idname, identifier, name)
    }

    pub fn create_output_socket(
        &mut self,
        node: Handle,
        idname: &str,
        identifier: &str,
        name: &str,
    ) -> Result<Handle> {
        self.create_socket(node, false, idname, identifier, name)
    }

    fn socket_value_key(&self, socket: Handle, expected: &str) -> Result<Key> {
        let value = self.value(socket)?;
        if value.ty() != "bNodeSocket" {
            return Err(ShimError::invalid("expected a socket"));
        }
        if value.int("in_out") & 1 != 0
            && (value.int("flag") & SOCK_IS_LINKED != 0 || value.ptr("link") != 0)
        {
            return Err(ShimError::linked("linked socket has no writable default"));
        }
        self.check_driven(socket, "default_value")?;
        let old = value.ptr("default_value");
        if old == 0 {
            return Err(ShimError::missing("socket has no default value"));
        }
        let key = Key::data(socket.key.owner, old);
        let handle = self.handle(key)?;
        let target = self.value(handle)?;
        if target.ty() != expected {
            return Err(ShimError::invalid(format!(
                "expected {expected}, got {}",
                target.ty()
            )));
        }
        Ok(key)
    }

    pub fn set_socket_float(&mut self, socket: Handle, value: f32) -> Result<()> {
        if !value.is_finite() {
            return Err(ShimError::value("non-finite float socket value"));
        }
        let key = self.socket_value_key(socket, "bNodeSocketValueFloat")?;
        self.writable(socket)?;
        self.edit(move |e| e.floats(key, "value", &[value]))
    }

    pub fn set_socket_int(&mut self, socket: Handle, value: i32) -> Result<()> {
        let key = self.socket_value_key(socket, "bNodeSocketValueInt")?;
        self.writable(socket)?;
        self.edit(move |e| e.int(key, "value", i64::from(value)))
    }

    pub fn set_socket_bool(&mut self, socket: Handle, value: bool) -> Result<()> {
        let key = self.socket_value_key(socket, "bNodeSocketValueBoolean")?;
        self.writable(socket)?;
        self.edit(move |e| e.int(key, "value", i64::from(value)))
    }

    pub fn set_socket_vector(&mut self, socket: Handle, value: [f32; 3]) -> Result<()> {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(ShimError::value("non-finite vector socket value"));
        }
        let key = self.socket_value_key(socket, "bNodeSocketValueVector")?;
        self.writable(socket)?;
        self.edit(move |e| e.floats(key, "value", &value))
    }

    pub fn set_socket_color(&mut self, socket: Handle, value: [f32; 4]) -> Result<()> {
        if !value.iter().all(|component| component.is_finite()) {
            return Err(ShimError::value("non-finite color socket value"));
        }
        let key = self.socket_value_key(socket, "bNodeSocketValueRGBA")?;
        self.writable(socket)?;
        self.edit(move |e| e.floats(key, "value", &value))
    }

    pub fn set_socket_string(&mut self, socket: Handle, value: &str) -> Result<()> {
        if value.contains('\0') || value.len() >= 1024 {
            return Err(ShimError::value("invalid string socket value"));
        }
        let key = self.socket_value_key(socket, "bNodeSocketValueString")?;
        self.writable(socket)?;
        let value = value.to_owned();
        self.edit(move |e| e.string(key, "value", &value))
    }

    /// Create a bNodeLink between an output and input socket and push it onto
    /// `bNodeTree.links`. Socket link flags and the input's link pointer are
    /// updated to match Blender's stored representation.
    pub fn create_link(
        &mut self,
        tree: Handle,
        from_node: Handle,
        from_socket: Handle,
        to_node: Handle,
        to_socket: Handle,
    ) -> Result<Handle> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(from_node)?.ty() != "bNode"
            || self.value(to_node)?.ty() != "bNode"
            || self.value(from_socket)?.ty() != "bNodeSocket"
            || self.value(to_socket)?.ty() != "bNodeSocket"
        {
            return Err(ShimError::invalid(
                "link endpoints must be nodes and sockets",
            ));
        }
        if from_socket.key == to_socket.key {
            return Err(ShimError::value("cannot link a socket to itself"));
        }
        let owner = tree.key.owner;
        if from_node.key.owner != owner
            || to_node.key.owner != owner
            || from_socket.key.owner != owner
            || to_socket.key.owner != owner
        {
            return Err(ShimError::invalid("link endpoints belong to another ID"));
        }
        let tree_nodes = self.collection_items(tree, "nodes")?;
        if !tree_nodes.iter().any(|node| node.key == from_node.key)
            || !tree_nodes.iter().any(|node| node.key == to_node.key)
        {
            return Err(ShimError::missing("node is not in this tree"));
        }
        if !self
            .collection_items(from_node, "outputs")?
            .iter()
            .any(|socket| socket.key == from_socket.key)
        {
            return Err(ShimError::invalid(
                "from socket is not an output of from node",
            ));
        }
        if !self
            .collection_items(to_node, "inputs")?
            .iter()
            .any(|socket| socket.key == to_socket.key)
        {
            return Err(ShimError::invalid("to socket is not an input of to node"));
        }
        let from_value = self.value(from_socket)?;
        if from_value.int("in_out") & 2 == 0 {
            return Err(ShimError::invalid("from socket is not an output"));
        }
        let to_value = self.value(to_socket)?;
        if to_value.int("in_out") & 1 == 0 {
            return Err(ShimError::invalid("to socket is not an input"));
        }
        let from_flag = from_value.int("flag");
        let to_flag = to_value.int("flag");
        let tree_key = tree.key;
        let from_node_key = from_node.key;
        let to_node_key = to_node.key;
        let from_socket_key = from_socket.key;
        let to_socket_key = to_socket.key;
        let key = self.edit(move |e| {
            let link = e.add(owner, "bNodeLink", 1)?;
            e.ptr(link, "fromnode", from_node_key.old)?;
            e.ptr(link, "tonode", to_node_key.old)?;
            e.ptr(link, "fromsock", from_socket_key.old)?;
            e.ptr(link, "tosock", to_socket_key.old)?;
            e.int(link, "flag", 2)?;
            e.int(link, "multi_input_socket_index", 0)?;
            e.push(tree_key, "links", link)?;
            e.int(from_socket_key, "flag", from_flag | SOCK_IS_LINKED)?;
            e.int(to_socket_key, "flag", to_flag | SOCK_IS_LINKED)?;
            e.ptr(to_socket_key, "link", link.old)?;
            Ok(link)
        })?;
        self.handle(key)
    }

    /// Delete a link and repair the endpoint sockets' flags and link pointer.
    pub fn remove_link(&mut self, tree: Handle, link: Handle) -> Result<()> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(link)?.ty() != "bNodeLink" {
            return Err(ShimError::invalid("expected a node link"));
        }
        let infos = self.tree_link_infos(tree)?;
        if !infos.iter().any(|info| info.key == link.key) {
            return Err(ShimError::missing("link is not in this tree"));
        }
        let mut removed = HashSet::new();
        removed.insert(link.key);
        let updates =
            self.socket_updates_for_removed_links(tree, &infos, &removed, &HashSet::new())?;
        let tree_key = tree.key;
        let link_key = link.key;
        self.edit(move |e| {
            e.unlink(tree_key, "links", link_key)?;
            for update in &updates {
                if let Some(old) = update.link {
                    e.ptr(update.key, "link", old)?;
                }
                e.int(update.key, "flag", update.flag)?;
            }
            e.delete(link_key)
        })
    }

    /// Remove a socket from a node, deleting links that touched it and its
    /// default-value block when present.
    pub fn remove_socket(&mut self, tree: Handle, node: Handle, socket: Handle) -> Result<()> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(node)?.ty() != "bNode" || self.value(socket)?.ty() != "bNodeSocket" {
            return Err(ShimError::invalid("expected a node and socket"));
        }
        if !self
            .collection_items(tree, "nodes")?
            .iter()
            .any(|handle| handle.key == node.key)
        {
            return Err(ShimError::missing("node is not in this tree"));
        }
        let inputs = self.collection_items(node, "inputs")?;
        let outputs = self.collection_items(node, "outputs")?;
        let list = if inputs.iter().any(|handle| handle.key == socket.key) {
            "inputs"
        } else if outputs.iter().any(|handle| handle.key == socket.key) {
            "outputs"
        } else {
            return Err(ShimError::missing("socket is not on this node"));
        };
        let socket_value = self.value(socket)?;
        let default_old = socket_value.ptr("default_value");
        let owner = tree.key.owner;
        let infos = self.tree_link_infos(tree)?;
        let mut removed = HashSet::new();
        let mut removed_sockets = HashSet::new();
        removed_sockets.insert(socket.key);
        for info in &infos {
            if info.fromsock == socket.key.old || info.tosock == socket.key.old {
                removed.insert(info.key);
            }
        }
        let updates =
            self.socket_updates_for_removed_links(tree, &infos, &removed, &removed_sockets)?;
        let links: Vec<Key> = removed.into_iter().collect();
        let tree_key = tree.key;
        let node_key = node.key;
        let socket_key = socket.key;
        self.edit(move |e| {
            for &link in &links {
                e.unlink(tree_key, "links", link)?;
            }
            for update in &updates {
                if let Some(old) = update.link {
                    e.ptr(update.key, "link", old)?;
                }
                e.int(update.key, "flag", update.flag)?;
            }
            for &link in &links {
                e.delete(link)?;
            }
            e.unlink(node_key, list, socket_key)?;
            e.delete(socket_key)?;
            if default_old != 0 {
                let data = Key::data(owner, default_old);
                if e.bytes(data).is_ok() {
                    e.delete(data)?;
                }
            }
            Ok(())
        })
    }

    fn apply_node_removal(
        e: &mut Edit<'_>,
        plan: &NodeRemovalPlan,
        remove_tree: bool,
        owner: Option<Key>,
    ) -> Result<()> {
        for &link in &plan.links {
            e.unlink(plan.tree, "links", link)?;
        }
        for &link in &plan.links {
            e.delete(link)?;
        }
        for update in &plan.socket_updates {
            if let Some(old) = update.link {
                e.ptr(update.key, "link", old)?;
            }
            e.int(update.key, "flag", update.flag)?;
        }
        for &(node, list, socket) in &plan.sockets {
            e.unlink(node, list, socket)?;
        }
        for &(_, _, socket) in &plan.sockets {
            e.delete(socket)?;
        }
        for &data in &plan.data_delete {
            if e.bytes(data).is_ok() {
                e.delete(data)?;
            }
        }
        for &node in &plan.nodes {
            e.unlink(plan.tree, "nodes", node)?;
        }
        for &node in &plan.nodes {
            e.delete(node)?;
        }
        if remove_tree {
            e.delete(plan.tree)?;
            if let Some(owner_key) = owner {
                e.ptr(owner_key, "nodetree", 0)?;
                e.int(owner_key, "use_nodes", 0)?;
            }
        }
        Ok(())
    }

    /// Remove a node from a tree, together with its sockets, storage,
    /// default-value blocks, and every link that referenced it.
    pub fn remove_node(&mut self, tree: Handle, node: Handle) -> Result<()> {
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("expected a node tree"));
        }
        self.writable(tree)?;
        if self.value(node)?.ty() != "bNode" {
            return Err(ShimError::invalid("expected a node"));
        }
        if !self
            .collection_items(tree, "nodes")?
            .iter()
            .any(|handle| handle.key == node.key)
        {
            return Err(ShimError::missing("node is not in this tree"));
        }
        let plan = self.node_removal_plan(tree, &[node], false)?;
        self.edit(move |e| Self::apply_node_removal(e, &plan, false, None))
    }

    /// Detach and delete an owner's entire node tree and all of its records.
    pub fn remove_node_tree(&mut self, owner: Handle) -> Result<()> {
        let ty = self.value(owner)?.ty();
        if !matches!(ty, "Material" | "World") {
            return Err(ShimError::invalid("expected a Material or World"));
        }
        self.writable(owner)?;
        let Some(tree) = self.ptr(owner, "nodetree")? else {
            return Ok(());
        };
        if self.value(tree)?.ty() != "bNodeTree" {
            return Err(ShimError::invalid("nodetree does not point to a node tree"));
        }
        let nodes = self.collection_items(tree, "nodes")?;
        let plan = self.node_removal_plan(tree, &nodes, true)?;
        let owner_key = owner.key;
        self.edit(move |e| Self::apply_node_removal(e, &plan, true, Some(owner_key)))
    }

    /// Root bones in `bArmature.bonebase` order.
    pub fn root_bones(&self, armature: Handle) -> Result<Vec<Handle>> {
        if self.value(armature)?.ty() != "bArmature" {
            return Err(ShimError::invalid("expected an armature"));
        }
        self.collection_items(armature, "bonebase")
    }

    /// All bones in depth-first order, matching the armature snapshot order.
    pub fn bones(&self, armature: Handle) -> Result<Vec<Handle>> {
        self.collect_bone_tree(armature)
    }

    /// Direct child bones in `Bone.childbase` order.
    pub fn bone_children(&self, bone: Handle) -> Result<Vec<Handle>> {
        if self.value(bone)?.ty() != "Bone" {
            return Err(ShimError::invalid("expected a bone"));
        }
        self.collection_items(bone, "childbase")
    }

    /// Find a bone by its unique name within an armature.
    pub fn find_bone(&self, armature: Handle, name: &str) -> Result<Handle> {
        for handle in self.bones(armature)? {
            if self.value(handle)?.string("name") == name {
                return Ok(handle);
            }
        }
        Err(ShimError::missing(format!("bone {name:?}")))
    }

    /// Create a real `Bone` record under an armature, optionally parented to
    /// another bone. Head and tail are in armature space.
    pub fn create_bone(
        &mut self,
        armature: Handle,
        name: &str,
        head: [f32; 3],
        tail: [f32; 3],
        parent: Option<Handle>,
    ) -> Result<Handle> {
        text_arg(name, MAX_TEXT, "bone name")?;
        finite3(head, "bone head")?;
        finite3(tail, "bone tail")?;
        if self.value(armature)?.ty() != "bArmature" {
            return Err(ShimError::invalid("expected an armature"));
        }
        self.writable(armature)?;
        let all_bones = self.collect_bone_tree(armature)?;
        let mut existing_names = Vec::with_capacity(all_bones.len());
        for &bone in &all_bones {
            existing_names.push(self.value(bone)?.string("name").to_owned());
        }
        if let Some(parent_handle) = parent {
            if self.value(parent_handle)?.ty() != "Bone" {
                return Err(ShimError::invalid("parent is not a bone"));
            }
            if !all_bones
                .iter()
                .any(|handle| handle.key == parent_handle.key)
            {
                return Err(ShimError::missing("parent bone is not in this armature"));
            }
            if parent_handle.key.owner != armature.key.owner {
                return Err(ShimError::invalid(
                    "parent bone belongs to another armature",
                ));
            }
        }
        let owner = armature.key.owner;
        let armature_key = armature.key;
        let parent_key = parent.map(|handle| handle.key);
        let name = name.to_owned();
        let length = ((tail[0] - head[0]).powi(2)
            + (tail[1] - head[1]).powi(2)
            + (tail[2] - head[2]).powi(2))
        .sqrt();
        let arm_mat = [
            1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, head[0], head[1],
            head[2], 1.0,
        ];
        let key = self.edit(move |e| {
            let unique = unique_child_name(&name, MAX_TEXT, &existing_names);
            let bone = e.add(owner, "Bone", 1)?;
            e.string(bone, "name", &unique)?;
            e.ptr(bone, "parent", parent_key.map_or(0, |key| key.old))?;
            e.floats(bone, "head", &head)?;
            e.floats(bone, "tail", &tail)?;
            e.floats(bone, "roll", &[0.0_f32])?;
            e.floats(bone, "arm_head", &head)?;
            e.floats(bone, "arm_tail", &tail)?;
            e.floats(bone, "arm_roll", &[0.0_f32])?;
            e.floats(bone, "length", &[length])?;
            e.floats(bone, "arm_mat", &arm_mat)?;
            e.floats(
                bone,
                "bone_mat",
                &[1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            )?;
            e.int(bone, "segments", 1)?;
            e.int(bone, "inherit_scale_mode", 0)?;
            e.int(bone, "flag", 0)?;
            if let Some(parent_key) = parent_key {
                e.push(parent_key, "childbase", bone)?;
            } else {
                e.push(armature_key, "bonebase", bone)?;
            }
            Ok(bone)
        })?;
        self.handle(key)
    }

    /// Remove a bone and its descendant subtree, keeping both bone lists valid.
    pub fn remove_bone(&mut self, armature: Handle, bone: Handle) -> Result<()> {
        if self.value(armature)?.ty() != "bArmature" {
            return Err(ShimError::invalid("expected an armature"));
        }
        self.writable(armature)?;
        if self.value(bone)?.ty() != "Bone" {
            return Err(ShimError::invalid("expected a bone"));
        }
        let all_bones = self.collect_bone_tree(armature)?;
        if !all_bones.iter().any(|handle| handle.key == bone.key) {
            return Err(ShimError::missing("bone is not in this armature"));
        }
        let mut removal = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![bone];
        while let Some(handle) = stack.pop() {
            if !seen.insert(handle.key) {
                continue;
            }
            removal.push(handle);
            for child in self.bone_children(handle)? {
                stack.push(child);
            }
        }
        let mut links = Vec::with_capacity(removal.len());
        for &handle in &removal {
            let parent = self.value(handle)?.ptr("parent");
            links.push((handle.key, parent));
        }
        let owner = armature.key.owner;
        let armature_key = armature.key;
        self.edit(move |e| {
            for &(bone_key, parent_old) in &links {
                if parent_old == 0 {
                    e.unlink(armature_key, "bonebase", bone_key)?;
                } else {
                    let parent_key = Key::data(owner, parent_old);
                    e.unlink(parent_key, "childbase", bone_key)?;
                }
            }
            for &(bone_key, _) in &links {
                e.delete(bone_key)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_crud_uses_real_sdna_and_unique_names() {
        let mut engine = NativeEngine::new().unwrap();
        let object = engine.create(Kind::Object, "Cube").unwrap();
        let first = engine
            .create_modifier(object, "SUBSURF", "Subdivision")
            .unwrap();
        let second = engine
            .create_modifier(object, "SUBSURF", "Subdivision")
            .unwrap();
        assert_ne!(first.old(), second.old());

        {
            let value = engine.value(first).unwrap();
            assert_eq!(value.ty(), "SubsurfModifierData");
            assert_eq!(value.string("modifier.name"), "Subdivision");
            assert_eq!(value.int("modifier.type"), 1);
            assert_eq!(value.int("modifier.mode"), 3);
            assert_eq!(value.int("levels"), 1);
            assert_eq!(value.int("renderLevels"), 2);
        }
        {
            let value = engine.value(second).unwrap();
            assert_eq!(value.string("modifier.name"), "Subdivision.001");
        }

        let listed = engine.modifiers(object).unwrap();
        assert_eq!(
            listed.iter().map(|handle| handle.old()).collect::<Vec<_>>(),
            vec![first.old(), second.old()]
        );
        assert_eq!(
            engine
                .find_modifier(object, "Subdivision.001")
                .unwrap()
                .old(),
            second.old()
        );
        assert_eq!(engine.modifier_kind(first).unwrap(), "SUBSURF");

        engine.remove_modifier(object, first).unwrap();
        let listed = engine.modifiers(object).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].old(), second.old());
        assert!(engine.value(first).is_err());
    }

    #[test]
    fn constraint_crud_allocates_and_deletes_typed_data() {
        let mut engine = NativeEngine::new().unwrap();
        let object = engine.create(Kind::Object, "Cube").unwrap();
        let constraint = engine
            .create_constraint(object, "COPY_LOCATION", "Copy Location")
            .unwrap();
        let (data_old, data_handle) = {
            let value = engine.value(constraint).unwrap();
            assert_eq!(value.ty(), "bConstraint");
            assert_eq!(value.string("name"), "Copy Location");
            assert_eq!(value.int("type"), 9);
            assert_eq!(value.int("flag"), 0);
            assert_eq!(value.float("enforce"), 1.0);
            assert_eq!(value.float("headtail"), 0.0);
            let data_old = value.ptr("data");
            assert_ne!(data_old, 0);
            let data_handle = engine
                .handle(Key::data(object.key.owner, data_old))
                .unwrap();
            (data_old, data_handle)
        };
        {
            let data = engine.value(data_handle).unwrap();
            assert_eq!(data.ty(), "bLocateLikeConstraint");
            assert_eq!(data.int("flag"), 7);
        }

        let listed = engine.constraints(object).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].old(), constraint.old());
        assert_eq!(
            engine
                .find_constraint(object, "Copy Location")
                .unwrap()
                .old(),
            constraint.old()
        );
        assert_eq!(engine.constraint_kind(constraint).unwrap(), "COPY_LOCATION");

        engine.remove_constraint(object, constraint).unwrap();
        assert!(engine.constraints(object).unwrap().is_empty());
        assert!(engine.value(constraint).is_err());
        assert!(
            engine
                .handle(Key::data(object.key.owner, data_old))
                .is_err()
        );
    }

    #[test]
    fn shader_node_socket_link_crud_and_deep_removal() {
        let mut engine = NativeEngine::new().unwrap();
        let material = engine.create(Kind::Material, "Mat").unwrap();
        let tree = engine
            .create_node_tree(material, "Shader Nodetree")
            .unwrap();
        {
            let tree_value = engine.value(tree).unwrap();
            assert_eq!(tree_value.ty(), "bNodeTree");
            assert_eq!(tree_value.string("id.name"), "NTShader Nodetree");
            assert_eq!(tree_value.string("idname"), "ShaderNodeTree");
            assert_eq!(tree_value.int("type"), 0);
            let material_value = engine.value(material).unwrap();
            assert_eq!(material_value.ptr("nodetree"), tree.old());
            assert_eq!(material_value.int("use_nodes"), 1);
        }
        assert_eq!(
            engine.node_tree(material).unwrap().unwrap().old(),
            tree.old()
        );

        let output = engine
            .create_node_at(
                tree,
                "ShaderNodeOutputMaterial",
                "Material Output",
                [200.0, 100.0],
            )
            .unwrap();
        let bsdf = engine
            .create_node_at(
                tree,
                "ShaderNodeBsdfPrincipled",
                "Principled BSDF",
                [-200.0, 100.0],
            )
            .unwrap();
        {
            let value = engine.value(output).unwrap();
            assert_eq!(value.ty(), "bNode");
            assert_eq!(value.string("name"), "Material Output");
            assert_eq!(value.string("idname"), "ShaderNodeOutputMaterial");
            assert_eq!(value.int("type"), 124);
            assert_eq!(value.int("identifier"), 1);
            assert_eq!(value.floats::<2>("location"), [200.0, 100.0]);
            let value = engine.value(bsdf).unwrap();
            assert_eq!(value.int("type"), 193);
            assert_eq!(value.int("identifier"), 2);
        }
        assert_eq!(engine.nodes(tree).unwrap().len(), 2);
        assert_eq!(
            engine.find_node(tree, "Principled BSDF").unwrap().old(),
            bsdf.old()
        );

        let surface = engine
            .create_input_socket(output, "NodeSocketShader", "Surface", "Surface")
            .unwrap();
        let shader_socket = engine
            .create_output_socket(bsdf, "NodeSocketShader", "BSDF", "BSDF")
            .unwrap();
        let base_color = engine
            .create_input_socket(bsdf, "NodeSocketColor", "Base Color", "Base Color")
            .unwrap();
        assert_eq!(engine.inputs(output).unwrap().len(), 1);
        assert_eq!(engine.outputs(bsdf).unwrap().len(), 1);
        assert_eq!(engine.sockets(bsdf).unwrap().len(), 2);
        {
            let value = engine.value(surface).unwrap();
            assert_eq!(value.int("type"), 3);
            assert_eq!(value.int("in_out"), 1);
            assert_eq!(value.int("limit"), 1);
            assert_eq!(value.int("flag"), SOCK_COLLAPSED);
            assert_eq!(value.ptr("default_value"), 0);
            let value = engine.value(shader_socket).unwrap();
            assert_eq!(value.int("in_out"), 2);
            assert_eq!(value.int("limit"), 4095);
        }
        {
            let value = engine.value(base_color).unwrap();
            let default_old = value.ptr("default_value");
            assert_ne!(default_old, 0);
            let default_key = Key::data(material.key.owner, default_old);
            let default = engine.handle(default_key).unwrap();
            let default_value = engine.value(default).unwrap();
            assert_eq!(default_value.ty(), "bNodeSocketValueRGBA");
            assert_eq!(default_value.floats::<4>("value"), [0.0, 0.0, 0.0, 1.0]);
        }
        assert_eq!(
            engine.find_socket(bsdf, "Base Color").unwrap().old(),
            base_color.old()
        );
        engine
            .set_socket_color(base_color, [0.25, 0.5, 0.75, 1.0])
            .unwrap();
        {
            let default_old = engine.value(base_color).unwrap().ptr("default_value");
            let default = engine
                .handle(Key::data(material.key.owner, default_old))
                .unwrap();
            assert_eq!(
                engine.value(default).unwrap().floats::<4>("value"),
                [0.25, 0.5, 0.75, 1.0]
            );
        }

        let link = engine
            .create_link(tree, bsdf, shader_socket, output, surface)
            .unwrap();
        {
            let value = engine.value(link).unwrap();
            assert_eq!(value.ty(), "bNodeLink");
            assert_eq!(value.ptr("fromnode"), bsdf.old());
            assert_eq!(value.ptr("tonode"), output.old());
            assert_eq!(value.ptr("fromsock"), shader_socket.old());
            assert_eq!(value.ptr("tosock"), surface.old());
            assert_eq!(value.int("flag"), 2);
            assert_eq!(value.int("multi_input_socket_index"), 0);
        }
        assert_eq!(engine.links(tree).unwrap().len(), 1);
        {
            let value = engine.value(surface).unwrap();
            assert_eq!(value.int("flag") & SOCK_IS_LINKED, SOCK_IS_LINKED);
            assert_eq!(value.ptr("link"), link.old());
        }
        assert!(
            engine
                .create_link(tree, output, surface, bsdf, shader_socket)
                .is_err()
        );

        engine.remove_link(tree, link).unwrap();
        assert!(engine.links(tree).unwrap().is_empty());
        {
            let value = engine.value(surface).unwrap();
            assert_eq!(value.int("flag") & SOCK_IS_LINKED, 0);
            assert_eq!(value.ptr("link"), 0);
        }
        assert!(engine.value(link).is_err());

        let link = engine
            .create_link(tree, bsdf, shader_socket, output, surface)
            .unwrap();
        engine.remove_socket(tree, output, surface).unwrap();
        assert!(engine.links(tree).unwrap().is_empty());
        assert!(engine.inputs(output).unwrap().is_empty());
        assert!(engine.value(surface).is_err());
        assert!(engine.value(link).is_err());

        let surface2 = engine
            .create_input_socket(output, "NodeSocketShader", "Surface", "Surface")
            .unwrap();
        let shader_socket2 = engine
            .create_output_socket(bsdf, "NodeSocketShader", "BSDF", "BSDF")
            .unwrap();
        assert_eq!(
            engine.value(shader_socket2).unwrap().string("identifier"),
            "BSDF.001"
        );
        let link2 = engine
            .create_link(tree, bsdf, shader_socket2, output, surface2)
            .unwrap();
        engine.remove_node(tree, bsdf).unwrap();
        assert_eq!(engine.nodes(tree).unwrap().len(), 1);
        assert!(engine.links(tree).unwrap().is_empty());
        {
            let value = engine.value(surface2).unwrap();
            assert_eq!(value.int("flag") & SOCK_IS_LINKED, 0);
            assert_eq!(value.ptr("link"), 0);
        }
        assert!(engine.value(bsdf).is_err());
        assert!(engine.value(shader_socket2).is_err());
        assert!(engine.value(link2).is_err());

        engine.remove_node_tree(material).unwrap();
        assert!(engine.node_tree(material).unwrap().is_none());
        assert_eq!(engine.value(material).unwrap().int("use_nodes"), 0);
    }

    #[test]
    fn armature_bone_crud_and_subtree_removal() {
        let mut engine = NativeEngine::new().unwrap();
        let armature = engine.create(Kind::Armature, "Rig").unwrap();
        let root = engine
            .create_bone(armature, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
            .unwrap();
        let child = engine
            .create_bone(
                armature,
                "Spine",
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 2.0],
                Some(root),
            )
            .unwrap();
        let grandchild = engine
            .create_bone(
                armature,
                "Spine",
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 3.0],
                Some(child),
            )
            .unwrap();
        {
            let value = engine.value(root).unwrap();
            assert_eq!(value.ty(), "Bone");
            assert_eq!(value.string("name"), "Root");
            assert_eq!(value.floats::<3>("head"), [0.0, 0.0, 0.0]);
            assert_eq!(value.floats::<3>("tail"), [0.0, 0.0, 1.0]);
            assert_eq!(value.float("length"), 1.0);
            assert_eq!(value.ptr("parent"), 0);
        }
        {
            let value = engine.value(child).unwrap();
            assert_eq!(value.string("name"), "Spine");
            assert_eq!(value.ptr("parent"), root.old());
            assert_eq!(value.floats::<3>("arm_head"), [0.0, 0.0, 1.0]);
            assert_eq!(value.floats::<16>("arm_mat")[14], 1.0);
        }
        {
            let value = engine.value(grandchild).unwrap();
            assert_eq!(value.string("name"), "Spine.001");
            assert_eq!(value.ptr("parent"), child.old());
        }
        assert_eq!(
            engine
                .bones(armature)
                .unwrap()
                .iter()
                .map(|handle| handle.old())
                .collect::<Vec<_>>(),
            vec![root.old(), child.old(), grandchild.old()]
        );
        assert_eq!(engine.root_bones(armature).unwrap().len(), 1);
        assert_eq!(engine.bone_children(root).unwrap().len(), 1);
        assert_eq!(
            engine.find_bone(armature, "Spine.001").unwrap().old(),
            grandchild.old()
        );

        engine.remove_bone(armature, root).unwrap();
        assert!(engine.bones(armature).unwrap().is_empty());
        assert!(engine.value(root).is_err());
        assert!(engine.value(child).is_err());
        assert!(engine.value(grandchild).is_err());
    }

    #[test]
    fn invalid_nested_requests_are_rejected() {
        let mut engine = NativeEngine::new().unwrap();
        let material = engine.create(Kind::Material, "Mat").unwrap();
        let mesh = engine.create(Kind::Mesh, "Mesh").unwrap();
        assert!(engine.create_modifier(material, "SUBSURF", "Bad").is_err());
        assert!(engine.create_modifier(mesh, "NOPE", "Bad").is_err());
        assert!(
            engine
                .create_constraint(mesh, "COPY_LOCATION", "Bad")
                .is_err()
        );
        assert!(
            engine
                .create_node(material, "ShaderNodeMath", "Bad")
                .is_err()
        );
        let tree = engine.create_node_tree(material, "Tree").unwrap();
        assert!(engine.create_node_tree(material, "Again").is_err());
        assert!(engine.create_node(tree, "ShaderNodeMath", "").is_err());
        let long_name = "x".repeat(64);
        assert!(
            engine
                .create_node(tree, "ShaderNodeMath", &long_name)
                .is_err()
        );
        let armature = engine.create(Kind::Armature, "Rig").unwrap();
        assert!(
            engine
                .create_bone(armature, "Bad", [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], None,)
                .is_err()
        );
        assert!(engine.remove_bone(armature, material).is_err());
    }
}
