//! Thin pure-RPC client for `ba_ext` (`blood/ba-ext`), drop-in compatible with
//! the public API of the `ba-ext` crate (`native_v2` and `eval_v3`).
//!
//! No `extension.toml` parser, guide scanner, binary codec, `dlopen`, or
//! registry logic lives in Rust: every operation is marshalled over packed
//! little-endian payloads to the pure-Blood `ba_data` dispatcher
//! (`blood/ba-data/ext_ops.blood`).

use crate::hook;
use crate::wire::R;

const OP_EXT_HOST_TARGET_TRIPLE: u32 = 0x0700;
const OP_EXT_TARGET_DLL_AFFIXES: u32 = 0x0701;
const OP_EXT_TARGET_LIB_FILENAMES: u32 = 0x0702;
const OP_EXT_RESOLVE_LIBRARY_PATH: u32 = 0x0703;
const OP_EXT_BLOOD_ENTRY_FOR_DIR: u32 = 0x0704;
const OP_EXT_PROBE_LIBRARY_LOADABLE: u32 = 0x0705;
const OP_EXT_PARSE_MANIFEST_TOML: u32 = 0x0706;
const OP_EXT_DEFAULT_SEARCH_DIRS: u32 = 0x0707;
const OP_EXT_DISCOVER_MANIFESTS: u32 = 0x0708;
const OP_EXT_IS_SAFE_GUIDE_TOPIC_SLUG: u32 = 0x0710;
const OP_EXT_GUIDE_HEADING_SLUG: u32 = 0x0711;
const OP_EXT_EXTRACT_GUIDE_SECTIONS: u32 = 0x0712;
const OP_EXT_FIND_GUIDE_SECTION: u32 = 0x0713;
const OP_EXT_GUIDE_TOPIC_NAMES: u32 = 0x0714;
const OP_EXT_FIND_SUBGUIDE: u32 = 0x0715;
const OP_EXT_DISCOVER_GUIDES_IN_DIRS: u32 = 0x0716;
const OP_EXT_DISCOVER_GUIDES: u32 = 0x0717;
const OP_EXT_FIND_GUIDE: u32 = 0x0718;
const OP_EXT_SET_DEFAULT_HOST_LOOKUP: u32 = 0x0720;
const OP_EXT_DEFAULT_HOST_LOOKUP: u32 = 0x0721;
const OP_EXT_ENCODE_PANEL_V2: u32 = 0x0730;
const OP_EXT_DECODE_PANEL_V2: u32 = 0x0731;
const OP_EXT_ENCODE_OVERLAY_V1: u32 = 0x0732;
const OP_EXT_DECODE_OVERLAY_V1: u32 = 0x0733;
const OP_EXT_ENCODE_OVERLAY_EVENT_V1: u32 = 0x0734;
const OP_EXT_DECODE_OVERLAY_EVENT_V1: u32 = 0x0735;
const OP_EXT_ENCODE_EXT_LIST_V2: u32 = 0x0736;
const OP_EXT_DECODE_EXT_LIST_V2: u32 = 0x0737;
const OP_EXT_DECODE_EVAL_V2: u32 = 0x0738;
const OP_EXT_DECODE_EVAL: u32 = 0x0739;
const OP_EXT_CHANNEL_HASH: u32 = 0x073A;
const OP_EXT_ENCODE_INPUTS_EX: u32 = 0x073B;
const OP_EXT_DECODE_LIBRARY: u32 = 0x073C;
const OP_EXT_DECODE_APPLY: u32 = 0x073D;
const OP_EXT_REG_NEW: u32 = 0x0740;
const OP_EXT_REG_DROP: u32 = 0x0741;
const OP_EXT_REG_SET_LOOKUP: u32 = 0x0742;
const OP_EXT_REG_LOAD_PATH: u32 = 0x0743;
const OP_EXT_REG_DISCOVER_AND_LOAD: u32 = 0x0744;
const OP_EXT_REG_LIST: u32 = 0x0745;
const OP_EXT_REG_GET_EXTENSION: u32 = 0x0746;
const OP_EXT_REG_BLOOD_PACKAGES: u32 = 0x0747;
const OP_EXT_REG_CALL_OP: u32 = 0x0748;
const OP_EXT_REG_DEFAULT_STATE: u32 = 0x0749;
const OP_EXT_REG_VALIDATE_STATE: u32 = 0x074A;
const OP_EXT_REG_BLEND_STATE: u32 = 0x074B;
const OP_EXT_REG_EVAL: u32 = 0x074C;
const OP_EXT_REG_EVALUATOR_INSTANCE: u32 = 0x074D;
const OP_EXT_REG_EXT_ID_FOR_EVALUATOR: u32 = 0x074E;
const OP_EXT_REG_SLOT_ID_FOR_EVALUATOR: u32 = 0x074F;
const OP_EXT_REG_MANIFEST_FOR_EVALUATOR: u32 = 0x0750;
const OP_EXT_REG_MANIFEST_FOR_EXTENSION: u32 = 0x0751;
const OP_EXT_REG_ACTOR: u32 = 0x0752;
const OP_EXT_REG_ACTOR_SETUP: u32 = 0x0753;
const OP_EXT_REG_LIBRARY_INFO: u32 = 0x0754;
const OP_EXT_REG_LIBRARY_LISTING: u32 = 0x0755;
const OP_EXT_REG_LIBRARY_APPLY: u32 = 0x0756;
const OP_EXT_REG_BUILD_PANEL: u32 = 0x0757;
const OP_EXT_REG_BUILD_OVERLAY: u32 = 0x0758;
const OP_EXT_REG_OVERLAY_EVENT: u32 = 0x0759;
const OP_EXT_REG_SLOT_ID_FOR_PANEL: u32 = 0x075A;
const OP_EXT_REG_SLOT_ID_FOR_OVERLAY: u32 = 0x075B;
const OP_EXT_LOADED_LOAD: u32 = 0x0760;
const OP_EXT_LOADED_DROP: u32 = 0x0761;
const OP_EXT_LOADED_INFO: u32 = 0x0762;
const OP_EXT_LOADED_CALL_OP: u32 = 0x0763;
const OP_EXT_LOADED_DEFAULT_STATE: u32 = 0x0764;
const OP_EXT_LOADED_VALIDATE_STATE: u32 = 0x0765;
const OP_EXT_LOADED_BLEND_STATE: u32 = 0x0766;
const OP_EXT_LOADED_EVAL: u32 = 0x0767;
const OP_EXT_LOADED_BUILD_PANEL: u32 = 0x0768;
const OP_EXT_LOADED_BUILD_OVERLAY: u32 = 0x0769;
const OP_EXT_LOADED_OVERLAY_EVENT: u32 = 0x076A;

fn rpc_raw(op: u32, input: &[u8]) -> (i32, Vec<u8>) {
    hook::call(op, input, &[], &[])
}

fn must_raw(op: u32, input: &[u8]) -> Vec<u8> {
    match rpc_raw(op, input) {
        (0, out) => out,
        (rc, out) => panic!(
            "ba_data ext op 0x{op:04x} failed (rc {rc}): {}",
            String::from_utf8_lossy(&out)
        ),
    }
}

fn rd<T>(out: &[u8], name: &str, f: impl FnOnce(&mut R<'_>) -> Result<T, String>) -> T {
    let mut r = R::new(out);
    match f(&mut r) {
        Ok(v) => v,
        Err(e) => panic!("ba_data ext response decode ({name}): {e}"),
    }
}

pub mod native_v2 {
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::path::{Path, PathBuf};

    use serde::Deserialize;
    use thiserror::Error;

    use super::{
        OP_EXT_BLOOD_ENTRY_FOR_DIR, OP_EXT_DECODE_EVAL_V2,
        OP_EXT_DECODE_EXT_LIST_V2, OP_EXT_DECODE_OVERLAY_EVENT_V1, OP_EXT_DECODE_OVERLAY_V1,
        OP_EXT_DECODE_PANEL_V2, OP_EXT_DEFAULT_HOST_LOOKUP, OP_EXT_DEFAULT_SEARCH_DIRS,
        OP_EXT_DISCOVER_GUIDES, OP_EXT_DISCOVER_GUIDES_IN_DIRS, OP_EXT_DISCOVER_MANIFESTS,
        OP_EXT_ENCODE_EXT_LIST_V2, OP_EXT_ENCODE_OVERLAY_EVENT_V1, OP_EXT_ENCODE_OVERLAY_V1,
        OP_EXT_ENCODE_PANEL_V2, OP_EXT_EXTRACT_GUIDE_SECTIONS, OP_EXT_FIND_GUIDE,
        OP_EXT_FIND_GUIDE_SECTION, OP_EXT_FIND_SUBGUIDE, OP_EXT_GUIDE_HEADING_SLUG,
        OP_EXT_GUIDE_TOPIC_NAMES, OP_EXT_HOST_TARGET_TRIPLE, OP_EXT_IS_SAFE_GUIDE_TOPIC_SLUG,
        OP_EXT_LOADED_BLEND_STATE, OP_EXT_LOADED_BUILD_OVERLAY, OP_EXT_LOADED_BUILD_PANEL,
        OP_EXT_LOADED_CALL_OP, OP_EXT_LOADED_DEFAULT_STATE, OP_EXT_LOADED_DROP,
        OP_EXT_LOADED_EVAL, OP_EXT_LOADED_INFO, OP_EXT_LOADED_LOAD,
        OP_EXT_LOADED_OVERLAY_EVENT, OP_EXT_LOADED_VALIDATE_STATE, OP_EXT_PARSE_MANIFEST_TOML,
        OP_EXT_PROBE_LIBRARY_LOADABLE, OP_EXT_REG_ACTOR, OP_EXT_REG_ACTOR_SETUP,
        OP_EXT_REG_BLOOD_PACKAGES, OP_EXT_REG_BUILD_OVERLAY, OP_EXT_REG_BUILD_PANEL,
        OP_EXT_REG_CALL_OP, OP_EXT_REG_DEFAULT_STATE, OP_EXT_REG_DISCOVER_AND_LOAD,
        OP_EXT_REG_DROP, OP_EXT_REG_EVAL, OP_EXT_REG_EVALUATOR_INSTANCE,
        OP_EXT_REG_EXT_ID_FOR_EVALUATOR, OP_EXT_REG_GET_EXTENSION, OP_EXT_REG_LIBRARY_APPLY,
        OP_EXT_REG_LIBRARY_INFO, OP_EXT_REG_LIBRARY_LISTING, OP_EXT_REG_LIST,
        OP_EXT_REG_LOAD_PATH, OP_EXT_REG_MANIFEST_FOR_EVALUATOR,
        OP_EXT_REG_MANIFEST_FOR_EXTENSION, OP_EXT_REG_NEW, OP_EXT_REG_OVERLAY_EVENT,
        OP_EXT_REG_SET_LOOKUP, OP_EXT_REG_SLOT_ID_FOR_EVALUATOR, OP_EXT_REG_SLOT_ID_FOR_OVERLAY,
        OP_EXT_REG_SLOT_ID_FOR_PANEL, OP_EXT_REG_VALIDATE_STATE, OP_EXT_RESOLVE_LIBRARY_PATH,
        OP_EXT_REG_BLEND_STATE, OP_EXT_SET_DEFAULT_HOST_LOOKUP, OP_EXT_TARGET_DLL_AFFIXES,
        OP_EXT_TARGET_LIB_FILENAMES, must_raw, rd, rpc_raw,
    };
    use super::eval_v3::{ApplyResult, ChannelKind, LibraryItem};
    use crate::hook;
    use crate::wire::{R, W};

    /// Pure-Blood shared-library entry point ABI (ba_ext_init_blood), the only supported ABI.
    pub const BA_EXT_BLOOD_ABI_VERSION: u32 = 3;

    pub const MAGIC_PANEL_V2: u32 = 0x324E_5042; // "BPN2"
    pub const MAGIC_OVERLAY_V1: u32 = 0x3156_4F42; // "BOV1"
    pub const MAGIC_EVAL_V2: u32 = 0x3256_4542; // "BEV2"
    pub const MAGIC_OVERLAY_EVT_V1: u32 = 0x3145_5642; // "BVE1"
    pub const MAGIC_EXT_LIST_V2: u32 = 0x3256_4C42; // "BLV2"

    pub const BA_EXT_OK: i32 = 0;
    pub const BA_EXT_ERR_INVALID_ARG: i32 = 1;
    pub const BA_EXT_ERR_INVALID_HANDLE: i32 = 2;
    pub const BA_EXT_ERR_BUFFER_TOO_SMALL: i32 = 3;
    pub const BA_EXT_ERR_IO: i32 = 4;
    pub const BA_EXT_ERR_ENGINE: i32 = 5;
    pub const BA_EXT_ERR_PANIC: i32 = 6;
    pub const BA_EXT_ERR_VALIDATION: i32 = 7;
    pub const BA_EXT_ERR_NOT_FOUND: i32 = 8;

    pub const BA_EXT_OP_MUTATES_SCENE: u32 = 1 << 0;
    pub const BA_EXT_OP_DETERMINISTIC: u32 = 1 << 1;
    pub const BA_EXT_OP_UNDOABLE: u32 = 1 << 2;

    pub const BA_EXT_EVAL_OUTPUTS_MESH: u32 = 1 << 0;
    pub const BA_EXT_EVAL_OUTPUTS_BONES: u32 = 1 << 1;
    pub const BA_EXT_EVAL_OUTPUTS_EXPORT: u32 = 1 << 2;

    /// Run an actor's setup callback again whenever its state changes.
    pub const BA_EXT_ACTOR_SETUP_ON_STATE: u32 = 1 << 0;
    /// Actor transform is authored relative to its placed world position.
    pub const BA_EXT_ACTOR_PLACED: u32 = 1 << 1;
    /// Actor carries skeletal rig bindings.
    pub const BA_EXT_ACTOR_RIG: u32 = 1 << 2;
    /// Actor perceives hidden scene entities.
    pub const BA_EXT_ACTOR_HEARS_HIDDEN: u32 = 1 << 3;

    pub const ENV_BA_EXTENSIONS_DIR: &str = "BA_EXTENSIONS_DIR";

    #[derive(Debug, Error)]
    pub enum NativeExtError {
        #[error("I/O error at {path}: {source}")]
        Io {
            path: PathBuf,
            #[source]
            source: std::io::Error,
        },
        #[error("TOML manifest parse error in {path}: {message}")]
        ManifestParse { path: PathBuf, message: String },
        #[error("invalid manifest {path}: {message}")]
        InvalidManifest { path: PathBuf, message: String },
        #[error("path confinement violation: {0}")]
        PathConfinement(String),
        #[error("failed to load shared library {path}: {message}")]
        LoadLibrary { path: PathBuf, message: String },
        #[error("missing required symbol '{symbol}' in {path}")]
        MissingSymbol { path: PathBuf, symbol: String },
        #[error("ABI mismatch in {path}: expected abi_version={expected}, got {actual}")]
        AbiMismatch {
            path: PathBuf,
            expected: u32,
            actual: u32,
        },
        #[error("descriptor struct_size too small in {path}: minimum {min}, got {actual}")]
        StructSizeTooSmall {
            path: PathBuf,
            min: usize,
            actual: u32,
        },
        #[error("extension '{ext_id}' returned null descriptor or invalid UTF-8 metadata: {detail}")]
        InvalidDescriptor { ext_id: String, detail: String },
        #[error("duplicate registration for {kind} '{name}'")]
        Duplicate { kind: &'static str, name: String },
        #[error("{kind} '{name}' not found")]
        NotFound { kind: &'static str, name: String },
        #[error("extension call '{target}' failed with status {status}: {detail}")]
        CallFailed {
            target: String,
            status: i32,
            detail: String,
        },
        #[error("extension call '{target}' trapped (code {code}): {detail}")]
        Trapped {
            target: String,
            code: i32,
            detail: String,
        },
        #[error("extension call '{target}' panicked across FFI boundary")]
        Panicked { target: String },
        #[error("invalid binary payload ({format}): {detail}")]
        InvalidBinary { format: &'static str, detail: String },
    }

    pub type NativeExtResult<T> = Result<T, NativeExtError>;

    #[derive(Debug, Clone, Deserialize)]
    pub struct ExtensionHeaderToml {
        #[serde(default)]
        pub schema: Option<String>,
        pub id: String,
        pub version: String,
        #[serde(default)]
        pub name: Option<String>,
        #[serde(default)]
        pub summary: Option<String>,
        #[serde(default)]
        pub license: Option<String>,
        #[serde(default)]
        pub repository: Option<String>,
        #[serde(default)]
        pub homepage: Option<String>,
        #[serde(default)]
        pub source: Option<String>,
        #[serde(default)]
        pub commit: Option<String>,
        #[serde(default)]
        pub releases: BTreeMap<String, String>,
        #[serde(default)]
        pub tags: Vec<String>,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct NativeSectionToml {
        #[serde(default, alias = "abi")]
        pub abi_version: Option<u32>,
        #[serde(default, alias = "library_name")]
        pub library: Option<String>,
        #[serde(default)]
        pub entry: Option<String>,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct BloodSectionToml {
        #[serde(default, alias = "package_name")]
        pub package: Option<String>,
        #[serde(default)]
        pub path: Option<String>,
        #[serde(default)]
        pub version: Option<String>,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct CapabilitiesSectionToml {
        #[serde(default)]
        pub ops: Vec<String>,
        #[serde(default)]
        pub state_slots: Vec<String>,
        #[serde(default)]
        pub evaluators: Vec<String>,
        #[serde(default)]
        pub panels: Vec<String>,
        #[serde(default)]
        pub overlays: Vec<String>,
    }

    #[derive(Debug, Clone)]
    pub struct NativeExtManifest {
        pub id: String,
        pub version: String,
        pub name: String,
        pub summary: String,
        pub abi_version: u32,
        pub library_name: String,
        pub entry: Option<String>,
        pub repository: Option<String>,
        pub homepage: Option<String>,
        pub source: Option<String>,
        pub commit: Option<String>,
        pub releases: BTreeMap<String, String>,
        pub manifest_path: PathBuf,
        pub root_dir: PathBuf,
        pub library_path: Option<PathBuf>,
        pub blood_package: Option<BloodPackageSpec>,
        pub capabilities: CapabilitiesSectionToml,
    }

    #[derive(Debug, Clone)]
    pub struct BloodPackageSpec {
        pub package_name: String,
        pub package_dir: PathBuf,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ExtensionSubGuide {
        pub topic: String,
        pub path: PathBuf,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ExtensionGuide {
        pub id: String,
        pub dir_name: String,
        pub summary: String,
        pub root_dir: PathBuf,
        pub path: PathBuf,
        pub subguides: Vec<ExtensionSubGuide>,
    }

    #[repr(C)]
    pub struct BaExtBuffer {
        pub ptr: *mut u8,
        pub len: usize,
        pub cap: usize,
        pub reserve: Option<unsafe extern "C" fn(*mut BaExtBuffer, usize) -> i32>,
        pub user: *mut c_void,
    }

    /// Lookup callback passed to pure-Blood extensions: resolves a UTF-8 name to a
    /// host function address, or NULL when unknown.
    pub type BaHostLookupFn = unsafe extern "C" fn(name_ptr: *const u8, name_len: usize) -> *const c_void;

    /// Pure-Blood ba_ext_init_blood entry point ABI v3.
    pub type BaExtInitBloodFn = unsafe extern "C" fn(
        abi_version: u32,
        assets_dir_ptr: *const u8,
        assets_dir_len: usize,
        host_lookup: BaHostLookupFn,
        reg_ctx: *mut c_void,
    ) -> i32;

    #[derive(Debug, Clone, PartialEq)]
    pub struct PanelV2 {
        pub flags: u16,
        pub panel_id: String,
        pub title: String,
        pub slot_id: String,
        pub tabs: Vec<String>,
        pub sections: Vec<PanelSectionV2>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct PanelSectionV2 {
        pub id: String,
        pub title: String,
        pub collapsible: bool,
        pub tab_index: u8,
        pub controls: Vec<PanelControlV2>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct PanelControlV2 {
        pub id: String,
        pub label: String,
        pub bind_kind: u8,
        pub byte_offset: u32,
        pub param_id: u32,
        pub op_name: String,
        pub payload: PanelControlPayloadV2,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum PanelControlPayloadV2 {
        SliderF32 {
            min: f32,
            max: f32,
            step: f32,
            default: f32,
            value: f32,
            unit: String,
        },
        SliderI32 {
            min: i32,
            max: i32,
            step: i32,
            default: i32,
            value: i32,
            unit: String,
        },
        Dropdown {
            value: u32,
            default: u32,
            options: Vec<(u32, String, String)>,
        },
        Toggle {
            value: bool,
            default: bool,
            bit_mask: u32,
        },
        Bitmask {
            value: u32,
            default: u32,
            bits: Vec<(u8, String, String)>,
        },
        BlendPad2D {
            x: f32,
            y: f32,
            min_x: f32,
            max_x: f32,
            min_y: f32,
            max_y: f32,
        },
        BlendTriangle3 {
            weights: [f32; 3],
            corners: [String; 3],
            region_idx: u8,
            regions: Vec<String>,
        },
        ActionButton {
            payload: Vec<u8>,
        },
        Group {
            collapsed: bool,
        },
        Readout {
            text: String,
        },
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct OverlayPrimV1 {
        pub kind: u8,
        pub hit_id: u32,
        pub color_rgba: u32,
        pub size: f32,
        pub label: String,
        pub points: Vec<[f32; 3]>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct OverlayV1 {
        pub flags: u16,
        pub overlay_id: String,
        pub primitives: Vec<OverlayPrimV1>,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct OverlayEventV1 {
        pub phase: u8,
        pub flags: u8,
        pub hit_id: u32,
        pub pos: [f32; 3],
        pub delta: [f32; 3],
        pub frame: f32,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalMeshV2 {
        pub name: String,
        pub color_rgba: [u8; 4],
        pub roughness: f32,
        pub metallic: f32,
        pub positions: Vec<[f32; 3]>,
        pub normals: Option<Vec<[f32; 3]>>,
        pub uvs: Option<Vec<[f32; 2]>>,
        pub triangles: Vec<[u32; 3]>,
        pub tri_mask_bits: Option<Vec<u8>>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalBoneV2 {
        pub name: String,
        pub parent_idx: i32,
        pub head: [f32; 3],
        pub tail: [f32; 3],
        pub world_mat3x4: [f32; 12],
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalOutputV2 {
        pub flags: u16,
        pub eval_ns: u64,
        pub meshes: Vec<EvalMeshV2>,
        pub bones: Vec<EvalBoneV2>,
        pub export_blob: Vec<u8>,
        pub metrics_blob: Vec<u8>,
    }

    #[derive(Debug, Clone)]
    pub struct NativeOpInfo {
        pub name: String,
        pub doc: String,
        pub req_schema_tag: u32,
        pub resp_schema_tag: u32,
        pub flags: u32,
    }

    #[derive(Debug, Clone)]
    pub struct NativeSlotInfo {
        pub slot_id: String,
        pub magic: u32,
        pub version: u32,
        pub byte_size: u32,
        pub blendable: bool,
    }

    #[derive(Debug, Clone)]
    pub struct NativeEvaluatorInfo {
        pub eval_id: String,
        pub slot_id: String,
        pub flags: u32,
    }

    #[derive(Debug, Clone)]
    pub struct NativePanelInfo {
        pub panel_id: String,
        pub title: String,
        pub slot_id: String,
        pub flags: u32,
    }

    #[derive(Debug, Clone)]
    pub struct NativeOverlayInfo {
        pub overlay_id: String,
        pub slot_id: String,
        pub flags: u32,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct NativeChannelInfo {
        pub name: String,
        pub kind: ChannelKind,
        pub flags: u32,
        pub value: [f32; 4],
        pub range: [f32; 2],
    }

    #[derive(Debug, Clone, Default)]
    pub struct NativeActorInfo {
        pub eval_id: String,
        pub flags: u32,
        pub channels: Vec<NativeChannelInfo>,
    }

    #[derive(Debug, Clone)]
    pub struct NativeLibraryInfo {
        pub library_id: String,
        pub title: String,
        pub slot_id: String,
        pub flags: u32,
    }

    #[derive(Debug, Clone)]
    pub struct NativeExtInfo {
        pub ext_id: String,
        pub version: String,
        pub name: String,
        pub summary: String,
        pub library_path: String,
        pub ops: Vec<NativeOpInfo>,
        pub state_slots: Vec<NativeSlotInfo>,
        pub evaluators: Vec<NativeEvaluatorInfo>,
        pub panels: Vec<NativePanelInfo>,
        pub overlays: Vec<NativeOverlayInfo>,
        /// Directory holding `extension.toml`, or the library's own directory.
        pub root_dir: PathBuf,
        /// Resolved assets directory passed to pure-Blood extensions.
        pub assets_dir: PathBuf,
        pub actors: Vec<NativeActorInfo>,
        pub libraries: Vec<NativeLibraryInfo>,
    }

    // =========================================================================
    // RPC error + wire helpers
    // =========================================================================

    fn static_kind(kind: String) -> &'static str {
        match kind.as_str() {
            "extension" => "extension",
            "op" => "op",
            "state_slot" => "state_slot",
            "evaluator" => "evaluator",
            "panel" => "panel",
            "overlay" => "overlay",
            "actor" => "actor",
            "library" => "library",
            _ => "unknown",
        }
    }

    fn static_format(format: String) -> &'static str {
        match format.as_str() {
            "BEV2" => "BEV2",
            "BLV2" => "BLV2",
            "BOV1" => "BOV1",
            "BPN2" => "BPN2",
            "BVE1" => "BVE1",
            "BCI1" => "BCI1",
            "BLB1" => "BLB1",
            "BLA1" => "BLA1",
            "state_slot" => "state_slot",
            "blood_reg" => "blood_reg",
            "BaExtBuffer" => "BaExtBuffer",
            _ => "ba_data",
        }
    }

    pub(super) fn read_err(r: &mut R<'_>) -> NativeExtError {
        let tag = r.u8().unwrap_or(255);
        match tag {
            0 => {
                let p = PathBuf::from(r.str().unwrap_or_default());
                let message = r.str().unwrap_or_default();
                NativeExtError::Io {
                    path: p,
                    source: std::io::Error::other(message),
                }
            }
            1 => NativeExtError::ManifestParse {
                path: PathBuf::from(r.str().unwrap_or_default()),
                message: r.str().unwrap_or_default(),
            },
            2 => NativeExtError::InvalidManifest {
                path: PathBuf::from(r.str().unwrap_or_default()),
                message: r.str().unwrap_or_default(),
            },
            3 => NativeExtError::PathConfinement(r.str().unwrap_or_default()),
            4 => NativeExtError::LoadLibrary {
                path: PathBuf::from(r.str().unwrap_or_default()),
                message: r.str().unwrap_or_default(),
            },
            5 => NativeExtError::MissingSymbol {
                path: PathBuf::from(r.str().unwrap_or_default()),
                symbol: r.str().unwrap_or_default(),
            },
            6 => NativeExtError::AbiMismatch {
                path: PathBuf::from(r.str().unwrap_or_default()),
                expected: r.u32().unwrap_or(0),
                actual: r.u32().unwrap_or(0),
            },
            7 => NativeExtError::StructSizeTooSmall {
                path: PathBuf::from(r.str().unwrap_or_default()),
                min: usize::try_from(r.u64().unwrap_or(0)).unwrap_or(usize::MAX),
                actual: r.u32().unwrap_or(0),
            },
            8 => NativeExtError::InvalidDescriptor {
                ext_id: r.str().unwrap_or_default(),
                detail: r.str().unwrap_or_default(),
            },
            9 => {
                let kind = static_kind(r.str().unwrap_or_default());
                NativeExtError::Duplicate {
                    kind,
                    name: r.str().unwrap_or_default(),
                }
            }
            10 => {
                let kind = static_kind(r.str().unwrap_or_default());
                NativeExtError::NotFound {
                    kind,
                    name: r.str().unwrap_or_default(),
                }
            }
            11 => NativeExtError::CallFailed {
                target: r.str().unwrap_or_default(),
                status: r.i32().unwrap_or(0),
                detail: r.str().unwrap_or_default(),
            },
            12 => NativeExtError::Trapped {
                target: r.str().unwrap_or_default(),
                code: r.i32().unwrap_or(0),
                detail: r.str().unwrap_or_default(),
            },
            13 => NativeExtError::Panicked {
                target: r.str().unwrap_or_default(),
            },
            14 => {
                let format = static_format(r.str().unwrap_or_default());
                NativeExtError::InvalidBinary {
                    format,
                    detail: r.str().unwrap_or_default(),
                }
            }
            _ => NativeExtError::InvalidBinary {
                format: "ba_data",
                detail: format!("unknown NativeExtError tag {tag}"),
            },
        }
    }

    pub(super) fn decode_err(target: &str, rc: i32, out: &[u8]) -> NativeExtError {
        if rc == 1 && !out.is_empty() {
            let mut r = R::new(out);
            read_err(&mut r)
        } else if rc == 1 {
            NativeExtError::CallFailed {
                target: target.to_owned(),
                status: BA_EXT_ERR_ENGINE,
                detail: "empty ba_data error payload".to_owned(),
            }
        } else {
            NativeExtError::CallFailed {
                target: target.to_owned(),
                status: BA_EXT_ERR_ENGINE,
                detail: String::from_utf8_lossy(out).into_owned(),
            }
        }
    }

    pub(super) fn finish<T>(
        target: &str,
        rc: i32,
        out: Vec<u8>,
        f: impl FnOnce(&mut R<'_>) -> Result<T, String>,
    ) -> NativeExtResult<T> {
        if rc == 0 {
            let mut r = R::new(&out);
            match f(&mut r) {
                Ok(v) => Ok(v),
                Err(e) => Err(NativeExtError::InvalidBinary {
                    format: "ba_data",
                    detail: e,
                }),
            }
        } else {
            Err(decode_err(target, rc, &out))
        }
    }

    fn finish_bytes(target: &str, rc: i32, out: Vec<u8>) -> NativeExtResult<Vec<u8>> {
        if rc == 0 {
            Ok(out)
        } else {
            Err(decode_err(target, rc, &out))
        }
    }

    fn finish_unit(target: &str, rc: i32, out: Vec<u8>) -> NativeExtResult<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(decode_err(target, rc, &out))
        }
    }

    pub(super) fn rd_vec<T>(
        r: &mut R<'_>,
        min: usize,
        mut f: impl FnMut(&mut R<'_>) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let n = r.count(min)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(f(r)?);
        }
        Ok(out)
    }

    fn fn_addr(f: BaHostLookupFn) -> u64 {
        f as *const () as usize as u64
    }

    fn fn_from_addr(v: u64) -> Option<BaHostLookupFn> {
        if v == 0 {
            None
        } else {
            // SAFETY: only a non-null `BaHostLookupFn` pointer is ever stored here.
            Some(unsafe {
                std::mem::transmute::<*const c_void, BaHostLookupFn>(v as usize as *const c_void)
            })
        }
    }

    // =========================================================================
    // BloodPackageSpec / capabilities / manifest / guide wire codecs
    // =========================================================================

    fn write_package(w: &mut W, b: &BloodPackageSpec) -> Result<(), NativeExtError> {
        w.str(&b.package_name);
        w.str(try_path_text(&b.package_dir)?);
        Ok(())
    }

    fn read_package(r: &mut R<'_>) -> Result<BloodPackageSpec, String> {
        let package_name = r.str()?;
        let package_dir = PathBuf::from(r.str()?);
        Ok(BloodPackageSpec {
            package_name,
            package_dir,
        })
    }

    fn read_opt_package(r: &mut R<'_>) -> Result<Option<BloodPackageSpec>, String> {
        if r.bool()? {
            Ok(Some(read_package(r)?))
        } else {
            Ok(None)
        }
    }

    fn write_caps(w: &mut W, c: &CapabilitiesSectionToml) {
        w.strs(&c.ops);
        w.strs(&c.state_slots);
        w.strs(&c.evaluators);
        w.strs(&c.panels);
        w.strs(&c.overlays);
    }

    fn read_caps(r: &mut R<'_>) -> Result<CapabilitiesSectionToml, String> {
        Ok(CapabilitiesSectionToml {
            ops: r.strs()?,
            state_slots: r.strs()?,
            evaluators: r.strs()?,
            panels: r.strs()?,
            overlays: r.strs()?,
        })
    }

    fn write_manifest(w: &mut W, m: &NativeExtManifest) -> Result<(), NativeExtError> {
        w.str(&m.id);
        w.str(&m.version);
        w.str(&m.name);
        w.str(&m.summary);
        w.u32(m.abi_version);
        w.str(&m.library_name);
        w.opt_str(m.entry.as_deref());
        w.opt_str(m.repository.as_deref());
        w.opt_str(m.homepage.as_deref());
        w.opt_str(m.source.as_deref());
        w.opt_str(m.commit.as_deref());
        w.u64(m.releases.len() as u64);
        for (k, v) in &m.releases {
            w.str(k);
            w.str(v);
        }
        w.str(try_path_text(&m.manifest_path)?);
        w.str(try_path_text(&m.root_dir)?);
        let lp = match &m.library_path {
            Some(p) => Some(try_path_text(p)?),
            None => None,
        };
        w.opt_str(lp);
        match &m.blood_package {
            Some(b) => {
                w.bool(true);
                write_package(w, b)?;
            }
            None => w.bool(false),
        }
        write_caps(w, &m.capabilities);
        Ok(())
    }

    fn read_manifest(r: &mut R<'_>) -> Result<NativeExtManifest, String> {
        let id = r.str()?;
        let version = r.str()?;
        let name = r.str()?;
        let summary = r.str()?;
        let abi_version = r.u32()?;
        let library_name = r.str()?;
        let entry = r.opt_str()?;
        let repository = r.opt_str()?;
        let homepage = r.opt_str()?;
        let source = r.opt_str()?;
        let commit = r.opt_str()?;
        let n = r.count(16)?;
        let mut releases = BTreeMap::new();
        for _ in 0..n {
            let k = r.str()?;
            let v = r.str()?;
            releases.insert(k, v);
        }
        let manifest_path = PathBuf::from(r.str()?);
        let root_dir = PathBuf::from(r.str()?);
        let library_path = r.opt_str()?.map(PathBuf::from);
        let blood_package = read_opt_package(r)?;
        let capabilities = read_caps(r)?;
        Ok(NativeExtManifest {
            id,
            version,
            name,
            summary,
            abi_version,
            library_name,
            entry,
            repository,
            homepage,
            source,
            commit,
            releases,
            manifest_path,
            root_dir,
            library_path,
            blood_package,
            capabilities,
        })
    }

    fn read_opt_manifest(r: &mut R<'_>) -> Result<Option<NativeExtManifest>, String> {
        if r.bool()? {
            Ok(Some(read_manifest(r)?))
        } else {
            Ok(None)
        }
    }

    fn write_guide(w: &mut W, g: &ExtensionGuide) -> Result<(), NativeExtError> {
        w.str(&g.id);
        w.str(&g.dir_name);
        w.str(&g.summary);
        w.str(try_path_text(&g.root_dir)?);
        w.str(try_path_text(&g.path)?);
        w.u64(g.subguides.len() as u64);
        for sg in &g.subguides {
            w.str(&sg.topic);
            w.str(try_path_text(&sg.path)?);
        }
        Ok(())
    }

    fn read_guide(r: &mut R<'_>) -> Result<ExtensionGuide, String> {
        let id = r.str()?;
        let dir_name = r.str()?;
        let summary = r.str()?;
        let root_dir = PathBuf::from(r.str()?);
        let path = PathBuf::from(r.str()?);
        let subguides = rd_vec(r, 16, |r| {
            Ok(ExtensionSubGuide {
                topic: r.str()?,
                path: PathBuf::from(r.str()?),
            })
        })?;
        Ok(ExtensionGuide {
            id,
            dir_name,
            summary,
            root_dir,
            path,
            subguides,
        })
    }

    fn read_guides(r: &mut R<'_>) -> Result<Vec<ExtensionGuide>, String> {
        rd_vec(r, 32, read_guide)
    }

    fn write_ext_info(w: &mut W, x: &NativeExtInfo) -> Result<(), NativeExtError> {
        w.str(&x.ext_id);
        w.str(&x.version);
        w.str(&x.name);
        w.str(&x.summary);
        w.str(&x.library_path);
        w.u64(x.ops.len() as u64);
        for o in &x.ops {
            w.str(&o.name);
            w.str(&o.doc);
            w.u32(o.req_schema_tag);
            w.u32(o.resp_schema_tag);
            w.u32(o.flags);
        }
        w.u64(x.state_slots.len() as u64);
        for s in &x.state_slots {
            w.str(&s.slot_id);
            w.u32(s.magic);
            w.u32(s.version);
            w.u32(s.byte_size);
            w.bool(s.blendable);
        }
        w.u64(x.evaluators.len() as u64);
        for e in &x.evaluators {
            w.str(&e.eval_id);
            w.str(&e.slot_id);
            w.u32(e.flags);
        }
        w.u64(x.panels.len() as u64);
        for p in &x.panels {
            w.str(&p.panel_id);
            w.str(&p.title);
            w.str(&p.slot_id);
            w.u32(p.flags);
        }
        w.u64(x.overlays.len() as u64);
        for o in &x.overlays {
            w.str(&o.overlay_id);
            w.str(&o.slot_id);
            w.u32(o.flags);
        }
        w.str(try_path_text(&x.root_dir)?);
        w.str(try_path_text(&x.assets_dir)?);
        w.u64(x.actors.len() as u64);
        for a in &x.actors {
            w.str(&a.eval_id);
            w.u32(a.flags);
            w.u64(a.channels.len() as u64);
            for c in &a.channels {
                w.str(&c.name);
                w.u32(c.kind as u32);
                w.u32(c.flags);
                w.f32_4(c.value);
                w.f32_2(c.range);
            }
        }
        w.u64(x.libraries.len() as u64);
        for l in &x.libraries {
            w.str(&l.library_id);
            w.str(&l.title);
            w.str(&l.slot_id);
            w.u32(l.flags);
        }
        Ok(())
    }

    fn read_actor_info(r: &mut R<'_>) -> Result<NativeActorInfo, String> {
        let eval_id = r.str()?;
        let flags = r.u32()?;
        let channels = rd_vec(r, 4, |r| {
            let name = r.str()?;
            let code = r.u32()?;
            let kind = ChannelKind::from_code(code)
                .ok_or_else(|| format!("unknown ba_data channel kind code {code}"))?;
            let cflags = r.u32()?;
            let value = r.f32_4()?;
            let range = r.f32_2()?;
            Ok(NativeChannelInfo {
                name,
                kind,
                flags: cflags,
                value,
                range,
            })
        })?;
        Ok(NativeActorInfo {
            eval_id,
            flags,
            channels,
        })
    }

    fn read_library_info(r: &mut R<'_>) -> Result<NativeLibraryInfo, String> {
        Ok(NativeLibraryInfo {
            library_id: r.str()?,
            title: r.str()?,
            slot_id: r.str()?,
            flags: r.u32()?,
        })
    }

    fn read_ext_info(r: &mut R<'_>) -> Result<NativeExtInfo, String> {
        let ext_id = r.str()?;
        let version = r.str()?;
        let name = r.str()?;
        let summary = r.str()?;
        let library_path = r.str()?;
        let ops = rd_vec(r, 8, |r| {
            Ok(NativeOpInfo {
                name: r.str()?,
                doc: r.str()?,
                req_schema_tag: r.u32()?,
                resp_schema_tag: r.u32()?,
                flags: r.u32()?,
            })
        })?;
        let state_slots = rd_vec(r, 4, |r| {
            Ok(NativeSlotInfo {
                slot_id: r.str()?,
                magic: r.u32()?,
                version: r.u32()?,
                byte_size: r.u32()?,
                blendable: r.bool()?,
            })
        })?;
        let evaluators = rd_vec(r, 8, |r| {
            Ok(NativeEvaluatorInfo {
                eval_id: r.str()?,
                slot_id: r.str()?,
                flags: r.u32()?,
            })
        })?;
        let panels = rd_vec(r, 8, |r| {
            Ok(NativePanelInfo {
                panel_id: r.str()?,
                title: r.str()?,
                slot_id: r.str()?,
                flags: r.u32()?,
            })
        })?;
        let overlays = rd_vec(r, 8, |r| {
            Ok(NativeOverlayInfo {
                overlay_id: r.str()?,
                slot_id: r.str()?,
                flags: r.u32()?,
            })
        })?;
        let root_dir = PathBuf::from(r.str()?);
        let assets_dir = PathBuf::from(r.str()?);
        let actors = rd_vec(r, 4, read_actor_info)?;
        let libraries = rd_vec(r, 8, read_library_info)?;
        Ok(NativeExtInfo {
            ext_id,
            version,
            name,
            summary,
            library_path,
            ops,
            state_slots,
            evaluators,
            panels,
            overlays,
            root_dir,
            assets_dir,
            actors,
            libraries,
        })
    }

    fn read_opt_ext_info(r: &mut R<'_>) -> Result<Option<NativeExtInfo>, String> {
        if r.bool()? {
            Ok(Some(read_ext_info(r)?))
        } else {
            Ok(None)
        }
    }

    fn read_ext_infos(r: &mut R<'_>) -> Result<Vec<NativeExtInfo>, String> {
        rd_vec(r, 8, read_ext_info)
    }

    fn read_library_item(r: &mut R<'_>) -> Result<LibraryItem, String> {
        let id = r.str()?;
        let label = r.str()?;
        let category = r.str()?;
        let tags = r.strs()?;
        let thumb_format = r.u32()?;
        let thumb_size = [r.u32()?, r.u32()?];
        let thumb = r.bytes()?;
        Ok(LibraryItem {
            id,
            label,
            category,
            tags,
            thumb_format,
            thumb_size,
            thumb,
        })
    }

    pub(super) fn read_library_items(r: &mut R<'_>) -> Result<Vec<LibraryItem>, String> {
        rd_vec(r, 16, read_library_item)
    }

    pub(super) fn read_apply_result(r: &mut R<'_>) -> Result<ApplyResult, String> {
        let state = if r.bool()? { Some(r.bytes()?) } else { None };
        let channels = rd_vec(r, 16, |r| {
            let name = r.str()?;
            let code = r.u32()?;
            let kind = ChannelKind::from_code(code)
                .ok_or_else(|| format!("unknown ba_data channel kind code {code}"))?;
            let v = r.f32_4()?;
            let id = r.u32()?;
            Ok(super::eval_v3::ApplyChannel {
                name,
                kind,
                v,
                id,
            })
        })?;
        Ok(ApplyResult { state, channels })
    }

    pub(super) fn read_eval_bone_v2(r: &mut R<'_>) -> Result<EvalBoneV2, String> {
        let name = r.str()?;
        let parent_idx = r.i32()?;
        let head = r.f32_3()?;
        let tail = r.f32_3()?;
        let mut world = [0.0f32; 12];
        for slot in &mut world {
            *slot = r.f32()?;
        }
        Ok(EvalBoneV2 {
            name,
            parent_idx,
            head,
            tail,
            world_mat3x4: world,
        })
    }

    fn read_eval_v2_output(r: &mut R<'_>) -> Result<EvalOutputV2, String> {
        let flags = r.u16()?;
        let eval_ns = r.u64()?;
        let meshes = rd_vec(r, 16, |r| {
            let name = r.str()?;
            let color_rgba = r.b4()?;
            let roughness = r.f32()?;
            let metallic = r.f32()?;
            let positions = r.f32_3s()?;
            let normals = if r.bool()? {
                Some(r.f32_3s()?)
            } else {
                None
            };
            let uvs = if r.bool()? {
                Some(r.f32_2s()?)
            } else {
                None
            };
            let triangles = rd_vec(r, 12, |r| Ok([r.u32()?, r.u32()?, r.u32()?]))?;
            let tri_mask_bits = if r.bool()? {
                Some(r.bytes()?)
            } else {
                None
            };
            Ok(EvalMeshV2 {
                name,
                color_rgba,
                roughness,
                metallic,
                positions,
                normals,
                uvs,
                triangles,
                tri_mask_bits,
            })
        })?;
        let bones = rd_vec(r, 32, read_eval_bone_v2)?;
        let export_blob = r.bytes()?;
        let metrics_blob = r.bytes()?;
        Ok(EvalOutputV2 {
            flags,
            eval_ns,
            meshes,
            bones,
            export_blob,
            metrics_blob,
        })
    }

    fn write_panel_payload(w: &mut W, p: &PanelControlPayloadV2) {
        match p {
            PanelControlPayloadV2::SliderF32 {
                min,
                max,
                step,
                default,
                value,
                unit,
            } => {
                w.u8(0);
                w.f32(*min);
                w.f32(*max);
                w.f32(*step);
                w.f32(*default);
                w.f32(*value);
                w.str(unit);
            }
            PanelControlPayloadV2::SliderI32 {
                min,
                max,
                step,
                default,
                value,
                unit,
            } => {
                w.u8(1);
                w.i32(*min);
                w.i32(*max);
                w.i32(*step);
                w.i32(*default);
                w.i32(*value);
                w.str(unit);
            }
            PanelControlPayloadV2::Dropdown {
                value,
                default,
                options,
            } => {
                w.u8(2);
                w.u32(*value);
                w.u32(*default);
                w.u64(options.len() as u64);
                for (a, b, c) in options {
                    w.u32(*a);
                    w.str(b);
                    w.str(c);
                }
            }
            PanelControlPayloadV2::Toggle {
                value,
                default,
                bit_mask,
            } => {
                w.u8(3);
                w.bool(*value);
                w.bool(*default);
                w.u32(*bit_mask);
            }
            PanelControlPayloadV2::Bitmask {
                value,
                default,
                bits,
            } => {
                w.u8(4);
                w.u32(*value);
                w.u32(*default);
                w.u64(bits.len() as u64);
                for (a, b, c) in bits {
                    w.u8(*a);
                    w.str(b);
                    w.str(c);
                }
            }
            PanelControlPayloadV2::BlendPad2D {
                x,
                y,
                min_x,
                max_x,
                min_y,
                max_y,
            } => {
                w.u8(5);
                w.f32(*x);
                w.f32(*y);
                w.f32(*min_x);
                w.f32(*max_x);
                w.f32(*min_y);
                w.f32(*max_y);
            }
            PanelControlPayloadV2::BlendTriangle3 {
                weights,
                corners,
                region_idx,
                regions,
            } => {
                w.u8(6);
                w.f32_3(*weights);
                w.str(&corners[0]);
                w.str(&corners[1]);
                w.str(&corners[2]);
                w.u8(*region_idx);
                w.strs(regions);
            }
            PanelControlPayloadV2::ActionButton { payload } => {
                w.u8(7);
                w.bytes(payload);
            }
            PanelControlPayloadV2::Group { collapsed } => {
                w.u8(8);
                w.bool(*collapsed);
            }
            PanelControlPayloadV2::Readout { text } => {
                w.u8(9);
                w.str(text);
            }
        }
    }

    fn write_panel(w: &mut W, p: &PanelV2) {
        w.u16(p.flags);
        w.str(&p.panel_id);
        w.str(&p.title);
        w.str(&p.slot_id);
        w.strs(&p.tabs);
        w.u64(p.sections.len() as u64);
        for sec in &p.sections {
            w.str(&sec.id);
            w.str(&sec.title);
            w.bool(sec.collapsible);
            w.u8(sec.tab_index);
            w.u64(sec.controls.len() as u64);
            for c in &sec.controls {
                w.str(&c.id);
                w.str(&c.label);
                w.u8(c.bind_kind);
                w.u32(c.byte_offset);
                w.u32(c.param_id);
                w.str(&c.op_name);
                write_panel_payload(w, &c.payload);
            }
        }
    }

    fn read_panel_payload(r: &mut R<'_>) -> Result<PanelControlPayloadV2, String> {
        let tag = r.u8()?;
        match tag {
            0 => Ok(PanelControlPayloadV2::SliderF32 {
                min: r.f32()?,
                max: r.f32()?,
                step: r.f32()?,
                default: r.f32()?,
                value: r.f32()?,
                unit: r.str()?,
            }),
            1 => Ok(PanelControlPayloadV2::SliderI32 {
                min: r.i32()?,
                max: r.i32()?,
                step: r.i32()?,
                default: r.i32()?,
                value: r.i32()?,
                unit: r.str()?,
            }),
            2 => Ok(PanelControlPayloadV2::Dropdown {
                value: r.u32()?,
                default: r.u32()?,
                options: rd_vec(r, 20, |r| Ok((r.u32()?, r.str()?, r.str()?)))?,
            }),
            3 => Ok(PanelControlPayloadV2::Toggle {
                value: r.bool()?,
                default: r.bool()?,
                bit_mask: r.u32()?,
            }),
            4 => Ok(PanelControlPayloadV2::Bitmask {
                value: r.u32()?,
                default: r.u32()?,
                bits: rd_vec(r, 17, |r| Ok((r.u8()?, r.str()?, r.str()?)))?,
            }),
            5 => Ok(PanelControlPayloadV2::BlendPad2D {
                x: r.f32()?,
                y: r.f32()?,
                min_x: r.f32()?,
                max_x: r.f32()?,
                min_y: r.f32()?,
                max_y: r.f32()?,
            }),
            6 => Ok(PanelControlPayloadV2::BlendTriangle3 {
                weights: r.f32_3()?,
                corners: [r.str()?, r.str()?, r.str()?],
                region_idx: r.u8()?,
                regions: r.strs()?,
            }),
            7 => Ok(PanelControlPayloadV2::ActionButton {
                payload: r.bytes()?,
            }),
            8 => Ok(PanelControlPayloadV2::Group {
                collapsed: r.bool()?,
            }),
            9 => Ok(PanelControlPayloadV2::Readout { text: r.str()? }),
            _ => Err(format!("unknown ba_data panel control payload tag {tag}")),
        }
    }

    fn read_panel(r: &mut R<'_>) -> Result<PanelV2, String> {
        let flags = r.u16()?;
        let panel_id = r.str()?;
        let title = r.str()?;
        let slot_id = r.str()?;
        let tabs = r.strs()?;
        let sections = rd_vec(r, 26, |r| {
            let id = r.str()?;
            let title = r.str()?;
            let collapsible = r.bool()?;
            let tab_index = r.u8()?;
            let controls = rd_vec(r, 32, |r| {
                let id = r.str()?;
                let label = r.str()?;
                let bind_kind = r.u8()?;
                let byte_offset = r.u32()?;
                let param_id = r.u32()?;
                let op_name = r.str()?;
                let payload = read_panel_payload(r)?;
                Ok(PanelControlV2 {
                    id,
                    label,
                    bind_kind,
                    byte_offset,
                    param_id,
                    op_name,
                    payload,
                })
            })?;
            Ok(PanelSectionV2 {
                id,
                title,
                collapsible,
                tab_index,
                controls,
            })
        })?;
        Ok(PanelV2 {
            flags,
            panel_id,
            title,
            slot_id,
            tabs,
            sections,
        })
    }

    fn write_overlay(w: &mut W, ov: &OverlayV1) {
        w.u16(ov.flags);
        w.str(&ov.overlay_id);
        w.u64(ov.primitives.len() as u64);
        for pr in &ov.primitives {
            w.u8(pr.kind);
            w.u32(pr.hit_id);
            w.u32(pr.color_rgba);
            w.f32(pr.size);
            w.str(&pr.label);
            w.f32_3s(&pr.points);
        }
    }

    fn read_overlay(r: &mut R<'_>) -> Result<OverlayV1, String> {
        let flags = r.u16()?;
        let overlay_id = r.str()?;
        let primitives = rd_vec(r, 29, |r| {
            Ok(OverlayPrimV1 {
                kind: r.u8()?,
                hit_id: r.u32()?,
                color_rgba: r.u32()?,
                size: r.f32()?,
                label: r.str()?,
                points: r.f32_3s()?,
            })
        })?;
        Ok(OverlayV1 {
            flags,
            overlay_id,
            primitives,
        })
    }

    fn write_overlay_event(w: &mut W, ev: &OverlayEventV1) {
        w.u8(ev.phase);
        w.u8(ev.flags);
        w.u32(ev.hit_id);
        w.f32_3(ev.pos);
        w.f32_3(ev.delta);
        w.f32(ev.frame);
    }

    fn read_overlay_event(r: &mut R<'_>) -> Result<OverlayEventV1, String> {
        Ok(OverlayEventV1 {
            phase: r.u8()?,
            flags: r.u8()?,
            hit_id: r.u32()?,
            pos: r.f32_3()?,
            delta: r.f32_3()?,
            frame: r.f32()?,
        })
    }

    // =========================================================================
    // Manifest / guide / host-lookup API
    // =========================================================================

    fn try_path_text(p: &Path) -> Result<&str, NativeExtError> {
        p.to_str().ok_or_else(|| NativeExtError::Io {
            path: p.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "path is not valid UTF-8",
            ),
        })
    }

    /// Canonical short target triple for this host, e.g. `linux-x86_64`,
    /// `macos-aarch64`, or `windows-x86_64`.
    pub fn host_target_triple() -> String {
        let out = must_raw(OP_EXT_HOST_TARGET_TRIPLE, &[]);
        rd(&out, "host_target_triple", |r| r.str())
    }

    /// Shared-library `(prefix, extension)` for a short target triple such as
    /// `linux-x86_64`, `macos-aarch64`, or `windows-x86_64`.
    pub fn target_dll_affixes(target: &str) -> Option<(&'static str, &'static str)> {
        let mut w = W::new();
        w.str(target);
        let out = must_raw(OP_EXT_TARGET_DLL_AFFIXES, &w.buf);
        rd(&out, "target_dll_affixes", |r| {
            if r.bool()? {
                let prefix_raw = r.str()?;
                let ext_raw = r.str()?;
                let prefix: &'static str = if prefix_raw == "lib" { "lib" } else { "" };
                let ext: &'static str = match ext_raw.as_str() {
                    "so" => "so",
                    "dylib" => "dylib",
                    "dll" => "dll",
                    _ => return Ok(None),
                };
                Ok(Some((prefix, ext)))
            } else {
                Ok(None)
            }
        })
    }

    /// Candidate shared-library filenames for `lib_name` on `target`.
    pub fn target_lib_filenames(lib_name: &str, target: &str) -> Vec<String> {
        let mut w = W::new();
        w.str(lib_name);
        w.str(target);
        let out = must_raw(OP_EXT_TARGET_LIB_FILENAMES, &w.buf);
        rd(&out, "target_lib_filenames", |r| r.strs())
    }

    /// Resolve a compiled native library inside `root` for an arbitrary `target`
    /// triple (e.g. inspecting a prebuilt `linux-x86_64` extension dir from macOS).
    pub fn resolve_library_path_for_target(
        root: &Path,
        lib_name: &str,
        target: &str,
        allow_generic: bool,
    ) -> NativeExtResult<Option<PathBuf>> {
        let mut w = W::new();
        w.str(try_path_text(root)?);
        w.str(lib_name);
        w.str(target);
        w.bool(allow_generic);
        let (rc, out) = rpc_raw(OP_EXT_RESOLVE_LIBRARY_PATH, &w.buf);
        finish("resolve_library_path_for_target", rc, out, |r| {
            if r.bool()? {
                Ok(Some(PathBuf::from(r.str()?)))
            } else {
                Ok(None)
            }
        })
    }

    /// Locate a Blood source entry point inside an extension directory, if it can
    /// be compiled with `blood build --release --emit cdylib`.
    pub fn blood_entry_for_dir(root: &Path, manifest: &NativeExtManifest) -> Option<PathBuf> {
        let mut w = W::new();
        w.str(try_path_text(root).ok()?);
        write_manifest(&mut w, manifest).ok()?;
        let out = must_raw(OP_EXT_BLOOD_ENTRY_FOR_DIR, &w.buf);
        rd(&out, "blood_entry_for_dir", |r| {
            Ok(r.opt_str()?.map(PathBuf::from))
        })
    }

    /// Probe whether a shared library can be dynamically loaded on this host without
    /// invoking `ba_ext_init_blood`. Returns the full, unredacted loader error on failure.
    pub fn probe_library_loadable(lib_path: &Path) -> Result<(), String> {
        let path_text = match try_path_text(lib_path) {
            Ok(s) => s,
            Err(_) => return Err("path is not valid UTF-8".to_owned()),
        };
        let mut w = W::new();
        w.str(path_text);
        let (rc, out) = rpc_raw(OP_EXT_PROBE_LIBRARY_LOADABLE, &w.buf);
        if rc == 0 {
            Ok(())
        } else {
            let raw = if out.first() == Some(&0) {
                &out[1..]
            } else {
                &out[..]
            };
            Err(String::from_utf8_lossy(raw).into_owned())
        }
    }

    pub fn parse_manifest_toml(manifest_path: &Path) -> NativeExtResult<NativeExtManifest> {
        let mut w = W::new();
        w.str(try_path_text(manifest_path)?);
        let (rc, out) = rpc_raw(OP_EXT_PARSE_MANIFEST_TOML, &w.buf);
        finish("parse_manifest_toml", rc, out, read_manifest)
    }

    /// Default extension search directories.
    pub fn default_search_dirs(extra_dirs: &[PathBuf], project_dir: Option<&Path>) -> Vec<PathBuf> {
        let mut extras = Vec::new();
        for p in extra_dirs {
            if let Ok(s) = try_path_text(p) {
                extras.push(s.to_owned());
            }
        }
        let proj = project_dir.and_then(|p| try_path_text(p).ok().map(str::to_owned));
        let mut w = W::new();
        w.strs(&extras);
        w.opt_str(proj.as_deref());
        let out = must_raw(OP_EXT_DEFAULT_SEARCH_DIRS, &w.buf);
        rd(&out, "default_search_dirs", |r| {
            Ok(r.strs()?.into_iter().map(PathBuf::from).collect())
        })
    }

    /// Discover all abi_version 2 or 3 native extension.toml manifests across search dirs.
    /// Returns `(manifests, diagnostics)` so malformed manifests are never silently swallowed.
    pub fn discover_manifests(
        extra_dirs: &[PathBuf],
        project_dir: Option<&Path>,
    ) -> (Vec<NativeExtManifest>, Vec<NativeExtError>) {
        let mut input_errors = Vec::new();
        let mut extras = Vec::new();
        for p in extra_dirs {
            match try_path_text(p) {
                Ok(s) => extras.push(s.to_owned()),
                Err(e) => input_errors.push(e),
            }
        }
        let proj = match project_dir {
            Some(p) => match try_path_text(p) {
                Ok(s) => Some(s.to_owned()),
                Err(e) => {
                    input_errors.push(e);
                    None
                }
            },
            None => None,
        };
        let mut w = W::new();
        w.strs(&extras);
        w.opt_str(proj.as_deref());
        let out = must_raw(OP_EXT_DISCOVER_MANIFESTS, &w.buf);
        let (manifests, mut remote_errors) = rd(&out, "discover_manifests", |r| {
            let manifests = rd_vec(r, 1, read_manifest)?;
            let errors = rd_vec(r, 1, |r| Ok(read_err(r)))?;
            Ok((manifests, errors))
        });
        input_errors.append(&mut remote_errors);
        (manifests, input_errors)
    }

    /// Return `true` when `raw` is a safe single-segment topic slug (no `..`,
    /// leading `.`, path separators, whitespace, or control characters).
    pub fn is_safe_guide_topic_slug(raw: &str) -> bool {
        let mut w = W::new();
        w.str(raw);
        let out = must_raw(OP_EXT_IS_SAFE_GUIDE_TOPIC_SLUG, &w.buf);
        rd(&out, "is_safe_guide_topic_slug", |r| r.bool())
    }

    /// Convert a Markdown heading into a lowercase ASCII hyphen-separated slug.
    pub fn guide_heading_slug(heading: &str) -> String {
        let mut w = W::new();
        w.str(heading);
        let out = must_raw(OP_EXT_GUIDE_HEADING_SLUG, &w.buf);
        rd(&out, "guide_heading_slug", |r| r.str())
    }

    /// Extract top-level `## <Heading>` sections from a Markdown guide in document
    /// order (ignoring lines inside fenced code blocks).
    pub fn extract_guide_sections(text: &str) -> Vec<(String, String)> {
        let mut w = W::new();
        w.str(text);
        let out = must_raw(OP_EXT_EXTRACT_GUIDE_SECTIONS, &w.buf);
        rd(&out, "extract_guide_sections", |r| {
            rd_vec(r, 16, |r| Ok((r.str()?, r.str()?)))
        })
    }

    /// Find a `## <Heading>` section in `text` using ASCII case-insensitive exact,
    /// prefix, or word matching. Rejects empty queries and path-traversal tokens.
    pub fn find_guide_section(text: &str, query: &str) -> Option<String> {
        let mut w = W::new();
        w.str(text);
        w.str(query);
        let out = must_raw(OP_EXT_FIND_GUIDE_SECTION, &w.buf);
        rd(&out, "find_guide_section", |r| r.opt_str())
    }

    /// List sorted, deduplicated sub-topic names for `guide`.
    pub fn guide_topic_names(guide: &ExtensionGuide, body: &str) -> Vec<String> {
        let mut w = W::new();
        if write_guide(&mut w, guide).is_err() {
            return Vec::new();
        }
        w.str(body);
        let out = must_raw(OP_EXT_GUIDE_TOPIC_NAMES, &w.buf);
        rd(&out, "guide_topic_names", |r| r.strs())
    }

    /// Find a confined `guides/<topic>.md` sub-guide by safe, ASCII case-insensitive slug.
    pub fn find_subguide<'a>(
        guide: &'a ExtensionGuide,
        topic: &str,
    ) -> Option<&'a ExtensionSubGuide> {
        let mut w = W::new();
        let Ok(()) = write_guide(&mut w, guide) else { return None };
        w.str(topic);
        let out = must_raw(OP_EXT_FIND_SUBGUIDE, &w.buf);
        let hit = rd(&out, "find_subguide", |r| {
            if r.bool()? {
                Ok(Some((r.str()?, r.str()?)))
            } else {
                Ok(None)
            }
        });
        let (topic_found, path_found) = hit?;
        guide.subguides.iter().find(|sg| {
            sg.topic == topic_found && sg.path.to_str() == Some(path_found.as_str())
        })
    }

    /// Discover installed extension guides across the explicit `dirs` list.
    pub fn discover_guides_in_dirs(dirs: &[PathBuf]) -> Vec<ExtensionGuide> {
        let mut texts = Vec::new();
        for p in dirs {
            if let Ok(s) = try_path_text(p) {
                texts.push(s.to_owned());
            }
        }
        let mut w = W::new();
        w.strs(&texts);
        let out = must_raw(OP_EXT_DISCOVER_GUIDES_IN_DIRS, &w.buf);
        rd(&out, "discover_guides_in_dirs", read_guides)
    }

    /// Discover installed extension guides across the default search dirs.
    pub fn discover_guides(extra_dirs: &[PathBuf], project_dir: Option<&Path>) -> Vec<ExtensionGuide> {
        let mut extras = Vec::new();
        for p in extra_dirs {
            if let Ok(s) = try_path_text(p) {
                extras.push(s.to_owned());
            }
        }
        let proj = project_dir.and_then(|p| try_path_text(p).ok().map(str::to_owned));
        let mut w = W::new();
        w.strs(&extras);
        w.opt_str(proj.as_deref());
        let out = must_raw(OP_EXT_DISCOVER_GUIDES, &w.buf);
        rd(&out, "discover_guides", read_guides)
    }

    /// Resolve an extension guide by canonical ID, directory name, separator-folded
    /// alias (`.`/`_`/`-`), or trailing dot-segment short name when unambiguous.
    pub fn find_guide<'a>(guides: &'a [ExtensionGuide], query: &str) -> Option<&'a ExtensionGuide> {
        let mut w = W::new();
        w.u64(guides.len() as u64);
        for g in guides {
            if write_guide(&mut w, g).is_err() {
                return None;
            }
        }
        w.str(query);
        let out = must_raw(OP_EXT_FIND_GUIDE, &w.buf);
        let idx = rd(&out, "find_guide", |r| r.opt_u64());
        idx.and_then(|i| usize::try_from(i).ok())
            .and_then(|i| guides.get(i))
    }

    /// Install the process-wide fallback host API lookup used outside an active
    /// ba_ext_init_blood call.
    pub fn set_default_host_lookup(lookup: BaHostLookupFn) {
        let mut w = W::new();
        w.u64(fn_addr(lookup));
        let _ = must_raw(OP_EXT_SET_DEFAULT_HOST_LOOKUP, &w.buf);
    }

    /// Process-wide fallback host API lookup, if installed.
    pub fn default_host_lookup() -> Option<BaHostLookupFn> {
        let out = must_raw(OP_EXT_DEFAULT_HOST_LOOKUP, &[]);
        let v = rd(&out, "default_host_lookup", |r| r.u64());
        fn_from_addr(v)
    }

    // =========================================================================
    // Binary codecs
    // =========================================================================

    pub fn encode_panel_v2(p: &PanelV2) -> Vec<u8> {
        let mut w = W::new();
        write_panel(&mut w, p);
        must_raw(OP_EXT_ENCODE_PANEL_V2, &w.buf)
    }

    pub fn decode_panel_v2(bytes: &[u8]) -> NativeExtResult<PanelV2> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_PANEL_V2, &w.buf);
        finish("decode_panel_v2", rc, out, read_panel)
    }

    pub fn encode_overlay_v1(ov: &OverlayV1) -> Vec<u8> {
        let mut w = W::new();
        write_overlay(&mut w, ov);
        must_raw(OP_EXT_ENCODE_OVERLAY_V1, &w.buf)
    }

    pub fn decode_overlay_v1(bytes: &[u8]) -> NativeExtResult<OverlayV1> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_OVERLAY_V1, &w.buf);
        finish("decode_overlay_v1", rc, out, read_overlay)
    }

    pub fn encode_overlay_event_v1(ev: &OverlayEventV1) -> Vec<u8> {
        let mut w = W::new();
        write_overlay_event(&mut w, ev);
        must_raw(OP_EXT_ENCODE_OVERLAY_EVENT_V1, &w.buf)
    }

    pub fn decode_overlay_event_v1(bytes: &[u8]) -> NativeExtResult<OverlayEventV1> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_OVERLAY_EVENT_V1, &w.buf);
        finish("decode_overlay_event_v1", rc, out, read_overlay_event)
    }

    /// Loaded extensions as `BLV2`.
    pub fn encode_ext_list_v2(list: &[NativeExtInfo]) -> Vec<u8> {
        let mut w = W::new();
        w.u64(list.len() as u64);
        for x in list {
            if write_ext_info(&mut w, x).is_err() {
                return Vec::new();
            }
        }
        must_raw(OP_EXT_ENCODE_EXT_LIST_V2, &w.buf)
    }

    pub fn decode_ext_list_v2(bytes: &[u8]) -> NativeExtResult<Vec<NativeExtInfo>> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_EXT_LIST_V2, &w.buf);
        finish("decode_ext_list_v2", rc, out, read_ext_infos)
    }

    pub fn decode_eval_v2(bytes: &[u8]) -> NativeExtResult<EvalOutputV2> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_EVAL_V2, &w.buf);
        finish("decode_eval_v2", rc, out, read_eval_v2_output)
    }

    // =========================================================================
    // LoadedNativeExt / NativeExtRegistry (handle-based)
    // =========================================================================

    pub struct LoadedNativeExt {
        handle: u64,
        pub info: NativeExtInfo,
        pub blood_package: Option<BloodPackageSpec>,
        pub manifest: Option<NativeExtManifest>,
        pub assets_dir: PathBuf,
    }

    // SAFETY: the handle refers to the pure-Blood loaded-ext table entry; all
    // public fields are ordinary Send + Sync data.
    unsafe impl Send for LoadedNativeExt {}
    unsafe impl Sync for LoadedNativeExt {}

    impl Drop for LoadedNativeExt {
        fn drop(&mut self) {
            if self.handle != 0 && hook::is_installed() {
                let mut w = W::new();
                w.u64(self.handle);
                let _ = rpc_raw(OP_EXT_LOADED_DROP, &w.buf);
            }
        }
    }

    fn loaded_from_handle(handle: u64) -> NativeExtResult<LoadedNativeExt> {
        let mut w = W::new();
        w.u64(handle);
        let (rc, out) = rpc_raw(OP_EXT_LOADED_INFO, &w.buf);
        let parsed = finish("loaded_info", rc, out, |r| {
            let info = read_ext_info(r)?;
            let blood_package = read_opt_package(r)?;
            let manifest = read_opt_manifest(r)?;
            let assets_dir = PathBuf::from(r.str()?);
            Ok((info, blood_package, manifest, assets_dir))
        });
        match parsed {
            Ok((info, blood_package, manifest, assets_dir)) => Ok(LoadedNativeExt {
                handle,
                info,
                blood_package,
                manifest,
                assets_dir,
            }),
            Err(e) => {
                if handle != 0 && hook::is_installed() {
                    let mut w = W::new();
                    w.u64(handle);
                    let _ = rpc_raw(OP_EXT_LOADED_DROP, &w.buf);
                }
                Err(e)
            }
        }
    }

    impl LoadedNativeExt {
        /// Load a compiled native extension shared library and validate its
        /// pure-Blood registration tables.
        ///
        /// # Safety
        /// Calls `dlopen` and executes the library's `ba_ext_init_blood` symbol.
        pub unsafe fn load(
            lib_path: &Path,
            blood_package: Option<BloodPackageSpec>,
            package_root: Option<&Path>,
        ) -> NativeExtResult<Self> {
            Self::load_impl(lib_path, 0, blood_package.as_ref(), package_root, None)
        }

        /// Load a compiled native extension with an explicit host API lookup for
        /// pure-Blood extensions. `None` falls back to [`default_host_lookup`].
        ///
        /// # Safety
        /// Calls `dlopen` and executes the library's `ba_ext_init_blood` entry point.
        pub unsafe fn load_with_lookup(
            lib_path: &Path,
            host_lookup: Option<BaHostLookupFn>,
            blood_package: Option<BloodPackageSpec>,
            package_root: Option<&Path>,
        ) -> NativeExtResult<Self> {
            let addr = host_lookup.map(fn_addr).unwrap_or(0);
            Self::load_impl(lib_path, addr, blood_package.as_ref(), package_root, None)
        }

        fn load_impl(
            lib_path: &Path,
            lookup_addr: u64,
            blood_package: Option<&BloodPackageSpec>,
            package_root: Option<&Path>,
            manifest: Option<&NativeExtManifest>,
        ) -> NativeExtResult<Self> {
            let mut w = W::new();
            w.str(try_path_text(lib_path)?);
            w.u64(lookup_addr);
            match blood_package {
                Some(b) => {
                    w.bool(true);
                    write_package(&mut w, b)?;
                }
                None => w.bool(false),
            }
            let root_s = match package_root {
                Some(p) => Some(try_path_text(p)?),
                None => None,
            };
            w.opt_str(root_s);
            match manifest {
                Some(m) => {
                    w.bool(true);
                    write_manifest(&mut w, m)?;
                }
                None => w.bool(false),
            }
            let (rc, out) = rpc_raw(OP_EXT_LOADED_LOAD, &w.buf);
            let handle = finish("load", rc, out, |r| r.u64())?;
            loaded_from_handle(handle)
        }

        pub fn call_op(
            &self,
            op_idx: usize,
            scene_handle: u64,
            req: &[u8],
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(op_idx as u64);
            w.u64(scene_handle);
            w.bytes(req);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_CALL_OP, &w.buf);
            finish_bytes("call_op", rc, out)
        }

        pub fn default_state(&self, slot_idx: usize) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(slot_idx as u64);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_DEFAULT_STATE, &w.buf);
            finish_bytes("default_state", rc, out)
        }

        pub fn validate_state(&self, slot_idx: usize, bytes: &[u8]) -> NativeExtResult<()> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(slot_idx as u64);
            w.bytes(bytes);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_VALIDATE_STATE, &w.buf);
            finish_unit("validate_state", rc, out)
        }

        pub fn blend_state(
            &self,
            slot_idx: usize,
            a: &[u8],
            b: &[u8],
            t: f32,
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(slot_idx as u64);
            w.bytes(a);
            w.bytes(b);
            w.f32(t);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_BLEND_STATE, &w.buf);
            finish_bytes("blend_state", rc, out)
        }

        pub fn eval(
            &self,
            eval_idx: usize,
            slot_bytes: &[u8],
            frame: f32,
            inputs: &[u8],
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(eval_idx as u64);
            w.bytes(slot_bytes);
            w.f32(frame);
            w.bytes(inputs);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_EVAL, &w.buf);
            finish_bytes("eval", rc, out)
        }

        pub fn build_panel(&self, panel_idx: usize, slot_bytes: &[u8]) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(panel_idx as u64);
            w.bytes(slot_bytes);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_BUILD_PANEL, &w.buf);
            finish_bytes("build_panel", rc, out)
        }

        pub fn build_overlay(
            &self,
            overlay_idx: usize,
            slot_bytes: &[u8],
            frame: f32,
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(overlay_idx as u64);
            w.bytes(slot_bytes);
            w.f32(frame);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_BUILD_OVERLAY, &w.buf);
            finish_bytes("build_overlay", rc, out)
        }

        pub fn overlay_event(
            &self,
            overlay_idx: usize,
            slot_bytes: &[u8],
            event_bytes: &[u8],
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(overlay_idx as u64);
            w.bytes(slot_bytes);
            w.bytes(event_bytes);
            let (rc, out) = rpc_raw(OP_EXT_LOADED_OVERLAY_EVENT, &w.buf);
            finish_bytes("overlay_event", rc, out)
        }
    }

    /// Thread-safe generic host registry of loaded `ba-ext` native extensions.
    pub struct NativeExtRegistry {
        handle: u64,
    }

    // SAFETY: the handle refers to the pure-Blood registry table entry.
    unsafe impl Send for NativeExtRegistry {}
    unsafe impl Sync for NativeExtRegistry {}

    impl Default for NativeExtRegistry {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Drop for NativeExtRegistry {
        fn drop(&mut self) {
            if self.handle != 0 && hook::is_installed() {
                let mut w = W::new();
                w.u64(self.handle);
                let _ = rpc_raw(OP_EXT_REG_DROP, &w.buf);
            }
        }
    }

    fn reg_new_with_addr(addr: u64) -> NativeExtRegistry {
        let mut w = W::new();
        w.u64(addr);
        let (rc, out) = rpc_raw(OP_EXT_REG_NEW, &w.buf);
        if rc != 0 {
            panic!(
                "ba_data ext registry unavailable: {}",
                String::from_utf8_lossy(&out)
            );
        }
        let handle = rd(&out, "registry_new", |r| r.u64());
        NativeExtRegistry { handle }
    }

    impl NativeExtRegistry {
        pub fn new() -> Self {
            reg_new_with_addr(0)
        }

        /// Create a registry whose pure-Blood extensions resolve host API names
        /// through `lookup`.
        pub fn with_host_lookup(lookup: BaHostLookupFn) -> Self {
            reg_new_with_addr(fn_addr(lookup))
        }

        /// Set the host API lookup stored on this registry for subsequent loads.
        pub fn set_host_lookup(&self, lookup: BaHostLookupFn) {
            let mut w = W::new();
            w.u64(self.handle);
            w.u64(fn_addr(lookup));
            let _ = must_raw(OP_EXT_REG_SET_LOOKUP, &w.buf);
        }

        fn load_path_mode(&self, path: &Path, mode: u8, lookup: u64) -> NativeExtResult<NativeExtInfo> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(try_path_text(path)?);
            w.u8(mode);
            w.u64(lookup);
            let (rc, out) = rpc_raw(OP_EXT_REG_LOAD_PATH, &w.buf);
            finish("load_path", rc, out, read_ext_info)
        }

        /// Load an extension from either an `extension.toml` manifest path, an extension
        /// directory containing `extension.toml`, or directly from a compiled shared
        /// library path.
        ///
        /// # Safety
        /// Executes `ba_ext_init_blood` inside the loaded shared library.
        pub unsafe fn load_path(&self, path: &Path) -> NativeExtResult<NativeExtInfo> {
            self.load_path_mode(path, 0, 0)
        }

        /// Load an extension with an explicit pure-Blood host lookup.
        ///
        /// # Safety
        /// Executes `ba_ext_init_blood` inside the loaded shared library.
        pub unsafe fn load_path_with_lookup(
            &self,
            path: &Path,
            host_lookup: Option<BaHostLookupFn>,
        ) -> NativeExtResult<NativeExtInfo> {
            let addr = host_lookup.map(fn_addr).unwrap_or(0);
            self.load_path_mode(path, 1, addr)
        }

        /// Discover all installed pure-Blood extensions and load those with compiled
        /// libraries. Returns `(loaded_infos, errors)`.
        ///
        /// # Safety
        /// Executes `ba_ext_init_blood` inside each discovered library.
        pub unsafe fn discover_and_load(
            &self,
            extra_dirs: &[PathBuf],
            project_dir: Option<&Path>,
        ) -> (Vec<NativeExtInfo>, Vec<NativeExtError>) {
            let mut input_errors = Vec::new();
            let mut extras = Vec::new();
            for p in extra_dirs {
                match try_path_text(p) {
                    Ok(s) => extras.push(s.to_owned()),
                    Err(e) => input_errors.push(e),
                }
            }
            let proj = match project_dir {
                Some(p) => match try_path_text(p) {
                    Ok(s) => Some(s.to_owned()),
                    Err(e) => {
                        input_errors.push(e);
                        None
                    }
                },
                None => None,
            };
            let mut w = W::new();
            w.u64(self.handle);
            w.strs(&extras);
            w.opt_str(proj.as_deref());
            let out = must_raw(OP_EXT_REG_DISCOVER_AND_LOAD, &w.buf);
            let (infos, mut remote_errors) = rd(&out, "discover_and_load", |r| {
                let infos = rd_vec(r, 8, read_ext_info)?;
                let errs = rd_vec(r, 1, |r| Ok(read_err(r)))?;
                Ok((infos, errs))
            });
            input_errors.append(&mut remote_errors);
            (infos, input_errors)
        }

        pub fn list(&self) -> Vec<NativeExtInfo> {
            let mut w = W::new();
            w.u64(self.handle);
            let out = must_raw(OP_EXT_REG_LIST, &w.buf);
            rd(&out, "list", read_ext_infos)
        }

        pub fn get_extension(&self, ext_id: &str) -> Option<NativeExtInfo> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(ext_id);
            let out = must_raw(OP_EXT_REG_GET_EXTENSION, &w.buf);
            rd(&out, "get_extension", read_opt_ext_info)
        }

        pub fn blood_packages(&self) -> Vec<BloodPackageSpec> {
            let mut w = W::new();
            w.u64(self.handle);
            let out = must_raw(OP_EXT_REG_BLOOD_PACKAGES, &w.buf);
            rd(&out, "blood_packages", |r| rd_vec(r, 16, read_package))
        }

        pub fn call_op(
            &self,
            op_name: &str,
            scene_handle: u64,
            req: &[u8],
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(op_name);
            w.u64(scene_handle);
            w.bytes(req);
            let (rc, out) = rpc_raw(OP_EXT_REG_CALL_OP, &w.buf);
            finish_bytes("call_op", rc, out)
        }

        pub fn default_state(&self, slot_id: &str) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(slot_id);
            let (rc, out) = rpc_raw(OP_EXT_REG_DEFAULT_STATE, &w.buf);
            finish_bytes("default_state", rc, out)
        }

        pub fn validate_state(&self, slot_id: &str, bytes: &[u8]) -> NativeExtResult<()> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(slot_id);
            w.bytes(bytes);
            let (rc, out) = rpc_raw(OP_EXT_REG_VALIDATE_STATE, &w.buf);
            finish_unit("validate_state", rc, out)
        }

        pub fn blend_state(
            &self,
            slot_id: &str,
            a: &[u8],
            b: &[u8],
            t: f32,
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(slot_id);
            w.bytes(a);
            w.bytes(b);
            w.f32(t);
            let (rc, out) = rpc_raw(OP_EXT_REG_BLEND_STATE, &w.buf);
            finish_bytes("blend_state", rc, out)
        }

        /// Create a private evaluator workspace for a batch of independent samples.
        pub fn evaluator_instance(&self, eval_id: &str) -> NativeExtResult<(LoadedNativeExt, usize)> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(eval_id);
            let (rc, out) = rpc_raw(OP_EXT_REG_EVALUATOR_INSTANCE, &w.buf);
            let (handle, idx) = finish("evaluator_instance", rc, out, |r| {
                let h = r.u64()?;
                let i = r.u64()?;
                Ok((h, i))
            })?;
            let instance = loaded_from_handle(handle)?;
            let index = usize::try_from(idx).map_err(|_| NativeExtError::InvalidBinary {
                format: "ba_data",
                detail: "evaluator index exceeds usize".to_owned(),
            })?;
            Ok((instance, index))
        }

        pub fn eval(
            &self,
            eval_id: &str,
            slot_bytes: &[u8],
            frame: f32,
            inputs: &[u8],
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(eval_id);
            w.bytes(slot_bytes);
            w.f32(frame);
            w.bytes(inputs);
            let (rc, out) = rpc_raw(OP_EXT_REG_EVAL, &w.buf);
            finish_bytes("eval", rc, out)
        }

        /// The extension ID that owns `eval_id`, or `None` when it is not loaded.
        pub fn extension_id_for_evaluator(&self, eval_id: &str) -> Option<String> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(eval_id);
            let out = must_raw(OP_EXT_REG_EXT_ID_FOR_EVALUATOR, &w.buf);
            rd(&out, "extension_id_for_evaluator", |r| r.opt_str())
        }

        /// The parsed `extension.toml` manifest for the extension owning `eval_id`.
        pub fn manifest_for_evaluator(&self, eval_id: &str) -> Option<NativeExtManifest> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(eval_id);
            let out = must_raw(OP_EXT_REG_MANIFEST_FOR_EVALUATOR, &w.buf);
            rd(&out, "manifest_for_evaluator", read_opt_manifest)
        }

        /// The parsed `extension.toml` manifest for `ext_id`, if loaded from one.
        pub fn manifest_for_extension(&self, ext_id: &str) -> Option<NativeExtManifest> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(ext_id);
            let out = must_raw(OP_EXT_REG_MANIFEST_FOR_EXTENSION, &w.buf);
            rd(&out, "manifest_for_extension", read_opt_manifest)
        }

        /// The state slot an evaluator reads, or `None` when it is not loaded.
        pub fn slot_id_for_evaluator(&self, eval_id: &str) -> Option<String> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(eval_id);
            let out = must_raw(OP_EXT_REG_SLOT_ID_FOR_EVALUATOR, &w.buf);
            rd(&out, "slot_id_for_evaluator", |r| r.opt_str())
        }

        /// The actor descriptor published for an evaluator, if any.
        pub fn actor(&self, eval_id: &str) -> Option<NativeActorInfo> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(eval_id);
            let out = must_raw(OP_EXT_REG_ACTOR, &w.buf);
            rd(&out, "actor", |r| {
                if r.bool()? {
                    Ok(Some(read_actor_info(r)?))
                } else {
                    Ok(None)
                }
            })
        }

        /// Run an actor's setup callback. False when it has none.
        pub fn actor_setup(
            &self,
            eval_id: &str,
            scene_handle: u64,
            entity: &str,
            state: &[u8],
        ) -> NativeExtResult<bool> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(eval_id);
            w.u64(scene_handle);
            w.str(entity);
            w.bytes(state);
            let (rc, out) = rpc_raw(OP_EXT_REG_ACTOR_SETUP, &w.buf);
            finish("actor_setup", rc, out, |r| r.bool())
        }

        pub fn library_info(&self, library_id: &str) -> NativeExtResult<NativeLibraryInfo> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(library_id);
            let (rc, out) = rpc_raw(OP_EXT_REG_LIBRARY_INFO, &w.buf);
            finish("library_info", rc, out, read_library_info)
        }

        /// The packed `BLB1` listing, checked before it is returned.
        pub fn library_listing(&self, library_id: &str) -> NativeExtResult<(Vec<u8>, Vec<LibraryItem>)> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(library_id);
            let (rc, out) = rpc_raw(OP_EXT_REG_LIBRARY_LISTING, &w.buf);
            finish("library_listing", rc, out, |r| {
                let bytes = r.bytes()?;
                let items = read_library_items(r)?;
                Ok((bytes, items))
            })
        }

        pub fn library_apply(
            &self,
            library_id: &str,
            item_id: &str,
            state: &[u8],
        ) -> NativeExtResult<ApplyResult> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(library_id);
            w.str(item_id);
            w.bytes(state);
            let (rc, out) = rpc_raw(OP_EXT_REG_LIBRARY_APPLY, &w.buf);
            finish("library_apply", rc, out, read_apply_result)
        }

        pub fn build_panel(&self, panel_id: &str, slot_bytes: &[u8]) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(panel_id);
            w.bytes(slot_bytes);
            let (rc, out) = rpc_raw(OP_EXT_REG_BUILD_PANEL, &w.buf);
            finish_bytes("build_panel", rc, out)
        }

        pub fn build_overlay(
            &self,
            overlay_id: &str,
            slot_bytes: &[u8],
            frame: f32,
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(overlay_id);
            w.bytes(slot_bytes);
            w.f32(frame);
            let (rc, out) = rpc_raw(OP_EXT_REG_BUILD_OVERLAY, &w.buf);
            finish_bytes("build_overlay", rc, out)
        }

        pub fn overlay_event(
            &self,
            overlay_id: &str,
            slot_bytes: &[u8],
            event_bytes: &[u8],
        ) -> NativeExtResult<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(overlay_id);
            w.bytes(slot_bytes);
            w.bytes(event_bytes);
            let (rc, out) = rpc_raw(OP_EXT_REG_OVERLAY_EVENT, &w.buf);
            finish_bytes("overlay_event", rc, out)
        }

        pub fn slot_id_for_panel(&self, panel_id: &str) -> Option<String> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(panel_id);
            let out = must_raw(OP_EXT_REG_SLOT_ID_FOR_PANEL, &w.buf);
            rd(&out, "slot_id_for_panel", |r| r.opt_str())
        }

        pub fn slot_id_for_overlay(&self, overlay_id: &str) -> Option<String> {
            let mut w = W::new();
            w.u64(self.handle);
            w.str(overlay_id);
            let out = must_raw(OP_EXT_REG_SLOT_ID_FOR_OVERLAY, &w.buf);
            rd(&out, "slot_id_for_overlay", |r| r.opt_str())
        }
    }

    // @@APPEND@@
}

pub mod eval_v3 {
    //! `BEV2` version 3 evaluator output, `BCI1` evaluator inputs and the `BLB1` /
    //! `BLA1` library payloads, in the packed little-endian formats of the v2 extension ABI.

    use super::native_v2::{
        EvalBoneV2, NativeExtResult, finish, read_apply_result, read_eval_bone_v2,
        read_library_items, rd_vec,
    };
    use super::{
        OP_EXT_CHANNEL_HASH, OP_EXT_DECODE_APPLY, OP_EXT_DECODE_EVAL, OP_EXT_DECODE_LIBRARY,
        OP_EXT_ENCODE_INPUTS_EX, must_raw, rd, rpc_raw,
    };
    use crate::wire::{R, W};
    pub use super::native_v2::{
        BA_EXT_ACTOR_HEARS_HIDDEN, BA_EXT_ACTOR_PLACED, BA_EXT_ACTOR_RIG,
    };

    /// `BCI1` flags: 12 little-endian f32 follow the resident hashes (object to world, row-major 3x4).
    pub const BA_INPUTS_PLACED: u32 = 1 << 0;
    /// `LNK1` joint kind (B4): cone/twist limit joint.
    pub const JOINT_CONE: u32 = 3;

    pub const MAGIC_INPUTS_V1: u32 = 0x3149_4342; // "BCI1"
    pub const MAGIC_LIBRARY_V1: u32 = 0x3142_4C42; // "BLB1"
    pub const MAGIC_APPLY_V1: u32 = 0x3141_4C42; // "BLA1"

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EvalDomain {
        Point,
        Corner,
        Face,
        Strand,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalAttribute {
        pub name: String,
        pub domain: EvalDomain,
        pub components: u8,
        pub values: Vec<f32>,
    }

    /// Everything about a mesh that keeps its value while the surface moves.
    /// Dropped faces are already removed.
    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalMeshTopology {
        pub face_sizes: Vec<u8>,
        pub corner_verts: Vec<u32>,
        pub face_slots: Vec<u32>,
        pub uv_layers: Vec<(String, Vec<[f32; 2]>)>,
        /// Corner and face indices kept by the mask, when it dropped any.
        pub kept: Option<(Vec<u32>, Vec<u32>)>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum EvalNormals {
        Point(Vec<[f32; 3]>),
        Corner(Vec<[f32; 3]>),
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SimKind {
        Cloth,
        Strands,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalSim {
        pub kind: SimKind,
        pub self_collide: bool,
        pub substeps: u32,
        pub stiffness: f32,
        pub damping: f32,
        pub gravity: f32,
        pub thickness: f32,
        pub friction: f32,
        pub mass: f32,
        pub pins: String,
        /// Strands to simulate; 0 leaves it to the host.
        pub guides: u32,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalLinkJoint {
        pub kind: u32,
        pub a_kind: u32,
        pub a_index: u32,
        pub b_kind: u32,
        pub b_index: u32,
        pub a_at: [f32; 3],
        pub b_at: [f32; 3],
        pub a_axis: [f32; 3],
        pub b_axis: [f32; 3],
        pub limit: [f32; 2],
        pub compliance: f32,
        pub damping: f32,
        pub a_part: String,
        pub b_part: String,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub enum EvalLinkKind {
        Rod {
            closed: bool,
            collide: u32,
            radius: f32,
            half_width: f32,
            bridge: f32,
            kg_m: f32,
            stretch_n: f32,
            bend: f32,
            bend_flat: f32,
            twist: f32,
            friction: [f32; 2],
            damping: f32,
            layer: i32,
        },
        Body {
            mass: f32,
            com: [f32; 3],
            inertia: [f32; 6],
            collide: u32,
            layer: i32,
            friction: [f32; 2],
            damping: [f32; 2],
            radius: f32,
            kinematic: bool,
        },
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalLink {
        pub substeps: u32,
        pub kind: EvalLinkKind,
        pub joints: Vec<EvalLinkJoint>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalBind {
        pub strand: u32,
        pub target: String,
        pub attr: String,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalCollider {
        pub group: u32,
        pub layer: i32,
        pub friction: f32,
        pub thickness: f32,
        pub depth: f32,
        pub face_groups: Vec<u32>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalSolid {
        pub resolution: u32,
        pub substeps: u32,
        pub young: f32,
        pub poisson: f32,
        pub density: f32,
        pub damping: f32,
        pub friction: f32,
        pub gravity: f32,
        pub core_depth: f32,
        pub pins: String,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalMesh {
        pub name: String,
        pub topology_hash: u64,
        pub flat: bool,
        pub hidden: bool,
        pub collider: bool,
        pub color_rgba: [u8; 4],
        pub roughness: f32,
        pub metallic: f32,
        pub subdiv_viewport: u32,
        pub subdiv_render: u32,
        pub materials: Vec<String>,
        pub positions: Vec<[f32; 3]>,
        pub normals: Option<EvalNormals>,
        pub topology: Option<EvalMeshTopology>,
        pub attributes: Vec<EvalAttribute>,
        pub sim: Option<EvalSim>,
        pub link: Option<EvalLink>,
        pub bind: Option<EvalBind>,
        pub collider_info: Option<EvalCollider>,
        pub solid: Option<EvalSolid>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalCurvesTopology {
        pub offsets: Vec<u32>,
        pub surface_uv: Option<Vec<[f32; 2]>>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct EvalCurves {
        pub name: String,
        pub topology_hash: u64,
        pub hidden: bool,
        pub color_rgba: [u8; 4],
        pub roughness: f32,
        pub material: String,
        pub positions: Vec<[f32; 3]>,
        pub radii: Option<Vec<f32>>,
        pub topology: Option<EvalCurvesTopology>,
        pub attributes: Vec<EvalAttribute>,
        pub sim: Option<EvalSim>,
        pub link: Option<EvalLink>,
    }

    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct EvalOutput {
        pub flags: u16,
        pub eval_ns: u64,
        pub meshes: Vec<EvalMesh>,
        pub curves: Vec<EvalCurves>,
        pub bones: Vec<EvalBoneV2>,
        pub metrics: Vec<(String, f32)>,
        pub export_blob: Vec<u8>,
    }

    fn read_attr(r: &mut R<'_>) -> Result<EvalAttribute, String> {
        let name = r.str()?;
        let dtag = r.u8()?;
        let domain = match dtag {
            0 => EvalDomain::Point,
            1 => EvalDomain::Corner,
            2 => EvalDomain::Face,
            3 => EvalDomain::Strand,
            _ => return Err(format!("unknown ba_data eval attribute domain {dtag}")),
        };
        let components = r.u8()?;
        let values = r.f32s()?;
        Ok(EvalAttribute {
            name,
            domain,
            components,
            values,
        })
    }

    fn read_attrs(r: &mut R<'_>) -> Result<Vec<EvalAttribute>, String> {
        rd_vec(r, 18, read_attr)
    }

    fn read_sim(r: &mut R<'_>) -> Result<Option<EvalSim>, String> {
        let tag = r.u8()?;
        if tag == 0 {
            return Ok(None);
        }
        if tag != 1 {
            return Err(format!("unknown ba_data eval sim tag {tag}"));
        }
        let ktag = r.u8()?;
        let kind = match ktag {
            0 => SimKind::Cloth,
            1 => SimKind::Strands,
            _ => return Err(format!("unknown ba_data sim kind {ktag}")),
        };
        Ok(Some(EvalSim {
            kind,
            self_collide: r.bool()?,
            substeps: r.u32()?,
            stiffness: r.f32()?,
            damping: r.f32()?,
            gravity: r.f32()?,
            thickness: r.f32()?,
            friction: r.f32()?,
            mass: r.f32()?,
            pins: r.str()?,
            guides: r.u32()?,
        }))
    }

    fn read_link_joint(r: &mut R<'_>) -> Result<EvalLinkJoint, String> {
        Ok(EvalLinkJoint {
            kind: r.u32()?,
            a_kind: r.u32()?,
            a_index: r.u32()?,
            b_kind: r.u32()?,
            b_index: r.u32()?,
            a_at: r.f32_3()?,
            b_at: r.f32_3()?,
            a_axis: r.f32_3()?,
            b_axis: r.f32_3()?,
            limit: r.f32_2()?,
            compliance: r.f32()?,
            damping: r.f32()?,
            a_part: r.str()?,
            b_part: r.str()?,
        })
    }

    fn read_link_kind(r: &mut R<'_>) -> Result<EvalLinkKind, String> {
        let tag = r.u8()?;
        match tag {
            0 => Ok(EvalLinkKind::Rod {
                closed: r.bool()?,
                collide: r.u32()?,
                radius: r.f32()?,
                half_width: r.f32()?,
                bridge: r.f32()?,
                kg_m: r.f32()?,
                stretch_n: r.f32()?,
                bend: r.f32()?,
                bend_flat: r.f32()?,
                twist: r.f32()?,
                friction: r.f32_2()?,
                damping: r.f32()?,
                layer: r.i32()?,
            }),
            1 => {
                let mass = r.f32()?;
                let com = r.f32_3()?;
                let mut inertia = [0.0f32; 6];
                for slot in &mut inertia {
                    *slot = r.f32()?;
                }
                Ok(EvalLinkKind::Body {
                    mass,
                    com,
                    inertia,
                    collide: r.u32()?,
                    layer: r.i32()?,
                    friction: r.f32_2()?,
                    damping: r.f32_2()?,
                    radius: r.f32()?,
                    kinematic: r.bool()?,
                })
            }
            _ => Err(format!("unknown ba_data eval link kind {tag}")),
        }
    }

    fn read_link(r: &mut R<'_>) -> Result<Option<EvalLink>, String> {
        let tag = r.u8()?;
        if tag == 0 {
            return Ok(None);
        }
        if tag != 1 {
            return Err(format!("unknown ba_data eval link tag {tag}"));
        }
        let substeps = r.u32()?;
        let kind = read_link_kind(r)?;
        let joints = rd_vec(r, 76, read_link_joint)?;
        Ok(Some(EvalLink {
            substeps,
            kind,
            joints,
        }))
    }

    fn read_bind(r: &mut R<'_>) -> Result<Option<EvalBind>, String> {
        let tag = r.u8()?;
        if tag == 0 {
            return Ok(None);
        }
        if tag != 1 {
            return Err(format!("unknown ba_data eval bind tag {tag}"));
        }
        Ok(Some(EvalBind {
            strand: r.u32()?,
            target: r.str()?,
            attr: r.str()?,
        }))
    }

    fn read_collider(r: &mut R<'_>) -> Result<Option<EvalCollider>, String> {
        let tag = r.u8()?;
        if tag == 0 {
            return Ok(None);
        }
        if tag != 1 {
            return Err(format!("unknown ba_data eval collider tag {tag}"));
        }
        Ok(Some(EvalCollider {
            group: r.u32()?,
            layer: r.i32()?,
            friction: r.f32()?,
            thickness: r.f32()?,
            depth: r.f32()?,
            face_groups: r.u32s()?,
        }))
    }

    fn read_solid(r: &mut R<'_>) -> Result<Option<EvalSolid>, String> {
        let tag = r.u8()?;
        if tag == 0 {
            return Ok(None);
        }
        if tag != 1 {
            return Err(format!("unknown ba_data eval solid tag {tag}"));
        }
        Ok(Some(EvalSolid {
            resolution: r.u32()?,
            substeps: r.u32()?,
            young: r.f32()?,
            poisson: r.f32()?,
            density: r.f32()?,
            damping: r.f32()?,
            friction: r.f32()?,
            gravity: r.f32()?,
            core_depth: r.f32()?,
            pins: r.str()?,
        }))
    }

    fn read_mesh_topology(r: &mut R<'_>) -> Result<EvalMeshTopology, String> {
        let face_sizes = r.bytes()?;
        let corner_verts = r.u32s()?;
        let face_slots = r.u32s()?;
        let uv_layers = rd_vec(r, 16, |r| Ok((r.str()?, r.f32_2s()?)))?;
        let kept = if r.bool()? {
            Some((r.u32s()?, r.u32s()?))
        } else {
            None
        };
        Ok(EvalMeshTopology {
            face_sizes,
            corner_verts,
            face_slots,
            uv_layers,
            kept,
        })
    }

    fn read_eval_mesh(r: &mut R<'_>) -> Result<EvalMesh, String> {
        let name = r.str()?;
        let topology_hash = r.u64()?;
        let flat = r.bool()?;
        let hidden = r.bool()?;
        let collider = r.bool()?;
        let color_rgba = r.b4()?;
        let roughness = r.f32()?;
        let metallic = r.f32()?;
        let subdiv_viewport = r.u32()?;
        let subdiv_render = r.u32()?;
        let materials = r.strs()?;
        let positions = r.f32_3s()?;
        let ntag = r.u8()?;
        let normals = match ntag {
            0 => Some(EvalNormals::Point(r.f32_3s()?)),
            1 => Some(EvalNormals::Corner(r.f32_3s()?)),
            2 => None,
            _ => return Err(format!("unknown ba_data eval normals tag {ntag}")),
        };
        let topology = if r.bool()? {
            Some(read_mesh_topology(r)?)
        } else {
            None
        };
        let attributes = read_attrs(r)?;
        let sim = read_sim(r)?;
        let link = read_link(r)?;
        let bind = read_bind(r)?;
        let collider_info = read_collider(r)?;
        let solid = read_solid(r)?;
        Ok(EvalMesh {
            name,
            topology_hash,
            flat,
            hidden,
            collider,
            color_rgba,
            roughness,
            metallic,
            subdiv_viewport,
            subdiv_render,
            materials,
            positions,
            normals,
            topology,
            attributes,
            sim,
            link,
            bind,
            collider_info,
            solid,
        })
    }

    fn read_eval_curves(r: &mut R<'_>) -> Result<EvalCurves, String> {
        let name = r.str()?;
        let topology_hash = r.u64()?;
        let hidden = r.bool()?;
        let color_rgba = r.b4()?;
        let roughness = r.f32()?;
        let material = r.str()?;
        let positions = r.f32_3s()?;
        let radii = if r.bool()? {
            Some(r.f32s()?)
        } else {
            None
        };
        let topology = if r.bool()? {
            let offsets = r.u32s()?;
            let surface_uv = if r.bool()? {
                Some(r.f32_2s()?)
            } else {
                None
            };
            Some(EvalCurvesTopology {
                offsets,
                surface_uv,
            })
        } else {
            None
        };
        let attributes = read_attrs(r)?;
        let sim = read_sim(r)?;
        let link = read_link(r)?;
        Ok(EvalCurves {
            name,
            topology_hash,
            hidden,
            color_rgba,
            roughness,
            material,
            positions,
            radii,
            topology,
            attributes,
            sim,
            link,
        })
    }

    fn read_eval_output(r: &mut R<'_>) -> Result<EvalOutput, String> {
        let flags = r.u16()?;
        let eval_ns = r.u64()?;
        let meshes = rd_vec(r, 16, read_eval_mesh)?;
        let curves = rd_vec(r, 16, read_eval_curves)?;
        let bones = rd_vec(r, 24, read_eval_bone_v2)?;
        let metrics = rd_vec(r, 12, |r| Ok((r.str()?, r.f32()?)))?;
        let export_blob = r.bytes()?;
        Ok(EvalOutput {
            flags,
            eval_ns,
            meshes,
            curves,
            bones,
            metrics,
            export_blob,
        })
    }

    /// Decode evaluator output of either supported version into the version 3 shape.
    pub fn decode_eval(bytes: &[u8]) -> NativeExtResult<EvalOutput> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_EVAL, &w.buf);
        finish("decode_eval", rc, out, read_eval_output)
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    #[repr(u32)]
    pub enum ChannelKind {
        Float = 0,
        Vec3 = 1,
        Quat = 2,
        Int = 3,
        Clip = 4,
    }

    impl ChannelKind {
        pub fn from_code(code: u32) -> Option<Self> {
            Some(match code {
                0 => Self::Float,
                1 => Self::Vec3,
                2 => Self::Quat,
                3 => Self::Int,
                4 => Self::Clip,
                _ => return None,
            })
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ChannelValue {
        pub name_hash: u64,
        pub kind: ChannelKind,
        pub v: [f32; 4],
        pub id: u32,
        pub previous_id: u32,
    }

    /// FNV-1a 64, the channel name key in `BCI1`.
    pub fn channel_hash(name: &str) -> u64 {
        let mut w = W::new();
        w.str(name);
        let out = must_raw(OP_EXT_CHANNEL_HASH, &w.buf);
        rd(&out, "channel_hash", |r| r.u64())
    }

    pub fn encode_inputs(
        frame: f32,
        fps: f32,
        channels: &[ChannelValue],
        resident: &[u64],
    ) -> Vec<u8> {
        encode_inputs_ex(frame, fps, channels, resident, None)
    }

    /// Encode `BCI1` inputs; when `world` is given the object-to-world row-major 3x4
    /// follows the resident hashes and `BA_INPUTS_PLACED` is set in the flags.
    pub fn encode_inputs_ex(
        frame: f32,
        fps: f32,
        channels: &[ChannelValue],
        resident: &[u64],
        world: Option<[f32; 12]>,
    ) -> Vec<u8> {
        let mut w = W::new();
        w.f32(frame);
        w.f32(fps);
        w.u64(channels.len() as u64);
        for c in channels {
            w.u64(c.name_hash);
            w.u32(c.kind as u32);
            w.f32_4(c.v);
            w.u32(c.id);
            w.u32(c.previous_id);
        }
        w.u64s(resident);
        match world {
            Some(ws) => {
                w.bool(true);
                for v in ws {
                    w.f32(v);
                }
            }
            None => w.bool(false),
        }
        must_raw(OP_EXT_ENCODE_INPUTS_EX, &w.buf)
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct LibraryItem {
        pub id: String,
        pub label: String,
        pub category: String,
        pub tags: Vec<String>,
        /// 0 none, 1 PNG, 2 RGBA8.
        pub thumb_format: u32,
        pub thumb_size: [u32; 2],
        pub thumb: Vec<u8>,
    }

    pub fn decode_library(bytes: &[u8]) -> NativeExtResult<Vec<LibraryItem>> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_LIBRARY, &w.buf);
        finish("decode_library", rc, out, read_library_items)
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct ApplyChannel {
        pub name: String,
        pub kind: ChannelKind,
        pub v: [f32; 4],
        pub id: u32,
    }

    #[derive(Debug, Clone, PartialEq, Default)]
    pub struct ApplyResult {
        pub state: Option<Vec<u8>>,
        pub channels: Vec<ApplyChannel>,
    }

    pub fn decode_apply(bytes: &[u8]) -> NativeExtResult<ApplyResult> {
        let mut w = W::new();
        w.bytes(bytes);
        let (rc, out) = rpc_raw(OP_EXT_DECODE_APPLY, &w.buf);
        finish("decode_apply", rc, out, read_apply_result)
    }

}