//! Thin ABI to the pure-Blood command specification and validation plane.
//!
//! Rust holds no schema tables and no validator: admission, parameter coercion and result
//! validation are delegated to the supervisor through `ba_core::engine_abi::cp_hook`.
//! When no hook is installed (standalone Rust unit tests) the helpers are clean no-ops so
//! handlers can still be exercised directly.

use ba_core::engine_abi::cp_hook::{
    self, CP_SPEC_ADMIT, CP_SPEC_ADMIT_DESCRIBABLE, CP_SPEC_CHECK_RESULT,
    CP_SPEC_VALIDATE_BMESH_OP, CP_SPEC_VALIDATE_SCHEMA, CP_SPEC_WRITES_SCENE,
};
use serde_json::{Value, json};

/// Render engine id of a factory-settings scene.
pub const RESET_ENGINE: &str = "BLENDER_EEVEE";

/// Render resolution percentage of a factory-settings scene.
const RESET_PERCENTAGE: i32 = 100;

/// One `session.reset`, with the documented defaults applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResetSpec {
    /// Render width in pixels.
    pub width: i32,
    /// Render height in pixels.
    pub height: i32,
    /// EEVEE `taa_render_samples`.
    pub samples: i32,
    /// Scene frame rate.
    pub fps: i32,
    /// Also delete this session's snapshots.
    pub clear_snapshots: bool,
}

impl Default for ResetSpec {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            samples: 16,
            fps: 24,
            clear_snapshots: false,
        }
    }
}

impl ResetSpec {
    /// Read validated, coerced `session.reset` params.
    pub fn from_params(params: &Value) -> Self {
        let defaults = Self::default();
        let int = |key: &str, default: i32| {
            params
                .get(key)
                .and_then(Value::as_i64)
                .map_or(default, |n| n as i32)
        };
        Self {
            width: int("width", defaults.width),
            height: int("height", defaults.height),
            samples: int("samples", defaults.samples),
            fps: int("fps", defaults.fps),
            clear_snapshots: params
                .get("clear_snapshots")
                .and_then(Value::as_bool)
                .unwrap_or(defaults.clear_snapshots),
        }
    }

    /// The daemon's reply for a successful reset.
    pub fn result(&self) -> Value {
        json!({
            "object_count": 0,
            "engine": RESET_ENGINE,
            "resolution": [self.width, self.height, RESET_PERCENTAGE],
            "fps": self.fps,
        })
    }
}

/// Top-level keys the daemon removes from a command's params before dispatch.
pub const JOB_OPTION_KEYS: &[&str] = &["background", "job_name"];

/// Commands whose result says where its time went.
pub const PHASE_COMMANDS: &[&str] = &[
    "spatial.clearance",
    "render.frame",
    "render.contact_sheet",
    "render.sequence",
];

/// Commands whose default result is compact and that take `detail`.
const DETAIL_COMMANDS: &[&str] = &["render.contact_sheet", "render.sequence", "scene.inspect"];

/// Whether the command has a compact default result and takes `detail`.
pub fn accepts_detail(cmd: &str) -> bool {
    DETAIL_COMMANDS.contains(&cmd)
}

/// Zero-data handle to the command specification plane.
#[derive(Debug, Default, Clone, Copy)]
pub struct SpecRegistry;

impl SpecRegistry {
    /// Construct the handle. The specification data lives in Blood.
    pub fn load_all() -> Self {
        Self
    }

    /// Fast single-command existence lookup through the hook.
    pub fn find_command(cmd: &str) -> Option<()> {
        match admit_via_hook(cmd, &json!({})) {
            Some(AdmitResult::Unknown) => None,
            Some(_) => Some(()),
            // Without a hook there is no local table to consult.
            None => Some(()),
        }
    }
}

/// Result of admitting a command request through the specification hook.
#[derive(Debug, Clone)]
pub enum AdmitResult {
    /// The command does not exist in the specification plane.
    Unknown,
    /// Admitted with coerced params and the command's scene-write/plane metadata.
    Admitted {
        writes_scene: bool,
        mutating: bool,
        plane: u8,
        params: Value,
    },
    /// Rejected with the exact validation message, hint and details.
    Invalid {
        message: String,
        hint: String,
        details: Value,
    },
}

/// Result of looking up and validating one bmesh op schema.
#[derive(Debug, Clone)]
pub enum BmeshOpResult {
    /// Unknown op with the available op names.
    Unknown { available: Vec<String> },
    /// Known op with its schema and validation errors.
    Known { schema: Value, errors: Vec<String> },
}

fn push_lp(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn push_lp_str(out: &mut Vec<u8>, text: &str) {
    push_lp(out, text.as_bytes());
}

fn read_lp<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let head = bytes.get(*pos..pos.checked_add(4)?)?;
    let len = u32::from_le_bytes(head.try_into().ok()?) as usize;
    let start = pos.checked_add(4)?;
    let end = start.checked_add(len)?;
    let data = bytes.get(start..end)?;
    *pos = end;
    Some(data)
}

fn decode_bsl(bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let Some(count) = bytes
        .get(0..4)
        .and_then(|h| h.try_into().ok())
        .map(u32::from_le_bytes)
    else {
        return out;
    };
    let mut pos = 4usize;
    for _ in 0..count {
        let Some(item) = read_lp(bytes, &mut pos) else {
            break;
        };
        out.push(String::from_utf8_lossy(item).into_owned());
    }
    out
}

fn encode_json(value: &Value) -> Vec<u8> {
    serde_json::to_vec(value).unwrap_or_else(|_| b"null".to_vec())
}

fn out_text(out: &[u8]) -> String {
    String::from_utf8_lossy(out).into_owned()
}

fn call(op: u32, input: &[u8]) -> Option<(i32, Vec<u8>)> {
    #[cfg(any(test, feature = "test-hooks"))]
    crate::test_cp_hook::ensure();
    if !cp_hook::is_installed() {
        return None;
    }
    cp_hook::call(op, input)
}

/// Admit `cmd` with `params` through `CP_SPEC_ADMIT`; `None` when no hook is installed.
pub fn admit_via_hook(cmd: &str, params: &Value) -> Option<AdmitResult> {
    admit_with_op(CP_SPEC_ADMIT, cmd, params)
}

/// Validate `cmd` (wire command or describable script function such as `cloth.solve`)
/// against its published spec through `CP_SPEC_ADMIT_DESCRIBABLE`.
pub fn admit_describable_via_hook(cmd: &str, params: &Value) -> Option<AdmitResult> {
    admit_with_op(CP_SPEC_ADMIT_DESCRIBABLE, cmd, params)
}

fn admit_with_op(op: u32, cmd: &str, params: &Value) -> Option<AdmitResult> {
    let mut input = Vec::new();
    push_lp_str(&mut input, cmd);
    push_lp(&mut input, &encode_json(params));
    let (rc, out) = call(op, &input)?;
    if rc != 0 {
        return Some(AdmitResult::Invalid {
            message: out_text(&out),
            hint: String::new(),
            details: Value::Null,
        });
    }
    let (&tag, rest) = out.split_first()?;
    match tag {
        0 => Some(AdmitResult::Unknown),
        1 => {
            let writes_scene = *rest.first()? != 0;
            let mutating = *rest.get(1)? != 0;
            let plane = *rest.get(2)?;
            let mut pos = 3usize;
            let coerced = read_lp(rest, &mut pos)?;
            let params = serde_json::from_slice::<Value>(coerced).ok()?;
            Some(AdmitResult::Admitted {
                writes_scene,
                mutating,
                plane,
                params,
            })
        }
        2 => {
            let mut pos = 0usize;
            let message = read_lp(rest, &mut pos).map(out_text)?;
            let hint = read_lp(rest, &mut pos)
                .map(out_text)
                .unwrap_or_default();
            let details = read_lp(rest, &mut pos)
                .and_then(|b| serde_json::from_slice::<Value>(b).ok())
                .unwrap_or(Value::Null);
            Some(AdmitResult::Invalid {
                message,
                hint,
                details,
            })
        }
        _ => Some(AdmitResult::Invalid {
            message: "malformed specification admission reply".to_owned(),
            hint: String::new(),
            details: Value::Null,
        }),
    }
}

/// Validate `value` against JSON Schema `schema` through `CP_SPEC_VALIDATE_SCHEMA`.
/// Returns an empty vector when no hook is installed.
pub fn validate_params(value: &Value, schema: &Value) -> Vec<String> {
    let mut input = Vec::new();
    push_lp(&mut input, &encode_json(value));
    push_lp(&mut input, &encode_json(schema));
    let Some((rc, out)) = call(CP_SPEC_VALIDATE_SCHEMA, &input) else {
        return Vec::new();
    };
    if rc != 0 {
        return vec![out_text(&out)];
    }
    decode_bsl(&out)
}

/// Check existence and validate one bmesh op through `CP_SPEC_VALIDATE_BMESH_OP`.
pub fn validate_bmesh_op_via_hook(name: &str, op: &Value) -> Option<BmeshOpResult> {
    let mut input = Vec::new();
    push_lp_str(&mut input, name);
    push_lp(&mut input, &encode_json(op));
    let (rc, out) = call(CP_SPEC_VALIDATE_BMESH_OP, &input)?;
    if rc != 0 {
        return Some(BmeshOpResult::Known {
            schema: json!({}),
            errors: vec![out_text(&out)],
        });
    }
    let (&tag, rest) = out.split_first()?;
    match tag {
        0 => Some(BmeshOpResult::Unknown {
            available: decode_bsl(rest),
        }),
        1 => {
            let mut pos = 0usize;
            let schema_bytes = read_lp(rest, &mut pos)?;
            let schema = serde_json::from_slice::<Value>(schema_bytes).unwrap_or_else(|_| json!({}));
            let errors = decode_bsl(&rest[pos..]);
            Some(BmeshOpResult::Known { schema, errors })
        }
        _ => None,
    }
}

/// Check existence and validate one bmesh op; no-op fallback when no hook is installed.
pub fn validate_bmesh_op(name: &str, op: &Value) -> BmeshOpResult {
    validate_bmesh_op_via_hook(name, op).unwrap_or(BmeshOpResult::Known {
        schema: json!({}),
        errors: Vec::new(),
    })
}

/// Whether a call writes the scene, through `CP_SPEC_WRITES_SCENE`; `None` without a hook.
pub fn writes_scene_via_hook(cmd: &str, params: &Value) -> Option<bool> {
    let mut input = Vec::new();
    push_lp_str(&mut input, cmd);
    push_lp(&mut input, &encode_json(params));
    let (rc, out) = call(CP_SPEC_WRITES_SCENE, &input)?;
    if rc != 0 {
        return Some(false);
    }
    Some(out.first().is_some_and(|&b| b != 0))
}

/// Whether a call writes the scene; `false` when no hook is installed.
pub fn writes_scene(cmd: &str, params: &Value) -> bool {
    writes_scene_via_hook(cmd, params).unwrap_or(false)
}

/// Validate a command result against its result schema through `CP_SPEC_CHECK_RESULT`.
pub fn check_result_via_hook(cmd: &str, result: &Value) -> Option<Vec<String>> {
    let mut input = Vec::new();
    push_lp_str(&mut input, cmd);
    push_lp(&mut input, &encode_json(result));
    let (rc, out) = call(CP_SPEC_CHECK_RESULT, &input)?;
    if rc != 0 {
        return Some(vec![out_text(&out)]);
    }
    Some(decode_bsl(&out))
}

/// Validate a command result; empty when no hook is installed.
pub fn check_result(cmd: &str, result: &Value) -> Vec<String> {
    check_result_via_hook(cmd, result).unwrap_or_default()
}

