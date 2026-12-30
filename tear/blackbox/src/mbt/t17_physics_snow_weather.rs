//! T17 MBT models (M-BB-17-1): synthetic BSNOW002 cache/load/import/bake state machine
//! (GPU-free, id `bb_t17_physics_snow_weather`) and a GPU-gated snow solve
//! lifecycle (`bb_t17_snow_gpu_solve`).
//!
//! Planted fault `t17_snow_stale_frame_on_reopen`: cached frames are rewritten
//! with a stale/neighbouring frame's geometry before load/bake, and the GPU
//! model copies frame 1 over frame 0 after solving. The reference model detects
//! the divergence through real command outputs/file headers.

#![allow(clippy::needless_range_loop)]

use ba_tear_bb::{
    AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, SandboxOpts, gpu_enabled, test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::sync::Mutex;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "t17_snow_stale_frame_on_reopen";
const SESSION: &str = "t17mbt";

const PAD_BYTE: u8 = 0xa5;

fn put_u16(out: &mut [u8], off: usize, value: u16) {
    out[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut [u8], off: usize, value: u32) {
    out[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(out: &mut [u8], off: usize, value: f32) {
    put_u32(out, off, value.to_bits());
}

fn put_u64(out: &mut [u8], off: usize, value: u64) {
    out[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) as u16) << 15;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7fffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7bff;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        let shift = 14 - e;
        if shift > 24 {
            return sign;
        }
        let m = mantissa | 0x800000;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    let mut h_exp = e as u16;
    let mut h_mant = (mantissa >> 13) as u16;
    let rem = mantissa & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7bff;
            }
        }
    }
    sign | (h_exp << 10) | h_mant
}

/// Encode a tiny flat quad BSNOW002 inline frame at height `z` with optional
/// stain section.
fn frame_bytes(frame: u32, z: f32, stain: bool) -> Vec<u8> {
    let _positions = [
        [-1.0f32, -1.0, z],
        [1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, 1.0, z],
    ];
    let indices = [0u32, 1, 2, 0, 2, 3];
    let v = 4usize;
    let idx = 6usize;
    let chunk_count = 1usize;
    let positions_len = 24 + v * 6;
    let normals_len = v * 4;
    let surface_len = v * 4;
    let velocities_len = v * 6;
    let indices_len = 4 + idx * 2;
    let align16 = |value: usize| (value + 15) & !15;
    let normals_off = align16(128 + positions_len);
    let surface_off = align16(normals_off + normals_len);
    let velocities_off = align16(surface_off + surface_len);
    let indices_off = align16(velocities_off + velocities_len);
    let air_off = align16(indices_off + indices_len);
    let stain_off = align16(air_off);
    let total_len = if stain { stain_off + v * 4 } else { air_off };
    let mut bytes = vec![PAD_BYTE; total_len];

    // Positions chunk: box = min [-1,-1,z], max [1,1,z]; quantized x/y.
    put_f32(&mut bytes, 128, -1.0);
    put_f32(&mut bytes, 132, -1.0);
    put_f32(&mut bytes, 136, z);
    put_f32(&mut bytes, 140, 1.0);
    put_f32(&mut bytes, 144, 1.0);
    put_f32(&mut bytes, 148, z);
    let xs = [-1.0f32, 1.0, 1.0, -1.0];
    let ys = [-1.0f32, -1.0, 1.0, 1.0];
    for i in 0..v {
        let qx = ((xs[i] + 1.0) * 0.5 * 65535.0).round().clamp(0.0, 65535.0) as u16;
        let qy = ((ys[i] + 1.0) * 0.5 * 65535.0).round().clamp(0.0, 65535.0) as u16;
        put_u16(&mut bytes, 152 + i * 6, qx);
        put_u16(&mut bytes, 152 + i * 6 + 2, qy);
        put_u16(&mut bytes, 152 + i * 6 + 4, 0);
    }
    // Normals [0,0,1] -> oct (0,0); surface values; zero velocities.
    for i in 0..v {
        put_u16(&mut bytes, normals_off + i * 4, 0);
        put_u16(&mut bytes, normals_off + i * 4 + 2, 0);
        bytes[surface_off + i * 4] = 51;
        bytes[surface_off + i * 4 + 1] = 26;
        bytes[surface_off + i * 4 + 2] = 13;
        bytes[surface_off + i * 4 + 3] = 230;
        for axis in 0..3 {
            put_u16(
                &mut bytes,
                velocities_off + i * 6 + axis * 2,
                f32_to_f16(0.0),
            );
        }
    }
    // Packed indices: base 0 + u16 relative values.
    put_u32(&mut bytes, indices_off, 0);
    for (i, value) in indices.iter().enumerate() {
        put_u16(&mut bytes, indices_off + 4 + i * 2, *value as u16);
    }
    if stain {
        for i in 0..v {
            let base = stain_off + i * 4;
            bytes[base] = 204;
            bytes[base + 1] = 51;
            bytes[base + 2] = 26;
            bytes[base + 3] = 153;
        }
    }
    let mut flags = 1u32;
    if stain {
        flags |= 2;
    }
    bytes[..8].copy_from_slice(b"BSNOW001");
    put_u32(&mut bytes, 8, 1);
    put_u32(&mut bytes, 12, flags);
    put_u32(&mut bytes, 16, frame);
    put_u32(&mut bytes, 20, v as u32);
    put_u32(&mut bytes, 24, idx as u32);
    put_u32(&mut bytes, 28, 0);
    put_u32(&mut bytes, 32, chunk_count as u32);
    put_u32(&mut bytes, 36, frame);
    put_f32(&mut bytes, 40, -1.0);
    put_f32(&mut bytes, 44, -1.0);
    put_f32(&mut bytes, 48, z);
    put_f32(&mut bytes, 52, 1.0);
    put_f32(&mut bytes, 56, 1.0);
    put_f32(&mut bytes, 60, z);
    put_u64(&mut bytes, 64, 128);
    put_u64(&mut bytes, 72, normals_off as u64);
    put_u64(&mut bytes, 80, surface_off as u64);
    put_u64(&mut bytes, 88, velocities_off as u64);
    put_u64(&mut bytes, 96, indices_off as u64);
    put_u64(&mut bytes, 104, air_off as u64);
    let digest = blake3::hash(&bytes[128..]);
    bytes[112..128].copy_from_slice(&digest.as_bytes()[..16]);

    let payload_len = bytes.len() - 128;
    let mut out = Vec::with_capacity(160 + 12 + payload_len);
    out.extend_from_slice(b"BSNOW002");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&frame.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&bytes[..128]);
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&bytes[128..]);
    out
}

#[derive(Clone, Debug, Default)]
enum Actual {
    #[default]
    None,
    Ok(Value),
    Err {
        code: Option<String>,
        summary: String,
    },
}

fn write_frame(cache: &std::path::Path, frame: u32, level: u32, stain: bool) {
    fs::create_dir_all(cache).unwrap();
    let z = level as f32 * 0.1;
    let path = cache.join(format!("snow_{frame:06}.bsnow"));
    fs::write(path, frame_bytes(frame, z, stain)).unwrap();
}

fn approx(value: &Value, want: f32, tol: f32) -> bool {
    value
        .as_f64()
        .is_some_and(|v| ((v as f32) - want).abs() <= tol)
}

// ---------------------------------------------------------------------------
// GPU-free BSNOW002 cache model: bb_t17_physics_snow_weather
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct FrameModel {
    level: u32,
    stain: bool,
    corrupt: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(tag = "kind")]
enum Expect {
    #[default]
    None,
    Ok,
    LoadOk {
        frame: u32,
        level: u32,
        has_stain: bool,
    },
    BakeOk {
        level: u32,
    },
    ImportOk {
        frames: usize,
    },
    Error {
        code: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct ModelState {
    frames: BTreeMap<u32, FrameModel>,
    last_expect: Expect,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Write { frame: u32, level: u32, stain: bool },
    Load { frame: u32 },
    Bake { frame: u32 },
    Corrupt { frame: u32 },
    Delete { frame: u32 },
    Import,
}

struct ValidationApp {
    daemon: Daemon,
    sb: Sandbox,
    last: Mutex<Actual>,
}

struct ValidationModel;

fn cache_dir(app: &ValidationApp) -> std::path::PathBuf {
    app.sb.path("mbt_cache")
}

fn exec_cli(app: &ValidationApp, cmd: &str, params: &Value) -> Result<(), Failure> {
    let out = app
        .sb
        .ba_json(SESSION, cmd, params)
        .map_err(|e| Failure::assert("M-BB-17-1@cli", format!("spawn ba {cmd}: {e}")))?;
    let actual = if out.success() {
        match out.result() {
            Ok(value) => Actual::Ok(value),
            Err(e) => {
                return Err(Failure::assert(
                    "M-BB-17-1@json",
                    format!("{cmd}: invalid JSON result: {e}"),
                ));
            }
        }
    } else {
        Actual::Err {
            code: out.err_code(),
            summary: out.summary(),
        }
    };
    *app.last.lock().unwrap_or_else(|e| e.into_inner()) = actual;
    Ok(())
}

fn set_actual(app: &ValidationApp, actual: Actual) {
    *app.last.lock().unwrap_or_else(|e| e.into_inner()) = actual;
}

impl AppTest for ValidationModel {
    type App = ValidationApp;
    type Action = Op;
    type Reply = Value;
    type State = ModelState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t17_physics_snow_weather".into(),
            description: Some(
                "M-BB-17-1: GPU-free BSNOW002 cache write/load/bake/import state machine with corruption and planted stale-frame fault".into(),
            ),
            max_steps: Some(12),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t17-mbt-val")
            .map_err(|e| Failure::assert("M-BB-17-1@open", format!("sandbox: {e}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(SESSION).gpu(false))
            .map_err(|e| Failure::assert("M-BB-17-1@open", format!("daemon: {e}")))?;
        Ok(ValidationApp {
            daemon,
            sb,
            last: Mutex::new(Actual::None),
        })
    }

    fn choices(&self, _app: &Self::App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        vec![
            Choice::generated(
                "Write",
                g::object([
                    ("op", g::constant("Write")),
                    ("frame", g::int(1, 3)),
                    ("level", g::int(1, 6)),
                    ("stain", g::boolean()),
                ]),
            )
            .weight(8),
            Choice::generated(
                "Load",
                g::object([
                    ("op", g::constant("Load")),
                    ("frame", g::int(1, 3)),
                ]),
            )
            .weight(6),
            Choice::generated(
                "Bake",
                g::object([
                    ("op", g::constant("Bake")),
                    ("frame", g::int(1, 3)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "Corrupt",
                g::object([
                    ("op", g::constant("Corrupt")),
                    ("frame", g::int(1, 3)),
                ]),
            )
            .weight(2),
            Choice::generated(
                "Delete",
                g::object([
                    ("op", g::constant("Delete")),
                    ("frame", g::int(1, 3)),
                ]),
            )
            .weight(2),
            Choice::exact(Op::Import).weight(2),
        ]
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let cache = cache_dir(app);
        match action {
            Op::Write { frame, level, stain } => {
                write_frame(&cache, frame, level, stain);
                ctx.state.frames.insert(
                    frame,
                    FrameModel {
                        level,
                        stain,
                        corrupt: false,
                    },
                );
                ctx.state.last_expect = Expect::Ok;
                set_actual(app, Actual::Ok(json!({"written": frame})));
                Ok(json!({"written": frame}))
            }
            Op::Corrupt { frame } => {
                if let Some(model) = ctx.state.frames.get_mut(&frame) {
                    model.corrupt = true;
                    let path = cache.join(format!("snow_{frame:06}.bsnow"));
                    let _ = fs::write(path, b"BSNOW002not-a-valid-frame");
                }
                ctx.state.last_expect = Expect::Ok;
                set_actual(app, Actual::Ok(json!({"corrupted": frame})));
                Ok(json!({"corrupted": frame}))
            }
            Op::Delete { frame } => {
                ctx.state.frames.remove(&frame);
                let path = cache.join(format!("snow_{frame:06}.bsnow"));
                let _ = fs::remove_file(path);
                ctx.state.last_expect = Expect::Ok;
                set_actual(app, Actual::Ok(json!({"deleted": frame})));
                Ok(json!({"deleted": frame}))
            }
            Op::Load { frame } => {
                let expectation = match ctx.state.frames.get(&frame) {
                    None => Expect::Error {
                        code: "NOT_FOUND".into(),
                    },
                    Some(m) if m.corrupt => Expect::Error {
                        code: "INTERNAL_ERROR".into(),
                    },
                    Some(m) => Expect::LoadOk {
                        frame,
                        level: m.level,
                        has_stain: m.stain,
                    },
                };
                if ctx.bug(BUG)
                    && let Some(m) = ctx.state.frames.get(&frame)
                    && !m.corrupt
                {
                    let stale = (1..=6).find(|l| *l != m.level).unwrap_or(m.level.wrapping_add(1));
                    write_frame(&cache, frame, stale, m.stain);
                }
                exec_cli(
                    app,
                    "snow.solve",
                    &json!({
                        "action": "load_sequence_frame",
                        "output_dir": cache.to_string_lossy(),
                        "frame": frame,
                        "object": "SnowLoad",
                    }),
                )?;
                ctx.state.last_expect = expectation;
                Ok(json!({"loaded": frame}))
            }
            Op::Bake { frame } => {
                let expectation = match ctx.state.frames.get(&frame) {
                    None => Expect::Error {
                        code: "NOT_FOUND".into(),
                    },
                    Some(m) if m.corrupt => Expect::Error {
                        code: "INTERNAL_ERROR".into(),
                    },
                    Some(m) => Expect::BakeOk { level: m.level },
                };
                if ctx.bug(BUG)
                    && let Some(m) = ctx.state.frames.get(&frame)
                    && !m.corrupt
                {
                    let stale = (1..=6).find(|l| *l != m.level).unwrap_or(m.level.wrapping_add(1));
                    write_frame(&cache, frame, stale, m.stain);
                }
                let maps = app.sb.path(format!("mbt_maps_{frame}"));
                exec_cli(
                    app,
                    "bake.snow",
                    &json!({
                        "cache_dir": cache.to_string_lossy(),
                        "output_dir": maps.to_string_lossy(),
                        "frame": frame,
                        "initial_frame": frame,
                        "maps": ["height"],
                        "format": "exr32",
                        "width": 4,
                        "height": 4,
                        "region_min": [-1.0, -1.0, 0.0],
                        "region_max": [1.0, 1.0, 2.0],
                        "margin_px": 0,
                    }),
                )?;
                ctx.state.last_expect = expectation;
                Ok(json!({"baked": frame}))
            }
            Op::Import => {
                let expectation = if ctx.state.frames.is_empty() {
                    Expect::Error {
                        code: "VALIDATION_ERROR".into(),
                    }
                } else if ctx.state.frames.values().any(|m| m.corrupt) {
                    Expect::Error {
                        code: "INTERNAL_ERROR".into(),
                    }
                } else {
                    Expect::ImportOk {
                        frames: ctx.state.frames.len(),
                    }
                };
                exec_cli(
                    app,
                    "snow.solve",
                    &json!({
                        "action": "import_sequence",
                        "output_dir": cache.to_string_lossy(),
                        "output_object": "Take",
                    }),
                )?;
                ctx.state.last_expect = expectation;
                Ok(json!({"imported": true}))
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let actual = app
            .last
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        match &ctx.state.last_expect {
            Expect::None => Ok(()),
            Expect::Ok => match actual {
                Actual::Ok(_) => Ok(()),
                other => Err(Failure::assert(
                    "M-BB-17-1@ok",
                    format!("expected ok, observed {other:?}"),
                )),
            },
            Expect::Error { code } => match actual {
                Actual::Err {
                    code: Some(got),
                    summary,
                    ..
                } if &got == code => {
                    if summary.trim().is_empty() {
                        Err(Failure::assert("M-BB-17-1@err", "empty error summary"))
                    } else {
                        Ok(())
                    }
                }
                other => Err(Failure::assert(
                    "M-BB-17-1@error",
                    format!("expected {code}, observed {other:?}"),
                )),
            },
            Expect::LoadOk {
                frame,
                level,
                has_stain,
            } => {
                let Actual::Ok(value) = actual.clone() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@load",
                        format!("load frame {frame} expected ok, got {actual:?}"),
                    ));
                };
                if value["frame"] != json!(frame) {
                    return Err(Failure::assert(
                        "M-BB-17-1@load.frame",
                        format!("expected frame {frame}, got {}", value["frame"]),
                    ));
                }
                if value["vertices"] != json!(4) || value["triangles"] != json!(2) {
                    return Err(Failure::assert(
                        "M-BB-17-1@load.topology",
                        format!("vertices/triangles mismatch: {value}"),
                    ));
                }
                let z = *level as f32 * 0.1;
                let bounds = value
                    .get("bounds")
                    .and_then(Value::as_array)
                    .ok_or_else(|| Failure::assert("M-BB-17-1@load.bounds", format!("missing bounds: {value}")))?;
                if bounds.len() != 2
                    || !approx(&bounds[0][2], z, 0.002)
                    || !approx(&bounds[1][2], z, 0.002)
                {
                    return Err(Failure::assert(
                        "M-BB-17-1@load.height",
                        format!("expected height {z}, got bounds {bounds:?}"),
                    ));
                }
                let attrs = value["attributes"].to_string();
                if !attrs.contains("snow_state") {
                    return Err(Failure::assert(
                        "M-BB-17-1@load.state",
                        format!("missing snow_state attribute: {value}"),
                    ));
                }
                if attrs.contains("snow_stain") != *has_stain {
                    return Err(Failure::assert(
                        "M-BB-17-1@load.stain",
                        format!("snow_stain presence should be {has_stain}: {value}"),
                    ));
                }
                Ok(())
            }
            Expect::BakeOk { level } => {
                let Actual::Ok(value) = actual.clone() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@bake",
                        format!("bake expected ok, got {actual:?}"),
                    ));
                };
                if value["width"] != json!(4) || value["height"] != json!(4) || value["covered"] != json!(16)
                {
                    return Err(Failure::assert(
                        "M-BB-17-1@bake.shape",
                        format!("unexpected bake shape/coverage: {value}"),
                    ));
                }
                let z = *level as f32 * 0.1;
                if !approx(&value["height_min"], z, 0.003) || !approx(&value["height_max"], z, 0.003) {
                    return Err(Failure::assert(
                        "M-BB-17-1@bake.height",
                        format!("expected height {z}, got {value}"),
                    ));
                }
                Ok(())
            }
            Expect::ImportOk { frames } => {
                let Actual::Ok(value) = actual.clone() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@import",
                        format!("import expected ok, got {actual:?}"),
                    ));
                };
                let objects = value["objects"].as_array().map_or(0, Vec::len);
                if value["frames"] != json!(frames)
                    || value["uploads"] != json!(frames)
                    || objects != *frames
                    || value["collection"] != json!("Take")
                {
                    return Err(Failure::assert(
                        "M-BB-17-1@import.shape",
                        format!("unexpected import result for {frames} frames: {value}"),
                    ));
                }
                Ok(())
            }
        }
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}

// ---------------------------------------------------------------------------
// GPU-gated snow solve lifecycle: bb_t17_snow_gpu_solve
// ---------------------------------------------------------------------------

const GROUND_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ground = s.box("Ground", 0.8, 0.8, 0.1)?.at(0.0, 0.0, -0.05)?
    let _ = s.sphere("Ball", 0.12, 8)?.at(0.0, 0.0, 0.65)?
    s.lint()?
}
"#;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum GpuOp {
    Solve { level: u32 },
    Load { frame: u32 },
    Bake { frame: u32 },
    Import,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(tag = "kind")]
enum GpuExpect {
    #[default]
    None,
    SolveOk {
        dir: String,
    },
    LoadOk {
        frame: u32,
    },
    BakeOk {
        frame: u32,
    },
    ImportOk {
        frames: u32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct GpuState {
    active_dir: Option<String>,
    last_expect: GpuExpect,
}

struct GpuApp {
    daemon: Daemon,
    sb: Sandbox,
    last: Mutex<Actual>,
}

fn exec_gpu(app: &GpuApp, cmd: &str, params: &Value) -> Result<(), Failure> {
    let out = app
        .sb
        .ba_json(SESSION, cmd, params)
        .map_err(|e| Failure::assert("M-BB-17-1@gpu-cli", format!("spawn ba {cmd}: {e}")))?;
    let actual = if out.success() {
        match out.result() {
            Ok(value) => Actual::Ok(value),
            Err(e) => {
                return Err(Failure::assert(
                    "M-BB-17-1@gpu-json",
                    format!("{cmd}: invalid JSON result: {e}"),
                ));
            }
        }
    } else {
        Actual::Err {
            code: out.err_code(),
            summary: out.summary(),
        }
    };
    *app.last.lock().unwrap_or_else(|e| e.into_inner()) = actual;
    Ok(())
}

struct GpuModel;

impl AppTest for GpuModel {
    type App = GpuApp;
    type Action = GpuOp;
    type Reply = Value;
    type State = GpuState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t17_snow_gpu_solve".into(),
            description: Some(
                "M-BB-17-1: GPU snow solve cache lifecycle: solve, load, bake, import with planted stale-frame fault".into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::with_opts(
            "t17-mbt-gpu",
            SandboxOpts {
                gpu: true,
                ..Default::default()
            },
        )
        .map_err(|e| Failure::assert("M-BB-17-1@gpu-open", format!("sandbox: {e}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(SESSION).gpu(true))
            .map_err(|e| Failure::assert("M-BB-17-1@gpu-open", format!("daemon: {e}")))?;
        let out = sb
            .run_blood(SESSION, GROUND_SCRIPT, &[])
            .map_err(|e| Failure::assert("M-BB-17-1@gpu-open", format!("run scene: {e}")))?;
        if !out.success() {
            return Err(Failure::assert(
                "M-BB-17-1@gpu-open",
                format!("scene script failed: {}", out.summary()),
            ));
        }
        Ok(GpuApp {
            daemon,
            sb,
            last: Mutex::new(Actual::None),
        })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut out = vec![
            Choice::generated(
                "Solve",
                g::object([
                    ("op", g::constant("Solve")),
                    ("level", g::int(4, 8)),
                ]),
            )
            .weight(5),
        ];
        if ctx.state.active_dir.is_some() {
            out.push(
                Choice::generated(
                    "Load",
                    g::object([
                        ("op", g::constant("Load")),
                        ("frame", g::int(0, 1)),
                    ]),
                )
                .weight(7),
            );
            out.push(
                Choice::generated(
                    "Bake",
                    g::object([
                        ("op", g::constant("Bake")),
                        ("frame", g::int(0, 1)),
                    ]),
                )
                .weight(5),
            );
            out.push(Choice::exact(GpuOp::Import).weight(2));
        }
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        match action {
            GpuOp::Solve { level } => {
                let dir = app.sb.path(format!("gpu_cache_{level}"));
                let depth = f64::from(level) * 0.01;
                exec_gpu(
                    app,
                    "snow.solve",
                    &json!({
                        "output_dir": dir.to_string_lossy(),
                        "receivers": ["Ground"],
                        "cell": 0.05,
                        "depth_m": depth,
                        "frame_start": 0,
                        "frame_end": 1,
                        "cover": {"seed": 7, "undulation": 0.1},
                        "material": "packed",
                    }),
                )?;
                if ctx.bug(BUG) {
                    let f0 = dir.join("snow_000000.bsnow");
                    let f1 = dir.join("snow_000001.bsnow");
                    if let Ok(bytes) = fs::read(&f1) {
                        let _ = fs::write(&f0, bytes);
                    }
                }
                ctx.state.active_dir = Some(dir.to_string_lossy().into_owned());
                ctx.state.last_expect = GpuExpect::SolveOk {
                    dir: dir.to_string_lossy().into_owned(),
                };
                Ok(json!({"solved": level}))
            }
            GpuOp::Load { frame } => {
                let Some(dir) = ctx.state.active_dir.clone() else {
                    return Err(Failure::assert("M-BB-17-1@gpu", "load without solve"));
                };
                let expectation = GpuExpect::LoadOk { frame };
                exec_gpu(
                    app,
                    "snow.solve",
                    &json!({
                        "action": "load_sequence_frame",
                        "output_dir": dir,
                        "frame": frame,
                        "object": "SnowLoad",
                    }),
                )?;
                ctx.state.last_expect = expectation;
                Ok(json!({"loaded": frame}))
            }
            GpuOp::Bake { frame } => {
                let Some(dir) = ctx.state.active_dir.clone() else {
                    return Err(Failure::assert("M-BB-17-1@gpu", "bake without solve"));
                };
                let maps = app.sb.path(format!("gpu_maps_{frame}"));
                let expectation = GpuExpect::BakeOk { frame };
                exec_gpu(
                    app,
                    "bake.snow",
                    &json!({
                        "cache_dir": dir,
                        "output_dir": maps.to_string_lossy(),
                        "frame": frame,
                        "initial_frame": frame,
                        "maps": ["height"],
                        "format": "exr32",
                        "width": 8,
                        "height": 8,
                        "region_min": [-1.0, -1.0, 0.0],
                        "region_max": [1.0, 1.0, 2.0],
                        "margin_px": 0,
                    }),
                )?;
                ctx.state.last_expect = expectation;
                Ok(json!({"baked": frame}))
            }
            GpuOp::Import => {
                let Some(dir) = ctx.state.active_dir.clone() else {
                    return Err(Failure::assert("M-BB-17-1@gpu", "import without solve"));
                };
                let expectation = GpuExpect::ImportOk { frames: 2 };
                exec_gpu(
                    app,
                    "snow.solve",
                    &json!({
                        "action": "import_sequence",
                        "output_dir": dir,
                        "output_object": "MbtTake",
                    }),
                )?;
                ctx.state.last_expect = expectation;
                Ok(json!({"imported": true}))
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let actual = app
            .last
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        match &ctx.state.last_expect {
            GpuExpect::None => Ok(()),
            GpuExpect::SolveOk { dir } => {
                let Actual::Ok(value) = actual.clone() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@solve",
                        format!("solve expected ok, got {actual:?}"),
                    ));
                };
                if value["frame_start"] != json!(0)
                    || value["frame_end"] != json!(1)
                    || value["total_frames"] != json!(2)
                    || value["gpu_snow"]["frame_count"] != json!(2)
                    || value["solver"] != json!("GPU")
                    || value["types"] != json!(["snow"])
                {
                    return Err(Failure::assert(
                        "M-BB-17-1@solve.shape",
                        format!("unexpected solve result: {value}"),
                    ));
                }
                if value["particles"].as_u64().unwrap_or(0) == 0 {
                    return Err(Failure::assert(
                        "M-BB-17-1@solve.empty",
                        format!("solver reported no particles: {value}"),
                    ));
                }
                for frame in 0..=1u32 {
                    let path = std::path::Path::new(dir).join(format!("snow_{frame:06}.bsnow"));
                    let bytes = fs::read(&path).map_err(|e| {
                        Failure::assert(
                            "M-BB-17-1@solve.cache",
                            format!("missing cache frame {}: {e}", path.display()),
                        )
                    })?;
                    if bytes.len() < 160 || bytes.get(..8) != Some(&b"BSNOW002"[..]) {
                        return Err(Failure::assert(
                            "M-BB-17-1@solve.magic",
                            format!("{}: bad BSNOW002 header", path.display()),
                        ));
                    }
                    let outer = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
                    let inner = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
                    if outer != frame || inner != frame {
                        return Err(Failure::assert(
                            "M-BB-17-1@solve.stale-frame",
                            format!(
                                "{}: header frame outer={outer} inner={inner}, expected {frame}",
                                path.display()
                            ),
                        ));
                    }
                }
                Ok(())
            }
            GpuExpect::LoadOk { frame } => {
                let Actual::Ok(value) = actual.clone() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-load",
                        format!("load expected ok, got {actual:?}"),
                    ));
                };
                if value["frame"] != json!(frame)
                    || value["vertices"].as_u64().unwrap_or(0) == 0
                    || value["triangles"].as_u64().unwrap_or(0) == 0
                    || value["material"] != json!("BA Snow")
                    || !value["attributes"].to_string().contains("snow_state")
                {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-load.shape",
                        format!("unexpected load result for frame {frame}: {value}"),
                    ));
                }
                let Some(bounds) = value["bounds"].as_array() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-load.bounds",
                        format!("missing bounds: {value}"),
                    ));
                };
                if bounds.len() != 2 {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-load.bounds",
                        format!("unexpected bounds shape: {value}"),
                    ));
                }
                for corner in bounds {
                    let Some(coords) = corner.as_array() else {
                        return Err(Failure::assert(
                            "M-BB-17-1@gpu-load.bounds",
                            format!("unexpected bounds corner: {value}"),
                        ));
                    };
                    if coords.len() != 3
                        || !coords.iter().all(|v| v.as_f64().is_some_and(f64::is_finite))
                    {
                        return Err(Failure::assert(
                            "M-BB-17-1@gpu-load.finite",
                            format!("non-finite load bounds: {value}"),
                        ));
                    }
                }
                Ok(())
            }
            GpuExpect::BakeOk { frame } => {
                let Actual::Ok(value) = actual.clone() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-bake",
                        format!("bake expected ok, got {actual:?}"),
                    ));
                };
                if value["width"] != json!(8)
                    || value["height"] != json!(8)
                    || value["covered"].as_u64().unwrap_or(0) == 0
                    || !value["height_min"].as_f64().is_some_and(f64::is_finite)
                    || !value["height_max"].as_f64().is_some_and(f64::is_finite)
                    || value["height_max"].as_f64().unwrap_or(0.0) <= 0.0
                {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-bake.shape",
                        format!("unexpected bake result for frame {frame}: {value}"),
                    ));
                }
                Ok(())
            }
            GpuExpect::ImportOk { frames } => {
                let Actual::Ok(value) = actual.clone() else {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-import",
                        format!("import expected ok, got {actual:?}"),
                    ));
                };
                let objects = value["objects"].as_array().map_or(0, Vec::len);
                if value["frames"] != json!(frames)
                    || value["uploads"] != json!(frames)
                    || objects != *frames as usize
                    || value["collection"] != json!("MbtTake")
                {
                    return Err(Failure::assert(
                        "M-BB-17-1@gpu-import.shape",
                        format!("unexpected import result: {value}"),
                    ));
                }
                Ok(())
            }
        }
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        vec![test(GpuModel)]
    } else {
        vec![test(ValidationModel)]
    }
}