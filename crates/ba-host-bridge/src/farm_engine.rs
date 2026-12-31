//! Engine primitives for the pure-Blood render child, remote-run worker,
//! remote-edit watch relay, and EXR verification.
//!
//! These opcodes (40, 41, 42, 44) own no farm scheduling, lease, CAS, cloud or
//! trust logic: every policy decision lives in the Blood host. Handles are
//! opaque u64 identifiers that are never zero.

use crate::{read_lp, set_err, set_out_vec};
use anyhow::{Context, Result, bail, ensure};
use ba_commands::render_export::fluids::{BoundFrame, Bundle};
use ba_commands::handlers::render::{
    FarmFrameFormat, activate_cycles_device, cycles_kernels_state, enabled_cycles_devices,
    farm_unit_format, metal_watchdog, render_farm_unit, retry_cold_metal,
};
use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_protocol::farm::linked::Index;
use ba_protocol::farm::remote_run::{
    CHILD_HEADER_LEN, RemoteRunChildResp, RemoteRunErr, unpack_input_bundle,
};
use ba_protocol::farm::{Device, Product, Recipe, Unit};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use ba_supervisor::OwnedDir;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const RC_INIT: u8 = 1;
const RC_OPEN_PROBE: u8 = 2;
const RC_OPEN_SCENE: u8 = 3;
const RC_RENDER_UNIT: u8 = 4;
const RC_FREE: u8 = 5;

const RE_OPEN: u8 = 1;
const RE_CONN_OPEN: u8 = 2;
const RE_CONN_CLOSE: u8 = 3;
const RE_HANDLE: u8 = 4;
const RE_SLOTS_CURRENT: u8 = 5;
const RE_CLOSE: u8 = 6;

const RR_INIT: u8 = 1;
const RR_EXEC: u8 = 2;
const RR_FREE: u8 = 3;

const RC_BACKEND_UNAVAILABLE: i32 = 78;
const RC_METAL_WATCHDOG: i32 = 77;

const REASON_SCENE_INPUT: u8 = 80;
const REASON_SCENE_OPEN: u8 = 81;
const REASON_SCENE_INELIGIBLE: u8 = 82;
const REASON_DEVICE_INIT: u8 = 86;
const REASON_DEVICE_ACTIVATION: u8 = 87;
const REASON_KERNELS: u8 = 88;
const REASON_CYCLES_RENDER: u8 = 89;
const REASON_FRAME_OUTPUT: u8 = 90;
const REASON_FRAME_ASSETS: u8 = 91;
const REASON_RENDER_STATE: u8 = 92;

const EXR_MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];

fn timestamp_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn decode_device(code: u8) -> Result<Device, String> {
    Ok(match code {
        0 => Device::Cpu,
        1 => Device::Optix,
        2 => Device::Cuda,
        3 => Device::Hip,
        4 => Device::Oneapi,
        5 => Device::Metal,
        other => return Err(format!("invalid device code {other} in farm engine payload")),
    })
}

fn decode_product(code: u8) -> Result<Product, String> {
    Ok(match code {
        0 => Product::Sequence,
        1 => Product::Tile,
        other => return Err(format!("invalid product code {other} in farm engine payload")),
    })
}

fn read_u64(payload: &[u8]) -> Result<(u64, &[u8]), String> {
    if payload.len() < 8 {
        return Err("truncated u64 field in farm engine payload".into());
    }
    Ok((
        u64::from_le_bytes(payload[0..8].try_into().unwrap()),
        &payload[8..],
    ))
}

fn read_u8<'a>(payload: &'a [u8], what: &str) -> Result<(u8, &'a [u8]), String> {
    let Some((&first, rest)) = payload.split_first() else {
        return Err(format!("truncated {what} field in farm engine payload"));
    };
    Ok((first, rest))
}

fn read_bool<'a>(payload: &'a [u8], what: &str) -> Result<(bool, &'a [u8]), String> {
    let (raw, rest) = read_u8(payload, what)?;
    match raw {
        0 => Ok((false, rest)),
        1 => Ok((true, rest)),
        other => Err(format!("invalid {what} flag {other}: expected 0 or 1")),
    }
}

fn read_str<'a>(payload: &'a [u8], what: &str) -> Result<(String, &'a [u8]), String> {
    let (raw, rest) = read_lp(payload)
        .map_err(|e| format!("invalid {what} field in farm engine payload: {e}"))?;
    let text = std::str::from_utf8(raw)
        .map_err(|e| format!("{what} is not valid UTF-8: {e}"))?
        .to_owned();
    Ok((text, rest))
}

fn set_failure_err(code: i32, message: impl Into<String>) -> i32 {
    set_err(message.into());
    code
}

// ---------------------------------------------------------------------------
// Opcode 40: render child
// ---------------------------------------------------------------------------

struct ChildState {
    device: Device,
    probe: bool,
    #[allow(dead_code)]
    retain: bool,
    #[allow(dead_code)]
    allow_reload: bool,
    output_dir: PathBuf,
    scratch_dir: PathBuf,
    engine: NativeEngine,
    base: Option<Bundle>,
    slice: Option<Bundle>,
}

thread_local! {
    static CHILD_HANDLES: RefCell<HashMap<u64, ChildState>> = RefCell::new(HashMap::new());
    static NEXT_CHILD_HANDLE: RefCell<u64> = const { RefCell::new(1) };
}

fn child_handle() -> u64 {
    NEXT_CHILD_HANDLE.with(|counter| {
        let mut counter = counter.borrow_mut();
        let handle = *counter;
        *counter = counter.checked_add(1).unwrap_or(1);
        if handle == 0 { 1 } else { handle }
    })
}

pub(crate) fn render_child_op(payload: &[u8]) -> i32 {
    match run_render_child(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_render_child(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "render child subopcode")?;
    match sub {
        RC_INIT => child_init(rest),
        RC_OPEN_PROBE => child_open_probe(rest),
        RC_OPEN_SCENE => child_open_scene(rest),
        RC_RENDER_UNIT => child_render_unit(rest),
        RC_FREE => child_free(rest),
        other => Err(format!("unknown render child subopcode {other}")),
    }
}

fn child_init(rest: &[u8]) -> Result<i32, String> {
    let (device_code, rest) = read_u8(rest, "device")?;
    let device = decode_device(device_code)?;
    let (flags, rest) = read_u8(rest, "flags")?;
    let (output_dir, rest) = read_str(rest, "output_dir")?;
    if !rest.is_empty() {
        return Err("trailing bytes after render child init payload".into());
    }
    if output_dir.is_empty() {
        return Err("render child init requires a non-empty output_dir".into());
    }
    let output_dir = PathBuf::from(output_dir);
    fs::create_dir_all(&output_dir)
        .map_err(|e| format!("cannot create render child output dir {}: {e}", output_dir.display()))?;
    let probe = flags & 1 != 0;
    let retain = flags & 2 != 0;
    let allow_reload = flags & 4 != 0;
    let gpu = device != Device::Cpu;
    ba_ffi::install_actors();
    let engine = match NativeEngine::init_default(gpu) {
        Ok(engine) => engine,
        Err(error) => {
            if probe && gpu {
                return Ok(set_failure_err(
                    RC_BACKEND_UNAVAILABLE,
                    format!("factory probe could not initialize the requested GPU: {error}"),
                ));
            }
            return Ok(set_failure_err(
                i32::from(REASON_DEVICE_INIT),
                format!("Cannot initialize Blender on the requested device: {error}"),
            ));
        }
    };
    let handle = child_handle();
    CHILD_HANDLES.with(|map| {
        map.borrow_mut().insert(
            handle,
            ChildState {
                device,
                probe,
                retain,
                allow_reload,
                output_dir,
                scratch_dir: PathBuf::new(),
                engine,
                base: None,
                slice: None,
            },
        );
    });
    set_out_vec(handle.to_le_bytes().to_vec());
    Ok(0)
}

fn child_open_probe(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after render child open_probe payload".into());
    }
    CHILD_HANDLES.with(|map| {
        let mut map = map.borrow_mut();
        let Some(state) = map.get_mut(&handle) else {
            return Err(format!("unknown render child handle {handle}"));
        };
        let gpu = state.device != Device::Cpu;
        if let Err(error) = state.engine.reset(ba_core::dom::ResetSpec {
            width: 64,
            height: 64,
            samples: 1,
            fps: 24,
            factory: true,
        }) {
            return Ok(set_failure_err(
                i32::from(REASON_DEVICE_INIT),
                format!("factory probe scene reset failed: {error}"),
            ));
        }
        let setup = state
            .engine
            .rna_set_str("scene.render.engine", "CYCLES")
            .and_then(|()| {
                state
                    .engine
                    .rna_set_str("scene.cycles.device", if gpu { "GPU" } else { "CPU" })
            });
        if let Err(error) = setup {
            return Ok(set_failure_err(
                i32::from(REASON_DEVICE_INIT),
                format!("factory probe scene setup failed: {error}"),
            ));
        }
        if let Err(error) = ensure_backend(&mut state.engine, state.device) {
            let code = if state.probe && gpu {
                RC_BACKEND_UNAVAILABLE
            } else {
                i32::from(REASON_DEVICE_ACTIVATION)
            };
            return Ok(set_failure_err(
                code,
                format!("factory probe cannot activate the requested backend: {error:#}"),
            ));
        }
        Ok(0)
    })
}

fn child_open_scene(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    let (reload, rest) = read_bool(rest, "reload")?;
    let (input_path, rest) = read_str(rest, "input_path")?;
    let (scratch_dir, rest) = read_str(rest, "scratch_dir")?;
    let (slice_path, rest) = read_str(rest, "slice_path")?;
    let (slice_gen, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after render child open_scene payload".into());
    }
    if input_path.is_empty() {
        return Err("render child open_scene requires a non-empty input_path".into());
    }
    CHILD_HANDLES.with(|map| {
        let mut map = map.borrow_mut();
        let Some(state) = map.get_mut(&handle) else {
            return Err(format!("unknown render child handle {handle}"));
        };
        #[cfg(not(target_os = "macos"))]
        let reload_forbidden = reload;
        #[cfg(target_os = "macos")]
        let reload_forbidden = reload && (state.device != Device::Metal || state.probe);
        if reload_forbidden {
            return Ok(set_failure_err(
                -1,
                "scene reload is only supported for retained Metal non-probe children".to_owned(),
            ));
        }
        if reload {
            state.base = None;
            state.slice = None;
        }
        let input = PathBuf::from(input_path);
        let bundle = match input_bundle(&input) {
            Ok(bundle) => bundle,
            Err(error) => {
                return Ok(set_failure_err(
                    i32::from(REASON_SCENE_INPUT),
                    format!("Cannot read or digest the sealed scene bundle: {error:#}"),
                ));
            }
        };
        let (root, objects) =
            match open_linked(&mut state.engine, &bundle, &input, &state.output_dir) {
                Ok(pair) => pair,
                Err((code, message)) => return Ok(set_failure_err(code, message)),
            };
        if let Err(error) = bundle.recheck(&state.engine, root.as_deref()) {
            return Ok(set_failure_err(
                i32::from(REASON_SCENE_INELIGIBLE),
                format!("Reopened scene is not eligible for remote rendering: {error}"),
            ));
        }
        if let Err(error) = verify_reload(&state.engine, objects) {
            return Ok(set_failure_err(
                i32::from(REASON_SCENE_OPEN),
                format!("Cannot open the sealed scene: {error:#}"),
            ));
        }
        if let Err(error) = ensure_backend(&mut state.engine, state.device) {
            let code = if state.probe && state.device != Device::Cpu {
                RC_BACKEND_UNAVAILABLE
            } else {
                i32::from(REASON_DEVICE_ACTIVATION)
            };
            return Ok(set_failure_err(
                code,
                format!("cannot activate the requested render backend: {error:#}"),
            ));
        }
        state.scratch_dir = PathBuf::from(scratch_dir);
        state.base = Some(bundle);
        state.slice = None;
        if !state.probe && slice_gen != 0 {
            let slice_file = if slice_path.is_empty() {
                input.with_file_name("sim_slice.basim")
            } else {
                PathBuf::from(slice_path)
            };
            match input_bundle(&slice_file) {
                Ok(slice) => {
                    state.slice = Some(slice);
                }
                Err(error) => {
                    return Ok(set_failure_err(
                        i32::from(REASON_SCENE_INPUT),
                        format!("Cannot read or digest the sim slice bundle: {error:#}"),
                    ));
                }
            }
        }
        Ok(0)
    })
}

fn open_linked(
    engine: &mut NativeEngine,
    bundle: &Bundle,
    input: &Path,
    _output_dir: &Path,
) -> std::result::Result<(Option<PathBuf>, i32), (i32, String)> {
    let index = Index::parse(&bundle.bytes)
        .map_err(|e| (i32::from(REASON_SCENE_INPUT), format!("invalid linked scene index: {e}")))?;
    let (root, count) = if let Some(index) = index {
        #[cfg(unix)]
        let root = input
            .parent()
            .ok_or_else(|| {
                (
                    i32::from(REASON_SCENE_OPEN),
                    "missing sandbox input directory for linked scene".to_owned(),
                )
            })?
            .join("linked");
        #[cfg(not(unix))]
        let root = {
            let root = _output_dir.join("linked");
            extract_linked(&bundle.bytes, &root).map_err(|e| {
                (
                    i32::from(REASON_SCENE_OPEN),
                    format!("Cannot extract linked scene bundle: {e:#}"),
                )
            })?;
            root
        };
        let count = engine.file_open(root.join(&index.scene)).map_err(|e| {
            (
                i32::from(REASON_SCENE_OPEN),
                format!("Cannot open the sealed scene: {e}"),
            )
        })?;
        (Some(root), count)
    } else {
        let count = engine.file_open_copy(input).map_err(|e| {
            (
                i32::from(REASON_SCENE_OPEN),
                format!("Cannot open the sealed scene: {e}"),
            )
        })?;
        (None, count)
    };
    Ok((root, count))
}

fn verify_reload(engine: &NativeEngine, objects: i32) -> Result<()> {
    ensure!(objects > 0, "empty scene");
    for key in ["scene.name", "scene.camera.name", "scene.camera.data.name"] {
        let name: String = serde_json::from_str(&engine.rna_get_json(key)?)?;
        ensure!(!name.is_empty(), "missing scene or camera");
    }
    ensure!(
        engine.rna_get_json("scene.camera.type")? == "\"CAMERA\"",
        "invalid camera"
    );
    Ok(())
}

fn input_bundle(input: &Path) -> Result<Bundle> {
    let file = File::open(input).with_context(|| format!("opening {}", input.display()))?;
    // SAFETY: the launcher has sealed this private read-only input for the
    // lifetime of the child; no writer or peer-supplied path is exposed.
    let bytes = unsafe { memmap2::Mmap::map(&file)? };
    Bundle::parse(bytes)
}

impl ChildState {
    fn bind_for_unit(
        &mut self,
        frame: i32,
        slice_gen: u64,
    ) -> std::result::Result<Option<BoundFrame>, String> {
        let scratch = self.scratch_dir.clone();
        if slice_gen != 0
            && let Some(slice) = self.slice.as_ref()
        {
            let bound = slice
                .bind_with_shared(&mut self.engine, frame, &scratch, self.base.as_ref())
                .map_err(|e| format!("{e}"))?;
            return Ok(Some(bound));
        }
        if let Some(base) = self.base.as_ref() {
            let bound = base
                .bind(&mut self.engine, frame, &scratch)
                .map_err(|e| format!("{e}"))?;
            return Ok(Some(bound));
        }
        Ok(None)
    }
}

fn child_render_unit(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    let (slice_gen, rest) = read_u64(rest)?;
    let (has_tile_cap, rest) = read_bool(rest, "has_tile_cap")?;
    let (tile_cap, rest) = if has_tile_cap {
        if rest.len() < 4 {
            return Err("truncated tile_cap field in render child payload".into());
        }
        let cap = i32::from_le_bytes(rest[0..4].try_into().unwrap());
        (Some(cap), &rest[4..])
    } else {
        (None, rest)
    };
    if rest.len() < 30 {
        return Err("truncated recipe/unit fields in render child payload".into());
    }
    let recipe = Recipe {
        product: decode_product(rest[0])?,
        device: decode_device(rest[1])?,
        width: u32::from_le_bytes(rest[2..6].try_into().unwrap()),
        height: u32::from_le_bytes(rest[6..10].try_into().unwrap()),
        percentage: u32::from_le_bytes(rest[10..14].try_into().unwrap()),
        samples: u32::from_le_bytes(rest[14..18].try_into().unwrap()),
    };
    let unit = Unit {
        ordinal: u32::from_le_bytes(rest[18..22].try_into().unwrap()),
        frame: i32::from_le_bytes(rest[22..26].try_into().unwrap()),
        recipe_index: u32::from_le_bytes(rest[26..30].try_into().unwrap()),
    };
    if rest.len() != 30 {
        return Err("trailing bytes after render child recipe/unit fields".into());
    }
    let device = recipe.device;
    CHILD_HANDLES.with(|map| {
        let mut map = map.borrow_mut();
        let Some(state) = map.get_mut(&handle) else {
            return Err(format!("unknown render child handle {handle}"));
        };
        let gpu = device != Device::Cpu;
        let probe = state.probe;
        let started_us = timestamp_us();
        let bound = match state.bind_for_unit(unit.frame, slice_gen) {
            Ok(bound) => bound,
            Err(error) => {
                return Ok(set_failure_err(
                    i32::from(REASON_FRAME_ASSETS),
                    format!("Cannot bind or restore frame assets: {error}"),
                ));
            }
        };
        if state.base.is_some()
            && let Err(error) = ba_ffi::actor::verify_bound_evaluators(&state.engine)
        {
            return Ok(set_failure_err(
                i32::from(REASON_FRAME_ASSETS),
                format!("Cannot bind or restore frame assets: {error}"),
            ));
        }
        let expected_format = farm_unit_format(&state.engine, recipe.product);
        let scratch = state.scratch_dir.clone();
        let engine = &mut state.engine;
        let render_result = metal_watchdog::with_tile_cap(tile_cap, || {
            retry_cold_metal(device == Device::Metal, || {
                render_farm_unit(engine, recipe, unit, &scratch)
            })
        });
        let frame_bytes = match render_result {
            Ok(bytes) => bytes,
            Err(error) => {
                let kernels = cycles_kernels_state();
                return Ok(fail_render(&error, probe, device, kernels));
            }
        };
        if let Some(bound) = bound
            && let Err(error) = bound.finish(&mut state.engine)
        {
            return Ok(set_failure_err(
                i32::from(REASON_FRAME_ASSETS),
                format!("Cannot bind or restore frame assets: {error}"),
            ));
        }
        if gpu && !matches!(cycles_kernels_state(), "none" | "ready") {
            let code = if probe && gpu {
                RC_BACKEND_UNAVAILABLE
            } else {
                i32::from(REASON_KERNELS)
            };
            return Ok(set_failure_err(
                code,
                "Cycles kernels failed or are not ready".to_owned(),
            ));
        }
        let Some(dimensions) = recipe.dimensions() else {
            return Ok(set_failure_err(
                i32::from(REASON_RENDER_STATE),
                "The farm recipe is not renderable".to_owned(),
            ));
        };
        if let Err(error) = validate_frame(&frame_bytes, dimensions, expected_format) {
            return Ok(set_failure_err(
                i32::from(REASON_FRAME_OUTPUT),
                format!("Cannot validate or write the rendered frame: {error:#}"),
            ));
        }
        let frame_path = state.output_dir.join("frame.png");
        let write_result = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&frame_path)?;
            file.write_all(&frame_bytes)?;
            file.sync_all()
        })();
        if let Err(error) = write_result {
            return Ok(set_failure_err(
                i32::from(REASON_FRAME_OUTPUT),
                format!("Cannot validate or write the rendered frame: {error}"),
            ));
        }
        let ended_us = timestamp_us();
        let mut out = Vec::with_capacity(33);
        out.extend_from_slice(&started_us.to_le_bytes());
        out.extend_from_slice(&ended_us.to_le_bytes());
        out.push(match expected_format {
            FarmFrameFormat::Png => 1u8,
            FarmFrameFormat::OpenExr => 2u8,
            FarmFrameFormat::OpenExrMultilayer => 3u8,
        });
        out.extend_from_slice(&dimensions[0].to_le_bytes());
        out.extend_from_slice(&dimensions[1].to_le_bytes());
        out.extend_from_slice(&(frame_bytes.len() as u64).to_le_bytes());
        set_out_vec(out);
        Ok(0)
    })
}

fn fail_render(error: &CommandError, probe: bool, device: Device, kernels: &str) -> i32 {
    let message = error.message.to_ascii_lowercase();
    let kernel = kernels == "failed"
        || message.contains("kernel")
            && ["gpu", "cuda", "optix", "hip", "metal", "oneapi", "cycles"]
                .iter()
                .any(|backend| message.contains(backend));
    let failed = probe
        && device != Device::Cpu
        && error.code == ErrorCode::BlenderError
        && kernel;
    let reason = if kernel {
        REASON_KERNELS
    } else if error.code == ErrorCode::InvalidState {
        REASON_RENDER_STATE
    } else {
        REASON_CYCLES_RENDER
    };
    let watchdog = !probe
        && device == Device::Metal
        && metal_watchdog::is_metal_watchdog_error(error);
    let code = if failed {
        RC_BACKEND_UNAVAILABLE
    } else if watchdog {
        RC_METAL_WATCHDOG
    } else if probe && device != Device::Cpu && reason == REASON_KERNELS {
        RC_BACKEND_UNAVAILABLE
    } else {
        i32::from(reason)
    };
    set_failure_err(code, format!("farm render failed: {error}"))
}

fn child_free(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after render child free payload".into());
    }
    CHILD_HANDLES.with(|map| {
        if map.borrow_mut().remove(&handle).is_some() {
            Ok(0)
        } else {
            Ok(set_failure_err(-1, format!("unknown render child handle {handle}")))
        }
    })
}

fn ensure_backend(engine: &mut NativeEngine, device: Device) -> Result<()> {
    let requested = device.backend();
    if matches!(device, Device::Cpu) {
        if engine.gpu_enabled() {
            bail!("a CPU recipe cannot run in a GPU-initialised child");
        }
        let (chosen, _) =
            activate_cycles_device(engine, "CPU").context("cannot pin Cycles to the CPU")?;
        if chosen != "CPU" {
            bail!("Cycles chose {chosen} for a CPU recipe");
        }
        return Ok(());
    }
    if !engine.gpu_enabled() {
        bail!("a {requested} recipe needs a GPU, but the child came up GPU-free");
    }
    engine.rna_set_str("scene.cycles.device", "GPU")?;
    let (chosen, _) = activate_cycles_device(engine, requested)
        .with_context(|| format!("cannot activate the {requested} compute backend"))?;
    if chosen != requested {
        bail!("Cycles chose {chosen} for a {requested} recipe");
    }
    let state = enabled_cycles_devices().context("cannot read the Cycles devices")?;
    if state.get("compute_device_type").and_then(|v| v.as_str()) != Some(requested) {
        bail!("Cycles compute device is not {requested}: {state}");
    }
    if state
        .get("devices")
        .and_then(|v| v.as_array())
        .is_none_or(|devices| devices.is_empty())
    {
        bail!("Cycles has no enabled {requested} device");
    }
    let choice = engine
        .rna_get_json("scene.cycles.device")
        .ok()
        .and_then(|raw| serde_json::from_str::<String>(&raw).ok());
    if let Some(choice) = choice
        && choice != "GPU"
    {
        bail!("scene.cycles.device is {choice}, but the recipe is {requested}");
    }
    Ok(())
}

fn validate_frame(frame: &[u8], dimensions: [u32; 2], format: FarmFrameFormat) -> Result<()> {
    if frame.is_empty() {
        bail!("render produced an empty frame");
    }
    match format {
        FarmFrameFormat::Png => {
            if frame.get(..8) != Some(PNG_SIGNATURE.as_slice())
                || frame.get(12..16) != Some(b"IHDR".as_slice())
                || frame.len() < 24
            {
                bail!("render did not return a PNG frame");
            }
            let chunk_length = u32::from_be_bytes([frame[8], frame[9], frame[10], frame[11]]);
            if chunk_length != 13 {
                bail!("PNG IHDR chunk has length {chunk_length}, expected 13");
            }
            let width = u32::from_be_bytes([frame[16], frame[17], frame[18], frame[19]]);
            let height = u32::from_be_bytes([frame[20], frame[21], frame[22], frame[23]]);
            if [width, height] != dimensions {
                bail!(
                    "render produced {width}x{height}, expected {}x{}",
                    dimensions[0],
                    dimensions[1]
                );
            }
            Ok(())
        }
        FarmFrameFormat::OpenExr => {
            if !frame.starts_with(&EXR_MAGIC) {
                bail!("render did not return an OpenEXR frame");
            }
            validate_exr_header(frame, Some(dimensions))
        }
        FarmFrameFormat::OpenExrMultilayer => {
            if !frame.starts_with(&EXR_MAGIC) {
                bail!("render did not return an OpenEXR frame");
            }
            validate_exr_multilayer_header(frame, Some(dimensions))
        }
    }
}

fn exr_metadata(data: &[u8]) -> Result<exr::prelude::MetaData> {
    ensure!(
        data.len() >= 8 && data.starts_with(&EXR_MAGIC) && data[4] == 2,
        "invalid EXR header magic or version"
    );
    let meta = exr::prelude::MetaData::read_from_buffered(std::io::Cursor::new(data), true)
        .context("malformed EXR header")?;
    ensure!(!meta.headers.is_empty(), "EXR contains no headers");
    Ok(meta)
}

fn check_exr_headers(meta: &exr::prelude::MetaData, dimensions: Option<[u32; 2]>) -> Result<()> {
    let first = meta.headers[0].shared_attributes.display_window;
    let w = u32::try_from(first.size.x()).context("EXR width overflow")?;
    let h = u32::try_from(first.size.y()).context("EXR height overflow")?;
    ensure!(w > 0 && h > 0, "EXR dimensions must be non-zero");
    if let Some([ew, eh]) = dimensions {
        ensure!(
            w == ew && h == eh,
            "EXR dimensions mismatch: got {w}x{h}, expected {ew}x{eh}"
        );
    }
    for (idx, hdr) in meta.headers.iter().enumerate() {
        ensure!(!hdr.deep, "deep EXR layer {idx} is not supported");
        ensure!(
            hdr.shared_attributes.display_window == first,
            "EXR layer {idx} displayWindow mismatch"
        );
        let dw = hdr.data_window();
        let dw_w = u32::try_from(dw.size.x())
            .with_context(|| format!("EXR layer {idx} dataWindow width overflow"))?;
        let dw_h = u32::try_from(dw.size.y())
            .with_context(|| format!("EXR layer {idx} dataWindow height overflow"))?;
        ensure!(dw_w > 0 && dw_h > 0, "EXR layer {idx} has empty dataWindow");
        if let Some([ew, eh]) = dimensions {
            ensure!(
                dw_w == ew && dw_h == eh,
                "EXR layer {idx} dataWindow mismatch: got {dw_w}x{dw_h}, expected {ew}x{eh}"
            );
        }
        ensure!(
            !hdr.channels.list.is_empty(),
            "EXR layer {idx} has no channels"
        );
    }
    Ok(())
}

fn validate_exr_header(data: &[u8], dimensions: Option<[u32; 2]>) -> Result<()> {
    let meta = exr_metadata(data)?;
    check_exr_headers(&meta, dimensions)
}

fn validate_exr_multilayer_header(data: &[u8], dimensions: Option<[u32; 2]>) -> Result<()> {
    let meta = exr_metadata(data)?;
    check_exr_headers(&meta, dimensions)?;
    let has_named_layers = meta.headers.len() > 1
        || meta.headers.iter().any(|hdr| {
            hdr.own_attributes
                .layer_name
                .as_ref()
                .is_some_and(|name| !name.as_slice().is_empty())
                || hdr
                    .channels
                    .list
                    .iter()
                    .any(|channel| channel.name.to_string().contains('.'))
        });
    ensure!(
        has_named_layers,
        "EXR is not a multi-layer or named-layer image"
    );
    Ok(())
}

#[cfg(not(unix))]
fn extract_linked(bytes: &[u8], root: &Path) -> Result<bool> {
    use std::collections::BTreeSet;
    let Some(index) = Index::parse(bytes).map_err(anyhow::Error::msg)? else {
        return Ok(false);
    };
    fs::create_dir(root)?;
    let mut created = BTreeSet::new();
    let mut rest = bytes;
    for (name, len) in index.entries() {
        let (file, tail) = rest.split_at(len);
        let path = create_linked_dir(root, name, &mut created)?;
        File::create_new(path)?.write_all(file)?;
        rest = tail;
    }
    Ok(true)
}

#[cfg(not(unix))]
fn create_linked_dir(
    root: &Path,
    name: &str,
    created: &mut std::collections::BTreeSet<PathBuf>,
) -> Result<PathBuf> {
    use std::os::windows::fs::MetadataExt;
    let mut path = root.to_owned();
    let mut parts = name.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        if parts.peek().is_some() {
            if created.insert(path.clone()) {
                fs::create_dir(&path)?;
            }
            let meta = fs::symlink_metadata(&path)?;
            ensure!(
                meta.is_dir() && meta.file_attributes() & 0x400 == 0,
                "invalid input directory"
            );
        }
    }
    Ok(path)
}

// ---------------------------------------------------------------------------
// Opcode 41: remote-run worker
// ---------------------------------------------------------------------------

struct RemoteRunState {
    engine: NativeEngine,
    session_state: SessionState,
    config: BaConfig,
    specs: SpecRegistry,
    names: Vec<String>,
    project_root: PathBuf,
    runtime_root: Option<PathBuf>,
}

static REMOTE_RUN_HANDLES: LazyLock<Mutex<HashMap<u64, RemoteRunState>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_REMOTE_RUN_HANDLE: AtomicU64 = AtomicU64::new(1);

fn next_handle(counter: &AtomicU64) -> u64 {
    let value = counter.fetch_add(1, Ordering::Relaxed);
    if value == 0 { 1 } else { value }
}

pub(crate) fn remote_run_op(payload: &[u8]) -> i32 {
    match run_remote_run(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_remote_run(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "remote run subopcode")?;
    match sub {
        RR_INIT => remote_run_init(rest),
        RR_EXEC => remote_run_exec(rest),
        RR_FREE => remote_run_free(rest),
        other => Err(format!("unknown remote run subopcode {other}")),
    }
}

fn remote_run_init(rest: &[u8]) -> Result<i32, String> {
    let (device_code, rest) = read_u8(rest, "device")?;
    let device = decode_device(device_code)?;
    let (session_id, rest) = read_str(rest, "session_id")?;
    let (workspace_root, rest) = read_str(rest, "workspace_root")?;
    let (runtime_root, rest) = read_str(rest, "runtime_root")?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote run init payload".into());
    }
    if workspace_root.is_empty() {
        return Err("remote run init requires a non-empty workspace_root".into());
    }
    let workspace = PathBuf::from(workspace_root);
    let project_root = workspace.join("project");
    let scratch_root = workspace.join("scratch");
    fs::create_dir_all(&project_root)
        .map_err(|e| format!("creating remote-run project dir: {e}"))?;
    fs::create_dir_all(&scratch_root)
        .map_err(|e| format!("creating remote-run scratch dir: {e}"))?;
    let owned = OwnedDir::create(&scratch_root.join(format!("p-{}", std::process::id())))
        .map_err(|e| format!("creating remote-run scratch dir: {e}"))?;
    let gpu = device != Device::Cpu;
    ba_ffi::install_actors();
    let engine = NativeEngine::init_default(gpu)
        .map_err(|e| format!("remote-run engine init failed: {e}"))?;
    let config = BaConfig::default();
    let state = SessionState::in_dir(&session_id, owned);
    let handlers = HandlerRegistry::new();
    let names = handlers.names();
    let specs = SpecRegistry::load_all();
    let handle = next_handle(&NEXT_REMOTE_RUN_HANDLE);
    REMOTE_RUN_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            handle,
            RemoteRunState {
                engine,
                session_state: state,
                config,
                specs,
                names,
                project_root,
                runtime_root: if runtime_root.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(runtime_root))
                },
            },
        );
    set_out_vec(handle.to_le_bytes().to_vec());
    Ok(0)
}

fn remote_run_exec(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    let (bundle_path, rest) = read_str(rest, "bundle_path")?;
    let (out_scene_path, rest) = read_str(rest, "out_scene_path")?;
    let (progress_cb, rest) = read_u64(rest)?;
    let (progress_ctx, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote run exec payload".into());
    }
    let mut state = {
        let mut map = REMOTE_RUN_HANDLES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(state) = map.remove(&handle) else {
            return Err(format!("unknown remote run handle {handle}"));
        };
        state
    };
    let body = remote_run_exec_body(
        &mut state,
        &bundle_path,
        &out_scene_path,
        progress_cb,
        progress_ctx,
    );
    REMOTE_RUN_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, state);
    match body {
        Ok(body) => {
            set_out_vec(body);
            Ok(0)
        }
        Err(message) => {
            set_err(message);
            Ok(-1)
        }
    }
}

fn remote_run_exec_body(
    state: &mut RemoteRunState,
    bundle_path: &str,
    out_scene_path: &str,
    progress_cb: u64,
    progress_ctx: u64,
) -> Result<Vec<u8>, String> {
    let started = Instant::now();
    let spec = match unpack_input_bundle(Path::new(bundle_path), &state.project_root) {
        Ok(spec) => spec,
        Err(error) => {
            return encode_child_error(RemoteRunErr {
                error_code: "IO_ERROR".to_owned(),
                message: format!("failed to unpack remote-run input bundle: {error}"),
                hint: "Verify input bundle integrity and retry.".to_owned(),
                stdout: String::new(),
            });
        }
    };
    let result = {
        let mut ctx = ba_commands::CommandContext {
            engine: &mut state.engine,
            state: &mut state.session_state,
            config: &mut state.config,
            registry: &state.specs,
            registered_commands: &state.names,
        };
        ba_commands::handlers::remote_run::execute_remote_run_local(
            &mut ctx,
            &spec,
            &state.project_root,
            Path::new(out_scene_path),
            state.runtime_root.as_deref(),
            |stage| {
                if progress_cb != 0 {
                    let elapsed_ms =
                        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                    // SAFETY: Blood passes a live exported C callback pointer and context
                    // for the duration of this synchronous call.
                    let callback: extern "C" fn(u64, u8, u64) =
                        unsafe { std::mem::transmute(progress_cb as usize) };
                    callback(progress_ctx, stage, elapsed_ms);
                }
            },
        )
    };
    match result {
        Ok(done) => encode_child_body(&RemoteRunChildResp::Done {
            meta: Box::new(done.meta),
            stdout: done.stdout,
            artifact_hash: done.artifact_hash,
            cache_hit: done.cache_hit,
            compile_ms: done.compile_ms,
            exec_ms: done.exec_ms,
            pack_ms: done.pack_ms,
            qa_summary: done.qa_summary,
        }),
        Err(err) => {
            let stdout = err
                .details
                .as_ref()
                .and_then(|d| d.get("stdout"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let code = err
                .details
                .as_ref()
                .and_then(|d| d.get("blood_code"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| err.code.as_str().to_owned());
            encode_child_error(RemoteRunErr {
                error_code: code,
                message: err.message,
                hint: err.fix_hint.unwrap_or_default(),
                stdout,
            })
        }
    }
}

fn encode_child_error(err: RemoteRunErr) -> Result<Vec<u8>, String> {
    encode_child_body(&RemoteRunChildResp::Error(err))
}

fn encode_child_body(resp: &RemoteRunChildResp) -> Result<Vec<u8>, String> {
    let frame = resp.encode_frame()?;
    if frame.len() < CHILD_HEADER_LEN {
        return Err("BRRC0001 response frame shorter than its header".to_owned());
    }
    Ok(frame[CHILD_HEADER_LEN..].to_vec())
}

fn remote_run_free(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote run free payload".into());
    }
    let removed = REMOTE_RUN_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle)
        .is_some();
    if removed {
        Ok(0)
    } else {
        set_err(format!("unknown remote run handle {handle}"));
        Ok(-1)
    }
}

// ---------------------------------------------------------------------------
// Opcode 42: remote edit
// ---------------------------------------------------------------------------

static EDIT_RUNTIME: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .max_blocking_threads(16)
        .thread_name("ba-remote-edit")
        .build()
        .expect("ba-remote-edit runtime")
});

static EDIT_REGISTRIES: LazyLock<Mutex<HashMap<u64, Arc<ba_remote_edit::Registry>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static EDIT_SLOTS: LazyLock<Mutex<HashMap<u64, Arc<ba_remote_edit::ClientSlots>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_EDIT_REGISTRY: AtomicU64 = AtomicU64::new(1);
static NEXT_EDIT_SLOTS: AtomicU64 = AtomicU64::new(1);

pub(crate) fn remote_edit_op(payload: &[u8]) -> i32 {
    match run_remote_edit(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_remote_edit(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "remote edit subopcode")?;
    match sub {
        RE_OPEN => remote_edit_open(rest),
        RE_CONN_OPEN => remote_edit_conn_open(rest),
        RE_CONN_CLOSE => remote_edit_conn_close(rest),
        RE_HANDLE => remote_edit_handle(rest),
        RE_SLOTS_CURRENT => remote_edit_slots_current(rest),
        RE_CLOSE => remote_edit_close(rest),
        other => Err(format!("unknown remote edit subopcode {other}")),
    }
}

fn remote_edit_open(rest: &[u8]) -> Result<i32, String> {
    if rest.len() < 4 {
        return Err("truncated roots_count field in remote edit open payload".into());
    }
    let count = u32::from_le_bytes(rest[0..4].try_into().unwrap());
    let mut rest = &rest[4..];
    let mut roots = Vec::new();
    for _ in 0..count {
        let (root, tail) = read_str(rest, "root")?;
        roots.push(PathBuf::from(root));
        rest = tail;
    }
    let (read_only, rest) = read_bool(rest, "read_only")?;
    let (host, rest) = read_str(rest, "host")?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote edit open payload".into());
    }
    let registry =
        ba_remote_edit::Registry::open(&roots, read_only, host).map_err(|e| format!("{e:#}"))?;
    let handle = next_handle(&NEXT_EDIT_REGISTRY);
    EDIT_REGISTRIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, registry);
    set_out_vec(handle.to_le_bytes().to_vec());
    Ok(0)
}

fn remote_edit_conn_open(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote edit conn_open payload".into());
    }
    let exists = EDIT_REGISTRIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&handle);
    if !exists {
        return Err(format!("unknown remote edit registry handle {handle}"));
    }
    let conn = next_handle(&NEXT_EDIT_SLOTS);
    EDIT_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(conn, Arc::new(ba_remote_edit::ClientSlots::default()));
    set_out_vec(conn.to_le_bytes().to_vec());
    Ok(0)
}

fn remote_edit_conn_close(rest: &[u8]) -> Result<i32, String> {
    let (conn, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote edit conn_close payload".into());
    }
    let removed = EDIT_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&conn)
        .is_some();
    if removed {
        Ok(0)
    } else {
        set_err(format!("unknown remote edit connection handle {conn}"));
        Ok(-1)
    }
}

fn edit_slots_for(
    slots: &Arc<ba_remote_edit::ClientSlots>,
    call: &ba_ui_rpc::binary::Call,
) -> Result<Arc<ba_remote_edit::Slots>, String> {
    if let ba_ui_rpc::binary::Call::EditFrame {
        project_id,
        client_id,
        prefetch: false,
        ..
    } = call
    {
        slots
            .get(project_id, *client_id)
            .ok_or_else(|| "remote edit client limit reached".to_owned())
    } else {
        Ok(Arc::default())
    }
}

fn parse_bku1_request(frame: &[u8]) -> Result<ba_ui_rpc::binary::Request, String> {
    if frame.len() < 4 || &frame[..4] != b"BKU1".as_slice() {
        return Err("remote edit frame must begin with the BKU1 magic".into());
    }
    if frame.len() < 4 + 12 {
        return Err("truncated BKU1 envelope in remote edit frame".into());
    }
    if frame[5] != 0 {
        return Err("remote edit request flags must be 0".into());
    }
    let mut cursor = &frame[4..];
    let request = ba_ui_rpc::binary::Request::read(&mut cursor, 4096)
        .map_err(|e| format!("invalid BKU1 request frame: {e}"))?;
    if !cursor.is_empty() {
        return Err("trailing bytes after BKU1 request frame".into());
    }
    Ok(request)
}

fn remote_edit_handle(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    let (conn, rest) = read_u64(rest)?;
    let (control, rest) = read_u8(rest, "control")?;
    let (cancel_ptr, rest) = read_u64(rest)?;
    let (frame, rest) = read_lp(rest)
        .map_err(|e| format!("invalid bku1_request_frame field in remote edit payload: {e}"))?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote edit handle payload".into());
    }
    let registry = EDIT_REGISTRIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .cloned()
        .ok_or_else(|| format!("unknown remote edit registry handle {handle}"))?;
    let slots = EDIT_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&conn)
        .cloned()
        .ok_or_else(|| format!("unknown remote edit connection handle {conn}"))?;
    let request = parse_bku1_request(frame)?;
    let edit_slots = edit_slots_for(&slots, &request.call)?;
    let allowed: Arc<dyn Fn() -> bool + Send + Sync> = Arc::new(move || {
        if cancel_ptr == 0 {
            return true;
        }
        // SAFETY: the caller passes a live AtomicU32 address (or 0) for the
        // duration of this synchronous call.
        let cell = unsafe { &*(cancel_ptr as usize as *const std::sync::atomic::AtomicU32) };
        cell.load(Ordering::Acquire) == 0
    });
    let (response, body) =
        EDIT_RUNTIME.block_on(registry.handle(request.call, edit_slots, control != 0, allowed));
    let mut out = response
        .prefix(request.id, body.len())
        .map_err(|e| format!("encoding BKU1 response failed: {e}"))?;
    out.extend_from_slice(&body);
    set_out_vec(out);
    Ok(0)
}

fn remote_edit_slots_current(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    let (conn, rest) = read_u64(rest)?;
    let (frame, rest) = read_lp(rest)
        .map_err(|e| format!("invalid bku1_request_frame field in remote edit payload: {e}"))?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote edit slots_current payload".into());
    }
    let exists = EDIT_REGISTRIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&handle);
    if !exists {
        return Err(format!("unknown remote edit registry handle {handle}"));
    }
    let slots = EDIT_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&conn)
        .cloned()
        .ok_or_else(|| format!("unknown remote edit connection handle {conn}"))?;
    let request = parse_bku1_request(frame)?;
    let current = match &request.call {
        ba_ui_rpc::binary::Call::EditFrame {
            project_id,
            client_id,
            slot,
            generation,
            prefetch: false,
            ..
        } => match slots.get(project_id, *client_id) {
            Some(entry) => entry.current(*slot, *generation),
            None => false,
        },
        _ => {
            set_out_vec(vec![2u8]);
            return Ok(0);
        }
    };
    set_out_vec(vec![u8::from(current)]);
    Ok(0)
}

fn remote_edit_close(rest: &[u8]) -> Result<i32, String> {
    let (handle, rest) = read_u64(rest)?;
    if !rest.is_empty() {
        return Err("trailing bytes after remote edit close payload".into());
    }
    let removed = EDIT_REGISTRIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle)
        .is_some();
    if removed {
        Ok(0)
    } else {
        set_err(format!("unknown remote edit registry handle {handle}"));
        Ok(-1)
    }
}

// ---------------------------------------------------------------------------
// Opcode 44: EXR verification
// ---------------------------------------------------------------------------

pub(crate) fn verify_exr_op(payload: &[u8]) -> i32 {
    match run_verify_exr(payload) {
        Ok(code) => code,
        Err(message) => {
            set_err(message);
            -1
        }
    }
}

fn run_verify_exr(payload: &[u8]) -> Result<i32, String> {
    let (sub, rest) = read_u8(payload, "verify_exr subopcode")?;
    if sub != 1 {
        return Err(format!("unknown verify_exr subopcode {sub}"));
    }
    let (has_expected, rest) = read_bool(rest, "has_expected")?;
    let (expected, rest) = if has_expected {
        if rest.len() < 8 {
            return Err("truncated expected dimensions in verify_exr payload".into());
        }
        let width = u32::from_le_bytes(rest[0..4].try_into().unwrap());
        let height = u32::from_le_bytes(rest[4..8].try_into().unwrap());
        (Some([width, height]), &rest[8..])
    } else {
        (None, rest)
    };
    let (exr_bytes, rest) = read_lp(rest)
        .map_err(|e| format!("invalid exr_bytes field in verify_exr payload: {e}"))?;
    if !rest.is_empty() {
        return Err("trailing bytes after verify_exr payload".into());
    }
    let mut hasher = blake3::Hasher::new();
    let info = match ba_imaging::verify_exr(exr_bytes, expected, |chunk| {
        hasher.update(chunk);
    }) {
        Ok(info) => info,
        Err(message) => {
            set_err(message);
            return Ok(1);
        }
    };
    let digest = hasher.finalize();
    let mut out = Vec::new();
    out.extend_from_slice(&info.display_size[0].to_le_bytes());
    out.extend_from_slice(&info.display_size[1].to_le_bytes());
    out.push(info.depth);
    out.push(u8::from(info.alpha));
    out.push(u8::from(info.has_named_layers));
    let channel_count = u32::try_from(info.channel_count)
        .map_err(|_| "EXR channel count overflow".to_owned())?;
    out.extend_from_slice(&channel_count.to_le_bytes());
    let layer_count =
        u32::try_from(info.layers.len()).map_err(|_| "EXR layer count overflow".to_owned())?;
    out.extend_from_slice(&layer_count.to_le_bytes());
    for name in &info.layers {
        let len = u32::try_from(name.len()).map_err(|_| "EXR layer name too long".to_owned())?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    let stats = &info.stats;
    out.extend_from_slice(&stats.width.to_le_bytes());
    out.extend_from_slice(&stats.height.to_le_bytes());
    out.extend_from_slice(&stats.mean_luma.to_le_bytes());
    out.extend_from_slice(&stats.min_luma.to_le_bytes());
    out.extend_from_slice(&stats.max_luma.to_le_bytes());
    out.extend_from_slice(&stats.std_luma.to_le_bytes());
    out.extend_from_slice(&stats.clipped_pct.to_le_bytes());
    out.push(u8::from(stats.is_blank));
    out.extend_from_slice(digest.as_bytes());
    set_out_vec(out);
    Ok(0)
}
