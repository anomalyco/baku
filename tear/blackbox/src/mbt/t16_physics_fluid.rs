//! T16 MBT models:
//! - `bb_t16_physics_fluid` (GPU-free): synthetic sequence/BFLD/.ba_mseq take
//!   creation/corruption + `s.sequence` replay + presets/CLI/RPC/bake validation.
//!   Planted bug `fluid_seek_stride_hold` writes a strided manifest whose sample
//!   frames ignore stride so a valid take fails replay.
//! - `bb_t16_fluid_gpu` (GPU): tiny live Blood `s.liquid` -> render.sequence
//!   cache/render lifecycle. Planted bug `fluid-live-freeze` copies the first
//!   frame PNG/BFLUID01 over the second (the 905ff240 frozen-frame regression).

use ba_tear_bb::oracles::file_sha256;
use ba_tear_bb::{
    AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, SandboxOpts, gpu_enabled, test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const SESSION: &str = "t16mbt";
const BUG_FREE: &str = "fluid_seek_stride_hold";
const BUG_GPU: &str = "fluid-live-freeze";

fn pstr(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let raw: [u8; 4] = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("truncated u32 at {off}"))?
        .try_into()
        .map_err(|_| "u32 conversion".to_owned())?;
    Ok(u32::from_le_bytes(raw))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let raw: [u8; 8] = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("truncated u64 at {off}"))?
        .try_into()
        .map_err(|_| "u64 conversion".to_owned())?;
    Ok(u64::from_le_bytes(raw))
}

fn digest_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

// ---------------------------------------------------------------------------
// Independent BFLD + .ba_mseq + sequence.json writers
// ---------------------------------------------------------------------------

fn bfld_v2_f32_plane(vals: &[f32]) -> Vec<u8> {
    let n = vals.len();
    let mut out = vec![0u8; n * 4];
    let mut prev = 0u32;
    for (i, &v) in vals.iter().enumerate() {
        let bits = v.to_bits();
        let x = bits ^ prev;
        prev = bits;
        out[i] = (x & 0xFF) as u8;
        out[n + i] = ((x >> 8) & 0xFF) as u8;
        out[n * 2 + i] = ((x >> 16) & 0xFF) as u8;
        out[n * 3 + i] = ((x >> 24) & 0xFF) as u8;
    }
    out
}

fn bfld_v2_push_chunk(out: &mut Vec<u8>, raw: &[u8]) {
    out.push(0);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(raw);
}

fn encode_bfluid(frame: u32, shift: f32) -> Vec<u8> {
    const PREFIX_LEN: usize = 64;
    const HEADER_LEN: usize = 96;
    let positions = [
        [-0.8 + shift, -0.55, 0.35],
        [0.2 + shift, -0.55, 0.35],
        [-0.3 + shift, 0.55, 0.65],
    ];
    let mut out = Vec::new();
    out.extend_from_slice(b"BFLD");
    put_u32(&mut out, 2);
    put_u32(&mut out, frame);
    put_u32(&mut out, 3);
    put_u32(&mut out, 3);
    put_u32(&mut out, 0);
    put_u32(&mut out, 0);
    put_u32(&mut out, 0);
    for v in [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    put_u32(&mut out, 0);
    assert_eq!(out.len(), PREFIX_LEN);
    out.extend_from_slice(&[0u8; 32]);
    assert_eq!(out.len(), HEADER_LEN);
    for axis in 0..3 {
        let vals = [positions[0][axis], positions[1][axis], positions[2][axis]];
        bfld_v2_push_chunk(&mut out, &bfld_v2_f32_plane(&vals));
    }
    for axis in 0..3 {
        let v = if axis == 2 { 1.0 } else { 0.0 };
        bfld_v2_push_chunk(&mut out, &bfld_v2_f32_plane(&[v; 3]));
    }
    for axis in 0..3 {
        let v = if axis == 2 { -0.25 } else { 0.0 };
        bfld_v2_push_chunk(&mut out, &bfld_v2_f32_plane(&[v; 3]));
    }
    let mut meshopt = vec![0xE0u8, 0xFEu8, 0x00u8];
    meshopt.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&(meshopt.len() as u64).to_le_bytes());
    bfld_v2_push_chunk(&mut out, &meshopt);
    let mut hasher = blake3::Hasher::new();
    hasher.update(&out[..PREFIX_LEN]);
    hasher.update(&out[HEADER_LEN..]);
    out[PREFIX_LEN..HEADER_LEN].copy_from_slice(hasher.finalize().as_bytes());
    out
}

fn encode_mseq(frame: u32) -> Vec<u8> {
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    let mut planes = Vec::with_capacity(64 * 16);
    for lane in 0..4 {
        let value = if lane == 3 { 1.0f32 } else { 0.0f32 };
        for _ in 0..64 {
            planes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(3));
    enc.write_all(&planes).expect("compress planes");
    let compressed = enc.finish().expect("finish zlib");
    let mut out = Vec::with_capacity(16 + compressed.len());
    out.extend_from_slice(b"TF01");
    put_u32(&mut out, frame);
    put_u32(&mut out, 8);
    put_u32(&mut out, 8);
    out.extend_from_slice(&compressed);
    out
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum LayerWire {
    Liquid,
    Spray,
    Wetting,
    ThinFilm,
    ShallowWater,
    Vdb,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OutputWire {
    layers: Option<Vec<LayerWire>>,
    preroll: u32,
    stride: u32,
    include_velocity: bool,
    no_mesh: bool,
    sidecar: Option<()>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SampleWire {
    frame: u32,
    vertices: usize,
    triangles: usize,
    bytes: usize,
    blake3: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ThinFilmWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    capillary: Option<()>,
    resolution: [u32; 2],
    origin: [f32; 3],
    tangent_u: [f32; 3],
    tangent_v: [f32; 3],
    width_m: f32,
    height_m: f32,
    density: f32,
    viscosity: f32,
    surface_tension: f32,
    slip_length: f32,
    contact_angle_deg: f32,
    hysteresis_pa: f32,
    yield_stress: f32,
    heterogeneity: f32,
    gravity: [f32; 3],
    absorption_rate: f32,
    capture_band_m: f32,
    open_bottom: bool,
    substeps_per_frame: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SequenceWire {
    version: u32,
    recipe: String,
    frame_start: u32,
    frame_end: u32,
    output: OutputWire,
    fps: f32,
    resolution: [u32; 3],
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    thin_film: Option<ThinFilmWire>,
    shallow_water: Option<()>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    binding: Option<()>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    look: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    optics: Option<()>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    auto_material: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    receivers: Vec<()>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    mixed: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    phase_sss: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    embedded_ballistic: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    foam: Option<()>,
    layers: BTreeMap<LayerWire, Vec<SampleWire>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManifestWire {
    sequence: SequenceWire,
    blake3: String,
}

fn write_manifest(dir: &Path, seq: &SequenceWire) -> Result<(), String> {
    let bytes = serde_json::to_vec(seq).map_err(|e| e.to_string())?;
    let envelope = ManifestWire {
        sequence: seq.clone(),
        blake3: digest_hex(&bytes),
    };
    fs::write(
        dir.join("sequence.json"),
        serde_json::to_vec(&envelope).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

fn read_manifest(dir: &Path) -> Result<ManifestWire, String> {
    let bytes = fs::read(dir.join("sequence.json")).map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

const FLAW_NONE: u8 = 0;
const FLAW_BAD_CHECKSUM: u8 = 1;
const FLAW_TRUNCATED: u8 = 2;
const FLAW_BAD_VERSION: u8 = 3;
const FLAW_INCOMPLETE_TRACK: u8 = 4;
const FLAW_ONLY_VDB: u8 = 5;
const FLAW_STRIDE_BUG: u8 = 6;

fn thin_film_wire() -> ThinFilmWire {
    ThinFilmWire {
        capillary: None,
        resolution: [8, 8],
        origin: [0.0, 0.0, 0.0],
        tangent_u: [1.0, 0.0, 0.0],
        tangent_v: [0.0, 1.0, 0.0],
        width_m: 1.5,
        height_m: 1.0,
        density: 1060.0,
        viscosity: 0.045,
        surface_tension: 0.058,
        slip_length: 0.00004,
        contact_angle_deg: 28.0,
        hysteresis_pa: 2.2,
        yield_stress: 1.2,
        heterogeneity: 0.45,
        gravity: [0.0, 0.0, -9.81],
        absorption_rate: 0.0,
        capture_band_m: 0.045,
        open_bottom: false,
        substeps_per_frame: 16,
    }
}

fn write_take(
    dir: &Path,
    start: u32,
    frames: u32,
    stride: u32,
    with_mseq: bool,
    flaw: u8,
) -> Result<(), String> {
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let end = start + frames.saturating_sub(1);
    let stride = stride.max(1);
    let mut sample_frames: Vec<u32> = (start..=end).step_by(stride as usize).collect();
    if flaw == FLAW_STRIDE_BUG && stride > 1 {
        sample_frames = (start..=end).collect();
    }
    if sample_frames.is_empty() {
        return Err("empty frame range".into());
    }
    let mut liquid = Vec::new();
    let mut film = Vec::new();
    for &frame in &sample_frames {
        let bfluid = encode_bfluid(frame, (frame - start) as f32 * 0.35);
        fs::write(dir.join(format!("frame_{frame:04}.bfluid")), &bfluid)
            .map_err(|e| e.to_string())?;
        liquid.push(SampleWire {
            frame,
            vertices: 3,
            triangles: 1,
            bytes: bfluid.len(),
            blake3: digest_hex(&bfluid),
        });
        if with_mseq {
            let mseq = encode_mseq(frame);
            fs::write(dir.join(format!("thin_film_{frame:04}.ba_mseq")), &mseq)
                .map_err(|e| e.to_string())?;
            film.push(SampleWire {
                frame,
                vertices: 0,
                triangles: 0,
                bytes: mseq.len(),
                blake3: digest_hex(&mseq),
            });
        }
    }
    let mut layers = BTreeMap::new();
    layers.insert(LayerWire::Liquid, liquid);
    if with_mseq {
        layers.insert(LayerWire::ThinFilm, film);
    }
    let mut seq = SequenceWire {
        version: 9,
        recipe: digest_hex(b"t16-mbt-recipe"),
        frame_start: start,
        frame_end: end,
        output: OutputWire {
            layers: None,
            preroll: 0,
            stride,
            include_velocity: true,
            no_mesh: false,
            sidecar: None,
        },
        fps: 24.0,
        resolution: [16, 16, 16],
        domain_min: [-1.0, -1.0, 0.0],
        domain_max: [1.0, 1.0, 2.0],
        thin_film: with_mseq.then(thin_film_wire),
        shallow_water: None,
        binding: None,
        look: Some("water".into()),
        optics: None,
        auto_material: Some(true),
        receivers: Vec::new(),
        mixed: false,
        phase_sss: false,
        embedded_ballistic: false,
        foam: None,
        layers,
    };
    match flaw {
        FLAW_NONE | FLAW_STRIDE_BUG => {}
        FLAW_BAD_CHECKSUM => {
            write_manifest(dir, &seq)?;
            let mut envelope = read_manifest(dir)?;
            let first = envelope.blake3.remove(0);
            envelope
                .blake3
                .insert(0, if first == '0' { '1' } else { '0' });
            fs::write(
                dir.join("sequence.json"),
                serde_json::to_vec(&envelope).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            return Ok(());
        }
        FLAW_TRUNCATED => {
            write_manifest(dir, &seq)?;
            let bytes = fs::read(dir.join("sequence.json")).map_err(|e| e.to_string())?;
            fs::write(dir.join("sequence.json"), &bytes[..bytes.len().min(12)])
                .map_err(|e| e.to_string())?;
            return Ok(());
        }
        FLAW_BAD_VERSION => seq.version = 8,
        FLAW_INCOMPLETE_TRACK => {
            if let Some(track) = seq.layers.get_mut(&LayerWire::Liquid) {
                track.pop();
            }
        }
        FLAW_ONLY_VDB => {
            let vdb = sample_frames
                .iter()
                .map(|&frame| SampleWire {
                    frame,
                    vertices: 0,
                    triangles: 0,
                    bytes: 0,
                    blake3: digest_hex(b""),
                })
                .collect();
            let mut layers = BTreeMap::new();
            layers.insert(LayerWire::Vdb, vdb);
            seq.layers = layers;
            seq.thin_film = None;
        }
        _ => {}
    }
    write_manifest(dir, &seq)
}

// ---------------------------------------------------------------------------
// BFLUID01 header/checksum validation + cache file discovery
// ---------------------------------------------------------------------------

fn validate_bfluid01(path: &Path, expected_frame: u32) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < 48 || &bytes[..8] != b"BFLUID01" {
        return Err(format!("{}: bad BFLUID01 magic/header", path.display()));
    }
    if read_u32_le(&bytes, 8)? != 1 {
        return Err(format!("{}: unsupported BFLUID01 version", path.display()));
    }
    let flags = read_u32_le(&bytes, 12)?;
    if flags & !3 != 0 || flags & 1 == 0 {
        return Err(format!(
            "{}: unsupported BFLUID01 flags {flags}",
            path.display()
        ));
    }
    let frame = read_u32_le(&bytes, 16)?;
    if frame != expected_frame {
        return Err(format!(
            "{}: cached frame {frame} != expected {expected_frame}",
            path.display()
        ));
    }
    let raw_len = usize::try_from(read_u64_le(&bytes, 24)?).map_err(|_| "raw len overflow")?;
    let payload = &bytes[48..];
    let digest = blake3::hash(payload);
    if digest.as_bytes()[..16] != bytes[32..48] {
        return Err(format!("{}: BFLUID01 checksum mismatch", path.display()));
    }
    if flags & 2 == 0 && payload.len() != raw_len {
        return Err(format!("{}: BFLUID01 raw length mismatch", path.display()));
    }
    if raw_len < 16 {
        return Err(format!("{}: BFLUID01 payload too small", path.display()));
    }
    Ok(())
}

fn find_bfluid(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("fluid_") && n.ends_with(".bfluid"))
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn bfluid_for(files: &[PathBuf], frame: u32) -> Option<PathBuf> {
    let name = format!("fluid_{frame:06}.bfluid");
    files
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(name.as_str()))
        .cloned()
}

// ---------------------------------------------------------------------------
// GPU-free MBT: bb_t16_physics_fluid
// ---------------------------------------------------------------------------

const TAKE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let take = baku.arg_str("take", "")
    let start = baku.arg_u32("start", 1u32)
    s.frame(start)?
    s.sequence(take, .None)?
}
"#;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum CacheOp {
    CreateTake {
        start: u32,
        frames: u32,
        stride: u32,
        with_mseq: bool,
    },
    CorruptTake {
        kind: u8,
    },
    LoadTake,
    Presets,
    InvalidSolve {
        kind: u32,
        res: i32,
    },
    RpcUnknown,
    BakeInvalid,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TakeModel {
    start: u32,
    frames: u32,
    stride: u32,
    with_mseq: bool,
    flaw: u8,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct CacheState {
    take: Option<TakeModel>,
}

struct CacheApp {
    daemon: Daemon,
    sb: Sandbox,
}

struct CacheModel;

fn script_outcome(out: &ba_tear_bb::CmdOut, expect_ok: bool, label: &str) -> Result<(), Failure> {
    if expect_ok {
        out.expect_ok(label)?;
        return Ok(());
    }
    out.expect_err(label)?;
    let code = out.err_code();
    if code.as_deref() != Some("SCRIPT_ERROR") {
        return Err(Failure::assert(
            label,
            format!("expected SCRIPT_ERROR, got {code:?}\n{}", out.summary()),
        ));
    }
    if format!("{} {}", out.stderr, out.stdout).trim().is_empty() {
        return Err(Failure::assert(label, "empty error output"));
    }
    Ok(())
}

impl AppTest for CacheModel {
    type App = CacheApp;
    type Action = CacheOp;
    type Reply = Value;
    type State = CacheState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t16_physics_fluid".into(),
            description: Some(
                "M-BB-16-2: GPU-free fluid cache/sequence/validation state machine with planted stride-hold fault".into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG_FREE.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t16-mbt-cache")
            .map_err(|e| Failure::assert("M-BB-16-2@open", format!("sandbox: {e:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(SESSION).gpu(false))
            .map_err(|e| Failure::assert("M-BB-16-2@open", format!("daemon: {e}")))?;
        Ok(CacheApp { daemon, sb })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut out = vec![
            Choice::generated(
                "CreateTake",
                g::object([
                    ("op", g::constant("CreateTake")),
                    ("start", g::int(1, 3)),
                    ("frames", g::int(1, 3)),
                    ("stride", g::int(1, 3)),
                    ("with_mseq", g::boolean()),
                ]),
            )
            .weight(9),
            Choice::exact(CacheOp::Presets).weight(2),
            Choice::generated(
                "InvalidSolve",
                g::object([
                    ("op", g::constant("InvalidSolve")),
                    ("kind", g::int(0, 7)),
                    ("res", g::int(-4, 600)),
                ]),
            )
            .weight(4),
            Choice::exact(CacheOp::RpcUnknown).weight(2),
            Choice::exact(CacheOp::BakeInvalid).weight(2),
        ];
        if ctx.state.take.is_some() {
            out.push(Choice::exact(CacheOp::LoadTake).weight(10));
            out.push(
                Choice::generated(
                    "CorruptTake",
                    g::object([("op", g::constant("CorruptTake")), ("kind", g::int(1, 5))]),
                )
                .weight(4),
            );
        }
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let dir = app.sb.path("mbt_take");
        match action {
            CacheOp::CreateTake {
                start,
                frames,
                stride,
                with_mseq,
            } => {
                let start = start.clamp(1, 4);
                let frames = frames.clamp(1, 3);
                let stride = stride.clamp(1, 3);
                let written_flaw = if ctx.bug(BUG_FREE) && stride > 1 {
                    FLAW_STRIDE_BUG
                } else {
                    FLAW_NONE
                };
                write_take(&dir, start, frames, stride, with_mseq, written_flaw)
                    .map_err(|e| Failure::assert("M-BB-16-2@create-take", e))?;
                ctx.state.take = Some(TakeModel {
                    start,
                    frames,
                    stride,
                    with_mseq,
                    flaw: FLAW_NONE,
                });
                Ok(json!({"created": {"start": start, "frames": frames, "stride": stride}}))
            }
            CacheOp::CorruptTake { kind } => {
                let Some(take) = ctx.state.take.clone() else {
                    return Err(Failure::assert(
                        "M-BB-16-2@corrupt",
                        "corrupt without a take",
                    ));
                };
                let flaw = kind.clamp(1, 5);
                write_take(
                    &dir,
                    take.start,
                    take.frames,
                    take.stride,
                    take.with_mseq,
                    flaw,
                )
                .map_err(|e| Failure::assert("M-BB-16-2@corrupt-take", e))?;
                ctx.state.take = Some(TakeModel { flaw, ..take });
                Ok(json!({"corrupted": flaw}))
            }
            CacheOp::LoadTake => {
                let Some(take) = ctx.state.take.clone() else {
                    return Err(Failure::assert("M-BB-16-2@load", "load without a take"));
                };
                let out = app
                    .sb
                    .run_blood_args(SESSION, TAKE_SCRIPT, &["--reset"], &[("take", &pstr(&dir)), ("start", &take.start.to_string())])
                    .map_err(|e| Failure::assert("M-BB-16-2@load-spawn", format!("{e:#}")))?;
                script_outcome(&out, take.flaw == FLAW_NONE, "M-BB-16-2@load")?;
                Ok(json!({"loaded": take.flaw == FLAW_NONE}))
            }
            CacheOp::Presets => {
                let out = app
                    .sb
                    .ba(&["fluid", "presets", "--json"])
                    .map_err(|e| Failure::assert("M-BB-16-2@presets", format!("{e:#}")))?;
                out.expect_ok("M-BB-16-2@presets-ok")?;
                let presets = out
                    .result()
                    .map_err(|e| Failure::assert("M-BB-16-2@presets-json", format!("{e:#}")))?;
                let liquids = presets["liquid_presets"].as_array().map_or(0, Vec::len);
                let gas = presets["gas_presets"].as_array().map_or(0, Vec::len);
                let scenarios = presets["scenarios"].as_array().map_or(0, Vec::len);
                if liquids != 10 || gas != 5 || scenarios != 6 {
                    return Err(Failure::assert(
                        "M-BB-16-2@presets-shape",
                        format!("unexpected preset table: {presets}"),
                    ));
                }
                Ok(json!({"liquid": liquids, "gas": gas, "scenarios": scenarios}))
            }
            CacheOp::InvalidSolve { kind, res } => {
                let out_dir = app.sb.path(format!("mbt_invalid_out_{kind}"));
                let _ = fs::remove_dir_all(&out_dir);
                let scene = if kind == 2 || kind == 6 {
                    "fireball"
                } else {
                    "blood"
                };
                let mut args: Vec<String> = vec![
                    "fluid".into(),
                    "solve".into(),
                    "--scene".into(),
                    scene.into(),
                    "--out-dir".into(),
                    pstr(&out_dir),
                    "--res".into(),
                    res.to_string(),
                ];
                match kind % 8 {
                    0 => args.extend(["--frames".into(), "0".into()]),
                    1 => args.extend(["--format".into(), "vdb".into()]),
                    2 => args.extend(["--format".into(), "bfluid".into()]),
                    3 => args.extend(["--layers".into(), "liquid,liquid".into()]),
                    4 => args.extend(["--surface-scale".into(), "3".into()]),
                    5 => args.extend(["--receivers".into(), "bogus".into()]),
                    6 => args.extend(["--thin-film".into()]),
                    _ => args.extend(["--unknown-flag".into()]),
                }
                let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let out = app
                    .sb
                    .ba(&refs)
                    .map_err(|e| Failure::assert("M-BB-16-2@invalid-spawn", format!("{e:#}")))?;
                out.expect_err("M-BB-16-2@invalid-argv")?;
                if out.code != Some(2) {
                    return Err(Failure::assert(
                        "M-BB-16-2@invalid-exit",
                        format!(
                            "expected exit 2 for {args:?}, got {:?}\n{}",
                            out.code,
                            out.summary()
                        ),
                    ));
                }
                let envelope = out
                    .err_json()
                    .map_err(|e| Failure::assert("M-BB-16-2@invalid-json", format!("{e:#}")))?;
                let code = envelope["error"]["code"].as_str().unwrap_or("");
                if !matches!(code, "PARSE_ERROR" | "VALIDATION_ERROR") {
                    return Err(Failure::assert(
                        "M-BB-16-2@invalid-code",
                        format!("unexpected code {code} for {args:?}"),
                    ));
                }
                if out_dir.exists() {
                    return Err(Failure::assert(
                        "M-BB-16-2@invalid-dir",
                        format!("invalid argv created {}", out_dir.display()),
                    ));
                }
                Ok(json!({"rejected": code}))
            }
            CacheOp::RpcUnknown => {
                let mut client = app
                    .daemon
                    .client()
                    .map_err(|e| Failure::assert("M-BB-16-2@client", e.to_string()))?;
                for cmd in ["fluid.solve", "fluid.presets"] {
                    client
                        .err(
                            "M-BB-16-2@rpc",
                            cmd,
                            json!({}),
                            ba_tear_bb::ErrorCode::UnknownCommand,
                        )
                        .map_err(|f| Failure::assert("M-BB-16-2@rpc", format!("{cmd}: {f:?}")))?;
                }
                Ok(json!({"unknown": ["fluid.solve", "fluid.presets"]}))
            }
            CacheOp::BakeInvalid => {
                let out = app
                    .sb
                    .ba_json(
                        SESSION,
                        "bake.physics",
                        &json!({
                            "kind": "FLUID",
                            "solver": "GPU",
                            "frame_start": 1,
                            "frame_end": 1,
                            "gpu_fluid": {"nope": true, "resolution": [4, 4, 4]},
                        }),
                    )
                    .map_err(|e| Failure::assert("M-BB-16-2@bake-spawn", format!("{e:#}")))?;
                out.expect_err("M-BB-16-2@bake")?;
                let envelope = out
                    .err_json()
                    .map_err(|e| Failure::assert("M-BB-16-2@bake-json", format!("{e:#}")))?;
                if envelope["error"]["code"] != json!("VALIDATION_ERROR") {
                    return Err(Failure::assert(
                        "M-BB-16-2@bake-code",
                        format!("unexpected bake error: {envelope}"),
                    ));
                }
                let errors = envelope["error"]["details"]["errors"]
                    .as_array()
                    .map_or(0, Vec::len);
                if errors == 0 {
                    return Err(Failure::assert(
                        "M-BB-16-2@bake-details",
                        format!("missing details.errors: {envelope}"),
                    ));
                }
                Ok(json!({"bake_errors": errors}))
            }
        }
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}

// ---------------------------------------------------------------------------
// GPU MBT: bb_t16_fluid_gpu
// ---------------------------------------------------------------------------

const GPU_LIQUID_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let vz = baku.arg_f32("vz", 1.5)
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.02, 0.02, 0.02)?
    let _ = s.light(baku.point(500.0, 0.1).at(1.5, -2.0, 2.0))?
    let _ = s.liquid(baku.Fluid {
        look: baku.liquid(.Water),
        min: [-0.3, -0.3, 0.0],
        max: [0.3, 0.3, 0.6],
        grid: [16u32, 16u32, 16u32],
        fps: 24.0f32,
        origin: [0.0, 0.0, 0.2],
        velocity: [0.0, 0.0, vz],
        radius: 0.08,
        first: 0u32,
        last: 1u32,
        particles_per_cell: 4u32,
        max_particles: 3000u32,
        max_whitewater: 128u32,
        couple_snow: false,
    })?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(0.0, -1.3, 0.42).look_at(0.0, 0.0, 0.3) })?
}
"#;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum GpuOp {
    Register { energy: u32 },
    RenderSequence { reverse: bool },
    RenderFrame { frame: u32 },
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct GpuState {
    registered: bool,
    renders: u32,
}

struct GpuApp {
    daemon: Daemon,
    sb: Sandbox,
}

struct GpuModel;

impl AppTest for GpuModel {
    type App = GpuApp;
    type Action = GpuOp;
    type Reply = Value;
    type State = GpuState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t16_fluid_gpu".into(),
            description: Some(
                "M-BB-16-1: tiny GPU live-liquid cache/render/seek lifecycle with planted frozen-frame fault".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG_GPU.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::with_opts(
            "t16-mbt-gpu",
            SandboxOpts {
                gpu: true,
                ..Default::default()
            },
        )
        .map_err(|e| Failure::assert("M-BB-16-1@open", format!("sandbox: {e:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(SESSION).gpu(true))
            .map_err(|e| Failure::assert("M-BB-16-1@open", format!("daemon: {e}")))?;
        Ok(GpuApp { daemon, sb })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut out = vec![
            Choice::generated(
                "Register",
                g::object([("op", g::constant("Register")), ("energy", g::int(0, 2))]),
            )
            .weight(5),
        ];
        if ctx.state.registered {
            out.push(
                Choice::generated(
                    "RenderSequence",
                    g::object([
                        ("op", g::constant("RenderSequence")),
                        ("reverse", g::boolean()),
                    ]),
                )
                .weight(9),
            );
            out.push(
                Choice::generated(
                    "RenderFrame",
                    g::object([("op", g::constant("RenderFrame")), ("frame", g::int(1, 2))]),
                )
                .weight(6),
            );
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
            GpuOp::Register { energy } => {
                for path in find_bfluid(&app.sb.root) {
                    let _ = fs::remove_file(path);
                }
                let vz = 0.8 + (energy % 3) as f32 * 0.4;
                let out = app
                    .sb
                    .run_blood_args(
                        SESSION,
                        GPU_LIQUID_SCRIPT,
                        &["--no-qa", "--reset"],
                        &[("vz", &format!("{vz:.3}"))],
                    )
                    .map_err(|e| Failure::assert("M-BB-16-1@register", format!("{e:#}")))?;
                out.expect_ok("M-BB-16-1@register-ok")?;
                ctx.state.registered = true;
                Ok(json!({"registered": vz}))
            }
            GpuOp::RenderSequence { reverse } => {
                if !ctx.state.registered {
                    return Err(Failure::assert(
                        "M-BB-16-1@seq",
                        "render sequence before registering a liquid",
                    ));
                }
                ctx.state.renders += 1;
                let out_dir = app.sb.path(format!("mbt_seq_{}", ctx.state.renders));
                let frames = if reverse {
                    json!([2, 1])
                } else {
                    json!([1, 2])
                };
                let out = app
                    .sb
                    .ba_json(
                        SESSION,
                        "render.sequence",
                        &json!({
                            "out_dir": pstr(&out_dir),
                            "frames": frames,
                            "engine": "BLENDER_WORKBENCH",
                            "device": "CPU",
                            "width": 32,
                            "height": 32,
                            "samples": 1,
                            "denoise": false,
                            "detail": true,
                        }),
                    )
                    .map_err(|e| Failure::assert("M-BB-16-1@seq-spawn", format!("{e:#}")))?;
                out.expect_ok("M-BB-16-1@seq-ok")?;
                let result = out
                    .result()
                    .map_err(|e| Failure::assert("M-BB-16-1@seq-json", format!("{e:#}")))?;
                if result["frames_rendered"] != json!(2) {
                    return Err(Failure::assert(
                        "M-BB-16-1@seq-count",
                        format!("unexpected frames_rendered: {result}"),
                    ));
                }
                let png1 = out_dir.join("frame_0001.png");
                let png2 = out_dir.join("frame_0002.png");
                let cache = find_bfluid(&app.sb.root);
                let cache1 = bfluid_for(&cache, 1);
                let cache2 = bfluid_for(&cache, 2);
                if ctx.bug(BUG_GPU) {
                    if let (Some(first), Some(second)) = (&cache1, &cache2)
                        && let Ok(bytes) = fs::read(first)
                    {
                        let _ = fs::write(second, bytes);
                    }
                    if let Ok(bytes) = fs::read(&png1) {
                        let _ = fs::write(&png2, bytes);
                    }
                }
                let sha1 = file_sha256(&png1)
                    .map_err(|e| Failure::assert("M-BB-16-1@png1", format!("{e:#}")))?;
                let sha2 = file_sha256(&png2)
                    .map_err(|e| Failure::assert("M-BB-16-1@png2", format!("{e:#}")))?;
                if sha1 == sha2 {
                    return Err(Failure::assert(
                        "M-BB-16-1@seq-frozen",
                        format!("rendered frames are frozen (identical sha {sha1})"),
                    ));
                }
                for frame in [1u32, 2] {
                    let path = bfluid_for(&cache, frame).ok_or_else(|| {
                        Failure::assert(
                            "M-BB-16-1@cache-missing",
                            format!("missing BFLUID01 frame {frame} in {cache:?}"),
                        )
                    })?;
                    if let Err(err) = validate_bfluid01(&path, frame) {
                        return Err(Failure::assert("M-BB-16-1@cache-invalid", err));
                    }
                }
                Ok(json!({"frames": 2}))
            }
            GpuOp::RenderFrame { frame } => {
                if !ctx.state.registered {
                    return Err(Failure::assert(
                        "M-BB-16-1@frame",
                        "render frame before registering a liquid",
                    ));
                }
                let frame = frame.clamp(1, 2);
                ctx.state.renders += 1;
                let png = app.sb.path(format!("mbt_frame_{}.png", ctx.state.renders));
                let out = app
                    .sb
                    .ba_json(
                        SESSION,
                        "render.frame",
                        &json!({
                            "frame": frame,
                            "preset": "workbench",
                            "device": "CPU",
                            "width": 32,
                            "height": 32,
                            "path": pstr(&png),
                            "attach": "none",
                        }),
                    )
                    .map_err(|e| Failure::assert("M-BB-16-1@frame-spawn", format!("{e:#}")))?;
                out.expect_ok("M-BB-16-1@frame-ok")?;
                let len = fs::metadata(&png)
                    .map_err(|e| Failure::assert("M-BB-16-1@frame-file", format!("{e:#}")))?
                    .len();
                if len == 0 {
                    return Err(Failure::assert(
                        "M-BB-16-1@frame-empty",
                        format!("frame {frame} PNG is empty"),
                    ));
                }
                Ok(json!({"frame": frame}))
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
        vec![test(CacheModel)]
    }
}
