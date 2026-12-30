//! T18 — Model-based tests for physics (cloth, softbody, wardrobe/garment
//! declarations, validation and BCLOTH01/point-cache hygiene).
//!
//! - `bb_t18_physics_cloth_hair` (M-BB-18-1, GPU-free): validation/cache state
//!   machine. Failed bake requests must leave snapshot.diff clean and leave no
//!   cache files; `bake.clear` is idempotent; a valid Blood wardrobe declaration
//!   succeeds and re-baselines the scene.
//! - `bb_t18_cloth_gpu` (M-BB-18-2, GPU): cloth pin hold and gravity drape on a
//!   tiny grid; the planted bug solves with inverted gravity (observable fault).

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG_FREE: &str = "validation-mutates-scene";
const BUG_GPU: &str = "cloth-gravity-inverted";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        vec![test(GpuCloth)]
    } else {
        vec![test(PhysicsValidation)]
    }
}

// ---------------------------------------------------------------------------
// M-BB-18-1: GPU-free validation / cache lifecycle state machine
// ---------------------------------------------------------------------------

const SEED: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
    let _ = s.plane("Sheet", 1.0, 1.0)?.at(0.0, 0.0, 1.0)?.vertex_group("Pin", [1.0, 1.0, 0.0, 0.0])?
}
"#;

const LEAK: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Leaked", 0.2, 0.2, 0.2)?
}
"#;

const DECLARE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sheet = s.object("Sheet")?
    let base = baku.garment_material("linen")?
    let _ = s.wardrobe(baku.Wardrobe { garments: [sheet.garment(baku.Fabric.of(base)).pinned("Pin")], last_frame: 2u32 })?
}
"#;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct FreeModel {
    seeded: bool,
    declared: bool,
    failed: u32,
    cleared: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum FreeOp {
    InvalidBake { case: u32, value: i32 },
    Clear,
    Declare,
}

struct FreeApp {
    daemon: Daemon,
    sb: Sandbox,
}

fn stray_cache_files(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(at) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&at) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(path);
            } else if name.ends_with(".bphys")
                || name.ends_with(".bcloth")
                || name.ends_with(".tmp")
                || name.starts_with(".ba-bake-")
            {
                out.push(name);
            }
        }
    }
    out.sort();
    out
}

fn free_invalid_case(case: u32, value: i32) -> (Value, ba_tear_bb::ErrorCode) {
    use ba_tear_bb::ErrorCode;
    match case % 8 {
        0 => (
            json!({"kind": "CLOTH", "gpu_cloth": {"nope": value}}),
            ErrorCode::ValidationError,
        ),
        1 => (
            json!({"kind": "CLOTH", "gpu_cloth": {"preset": "bogus"}}),
            ErrorCode::ValidationError,
        ),
        2 => {
            let r = if value >= 0 { 41 + value } else { value - 1 };
            (
                json!({"kind": "SOFT_BODY", "gpu_softbody": {"resolution": r}}),
                ErrorCode::ValidationError,
            )
        }
        3 => (
            json!({"kind": "SOFT_BODY", "gpu_cloth": {}}),
            ErrorCode::ValidationError,
        ),
        4 => {
            let b = value.abs() % 3 + 1;
            (
                json!({"kind": "CLOTH", "frame_start": b + 3, "frame_end": b}),
                ErrorCode::ValidationError,
            )
        }
        5 => (
            json!({"kind": "CLOTH", "overwrite": 2}),
            ErrorCode::ValidationError,
        ),
        6 => (
            json!({"kind": "CLOTH", "solver": "BLENDER"}),
            ErrorCode::InvalidState,
        ),
        _ => (
            json!({"kind": "CLOTH", "frame_step": 2}),
            ErrorCode::InvalidState,
        ),
    }
}

struct PhysicsValidation;

impl AppTest for PhysicsValidation {
    type App = FreeApp;
    type Action = FreeOp;
    type Reply = Value;
    type State = FreeModel;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t18_physics_cloth_hair".into(),
            description: Some(
                "M-BB-18-1: GPU-free T18 validation, idempotent bake.clear and rollback state machine"
                    .into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG_FREE.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<FreeModel>) -> Result<FreeApp, Failure> {
        let sb = Sandbox::new("t18-mbt")
            .map_err(|e| Failure::assert("M-BB-18-1@open", e.to_string()))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbt18"))?;
        let app = FreeApp { daemon, sb };
        let mut client = app.daemon.client()?;
        let seed = client.ok("program.run", json!({"code": SEED, "include_qa": false}))?;
        if seed["ok"] != json!(true) {
            return Err(Failure::mismatch("M-BB-18-1@seed", true, seed));
        }
        client.ok("snapshot.save", json!({"name": "base"}))?;
        ctx.state.seeded = true;
        Ok(app)
    }

    fn choices(&self, _app: &FreeApp, ctx: &Ctx<FreeModel>) -> Vec<Choice<FreeOp>> {
        let mut out = vec![
            Choice::generated(
                "InvalidBake",
                g::object([
                    ("op", g::constant("InvalidBake")),
                    ("case", g::int(0, 7)),
                    ("value", g::int(-2, 2)),
                ]),
            )
            .weight(8),
            Choice::exact(FreeOp::Clear).weight(5),
        ];
        if !ctx.state.declared {
            out.push(Choice::exact(FreeOp::Declare).weight(4));
        }
        out
    }

    fn act(
        &self,
        app: &mut FreeApp,
        op: FreeOp,
        ctx: &mut Ctx<FreeModel>,
    ) -> Result<Value, Failure> {
        let mut client = app.daemon.client()?;
        match op {
            FreeOp::InvalidBake { case, value } => {
                let (params, expected) = free_invalid_case(case, value);
                let reply = client.call("bake.physics", params)?;
                match &reply.error {
                    Some(e) if e.code == expected => {}
                    _ => {
                        return Err(Failure::mismatch(
                            "M-BB-18-1@invalid-bake",
                            expected.as_str(),
                            reply.raw,
                        ));
                    }
                }
                if ctx.bug(BUG_FREE) {
                    // Real planted fault: the rejected request leaks a scene edit.
                    let leak =
                        client.ok("program.run", json!({"code": LEAK, "include_qa": false}))?;
                    if leak["ok"] != json!(true) {
                        return Err(Failure::mismatch("M-BB-18-1@leak", true, leak));
                    }
                }
                ctx.state.failed += 1;
                Ok(json!({"rejected": expected.as_str()}))
            }
            FreeOp::Clear => {
                let res = client.ok("bake.clear", json!({}))?;
                for key in [
                    "cleared_count",
                    "remaining_baked_point_caches",
                    "error_count",
                ] {
                    if res[key].as_u64() != Some(0) {
                        return Err(Failure::mismatch(
                            format!("M-BB-18-1@clear-{key}"),
                            0,
                            res.get(key).cloned().unwrap_or(Value::Null),
                        ));
                    }
                }
                for key in ["caches", "errors"] {
                    if !res[key].as_array().is_some_and(Vec::is_empty) {
                        return Err(Failure::assert(
                            format!("M-BB-18-1@clear-{key}"),
                            format!("expected empty {key}: {res}"),
                        ));
                    }
                }
                ctx.state.cleared += 1;
                Ok(json!({"cleared": true}))
            }
            FreeOp::Declare => {
                let res =
                    client.ok("program.run", json!({"code": DECLARE, "include_qa": false}))?;
                if res["ok"] != json!(true) {
                    return Err(Failure::mismatch("M-BB-18-1@declare", true, res));
                }
                // A valid declaration is an accepted mutation: re-baseline.
                client.ok("snapshot.save", json!({"name": "base"}))?;
                ctx.state.declared = true;
                Ok(json!({"declared": true}))
            }
        }
    }

    fn check(&self, app: &FreeApp, ctx: &Ctx<FreeModel>) -> Result<(), Failure> {
        if !ctx.state.seeded {
            return Ok(());
        }
        let mut client = app.daemon.client()?;
        let diff = client.ok("snapshot.diff", json!({"name": "base"}))?;
        let summary = &diff["summary"];
        let clean = ["added", "removed", "changed"]
            .iter()
            .all(|key| summary[*key].as_u64() == Some(0));
        if !clean {
            return Err(Failure::mismatch(
                "M-BB-18-1@scene-unchanged",
                json!({"added": 0, "removed": 0, "changed": 0}),
                summary.clone(),
            ));
        }
        if diff["unchanged"].as_u64().unwrap_or(0) == 0 {
            return Err(Failure::assert(
                "M-BB-18-1@scene-unchanged",
                format!("snapshot has no unchanged datablocks: {diff}"),
            ));
        }
        let stray = stray_cache_files(&app.sb.work_dir);
        if !stray.is_empty() {
            return Err(Failure::assert(
                "M-BB-18-1@no-cache-files",
                format!("validation/clear left cache files: {stray:?}"),
            ));
        }
        Ok(())
    }

    fn finish(&self, app: &mut FreeApp, ctx: &mut Ctx<FreeModel>) -> Result<(), Failure> {
        self.check(app, ctx)
    }

    fn daemons<'a>(&self, app: &'a mut FreeApp) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}

// ---------------------------------------------------------------------------
// M-BB-18-2: GPU cloth pin hold / gravity state machine
// ---------------------------------------------------------------------------

const SCRIPT_MBT_CLOTH: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let n = baku.arg_u32("n", 2u32)
    let pin = baku.arg_bool("pin", true)
    let frames = baku.arg_u32("frames", 4u32)
    let grav = baku.arg_f32("grav", -9.81)
    let m = n + 1u32
    let xyz: Vec<f32> = []
    let pins: Vec<f32> = []
    let j = 0u32
    while j < m {
        let i = 0u32
        while i < m {
            let fx = i.to_f32() / n.to_f32() - 0.5
            let fy = j.to_f32() / n.to_f32() - 0.5
            xyz.push(fx)
            xyz.push(fy)
            xyz.push(0.0)
            if pin && i == 0u32 {
                pins.push(1.0)
            } else {
                pins.push(0.0)
            }
            i = i + 1u32
        }
        j = j + 1u32
    }
    let indices: Vec<u32> = []
    let j2 = 0u32
    while j2 < n {
        let i2 = 0u32
        while i2 < n {
            let a = j2 * m + i2
            let b = a + 1u32
            let c = a + m
            let d = c + 1u32
            indices.push(a)
            indices.push(b)
            indices.push(d)
            indices.push(a)
            indices.push(d)
            indices.push(c)
            i2 = i2 + 1u32
        }
        j2 = j2 + 1u32
    }
    let sheet = s.mesh("Sheet", xyz, indices)?.smooth(180.0)?
    let _ = sheet.cloth(baku.Cloth { frames: frames, gravity: [0.0, 0.0, grav], substeps: 12u32 }, pins, [])?
}
"#;

const SCRIPT_MBT_EXPORT_BSG1: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let descriptor = baku.arg_str("descriptor", "")
    let arena = baku.arg_str("arena", "")
    let frame = baku.arg_u32("frame", 0u32)
    s.frame(frame)?
    provide { std.mem.Arena } {
        let desc = try { std.ffi.CStr.from_str(descriptor)? } catch {
            std.Malformed { .. } => fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "bad descriptor path" }
        }
        let arena_c = try { std.ffi.CStr.from_str(arena)? } catch {
            std.Malformed { .. } => fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "bad arena path" }
        }
        baku.scene_export_bsg1(s.handle, desc, arena_c, 64u32, 48u32, 1u32)?
    }
}
"#;

struct Snapshot {
    root: [u8; 32],
    slabs: Vec<([u8; 32], Vec<u8>)>,
}

fn bsg_u32(bytes: &[u8], at: usize, what: &str) -> Result<u32, String> {
    let chunk = bytes
        .get(at..at + 4)
        .ok_or_else(|| format!("BSG1 {what}: truncated u32"))?;
    Ok(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
}

fn bsg_u64(bytes: &[u8], at: usize, what: &str) -> Result<u64, String> {
    let chunk = bytes
        .get(at..at + 8)
        .ok_or_else(|| format!("BSG1 {what}: truncated u64"))?;
    Ok(u64::from_le_bytes([
        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
    ]))
}

fn bsg_hash(bytes: &[u8], at: usize, what: &str) -> Result<[u8; 32], String> {
    let chunk = bytes
        .get(at..at + 32)
        .ok_or_else(|| format!("BSG1 {what}: truncated hash"))?;
    let mut out = [0u8; 32];
    out.copy_from_slice(chunk);
    Ok(out)
}

fn bsg_id(bytes: &[u8], at: usize, what: &str) -> Result<[u8; 16], String> {
    let chunk = bytes
        .get(at..at + 16)
        .ok_or_else(|| format!("BSG1 {what}: truncated id"))?;
    let mut out = [0u8; 16];
    out.copy_from_slice(chunk);
    Ok(out)
}

fn parse_snapshot(descriptor: &[u8], arena: &[u8]) -> Result<Snapshot, String> {
    if descriptor.len() < 128 || &descriptor[..4] != b"BSG1" {
        return Err("bad BSG1 descriptor header".into());
    }
    if bsg_u32(descriptor, 4, "header")? != 1 {
        return Err("unsupported BSG1 descriptor version".into());
    }
    let count = bsg_u32(descriptor, 24, "entry count")? as usize;
    if descriptor.len() != 128 + count * 64 {
        return Err("BSG1 descriptor length mismatch".into());
    }
    let root = bsg_hash(descriptor, 32, "root")?;
    let mut slabs = Vec::with_capacity(count);
    let mut offset = 0usize;
    for index in 0..count {
        let entry = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let hash = bsg_hash(entry, 0, "entry hash")?;
        let byte_len = bsg_u64(entry, 48, "entry byte_len")? as usize;
        let bytes = arena
            .get(offset..offset + byte_len)
            .ok_or_else(|| format!("BSG1 arena truncated at slab {index}"))?;
        slabs.push((hash, bytes.to_vec()));
        let padding = if byte_len == 0 {
            64
        } else {
            (64 - byte_len % 64) % 64
        };
        offset += byte_len + padding;
    }
    Ok(Snapshot { root, slabs })
}

type DirEntry = ([u8; 16], [u8; 32]);

impl Snapshot {
    fn slab(&self, hash: [u8; 32], what: &str) -> Result<&[u8], String> {
        self.slabs
            .iter()
            .find(|(candidate, _)| *candidate == hash)
            .map(|(_, bytes)| bytes.as_slice())
            .ok_or_else(|| format!("BSG1 missing slab for {what}"))
    }

    fn string(&self, hash: [u8; 32], what: &str) -> Result<String, String> {
        let bytes = self.slab(hash, what)?;
        let len = bsg_u32(bytes, 4, what)? as usize;
        let text = bytes
            .get(8..8 + len)
            .ok_or_else(|| format!("BSG1 {what}: truncated string"))?;
        String::from_utf8(text.to_vec()).map_err(|e| format!("BSG1 {what}: {e}"))
    }

    fn directory(&self, hash: [u8; 32], what: &str) -> Result<Vec<DirEntry>, String> {
        if hash == [0u8; 32] {
            return Ok(Vec::new());
        }
        let bytes = self.slab(hash, what)?;
        if !bytes.len().is_multiple_of(48) {
            return Err(format!("BSG1 {what}: bad directory size {}", bytes.len()));
        }
        let mut out = Vec::new();
        for row in bytes.as_chunks::<48>().0 {
            out.push((bsg_id(row, 0, what)?, bsg_hash(row, 16, what)?));
        }
        Ok(out)
    }

    fn mesh_positions(&self, name: &str) -> Result<Vec<[f64; 3]>, String> {
        let root = self.slab(self.root, "root")?;
        if root.len() < 376 {
            return Err("BSG1 root record is short".into());
        }
        let pages = self.slab(bsg_hash(root, 56, "root.pages")?, "root.pages")?;
        if !pages.len().is_multiple_of(32) {
            return Err("BSG1 pages slab size mismatch".into());
        }
        let geometry = self.directory(bsg_hash(root, 88, "root.geometry")?, "geometry")?;
        for page_hash in pages.as_chunks::<32>().0 {
            let mut hash = [0u8; 32];
            hash.copy_from_slice(page_hash);
            if hash == [0u8; 32] {
                continue;
            }
            let page = self.slab(hash, "entity page")?;
            if !page.len().is_multiple_of(48) {
                return Err("BSG1 entity page size mismatch".into());
            }
            for row in page.as_chunks::<48>().0 {
                let entity = self.slab(bsg_hash(row, 16, "entity hash")?, "entity")?;
                if entity.len() < 232 {
                    return Err("BSG1 entity record is short".into());
                }
                let name_hash = bsg_hash(entity, 200, "entity.name")?;
                if name_hash == [0u8; 32] || self.string(name_hash, "entity name")? != name {
                    continue;
                }
                let geom_id = bsg_id(entity, 32, "entity.geometry")?;
                let record_hash = geometry
                    .iter()
                    .find(|(id, _)| *id == geom_id)
                    .map(|(_, hash)| *hash)
                    .ok_or_else(|| format!("BSG1 mesh {geom_id:?} missing"))?;
                let record = self.slab(record_hash, "mesh record")?;
                if record.len() < 336 {
                    return Err("BSG1 mesh record is short".into());
                }
                let vertices = bsg_u32(record, 8, "mesh.vertices")? as usize;
                let positions =
                    self.slab(bsg_hash(record, 16, "mesh.positions")?, "mesh positions")?;
                let positions = positions
                    .get(..vertices.checked_mul(12).ok_or("vertex count overflow")?)
                    .ok_or_else(|| format!("BSG1 {name}: truncated positions"))?;
                let mut out = Vec::with_capacity(vertices);
                for chunk in positions.as_chunks::<12>().0 {
                    let read = |offset: usize| {
                        f64::from(f32::from_le_bytes([
                            chunk[offset],
                            chunk[offset + 1],
                            chunk[offset + 2],
                            chunk[offset + 3],
                        ]))
                    };
                    out.push([read(0), read(4), read(8)]);
                }
                return Ok(out);
            }
        }
        Err(format!("BSG1 snapshot has no mesh named {name}"))
    }
}

/// Export the dressed scene at `frame` as BSG1 and read `Sheet`'s local positions.
fn export_sheet_positions(app: &GpuApp, frame: u32, tag: &str) -> Result<Vec<[f64; 3]>, Failure> {
    let descriptor = app.sb.path(format!("{tag}-f{frame}.bsg1"));
    let arena = app.sb.path(format!("{tag}-f{frame}.arena"));
    let mut client = app.daemon.client()?;
    let res = client.ok(
        "program.run",
        json!({
            "code": SCRIPT_MBT_EXPORT_BSG1,
            "args": [
                format!("descriptor={}", descriptor.to_string_lossy()),
                format!("arena={}", arena.to_string_lossy()),
                format!("frame={frame}")
            ],
            "include_qa": false
        }),
    )?;
    if res["ok"] != json!(true) {
        return Err(Failure::mismatch("M-BB-18-2@export-ok", true, res));
    }
    let descriptor_bytes = std::fs::read(&descriptor)
        .map_err(|e| Failure::assert("M-BB-18-2@read-bsg1", format!("{descriptor:?}: {e}")))?;
    let arena_bytes = std::fs::read(&arena)
        .map_err(|e| Failure::assert("M-BB-18-2@read-bsg1", format!("{arena:?}: {e}")))?;
    let snapshot = parse_snapshot(&descriptor_bytes, &arena_bytes)
        .map_err(|e| Failure::assert("M-BB-18-2@parse-bsg1", e))?;
    snapshot
        .mesh_positions("Sheet")
        .map_err(|e| Failure::assert("M-BB-18-2@mesh", e))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GpuModel {
    solved: bool,
    n: u32,
    pin: bool,
    frame: i64,
}

impl Default for GpuModel {
    fn default() -> Self {
        Self {
            solved: false,
            n: 2,
            pin: true,
            frame: 3,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum GpuOp {
    Solve { n: u32, pin: bool },
}

struct GpuApp {
    daemon: Daemon,
    sb: Sandbox,
}

struct GpuCloth;

impl AppTest for GpuCloth {
    type App = GpuApp;
    type Action = GpuOp;
    type Reply = Value;
    type State = GpuModel;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t18_cloth_gpu".into(),
            description: Some(
                "M-BB-18-2: GPU cloth pin hold, gravity drape and determinism on a tiny grid"
                    .into(),
            ),
            max_steps: Some(6),
            bug: Some(BUG_GPU.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<GpuModel>) -> Result<GpuApp, Failure> {
        let sb = Sandbox::new_gpu("t18-mbt-gpu")
            .map_err(|e| Failure::assert("M-BB-18-2@open", e.to_string()))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbt18gpu").gpu(true))?;
        Ok(GpuApp { daemon, sb })
    }

    fn choices(&self, _app: &GpuApp, _ctx: &Ctx<GpuModel>) -> Vec<Choice<GpuOp>> {
        vec![
            Choice::generated(
                "Solve",
                g::object([
                    ("op", g::constant("Solve")),
                    ("n", g::int(2, 3)),
                    ("pin", g::boolean()),
                ]),
            )
            .weight(8),
        ]
    }

    fn act(&self, app: &mut GpuApp, op: GpuOp, ctx: &mut Ctx<GpuModel>) -> Result<Value, Failure> {
        let GpuOp::Solve { n, pin } = op;
        let mut client = app.daemon.client()?;
        client.ok("session.reset", json!({}))?;
        let grav = if ctx.bug(BUG_GPU) { "9.81" } else { "-9.81" };
        let args = vec![
            format!("n={n}"),
            format!("pin={}", if pin { "true" } else { "false" }),
            "frames=4".into(),
            format!("grav={grav}"),
        ];
        let res = client.ok(
            "program.run",
            json!({"code": SCRIPT_MBT_CLOTH, "args": args, "include_qa": false}),
        )?;
        if res["ok"] != json!(true) {
            return Err(Failure::mismatch("M-BB-18-2@solve-ok", true, res));
        }
        ctx.state.solved = true;
        ctx.state.n = n;
        ctx.state.pin = pin;
        ctx.state.frame = 3;
        Ok(json!({"n": n, "pin": pin}))
    }

    fn check(&self, app: &GpuApp, ctx: &Ctx<GpuModel>) -> Result<(), Failure> {
        debug_assert!(app.sb.gpu, "M-BB-18-2@open: GPU MBT needs a GPU sandbox");
        let model = &ctx.state;
        if !model.solved {
            return Ok(());
        }
        let positions = export_sheet_positions(app, model.frame as u32, "mbt-cloth-last")?;
        if positions.len() != ((model.n + 1) * (model.n + 1)) as usize {
            return Err(Failure::mismatch(
                "M-BB-18-2@vertex-count",
                ((model.n + 1) * (model.n + 1)) as usize,
                positions.len(),
            ));
        }
        for xyz in &positions {
            if !xyz.iter().all(|v| v.is_finite()) {
                return Err(Failure::assert(
                    "M-BB-18-2@finite",
                    format!("non-finite cloth position: {xyz:?}"),
                ));
            }
            if xyz.iter().any(|v| v.abs() > 5.0) {
                return Err(Failure::assert(
                    "M-BB-18-2@bounded",
                    format!("cloth position out of bounds: {xyz:?}"),
                ));
            }
        }
        let side = model.n + 1;
        if model.pin {
            for j in 0..side {
                let idx = (j * side) as usize;
                let rest_y = f64::from(j) / f64::from(model.n) - 0.5;
                let rest = [-0.5_f64, rest_y, 0.0];
                let drift = (0..3)
                    .map(|axis| (positions[idx][axis] - rest[axis]).abs())
                    .fold(0.0_f64, f64::max);
                if drift > 1e-4 {
                    return Err(Failure::mismatch(
                        "M-BB-18-2@pin-hold",
                        "drift <= 0.0001",
                        drift,
                    ));
                }
            }
        }
        let free: Vec<f64> = positions
            .iter()
            .enumerate()
            .filter(|(idx, _)| !(*idx as u32).is_multiple_of(side))
            .map(|(_, p)| p[2])
            .collect();
        if free.is_empty() {
            return Err(Failure::assert(
                "M-BB-18-2@free-verts",
                format!("no free vertices for n={}", model.n),
            ));
        }
        let mean_z = free.iter().sum::<f64>() / free.len() as f64;
        if mean_z >= -0.002 {
            return Err(Failure::mismatch(
                "M-BB-18-2@gravity-fall",
                "free mean z < -0.002",
                mean_z,
            ));
        }
        if mean_z <= -2.0 {
            return Err(Failure::mismatch(
                "M-BB-18-2@bounded",
                "free mean z > -2.0",
                mean_z,
            ));
        }
        Ok(())
    }

    fn finish(&self, app: &mut GpuApp, ctx: &mut Ctx<GpuModel>) -> Result<(), Failure> {
        self.check(app, ctx)
    }

    fn daemons<'a>(&self, app: &'a mut GpuApp) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
