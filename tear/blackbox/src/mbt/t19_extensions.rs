//! T19 model-based test: pure-Blood ABI v3 extension install, load, op call,
//! state slot mutation, trap/fail recovery, and reset lifecycle against a real daemon.

use ba_tear_bb::{
    AppTest, Choice, Ctx, Daemon, DaemonOpts, ErrorCode, Sandbox, SandboxOpts, gpu_enabled, test,
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "ext_state_drop_write";
const EXT_ID: &str = "demo.min";
const SLOT_ID: &str = "demo.min.slot";
const OP_ECHO: &str = "demo.min.echo";
const OP_COUNTER: &str = "demo.min.counter";
const OP_FAIL: &str = "demo.min.fail";
const OP_TRAP: &str = "demo.min.trap";

const DEMO_MANIFEST: &str = r#"[extension]
schema = "baku.extension/2"
id = "demo.min"
version = "1.0.0"
name = "Minimal Demo"
summary = "Echo op."

[native]
abi_version = 3
library = "min_ext"

[capabilities]
ops = ["demo.min.echo", "demo.min.counter", "demo.min.version", "demo.min.fail", "demo.min.trap"]
state_slots = ["demo.min.slot"]
"#;

const DEMO_PACKAGE: &str = r#"Package {
    name: "demo_min"
    version: "1.0.0"
    toolchain: "0.0.28"
    ffi: Ffi { symbols: ["@indirect", "ba_ext_*", "mine_*"] }
}
"#;

const DEMO_SOURCE: &str = r##"namespace demo_min

pub const ABI_BLOOD: u32 = 3u32
pub const OK: i32 = 0i32
pub const ERR_INVALID_ARG: i32 = 1i32
pub const ERR_INVALID_HANDLE: i32 = 2i32
pub const ERR_ENGINE: i32 = 5i32
pub const ERR_VALIDATION: i32 = 7i32
pub const SLOT_MAGIC: u32 = 0x31545842u32

pub extern service HostRaw {
    @indirect fn lookup(fp: u64, name: [u8]) -> u64;
    @indirect fn reg_meta(fp: u64, reg_ctx: u64, ext_id: [u8], version: [u8], name: [u8], summary: [u8], ext_ctx: u64) -> i32;
    @indirect fn reg_shutdown(fp: u64, reg_ctx: u64, shutdown: u64) -> i32;
    @indirect fn reg_op(fp: u64, reg_ctx: u64, name: [u8], doc: [u8], req_schema_tag: u32, resp_schema_tag: u32, flags: u32, call: u64) -> i32;
    @indirect fn reg_slot(fp: u64, reg_ctx: u64, slot_id: [u8], magic: u32, version: u32, byte_size: u32, default_bytes: u64, validate: u64, blend: u64) -> i32;
    @indirect fn buf_clear(fp: u64, buf: u64) -> i32;
    @indirect fn buf_len(fp: u64, buf: u64) -> u64;
    @indirect fn buf_write(fp: u64, buf: u64, data: [u8]) -> i32;
    @indirect fn buf_patch(fp: u64, buf: u64, offset: u64, data: [u8]) -> i32;
}

pub extern service SelfSyms {
    @c_symbol("mine_shutdown")
    fn shutdown_sym() -> std.ffi.CFn<fn(u64)>;
    @c_symbol("mine_op_echo")
    fn op_echo_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
    @c_symbol("mine_op_counter")
    fn op_counter_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
    @c_symbol("mine_op_version")
    fn op_version_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
    @c_symbol("mine_op_fail")
    fn op_fail_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
    @c_symbol("mine_op_trap")
    fn op_trap_sym() -> std.ffi.CFn<fn(u64, u64, [u8], u64) -> i32>;
    @c_symbol("mine_slot_default")
    fn slot_default_sym() -> std.ffi.CFn<fn(u64, u64) -> i32>;
    @c_symbol("mine_slot_validate")
    fn slot_validate_sym() -> std.ffi.CFn<fn(u64, [u8]) -> i32>;
    @c_symbol("mine_slot_blend")
    fn slot_blend_sym() -> std.ffi.CFn<fn(u64, [u8], [u8], f32, u64) -> i32>;
}

@derive(Copy)
pub struct Addrs {
    pub buf_clear: u64
    pub buf_len: u64
    pub buf_write: u64
    pub buf_patch: u64
}

pub struct ExtBox {
    pub addrs: Addrs
    pub counter: std.sync.Shared<std.sync.Mutex<u64>>
}

priv fn drop_ext(move b: ExtBox) {
    std.sync.Shared.release_mutex<u64>(move b.counter)
}

priv fn push_f32(mut v: Vec<u8>, x: f32) {
    v.push_u32_le(std.f32.to_bits(x))
}

priv fn lookup_addr(host_lookup: u64, name: str) -> u64 needs { HostRaw, std.Unsafe } {
    let nb = std.bytes.of_str(name)
    HostRaw.lookup(host_lookup, nb.view_of())
}

priv fn box_addrs(ctx: u64) -> Option<Addrs> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ExtBox, Addrs>(ctx, |b| -> Addrs { b.addrs })
        if got is .Some(a) {
            return .Some(a)
        }
        if tries >= 10000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn box_bump_counter(ctx: u64) -> Option<u64> {
    loop (tries: u64 = 0u64) {
        let got = std.hot.try_with_box<ExtBox, u64>(ctx, |b| -> u64 {
            let h = b.counter.share()
            let nv = std.sync.Shared.with_mutex<u64, u64>(h, |mut v: u64| -> u64 {
                v = v + 1u64
                v
            })
            std.sync.Shared.release_mutex<u64>(move h)
            nv
        })
        if got is .Some(n) {
            return .Some(n)
        }
        if tries >= 10000000u64 {
            return .None
        }
        continue(tries + 1u64)
    }
}

priv fn out_clear_write(addrs: Addrs, out: u64, data: [u8]) -> i32 needs { HostRaw, std.Unsafe } {
    let st = HostRaw.buf_clear(addrs.buf_clear, out)
    if st != OK {
        return st
    }
    HostRaw.buf_write(addrs.buf_write, out, data)
}

priv fn parse_slot_f32(slot: [u8]) -> Option<f32> {
    if slot.len() != 4u64 {
        return .None
    }
    let bits = std.bytes.load_u32_le(slot, 0u64)
    let v = std.f32.from_bits(bits)
    if !std.f32.is_finite(v) {
        return .None
    }
    .Some(v)
}

priv fn init_impl(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 needs { HostRaw, SelfSyms, std.Unsafe } {
    let _ = assets_dir
    if abi_version != ABI_BLOOD {
        return ERR_INVALID_ARG
    }
    let f_meta = lookup_addr(host_lookup, "ba_ext_reg_meta")
    let f_shutdown = lookup_addr(host_lookup, "ba_ext_reg_shutdown")
    let f_op = lookup_addr(host_lookup, "ba_ext_reg_op")
    let f_slot = lookup_addr(host_lookup, "ba_ext_reg_slot")
    let a = Addrs {
        buf_clear: lookup_addr(host_lookup, "ba_ext_buf_clear")
        buf_len: lookup_addr(host_lookup, "ba_ext_buf_len")
        buf_write: lookup_addr(host_lookup, "ba_ext_buf_write")
        buf_patch: lookup_addr(host_lookup, "ba_ext_buf_patch")
    }
    if f_meta == 0u64 || f_shutdown == 0u64 || f_op == 0u64 || f_slot == 0u64 {
        return ERR_INVALID_ARG
    }
    if a.buf_clear == 0u64 || a.buf_len == 0u64 || a.buf_write == 0u64 || a.buf_patch == 0u64 {
        return ERR_INVALID_ARG
    }
    let s = std.hot.try_box_new_shared<ExtBox>(ExtBox {
        addrs: a
        counter: std.sync.Shared.new_mutex<u64>(0u64)
    })
    let h = 0u64
    match move s {
        .Ok(v) => { h = v },
        .Err(b) => {
            drop_ext(move b)
            return ERR_ENGINE
        }
    }
    if h == 0u64 {
        return ERR_ENGINE
    }
    let st = HostRaw.reg_meta(f_meta, reg_ctx, "demo.min", "1.0.0", "Minimal Demo", "Echo op.", h)
    if st != OK { return st }
    let st = HostRaw.reg_shutdown(f_shutdown, reg_ctx, SelfSyms.shutdown_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_op(f_op, reg_ctx, "demo.min.echo", "Echo request bytes followed by an XOR checksum byte.", 0u32, 0u32, 0u32, SelfSyms.op_echo_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_op(f_op, reg_ctx, "demo.min.counter", "Increment shared mutex counter and return little-endian u64.", 0u32, 0u32, 0u32, SelfSyms.op_counter_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_op(f_op, reg_ctx, "demo.min.version", "Return this extension build version.", 0u32, 0u32, 0u32, SelfSyms.op_version_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_op(f_op, reg_ctx, "demo.min.fail", "Write a UTF-8 diagnostic and return BA_EXT_ERR_VALIDATION.", 0u32, 0u32, 0u32, SelfSyms.op_fail_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_op(f_op, reg_ctx, "demo.min.trap", "Deliberately trap to test the trap firewall.", 0u32, 0u32, 0u32, SelfSyms.op_trap_sym().raw())
    if st != OK { return st }
    let st = HostRaw.reg_slot(f_slot, reg_ctx, "demo.min.slot", SLOT_MAGIC, 1u32, 4u32, SelfSyms.slot_default_sym().raw(), SelfSyms.slot_validate_sym().raw(), SelfSyms.slot_blend_sym().raw())
    if st != OK { return st }
    OK
}

@export("ba_ext_init_blood")
pub fn ba_ext_init_blood(abi_version: u32, assets_dir: [u8], host_lookup: u64, reg_ctx: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw, SelfSyms } {
            init_impl(abi_version, assets_dir, host_lookup, reg_ctx)
        }
    }
}

@export("mine_shutdown")
pub fn mine_shutdown(ctx: u64) {
    let got = std.hot.try_box_into_inner<ExtBox>(ctx)
    match move got {
        .Some(b) => { drop_ext(move b) },
        .None => ()
    }
}

priv fn op_echo_impl(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let _ = scene
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let st = HostRaw.buf_clear(a.buf_clear, out)
    if st != OK { return st }
    let st = HostRaw.buf_write(a.buf_write, out, req)
    if st != OK { return st }
    let sum = 0u8
    for b in req {
        sum = sum ^ b
    }
    let placeholder: [u8; 1] = [0u8]
    let st = HostRaw.buf_write(a.buf_write, out, placeholder)
    if st != OK { return st }
    let total = HostRaw.buf_len(a.buf_len, out)
    if total != req.len() + 1u64 { return ERR_ENGINE }
    let sum_byte: [u8; 1] = [sum]
    HostRaw.buf_patch(a.buf_patch, out, req.len(), sum_byte)
}

@export("mine_op_echo")
pub fn mine_op_echo(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            op_echo_impl(ctx, scene, req, out)
        }
    }
}

priv fn op_counter_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let n = box_bump_counter(ctx) ?? return ERR_INVALID_HANDLE
    let payload = Vec.new<u8>()
    payload.push_u64_le(n)
    out_clear_write(a, out, payload.view_of())
}

@export("mine_op_counter")
pub fn mine_op_counter(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    let _ = scene
    let _ = req
    provide { std.Unsafe } {
        provide { HostRaw } {
            op_counter_impl(ctx, out)
        }
    }
}

priv fn op_version_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let msg = "1.0.0"
    out_clear_write(a, out, msg)
}

@export("mine_op_version")
pub fn mine_op_version(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    let _ = scene
    let _ = req
    provide { std.Unsafe } {
        provide { HostRaw } {
            op_version_impl(ctx, out)
        }
    }
}

priv fn op_fail_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let msg = "demo_min deliberate validation failure"
    let st = out_clear_write(a, out, msg)
    if st != OK { return st }
    ERR_VALIDATION
}

@export("mine_op_fail")
pub fn mine_op_fail(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    let _ = scene
    let _ = req
    provide { std.Unsafe } {
        provide { HostRaw } {
            op_fail_impl(ctx, out)
        }
    }
}

priv fn op_trap_impl() -> i32 {
    assert false
    OK
}

@export("mine_op_trap")
pub fn mine_op_trap(ctx: u64, scene: u64, req: [u8], out: u64) -> i32 {
    let _ = ctx
    let _ = scene
    let _ = req
    let _ = out
    op_trap_impl()
}

priv fn slot_default_impl(ctx: u64, out: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let a = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let payload = Vec.new<u8>()
    push_f32(mut payload, 0.25f32)
    out_clear_write(a, out, payload.view_of())
}

@export("mine_slot_default")
pub fn mine_slot_default(ctx: u64, out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            slot_default_impl(ctx, out)
        }
    }
}

priv fn slot_validate_impl(bytes: [u8]) -> i32 {
    if parse_slot_f32(bytes) is .None {
        return ERR_VALIDATION
    }
    OK
}

@export("mine_slot_validate")
pub fn mine_slot_validate(ctx: u64, bytes: [u8]) -> i32 {
    let _ = ctx
    slot_validate_impl(bytes)
}

priv fn slot_blend_impl(a: [u8], b: [u8], t: f32, out: u64, ctx: u64) -> i32 needs { HostRaw, std.Unsafe } {
    let addrs = box_addrs(ctx) ?? return ERR_INVALID_HANDLE
    let av = match parse_slot_f32(a) {
        .Some(v) => v,
        .None => return ERR_VALIDATION
    }
    let bv = match parse_slot_f32(b) {
        .Some(v) => v,
        .None => return ERR_VALIDATION
    }
    if !std.f32.is_finite(t) {
        return ERR_INVALID_ARG
    }
    let rv = av + (bv - av) * t
    let payload = Vec.new<u8>()
    push_f32(mut payload, rv)
    out_clear_write(addrs, out, payload.view_of())
}

@export("mine_slot_blend")
pub fn mine_slot_blend(ctx: u64, a: [u8], b: [u8], t: f32, out: u64) -> i32 {
    provide { std.Unsafe } {
        provide { HostRaw } {
            slot_blend_impl(a, b, t, out, ctx)
        }
    }
}
"##;

struct Fixtures {
    _tmp: tempfile::TempDir,
    ext_parent: PathBuf,
}

fn lib_filename(library: &str, target: &str) -> String {
    let os = target.split('-').next().unwrap_or("");
    match os {
        "macos" | "darwin" | "ios" => format!("lib{library}.dylib"),
        "windows" => format!("{library}.dll"),
        _ => format!("lib{library}.so"),
    }
}

fn build_fixture() -> Result<Fixtures, String> {
    let bins = ba_tear_bb::Bins::locate().map_err(|e| e.to_string())?;
    let blood = bins
        .blood
        .clone()
        .ok_or_else(|| "blood 0.0.28 compiler not found".to_owned())?;
    let tmp = tempfile::tempdir().map_err(|e| e.to_string())?;
    let cache = tmp.path().join("bcache");
    fs::create_dir_all(&cache).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&cache, fs::Permissions::from_mode(0o700))
            .map_err(|e| e.to_string())?;
    }
    let ext_parent = tmp.path().join("exts");
    let dest = ext_parent.join("demo_min");
    fs::create_dir_all(dest.join("src")).map_err(|e| e.to_string())?;
    fs::write(dest.join("extension.toml"), DEMO_MANIFEST).map_err(|e| e.to_string())?;
    fs::write(dest.join("package.blood"), DEMO_PACKAGE).map_err(|e| e.to_string())?;
    fs::write(dest.join("src/demo_min.blood"), DEMO_SOURCE).map_err(|e| e.to_string())?;
    let target = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let lib_path = dest
        .join("lib")
        .join(&target)
        .join(lib_filename("min_ext", &target));
    fs::create_dir_all(lib_path.parent().expect("lib parent")).map_err(|e| e.to_string())?;
    let out = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            "demo_min",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&lib_path)
        .current_dir(&dest)
        .env_remove("BLOOD_DB")
        .env("BLOOD_TOOLCHAIN", "local")
        .env("BLOOD_CACHE_DIR", &cache)
        .output()
        .map_err(|e| format!("spawn blood build: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "blood build failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    if !lib_path.is_file() {
        return Err(format!("blood build did not produce {}", lib_path.display()));
    }
    Ok(Fixtures {
        _tmp: tmp,
        ext_parent,
    })
}

fn fixture() -> Result<&'static Fixtures, String> {
    static FIXTURE: OnceLock<Result<Fixtures, String>> = OnceLock::new();
    match FIXTURE.get_or_init(build_fixture) {
        Ok(f) => Ok(f),
        Err(e) => Err(e.clone()),
    }
}

fn echo_oracle(req: &[u8]) -> Vec<u8> {
    let mut out = req.to_vec();
    let sum = req.iter().fold(0u8, |acc, b| acc ^ b);
    out.push(sum);
    out
}

fn decode_b64(value: &Value, prop: &str) -> Result<Vec<u8>, Failure> {
    let text = value.as_str().ok_or_else(|| {
        Failure::assert(
            format!("{prop}@b64"),
            format!("expected base64 string, got {value}"),
        )
    })?;
    base64::engine::general_purpose::STANDARD
        .decode(text)
        .map_err(|e| Failure::assert(format!("{prop}@b64"), format!("invalid base64: {e}")))
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Model {
    slot: Option<Vec<u8>>,
    counter: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Echo { data: Vec<u8> },
    Counter,
    SetSlot { milli: i64 },
    GetSlot,
    CallFail,
    CallTrap,
    ResetScene,
}

struct App {
    daemon: Daemon,
    _sb: Sandbox,
}

struct ExtensionLifecycleModel;

impl AppTest for ExtensionLifecycleModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t19_extensions".to_owned(),
            description: Some(
                "M-BB-19-1: pure-Blood ABI v3 extension ops, trap/fail recovery, slot state, and reset"
                    .to_owned(),
            ),
            max_steps: Some(10),
            bug: Some(BUG.to_owned()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<App, Failure> {
        let fx = fixture().map_err(|e| Failure::assert("M-BB-19-1@fixture", e))?;
        let sb = Sandbox::with_opts(
            "t19-mbt",
            SandboxOpts {
                extra_env: vec![(
                    "BA_EXTENSIONS_DIR".to_owned(),
                    fx.ext_parent.to_string_lossy().into_owned(),
                )],
                ..SandboxOpts::default()
            },
        )
        .map_err(|e| Failure::assert("M-BB-19-1@sandbox", e.to_string()))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("t19-mbt"))?;
        let app = App { daemon, _sb: sb };
        let mut c = app.daemon.client()?;
        let list = c.ok("ext.v2.list", json!({}))?;
        let has_ext = list["extensions"]
            .as_array()
            .is_some_and(|a| a.iter().any(|e| e["id"] == json!(EXT_ID)));
        if !has_ext {
            return Err(Failure::assert(
                "M-BB-19-1@list",
                format!("extension {EXT_ID} missing from ext.v2.list: {list}"),
            ));
        }
        Ok(app)
    }

    fn choices(&self, _app: &App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Op>> {
        vec![
            Choice::generated(
                "Echo",
                g::object([
                    ("op", g::constant("Echo")),
                    (
                        "data",
                        g::array(g::int(0, 255)).min_len(0).max_len(24),
                    ),
                ]),
            )
            .weight(5),
            Choice::exact(Op::Counter).weight(4),
            Choice::generated(
                "SetSlot",
                g::object([
                    ("op", g::constant("SetSlot")),
                    ("milli", g::int(-500, 500)),
                ]),
            )
            .weight(6),
            Choice::exact(Op::GetSlot).weight(5),
            Choice::exact(Op::CallFail).weight(3),
            Choice::exact(Op::CallTrap).weight(3),
            Choice::exact(Op::ResetScene).weight(2),
        ]
    }

    fn act(&self, app: &mut App, action: Op, ctx: &mut Ctx<Self::State>) -> Result<Value, Failure> {
        let mut c = app.daemon.client()?;
        match action {
            Op::Echo { data } => {
                let expected = echo_oracle(&data);
                let res = c.ok("ext.v2.call", json!({ "op": OP_ECHO, "bytes": data }))?;
                let got = decode_b64(&res["bytes_b64"], "M-BB-19-1")?;
                if got != expected {
                    return Err(Failure::mismatch("M-BB-19-1@echo", expected, got));
                }
                if res["byte_len"].as_u64() != Some(expected.len() as u64) {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@echo",
                        expected.len() as u64,
                        res["byte_len"].clone(),
                    ));
                }
                let want_hash = blake3::hash(&expected).to_hex().to_string();
                if res["blake3"].as_str() != Some(want_hash.as_str()) {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@echo",
                        want_hash,
                        res["blake3"].clone(),
                    ));
                }
                Ok(res)
            }
            Op::Counter => {
                let res = c.ok(
                    "ext.v2.call",
                    json!({ "op": OP_COUNTER, "bytes": Value::Null }),
                )?;
                let bytes = decode_b64(&res["bytes_b64"], "M-BB-19-1")?;
                if bytes.len() != 8 {
                    return Err(Failure::assert(
                        "M-BB-19-1@counter",
                        format!("counter reply must be 8 bytes, got {}", bytes.len()),
                    ));
                }
                let raw: [u8; 8] = bytes
                    .try_into()
                    .map_err(|_| Failure::assert("M-BB-19-1@counter", "u64 bytes"))?;
                let observed = u64::from_le_bytes(raw);
                let expected = ctx.state.counter + 1;
                ctx.state.counter = expected;
                if observed != expected {
                    return Err(Failure::mismatch("M-BB-19-1@counter", expected, observed));
                }
                Ok(res)
            }
            Op::SetSlot { milli } => {
                let value = (milli as f32) / 100.0;
                let bytes = value.to_le_bytes().to_vec();
                let send_bytes = if ctx.bug(BUG) {
                    let mut wrong = bytes.clone();
                    wrong.copy_from_slice(&0.0f32.to_le_bytes());
                    if wrong == bytes {
                        wrong.copy_from_slice(&1.5f32.to_le_bytes());
                    }
                    wrong
                } else {
                    bytes.clone()
                };
                let res = c.ok(
                    "ext.v2.state_set",
                    json!({ "entity": "", "slot_id": SLOT_ID, "bytes": send_bytes }),
                )?;
                ctx.state.slot = Some(bytes);
                Ok(res)
            }
            Op::GetSlot => {
                let res = c.ok(
                    "ext.v2.state_get",
                    json!({ "entity": "", "slot_id": SLOT_ID }),
                )?;
                match &ctx.state.slot {
                    Some(expected) => {
                        if res["found"] != json!(true) {
                            return Err(Failure::mismatch(
                                "M-BB-19-1@state-slot",
                                json!(true),
                                res["found"].clone(),
                            ));
                        }
                        let got = decode_b64(&res["bytes_b64"], "M-BB-19-1")?;
                        if &got != expected {
                            return Err(Failure::mismatch(
                                "M-BB-19-1@state-slot",
                                expected,
                                got,
                            ));
                        }
                    }
                    None => {
                        if res["found"] != json!(false) {
                            return Err(Failure::mismatch(
                                "M-BB-19-1@state-slot",
                                json!(false),
                                res["found"].clone(),
                            ));
                        }
                        if res["byte_len"].as_u64() != Some(0) {
                            return Err(Failure::mismatch(
                                "M-BB-19-1@state-slot",
                                0u64,
                                res["byte_len"].clone(),
                            ));
                        }
                    }
                }
                Ok(res)
            }
            Op::CallFail => {
                let reply = c.call(
                    "ext.v2.call",
                    json!({ "op": OP_FAIL, "bytes": Value::Null }),
                )?;
                let err = reply
                    .error
                    .clone()
                    .ok_or_else(|| Failure::assert("M-BB-19-1@fail-op", "expected error"))?;
                if err.code != ErrorCode::InvalidState {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@fail-op",
                        ErrorCode::InvalidState.as_str(),
                        err.code.as_str(),
                    ));
                }
                if !err.message.contains("demo_min deliberate validation failure") {
                    return Err(Failure::assert(
                        "M-BB-19-1@fail-op",
                        format!("unexpected failure diagnostic: {}", err.message),
                    ));
                }
                Ok(json!({ "ok": false }))
            }
            Op::CallTrap => {
                let reply = c.call(
                    "ext.v2.call",
                    json!({ "op": OP_TRAP, "bytes": Value::Null }),
                )?;
                let err = reply
                    .error
                    .clone()
                    .ok_or_else(|| Failure::assert("M-BB-19-1@trap-op", "expected error"))?;
                if err.code != ErrorCode::InvalidState {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@trap-op",
                        ErrorCode::InvalidState.as_str(),
                        err.code.as_str(),
                    ));
                }
                if !err.message.contains(OP_TRAP) || !err.message.contains("trapped (code ") {
                    return Err(Failure::assert(
                        "M-BB-19-1@trap-op",
                        format!("unexpected trap diagnostic: {}", err.message),
                    ));
                }
                Ok(json!({ "ok": false }))
            }
            Op::ResetScene => {
                let res = c.ok("session.reset", json!({}))?;
                ctx.state.slot = None;
                Ok(res)
            }
        }
    }

    fn check(&self, app: &App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let mut c = app.daemon.client()?;
        let list = c.ok("ext.v2.list", json!({}))?;
        let has_ext = list["extensions"]
            .as_array()
            .is_some_and(|a| a.iter().any(|e| e["id"] == json!(EXT_ID)));
        if !has_ext {
            return Err(Failure::assert(
                "M-BB-19-1@list",
                format!("extension disappeared from registry: {list}"),
            ));
        }
        let probe = c.ok(
            "ext.v2.call",
            json!({ "op": OP_ECHO, "bytes": [7u8, 8u8, 9u8] }),
        )?;
        let got = decode_b64(&probe["bytes_b64"], "M-BB-19-1")?;
        let want = echo_oracle(&[7, 8, 9]);
        if got != want {
            return Err(Failure::mismatch("M-BB-19-1@echo-probe", want, got));
        }
        let state = c.ok(
            "ext.v2.state_get",
            json!({ "entity": "", "slot_id": SLOT_ID }),
        )?;
        match &ctx.state.slot {
            Some(expected) => {
                if state["found"] != json!(true) {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@state-slot",
                        json!(true),
                        state["found"].clone(),
                    ));
                }
                let observed = decode_b64(&state["bytes_b64"], "M-BB-19-1")?;
                if &observed != expected {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@state-slot",
                        expected,
                        observed,
                    ));
                }
            }
            None => {
                if state["found"] != json!(false) {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@state-slot",
                        json!(false),
                        state["found"].clone(),
                    ));
                }
                if state["byte_len"].as_u64() != Some(0) {
                    return Err(Failure::mismatch(
                        "M-BB-19-1@state-slot",
                        0u64,
                        state["byte_len"].clone(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn observe(&self, _app: &App) -> Value {
        Value::Null
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(ExtensionLifecycleModel)]
}
