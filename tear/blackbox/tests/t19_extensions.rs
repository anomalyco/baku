//! T19: Pure-Blood ABI v3 extensions, `ba ext` CLI/RPC, guides, discovery,
//! diagnostics, .blend persistence, and restart-to-load-new-build behavior.
#![cfg(unix)]

use ba_tear_bb::{
    Bins, CmdOut, Client, Daemon, DaemonOpts, Sandbox, SandboxOpts, bb_property,
};
use base64::Engine as _;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use tear_pbt::prelude::*;

const EXT_ID: &str = "demo.min";
const SLOT_ID: &str = "demo.min.slot";
const OP_ECHO: &str = "demo.min.echo";
const OP_COUNTER: &str = "demo.min.counter";
const OP_VERSION: &str = "demo.min.version";
const OP_FAIL: &str = "demo.min.fail";
const OP_TRAP: &str = "demo.min.trap";

const GUIDE_BODY: &str = "# Minimal Demo - pure-Blood ABI v3 fixture\nEchoes bytes and mutates binary scene state.\n## Usage\nCall demo.min.echo (token demoext947) from Blood or `ba ext call`.\n";
const PRESETS_BODY: &str = "# Minimal Demo Presets\nSet slot demo.min.slot to 0.25 (token demopreset947).\n";

const DEMO_MANIFEST: &str = r#"[extension]
schema = "baku.extension/2"
id = "__ID__"
version = "__VERSION__"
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
    version: "__VERSION__"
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
    let st = HostRaw.reg_meta(f_meta, reg_ctx, "demo.min", "__VERSION__", "Minimal Demo", "Echo op.", h)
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
    let msg = "__VERSION__"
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
    v1: PathBuf,
    v2: PathBuf,
    missing_symbol: PathBuf,
}

fn lib_filename(library: &str, target: &str) -> String {
    let os = target.split('-').next().unwrap_or("");
    match os {
        "macos" | "darwin" | "ios" => format!("lib{library}.dylib"),
        "windows" => format!("{library}.dll"),
        _ => format!("lib{library}.so"),
    }
}

fn host_target_triple() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

fn chmod_0700(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(path).expect("mkdir cache");
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).expect("chmod cache");
}

fn write_demo_files(dest: &Path, version: &str, id: &str) {
    fs::create_dir_all(dest.join("src")).expect("mkdir src");
    fs::create_dir_all(dest.join("assets")).expect("mkdir assets");
    fs::create_dir_all(dest.join("guides")).expect("mkdir guides");
    let manifest = DEMO_MANIFEST
        .replace("__ID__", id)
        .replace("__VERSION__", version);
    fs::write(dest.join("extension.toml"), manifest).expect("write manifest");
    let package = DEMO_PACKAGE.replace("__VERSION__", version);
    fs::write(dest.join("package.blood"), package).expect("write package");
    let source = DEMO_SOURCE.replace("__VERSION__", version);
    fs::write(dest.join("src/demo_min.blood"), source).expect("write source");
    fs::write(dest.join("assets/marker.bin"), b"demo-marker-v1").expect("write marker");
    fs::write(dest.join("GUIDE.md"), GUIDE_BODY).expect("write guide");
    fs::write(dest.join("guides/presets.md"), PRESETS_BODY).expect("write subguide");
}

fn build_demo_fixture(
    blood: &Path,
    dest: &Path,
    cache: &Path,
    version: &str,
    id: &str,
    wrong_init: bool,
) {
    write_demo_files(dest, version, id);
    if wrong_init {
        let path = dest.join("src/demo_min.blood");
        let source = fs::read_to_string(&path).expect("read source");
        let mutated = source.replace(
            "@export(\"ba_ext_init_blood\")\npub fn ba_ext_init_blood",
            "@export(\"mine_wrong_init\")\npub fn mine_wrong_init",
        );
        assert_ne!(source, mutated, "wrong-init symbol replacement must apply");
        fs::write(&path, mutated).expect("write mutated source");
    }
    let target = host_target_triple();
    let lib_path = dest
        .join("lib")
        .join(&target)
        .join(lib_filename("min_ext", &target));
    fs::create_dir_all(lib_path.parent().expect("lib parent")).expect("mkdir lib");
    let out = Command::new(blood)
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
        .current_dir(dest)
        .env_remove("BLOOD_DB")
        .env("BLOOD_TOOLCHAIN", "local")
        .env("BLOOD_CACHE_DIR", cache)
        .output()
        .unwrap_or_else(|e| panic!("spawn blood build: {e}"));
    assert!(
        out.status.success(),
        "blood build failed for fixture {id}/{version}:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        lib_path.is_file(),
        "blood build did not produce {}",
        lib_path.display()
    );
}

fn fixtures() -> Option<&'static Fixtures> {
    static FIXTURES: OnceLock<Option<Fixtures>> = OnceLock::new();
    FIXTURES
        .get_or_init(|| {
            let blood = Bins::locate().ok()?.blood.clone()?;
            let tmp = tempfile::tempdir().expect("fixture tempdir");
            let cache = tmp.path().join("bcache");
            chmod_0700(&cache);
            let v1 = tmp.path().join("v1");
            let v2 = tmp.path().join("v2");
            let missing_symbol = tmp.path().join("missing_symbol");
            build_demo_fixture(&blood, &v1, &cache, "1.0.0", EXT_ID, false);
            build_demo_fixture(&blood, &v2, &cache, "2.0.0", EXT_ID, false);
            build_demo_fixture(
                &blood,
                &missing_symbol,
                &cache,
                "1.0.0",
                "demo.missing_symbol",
                true,
            );
            Some(Fixtures {
                _tmp: tmp,
                v1,
                v2,
                missing_symbol,
            })
        })
        .as_ref()
}

fn skip_without_blood(prop: &str) {
    eprintln!("skipping {prop}: blood 0.0.28 compiler not found");
}

fn copy_tree(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir copy dst");
    for entry in fs::read_dir(src).expect("read_dir") {
        let entry = entry.expect("dir entry");
        let target = dst.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("copy fixture file");
        }
    }
}

fn make_sandbox(label: &str, ext_parent: Option<&Path>) -> Sandbox {
    let mut extra_env = Vec::new();
    if let Some(parent) = ext_parent {
        extra_env.push((
            "BA_EXTENSIONS_DIR".to_owned(),
            parent.to_string_lossy().into_owned(),
        ));
    }
    Sandbox::with_opts(
        label,
        SandboxOpts {
            extra_env,
            ..SandboxOpts::default()
        },
    )
    .unwrap_or_else(|e| panic!("create sandbox {label}: {e}"))
}

fn daemon_in(sb: &Sandbox, session: &str) -> Daemon {
    Daemon::start_in(sb, DaemonOpts::supervised(session))
        .unwrap_or_else(|e| panic!("start daemon {session}: {e}"))
}

struct RawClient {
    inner: Client,
    token: Option<String>,
}

fn token_for_socket(socket: &Path) -> Option<String> {
    let sessions_dir = socket.parent()?.parent()?.join("sessions");
    for entry in fs::read_dir(sessions_dir).ok()?.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(text) = fs::read_to_string(&p)
            && let Ok(rec) = serde_json::from_str::<ba_tear_bb::SessionRecord>(&text)
            && rec.socket_path == socket
            && !rec.token.is_empty()
        {
            return Some(rec.token);
        }
    }
    None
}

fn client_at(socket: &Path) -> RawClient {
    let token = token_for_socket(socket);
    let inner = Client::connect(socket, token.clone())
        .unwrap_or_else(|e| panic!("connect {}: {e}", socket.display()));
    RawClient { inner, token }
}

fn rpc_frame(c: &mut RawClient, cmd: &str, params: &Value, extensions: Option<&str>) -> Value {
    let mut req = json!({
        "id": "t19-raw",
        "cmd": cmd,
        "params": params,
        "token": c.token,
        "protocol": 6u32,
    });
    if let Some(ext) = extensions {
        req["extensions"] = json!(ext);
    }
    c.inner
        .call_raw(&req)
        .unwrap_or_else(|e| panic!("raw rpc {cmd}: {e}"))
        .unwrap_or_else(|| panic!("raw rpc {cmd}: daemon closed connection"))
}

fn rpc_result(c: &mut RawClient, cmd: &str, params: Value) -> Value {
    let env = rpc_frame(c, cmd, &params, None);
    assert_eq!(env["ok"], json!(true), "{cmd} failed: {env}");
    env["result"].clone()
}

fn rpc_result_with_extensions(
    c: &mut RawClient,
    cmd: &str,
    params: Value,
    extensions: &str,
) -> Value {
    let env = rpc_frame(c, cmd, &params, Some(extensions));
    assert_eq!(env["ok"], json!(true), "{cmd} with extensions failed: {env}");
    env["result"].clone()
}

fn rpc_error(
    c: &mut RawClient,
    cmd: &str,
    params: Value,
    expected: &str,
    prop: &str,
) -> ba_tear_bb::ErrorBody {
    let env = rpc_frame(c, cmd, &params, None);
    assert_eq!(
        env["ok"],
        json!(false),
        "{prop}: expected error for {cmd}({params}), got {env}"
    );
    let code = env["error"]["code"].as_str().unwrap_or("");
    assert_eq!(
        code, expected,
        "{prop}: unexpected error code for {cmd}({params}): {env}"
    );
    let message = env["error"]["message"].as_str().unwrap_or("");
    assert!(
        !message.trim().is_empty(),
        "{prop}: empty error message for {cmd}({params}): {env}"
    );
    let hint = env["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        !hint.trim().is_empty(),
        "{prop}: missing fix_hint for {cmd}({params}): {env}"
    );
    serde_json::from_value(env["error"].clone())
        .unwrap_or_else(|e| panic!("{prop}: decode error body for {cmd}: {e}"))
}

fn decode_b64(value: &Value, prop: &str) -> Vec<u8> {
    let text = value
        .as_str()
        .unwrap_or_else(|| panic!("{prop}: expected base64 string, got {value}"));
    base64::engine::general_purpose::STANDARD
        .decode(text)
        .unwrap_or_else(|e| panic!("{prop}: invalid base64 {text:?}: {e}"))
}

fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn echo_oracle(req: &[u8]) -> Vec<u8> {
    let mut out = req.to_vec();
    let sum = req.iter().fold(0u8, |acc, b| acc ^ b);
    out.push(sum);
    out
}

fn cli_error(out: &CmdOut, expected_code: &str, prop: &str) -> Value {
    let err = out
        .err_json()
        .unwrap_or_else(|e| panic!("{prop}: stderr not JSON: {e}"));
    assert_eq!(err["ok"], json!(false), "{prop}: unexpected error envelope: {err}");
    assert_eq!(
        err["error"]["code"],
        json!(expected_code),
        "{prop}: unexpected CLI error code: {err}"
    );
    err["error"].clone()
}

fn expected_guide_output(dir: &Path, body: &[u8]) -> Vec<u8> {
    let canonical = fs::canonicalize(dir).expect("canonicalize extension dir");
    let mut out = format!("Extension directory: {}\n\n", canonical.display()).into_bytes();
    out.extend_from_slice(body);
    out
}

fn manifest_for(id: &str, abi: u32, library: &str) -> String {
    format!(
        "[extension]\nid = \"{id}\"\nversion = \"1.0.0\"\nname = \"Bad\"\n\n[native]\nabi_version = {abi}\nlibrary = \"{library}\"\n"
    )
}

fn write_text(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    fs::write(path, text).expect("write text");
}

/// P-BB-19-1: Any manifest ABI other than 3 is rejected at load and discovery
/// with an explicit ABI-mismatch diagnostic, and never loads the library.
#[test]
fn p_bb_19_1_manifest_abi_diagnostics_property() {
    let Some(_fx) = fixtures() else {
        skip_without_blood("P-BB-19-1");
        return;
    };
    let sb = make_sandbox("t19-abi-pbt", None);
    let d = daemon_in(&sb, "t19");
    let socket = d.socket().to_path_buf();

    bb_property(
        "P-BB-19-1",
        15,
        gens::u32_range(0..=98),
        |_cx, raw_abi| {
            let actual = if raw_abi >= 3 { raw_abi + 1 } else { raw_abi };
            let dir = tempfile::tempdir_in(&sb.work_dir).expect("tempdir");
            write_text(
                &dir.path().join("extension.toml"),
                &manifest_for("demo.bad_abi", actual, "min_ext"),
            );
            let manifest = dir.path().join("extension.toml");
            let dir_s = dir.path().to_string_lossy().into_owned();
            let mut c = client_at(&socket);
            let body = rpc_error(
                &mut c,
                "ext.v2.load",
                json!({ "path": dir_s }),
                "INVALID_STATE",
                "P-BB-19-1",
            );
            let expected_tail = format!("expected abi_version=3, got {actual}");
            prop_assert!(
                body.message.contains("ABI mismatch in "),
                "P-BB-19-1: missing ABI mismatch prefix: {}",
                body.message
            );
            prop_assert!(
                body.message.contains(&expected_tail),
                "P-BB-19-1: missing expected ABI tail {expected_tail:?} in {}",
                body.message
            );
            let parent_s = manifest
                .parent()
                .expect("parent")
                .to_string_lossy()
                .into_owned();
            let discovered = rpc_error(
                &mut c,
                "ext.v2.discover",
                json!({ "dirs": [parent_s] }),
                "INVALID_STATE",
                "P-BB-19-1",
            );
            prop_assert!(
                discovered.message.contains(&expected_tail),
                "P-BB-19-1: discovery did not report ABI mismatch: {}",
                discovered.message
            );
        },
    )
    .check();
    drop(d);
}

/// P-BB-19-1: Malformed manifests, path confinement violations, and libraries
/// missing `ba_ext_init_blood` all fail with structured diagnostics.
#[test]
fn p_bb_19_1_defective_manifest_symbol_and_confinement() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-1");
        return;
    };
    let sb = make_sandbox("t19-defective", None);
    let d = daemon_in(&sb, "t19");
    let mut c = client_at(d.socket());

    let malformed = sb.write_file("bad/malformed/extension.toml", "[extension\nid = \"x\"\n").unwrap();
    let malformed_s = malformed.to_string_lossy().into_owned();
    let body = rpc_error(
        &mut c,
        "ext.v2.load",
        json!({ "path": malformed_s }),
        "INVALID_STATE",
        "P-BB-19-1",
    );
    assert!(
        body.message.contains("TOML manifest parse error in "),
        "P-BB-19-1: bad TOML diagnostic missing: {}",
        body.message
    );

    let empty_id = sb
        .write_file(
            "bad/empty_id/extension.toml",
            "[extension]\nid = \"  \"\nversion = \"1.0.0\"\n[native]\nabi_version = 3\nlibrary = \"x\"\n",
        )
        .unwrap();
    let body = rpc_error(
        &mut c,
        "ext.v2.load",
        json!({ "path": empty_id.to_string_lossy() }),
        "INVALID_STATE",
        "P-BB-19-1",
    );
    assert!(
        body.message.contains("extension.id must not be empty"),
        "P-BB-19-1: empty id diagnostic missing: {}",
        body.message
    );

    let no_native = sb
        .write_file(
            "bad/no_native/extension.toml",
            "[extension]\nid = \"demo.no_native\"\nversion = \"1.0.0\"\n",
        )
        .unwrap();
    let body = rpc_error(
        &mut c,
        "ext.v2.load",
        json!({ "path": no_native.to_string_lossy() }),
        "INVALID_STATE",
        "P-BB-19-1",
    );
    assert!(
        body.message.contains("missing [native] or [runtime] section"),
        "P-BB-19-1: missing native diagnostic: {}",
        body.message
    );

    let no_lib = sb
        .write_file(
            "bad/no_lib/extension.toml",
            "[extension]\nid = \"demo.no_lib\"\nversion = \"1.0.0\"\n[native]\nabi_version = 3\n",
        )
        .unwrap();
    let body = rpc_error(
        &mut c,
        "ext.v2.load",
        json!({ "path": no_lib.to_string_lossy() }),
        "INVALID_STATE",
        "P-BB-19-1",
    );
    assert!(
        body.message.contains("missing native.library"),
        "P-BB-19-1: missing library diagnostic: {}",
        body.message
    );

    let traversal = sb
        .write_file(
            "bad/traversal/extension.toml",
            "[extension]\nid = \"demo.traversal\"\nversion = \"1.0.0\"\n[native]\nabi_version = 3\nlibrary = \"../escape.so\"\n",
        )
        .unwrap();
    let body = rpc_error(
        &mut c,
        "ext.v2.load",
        json!({ "path": traversal.parent().unwrap().to_string_lossy() }),
        "INVALID_STATE",
        "P-BB-19-1",
    );
    assert!(
        body.message.contains("path confinement violation")
            && body.message.contains("../escape.so"),
        "P-BB-19-1: traversal diagnostic missing: {}",
        body.message
    );

    let missing = fx.missing_symbol.to_string_lossy().into_owned();
    let body = rpc_error(
        &mut c,
        "ext.v2.load",
        json!({ "path": missing }),
        "INVALID_STATE",
        "P-BB-19-1",
    );
    assert!(
        body.message.contains("missing required symbol 'ba_ext_init_blood' in "),
        "P-BB-19-1: missing init symbol diagnostic: {}",
        body.message
    );
    drop(d);
}

/// P-BB-19-1: Discovery honors BA_EXTENSIONS_DIR path-list precedence, project
/// `<project>/.baku/extensions/`, explicit request `extensions` binding
/// (`--extensions` / `BAKU_EXTENSIONS`), and `[runtime]`/`abi`/`library_name` aliases.
#[test]
fn p_bb_19_1_discovery_env_project_explicit_and_aliases() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-1");
        return;
    };
    // BA_EXTENSIONS_DIR path-list: first directory wins for duplicate extension IDs.
    let env_root = tempfile::tempdir().unwrap();
    let first_dir = env_root.path().join("first");
    let second_dir = env_root.path().join("second");
    copy_tree(&fx.v1, &first_dir.join("demo_min"));
    copy_tree(&fx.v2, &second_dir.join("demo_min"));
    let joined = std::env::join_paths([&first_dir, &second_dir]).expect("join path list");
    let sb2 = Sandbox::with_opts(
        "t19-disc-env",
        SandboxOpts {
            extra_env: vec![("BA_EXTENSIONS_DIR".to_owned(), joined.to_string_lossy().into_owned())],
            ..SandboxOpts::default()
        },
    )
    .unwrap();
    let d2 = daemon_in(&sb2, "t19");
    let mut c = client_at(d2.socket());
    let listed = rpc_result(&mut c, "ext.v2.discover", json!({ "dirs": [] }));
    assert_eq!(listed["count"], json!(1), "P-BB-19-1: expected one deduped extension: {listed}");
    assert_eq!(listed["extensions"][0]["id"], json!(EXT_ID));
    assert_eq!(
        listed["extensions"][0]["version"],
        json!("1.0.0"),
        "P-BB-19-1: first BA_EXTENSIONS_DIR entry must win"
    );
    let version = rpc_result(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_VERSION, "bytes": Value::Null }),
    );
    assert_eq!(
        decode_b64(&version["bytes_b64"], "P-BB-19-1"),
        b"1.0.0"
    );
    drop(d2);

    // Project-local .baku/extensions with [runtime] abi/library_name aliases,
    // discovered through the explicit request binding (--extensions / BAKU_EXTENSIONS).
    let sb3 = make_sandbox("t19-disc-project", None);
    let proj_ext = sb3.work_dir.join(".baku/extensions/demo_min");
    copy_tree(&fx.v1, &proj_ext);
    write_text(
        &proj_ext.join("extension.toml"),
        "[extension]\nid = \"demo.min\"\nversion = \"1.0.0\"\nname = \"Minimal Demo\"\nsummary = \"Echo op.\"\n\n[runtime]\nabi = 3\nlibrary_name = \"min_ext\"\n",
    );
    let d3 = daemon_in(&sb3, "t19");
    let mut c3 = client_at(d3.socket());
    let proj_s = sb3.work_dir.to_string_lossy().into_owned();
    let discovered = rpc_result_with_extensions(
        &mut c3,
        "ext.v2.discover",
        json!({ "dirs": [] }),
        &proj_s,
    );
    assert_eq!(discovered["count"], json!(1), "P-BB-19-1: project discovery: {discovered}");
    assert_eq!(discovered["extensions"][0]["id"], json!(EXT_ID));
    assert_eq!(discovered["extensions"][0]["ops"].as_array().map(Vec::len), Some(5));
    let echo = rpc_result(
        &mut c3,
        "ext.v2.call",
        json!({ "op": OP_ECHO, "bytes": [1u8, 2u8, 3u8] }),
    );
    assert_eq!(
        decode_b64(&echo["bytes_b64"], "P-BB-19-1"),
        echo_oracle(&[1, 2, 3]),
        "P-BB-19-1: aliased project extension must execute"
    );
    drop(d3);
}

/// P-BB-19-2: Pure-Blood ABI v3 extension ops, counter increments, explicit
/// validation failure status/detail, trap firewall, and post-trap recovery.
#[test]
fn p_bb_19_2_rpc_ops_fail_trap_and_recovery() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-2");
        return;
    };
    let ext_parent = tempfile::tempdir().unwrap();
    copy_tree(&fx.v1, &ext_parent.path().join("demo_min"));
    let sb = make_sandbox("t19-ops", Some(ext_parent.path()));
    let d = daemon_in(&sb, "t19");
    let mut c = client_at(d.socket());

    let list = rpc_result(&mut c, "ext.v2.list", json!({}));
    assert_eq!(list["count"], json!(1), "P-BB-19-2: list: {list}");
    let info = &list["extensions"][0];
    assert_eq!(info["id"], json!(EXT_ID));
    assert_eq!(info["version"], json!("1.0.0"));
    assert_eq!(info["name"], json!("Minimal Demo"));
    assert_eq!(info["summary"], json!("Echo op."));
    assert!(
        info["library_path"]
            .as_str()
            .is_some_and(|p| Path::new(p).is_file()),
        "P-BB-19-2: library_path must exist on disk: {info}"
    );
    let op_names: Vec<&str> = info["ops"]
        .as_array()
        .expect("ops array")
        .iter()
        .filter_map(|o| o["name"].as_str())
        .collect();
    for expected in [OP_ECHO, OP_COUNTER, OP_VERSION, OP_FAIL, OP_TRAP] {
        assert!(
            op_names.contains(&expected),
            "P-BB-19-2: missing op {expected}: {op_names:?}"
        );
    }
    assert_eq!(info["state_slots"][0]["slot_id"], json!(SLOT_ID));
    assert_eq!(info["state_slots"][0]["byte_size"], json!(4));
    assert_eq!(info["state_slots"][0]["blendable"], json!(true));

    let v = rpc_result(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_VERSION, "bytes": Value::Null }),
    );
    assert_eq!(decode_b64(&v["bytes_b64"], "P-BB-19-2"), b"1.0.0");

    let first = rpc_result(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_COUNTER, "bytes": Value::Null }),
    );
    let second = rpc_result(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_COUNTER, "bytes": Value::Null }),
    );
    let n1 = u64::from_le_bytes(
        decode_b64(&first["bytes_b64"], "P-BB-19-2")
            .try_into()
            .expect("u64 counter bytes"),
    );
    let n2 = u64::from_le_bytes(
        decode_b64(&second["bytes_b64"], "P-BB-19-2")
            .try_into()
            .expect("u64 counter bytes"),
    );
    assert_eq!(n2, n1 + 1, "P-BB-19-2: counter must advance by exactly one");

    let fail = rpc_error(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_FAIL, "bytes": Value::Null }),
        "INVALID_STATE",
        "P-BB-19-2",
    );
    assert!(
        fail.message.contains(OP_FAIL)
            && fail.message.contains("status 7")
            && fail.message.contains("demo_min deliberate validation failure"),
        "P-BB-19-2: nonzero status diagnostic mismatch: {}",
        fail.message
    );

    let trapped = rpc_error(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_TRAP, "bytes": Value::Null }),
        "INVALID_STATE",
        "P-BB-19-2",
    );
    assert!(
        trapped.message.contains(OP_TRAP) && trapped.message.contains("trapped (code "),
        "P-BB-19-2: trap diagnostic mismatch: {}",
        trapped.message
    );

    let after_echo = rpc_result(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_ECHO, "bytes": [9u8, 8u8, 7u8] }),
    );
    assert_eq!(
        decode_b64(&after_echo["bytes_b64"], "P-BB-19-2"),
        echo_oracle(&[9, 8, 7]),
        "P-BB-19-2: echo must recover after trap"
    );
    let after_counter = rpc_result(
        &mut c,
        "ext.v2.call",
        json!({ "op": OP_COUNTER, "bytes": Value::Null }),
    );
    let n3 = u64::from_le_bytes(
        decode_b64(&after_counter["bytes_b64"], "P-BB-19-2")
            .try_into()
            .expect("u64 counter bytes"),
    );
    assert_eq!(
        n3,
        n2 + 1,
        "P-BB-19-2: counter must increment exactly once after fail+trap recovery"
    );
    drop(d);
}

/// P-BB-19-2: Hot-swapping a recompiled extension into a running daemon is rejected as a
/// duplicate; restarting the daemon loads the new build and resets extension process state.
#[test]
fn p_bb_19_2_restart_loads_new_build_and_rejects_hotswap() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-2");
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let exts_v1 = root.path().join("exts_v1");
    let exts_v2 = root.path().join("exts_v2");
    copy_tree(&fx.v1, &exts_v1.join("demo_min"));
    copy_tree(&fx.v2, &exts_v2.join("demo_min"));
    let sb = Sandbox::with_opts(
        "t19-restart",
        SandboxOpts {
            extra_env: vec![(
                "BA_EXTENSIONS_DIR".to_owned(),
                exts_v1.to_string_lossy().into_owned(),
            )],
            ..SandboxOpts::default()
        },
    )
    .unwrap();
    let d1 = daemon_in(&sb, "t19");
    let mut c = client_at(d1.socket());
    let list1 = rpc_result(&mut c, "ext.v2.list", json!({}));
    assert_eq!(list1["extensions"][0]["version"], json!("1.0.0"));
    let v1 = rpc_result(&mut c, "ext.v2.call", json!({ "op": OP_VERSION, "bytes": Value::Null }));
    assert_eq!(decode_b64(&v1["bytes_b64"], "P-BB-19-2"), b"1.0.0");
    let c1 = rpc_result(&mut c, "ext.v2.call", json!({ "op": OP_COUNTER, "bytes": Value::Null }));
    assert_eq!(
        u64::from_le_bytes(decode_b64(&c1["bytes_b64"], "P-BB-19-2").try_into().unwrap()),
        1
    );

    // Same extension directory reload is idempotent.
    let same = rpc_result(
        &mut c,
        "ext.v2.load",
        json!({ "path": exts_v1.join("demo_min").to_string_lossy() }),
    );
    assert_eq!(same["version"], json!("1.0.0"), "P-BB-19-2: idempotent load");

    // A rebuilt v2 at a different path would hot-swap the same extension id.
    let dup = rpc_error(
        &mut c,
        "ext.v2.load",
        json!({ "path": exts_v2.join("demo_min").to_string_lossy() }),
        "INVALID_STATE",
        "P-BB-19-2",
    );
    assert!(
        dup.message.contains("duplicate registration for extension 'demo.min'"),
        "P-BB-19-2: hot-swap duplicate diagnostic missing: {}",
        dup.message
    );
    drop(d1);

    let d2 = Daemon::start_in(
        &sb,
        DaemonOpts::direct("t19-restarted")
            .env("BA_EXTENSIONS_DIR", exts_v2.to_string_lossy().into_owned()),
    )
    .expect("start restarted daemon");
    let mut c2 = client_at(d2.socket());
    let list2 = rpc_result(&mut c2, "ext.v2.list", json!({}));
    assert_eq!(
        list2["extensions"][0]["version"],
        json!("2.0.0"),
        "P-BB-19-2: restart must load new build metadata"
    );
    let v2 = rpc_result(&mut c2, "ext.v2.call", json!({ "op": OP_VERSION, "bytes": Value::Null }));
    assert_eq!(decode_b64(&v2["bytes_b64"], "P-BB-19-2"), b"2.0.0");
    let cnt = rpc_result(&mut c2, "ext.v2.call", json!({ "op": OP_COUNTER, "bytes": Value::Null }));
    assert_eq!(
        u64::from_le_bytes(decode_b64(&cnt["bytes_b64"], "P-BB-19-2").try_into().unwrap()),
        1,
        "P-BB-19-2: restart resets extension process state"
    );
    drop(d2);
}

/// P-BB-19-3: `ba ext call` `--hex` / `--b64` / `--file` and both flag spellings
/// deliver identical decoded bytes and return the exact oracle payload and BLAKE3.
#[test]
fn p_bb_19_3_cli_ext_payload_encodings_property() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-3");
        return;
    };
    let ext_parent = tempfile::tempdir().unwrap();
    copy_tree(&fx.v1, &ext_parent.path().join("demo_min"));
    let sb = make_sandbox("t19-cli-pbt", Some(ext_parent.path()));
    let d = daemon_in(&sb, "t19");
    let _keep_alive = d.socket().to_path_buf();

    bb_property(
        "P-BB-19-3",
        15,
        gens::tuple((
            gens::vec(gens::u8_range(0..=255), 0..=40),
            gens::u8_range(0..=2),
            gens::bool(),
        )),
        |_cx, (req, encoding, equals_style)| {
            let expected = echo_oracle(&req);
            let mut args: Vec<String> = vec!["ext".into(), "call".into(), OP_ECHO.into()];
            match encoding {
                0 => {
                    let hex = hex_encode(&req);
                    if equals_style {
                        args.push(format!("--hex={hex}"));
                    } else {
                        args.push("--hex".into());
                        args.push(hex);
                    }
                }
                1 => {
                    let b64 = base64::engine::general_purpose::STANDARD.encode(&req);
                    if equals_style {
                        args.push(format!("--b64={b64}"));
                    } else {
                        args.push("--b64".into());
                        args.push(b64);
                    }
                }
                _ => {
                    let payload = sb.path("pbt-payload.bin");
                    fs::write(&payload, &req).expect("write payload file");
                    let p = payload.to_string_lossy().into_owned();
                    if equals_style {
                        args.push(format!("--file={p}"));
                    } else {
                        args.push("--file".into());
                        args.push(p);
                    }
                }
            }
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let out = sb
                .ba_session("t19", &arg_refs)
                .unwrap_or_else(|e| panic!("P-BB-19-3: spawn ba ext call: {e}"));
            out.assert_ok("P-BB-19-3");
            let res = out.result().expect("P-BB-19-3: parse ext call result");
            prop_assert_eq!(&res["ok"], &json!(true), "P-BB-19-3: ok");
            prop_assert_eq!(&res["op"], &json!(OP_ECHO), "P-BB-19-3: op");
            prop_assert_eq!(
                res["byte_len"].as_u64(),
                Some(expected.len() as u64),
                "P-BB-19-3: byte_len for req={req:?}"
            );
            let expected_hash = blake3_hex(&expected);
            prop_assert_eq!(
                res["blake3"].as_str(),
                Some(expected_hash.as_str()),
                "P-BB-19-3: blake3 for req={req:?}"
            );
            prop_assert_eq!(
                decode_b64(&res["bytes_b64"], "P-BB-19-3"),
                expected,
                "P-BB-19-3: echoed bytes for req={req:?}"
            );
        },
    )
    .check();
    drop(d);
}

/// P-BB-19-3: Slot state-set/state-get round-trips arbitrary finite f32 little-endian
/// bytes, rejects malformed/non-finite slots, and leaves previous value intact on error.
#[test]
fn p_bb_19_3_ext_state_f32_roundtrip_validation_property() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-3");
        return;
    };
    let ext_parent = tempfile::tempdir().unwrap();
    copy_tree(&fx.v1, &ext_parent.path().join("demo_min"));
    let sb = make_sandbox("t19-state-pbt", Some(ext_parent.path()));
    let d = daemon_in(&sb, "t19");
    let socket = d.socket().to_path_buf();
    let mut c = client_at(&socket);
    let list = rpc_result(&mut c, "ext.v2.list", json!({}));
    assert_eq!(
        list["count"],
        json!(1),
        "P-BB-19-3: extension must load before state validation: {list}"
    );
    assert_eq!(list["extensions"][0]["state_slots"][0]["slot_id"], json!(SLOT_ID));

    bb_property(
        "P-BB-19-3",
        12,
        gens::i32_range(-1_000_000..=1_000_000),
        |_cx, milli| {
            let v = (milli as f32) / 1000.0;
            let bytes = v.to_le_bytes().to_vec();
            let mut c = client_at(&socket);
            let set = rpc_result(
                &mut c,
                "ext.v2.state_set",
                json!({ "entity": "", "slot_id": SLOT_ID, "bytes": bytes }),
            );
            prop_assert_eq!(&set["ok"], &json!(true), "P-BB-19-3: state_set ok");
            prop_assert_eq!(&set["entity"], &json!(""), "P-BB-19-3: state_set entity");
            prop_assert_eq!(&set["slot_id"], &json!(SLOT_ID), "P-BB-19-3: state_set slot");
            prop_assert_eq!(set["byte_len"].as_u64(), Some(4), "P-BB-19-3: byte_len");
            let state_hash = blake3_hex(&bytes);
            prop_assert_eq!(
                set["blake3"].as_str(),
                Some(state_hash.as_str()),
                "P-BB-19-3: state_set blake3"
            );
            let got = rpc_result(
                &mut c,
                "ext.v2.state_get",
                json!({ "entity": "", "slot_id": SLOT_ID }),
            );
            prop_assert_eq!(&got["found"], &json!(true), "P-BB-19-3: state_get found");
            prop_assert_eq!(
                decode_b64(&got["bytes_b64"], "P-BB-19-3"),
                bytes.clone(),
                "P-BB-19-3: state_get bytes"
            );
            // Reject wrong length and NaN/inf, preserving the stored valid bytes.
            for bad in [vec![0u8, 0u8, 0u8], vec![0u8, 0u8, 0xc0u8, 0x7fu8], vec![0u8, 0u8, 0x80u8, 0x7fu8]] {
                let body = rpc_error(
                    &mut c,
                    "ext.v2.state_set",
                    json!({ "entity": "", "slot_id": SLOT_ID, "bytes": bad }),
                    "VALIDATION_ERROR",
                    "P-BB-19-3",
                );
                prop_assert!(
                    !body.message.trim().is_empty(),
                    "P-BB-19-3: validation error must explain rejected slot bytes"
                );
            }
            let still = rpc_result(
                &mut c,
                "ext.v2.state_get",
                json!({ "entity": "", "slot_id": SLOT_ID }),
            );
            prop_assert_eq!(
                decode_b64(&still["bytes_b64"], "P-BB-19-3"),
                bytes,
                "P-BB-19-3: rejected write must leave previous state intact"
            );
        },
    )
    .check();
    drop(d);
}

/// P-BB-19-3: `ba ext` CLI flag/exit-code contract and the full `ext.v2.*` RPC
/// parameter schema (discover/load/list/call/state_get/state_set/eval/panel/overlay).
#[test]
fn p_bb_19_3_cli_ext_flags_exit_codes_and_rpc_contract() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-3");
        return;
    };
    let ext_parent = tempfile::tempdir().unwrap();
    let ext_dir = ext_parent.path().join("demo_min");
    copy_tree(&fx.v1, &ext_dir);
    let sb = make_sandbox("t19-cli", Some(ext_parent.path()));
    let d = daemon_in(&sb, "t19");
    let mut c = client_at(d.socket());

    let cli_list = sb.ba_session("t19", &["ext", "native-list"]).unwrap();
    cli_list.assert_ok("P-BB-19-3");
    let cli_list_v = cli_list.result().unwrap();
    let rpc_list = rpc_result(&mut c, "ext.v2.list", json!({}));
    assert_eq!(
        cli_list_v, rpc_list,
        "P-BB-19-3: CLI native-list must match ext.v2.list"
    );

    // No payload flag means null -> empty request bytes; echo still adds the XOR byte 0.
    let empty = sb
        .ba_session("t19", &["ext", "call", OP_ECHO])
        .expect("ext call no bytes");
    empty.assert_ok("P-BB-19-3");
    let empty_v = empty.result().unwrap();
    assert_eq!(decode_b64(&empty_v["bytes_b64"], "P-BB-19-3"), vec![0u8]);
    assert_eq!(empty_v["byte_len"], json!(1));
    assert_eq!(empty_v["blake3"], json!(blake3_hex(&[0u8])));

    // One-argument state-get targets scene root and reports absent state.
    let absent = sb
        .ba_session("t19", &["ext", "state-get", SLOT_ID])
        .expect("state-get absent");
    absent.assert_ok("P-BB-19-3");
    let absent_v = absent.result().unwrap();
    assert_eq!(absent_v["found"], json!(false));
    assert_eq!(absent_v["entity"], json!(""));
    assert_eq!(absent_v["slot_id"], json!(SLOT_ID));
    assert_eq!(absent_v["byte_len"], json!(0));

    // state-set --hex with explicit empty entity, then state-get reflects exact bytes.
    let one = 1.0f32.to_le_bytes();
    let hex_arg = format!("--hex={}", hex_encode(&one));
    let set = sb
        .ba_session("t19", &["ext", "state-set", "", SLOT_ID, &hex_arg])
        .expect("state-set hex");
    set.assert_ok("P-BB-19-3");
    let set_v = set.result().unwrap();
    assert_eq!(set_v["ok"], json!(true));
    assert_eq!(set_v["byte_len"], json!(4));
    assert_eq!(set_v["blake3"], json!(blake3_hex(&one)));
    let got = sb
        .ba_session("t19", &["ext", "state-get", "", SLOT_ID])
        .expect("state-get root");
    got.assert_ok("P-BB-19-3");
    let got_v = got.result().unwrap();
    assert_eq!(got_v["found"], json!(true));
    assert_eq!(decode_b64(&got_v["bytes_b64"], "P-BB-19-3"), one.to_vec());

    // Invalid slot bytes: CLI exits 2 with VALIDATION_ERROR and state stays unchanged.
    let bad = sb
        .ba_session("t19", &["ext", "state-set", "", SLOT_ID, "--hex", "0000"])
        .expect("state-set invalid");
    bad.assert_exit("P-BB-19-3", 2);
    let err = cli_error(&bad, "VALIDATION_ERROR", "P-BB-19-3");
    assert!(!err["message"].as_str().unwrap_or("").is_empty());
    let still = rpc_result(
        &mut c,
        "ext.v2.state_get",
        json!({ "entity": "", "slot_id": SLOT_ID }),
    );
    assert_eq!(decode_b64(&still["bytes_b64"], "P-BB-19-3"), one.to_vec());

    // Extension validation failure -> exit 5 INVALID_STATE; trap -> exit 5 and recovery.
    let fail = sb
        .ba_session("t19", &["ext", "call", OP_FAIL])
        .expect("ext call fail");
    fail.assert_exit("P-BB-19-3", 5);
    let fail_err = cli_error(&fail, "INVALID_STATE", "P-BB-19-3");
    assert!(
        fail_err["message"]
            .as_str()
            .unwrap_or("")
            .contains("demo_min deliberate validation failure")
    );
    let trap = sb
        .ba_session("t19", &["ext", "call", OP_TRAP])
        .expect("ext call trap");
    trap.assert_exit("P-BB-19-3", 5);
    let trap_err = cli_error(&trap, "INVALID_STATE", "P-BB-19-3");
    assert!(
        trap_err["message"]
            .as_str()
            .unwrap_or("")
            .contains("trapped (code "),
        "P-BB-19-3: trap CLI error: {trap_err}"
    );
    let after = sb
        .ba_session("t19", &["ext", "call", OP_VERSION])
        .expect("ext call version after trap");
    after.assert_ok("P-BB-19-3");
    assert_eq!(
        decode_b64(&after.result().unwrap()["bytes_b64"], "P-BB-19-3"),
        b"1.0.0"
    );

    // Parse errors / usage / invalid payload encodings -> exit 2 JSON errors.
    let bad_cli_args: Vec<Vec<String>> = vec![
        vec!["ext".into()],
        vec!["ext".into(), "bogus".into()],
        vec!["ext".into(), "call".into()],
        vec!["ext".into(), "state-get".into()],
        vec!["ext".into(), "state-set".into(), "onlyone".into()],
        vec!["ext".into(), "call".into(), OP_ECHO.into(), "--hex".into(), "zz".into()],
        vec!["ext".into(), "call".into(), OP_ECHO.into(), "--b64".into(), "not-base64!!".into()],
    ];
    for args in &bad_cli_args {
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = sb.ba_session("t19", &arg_refs).unwrap_or_else(|e| panic!("spawn {args:?}: {e}"));
        out.assert_exit("P-BB-19-3", 2);
        let err = out.err_json().expect("parse error JSON");
        assert_eq!(err["ok"], json!(false), "P-BB-19-3: usage error envelope: {err}");
        assert!(
            err["error"]["code"].as_str().is_some(),
            "P-BB-19-3: usage error code: {err}"
        );
    }

    // ext.v2.discover with extra dirs and ext.v2.load path.
    let discovered = rpc_result(
        &mut c,
        "ext.v2.discover",
        json!({ "dirs": [ext_parent.path().to_string_lossy()] }),
    );
    assert_eq!(discovered["count"], json!(1));
    assert_eq!(discovered["extensions"][0]["id"], json!(EXT_ID));
    let loaded = rpc_result(
        &mut c,
        "ext.v2.load",
        json!({ "path": ext_dir.to_string_lossy() }),
    );
    assert_eq!(loaded["id"], json!(EXT_ID));
    assert_eq!(loaded["version"], json!("1.0.0"));

    // Bytes parameter forms: array, hex string, base64 string, null; invalid forms fail validation.
    let sample = [1u8, 2u8, 3u8];
    let expected = echo_oracle(&sample);
    for bytes_param in [
        json!(sample),
        json!(format!("hex:{}", hex_encode(&sample))),
        json!(base64::engine::general_purpose::STANDARD.encode(sample)),
    ] {
        let res = rpc_result(
            &mut c,
            "ext.v2.call",
            json!({ "op": OP_ECHO, "bytes": bytes_param }),
        );
        assert_eq!(
            decode_b64(&res["bytes_b64"], "P-BB-19-3"),
            expected,
            "P-BB-19-3: bytes param encoding {bytes_param}"
        );
    }
    for (params, needle) in [
        (json!({ "op": OP_ECHO, "bytes": 7u8 }), "binary payload"),
        (json!({ "op": OP_ECHO, "bytes": [300u16] }), "out of range"),
        (json!({ "op": OP_ECHO, "bytes": "hex:abc" }), "even length"),
        (json!({ "op": OP_ECHO, "bytes": "hex:zz" }), "invalid hex digit"),
        (json!({ "op": OP_ECHO, "bytes": "%%%" }), "invalid base64"),
    ] {
        let body = rpc_error(&mut c, "ext.v2.call", params, "VALIDATION_ERROR", "P-BB-19-3");
        assert!(
            body.message.contains(needle),
            "P-BB-19-3: expected {needle:?} in {}",
            body.message
        );
    }

    // Missing required params for every ext.v2 command are VALIDATION_ERROR.
    for (cmd, params, needle) in [
        ("ext.v2.load", json!({}), "requires 'path'"),
        ("ext.v2.call", json!({}), "requires 'op'"),
        ("ext.v2.state_get", json!({}), "requires 'slot_id'"),
        ("ext.v2.state_set", json!({}), "requires 'slot_id'"),
        ("ext.v2.eval", json!({}), "requires 'eval_id'"),
        ("ext.v2.panel", json!({}), "requires 'panel_id'"),
        ("ext.v2.overlay", json!({}), "requires 'overlay_id'"),
    ] {
        let body = rpc_error(&mut c, cmd, params, "VALIDATION_ERROR", "P-BB-19-3");
        assert!(
            body.message.contains(needle),
            "P-BB-19-3: {cmd} missing-param message {:?} lacks {needle:?}",
            body.message
        );
    }
    drop(d);
}

/// P-BB-19-2: A Blood scene script loads/uses the pure-Blood extension through
/// `ba run`, mutates real scene/object state, and the state persists losslessly
/// across `.blend` save and reopen in a fresh daemon.
#[test]
fn p_bb_19_2_blood_script_scene_state_and_blend_reopen() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-2");
        return;
    };
    let sb = make_sandbox("t19-script", None);
    let project_ext = sb.work_dir.join(".baku/extensions/demo_min");
    copy_tree(&fx.v1, &project_ext);
    let d1 = daemon_in(&sb, "t19");
    let script = r#"
use baku

pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let mat = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("ExtBox", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let req = std.bytes.of_str("hello")
    let out = s.ext_call("demo.min.echo", req.view_of())?
    if out.len() != 6u64 || out[0] != 104u8 || out[5] != 98u8 {
        fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
    }
    let payload: [u8; 4] = [0x00u8, 0x00u8, 0x80u8, 0x3fu8]
    s.ext_set_state("ExtBox", "demo.min.slot", payload)?
    let got = s.ext_get_state("ExtBox", "demo.min.slot")?
    if got.len() != 4u64 || got[2] != 0x80u8 || got[3] != 0x3fu8 {
        fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
    }
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(3.0, -3.0, 2.5).look_at(0.0, 0.0, 0.5) })?
}
"#;
    let run = sb
        .run_blood("t19", script, &["--no-qa"])
        .expect("run blood script");
    run.assert_ok("P-BB-19-2");
    let run_v = run.result().expect("blood result JSON");
    assert_eq!(run_v["ok"], json!(true), "P-BB-19-2: ba run result: {run_v}");

    let mut c = client_at(d1.socket());
    let state = rpc_result(
        &mut c,
        "ext.v2.state_get",
        json!({ "entity": "ExtBox", "slot_id": SLOT_ID }),
    );
    assert_eq!(state["found"], json!(true), "P-BB-19-2: ExtBox state: {state}");
    let written = 1.0f32.to_le_bytes().to_vec();
    assert_eq!(
        decode_b64(&state["bytes_b64"], "P-BB-19-2"),
        written,
        "P-BB-19-2: script state bytes"
    );
    let root_state = rpc_result(
        &mut c,
        "ext.v2.state_get",
        json!({ "entity": "", "slot_id": SLOT_ID }),
    );
    assert_eq!(
        root_state["found"],
        json!(false),
        "P-BB-19-2: object state must be independent from scene root"
    );
    let inspected = rpc_result(&mut c, "scene.inspect", json!({ "name_prefix": "ExtBox", "limit": 10 }));
    let has_box = inspected["objects"].as_array().is_some_and(|rows| {
        rows.iter().any(|row| row["name"].as_str() == Some("ExtBox"))
    });
    assert!(has_box, "P-BB-19-2: real scene object missing: {inspected}");

    let blend = sb.path("ext_state.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    let saved = rpc_result(&mut c, "session.save", json!({ "path": blend_s }));
    assert!(
        saved["bytes"].as_u64().is_some_and(|n| n > 0),
        "P-BB-19-2: saved blend bytes: {saved}"
    );
    drop(d1);

    // Fresh daemon process reopens the saved .blend and reads the persisted slot.
    let ext_parent = sb.work_dir.join(".baku/extensions");
    let d2 = Daemon::start_in(
        &sb,
        DaemonOpts::direct("t19-reopen")
            .env("BA_EXTENSIONS_DIR", ext_parent.to_string_lossy().into_owned()),
    )
    .expect("start reopen daemon");
    let mut c2 = client_at(d2.socket());
    let list = rpc_result(&mut c2, "ext.v2.list", json!({}));
    assert_eq!(list["extensions"][0]["id"], json!(EXT_ID));
    let opened = rpc_result(&mut c2, "session.open", json!({ "path": blend_s }));
    assert!(
        opened["object_count"].as_u64().is_some_and(|n| n >= 1),
        "P-BB-19-2: reopened object count: {opened}"
    );
    let reopened = rpc_result(
        &mut c2,
        "ext.v2.state_get",
        json!({ "entity": "ExtBox", "slot_id": SLOT_ID }),
    );
    assert_eq!(
        reopened["found"],
        json!(true),
        "P-BB-19-2: state slot must persist across .blend reopen: {reopened}"
    );
    assert_eq!(
        decode_b64(&reopened["bytes_b64"], "P-BB-19-2"),
        written,
        "P-BB-19-2: persisted slot bytes must be lossless"
    );
    let echo = rpc_result(
        &mut c2,
        "ext.v2.call",
        json!({ "op": OP_ECHO, "bytes": [4u8, 5u8] }),
    );
    assert_eq!(
        decode_b64(&echo["bytes_b64"], "P-BB-19-2"),
        echo_oracle(&[4, 5])
    );
    drop(d2);
}

/// P-BB-19-4: Guide discovery/render/topics/search, live guide updates, missing
/// topic/ext errors, traversal rejection, and built-in non-shadowing.
#[test]
fn p_bb_19_4_guide_render_topics_search_live_update_and_errors() {
    let Some(fx) = fixtures() else {
        skip_without_blood("P-BB-19-4");
        return;
    };
    let sb = make_sandbox("t19-guide", None);
    let project_exts = sb.work_dir.join(".baku/extensions");
    let ext_dir = project_exts.join("demo.min");
    copy_tree(&fx.v1, &ext_dir);

    let baseline_snow = sb.ba(&["guide", "snow"]).expect("baseline guide snow");
    baseline_snow.assert_ok("P-BB-19-4");
    let baseline_snow_bytes = baseline_snow.stdout_bytes.clone();

    let list = sb.ba(&["guide", "--list"]).expect("guide --list");
    list.assert_ok("P-BB-19-4");
    let list_text = String::from_utf8(list.stdout_bytes.clone()).unwrap();
    let section = list_text
        .split_once("Installed extension guides:\n")
        .map(|(_, rest)| rest.to_owned())
        .unwrap_or_else(|| panic!("P-BB-19-4: no extension guide section in {list_text:?}"));
    assert_eq!(
        section,
        "  demo.min  Minimal Demo - pure-Blood ABI v3 fixture (ba guide demo.min)\n",
        "P-BB-19-4: guide --list section"
    );

    let root = sb.ba(&["guide", "demo.min"]).expect("guide root");
    root.assert_ok("P-BB-19-4");
    let expected_root = format!(
        "Extension directory: {}\n\n{GUIDE_BODY}\nTopics (run: ba guide demo.min <topic>): presets\n",
        fs::canonicalize(&ext_dir).unwrap().display()
    );
    assert_eq!(
        String::from_utf8(root.stdout_bytes).unwrap(),
        expected_root,
        "P-BB-19-4: root guide exact bytes"
    );

    let presets = sb
        .ba(&["guide", "demo.min", "presets"])
        .expect("guide presets");
    presets.assert_ok("P-BB-19-4");
    assert_eq!(presets.stdout_bytes, PRESETS_BODY.as_bytes());

    let all = sb.ba(&["guide", "demo.min", "all"]).expect("guide all");
    all.assert_ok("P-BB-19-4");
    let expected_all = format!(
        "Extension directory: {}\n\n{GUIDE_BODY}\n{PRESETS_BODY}",
        fs::canonicalize(&ext_dir).unwrap().display()
    );
    assert_eq!(String::from_utf8(all.stdout_bytes).unwrap(), expected_all);

    // Search hits exact lines across GUIDE.md and guides/*.md with section labels.
    let search_root = sb
        .ba(&["guide", "--search", "demoext947"])
        .expect("guide search root");
    search_root.assert_ok("P-BB-19-4");
    assert_eq!(
        String::from_utf8(search_root.stdout_bytes).unwrap(),
        "ba guide demo.min\textension-guide\tdemo.min:4 [Usage] Call demo.min.echo (token demoext947) from Blood or `ba ext call`.\n"
    );
    let search_topic = sb
        .ba(&["search", "demopreset947"])
        .expect("search topic");
    search_topic.assert_ok("P-BB-19-4");
    assert_eq!(
        String::from_utf8(search_topic.stdout_bytes).unwrap(),
        "ba guide demo.min presets\textension-guide\tdemo.min presets:2 [Minimal Demo Presets] Set slot demo.min.slot to 0.25 (token demopreset947).\n"
    );
    let miss = sb
        .ba(&["guide", "--search", "zzqxjkv991"])
        .expect("search miss");
    assert_eq!(miss.code, Some(3), "P-BB-19-4: unmatched search must exit 3");

    // Missing topic lists valid topics; traversal topics are also unknown.
    for bad in ["nope", "../escape", "guides/presets"] {
        let out = sb
            .ba(&["guide", "demo.min", bad])
            .unwrap_or_else(|e| panic!("guide bad topic {bad}: {e}"));
        out.assert_exit("P-BB-19-4", 2);
        let err = out.err_json().expect("unknown topic JSON");
        assert_eq!(err["error"]["code"], json!("UNKNOWN_COMMAND"));
        assert_eq!(
            err["error"]["message"],
            json!(format!("extension 'demo.min' has no guide topic '{bad}'"))
        );
        assert_eq!(
            err["error"]["fix_hint"],
            json!("Valid topics for demo.min: presets (or all). Run: ba guide demo.min <topic>.")
        );
    }
    let missing_ext = sb.ba(&["guide", "no.such.ext"]).expect("missing ext guide");
    missing_ext.assert_exit("P-BB-19-4", 2);
    let err = missing_ext.err_json().expect("missing ext JSON");
    assert_eq!(err["error"]["code"], json!("UNKNOWN_COMMAND"));
    assert_eq!(
        err["error"]["message"],
        json!("no guide topic or command is named 'no.such.ext'")
    );

    // Live guide updates are visible without restarting anything.
    let updated_body = "# Live Updated\nFresh body.\n";
    fs::write(ext_dir.join("GUIDE.md"), updated_body).unwrap();
    fs::write(ext_dir.join("guides/extra.md"), "# Extra\nExtra topic body.\n").unwrap();
    let updated = sb.ba(&["guide", "demo.min"]).expect("updated guide");
    updated.assert_ok("P-BB-19-4");
    let expected_updated = format!(
        "Extension directory: {}\n\n{updated_body}\nTopics (run: ba guide demo.min <topic>): extra, presets\n",
        fs::canonicalize(&ext_dir).unwrap().display()
    );
    assert_eq!(
        String::from_utf8(updated.stdout_bytes).unwrap(),
        expected_updated,
        "P-BB-19-4: live guide update must be reflected"
    );
    let extra = sb.ba(&["guide", "demo.min", "extra"]).expect("extra topic");
    extra.assert_ok("P-BB-19-4");
    assert_eq!(extra.stdout_bytes, b"# Extra\nExtra topic body.\n");
    let list2 = sb.ba(&["guide", "--list"]).expect("guide list live");
    list2.assert_ok("P-BB-19-4");
    let text2 = String::from_utf8(list2.stdout_bytes).unwrap();
    assert!(
        text2.ends_with("  demo.min  Live Updated (ba guide demo.min)\n"),
        "P-BB-19-4: live summary update missing: {text2:?}"
    );

    // Built-in guide topics are never shadowed by an extension directory of the same name.
    write_text(&project_exts.join("snow/GUIDE.md"), "# SHADOWED\nmust not win\n");
    let shadowed = sb.ba(&["guide", "snow"]).expect("shadow check");
    shadowed.assert_ok("P-BB-19-4");
    assert_eq!(
        shadowed.stdout_bytes, baseline_snow_bytes,
        "P-BB-19-4: built-in guide was shadowed"
    );
}

/// P-BB-19-4: Symlink/path confinement for GUIDE.md and guides/*.md: escaping
/// symlinks are rejected, internal symlinks resolve, and symlinked extension dirs work.
#[test]
fn p_bb_19_4_guide_symlink_and_path_confinement() {
    use std::os::unix::fs::symlink;

    let sb = make_sandbox("t19-guide-symlink", None);
    let project_exts = sb.work_dir.join(".baku/extensions");
    let outside = sb.work_dir.join("outside.md");
    write_text(&outside, "# Secret\noutside root must never leak\n");

    let evil = project_exts.join("evil.ext");
    fs::create_dir_all(&evil).unwrap();
    symlink(&outside, evil.join("GUIDE.md")).unwrap();
    let evil_out = sb.ba(&["guide", "evil.ext"]).expect("evil guide");
    evil_out.assert_exit("P-BB-19-4", 2);
    let evil_err = evil_out.err_json().unwrap();
    assert_eq!(
        evil_err["error"]["message"],
        json!("no guide topic or command is named 'evil.ext'"),
        "P-BB-19-4: escaping GUIDE.md must be rejected"
    );

    let real_ext = sb.work_dir.join("real_ext");
    let good_body = "# Good\nSymlinked extension directory.\n";
    write_text(&real_ext.join("GUIDE.md"), good_body);
    symlink(&real_ext, project_exts.join("good.ext")).unwrap();
    let good_out = sb.ba(&["guide", "good.ext"]).expect("good guide");
    good_out.assert_ok("P-BB-19-4");
    assert_eq!(
        good_out.stdout_bytes,
        expected_guide_output(&real_ext, good_body.as_bytes()),
        "P-BB-19-4: symlinked extension dir must report canonical target root"
    );

    let nested = project_exts.join("nested.ext");
    let nested_body = "# Nested\nSee assets/preset.toml.\n";
    write_text(&nested.join("docs/GUIDE.md"), nested_body);
    symlink(nested.join("docs/GUIDE.md"), nested.join("GUIDE.md")).unwrap();
    let nested_out = sb.ba(&["guide", "nested.ext"]).expect("nested guide");
    nested_out.assert_ok("P-BB-19-4");
    assert_eq!(
        nested_out.stdout_bytes,
        expected_guide_output(&nested, nested_body.as_bytes()),
        "P-BB-19-4: internal symlink must report extension root directory"
    );

    let leak_ext = project_exts.join("leak.ext");
    write_text(&leak_ext.join("GUIDE.md"), "# Leak Ext\nRoot guide.\n");
    fs::create_dir_all(leak_ext.join("guides")).unwrap();
    symlink(&outside, leak_ext.join("guides/leak.md")).unwrap();
    write_text(&leak_ext.join("guides/ok.md"), "# OK\nAllowed topic.\n");
    let leak_out = sb.ba(&["guide", "leak.ext", "leak"]).expect("leak topic");
    leak_out.assert_exit("P-BB-19-4", 2);
    let leak_err = leak_out.err_json().unwrap();
    assert_eq!(
        leak_err["error"]["message"],
        json!("extension 'leak.ext' has no guide topic 'leak'"),
        "P-BB-19-4: escaping subguide must not be readable"
    );
    assert_eq!(
        leak_err["error"]["fix_hint"],
        json!("Valid topics for leak.ext: ok (or all). Run: ba guide leak.ext <topic>.")
    );
}

/// P-BB-19-4: Discovery precedence across BA_EXTENSIONS_DIR path-list entries:
/// the first directory wins for duplicate IDs, deterministically and live per CLI call.
#[test]
fn p_bb_19_4_guide_discovery_precedence_property() {
    let sb = make_sandbox("t19-guide-prec", None);
    let root = sb.work_dir.join("prec");
    for idx in 0..4u32 {
        let dir = root.join(format!("dir{idx}"));
        write_text(
            &dir.join("extension.toml"),
            &format!(
                "[extension]\nid = \"prec.shared\"\nversion = \"1.0.0\"\nsummary = \"Dir{idx}\"\n"
            ),
        );
        write_text(
            &dir.join("GUIDE.md"),
            &format!("# Dir{idx}\nBody {idx}.\n"),
        );
    }

    bb_property(
        "P-BB-19-4",
        10,
        gens::tuple((gens::vec(gens::u32_range(0..=3), 1..=4), gens::bool())),
        |_cx, (indices, use_foreground_prefix)| {
            let mut order: Vec<u32> = Vec::new();
            for idx in indices {
                if !order.contains(&idx) {
                    order.push(idx);
                }
            }
            let dirs: Vec<PathBuf> = order
                .iter()
                .map(|idx| root.join(format!("dir{idx}")))
                .collect();
            let joined = std::env::join_paths(&dirs).expect("join BA_EXTENSIONS_DIR");
            let joined_s = joined.to_string_lossy().into_owned();
            let first = *order.first().expect("non-empty order");
            let body = format!("# Dir{first}\nBody {first}.\n");
            let expected = expected_guide_output(&root.join(format!("dir{first}")), body.as_bytes());
            let out = if use_foreground_prefix {
                sb.ba_env(
                    &["guide", "prec.shared"],
                    &[("BA_EXTENSIONS_DIR", Some(joined_s.as_str()))],
                )
            } else {
                sb.ba_env(
                    &["guide", "PREC.SHARED"],
                    &[("BA_EXTENSIONS_DIR", Some(joined_s.as_str()))],
                )
            }
            .expect("spawn guide precedence");
            out.assert_ok("P-BB-19-4");
            prop_assert_eq!(
                out.stdout_bytes,
                expected,
                "P-BB-19-4: first BA_EXTENSIONS_DIR entry must win for order {:?}",
                order
            );
            let list = sb
                .ba_env(
                    &["guide", "--list"],
                    &[("BA_EXTENSIONS_DIR", Some(joined_s.as_str()))],
                )
                .expect("spawn guide list precedence");
            list.assert_ok("P-BB-19-4");
            let text = String::from_utf8(list.stdout_bytes).expect("utf8 guide list");
            let rest = text
                .split_once("Installed extension guides:\n")
                .map_or_else(String::new, |(_, rest)| rest.to_owned());
            prop_assert_eq!(
                rest,
                format!("  prec.shared  Dir{first} (ba guide prec.shared)\n"),
                "P-BB-19-4: guide list precedence with order {:?}",
                order
            );
        },
    )
    .check();
}

/// P-BB-19-5: Missing Blood extension imports fail before daemon startup with
/// `BLOOD_COMPILE_ERROR`, exact searched-directory diagnostics, and the fix hint.
#[test]
fn p_bb_19_5_missing_blood_extension_import_diagnostics() {
    let sb = make_sandbox("t19-import", None);
    let ext_dir = sb.work_dir.join("custom_exts");
    fs::create_dir_all(&ext_dir).unwrap();
    let ext_dir_s = fs::canonicalize(&ext_dir).unwrap().to_string_lossy().into_owned();
    let script = sb
        .write_file(
            "scripts/missing.blood",
            concat!(
                "use baku;\n",
                "// use commented_out_pkg;\n",
                "/*\n",
                "use block_commented_pkg;\n",
                "*/\n",
                "use missing_widget_pkg;\n",
                "pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
                "    let _ = \"use inside_string_pkg;\";\n",
                "    s.lint()?\n",
                "}\n",
            ),
        )
        .unwrap();
    let script_s = script.to_string_lossy().into_owned();
    let rt_s = sb.runtime_dir.to_string_lossy().into_owned();
    let out = sb
        .ba_env(
            &["--runtime-dir", &rt_s, "--no-start", "run", &script_s],
            &[("BA_EXTENSIONS_DIR", Some(ext_dir_s.as_str()))],
        )
        .expect("spawn ba run missing import");
    out.assert_err("P-BB-19-5");
    assert!(
        out.stdout.trim().is_empty(),
        "P-BB-19-5: unexpected stdout: {:?}",
        out.stdout
    );
    let err = out.err_json().expect("missing import JSON error");
    assert_eq!(err["ok"], json!(false));
    assert_eq!(err["error"]["code"], json!("BLOOD_COMPILE_ERROR"));
    let canonical_cwd = fs::canonicalize(&sb.work_dir).unwrap();
    let expected_msg = format!(
        "error: module/extension package 'missing_widget_pkg' is not installed (imported at {script_s}:6)\n\
         Searched extension directories:\n\
         \x20 - {ext_dir_s}\n\
         \x20 - {}\n\
         \x20 - {}\n\
         Run `ba guide --list` to list installed extension guides, or set BA_EXTENSIONS_DIR to the directory containing the extension.",
        canonical_cwd.join(".baku/extensions").display(),
        sb.data_home.join("baku/extensions").display(),
    );
    assert_eq!(
        err["error"]["message"].as_str().expect("message"),
        expected_msg,
        "P-BB-19-5: missing import message"
    );
    assert_eq!(
        err["error"]["fix_hint"].as_str().expect("fix_hint"),
        "Install the missing extension into ~/.local/share/baku/extensions/ or <project>/.baku/extensions/, or set BA_EXTENSIONS_DIR to its directory. Run `ba guide --list` to inspect installed extensions (or `ba farm ext add <id> --source <path|url>` for farm workers)."
    );
}
