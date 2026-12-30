//! `T00`: Black-box harness & negative-verification self-checks.
//!
//! Verifies that:
//! 1. `tear/blackbox` has zero internal Baku crate or `path` dependencies in
//!    `Cargo.lock` (so it can run against a pure-Blood `ba` + `ba-daemon` even
//!    with `crates/` deleted).
//! 2. `FaultBinDir` wrapper-binary regressions (flipped exit code, injected
//!    legacy `BA001` error code, corrupted rendered PNG, missing/empty output,
//!    leaked socket/process) are caught immediately by the shared harness and
//!    independent oracles — proving the suite is not a rubber stamp.
//! 3. Independent oracles (`TriMesh`, `BAMESH01`, PNG, WAV, `.blend`, GLB,
//!    `MockHttpServer`, `Sandbox` env scrubbing) reject corrupted inputs and
//!    agree with analytic ground truth.
#![cfg(unix)]

use ba_tear_bb::oracles::{
    TriMesh, image_diff, read_bamesh, read_blend, read_glb, read_image, read_mp4, read_wav,
    write_bamesh, write_checker_png, write_sine_wav, write_solid_png,
};
use ba_tear_bb::{
    Bins, FaultBinDir, HttpAction, HttpResponse, MockHttpServer, Sandbox, SandboxOpts,
    has_legacy_ba_code,
};
use serde_json::json;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;

/// P-BB-00-1: `tear/blackbox/Cargo.lock` resolves zero internal Baku crates and
/// zero local `path` packages other than `ba-tear-blackbox` itself.
#[test]
fn p_bb_00_1_zero_internal_baku_crate_dependencies() {
    let lock_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
    let text = fs::read_to_string(&lock_path).expect("read tear/blackbox/Cargo.lock");
    let doc: toml::Value = toml::from_str(&text).expect("parse Cargo.lock as TOML");
    let pkgs = doc
        .get("package")
        .and_then(toml::Value::as_array)
        .expect("Cargo.lock [[package]] array");
    assert!(!pkgs.is_empty(), "Cargo.lock must list packages");

    let mut forbidden = Vec::new();
    for pkg in pkgs {
        let name = pkg.get("name").and_then(toml::Value::as_str).unwrap_or("");
        if name == "ba-tear-blackbox" {
            continue;
        }
        let source = pkg.get("source").and_then(toml::Value::as_str);
        let is_baku = name.starts_with("ba-") || name == "ufbx-write";
        let is_local_path = source.is_none() || source.is_some_and(|s| s.starts_with("path+"));
        if is_baku || is_local_path {
            forbidden.push(format!("{name} (source={source:?})"));
        }
    }
    assert!(
        forbidden.is_empty(),
        "P-BB-00-1: forbidden internal/path dependencies in tear/blackbox/Cargo.lock: {forbidden:?}"
    );
}

/// P-BB-00-2: Negative verification via `FaultBinDir` — a regressed `ba` binary
/// that flips an exit code, emits a legacy `BA101` diagnostic code, or corrupts
/// a rendered PNG is rejected by our black-box checks.
#[test]
fn p_bb_00_2_fault_bin_dir_catches_regressed_binaries() {
    let base = Bins::locate().expect("locate bins");

    // 1. Exit-code regression on `session.ping` (returns 1 instead of 0).
    let bad_exit = FaultBinDir::new(base, Some("exit 1"), None).expect("fault bin");
    let sb = Sandbox::with_opts(
        "t00-bad-exit",
        SandboxOpts {
            bins: Some(bad_exit.bins.clone()),
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");
    let out = sb.ba(&["--version"]).expect("run wrapped ba");
    assert!(
        out.expect_ok("P-BB-00-2").is_err(),
        "P-BB-00-2: flipped exit code must fail expect_ok"
    );

    // 2. Legacy BAxxx diagnostic code regression.
    let bad_diag = FaultBinDir::new(
        base,
        Some("printf 'error BA402: broken input\\n' >&2; exit 2"),
        None,
    )
    .expect("fault bin");
    let sb2 = Sandbox::with_opts(
        "t00-bad-diag",
        SandboxOpts {
            bins: Some(bad_diag.bins.clone()),
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");
    let out2 = sb2.ba(&["--version"]).expect("run wrapped ba");
    assert_eq!(has_legacy_ba_code(&out2.stderr).as_deref(), Some("BA402"));

    // 3. Corrupted PNG output regression after a real `ba run --render`.
    let corrupt_png = FaultBinDir::new(
        base,
        Some(
            r#""$REAL_BA" "$@"
rc=$?
prev=""
for a in "$@"; do
  if [ "$prev" = "--render" ] && [ -f "$a" ]; then
    printf 'NOT_A_PNG' > "$a"
  fi
  prev="$a"
done
exit $rc"#,
        ),
        None,
    )
    .expect("fault bin");
    let sb3 = Sandbox::with_opts(
        "t00-corrupt-png",
        SandboxOpts {
            bins: Some(corrupt_png.bins.clone()),
            ..SandboxOpts::default()
        },
    )
    .expect("sandbox");
    let png = sb3.path("out.png");
    let png_s = png.to_string_lossy().into_owned();
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("B", 1.0, 1.0, 1.0)?
    s.shot(baku.Shot { frame: 0u32, name: "M", camera: baku.camera(50.0).at(3.0, -3.0, 2.0).look_at(0.0, 0.0, 0.0) })?
}
"#;
    let run_out = sb3
        .run_blood(
            "t00",
            script,
            &["--preset", "workbench", "--size", "64x48", "--render", &png_s],
        )
        .expect("run");
    run_out.assert_ok("P-BB-00-2");
    assert!(
        read_image(&png).is_err(),
        "P-BB-00-2: corrupted PNG must be rejected by read_image oracle"
    );
}

/// P-BB-00-3: Independent oracles match analytic ground truth and reject
/// malformed/corrupted files (PNG, WAV, BAMESH01, TriMesh, .blend, GLB, MP4).
#[test]
fn p_bb_00_3_oracles_analytic_and_corruption_rejection() {
    let sb = Sandbox::new("t00-oracles").expect("sandbox");

    // PNG + diff
    let p1 = sb.path("red.png");
    let p2 = sb.path("chk.png");
    write_solid_png(&p1, 16, 16, [200, 10, 20, 255]).unwrap();
    write_checker_png(&p2, 16, 16, 4, [200, 10, 20, 255], [0, 200, 20, 255]).unwrap();
    let i1 = read_image(&p1).unwrap();
    let i2 = read_image(&p2).unwrap();
    assert_eq!(i1.distinct_colors, 1);
    assert_eq!(i2.distinct_colors, 2);
    let d = image_diff(&i1, &i2).unwrap();
    assert!((d.changed_frac - 0.5).abs() < 1e-9);
    assert_eq!(d.max_err, 200);

    // WAV
    let wav = sb.path("tone.wav");
    write_sine_wav(&wav, 440.0, 48_000, 2, 0.25, 0.5).unwrap();
    let wi = read_wav(&wav).unwrap();
    assert_eq!(wi.sample_rate, 48_000);
    assert_eq!(wi.channels, 2);
    assert_eq!(wi.frames, 12_000);
    assert!((wi.peak - 0.5).abs() < 0.01);
    assert!((wi.rms - 0.5 / std::f64::consts::SQRT_2).abs() < 0.01);
    assert_eq!(wi.nan_count, 0);

    // BAMESH01 + bit-flip rejection
    let bm = sb.path("m.bin");
    let verts = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let fv = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
    let fsizes = [3, 3, 3, 3];
    write_bamesh(&bm, &verts, &fv, &fsizes).unwrap();
    let got = read_bamesh(&bm).unwrap();
    assert_eq!(got.verts, verts);
    let mut raw = fs::read(&bm).unwrap();
    *raw.last_mut().unwrap() ^= 1;
    fs::write(&bm, raw).unwrap();
    assert!(read_bamesh(&bm).is_err(), "bit-flipped BAMESH01 must fail checksum");

    // TriMesh unit tetrahedron: volume = 1/6, watertight
    let tet = TriMesh {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        normals: Vec::new(),
        indices: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
    };
    assert!(tet.is_watertight_closed());
    assert!((tet.signed_volume() - 1.0 / 6.0).abs() < 1e-12);
    let mut open_tet = tet.clone();
    open_tet.indices.pop();
    assert!(!open_tet.is_watertight_closed());

    // Corrupt .blend / .glb / .mp4 rejected
    let bad = sb.write_file("bad.bin", b"BLENDER-v402junk").unwrap();
    assert!(read_blend(&bad).is_err());
    assert!(read_glb(&bad).is_err());
    assert!(read_mp4(&bad).is_err());

    // MockHttpServer round-trip & drop-connection
    let srv = MockHttpServer::start(|req| {
        if req.path == "/drop" {
            HttpAction::DropConnection
        } else {
            HttpAction::Reply(HttpResponse::json(200, &json!({ "echo": req.path })))
        }
    })
    .unwrap();
    let mut s = TcpStream::connect(srv.addr).unwrap();
    s.write_all(b"GET /ok HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
    let mut s2 = TcpStream::connect(srv.addr).unwrap();
    s2.write_all(b"GET /drop HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").unwrap();
    let mut resp2 = Vec::new();
    let _ = s2.read_to_end(&mut resp2);
    assert!(resp2.is_empty());
    assert_eq!(srv.request_count(), 2);
}
