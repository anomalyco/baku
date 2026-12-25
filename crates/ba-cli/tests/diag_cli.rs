//! Integration tests for `ba diag <file_or_dir>` (`BPRF` v1 `.bperf` binary flight recorder reader).

use ba_core::perf_ring::{
    BPRF_VERSION, BperfHeader, FLAG_ANOMALY, FLAG_CACHE_HIT, FLAG_COALESCED, FLAG_ERROR,
    FLAG_POOL_SLOT, FLAG_REGION_FD, FlushTrigger, PerfRole, PerfSpan, encode_fixed_str, kinds,
    write_batch_to_path,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn ba_bin() -> PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}

fn run_ba(args: &[&str]) -> Output {
    Command::new(ba_bin())
        .args(args)
        .env_remove("BAKU_SESSION")
        .env_remove("BA_DAEMON")
        .env_remove("BA_LEGACY_BLENDER")
        .output()
        .expect("spawn ba binary")
}

struct FixturePaths {
    _dir: tempfile::TempDir,
    rt_dir: PathBuf,
    logs_dir: PathBuf,
    ui_path: PathBuf,
    daemon_path: PathBuf,
}

fn build_multiprocess_fixture() -> FixturePaths {
    let dir = tempfile::Builder::new()
        .prefix("baku-diag-cli-test-")
        .tempdir()
        .expect("tempdir");
    let rt_dir = dir.path().join("rt");
    let logs_dir = rt_dir.join("logs");
    fs::create_dir_all(&logs_dir).expect("create logs dir");

    let ui_path = logs_dir.join("perf-ui-studio-demo-1001.bperf");
    let daemon_path = logs_dir.join("perf-daemon-studio-demo-1002.bperf");

    // UI process clock: wall_epoch_ns = 1_700_000_000_000_000_000, mono_base_ns = 1_000_000_000.
    let ui_wall_base: u64 = 1_700_000_000_000_000_000;
    let ui_mono_base: u64 = 1_000_000_000;

    // Daemon started 50 ms later in wall time with a distinct monotonic base (2_000_000_000).
    let daemon_wall_base: u64 = ui_wall_base + 50_000_000;
    let daemon_mono_base: u64 = 2_000_000_000;

    let mut ui_spans = vec![
        // 1) Sub-ms mode switches (`0.085 ms` and `0.142 ms`).
        PerfSpan {
            trace_id: 0,
            req_id: 1,
            start_mono_ns: ui_mono_base + 10_000_000,
            dur_us: 85,
            bytes: 0,
            kind: kinds::UI_MODE_SWITCH,
            role: PerfRole::Ui.as_u8(),
            flags: 0,
            arg0: 1,
            arg1: 0,
            aux: [0; 20],
        }
        .with_aux_str("Edit->Animate"),
        PerfSpan {
            trace_id: 0,
            req_id: 2,
            start_mono_ns: ui_mono_base + 25_000_000,
            dur_us: 142,
            bytes: 0,
            kind: kinds::UI_MODE_SWITCH,
            role: PerfRole::Ui.as_u8(),
            flags: 0,
            arg0: 2,
            arg1: 1,
            aux: [0; 20],
        }
        .with_aux_str("Animate->Render"),
        // 2) Cold and warm `.bmot` cached clip_select transitions.
        PerfSpan {
            trace_id: 0xABCD_0010,
            req_id: 3,
            start_mono_ns: ui_mono_base + 100_000_000,
            dur_us: 2_450,
            bytes: 196_608,
            kind: kinds::UI_CLIP_SELECT,
            role: PerfRole::Ui.as_u8(),
            flags: 0,
            arg0: 196_608,
            arg1: 1,
            aux: [0; 20],
        }
        .with_aux_str("walk_cycle"),
        PerfSpan {
            trace_id: 0,
            req_id: 4,
            start_mono_ns: ui_mono_base + 120_000_000,
            dur_us: 120,
            bytes: 0,
            kind: kinds::UI_CLIP_SELECT,
            role: PerfRole::Ui.as_u8(),
            flags: FLAG_CACHE_HIT,
            arg0: 196_608,
            arg1: 0,
            aux: [0; 20],
        }
        .with_aux_str("walk_cycle"),
    ];

    // 3) 240-frame 60 FPS playback burst (`dt = 16_666_667 ns`, 0 daemon RPCs).
    let playback_origin = ui_mono_base + 200_000_000;
    for i in 0..240u64 {
        ui_spans.push(
            PerfSpan {
                trace_id: 0,
                req_id: 0,
                start_mono_ns: playback_origin + i * 16_666_667,
                dur_us: 750 + ((i as u32 % 5) * 50), // 0.750..=0.950 ms
                bytes: 0,
                kind: kinds::UI_PLAYBACK_FRAME,
                role: PerfRole::Ui.as_u8(),
                flags: 0,
                arg0: i as u32,
                arg1: 0,
                aux: [0; 20],
            }
            .with_aux_str("play_60hz"),
        );
    }

    // 4) Correlated cross-process drag_handle -> daemon.ik_solve -> daemon.bsg1_publish.
    // Wall offset relative to ui_wall_base is +4_500_000_000 ns (4.5 s).
    let drag_wall_offset_ns: u64 = 4_500_000_000;
    let corr_trace_id: u64 = 0x0000_0000_ABCD_0001;
    ui_spans.push(
        PerfSpan {
            trace_id: corr_trace_id,
            req_id: 77,
            start_mono_ns: ui_mono_base + drag_wall_offset_ns,
            dur_us: 1_450,
            bytes: 128,
            kind: kinds::UI_DRAG_HANDLE,
            role: PerfRole::Ui.as_u8(),
            flags: 0,
            arg0: 4,
            arg1: 1,
            aux: [0; 20],
        }
        .with_aux_str("ik_wrist_r"),
    );

    // Custom span kind (0x7F01) to exercise hex fallback formatting.
    ui_spans.push(
        PerfSpan {
            trace_id: 0,
            req_id: 78,
            start_mono_ns: ui_mono_base + drag_wall_offset_ns + 5_000_000,
            dur_us: 64,
            bytes: 64,
            kind: 0x7F01,
            role: PerfRole::Ui.as_u8(),
            flags: FLAG_ERROR,
            arg0: 0,
            arg1: 0,
            aux: [0; 20],
        }
        .with_aux_str("gpu_marker"),
    );

    // Flush main UI shutdown batch + a separate anomaly batch (> 33 ms ui.frame).
    let anom_trace_id: u64 = 0x0000_0000_BAD0_0042;
    let ui_anom_spans = [PerfSpan {
        trace_id: anom_trace_id,
        req_id: 99,
        start_mono_ns: ui_mono_base + drag_wall_offset_ns + 20_000_000,
        dur_us: 44_250,
        bytes: 0,
        kind: kinds::UI_FRAME,
        role: PerfRole::Ui.as_u8(),
        flags: FLAG_ANOMALY,
        arg0: 18,
        arg1: 2,
        aux: [0; 20],
    }
    .with_aux_str("shader_warmup")];

    write_batch_to_path(
        &ui_path,
        PerfRole::Ui,
        FlushTrigger::AnomalyFrame33Ms,
        "studio-demo",
        ui_wall_base,
        ui_mono_base,
        0,
        &ui_anom_spans,
    )
    .expect("write ui anomaly batch");

    write_batch_to_path(
        &ui_path,
        PerfRole::Ui,
        FlushTrigger::Shutdown,
        "studio-demo",
        ui_wall_base,
        ui_mono_base,
        0,
        &ui_spans,
    )
    .expect("write ui shutdown batch");

    // Daemon spans:
    // Because daemon_wall_base = ui_wall_base + 50_000_000, a wall offset of `W` relative
    // to `ui_wall_base` corresponds to `daemon_mono_base + (W - 50_000_000)` in daemon mono ns.
    let daemon_mono_for_ui_offset = |ui_offset_ns: u64| -> u64 {
        daemon_mono_base + (ui_offset_ns - 50_000_000)
    };

    let daemon_spans = [
        // Cold clip_select backend chunk at +100.200 ms (+0.200 ms after UI clip_select).
        PerfSpan {
            trace_id: 0xABCD_0010,
            req_id: 3,
            start_mono_ns: daemon_mono_for_ui_offset(100_200_000),
            dur_us: 1_850,
            bytes: 196_608,
            kind: kinds::DAEMON_BMOT_CHUNK,
            role: PerfRole::Daemon.as_u8(),
            flags: FLAG_COALESCED | FLAG_REGION_FD,
            arg0: 1,
            arg1: 96,
            aux: [0; 20],
        }
        .with_aux_str("walk_cycle"),
        // Correlated IK solve at +0.250 ms after ui.drag_handle.
        PerfSpan {
            trace_id: corr_trace_id,
            req_id: 77,
            start_mono_ns: daemon_mono_for_ui_offset(drag_wall_offset_ns + 250_000),
            dur_us: 620,
            bytes: 4_096,
            kind: kinds::DAEMON_IK_SOLVE,
            role: PerfRole::Daemon.as_u8(),
            flags: 0,
            arg0: 12,
            arg1: 4,
            aux: [0; 20],
        }
        .with_aux_str("ik_wrist_r"),
        // Correlated BSG1 publish at +0.880 ms after ui.drag_handle.
        PerfSpan {
            trace_id: corr_trace_id,
            req_id: 77,
            start_mono_ns: daemon_mono_for_ui_offset(drag_wall_offset_ns + 880_000),
            dur_us: 310,
            bytes: 16_384,
            kind: kinds::DAEMON_BSG1_PUBLISH,
            role: PerfRole::Daemon.as_u8(),
            flags: FLAG_REGION_FD | FLAG_POOL_SLOT,
            arg0: 2,
            arg1: 0,
            aux: [0; 20],
        }
        .with_aux_str("ik_wrist_r"),
    ];

    write_batch_to_path(
        &daemon_path,
        PerfRole::Daemon,
        FlushTrigger::Shutdown,
        "studio-demo",
        daemon_wall_base,
        daemon_mono_base,
        0,
        &daemon_spans,
    )
    .expect("write daemon shutdown batch");

    FixturePaths {
        _dir: dir,
        rt_dir,
        logs_dir,
        ui_path,
        daemon_path,
    }
}

#[test]
fn diag_renders_multiprocess_report_with_sub_ms_highlights_waterfalls_and_anomalies() {
    let fx = build_multiprocess_fixture();

    // Pass parent `rt` directory to verify recursive `.bperf` discovery and deterministic sort.
    let out = run_ba(&["diag", fx.rt_dir.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected exit 0\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.is_empty(), "expected empty stderr, got: {stderr}");
    assert!(
        !stdout.trim_start().starts_with('{'),
        "diag output must be native text, never JSON:\n{stdout}"
    );

    // Section 1: UI role sorts deterministically before Daemon role.
    assert!(stdout.contains("=== 1. Processes & Capture Summary ==="), "{stdout}");
    let ui_pos = stdout
        .find("perf-ui-studio-demo-1001.bperf")
        .expect("ui file row");
    let daemon_pos = stdout
        .find("perf-daemon-studio-demo-1002.bperf")
        .expect("daemon file row");
    assert!(
        ui_pos < daemon_pos,
        "PerfRole::Ui should sort before PerfRole::Daemon:\n{stdout}"
    );
    assert!(
        stdout.contains("anomaly_frame_gt_33ms,shutdown"),
        "expected combined triggers on UI capture:\n{stdout}"
    );

    // Section 2: Sub-millisecond 3-decimal formatting, custom hex span kind, and Key Interaction Highlights.
    assert!(
        stdout.contains("=== 2. Latency & Throughput Breakdown by Span Kind ==="),
        "{stdout}"
    );
    assert!(stdout.contains("0x7F01"), "expected hex custom kind:\n{stdout}");
    assert!(
        stdout.contains("--- Key Interaction Highlights ---"),
        "{stdout}"
    );
    assert!(
        stdout.contains("Edit->Animate | dur=0.085 ms | rpcs=0"),
        "expected sub-ms mode_switch highlight:\n{stdout}"
    );
    assert!(
        stdout.contains("Animate->Render | dur=0.142 ms | rpcs=1"),
        "expected second mode_switch highlight:\n{stdout}"
    );
    assert!(
        stdout.contains("walk_cycle | dur=2.450 ms | blob_bytes=196608 | COLD"),
        "expected COLD clip_select highlight:\n{stdout}"
    );
    assert!(
        stdout.contains("walk_cycle | dur=0.120 ms | blob_bytes=196608 | CACHE_HIT"),
        "expected warm CACHE_HIT clip_select highlight:\n{stdout}"
    );
    assert!(
        stdout.contains("frames=240 | fps=60.00") && stdout.contains("| rpcs=0"),
        "expected 240-frame 60 FPS 0-RPC playback summary:\n{stdout}"
    );
    assert!(
        stdout.contains("count=1 | p50=1.450 ms | p95=1.450 ms | p99=1.450 ms | max=1.450 ms"),
        "expected drag_handle percentiles:\n{stdout}"
    );

    // Section 3: Cross-process correlated waterfall aligned via wall_epoch_ns + (start_mono_ns - mono_base_ns).
    assert!(
        stdout.contains("=== 3. Correlated Cross-Process trace_id Waterfalls ==="),
        "{stdout}"
    );
    assert!(
        stdout.contains("Trace 0x00000000abcd0001") && stdout.contains("hops=ui -> daemon"),
        "expected cross-process trace header:\n{stdout}"
    );
    assert!(
        stdout.contains("+0.000 ms") && stdout.contains("ui.drag_handle"),
        "expected +0.000 ms ui.drag_handle root span:\n{stdout}"
    );
    assert!(
        stdout.contains("+0.250 ms") && stdout.contains("daemon.ik_solve"),
        "expected +0.250 ms cross-process daemon.ik_solve hop:\n{stdout}"
    );
    assert!(
        stdout.contains("+0.880 ms")
            && stdout.contains("daemon.bsg1_publish")
            && stdout.contains("REGION_FD|POOL_SLOT"),
        "expected +0.880 ms daemon.bsg1_publish with flags:\n{stdout}"
    );

    // Section 4: Anomaly report with context summary.
    assert!(stdout.contains("=== 4. Anomaly Report ==="), "{stdout}");
    assert!(
        stdout.contains("ANOMALIES: 1 anomalous span(s), 1 anomaly-triggered batch(es)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("0x00000000bad00042")
            && stdout.contains("ui.frame")
            && stdout.contains("44.250")
            && stdout.contains("shader_warmup")
            && stdout.contains("trigger=anomaly_frame_gt_33ms")
            && stdout.contains("threshold=33.0ms")
            && stdout.contains("window(+/-500ms)="),
        "expected full anomaly row with context:\n{stdout}"
    );
}

#[test]
fn diag_clean_capture_prints_exact_zero_anomalies_line() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ui_file = dir.path().join("perf-ui-clean-2001.bperf");
    let daemon_file = dir.path().join("perf-daemon-clean-2002.bperf");

    let wall_ns = 1_700_000_100_000_000_000u64;
    write_batch_to_path(
        &ui_file,
        PerfRole::Ui,
        FlushTrigger::Shutdown,
        "clean",
        wall_ns,
        0,
        0,
        &[PerfSpan {
            trace_id: 501,
            req_id: 1,
            start_mono_ns: 1_000_000,
            dur_us: 90,
            bytes: 0,
            kind: kinds::UI_MODE_SWITCH,
            role: PerfRole::Ui.as_u8(),
            flags: 0,
            arg0: 1,
            arg1: 0,
            aux: [0; 20],
        }
        .with_aux_str("Scene->Edit")],
    )
    .unwrap();

    write_batch_to_path(
        &daemon_file,
        PerfRole::Daemon,
        FlushTrigger::Explicit,
        "clean",
        wall_ns,
        0,
        0,
        &[PerfSpan {
            trace_id: 501,
            req_id: 1,
            start_mono_ns: 1_100_000,
            dur_us: 400,
            bytes: 512,
            kind: kinds::DAEMON_ACTION,
            role: PerfRole::Daemon.as_u8(),
            flags: 0,
            arg0: 0,
            arg1: 0,
            aux: [0; 20],
        }
        .with_aux_str("sync")],
    )
    .unwrap();

    // Pass both explicit file paths in reverse role order to verify multi-path input + sort.
    let out = run_ba(&[
        "diag",
        daemon_file.to_str().unwrap(),
        ui_file.to_str().unwrap(),
    ]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{stdout}");
    assert!(
        stdout.contains(
            "ANOMALIES: 0 (all frames <= 33.0 ms, input-to-photon <= 50.0 ms, daemon actions <= 100.0 ms)"
        ),
        "missing exact zero-anomalies summary:\n{stdout}"
    );
}

#[test]
fn diag_supports_help_trace_filter_limit_and_anomalies_only() {
    let fx = build_multiprocess_fixture();

    // --help
    let help = run_ba(&["diag", "--help"]);
    assert_eq!(help.status.code(), Some(0));
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("Usage: ba diag"), "{help_text}");

    // --trace with hex ID across both explicit process files
    let by_hex = run_ba(&[
        "diag",
        fx.ui_path.to_str().unwrap(),
        fx.daemon_path.to_str().unwrap(),
        "--trace",
        "0xabcd0001",
    ]);
    assert_eq!(by_hex.status.code(), Some(0));
    let hex_out = String::from_utf8_lossy(&by_hex.stdout);
    assert!(hex_out.contains("Trace 0x00000000abcd0001"), "{hex_out}");
    assert!(
        !hex_out.contains("Trace 0x00000000abcd0010"),
        "other traces must be excluded when --trace is set:\n{hex_out}"
    );

    // --trace with decimal ID for single-span anomaly trace (0xBAD0_0042 = 3134193730)
    let by_dec = run_ba(&[
        "diag",
        fx.ui_path.to_str().unwrap(),
        "--trace=3134193730",
    ]);
    assert_eq!(by_dec.status.code(), Some(0));
    let dec_out = String::from_utf8_lossy(&by_dec.stdout);
    assert!(dec_out.contains("Trace 0x00000000bad00042"), "{dec_out}");
    assert!(dec_out.contains("shader_warmup"), "{dec_out}");

    // --anomalies-only + --limit 1
    let anom_only = run_ba(&[
        "diag",
        fx.logs_dir.to_str().unwrap(),
        "--anomalies-only",
        "--limit",
        "1",
    ]);
    assert_eq!(anom_only.status.code(), Some(0));
    let anom_out = String::from_utf8_lossy(&anom_only.stdout);
    assert!(anom_out.contains("ui.frame"), "{anom_out}");
    assert!(
        !anom_out.contains("ui.mode_switch"),
        "non-anomalous span kinds should be filtered out under --anomalies-only:\n{anom_out}"
    );
}

#[test]
fn diag_rejects_missing_empty_and_corrupt_bperf_inputs_with_nonzero_exit() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1) Missing arguments
    let no_args = run_ba(&["diag"]);
    assert!(!no_args.status.success(), "expected non-zero exit with no args");

    // 2) Non-existent path
    let missing = dir.path().join("does-not-exist.bperf");
    let missing_out = run_ba(&["diag", missing.to_str().unwrap()]);
    assert!(!missing_out.status.success(), "expected non-zero exit for missing path");

    // 3) Empty directory (zero .bperf files)
    let empty_dir = dir.path().join("empty-logs");
    fs::create_dir_all(&empty_dir).unwrap();
    fs::write(empty_dir.join("notes.txt"), b"not a bperf file").unwrap();
    let empty_dir_out = run_ba(&["diag", empty_dir.to_str().unwrap()]);
    assert!(
        !empty_dir_out.status.success(),
        "expected non-zero exit when directory has zero .bperf files"
    );

    // 4) Empty 0-byte .bperf file
    let zero_file = dir.path().join("zero.bperf");
    fs::write(&zero_file, b"").unwrap();
    let zero_out = run_ba(&["diag", zero_file.to_str().unwrap()]);
    assert!(
        !zero_out.status.success(),
        "expected non-zero exit for 0-byte .bperf file"
    );

    // 5) Bad magic 64-byte .bperf file
    let bad_magic = dir.path().join("bad-magic.bperf");
    let mut magic_bytes = [0u8; 64];
    magic_bytes[0..4].copy_from_slice(b"NOPE");
    fs::write(&bad_magic, magic_bytes).unwrap();
    let bad_magic_out = run_ba(&["diag", bad_magic.to_str().unwrap()]);
    assert!(
        !bad_magic_out.status.success(),
        "expected non-zero exit for invalid BPRF magic"
    );

    // 6) Non-multiple of 64 bytes
    let misaligned = dir.path().join("misaligned.bperf");
    fs::write(&misaligned, [0x42u8; 73]).unwrap();
    let misaligned_out = run_ba(&["diag", misaligned.to_str().unwrap()]);
    assert!(
        !misaligned_out.status.success(),
        "expected non-zero exit for non-64-byte-aligned .bperf"
    );

    // 7) Truncated span payload (header claims span_count = 4, but 0 spans follow)
    let truncated = dir.path().join("truncated.bperf");
    let hdr = BperfHeader {
        version: BPRF_VERSION,
        role: PerfRole::Ui,
        trigger: FlushTrigger::Shutdown,
        pid: 1234,
        wall_epoch_ns: 1_000,
        mono_base_ns: 0,
        span_count: 4,
        dropped_spans: 0,
        session_tag: encode_fixed_str::<16>("trunc"),
    };
    fs::write(&truncated, hdr.to_bytes()).unwrap();
    let truncated_out = run_ba(&["diag", truncated.to_str().unwrap()]);
    assert!(
        !truncated_out.status.success(),
        "expected non-zero exit for truncated BPRF span slice"
    );

    // Prevent unused warning on helper Path import if extended later.
    assert!(Path::new(&truncated).exists());
}