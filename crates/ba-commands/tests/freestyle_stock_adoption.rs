//! Adopted Blender 5.3.0 Freestyle test suite (CPU / GPU-free portion):
//!
//! 1. All 3 Freestyle render regression `.blend` files in `tests/files/render/render_layer/`
//!    (`freestyle.blend`, `freestyle_stroke_material.blend`, `freestyle_stroke_texture.blend`),
//!    compared against Blender's own `cycles_renders/*.png` reference images with Blender's exact
//!    `oiiotool --fail 0.016 --failpercent 1.0 --diff` threshold (`render_report.py:319-320`),
//!    AND verified pixel-for-pixel against live stock `~/opt/blender/blender -b`.
//! 2. Portable Blender Python tests touching Freestyle:
//!    `tests/python/bl_rna_defaults.py:114` (`FreestyleLineStyle` defaults match stock Blender) and
//!    `tests/python/bl_blendfile_versioning.py:445` (`invalid_struct_size_linestyle_modifier.blend`).

#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

const FREESTYLE_SCENES: [&str; 3] = [
    "freestyle",
    "freestyle_stroke_material",
    "freestyle_stroke_texture",
];

fn blender_src_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BLENDER_SRC_DIR") {
        let p = PathBuf::from(p);
        if p.join("tests/files/render/render_layer").is_dir() {
            return Some(p);
        }
    }
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let cand = home.join("src/blender");
    if cand.join("tests/files/render/render_layer").is_dir() {
        return Some(cand);
    }
    None
}

fn find_oiiotool(blender_src: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("OIIOTOOL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates = [
        blender_src.join("lib/linux_x64/openimageio/bin/oiiotool"),
        blender_src.join("lib/macos_arm64/openimageio/bin/oiiotool"),
        PathBuf::from("oiiotool"),
    ];
    candidates.into_iter().find(|c| c.is_file())
}

fn stock_blender_bin() -> Option<PathBuf> {
    let p = std::env::var_os("BA_STOCK_BLENDER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("opt/blender/blender")
        });
    p.is_file().then_some(p)
}

/// Exact Blender `render_report.py:diff_output` check: runs `oiiotool ref out --fail <t> --failpercent <p> --diff`
/// when available, and always cross-checks dimensions + per-pixel max normalized channel error.
fn assert_matches_reference(
    label: &str,
    ref_png: &Path,
    out_png: &Path,
    oiiotool: Option<&Path>,
    fail_threshold: f64,
    fail_percent: f64,
) {
    assert!(
        ref_png.is_file(),
        "{label}: missing reference {}",
        ref_png.display()
    );
    assert!(
        out_png.is_file(),
        "{label}: missing render {}",
        out_png.display()
    );

    if let Some(oiio) = oiiotool {
        let out = Command::new(oiio)
            .arg(ref_png)
            .arg(out_png)
            .args([
                "--fail",
                &format!("{fail_threshold}"),
                "--failpercent",
                &format!("{fail_percent}"),
                "--diff",
            ])
            .output()
            .expect("run oiiotool");
        assert!(
            out.status.success(),
            "{label}: oiiotool FAILED against stock reference {} (threshold={fail_threshold}, fail_percent={fail_percent}):\n{}\n{}",
            ref_png.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    } else {
        // Fallback matching oiiotool's normalized [0..1] per-channel threshold & failpercent.
        let a = image::open(ref_png).expect("open ref").to_rgba8();
        let b = image::open(out_png).expect("open out").to_rgba8();
        assert_eq!(
            a.dimensions(),
            b.dimensions(),
            "{label}: image dimensions differ"
        );
        let total = (a.width() as usize) * (a.height() as usize);
        let mut over = 0usize;
        let mut max_err = 0.0f64;
        for (pa, pb) in a.pixels().zip(b.pixels()) {
            let mut px_err = 0.0f64;
            for c in 0..4 {
                let d = ((pa[c] as f64) - (pb[c] as f64)).abs() / 255.0;
                if d > px_err {
                    px_err = d;
                }
            }
            if px_err > max_err {
                max_err = px_err;
            }
            if px_err > fail_threshold {
                over += 1;
            }
        }
        let pct = (over as f64) * 100.0 / (total as f64);
        assert!(
            pct <= fail_percent,
            "{label}: {over}/{total} px ({pct:.4}% > {fail_percent}%) exceed threshold {fail_threshold} (max_err={max_err:.5})"
        );
    }
}

#[test]
fn adopted_blender_freestyle_suite_cpu() {
    let Some(blender_src) = blender_src_dir() else {
        eprintln!("skipping: BLENDER_SRC_DIR / ~/src/blender tests not found");
        return;
    };
    let oiiotool = find_oiiotool(&blender_src);
    let render_layer_dir = blender_src.join("tests/files/render/render_layer");
    let invalid_dir = blender_src.join("tests/files/invalid_blendfiles");

    let eng = BlenderEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("freestyle-stock-adoption-cpu");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut dispatch = |cmd: &str, params: Value| -> Result<Value, ba_protocol::CommandError> {
        handlers.dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
    };

    let tmp = std::env::temp_dir().join(format!("ba_frs_adopt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // --- 1. Adopt all 3 Blender render_layer Freestyle tests on Cycles CPU ---
    // Exact Blender thresholds from tests/python/modules/render_report.py:319-320
    // (cycles_render_tests.py has no override for render_layer).
    const CYCLES_FAIL_THRESHOLD: f64 = 0.016;
    const CYCLES_FAIL_PERCENT: f64 = 1.0;

    for scene_name in FREESTYLE_SCENES {
        let blend = render_layer_dir.join(format!("{scene_name}.blend"));
        let ref_png = render_layer_dir
            .join("cycles_renders")
            .join(format!("{scene_name}.png"));
        let out_png = tmp.join(format!("baku_cycles_{scene_name}.png"));

        dispatch("session.open", json!({"path": blend.to_string_lossy()}))
            .unwrap_or_else(|e| panic!("open {scene_name}: {e:?}"));

        dispatch(
            "render.frame",
            json!({
                "frame": 1,
                "engine": "CYCLES",
                "path": out_png.to_string_lossy(),
            }),
        )
        .unwrap_or_else(|e| panic!("render {scene_name}: {e:?}"));

        let strokes = ba_freestyle::last_stroke_count();
        assert!(
            strokes > 0,
            "{scene_name}: expected Freestyle strokes > 0, got {strokes}"
        );

        assert_matches_reference(
            &format!("cycles/{scene_name}"),
            &ref_png,
            &out_png,
            oiiotool.as_deref(),
            CYCLES_FAIL_THRESHOLD,
            CYCLES_FAIL_PERCENT,
        );

        // Live stock Blender 5.3.0 cross-check (bit-exact / 0-pixel diff on Cycles CPU)
        if let Some(stock) = stock_blender_bin() {
            let prefix = tmp.join(format!("stock_cycles_{scene_name}_"));
            let out = Command::new(&stock)
                // A stock Blender loads its own libs: cargo test puts our no-Python libusd_ms
                // on LD_LIBRARY_PATH, which must not shadow the binary's own.
                .env_remove("LD_LIBRARY_PATH")
                .args(["-b", "--factory-startup", "--enable-autoexec"])
                .arg(&blend)
                .args(["-E", "CYCLES", "-o"])
                .arg(format!("{}#", prefix.display()))
                .args(["-F", "PNG", "-f", "1", "--", "--cycles-device", "CPU"])
                .output()
                .expect("run stock blender");
            let stock_png = PathBuf::from(format!("{}1.png", prefix.display()));
            assert!(
                stock_png.is_file(),
                "{scene_name}: stock Blender wrote no frame:\n{}",
                String::from_utf8_lossy(&out.stdout)
            );
            let a = image::open(&out_png)
                .expect("open baku")
                .to_rgba8()
                .into_raw();
            let b = image::open(&stock_png)
                .expect("open stock")
                .to_rgba8()
                .into_raw();
            assert_eq!(a.len(), b.len(), "{scene_name}: size differs from stock");
            let diff_px = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
            assert_eq!(
                diff_px, 0,
                "{scene_name}: {diff_px} pixels differ from live stock Blender 5.3.0!"
            );
        }
    }

    // --- 2. Adopt tests/python/bl_rna_defaults.py:114 (FreestyleLineStyle defaults) ---
    dispatch("session.reset", json!({})).expect("reset");
    let rna_defaults = dispatch(
        "script.run",
        json!({
            "code": r#"
                const ls = D.linestyles.new("DefaultCheck");
                return {
                    color: Array.from(ls.color),
                    alpha: ls.alpha,
                    thickness: ls.thickness,
                    thickness_position: ls.thickness_position,
                    thickness_ratio: ls.thickness_ratio,
                    caps: ls.caps,
                    chaining: ls.chaining,
                    use_chaining: ls.use_chaining,
                    use_same_object: ls.use_same_object,
                    rounds: ls.rounds,
                    use_sorting: ls.use_sorting,
                    sort_key: ls.sort_key,
                    integration_type: ls.integration_type,
                    use_dashed_line: ls.use_dashed_line,
                    use_nodes: ls.use_nodes,
                    texture_spacing: ls.texture_spacing,
                };
            "#
        }),
    )
    .expect("read linestyle defaults");
    let res = &rna_defaults["result"];
    assert_eq!(res["alpha"].as_f64(), Some(1.0));
    assert_eq!(res["thickness"].as_f64(), Some(3.0));
    assert_eq!(res["thickness_position"], json!("CENTER"));
    assert_eq!(res["caps"], json!("BUTT"));
    assert_eq!(res["chaining"], json!("PLAIN"));
    assert_eq!(res["use_chaining"], json!(true));
    assert_eq!(res["use_same_object"], json!(true));
    assert_eq!(res["rounds"].as_u64(), Some(3));
    assert_eq!(res["use_sorting"], json!(false));
    assert_eq!(res["sort_key"], json!("DISTANCE_FROM_CAMERA"));
    assert_eq!(res["integration_type"], json!("MEAN"));
    assert_eq!(res["use_dashed_line"], json!(false));
    assert_eq!(res["texture_spacing"].as_f64(), Some(1.0));

    // --- 3. Adopt tests/python/bl_blendfile_versioning.py:445 (corrupt linestyle modifier) ---
    let corrupt_blend = invalid_dir.join("invalid_struct_size_linestyle_modifier.blend");
    if corrupt_blend.is_file() {
        let err = dispatch(
            "session.open",
            json!({"path": corrupt_blend.to_string_lossy()}),
        )
        .expect_err("corrupt linestyle blend must fail cleanly");
        assert!(
            !err.message.is_empty(),
            "corrupt linestyle blend error must have message"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
