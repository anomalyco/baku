//! End-to-end in-process Rust proof binary linking libblender_agent.so directly.
//!
//! Opens any .blend (first argument or `BA_PROOF_SCENE`; the factory startup scene when neither
//! is given), adds a control empty with a custom property, mutates it, evaluates the depsgraph and
//! renders:
//! - a 1080p EEVEE frame (whatever GPU backend Blender brings up: Vulkan, Metal or OpenGL)
//! - 320x180 fast previews (EEVEE simplify=0 & Workbench simplify=0)
//! - a 16-frame EEVEE animation range via ONE RE_RenderAnim call
//! - one Cycles frame per GPU backend that activates on this machine (OptiX, CUDA, HIP, Metal,
//!   oneAPI), reporting the others as unavailable
//! - a custom-property capability check through the in-process ABI

use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::env;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn quoted(name: &str) -> String {
    serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string())
}

fn add_object(eng: &BlenderEngine, type_name: &str, name: &str) -> Result<(), String> {
    let raw = eng
        .op_call_json(
            "OBJECT_OT_add",
            &json!({"type": type_name}).to_string(),
            None,
        )
        .map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let created = value
        .get("active_object")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("object add {type_name} named no active object"))?;
    if created != name {
        eng.rna_set_str(&format!("objects[{}].name", quoted(created)), name)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn set_prop(eng: &BlenderEngine, object: &str, prop: &str, value: f64) -> Result<(), String> {
    eng.custom_props_op_json("apply", object, &json!({prop: value}).to_string())
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn get_prop(eng: &BlenderEngine, object: &str, prop: &str) -> Result<f64, String> {
    let raw = eng
        .custom_props_op_json("inspect", object, "{}")
        .map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    Ok(value
        .get(prop)
        .and_then(|p| p.get("value"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0))
}

unsafe extern "C" fn on_progress(
    _frame: i32,
    _frames_done: i32,
    _total_frames: i32,
    _progress: f32,
    user_data: *mut libc::c_void,
) {
    let counter = unsafe { &*(user_data as *const AtomicUsize) };
    counter.fetch_add(1, Ordering::Relaxed);
}

fn check_png_stats(path: &std::path::Path) -> (u32, u32, f32, bool) {
    let img = image::open(path)
        .expect("failed to decode rendered PNG")
        .to_rgb8();
    let (w, h) = img.dimensions();
    let mut sum = 0.0f64;
    let mut max_l = 0.0f32;
    for px in img.pixels() {
        let l = (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) / 255.0;
        sum += l as f64;
        if l > max_l {
            max_l = l;
        }
    }
    let mean = (sum / (w as f64 * h as f64)) as f32;
    (w, h, (mean * 10000.0).round() / 10000.0, max_l < 0.005)
}

const CONTROL: &str = "BA_ProofControl";
const PROP: &str = "amount";

fn main() {
    let lib_path = blender_sys::default_lib_path();
    let scene_path = env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| env::var_os("BA_PROOF_SCENE").map(PathBuf::from))
        .or_else(|| {
            let old = env::var_os("CLAY_BLEND")?;
            eprintln!("[ba-proof] warning: CLAY_BLEND is deprecated; use BA_PROOF_SCENE");
            Some(PathBuf::from(old))
        });
    let out_dir = env::var("PROOF_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir().join("ba-proof-out"));
    std::fs::create_dir_all(&out_dir).expect("mkdir proof_out");

    // 1. In-process init
    let t_init = Instant::now();
    let eng = BlenderEngine::init(&lib_path, true).expect("ba_init failed");
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let gpu_info: serde_json::Value = serde_json::from_str(&eng.gpu_info_json().unwrap()).unwrap();

    // 2. Open the scene (or keep the factory startup scene)
    let t_open = Instant::now();
    let obj_count = match &scene_path {
        Some(path) => eng.file_open(path, false).expect("file_open failed"),
        None => -1,
    };
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    // 3. Measure custom property set latency on a control empty (median of 100)
    add_object(&eng, "EMPTY", CONTROL).expect("create control empty");
    set_prop(&eng, CONTROL, PROP, 0.0).expect("create control property");
    let prop_before = get_prop(&eng, CONTROL, PROP).expect("get prop");
    let mut set_us = Vec::with_capacity(100);
    for i in 0..100 {
        let v = (i as f64) / 100.0;
        let t0 = Instant::now();
        set_prop(&eng, CONTROL, PROP, v).expect("set prop");
        set_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    set_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let prop_set_median_us = set_us[50];

    set_prop(&eng, CONTROL, PROP, 0.92).unwrap();
    let t_dg = Instant::now();
    eng.depsgraph_update().unwrap();
    let dg_update_ms = t_dg.elapsed().as_secs_f64() * 1000.0;
    let prop_after = get_prop(&eng, CONTROL, PROP).unwrap();

    // 4. Compact scene inspect latency
    let t_insp = Instant::now();
    let insp_str = eng.scene_inspect_json().unwrap();
    let inspect_ms = t_insp.elapsed().as_secs_f64() * 1000.0;
    let inspect_bytes = insp_str.len();

    // 5. Render 1080p EEVEE frame — 1st compile + 2nd warm
    let f1080_1 = out_dir.join("eevee_1080p_1st.png");
    let r1080_1 = eng
        .render_frame(
            f1080_1.to_str().unwrap(),
            Some("BLENDER_EEVEE"),
            Some(15),
            1920,
            1080,
            12,
            -1,
        )
        .expect("render 1080p 1st failed");
    let (w1, h1, luma1, blank1) = check_png_stats(&f1080_1);

    let f1080_2 = out_dir.join("eevee_1080p_warm.png");
    let r1080_2 = eng
        .render_frame(
            f1080_2.to_str().unwrap(),
            Some("BLENDER_EEVEE"),
            Some(17),
            1920,
            1080,
            12,
            -1,
        )
        .expect("render 1080p warm failed");

    // 6. Fast 320x180 previews: EEVEE full vs EEVEE simplify=0 vs Workbench simplify=0
    let p_full = eng
        .render_frame(
            out_dir.join("prev_eevee_full.png").to_str().unwrap(),
            Some("BLENDER_EEVEE"),
            Some(15),
            320,
            180,
            4,
            -1,
        )
        .unwrap();
    let p_simp0 = eng
        .render_frame(
            out_dir.join("prev_eevee_simp0.png").to_str().unwrap(),
            Some("BLENDER_EEVEE"),
            Some(15),
            320,
            180,
            4,
            0,
        )
        .unwrap();
    let p_wb1 = eng
        .render_frame(
            out_dir.join("prev_wb_1.png").to_str().unwrap(),
            Some("BLENDER_WORKBENCH"),
            Some(15),
            320,
            180,
            4,
            0,
        )
        .unwrap();
    let p_wb2 = eng
        .render_frame(
            out_dir.join("prev_wb_2.png").to_str().unwrap(),
            Some("BLENDER_WORKBENCH"),
            Some(17),
            320,
            180,
            4,
            0,
        )
        .unwrap();

    // 7. 16-frame animation range via ONE RE_RenderAnim call (frames 1..31 step 2 = 16 frames, 320x180 4spp)
    let anim_dir = out_dir.join("anim16");
    std::fs::create_dir_all(&anim_dir).unwrap();
    let progress_ticks = AtomicUsize::new(0);
    let anim16_full = unsafe {
        eng.render_anim(
            anim_dir.join("f_####").to_str().unwrap(),
            Some("BLENDER_EEVEE"),
            1,
            31,
            2,
            320,
            180,
            4,
            -1,
            Some(on_progress),
            (&progress_ticks as *const AtomicUsize) as *mut libc::c_void,
        )
    }
    .expect("render_anim 16 frames failed");

    // 8. 16-frame animation at 1080p 12spp
    let anim1080_dir = out_dir.join("anim16_1080p");
    std::fs::create_dir_all(&anim1080_dir).unwrap();
    let anim16_1080 = unsafe {
        eng.render_anim(
            anim1080_dir.join("f_####").to_str().unwrap(),
            Some("BLENDER_EEVEE"),
            1,
            31,
            2,
            1920,
            1080,
            12,
            -1,
            None,
            std::ptr::null_mut(),
        )
    }
    .expect("render_anim 16 frames 1080p failed");

    // 9. Cycles in-process on every GPU backend this machine has (tiny 320x180 8spp)
    let mut cycles = serde_json::Map::new();
    for backend in ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"] {
        // The backend is a preference; the scene asks for the GPU itself, as in Blender.
        let entry = match eng.cycles_set_device(backend).and_then(|devices| {
            eng.rna_set_str("scene.cycles.device", "GPU")
                .map(|()| devices)
        }) {
            Err(e) => serde_json::json!({"available": false, "err": e.to_string()}),
            Ok(devices) => {
                let file = out_dir.join(format!("cycles_{}.png", backend.to_lowercase()));
                let render = match eng.render_frame(
                    file.to_str().unwrap(),
                    Some("CYCLES"),
                    Some(15),
                    320,
                    180,
                    8,
                    -1,
                ) {
                    Ok(r) => {
                        let (w, h, luma, blank) = check_png_stats(&file);
                        serde_json::json!({"ok": true, "ms": (r.render_ms * 100.0).round() / 100.0, "w": w, "h": h, "mean_luma": luma, "is_blank": blank})
                    }
                    Err(e) => serde_json::json!({"ok": false, "err": e.to_string()}),
                };
                serde_json::json!({
                    "available": true,
                    "devices": serde_json::from_str::<serde_json::Value>(&devices).unwrap_or(serde_json::Value::String(devices)),
                    "render": render,
                })
            }
        };
        cycles.insert(backend.to_lowercase(), entry);
    }

    // 10. Prove custom-property inspection on the control empty
    let custom_props = eng
        .custom_props_op_json("inspect", CONTROL, "{}")
        .unwrap_or_else(|_| "{}".to_string());

    let report = serde_json::json!({
        "blender_version": eng.version(),
        "gpu": gpu_info,
        "init_ms": (init_ms * 100.0).round() / 100.0,
        "scene": scene_path.as_ref().map(|p| p.display().to_string()),
        "open_scene_ms": (open_ms * 100.0).round() / 100.0,
        "scene_objects": obj_count,
        "prop_before": prop_before,
        "prop_after": prop_after,
        "prop_set_median_us": (prop_set_median_us * 100.0).round() / 100.0,
        "depsgraph_update_ms": (dg_update_ms * 100.0).round() / 100.0,
        "scene_inspect_ms": (inspect_ms * 100.0).round() / 100.0,
        "scene_inspect_bytes": inspect_bytes,
        "eevee_1080p_1st_ms": (r1080_1.render_ms * 100.0).round() / 100.0,
        "eevee_1080p_1st_stats": {"w": w1, "h": h1, "mean_luma": luma1, "is_blank": blank1, "bytes": r1080_1.bytes},
        "eevee_1080p_warm_ms": (r1080_2.render_ms * 100.0).round() / 100.0,
        "preview_320_eevee_full_ms": (p_full.render_ms * 100.0).round() / 100.0,
        "preview_320_eevee_simp0_ms": (p_simp0.render_ms * 100.0).round() / 100.0,
        "preview_320_workbench_1st_ms": (p_wb1.render_ms * 100.0).round() / 100.0,
        "preview_320_workbench_warm_ms": (p_wb2.render_ms * 100.0).round() / 100.0,
        "anim16_320p": {
            "frames": anim16_full.frames_rendered,
            "total_ms": (anim16_full.total_ms * 100.0).round() / 100.0,
            "per_frame_ms": ((anim16_full.total_ms / anim16_full.frames_rendered as f64) * 100.0).round() / 100.0,
            "progress_ticks": progress_ticks.load(Ordering::Relaxed),
        },
        "anim16_1080p": {
            "frames": anim16_1080.frames_rendered,
            "total_ms": (anim16_1080.total_ms * 100.0).round() / 100.0,
            "per_frame_ms": ((anim16_1080.total_ms / anim16_1080.frames_rendered as f64) * 100.0).round() / 100.0,
        },
        "cycles": cycles,
        "custom_props": serde_json::from_str::<serde_json::Value>(&custom_props).unwrap_or(serde_json::Value::Null),
    });

    println!("PROOF_JSON_START");
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    println!("PROOF_JSON_END");
}
