//! A real chunked render, injecting buffered Blender console output from the job's
//! frame callback. Keep this test isolated: console capture redirects process-wide fds.
use ba_commands::{
    HandlerRegistry, SessionState,
    handlers::{jobs, render_console::run_captured},
    render_executor::{self, Outcome, RenderExecutor, Task},
};
use ba_protocol::{BaConfig, CommandError, ErrorCode, GpuMode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::sync::Arc;

#[test]
fn degraded_warnings_follow_rendered_frames_and_strict_keeps_files() {
    if ba_core::cycles_live::discover_worker(&[]).is_err() {
        eprintln!("skipping render_degraded_warnings: ba-cycles-worker not configured");
        return;
    }
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).unwrap();
    eng.file_reset(32, 24, 1, 24).unwrap();
    {
        let cam_data = eng.create(ba_core::dom::Kind::Camera, "Camera").unwrap();
        let cam_obj = eng.create_object("Camera", Some(cam_data)).unwrap();
        eng.set_vec(cam_obj, "location", &[0.0, 0.0, 6.0]).unwrap();
    }
    eng.rna_set_any_json("scene.camera", r#""Camera""#).unwrap();
    eng.rna_set_any_json("scene.render.engine", r#""CYCLES""#)
        .unwrap();
    eng.rna_set_any_json("scene.cycles.use_denoising", "false")
        .unwrap();
    let mut cfg = BaConfig {
        gpu: GpuMode::Off,
        cycles_device: "CPU".into(),
        ..Default::default()
    };
    let reg = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("render-degraded-warnings");
    let dir = tempfile::tempdir().unwrap();
    for (name, strict, detail) in [
        ("compact", false, false),
        ("strict", true, false),
        ("strict-detail", true, true),
    ] {
        let out = dir.path().join(name);
        let mut params = json!({
            "out_dir":out, "frame_start":1, "frame_end":10, "frame_step":2,
            "chunk_size":2, "samples":1
        });
        if strict {
            params["strict_warnings"] = json!(true);
            params["detail"] = json!(detail);
        }
        let scope = jobs::JobScope::new("shadow", Default::default(), |e| {
            if e.stage == "render" && e.frame >= 5 {
                // SAFETY: a static C string with no format directives.
                unsafe {
                    libc::printf(
                        c"Error: Shadow buffer full (8100 pages requested, 4096 available)\n"
                            .as_ptr(),
                    );
                }
            }
        });
        let reply = jobs::with_job_scope(Arc::new(scope), || {
            reg.dispatch(
                "render.sequence",
                &params,
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
        });
        let result = if strict {
            let error = reply.unwrap_err();
            assert_eq!(error.code, ErrorCode::BlenderError, "{error:?}");
            assert!(error.fix_hint.unwrap().contains("Shadow Pool"));
            let details = error.details.unwrap();
            assert_eq!(details["strict_warnings"], true);
            assert_eq!(
                details["degraded_warnings"],
                details["result"]["degraded_warnings"]
            );
            details["result"].clone()
        } else {
            reply.unwrap()
        };
        if detail {
            assert_eq!(result["frames"].as_array().unwrap().len(), 5);
        } else {
            assert!(result.get("chunks").is_none() && result.get("frames").is_none());
            assert_eq!(
                result["more"]["params"]["strict_warnings"],
                params["strict_warnings"]
            );
        }
        assert_eq!(result["out_dir"], json!(out));
        assert!(
            result["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_str().unwrap().contains("Shadow buffer full"))
        );
        let warnings = result["degraded_warnings"]
            .as_array()
            .expect("missing structured warnings");
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        for (row, (start, end)) in warnings.iter().zip([(5, 7), (9, 9)]) {
            assert_eq!(row["frame_start"], start);
            assert_eq!(row["frame_end"], end);
            assert_eq!(row["frame_step"], 2);
            assert!(
                row["message"]
                    .as_str()
                    .unwrap()
                    .contains("8100 pages requested, 4096 available")
            );
            assert!(row["fix_hint"].as_str().unwrap().contains("Shadow Pool"));
        }
        let schema = &specs.get("render.sequence").unwrap().result_schema;
        let errors = ba_spec::validate_params(&result, schema);
        assert!(errors.is_empty(), "{errors:?}");
        for frame in [1, 3, 5, 7, 9] {
            assert!(out.join(format!("frame_{frame:04}.png")).is_file());
        }
    }

    // A real, clean CPU still under strict policy. Feed the same result through
    // a stand-in for the isolated GPU worker, this time with EEVEE's diagnostic.
    let path = dir.path().join("still.png");
    let mut params = json!({"frame":12, "samples":1, "path":path, "strict_warnings":true});
    let still = reg
        .dispatch("render.frame", &params, &mut eng, &mut state, &mut cfg, &specs)
        .unwrap();
    assert!(still.get("degraded_warnings").is_none());
    render_executor::install(Some(Box::new(Worker(still))));
    params["engine"] = json!("BLENDER_EEVEE");
    let error = reg
        .dispatch("render.frame", &params, &mut eng, &mut state, &mut cfg, &specs)
        .unwrap_err();
    render_executor::install(None);
    assert_eq!(error.code, ErrorCode::BlenderError, "{error:?}");
    assert!(error.fix_hint.unwrap().contains("lights"));
    let details = error.details.unwrap();
    assert_eq!(details["degraded_warnings"][0]["frame"], 12);
    assert!(path.is_file() && details["result"]["path"] == json!(path));
    let schema = &specs.get("render.frame").unwrap().result_schema;
    let errors = ba_spec::validate_params(&details["result"], schema);
    assert!(errors.is_empty(), "{errors:?}");
}

struct Worker(Value);

impl RenderExecutor for Worker {
    fn reserve(&mut self, _: &BaConfig) -> Result<bool, CommandError> {
        Ok(false)
    }
    fn configure(&mut self, _: &str) -> Result<(), CommandError> {
        Ok(())
    }
    fn tick(&mut self) {}
    fn identity(&self) -> Option<Value> {
        None
    }

    fn execute(&mut self, task: Task) -> Result<Outcome, CommandError> {
        assert_ne!(
            task.params["strict_warnings"], true,
            "strictness is the submitter's policy"
        );
        run_captured(|| {
            unsafe {
                libc::printf(c"Error: Too many lights in the scene.\n".as_ptr());
            }
            Ok(self.0.take())
        })
        .map(Outcome::Rendered)
    }
}
