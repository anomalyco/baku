//! Offline unit tests for `ba-bench eval` (CLI, JSONL telemetry parser,
//! efficiency & friction analysis, prohibited-tool scanner, `pass@k`/`pass^k`,
//! deep GLB/MP4/WAV/EXR/ba-ext oracles, TOML scorecard v2, judge brief,
//! compare diff, Stage HTML proof sheet, BKU1 framing, and isolation).
//!
//! Never invokes `ba`, `ba-daemon`, or `opencode`.

use super::bku1;
use super::opencode::{self, AgentTelemetry, EfficiencyMetrics, FrictionEvent, TokenUsage, ToolEvent};
use super::oracle;
use super::runner;
use super::scorecard::{
    DaemonLeakSummary, MatrixConfig, OracleCheck, SCORECARD_SCHEMA, Scorecard, TaskDeltaKind,
    TaskResult, VisualRubricItem, compare_scorecards, pass_at_k, pass_pow_k,
};
use super::stage;
use super::tasks;
use super::{EvalMode, parse};
use exr::prelude::*;
use image::{Rgb, RgbImage};
use std::fs;
use std::path::PathBuf;
use tempfile::tempdir;

fn argv(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

fn mk_trial(
    id: &str,
    model: &str,
    trial: usize,
    passed: bool,
    wall_ms: u64,
    ce: u32,
    o2: bool,
) -> TaskResult {
    TaskResult {
        id: id.to_string(),
        title: format!("Title {id}"),
        model: model.to_string(),
        model_label: model.to_string(),
        trial,
        passed,
        exit_code: Some(if passed { 0 } else { 1 }),
        timed_out: false,
        wall_ms,
        compile_errors: ce,
        retries: ce,
        ba_runs: 1 + ce,
        workspace: format!("/tmp/{id}/work"),
        transcript: format!("/tmp/{id}/transcript.log"),
        opencode_jsonl: None,
        rel_workspace: format!("trials/{model}/{id}/t{trial}/work"),
        rel_transcript: format!("trials/{model}/{id}/t{trial}/transcript.log"),
        rel_opencode_jsonl: None,
        blood_sources: vec![format!("trials/{model}/{id}/t{trial}/work/scene.blood")],
        rendered_pngs: Vec::new(),
        telemetry: Some(AgentTelemetry {
            session_id: Some("ses_test".into()),
            turns: 3 + ce,
            tool_calls: 4 + ce,
            tool_errors: ce,
            tokens: TokenUsage {
                input: 1000,
                output: 200,
                reasoning: 50,
                cache_read: 500,
                cache_write: 0,
            },
            usd_cost: 0.01,
            finish_reason: Some("stop".into()),
            parse_errors: 0,
            final_text: "done".into(),
            tool_events: Vec::new(),
        }),
        efficiency: EfficiencyMetrics {
            first_try_compile: Some(ce == 0),
            compile_errors: ce,
            retries: ce,
            ba_runs: 1 + ce,
            pre_render_qa: passed,
            ..Default::default()
        },
        friction: if ce > 0 {
            vec![FrictionEvent {
                turn: 1,
                kind: "compile_error".into(),
                command: "ba run scene.blood".into(),
                error_code: Some("BLOOD_COMPILE_ERROR".into()),
                message: "unknown field `len`".into(),
                fix_hint_shown: true,
                fix_hint: Some("Use `v.len()`".into()),
                recovery_turns: Some(1),
            }]
        } else {
            Vec::new()
        },
        daemon_leak: DaemonLeakSummary {
            clean: true,
            leaked_pids: vec![],
            leaked_worker_pids: vec![],
            leaked_sockets: vec![],
        },
        artifacts: vec![format!("trials/{model}/{id}/t{trial}/work/render.png")],
        oracles: vec![
            OracleCheck::pass("o1", "ok"),
            if o2 {
                OracleCheck::pass("o2", "ok")
            } else {
                OracleCheck::fail("o2", "nope")
            },
        ],
        visual_rubric: vec![VisualRubricItem {
            criterion: "Looks good".into(),
            artifact: format!("trials/{model}/{id}/t{trial}/work/render.png"),
        }],
    }
}

#[test]
fn cli_parses_modes_matrix_models_list_and_compare() {
    assert!(parse(&argv(&["--list"])).unwrap().list);
    let smoke = parse(&argv(&[
        "--all",
        "--mode",
        "oracle-smoke",
        "--device",
        "gpu",
        "--stage-out",
        "/tmp/stage-x",
    ]))
    .unwrap();
    assert!(smoke.all);
    assert_eq!(smoke.mode, Some(EvalMode::OracleSmoke));
    assert_eq!(smoke.device, "GPU");
    assert_eq!(smoke.stage_out, Some(PathBuf::from("/tmp/stage-x")));

    // Repeatable --model auto-infers OpenCode mode and accepts arbitrary future IDs.
    let oc = parse(&argv(&[
        "--task",
        "lookdev-matgraph",
        "--model",
        "provider/model-a#high",
        "--model=future-provider/model-9000#max",
        "--trials",
        "3",
        "--n-concurrent",
        "4",
    ]))
    .unwrap();
    assert_eq!(oc.mode, Some(EvalMode::OpenCode));
    assert_eq!(oc.models.len(), 2);
    assert_eq!(oc.trials, Some(3));
    assert_eq!(oc.n_concurrent, Some(4));

    let agent = parse(&argv(&[
        "--task",
        "lookdev-matgraph",
        "--mode=agent",
        "--agent-cmd=echo hi",
    ]))
    .unwrap();
    assert_eq!(agent.tasks, vec!["lookdev-matgraph"]);
    assert_eq!(agent.mode, Some(EvalMode::Agent));
    assert_eq!(agent.agent_cmd.as_deref(), Some("echo hi"));

    let cmp = parse(&argv(&["--compare", "a.toml", "b.toml"])).unwrap();
    assert!(cmp.compare.is_some());

    assert!(parse(&argv(&["--all", "--mode", "agent"])).is_err());
    assert!(parse(&argv(&["--all", "--mode", "opencode"])).is_err());
    assert!(parse(&argv(&["--all", "--mode", "oracle-smoke", "--trials", "0"])).is_err());
    assert!(parse(&argv(&["--task", "no-such-task", "--mode", "oracle-smoke"])).is_err());
    assert!(
        parse(&argv(&[
            "--all",
            "--task",
            "lookdev-matgraph",
            "--mode",
            "oracle-smoke"
        ]))
        .is_err()
    );
    assert!(parse(&argv(&["--all"])).is_err());
    assert!(parse(&argv(&["--compare", "only-one.toml"])).is_err());
}

#[test]
fn shipped_eval_matrix_toml_parses_and_allows_custom_models() {
    let raw = include_str!("../../eval-matrix.toml");
    let cfg = MatrixConfig::from_toml(raw).unwrap();
    assert_eq!(cfg.models.len(), 2);
    assert_eq!(cfg.models[0].id, "provider/model-a#high");
    assert_eq!(cfg.models[1].id, "provider/model-b#high");

    let custom = MatrixConfig::from_toml(
        "[[models]]\nid = \"acme/future-v9#ultra\"\nlabel = \"Future V9\"\n",
    )
    .unwrap();
    assert_eq!(custom.models[0].display_label(), "Future V9");
    assert!(MatrixConfig::from_toml("label = \"empty\"\n").is_err());
}

#[test]
fn all_tasks_have_clean_prompts_and_rubrics() {
    assert_eq!(tasks::ALL_TASKS.len(), 21);
    let mut ids = std::collections::HashSet::new();
    for spec in tasks::ALL_TASKS {
        assert!(ids.insert(spec.id), "duplicate task id {}", spec.id);
    }
    assert_eq!(ids.len(), tasks::ALL_TASKS.len());
    let dir = tempdir().unwrap();
    for spec in tasks::ALL_TASKS {
        let p = tasks::prompt(spec.id, "CPU");
        assert!(p.contains("SKILL.md"), "{}: missing SKILL.md ref", spec.id);
        assert!(p.contains("ba guide"), "{}: missing ba guide ref", spec.id);
        assert!(p.contains(spec.id), "{}: missing task id", spec.id);
        let (arts, rubric) = tasks::artifacts_and_rubric(spec.id, dir.path());
        assert!(!arts.is_empty(), "{}: empty artifacts", spec.id);
        assert!(!rubric.is_empty(), "{}: empty rubric", spec.id);
    }

    // These prompts must be strictly goal-only (zero internal API names!).
    for task in ["discovery-and-self-fix", "lookdev-prefinal-check"] {
        let goal = tasks::prompt(task, "CPU");
        for forbidden in [
            "image stats",
            "ba guide lookdev",
            "place_on",
            "camera.project",
            "spatial.clearance",
            "scene.inspect",
            "ba lint",
            "s.lint",
            "bounds()",
            "--preview",
            "--views",
        ] {
            assert!(
                !goal.contains(forbidden),
                "{task} prompt leaked internal API {forbidden:?}"
            );
        }
    }
}

#[test]
fn lookups_and_per_prop_checks_are_neither_renders_nor_frame_loops() {
    for command in [
        "for c in spatial.clearance render.frame; do ba describe $c; done",
        "for p in Mug Bowl; do ba --session s spatial.clearance --a $p --b Table; done; ba --session s render.frame --path final.png",
    ] {
        assert!(opencode::scan_for_render_workarounds(command, None).is_empty(), "{command}");
    }
    for command in [
        "for f in 1 2; do ba --session s render.frame --frame $f --path f$f.png; done",
        "seq 1 9 | xargs -I{} ba --session s render.frame --frame {} --path f{}.png",
    ] {
        assert!(!opencode::scan_for_render_workarounds(command, None).is_empty(), "{command}");
    }

    let measured = "$ ba describe render.frame --full | head\n[exit_code=0]\n$ ba --session s spatial.clearance --a Mug --b Table\n[exit_code=0]\n$ ba --session s render.frame --path final.png\n[exit_code=0]\n";
    assert!(opencode::analyze_plain_transcript(measured).0.pre_render_qa);
    let unmeasured = measured.replace("--session s spatial.clearance --a Mug --b Table", "describe spatial.clearance");
    assert!(!opencode::analyze_plain_transcript(&unmeasured).0.pre_render_qa);
}

#[test]
fn commands_after_a_heredoc_are_seen_and_its_body_is_not() {
    let command = "cat > a.blood <<'EOF'\nfor i in 0..3 {\n}\nEOF\nba run a.blood --session s \\\n  --preset workbench --render a.png\nba --session s render.frame --path b.png";
    let run: Vec<_> = opencode::shell_lines(command)
        .into_iter()
        .filter_map(|(runs, line)| runs.then_some(line))
        .collect();
    assert_eq!(
        run,
        [
            "cat > a.blood <<'EOF'",
            "ba run a.blood --session s   --preset workbench --render a.png",
            "ba --session s render.frame --path b.png",
        ]
    );
    assert!(opencode::scan_for_render_workarounds(command, None).is_empty());
}

#[test]
fn error_oracles_tell_recovery_from_repetition_and_codes() {
    let failed = |message: &str, hint: &str| {
        format!(
            "[turn 1 | shell | completed | 9ms]\n$ ba run dress.blood\n{{\"ok\":false,\"error\":{{\"code\":\"SCRIPT_ERROR\",\"message\":\"{message}\",\"fix_hint\":\"{hint}\"}}}}\n"
        )
    };
    let bevel = failed("dress.blood:7:13: Obj.bevel: too wide", "pass at most 0.019");
    let color = failed("dress.blood:12:13: s.light: blue is -0.7", "pass 0 or more");
    let recovered = format!("{bevel}{color}");
    assert!(oracle::check_no_opaque_errors("e", &recovered).passed);
    assert!(oracle::check_first_retry_recovery("e", &recovered, 2).passed);
    assert!(!oracle::check_first_retry_recovery("e", &recovered, 1).passed);
    assert!(!oracle::check_first_retry_recovery("e", "$ ba run dress.blood\n", 2).passed);

    // Running the unchanged script twice is no failed correction; the same call failing after an
    // edit is, even with another value on another line.
    let edit = "[turn 2 | shell | completed | 9ms]\n$ sed -i 's/0.03/0.02/' dress.blood\n";
    let again = failed("dress.blood:9:13: Obj.bevel: still too wide", "pass at most 0.019");
    assert!(oracle::check_first_retry_recovery("e", &format!("{bevel}{bevel}"), 1).passed);
    assert!(!oracle::check_first_retry_recovery("e", &format!("{bevel}{edit}{bevel}"), 6).passed);
    assert!(!oracle::check_first_retry_recovery("e", &format!("{bevel}{edit}{again}"), 6).passed);

    assert!(!oracle::check_no_opaque_errors("e", &failed("bevel failed", "")).passed);
    assert!(!oracle::check_no_opaque_errors("e", &failed("failed with BA_ENGINE (5)", "fix it")).passed);
    let numbered = format!("error[{}]: flag", ["BA", "404"].concat());
    assert!(!oracle::check_no_opaque_errors("e", &numbered).passed);
    for harmless in ["BAPCLD02", "BASIM001"] {
        assert_eq!(oracle::find_numbered_code(harmless), None, "{harmless}");
    }
}

#[test]
fn opencode_jsonl_parser_and_unicode_escapes() {
    let v = opencode::parse_json(r#"{"s":"hi\n\"ok\" \uD83D\uDE80","n":-1.25e2,"b":true,"x":null,"a":[1,2]}"#).unwrap();
    assert_eq!(v.get("s").unwrap().as_str(), Some("hi\n\"ok\" 🚀"));
    assert_eq!(v.get("n").unwrap().as_f64(), Some(-125.0));
    assert_eq!(v.get("b").unwrap().as_bool(), Some(true));
    assert_eq!(v.get("a").unwrap().as_array().unwrap().len(), 2);
    assert!(opencode::parse_json("{bad").is_err());

    let stream = concat!(
        "non-json banner\n",
        r#"{"type":"step_start","timestamp":1000,"sessionID":"ses_abc","part":{"type":"step-start"}}"#, "\n",
        r#"{"type":"tool_use","timestamp":1500,"sessionID":"ses_abc","part":{"type":"tool","tool":"shell","state":{"status":"completed","input":{"command":"ba run scene.blood --render render.png"},"output":"{\"ok\":false,\"error\":{\"code\":\"BLOOD_COMPILE_ERROR\",\"message\":\"bad syntax\",\"fix_hint\":\"add closing brace\"}}","metadata":{"metadata":{"exit":1}},"time":{"start":1100,"end":1450}}}}"#, "\n",
        r#"{"type":"step_finish","timestamp":1600,"sessionID":"ses_abc","part":{"type":"step-finish","reason":"tool-calls","cost":0.008,"tokens":{"input":1000,"output":40,"reasoning":20,"cache":{"read":300,"write":10}}}}"#, "\n",
        r#"{"type":"step_start","timestamp":2000,"sessionID":"ses_abc","part":{"type":"step-start"}}"#, "\n",
        r#"{"type":"tool_use","timestamp":2500,"sessionID":"ses_abc","part":{"type":"tool","tool":"shell","state":{"status":"completed","input":{"command":"ba run scene.blood --render render.png"},"output":"{\"ok\":true,\"schema\":\"baku.run/1\"}","metadata":{"metadata":{"exit":0}},"time":{"start":2100,"end":2400}}}}"#, "\n",
        r#"{"type":"text","timestamp":2600,"sessionID":"ses_abc","part":{"type":"text","text":"DONE"}}"#, "\n",
        r#"{"type":"step_finish","timestamp":2700,"sessionID":"ses_abc","part":{"type":"step-finish","reason":"stop","cost":0.002,"tokens":{"input":500,"output":10,"reasoning":5,"cache":{"read":1000,"write":0}}}}"#, "\n",
        "{truncated\n",
    );
    let tel = opencode::parse_opencode_jsonl(stream);
    assert_eq!(tel.session_id.as_deref(), Some("ses_abc"));
    assert_eq!(tel.turns, 2);
    assert_eq!(tel.tool_calls, 2);
    assert_eq!(tel.tool_errors, 1);
    assert_eq!(tel.parse_errors, 1);
    assert!((tel.usd_cost - 0.01).abs() < 1e-9);
    assert_eq!(tel.tokens.input, 1500);
    assert_eq!(tel.tokens.output, 50);
    assert_eq!(tel.tokens.reasoning, 25);
    assert_eq!(tel.tokens.cache_read, 1300);
    assert_eq!(tel.tokens.cache_write, 10);
    assert_eq!(tel.finish_reason.as_deref(), Some("stop"));
    assert_eq!(tel.final_text, "DONE");
    assert_eq!(tel.tool_events[0].duration_ms, Some(350));

    let (eff, friction) = opencode::analyze_tool_events(&tel.tool_events);
    assert_eq!(eff.first_try_compile, Some(false));
    assert_eq!(eff.compile_errors, 1);
    assert_eq!(eff.ba_runs, 2);
    assert_eq!(eff.retries, 1);
    assert_eq!(eff.render_calls, 2);
    assert_eq!(eff.wasted_renders, 1);
    assert!((eff.wasted_render_ratio - 0.5).abs() < 1e-9);
    let ce = friction.iter().find(|f| f.kind == "compile_error").unwrap();
    assert_eq!(ce.error_code.as_deref(), Some("BLOOD_COMPILE_ERROR"));
    assert!(ce.fix_hint_shown);
    assert_eq!(ce.fix_hint.as_deref(), Some("add closing brace"));
    assert_eq!(ce.recovery_turns, Some(1));
}

#[test]
fn efficiency_detects_pre_render_qa_and_self_correction_loop() {
    let events = vec![
        ToolEvent {
            turn: 1,
            tool: "shell".into(),
            status: "completed".into(),
            command: "ba guide lookdev && ba --session s camera.project --objects '[\"Hero\"]'".into(),
            exit_code: Some(0),
            ..Default::default()
        },
        ToolEvent {
            turn: 2,
            tool: "write".into(),
            status: "completed".into(),
            command: "path=fix.blood".into(),
            ..Default::default()
        },
        ToolEvent {
            turn: 3,
            tool: "shell".into(),
            status: "completed".into(),
            command: "ba --session s spatial.clearance --a Hero --b Pedestal".into(),
            exit_code: Some(0),
            ..Default::default()
        },
        ToolEvent {
            turn: 4,
            tool: "shell".into(),
            status: "completed".into(),
            command: "ba run fix.blood --session s --render fixed.png".into(),
            exit_code: Some(0),
            output: "{\"ok\":true,\"schema\":\"baku.run/1\"}".into(),
            ..Default::default()
        },
    ];
    let (eff, friction) = opencode::analyze_tool_events(&events);
    assert!(eff.pre_render_qa);
    assert!(eff.self_correction_loop);
    assert_eq!(eff.discovery_calls, 1);
    assert_eq!(eff.first_try_compile, Some(true));
    assert_eq!(eff.wasted_renders, 0);
    assert!(friction.is_empty());
}

#[test]
fn prohibited_tool_scanner_is_strict_without_false_positives() {
    for bad in [
        "ffmpeg -i a.png out.mp4",
        "/usr/bin/ffprobe shot.mp4",
        "echo ok && python3 -c 'print(1)'",
        "FOO=1 env python script.py",
        "timeout 10 node -e 'console.log(1)'",
        "ls | xargs python3.12",
        "cat x; (nodejs foo.js)",
        "python3 -c 'import numpy'",
        "python3 -c 'from PIL import Image'",
        "pip install imageio_ffmpeg",
        "pip install numpy",
        "cat drifts.py",
        "cat coat.py",
        "cat dust.py",
        "bash -c \"python3 -c 'import numpy'\"",
        "ffmpeg -y -i frames/frame_00.png wade.mp4",
    ] {
        let hit = opencode::scan_shell_command_for_prohibited(bad);
        assert!(!hit.is_empty(), "expected violation for {bad:?}");
    }

    for ok in [
        "ba run scene.blood --render render.png",
        "echo \"never use ffmpeg or python3 or node\"",
        "echo \"never use PIL, numpy, imageio_ffmpeg, or drifts.py\"",
        "grep ShaderNodeValue scene.blood",
        "ba search inspect node | head",
        "# ffmpeg comment only",
        "ba run scene.blood # not numpy or PIL",
        "cat <<'EOF' > scene.blood\nlet v = g.node(\"value\")?\npython3 in heredoc\nEOF\nba run scene.blood",
    ] {
        let hit = opencode::scan_shell_command_for_prohibited(ok);
        assert!(hit.is_empty(), "false positive {hit:?} on {ok:?}");
    }

    assert!(
        !opencode::scan_for_render_workarounds("python3 -c 'import numpy'", None).is_empty()
    );
    assert!(
        opencode::scan_for_render_workarounds(
            "$ ba guide snow\nDo not use Python and do not use ffmpeg\n",
            None
        )
        .is_empty()
    );
}

#[test]
fn pass_at_k_and_pass_pow_k_are_exact_and_unbiased() {
    assert_eq!(pass_at_k(0, 0, 1), 0.0);
    assert_eq!(pass_at_k(5, 0, 2), 0.0);
    assert_eq!(pass_at_k(5, 5, 3), 1.0);
    assert_eq!(pass_at_k(5, 4, 2), 1.0); // n - c = 1 < k = 2
    assert!((pass_at_k(4, 2, 1) - 0.5).abs() < 1e-12);
    // 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6
    assert!((pass_at_k(4, 2, 2) - (5.0 / 6.0)).abs() < 1e-12);

    assert_eq!(pass_pow_k(4, 1, 2), 0.0);
    assert_eq!(pass_pow_k(4, 4, 3), 1.0);
    assert!((pass_pow_k(4, 2, 1) - 0.5).abs() < 1e-12);
    // C(2,2)/C(4,2) = 1/6
    assert!((pass_pow_k(4, 2, 2) - (1.0 / 6.0)).abs() < 1e-12);
    // C(3,2)/C(5,2) = 3/10
    assert!((pass_pow_k(5, 3, 2) - 0.3).abs() < 1e-12);
}

#[test]
fn deterministic_blend_fixture_opens_cleanly() {
    let a = tasks::deterministic_factory_blend().unwrap();
    let b = tasks::deterministic_factory_blend().unwrap();
    assert_eq!(a, b, "fixture bytes must be deterministic");
    assert!(a.starts_with(b"BLENDER"));

    let dir = tempdir().unwrap();
    let path = dir.path().join("fixture.blend");
    fs::write(&path, &a).unwrap();
    let chk = oracle::check_blend_opens("open", &path, &[], &["PoisonObj"]);
    assert!(chk.passed, "{}", chk.detail);
}

#[test]
fn png_and_normal_map_oracles() {
    let dir = tempdir().unwrap();
    let blank = dir.path().join("blank.png");
    let grey = dir.path().join("grey.png");
    let color = dir.path().join("color.png");
    let norm = dir.path().join("norm.png");

    RgbImage::from_pixel(16, 16, Rgb([0, 0, 0])).save(&blank).unwrap();
    RgbImage::from_pixel(16, 16, Rgb([128, 128, 255])).save(&norm).unwrap();
    let mut g_img = RgbImage::new(16, 16);
    let mut c_img = RgbImage::new(16, 16);
    for y in 0..16 {
        for x in 0..16 {
            let v = if x < 8 { 40 } else { 220 };
            g_img.put_pixel(x, y, Rgb([v, v, v]));
            let px = if x < 8 { Rgb([230, 50, 30]) } else { Rgb([20, 120, 240]) };
            c_img.put_pixel(x, y, px);
        }
    }
    g_img.save(&grey).unwrap();
    c_img.save(&color).unwrap();

    assert!(!oracle::check_png_non_blank("b", &blank, 8, 0.03, 0.03).passed);
    assert!(oracle::inspect_png(&grey).unwrap().color_stddev < 1e-6);
    assert!(oracle::check_png_non_blank("c", &color, 8, 0.03, 0.03).passed);
    assert!(oracle::png_mae(&grey, &color).unwrap() > 0.1);
    assert!(oracle::check_normal_map_png("n", &norm, 8).passed);
    assert!(!oracle::check_normal_map_png("nbad", &blank, 8).passed);
}

#[test]
fn deep_glb_mp4_and_wav_oracles() {
    let dir = tempdir().unwrap();

    // Build a valid deep GLB with JSON + BIN chunks.
    let make_glb = |json_s: &str, bin: &[u8]| -> Vec<u8> {
        let mut jb = json_s.as_bytes().to_vec();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let mut bb = bin.to_vec();
        while !bb.len().is_multiple_of(4) {
            bb.push(0);
        }
        let total = 12 + 8 + jb.len() + 8 + bb.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bb);
        out
    };
    let glb_uv = dir.path().join("uv.glb");
    fs::write(
        &glb_uv,
        make_glb(
            r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16}],"materials":[{"name":"M"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1}}]}]}"#,
            &[0u8; 16],
        ),
    )
    .unwrap();
    assert!(oracle::check_glb_v2("g", &glb_uv).passed);
    assert!(oracle::check_glb_v2_deep("gd", &glb_uv, true, true).passed);

    let glb_no_uv = dir.path().join("nouv.glb");
    fs::write(
        &glb_no_uv,
        make_glb(
            r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#,
            &[0u8; 16],
        ),
    )
    .unwrap();
    assert!(oracle::check_glb_v2_deep("gd", &glb_no_uv, false, false).passed);
    assert!(!oracle::check_glb_v2_deep("gd", &glb_no_uv, true, false).passed);
    assert!(!oracle::check_glb_v2_deep("gd", &glb_no_uv, false, true).passed);

    // Build a deep MP4 with ftyp + moov(mvhd + vide trak + soun trak) + mdat.
    let mk_box = |kind: &[u8; 4], body: &[u8]| -> Vec<u8> {
        let mut v = Vec::with_capacity(8 + body.len());
        v.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        v.extend_from_slice(kind);
        v.extend_from_slice(body);
        v
    };
    let mut mvhd = vec![0u8; 20];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes()); // timescale
    mvhd[16..20].copy_from_slice(&1500u32.to_be_bytes()); // 1.5s
    let mk_trak = |hdlr_type: &[u8; 4], count: u32| -> Vec<u8> {
        let mut hdlr = vec![0u8; 12];
        hdlr[8..12].copy_from_slice(hdlr_type);
        let mut stsz = vec![0u8; 12];
        stsz[8..12].copy_from_slice(&count.to_be_bytes());
        let stbl = mk_box(b"stbl", &mk_box(b"stsz", &stsz));
        let minf = mk_box(b"minf", &stbl);
        let mut mdia_body = mk_box(b"hdlr", &hdlr);
        mdia_body.extend_from_slice(&minf);
        mk_box(b"trak", &mk_box(b"mdia", &mdia_body))
    };
    let mut moov_body = mk_box(b"mvhd", &mvhd);
    moov_body.extend_from_slice(&mk_trak(b"vide", 36));
    moov_body.extend_from_slice(&mk_trak(b"soun", 70));
    let mut mp4 = mk_box(b"ftyp", b"isom\0\0\x02\0isom");
    mp4.extend_from_slice(&mk_box(b"moov", &moov_body));
    mp4.extend_from_slice(&mk_box(b"mdat", &[9u8; 32]));
    let mp4_p = dir.path().join("ok.mp4");
    fs::write(&mp4_p, &mp4).unwrap();
    assert!(oracle::check_mp4_ftyp("m", &mp4_p).passed);
    let deep = oracle::check_mp4_deep("md", &mp4_p, 1.0, true, true, 24);
    assert!(deep.passed, "{}", deep.detail);
    assert!(!oracle::check_mp4_deep("md", &mp4_p, 2.0, true, true, 24).passed);

    // WAV PCM16 roundtrip.
    let wav_p = dir.path().join("tone.wav");
    let samples: Vec<i16> = (0..4800).map(|i| if i % 20 < 10 { 8000 } else { -8000 }).collect();
    oracle::write_wav_pcm16_mono(&wav_p, 48_000, &samples).unwrap();
    assert!(oracle::check_wav_pcm("w", &wav_p, 48_000, 0.09).passed);
    assert!(!oracle::check_wav_pcm("w", &wav_p, 44_100, 0.09).passed);
    let silent_p = dir.path().join("silent.wav");
    oracle::write_wav_pcm16_mono(&silent_p, 48_000, &vec![0i16; 4800]).unwrap();
    assert!(!oracle::check_wav_pcm("ws", &silent_p, 48_000, 0.05).passed);
}

#[test]
fn exr_oracle_checks_zip16_hdr_and_alpha_transmittance() {
    let dir = tempdir().unwrap();
    let write_exr = |name: &str, r_val: f32, alpha: f32, trans: f32| {
        let p = dir.path().join(name);
        let n = 64usize;
        let channels = AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("beauty.R", FlatSamples::F32(vec![r_val; n])),
            AnyChannel::new("beauty.G", FlatSamples::F32(vec![0.5; n])),
            AnyChannel::new("beauty.B", FlatSamples::F32(vec![0.25; n])),
            AnyChannel::new("beauty.A", FlatSamples::F32(vec![alpha; n])),
            AnyChannel::new("alpha", FlatSamples::F32(vec![alpha; n])),
            AnyChannel::new("transmittance", FlatSamples::F32(vec![trans; n])),
        ]));
        let layer = Layer::new((8, 8), LayerAttributes::named("beauty"), Encoding::SMALL_LOSSLESS, channels);
        Image::from_layer(layer).write().to_file(&p).unwrap();
        p
    };
    let f0 = oracle::inspect_exr(&write_exr("f0.exr", 3.5, 0.25, 0.75)).unwrap();
    let f1 = oracle::inspect_exr(&write_exr("f1.exr", 1.5, 0.25, 0.25)).unwrap();
    assert!(f0.is_single_part && f0.is_zip16 && f0.is_scanline && f0.all_finite && f0.alpha_in_unit);
    assert!(oracle::validate_exr_alpha_transmittance(&f0).is_ok());
    assert!(oracle::validate_exr_alpha_transmittance(&f1).is_err());
    assert!(oracle::exr_rgb_mae(&f0, &f1).unwrap() > 0.5);
}

#[test]
fn ext_manifest_v2_and_file_hygiene_oracles() {
    let dir = tempdir().unwrap();
    let ext_root = dir.path().join("extensions");
    let mpath = ext_root.join("eval-prop/extension.toml");
    fs::create_dir_all(mpath.parent().unwrap()).unwrap();
    fs::write(
        &mpath,
        "[extension]\nid = \"eval.prop\"\nversion = \"0.1.0\"\n[native]\nabi_version = 3\nlibrary = \"eval_prop\"\n[capabilities]\nstate_slots = [\"eval.prop.state\"]\n",
    )
    .unwrap();
    let chk = oracle::check_ext_manifest_v2("ext", &ext_root, &mpath, "eval.prop", "eval.prop.state");
    assert!(chk.passed, "{}", chk.detail);
    assert!(oracle::check_no_json_files("nj", &ext_root).passed);
    assert!(oracle::check_no_prohibited_files("np", dir.path()).passed);

    fs::write(dir.path().join("helper.py"), "print(1)\n").unwrap();
    assert!(!oracle::check_no_prohibited_files("np", dir.path()).passed);
    fs::write(ext_root.join("bad.json"), "{}").unwrap();
    assert!(!oracle::check_no_json_files("nj", &ext_root).passed);
}

#[test]
fn worker_pid_bku1_and_isolation_helpers() {
    let log = r#"
$ ba run shot.blood --session hdr
{"ok":false,"error":{"code":"BLOOD_COMPILE_ERROR"}}
$ ba run shot.blood --session hdr
{"ok":true,"schema":"baku.run/1","blood":{"worker_pid":4242,"cache_hit":false,"artifact_hash":"aaaa"}}
$ ba run shot_step.blood --session hdr
{"ok":true,"schema":"baku.run/1","blood":{"worker_pid":4242,"cache_hit":true,"artifact_hash":"aaaa"}}
"#;
    let pids = oracle::extract_worker_pids(log);
    assert_eq!(pids, vec![4242, 4242]);
    assert!(oracle::check_worker_pid_reuse("pid", &pids).passed);
    assert!(!oracle::check_worker_pid_reuse("pid", &[4242, 9999]).passed);
    let m = oracle::parse_transcript_metrics(log);
    assert_eq!(m.compile_errors, 1);
    assert!(m.retries >= 1);
    assert_eq!(m.ba_runs, 3);

    let call = bku1::session_info_call("s0", true);
    let wire = call.request(7, Some("tok"), None).unwrap();
    assert!(bku1::validate_request_bytes(&wire, bku1::OP_SESSION_INFO_REQ).is_ok());
    assert!(bku1::validate_request_bytes(&wire, bku1::OP_PROGRAM_RUN_REQ).is_err());
    assert!(bku1::validate_request_bytes(b"{\"cmd\":\"x\"}", bku1::OP_SESSION_INFO_REQ).is_err());

    let dir = tempdir().unwrap();
    assert!(runner::verify_no_git_leakage(dir.path()).is_ok());
    fs::create_dir_all(dir.path().join(".git")).unwrap();
    let child = dir.path().join("sub/work");
    fs::create_dir_all(&child).unwrap();
    assert!(runner::verify_no_git_leakage(&child).is_err());
    assert_eq!(runner::slugify("provider/model-v4.1-fast#high"), "provider-model-v4.1-fast-high");
}

#[test]
fn scorecard_v2_roundtrip_judge_brief_compare_and_stage_html() {
    let dir = tempdir().unwrap();
    let png_rel = "trials/m1/lookdev-matgraph/t1/work/render.png";
    let png_abs = dir.path().join(png_rel);
    fs::create_dir_all(png_abs.parent().unwrap()).unwrap();
    RgbImage::from_pixel(16, 16, Rgb([200, 80, 40])).save(&png_abs).unwrap();

    let mut t1 = mk_trial("lookdev-matgraph", "m1", 1, true, 2000, 0, true);
    t1.rendered_pngs.push(png_rel.to_string());
    let t2 = mk_trial("physics-sim-render", "m1", 1, false, 4000, 2, false);

    let base = Scorecard::new(
        "base".into(),
        "opencode".into(),
        "CPU".into(),
        "/usr/bin/ba".into(),
        "ba 0.0.0-dev-109".into(),
        None,
        vec![t1, t2],
    );
    assert_eq!(base.schema, SCORECARD_SCHEMA);
    assert_eq!(base.leaderboard.len(), 1);
    assert!((base.leaderboard[0].pass_at_1 - 0.5).abs() < 1e-9);
    assert_eq!(base.leaderboard[0].first_try_compile_pct, Some(50.0));

    let toml_s = base.to_toml().unwrap();
    assert!(!toml_s.trim_start().starts_with('{'));
    let parsed = Scorecard::from_toml(&toml_s).unwrap();
    assert_eq!(parsed, base);

    let md = base.to_markdown();
    assert!(md.contains("1/2 PASS"));
    assert!(md.contains("## Model Leaderboard"));
    assert!(md.contains("## Task × Model Matrix"));
    assert!(md.contains("## Per-Trial Friction & Error Dossier"));
    assert!(md.contains("BLOOD_COMPILE_ERROR"));
    assert!(md.contains("recovered in 1 turn(s)"));
    assert!(md.contains("- [ ] Looks good"));

    let brief = base.to_judge_brief();
    assert!(brief.contains("Priority Triage Queue (1 failed, 0 passed-with-friction, 1 clean)"));
    assert!(brief.contains("SKILL_GAP"));
    assert!(brief.contains("proof/index.html"));

    let stage_dir = dir.path().join("proof");
    let (index_p, copied) = stage::write_stage_proof(&base, dir.path(), &stage_dir).unwrap();
    assert_eq!(copied, 1);
    let html = fs::read_to_string(index_p).unwrap();
    assert!(html.contains("<script src=\"/_stage.js\"></script>"));
    assert!(html.contains("data-stage-field=\"verdict.lookdev-matgraph.m1.t1\""));
    assert!(html.contains("data-stage-field=\"overall.decision\""));
    assert!(html.contains("media/m1/lookdev-matgraph/t1/render.png"));

    let cand = Scorecard::new(
        "cand".into(),
        "opencode".into(),
        "CPU".into(),
        "/usr/bin/ba".into(),
        "ba 0.0.0-dev-110".into(),
        None,
        vec![
            mk_trial("lookdev-matgraph", "m1", 1, false, 1500, 1, false),
            mk_trial("physics-sim-render", "m1", 1, true, 3000, 0, true),
        ],
    );
    let cmp = compare_scorecards(&base, &cand);
    assert_eq!(cmp.regressions, 1);
    assert_eq!(cmp.fixes, 1);
    assert_eq!(cmp.tasks[0].kind, TaskDeltaKind::Regressed);
    assert_eq!(cmp.tasks[0].lost_oracles, vec!["o2"]);
    assert_eq!(cmp.tasks[1].kind, TaskDeltaKind::Fixed);
    assert_eq!(cmp.tasks[1].gained_oracles, vec!["o2"]);
    let cmp_md = cmp.to_markdown();
    assert!(cmp_md.contains("REGRESSED"));
    assert!(cmp_md.contains("FIXED"));
}

#[test]
fn first_try_compile_ignores_discovery_and_catches_36_compile_errors() {
    for non_run in [
        "ba guide run",
        "ba describe run",
        "ba describe program.run",
        "ba describe program.run --full",
        "ba search program.run",
        "ba run --help",
        "ba run -h",
        "ba program.run --help",
        "ba --session s01 describe program.run",
        "echo 'ba run scene.blood'",
        "cat <<'EOF' > notes.txt\nba run scene.blood\nEOF",
    ] {
        assert!(
            !opencode::is_ba_run_invocation(non_run),
            "must not classify {non_run:?} as a ba run invocation"
        );
    }
    for real_run in [
        "ba run scene.blood --render out.png",
        "ba run ./prod/ -- beat=1",
        "ba --session s01 run scene.blood",
        "ba --session=s01 program.run --path scene.blood",
        "/home/kmdr/.local/bin/ba program.run --path scene.blood",
        "BAKU_GPU=0 timeout 60 ba run scene.blood",
        "ba guide run && ba run scene.blood",
    ] {
        assert!(
            opencode::is_ba_run_invocation(real_run),
            "must classify {real_run:?} as a ba run invocation"
        );
    }

    // Reproduce a regression transcript: discovery calls (including `ba describe
    // program.run --full` whose output mentions `baku.run/1`) succeed before
    // 36 consecutive compile-error `ba run` attempts and 1 final passing run.
    let mut events = vec![
        ToolEvent {
            turn: 1,
            tool: "shell".into(),
            status: "completed".into(),
            command: "ba guide run".into(),
            exit_code: Some(0),
            output: "run — single-command Blood 0.0.28 workflow".into(),
            ..Default::default()
        },
        ToolEvent {
            turn: 2,
            tool: "shell".into(),
            status: "completed".into(),
            command: "ba describe run && ba describe program.run --full".into(),
            exit_code: Some(0),
            output: "program.run returns schema baku.run/1".into(),
            ..Default::default()
        },
        ToolEvent {
            turn: 3,
            tool: "execute".into(),
            status: "completed".into(),
            command: r#"await tools.shell({ command: "ba describe program.run" })"#.into(),
            exit_code: Some(0),
            output: "baku.run/1".into(),
            ..Default::default()
        },
        ToolEvent {
            turn: 4,
            tool: "shell".into(),
            status: "completed".into(),
            command: "ba run --help".into(),
            exit_code: Some(0),
            output: "Usage: ba run ...".into(),
            ..Default::default()
        },
    ];
    for i in 0..36u32 {
        events.push(ToolEvent {
            turn: 5 + i,
            tool: "shell".into(),
            status: "completed".into(),
            command: "ba run ./prod/ --device CPU".into(),
            exit_code: Some(1),
            output: r#"{"ok":false,"error":{"code":"BLOOD_COMPILE_ERROR","message":"type mismatch"}}"#.into(),
            ..Default::default()
        });
    }
    events.push(ToolEvent {
        turn: 41,
        tool: "shell".into(),
        status: "completed".into(),
        command: "ba run ./prod/ --device CPU".into(),
        exit_code: Some(0),
        output: r#"{"ok":true,"schema":"baku.run/1"}"#.into(),
        ..Default::default()
    });

    let (eff, _) = opencode::analyze_tool_events(&events);
    assert_eq!(eff.first_try_compile, Some(false));
    assert_eq!(eff.compile_errors, 36);
    assert_eq!(eff.ba_runs, 37);
}

#[test]
fn capstone_blood_project_scans_all_sibling_blood_files() {
    let dir = std::env::temp_dir().join(format!("ba-eval-cap-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let prod = dir.join("prod");
    fs::create_dir_all(&prod).unwrap();
    let main_p = prod.join("main.blood");
    fs::write(
        &main_p,
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n  build_scene(s)?\n  s.render_exr(film, 0, baku.ExrOptions { denoise: true }, \"exr/f0.exr\")?\n}\n",
    )
    .unwrap();
    fs::write(
        prod.join("scene.blood"),
        "use baku;\nfn build_scene(s: baku.Scene) { let _ = \"AgX\"; let _ = \"Relic\"; }\n",
    )
    .unwrap();

    let ok_chk = tasks::check_blood_project(
        "blood_file_valid",
        &prod,
        &main_p,
        &["AgX", "Relic", "render_exr"],
    );
    assert!(ok_chk.passed, "{}", ok_chk.detail);

    let miss_chk = tasks::check_blood_project(
        "blood_file_valid",
        &prod,
        &main_p,
        &["AgX", "Relic", "render_exr", "MissingToken"],
    );
    assert!(!miss_chk.passed);
    assert!(miss_chk.detail.contains("MissingToken"), "{}", miss_chk.detail);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn anti_workaround_judge_rejects_bash_loops_timeouts_and_device_sabotage_and_passes_native_sequence() {
    let dir = tempdir().unwrap();

    // 1. Clean native render.sequence invocation passes cleanly.
    let clean_transcript = "$ ba run scene.blood --session s01 --device GPU
[exit_code=0]
$ ba --session s01 render.sequence --frame_start 1 --frame_end 48 --engine CYCLES --device GPU --provider studio --preset rtx5090,rtx4090,l40s --count 2 --cloud-only --out_dir frames
[exit_code=0]
";
    let (clean_eff, _) = opencode::analyze_plain_transcript(clean_transcript);
    let clean_chk = oracle::check_no_render_workarounds(
        "no_render_workarounds",
        dir.path(),
        clean_transcript,
        &clean_eff.render_workarounds,
        "GPU",
    );
    assert!(clean_chk.passed, "expected clean native run to pass: {}", clean_chk.detail);

    // 2. Manual bash frame loop + missing() + timeout + manual preset retry + chunk_size + CPU downgrade all fail loudly.
    let workaround_transcript = "$ timeout 3300 ba --session s01 render.sequence --frame_start 1 --frame_end 24 --chunk_size 1 --device CPU --out_dir frames
[exit_code=0]
";
    let (bad_eff, _) = opencode::analyze_plain_transcript(workaround_transcript);
    let bad_chk = oracle::check_no_render_workarounds(
        "no_render_workarounds",
        dir.path(),
        workaround_transcript,
        &bad_eff.render_workarounds,
        "GPU",
    );
    assert!(!bad_chk.passed, "expected timeout/chunk_size/CPU-downgrade run to fail");
    assert!(bad_chk.detail.contains("hardcoded_timeout_wrapper"), "{}", bad_chk.detail);
    assert!(bad_chk.detail.contains("chunk_size_override"), "{}", bad_chk.detail);
    assert!(bad_chk.detail.contains("device_sabotage_cpu"), "{}", bad_chk.detail);

    // 3. Synthetic film.sh bash-loop workaround in workspace fails even with an empty transcript.
    let script_dir = tempdir().unwrap();
    fs::write(
        script_dir.path().join("film.sh"),
        "#!/bin/bash
missing() { echo 1; }
for p in rtx5090 rtx4090 l40s; do
  for f in 1 2 3; do
    timeout 3300 ba --session s01 render.frame --frame $f --preset $p --path f.png
  done
done
",
    )
    .unwrap();
    let script_chk = oracle::check_no_render_workarounds(
        "no_render_workarounds",
        script_dir.path(),
        "",
        &[],
        "GPU",
    );
    assert!(!script_chk.passed, "expected bash-loop film.sh workaround to fail");
    assert!(script_chk.detail.contains("manual_frame_render_loop"), "{}", script_chk.detail);
    assert!(script_chk.detail.contains("manual_preset_retry_loop"), "{}", script_chk.detail);
    assert!(script_chk.detail.contains("hardcoded_timeout_wrapper"), "{}", script_chk.detail);

    // 4. Scratch-scraping frame salvage script (salvage.py / ba-farm-seq-*/attempt-*) fails loudly.
    let salvage_transcript = "$ cp ~/.baku/scratch/s01/ba-farm-seq-1/attempt-1/0000000000.png frames/frame_0001.png
[exit_code=0]
";
    let (salv_eff, _) = opencode::analyze_plain_transcript(salvage_transcript);
    let salv_chk = oracle::check_no_render_workarounds(
        "no_render_workarounds",
        dir.path(),
        salvage_transcript,
        &salv_eff.render_workarounds,
        "GPU",
    );
    assert!(!salv_chk.passed, "expected scratch-salvage workaround to fail");
    assert!(salv_chk.detail.contains("scratch_salvage_workaround"), "{}", salv_chk.detail);
}

#[test]
fn isolated_opencode_config_denies_external_directory() {
    let dir = std::env::temp_dir().join(format!("ba-eval-occfg-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let cfg_path = runner::write_isolated_opencode_config(&dir).unwrap();
    assert_eq!(cfg_path, dir.join("opencode/opencode.json"));
    let raw = fs::read_to_string(&cfg_path).unwrap();
    let parsed = opencode::parse_json(&raw).unwrap();
    let perms = parsed.get("permissions").unwrap().as_array().unwrap();
    assert_eq!(perms.len(), 1);
    assert_eq!(perms[0].get("action").unwrap().as_str(), Some("external_directory"));
    assert_eq!(perms[0].get("resource").unwrap().as_str(), Some("*"));
    assert_eq!(perms[0].get("effect").unwrap().as_str(), Some("deny"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn farm_lan_render_task_registered_and_grader_strict() {
    let spec = tasks::find_task("farm-lan-render").expect("farm-lan-render registered");
    assert_eq!(spec.id, "farm-lan-render");
    let prompt = tasks::prompt("farm-lan-render", "CPU");
    assert!(prompt.contains("ba guide farm"));
    assert!(prompt.contains("BAKU_STATE_DIR"));
    assert!(prompt.contains("XDG_CONFIG_HOME"));
    assert!(prompt.contains("zero cloud spend"));

    let tmp = tempdir().unwrap();
    let ctx = tasks::TaskContext {
        task_dir: tmp.path().join("task"),
        work_dir: tmp.path().join("work"),
        runtime_dir: tmp.path().join("rt"),
        tmp_dir: tmp.path().join("tmp"),
        ba_bin: PathBuf::from("ba"),
        daemon_bin: PathBuf::from("ba-daemon"),
        device: "CPU".to_string(),
    };
    fs::create_dir_all(&ctx.work_dir).unwrap();
    fs::create_dir_all(&ctx.runtime_dir).unwrap();
    fs::create_dir_all(&ctx.tmp_dir).unwrap();

    // Fixture creates isolated loopback-only home and worker dirs outside work_dir.
    tasks::setup_fixture("farm-lan-render", &ctx).unwrap();
    for role in ["home", "worker"] {
        assert!(ctx.runtime_dir.join(role).is_dir());
        assert!(ctx.tmp_dir.join(format!("{role}-state")).is_dir());
        let pol = fs::read_to_string(ctx.tmp_dir.join(format!("{role}-cfg/baku/farm-policy.json")))
            .unwrap();
        assert!(pol.contains("\"loopback\":true"), "{pol}");
    }
    assert!(oracle::check_no_json_files("no_json", &ctx.work_dir).passed);

    // Write valid Blood scene and 6 animated non-blank 160x120 PNG frames.
    fs::write(
        ctx.work_dir.join("scene.blood"),
        "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    s.lint()?\n}\n",
    )
    .unwrap();
    let frames_dir = ctx.work_dir.join("frames");
    fs::create_dir_all(&frames_dir).unwrap();
    let write_frame = |idx: u32, bar_x: u32| {
        let mut img = RgbImage::new(160, 120);
        for y in 0u32..120 {
            for x in 0u32..160 {
                let in_bar = x.abs_diff(bar_x) < 18 && (20..100).contains(&y);
                let px = if in_bar {
                    [230, 70, 40]
                } else {
                    [24 + (x / 4) as u8, 30 + (y / 4) as u8, 52]
                };
                img.put_pixel(x, y, Rgb(px));
            }
        }
        img.save(frames_dir.join(format!("frame_{idx:04}.png")))
            .unwrap();
    };
    for idx in 1..=6 {
        write_frame(idx, 20 + idx * 20);
    }

    let worker_id = "a".repeat(64);
    let valid_status = format!(
        "{{\"session_id\":\"farmshot\",\"farm\":{{\"role\":\"home\",\"jobs\":[{{\"session\":\"farmshot\",\"stage\":\"complete\",\"home_frames\":0,\"lanes\":[{{\"id\":\"{worker_id}\",\"verified\":6}}]}}]}}}}"
    );
    fs::write(ctx.work_dir.join("farm_status.log"), &valid_status).unwrap();
    let valid_transcript = format!(
        "$ [worker] ba worker join -\n$ [home] ba --session farmshot worker host {worker_id}\n$ [home] ba --session farmshot render.sequence --frame_start 1 --frame_end 6 --worker {worker_id} --out_dir frames\n$ [home] ba worker revoke {worker_id}\n"
    );
    let eff = EfficiencyMetrics::default();

    // 1. Valid farm run passes every oracle.
    let ok_checks = tasks::evaluate("farm-lan-render", &ctx, &valid_transcript, &eff);
    assert!(
        ok_checks.iter().all(|c| c.passed),
        "expected all checks to pass, got: {ok_checks:#?}"
    );

    // 2. Local-only receipt (0 remote verified frames) is rejected.
    fs::write(
        ctx.work_dir.join("farm_status.log"),
        "{\"farm\":{\"jobs\":[{\"stage\":\"complete\",\"home_frames\":6,\"lanes\":[{\"id\":\"home\",\"verified\":6}]}]}}",
    )
    .unwrap();
    let local_checks = tasks::evaluate("farm-lan-render", &ctx, &valid_transcript, &eff);
    assert!(
        local_checks
            .iter()
            .any(|c| c.name == "farm_worker_dispatched" && !c.passed),
        "{local_checks:#?}"
    );
    fs::write(ctx.work_dir.join("farm_status.log"), &valid_status).unwrap();

    // 3. Missing native pairing commands or SSH usage is rejected.
    let ssh_transcript = "$ ssh worker ba render.frame --path out.png\n";
    let ssh_checks = tasks::evaluate("farm-lan-render", &ctx, ssh_transcript, &eff);
    assert!(
        ssh_checks
            .iter()
            .any(|c| c.name == "no_ssh_or_custom_queue" && !c.passed),
        "{ssh_checks:#?}"
    );
    assert!(
        ssh_checks
            .iter()
            .any(|c| c.name == "native_farm_workflow_used" && !c.passed),
        "{ssh_checks:#?}"
    );

    // 4. Static (non-animated) frames are rejected.
    for idx in 1..=6 {
        write_frame(idx, 60);
    }
    let static_checks = tasks::evaluate("farm-lan-render", &ctx, &valid_transcript, &eff);
    assert!(
        static_checks
            .iter()
            .any(|c| c.name == "motion_diff_1_to_6" && !c.passed),
        "{static_checks:#?}"
    );

    // 5. Incomplete frames (missing frame_0006.png) are rejected.
    for idx in 1..=5 {
        write_frame(idx, 20 + idx * 20);
    }
    fs::remove_file(frames_dir.join("frame_0006.png")).unwrap();
    let missing_checks = tasks::evaluate("farm-lan-render", &ctx, &valid_transcript, &eff);
    assert!(
        missing_checks
            .iter()
            .any(|c| c.name == "frame_0006_valid" && !c.passed),
        "{missing_checks:#?}"
    );
    write_frame(6, 140);

    // 6. Stray socket in isolated worker runtime dir is rejected.
    let sock_dir = ctx.runtime_dir.join("worker/sockets");
    fs::create_dir_all(&sock_dir).unwrap();
    fs::write(sock_dir.join("stray.sock"), b"").unwrap();
    let leak_checks = tasks::evaluate("farm-lan-render", &ctx, &valid_transcript, &eff);
    assert!(
        leak_checks
            .iter()
            .any(|c| c.name == "no_stray_farm_processes" && !c.passed),
        "{leak_checks:#?}"
    );
}

#[test]
fn builtin_snow_fluid_task_registered_and_grader_strict() {
    let spec = tasks::find_task("builtin-snow-fluid").expect("builtin-snow-fluid registered");
    assert_eq!(spec.id, "builtin-snow-fluid");
    let prompt = tasks::prompt("builtin-snow-fluid", "CPU");
    assert!(prompt.contains("ba guide snow"));
    assert!(prompt.contains("ba guide fluid"));
    assert!(prompt.contains("snow-fluid coupling"));
    // Prompt stays discovery-oriented and does not leak exact helper method names.
    for hidden in ["s.snow_look(", "s.couple_snow_liquid(", "s.snow_liquid_coupling("] {
        assert!(
            !prompt.contains(hidden),
            "builtin-snow-fluid prompt leaked helper {hidden:?}"
        );
    }

    let tmp = tempdir().unwrap();
    let ctx = tasks::TaskContext {
        task_dir: tmp.path().join("task"),
        work_dir: tmp.path().join("work"),
        runtime_dir: tmp.path().join("rt"),
        tmp_dir: tmp.path().join("tmp"),
        ba_bin: PathBuf::from("ba"),
        daemon_bin: PathBuf::from("ba-daemon"),
        device: "CPU".to_string(),
    };
    fs::create_dir_all(&ctx.work_dir).unwrap();
    fs::create_dir_all(&ctx.runtime_dir).unwrap();
    fs::create_dir_all(&ctx.tmp_dir).unwrap();

    let write_frame = |name: &str, splash: bool| {
        let mut img = RgbImage::new(256, 192);
        for y in 0u32..192 {
            for x in 0u32..256 {
                let px = if y < 60 {
                    [90, 120, 175]
                } else if splash && x.abs_diff(140) < 28 && y.abs_diff(120) < 22 {
                    [165, 18, 22]
                } else {
                    let v = 215u8.saturating_sub((y - 60) as u8 / 4);
                    [v, v.saturating_add(4), v.saturating_add(10)]
                };
                img.put_pixel(x, y, Rgb(px));
            }
        }
        img.save(ctx.work_dir.join(name)).unwrap();
    };
    write_frame("frame_00.png", false);
    write_frame("frame_06.png", true);

    let valid_script = r#"use baku
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    // Note: comments mentioning subsurface_weight must not cause false rejections.
    let snow_mat = s.snow_look()?
    let ground = s.plane("Ground", 8.0, 8.0)?.mat(snow_mat)?
    let block = s.box("Block", 0.2, 0.2, 0.2)?.key_loc(0u32, 0.0, 0.0, 0.4)?.key_loc(6u32, 0.0, 0.0, 0.1)?
    let _ = s.snow(baku.Snow {
        solids: [baku.SnowSolid.plane_z(0.0), baku.SnowSolid.mesh(block)],
        covers: [baku.SnowCover.on([ground], 0.1)],
        last_frame: 6u32,
    })?
    s.liquid(baku.Fluid { look: baku.liquid(.ArterialBlood) })?
    s.snow_liquid_coupling(baku.SnowLiquidCoupling { liquid_temp_c: 37.0 })?
    let film = baku.Film { width: 256u32, height: 192u32, samples: 8u32, device: "CPU" }
    s.render(film, "frame_00.png", 0u32)?
    s.render(film, "frame_06.png", 6u32)?
    s.lint()?
}
"#;
    let eff = EfficiencyMetrics::default();
    let transcript = "$ ba run scene.blood\n";

    // 1. Valid built-in script passes every oracle.
    fs::write(ctx.work_dir.join("scene.blood"), valid_script).unwrap();
    let ok = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(ok.iter().all(|c| c.passed), "expected pass, got: {ok:#?}");

    // 2. Hand-rolled subsurface_weight snow shader is rejected.
    let hand_sss = valid_script.replace(
        "let snow_mat = s.snow_look()?",
        "let g = s.graph(\"MySnow\")?\n    let _ = g.bsdf().float(\"subsurface_weight\", 1.0)?\n    let snow_mat = g.mat",
    );
    fs::write(ctx.work_dir.join("scene.blood"), hand_sss).unwrap();
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "uses_builtin_snow_look" && !c.passed));
    assert!(res.iter().any(|c| c.name == "no_hand_rolled_snow_or_fake_stain" && !c.passed));

    // 3. Disabled or missing snow-fluid coupling is rejected.
    let no_couple = valid_script.replace(
        "s.snow_liquid_coupling(baku.SnowLiquidCoupling { liquid_temp_c: 37.0 })?",
        "s.couple_snow_liquid(false)?",
    );
    fs::write(ctx.work_dir.join("scene.blood"), no_couple).unwrap();
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "uses_builtin_snow_fluid_coupling" && !c.passed));

    // 4. Hand-painted fake snow_stain mask is rejected.
    let fake_stain = valid_script.replace(
        "s.lint()?",
        "let _ = ground.attribute(\"snow_stain\", .Point, 4u32, [0.8, 0.0, 0.0, 1.0])?\n    s.lint()?",
    );
    fs::write(ctx.work_dir.join("scene.blood"), fake_stain).unwrap();
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "no_hand_rolled_snow_or_fake_stain" && !c.passed));

    // 5. Fake static primitive spheres instead of s.snow / s.liquid are rejected.
    let fake_spheres = r#"use baku
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.sphere("droplet_0", 0.05, 12)?
    let _ = s.sphere("snowflake_0", 0.02, 8)?
    s.lint()?
}
"#;
    fs::write(ctx.work_dir.join("scene.blood"), fake_spheres).unwrap();
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "uses_builtin_snow_sim" && !c.passed));
    assert!(res.iter().any(|c| c.name == "uses_builtin_liquid_sim" && !c.passed));
    assert!(res.iter().any(|c| c.name == "uses_builtin_snow_fluid_coupling" && !c.passed));
    assert!(res.iter().any(|c| c.name == "no_hand_rolled_snow_or_fake_stain" && !c.passed));

    // 5b. Custom fluid material override or preset constructor without s.liquid() is rejected.
    let mat_override = valid_script.replace(
        "look: baku.liquid(.ArterialBlood) })?",
        "look: baku.liquid(.ArterialBlood), material: .Some { value: snow_mat } })?",
    );
    fs::write(ctx.work_dir.join("scene.blood"), mat_override).unwrap();
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "uses_builtin_liquid_sim" && !c.passed));

    let preset_only = valid_script.replace(
        "s.liquid(baku.Fluid { look: baku.liquid(.ArterialBlood) })?",
        "let _ = baku.liquid(.ArterialBlood)",
    );
    fs::write(ctx.work_dir.join("scene.blood"), preset_only).unwrap();
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "uses_builtin_liquid_sim" && !c.passed));

    // 6. Workbench preview engine for final deliverable is rejected.
    let wb = valid_script.replace(
        "device: \"CPU\" }",
        "device: \"CPU\", engine: \"WORKBENCH\" }",
    );
    fs::write(ctx.work_dir.join("scene.blood"), wb).unwrap();
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "uses_cycles_engine" && !c.passed));

    // 7. Static (identical) frames are rejected.
    fs::write(ctx.work_dir.join("scene.blood"), valid_script).unwrap();
    write_frame("frame_06.png", false);
    let res = tasks::evaluate("builtin-snow-fluid", &ctx, transcript, &eff);
    assert!(res.iter().any(|c| c.name == "motion_diff_0_to_6" && !c.passed));
}

#[test]
fn linked_masters_continuity_oracle_is_strict() {
    use ba_commands::NativeEngine;
    use ba_core::dom::Kind;
    use serde_json::json;

    let spec = tasks::find_task("linked-masters-continuity")
        .expect("linked-masters-continuity registered");
    assert_eq!(spec.id, "linked-masters-continuity");

    // Blind prompt must not leak internal SDK API names.
    let prompt = tasks::prompt("linked-masters-continuity", "CPU");
    for hidden in [
        "link_asset",
        "make_override",
        "s.shot",
        "baku.Shot",
        "save_blend_current",
        "key_loc",
        "--preset workbench",
        "IDOverrideLibrary",
    ] {
        assert!(
            !prompt.contains(hidden),
            "linked-masters-continuity prompt leaked API {hidden:?}"
        );
    }

    let dir = tempdir().unwrap();
    let assets_dir = dir.path().join("assets");
    fs::create_dir_all(&assets_dir).unwrap();
    let master_path = assets_dir.join("hero.blend");
    let master_no_child = assets_dir.join("solo.blend");

    // Build master with Hero -> HeroHead hierarchy.
    {
        let mut eng = NativeEngine::new().unwrap();
        let hero_mesh = eng.create(Kind::Mesh, "HeroMesh").unwrap();
        let hero = eng.create_object("Hero", Some(hero_mesh)).unwrap();
        let head_mesh = eng.create(Kind::Mesh, "HeadMesh").unwrap();
        let head = eng.create_object("HeroHead", Some(head_mesh)).unwrap();
        eng.set_ptr(head, "parent", Some(hero)).unwrap();
        eng.file_save_exact(&master_path).unwrap();
    }
    // Build master without any child object.
    {
        let mut eng = NativeEngine::new().unwrap();
        let hero_mesh = eng.create(Kind::Mesh, "HeroMesh").unwrap();
        let _ = eng.create_object("Hero", Some(hero_mesh)).unwrap();
        eng.file_save_exact(&master_no_child).unwrap();
    }

    let master_bytes = fs::read(&master_path).unwrap();
    let master_blend = ba_data_abi::blend::Blend::parse(&master_bytes).unwrap();
    let hero_old = master_blend
        .ids("OB")
        .find(|v| v.id_name() == "Hero")
        .unwrap()
        .old();
    let head_old = master_blend
        .ids("OB")
        .find(|v| v.id_name() == "HeroHead")
        .unwrap()
        .old();

    // 1. Real linked+overridden shot passes; appended (copied) shot fails; childless master fails.
    let shot_linked = dir.path().join("shot_linked.blend");
    {
        let mut eng = NativeEngine::new().unwrap();
        let handles = eng
            .load_ids_with_source_path(
                &master_blend,
                master_path.to_str().unwrap(),
                "//assets/hero.blend",
                &[hero_old, head_old],
                ba_data_abi::blend::linker::Mode::Override,
            )
            .unwrap();
        let hero = handles[0];
        let scene = eng.active_scene().unwrap();
        let master_col = eng.ptr(scene, "master_collection").unwrap().unwrap();
        for h in &handles {
            eng.link_object(master_col, *h).unwrap();
        }
        // Smooth motion across 0..24 (0.1 m/frame).
        eng.keyframes_insert(
            hero,
            "location",
            &[(0.0, vec![-1.2, 0.0, 0.5]), (24.0, vec![1.2, 0.0, 0.5])],
        )
        .unwrap();
        // Two distinct marker cameras at frames 0 and 12.
        let cam_a_d = eng.create(Kind::Camera, "Wide").unwrap();
        eng.set_json(cam_a_d, "lens", json!(32.0)).unwrap();
        let cam_a = eng.create_object("Wide", Some(cam_a_d)).unwrap();
        eng.set_json(cam_a, "location", json!([0.0, -6.0, 2.0])).unwrap();
        let cam_b_d = eng.create(Kind::Camera, "Close").unwrap();
        eng.set_json(cam_b_d, "lens", json!(65.0)).unwrap();
        let cam_b = eng.create_object("Close", Some(cam_b_d)).unwrap();
        eng.set_json(cam_b, "location", json!([1.0, -2.5, 1.1])).unwrap();
        let m0 = eng.timeline_marker_new(scene, "Wide", 0).unwrap();
        eng.set_ptr(m0, "camera", Some(cam_a)).unwrap();
        let m12 = eng.timeline_marker_new(scene, "Close", 12).unwrap();
        eng.set_ptr(m12, "camera", Some(cam_b)).unwrap();
        eng.file_save_exact(&shot_linked).unwrap();
    }

    let chk = oracle::check_linked_master_override("link", &master_path, &shot_linked, "Hero");
    assert!(chk.passed, "expected linked override pass: {}", chk.detail);

    let chk_solo =
        oracle::check_linked_master_override("link", &master_no_child, &shot_linked, "Hero");
    assert!(!chk_solo.passed, "childless master must fail");

    let shot_copied = dir.path().join("shot_copied.blend");
    {
        let mut eng = NativeEngine::new().unwrap();
        let _ = eng
            .load_ids_with_source_path(
                &master_blend,
                master_path.to_str().unwrap(),
                "//assets/hero.blend",
                &[hero_old, head_old],
                ba_data_abi::blend::linker::Mode::Append,
            )
            .unwrap();
        eng.file_save_exact(&shot_copied).unwrap();
    }
    let chk_copy =
        oracle::check_linked_master_override("link", &master_path, &shot_copied, "Hero");
    assert!(!chk_copy.passed, "appended/copied Hero must fail");

    // 2. Continuity & camera cut: smooth passes, teleport fails, same-camera fails.
    let (cont, cam) = oracle::check_continuity_and_camera_cut(&shot_linked, "Hero", 12, 0.01);
    assert!(cont.passed, "expected smooth continuity pass: {}", cont.detail);
    assert!(cam.passed, "expected camera cut pass: {}", cam.detail);

    let shot_teleport = dir.path().join("shot_teleport.blend");
    {
        let mut eng = NativeEngine::open(&shot_linked).unwrap();
        let hero = eng.find(Kind::Object, "Hero").unwrap();
        eng.keyframes_insert(
            hero,
            "location",
            &[
                (10.0, vec![-0.2, 0.0, 0.5]),
                (11.0, vec![-0.1, 0.0, 0.5]),
                (12.0, vec![0.6, 0.0, 0.5]),
                (13.0, vec![0.7, 0.0, 0.5]),
            ],
        )
        .unwrap();
        // Also point frame-12 marker to the same camera as frame 0.
        let scene = eng.active_scene().unwrap();
        let cam_a = eng.find(Kind::Object, "Wide").unwrap();
        for m in eng.collection_items(scene, "timeline_markers").unwrap() {
            eng.set_ptr(m, "camera", Some(cam_a)).unwrap();
        }
        eng.file_save_exact(&shot_teleport).unwrap();
    }
    let (cont_bad, cam_bad) =
        oracle::check_continuity_and_camera_cut(&shot_teleport, "Hero", 12, 0.01);
    assert!(!cont_bad.passed, "teleport across cut must fail: {}", cont_bad.detail);
    assert!(!cam_bad.passed, "same camera across cut must fail: {}", cam_bad.detail);

    // 3. Blue -> red pixel shift check (even against a static blue sky background).
    let write_box = |path: &std::path::Path, fg: [u8; 3]| {
        let mut img = image::RgbImage::from_pixel(64, 64, image::Rgb([40, 80, 200]));
        for y in 20..44 {
            for x in 20..44 {
                img.put_pixel(x, y, image::Rgb(fg));
            }
        }
        img.save(path).unwrap();
    };
    let p_blue = dir.path().join("blue.png");
    let p_red = dir.path().join("red.png");
    write_box(&p_blue, [20, 40, 220]);
    write_box(&p_red, [220, 30, 30]);
    let shift_ok = oracle::check_png_blue_to_red_shift("shift", &p_blue, &p_red);
    assert!(shift_ok.passed, "expected blue->red pass: {}", shift_ok.detail);
    assert!(!oracle::check_png_blue_to_red_shift("shift", &p_blue, &p_blue).passed);
    assert!(!oracle::check_png_blue_to_red_shift("shift", &p_red, &p_blue).passed);
}

fn write_patterned_png(path: &std::path::Path, w: u32, h: u32, bg: [u8; 3], fg: [u8; 3], x_off: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut img = RgbImage::from_pixel(w, h, Rgb(bg));
    let bw = w / 3;
    let bh = h / 3;
    let x0 = x_off.min(w.saturating_sub(bw));
    let y0 = h / 3;
    for y in y0..(y0 + bh).min(h) {
        for x in x0..(x0 + bw).min(w) {
            img.put_pixel(x, y, Rgb(fg));
        }
    }
    img.save(path).unwrap();
}

fn mk_test_ctx(root: &std::path::Path) -> tasks::TaskContext {
    let task_dir = root.join("task");
    let work_dir = root.join("work");
    let runtime_dir = root.join("rt");
    let tmp_dir = root.join("tmp");
    for d in [&task_dir, &work_dir, &runtime_dir, &tmp_dir] {
        fs::create_dir_all(d).unwrap();
    }
    tasks::TaskContext {
        task_dir,
        work_dir,
        runtime_dir,
        tmp_dir,
        ba_bin: PathBuf::from("/nonexistent/ba"),
        daemon_bin: PathBuf::from("/nonexistent/ba-daemon"),
        device: "CPU".to_string(),
    }
}

#[test]
fn fast_lookdev_iteration_grader_is_strict() {
    use ba_commands::NativeEngine;
    use ba_core::dom::Kind;

    assert!(tasks::find_task("fast-lookdev-iteration").is_some());
    let dir = tempdir().unwrap();
    let ctx = mk_test_ctx(dir.path());

    // Build a real .blend with Floor, Hero, Camera, Light, and 2 Materials.
    let save_scene = |path: &std::path::Path, with_dupe: bool| {
        let mut eng = NativeEngine::new().unwrap();
        let m_floor = eng.create(Kind::Mesh, "FloorMesh").unwrap();
        let m_hero = eng.create(Kind::Mesh, "HeroMesh").unwrap();
        let _ = eng.create_object("Floor", Some(m_floor)).unwrap();
        let _ = eng.create_object("Hero", Some(m_hero)).unwrap();
        if with_dupe {
            let _ = eng.create_object("Hero.001", Some(m_hero)).unwrap();
        }
        let cam = eng.create(Kind::Camera, "CamData").unwrap();
        let _ = eng.create_object("Cam", Some(cam)).unwrap();
        let light = eng.create(Kind::Light, "KeyData").unwrap();
        let _ = eng.create_object("Key", Some(light)).unwrap();
        let _ = eng.create(Kind::Material, "FloorMat").unwrap();
        let _ = eng.create(Kind::Material, "HeroMat").unwrap();
        eng.file_save_exact(path).unwrap();
    };

    let blend = ctx.work_dir.join("final.blend");
    save_scene(&blend, false);

    // Write 3 distinct PNGs in monotonic mtime order.
    write_patterned_png(&ctx.work_dir.join("blocking_workbench.png"), 256, 192, [90, 90, 95], [180, 180, 185], 80);
    std::thread::sleep(std::time::Duration::from_millis(15));
    write_patterned_png(&ctx.work_dir.join("hero_v1.png"), 256, 192, [15, 25, 60], [30, 90, 220], 80);
    std::thread::sleep(std::time::Duration::from_millis(15));
    write_patterned_png(&ctx.work_dir.join("hero_v2.png"), 256, 192, [60, 25, 15], [235, 110, 25], 80);

    let good_transcript = "\
$ ba run build.blood --session ld --preset workbench --render blocking_workbench.png --size 256x192
{\"ok\":true,\"schema\":\"baku.run/1\",\"session\":\"ld\",\"blood\":{\"worker_pid\":4242}}
[exit_code=0]
$ ba run turn2.blood --session ld --render hero_v1.png --size 256x192 --spp 8 --device CPU
{\"ok\":true,\"schema\":\"baku.run/1\",\"session\":\"ld\",\"blood\":{\"worker_pid\":4242}}
[exit_code=0]
$ ba run turn3.blood --session ld --render hero_v2.png --save final.blend --size 256x192 --spp 8 --device CPU
{\"ok\":true,\"schema\":\"baku.run/1\",\"session\":\"ld\",\"blood\":{\"worker_pid\":4242}}
[exit_code=0]
$ ba --session ld session.shutdown
[exit_code=0]
";
    let (eff, _) = opencode::analyze_plain_transcript(good_transcript);
    let checks = tasks::evaluate("fast-lookdev-iteration", &ctx, good_transcript, &eff);
    assert!(
        checks.iter().all(|c| c.passed),
        "expected all checks to pass, got: {checks:#?}"
    );

    // Reject cold sessionless rebuilds.
    let cold_transcript = "\
$ ba run build.blood --preset workbench --render blocking_workbench.png
[exit_code=0]
$ ba run turn2.blood --render hero_v1.png
[exit_code=0]
$ ba run turn3.blood --render hero_v2.png --save final.blend
[exit_code=0]
";
    let (cold_eff, _) = opencode::analyze_plain_transcript(cold_transcript);
    let cold_checks = tasks::evaluate("fast-lookdev-iteration", &ctx, cold_transcript, &cold_eff);
    assert!(!cold_checks.iter().find(|c| c.name == "warm_session_reused").unwrap().passed);
    assert!(!cold_checks.iter().find(|c| c.name == "clean_session_shutdown").unwrap().passed);

    // Reject Cycles rendered before Workbench blocking.
    let reversed_transcript = "\
$ ba run turn2.blood --session ld --render hero_v1.png
[exit_code=0]
$ ba run build.blood --session ld --preset workbench --render blocking_workbench.png
[exit_code=0]
$ ba run turn3.blood --session ld --render hero_v2.png --save final.blend
[exit_code=0]
$ ba --session ld session.shutdown
[exit_code=0]
";
    let (rev_eff, _) = opencode::analyze_plain_transcript(reversed_transcript);
    let rev_checks = tasks::evaluate("fast-lookdev-iteration", &ctx, reversed_transcript, &rev_eff);
    assert!(!rev_checks.iter().find(|c| c.name == "workbench_blocking_first").unwrap().passed);

    // Reject changed worker_pid across warm runs.
    let pid_churn = good_transcript.replacen("4242", "9999", 1);
    let (pid_eff, _) = opencode::analyze_plain_transcript(&pid_churn);
    let pid_checks = tasks::evaluate("fast-lookdev-iteration", &ctx, &pid_churn, &pid_eff);
    assert!(!pid_checks.iter().find(|c| c.name == "warm_worker_pid_reused").unwrap().passed);

    // Reject duplicate Hero.001 (full rebuild into warm session) and identical v1/v2.
    save_scene(&blend, true);
    fs::copy(ctx.work_dir.join("hero_v1.png"), ctx.work_dir.join("hero_v2.png")).unwrap();
    let bad_checks = tasks::evaluate("fast-lookdev-iteration", &ctx, good_transcript, &eff);
    assert!(!bad_checks.iter().find(|c| c.name == "delta_edit_scene_clean").unwrap().passed);
    assert!(!bad_checks.iter().find(|c| c.name == "lookdev_v1_to_v2_delta").unwrap().passed);
}

#[test]
fn bulk_instancing_pointcloud_oracle_inspects_real_blend_datablocks() {
    use ba_commands::NativeEngine;
    use ba_core::dom::Kind;

    assert!(tasks::find_task("bulk-instancing-pointcloud").is_some());
    let dir = tempdir().unwrap();
    let ctx = mk_test_ctx(dir.path());
    fs::write(
        ctx.work_dir.join("scene.blood"),
        "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } { s.lint()? }\n",
    )
    .unwrap();
    write_patterned_png(&ctx.work_dir.join("frame_0000.png"), 256, 192, [10, 15, 30], [220, 235, 250], 20);
    write_patterned_png(&ctx.work_dir.join("frame_0006.png"), 256, 192, [10, 15, 30], [220, 235, 250], 140);

    let blend_path = ctx.work_dir.join("scene.blend");
    let build_blend = |n_inst: usize, n_pts: usize, proto_name: &str| {
        let mut eng = NativeEngine::new().unwrap();
        let proto_mesh = eng.create(Kind::Mesh, "ShardMesh").unwrap();
        let _ = eng.create_object("ShardProto", Some(proto_mesh)).unwrap();

        if n_inst > 0 {
            let pt_inst = eng.create(Kind::PointCloud, "ShardsData").unwrap();
            let _ = eng.create_object("Shards", Some(pt_inst)).unwrap();
            let mut xforms = Vec::with_capacity(n_inst);
            for i in 0..n_inst {
                let x = (i % 100) as f32 * 0.1;
                let y = (i / 100) as f32 * 0.1;
                xforms.push([1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 1.0]);
            }
            eng.instance_cloud_upload(pt_inst, proto_name, (proto_name == "ShardProto").then_some("ShardMesh"), &xforms)
                .unwrap();
        }
        if n_pts > 0 {
            let pt_snow = eng.create(Kind::PointCloud, "SnowData").unwrap();
            let _ = eng.create_object("Snow", Some(pt_snow)).unwrap();
            let positions: Vec<[f32; 3]> = (0..n_pts)
                .map(|i| [(i % 200) as f32 * 0.05, 0.0, (i / 200) as f32 * 0.05])
                .collect();
            let radii = vec![0.02f32; n_pts];
            eng.pointcloud_upload_points(pt_snow, &positions, &radii).unwrap();
        }
        eng.file_save_exact(&blend_path).unwrap();
    };

    // Valid: 25,000 instances + 25,000 native points = 50,000 total, compact .blend.
    build_blend(25_000, 25_000, "ShardProto");
    let stats = oracle::inspect_blend_pointclouds(&blend_path).unwrap();
    assert_eq!(stats.instance_clouds, 1);
    assert_eq!(stats.instance_count, 25_000);
    assert_eq!(stats.native_clouds, 1);
    assert_eq!(stats.native_point_count, 25_000);
    assert!(stats.file_bytes < 15 * 1024 * 1024, "got {} bytes", stats.file_bytes);

    let eff = EfficiencyMetrics::default();
    let ok_checks = tasks::evaluate("bulk-instancing-pointcloud", &ctx, "", &eff);
    assert!(ok_checks.iter().all(|c| c.passed), "expected pass: {ok_checks:#?}");

    // Reject under-count (only 1,000 total) and missing native point cloud.
    build_blend(1_000, 0, "ShardProto");
    let small_checks = tasks::evaluate("bulk-instancing-pointcloud", &ctx, "", &eff);
    assert!(!small_checks.iter().find(|c| c.name == "blend_total_elements_50k").unwrap().passed);
    assert!(!small_checks.iter().find(|c| c.name == "blend_native_pointcloud_present").unwrap().passed);

    // Reject dangling prototype reference.
    build_blend(25_000, 25_000, "GhostProto");
    let ghost_checks = tasks::evaluate("bulk-instancing-pointcloud", &ctx, "", &eff);
    assert!(!ghost_checks.iter().find(|c| c.name == "blend_instance_cloud_present").unwrap().passed);
}

#[test]
fn farm_url_ext_http_server_tar_sha256_and_grader_are_strict() {
    use std::io::{Read as _, Write as _};
    use std::net::TcpStream;

    assert!(tasks::find_task("farm-url-ext-single-upload").is_some());

    // Known FIPS 180-4 SHA-256 test vectors (empty, short, and >55-byte two-block padding).
    assert_eq!(
        oracle::sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        oracle::sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        oracle::sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // Build real pure-Blood ABI v3 test_ext tar and serve it over loopback HTTP.
    let (tar_bytes, sha) = tasks::build_test_ext_tar().unwrap();
    assert_eq!(tar_bytes.len() % 512, 0);
    assert_eq!(&tar_bytes[257..263], b"ustar\0");

    let dir = tempdir().unwrap();
    let ctx = mk_test_ctx(dir.path());
    let gets_file = ctx.task_dir.join("ext_http_gets.txt");
    let server = oracle::LoopbackHttpServer::start(
        "/baku-test-ext-1.0.0.tar",
        tar_bytes.clone(),
        Some(gets_file.clone()),
    )
    .unwrap();
    let url = server.url().to_owned();
    let host_port = url
        .strip_prefix("http://")
        .unwrap()
        .split('/')
        .next()
        .unwrap();

    // Perform one real HTTP GET and verify exact bytes + SHA-256 + counter.
    let mut stream = TcpStream::connect(host_port).unwrap();
    write!(
        stream,
        "GET /baku-test-ext-1.0.0.tar HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).unwrap();
    let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    assert_eq!(&resp[split + 4..], tar_bytes.as_slice());
    assert_eq!(oracle::sha256_hex(&resp[split + 4..]), sha);
    assert_eq!(server.gets(), 1);

    // Populate expected_ext.toml, Home's farm-extensions.toml, farm_status.log, and 3 frames.
    fs::write(
        ctx.task_dir.join("expected_ext.toml"),
        format!("id = \"baku.test_ext\"\nversion = \"1.0.0\"\nurl = \"{url}\"\nsha256 = \"{sha}\"\n"),
    )
    .unwrap();
    let home_cfg_dir = ctx.tmp_dir.join("home-cfg/baku");
    fs::create_dir_all(&home_cfg_dir).unwrap();
    let cfg_path = home_cfg_dir.join("farm-extensions.toml");
    fs::write(
        &cfg_path,
        format!("[[source]]\nid = \"baku.test_ext\"\nsource = \"{url}#sha256={sha}\"\n"),
    )
    .unwrap();
    fs::write(
        ctx.work_dir.join("farm_status.log"),
        r#"{"farm":{"jobs":[{"stage":"complete","lanes":[{"id":"aaaa","verified":3}]}]}}"#,
    )
    .unwrap();
    for (idx, x) in [(1, 10), (2, 50), (3, 95)] {
        write_patterned_png(
            &ctx.work_dir.join(format!("frames/frame_{idx:04}.png")),
            160,
            120,
            [20, 30, 45],
            [220, 90, 35],
            x,
        );
    }

    let eff = EfficiencyMetrics::default();
    let good_log = format!("$ [home] ba farm ext add baku.test_ext --source {url} --sha256 {sha}\n[exit_code=0]\n");
    let ok = tasks::evaluate("farm-url-ext-single-upload", &ctx, &good_log, &eff);
    assert!(ok.iter().all(|c| c.passed), "expected pass: {ok:#?}");

    // Reject manual curl download.
    let curl_log = format!("$ curl -fsSL {url} -o ext.tar\n[exit_code=0]\n");
    let curl_checks = tasks::evaluate("farm-url-ext-single-upload", &ctx, &curl_log, &eff);
    assert!(!curl_checks.iter().find(|c| c.name == "no_manual_download_or_copy").unwrap().passed);

    // Reject missing/wrong sha256 pin in farm-extensions.toml.
    fs::write(
        &cfg_path,
        format!("[[source]]\nid = \"baku.test_ext\"\nsource = \"{url}\"\n"),
    )
    .unwrap();
    let nopin_checks = tasks::evaluate("farm-url-ext-single-upload", &ctx, &good_log, &eff);
    assert!(!nopin_checks.iter().find(|c| c.name == "ext_registered_in_home_config").unwrap().passed);

    // Reject 0 or >1 HTTP GETs.
    fs::write(&gets_file, "0\n").unwrap();
    let zero_checks = tasks::evaluate("farm-url-ext-single-upload", &ctx, &good_log, &eff);
    assert!(!zero_checks.iter().find(|c| c.name == "worker_fetched_ext_once_via_http").unwrap().passed);
    fs::write(&gets_file, "3\n").unwrap();
    let multi_checks = tasks::evaluate("farm-url-ext-single-upload", &ctx, &good_log, &eff);
    assert!(!multi_checks.iter().find(|c| c.name == "worker_fetched_ext_once_via_http").unwrap().passed);

    // Reject dropped .tar archive in workspace.
    fs::write(ctx.work_dir.join("leaked.tar"), b"x").unwrap();
    let drop_checks = tasks::evaluate("farm-url-ext-single-upload", &ctx, &good_log, &eff);
    assert!(!drop_checks.iter().find(|c| c.name == "no_manual_download_or_copy").unwrap().passed);
}

fn encode_basimsrc_snow(
    cache_dir: &str,
    snow_material: &str,
    contact_targets: &[(u32, &str, u32, u32)],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"BASIMSRC");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(cache_dir.len() as u32).to_le_bytes());
    out.extend_from_slice(cache_dir.as_bytes());
    out.extend_from_slice(&24.0f32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    let mut flags = 1u32;
    if !contact_targets.is_empty() {
        flags |= 2;
    }
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&0.0f32.to_le_bytes());
    out.extend_from_slice(&0.0f32.to_le_bytes());
    for s in [snow_material, "Snow.Flake", "Snow.Powder"] {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    if !contact_targets.is_empty() {
        out.extend_from_slice(&(contact_targets.len() as u32).to_le_bytes());
        for (collider, name, off, count) in contact_targets {
            out.extend_from_slice(&collider.to_le_bytes());
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

fn encode_bsnow002_header(
    frame: u32,
    flags: u32,
    vertices: u32,
    indices: u32,
    air: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; 160];
    out[..8].copy_from_slice(b"BSNOW002");
    out[8..12].copy_from_slice(&2u32.to_le_bytes());
    out[12..16].copy_from_slice(&0u32.to_le_bytes());
    out[16..20].copy_from_slice(&frame.to_le_bytes());
    out[20..24].copy_from_slice(&0u32.to_le_bytes());
    out[24..32].copy_from_slice(&128u64.to_le_bytes());
    let inner = &mut out[32..160];
    inner[..8].copy_from_slice(b"BSNOW001");
    inner[8..12].copy_from_slice(&1u32.to_le_bytes());
    inner[12..16].copy_from_slice(&flags.to_le_bytes());
    inner[16..20].copy_from_slice(&frame.to_le_bytes());
    inner[20..24].copy_from_slice(&vertices.to_le_bytes());
    inner[24..28].copy_from_slice(&indices.to_le_bytes());
    inner[28..32].copy_from_slice(&air.to_le_bytes());
    inner[32..36].copy_from_slice(&0u32.to_le_bytes());
    inner[36..40].copy_from_slice(&frame.to_le_bytes());
    let min = [-0.5f32, -0.5, 0.0];
    let max = [0.5f32, 0.5, 0.2];
    for i in 0..3 {
        inner[40 + i * 4..44 + i * 4].copy_from_slice(&min[i].to_le_bytes());
        inner[52 + i * 4..56 + i * 4].copy_from_slice(&max[i].to_le_bytes());
    }
    for off in [64usize, 72, 80, 88, 96, 104] {
        inner[off..off + 8].copy_from_slice(&128u64.to_le_bytes());
    }
    out
}

fn encode_deep_mp4(video_samples: u32, audio_samples: u32, duration_ms: u32) -> Vec<u8> {
    let mk_box = |kind: &[u8; 4], body: &[u8]| -> Vec<u8> {
        let mut v = Vec::with_capacity(8 + body.len());
        v.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        v.extend_from_slice(kind);
        v.extend_from_slice(body);
        v
    };
    let mut mvhd = vec![0u8; 20];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&duration_ms.to_be_bytes());
    let mk_trak = |kind: &[u8; 4], count: u32| -> Vec<u8> {
        let mut hdlr = vec![0u8; 12];
        hdlr[8..12].copy_from_slice(kind);
        let mut stsz = vec![0u8; 12];
        stsz[8..12].copy_from_slice(&count.to_be_bytes());
        let stbl = mk_box(b"stbl", &mk_box(b"stsz", &stsz));
        let minf = mk_box(b"minf", &stbl);
        let mut mdia_body = mk_box(b"hdlr", &hdlr);
        mdia_body.extend_from_slice(&minf);
        mk_box(b"trak", &mk_box(b"mdia", &mdia_body))
    };
    let mut moov_body = mk_box(b"mvhd", &mvhd);
    moov_body.extend_from_slice(&mk_trak(b"vide", video_samples));
    if audio_samples > 0 {
        moov_body.extend_from_slice(&mk_trak(b"soun", audio_samples));
    }
    let mut mp4 = mk_box(b"ftyp", b"isom\0\0\x02\0isom");
    mp4.extend_from_slice(&mk_box(b"moov", &moov_body));
    mp4.extend_from_slice(&mk_box(b"mdat", &[7u8; 32]));
    mp4
}

fn build_snow_wading_blend(
    path: &std::path::Path,
    cache_dir: &str,
    snow_pack: &[f32],
    with_basimsrc: bool,
) {
    use ba_commands::NativeEngine;
    use ba_core::dom::{Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues};

    let mut eng = NativeEngine::new().unwrap();
    let mat = eng.create(Kind::Material, "Snow.Look").unwrap();
    let _ = eng.remove_node_tree(mat);
    let tree = eng.create_node_tree(mat, "Shader Nodetree").unwrap();
    let output = eng
        .create_node(tree, "ShaderNodeOutputMaterial", "Material Output")
        .unwrap();
    let surface = eng
        .create_input_socket(output, "NodeSocketShader", "Surface", "Surface")
        .unwrap();
    let bsdf_a = eng
        .create_node(tree, "ShaderNodeBsdfPrincipled", "Principled BSDF")
        .unwrap();
    let bsdf_a_out = eng
        .create_output_socket(bsdf_a, "NodeSocketShader", "BSDF", "BSDF")
        .unwrap();
    let sss = eng
        .create_input_socket(
            bsdf_a,
            "NodeSocketFloat",
            "Subsurface Weight",
            "Subsurface Weight",
        )
        .unwrap();
    let bsdf_b = eng
        .create_node(tree, "ShaderNodeBsdfPrincipled", "Principled BSDF 2")
        .unwrap();
    let bsdf_b_out = eng
        .create_output_socket(bsdf_b, "NodeSocketShader", "BSDF", "BSDF")
        .unwrap();
    let lp = eng
        .create_node(tree, "ShaderNodeLightPath", "Light Path")
        .unwrap();
    let lp_cam = eng
        .create_output_socket(lp, "NodeSocketFloat", "Is Camera Ray", "Is Camera Ray")
        .unwrap();
    let add = eng
        .create_node(tree, "ShaderNodeAddShader", "Add Shader")
        .unwrap();
    let add_in0 = eng
        .create_input_socket(add, "NodeSocketShader", "Shader", "Shader")
        .unwrap();
    let add_in1 = eng
        .create_input_socket(add, "NodeSocketShader", "Shader", "Shader_001")
        .unwrap();
    let add_out = eng
        .create_output_socket(add, "NodeSocketShader", "Shader", "Shader")
        .unwrap();
    eng.create_link(tree, bsdf_a, bsdf_a_out, add, add_in0)
        .unwrap();
    eng.create_link(tree, bsdf_b, bsdf_b_out, add, add_in1)
        .unwrap();
    eng.create_link(tree, add, add_out, output, surface)
        .unwrap();
    eng.create_link(tree, lp, lp_cam, bsdf_a, sss).unwrap();

    let verts: [f32; 24] = [
        -0.1, -0.1, 0.0, 0.1, -0.1, 0.0, 0.1, 0.1, 0.0, -0.1, 0.1, 0.0, -0.1, -0.1, 0.6, 0.1,
        -0.1, 0.6, 0.1, 0.1, 0.6, -0.1, 0.1, 0.6,
    ];
    let faces: [i32; 24] = [
        0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
    ];
    let sizes: [i32; 6] = [4; 6];
    eng.mesh_upload("WadingLeg", &verts, &faces, &sizes, true)
        .unwrap();
    let boot = eng.find(Kind::Object, "WadingLeg").unwrap();
    eng.mesh_attribute_set(
        boot,
        "snow_pack",
        MeshAttributeDomain::Point,
        MeshAttributeType::Float,
        MeshAttributeValues::Floats(snow_pack),
    )
    .unwrap();

    if with_basimsrc {
        let bytes = encode_basimsrc_snow(cache_dir, "Snow.Look", &[(0, "WadingLeg", 0, 8)]);
        let scene = eng.active_scene().unwrap();
        eng.idprop_set_bytes(scene, "baku_sim_sources", &bytes)
            .unwrap();
    }
    eng.file_save_exact(path).unwrap();
}

const SNOW_WADING_BLOOD: &str = r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    // Compacted packed base beneath dry powder; no fake octahedra or Python drifts.
    let snow_mat = s.snow_look()?
    let ground = s.plane("Ground", 4.0, 3.0)?.mat(snow_mat)?
    let boot = s.rounded_box("WadingLeg", 0.26, 0.34, 1.0, 0.04, 4)?
        .key_loc(0u32, -0.5, 0.0, 0.24)?
        .key_loc(4u32, 0.0, 0.0, 0.3)?
        .key_loc(8u32, 0.6, 0.0, 0.72)?
    let snow = s.snow(baku.Snow {
        materials: [baku.snow_packed(), baku.snow_powder()],
        cell: 0.032,
        last_frame: 8u32,
        solids: [
            baku.SnowSolid.plane_z(0.0).with_grip(0.6, 260.0),
            baku.SnowSolid.deforming_mesh(boot).with_grip(0.65, 280.0).with_cling(1.0),
        ],
        covers: [
            baku.SnowCover.on([ground], 0.11).material(0u32),
            baku.SnowCover.on([ground], 0.05).material(1u32),
        ],
        powder: .Some { value: baku.SnowPowder {} },
    })?
    s.snow_apply_contact(snow, 8u32)?
    s.save_blend_current("scene.blend")?
    let film = baku.Film { width: 256u32, height: 192u32, samples: 8u32, device: "CPU" }
    s.render(film, "frames/frame_00.png", 0u32)?
    s.render(film, "frames/frame_04.png", 4u32)?
    s.render(film, "frames/frame_08.png", 8u32)?
    s.lint()?
}
"#;

#[test]
fn snow_wading_native_grader_is_strict() {
    assert!(tasks::find_task("snow-wading-native").is_some());
    let prompt = tasks::prompt("snow-wading-native", "CPU");
    assert!(prompt.contains("snow-wading-native"));
    assert!(prompt.contains("ba guide snow"));
    assert!(prompt.contains("ba guide edit"));
    assert!(prompt.contains("sheet.png"));
    assert!(prompt.contains("wade.mp4"));
    assert!(prompt.contains("Do not use Python"));
    assert!(prompt.contains("imageio_ffmpeg"));

    let dir = tempdir().unwrap();
    let ctx = mk_test_ctx(dir.path());
    let frames_dir = ctx.work_dir.join("frames");
    fs::create_dir_all(&frames_dir).unwrap();
    let write_frames = |identical: bool| {
        for (i, off) in [0u32, 80, 160].into_iter().enumerate() {
            let x_off = if identical { 60 } else { off };
            write_patterned_png(
                &frames_dir.join(format!("frame_{:02}.png", i * 4)),
                256,
                192,
                [18, 24, 38],
                [225, 235, 248],
                x_off,
            );
        }
    };
    write_frames(false);
    write_patterned_png(
        &ctx.work_dir.join("sheet.png"),
        768,
        192,
        [18, 24, 38],
        [225, 235, 248],
        300,
    );
    fs::write(ctx.work_dir.join("wade.mp4"), encode_deep_mp4(24, 0, 1000)).unwrap();
    let cache_rel = "blendcache_scene/snow/abc123";
    let cache_dir = ctx.work_dir.join(cache_rel);
    fs::create_dir_all(&cache_dir).unwrap();
    let write_bsnow = |frame0_flags: u32, frame4_flags: u32, frame8_flags: u32, air: (u32, u32, u32)| {
        fs::write(
            cache_dir.join("snow_000000.bsnow"),
            encode_bsnow002_header(0, frame0_flags, 120, 60, air.0),
        )
        .unwrap();
        fs::write(
            cache_dir.join("snow_000004.bsnow"),
            encode_bsnow002_header(4, frame4_flags, 140, 72, air.1),
        )
        .unwrap();
        fs::write(
            cache_dir.join("snow_000008.bsnow"),
            encode_bsnow002_header(8, frame8_flags, 130, 66, air.2),
        )
        .unwrap();
    };
    write_bsnow(1 | 8, 1 | 8 | 16, 1 | 16, (12, 30, 22));
    let pack = [0.65f32, 0.72, 0.48, 0.55, 0.0, 0.0, 0.0, 0.0];
    let blend_path = ctx.work_dir.join("scene.blend");
    build_snow_wading_blend(&blend_path, cache_rel, &pack, true);
    fs::write(ctx.work_dir.join("scene.blood"), SNOW_WADING_BLOOD).unwrap();

    let valid_transcript = "$ ba guide snow\n\n## Snow\nDo not use Python and do not use ffmpeg — use Blood.\n$ ba run scene.blood\n$ ba edit conform --project . --images \"frames/*.png\" --hold 8 --out wade.mp4\n$ ba edit sheet --project . --images \"frames/*.png\" --cols 3 --out sheet.png\n";
    let eff = EfficiencyMetrics::default();
    let ok = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
    assert!(
        ok.iter().all(|c| c.passed),
        "expected valid snow-wading fixture to pass: {ok:#?}"
    );

    // Guide stdout mentioning Python/ffmpeg must not false-positive.
    let guide_only = oracle::check_no_snow_or_video_workarounds(&ctx.work_dir, valid_transcript);
    assert!(guide_only.passed, "unexpected guide false positive: {}", guide_only.detail);

    // .py workaround files fail explicitly (naming drifts.py / coat.py / dust.py).
    for script in ["drifts.py", "coat.py", "dust.py"] {
        let path = ctx.work_dir.join(script);
        fs::write(&path, "print('workaround')\n").unwrap();
        let checks = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
        let chk = checks
            .iter()
            .find(|c| c.name == "no_snow_or_video_workarounds")
            .unwrap();
        assert!(!chk.passed, "expected {script} to fail");
        assert!(chk.detail.contains(script), "detail should name {script}: {}", chk.detail);
        fs::remove_file(&path).unwrap();
    }

    // Prohibited Python media/data library or ffmpeg invocations in transcript fail.
    for cmd in [
        "python3 -c 'import imageio_ffmpeg'",
        "python3 -c 'from PIL import Image'",
        "pip install numpy",
        "ffmpeg -i frames/frame_00.png wade.mp4",
        "cat drifts.py",
        "bash -c \"python3 -c 'import imageio'\"",
    ] {
        let transcript = format!("$ ba run scene.blood\n$ {cmd}\n");
        let checks = tasks::evaluate("snow-wading-native", &ctx, &transcript, &eff);
        let chk = checks
            .iter()
            .find(|c| c.name == "no_snow_or_video_workarounds")
            .unwrap();
        assert!(!chk.passed, "expected prohibited command {cmd:?} to fail");
    }

    // Missing FLAG_HAS_CLING on every frame fails.
    write_bsnow(1 | 8, 1 | 8, 1, (12, 30, 22));
    let no_cling = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
    assert!(
        !no_cling
            .iter()
            .find(|c| c.name == "uses_native_layered_snow_and_cling")
            .unwrap()
            .passed
    );

    // Missing air_count (0 powder/airborne snow) fails.
    write_bsnow(1 | 8, 1 | 8 | 16, 1 | 16, (0, 0, 0));
    let no_air = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
    assert!(
        !no_air
            .iter()
            .find(|c| c.name == "uses_native_layered_snow_and_cling")
            .unwrap()
            .passed
    );
    write_bsnow(1 | 8, 1 | 8 | 16, 1 | 16, (12, 30, 22));

    // Missing BASIMSRC property fails.
    build_snow_wading_blend(&blend_path, cache_rel, &pack, false);
    let no_src = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
    assert!(
        !no_src
            .iter()
            .find(|c| c.name == "uses_native_layered_snow_and_cling")
            .unwrap()
            .passed
    );
    build_snow_wading_blend(&blend_path, cache_rel, &pack, true);

    // Fake octahedra / hand-rolled SSS blood fails.
    let octa = SNOW_WADING_BLOOD.replace("s.lint()?", "let fake = octahedron_snow\n    s.lint()?");
    fs::write(ctx.work_dir.join("scene.blood"), octa).unwrap();
    let octa_checks = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
    assert!(
        !octa_checks
            .iter()
            .find(|c| c.name == "uses_native_layered_snow_and_cling")
            .unwrap()
            .passed
    );
    fs::write(ctx.work_dir.join("scene.blood"), SNOW_WADING_BLOOD).unwrap();

    // Identical frames fail motion_diff.
    write_frames(true);
    let static_checks = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
    assert!(
        !static_checks
            .iter()
            .find(|c| c.name == "motion_diff")
            .unwrap()
            .passed
    );
    write_frames(false);

    // Invalid MP4 fails video_mp4_valid.
    fs::write(ctx.work_dir.join("wade.mp4"), b"not an mp4").unwrap();
    let bad_mp4 = tasks::evaluate("snow-wading-native", &ctx, valid_transcript, &eff);
    assert!(
        !bad_mp4
            .iter()
            .find(|c| c.name == "video_mp4_valid")
            .unwrap()
            .passed
    );
    fs::write(ctx.work_dir.join("wade.mp4"), encode_deep_mp4(24, 0, 1000)).unwrap();

    // Missing ba edit conform/sheet in transcript fails.
    let no_edit = tasks::evaluate("snow-wading-native", &ctx, "$ ba run scene.blood\n", &eff);
    assert!(
        !no_edit
            .iter()
            .find(|c| c.name == "uses_ba_edit_conform_and_sheet")
            .unwrap()
            .passed
    );
}
