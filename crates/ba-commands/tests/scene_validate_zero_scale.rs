//! A zero scale at the current frame can be intentional. Both health reports should
//! point only at axes left at zero without animation.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::shared_engine;
use serde_json::{Value, json};

fn reports(body: &'static str) -> (Value, Value) {
    shared_engine(move |engine| {
        let handlers = HandlerRegistry::new();
        let specs = SpecRegistry::load_all();
        let mut state = SessionState::new("teartest-zero-scale");
        let mut cfg = BaConfig::default();
        let mut ok = |cmd: &str, params: Value| {
            handlers
                .dispatch(cmd, &params, engine, &mut state, &mut cfg, &specs)
                .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
        };
        ok("session.reset", json!({}));
        let code = [
            r#"
            function empty(name, scale = [0, 1, 1]) {
                const ob = D.objects.new(name, null);
                C.scene.collection.objects.link(ob);
                ob.scale = scale;
                return ob;
            }
            function spark(name) {
                const ob = empty(name, [0, 0, 0]);
                ob.keyframe_insert('scale', -1, 1);
                ob.scale = [1, 1, 1];
                ob.keyframe_insert('scale', -1, 2);
                return ob;
            }
            "#,
            body,
            "C.scene.frame_set(1);",
        ]
        .join("\n");
        let run = ok("script.run", json!({"code": code}));
        (ok("scene.validate", json!({})), run)
    })
}

fn zeros(issues: &Value) -> Vec<&str> {
    let mut names: Vec<_> = issues
        .as_array()
        .into_iter()
        .flatten()
        .filter(|issue| issue["code"] == "zero_scale")
        .map(|issue| issue["object"].as_str().unwrap())
        .collect();
    names.sort_unstable();
    names
}

#[test]
fn keyed_and_driven_pop_ins_do_not_warn_on_the_zero_frame() {
    let (report, run) = reports(
        r#"
        const pop = spark("Spark");
        const driven = empty("Driven");
        driven.driver_add("scale", 0).driver.expression = "frame - 1";
        C.scene.frame_set(2);
        const open = [...pop.scale, driven.scale.x];
        C.scene.frame_set(1);
        return [open, [...pop.scale, driven.scale.x]];
    "#,
    );
    assert_eq!(run["result"], json!([[1, 1, 1, 1], [0, 0, 0, 0]]), "{run}");
    assert_eq!(report["info_count"], 0, "{report}");
    assert!(run.get("problems").is_none(), "{run}");
}

#[test]
fn static_and_unrelated_animation_still_warn() {
    let (report, run) = reports(
        r#"
        empty("Static");
        empty("Key").keyframe_insert("location", 0, 1);
        empty("Driver").driver_add("location", 0).driver.expression = "frame";
    "#,
    );
    let expected = ["Driver", "Key", "Static"];
    assert_eq!(zeros(&report["issues"]), expected, "{report}");
    assert_eq!(zeros(&run["problems"]["top"]), expected, "{run}");
}

#[test]
fn only_the_bound_slot_and_the_animated_axes_are_exempt() {
    let (report, run) = reports(
        r#"
        const action = spark("Spark").animation_data.action;
        const other = empty("OtherSlot");
        other.animation_data_create();
        other.animation_data.action = action;
        other.animation_data.action_slot = action.slots.new("OBJECT", "OtherSlot");
        other.keyframe_insert("location", 0, 1);

        const mixed = empty("Mixed", [0, 0, 0]);
        mixed.keyframe_insert("scale", 0, 1);
        mixed.scale.x = 1;
        mixed.keyframe_insert("scale", 0, 2);
        mixed.driver_add("scale", 2).driver.expression = "frame - 1";
    "#,
    );
    for issues in [&report["issues"], &run["problems"]["top"]] {
        assert_eq!(zeros(issues), ["Mixed", "OtherSlot"], "{issues}");
        let mixed = issues
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["object"] == "Mixed")
            .unwrap();
        assert!(
            mixed["message"].as_str().unwrap().contains("axis Y."),
            "{mixed}"
        );
    }
}

#[test]
fn pop_ins_do_not_crowd_a_static_zero_out_of_the_script_digest() {
    let (report, run) = reports(
        r#"
        for (let i = 0; i < 12; i++) spark("Spark" + i);
        empty("Stuck");
    "#,
    );
    assert_eq!(zeros(&run["problems"]["top"]), ["Stuck"], "{run}");
    assert_eq!(run["problems"]["info"], 1);
    assert_eq!(zeros(&report["issues"]), ["Stuck"], "{report}");
}

#[test]
fn muted_and_empty_curves_do_not_hide_static_zeros() {
    let (report, run) = reports(
        r#"
        const muted = empty("Muted");
        muted.keyframe_insert("scale", 0, 1);
        const ad = muted.animation_data;
        ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves[0].mute = true;
        const blank = empty("Blank");
        blank.animation_data_create();
        blank.animation_data.action = D.actions.new("BlankAction");
        blank.animation_data.action.fcurve_ensure_for_datablock(blank, "scale", {index: 0});
        const driven = empty("MutedDriver");
        const curve = driven.driver_add("scale", 0);
        curve.driver.expression = "frame - 1";
        curve.mute = true;
    "#,
    );
    let expected = ["Blank", "Muted", "MutedDriver"];
    assert_eq!(zeros(&report["issues"]), expected, "{report}");
    assert_eq!(zeros(&run["problems"]["top"]), expected, "{run}");
}
