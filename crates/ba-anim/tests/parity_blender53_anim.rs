//! Regression tests verifying Blender 5.3.0 parity for F-Curves, F-Modifiers, and NLA.

use ba_anim::{
    action::{self, Values},
    fcurve,
    fmodifier::Noise,
};
use ba_data_abi::blend::rig::{
    Action, ActionChannelBag, ActionLayer, ActionSlot, ActionStrip, AnimData, Cycles, FCurve, Keyframe,
    NlaStrip, NlaTrack,
};

fn lin_key(frame: f32, value: f32) -> Keyframe {
    Keyframe {
        frame,
        value,
        co: [frame, value],
        handle_left: [frame - 1.0, value],
        handle_right: [frame + 1.0, value],
        interpolation: 1, // BEZT_IPO_LIN
        ..Default::default()
    }
}

fn make_action(old: u64, curves: Vec<FCurve>) -> Action {
    Action {
        old,
        name: format!("Act{old}"),
        frame_start: 0.0,
        frame_end: 0.0,
        idroot: 0,
        fcurves: Vec::new(),
        slots: vec![ActionSlot {
            old: old + 100,
            name: "OBObj".into(),
            idtype: 0,
            handle: 1,
            flag: 0,
        }],
        layers: vec![ActionLayer {
            old: old + 200,
            name: "Layer".into(),
            influence: 1.0,
            flags: 0,
            mix_mode: 0,
            strips: vec![ActionStrip {
                old: old + 300,
                strip_type: 0,
                data_index: 0,
                frame_start: f32::NEG_INFINITY,
                frame_end: f32::INFINITY,
                frame_offset: 0.0,
                channelbags: vec![ActionChannelBag {
                    old: old + 400,
                    name: "OBObj".into(),
                    slot_handle: 1,
                    groups: Vec::new(),
                    fcurves: curves,
                }],
            }],
        }],
    }
}

#[test]
fn f_c03_zero_keyframe_fcurve_evaluates_noise_modifier() {
    let fc = FCurve {
        rna_path: "location".into(),
        array_index: 1,
        ..Default::default()
    };
    let noise = Noise {
        size: 1.0,
        strength: 10.0,
        phase: 1.0,
        influence: 1.0,
        roughness: 0.5,
        lacunarity: 2.0,
        ..Default::default()
    };
    let val = fcurve::evaluate_with(&fc, 5.0, &[noise]).unwrap();
    // Stock Blender 5.3.0: -1.2161004543304443
    assert!((val - (-1.216_100_5)).abs() < 1e-4, "got {val}");
}

#[test]
fn f_c08_cycles_restricted_range_and_influence() {
    let mut fc = FCurve {
        rna_path: "location".into(),
        keyframes: vec![lin_key(0.0, 0.0), lin_key(10.0, 10.0)],
        cycles: Some(Cycles {
            after_mode: 2, // REPEAT_OFFSET
            flag: 1 << 4,  // FMODIFIER_FLAG_RANGERESTRICT
            sfra: 0.0,
            efra: 15.0,
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!((fcurve::evaluate(&fc, 12.0).unwrap() - 12.0).abs() < 1e-5);
    assert!((fcurve::evaluate(&fc, 18.0).unwrap() - 10.0).abs() < 1e-5);
    assert!((fcurve::evaluate(&fc, 25.0).unwrap() - 10.0).abs() < 1e-5);

    fc.cycles = Some(Cycles {
        after_mode: 2,
        flag: 1 << 5, // FMODIFIER_FLAG_USEINFLUENCE
        influence: 0.5,
        ..Default::default()
    });
    // Stock Blender 5.3.0: f15 = 15.0, f25 = 20.0
    assert!((fcurve::evaluate(&fc, 15.0).unwrap() - 15.0).abs() < 1e-4);
    assert!((fcurve::evaluate(&fc, 25.0).unwrap() - 20.0).abs() < 1e-4);
}

#[test]
fn f_c09_nla_camera_lens_default_and_mix_modes() {
    let act = make_action(
        1,
        vec![
            FCurve {
                rna_path: "lens".into(),
                keyframes: vec![lin_key(1.0, 80.0), lin_key(11.0, 80.0)],
                ..Default::default()
            },
            FCurve {
                rna_path: "pose.bones[\"B\"].custom_shape_translation".into(),
                keyframes: vec![lin_key(1.0, 4.0), lin_key(11.0, 4.0)],
                ..Default::default()
            },
            FCurve {
                rna_path: "pose.bones[\"B\"].bbone_scalein".into(),
                keyframes: vec![lin_key(1.0, 3.0), lin_key(11.0, 3.0)],
                ..Default::default()
            },
        ],
    );
    let adt = AnimData {
        tracks: vec![NlaTrack {
            strips: vec![NlaStrip {
                action: 1,
                slot_handle: 1,
                start: 1.0,
                end: 11.0,
                actstart: 1.0,
                actend: 11.0,
                repeat: 1.0,
                scale: 1.0,
                influence: 1.0,
                blend_mode: 0,  // REPLACE
                extend_mode: 2, // NOTHING
                blend_in: 10.0,
                ..Default::default()
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    let v6 = action::evaluate(&adt, std::slice::from_ref(&act), 6.0, &Values::new()).unwrap();
    assert!((v6[&("lens".into(), 0)] - 65.0).abs() < 1e-4, "v6={v6:?}");
    let v20 = action::evaluate(&adt, &[act], 20.0, &Values::new()).unwrap();
    assert!((v20[&("lens".into(), 0)] - 50.0).abs() < 1e-4, "v20={v20:?}");
    assert!((v20[&("pose.bones[\"B\"].custom_shape_translation".into(), 0)] - 0.0).abs() < 1e-4);
    assert!((v20[&("pose.bones[\"B\"].bbone_scalein".into(), 0)] - 1.0).abs() < 1e-4);
}

#[test]
fn f_c23_nla_combine_negative_scale_preserves_sibling_channels() {
    let a1 = make_action(
        1,
        vec![
            FCurve { rna_path: "scale".into(), array_index: 0, keyframes: vec![lin_key(1.0, 2.0)], ..Default::default() },
            FCurve { rna_path: "scale".into(), array_index: 1, keyframes: vec![lin_key(1.0, 2.0)], ..Default::default() },
            FCurve { rna_path: "location".into(), array_index: 0, keyframes: vec![lin_key(1.0, 7.0)], ..Default::default() },
        ],
    );
    let a2 = make_action(
        2,
        vec![
            FCurve { rna_path: "scale".into(), array_index: 0, keyframes: vec![lin_key(1.0, -1.0)], ..Default::default() },
            FCurve { rna_path: "scale".into(), array_index: 1, keyframes: vec![lin_key(1.0, 4.0)], ..Default::default() },
        ],
    );
    let adt = AnimData {
        tracks: vec![
            NlaTrack {
                strips: vec![NlaStrip {
                    action: 1, slot_handle: 1, start: 1.0, end: 10.0, actstart: 1.0, actend: 10.0,
                    repeat: 1.0, scale: 1.0, influence: 1.0, blend_mode: 0, extend_mode: 2,
                    ..Default::default()
                }],
                ..Default::default()
            },
            NlaTrack {
                strips: vec![NlaStrip {
                    action: 2, slot_handle: 1, start: 1.0, end: 10.0, actstart: 1.0, actend: 10.0,
                    repeat: 1.0, scale: 1.0, influence: 0.5, blend_mode: 4, // COMBINE
                    extend_mode: 2,
                    flags: 1 << 5, // NLASTRIP_FLAG_USR_INFLUENCE
                    ..Default::default()
                }],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let vals = action::evaluate(&adt, &[a1, a2], 6.0, &Values::new()).unwrap();
    assert!((vals[&("scale".into(), 1)] - 4.0).abs() < 1e-4, "vals={vals:?}");
    assert!((vals[&("location".into(), 0)] - 7.0).abs() < 1e-4, "vals={vals:?}");
}