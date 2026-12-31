//! Independent Blender 5.3.0 (02f0899d78e3) FCurve.evaluate samples.
//! Keys (1,0), (11,1); free handles (9,.15) and (2,.7). Sample three
//! off-center times to distinguish easing directions and period scaling.
use ba_anim::fcurve;
use ba_data_abi::blend::rig::{FCurve, Keyframe};

#[test]
fn crossing_handles_and_easing() {
    let mut curve = FCurve {
        keyframes: vec![
            Keyframe {
                frame: 1.0,
                co: [1.0, 0.0],
                handle_right: [9.0, 0.15],
                back: 1.7,
                amplitude: 1.3,
                period: 3.4,
                ..Default::default()
            },
            Keyframe {
                frame: 11.0,
                value: 1.0,
                co: [11.0, 1.0],
                handle_left: [2.0, 0.7],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    for (interpolation, easing, values) in [
        (0, 0, [0.0, 0.0, 0.0]),                        // CONSTANT
        (1, 0, [0.15, 0.5, 0.75]),                      // LINEAR
        (2, 0, [0.03816438, 0.5941323, 0.8886232]),     // BEZIER
        (3, 0, [0.5701125, 1.0875, 1.064062]),          // BACK
        (3, 1, [-0.0291375, -0.08750001, 0.1828125]),   // BACK
        (3, 2, [0.5701125, 1.0875, 1.064062]),          // BACK
        (3, 3, [-0.06816375, 0.5, 1.099531]),           // BACK
        (4, 0, [0.1701563, 0.765625, 0.9726563]),       // BOUNCE
        (4, 1, [0.05484372, 0.234375, 0.5273438]),      // BOUNCE
        (4, 2, [0.1701563, 0.765625, 0.9726563]),       // BOUNCE
        (4, 3, [0.03468752, 0.5, 0.8828125]),           // BOUNCE
        (5, 0, [0.01131397, 0.1339746, 0.3385622]),     // CIRC
        (6, 0, [0.003375, 0.125, 0.421875]),            // CUBIC
        (7, 0, [1.223588, 1.025948, 0.9940746]),        // ELASTIC
        (7, 1, [-0.002762136, -0.0259481, -0.1625262]), // ELASTIC
        (7, 2, [1.223588, 1.025948, 0.9940746]),        // ELASTIC
        (7, 3, [0.004814617, 0.5, 1.012974]),           // ELASTIC
        (8, 0, [0.001787319, 0.03030303, 0.175972]),    // EXPO
        (9, 0, [0.0225, 0.25, 0.5625]),                 // QUAD
        (10, 0, [0.0005062501, 0.0625, 0.3164063]),     // QUART
        (11, 0, [0.00007593751, 0.03125, 0.2373047]),   // QUINT
        (12, 0, [0.02763009, 0.2928932, 0.6173166]),    // SINE
    ] {
        curve.keyframes[0].interpolation = interpolation;
        curve.keyframes[0].easing = easing;
        for (frame, expected) in [2.5, 6.0, 8.5].into_iter().zip(values) {
            let value = fcurve::evaluate(&curve, frame).unwrap();
            assert!(
                (value - expected).abs() < 2e-6,
                "ipo={interpolation} easing={easing} at {frame}: expected {expected} got {value}"
            );
        }
    }
}
