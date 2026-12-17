mod temporal_fixture;
use temporal_fixture::{jitter, sleeve};

#[test]
#[ignore = "requires GPU"]
fn fitted_sleeve() {
    for relax in [false, true] {
        let frames = sleeve(relax, 0.0002, true);
        let (rms, flip) = jitter(&frames);
        assert!(
            rms < 0.0005 && flip < 0.30,
            "yield={relax}: {rms} m, {flip} reversals"
        );
    }
}
