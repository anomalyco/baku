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

#[test]
#[ignore = "requires GPU"]
fn fine_cuff_keeps_clearance() {
    // Each hoop edge is ~1 mm. A feasible 2.5% expansion must not be
    // removed as excess strain merely because the tessellation is fine.
    const N: usize = 256;
    let rest = 0.086 * (std::f32::consts::PI / N as f32).sin();
    let frames = temporal_fixture::cylinder::<256>(true, 0.001, false);
    for (f, points) in frames.iter().enumerate() {
        let radius = 0.04 + 0.001 * (f as f32 * 0.17).sin();
        for ring in points.as_chunks::<N>().0 {
            for (i, p) in ring.iter().enumerate() {
                let q = ring[(i + 1) % N];
                assert!(p[0].hypot(p[1]) >= radius + 0.0024, "lost clearance: {p:?}");
                assert!(
                    glam::Vec3::from(*p).distance(q.into()) < rest * 1.05,
                    "stretched hoop: {p:?} {q:?}"
                );
            }
        }
    }
}
