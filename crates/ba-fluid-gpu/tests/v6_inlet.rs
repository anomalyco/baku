//! A lip source samples one continuous stream, independent of the solver clock.
use ba_fluid_gpu::{
    DomainConfig, LiquidConfig,
    emitter::{LiquidEmitter, LiquidEmitterShape},
    types::GpuParticle,
};

fn hose() -> (DomainConfig, LiquidEmitter) {
    let domain = DomainConfig {
        resolution: [400, 210, 240],
        domain_min: [-0.13, -0.06825, 0.],
        domain_max: [0.13, 0.06825, 0.156],
        fps: 560.,
        liquid: LiquidConfig {
            v6: true,
            lip_inlet: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let e = serde_json::from_value(serde_json::json!({
        "id":"hose", "enabled":true, "continuous":true, "start_frame":0,
        "shape":{"Jet":{"origin":[-0.098,0,0.066],"direction":[6.5,0,0.82],"radius":0.0054}},
        "initial_velocity":[6.5,0,0.82], "jitter":0.54,"particles_per_cell":6,
        "keyframes":[{"frame":0,"turbulence":0.082,"spread":0.032,"turbulence_scale":0.0032}]
    }))
    .unwrap();
    (domain, e)
}

// Compare at one physical instant, including the part of free flight from
// a shorter interval's end to the common observation time.
fn same_stream(whole: &[GpuParticle], parts: &[GpuParticle], dt: f32, d: &DomainConfig) {
    for (a, b) in whole.iter().zip(parts) {
        for k in 0..3 {
            let v = b.vel_vol[k] + d.gravity[k] * dt;
            let x = b.pos_mass[k] + (b.vel_vol[k] + 0.5 * d.gravity[k] * dt) * dt;
            assert!(
                (a.pos_mass[k] - x).abs() < 1e-6,
                "axis {k}: {} vs {x}",
                a.pos_mass[k]
            );
            assert!(
                (a.vel_vol[k] - v).abs() < 2e-5,
                "axis {k}: {} vs {v}",
                a.vel_vol[k]
            );
        }
        assert_eq!(a.pos_mass[3], b.pos_mass[3]);
        assert_eq!(a.vel_vol[3], b.vel_vol[3]);
    }
}

#[test]
fn turbulent_hose_crossings_survive_frame_and_cfl_splits() {
    let (d, e) = hose();
    let mut twice = d.clone();
    twice.fps *= 2.;
    let frame = 12;
    let whole = e.emit_particles(&d, frame, 77, 100_000).unwrap();
    assert!(whole.len() > 23_000);
    let mut offset = 0;
    for s in 0..2 {
        let part = e
            .emit_particles(&twice, frame * 2 + s, 77, 100_000)
            .unwrap();
        same_stream(
            &whole[offset..],
            &part,
            (1 - s) as f32 * twice.frame_dt(),
            &d,
        );
        offset += part.len();
    }
    assert_eq!(offset, whole.len());

    for cap in [107, 100_000] {
        let full = e.emit_particles(&d, frame, 77, cap).unwrap();
        let mut offset = 0;
        for s in 0..23 {
            let part = e.emit_substep(&d, frame, 77, cap, s, 23).unwrap();
            same_stream(
                &full[offset..],
                &part,
                (22 - s) as f32 * d.frame_dt() / 23.,
                &d,
            );
            offset += part.len();
        }
        assert_eq!(offset, whole.len().min(cap));
    }
}

#[test]
fn unkeyed_stream_has_no_lip_gap_or_density_pulse_at_a_seam() {
    let (mut d, mut e) = hose();
    e.keyframes.clear();
    let radius = 0.0054;
    let speed = 6.5;
    e.shape = LiquidEmitterShape::Jet {
        origin: [0., 0., 0.066],
        direction: [1., 0., 0.],
        radius,
    };
    e.initial_velocity = [speed, 0., 0.];
    d.gravity = [0.; 3];
    let mut v5 = d.clone();
    v5.liquid.v6 = false;
    let mut last: Option<f64> = None;
    let mut samples = Vec::new();
    for f in 0..4 {
        // Session supplies a different jitter seed every frame.
        let batch = e.emit_particles(&d, f, 99 + u64::from(f), 100_000).unwrap();
        let legacy = e
            .emit_particles(&v5, f, 99 + u64::from(f), 100_000)
            .unwrap();
        assert_eq!(batch.len(), legacy.len());
        let pitch = batch[0].vel_vol[3] / (std::f32::consts::PI * radius * radius);
        let length = speed * d.frame_dt();
        assert!(batch.last().unwrap().pos_mass[0] < pitch);
        for p in batch {
            let [x, y, z, m] = p.pos_mass;
            assert!((0.0..=length).contains(&x));
            assert_eq!(m, legacy[0].pos_mass[3]);
            let radial2 = (y * y + (z - 0.066).powi(2)) / radius.powi(2);
            assert!(radial2 <= 1.00001);
            samples.push(radial2);
            let distance = f64::from(f) * f64::from(length) - f64::from(x);
            if let Some(prev) = last {
                // Each thin slab of material contains exactly one crossing,
                // including the slabs straddling two adjacent frames.
                assert!(((distance - prev) / f64::from(pitch) - 1.).abs() < 0.005);
            }
            last = Some(distance);
        }
    }
    // Check equal-area coverage locally (roughly one pitch of material),
    // since a hollow or solid ring could still have the right total flux.
    for slice in samples.as_chunks::<716>().0 {
        let inner = slice.iter().filter(|&&q| q < 0.5).count();
        assert!((330..=386).contains(&inner), "{inner} of 716 in inner half");
    }
}
