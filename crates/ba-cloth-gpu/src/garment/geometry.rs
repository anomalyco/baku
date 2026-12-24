//! Tests of `geometry.wgsl`, the closest points every contact is built from.
use super::gpu::{self, Access};
use glam::{DVec3, Vec3};

const KERNEL: &str = "
@group(1) @binding(0) var<storage, read> pairs: array<array<vec4f, 4>>;
@group(1) @binding(1) var<storage, read_write> found: array<vec4f>;
@compute @workgroup_size(64)
fn closest(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&pairs) { return; }
    let p = pairs[id.x];
    if p[0].w == 0. {
        found[id.x] = vec4f(closest_on_triangle(p[0].xyz, p[1].xyz, p[2].xyz, p[3].xyz), 0.);
    } else {
        found[id.x] = vec4f(closest_on_segments(p[0].xyz, p[1].xyz, p[2].xyz, p[3].xyz), 0., 0.);
    }
}";

/// Distance of the points that `w` names, and how much closer the two features
/// could still be. The slab between them across the connecting line proves the
/// latter without a second closest-point routine.
fn slack(p: &[Vec3; 4], edges: bool, w: [f32; 4]) -> (f64, f64) {
    let p = p.map(|p| p.as_dvec3());
    let w = w.map(f64::from);
    let (one, two, a, b);
    if edges {
        (one, two) = (&p[..2], &p[2..]);
        a = p[0] + w[0] * (p[1] - p[0]);
        b = p[2] + w[1] * (p[3] - p[2]);
    } else {
        (one, two) = (&p[..1], &p[1..]);
        a = p[0];
        b = p[1] + (p[2] - p[1]) * w[1] + (p[3] - p[1]) * w[2];
    }
    let distance = a.distance(b);
    let n = (a - b).normalize_or_zero();
    let along = |q: &DVec3| n.dot(*q - b);
    let near = one.iter().map(along).fold(f64::INFINITY, f64::min);
    let far = two.iter().map(along).fold(f64::NEG_INFINITY, f64::max);
    (distance, distance - (near - far))
}

#[test]
fn closest_points_are_closest_in_every_configuration() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let mut seed = 7u32;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 - 0.5
    };
    let mut cases = vec![];
    for i in 0..60_000 {
        // Millimetre features metres away from the world origin.
        let at = Vec3::new(random(), random(), random()) * 4.;
        let mut p = [(); 4].map(|()| Vec3::new(random(), random(), random()) * 0.01);
        let edges = i % 2 == 1;
        match i / 2 % 6 {
            // Flat on each other, as in a stack.
            1 => p.iter_mut().for_each(|p| p.z *= 1e-3),
            // Nearly and exactly parallel edges, slivers.
            2 => p[3] = p[2] + (p[1] - p[0]) * (0.3 + random()) + p[3] * 1e-4,
            3 => p[3] = p[2] + (p[1] - p[0]) * random(),
            // No length, no area.
            4 => p[3] = p[2],
            5 if edges => p[1] = p[0],
            5 => p[3] = p[1].lerp(p[2], random() + 0.5),
            _ => {}
        }
        cases.push((edges, p.map(|p| p + at)));
    }
    let input: Vec<[[f32; 4]; 4]> = cases
        .iter()
        .map(|(edges, p)| p.map(|p| p.extend(f32::from(*edges)).to_array()))
        .collect();
    let ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let pairs = gpu::upload(&ctx, "pairs", &input).unwrap();
    let found = gpu::upload(&ctx, "found", &vec![[0f32; 4]; cases.len()]).unwrap();
    let shared = gpu::layout(&ctx, "none", &[], false);
    let own = gpu::layout(&ctx, "closest", &[Access::Read, Access::Write], false);
    let source = [include_str!("geometry.wgsl"), KERNEL].concat();
    let module = gpu::shader(&ctx, "closest", &source);
    let kernel = gpu::kernel(&ctx, &module, "closest", &shared, Some(&own));
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&kernel);
    pass.set_bind_group(0, &gpu::bind(&ctx, &shared, &[]), &[]);
    pass.set_bind_group(1, &gpu::bind(&ctx, &own, &[&pairs, &found]), &[]);
    pass.dispatch_workgroups(cases.len().div_ceil(64) as u32, 1, 1);
    drop(pass);
    ctx.queue.submit([encoder.finish()]);
    let found: Vec<[f32; 4]> = ctx.read_buffer_typed(&found, cases.len()).unwrap();
    for (i, ((edges, p), w)) in cases.iter().zip(&found).enumerate() {
        if *edges {
            assert!(w[..2].iter().all(|w| (0. ..=1.).contains(w)), "{i}: {w:?}");
        } else {
            assert!(w[..3].iter().all(|w| *w >= 0.), "{i}: {w:?}");
            assert!((w[0] + w[1] + w[2] - 1.).abs() < 1e-6, "{i}: {w:?}");
        }
        let (distance, slack) = slack(p, *edges, *w);
        // Squared distances tie to seven digits, which leaves the weights three
        // or four: the slab may turn by that much, the distance is far better.
        assert!(
            slack < 2e-5 + 4e-11 / distance,
            "{i}: edges {edges}, {slack} from closest at {distance}, {p:?} {w:?}"
        );
    }
}
