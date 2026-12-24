//! GPU physics validation beyond the smoke tests in solver.rs.
use ba_fluid_gpu::collider::{ColliderKeyframe, ColliderShape};
use ba_snow_gpu::{SnowCollider, SnowConfig, SnowMaterial, SnowParticle, SnowSolver};
use bytemuck::Zeroable;
use glam::{Quat, Vec3};

fn gpu() -> bool {
    let ok = ba_fluid_gpu::gpu_context::gpu_available();
    if !ok {
        eprintln!("no GPU adapter; skipped");
    }
    ok
}

fn block(min: [f32; 3], max: [f32; 3], spacing: f32, v: [f32; 3]) -> Vec<SnowParticle> {
    let n: [u32; 3] = std::array::from_fn(|k| ((max[k] - min[k]) / spacing).round() as u32);
    let mut out = Vec::new();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = [x, y, z];
                out.push(SnowParticle {
                    position: std::array::from_fn(|k| min[k] + (i[k] as f32 + 0.5) * spacing),
                    fill: 1.0,
                    velocity: v,
                    overburden: (n[2] - z) as f32 * spacing,
                    ..Zeroable::zeroed()
                });
            }
        }
    }
    out
}

fn ball(
    center: [f32; 3],
    radius: f32,
    spacing: f32,
    v: [f32; 3],
    material: u32,
) -> Vec<SnowParticle> {
    let n = (2.0 * radius / spacing).ceil() as i32;
    let mut out = Vec::new();
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let pos: [f32; 3] = std::array::from_fn(|k| {
                    center[k] + (k_index(x, y, z, k) as f32 + 0.5 - 0.5 * n as f32) * spacing
                });
                if Vec3::from(pos).distance(Vec3::from(center)) < radius {
                    out.push(SnowParticle {
                        position: pos,
                        fill: 1.0,
                        velocity: v,
                        material,
                        ..Zeroable::zeroed()
                    });
                }
            }
        }
    }
    out
}

fn k_index(x: i32, y: i32, z: i32, axis: usize) -> i32 {
    match axis {
        0 => x,
        1 => y,
        _ => z,
    }
}

fn ground() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
}

fn mean(p: &[SnowParticle], f: impl Fn(&SnowParticle) -> f32) -> f32 {
    p.iter().map(|p| f64::from(f(p))).sum::<f64>() as f32 / p.len() as f32
}

fn key(frame: i32, translation: [f32; 3], rotation: Quat) -> ColliderKeyframe {
    ColliderKeyframe {
        frame,
        translation,
        rotation: rotation.to_array(),
    }
}

fn canonical(mut p: Vec<SnowParticle>) -> Vec<SnowParticle> {
    let k = |q: &SnowParticle| {
        [
            q.position[0].to_bits(),
            q.position[1].to_bits(),
            q.position[2].to_bits(),
            q.fill.to_bits(),
            q.velocity[0].to_bits(),
            q.velocity[1].to_bits(),
            q.velocity[2].to_bits(),
            q.material,
            q.compaction.to_bits(),
            q.damage.to_bits(),
            q.overburden.to_bits(),
            q.reserved,
        ]
    };
    p.sort_unstable_by_key(k);
    p
}

fn total_mass(s: &SnowSolver, p: &[SnowParticle]) -> f64 {
    p.iter().map(|q| f64::from(s.particle_mass(q))).sum()
}

fn momentum(p: &[SnowParticle], s: &SnowSolver) -> ([f64; 3], [f64; 3]) {
    let mut m = 0.0f64;
    let mut c = [0.0f64; 3];
    for q in p {
        let w = f64::from(s.particle_mass(q));
        m += w;
        for k in 0..3 {
            c[k] += w * f64::from(q.position[k]);
        }
    }
    for v in &mut c {
        *v /= m;
    }
    let mut pcm = [0.0f64; 3];
    let mut l = [0.0f64; 3];
    for q in p {
        let w = f64::from(s.particle_mass(q));
        let r: [f64; 3] = std::array::from_fn(|k| f64::from(q.position[k]) - c[k]);
        let v: [f64; 3] = std::array::from_fn(|k| f64::from(q.velocity[k]));
        for k in 0..3 {
            pcm[k] += w * v[k];
        }
        l[0] += w * (r[1] * v[2] - r[2] * v[1]);
        l[1] += w * (r[2] * v[0] - r[0] * v[2]);
        l[2] += w * (r[0] * v[1] - r[1] * v[0]);
    }
    (pcm, l)
}

fn relative_err(a: [f64; 3], b: [f64; 3]) -> f64 {
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let den = norm(b).max(1e-3);
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]]) / den
}

struct Press {
    solver: SnowSolver,
    half: f32,
}

fn press(material: SnowMaterial, depth: f32, frames_down: i32, hold: i32, half: f32) -> Press {
    let top = 0.2;
    let foot = SnowCollider::new(
        "foot",
        ColliderShape::Box {
            center: [0.0, 0.0, 0.05],
            half_extents: [half, half, 0.05],
        },
    )
    .keys(vec![
        key(0, [0.0, 0.0, top + 0.04], Quat::IDENTITY),
        key(frames_down, [0.0, 0.0, top - depth], Quat::IDENTITY),
        key(frames_down + hold, [0.0, 0.0, top - depth], Quat::IDENTITY),
        key(
            frames_down + hold + 4,
            [0.0, 0.0, top + 0.06],
            Quat::IDENTITY,
        ),
    ]);
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        colliders: vec![ground(), foot],
        materials: vec![material],
        measure_contact: true,
        ..Default::default()
    })
    .unwrap();
    let points = block([-0.2, -0.2, 0.0], [0.2, 0.2, top], 0.0125, [0.0; 3]);
    solver.add(&points, true).unwrap();
    Press { solver, half }
}

fn press_steps(p: &Press) -> i32 {
    let keys = &p.solver.config().colliders[1].solid.keyframes;
    keys[2].frame
}

fn footprint_top(p: &Press) -> f32 {
    let out = p.solver.read_particles().unwrap();
    out.iter()
        .filter(|q| q.position[0].abs() < p.half * 0.5 && q.position[1].abs() < p.half * 0.5)
        .map(|q| q.position[2])
        .fold(0.0f32, f32::max)
}

fn footprint_compaction(p: &Press) -> f32 {
    let out = p.solver.read_particles().unwrap();
    let inside: Vec<_> = out
        .into_iter()
        .filter(|q| q.position[0].abs() < p.half * 0.5 && q.position[1].abs() < p.half * 0.5)
        .collect();
    mean(&inside, |q| q.compaction)
}

fn run_to(p: &mut Press, frames: i32) {
    for _ in 0..frames {
        p.solver.step_frame().unwrap();
    }
}

#[test]
fn free_block_conserves_momentum_and_spin() {
    if !gpu() {
        return;
    }
    let spacing = 0.0125;
    let mut points = block([-0.08, -0.08, -0.08], [0.08, 0.08, 0.08], spacing, [0.0; 3]);
    let v0 = Vec3::new(0.35, 0.0, 0.1);
    let omega = Vec3::new(0.0, 1.5, 2.0);
    let c = Vec3::ZERO;
    for q in &mut points {
        q.velocity = (v0 + omega.cross(Vec3::from(q.position) - c)).to_array();
        q.overburden = 0.0;
    }
    let mut s = SnowSolver::new(SnowConfig {
        cell: 0.025,
        min: [-0.8, -0.8, -0.8],
        max: [0.8, 0.8, 0.8],
        gravity: [0.0; 3],
        materials: vec![SnowMaterial::packed()],
        ..Default::default()
    })
    .unwrap();
    s.add(&points, false).unwrap();
    let m0 = total_mass(&s, &points);
    // The first frame projects the authored velocities onto the grid.
    s.step_frame().unwrap();
    let (p0, l0) = momentum(&s.read_particles().unwrap(), &s);
    for _ in 0..10 {
        s.step_frame().unwrap();
    }
    let out = s.read_particles().unwrap();
    let m1 = total_mass(&s, &out);
    let (p1, l1) = momentum(&out, &s);
    let pe = relative_err(p1, p0);
    let le = relative_err(l1, l0);
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    eprintln!(
        "mass {m0:.9} -> {m1:.9} |p| {:.6} |L| {:.6} err_p {pe:.5} err_L {le:.5}",
        norm(p1),
        norm(l1)
    );
    assert_eq!(m0.to_bits(), m1.to_bits(), "mass must be exactly constant");
    assert!(pe < 0.01, "linear momentum drift {pe}");
    assert!(le < 0.01, "angular momentum drift {le}");
}

#[test]
fn two_runs_are_bit_identical() {
    if !gpu() {
        return;
    }
    let run = || {
        let mut s = SnowSolver::new(SnowConfig {
            cell: 0.025,
            colliders: vec![ground()],
            materials: vec![SnowMaterial::packed()],
            ..Default::default()
        })
        .unwrap();
        let points = block([-0.12, -0.12, 0.35], [0.12, 0.12, 0.59], 0.0125, [0.0; 3]);
        s.add(&points, false).unwrap();
        for _ in 0..8 {
            s.step_frame().unwrap();
        }
        canonical(s.read_particles().unwrap())
    };
    let a = run();
    let b = run();
    eprintln!("particles {} {}", a.len(), b.len());
    assert_eq!(a.len(), b.len());
    assert_eq!(
        bytemuck::cast_slice::<SnowParticle, u8>(&a),
        bytemuck::cast_slice::<SnowParticle, u8>(&b),
        "sorted particle sets differ"
    );
}

#[test]
fn compaction_is_monotone_and_hardening_raises_impulse() {
    if !gpu() {
        return;
    }
    let mut comps = Vec::new();
    for depth in [0.04, 0.09, 0.14] {
        let mut p = press(SnowMaterial::packed(), depth, 6, 2, 0.05);
        let n = press_steps(&p);
        run_to(&mut p, n);
        let c = footprint_compaction(&p);
        eprintln!("depth {depth:.2} compaction {c:.4}");
        comps.push(c);
    }
    assert!(comps[0] < comps[1] && comps[1] < comps[2], "{comps:?}");

    let impulse = |mut p: Press| -> (f32, f32) {
        let n = press_steps(&p) + 2;
        let mut total = 0.0f32;
        let mut peak = 0.0f32;
        for _ in 0..n {
            p.solver.step_frame().unwrap();
            let z = p.solver.contact()[1].impulse[2].abs();
            total += z;
            peak = peak.max(z);
        }
        let c = footprint_compaction(&p);
        eprintln!("total impulse {total:.4} peak {peak:.4} comp {c:.4}");
        (total, peak)
    };
    let soft = impulse(press(SnowMaterial::packed(), 0.1, 6, 2, 0.05));
    let mut hardened = SnowMaterial::packed();
    hardened.crush_hardening = 8.0;
    hardened.strength_hardening = 8.0;
    let hard = impulse(press(hardened, 0.1, 6, 2, 0.05));
    assert!(
        soft.0 > 0.0 && hard.0 > soft.0,
        "soft {soft:?} hard {hard:?}"
    );
}

#[test]
fn fast_and_shallow_prints_with_bounded_rim() {
    if !gpu() {
        return;
    }
    let half = 0.06;
    let mut fast = press(SnowMaterial::packed(), 0.12, 3, 2, half);
    let nf = press_steps(&fast);
    run_to(&mut fast, nf);
    let fast_top = footprint_top(&fast);
    let fast_depth = 0.2 - fast_top;
    let out = fast.solver.read_particles().unwrap();
    let vol = 0.0125f32.powi(3);
    let rim: f32 = out
        .iter()
        .filter(|q| q.position[2] > 0.2)
        .map(|q| q.fill * vol)
        .sum();
    let displaced = (2.0 * half).powi(2) * 0.12;
    eprintln!(
        "fast print depth {fast_depth:.4} rim volume {rim:.6} displaced {displaced:.6} ratio {:.3}",
        rim / displaced
    );
    assert!((fast_depth - 0.12).abs() < 0.03, "fast print {fast_depth}");
    assert!(rim > 0.0, "no rim above initial surface");
    assert!(rim < displaced, "rim {rim} vs displaced {displaced}");

    let mut shallow = press(SnowMaterial::packed(), 0.04, 6, 2, half);
    let ns = press_steps(&shallow);
    run_to(&mut shallow, ns);
    let shallow_depth = 0.2 - footprint_top(&shallow);
    eprintln!("shallow print depth {shallow_depth:.4}");
    assert!(
        (shallow_depth - 0.04).abs() < 0.03,
        "shallow print {shallow_depth}"
    );
    assert!(
        fast_depth > shallow_depth,
        "{fast_depth} vs {shallow_depth}"
    );
}

fn slab(
    n: Vec3,
    t: Vec3,
    u: (f32, f32),
    v: (f32, f32),
    w: (f32, f32),
    spacing: f32,
) -> Vec<SnowParticle> {
    let side = Vec3::Y;
    let mut out = Vec::new();
    for iz in 0..=((w.1 - w.0) / spacing).floor() as i32 {
        for iv in 0..=((v.1 - v.0) / spacing).floor() as i32 {
            for iu in 0..=((u.1 - u.0) / spacing).floor() as i32 {
                let pu = u.0 + (iu as f32 + 0.5) * spacing;
                let pv = v.0 + (iv as f32 + 0.5) * spacing;
                let pw = w.0 + (iz as f32 + 0.5) * spacing;
                let p = t * pu + side * pv + n * pw;
                out.push(SnowParticle {
                    position: p.to_array(),
                    fill: 1.0,
                    velocity: [0.0; 3],
                    ..Zeroable::zeroed()
                });
            }
        }
    }
    out
}

/// Accelerates smoothly up to `a` and holds it. A load that jumps would double
/// the traction for a moment and hide the threshold under test.
fn accel_keys(a: f32, ramp: u32, frames: u32, fps: f32) -> Vec<ColliderKeyframe> {
    let (mut z, mut v) = (0.0f32, 0.0f32);
    let mut keys = Vec::new();
    let fine = 32;
    for frame in 0..=frames {
        keys.push(ColliderKeyframe {
            frame: frame as i32,
            translation: [0.0, 0.0, z],
            rotation: [0.0, 0.0, 0.0, 1.0],
        });
        for k in 0..fine {
            let t = ((frame as f32 + k as f32 / fine as f32) / ramp as f32).min(1.0);
            let dt = 1.0 / (fps * fine as f32);
            v += a * t * t * (3.0 - 2.0 * t) * dt;
            z += v * dt;
        }
    }
    keys
}

fn shake(a: f32) -> (f32, f32, u32) {
    let h = 0.1f32;
    let s = 1200.0f32;
    let fps = 120.0f32;
    let frames = 44;
    let keys = accel_keys(a, 26, frames, fps);
    let plate_z = keys[frames as usize].translation[2];
    let plate = SnowCollider::new(
        "plate",
        ColliderShape::Plane {
            normal: [0.0, 0.0, -1.0],
            offset: 0.0,
        },
    )
    .keys(keys)
    .grip(1.0, s);
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        fps,
        min: [-0.5, -0.5, -1.0],
        max: [0.5, 0.5, 4.0],
        colliders: vec![plate],
        materials: vec![SnowMaterial {
            tensile: 2.0e4,
            cohesion: 2.0e4,
            ..SnowMaterial::packed()
        }],
        ..Default::default()
    })
    .unwrap();
    let points = slab(
        Vec3::NEG_Z,
        Vec3::X,
        (-0.12, 0.12),
        (-0.12, 0.12),
        (0.0, h),
        0.0125,
    );
    let n = points.len();
    solver.add(&points, false).unwrap();
    for _ in 0..frames {
        solver.step_frame().unwrap();
    }
    let out = solver.read_particles().unwrap();
    let gap = (plate_z - h * 0.5) - mean(&out, |q| q.position[2]);
    let stats_escaped = solver.stats().escaped;
    eprintln!(
        "shake a {a:.3} plate_z {plate_z:.4} mean_z {:.4} gap {gap:.4} escaped {stats_escaped} n {n}",
        mean(&out, |q| q.position[2])
    );
    (gap, plate_z, stats_escaped)
}

#[test]
fn shake_off_threshold_tracks_adhesion() {
    if !gpu() {
        return;
    }
    let rho = 260.0f32;
    let h = 0.1f32;
    let s = 1200.0f32;
    let ac = s / (rho * h) - 9.81;
    let (gap_low, _, _) = shake(0.6 * ac);
    let (gap_high, _, _) = shake(1.8 * ac);
    eprintln!("critical {ac:.3} gap low {gap_low:.4} high {gap_high:.4}");
    assert!(gap_low.abs() < 0.03, "low acceleration detached: {gap_low}");
    assert!(
        gap_high > 0.1,
        "high acceleration stayed attached: {gap_high}"
    );
}

fn tilt(adhesion: f32) -> (f32, f32) {
    let theta = 40.0f32.to_radians();
    let n = Vec3::new(theta.sin(), 0.0, theta.cos());
    let t = Vec3::new(theta.cos(), 0.0, -theta.sin());
    let plane = SnowCollider::new(
        "slope",
        ColliderShape::Plane {
            normal: n.to_array(),
            offset: 0.0,
        },
    )
    .grip(0.05, adhesion);
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        min: [-1.0, -0.5, -1.6],
        max: [1.6, 0.5, 1.0],
        colliders: vec![plane],
        materials: vec![SnowMaterial::packed()],
        ..Default::default()
    })
    .unwrap();
    let points = slab(n, t, (-0.12, 0.12), (-0.12, 0.12), (0.0, 0.1), 0.0125);
    let start = mean(&points, |q| Vec3::from(q.position).dot(t));
    solver.add(&points, false).unwrap();
    for _ in 0..14 {
        solver.step_frame().unwrap();
    }
    let out = solver.read_particles().unwrap();
    let end = mean(&out, |q| Vec3::from(q.position).dot(t));
    eprintln!("tilt adhesion {adhesion} slide {:.4}", end - start);
    (end - start, solver.stats().escaped as f32)
}

#[test]
fn slope_slides_low_friction_and_holds_with_adhesion() {
    if !gpu() {
        return;
    }
    let (slide, esc0) = tilt(0.0);
    let (stuck, esc1) = tilt(400.0);
    eprintln!("slide {slide:.4} stuck {stuck:.4} escaped {esc0} {esc1}");
    assert!(slide > 0.15, "low friction slab did not slide: {slide}");
    assert!(stuck.abs() < 0.03, "adhesion slab moved: {stuck}");
}

#[test]
fn broken_powder_column_reposes_between_18_and_42_degrees() {
    if !gpu() {
        return;
    }
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        min: [-1.4, -1.4, -0.2],
        max: [1.4, 1.4, 1.2],
        colliders: vec![ground()],
        materials: vec![SnowMaterial::powder()],
        ..Default::default()
    })
    .unwrap();
    let mut points = block([-0.12, -0.12, 0.0], [0.12, 0.12, 0.48], 0.0125, [0.0; 3]);
    for q in &mut points {
        q.damage = 1.0;
        q.overburden = 0.0;
    }
    solver.add(&points, false).unwrap();
    for _ in 0..60 {
        solver.step_frame().unwrap();
    }
    let out = solver.read_particles().unwrap();
    let mut bins: Vec<(f32, f32)> = Vec::new();
    let dr = 0.025f32;
    for i in 0..64 {
        let r0 = i as f32 * dr;
        let r1 = r0 + dr;
        let mut h = 0.0f32;
        let mut count = 0usize;
        for q in &out {
            let r = (q.position[0] * q.position[0] + q.position[1] * q.position[1]).sqrt();
            if r >= r0 && r < r1 {
                h = h.max(q.position[2]);
                count += 1;
            }
        }
        if count > 4 && h > 0.015 {
            bins.push((r0 + 0.5 * dr, h));
        }
    }
    let hmax = bins.iter().map(|b| b.1).fold(0.0f32, f32::max);
    let fit: Vec<_> = bins
        .iter()
        .copied()
        .filter(|b| b.1 > 0.03 && b.1 < 0.7 * hmax)
        .collect();
    let (n, sx, sy, sxx, sxy) =
        fit.iter()
            .fold((0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64), |a, b| {
                let x = f64::from(b.0);
                let y = f64::from(b.1);
                (a.0 + 1.0, a.1 + x, a.2 + y, a.3 + x * x, a.4 + x * y)
            });
    let slope = ((n * sxy - sx * sy) / (n * sxx - sx * sx)).abs();
    let angle = slope.atan().to_degrees();
    eprintln!(
        "repose bins {} fit {} hmax {hmax:.3} slope {slope:.3} angle {angle:.2} escaped {}",
        bins.len(),
        fit.len(),
        solver.stats().escaped
    );
    assert!((18.0..=42.0).contains(&angle), "angle of repose {angle}");
}

#[test]
fn shovel_lifts_swept_snow_and_keeps_out_of_plate() {
    if !gpu() {
        return;
    }
    let theta = (-65.0f32).to_radians();
    let rot = Quat::from_rotation_y(theta);
    let center = [0.0, 0.0, 0.0];
    let half = [0.005, 0.06, 0.35];
    let plate = SnowCollider::new(
        "shovel",
        ColliderShape::Box {
            center,
            half_extents: half,
        },
    )
    .pivot(center)
    .grip(0.3, 0.0)
    .keys(vec![
        key(0, [-0.50, 0.0, 0.155], rot),
        key(8, [0.00, 0.0, 0.155], rot),
        key(10, [0.00, 0.0, 0.155], rot),
    ]);
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        min: [-0.7, -0.5, -0.1],
        max: [0.9, 0.5, 0.9],
        colliders: vec![ground(), plate.clone()],
        materials: vec![SnowMaterial::packed()],
        ..Default::default()
    })
    .unwrap();
    let points = block([-0.14, -0.16, 0.0], [0.42, 0.16, 0.2], 0.0125, [0.0; 3]);
    let n0 = points.len();
    solver.add(&points, true).unwrap();
    for _ in 0..10 {
        solver.step_frame().unwrap();
    }
    let out = solver.read_particles().unwrap();
    assert_eq!(out.len(), n0);
    let spacing = 0.0125f32;
    let vol = spacing.powi(3);
    let lifted: f32 = out
        .iter()
        .filter(|q| q.position[2] > 0.2)
        .map(|q| q.fill * vol)
        .sum();
    let lead0 = -0.50 + half[2] * (-theta).sin() + half[0] * theta.cos();
    let lead1 = 0.00 + half[2] * (-theta).sin() + half[0] * theta.cos();
    let path = lead1.min(0.42) - lead0.max(-0.14);
    let swept = 2.0 * half[1] * 0.2 * path;
    let frame = solver.frame();
    let pose = plate
        .solid
        .pose(f64::from(frame), 1.0 / solver.config().fps);
    let min_phi = out
        .iter()
        .map(|q| pose.evaluate(&plate.solid.shape, Vec3::from(q.position)).1)
        .fold(f32::MAX, f32::min);
    let moved = out.iter().filter(|q| q.position[0] > 0.42).count();
    let zmax = out.iter().map(|q| q.position[2]).fold(f32::MIN, f32::max);
    let zmean = mean(&out, |q| q.position[2]);
    let xmax = out.iter().map(|q| q.position[0]).fold(f32::MIN, f32::max);
    let above15 = out.iter().filter(|q| q.position[2] > 0.15).count();
    eprintln!(
        "shovel lifted {lifted:.6} swept {swept:.6} ratio {:.3} min_phi {min_phi:.5} moved_ahead {moved} escaped {} zmax {zmax:.3} zmean {zmean:.3} xmax {xmax:.3} above15 {above15} stats {:?}",
        lifted / swept,
        solver.stats().escaped,
        solver.stats()
    );
    assert_eq!(solver.stats().escaped, 0);
    assert!(moved > 0, "shovel did not displace snow");
    assert!(lifted > 0.0, "shovel did not lift snow");
    assert!(lifted >= 0.25 * swept, "lifted {lifted} < 25% of {swept}");
    assert!(min_phi >= -0.5 * 0.025, "particle inside plate: {min_phi}");
}

#[test]
fn fast_snowball_does_not_pass_through_resting_cover() {
    if !gpu() {
        return;
    }
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        min: [-0.5, -0.5, -0.2],
        max: [0.5, 0.5, 1.2],
        colliders: vec![ground()],
        materials: vec![SnowMaterial::packed(), SnowMaterial::packed()],
        ..Default::default()
    })
    .unwrap();
    let cover = block([-0.18, -0.18, 0.0], [0.18, 0.18, 0.2], 0.0125, [0.0; 3]);
    solver.add(&cover, true).unwrap();
    let snowball = ball([0.0, 0.0, 0.45], 0.06, 0.0125, [0.0, 0.0, -6.0], 1);
    let nb = snowball.len();
    solver.add(&snowball, false).unwrap();
    for _ in 0..10 {
        solver.step_frame().unwrap();
    }
    let out = solver.read_particles().unwrap();
    let b: Vec<_> = out.into_iter().filter(|q| q.material == 1).collect();
    let bz = mean(&b, |q| q.position[2]);
    let minz = b.iter().map(|q| q.position[2]).fold(f32::MAX, f32::min);
    eprintln!(
        "snowball n {nb}->{} mean_z {bz:.3} min_z {minz:.3} escaped {}",
        b.len(),
        solver.stats().escaped
    );
    assert_eq!(b.len(), nb);
    assert_eq!(solver.stats().escaped, 0);
    assert!(bz > 0.08, "snowball passed through cover: mean z {bz}");
    assert!(minz > -0.06, "snowball particle below cover: {minz}");
}

#[test]
fn far_collider_leaves_resting_cover_asleep() {
    if !gpu() {
        return;
    }
    let mover = SnowCollider::new(
        "mover",
        ColliderShape::Box {
            center: [0.7, 0.0, 0.5],
            half_extents: [0.04, 0.04, 0.04],
        },
    )
    .keys(vec![
        key(0, [0.0, -0.4, 0.0], Quat::IDENTITY),
        key(8, [0.0, 0.4, 0.0], Quat::IDENTITY),
    ]);
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        colliders: vec![ground(), mover],
        materials: vec![SnowMaterial::packed()],
        ..Default::default()
    })
    .unwrap();
    let cover = block([-0.62, -0.08, 0.0], [-0.42, 0.12, 0.16], 0.0125, [0.0; 3]);
    let n = cover.len();
    solver.add(&cover, true).unwrap();
    let before = canonical(solver.read_particles().unwrap());
    for _ in 0..6 {
        let stats = solver.step_frame().unwrap();
        assert_eq!(stats.active, 0, "far collider woke the cover");
        assert_eq!(stats.escaped, 0);
    }
    let after = canonical(solver.read_particles().unwrap());
    assert_eq!(after.len(), n);
    assert_eq!(
        bytemuck::cast_slice::<SnowParticle, u8>(&before),
        bytemuck::cast_slice::<SnowParticle, u8>(&after)
    );
}

#[test]
fn escaped_snow_is_counted() {
    if !gpu() {
        return;
    }
    let mut esc = SnowSolver::new(SnowConfig {
        cell: 0.025,
        min: [0.0, 0.0, 0.0],
        max: [0.2, 0.2, 0.2],
        gravity: [0.0; 3],
        materials: vec![SnowMaterial::packed()],
        ..Default::default()
    })
    .unwrap();
    let fly = block(
        [0.14, 0.05, 0.05],
        [0.17, 0.08, 0.08],
        0.0125,
        [30.0, 0.0, 0.0],
    );
    let nf = fly.len();
    esc.add(&fly, false).unwrap();
    let first = esc.step_frame().unwrap();
    eprintln!(
        "escaped frame1 {} of {nf}, left {}",
        first.escaped, first.particles
    );
    esc.step_frame().unwrap();
    eprintln!(
        "escaped frame2 {} of {nf}, left {}",
        esc.stats().escaped,
        esc.stats().particles
    );
    assert_eq!(esc.stats().escaped as usize, nf);
    assert_eq!(esc.stats().particles, 0);
}
