//! Real-GPU wetting contacts, independent UV and world-space oracles.
use ba_fluid_gpu::{
    DomainConfig, LiquidConfig,
    collider::{Collider, ColliderShape, TriangleMeshData},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    sequence::{Layer, Output, Sequence, Surface},
    session::FluidSession,
};
use glam::Vec3;
use serde_json::json;

fn body(id: &str, shape: ColliderShape) -> Collider {
    Collider {
        id: id.into(),
        shape,
        keyframes: Vec::new(),
        pivot: None,
        linear_velocity: [0.; 3],
        angular_velocity: [0.; 3],
        friction_override: None,
        adhesion_override: None,
        sticky: true,
        enabled: true,
    }
}

fn shot() -> FluidSession {
    let mut s = FluidSession::new();
    s.init_domain(DomainConfig {
        resolution: [40; 3],
        domain_min: [-0.5, -0.5, 0.0],
        domain_max: [0.5, 0.5, 1.0],
        fps: 60.0,
        gravity: [0.; 3],
        liquid: LiquidConfig {
            max_particles: 13000,
            ..LiquidConfig::default()
        },
        ..Default::default()
    })
    .unwrap();
    s
}

fn slug(s: &mut FluidSession, center: Vec3, n: Vec3) {
    s.add_emitter(LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: format!("slug{}", s.liquid_emitters().len()),
        shape: LiquidEmitterShape::Sphere {
            center: center.to_array(),
            radius: 0.047,
        },
        initial_velocity: (n * 3.0).to_array(),
        particles_per_cell: 4,
        continuous: false,
        start_frame: 0,
        end_frame: None,
        jitter: 0.4,
        enabled: true,
    })
    .unwrap();
}

fn surface(s: &mut FluidSession, frames: u32, count: u64) -> Surface {
    s.validate_scene_strict().unwrap();
    let mut seq = Sequence::new(
        s,
        1,
        frames,
        Output {
            layers: Some(vec![Layer::Wetting]),
            ..Output::default()
        },
    )
    .unwrap();
    assert_eq!(seq.summary()["wetting"]["receivers"], count);
    let cache = tempfile::tempdir().unwrap();
    for f in 1..=frames {
        s.step_frame().unwrap();
        seq.capture(s, Layer::Wetting, f, Some(cache.path()))
            .unwrap();
    }
    seq.seal(cache.path()).unwrap();
    let replay = Sequence::open(cache.path()).unwrap();
    let film = replay.load(cache.path(), Layer::Wetting, frames).unwrap();
    assert!(!film.mesh.is_empty());
    assert_eq!(film.mesh.open_boundary_stats(), (0, 0));
    let mask = &film.scalars[1].1;
    assert!(mask.iter().any(|&m| m > 0.05 && m < 0.95));
    assert!(mask.contains(&0.));
    film
}

#[test]
fn all_six_impacts_follow_a_rotating_sliding_box() {
    let mut s = shot();
    let center = 0.5 * Vec3::Z;
    let mut dry = body(
        "polished",
        ColliderShape::Sphere {
            center: [0.35, 0.35, 0.3],
            radius: 0.04,
        },
    );
    dry.sticky = false;
    s.add_obstacle(dry).unwrap();
    let mut door = body(
        "door",
        ColliderShape::Box {
            center: center.to_array(),
            half_extents: [0.14; 3],
        },
    );
    let angle = std::f32::consts::FRAC_PI_4;
    let translation = Vec3::new(0.05, 0., 0.);
    door.keyframes=serde_json::from_value(json!([
        {"frame":4},{"frame":8,"translation":translation.to_array(),"rotation":[0,0,(0.5*angle).sin(),(0.5*angle).cos()]}
    ])).unwrap();
    s.add_obstacle(door).unwrap();
    let axes = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z];
    for n in axes {
        slug(&mut s, center + 0.229 * n, -n);
    }
    let film = surface(&mut s, 8, 6);
    let (sin, cos) = angle.sin_cos();
    let mut contacts = [0; 6];
    for (i, pair) in film.mesh.positions.as_chunks::<2>().0.iter().enumerate() {
        let id = film.scalars[2].1[2 * i] as usize;
        let p = Vec3::from(pair[1]) - center - translation;
        let local = Vec3::new(cos * p.x + sin * p.y, -sin * p.x + cos * p.y, p.z);
        assert!((axes[id].dot(local) - 0.14004).abs() < 1e-5);
        if film.scalars[1].1[2 * i] > 0.25 {
            contacts[id] += 1;
        }
    }
    eprintln!("wet samples on moving ±X, ±Y, ±Z: {contacts:?}");
    assert!(contacts.into_iter().all(|n| n > 10));
}

#[test]
fn sticky_plane_and_triangle_contact_stays_on_the_outward_face() {
    let mut s = shot();
    s.add_obstacle(body(
        "floor",
        ColliderShape::Plane {
            normal: [0., 0., 1.],
            offset: 0.1,
        },
    ))
    .unwrap();
    s.add_obstacle(body(
        "mesh",
        ColliderShape::TriangleMesh(TriangleMeshData {
            vertices: vec![[0.35, -0.42, 0.15], [0.35, -0.42, 0.95], [0.35, 0.38, 0.15]],
            triangles: vec![[0, 1, 2]],
        }),
    ))
    .unwrap();
    slug(&mut s, Vec3::new(-0.16, 0., 0.20), -Vec3::Z);
    slug(&mut s, Vec3::new(0.25, -0.18, 0.39), Vec3::X);
    let film = surface(&mut s, 4, 2);
    let mut touched = [false; 2];
    for (i, pair) in film.mesh.positions.as_chunks::<2>().0.iter().enumerate() {
        let id = film.scalars[2].1[2 * i] as usize;
        let [x, y, z] = pair[1];
        if id == 0 {
            assert!((z - 0.10004).abs() < 1e-5);
        } else {
            assert!((x - 0.34996).abs() < 1e-5);
            assert!(y >= -0.42 && z >= 0.15 && y + z <= 0.53001);
        }
        touched[id] |= film.scalars[1].1[2 * i] > 0.25;
    }
    assert_eq!(touched, [true, true]);
}

#[test]
fn wet_curved_surfaces_do_not_turn_into_flat_proxy_quads() {
    let mut s = shot();
    for (name, shape) in [
        (
            "orb",
            ColliderShape::Sphere {
                center: [-0.25, 0., 0.5],
                radius: 0.08,
            },
        ),
        (
            "rail",
            ColliderShape::Capsule {
                a: [0., 0., 0.3],
                b: [0., 0., 0.7],
                radius: 0.05,
            },
        ),
        (
            "drum",
            ColliderShape::Cylinder {
                center: [0.25, 0., 0.5],
                radius: 0.08,
                half_height: 0.12,
            },
        ),
    ] {
        s.add_obstacle(body(name, shape)).unwrap();
    }
    for x in [-0.25, 0., 0.25] {
        slug(&mut s, Vec3::new(x, 0.17, 0.5), -Vec3::Y);
    }
    slug(&mut s, Vec3::new(0.25, 0., 0.72), -Vec3::Z);
    slug(&mut s, Vec3::new(0.25, 0., 0.28), Vec3::Z);
    let film = surface(&mut s, 4, 5);
    let mut touched = [false; 5];
    for (i, pair) in film.mesh.positions.as_chunks::<2>().0.iter().enumerate() {
        let id = film.scalars[2].1[2 * i] as usize;
        let collider = &s.obstacles()[id.min(2)];
        let (_, d) = collider.evaluate_sdf(pair[1]);
        assert!((d - 0.00004).abs() < 1e-5, "{} {d}", collider.id);
        touched[id] |= film.scalars[1].1[2 * i] > 0.25;
    }
    assert!(touched.into_iter().all(|v| v));
}

fn uv_sphere(center: Vec3, radius: f32, segments: u32, rings: u32) -> TriangleMeshData {
    let mut vertices = vec![(center + Vec3::Z * radius).to_array()];
    for r in 1..rings {
        let (sin, cos) = (std::f32::consts::PI * r as f32 / rings as f32).sin_cos();
        for s in 0..segments {
            let (y, x) = (std::f32::consts::TAU * s as f32 / segments as f32).sin_cos();
            vertices.push((center + radius * Vec3::new(sin * x, sin * y, cos)).to_array());
        }
    }
    vertices.push((center - Vec3::Z * radius).to_array());
    let last = vertices.len() as u32 - 1;
    let ring = |r: u32, s: u32| 1 + (r - 1) * segments + s % segments;
    let mut triangles = Vec::new();
    for s in 0..segments {
        triangles.push([0, ring(1, s), ring(1, s + 1)]);
        for r in 1..rings - 1 {
            triangles.push([ring(r, s), ring(r + 1, s), ring(r + 1, s + 1)]);
            triangles.push([ring(r, s), ring(r + 1, s + 1), ring(r, s + 1)]);
        }
        triangles.push([last, ring(rings - 1, s + 1), ring(rings - 1, s)]);
    }
    TriangleMeshData {
        vertices,
        triangles,
    }
}

#[test]
fn a_sticky_mesh_is_one_film_across_its_triangles() {
    let mut s = shot();
    let center = Vec3::new(0., 0., 0.5);
    let ball = uv_sphere(center, 0.14, 12, 6);
    let coarse = ball.triangles.len();
    s.add_obstacle(body("ball", ColliderShape::TriangleMesh(ball)))
        .unwrap();
    slug(&mut s, center + 0.23 * Vec3::Y, -Vec3::Y);
    // One receiver for the whole mesh, not one per triangle.
    let film = surface(&mut s, 6, 1);
    let mut wet = Vec::new();
    for (i, pair) in film.mesh.positions.as_chunks::<2>().0.iter().enumerate() {
        let back = Vec3::from(pair[1]) - center;
        // On the faceted ball: between the inscribed and the true sphere.
        assert!(
            (0.1300..0.1402).contains(&back.length()),
            "{}",
            back.length()
        );
        assert!(Vec3::from(pair[0]).distance(center) >= back.length());
        if film.scalars[1].1[2 * i] > 0.9 {
            wet.push(back.normalize());
        }
    }
    eprintln!("wet samples on a {coarse}-triangle ball: {}", wet.len());
    assert!(wet.len() > 150);
    // The stain sits where the slug struck and spans many input triangles:
    // 12 segments are 30° wide.
    assert!(wet.iter().all(|n| n.y > 0.2));
    let azimuth = wet.iter().map(|n| n.x.atan2(n.y).to_degrees());
    let (lo, hi) = azimuth.fold((f32::MAX, f32::MIN), |(lo, hi), a| (lo.min(a), hi.max(a)));
    assert!(hi - lo > 45., "{lo}..{hi}");
    // One connected shell holds the stain, never a shell per input triangle.
    let mut root = (0..film.mesh.positions.len()).collect::<Vec<_>>();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    for tri in film.mesh.indices.as_chunks::<3>().0 {
        let a = find(&mut root, tri[0] as usize);
        for &i in &tri[1..] {
            let b = find(&mut root, i as usize);
            root[b] = a;
        }
    }
    let mut size = std::collections::HashMap::new();
    for i in 0..root.len() {
        *size.entry(find(&mut root, i)).or_insert(0) += 1;
    }
    let largest = *size.values().max().unwrap();
    assert!(
        largest * 5 > root.len() * 4,
        "{largest} of {} in {} shells",
        root.len(),
        size.len()
    );
}

#[test]
fn a_large_mesh_round_trips_packed_and_a_small_one_as_lists() {
    let small = uv_sphere(Vec3::ZERO, 1., 8, 4);
    let text = serde_json::to_string(&small).unwrap();
    assert!(text.starts_with(r#"{"vertices":[["#));
    assert_eq!(
        serde_json::from_str::<TriangleMeshData>(&text).unwrap(),
        small
    );
    let large = uv_sphere(Vec3::ZERO, 1., 128, 64);
    let text = serde_json::to_string(&large).unwrap();
    assert!(text.starts_with(r#"{"vertices":""#));
    assert!(text.len() < 56 * large.vertices.len());
    assert_eq!(
        serde_json::from_str::<TriangleMeshData>(&text).unwrap(),
        large
    );
    let bad = text.replacen("\":\"", "\":\"A", 1);
    assert!(serde_json::from_str::<TriangleMeshData>(&bad).is_err());
}

#[test]
fn keyed_mesh_hits_in_local_space_and_replays_a_welded_moving_skin() {
    let mut s = shot();
    // Resting outside the domain, with the diagonal passing through the impact.
    let mut door = body(
        "leaf",
        ColliderShape::TriangleMesh(TriangleMeshData {
            vertices: vec![
                [1., -0.26, 0.24],
                [1., -0.26, 0.76],
                [1., 0.26, 0.76],
                [1., 0.26, 0.24],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }),
    );
    door.pivot = Some([1., 0., 0.5]);
    let angle = 0.20_f32;
    door.keyframes = serde_json::from_value(json!([
        {"frame":0,"position":[-0.85,0,0]},
        {"frame":4,"translation":[-0.85,0,0]},
        {"frame":10,"position":[-0.89,0.06,0],"rotation":glam::Quat::from_rotation_z(angle).to_array()}
    ])).unwrap();
    s.add_obstacle(door.clone()).unwrap();
    slug(&mut s, Vec3::new(0.05, 0., 0.5), Vec3::X);
    let film = surface(&mut s, 10, 1);
    let pose = door.pose(10., 1. / 60.);
    let mut sides = [0; 2];
    for (i, pair) in film.mesh.positions.as_chunks::<2>().0.iter().enumerate() {
        let world = Vec3::from(pair[1]);
        let local = pose.local(world);
        assert!((local.x - 0.99996).abs() < 2e-5);
        let velocity = Vec3::from(film.mesh.velocities[2 * i + 1]);
        assert!(velocity.distance(pose.velocity(world)) < 1e-4);
        if film.scalars[1].1[2 * i] > 0.4 {
            sides[usize::from(local.y > local.z - 0.5)] += 1;
        }
    }
    assert!(sides.into_iter().all(|n| n > 10), "{sides:?}");
    let particles = s.read_particles().unwrap();
    assert!(!particles.is_empty());
    for p in particles {
        let [x, y, z, _] = p.pos_mass;
        let q = pose.local(Vec3::new(x, y, z));
        if q.y.abs() < 0.25 && (q.z - 0.5).abs() < 0.25 {
            assert!(q.x <= 0.997, "particle crossed moving leaf: {q:?}");
        }
    }
}

#[test]
fn backside_fluid_does_not_bleed_through_thin_wall_to_opposite_face() {
    let mut s = FluidSession::new();
    // 12.5 mm voxel pitch so a realistic 18 mm closed porcelain tub wall is
    // cleanly resolved with zero particle tunneling.
    s.init_domain(DomainConfig {
        resolution: [40; 3],
        domain_min: [-0.25, -0.25, 0.25],
        domain_max: [0.25, 0.25, 0.75],
        fps: 60.0,
        gravity: [0.; 3],
        liquid: LiquidConfig {
            max_particles: 13000,
            ..LiquidConfig::default()
        },
        ..Default::default()
    })
    .unwrap();
    let (x0, x1) = (0.0_f32, 0.018_f32);
    let (y0, y1) = (-0.20_f32, 0.20_f32);
    let (z0, z1) = (0.30_f32, 0.70_f32);
    let thin_wall = TriangleMeshData {
        vertices: vec![
            [x0, y0, z0],
            [x0, y1, z0],
            [x0, y1, z1],
            [x0, y0, z1],
            [x1, y0, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x1, y0, z1],
        ],
        triangles: vec![
            // -X inner face
            [0, 3, 2],
            [0, 2, 1],
            // +X outer face
            [4, 5, 6],
            [4, 6, 7],
            // closed rim edges
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
        ],
    };
    s.add_obstacle(body("thin_wall", ColliderShape::TriangleMesh(thin_wall)))
        .unwrap();
    // Fire ArterialBlood onto the inner (-X) face only.
    s.add_emitter(LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "inner_slug".into(),
        shape: LiquidEmitterShape::Sphere {
            center: [-0.055, 0.0, 0.50],
            radius: 0.024,
        },
        initial_velocity: [2.2, 0.0, 0.0],
        particles_per_cell: 4,
        continuous: false,
        start_frame: 0,
        end_frame: None,
        jitter: 0.4,
        enabled: true,
    })
    .unwrap();
    let film = surface(&mut s, 6, 1);
    let particles = s.read_particles().unwrap();
    assert!(
        !particles.is_empty() && particles.iter().all(|p| p.pos_mass[0] <= 0.004),
        "all particles must stay on the inner (-X) side of the 18 mm wall"
    );
    let mut inner_wet = 0usize;
    let mut outer_wet = 0usize;
    for (i, pair) in film.mesh.positions.as_chunks::<2>().0.iter().enumerate() {
        let mask = film.scalars[1].1[2 * i];
        if mask <= 0.05 {
            continue;
        }
        let back = Vec3::from(pair[1]);
        if back.x < 0.002 {
            inner_wet += 1;
        } else if back.x > 0.016 {
            outer_wet += 1;
        }
    }
    assert!(
        inner_wet > 50,
        "expected strong wetting on impacted inner face, got {inner_wet}"
    );
    assert_eq!(
        outer_wet, 0,
        "inside-wall fluid must not bleed through to opposite outward-normal face"
    );
}
