//! Blender 5.3 particle systems and legacy hair children parity tests.
//!
//! Fixtures in `tests/fixtures/particles/` are generated directly by stock
//! Blender 5.3.0 (`generate.py`).

use ba_blend::Blend;
use ba_core::{cycles_live::LiveConfig, dom::NativeEngine, scene::rebuild};
use ba_scene_graph::{Id, Scene};
use glam::{Mat4, Vec3};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/particles")
        .join(name)
}

#[derive(Debug)]
struct ParsedHair {
    entity: Id,
    shape: u8,
    vis_override: u8,
    curves: usize,
    keys: usize,
    positions: Vec<Vec3>,
    radii: Vec<f32>,
    offsets: Vec<u32>,
    has_active_uv: bool,
    uv_layer_count: usize,
    uvs: Vec<[f32; 2]>,
}

fn read_u32(b: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn read_f32(b: &[u8], pos: &mut usize) -> f32 {
    let v = f32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn parse_baphar(data: &[u8]) -> Option<ParsedHair> {
    if !data.starts_with(b"BAPHAR01") {
        return None;
    }
    let mut pos = 8;
    let entity: Id = data[pos..pos + 16].try_into().unwrap();
    pos += 16;
    let _material: Id = data[pos..pos + 16].try_into().unwrap();
    pos += 16;
    let shape = data[pos];
    let vis_override = data[pos + 1];
    pos += 4;
    let curves = read_u32(data, &mut pos) as usize;
    let keys = read_u32(data, &mut pos) as usize;
    let mut positions = Vec::with_capacity(keys);
    let mut radii = Vec::with_capacity(keys);
    for _ in 0..keys {
        let x = read_f32(data, &mut pos);
        let y = read_f32(data, &mut pos);
        let z = read_f32(data, &mut pos);
        let r = read_f32(data, &mut pos);
        positions.push(Vec3::new(x, y, z));
        radii.push(r);
    }
    let mut offsets = Vec::with_capacity(curves + 1);
    for _ in 0..=curves {
        offsets.push(read_u32(data, &mut pos));
    }
    let color_count = read_u32(data, &mut pos) as usize;
    for _ in 0..color_count {
        let n = read_u32(data, &mut pos) as usize;
        pos += n + curves * 16;
    }
    // Generated coords
    pos += curves * 12;
    let mut has_active_uv = false;
    let mut uv_layer_count = 0usize;
    let mut uvs = Vec::new();
    if pos < data.len() {
        has_active_uv = read_u32(data, &mut pos) == 1;
        if has_active_uv {
            for _ in 0..curves {
                uvs.push([read_f32(data, &mut pos), read_f32(data, &mut pos)]);
            }
        }
        uv_layer_count = read_u32(data, &mut pos) as usize;
    }
    Some(ParsedHair {
        entity,
        shape,
        vis_override,
        curves,
        keys,
        positions,
        radii,
        offsets,
        has_active_uv,
        uv_layer_count,
        uvs,
    })
}

fn parse_bapcld(data: &[u8]) -> Option<(Id, u8, Vec<[f32; 4]>)> {
    if !data.starts_with(b"BAPCLD01") {
        return None;
    }
    let mut pos = 8;
    let entity: Id = data[pos..pos + 16].try_into().unwrap();
    pos += 32;
    let vis_override = data[pos];
    pos += 4;
    let count = read_u32(data, &mut pos) as usize;
    let mut pts = Vec::with_capacity(count);
    for _ in 0..count {
        pts.push([
            read_f32(data, &mut pos),
            read_f32(data, &mut pos),
            read_f32(data, &mut pos),
            read_f32(data, &mut pos),
        ]);
    }
    Some((entity, vis_override, pts))
}

fn decode_str(scene: &Scene, h: ba_scene_graph::H) -> String {
    let Some(b) = scene.resources.bytes(h) else {
        return String::new();
    };
    if b.len() < 8 {
        return String::new();
    }
    let len = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    String::from_utf8_lossy(&b[8..(8 + len).min(b.len())]).into_owned()
}

fn entity_name(scene: &Scene, id: Id) -> String {
    let Some(e) = scene.entities.get(&id) else {
        return String::new();
    };
    decode_str(scene, e.name)
}

fn entity_mat(t: [f32; 12]) -> Mat4 {
    Mat4::from_cols_array(&[
        t[0], t[4], t[8], 0.0, t[1], t[5], t[9], 0.0, t[2], t[6], t[10], 0.0, t[3], t[7], t[11],
        1.0,
    ])
}

fn bbox_of(pts: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for p in pts {
        mn = mn.min(p);
        mx = mx.max(p);
    }
    (mn, mx)
}

fn instance_positions(scene: &Scene, proto_name: &str) -> Vec<Vec3> {
    scene
        .entities
        .values()
        .filter(|e| {
            let n = decode_str(scene, e.name);
            if n != proto_name {
                return false;
            }
            // Exclude the authored prototype placed at x = 100.
            e.transform[3] < 50.0
        })
        .map(|e| Vec3::new(e.transform[3], e.transform[7], e.transform[11]))
        .collect()
}

#[test]
fn interpolated_hair_children_clump_curl_vgroups_and_armature_motion() {
    let path = fixture("hair_interp_armature.blend");
    let mut engine = NativeEngine::open_at(&path, Some(1)).unwrap();
    let s1 = rebuild(&engine.snapshot()).unwrap();
    let hairs1: Vec<_> = s1.assets.0.values().filter_map(|d| parse_baphar(d)).collect();
    assert_eq!(hairs1.len(), 1, "expected 1 BAPHAR01 asset at frame 1");
    let h1 = &hairs1[0];
    assert_eq!(h1.curves, 1200, "60 parents * 20 rendered children");
    assert_eq!(h1.keys, 1200 * 9, "render_step=3 => 9 keys/strand");
    assert_eq!(h1.shape, 1, "cycles_curves.shape = THICK (1)");
    assert_ne!(h1.vis_override & 0x80, 0);
    assert!(h1.has_active_uv || h1.uv_layer_count > 0, "expected root surface UVs");
    assert!(
        h1.uvs.iter().all(|uv| uv[0].is_finite() && uv[1].is_finite()),
        "all root UVs must be finite"
    );
    // Close-tip & radius profile check
    for c in 0..h1.curves {
        let start = h1.offsets[c] as usize;
        let end = h1.offsets[c + 1] as usize;
        assert!((h1.radii[start] - 1.5 * 0.025 * 0.5).abs() < 1e-6);
        assert_eq!(h1.radii[end - 1], 0.0, "use_close_tip must zero tip radius");
    }
    let m1 = entity_mat(s1.entities[&h1.entity].transform);
    let (mn1, mx1) = bbox_of(h1.positions.iter().map(|&p| m1.transform_point3(p)));
    // Blender 5.3.0 reference bbox at frame 1:
    // min [-1.141, -1.422, -0.344], max [1.762, 1.427, 1.484]
    let ref_mn1 = Vec3::new(-1.1411, -1.4219, -0.3435);
    let ref_mx1 = Vec3::new(1.7617, 1.4267, 1.4841);
    eprintln!("hair f1 bbox: min={mn1:?} max={mx1:?} (ref min={ref_mn1:?} max={ref_mx1:?})");
    // Density vertex group suppresses bottom hemisphere (z >= -0.5, not -1.75).
    assert!(mn1.z > -0.55, "density vertex group should suppress bottom hair: {mn1:?}");
    // Length vertex group makes +X hair significantly longer than -X hair.
    assert!(mx1.x > (-mn1.x) + 0.3, "length vertex group asymmetry: min={mn1:?} max={mx1:?}");
    assert!((mn1 - ref_mn1).length() < 0.25, "f1 min mismatch: {mn1:?} vs {ref_mn1:?}");
    assert!((mx1 - ref_mx1).length() < 0.25, "f1 max mismatch: {mx1:?} vs {ref_mx1:?}");

    // Advance to frame 10: armature bone moves +1.1 in X, rotates 35 deg around Y.
    engine.frame_set(10).unwrap();
    let s10 = rebuild(&engine.snapshot()).unwrap();
    let hairs10: Vec<_> = s10.assets.0.values().filter_map(|d| parse_baphar(d)).collect();
    assert_eq!(hairs10.len(), 1);
    let h10 = &hairs10[0];
    assert_eq!(h10.curves, 1200);
    let m10 = entity_mat(s10.entities[&h10.entity].transform);
    let (mn10, mx10) = bbox_of(h10.positions.iter().map(|&p| m10.transform_point3(p)));
    // Blender 5.3.0 reference bbox at frame 10:
    // min [-0.045, -1.645, -0.344], max [2.748, 1.227, 1.484]
    let ref_mn10 = Vec3::new(-0.0448, -1.6448, -0.3435);
    let ref_mx10 = Vec3::new(2.7476, 1.2266, 1.4841);
    eprintln!("hair f10 bbox: min={mn10:?} max={mx10:?} (ref min={ref_mn10:?} max={ref_mx10:?})");
    assert!((mn10 - ref_mn10).length() < 0.25, "f10 min mismatch: {mn10:?} vs {ref_mn10:?}");
    assert!((mx10 - ref_mx10).length() < 0.25, "f10 max mismatch: {mx10:?} vs {ref_mx10:?}");
}

#[test]
fn hair_all_kink_modes_flat_planes_and_ngon() {
    let path = fixture("hair_kink_modes.blend");
    let engine = NativeEngine::open_at(&path, Some(1)).unwrap();
    let scene = rebuild(&engine.snapshot()).unwrap();
    let hairs: Vec<_> = scene.assets.0.values().filter_map(|d| parse_baphar(d)).collect();
    assert_eq!(hairs.len(), 5, "expected all 5 kink/ngon hair systems");
    let mut by_name = std::collections::HashMap::new();
    for h in &hairs {
        let name = entity_name(&scene, h.entity);
        let m = entity_mat(scene.entities[&h.entity].transform);
        let (mn, mx) = bbox_of(h.positions.iter().map(|&p| m.transform_point3(p)));
        eprintln!("kink {name}: curves={} keys={} min={mn:?} max={mx:?}", h.curves, h.keys);
        assert_eq!(h.curves, 80, "{name} should emit 10 * 8 = 80 child strands");
        assert!(h.positions.iter().all(|p| p.is_finite()));
        by_name.insert(name, (mn, mx));
    }
    // Check Braid, Wave, Radial, Spiral, HexNgon all present and bounded near Blender 5.3.
    let (b_mn, b_mx) = by_name["PlaneBraid"];
    assert!((b_mn - Vec3::new(-2.537, -0.575, 0.0)).length() < 0.15, "braid min {b_mn:?}");
    assert!((b_mx - Vec3::new(-1.471, 0.451, 1.0)).length() < 0.15, "braid max {b_mx:?}");
    let (w_mn, w_mx) = by_name["PlaneWave"];
    assert!((w_mn - Vec3::new(-1.185, -0.598, 0.0)).length() < 0.25, "wave min {w_mn:?}");
    assert!((w_mx - Vec3::new(-0.202, 0.615, 1.0)).length() < 0.25, "wave max {w_mx:?}");
    let (r_mn, r_mx) = by_name["PlaneRadial"];
    assert!((r_mn - Vec3::new(0.204, -0.479, 0.0)).length() < 0.2, "radial min {r_mn:?}");
    assert!((r_mx - Vec3::new(1.212, 0.517, 1.0)).length() < 0.2, "radial max {r_mx:?}");
    assert!(by_name.contains_key("PlaneSpiral"));
    let (n_mn, n_mx) = by_name["HexNgon"];
    assert!(n_mn.z >= -0.05 && n_mx.z > 0.8, "ngon hair bounds {n_mn:?}..{n_mx:?}");
}

/// How many particles `settings` can have alive at `frame`: births are evenly
/// spaced, and each life is shortened by a random part of up to `randlife`.
fn alive_range(file: &Blend<'_>, settings: &str, frame: i32) -> std::ops::RangeInclusive<usize> {
    let part = file.ids("PA").find(|p| p.id_name() == settings).unwrap();
    let total = part.int("totpart");
    let (start, end) = (part.float("sta"), part.float("end"));
    let longest = part.float("lifetime");
    let alive = |life: f32| {
        (0..total)
            .map(|p| start + (end - start) * p as f32 / total as f32)
            .filter(|birth| *birth <= frame as f32 && birth + life > frame as f32)
            .count()
    };
    alive(longest * (1.0 - part.float("randlife")))..=alive(longest)
}

#[test]
fn animated_emitter_object_and_weighted_collection_instancing() {
    let path = fixture("emitter_obj_coll_anim.blend");
    let mut engine = NativeEngine::open_at(&path, Some(1)).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let file = Blend::parse(&bytes).unwrap();
    // Lives on the collection emitter are not random: Blender 5.3.0 alive counts.
    let expected = [(1, 1), (10, 20), (12, 24), (20, 24), (30, 4)];
    let mut mean_x_f10 = 0.0f32;
    let mut mean_x_f20 = 0.0f32;
    for (frame, want_coll) in expected {
        let want_obj = alive_range(&file, "ParticleSettings", frame);
        engine.frame_set(frame).unwrap();
        let scene = rebuild(&engine.snapshot()).unwrap();
        let cubes = instance_positions(&scene, "ProtoCube");
        let cones = instance_positions(&scene, "ProtoCone");
        let icos = instance_positions(&scene, "ProtoIco");
        eprintln!(
            "emitter f{frame}: cubes={} (want {want_obj:?}), cones={} icos={} total={} (want {want_coll})",
            cubes.len(),
            cones.len(),
            icos.len(),
            cones.len() + icos.len()
        );
        assert!(
            want_obj.contains(&cubes.len()),
            "frame {frame} object emitter: {} alive, want {want_obj:?}",
            cubes.len()
        );
        assert_eq!(
            cones.len() + icos.len(),
            want_coll,
            "frame {frame} collection emitter alive count"
        );
        if frame == 10 {
            mean_x_f10 = cubes.iter().map(|p| p.x).sum::<f32>() / cubes.len() as f32;
        }
        if frame == 12 {
            // Weighted collection: ProtoCone count=3, ProtoIco count=1.
            assert!(cones.len() > icos.len(), "weighted collection should favor ProtoCone");
            // EmitterColl has show_instancer_for_render = False.
            let em_coll = scene
                .entities
                .iter()
                .find(|(id, _)| entity_name(&scene, **id) == "EmitterColl")
                .map(|(_, e)| e)
                .unwrap();
            assert_eq!(em_coll.visibility, 0, "hidden emitter must have visibility 0");
        }
        if frame == 20 {
            mean_x_f20 = cubes.iter().map(|p| p.x).sum::<f32>() / cubes.len() as f32;
        }
    }
    // Emitter moves from x=-1.5 (f1) to x=+1.5 (f20); later-born surviving particles shift right.
    assert!(
        mean_x_f20 > mean_x_f10 + 0.5,
        "animated emitter motion not followed: f10={mean_x_f10} f20={mean_x_f20}"
    );
}

#[test]
fn baked_ptcache_embedded_and_disk_exact_and_interpolated() {
    // Blender 5.3.0 reference (frame_step=2: cached odd frames 1,3,...,25):
    // f10 (interpolated): 50 alive, min [-0.738312, -0.735206, 0.028608], max [0.849217, 0.713216, 0.908135]
    // f11 (exact):        50 alive, min [-0.742621, -0.732458, 0.179960], max [0.872111, 0.706885, 0.977179]
    // f22 (interpolated): 33 alive, min [-0.879560, -0.959056, 0.363120], max [1.160835, 0.794410, 1.154207]
    let cases = [
        (
            10,
            50usize,
            Vec3::new(-0.738312, -0.735206, 0.028608),
            Vec3::new(0.849217, 0.713216, 0.908135),
            0.02f32,
        ),
        (
            11,
            50usize,
            Vec3::new(-0.742621, -0.732458, 0.179960),
            Vec3::new(0.872111, 0.706885, 0.977179),
            1e-4f32,
        ),
        (
            22,
            33usize,
            Vec3::new(-0.879560, -0.959056, 0.363120),
            Vec3::new(1.160835, 0.794410, 1.154207),
            0.02f32,
        ),
    ];
    for name in ["emitter_ptcache_mem.blend", "emitter_ptcache_disk.blend"] {
        let mut engine = NativeEngine::open_at(fixture(name), Some(1)).unwrap();
        for (frame, want_n, ref_mn, ref_mx, tol) in cases {
            engine.frame_set(frame).unwrap();
            let scene = rebuild(&engine.snapshot()).unwrap();
            let pts = instance_positions(&scene, "Proto");
            let (mn, mx) = bbox_of(pts.iter().copied());
            eprintln!(
                "{name} f{frame}: n={} (want {want_n}) dmin={:.6} dmax={:.6}",
                pts.len(),
                (mn - ref_mn).length(),
                (mx - ref_mx).length()
            );
            assert_eq!(pts.len(), want_n, "{name} f{frame} count");
            assert!(
                (mn - ref_mn).length() < tol,
                "{name} f{frame} min {mn:?} vs {ref_mn:?}"
            );
            assert!(
                (mx - ref_mx).length() < tol,
                "{name} f{frame} max {mx:?} vs {ref_mx:?}"
            );
        }
    }
}

#[test]
fn emitter_halo_path_line_none_and_volume_grid_modes() {
    let engine = NativeEngine::open_at(fixture("emitter_modes.blend"), Some(10)).unwrap();
    let scene = rebuild(&engine.snapshot()).unwrap();
    let mut clouds = std::collections::HashMap::new();
    let mut curves = std::collections::HashMap::new();
    for data in scene.assets.0.values() {
        if let Some((ent, vis, pts)) = parse_bapcld(data) {
            clouds.insert(entity_name(&scene, ent), (vis, pts));
        } else if let Some(h) = parse_baphar(data) {
            curves.insert(entity_name(&scene, h.entity), h);
        }
    }
    assert_eq!(clouds["EmHalo"].1.len(), 16, "HALO emits 16 native PointCloud points");
    assert_eq!(clouds["EmVolGrid"].1.len(), 64, "4x4x4 volume grid inside cube = 64 points");
    assert_ne!(clouds["EmVolGrid"].0 & 0x80, 0, "hidden emitter pointcloud stays visible");
    assert_eq!(curves["EmPath"].curves, 16, "PATH emits 16 trajectory curves");
    assert_eq!(curves["EmPath"].keys, 16 * 9, "render_step=3 => 9 keys/trajectory");
    assert_eq!(curves["EmLine"].curves, 16, "LINE emits 16 velocity streaks");
    assert_eq!(curves["EmLine"].keys, 16 * 2, "LINE has 2 keys/streak");
    assert!(!clouds.contains_key("EmNoneHidden") && !curves.contains_key("EmNoneHidden"));
    assert!(!clouds.contains_key("EmNoneShown") && !curves.contains_key("EmNoneShown"));

    let vis_of = |name: &str| {
        scene
            .entities
            .iter()
            .find(|(id, _)| entity_name(&scene, **id) == name)
            .map(|(_, e)| e.visibility)
            .unwrap()
    };
    assert_eq!(vis_of("EmNoneHidden"), 0);
    assert_ne!(vis_of("EmNoneShown"), 0);
    assert_eq!(vis_of("EmLine"), 0);
    assert_eq!(vis_of("EmVolGrid"), 0);
}

#[test]
#[ignore = "run in release mode: cargo test --release -p ba-core --test particles_hair_parity bench_100k -- --ignored --nocapture"]
fn bench_100k_interpolated_child_hair_strands() {
    let bytes = std::fs::read(fixture("hair_100k_bench.blend")).unwrap();
    let file = Blend::parse(&bytes).unwrap();
    let ob = file.objects().find(|o| o.name == "BenchScalp").unwrap();
    let mesh = file.mesh(ob.data).unwrap();
    let mod_val = file.get(ob.modifiers[0].old).unwrap();

    // Warm up rayon thread pool.
    let warm = ba_blend::hair::particle_strands(mod_val, &mesh, 0.0, false).unwrap();
    assert_eq!(warm.offsets.len() - 1, 100_000);
    assert_eq!(warm.positions.len(), 900_000);

    let mut times_ms = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let out = ba_blend::hair::particle_strands(mod_val, &mesh, 0.0, false).unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(out.offsets.len() - 1, 100_000);
        times_ms.push(dt);
    }
    times_ms.sort_by(f64::total_cmp);
    println!(
        "BENCH_100K_HAIR: strands=100000 keys=900000 min={:.2}ms median={:.2}ms max={:.2}ms runs={times_ms:?}",
        times_ms[0], times_ms[2], times_ms[4]
    );
}

#[test]
#[ignore = "requires BA_CYCLES_WORKER and reference renders in /tmp/ba-parity5-fixtures"]
fn cycles_render_parity_against_blender_53() {
    let worker = PathBuf::from(std::env::var("BA_CYCLES_WORKER").expect("BA_CYCLES_WORKER"));
    let out_dir = Path::new("/tmp/ba-parity5-fixtures");
    let cases = [
        ("hair_interp_armature.blend", 1, Some("ref_hair_f1.png"), "ba_hair_f1.png"),
        ("hair_interp_armature.blend", 10, Some("ref_hair_f10.png"), "ba_hair_f10.png"),
        ("emitter_obj_coll_anim.blend", 12, Some("ref_emitter_f12.png"), "ba_emitter_f12.png"),
        ("emitter_ptcache_mem.blend", 10, Some("ref_ptcache_f10.png"), "ba_ptcache_f10.png"),
        ("emitter_modes.blend", 10, None, "ba_modes_f10.png"),
    ];
    for (blend_name, frame, ref_name, out_name) in cases {
        let mut engine = NativeEngine::open_at(fixture(blend_name), Some(frame)).unwrap();
        let mut cfg = LiveConfig::new(worker.clone(), 256, 256, vec![32]);
        cfg.need_linear = false;
        let out = engine
            .render_cycles_output(cfg, Duration::from_secs(60), |_| {})
            .unwrap();
        let img = image::RgbaImage::from_raw(out.width, out.height, out.rgba.clone()).unwrap();
        img.save(out_dir.join(out_name)).unwrap();
        if let Some(rn) = ref_name {
            let ref_img = image::open(out_dir.join(rn)).unwrap().to_rgba8();
            let mut sum_abs = 0.0f64;
            let mut sum_sq = 0.0f64;
            let n = (256 * 256 * 3) as f64;
            for (a, b) in img.pixels().zip(ref_img.pixels()) {
                for c in 0..3 {
                    let d = (f64::from(a[c]) - f64::from(b[c])) / 255.0;
                    sum_abs += d.abs();
                    sum_sq += d * d;
                }
            }
            let mae = sum_abs / n;
            let mse = sum_sq / n;
            let psnr = if mse > 0.0 {
                -10.0 * mse.log10()
            } else {
                f64::INFINITY
            };
            println!(
                "RENDER_PARITY {out_name} vs {rn}: MAE={mae:.5} PSNR={psnr:.2}dB render_ms={:.1}",
                out.render_ms
            );
        } else {
            let non_bg = img
                .pixels()
                .filter(|p| p[0].abs_diff(108) > 15 || p[1].abs_diff(114) > 15 || p[2].abs_diff(129) > 15)
                .count();
            println!("RENDER_OK {out_name}: non_bg_px={non_bg} render_ms={:.1}", out.render_ms);
            assert!(non_bg > 500, "expected rendered pointcloud/path/line geometry");
        }
    }
}
