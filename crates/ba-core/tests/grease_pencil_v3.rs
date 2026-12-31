//! Blender 5.3 Grease Pencil v3 (`OB_GREASE_PENCIL` / `ID_GP`) DNA parsing,
//! evaluation, modifier stack, held-frame caching, and optional Cycles render
//! parity tests against authentic Blender 5.3.1 fixtures.

use ba_data_abi::blend::{
    Blend,
    grease_pencil::{
        GpBlendMode, GpCapType, GpFillStyle, GpModifierKind, GpStrokeStyle, read_gp_modifiers,
        read_material_gp_style,
    },
    scene::ObjectType,
};
use ba_core::{
    blend_bridge::{gp_cache_stats, load_blend_to_store},
    cycles_live::LiveConfig,
    dom::NativeEngine,
    scene,
};
use ba_data_abi::scene_graph::SceneStore;
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant},
};

// Serializes tests that inspect or mutate the process-wide GP cache counters.
static GP_TEST_LOCK: Mutex<()> = Mutex::new(());

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/grease_pencil")
        .join(name)
}

fn open_blend(name: &str) -> Blend<'static> {
    Blend::from_reader(File::open(fixture(name)).expect("open fixture"), usize::MAX)
        .expect("parse fixture")
}

fn entity_name(snap: &ba_data_abi::scene_graph::Snapshot, h: ba_data_abi::scene_graph::H) -> Option<&str> {
    snap.bytes(h)
        .and_then(|b| std::str::from_utf8(b.get(8..)?).ok())
}

fn entity_mesh_tris(snap: &ba_data_abi::scene_graph::Snapshot, name: &str) -> Option<(u32, u32, u32)> {
    let ent = scene::entities(snap).find(|e| entity_name(snap, e.name) == Some(name))?;
    if ent.geometry == [0; 16] {
        return Some((ent.visibility, 0, 0));
    }
    let mesh = snap.mesh(ent.geometry)?;
    Some((ent.visibility, mesh.vertices, mesh.triangles))
}

#[test]
fn parses_blender_53_strokes_fills_layers_and_materials() {
    let blend = open_blend("gp_strokes_fills.blend");
    let ob = blend
        .objects()
        .find(|o| o.name == "GP_Main")
        .expect("GP_Main object");
    assert_eq!(ob.ty, ObjectType::GreasePencil);
    assert_eq!(ob.material_slots.len(), 5, "material_array slots");

    let gp = blend.grease_pencil(ob.data).expect("GreasePencil ID_GP");
    assert_eq!(gp.name, "GP_Main");
    assert!(!gp.stroke_order_3d);
    assert!(gp.uses_attribute_stroke_fill());
    assert_eq!(gp.materials.len(), 5);
    assert_eq!(gp.layers.len(), 4);
    assert!(!gp.groups.is_empty(), "StrokeGroup parsed");

    let fills = gp.layers.iter().find(|l| l.name == "Fills").unwrap();
    let strokes = gp.layers.iter().find(|l| l.name == "Strokes").unwrap();
    let overlay = gp.layers.iter().find(|l| l.name == "Overlay").unwrap();
    let hidden = gp.layers.iter().find(|l| l.name == "Hidden").unwrap();

    assert!(fills.visible && !fills.use_lights);
    assert!(strokes.visible && !strokes.use_lights);
    assert!(overlay.visible);
    assert!((overlay.opacity - 0.55).abs() < 1e-4);
    assert_eq!(overlay.blend_mode, GpBlendMode::Regular);
    assert!((overlay.translation[0] - 0.15).abs() < 1e-4);
    assert!((overlay.translation[2] + 0.1).abs() < 1e-4);
    assert!(hidden.hidden && !hidden.visible);

    // Drawing 0: star (fill_id=1), donut outer+hole (fill_id=2), L-shape (fill_id=3, hide_stroke)
    let d0 = gp
        .decode_drawing(&blend, fills.drawing_index_at(1).unwrap())
        .expect("decode Fills drawing");
    assert_eq!(d0.curve_count(), 4);
    assert_eq!(d0.fill_ids, vec![1, 2, 2, 3]);
    assert_eq!(d0.hide_stroke, vec![false, false, false, true]);
    assert!(d0.cyclic.iter().all(|&c| c));
    assert!((d0.fill_colors[3][3] - 0.75).abs() < 1e-4);

    // Drawing 1: round/flat caps, varying radius/opacity, vertex colors
    let d1 = gp
        .decode_drawing(&blend, strokes.drawing_index_at(1).unwrap())
        .expect("decode Strokes drawing");
    assert_eq!(d1.curve_count(), 3);
    assert_eq!(
        d1.start_caps,
        vec![GpCapType::Round, GpCapType::Flat, GpCapType::Round]
    );
    assert_eq!(
        d1.end_caps,
        vec![GpCapType::Round, GpCapType::Flat, GpCapType::Flat]
    );
    let r0 = d1.curve_range(0);
    assert!((d1.radii[r0.start] - 0.06).abs() < 1e-4);
    assert!((d1.radii[r0.start + 1] - 0.22).abs() < 1e-4);
    let r1 = d1.curve_range(1);
    assert!((d1.opacities[r1.start] - 1.0).abs() < 1e-4);
    assert!((d1.opacities[r1.start + 1] - 0.5).abs() < 1e-4);
    assert!((d1.opacities[r1.start + 2] - 0.15).abs() < 1e-4);
    let r2 = d1.curve_range(2);
    assert_eq!(d1.vertex_colors[r2.start], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(d1.vertex_colors[r2.start + 1], [0.0, 1.0, 0.0, 1.0]);

    // MaterialGPencilStyle
    let star_style = read_material_gp_style(&blend, gp.materials[0]).expect("Star gp_style");
    assert_eq!(star_style.stroke_style, GpStrokeStyle::Solid);
    assert_eq!(star_style.fill_style, GpFillStyle::Solid);
    assert!((star_style.stroke_rgba[0] - 0.95).abs() < 1e-4);
    assert!((star_style.fill_rgba[0] - 0.85).abs() < 1e-4);
    assert!(star_style.show_stroke && star_style.show_fill);
}

#[test]
fn lowers_strokes_fills_lights_and_3d_order() {
    let _guard = GP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for name in [
        "gp_strokes_fills.blend",
        "gp_lights.blend",
        "gp_3d_order.blend",
        "gp_noise.blend",
    ] {
        let mut store = SceneStore::new(ba_data_abi::scene_graph::Scene::default().build().unwrap());
        let loaded = load_blend_to_store(fixture(name), &mut store)
            .unwrap_or_else(|e| panic!("load {name}: {e:#}"));
        assert!(
            loaded.sidecar.warnings().is_empty(),
            "{name} warnings: {:?}",
            loaded.sidecar.warnings()
        );
        let snap = store.head();
        let gp_ents: Vec<_> = scene::entities(&snap)
            .filter(|e| entity_name(&snap, e.name).is_some_and(|n| n.starts_with("GP_")))
            .collect();
        assert!(!gp_ents.is_empty(), "{name}: expected GP entity");
        for ent in gp_ents {
            assert_eq!(ent.visibility, 1, "{name}: GP must be camera-only visible");
            let mesh = snap.mesh(ent.geometry).expect("GP mesh");
            assert!(
                mesh.vertices > 0 && mesh.triangles > 0,
                "{name}: non-empty mesh"
            );
        }
    }

    // Verify 3D stroke depth order flag.
    let b3d = open_blend("gp_3d_order.blend");
    let gp3d = b3d.grease_pencils().next().unwrap();
    assert!(gp3d.stroke_order_3d);
}

#[test]
fn parses_and_evaluates_all_core_gp_modifiers() {
    let _guard = GP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let blend = open_blend("gp_modifiers.blend");
    let mut seen = Vec::new();
    for o in blend.objects().filter(|o| o.ty == ObjectType::GreasePencil) {
        for m in read_gp_modifiers(&blend, o.old) {
            let tag = match m.kind {
                GpModifierKind::Opacity { .. } => "Opacity",
                GpModifierKind::Thickness { .. } => "Thickness",
                GpModifierKind::Offset { .. } => "Offset",
                GpModifierKind::Noise { .. } => "Noise",
                GpModifierKind::Subdiv { .. } => "Subdiv",
                GpModifierKind::Smooth { .. } => "Smooth",
                GpModifierKind::Array { .. } => "Array",
                GpModifierKind::Mirror { .. } => "Mirror",
                GpModifierKind::Armature { .. } => "Armature",
                GpModifierKind::Lattice { .. } => "Lattice",
                GpModifierKind::Tint { .. } => "Tint",
                GpModifierKind::Time { .. } => "Time",
            };
            seen.push(tag);
        }
    }
    let noise_blend = open_blend("gp_noise.blend");
    for o in noise_blend
        .objects()
        .filter(|o| o.ty == ObjectType::GreasePencil)
    {
        for m in read_gp_modifiers(&noise_blend, o.old) {
            if matches!(m.kind, GpModifierKind::Noise { .. }) {
                seen.push("Noise");
            }
        }
    }
    for expected in [
        "Opacity",
        "Thickness",
        "Offset",
        "Noise",
        "Subdiv",
        "Smooth",
        "Array",
        "Mirror",
        "Armature",
        "Lattice",
        "Tint",
        "Time",
    ] {
        assert!(
            seen.contains(&expected),
            "missing modifier {expected} in {seen:?}"
        );
    }

    let mut store = SceneStore::new(ba_data_abi::scene_graph::Scene::default().build().unwrap());
    let loaded = load_blend_to_store(fixture("gp_modifiers.blend"), &mut store).unwrap();
    assert!(
        loaded.sidecar.warnings().is_empty(),
        "{:?}",
        loaded.sidecar.warnings()
    );
    let snap = store.head();
    for ob_name in [
        "GP_MirrorThickTint",
        "GP_ArrayOffsetOpac",
        "GP_SubdivSmooth",
        "GP_Time",
        "GP_Lattice",
        "GP_Armature",
    ] {
        let (vis, verts, tris) =
            entity_mesh_tris(&snap, ob_name).unwrap_or_else(|| panic!("missing {ob_name}"));
        assert_eq!(vis, 1, "{ob_name}");
        assert!(
            verts > 0 && tris > 0,
            "{ob_name}: {verts} verts, {tris} tris"
        );
    }
}

#[test]
fn animated_keyframes_blank_frames_and_held_frame_cache() {
    let _guard = GP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t0 = Instant::now();
    let mut engine = NativeEngine::open_at(fixture("gp_animated.blend"), Some(1)).unwrap();
    let snap1 = engine.snapshot();
    let cold_us = t0.elapsed().as_micros();
    let (vis1, v1, tri1) = entity_mesh_tris(&snap1, "GP_Anim").unwrap();
    assert_eq!(vis1, 1);
    assert!(tri1 > 0);

    // Held frames 2, 3, 4 must hit the GP mesh cache with zero re-triangulation.
    let before = gp_cache_stats();
    let t_hold = Instant::now();
    for f in [2, 3, 4] {
        engine.frame_set(f).unwrap();
        let s = engine.snapshot();
        assert_eq!(
            entity_mesh_tris(&s, "GP_Anim"),
            Some((1, v1, tri1)),
            "frame {f}"
        );
    }
    let hold_us = t_hold.elapsed().as_micros() / 3;
    let after = gp_cache_stats();
    assert!(
        after.mesh_hits >= before.mesh_hits + 3,
        "expected >=3 held-frame mesh cache hits: before={before:?} after={after:?}"
    );
    assert_eq!(
        after.drawing_misses, before.drawing_misses,
        "held frames must not re-decode drawings: before={before:?} after={after:?}"
    );

    // Frame 5: switches to green triangle (different topology from red square).
    engine.frame_set(5).unwrap();
    let snap5 = engine.snapshot();
    let (vis5, _v5, tri5) = entity_mesh_tris(&snap5, "GP_Anim").unwrap();
    assert_eq!(vis5, 1);
    assert!(
        tri5 > 0 && tri5 != tri1,
        "frame 5 should switch drawing ({tri5} vs {tri1})"
    );

    // Frame 8: blank keyframe -> hidden / zero triangles.
    engine.frame_set(8).unwrap();
    let snap8 = engine.snapshot();
    let (vis8, _, tri8) = entity_mesh_tris(&snap8, "GP_Anim").unwrap();
    assert_eq!((vis8, tri8), (0, 0), "frame 8 is a blank keyframe");

    // Frame 10: switches to blue circle (20-gon, more triangles than square/triangle).
    engine.frame_set(10).unwrap();
    let snap10 = engine.snapshot();
    let (vis10, _, tri10) = entity_mesh_tris(&snap10, "GP_Anim").unwrap();
    assert_eq!(vis10, 1);
    assert!(tri10 > tri1 && tri10 > tri5, "frame 10 circle: {tri10}");

    eprintln!(
        "GP_ANIM_PERF cold_us={cold_us} held_avg_us={hold_us} stats={:?}",
        gp_cache_stats()
    );
}

#[test]
fn non_gp_scene_has_zero_gp_cache_activity() {
    let _guard = GP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let eval_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/eval/eval.blend");
    let before = gp_cache_stats();
    let mut store = SceneStore::new(ba_data_abi::scene_graph::Scene::default().build().unwrap());
    let _ = load_blend_to_store(eval_path, &mut store).unwrap();
    let after = gp_cache_stats();
    assert_eq!(before.drawing_hits, after.drawing_hits);
    assert_eq!(before.drawing_misses, after.drawing_misses);
    assert_eq!(before.mesh_hits, after.mesh_hits);
    assert_eq!(before.mesh_misses, after.mesh_misses);
}

#[test]
fn render_cycles_parity_when_requested() {
    let _guard = GP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(out_dir) = std::env::var("BA_GP_RENDER_OUT") else {
        return;
    };
    let worker = std::env::var("BA_CYCLES_WORKER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| ba_core::cycles_live::discover_worker(&[]).expect("discover worker"));
    let device = std::env::var("BA_GP_DEVICE").unwrap_or_else(|_| "CPU".to_string());
    let out_dir = PathBuf::from(out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let jobs: &[(&str, u32, u32, u32, &[i32])] = &[
        ("gp_strokes_fills", 512, 512, 32, &[1]),
        ("gp_animated", 256, 256, 16, &[1, 3, 5, 8, 10]),
        ("gp_lights", 256, 256, 64, &[1]),
        ("gp_modifiers", 512, 512, 32, &[1]),
        ("gp_3d_order", 256, 256, 16, &[1]),
    ];

    for &(name, w, h, samples, frames) in jobs {
        let path = fixture(&format!("{name}.blend"));
        let mut engine = NativeEngine::open_at(&path, Some(frames[0])).unwrap();
        for &f in frames {
            engine.frame_set(f).unwrap();
            let cfg = LiveConfig::new(worker.clone(), w, h, vec![samples]).with_device(&device);
            let t0 = Instant::now();
            let out = engine
                .render_cycles_output(cfg, Duration::from_secs(120), |_| {})
                .unwrap_or_else(|e| panic!("render {name} f{f}: {e:#}"));
            let ms = t0.elapsed().as_millis();
            let png_path = out_dir.join(format!("{name}_f{f:02}_baku.png"));
            image::save_buffer(
                &png_path,
                &out.rgba,
                out.width,
                out.height,
                image::ColorType::Rgba8,
            )
            .unwrap();
            eprintln!("RENDERED {} ({ms} ms)", png_path.display());
        }
    }
}
