//! Reproducible multi-character material & shader-node edit scaling benchmark.
//!
//! Run with:
//!   CARGO_BUILD_JOBS=8 cargo test --release -p ba-ffi --test material_edit_scaling -- --ignored --nocapture

use ba_core::dom::NativeEngine;
use ba_ffi::*;
use std::ffi::CString;
use std::path::Path;
use std::time::Instant;

fn ok(status: BaStatus, what: &str) {
    assert_eq!(
        status,
        BaStatus::Ok,
        "{what}: {}",
        ba_ffi::last_error_string()
    );
}

fn make_grid_mesh(side: usize) -> (Vec<f32>, Vec<u32>) {
    let verts_per_side = side + 1;
    let mut xyz = Vec::with_capacity(verts_per_side * verts_per_side * 3);
    for y in 0..verts_per_side {
        for x in 0..verts_per_side {
            xyz.push(x as f32 * 0.01);
            xyz.push(y as f32 * 0.01);
            xyz.push(((x * 7 + y * 13) % 11) as f32 * 0.001);
        }
    }
    let mut indices = Vec::with_capacity(side * side * 6);
    for y in 0..side {
        for x in 0..side {
            let i0 = (y * verts_per_side + x) as u32;
            let i1 = i0 + 1;
            let i2 = i0 + verts_per_side as u32;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i3, i0, i3, i2]);
        }
    }
    (xyz, indices)
}

fn write_noisy_png(path: &Path, width: u32, height: u32, seed: u64) {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for chunk in rgba.as_chunks_mut::<4>().0 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let b = state.to_le_bytes();
        chunk[0] = b[0];
        chunk[1] = b[1];
        chunk[2] = b[2];
        chunk[3] = 255;
    }
    let file = std::fs::File::create(path).unwrap();
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&rgba).unwrap();
}

struct RunStats {
    n: usize,
    meshes_ms: f64,
    images_ms: f64,
    materials_ms: f64,
    flush_ms: f64,
    save_ms: f64,
    total_ms: f64,
    blend_bytes: usize,
    blocks: usize,
    edits: usize,
}

fn run_scene(n: usize, defer: bool, tex_paths: &[CString], xyz: &[f32], indices: &[u32]) -> RunStats {
    let mut engine = NativeEngine::new().unwrap();
    // Match `program.run`: hold a checkpoint across the entire script execution.
    let _checkpoint = engine.checkpoint();
    let mut overlay = EngineOverlay::default();

    let vert_count = xyz.len() / 3;
    let tri_count = indices.len() / 3;

    let mut meshes_ms = 0.0f64;
    let mut images_ms = 0.0f64;
    let mut materials_ms = 0.0f64;
    let mut edits = 0usize;

    let t_total = Instant::now();

    let mut build = |eng: &mut NativeEngine| {
        with_engine_scene_overlay(eng, &mut overlay, |scene| {
            for c in 0..n {
                // 3 dense meshes per character (3 * 20,000 = 60,000 tris/char).
                let tm = Instant::now();
                let mut mesh_ids = [0u32; 3];
                for (m, slot) in mesh_ids.iter_mut().enumerate() {
                    let name = CString::new(format!("Char{c}_Mesh{m}")).unwrap();
                    unsafe {
                        ok(
                            ba_scene_add_mesh(
                                scene,
                                name.as_ptr(),
                                xyz.as_ptr(),
                                vert_count,
                                indices.as_ptr(),
                                tri_count,
                                slot,
                            ),
                            "add_mesh",
                        );
                    }
                }
                meshes_ms += tm.elapsed().as_secs_f64() * 1000.0;

                // 2 packed 512x512 textures per character (~2 MB/char).
                let ti = Instant::now();
                let mut img_ids = [0u32; 2];
                for (i, slot) in img_ids.iter_mut().enumerate() {
                    let path = &tex_paths[i % tex_paths.len()];
                    let space = if i == 0 { c"sRGB" } else { c"Non-Color" };
                    unsafe {
                        ok(
                            ba_image_load(scene, path.as_ptr(), space.as_ptr(), c"auto".as_ptr(), slot),
                            "image_load",
                        );
                    }
                }
                images_ms += ti.elapsed().as_secs_f64() * 1000.0;

                // 12 materials per character, each with shader nodes, links, and input edits
                // (~18 shader/material edits per material = 216 edits/char).
                let tmat = Instant::now();
                for m in 0..12 {
                    let name = CString::new(format!("Char{c}_Mat{m}")).unwrap();
                    let pbr = BaPbr {
                        base_color: [0.6, 0.45, 0.35],
                        roughness: 0.4 + (m as f32) * 0.02,
                        metallic: if m % 4 == 0 { 0.8 } else { 0.0 },
                        ior: 1.45,
                        ..Default::default()
                    };
                    let mut mat_id = 0u32;
                    unsafe {
                        ok(ba_scene_pbr(scene, name.as_ptr(), &pbr, &mut mat_id), "pbr");
                    }
                    ok(ba_scene_assign(scene, mesh_ids[m % 3], mat_id), "assign");
                    ok(
                        ba_material_set_float(scene, mat_id, BA_MAT_ROUGHNESS, 0.35),
                        "mat_set_rough",
                    );
                    ok(
                        ba_material_set_float(scene, mat_id, BA_MAT_SPECULAR, 0.55),
                        "mat_set_spec",
                    );
                    ok(
                        ba_material_set_color(scene, mat_id, BA_MAT_BASE_COLOR, 0.7, 0.5, 0.4, 1.0),
                        "mat_set_color",
                    );

                    let mut tc = 0u32;
                    let mut map = 0u32;
                    let mut img = 0u32;
                    let mut noise = 0u32;
                    let mut ramp = 0u32;
                    let mut bump = 0u32;
                    unsafe {
                        ok(ba_shader_node_add(scene, mat_id, c"tex_coord".as_ptr(), &mut tc), "add tc");
                        ok(ba_shader_node_add(scene, mat_id, c"mapping".as_ptr(), &mut map), "add map");
                        ok(ba_shader_node_add(scene, mat_id, c"image_texture".as_ptr(), &mut img), "add img");
                        ok(ba_shader_node_add(scene, mat_id, c"noise_texture".as_ptr(), &mut noise), "add noise");
                        ok(ba_shader_node_add(scene, mat_id, c"color_ramp".as_ptr(), &mut ramp), "add ramp");
                        ok(ba_shader_node_add(scene, mat_id, c"ShaderNodeBump".as_ptr(), &mut bump), "add bump");

                        ok(ba_shader_set_image_id(scene, mat_id, img, img_ids[m % 2]), "set img");
                        ok(ba_shader_set_float(scene, mat_id, noise, c"Scale".as_ptr(), 12.0 + m as f32), "noise scale");
                        ok(ba_shader_set_float(scene, mat_id, noise, c"Detail".as_ptr(), 4.0), "noise detail");
                        ok(ba_shader_set_float(scene, mat_id, bump, c"Strength".as_ptr(), 0.25), "bump str");
                        let scale = [2.0f32, 2.0, 1.0];
                        ok(ba_shader_set_vec(scene, mat_id, map, c"Scale".as_ptr(), scale.as_ptr()), "map scale");
                        let pos = [0.0f32, 0.5, 1.0];
                        let rgba = [
                            0.1f32, 0.1, 0.1, 1.0,
                            0.5, 0.5, 0.5, 1.0,
                            0.9, 0.9, 0.9, 1.0,
                        ];
                        ok(ba_shader_set_ramp(scene, mat_id, ramp, pos.as_ptr(), rgba.as_ptr(), 3), "ramp");

                        ok(ba_shader_link(scene, mat_id, tc, c"UV".as_ptr(), map, c"Vector".as_ptr()), "link tc->map");
                        ok(ba_shader_link(scene, mat_id, map, c"Vector".as_ptr(), img, c"Vector".as_ptr()), "link map->img");
                        ok(ba_shader_link(scene, mat_id, map, c"Vector".as_ptr(), noise, c"Vector".as_ptr()), "link map->noise");
                        ok(ba_shader_link(scene, mat_id, noise, c"Fac".as_ptr(), ramp, c"Fac".as_ptr()), "link noise->ramp");
                        ok(ba_shader_link(scene, mat_id, ramp, c"Color".as_ptr(), bump, c"Height".as_ptr()), "link ramp->bump");
                        ok(ba_shader_link(scene, mat_id, img, c"Color".as_ptr(), 1, c"Base Color".as_ptr()), "link img->bsdf");
                        ok(ba_shader_link(scene, mat_id, bump, c"Normal".as_ptr(), 1, c"Normal".as_ptr()), "link bump->bsdf");
                    }
                    edits += 24;
                }
                materials_ms += tmat.elapsed().as_secs_f64() * 1000.0;
            }
        });
    };

    if defer {
        engine
            .defer_edit_no_flush(|eng| {
                build(eng);
                Ok(())
            })
            .unwrap();
    } else {
        build(&mut engine);
    }

    let tf = Instant::now();
    engine.flush_deferred_eval().unwrap();
    engine.flush_deferred().unwrap();
    let flush_ms = tf.elapsed().as_secs_f64() * 1000.0;

    let ts = Instant::now();
    let saved = engine.exact_save();
    let blend_bytes = saved.len();
    let blocks = engine.document().blocks().len();
    let save_ms = ts.elapsed().as_secs_f64() * 1000.0;

    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    RunStats {
        n,
        meshes_ms,
        images_ms,
        materials_ms,
        flush_ms,
        save_ms,
        total_ms,
        blend_bytes,
        blocks,
        edits,
    }
}

#[test]
#[ignore]
fn bench_multi_character_material_scaling() {
    let dir = tempfile::tempdir().unwrap();
    let p0 = dir.path().join("albedo.png");
    let p1 = dir.path().join("normal.png");
    write_noisy_png(&p0, 512, 512, 1);
    write_noisy_png(&p1, 512, 512, 2);
    let tex_paths = vec![
        CString::new(p0.to_str().unwrap()).unwrap(),
        CString::new(p1.to_str().unwrap()).unwrap(),
    ];
    // 100x100 grid = 20,000 tris; 3 per character = 60,000 tris/char.
    let (xyz, indices) = make_grid_mesh(100);

    let ns: Vec<usize> = std::env::var("BENCH_NS")
        .unwrap_or_else(|_| "1,4,8".to_owned())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let defer = std::env::var("BENCH_DEFER")
        .map(|v| v != "0")
        .unwrap_or(true);

    eprintln!("=== multi-character material edit scaling (defer={defer}) ===");
    eprintln!(
        "{:>3} {:>6} {:>7} {:>10} {:>10} {:>10} {:>12} {:>10} {:>9} {:>12}",
        "N", "edits", "blocks", "blend_MB", "mesh_ms", "img_ms", "mat_ms", "flush_ms", "save_ms", "total_ms"
    );
    for n in ns {
        let s = run_scene(n, defer, &tex_paths, &xyz, &indices);
        eprintln!(
            "{:>3} {:>6} {:>7} {:>10.2} {:>10.1} {:>10.1} {:>12.1} {:>10.1} {:>9.1} {:>12.1}",
            s.n,
            s.edits,
            s.blocks,
            s.blend_bytes as f64 / (1024.0 * 1024.0),
            s.meshes_ms,
            s.images_ms,
            s.materials_ms,
            s.flush_ms,
            s.save_ms,
            s.total_ms,
        );
    }
}
