//! Blender 5.3 parity tests for varying-topology Alembic Ogawa (`.abc`) and
//! OpenUSD (`.usda` / `.usdc`) mesh-sequence cache readers.

use ba_blend::mesh::{
    AttributeValues, CustomNormals, MeshDomain,
    cache::{AlembicArchive, MeshSeqReadOptions, read_alembic_mesh, sharpness_to_crease},
    usd::parse_usd_stage,
};

const ABC_FRAC: &[u8] = include_bytes!("fixtures/mesh_cache/varying_frac.abc");
const USDA_FRAC: &[u8] = include_bytes!("fixtures/mesh_cache/varying_frac.usda");
const USDC_FRAC: &[u8] = include_bytes!("fixtures/mesh_cache/varying_frac.usdc");
const ABC_CREASE: &[u8] = include_bytes!("fixtures/mesh_cache/subd_crease.abc");
const USDC_CREASE: &[u8] = include_bytes!("fixtures/mesh_cache/subd_crease.usdc");

fn approx3(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps && (a[2] - b[2]).abs() <= eps
}

fn approx2(a: [f32; 2], b: [f32; 2], eps: f32) -> bool {
    (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps
}

#[test]
fn alembic_varying_topology_matches_blender_53_forward_and_backward() {
    let archive = AlembicArchive::parse(ABC_FRAC).expect("parse Ogawa");
    assert_eq!(archive.mesh_paths(ABC_FRAC), vec!["/Frac/Frac"]);
    assert!(
        archive.fixed_topology_info(ABC_FRAC, "/Frac/Frac").is_none(),
        "varying-topology archive must not report fixed topology"
    );

    let mats = vec!["MatA".to_owned(), "MatB".to_owned()];
    let opts = MeshSeqReadOptions {
        velocity_name: ".velocities",
        velocity_factor: 1.0,
        material_names: &mats,
        ..MeshSeqReadOptions::default()
    };

    // Seek forward and backward across all 4 frames (including empty frame 4).
    for frame in [1, 2, 3, 4, 2, 1, 4, 3] {
        let time = f64::from(frame) / 24.0;
        let out = archive
            .read_mesh(ABC_FRAC, "/Frac/Frac", time, &opts)
            .unwrap_or_else(|e| panic!("frame {frame} failed: {e}"));
        assert!(out.topology_varying);
        match frame {
            1 => {
                assert_eq!(out.mesh.positions.len(), 5);
                assert_eq!(out.mesh.face_count(), 2);
                assert_eq!(out.mesh.face_verts(0), Some(&[0, 1, 2, 3][..]));
                assert_eq!(out.mesh.face_verts(1), Some(&[3, 2, 4][..]));
                assert!(approx3(out.mesh.positions[4], [1.0, 3.0, 0.5], 1e-5));
                assert_eq!(out.mesh.material_indices, vec![0, 1]);
                // Primary + secondary UV maps reversed properly from CW to CCW.
                let uv1 = out.mesh.uv_map("UVMap").expect("UVMap");
                assert_eq!(uv1.values.len(), 7);
                assert!(approx2(uv1.values[0], [0.0, 0.0], 1e-5));
                assert!(approx2(uv1.values[1], [0.5, 0.0], 1e-5));
                assert!(approx2(uv1.values[2], [0.5, 0.5], 1e-5));
                assert!(approx2(uv1.values[3], [0.0, 0.5], 1e-5));
                let uv2 = out.mesh.uv_map("UV2").expect("UV2");
                assert_eq!(uv2.values.len(), 7);
                assert!(approx2(uv2.values[1], [0.8, 0.0], 1e-5));
                // Point color attribute.
                let col = out
                    .mesh
                    .colors
                    .iter()
                    .find(|c| c.name == "Col")
                    .expect("Col");
                assert_eq!(col.domain, MeshDomain::Point);
                assert_eq!(col.values.len(), 5);
                assert!((col.values[2][0] - 0.2).abs() < 1e-5);
                assert!((col.values[2][1] - 0.2).abs() < 1e-5);
                // Custom corner normals on flat frame 1.
                assert!(matches!(
                    out.mesh.custom_normals,
                    Some(CustomNormals::Float(MeshDomain::Corner, ref v)) if v.len() == 7
                ));
                // Velocity in Z-up units/second.
                let vels = out.velocities.as_ref().expect("velocities f1");
                assert_eq!(vels.len(), 5);
                assert!(approx3(vels[0], [2.0, -1.0, 0.5], 1e-5));
            }
            2 => {
                // Pentagon n-gon + disjoint triangle, swapped FaceSet materials.
                assert_eq!(out.mesh.positions.len(), 8);
                assert_eq!(out.mesh.face_count(), 2);
                assert_eq!(out.mesh.face_verts(0), Some(&[0, 1, 2, 3, 4][..]));
                assert_eq!(out.mesh.face_verts(1), Some(&[5, 6, 7][..]));
                assert!(approx3(out.mesh.positions[7], [3.5, 1.0, 1.0], 1e-5));
                assert_eq!(out.mesh.material_indices, vec![1, 0]);
                let vels = out.velocities.as_ref().expect("velocities f2");
                assert_eq!(vels.len(), 8);
                assert!(approx3(vels[0], [0.0, 4.0, 1.0], 1e-5));
                let col = out
                    .mesh
                    .colors
                    .iter()
                    .find(|c| c.name == "Col")
                    .expect("Col f2");
                assert!((col.values[0][0] - 0.4).abs() < 1e-5);
            }
            3 => {
                // Single triangle (exercises scalar-like Ogawa arrays).
                assert_eq!(out.mesh.positions.len(), 3);
                assert_eq!(out.mesh.face_count(), 1);
                assert_eq!(out.mesh.face_verts(0), Some(&[0, 1, 2][..]));
                assert_eq!(out.mesh.material_indices, vec![1]);
                let vels = out.velocities.as_ref().expect("velocities f3");
                assert!(approx3(vels[0], [-2.0, 1.0, 3.0], 1e-5));
            }
            4 => {
                // Empty frame (0 verts, 0 faces).
                assert_eq!(out.mesh.positions.len(), 0);
                assert_eq!(out.mesh.face_count(), 0);
                assert!(out.mesh.corner_verts.is_empty());
                assert!(out.mesh.edges.is_empty());
                assert!(out.mesh.material_indices.is_empty());
            }
            _ => unreachable!(),
        }
    }

    // Reversed material slot ordering maps FaceSets by name, not index.
    let rev_mats = vec!["MatB".to_owned(), "MatA".to_owned()];
    let rev_opts = MeshSeqReadOptions {
        material_names: &rev_mats,
        ..MeshSeqReadOptions::default()
    };
    let f1_rev = archive
        .read_mesh(ABC_FRAC, "/Frac/Frac", 1.0 / 24.0, &rev_opts)
        .unwrap();
    assert_eq!(f1_rev.mesh.material_indices, vec![1, 0]);

    // Parent Xform path fallback resolves to /Frac/Frac.
    let via_parent = archive
        .read_mesh(ABC_FRAC, "/Frac", 3.0 / 24.0, &opts)
        .unwrap();
    assert_eq!(via_parent.mesh.positions.len(), 3);

    // Velocity scaling (FRAME unit at 24 fps * velocity_scale 2.0 = 48.0).
    let vel_opts = MeshSeqReadOptions {
        velocity_name: ".velocities",
        velocity_factor: 48.0,
        ..MeshSeqReadOptions::default()
    };
    let f2_vel = archive
        .read_mesh(ABC_FRAC, "/Frac/Frac", 2.0 / 24.0, &vel_opts)
        .unwrap();
    assert!(approx3(
        f2_vel.velocities.unwrap()[0],
        [0.0, 192.0, 48.0],
        1e-4
    ));

    // Unknown velocity_name yields None (matching Blender 5.3).
    let no_vel_opts = MeshSeqReadOptions {
        velocity_name: "nonexistent_vel",
        ..MeshSeqReadOptions::default()
    };
    assert!(
        archive
            .read_mesh(ABC_FRAC, "/Frac/Frac", 2.0 / 24.0, &no_vel_opts)
            .unwrap()
            .velocities
            .is_none()
    );

    // read_flag filtering skips UVs and colors when disabled.
    let filtered = read_alembic_mesh(
        ABC_FRAC,
        "/Frac/Frac",
        1.0 / 24.0,
        &MeshSeqReadOptions {
            read_uv: false,
            read_color: false,
            read_attributes: false,
            ..MeshSeqReadOptions::default()
        },
    )
    .unwrap();
    assert!(filtered.mesh.uv_maps.is_empty());
    assert!(filtered.mesh.uvs.is_empty());
    assert!(filtered.mesh.colors.is_empty());
}

#[test]
fn usda_and_usdc_varying_topology_match_blender_53() {
    let mats = vec!["MatA".to_owned(), "MatB".to_owned()];
    let opts = MeshSeqReadOptions {
        velocity_name: ".velocities",
        velocity_factor: 1.0,
        material_names: &mats,
        ..MeshSeqReadOptions::default()
    };

    for (label, bytes) in [("usda", USDA_FRAC), ("usdc", USDC_FRAC)] {
        let stage = parse_usd_stage(bytes).unwrap_or_else(|e| panic!("{label} parse: {e}"));
        for frame in [1, 2, 3, 4, 2, 1] {
            let out = stage
                .read_mesh("/root/Frac/Frac", f64::from(frame), &opts)
                .unwrap_or_else(|e| panic!("{label} f{frame}: {e}"));
            assert!(out.topology_varying, "{label} should be topology_varying");
            match frame {
                1 => {
                    assert_eq!(out.mesh.positions.len(), 5, "{label} f1 verts");
                    assert_eq!(out.mesh.face_count(), 2, "{label} f1 faces");
                    assert_eq!(out.mesh.face_verts(0), Some(&[0, 1, 2, 3][..]));
                    assert_eq!(out.mesh.face_verts(1), Some(&[3, 2, 4][..]));
                    assert_eq!(out.mesh.material_indices, vec![0, 1], "{label} f1 mats");
                    assert!(out.mesh.uv_map("st").is_some(), "{label} f1 st");
                    assert!(out.mesh.uv_map("UV2").is_some(), "{label} f1 UV2");
                    assert!(
                        out.mesh.colors.iter().any(|c| c.name == "Col"),
                        "{label} f1 Col"
                    );
                    assert!(
                        out.mesh.colors.iter().any(|c| c.name == "CornerCol"),
                        "{label} f1 CornerCol"
                    );
                    let heat = out
                        .generic_attributes
                        .iter()
                        .find(|a| a.name == "heat")
                        .unwrap_or_else(|| panic!("{label} f1 heat"));
                    assert_eq!(
                        heat.values,
                        AttributeValues::Float(vec![10.0, 11.0, 12.0, 13.0, 14.0])
                    );
                    let vels = out
                        .velocities
                        .as_ref()
                        .unwrap_or_else(|| panic!("{label} f1 velocities"));
                    assert!(approx3(vels[0], [2.0, -1.0, 0.5], 1e-5));
                    assert!(out.mesh.custom_normals.is_some(), "{label} f1 normals");
                }
                2 => {
                    assert_eq!(out.mesh.positions.len(), 8, "{label} f2 verts");
                    assert_eq!(out.mesh.face_verts(0), Some(&[0, 1, 2, 3, 4][..]));
                    assert_eq!(out.mesh.face_verts(1), Some(&[5, 6, 7][..]));
                    let vels = out.velocities.as_ref().expect("f2 velocities");
                    assert!(approx3(vels[0], [0.0, 4.0, 1.0], 1e-5));
                }
                3 => {
                    assert_eq!(out.mesh.positions.len(), 3, "{label} f3 verts");
                    assert_eq!(out.mesh.face_count(), 1, "{label} f3 faces");
                    let vels = out.velocities.as_ref().expect("f3 velocities");
                    assert!(approx3(vels[0], [-2.0, 1.0, 3.0], 1e-5));
                }
                4 => {
                    assert_eq!(out.mesh.positions.len(), 0, "{label} f4 empty");
                    assert_eq!(out.mesh.face_count(), 0, "{label} f4 empty faces");
                }
                _ => unreachable!(),
            }
        }

        // Reversed material slots verify GeomSubset name / material:binding lookup.
        let rev_mats = vec!["MatB".to_owned(), "MatA".to_owned()];
        let f1_rev = stage
            .read_mesh(
                "/root/Frac/Frac",
                1.0,
                &MeshSeqReadOptions {
                    material_names: &rev_mats,
                    ..MeshSeqReadOptions::default()
                },
            )
            .unwrap();
        assert_eq!(f1_rev.mesh.material_indices, vec![1, 0], "{label} rev mats");
    }
}

#[test]
fn alembic_and_usdc_creases_match_blender_53_sharpness_mapping() {
    assert!((sharpness_to_crease(0.0) - 0.0).abs() < 1e-6);
    assert!((sharpness_to_crease(2.5) - 0.5).abs() < 1e-6);
    assert!((sharpness_to_crease(5.625) - 0.75).abs() < 1e-6);
    assert!((sharpness_to_crease(10.0) - 1.0).abs() < 1e-6);
    assert!((sharpness_to_crease(f32::INFINITY) - 1.0).abs() < 1e-6);

    let opts = MeshSeqReadOptions::default();
    let abc = read_alembic_mesh(ABC_CREASE, "/Creased/Creased", 1.0 / 24.0, &opts).unwrap();
    let abc_ce = abc
        .generic_attributes
        .iter()
        .find(|a| a.name == "crease_edge")
        .expect("abc crease_edge");
    assert_eq!(abc_ce.domain, MeshDomain::Edge);
    let AttributeValues::Float(mut abc_vals) = abc_ce.values.clone() else {
        panic!("expected float crease_edge");
    };
    abc_vals.sort_by(f32::total_cmp);
    assert_eq!(abc_vals.len(), 4);
    assert!((abc_vals[2] - 0.5).abs() < 1e-5, "{abc_vals:?}");
    assert!((abc_vals[3] - 1.0).abs() < 1e-5, "{abc_vals:?}");

    let stage = parse_usd_stage(USDC_CREASE).unwrap();
    let usd = stage.read_mesh("/root/Creased/Creased", 1.0, &opts).unwrap();
    let usd_ce = usd
        .generic_attributes
        .iter()
        .find(|a| a.name == "crease_edge")
        .expect("usdc crease_edge");
    let AttributeValues::Float(mut usd_vals) = usd_ce.values.clone() else {
        panic!("expected float crease_edge");
    };
    usd_vals.sort_by(f32::total_cmp);
    assert_eq!(usd_vals.len(), 4);
    assert!((usd_vals[2] - 0.5).abs() < 1e-5, "{usd_vals:?}");
    assert!((usd_vals[3] - 1.0).abs() < 1e-5, "{usd_vals:?}");
}

#[test]
fn usda_left_handed_yup_timesampled_geomsubset_and_houdini_v() {
    let src = r#"#usda 1.0
(
    upAxis = "Y"
)
def Mesh "Fluid"
{
    uniform token orientation = "leftHanded"
    int[] faceVertexCounts.timeSamples = {
        1: [3, 3],
        2: [4],
    }
    int[] faceVertexIndices.timeSamples = {
        1: [0, 2, 1, 1, 2, 3],
        2: [0, 3, 2, 1],
    }
    point3f[] points.timeSamples = {
        1: [(0, 0, 0), (1, 0, 0), (0, 2, -1), (1, 2, -1)],
        2: [(0, 0, 0), (2, 0, 0), (2, 0, -2), (0, 0, -2)],
    }
    texCoord2f[] primvars:st.timeSamples = {
        1: [(0, 0), (0, 1), (1, 0), (1, 0), (0, 1), (1, 1)],
        2: [(0, 0), (0, 1), (1, 1), (1, 0)],
    } (
        interpolation = "faceVarying"
    )
    vector3f[] primvars:v.timeSamples = {
        1: [(1, 2, -3), (1, 2, -3), (1, 2, -3), (1, 2, -3)],
        2: [(0, 5, 0), (0, 5, 0), (0, 5, 0), (0, 5, 0)],
    } (
        interpolation = "vertex"
    )
    int[] cornerIndices = [0, 2]
    float[] cornerSharpnesses = [2.5, 10.0]

    def GeomSubset "sub_a"
    {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices.timeSamples = {
            1: [0],
            2: [],
        }
        rel material:binding = </Mats/Water>
    }
    def GeomSubset "sub_b"
    {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices.timeSamples = {
            1: [1],
            2: [0],
        }
        rel material:binding = </Mats/Foam>
    }
}
"#;
    let stage = parse_usd_stage(src.as_bytes()).unwrap();
    let mats = vec!["Water".to_owned(), "Foam".to_owned()];
    let opts = MeshSeqReadOptions {
        velocity_name: "v",
        velocity_factor: 2.0,
        material_names: &mats,
        ..MeshSeqReadOptions::default()
    };
    let f1 = stage.read_mesh("/Fluid", 1.0, &opts).unwrap();
    // leftHanded reverses [0, 2, 1] -> [1, 2, 0] and face-varying UVs identically.
    assert_eq!(f1.mesh.face_verts(0), Some(&[1, 2, 0][..]));
    assert!(approx2(f1.mesh.uvs[0], [1.0, 0.0], 1e-5));
    assert!(approx2(f1.mesh.uvs[1], [0.0, 1.0], 1e-5));
    assert!(approx2(f1.mesh.uvs[2], [0.0, 0.0], 1e-5));
    // Y-up (0, 2, -1) -> Z-up (0, 1, 2).
    assert!(approx3(f1.mesh.positions[2], [0.0, 1.0, 2.0], 1e-5));
    // Y-up velocity (1, 2, -3) * 2 -> Z-up (2, 6, 4).
    assert!(approx3(f1.velocities.unwrap()[0], [2.0, 6.0, 4.0], 1e-5));
    assert_eq!(f1.mesh.material_indices, vec![0, 1]);
    // Corner sharpness -> crease_vert.
    let cv = f1
        .generic_attributes
        .iter()
        .find(|a| a.name == "crease_vert")
        .expect("crease_vert");
    assert_eq!(
        cv.values,
        AttributeValues::Float(vec![0.5, 0.0, 1.0, 0.0])
    );

    let f2 = stage.read_mesh("/Fluid", 2.0, &opts).unwrap();
    assert_eq!(f2.mesh.face_verts(0), Some(&[1, 2, 3, 0][..]));
    assert_eq!(f2.mesh.material_indices, vec![1]);
    assert!(approx3(f2.velocities.unwrap()[0], [0.0, 0.0, 10.0], 1e-5));
}
#[test]
#[ignore = "manual release benchmark; set BA_CACHE_BENCH_DIR"]
fn bench_fixed_vs_varying_topology_latency() {
    use ba_blend::mesh::{
        cache::{alembic_positions, read_file_bounded},
        usd::read_usd_mesh,
    };
    use std::path::PathBuf;
    use std::time::Instant;

    let dir = PathBuf::from(
        std::env::var("BA_CACHE_BENCH_DIR").unwrap_or_else(|_| "/tmp/ba_cache_bench".to_owned()),
    );
    let opts = MeshSeqReadOptions::default();
    let iters = 10usize;
    let frames = 10usize;

    // 1. Fixed-topology 10k Alembic (old uncached vs new cached fast path).
    let fixed_abc_path = dir.join("fixed_10k.abc");
    let t0 = Instant::now();
    for _ in 0..iters {
        for f in 1..=frames {
            let d = read_file_bounded(&fixed_abc_path).unwrap();
            let p = alembic_positions(&d, "/Grid/Grid", f as f64 / 24.0, false).unwrap();
            std::hint::black_box(p.len());
        }
    }
    let fixed_abc_uncached = t0.elapsed().as_secs_f64() * 1000.0 / (iters * frames) as f64;

    let fixed_abc_bytes = read_file_bounded(&fixed_abc_path).unwrap();
    let fixed_abc = AlembicArchive::parse(&fixed_abc_bytes).unwrap();
    // Warm handle cache once.
    let _ = fixed_abc.positions_at(&fixed_abc_bytes, "/Grid/Grid", 1.0 / 24.0, false);
    let t0 = Instant::now();
    for _ in 0..iters {
        for f in 1..=frames {
            let p = fixed_abc
                .positions_at(&fixed_abc_bytes, "/Grid/Grid", f as f64 / 24.0, false)
                .unwrap();
            std::hint::black_box(p.len());
        }
    }
    let fixed_abc_cached = t0.elapsed().as_secs_f64() * 1000.0 / (iters * frames) as f64;

    // 2. Varying-topology ~10k Alembic (6.4k..13.5k verts, with velocities).
    let var_abc_path = dir.join("varying_10k.abc");
    let t0 = Instant::now();
    for _ in 0..iters {
        for f in 1..=frames {
            let d = read_file_bounded(&var_abc_path).unwrap();
            let m = read_alembic_mesh(&d, "/Fluid/Fluid", f as f64 / 24.0, &opts).unwrap();
            std::hint::black_box(m.mesh.positions.len());
        }
    }
    let var_abc_uncached = t0.elapsed().as_secs_f64() * 1000.0 / (iters * frames) as f64;

    let var_abc_bytes = read_file_bounded(&var_abc_path).unwrap();
    let var_abc = AlembicArchive::parse(&var_abc_bytes).unwrap();
    let _ = var_abc.read_mesh(&var_abc_bytes, "/Fluid/Fluid", 1.0 / 24.0, &opts);
    let t0 = Instant::now();
    for _ in 0..iters {
        for f in 1..=frames {
            let m = var_abc
                .read_mesh(&var_abc_bytes, "/Fluid/Fluid", f as f64 / 24.0, &opts)
                .unwrap();
            std::hint::black_box(m.mesh.positions.len());
        }
    }
    let var_abc_cached = t0.elapsed().as_secs_f64() * 1000.0 / (iters * frames) as f64;

    // 3. Fixed & varying USDC and varying USDA (old uncached vs new cached UsdStage).
    let bench_usd = |name: &str, path_in: &str, loops: usize| -> (f64, f64) {
        let p = dir.join(name);
        let t0 = Instant::now();
        for _ in 0..loops {
            for f in 1..=frames {
                let d = read_file_bounded(&p).unwrap();
                let m = read_usd_mesh(&d, path_in, f as f64, false, 1.0).unwrap();
                std::hint::black_box(m.mesh.positions.len());
            }
        }
        let uncached = t0.elapsed().as_secs_f64() * 1000.0 / (loops * frames) as f64;

        let d = read_file_bounded(&p).unwrap();
        let stage = parse_usd_stage(&d).unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            for f in 1..=frames {
                let m = stage.read_mesh(path_in, f as f64, &opts).unwrap();
                std::hint::black_box(m.mesh.positions.len());
            }
        }
        let cached = t0.elapsed().as_secs_f64() * 1000.0 / (iters * frames) as f64;
        (uncached, cached)
    };

    let (fixed_usdc_u, fixed_usdc_c) = bench_usd("fixed_10k.usdc", "/root/Grid/Grid", 3);
    let (var_usdc_u, var_usdc_c) = bench_usd("varying_10k.usdc", "/root/Fluid/Fluid", 3);
    let (var_usda_u, var_usda_c) = bench_usd("varying_10k.usda", "/root/Fluid/Fluid", 1);

    println!("BENCH fixed_10k.abc   : uncached={fixed_abc_uncached:.3} ms/f  cached={fixed_abc_cached:.3} ms/f  speedup={:.2}x", fixed_abc_uncached / fixed_abc_cached);
    println!("BENCH varying_10k.abc : uncached={var_abc_uncached:.3} ms/f  cached={var_abc_cached:.3} ms/f  speedup={:.2}x", var_abc_uncached / var_abc_cached);
    println!("BENCH fixed_10k.usdc  : uncached={fixed_usdc_u:.3} ms/f  cached={fixed_usdc_c:.3} ms/f  speedup={:.2}x", fixed_usdc_u / fixed_usdc_c);
    println!("BENCH varying_10k.usdc: uncached={var_usdc_u:.3} ms/f  cached={var_usdc_c:.3} ms/f  speedup={:.2}x", var_usdc_u / var_usdc_c);
    println!("BENCH varying_10k.usda: uncached={var_usda_u:.3} ms/f  cached={var_usda_c:.3} ms/f  speedup={:.2}x", var_usda_u / var_usda_c);
}