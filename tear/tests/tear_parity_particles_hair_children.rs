//! Track 5 — Blender 5.3 legacy particle hair children & animated emitter particles parity.
//!
//! Covers:
//! - Legacy Simple (`childtype = 1`) and Interpolated (`childtype = 2`) hair children
//!   (`ren_child_nbr`, `clumpfac`, `rough1`/`rough2`/`rough_end`, `kink` curl/wave/braid/spiral,
//!   `parting_fac`, vertex-group density/length, animated emitter tracking)
//! - Animated emitter particles (`PART_EMITTER = 0`): lifetime birth/death filtering across frames,
//!   `Object` (`ren_as = 7`), `Collection` (`ren_as = 8`), and `Path` (`ren_as = 6`) render modes.

#[path = "support/blend53.rs"]
mod blend53;

use ba_core::dom::{Kind, NativeEngine};
use blend53::{BlendPatch, cube_mesh, plane_mesh, snapshot_assets_with_prefix};

const PART_EMITTER: i64 = 0;
const PART_HAIR: i64 = 2;
const PART_CHILD_SIMPLE: i64 = 1;
const PART_CHILD_FACES: i64 = 2; // Interpolated
const PART_DRAW_PATH: i64 = 6;
const PART_DRAW_OB: i64 = 7;
const PART_DRAW_GR: i64 = 8;
const PARS_ALIVE: i64 = 3;

#[derive(Clone, Copy)]
struct HairChildCfg {
    childtype: i64,
    ren_child_nbr: i64,
    clumpfac: f32,
    rough1: f32,
    kink: i64, // 0=none, 1=curl, 2=radial, 3=wave, 4=braid, 5=spiral
    kink_amp: f32,
    parting_fac: f32,
    use_vgroup_density: bool,
    animate_emitter: bool,
}

fn build_hair_particle_scene(cfg: HairChildCfg) -> Vec<u8> {
    let mut engine = NativeEngine::new().unwrap();
    let mat = engine.create(Kind::Material, "HairMat").unwrap();
    let mesh = engine.create(Kind::Mesh, "Scalp").unwrap();
    engine.mesh_replace(mesh, &plane_mesh(1.0)).unwrap();
    engine.append_material(mesh, mat).unwrap();
    let obj = engine.create_object("Scalp", Some(mesh)).unwrap();
    if cfg.use_vgroup_density {
        engine.vertex_group_new(obj, "Density").unwrap();
        // Zero density on all 4 vertices: must suppress all hair children.
        engine
            .vertex_group_assign(obj, "Density", &[0, 1, 2, 3], &[0.0, 0.0, 0.0, 0.0], 0)
            .unwrap();
    }
    if cfg.animate_emitter {
        engine.set_vec(obj, "location", &[0.0, 0.0, 0.0]).unwrap();
        engine.keyframe_insert(obj, "location", -1, Some(1.0)).unwrap();
        engine.set_vec(obj, "location", &[5.0, 0.0, 0.0]).unwrap();
        engine.keyframe_insert(obj, "location", -1, Some(10.0)).unwrap();
    }
    let md = engine
        .create_modifier(obj, "PARTICLE_SYSTEM", "HairSys")
        .unwrap();
    engine.flush_deferred().unwrap();

    let ob_old = obj.old();
    let md_old = md.old();
    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let (_, pa_old) = patch.add_id(*b"PA\0\0", "ParticleSettings", "HairSettings");
    patch.set_i64(pa_old, 0, "ParticleSettings", "type", PART_HAIR);
    patch.set_i64(pa_old, 0, "ParticleSettings", "from", 1); // PART_FROM_FACE
    patch.set_i64(pa_old, 0, "ParticleSettings", "ren_as", PART_DRAW_PATH);
    patch.set_i64(pa_old, 0, "ParticleSettings", "draw_as", PART_DRAW_PATH);
    patch.set_i64(pa_old, 0, "ParticleSettings", "totpart", 2);
    patch.set_i64(pa_old, 0, "ParticleSettings", "omat", 1);
    patch.set_i64(pa_old, 0, "ParticleSettings", "hair_step", 3);
    patch.set_i64(pa_old, 0, "ParticleSettings", "ren_step", 2);
    patch.set_i64(pa_old, 0, "ParticleSettings", "childtype", cfg.childtype);
    patch.set_i64(pa_old, 0, "ParticleSettings", "child_nbr", cfg.ren_child_nbr);
    patch.set_i64(pa_old, 0, "ParticleSettings", "ren_child_nbr", cfg.ren_child_nbr);
    patch.set_f32(pa_old, 0, "ParticleSettings", "childrad", 0.2);
    patch.set_f32(pa_old, 0, "ParticleSettings", "childsize", 1.0);
    patch.set_f32(pa_old, 0, "ParticleSettings", "clumpfac", cfg.clumpfac);
    patch.set_f32(pa_old, 0, "ParticleSettings", "rough1", cfg.rough1);
    patch.set_f32(pa_old, 0, "ParticleSettings", "rough1_size", 1.0);
    patch.set_i64(pa_old, 0, "ParticleSettings", "kink", cfg.kink);
    patch.set_f32(pa_old, 0, "ParticleSettings", "kink_amp", cfg.kink_amp);
    patch.set_f32(pa_old, 0, "ParticleSettings", "kink_freq", 2.0);
    patch.set_f32(pa_old, 0, "ParticleSettings", "parting_fac", cfg.parting_fac);
    patch.set_f32(pa_old, 0, "ParticleSettings", "parting_min", 0.2);
    patch.set_f32(pa_old, 0, "ParticleSettings", "parting_max", 0.8);
    patch.set_f32(pa_old, 0, "ParticleSettings", "rad_root", 0.02);
    patch.set_f32(pa_old, 0, "ParticleSettings", "rad_tip", 0.002);
    patch.set_f32(pa_old, 0, "ParticleSettings", "rad_scale", 1.0);
    patch.set_f32(pa_old, 0, "ParticleSettings", "path_end", 1.0);

    let psys = patch.add_data_struct(ob_old, "ParticleSystem", 1);
    patch.set_str(psys, 0, "ParticleSystem", "name", "HairSys");
    patch.set_u64(psys, 0, "ParticleSystem", "part", pa_old);
    patch.set_i64(psys, 0, "ParticleSystem", "totpart", 2);
    patch.set_i64(psys, 0, "ParticleSystem", "seed", 7);
    patch.set_i64(psys, 0, "ParticleSystem", "child_seed", 13);
    patch.set_i64(psys, 0, "ParticleSystem", "flag", 1 << 1); // PSYS_GLOBAL_HAIR
    if cfg.use_vgroup_density {
        let mut vg = [0i16; 13];
        vg[0] = 1; // PSYS_VG_DENSITY = 0 (1-based index)
        patch.set_i16s(psys, 0, "ParticleSystem", "vgroup", &vg);
    }

    let pdata = patch.add_data_struct(ob_old, "ParticleData", 2);
    for (i, x) in [-0.3_f32, 0.3_f32].into_iter().enumerate() {
        let hk = patch.add_data_struct(ob_old, "HairKey", 4);
        for k in 0..4 {
            let t = k as f32 / 3.0;
            patch.set_f32s(hk, k, "HairKey", "co", &[x, 0.0, t]);
            patch.set_f32(hk, k, "HairKey", "time", t);
            patch.set_f32(hk, k, "HairKey", "weight", 1.0);
        }
        patch.set_u64(pdata, i, "ParticleData", "hair", hk);
        patch.set_i64(pdata, i, "ParticleData", "totkey", 4);
        patch.set_i64(pdata, i, "ParticleData", "alive", PARS_ALIVE);
        patch.set_f32(pdata, i, "ParticleData", "size", 1.0);
        patch.set_f32(pdata, i, "ParticleData", "lifetime", 250.0);
        patch.set_f32s(pdata, i, "ParticleData", "fuv", &[0.25, 0.25, 0.25, 0.25]);
    }
    patch.set_u64(psys, 0, "ParticleSystem", "particles", pdata);
    patch.set_u64(ob_old, 0, "Object", "particlesystem.first", psys);
    patch.set_u64(ob_old, 0, "Object", "particlesystem.last", psys);
    patch.set_u64(md_old, 0, "ParticleSystemModifierData", "psys", psys);
    patch.finish()
}

fn total_hair_asset_bytes(engine: &NativeEngine) -> usize {
    let snap = engine.snapshot();
    snapshot_assets_with_prefix(&snap, b"BAHAIR")
        .iter()
        .map(|b| b.len())
        .sum()
}

#[test]
#[ignore = "parity-target:particles-hair-children"]
fn particles_hair_simple_and_interpolated_children_synthesized() {
    let base = HairChildCfg {
        childtype: 0,
        ren_child_nbr: 0,
        clumpfac: 0.0,
        rough1: 0.0,
        kink: 0,
        kink_amp: 0.0,
        parting_fac: 0.0,
        use_vgroup_density: false,
        animate_emitter: false,
    };
    let eng_none = NativeEngine::from_bytes(&build_hair_particle_scene(base)).unwrap();
    let none_bytes = total_hair_asset_bytes(&eng_none);

    for (label, ct) in [("Simple", PART_CHILD_SIMPLE), ("Interpolated", PART_CHILD_FACES)] {
        let mut cfg = base;
        cfg.childtype = ct;
        cfg.ren_child_nbr = 10; // 2 parents * 10 = 20 child strands
        let eng = NativeEngine::from_bytes(&build_hair_particle_scene(cfg)).unwrap();
        let child_bytes = total_hair_asset_bytes(&eng);
        assert!(
            child_bytes > none_bytes * 5 && child_bytes > 0,
            "{label} hair children (ren_child_nbr=10) must synthesize ~20 strands \
             (none_bytes={none_bytes}, child_bytes={child_bytes})"
        );
    }
}

#[test]
#[ignore = "parity-target:particles-hair-children"]
fn particles_hair_children_clump_roughness_kink_and_parting_affect_strands() {
    let base = HairChildCfg {
        childtype: PART_CHILD_SIMPLE,
        ren_child_nbr: 8,
        clumpfac: 0.0,
        rough1: 0.0,
        kink: 0,
        kink_amp: 0.0,
        parting_fac: 0.0,
        use_vgroup_density: false,
        animate_emitter: false,
    };
    let snap_bytes = |cfg: HairChildCfg| -> Vec<Vec<u8>> {
        let eng = NativeEngine::from_bytes(&build_hair_particle_scene(cfg)).unwrap();
        let snap = eng.snapshot();
        snapshot_assets_with_prefix(&snap, b"BAHAIR")
            .into_iter()
            .map(<[u8]>::to_vec)
            .collect()
    };
    let plain = snap_bytes(base);
    assert!(!plain.is_empty(), "simple hair children must emit BAHAIR asset");

    let mut clumped = base;
    clumped.clumpfac = 0.85;
    assert_ne!(snap_bytes(clumped), plain, "clumpfac must modify child strands");

    let mut rough = base;
    rough.rough1 = 0.4;
    assert_ne!(snap_bytes(rough), plain, "rough1 must modify child strands");

    for (name, kink) in [("curl", 1), ("wave", 3), ("braid", 4), ("spiral", 5)] {
        let mut k = base;
        k.kink = kink;
        k.kink_amp = 0.25;
        assert_ne!(snap_bytes(k), plain, "kink={name} must modify child strands");
    }

    let mut parted = base;
    parted.childtype = PART_CHILD_FACES;
    parted.parting_fac = 0.9;
    let mut interp_plain = base;
    interp_plain.childtype = PART_CHILD_FACES;
    assert_ne!(
        snap_bytes(parted),
        snap_bytes(interp_plain),
        "parting_fac must modify interpolated child strands"
    );
}

#[test]
#[ignore = "parity-target:particles-hair-children"]
fn particles_hair_children_vertex_group_density_zero_suppresses_children() {
    let cfg = HairChildCfg {
        childtype: PART_CHILD_FACES,
        ren_child_nbr: 10,
        clumpfac: 0.0,
        rough1: 0.0,
        kink: 0,
        kink_amp: 0.0,
        parting_fac: 0.0,
        use_vgroup_density: true,
        animate_emitter: false,
    };
    let mut full = cfg;
    full.use_vgroup_density = false;
    let eng_full = NativeEngine::from_bytes(&build_hair_particle_scene(full)).unwrap();
    let eng_zero = NativeEngine::from_bytes(&build_hair_particle_scene(cfg)).unwrap();
    let full_b = total_hair_asset_bytes(&eng_full);
    let zero_b = total_hair_asset_bytes(&eng_zero);
    assert!(
        full_b > 0 && zero_b < full_b,
        "zero-weight density vertex group must suppress hair children (full={full_b}, zero={zero_b})"
    );
}

fn build_emitter_scene(ren_as: i64) -> Vec<u8> {
    let mut engine = NativeEngine::new().unwrap();
    let scene = engine.active_scene().unwrap();
    let master = engine.ptr(scene, "master_collection").unwrap().unwrap();

    let proto_mesh = engine.create(Kind::Mesh, "ProtoMesh").unwrap();
    engine.mesh_replace(proto_mesh, &cube_mesh(0.1)).unwrap();
    let proto = engine.create_object("Proto", Some(proto_mesh)).unwrap();
    let col = engine.create(Kind::Collection, "Protos").unwrap();
    engine.link_child(master, col).unwrap();
    engine.link_object(col, proto).unwrap();

    let em_mesh = engine.create(Kind::Mesh, "EmitterMesh").unwrap();
    engine.mesh_replace(em_mesh, &plane_mesh(1.0)).unwrap();
    let emitter = engine.create_object("Emitter", Some(em_mesh)).unwrap();
    let md = engine
        .create_modifier(emitter, "PARTICLE_SYSTEM", "EmitSys")
        .unwrap();
    engine.flush_deferred().unwrap();

    let mut patch = BlendPatch::from_bytes(engine.exact_save());
    let (_, pa_old) = patch.add_id(*b"PA\0\0", "ParticleSettings", "EmitSettings");
    patch.set_i64(pa_old, 0, "ParticleSettings", "type", PART_EMITTER);
    patch.set_i64(pa_old, 0, "ParticleSettings", "ren_as", ren_as);
    patch.set_i64(pa_old, 0, "ParticleSettings", "totpart", 3);
    patch.set_f32(pa_old, 0, "ParticleSettings", "size", 1.0);
    patch.set_f32(pa_old, 0, "ParticleSettings", "sta", 1.0);
    patch.set_f32(pa_old, 0, "ParticleSettings", "end", 15.0);
    patch.set_f32(pa_old, 0, "ParticleSettings", "lifetime", 5.0);
    if ren_as == PART_DRAW_OB {
        patch.set_u64(pa_old, 0, "ParticleSettings", "dup_ob", proto.old());
    } else if ren_as == PART_DRAW_GR {
        patch.set_u64(pa_old, 0, "ParticleSettings", "dup_group", col.old());
    }

    let psys = patch.add_data_struct(emitter.old(), "ParticleSystem", 1);
    patch.set_str(psys, 0, "ParticleSystem", "name", "EmitSys");
    patch.set_u64(psys, 0, "ParticleSystem", "part", pa_old);
    patch.set_i64(psys, 0, "ParticleSystem", "totpart", 3);

    // 3 particles with staggered lifetimes: [1, 6), [5, 10), [12, 17).
    let pdata = patch.add_data_struct(emitter.old(), "ParticleData", 3);
    for (i, (birth, die, x)) in [(1.0_f32, 6.0, 2.0), (5.0, 10.0, 4.0), (12.0, 17.0, 6.0)]
        .into_iter()
        .enumerate()
    {
        patch.set_f32s(pdata, i, "ParticleData", "state.co", &[x, 0.0, 1.0]);
        patch.set_f32s(pdata, i, "ParticleData", "state.rot", &[1.0, 0.0, 0.0, 0.0]);
        patch.set_f32(pdata, i, "ParticleData", "time", birth);
        patch.set_f32(pdata, i, "ParticleData", "lifetime", die - birth);
        patch.set_f32(pdata, i, "ParticleData", "dietime", die);
        patch.set_f32(pdata, i, "ParticleData", "size", 1.0);
        patch.set_i64(pdata, i, "ParticleData", "alive", PARS_ALIVE);
    }
    patch.set_u64(psys, 0, "ParticleSystem", "particles", pdata);
    patch.set_u64(emitter.old(), 0, "Object", "particlesystem.first", psys);
    patch.set_u64(emitter.old(), 0, "Object", "particlesystem.last", psys);
    patch.set_u64(md.old(), 0, "ParticleSystemModifierData", "psys", psys);
    patch.finish()
}

#[test]
#[ignore = "parity-target:particles-hair-children"]
fn particles_emitter_lifetime_birth_death_object_and_collection_modes() {
    for (label, ren_as) in [("Object", PART_DRAW_OB), ("Collection", PART_DRAW_GR)] {
        let mut engine = NativeEngine::from_bytes(&build_emitter_scene(ren_as)).unwrap();
        let count_at = |eng: &mut NativeEngine, frame: i32| -> usize {
            eng.frame_set(frame).unwrap();
            // Subtract the 2 authored objects (Proto + Emitter).
            eng.evaluated_meshes().unwrap().len().saturating_sub(2)
        };
        assert_eq!(count_at(&mut engine, 2), 1, "{label}: frame 2 must have 1 alive particle");
        assert_eq!(count_at(&mut engine, 5), 2, "{label}: frame 5 must have 2 alive particles");
        assert_eq!(count_at(&mut engine, 11), 0, "{label}: frame 11 must have 0 alive particles");
        assert_eq!(count_at(&mut engine, 14), 1, "{label}: frame 14 must have 1 alive particle");
        assert_eq!(count_at(&mut engine, 20), 0, "{label}: frame 20 must have 0 alive particles");
    }
}
