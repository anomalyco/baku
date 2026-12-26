//! Pure-Blood scene and workload generators for `ba-chaos`.
//!
//! Every built-in workload is deterministic and authored in Blood so `ba-chaos`
//! exercises the exact same `ba run` / `program.run` path as production hosts.

use std::fmt::Write as _;
use std::path::Path;

fn blood_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Minimal deterministic animated Cycles scene replacing the legacy JS
/// `synthetic` workload.
pub fn synthetic_blood(frames: u32) -> String {
    let end = frames.max(2);
    format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, {end}i32)?
    s.sky(0.05, 0.06, 0.09)?
    let _ = s.light(baku.point(800.0, 0.25).at(3.0, -2.0, 4.0))?
    let floor_mat = s.material("Floor", baku.pbr(0.32, 0.33, 0.36, 0.0, 0.7))?
    let box_mat = s.material("HeroMat", baku.pbr(0.78, 0.24, 0.14, 0.1, 0.38))?
    let _ = s.plane("Floor", 10.0, 10.0)?.at(0.0, 0.0, -0.7)?.mat(floor_mat)?
    let hero = s.box("Cube", 1.4, 1.4, 1.4)?.at(-0.8, 0.0, 0.0)?.mat(box_mat)?
    let _ = hero.key_loc(1u32, -0.8, 0.0, 0.0)?
    let _ = hero.key_loc({end}u32, 0.8, 0.0, 0.0)?
    let _ = hero.key_rot(1u32, 0.0, 0.0, 0.0)?
    let _ = hero.key_rot({end}u32, 0.0, 0.0, 1.2)?
    let cam_cfg = baku.camera(35.0).at(4.0, -4.0, 3.0).look_at(0.0, 0.0, 0.0)
    let _ = s.add_camera("Camera", cam_cfg)?
    s.shot(baku.Shot {{
        frame: 1u32,
        name: "Main",
        camera: cam_cfg,
    }})?
    s.frame(1u32)?
}}
"#
    )
}

/// Multi-texture packed `.blend` builder used by `swarm_cloud` (G1–G5).
pub fn textured_blood(frames: u32, textures: &[String], save_blend: &Path) -> String {
    let end = frames.max(2);
    let save_lit = blood_str(&save_blend.to_string_lossy());
    let mut out = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, {end}i32)?
    s.sky(0.06, 0.07, 0.10)?
    let _ = s.light(baku.point(1100.0, 0.3).at(4.0, -3.0, 5.0))?
    let _ = s.light(baku.point(450.0, 0.3).at(-4.0, -2.0, 3.0))?
    let cam_cfg = baku.camera(35.0).at(5.5, -5.5, 4.0).look_at(0.0, 0.0, 0.0)
    let _ = s.add_camera("Cam", cam_cfg)?
    s.shot(baku.Shot {{
        frame: 1u32,
        name: "Main",
        camera: cam_cfg,
    }})?
"#
    );
    let denom = textures.len().max(1) as f64;
    for (i, tex) in textures.iter().enumerate() {
        let angle = (i as f64 / denom) * std::f64::consts::TAU;
        let radius = 1.6_f64;
        let x = angle.cos() * radius;
        let y = angle.sin() * radius;
        let z = 0.2_f64 * (i % 3) as f64;
        let z0 = z - 0.35;
        let z1 = z + 0.35;
        let tex_lit = blood_str(tex);
        let _ = writeln!(
            out,
            r#"    let m{i} = s.material("TexMat_{i}", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.35))?.albedo_map({tex_lit})?
    let o{i} = s.box("TexBox_{i}", 0.95, 0.95, 0.95)?.at({x:.4}, {y:.4}, {z0:.4})?.mat(m{i})?
    let _ = o{i}.key_loc(1u32, {x:.4}, {y:.4}, {z0:.4})?
    let _ = o{i}.key_loc({end}u32, {x:.4}, {y:.4}, {z1:.4})?"#
        );
    }
    let _ = writeln!(
        out,
        r#"    s.frame(1u32)?
    s.save_blend_ex({save_lit}, baku.SaveBlendOptions {{
        relative_remap: true,
        autopack: true,
        compress: false,
        copy: false,
    }})?
}}"#
    );
    out
}

/// Multi-frame animated `.blood` program rendering scene-linear `beauty` EXRs
/// via `s.render_exr`, plus a mid-run resolution-switched EXR and an optional
/// multi-AOV (`beauty,depth,normal`) EXR on the same warm session.
#[allow(clippy::too_many_arguments)]
pub fn warm_exr_blood(
    frame_start: u32,
    frame_end: u32,
    total_frames: u32,
    width: u32,
    height: u32,
    switch_width: u32,
    switch_height: u32,
    samples: u32,
    device: &str,
    switch_path: &str,
    multi_path: Option<&str>,
) -> String {
    let dev_lit = blood_str(device);
    let sw_lit = blood_str(switch_path);
    let denom = total_frames.saturating_sub(1).max(1) as f64;
    let mut out = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let base_film = baku.Film {{ width: {width}u32, height: {height}u32, samples: {samples}u32, device: {dev_lit} }}
    let hi_film = baku.Film {{ width: {switch_width}u32, height: {switch_height}u32, samples: {samples}u32, device: {dev_lit} }}
    s.sky(0.03, 0.04, 0.07)?
    let _ = s.light(baku.area(160.0, 2.0).at(0.0, -3.2, 2.8).look_at(0.0, 0.0, 0.0))?
    let left_mat = s.material("LeftEmit", baku.pbr(0.05, 0.05, 0.05, 0.0, 0.5).emit(1.0, 0.12, 0.03, 4.5))?
    let right_mat = s.material("RightEmit", baku.pbr(0.05, 0.05, 0.05, 0.0, 0.5).emit(0.06, 0.95, 0.15, 4.0))?
    let left = s.box("LeftBox", 1.1, 0.8, 1.0)?.at(-1.1, 0.0, 0.4)?.mat(left_mat)?
    let right = s.box("RightBox", 1.1, 0.8, 1.0)?.at(1.1, 0.0, -0.4)?.mat(right_mat)?
    let opts = baku.ExrOptions {{ passes: "beauty", denoise: false, transparent_film: false }}
"#
    );
    for frame in frame_start..=frame_end {
        let t = (frame.saturating_sub(1) as f64) / denom;
        let lx = -1.3 + 2.2 * t;
        let lz = 0.5 - 0.9 * t;
        let rx = 1.2 - 1.8 * t;
        let rz = -0.4 + 1.0 * t;
        let cx = -1.6 + 3.2 * t;
        let cz = 0.4 + 1.1 * t;
        let er = 1.0 - 0.85 * t;
        let eg = 0.12 + 0.55 * t;
        let eb = 0.05 + 0.90 * t;
        let _ = writeln!(
            out,
            r#"    let _ = left.at({lx:.4}, 0.0, {lz:.4})?
    let _ = right.at({rx:.4}, 0.2, {rz:.4})?
    let _ = left_mat.update(baku.pbr(0.05, 0.05, 0.05, 0.0, 0.5).emit({er:.4}, {eg:.4}, {eb:.4}, 5.0))?
    s.shot(baku.Shot {{
        frame: {frame}u32,
        name: "F{frame}",
        camera: baku.camera(35.0).at({cx:.4}, -5.0, {cz:.4}).look_at(0.0, 0.0, 0.0),
    }})?
    s.render_exr(base_film, {frame}u32, opts, "exr/frame_{frame:04}.exr")?"#
        );
        if frame == frame_start {
            let _ = writeln!(
                out,
                r#"    s.render_exr(hi_film, {frame}u32, opts, {sw_lit})?"#
            );
            if let Some(multi) = multi_path {
                let multi_lit = blood_str(multi);
                let _ = writeln!(
                    out,
                    r#"    s.render_exr(base_film, {frame}u32, baku.ExrOptions {{ passes: "beauty,depth,normal", denoise: false, transparent_film: false }}, {multi_lit})?"#
                );
            }
        }
    }
    out.push_str("}\n");
    out
}

/// Animated high-contrast scene for `H2` (`preview_bku1_chaos`). When
/// `emit_film_renders` is true, it also exercises Blood `Film.engine`
/// (`WORKBENCH` and `WIREFRAME`) for both `s.render` (PNG) and `s.render_exr`
/// (scene-linear `beauty.{R,G,B,A}` EXR).
pub fn preview_scene_blood(
    frames: u32,
    width: u32,
    height: u32,
    emit_film_renders: bool,
) -> String {
    let end = frames.max(2);
    let mut out = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, {end}i32)?
    s.sky(0.08, 0.11, 0.16)?
    let _ = s.light(baku.area(220.0, 2.2).at(2.5, -3.5, 4.0).look_at(0.0, 0.0, 0.4))?
    let floor_mat = s.material("Floor", baku.pbr(0.28, 0.30, 0.34, 0.0, 0.75))?
    let red_mat = s.material("Red", baku.pbr(0.85, 0.18, 0.12, 0.1, 0.35))?
    let blue_mat = s.material("Blue", baku.pbr(0.14, 0.42, 0.88, 0.25, 0.28))?
    let gold_mat = s.material("Gold", baku.pbr(0.90, 0.68, 0.18, 0.7, 0.22))?
    let _ = s.plane("Floor", 10.0, 10.0)?.at(0.0, 0.0, 0.0)?.mat(floor_mat)?
    let box_a = s.box("BoxA", 1.1, 1.1, 1.1)?.at(-1.0, 0.0, 0.55)?.mat(red_mat)?
    let _ = box_a.key_loc(1u32, -1.0, 0.0, 0.55)?
    let _ = box_a.key_loc({end}u32, 0.2, 0.0, 0.85)?
    let _ = box_a.key_rot(1u32, 0.0, 0.0, 0.1)?
    let _ = box_a.key_rot({end}u32, 0.3, 0.2, 1.4)?
    let orb = s.sphere("Orb", 0.65, 24u32)?.at(1.1, 0.2, 0.65)?.mat(blue_mat)?
    let _ = orb.key_loc(1u32, 1.1, 0.2, 0.65)?
    let _ = orb.key_loc({end}u32, 0.9, -0.3, 1.15)?
    let _ = s.box("Pillar", 0.5, 0.5, 1.8)?.at(0.0, 1.2, 0.9)?.mat(gold_mat)?
    let cam_cfg = baku.camera(38.0).at(0.2, -5.2, 2.2).look_at(0.0, 0.0, 0.65)
    let _ = s.add_camera("Camera", cam_cfg)?
    s.shot(baku.Shot {{
        frame: 1u32,
        name: "Preview",
        camera: cam_cfg,
    }})?
    s.frame(1u32)?
"#
    );
    if emit_film_renders {
        let _ = writeln!(
            out,
            r#"    let wb = baku.Film {{ width: {width}u32, height: {height}u32, samples: 1u32, device: "AUTO", engine: "WORKBENCH" }}
    let wf = baku.Film {{ width: {width}u32, height: {height}u32, samples: 1u32, device: "AUTO", engine: "WIREFRAME" }}
    let exr_opts = baku.ExrOptions {{ passes: "beauty", denoise: false, transparent_film: false }}
    s.render(wb, "film_wb.png", 1u32)?
    s.render(wf, "film_wf.png", 1u32)?
    s.render_exr(wb, 1u32, exr_opts, "film_wb.exr")?
    s.render_exr(wf, 1u32, exr_opts, "film_wf.exr")?"#
        );
    }
    out.push_str("}\n");
    out
}

/// Deterministic animated physics workload combining:
/// 1. `ba-links` (`baku.Links`): a 6-node pinned elastic rod/chain coupled to a
///    6-DOF rigid-body pendulum bob swinging under gravity + wind against a
///    one-sided triangle-mesh ramp/floor collider, baked into per-frame
///    `key_loc` keyframes so local, LAN, and cloud farm workers render the
///    exact same `.blend` deterministically.
/// 2. `SoftSolver` (`Obj.soft_body`): a closed tetrahedral-cage soft-body
///    sphere (GPU when available, deterministic CPU XPBD fallback otherwise).
/// 3. `ba-cloth-gpu` (`Obj.cloth`, when `include_gpu_cloth` is true): a pinned
///    draping cloth banner colliding with the floor/pedestal.
///
/// When `save_blend` is provided, saves the `.blend` after baking `ba-links`
/// keyframes (and before/independent of transient overlay renders). When
/// `verify_prefix` is provided, renders Workbench snapshots at frame 1 and the
/// final frame so callers can assert `SoftSolver` / cloth deformation and
/// determinism directly.
pub fn physics_blood(
    frames: u32,
    include_softbody: bool,
    include_gpu_cloth: bool,
    save_blend: Option<&Path>,
    verify_prefix: Option<&str>,
) -> String {
    let end = frames.max(2);
    let sim_frames = end + 1;
    let mut out = format!(
        r#"use baku

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(1i32, {end}i32)?
    s.sky(0.07, 0.09, 0.13)?
    let _ = s.light(baku.area(260.0, 2.4).at(2.4, -3.6, 4.2).look_at(0.0, 0.0, 0.8))?
    let _ = s.light(baku.point(180.0, 0.3).at(-2.8, -2.0, 2.5))?

    let floor_mat = s.material("Floor", baku.pbr(0.26, 0.28, 0.31, 0.0, 0.78))?
    let ramp_mat = s.material("Ramp", baku.pbr(0.42, 0.44, 0.48, 0.2, 0.55))?
    let bead_mat = s.material("ChainBead", baku.pbr(0.88, 0.58, 0.14, 0.65, 0.28))?
    let bob_mat = s.material("PendulumBob", baku.pbr(0.86, 0.18, 0.12, 0.2, 0.32))?

    let floor = s.plane("Floor", 10.0, 10.0)?.at(0.0, 0.0, 0.0)?.mat(floor_mat)?

    // Visible deck matching the ba-links one-sided triangle-mesh collider (z = 0.55).
    let col_verts: [f32; 12] = [
        -2.0, -1.5, 0.55,
         2.0, -1.5, 0.55,
         2.0,  1.5, 0.55,
        -2.0,  1.5, 0.55,
    ]
    let col_tris: [u32; 6] = [0u32, 1u32, 2u32, 0u32, 2u32, 3u32]
    let _ = s.box("Deck", 2.8, 1.4, 0.08)?.at(0.0, 0.0, 0.51)?.mat(ramp_mat)?

    // 6-node horizontal rod/chain starting at (-0.3, 0, 1.55) -> (0.7, 0, 1.55).
    let rest_nodes: [f32; 18] = [
        -0.30, 0.0, 1.55,
        -0.10, 0.0, 1.55,
         0.10, 0.0, 1.55,
         0.30, 0.0, 1.55,
         0.50, 0.0, 1.55,
         0.70, 0.0, 1.55,
    ]
    let rods: [baku.LinksRod; 1] = [baku.LinksRod {{
        first: 0u32,
        count: 6u32,
        closed: 0u32,
        collide: 1u32,
        radius: 0.045,
        kg_m: 0.25,
        stretch_n: 8000.0,
        bend: 0.015,
        damping: 0.25,
        layer: 1i32,
    }}]
    let bodies: [baku.LinksBody; 1] = [baku.LinksBody {{
        mass: 0.45,
        com: [0.0, 0.0, 0.0],
        inertia: [0.004, 0.004, 0.004, 0.0, 0.0, 0.0],
        first_point: 0u32,
        point_count: 0u32,
        collide: 1u32,
        layer: 1i32,
        friction: [0.35, 0.35],
        damping: [0.2, 0.2],
        radius: 0.11,
        kinematic: 0u32,
    }}]
    let body_points: Vec<f32> = []
    let joints: [baku.LinksJoint; 2] = [
        baku.LinksJoint {{
            kind: baku.BA_JOINT_POINT,
            a_kind: baku.BA_LINK_WORLD,
            a: 0u32,
            b_kind: baku.BA_LINK_NODE,
            b: 0u32,
            a_at: [-0.30, 0.0, 1.55],
            b_at: [0.0, 0.0, 0.0],
        }},
        baku.LinksJoint {{
            kind: baku.BA_JOINT_POINT,
            a_kind: baku.BA_LINK_NODE,
            a: 5u32,
            b_kind: baku.BA_LINK_BODY,
            b: 0u32,
            a_at: [0.0, 0.0, 0.0],
            b_at: [-0.14, 0.0, 0.0],
        }},
    ]
    let colliders: [baku.LinksCollider; 1] = [baku.LinksCollider {{
        first_vertex: 0u32,
        vertex_count: 4u32,
        first_triangle: 0u32,
        triangle_count: 2u32,
        group: 1u32,
        layer: 0i32,
        thickness: 0.01,
        friction: 0.35,
        depth: 0.25,
        face_groups: baku.BA_LINKS_NO_FACE_GROUPS,
    }}]
    let face_groups: Vec<u32> = []
    let solver = baku.Links.new(rest_nodes, rods, bodies, body_points, joints, colliders, col_tris, face_groups)?
    let init_pose: [f32; 7] = [0.84, 0.0, 1.55, 0.0, 0.0, 0.0, 1.0]
    solver.pose(rest_nodes, init_pose)?

    let b0 = s.sphere("Bead0", 0.09, 12u32)?.at(-0.30, 0.0, 1.55)?.mat(bead_mat)?
    let b1 = s.sphere("Bead1", 0.09, 12u32)?.at(-0.10, 0.0, 1.55)?.mat(bead_mat)?
    let b2 = s.sphere("Bead2", 0.09, 12u32)?.at( 0.10, 0.0, 1.55)?.mat(bead_mat)?
    let b3 = s.sphere("Bead3", 0.09, 12u32)?.at( 0.30, 0.0, 1.55)?.mat(bead_mat)?
    let b4 = s.sphere("Bead4", 0.09, 12u32)?.at( 0.50, 0.0, 1.55)?.mat(bead_mat)?
    let b5 = s.sphere("Bead5", 0.09, 12u32)?.at( 0.70, 0.0, 1.55)?.mat(bead_mat)?
    let bob = s.box("Bob", 0.26, 0.26, 0.26)?.at(0.84, 0.0, 1.55)?.mat(bob_mat)?

    let step_cfg = baku.LinksStep {{
        substeps: 8u32,
        settle: 0u32,
        dt: 0.041666668,
        gravity: [0.0, 0.0, -9.81],
        wind: [-0.8, 0.0, 0.0],
    }}
    let targets: Vec<f32> = []
    let out_nodes: Vec<f32> = Vec.filled(18u64, 0.0)
    let out_quats: Vec<f32> = []
    let out_poses: Vec<f32> = Vec.filled(7u64, 0.0)

    for frame in 1u32..{sim_frames}u32 {{
        let _stats = solver.step(step_cfg, col_verts, targets)?
        solver.read(mut out_nodes, mut out_quats, mut out_poses)?
        let _ = b0.key_loc(frame, out_nodes[0], out_nodes[1], out_nodes[2])?
        let _ = b1.key_loc(frame, out_nodes[3], out_nodes[4], out_nodes[5])?
        let _ = b2.key_loc(frame, out_nodes[6], out_nodes[7], out_nodes[8])?
        let _ = b3.key_loc(frame, out_nodes[9], out_nodes[10], out_nodes[11])?
        let _ = b4.key_loc(frame, out_nodes[12], out_nodes[13], out_nodes[14])?
        let _ = b5.key_loc(frame, out_nodes[15], out_nodes[16], out_nodes[17])?
        let _ = bob.key_loc(frame, out_poses[0], out_poses[1], out_poses[2])?
    }}
    solver.free()?

    let cam_cfg = baku.camera(38.0).at(0.1, -4.4, 1.55).look_at(0.0, 0.0, 0.95)
    let _ = s.add_camera("Camera", cam_cfg)?
    s.shot(baku.Shot {{
        frame: 1u32,
        name: "Physics",
        camera: cam_cfg,
    }})?
    s.frame(1u32)?
"#
    );

    if let Some(path) = save_blend {
        let lit = blood_str(&path.to_string_lossy());
        let _ = writeln!(
            out,
            r#"    s.save_blend_ex({lit}, baku.SaveBlendOptions {{
        relative_remap: true,
        autopack: false,
        compress: false,
        copy: false,
    }})?"#
        );
    }

    if include_softbody {
        let _ = writeln!(
            out,
            r#"    let soft_mat = s.material("SoftJelly", baku.pbr(0.18, 0.78, 0.56, 0.0, 0.25))?
    let soft_pts: [f32; 24] = [
        -0.25, -0.25, -0.25,
         0.25, -0.25, -0.25,
         0.25,  0.25, -0.25,
        -0.25,  0.25, -0.25,
        -0.25, -0.25,  0.25,
         0.25, -0.25,  0.25,
         0.25,  0.25,  0.25,
        -0.25,  0.25,  0.25,
    ]
    let soft_tris: [u32; 36] = [
        0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
        4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
        0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
        1u32, 2u32, 6u32, 1u32, 6u32, 5u32,
        2u32, 3u32, 7u32, 2u32, 7u32, 6u32,
        3u32, 0u32, 4u32, 3u32, 4u32, 7u32,
    ]
    let soft_pins: [f32; 8] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    let soft_cols: [u32; 1] = [floor.id]
    let blob = s.mesh("SoftBlob", soft_pts, soft_tris)?.at(-1.05, -0.15, 1.15)?.mat(soft_mat)?
    let _ = blob.soft_body(
        baku.Cloth {{ frames: {sim_frames}u32, fps: 24.0, substeps: 8u32, iterations: 1u32 }},
        baku.SoftBody {{ resolution: 5u32, material: 4u32 }},
        soft_pins,
        soft_cols,
    )?"#
        );
    }

    if include_gpu_cloth {
        let _ = writeln!(
            out,
            r#"    let cloth_mat = s.material("Banner", baku.pbr(0.22, 0.42, 0.90, 0.0, 0.65))?
    let c_pts: Vec<f32> = []
    let c_tris: Vec<u32> = []
    let c_pins: Vec<f32> = []
    let n = 6u32
    for r in 0u32..n {{
        for c in 0u32..n {{
            let x = 0.95 + (c.to_f32() / 5.0) * 0.65
            let z = 1.65 - (r.to_f32() / 5.0) * 0.65
            c_pts.push(x)
            c_pts.push(0.25)
            c_pts.push(z)
            c_pins.push(if r == 0u32 {{ 1.0 }} else {{ 0.0 }})
            if r + 1u32 < n && c + 1u32 < n {{
                let a = r * n + c
                let b = a + 1u32
                let d = a + n
                let e = d + 1u32
                c_tris.push(a)
                c_tris.push(d)
                c_tris.push(e)
                c_tris.push(a)
                c_tris.push(e)
                c_tris.push(b)
            }}
        }}
    }}
    let c_cols: [u32; 1] = [floor.id]
    let banner = s.mesh("ClothBanner", c_pts, c_tris)?.mat(cloth_mat)?
    let _ = banner.cloth(
        baku.Cloth {{ frames: {sim_frames}u32, fps: 24.0, wind: [-1.5, -0.8, 0.0], substeps: 8u32, iterations: 1u32 }},
        c_pins,
        c_cols,
    )?"#
        );
    }

    if let Some(prefix) = verify_prefix {
        let p1 = blood_str(&format!("{prefix}_f1.png"));
        let p2 = blood_str(&format!("{prefix}_fend.png"));
        let _ = writeln!(
            out,
            r#"    let vf = baku.Film {{ width: 128u32, height: 96u32, samples: 1u32, device: "CPU", engine: "WORKBENCH" }}
    s.render(vf, {p1}, 1u32)?
    s.render(vf, {p2}, {end}u32)?"#
        );
    }

    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builders_emit_pure_blood_without_legacy_js() {
        let syn = synthetic_blood(12);
        assert!(syn.contains("pub fn run(s: baku.Scene)"));
        assert!(syn.contains("s.frame_range(1i32, 12i32)?"));
        assert!(!syn.contains("bpy.ops"));
        assert!(!syn.contains("script.run"));

        let tex = textured_blood(
            8,
            &["/tmp/a.png".into(), "/tmp/b\"c.png".into()],
            Path::new("/tmp/heavy.blend"),
        );
        assert!(tex.contains("autopack: true"));
        assert!(tex.contains("b\\\"c.png"));
        assert!(tex.contains("TexBox_1"));

        let exr = warm_exr_blood(
            1,
            2,
            4,
            128,
            96,
            160,
            120,
            4,
            "CPU",
            "switch.exr",
            Some("multi.exr"),
        );
        assert!(exr.contains("exr/frame_0001.exr"));
        assert!(exr.contains("exr/frame_0002.exr"));
        assert!(exr.contains("beauty,depth,normal"));
        assert!(exr.contains("160u32"));

        let prev = preview_scene_blood(6, 128, 96, true);
        assert!(prev.contains("engine: \"WORKBENCH\""));
        assert!(prev.contains("engine: \"WIREFRAME\""));
        assert!(prev.contains("film_wb.exr"));
        assert!(prev.contains("film_wf.exr"));

        let phys = physics_blood(12, true, true, Some(Path::new("/tmp/p.blend")), Some("v"));
        assert!(phys.contains("baku.Links.new("));
        assert!(phys.contains("solver.free()?"));
        assert!(phys.contains("blob.soft_body("));
        assert!(phys.contains("banner.cloth("));
        assert!(phys.contains("v_f1.png"));
        assert!(phys.contains("v_fend.png"));

        let phys_cpu = physics_blood(4, true, false, None, None);
        assert!(phys_cpu.contains("blob.soft_body("));
        assert!(!phys_cpu.contains("banner.cloth("));
    }
}