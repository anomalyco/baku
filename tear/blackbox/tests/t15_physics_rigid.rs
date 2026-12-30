#![cfg(unix)]

//! T15 — physics_rigid black-box Tear suite (zero internal Baku crate imports).
//!
//! Covers P-BB-15-1..10 through external boundaries only: `ba` CLI, `ba-daemon` v6
//! RPC, Blood scripts (`bindings/blood/links.blood` CPU solver and `Scene.rigid` GPU
//! solver), saved `.blend` round-trips and `scene.object_inspect`.

use ba_tear_bb::oracles::file_sha256;
use ba_tear_bb::{CmdOut, Daemon, DaemonOpts, Sandbox, bb_property, require_gpu};
use glam::{Quat, Vec3};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use tear_pbt::prelude::*;

/// Blood 0.0.26 script for LINKS_DROP_SCRIPT.
const LINKS_DROP_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs } fails { baku.BaError } {
    let out_path = baku.arg_str("out", "")
    let z0 = baku.arg_f32("z0", 1.2)
    let radius = baku.arg_f32("radius", 0.15)
    let frames = baku.arg_u32("frames", 36u32)
    let substeps = baku.arg_u32("substeps", 8u32)
    let dt = baku.arg_f32("dt", 0.041666668)
    let damping = baku.arg_f32("damping", 0.2)
    let gravity = baku.arg_f32("gravity", 9.81)
    let friction = baku.arg_f32("friction", 0.6)

    let plane: [f32] = [-3.0, -3.0, 0.0, 3.0, -3.0, 0.0, 3.0, 3.0, 0.0, -3.0, 3.0, 0.0]
    let tris: [u32] = [0u32, 1u32, 2u32, 0u32, 2u32, 3u32]
    let points: [f32] = [0.0, 0.0, 0.0]
    let col: [baku.LinksCollider; 1] = [baku.LinksCollider {
        first_vertex: 0u32,
        vertex_count: 4u32,
        first_triangle: 0u32,
        triangle_count: 2u32,
        group: 1u32,
        layer: 0i32,
        thickness: 0.001,
        friction: friction,
        depth: 0.03,
        face_groups: baku.BA_LINKS_NO_FACE_GROUPS,
    }]
    let body: [baku.LinksBody; 1] = [baku.LinksBody {
        mass: 1.0,
        com: [0.0, 0.0, 0.0],
        inertia: [0.004, 0.004, 0.004, 0.0, 0.0, 0.0],
        first_point: 0u32,
        point_count: 1u32,
        collide: 1u32,
        layer: 0i32,
        friction: [friction, friction],
        damping: [damping, damping],
        radius: radius,
        kinematic: 0u32,
    }]
    let empty_f: [f32] = []
    let empty_rod: [baku.LinksRod] = []
    let empty_joint: [baku.LinksJoint] = []
    let empty_u32: [u32] = []
    let sim = baku.Links.new(empty_f, empty_rod, body, points, empty_joint, col, tris, empty_u32)?
    sim.pose(empty_f, [0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0])?
    let poses: Vec<f32> = Vec.filled(7u64, 0.0)
    let no_nodes: Vec<f32> = Vec.new<f32>()
    let no_quats: Vec<f32> = Vec.new<f32>()
    let cfg = baku.LinksStep { substeps: substeps, dt: dt, gravity: [0.0, 0.0, 0.0 - gravity] }
    let text = ""
    let i = 0u32
    while i < frames {
        let st = sim.step(cfg, plane, empty_f)?
        sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
        text.push("${poses[0]} ${poses[1]} ${poses[2]} ${st.speed} ${st.penetration} ${st.stretch} ${st.contacts}\n")
        i = i + 1u32
    }
    let _ = s
    sim.free()?
    let wrote: bool = try {
        std.sys.Fs.write(out_path, std.bytes.of_str(text))?
        true
    } catch {
        std.sys.IoError { .. } => false
    }
    if !wrote {
        fail baku.BaError { status: baku.BA_IO, said: "cannot write output" }
    }
}
"#;

/// Blood 0.0.26 script for LINKS_JOINT_SCRIPT.
const LINKS_JOINT_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs } fails { baku.BaError } {
    let out_path = baku.arg_str("out", "")
    let mode = baku.arg_str("mode", "limited")
    let frames = baku.arg_u32("frames", 48u32)
    let substeps = baku.arg_u32("substeps", 24u32)
    let dt = baku.arg_f32("dt", 0.041666668)
    let gravity = baku.arg_f32("gravity", 9.81)
    let max_swing = baku.arg_f32("max_swing", 0.35)
    let max_twist = baku.arg_f32("max_twist", 0.25)
    let spin = baku.arg_f32("spin", 6.0)

    let limit_swing = if mode == "locked" { 0.0 } else if mode == "free" { 3.14159265 } else { max_swing }
    let limit_twist = if mode == "locked" { 0.0 } else if mode == "free" { 3.14159265 } else { max_twist }
    let spin_v = if mode == "free" { 0.0 } else if mode == "locked" { 4.0 } else { spin }

    let empty_f: [f32] = []
    let empty_rod: [baku.LinksRod] = []
    let empty_joint: [baku.LinksJoint] = []
    let empty_col: [baku.LinksCollider] = []
    let empty_u32: [u32] = []
    let body: [baku.LinksBody; 1] = [baku.LinksBody {
        mass: 1.0,
        com: [0.12, 0.0, 0.0],
        inertia: [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
        first_point: 0u32,
        point_count: 0u32,
        collide: 0u32,
        layer: 0i32,
        friction: [0.5, 0.5],
        damping: [0.2, 0.2],
        radius: 0.05,
        kinematic: 0u32,
    }]
    let joint: [baku.LinksJoint; 1] = [baku.LinksJoint {
        kind: baku.BA_JOINT_CONE,
        a_kind: baku.BA_LINK_WORLD,
        a: 4294967295u32,
        b_kind: baku.BA_LINK_BODY,
        b: 0u32,
        a_at: [0.0, 0.0, 0.0],
        b_at: [0.0, 0.0, 0.0],
        a_axis: [0.0, 0.0, 1.0],
        b_axis: [0.0, 0.0, 1.0],
        limit: [limit_swing, limit_twist],
        compliance: 0.0,
        damping: 0.0,
    }]
    let sim = baku.Links.new(empty_f, empty_rod, body, empty_f, joint, empty_col, empty_u32, empty_u32)?
    sim.pose(empty_f, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])?
    sim.speed([0.0, 0.0, 0.0, 0.0, 0.0, spin_v])?
    let poses: Vec<f32> = Vec.filled(7u64, 0.0)
    let no_nodes: Vec<f32> = Vec.new<f32>()
    let no_quats: Vec<f32> = Vec.new<f32>()
    let cfg = baku.LinksStep { substeps: substeps, dt: dt, gravity: [0.0, 0.0, 0.0 - gravity] }
    let text = ""
    let i = 0u32
    while i < frames {
        let st = sim.step(cfg, empty_f, empty_f)?
        sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
        text.push("${poses[0]} ${poses[1]} ${poses[2]} ${poses[3]} ${poses[4]} ${poses[5]} ${poses[6]} ${st.speed} ${st.contacts}\n")
        i = i + 1u32
    }
    let _ = s
    sim.free()?
    let wrote: bool = try {
        std.sys.Fs.write(out_path, std.bytes.of_str(text))?
        true
    } catch {
        std.sys.IoError { .. } => false
    }
    if !wrote {
        fail baku.BaError { status: baku.BA_IO, said: "cannot write output" }
    }
}
"#;

/// Blood 0.0.26 script for LINKS_KIN_SCRIPT.
const LINKS_KIN_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs } fails { baku.BaError } {
    let out_path = baku.arg_str("out", "")
    let mode = baku.arg_str("mode", "speed")
    let vx = baku.arg_f32("vx", 1.2)
    let vy = baku.arg_f32("vy", -0.7)
    let vz = baku.arg_f32("vz", 0.5)
    let wx = baku.arg_f32("wx", 0.0)
    let wy = baku.arg_f32("wy", 0.8)
    let wz = baku.arg_f32("wz", 0.0)
    let qx = baku.arg_f32("qx", 0.0)
    let qy = baku.arg_f32("qy", 0.17364818)
    let qz = baku.arg_f32("qz", 0.0)
    let qw = baku.arg_f32("qw", 0.98480775)
    let damping = baku.arg_f32("damping", 0.5)
    let frames = baku.arg_u32("frames", 24u32)
    let dt = baku.arg_f32("dt", 0.041666668)
    let substeps = baku.arg_u32("substeps", 4u32)

    let empty_f: [f32] = []
    let empty_rod: [baku.LinksRod] = []
    let empty_joint: [baku.LinksJoint] = []
    let empty_col: [baku.LinksCollider] = []
    let empty_u32: [u32] = []
    let poses: Vec<f32> = Vec.filled(7u64, 0.0)
    let no_nodes: Vec<f32> = Vec.new<f32>()
    let no_quats: Vec<f32> = Vec.new<f32>()
    let text = ""

    if mode == "speed" {
        let body: [baku.LinksBody; 1] = [baku.LinksBody {
            mass: 2.0,
            com: [0.1, -0.2, 0.3],
            inertia: [0.05, 0.05, 0.05, 0.0, 0.0, 0.0],
            first_point: 0u32,
            point_count: 0u32,
            collide: 0u32,
            layer: 0i32,
            friction: [0.3, 0.3],
            damping: [0.0, 0.0],
            radius: 0.1,
            kinematic: 0u32,
        }]
        let sim = baku.Links.new(empty_f, empty_rod, body, empty_f, empty_joint, empty_col, empty_u32, empty_u32)?
        sim.pose(empty_f, [0.2, -0.1, 0.0, qx, qy, qz, qw])?
        sim.speed([vx, vy, vz, wx, wy, wz])?
        let cfg = baku.LinksStep { substeps: 16u32, dt: 1.0, gravity: [0.0, 0.0, 0.0] }
        let _ = sim.step(cfg, empty_f, empty_f)?
        sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
        text.push("speed ${poses[0]} ${poses[1]} ${poses[2]} ${poses[3]} ${poses[4]} ${poses[5]} ${poses[6]}\n")
        sim.pose(empty_f, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])?
        let _ = sim.step(cfg, empty_f, empty_f)?
        sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
        text.push("reset ${poses[0]} ${poses[1]} ${poses[2]} ${poses[3]} ${poses[4]} ${poses[5]} ${poses[6]}\n")
        sim.free()?
    } else if mode == "reset" {
        let body: [baku.LinksBody; 1] = [baku.LinksBody {
            mass: 2.0,
            com: [0.1, -0.2, 0.3],
            inertia: [0.05, 0.05, 0.05, 0.0, 0.0, 0.0],
            first_point: 0u32,
            point_count: 0u32,
            collide: 0u32,
            layer: 0i32,
            friction: [0.3, 0.3],
            damping: [0.0, 0.0],
            radius: 0.1,
            kinematic: 0u32,
        }]
        let sim = baku.Links.new(empty_f, empty_rod, body, empty_f, empty_joint, empty_col, empty_u32, empty_u32)?
        sim.pose(empty_f, [0.2, -0.1, 0.0, 0.0, 0.0, 0.0, 1.0])?
        sim.speed([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])?
        let cfg = baku.LinksStep { substeps: 8u32, dt: 0.041666668, gravity: [0.0, 0.0, 0.0] }
        let _ = sim.step(cfg, empty_f, empty_f)?
        sim.pose(empty_f, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])?
        let _ = sim.step(cfg, empty_f, empty_f)?
        sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
        text.push("reset ${poses[0]} ${poses[1]} ${poses[2]} ${poses[3]} ${poses[4]} ${poses[5]} ${poses[6]}\n")
        sim.free()?
    } else {
        let body: [baku.LinksBody; 1] = [baku.LinksBody {
            mass: 1.0,
            com: [0.0, 0.0, 0.0],
            inertia: [0.004, 0.004, 0.004, 0.0, 0.0, 0.0],
            first_point: 0u32,
            point_count: 0u32,
            collide: 0u32,
            layer: 0i32,
            friction: [0.3, 0.3],
            damping: [damping, damping],
            radius: 0.1,
            kinematic: 0u32,
        }]
        let sim = baku.Links.new(empty_f, empty_rod, body, empty_f, empty_joint, empty_col, empty_u32, empty_u32)?
        sim.pose(empty_f, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])?
        sim.speed([vx, 0.0, 0.0, 0.0, 0.0, 0.0])?
        let cfg = baku.LinksStep { substeps: substeps, dt: dt, gravity: [0.0, 0.0, 0.0] }
        let i = 0u32
        while i < frames {
            let st = sim.step(cfg, empty_f, empty_f)?
            sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
            text.push("${poses[0]} ${st.speed}\n")
            i = i + 1u32
        }
        sim.free()?
    }
    let _ = s
    let wrote: bool = try {
        std.sys.Fs.write(out_path, std.bytes.of_str(text))?
        true
    } catch {
        std.sys.IoError { .. } => false
    }
    if !wrote {
        fail baku.BaError { status: baku.BA_IO, said: "cannot write output" }
    }
}
"#;

/// Blood 0.0.26 script for LINKS_RAGDOLL_SCRIPT.
const LINKS_RAGDOLL_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs } fails { baku.BaError } {
    let out_path = baku.arg_str("out", "")
    let frames = baku.arg_u32("frames", 100u32)
    let substeps = baku.arg_u32("substeps", 24u32)
    let dt = baku.arg_f32("dt", 0.041666668)
    let gravity = baku.arg_f32("gravity", 9.81)
    let impulse = baku.arg_f32("impulse", 0.15)

    let empty_f: [f32] = []
    let empty_rod: [baku.LinksRod] = []
    let empty_u32: [u32] = []

    let body_points: [f32] = [
        0.0, 0.0, -0.06, 0.0, 0.0, 0.06,
        0.0, 0.0, -0.17, 0.0, 0.0, 0.17,
        0.0, 0.0, -0.10, 0.0, 0.0, 0.10,
        0.06, 0.0, 0.14, -0.06, 0.0, -0.14,
        0.02, 0.0, 0.13, -0.02, 0.0, -0.13,
        0.005, 0.0, 0.19, -0.005, 0.0, -0.19,
        0.005, 0.0, 0.19, -0.005, 0.0, -0.19,
        0.0, -0.06, 0.0, 0.0, 0.06, 0.0,
    ]
    let bodies: [baku.LinksBody; 8] = [
        baku.LinksBody {
            mass: 8.0, com: [0.0, 0.0, 0.0], inertia: [0.0168, 0.0168, 0.0168, 0.0, 0.0, 0.0],
            first_point: 0u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.06, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 12.0, com: [0.0, 0.0, 0.0], inertia: [0.1303, 0.1303, 0.1303, 0.0, 0.0, 0.0],
            first_point: 2u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.07, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 4.0, com: [0.0, 0.0, 0.0], inertia: [0.01636, 0.01636, 0.01636, 0.0, 0.0, 0.0],
            first_point: 4u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.055, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 2.0, com: [0.0, 0.0, 0.0], inertia: [0.01627, 0.01627, 0.01627, 0.0, 0.0, 0.0],
            first_point: 6u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.04, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 1.5, com: [0.0, 0.0, 0.0], inertia: [0.00911, 0.00911, 0.00911, 0.0, 0.0, 0.0],
            first_point: 8u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.035, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 4.0, com: [0.0, 0.0, 0.0], inertia: [0.05067, 0.05067, 0.05067, 0.0, 0.0, 0.0],
            first_point: 10u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.05, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 3.0, com: [0.0, 0.0, 0.0], inertia: [0.03764, 0.03764, 0.03764, 0.0, 0.0, 0.0],
            first_point: 12u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.045, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 1.0, com: [0.0, 0.0, 0.0], inertia: [0.0016, 0.0016, 0.0016, 0.0, 0.0, 0.0],
            first_point: 14u32, point_count: 2u32, collide: 1u32, layer: 0i32,
            friction: [0.5, 0.4], damping: [1.5, 1.5], radius: 0.04, kinematic: 0u32,
        },
    ]
    let joints: [baku.LinksJoint; 7] = [
        baku.LinksJoint {
            kind: baku.BA_JOINT_CONE, a_kind: baku.BA_LINK_BODY, a: 0u32, b_kind: baku.BA_LINK_BODY, b: 1u32,
            a_at: [0.0, 0.0, 0.06], b_at: [0.0, 0.0, -0.17],
            a_axis: [0.0, 0.0, 1.0], b_axis: [0.0, 0.0, 1.0], limit: [0.35, 0.6], compliance: 0.0, damping: 0.0,
        },
        baku.LinksJoint {
            kind: baku.BA_JOINT_CONE, a_kind: baku.BA_LINK_BODY, a: 1u32, b_kind: baku.BA_LINK_BODY, b: 2u32,
            a_at: [0.0, 0.0, 0.17], b_at: [0.0, 0.0, -0.10],
            a_axis: [0.0, 0.0, 1.0], b_axis: [0.0, 0.0, 1.0], limit: [0.5, 0.8], compliance: 0.0, damping: 0.0,
        },
        baku.LinksJoint {
            kind: baku.BA_JOINT_CONE, a_kind: baku.BA_LINK_BODY, a: 1u32, b_kind: baku.BA_LINK_BODY, b: 3u32,
            a_at: [-0.20, 0.0, 0.11], b_at: [0.06, 0.0, 0.14],
            a_axis: [-0.12, 0.0, -0.28], b_axis: [-0.12, 0.0, -0.28], limit: [0.7, 0.5], compliance: 0.0, damping: 0.0,
        },
        baku.LinksJoint {
            kind: baku.BA_JOINT_HINGE, a_kind: baku.BA_LINK_BODY, a: 3u32, b_kind: baku.BA_LINK_BODY, b: 4u32,
            a_at: [-0.06, 0.0, -0.14], b_at: [0.02, 0.0, 0.13],
            a_axis: [1.0, 0.0, 0.0], b_axis: [1.0, 0.0, 0.0], limit: [-1.5, 0.2], compliance: 0.0, damping: 0.0,
        },
        baku.LinksJoint {
            kind: baku.BA_JOINT_CONE, a_kind: baku.BA_LINK_BODY, a: 0u32, b_kind: baku.BA_LINK_BODY, b: 5u32,
            a_at: [-0.10, 0.0, -0.06], b_at: [0.005, 0.0, 0.19],
            a_axis: [-0.01, 0.0, -0.38], b_axis: [-0.01, 0.0, -0.38], limit: [0.6, 0.4], compliance: 0.0, damping: 0.0,
        },
        baku.LinksJoint {
            kind: baku.BA_JOINT_HINGE, a_kind: baku.BA_LINK_BODY, a: 5u32, b_kind: baku.BA_LINK_BODY, b: 6u32,
            a_at: [-0.005, 0.0, -0.19], b_at: [0.005, 0.0, 0.19],
            a_axis: [1.0, 0.0, 0.0], b_axis: [1.0, 0.0, 0.0], limit: [-2.0, 0.1], compliance: 0.0, damping: 0.0,
        },
        baku.LinksJoint {
            kind: baku.BA_JOINT_HINGE, a_kind: baku.BA_LINK_BODY, a: 6u32, b_kind: baku.BA_LINK_BODY, b: 7u32,
            a_at: [-0.005, 0.0, -0.19], b_at: [0.0, -0.06, 0.0],
            a_axis: [1.0, 0.0, 0.0], b_axis: [1.0, 0.0, 0.0], limit: [-0.6, 0.6], compliance: 0.0, damping: 0.0,
        },
    ]
    let pairs: [baku.LinksPair; 2] = [
        baku.LinksPair { a: 3u32, b: 1u32, friction: [0.5, 0.4] },
        baku.LinksPair { a: 4u32, b: 5u32, friction: [0.5, 0.4] },
    ]
    let plane: [f32] = [-3.0, -3.0, 0.0, 3.0, -3.0, 0.0, 3.0, 3.0, 0.0, -3.0, 3.0, 0.0]
    let tris: [u32] = [0u32, 1u32, 2u32, 0u32, 2u32, 3u32]
    let col: [baku.LinksCollider; 1] = [baku.LinksCollider {
        first_vertex: 0u32, vertex_count: 4u32, first_triangle: 0u32, triangle_count: 2u32,
        group: 1u32, layer: 0i32, thickness: 0.001, friction: 0.6, depth: 0.03,
        face_groups: baku.BA_LINKS_NO_FACE_GROUPS,
    }]
    let sim = baku.Links.new(empty_f, empty_rod, bodies, body_points, joints, col, tris, empty_u32)?
    sim.pairs(pairs)?
    let init: [f32] = [
        0.0, 0.0, 1.31, 0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 1.54, 0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 1.81, 0.0, 0.0, 0.0, 1.0,
        -0.26, 0.0, 1.51, 0.0, 0.0, 0.0, 1.0,
        -0.34, 0.0, 1.24, 0.0, 0.0, 0.0, 1.0,
        -0.105, 0.0, 1.06, 0.0, 0.0, 0.0, 1.0,
        -0.115, 0.0, 0.68, 0.0, 0.0, 0.0, 1.0,
        -0.12, 0.06, 0.49, 0.0, 0.0, 0.0, 1.0,
    ]
    sim.pose(empty_f, init)?
    sim.speed([
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
        impulse, 0.0, 0.0, 0.0, 0.0, 0.0,
    ])?
    let poses: Vec<f32> = Vec.filled(56u64, 0.0)
    let no_nodes: Vec<f32> = Vec.new<f32>()
    let no_quats: Vec<f32> = Vec.new<f32>()
    let cfg = baku.LinksStep { substeps: substeps, dt: dt, gravity: [0.0, 0.0, 0.0 - gravity] }
    let text = ""
    let i = 0u32
    while i < frames {
        let st = sim.step(cfg, plane, empty_f)?
        text.push("s ${st.speed} ${st.penetration} ${st.stretch} ${st.contacts}\n")
        i = i + 1u32
    }
    sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
    let b = 0u32
    while b < 8u32 {
        let o = b * 7u32
        text.push("${poses[o]} ${poses[o + 1u32]} ${poses[o + 2u32]} ${poses[o + 3u32]} ${poses[o + 4u32]} ${poses[o + 5u32]} ${poses[o + 6u32]}\n")
        b = b + 1u32
    }
    let _ = s
    sim.free()?
    let wrote: bool = try {
        std.sys.Fs.write(out_path, std.bytes.of_str(text))?
        true
    } catch {
        std.sys.IoError { .. } => false
    }
    if !wrote {
        fail baku.BaError { status: baku.BA_IO, said: "cannot write output" }
    }
}
"#;

/// Blood 0.0.26 script for LINKS_PAIR_SCRIPT.
const LINKS_PAIR_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs } fails { baku.BaError } {
    let out_path = baku.arg_str("out", "")
    let frames = baku.arg_u32("frames", 6u32)
    let dt = baku.arg_f32("dt", 0.041666668)
    let substeps = baku.arg_u32("substeps", 24u32)
    let v0 = baku.arg_f32("v0", 1.5)
    let v1 = baku.arg_f32("v1", -0.5)
    let empty_f: [f32] = []
    let empty_rod: [baku.LinksRod] = []
    let empty_joint: [baku.LinksJoint] = []
    let empty_col: [baku.LinksCollider] = []
    let empty_u32: [u32] = []
    let points: [f32] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    let bodies: [baku.LinksBody; 2] = [
        baku.LinksBody {
            mass: 1.0, com: [0.0, 0.0, 0.0], inertia: [0.004, 0.004, 0.004, 0.0, 0.0, 0.0],
            first_point: 0u32, point_count: 1u32, collide: 0u32, layer: 0i32,
            friction: [0.0, 0.0], damping: [0.0, 0.0], radius: 0.1, kinematic: 0u32,
        },
        baku.LinksBody {
            mass: 2.0, com: [0.0, 0.0, 0.0], inertia: [0.008, 0.008, 0.008, 0.0, 0.0, 0.0],
            first_point: 1u32, point_count: 1u32, collide: 0u32, layer: 0i32,
            friction: [0.0, 0.0], damping: [0.0, 0.0], radius: 0.1, kinematic: 0u32,
        },
    ]
    let pairs: [baku.LinksPair; 1] = [baku.LinksPair { a: 0u32, b: 1u32, friction: [0.0, 0.0] }]
    let sim = baku.Links.new(empty_f, empty_rod, bodies, points, empty_joint, empty_col, empty_u32, empty_u32)?
    sim.pairs(pairs)?
    sim.pose(empty_f, [
        0.0 - 0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ])?
    sim.speed([
        v0, 0.0, 0.0, 0.0, 0.0, 0.0,
        v1, 0.0, 0.0, 0.0, 0.0, 0.0,
    ])?
    let poses: Vec<f32> = Vec.filled(14u64, 0.0)
    let no_nodes: Vec<f32> = Vec.new<f32>()
    let no_quats: Vec<f32> = Vec.new<f32>()
    let cfg = baku.LinksStep { substeps: substeps, dt: dt, gravity: [0.0, 0.0, 0.0] }
    let text = ""
    let i = 0u32
    while i < frames {
        let _ = sim.step(cfg, empty_f, empty_f)?
        sim.read(mut std.Vec.view_of_mut(mut no_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut poses))?
        text.push("${poses[0]} ${poses[1]} ${poses[2]} ${poses[7]} ${poses[8]} ${poses[9]}\n")
        i = i + 1u32
    }
    let _ = s
    sim.free()?
    let wrote: bool = try {
        std.sys.Fs.write(out_path, std.bytes.of_str(text))?
        true
    } catch {
        std.sys.IoError { .. } => false
    }
    if !wrote {
        fail baku.BaError { status: baku.BA_IO, said: "cannot write output" }
    }
}
"#;

/// Blood 0.0.26 script for RIGID_FREEFALL_SCRIPT.
const RIGID_FREEFALL_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let z0 = baku.arg_f32("z0", 3.0)
    let g = baku.arg_f32("g", 9.81)
    let frames = baku.arg_u32("frames", 10u32)
    let fps = baku.arg_f32("fps", 60.0)
    let substeps = baku.arg_u32("substeps", 6u32)
    let iterations = baku.arg_u32("iterations", 4u32)
    let shape = baku.arg_u32("shape", 0u32)
    let mass = baku.arg_f32("mass", 1.0)
    let half = baku.arg_f32("half", 0.2)

    let mover = if shape == 0u32 {
        s.box("Mover", half * 2.0, half * 2.0, half * 2.0)?.at(0.0, 0.0, z0)?
    } else {
        s.sphere("Mover", half, 20u32)?.at(0.0, 0.0, z0)?
    }
    let anchor = s.box("Anchor", 0.4, 0.4, 0.4)?.at(4.0, 1.0, z0)?
    let b = if shape == 0u32 {
        mover.body(0u32, [half, half, half], mass)
    } else {
        mover.body(1u32, [half, 0.0, 0.0], mass)
    }
    let fixed = anchor.body(0u32, [half, half, half], 0.0)
    let bodies: [baku.Body; 2] = [b, fixed]
    s.rigid(baku.Rigid {
        frames: frames,
        fps: fps,
        gravity: [0.0, 0.0, 0.0 - g],
        substeps: substeps,
        iterations: iterations,
    }, bodies)?
    s.save_blend(out, 0u32)?
}
"#;

/// Blood 0.0.26 script for RIGID_BOUNCE_SCRIPT.
const RIGID_BOUNCE_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let radius = baku.arg_f32("radius", 0.2)
    let drop = baku.arg_f32("drop", 0.5)
    let e = baku.arg_f32("restitution", 0.6)
    let frames = baku.arg_u32("frames", 24u32)
    let fps = baku.arg_f32("fps", 24.0)
    let substeps = baku.arg_u32("substeps", 8u32)
    let iterations = baku.arg_u32("iterations", 6u32)

    let floor = s.box("Floor", 6.0, 6.0, 0.2)?.at(0.0, 0.0, -0.1)?
    let ball = s.sphere("Ball", radius, 20u32)?.at(0.0, 0.0, radius + drop)?
    let fb = floor.body(0u32, [3.0, 3.0, 0.1], 0.0)
    fb.friction = 0.0
    fb.restitution = e
    fb.linear_damping = 0.0
    fb.angular_damping = 0.0
    let bb = ball.body(1u32, [radius, 0.0, 0.0], 1.0)
    bb.friction = 0.0
    bb.restitution = e
    bb.linear_damping = 0.0
    bb.angular_damping = 0.0
    let bodies: [baku.Body; 2] = [fb, bb]
    s.rigid(baku.Rigid {
        frames: frames,
        fps: fps,
        gravity: [0.0, 0.0, -9.81],
        substeps: substeps,
        iterations: iterations,
    }, bodies)?
    s.save_blend(out, 0u32)?
}
"#;

/// Blood 0.0.26 script for RIGID_SLIDE_SCRIPT.
const RIGID_SLIDE_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let mu = baku.arg_f32("mu", 0.6)
    let vx = baku.arg_f32("vx", 2.0)
    let frames = baku.arg_u32("frames", 15u32)
    let fps = baku.arg_f32("fps", 24.0)
    let substeps = baku.arg_u32("substeps", 10u32)
    let iterations = baku.arg_u32("iterations", 8u32)

    let floor = s.box("Floor", 8.0, 4.0, 0.2)?.at(0.0, 0.0, -0.1)?
    let slider = s.box("Slider", 0.6, 0.6, 0.2)?.at(-2.0, 0.0, 0.1)?
    let rester = s.box("Rester", 0.6, 0.6, 0.2)?.at(2.0, 0.0, 0.1)?
    let fb = floor.body(0u32, [4.0, 2.0, 0.1], 0.0)
    fb.friction = mu
    fb.restitution = 0.0
    let sb = slider.body(0u32, [0.3, 0.3, 0.1], 1.0)
    sb.friction = mu
    sb.restitution = 0.0
    sb.linear_damping = 0.0
    sb.angular_damping = 0.0
    sb.velocity = [vx, 0.0, 0.0]
    let rb = rester.body(0u32, [0.3, 0.3, 0.1], 1.0)
    rb.friction = mu
    rb.restitution = 0.0
    rb.linear_damping = 0.0
    rb.angular_damping = 0.0
    let bodies: [baku.Body; 3] = [fb, sb, rb]
    s.rigid(baku.Rigid {
        frames: frames,
        fps: fps,
        gravity: [0.0, 0.0, -9.81],
        substeps: substeps,
        iterations: iterations,
    }, bodies)?
    s.save_blend(out, 0u32)?
}
"#;

/// Blood 0.0.26 script for RIGID_PAIR_SCRIPT.
const RIGID_PAIR_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let frames = baku.arg_u32("frames", 17u32)
    let fps = baku.arg_f32("fps", 60.0)
    let speed = baku.arg_f32("speed", 1.0)
    let radius = baku.arg_f32("radius", 0.2)
    let substeps = baku.arg_u32("substeps", 8u32)
    let iterations = baku.arg_u32("iterations", 8u32)

    let left = s.sphere("Left", radius, 20u32)?.at(0.0 - (radius + 0.15), 0.0, 0.0)?
    let right = s.sphere("Right", radius, 20u32)?.at(radius + 0.15, 0.0, 0.0)?
    let lb = left.body(1u32, [radius, 0.0, 0.0], 1.0)
    lb.friction = 0.0
    lb.restitution = 1.0
    lb.linear_damping = 0.0
    lb.angular_damping = 0.0
    lb.velocity = [speed, 0.0, 0.0]
    let rb = right.body(1u32, [radius, 0.0, 0.0], 1.0)
    rb.friction = 0.0
    rb.restitution = 1.0
    rb.linear_damping = 0.0
    rb.angular_damping = 0.0
    rb.velocity = [0.0 - speed, 0.0, 0.0]
    let bodies: [baku.Body; 2] = [lb, rb]
    s.rigid(baku.Rigid {
        frames: frames,
        fps: fps,
        gravity: [0.0, 0.0, 0.0],
        substeps: substeps,
        iterations: iterations,
    }, bodies)?
    s.save_blend(out, 0u32)?
}
"#;

/// Blood 0.0.26 script for RIGID_STACK_SCRIPT.
const RIGID_STACK_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let gap = baku.arg_f32("gap", 0.0)
    let frames = baku.arg_u32("frames", 24u32)
    let fps = baku.arg_f32("fps", 60.0)
    let substeps = baku.arg_u32("substeps", 10u32)
    let iterations = baku.arg_u32("iterations", 8u32)
    let half = 0.15

    let floor = s.box("Floor", 6.0, 6.0, 0.5)?.at(0.0, 0.0, -0.25)?
    let b0 = s.box("Box0", 0.6, 0.6, 0.3)?.at(0.0, 0.0, half)?
    let b1 = s.box("Box1", 0.6, 0.6, 0.3)?.at(0.0, 0.0, half + 0.3 + gap)?
    let b2 = s.box("Box2", 0.6, 0.6, 0.3)?.at(0.0, 0.0, half + 0.6 + gap * 2.0)?
    let fb = floor.body(0u32, [3.0, 3.0, 0.25], 0.0)
    fb.friction = 0.7
    let body0 = b0.body(0u32, [0.3, 0.3, 0.15], 1.0)
    body0.friction = 0.7
    body0.restitution = 0.0
    body0.linear_damping = 0.0
    body0.angular_damping = 0.0
    let body1 = b1.body(0u32, [0.3, 0.3, 0.15], 1.0)
    body1.friction = 0.7
    body1.restitution = 0.0
    body1.linear_damping = 0.0
    body1.angular_damping = 0.0
    let body2 = b2.body(0u32, [0.3, 0.3, 0.15], 1.0)
    body2.friction = 0.7
    body2.restitution = 0.0
    body2.linear_damping = 0.0
    body2.angular_damping = 0.0
    let bodies: [baku.Body; 4] = [fb, body0, body1, body2]
    s.rigid(baku.Rigid {
        frames: frames,
        fps: fps,
        gravity: [0.0, 0.0, -9.81],
        substeps: substeps,
        iterations: iterations,
    }, bodies)?
    s.save_blend(out, 0u32)?
}
"#;

/// Blood 0.0.26 script for RIGID_MOVING_SCRIPT.
const RIGID_MOVING_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let frames = baku.arg_u32("frames", 20u32)
    let fps = baku.arg_f32("fps", 24.0)
    let rise = baku.arg_f32("rise", 0.4)
    let substeps = baku.arg_u32("substeps", 8u32)
    let iterations = baku.arg_u32("iterations", 6u32)

    let floor = s.mesh("Floor", [-2.0, -2.0, 0.0, 2.0, -2.0, 0.0, 0.0, 2.0, 0.0], [0u32, 1u32, 2u32])?
        .at(0.0, 0.0, 0.0)?
        .key_loc(0u32, 0.0, 0.0, 0.0)?
        .key_loc(frames - 1u32, 0.0, 0.0, rise)?
        .interp(1u32, baku.Interp.Linear)?
    let ball = s.sphere("Ball", 0.2, 20u32)?.at(0.0, 0.0, 0.2)?
    let fb = floor.body(4u32, [1.0, 1.0, 0.05], 0.0)
    fb.friction = 0.4
    let bb = ball.body(1u32, [0.2, 0.0, 0.0], 1.0)
    bb.friction = 0.4
    bb.restitution = 0.0
    let bodies: [baku.Body; 2] = [fb, bb]
    s.rigid(baku.Rigid {
        frames: frames,
        fps: fps,
        gravity: [0.0, 0.0, -9.81],
        substeps: substeps,
        iterations: iterations,
    }, bodies)?
    s.save_blend(out, 0u32)?
}
"#;

/// Blood 0.0.26 script for RIGID_BUDGET_SCRIPT.
const RIGID_BUDGET_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let budget = baku.arg_u32("budget", 1u32)
    let status_out = baku.arg_str("status_out", "")
    let frames = baku.arg_u32("frames", 8u32)
    let floor = s.box("Floor", 4.0, 4.0, 0.2)?.at(0.0, 0.0, -0.1)?
    let ball = s.sphere("Ball", 0.2, 16u32)?.at(0.0, 0.0, 1.0)?
    let fb = floor.body(0u32, [2.0, 2.0, 0.1], 0.0)
    let bb = ball.body(1u32, [0.2, 0.0, 0.0], 1.0)
    let bodies: [baku.Body; 2] = [fb, bb]
    let status: i32 = try {
        s.rigid(baku.Rigid {
            frames: frames,
            fps: 24.0,
            gravity: [0.0, 0.0, -9.81],
            substeps: 4u32,
            iterations: 2u32,
            budget_bytes: budget.to_u64(),
        }, bodies)?
        0i32
    } catch {
        baku.BaError { status } => status,
    }
    let text = "${status}"
    let wrote: bool = try {
        std.sys.Fs.write(status_out, std.bytes.of_str(text))?
        true
    } catch {
        std.sys.IoError { .. } => false
    }
    if !wrote {
        fail baku.BaError { status: baku.BA_IO, said: "cannot write status" }
    }
    s.save_blend(out, 0u32)?
}
"#;

const RIGID_BLEND_BYTES: &[u8] = include_bytes!("../fixtures/rigid.blend");

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn start_daemon(sb: &Sandbox, session: &str, gpu: bool) -> Daemon {
    Daemon::start_in(sb, DaemonOpts::supervised(session).gpu(gpu)).expect("start ba-daemon")
}

fn rigid_fixture_bytes() -> &'static [u8] {
    RIGID_BLEND_BYTES
}

fn write_fixture(sb: &Sandbox) -> String {
    let path = sb
        .write_file("rigid.blend", rigid_fixture_bytes())
        .expect("write rigid fixture");
    path.to_string_lossy().into_owned()
}

fn hash_file(path: &str) -> String {
    file_sha256(Path::new(path)).unwrap_or_else(|e| panic!("sha256 {path}: {e:#}"))
}

fn open_path(sb: &Sandbox, session: &str, path: &str, prop: &str) {
    let out = sb
        .ba_json(session, "session.open", &json!({"path": path}))
        .expect("session.open");
    out.assert_ok(prop);
    let result = out.result().expect("session.open result");
    assert!(
        result["object_count"].as_u64().is_some_and(|n| n >= 1),
        "{prop}: opened blend object_count: {result}"
    );
}

fn open_fixture(sb: &Sandbox, session: &str) -> String {
    let path = write_fixture(sb);
    open_path(sb, session, &path, "P-BB-15-2@open");
    path
}

fn doc_hash(sb: &Sandbox, session: &str, tag: &str) -> String {
    let path = sb.path(format!("doc-{tag}.blend"));
    let ps = path.to_string_lossy().into_owned();
    let out = sb
        .ba_json(session, "session.save", &json!({"path": ps, "copy": true}))
        .expect("session.save");
    out.assert_ok("P-BB-15-2@save");
    hash_file(&ps)
}

struct CliErr {
    code: String,
    exit: i32,
    details: Value,
}

fn observe_cli_err(out: &CmdOut, prop: &str) -> CliErr {
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    assert!(
        !out.success(),
        "{prop}: expected a non-zero exit\n{}",
        out.summary()
    );
    let envelope = out.err_json().unwrap_or_else(|e| {
        panic!(
            "{prop}: stderr is not a JSON error: {e:#}\n{}",
            out.summary()
        )
    });
    let err = envelope.get("error").unwrap_or(&envelope);
    let code = err
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let message = err.get("message").and_then(Value::as_str).unwrap_or("");
    assert!(
        !message.trim().is_empty(),
        "{prop}: empty error message\n{}",
        out.summary()
    );
    assert_ne!(
        code,
        "INTERNAL_ERROR",
        "{prop}: internal error\n{}",
        out.summary()
    );
    let hint = err
        .get("fix_hint")
        .or_else(|| err.get("hint"))
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        !hint.trim().is_empty(),
        "{prop}: missing fix_hint\n{}",
        out.summary()
    );
    CliErr {
        code,
        exit: out.code.unwrap_or(-1),
        details: err.get("details").cloned().unwrap_or(Value::Null),
    }
}

fn expect_cli_err(out: &CmdOut, prop: &str, code: &str, exit: i32) -> Value {
    let observed = observe_cli_err(out, prop);
    assert_eq!(
        observed.code,
        code,
        "{prop}: wrong error code\n{}",
        out.summary()
    );
    assert_eq!(
        observed.exit,
        exit,
        "{prop}: wrong exit code\n{}",
        out.summary()
    );
    observed.details
}

fn run_script(
    sb: &Sandbox,
    session: &str,
    script: &str,
    tag: &str,
    kv: &[(&str, String)],
    extra: &[&str],
) -> String {
    let out_path = sb.path(format!("{tag}.out"));
    let _ = fs::remove_file(&out_path);
    let out_s = out_path.to_string_lossy().into_owned();
    let mut args: Vec<(&str, &str)> = kv.iter().map(|(k, v)| (*k, v.as_str())).collect();
    args.push(("out", out_s.as_str()));
    let out = sb
        .run_blood_args(session, script, extra, &args)
        .unwrap_or_else(|e| panic!("{tag}: run blood failed: {e:#}"));
    out.assert_ok(tag);
    fs::read_to_string(&out_path)
        .unwrap_or_else(|e| panic!("{tag}: read {}: {e}", out_path.display()))
}

fn run_rigid_script(
    sb: &Sandbox,
    session: &str,
    script: &str,
    blend_path: &str,
    prop: &str,
    kv: &[(&str, String)],
) -> String {
    let _ = fs::remove_file(blend_path);
    let mut args: Vec<(&str, &str)> = kv.iter().map(|(k, v)| (*k, v.as_str())).collect();
    args.push(("out", blend_path));
    let out = sb
        .run_blood_args(session, script, &["--reset"], &args)
        .unwrap_or_else(|e| panic!("{prop}: run rigid blood failed: {e:#}"));
    out.assert_ok(prop);
    let bytes = fs::metadata(blend_path)
        .unwrap_or_else(|e| panic!("{prop}: saved blend {blend_path}: {e}"))
        .len();
    assert!(bytes > 0, "{prop}: empty saved blend {blend_path}");
    blend_path.to_owned()
}

fn parse_rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.split_whitespace()
                .map(|tok| {
                    tok.parse::<f64>()
                        .unwrap_or_else(|_| panic!("non-numeric token {tok:?} in {line:?}"))
                })
                .collect()
        })
        .collect()
}

/// Maximum component difference between two unit quaternions, after choosing the
/// equivalent sign. Linear in the error, unlike `2*acos(dot)` which loses precision
/// near identity in f32.
fn quat_component_error(a: Quat, b: Quat) -> f32 {
    let b = if a.dot(b) < 0.0 { -b } else { b };
    (a.x - b.x)
        .abs()
        .max((a.y - b.y).abs())
        .max((a.z - b.z).abs())
        .max((a.w - b.w).abs())
}

fn inspect_rows(sb: &Sandbox, session: &str, objects: &[&str], frames: &[i64]) -> Value {
    let out = sb
        .ba_json(
            session,
            "scene.object_inspect",
            &json!({"objects": objects, "frames": frames}),
        )
        .expect("scene.object_inspect");
    out.assert_ok("scene.object_inspect");
    out.result().expect("scene.object_inspect result")
}

fn row_vec3(rows: &Value, frame_idx: usize, name: &str, key: &str) -> [f64; 3] {
    let objects = rows["frames"][frame_idx]["objects"]
        .as_array()
        .unwrap_or_else(|| panic!("inspect frame {frame_idx} has no objects: {rows}"));
    let row = objects
        .iter()
        .find(|o| o.get("name").and_then(Value::as_str) == Some(name))
        .unwrap_or_else(|| panic!("object {name} missing at frame index {frame_idx}"));
    let values = row[key]
        .as_array()
        .unwrap_or_else(|| panic!("object {name} has no {key}: {row}"));
    assert_eq!(values.len(), 3, "object {name} {key} length");
    [
        values[0].as_f64().unwrap_or(f64::NAN),
        values[1].as_f64().unwrap_or(f64::NAN),
        values[2].as_f64().unwrap_or(f64::NAN),
    ]
}

fn keyed_row<'a>(keyed: &'a [Value], name: &str, prop: &str) -> &'a Value {
    keyed
        .iter()
        .find(|r| r["object"] == name)
        .unwrap_or_else(|| panic!("{prop}: keyed row {name} missing in {keyed:?}"))
}

// ---------------------------------------------------------------------------
// P-BB-15-1 — rigid.presets contract and parameter strictness
// ---------------------------------------------------------------------------

/// P-BB-15-1: `ba rigid presets`, RPC `rigid.presets`, `ba describe` schema and
/// preset acceptance through `rigid.solve` agree on the three presets.
#[test]
fn p_bb_15_1_rigid_presets_contract_cli_rpc_schema() {
    let sb = Sandbox::new("t15-presets").expect("sandbox");
    let daemon = start_daemon(&sb, "t15", false);

    let expected = json!({"presets": ["preview", "balanced", "quality"]});
    let mut client = daemon.client().expect("client");
    let rpc = client
        .ok("rigid.presets", json!({}))
        .expect("rpc rigid.presets");
    assert_eq!(rpc, expected, "P-BB-15-1: RPC rigid.presets result");

    let bare = sb.ba(&["rigid"]).expect("ba rigid");
    bare.assert_ok("P-BB-15-1");
    assert!(
        bare.stdout.starts_with("Usage: ba rigid"),
        "P-BB-15-1: bare usage: {}",
        bare.stdout
    );
    let help = sb
        .ba_session("t15", &["rigid", "solve", "--help"])
        .expect("ba rigid solve --help");
    help.assert_ok("P-BB-15-1");
    assert!(
        help.stdout.starts_with("Usage: ba rigid"),
        "P-BB-15-1: solve help: {}",
        help.stdout
    );
    let cli = sb
        .ba_session("t15", &["rigid", "presets"])
        .expect("ba rigid presets");
    cli.assert_ok("P-BB-15-1");
    assert_eq!(
        cli.result().expect("cli presets json"),
        expected,
        "P-BB-15-1: CLI ba rigid presets result"
    );

    let desc = sb
        .ba(&["describe", "rigid.presets", "--full", "--json"])
        .expect("describe rigid.presets");
    desc.assert_ok("P-BB-15-1");
    let schema = desc.result().expect("describe rigid.presets json");
    let enum_vals = schema["result_schema"]["properties"]["presets"]["items"]["enum"]
        .as_array()
        .expect("presets enum");
    let enum_list: Vec<&str> = enum_vals.iter().filter_map(Value::as_str).collect();
    assert_eq!(
        enum_list,
        ["preview", "balanced", "quality"],
        "P-BB-15-1: describe presets enum"
    );

    let solve_desc = sb
        .ba(&["describe", "rigid.solve", "--full", "--json"])
        .expect("describe rigid.solve");
    solve_desc.assert_ok("P-BB-15-1");
    let solve_schema = solve_desc.result().expect("describe rigid.solve json");
    assert_eq!(
        solve_schema["params_schema"]["properties"]["to_keyframes"]["default"],
        json!(true),
        "P-BB-15-1: rigid.solve to_keyframes default"
    );
    assert_eq!(
        solve_schema["params_schema"]["properties"]["solver"]["default"],
        json!("AUTO"),
        "P-BB-15-1: rigid.solve solver default"
    );
    let solve_enum = solve_schema["params_schema"]["properties"]["rigid_preset"]["enum"]
        .as_array()
        .expect("rigid_preset enum");
    assert_eq!(
        solve_enum
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>(),
        ["preview", "balanced", "quality"],
        "P-BB-15-1: rigid.solve preset enum"
    );

    let _fixture = open_fixture(&sb, "t15");
    let base = doc_hash(&sb, "t15", "presets");
    {
        let bad = sb
            .ba_json(
                "t15",
                "rigid.solve",
                &json!({"frame_start": 1, "frame_end": 2, "rigid_preset": " Quality "}),
            )
            .expect("ba rigid.solve padded preset");
        let _ = expect_cli_err(&bad, "P-BB-15-1", "VALIDATION_ERROR", 2);
    }
    for name in ["preview", "balanced", "quality"] {
        let out = sb
            .ba_json(
                "t15",
                "rigid.solve",
                &json!({"frame_start": 1, "frame_end": 2, "rigid_preset": name}),
            )
            .expect("ba rigid.solve");
        let details = expect_cli_err(&out, "P-BB-15-1", "INVALID_STATE", 5);
        assert_eq!(
            details["engine_gpu"],
            json!(false),
            "P-BB-15-1: preset {name} must reach the GPU gate: {details}"
        );
        assert_eq!(
            doc_hash(&sb, "t15", "presets"),
            base,
            "P-BB-15-1: preset {name} must not mutate the document"
        );
    }
    for params in [
        json!({"frame_start": 1, "frame_end": 2, "rigid_preset": "ultra"}),
        json!({"frame_start": 1, "frame_end": 2, "rigid_preset": 3}),
    ] {
        let out = sb
            .ba_json("t15", "rigid.solve", &params)
            .expect("ba rigid.solve");
        expect_cli_err(&out, "P-BB-15-1", "VALIDATION_ERROR", 2);
        assert_eq!(
            doc_hash(&sb, "t15", "presets"),
            base,
            "P-BB-15-1: bad preset must not mutate the document"
        );
    }
}

/// P-BB-15-1: every non-empty non-object payload to `rigid.presets` is rejected
/// with VALIDATION_ERROR (exit 2) and the empty object always succeeds.
#[test]
fn p_bb_15_1_rigid_presets_param_strictness_property() {
    let sb = Sandbox::new("t15-presets-pbt").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    bb_property(
        "P-BB-15-1",
        14,
        gens::tuple((
            gens::u8_range(0..=5),
            gens::ascii().min_len(1).max_len(8),
            gens::i32_range(-9..=9),
        )),
        |_cx, (kind, name, n)| {
            let key = format!("extra_{name}");
            let params = match kind {
                0 => json!({ key.clone(): n }),
                1 => json!([key.clone(), n]),
                2 => json!(key.clone()),
                3 => json!(n),
                4 => json!(true),
                _ => json!({"rigid_preset": "preview", key.clone(): n}),
            };
            let out = sb
                .ba_json("t15", "rigid.presets", &params)
                .expect("ba rigid.presets");
            expect_cli_err(&out, "P-BB-15-1", "VALIDATION_ERROR", 2);
            let empty = sb
                .ba_json("t15", "rigid.presets", &json!({}))
                .expect("ba rigid.presets {}");
            empty.assert_ok("P-BB-15-1");
            prop_assert_eq!(
                empty.result().expect("rigid.presets result"),
                json!({"presets": ["preview", "balanced", "quality"]})
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-15-2 — fail-closed validation and document atomicity (GPU-free)
// ---------------------------------------------------------------------------

/// P-BB-15-2: invalid `rigid.solve` and `bake.physics` requests return exact error
/// codes/exit statuses and leave the saved document byte-identical.
#[test]
fn p_bb_15_2_fail_closed_validation_and_atomicity() {
    let sb = Sandbox::new("t15-validate").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    let _fixture = open_fixture(&sb, "t15");
    let base_hash = doc_hash(&sb, "t15", "validate");
    let base_rows = inspect_rows(&sb, "t15", &["Ball", "BoxA", "Floor"], &[1, 12]);

    let rigid_cases: [(&Value, &str, i32); 19] = [
        (&json!({"bogus": 1}), "VALIDATION_ERROR", 2),
        (&json!([1, 2]), "VALIDATION_ERROR", 2),
        (&json!("x"), "VALIDATION_ERROR", 2),
        (&json!({"solver": "CPU"}), "VALIDATION_ERROR", 2),
        (&json!({"solver": 3}), "VALIDATION_ERROR", 2),
        (&json!({"solver": "BULLET"}), "INVALID_STATE", 5),
        (&json!({"to_keyframes": false}), "INVALID_STATE", 5),
        (&json!({"to_keyframes": 1}), "VALIDATION_ERROR", 2),
        (&json!({"rigid_preset": "ultra"}), "VALIDATION_ERROR", 2),
        (&json!({"rigid_preset": 3}), "VALIDATION_ERROR", 2),
        (
            &json!({"frame_start": 9, "frame_end": 3}),
            "VALIDATION_ERROR",
            2,
        ),
        (&json!({"frame_step": 0}), "VALIDATION_ERROR", 2),
        (&json!({"frame_step": 1001}), "VALIDATION_ERROR", 2),
        (&json!({"frame_start": -1048575}), "VALIDATION_ERROR", 2),
        (&json!({"frame_end": 1048575}), "VALIDATION_ERROR", 2),
        (&json!({"kind": "FLUID"}), "VALIDATION_ERROR", 2),
        (&json!({"objects": ["Nope"]}), "INVALID_STATE", 5),
        (&json!({"objects": ["Floor"]}), "INVALID_STATE", 5),
        (
            &json!({"frame_start": 1, "frame_end": 12, "rigid_preset": "preview"}),
            "INVALID_STATE",
            5,
        ),
    ];
    for (params, code, exit) in rigid_cases {
        let out = sb
            .ba_json("t15", "rigid.solve", params)
            .expect("ba rigid.solve");
        expect_cli_err(&out, "P-BB-15-2", code, exit);
        assert_eq!(
            doc_hash(&sb, "t15", "validate"),
            base_hash,
            "P-BB-15-2: rigid.solve {params} mutated the document"
        );
    }

    let bake_cases: [(&Value, &str, i32); 7] = [
        (&json!({"kind": "RIGIDBODY"}), "INVALID_STATE", 5),
        (
            &json!({"kind": "RIGID_BODY", "to_keyframes": true}),
            "INVALID_STATE",
            5,
        ),
        (
            &json!({"kind": "RIGIDBODY", "to_keyframes": true, "objects": ["Floor"]}),
            "INVALID_STATE",
            5,
        ),
        (
            &json!({"kind": "FLUID", "to_keyframes": true}),
            "VALIDATION_ERROR",
            2,
        ),
        (
            &json!({"kind": "RIGIDBODY", "to_keyframes": true, "gpu_fluid": {}}),
            "VALIDATION_ERROR",
            2,
        ),
        (&json!({"kind": "BOGUS"}), "VALIDATION_ERROR", 2),
        (
            &json!({"kind": "RIGIDBODY", "to_keyframes": true, "rigid_preset": "ultra"}),
            "VALIDATION_ERROR",
            2,
        ),
    ];
    for (params, code, exit) in bake_cases {
        let out = sb
            .ba_json("t15", "bake.physics", params)
            .expect("ba bake.physics");
        expect_cli_err(&out, "P-BB-15-2", code, exit);
        assert_eq!(
            doc_hash(&sb, "t15", "validate"),
            base_hash,
            "P-BB-15-2: bake.physics {params} mutated the document"
        );
    }

    // Structured details: object filter, passive-only rejection, GPU gate.
    let out = sb
        .ba_json("t15", "rigid.solve", &json!({"objects": ["Floor"]}))
        .expect("rigid.solve Floor");
    let details = expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    assert_eq!(
        details["requested_objects"],
        json!(["Floor"]),
        "P-BB-15-2: requested_objects detail"
    );
    assert_eq!(
        details["rigidbody_world_objects"],
        json!(["Floor", "BoxA", "BoxB", "Ball", "Pusher"]),
        "P-BB-15-2: rigidbody_world_objects detail"
    );
    let out = sb
        .ba_json(
            "t15",
            "rigid.solve",
            &json!({"frame_start": 1, "frame_end": 12}),
        )
        .expect("rigid.solve valid");
    let details = expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    assert_eq!(
        details["solver"],
        json!("GPU"),
        "P-BB-15-2: GPU gate solver detail"
    );
    assert_eq!(
        details["engine_gpu"],
        json!(false),
        "P-BB-15-2: GPU gate engine_gpu detail"
    );

    assert_eq!(
        doc_hash(&sb, "t15", "validate"),
        base_hash,
        "P-BB-15-2: all failures must preserve the document"
    );
    let after_rows = inspect_rows(&sb, "t15", &["Ball", "BoxA", "Floor"], &[1, 12]);
    assert_eq!(
        after_rows, base_rows,
        "P-BB-15-2: inspection rows changed after failed requests"
    );

    // Factory scene (no RigidBodyWorld) fails closed with INVALID_STATE.
    let reset = sb
        .ba_json("t15", "session.reset", &json!({}))
        .expect("session.reset");
    reset.assert_ok("P-BB-15-2");
    let factory_hash = doc_hash(&sb, "t15", "factory");
    for params in [
        json!({}),
        json!({"frame_start": 1, "frame_end": 4}),
        json!({"solver": "GPU", "rigid_preset": "balanced"}),
    ] {
        let out = sb
            .ba_json("t15", "rigid.solve", &params)
            .expect("factory rigid.solve");
        let details = expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
        assert_eq!(
            details["rigidbody_world_objects"],
            json!([]),
            "P-BB-15-2: factory world objects detail"
        );
        assert_eq!(
            doc_hash(&sb, "t15", "factory"),
            factory_hash,
            "P-BB-15-2: factory request mutated the document"
        );
    }
    let out = sb
        .ba_json(
            "t15",
            "bake.physics",
            &json!({"kind": "RIGIDBODY", "to_keyframes": true}),
        )
        .expect("factory bake.physics");
    expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    assert_eq!(
        doc_hash(&sb, "t15", "factory"),
        factory_hash,
        "P-BB-15-2: factory bake.physics mutated the document"
    );
}

/// P-BB-15-2: validation precedence across shrinkable frame/preset/solver/keyframe
/// combinations matches the documented fail-closed contract and never mutates the document.
#[test]
fn p_bb_15_2_validation_precedence_property() {
    let sb = Sandbox::new("t15-validate-pbt").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    let _fixture = open_fixture(&sb, "t15");
    let base = doc_hash(&sb, "t15", "pbt");
    bb_property(
        "P-BB-15-2",
        12,
        gens::tuple((
            gens::i32_range(-2..=14),
            gens::i32_range(-2..=14),
            gens::constant_from(vec![0i64, 1, 2, 4, 1000, 1001]),
            gens::u8_range(0..=3),
            gens::u8_range(0..=3),
            gens::bool(),
        )),
        |_cx, (start, end, step, preset, solver, keyed)| {
            let preset_names = ["preview", "balanced", "quality", "ultra"];
            let solver_names = ["AUTO", "GPU", "BULLET", "CPU"];
            let frames_bad = end < start || !(1..=1000).contains(&step);
            let preset_bad = preset >= 3;
            let solver_bad = solver >= 3;
            let (expected_code, expected_exit) = if frames_bad || preset_bad || solver_bad {
                ("VALIDATION_ERROR", 2)
            } else {
                ("INVALID_STATE", 5)
            };
            let params = json!({
                "frame_start": start,
                "frame_end": end,
                "frame_step": step,
                "rigid_preset": preset_names[usize::from(preset)],
                "solver": solver_names[usize::from(solver)],
                "to_keyframes": keyed,
            });
            let out = sb
                .ba_json("t15", "rigid.solve", &params)
                .expect("rigid.solve");
            expect_cli_err(&out, "P-BB-15-2", expected_code, expected_exit);
            prop_assert_eq!(
                doc_hash(&sb, "t15", "pbt"),
                base.clone(),
                "invalid rigid.solve mutated the document"
            );
        },
    )
    .check();
}

/// P-BB-15-2: CLI group routing and flag mapping for `ba rigid solve` against the
/// rigid fixture in a GPU-free session.
#[test]
fn p_bb_15_2_cli_rigid_solve_flag_routing() {
    let sb = Sandbox::new("t15-cli-rigid").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    let _fixture = open_fixture(&sb, "t15");
    let base = doc_hash(&sb, "t15", "cli");

    let out = sb
        .ba_session(
            "t15",
            &[
                "rigid",
                "solve",
                "--frame_start",
                "1",
                "--frame_end",
                "4",
                "--rigid_preset",
                "preview",
            ],
        )
        .expect("ba rigid solve");
    let details = expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    assert_eq!(
        details["solver"],
        json!("GPU"),
        "P-BB-15-2: CLI valid request GPU gate"
    );
    assert_eq!(
        details["engine_gpu"],
        json!(false),
        "P-BB-15-2: CLI engine_gpu detail"
    );

    let out = sb
        .ba_session(
            "t15",
            &[
                "rigid",
                "solve",
                "--objects",
                "BoxA",
                "--frame_start",
                "1",
                "--frame_end",
                "2",
            ],
        )
        .expect("ba rigid solve BoxA");
    let details = expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    assert_eq!(
        details["solver"],
        json!("GPU"),
        "P-BB-15-2: CLI --objects BoxA reaches GPU gate"
    );

    let out = sb
        .ba_session(
            "t15",
            &[
                "rigid",
                "solve",
                "--objects",
                "Floor",
                "--frame_start",
                "1",
                "--frame_end",
                "2",
            ],
        )
        .expect("ba rigid solve Floor");
    let details = expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    assert_eq!(
        details["requested_objects"],
        json!(["Floor"]),
        "P-BB-15-2: CLI --objects Floor detail"
    );
    assert_eq!(
        details["rigidbody_world_objects"],
        json!(["Floor", "BoxA", "BoxB", "Ball", "Pusher"]),
        "P-BB-15-2: CLI world objects detail"
    );

    let out = sb
        .ba_session("t15", &["rigid", "solve", "--solver", "BULLET"])
        .expect("ba rigid solve BULLET");
    expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    let out = sb
        .ba_session("t15", &["rigid", "solve", "--solver", "CPU"])
        .expect("ba rigid solve CPU");
    expect_cli_err(&out, "P-BB-15-2", "VALIDATION_ERROR", 2);
    let out = sb
        .ba_session("t15", &["rigid", "solve", "--to_keyframes", "false"])
        .expect("ba rigid solve to_keyframes false");
    expect_cli_err(&out, "P-BB-15-2", "INVALID_STATE", 5);
    let out = sb
        .ba_session(
            "t15",
            &["rigid", "solve", "--frame_start", "9", "--frame_end", "3"],
        )
        .expect("ba rigid solve bad range");
    expect_cli_err(&out, "P-BB-15-2", "VALIDATION_ERROR", 2);
    let out = sb
        .ba_session("t15", &["rigid", "solve", "--rigid_preset", "ultra"])
        .expect("ba rigid solve ultra");
    expect_cli_err(&out, "P-BB-15-2", "VALIDATION_ERROR", 2);

    assert_eq!(
        doc_hash(&sb, "t15", "cli"),
        base,
        "P-BB-15-2: CLI rigid.solve failures mutated the document"
    );
}

// ---------------------------------------------------------------------------
// P-BB-15-3..5 — pure CPU Links solver through bindings/blood/links.blood
// ---------------------------------------------------------------------------

/// P-BB-15-3: a Links body dropped under gravity falls to the collider floor,
/// rests on it within 8 mm without tunneling or NaN, and reports floor contact.
#[test]
fn p_bb_15_3_links_gravity_drop_and_floor_contact() {
    let sb = Sandbox::new("t15-links-drop").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    bb_property(
        "P-BB-15-3",
        8,
        gens::tuple((
            gens::f32_range(0.6..=1.8),
            gens::f32_range(0.08..=0.2),
            gens::u32_range(4..=14),
            gens::f32_range(0.0..=0.8),
            gens::f32_range(6.0..=14.0),
        )),
        |_cx, (z0, radius, substeps, damping, gravity)| {
            let kv = [
                ("z0", format!("{z0:.6}")),
                ("radius", format!("{radius:.6}")),
                ("frames", "36".to_string()),
                ("substeps", substeps.to_string()),
                ("dt", "0.041666668".to_string()),
                ("damping", format!("{damping:.6}")),
                ("gravity", format!("{gravity:.6}")),
                ("friction", "0.6".to_string()),
            ];
            let text = run_script(&sb, "t15", LINKS_DROP_SCRIPT, "P-BB-15-3-drop", &kv, &[]);
            let rows = parse_rows(&text);
            prop_assert_eq!(rows.len(), 36);
            let mut last_z = f64::from(z0);
            for (i, row) in rows.iter().enumerate() {
                prop_assert_eq!(row.len(), 7);
                prop_assert!(
                    row.iter().all(|v| v.is_finite()),
                    "non-finite row {i}: {row:?}"
                );
                let z = row[2];
                prop_assert!(
                    row[0].abs() < 1e-3 && row[1].abs() < 1e-3,
                    "lateral drift at {i}: {row:?}"
                );
                prop_assert!(
                    z <= last_z + 1e-3,
                    "body rose at frame {i}: {last_z} -> {z}"
                );
                prop_assert!(
                    z >= f64::from(radius) - 0.01,
                    "body tunneled below floor at frame {i}: z={z} r={radius}"
                );
                last_z = z;
            }
            let last = &rows[35];
            prop_assert!(
                (last[2] - f64::from(radius)).abs() < 0.008,
                "body did not rest on floor: z={} r={radius}",
                last[2]
            );
            prop_assert!(last[3] < 0.5, "resting speed too high: {}", last[3]);
            prop_assert!(
                rows.iter().any(|r| r[6] >= 1.0),
                "no floor contact reported"
            );
            prop_assert!(
                last[4].abs() <= 0.01,
                "penetration stat too high: {}",
                last[4]
            );
            prop_assert!(
                (rows[35][2] - rows[27][2]).abs() < 0.01,
                "resting body still moving"
            );
        },
    )
    .check();
}

/// P-BB-15-4: a cone joint enforces swing and twist limits under gravity and spin
/// for every shrinkable limit/spin combination, while remaining active.
#[test]
fn p_bb_15_4_links_cone_joint_limits_property() {
    let sb = Sandbox::new("t15-links-joint").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    bb_property(
        "P-BB-15-4",
        6,
        gens::tuple((
            gens::f32_range(0.15..=0.7),
            gens::f32_range(0.08..=0.45),
            gens::f32_range(3.5..=7.0),
        )),
        |_cx, (max_swing, max_twist, spin)| {
            let kv = [
                ("mode", "limited".to_string()),
                ("frames", "48".to_string()),
                ("substeps", "24".to_string()),
                ("dt", "0.041666668".to_string()),
                ("gravity", "9.81".to_string()),
                ("max_swing", format!("{max_swing:.6}")),
                ("max_twist", format!("{max_twist:.6}")),
                ("spin", format!("{spin:.6}")),
            ];
            let text = run_script(&sb, "t15", LINKS_JOINT_SCRIPT, "P-BB-15-4-joint", &kv, &[]);
            let rows = parse_rows(&text);
            prop_assert_eq!(rows.len(), 48);
            let mut max_seen_swing = 0.0f64;
            let mut max_seen_twist = 0.0f64;
            for (i, row) in rows.iter().enumerate() {
                prop_assert_eq!(row.len(), 9);
                prop_assert!(
                    row.iter().all(|v| v.is_finite()),
                    "non-finite row {i}: {row:?}"
                );
                let q = Quat::from_xyzw(row[3] as f32, row[4] as f32, row[5] as f32, row[6] as f32)
                    .normalize();
                prop_assert!(q.is_finite(), "non-finite quaternion at {i}");
                let swing = f64::from((q * Vec3::Z).z.clamp(-1.0, 1.0).acos());
                let mut qn = q;
                if qn.w < 0.0 {
                    qn = -qn;
                }
                let twist = f64::from((2.0 * qn.z.atan2(qn.w)).abs());
                max_seen_swing = max_seen_swing.max(swing);
                max_seen_twist = max_seen_twist.max(twist);
                prop_assert!(
                    swing <= f64::from(max_swing) + 0.03,
                    "swing {swing} exceeded {max_swing} at frame {i}"
                );
                prop_assert!(
                    twist <= f64::from(max_twist) + 0.03,
                    "twist {twist} exceeded {max_twist} at frame {i}"
                );
            }
            prop_assert!(
                max_seen_swing > 0.05,
                "cone joint never swung: {max_seen_swing}"
            );
            prop_assert!(
                max_seen_twist > 0.05,
                "cone twist never moved: {max_seen_twist}"
            );
        },
    )
    .check();
}

/// P-BB-15-4: zero cone limits lock the body to its rest frame; PI limits let it
/// swing freely under gravity.
#[test]
fn p_bb_15_4_links_cone_locked_and_free_modes() {
    let sb = Sandbox::new("t15-links-cone-modes").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);

    let locked = run_script(
        &sb,
        "t15",
        LINKS_JOINT_SCRIPT,
        "P-BB-15-4-locked",
        &[
            ("mode", "locked".to_string()),
            ("frames", "48".to_string()),
            ("gravity", "9.81".to_string()),
        ],
        &[],
    );
    let locked_rows = parse_rows(&locked);
    assert_eq!(locked_rows.len(), 48, "P-BB-15-4: locked frames");
    for (i, row) in locked_rows.iter().enumerate() {
        let q =
            Quat::from_xyzw(row[3] as f32, row[4] as f32, row[5] as f32, row[6] as f32).normalize();
        let angle = f64::from(2.0 * q.w.abs().clamp(0.0, 1.0).acos());
        assert!(
            angle < 0.08,
            "P-BB-15-4: locked cone rotated {angle} rad at frame {i}"
        );
    }

    let free = run_script(
        &sb,
        "t15",
        LINKS_JOINT_SCRIPT,
        "P-BB-15-4-free",
        &[
            ("mode", "free".to_string()),
            ("frames", "48".to_string()),
            ("gravity", "9.81".to_string()),
        ],
        &[],
    );
    let free_rows = parse_rows(&free);
    assert_eq!(free_rows.len(), 48, "P-BB-15-4: free frames");
    let mut max_swing = 0.0f64;
    for row in &free_rows {
        let q =
            Quat::from_xyzw(row[3] as f32, row[4] as f32, row[5] as f32, row[6] as f32).normalize();
        let swing = f64::from((q * Vec3::Z).z.clamp(-1.0, 1.0).acos());
        max_swing = max_swing.max(swing);
    }
    assert!(
        max_swing > 0.5,
        "P-BB-15-4: free cone did not swing: {max_swing}"
    );
}

/// P-BB-15-5: `Links.speed` moves the body COM by v*dt and rotates it by omega*dt
/// from an arbitrary start pose, and `Links.pose` resets velocity and pose to rest.
#[test]
fn p_bb_15_5_links_speed_and_pose_reset_kinematics() {
    let sb = Sandbox::new("t15-links-kin").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    bb_property(
        "P-BB-15-5",
        7,
        gens::tuple((
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-1.5..=1.5),
            gens::f32_range(-2.0..=2.0),
        )),
        |_cx, (vx, vy, vz, yaw, spin)| {
            let q0 = Quat::from_rotation_z(yaw);
            let kv = [
                ("mode", "speed".to_string()),
                ("vx", format!("{vx:.6}")),
                ("vy", format!("{vy:.6}")),
                ("vz", format!("{vz:.6}")),
                ("wx", "0.0".to_string()),
                ("wy", format!("{spin:.6}")),
                ("wz", "0.0".to_string()),
                ("qx", format!("{:.6}", q0.x)),
                ("qy", format!("{:.6}", q0.y)),
                ("qz", format!("{:.6}", q0.z)),
                ("qw", format!("{:.6}", q0.w)),
            ];
            let text = run_script(&sb, "t15", LINKS_KIN_SCRIPT, "P-BB-15-5-kin", &kv, &[]);
            let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
            prop_assert_eq!(lines.len(), 2);
            let speed_vals: Vec<f64> = lines[0]
                .split_whitespace()
                .skip(1)
                .map(|t| t.parse::<f64>().expect("number"))
                .collect();
            let reset_vals: Vec<f64> = lines[1]
                .split_whitespace()
                .skip(1)
                .map(|t| t.parse::<f64>().expect("number"))
                .collect();
            prop_assert_eq!(speed_vals.len(), 7);
            prop_assert_eq!(reset_vals.len(), 7);
            prop_assert!(speed_vals.iter().all(|v| v.is_finite()));
            prop_assert!(reset_vals.iter().all(|v| v.is_finite()));

            let com = Vec3::new(0.1, -0.2, 0.3);
            let origin0 = Vec3::new(0.2, -0.1, 0.0);
            let v = Vec3::new(vx, vy, vz);
            let w = Vec3::new(0.0, spin, 0.0);
            let q1 = if w.length() > 1e-6 {
                Quat::from_axis_angle(w.normalize(), w.length()) * q0
            } else {
                q0
            };
            let com0 = origin0 + q0 * com;
            let com1 = com0 + v;
            let origin1 = com1 - q1 * com;
            let got = Vec3::new(
                speed_vals[0] as f32,
                speed_vals[1] as f32,
                speed_vals[2] as f32,
            );
            prop_assert!(
                (got - origin1).length() < 2e-4,
                "speed moved body to {got:?}, expected {origin1:?}"
            );
            let q_got = Quat::from_xyzw(
                speed_vals[3] as f32,
                speed_vals[4] as f32,
                speed_vals[5] as f32,
                speed_vals[6] as f32,
            )
            .normalize();
            let q_error = quat_component_error(q_got, q1);
            prop_assert!(q_error < 1e-5, "speed rotation error {q_error}");
            prop_assert!(
                reset_vals[0].abs() < 1e-4
                    && reset_vals[1].abs() < 1e-4
                    && reset_vals[2].abs() < 1e-4,
                "pose reset position {:?}",
                &reset_vals[..3]
            );
            let qr = Quat::from_xyzw(
                reset_vals[3] as f32,
                reset_vals[4] as f32,
                reset_vals[5] as f32,
                reset_vals[6] as f32,
            )
            .normalize();
            let qr_error = quat_component_error(qr, Quat::IDENTITY);
            prop_assert!(
                qr_error < 1e-5,
                "pose reset rotation {qr:?} error {qr_error}"
            );
        },
    )
    .check();
}

/// P-BB-15-5: linear damping shortens travel and reduces speed while frictionless
/// motion preserves v*dt, and an explicit pose reset clears residual velocity.
#[test]
fn p_bb_15_5_links_impulse_damping_and_reset() {
    let sb = Sandbox::new("t15-links-damp").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    let run_damping = |damping: &str| -> Vec<Vec<f64>> {
        let kv = [
            ("mode", "damping".to_string()),
            ("damping", damping.to_string()),
            ("vx", "1.5".to_string()),
            ("frames", "24".to_string()),
            ("dt", "0.041666668".to_string()),
            ("substeps", "4".to_string()),
        ];
        parse_rows(&run_script(
            &sb,
            "t15",
            LINKS_KIN_SCRIPT,
            "P-BB-15-5-damp",
            &kv,
            &[],
        ))
    };
    let free = run_damping("0.0");
    let damped = run_damping("0.8");
    assert_eq!(free.len(), 24, "P-BB-15-5: free damping trace frames");
    assert_eq!(damped.len(), 24, "P-BB-15-5: damped trace frames");
    for (i, row) in free.iter().enumerate() {
        assert_eq!(row.len(), 2, "P-BB-15-5: trace row {i} columns");
        assert!(
            row.iter().all(|v| v.is_finite()),
            "P-BB-15-5: non-finite row {i}"
        );
        let expected_x = 1.5 * ((i + 1) as f64) / 24.0;
        assert!(
            (row[0] - expected_x).abs() < 0.02 * expected_x + 0.005,
            "P-BB-15-5: frictionless impulse x={} expected ~{expected_x} at step {}",
            row[0],
            i + 1
        );
    }
    let free_disp = free[23][0];
    let damped_disp = damped[23][0];
    assert!(damped_disp > 0.0, "P-BB-15-5: damped body did not move");
    assert!(
        damped_disp < free_disp * 0.9,
        "P-BB-15-5: damping did not shorten travel: {damped_disp} vs {free_disp}"
    );
    assert!(
        damped[23][1] < free[23][1],
        "P-BB-15-5: damping did not reduce speed: {} vs {}",
        damped[23][1],
        free[23][1]
    );
    let mut prev = 0.0;
    for row in &damped {
        assert!(
            row[0] >= prev - 1e-4,
            "P-BB-15-5: damped body moved backwards"
        );
        prev = row[0];
    }

    let text = run_script(
        &sb,
        "t15",
        LINKS_KIN_SCRIPT,
        "P-BB-15-5-reset",
        &[("mode", "reset".to_string()), ("frames", "1".to_string())],
        &[],
    );
    let reset_vals: Vec<f64> = text
        .split_whitespace()
        .skip(1)
        .map(|t| t.parse::<f64>().expect("number"))
        .collect();
    assert_eq!(reset_vals.len(), 7, "P-BB-15-5: reset pose columns");
    assert!(
        reset_vals[0].abs() < 1e-4 && reset_vals[1].abs() < 1e-4 && reset_vals[2].abs() < 1e-4,
        "P-BB-15-5: reset position {reset_vals:?}"
    );
    let qr = Quat::from_xyzw(
        reset_vals[3] as f32,
        reset_vals[4] as f32,
        reset_vals[5] as f32,
        reset_vals[6] as f32,
    )
    .normalize();
    let qr_error = quat_component_error(qr, Quat::IDENTITY);
    assert!(
        qr_error < 1e-5,
        "P-BB-15-5: reset rotation {qr:?} error {qr_error}"
    );
}

/// P-BB-15-5: named body pairs conserve total linear momentum and never tunnel.
#[test]
fn p_bb_15_5_links_pair_momentum_and_no_tunnel() {
    let sb = Sandbox::new("t15-links-pair").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    let kv = [
        ("frames", "6".to_string()),
        ("dt", "0.041666668".to_string()),
        ("substeps", "24".to_string()),
        ("v0", "1.5".to_string()),
        ("v1", "-0.5".to_string()),
    ];
    let text = run_script(&sb, "t15", LINKS_PAIR_SCRIPT, "P-BB-15-5-pair", &kv, &[]);
    let rows = parse_rows(&text);
    assert_eq!(rows.len(), 6, "P-BB-15-5: pair frames");
    let com0 = (1.0 * -0.15 + 2.0 * 0.15) / 3.0;
    let v_cm = (1.0 * 1.5 + 2.0 * -0.5) / 3.0;
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), 6, "P-BB-15-5: pair row {i} columns");
        assert!(
            row.iter().all(|v| v.is_finite()),
            "P-BB-15-5: non-finite pair row {i}"
        );
        assert!(
            row[1].abs() < 0.02 && row[2].abs() < 0.02,
            "P-BB-15-5: first ball left x axis: {row:?}"
        );
        assert!(
            row[4].abs() < 0.02 && row[5].abs() < 0.02,
            "P-BB-15-5: second ball left x axis: {row:?}"
        );
        let t = (i + 1) as f64 / 24.0;
        let expected_com = com0 + v_cm * t;
        let got_com = (row[0] + 2.0 * row[3]) / 3.0;
        assert!(
            (got_com - expected_com).abs() < 3e-3,
            "P-BB-15-5: pair COM {got_com} expected {expected_com} at step {}",
            i + 1
        );
    }
    let last = &rows[5];
    let dist =
        ((last[3] - last[0]).powi(2) + (last[4] - last[1]).powi(2) + (last[5] - last[2]).powi(2))
            .sqrt();
    assert!(
        dist > 0.19,
        "P-BB-15-5: pair balls tunneled: distance {dist}"
    );
}

const RAGDOLL_BODIES: [([f32; 3], [f32; 3], f32); 8] = [
    ([0.0, 0.0, -0.06], [0.0, 0.0, 0.06], 0.06),
    ([0.0, 0.0, -0.17], [0.0, 0.0, 0.17], 0.07),
    ([0.0, 0.0, -0.10], [0.0, 0.0, 0.10], 0.055),
    ([0.06, 0.0, 0.14], [-0.06, 0.0, -0.14], 0.04),
    ([0.02, 0.0, 0.13], [-0.02, 0.0, -0.13], 0.035),
    ([0.005, 0.0, 0.19], [-0.005, 0.0, -0.19], 0.05),
    ([0.005, 0.0, 0.19], [-0.005, 0.0, -0.19], 0.045),
    ([0.0, -0.06, 0.0], [0.0, 0.06, 0.0], 0.04),
];

/// P-BB-15-4: an 8-body articulated ragdoll with cone/hinge joints and pairs falls
/// under gravity, rests on the floor within 2 mm, stays finite/bounded, and is
/// byte-deterministic across identical runs.
#[test]
fn p_bb_15_4_links_ragdoll_rests_and_is_deterministic() {
    let sb = Sandbox::new("t15-links-ragdoll").expect("sandbox");
    let _daemon = start_daemon(&sb, "t15", false);
    let kv = [
        ("frames", "120".to_string()),
        ("substeps", "24".to_string()),
        ("dt", "0.041666668".to_string()),
        ("gravity", "9.81".to_string()),
        ("impulse", "0.15".to_string()),
    ];
    let first = run_script(&sb, "t15", LINKS_RAGDOLL_SCRIPT, "P-BB-15-4-rag1", &kv, &[]);
    let second = run_script(&sb, "t15", LINKS_RAGDOLL_SCRIPT, "P-BB-15-4-rag2", &kv, &[]);
    assert_eq!(
        first, second,
        "P-BB-15-4: identical Links runs must be byte-identical"
    );

    let stats_len = 120usize;
    let lines: Vec<&str> = first.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        stats_len + 8,
        "P-BB-15-4: expected 120 stats + 8 pose lines"
    );
    let mut max_speed = 0.0f64;
    for (i, line) in lines[..stats_len].iter().enumerate() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(
            parts.first().copied(),
            Some("s"),
            "P-BB-15-4: stats tag at line {i}: {line}"
        );
        assert_eq!(parts.len(), 5, "P-BB-15-4: stats columns at line {i}");
        let vals: Vec<f64> = parts[1..]
            .iter()
            .map(|t| t.parse::<f64>().expect("stat"))
            .collect();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "P-BB-15-4: non-finite stats at {i}: {vals:?}"
        );
        max_speed = max_speed.max(vals[0]);
        assert!(
            vals[1].abs() < 0.01,
            "P-BB-15-4: penetration stat {} at {i}",
            vals[1]
        );
        assert!(vals[3] >= 0.0, "P-BB-15-4: negative contacts at {i}");
    }
    assert!(
        max_speed < 30.0,
        "P-BB-15-4: energy explosion, max speed {max_speed}"
    );

    let mut min_clearance = f64::INFINITY;
    for (bi, line) in lines[stats_len..].iter().enumerate() {
        let vals: Vec<f64> = line
            .split_whitespace()
            .map(|t| t.parse::<f64>().expect("pose"))
            .collect();
        assert_eq!(vals.len(), 7, "P-BB-15-4: pose row {bi} columns");
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "P-BB-15-4: non-finite pose {bi}: {vals:?}"
        );
        let origin = Vec3::new(vals[0] as f32, vals[1] as f32, vals[2] as f32);
        let q = Quat::from_xyzw(
            vals[3] as f32,
            vals[4] as f32,
            vals[5] as f32,
            vals[6] as f32,
        )
        .normalize();
        assert!(
            origin.z > -0.1 && origin.z < 3.0,
            "P-BB-15-4: body {bi} z out of bounds: {origin:?}"
        );
        assert!(
            origin.x.abs() < 5.0 && origin.y.abs() < 5.0,
            "P-BB-15-4: body {bi} xy out of bounds: {origin:?}"
        );
        let (a, b, radius) = RAGDOLL_BODIES[bi];
        for local in [Vec3::from_array(a), Vec3::from_array(b)] {
            let world = origin + q * local;
            min_clearance = min_clearance.min(f64::from(world.z - radius));
        }
    }
    assert!(
        min_clearance > -0.002,
        "P-BB-15-4: ragdoll penetration {} mm",
        -min_clearance * 1000.0
    );
    assert!(
        min_clearance < 0.03,
        "P-BB-15-4: ragdoll never reached the ground, clearance {min_clearance}"
    );
    let last_stats: Vec<&str> = lines[stats_len - 1].split_whitespace().collect();
    let last_pen: f64 = last_stats[2].parse().expect("penetration");
    assert!(
        last_pen.abs() < 0.003,
        "P-BB-15-4: final penetration {last_pen}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-15-6..10 — GPU rigid solver through Blood Scene.rigid and daemon rigid.solve
// ---------------------------------------------------------------------------

/// P-BB-15-6: free fall follows z(t) = z0 - 0.5*g*t^2 for box and sphere shapes,
/// any mass, gravity, frame count and substep count; static bodies stay fixed.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_15_6_free_fall_gravity_trajectory() {
    require_gpu("P-BB-15-6");
    let sb = Sandbox::new_gpu("t15-gpu-ff").expect("gpu sandbox");
    let _daemon = start_daemon(&sb, "g15", true);
    bb_property(
        "P-BB-15-6",
        4,
        gens::tuple((
            gens::f32_range(2.0..=4.0),
            gens::f32_range(6.0..=12.0),
            gens::u32_range(8..=12),
            gens::u32_range(4..=8),
            gens::u32_range(0..=1),
            gens::f32_range(1.0..=3.0),
        )),
        |_cx, (z0, g, frames, substeps, shape, mass)| {
            let blend = sb.path("ff.blend").to_string_lossy().into_owned();
            let kv = [
                ("z0", format!("{z0:.6}")),
                ("g", format!("{g:.6}")),
                ("frames", frames.to_string()),
                ("fps", "60.0".to_string()),
                ("substeps", substeps.to_string()),
                ("iterations", "4".to_string()),
                ("shape", shape.to_string()),
                ("mass", format!("{mass:.6}")),
                ("half", "0.2".to_string()),
            ];
            run_rigid_script(&sb, "g15", RIGID_FREEFALL_SCRIPT, &blend, "P-BB-15-6", &kv);
            open_path(&sb, "g15", &blend, "P-BB-15-6");
            let frame_list: Vec<i64> = (0..i64::from(frames)).collect();
            let rows = inspect_rows(&sb, "g15", &["Mover", "Anchor"], &frame_list);
            prop_assert_eq!(
                rows["frames"].as_array().map(Vec::len),
                Some(frames as usize)
            );
            let z0f = f64::from(z0);
            let gf = f64::from(g);
            let mut last_z = z0f;
            for k in 0..frames as usize {
                let mover = row_vec3(&rows, k, "Mover", "location");
                let anchor = row_vec3(&rows, k, "Anchor", "location");
                prop_assert!(
                    mover.iter().all(|v| v.is_finite()) && anchor.iter().all(|v| v.is_finite())
                );
                prop_assert!(
                    mover[0].abs() <= 1e-3 && mover[1].abs() <= 1e-3,
                    "free fall drifted horizontally at {k}: {mover:?}"
                );
                prop_assert!(
                    mover[2] <= last_z + 1e-4,
                    "free fall rose at {k}: {last_z} -> {}",
                    mover[2]
                );
                last_z = mover[2];
                prop_assert!(
                    (anchor[0] - 4.0).abs() <= 1e-4
                        && (anchor[1] - 1.0).abs() <= 1e-4
                        && (anchor[2] - z0f).abs() <= 1e-4,
                    "static body moved at {k}: {anchor:?}"
                );
            }
            let first = row_vec3(&rows, 0, "Mover", "location");
            prop_assert!(
                (first[2] - z0f).abs() <= 1e-4,
                "start pose changed: {first:?} vs z0 {z0}"
            );
            let t = f64::from(frames - 1) / 60.0;
            let expected_z = z0f - 0.5 * gf * t * t;
            let tolerance = 0.02 + 0.01 * gf * t * t;
            let final_z = row_vec3(&rows, frames as usize - 1, "Mover", "location")[2];
            prop_assert!(
                (final_z - expected_z).abs() <= tolerance,
                "free-fall height {final_z} vs {expected_z} tol {tolerance}"
            );
        },
    )
    .check();
}

/// P-BB-15-7: restitution rebounds with apex r + e^2*drop, stays below release
/// height and never tunnels through the floor; e=0 rests, higher e rebounds higher.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_15_7_restitution_bounce_apex() {
    require_gpu("P-BB-15-7");
    let sb = Sandbox::new_gpu("t15-gpu-bounce").expect("gpu sandbox");
    let _daemon = start_daemon(&sb, "g15", true);
    bb_property(
        "P-BB-15-7",
        4,
        gens::tuple((
            gens::f32_range(0.35..=0.6),
            gens::f32_range(0.45..=0.9),
            gens::u32_range(6..=10),
        )),
        |_cx, (drop, e, substeps)| {
            let radius = 0.2f64;
            let blend = sb.path("bounce.blend").to_string_lossy().into_owned();
            let kv = [
                ("radius", format!("{radius:.6}")),
                ("drop", format!("{drop:.6}")),
                ("restitution", format!("{e:.6}")),
                ("frames", "24".to_string()),
                ("fps", "24.0".to_string()),
                ("substeps", substeps.to_string()),
                ("iterations", "6".to_string()),
            ];
            run_rigid_script(&sb, "g15", RIGID_BOUNCE_SCRIPT, &blend, "P-BB-15-7", &kv);
            open_path(&sb, "g15", &blend, "P-BB-15-7");
            let frame_list: Vec<i64> = (0..24).collect();
            let rows = inspect_rows(&sb, "g15", &["Ball"], &frame_list);
            let zs: Vec<f64> = (0..24)
                .map(|k| row_vec3(&rows, k, "Ball", "location")[2])
                .collect();
            prop_assert!(zs.iter().all(|z| z.is_finite()));
            let drop_f = f64::from(drop);
            let e_f = f64::from(e);
            prop_assert!(
                (zs[0] - (radius + drop_f)).abs() <= 1e-3,
                "start pose {}",
                zs[0]
            );
            for (k, z) in zs.iter().enumerate() {
                prop_assert!(
                    *z >= radius - 0.004,
                    "ball tunneled below floor top at {k}: z={z} r={radius}"
                );
            }
            let impact = ((2.0 * drop_f / 9.81).sqrt() * 24.0).ceil() as usize;
            prop_assert!(
                impact < 23,
                "drop too high for frame budget: impact {impact}"
            );
            prop_assert!(
                zs[impact] <= radius + 0.15,
                "ball never reached the floor: z={} at impact {impact}",
                zs[impact]
            );
            let apex = zs[impact..]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let expected_apex = radius + e_f * e_f * drop_f;
            prop_assert!(
                (apex - expected_apex).abs() <= 0.05,
                "restitution {e}: apex {apex} vs {expected_apex}"
            );
            prop_assert!(
                apex <= radius + drop_f + 0.05,
                "restitution {e} gained energy: apex {apex}"
            );
        },
    )
    .check();

    let run_case = |drop: &str, e: &str, tag: &str| -> Vec<f64> {
        let blend = sb
            .path(format!("bounce-{tag}.blend"))
            .to_string_lossy()
            .into_owned();
        let kv = [
            ("radius", "0.2".to_string()),
            ("drop", drop.to_string()),
            ("restitution", e.to_string()),
            ("frames", "24".to_string()),
            ("fps", "24.0".to_string()),
            ("substeps", "8".to_string()),
            ("iterations", "6".to_string()),
        ];
        run_rigid_script(&sb, "g15", RIGID_BOUNCE_SCRIPT, &blend, "P-BB-15-7", &kv);
        open_path(&sb, "g15", &blend, "P-BB-15-7");
        let frame_list: Vec<i64> = (0..24).collect();
        let rows = inspect_rows(&sb, "g15", &["Ball"], &frame_list);
        (0..24)
            .map(|k| row_vec3(&rows, k, "Ball", "location")[2])
            .collect()
    };
    let impact = ((2.0 * 0.5 / 9.81_f64).sqrt() * 24.0).ceil() as usize;
    let dead = run_case("0.5", "0.0", "dead");
    let dead_apex = dead[impact..]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        dead_apex <= 0.2 + 0.08,
        "P-BB-15-7: zero restitution bounced too high: {dead_apex}"
    );
    let low = run_case("0.45", "0.3", "low");
    let high = run_case("0.45", "0.85", "high");
    let apex = |zs: &[f64]| {
        zs[impact..]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    };
    assert!(
        apex(&high) > apex(&low) + 0.1,
        "P-BB-15-7: restitution did not raise apex: low {} high {}",
        apex(&low),
        apex(&high)
    );
}

/// P-BB-15-7: Coulomb friction shortens a slide to locked rest, frictionless
/// motion preserves v*t, and elastic balls conserve momentum, swap velocity and
/// never tunnel.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_15_7_friction_slide_and_elastic_pair() {
    require_gpu("P-BB-15-7");
    let sb = Sandbox::new_gpu("t15-gpu-slide").expect("gpu sandbox");
    let _daemon = start_daemon(&sb, "g15", true);
    let slide = |mu: &str, tag: &str| -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let blend = sb
            .path(format!("slide-{tag}.blend"))
            .to_string_lossy()
            .into_owned();
        let kv = [
            ("mu", mu.to_string()),
            ("vx", "2.0".to_string()),
            ("frames", "15".to_string()),
            ("fps", "24.0".to_string()),
            ("substeps", "10".to_string()),
            ("iterations", "8".to_string()),
        ];
        run_rigid_script(&sb, "g15", RIGID_SLIDE_SCRIPT, &blend, "P-BB-15-7", &kv);
        open_path(&sb, "g15", &blend, "P-BB-15-7");
        let frame_list: Vec<i64> = (0..15).collect();
        let rows = inspect_rows(&sb, "g15", &["Slider", "Rester"], &frame_list);
        let sliders: Vec<[f64; 3]> = (0..15)
            .map(|k| row_vec3(&rows, k, "Slider", "location"))
            .collect();
        let resters: Vec<[f64; 3]> = (0..15)
            .map(|k| row_vec3(&rows, k, "Rester", "location"))
            .collect();
        (sliders, resters)
    };
    let (free_slider, free_rester) = slide("0.0", "free");
    let (slide_slider, slide_rester) = slide("0.6", "fric");
    for k in 0..15 {
        assert!(
            free_slider[k][2] >= 0.08 && slide_slider[k][2] >= 0.08,
            "P-BB-15-7: box sank through floor at frame {k}: {:?} / {:?}",
            free_slider[k],
            slide_slider[k]
        );
        assert!(
            (free_rester[k][0] - 2.0).abs() < 0.03
                && free_rester[k][1].abs() < 0.03
                && (free_rester[k][2] - 0.1).abs() < 0.05,
            "P-BB-15-7: resting box crept on frictionless floor: {:?}",
            free_rester[k]
        );
        assert!(
            (slide_rester[k][0] - 2.0).abs() < 0.03
                && slide_rester[k][1].abs() < 0.03
                && (slide_rester[k][2] - 0.1).abs() < 0.05,
            "P-BB-15-7: resting box crept on friction floor: {:?}",
            slide_rester[k]
        );
    }
    let free_disp = free_slider[14][0] - (-2.0);
    let expected_free = 2.0 * (14.0 / 24.0);
    assert!(
        (free_disp - expected_free).abs() <= 0.03 * expected_free + 0.02,
        "P-BB-15-7: frictionless slide {free_disp} expected ~{expected_free}"
    );
    let slide_disp = slide_slider[14][0] - (-2.0);
    assert!(
        slide_disp > 0.02,
        "P-BB-15-7: friction box never moved: {slide_disp}"
    );
    assert!(
        slide_disp < free_disp * 0.85,
        "P-BB-15-7: friction 0.6 did not shorten slide: {slide_disp} vs {free_disp}"
    );
    let creep = (slide_slider[14][0] - slide_slider[10][0]).abs();
    assert!(
        creep < 0.015,
        "P-BB-15-7: friction box still creeping: {creep}"
    );

    let blend = sb.path("pair.blend").to_string_lossy().into_owned();
    let kv = [
        ("frames", "17".to_string()),
        ("fps", "60.0".to_string()),
        ("speed", "1.0".to_string()),
        ("radius", "0.2".to_string()),
        ("substeps", "8".to_string()),
        ("iterations", "8".to_string()),
    ];
    run_rigid_script(&sb, "g15", RIGID_PAIR_SCRIPT, &blend, "P-BB-15-7", &kv);
    open_path(&sb, "g15", &blend, "P-BB-15-7");
    let frame_list: Vec<i64> = (0..17).collect();
    let rows = inspect_rows(&sb, "g15", &["Left", "Right"], &frame_list);
    let xs_l: Vec<f64> = (0..17)
        .map(|k| row_vec3(&rows, k, "Left", "location")[0])
        .collect();
    let xs_r: Vec<f64> = (0..17)
        .map(|k| row_vec3(&rows, k, "Right", "location")[0])
        .collect();
    for k in 0..17 {
        assert!(
            xs_l[k].is_finite() && xs_r[k].is_finite(),
            "P-BB-15-7: non-finite pair x at frame {k}"
        );
        assert!(
            (xs_l[k] + xs_r[k]).abs() < 1e-3,
            "P-BB-15-7: momentum sum at frame {k}: {} + {}",
            xs_l[k],
            xs_r[k]
        );
        assert!(
            xs_r[k] - xs_l[k] >= 0.38,
            "P-BB-15-7: elastic balls tunneled at frame {k}: {}",
            xs_r[k] - xs_l[k]
        );
    }
    let v_l = (xs_l[16] - xs_l[15]) * 60.0;
    let v_r = (xs_r[16] - xs_r[15]) * 60.0;
    assert!(
        (v_l + 1.0).abs() < 0.1,
        "P-BB-15-7: left elastic velocity {v_l}"
    );
    assert!(
        (v_r - 1.0).abs() < 0.1,
        "P-BB-15-7: right elastic velocity {v_r}"
    );
}

/// P-BB-15-8: a three-box stack settles on the floor preserving order, height,
/// upright rotation and lateral position without interpenetration or collapse.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_15_8_box_stack_stability_property() {
    require_gpu("P-BB-15-8");
    let sb = Sandbox::new_gpu("t15-gpu-stack").expect("gpu sandbox");
    let _daemon = start_daemon(&sb, "g15", true);
    bb_property(
        "P-BB-15-8",
        3,
        gens::tuple((
            gens::f32_range(0.0..=0.015),
            gens::u32_range(8..=12),
            gens::u32_range(8..=12),
        )),
        |_cx, (gap, substeps, iterations)| {
            let blend = sb.path("stack.blend").to_string_lossy().into_owned();
            let kv = [
                ("gap", format!("{gap:.6}")),
                ("frames", "24".to_string()),
                ("fps", "60.0".to_string()),
                ("substeps", substeps.to_string()),
                ("iterations", iterations.to_string()),
            ];
            run_rigid_script(&sb, "g15", RIGID_STACK_SCRIPT, &blend, "P-BB-15-8", &kv);
            open_path(&sb, "g15", &blend, "P-BB-15-8");
            let frame_list: Vec<i64> = (0..24).collect();
            let rows = inspect_rows(&sb, "g15", &["Box0", "Box1", "Box2"], &frame_list);
            let half = 0.15f64;
            for k in 0..24 {
                for name in ["Box0", "Box1", "Box2"] {
                    let p = row_vec3(&rows, k, name, "location");
                    prop_assert!(
                        p.iter().all(|v| v.is_finite()),
                        "non-finite {name} at {k}: {p:?}"
                    );
                    prop_assert!(
                        p[2] >= half - 0.06,
                        "{name} sank below the floor at {k}: {p:?}"
                    );
                    prop_assert!(
                        p[0].abs() < 0.15 && p[1].abs() < 0.15,
                        "{name} slid apart at {k}: {p:?}"
                    );
                    let rot = row_vec3(&rows, k, name, "rotation_euler");
                    prop_assert!(
                        rot.iter().all(|v| v.abs() < 0.15),
                        "{name} tipped at {k}: {rot:?}"
                    );
                }
            }
            let b0 = row_vec3(&rows, 23, "Box0", "location");
            let b1 = row_vec3(&rows, 23, "Box1", "location");
            let b2 = row_vec3(&rows, 23, "Box2", "location");
            prop_assert!(
                b1[2] > b0[2] + 0.8 * half,
                "stack collapsed 0-1: {b0:?} {b1:?}"
            );
            prop_assert!(
                b2[2] > b1[2] + 0.8 * half,
                "stack collapsed 1-2: {b1:?} {b2:?}"
            );
            let initial_top = half + 0.6 + 2.0 * f64::from(gap);
            prop_assert!(
                b2[2] >= initial_top - 0.12 && b2[2] <= initial_top + 0.05,
                "stack top {b2:?} vs initial {initial_top}"
            );
        },
    )
    .check();
}

/// P-BB-15-8: a keyframed moving MESH collider (triangle plane) lifts a resting
/// sphere without tunneling and keeps it on top through the motion.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_15_8_moving_mesh_collider_lift() {
    require_gpu("P-BB-15-8");
    let sb = Sandbox::new_gpu("t15-gpu-moving").expect("gpu sandbox");
    let _daemon = start_daemon(&sb, "g15", true);
    let blend = sb.path("moving.blend").to_string_lossy().into_owned();
    let kv = [
        ("frames", "20".to_string()),
        ("fps", "24.0".to_string()),
        ("rise", "0.4".to_string()),
        ("substeps", "8".to_string()),
        ("iterations", "6".to_string()),
    ];
    run_rigid_script(&sb, "g15", RIGID_MOVING_SCRIPT, &blend, "P-BB-15-8", &kv);
    open_path(&sb, "g15", &blend, "P-BB-15-8");
    let frame_list: Vec<i64> = (0..20).collect();
    let rows = inspect_rows(&sb, "g15", &["Ball", "Floor"], &frame_list);
    let radius = 0.2f64;
    let mut final_ball = 0.0;
    let mut final_floor = 0.0;
    for k in 0..20 {
        let floor_z = row_vec3(&rows, k, "Floor", "location")[2];
        let ball = row_vec3(&rows, k, "Ball", "location");
        assert!(
            floor_z.is_finite() && ball.iter().all(|v| v.is_finite()),
            "P-BB-15-8: non-finite at frame {k}"
        );
        assert!(
            ball[2] >= floor_z + radius - 0.02,
            "P-BB-15-8: ball tunneled through moving mesh collider at frame {k}: ball {ball:?} floor z={floor_z}"
        );
        assert!(
            ball[0].abs() < 0.1 && ball[1].abs() < 0.1,
            "P-BB-15-8: ball drifted off the moving collider: {ball:?}"
        );
        final_ball = ball[2];
        final_floor = floor_z;
    }
    assert!(
        final_ball >= radius + 0.4 - 0.02,
        "P-BB-15-8: ball was not lifted by the moving collider: final {final_ball} floor {final_floor}"
    );
    assert!(
        final_ball > 0.2 + 0.25,
        "P-BB-15-8: ball barely moved: {final_ball}"
    );
}

/// P-BB-15-9: daemon `rigid.solve` on the rigid fixture returns the exact keying
/// contract, plays free fall, reopens identically, is document-deterministic,
/// supports step/filter sampling with LINEAR keys, and fails closed afterwards.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_15_9_rigid_solve_keying_save_reopen_and_determinism() {
    require_gpu("P-BB-15-9");
    let prop = "P-BB-15-9";
    let sb = Sandbox::new_gpu("t15-gpu-solve").expect("gpu sandbox");
    let _daemon = start_daemon(&sb, "g15", true);
    let fixture = write_fixture(&sb);
    open_path(&sb, "g15", &fixture, prop);

    let base_ball = inspect_rows(&sb, "g15", &["Ball"], &[1, 12]);
    let start_z = row_vec3(&base_ball, 0, "Ball", "location")[2];
    let base_hash = doc_hash(&sb, "g15", "solve-base");

    let params = json!({"frame_start": 1, "frame_end": 12, "rigid_preset": "preview"});
    let out = sb
        .ba_json("g15", "rigid.solve", &params)
        .expect("rigid.solve");
    out.assert_ok(prop);
    let result = out.result().expect("rigid.solve result");
    assert_eq!(result["count"], 1, "{prop}: count");
    assert_eq!(result["solver"], "GPU", "{prop}: solver");
    assert_eq!(result["rigid_preset"], "preview", "{prop}: preset");
    assert_eq!(result["frame_start"], 1, "{prop}: frame_start");
    assert_eq!(result["frame_end"], 12, "{prop}: frame_end");
    assert_eq!(result["frame_step"], 1, "{prop}: frame_step");
    assert_eq!(result["keyed_frames"], 12, "{prop}: keyed_frames");
    assert_eq!(result["total_frames"], 12, "{prop}: total_frames");
    assert_eq!(result["keys_inserted"], 228, "{prop}: keys_inserted");
    assert_eq!(
        result["requested_objects"],
        json!([]),
        "{prop}: requested_objects"
    );
    assert_eq!(
        result["baked"][0]["kind"], "RIGIDBODY",
        "{prop}: baked kind"
    );
    assert_eq!(
        result["baked"][0]["objects"],
        json!(["Floor", "BoxA", "BoxB", "Ball", "Pusher"]),
        "{prop}: baked objects"
    );
    let keyed = result["keyed"].as_array().expect("keyed rows");
    assert_eq!(keyed.len(), 3, "{prop}: keyed row count");
    assert_eq!(
        keyed_row(keyed, "BoxA", prop)["rotation_mode"],
        "XYZ",
        "{prop}: BoxA rotation_mode"
    );
    assert_eq!(
        keyed_row(keyed, "BoxA", prop)["channels"],
        6,
        "{prop}: BoxA channels"
    );
    assert_eq!(
        keyed_row(keyed, "BoxA", prop)["keys"],
        72,
        "{prop}: BoxA keys"
    );
    assert_eq!(
        keyed_row(keyed, "BoxB", prop)["rotation_mode"],
        "XYZ",
        "{prop}: BoxB rotation_mode"
    );
    assert_eq!(
        keyed_row(keyed, "BoxB", prop)["channels"],
        6,
        "{prop}: BoxB channels"
    );
    assert_eq!(
        keyed_row(keyed, "Ball", prop)["rotation_mode"],
        "QUATERNION",
        "{prop}: Ball rotation_mode"
    );
    assert_eq!(
        keyed_row(keyed, "Ball", prop)["channels"],
        7,
        "{prop}: Ball channels"
    );
    assert_eq!(
        keyed_row(keyed, "BoxB", prop)["keys"],
        72,
        "{prop}: BoxB keys"
    );
    assert_eq!(
        keyed_row(keyed, "Ball", prop)["keys"],
        84,
        "{prop}: Ball keys"
    );
    let total: u64 = keyed.iter().map(|r| r["keys"].as_u64().unwrap_or(0)).sum();
    assert_eq!(
        total,
        result["keys_inserted"].as_u64().unwrap_or(0),
        "{prop}: keys_inserted arithmetic"
    );

    let solved_path = sb.path("solved1.blend").to_string_lossy().into_owned();
    let save = sb
        .ba_json(
            "g15",
            "session.save",
            &json!({"path": solved_path, "copy": true}),
        )
        .expect("save solved");
    save.assert_ok(prop);
    let solved_hash = hash_file(&solved_path);
    assert_ne!(
        solved_hash, base_hash,
        "{prop}: solve must change the saved document"
    );

    let frames: Vec<i64> = (1..=12).collect();
    let solved_rows = inspect_rows(&sb, "g15", &["Ball"], &frames);
    let mut prev = f64::INFINITY;
    for k in 0..12 {
        let z = row_vec3(&solved_rows, k, "Ball", "location")[2];
        assert!(
            z.is_finite(),
            "{prop}: non-finite Ball z at frame {}",
            k + 1
        );
        assert!(
            z <= prev + 1e-6,
            "{prop}: Ball rose at frame {}: {prev} -> {z}",
            k + 1
        );
        assert!(
            z > 0.45,
            "{prop}: Ball fell through the floor at frame {}: {z}",
            k + 1
        );
        prev = z;
    }
    let frame1_z = row_vec3(&solved_rows, 0, "Ball", "location")[2];
    assert!(
        (frame1_z - start_z).abs() < 1e-4,
        "{prop}: frame 1 pose changed: {frame1_z} vs {start_z}"
    );
    let frame12_z = row_vec3(&solved_rows, 11, "Ball", "location")[2];
    let fallen = start_z - frame12_z;
    assert!(
        (fallen - 1.03).abs() < 0.12,
        "{prop}: free-fall drop {fallen} expected ~1.03 m"
    );

    let out = sb
        .ba_json(
            "g15",
            "rigid.solve",
            &json!({"frame_start": 1, "frame_end": 6}),
        )
        .expect("re-solve");
    expect_cli_err(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        doc_hash(&sb, "g15", "after-resolve"),
        solved_hash,
        "{prop}: failed re-solve mutated the document"
    );

    open_path(&sb, "g15", &solved_path, prop);
    let reopened_rows = inspect_rows(&sb, "g15", &["Ball"], &frames);
    for k in 0..12 {
        let a = row_vec3(&solved_rows, k, "Ball", "location");
        let b = row_vec3(&reopened_rows, k, "Ball", "location");
        for axis in 0..3 {
            assert!(
                (a[axis] - b[axis]).abs() < 1e-6,
                "{prop}: reopened Ball differs at frame {} axis {axis}: {a:?} vs {b:?}",
                k + 1
            );
        }
    }

    open_path(&sb, "g15", &fixture, prop);
    let out = sb
        .ba_json("g15", "rigid.solve", &params)
        .expect("second solve");
    out.assert_ok(prop);
    let solved2 = sb.path("solved2.blend").to_string_lossy().into_owned();
    let save2 = sb
        .ba_json(
            "g15",
            "session.save",
            &json!({"path": solved2, "copy": true}),
        )
        .expect("save solved2");
    save2.assert_ok(prop);
    assert_eq!(
        hash_file(&solved2),
        solved_hash,
        "{prop}: identical scene must save identical bytes"
    );

    open_path(&sb, "g15", &fixture, prop);
    let filter_params =
        json!({"objects": ["BoxA"], "frame_start": 2, "frame_end": 10, "frame_step": 4});
    let out = sb
        .ba_json("g15", "rigid.solve", &filter_params)
        .expect("filter solve");
    out.assert_ok(prop);
    let result = out.result().expect("filter result");
    assert_eq!(result["keyed_frames"], 3, "{prop}: step keyed_frames");
    assert_eq!(result["keys_inserted"], 18, "{prop}: step keys_inserted");
    assert_eq!(
        result["requested_objects"],
        json!(["BoxA"]),
        "{prop}: requested_objects"
    );
    let keyed = result["keyed"].as_array().expect("filter keyed rows");
    assert_eq!(keyed.len(), 1, "{prop}: filtered keyed row count");
    assert_eq!(keyed[0]["object"], "BoxA", "{prop}: filtered body");
    assert_eq!(keyed[0]["channels"], 6, "{prop}: filtered channels");
    let box_frames: Vec<i64> = (2..=10).collect();
    let box_rows = inspect_rows(&sb, "g15", &["BoxA"], &box_frames);
    let zs: Vec<f64> = (0..9)
        .map(|k| row_vec3(&box_rows, k, "BoxA", "location")[2])
        .collect();
    assert!(
        zs[0] > zs[4] && zs[4] > zs[8],
        "{prop}: BoxA not falling in steps: {zs:?}"
    );
    for (first, last) in [(0usize, 4usize), (4usize, 8usize)] {
        for step in 1..4 {
            let line = zs[first] + (zs[last] - zs[first]) * (step as f64) / 4.0;
            assert!(
                (zs[first + step] - line).abs() < 1e-3,
                "{prop}: keys are not LINEAR between {first} and {last} at offset {step}: {zs:?}"
            );
        }
    }

    open_path(&sb, "g15", &fixture, prop);
    let before = doc_hash(&sb, "g15", "range");
    let out = sb
        .ba_json(
            "g15",
            "rigid.solve",
            &json!({"frame_start": 1, "frame_end": 20000}),
        )
        .expect("range solve");
    let details = expect_cli_err(&out, prop, "INVALID_STATE", 5);
    assert_eq!(
        details["frames"], 20000,
        "{prop}: range rejection details {details}"
    );
    assert_eq!(
        doc_hash(&sb, "g15", "range"),
        before,
        "{prop}: rejected range solve mutated the document"
    );
}

/// P-BB-15-10: Blood `Rigid.budget_bytes` enforces solver limits before solving:
/// a 1-byte budget fails with BA_ENGINE (5) and writes no keys, while the 1 GiB
/// default solves the same scene.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_15_10_scene_rigid_budget_rejection() {
    require_gpu("P-BB-15-10");
    let sb = Sandbox::new_gpu("t15-gpu-budget").expect("gpu sandbox");
    let _daemon = start_daemon(&sb, "g15", true);
    let run = |budget: &str, tag: &str| -> (i32, String) {
        let blend = sb
            .path(format!("budget-{tag}.blend"))
            .to_string_lossy()
            .into_owned();
        let status_path = sb.path(format!("status-{tag}.txt"));
        let _ = fs::remove_file(&status_path);
        let status_s = status_path.to_string_lossy().into_owned();
        let kv = [
            ("budget", budget.to_string()),
            ("status_out", status_s.clone()),
            ("frames", "8".to_string()),
        ];
        run_rigid_script(&sb, "g15", RIGID_BUDGET_SCRIPT, &blend, "P-BB-15-10", &kv);
        let status: i32 = fs::read_to_string(&status_path)
            .expect("status file")
            .trim()
            .parse()
            .expect("status integer");
        (status, blend)
    };
    let (tiny_status, tiny_blend) = run("1", "tiny");
    assert_eq!(
        tiny_status, 5,
        "P-BB-15-10: tiny budget must report BA_ENGINE (5)"
    );
    open_path(&sb, "g15", &tiny_blend, "P-BB-15-10");
    let tiny_rows = inspect_rows(&sb, "g15", &["Ball"], &[0, 4]);
    let tiny_start = row_vec3(&tiny_rows, 0, "Ball", "location")[2];
    let tiny_later = row_vec3(&tiny_rows, 1, "Ball", "location")[2];
    assert!(
        (tiny_start - 1.0).abs() < 1e-3 && (tiny_later - 1.0).abs() < 1e-3,
        "P-BB-15-10: rejected budget wrote keys: z0={tiny_start} z4={tiny_later}"
    );

    let (ok_status, ok_blend) = run("1073741824", "ok");
    assert_eq!(ok_status, 0, "P-BB-15-10: 1 GiB budget must solve");
    open_path(&sb, "g15", &ok_blend, "P-BB-15-10");
    let ok_rows = inspect_rows(&sb, "g15", &["Ball"], &[0, 4]);
    let ok_start = row_vec3(&ok_rows, 0, "Ball", "location")[2];
    let ok_later = row_vec3(&ok_rows, 1, "Ball", "location")[2];
    assert!(
        (ok_start - 1.0).abs() < 1e-3,
        "P-BB-15-10: solved frame 0 z={ok_start}"
    );
    assert!(
        ok_later.is_finite() && ok_later < 1.0 - 0.05,
        "P-BB-15-10: valid budget did not simulate: z4={ok_later}"
    );
}
