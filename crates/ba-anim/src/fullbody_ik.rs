//! Pure-Rust full-body humanoid IK with floor pinning, center-of-mass balance,
//! hard biomechanical joint-angle constraints and graded forearm twist distribution.
//!
//! All positions are Blender Z-up world metres and all quaternions are
//! `[x, y, z, w]`. The solver is deterministic, allocation-light and intended to
//! run inside the animation daemon's interactive drag path.

use anyhow::{Result, anyhow, bail, ensure};
use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::time::Instant;

const FLOOR_EPS: f32 = 0.08;

/// Maximum anatomical elbow flexion (1-DOF hinge: `0°..145°`).
pub const ELBOW_MAX_FLEX_RAD: f32 = 145.0 * std::f32::consts::PI / 180.0;
/// Maximum anatomical knee flexion (1-DOF hinge: `0°..150°`).
pub const KNEE_MAX_FLEX_RAD: f32 = 150.0 * std::f32::consts::PI / 180.0;
/// Wrist flexion/extension bounds (`-60°..+70°`).
pub const WRIST_MIN_FLEX_RAD: f32 = -60.0 * std::f32::consts::PI / 180.0;
pub const WRIST_MAX_FLEX_RAD: f32 = 70.0 * std::f32::consts::PI / 180.0;
/// Wrist radial/ulnar deviation bounds (`-25°..+30°`).
pub const WRIST_MIN_DEV_RAD: f32 = -25.0 * std::f32::consts::PI / 180.0;
pub const WRIST_MAX_DEV_RAD: f32 = 30.0 * std::f32::consts::PI / 180.0;
/// Local carpal axial roll bounds (`-15°..+15°`).
pub const WRIST_MAX_LOCAL_ROLL_RAD: f32 = 15.0 * std::f32::consts::PI / 180.0;
/// Maximum forearm pronation/supination distributed across twist helpers (`-75°..+75°`).
pub const FOREARM_MAX_TWIST_RAD: f32 = 75.0 * std::f32::consts::PI / 180.0;

fn default_iters() -> usize {
    10
}

fn deg(d: f32) -> f32 {
    d.to_radians()
}

/// Semantic humanoid joint role independent of the source rig's naming scheme.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum HumanoidRole {
    Pelvis,
    Spine,
    Spine1,
    Chest,
    Neck,
    Head,
    LShoulder,
    LUpperArm,
    LForearm,
    LHand,
    RShoulder,
    RUpperArm,
    RForearm,
    RHand,
    LThigh,
    LShin,
    LFoot,
    LToe,
    RThigh,
    RShin,
    RFoot,
    RToe,
}

fn normalize_bone_token(name: &str) -> String {
    let mut normalized = name.trim().to_ascii_lowercase();
    if let Some((_, tail)) = normalized.rsplit_once(':') {
        normalized = tail.to_string();
    }
    if let Some((_, tail)) = normalized.rsplit_once('|') {
        normalized = tail.to_string();
    }
    normalized.replace([' ', '-'], "_")
}

impl HumanoidRole {
    /// Recognize MHR, Mixamo, UE Manny/Quinn and generic humanoid bone names.
    pub fn from_bone_name(name: &str) -> Option<Self> {
        let s = normalize_bone_token(name);
        let role = match s.as_str() {
            // Pelvis / root of the body.
            "pelvis" | "hips" | "hip" | "c_hip" | "c_pelvis" | "root" | "body_world" => {
                Self::Pelvis
            }

            // Spine chain.
            "spine" | "spine_0" | "spine_01" | "c_spine0" => Self::Spine,
            "spine1" | "spine_1" | "spine_02" | "c_spine1" => Self::Spine1,
            "spine2" | "spine_2" | "spine_03" | "spine3" | "chest" | "c_spine2" | "c_spine3" => {
                Self::Chest
            }
            "neck" | "neck_01" | "c_neck" => Self::Neck,
            "head" | "head_01" | "c_head" => Self::Head,

            // Left arm.
            "l_clavicle" | "clavicle_l" | "l_shoulder" | "leftshoulder" | "left_shoulder"
            | "shoulder_l" => Self::LShoulder,
            "l_uparm" | "upperarm_l" | "leftarm" | "left_arm" | "l_arm" | "l_upper_arm"
            | "l_upperarm" | "upper_arm_l" => Self::LUpperArm,
            "l_lowarm" | "lowerarm_l" | "leftforearm" | "left_forearm" | "l_forearm"
            | "l_lower_arm" | "l_lowerarm" | "forearm_l" => Self::LForearm,
            "l_wrist" | "hand_l" | "lefthand" | "left_hand" | "l_hand" | "wrist_l" => Self::LHand,

            // Right arm.
            "r_clavicle" | "clavicle_r" | "r_shoulder" | "rightshoulder" | "right_shoulder"
            | "shoulder_r" => Self::RShoulder,
            "r_uparm" | "upperarm_r" | "rightarm" | "right_arm" | "r_arm" | "r_upper_arm"
            | "r_upperarm" | "upper_arm_r" => Self::RUpperArm,
            "r_lowarm" | "lowerarm_r" | "rightforearm" | "right_forearm" | "r_forearm"
            | "r_lower_arm" | "r_lowerarm" | "forearm_r" => Self::RForearm,
            "r_wrist" | "hand_r" | "righthand" | "right_hand" | "r_hand" | "wrist_r" => Self::RHand,

            // Left leg.
            "l_upleg" | "thigh_l" | "leftupleg" | "left_thigh" | "left_upleg" | "l_thigh"
            | "l_upper_leg" | "upperleg_l" => Self::LThigh,
            "l_lowleg" | "calf_l" | "leftleg" | "left_leg" | "left_shin" | "l_shin"
            | "l_lower_leg" | "shin_l" | "lowerleg_l" => Self::LShin,
            "l_ankle" | "foot_l" | "leftfoot" | "left_foot" | "l_foot" | "ankle_l" => Self::LFoot,
            "l_ball" | "ball_l" | "lefttoebase" | "left_toe_base" | "lefttoe_end"
            | "left_toe_end" | "l_toe" | "toe_l" | "l_toebase" | "toebase_l" => Self::LToe,

            // Right leg.
            "r_upleg" | "thigh_r" | "rightupleg" | "right_thigh" | "right_upleg" | "r_thigh"
            | "r_upper_leg" | "upperleg_r" => Self::RThigh,
            "r_lowleg" | "calf_r" | "rightleg" | "right_leg" | "right_shin" | "r_shin"
            | "r_lower_leg" | "shin_r" | "lowerleg_r" => Self::RShin,
            "r_ankle" | "foot_r" | "rightfoot" | "right_foot" | "r_foot" | "ankle_r" => Self::RFoot,
            "r_ball" | "ball_r" | "righttoebase" | "right_toe_base" | "righttoe_end"
            | "right_toe_end" | "r_toe" | "toe_r" | "r_toebase" | "toebase_r" => Self::RToe,

            _ => return None,
        };
        Some(role)
    }
}

/// One input joint with its parent-relative transform and optional rest-pose transform.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct JointInput {
    pub id: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub role: Option<HumanoidRole>,
    pub local_pos: [f32; 3],
    pub local_rot: [f32; 4],
    /// Optional bind/rest parent-relative translation; defaults to `local_pos`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest_local_pos: Option<[f32; 3]>,
    /// Optional bind/rest parent-relative quaternion; defaults to `local_rot`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest_local_rot: Option<[f32; 4]>,
}

/// How a pinned joint is allowed to move.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum PinMode {
    #[default]
    Floor,
    World,
}

/// A world-space constraint that keeps a joint on the floor or at a fixed point.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PinConstraint {
    pub joint_id: String,
    #[serde(default)]
    pub mode: PinMode,
    pub target_pos: [f32; 3],
    #[serde(default)]
    pub target_rot: Option<[f32; 4]>,
}

/// Interactive drag handle mode.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DragMode {
    Pull,
    Rotate,
}

/// The joint currently dragged by the viewport gizmo.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DragTarget {
    pub joint_id: String,
    pub mode: DragMode,
    #[serde(default)]
    pub target_pos: Option<[f32; 3]>,
    #[serde(default)]
    pub target_rot: Option<[f32; 4]>,
}

/// Full-body IK solve request.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FullBodyIkRequest {
    pub joints: Vec<JointInput>,
    #[serde(default)]
    pub drag: Option<DragTarget>,
    #[serde(default)]
    pub pins: Vec<PinConstraint>,
    #[serde(default)]
    pub balance: bool,
    #[serde(default)]
    pub floor_z: f32,
    #[serde(default = "default_iters")]
    pub iterations: usize,
}

/// One solved joint in both local and world space.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SolvedJoint {
    pub id: String,
    pub local_pos: [f32; 3],
    pub local_rot: [f32; 4],
    pub world_pos: [f32; 3],
    pub world_rot: [f32; 4],
}

/// Full-body IK solve result.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FullBodyIkResult {
    pub joints: Vec<SolvedJoint>,
    pub com: [f32; 3],
    pub support_distance: f32,
    pub max_pin_error: f32,
    pub solve_us: u64,
}

#[derive(Clone, Copy, Debug)]
struct HingeSpec {
    mid: usize,
    /// Unit 1-DOF hinge axis in rest-world coordinates (`+theta` = anatomical flexion).
    h_rest: Vec3,
    /// Unit hinge axis expressed in `root`'s local bone frame.
    h_in_root: Vec3,
    /// Distal bone unit vector projected into the plane perpendicular to `h_rest`.
    f_plane: Vec3,
    /// Rest-pose pre-bend flexion angle in `[0, max_flex]`.
    theta_rest: f32,
    /// Maximum anatomical flexion angle (`145°` elbow, `150°` knee).
    max_flex: f32,
}

#[derive(Clone, Copy, Debug)]
struct SwingTwistSpec {
    e_twist: Vec3,
    e_swing1: Vec3,
    e_swing2: Vec3,
    min_swing1: f32,
    max_swing1: f32,
    min_swing2: f32,
    max_swing2: f32,
    min_twist: f32,
    max_twist: f32,
}

#[derive(Clone, Copy, Debug)]
struct TwistHelper {
    idx: usize,
    alpha: f32,
}

#[derive(Clone, Debug)]
struct ForearmChain {
    fore: usize,
    hand: usize,
    wrist_spec: SwingTwistSpec,
    /// Helpers sorted in topological parent-before-child order (`(parent_helper_pos, TwistHelper)`).
    helpers: Vec<(Option<usize>, TwistHelper)>,
    /// True when at least one twist helper is an ancestor of `hand` (e.g. MHR `wrist_twist` or serial chain).
    serial_to_hand: bool,
}

#[derive(Clone, Copy, Debug)]
struct ClavicleCoupling {
    clav: usize,
    upper: usize,
    fore: usize,
    /// Rest-world axis that elevates the distal clavicle upward (`+Z`).
    elev_axis_rest: Vec3,
}

#[derive(Clone, Debug, Default)]
struct BiomechanicalModel {
    hinges: Vec<HingeSpec>,
    hinge_by_mid: Vec<Option<usize>>,
    swing_twist: Vec<(usize, SwingTwistSpec)>,
    forearms: Vec<ForearmChain>,
    clavicles: Vec<ClavicleCoupling>,
}

#[derive(Clone)]
struct Rig {
    tokens: Vec<String>,
    roles: Vec<Option<HumanoidRole>>,
    parent: Vec<Option<usize>>,
    order: Vec<usize>,
    active_order: Vec<usize>,
    active_mask: Vec<bool>,
    order_pos: Vec<usize>,
    subtree_end: Vec<usize>,
    local_pos: Vec<Vec3>,
    local_rot: Vec<Quat>,
    rest_local_pos: Vec<Vec3>,
    rest_local_rot: Vec<Quat>,
    world_pos: Vec<Vec3>,
    world_rot: Vec<Quat>,
    rest_world_pos: Vec<Vec3>,
    rest_world_rot: Vec<Quat>,
}

impl Rig {
    fn fk(&mut self) {
        for k in 0..self.order.len() {
            let i = self.order[k];
            match self.parent[i] {
                Some(p) => {
                    self.world_rot[i] = (self.world_rot[p] * self.local_rot[i]).normalize();
                    self.world_pos[i] = self.world_pos[p] + self.world_rot[p] * self.local_pos[i];
                }
                None => {
                    self.world_rot[i] = self.local_rot[i].normalize();
                    self.world_pos[i] = self.local_pos[i];
                }
            }
        }
    }

    fn compute_rest_fk(&mut self) {
        let n = self.order.len();
        self.rest_world_pos = vec![Vec3::ZERO; n];
        self.rest_world_rot = vec![Quat::IDENTITY; n];
        for k in 0..n {
            let i = self.order[k];
            match self.parent[i] {
                Some(p) => {
                    self.rest_world_rot[i] =
                        (self.rest_world_rot[p] * self.rest_local_rot[i]).normalize();
                    self.rest_world_pos[i] = self.rest_world_pos[p]
                        + self.rest_world_rot[p] * self.rest_local_pos[i];
                }
                None => {
                    self.rest_world_rot[i] = self.rest_local_rot[i].normalize();
                    self.rest_world_pos[i] = self.rest_local_pos[i];
                }
            }
        }
    }

    fn fk_active(&mut self) {
        if self.active_order.is_empty() {
            self.fk();
            return;
        }
        for k in 0..self.active_order.len() {
            let i = self.active_order[k];
            match self.parent[i] {
                Some(p) => {
                    self.world_rot[i] = self.world_rot[p] * self.local_rot[i];
                    self.world_pos[i] = self.world_pos[p] + self.world_rot[p] * self.local_pos[i];
                }
                None => {
                    self.world_rot[i] = self.local_rot[i];
                    self.world_pos[i] = self.local_pos[i];
                }
            }
        }
    }

    fn fk_subtree(&mut self, idx: usize) {
        let start = self.order_pos[idx];
        let end = self.subtree_end[idx];
        let filter = !self.active_mask.is_empty();
        for k in start..end {
            let i = self.order[k];
            if filter && !self.active_mask[i] {
                continue;
            }
            match self.parent[i] {
                Some(p) => {
                    self.world_rot[i] = self.world_rot[p] * self.local_rot[i];
                    self.world_pos[i] = self.world_pos[p] + self.world_rot[p] * self.local_pos[i];
                }
                None => {
                    self.world_rot[i] = self.local_rot[i];
                    self.world_pos[i] = self.local_pos[i];
                }
            }
        }
    }

    fn role_idx(&self, role: HumanoidRole) -> Option<usize> {
        self.roles.iter().position(|r| *r == Some(role))
    }

    fn is_ancestor(&self, ancestor: usize, mut node: usize) -> bool {
        while let Some(p) = self.parent[node] {
            if p == ancestor {
                return true;
            }
            node = p;
        }
        false
    }

    fn parent_rest_world_rot(&self, idx: usize) -> Quat {
        self.parent[idx]
            .map(|p| self.rest_world_rot[p])
            .unwrap_or(Quat::IDENTITY)
    }

    /// Joint rotation relative to rest expressed in rest-world anatomical coordinates.
    fn anatomical_delta(&self, idx: usize) -> Quat {
        let r_p = self.parent_rest_world_rot(idx);
        let q_rel = self.local_rot[idx] * self.rest_local_rot[idx].inverse();
        canonical_quat((r_p * q_rel * r_p.inverse()).normalize())
    }

    /// Write a rest-world anatomical delta onto `local_rot[idx]` without running subtree FK.
    fn set_anatomical_delta_no_fk(&mut self, idx: usize, delta_anatomical: Quat) {
        let r_p = self.parent_rest_world_rot(idx);
        let q_rel = r_p.inverse() * delta_anatomical.normalize() * r_p;
        self.local_rot[idx] = (q_rel * self.rest_local_rot[idx]).normalize();
    }

    /// Write a rest-world anatomical delta back onto `local_rot[idx]` and refresh subtree FK.
    fn set_anatomical_delta(&mut self, idx: usize, delta_anatomical: Quat) {
        self.set_anatomical_delta_no_fk(idx, delta_anatomical);
        self.fk_subtree(idx);
    }

    fn translate_world(&mut self, idx: usize, delta: Vec3) {
        match self.parent[idx] {
            Some(p) => {
                let local_delta = self.world_rot[p].inverse() * delta;
                self.local_pos[idx] += local_delta;
            }
            None => self.local_pos[idx] += delta,
        }
        self.fk_subtree(idx);
    }

    fn set_world_rot(&mut self, idx: usize, rot: Quat) {
        let rot = rot.normalize();
        match self.parent[idx] {
            Some(p) => {
                self.local_rot[idx] = (self.world_rot[p].inverse() * rot).normalize();
            }
            None => self.local_rot[idx] = rot,
        }
        self.fk_subtree(idx);
    }

    fn rotate_world(&mut self, idx: usize, delta: Quat) {
        let rot = delta * self.world_rot[idx];
        self.set_world_rot(idx, rot);
    }

    fn segment_len(&self, parent: usize, child: usize) -> f32 {
        self.rest_world_pos[parent].distance(self.rest_world_pos[child])
    }
}

fn canonical_quat(q: Quat) -> Quat {
    if q.w < 0.0 { -q } else { q }
}

fn fallback_orthogonal(axis: Vec3) -> Vec3 {
    let ref_v = if axis.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
    axis.cross(ref_v).normalize()
}

fn orthonormal_frame(e_twist_raw: Vec3, pref_swing1: Vec3) -> (Vec3, Vec3, Vec3) {
    let e_twist = if e_twist_raw.length_squared() > 1e-10 {
        e_twist_raw.normalize()
    } else {
        Vec3::Z
    };
    let mut s1 = pref_swing1 - e_twist * pref_swing1.dot(e_twist);
    if s1.length_squared() < 1e-8 {
        s1 = fallback_orthogonal(e_twist);
    } else {
        s1 = s1.normalize();
    }
    let s2 = e_twist.cross(s1).normalize();
    (e_twist, s1, s2)
}

/// Decompose `d` (`d = swing * twist`) around unit axis `e_twist`, returning
/// `(swing1_rad, swing2_rad, twist_rad)` in the orthonormal basis `(e_twist, e_swing1, e_swing2)`.
fn decompose_swing_twist(
    d: Quat,
    e_twist: Vec3,
    e_swing1: Vec3,
    e_swing2: Vec3,
) -> (f32, f32, f32) {
    let d = canonical_quat(d.normalize());
    let proj = e_twist * d.xyz().dot(e_twist);
    let twist_len2 = proj.length_squared() + d.w * d.w;
    let (swing, twist_angle) = if twist_len2 > 1e-12 {
        let twist = canonical_quat(Quat::from_xyzw(proj.x, proj.y, proj.z, d.w).normalize());
        let angle = 2.0 * twist.xyz().dot(e_twist).atan2(twist.w);
        let s = canonical_quat((d * twist.inverse()).normalize());
        (s, angle)
    } else {
        (d, 0.0)
    };
    let sin_half = swing.xyz().length();
    let (theta1, theta2) = if sin_half > 1e-8 {
        let ang = 2.0 * sin_half.atan2(swing.w);
        let axis = swing.xyz() / sin_half;
        (ang * axis.dot(e_swing1), ang * axis.dot(e_swing2))
    } else {
        (0.0, 0.0)
    };
    (theta1, theta2, twist_angle)
}

fn clamp_elliptical_swing(
    theta1: f32,
    theta2: f32,
    min1: f32,
    max1: f32,
    min2: f32,
    max2: f32,
) -> (f32, f32) {
    let mid1 = 0.5 * (min1 + max1);
    let mid2 = 0.5 * (min2 + max2);
    let half1 = (0.5 * (max1 - min1)).max(1e-5);
    let half2 = (0.5 * (max2 - min2)).max(1e-5);
    let u = (theta1 - mid1) / half1;
    let v = (theta2 - mid2) / half2;
    let r2 = u * u + v * v;
    if r2 > 1.0 {
        let inv_r = 1.0 / r2.sqrt();
        (
            (mid1 + u * inv_r * half1).clamp(min1, max1),
            (mid2 + v * inv_r * half2).clamp(min2, max2),
        )
    } else {
        (theta1.clamp(min1, max1), theta2.clamp(min2, max2))
    }
}

fn compose_swing_twist(
    c1: f32,
    c2: f32,
    twist_rad: f32,
    e_twist: Vec3,
    e_swing1: Vec3,
    e_swing2: Vec3,
) -> Quat {
    let v2 = e_swing1 * c1 + e_swing2 * c2;
    let ang = v2.length();
    let swing = if ang > 1e-8 {
        Quat::from_axis_angle(v2 / ang, ang)
    } else {
        Quat::IDENTITY
    };
    let twist = Quat::from_axis_angle(e_twist, twist_rad);
    (swing * twist).normalize()
}

fn clamp_swing_twist_quat(d: Quat, spec: &SwingTwistSpec) -> Quat {
    let (t1, t2, tw) = decompose_swing_twist(d, spec.e_twist, spec.e_swing1, spec.e_swing2);
    let (c1, c2) = clamp_elliptical_swing(
        t1,
        t2,
        spec.min_swing1,
        spec.max_swing1,
        spec.min_swing2,
        spec.max_swing2,
    );
    let c_tw = tw.clamp(spec.min_twist, spec.max_twist);
    compose_swing_twist(c1, c2, c_tw, spec.e_twist, spec.e_swing1, spec.e_swing2)
}

fn build_hinge_spec(
    rig: &Rig,
    root: usize,
    mid: usize,
    end: usize,
    flex_pref: Vec3,
    max_flex: f32,
) -> HingeSpec {
    let u_raw = rig.rest_world_pos[mid] - rig.rest_world_pos[root];
    let f_raw = rig.rest_world_pos[end] - rig.rest_world_pos[mid];
    let u_rest = if u_raw.length_squared() > 1e-10 {
        u_raw.normalize()
    } else {
        Vec3::NEG_Z
    };
    let f_rest = if f_raw.length_squared() > 1e-10 {
        f_raw.normalize()
    } else {
        u_rest
    };

    let cross_rest = u_rest.cross(f_rest);
    let pref_axis = u_rest.cross(flex_pref);
    let h_rest = if cross_rest.length() > 0.12 {
        let mut h = cross_rest.normalize();
        if pref_axis.length_squared() > 1e-6 && h.dot(pref_axis) < 0.0 {
            h = -h;
        }
        h
    } else if pref_axis.length_squared() > 1e-8 {
        pref_axis.normalize()
    } else {
        fallback_orthogonal(u_rest)
    };

    let u_p = (u_rest - h_rest * u_rest.dot(h_rest)).normalize_or_zero();
    let f_p = (f_rest - h_rest * f_rest.dot(h_rest)).normalize_or_zero();
    let (f_plane, theta_rest) = if u_p.length_squared() > 0.5 && f_p.length_squared() > 0.5 {
        let angle = h_rest.dot(u_p.cross(f_p)).atan2(u_p.dot(f_p));
        (f_p, angle.clamp(0.0, max_flex))
    } else {
        (fallback_orthogonal(h_rest), 0.0)
    };
    let h_in_root = (rig.rest_world_rot[root].inverse() * h_rest).normalize();

    HingeSpec {
        mid,
        h_rest,
        h_in_root,
        f_plane,
        theta_rest,
        max_flex,
    }
}

fn compute_clamped_hinge_delta(rig: &Rig, spec: &HingeSpec) -> Quat {
    let d = rig.anatomical_delta(spec.mid);
    let f_rot = d * spec.f_plane;
    let ortho = spec.h_rest.cross(spec.f_plane);
    let x = f_rot.dot(spec.f_plane);
    let y = f_rot.dot(ortho);
    let delta_theta = if x * x + y * y > 1e-8 {
        y.atan2(x)
    } else {
        2.0 * d.xyz().dot(spec.h_rest).atan2(d.w)
    };
    let total_flex = (spec.theta_rest + delta_theta).clamp(0.0, spec.max_flex);
    Quat::from_axis_angle(spec.h_rest, total_flex - spec.theta_rest)
}

fn clamp_hinge_joint(rig: &mut Rig, spec: &HingeSpec) {
    let clamped = compute_clamped_hinge_delta(rig, spec);
    rig.set_anatomical_delta(spec.mid, clamped);
}

fn is_forearm_twist_name(token: &str) -> bool {
    token.contains("forearm_twist")
        || token.contains("lowarm_twist")
        || token.contains("lowerarm_twist")
        || token.contains("lower_arm_twist")
        || token.contains("wrist_twist")
}

fn detect_forearm_helpers(rig: &Rig, fore: usize, hand: usize, left: bool) -> Vec<TwistHelper> {
    let p_elbow = rig.rest_world_pos[fore];
    let p_wrist = rig.rest_world_pos[hand];
    let seg = p_wrist - p_elbow;
    let seg_len2 = seg.length_squared();

    let mut raw: Vec<(usize, f32)> = Vec::new();
    for &i in &rig.order {
        if i == fore || i == hand || rig.roles[i].is_some() {
            continue;
        }
        let token = rig.tokens[i].as_str();
        let under_this_forearm = rig.is_ancestor(fore, i) && !rig.is_ancestor(hand, i);
        let named_twist = is_forearm_twist_name(token);
        if !named_twist && !(under_this_forearm && token.contains("twist")) {
            continue;
        }
        let belongs_to_side = if under_this_forearm {
            true
        } else if left {
            token.starts_with("l_")
                || token.ends_with("_l")
                || token.contains("_l_")
                || token.contains("left")
        } else {
            token.starts_with("r_")
                || token.ends_with("_r")
                || token.contains("_r_")
                || token.contains("right")
        };
        if !belongs_to_side {
            continue;
        }
        let alpha = if seg_len2 > 1e-8 {
            ((rig.rest_world_pos[i] - p_elbow).dot(seg) / seg_len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        raw.push((i, alpha));
    }

    if raw.is_empty() {
        return Vec::new();
    }

    let min_a = raw.iter().fold(f32::INFINITY, |a, x| a.min(x.1));
    let max_a = raw.iter().fold(f32::NEG_INFINITY, |a, x| a.max(x.1));
    let count = raw.len();
    if (max_a - min_a) < 1e-3 {
        // Co-located twist chain: distribute linearly (e.g. 0.25, 0.50, 0.75, 1.00 for 4 helpers).
        for (k, entry) in raw.iter_mut().enumerate() {
            entry.1 = (k + 1) as f32 / count as f32;
        }
    }

    raw.into_iter()
        .map(|(idx, alpha)| TwistHelper { idx, alpha })
        .collect()
}

fn build_biomechanical_model(rig: &Rig, forward: Vec3) -> BiomechanicalModel {
    let mut model = BiomechanicalModel {
        hinge_by_mid: vec![None; rig.order.len()],
        ..Default::default()
    };
    let lateral_axis = forward.cross(Vec3::Z).normalize_or_zero();
    let lat = if lateral_axis.length_squared() > 0.5 {
        lateral_axis
    } else {
        Vec3::X
    };

    // 1. Elbows (1-DOF hinge 0°..145°) & Shoulders + Clavicles + Wrists + 4-bone Forearm Twist.
    let elbow_flex_pref = (forward * 0.85 + Vec3::Z * 0.52).normalize();
    for (clav_role, upper_role, fore_role, hand_role, left) in [
        (
            HumanoidRole::LShoulder,
            HumanoidRole::LUpperArm,
            HumanoidRole::LForearm,
            HumanoidRole::LHand,
            true,
        ),
        (
            HumanoidRole::RShoulder,
            HumanoidRole::RUpperArm,
            HumanoidRole::RForearm,
            HumanoidRole::RHand,
            false,
        ),
    ] {
        let clav_opt = rig.role_idx(clav_role);
        let upper_opt = rig.role_idx(upper_role);
        let fore_opt = rig.role_idx(fore_role);
        let hand_opt = rig.role_idx(hand_role);

        if let (Some(upper), Some(fore), Some(hand)) = (upper_opt, fore_opt, hand_opt) {
            let hinge_idx = model.hinges.len();
            model.hinges.push(build_hinge_spec(
                rig,
                upper,
                fore,
                hand,
                elbow_flex_pref,
                ELBOW_MAX_FLEX_RAD,
            ));
            model.hinge_by_mid[fore] = Some(hinge_idx);
        }

        // Clavicle subtle cone + automatic scapulohumeral elevation coupling.
        if let (Some(clav), Some(upper)) = (clav_opt, upper_opt) {
            let clav_dir = (rig.rest_world_pos[upper] - rig.rest_world_pos[clav]).normalize_or_zero();
            let c_dir = if clav_dir.length_squared() > 0.5 {
                clav_dir
            } else if left {
                -lat
            } else {
                lat
            };
            // Rotation around `c_dir.cross(Vec3::Z)` elevates `c_dir` straight toward `+Z`.
            let elev_axis = {
                let a = c_dir.cross(Vec3::Z);
                if a.length_squared() > 1e-8 {
                    a.normalize()
                } else {
                    forward
                }
            };
            let (e_tw, e_s1, e_s2) = orthonormal_frame(c_dir, elev_axis);
            model.swing_twist.push((
                clav,
                SwingTwistSpec {
                    e_twist: e_tw,
                    e_swing1: e_s1, // +s1 = elevation (+Z), -s1 = depression
                    e_swing2: e_s2, // protraction / retraction
                    min_swing1: deg(-10.0),
                    max_swing1: deg(32.0),
                    min_swing2: deg(-20.0),
                    max_swing2: deg(25.0),
                    min_twist: deg(-15.0),
                    max_twist: deg(15.0),
                },
            ));
            if let Some(fore) = fore_opt {
                model.clavicles.push(ClavicleCoupling {
                    clav,
                    upper,
                    fore,
                    elev_axis_rest: e_s1,
                });
            }
        }

        // Glenohumeral shoulder swing-twist cone (adapts automatically to T-pose vs A-pose).
        if let (Some(upper), Some(fore)) = (upper_opt, fore_opt) {
            let u_dir_raw = rig.rest_world_pos[fore] - rig.rest_world_pos[upper];
            let u_dir = if u_dir_raw.length_squared() > 1e-10 {
                u_dir_raw.normalize()
            } else if left {
                -lat
            } else {
                lat
            };
            // Axis that lifts `u_dir` toward `+Z`: `u_dir.cross(Vec3::Z)`.
            let lift_axis = {
                let a = u_dir.cross(Vec3::Z);
                if a.length_squared() > 1e-8 {
                    a.normalize()
                } else {
                    forward
                }
            };
            let (e_tw, mut e_elev, mut e_horiz) = orthonormal_frame(u_dir, lift_axis);
            // Ensure `+e_elev` lifts `u_dir` toward `+Z`: `(e_elev × e_tw) · Z > 0`.
            if e_elev.cross(e_tw).dot(Vec3::Z) < 0.0 {
                e_elev = -e_elev;
            }
            // Ensure `+e_horiz` swings `u_dir` toward `+forward` (cross-body adduction):
            if e_horiz.cross(e_tw).dot(forward) < 0.0 {
                e_horiz = -e_horiz;
            }
            // Rest elevation from horizontal (`0°` in T-pose, negative in A-pose).
            let rest_elev_from_horiz = FRAC_PI_2 - u_dir.angle_between(Vec3::Z);
            let min_elev = (deg(-95.0) - rest_elev_from_horiz).clamp(deg(-115.0), deg(-15.0));
            let max_elev = (deg(95.0) - rest_elev_from_horiz).clamp(deg(45.0), deg(145.0));

            model.swing_twist.push((
                upper,
                SwingTwistSpec {
                    e_twist: e_tw,
                    e_swing1: e_elev,
                    e_swing2: e_horiz,
                    min_swing1: min_elev,
                    max_swing1: max_elev,
                    min_swing2: deg(-55.0),
                    max_swing2: deg(125.0),
                    min_twist: deg(-95.0),
                    max_twist: deg(95.0),
                },
            ));
        }

        // Wrist (-60°..+70° flex/ext, -25°..+30° radial/ulnar dev, -15°..+15° local roll)
        // + 4-bone graded forearm twist distribution.
        if let (Some(fore), Some(hand)) = (fore_opt, hand_opt) {
            let f_dir_raw = rig.rest_world_pos[hand] - rig.rest_world_pos[fore];
            let f_dir = if f_dir_raw.length_squared() > 1e-10 {
                f_dir_raw.normalize()
            } else {
                Vec3::X
            };
            let (e_roll, e_flex, e_dev) = orthonormal_frame(f_dir, forward);
            let wrist_spec = SwingTwistSpec {
                e_twist: e_roll,
                e_swing1: e_flex,
                e_swing2: e_dev,
                min_swing1: WRIST_MIN_FLEX_RAD,
                max_swing1: WRIST_MAX_FLEX_RAD,
                min_swing2: WRIST_MIN_DEV_RAD,
                max_swing2: WRIST_MAX_DEV_RAD,
                min_twist: -WRIST_MAX_LOCAL_ROLL_RAD,
                max_twist: WRIST_MAX_LOCAL_ROLL_RAD,
            };
            let raw_helpers = detect_forearm_helpers(rig, fore, hand, left);
            let serial_to_hand = raw_helpers
                .iter()
                .any(|h| rig.is_ancestor(h.idx, hand));
            let helpers: Vec<(Option<usize>, TwistHelper)> = raw_helpers
                .iter()
                .map(|&h| {
                    let parent_pos = rig.parent[h.idx]
                        .and_then(|p| raw_helpers.iter().position(|x| x.idx == p));
                    (parent_pos, h)
                })
                .collect();
            model.forearms.push(ForearmChain {
                fore,
                hand,
                wrist_spec,
                helpers,
                serial_to_hand,
            });
        }
    }

    // 2. Knees (1-DOF hinge 0°..150°), Hips & Ankles.
    for (thigh_role, shin_role, foot_role, left) in [
        (
            HumanoidRole::LThigh,
            HumanoidRole::LShin,
            HumanoidRole::LFoot,
            true,
        ),
        (
            HumanoidRole::RThigh,
            HumanoidRole::RShin,
            HumanoidRole::RFoot,
            false,
        ),
    ] {
        let thigh_opt = rig.role_idx(thigh_role);
        let shin_opt = rig.role_idx(shin_role);
        let foot_opt = rig.role_idx(foot_role);

        if let (Some(thigh), Some(shin), Some(foot)) = (thigh_opt, shin_opt, foot_opt) {
            let hinge_idx = model.hinges.len();
            model.hinges.push(build_hinge_spec(
                rig,
                thigh,
                shin,
                foot,
                -forward,
                KNEE_MAX_FLEX_RAD,
            ));
            model.hinge_by_mid[shin] = Some(hinge_idx);
        }

        if let (Some(thigh), Some(shin)) = (thigh_opt, shin_opt) {
            let t_dir_raw = rig.rest_world_pos[shin] - rig.rest_world_pos[thigh];
            let t_dir = if t_dir_raw.length_squared() > 1e-10 {
                t_dir_raw.normalize()
            } else {
                Vec3::NEG_Z
            };
            // Flexion swings thigh forward (`+forward`): axis is `t_dir.cross(forward)`.
            let hip_flex_axis = {
                let a = t_dir.cross(forward);
                if a.length_squared() > 1e-8 {
                    a.normalize()
                } else {
                    lat
                }
            };
            let (e_tw, mut e_flex, mut e_abd) = orthonormal_frame(t_dir, hip_flex_axis);
            if e_flex.cross(e_tw).dot(forward) < 0.0 {
                e_flex = -e_flex;
            }
            let outward = if let Some(pelvis) = rig.role_idx(HumanoidRole::Pelvis) {
                let d = rig.rest_world_pos[thigh] - rig.rest_world_pos[pelvis];
                let flat = Vec3::new(d.x, d.y, 0.0);
                if flat.length_squared() > 1e-6 {
                    flat.normalize()
                } else if left {
                    -lat
                } else {
                    lat
                }
            } else if left {
                -lat
            } else {
                lat
            };
            if e_abd.cross(e_tw).dot(outward) < 0.0 {
                e_abd = -e_abd;
            }
            model.swing_twist.push((
                thigh,
                SwingTwistSpec {
                    e_twist: e_tw,
                    e_swing1: e_flex, // +flexion (forward kick/squat), -extension
                    e_swing2: e_abd,  // +abduction (outward), -adduction (inward)
                    min_swing1: deg(-45.0),
                    max_swing1: deg(125.0),
                    min_swing2: deg(-35.0),
                    max_swing2: deg(65.0),
                    min_twist: deg(-45.0),
                    max_twist: deg(45.0),
                },
            ));
        }

        if let (Some(shin), Some(foot)) = (shin_opt, foot_opt) {
            let s_dir_raw = rig.rest_world_pos[foot] - rig.rest_world_pos[shin];
            let s_dir = if s_dir_raw.length_squared() > 1e-10 {
                s_dir_raw.normalize()
            } else {
                Vec3::NEG_Z
            };
            let dorsiflex_axis = {
                let a = forward.cross(Vec3::Z);
                if a.length_squared() > 1e-8 {
                    a.normalize()
                } else {
                    Vec3::X
                }
            };
            let (e_tw, e_dorsi, e_inv) = orthonormal_frame(s_dir, dorsiflex_axis);
            model.swing_twist.push((
                foot,
                SwingTwistSpec {
                    e_twist: e_tw,
                    e_swing1: e_dorsi,
                    e_swing2: e_inv,
                    min_swing1: deg(-55.0),
                    max_swing1: deg(55.0),
                    min_swing2: deg(-28.0),
                    max_swing2: deg(28.0),
                    min_twist: deg(-30.0),
                    max_twist: deg(30.0),
                },
            ));
        }
    }

    // 3. Spine, Neck and Head anatomical cones.
    for (i, role_opt) in rig.roles.iter().copied().enumerate() {
        let Some(role) = role_opt else { continue };
        let (min_flex, max_flex, max_lat, max_tw) = match role {
            HumanoidRole::Spine | HumanoidRole::Spine1 | HumanoidRole::Chest => {
                (deg(-22.0), deg(30.0), deg(22.0), deg(25.0))
            }
            HumanoidRole::Neck => (deg(-35.0), deg(40.0), deg(30.0), deg(42.0)),
            HumanoidRole::Head => (deg(-35.0), deg(40.0), deg(30.0), deg(48.0)),
            _ => continue,
        };
        let (e_tw, mut e_flex, e_lat) = orthonormal_frame(Vec3::Z, lat);
        if e_flex.cross(e_tw).dot(forward) < 0.0 {
            e_flex = -e_flex;
        }
        model.swing_twist.push((
            i,
            SwingTwistSpec {
                e_twist: e_tw,
                e_swing1: e_flex,
                e_swing2: e_lat,
                min_swing1: min_flex,
                max_swing1: max_flex,
                min_swing2: -max_lat,
                max_swing2: max_lat,
                min_twist: -max_tw,
                max_twist: max_tw,
            },
        ));
    }

    model
}

fn clamp_forearm_and_wrist_no_fk(rig: &mut Rig, chain: &ForearmChain) {
    let spec = &chain.wrist_spec;
    let r_fore = rig.rest_world_rot[chain.fore];
    let rest_fore_to_hand = r_fore.inverse() * rig.rest_world_rot[chain.hand];
    let cur_fore_to_hand = rig.world_rot[chain.fore].inverse() * rig.world_rot[chain.hand];
    let q_rel = cur_fore_to_hand * rest_fore_to_hand.inverse();
    let d_total = canonical_quat((r_fore * q_rel * r_fore.inverse()).normalize());

    let (t1, t2, mut raw_total_roll) =
        decompose_swing_twist(d_total, spec.e_twist, spec.e_swing1, spec.e_swing2);
    let (c1, c2) = clamp_elliptical_swing(
        t1,
        t2,
        spec.min_swing1,
        spec.max_swing1,
        spec.min_swing2,
        spec.max_swing2,
    );

    if chain.helpers.is_empty() {
        let carpal_roll = raw_total_roll.clamp(spec.min_twist, spec.max_twist);
        let d_clamped =
            compose_swing_twist(c1, c2, carpal_roll, spec.e_twist, spec.e_swing1, spec.e_swing2);
        rig.set_anatomical_delta_no_fk(chain.hand, d_clamped);
        return;
    }

    // When twist helpers are parallel siblings of `hand` (not ancestors of `hand`),
    // include any forearm pronation already distributed onto the helpers so repeated
    // limit passes remain strictly idempotent.
    if !chain.serial_to_hand
        && let Some((_, top_h)) = chain
            .helpers
            .iter()
            .max_by(|a, b| a.1.alpha.total_cmp(&b.1.alpha))
        && top_h.alpha > 1e-3
    {
        let d_h = rig.anatomical_delta(top_h.idx);
        let (_, _, helper_tw) =
            decompose_swing_twist(d_h, spec.e_twist, spec.e_swing1, spec.e_swing2);
        raw_total_roll += helper_tw / top_h.alpha;
    }

    let max_combined = FOREARM_MAX_TWIST_RAD + WRIST_MAX_LOCAL_ROLL_RAD;
    let clamped_total = raw_total_roll.clamp(-max_combined, max_combined);
    let forearm_roll =
        (clamped_total * 0.85).clamp(-FOREARM_MAX_TWIST_RAD, FOREARM_MAX_TWIST_RAD);
    let carpal_roll = (clamped_total - forearm_roll)
        .clamp(-WRIST_MAX_LOCAL_ROLL_RAD, WRIST_MAX_LOCAL_ROLL_RAD);

    let mut cums = [0.0_f32; 16];
    for (pos, &(parent_pos, h)) in chain.helpers.iter().enumerate() {
        let parent_cum = parent_pos
            .and_then(|p| cums.get(p).copied())
            .unwrap_or(0.0);
        let target_cum = h.alpha * forearm_roll;
        let local_twist = target_cum - parent_cum;
        if pos < cums.len() {
            cums[pos] = target_cum;
        }
        rig.set_anatomical_delta_no_fk(h.idx, Quat::from_axis_angle(spec.e_twist, local_twist));
    }

    let d_hand_local =
        compose_swing_twist(c1, c2, carpal_roll, spec.e_twist, spec.e_swing1, spec.e_swing2);
    rig.set_anatomical_delta_no_fk(chain.hand, d_hand_local);
}

fn apply_scapulohumeral_clavicle_rhythm_no_fk(rig: &mut Rig, model: &BiomechanicalModel) {
    for c in &model.clavicles {
        let arm_vec = rig.world_pos[c.fore] - rig.world_pos[c.upper];
        if arm_vec.length_squared() < 1e-8 {
            continue;
        }
        let elev_deg = Vec3::NEG_Z.angle_between(arm_vec.normalize()).to_degrees();
        if elev_deg <= 75.0 {
            continue;
        }
        let target_lift_rad = deg(((elev_deg - 75.0) * 0.30).clamp(0.0, 28.0));
        let cur_d = rig.anatomical_delta(c.clav);
        let clav_dir =
            (rig.rest_world_pos[c.upper] - rig.rest_world_pos[c.clav]).normalize_or_zero();
        let (e_tw, e_s1, e_s2) = orthonormal_frame(
            if clav_dir.length_squared() > 0.5 {
                clav_dir
            } else {
                Vec3::X
            },
            c.elev_axis_rest,
        );
        let (mut s1, s2, tw) = decompose_swing_twist(cur_d, e_tw, e_s1, e_s2);
        let sign = if e_s1.cross(e_tw).dot(Vec3::Z) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        if sign > 0.0 {
            s1 = s1.max(target_lift_rad);
        } else {
            s1 = s1.min(-target_lift_rad);
        }
        let next_d = compose_swing_twist(s1, s2, tw, e_tw, e_s1, e_s2);
        rig.set_anatomical_delta_no_fk(c.clav, next_d);
    }
}

fn enforce_biomechanical_limits(rig: &mut Rig, model: &BiomechanicalModel) {
    apply_scapulohumeral_clavicle_rhythm_no_fk(rig, model);
    for &(idx, ref spec) in &model.swing_twist {
        let d = rig.anatomical_delta(idx);
        let clamped = clamp_swing_twist_quat(d, spec);
        rig.set_anatomical_delta_no_fk(idx, clamped);
    }
    for hinge in &model.hinges {
        let clamped = compute_clamped_hinge_delta(rig, hinge);
        rig.set_anatomical_delta_no_fk(hinge.mid, clamped);
    }
    rig.fk_active();
    if !model.forearms.is_empty() {
        for forearm in &model.forearms {
            clamp_forearm_and_wrist_no_fk(rig, forearm);
        }
        rig.fk_active();
    }
}

fn parse_vec3(v: [f32; 3], what: &str) -> Result<Vec3> {
    ensure!(
        v.iter().all(|x| x.is_finite()),
        "{what} must contain finite values"
    );
    Ok(Vec3::from_array(v))
}

fn parse_quat(v: [f32; 4], what: &str) -> Result<Quat> {
    ensure!(
        v.iter().all(|x| x.is_finite()),
        "{what} must contain finite values"
    );
    let q = Quat::from_xyzw(v[0], v[1], v[2], v[3]);
    ensure!(
        q.length_squared() > 1e-12,
        "{what} must be a non-zero quaternion"
    );
    Ok(q.normalize())
}

fn walk_order(
    i: usize,
    children: &[Vec<usize>],
    state: &mut [u8],
    order: &mut Vec<usize>,
    order_pos: &mut [usize],
    subtree_end: &mut [usize],
) -> Result<()> {
    state[i] = 1;
    order_pos[i] = order.len();
    order.push(i);
    for &c in &children[i] {
        if state[c] == 1 {
            bail!("joint hierarchy contains a cycle");
        }
        if state[c] == 0 {
            walk_order(c, children, state, order, order_pos, subtree_end)?;
        }
    }
    subtree_end[i] = order.len();
    state[i] = 2;
    Ok(())
}

fn arc_between(from: Vec3, to: Vec3) -> Quat {
    let fl = from.length();
    let tl = to.length();
    if fl < 1e-7 || tl < 1e-7 {
        return Quat::IDENTITY;
    }
    let a = from / fl;
    let b = to / tl;
    let dot = a.dot(b);
    if dot > 0.999_999 {
        return Quat::IDENTITY;
    }
    if dot < -0.999_999 {
        let mut axis = a.cross(Vec3::X);
        if axis.length_squared() < 1e-8 {
            axis = a.cross(Vec3::Y);
        }
        if axis.length_squared() < 1e-8 {
            axis = a.cross(Vec3::Z);
        }
        return Quat::from_axis_angle(axis.normalize(), std::f32::consts::PI);
    }
    Quat::from_rotation_arc(a, b)
}

fn aim_joint(rig: &mut Rig, joint: usize, end: usize, target: Vec3, weight: f32) {
    if joint == end || weight <= 0.0 {
        return;
    }
    let from = rig.world_pos[end] - rig.world_pos[joint];
    let to = target - rig.world_pos[joint];
    let delta = arc_between(from, to);
    if delta == Quat::IDENTITY {
        return;
    }
    let damped = Quat::IDENTITY.slerp(delta, weight.clamp(0.0, 1.0));
    rig.rotate_world(joint, damped);
}

fn solve_two_bone(
    rig: &mut Rig,
    model: &BiomechanicalModel,
    root: usize,
    mid: usize,
    end: usize,
    target: Vec3,
    pole: Vec3,
) {
    let l1 = rig.segment_len(root, mid);
    let l2 = rig.segment_len(mid, end);
    if l1 < 1e-5 || l2 < 1e-5 {
        return;
    }
    let hinge = model
        .hinge_by_mid
        .get(mid)
        .and_then(|&opt| opt)
        .map(|idx| model.hinges[idx]);
    let root_pos = rig.world_pos[root];
    let delta = target - root_pos;
    let raw_dist = delta.length();
    let dir = if raw_dist > 1e-6 {
        delta / raw_dist
    } else {
        let cur = rig.world_pos[mid] - root_pos;
        if cur.length() > 1e-6 {
            cur.normalize()
        } else {
            Vec3::X
        }
    };
    let max_reach = l1 + l2;
    let geom_min = (l1 - l2).abs() + 1e-5;
    let min_reach = if let Some(h) = hinge {
        let d2 = l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * h.max_flex.cos();
        geom_min.max(d2.max(1e-8).sqrt())
    } else {
        geom_min
    };
    let d = raw_dist.clamp(min_reach.min(max_reach), max_reach);
    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

    let mut perpendicular = pole - dir * pole.dot(dir);
    if perpendicular.length_squared() < 1e-8 {
        let cur_mid = rig.world_pos[mid] - root_pos;
        perpendicular = cur_mid - dir * cur_mid.dot(dir);
    }
    if perpendicular.length_squared() < 1e-8 {
        let alt = if dir.cross(Vec3::X).length_squared() > 1e-6 {
            Vec3::X
        } else {
            Vec3::Y
        };
        perpendicular = dir.cross(alt);
    }
    let perpendicular = perpendicular.normalize();

    let mid_target = root_pos + dir * (l1 * cos_a) + perpendicular * (l1 * sin_a);
    let end_target = root_pos + dir * d;

    let cur1 = rig.world_pos[mid] - root_pos;
    let des1 = mid_target - root_pos;
    rig.rotate_world(root, arc_between(cur1, des1));

    // Align the proximal bone's axial twist so `mid`'s 1-DOF hinge axis matches
    // the bend plane `(des1 × (end_target - mid_target))` before clamping!
    if let Some(h) = hinge {
        let des2 = end_target - mid_target;
        let plane_n = des1.cross(des2);
        let axis1 = des1.normalize_or_zero();
        if plane_n.length_squared() > 1e-8 && axis1.length_squared() > 0.5 {
            let desired_h = plane_n.normalize();
            let cur_h = rig.world_rot[root] * h.h_in_root;
            let cur_p = (cur_h - axis1 * cur_h.dot(axis1)).normalize_or_zero();
            let des_p = (desired_h - axis1 * desired_h.dot(axis1)).normalize_or_zero();
            if cur_p.length_squared() > 0.5 && des_p.length_squared() > 0.5 {
                let twist_angle = axis1.dot(cur_p.cross(des_p)).atan2(cur_p.dot(des_p));
                rig.rotate_world(root, Quat::from_axis_angle(axis1, twist_angle));
            }
        }
        // Clamp `root` to its anatomical cone if one is registered, then aim `mid` purely via 1-DOF hinge.
        if let Some((_, spec)) = model.swing_twist.iter().find(|(idx, _)| *idx == root) {
            let d_root = rig.anatomical_delta(root);
            rig.set_anatomical_delta(root, clamp_swing_twist_quat(d_root, spec));
        }
    }

    let cur2 = rig.world_pos[end] - rig.world_pos[mid];
    let des2 = end_target - rig.world_pos[mid];
    rig.rotate_world(mid, arc_between(cur2, des2));
    if let Some(h) = hinge {
        clamp_hinge_joint(rig, &h);
    }
}

fn arm_pole(rig: &Rig, forward: Vec3, left: bool, root: usize, mid: usize) -> Vec3 {
    let rest_out = {
        let v = rig.rest_world_pos[mid] - rig.rest_world_pos[root];
        let flat = Vec3::new(v.x, v.y, 0.0);
        if flat.length_squared() > 1e-6 {
            flat.normalize()
        } else if left {
            Vec3::NEG_X
        } else {
            Vec3::X
        }
    };
    // Anatomical olecranon (elbow tip) points posteriorly (`-forward`), downward (`-Z`) and slightly outward.
    let pole = -forward * 0.75 + Vec3::NEG_Z * 0.55 + rest_out * 0.35;
    if pole.length_squared() < 1e-6 {
        -forward
    } else {
        pole
    }
}

fn determine_forward(rig: &Rig) -> Vec3 {
    for (foot_role, toe_role) in [
        (HumanoidRole::LFoot, HumanoidRole::LToe),
        (HumanoidRole::RFoot, HumanoidRole::RToe),
    ] {
        if let (Some(foot), Some(toe)) = (rig.role_idx(foot_role), rig.role_idx(toe_role)) {
            let offset = rig.rest_world_pos[toe] - rig.rest_world_pos[foot];
            let flat = Vec3::new(offset.x, offset.y, 0.0);
            if flat.length() > 1e-4 {
                return flat.normalize();
            }
        }
    }
    Vec3::NEG_Y
}

fn flat_foot_rot(rig: &Rig, ankle: usize, toe: Option<usize>) -> Quat {
    let rest_rot = rig.rest_world_rot[ankle];
    if let Some(toe) = toe {
        let rest_offset = rig.rest_world_pos[toe] - rig.rest_world_pos[ankle];
        let horizontal = Vec3::new(rest_offset.x, rest_offset.y, 0.0);
        if rest_offset.length_squared() > 1e-8 && horizontal.length_squared() > 1e-8 {
            let delta = arc_between(rest_offset, horizontal);
            return (delta * rest_rot).normalize();
        }
    }
    rest_rot
}

#[derive(Clone, Copy)]
enum PinKind {
    Leg {
        thigh: usize,
        shin: usize,
        ankle: usize,
        left: bool,
    },
    Arm {
        upper: usize,
        fore: usize,
        hand: usize,
        left: bool,
    },
    Root,
    Other,
}

struct PinPlan {
    joint_idx: usize,
    joint_target: Vec3,
    mode: PinMode,
    target_rot: Option<Quat>,
    kind: PinKind,
    effector_target: Vec3,
    desired_rot: Option<Quat>,
}

fn find_leg_chain(
    rig: &Rig,
    foot_role: HumanoidRole,
    toe_role: Option<HumanoidRole>,
) -> Option<(usize, usize, usize, Option<usize>, bool)> {
    let (thigh_role, shin_role) = match foot_role {
        HumanoidRole::LFoot => (HumanoidRole::LThigh, HumanoidRole::LShin),
        HumanoidRole::RFoot => (HumanoidRole::RThigh, HumanoidRole::RShin),
        _ => return None,
    };
    let left = foot_role == HumanoidRole::LFoot;
    let thigh = rig.role_idx(thigh_role)?;
    let shin = rig.role_idx(shin_role)?;
    let ankle = rig.role_idx(foot_role)?;
    let toe = toe_role.and_then(|r| rig.role_idx(r));
    Some((thigh, shin, ankle, toe, left))
}

fn build_pin_plans(
    rig: &Rig,
    pins: &[PinConstraint],
    floor_z: f32,
    ids: &HashMap<&str, usize>,
) -> Result<Vec<PinPlan>> {
    let mut plans = Vec::with_capacity(pins.len());
    let pelvis_idx = rig.role_idx(HumanoidRole::Pelvis);
    for pin in pins {
        let &joint_idx = ids
            .get(pin.joint_id.as_str())
            .ok_or_else(|| anyhow!("pin joint `{}` not found", pin.joint_id))?;
        let mut joint_target = parse_vec3(pin.target_pos, "pin target_pos")?;
        if pin.mode == PinMode::Floor {
            joint_target.z = joint_target.z.max(floor_z);
        }
        let target_rot = pin
            .target_rot
            .map(|r| parse_quat(r, "pin target_rot"))
            .transpose()?;
        let role = rig.roles[joint_idx];

        if let Some(foot_role) =
            role.filter(|r| matches!(r, HumanoidRole::LFoot | HumanoidRole::RFoot))
        {
            let toe_role = if foot_role == HumanoidRole::LFoot {
                HumanoidRole::LToe
            } else {
                HumanoidRole::RToe
            };
            let (thigh, shin, ankle, toe, left) =
                find_leg_chain(rig, foot_role, Some(toe_role)).ok_or_else(|| {
                    anyhow!("leg chain missing for pinned joint `{}`", pin.joint_id)
                })?;
            let desired_rot = match target_rot {
                Some(rot) => rot,
                None => {
                    if pin.mode == PinMode::Floor {
                        flat_foot_rot(rig, ankle, toe)
                    } else {
                        rig.rest_world_rot[ankle]
                    }
                }
            };
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Leg {
                    thigh,
                    shin,
                    ankle,
                    left,
                },
                effector_target: joint_target,
                desired_rot: Some(desired_rot),
            });
        } else if let Some(toe_role) =
            role.filter(|r| matches!(r, HumanoidRole::LToe | HumanoidRole::RToe))
        {
            let foot_role = if toe_role == HumanoidRole::LToe {
                HumanoidRole::LFoot
            } else {
                HumanoidRole::RFoot
            };
            let (thigh, shin, ankle, toe, left) = find_leg_chain(rig, foot_role, Some(toe_role))
                .ok_or_else(|| anyhow!("leg chain missing for pinned joint `{}`", pin.joint_id))?;
            let toe_idx = toe.unwrap_or(joint_idx);
            let desired_rot = match target_rot {
                Some(rot) => rot,
                None => {
                    if pin.mode == PinMode::Floor {
                        flat_foot_rot(rig, ankle, Some(toe_idx))
                    } else {
                        rig.rest_world_rot[ankle]
                    }
                }
            };
            let rest_offset = rig.rest_world_pos[toe_idx] - rig.rest_world_pos[ankle];
            let local_offset = rig.rest_world_rot[ankle].inverse() * rest_offset;
            let effector_target = joint_target - desired_rot * local_offset;
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Leg {
                    thigh,
                    shin,
                    ankle,
                    left,
                },
                effector_target,
                desired_rot: Some(desired_rot),
            });
        } else if matches!(role, Some(HumanoidRole::LHand | HumanoidRole::RHand)) {
            let left = role == Some(HumanoidRole::LHand);
            let (upper_role, fore_role) = if left {
                (HumanoidRole::LUpperArm, HumanoidRole::LForearm)
            } else {
                (HumanoidRole::RUpperArm, HumanoidRole::RForearm)
            };
            if let (Some(upper), Some(fore)) = (rig.role_idx(upper_role), rig.role_idx(fore_role)) {
                plans.push(PinPlan {
                    joint_idx,
                    joint_target,
                    mode: pin.mode,
                    target_rot,
                    kind: PinKind::Arm {
                        upper,
                        fore,
                        hand: joint_idx,
                        left,
                    },
                    effector_target: joint_target,
                    desired_rot: target_rot,
                });
            } else {
                plans.push(PinPlan {
                    joint_idx,
                    joint_target,
                    mode: pin.mode,
                    target_rot,
                    kind: PinKind::Other,
                    effector_target: joint_target,
                    desired_rot: target_rot,
                });
            }
        } else if Some(joint_idx) == pelvis_idx || rig.parent[joint_idx].is_none() {
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Root,
                effector_target: joint_target,
                desired_rot: target_rot,
            });
        } else {
            plans.push(PinPlan {
                joint_idx,
                joint_target,
                mode: pin.mode,
                target_rot,
                kind: PinKind::Other,
                effector_target: joint_target,
                desired_rot: target_rot,
            });
        }
    }
    Ok(plans)
}

fn project_pelvis_for_pins(
    rig: &mut Rig,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
    reach_factor: f32,
    min_pelvis_z: f32,
) {
    for _ in 0..4 {
        let mut moved = false;
        for plan in plans {
            if let PinKind::Leg {
                thigh, shin, ankle, ..
            } = plan.kind
            {
                let leg_len = rig.segment_len(thigh, shin) + rig.segment_len(shin, ankle);
                let max_reach = reach_factor * leg_len;
                if max_reach <= 1e-5 {
                    continue;
                }
                let hip = rig.world_pos[thigh];
                let delta = plan.effector_target - hip;
                let dist = delta.length();
                if dist > max_reach {
                    let wanted_hip =
                        plan.effector_target + (hip - plan.effector_target) * (max_reach / dist);
                    let shift = wanted_hip - hip;
                    rig.translate_world(pelvis_idx, shift);
                    moved = true;
                }
            }
        }
        let pelvis_z = rig.world_pos[pelvis_idx].z;
        let min_z = min_pelvis_z.max(floor_z + FLOOR_EPS);
        if pelvis_z < min_z {
            rig.translate_world(pelvis_idx, Vec3::new(0.0, 0.0, min_z - pelvis_z));
            moved = true;
        }
        if !moved {
            break;
        }
    }
}

fn enforce_pins(
    rig: &mut Rig,
    model: &BiomechanicalModel,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
    forward: Vec3,
    dragged: Option<usize>,
) {
    if plans.is_empty() {
        return;
    }
    project_pelvis_for_pins(rig, plans, pelvis_idx, floor_z, 0.9995, floor_z + FLOOR_EPS);

    for plan in plans {
        if dragged == Some(plan.joint_idx) {
            continue;
        }
        match plan.kind {
            PinKind::Leg {
                thigh,
                shin,
                ankle,
                left,
            } => {
                let leg_len = rig.segment_len(thigh, shin) + rig.segment_len(shin, ankle);
                let max_reach = 0.9995 * leg_len;
                let hip = rig.world_pos[thigh];
                let delta = plan.effector_target - hip;
                let dist = delta.length();
                if max_reach > 1e-5 && dist > max_reach {
                    let wanted_hip =
                        plan.effector_target + (hip - plan.effector_target) * (max_reach / dist);
                    rig.translate_world(pelvis_idx, wanted_hip - hip);
                    let pelvis_z = rig.world_pos[pelvis_idx].z;
                    let min_z = floor_z + FLOOR_EPS;
                    if pelvis_z < min_z {
                        rig.translate_world(pelvis_idx, Vec3::new(0.0, 0.0, min_z - pelvis_z));
                    }
                }
                let outward = if left { Vec3::NEG_X } else { Vec3::X };
                let pole = forward + outward * 0.05;
                solve_two_bone(rig, model, thigh, shin, ankle, plan.effector_target, pole);
                if let Some(rot) = plan.desired_rot {
                    rig.set_world_rot(ankle, rot);
                }
            }
            PinKind::Arm {
                upper,
                fore,
                hand,
                left,
            } => {
                let pole = arm_pole(rig, forward, left, upper, fore);
                solve_two_bone(rig, model, upper, fore, hand, plan.effector_target, pole);
                if let Some(rot) = plan.target_rot {
                    rig.set_world_rot(hand, rot);
                }
            }
            PinKind::Root => {
                let delta = plan.effector_target - rig.world_pos[plan.joint_idx];
                rig.translate_world(plan.joint_idx, delta);
                if let Some(rot) = plan.desired_rot {
                    rig.set_world_rot(plan.joint_idx, rot);
                }
            }
            PinKind::Other => {
                let mut ancestors = Vec::new();
                let mut current = rig.parent[plan.joint_idx];
                while let Some(p) = current {
                    ancestors.push(p);
                    current = rig.parent[p];
                }
                for _ in 0..3 {
                    for &a in ancestors.iter().rev() {
                        aim_joint(rig, a, plan.joint_idx, plan.effector_target, 0.35);
                    }
                }
            }
        }
    }
}

struct DragSpec {
    idx: usize,
    mode: DragMode,
    target_pos: Option<Vec3>,
    target_rot: Option<Quat>,
}

#[derive(Clone, Copy)]
enum PullKind {
    Pelvis,
    Spine,
    ArmLeft {
        upper: usize,
        fore: usize,
        hand: usize,
        clav: Option<usize>,
        dragged_role: HumanoidRole,
    },
    ArmRight {
        upper: usize,
        fore: usize,
        hand: usize,
        clav: Option<usize>,
        dragged_role: HumanoidRole,
    },
    Leg {
        thigh: usize,
        shin: usize,
        ankle: usize,
        toe: Option<usize>,
        left: bool,
        dragged_role: HumanoidRole,
    },
    Generic,
}

fn classify_pull(rig: &Rig, idx: usize) -> PullKind {
    let role = rig.roles[idx];
    match role {
        Some(HumanoidRole::Pelvis) => PullKind::Pelvis,
        Some(
            HumanoidRole::Spine
            | HumanoidRole::Spine1
            | HumanoidRole::Chest
            | HumanoidRole::Neck
            | HumanoidRole::Head,
        ) => PullKind::Spine,
        Some(r @ (HumanoidRole::LHand | HumanoidRole::LForearm)) => {
            if let (Some(upper), Some(fore), Some(hand)) = (
                rig.role_idx(HumanoidRole::LUpperArm),
                rig.role_idx(HumanoidRole::LForearm),
                rig.role_idx(HumanoidRole::LHand),
            ) {
                PullKind::ArmLeft {
                    upper,
                    fore,
                    hand,
                    clav: rig.role_idx(HumanoidRole::LShoulder),
                    dragged_role: r,
                }
            } else {
                PullKind::Generic
            }
        }
        Some(r @ (HumanoidRole::RHand | HumanoidRole::RForearm)) => {
            if let (Some(upper), Some(fore), Some(hand)) = (
                rig.role_idx(HumanoidRole::RUpperArm),
                rig.role_idx(HumanoidRole::RForearm),
                rig.role_idx(HumanoidRole::RHand),
            ) {
                PullKind::ArmRight {
                    upper,
                    fore,
                    hand,
                    clav: rig.role_idx(HumanoidRole::RShoulder),
                    dragged_role: r,
                }
            } else {
                PullKind::Generic
            }
        }
        Some(
            r @ (HumanoidRole::LFoot
            | HumanoidRole::LToe
            | HumanoidRole::LShin
            | HumanoidRole::RFoot
            | HumanoidRole::RToe
            | HumanoidRole::RShin),
        ) => {
            let left = matches!(
                r,
                HumanoidRole::LFoot | HumanoidRole::LToe | HumanoidRole::LShin
            );
            let (thigh_role, shin_role, foot_role, toe_role) = if left {
                (
                    HumanoidRole::LThigh,
                    HumanoidRole::LShin,
                    HumanoidRole::LFoot,
                    HumanoidRole::LToe,
                )
            } else {
                (
                    HumanoidRole::RThigh,
                    HumanoidRole::RShin,
                    HumanoidRole::RFoot,
                    HumanoidRole::RToe,
                )
            };
            if let (Some(thigh), Some(shin), Some(ankle)) = (
                rig.role_idx(thigh_role),
                rig.role_idx(shin_role),
                rig.role_idx(foot_role),
            ) {
                PullKind::Leg {
                    thigh,
                    shin,
                    ankle,
                    toe: rig.role_idx(toe_role),
                    left,
                    dragged_role: r,
                }
            } else {
                PullKind::Generic
            }
        }
        _ => {
            if rig.parent[idx].is_none() {
                PullKind::Pelvis
            } else {
                PullKind::Generic
            }
        }
    }
}

fn has_floor_pin(plans: &[PinPlan]) -> bool {
    plans.iter().any(|p| p.mode == PinMode::Floor)
}

fn clamp_pelvis_for_pull(rig: &mut Rig, plans: &[PinPlan], pelvis_idx: usize, floor_z: f32) {
    if has_floor_pin(plans) {
        let min_z = floor_z + 0.05;
        let pelvis_z = rig.world_pos[pelvis_idx].z;
        if pelvis_z < min_z {
            rig.translate_world(pelvis_idx, Vec3::new(0.0, 0.0, min_z - pelvis_z));
        }
    }
    if !plans.is_empty() {
        project_pelvis_for_pins(rig, plans, pelvis_idx, floor_z, 0.999, floor_z);
    }
}

fn spine_chain_to(rig: &Rig, idx: usize) -> Vec<usize> {
    let mut chain = Vec::new();
    let mut current = rig.parent[idx];
    while let Some(p) = current {
        chain.push(p);
        current = rig.parent[p];
    }
    chain.reverse();
    chain
}

#[allow(clippy::too_many_arguments)]
fn apply_arm_recruitment(
    rig: &mut Rig,
    upper: usize,
    fore: usize,
    hand: usize,
    clav: Option<usize>,
    left: bool,
    target: Vec3,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
) {
    let l_upper = rig.segment_len(upper, fore);
    let l_fore = rig.segment_len(fore, hand);
    let arm_len = l_upper + l_fore;
    if arm_len <= 1e-5 {
        return;
    }
    // Elevate clavicle proactively whenever target rises above shoulder height (~75°+ arm elevation).
    if let Some(clav_idx) = clav {
        let to_target = target - rig.world_pos[upper];
        if to_target.length_squared() > 1e-6 {
            let elev_deg = Vec3::NEG_Z.angle_between(to_target.normalize()).to_degrees();
            if elev_deg > 75.0 {
                let weight = ((elev_deg - 75.0) / 85.0).clamp(0.0, 1.0) * 0.36;
                aim_joint(rig, clav_idx, upper, target, weight);
            }
        }
    }

    let dist = rig.world_pos[upper].distance(target);
    if dist <= 0.85 * arm_len {
        return;
    }
    let excess = dist - 0.85 * arm_len;
    let factor = (excess / (0.15 * arm_len)).clamp(0.0, 1.0);

    let mut spine_joints: Vec<(usize, f32)> = Vec::new();
    let mut current = rig.parent[upper];
    while let Some(p) = current {
        let weight = match rig.roles[p] {
            Some(HumanoidRole::Spine) => 0.18,
            Some(HumanoidRole::Spine1) => 0.18,
            Some(HumanoidRole::Chest) => 0.22,
            Some(HumanoidRole::LShoulder | HumanoidRole::RShoulder) => 0.28,
            Some(HumanoidRole::Pelvis) => 0.0,
            _ => 0.0,
        };
        if weight > 0.0 {
            spine_joints.push((p, weight));
        }
        current = rig.parent[p];
    }
    spine_joints.reverse();
    for (joint, weight) in spine_joints {
        aim_joint(rig, joint, hand, target, weight * factor);
    }
    let _ = left;

    let shoulder = rig.world_pos[upper];
    let lateral = Vec3::new(target.x - shoulder.x, target.y - shoulder.y, 0.0);
    let lateral_len = lateral.length();
    if lateral_len > 1e-4 {
        let step = (0.015 * factor).min(lateral_len);
        rig.translate_world(pelvis_idx, lateral / lateral_len * step);
        clamp_pelvis_for_pull(rig, plans, pelvis_idx, floor_z);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_arm_analytic(
    rig: &mut Rig,
    model: &BiomechanicalModel,
    upper: usize,
    fore: usize,
    hand: usize,
    left: bool,
    forward: Vec3,
    target: Vec3,
) {
    let pole = arm_pole(rig, forward, left, upper, fore);
    solve_two_bone(rig, model, upper, fore, hand, target, pole);
}

fn solve_spine_pull(
    rig: &mut Rig,
    idx: usize,
    target: Vec3,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
) {
    let chain = spine_chain_to(rig, idx);
    for _ in 0..3 {
        for &a in chain.iter().rev() {
            let weight = match rig.roles[a] {
                Some(HumanoidRole::Pelvis) => 0.08,
                Some(HumanoidRole::Spine | HumanoidRole::Spine1 | HumanoidRole::Chest) => 0.32,
                _ => 0.28,
            };
            aim_joint(rig, a, idx, target, weight);
        }
    }
    let mut reach = 0.0;
    let mut prev = pelvis_idx;
    for &a in chain.iter().chain(std::iter::once(&idx)) {
        if a == pelvis_idx {
            continue;
        }
        if rig.parent[a] == Some(prev) || prev != pelvis_idx {
            reach += rig.segment_len(prev, a);
        }
        prev = a;
    }
    if reach < 0.05 {
        reach = rig
            .rest_world_pos
            .get(idx)
            .map(|p| p.distance(rig.rest_world_pos[pelvis_idx]))
            .unwrap_or(0.0);
    }
    let pelvis = rig.world_pos[pelvis_idx];
    let delta = target - pelvis;
    let horizontal = Vec3::new(delta.x, delta.y, 0.0);
    let dist = delta.length();
    if dist > 0.9 * reach.max(0.3) && horizontal.length() > 1e-4 {
        let excess = dist - 0.9 * reach.max(0.3);
        let step = (excess * 0.15).min(0.04);
        rig.translate_world(pelvis_idx, horizontal.normalize() * step);
        clamp_pelvis_for_pull(rig, plans, pelvis_idx, floor_z);
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_leg_pull(
    rig: &mut Rig,
    model: &BiomechanicalModel,
    thigh: usize,
    shin: usize,
    ankle: usize,
    toe: Option<usize>,
    left: bool,
    dragged_role: HumanoidRole,
    target: Vec3,
    plans: &[PinPlan],
    floor_z: f32,
    forward: Vec3,
) {
    let floor_pinned = has_floor_pin(plans)
        && plans.iter().any(|p| {
            p.mode == PinMode::Floor
                && match p.kind {
                    PinKind::Leg { left: l, .. } => l == left,
                    _ => false,
                }
        });
    let mut target = target;
    if floor_pinned {
        target.z = target.z.max(floor_z);
    }
    let outward = if left { Vec3::NEG_X } else { Vec3::X };
    let pole = forward + outward * 0.05;
    match dragged_role {
        HumanoidRole::LShin | HumanoidRole::RShin => {
            let from = rig.world_pos[shin] - rig.world_pos[thigh];
            let to = target - rig.world_pos[thigh];
            rig.rotate_world(thigh, arc_between(from, to));
        }
        HumanoidRole::LToe | HumanoidRole::RToe => {
            let toe_idx = toe.unwrap_or(ankle);
            let foot_rot = rig.world_rot[ankle];
            let rest_offset = rig.rest_world_pos[toe_idx] - rig.rest_world_pos[ankle];
            let local_offset = rig.rest_world_rot[ankle].inverse() * rest_offset;
            let ankle_target = target - foot_rot * local_offset;
            solve_two_bone(rig, model, thigh, shin, ankle, ankle_target, pole);
        }
        _ => {
            solve_two_bone(rig, model, thigh, shin, ankle, target, pole);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_drag_pull(
    rig: &mut Rig,
    model: &BiomechanicalModel,
    spec: &DragSpec,
    plans: &[PinPlan],
    pelvis_idx: usize,
    floor_z: f32,
    forward: Vec3,
    initial: bool,
) {
    let Some(target) = spec.target_pos else {
        return;
    };
    let kind = classify_pull(rig, spec.idx);
    match kind {
        PullKind::Pelvis => {
            if initial {
                let delta = target - rig.world_pos[spec.idx];
                rig.translate_world(spec.idx, delta);
                clamp_pelvis_for_pull(rig, plans, pelvis_idx, floor_z);
            }
        }
        PullKind::Spine => {
            if initial {
                solve_spine_pull(rig, spec.idx, target, plans, pelvis_idx, floor_z);
            }
        }
        PullKind::ArmLeft {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            if initial {
                apply_arm_recruitment(
                    rig, upper, fore, hand, clav, true, target, plans, pelvis_idx, floor_z,
                );
            }
            if dragged_role == HumanoidRole::LForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, model, upper, fore, hand, true, forward, target);
            }
        }
        PullKind::ArmRight {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            if initial {
                apply_arm_recruitment(
                    rig, upper, fore, hand, clav, false, target, plans, pelvis_idx, floor_z,
                );
            }
            if dragged_role == HumanoidRole::RForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, model, upper, fore, hand, false, forward, target);
            }
        }
        PullKind::Leg {
            thigh,
            shin,
            ankle,
            toe,
            left,
            dragged_role,
        } => {
            solve_leg_pull(
                rig,
                model,
                thigh,
                shin,
                ankle,
                toe,
                left,
                dragged_role,
                target,
                plans,
                floor_z,
                forward,
            );
        }
        PullKind::Generic => {
            let chain = spine_chain_to(rig, spec.idx);
            for _ in 0..3 {
                for &a in chain.iter().rev() {
                    aim_joint(rig, a, spec.idx, target, 0.3);
                }
            }
        }
    }
}

fn solve_drag_rotate(rig: &mut Rig, model: &BiomechanicalModel, spec: &DragSpec) {
    if let Some(rot) = spec.target_rot {
        for chain in &model.forearms {
            if chain.hand == spec.idx && !chain.serial_to_hand {
                for &(_, h) in &chain.helpers {
                    rig.local_rot[h.idx] = rig.rest_local_rot[h.idx];
                }
            }
        }
        rig.set_world_rot(spec.idx, rot);
    }
}

#[allow(clippy::too_many_arguments)]
fn maintain_limb_drag(
    rig: &mut Rig,
    model: &BiomechanicalModel,
    spec: &DragSpec,
    pelvis_idx: usize,
    floor_z: f32,
    forward: Vec3,
    plans: &[PinPlan],
) {
    if spec.mode != DragMode::Pull {
        return;
    }
    let Some(target) = spec.target_pos else {
        return;
    };
    match classify_pull(rig, spec.idx) {
        PullKind::ArmLeft {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            apply_arm_recruitment(
                rig, upper, fore, hand, clav, true, target, plans, pelvis_idx, floor_z,
            );
            if dragged_role == HumanoidRole::LForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, model, upper, fore, hand, true, forward, target);
            }
        }
        PullKind::ArmRight {
            upper,
            fore,
            hand,
            clav,
            dragged_role,
        } => {
            apply_arm_recruitment(
                rig, upper, fore, hand, clav, false, target, plans, pelvis_idx, floor_z,
            );
            if dragged_role == HumanoidRole::RForearm {
                let from = rig.world_pos[fore] - rig.world_pos[upper];
                let to = target - rig.world_pos[upper];
                rig.rotate_world(upper, arc_between(from, to));
            } else {
                apply_arm_analytic(rig, model, upper, fore, hand, false, forward, target);
            }
        }
        PullKind::Leg {
            thigh,
            shin,
            ankle,
            toe,
            left,
            dragged_role,
        } => {
            solve_leg_pull(
                rig,
                model,
                thigh,
                shin,
                ankle,
                toe,
                left,
                dragged_role,
                target,
                plans,
                floor_z,
                forward,
            );
        }
        PullKind::Pelvis | PullKind::Spine | PullKind::Generic => {}
    }
}

fn role_mass(role: HumanoidRole) -> f32 {
    match role {
        HumanoidRole::Pelvis => 0.16,
        HumanoidRole::Spine | HumanoidRole::Spine1 => 0.11,
        HumanoidRole::Chest => 0.10,
        HumanoidRole::Neck | HumanoidRole::Head => 0.04,
        HumanoidRole::LUpperArm | HumanoidRole::RUpperArm => 0.03,
        HumanoidRole::LForearm | HumanoidRole::RForearm => 0.025,
        HumanoidRole::LHand | HumanoidRole::RHand => 0.025,
        HumanoidRole::LThigh | HumanoidRole::RThigh => 0.10,
        HumanoidRole::LShin | HumanoidRole::RShin => 0.065,
        HumanoidRole::LFoot | HumanoidRole::RFoot => 0.065,
        HumanoidRole::LToe | HumanoidRole::RToe => 0.02,
        HumanoidRole::LShoulder | HumanoidRole::RShoulder => 0.02,
    }
}

fn compute_com(rig: &Rig) -> Vec3 {
    let n = rig.world_pos.len();
    if n == 0 {
        return Vec3::ZERO;
    }
    let mut weighted = Vec3::ZERO;
    let mut total_weight = 0.0;
    let mut recognized = 0usize;
    for i in 0..n {
        if let Some(role) = rig.roles[i] {
            let w = role_mass(role);
            weighted += rig.world_pos[i] * w;
            total_weight += w;
            recognized += 1;
        }
    }
    if recognized == 0 || total_weight <= 1e-6 {
        let mut sum = Vec3::ZERO;
        for p in &rig.world_pos {
            sum += *p;
        }
        return sum / n as f32;
    }
    weighted / total_weight
}

fn floor_support_points(plans: &[PinPlan]) -> Vec<Vec2> {
    let mut points: Vec<Vec2> = Vec::new();
    for plan in plans {
        if plan.mode != PinMode::Floor {
            continue;
        }
        if !matches!(plan.kind, PinKind::Leg { .. }) {
            continue;
        }
        let p = Vec2::new(plan.joint_target.x, plan.joint_target.y);
        if !points.iter().any(|q| q.distance_squared(p) < 1e-10) {
            points.push(p);
        }
    }
    points
}

fn convex_hull_2d(points: &[Vec2]) -> Vec<Vec2> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-12);
    if pts.len() <= 1 {
        return pts;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| -> f32 {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    };
    let mut lower: Vec<Vec2> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 {
            let n = lower.len();
            if cross(lower[n - 2], lower[n - 1], *p) <= 0.0 {
                lower.pop();
            } else {
                break;
            }
        }
        lower.push(*p);
    }
    let mut upper: Vec<Vec2> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 {
            let n = upper.len();
            if cross(upper[n - 2], upper[n - 1], *p) <= 0.0 {
                upper.pop();
            } else {
                break;
            }
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.is_empty() { pts } else { lower }
}

fn closest_on_segment(p: Vec2, a: Vec2, b: Vec2) -> (Vec2, f32) {
    let ab = b - a;
    let denom = ab.length_squared();
    let t = if denom > 1e-12 {
        ((p - a).dot(ab) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest = a + ab * t;
    (closest, p.distance(closest))
}

fn point_in_convex_polygon(p: Vec2, hull: &[Vec2]) -> bool {
    let n = hull.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let edge = b - a;
        let rel = p - a;
        let cross = edge.x * rel.y - edge.y * rel.x;
        if cross < -1e-6 {
            return false;
        }
    }
    true
}

/// Returns `(support_distance, closest_point_in_support)` for a 2D CoM point.
fn support_query(points: &[Vec2], p: Vec2) -> (f32, Vec2) {
    if points.is_empty() {
        return (0.0, p);
    }
    if points.len() == 1 {
        let c = points[0];
        let radius = 0.05;
        let delta = p - c;
        let dist = delta.length();
        if dist <= radius {
            return (0.0, p);
        }
        let dir = delta / dist;
        return (dist - radius, c + dir * radius);
    }
    let hull = convex_hull_2d(points);
    if hull.len() <= 1 {
        let c = hull.first().copied().unwrap_or(points[0]);
        let delta = p - c;
        let dist = delta.length();
        let radius = 0.05;
        if dist <= radius {
            return (0.0, p);
        }
        return (dist - radius, c + delta / dist * radius);
    }
    let padding = 0.03;
    let (hull_closest, hull_dist) = if hull.len() == 2 {
        closest_on_segment(p, hull[0], hull[1])
    } else if point_in_convex_polygon(p, &hull) {
        (p, 0.0)
    } else {
        let mut best = (hull[0], f32::INFINITY);
        for i in 0..hull.len() {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            let (closest, dist) = closest_on_segment(p, a, b);
            if dist < best.1 {
                best = (closest, dist);
            }
        }
        best
    };
    if hull_dist <= padding {
        return (0.0, p);
    }
    let dir = (p - hull_closest) / hull_dist;
    let closest = hull_closest + dir * padding;
    (hull_dist - padding, closest)
}

fn max_pin_error(rig: &Rig, plans: &[PinPlan]) -> f32 {
    plans.iter().fold(0.0f32, |worst, plan| {
        let err = rig.world_pos[plan.joint_idx].distance(plan.joint_target);
        if err.is_finite() {
            worst.max(err)
        } else {
            worst
        }
    })
}

fn build_rig<'a>(joints: &'a [JointInput]) -> Result<(Rig, HashMap<&'a str, usize>)> {
    let n = joints.len();
    let mut ids: HashMap<&'a str, usize> = HashMap::with_capacity(n);
    let mut tokens: Vec<String> = Vec::with_capacity(n);
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roles: Vec<Option<HumanoidRole>> = Vec::with_capacity(n);
    let mut local_pos: Vec<Vec3> = Vec::with_capacity(n);
    let mut local_rot: Vec<Quat> = Vec::with_capacity(n);
    let mut rest_local_pos: Vec<Vec3> = Vec::with_capacity(n);
    let mut rest_local_rot: Vec<Quat> = Vec::with_capacity(n);

    for (i, joint) in joints.iter().enumerate() {
        ensure!(!joint.id.is_empty(), "joint id must not be empty");
        ensure!(
            ids.insert(joint.id.as_str(), i).is_none(),
            "duplicate joint id `{}`",
            joint.id
        );
        let token = normalize_bone_token(&joint.id);
        let lp = parse_vec3(joint.local_pos, "joint local_pos")?;
        let lr = parse_quat(joint.local_rot, "joint local_rot")?;
        let rlp = match joint.rest_local_pos {
            Some(v) => parse_vec3(v, "joint rest_local_pos")?,
            None => lp,
        };
        let rlr = match joint.rest_local_rot {
            Some(v) => parse_quat(v, "joint rest_local_rot")?,
            None => lr,
        };
        local_pos.push(lp);
        local_rot.push(lr);
        rest_local_pos.push(rlp);
        rest_local_rot.push(rlr);
        roles.push(
            joint
                .role
                .or_else(|| HumanoidRole::from_bone_name(&token)),
        );
        tokens.push(token);
    }

    let has_primary_pelvis = joints.iter().enumerate().any(|(i, j)| {
        roles[i] == Some(HumanoidRole::Pelvis)
            && (j.role.is_some() || tokens[i].as_str() != "body_world")
    });
    if has_primary_pelvis {
        for (i, j) in joints.iter().enumerate() {
            if j.role.is_none() && tokens[i].as_str() == "body_world" {
                roles[i] = None;
            }
        }
    }

    for (i, joint) in joints.iter().enumerate() {
        if let Some(parent_id) = &joint.parent {
            let &p = ids
                .get(parent_id.as_str())
                .ok_or_else(|| anyhow!("joint `{}` has unknown parent `{parent_id}`", joint.id))?;
            ensure!(p != i, "joint `{}` cannot parent itself", joint.id);
            parent[i] = Some(p);
            children[p].push(i);
        }
    }

    let mut state = vec![0u8; n];
    let mut order = Vec::with_capacity(n);
    let mut order_pos = vec![0usize; n];
    let mut subtree_end = vec![0usize; n];
    for i in 0..n {
        if state[i] == 0 {
            walk_order(
                i,
                &children,
                &mut state,
                &mut order,
                &mut order_pos,
                &mut subtree_end,
            )?;
        }
    }

    let mut rig = Rig {
        tokens,
        roles,
        parent,
        order,
        active_order: Vec::new(),
        active_mask: Vec::new(),
        order_pos,
        subtree_end,
        local_pos,
        local_rot,
        rest_local_pos,
        rest_local_rot,
        world_pos: vec![Vec3::ZERO; n],
        world_rot: vec![Quat::IDENTITY; n],
        rest_world_pos: Vec::new(),
        rest_world_rot: Vec::new(),
    };
    rig.compute_rest_fk();
    rig.fk();
    Ok((rig, ids))
}

/// Solve a full-body IK request with pinned feet, optional drag, CoM balance and
/// hard biomechanical joint constraints.
pub fn solve_fullbody_ik(req: &FullBodyIkRequest) -> Result<FullBodyIkResult> {
    let start = Instant::now();
    ensure!(req.floor_z.is_finite(), "floor_z must be finite");
    let iterations = req.iterations.max(1);
    let n = req.joints.len();

    let (mut rig, ids) = build_rig(&req.joints)?;
    let pelvis_idx = rig
        .role_idx(HumanoidRole::Pelvis)
        .or_else(|| rig.order.first().copied())
        .unwrap_or(0);
    let forward = determine_forward(&rig);
    let model = build_biomechanical_model(&rig, forward);
    let plans = build_pin_plans(&rig, &req.pins, req.floor_z, &ids)?;

    let drag = if let Some(d) = &req.drag {
        let &idx = ids
            .get(d.joint_id.as_str())
            .ok_or_else(|| anyhow!("drag joint `{}` not found", d.joint_id))?;
        match d.mode {
            DragMode::Pull => {
                let pos = d
                    .target_pos
                    .ok_or_else(|| anyhow!("pull drag requires target_pos"))?;
                Some(DragSpec {
                    idx,
                    mode: d.mode,
                    target_pos: Some(parse_vec3(pos, "drag target_pos")?),
                    target_rot: None,
                })
            }
            DragMode::Rotate => {
                let rot = d
                    .target_rot
                    .ok_or_else(|| anyhow!("rotate drag requires target_rot"))?;
                Some(DragSpec {
                    idx,
                    mode: d.mode,
                    target_pos: None,
                    target_rot: Some(parse_quat(rot, "drag target_rot")?),
                })
            }
        }
    } else {
        None
    };

    // Mark only IK-relevant joints (and their ancestors) active during iterative solving
    // so large finger/face/prop leaf subtrees are updated once at the end.
    if n > 0 {
        let mut active = vec![false; n];
        let mut mark = |mut idx: usize| {
            while !active[idx] {
                active[idx] = true;
                match rig.parent[idx] {
                    Some(p) => idx = p,
                    None => break,
                }
            }
        };
        mark(pelvis_idx);
        for (i, r) in rig.roles.iter().enumerate() {
            if r.is_some() {
                mark(i);
            }
        }
        for chain in &model.forearms {
            mark(chain.fore);
            mark(chain.hand);
            for &(_, h) in &chain.helpers {
                mark(h.idx);
            }
        }
        for p in &plans {
            mark(p.joint_idx);
        }
        if let Some(d) = &drag {
            mark(d.idx);
        }
        rig.active_order = rig
            .order
            .iter()
            .copied()
            .filter(|&i| active[i])
            .collect();
        rig.active_mask = active;
    }

    let support_points = floor_support_points(&plans);
    let needs_solver = drag.is_some() || !plans.is_empty() || req.balance;

    if needs_solver {
        if let Some(spec) = &drag {
            if spec.mode == DragMode::Pull {
                solve_drag_pull(
                    &mut rig,
                    &model,
                    spec,
                    &plans,
                    pelvis_idx,
                    req.floor_z,
                    forward,
                    true,
                );
            } else {
                solve_drag_rotate(&mut rig, &model, spec);
            }
        }
        enforce_biomechanical_limits(&mut rig, &model);

        for _ in 0..iterations {
            if let Some(spec) = &drag {
                if spec.mode == DragMode::Pull {
                    maintain_limb_drag(
                        &mut rig,
                        &model,
                        spec,
                        pelvis_idx,
                        req.floor_z,
                        forward,
                        &plans,
                    );
                } else {
                    solve_drag_rotate(&mut rig, &model, spec);
                }
            }
            enforce_pins(
                &mut rig,
                &model,
                &plans,
                pelvis_idx,
                req.floor_z,
                forward,
                drag.as_ref().map(|d| d.idx),
            );

            if req.balance && !support_points.is_empty() {
                let com = compute_com(&rig);
                let com_xy = Vec2::new(com.x, com.y);
                let (support_distance, closest) = support_query(&support_points, com_xy);
                if support_distance > 1e-5 {
                    let shift = (closest - com_xy) * 0.85;
                    rig.translate_world(pelvis_idx, Vec3::new(shift.x, shift.y, 0.0));
                    if !plans.is_empty() {
                        project_pelvis_for_pins(
                            &mut rig,
                            &plans,
                            pelvis_idx,
                            req.floor_z,
                            0.9995,
                            req.floor_z + FLOOR_EPS,
                        );
                    }
                    enforce_pins(
                        &mut rig,
                        &model,
                        &plans,
                        pelvis_idx,
                        req.floor_z,
                        forward,
                        drag.as_ref().map(|d| d.idx),
                    );
                    if let Some(spec) = &drag {
                        maintain_limb_drag(
                            &mut rig,
                            &model,
                            spec,
                            pelvis_idx,
                            req.floor_z,
                            forward,
                            &plans,
                        );
                        enforce_pins(
                            &mut rig,
                            &model,
                            &plans,
                            pelvis_idx,
                            req.floor_z,
                            forward,
                            drag.as_ref().map(|d| d.idx),
                        );
                    }
                }
            }
            enforce_biomechanical_limits(&mut rig, &model);
        }
    }

    // Final authoritative anatomical clamp + full FK pass across all leaf bones.
    if n > 0 {
        enforce_biomechanical_limits(&mut rig, &model);
        rig.fk();
    }

    let joints: Vec<SolvedJoint> = (0..n)
        .map(|i| SolvedJoint {
            id: req.joints[i].id.clone(),
            local_pos: rig.local_pos[i].to_array(),
            local_rot: rig.local_rot[i].to_array(),
            world_pos: rig.world_pos[i].to_array(),
            world_rot: rig.world_rot[i].to_array(),
        })
        .collect();
    let com = compute_com(&rig);
    let support_distance = if support_points.is_empty() {
        0.0
    } else {
        support_query(&support_points, Vec2::new(com.x, com.y)).0
    };
    let pin_error = max_pin_error(&rig, &plans);
    let solve_us = start.elapsed().as_micros() as u64;

    Ok(FullBodyIkResult {
        joints,
        com: com.to_array(),
        support_distance,
        max_pin_error: pin_error,
        solve_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint(
        id: &str,
        parent: Option<&str>,
        role: Option<HumanoidRole>,
        local_pos: [f32; 3],
    ) -> JointInput {
        JointInput {
            id: id.to_string(),
            parent: parent.map(ToString::to_string),
            role,
            local_pos,
            local_rot: [0.0, 0.0, 0.0, 1.0],
            rest_local_pos: Some(local_pos),
            rest_local_rot: Some([0.0, 0.0, 0.0, 1.0]),
        }
    }

    fn humanoid() -> Vec<JointInput> {
        vec![
            joint("c_hip", None, Some(HumanoidRole::Pelvis), [0.0, 0.0, 1.0]),
            joint(
                "c_spine0",
                Some("c_hip"),
                Some(HumanoidRole::Spine),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "c_spine1",
                Some("c_spine0"),
                Some(HumanoidRole::Spine1),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "c_spine2",
                Some("c_spine1"),
                Some(HumanoidRole::Chest),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "c_neck",
                Some("c_spine2"),
                Some(HumanoidRole::Neck),
                [0.0, 0.0, 0.12],
            ),
            joint(
                "c_head",
                Some("c_neck"),
                Some(HumanoidRole::Head),
                [0.0, 0.0, 0.15],
            ),
            joint(
                "l_clavicle",
                Some("c_spine2"),
                Some(HumanoidRole::LShoulder),
                [-0.10, 0.0, 0.08],
            ),
            joint(
                "l_uparm",
                Some("l_clavicle"),
                Some(HumanoidRole::LUpperArm),
                [-0.15, 0.0, 0.0],
            ),
            joint(
                "l_lowarm",
                Some("l_uparm"),
                Some(HumanoidRole::LForearm),
                [-0.30, 0.0, 0.0],
            ),
            joint(
                "l_wrist",
                Some("l_lowarm"),
                Some(HumanoidRole::LHand),
                [-0.28, 0.0, 0.0],
            ),
            joint(
                "r_clavicle",
                Some("c_spine2"),
                Some(HumanoidRole::RShoulder),
                [0.10, 0.0, 0.08],
            ),
            joint(
                "r_uparm",
                Some("r_clavicle"),
                Some(HumanoidRole::RUpperArm),
                [0.15, 0.0, 0.0],
            ),
            joint(
                "r_lowarm",
                Some("r_uparm"),
                Some(HumanoidRole::RForearm),
                [0.30, 0.0, 0.0],
            ),
            joint(
                "r_wrist",
                Some("r_lowarm"),
                Some(HumanoidRole::RHand),
                [0.28, 0.0, 0.0],
            ),
            joint(
                "l_upleg",
                Some("c_hip"),
                Some(HumanoidRole::LThigh),
                [-0.10, 0.0, -0.05],
            ),
            joint(
                "l_lowleg",
                Some("l_upleg"),
                Some(HumanoidRole::LShin),
                [0.0, 0.0, -0.45],
            ),
            joint(
                "l_ankle",
                Some("l_lowleg"),
                Some(HumanoidRole::LFoot),
                [0.0, 0.0, -0.50],
            ),
            joint(
                "l_ball",
                Some("l_ankle"),
                Some(HumanoidRole::LToe),
                [0.0, -0.15, 0.0],
            ),
            joint(
                "r_upleg",
                Some("c_hip"),
                Some(HumanoidRole::RThigh),
                [0.10, 0.0, -0.05],
            ),
            joint(
                "r_lowleg",
                Some("r_upleg"),
                Some(HumanoidRole::RShin),
                [0.0, 0.0, -0.45],
            ),
            joint(
                "r_ankle",
                Some("r_lowleg"),
                Some(HumanoidRole::RFoot),
                [0.0, 0.0, -0.50],
            ),
            joint(
                "r_ball",
                Some("r_ankle"),
                Some(HumanoidRole::RToe),
                [0.0, -0.15, 0.0],
            ),
        ]
    }

    fn humanoid_with_4bone_forearm_twist() -> Vec<JointInput> {
        let mut joints = humanoid();
        for (fore, side, sign) in [("l_lowarm", "l", -1.0_f32), ("r_lowarm", "r", 1.0_f32)] {
            for k in 1..=4 {
                let frac = k as f32 * 0.25;
                joints.push(joint(
                    &format!("{side}_forearm_twist_{k}"),
                    Some(fore),
                    None,
                    [sign * 0.28 * frac, 0.0, 0.0],
                ));
            }
        }
        joints
    }

    fn rotation_angle(a: [f32; 4], b: [f32; 4]) -> f32 {
        let qa = Quat::from_xyzw(a[0], a[1], a[2], a[3]);
        let qb = Quat::from_xyzw(b[0], b[1], b[2], b[3]);
        qa.angle_between(qb)
    }

    /// Assert every solved pose satisfies 1-DOF elbow/knee hinges and wrist bounds.
    fn assert_pose_biomechanics(req_joints: &[JointInput], solved: &FullBodyIkResult) {
        let mut posed_inputs = req_joints.to_vec();
        for (inp, sol) in posed_inputs.iter_mut().zip(&solved.joints) {
            assert!(sol.world_pos.iter().all(|v| v.is_finite()));
            assert!(sol.world_rot.iter().all(|v| v.is_finite()));
            assert!(sol.local_rot.iter().all(|v| v.is_finite()));
            inp.local_pos = sol.local_pos;
            inp.local_rot = sol.local_rot;
        }
        let (rig, _) = build_rig(&posed_inputs).unwrap();
        let forward = determine_forward(&rig);
        let model = build_biomechanical_model(&rig, forward);
        let eps = deg(0.15);

        // 1. Check 1-DOF elbow (`0°..145°`) and knee (`0°..150°`) hinges.
        for hinge in &model.hinges {
            let d = rig.anatomical_delta(hinge.mid);
            let (s1, s2, twist_hinge) = decompose_swing_twist(
                d,
                hinge.h_rest,
                hinge.f_plane,
                hinge.h_rest.cross(hinge.f_plane),
            );
            let off_axis = (s1 * s1 + s2 * s2).sqrt();
            assert!(
                off_axis <= eps,
                "joint `{}` violated 1-DOF hinge off-axis bend: {:.3}°",
                rig.tokens[hinge.mid],
                off_axis.to_degrees()
            );
            let total_flex = hinge.theta_rest + twist_hinge;
            assert!(
                total_flex >= -eps && total_flex <= hinge.max_flex + eps,
                "joint `{}` flexion {:.2}° outside [0°, {:.1}°]",
                rig.tokens[hinge.mid],
                total_flex.to_degrees(),
                hinge.max_flex.to_degrees()
            );
        }

        // 2. Check wrist flex/extension (`-60°..+70°`), deviation (`-25°..+30°`) and local roll (`-15°..+15°`).
        for chain in &model.forearms {
            let d_hand = rig.anatomical_delta(chain.hand);
            let spec = &chain.wrist_spec;
            let (flex, dev, local_roll) =
                decompose_swing_twist(d_hand, spec.e_twist, spec.e_swing1, spec.e_swing2);
            assert!(
                flex >= WRIST_MIN_FLEX_RAD - eps && flex <= WRIST_MAX_FLEX_RAD + eps,
                "wrist `{}` flex {:.2}° outside [-60°, +70°]",
                rig.tokens[chain.hand],
                flex.to_degrees()
            );
            assert!(
                dev >= WRIST_MIN_DEV_RAD - eps && dev <= WRIST_MAX_DEV_RAD + eps,
                "wrist `{}` deviation {:.2}° outside [-25°, +30°]",
                rig.tokens[chain.hand],
                dev.to_degrees()
            );
            assert!(
                local_roll.abs() <= WRIST_MAX_LOCAL_ROLL_RAD + eps,
                "wrist `{}` local roll {:.2}° outside [-15°, +15°]",
                rig.tokens[chain.hand],
                local_roll.to_degrees()
            );
        }
    }

    #[test]
    fn bone_name_roles_cover_mhr_mixamo_ue_and_generic() {
        assert_eq!(
            HumanoidRole::from_bone_name("c_hip"),
            Some(HumanoidRole::Pelvis)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("root"),
            Some(HumanoidRole::Pelvis)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("mixamorig:LeftForeArm"),
            Some(HumanoidRole::LForearm)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("upperarm_r"),
            Some(HumanoidRole::RUpperArm)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("l_upper_arm"),
            Some(HumanoidRole::LUpperArm)
        );
        assert_eq!(
            HumanoidRole::from_bone_name("l_ball"),
            Some(HumanoidRole::LToe)
        );
        assert_eq!(HumanoidRole::from_bone_name("unknown_finger_03"), None);
    }

    #[test]
    fn wrist_pull_beyond_arm_reach_recruits_spine_and_chest() {
        let mut req = FullBodyIkRequest {
            joints: humanoid(),
            drag: None,
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        let initial = solve_fullbody_ik(&req).unwrap();
        let init_joint = |id: &str| {
            initial
                .joints
                .iter()
                .find(|j| j.id == id)
                .unwrap()
                .world_pos
        };
        let shoulder_before = Vec3::from_array(init_joint("l_uparm"));
        let target = [-1.05_f32, 0.0, 1.72];
        req.drag = Some(DragTarget {
            joint_id: "l_wrist".to_string(),
            mode: DragMode::Pull,
            target_pos: Some(target),
            target_rot: None,
        });

        let solved = solve_fullbody_ik(&req).unwrap();
        assert_pose_biomechanics(&req.joints, &solved);
        let get = |id: &str| solved.joints.iter().find(|j| j.id == id).unwrap();
        let chest = get("c_spine2");
        let spine = get("c_spine0");
        let shoulder_after = Vec3::from_array(get("l_uparm").world_pos);

        let chest_angle = rotation_angle(chest.world_rot, [0.0, 0.0, 0.0, 1.0]);
        let spine_angle = rotation_angle(spine.world_rot, [0.0, 0.0, 0.0, 1.0]);
        assert!(
            chest_angle > 0.01,
            "chest should recruit toward the target, angle = {chest_angle}"
        );
        assert!(
            spine_angle > 0.005,
            "spine should recruit toward the target, angle = {spine_angle}"
        );
        assert!(
            chest_angle < 1.5,
            "recruitment should stay smooth: {chest_angle}"
        );

        let target_v = Vec3::from_array(target);
        let before_dist = shoulder_before.distance(target_v);
        let after_dist = shoulder_after.distance(target_v);
        assert!(
            after_dist < before_dist - 1e-4,
            "shoulder should move toward the target: {before_dist} -> {after_dist}"
        );
    }

    #[test]
    fn overhead_arm_raise_automatically_elevates_clavicle() {
        let joints = humanoid();
        let req = FullBodyIkRequest {
            joints: joints.clone(),
            drag: Some(DragTarget {
                joint_id: "l_wrist".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([-0.22, -0.10, 2.02]),
                target_rot: None,
            }),
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: 16,
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert_pose_biomechanics(&joints, &solved);
        let clav_z = solved
            .joints
            .iter()
            .find(|j| j.id == "l_uparm")
            .unwrap()
            .world_pos[2];
        // Rest shoulder Z is 1.53 m; raising arm overhead should elevate the shoulder socket via clavicle lift.
        assert!(
            clav_z > 1.55,
            "expected clavicle elevation to lift shoulder above 1.55 m, got {clav_z}"
        );
    }

    #[test]
    fn four_bone_forearm_twist_distributes_wrist_roll_linearly() {
        let joints = humanoid_with_4bone_forearm_twist();
        // Twist left wrist 80° around forearm shaft (-X) + 95° broken wrist bend (must clamp!).
        let extreme_rot = (Quat::from_axis_angle(Vec3::NEG_X, deg(80.0))
            * Quat::from_axis_angle(Vec3::Y, deg(95.0)))
        .normalize();
        let req = FullBodyIkRequest {
            joints: joints.clone(),
            drag: Some(DragTarget {
                joint_id: "l_wrist".to_string(),
                mode: DragMode::Rotate,
                target_pos: None,
                target_rot: Some(extreme_rot.to_array()),
            }),
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: 12,
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert_pose_biomechanics(&joints, &solved);

        let twist_angles: Vec<f32> = (1..=4)
            .map(|k| {
                let id = format!("l_forearm_twist_{k}");
                let j = solved.joints.iter().find(|j| j.id == id).unwrap();
                let q = canonical_quat(Quat::from_array(j.local_rot));
                2.0 * q.xyz().dot(Vec3::NEG_X).atan2(q.w).to_degrees()
            })
            .collect();

        // Expect linear distribution 0.25 : 0.50 : 0.75 : 1.00 of forearm pronation (~68°).
        let full = twist_angles[3];
        assert!(
            full > 50.0 && full <= 75.1,
            "expected ~68° full forearm twist, got {twist_angles:?}"
        );
        for (idx, frac) in [0.25_f32, 0.50, 0.75, 1.00].into_iter().enumerate() {
            let expected = full * frac;
            assert!(
                (twist_angles[idx] - expected).abs() < 0.25,
                "twist bone {} expected {:.2}°, got {:.2}° ({twist_angles:?})",
                idx + 1,
                expected,
                twist_angles[idx]
            );
        }
    }

    #[test]
    fn floor_pinned_ankles_hold_during_squat() {
        let pins = vec![
            PinConstraint {
                joint_id: "l_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [-0.10, 0.0, 0.0],
                target_rot: None,
            },
            PinConstraint {
                joint_id: "r_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [0.10, 0.0, 0.0],
                target_rot: None,
            },
        ];
        let joints = humanoid();
        let req = FullBodyIkRequest {
            joints: joints.clone(),
            drag: Some(DragTarget {
                joint_id: "c_hip".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([0.0, 0.0, 0.70]),
                target_rot: None,
            }),
            pins: pins.clone(),
            balance: false,
            floor_z: 0.0,
            iterations: 24,
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert_pose_biomechanics(&joints, &solved);
        assert!(
            solved.max_pin_error < 0.001,
            "pin error too large: {}",
            solved.max_pin_error
        );
        for pin in &pins {
            let j = solved.joints.iter().find(|j| j.id == pin.joint_id).unwrap();
            let pos = Vec3::from_array(j.world_pos);
            assert!(
                (pos.z - pin.target_pos[2]).abs() < 0.001,
                "{} z drifted: {}",
                pin.joint_id,
                pos.z
            );
            assert!(
                (pos.x - pin.target_pos[0]).abs() < 0.001
                    && (pos.y - pin.target_pos[1]).abs() < 0.001,
                "{} XZ drifted: {pos:?}",
                pin.joint_id
            );
        }
        let hip = solved.joints.iter().find(|j| j.id == "c_hip").unwrap();
        let hip_z = hip.world_pos[2];
        assert!(
            (hip_z - 0.70).abs() < 0.02,
            "pelvis squat target missed: {hip_z}"
        );
        for toe_id in ["l_ball", "r_ball"] {
            let toe = solved.joints.iter().find(|j| j.id == toe_id).unwrap();
            assert!(toe.world_pos[2] >= -0.001, "{toe_id} dipped below floor");
        }
    }

    #[test]
    fn floor_pinned_ankle_levels_dropped_toe_above_floor() {
        let mut joints = humanoid();
        for j in &mut joints {
            if matches!(j.id.as_str(), "l_ball" | "r_ball") {
                j.local_pos[2] = -0.03;
                j.rest_local_pos = Some(j.local_pos);
            }
        }
        let pins = vec![
            PinConstraint {
                joint_id: "l_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [-0.10, 0.0, 0.0],
                target_rot: None,
            },
            PinConstraint {
                joint_id: "r_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [0.10, 0.0, 0.0],
                target_rot: None,
            },
        ];
        let req = FullBodyIkRequest {
            joints: joints.clone(),
            drag: None,
            pins,
            balance: false,
            floor_z: 0.0,
            iterations: 8,
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert_pose_biomechanics(&joints, &solved);
        for j in &solved.joints {
            assert!(
                j.world_pos[2] >= -1e-3,
                "joint `{}` penetrates floor: z={}",
                j.id,
                j.world_pos[2]
            );
        }
    }

    #[test]
    fn balance_keeps_com_inside_support_during_lateral_reach() {
        let mut joints = humanoid();
        for j in &mut joints {
            if matches!(j.id.as_str(), "l_upleg" | "l_lowleg" | "l_ankle" | "l_ball") {
                j.local_pos[0] *= 0.6;
                j.rest_local_pos = Some(j.local_pos);
            }
            if matches!(j.id.as_str(), "r_upleg" | "r_lowleg" | "r_ankle" | "r_ball") {
                j.local_pos[0] *= 0.6;
                j.rest_local_pos = Some(j.local_pos);
            }
            if j.id == "c_hip" {
                j.local_pos[2] = 0.92;
                j.rest_local_pos = Some(j.local_pos);
            }
        }
        let pins = vec![
            PinConstraint {
                joint_id: "l_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [-0.06, 0.0, 0.0],
                target_rot: None,
            },
            PinConstraint {
                joint_id: "r_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [0.06, 0.0, 0.0],
                target_rot: None,
            },
        ];
        let make_req = |balance: bool| FullBodyIkRequest {
            joints: joints.clone(),
            drag: Some(DragTarget {
                joint_id: "c_spine2".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([0.85, 0.0, 1.35]),
                target_rot: None,
            }),
            pins: pins.clone(),
            balance,
            floor_z: 0.0,
            iterations: 24,
        };
        let unbalanced = solve_fullbody_ik(&make_req(false)).unwrap();
        let balanced = solve_fullbody_ik(&make_req(true)).unwrap();
        assert_pose_biomechanics(&joints, &unbalanced);
        assert_pose_biomechanics(&joints, &balanced);
        let hip_unbalanced = unbalanced
            .joints
            .iter()
            .find(|j| j.id == "c_hip")
            .unwrap()
            .world_pos[0];
        let hip_balanced = balanced
            .joints
            .iter()
            .find(|j| j.id == "c_hip")
            .unwrap()
            .world_pos[0];

        assert!(
            unbalanced.support_distance > 0.01,
            "lateral reach should put unbalanced CoM outside support: {}",
            unbalanced.support_distance
        );
        assert!(
            balanced.support_distance <= 1e-3,
            "balanced CoM should stay inside support: {}",
            balanced.support_distance
        );
        assert!(
            balanced.support_distance < unbalanced.support_distance,
            "balance must reduce support distance"
        );
        assert!(
            hip_balanced < hip_unbalanced - 0.01,
            "balance should shift pelvis back toward support: {hip_unbalanced} -> {hip_balanced}"
        );
        for (res, name) in [(&unbalanced, "unbalanced"), (&balanced, "balanced")] {
            assert!(
                res.max_pin_error < 0.001,
                "{name} pins drifted: {}",
                res.max_pin_error
            );
        }
    }

    fn mhr_133_joints() -> Vec<JointInput> {
        let mut joints = humanoid_with_4bone_forearm_twist();
        let base_count = joints.len();
        for i in 0..(133 - base_count) {
            let parent = if i < 30 {
                "l_wrist"
            } else if i < 60 {
                "r_wrist"
            } else if i < 80 {
                "c_head"
            } else if i < 95 {
                "l_ball"
            } else {
                "r_ball"
            };
            joints.push(joint(
                &format!("mhr_extra_{i:03}"),
                Some(parent),
                None,
                [0.0005 * (i as f32 + 1.0), 0.0, 0.0],
            ));
        }
        assert_eq!(joints.len(), 133);
        joints
    }

    #[test]
    fn solves_133_bone_mhr_humanoid_under_two_milliseconds() {
        let joints = mhr_133_joints();
        let req = FullBodyIkRequest {
            joints: joints.clone(),
            drag: Some(DragTarget {
                joint_id: "l_wrist".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([-0.70, -0.10, 1.60]),
                target_rot: None,
            }),
            pins: vec![
                PinConstraint {
                    joint_id: "l_ankle".to_string(),
                    mode: PinMode::Floor,
                    target_pos: [-0.10, 0.0, 0.0],
                    target_rot: None,
                },
                PinConstraint {
                    joint_id: "r_ankle".to_string(),
                    mode: PinMode::Floor,
                    target_pos: [0.10, 0.0, 0.0],
                    target_rot: None,
                },
            ],
            balance: true,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert_eq!(solved.joints.len(), 133);
        assert_pose_biomechanics(&joints, &solved);
        assert!(
            solved.solve_us < 2000,
            "full-body solve took {} us (expected < 2000 us)",
            solved.solve_us
        );
    }

    #[test]
    fn fuzz_200_adversarial_drags_satisfy_all_biomechanical_bounds_under_2ms() {
        let base_joints = mhr_133_joints();
        let drag_joints = [
            "l_wrist",
            "r_wrist",
            "l_lowarm",
            "r_lowarm",
            "l_ankle",
            "r_ankle",
            "l_lowleg",
            "r_lowleg",
            "c_spine2",
            "c_head",
            "c_hip",
        ];
        let pins = vec![
            PinConstraint {
                joint_id: "l_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [-0.10, 0.0, 0.0],
                target_rot: None,
            },
            PinConstraint {
                joint_id: "r_ankle".to_string(),
                mode: PinMode::Floor,
                target_pos: [0.10, 0.0, 0.0],
                target_rot: None,
            },
        ];

        // Deterministic xorshift64 PRNG covering 200 extreme adversarial pull & rotate targets:
        // behind the back, straight overhead, inside the ribcage, below floor, and 180° twisted rotations.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32) / ((1u64 << 24) as f32)
        };

        for case_idx in 0..200 {
            let mut joints = base_joints.clone();
            // Inject adversarial pre-twisted local rotations on limbs on odd cases to ensure
            // even broken input poses are clamped strictly back into anatomical bounds.
            if case_idx % 2 == 1 {
                for j in &mut joints {
                    if matches!(
                        j.id.as_str(),
                        "l_lowarm" | "r_lowarm" | "l_lowleg" | "r_lowleg" | "l_wrist" | "r_wrist"
                    ) {
                        let q = Quat::from_xyzw(
                            next_f32() * 2.0 - 1.0,
                            next_f32() * 2.0 - 1.0,
                            next_f32() * 2.0 - 1.0,
                            next_f32() * 2.0 - 1.0,
                        )
                        .normalize();
                        j.local_rot = q.to_array();
                    }
                }
            }

            let joint_id = drag_joints[case_idx % drag_joints.len()].to_string();
            let drag = if case_idx % 3 == 2 {
                let q = Quat::from_xyzw(
                    next_f32() * 2.0 - 1.0,
                    next_f32() * 2.0 - 1.0,
                    next_f32() * 2.0 - 1.0,
                    (next_f32() * 2.0 - 1.0).max(1e-3),
                )
                .normalize();
                DragTarget {
                    joint_id,
                    mode: DragMode::Rotate,
                    target_pos: None,
                    target_rot: Some(q.to_array()),
                }
            } else {
                let target_pos = match case_idx % 5 {
                    // Behind the back / across opposite scapula
                    0 => [
                        (next_f32() * 2.0 - 1.0) * 0.9,
                        0.35 + next_f32() * 0.9,
                        0.7 + next_f32() * 1.1,
                    ],
                    // Straight overhead / hyper-reach
                    1 => [
                        (next_f32() * 2.0 - 1.0) * 0.4,
                        (next_f32() * 2.0 - 1.0) * 0.4,
                        2.1 + next_f32() * 1.2,
                    ],
                    // Inside the ribcage / collapsed zero-distance target
                    2 => [
                        (next_f32() * 2.0 - 1.0) * 0.08,
                        (next_f32() * 2.0 - 1.0) * 0.06,
                        1.15 + next_f32() * 0.30,
                    ],
                    // Extreme below-floor / lateral lunge
                    3 => [
                        (next_f32() * 2.0 - 1.0) * 2.5,
                        (next_f32() * 2.0 - 1.0) * 2.5,
                        -0.8 + next_f32() * 0.9,
                    ],
                    // Wide uniform workspace
                    _ => [
                        (next_f32() * 2.0 - 1.0) * 1.8,
                        (next_f32() * 2.0 - 1.0) * 1.8,
                        next_f32() * 2.6 - 0.3,
                    ],
                };
                DragTarget {
                    joint_id,
                    mode: DragMode::Pull,
                    target_pos: Some(target_pos),
                    target_rot: None,
                }
            };

            let req = FullBodyIkRequest {
                joints: joints.clone(),
                drag: Some(drag),
                pins: if case_idx % 4 == 0 {
                    Vec::new()
                } else {
                    pins.clone()
                },
                balance: case_idx % 2 == 0,
                floor_z: 0.0,
                iterations: default_iters(),
            };
            let solved = solve_fullbody_ik(&req).unwrap();
            assert_pose_biomechanics(&joints, &solved);
            #[cfg(not(debug_assertions))]
            assert!(
                solved.solve_us < 2000,
                "case {case_idx} took {} us (expected < 2000 us)",
                solved.solve_us
            );
            assert!(
                solved.solve_us < 15_000,
                "case {case_idx} took {} us",
                solved.solve_us
            );
        }
    }

    #[test]
    fn rejects_cycles_and_non_finite_inputs() {
        let joints = vec![
            joint("a", Some("b"), None, [0.0, 0.0, 0.0]),
            joint("b", Some("a"), None, [0.0, 0.0, 0.0]),
        ];
        let req = FullBodyIkRequest {
            joints,
            drag: None,
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        assert!(solve_fullbody_ik(&req).is_err());

        let bad = FullBodyIkRequest {
            joints: vec![joint("a", None, None, [f32::NAN, 0.0, 0.0])],
            drag: None,
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: default_iters(),
        };
        assert!(solve_fullbody_ik(&bad).is_err());
    }

    #[test]
    fn accepts_iteration_count_above_previous_cap() {
        let joints = humanoid();
        let req = FullBodyIkRequest {
            joints: joints.clone(),
            drag: Some(DragTarget {
                joint_id: "l_wrist".to_string(),
                mode: DragMode::Pull,
                target_pos: Some([-1.05, 0.0, 1.72]),
                target_rot: None,
            }),
            pins: Vec::new(),
            balance: false,
            floor_z: 0.0,
            iterations: 100,
        };
        let solved = solve_fullbody_ik(&req).unwrap();
        assert_eq!(solved.joints.len(), joints.len());
        assert_pose_biomechanics(&joints, &solved);
    }
}