//! T08 deep: animation, keyframes, easing, drivers, constraints, armatures, skinning, and IK.
#![cfg(unix)]

#[path = "common_g2/mod.rs"]
mod common;

#[path = "t08_anim_rigs_ik_deep/s01_interp_easing.rs"]
mod s01_interp_easing;
#[path = "t08_anim_rigs_ik_deep/s02_multichannel_quat_euler.rs"]
mod s02_multichannel_quat_euler;
#[path = "t08_anim_rigs_ik_deep/s03_extrap_keys_timeline.rs"]
mod s03_extrap_keys_timeline;
#[path = "t08_anim_rigs_ik_deep/s04_fps_shots_mocap.rs"]
mod s04_fps_shots_mocap;
#[path = "t08_anim_rigs_ik_deep/s05_armature_fk.rs"]
mod s05_armature_fk;
#[path = "t08_anim_rigs_ik_deep/s06_bone_roll_pose.rs"]
mod s06_bone_roll_pose;
#[path = "t08_anim_rigs_ik_deep/s07_skinning_weights.rs"]
mod s07_skinning_weights;
#[path = "t08_anim_rigs_ik_deep/s08_ik_fullbody.rs"]
mod s08_ik_fullbody;
#[path = "t08_anim_rigs_ik_deep/s09_constraints_drivers_scrub.rs"]
mod s09_constraints_drivers_scrub;
