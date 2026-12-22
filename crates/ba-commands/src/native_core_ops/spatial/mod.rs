//! spatial.clearance and spatial.section.

pub mod clearance;
pub mod section;
pub mod visual_diff;

use super::NativeRegistry;

pub fn register(reg: &mut NativeRegistry) {
    clearance::register(reg);
    section::register(reg);
}
