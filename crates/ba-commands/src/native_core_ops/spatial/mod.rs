//! spatial.clearance and spatial.section.

pub mod clearance;
pub mod section;

use super::NativeRegistry;

pub fn register(reg: &mut NativeRegistry) {
    clearance::register(reg);
    section::register(reg);
}
