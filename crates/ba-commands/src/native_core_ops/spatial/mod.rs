//! spatial.clearance, spatial.section and spatial.lasso.

pub mod clearance;
pub mod lasso;
pub mod section;
pub mod visual_diff;

use super::NativeRegistry;

pub fn register(reg: &mut NativeRegistry) {
    clearance::register(reg);
    lasso::register(reg);
    section::register(reg);
}
