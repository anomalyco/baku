//! camera.project and camera.fit.

pub mod fit;
pub mod project;

use super::NativeRegistry;

pub fn register(reg: &mut NativeRegistry) {
    project::register(reg);
    fit::register(reg);
}
