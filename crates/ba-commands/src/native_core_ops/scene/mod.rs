//! scene.inspect, scene.object_inspect, scene.validate, scene.overlaps and scene.lint.

pub mod inspect;
pub mod lint;
pub mod overlaps;
pub mod validate;

use super::NativeRegistry;

pub fn register(reg: &mut NativeRegistry) {
    inspect::register(reg);
    validate::register(reg);
    overlaps::register(reg);
    lint::register(reg);
}
