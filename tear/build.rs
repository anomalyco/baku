// This package's tests link libblender_agent: see blender-sys/rpath.rs.
include!("../crates/blender-sys/rpath.rs");

fn main() {
    embed_lib_rpath();
}
