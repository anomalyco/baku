// This package's tests link libbaku: see blender-sys/rpath.rs.
include!("../crates/blender-sys/rpath.rs");

fn main() {
    embed_lib_rpath();
}
