// This package's executables and tests link libblender_agent: see blender-sys/rpath.rs.
include!("../blender-sys/rpath.rs");

fn main() {
    embed_lib_rpath();
}
