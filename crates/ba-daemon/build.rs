// Same build identity as the ba CLI (BA_BUILD_COMMIT, BA_BUILD_DATE), and the runtime search
// path for libblender_agent (blender-sys/rpath.rs).
mod identity {
    include!("../ba-cli/build.rs");
}
include!("../blender-sys/rpath.rs");

fn main() {
    identity::main();
    embed_lib_rpath();
}
