// Same build identity as ba-cli and ba-daemon (BA_BUILD_VERSION, BA_BUILD_COMMIT, BA_BUILD_DATE).
mod identity {
    include!("../ba-cli/build_identity.rs");
}

fn main() {
    identity::main();
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libba_ffi.so");
            println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,$ORIGIN");
        }
        Ok("macos") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libba_ffi.dylib");
        }
        _ => {}
    }
}
