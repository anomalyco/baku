// Same build identity as the ba CLI (BA_BUILD_COMMIT, BA_BUILD_DATE).
mod identity {
    include!("../ba-cli/build_identity.rs");
}

fn main() {
    identity::main();
    if std::env::var_os("CARGO_FEATURE_FARM").is_some() {
        let full = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .unwrap_or_else(|| "unknown".into());
        println!("cargo:rustc-env=BA_FARM_COMMIT={}", full.trim());
    }
}
