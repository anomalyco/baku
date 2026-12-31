// Same build identity as ba-cli/ba-daemon (BA_BUILD_VERSION, BA_BUILD_COMMIT, BA_BUILD_DATE).
mod build_identity;

use semver::Version;
use std::{env, fs, path::Path};

fn main() {
    build_identity::main();
    println!("cargo:rerun-if-changed=../../blood");
    println!("cargo:rerun-if-changed=../../blood/ba-spec/guide.md");
    println!("cargo:rerun-if-changed=../../.github/release/signing.pub");
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libba_ffi.so");
            println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,$ORIGIN");
        }
        Ok("macos") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libba_ffi.dylib");
        }
        _ => {}
    }
    if env::var_os("CARGO_FEATURE_FARM").is_some() {
        let full = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .unwrap_or_else(|| "unknown".into());
        println!("cargo:rustc-env=BA_FARM_COMMIT={}", full.trim());
    }

    println!("cargo:rerun-if-changed=../../changelog");
    let mut versions = Vec::new();
    for file in fs::read_dir("../../changelog").unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "md") {
            continue;
        }
        let version = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| Version::parse(s).ok())
            .unwrap_or_else(|| panic!("Expected changelog/<semver>.md, got {}", path.display()));
        let markdown = fs::read_to_string(&path).unwrap();
        assert!(!markdown.trim().is_empty(), "Empty {}", path.display());
        versions.push(version);
    }
    versions.sort_unstable_by(|a, b| b.cmp(a));
    assert!(!versions.is_empty(), "No release notes in changelog/");

    let mut source = String::from("&[\n");
    for v in versions {
        source.push_str(&format!(
            r#"    Entry {{ version: "{v}", markdown: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../changelog/{v}.md")) }},
"#
        ));
    }
    source.push_str("]\n");
    let out_dir = Path::new(&env::var_os("OUT_DIR").unwrap()).join("changelog.rs");
    fs::write(&out_dir, source).unwrap();
}
