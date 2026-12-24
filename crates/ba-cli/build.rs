mod build_identity;

use semver::Version;
use std::{env, fs, path::Path};

fn main() {
    build_identity::main();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    } else if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@executable_path/../lib");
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
    fs::write(
        Path::new(&env::var_os("OUT_DIR").unwrap()).join("changelog.rs"),
        source,
    )
    .unwrap();
}
