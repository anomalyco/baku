//! Build the read-only store with the same installer a project uses. Only
//! the canonical lock and verified CAS bytes are linked into the executable.
//! Do not embed the build machine's paths (or its project-bound selectors).
#[path = "src/archive.rs"]
pub mod archive;
#[path = "src/assets.rs"]
pub mod assets;
#[path = "src/error.rs"]
pub mod error;
#[path = "src/index.rs"]
pub mod index;
#[path = "src/jcs.rs"]
pub mod jcs;
#[path = "src/lock.rs"]
pub mod lock;
#[path = "src/manifest.rs"]
pub mod manifest;
#[path = "src/panel.rs"]
pub mod panel;
#[path = "src/path_hygiene.rs"]
pub mod path_hygiene;
#[path = "src/runtime.rs"]
pub mod runtime;
#[path = "src/semver.rs"]
pub mod semver;

// Embedded packages must be self-contained; the build has no transport.
mod transport {
    pub fn download(_: &str) -> crate::error::ExtResult<Box<dyn std::io::Read>> {
        unreachable!("embedded packages cannot fetch assets")
    }
}
use std::{collections::BTreeSet, fs, path::PathBuf};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DefaultPin {
    directory: String,
    id: String,
    grants: Vec<String>,
    pkg: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from("../../extensions");
    println!("cargo:rerun-if-changed=../../extensions");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let temp = tempfile::tempdir_in(&out)?;
    let project = temp.path();
    let pins: Vec<DefaultPin> = serde_json::from_value(jcs::parse_json_strict(
        &fs::read_to_string(root.join("defaults.json"))?,
    )?)?;
    let mut blobs = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for pin in pins {
        path_hygiene::validate_rel_path(&pin.directory)?;
        let package = root.join(pin.directory);
        let receipt = lock::install(project, &package, Some(&pin.grants))?;
        assert_eq!(receipt.id, pin.id);
        assert!(ids.insert(pin.id), "duplicate default id");
        assert_eq!(
            receipt.pkg, pin.pkg,
            "default root changed for {}",
            receipt.id
        );
        blobs.insert(receipt.manifest_b3);
        blobs.insert(receipt.integrity_b3);
    }
    lock::verify_project(project)?;
    // A default must be invocable as shipped. Local installs may wait for
    // a grant, but an embedded lock can never be changed by its consumer.
    for selector in runtime::current_selectors(project)?.values() {
        runtime::resolve_selector(project, selector)?;
    }
    let lock = lock::load_lockfile(project)?.unwrap_or_default();
    for pin in lock.extensions.values() {
        let package = lock::load_verified_package(project, pin)?;
        assert!(
            package.manifest.assets.is_empty(),
            "defaults must be self-contained"
        );
        blobs.extend(package.integrity.into_values().map(|entry| entry.blake3));
    }
    let mut code = format!(
        "const IDS:&[&str]=&{:?};\nconst LOCK:&str={:?};\n",
        ids.into_iter().collect::<Vec<_>>(),
        serde_json::to_string(&lock)?
    );
    if blobs.is_empty() {
        code.push_str("fn blob(_hash:&str)->Option<&'static [u8]>{None}\n");
    } else {
        code.push_str("fn blob(hash:&str)->Option<&'static [u8]>{match hash {\n");
        for hash in blobs {
            fs::copy(lock::blob_path(project, &hash)?, out.join(&hash))?;
            code.push_str(&format!("\"{hash}\"=>Some(include_bytes!(\"{hash}\")),\n"));
        }
        code.push_str("_=>None}}\n");
    }
    fs::write(out.join("defaults.rs"), code)?;
    Ok(())
}
