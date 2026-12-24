//! A compiled script only binds to the host table of the build that compiled it. The slots move
//! between builds, so another table would send its calls to the wrong functions.
#![cfg(unix)]

use std::path::Path;
use std::process::Command;

#[test]
fn a_script_refuses_the_host_table_of_another_build() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("bind.c");
    std::fs::write(
        &source,
        r#"
#include "hotload_shim.c"
static BaHostApi table;
static int bind_with(int64_t change) {
  table.abi_version = BA_HOST_ABI_VERSION;
  table.struct_size = (uint32_t)(sizeof(BaHostApi) + change);
  return ba_hotload_bind((uint64_t)(uintptr_t)&table);
}
int main(void) {
  if (bind_with(0) != BA_OK) return 1;
  if (bind_with(-8) != BA_HOTLOAD_OTHER_BUILD) return 2;
  if (bind_with(8) != BA_HOTLOAD_OTHER_BUILD) return 3;
  return 0;
}
"#,
    )
    .unwrap();
    let program = dir.path().join("bind");
    let built = Command::new("cc")
        .arg("-I")
        .arg(root.join("crates/ba-ffi/include"))
        .arg("-I")
        .arg(root.join("bindings/blood/hotload"))
        .arg(&source)
        .arg("-o")
        .arg(&program)
        .status()
        .unwrap();
    assert!(built.success());
    let status = Command::new(&program).status().unwrap();
    assert_eq!(status.code(), Some(0));
}