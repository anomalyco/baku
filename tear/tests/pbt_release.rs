//! Offline release controls on the Linux plan host. Never contact GitHub,
//! publish, or run an installer. The cache fixture owns its key and archive.
#![cfg(target_os = "linux")]
use std::{fs, path::Path, process::Command};
use tear_pbt::prelude::*;

fn bash() -> Command {
    let mut cmd = Command::new("bash");
    cmd.current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap());
    cmd
}

#[tear_pbt::test(profile = "pr")]
fn tag_failure() {
    property(
        r#gen::tuple((r#gen::u8_range(1..=125), r#gen::u16_range(1..=999))),
        |_, (status, patch)| {
            let dir = tempfile::tempdir().unwrap();
            let output = dir.path().join("plan");
            // The stub emits a *partial* listing on failure. Even valid tag text
            // cannot authorize a release when gh exits unsuccessfully.
            for fail in [true, false] {
                let r = bash()
                    .args([
                        "-c",
                        r#"
                gh() {
                    if [[ "$*" == *--paginate* ]]; then
                        echo "refs/tags/v10.3.$PATCH"
                        return "$FAIL"
                    fi
                    echo 0
                }
                export -f gh
                # Stable releases require notes for the computed version.
                # Keep the synthetic changelog outside the checkout.
                root=$PWD
                cd "$fixture" || exit 1
                cp "$root/Cargo.toml" .
                mkdir -p changelog
                echo "Test release" > "changelog/10.3.$((PATCH + 1)).md"
                exec bash "$root/.github/release/plan.sh"
            "#,
                    ])
                    .env_clear()
                    .env("PATH", "/usr/bin:/bin")
                    .envs([
                        ("EVENT", "workflow_dispatch"),
                        ("REF_TYPE", "branch"),
                        ("REF_NAME", "dev"),
                        ("CHANNEL", "stable"),
                        ("SHA", "test"),
                        ("GITHUB_SHA", "test"),
                        ("GITHUB_REPOSITORY", "test/baku"),
                        ("GITHUB_RUN_NUMBER", "3"),
                    ])
                    .env("fixture", dir.path())
                    .env("GITHUB_OUTPUT", &output)
                    .env("PATCH", patch.to_string())
                    .env("FAIL", if fail { status } else { 0 }.to_string())
                    .output()
                    .unwrap();
                if fail {
                    prop_assert!(!r.status.success());
                    prop_assert!(
                        String::from_utf8_lossy(&r.stderr).contains("Could not list the tags")
                    );
                    prop_assert!(!output.exists());
                } else {
                    prop_assert!(r.status.success(), "{:?}", r);
                    let text = fs::read_to_string(&output).unwrap();
                    prop_assert!(
                        text.lines()
                            .any(|s| s == format!("tag=v10.3.{}", patch + 1))
                    );
                }
            }
        },
    )
    .runs(4)
    .property_id("P-RELEASE-1")
    .seed(0x0510_0116)
    .check();
}

#[test]
fn verify_gates() {
    let out = bash()
        .args(["tools/release-build.sh", "--verify-gates"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
}

/// Run the shipping package gate with deterministic tool output for both
/// target formats. Missing any one of the three ABI exports must be fatal.
#[tear_pbt::test(profile = "pr")]
fn codec_gate() {
    property(
        r#gen::constant_from(vec![
            "avcodec_version",
            "avformat_version",
            "avutil_version",
        ]),
        |_, symbol| {
            let dir = tempfile::tempdir().unwrap();
            let result = bash()
                .arg("-c")
                .arg(
                    r#"
            set -eu
            # Source just the gate definitions, before the CLI entry point.
            source <(sed '/^\[ \$# -ge 1 \]/,$d' tools/release-build.sh)
            nm() {
                for name in avcodec_version avformat_version avutil_version; do
                    if [ "$name" != "$omit" ]; then echo "00001 T $name"; fi
                done
            }
            lipo() { echo "$arch"; }
            file() { echo "Mach-O 64-bit dynamically linked shared library arm64"; }
            mkdir "$fixture/edit"
            for platform in linux-x64 darwin-arm64; do
                codec="$fixture/edit/libba_media.$(shlib_ext)"
                printf '\177ELF' >"$codec"
                arch=arm64; omit=
                check_required_lib "$fixture" edit/libba_media
                omit=$missing
                if check_required_lib "$fixture" edit/libba_media; then exit 1; fi
                omit=
                if [ "$platform" = darwin-arm64 ]; then
                    arch=x86_64
                    if check_required_lib "$fixture" edit/libba_media; then exit 2; fi
                fi
                rm "$codec"
                if check_required_lib "$fixture" edit/libba_media; then exit 3; fi
                bad=
                check_required_binaries "$fixture"
                [[ "$bad" == *edit/libba_media* ]] || exit 4
            done
        "#,
                )
                .env("fixture", dir.path())
                .env("missing", symbol)
                .output()
                .unwrap();
            prop_assert!(result.status.success(), "{result:?}");
        },
    )
    .example("avcodec_version")
    .example("avformat_version")
    .example("avutil_version")
    .runs(1)
    .property_id("P-RELEASE-2")
    .seed(0x0510_0246)
    .check();
}
