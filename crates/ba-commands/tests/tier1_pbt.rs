//! Run from the repository root in the isolated Tear workspace:
//! echo '#[path="../../crates/ba-commands/tests/tier1_pbt.rs"] mod tier1;' > tear/tests/tier1_pbt.rs
//! cargo test --manifest-path tear/Cargo.toml --test tier1_pbt
use ba_imaging::{PngChannels, encode_png_rgba8};
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn lossless_staged_rgb_and_rgba() {
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=96),
            r#gen::u32_range(1..=65),
            r#gen::u32_range(0..=u32::MAX),
            r#gen::bool(),
        )),
        |_cx, (w, h, mut seed, alpha)| {
            let bytes: Vec<_> = (0..w * h * 4)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 28) as u8
                })
                .collect();
            use image::{
                ExtendedColorType, ImageEncoder,
                codecs::png::{CompressionType, FilterType, PngEncoder},
            };
            let (data, color) = if alpha {
                (bytes.clone(), ExtendedColorType::Rgba8)
            } else {
                (
                    bytes
                        .chunks_exact(4)
                        .flat_map(|p| p[..3].iter().copied())
                        .collect(),
                    ExtendedColorType::Rgb8,
                )
            };
            let mut png = Vec::new();
            PngEncoder::new_with_quality(
                &mut png,
                CompressionType::Uncompressed,
                FilterType::NoFilter,
            )
            .write_image(&data, w, h, color)
            .unwrap();
            let d = tempfile::tempdir().unwrap();
            let path = d.path().join("frame.png");
            std::fs::write(&path, &png).unwrap();
            ba_data_abi::frames::compress_staged(&path, [w, h], ba_core::engine_abi::platform::replace_file).unwrap();
            let got = image::open(path).unwrap().into_rgba8();
            for (a, b) in got.as_raw().chunks_exact(4).zip(bytes.chunks_exact(4)) {
                assert_eq!(&a[..3], &b[..3]);
                assert_eq!(a[3], if alpha { b[3] } else { 255 });
            }
        },
    )
    .property_id("P-TIER1-PNG")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn cancelled_run_cannot_publish_or_reorder() {
    property(
        r#gen::tuple((
            r#gen::i32_range(2..=10),
            r#gen::usize_range(1..=6),
            r#gen::usize_range(0..=9),
        )),
        |_cx, (count, chunk, stop)| {
            let d = tempfile::tempdir().unwrap();
            let frames: Vec<_> = (1..=count).collect();
            let render = |run: &[i32], stage: &std::path::Path| -> anyhow::Result<()> {
                for &f in run {
                    let path = ba_data_abi::frames::path(stage, f);
                    let rgba = [f as u8, 100, 42, 255].repeat(16 * 8);
                    std::fs::write(
                        &path,
                        encode_png_rgba8(16, 8, &rgba, PngChannels::Rgba).unwrap(),
                    )?;
                    ba_data_abi::frames::compress_staged(
                        &path,
                        [16, 8],
                        ba_core::engine_abi::platform::replace_file,
                    )?;
                }
                Ok(())
            };
            let original = ba_data_abi::frames::path(d.path(), 1);
            std::fs::write(&original, b"previous").unwrap();
            let mut seen = 0;
            let result = ba_data_abi::frames::render_once_with_progress(
                d.path(),
                Some([16, 8]),
                &frames,
                1,
                chunk,
                |run, stage| {
                    render(run, stage)?;
                    seen += run.len();
                    anyhow::ensure!(seen <= stop % frames.len(), "cancelled");
                    Ok(())
                },
                |_| Ok(()),
            );
            assert!(result.is_err());
            assert_eq!(std::fs::read(original).unwrap(), b"previous");
            for &f in &frames[1..] {
                assert!(!ba_data_abi::frames::path(d.path(), f).exists());
            }
            for size in [chunk, 1] {
                ba_data_abi::frames::render_once_with_progress(
                    d.path(),
                    Some([16, 8]),
                    &frames,
                    1,
                    size,
                    render,
                    |_| Ok(()),
                )
                .unwrap();
                for &f in &frames {
                    let img = image::open(ba_data_abi::frames::path(d.path(), f))
                        .unwrap()
                        .into_rgba8();
                    assert!(img.pixels().all(|p| p[0] == f as u8));
                }
            }
        },
    )
    .property_id("P-TIER1-CANCEL")
    .check();
}

#[path = "../src/handlers/render/denoise_policy.rs"]
mod policy;

#[tear_pbt::test(profile = "pr")]
fn no_implicit_device_or_preference_changes() {
    property(
        r#gen::tuple((
            r#gen::usize_range(0..=6),
            r#gen::bool(),
            r#gen::i32_range(0..=2),
            r#gen::bool(),
            r#gen::bool(),
            r#gen::bool(),
        )),
        |_cx, (index, gpu, devices, denoise, oidn, explicit)| {
            let backend = ["NONE", "CPU", "ONEAPI", "HIP", "METAL", "OPTIX", "CUDA"][index];
            let on =
                policy::supported(backend, if gpu { "GPU" } else { "CPU" }, i64::from(devices))
                    && policy::prefer_gpu(
                        denoise,
                        if oidn { "OPENIMAGEDENOISE" } else { "OPTIX" },
                        explicit,
                    );
            if !gpu || devices == 0 || !oidn || !denoise || explicit || index < 4 {
                assert!(!on);
            } else {
                assert!(on);
            }
        },
    )
    .property_id("P-TIER1-DEVICE")
    .check();
}
