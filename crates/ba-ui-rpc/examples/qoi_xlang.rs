//! Cross-language Rust <-> Blood QOI (`qoif` v1.0) bit-exact round-trip verifier.
//!
//! Modes:
//! - `emit <out.qoi> <out.rgba>`: synthesize a deterministic 512x288 RGBA8 frame exercising all
//!   6 QOI ops (`RUN`, `INDEX`, `DIFF`, `LUMA`, `RGB`, `RGBA`, plus 8-bit wraparound) and write
//!   Rust-encoded `<out.qoi>` + raw `<out.rgba>`.
//! - `verify <blood.qoi> <expected.rgba>`: decode Blood-encoded `<blood.qoi>` with Rust
//!   `ba_ui_rpc::qoi::decode_rgba8` and assert 0-byte diff against `<expected.rgba>`.

use ba_ui_rpc::qoi::{decode_rgba8, encode_rgba8};
use std::env;
use std::fs;

fn synthetic_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let px = match (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(13))) % 11 {
                0..=3 => [24, 48, 96, 255],
                4 => [25, 47, 97, 255],
                5 => [0, 255, 1, 255],
                6 => [255, 0, 255, 255],
                7 => [18, 52, 85, 255],
                8 => [220, 45, 170, 255],
                9 => [90, 180, 240, 128],
                _ => [(x & 0xff) as u8, (y & 0xff) as u8, ((x ^ y) & 0xff) as u8, 255],
            };
            rgba.extend_from_slice(&px);
        }
    }
    rgba
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        [mode, qoi_path, rgba_path] if mode == "emit" => {
            let (w, h) = (512u32, 288u32);
            let rgba = synthetic_rgba(w, h);
            let qoi = encode_rgba8(w, h, &rgba, 0).expect("Rust QOI encode failed");
            fs::write(qoi_path, &qoi).expect("write qoi");
            fs::write(rgba_path, &rgba).expect("write rgba");
            println!(
                "EMIT_OK width={w} height={h} rgba_bytes={} qoi_bytes={}",
                rgba.len(),
                qoi.len()
            );
        }
        [mode, blood_qoi_path, expected_rgba_path] if mode == "verify" => {
            let qoi = fs::read(blood_qoi_path).expect("read blood qoi");
            let expected = fs::read(expected_rgba_path).expect("read expected rgba");
            let decoded = decode_rgba8(&qoi).expect("Rust QOI decode of Blood stream failed");
            assert_eq!(decoded.width, 512);
            assert_eq!(decoded.height, 288);
            assert_eq!(
                decoded.pixels.len(),
                expected.len(),
                "RGBA byte length mismatch"
            );
            let diff_bytes = decoded
                .pixels
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff_bytes, 0, "QOI cross-language diff_bytes != 0");
            println!(
                "VERIFY_OK width={} height={} qoi_bytes={} rgba_bytes={} diff_bytes=0",
                decoded.width,
                decoded.height,
                qoi.len(),
                decoded.pixels.len()
            );
        }
        _ => {
            eprintln!("Usage: qoi_xlang <emit|verify> <qoi_path> <rgba_path>");
            std::process::exit(2);
        }
    }
}