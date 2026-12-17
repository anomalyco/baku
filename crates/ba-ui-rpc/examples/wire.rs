//! `cargo run --release -p ba-ui-rpc --example wire -- scene.json ...`
//! Inputs: captured legacy response headers, excluding the 4-byte length.
//! Include envelopes, validation, mesh descriptors and conversion from the
//! same in-memory actor values. Exclude copying unchanged binary payloads.
use ba_protocol::watch::{Frame, HEADER};
use ba_ui_rpc::binary::{self, Mesh, Metadata};
use serde_json::Value;
use std::{
    hint::black_box,
    io::Result,
    time::{Duration, Instant},
};

fn micros<T>(mut run: impl FnMut() -> T) -> f64 {
    let mut samples = [0.; 11];
    for sample in &mut samples {
        let start = Instant::now();
        let mut n = 0;
        while start.elapsed() < Duration::from_millis(40) {
            black_box(run());
            n += 1;
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / f64::from(n);
    }
    samples.sort_by(f64::total_cmp);
    samples[5]
}
fn binary(h: &Value) -> Result<Vec<u8>> {
    let raw: usize = Frame::lengths(h)?.iter().sum();
    let meshes = h["meshes"].as_array().map_or(&[][..], Vec::as_slice);
    let mut b = binary::from_header(h)?.prefix(1, raw + 36 * meshes.len())?;
    for m in meshes {
        Mesh {
            hash: binary::hash(&m["mesh_hash"])?,
            len: m["bytes"].as_u64().unwrap() as u32,
        }
        .write(&mut b)?;
    }
    Ok(b)
}
fn read(mut b: &[u8]) -> Result<(Metadata, Vec<Mesh>)> {
    let meta = Metadata::read(&mut b, 1)?;
    let mut descriptors = vec![];
    if let binary::Response::Scene { delta } = &meta.response {
        for _ in 0..delta.meshes {
            descriptors.push(Mesh::read(&mut b)?);
        }
    }
    assert!(b.is_empty());
    Ok((meta, descriptors))
}
fn main() -> Result<()> {
    for path in std::env::args().skip(1) {
        let raw = std::fs::read(&path)?;
        let h: Value = serde_json::from_slice(&raw)?;
        let mut j = (raw.len() as u32).to_be_bytes().to_vec();
        j.extend(raw);
        let b = binary(&h)?;
        let je = micros(|| ba_protocol::encode_frame(&h).unwrap());
        let jd = micros(|| {
            let value: Value = ba_protocol::read_frame_with_limit(&mut j.as_slice(), HEADER)
                .unwrap()
                .unwrap();
            let lengths = Frame::lengths(&value).unwrap();
            (value, lengths)
        });
        let be = micros(|| binary(&h).unwrap());
        let bd = micros(|| read(&b).unwrap());
        println!(
            "{path}: {} {je:.2}/{jd:.2} -> {} {be:.2}/{bd:.2}",
            j.len(),
            b.len()
        );
    }
    Ok(())
}
