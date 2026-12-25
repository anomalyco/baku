//! Independent binary oracle. ffprobe is used by this test only, never by a build.
use anyhow::{Context, Result, ensure};
use ba_edit::{
    codec::{self, Video},
    time::Rate,
};
use image::{Rgb, RgbImage};
use serde_json::Value;
use std::process::Command;

#[test]
#[ignore = "requires the bundled FFmpeg 8 SDK and a separate ffprobe"]
fn edit_lists_and_independent_gops() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (num, den, n, hdr) in [
        (24, 1, 5, false),
        (24, 1, 10, true),
        (24000, 1001, 13, false),
        (30000, 1001, 7, true),
        (24, 1, 240, false),
    ] {
        let v = Video {
            rate: Rate::new(num, den)?,
            size: [96, 64],
            hdr,
            crf: 18,
        };
        let samples = v.rate.sample(n)?;
        let mut segments = Vec::new();
        for start in (0..n).step_by(32.min(n as usize / 2)) {
            let len = (32.min(n / 2)).min(n - start);
            segments.push(codec::picture(v, len as usize, |i| {
                Ok(RgbImage::from_pixel(
                    96,
                    64,
                    Rgb([20 + (start as u8).wrapping_add(i as u8) / 2, 200, 30]),
                ))
            })?);
        }
        let pcm: Vec<f32> = (0..samples)
            .flat_map(|i| if i == 4200 { [0.65, 0.3] } else { [0., 0.] })
            .collect();
        let a = codec::audio(&pcm)?;
        let path = dir.path().join("test.mp4");
        codec::mux(&path, v, &segments, &a, samples)?;
        let timing = ba_edit::mp4::inspect(&path)?;
        assert_eq!(timing.movie_timescale, 48_000);
        assert_eq!(timing.audio_samples, samples as u64);
        assert_eq!(timing.priming, a.priming as u32);
        assert_eq!(timing.frames, n as u32);
        assert_eq!(timing.keyframes.len(), segments.len());
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_streams",
                "-count_frames",
                "-of",
                "json",
            ])
            .arg(&path)
            .output()?;
        ensure!(
            probe.status.success(),
            "{}",
            String::from_utf8_lossy(&probe.stderr)
        );
        let result: Value = serde_json::from_slice(&probe.stdout)?;
        let video = &result["streams"][0];
        let audio = &result["streams"][1];
        eprintln!(
            "{num}/{den} {} frames {} {} {} video={} audio {}/{}",
            n,
            video["codec_name"],
            video["pix_fmt"],
            video["color_transfer"],
            video["duration_ts"],
            audio["duration_ts"],
            samples
        );
        assert_eq!(video["nb_read_frames"], n.to_string());
        assert_eq!(video["duration_ts"], n * i64::from(den));
        assert_eq!(
            video["pix_fmt"],
            if hdr { "yuv420p10le" } else { "yuv420p" }
        );
        assert_eq!(
            video["color_primaries"],
            if hdr { "bt2020" } else { "bt709" }
        );
        assert_eq!(
            video["color_transfer"],
            if hdr { "smpte2084" } else { "iec61966-2-1" }
        );
        assert_eq!(video["codec_tag_string"], if hdr { "hvc1" } else { "avc1" });
        assert_eq!(audio["time_base"], "1/48000");
        assert_eq!(audio["duration_ts"], samples);
        assert_eq!(audio["start_pts"], 0);
        let decoded = codec::decode(&path, v, n as u32, samples as usize, |_, _| Ok(()))?;
        let peak = decoded
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .max_by(|a, b| a.1[0].abs().total_cmp(&b.1[0].abs()))
            .context("empty")?
            .0;
        assert_eq!(peak, 4200);
    }
    Ok(())
}
