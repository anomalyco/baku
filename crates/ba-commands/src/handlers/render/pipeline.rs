//! Off-thread PNG compression pipeline for uncached GPU sequences.
use super::frame_png_path;
use ba_core::dom::NativeEngine;
use ba_protocol::CommandError;
use std::{
    path::Path,
    sync::mpsc::sync_channel,
    thread,
};

#[allow(dead_code)]
pub(super) fn run<T>(
    stage: &Path,
    size: [u32; 2],
    cancel: &(dyn Fn() + Send + Sync),
    draw: impl FnOnce(&mut dyn FnMut(i32)) -> T,
) -> Result<T, CommandError> {
    thread::scope(|scope| {
        let cancelled = crate::handlers::jobs::cancel_check();
        let (queue, frames) = sync_channel::<i32>(1);
        let worker = thread::Builder::new()
            .name("ba-png".into())
            .spawn_scoped(scope, move || {
                for frame in frames {
                    if cancelled() {
                        cancel();
                        return Err(super::cancelled_render());
                    }
                    ba_frames::compress_staged(
                        &frame_png_path(stage, frame),
                        size,
                        ba_protocol::platform::replace_file,
                    )
                    .map_err(|e| {
                        cancel();
                        super::io_err(
                            format!("PNG frame {frame}: {e:#}"),
                            "Check output disk space.",
                        )
                    })?;
                }
                Ok::<_, CommandError>(())
            })
            .map_err(|e| super::io_err(format!("Cannot start PNG writer: {e}"), ""))?;
        let mut notify = |frame: i32| {
            if queue.send(frame).is_err() || crate::handlers::jobs::is_cancelled() {
                cancel();
            }
        };
        let result = draw(&mut notify);
        drop(queue);
        worker
            .join()
            .map_err(|_| super::io_err("PNG writer panicked", ""))??;
        Ok(result)
    })
}

#[allow(dead_code)]
pub(super) fn eligible(
    eng: &NativeEngine,
    width: i32,
    height: i32,
    percentage: i32,
) -> Option<[u32; 2]> {
    if super::rna_str(eng, "scene.render.engine")? != "CYCLES"
        || !super::cycles_uses_gpu(eng)
        || super::rna_bool(eng, "scene.render.use_multiview")?
        || super::rna_bool(eng, "scene.render.use_border")?
        || super::rna_str(eng, "scene.render.image_settings.color_depth")? != "8"
        || !matches!(
            super::rna_str(eng, "scene.render.image_settings.color_mode")?.as_str(),
            "RGB" | "RGBA"
        )
    {
        return None;
    }
    let value = |n: i32, key| {
        if n > 0 {
            Some(n)
        } else {
            super::rna_i32(eng, key)
        }
    };
    if value(percentage, "scene.render.resolution_percentage")? != 100 {
        return None;
    }
    let w = u32::try_from(value(width, "scene.render.resolution_x")?).ok()?;
    let h = u32::try_from(value(height, "scene.render.resolution_y")?).ok()?;
    (512 * 512..=4096 * 2160)
        .contains(&w.checked_mul(h)?)
        .then_some([w, h])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_and_propagates_missing_frame_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = run(dir.path(), [8, 8], &|| {}, |cb| cb(7)).unwrap_err();
        assert!(err.message.contains("frame 7"));
    }

    #[test]
    fn cancellation_skips_queued_files_and_signals_the_render() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let stopped = AtomicBool::new(false);
        let dir = tempfile::tempdir().unwrap();
        let gone = Arc::new(AtomicBool::new(false));
        let result = crate::handlers::jobs::with_request_cancel(gone.clone(), || {
            run(
                dir.path(),
                [640, 480],
                &|| stopped.store(true, Ordering::SeqCst),
                |cb| {
                    gone.store(true, Ordering::SeqCst);
                    cb(1);
                },
            )
        });
        assert_eq!(
            result.unwrap_err().code,
            ba_protocol::ErrorCode::JobCancelled
        );
        assert!(stopped.load(Ordering::SeqCst));
    }

    #[test]
    fn completed_frames_are_drained_before_publication() {
        let dir = tempfile::tempdir().unwrap();
        run(dir.path(), [640, 480], &|| {}, |cb| {
            for frame in 1..=5 {
                let file = std::fs::File::create(frame_png_path(dir.path(), frame)).unwrap();
                let mut enc = png::Encoder::new(file, 640, 480);
                enc.set_color(png::ColorType::Rgba);
                enc.set_compression(png::Compression::NoCompression);
                enc.write_header()
                    .unwrap()
                    .write_image_data(&vec![frame as u8; 640 * 480 * 4])
                    .unwrap();
                cb(frame);
            }
        })
        .unwrap();
        for frame in 1..=5 {
            let path = frame_png_path(dir.path(), frame);
            assert!(std::fs::metadata(&path).unwrap().len() < 640 * 480);
            assert!(
                image::open(path)
                    .unwrap()
                    .as_bytes()
                    .iter()
                    .all(|&v| v == frame as u8)
            );
        }
    }
}