//! Bounded latest-frame hub for remote viewport streaming.
//!
//! Local views continue to consume raw shared-memory frames through
//! `LiveRenderer::recv_timeout`. Publishing a frame to this hub encodes a
//! separate PNG and replaces a single latest slot, so a slow network reader
//! can never grow a queue or block the renderer.
use crate::cycles_live::LiveFrame;
use anyhow::{Context, Result, bail};
/// One encoded progressive frame for remote viewport consumers.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewportFrame {
    pub revision: u64,
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub converged: bool,
    pub png: Vec<u8>,
}
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// One session slot survives renderer restarts. Only readers hold a strong
/// interest token. The shared-memory reader never waits for compression.
#[derive(Clone, Default)]
pub struct Viewport {
    inner: Arc<Mutex<State>>,
    interest: Option<Arc<()>>,
}

#[derive(Default)]
struct State {
    readers: Weak<()>,
    sequence: u64,
    latest: Option<Arc<Packet>>,
}

struct Packet {
    source: Option<(LiveFrame, bool)>,
    encoded: OnceLock<Option<Arc<ViewportFrame>>>,
}

impl Viewport {
    pub(crate) fn attach(&self) -> Self {
        let mut state = self.inner.lock().unwrap();
        let interest = state.readers.upgrade().unwrap_or_default();
        state.readers = Arc::downgrade(&interest);
        Self {
            inner: self.inner.clone(),
            interest: Some(interest),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.interest.is_some() || self.inner.lock().unwrap().readers.strong_count() > 0
    }

    fn replace(&self, packet: Packet) {
        let mut state = self.inner.lock().unwrap();
        state.sequence += 1;
        state.latest = Some(Arc::new(packet));
    }

    pub(crate) fn stage(&self, frame: &LiveFrame, converged: bool) {
        let rgba = LiveFrame {
            revision: frame.revision,
            samples_done: frame.samples_done,
            width: frame.width,
            height: frame.height,
            elapsed_ms: frame.elapsed_ms,
            rgba8: frame.rgba8.clone(),
            linear: vec![],
        };
        self.replace(Packet {
            source: Some((rgba, converged)),
            encoded: OnceLock::new(),
        });
    }

    /// Supply a frame from an external producer.
    pub fn publish(&self, frame: &LiveFrame, converged: bool) -> Result<()> {
        let event = Arc::new(encode(frame, converged)?);
        self.replace(Packet {
            source: None,
            encoded: OnceLock::from(Some(event)),
        });
        Ok(())
    }

    pub fn sequence(&self) -> u64 {
        self.inner.lock().unwrap().sequence
    }

    /// Encode at most once per viewed frame, after releasing the slot lock.
    pub fn latest(&self, after: u64) -> Option<(u64, Arc<ViewportFrame>)> {
        let (sequence, packet) = {
            let state = self.inner.lock().unwrap();
            if state.sequence <= after {
                return None;
            }
            (state.sequence, state.latest.clone()?)
        };
        let event = packet.encoded.get_or_init(|| {
            let (frame, converged) = packet.source.as_ref()?;
            encode(frame, *converged).ok().map(Arc::new)
        });
        Some((sequence, event.clone()?))
    }
}

/// Encode a validated progressive frame as a pixel-lossless PNG event.
///
/// Interactive frames use the fast deflate profile with sub filtering.
/// Converged final frames use the best compression with adaptive filtering.
pub fn encode(frame: &LiveFrame, converged: bool) -> Result<ViewportFrame> {
    if frame.width == 0 || frame.height == 0 {
        bail!(
            "viewport frame dimensions must be non-zero, got {}x{}",
            frame.width,
            frame.height
        );
    }
    let expected = u64::from(frame.width)
        .checked_mul(u64::from(frame.height))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .context("viewport frame dimensions overflow")?;
    if frame.rgba8.len() != expected {
        bail!(
            "viewport frame has {} RGBA bytes, expected {expected}",
            frame.rgba8.len()
        );
    }
    let (compression, filter) = if converged {
        (CompressionType::Best, FilterType::Adaptive)
    } else {
        (CompressionType::Fast, FilterType::Sub)
    };
    let mut png = Vec::new();
    PngEncoder::new_with_quality(&mut png, compression, filter)
        .write_image(
            &frame.rgba8,
            frame.width,
            frame.height,
            ExtendedColorType::Rgba8,
        )
        .context("encoding viewport frame PNG")?;
    Ok(ViewportFrame {
        revision: frame.revision,
        samples: frame.samples_done,
        width: frame.width,
        height: frame.height,
        converged,
        png,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise_byte(state: &mut u64) -> u8 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        u8::try_from(z & 0xff).expect("masked to one byte")
    }

    fn noisy_frame(width: u32, height: u32) -> LiveFrame {
        let w = usize::try_from(width).expect("width fits usize");
        let h = usize::try_from(height).expect("height fits usize");
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut rgba8 = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                // A smooth scene gradient plus fine sample noise, close to
                // real progressive Cycles output.
                let base = u8::try_from((x * 140 / w) + (y * 60 / h)).expect("gradient byte");
                for _ in 0..3 {
                    let grain = noise_byte(&mut state) % 56;
                    rgba8.push(base.saturating_add(grain));
                }
                rgba8.push(255);
            }
        }
        LiveFrame {
            revision: 7,
            samples_done: 1,
            width,
            height,
            elapsed_ms: 12.5,
            rgba8,
            linear: Vec::new(),
        }
    }

    fn assert_png(event: &ViewportFrame, expected: &LiveFrame, converged: bool) {
        let ViewportFrame {
            revision,
            samples,
            width,
            height,
            converged: flag,
            png,
        } = event;
        assert_eq!(*revision, expected.revision);
        assert_eq!(*samples, expected.samples_done);
        assert_eq!((*width, *height), (expected.width, expected.height));
        assert_eq!(*flag, converged);
        assert!(png.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]));
        let decoded = image::load_from_memory(png).expect("decode viewport PNG");
        assert_eq!(decoded.width(), expected.width);
        assert_eq!(decoded.height(), expected.height);
        assert_eq!(decoded.to_rgba8().into_raw(), expected.rgba8);
    }

    #[test]
    fn encode_interactive_and_final_are_lossless_with_realistic_sizes() -> Result<()> {
        let frame = noisy_frame(160, 120);
        let interactive = encode(&frame, false)?;
        let final_frame = encode(&frame, true)?;
        assert_png(&interactive, &frame, false);
        assert_png(&final_frame, &frame, true);
        let ViewportFrame {
            png: interactive_png,
            ..
        } = &interactive;
        let ViewportFrame { png: final_png, .. } = &final_frame;
        let raw = frame.rgba8.len();
        // Noisy 160x120 frames must not collapse like flat fixtures.
        assert!(
            interactive_png.len() > 12_000 && interactive_png.len() < raw,
            "unexpected interactive PNG size {} for {raw} raw bytes",
            interactive_png.len()
        );
        assert!(
            final_png.len() < interactive_png.len(),
            "final PNG {} should compress below interactive {}",
            final_png.len(),
            interactive_png.len()
        );
        Ok(())
    }

    #[test]
    fn encode_rejects_bad_dimensions_and_lengths() {
        let mut frame = noisy_frame(2, 2);
        frame.width = 0;
        assert!(encode(&frame, false).is_err());
        let mut frame = noisy_frame(2, 2);
        frame.rgba8.pop();
        assert!(encode(&frame, false).is_err());
    }

    #[test]
    fn publish_is_bounded_latest_and_sequences_from_one() -> Result<()> {
        let viewport = Viewport::default();
        assert!(viewport.latest(0).is_none());
        let frame = noisy_frame(16, 8);
        viewport.publish(&frame, false)?;
        let (sequence, event) = viewport.latest(0).expect("first event");
        assert_eq!(sequence, 1);
        assert!(matches!(
            event.as_ref(),
            ViewportFrame {
                converged: false,
                ..
            }
        ));
        assert!(viewport.latest(1).is_none());
        assert!(viewport.latest(2).is_none());

        let clone = viewport.clone();
        clone.publish(&frame, true)?;
        let (sequence, event) = viewport.latest(1).expect("second event");
        assert_eq!(sequence, 2);
        assert!(matches!(
            event.as_ref(),
            ViewportFrame {
                converged: true,
                ..
            }
        ));
        assert!(clone.latest(2).is_none());

        // Holding a reader's Arc must not block or be replaced in place.
        let held = event;
        for _ in 0..32 {
            viewport.publish(&frame, false)?;
        }
        let (sequence, current) = viewport.latest(2).expect("latest after burst");
        assert_eq!(sequence, 34);
        assert!(matches!(
            current.as_ref(),
            ViewportFrame {
                converged: false,
                ..
            }
        ));
        assert!(matches!(
            held.as_ref(),
            ViewportFrame {
                converged: true,
                ..
            }
        ));
        Ok(())
    }
}
