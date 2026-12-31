//! QA evidence sheets, a stereo peak pyramid and a paged thumbnail atlas.
//! Files go only into `dir`; metadata paths are relative with exact frame numbers.
use anyhow::{Context, Result, anyhow, ensure};
use ba_imaging::{ContactSheetOptions, LabelPosition, RgbTile, compose_contact_sheet_image};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::path::Path;
pub const SHEET_CELL: (u32, u32) = (320, 180);
pub const ATLAS_TILE: (u32, u32) = (160, 90);
pub const ATLAS_COLS: usize = 6;
pub const ATLAS_TILES: usize = 36;
pub const CONTACT_FRAMES: usize = 16;
pub const SEAM_RADIUS: u32 = 2;
pub const BEATS_PER_PAGE: usize = 8;
pub const PEAK_BIN_SAMPLES: u32 = 256;
pub const PEAK_CHANNELS: usize = 2;
const BORDER: u32 = 2;
const LABEL_SCALE: u32 = 2;
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Page {
    pub file: String,
    pub frames: Vec<u32>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sheets {
    pub frames: u32,
    pub contact: Page,
    pub seams: Vec<Page>,
    pub beats: Vec<Page>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThumbPage {
    pub file: String,
    pub blake3: String,
    pub width: u32,
    pub height: u32,
    pub cols: u32,
    pub rows: u32,
    pub tile: [u32; 2],
    pub step: u32,
    pub frames: Vec<u32>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeakLevel {
    pub samples_per_bin: u32,
    pub bins: u32,
    pub channels: Vec<Vec<[f32; 3]>>,
}
/// Write the contact, one seam page per cut and paged beat strips into `dir`.
pub fn sheets(
    dir: &Path,
    frames: u32,
    cuts: &[u32],
    beats: &[u32],
    mut read: impl FnMut(u32) -> anyhow::Result<RgbImage>,
) -> Result<Sheets> {
    ensure!(frames > 0, "QA sheets need at least one frame");
    let mut cuts = cuts.to_vec();
    cuts.sort_unstable();
    cuts.dedup();
    let mut beats = beats.to_vec();
    beats.sort_unstable();
    beats.dedup();
    for &frame in cuts.iter().chain(&beats) {
        ensure!(frame < frames, "frame {frame} is outside 0..{frames}");
    }
    std::fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
    let mut render = |name: &str, cols: usize, list: &[u32], title: &str| -> Result<Page> {
        let tiles = list
            .iter()
            .map(|&frame| tile(&mut read, frame, SHEET_CELL))
            .collect::<Result<Vec<_>>>()?;
        write_page(dir, name, cols, tiles, SHEET_CELL, title)?;
        Ok(Page {
            file: name.to_string(),
            frames: list.to_vec(),
        })
    };
    let overview = sampled(frames);
    let contact = render(
        "contact.png",
        4,
        &overview,
        &format!("contact 0-{}", frames - 1),
    )?;
    let mut seams = Vec::with_capacity(cuts.len());
    for &cut in &cuts {
        let window = seam(cut, frames);
        seams.push(render(
            &format!("seam-{cut:05}.png"),
            window.len(),
            &window,
            &format!("cut {cut}"),
        )?);
    }
    let pages = beats.len().div_ceil(BEATS_PER_PAGE);
    let mut beat_pages = Vec::with_capacity(pages);
    for (index, chunk) in beats.chunks(BEATS_PER_PAGE).enumerate() {
        let window: Vec<u32> = chunk
            .iter()
            .flat_map(|&beat| beat_frames(beat, frames))
            .collect();
        beat_pages.push(render(
            &format!("beats-{:03}.png", index + 1),
            3,
            &window,
            &format!("beats {}/{}", index + 1, pages),
        )?);
    }
    Ok(Sheets {
        frames,
        contact,
        seams,
        beats: beat_pages,
    })
}
/// Write a paged thumbnail atlas, one frame every `step`.
pub fn atlas(
    dir: &Path,
    frames: u32,
    step: u32,
    mut read: impl FnMut(u32) -> anyhow::Result<RgbImage>,
) -> Result<Vec<ThumbPage>> {
    ensure!(frames > 0, "an atlas needs at least one frame");
    ensure!(step > 0, "atlas step must be greater than 0");
    std::fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
    let mut atlas = Atlas::new(dir, step);
    for f in (0..frames).step_by(step as usize) {
        atlas.push(f, read(f)?)?;
    }
    atlas.finish()
}

/// Accumulate at most one page, so indexing a long movie does not hold a
/// filmstrip of full-resolution frames. The atlas is a tight, unlabelled grid:
/// Rune computes the exact texture offset from tile size and ordinal.
pub(crate) struct Atlas<'a> {
    dir: &'a Path,
    step: u32,
    tiles: Vec<RgbTile>,
    pages: Vec<ThumbPage>,
}
impl<'a> Atlas<'a> {
    pub fn new(dir: &'a Path, step: u32) -> Self {
        Self {
            dir,
            step,
            tiles: vec![],
            pages: vec![],
        }
    }
    pub fn push(&mut self, frame: u32, image: RgbImage) -> Result<()> {
        self.tiles.push(fit(image, frame, ATLAS_TILE)?);
        if self.tiles.len() == ATLAS_TILES {
            self.flush()?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        if self.tiles.is_empty() {
            return Ok(());
        }
        let cols = ATLAS_COLS.min(self.tiles.len());
        let rows = self.tiles.len().div_ceil(cols);
        let frames = self.tiles.iter().map(|t| t.frame as u32).collect();
        let file = format!("thumbs-{:03}.png", self.pages.len() + 1);
        let opts = ContactSheetOptions {
            cols,
            border: 0,
            cell: Some(ATLAS_TILE),
            label_position: LabelPosition::None,
            ..Default::default()
        };
        let image = compose_contact_sheet_image(std::mem::take(&mut self.tiles), &opts)
            .map_err(anyhow::Error::msg)?;
        let bytes = ba_imaging::encode_png_rgb8(&image).map_err(anyhow::Error::msg)?;
        ba_data_abi::frames::atomic(&self.dir.join(&file), &bytes)?;
        self.pages.push(ThumbPage {
            file,
            blake3: blake3::hash(&bytes).to_hex().to_string(),
            width: image.width(),
            height: image.height(),
            cols: cols as u32,
            rows: rows as u32,
            tile: [ATLAS_TILE.0, ATLAS_TILE.1],
            step: self.step,
            frames,
        });
        Ok(())
    }
    pub fn finish(mut self) -> Result<Vec<ThumbPage>> {
        self.flush()?;
        Ok(self.pages)
    }
}
/// Min/max/rms pyramid of interleaved 48 kHz stereo PCM; bins double from 256 to the whole input.
pub fn peaks(pcm: &[f32]) -> Result<Vec<PeakLevel>> {
    ensure!(
        pcm.len().is_multiple_of(PEAK_CHANNELS),
        "stereo PCM needs an even sample count"
    );
    let frames = (pcm.len() / PEAK_CHANNELS) as u64;
    if frames == 0 {
        return Ok(Vec::new());
    }
    ensure!(
        frames <= u64::from(u32::MAX),
        "PCM is too long for u32 bins"
    );
    ensure!(
        pcm.iter().all(|sample| sample.is_finite()),
        "PCM contains a non-finite sample"
    );
    let mut width = u64::from(PEAK_BIN_SAMPLES);
    let mut bins = frames.div_ceil(width);
    let mut levels = vec![level(pcm, frames, width, bins)];
    while bins > 1 {
        let child = levels.last().expect("a level exists");
        let (child_bins, child_width) = (u64::from(child.bins), u64::from(child.samples_per_bin));
        width = width
            .checked_mul(2)
            .filter(|value| *value <= u64::from(u32::MAX))
            .context("peak pyramid level overflows u32")?;
        bins = bins.div_ceil(2);
        let mut channels = Vec::with_capacity(PEAK_CHANNELS);
        for channel in &child.channels {
            let mut data = Vec::with_capacity(bins as usize);
            for bin in 0..bins {
                let (mut lo, mut hi, mut sum, mut count) =
                    (f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0u64);
                for index in [bin * 2, bin * 2 + 1] {
                    if index >= child_bins {
                        break;
                    }
                    let [min, max, rms] = channel[index as usize];
                    let start = index * child_width;
                    let samples = (start + child_width).min(frames) - start;
                    lo = lo.min(min);
                    hi = hi.max(max);
                    sum += f64::from(rms).powi(2) * samples as f64;
                    count += samples;
                }
                data.push([lo, hi, (sum / count as f64).sqrt() as f32]);
            }
            channels.push(data);
        }
        levels.push(PeakLevel {
            samples_per_bin: width as u32,
            bins: bins as u32,
            channels,
        });
    }
    Ok(levels)
}
fn level(pcm: &[f32], frames: u64, width: u64, bins: u64) -> PeakLevel {
    let mut channels = Vec::with_capacity(PEAK_CHANNELS);
    for channel in 0..PEAK_CHANNELS {
        let mut data = Vec::with_capacity(bins as usize);
        for bin in 0..bins {
            let start = bin * width;
            let end = (start + width).min(frames);
            let (mut lo, mut hi, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
            for frame in start..end {
                let sample = pcm[frame as usize * PEAK_CHANNELS + channel];
                lo = lo.min(sample);
                hi = hi.max(sample);
                sum += f64::from(sample) * f64::from(sample);
            }
            data.push([lo, hi, (sum / (end - start) as f64).sqrt() as f32]);
        }
        channels.push(data);
    }
    PeakLevel {
        samples_per_bin: width as u32,
        bins: bins as u32,
        channels,
    }
}
fn write_page(
    dir: &Path,
    name: &str,
    cols: usize,
    tiles: Vec<RgbTile>,
    cell: (u32, u32),
    title: &str,
) -> Result<(u32, u32)> {
    let options = ContactSheetOptions {
        cols,
        border: BORDER,
        label_scale: LABEL_SCALE,
        cell: Some(cell),
        title: Some(title.to_string()),
        label_position: LabelPosition::Above,
        ..ContactSheetOptions::default()
    };
    let image = compose_contact_sheet_image(tiles, &options)
        .map_err(|error| anyhow!("failed to write {name}: {error}"))?;
    let bytes = ba_imaging::encode_png_rgb8(&image).map_err(anyhow::Error::msg)?;
    ba_data_abi::frames::atomic(&dir.join(name), &bytes)?;
    Ok(image.dimensions())
}
fn tile(
    read: &mut impl FnMut(u32) -> anyhow::Result<RgbImage>,
    frame: u32,
    cell: (u32, u32),
) -> Result<RgbTile> {
    let image = read(frame).with_context(|| format!("failed to read frame {frame}"))?;
    fit(image, frame, cell)
}
fn fit(image: RgbImage, frame: u32, cell: (u32, u32)) -> Result<RgbTile> {
    let (width, height) = image.dimensions();
    ensure!(width > 0 && height > 0, "frame {frame} is empty");
    let image = if width <= cell.0 && height <= cell.1 {
        image
    } else {
        let scale =
            (f64::from(cell.0) / f64::from(width)).min(f64::from(cell.1) / f64::from(height));
        let fit =
            |size: u32, limit: u32| ((f64::from(size) * scale).round() as u32).clamp(1, limit);
        image::imageops::resize(
            &image,
            fit(width, cell.0),
            fit(height, cell.1),
            image::imageops::FilterType::Triangle,
        )
    };
    let (width, height) = image.dimensions();
    Ok(RgbTile {
        width,
        height,
        rgb: image.into_raw(),
        frame: i64::from(frame),
        label: None,
        alpha: None,
    })
}
pub(crate) fn sampled(frames: u32) -> Vec<u32> {
    if frames as usize <= CONTACT_FRAMES {
        return (0..frames).collect();
    }
    let last = u64::from(frames - 1);
    (0..CONTACT_FRAMES as u64)
        .map(|index| (last * index / (CONTACT_FRAMES as u64 - 1)) as u32)
        .collect()
}
pub(crate) fn seam(cut: u32, frames: u32) -> Vec<u32> {
    let start = cut.saturating_sub(SEAM_RADIUS);
    (start..=cut.saturating_add(SEAM_RADIUS).min(frames - 1)).collect()
}
pub(crate) fn beat_frames(beat: u32, frames: u32) -> Vec<u32> {
    [
        beat.checked_sub(1),
        Some(beat),
        beat.checked_add(1).filter(|next| *next < frames),
    ]
    .into_iter()
    .flatten()
    .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    fn solid(frame: u32) -> RgbImage {
        RgbImage::from_pixel(8, 8, Rgb([(frame % 256) as u8, 0, 0]))
    }
    fn read(frame: u32) -> Result<RgbImage> {
        Ok(solid(frame))
    }
    #[test]
    fn sheets_show_the_frames_at_cuts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let evidence = sheets(dir.path(), 20, &[0, 10, 19], &[10], read)?;
        assert_eq!(evidence.contact.frames.len(), CONTACT_FRAMES);
        assert_eq!(evidence.seams[0].frames, vec![0, 1, 2]);
        assert_eq!(evidence.seams[1].frames, vec![8, 9, 10, 11, 12]);
        assert_eq!(evidence.seams[2].frames, vec![17, 18, 19]);
        assert_eq!(evidence.beats[0].frames, vec![9, 10, 11]);
        let png = image::open(dir.path().join(&evidence.seams[1].file))?.to_rgb8();
        let x = BORDER + 2 * (SHEET_CELL.0 + BORDER) + SHEET_CELL.0 / 2;
        let y = 11 * LABEL_SCALE + BORDER + 11 * LABEL_SCALE + SHEET_CELL.1 / 2;
        assert_eq!(png.get_pixel(x, y).0, [10, 0, 0]);
        assert!(sheets(dir.path(), 10, &[10], &[], read).is_err());
        Ok(())
    }
    #[test]
    fn peaks_keep_channels_and_reduce() -> Result<()> {
        let pcm: Vec<f32> = (0..1024).flat_map(|_| [0.5f32, -0.25]).collect();
        let levels = peaks(&pcm)?;
        assert_eq!(levels.len(), 3);
        assert_eq!((levels[0].samples_per_bin, levels[0].bins), (256, 4));
        assert_eq!(
            (levels[2].bins, levels[2].channels[0][0]),
            (1, [0.5, 0.5, 0.5])
        );
        assert_eq!(levels[2].channels[1][0], [-0.25, -0.25, 0.25]);
        let pcm: Vec<f32> = (0..4096)
            .flat_map(|f| [if f < 2048 { 1.0f32 } else { -1.0 }; 2])
            .collect();
        let top = peaks(&pcm)?.pop().unwrap();
        assert_eq!((top.bins, top.channels[0][0]), (1, [-1.0, 1.0, 1.0]));
        assert!(peaks(&[0.0]).is_err());
        assert!(peaks(&[f32::NAN, 0.0]).is_err());
        assert!(peaks(&[]).is_ok_and(|levels| levels.is_empty()));
        Ok(())
    }
    #[test]
    fn atlas_pages_carry_frames() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let pages = atlas(dir.path(), 100, 7, read)?;
        assert_eq!(pages.len(), 1);
        let page = &pages[0];
        assert_eq!(
            (page.width, page.height),
            (page.tile[0] * page.cols, page.tile[1] * page.rows)
        );
        assert_eq!(page.frames, (0..100).step_by(7).collect::<Vec<u32>>());
        assert_eq!(
            (page.tile, page.cols, page.rows, page.step),
            ([ATLAS_TILE.0, ATLAS_TILE.1], 6, 3, 7)
        );
        assert_eq!(
            image::open(dir.path().join(&page.file))?
                .to_rgb8()
                .dimensions(),
            (page.width, page.height)
        );
        let single = atlas(dir.path(), 5, 9, read)?;
        assert_eq!(single[0].frames, vec![0]);
        assert!(atlas(dir.path(), 10, 0, read).is_err());
        Ok(())
    }
}
