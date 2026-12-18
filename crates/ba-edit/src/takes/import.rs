use super::*;
use crate::{Op, PinnedFrame, Source, reel::Reel};
use ba_frames::{Frozen, verify};
use image::{DynamicImage, ImageFormat, imageops::FilterType};

fn png(image: DynamicImage, [w, h]: [u32; 2]) -> Result<Vec<u8>> {
    let image = if [image.width(), image.height()] == [w, h] {
        image
    } else {
        image.resize_exact(w, h, FilterType::Triangle)
    };
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

impl Project {
    pub(super) fn seal_disk(&self, d: &DiskTake, size: [u32; 2]) -> Result<Take> {
        let [a, b] = d.available;
        ensure!(
            d.contiguous && a < b && b.abs_diff(a) <= 1_000_000,
            "gapped or invalid take {}",
            d.path
        );
        let is_png = |path: &str| {
            let name = path.rsplit('/').next().unwrap_or(path);
            extension(name) == "png"
        };
        if !d.movie && d.files.iter().any(|f| !is_png(f)) {
            ensure!(
                d.files.iter().all(|f| !is_png(f)),
                "mixed PNG and non-PNG frames"
            );
            let mut take = Take {
                available: d.available,
                source: Source::Raster {
                    path: crate::PngImages::List(d.files.clone()),
                    first: 0,
                },
                scene: None,
                scene_hash: None,
                events: vec![],
            };
            self.seal_raster(&mut take)?;
            return Ok(take);
        }
        let mut frozen = Frozen::new(size, &"sealed-images", &"png-srgb:v1")?;
        let mut frames = BTreeMap::new();
        let mut push = |data: Vec<u8>| -> Result<()> {
            let f = a
                .checked_add(i32::try_from(frames.len())?)
                .context("frame overflow")?;
            ensure!(f < b, "unexpected extra frame");
            let blob = self.ingest_bytes(&data)?;
            frozen.mapped.insert(f, blob.sha256.clone());
            let receipt = verify(&frozen, f, &data)?;
            frames.insert(f, PinnedFrame { receipt, blob });
            Ok(())
        };
        if d.movie {
            crate::codec::import_movie(&self.media(&d.files[0])?, |image| {
                push(png(image.into(), size)?)
            })?;
        } else {
            for hint in &d.files {
                let file = self.media(hint)?;
                ensure!(file.is_file(), "expected regular file");
                let bytes = self.read_local(&file, 128 << 20)?;
                let format = ImageFormat::from_path(hint)?;
                if format == ImageFormat::Png
                    && bytes.get(16..24)
                        == Some(&[size[0].to_be_bytes(), size[1].to_be_bytes()].concat()[..])
                {
                    push(bytes)?;
                } else {
                    let image = image::load_from_memory_with_format(&bytes, format)?;
                    push(png(image, size)?)?;
                }
            }
        }
        ensure!(frames.len() == d.frames as usize, "incomplete decode");
        // A held still references one blob, with a distinct receipt per source time.
        if d.frames == 1 {
            for f in a + 1..b {
                let mut pin = frames[&a].clone();
                frozen.mapped.insert(f, pin.blob.sha256.clone());
                pin.receipt.frame = f;
                pin.receipt.key = frozen.frame_key(f)?;
                frames.insert(f, pin);
            }
        }
        let index = self.put_page("reels", &Reel { frozen, frames })?;
        Ok(Take {
            available: d.available,
            source: Source::Reel { index },
            scene: None,
            scene_hash: None,
            events: vec![],
        })
    }

    pub(crate) fn import_path(
        &self,
        op: &PathOp,
        t: &mut Timeline,
        shots: &mut BTreeMap<String, Shot>,
        delta: &mut Vec<Op>,
    ) -> Result<()> {
        let (shot, name, path) = match op {
            PathOp::Add { shot, take, path } | PathOp::Pick { shot, take, path } => {
                (shot, take.as_deref(), path)
            }
            PathOp::Set { shot, path } => (shot, None, path),
        };
        let _delivery = self.read_delivery(path)?;
        let d = self.probe(t, shot, name, path, false)?;
        let media = self.seal_disk(&d, t.canvas)?;
        let base = (!matches!(op, PathOp::Set { .. })).then_some(d.take.as_str());
        let (take, new) = version(shots.get(shot), base, &media)?;
        if new {
            let slot = shots.entry(shot.clone()).or_insert_with(|| Shot {
                pick: take.clone(),
                takes: BTreeMap::new(),
            });
            slot.takes.insert(take.clone(), media.clone());
            delta.push(Op::Add {
                shot: shot.clone(),
                take: take.clone(),
                media,
            });
        }
        if !matches!(op, PathOp::Add { .. }) {
            pick(t, shot, &take, &shots[shot], delta)?;
            delta.push(Op::Pick {
                shot: shot.clone(),
                take,
            });
        }
        Ok(())
    }
}

// Repeating a delivery, even after another version, reuses its exact seal.
pub(crate) fn version(
    shot: Option<&Shot>,
    base: Option<&str>,
    media: &Take,
) -> Result<(String, bool)> {
    let digest = media.digest()?;
    for n in 1.. {
        let name = match base {
            Some(s) if n == 1 => s.to_owned(),
            Some(s) => format!("{s}~{n}"),
            None => format!("v{n}"),
        };
        valid_id(&name)?;
        match shot.and_then(|s| s.takes.get(&name)) {
            None => return Ok((name, true)),
            Some(t) if t.digest()? == digest => return Ok((name, false)),
            _ => {}
        }
    }
    unreachable!()
}
