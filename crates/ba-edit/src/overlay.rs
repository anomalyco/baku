//! Record-time overlays are live project files, unlike pinned source takes.
//! Bind each file's bytes to both the build proof and its consuming GOPs.
//! Recheck the digest when decoding: a concurrent replacement cannot poison
//! the cache under the old key.
use crate::{Project, Range, Timeline, catalog::valid_id, compositor::Layer, raster::raster_path};
use anyhow::{Result, ensure};
use ba_frames::key;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Overlay {
    pub id: String,
    pub path: String,
    pub at: Range,
    #[serde(default)]
    pub first: i32,
    #[serde(default)]
    pub x: i32,
    #[serde(default)]
    pub y: i32,
    #[serde(default = "one")]
    pub scale: f32,
    #[serde(default = "one")]
    pub opacity: f32,
    #[serde(default)]
    pub fade_in: u32,
    #[serde(default)]
    pub fade_out: u32,
    #[serde(default)]
    pub z: i32,
}

fn one() -> f32 {
    1.
}

impl Overlay {
    fn count(&self) -> u32 {
        if self.path.contains('#') {
            self.at[1] - self.at[0]
        } else {
            1
        }
    }

    pub(crate) fn check_paths(&self, project: &Project) -> Result<()> {
        for i in 0..self.count() {
            let path = raster_path(&self.path, self.first, i)?;
            let local = project.local(project.root.join(&path))?;
            ensure!(
                local.is_file() && project.media(&path)? == local,
                "expected local overlay file"
            );
        }
        Ok(())
    }

    fn weight(&self, f: u32) -> f32 {
        let ramp = |n: u32, len: u32| {
            if len == 0 {
                1.
            } else {
                (n as f32 / len as f32).min(1.)
            }
        };
        self.opacity
            * ramp(f - self.at[0], self.fade_in).min(ramp(self.at[1] - 1 - f, self.fade_out))
    }
}

pub(crate) fn validate(t: &Timeline) -> Result<()> {
    ensure!(t.overlays.len() <= 256, "too many overlays");
    let mut ids = BTreeSet::new();
    let mut count = 0;
    for o in &t.overlays {
        valid_id(&o.id)?;
        let [a, b] = o.at;
        ensure!(
            ids.insert(&o.id)
                && a < b
                && b <= t.end()
                && o.fade_in <= b - a
                && o.fade_out <= b - a
                && (0.0..=1.).contains(&o.opacity)
                && (1. / 4096. ..=4096.).contains(&o.scale)
                && o.path.len() <= 1024
                && !o.path.contains(['\\', ':', '\0'])
                && o.path.split('/').all(|p| !matches!(p, "" | "." | "..")),
            "invalid overlay {}",
            o.id
        );
        raster_path(&o.path, o.first, o.count() - 1)?;
        count += o.count();
    }
    ensure!(count <= 100_000, "too many overlay inputs");
    Ok(())
}

const MAX_BYTES: usize = 128 << 20;
const MAX_PIXELS: usize = 16 << 20;

struct Input {
    hash: String,
    size: [u32; 2],
    pixels: OnceLock<Arc<Vec<[f32; 4]>>>,
    retain: bool,
}

struct Track<'a> {
    spec: &'a Overlay,
    inputs: Vec<Input>,
}

#[derive(Default)]
pub(crate) struct Stack<'a>(Vec<Track<'a>>);

impl<'a> Stack<'a> {
    pub fn resolve(project: &Project, t: &'a Timeline) -> Result<Self> {
        let mut remaining = MAX_PIXELS;
        let mut tracks = Vec::new();
        for spec in &t.overlays {
            let mut inputs = Vec::new();
            for i in 0..spec.count() {
                let path = raster_path(&spec.path, spec.first, i)?;
                let bytes = project.read_scoped(&path, MAX_BYTES)?;
                let size = crate::picture::raster_size(&bytes)?;
                let pixels = size[0] as usize * size[1] as usize;
                let retain = spec.count() == 1 && pixels <= remaining;
                if retain {
                    remaining -= pixels;
                }
                inputs.push(Input {
                    hash: blake3::hash(&bytes).to_hex().to_string(),
                    size,
                    pixels: OnceLock::new(),
                    retain,
                });
            }
            tracks.push(Track { spec, inputs });
        }
        tracks.sort_by_key(|track| (track.spec.z, &track.spec.id));
        Ok(Self(tracks))
    }

    pub fn fingerprint(&self) -> Result<Option<String>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let tracks: Vec<_> = self
            .0
            .iter()
            .map(|t| (t.spec, t.inputs.iter().map(|i| &i.hash).collect::<Vec<_>>()))
            .collect();
        Ok(Some(key("overlay-inputs:v1", &tracks)?))
    }

    pub fn overlaps(&self, [a, b]: Range) -> bool {
        self.0.iter().any(|t| t.spec.at[0] < b && t.spec.at[1] > a)
    }

    fn active(&self, f: u32) -> impl Iterator<Item = (&Overlay, &Input, u32)> {
        self.0.iter().filter_map(move |track| {
            let o = track.spec;
            if !(o.at[0]..o.at[1]).contains(&f) {
                return None;
            }
            let i = if track.inputs.len() == 1 {
                0
            } else {
                f - o.at[0]
            };
            Some((o, &track.inputs[i as usize], i))
        })
    }

    pub fn frame_key(&self, f: u32, mut base: String) -> Result<String> {
        for (spec, input, _) in self.active(f) {
            base = key(
                "layer-over:v1",
                &(base, spec, &input.hash, spec.weight(f).to_bits()),
            )?;
        }
        Ok(base)
    }

    pub fn layers(&self, p: &Project, f: u32) -> Result<Vec<Layer>> {
        let mut remaining = MAX_PIXELS;
        self.active(f)
            .map(|(o, input, i)| {
                let size = input.size;
                let count = size[0] as usize * size[1] as usize;
                ensure!(count <= remaining, "overlay pixel budget exceeded");
                remaining -= count;
                let pixels = if let Some(pixels) = input.pixels.get() {
                    pixels.clone()
                } else {
                    let path = raster_path(&o.path, o.first, i)?;
                    let bytes = p.read_scoped(&path, MAX_BYTES)?;
                    ensure!(
                        blake3::hash(&bytes).to_hex().as_str() == input.hash,
                        "overlay changed during build"
                    );
                    let pixels = Arc::new(crate::picture::decode_raster(&bytes, size)?);
                    if input.retain {
                        let _ = input.pixels.set(pixels.clone());
                    }
                    pixels
                };
                Ok(Layer {
                    pixels,
                    size,
                    x: o.x,
                    y: o.y,
                    scale: o.scale,
                    opacity: o.weight(f),
                })
            })
            .collect()
    }
}
