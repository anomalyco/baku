//! `BSC1`: baked secondary motion of one actor, readable at any frame.
//!
//! A frame stores displacements from the evaluator's own pose in the entity's
//! space: every vertex of a simulated mesh, and a few guides of a strand set.
//! Playback adds them to whatever the evaluator returns, so blur samples and
//! small edits after the bake stay smooth.
//!
//!   u32 magic, version; u64 key; i32 first; u32 frames, samples, parts;
//!   u64 data_start; parts; f32 displacement[frames][samples][3]
//!   part: u32 kind, points; u64 topology; u32 samples; str name;
//!         strands: u32 count, offset[count + 1], guides, keys;
//!                  (u32 guide, f32 weight)[count][3]

use super::{DomResult, fail};
use ba_ext::eval_v3::EvalOutput;
use glam::Vec3;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

const MAGIC: &[u8; 4] = b"BSC1";
const VERSION: u32 = 1;
const HEADER: usize = 40;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct StrandMap {
    pub offsets: Vec<u32>,
    pub guides: u32,
    pub keys: u32,
    pub weights: Vec<[(u32, f32); 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CachedPart {
    pub name: String,
    pub points: u32,
    pub topology: u64,
    pub samples: u32,
    pub strands: Option<StrandMap>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Layout {
    pub key: u64,
    pub first: i32,
    pub frames: u32,
    pub parts: Vec<CachedPart>,
}

impl Layout {
    fn samples(&self) -> usize {
        self.parts.iter().map(|part| part.samples as usize).sum()
    }

    fn encode(&self) -> Vec<u8> {
        let mut body = Vec::new();
        let u32s = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
        for part in &self.parts {
            u32s(&mut body, u32::from(part.strands.is_some()));
            u32s(&mut body, part.points);
            body.extend(part.topology.to_le_bytes());
            u32s(&mut body, part.samples);
            u32s(&mut body, part.name.len() as u32);
            body.extend(part.name.as_bytes());
            if let Some(map) = &part.strands {
                u32s(&mut body, map.weights.len() as u32);
                map.offsets.iter().for_each(|&v| u32s(&mut body, v));
                u32s(&mut body, map.guides);
                u32s(&mut body, map.keys);
                for (guide, weight) in map.weights.iter().flatten() {
                    u32s(&mut body, *guide);
                    body.extend(weight.to_le_bytes());
                }
            }
        }
        let mut out = MAGIC.to_vec();
        u32s(&mut out, VERSION);
        out.extend(self.key.to_le_bytes());
        out.extend(self.first.to_le_bytes());
        u32s(&mut out, self.frames);
        u32s(&mut out, self.samples() as u32);
        u32s(&mut out, self.parts.len() as u32);
        out.extend(((HEADER + body.len()) as u64).to_le_bytes());
        out.extend(body);
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = Fields(bytes.get(8..)?);
        let key = r.u64()?;
        let first = r.u32()? as i32;
        let frames = r.u32()?;
        let samples = r.u32()?;
        let count = r.u32()?;
        r.u64()?;
        let mut parts = Vec::new();
        for _ in 0..count {
            let kind = r.u32()?;
            let points = r.u32()?;
            let topology = r.u64()?;
            let samples = r.u32()?;
            let length = r.u32()? as usize;
            let name = String::from_utf8(r.take(length)?.to_vec()).ok()?;
            let strands = if kind == 1 {
                let strands = r.u32()? as usize;
                let offsets = r.u32s(strands.checked_add(1)?)?;
                let (guides, keys) = (r.u32()?, r.u32()?);
                let weights = r
                    .take(strands.checked_mul(24)?)?
                    .as_chunks::<24>()
                    .0
                    .iter()
                    .map(|chunk| {
                        std::array::from_fn(|i| {
                            let at = |n: usize| chunk[n..n + 4].try_into().unwrap();
                            (u32::from_le_bytes(at(i * 8)), f32::from_le_bytes(at(i * 8 + 4)))
                        })
                    })
                    .collect::<Vec<[(u32, f32); 3]>>();
                let valid = offsets[0] == 0
                    && offsets.windows(2).all(|w| w[1] >= w[0] + 2)
                    && offsets.last() == Some(&points)
                    && keys >= 2
                    && guides.checked_mul(keys) == Some(samples)
                    && weights.iter().flatten().all(|w| w.0 < guides);
                if !valid {
                    return None;
                }
                Some(StrandMap {
                    offsets,
                    guides,
                    keys,
                    weights,
                })
            } else if kind == 0 && samples == points {
                None
            } else {
                return None;
            };
            parts.push(CachedPart {
                name,
                points,
                topology,
                samples,
                strands,
            });
        }
        let layout = Self {
            key,
            first,
            frames,
            parts,
        };
        (r.0.is_empty() && frames > 0 && layout.samples() == samples as usize).then_some(layout)
    }
}

struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn u32s(&mut self, n: usize) -> Option<Vec<u32>> {
        let bytes = self.take(n.checked_mul(4)?)?;
        Some(bytes.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect())
    }
}

/// Streams a bake to a temporary file beside its target and publishes it whole.
pub(super) struct Writer {
    file: tempfile::NamedTempFile,
    layout: Layout,
    written: u32,
}

impl Writer {
    pub fn new(folder: &Path, layout: Layout) -> DomResult<Self> {
        let io = |e: std::io::Error| fail(format!("cannot write a bake in '{}': {e}", folder.display()));
        std::fs::create_dir_all(folder).map_err(io)?;
        let mut file = tempfile::NamedTempFile::new_in(folder).map_err(io)?;
        file.write_all(&layout.encode()).map_err(io)?;
        Ok(Self {
            file,
            layout,
            written: 0,
        })
    }

    pub fn frame(&mut self, displacement: &[Vec3]) -> DomResult<()> {
        if displacement.len() != self.layout.samples() || self.written == self.layout.frames {
            return Err(fail("a simulated part changed its layout during the bake"));
        }
        let mut bytes = Vec::with_capacity(displacement.len() * 12);
        for v in displacement {
            if !v.is_finite() {
                return Err(fail("the simulation became unstable: lower stiffness or speed"));
            }
            v.to_array().iter().for_each(|c| bytes.extend(c.to_le_bytes()));
        }
        self.written += 1;
        self.file
            .write_all(&bytes)
            .map_err(|e| fail(format!("cannot write a bake: {e}")))
    }

    pub fn publish(mut self, path: &Path, key: u64) -> DomResult<()> {
        debug_assert_eq!(self.written, self.layout.frames);
        self.layout.key = key;
        let io = |e: std::io::Error| fail(format!("cannot write '{}': {e}", path.display()));
        self.file.seek(SeekFrom::Start(0)).map_err(io)?;
        self.file.write_all(&self.layout.encode()).map_err(io)?;
        self.file.as_file().sync_all().map_err(io)?;
        // Windows does not replace a file that is still open.
        OPEN.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|c| c.path != path);
        self.file.persist(path).map_err(|e| io(e.error))?;
        Ok(())
    }
}

pub(super) struct MotionCache {
    path: PathBuf,
    pub layout: Layout,
    data_start: u64,
    file: Mutex<File>,
}

/// The bakes this process is playing. A handful per scene, small headers.
static OPEN: Mutex<Vec<Arc<MotionCache>>> = Mutex::new(Vec::new());

/// Open a bake, checking that the file still is the one the actor was given.
pub(super) fn open(path: &str, key: u64) -> DomResult<Arc<MotionCache>> {
    let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
    let path = Path::new(path);
    if let Some(cache) = open.iter().find(|c| c.path == path && c.layout.key == key) {
        return Ok(Arc::clone(cache));
    }
    let wrong = |what: &str| {
        fail(format!(
            "baked motion '{}' {what}: bake the actor again or clear its bake",
            path.display()
        ))
    };
    let mut file = File::open(path).map_err(|e| wrong(&format!("cannot be read ({e})")))?;
    let size = file.metadata().map_err(|e| wrong(&e.to_string()))?.len();
    let mut head = [0u8; HEADER];
    file.read_exact(&mut head).map_err(|_| wrong("is damaged"))?;
    let data_start = u64::from_le_bytes(head[32..40].try_into().unwrap());
    if &head[..4] != MAGIC || head[4..8] != VERSION.to_le_bytes() || data_start > size {
        return Err(wrong("is damaged"));
    }
    let mut bytes = head.to_vec();
    Read::by_ref(&mut file)
        .take(data_start.saturating_sub(HEADER as u64))
        .read_to_end(&mut bytes)
        .map_err(|e| wrong(&e.to_string()))?;
    let layout = Layout::decode(&bytes).ok_or_else(|| wrong("is damaged"))?;
    let data = layout.samples() as u64 * 12 * u64::from(layout.frames);
    if size - data_start != data {
        return Err(wrong("is incomplete"));
    }
    if layout.key != key {
        return Err(wrong("was replaced by a different bake"));
    }
    let cache = Arc::new(MotionCache {
        path: path.to_owned(),
        layout,
        data_start,
        file: Mutex::new(file),
    });
    open.retain(|c| c.path != path);
    open.push(Arc::clone(&cache));
    Ok(cache)
}

impl MotionCache {
    fn frame(&self, index: u32) -> DomResult<Vec<Vec3>> {
        let mut bytes = vec![0u8; self.layout.samples() * 12];
        let at = self.data_start + bytes.len() as u64 * u64::from(index);
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        file.seek(SeekFrom::Start(at))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| fail(format!("cannot read '{}': {e}", self.path.display())))?;
        Ok(bytes
            .as_chunks::<12>()
            .0
            .iter()
            .map(|chunk| {
                Vec3::from_array(std::array::from_fn(|i| {
                    f32::from_le_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap())
                }))
            })
            .collect())
    }

    /// Displacements at a time, blended between frames and held past the ends.
    pub fn sample(&self, frame: f32) -> DomResult<Vec<Vec3>> {
        let last = self.layout.frames - 1;
        let at = (frame - self.layout.first as f32).clamp(0., last as f32);
        let (index, blend) = (at.floor() as u32, at.fract());
        let mut values = self.frame(index)?;
        if blend > 0. {
            for (v, next) in values.iter_mut().zip(self.frame(index + 1)?) {
                *v = v.lerp(next, blend);
            }
        }
        Ok(values)
    }

    /// Whether every baked part still has the layout it was baked with.
    pub fn fits(&self, output: &EvalOutput) -> Result<(), String> {
        for part in &self.layout.parts {
            let found = if part.strands.is_some() {
                output
                    .curves
                    .iter()
                    .find(|c| c.name == part.name)
                    .map(|c| (c.positions.len(), c.topology_hash))
            } else {
                output
                    .meshes
                    .iter()
                    .find(|m| m.name == part.name)
                    .map(|m| (m.positions.len(), m.topology_hash))
            };
            if found != Some((part.points as usize, part.topology)) {
                return Err(part.name.clone());
            }
        }
        Ok(())
    }

    /// Move the baked parts of an evaluated pose.
    pub fn apply(&self, output: &mut EvalOutput, frame: f32) -> DomResult<()> {
        self.fits(output).map_err(|part| {
            fail(format!(
                "baked motion no longer fits part '{part}': bake the actor again or clear its bake"
            ))
        })?;
        let values = self.sample(frame)?;
        let mut rest = &values[..];
        for part in &self.layout.parts {
            let (own, tail) = rest.split_at(part.samples as usize);
            rest = tail;
            if let Some(map) = &part.strands {
                let curves = output.curves.iter_mut().find(|c| c.name == part.name);
                bend_strands(&mut curves.expect("fits").positions, map, own);
            } else {
                let mesh = output.meshes.iter_mut().find(|m| m.name == part.name);
                let mesh = mesh.expect("fits");
                for (p, d) in mesh.positions.iter_mut().zip(own) {
                    *p = (Vec3::from(*p) + *d).to_array();
                }
                // The evaluator's normals describe the unsimulated surface.
                mesh.normals = None;
            }
        }
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        self.data_start + self.layout.samples() as u64 * 12 * u64::from(self.layout.frames)
    }
}

/// Add interpolated guide displacements, then restore each segment's length.
fn bend_strands(points: &mut [[f32; 3]], map: &StrandMap, displacement: &[Vec3]) {
    let keys = map.keys as usize;
    for (range, weights) in map.offsets.windows(2).zip(&map.weights) {
        let strand = &mut points[range[0] as usize..range[1] as usize];
        let base: Vec<Vec3> = strand.iter().map(|&p| p.into()).collect();
        let lengths: Vec<f32> = base.windows(2).map(|w| w[0].distance(w[1])).collect();
        let total: f32 = lengths.iter().sum();
        let at = |fraction: f32| {
            let x = fraction.clamp(0., 1.) * (keys - 1) as f32;
            let k = (x as usize).min(keys - 2);
            weights
                .iter()
                .map(|&(guide, weight)| {
                    let own = &displacement[guide as usize * keys..][..keys];
                    own[k].lerp(own[k + 1], x - k as f32) * weight
                })
                .sum::<Vec3>()
        };
        let mut travelled = 0.;
        let mut previous = base[0] + at(0.);
        strand[0] = previous.to_array();
        for (i, &length) in lengths.iter().enumerate() {
            travelled += length;
            let goal = base[i + 1] + at(if total > 0. { travelled / total } else { 0. });
            let direction = (goal - previous)
                .try_normalize()
                .unwrap_or_else(|| (base[i + 1] - base[i]).normalize_or_zero());
            previous += direction * length;
            strand[i + 1] = previous.to_array();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Layout {
        Layout {
            key: 0,
            first: 10,
            frames: 3,
            parts: vec![
                CachedPart {
                    name: "Sheet".into(),
                    points: 1,
                    topology: 5,
                    samples: 1,
                    strands: None,
                },
                CachedPart {
                    name: "Fibres".into(),
                    points: 3,
                    topology: 6,
                    samples: 2,
                    strands: Some(StrandMap {
                        offsets: vec![0, 3],
                        guides: 1,
                        keys: 2,
                        weights: vec![[(0, 1.), (0, 0.), (0, 0.)]],
                    }),
                },
            ],
        }
    }

    #[test]
    fn frames_play_in_any_order_and_a_replaced_file_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("take.bsc");
        let write = |key: u64| {
            let mut writer = Writer::new(dir.path(), layout()).unwrap();
            for frame in 0..3 {
                writer.frame(&[Vec3::X * frame as f32, Vec3::ZERO, Vec3::Y]).unwrap();
            }
            writer.publish(&path, key).unwrap();
        };
        write(7);
        let text = path.to_str().unwrap();
        let cache = open(text, 7).unwrap();
        for (frame, x) in [(12., 2.), (10.5, 0.5), (11., 1.), (-4., 0.), (99., 2.)] {
            assert_eq!(cache.sample(frame).unwrap()[0].x, x);
        }
        write(8);
        assert!(open(text, 9).is_err());
        assert_eq!(open(text, 8).unwrap().layout.key, 8);
        let bytes = std::fs::read(&path).unwrap();
        for end in [10, HEADER, bytes.len() - 1] {
            let short = dir.path().join("short.bsc");
            std::fs::write(&short, &bytes[..end]).unwrap();
            assert!(open(short.to_str().unwrap(), 8).is_err());
        }
        let mut writer = Writer::new(dir.path(), layout()).unwrap();
        assert!(writer.frame(&[Vec3::NAN, Vec3::ZERO, Vec3::ZERO]).is_err());
        assert!(writer.frame(&[Vec3::ZERO]).is_err());
    }

    #[test]
    fn strands_bend_without_stretching() {
        let map = layout().parts[1].strands.clone().unwrap();
        let mut points = [[0., 0., 0.], [0., 0., 1.], [0., 0., 3.]];
        bend_strands(&mut points, &map, &[Vec3::ZERO, Vec3::X * 2.]);
        let p = points.map(Vec3::from);
        assert_eq!(p[0], Vec3::ZERO);
        assert!((p[0].distance(p[1]) - 1.).abs() < 1e-6);
        assert!((p[1].distance(p[2]) - 2.).abs() < 1e-6);
        assert!(p[2].x > 1.);
    }
}
