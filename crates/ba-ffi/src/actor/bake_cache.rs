//! `BSC1` v2: baked secondary motion of one actor, readable at any frame.
//!
//! Each frame stores a fixed-stride slice of `f32` in the entity's space,
//! relative to the evaluator's own pose, so random-access seeks are `O(1)` and
//! sub-frame interpolation keeps rigid bodies and `BND1` links strictly rigid.
//!
//!   u32 magic ("BSC1"), version (2); u64 key; i32 first;
//!   u32 frames, frame_floats, parts; u64 data_start;
//!   part[parts]; f32 data[frames][frame_floats]
//!
//!   part: u32 kind, points; u64 topology; u32 floats; str name; payload
//!     0 Mesh:    floats = 3 * points (dx, dy, dz)
//!     1 Strands: floats = 3 * guides * keys; payload = StrandMap
//!     2 Rod:     floats = 7 * points (dx, dy, dz, qx, qy, qz, qw);
//!                payload = u32 closed, u32 strand_count, u32 offsets[strand_count + 1]
//!     3 Body:    floats = 7 (dx, dy, dz, qx, qy, qz, qw relative to evaluator centroid)
//!     4 Bound:   floats = 0; payload = u32 rod_part, u32 strand, f32 link_s[points]

use super::{DomResult, fail};
use ba_data_abi::ext::eval_v3::EvalOutput;
use glam::{Mat3, Quat, Vec3};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

const MAGIC: &[u8; 4] = b"BSC1";
const VERSION: u32 = 2;
const HEADER: usize = 40;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct StrandMap {
    pub offsets: Vec<u32>,
    pub guides: u32,
    pub keys: u32,
    pub weights: Vec<[(u32, f32); 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum PartKind {
    Mesh,
    Strands(StrandMap),
    Rod {
        closed: bool,
        offsets: Vec<u32>,
    },
    Body,
    Bound {
        rod_part: u32,
        strand: u32,
        link_s: Vec<f32>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CachedPart {
    pub name: String,
    pub points: u32,
    pub topology: u64,
    pub kind: PartKind,
}

impl CachedPart {
    pub fn floats(&self) -> usize {
        match &self.kind {
            PartKind::Mesh => self.points as usize * 3,
            PartKind::Strands(m) => (m.guides as usize) * (m.keys as usize) * 3,
            PartKind::Rod { .. } => self.points as usize * 7,
            PartKind::Body => 7,
            PartKind::Bound { .. } => 0,
        }
    }

    fn is_curves(&self) -> bool {
        matches!(self.kind, PartKind::Strands(_) | PartKind::Rod { .. })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Layout {
    pub key: u64,
    pub first: i32,
    pub frames: u32,
    pub parts: Vec<CachedPart>,
}

impl Layout {
    pub fn frame_floats(&self) -> usize {
        self.parts.iter().map(CachedPart::floats).sum()
    }

    /// Identity (zero-displacement) frame matching this layout.
    pub fn identity_frame(&self, output: &EvalOutput) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.frame_floats());
        for part in &self.parts {
            match &part.kind {
                PartKind::Mesh | PartKind::Strands(_) => {
                    out.resize(out.len() + part.floats(), 0.0);
                }
                PartKind::Rod { closed, offsets } => {
                    let pts = output
                        .curves
                        .iter()
                        .find(|c| c.name == part.name)
                        .map(|c| &c.positions[..])
                        .unwrap_or(&[]);
                    let quats = if pts.len() == part.points as usize {
                        rod_frames(pts, offsets, *closed)
                    } else {
                        vec![Quat::IDENTITY; part.points as usize]
                    };
                    for q in quats {
                        out.extend_from_slice(&[0.0, 0.0, 0.0, q.x, q.y, q.z, q.w]);
                    }
                }
                PartKind::Body => {
                    out.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
                }
                PartKind::Bound { .. } => {}
            }
        }
        out
    }

    fn encode(&self) -> Vec<u8> {
        let mut body = Vec::new();
        let u32s = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
        for part in &self.parts {
            let code = match &part.kind {
                PartKind::Mesh => 0u32,
                PartKind::Strands(_) => 1,
                PartKind::Rod { .. } => 2,
                PartKind::Body => 3,
                PartKind::Bound { .. } => 4,
            };
            u32s(&mut body, code);
            u32s(&mut body, part.points);
            body.extend(part.topology.to_le_bytes());
            u32s(&mut body, part.floats() as u32);
            u32s(&mut body, part.name.len() as u32);
            body.extend(part.name.as_bytes());
            match &part.kind {
                PartKind::Mesh | PartKind::Body => {}
                PartKind::Strands(map) => {
                    u32s(&mut body, map.weights.len() as u32);
                    map.offsets.iter().for_each(|&v| u32s(&mut body, v));
                    u32s(&mut body, map.guides);
                    u32s(&mut body, map.keys);
                    for (guide, weight) in map.weights.iter().flatten() {
                        u32s(&mut body, *guide);
                        body.extend(weight.to_le_bytes());
                    }
                }
                PartKind::Rod { closed, offsets } => {
                    u32s(&mut body, u32::from(*closed));
                    u32s(&mut body, offsets.len().saturating_sub(1) as u32);
                    offsets.iter().for_each(|&v| u32s(&mut body, v));
                }
                PartKind::Bound {
                    rod_part,
                    strand,
                    link_s,
                } => {
                    u32s(&mut body, *rod_part);
                    u32s(&mut body, *strand);
                    for &s in link_s {
                        body.extend(s.to_le_bytes());
                    }
                }
            }
        }
        let mut out = MAGIC.to_vec();
        u32s(&mut out, VERSION);
        out.extend(self.key.to_le_bytes());
        out.extend(self.first.to_le_bytes());
        u32s(&mut out, self.frames);
        u32s(&mut out, self.frame_floats() as u32);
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
        let frame_floats = r.u32()?;
        let count = r.u32()?;
        r.u64()?;
        let mut parts = Vec::new();
        for _ in 0..count {
            let code = r.u32()?;
            let points = r.u32()?;
            let topology = r.u64()?;
            let floats = r.u32()?;
            let length = r.u32()? as usize;
            let name = String::from_utf8(r.take(length)?.to_vec()).ok()?;
            let kind = match code {
                0 => {
                    if points.checked_mul(3)? != floats {
                        return None;
                    }
                    PartKind::Mesh
                }
                1 => {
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
                        && guides.checked_mul(keys)?.checked_mul(3)? == floats
                        && weights.iter().flatten().all(|w| w.0 < guides);
                    if !valid {
                        return None;
                    }
                    PartKind::Strands(StrandMap {
                        offsets,
                        guides,
                        keys,
                        weights,
                    })
                }
                2 => {
                    let closed = r.u32()? != 0;
                    let strands = r.u32()? as usize;
                    let offsets = r.u32s(strands.checked_add(1)?)?;
                    let valid = offsets[0] == 0
                        && offsets.windows(2).all(|w| w[1] >= w[0] + 2)
                        && offsets.last() == Some(&points)
                        && points.checked_mul(7)? == floats;
                    if !valid {
                        return None;
                    }
                    PartKind::Rod { closed, offsets }
                }
                3 => {
                    if floats != 7 {
                        return None;
                    }
                    PartKind::Body
                }
                4 => {
                    if floats != 0 {
                        return None;
                    }
                    let rod_part = r.u32()?;
                    let strand = r.u32()?;
                    let link_s = r.f32s(points as usize)?;
                    if link_s.iter().any(|v| !v.is_finite()) {
                        return None;
                    }
                    PartKind::Bound {
                        rod_part,
                        strand,
                        link_s,
                    }
                }
                _ => return None,
            };
            parts.push(CachedPart {
                name,
                points,
                topology,
                kind,
            });
        }
        // Validate Bound references.
        for part in &parts {
            if let PartKind::Bound {
                rod_part, strand, ..
            } = &part.kind
            {
                let target = parts.get(*rod_part as usize)?;
                let PartKind::Rod { offsets, .. } = &target.kind else {
                    return None;
                };
                if (*strand as usize) + 1 >= offsets.len() {
                    return None;
                }
            }
        }
        let layout = Self {
            key,
            first,
            frames,
            parts,
        };
        (r.0.is_empty() && frames > 0 && layout.frame_floats() == frame_floats as usize)
            .then_some(layout)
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
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect(),
        )
    }
    fn f32s(&mut self, n: usize) -> Option<Vec<f32>> {
        let bytes = self.take(n.checked_mul(4)?)?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
        )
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
        let io =
            |e: std::io::Error| fail(format!("cannot write a bake in '{}': {e}", folder.display()));
        std::fs::create_dir_all(folder).map_err(io)?;
        let mut file = tempfile::NamedTempFile::new_in(folder).map_err(io)?;
        file.write_all(&layout.encode()).map_err(io)?;
        Ok(Self {
            file,
            layout,
            written: 0,
        })
    }

    pub fn frame(&mut self, values: &[f32]) -> DomResult<()> {
        if values.len() != self.layout.frame_floats() || self.written == self.layout.frames {
            return Err(fail("a simulated part changed its layout during the bake"));
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            if !v.is_finite() {
                return Err(fail(
                    "the simulation became unstable: lower stiffness or speed",
                ));
            }
            bytes.extend(v.to_le_bytes());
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
    let data = layout.frame_floats() as u64 * 4 * u64::from(layout.frames);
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
    fn frame(&self, index: u32) -> DomResult<Vec<f32>> {
        let mut bytes = vec![0u8; self.layout.frame_floats() * 4];
        let at = self.data_start + bytes.len() as u64 * u64::from(index);
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        file.seek(SeekFrom::Start(at))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|e| fail(format!("cannot read '{}': {e}", self.path.display())))?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect())
    }

    /// Frame values at a time, blended between frames (slerp for quaternions)
    /// and held past the ends.
    pub fn sample(&self, frame: f32) -> DomResult<Vec<f32>> {
        let last = self.layout.frames - 1;
        let at = (frame - self.layout.first as f32).clamp(0., last as f32);
        let (index, blend) = (at.floor() as u32, at.fract());
        let mut a = self.frame(index)?;
        if blend > 0. {
            let b = self.frame(index + 1)?;
            let mut off = 0usize;
            for part in &self.layout.parts {
                let len = part.floats();
                match &part.kind {
                    PartKind::Mesh | PartKind::Strands(_) => {
                        for i in off..off + len {
                            a[i] += (b[i] - a[i]) * blend;
                        }
                    }
                    PartKind::Rod { .. } | PartKind::Body => {
                        for (ca, cb) in a[off..off + len]
                            .as_chunks_mut::<7>()
                            .0
                            .iter_mut()
                            .zip(b[off..off + len].as_chunks::<7>().0)
                        {
                            for k in 0..3 {
                                ca[k] += (cb[k] - ca[k]) * blend;
                            }
                            let qa = Quat::from_xyzw(ca[3], ca[4], ca[5], ca[6]).normalize();
                            let qb = Quat::from_xyzw(cb[3], cb[4], cb[5], cb[6]).normalize();
                            let q = qa.slerp(qb, blend);
                            ca[3..7].copy_from_slice(&[q.x, q.y, q.z, q.w]);
                        }
                    }
                    PartKind::Bound { .. } => {}
                }
                off += len;
            }
        }
        Ok(a)
    }

    /// Whether every baked part still has the layout it was baked with.
    pub fn fits(&self, output: &EvalOutput) -> Result<(), String> {
        for part in &self.layout.parts {
            let found = if part.is_curves() {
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
        type SavedRod = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<Quat>);
        let mut saved_rods: Vec<Option<SavedRod>> =
            vec![None; self.layout.parts.len()];
        let has_bound = self
            .layout
            .parts
            .iter()
            .any(|p| matches!(p.kind, PartKind::Bound { .. }));

        for (pi, part) in self.layout.parts.iter().enumerate() {
            let (own, tail) = rest.split_at(part.floats());
            rest = tail;
            match &part.kind {
                PartKind::Mesh => {
                    let mesh = output
                        .meshes
                        .iter_mut()
                        .find(|m| m.name == part.name)
                        .expect("fits");
                    for (p, d) in mesh.positions.iter_mut().zip(own.as_chunks::<3>().0) {
                        p[0] += d[0];
                        p[1] += d[1];
                        p[2] += d[2];
                    }
                    mesh.normals = None;
                }
                PartKind::Strands(map) => {
                    let disp: Vec<Vec3> = own
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|c| Vec3::new(c[0], c[1], c[2]))
                        .collect();
                    let curves = output
                        .curves
                        .iter_mut()
                        .find(|c| c.name == part.name)
                        .expect("fits");
                    bend_strands(&mut curves.positions, map, &disp);
                }
                PartKind::Rod { .. } => {
                    let curves = output
                        .curves
                        .iter_mut()
                        .find(|c| c.name == part.name)
                        .expect("fits");
                    let eval_pos = if has_bound {
                        Some(curves.positions.clone())
                    } else {
                        None
                    };
                    let mut sim_quats = if has_bound {
                        Vec::with_capacity(curves.positions.len())
                    } else {
                        Vec::new()
                    };
                    for (p, c) in curves.positions.iter_mut().zip(own.as_chunks::<7>().0) {
                        p[0] += c[0];
                        p[1] += c[1];
                        p[2] += c[2];
                        if has_bound {
                            sim_quats.push(Quat::from_xyzw(c[3], c[4], c[5], c[6]).normalize());
                        }
                    }
                    if let Some(ep) = eval_pos {
                        saved_rods[pi] = Some((ep, curves.positions.clone(), sim_quats));
                    }
                }
                PartKind::Body => {
                    let mesh = output
                        .meshes
                        .iter_mut()
                        .find(|m| m.name == part.name)
                        .expect("fits");
                    if !mesh.positions.is_empty() {
                        let c = centroid(&mesh.positions);
                        let d = Vec3::new(own[0], own[1], own[2]);
                        let q = Quat::from_xyzw(own[3], own[4], own[5], own[6]).normalize();
                        for p in &mut mesh.positions {
                            *p = (c + d + q * (Vec3::from(*p) - c)).to_array();
                        }
                        mesh.normals = None;
                    }
                }
                PartKind::Bound { .. } => {}
            }
        }

        if has_bound {
            for part in &self.layout.parts {
                let PartKind::Bound {
                    rod_part,
                    strand,
                    link_s,
                } = &part.kind
                else {
                    continue;
                };
                let target = &self.layout.parts[*rod_part as usize];
                let PartKind::Rod { closed, offsets } = &target.kind else {
                    continue;
                };
                let Some((eval_pos, sim_pos, sim_quats)) = &saved_rods[*rod_part as usize] else {
                    continue;
                };
                let si = *strand as usize;
                let range = offsets[si] as usize..offsets[si + 1] as usize;
                let ep = &eval_pos[range.clone()];
                let sp = &sim_pos[range.clone()];
                let sq = &sim_quats[range];
                let eq = rod_frames(ep, &[0, ep.len() as u32], *closed);
                let arc = arc_lengths(ep, *closed);
                let mesh = output
                    .meshes
                    .iter_mut()
                    .find(|m| m.name == part.name)
                    .expect("fits");
                for (p, &s) in mesh.positions.iter_mut().zip(link_s) {
                    let (pe, qe) = sample_rod(ep, &eq, &arc, *closed, s);
                    let (ps, qs) = sample_rod(sp, sq, &arc, *closed, s);
                    let dq = qs * qe.conjugate();
                    *p = (ps + dq * (Vec3::from(*p) - pe)).to_array();
                }
                mesh.normals = None;
            }
        }
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        self.data_start + self.layout.frame_floats() as u64 * 4 * u64::from(self.layout.frames)
    }
}

pub(super) fn centroid(points: &[[f32; 3]]) -> Vec3 {
    if points.is_empty() {
        return Vec3::ZERO;
    }
    points.iter().map(|&p| Vec3::from(p)).sum::<Vec3>() / points.len() as f32
}

/// Deterministic parallel-transport frames (`x` across, `y` normal, `z` tangent),
/// matching `ba-links`'s initial frame convention.
pub(super) fn rod_frames(points: &[[f32; 3]], offsets: &[u32], closed: bool) -> Vec<Quat> {
    let mut out = vec![Quat::IDENTITY; points.len()];
    for w in offsets.windows(2) {
        let first = w[0] as usize;
        let count = (w[1] - w[0]) as usize;
        if count < 2 {
            continue;
        }
        let tangent_at = |k: usize| -> Vec3 {
            let (a, b) = if closed {
                ((k + count - 1) % count, (k + 1) % count)
            } else if k == 0 {
                (0, 1)
            } else if k + 1 == count {
                (count - 2, count - 1)
            } else {
                (k - 1, k + 1)
            };
            (Vec3::from(points[first + b]) - Vec3::from(points[first + a]))
                .try_normalize()
                .unwrap_or(Vec3::Z)
        };
        let any_perp = |u: Vec3| -> Vec3 {
            let c = if u.x.abs() < 0.8 { Vec3::X } else { Vec3::Y };
            u.cross(c).normalize()
        };
        let mut prev_t = tangent_at(0);
        let mut prev_n = any_perp(prev_t);
        for k in 0..count {
            let t = tangent_at(k);
            let n = (Quat::from_rotation_arc(prev_t, t) * prev_n)
                .reject_from(t)
                .try_normalize()
                .unwrap_or_else(|| any_perp(t));
            let x = n.cross(t).normalize_or_zero();
            out[first + k] = Quat::from_mat3(&Mat3::from_cols(x, n, t)).normalize();
            prev_t = t;
            prev_n = n;
        }
    }
    out
}

fn arc_lengths(points: &[[f32; 3]], closed: bool) -> Vec<f32> {
    let n = points.len();
    let segs = if closed { n } else { n.saturating_sub(1) };
    let mut out = Vec::with_capacity(segs + 1);
    out.push(0.0);
    let mut acc = 0.0f32;
    for k in 0..segs {
        let a = Vec3::from(points[k]);
        let b = Vec3::from(points[(k + 1) % n]);
        acc += a.distance(b);
        out.push(acc);
    }
    out
}

fn sample_rod(
    points: &[[f32; 3]],
    quats: &[Quat],
    arc: &[f32],
    closed: bool,
    s: f32,
) -> (Vec3, Quat) {
    let n = points.len();
    let total = *arc.last().unwrap_or(&0.0);
    if n == 0 || total <= 0.0 {
        return (
            points.first().copied().map_or(Vec3::ZERO, Vec3::from),
            quats.first().copied().unwrap_or(Quat::IDENTITY),
        );
    }
    let s = if closed {
        s.rem_euclid(total)
    } else {
        s.clamp(0.0, total)
    };
    let segs = arc.len() - 1;
    let idx = arc
        .partition_point(|&v| v <= s)
        .saturating_sub(1)
        .min(segs - 1);
    let span = arc[idx + 1] - arc[idx];
    let t = if span > 0.0 {
        ((s - arc[idx]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let next = (idx + 1) % n;
    let p = Vec3::from(points[idx]).lerp(Vec3::from(points[next]), t);
    let q = quats[idx].slerp(quats[next], t);
    (p, q)
}

fn sample_polyline_arc(pts: &[[f32; 3]], keys: usize, out: &mut [Vec3]) {
    let n = pts.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out.fill(Vec3::from(pts[0]));
        return;
    }
    let mut arc = Vec::with_capacity(n);
    arc.push(0.0f32);
    for w in pts.windows(2) {
        let d = Vec3::from(w[0]).distance(Vec3::from(w[1]));
        arc.push(arc.last().unwrap() + d);
    }
    let total = *arc.last().unwrap();
    let mut seg = 0usize;
    for (k, dst) in out.iter_mut().enumerate().take(keys) {
        let s = if keys > 1 {
            total * (k as f32 / (keys - 1) as f32)
        } else {
            0.0
        };
        while seg + 2 < n && arc[seg + 1] < s {
            seg += 1;
        }
        let span = arc[seg + 1] - arc[seg];
        let t = if span > 1e-12 {
            ((s - arc[seg]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        *dst = Vec3::from(pts[seg]).lerp(Vec3::from(pts[seg + 1]), t);
    }
}

/// Transport follower strands in each guide's parallel-transported (Bishop) frame,
/// rotating cross-section offsets `base - guide_base` by `q_cur * q_rest^*` so round
/// locks and braids never squash flat when swinging sideways, then restore each
/// segment's exact length.
fn bend_strands(points: &mut [[f32; 3]], map: &StrandMap, displacement: &[Vec3]) {
    let keys = map.keys as usize;
    let n_guides = map.guides as usize;
    if keys < 2 || n_guides == 0 {
        return;
    }

    // Reconstruct each guide's evaluated rest polyline as the weight-averaged
    // centre of its bound strands (preferring the exact weight-1 guide strand
    // when present) so the BSC1 v2 on-disk layout stays unchanged.
    let mut guide_base = vec![Vec3::ZERO; n_guides * keys];
    let mut guide_w = vec![0.0f32; n_guides];
    let mut tmp = vec![Vec3::ZERO; keys];
    for (range, weights) in map.offsets.windows(2).zip(&map.weights) {
        let strand = &points[range[0] as usize..range[1] as usize];
        if strand.is_empty() {
            continue;
        }
        let mut sampled = false;
        for &(g, w) in weights {
            let gi = g as usize;
            if w <= 0.0 || gi >= n_guides {
                continue;
            }
            if !sampled {
                sample_polyline_arc(strand, keys, &mut tmp);
                sampled = true;
            }
            let dst = &mut guide_base[gi * keys..(gi + 1) * keys];
            for (d, &p) in dst.iter_mut().zip(&tmp) {
                *d += p * w;
            }
            guide_w[gi] += w;
        }
    }
    let mut guide_rot = vec![Quat::IDENTITY; n_guides * keys];
    for gi in 0..n_guides {
        let gw = guide_w[gi];
        if gw <= 1e-12 {
            continue;
        }
        let gb = &mut guide_base[gi * keys..(gi + 1) * keys];
        let inv = 1.0 / gw;
        for p in gb.iter_mut() {
            *p *= inv;
        }
        let gd = &displacement[gi * keys..(gi + 1) * keys];
        let gr = &mut guide_rot[gi * keys..(gi + 1) * keys];
        let mut q_rest = Quat::IDENTITY;
        let mut q_cur = Quat::IDENTITY;
        for k in 0..keys - 1 {
            let tr = (gb[k + 1] - gb[k]).try_normalize().unwrap_or(q_rest * Vec3::Z);
            let tc = ((gb[k + 1] + gd[k + 1]) - (gb[k] + gd[k]))
                .try_normalize()
                .unwrap_or(tr);
            q_rest = ba_hair_gpu::transport(q_rest, tr);
            if k == 0 {
                q_cur = (Quat::from_rotation_arc(tr, tc) * q_rest).normalize();
            } else {
                q_cur = ba_hair_gpu::transport(q_cur, tc);
            }
            gr[k] = (q_cur * q_rest.conjugate()).normalize();
        }
        gr[keys - 1] = gr[keys - 2];
    }

    for (range, weights) in map.offsets.windows(2).zip(&map.weights) {
        let strand = &mut points[range[0] as usize..range[1] as usize];
        if strand.is_empty() {
            continue;
        }
        let base: Vec<Vec3> = strand.iter().map(|&p| p.into()).collect();
        let lengths: Vec<f32> = base.windows(2).map(|w| w[0].distance(w[1])).collect();
        let total: f32 = lengths.iter().sum();
        let disp_at = |fraction: f32| {
            let x = fraction.clamp(0., 1.) * (keys - 1) as f32;
            let k = (x as usize).min(keys - 2);
            let f = x - k as f32;
            weights
                .iter()
                .map(|&(guide, weight)| {
                    let own = &displacement[guide as usize * keys..][..keys];
                    own[k].lerp(own[k + 1], f) * weight
                })
                .sum::<Vec3>()
        };
        let goal_at = |p_base: Vec3, fraction: f32| {
            let x = fraction.clamp(0., 1.) * (keys - 1) as f32;
            let k = (x as usize).min(keys - 2);
            let f = x - k as f32;
            let mut acc = Vec3::ZERO;
            let mut wsum = 0.0f32;
            for &(guide, weight) in weights {
                if weight <= 0.0 {
                    continue;
                }
                let gi = guide as usize;
                let gb = &guide_base[gi * keys..][..keys];
                let gd = &displacement[gi * keys..][..keys];
                let gr = &guide_rot[gi * keys..][..keys];
                let b_g = gb[k].lerp(gb[k + 1], f);
                let c_g = b_g + gd[k].lerp(gd[k + 1], f);
                let dq = gr[k].slerp(gr[k + 1], f);
                acc += (c_g + dq * (p_base - b_g)) * weight;
                wsum += weight;
            }
            if wsum > 1e-12 {
                acc + p_base * (1.0 - wsum)
            } else {
                p_base
            }
        };
        let mut travelled = 0.;
        let mut previous = base[0] + disp_at(0.);
        strand[0] = previous.to_array();
        for (i, &length) in lengths.iter().enumerate() {
            travelled += length;
            let frac = if total > 0. { travelled / total } else { 0. };
            let goal = goal_at(base[i + 1], frac);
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
                    kind: PartKind::Mesh,
                },
                CachedPart {
                    name: "Fibres".into(),
                    points: 3,
                    topology: 6,
                    kind: PartKind::Strands(StrandMap {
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
                writer
                    .frame(&[frame as f32, 0., 0., 0., 0., 0., 0., 1., 0.])
                    .unwrap();
            }
            writer.publish(&path, key).unwrap();
        };
        write(7);
        let text = path.to_str().unwrap();
        let cache = open(text, 7).unwrap();
        for (frame, x) in [(12., 2.), (10.5, 0.5), (11., 1.), (-4., 0.), (99., 2.)] {
            assert_eq!(cache.sample(frame).unwrap()[0], x);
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
        assert!(
            writer
                .frame(&[f32::NAN, 0., 0., 0., 0., 0., 0., 0., 0.])
                .is_err()
        );
        assert!(writer.frame(&[0., 0., 0.]).is_err());
    }

    #[test]
    fn strands_bend_without_stretching() {
        let PartKind::Strands(map) = layout().parts[1].kind.clone() else {
            unreachable!();
        };
        let mut points = [[0., 0., 0.], [0., 0., 1.], [0., 0., 3.]];
        bend_strands(&mut points, &map, &[Vec3::ZERO, Vec3::X * 2.]);
        let p = points.map(Vec3::from);
        assert_eq!(p[0], Vec3::ZERO);
        assert!((p[0].distance(p[1]) - 1.).abs() < 1e-6);
        assert!((p[1].distance(p[2]) - 2.).abs() < 1e-6);
        assert!(p[2].x > 1.);
    }

    #[test]
    fn round_lock_keeps_cross_section_when_swung_sideways() {
        // 4 follower strands forming an 8 mm diameter vertical lock around (0, 0, -z),
        // swung 90 degrees to lie horizontally along +X.
        let r = 0.004f32;
        let segs = 10usize;
        let len = 0.20f32;
        let ring = [[r, 0.0], [-r, 0.0], [0.0, r], [0.0, -r]];
        let mut points = Vec::new();
        let mut offsets = vec![0u32];
        for [ox, oy] in ring {
            for k in 0..=segs {
                let z = -len * (k as f32 / segs as f32);
                points.push([ox, oy, z]);
            }
            offsets.push(points.len() as u32);
        }
        let map = StrandMap {
            offsets,
            guides: 1,
            keys: (segs + 1) as u32,
            weights: vec![[(0, 1.0), (0, 0.0), (0, 0.0)]; 4],
        };
        let disp: Vec<Vec3> = (0..=segs)
            .map(|k| {
                let u = len * (k as f32 / segs as f32);
                Vec3::new(u, 0.0, u) // (0, 0, -u) -> (u, 0, 0)
            })
            .collect();
        bend_strands(&mut points, &map, &disp);
        let tip = |s: usize| Vec3::from(points[s * (segs + 1) + segs]);
        let width_z = (tip(0).z - tip(1).z).abs() * 1000.0;
        let width_y = (tip(2).y - tip(3).y).abs() * 1000.0;
        assert!(
            (width_z - 8.0).abs() < 0.5 && (width_y - 8.0).abs() < 0.5,
            "expected ~8x8 mm round lock, got {width_z:.2} x {width_y:.2} mm"
        );
    }
}
