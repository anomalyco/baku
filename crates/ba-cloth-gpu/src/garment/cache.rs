//! A shot of garments: meshes sampled over the film, the live simulation and
//! its solved frames on disk, so a shot is solved once and rendered in any order.
use super::assembly::Assembly;
use super::{Body, Config, Frame, Garment, Rest, RestFold, Simulation};
use crate::{Point, Result};
use glam::{Mat4, Vec3};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: [u8; 8] = *b"BCLOTH01";
/// Magic, key of the shot, frame, vertex count.
const HEADER: usize = 8 + 32 + 4 + 4;
const CHECKSUM: usize = 32;

/// Frames solved by other shaders or other solver code are stale.
pub fn revision() -> &'static str {
    env!("GARMENT_REVISION")
}

/// Where a mesh is at one frame. Frames without deformation share their points.
#[derive(Clone, Debug)]
struct Pose {
    matrix: Mat4,
    points: Arc<Vec<Point>>,
}

/// One mesh over the film, one pose per frame from frame 0.
#[derive(Clone, Debug, Default)]
pub struct Track(Vec<Pose>);

impl Track {
    /// Adds the next frame: points in the mesh's own space and where that space is.
    pub fn push(&mut self, matrix: Mat4, points: Vec<Point>) -> Result<()> {
        if !matrix.is_finite() || matrix.determinant() == 0. {
            return Err("its transform is not invertible".into());
        }
        let points = match self.0.last() {
            Some(last) if last.points.len() != points.len() => {
                return Err("its vertex count changes during the shot".into());
            }
            Some(last) if last.matrix.determinant() * matrix.determinant() < 0. => {
                return Err("its transform turns inside out during the shot".into());
            }
            Some(last) if *last.points == points => last.points.clone(),
            _ => Arc::new(points),
        };
        self.0.push(Pose { matrix, points });
        Ok(())
    }

    pub fn frames(&self) -> usize {
        self.0.len()
    }

    /// Whether the mesh is mirrored, so that its triangles face inward in the world.
    pub fn mirrored(&self) -> bool {
        self.0.first().is_some_and(|p| p.matrix.determinant() < 0.)
    }

    pub fn matrix(&self, frame: u32) -> Option<Mat4> {
        self.0.get(frame as usize).map(|p| p.matrix)
    }

    fn append(&self, frame: usize, out: &mut Vec<Point>) {
        let Pose { matrix, points } = &self.0[frame];
        out.extend(
            points
                .iter()
                .map(|p| matrix.transform_point3(Vec3::from(*p)).to_array()),
        );
    }

    /// World positions at a frame of the track.
    pub fn world(&self, frame: u32) -> Vec<Point> {
        let mut out = vec![];
        self.append(frame as usize, &mut out);
        out
    }
}

/// Everything that decides how the cloth moves.
#[derive(Clone, Debug)]
pub struct Shot {
    pub config: Config,
    /// Positions are those of frame 0 of `cloth`.
    pub garments: Vec<Garment>,
    pub bodies: Vec<Body>,
    /// What pins follow, one per garment.
    pub cloth: Vec<Track>,
    pub body: Vec<Track>,
    /// Frames solved before frame 0 with everything held still.
    pub settle: u32,
}

/// What the last frame cost and where it came from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    pub frame: u32,
    pub vertices: u32,
    pub triangles: u32,
    /// Frames solved, read back from disk and found damaged there so far.
    pub solved: u32,
    pub loaded: u32,
    pub damaged: u32,
    /// Time of the last solved frame.
    pub solve_ms: f32,
}

/// Solves a shot in order and answers for any of its frames.
pub struct Session {
    shot: Shot,
    key: [u8; 32],
    store: Option<PathBuf>,
    sim: Option<Simulation>,
    vertices: usize,
    /// Solved frames in memory: all of them without a store, else the last few.
    kept: BTreeMap<u32, Arc<Vec<Point>>>,
    report: Report,
}

struct Hash(blake3::Hasher);

impl Hash {
    fn words<const N: usize>(&mut self, values: [u32; N]) {
        self.0.update(bytemuck::bytes_of(&values.map(u32::to_le)));
    }
    fn floats<'a>(&mut self, values: impl IntoIterator<Item = &'a f32>) {
        for v in values {
            self.0.update(&v.to_bits().to_le_bytes());
        }
    }
    fn len(&mut self, len: usize) {
        self.0.update(&(len as u64).to_le_bytes());
    }
    fn points(&mut self, points: &[Point]) {
        self.len(points.len());
        if cfg!(target_endian = "little") {
            self.0.update(bytemuck::cast_slice(points));
        } else {
            self.floats(points.iter().flatten());
        }
    }
    fn indices<const N: usize>(&mut self, items: &[[u32; N]]) {
        self.len(items.len());
        items.iter().for_each(|item| self.words(*item));
    }
    fn track(&mut self, track: &Track) {
        self.len(track.0.len());
        let mut last: Option<&Arc<Vec<Point>>> = None;
        for pose in &track.0 {
            self.floats(&pose.matrix.to_cols_array());
            let same = last.is_some_and(|l| Arc::ptr_eq(l, &pose.points));
            self.words([same as u32]);
            if !same {
                self.points(&pose.points);
            }
            last = Some(&pose.points);
        }
    }
    fn garment(&mut self, g: &Garment) {
        // Destructured so that a new field cannot be left out of the key.
        let Garment {
            name: _,
            positions,
            triangles,
            rest,
            folds,
            materials,
            triangle_material,
            layer,
            triangle_layer,
            triangle_part,
            pins,
            pin_stiffness,
            elastic,
            stiffness,
            creases,
            seams,
            chambers,
            attachments,
        } = g;
        self.points(positions);
        self.indices(triangles);
        match rest {
            Rest::Shape { positions, warp } => {
                self.words([0]);
                self.points(positions);
                self.floats(warp);
            }
            Rest::Pattern { corners } => {
                self.words([1]);
                self.len(corners.len());
                self.floats(corners.iter().flatten().flatten());
            }
        }
        self.words([matches!(folds, RestFold::FromShape) as u32, *layer]);
        self.len(materials.len());
        materials.iter().for_each(|m| self.material(m));
        self.len(triangle_material.len());
        triangle_material.iter().for_each(|m| self.words([*m]));
        for values in [triangle_layer, triangle_part] {
            self.len(values.len());
            values.iter().for_each(|v| self.words([*v]));
        }
        for values in [pins, pin_stiffness, stiffness] {
            self.len(values.len());
            self.floats(values);
        }
        self.len(attachments.len());
        for a in attachments {
            self.words([a.vertex, a.body, a.triangle]);
            self.floats(&a.barycentric);
            self.floats(&[a.offset, a.normal_stiffness, a.tangent_stiffness]);
        }
        self.len(elastic.len());
        self.floats(elastic.iter().flatten());
        self.len(creases.len());
        for c in creases {
            self.words(c.edge);
            self.floats(&[c.angle, c.stiffness]);
        }
        self.len(seams.len());
        for s in seams {
            self.words([s.start_frame, s.frames]);
            self.indices(&s.pairs);
        }
        self.len(chambers.len());
        for c in chambers {
            self.floats(&[c.pressure]);
            self.words([c.sealed as u32]);
            self.len(c.triangles.len());
            c.triangles.iter().for_each(|t| self.words([*t]));
        }
    }
    fn material(&mut self, m: &super::Material) {
        let super::Material {
            name: _,
            kg_m2,
            stretch,
            shear,
            poisson,
            max_stretch,
            bend,
            bend_hardening,
            crease_angle,
            crease_rate,
            damping,
            thickness,
            friction,
            body_friction,
            drag,
            skin_drag,
            lift,
        } = m;
        let pairs = [stretch, max_stretch, damping, friction, body_friction];
        self.floats(pairs.into_iter().flatten().chain(bend));
        self.floats([
            kg_m2,
            shear,
            poisson,
            bend_hardening,
            crease_angle,
            crease_rate,
            thickness,
            drag,
            skin_drag,
            lift,
        ]);
    }
}

/// Identity of a static settle. Unlike a shot, colliders and pin targets
/// have only one pose; include those samples directly without staging tracks.
pub fn settle_key(
    config: &Config,
    garments: &[Garment],
    bodies: &[Body],
    targets: &[Point],
    steps: u32,
    tolerance: f32,
) -> [u8; 32] {
    let mut h = inputs(config, garments, bodies, steps);
    h.0.update(b"static");
    h.floats(&[tolerance]);
    h.points(targets);
    for body in bodies {
        h.points(&body.positions);
    }
    *h.0.finalize().as_bytes()
}

fn inputs(config: &Config, garments: &[Garment], bodies: &[Body], settle: u32) -> Hash {
    let mut h = Hash(blake3::Hasher::new());
    h.0.update(&MAGIC);
    h.0.update(revision().as_bytes());
    let Config {
        fps,
        gravity,
        air_density,
        wind,
        substeps,
        damping,
        self_collision,
        exterior_contact,
        ties,
        disabled_collisions,
        timeout: _,
        cancel: _,
    } = config;
    h.len(ties.len());
    for t in ties {
        h.words([
            t.garment_a,
            t.vertex_a,
            t.garment_b,
            t.vertex_b[0],
            t.vertex_b[1],
        ]);
        h.floats(&[t.t, t.rest_length, t.stiffness]);
    }
    h.indices(disabled_collisions);
    h.floats(gravity.iter().chain(&wind.velocity));
    h.floats([
        fps,
        air_density,
        damping,
        &wind.gust,
        &wind.turbulence,
        &wind.eddy,
    ]);
    h.words([
        wind.seed,
        substeps.is_some() as u32,
        substeps.unwrap_or(0),
        *self_collision as u32,
        *exterior_contact as u32,
        settle,
    ]);
    h.len(garments.len());
    garments.iter().for_each(|g| h.garment(g));
    h.len(bodies.len());
    for b in bodies {
        h.indices(&b.triangles);
        h.floats(&[b.friction, b.gap]);
    }
    h
}

impl Shot {
    /// Last film frame that can be asked for.
    pub fn last_frame(&self) -> u32 {
        self.cloth
            .first()
            .map_or(0, |t| t.0.len().saturating_sub(1) as u32)
    }

    fn validate(&self) -> Result<()> {
        self.config.validate_with(&self.garments, &self.bodies)?;
        if self.cloth.len() != self.garments.len() || self.body.len() != self.bodies.len() {
            return Err("every garment and body needs its poses".into());
        }
        let frames = self.last_frame() as usize + 1;
        let sizes = self.garments.iter().map(|g| (&g.name, g.positions.len()));
        let sizes = sizes.chain(self.bodies.iter().map(|b| (&b.name, b.positions.len())));
        for ((name, len), track) in sizes.zip(self.cloth.iter().chain(&self.body)) {
            if track.0.len() != frames || track.0.iter().any(|p| p.points.len() != len) {
                return Err(format!("'{name}' does not match its poses"));
            }
        }
        self.bodies.iter().try_for_each(Body::validate)
    }

    fn key(&self) -> [u8; 32] {
        let mut h = inputs(&self.config, &self.garments, &self.bodies, self.settle);
        self.cloth.iter().chain(&self.body).for_each(|t| h.track(t));
        *h.0.finalize().as_bytes()
    }

    fn poses(tracks: &[Track], frame: usize) -> Vec<Point> {
        let mut out = vec![];
        tracks.iter().for_each(|t| t.append(frame, &mut out));
        out
    }
}

impl Session {
    /// Checks the whole shot. Needs no GPU: that starts with the first unsolved frame.
    /// `cache` gets a folder named by the key, `None` keeps the frames in memory.
    pub fn new(shot: Shot, cache: Option<&Path>) -> Result<Self> {
        shot.validate()?;
        let joined = Assembly::new(&shot.garments)?;
        let key = shot.key();
        Ok(Self {
            vertices: joined.positions.len(),
            report: Report {
                vertices: joined.positions.len() as u32,
                triangles: joined.triangles.len() as u32,
                ..Default::default()
            },
            store: cache.map(|dir| dir.join(hex(&key[..8]))),
            shot,
            key,
            sim: None,
            kept: BTreeMap::new(),
        })
    }

    pub fn key(&self) -> &[u8; 32] {
        &self.key
    }

    pub fn shot(&self) -> &Shot {
        &self.shot
    }

    /// Folder that holds the frames of this shot.
    pub fn store(&self) -> Option<&Path> {
        self.store.as_deref()
    }

    /// GPU of the live simulation, if one was needed so far.
    pub fn adapter(&self) -> Option<String> {
        self.sim.as_ref().map(Simulation::adapter)
    }

    pub fn report(&self) -> Report {
        self.report
    }

    /// Replaces the GPU read-back timeout for subsequent solves.
    pub fn set_timeout(&mut self, timeout: Option<std::time::Duration>) {
        self.shot.config.timeout = timeout;
        if let Some(sim) = &mut self.sim {
            sim.set_timeout(timeout);
        }
    }

    /// Replaces the cooperative cancellation flag for subsequent solves.
    pub fn set_cancel(&mut self, cancel: Option<Arc<std::sync::atomic::AtomicBool>>) {
        self.shot.config.cancel = cancel.clone();
        if let Some(sim) = &mut self.sim {
            sim.set_cancel(cancel);
        }
    }

    /// World positions of all garments, one after the other, at a film frame.
    pub fn frame(&mut self, frame: u32) -> Result<Arc<Vec<Point>>> {
        let last = self.shot.last_frame();
        if frame > last {
            return Err(format!("cloth frame {frame} is after the last one, {last}"));
        }
        let points = match self.known(frame)? {
            Some(points) => points,
            None => self.solve(frame)?,
        };
        self.report.frame = frame;
        Ok(points)
    }

    fn known(&mut self, frame: u32) -> Result<Option<Arc<Vec<Point>>>> {
        if let Some(points) = self.kept.get(&frame) {
            return Ok(Some(points.clone()));
        }
        let Some(dir) = &self.store else {
            return Ok(None);
        };
        match read(dir, &self.key, frame, self.vertices) {
            Ok(None) => Ok(None),
            Ok(Some(points)) => {
                self.report.loaded += 1;
                Ok(Some(self.keep(frame, points)))
            }
            // Solved again and replaced; the count says that it happened.
            Err(Fault::Damaged) => {
                self.report.damaged += 1;
                Ok(None)
            }
            Err(Fault::Io(e)) => Err(format!("{}: {e}", path(dir, frame).display())),
        }
    }

    fn keep(&mut self, frame: u32, points: Vec<Point>) -> Arc<Vec<Point>> {
        let points = Arc::new(points);
        self.kept.insert(frame, points.clone());
        if self.store.is_some() {
            // Motion blur asks for the frames next to the one it renders.
            self.kept.retain(|k, _| k.abs_diff(frame) <= 2);
        }
        points
    }

    fn solve(&mut self, frame: u32) -> Result<Arc<Vec<Point>>> {
        let settle = self.shot.settle;
        let target = settle
            .checked_add(frame)
            .ok_or("too many frames to settle")?;
        let mut sim = match self.sim.take() {
            Some(sim) if sim.frame() <= target => sim,
            _ => Simulation::new(
                self.shot.config.clone(),
                &self.shot.garments,
                &self.shot.bodies,
            )?,
        };
        let mut points = None;
        let outcome: Result<()> = (|| {
            if sim.frame() == 0 && settle == 0 {
                let start = Shot::poses(&self.shot.cloth, 0);
                points = Some(self.record(0, start)?);
            }
            while sim.frame() < target {
                let film = (sim.frame() + 1).saturating_sub(settle);
                let begun = std::time::Instant::now();
                let solved = sim.advance(&Frame {
                    targets: &Shot::poses(&self.shot.cloth, film as usize),
                    bodies: &Shot::poses(&self.shot.body, film as usize),
                    wind: None,
                })?;
                self.report.solve_ms = begun.elapsed().as_secs_f32() * 1e3;
                self.report.solved += 1;
                if sim.frame() >= settle {
                    points = Some(self.record(sim.frame() - settle, solved)?);
                }
            }
            Ok(())
        })();
        // Keep the simulation at its last good frame even after a single-frame
        // error or cancellation (`Simulation::advance` rolls back on error).
        self.sim = Some(sim);
        outcome?;
        // A frame may have been damaged on disk right where the simulation stands.
        match points {
            Some(points) => Ok(points),
            None => {
                self.sim = None;
                self.solve(frame)
            }
        }
    }

    fn record(&mut self, frame: u32, points: Vec<Point>) -> Result<Arc<Vec<Point>>> {
        if let Some(dir) = &self.store {
            write(dir, &self.key, frame, &points)
                .map_err(|e| format!("{}: {e}", path(dir, frame).display()))?;
        }
        Ok(self.keep(frame, points))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn path(dir: &Path, frame: u32) -> PathBuf {
    dir.join(format!("cloth_{frame:06}.bcloth"))
}

enum Fault {
    /// Truncated, altered or from another shot.
    Damaged,
    Io(std::io::Error),
}

fn read(
    dir: &Path,
    key: &[u8; 32],
    frame: u32,
    vertices: usize,
) -> std::result::Result<Option<Vec<Point>>, Fault> {
    let bytes = match fs::read(path(dir, frame)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Fault::Io(e)),
    };
    let body = HEADER + vertices * size_of::<Point>();
    if bytes.len() != body + CHECKSUM
        || bytes[..HEADER] != header(key, frame, vertices)
        || bytes[body..] != blake3::hash(&bytes[..body]).as_bytes()[..]
    {
        return Err(Fault::Damaged);
    }
    let words = bytes[HEADER..body].as_chunks::<4>().0;
    let points = words.as_chunks::<3>().0.iter();
    Ok(Some(points.map(|p| p.map(f32::from_le_bytes)).collect()))
}

fn header(key: &[u8; 32], frame: u32, vertices: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER);
    out.extend(MAGIC);
    out.extend(key);
    out.extend(frame.to_le_bytes());
    out.extend((vertices as u32).to_le_bytes());
    out
}

fn write(dir: &Path, key: &[u8; 32], frame: u32, points: &[Point]) -> std::io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(dir)?;
    let mut bytes = header(key, frame, points.len());
    bytes.reserve(size_of_val(points) + CHECKSUM);
    bytes.extend(points.iter().flatten().flat_map(|v| v.to_le_bytes()));
    let sum = blake3::hash(&bytes);
    bytes.extend(sum.as_bytes());
    let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
    let temp = dir.join(format!(
        ".cloth_{frame:06}_{}_{serial}.tmp",
        std::process::id()
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    // No fsync: the checksum catches a frame that a power cut left half written.
    let written = file.write_all(&bytes);
    drop(file);
    let done = written.and_then(|()| fs::rename(&temp, path(dir, frame)));
    if done.is_err() {
        fs::remove_file(&temp).ok();
    }
    done
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::*;

    fn shot(frames: usize) -> Shot {
        let (points, faces) = sheet(6, 6, [0.4, 0.4], 0.);
        let mut cloth = Track::default();
        let mut body = Track::default();
        for f in 0..frames {
            let lift = Vec3::new(0.05 * f as f32, 0., 1.);
            cloth
                .push(Mat4::from_translation(lift), points.clone())
                .unwrap();
            let floor = Mat4::from_scale(Vec3::splat(4.));
            body.push(floor, points.clone()).unwrap();
        }
        let mut g = Garment::new("sheet", cloth.world(0), faces.clone(), cotton());
        g.pins = vec![0.; points.len()];
        g.pins[0] = 1.;
        Shot {
            config: Config {
                substeps: Some(8),
                ..Default::default()
            },
            garments: vec![g],
            bodies: vec![Body {
                name: "floor".into(),
                positions: body.world(0),
                triangles: faces,
                friction: 1.,
                gap: 0.001,
            }],
            cloth: vec![cloth],
            body: vec![body],
            settle: 0,
        }
    }

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ba-cloth-{name}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        dir
    }

    #[test]
    fn a_frame_survives_the_disk_and_damage_is_noticed() {
        let dir = folder("frame");
        let (key, points) = ([7u8; 32], vec![[1., -0., f32::MIN_POSITIVE], [2.5, 3., 4.]]);
        assert!(matches!(read(&dir, &key, 3, 2), Ok(None)));
        write(&dir, &key, 3, &points).unwrap();
        let Ok(Some(back)) = read(&dir, &key, 3, 2) else {
            panic!("the frame is gone");
        };
        assert_eq!(back[0][1].to_bits(), points[0][1].to_bits());
        assert_eq!(back, points);
        assert!(matches!(read(&dir, &[8; 32], 3, 2), Err(Fault::Damaged)));
        assert!(matches!(read(&dir, &key, 3, 3), Err(Fault::Damaged)));
        let good = fs::read(path(&dir, 3)).unwrap();
        for at in 0..good.len() {
            let mut bad = good.clone();
            bad[at] ^= 4;
            fs::write(path(&dir, 3), &bad).unwrap();
            assert!(
                matches!(read(&dir, &key, 3, 2), Err(Fault::Damaged)),
                "{at}"
            );
            fs::write(path(&dir, 3), &good[..at]).unwrap();
            assert!(
                matches!(read(&dir, &key, 3, 2), Err(Fault::Damaged)),
                "{at}"
            );
        }
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "a temporary stayed");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn static_settle_tracks_support_targets_and_precision() {
        let mut s = shot(2);
        let original = s.bodies[0].positions[0][0];
        let key = |s: &Shot, targets: &[Point], tolerance| {
            settle_key(&s.config, &s.garments, &s.bodies, targets, 10, tolerance)
        };
        let targets = s.garments[0].positions.clone();
        let base = key(&s, &targets, 0.001);
        assert_ne!(base, key(&s, &targets, 0.0001));
        assert_ne!(base, key(&s, &[], 0.001));
        s.bodies[0].positions[0][0] += 0.1;
        assert_ne!(base, key(&s, &targets, 0.001));
        s.bodies[0].positions[0][0] = original;
        assert_eq!(base, key(&s, &targets, 0.001));
        s.config.exterior_contact = true;
        assert_ne!(base, key(&s, &targets, 0.001));
    }

    #[test]
    fn every_input_changes_the_key() {
        let base = shot(3);
        let key = base.key();
        assert_eq!(shot(3).key(), key);
        let edits: Vec<fn(&mut Shot)> = vec![
            |s| s.config.fps = 25.,
            |s| s.config.wind.gust = 0.5,
            |s| s.config.substeps = None,
            |s| s.config.self_collision = false,
            |s| s.settle = 1,
            |s| s.garments[0].materials[0].bend[2] *= 2.,
            |s| s.garments[0].materials[0].lift = 0.,
            |s| s.garments[0].pins[1] = 0.5,
            |s| s.garments[0].layer = 1,
            |s| s.garments[0].folds = RestFold::Flat,
            |s| s.garments[0].stiffness = vec![1.; 49],
            |s| s.garments[0].elastic = vec![[1., 1.]; 49],
            |s| s.garments[0].seams = vec![],
            |s| s.bodies[0].gap = 0.002,
            |s| s.body[0].0[2].matrix.w_axis.z = 0.1,
            |s| Arc::make_mut(&mut s.cloth[0].0[2].points)[4][1] = 0.3,
        ];
        let mut seen = vec![key];
        for (i, edit) in edits.into_iter().enumerate() {
            let mut other = base.clone();
            edit(&mut other);
            let other = other.key();
            // The empty seam list is the one edit that changes nothing.
            assert_eq!(seen.contains(&other), i == 12, "edit {i}");
            seen.push(other);
        }
    }

    #[test]
    fn a_shot_is_refused_before_any_gpu_work() {
        let mut s = shot(2);
        s.bodies[0].gap = -1.;
        assert!(Session::new(s, None).is_err());
        let mut s = shot(2);
        s.garments[0].triangles.push([0, 1, 1]);
        assert!(Session::new(s, None).is_err());
        let mut s = shot(2);
        s.cloth[0].0.pop();
        assert!(Session::new(s, None).is_err());
        let mut track = Track::default();
        track.push(Mat4::IDENTITY, vec![[0.; 3]; 3]).unwrap();
        assert!(track.push(Mat4::IDENTITY, vec![[0.; 3]; 4]).is_err());
        assert!(track.push(Mat4::ZERO, vec![[0.; 3]; 3]).is_err());
        let mut session = Session::new(shot(2), None).unwrap();
        assert!(session.frame(2).unwrap_err().contains("after the last"));
    }

    #[test]
    fn frames_are_solved_once_in_any_order_and_again_when_damaged() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let dir = folder("session");
        let mut straight = Session::new(shot(7), None).unwrap();
        let want: Vec<_> = (0..7).map(|f| straight.frame(f).unwrap()).collect();
        assert_eq!(straight.report().solved, 6);
        assert_eq!(straight.frame(2).unwrap(), want[2]);
        assert_eq!(straight.report().solved, 6, "a frame was solved twice");

        let mut stored = Session::new(shot(7), Some(&dir)).unwrap();
        assert_eq!(stored.frame(4).unwrap(), want[4]);
        assert_eq!(stored.frame(0).unwrap(), want[0]);
        assert_eq!(stored.frame(1).unwrap(), want[1]);
        assert_eq!(stored.frame(5).unwrap(), want[5]);
        let report = stored.report();
        assert_eq!((report.solved, report.loaded, report.frame), (5, 2, 5));

        // Another process finds the frames, notices the bad one and heals it.
        let folder = stored.store().unwrap().to_owned();
        let bytes = fs::read(path(&folder, 3)).unwrap();
        fs::write(path(&folder, 3), &bytes[..bytes.len() - 9]).unwrap();
        let mut again = Session::new(shot(7), Some(&dir)).unwrap();
        assert_eq!(again.frame(5).unwrap(), want[5]);
        assert_eq!(again.report().solved, 0);
        assert_eq!(again.frame(3).unwrap(), want[3]);
        let report = again.report();
        assert_eq!((report.solved, report.damaged), (3, 1));
        assert_eq!(fs::read(path(&folder, 3)).unwrap(), bytes);

        // Damage at the very frame the live simulation stands on.
        fs::write(path(&folder, 5), b"").unwrap();
        stored.kept.clear();
        assert_eq!(stored.frame(5).unwrap(), want[5]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn settling_holds_the_first_pose() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let mut s = shot(3);
        s.settle = 4;
        let mut session = Session::new(s, None).unwrap();
        let first = session.frame(0).unwrap();
        assert_eq!(session.report().solved, 4);
        assert_eq!(first[0], session.shot().cloth[0].world(0)[0]);
        assert!(first[48][2] < 1. - 0.05, "the cloth did not settle");
        assert!((session.frame(1).unwrap()[0][0] - first[0][0] - 0.05).abs() < 1e-6);
    }
}
