//! Blender point caches written from solved frames.
//!
//! A bake leaves each simulated object with a baked disk cache on its simulation modifier: one
//! uncompressed `.bphys` file per frame in `blendcache_<document name>` next to the document,
//! holding world-space positions and per-frame velocities (cloth also stores its goal
//! positions). The cache is marked external so its folder and file name are explicit:
//! `<name>_<frame:06>_<index:02>.bphys`. The engine plays a cache back only when the
//! simulation modifier renders and is the first modifier that does, so the bake switches the
//! modifiers before it off and the simulation modifier on. The scene's bake record lists the
//! visibility those modifiers had and the names of the files.
//!
//! The folder changes all at once: new frames are written under temporary names and take
//! their places only when every frame is written, the files they replace wait beside them
//! until the document is edited, and a failure puts everything back.

use super::super::{
    Host, NativeContext,
    registry::{self, BakeRecord, Disabled},
    scene, state,
};
use super::sim::{self, Family, Result, Subject, failed};
use ba_data_abi::blend::{Value, mesh::cache::PointCacheKind};
use ba_cloth_gpu::Point;
use ba_core::dom::{FieldEdits, Handle, NativeEngine};
use std::path::{Component, Path, PathBuf};

const BAKED: i64 = 1 << 0;
const OUTDATED: i64 = 1 << 1;
const SIMULATION_VALID: i64 = 1 << 2;
const BAKING: i64 = 1 << 3;
const DISK_CACHE: i64 = 1 << 6;
const FRAMES_SKIPPED: i64 = 1 << 8;
const EXTERNAL: i64 = 1 << 9;
const READ_INFO: i64 = 1 << 10;
const INFO_DIRTY: i64 = 1 << 14;
const REDO_NEEDED: i64 = 1 << 15;

/// `.bphys` data channels: location, velocity and the cloth goal position.
const LOCATION: u32 = 1 << 1;
const VELOCITY: u32 = 1 << 2;
const GOAL: u32 = 1 << 4;

/// The point cache of a simulation modifier, when the document has one for it.
pub(crate) fn find<'a>(
    engine: &'a NativeEngine,
    family: Family,
    object: Handle,
    modifier: Handle,
) -> Result<Option<Value<'a>>> {
    Ok(match family.cache {
        PointCacheKind::Cloth => {
            let modifier = sim::value(engine, modifier, "reading a cloth modifier")?;
            modifier
                .follow("point_cache")
                .or_else(|| modifier.list("ptcaches").next())
        }
        PointCacheKind::SoftBody => {
            let Some(soft) = sim::value(engine, object, "reading an object")?.follow("soft") else {
                return Ok(None);
            };
            soft.follow("shared")
                .and_then(|shared| {
                    shared
                        .follow("pointcache")
                        .or_else(|| shared.list("ptcaches").next())
                })
                .or_else(|| soft.follow("pointcache"))
                .or_else(|| soft.list("ptcaches").next())
        }
        PointCacheKind::Particles => {
            let modifier = sim::value(engine, modifier, "reading a particle system modifier")?;
            modifier.follow("psys").and_then(|psys| {
                psys.follow("pointcache")
                    .or_else(|| psys.list("ptcaches").next())
            })
        }
    })
}

pub(crate) fn is_baked(cache: Value<'_>) -> bool {
    cache.int("flag") & BAKED != 0
}

fn cache_of<'a>(engine: &'a NativeEngine, family: Family, subject: &Subject) -> Result<Value<'a>> {
    let object = scene::object(engine, &subject.name)?;
    let modifier = sim::modifier(engine, &subject.name, subject.modifier())?;
    find(engine, family, object, modifier)?.ok_or_else(|| {
        failed(format!(
            "{}: the {} modifier has no point cache",
            subject.name, family.kind
        ))
    })
}

/// Where a document's point caches live.
#[derive(Clone, Debug)]
pub(crate) struct Folder {
    /// The document's directory.
    dir: PathBuf,
    /// `blendcache_<document name>`.
    name: String,
}

impl Folder {
    /// The cache folder of the engine's document, which must have been saved.
    pub(crate) fn beside(engine: &NativeEngine) -> Result<Self> {
        let path = PathBuf::from(engine.file_path());
        let stem = path.file_stem().and_then(|stem| stem.to_str());
        let Some(stem) = stem.filter(|stem| !stem.is_empty()) else {
            return Err(state(
                "The document has no file path, so its point caches have no folder",
                "Save the document first; point caches are written next to the .blend.",
            ));
        };
        Ok(Self {
            dir: path.parent().map(Path::to_path_buf).unwrap_or_default(),
            name: format!("blendcache_{stem}"),
        })
    }

    /// The folder as the point cache stores it, relative to the document.
    pub(crate) fn relative(&self) -> String {
        format!("//{}", self.name)
    }

    /// The folder's path, before the host resolved it.
    pub(crate) fn path(&self) -> PathBuf {
        self.dir.join(&self.name)
    }
}

/// The cache's file name stem: the object's name in hex, as Blender names a disk cache, or a
/// digest of it when the hex form would not fit the 64-byte field.
fn cache_name(object: &str, family: Family) -> String {
    let hex = hex_name(object);
    let base = if hex.len() <= 40 {
        hex
    } else {
        blake3::hash(object.as_bytes()).to_hex()[..32].to_owned()
    };
    format!("{base}_{}", family.ty)
}

fn hex_name(name: &str) -> String {
    name.bytes().map(|byte| format!("{byte:02X}")).collect()
}

fn frame_name(stem: &str, frame: i64, index: i64) -> String {
    format!("{stem}_{frame:06}_{index:02}.bphys")
}

/// Whether `name` can be a frame file of a cache folder: one path component that ends in
/// `.bphys`. A bake record is document data, so nothing else in it names a file.
pub(crate) fn frame_file(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(
        (parts.next(), parts.next()),
        (Some(Component::Normal(part)), None) if part == name
    ) && !name.contains(['/', '\\'])
        && name.ends_with(".bphys")
}

/// One `.bphys` frame: the header, then location, velocity and (cloth) goal of every point.
/// Velocities are in units per frame, the difference to the previous frame's positions.
pub(crate) fn encode(
    kind: PointCacheKind,
    positions: &[Point],
    previous: Option<&[Point]>,
    goals: Option<&[Point]>,
) -> Vec<u8> {
    let channels = LOCATION | VELOCITY | if goals.is_some() { GOAL } else { 0 };
    let stride = if goals.is_some() { 36 } else { 24 };
    let mut bytes = Vec::with_capacity(20 + positions.len() * stride);
    bytes.extend_from_slice(b"BPHYSICS");
    bytes.extend_from_slice(&(kind as u32).to_le_bytes());
    bytes.extend_from_slice(&(positions.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    for (index, point) in positions.iter().enumerate() {
        let before = previous.map_or(*point, |previous| previous[index]);
        let velocity = [
            point[0] - before[0],
            point[1] - before[1],
            point[2] - before[2],
        ];
        bytes.extend_from_slice(bytemuck::cast_slice(point));
        bytes.extend_from_slice(bytemuck::cast_slice(&velocity));
        if let Some(goals) = goals {
            bytes.extend_from_slice(bytemuck::cast_slice(&goals[index]));
        }
    }
    bytes
}

/// What a bake stores in a `PointCache`.
struct Stamp<'a> {
    name: &'a str,
    /// The cache folder, relative to the document.
    path: &'a str,
    frame_start: i64,
    frame_end: i64,
    points: usize,
}

/// Queue the edits that turn `cache` into a baked external disk cache. Frames embedded in
/// the document are dropped: the files replace them.
fn stamp(patches: &mut FieldEdits, owner: &str, cache: Value<'_>, stamp: &Stamp<'_>) -> Result<()> {
    let field = |name: &str| {
        cache.field(name).ok_or_else(|| {
            failed(format!(
                "{owner}: the point cache has no '{name}' field, so it cannot be marked baked"
            ))
        })
    };
    let flag = (cache.int("flag") | BAKED | SIMULATION_VALID | DISK_CACHE | EXTERNAL | INFO_DIRTY)
        & !(OUTDATED | BAKING | FRAMES_SKIPPED | READ_INFO | REDO_NEEDED);
    patches.int(field("flag")?, flag)?;
    patches.int(field("startframe")?, stamp.frame_start)?;
    patches.int(field("endframe")?, stamp.frame_end)?;
    patches.int(field("step")?, 1)?;
    patches.int(field("simframe")?, stamp.frame_end)?;
    patches.int(field("last_exact")?, stamp.frame_end)?;
    patches.int(field("totpoint")?, stamp.points as i64)?;
    patches.int(field("index")?, cache.int("index").max(0))?;
    patches.text(field("name")?, stamp.name)?;
    patches.text(field("path")?, stamp.path)?;
    patches.detach(field("mem_cache")?)?;

    Ok(())
}

/// Check that every subject has a point cache that can take a bake of `frames` frames from
/// `frame_start`, so that nothing is solved or written for a bake that cannot be recorded.
pub(crate) fn check(
    engine: &NativeEngine,
    family: Family,
    folder: &Folder,
    subjects: &[Subject],
    frame_start: i32,
    frames: usize,
) -> Result<()> {
    let mut patches = engine.field_edits();
    for subject in subjects {
        let cache = cache_of(engine, family, subject)?;
        let object = scene::object(engine, &subject.name)?;
        stamp(
            &mut patches,
            &subject.name,
            cache,
            &Stamp {
                name: &cache_name(&subject.name, family),
                path: &folder.relative(),
                frame_start: i64::from(frame_start),
                frame_end: i64::from(frame_start) + frames as i64 - 1,
                points: sim::cage_vertices(engine, object)?,
            },
        )?;
    }
    Ok(())
}

/// The solved frames of one simulated object.
pub(crate) struct Take<'a> {
    pub subject: &'a Subject,
    /// World positions, one entry per frame.
    pub positions: &'a [Vec<Point>],
    /// The simulation's input positions per frame, in world space; empty for a family whose
    /// cache has no goal channel.
    pub goals: &'a [Vec<Point>],
}

fn io(action: &str, path: &Path, error: std::io::Error) -> ba_core::engine_abi::CommandError {
    state(
        format!("{action} {}: {error}", path.display()),
        "Check that the folder next to the document can be written.",
    )
}

/// The file changes of one publication. Until it is settled as published, every change can
/// be taken back.
#[derive(Default)]
pub(crate) struct Swap {
    /// The cache folder, when this publication created it.
    folder: Option<PathBuf>,
    /// Paths the host was told about and has to hear the end of.
    announced: Vec<PathBuf>,
    /// New frames under temporary names, with the names they take.
    staged: Vec<(PathBuf, PathBuf)>,
    /// New frames in their places.
    installed: Vec<PathBuf>,
    /// Files moved out of the way: their own path and where they wait.
    parked: Vec<(PathBuf, PathBuf)>,
}

impl Swap {
    fn announce(&mut self, host: &mut dyn Host, path: &Path) -> Result<()> {
        host.before_write(path)?;
        self.announced.push(path.to_owned());
        Ok(())
    }

    /// A new, empty file beside `path` with a name no cache uses.
    fn spare(path: &Path) -> std::io::Result<PathBuf> {
        tempfile::Builder::new()
            .prefix(".ba-bake-")
            .tempfile_in(path.parent().unwrap_or(Path::new(".")))?
            .into_temp_path()
            .keep()
            .map_err(|error| error.error)
    }

    /// Write `bytes` under a temporary name beside `target`.
    fn stage(&mut self, target: &Path, bytes: &[u8]) -> Result<()> {
        let staged = Self::spare(target).map_err(|error| io("Writing", target, error))?;
        self.staged.push((staged.clone(), target.to_owned()));
        std::fs::write(&staged, bytes).map_err(|error| io("Writing", target, error))
    }

    /// Move `path` out of the way.
    fn park(&mut self, path: &Path) -> Result<()> {
        let waiting = Self::spare(path).map_err(|error| io("Replacing", path, error))?;
        match std::fs::rename(path, &waiting) {
            Ok(()) => {
                self.parked.push((path.to_owned(), waiting));
                Ok(())
            }
            Err(error) => {
                let _ = std::fs::remove_file(&waiting);
                Err(io("Replacing", path, error))
            }
        }
    }

    /// Give every staged frame its name, parking the file that has it now.
    fn install(&mut self) -> Result<()> {
        for position in 0..self.staged.len() {
            let (staged, target) = self.staged[position].clone();
            if std::fs::symlink_metadata(&target).is_ok() {
                self.park(&target)?;
            }
            std::fs::rename(&staged, &target).map_err(|error| io("Writing", &target, error))?;
            self.installed.push(target);
        }
        self.staged.clear();
        Ok(())
    }

    /// End the publication: drop the parked files when it succeeded, otherwise remove the
    /// new frames and put the parked files back. The host hears the end of every path.
    pub(crate) fn settle(self, host: &mut dyn Host, published: bool) {
        if published {
            for (_, waiting) in &self.parked {
                let _ = std::fs::remove_file(waiting);
            }
        } else {
            for path in &self.installed {
                let _ = std::fs::remove_file(path);
            }
            for (path, waiting) in self.parked.iter().rev() {
                let _ = std::fs::rename(waiting, path);
            }
        }
        for (staged, _) in &self.staged {
            let _ = std::fs::remove_file(staged);
        }
        if !published && let Some(folder) = &self.folder {
            let _ = std::fs::remove_dir(folder);
        }
        for path in &self.announced {
            host.after_write(path);
        }
    }
}

/// Write every take's frames from `frame_start` on and make the document play them back.
/// When anything fails the cache folder is as it was before the call; the caller's
/// dispatcher restores the document.
pub(crate) fn publish(
    ctx: &mut NativeContext<'_>,
    family: Family,
    folder: &Folder,
    takes: &[Take<'_>],
    frame_start: i32,
    batch: &mut Vec<Swap>,
) -> Result<()> {
    let mut swap = Swap::default();
    let outcome = replace(ctx, family, folder, takes, frame_start, &mut swap);
    if outcome.is_ok() {
        batch.push(swap);
    } else {
        swap.settle(ctx.host, false);
    }
    outcome
}

fn replace(
    ctx: &mut NativeContext<'_>,
    family: Family,
    folder: &Folder,
    takes: &[Take<'_>],
    frame_start: i32,
    swap: &mut Swap,
) -> Result<()> {
    let directory = ctx.host.resolve(&folder.path(), true)?;
    if directory.file_name() != Some(folder.name.as_ref())
        || std::fs::symlink_metadata(&directory).is_ok_and(|m| !m.is_dir())
    {
        return Err(failed("The cache folder must be beside the document"));
    }
    // Every frame gets its name and the host's consent before anything is written.
    let mut names = Vec::with_capacity(takes.len());
    let mut targets = Vec::with_capacity(takes.len());
    for take in takes {
        let index = cache_of(ctx.engine, family, take.subject)?
            .int("index")
            .max(0);
        let stem = cache_name(&take.subject.name, family);
        let frames: Vec<String> = (0..take.positions.len())
            .map(|position| frame_name(&stem, i64::from(frame_start) + position as i64, index))
            .collect();
        targets.push(
            frames
                .iter()
                .map(|name| {
                    let file = folder.path().join(name);
                    let path = ctx.host.resolve(&file, true)?;
                    if path != directory.join(name)
                        || std::fs::symlink_metadata(&path).is_ok_and(|m| !m.is_file())
                    {
                        return Err(failed("A cache frame must be a regular file"));
                    }
                    Ok(path)
                })
                .collect::<Result<Vec<_>>>()?,
        );
        names.push(frames);
    }
    if !directory.is_dir() {
        std::fs::create_dir_all(&directory).map_err(|error| io("Creating", &directory, error))?;
        swap.folder = Some(directory.clone());
    }
    for target in targets.iter().flatten() {
        swap.announce(ctx.host, target)?;
    }
    for (take, targets) in takes.iter().zip(&targets) {
        for (position, target) in targets.iter().enumerate() {
            let bytes = encode(
                family.cache,
                &take.positions[position],
                position
                    .checked_sub(1)
                    .map(|before| &take.positions[before][..]),
                take.goals.get(position).map(Vec::as_slice),
            );
            swap.stage(target, &bytes)?;
        }
    }
    swap.install()?;
    let stale = mark(ctx, family, folder, takes, frame_start, names, &directory)?;
    for name in stale {
        // A name the host refuses is not this bake's to delete.
        let Ok(path) = ctx.host.resolve(&folder.path().join(&name), true) else {
            continue;
        };
        if path == directory.join(&name)
            && std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_file())
            && !swap.installed.contains(&path)
        {
            swap.announce(ctx.host, &path)?;
            swap.park(&path)?;
        }
    }
    Ok(())
}

/// The frame files in `directory` that belong to `cache` as the document describes it now,
/// by Blender's naming: `<stem>_<frame>_<index>`, or `<stem>_<frame>` for an external cache
/// without an index. Only a disk cache that lives in `folder` has any, and a cache without
/// an index was never written there: a file that looks like its frame is another cache's.
fn frames_on_disk(cache: Value<'_>, owner: &str, folder: &Folder, directory: &Path) -> Vec<String> {
    let flag = cache.int("flag");
    if flag & (DISK_CACHE | EXTERNAL) == 0 {
        return Vec::new();
    }
    if flag & EXTERNAL != 0 && cache.string("path").trim_end_matches('/') != folder.relative() {
        return Vec::new();
    }
    let stem = match cache.string("name") {
        "" => hex_name(owner),
        name => name.to_owned(),
    };
    let (start, end) = (cache.int("startframe"), cache.int("endframe"));
    let index = cache.int("index");
    let belongs = |name: &str| {
        let Some(rest) = name
            .strip_suffix(".bphys")
            .and_then(|name| name.strip_prefix(stem.as_str()))
            .and_then(|name| name.strip_prefix('_'))
        else {
            return false;
        };
        let (frame, suffix) = match rest.split_once('_') {
            Some((frame, suffix)) => (frame, Some(suffix)),
            None => (rest, None),
        };
        let numbered = frame
            .parse::<i64>()
            .is_ok_and(|number| (start..=end).contains(&number) && format!("{number:06}") == frame);
        numbered
            && match suffix {
                Some(suffix) => index >= 0 && suffix == format!("{index:02}"),
                None => index < 0 && flag & EXTERNAL != 0,
            }
    };
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut found: Vec<String> = entries
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| frame_file(name) && belongs(name))
        .collect();
    found.sort();
    found
}

/// Point the document at the written files: switch off the modifiers before each simulation
/// and the simulation modifier on, record the bake and mark the caches baked. Returns the
/// names of the frame files in `directory` that the caches had before and no longer use.
fn mark(
    ctx: &mut NativeContext<'_>,
    family: Family,
    folder: &Folder,
    takes: &[Take<'_>],
    frame_start: i32,
    names: Vec<Vec<String>>,
    directory: &Path,
) -> Result<Vec<String>> {
    let mut stale: Vec<String> = Vec::new();
    for (take, files) in takes.iter().zip(&names) {
        let object = &take.subject.name;
        let earlier = registry::records(ctx.engine)
            .into_iter()
            .find(|record| record.kind == family.kind && &record.object == object);
        let cache = cache_of(ctx.engine, family, take.subject)?;
        for name in frames_on_disk(cache, object, folder, directory) {
            if !names.iter().flatten().any(|new| new == &name) && !stale.contains(&name) {
                stale.push(name);
            }
        }
        // A modifier an earlier bake changed keeps the visibility recorded then.
        let stack = &take.subject.stack[..=take.subject.index];
        let mut disabled: Vec<Disabled> = earlier
            .map(|record| record.disabled)
            .unwrap_or_default()
            .into_iter()
            .filter(|entry| {
                &entry.object == object && stack.iter().any(|slot| slot.name == entry.modifier)
            })
            .collect();
        for slot in take.subject.upstream() {
            if !slot.show_viewport && !slot.show_render {
                continue;
            }
            disabled.retain(|entry| entry.modifier != slot.name);
            disabled.push(Disabled {
                object: object.clone(),
                modifier: slot.name.clone(),
                show_viewport: slot.show_viewport,
                show_render: slot.show_render,
            });
            sim::set_visibility(ctx.engine, object, &slot.name, false, false)?;
        }
        let own = &take.subject.stack[take.subject.index];
        if !(own.show_viewport && own.show_render) {
            if !disabled.iter().any(|entry| entry.modifier == own.name) {
                disabled.push(Disabled {
                    object: object.clone(),
                    modifier: own.name.clone(),
                    show_viewport: own.show_viewport,
                    show_render: own.show_render,
                });
            }
            sim::set_visibility(ctx.engine, object, &own.name, true, true)?;
        }
        registry::record(
            ctx.engine,
            BakeRecord {
                kind: family.kind.into(),
                object: object.clone(),
                frame_start: i64::from(frame_start),
                frame_end: i64::from(frame_start) + take.positions.len() as i64 - 1,
                files: files.clone(),
                disabled,
            },
        )?;
    }
    let mut patches = ctx.engine.field_edits();
    for take in takes {
        let cache = cache_of(ctx.engine, family, take.subject)?;
        stamp(
            &mut patches,
            &take.subject.name,
            cache,
            &Stamp {
                name: &cache_name(&take.subject.name, family),
                path: &folder.relative(),
                frame_start: i64::from(frame_start),
                frame_end: i64::from(frame_start) + take.positions.len() as i64 - 1,
                points: take.positions.first().map_or(0, Vec::len),
            },
        )?;
    }
    // An identical range can carry different simulation data on disk. Re-evaluate
    // even when the cache metadata did not change.
    let revision = ctx.engine.snapshot().revision();
    ctx.engine.apply_fields(patches)?;
    if ctx.engine.snapshot().revision() == revision {
        ctx.engine.depsgraph_update()?;
    }
    Ok(stale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_data_abi::blend::mesh::cache::parse_bphys;

    #[test]
    fn frames_decode_to_the_positions_they_were_written_from() {
        let before = [[0., 0., 1.], [1., 0., 1.]];
        let points = [[0., 0.5, 0.75], [1., -2., 3.5]];
        let goals = [[9., 9., 9.], [8., 8., 8.]];
        let cloth = encode(PointCacheKind::Cloth, &points, Some(&before), Some(&goals));
        assert_eq!(cloth.len(), 20 + 2 * 36);
        assert_eq!(&cloth[..8], b"BPHYSICS");
        assert_eq!(cloth[8..20], [2, 0, 0, 0, 2, 0, 0, 0, 22, 0, 0, 0]);
        assert_eq!(parse_bphys(&cloth, PointCacheKind::Cloth).unwrap(), points);
        assert!(parse_bphys(&cloth, PointCacheKind::SoftBody).is_none());
        let velocity: [f32; 3] = bytemuck::pod_read_unaligned(&cloth[32..44]);
        assert_eq!(velocity, [0., 0.5, -0.25]);
        let goal: [f32; 3] = bytemuck::pod_read_unaligned(&cloth[80..92]);
        assert_eq!(goal, [8., 8., 8.]);

        let soft = encode(PointCacheKind::SoftBody, &points, None, None);
        assert_eq!(soft.len(), 20 + 2 * 24);
        assert_eq!(soft[8..20], [0, 0, 0, 0, 2, 0, 0, 0, 6, 0, 0, 0]);
        assert_eq!(
            parse_bphys(&soft, PointCacheKind::SoftBody).unwrap(),
            points
        );
        assert_eq!(soft[32..44], [0; 12]);
    }

    #[test]
    fn cache_names_are_hex_and_fit_the_name_field() {
        assert_eq!(cache_name("Cube", sim::CLOTH), "43756265_cloth");
        assert_eq!(cache_name("Cube", sim::SOFT_BODY), "43756265_softbody");
        let long = "x".repeat(63);
        let name = cache_name(&long, sim::SOFT_BODY);
        assert!(name.len() < 64 && name.ends_with("_softbody"), "{name}");
        assert_ne!(name, cache_name(&"y".repeat(63), sim::SOFT_BODY));
        assert_eq!(
            frame_name("43756265_cloth", 7, 0),
            "43756265_cloth_000007_00.bphys"
        );
        assert_eq!(frame_name("s", -3, 12), "s_-00003_12.bphys");
    }

    #[test]
    fn only_plain_bphys_names_are_frame_files() {
        for name in ["a_000001_00.bphys", "x.bphys", ".bphys"] {
            assert!(frame_file(name), "{name}");
        }
        for name in [
            "",
            "notes.txt",
            "a.bphys.bak",
            "/tmp/a.bphys",
            "../a.bphys",
            "sub/a.bphys",
            "sub\\a.bphys",
            "./a.bphys",
            "..",
        ] {
            assert!(!frame_file(name), "{name}");
        }
    }
}
