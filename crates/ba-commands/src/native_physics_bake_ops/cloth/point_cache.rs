//! Blender point caches written from solved frames.
//!
//! A bake leaves each simulated object with a baked disk cache on its simulation modifier: one
//! uncompressed `.bphys` file per frame in `blendcache_<document name>` next to the document,
//! holding world-space positions and per-frame velocities (cloth also stores its goal
//! positions). The cache is marked external so its folder and file name are explicit:
//! `<name>_<frame:06>_<index:02>.bphys`. The engine plays a cache back only when the
//! simulation modifier is the first one that runs, so the modifiers before it are switched
//! off and listed, with the files, in the scene's bake record.

use super::super::{
    NativeContext,
    registry::{self, BakeRecord, Disabled},
    scene,
    sdna::Patches,
    state,
};
use super::sim::{self, Family, Result, Subject, failed};
use ba_blend::{Value, mesh::cache::PointCacheKind};
use ba_cloth_gpu::Point;
use ba_core::dom::{Handle, NativeEngine};
use std::path::{Path, PathBuf};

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
}

/// The cache's file name stem: the object's name in hex, as Blender names a disk cache, or a
/// digest of it when the hex form would not fit the 64-byte field.
fn cache_name(object: &str, family: Family) -> String {
    let hex: String = object.bytes().map(|byte| format!("{byte:02X}")).collect();
    let base = if hex.len() <= 40 {
        hex
    } else {
        blake3::hash(object.as_bytes()).to_hex()[..32].to_owned()
    };
    format!("{base}_{}", family.ty)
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

/// The solved frames of one simulated object.
pub(crate) struct Take<'a> {
    pub subject: &'a Subject,
    /// World positions, one entry per frame.
    pub positions: &'a [Vec<Point>],
    /// The simulation's input positions per frame, in world space; empty for a family whose
    /// cache has no goal channel.
    pub goals: &'a [Vec<Point>],
}

/// Files this call created, so a failed publication can take them away again.
#[derive(Default)]
struct Created {
    files: Vec<PathBuf>,
    folder: Option<PathBuf>,
}

/// Write every take's frames from `frame_start` on and make the document play them back.
/// When anything fails the files and the folder this call created are removed; the caller's
/// dispatcher restores the document.
pub(crate) fn publish(
    ctx: &mut NativeContext<'_>,
    family: Family,
    folder: &Folder,
    takes: &[Take<'_>],
    frame_start: i32,
) -> Result<()> {
    let mut created = Created::default();
    let outcome = write(ctx, family, folder, takes, frame_start, &mut created)
        .and_then(|files| mark(ctx, family, folder, takes, frame_start, files));
    if outcome.is_err() {
        for file in &created.files {
            let _ = std::fs::remove_file(file);
        }
        if let Some(folder) = &created.folder {
            let _ = std::fs::remove_dir(folder);
        }
    }
    outcome
}

fn io(action: &str, path: &Path, error: std::io::Error) -> ba_protocol::CommandError {
    state(
        format!("{action} {}: {error}", path.display()),
        "Check that the folder next to the document can be written.",
    )
}

/// Write the cache files; returns each take's files as absolute paths.
fn write(
    ctx: &mut NativeContext<'_>,
    family: Family,
    folder: &Folder,
    takes: &[Take<'_>],
    frame_start: i32,
    created: &mut Created,
) -> Result<Vec<Vec<String>>> {
    let directory = ctx.host.resolve(&folder.dir.join(&folder.name), true)?;
    if !directory.is_dir() {
        std::fs::create_dir_all(&directory).map_err(|error| io("Creating", &directory, error))?;
        created.folder = Some(directory.clone());
    }
    let mut files = Vec::with_capacity(takes.len());
    for take in takes {
        let index = cache_of(ctx.engine, family, take.subject)?
            .int("index")
            .max(0);
        let name = cache_name(&take.subject.name, family);
        let mut paths = Vec::with_capacity(take.positions.len());
        for (position, points) in take.positions.iter().enumerate() {
            let frame = frame_start + position as i32;
            let path = ctx.host.resolve(
                &directory.join(format!("{name}_{frame:06}_{index:02}.bphys")),
                true,
            )?;
            let bytes = encode(
                family.cache,
                points,
                position
                    .checked_sub(1)
                    .map(|before| &take.positions[before][..]),
                take.goals.get(position).map(Vec::as_slice),
            );
            let existed = path.exists();
            ctx.host.before_write(&path)?;
            std::fs::write(&path, bytes).map_err(|error| io("Writing", &path, error))?;
            if !existed {
                created.files.push(path.clone());
            }
            ctx.host.after_write(&path);
            paths.push(path.to_string_lossy().into_owned());
        }
        files.push(paths);
    }
    Ok(files)
}

/// Point the document at the written files: switch off the modifiers before each simulation,
/// record the bake and mark the caches baked, then drop an earlier bake's frames that were
/// not replaced.
fn mark(
    ctx: &mut NativeContext<'_>,
    family: Family,
    folder: &Folder,
    takes: &[Take<'_>],
    frame_start: i32,
    files: Vec<Vec<String>>,
) -> Result<()> {
    let directory = ctx.host.resolve(&folder.dir.join(&folder.name), true)?;
    let mut stale = Vec::new();
    for (take, files) in takes.iter().zip(files) {
        let object = &take.subject.name;
        let earlier = registry::records(ctx.engine)
            .into_iter()
            .find(|record| record.kind == family.kind && &record.object == object);
        // Only this document's cache folder is cleaned: a copy of the document elsewhere
        // may still play the files its record lists.
        stale.extend(
            earlier
                .iter()
                .flat_map(|record| &record.files)
                .filter(|file| !files.contains(file))
                .map(PathBuf::from)
                .filter(|path| path.parent() == Some(directory.as_path())),
        );
        // A modifier an earlier bake switched off keeps the visibility recorded then.
        let mut disabled: Vec<Disabled> = earlier
            .map(|record| record.disabled)
            .unwrap_or_default()
            .into_iter()
            .filter(|entry| {
                &entry.object == object
                    && take
                        .subject
                        .upstream()
                        .iter()
                        .any(|slot| slot.name == entry.modifier)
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
        registry::record(
            ctx.engine,
            BakeRecord {
                kind: family.kind.into(),
                object: object.clone(),
                frame_start: i64::from(frame_start),
                frame_end: i64::from(frame_start) + take.positions.len() as i64 - 1,
                modifiers: Vec::new(),
                files,
                disabled,
            },
        )?;
    }
    let mut patches = Patches::new(ctx.engine);
    for take in takes {
        let cache = cache_of(ctx.engine, family, take.subject)?;
        let field = |name: &str| {
            cache
                .field(name)
                .ok_or_else(|| scene::internal(format!("PointCache has no '{name}' field")))
        };
        let end = i64::from(frame_start) + take.positions.len() as i64 - 1;
        let flag =
            (cache.int("flag") | BAKED | SIMULATION_VALID | DISK_CACHE | EXTERNAL | INFO_DIRTY)
                & !(OUTDATED | BAKING | FRAMES_SKIPPED | READ_INFO | REDO_NEEDED);
        patches.int(field("flag")?, flag)?;
        patches.int(field("startframe")?, i64::from(frame_start))?;
        patches.int(field("endframe")?, end)?;
        patches.int(field("step")?, 1)?;
        patches.int(field("simframe")?, end)?;
        patches.int(field("last_exact")?, end)?;
        patches.int(
            field("totpoint")?,
            take.positions.first().map_or(0, Vec::len) as i64,
        )?;
        patches.int(field("index")?, cache.int("index").max(0))?;
        patches.text(field("name")?, &cache_name(&take.subject.name, family))?;
        patches.text(field("path")?, &folder.relative())?;
    }
    patches.apply(ctx.engine, ctx.hooks)?;
    for path in stale.iter().filter(|path| path.is_file()) {
        ctx.host.before_write(path)?;
        std::fs::remove_file(path).map_err(|error| io("Removing", path, error))?;
        ctx.host.after_write(path);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::mesh::cache::parse_bphys;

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
    }
}
