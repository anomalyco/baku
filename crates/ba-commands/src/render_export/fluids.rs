//! Fluid tracks ride in the same immutable, chunk-verified farm input. The exact
//! blend is the prefix (Blender stops at ENDB). Only home resolves source paths.
//! The child materializes one requested sample at a time under its private scratch.
use super::policy::{self, ExportError};
use super::{ASSET_OUTSIDE_ROOT, LOCAL_ONLY, MAX_EXPORT_BYTES, MISSING_DATA, TOO_LARGE};

use anyhow::{Context, Result, ensure};
use ba_blend::scene::ObjectType;
use ba_core::dom::{
    Checkpoint, Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues,
    NativeEngine,
};
use ba_ffi::sim_persist::{
    self, BFLUID01_MAGIC, Liquid01BindSpec, PersistedContactTarget, SnowBindSpec,
    bfluid01_frame_name,
};
use ba_fluid_gpu::sequence::{Layer, MANIFEST, Sequence, Surface, droplet_axes};
use crate::farm_abi::sim_bundle::{
    self, ActorTrack, FluidLayer, FluidSample, FluidTrack, Liquid01Sample, Liquid01Track, SimIndex,
    SnowChunk, SnowSample, SnowTrack,
};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Write},
    ops::Range,
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"BAFLUID1";
const STAGING: &str = "fluid_staging_limit";
const MAX_INDEX: usize = 32 << 20;
type Span = Range<usize>;

#[derive(Serialize, Deserialize)]
struct Sample {
    number: u32,
    data: Option<Span>, // None only for a clipped VDB frame.
    scalars: Option<Span>,
}

#[derive(Serialize, Deserialize)]
struct Track {
    name: String,
    layer: Layer,
    index: Option<Span>,
    frames: BTreeMap<i32, Sample>,
}

#[derive(Serialize, Deserialize)]
struct Index {
    blend: usize,
    tracks: Vec<Track>,
}

pub struct Bundle {
    pub bytes: Mmap,
    index: Index,
    snow_chunks: Vec<SnowChunk>,
    snow_tracks: Vec<SnowTrack>,
    liquid01_tracks: Vec<Liquid01Track>,
    actor_tracks: Vec<ActorTrack>,
}

type CapturedActorFrames = BTreeMap<i32, Option<Vec<u8>>>;
type CapturedActors = Vec<(String, CapturedActorFrames)>;

struct SnowSource {
    index: u32,
    target_object: String,
    raw: String,
    fps: f32,
    show_powder_mesh: bool,
    mist_density: f32,
    mist_cell: f32,
    snow_material: String,
    flake_material: String,
    powder_material: String,
    contact_targets: Vec<PersistedContactTarget>,
}

struct Liquid01Source {
    index: u32,
    raw: String,
    fps: f32,
    body_material: String,
    spray_material: String,
    pool_material: String,
}

fn to_sim_layer(layer: Layer) -> FluidLayer {
    match layer {
        Layer::Liquid => FluidLayer::Liquid,
        Layer::Spray => FluidLayer::Spray,
        Layer::Wetting => FluidLayer::Wetting,
        Layer::ThinFilm => FluidLayer::ThinFilm,
        Layer::ShallowWater => FluidLayer::ShallowWater,
        Layer::Vdb => FluidLayer::Vdb,
    }
}

fn from_sim_layer(layer: FluidLayer) -> Layer {
    match layer {
        FluidLayer::Liquid => Layer::Liquid,
        FluidLayer::Spray => Layer::Spray,
        FluidLayer::Wetting => Layer::Wetting,
        FluidLayer::ThinFilm => Layer::ThinFilm,
        FluidLayer::ShallowWater => Layer::ShallowWater,
        FluidLayer::Vdb => Layer::Vdb,
    }
}

fn resolve_sim_path(raw: &str, base: &Path) -> Result<PathBuf> {
    let stripped = raw.strip_prefix("//").unwrap_or(raw);
    let path = crate::render_inputs::resolve_export_path(
        base.join(stripped).to_str().context(MISSING_DATA)?,
        base,
    )
    .context(MISSING_DATA)?;
    ensure!(path.is_absolute(), MISSING_DATA);
    Ok(path)
}

fn discover_sim_sources(
    engine: &NativeEngine,
) -> Result<(Vec<SnowSource>, Vec<Liquid01Source>), String> {
    let mut snow = Vec::new();
    let mut liquids = Vec::new();
    if let Some(persisted) =
        sim_persist::read_persisted_sim_sources(engine).map_err(|e| format!("{e:#}"))?
    {
        for s in persisted.snow {
            snow.push(SnowSource {
                index: s.index,
                target_object: String::new(),
                raw: s.cache_dir,
                fps: s.fps,
                show_powder_mesh: s.show_powder_mesh,
                mist_density: s.mist_density,
                mist_cell: s.mist_cell,
                snow_material: s.snow_material,
                flake_material: s.flake_material,
                powder_material: s.powder_material,
                contact_targets: s.contact_targets,
            });
        }
        for l in persisted.liquids {
            liquids.push(Liquid01Source {
                index: l.index,
                raw: l.cache_dir,
                fps: l.fps,
                body_material: l.body_material,
                spray_material: l.spray_material,
                pool_material: l.pool_material,
            });
        }
    }
    let scene = engine.active_scene().map_err(|e| e.to_string())?;
    let mut objects = engine
        .collection_items(scene, "objects")
        .map_err(|e| e.to_string())?;
    objects.reverse();
    let mut visited = BTreeSet::new();
    while let Some(handle) = objects.pop() {
        let Ok(ob) = engine.value(handle) else {
            continue;
        };
        let name = ob.id_name().to_owned();
        if !visited.insert(name.clone()) {
            continue;
        }
        if ob.int("transflag") & (1 << 8) != 0
            && let Ok(Some(group)) = engine.ptr(handle, "instance_collection")
            && let Ok(mut members) = engine.collection_items(group, "all_objects")
        {
            members.reverse();
            objects.extend(members);
        }
        if ObjectType::from_raw(ob.int("type") as i16).as_str() != "MESH" {
            continue;
        }
        let Some(raw) = prop(engine, handle, "baku_snow_path")
            .or_else(|| prop(engine, handle, "baku_snow_dir"))
        else {
            continue;
        };
        let data_linked = ob.follow("data").is_some_and(|d| d.ptr("id.lib") != 0);
        if ob.ptr("id.lib") != 0 || data_linked {
            return Err("linked snow proxy".into());
        }
        let idx = u32::try_from(snow.len()).map_err(|_| "snow proxy count overflow")?;
        snow.push(SnowSource {
            index: idx,
            target_object: name,
            raw,
            fps: 24.0,
            show_powder_mesh: false,
            mist_density: 0.0,
            mist_cell: 0.0,
            snow_material: String::new(),
            flake_material: String::new(),
            powder_material: String::new(),
            contact_targets: Vec::new(),
        });
    }
    Ok((snow, liquids))
}

/// Inspect a `.bsnow` file header and return its referenced `chunks/*.bchk`
/// hashes without reading full inline `BSNOW002` payloads into RAM.
fn inspect_bsnow_chunks(path: &Path) -> Result<Vec<[u8; 32]>> {
    let meta = fs::metadata(path)?;
    ensure!(meta.is_file() && meta.len() >= 16, MISSING_DATA);
    let mut file = policy::open_verified_file(path, meta.len()).map_err(anyhow::Error::new)?;
    let mut head = [0u8; 16];
    file.read_exact(&mut head)?;
    if head[..8] == ba_snow_gpu::cache::MAGIC_V2 {
        let flags = u32::from_le_bytes(head[12..16].try_into().unwrap());
        if flags & 1 == 0 {
            return Ok(Vec::new());
        }
        let mut rest = Vec::with_capacity(usize::try_from(meta.len()).context(TOO_LARGE)?);
        rest.extend_from_slice(&head);
        file.take(meta.len() - 16).read_to_end(&mut rest)?;
        return ba_snow_gpu::cache::referenced_chunks(&rest).map_err(anyhow::Error::new);
    }
    anyhow::bail!(MISSING_DATA);
}

fn snow_frame_path(resolved: &Path, frame: i32) -> Result<(PathBuf, PathBuf)> {
    let direct = resolved.extension().is_some_and(|e| e == "bsnow");
    if direct {
        let dir = resolved.parent().context(MISSING_DATA)?.to_owned();
        Ok((dir, numbered(resolved, frame)?))
    } else {
        let f = u32::try_from(frame)?;
        Ok((
            resolved.to_owned(),
            resolved.join(ba_snow_gpu::cache::frame_name(f)),
        ))
    }
}

struct Source {
    managed: bool,
    name: String,
    raw: String,
    layer: Layer,
    timing: Option<Timing>,
    frames: Option<Vec<i32>>,
}

impl Source {
    // Outside a deferred take its unkeyed, empty object is already correct.
    // Explicit frame maps retain their strict missing-exposure diagnostics.
    fn clipped(&self, sequence: &Sequence, frame: i32) -> bool {
        self.managed
            && self.frames.is_none()
            && !(sequence.frame_start as i32..=sequence.frame_end as i32).contains(&frame)
    }
    // One sample number per scene exposure, starting at scene frame one.
    // Map before consulting the cache's stride, both locally and when sealing.
    fn sample_frame(&self, frame: i32) -> Result<i32> {
        let Some(frames) = &self.frames else {
            return Ok(frame);
        };
        let index = usize::try_from(frame).ok().and_then(|n| n.checked_sub(1));
        index.and_then(|i| frames.get(i).copied()).with_context(|| {
            format!(
                "{}: scene frame {frame} outside baku_fluid_frames",
                self.name
            )
        })
    }
}

fn frame_map(raw: &str) -> Result<Vec<i32>, String> {
    let frames: Vec<i32> = serde_json::from_str(raw)
        .map_err(|_| "baku_fluid_frames must be a JSON array of positive frame numbers")?;
    if frames.is_empty() || frames.iter().any(|&n| n < 1) {
        return Err("baku_fluid_frames needs positive frame numbers".into());
    }
    Ok(frames)
}

struct Timing {
    duration: i64,
    start: i64,
    offset: i64,
    mode: String,
}

const CACHE_PATH_KEYS: [&str; 5] = [
    "baku_fluid_sequence_dir",
    "baku_fluid_path",
    "baku_fluid_bfluid_dir",
    "baku_fluid_dir",
    "baku_fluid_sequence_path",
];

fn prop(engine: &NativeEngine, id: Handle, key: &str) -> Option<String> {
    engine
        .idprop_get(id, key)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty())
}

fn external_path(engine: &NativeEngine, id: Handle) -> Option<String> {
    CACHE_PATH_KEYS.iter().find_map(|key| prop(engine, id, key))
}

fn is_managed(engine: &NativeEngine, id: Handle) -> bool {
    ["baku_fluid_managed", "baku_keyed_liquid"].iter().any(|key| {
        engine
            .idprop_get(id, key)
            .ok()
            .is_some_and(|v| v == serde_json::Value::Bool(true) || v.as_i64() == Some(1))
    })
}

fn object_is_pointcloud(engine: &NativeEngine, object: &str) -> bool {
    engine
        .find(Kind::Object, object)
        .ok()
        .and_then(|handle| engine.value(handle).ok())
        .is_some_and(|ob| ObjectType::from_raw(ob.int("type") as i16).as_str() == "POINTCLOUD")
}

fn proxy_layer(kind: &str, name: Option<&str>) -> Result<Layer, String> {
    let layer = match name {
        Some("foam" | "pointcloud") => Layer::Spray,
        Some(name) => serde_json::from_value(serde_json::Value::from(name))
            .map_err(|_| "unsupported Baku Fluid layer")?,
        None if kind == "POINTCLOUD" => Layer::Spray,
        None => Layer::Liquid,
    };
    match (kind, layer) {
        (_, Layer::Vdb) => Err("VDB requires a volume".into()),
        ("POINTCLOUD", Layer::Spray) | ("MESH", _) => Ok(layer),
        _ => Err("invalid fluid proxy".into()),
    }
}

fn sources(engine: &NativeEngine, volumes: bool) -> Result<Vec<Source>, String> {
    let mut result = Vec::new();
    let scene = engine.active_scene().map_err(|e| e.to_string())?;
    let mut objects = engine
        .collection_items(scene, "objects")
        .map_err(|e| e.to_string())?;
    objects.reverse();
    let mut visited = BTreeSet::new();
    let mut active_volumes = BTreeSet::new();
    while let Some(handle) = objects.pop() {
        let Ok(ob) = engine.value(handle) else {
            continue;
        };
        let name = ob.id_name().to_owned();
        if !visited.insert(name.clone()) {
            continue;
        }
        if ob.int("transflag") & (1 << 8) != 0
            && let Ok(Some(group)) = engine.ptr(handle, "instance_collection")
            && let Ok(mut members) = engine.collection_items(group, "all_objects")
        {
            members.reverse();
            objects.extend(members);
        }
        let kind = ObjectType::from_raw(ob.int("type") as i16).as_str();
        if volumes
            && kind == "VOLUME"
            && let Some(data) = ob.follow("data")
        {
            active_volumes.insert(data.id_name().to_owned());
        }
        if !matches!(kind, "MESH" | "POINTCLOUD") {
            continue;
        }
        let Some(raw) = external_path(engine, handle) else {
            continue;
        };
        let data_linked = ob.follow("data").is_some_and(|d| d.ptr("id.lib") != 0);
        if ob.ptr("id.lib") != 0 || data_linked {
            return Err("linked fluid proxy".into());
        }
        let layer = proxy_layer(kind, prop(engine, handle, "baku_fluid_layer").as_deref())?;
        result.push(Source {
            managed: is_managed(engine, handle),
            name,
            raw,
            layer,
            timing: None,
            frames: prop(engine, handle, "baku_fluid_frames")
                .as_deref()
                .map(frame_map)
                .transpose()?,
        });
    }
    if volumes {
        for v in engine.document().ids("VO") {
            if v.ty() != "Volume" {
                continue;
            }
            let name = v.id_name().to_owned();
            if !active_volumes.contains(&name) {
                continue;
            }
            let raw = v.string("filepath").to_owned();
            if raw.to_ascii_lowercase().ends_with(".vdb")
                && v.ptr("packedfile") == 0
                && v.ptr("id.lib") == 0
            {
                let is_seq = v.int("is_sequence") != 0;
                let mode = match v.int("sequence_mode") {
                    1 => "EXTEND",
                    2 => "REPEAT",
                    3 => "PING_PONG",
                    _ => "CLIP",
                };
                result.push(Source {
                    managed: false,
                    name,
                    raw,
                    layer: Layer::Vdb,
                    frames: None,
                    timing: is_seq.then(|| Timing {
                        duration: v.int("frame_duration"),
                        start: v.int("frame_start"),
                        offset: v.int("frame_offset"),
                        mode: mode.to_owned(),
                    }),
                });
            }
        }
    }
    Ok(result)
}

// Blender's volume_sequence_frame: offset is applied after cycling.
fn volume_frame(v: &Timing, frame: i32) -> Result<Option<i32>, String> {
    let n = v.duration;
    if n <= 0 {
        return Ok(None);
    }
    let t = i64::from(frame) - v.start;
    let i = match v.mode.as_str() {
        "CLIP" if !(0..n).contains(&t) => return Ok(None),
        "CLIP" | "EXTEND" => t.clamp(0, n - 1),
        "REPEAT" => t.rem_euclid(n),
        "PING_PONG" if n == 1 => 0,
        "PING_PONG" => n - 1 - (t.rem_euclid(2 * n - 2) - (n - 1)).abs(),
        _ => return Err("unknown volume sequence mode".into()),
    };
    i32::try_from(i + 1 + v.offset)
        .map(Some)
        .map_err(|e| e.to_string())
}

fn numbered(path: &Path, frame: i32) -> Result<PathBuf> {
    let stem = path
        .file_stem()
        .and_then(|v| v.to_str())
        .context("invalid fluid filename")?;
    let prefix = stem.trim_end_matches(|c: char| c.is_ascii_digit() || c == '#');
    let width = stem.len() - prefix.len();
    ensure!(
        (1..=18).contains(&width),
        "expected numbered fluid filename"
    );
    let ext = path
        .extension()
        .and_then(|v| v.to_str())
        .context("missing fluid extension")?;
    Ok(path.with_file_name(format!("{prefix}{frame:0width$}.{ext}")))
}

struct Location {
    path: PathBuf,
    dir: PathBuf,
    direct: bool,
}

impl Location {
    fn resolve(source: &Source, base: &Path) -> Result<Self> {
        let raw = source.raw.strip_prefix("//").unwrap_or(&source.raw);
        let path = crate::render_inputs::resolve_export_path(
            base.join(raw).to_str().context(MISSING_DATA)?,
            base,
        )
        .context(MISSING_DATA)?;
        ensure!(path.is_absolute(), MISSING_DATA);
        let direct = path
            .extension()
            .is_some_and(|e| e == "bfluid" || e == "ba_mseq" || e == "json")
            || source.layer == Layer::Vdb;
        let dir = if direct {
            path.parent().context(MISSING_DATA)?
        } else {
            &path
        };
        Ok(Self {
            dir: dir.to_owned(),
            path,
            direct,
        })
    }

    fn sequence(&self, layer: Layer) -> Result<Option<Sequence>> {
        // A sibling manifest owns frame_####.bfluid only, never another
        // explicitly named liquid take sharing its directory.
        if layer == Layer::Vdb
            || (layer == Layer::Liquid
                && self.path.extension().is_some_and(|e| e == "bfluid")
                && numbered(&self.path, 1)? != self.dir.join(layer.file(1)))
        {
            return Ok(None);
        }
        if self.dir.join(MANIFEST).try_exists()? {
            return Ok(Some(Sequence::open(&self.dir)?));
        }
        Ok(None)
    }

    fn unindexed(&self, layer: Layer, frame: i32) -> Result<PathBuf> {
        ensure!(
            matches!(layer, Layer::Liquid | Layer::Spray),
            "layer requires sequence.json"
        );
        if self.direct {
            ensure!(
                self.path.extension().is_some_and(|e| e == "bfluid"),
                MISSING_DATA
            );
            numbered(&self.path, frame)
        } else {
            Ok(self.dir.join(layer.file(u32::try_from(frame)?)))
        }
    }
}

// VDBs remain bound until frame teardown. Sequence directories, including
// manifest and scalars, live for one upload only. Unindexed liquid is read
// directly from the mapping. Reserve a quarter of /jobs for Blender itself.
#[derive(Default)]
struct Scratch {
    volumes: u64,
    proxy: u64,
}

impl Scratch {
    fn include(&mut self, layer: Layer, index: Option<&Span>, sample: &Sample) -> Result<()> {
        if index.is_none() && layer != Layer::Vdb {
            return Ok(());
        }
        let mut bytes = 0u64;
        for span in index
            .into_iter()
            .chain(sample.data.iter())
            .chain(sample.scalars.iter())
        {
            let size = span.len() as u64;
            bytes = bytes.checked_add(size).context(TOO_LARGE)?;
        }
        if layer == Layer::Vdb {
            self.volumes = self.volumes.checked_add(bytes).context(TOO_LARGE)?;
        } else {
            self.proxy = self.proxy.max(bytes);
        }
        self.volumes.checked_add(self.proxy).context(TOO_LARGE)?;
        Ok(())
    }
}

struct Writer {
    file: Option<File>,
    pos: usize,
    seen: BTreeMap<PathBuf, Span>,
}

impl Writer {
    fn check(&self, path: &Path, require_file: bool) -> Result<PathBuf> {
        policy::check_home_asset(path, require_file).map_err(anyhow::Error::new)
    }

    fn add(&mut self, path: PathBuf) -> Result<Span> {
        let canonical = self.check(&path, true)?;
        if let Some(span) = self.seen.get(&canonical) {
            return Ok(span.clone());
        }
        let meta = fs::metadata(&canonical)?;
        ensure!(meta.is_file() && meta.len() > 0, MISSING_DATA);
        let end = (self.pos as u64)
            .checked_add(meta.len())
            .context(TOO_LARGE)?;
        ensure!(end <= MAX_EXPORT_BYTES, TOO_LARGE);
        let span = self.pos..end as usize;
        self.pos = span.end;
        self.seen.insert(canonical, span.clone());
        Ok(span)
    }

    /// Preflight the extents first, so an oversized take does not consume
    /// gigabytes of spool space just to determine that it must stay local.
    fn copy(&mut self) -> Result<()> {
        let out = self.file.as_mut().context("missing staging file")?;
        let mut files: Vec<_> = std::mem::take(&mut self.seen).into_iter().collect();
        files.sort_unstable_by_key(|(_, span)| span.start);
        for (path, span) in files {
            let expected = span.len() as u64;
            let file = policy::open_verified_file(&path, expected).map_err(anyhow::Error::new)?;
            ensure!(file.metadata()?.len() == expected, "fluid sample changed");
            let mut input = file.take(expected);
            let ext = path.extension().and_then(|s| s.to_str());
            if ext == Some("bchk") {
                let mut codec = [0u8; 1];
                input.read_exact(&mut codec)?;
                ensure!(
                    ba_snow_gpu::cache::is_valid_chunk_codec(codec[0]),
                    MISSING_DATA
                );
                out.write_all(&codec)?;
                let copied = std::io::copy(&mut input, out)?;
                ensure!(copied + 1 == expected, "snow chunk changed");
                continue;
            }
            let mut header = [0; 8];
            input.read_exact(&mut header)?;
            let supported = match ext {
                Some("bfluid") => {
                    header.starts_with(&ba_fluid_gpu::export::BFLUID_MAGIC)
                        || header == BFLUID01_MAGIC
                }
                Some("bsnow") => header == ba_snow_gpu::cache::MAGIC_V2,
                Some("ba_mseq") => matches!(
                    &header[..4],
                    b"WT01" | b"TF01" | b"SW01" | b"TC01" | b"SC01"
                ),
                Some("scalars") => header.starts_with(b"BSAT"),
                Some(ext) if ext.eq_ignore_ascii_case("vdb") => header == *b" BDV\0\0\0\0",
                _ => path.file_name().is_some_and(|f| f == MANIFEST),
            };
            ensure!(supported, MISSING_DATA);
            out.write_all(&header)?;
            let copied = std::io::copy(&mut input, out)?;
            ensure!(copied + 8 == expected, "fluid sample changed");
        }
        Ok(())
    }

    fn track(&mut self, source: Source, base: &Path, frames: &[i32]) -> Result<Track> {
        let location = Location::resolve(&source, base)?;
        let layer = source.layer;
        let dir = &location.dir;
        let path = &location.path;
        self.check(dir, false)?;
        let mut track = Track {
            name: source.name.clone(),
            layer,
            index: None,
            frames: BTreeMap::new(),
        };
        let manifest = dir.join(MANIFEST);
        match fs::symlink_metadata(&manifest) {
            Ok(_) => {
                self.check(&manifest, true)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                self.check(&manifest, true)?;
            }
        }
        let sequence = location.sequence(layer)?;
        if sequence.is_some() {
            track.index = Some(self.add(manifest)?);
        }
        for &frame in frames {
            let mut sample = Sample {
                number: 0,
                data: None,
                scalars: None,
            };
            if layer == Layer::Vdb {
                sample.data = match &source.timing {
                    Some(timing) => volume_frame(timing, frame)
                        .map_err(anyhow::Error::msg)?
                        .map(|i| self.add(numbered(path, i)?))
                        .transpose()?,
                    None => Some(self.add(path.clone())?),
                };
            } else {
                if sequence
                    .as_ref()
                    .is_some_and(|seq| source.clipped(seq, frame))
                {
                    track.frames.insert(frame, sample);
                    continue;
                }
                let mapped = source.sample_frame(frame)?;
                let f = u32::try_from(mapped)?;
                if let Some(seq) = &sequence {
                    ensure!((seq.frame_start..=seq.frame_end).contains(&f), MISSING_DATA);
                    let src = if layer == Layer::Spray && seq.embedded_spray() {
                        Layer::Liquid
                    } else {
                        layer
                    };
                    let i = ((f - seq.frame_start) / seq.output.stride) as usize;
                    let row = seq
                        .layers
                        .get(&src)
                        .and_then(|rows| rows.get(i))
                        .context(MISSING_DATA)?;
                    sample.number = row.frame;
                    sample.data = Some(self.add(dir.join(src.file(row.frame)))?);
                    if let Some(file) = row.scalar_filename(src) {
                        sample.scalars = Some(self.add(dir.join(file))?);
                    }
                } else {
                    sample.number = f;
                    let file = location.unindexed(layer, mapped)?;
                    sample.data = Some(self.add(file)?);
                }
            }
            track.frames.insert(frame, sample);
        }
        Ok(track)
    }
}

fn map_pack_error(e: anyhow::Error) -> ExportError {
    match e.downcast::<ExportError>() {
        Ok(err) => err,
        Err(e) => {
            let text = format!("{e:#}");
            match text.as_str() {
                ASSET_OUTSIDE_ROOT => ExportError::reason(ASSET_OUTSIDE_ROOT),
                TOO_LARGE => ExportError::reason(TOO_LARGE),
                STAGING => ExportError::reason(STAGING),
                MISSING_DATA => ExportError::reason(MISSING_DATA),
                _ => ExportError::missing(text),
            }
        }
    }
}

impl Bundle {
    /// Fast, read-only Home farm preflight: validates linked/external assets and
    /// all fluid/VDB tracks (including denylist, existence, and worker scratch
    /// limits) without saving `.sealed.blend` or copying asset bytes.
    pub fn preflight(engine: &NativeEngine, frames: &[i32]) -> Result<Vec<String>, ExportError> {
        let inputs = sources(engine, true).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let (snow_inputs, liq01_inputs) =
            discover_sim_sources(engine).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let volumes: Vec<_> = inputs
            .iter()
            .filter(|s| s.layer == Layer::Vdb)
            .map(|s| s.name.as_str())
            .collect();
        let plan = super::linked::Plan::capture(engine, &volumes)?;
        if !inputs.is_empty() || !snow_inputs.is_empty() || !liq01_inputs.is_empty() {
            let file = PathBuf::from(engine.file_path());
            let base = file.parent().unwrap_or(Path::new(""));
            Self::preflight_tracks(
                base,
                inputs,
                snow_inputs,
                liq01_inputs,
                frames,
                plan.external_bytes(),
            )
            .map_err(map_pack_error)?;
        }
        Ok(plan.warnings().to_vec())
    }

    fn plan_sim_tracks(
        writer: &mut Writer,
        base: &Path,
        snow_inputs: Vec<SnowSource>,
        liq01_inputs: Vec<Liquid01Source>,
        frames: &[i32],
    ) -> Result<(Vec<SnowChunk>, Vec<SnowTrack>, Vec<Liquid01Track>)> {
        struct PendingSnowFrame {
            frame: i32,
            number: u32,
            path: PathBuf,
            hashes: BTreeSet<[u8; 32]>,
        }
        let mut chunk_paths: BTreeMap<[u8; 32], PathBuf> = BTreeMap::new();
        let mut shared_hashes: BTreeSet<[u8; 32]> = BTreeSet::new();
        let mut pending_snow: Vec<(SnowSource, Vec<PendingSnowFrame>)> =
            Vec::with_capacity(snow_inputs.len());

        for src in snow_inputs {
            let resolved = resolve_sim_path(&src.raw, base)?;
            let dir_to_check = if resolved.extension().is_some_and(|e| e == "bsnow") {
                resolved.parent().context(MISSING_DATA)?
            } else {
                &resolved
            };
            writer.check(dir_to_check, false)?;
            let mut items = Vec::with_capacity(frames.len());
            let mut common: Option<BTreeSet<[u8; 32]>> = None;
            for &frame in frames {
                let number = u32::try_from(frame)?;
                let (dir, file_path) = snow_frame_path(&resolved, frame)?;
                let canonical = writer.check(&file_path, true)?;
                let refs = inspect_bsnow_chunks(&canonical)?;
                let mut hashes = BTreeSet::new();
                if !refs.is_empty() {
                    let chunks_dir = dir.join(ba_snow_gpu::cache::CHUNK_DIR);
                    for hash in refs {
                        if hashes.insert(hash) && !chunk_paths.contains_key(&hash) {
                            let cpath =
                                chunks_dir.join(ba_snow_gpu::cache::chunk_file_name(&hash));
                            chunk_paths.insert(hash, cpath);
                        }
                    }
                }
                common = Some(match common {
                    None => hashes.clone(),
                    Some(mut acc) => {
                        acc.retain(|h| hashes.contains(h));
                        acc
                    }
                });
                items.push(PendingSnowFrame {
                    frame,
                    number,
                    path: file_path,
                    hashes,
                });
            }
            if items.len() >= 2
                && let Some(c) = common
            {
                shared_hashes.extend(c);
            }
            pending_snow.push((src, items));
        }

        // Lay out all-frame shared .bchk chunks contiguously first (sorted by
        // hash), then remaining .bchk chunks (sorted by hash), so each unique
        // chunk is written once and slices::View::add_packed stays zero-copy.
        let mut chunk_spans: BTreeMap<[u8; 32], Span> = BTreeMap::new();
        for (&hash, path) in &chunk_paths {
            if shared_hashes.contains(&hash) {
                chunk_spans.insert(hash, writer.add(path.clone())?);
            }
        }
        for (&hash, path) in &chunk_paths {
            if !shared_hashes.contains(&hash) {
                chunk_spans.insert(hash, writer.add(path.clone())?);
            }
        }
        let mut snow_chunks = Vec::with_capacity(chunk_spans.len());
        let mut hash_to_idx: BTreeMap<[u8; 32], u32> = BTreeMap::new();
        for (hash, span) in chunk_spans {
            let idx = u32::try_from(snow_chunks.len()).context(TOO_LARGE)?;
            hash_to_idx.insert(hash, idx);
            snow_chunks.push(SnowChunk { hash, span });
        }

        let mut snow_tracks = Vec::with_capacity(pending_snow.len());
        for (src, items) in pending_snow {
            let mut map = BTreeMap::new();
            for item in items {
                let data = Some(writer.add(item.path)?);
                let chunk_refs = item
                    .hashes
                    .into_iter()
                    .map(|h| hash_to_idx[&h])
                    .collect();
                map.insert(
                    item.frame,
                    SnowSample {
                        number: item.number,
                        data,
                        chunk_refs,
                    },
                );
            }
            snow_tracks.push(SnowTrack {
                index: src.index,
                target_object: src.target_object,
                fps: src.fps,
                show_powder_mesh: src.show_powder_mesh,
                mist_density: src.mist_density,
                mist_cell: src.mist_cell,
                snow_material: src.snow_material,
                flake_material: src.flake_material,
                powder_material: src.powder_material,
                frames: map,
            });
        }

        let mut liquid01_tracks = Vec::with_capacity(liq01_inputs.len());
        for src in liq01_inputs {
            let dir = resolve_sim_path(&src.raw, base)?;
            writer.check(&dir, false)?;
            let mut map = BTreeMap::new();
            for &frame in frames {
                let number = frame.max(0) as u32;
                let path = dir.join(bfluid01_frame_name(number));
                let data = Some(writer.add(path)?);
                map.insert(frame, Liquid01Sample { number, data });
            }
            liquid01_tracks.push(Liquid01Track {
                index: src.index,
                fps: src.fps,
                body_material: src.body_material,
                spray_material: src.spray_material,
                pool_material: src.pool_material,
                frames: map,
            });
        }
        Ok((snow_chunks, snow_tracks, liquid01_tracks))
    }

    fn encode_trailer(
        blend_len: usize,
        tracks: Vec<Track>,
        snow_chunks: Vec<SnowChunk>,
        snow_tracks: Vec<SnowTrack>,
        liquid01_tracks: Vec<Liquid01Track>,
        actor_tracks: Vec<ActorTrack>,
    ) -> Result<Vec<u8>> {
        if snow_tracks.is_empty() && liquid01_tracks.is_empty() && actor_tracks.is_empty() {
            let mut metadata = serde_json::to_vec(&Index {
                blend: blend_len,
                tracks,
            })?;
            ensure!(metadata.len() <= MAX_INDEX, TOO_LARGE);
            metadata.extend_from_slice(&(metadata.len() as u32).to_le_bytes());
            metadata.extend_from_slice(MAGIC);
            return Ok(metadata);
        }
        let fluid_tracks = tracks
            .into_iter()
            .map(|t| FluidTrack {
                name: t.name,
                layer: to_sim_layer(t.layer),
                index: t.index,
                frames: t
                    .frames
                    .into_iter()
                    .map(|(f, s)| {
                        (
                            f,
                            FluidSample {
                                number: s.number,
                                data: s.data,
                                scalars: s.scalars,
                            },
                        )
                    })
                    .collect(),
            })
            .collect();
        SimIndex {
            blend: blend_len,
            fluid_tracks,
            snow_chunks,
            snow_tracks,
            liquid01_tracks,
            actor_tracks,
        }
        .encode_trailer()
        .map_err(anyhow::Error::msg)
    }

    fn preflight_tracks(
        base: &Path,
        inputs: Vec<Source>,
        snow_inputs: Vec<SnowSource>,
        liq01_inputs: Vec<Liquid01Source>,
        frames: &[i32],
        linked_bytes: u64,
    ) -> Result<()> {
        if snow_inputs.is_empty() && liq01_inputs.is_empty() {
            ensure!(
                inputs.len().saturating_mul(frames.len()) <= MAX_INDEX / 64,
                TOO_LARGE
            );
        }
        let initial_pos = usize::try_from(linked_bytes).context(TOO_LARGE)?;
        let mut writer = Writer {
            file: None,
            pos: initial_pos,
            seen: BTreeMap::new(),
        };
        let tracks = inputs
            .into_iter()
            .map(|s| writer.track(s, base, frames))
            .collect::<Result<Vec<_>>>()?;
        for frame in frames {
            let mut peak = Scratch::default();
            for track in &tracks {
                peak.include(track.layer, track.index.as_ref(), &track.frames[frame])?;
            }
        }
        let (snow_chunks, snow_tracks, liquid01_tracks) =
            Self::plan_sim_tracks(&mut writer, base, snow_inputs, liq01_inputs, frames)?;
        let trailer =
            Self::encode_trailer(0, tracks, snow_chunks, snow_tracks, liquid01_tracks, Vec::new())?;
        let total = (writer.pos as u64)
            .checked_add(trailer.len() as u64)
            .context(TOO_LARGE)?;
        ensure!(total <= MAX_EXPORT_BYTES, TOO_LARGE);
        Ok(())
    }

    /// Seal an export. Local sequence playback uses Local instead.
    pub fn capture(
        engine: &NativeEngine,
        scratch: &Path,
        frames: &[i32],
        farm: bool,
    ) -> Result<Option<Self>, &'static str> {
        Self::capture_detailed(engine, scratch, frames, farm).map_err(|e| e.reason)
    }

    /// Like [`Self::capture`], preserving local-only offending host paths when
    /// an asset is refused by the sensitive-path denylist.
    pub fn capture_detailed(
        engine: &NativeEngine,
        scratch: &Path,
        frames: &[i32],
        farm: bool,
    ) -> Result<Option<Self>, ExportError> {
        Self::capture_reporting(engine, scratch, frames, farm, &mut Vec::new())
    }

    pub(crate) fn capture_reporting(
        engine: &NativeEngine,
        scratch: &Path,
        frames: &[i32],
        farm: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Self>, ExportError> {
        Self::capture_reporting_with_actors(engine, scratch, frames, farm, false, warnings)
    }

    pub(crate) fn capture_reporting_with_actors(
        engine: &NativeEngine,
        scratch: &Path,
        frames: &[i32],
        farm: bool,
        bake_actors: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Self>, ExportError> {
        Self::capture_reporting_inner(engine, scratch, frames, farm, bake_actors, false, warnings)
    }

    /// Like [`Self::capture_reporting_with_actors`], compressing the rewritten
    /// main `.blend` prefix into seekable zstd frames before appending any
    /// `BASIM001`/`BAFLUID1`/`BALINK01` payload. Used for remote-run sealing so
    /// cloud pods avoid storing multi-GB uncompressed `.blend` copies on disk
    /// and in CAS without changing local `blend_digest` / exact-save callers.
    pub(crate) fn capture_reporting_with_actors_compressed(
        engine: &NativeEngine,
        scratch: &Path,
        frames: &[i32],
        farm: bool,
        bake_actors: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Self>, ExportError> {
        Self::capture_reporting_inner(engine, scratch, frames, farm, bake_actors, true, warnings)
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_reporting_inner(
        engine: &NativeEngine,
        scratch: &Path,
        frames: &[i32],
        farm: bool,
        bake_actors: bool,
        compress_blend: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Self>, ExportError> {
        let inputs = sources(engine, farm).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let (snow_inputs, liq01_inputs) =
            discover_sim_sources(engine).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let actor_entities = if farm && bake_actors {
            ba_ffi::actor::bound_entities(engine)
        } else {
            Vec::new()
        };
        let mut captured_actors: CapturedActors = Vec::new();
        for entity in actor_entities {
            let mut per_frame = BTreeMap::new();
            for &frame in frames {
                let payload = ba_ffi::actor::capture_frame_eval(engine, &entity, frame).map_err(
                    |err| {
                        ExportError::missing(format!(
                            "--bake-actors failed for actor '{entity}' at frame {frame}: {}",
                            err.message
                        ))
                    },
                )?;
                per_frame.insert(frame, payload);
            }
            captured_actors.push((entity, per_frame));
        }
        let no_tracks = inputs.is_empty()
            && snow_inputs.is_empty()
            && liq01_inputs.is_empty()
            && captured_actors.is_empty();
        if !farm && no_tracks {
            return Ok(None);
        }
        let volumes: Vec<_> = inputs
            .iter()
            .filter(|s| s.layer == Layer::Vdb)
            .map(|s| s.name.as_str())
            .collect();
        let plan = if farm {
            let plan = super::linked::Plan::capture(engine, &volumes)?;
            warnings.extend_from_slice(plan.warnings());
            Some(plan)
        } else {
            None
        };
        let blend = farm
            .then(|| super::exact(engine, scratch).map_err(ExportError::reason))
            .transpose()?;
        let (blend, rewritten) = if compress_blend && farm {
            let raw = blend.ok_or_else(|| ExportError::reason(LOCAL_ONLY))?;
            let rewritten = plan
                .as_ref()
                .ok_or_else(|| ExportError::reason(LOCAL_ONLY))?
                .rewrite_main(raw, scratch)?;
            let compressed = super::compress_blend_zstd(rewritten, scratch)?;
            (Some(compressed), true)
        } else {
            (blend, false)
        };
        if no_tracks {
            let plan = plan.ok_or_else(|| ExportError::reason(LOCAL_ONLY))?;
            let blend = blend.ok_or_else(|| ExportError::reason(LOCAL_ONLY))?;
            let bytes = if rewritten {
                plan.append_linked(blend, scratch)?
            } else {
                plan.seal(blend, scratch)?
            };
            return Self::parse(bytes)
                .map(Some)
                .map_err(|_| ExportError::reason(MISSING_DATA));
        }
        let file = PathBuf::from(engine.file_path());
        let base = file.parent().unwrap_or(Path::new(""));
        let bundle = Self::pack(
            blend.as_deref().unwrap_or_default(),
            scratch,
            base,
            inputs,
            snow_inputs,
            liq01_inputs,
            captured_actors,
            frames,
        )
        .map_err(map_pack_error)?;
        if let Some(plan) = plan {
            let bytes = if rewritten {
                plan.append_linked(bundle.bytes, scratch)?
            } else {
                plan.seal(bundle.bytes, scratch)?
            };
            return Self::parse(bytes)
                .map(Some)
                .map_err(|_| ExportError::reason(MISSING_DATA));
        }
        Ok(Some(bundle))
    }

    #[allow(clippy::too_many_arguments)]
    fn pack(
        blend: &[u8],
        scratch: &Path,
        base: &Path,
        inputs: Vec<Source>,
        snow_inputs: Vec<SnowSource>,
        liq01_inputs: Vec<Liquid01Source>,
        captured_actors: CapturedActors,
        frames: &[i32],
    ) -> Result<Self> {
        if snow_inputs.is_empty() && liq01_inputs.is_empty() {
            ensure!(
                inputs.len().saturating_mul(frames.len()) <= MAX_INDEX / 64,
                TOO_LARGE
            );
        }
        let file = tempfile::tempfile_in(scratch)?;
        let mut writer = Writer {
            file: Some(file),
            pos: blend.len(),
            seen: BTreeMap::new(),
        };
        let tracks = inputs
            .into_iter()
            .map(|s| writer.track(s, base, frames))
            .collect::<Result<Vec<_>>>()?;
        if !blend.is_empty() {
            for frame in frames {
                let mut peak = Scratch::default();
                for track in &tracks {
                    peak.include(track.layer, track.index.as_ref(), &track.frames[frame])?;
                }
            }
        }
        let (snow_chunks, snow_tracks, liquid01_tracks) =
            Self::plan_sim_tracks(&mut writer, base, snow_inputs, liq01_inputs, frames)?;
        let mut seen_blobs: BTreeMap<[u8; 32], Span> = BTreeMap::new();
        let mut actor_blobs: Vec<Vec<u8>> = Vec::new();
        let mut actor_tracks = Vec::with_capacity(captured_actors.len());
        for (entity, per_frame) in captured_actors {
            let mut mapped = BTreeMap::new();
            for (frame, payload) in per_frame {
                let span = match payload {
                    Some(bytes) if !bytes.is_empty() => {
                        let hash = *blake3::hash(&bytes).as_bytes();
                        if let Some(existing) = seen_blobs.get(&hash) {
                            Some(existing.clone())
                        } else {
                            let end = writer.pos.checked_add(bytes.len()).context(TOO_LARGE)?;
                            let span = writer.pos..end;
                            writer.pos = end;
                            seen_blobs.insert(hash, span.clone());
                            actor_blobs.push(bytes);
                            Some(span)
                        }
                    }
                    _ => None,
                };
                mapped.insert(frame, span);
            }
            actor_tracks.push(ActorTrack {
                entity,
                frames: mapped,
            });
        }
        let trailer = Self::encode_trailer(
            blend.len(),
            tracks,
            snow_chunks,
            snow_tracks,
            liquid01_tracks,
            actor_tracks,
        )?;
        let total = (writer.pos as u64)
            .checked_add(trailer.len() as u64)
            .context(TOO_LARGE)?;
        ensure!(total <= MAX_EXPORT_BYTES, TOO_LARGE);
        writer.file.as_mut().unwrap().write_all(blend)?;
        writer.copy()?;
        let out = writer.file.as_mut().unwrap();
        for blob in &actor_blobs {
            out.write_all(blob)?;
        }
        out.write_all(&trailer)?;
        // SAFETY: anonymous staging file, no writes after mapping.
        Self::parse(unsafe { Mmap::map(&*out)? })
    }

    /// Only called after the worker has verified the entire farm manifest.
    pub fn parse(bytes: Mmap) -> Result<Self> {
        let linked = crate::farm_abi::linked::Index::parse(&bytes).map_err(anyhow::Error::msg)?;
        let scene = &bytes[..linked.map_or(bytes.len(), |i| i.scene_len)];
        if scene.ends_with(sim_bundle::MAGIC) {
            let (sim, _payload_end) = SimIndex::parse_from_scene(scene)
                .map_err(anyhow::Error::msg)?
                .context("missing BASIM001 footer")?;
            let tracks = sim
                .fluid_tracks
                .into_iter()
                .map(|t| {
                    let layer = from_sim_layer(t.layer);
                    ensure!(
                        match layer {
                            Layer::Vdb => t.index.is_none(),
                            Layer::Liquid => true,
                            Layer::Spray
                            | Layer::Wetting
                            | Layer::ThinFilm
                            | Layer::ShallowWater => t.index.is_some(),
                        },
                        "invalid fluid layer"
                    );
                    Ok(Track {
                        name: t.name,
                        layer,
                        index: t.index,
                        frames: t
                            .frames
                            .into_iter()
                            .map(|(f, s)| {
                                (
                                    f,
                                    Sample {
                                        number: s.number,
                                        data: s.data,
                                        scalars: s.scalars,
                                    },
                                )
                            })
                            .collect(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Self {
                bytes,
                index: Index {
                    blend: sim.blend,
                    tracks,
                },
                snow_chunks: sim.snow_chunks,
                snow_tracks: sim.snow_tracks,
                liquid01_tracks: sim.liquid01_tracks,
                actor_tracks: sim.actor_tracks,
            });
        }
        let index = if scene.ends_with(MAGIC) {
            let end = scene.len().checked_sub(12).context("short fluid footer")?;
            let len = u32::from_le_bytes(scene[end..end + 4].try_into()?) as usize;
            ensure!(len <= MAX_INDEX && len <= end, "invalid fluid index");
            let index: Index = serde_json::from_slice(&scene[end - len..end])?;
            ensure!(
                index.blend <= end - len && !index.tracks.is_empty(),
                "invalid blend prefix"
            );
            for track in &index.tracks {
                ensure!(
                    match track.layer {
                        Layer::Vdb => track.index.is_none(),
                        Layer::Liquid => true,
                        Layer::Spray | Layer::Wetting | Layer::ThinFilm | Layer::ShallowWater =>
                            track.index.is_some(),
                    },
                    "invalid fluid layer"
                );
                for span in track.index.iter().chain(
                    track
                        .frames
                        .values()
                        .flat_map(|s| s.data.iter().chain(&s.scalars)),
                ) {
                    ensure!(
                        span.start >= index.blend && span.start < span.end && span.end <= end - len,
                        "invalid fluid extent"
                    );
                }
            }
            index
        } else {
            Index {
                blend: scene.len(),
                tracks: vec![],
            }
        };
        Ok(Self {
            bytes,
            index,
            snow_chunks: Vec::new(),
            snow_tracks: Vec::new(),
            liquid01_tracks: Vec::new(),
            actor_tracks: Vec::new(),
        })
    }

    pub fn blend(&self) -> &[u8] {
        &self.bytes[..self.index.blend]
    }
    pub fn external(&self) -> bool {
        !self.index.tracks.is_empty()
            || !self.snow_tracks.is_empty()
            || !self.liquid01_tracks.is_empty()
            || !self.actor_tracks.is_empty()
    }

    pub fn eligible(&self, engine: &NativeEngine) -> Result<(), &'static str> {
        self.recheck(engine, None)
    }

    pub fn recheck(&self, engine: &NativeEngine, root: Option<&Path>) -> Result<(), &'static str> {
        let names: Vec<_> = self
            .index
            .tracks
            .iter()
            .filter(|t| t.layer == Layer::Vdb)
            .map(|t| t.name.as_str())
            .collect();
        let required = super::eligible_rooted(engine, root, &names)?;
        if let Some(root) = root {
            let index = crate::farm_abi::linked::Index::parse(&self.bytes)
                .map_err(|_| MISSING_DATA)?
                .ok_or(MISSING_DATA)?;
            let provided = index
                .files
                .iter()
                .map(|(name, _)| root.join(name))
                .collect::<BTreeSet<_>>();
            if provided != required || provided.iter().any(|file| !file.is_file()) {
                return Err(MISSING_DATA);
            }
        }
        Ok(())
    }

    pub fn bind(
        &self,
        engine: &mut NativeEngine,
        frame: i32,
        scratch: &Path,
    ) -> Result<BoundFrame> {
        self.bind_with_shared(engine, frame, scratch, None)
    }

    /// Bind per-frame simulation assets from `self` (which may be a delta
    /// `BASIM001`/`BAFLUID1` slice with `blend == 0`), falling back to
    /// `shared_base`'s static snow chunk table whenever a `BSNOW002` frame
    /// references a static chunk that lives in the once-staged base scene.
    pub fn bind_with_shared(
        &self,
        engine: &mut NativeEngine,
        frame: i32,
        scratch: &Path,
        shared_base: Option<&Bundle>,
    ) -> Result<BoundFrame> {
        if !self.external() {
            return Ok(BoundFrame::empty());
        }
        let mut guard = BoundFrame::begin(engine);
        let apply_all = (|| -> Result<()> {
            for track in &self.index.tracks {
                let sample = track
                    .frames
                    .get(&frame)
                    .context("frame absent from fluid bundle")?;
                let tmp = tempfile::tempdir_in(scratch)?;
                let dir = tmp.path();
                if track.layer == Layer::Vdb {
                    let Some(span) = &sample.data else { continue };
                    let path = dir.join("sample.vdb");
                    fs::write(&path, &self.bytes[span.clone()])?;
                    let vol = engine
                        .find(Kind::Volume, &track.name)
                        .or_else(|_| {
                            let ob = engine.find(Kind::Object, &track.name)?;
                            engine
                                .ptr(ob, "data")?
                                .ok_or_else(|| ba_core::dom::ShimError::missing("missing volume data"))
                        })
                        .map_err(anyhow::Error::msg)
                        .context("missing VDB volume")?;
                    engine
                        .set_bool(vol, "is_sequence", false)
                        .map_err(anyhow::Error::msg)?;
                    engine
                        .set_volume_filepath(vol, &path.to_string_lossy())
                        .map_err(anyhow::Error::msg)?;
                    guard.temp_dirs.push(tmp);
                    continue;
                }
                if sample.number == 0 && sample.data.is_none() && track.index.is_some() {
                    let ob = engine
                        .find(Kind::Object, &track.name)
                        .map_err(anyhow::Error::msg)
                        .context("missing fluid object")?;
                    ensure!(is_managed(engine, ob), "missing surface");
                    continue;
                }
                let bytes = &self.bytes[sample.data.clone().context("missing surface")?];
                let proxy = if let Some(index) = &track.index {
                    fs::write(dir.join(MANIFEST), &self.bytes[index.clone()])?;
                    let seq = Sequence::open(dir)?;
                    let source = if track.layer == Layer::Spray && seq.embedded_spray() {
                        Layer::Liquid
                    } else {
                        track.layer
                    };
                    let file = dir.join(source.file(sample.number));
                    fs::write(&file, bytes)?;
                    if let Some(span) = &sample.scalars {
                        fs::write(file.with_extension("scalars"), &self.bytes[span.clone()])?;
                    }
                    let pointcloud =
                        track.layer == Layer::Spray && object_is_pointcloud(engine, &track.name);
                    Proxy::indexed(
                        &seq,
                        dir,
                        track.layer,
                        i32::try_from(sample.number)?,
                        pointcloud,
                    )?
                } else {
                    let pointcloud =
                        track.layer == Layer::Spray && object_is_pointcloud(engine, &track.name);
                    Proxy::unindexed(
                        ba_fluid_gpu::export::read_bfluid_parts_bytes(bytes)?,
                        sample.number,
                        track.layer,
                        pointcloud,
                    )?
                };
                guard.apply(engine, &track.name, track.layer, proxy)?;
                guard.temp_dirs.push(tmp);
            }
            for track in &self.snow_tracks {
                let sample = track
                    .frames
                    .get(&frame)
                    .context("frame absent from snow bundle")?;
                let Some(span) = &sample.data else { continue };
                let decoded = ba_snow_gpu::cache::decode_with_chunks(
                    &self.bytes[span.clone()],
                    |hash| {
                        if let Ok(idx) = self.snow_chunks.binary_search_by_key(hash, |c| c.hash) {
                            return Ok(&self.bytes[self.snow_chunks[idx].span.clone()]);
                        }
                        if let Some(base) = shared_base
                            && let Ok(idx) = base.snow_chunks.binary_search_by_key(hash, |c| c.hash)
                        {
                            return Ok(&base.bytes[base.snow_chunks[idx].span.clone()]);
                        }
                        Err(ba_snow_gpu::SnowError::Corrupt(
                            "missing BSNOW002 chunk in farm bundle".into(),
                        ))
                    },
                )?;
                ensure!(
                    decoded.frame == sample.number,
                    "wrong snow frame in bundle: expected {}, got {}",
                    sample.number,
                    decoded.frame
                );
                let mist_tmp = if track.mist_density > 0.0 {
                    Some(tempfile::tempdir_in(scratch)?)
                } else {
                    None
                };
                let spec = SnowBindSpec {
                    index: track.index,
                    target_object: &track.target_object,
                    fps: track.fps,
                    show_powder_mesh: track.show_powder_mesh,
                    mist_density: track.mist_density,
                    mist_cell: track.mist_cell,
                    snow_material: &track.snow_material,
                    flake_material: &track.flake_material,
                    powder_material: &track.powder_material,
                    contact_targets: &[],
                };
                sim_persist::apply_snow_frame_to_engine(
                    engine,
                    &spec,
                    &decoded,
                    mist_tmp.as_ref().map(|d| d.path()),
                )?;
                if let Some(tmp) = mist_tmp {
                    guard.temp_dirs.push(tmp);
                }
            }
            for track in &self.liquid01_tracks {
                let sample = track
                    .frames
                    .get(&frame)
                    .context("frame absent from liquid01 bundle")?;
                let Some(span) = &sample.data else { continue };
                let spec = Liquid01BindSpec {
                    index: track.index,
                    body_material: &track.body_material,
                    spray_material: &track.spray_material,
                    pool_material: &track.pool_material,
                };
                sim_persist::apply_bfluid01_to_engine(
                    engine,
                    &spec,
                    &self.bytes[span.clone()],
                    sample.number,
                )?;
            }
            for track in &self.actor_tracks {
                let span = track
                    .frames
                    .get(&frame)
                    .context("frame absent from actor bundle")?;
                let payload = span.as_ref().map(|s| &self.bytes[s.clone()]);
                ba_ffi::actor::apply_captured_eval(engine, &track.entity, payload)
                    .map_err(anyhow::Error::msg)?;
            }
            Ok(())
        })();
        if let Err(err) = apply_all {
            let _ = guard.finish(engine);
            return Err(err);
        }
        Ok(guard)
    }
}

struct Proxy {
    surface: Surface,
    spheres: Vec<ba_fluid_gpu::mesher::BallisticSphere>,
    sphere_scalars: ba_fluid_gpu::sequence::PointFields,
    time: f32,
    mixed: bool,
    foam: bool,
    current: bool,
}

impl Proxy {
    fn indexed(
        seq: &Sequence,
        dir: &Path,
        layer: Layer,
        frame: i32,
        pointcloud: bool,
    ) -> Result<Self> {
        let frame = u32::try_from(frame)?;
        let liquid = layer == Layer::Liquid;
        let (surface, spheres, sphere_scalars) = if layer == Layer::Spray && pointcloud {
            (seq.load_spray_points(dir, frame)?, Vec::new(), Vec::new())
        } else if layer == Layer::Liquid {
            let parts = seq.load_liquid_parts(dir, frame)?;
            (parts.surface, parts.spheres, parts.sphere_scalars)
        } else {
            (seq.load(dir, layer, frame)?, Vec::new(), Vec::new())
        };
        Ok(Self {
            surface,
            spheres,
            sphere_scalars,
            time: seq.sample_time(frame),
            mixed: liquid && seq.mixed,
            foam: liquid && seq.foam.is_some(),
            current: liquid,
        })
    }

    fn unindexed(
        parts: ba_fluid_gpu::export::BfluidParts,
        number: u32,
        layer: Layer,
        pointcloud: bool,
    ) -> Result<Self> {
        ensure!(parts.frame == number, "wrong Baku Fluid frame");
        if layer == Layer::Liquid {
            return Ok(Self {
                surface: Surface {
                    mesh: parts.mesh,
                    scalars: vec![],
                },
                spheres: parts.ballistic_spheres,
                sphere_scalars: vec![],
                time: 0.,
                mixed: false,
                foam: false,
                current: false,
            });
        }
        if layer == Layer::Spray
            && parts.mesh.indices.is_empty()
            && parts.ballistic_spheres.is_empty()
        {
            let surface = if !parts.whitewater.is_empty() {
                if pointcloud {
                    Surface::spray_points(&parts.whitewater)?
                } else {
                    Surface::droplets(&parts.whitewater, 24.0)?
                }
            } else {
                Surface {
                    mesh: parts.mesh,
                    scalars: vec![],
                }
            };
            return Ok(Self {
                surface,
                spheres: Vec::new(),
                sphere_scalars: Vec::new(),
                time: 0.,
                mixed: false,
                foam: false,
                current: false,
            });
        }
        let cache = parts.into_frame()?;
        Ok(Self {
            surface: Surface {
                mesh: cache.mesh,
                scalars: vec![],
            },
            spheres: Vec::new(),
            sphere_scalars: Vec::new(),
            time: 0.,
            mixed: false,
            foam: false,
            current: false,
        })
    }
}

/// Local playback retains only paths and validated indices. Load a single
/// sample directly, without export roots, staging or an aggregate byte cap.
pub struct Local {
    tracks: Vec<(Source, Location, Option<Sequence>)>,
    snow: Vec<(SnowSource, PathBuf)>,
    liquid01: Vec<(Liquid01Source, PathBuf)>,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod stream;

fn playback_error(e: impl std::fmt::Display) -> ba_core::engine_abi::CommandError {
    ba_core::engine_abi::CommandError::new(
        ba_core::engine_abi::ErrorCode::InvalidState,
        format!("Baku Fluid playback: {e:#}"),
    )
}

#[cfg(all(feature = "test-hooks", any(target_os = "linux", target_os = "macos")))]
pub fn streamed_frames() -> usize {
    stream::COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

impl Local {
    pub fn discover(engine: &NativeEngine) -> Result<Option<Self>> {
        let inputs = sources(engine, false).map_err(anyhow::Error::msg)?;
        let (snow_inputs, liq01_inputs) =
            discover_sim_sources(engine).map_err(anyhow::Error::msg)?;
        if inputs.is_empty() && snow_inputs.is_empty() && liq01_inputs.is_empty() {
            return Ok(None);
        }
        let file = PathBuf::from(engine.file_path());
        let base = file.parent().unwrap_or(Path::new(""));
        let mut tracks = Vec::new();
        for source in inputs {
            let loc = Location::resolve(&source, base)
                .with_context(|| format!("resolve fluid proxy {} ({})", source.name, source.raw))?;
            let seq = loc
                .sequence(source.layer)
                .with_context(|| format!("fluid proxy {}: {}", source.name, loc.path.display()))?;
            tracks.push((source, loc, seq));
        }
        Self::with_sim_inputs(tracks, snow_inputs, liq01_inputs, base).map(Some)
    }

    /// Discover only persisted `BASIMSRC` (`.bsnow` / `BFLUID01`) and
    /// `baku_snow_*` proxy sources, without scanning legacy `baku_fluid_*`
    /// edit-project tracks.
    pub fn discover_sim_only(engine: &NativeEngine) -> Result<Option<Self>> {
        let (snow_inputs, liq01_inputs) =
            discover_sim_sources(engine).map_err(anyhow::Error::msg)?;
        if snow_inputs.is_empty() && liq01_inputs.is_empty() {
            return Ok(None);
        }
        let file = PathBuf::from(engine.file_path());
        let base = file.parent().unwrap_or(Path::new(""));
        Self::with_sim_inputs(Vec::new(), snow_inputs, liq01_inputs, base).map(Some)
    }

    fn with_sim_inputs(
        tracks: Vec<(Source, Location, Option<Sequence>)>,
        snow_inputs: Vec<SnowSource>,
        liq01_inputs: Vec<Liquid01Source>,
        base: &Path,
    ) -> Result<Self> {
        let mut snow = Vec::with_capacity(snow_inputs.len());
        for src in snow_inputs {
            let path = resolve_sim_path(&src.raw, base)
                .with_context(|| format!("resolve snow cache {}", src.raw))?;
            snow.push((src, path));
        }
        let mut liquid01 = Vec::with_capacity(liq01_inputs.len());
        for src in liq01_inputs {
            let path = resolve_sim_path(&src.raw, base)
                .with_context(|| format!("resolve liquid01 cache {}", src.raw))?;
            liquid01.push((src, path));
        }
        Ok(Self {
            tracks,
            snow,
            liquid01,
        })
    }

    /// Pure-binary SHA-256 digest of every track's sealed on-disk manifest.
    /// Returns `None` if any track lacks a validated manifest (e.g. loose VDB
    /// or unindexed `.bfluid`), keeping unmanifested simulations uncached.
    pub(crate) fn manifest_digest(&self) -> Option<[u8; 32]> {
        use sha2::{Digest, Sha256};
        if self.tracks.is_empty() || !self.snow.is_empty() || !self.liquid01.is_empty() {
            return None;
        }
        let mut h = Sha256::new();
        h.update(b"baku.sim.fluid.v1\0");
        h.update((self.tracks.len() as u64).to_le_bytes());
        for (source, loc, seq) in &self.tracks {
            seq.as_ref()?;
            let manifest_bytes = fs::read(loc.dir.join(MANIFEST)).ok()?;
            let manifest_hash = Sha256::digest(&manifest_bytes);
            h.update((source.name.len() as u64).to_le_bytes());
            h.update(source.name.as_bytes());
            h.update((source.raw.len() as u64).to_le_bytes());
            h.update(source.raw.as_bytes());
            let layer_tag = format!("{:?}", source.layer);
            h.update((layer_tag.len() as u64).to_le_bytes());
            h.update(layer_tag.as_bytes());
            match &source.frames {
                Some(frames) => {
                    h.update([1]);
                    h.update((frames.len() as u64).to_le_bytes());
                    for &f in frames {
                        h.update(f.to_le_bytes());
                    }
                }
                None => h.update([0]),
            }
            h.update(manifest_hash);
        }
        Some(h.finalize().into())
    }

    pub(crate) fn render<T>(
        &self,
        engine: &mut NativeEngine,
        frame: i32,
        mut draw: impl FnMut(&mut NativeEngine) -> Result<T, ba_core::engine_abi::CommandError>,
    ) -> Result<T, ba_core::engine_abi::CommandError> {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if self.snow.is_empty()
            && self.liquid01.is_empty()
            && let Some(value) = self.try_render(engine, frame, &mut draw)?
        {
            return Ok(value);
        }
        let bound = self.bind(engine, frame).map_err(playback_error)?;
        let result = draw(engine);
        let restored = bound.finish(engine);
        match (result, restored) {
            (Ok(v), Ok(())) => Ok(v),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e),
        }
    }

    pub fn bind(&self, engine: &mut NativeEngine, frame: i32) -> Result<BoundFrame> {
        let mut guard = BoundFrame::begin(engine);
        let apply_all = (|| -> Result<()> {
            for (source, location, seq) in &self.tracks {
                if seq.as_ref().is_some_and(|seq| source.clipped(seq, frame)) {
                    continue;
                }
                let sample = source.sample_frame(frame)?;
                let pointcloud =
                    source.layer == Layer::Spray && object_is_pointcloud(engine, &source.name);
                let proxy = if let Some(seq) = seq {
                    Proxy::indexed(seq, &location.dir, source.layer, sample, pointcloud)
                        .with_context(|| {
                            format!(
                                "{}: frame {frame}, sample {sample} in {}",
                                source.name,
                                location.dir.display()
                            )
                        })?
                } else {
                    let path = location.unindexed(source.layer, sample)?;
                    let raw = fs::read(&path).with_context(|| {
                        format!(
                            "{}: frame {frame}, read sample {sample} at {}",
                            source.name,
                            path.display()
                        )
                    })?;
                    Proxy::unindexed(
                        ba_fluid_gpu::export::read_bfluid_parts_bytes(&raw).with_context(|| {
                            format!(
                                "{}: frame {frame}, decode sample {sample} at {}",
                                source.name,
                                path.display()
                            )
                        })?,
                        u32::try_from(sample)?,
                        source.layer,
                        pointcloud,
                    )?
                };
                guard.apply(engine, &source.name, source.layer, proxy)?;
            }
            for (src, resolved) in &self.snow {
                let number = u32::try_from(frame)?;
                let (dir, path) = snow_frame_path(resolved, frame)?;
                let decoded = if resolved.extension().is_some_and(|e| e == "bsnow") {
                    let bytes = fs::read(&path)
                        .with_context(|| format!("read snow frame {}", path.display()))?;
                    let refs = ba_snow_gpu::cache::referenced_chunks(&bytes)?;
                    let mut blobs = BTreeMap::new();
                    let chunks_dir = dir.join(ba_snow_gpu::cache::CHUNK_DIR);
                    for h in refs {
                        blobs.entry(h).or_insert_with(|| {
                            fs::read(chunks_dir.join(ba_snow_gpu::cache::chunk_file_name(&h)))
                        });
                    }
                    let mut loaded = BTreeMap::new();
                    for (h, res) in blobs {
                        loaded.insert(h, res?);
                    }
                    ba_snow_gpu::cache::decode_with_chunks(&bytes, |h| {
                        loaded.get(h).map(Vec::as_slice).ok_or_else(|| {
                            ba_snow_gpu::SnowError::Corrupt("missing BSNOW002 chunk".into())
                        })
                    })?
                } else {
                    ba_snow_gpu::cache::read_frame(&dir, number).with_context(|| {
                        format!(
                            "read snow source {} frame {number} from {}",
                            src.index,
                            path.display()
                        )
                    })?
                };
                ensure!(
                    decoded.frame == number,
                    "wrong snow frame: expected {number}, got {}",
                    decoded.frame
                );
                let mist_tmp = if src.mist_density > 0.0 {
                    Some(tempfile::tempdir()?)
                } else {
                    None
                };
                let spec = SnowBindSpec {
                    index: src.index,
                    target_object: &src.target_object,
                    fps: src.fps,
                    show_powder_mesh: src.show_powder_mesh,
                    mist_density: src.mist_density,
                    mist_cell: src.mist_cell,
                    snow_material: &src.snow_material,
                    flake_material: &src.flake_material,
                    powder_material: &src.powder_material,
                    contact_targets: &src.contact_targets,
                };
                sim_persist::apply_snow_frame_to_engine(
                    engine,
                    &spec,
                    &decoded,
                    mist_tmp.as_ref().map(|d| d.path()),
                )?;
                if let Some(tmp) = mist_tmp {
                    guard.temp_dirs.push(tmp);
                }
            }
            for (src, dir) in &self.liquid01 {
                let number = frame.max(0) as u32;
                let path = dir.join(bfluid01_frame_name(number));
                let bytes = fs::read(&path)
                    .with_context(|| format!("read BFLUID01 frame {}", path.display()))?;
                let spec = Liquid01BindSpec {
                    index: src.index,
                    body_material: &src.body_material,
                    spray_material: &src.spray_material,
                    pool_material: &src.pool_material,
                };
                sim_persist::apply_bfluid01_to_engine(engine, &spec, &bytes, number)?;
            }
            Ok(())
        })();
        if let Err(err) = apply_all {
            let _ = guard.finish(engine);
            return Err(err);
        }
        Ok(guard)
    }
}

/// Owned checkpoint restoring any temporary fluid geometry uploaded for one
/// frame. Pass the same [`NativeEngine`] back to [`Self::finish`] after the
/// render returns so rendering can take `&mut NativeEngine`.
pub struct BoundFrame {
    checkpoint: Option<Checkpoint>,
    temp_dirs: Vec<tempfile::TempDir>,
}

impl BoundFrame {
    fn empty() -> Self {
        Self {
            checkpoint: None,
            temp_dirs: Vec::new(),
        }
    }

    fn begin(engine: &NativeEngine) -> Self {
        Self {
            checkpoint: Some(engine.checkpoint()),
            temp_dirs: Vec::new(),
        }
    }

    fn apply(
        &mut self,
        engine: &mut NativeEngine,
        object: &str,
        layer: Layer,
        proxy: Proxy,
    ) -> Result<()> {
        let Proxy {
            mut surface,
            spheres,
            sphere_scalars,
            time,
            mixed,
            foam,
            current,
        } = proxy;
        let handle = engine
            .find(Kind::Object, object)
            .map_err(anyhow::Error::msg)
            .context("missing fluid object")?;
        let kind = {
            let ob = engine.value(handle).map_err(anyhow::Error::msg)?;
            ObjectType::from_raw(ob.int("type") as i16).as_str()
        };
        match kind {
            "MESH" => {
                let has_foam = current
                    || surface
                        .scalars
                        .iter()
                        .any(|(key, _)| *key == "foam" || *key == "foam_density");
                let scalars = std::mem::take(&mut surface.scalars);
                let mesh = &surface.mesh;
                ensure!(
                    mesh.vertex_count() <= i32::MAX as usize
                        && mesh.indices.len() <= i32::MAX as usize,
                    "mesh exceeds Blender index limits"
                );
                let face_count = mesh.triangle_count();
                let face_offsets = if face_count == 0 {
                    Vec::new()
                } else {
                    (0..=face_count).map(|i| (i * 3) as i32).collect()
                };
                let geometry = ba_core::dom::mesh::MeshGeometry {
                    positions: mesh.positions.clone(),
                    face_offsets,
                    corner_verts: bytemuck::cast_slice::<u32, i32>(&mesh.indices).to_vec(),
                    sharp_face: vec![false; face_count],
                    ..Default::default()
                };
                engine
                    .transaction(|engine| {
                        let target = engine.find(Kind::Object, object)?;
                        // Reconstructed fluid surfaces change vertex/face/corner counts
                        // every frame; drop incompatible prior-frame attributes (such as
                        // `custom_normal`, `velocity`, `flow_*`, `foam`) before uploading
                        // the new frame's attributes.
                        engine.mesh_replace_dropping_attrs(target, &geometry)?;
                        if mesh.indices.is_empty()
                            && engine
                                .mesh_attributes(target)?
                                .iter()
                                .any(|attr| attr.name == "custom_normal")
                        {
                            engine.mesh_attribute_remove(target, "custom_normal")?;
                        }
                        if !mesh.positions.is_empty() {
                            upload_proxy_attributes(
                                engine, target, mesh, &scalars, time, mixed, foam, has_foam,
                            )?;
                        }
                        if layer == Layer::Liquid {
                            let _ =
                                crate::native_physics_bake_ops::fluid::playback::sync_ballistic_pointcloud(
                                    engine,
                                    object,
                                    &spheres,
                                    &sphere_scalars,
                                    mixed,
                                    foam,
                                )?;
                        }
                        Ok(())
                    })
                    .map_err(anyhow::Error::msg)?;
                Ok(())
            }
            "POINTCLOUD" if layer == Layer::Spray => {
                let mesh = &surface.mesh;
                ensure!(
                    mesh.indices.is_empty() && mesh.vertex_count() <= i32::MAX as usize,
                    "invalid spray point cloud '{object}'"
                );
                let axes = if !mesh.positions.is_empty()
                    && let (Some((_, radii)), Some((_, kinds))) = (
                        surface.scalars.iter().find(|v| v.0 == "radius"),
                        surface.scalars.iter().find(|v| v.0 == "kind"),
                    ) {
                    let radii = surface
                        .scalars
                        .iter()
                        .find(|v| v.0 == "film_radius")
                        .map_or(radii, |v| &v.1);
                    let limits = surface.scalars.iter().find(|v| v.0 == "wall_limit");
                    let mut out = Vec::with_capacity(mesh.vertex_count());
                    for ((&r, &kind), &v) in radii.iter().zip(kinds).zip(&mesh.velocities) {
                        let speed = glam::Vec3::from(v).length();
                        let cap = limits.map_or(f32::MAX, |v| v.1[out.len()]);
                        out.push(droplet_axes(r, kind, speed, cap));
                    }
                    Some(out)
                } else {
                    None
                };
                let scalar_refs: Vec<(&str, &[f32])> = surface
                    .scalars
                    .iter()
                    .map(|(name, values)| (*name, values.as_slice()))
                    .collect();
                engine
                    .pointcloud_upload(
                        handle,
                        &mesh.positions,
                        &mesh.velocities,
                        &scalar_refs,
                        axes.as_deref(),
                    )
                    .map_err(anyhow::Error::msg)?;
                Ok(())
            }
            _ => anyhow::bail!("invalid fluid object"),
        }
    }

    /// Restore the scene checkpoint captured before binding this frame.
    pub fn finish(mut self, engine: &mut NativeEngine) -> Result<(), ba_core::engine_abi::CommandError> {
        if let Some(cp) = self.checkpoint.take() {
            engine.restore(&cp).map_err(|e| {
                ba_core::engine_abi::CommandError::new(
                    ba_core::engine_abi::ErrorCode::InvalidState,
                    format!("Restoring fluid playback: {e}"),
                )
            })?;
        }
        self.temp_dirs.clear();
        Ok(())
    }
}

fn set_point_attr(
    engine: &mut NativeEngine,
    target: Handle,
    name: &str,
    ty: MeshAttributeType,
    values: &[f32],
) -> ba_core::dom::Result<()> {
    engine.mesh_attribute_set(
        target,
        name,
        MeshAttributeDomain::Point,
        ty,
        MeshAttributeValues::Floats(values),
    )
}

#[allow(clippy::too_many_arguments)]
fn upload_proxy_attributes(
    engine: &mut NativeEngine,
    target: Handle,
    mesh: &ba_fluid_gpu::mesher::FluidMesh,
    scalars: &[(&'static str, Vec<f32>)],
    time: f32,
    mixed: bool,
    foam: bool,
    has_foam: bool,
) -> ba_core::dom::Result<()> {
    use ba_core::dom::ShimError;
    use glam::Vec3;

    if !mesh.indices.is_empty() {
        let count = mesh.vertex_count();
        let mut bending = vec![0_f32; count];
        for tri in mesh.indices.as_chunks::<3>().0 {
            let ix = tri.map(|i| i as usize);
            for (a, b) in [(ix[0], ix[1]), (ix[1], ix[2]), (ix[2], ix[0])] {
                let angle = 1. - Vec3::from(mesh.normals[a]).dot(Vec3::from(mesh.normals[b]));
                bending[a] = bending[a].max(angle);
                bending[b] = bending[b].max(angle);
            }
        }
        let period = 0.095_f32;
        let t = (time / period).fract();
        let alpha = 0.5 + 0.5 * (std::f32::consts::TAU * t).cos();
        let mut ripple = Vec::with_capacity(count);
        let mut legacy_foam = if has_foam {
            Vec::new()
        } else {
            Vec::with_capacity(count)
        };
        for (i, &angle) in bending.iter().enumerate() {
            let speed = Vec3::from(mesh.velocities[i]).length();
            let bend = (3. * angle).clamp(0., 1.);
            let energy = (speed / (speed + 0.5)).clamp(0., 1.);
            ripple.push((0.035 + energy * (0.7 + 0.45 * bend)).min(1.));
            if !has_foam {
                legacy_foam.push((bend * energy * (mesh.normals[i][2] * 1.2 + 0.13)).clamp(0., 1.));
            }
        }
        let mut coords = Vec::with_capacity(count);
        for (name, phase) in [("flow_a", t), ("flow_b", (t + 0.5).fract())] {
            let dt = (phase - 0.5) * period;
            coords.clear();
            for (p, v) in mesh.positions.iter().zip(&mesh.velocities) {
                coords.push((Vec3::from(*p) - dt * Vec3::from(*v)).to_array());
            }
            set_point_attr(
                engine,
                target,
                name,
                MeshAttributeType::FloatVector,
                coords.as_flattened(),
            )?;
        }
        set_point_attr(
            engine,
            target,
            "flow_mix",
            MeshAttributeType::Float,
            &vec![alpha; count],
        )?;
        set_point_attr(engine, target, "ripple", MeshAttributeType::Float, &ripple)?;
        if !has_foam {
            set_point_attr(
                engine,
                target,
                "foam",
                MeshAttributeType::Float,
                &legacy_foam,
            )?;
        }
        set_point_attr(
            engine,
            target,
            "custom_normal",
            MeshAttributeType::FloatVector,
            mesh.normals.as_flattened(),
        )?;
    }

    set_point_attr(
        engine,
        target,
        "velocity",
        MeshAttributeType::FloatVector,
        mesh.velocities.as_flattened(),
    )?;

    if let (Some((_, radii)), Some((_, kinds))) = (
        scalars.iter().find(|v| v.0 == "radius"),
        scalars.iter().find(|v| v.0 == "kind"),
    ) {
        let radii = scalars
            .iter()
            .find(|v| v.0 == "film_radius")
            .map_or(radii, |v| &v.1);
        let limits = scalars.iter().find(|v| v.0 == "wall_limit");
        let mut axes = Vec::with_capacity(mesh.vertex_count());
        for ((&r, &kind), &v) in radii.iter().zip(kinds).zip(&mesh.velocities) {
            let speed = Vec3::from(v).length();
            let cap = limits.map_or(f32::MAX, |v| v.1[axes.len()]);
            axes.push(droplet_axes(r, kind, speed, cap));
        }
        set_point_attr(
            engine,
            target,
            "drop_axes",
            MeshAttributeType::FloatVector,
            axes.as_flattened(),
        )?;
    }

    let mut columns: BTreeMap<&'static str, &[f32]> = BTreeMap::new();
    for (name, values) in scalars {
        columns.entry(*name).or_insert(values.as_slice());
    }
    let is_channel = |name: &str| {
        matches!(
            name,
            "mix_color_r"
                | "mix_color_g"
                | "mix_color_b"
                | "mix_absorption_r"
                | "mix_absorption_g"
                | "mix_absorption_b"
        )
    };
    let mut written: BTreeSet<&str> = BTreeSet::new();
    if !mesh.indices.is_empty() && !has_foam {
        written.insert("foam");
    }
    for (&key, &values) in &columns {
        if is_channel(key) {
            continue;
        }
        if !mixed && key.starts_with("mix_") {
            continue;
        }
        if !foam && matches!(key, "foam_density" | "foam_edge" | "foam_age") {
            continue;
        }
        if written.insert(key) {
            set_point_attr(engine, target, key, MeshAttributeType::Float, values)?;
        }
    }
    if mixed {
        for (attr_name, channels) in [
            ("mix_color", ["mix_color_r", "mix_color_g", "mix_color_b"]),
            (
                "mix_absorption",
                ["mix_absorption_r", "mix_absorption_g", "mix_absorption_b"],
            ),
        ] {
            let present = channels
                .iter()
                .filter(|c| columns.contains_key(*c))
                .count();
            if present == 0 || written.contains(attr_name) {
                continue;
            }
            if present != 3 {
                return Err(ShimError::value(format!(
                    "incomplete scalar channels for '{attr_name}'"
                )));
            }
            let (r, g, b) = (
                columns[channels[0]],
                columns[channels[1]],
                columns[channels[2]],
            );
            if r.len() != g.len() || r.len() != b.len() {
                return Err(ShimError::value(format!(
                    "mismatched scalar channel lengths for '{attr_name}'"
                )));
            }
            let mut rgb = Vec::with_capacity(r.len() * 3);
            for i in 0..r.len() {
                rgb.extend_from_slice(&[r[i], g[i], b[i]]);
            }
            written.insert(attr_name);
            set_point_attr(
                engine,
                target,
                attr_name,
                MeshAttributeType::FloatVector,
                &rgb,
            )?;
        }
    }
    if foam {
        for (source, alias) in [("foam_density", "foam"), ("foam_edge", "edge_foam")] {
            if columns.contains_key(alias) || written.contains(alias) {
                continue;
            }
            if let Some(&values) = columns.get(source) {
                written.insert(alias);
                set_point_attr(engine, target, alias, MeshAttributeType::Float, values)?;
            }
        }
    }
    Ok(())
}

#[test]
fn solver_frames_are_positive_and_explicit() {
    for invalid in ["null", "[]", "[0]", "[1,-1]", "[1.5]", "[2147483648]"] {
        assert!(frame_map(invalid).is_err(), "{invalid}");
    }
    let track = Source {
        managed: false,
        name: "Pour".into(),
        raw: "//take".into(),
        layer: Layer::Liquid,
        timing: None,
        frames: Some(frame_map("[7,7,2]").unwrap()),
    };
    for frame in [i32::MIN, -1, 0, 4] {
        assert!(track.sample_frame(frame).is_err());
    }
    assert_eq!(track.sample_frame(3).unwrap(), 2);
}

#[test]
fn proxy_layers_are_typed() {
    for layer in [
        Layer::Liquid,
        Layer::Spray,
        Layer::Wetting,
        Layer::ThinFilm,
        Layer::ShallowWater,
    ] {
        assert_eq!(proxy_layer("MESH", Some(layer.name())).unwrap(), layer);
    }
    assert_eq!(proxy_layer("MESH", None).unwrap(), Layer::Liquid);
    assert_eq!(
        proxy_layer("POINTCLOUD", Some("foam")).unwrap(),
        Layer::Spray
    );
    assert!(proxy_layer("POINTCLOUD", Some("wetting")).is_err());
    assert!(proxy_layer("MESH", Some("vdb")).is_err());
    assert!(proxy_layer("MESH", Some("bogus")).is_err());
}

#[test]
fn staging_accounting_accepts_worker_sized_payloads() {
    let sample = |bytes| Sample {
        number: 1,
        data: Some(0..bytes),
        scalars: None,
    };
    let file = crate::farm_abi::WORKER_FILE_BYTES as usize;
    let scratch = crate::farm_abi::WORKER_SCRATCH_BYTES as usize;
    let mut peak = Scratch::default();
    // The farm ABI only defines the worker capacities; local accounting accepts larger payloads.
    peak.include(Layer::Vdb, None, &sample(file + 1)).unwrap();
    let index = 0..200;
    let mut fields = sample(file);
    fields.scalars = Some(0..file + 1);
    peak.include(Layer::Liquid, Some(&index), &fields).unwrap();
    fields.scalars = Some(0..100);
    for _ in 0..10 {
        peak.include(Layer::Liquid, Some(&index), &fields).unwrap();
    }
    let big = scratch / 4 + 1;
    let mut volumes = Scratch::default();
    for _ in 0..4 {
        volumes.include(Layer::Vdb, None, &sample(big)).unwrap();
    }
    // Overflowing the sample byte totals is still refused.
    let huge = || Sample {
        number: 1,
        data: Some(0..usize::MAX),
        scalars: None,
    };
    let mut overflow = Scratch::default();
    overflow.include(Layer::Vdb, None, &huge()).unwrap();
    assert_eq!(
        overflow.include(Layer::Vdb, None, &huge())
            .unwrap_err()
            .to_string(),
        TOO_LARGE
    );
}

#[test]
fn oversized_vdb_accounting_is_accepted() {
    let file = crate::farm_abi::WORKER_FILE_BYTES as usize;
    let sample = Sample {
        number: 1,
        data: Some(0..file + 1),
        scalars: None,
    };
    let mut peak = Scratch::default();
    peak.include(Layer::Vdb, None, &sample).unwrap();
    assert_eq!(peak.volumes, (file + 1) as u64);
}

#[test]
fn bind_restores_checkpoint_when_later_track_fails() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let bfluid_path = root.join("frame_0001.bfluid");
    let frame_data = ba_fluid_gpu::export::BfluidFrame {
        frame: 1,
        mesh: ba_fluid_gpu::mesher::FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            active_cells: 1,
            vertex_overflow: false,
            triangle_overflow: false,
            extract_ms: 0.0,
        },
        whitewater: vec![],
    };
    ba_fluid_gpu::export::write_bfluid_file(&bfluid_path, &frame_data).unwrap();
    let vdb_path = root.join("smoke.vdb");
    fs::write(&vdb_path, [32u8, 66, 68, 86, 0, 0, 0, 0]).unwrap();

    let mut engine = NativeEngine::from_bytes(
        &ba_core::dom::ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap(),
    )
    .unwrap();
    let before = engine.exact_save().to_vec();

    // Bundle::bind: track 1 uploads Cube, track 2 fails on VDB -> Cube must be restored.
    let bundle = Bundle::pack(
        b"BLENDER",
        &root,
        &root,
        vec![
            Source {
                managed: false,
                name: "Cube".into(),
                raw: bfluid_path.to_string_lossy().into_owned(),
                layer: Layer::Liquid,
                timing: None,
                frames: None,
            },
            Source {
                managed: false,
                name: "Mist".into(),
                raw: vdb_path.to_string_lossy().into_owned(),
                layer: Layer::Vdb,
                timing: None,
                frames: None,
            },
        ],
        vec![],
        vec![],
        vec![],
        &[1],
    )
    .unwrap();
    let scratch = tempfile::tempdir().unwrap();
    assert!(bundle.bind(&mut engine, 1, scratch.path()).is_err());
    assert_eq!(engine.exact_save(), before.as_slice());

    // Local::bind: track 1 uploads Cube, track 2 fails on missing object -> Cube restored.
    let local = Local {
        tracks: vec![
            (
                Source {
                    managed: false,
                    name: "Cube".into(),
                    raw: bfluid_path.to_string_lossy().into_owned(),
                    layer: Layer::Liquid,
                    timing: None,
                    frames: None,
                },
                Location {
                    path: bfluid_path.clone(),
                    dir: root.clone(),
                    direct: true,
                },
                None,
            ),
            (
                Source {
                    managed: false,
                    name: "MissingProxy".into(),
                    raw: bfluid_path.to_string_lossy().into_owned(),
                    layer: Layer::Liquid,
                    timing: None,
                    frames: None,
                },
                Location {
                    path: bfluid_path,
                    dir: root,
                    direct: true,
                },
                None,
            ),
        ],
        snow: vec![],
        liquid01: vec![],
    };
    assert!(local.bind(&mut engine, 1).is_err());
    assert_eq!(engine.exact_save(), before.as_slice());
}

#[test]
fn pointcloud_spray_proxy_binds_and_restores_natively() {
    use ba_fluid_gpu::{
        GpuWhitewater,
        export::{BfluidFrame, write_bfluid_bytes},
    };
    let mut eng = NativeEngine::new().unwrap();
    eng.file_reset(64, 64, 1, 24).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let legacy_dir = dir.path().join("spray_bfluid");
    std::fs::create_dir_all(&legacy_dir).unwrap();
    let drops = vec![
        GpuWhitewater {
            pos_life: [0.1, 0.2, 0.3, 0.6],
            vel_kind: [0.0, 0.0, 5.0, 0.0],
            meta: [0.02, 1.0, 0.0, 0.0],
        },
        GpuWhitewater {
            pos_life: [-0.3, 0.1, 0.4, 0.7],
            vel_kind: [1.0, 0.0, 0.0, 1.0],
            meta: [0.015, 1.0, 0.0, 0.0],
        },
    ];
    let spray_bytes = write_bfluid_bytes(&BfluidFrame {
        frame: 1,
        whitewater: drops.clone(),
        ..Default::default()
    })
    .unwrap();
    std::fs::write(legacy_dir.join("spray_0001.bfluid"), &spray_bytes).unwrap();

    let pc_data = eng.create(Kind::PointCloud, "SprayCloudData").unwrap();
    let pc_ob = eng.create_object("SprayCloud", Some(pc_data)).unwrap();
    eng.idprop_set(
        pc_ob,
        "baku_fluid_sequence_dir",
        serde_json::json!(legacy_dir.to_string_lossy()),
    )
    .unwrap();
    eng.idprop_set(pc_ob, "baku_fluid_layer", serde_json::json!("spray"))
        .unwrap();

    let local = Local::discover(&eng)
        .expect("discover pointcloud proxy")
        .expect("found local spray track");
    let bound = local.bind(&mut eng, 1).expect("bind POINTCLOUD spray proxy");
    assert_eq!(eng.pointcloud_point_count(pc_ob).unwrap(), 2);
    let attrs = eng.pointcloud_attribute_names(pc_ob).unwrap();
    for required in ["position", "velocity", "drop_axes", "radius", "kind"] {
        assert!(attrs.iter().any(|n| n == required), "missing {required}: {attrs:?}");
    }
    let eval = eng
        .evaluated_mesh_named("SprayCloud")
        .expect("bound POINTCLOUD evaluates to renderable geometry");
    assert!(!eval.triangles.is_empty());
    bound.finish(&mut eng).unwrap();
    assert_eq!(eng.pointcloud_point_count(pc_ob).unwrap(), 0);
}

#[test]
fn pointcloud_spray_proxy_emits_bapcld02_with_velocities() {
    use ba_fluid_gpu::{
        GpuWhitewater,
        export::{BfluidFrame, write_bfluid_bytes},
    };
    let mut eng = NativeEngine::new().unwrap();
    eng.file_reset(64, 64, 1, 24).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let legacy_dir = dir.path().join("spray_bfluid");
    std::fs::create_dir_all(&legacy_dir).unwrap();
    let drops = vec![
        GpuWhitewater {
            pos_life: [0.1, 0.2, 0.3, 0.6],
            vel_kind: [1.25, -2.5, 5.0, 0.0],
            meta: [0.02, 1.0, 0.0, 0.0],
        },
        GpuWhitewater {
            pos_life: [-0.3, 0.1, 0.4, 0.7],
            vel_kind: [-0.5, 0.75, 0.0, 1.0],
            meta: [0.01, 1.0, 0.0, 0.0],
        },
    ];
    let spray_bytes = write_bfluid_bytes(&BfluidFrame {
        frame: 1,
        whitewater: drops,
        ..Default::default()
    })
    .unwrap();
    std::fs::write(legacy_dir.join("spray_0001.bfluid"), &spray_bytes).unwrap();

    let pc_data = eng.create(Kind::PointCloud, "SprayCloudData").unwrap();
    let pc_ob = eng.create_object("SprayCloud", Some(pc_data)).unwrap();
    eng.idprop_set(
        pc_ob,
        "baku_fluid_sequence_dir",
        serde_json::json!(legacy_dir.to_string_lossy()),
    )
    .unwrap();
    eng.idprop_set(pc_ob, "baku_fluid_layer", serde_json::json!("spray"))
        .unwrap();

    let local = Local::discover(&eng)
        .expect("discover pointcloud proxy")
        .expect("found local spray track");
    let bound = local.bind(&mut eng, 1).expect("bind POINTCLOUD spray proxy");
    assert_eq!(eng.pointcloud_point_count(pc_ob).unwrap(), 2);

    let entity = eng.object_entity_id("SprayCloud").expect("spray entity id");
    let snapshot = eng.snapshot();
    let root = snapshot.root_record();
    let asset = ba_core::scene::ids(&snapshot, root.assets)
        .filter_map(|id| snapshot.asset(id))
        .find(|bytes| bytes.starts_with(b"BAPCLD02") && bytes.get(8..24) == Some(&entity[..]))
        .expect("BAPCLD02 asset for spray point cloud");

    fn take<'a>(rest: &mut &'a [u8], len: usize) -> &'a [u8] {
        let (head, tail) = rest
            .split_at_checked(len)
            .expect("truncated BAPCLD02 asset");
        *rest = tail;
        head
    }
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    };

    let mut rest = asset;
    assert_eq!(take(&mut rest, 8), b"BAPCLD02");
    assert_eq!(take(&mut rest, 16), &entity[..]);
    let _material = take(&mut rest, 16);
    let flags = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap());
    let count = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap());
    assert_eq!(count, 2);
    assert_ne!(flags & 4, 0, "expected BAPCLD02 velocity flag: {flags:#x}");
    let count = count as usize;
    let points = floats(take(&mut rest, count * 16));
    assert_eq!(points, vec![0.1, 0.2, 0.3, 0.02, -0.3, 0.1, 0.4, 0.01]);
    if flags & 2 != 0 {
        let _random = take(&mut rest, count * 4);
    }
    let velocities = floats(take(&mut rest, count * 12));
    assert_eq!(velocities, vec![1.25, -2.5, 5.0, -0.5, 0.75, 0.0]);
    let attr_count = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap());
    let mut attr_names = Vec::new();
    for _ in 0..attr_count {
        let name_len = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap()) as usize;
        let name = std::str::from_utf8(take(&mut rest, name_len)).unwrap().to_owned();
        let components = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap()) as usize;
        let _values = take(&mut rest, count * components * 4);
        attr_names.push((name, components));
    }
    assert!(rest.is_empty(), "trailing bytes in BAPCLD02 asset");
    assert!(
        attr_names.iter().all(|(name, _)| name != "velocity"),
        "velocity must use the BAPCLD02 velocity block, not extra attributes: {attr_names:?}"
    );

    bound.finish(&mut eng).unwrap();
    assert_eq!(eng.pointcloud_point_count(pc_ob).unwrap(), 0);
}

#[test]
fn external_vdb_volume_uses_vo_code_and_preflights_vdb_track() {
    use ba_blend::{Blend, Block};
    let mut engine = NativeEngine::from_bytes(
        &ba_core::dom::ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap(),
    )
    .unwrap();
    engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
    let mut raw = engine.document().as_bytes().to_vec();
    let base = Blend::parse(&raw).unwrap();
    let (dna, header) = (base.dna(), base.header());
    let ptr_sz = header.pointer_size;
    let vol_sdna = dna.find("Volume").unwrap();
    let vol_size = dna.structure(vol_sdna).unwrap().size;
    let free_old = base.blocks().iter().map(|b| b.old).max().unwrap_or(0) + 0x2000;
    let mut vol_payload = vec![0u8; vol_size];
    let id_sdna = dna.find("ID").unwrap();
    let id_name = dna.field(id_sdna, "name").unwrap();
    vol_payload[id_name.offset..id_name.offset + 7].copy_from_slice(b"VOSmoke");
    let fp_field = dna.field(vol_sdna, "filepath").unwrap();
    vol_payload[fp_field.offset..fp_field.offset + 11].copy_from_slice(b"//smoke.vdb");
    let vol_block = Block {
        code: [86, 79, 0, 0],
        old: free_old,
        sdna: vol_sdna,
        count: 1,
        len: vol_size,
        start: 0,
    };
    let mut inserted = vol_block.encode(header).unwrap();
    inserted.extend_from_slice(&vol_payload);
    // Retarget Cube object to Volume type (29) pointing at VOSmoke.
    let cube = base.objects().find(|o| o.name == "Cube").unwrap();
    let cube_start = base.block(cube.old).unwrap().start;
    let ob_sdna = dna.find("Object").unwrap();
    let (ob_type_off, ob_type_sz) = {
        let f = dna.field(ob_sdna, "type").unwrap();
        (f.offset, f.size)
    };
    let ob_data_off = dna.field(ob_sdna, "data").unwrap().offset;
    let insert_at = base.blocks().iter().find(|b| b.code == *b"DNA1").unwrap().start
        - header.block_size();
    raw[cube_start + ob_type_off..cube_start + ob_type_off + ob_type_sz]
        .copy_from_slice(&29u16.to_le_bytes()[..ob_type_sz]);
    raw[cube_start + ob_data_off..cube_start + ob_data_off + ptr_sz]
        .copy_from_slice(&free_old.to_le_bytes()[..ptr_sz]);
    raw.splice(insert_at..insert_at, inserted);
    let patched = NativeEngine::from_bytes(&raw).unwrap();
    let found = sources(&patched, true).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].layer, Layer::Vdb);
    assert_eq!(found[0].name, "Smoke");
    let err = Bundle::preflight(&patched, &[1]).unwrap_err();
    assert_eq!(err.reason, MISSING_DATA, "expected MISSING_DATA, got {err:?}");
}

#[test]
fn fluid_playback_replaces_topology_with_custom_normal() {
    let mut engine = NativeEngine::from_bytes(
        &ba_core::dom::ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()
        .unwrap(),
    )
    .unwrap();
    let cube = engine.find(Kind::Object, "Cube").unwrap();
    let cube_mesh = engine.ptr(cube, "data").unwrap().unwrap();
    // Seed a CORNER-domain custom_normal (24 corners on the factory cube) as if
    // produced by a prior split-normal / smooth-shading pass.
    let corner_count = engine.mesh_geometry(cube_mesh).unwrap().corner_verts.len();
    engine
        .mesh_attribute_set(
            cube,
            "custom_normal",
            MeshAttributeDomain::Corner,
            MeshAttributeType::FloatVector,
            MeshAttributeValues::Floats(&[0.0, 0.0, 1.0].repeat(corner_count)),
        )
        .unwrap();

    let make_proxy = |positions: Vec<[f32; 3]>, normals: Vec<[f32; 3]>, indices: Vec<u32>, t: f32| {
        let vcount = positions.len();
        Proxy {
            surface: Surface {
                mesh: ba_fluid_gpu::mesher::FluidMesh {
                    positions,
                    normals,
                    velocities: vec![[0.2, 0.0, 0.0]; vcount],
                    indices,
                    active_cells: 1,
                    vertex_overflow: false,
                    triangle_overflow: false,
                    extract_ms: 0.0,
                },
                scalars: Vec::new(),
            },
            spheres: Vec::new(),
            sphere_scalars: Vec::new(),
            time: t,
            mixed: false,
            foam: false,
            current: false,
        }
    };

    let mut bound = BoundFrame::begin(&engine);
    // Frame 1: 3 verts, 1 tri (replaces 8-vert/24-corner cube + CORNER custom_normal).
    bound
        .apply(
            &mut engine,
            "Cube",
            Layer::Liquid,
            make_proxy(
                vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                vec![[0.0, 0.0, 1.0]; 3],
                vec![0, 1, 2],
                0.0,
            ),
        )
        .expect("frame 1 fluid playback must drop stale CORNER custom_normal");

    // Frame 2: 4 verts, 2 tris (replaces Frame 1's POINT custom_normal + flow/velocity/foam).
    bound
        .apply(
            &mut engine,
            "Cube",
            Layer::Liquid,
            make_proxy(
                vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                vec![[0.0, 1.0, 0.0]; 4],
                vec![0, 1, 2, 0, 2, 3],
                1.0 / 24.0,
            ),
        )
        .expect("frame 2 fluid playback must replace POINT custom_normal on topology change");

    let geom2 = engine.mesh_geometry(cube_mesh).unwrap();
    assert_eq!(geom2.positions.len(), 4);
    assert_eq!(geom2.corner_verts.len(), 6);
    let norms2 = engine
        .foreach_get_floats(cube_mesh, "attributes", "custom_normal", 3)
        .unwrap();
    assert_eq!(norms2, [0.0, 1.0, 0.0].repeat(4));

    // Frame 3: empty 0-vert frame clears cleanly without domain-count error.
    bound
        .apply(
            &mut engine,
            "Cube",
            Layer::Liquid,
            make_proxy(vec![], vec![], vec![], 2.0 / 24.0),
        )
        .expect("frame 3 empty fluid playback");
    assert_eq!(engine.mesh_geometry(cube_mesh).unwrap().positions.len(), 0);
    bound.finish(&mut engine).unwrap();
}

#[test]
fn liquid_proxy_emits_ballistic_spheres_as_native_pointcloud_and_restores() {
    use ba_fluid_gpu::{
        CacheCompression,
        config::FoamConfig,
        export::{BfluidFrame, BfluidWriteOptions, read_bfluid_bytes, write_bfluid_v2_bytes},
        mesher::{BALLISTIC_SPHERE_TRIANGLES, BALLISTIC_SPHERE_VERTICES, BallisticSphere, FluidMesh},
        sequence::encode_scalars_v2_bytes,
    };

    let dir = tempfile::tempdir().unwrap();
    let spheres = [
        BallisticSphere {
            centre: [1.5, -0.25, 0.75],
            radius: 0.125,
            velocity: [0.5, -1.25, 2.0],
        },
        BallisticSphere {
            centre: [-0.5, 0.75, 1.25],
            radius: 0.25,
            velocity: [-0.75, 0.5, -0.25],
        },
    ];
    let frame1_mesh = FluidMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        velocities: vec![[0.25, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.75]],
        indices: vec![0, 1, 2],
        active_cells: 1,
        ..Default::default()
    };
    let frame1_bytes = write_bfluid_v2_bytes(
        &BfluidFrame {
            frame: 1,
            mesh: frame1_mesh,
            whitewater: Vec::new(),
        },
        &spheres,
        &BfluidWriteOptions::lossless(),
    )
    .unwrap();
    let frame2_bytes = write_bfluid_v2_bytes(
        &BfluidFrame {
            frame: 2,
            mesh: FluidMesh {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                velocities: vec![[0.0; 3]; 3],
                indices: vec![0, 1, 2],
                active_cells: 1,
                ..Default::default()
            },
            whitewater: Vec::new(),
        },
        &[],
        &BfluidWriteOptions::lossless(),
    )
    .unwrap();
    let frame1_scalars = encode_scalars_v2_bytes(
        1,
        3 + spheres.len(),
        &[
            ("foam_density", vec![0.125, 0.25, 0.375, 0.5, 0.75]),
            ("foam_edge", vec![0.0625, 0.1875, 0.3125, 0.4375, 0.6875]),
            ("foam_age", vec![0.03125, 0.15625, 0.28125, 0.40625, 0.65625]),
        ],
        CacheCompression::Lossless,
    )
    .unwrap();
    let frame2_scalars = encode_scalars_v2_bytes(
        2,
        3,
        &[
            ("foam_density", vec![0.5, 0.625, 0.75]),
            ("foam_edge", vec![0.4375, 0.5625, 0.6875]),
            ("foam_age", vec![0.40625, 0.53125, 0.65625]),
        ],
        CacheCompression::Lossless,
    )
    .unwrap();
    fs::write(dir.path().join("frame_0001.bfluid"), &frame1_bytes).unwrap();
    fs::write(dir.path().join("frame_0002.bfluid"), &frame2_bytes).unwrap();
    fs::write(dir.path().join("frame_0001.scalars"), &frame1_scalars).unwrap();
    fs::write(dir.path().join("frame_0002.scalars"), &frame2_scalars).unwrap();
    let manifest = serde_json::json!({
        "version": 9,
        "recipe": "liquid-ballistic-pointcloud-fixture",
        "frame_start": 1,
        "frame_end": 2,
        "output": {
            "layers": ["liquid"],
            "preroll": 0,
            "stride": 1,
            "include_velocity": true,
            "no_mesh": false,
            "sidecar": null,
            "compression": "lossless",
        },
        "fps": 24.0,
        "resolution": [64, 64, 64],
        "domain_min": [0.0, 0.0, 0.0],
        "domain_max": [1.0, 1.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "foam": serde_json::to_value(FoamConfig::default()).unwrap(),
        "layers": {
            "liquid": [
                {
                    "frame": 1,
                    "vertices": 3 + spheres.len() * BALLISTIC_SPHERE_VERTICES,
                    "triangles": 1 + spheres.len() * BALLISTIC_SPHERE_TRIANGLES,
                    "bytes": frame1_bytes.len(),
                    "blake3": blake3::hash(&frame1_bytes).to_hex().to_string(),
                    "scalars": {
                        "bytes": frame1_scalars.len(),
                        "blake3": blake3::hash(&frame1_scalars).to_hex().to_string(),
                    },
                },
                {
                    "frame": 2,
                    "vertices": 3,
                    "triangles": 1,
                    "bytes": frame2_bytes.len(),
                    "blake3": blake3::hash(&frame2_bytes).to_hex().to_string(),
                    "scalars": {
                        "bytes": frame2_scalars.len(),
                        "blake3": blake3::hash(&frame2_scalars).to_hex().to_string(),
                    },
                },
            ],
        },
    });
    let sequence: Sequence = serde_json::from_value(manifest).unwrap();
    sequence.seal(dir.path()).unwrap();

    // Mesh-only callers still receive the expanded icosphere geometry.
    let expanded = read_bfluid_bytes(&frame1_bytes).unwrap();
    assert_eq!(
        expanded.mesh.vertex_count(),
        3 + 2 * BALLISTIC_SPHERE_VERTICES
    );
    assert_eq!(expanded.mesh.vertex_count(), 87);
    assert_eq!(
        expanded.mesh.triangle_count(),
        1 + 2 * BALLISTIC_SPHERE_TRIANGLES
    );

    let mut eng = NativeEngine::new().unwrap();
    eng.file_reset(64, 64, 1, 24).unwrap();

    let material = eng.create(Kind::Material, "LiquidProxyMat").unwrap();
    eng.enable_nodes(material).unwrap();
    let tree = eng.node_tree(material).unwrap().unwrap();
    let attribute = eng
        .create_node(tree, "ShaderNodeAttribute", "Foam Density")
        .unwrap();
    let color = eng
        .create_output_socket(attribute, "NodeSocketColor", "Color", "Color")
        .unwrap();
    eng.set_str(attribute, "attribute_name", "foam_density")
        .unwrap();
    let shader = eng
        .nodes(tree)
        .unwrap()
        .into_iter()
        .find(|&n| eng.value(n).unwrap().string("idname") == "ShaderNodeBsdfPrincipled")
        .expect("default Principled shader");
    let base_color = eng.find_socket(shader, "Base Color").unwrap();
    eng.create_link(tree, attribute, color, shader, base_color)
        .unwrap();

    let proxy_mesh = eng.create(Kind::Mesh, "LiquidProxyMesh").unwrap();
    eng.append_material(proxy_mesh, material).unwrap();
    let proxy = eng.create_object("LiquidProxy", Some(proxy_mesh)).unwrap();
    eng.set_vec(proxy, "location", &[1.0, 2.0, 3.0]).unwrap();
    eng.idprop_set(
        proxy,
        "baku_fluid_sequence_dir",
        serde_json::json!(dir.path().to_string_lossy()),
    )
    .unwrap();

    let local = Local::discover(&eng)
        .expect("discover liquid proxy")
        .expect("found local liquid track");
    let bound = local.bind(&mut eng, 1).expect("bind liquid proxy frame 1");

    let geom = eng.mesh_geometry(proxy_mesh).unwrap();
    assert_eq!(
        geom.positions.len(),
        3,
        "ballistic spheres must not expand into the MC surface mesh"
    );
    assert_eq!(geom.corner_verts.len(), 3, "exactly one MC triangle");

    let drops = eng
        .find(Kind::Object, "LiquidProxy.drops")
        .expect("liquid proxy emits ballistic drops pointcloud");
    let kind = ObjectType::from_raw(eng.value(drops).unwrap().int("type") as i16);
    assert_eq!(kind.as_str(), "POINTCLOUD");
    assert_eq!(eng.pointcloud_point_count(drops).unwrap(), 2);
    let proxy_slots = eng.material_slots(proxy).unwrap();
    let drop_slots = eng.material_slots(drops).unwrap();
    assert_eq!(proxy_slots.first().copied().flatten(), Some(material));
    assert_eq!(drop_slots.first().copied().flatten(), Some(material));
    assert_eq!(proxy_slots[0], drop_slots[0]);
    assert_eq!(eng.ptr(drops, "parent").unwrap(), Some(proxy));
    assert_eq!(
        eng.get_json(drops, "location").unwrap(),
        serde_json::json!([0.0, 0.0, 0.0])
    );

    let proxy_entity = eng
        .object_entity_id("LiquidProxy")
        .expect("proxy entity id");
    let entity = eng
        .object_entity_id("LiquidProxy.drops")
        .expect("drops entity id");
    let snapshot = eng.snapshot();
    assert_eq!(
        snapshot.entity(entity).unwrap().transform,
        snapshot.entity(proxy_entity).unwrap().transform
    );
    let root = snapshot.root_record();
    assert!(
        ba_core::scene::ids(&snapshot, root.assets)
            .filter_map(|id| snapshot.asset(id))
            .all(|bytes| !(bytes.starts_with(b"BAPCLD02") && bytes.get(8..24) == Some(&entity[..]))),
        "ballistic drops must use closed smooth BAINST01 instances, not single-sided BAPCLD02"
    );
    let asset = ba_core::scene::ids(&snapshot, root.assets)
        .filter_map(|id| snapshot.asset(id))
        .find(|bytes| bytes.starts_with(b"BAINST01") && bytes.get(8..24) == Some(&entity[..]))
        .expect("BAINST01 asset for ballistic drops instance cloud");

    fn take<'a>(rest: &mut &'a [u8], len: usize) -> &'a [u8] {
        let (head, tail) = rest
            .split_at_checked(len)
            .expect("truncated BAINST01 asset");
        *rest = tail;
        head
    }
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    };

    let mut rest = asset;
    assert_eq!(take(&mut rest, 8), b"BAINST01");
    assert_eq!(take(&mut rest, 16), &entity[..]);
    let proto_geom_id: [u8; 16] = take(&mut rest, 16).try_into().unwrap();
    let proto_mesh = snapshot
        .mesh(proto_geom_id)
        .expect("shared smooth sphere prototype mesh in BSG1");
    assert_eq!(
        proto_mesh.vertices as usize,
        ba_fluid_gpu::mesher::SMOOTH_BALLISTIC_SPHERE_VERTICES
    );
    assert_eq!(
        proto_mesh.triangles as usize,
        ba_fluid_gpu::mesher::SMOOTH_BALLISTIC_SPHERE_TRIANGLES
    );
    assert_eq!(
        proto_mesh.flags, 0,
        "prototype uses smooth per-vertex analytical normals, not corner normals"
    );
    let proxy_geom_id = snapshot.entity(proxy_entity).unwrap().geometry;
    let proxy_bsg_mesh = snapshot.mesh(proxy_geom_id).unwrap();
    assert_eq!(
        snapshot.bytes(proto_mesh.slots),
        snapshot.bytes(proxy_bsg_mesh.slots),
        "prototype instance binding must share the liquid material slot"
    );
    let tri_flags = snapshot.bytes(proto_mesh.tri_flags).unwrap();
    assert!(tri_flags.iter().all(|&f| f == 1), "all prototype faces smooth");
    let proto_pos = floats(snapshot.bytes(proto_mesh.positions).unwrap());
    let proto_nrm = floats(snapshot.bytes(proto_mesh.normals).unwrap());
    assert_eq!(proto_pos.len(), proto_nrm.len());
    for (p, n) in proto_pos.iter().zip(&proto_nrm) {
        assert!((p - n).abs() < 1e-6, "expected exact radial normal: {p} vs {n}");
    }
    let render_view = ba_core::cycles_live::render_view(&snapshot).unwrap();
    assert_eq!(
        render_view.entity(entity).unwrap().geometry,
        [0; 16],
        "render_view must detach carrier geometry to prevent a stray sphere at the origin"
    );
    assert!(render_view.mesh(proto_geom_id).is_some());

    let flags = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap());
    let count = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap());
    assert_eq!(count, 2);
    assert_ne!(flags & 4, 0, "expected BAINST01 velocity flag: {flags:#x}");
    assert_ne!(flags & 8, 0, "expected BAINST01 attrs flag: {flags:#x}");
    let count = count as usize;
    let transforms = floats(take(&mut rest, count * 48));
    let expected_transforms: Vec<f32> = spheres
        .iter()
        .flat_map(|sphere| {
            let r = sphere.smooth_instance_radius();
            let [x, y, z] = sphere.centre;
            [r, 0.0, 0.0, x, 0.0, r, 0.0, y, 0.0, 0.0, r, z]
        })
        .collect();
    assert_eq!(transforms, expected_transforms);
    if flags & 1 != 0 {
        let _random_ids = take(&mut rest, count * 4);
    }
    if flags & 2 != 0 {
        let _colors = take(&mut rest, count * 16);
    }
    let velocities = floats(take(&mut rest, count * 12));
    let expected_velocities: Vec<f32> = spheres
        .iter()
        .flat_map(|sphere| sphere.velocity)
        .collect();
    assert_eq!(velocities, expected_velocities);
    let attr_count = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap());
    let mut attrs = BTreeMap::new();
    for _ in 0..attr_count {
        let name_len = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap()) as usize;
        let name = std::str::from_utf8(take(&mut rest, name_len))
            .unwrap()
            .to_owned();
        let components = u32::from_le_bytes(take(&mut rest, 4).try_into().unwrap());
        let values = floats(take(&mut rest, count * components as usize * 4));
        attrs.insert(name, (components, values));
    }
    assert!(rest.is_empty(), "trailing bytes in BAINST01 asset");
    for (name, expected) in [
        ("foam_density", [0.5_f32, 0.75]),
        ("foam_edge", [0.4375_f32, 0.6875]),
        ("foam_age", [0.40625_f32, 0.65625]),
        (".cycles.attr.foam_density", [0.5_f32, 0.75]),
    ] {
        let (components, values) = attrs.get(name).unwrap_or_else(|| {
            panic!(
                "missing BAINST01 attribute {name}: {:?}",
                attrs.keys().collect::<Vec<_>>()
            )
        });
        assert_eq!(*components, 1, "{name}");
        assert_eq!(values.as_slice(), expected.as_slice(), "{name}");
    }

    bound.finish(&mut eng).unwrap();
    assert!(
        eng.find(Kind::Object, "LiquidProxy.drops").is_err(),
        "drops object must be removed on restore"
    );
    assert!(
        eng.items(Kind::PointCloud).is_empty(),
        "orphan PointCloud datablock remained after restore"
    );
    assert!(
        eng.find(Kind::Mesh, ba_fluid_gpu::mesher::BALLISTIC_SPHERE_PROTO_MESH)
            .is_err(),
        "orphan ballistic sphere prototype mesh remained after restore"
    );

    let bound = local.bind(&mut eng, 2).expect("bind liquid proxy frame 2");
    assert!(
        eng.find(Kind::Object, "LiquidProxy.drops").is_err(),
        "frame without ballistic spheres must not create a drops object"
    );
    bound.finish(&mut eng).unwrap();
}
