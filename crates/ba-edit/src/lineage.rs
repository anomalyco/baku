//! Shot sources are working files, not timeline revisions. Keep their pins beside
//! the journal; only an author save (or the first render) can advance a pin.
//! Never elect a source by mtime, directory order or a stale scene's render.
use crate::{
    PROJECT_SCHEMA, Project, SCHEMA,
    takes::{component, relative},
};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, Read, Write},
    path::{Component, Path, PathBuf},
};

mod lease;
pub use lease::{CheckedOut, EditLease};
use std::sync::Arc;

const LIMIT: usize = 16 << 20;
const INDEX: &str = ".baku-edit/lineage.json";

#[derive(Clone, Debug, Default)]
pub struct Inputs {
    pub libraries: Vec<PathBuf>,
    pub caches: Vec<Fluid>,
}

#[derive(Clone, Debug)]
pub struct Fluid {
    pub path: PathBuf,
    pub spray: bool,
    pub frames: Vec<i32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Cache {
    dir: String,
    #[serde(default)]
    through: Option<i64>,
    frames: BTreeMap<String, String>,
    expected: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recipe: Option<Recipe>,
}

// A recipe is data, never an entry point. Capture its content at author time,
// so deleting a whole cache doesn't delete the only way to rebuild it.
const FLUID_LIMIT: u64 = 512 << 20;
const CHUNK: usize = 64 << 10;

// Older journals carry canonical JSON inline. Keep that representation for
// small recipes; mesh-sized recipes are pinned by their original bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Recipe {
    #[serde(default, skip_serializing_if = "Value::is_null")]
    config: Value,
    blake3: String,
}

impl Recipe {
    fn path(project: &Project, dir: &str) -> Result<Option<PathBuf>> {
        let mut path = checked(project, &format!("{dir}/recipe.json"))?;
        if !path.try_exists()? {
            path = checked(project, &format!("{dir}/baku.recipe.json"))?;
        }
        if !path.try_exists()? {
            return Ok(None);
        }
        Ok(Some(path))
    }

    fn capture(project: &Project, path: &Path, pin: bool) -> Result<Option<Self>> {
        let mut stage = None;
        let recipe = project.with_file(path, FLUID_LIMIT, |input| {
            if input.limit() <= 1 << 20 {
                let mut reader = BufReader::with_capacity(CHUNK, input);
                let config = serde_json::from_reader(&mut reader).unwrap_or_default();
                std::io::copy(&mut reader, &mut std::io::sink())?;
                return Ok(if safe_recipe(&config) {
                    Some(Self {
                        blake3: crate::blob::content_id(&config)?,
                        config,
                    })
                } else {
                    None
                });
            }
            if pin {
                stage = Some(tempfile::NamedTempFile::new_in(checked(
                    project,
                    ".baku-edit",
                )?)?);
            }
            let (shape, blake3) =
                fluid_json::<Shape>(input, stage.as_mut().map(|t| t.as_file_mut()))?;
            Ok((shape == Shape::Liquid).then_some(Self {
                config: Value::Null,
                blake3,
            }))
        })?;
        if let (Some(file), Some(recipe)) = (stage, &recipe) {
            // Publish only after with_file has revalidated the source handle.
            let target = checked(project, &recipe.name())?;
            file.as_file().sync_all()?;
            match file.persist_noclobber(target) {
                Ok(_) => ba_frames::sync_dir(&project.state)?,
                Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                    ensure!(
                        digest(project, &recipe.name())? == recipe.blake3,
                        "recipe store conflict"
                    );
                }
                Err(e) => return Err(e.error.into()),
            }
        }
        Ok(recipe)
    }

    fn name(&self) -> String {
        format!(".baku-edit/recipe-{}.json", self.blake3)
    }

    // Only a real cache repair needs to materialize the mesh. Never pass
    // unverified bytes or output paths from a project into the solver.
    fn load(mut self, project: &Project) -> Result<Self> {
        let hash = if self.config.is_null() {
            blake3::Hash::from_hex(&self.blake3)?;
            let (config, hash) =
                project.with_file(&checked(project, &self.name())?, FLUID_LIMIT, |input| {
                    fluid_json(input, None)
                })?;
            self.config = config;
            hash
        } else {
            crate::blob::content_id(&self.config)?
        };
        ensure!(
            hash == self.blake3 && safe_recipe(&self.config),
            "invalid pinned fluid recipe"
        );
        Ok(self)
    }
}

// Hash the same bytes that supplied the timing, including unknown fields
// (often inline colliders) and any trailing bytes of a malformed manifest.
fn fluid_json<T: serde::de::DeserializeOwned + Default>(
    input: impl Read,
    stage: Option<&mut File>,
) -> Result<(T, String)> {
    struct Hashing<'a, R>(R, blake3::Hasher, Option<&'a mut File>);
    impl<R: Read> Read for Hashing<'_, R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.read(buf)?;
            self.1.update(&buf[..n]);
            if let Some(file) = &mut self.2 {
                file.write_all(&buf[..n])?;
            }
            Ok(n)
        }
    }
    let mut reader = BufReader::with_capacity(CHUNK, Hashing(input, blake3::Hasher::new(), stage));
    let doc = match serde_json::from_reader(&mut reader) {
        Err(e) if e.is_io() => return Err(e.into()),
        result => result.unwrap_or_default(),
    };
    std::io::copy(&mut reader, &mut std::io::sink())?;
    Ok((doc, reader.get_ref().1.finalize().to_string()))
}
#[derive(Default, Deserialize)]
struct Timing {
    sequence: Option<Box<Timing>>,
    frame_start: Option<i64>,
    frame_end: Option<i64>,
    output: Option<Output>,
}

#[derive(Deserialize)]
struct Output {
    stride: Option<i64>,
}

// Apply the same output-free policy to an inline Value and a stream. Keep
// only the type of the current value, never arrays of collider vertices.
#[derive(Default, PartialEq)]
enum Shape {
    #[default]
    Null,
    Other,
    Liquid,
}

impl<'de> Deserialize<'de> for Shape {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(Self::Null)
    }
}

impl<'de> serde::de::Visitor<'de> for Shape {
    type Value = Self;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("an output-free fluid recipe")
    }
    fn visit_unit<E>(self) -> Result<Self, E> {
        Ok(Self::Null)
    }
    fn visit_bool<E>(self, _: bool) -> Result<Self, E> {
        Ok(Self::Other)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self, E> {
        Ok(Self::Other)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self, E> {
        Ok(Self::Other)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self, E> {
        Ok(Self::Other)
    }
    fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Self, E> {
        if text.contains(['/', '\\', ':', '\0']) || text == ".." {
            return Err(E::custom("path in recipe"));
        }
        Ok(Self::Other)
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(Self::Other)
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self, A::Error> {
        let mut shape = Self::Other;
        while let Some(key) = map.next_key::<String>()? {
            if key.ends_with("_dir")
                || matches!(
                    key.as_str(),
                    "path"
                        | "action"
                        | "textures"
                        | "bake_uv"
                        | "playback"
                        | "overwrite"
                        | "gpu_fluid"
                        | "wetting"
                        | "shallow_water"
                )
            {
                return Err(serde::de::Error::custom("unsafe recipe option"));
            }
            if map.next_value::<Self>()? != Self::Null
                && matches!(key.as_str(), "scenario" | "scene" | "preset" | "emitters")
            {
                shape = Self::Liquid;
            }
        }
        Ok(shape)
    }
}

pub fn safe_recipe(config: &Value) -> bool {
    matches!(Shape::deserialize(config), Ok(Shape::Liquid))
}
/// The solver stages this with its manifest. Preserve the numeric inputs,
/// never the original output paths or scene mutation options.
pub fn solve_recipe(dir: &Path, config: &Value) -> Result<Option<Value>> {
    let path = std::path::absolute(dir)?.join("baku.recipe.json");
    let Some((p, root, _)) = project_at(&path)? else {
        return Ok(None);
    };
    checked(&p, &relative(path.strip_prefix(root)?)?)?;
    let mut config = config.clone();
    if let Some(map) = config.as_object_mut() {
        for key in [
            "sequence_dir",
            "bfluid_dir",
            "playback",
            "overwrite",
            "action",
        ] {
            map.remove(key);
        }
    }
    Ok(safe_recipe(&config).then_some(config))
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Dependencies {
    libraries: BTreeMap<String, String>,
    caches: Vec<Cache>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Source {
    path: String,
    blake3: String,
    dependencies: Dependencies,
}

#[derive(Serialize, Deserialize)]
struct Shot {
    current: Source,
    history: BTreeMap<String, Source>,
}
type Index = BTreeMap<String, Shot>;

fn checked(project: &Project, name: &str) -> Result<PathBuf> {
    ensure!(
        !name.contains(['\\', ':', '\0']) && name.split('/').all(|s| !matches!(s, "" | "." | "..")),
        "invalid lineage path: {name}"
    );
    project.local(project.root.join(name))
}

fn digest(project: &Project, name: &str) -> Result<String> {
    let path = checked(project, name)?;
    project
        .with_file(&path, u64::MAX, |file| {
            ensure!(file.limit() > 0, "empty file");
            let mut hasher = blake3::Hasher::new();
            hasher.update_reader(file)?;
            Ok(hasher.finalize().to_hex().to_string())
        })
        .with_context(|| format!("missing or unreadable source: {name}"))
}

fn read(project: &Project) -> Result<Index> {
    let file = checked(project, INDEX)?;
    if !file.try_exists()? {
        return Ok(Index::new());
    }
    Ok(serde_json::from_slice(&project.read_local(&file, LIMIT)?)?)
}

fn write(project: &Project, index: &Index) -> Result<()> {
    project.verify_root()?;
    let data = serde_json::to_vec(index)?;
    ensure!(data.len() <= LIMIT, "lineage exceeds size limit");
    ba_frames::atomic(&checked(project, INDEX)?, &data)
}

fn lock(project: &Project) -> Result<File> {
    project.verify_root()?;
    ba_frames::lock(&checked(project, ".baku-edit/lineage.lock")?)
}

// Project-relative portable names only. Blender libraries may be stored as
// //../../rig.blend: resolve against the owner, never above the project.
fn local_name(project: &Project, path: &Path) -> Result<String> {
    // Windows canonical project roots use a verbatim prefix; Blender's
    // absolute paths normally don't. Resolve just the volume/root, never
    // canonicalize a child past a junction before the scoped checks.
    #[cfg(windows)]
    let windows_root = {
        let root = project.root.to_string_lossy();
        if let Some(unc) = root.strip_prefix(r"\\?\UNC\") {
            PathBuf::from(format!(r"\\{unc}"))
        } else {
            PathBuf::from(root.strip_prefix(r"\\?\").unwrap_or(&root))
        }
    };
    #[cfg(windows)]
    let base = if path.starts_with(&project.root) {
        &project.root
    } else {
        &windows_root
    };
    #[cfg(not(windows))]
    let base = &project.root;
    let mut out = PathBuf::new();
    // /tmp and /var are aliases on macOS. Accept another spelling of the
    // pinned root only, and still validate every component below it.
    let tail = if let Ok(tail) = path.strip_prefix(base) {
        tail
    } else {
        let alias = path
            .ancestors()
            .skip(1)
            .find(|dir| dir.canonicalize().is_ok_and(|p| p == project.root))
            .context("dependency outside project")?;
        path.strip_prefix(alias)?
    };
    for part in tail.components() {
        match part {
            Component::Normal(s) => out.push(s),
            Component::CurDir => (),
            Component::ParentDir if out.pop() => (),
            _ => bail!("dependency outside project"),
        }
    }
    let name = relative(&out)?;
    checked(project, &name)?;
    Ok(name)
}

fn cache(project: &Project, input: &Fluid, pin: bool) -> Result<Cache> {
    ensure!(
        !input
            .path
            .components()
            .any(|c| matches!(c, Component::ParentDir)),
        "parent traversal in fluid path"
    );
    let direct = input.path.extension().is_some_and(|v| v == "bfluid");
    let dir = if direct || input.path.ends_with("sequence.json") {
        input.path.parent().context("missing fluid directory")?
    } else {
        &input.path
    };
    let dir = local_name(project, dir)?;
    let (prefix, width) = if direct {
        let stem = input
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("fluid file")?;
        let prefix = stem.trim_end_matches(|c: char| c.is_ascii_digit() || c == '#');
        (prefix, stem.len() - prefix.len())
    } else if input.spray {
        ("spray_", 4)
    } else {
        ("frame_", 4)
    };
    ensure!((1..=18).contains(&width), "expected numbered .bfluid path");
    let manifest = format!("{dir}/sequence.json");
    let mut frames = BTreeMap::new();
    let mut start = 1;
    let mut stride = 1;
    let mut through = None;
    if matches!(prefix, "frame_" | "spray_") && checked(project, &manifest)?.try_exists()? {
        let (doc, hash) =
            project.with_file(&checked(project, &manifest)?, FLUID_LIMIT, |input| {
                fluid_json::<Timing>(input, None)
            })?;
        let index = doc.sequence.as_deref().unwrap_or(&doc);
        start = index.frame_start.unwrap_or(1);
        through = Some(index.frame_end.unwrap_or(0));
        stride = index.output.as_ref().and_then(|o| o.stride).unwrap_or(1);
        ensure!(start > 0 && stride > 0, "invalid fluid sequence timing");
        frames.insert("sequence.json".into(), hash);
    }
    let expected: BTreeSet<_> = input
        .frames
        .iter()
        .map(|&f| {
            let f = i64::from(f);
            let sample = if f >= start {
                start + (f - start) / stride * stride
            } else {
                f
            };
            format!("{prefix}{sample:0width$}.bfluid")
        })
        .collect();
    if pin {
        for file in &expected {
            if let Ok(hash) = digest(project, &format!("{dir}/{file}")) {
                frames.insert(file.clone(), hash);
            }
        }
    }
    Ok(Cache {
        through,
        // Validate the path before Blender commits a save. Only the
        // publishing pass needs the contents, never a warm render check.
        recipe: if !direct
            && let Some(path) = Recipe::path(project, &dir)?
            && pin
        {
            Recipe::capture(project, &path, true)?
        } else {
            None
        },
        dir,
        frames,
        expected: expected.into_iter().collect(),
    })
}

impl Dependencies {
    fn capture(p: &Project, inputs: &Inputs, pin: bool) -> Result<Self> {
        let mut result = Self::default();
        for file in &inputs.libraries {
            let name = local_name(p, file)?;
            let hash = if pin {
                digest(p, &name).unwrap_or_default()
            } else {
                String::new()
            };
            result.libraries.insert(name, hash);
        }
        for input in &inputs.caches {
            result.caches.push(cache(p, input, pin)?);
        }
        Ok(result)
    }

    // A tweak to the scene is not consent to accept a changed rig or cache.
    fn retain_pins(&mut self, old: &Self) {
        for (name, hash) in &mut self.libraries {
            if let Some(pin) = old.libraries.get(name).filter(|v| !v.is_empty()) {
                hash.clone_from(pin);
            }
        }
        for cache in &mut self.caches {
            for prior in old.caches.iter().filter(|c| c.dir == cache.dir) {
                if prior.recipe.is_some() {
                    cache.recipe.clone_from(&prior.recipe);
                }
                for (file, hash) in &prior.frames {
                    if cache.expected.binary_search(file).is_ok() || file == "sequence.json" {
                        cache.frames.insert(file.clone(), hash.clone());
                    }
                }
            }
        }
    }

    fn warnings(
        &self,
        p: &Project,
        shot: &str,
        shared: Option<&BTreeMap<&str, Option<String>>>,
    ) -> Vec<Value> {
        let mut issues = vec![];
        for (path, hash) in &self.libraries {
            let actual = match shared.and_then(|map| map.get(path.as_str())) {
                Some(v) => v.clone(),
                None => digest(p, path).ok(),
            };
            let reason = match actual {
                None => "missing_library",
                Some(actual) if !hash.is_empty() && actual != *hash => "changed_library",
                _ => continue,
            };
            let hint = if reason == "changed_library" {
                "Reopen the shot and render its complete sequence with the updated master."
            } else {
                "Restore the linked library and reopen the shot."
            };
            issues.push(json!({"shot":shot,"path":path,"reason":reason,"fix_hint":hint}));
        }
        for cache in &self.caches {
            let mut missing = Vec::new();
            let mut changed = Vec::new();
            for name in &cache.expected {
                if let Some(end) = cache.through
                    && let Some((_, number)) = name.trim_end_matches(".bfluid").rsplit_once('_')
                    && number.parse::<i64>().is_ok_and(|f| f > end)
                {
                    missing.push(name);
                    continue;
                }
                match digest(p, &format!("{}/{name}", cache.dir)) {
                    Err(_) => missing.push(name),
                    Ok(hash) if cache.frames.get(name).is_some_and(|v| v != &hash) => {
                        changed.push(name)
                    }
                    _ => (),
                }
            }
            let count = cache.expected.len() - missing.len();
            let reason = if !checked(p, &cache.dir).is_ok_and(|d| d.is_dir()) {
                "missing_bfluid_directory"
            } else if count == 0 {
                "empty_bfluid_cache"
            } else if !missing.is_empty() {
                "missing_bfluid_frames"
            } else if !changed.is_empty()
                || cache.frames.get("sequence.json").is_some_and(|hash| {
                    digest(p, &format!("{}/sequence.json", cache.dir))
                        .ok()
                        .as_ref()
                        != Some(hash)
                })
            {
                "changed_bfluid_cache"
            } else {
                continue;
            };
            // Never overwrite a newly authored take or silently adopt a
            // different recipe. A save explicitly accepts new dependencies.
            let replaced = cache.frames.get("sequence.json").is_some_and(|hash| {
                digest(p, &format!("{}/sequence.json", cache.dir)).is_ok_and(|v| v != *hash)
            }) || cache.recipe.as_ref().is_some_and(|pin| {
                match Recipe::path(p, &cache.dir) {
                    Ok(None) => false,
                    Ok(Some(path)) => !Recipe::capture(p, &path, false)
                        .is_ok_and(|v| v.is_some_and(|r| r.blake3 == pin.blake3)),
                    Err(_) => true,
                }
            });
            let recoverable = !replaced
                && cache.recipe.is_some()
                && std::env::var_os("BAKU_NO_AUTO_BAKE").is_none_or(|s| s != "1");
            let hint = if replaced {
                "New fluid take detected. Save the scene to accept its current dependencies."
            } else if recoverable {
                "Render normally: Baku will bake the requested frames from the pinned recipe."
            } else {
                "Restore the active .bfluid frames; no approved automatic bake is available."
            };
            issues.push(json!({"shot":shot,"path":cache.dir,"reason":reason,"frames":count,"expected":cache.expected.len(),"first_missing":missing.first(),"first_changed":changed.first(),"auto_bake":recoverable,"fix_hint":hint}));
        }
        issues
    }
}

fn project_root(root: &Path) -> Result<Option<(Project, PathBuf, Value)>> {
    let doc = if root.join("project.json").is_file() {
        "project.json"
    } else {
        "edit/project.json"
    };
    if root.join(doc).is_file() {
        let project = Project::open(root)?;
        checked(&project, doc)?;
        let bytes = project.read_scoped(doc, LIMIT)?;
        if let Ok(head) = serde_json::from_slice::<Value>(&bytes)
            && (head["schema"] == PROJECT_SCHEMA || head["schema"] == SCHEMA)
        {
            return Ok(Some((project, root.into(), head)));
        }
        ensure!(
            !project.state.join("lineage.json").try_exists()?,
            "invalid tracked edit project"
        );
    }
    Ok(None)
}

fn project_at(path: &Path) -> Result<Option<(Project, PathBuf, Value)>> {
    // A project inside a shot (or reached through a linked shots/ directory)
    // cannot shadow the owning project's pins or bypass its scoped checks.
    for dir in path.ancestors().skip(1) {
        if dir
            .file_name()
            .is_some_and(|name| name.eq_ignore_ascii_case("shots"))
            && let Some(root) = dir.parent()
            && let Some(project) = project_root(root)?
        {
            return Ok(Some(project));
        }
    }
    for root in path.ancestors().skip(1) {
        if let Some(project) = project_root(root)? {
            return Ok(Some(project));
        }
        if root.join(".git").exists() {
            break;
        }
    }
    Ok(None)
}

// Keep source names, scoped reads and lineage anchored to the common ancestor.
// Only timeline operations use the narrower edit/ directory.
fn document_project(p: &Project) -> Result<Project> {
    if p.root.join("project.json").is_file() {
        return Ok(p.clone());
    }
    Project::open(checked(p, "edit/project.json")?)
}

/// Default CLI verify/resolve from the common root of a sibling layout.
pub fn edit_directory(root: &Path) -> Result<PathBuf> {
    if !root.join("project.json").is_file()
        && root.join("edit/project.json").is_file()
        && let Some((p, _, _)) = project_root(root)?
    {
        return Ok(document_project(&p)?.root);
    }
    Ok(root.into())
}

/// Script file writes cannot impersonate a save or a project commit.
pub fn managed(path: &Path) -> Result<bool> {
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("blend"))
    {
        return Ok(Scene::find(path)?.is_some());
    }
    if !path
        .components()
        .any(|s| s.as_os_str().eq_ignore_ascii_case(".baku-edit"))
        && !path
            .file_name()
            .is_some_and(|s| s.eq_ignore_ascii_case("project.json"))
    {
        return Ok(false);
    }
    Ok(project_at(&std::path::absolute(path)?)?.is_some())
}

fn shot_id(p: &Project, head: &Value, name: &str) -> Result<Option<String>> {
    let parts: Vec<_> = name.split('/').collect();
    let Some((file, dirs)) = parts.split_last() else {
        return Ok(None);
    };
    if !file.to_ascii_lowercase().ends_with(".blend") {
        return Ok(None);
    }
    if let [folder, shot, ..] = dirs
        && folder.eq_ignore_ascii_case("shots")
        && component(shot)
        && !shot.starts_with('.')
    {
        return Ok(Some((*shot).into()));
    }
    let Some(&candidate) = dirs.last() else {
        return Ok(None);
    };
    if !component(candidate) {
        return Ok(None);
    }
    if head["catalog"]["shots"].get(candidate).is_some()
        || head["shots"].get(candidate).is_some()
        || head["clips"]
            .as_array()
            .is_some_and(|clips| clips.iter().any(|c| c["id"] == candidate))
        || (head["schema"] == PROJECT_SCHEMA
            && document_project(p)?
                .inspect()?
                .clips
                .iter()
                .any(|c| c.id == candidate))
    {
        return Ok(Some(candidate.into()));
    }
    Ok(None)
}

/// Bound to a lexical shot location, independently of render output paths.
pub struct Scene {
    project: Project,
    pub shot: String,
    name: String,
    pub strict: bool,
    by_id: bool,
}

impl Scene {
    pub fn find(path: &Path) -> Result<Option<Self>> {
        if !path
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("blend"))
        {
            return Ok(None);
        }
        let path = std::path::absolute(path)?;
        if let Some(scene) = Self::at(&path)? {
            return Ok(Some(scene));
        }
        // An alias outside a project can point into one. Resolve an existing
        // ancestor also for a Save As whose final component doesn't exist yet.
        if let Some((ancestor, real)) = path
            .ancestors()
            .find_map(|p| p.canonicalize().ok().map(|real| (p, real)))
            && ancestor != real
        {
            return if ancestor == path {
                Self::at(&real)
            } else {
                Self::at(&real.join(path.strip_prefix(ancestor)?))
            };
        }
        Ok(None)
    }

    fn at(path: &Path) -> Result<Option<Self>> {
        let Some((project, root, head)) = project_at(path)? else {
            return Ok(None);
        };
        let name = relative(path.strip_prefix(root)?)?;
        checked(&project, &name)?;
        let Some(shot) = shot_id(&project, &head, &name)? else {
            return Ok(None);
        };
        Self::new(project, head, shot, name, false).map(Some)
    }

    fn new(project: Project, head: Value, shot: String, name: String, by_id: bool) -> Result<Self> {
        let strict = head["canonical_lock"] == true
            || std::env::var_os("BAKU_STRICT_CANONICAL").is_some_and(|s| s == "1");
        Ok(Self {
            project,
            shot,
            name,
            strict,
            by_id,
        })
    }

    pub fn open(path: &Path, active: &Path) -> Result<Option<Self>> {
        if path.is_file()
            || path
                .extension()
                .is_some_and(|v| v.eq_ignore_ascii_case("blend"))
        {
            return Self::find(path);
        }
        ensure!(
            !path.components().any(|c| matches!(c, Component::ParentDir)),
            "invalid shot path"
        );
        let Some(id) = path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| component(s))
        else {
            return Ok(None);
        };
        let mut location = project_at(&std::path::absolute(path)?)?;
        if location.is_none() && path.components().count() == 1 && active.is_file() {
            location = project_at(&std::path::absolute(active)?)?;
        }
        let Some((mut project, _, head)) = location else {
            return Ok(None);
        };
        let mut index = read(&project)?;
        if !index.contains_key(id)
            && let Some(sibling) = project.sibling_sources()?
        {
            index = read(&sibling)?;
            project = sibling;
        }
        let Some(slot) = index.get(id) else {
            return Ok(None);
        };
        let name = slot.current.path.clone();
        checked(&project, &name)?;
        ensure!(
            shot_id(&project, &head, &name)?.as_deref() == Some(id),
            "invalid canonical shot path"
        );
        Self::new(project, head, id.into(), name, true).map(Some)
    }

    pub fn path(&self) -> PathBuf {
        self.project.root.join(&self.name)
    }

    /// Hold across a save and its publication, never across GPU work.
    pub fn begin_save(self, origin: &Path, loaded: Option<&str>) -> Result<Save> {
        self.begin_save_for(origin, loaded, "save", None)
    }

    pub fn begin_save_for(
        self,
        origin: &Path,
        loaded: Option<&str>,
        session: &str,
        current: Option<&Arc<EditLease>>,
    ) -> Result<Save> {
        let lease = lock(&self.project)?;
        let checkout = self.reserve(session, current)?;
        let index = read(&self.project)?;
        let dest = checked(&self.project, &self.name)?;
        if let Some(slot) = index.get(&self.shot) {
            let canonical = checked(&self.project, &slot.current.path)?;
            let origin_name = Self::find(origin)?
                .filter(|s| s.project.root == self.project.root)
                .map(|s| s.name);
            ensure!(
                origin_name.as_ref() == Some(&slot.current.path),
                "stale scene: reopen {} before saving",
                canonical.display()
            );
            ensure!(
                loaded.is_none_or(|h| h == slot.current.blake3)
                    && digest(&self.project, &slot.current.path)? == slot.current.blake3,
                "scene superseded in another session: reopen {}",
                canonical.display()
            );
            ensure!(
                dest == canonical
                    || (!dest.try_exists()? && !slot.history.contains_key(&self.name)),
                "refusing to promote historical scene; open {} or use ba edit resolve {} --source PATH",
                canonical.display(),
                self.shot
            );
        }
        Ok(Save {
            checkout,
            scene: self,
            index,
            _lease: lease,
        })
    }

    pub fn check(&self, loaded: Option<&str>, live: Option<&Inputs>) -> Result<Value> {
        let _guard = lock(&self.project)?;
        self.inspect(&read(&self.project)?, loaded, live)
    }

    fn inspect(&self, index: &Index, loaded: Option<&str>, live: Option<&Inputs>) -> Result<Value> {
        self.inspect_with_libraries(index, loaded, live, None)
    }

    /// A new render uses the master's load-time identity, while edit verify
    /// compares the last delivery to disk. Never replace the latter with
    /// whatever happens to be on disk at the end of a render.
    pub fn check_render(
        &self,
        loaded: Option<&str>,
        live: &Inputs,
        receipts: &BTreeMap<PathBuf, Option<String>>,
    ) -> Result<Value> {
        let _guard = lock(&self.project)?;
        let hashes = self.loaded_libraries(live, receipts)?;
        self.inspect_with_libraries(&read(&self.project)?, loaded, Some(live), Some(&hashes))
    }

    fn loaded_libraries(
        &self,
        live: &Inputs,
        receipts: &BTreeMap<PathBuf, Option<String>>,
    ) -> Result<BTreeMap<String, String>> {
        let mut hashes = BTreeMap::new();
        for path in &live.libraries {
            let name = local_name(&self.project, path)?;
            let hash=receipts.get(path).and_then(Option::as_ref).with_context(|| {
                format!("missing or unverified linked library {name}; restore it and reopen the shot")
            })?;
            hashes.insert(name, hash.clone());
        }
        Ok(hashes)
    }

    fn inspect_with_libraries(
        &self,
        index: &Index,
        loaded: Option<&str>,
        live: Option<&Inputs>,
        loaded_libraries: Option<&BTreeMap<String, String>>,
    ) -> Result<Value> {
        let actual = digest(&self.project, &self.name)?;
        let mut result = json!({"shot":self.shot,"blake3":actual});
        let slot = index.get(&self.shot);
        ensure!(
            !self.by_id || slot.is_some(),
            "lost canonical source for {}",
            self.shot
        );
        if let Some(slot) = slot {
            let pin = &slot.current;
            let canonical = checked(&self.project, &pin.path)?;
            result["canonical_path"] = json!(canonical);
            let reason = if self.name != pin.path {
                Some("superseded_by_newer_canonical")
            } else if actual != pin.blake3 {
                Some("canonical_hash_changed")
            } else if loaded.is_some_and(|h| h != actual) {
                Some("superseded_in_memory")
            } else {
                None
            };
            if let Some(reason) = reason {
                result["stale_scene"] = json!({"shot":self.shot,"opened":self.path(),"canonical":canonical,"reason":reason,"fix_hint":format!("Comparison only. Reopen {} with session.open --path {} before editing.",canonical.display(),self.shot)});
                ensure!(
                    !self.by_id,
                    "canonical source changed: {}; restore the verified file",
                    canonical.display()
                );
            }
            if self.by_id {
                result["resolved_shot"] = json!(self.shot);
            }
        }
        let pin = slot.and_then(|s| {
            if s.current.path == self.name {
                Some(&s.current)
            } else {
                s.history.get(&self.name)
            }
        });
        let warnings = if let Some(inputs) = live {
            // Only the exposures this render will read. Preserve the saved
            // hashes even if a linked ID dropped out of Main on a failed load.
            let mut deps = Dependencies::capture(&self.project, inputs, false)?;
            if let Some(source) = pin {
                deps.retain_pins(&source.dependencies);
                if loaded_libraries.is_none() {
                    deps.libraries.extend(source.dependencies.libraries.clone());
                }
            }
            if let Some(hashes) = loaded_libraries {
                deps.libraries.clone_from(hashes);
            }
            deps.warnings(&self.project, &self.shot, None)
        } else {
            pin.map(|s| s.dependencies.warnings(&self.project, &self.shot, None))
                .unwrap_or_default()
        };
        if !warnings.is_empty() {
            result["source_warnings"] = json!(warnings);
        }
        Ok(result)
    }

    pub fn repair(&self, dir: &str, inputs: &Inputs) -> Result<Option<Repair>> {
        if std::env::var_os("BAKU_NO_AUTO_BAKE").is_some_and(|s| s == "1") {
            return Ok(None);
        }
        let key = blake3::hash(dir.to_lowercase().as_bytes());
        let lease = ba_frames::lock(&checked(
            &self.project,
            &format!(".baku-edit/fluid-{key}.lock"),
        )?)?;
        let index = read(&self.project)?;
        let Some(source) = index.get(&self.shot).map(|s| &s.current) else {
            return Ok(None);
        };
        if source.path != self.name || source.blake3 != digest(&self.project, &self.name)? {
            return Ok(None);
        }
        let Some(recipe) = source
            .dependencies
            .caches
            .iter()
            .find(|c| c.dir == dir)
            .and_then(|c| c.recipe.clone())
        else {
            return Ok(None);
        };
        let path = checked(&self.project, dir)?;
        ensure!(
            !dir.starts_with('.') && !matches!(dir.split('/').next(), Some("history" | "masters")),
            "reserved cache directory"
        );
        let mut end = 0;
        for input in &inputs.caches {
            let raw = if input.path.ends_with("sequence.json") {
                input.path.parent().context("cache path")?
            } else {
                &input.path
            };
            if local_name(&self.project, raw)? == dir {
                end = end.max(input.frames.iter().copied().max().unwrap_or(0));
            }
        }
        ensure!((1..=1_048_574).contains(&end), "invalid auto-bake range");
        if !self.check(None, Some(inputs))?["source_warnings"]
            .as_array()
            .is_some_and(|warnings| {
                warnings
                    .iter()
                    .any(|w| w["path"] == dir && w["auto_bake"] == true)
            })
        {
            return Ok(None);
        }
        Ok(Some(Repair {
            _lease: lease,
            path,
            recipe: recipe.load(&self.project)?,
            end,
            source: source.blake3.clone(),
        }))
    }

    /// A late render may seed a new shot but can never move an existing pin.
    pub fn rendered(&self, inputs: &Inputs, hash: &str) -> Result<()> {
        let _guard = lock(&self.project)?;
        let mut index = read(&self.project)?;
        if !index.contains_key(&self.shot) {
            ensure!(
                digest(&self.project, &self.name)? == hash,
                "source changed during render"
            );
            self.record(&mut index, inputs, false)?;
        }
        Ok(())
    }

    /// A verified full sequence can advance its library receipt, never the
    /// scene, its history, or any fluid recipe. Partial previews cannot
    /// certify an earlier delivery against a new master.
    pub fn refresh_libraries(
        &self,
        inputs: &Inputs,
        hash: &str,
        receipts: &BTreeMap<PathBuf, Option<String>>,
    ) -> Result<()> {
        let _guard = lock(&self.project)?;
        let mut index = read(&self.project)?;
        let pin = &mut index
            .get_mut(&self.shot)
            .context("lost canonical shot")?
            .current;
        ensure!(
            pin.path == self.name
                && pin.blake3 == hash
                && digest(&self.project, &self.name)? == hash,
            "shot changed during render"
        );
        let hashes = self.loaded_libraries(inputs, receipts)?;
        if hashes != pin.dependencies.libraries {
            for (name, expected) in &hashes {
                ensure!(
                    digest(&self.project, name)? == *expected,
                    "library changed during render: {name}"
                );
            }
            pin.dependencies.libraries = hashes;
            write(&self.project, &index)?;
        }
        Ok(())
    }

    fn record(&self, index: &mut Index, inputs: &Inputs, copy: bool) -> Result<()> {
        let mut source = Source {
            path: self.name.clone(),
            blake3: digest(&self.project, &self.name)?,
            dependencies: Dependencies::capture(&self.project, inputs, true)?,
        };
        if let Some(slot) = index.get_mut(&self.shot) {
            if copy && self.name != slot.current.path {
                slot.history.insert(self.name.clone(), source);
                return write(&self.project, index);
            }
            // Explicit saves accept the scene's current dependencies. A
            // missing cache retains the recipe needed to recover it.
            for cache in &mut source.dependencies.caches {
                if cache.recipe.is_none() {
                    cache.recipe = slot
                        .current
                        .dependencies
                        .caches
                        .iter()
                        .find(|c| c.dir == cache.dir)
                        .and_then(|c| c.recipe.clone());
                }
            }
            let old = std::mem::replace(&mut slot.current, source);
            if old.path != self.name {
                slot.history.insert(old.path.clone(), old);
            }
        } else {
            index.insert(
                self.shot.clone(),
                Shot {
                    current: source,
                    history: BTreeMap::new(),
                },
            );
        }
        write(&self.project, index)
    }
}

pub struct Save {
    pub checkout: Arc<EditLease>,
    scene: Scene,
    index: Index,
    _lease: File,
}

pub struct Repair {
    _lease: File,
    path: PathBuf,
    recipe: Recipe,
    source: String,
    pub end: i32,
}

#[derive(Debug, Clone)]
pub struct BakeTarget(Project, PathBuf);
impl BakeTarget {
    pub fn validate(&self) -> Result<()> {
        self.0.verify_root()?;
        self.0.local(self.1.clone())?;
        Ok(())
    }
}

impl Repair {
    pub fn target(&self, scene: &Scene) -> BakeTarget {
        BakeTarget(scene.project.clone(), self.path.clone())
    }
    pub fn destination(&self) -> &Path {
        &self.path
    }
    pub fn config(&self) -> &Value {
        &self.recipe.config
    }

    pub fn publish(self, scene: &Scene, inputs: &Inputs) -> Result<()> {
        let p = &scene.project;
        let _lease = lock(p)?;
        let mut index = read(p)?;
        let slot = index.get_mut(&scene.shot).context("lost shot")?;
        ensure!(
            slot.current.path == scene.name
                && slot.current.blake3 == self.source
                && digest(p, &scene.name)? == self.source,
            "shot changed during auto-bake"
        );
        let dir = local_name(p, &self.path)?;
        for old in slot
            .current
            .dependencies
            .caches
            .iter_mut()
            .filter(|c| c.dir == dir)
        {
            for input in &inputs.caches {
                // The solve replaces the whole prefix, including frames that
                // weren't requested in this call. GPU output needn't be
                // byte-identical across bakes.
                let mut prefix = input.clone();
                prefix.frames = (1..=self.end).collect();
                let fresh = cache(p, &prefix, true)?;
                if fresh.dir == dir
                    && fresh
                        .expected
                        .iter()
                        .any(|n| old.expected.binary_search(n).is_ok())
                {
                    ensure!(
                        fresh.expected.iter().all(|n| fresh.frames.contains_key(n)),
                        "incomplete auto-bake"
                    );
                    old.through = fresh.through;
                    old.frames.extend(fresh.frames);
                }
            }
        }
        write(p, &index)
    }
}

impl Save {
    pub fn validate(&self, inputs: &Inputs) -> Result<()> {
        Dependencies::capture(&self.scene.project, inputs, false)?;
        Ok(())
    }
    pub fn publish(self, inputs: &Inputs) -> Result<Value> {
        self.publish_as(inputs, false)
    }
    pub fn publish_as(mut self, inputs: &Inputs, copy: bool) -> Result<Value> {
        self.scene.record(&mut self.index, inputs, copy)?;
        self.scene.inspect(&self.index, None, None)
    }
}

impl Project {
    fn sibling_sources(&self) -> Result<Option<Project>> {
        // A broker binding must never broaden its registered scope.
        if self.read_limit != u64::MAX || !self.root.ends_with("edit") {
            return Ok(None);
        }
        let Some(parent) = self.root.parent() else {
            return Ok(None);
        };
        if parent.join("project.json").is_file() || !parent.join(INDEX).try_exists()? {
            return Ok(None);
        }
        if let Some((p, _, _)) = project_root(parent)?
            && document_project(&p)?.root == self.root
        {
            return Ok(Some(p));
        }
        Ok(None)
    }

    pub fn resolve_source(&self, id: &str, source: Option<&str>) -> Result<Value> {
        if !read(self)?.contains_key(id)
            && let Some(p) = self.sibling_sources()?
        {
            return p.resolve_local_source(id, source);
        }
        self.resolve_local_source(id, source)
    }

    fn resolve_local_source(&self, id: &str, source: Option<&str>) -> Result<Value> {
        let _guard = lock(self)?;
        let mut index = read(self)?;
        let slot = index
            .get_mut(id)
            .context("no recorded scene for this shot")?;
        let head: Value =
            serde_json::from_slice(&document_project(self)?.read_scoped("project.json", LIMIT)?)?;
        let name = source.unwrap_or(&slot.current.path);
        checked(self, name)?;
        ensure!(
            shot_id(self, &head, name)?.as_deref() == Some(id),
            "source outside shot"
        );
        let pin = if name == slot.current.path {
            &slot.current
        } else {
            slot.history.get(name).context("not a recorded source")?
        };
        ensure!(
            pin.path == name && digest(self, name)? == pin.blake3,
            "source changed since recording"
        );
        let receipt =
            json!({"resolved_shot":id,"canonical_path":self.root.join(name),"blake3":pin.blake3});
        if let Some(name) = source
            && name != slot.current.path
        {
            let scene = Scene::new(self.clone(), head, id.into(), name.into(), false)?;
            let _checkout = scene.reserve("ba edit resolve", None)?;
            let prior = slot.history.remove(name).context("unknown source")?;
            let old = std::mem::replace(&mut slot.current, prior);
            slot.history.insert(old.path.clone(), old);
            write(self, &index)?;
        }
        Ok(receipt)
    }

    pub fn source_report(&self) -> Result<Value> {
        let (mut count, mut issues) = self.local_report()?;
        if let Some(p) = self.sibling_sources()? {
            let (n, other) = p.local_report()?;
            count += n;
            issues.extend(other);
        }
        Ok(json!({"shots_checked":count,"source_warnings":issues}))
    }

    fn local_report(&self) -> Result<(usize, Vec<Value>)> {
        let _guard = checked(self, INDEX)?
            .try_exists()?
            .then(|| lock(self))
            .transpose()?;
        let index = read(self)?;
        let paths: BTreeSet<_> = index
            .values()
            .flat_map(|s| s.current.dependencies.libraries.keys().map(String::as_str))
            .collect();
        let shared: BTreeMap<_, _> = paths
            .into_par_iter()
            .map(|path| (path, digest(self, path).ok()))
            .collect();
        let issues: Vec<Value> = index
            .par_iter()
            .flat_map_iter(|(shot, slot)| {
                let pin = &slot.current;
                let mut issues = pin.dependencies.warnings(self, shot, Some(&shared));
                if digest(self, &pin.path).ok().as_ref() != Some(&pin.blake3) {
                    issues.push(
                        json!({"shot":shot,"reason":"missing_or_changed_scene","path":pin.path}),
                    );
                }
                issues
            })
            .collect();
        Ok((index.len(), issues))
    }
}
