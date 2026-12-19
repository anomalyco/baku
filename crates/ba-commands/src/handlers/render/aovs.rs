//! Data passes from the frame's own Cycles render. Passes, shader AOV
//! outputs, object indices and a File Output tree exist for one call only:
//! the guard puts back every value it changed, also after a failed setup.
use super::{TempDir, invalid, io_err, round2, unique_path};
use crate::handlers::asset::{
    Handles,
    rna::{Arg, R},
};
use ba_imaging::probe::{self, Preview};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const GROUP: &str = "compositing_node_group";
/// Shader AOV names. A view layer that already has one of them is refused.
const ALBEDO: &str = "ba_albedo";
const ROUGHNESS: &str = "ba_roughness";
/// Nested Mix and Add Shader levels followed before a material is reported unresolved.
const MAX_DEPTH: u8 = 32;
/// Helper nodes one material may receive per channel.
const MAX_NODES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Pass {
    Albedo,
    Normal,
    Roughness,
    Depth,
    Diffuse,
    Specular,
    Id,
}

impl Pass {
    const ALL: [Self; 7] = [
        Self::Albedo,
        Self::Normal,
        Self::Roughness,
        Self::Depth,
        Self::Diffuse,
        Self::Specular,
        Self::Id,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::Normal => "normal",
            Self::Roughness => "roughness",
            Self::Depth => "depth",
            Self::Diffuse => "diffuse",
            Self::Specular => "specular",
            Self::Id => "id",
        }
    }

    /// View-layer switches this pass needs on.
    fn flags(self) -> &'static [&'static str] {
        match self {
            Self::Normal => &["use_pass_normal"],
            Self::Depth => &["use_pass_z"],
            Self::Diffuse => &["use_pass_diffuse_direct", "use_pass_diffuse_indirect"],
            Self::Specular => &["use_pass_glossy_direct", "use_pass_glossy_indirect"],
            Self::Id => &["use_pass_object_index"],
            Self::Albedo | Self::Roughness => &[],
        }
    }

    /// File Output socket type; colour passes are HALF RGB, data passes FLOAT.
    fn socket(self) -> &'static str {
        match self {
            Self::Albedo | Self::Diffuse | Self::Specular => "RGBA",
            Self::Normal => "VECTOR",
            Self::Roughness | Self::Depth | Self::Id => "FLOAT",
        }
    }

    fn preview(self) -> Preview {
        match self {
            Self::Albedo => Preview::Color,
            Self::Diffuse | Self::Specular => Preview::Light,
            Self::Normal => Preview::Normal,
            Self::Roughness => Preview::Scalar,
            Self::Depth => Preview::Depth,
            Self::Id => Preview::Id,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Exr,
    Png,
    Both,
}

/// What the call asked for, checked before any device or scene work.
#[derive(Clone, Debug)]
pub(super) struct Request {
    passes: Vec<Pass>,
    format: Format,
    dir: PathBuf,
}

fn refuse(message: impl Into<String>) -> CommandError {
    invalid(
        message,
        "Pass aovs:\"all\" or a list of albedo, normal, roughness, depth, diffuse, specular, id; aov_format exr, png or both.",
    )
}

impl Request {
    /// `default_dir` is where the passes go without aov_dir: beside the image
    /// for a still, under the frames for a sequence.
    pub(super) fn parse(
        params: &Value,
        default_dir: &Path,
        engine: String,
    ) -> Result<Option<Self>, CommandError> {
        let passes = match params.get("aovs") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => {
                for key in ["aov_dir", "aov_format"] {
                    if params.get(key).is_some() {
                        return Err(refuse(format!("{key} needs aovs")));
                    }
                }
                return Ok(None);
            }
            Some(Value::String(all)) if all == "all" => Pass::ALL.to_vec(),
            Some(value) => {
                // A shell passes the list as text: JSON, or names separated by commas.
                let names: Vec<String> = match value {
                    Value::Array(names) => names
                        .iter()
                        .map(|n| {
                            n.as_str()
                                .map(str::to_owned)
                                .unwrap_or_else(|| n.to_string())
                        })
                        .collect(),
                    Value::String(text) => serde_json::from_str::<Vec<String>>(text)
                        .unwrap_or_else(|_| {
                            text.split(',')
                                .map(|n| n.trim().to_owned())
                                .filter(|n| !n.is_empty())
                                .collect()
                        }),
                    _ => Vec::new(),
                };
                if names.is_empty() {
                    return Err(refuse("aovs expects \"all\" or a non-empty list"));
                }
                let mut passes = Vec::new();
                for name in &names {
                    let pass = Pass::ALL
                        .into_iter()
                        .find(|p| p.name() == name)
                        .ok_or_else(|| refuse(format!("Unknown AOV '{name}'")))?;
                    if !passes.contains(&pass) {
                        passes.push(pass);
                    }
                }
                passes.sort();
                passes
            }
        };
        let format = match params.get("aov_format").and_then(Value::as_str) {
            None | Some("exr") => Format::Exr,
            Some("png") => Format::Png,
            Some("both") => Format::Both,
            Some(other) => return Err(refuse(format!("Unknown aov_format '{other}'"))),
        };
        let dir = match params.get("aov_dir").and_then(Value::as_str) {
            Some(raw) if !raw.is_empty() => resolve_dir(&super::abs_path(raw), true)?,
            _ => resolve_dir(default_dir, false)?,
        };
        if engine != "CYCLES" {
            return Err(invalid(
                format!("aovs are Cycles render passes; this call renders with {engine}"),
                "Use preset scene with engine:\"CYCLES\" (or a Cycles scene), or drop aovs.",
            ));
        }
        Ok(Some(Self {
            passes,
            format,
            dir,
        }))
    }
}

/// The directory the passes go to. A directory the caller names must be
/// plain: no symbolic link on the way, so every pass file is created inside
/// the directory named. `..` is resolved on disk, never through a name that
/// does not exist yet. The default beside the image follows the image's own path.
fn resolve_dir(dir: &Path, named: bool) -> Result<PathBuf, CommandError> {
    use std::path::Component;
    let escape = |why: String| {
        invalid(
            format!("aov_dir {}: {why}", dir.display()),
            "Name a plain directory for the passes, without symbolic links.",
        )
    };
    // The part that exists, and the names still to be created under it.
    let mut existing = dir;
    let mut rest = Vec::new();
    while std::fs::symlink_metadata(existing).is_err() {
        let (Some(name), Some(parent)) = (existing.file_name(), existing.parent()) else {
            return Err(escape(
                "'..' leads through a directory that does not exist".into(),
            ));
        };
        rest.push(name);
        existing = parent;
    }
    let mut seen = PathBuf::new();
    for part in existing.components() {
        seen.push(part);
        // A drive or share prefix names no directory by itself; '..' is resolved below.
        if matches!(
            part,
            Component::Prefix(_) | Component::RootDir | Component::ParentDir
        ) {
            continue;
        }
        // Windows resolves 'a\..' by name: a part that is missing was only named before a '..'.
        let meta = std::fs::symlink_metadata(&seen).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => {
                escape("'..' leads through a directory that does not exist".into())
            }
            _ => escape(e.to_string()),
        })?;
        // The system's own top-level links (/tmp, /var on macOS) are not an escape.
        let system = seen.parent().is_some_and(|p| p.parent().is_none());
        let last = rest.is_empty() && seen.as_path() == existing;
        if meta.file_type().is_symlink() && !system && (named || last) {
            return Err(escape(format!("{} is a symbolic link", seen.display())));
        }
        if last && !meta.is_dir() && !meta.file_type().is_symlink() {
            return Err(escape(format!("{} is not a directory", seen.display())));
        }
    }
    let mut resolved = if dir.components().any(|c| matches!(c, Component::ParentDir)) {
        plain(existing.canonicalize().map_err(|e| escape(e.to_string()))?)
    } else {
        plain(existing.to_owned())
    };
    resolved.extend(rest.into_iter().rev());
    Ok(resolved)
}

/// Windows' canonical paths carry the verbatim prefix: the plain form.
fn plain(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\")
            && rest.as_bytes().get(1) == Some(&b':')
        {
            return PathBuf::from(rest);
        }
    }
    path
}

/// Refuse to replace anything but a regular file.
fn check_file(path: &Path) -> Result<(), CommandError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() => Err(invalid(
            format!("{} exists and is not a regular file", path.display()),
            "Remove it or choose another aov_dir.",
        )),
        _ => Ok(()),
    }
}

/// A value feeding an AOV output: a constant or an output socket of the tree.
#[derive(Clone, Copy)]
enum Source {
    Const([f32; 4]),
    Socket(R),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    Albedo,
    Roughness,
}

/// The enabled socket called `name`: a polymorphic node repeats names.
fn socket(sockets: R, name: &str) -> Result<Option<R>, String> {
    for s in sockets.items()? {
        if s.string("name")? == name && s.boolean("enabled")? {
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn need(sockets: R, name: &str) -> Result<R, String> {
    socket(sockets, name)?.ok_or_else(|| format!("missing {name} socket"))
}

/// What an input socket carries: its link's source, else its own value.
fn input(socket: R, channel: Channel) -> Result<Source, String> {
    if let Some(link) = socket.links()?.first() {
        return Ok(Source::Socket(link.ptr("from_socket")?));
    }
    Ok(Source::Const(match channel {
        Channel::Roughness => [socket.num("default_value")?; 4],
        Channel::Albedo => match socket.array("default_value")?[..] {
            [r, g, b, ..] => [r, g, b, 1.],
            _ => return Err("a colour socket without three components".into()),
        },
    }))
}

struct Graph<'a> {
    tree: R,
    made: &'a mut Vec<(R, R)>,
    /// What each shader output already resolved to, by node name and socket identifier.
    seen: std::collections::HashMap<(String, String), Option<Source>>,
    /// Nodes this material may still receive.
    budget: usize,
}

impl Graph<'_> {
    fn node(&mut self, kind: &str) -> Result<R, String> {
        self.budget = self
            .budget
            .checked_sub(1)
            .ok_or("its shader graph needs too many helper nodes")?;
        let node = self.tree.ptr("nodes")?.make("new", &[Arg::Str(kind)])?;
        self.made.push((self.tree, node));
        Ok(node)
    }

    fn feed(&self, input: R, source: Source, channel: Channel) -> Result<(), String> {
        match source {
            Source::Socket(from) => self
                .tree
                .ptr("links")?
                .exec("new", &[Arg::Ptr(input), Arg::Ptr(from)]),
            Source::Const(v) if channel == Channel::Roughness => {
                input.write("default_value", Arg::Num(v[0].into()))
            }
            Source::Const(v) => input.write("default_value", Arg::Array(&v)),
        }
    }

    /// `a` and `b` blended by `factor`, or summed when `add`.
    fn mix(
        &mut self,
        channel: Channel,
        factor: Source,
        a: Source,
        b: Source,
        add: bool,
    ) -> Result<Source, String> {
        if let (Source::Const(f), Source::Const(a), Source::Const(b)) = (factor, a, b) {
            let f = f[0].clamp(0., 1.);
            return Ok(Source::Const(std::array::from_fn(|i| {
                if add {
                    a[i] + b[i]
                } else {
                    a[i] + (b[i] - a[i]) * f
                }
            })));
        }
        let node = self.node("ShaderNodeMix")?;
        node.set_str(
            "data_type",
            if channel == Channel::Albedo {
                "RGBA"
            } else {
                "FLOAT"
            },
        )?;
        if channel == Channel::Albedo {
            node.set_str("blend_type", if add { "ADD" } else { "MIX" })?;
            node.set_bool("clamp_result", false)?;
        }
        node.set_bool("clamp_factor", true)?;
        let inputs = node.ptr("inputs")?;
        self.feed(need(inputs, "Factor")?, factor, Channel::Roughness)?;
        self.feed(need(inputs, "A")?, a, channel)?;
        self.feed(need(inputs, "B")?, b, channel)?;
        Ok(Source::Socket(need(node.ptr("outputs")?, "Result")?))
    }

    /// The channel's value for the shader arriving at `socket`. None when
    /// nothing with a surface colour arrives (no link, emission, transparency,
    /// holdout); an error names what cannot be followed.
    fn shader(&mut self, socket: R, channel: Channel, depth: u8) -> Result<Option<Source>, String> {
        let Some(link) = socket.links()?.first().copied() else {
            return Ok(None);
        };
        if depth > MAX_DEPTH {
            return Err("shader graph too deep".into());
        }
        let (node, from) = (link.ptr("from_node")?, link.ptr("from_socket")?);
        // A shader that feeds several mixes is followed once. Names, not
        // handles: a socket gets a new handle after a node is added.
        let key = (node.string("name")?, from.string("identifier")?);
        if let Some(known) = self.seen.get(&key) {
            return Ok(*known);
        }
        let found = self.follow(node, from, channel, depth)?;
        self.seen.insert(key, found);
        Ok(found)
    }

    fn follow(
        &mut self,
        node: R,
        from: R,
        channel: Channel,
        depth: u8,
    ) -> Result<Option<Source>, String> {
        let kind = node.string("bl_idname")?;
        let inputs = node.ptr("inputs")?;
        match kind.as_str() {
            "NodeReroute" => self.shader(inputs.at(0)?, channel, depth + 1),
            "ShaderNodeMixShader" => {
                let a = self.shader(inputs.at(1)?, channel, depth + 1)?;
                let b = self.shader(inputs.at(2)?, channel, depth + 1)?;
                match (a, b) {
                    (Some(a), Some(b)) => {
                        let factor = input(inputs.at(0)?, Channel::Roughness)?;
                        self.mix(channel, factor, a, b, false).map(Some)
                    }
                    // Mixed with something that has no surface colour (a
                    // transparent cut-out, emission): the other side's value.
                    (a, b) => Ok(a.or(b)),
                }
            }
            "ShaderNodeAddShader" => {
                let a = self.shader(inputs.at(0)?, channel, depth + 1)?;
                let b = self.shader(inputs.at(1)?, channel, depth + 1)?;
                match (a, b) {
                    (Some(a), Some(b)) if channel == Channel::Albedo => self
                        .mix(channel, Source::Const([1.; 4]), a, b, true)
                        .map(Some),
                    // Two lobes have no single roughness: report their mean.
                    (Some(a), Some(b)) => self
                        .mix(channel, Source::Const([0.5; 4]), a, b, false)
                        .map(Some),
                    (a, b) => Ok(a.or(b)),
                }
            }
            "ShaderNodeGroup" | "NodeGroupInput" => {
                Err("its surface comes from a node group".into())
            }
            "ShaderNodeEmission"
            | "ShaderNodeHoldout"
            | "ShaderNodeBackground"
            | "ShaderNodeBsdfTransparent" => Ok(None),
            // A colour or value wired straight into a shader socket is emission.
            _ if from.string("type")? != "SHADER" => Ok(None),
            _ if channel == Channel::Roughness => Ok(Some(match kind.as_str() {
                // Lambertian lobes: the socket, where present, is not a microfacet roughness.
                "ShaderNodeBsdfDiffuse"
                | "ShaderNodeBsdfTranslucent"
                | "ShaderNodeSubsurfaceScattering"
                | "ShaderNodeBsdfToon" => Source::Const([1.; 4]),
                _ => match socket(inputs, "Roughness")? {
                    Some(s) => input(s, channel)?,
                    None => Source::Const([0.; 4]),
                },
            })),
            _ => Ok(Some(
                match socket(inputs, "Base Color")?.or(socket(inputs, "Color")?) {
                    Some(s) => input(s, channel)?,
                    None => Source::Const([0., 0., 0., 1.]),
                },
            )),
        }
    }
}

/// The Surface input of the output node Cycles renders: the first active
/// output for Cycles, else the first active one for all renderers, as
/// Blender's own lookup; a tree whose outputs are all inactive uses its first.
fn surface(tree: R) -> Result<Option<R>, String> {
    let (mut cycles, mut all, mut inactive) = (None, None, None);
    for node in tree.ptr("nodes")?.items()? {
        if node.string("bl_idname")? != "ShaderNodeOutputMaterial" {
            continue;
        }
        let target = node.string("target")?;
        if !matches!(target.as_str(), "CYCLES" | "ALL") {
            continue;
        }
        if !node.boolean("is_active_output")? {
            inactive.get_or_insert(node);
        } else if target == "CYCLES" {
            cycles.get_or_insert(node);
        } else {
            all.get_or_insert(node);
        }
    }
    cycles
        .or(all)
        .or(inactive)
        .map_or(Ok(None), |node| socket(node.ptr("inputs")?, "Surface"))
}

fn geometry(kind: &str) -> bool {
    matches!(
        kind,
        "MESH" | "CURVE" | "CURVES" | "SURFACE" | "FONT" | "VOLUME" | "META" | "POINTCLOUD"
    )
}

pub(super) struct Aovs {
    request: Request,
    /// File Output writes here: a private sibling of the published files.
    stage: Option<TempDir>,
    /// The pass directory, when this call made it: removed again if nothing is published.
    made_dir: Option<PathBuf>,
    started: Instant,
    setup_ms: f64,
    view_layer: R,
    flags: Vec<&'static str>,
    aovs: Vec<R>,
    active_aov: i32,
    nodes: Vec<(R, R)>,
    indices: Vec<(R, i32)>,
    scene: R,
    render: R,
    groups: R,
    previous: Option<R>,
    compositing: bool,
    /// Compositor effects the scene had: assigning a tree to a scene without one makes one.
    effects: usize,
    /// The scene's compositor device, when this call moved it to the CPU.
    device: Option<String>,
    tree: Option<R>,
    id_map: BTreeMap<String, i32>,
    warnings: Vec<String>,
    /// None once the scene is restored.
    handles: Option<Handles>,
}

impl Aovs {
    pub(super) fn apply(request: Option<Request>) -> Result<Option<Self>, CommandError> {
        let Some(request) = request else {
            return Ok(None);
        };
        Self::install(request).map(Some).map_err(|error| {
            CommandError::new(ErrorCode::BlenderError, format!("Render AOVs: {error}"))
                .with_hint("Render without aovs, or fix the named material or view layer.")
        })
    }

    fn install(request: Request) -> Result<Self, String> {
        let handles = Handles::acquire()?;
        let context = R::context()?;
        let scene = context.ptr("scene")?;
        let render = scene.ptr("render")?;
        let view_layer = context.ptr("view_layer")?;
        let groups = R::data()?.ptr("node_groups")?;
        let made_dir = (!request.dir.exists()).then(|| request.dir.clone());
        std::fs::create_dir_all(&request.dir)
            .map_err(|e| format!("cannot create {}: {e}", request.dir.display()))?;
        let stage = TempDir(unique_path(&request.dir, ".baku-aovs"));
        if let Err(e) = std::fs::create_dir(stage.path()) {
            if let Some(dir) = &made_dir {
                let _ = std::fs::remove_dir(dir);
            }
            return Err(format!("cannot stage passes: {e}"));
        }
        // Everything below is owned from here on: Drop undoes a partial setup.
        let mut guard = Self {
            stage: Some(stage),
            made_dir,
            started: Instant::now(),
            setup_ms: 0.,
            view_layer,
            flags: Vec::new(),
            aovs: Vec::new(),
            active_aov: view_layer.int("active_aov_index")?,
            nodes: Vec::new(),
            indices: Vec::new(),
            scene,
            render,
            groups,
            previous: scene.opt(GROUP)?,
            compositing: render.boolean("use_compositing")?,
            effects: scene.ptr("compositor_effects")?.len()?,
            device: None,
            tree: None,
            id_map: BTreeMap::new(),
            warnings: Vec::new(),
            request,
            handles: Some(handles),
        };
        guard.passes()?;
        guard.shaders()?;
        if guard.request.passes.contains(&Pass::Id) {
            guard.object_ids()?;
        }
        guard.compositor()?;
        blender_sys::rna::sync(false);
        guard.setup_ms = guard.started.elapsed().as_secs_f64() * 1000.;
        Ok(guard)
    }

    fn passes(&mut self) -> Result<(), String> {
        for pass in self.request.passes.clone() {
            for &flag in pass.flags() {
                if !self.view_layer.boolean(flag)? {
                    self.view_layer.set_bool(flag, true)?;
                    self.flags.push(flag);
                }
            }
        }
        let list = self.view_layer.ptr("aovs")?;
        let existing: Vec<String> = list
            .items()?
            .into_iter()
            .map(|a| a.string("name"))
            .collect::<Result<_, _>>()?;
        for (pass, name, kind) in [
            (Pass::Albedo, ALBEDO, "COLOR"),
            (Pass::Roughness, ROUGHNESS, "VALUE"),
        ] {
            if !self.request.passes.contains(&pass) {
                continue;
            }
            if existing.iter().any(|n| n == name) {
                return Err(format!("the view layer already has an AOV named {name}"));
            }
            let aov = list.make("add", &[])?;
            self.aovs.push(aov);
            aov.set_str("name", name)?;
            aov.set_str("type", kind)?;
        }
        Ok(())
    }

    /// One AOV output per requested channel in every local material.
    fn shaders(&mut self) -> Result<(), String> {
        let channels: Vec<(Channel, &str)> = [
            (Pass::Albedo, Channel::Albedo, ALBEDO),
            (Pass::Roughness, Channel::Roughness, ROUGHNESS),
        ]
        .into_iter()
        .filter(|(pass, ..)| self.request.passes.contains(pass))
        .map(|(_, channel, name)| (channel, name))
        .collect();
        if channels.is_empty() {
            return Ok(());
        }
        let mut unresolved = Vec::new();
        for material in R::data()?.ptr("materials")?.items()? {
            let name = material.string("name")?;
            let Some(tree) = material.opt("node_tree")? else {
                unresolved.push(format!("{name} (no node tree)"));
                continue;
            };
            if material.opt("library")?.is_some() {
                unresolved.push(format!("{name} (linked from a library)"));
                continue;
            }
            let Some(surface) = surface(tree)? else {
                continue;
            };
            for &(channel, aov) in &channels {
                let mut graph = Graph {
                    tree,
                    made: &mut self.nodes,
                    seen: Default::default(),
                    budget: MAX_NODES,
                };
                let source = match graph.shader(surface, channel, 0) {
                    Ok(Some(source)) => source,
                    Ok(None) => continue,
                    Err(why) => {
                        let note = format!("{name} ({why})");
                        if !unresolved.contains(&note) {
                            unresolved.push(note);
                        }
                        continue;
                    }
                };
                let out = graph.node("ShaderNodeOutputAOV")?;
                out.set_str("aov_name", aov)?;
                let inputs = out.ptr("inputs")?;
                let target = need(
                    inputs,
                    if channel == Channel::Albedo {
                        "Color"
                    } else {
                        "Value"
                    },
                )?;
                graph.feed(target, source, channel)?;
            }
        }
        if !unresolved.is_empty() {
            self.warnings.push(format!(
                "albedo and roughness are 0 for materials whose surface shader could not be followed: {}",
                unresolved.join(", ")
            ));
        }
        Ok(())
    }

    /// Keep the scene's own pass indices when it has any; otherwise number
    /// the render geometry 1.. by name for this call.
    fn object_ids(&mut self) -> Result<(), String> {
        let mut objects = Vec::new();
        for ob in self.scene.ptr("objects")?.items()? {
            if geometry(&ob.string("type")?) {
                objects.push((ob.string("name")?, ob, ob.int("pass_index")?));
            }
        }
        objects.sort_by(|a, b| a.0.cmp(&b.0));
        let assign = objects.iter().all(|(_, _, index)| *index == 0);
        for (i, (name, ob, index)) in objects.into_iter().enumerate() {
            let id = if assign {
                let id = i as i32 + 1;
                // Recorded first: a refused write is restored as a no-op.
                self.indices.push((ob, index));
                if ob.set_int("pass_index", id).is_err() {
                    self.indices.pop();
                    continue;
                }
                id
            } else {
                index
            };
            if id != 0 {
                self.id_map.insert(name, id);
            }
        }
        Ok(())
    }

    /// A temporary root tree: Render Layers into File Output, around the
    /// scene's own compositor when that is in use. The user's tree is nested, never edited.
    fn compositor(&mut self) -> Result<(), String> {
        let tree = self.groups.make(
            "new",
            &[Arg::Str("Baku AOVs"), Arg::Str("CompositorNodeTree")],
        )?;
        self.tree = Some(tree);
        let nodes = tree.ptr("nodes")?;
        let links = tree.ptr("links")?;
        let nested = self.previous.filter(|_| self.compositing);
        if nested.is_none() {
            // Only files leave this tree. On the CPU the passes are written
            // from memory instead of going to the GPU and back.
            let device = self.render.string("compositor_device")?;
            if device != "CPU" {
                self.device = Some(device);
                self.render.set_str("compositor_device", "CPU")?;
            }
        }
        if let Some(previous) = nested {
            let group = nodes.make("new", &[Arg::Str("CompositorNodeGroup")])?;
            group.set_ptr("node_tree", Some(previous))?;
            if let Some(image) = group.ptr("outputs")?.items()?.first() {
                tree.ptr("interface")?.make(
                    "new_socket",
                    &[
                        Arg::Str("Image"),
                        Arg::Skip,
                        Arg::Str("OUTPUT"),
                        Arg::Str("NodeSocketColor"),
                    ],
                )?;
                let output = nodes.make("new", &[Arg::Str("NodeGroupOutput")])?;
                links.exec(
                    "new",
                    &[
                        Arg::Ptr(need(output.ptr("inputs")?, "Image")?),
                        Arg::Ptr(*image),
                    ],
                )?;
            }
        }
        let layers = nodes.make("new", &[Arg::Str("CompositorNodeRLayers")])?;
        let _ = layers.set_str("layer", &self.view_layer.string("name")?);
        self.view_layer.invoke("update_render_passes")?;
        let outputs = layers.ptr("outputs")?;
        let file = nodes.make("new", &[Arg::Str("CompositorNodeOutputFile")])?;
        let stage = self.stage.as_ref().expect("staged").path();
        file.set_str(
            "directory",
            stage.to_str().ok_or("the AOV directory is not UTF-8")?,
        )?;
        file.set_str("file_name", "")?;
        let exr = |format: R, mode: &str, depth: &str| -> Result<(), String> {
            format.set_str("media_type", "IMAGE")?;
            format.set_str("file_format", "OPEN_EXR")?;
            format.set_str("color_mode", mode)?;
            format.set_str("color_depth", depth)?;
            format.set_str("exr_codec", "ZIP")
        };
        exr(file.ptr("format")?, "RGB", "16")?;
        let items = file.ptr("file_output_items")?;
        for pass in self.request.passes.clone() {
            let item = items.make("new", &[Arg::Str(pass.socket()), Arg::Str(pass.name())])?;
            if pass.socket() != "RGBA" {
                item.set_bool("override_node_format", true)?;
                let mode = if pass == Pass::Normal { "RGB" } else { "BW" };
                exr(item.ptr("format")?, mode, "32")?;
            }
            let from = |name: &str| need(outputs, name);
            let source = match pass {
                Pass::Albedo => from(ALBEDO)?,
                Pass::Roughness => from(ROUGHNESS)?,
                Pass::Normal => from("Normal")?,
                Pass::Depth => from("Depth")?,
                Pass::Id => from("Object Index")?,
                Pass::Diffuse | Pass::Specular => {
                    // Direct plus indirect light, before the surface colour.
                    let kind = if pass == Pass::Diffuse {
                        "Diffuse"
                    } else {
                        "Glossy"
                    };
                    let add = nodes.make("new", &[Arg::Str("ShaderNodeMix")])?;
                    add.set_str("data_type", "RGBA")?;
                    add.set_str("blend_type", "ADD")?;
                    add.set_bool("clamp_result", false)?;
                    let inputs = add.ptr("inputs")?;
                    need(inputs, "Factor")?.write("default_value", Arg::Num(1.))?;
                    for (input, part) in [("A", "Direct"), ("B", "Indirect")] {
                        links.exec(
                            "new",
                            &[
                                Arg::Ptr(need(inputs, input)?),
                                Arg::Ptr(from(&format!("{kind} {part}"))?),
                            ],
                        )?;
                    }
                    need(add.ptr("outputs")?, "Result")?
                }
            };
            links.exec(
                "new",
                &[
                    Arg::Ptr(need(file.ptr("inputs")?, pass.name())?),
                    Arg::Ptr(source),
                ],
            )?;
        }
        self.scene.set_ptr(GROUP, Some(tree))?;
        if !self.compositing {
            self.render.set_bool("use_compositing", true)?;
        }
        Ok(())
    }

    /// The staged file of `pass`, for a still (`None`) or one frame of an animation.
    fn staged(&self, pass: Pass, frame: Option<i32>) -> Option<PathBuf> {
        let stage = self.stage.as_ref()?.path();
        let still = stage.join(format!("{}.exr", pass.name()));
        match frame {
            Some(frame) => super::find_anim_file(stage, pass.name(), frame).or_else(|| {
                // A one-frame animation can be written without a number.
                still.is_file().then_some(still)
            }),
            None => still
                .is_file()
                .then_some(still)
                .or_else(|| first_numbered(stage, pass.name())),
        }
    }

    /// Move one staged pass to `stem`.exr / .png as the format asks; returns
    /// the file to report and its preview when both were written.
    fn publish(
        &self,
        pass: Pass,
        from: &Path,
        stem: &Path,
    ) -> Result<(PathBuf, Option<PathBuf>), CommandError> {
        let fail = |what: &str, e: String| {
            io_err(
                format!("AOV {} {what}: {e}", pass.name()),
                "Check that aov_dir is writable and has free space.",
            )
        };
        if let Some(parent) = stem.parent() {
            std::fs::create_dir_all(parent).map_err(|e| fail("directory", e.to_string()))?;
        }
        let exr = stem.with_extension("exr");
        let png = stem.with_extension("png");
        let mut preview = None;
        if self.request.format != Format::Exr {
            check_file(&png)?;
            let frame = probe::load(from).map_err(|e| fail("read", e))?;
            let image = probe::preview(&frame, pass.preview());
            let bytes = ba_imaging::encode_png_rgb8(&image).map_err(|e| fail("preview", e))?;
            let temp = from.with_extension("png");
            std::fs::write(&temp, bytes).map_err(|e| fail("preview", e.to_string()))?;
            ba_protocol::platform::replace_file(&temp, &png)
                .map_err(|e| fail("preview", e.to_string()))?;
            preview = Some(png);
        }
        if self.request.format == Format::Png {
            return Ok((preview.expect("png"), None));
        }
        check_file(&exr)?;
        ba_protocol::platform::replace_file(from, &exr)
            .map_err(|e| fail("publish", e.to_string()))?;
        Ok((exr, preview))
    }

    fn receipt(&self, mut fields: Map<String, Value>) -> Value {
        fields.insert("dir".into(), json!(self.request.dir.to_string_lossy()));
        fields.insert(
            "format".into(),
            json!(match self.request.format {
                Format::Exr => "exr",
                Format::Png => "png",
                Format::Both => "both",
            }),
        );
        if self.request.passes.contains(&Pass::Id) {
            fields.insert("id_map".into(), json!(self.id_map));
        }
        if !self.warnings.is_empty() {
            fields.insert("warnings".into(), json!(self.warnings));
        }
        fields.insert("setup_ms".into(), json!(round2(self.setup_ms)));
        fields.insert(
            "elapsed_ms".into(),
            json!(round2(self.started.elapsed().as_secs_f64() * 1000.)),
        );
        Value::Object(fields)
    }

    /// Publish a still's passes as `<dir>/<pass>.exr` and describe them.
    pub(super) fn finish_still(&mut self) -> Result<Value, CommandError> {
        let mut files = Map::new();
        let mut previews = Map::new();
        for &pass in &self.request.passes {
            let from = self.staged(pass, None).ok_or_else(|| missing(pass, None))?;
            let (file, preview) = self.publish(pass, &from, &self.request.dir.join(pass.name()))?;
            files.insert(pass.name().into(), json!(file.to_string_lossy()));
            if let Some(preview) = preview {
                previews.insert(pass.name().into(), json!(preview.to_string_lossy()));
            }
        }
        self.stage = None;
        let mut fields = Map::new();
        fields.insert("files".into(), Value::Object(files));
        if !previews.is_empty() {
            fields.insert("previews".into(), Value::Object(previews));
        }
        Ok(self.receipt(fields))
    }

    /// A sequence writes into one directory per pass: none may be a link or a file.
    pub(super) fn check_sequence(&self) -> Result<(), CommandError> {
        for pass in &self.request.passes {
            let dir = self.request.dir.join(pass.name());
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if !meta.is_dir() => {
                    return Err(invalid(
                        format!("{} exists and is not a plain directory", dir.display()),
                        "Remove it or choose another aov_dir.",
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Publish every frame's passes as `<dir>/<pass>/frame_NNNN.exr`.
    pub(super) fn finish_sequence(&mut self, frames: &[i32]) -> Result<Value, CommandError> {
        self.check_sequence()?;
        for &frame in frames {
            for &pass in &self.request.passes {
                let from = self
                    .staged(pass, Some(frame))
                    .ok_or_else(|| missing(pass, Some(frame)))?;
                let target = super::frame_png_path(&self.request.dir.join(pass.name()), frame);
                self.publish(pass, &from, &target.with_extension(""))?;
            }
        }
        self.stage = None;
        let extension = if self.request.format == Format::Png {
            "png"
        } else {
            "exr"
        };
        let patterns: Map<String, Value> = self
            .request
            .passes
            .iter()
            .map(|pass| {
                let dir = self.request.dir.join(pass.name());
                (
                    pass.name().into(),
                    json!(
                        dir.join(format!("frame_####.{extension}"))
                            .to_string_lossy()
                    ),
                )
            })
            .collect();
        let mut fields = Map::new();
        fields.insert("files".into(), Value::Object(patterns));
        fields.insert("frame_count".into(), json!(frames.len()));
        Ok(self.receipt(fields))
    }
}

fn first_numbered(stage: &Path, prefix: &str) -> Option<PathBuf> {
    std::fs::read_dir(stage)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|path| {
            path.extension().is_some_and(|e| e == "exr")
                && path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.strip_prefix(prefix))
                    .is_some_and(|rest| rest.parse::<i64>().is_ok())
        })
}

fn missing(pass: Pass, frame: Option<i32>) -> CommandError {
    let at = frame.map(|f| format!(" for frame {f}")).unwrap_or_default();
    CommandError::new(
        ErrorCode::BlenderError,
        format!(
            "Blender rendered the frame but wrote no {} pass{at}",
            pass.name()
        ),
    )
    .with_hint("Check that the scene renders its active view layer and that compositing is not disabled by a driver.")
}

impl Aovs {
    /// Put the scene back, once. The staged files stay until they are
    /// published or the guard is dropped.
    pub(super) fn restore(&mut self) {
        let Some(handles) = self.handles.take() else {
            return;
        };
        // Reverse of install. Each step stands alone: one failure must not
        // leave the rest of the scene changed.
        let _ = self.scene.set_ptr(GROUP, self.previous);
        if let Ok(effects) = self.scene.ptr("compositor_effects")
            && let Ok(items) = effects.items()
        {
            for made in items.into_iter().skip(self.effects).rev() {
                let _ = effects.exec("remove", &[Arg::Ptr(made)]);
            }
        }
        if !self.compositing {
            let _ = self.render.set_bool("use_compositing", false);
        }
        if let Some(device) = self.device.take() {
            let _ = self.render.set_str("compositor_device", &device);
        }
        if let Some(tree) = self.tree.take() {
            let _ = self
                .groups
                .exec("remove", &[Arg::Ptr(tree), Arg::Bool(true)]);
        }
        for (ob, index) in self.indices.drain(..).rev() {
            let _ = ob.set_int("pass_index", index);
        }
        for (tree, node) in self.nodes.drain(..).rev() {
            if let Ok(nodes) = tree.ptr("nodes") {
                let _ = nodes.exec("remove", &[Arg::Ptr(node)]);
            }
        }
        if let Ok(list) = self.view_layer.ptr("aovs") {
            for aov in self.aovs.drain(..).rev() {
                let _ = list.exec("remove", &[Arg::Ptr(aov)]);
            }
        }
        let _ = self.view_layer.set_int("active_aov_index", self.active_aov);
        for flag in self.flags.drain(..).rev() {
            let _ = self.view_layer.set_bool(flag, false);
        }
        let _ = self.view_layer.invoke("update_render_passes");
        blender_sys::rna::sync(false);
        drop(handles);
    }
}

impl Drop for Aovs {
    fn drop(&mut self) {
        self.restore();
        // Unpublished: take the staged files and an otherwise empty new directory away.
        if self.stage.take().is_some()
            && let Some(dir) = &self.made_dir
        {
            let _ = std::fs::remove_dir(dir);
        }
    }
}
