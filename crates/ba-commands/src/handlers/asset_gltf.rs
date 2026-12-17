//! A glTF export as asset.export writes it: into a staging directory beside the destination,
//! measured from the written file itself (the `gltf` receipt), its textures capped
//! (`max_texture_edge`) and its `budget` checked there, then published by renaming. A refused or
//! failed export leaves nothing at the destination, sidecars included.
//!
//! A single-file export (.glb, or a .gltf with everything embedded) replaces the destination with
//! one rename, so the destination is never missing. A crash while publishing a multi-file .gltf
//! can leave `.ba-export-<stem>-<16 hex>/` beside it: its `.ba-previous/` holds the replaced files
//! under their own names, to move back if the export beside it is incomplete; otherwise delete it.
//!
//! Measuring the written file counts exactly what was emitted, whichever exporter wrote it:
//! accessor counts stay in the JSON under Draco and meshopt, and image sizes come from their
//! headers.

use ba_imaging::texture_cap::{TextureUse, cap_texture};
use base64::Engine;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, ensure};
use glam::{DMat4, DVec3, Mat4};

// Resolve the entire hierarchy before measuring any mesh: a joint can be
// in a different root or later sibling than the mesh referencing its skin.
fn joint_matrices(
    node: &gltf::Node<'_>,
    worlds: &[Option<DMat4>],
    data: &[u8],
) -> anyhow::Result<Vec<DMat4>> {
    let Some(skin) = node.skin() else {
        return Ok(Vec::new());
    };
    let reader = skin.reader(|b| (b.index() == 0).then_some(data));
    let inverses = reader.read_inverse_bind_matrices().map(|ms| {
        ms.map(|m| Mat4::from_cols_array_2d(&m).as_dmat4())
            .collect::<Vec<_>>()
    });
    skin.joints()
        .enumerate()
        .map(|(i, joint)| {
            let world = worlds[joint.index()].context("GLB joint outside the scene")?;
            let inverse = match &inverses {
                None => DMat4::IDENTITY,
                Some(ms) => *ms.get(i).context("missing GLB inverse bind matrix")?,
            };
            Ok(world * inverse)
        })
        .collect()
}

// Apply morphs before linear blend skinning. Joint world * inverse bind
// already includes the placement; a skinned mesh must not inherit its node
// transform again. Keep a common translation separate for accurate edge math.
fn deformed(
    primitive: &gltf::Primitive<'_>,
    data: &[u8],
    weights: &[f32],
    joints: &[DMat4],
    world: DMat4,
) -> anyhow::Result<Vec<DVec3>> {
    let reader = primitive.reader(|b| (b.index() == 0).then_some(data));
    let mut points: Vec<_> = reader
        .read_positions()
        .context("missing GLB positions")?
        .map(|xyz| DVec3::from_array(xyz.map(f64::from)))
        .collect();
    for (i, (positions, _, _)) in reader.read_morph_targets().enumerate() {
        let Some(deltas) = positions else { continue };
        let weight = f64::from(weights.get(i).copied().unwrap_or_default());
        ensure!(deltas.len() == points.len(), "invalid morph position count");
        for (p, delta) in points.iter_mut().zip(deltas) {
            *p += DVec3::from_array(delta.map(f64::from)) * weight;
        }
    }
    if joints.is_empty() {
        for p in &mut points {
            *p = world.transform_vector3(*p);
        }
        return Ok(points);
    }
    let mut blended = vec![(DVec3::ZERO, 0.); points.len()];
    for set in 0.. {
        let Some(ids) = reader.read_joints(set) else {
            break;
        };
        let influences = reader
            .read_weights(set)
            .context("missing GLB skin weights")?
            .into_f32();
        for ((p, (sum, total)), (ids, weights)) in points
            .iter()
            .zip(&mut blended)
            .zip(ids.into_u16().zip(influences))
        {
            for (id, w) in ids.into_iter().zip(weights) {
                if w == 0. {
                    continue;
                }
                let joint = joints
                    .get(usize::from(id))
                    .context("invalid GLB joint index")?;
                *sum += joint.transform_point3(*p) * f64::from(w);
                *total += f64::from(w);
            }
        }
    }
    for (p, (sum, total)) in points.iter_mut().zip(blended) {
        ensure!(total > 0., "unweighted GLB skin vertex");
        *p = sum / total;
    }
    Ok(points)
}

fn degenerate_face(a: DVec3, b: DVec3, c: DVec3) -> bool {
    let (ab, ac, bc) = (b - a, c - a, c - b);
    // Relative area survives unit changes and catches roundoff in rotated
    // collinear edges as well as triangles collapsed by a singular transform.
    let scale = ab
        .length_squared()
        .max(ac.length_squared())
        .max(bc.length_squared());
    ab.cross(ac).length() <= 64. * f64::EPSILON * scale
}

/// Inspect the native export *before* publication. Coordinates in a GLB
/// are already Y-up. Traverse instances, not the mesh definition table.
pub(super) fn glb_qa(bytes: &[u8]) -> anyhow::Result<Value> {
    let glb = gltf::Gltf::from_slice(bytes)?;
    let data = glb.blob.as_deref().context("missing GLB binary data")?;
    let scene = glb
        .default_scene()
        .or_else(|| glb.scenes().next())
        .context("missing GLB scene")?;
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, DMat4::IDENTITY)).collect();
    let mut worlds = vec![None; glb.nodes().len()];
    let (mut min, mut max) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    let (mut objects, mut vertices, mut triangles, mut degenerate, mut non_manifold) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    while let Some((node, parent)) = stack.pop() {
        ensure!(worlds[node.index()].is_none(), "repeated GLB node");
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix()).as_dmat4();
        stack.extend(node.children().map(|child| (child, world)));
        worlds[node.index()] = Some(world);
    }
    for node in glb.nodes() {
        let (Some(world), Some(mesh)) = (worlds[node.index()], node.mesh()) else {
            continue;
        };
        let joints = joint_matrices(&node, &worlds, data)?;
        let weights = node
            .weights()
            .or_else(|| mesh.weights())
            .unwrap_or_default();
        let origin = if joints.is_empty() {
            world.w_axis.truncate()
        } else {
            DVec3::ZERO
        };
        // UV, material and normal seams split exported vertices. Match
        // edges by exact position within a node, never across objects.
        let mut welded = HashMap::new();
        let mut edges = HashMap::new();
        let before = triangles;
        for primitive in mesh
            .primitives()
            .filter(|p| p.mode() == gltf::mesh::Mode::Triangles)
        {
            let reader = primitive.reader(|b| (b.index() == 0).then_some(data));
            let positions = deformed(&primitive, data, weights, &joints, world)?;
            let mut points = Vec::with_capacity(positions.len());
            for local in positions {
                let p = origin + local;
                ensure!(p.is_finite(), "non-finite GLB position");
                min = min.min(p);
                max = max.max(p);
                let key = local
                    .to_array()
                    .map(|v| if v == 0. { 0 } else { v.to_bits() });
                let next = welded.len();
                points.push((local, *welded.entry(key).or_insert(next)));
            }
            vertices += points.len();
            let indices: Vec<_> = match reader.read_indices() {
                Some(indices) => indices.into_u32().map(|i| i as usize).collect(),
                None => (0..points.len()).collect(),
            };
            let (faces, tail) = indices.as_chunks::<3>();
            ensure!(tail.is_empty(), "incomplete GLB triangle");
            triangles += faces.len();
            for &[i, j, k] in faces {
                let [a, b, c] = [i, j, k].map(|idx| points.get(idx).copied());
                let (Some((a, u)), Some((b, v)), Some((c, w))) = (a, b, c) else {
                    anyhow::bail!("invalid GLB index")
                };
                if degenerate_face(a, b, c) {
                    degenerate += 1;
                }
                // A collapsed face can traverse the same edge twice.
                // Count each face once per non-self edge.
                let mut sides = [(u, v), (v, w), (w, u)].map(|(x, y)| (x.min(y), x.max(y)));
                sides.sort_unstable();
                for (i, &side) in sides.iter().enumerate() {
                    if side.0 != side.1 && (i == 0 || sides[i - 1] != side) {
                        *edges.entry(side).or_insert(0usize) += 1;
                    }
                }
            }
        }
        objects += usize::from(triangles > before);
        non_manifold += edges.values().filter(|&&uses| uses != 2).count();
    }
    ensure!(triangles > 0, "no triangles in exported scene");
    Ok(
        json!({"objects":objects,"bytes":bytes.len(),"vertices":vertices,"triangles":triangles,
        "bounds_yup":{"min":min.to_array(),"max":max.to_array(),"size":(max-min).to_array()},
        "degenerate_tris":degenerate,"non_manifold_edges":non_manifold}),
    )
}

/// The glTF exporter's export_image_quality, which Blender 5.3 uses for every JPEG and WebP it
/// encodes (its export_jpeg_quality is declared but never read): passed to the exporter on every
/// glTF export, the exporter's own default, and used to re-encode a JPEG max_texture_edge
/// resizes.
pub(crate) const GLTF_IMAGE_QUALITY: u8 = 75;

/// Name prefix of a staging directory, `.ba-export-<destination stem>-<16 hex digits>` beside the
/// destination. A crash between the export and its publication leaves one behind, as #179's
/// script publication can leave `.ba-<16 hex>.<ext>` files: nothing reads it back (see the module
/// doc for a crash while publishing).
pub(crate) const STAGING_PREFIX: &str = ".ba-export-";

/// The budget's limits, named as the receipt's fields.
pub(crate) const LIMITS: [&str; 7] = [
    "triangles",
    "primitives",
    "materials",
    "textures",
    "max_texture_edge",
    "texture_bytes",
    "total_bytes",
];

const KTX2_ID: &[u8; 12] = b"\xABKTX 20\xBB\r\n\x1A\n";
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;
/// Top contributors reported per violated limit.
const TOP: usize = 3;

/// The staging directory an export is written into, removed when dropped: after publication it
/// holds only the previous export's files it replaced, and on a refusal or an error it takes the
/// whole new export with it. Kept only when a failed publication could not put the previous
/// export back, which then still has files in it (named in the error).
pub(crate) struct Staging {
    dir: PathBuf,
    file: PathBuf,
    keep: bool,
}

#[cfg(feature = "test-hooks")]
thread_local! {
    static FAIL_RENAME: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// For this crate's tests (feature test-hooks): the next publication's rename of its `index`th new
/// file into place (0-based, the main file last) fails, as a file held open on Windows does.
#[cfg(feature = "test-hooks")]
pub fn fail_publish_rename_at(index: usize) {
    FAIL_RENAME.set(Some(index));
}

#[cfg(feature = "test-hooks")]
thread_local! {
    static OBSERVE: std::cell::RefCell<Option<PublishObserver>> = const { std::cell::RefCell::new(None) };
}

/// Called with each publication step's name and the staging directory.
#[cfg(feature = "test-hooks")]
pub type PublishObserver = Box<dyn FnMut(&str, &Path)>;

/// For this crate's tests (feature test-hooks): `observer` sees every step of this thread's
/// publications ("checked", then "renaming" and "published" for one file, or "set aside" and
/// "published" for several) until it is replaced or cleared with None.
#[cfg(feature = "test-hooks")]
pub fn observe_publish_steps(observer: Option<PublishObserver>) {
    OBSERVE.set(observer);
}

fn step(name: &str, staging: &Path) {
    #[cfg(feature = "test-hooks")]
    OBSERVE.with_borrow_mut(|observer| {
        if let Some(observer) = observer {
            observer(name, staging);
        }
    });
    let _ = (name, staging);
}

/// Whether `path` is a plain file (Some(true)) or absent (Some(false)); None for anything else.
fn plain_or_absent(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Ok(_) => Err(format!(
            "'{}' is in the way (a directory or a link where the export writes a file)",
            path.display()
        )),
        Err(e) => Err(format!("'{}': {e}", path.display())),
    }
}

/// Renames the `index`th new file into place.
fn rename_in(from: &Path, to: &Path, index: usize) -> std::io::Result<()> {
    #[cfg(feature = "test-hooks")]
    if FAIL_RENAME.get() == Some(index) {
        FAIL_RENAME.set(None);
        return Err(std::io::Error::other("the rename failed (injected)"));
    }
    let _ = index;
    std::fs::rename(from, to)
}

/// The file a publication writes for `dest`: `dest` itself, or, for a symbolic link, the file at
/// the end of its chain (written through, as the exporter writing in place does). A link to
/// nothing is refused rather than creating directories wherever it points.
fn publish_target(dest: &Path) -> Result<PathBuf, String> {
    match std::fs::symlink_metadata(dest) {
        Ok(meta) if meta.file_type().is_symlink() => std::fs::canonicalize(dest).map_err(|e| {
            format!(
                "'{}' is a symbolic link to nothing ({e}); export to its target or remove it",
                dest.display()
            )
        }),
        _ => Ok(dest.to_path_buf()),
    }
}

impl Staging {
    /// A new directory beside `dest` (created only if no such entry exists), and the path the
    /// exporter writes in it: `dest`'s own file name, so a .gltf's sidecars get their final names.
    pub(crate) fn new(dest: &Path) -> Result<Self, String> {
        let parent = parent_of(dest);
        let name = dest
            .file_name()
            .ok_or_else(|| format!("'{}' has no file name", dest.display()))?;
        let stem = Path::new(name)
            .file_stem()
            .unwrap_or(name)
            .to_string_lossy();
        for _ in 0..8 {
            let id = getrandom::u64().map_err(|e| e.to_string())?;
            let dir = parent.join(format!("{STAGING_PREFIX}{stem}-{id:016x}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => {
                    return Ok(Self {
                        file: dir.join(name),
                        dir,
                        keep: false,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("could not create {}: {e}", dir.display())),
            }
        }
        Err(format!(
            "could not create a staging directory in {}",
            parent.display()
        ))
    }

    pub(crate) fn outputs(&self, dest: &Path) -> Result<Vec<PathBuf>, String> {
        let mut files = Vec::new();
        staged_files(&self.dir, Path::new(""), &mut files)?;
        // An animated OBJ produces only numbered frame files and
        // materials, not an unnumbered main file.
        if files.is_empty() {
            return Err("exporter did not produce any files".into());
        }
        Ok(files
            .into_iter()
            .map(|rel| parent_of(dest).join(rel))
            .collect())
    }

    pub(crate) fn file(&self) -> &Path {
        &self.file
    }

    /// Puts the staged export in place of `dest` as one change: either every new file is in place,
    /// or the previous export is as it was.
    ///
    /// Every target must be a plain file or absent (checked before anything moves). One file
    /// replaces the destination with one rename, atomic, so the destination is never missing.
    /// Several: the previous files are moved aside into the staging directory's `.ba-previous/`
    /// under their own relative names (each checked again just before it moves), then the new
    /// files are renamed in, the main file last, so whoever reads it finds its sidecars. A
    /// failure at any step removes what was published and moves the previous files back; they are
    /// deleted only once the main file is in place. When even that restore fails, the staging
    /// directory is kept and the error names where every previous file is.
    pub(crate) fn publish(mut self, dest: &Path) -> Result<(), String> {
        let parent = parent_of(dest).to_path_buf();
        let main = publish_target(dest)?;
        let mut files = Vec::new();
        staged_files(&self.dir, Path::new(""), &mut files)?;
        let name = Path::new(self.file.file_name().unwrap_or_default());
        files.sort_by_key(|rel| (rel.as_path() == name, rel.clone()));
        // (relative path, staged file, target)
        let moves: Vec<(PathBuf, PathBuf, PathBuf)> = files
            .into_iter()
            .map(|rel| {
                let target = if rel.as_path() == name {
                    main.clone()
                } else {
                    parent.join(&rel)
                };
                (rel.clone(), self.dir.join(&rel), target)
            })
            .collect();
        for (_, _, target) in &moves {
            plain_or_absent(target).map_err(|e| format!("{e}; nothing was changed"))?;
        }
        step("checked", &self.dir);
        if let [(_, staged, target)] = &moves[..] {
            plain_or_absent(target).map_err(|e| format!("{e}; nothing was changed"))?;
            step("renaming", &self.dir);
            rename_in(staged, target, 0).map_err(|e| {
                format!(
                    "could not move the export to '{}': {e}; the previous file is unchanged",
                    target.display()
                )
            })?;
            step("published", &self.dir);
            return Ok(());
        }
        let aside_dir = self.dir.join(".ba-previous");
        std::fs::create_dir(&aside_dir).map_err(|e| e.to_string())?;
        let mut undo = Undo::default();
        let result = (|| -> Result<(), String> {
            for (rel, _, target) in &moves {
                // Checked again: something may have replaced it since.
                if plain_or_absent(target)? {
                    let aside = aside_dir.join(rel);
                    if let Some(dir) = aside.parent() {
                        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                    }
                    std::fs::rename(target, &aside)
                        .map_err(|e| format!("could not move '{}' aside: {e}", target.display()))?;
                    undo.set_aside.push((target.clone(), aside));
                }
            }
            step("set aside", &self.dir);
            for (index, (_, staged, target)) in moves.iter().enumerate() {
                if let Some(dir) = target.parent() {
                    undo.create_dirs(dir)?;
                }
                rename_in(staged, target, index).map_err(|e| {
                    format!("could not move the export to '{}': {e}", target.display())
                })?;
                undo.published.push(target.clone());
            }
            step("published", &self.dir);
            Ok(())
        })();
        let Err(error) = result else {
            return Ok(());
        };
        match undo.restore() {
            Ok(()) => Err(format!("{error}; the previous export is unchanged")),
            Err(left) => {
                self.keep = true;
                Err(format!(
                    "{error}; restoring the previous export failed too: {}",
                    left.join("; ")
                ))
            }
        }
    }
}

/// What a publication changed so far, to take back.
#[derive(Default)]
struct Undo {
    /// (target, where its previous file is now)
    set_aside: Vec<(PathBuf, PathBuf)>,
    /// New files in place.
    published: Vec<PathBuf>,
    /// Directories it created, outermost first.
    created: Vec<PathBuf>,
}

impl Undo {
    fn create_dirs(&mut self, dir: &Path) -> Result<(), String> {
        let missing: Vec<&Path> = dir
            .ancestors()
            .take_while(|d| !d.as_os_str().is_empty() && std::fs::symlink_metadata(d).is_err())
            .collect();
        for d in missing.into_iter().rev() {
            std::fs::create_dir(d)
                .map_err(|e| format!("could not create '{}': {e}", d.display()))?;
            self.created.push(d.to_path_buf());
        }
        Ok(())
    }

    /// Removes the new files and directories and moves the previous files back; what it could
    /// not undo, each saying where things are.
    fn restore(self) -> Result<(), Vec<String>> {
        let mut left = Vec::new();
        for file in self.published.iter().rev() {
            if let Err(e) = std::fs::remove_file(file) {
                left.push(format!("the new '{}' stays ({e})", file.display()));
            }
        }
        for (target, aside) in self.set_aside.iter().rev() {
            if let Err(e) = std::fs::rename(aside, target) {
                left.push(format!(
                    "the previous '{}' is at '{}' ({e})",
                    target.display(),
                    aside.display()
                ));
            }
        }
        for dir in self.created.iter().rev() {
            let _ = std::fs::remove_dir(dir);
        }
        if left.is_empty() { Ok(()) } else { Err(left) }
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

fn parent_of(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn staged_files(root: &Path, rel: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in std::fs::read_dir(root.join(rel)).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let rel = rel.join(entry.file_name());
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        if kind.is_dir() {
            staged_files(root, &rel, out)?;
        } else if kind.is_file() {
            out.push(rel);
        } else {
            return Err(format!("not a regular staged output: {}", rel.display()));
        }
    }
    Ok(())
}

/// What the receipt says, and who contributes most to each limit.
pub(crate) struct Receipt {
    pub value: Value,
    top: BTreeMap<&'static str, Vec<(String, u64)>>,
}

impl Receipt {
    /// The limits `budget` sets that the export exceeds, as {limit, max, actual, top}.
    pub(crate) fn violations(&self, budget: &Map<String, Value>) -> Vec<Value> {
        LIMITS
            .iter()
            .filter_map(|&limit| {
                let max = budget.get(limit)?.as_u64()?;
                let actual = self.value[limit].as_u64()?;
                (actual > max).then(|| {
                    let top: Vec<Value> = self
                        .top
                        .get(limit)
                        .into_iter()
                        .flatten()
                        .map(|(name, value)| json!({"name": name, "value": value}))
                        .collect();
                    json!({"limit": limit, "max": max, "actual": actual, "top": top})
                })
            })
            .collect()
    }
}

/// A written .glb or .gltf: its JSON and every buffer's bytes (a GLB's BIN chunk is its first,
/// uri-less buffer).
pub(crate) struct GltfFile {
    path: PathBuf,
    glb: bool,
    json: Value,
    buffers: Vec<Vec<u8>>,
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// A relative URI as a path: percent-escapes decoded, as the exporter writes them.
fn uri_path(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && let Some(byte) = uri
                .get(i + 1..i + 3)
                .and_then(|hex| u8::from_str_radix(hex, 16).ok())
        {
            out.push(byte);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn data_uri(uri: &str) -> Option<Result<Vec<u8>, String>> {
    let rest = uri.strip_prefix("data:")?;
    let (head, data) = rest.split_once(',')?;
    Some(if head.ends_with(";base64") {
        base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|e| e.to_string())
    } else {
        Ok(uri_path(data).into_bytes())
    })
}

fn name_of(item: &Value, kind: &str, index: usize) -> String {
    item["name"]
        .as_str()
        .filter(|n| !n.is_empty())
        .map(str::to_string)
        .or_else(|| {
            item["uri"]
                .as_str()
                .filter(|u| !u.starts_with("data:"))
                .map(uri_path)
        })
        .unwrap_or_else(|| format!("{kind} {index}"))
}

/// Width and height of an encoded image from its header, and whether it is KTX2.
fn image_size(bytes: &[u8]) -> Result<(u32, u32, bool), String> {
    if bytes.starts_with(KTX2_ID) {
        let width = le32(bytes, 20).ok_or("truncated KTX2 header")?;
        let height = le32(bytes, 24).ok_or("truncated KTX2 header")?;
        return Ok((width.max(1), height.max(1), true));
    }
    let (width, height) = ba_imaging::texture_cap::encoded_dimensions(bytes)?;
    Ok((width, height, false))
}

/// How a texture's texels take GPU memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Texels {
    /// Uncompressed, bytes a texel.
    Plain(u64),
    /// Block-compressed: block width and height in texels, bytes a block.
    Blocks(u64, u64, u64),
}

/// A KTX2 texture's GPU layout by its vkFormat (VkFormat values of the Vulkan specification).
/// 0 (VK_FORMAT_UNDEFINED) is Basis Universal, transcoded to BC7 or ASTC 4x4: 16 bytes a 4x4
/// block. Depth/stencil pairs and formats not listed count as RGBA8 (4 bytes a texel), as the
/// field description says.
fn ktx2_texels(vk_format: u32) -> Texels {
    use Texels::{Blocks, Plain};
    match vk_format {
        0 => Blocks(4, 4, 16),
        // R4G4_UNORM_PACK8, R8 (9-15), S8_UINT.
        1 | 9..=15 | 127 => Plain(1),
        // 4-4-4-4, 5-6-5, 5-5-5-1 packed (2-8), R8G8 (16-22), R16 (70-76), D16_UNORM.
        2..=8 | 16..=22 | 70..=76 | 124 => Plain(2),
        // R8G8B8, B8G8R8.
        23..=36 => Plain(3),
        // R8G8B8A8, B8G8R8A8, A8B8G8R8 (37-57), A2R10G10B10, A2B10G10R10 (58-69), R16G16 (77-83),
        // R32 (98-100), B10G11R11, E5B9G9R9, X8_D24, D32_SFLOAT (122-126).
        37..=69 | 77..=83 | 98..=100 | 122..=126 => Plain(4),
        // R16G16B16.
        84..=90 => Plain(6),
        // R16G16B16A16 (91-97), R32G32 (101-103), R64 (110-112).
        91..=97 | 101..=103 | 110..=112 => Plain(8),
        // R32G32B32.
        104..=106 => Plain(12),
        // R32G32B32A32 (107-109), R64G64 (113-115).
        107..=109 | 113..=115 => Plain(16),
        // R64G64B64.
        116..=118 => Plain(24),
        // R64G64B64A64.
        119..=121 => Plain(32),
        // BC1, BC4, ETC2 R8G8B8 and R8G8B8A1, EAC R11: 8 bytes a 4x4 block.
        131..=134 | 139 | 140 | 147..=150 | 153 | 154 => Blocks(4, 4, 8),
        // BC2, BC3, BC5, BC6H, BC7, ETC2 R8G8B8A8, EAC R11G11: 16 bytes a 4x4 block.
        135..=138 | 141..=146 | 151 | 152 | 155 | 156 => Blocks(4, 4, 16),
        // ASTC UNORM/SRGB (157-184) and SFLOAT (1000066000-13): 16 bytes a block of its size.
        157..=184 => astc((vk_format - 157) / 2),
        1_000_066_000..=1_000_066_013 => astc(vk_format - 1_000_066_000),
        _ => Plain(4),
    }
}

/// The `index`th ASTC block size in VkFormat order, 16 bytes a block.
fn astc(index: u32) -> Texels {
    const SIZES: [(u64, u64); 14] = [
        (4, 4),
        (5, 4),
        (5, 5),
        (6, 5),
        (6, 6),
        (8, 5),
        (8, 6),
        (8, 8),
        (10, 5),
        (10, 6),
        (10, 8),
        (10, 10),
        (12, 10),
        (12, 12),
    ];
    let (w, h) = SIZES[index as usize];
    Texels::Blocks(w, h, 16)
}

/// GPU bytes of `levels` mip levels from `width` x `height` down (0 or more than the chain has:
/// the full chain to 1x1).
fn level_bytes(width: u32, height: u32, levels: u32, texels: Texels) -> u64 {
    let (mut w, mut h, mut total) = (width.max(1) as u64, height.max(1) as u64, 0u64);
    let mut level = 0;
    loop {
        total += match texels {
            Texels::Plain(bytes) => w * h * bytes,
            Texels::Blocks(bw, bh, bytes) => w.div_ceil(bw) * h.div_ceil(bh) * bytes,
        };
        level += 1;
        if (w == 1 && h == 1) || (levels > 0 && level >= levels) {
            return total;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

/// An encoded texture's width, height and estimated resident GPU bytes: PNG, JPEG and WebP as
/// RGBA8 with a full mip chain (what a browser decodes them to); KTX2 by its format, level count,
/// layers and faces.
fn resident(bytes: &[u8]) -> Result<(u32, u32, u64), String> {
    if bytes.starts_with(KTX2_ID) {
        let field = |at| le32(bytes, at).ok_or("truncated KTX2 header");
        let (format, width, height) = (field(12)?, field(20)?.max(1), field(24)?.max(1));
        let copies = field(32)?.max(1) as u64 * field(36)?.max(1) as u64;
        let levels = field(40)?;
        let total = level_bytes(width, height, levels, ktx2_texels(format)) * copies;
        return Ok((width, height, total));
    }
    let (width, height) = ba_imaging::texture_cap::encoded_dimensions(bytes)?;
    Ok((
        width,
        height,
        level_bytes(width, height, 0, Texels::Plain(4)),
    ))
}

/// Texels in a full mip chain down to 1x1.
#[cfg(test)]
fn mip_texels(width: u32, height: u32) -> u64 {
    let (mut w, mut h, mut total) = (width.max(1) as u64, height.max(1) as u64, 0u64);
    loop {
        total += w * h;
        if w == 1 && h == 1 {
            return total;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

/// How a material's texture slot (`baseColorTexture`, `normalTexture`, ...) reads its image.
fn slot_use(key: &str) -> TextureUse {
    let key = key.to_ascii_lowercase();
    if key.contains("normal") {
        TextureUse::Normal
    } else if ["color", "emissive", "diffuse", "specularglossiness"]
        .iter()
        .any(|k| key.contains(k))
    {
        TextureUse::Colour
    } else {
        TextureUse::Data
    }
}

/// Every texture a material samples, with how: any `...Texture` object holding an index, core
/// and extension slots alike.
fn texture_slots(value: &Value, key: Option<&str>, out: &mut Vec<(usize, TextureUse)>) {
    match value {
        Value::Object(map) => {
            if let (Some(key), Some(index)) = (key, map.get("index").and_then(Value::as_u64))
                && key.ends_with("Texture")
            {
                out.push((index as usize, slot_use(key)));
            }
            for (k, v) in map {
                texture_slots(v, Some(k), out);
            }
        }
        Value::Array(items) => items.iter().for_each(|v| texture_slots(v, None, out)),
        _ => {}
    }
}

/// The images a texture may load: the extension's (KHR_texture_basisu, EXT_texture_webp,
/// EXT_texture_avif) first, the one a renderer that supports it loads, then its fallback source.
fn texture_images(texture: &Value) -> Vec<usize> {
    let mut out: Vec<usize> = ["KHR_texture_basisu", "EXT_texture_webp", "EXT_texture_avif"]
        .iter()
        .filter_map(|ext| texture["extensions"][ext]["source"].as_u64())
        .map(|i| i as usize)
        .collect();
    out.extend(texture["source"].as_u64().map(|i| i as usize));
    out
}

fn merge_use(previous: Option<TextureUse>, next: TextureUse) -> TextureUse {
    match previous {
        Some(prev) if prev != next => TextureUse::Data,
        _ => next,
    }
}

fn top(mut items: Vec<(String, u64)>) -> Vec<(String, u64)> {
    items.retain(|(_, v)| *v > 0);
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(TOP);
    items
}

impl GltfFile {
    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let glb = bytes.starts_with(b"glTF");
        let (json, bin): (Value, Option<Vec<u8>>) = if glb {
            let length = le32(&bytes, 8).ok_or("truncated GLB header")? as usize;
            let bytes = bytes
                .get(..length)
                .ok_or("GLB shorter than its header says")?;
            let (mut json, mut bin) = (None, None);
            let mut at = 12;
            while at + 8 <= bytes.len() {
                let len = le32(bytes, at).unwrap_or(0) as usize;
                let kind = le32(bytes, at + 4).unwrap_or(0);
                let data = bytes
                    .get(at + 8..at + 8 + len)
                    .ok_or("GLB chunk past the end of the file")?;
                match kind {
                    CHUNK_JSON => {
                        json = Some(serde_json::from_slice(data).map_err(|e| e.to_string())?)
                    }
                    CHUNK_BIN if bin.is_none() => bin = Some(data.to_vec()),
                    _ => {}
                }
                at += 8 + len;
            }
            (json.ok_or("GLB without a JSON chunk")?, bin)
        } else {
            (
                serde_json::from_slice(&bytes).map_err(|e| e.to_string())?,
                None,
            )
        };
        let dir = parent_of(path);
        let mut bin = bin;
        let mut buffers = Vec::new();
        for buffer in json["buffers"].as_array().into_iter().flatten() {
            buffers.push(match buffer["uri"].as_str() {
                // EXT_meshopt_compression's fallback buffer holds no bytes: a loader decompresses
                // into it. Only a GLB's first uri-less buffer is its binary chunk.
                None if buffer["extensions"]["EXT_meshopt_compression"]["fallback"] == true => {
                    Vec::new()
                }
                None => bin
                    .take()
                    .ok_or("a buffer has no uri and no GLB binary chunk")?,
                Some(uri) => match data_uri(uri) {
                    Some(data) => data?,
                    None => std::fs::read(dir.join(uri_path(uri)))
                        .map_err(|e| format!("buffer {uri}: {e}"))?,
                },
            });
        }
        Ok(Self {
            path: path.to_path_buf(),
            glb,
            json,
            buffers,
        })
    }

    fn view(&self, index: usize) -> Result<&[u8], String> {
        let view = &self.json["bufferViews"][index];
        let buffer = view["buffer"]
            .as_u64()
            .ok_or("bufferView without a buffer")? as usize;
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let length = view["byteLength"].as_u64().unwrap_or(0) as usize;
        self.buffers
            .get(buffer)
            .and_then(|b| b.get(offset..offset + length))
            .ok_or_else(|| format!("bufferView {index} is outside its buffer"))
    }

    fn image_bytes(&self, index: usize) -> Result<Vec<u8>, String> {
        let image = &self.json["images"][index];
        if let Some(view) = image["bufferView"].as_u64() {
            return self.view(view as usize).map(<[u8]>::to_vec);
        }
        let uri = image["uri"]
            .as_str()
            .ok_or_else(|| format!("image {index} has no data"))?;
        match data_uri(uri) {
            Some(data) => data,
            None => std::fs::read(parent_of(&self.path).join(uri_path(uri)))
                .map_err(|e| format!("image {uri}: {e}")),
        }
    }

    /// Every image a material samples, with how it is read (an image read two ways is data).
    fn image_uses(&self, counted_only: bool) -> BTreeMap<usize, TextureUse> {
        let mut slots = Vec::new();
        for material in self.json["materials"].as_array().into_iter().flatten() {
            texture_slots(material, None, &mut slots);
        }
        let mut uses = BTreeMap::new();
        for (texture, usage) in slots {
            let images = texture_images(&self.json["textures"][texture]);
            let images = if counted_only {
                &images[..images.len().min(1)]
            } else {
                &images[..]
            };
            for &image in images {
                let previous = uses.get(&image).copied();
                uses.insert(image, merge_use(previous, usage));
            }
        }
        uses
    }

    /// The receipt: what this file makes a renderer draw and hold.
    pub(crate) fn measure(&self) -> Result<Receipt, String> {
        let json = &self.json;
        let count = |accessor: &Value| -> u64 {
            accessor
                .as_u64()
                .and_then(|i| json["accessors"][i as usize]["count"].as_u64())
                .unwrap_or(0)
        };
        let meshes = json["meshes"].as_array().cloned().unwrap_or_default();
        // Per mesh: triangles, primitives, and each primitive's material.
        let per_mesh: Vec<(u64, u64, Vec<Option<u64>>)> = meshes
            .iter()
            .map(|mesh| {
                let prims = mesh["primitives"].as_array().cloned().unwrap_or_default();
                let triangles = prims
                    .iter()
                    .map(|p| {
                        let n = if p["indices"].is_null() {
                            count(&p["attributes"]["POSITION"])
                        } else {
                            count(&p["indices"])
                        };
                        match p["mode"].as_u64().unwrap_or(4) {
                            4 => n / 3,
                            5 | 6 => n.saturating_sub(2),
                            _ => 0,
                        }
                    })
                    .sum();
                let materials = prims.iter().map(|p| p["material"].as_u64()).collect();
                (triangles, prims.len() as u64, materials)
            })
            .collect();
        // Instances per mesh: nodes of the default scene that draw it (GPU instancing counts).
        let mut instances = vec![0u64; meshes.len()];
        let roots: Vec<u64> = match json["scenes"].as_array() {
            Some(scenes) if !scenes.is_empty() => {
                let scene = json["scene"].as_u64().unwrap_or(0) as usize;
                scenes
                    .get(scene)
                    .and_then(|s| s["nodes"].as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_u64)
                    .collect()
            }
            _ => (0..json["nodes"].as_array().map_or(0, Vec::len) as u64).collect(),
        };
        let mut stack = roots;
        let mut seen = BTreeSet::new();
        while let Some(index) = stack.pop() {
            if !seen.insert(index) {
                continue;
            }
            let node = &json["nodes"][index as usize];
            if let Some(mesh) = node["mesh"].as_u64().map(|m| m as usize)
                && mesh < instances.len()
            {
                let gpu = &node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"];
                instances[mesh] += gpu
                    .as_object()
                    .and_then(|attrs| attrs.values().next())
                    .map_or(1, count);
            }
            stack.extend(
                node["children"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_u64),
            );
        }
        let mesh_names: Vec<String> = meshes
            .iter()
            .enumerate()
            .map(|(i, m)| name_of(m, "mesh", i))
            .collect();
        let drawn_triangles: Vec<(String, u64)> = per_mesh
            .iter()
            .zip(&instances)
            .zip(&mesh_names)
            .map(|(((t, _, _), n), name)| (name.clone(), t * n))
            .collect();
        let drawn_primitives: Vec<(String, u64)> = per_mesh
            .iter()
            .zip(&instances)
            .zip(&mesh_names)
            .map(|(((_, p, _), n), name)| (name.clone(), p * n))
            .collect();
        let materials = json["materials"].as_array().cloned().unwrap_or_default();
        let mut material_draws = vec![0u64; materials.len()];
        for ((_, _, slots), n) in per_mesh.iter().zip(&instances) {
            for slot in slots.iter().flatten() {
                if let Some(draws) = material_draws.get_mut(*slot as usize) {
                    *draws += n;
                }
            }
        }

        // Textures: the images materials sample, each once.
        let mut texture_bytes = 0u64;
        let mut max_edge = 0u32;
        let mut by_bytes = Vec::new();
        let mut by_edge = Vec::new();
        let images = json["images"].as_array().cloned().unwrap_or_default();
        let mut encoded = vec![0u64; images.len()];
        for (index, _) in self.image_uses(true) {
            let image = images.get(index).ok_or_else(|| {
                format!("a texture names image {index}, which the file has not got")
            })?;
            let bytes = self.image_bytes(index)?;
            let name = name_of(image, "image", index);
            let (w, h, resident) = resident(&bytes).map_err(|e| format!("image '{name}': {e}"))?;
            texture_bytes += resident;
            max_edge = max_edge.max(w.max(h));
            by_bytes.push((name.clone(), resident));
            by_edge.push((name, w.max(h) as u64));
        }
        let counted = by_bytes.len();

        // Bytes: a GLB's length; a .gltf's JSON and every file it references.
        let file_len = std::fs::metadata(&self.path)
            .map_err(|e| e.to_string())?
            .len();
        let mut total = file_len;
        let mut files = BTreeSet::new();
        let mut by_file = Vec::new();
        for (index, image) in images.iter().enumerate() {
            if let Some(view) = image["bufferView"].as_u64() {
                encoded[index] = self.json["bufferViews"][view as usize]["byteLength"]
                    .as_u64()
                    .unwrap_or(0);
            } else if let Some(uri) = image["uri"].as_str() {
                encoded[index] = match data_uri(uri) {
                    Some(_) => uri.len() as u64,
                    None => {
                        let file = parent_of(&self.path).join(uri_path(uri));
                        // A file the export names but did not write: the file is broken, and no
                        // number for it would be true.
                        let len = std::fs::metadata(&file)
                            .map_err(|e| {
                                format!(
                                    "the export references '{}', which is not there ({e})",
                                    file.display()
                                )
                            })?
                            .len();
                        if !self.glb && files.insert(file) {
                            total += len;
                        }
                        len
                    }
                };
            }
            by_file.push((name_of(image, "image", index), encoded[index]));
        }
        for (index, buffer) in json["buffers"].as_array().into_iter().flatten().enumerate() {
            let len = self.buffers.get(index).map_or(0, |b| b.len() as u64);
            if let Some(uri) = buffer["uri"].as_str().filter(|u| !u.starts_with("data:")) {
                let file = parent_of(&self.path).join(uri_path(uri));
                if !self.glb && files.insert(file) {
                    total += len;
                }
            }
            // A buffer's own bytes, without the images it holds (listed above).
            let images_in: u64 = images
                .iter()
                .filter_map(|im| im["bufferView"].as_u64())
                .filter(|&v| {
                    json["bufferViews"][v as usize]["buffer"].as_u64() == Some(index as u64)
                })
                .map(|v| {
                    json["bufferViews"][v as usize]["byteLength"]
                        .as_u64()
                        .unwrap_or(0)
                })
                .sum();
            let name = match buffer["uri"].as_str() {
                Some(uri) if !uri.starts_with("data:") => uri_path(uri),
                _ if self.glb && index == 0 => "binary chunk (geometry, animation)".to_string(),
                _ => format!("buffer {index}"),
            };
            by_file.push((name, len.saturating_sub(images_in)));
        }

        let value = json!({
            "triangles": drawn_triangles.iter().map(|t| t.1).sum::<u64>(),
            "unique_triangles": per_mesh.iter().map(|m| m.0).sum::<u64>(),
            "primitives": drawn_primitives.iter().map(|p| p.1).sum::<u64>(),
            "materials": materials.len(),
            "textures": counted,
            "max_texture_edge": max_edge,
            "texture_bytes": texture_bytes,
            "extensions_required": json["extensionsRequired"].as_array().cloned().unwrap_or_default(),
            "total_bytes": total,
        });
        let material_names: Vec<(String, u64)> = materials
            .iter()
            .enumerate()
            .map(|(i, m)| (name_of(m, "material", i), material_draws[i]))
            .collect();
        let mut tops = BTreeMap::new();
        tops.insert("triangles", top(drawn_triangles));
        tops.insert("primitives", top(drawn_primitives));
        tops.insert("materials", top(material_names));
        tops.insert("textures", top(by_bytes.clone()));
        tops.insert("texture_bytes", top(by_bytes));
        tops.insert("max_texture_edge", top(by_edge));
        tops.insert("total_bytes", top(by_file));
        Ok(Receipt { value, top: tops })
    }

    /// Brings every image's longest side down to `max_edge` (see [`cap_texture`]) and rewrites
    /// the file and the sidecars it changed; the number of images resized.
    pub(crate) fn cap_textures(&mut self, max_edge: u32) -> Result<usize, String> {
        let uses = self.image_uses(false);
        let images = self.json["images"].as_array().cloned().unwrap_or_default();
        let mut views: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut resized = 0;
        for (index, image) in images.iter().enumerate() {
            let bytes = self.image_bytes(index)?;
            let name = name_of(image, "image", index);
            if bytes.starts_with(KTX2_ID) {
                let (w, h, _) = image_size(&bytes)?;
                if w.max(h) > max_edge {
                    return Err(format!(
                        "image '{name}' is KTX2 ({w}x{h}), which max_texture_edge cannot resize after encoding"
                    ));
                }
                continue;
            }
            let usage = uses.get(&index).copied().unwrap_or(TextureUse::Data);
            let Some(new) = cap_texture(&bytes, max_edge, usage, GLTF_IMAGE_QUALITY)
                .map_err(|e| format!("image '{name}': {e}"))?
            else {
                continue;
            };
            resized += 1;
            if let Some(view) = image["bufferView"].as_u64() {
                views.insert(view as usize, new);
            } else if let Some(uri) = image["uri"].as_str() {
                if uri.starts_with("data:") {
                    let head = uri.split_once(',').map_or("data:", |h| h.0);
                    let head = head.trim_end_matches(";base64");
                    self.json["images"][index]["uri"] = json!(format!(
                        "{head};base64,{}",
                        base64::engine::general_purpose::STANDARD.encode(&new)
                    ));
                } else {
                    let file = parent_of(&self.path).join(uri_path(uri));
                    std::fs::write(&file, &new).map_err(|e| format!("{}: {e}", file.display()))?;
                }
            }
        }
        if resized == 0 {
            return Ok(0);
        }
        let touched = self.relayout(views)?;
        self.write(&touched)?;
        Ok(resized)
    }

    /// Packs the buffers holding replaced bufferViews again, every view 4-byte aligned in its
    /// original order; the buffers it changed.
    fn relayout(
        &mut self,
        mut replaced: HashMap<usize, Vec<u8>>,
    ) -> Result<BTreeSet<usize>, String> {
        let touched: BTreeSet<usize> = replaced
            .keys()
            .filter_map(|&v| {
                self.json["bufferViews"][v]["buffer"]
                    .as_u64()
                    .map(|b| b as usize)
            })
            .collect();
        if touched.is_empty() {
            return Ok(touched);
        }
        // Its extension addresses buffer ranges of its own, which moving views would break.
        if self.json["extensionsUsed"]
            .as_array()
            .is_some_and(|e| e.iter().any(|e| e == "EXT_meshopt_compression"))
        {
            return Err(
                "max_texture_edge cannot repack a file that uses EXT_meshopt_compression".into(),
            );
        }
        let count = self.json["bufferViews"].as_array().map_or(0, Vec::len);
        for &buffer in &touched {
            let mut order: Vec<usize> = (0..count)
                .filter(|&v| self.json["bufferViews"][v]["buffer"].as_u64() == Some(buffer as u64))
                .collect();
            order.sort_by_key(|&v| {
                self.json["bufferViews"][v]["byteOffset"]
                    .as_u64()
                    .unwrap_or(0)
            });
            let mut packed = Vec::new();
            for v in order {
                let bytes = match replaced.remove(&v) {
                    Some(bytes) => bytes,
                    None => self.view(v)?.to_vec(),
                };
                packed.resize(packed.len().next_multiple_of(4), 0);
                let view = &mut self.json["bufferViews"][v];
                view["byteOffset"] = json!(packed.len());
                view["byteLength"] = json!(bytes.len());
                packed.extend_from_slice(&bytes);
            }
            packed.resize(packed.len().next_multiple_of(4), 0);
            self.json["buffers"][buffer]["byteLength"] = json!(packed.len());
            self.buffers[buffer] = packed;
        }
        Ok(touched)
    }

    /// Writes the JSON (and a GLB's binary chunk), and the touched buffers kept in files.
    fn write(&mut self, touched: &BTreeSet<usize>) -> Result<(), String> {
        let dir = parent_of(&self.path).to_path_buf();
        for &index in touched {
            match self.json["buffers"][index]["uri"]
                .as_str()
                .map(str::to_string)
            {
                Some(uri) if uri.starts_with("data:") => {
                    self.json["buffers"][index]["uri"] = json!(format!(
                        "data:application/octet-stream;base64,{}",
                        base64::engine::general_purpose::STANDARD.encode(&self.buffers[index])
                    ));
                }
                Some(uri) => {
                    let file = dir.join(uri_path(&uri));
                    std::fs::write(&file, &self.buffers[index])
                        .map_err(|e| format!("{}: {e}", file.display()))?;
                }
                None => {}
            }
        }
        let mut text = serde_json::to_vec(&self.json).map_err(|e| e.to_string())?;
        let bytes = if self.glb {
            text.resize(text.len().next_multiple_of(4), b' ');
            let bin = self.json["buffers"][0]["uri"]
                .is_null()
                .then(|| self.buffers.first())
                .flatten();
            let total = 12 + 8 + text.len() + bin.map_or(0, |b| 8 + b.len());
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(b"glTF");
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&(total as u32).to_le_bytes());
            out.extend_from_slice(&(text.len() as u32).to_le_bytes());
            out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
            out.extend_from_slice(&text);
            if let Some(bin) = bin {
                out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
                out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
                out.extend_from_slice(bin);
            }
            out
        } else {
            text
        };
        std::fs::write(&self.path, bytes).map_err(|e| format!("{}: {e}", self.path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GLB of `json` and `bin`, as an exporter lays one out.
    fn glb(json: &Value, bin: &[u8]) -> Vec<u8> {
        let mut text = serde_json::to_vec(json).unwrap();
        text.resize(text.len().next_multiple_of(4), b' ');
        let mut bin = bin.to_vec();
        bin.resize(bin.len().next_multiple_of(4), 0);
        let total = 12 + 8 + text.len() + 8 + bin.len();
        let mut out = b"glTF".to_vec();
        for word in [2, total as u32, text.len() as u32, CHUNK_JSON] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.extend_from_slice(&text);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn qa_accepts_webp_and_uv_transform_and_detects_transform_collapse() {
        let mut bin: Vec<_> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let start = bin.len();
        image::codecs::webp::WebPEncoder::new_lossless(&mut bin)
            .encode(&[200, 100, 0], 1, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        let doc = json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0,"scale":[1.,0.,1.]},{"mesh":0,"scale":[1e-9,1e-9,1e-9]}],
            "extensionsRequired":["EXT_texture_webp","KHR_texture_transform"],
            "extensionsUsed":["EXT_texture_webp","KHR_texture_transform"],
            "images":[{"bufferView":1,"mimeType":"image/webp"}],
            "textures":[{"extensions":{"EXT_texture_webp":{"source":0}}}],
            "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"extensions":{"KHR_texture_transform":{"offset":[0.25,0.25]}}}}}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[{"buffer":0,"byteLength":start},{"buffer":0,"byteOffset":start,"byteLength":bin.len()-start}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}]
        });
        let qa = glb_qa(&glb(&doc, &bin)).unwrap();
        assert_eq!(qa["triangles"], 2);
        assert_eq!(qa["degenerate_tris"], 1);
        // One surviving geometric edge in the flattened face plus three
        // distinct boundaries in a tiny but well-conditioned triangle.
        assert_eq!(qa["non_manifold_edges"], 4);
    }

    #[test]
    fn qa_accepts_native_point_radius_beside_triangles() {
        let bin: Vec<_> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0., 0.1, 0.2, 0.3]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let doc = json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0},{"mesh":1}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]},
                      {"primitives":[{"mode":0,"attributes":{"POSITION":0,"_RADIUS":1}}]}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                         {"bufferView":1,"componentType":5126,"count":3,"type":"SCALAR"}]
        });
        let qa = glb_qa(&glb(&doc, &bin)).unwrap();
        assert_eq!(qa["triangles"], 1);
        assert_eq!(qa["objects"], 1);
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        ba_imaging::encode_png_rgba8(
            w,
            h,
            &vec![128; (w * h * 4) as usize],
            ba_imaging::PngChannels::Rgba,
        )
        .unwrap()
    }

    /// A KTX2 header: vkFormat, size, layers, faces and levels.
    fn ktx2_with(format: u32, w: u32, h: u32, layers: u32, faces: u32, levels: u32) -> Vec<u8> {
        let mut out = KTX2_ID.to_vec();
        for word in [format, 1, w, h, 0, layers, faces, levels, 0] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.resize(80, 0);
        out
    }

    /// A Basis Universal KTX2 with a full chain (levelCount 0: generated at load).
    fn ktx2(w: u32, h: u32) -> Vec<u8> {
        ktx2_with(0, w, h, 0, 1, 0)
    }

    #[test]
    fn counts_only_triangles_per_instance_and_each_sampled_image_once() {
        let (a, b) = (png(64, 32), ktx2(256, 128));
        let mut bin = a.clone();
        bin.resize(bin.len().next_multiple_of(4), 0);
        let b_at = bin.len();
        bin.extend_from_slice(&b);
        let json = json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_texture_basisu", "EXT_mesh_gpu_instancing"],
            "extensionsRequired": ["KHR_texture_basisu"],
            "scene": 0,
            "scenes": [{"nodes": [0, 3]}],
            "nodes": [
                {"children": [1, 2]},
                {"mesh": 0},
                {"mesh": 0},
                {"mesh": 1, "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": 5}}}},
                {"mesh": 2}
            ],
            "meshes": [
                {"name": "Tris", "primitives": [
                    {"attributes": {"POSITION": 0}, "indices": 1, "material": 0},
                    {"attributes": {"POSITION": 0}, "mode": 1, "indices": 2, "material": 1}
                ]},
                {"name": "Strip", "primitives": [
                    {"attributes": {"POSITION": 3}, "mode": 5},
                    {"attributes": {"POSITION": 3}, "mode": 0}
                ]},
                {"name": "Unplaced", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}
            ],
            "accessors": [
                {"count": 8}, {"count": 36}, {"count": 24}, {"count": 6}, {}, {"count": 4}
            ],
            "materials": [
                {"name": "Painted", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                 "normalTexture": {"index": 1}, "occlusionTexture": {"index": 2}},
                {"name": "Wire"}
            ],
            "textures": [
                {"source": 0},
                {"source": 0, "extensions": {"KHR_texture_basisu": {"source": 1}}},
                {"source": 0}
            ],
            "images": [
                {"name": "Paint", "mimeType": "image/png", "bufferView": 0},
                {"name": "Bumps", "mimeType": "image/ktx2", "bufferView": 1}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": a.len()},
                {"buffer": 0, "byteOffset": b_at, "byteLength": b.len()}
            ],
            "buffers": [{"byteLength": bin.len()}]
        });
        let dir = std::env::temp_dir().join(format!("ba-gltf-receipt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.glb");
        let bytes = glb(&json, &bin);
        std::fs::write(&path, &bytes).unwrap();
        let receipt = GltfFile::read(&path).unwrap().measure().unwrap();
        // Tris: 12 triangles in 2 placements (its lines count nothing); Strip: 4 strip
        // triangles in 4 GPU instances (its points nothing); Unplaced is in no scene node.
        assert_eq!(receipt.value["triangles"], 12 * 2 + 4 * 4);
        assert_eq!(receipt.value["unique_triangles"], 12 + 4 + 12);
        assert_eq!(receipt.value["primitives"], 2 * 2 + 2 * 4);
        assert_eq!(receipt.value["materials"], 2);
        // Paint (PNG, RGBA8) and Bumps (KTX2, 1 byte a texel), each once; full mip chains.
        assert_eq!(receipt.value["textures"], 2);
        assert_eq!(receipt.value["max_texture_edge"], 256);
        assert_eq!(
            receipt.value["texture_bytes"],
            mip_texels(64, 32) * 4 + level_bytes(256, 128, 0, Texels::Blocks(4, 4, 16))
        );
        assert_eq!(mip_texels(64, 32), 2048 + 512 + 128 + 32 + 8 + 2 + 1);
        assert_eq!(
            receipt.value["extensions_required"],
            json!(["KHR_texture_basisu"])
        );
        assert_eq!(receipt.value["total_bytes"], bytes.len());
        let violations = receipt.violations(
            json!({"triangles": 39, "primitives": 12, "texture_bytes": 1})
                .as_object()
                .unwrap(),
        );
        assert_eq!(
            violations,
            vec![
                json!({"limit": "triangles", "max": 39, "actual": 40,
                       "top": [{"name": "Tris", "value": 24}, {"name": "Strip", "value": 16}]}),
                json!({"limit": "texture_bytes", "max": 1, "actual": receipt.value["texture_bytes"],
                       "top": [{"name": "Bumps", "value": level_bytes(256, 128, 0, Texels::Blocks(4, 4, 16))},
                               {"name": "Paint", "value": mip_texels(64, 32) * 4}]}),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ktx2_counts_by_its_format_levels_layers_and_faces() {
        let bytes = |b: Vec<u8>| resident(&b).unwrap().2;
        // Basis: BC7/ASTC 4x4 blocks, each level rounded up to whole blocks.
        assert_eq!(bytes(ktx2(8, 8)), 4 * 16 + 16 + 16 + 16);
        // RGBA16F, one level, 8 bytes a texel.
        assert_eq!(bytes(ktx2_with(97, 256, 128, 0, 1, 1)), 256 * 128 * 8);
        // RGBA8 cubemap, 2 levels: six faces.
        assert_eq!(bytes(ktx2_with(37, 16, 16, 0, 6, 2)), (256 + 64) * 4 * 6);
        // RGBA32F array of 3 layers, one level.
        assert_eq!(bytes(ktx2_with(109, 4, 4, 3, 1, 1)), 16 * 16 * 3);
        // BC1, 8 bytes a block.
        assert_eq!(bytes(ktx2_with(131, 8, 8, 0, 1, 1)), 4 * 8);
        // An unrecognised format counts as RGBA8.
        assert_eq!(bytes(ktx2_with(1000, 4, 4, 0, 1, 1)), 16 * 4);
    }

    #[test]
    fn ktx2_formats_take_their_vulkan_sizes() {
        // One level of a 12x12 texture: plain formats by texel size, block formats by whole
        // blocks of their size. Every supported VkFormat value, by range.
        let plain = |bytes: u64| 144 * bytes;
        let blocks = |w: u64, h: u64, bytes: u64| 12u64.div_ceil(w) * 12u64.div_ceil(h) * bytes;
        let mut table: Vec<(std::ops::RangeInclusive<u32>, u64)> = vec![
            (0..=0, blocks(4, 4, 16)),
            (1..=1, plain(1)),
            (2..=8, plain(2)),
            (9..=15, plain(1)),
            (16..=22, plain(2)),
            (23..=36, plain(3)),
            (37..=57, plain(4)),
            (58..=69, plain(4)),
            (70..=76, plain(2)),
            (77..=83, plain(4)),
            (84..=90, plain(6)),
            (91..=97, plain(8)),
            (98..=100, plain(4)),
            (101..=103, plain(8)),
            (104..=106, plain(12)),
            (107..=109, plain(16)),
            (110..=112, plain(8)),
            (113..=115, plain(16)),
            (116..=118, plain(24)),
            (119..=121, plain(32)),
            (122..=123, plain(4)),
            (124..=124, plain(2)),
            (125..=126, plain(4)),
            (127..=127, plain(1)),
            (131..=134, blocks(4, 4, 8)),
            (135..=138, blocks(4, 4, 16)),
            (139..=140, blocks(4, 4, 8)),
            (141..=146, blocks(4, 4, 16)),
            (147..=150, blocks(4, 4, 8)),
            (151..=152, blocks(4, 4, 16)),
            (153..=154, blocks(4, 4, 8)),
            (155..=156, blocks(4, 4, 16)),
        ];
        let astc = [
            (4, 4),
            (5, 4),
            (5, 5),
            (6, 5),
            (6, 6),
            (8, 5),
            (8, 6),
            (8, 8),
            (10, 5),
            (10, 6),
            (10, 8),
            (10, 10),
            (12, 10),
            (12, 12),
        ];
        for (i, (w, h)) in astc.into_iter().enumerate() {
            let i = i as u32;
            table.push((157 + 2 * i..=158 + 2 * i, blocks(w, h, 16)));
            table.push((1_000_066_000 + i..=1_000_066_000 + i, blocks(w, h, 16)));
        }
        // Not listed: RGBA8.
        table.push((128..=130, plain(4)));
        table.push((5000..=5000, plain(4)));
        for (range, expected) in table {
            for format in range {
                let header = ktx2_with(format, 12, 12, 0, 1, 1);
                assert_eq!(resident(&header).unwrap().2, expected, "vkFormat {format}");
            }
        }
    }

    #[test]
    fn a_meshopt_fallback_buffer_holds_no_bytes() {
        // EXT_meshopt_compression: buffer 0 is the GLB's binary chunk, buffer 1 the uri-less
        // fallback a loader decompresses into, with nothing stored.
        let json = json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["EXT_meshopt_compression"],
            "buffers": [
                {"byteLength": 8},
                {"byteLength": 4096, "extensions": {"EXT_meshopt_compression": {"fallback": true}}}
            ],
        });
        let dir = std::env::temp_dir().join(format!("ba-gltf-fallback-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.glb");
        std::fs::write(&path, glb(&json, &[0; 8])).unwrap();
        let file = GltfFile::read(&path).unwrap();
        assert_eq!(
            file.buffers.iter().map(Vec::len).collect::<Vec<_>>(),
            [8, 0]
        );
        assert_eq!(file.measure().unwrap().value["triangles"], 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_sidecar_is_an_error_not_zero_bytes() {
        let dir = std::env::temp_dir().join(format!("ba-gltf-missing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.gltf");
        let json = json!({
            "asset": {"version": "2.0"},
            "images": [{"uri": "gone.png"}],
            "buffers": [],
        });
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        let error = GltfFile::read(&path).unwrap().measure().err().unwrap();
        assert!(
            error.contains("gone.png") && error.contains("not there"),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uris_are_percent_decoded_and_slots_read_by_their_meaning() {
        assert_eq!(uri_path("My%20Image.png"), "My Image.png");
        assert_eq!(uri_path("100%.png"), "100%.png");
        assert_eq!(slot_use("baseColorTexture"), TextureUse::Colour);
        assert_eq!(slot_use("emissiveTexture"), TextureUse::Colour);
        assert_eq!(slot_use("sheenColorTexture"), TextureUse::Colour);
        assert_eq!(slot_use("clearcoatNormalTexture"), TextureUse::Normal);
        assert_eq!(slot_use("metallicRoughnessTexture"), TextureUse::Data);
        assert_eq!(slot_use("occlusionTexture"), TextureUse::Data);
    }
}
