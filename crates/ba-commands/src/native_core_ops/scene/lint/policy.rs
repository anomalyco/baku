//! One suppression policy for scene health codes and evaluated lint kinds.
//! Count distinct rows, not per-frame samples, before ranking and escalation.
use super::selection::Entry;
use crate::native_core_ops::geom;
use ba_data_abi::blend::Value as Record;
use ba_core::dom::NativeEngine;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

/// Object types that render a surface, and so a default material without one of their own.
const SURFACE_TYPES: [&str; 7] = [
    "MESH",
    "CURVE",
    "SURFACE",
    "FONT",
    "META",
    "CURVES",
    "POINTCLOUD",
];
// File, sequence, movie and tiled images read their pixels from disk.
const FILE_SOURCES: [i64; 4] = [1, 2, 3, TILED];
const TILED: i64 = 6;
pub(super) struct Suppression<'a> {
    codes: BTreeSet<&'a str>,
    count: usize,
    matched: BTreeSet<String>,
    report: bool,
}

impl<'a> Suppression<'a> {
    pub fn new(params: &'a Value) -> Self {
        let mut codes: BTreeSet<_> = params["suppress"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let geometry = params["profile"] == "geometry_only";
        if geometry {
            codes.extend([
                "no_material",
                "missing_image",
                "uv_missing",
                "uv_collapsed",
                "uv_flipped",
                "uv_anisotropy",
                "uv_density",
            ]);
        }
        if codes.contains("missing_texture") {
            codes.insert("missing_image");
        }
        Self {
            codes,
            count: 0,
            matched: BTreeSet::new(),
            report: geometry || params.get("suppress").is_some(),
        }
    }

    pub fn keep(&mut self, code: &str) -> bool {
        if !self.codes.contains(code) {
            return true;
        }
        self.count += 1;
        if !self.matched.contains(code) {
            self.matched.insert(code.to_owned());
        }
        false
    }

    /// Material diagnostics live in scene.validate rather than the ranked
    /// spatial findings. Include their actual matches once in an opt-in
    /// receipt, without adding info rows to lint's seams or warning budget.
    pub fn count_materials(
        &mut self,
        engine: &NativeEngine,
        params: &Value,
        objects: &[Entry],
        surfaces: &HashMap<&str, &geom::Surface>,
    ) {
        if self.codes.contains("no_material") {
            let listed = params["objects"].as_array();
            let file = engine.document();
            // An object that renders a surface with no material on any slot
            // and none assigned by its geometry nodes.
            for Entry { info: object, old } in objects {
                if object.renders
                    && SURFACE_TYPES.contains(&object.kind.as_str())
                    && surfaces.contains_key(object.name.as_str())
                    && object.materials.iter().all(Option::is_none)
                    && listed.is_none_or(|names| names.iter().any(|n| n == object.name.as_str()))
                    && !file.get(*old).is_some_and(nodes_set_material)
                {
                    self.keep("no_material");
                }
            }
        }
        if self.codes.contains("missing_image") {
            for _ in 0..missing_images(engine) {
                self.keep("missing_image");
            }
        }
    }

    pub fn receipt(self, result: &mut Value) {
        if self.report {
            result["suppressed_count"] = json!(self.count);
            result["suppressed_codes"] = json!(self.matched);
        }
    }
}

// Whether a node tree, or a group nested in it, holds a node of this type.
// Each tree is read once, however many nodes use it.
fn tree_holds(tree: Record<'_>, idname: &str) -> bool {
    let mut seen = HashSet::from([tree.old()]);
    let mut pending = VecDeque::from([tree]);
    while let Some(tree) = pending.pop_front() {
        for node in tree.list("nodes") {
            if node.string("idname") == idname {
                return true;
            }
            if let Some(group) = node.follow("id")
                && group.ty() == "bNodeTree"
                && seen.insert(group.old())
            {
                pending.push_back(group);
            }
        }
    }
    false
}

// Whether a Geometry Nodes modifier that renders assigns a material.
fn nodes_set_material(object: Record<'_>) -> bool {
    const RENDER: i64 = 1 << 1;
    object.list("modifiers").any(|modifier| {
        modifier.ty() == "NodesModifierData"
            && modifier.int("modifier.mode") & RENDER != 0
            && modifier
                .follow("node_group")
                .is_some_and(|tree| tree_holds(tree, "GeometryNodeSetMaterial"))
    })
}

// A file path as stored: `filepath` in newer files and `name` in older ones.
fn stored_path(id: Record<'_>) -> &str {
    if id.field("filepath").is_some() {
        id.string("filepath")
    } else {
        id.string("name")
    }
}

/// Where a stored path points. `//` paths start at the folder of the file
/// that owns the datablock; without one they name no file, and are never
/// read from the filesystem root.
fn located(raw: &str, folder: Option<&Path>) -> Option<PathBuf> {
    match raw.strip_prefix("//") {
        Some(relative) => folder.map(|folder| folder.join(relative)),
        None => Some(PathBuf::from(raw)),
    }
}

fn present(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

// The file of one UDIM tile, when the path carries a tile token. Tiles are
// numbered from 1001, ten to a row.
fn tile_path(path: &str, tile: i64) -> Option<String> {
    const FIRST: i64 = 1001;
    const LAST: i64 = 2000;
    if !(FIRST..=LAST).contains(&tile) {
        return None;
    }
    if path.contains("<UDIM>") {
        return Some(path.replace("<UDIM>", &tile.to_string()));
    }
    let (u, v) = ((tile - FIRST) % 10 + 1, (tile - FIRST) / 10 + 1);
    path.contains("<UVTILE>")
        .then(|| path.replace("<UVTILE>", &format!("u{u}_v{v}")))
}

// Whether a file-backed image has no file, as scene.validate decides it.
// Nothing is decoded, so a corrupt file that exists is not missing.
fn missing(image: Record<'_>, folder: Option<&Path>) -> bool {
    let source = image.int("source");
    if !FILE_SOURCES.contains(&source)
        || image.ptr("packedfile") != 0
        || image.ptr("packedfiles.first") != 0
    {
        return false;
    }
    let path = stored_path(image);
    if path.is_empty() {
        return true;
    }
    // A linked image's relative path starts at its library, not at this file.
    let library = image
        .follow("id.lib")
        .map(|library| located(stored_path(library), folder));
    let home = match &library {
        Some(library) => library.as_deref().and_then(Path::parent),
        None => folder,
    };
    let exists = |path: &str| located(path, home).is_some_and(|file| present(&file));
    let tiles: Vec<String> = image
        .list("tiles")
        .filter_map(|tile| tile_path(path, tile.int("tile_number")))
        .collect();
    if source == TILED && !tiles.is_empty() {
        // Every tile's file must exist.
        !tiles.iter().all(|tile| exists(tile))
    } else {
        !exists(path)
    }
}

fn missing_images(engine: &NativeEngine) -> usize {
    let session = engine.file_path();
    let folder = (!session.is_empty())
        .then(|| Path::new(&session).parent().map(Path::to_path_buf))
        .flatten();
    engine
        .document()
        .ids("IM")
        .filter(|image| image.ty() == "Image")
        .filter(|image| missing(*image, folder.as_deref()))
        .count()
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_and_explicit_codes_form_a_union() {
        let params = json!({"profile":"geometry_only","suppress":["uv_missing","seam"]});
        let mut policy = Suppression::new(&params);
        for code in [
            "clipping",
            "near_gap",
            "containment",
            "zero_scale",
            "rig_scale",
            "empty_mesh",
            "degenerate",
            "non_manifold",
        ] {
            assert!(policy.keep(code));
        }
        for code in [
            "uv_missing",
            "seam",
            "uv_missing",
            "no_material",
            "missing_image",
        ] {
            assert!(!policy.keep(code));
        }
        let mut out = json!({});
        policy.receipt(&mut out);
        assert_eq!(
            out,
            json!({"suppressed_count":5,"suppressed_codes":["missing_image","no_material","seam","uv_missing"]})
        );
    }
}
