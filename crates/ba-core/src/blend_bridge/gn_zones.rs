//! Control-flow zone helpers and persistent per-frame Simulation Zone cache
//! for the Geometry Nodes interpreter.

use super::gn_volume::FloatGrid;
use super::mesh_nodes::Geo;
use super::nodes_mesh::Scalar;
use ba_data_abi::blend::Blend;
use glam::{Mat4, Quat};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

/// Scene timing metadata read from Blender's active `Scene` datablock.
#[derive(Clone, Copy, Debug)]
pub(super) struct SceneTiming {
    pub start_frame: i32,
    pub current_frame: f32,
    pub fps: f32,
}

impl Default for SceneTiming {
    fn default() -> Self {
        Self {
            start_frame: 1,
            current_frame: 1.0,
            fps: 24.0,
        }
    }
}

impl SceneTiming {
    pub(super) fn from_blend(file: &Blend<'_>) -> Self {
        let Some(scene) = file
            .ids("GLOB")
            .next()
            .and_then(|v| v.follow("curscene"))
            .filter(|v| v.ty() == "Scene")
            .or_else(|| file.ids("SC").next())
        else {
            return Self::default();
        };
        let start_frame = scene.int("r.sfra") as i32;
        let current_frame = scene.int("r.cfra") as i32 as f32 + scene.float("r.subframe");
        let frs_sec = scene.int("r.frs_sec") as f32;
        let frs_base = scene.float("r.frs_sec_base");
        let fps = if frs_sec > 0.0 && frs_base > 0.0 {
            frs_sec / frs_base
        } else if frs_sec > 0.0 {
            frs_sec
        } else {
            24.0
        };
        Self {
            start_frame,
            current_frame,
            fps,
        }
    }

    #[inline]
    pub(super) fn delta_time(&self) -> f32 {
        if self.fps > 0.0 {
            1.0 / self.fps
        } else {
            1.0 / 24.0
        }
    }
}

/// A materialized, self-contained simulation state item (no dangling `Field` DAGs).
#[derive(Clone, Debug)]
pub(super) enum SimItem {
    Geo(Option<Rc<Geo>>),
    Scalar(Scalar),
    Rotation(Quat),
    Matrix(Mat4),
    Material(u64),
    Object(u64),
    Text(String),
    Menu(i32),
    Grid(Option<Rc<FloatGrid>>),
}

/// Key identifying a single Simulation Zone instance.
pub(super) type SimZoneKey = (u64, u64, u64); // (object_old, tree_old, output_node_old)

#[derive(Clone, Default, Debug)]
pub(super) struct SimZoneEntry {
    pub frames: BTreeMap<i32, Vec<SimItem>>,
    pub last_frame: Option<i32>,
}

/// Per-frame cache for Simulation Zones across frame steps.
///
/// Supports forward stepping (reusing the latest cached frame `<= target`),
/// exact-frame cache hits, and backward-seek reset/replay (invalidating frames
/// past `target` and resetting cleanly when seeking to or before `start_frame`).
#[derive(Clone, Default, Debug)]
pub(super) struct SimulationCache {
    zones: HashMap<SimZoneKey, SimZoneEntry>,
}

impl SimulationCache {
    /// Prepare the cache for evaluating `key` at `target_frame` given `start_frame`.
    ///
    /// Returns:
    /// - `Some((frame, state))` for the exact cached frame or the latest cached
    ///   frame strictly before `target_frame` to step forward from.
    /// - `None` if evaluation must start fresh from `start_frame` (including on
    ///   backward seek to `<= start_frame` or when no prior frame is cached).
    pub(super) fn prepare(
        &mut self,
        key: SimZoneKey,
        start_frame: i32,
        target_frame: i32,
    ) -> Option<(i32, Vec<SimItem>)> {
        let entry = self.zones.entry(key).or_default();
        if target_frame <= start_frame {
            entry.frames.clear();
            entry.last_frame = None;
            return None;
        }
        if let Some(last) = entry.last_frame
            && target_frame < last
        {
            // Backward seek: reset cached states after target_frame; if target
            // itself is not cached, we replay cleanly from the nearest earlier
            // cached frame (or start_frame if none).
            entry.frames.split_off(&(target_frame + 1));
            entry.last_frame = entry.frames.keys().next_back().copied();
        }
        entry
            .frames
            .range(..=target_frame)
            .next_back()
            .map(|(&f, items)| (f, items.clone()))
    }

    pub(super) fn store(&mut self, key: SimZoneKey, frame: i32, state: Vec<SimItem>) {
        let entry = self.zones.entry(key).or_default();
        entry.frames.insert(frame, state);
        entry.last_frame = Some(frame);
    }

    #[allow(dead_code)]
    pub(super) fn reset(&mut self) {
        self.zones.clear();
    }
}

/// Compute the set of node indices strictly inside a zone delimited by
/// `input_node` and `output_node` (nodes reachable forward from `input_node`
/// AND backward from `output_node`, excluding `input_node` and `output_node`).
pub(super) fn zone_interior_nodes(
    node_count: usize,
    input_node: usize,
    output_node: usize,
    edges: &[(usize, usize)], // (from_node, to_node)
    extra_seeds: &[usize],
) -> HashSet<usize> {
    let mut fwd_adj = vec![Vec::new(); node_count];
    let mut bwd_adj = vec![Vec::new(); node_count];
    for &(u, v) in edges {
        fwd_adj[u].push(v);
        bwd_adj[v].push(u);
    }
    let mut from_in = vec![false; node_count];
    let mut stack = vec![input_node];
    from_in[input_node] = true;
    for &s in extra_seeds {
        if s < node_count && !from_in[s] {
            from_in[s] = true;
            stack.push(s);
        }
    }
    while let Some(u) = stack.pop() {
        if u == output_node {
            continue;
        }
        for &v in &fwd_adj[u] {
            if !from_in[v] {
                from_in[v] = true;
                stack.push(v);
            }
        }
    }
    let mut to_out = vec![false; node_count];
    stack.push(output_node);
    to_out[output_node] = true;
    while let Some(v) = stack.pop() {
        if v == input_node {
            continue;
        }
        for &u in &bwd_adj[v] {
            if !to_out[u] {
                to_out[u] = true;
                stack.push(u);
            }
        }
    }
    let mut inside = HashSet::new();
    for i in 0..node_count {
        if i != input_node && i != output_node && from_in[i] && to_out[i] {
            inside.insert(i);
        }
    }
    inside
}