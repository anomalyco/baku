//! Which frames and which objects a spatial request names.

use super::capture::{self, ObjectInfo};
use crate::native_core_ops::support::{i64_param, validation};
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::CommandError;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// The most frames one request may evaluate.
pub const MAX_FRAMES: usize = 10_000;

/// Blender's timeline runs from minus this frame to this frame.
pub const FRAME_LIMIT: i64 = 1_048_574;

/// Object types with evaluated geometry; other descendants (armatures, empties, lights,
/// cameras) only carry the hierarchy.
pub const GEOMETRY_TYPES: [&str; 9] = [
    "MESH",
    "CURVE",
    "SURFACE",
    "FONT",
    "META",
    "VOLUME",
    "POINTCLOUD",
    "CURVES",
    "GREASEPENCIL",
];

/// The integer at `key`; `None` when the request leaves it out. A value that is not an
/// integer is refused rather than passed over.
fn int_param(params: &Value, key: &str) -> Result<Option<i64>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => i64_param(params, key)
            .map(Some)
            .ok_or_else(|| validation(format!("'{key}' must be an integer"))),
    }
}

/// The frame at `key`, which must be on the timeline.
fn frame_param(params: &Value, key: &str) -> Result<Option<i64>, CommandError> {
    let off_timeline = || {
        validation(format!(
            "'{key}' must be an integer frame from -{FRAME_LIMIT} to {FRAME_LIMIT}"
        ))
    };
    match int_param(params, key).map_err(|_| off_timeline())? {
        Some(frame) if !(-FRAME_LIMIT..=FRAME_LIMIT).contains(&frame) => Err(off_timeline()),
        frame => Ok(frame),
    }
}

/// Frames to evaluate: `frame`, a `frame_start`..`frame_end` range (a missing end defaults to the
/// scene range) every `frame_step` frames, or None for the current frame. Every frame is on
/// the timeline.
pub fn frames_param(
    engine: &NativeEngine,
    params: &Value,
) -> Result<Option<Vec<i64>>, CommandError> {
    let frame = frame_param(params, "frame")?;
    let start = frame_param(params, "frame_start")?;
    let end = frame_param(params, "frame_end")?;
    if frame.is_some() && (start.is_some() || end.is_some()) {
        return Err(validation(
            "pass either 'frame' or 'frame_start'/'frame_end', not both",
        ));
    }
    if let Some(f) = frame {
        return Ok(Some(vec![f]));
    }
    if start.is_none() && end.is_none() {
        return Ok(None);
    }
    let step = int_param(params, "frame_step")?.unwrap_or(1).max(1);
    let (scene_start, scene_end) = capture::frame_range(engine);
    let on_timeline = |frame: i32| i64::from(frame).clamp(-FRAME_LIMIT, FRAME_LIMIT);
    let start = start.unwrap_or(on_timeline(scene_start));
    let end = end.unwrap_or(on_timeline(scene_end));
    if end < start {
        return Err(validation(format!(
            "frame_end ({end}) is before frame_start ({start})"
        )));
    }
    // Both ends are on the timeline, so neither the span nor a frame can overflow.
    let count = (end - start) / step + 1;
    if count > MAX_FRAMES as i64 {
        return Err(
            validation(format!("{count} frames requested; at most {MAX_FRAMES}"))
                .with_hint("Use a larger frame_step or a shorter range."),
        );
    }
    Ok(Some((0..count).map(|i| start + i * step).collect()))
}

struct Node {
    kind: String,
    parent: Option<String>,
    children: Vec<String>,
    geometry: bool,
    hide_render: bool,
}

/// Parent links of every scene object.
pub struct Hierarchy {
    nodes: HashMap<String, Node>,
}

impl Hierarchy {
    /// The hierarchy of the objects the scene's names stand for
    /// ([`capture::objects_by_name`]).
    pub fn gather(engine: &NativeEngine) -> Result<Self, CommandError> {
        Ok(Self::from_objects(&capture::objects_by_name(engine)?))
    }

    /// The hierarchy of `objects`. Of several with one name, the first of the active scene
    /// stands for the name, or the first when none is in the scene.
    pub fn from_objects(objects: &[ObjectInfo]) -> Self {
        let mut held: HashMap<&str, &ObjectInfo> = HashMap::new();
        for object in objects {
            let named = held.entry(object.name.as_str()).or_insert(object);
            if object.in_scene && !named.in_scene {
                *named = object;
            }
        }
        let mut nodes: HashMap<String, Node> = held
            .into_values()
            .map(|o| {
                (
                    o.name.clone(),
                    Node {
                        kind: o.kind.clone(),
                        parent: o.parent.clone(),
                        children: Vec::new(),
                        geometry: GEOMETRY_TYPES.contains(&o.kind.as_str()),
                        hide_render: o.hide_render,
                    },
                )
            })
            .collect();
        let mut links: Vec<(String, String)> = nodes
            .iter()
            .filter_map(|(n, node)| node.parent.clone().map(|p| (p, n.clone())))
            .collect();
        links.sort();
        for (parent, child) in links {
            if let Some(p) = nodes.get_mut(&parent) {
                p.children.push(child);
            }
        }
        Hierarchy { nodes }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.nodes.contains_key(name)
    }

    pub fn kind(&self, name: &str) -> Option<&str> {
        self.nodes.get(name).map(|n| n.kind.as_str())
    }

    /// The object and its ancestors, nearest first.
    pub fn chain<'a>(&'a self, name: &'a str) -> Vec<&'a str> {
        let mut out = vec![name];
        while let Some(p) = self
            .nodes
            .get(out[out.len() - 1])
            .and_then(|n| n.parent.as_deref())
        {
            if out.contains(&p) {
                break;
            }
            out.push(p);
        }
        out
    }

    /// What a listed object stands for with include_children: itself when it has geometry, plus
    /// every descendant with geometry that renders (hide_render off). An object with no
    /// geometry anywhere below it stands for itself. Each object is visited once, so parent
    /// links that loop end.
    pub fn members(&self, name: &str) -> Vec<String> {
        let Some(root) = self.nodes.get(name) else {
            return vec![name.to_string()];
        };
        let mut out = Vec::new();
        if root.geometry {
            out.push(name.to_string());
        }
        let mut visited = HashSet::from([name]);
        let mut stack: Vec<&str> = root.children.iter().rev().map(String::as_str).collect();
        while let Some(n) = stack.pop() {
            if !visited.insert(n) {
                continue;
            }
            let Some(node) = self.nodes.get(n) else {
                continue;
            };
            if node.geometry && !node.hide_render {
                out.push(n.to_string());
            }
            stack.extend(node.children.iter().rev().map(String::as_str));
        }
        if out.is_empty() {
            out.push(name.to_string());
        }
        out
    }

    /// The hierarchy an object belongs to for ignore_same_hierarchy: its nearest ancestor (or
    /// itself) among `listed` when given, otherwise its top-level ancestor. Parent links that
    /// loop have no top: the loop's first name stands for it, whichever member is asked.
    pub fn unit<'a>(&'a self, name: &'a str, listed: Option<&[String]>) -> &'a str {
        let chain = self.chain(name);
        if let Some(unit) = listed.and_then(|l| chain.iter().find(|n| l.iter().any(|x| x == *n))) {
            return unit;
        }
        let top = chain[chain.len() - 1];
        self.nodes
            .get(top)
            .and_then(|node| node.parent.as_deref())
            .and_then(|parent| chain.iter().position(|n| *n == parent))
            .and_then(|at| chain[at..].iter().copied().min())
            .unwrap_or(top)
    }
}

/// Unique names of every listed object's members, in order.
pub fn expand_members(h: &Hierarchy, names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for n in names {
        for m in h.members(n) {
            if !out.contains(&m) {
                out.push(m);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::author;
    use super::super::math::identity;
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::engine_abi::ErrorCode;
    use serde_json::json;

    fn frames(engine: &NativeEngine, params: Value) -> Option<Vec<i64>> {
        frames_param(engine, &params).unwrap_or_else(|e| panic!("{params}: {}", e.message))
    }

    fn refused(engine: &NativeEngine, params: Value) -> String {
        match frames_param(engine, &params) {
            Ok(frames) => panic!("{params} gave {} frames", frames.map_or(0, |f| f.len())),
            Err(error) => {
                assert_eq!(error.code, ErrorCode::ValidationError, "{params}");
                error.message
            }
        }
    }

    #[test]
    fn frames_come_from_a_frame_or_a_range() {
        let h = Harness::factory();
        assert_eq!(capture::frame_range(&h.engine), (1, 250));
        assert_eq!(frames(&h.engine, json!({})), None);
        assert_eq!(frames(&h.engine, json!({"frame": null})), None);
        assert_eq!(frames(&h.engine, json!({"frame_step": 5})), None);
        assert_eq!(frames(&h.engine, json!({"frame": 7})), Some(vec![7]));
        assert_eq!(frames(&h.engine, json!({"frame": -3})), Some(vec![-3]));
        assert_eq!(
            frames(&h.engine, json!({"frame_start": 3, "frame_end": 6})),
            Some(vec![3, 4, 5, 6])
        );
        assert_eq!(
            frames(
                &h.engine,
                json!({"frame_start": 1, "frame_end": 10, "frame_step": 4})
            ),
            Some(vec![1, 5, 9])
        );
        assert_eq!(
            frames(
                &h.engine,
                json!({"frame_start": 5, "frame_end": 5, "frame_step": 0})
            ),
            Some(vec![5])
        );
        assert_eq!(
            refused(&h.engine, json!({"frame": 5, "frame_start": 1})),
            "pass either 'frame' or 'frame_start'/'frame_end', not both"
        );
        assert_eq!(
            refused(&h.engine, json!({"frame_start": 9, "frame_end": 3})),
            "frame_end (3) is before frame_start (9)"
        );
    }

    #[test]
    fn a_missing_end_of_the_range_is_the_scenes() {
        let h = Harness::factory();
        assert_eq!(
            frames(&h.engine, json!({"frame_end": 3})),
            Some(vec![1, 2, 3])
        );
        assert_eq!(
            frames(&h.engine, json!({"frame_start": 248})),
            Some(vec![248, 249, 250])
        );
        // A start after the scene's end is an empty range, not one frame.
        assert_eq!(
            refused(&h.engine, json!({"frame_start": 300})),
            "frame_end (250) is before frame_start (300)"
        );
        assert_eq!(
            refused(&h.engine, json!({"frame_end": 0})),
            "frame_end (0) is before frame_start (1)"
        );
    }

    #[test]
    fn frames_stay_on_the_timeline_and_are_counted_without_overflow() {
        let h = Harness::factory();
        for params in [
            json!({"frame_start": i64::MIN, "frame_end": i64::MAX}),
            json!({"frame_start": i64::MIN, "frame_end": -1}),
            json!({"frame_start": 0, "frame_end": i64::MAX}),
            json!({"frame_start": i64::MIN}),
            json!({"frame_end": i64::MAX, "frame_step": i64::MAX}),
            json!({"frame": i64::MAX}),
            json!({"frame": i64::MIN}),
            json!({"frame": FRAME_LIMIT + 1}),
            json!({"frame": -FRAME_LIMIT - 1}),
            json!({"frame": u64::MAX}),
            json!({"frame_start": 1, "frame_end": u64::MAX}),
        ] {
            let message = refused(&h.engine, params.clone());
            assert!(message.contains("1048574"), "{params}: {message}");
        }
        assert_eq!(
            frames(&h.engine, json!({"frame": FRAME_LIMIT})),
            Some(vec![FRAME_LIMIT])
        );
        assert_eq!(
            frames(&h.engine, json!({"frame": -FRAME_LIMIT})),
            Some(vec![-FRAME_LIMIT])
        );

        let most = frames(&h.engine, json!({"frame_start": 1, "frame_end": 10_000})).unwrap();
        assert_eq!((most.len(), most[0], most[9_999]), (MAX_FRAMES, 1, 10_000));
        assert_eq!(
            refused(&h.engine, json!({"frame_start": 1, "frame_end": 10_001})),
            "10001 frames requested; at most 10000"
        );
        assert_eq!(
            refused(
                &h.engine,
                json!({"frame_start": -FRAME_LIMIT, "frame_end": FRAME_LIMIT})
            ),
            "2097149 frames requested; at most 10000"
        );
        let whole = frames(
            &h.engine,
            json!({"frame_start": -FRAME_LIMIT, "frame_end": FRAME_LIMIT, "frame_step": 1000}),
        )
        .unwrap();
        assert_eq!(whole.len(), 2098);
        assert_eq!(
            (whole[0], whole[1], whole[2097]),
            (-FRAME_LIMIT, -FRAME_LIMIT + 1000, FRAME_LIMIT - 148)
        );
        assert_eq!(
            frames(
                &h.engine,
                json!({"frame_start": -5, "frame_end": 5, "frame_step": i64::MAX})
            ),
            Some(vec![-5])
        );
    }

    #[test]
    fn whole_floats_are_frames_and_other_values_are_refused() {
        let h = Harness::factory();
        assert_eq!(frames(&h.engine, json!({"frame": 10.0})), Some(vec![10]));
        assert_eq!(
            frames(
                &h.engine,
                json!({"frame_start": 1.0, "frame_end": 9.0, "frame_step": 4.0})
            ),
            Some(vec![1, 5, 9])
        );
        assert_eq!(
            refused(&h.engine, json!({"frame": 10.0, "frame_start": 1})),
            "pass either 'frame' or 'frame_start'/'frame_end', not both"
        );
        for params in [
            json!({"frame": 10.5}),
            json!({"frame": "10"}),
            json!({"frame": [10]}),
            json!({"frame_start": 1, "frame_end": 2.5}),
            json!({"frame_start": true}),
            json!({"frame_start": 1, "frame_end": 9, "frame_step": 1.5}),
            json!({"frame_start": 1, "frame_end": 9, "frame_step": u64::MAX}),
            json!({"frame_start": 1, "frame_end": 9, "frame_step": "2"}),
        ] {
            let message = refused(&h.engine, params.clone());
            assert!(message.contains("must be"), "{params}: {message}");
        }
    }

    fn node(name: &str, kind: &str, parent: Option<&str>, hide_render: bool) -> ObjectInfo {
        ObjectInfo {
            name: name.to_string(),
            kind: kind.to_string(),
            data: None,
            parent: parent.map(str::to_string),
            matrix_world: identity(),
            location: [0.0; 3],
            rotation_euler: [0.0; 3],
            scale: [1.0; 3],
            bounds_local: None,
            world_bounds: None,
            hide_viewport: false,
            hide_render,
            renders: !hide_render,
            in_scene: true,
            collections: Vec::new(),
            materials: Vec::new(),
        }
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|n| n.to_string()).collect()
    }

    /// Rig (an armature) carries Body, which carries Hat, a hidden Proxy and an Empty with a
    /// Gem below it; Lamp and Rock stand alone.
    fn family() -> Hierarchy {
        Hierarchy::from_objects(&[
            node("Rig", "ARMATURE", None, false),
            node("Body", "MESH", Some("Rig"), false),
            node("Hat", "CURVE", Some("Body"), false),
            node("Proxy", "MESH", Some("Body"), true),
            node("Empty", "EMPTY", Some("Body"), false),
            node("Gem", "MESH", Some("Empty"), false),
            node("Under", "MESH", Some("Proxy"), false),
            node("Lamp", "LIGHT", None, false),
            node("Rock", "MESH", None, true),
        ])
    }

    #[test]
    fn members_are_the_rendered_geometry_below_an_object() {
        let h = family();
        assert!(h.contains("Rig") && !h.contains("Nope"));
        assert_eq!(h.kind("Hat"), Some("CURVE"));
        assert_eq!(h.kind("Nope"), None);
        // A hidden descendant is left out, what it carries is not.
        assert_eq!(h.members("Rig"), names(&["Body", "Gem", "Hat", "Under"]));
        assert_eq!(h.members("Body"), names(&["Body", "Gem", "Hat", "Under"]));
        assert_eq!(h.members("Empty"), names(&["Gem"]));
        // A listed object stands for itself, hidden or without geometry.
        assert_eq!(h.members("Proxy"), names(&["Proxy", "Under"]));
        assert_eq!(h.members("Rock"), names(&["Rock"]));
        assert_eq!(h.members("Lamp"), names(&["Lamp"]));
        assert_eq!(h.members("Nope"), names(&["Nope"]));
        assert_eq!(
            expand_members(&h, &names(&["Empty", "Rig", "Lamp", "Gem"])),
            names(&["Gem", "Body", "Hat", "Under", "Lamp"])
        );
    }

    #[test]
    fn units_are_the_listed_or_the_top_ancestor() {
        let h = family();
        assert_eq!(h.chain("Gem"), ["Gem", "Empty", "Body", "Rig"]);
        assert_eq!(h.chain("Nope"), ["Nope"]);
        assert_eq!(h.unit("Gem", None), "Rig");
        assert_eq!(h.unit("Rig", None), "Rig");
        assert_eq!(h.unit("Lamp", None), "Lamp");
        assert_eq!(h.unit("Nope", None), "Nope");
        let listed = names(&["Body", "Empty", "Lamp"]);
        assert_eq!(h.unit("Gem", Some(&listed)), "Empty");
        assert_eq!(h.unit("Hat", Some(&listed)), "Body");
        assert_eq!(h.unit("Body", Some(&listed)), "Body");
        // Nothing listed above it: the top ancestor.
        assert_eq!(h.unit("Rig", Some(&listed)), "Rig");
        assert_eq!(h.unit("Rock", Some(&listed)), "Rock");
        assert_eq!(h.unit("Gem", Some(&[])), "Rig");
    }

    #[test]
    fn a_parent_loop_ends() {
        let h = Hierarchy::from_objects(&[
            node("A", "MESH", Some("B"), false),
            node("B", "MESH", Some("A"), false),
            node("C", "MESH", Some("B"), false),
            node("D", "EMPTY", Some("D"), false),
            node("E", "MESH", Some("D"), false),
        ]);
        assert_eq!(h.members("A"), names(&["A", "B", "C"]));
        assert_eq!(h.members("B"), names(&["B", "A", "C"]));
        assert_eq!(h.members("C"), names(&["C"]));
        assert_eq!(h.members("D"), names(&["E"]));
        assert_eq!(
            expand_members(&h, &names(&["A", "B", "D"])),
            names(&["A", "B", "C", "E"])
        );
        assert_eq!(h.chain("C"), ["C", "B", "A"]);
        assert_eq!(h.chain("D"), ["D"]);
        // A loop has no top: every member and everything below it is one unit.
        for name in ["A", "B", "C"] {
            assert_eq!(h.unit(name, None), "A", "{name}");
        }
        assert_eq!(h.unit("E", None), "D");
        assert_eq!(h.unit("C", Some(&names(&["B"]))), "B");
    }

    #[test]
    fn the_scene_hierarchy_is_gathered() {
        let mut h = Harness::factory();
        let child =
            author::create_mesh_object(&mut h.engine, "Child", &author::cube(0.5), None).unwrap();
        let (child_handle, parent) = (
            author::object_handle(&h.engine, &child).unwrap(),
            author::object_handle(&h.engine, "Cube").unwrap(),
        );
        h.engine
            .set_ptr(child_handle, "parent", Some(parent))
            .unwrap();
        let hierarchy = Hierarchy::gather(&h.engine).unwrap();
        assert_eq!(hierarchy.members("Cube"), names(&["Cube", "Child"]));
        assert_eq!(hierarchy.unit("Child", None), "Cube");
        assert_eq!(hierarchy.kind("Camera"), Some("CAMERA"));
        h.engine
            .set_json(child_handle, "hide_render", json!(true))
            .unwrap();
        let hierarchy = Hierarchy::gather(&h.engine).unwrap();
        assert_eq!(hierarchy.members("Cube"), names(&["Cube"]));
    }

    #[test]
    fn a_shared_name_is_the_object_of_the_scene() {
        let outside = |mut object: ObjectInfo| {
            object.in_scene = false;
            object
        };
        let scene = [
            node("Root", "EMPTY", None, false),
            node("Prop", "MESH", Some("Root"), false),
        ];
        let reference = outside(node("Prop", "MESH", None, true));
        for objects in [
            vec![scene[0].clone(), scene[1].clone(), reference.clone()],
            vec![reference.clone(), scene[0].clone(), scene[1].clone()],
            vec![scene[0].clone(), reference.clone(), scene[1].clone()],
        ] {
            let h = Hierarchy::from_objects(&objects);
            assert_eq!(h.members("Root"), names(&["Prop"]));
            assert_eq!(h.chain("Prop"), ["Prop", "Root"]);
            assert_eq!(h.unit("Prop", None), "Root");
        }
        // Without one in the scene, the first in the file.
        let h = Hierarchy::from_objects(&[
            outside(node("Root", "EMPTY", None, false)),
            outside(node("Prop", "MESH", Some("Root"), false)),
            reference,
        ]);
        assert_eq!(h.chain("Prop"), ["Prop", "Root"]);
    }

    #[test]
    fn a_linked_namesake_does_not_replace_the_scenes_object() {
        let mut library = Harness::factory();
        let cube = author::object_handle(&library.engine, "Cube").unwrap();
        library
            .engine
            .set_json(cube, "hide_render", json!(true))
            .unwrap();
        let path = library.path("library.blend");
        std::fs::write(&path, library.engine.exact_save()).unwrap();

        let mut h = Harness::factory();
        let (cube, camera) = (
            author::object_handle(&h.engine, "Cube").unwrap(),
            author::object_handle(&h.engine, "Camera").unwrap(),
        );
        h.engine.set_ptr(cube, "parent", Some(camera)).unwrap();
        h.engine
            .library_json(
                "load",
                &json!({"path": path, "link": true, "datablocks": {"objects": ["Cube"]}})
                    .to_string(),
            )
            .unwrap();
        let cubes: Vec<bool> = capture::objects(&h.engine)
            .unwrap()
            .iter()
            .filter(|o| o.name == "Cube")
            .map(|o| o.in_scene)
            .collect();
        assert_eq!(cubes, [true, false]);
        let hierarchy = Hierarchy::gather(&h.engine).unwrap();
        assert_eq!(hierarchy.members("Camera"), names(&["Cube"]));
        assert_eq!(hierarchy.unit("Cube", None), "Camera");
    }
}
