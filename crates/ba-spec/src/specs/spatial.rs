use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::{Value, json};

fn vec3(description: &str) -> Value {
    json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": description})
}

fn names(description: &str) -> Value {
    json!({"type": "array", "items": {"type": "string", "minLength": 1}, "description": description})
}

fn rect(description: &str) -> Value {
    json!({
        "anyOf": [
            {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            {"type": "null"}
        ],
        "description": description
    })
}

fn depth_pair(description: &str) -> Value {
    json!({
        "anyOf": [
            {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            {"type": "null"}
        ],
        "description": description
    })
}

fn number_or_range(description: &str) -> Value {
    json!({
        "anyOf": [
            {"type": "number"},
            {
                "type": "object",
                "properties": {"min": {"type": "number"}, "max": {"type": "number"}},
                "required": ["min", "max"]
            },
            {"type": "null"}
        ],
        "description": description
    })
}

fn edges(description: &str) -> Value {
    json!({"type": "array", "items": {"type": "string", "enum": ["left", "right", "bottom", "top"]}, "description": description})
}

fn camera_param() -> Value {
    json!({"type": "string", "minLength": 1, "description": "Camera object name. Defaults to the camera Blender renders the frame with: the timeline marker's bound camera, else the scene's active camera."})
}

fn exact_param() -> Value {
    json!({"type": "boolean", "default": false, "description": "Project every evaluated mesh vertex, plus where mesh edges cross the near plane, instead of the eight world bounding-box corners; objects without a mesh fall back to their bounds."})
}

fn include_children_param(what: &str) -> Value {
    json!({"type": "boolean", "default": false, "description": format!("Treat each listed object as itself plus its descendants: {what}. Members are those with geometry (descendants hidden from render skipped), so an armature or empty stands for its meshes.")})
}

fn occlusion_param() -> Value {
    json!({"type": "boolean", "default": false, "description": "Also fill the occlusion row field from a CPU depth buffer of the scene's renderable geometry: transparency ignored (glass occludes), volume-only materials do not occlude, hide_render and camera-invisible objects do not occlude, instances occlude under their instancer's name."})
}

fn occlusion_resolution_param() -> Value {
    json!({"type": "integer", "minimum": 16, "maximum": 4096, "default": 512, "description": "Long side of the occlusion buffer in pixels, frame aspect kept; raise it for subjects only a few pixels across."})
}

fn occluded(parts: bool) -> Value {
    let mut props = json!({
        "unoccluded_fraction": number_or_range("Share of the object's in-frame pixels not hidden by other objects; 1 = nothing in front, null when no pixel is in frame. Over a range, {min, max} across the frames it is in frame."),
        "pixels": number_or_range("Pixels covered in the occlusion buffer (occlusion_buffer); few pixels mean a coarse fraction."),
        "min_frame": {"type": ["integer", "null"], "description": "Range rows: the frame with the smallest unoccluded_fraction."},
        "occluders": {
            "type": "array",
            "description": "Objects in front of it, most hiding first, at most five.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "fraction": {"type": "number", "description": "Share of the enclosing object's or part's in-frame pixels this occluder hides; range rows give its largest share."},
                    "peak_frame": {"type": "integer", "description": "Range rows: frame of that largest share."},
                    "frames": {"type": "integer", "description": "Range rows: frames in which it hides any pixel."},
                    "frame_start": {"type": "integer", "description": "Range rows: first frame it hides any pixel."},
                    "frame_end": {"type": "integer", "description": "Range rows: last frame it hides any pixel."}
                },
                "required": ["name", "fraction"]
            }
        }
    });
    if parts {
        props["parts"] = json!({
            "type": "array",
            "description": "include_children: members partly hidden by anything, their own group included, least visible first.",
            "items": occluded(false)
        });
    } else {
        props["name"] = json!({"type": "string"});
    }
    json!({"type": "object", "properties": props, "required": ["unoccluded_fraction", "pixels", "occluders"]})
}

fn projection_row() -> Value {
    json!({
        "type": "object",
        "description": "Where one object lands in the frame. Frame coordinates run 0..1 with (0, 0) at the bottom-left, like bpy_extras.object_utils.world_to_camera_view; values outside 0..1 are off-frame. Over a frame range the numeric fields become {min, max} and bounds/pixels/cropped/clipped are unions.",
        "properties": {
            "name": {"type": "string"},
            "type": {"type": "string"},
            "in_frame": {"type": "boolean", "description": "Some of the object is inside the frame (in any frame, for a range)."},
            "visible_fraction": number_or_range("Share of the projected extent inside the frame. When clipped contains near, the share is taken over view angles."),
            "frame_coverage": number_or_range("Share of the frame area covered by the projected extent, clipped to the frame."),
            "bounds": rect("Projected extent [u_min, v_min, u_max, v_max] in frame coordinates; null when entirely behind the camera."),
            "pixels": rect("The same extent in render pixels [x_min, y_min, x_max, y_max], top-left origin."),
            "cropped": edges("Frame edges that cut the object; filled only when it is partly in frame."),
            "distance": number_or_range("Distance from the camera to the centre of the object's world bounding box."),
            "depth": depth_pair("[nearest, farthest] depth along the camera's view axis of the projected points; null when behind."),
            "behind_camera": {"type": "boolean", "description": "Every point is behind the camera's near clip plane. Single-frame rows only."},
            "frames_in_frame": {"type": "integer", "description": "Frames in which the object is in frame. Range rows only."},
            "frames_behind": {"type": "integer", "description": "Frames in which the object is entirely behind the camera. Range rows only."},
            "clipped": {"type": "array", "items": {"type": "string", "enum": ["near", "far"]}, "description": "Clip planes crossed: near (part behind the camera) or beyond clip_end."},
            "source": {"type": "string", "enum": ["bounds", "mesh", "origin", "hierarchy_bounds", "hierarchy_exact"], "description": "What was projected: bounding-box corners, evaluated mesh vertices, the origin of an object without bounds, or the union of the members' bounds or exact extents."},
            "included_count": {"type": "integer", "description": "include_children: objects projected as this one unit."},
            "note": {"type": "string", "description": "Present when the object crosses a perspective camera's near plane: bounds and pixels extend past the frame, so read visible_fraction and frame_coverage."},
            "occlusion": {"anyOf": [occluded(true), {"type": "null"}], "description": "occlusion: how much of the object other objects hide, and which."}
        },
        "required": ["name", "type", "in_frame", "visible_fraction", "frame_coverage", "bounds", "pixels", "cropped", "distance", "depth", "clipped", "source"]
    })
}

fn fit_state() -> Value {
    json!({
        "type": "object",
        "properties": {
            "location": vec3("Camera world location."),
            "lens": {"type": "number"},
            "ortho_scale": {"type": "number"},
            "fill": {"type": ["number", "null"], "description": "Group share of the frame along fill_axis."},
            "bounds": rect("Group extent [u_min, v_min, u_max, v_max] in frame coordinates."),
            "cropped": edges("Frame edges cutting the group."),
            "near_clipped": {"type": "boolean", "description": "Part of the group is behind the camera."}
        },
        "required": ["location", "lens", "ortho_scale", "fill", "bounds", "cropped", "near_clipped"]
    })
}

fn surface_filter_props() -> serde_json::Map<String, Value> {
    let v = json!({
        "objects": names("Only these objects are hit-tested. Defaults to every renderable object of the view layer."),
        "exclude": names("Objects never hit.")
    });
    match v {
        Value::Object(m) => m,
        _ => unreachable!(),
    }
}

pub(super) fn clearance_spec() -> CommandSpec {
    let frame = json!({"type":"integer","minimum":-1048574,"maximum":1048574});
    let name = json!({"type":"string","minLength":1});
    let state = json!({"type":"string","enum":["INTERSECTING","CONTACT","NEAR_GAP","DISJOINT"]});
    CommandSpec {
        name: "spatial.clearance".into(),
        category: "spatial".into(),
        summary: "Measure exact mesh gaps for all pairs and frames in one call.".into(),
        description: "World points in scene units, distances in millimetres. Crossing or containment gives zero gap. A negative signed distance denotes penetration; for complex solids it measures a witnessed interior depth, not minimum translation. Use closed solids for containment. Pass a,b or pairs. Choose frame, frames or frame_start and frame_end (inclusive). Batch results are frame-major, pair indices zero-based; failing_frames lists intersections only. min_distance_mm is the minimum nonnegative gap; deepest intersection wins, ties use input order.".into(),
        side_effects: "Restores the playhead; seeking can update simulation caches.".into(),
        cost_hint: "BVH pair search on evaluated triangles.".into(),
        params_schema: json!({"type":"object","additionalProperties":false,"oneOf":[{"required":["a","b"]},{"required":["pairs"]}],"properties":{
            "a":name,"b":name,
            "pairs":{"type":"array","minItems":1,"maxItems":64,"items":{"oneOf":[
                {"type":"object","additionalProperties":false,"required":["a","b"],"properties":{"a":name,"b":name}},
                {"type":"array","minItems":2,"maxItems":2,"items":name}
            ]}},
            "frames":{"type":"array","minItems":1,"maxItems":256,"items":frame},
            "frame_start":frame,"frame_end":frame,"frame_step":{"type":"integer","minimum":1,"default":1},
            "contact_mm":{"type":"number","minimum":0,"default":0.5,"description":"Inclusive contact threshold."},
            "near_gap_mm":{"type":"number","minimum":0,"default":5,"description":"Inclusive near-gap threshold, at least contact_mm."},
            "frame":frame
        }}),
        result_schema: json!({"type":"object","oneOf":[{"required":["a","b","state","gap_mm","signed_distance_mm","closest_a","closest_b"],"properties":{
            "a":{"type":"string"},"b":{"type":"string"},"state":state,
            "gap_mm":{"type":"number","minimum":0},"signed_distance_mm":{"type":"number"},
            "closest_a":vec3("World point on a."),"closest_b":vec3("World point on b.")
        }},{"required":["pairs","worst_frame","worst_pair","worst_state","min_distance_mm","failing_frames","results"],"properties":{
            "pairs":{"type":"array","items":{"type":"array","items":name}},
            "gpu":{"type":"array","items":name,"description":"Meshes evaluated on GPU (unit-weight, translation-only triangle rigs); all others use Blender."},
            "worst_frame":frame,"worst_pair":{"type":"integer"},"worst_state":state,
            "min_distance_mm":{"type":"number","minimum":0},"failing_frames":{"type":"array","items":frame},
            "results":{"type":"array","items":{"type":"object","required":["frame","pair","state","gap_mm","signed_distance_mm"],"properties":{
                "frame":frame,"pair":{"type":"integer"},"state":state,"gap_mm":{"type":"number","minimum":0},"signed_distance_mm":{"type":"number"}
            }}}
        }}]}),
        examples: vec![
            CommandExample{params:json!({"pairs":[{"a":"Foot","b":"Floor"},{"a":"Foot","b":"Pipe"}],"frame_start":1,"frame_end":36}),note:"Check all contacts in one sweep; inspect failing_frames.".into()},
            CommandExample{params:json!({"a":"Foot","b":"Floor"}),note:"Check whether the foot floats.".into()},
        ],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub(super) fn section_spec() -> CommandSpec {
    CommandSpec {
        name: "spatial.section".into(),
        category: "spatial".into(),
        summary: "Slice an evaluated mesh into planar contours, with holes, area and perimeter.".into(),
        description: "Specify axis and value (default z=0) or a world plane. Plane coordinates are dot(point−origin, u or v), in scene units. Areas are squared scene units; holes are negative. On-plane vertices belong to the nonnegative side. Open chains do not contribute area.".into(),
        side_effects: "Restores the playhead; seeking can update simulation caches.".into(),
        cost_hint: "Linear triangle scan plus contour assembly.".into(),
        params_schema: json!({"type":"object","additionalProperties":false,"required":["object"],"properties":{
            "object":{"type":"string","minLength":1},"axis":{"type":"string","enum":["x","y","z"],"default":"z"},
            "value":{"type":"number","default":0},"frame":{"type":"integer","minimum":-1048574,"maximum":1048574},
            "plane":{"type":"object","required":["origin","normal"],"additionalProperties":false,"properties":{"origin":vec3("World point."),"normal":vec3("Nonzero plane normal.")}}
        }}),
        result_schema: json!({"type":"object","required":["object","plane","area","perimeter","loops","open_chains","bounds_2d"],"properties":{
            "object":{"type":"string"},"plane":{"type":"object","properties":{"origin":vec3(""),"normal":vec3(""),"u":vec3(""),"v":vec3("")}},
            "area":{"type":"number"},"perimeter":{"type":"number"},"open_chains":{"type":"integer"},
            "bounds_2d":rect("[u_min,v_min,u_max,v_max], null for an empty cut."),
            "loops":{"type":"array","items":{"type":"object","properties":{
                "kind":{"type":"string","enum":["outer","hole","open"]},"closed":{"type":"boolean"},
                "area":{"type":"number"},"perimeter":{"type":"number"},"bounds_2d":rect("Contour extents."),
                "vertices":{"type":"array","items":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2}}
            }}}
        }}),
        examples: vec![CommandExample{params:json!({"object":"Pipe","axis":"z","value":1}),note:"Measure the pipe wall section.".into()}],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub(super) fn lasso_spec() -> CommandSpec {
    let vec3_or_null = |description: &str| {
        json!({
            "anyOf": [
                {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                {"type": "null"}
            ],
            "description": description
        })
    };
    let poly_2d = |description: &str| {
        json!({
            "type": "array",
            "minItems": 3,
            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            "description": description
        })
    };
    CommandSpec {
        name: "spatial.lasso".into(),
        category: "spatial".into(),
        summary: "Resolve a 2D lasso or rectangle on a rendered PNG or contact sheet into exact 3D surface coordinates, normals, hit objects, and an optional annotated crop PNG.".into(),
        description: "Pure-Rust raycast from a 2D image region (polygon, polygon_px, or rect, top-left origin) through <image>.cam.json camera panel metadata against evaluated renderable solid triangle BVHs. Supports single-frame renders and multi-panel perspective/orthographic contact sheets, optional out_crop annotated PNG output, and emits a structured agent_prompt.".into(),
        side_effects: "Optional out_crop PNG written when requested; temporary playhead evaluation never mutates the active session.".into(),
        cost_hint: "Pure-Rust BVH raycast over dense interior grid (< 15 ms).".into(),
        params_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["image"],
            "oneOf": [
                {"required": ["polygon"]},
                {"required": ["polygon_px"]},
                {"required": ["rect"]}
            ],
            "properties": {
                "image": {"type": "string", "minLength": 1, "description": "Path to rendered PNG image file (single frame or contact sheet)."},
                "polygon": poly_2d("Normalized 2D lasso vertices [[u, v], ...] in [0..1] with top-left origin (0, 0) to (1, 1)."),
                "polygon_px": poly_2d("Pixel-space 2D lasso vertices [[x, y], ...] with top-left origin."),
                "rect": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}, "description": "Normalized 2D rectangle [u0, v0, u1, v1] in [0..1] with top-left origin."},
                "cam_meta": {
                    "anyOf": [
                        {"type": "string", "minLength": 1},
                        {"type": "object"}
                    ],
                    "description": "Camera sidecar JSON file path or inline camera metadata object; defaults to <image>.cam.json (fallback <stem>.cam.json)."
                },
                "scene": {"type": "string", "minLength": 1, "description": "Optional .blend scene file path to evaluate instead of the active session scene."},
                "frame": {"type": "integer", "minimum": -1048574, "maximum": 1048574, "description": "Frame to evaluate at; defaults to cam_meta.frame or the active scene frame."},
                "out_crop": {"type": "string", "minLength": 1, "description": "Optional PNG file path for a cropped view around the lasso with context margin and high-contrast outline."},
                "margin": {"type": "number", "minimum": 0.0, "maximum": 10.0, "default": 0.35, "description": "Context margin around the lasso 2D bounding box as a fraction of its max dimension (minimum 24 px, clamped to image bounds)."},
                "note": {"type": "string", "description": "Optional user comment or repair instruction included in agent_prompt."},
                "objects": names("Only these objects are hit-tested. Defaults to every renderable object visible to the camera."),
                "exclude": names("Objects never hit.")
            }
        }),
        result_schema: json!({
            "type": "object",
            "required": [
                "hit", "rays_cast", "hit_count", "hit_objects", "center", "nearest",
                "normal", "bbox", "radius", "panel", "panels_hit", "frame", "image",
                "image_size", "lasso_bbox_px", "lasso_bbox_norm", "crop", "agent_prompt",
                "elapsed_ms"
            ],
            "properties": {
                "hit": {"type": "boolean"},
                "rays_cast": {"type": "integer", "minimum": 0},
                "hit_count": {"type": "integer", "minimum": 0},
                "hit_objects": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["name", "coverage_pct", "hit_share_pct", "hit_count"],
                        "additionalProperties": false,
                        "properties": {
                            "name": {"type": "string"},
                            "coverage_pct": {"type": "number", "minimum": 0.0, "description": "Percentage of cast lasso rays that hit this object (0..100)."},
                            "hit_share_pct": {"type": "number", "minimum": 0.0, "description": "Percentage of total surface hits accounted for by this object (0..100)."},
                            "hit_count": {"type": "integer", "minimum": 1}
                        }
                    }
                },
                "center": vec3_or_null("Mean 3D world surface hit position of the lassoed patch in meters; null when hit is false."),
                "nearest": vec3_or_null("Closest 3D world surface hit position in the lassoed patch to the camera in meters; null when hit is false."),
                "normal": vec3_or_null("Normalized average outward surface normal of the lassoed patch oriented toward the camera; null when hit is false."),
                "bbox": {
                    "anyOf": [
                        {
                            "type": "object",
                            "required": ["min", "max"],
                            "additionalProperties": false,
                            "properties": {
                                "min": vec3("Minimum 3D surface hit coordinates of the lassoed patch in meters (not full object bounds)."),
                                "max": vec3("Maximum 3D surface hit coordinates of the lassoed patch in meters (not full object bounds).")
                            }
                        },
                        {"type": "null"}
                    ]
                },
                "radius": {"type": "number", "minimum": 0.0, "description": "Maximum Euclidean distance in meters from surface hit center to any 3D hit point in the lassoed patch."},
                "panel": {"type": ["string", "null"], "description": "Primary camera panel name."},
                "panels_hit": {"type": "array", "items": {"type": "string"}},
                "frame": {"type": "integer"},
                "image": {"type": "string"},
                "image_size": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "lasso_bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "lasso_bbox_norm": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "crop": {
                    "anyOf": [
                        {
                            "type": "object",
                            "required": ["path", "rect_px", "width", "height", "bytes"],
                            "additionalProperties": false,
                            "properties": {
                                "path": {"type": "string"},
                                "rect_px": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                                "width": {"type": "integer", "minimum": 1},
                                "height": {"type": "integer", "minimum": 1},
                                "bytes": {"type": "integer", "minimum": 0}
                            }
                        },
                        {"type": "null"}
                    ]
                },
                "out_path": {"type": "string", "description": "Present when out_crop was written; path to the cropped annotated PNG."},
                "note": {"type": "string"},
                "agent_prompt": {"type": "string"},
                "elapsed_ms": {"type": "number", "minimum": 0.0}
            }
        }),
        examples: vec![
            CommandExample {
                params: json!({
                    "image": "/work/hero.png",
                    "polygon": [[0.42, 0.31], [0.56, 0.31], [0.54, 0.48], [0.41, 0.46]],
                    "out_crop": "/work/hero_lasso_crop.png",
                    "note": "fix the dent behind the ear"
                }),
                note: "Resolve a 2D polygon lasso on a rendered PNG into 3D coordinates and write an annotated crop PNG.".into(),
            },
        ],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub(super) fn lint_spec() -> CommandSpec {
    CommandSpec {
        name: "scene.lint".into(),
        category: "scene".into(),
        summary: "Rank crossings, containment, proximity gaps and UV distortion; optionally check rigs or a baseline.".into(),
        description: "Evaluated meshes. Closed solids for parity and sampled max/p95 inward distance. Clipping through 0.5 mm warns as seam; flush faces appear separately in seams (info). Distinct solids separated by a positive gap at or below near_gap_mm warn as near_gap, including 0.1 mm; touch, intersections, containment and farther pairs do not warn. Near-gap findings name both objects and the gap in message and fix_hint. Baseline comparison includes static edits. Density is linear UV scale relative to the mesh median. See ba lint --help.".into(),
        side_effects: "Optional baseline and crop files. Restores the playhead; seeking can update unbaked simulation caches.".into(),
        cost_hint: "Mesh analysis per sampled frame; optional renders for visible findings.".into(),
        params_schema: json!({
            "type":"object","additionalProperties":false,"properties":{
                "profile":{"type":"string","enum":["default","geometry_only"],"default":"default","description":"geometry_only filters material, missing image and UV codes, preserving geometry, near gaps and rig checks."},
                "suppress":{"type":"array","items":{"type":"string","minLength":1},"description":"Additional exact issue codes or finding kinds, e.g. no_material, missing_image (alias missing_texture), uv_density. Filter before counts, --top and --fail-on. Receipt includes matching material health issues."},
                "objects":names("Limit to these meshes. With rig, selected meshes include their armatures; name an armature alone for bone checks. Defaults to renderable meshes and (with rig) scene armatures."),
                "rig":{"type":"boolean","default":false,"description":"Also check scale, bindings, bones (under 0.1 mm, non-finite matrices, local Y twist over 90 degrees), deform weights (sum tolerance 0.02), posed strain by dominant bone, possible fold-overs (signed dihedral change over 120 degrees) and new proper self-crossings. Attribution uses normalized deform weights scaled by modifier masks; envelope coverage is unknown. Compares original mesh data to the evaluated modifier stack at each sample; changed topology or incomplete checks emit warnings. Rig findings include fix_hint."},
                "rig_max_influences":{"type":"integer","minimum":1,"default":4,"description":"With rig, warn above this many positive deform weights per vertex."},
                "rig_max_edge_strain":{"type":"number","minimum":1,"default":1.65,"description":"With rig, maximum posed/rest edge length ratio."},
                "rig_min_edge_ratio":{"type":"number","minimum":0,"maximum":1,"default":0.45,"description":"With rig, minimum posed/rest edge length ratio."},
                "rig_max_area_ratio":{"type":"number","minimum":1,"default":2.2,"description":"With rig, maximum posed/rest triangle area ratio."},
                "rig_min_area_ratio":{"type":"number","minimum":0,"maximum":1,"default":0.25,"description":"With rig, minimum posed/rest triangle area ratio."},
                "camera":{"type":"string","minLength":1,"description":"Camera for visibility and crops; defaults to shot or active camera."},
                "frames":{"type":["array","integer","string"],"items":{"type":"integer"},"minItems":1,"maxItems":10000,"description":"Inclusive start:end, one frame, or explicit frame array."},
                "step":{"type":"integer","minimum":1,"maximum":1048574,"description":"Stride for a start:end range."},
                "include_static":{"type":"boolean","description":"Include static pairs and parent attachments."},
                "near_gap_mm":{"type":"number","minimum":0,"default":10,"description":"Warn on positive gaps up to this distance, including 0.1 mm and stationary props; default 10. Touch, intersections, containment and farther pairs do not warn. Zero disables."},
                "allowlist":{"type":"array","items":{"type":"object","required":["a","b","reason"],"additionalProperties":false,"properties":{"a":{"type":"string","minLength":1},"b":{"type":"string","minLength":1},"reason":{"type":"string","minLength":1}}},"description":"Intentional pairs in either order, with reasons. * matches any string; ? matches one character."},
                "baseline":{"type":"string","minLength":1,"description":"Compare with this earlier snapshot."},
                "save_baseline":{"type":"string","minLength":1,"description":"Save all measurements before ranking."},
                "top":{"type":"integer","minimum":0,"maximum":1000,"default":20,"description":"Maximum returned findings."},
                "fail_on":{"type":"string","enum":["error","warning"],"description":"Opt in to ok=false at this severity. Findings are advisory by default."},
                "crops":{"type":"string","minLength":1,"description":"Directory for highlighted camera PNGs."}
            }
        }),
        result_schema: json!({"type":"object","required":["ok","frames","errors","warnings","findings"],"properties":{
            "ok":{"type":"boolean"},"frames":{"type":"array","items":{"type":"integer"}},
            "errors":{"type":"integer"},"warnings":{"type":"integer"},
            "suppressed_count":{"type":"integer","description":"Matching rows before truncation, including material health issues."},
            "suppressed_codes":{"type":"array","items":{"type":"string"},"description":"Distinct matching codes."},
            "seams":{"type":"array","items":{"type":"object"}},
            "fitted_attachment_count":{"type":"integer","description":"Confirmed head attachments before top-N truncation."},
            "fitted_attachments":{"type":"array","items":{"type":"object"},"description":"Informational fitted head contacts with original contact_kind and measurements."},
            "findings":{"type":"array","items":{"type":"object"}}
        }}),
        examples: vec![CommandExample{params:json!({"frames":"1:48","step":2}),note:"Check a shot every other frame.".into()}],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

pub fn specs() -> Vec<CommandSpec> {
    let mut raycast_props = surface_filter_props();
    raycast_props.insert("origin".into(), vec3("World-space ray origin."));
    raycast_props.insert(
        "direction".into(),
        vec3("World-space ray direction; any non-zero length."),
    );
    raycast_props.insert("max_distance".into(), json!({"type": "number", "exclusiveMinimum": 0.0, "description": "Ignore hits farther than this; unlimited when omitted."}));

    let mut drop_props = surface_filter_props();
    drop_props.insert(
        "name".into(),
        json!({"type": "string", "minLength": 1, "description": "Object to drop."}),
    );
    drop_props.insert("align_to_normal".into(), json!({"type": "boolean", "default": false, "description": "Also rotate the object so its local +Z follows the surface normal at the nearest hit, pivoting on the contact point."}));
    drop_props.insert("offset".into(), json!({"type": "number", "default": 0.0, "description": "Gap to leave above the surface; negative sinks the object in."}));
    drop_props.insert("max_distance".into(), json!({"type": "number", "exclusiveMinimum": 0.0, "description": "Only land on surfaces at most this far below the object's lowest point."}));

    vec![
        clearance_spec(),
        section_spec(),
        lasso_spec(),
        CommandSpec {
            name: "camera.project".into(),
            category: "camera".into(),
            summary: "Reports where objects land in a camera's frame without rendering: frame and pixel bounds, coverage, cropping, occluders. → camera.fit: frame them.".into(),
            description: "View plane used: resolution, pixel aspect, sensor fit, lens shift, perspective or orthographic; geometry evaluated with viewport settings.\nFrame coordinates follow bpy_extras.object_utils.world_to_camera_view, bottom-left origin; pixels use top-left origin.\nParts behind the camera are clipped at the near plane.\nA range returns one min/max summary row per object; without 'camera' the camera is resolved per frame, so ranges follow marker camera switches.".into(),
            side_effects: "Temporarily sets the scene frame while evaluating, then restores it.".into(),
            cost_hint: "Cheap per frame; grows with frames, with vertex count under exact, and with scene triangles under occlusion.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "camera": camera_param(),
                    "objects": names("Objects to project. Omit to list every renderable geometry object of the view layer in frame (render-enabled collection and object; an armature or empty is not renderable, its meshes are), largest coverage first."),
                    "frame": {"type": "integer", "description": "Frame to evaluate at. Defaults to the current frame."},
                    "frame_start": {"type": "integer", "description": "First frame of a range. Defaults to the scene start when only frame_end is given."},
                    "frame_end": {"type": "integer", "description": "Last frame of a range. Defaults to the scene end when only frame_start is given."},
                    "frame_step": {"type": "integer", "minimum": 1, "default": 1, "description": "Stride in frames through the range."},
                    "per_frame": {"type": "boolean", "default": false, "description": "With a range, also return one row per object per frame."},
                    "exact": exact_param(),
                    "include_children": include_children_param("one row per listed object for the union of its members (needs objects)"),
                    "occlusion": occlusion_param(),
                    "occlusion_resolution": occlusion_resolution_param(),
                    "min_coverage": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0, "description": "Without objects: list only objects covering at least this share of the frame."},
                    "limit": {"type": "integer", "minimum": 0, "description": "Without objects: maximum rows returned; visible_count still counts all."}
                },
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "camera": {"type": "string", "description": "The first frame's camera when markers switch cameras inside the range."},
                    "camera_info": {
                        "type": "object",
                        "description": "What the projection used of that camera at the first frame, by bpy's names: type, lens (or ortho_scale), sensor_fit, sensor_width (sensor_height when the fit is VERTICAL), shift_x, shift_y, clip_start, clip_end and matrix_world (evaluated, row-major).",
                        "properties": {
                            "type": {"type": "string"},
                            "lens": {"type": "number"},
                            "ortho_scale": {"type": "number"},
                            "sensor_fit": {"type": "string"},
                            "sensor_width": {"type": "number"},
                            "sensor_height": {"type": "number"},
                            "shift_x": {"type": "number"},
                            "shift_y": {"type": "number"},
                            "clip_start": {"type": "number"},
                            "clip_end": {"type": "number"},
                            "matrix_world": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}, "minItems": 4, "maxItems": 4}
                        }
                    },
                    "candidates": {"type": "integer", "description": "Without objects: renderable geometry objects tested."},
                    "visible_count": {"type": "integer", "description": "Without objects: objects in frame, before limit."},
                    "resolution": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2, "description": "Render size [width, height] in pixels, resolution times percentage."},
                    "frame_start": {"type": "integer"},
                    "frame_end": {"type": "integer"},
                    "frame_count": {"type": "integer"},
                    "objects": {"type": "array", "items": projection_row(), "description": "One row per object: values at the frame, or min/max summaries over a range."},
                    "cameras": {
                        "type": "array",
                        "description": "Present when timeline markers switch cameras inside the range: consecutive evaluated frames per camera.",
                        "items": {
                            "type": "object",
                            "properties": {"camera": {"type": "string"}, "frame_start": {"type": "integer"}, "frame_end": {"type": "integer"}},
                            "required": ["camera", "frame_start", "frame_end"]
                        }
                    },
                    "per_frame": {
                        "type": "array",
                        "description": "Present with per_frame=true.",
                        "items": {
                            "type": "object",
                            "properties": {"frame": {"type": "integer"}, "camera": {"type": "string"}, "objects": {"type": "array", "items": projection_row()}},
                            "required": ["frame", "camera", "objects"]
                        }
                    },
                    "occlusion_buffer": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2, "description": "occlusion: occlusion buffer size [width, height] in pixels."},
                    "hint": {"type": "string", "description": "Present without exact: bounding-box corners were projected."}
                },
                "required": ["camera", "resolution", "frame_start", "frame_end", "frame_count", "objects"]
            }),
            examples: vec![
                CommandExample { params: json!({"objects": ["Cube"]}), note: "Where the cube sits in the active camera's frame now.".into() },
                CommandExample { params: json!({"camera": "Camera", "frame": 24, "min_coverage": 0.01, "limit": 10}), note: "The ten largest objects in frame at frame 24.".into() },
                CommandExample { params: json!({"camera": "Camera", "objects": ["Cube"], "frame_start": 1, "frame_end": 48, "exact": true}), note: "Min/max framing of the cube's mesh over frames 1-48.".into() },
                CommandExample { params: json!({"objects": ["Rig"], "include_children": true, "exact": true}), note: "Framing of a rigged figure: the deformed meshes under the armature as one unit.".into() },
                CommandExample { params: json!({"objects": ["Hero", "Villain"], "include_children": true, "occlusion": true, "frame_start": 1, "frame_end": 120, "frame_step": 4}), note: "How much of each figure is hidden over the shot, by what and when; parts names hidden faces or eyes.".into() },
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        CommandSpec {
            name: "camera.fit".into(),
            category: "camera".into(),
            summary: "Frame objects or solve pose/lens from points or a reference and current render. apply:true edits the camera.".into(),
            description: "With objects: keeps the camera's direction.\nWidth share = group width / frame width; height share = group height / frame height.\nlens mode zooms around the principal point and requires the whole group in front of the camera; on an orthographic camera with center it also shifts the camera sideways to centre the group, keeping its angle.\nAn omitted mode is distance, or lens for an orthographic camera.\nOver a range each frame is measured through that frame's camera; a range spanning several marker cameras is refused.\nWith points (instead of objects): the least-squares fit of the reprojection error, starting from the current camera and from a DLT (6+ points off one plane) or plane-homography start, refined by Levenberg-Marquardt; perspective cameras, at one frame. Pixels are x right and y down from the image's top-left corner in the render's size (resolution times percentage), as camera.project's pixels; a residual is the pixel distance between where the solved camera puts the point and its pixel. solve pose needs 4+ points, pose_lens 6+ not all on one plane, lens 2+; points on one line, a singular fit, or no pose with every point in front of the camera are refused with the reason, not answered with a pose. The result is the camera object's own properties as setting matrix_world writes them (location, the rotation in its rotation_mode) and data.lens in mm.\nWith reference (and render, a render of the current camera at the scene's render size or that size scaled): a reference of another aspect is taken as its largest centred crop at the render's aspect, scaled to the render's size, so that crop is the frame solved for. Coarse to fine over an image pyramid (both images box-filtered by 4, 2, 1 at 512 px; the coarsest level keeps 128 px): at each level the render is block-matched against the reference with 32-pixel patches (one cell per patch, at most 16 along the long side), the coarsest from the images' gross shift, each finer one where the coarser level's pose predicts each cell, so a level searches half a patch around that prediction. A solved level's pose predicts finer cells to within its outlier limit (below) times its factor; the next level solved is the finest whose matcher reaches that far (a quarter patch at its scale), so a start near the reference goes from the coarsest level to the finest. Five points of each correlated cell (its centre and a quarter patch either side) are ray-cast from the camera into what renders (instances included, volume-only faces skipped); each stands for the cell with its own pixel moved by the cell's shift, and the cell takes the one whose reprojection agrees with its match (another than its current one only when better by more than the matcher's 0.25 px), so a patch that moves with the background while its centre sits on a near object (a foreground leaf) pairs the background's depth. The pose is solved as with points, each cell weighted by its correlation and reweighted by its residual with Cauchy weights at 2.3849 robust sigmas (sigma: the median residual length / 1.1774, the median of a 2D Gaussian error's length, at least the matcher's 0.25 px); the choice of points and the solve repeat until the choice holds. Outliers (rejected) are residuals beyond Chauvenet's limit, sigma * sqrt(2 ln(2n)) for n cells. Coarse levels solve the pose, the finest the lens too. A level's pose is taken only when it explains that level's matches better (lower median residual) than the camera it started from; otherwise the level keeps that camera (at the optimum, or when the views differ too much to match), and rms_px says which. rms_px is over the cells used, rms_px_before is their match shift (the render's own error), levels lists each level's scale, cells, used and rms_px. It is a refinement: render again and repeat. rms_px says whether it held: a fraction of a pixel when the matches agree on one camera, several pixels when they do not (the views differ too much, or the reference is not this scene), and that pose is not the reference's. Refused with the reason when no cell correlates (a reference without texture), no matched cell has a surface behind it, or the pairs do not determine the solve.".into(),
            side_effects: "With apply=true, the camera object's world transform (distance, an orthographic lens fit that centres, and points solves of the pose) or its camera data lens/ortho_scale (lens, and points solves of the lens).".into(),
            cost_hint: "Cheap; grows with the number of frames, and with exact (re-measured per candidate position).".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "camera": camera_param(),
                    "objects": names("Objects framed together by their combined world bounds."),
                    "include_children": include_children_param("the group is every member's bounds"),
                    "fill": {"title": "Target share of the frame along fill_axis", "type": "number", "exclusiveMinimum": 0.0, "maximum": 10.0, "default": 0.8},
                    "fill_axis": {"type": "string", "enum": ["max", "width", "height"], "default": "max", "description": "Whether fill measures the width share, the height share, or the larger of the two."},
                    "fill_mode": {"type": "string", "enum": ["union", "min_frame"], "default": "union", "description": "Over a frame range: union fits the union of all frames to fill; min_frame makes every frame reach at least fill while the union stays in frame."},
                    "mode": {"title": "distance moves the camera, lens zooms", "type": "string", "enum": ["distance", "lens"], "description": "distance moves the camera, perspective cameras only; lens changes the focal length, or ortho_scale for orthographic cameras. Omitted: distance, or lens for an orthographic camera."},
                    "center": {"type": "boolean", "default": true, "description": "Also move sideways to centre the group in the frame (distance mode, and lens mode on an orthographic camera); false keeps the camera stationary and only changes the fitted value."},
                    "frame": {"type": "integer", "description": "Frame at which objects and camera are evaluated. Defaults to the current frame."},
                    "frame_start": {"type": "integer", "description": "First frame of a range to fit one camera across. Defaults to the scene start when only frame_end is given."},
                    "frame_end": {"type": "integer", "description": "Last frame of the range. Defaults to the scene end when only frame_start is given."},
                    "frame_step": {"type": "integer", "minimum": 1, "default": 1, "description": "Stride in frames through the range."},
                    "exact": {"type": "boolean", "default": false, "description": "Measure evaluated mesh vertices instead of bounding boxes; objects without a mesh use their bounds, and distance mode re-measures from each candidate position."},
                    "apply": {"title": "Write the fit to the camera; otherwise only report it", "type": "boolean", "default": false, "description": "Write the fitted value to the camera instead of reporting only."},
                    "points": {
                        "title": "2D-3D pairs: pose needs 4+, pose_lens 6+ not on one plane",
                        "type": "array",
                        "description": "Instead of objects: 2D-3D correspondences to solve the camera from. Each is a world point ({world: [x, y, z]}, or {object} for its origin, {object, vertex} for a vertex of its mesh data before modifiers) and the pixel it shows at.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "world": vec3("World point."),
                                "object": {"type": "string"},
                                "vertex": {"type": "integer", "minimum": 0},
                                "pixel": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "[x, y] in pixels from the top-left corner."}
                            },
                            "required": ["pixel"],
                            "additionalProperties": false
                        }
                    },
                    "reference": {"title": "Target image to match; needs render", "type": "string", "description": "Instead of objects: an image file (PNG or JPEG) the camera should reproduce; needs render."},
                    "render": {"type": "string", "description": "With reference: an image file rendered from the current camera at this frame."},
                    "solve": {"type": "string", "enum": ["pose", "pose_lens", "lens"], "default": "pose", "description": "With points or reference: what is solved; the rest keeps its current value."}
                },
                "additionalProperties": false
            }),
            result_schema: json!({"type": "object", "oneOf": [{
                "type": "object",
                "properties": {
                    "camera": {"type": "string"},
                    "mode": {"type": "string", "enum": ["distance", "lens"]},
                    "frame": {"type": "integer", "description": "First evaluated frame."},
                    "frame_count": {"type": "integer"},
                    "source": {"type": "string", "enum": ["bounds", "mesh"], "description": "Bounding-box corners, or evaluated mesh vertices with exact."},
                    "fill_target": {"type": "number"},
                    "fill_axis": {"type": "string", "enum": ["max", "width", "height"]},
                    "fill_mode": {"type": "string", "enum": ["union", "min_frame"]},
                    "binding_frame": {"type": "integer", "description": "min_frame over several frames: the frame with the smallest fill after the fit."},
                    "applied": {"type": "boolean"},
                    "converged": {"type": "boolean", "description": "Target fill and centring reached; false when the distance solve did not converge, or when min_frame could not reach fill without pushing the group out of frame."},
                    "before": fit_state(),
                    "after": fit_state(),
                    "warnings": {"type": "array", "items": {"type": "string"}, "description": "Names the F-curves or drivers setting a fitted channel (location for distance, lens or ortho_scale for lens, and location too when an orthographic lens fit centres), whose animated value replaces the fit at the next frame change, and reports min_frame falling short of fill; emitted on a dry run too."},
                    "per_frame": {
                        "type": "array",
                        "description": "Present for several frames: the framing after the fit at each frame.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "frame": {"type": "integer"},
                                "fill": {"type": ["number", "null"], "description": "Share of the frame along fill_axis."},
                                "visible_fraction": {"type": "number", "description": "Share of the group inside the frame; 1 = fully in frame."},
                                "cropped": edges("Frame edges cutting the group.")
                            },
                            "required": ["frame", "fill", "visible_fraction", "cropped"]
                        }
                    }
                },
                "required": ["camera", "mode", "frame", "frame_count", "source", "fill_target", "fill_axis", "applied", "converged", "before", "after"]
            }, {
                "type": "object",
                "description": "With points or reference: the solved camera.",
                "properties": {
                    "camera": {"type": "string"},
                    "solve": {"type": "string", "enum": ["pose", "pose_lens", "lens"]},
                    "frame": {"type": "integer"},
                    "applied": {"type": "boolean"},
                    "converged": {"type": "boolean", "description": "The refinement reached a minimum within its iteration budget."},
                    "points": {"type": "integer"},
                    "rms_px_before": {"type": ["number", "null"], "description": "RMS reprojection error of the current camera in pixels; null when a point is behind it."},
                    "rms_px": {"type": "number", "description": "RMS reprojection error of the solved camera in pixels."},
                    "residual_px": {"type": "array", "items": {"type": "number"}, "description": "points: per point, in order, the pixel distance between the solved projection and the given pixel."},
                    "matches": {
                        "type": "object",
                        "description": "reference, at the finest level: grid cells, those with a positive correlation, those with a surface behind them, used in the solve, and rejected as outliers.",
                        "properties": {"cells": {"type": "integer"}, "correlated": {"type": "integer"}, "surface": {"type": "integer"}, "used": {"type": "integer"}, "rejected": {"type": "integer"}},
                        "required": ["cells", "correlated", "surface", "used", "rejected"]
                    },
                    "levels": {
                        "type": "array",
                        "description": "reference: each pyramid level solved, coarsest first: its scale (pyramid factor), cells matched, cells used and their rms_px.",
                        "items": {
                            "type": "object",
                            "properties": {"scale": {"type": "integer"}, "cells": {"type": "integer"}, "used": {"type": "integer"}, "rms_px": {"type": "number"}},
                            "required": ["scale", "cells", "used", "rms_px"]
                        }
                    },
                    "reference_crop": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4, "description": "reference of another aspect: the crop [x, y, width, height] in reference pixels taken as the frame."},
                    "location": vec3("The camera object's location property (parent space), scene units."),
                    "rotation_mode": {"type": "string"},
                    "rotation_euler": vec3("Radians; for Euler rotation modes."),
                    "rotation_quaternion": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "[w, x, y, z]; rotation_mode QUATERNION."},
                    "rotation_axis_angle": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "[angle in radians, x, y, z]; rotation_mode AXIS_ANGLE."},
                    "lens": {"type": "number", "description": "Focal length in mm (data.lens)."},
                    "matrix_world": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}, "minItems": 4, "maxItems": 4, "description": "The solved world matrix, row-major."},
                    "warnings": {"type": "array", "items": {"type": "string"}, "description": "Animation or constraints that would replace the solved values."}
                },
                "required": ["camera", "solve", "frame", "applied", "converged", "rms_px_before", "rms_px", "location", "rotation_mode", "lens", "matrix_world"]
            }]}),
            examples: vec![
                CommandExample { params: json!({"objects": ["Cube"]}), note: "Dry run: where the active camera would move to frame the cube at 80%.".into() },
                CommandExample { params: json!({"camera": "Camera", "objects": ["Cube", "Statue"], "fill": 0.6, "mode": "lens", "apply": true}), note: "Zoom the camera so both objects fill 60% of the frame.".into() },
                CommandExample { params: json!({"camera": "CamA", "objects": ["Ball"], "frame_start": 1, "frame_end": 48, "frame_step": 47, "fill": 0.4, "fill_axis": "height", "exact": true}), note: "One position from which the ball's mesh spans 40% of the frame height over its first and last frame together.".into() },
                CommandExample { params: json!({"points": [{"world": [0, 0, 0], "pixel": [256, 300]}, {"object": "Lamp", "pixel": [80, 120]}, {"object": "Table", "vertex": 3, "pixel": [400, 410]}, {"world": [2, 1, 0], "pixel": [450, 260]}], "solve": "pose"}), note: "Where the camera must be for these points to land on these pixels (dry run).".into() },
                CommandExample { params: json!({"reference": "/work/target.png", "render": "/work/round3.png", "solve": "pose", "apply": true}), note: "Move the camera toward the view in target.png, from a render of the current camera.".into() },
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::When("apply".into()),
            returns_image: false,
            plane: CommandPlane::Scene,
        },
        lint_spec(),
        CommandSpec {
            name: "scene.overlaps".into(),
            category: "scene".into(),
            summary: "Finds overlapping object pairs by world bounding boxes or, with exact, mesh intersection. → camera.project: framing.".into(),
            description: "exact only tests pairs whose bounding boxes already overlap (BVH overlap plus triangle-triangle).\nSurfaces that only touch, and overlaps confined to coplanar faces, are not counted.\nContainment is decided by ray parity; meshes should be closed.".into(),
            side_effects: "".into(),
            cost_hint: "Cheap with bounding boxes; grows with triangle counts when exact.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "objects": names("Objects to test. Defaults to every renderable geometry object of the view layer."),
                    "against": names("Restrict testing to pairs between objects and these; omit to test every pair within objects."),
                    "exact": {"type": "boolean", "default": false, "description": "Confirm box overlaps by intersecting evaluated mesh triangles, keeping surface intersections and full containment."},
                    "include_children": include_children_param("objects and against expand to their members"),
                    "ignore_same_hierarchy": {"type": "boolean", "default": false, "description": "Skip pairs within one hierarchy: with include_children, from the same listed object (nearest listed ancestor-or-self); otherwise the same top-level ancestor."},
                    "frame": {"type": "integer", "description": "Frame to evaluate at. Defaults to the current frame."},
                    "limit": {"type": "integer", "minimum": 0, "description": "Cap on pairs and gaps returned; overlap_count still counts all."},
                    "gap": {"type": "boolean", "default": false, "description": "Also report each checked pair that does not overlap, with its bounding-box distance."}
                },
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["aabb", "exact"]},
                    "frame": {"type": "integer"},
                    "objects_checked": {"type": "integer"},
                    "aabb_candidates": {"type": "integer", "description": "Pairs whose world bounding boxes overlap."},
                    "overlap_count": {"type": "integer", "description": "Pairs reported, before limit."},
                    "skipped_same_hierarchy": {"type": "integer", "description": "ignore_same_hierarchy: box-overlapping pairs skipped."},
                    "gaps": {
                        "type": "array",
                        "description": "gap: checked pairs that do not overlap, nearest first.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "string"},
                                "b": {"type": "string"},
                                "distance": {"type": "number", "description": "Distance between the world bounding boxes; a lower bound on surface clearance, 0 when the boxes overlap but the meshes do not under exact."}
                            },
                            "required": ["a", "b", "distance"]
                        }
                    },
                    "pairs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "string"},
                                "b": {"type": "string"},
                                "aabb_overlap": {
                                    "type": "object",
                                    "properties": {"min": vec3(""), "max": vec3("")},
                                    "required": ["min", "max"]
                                },
                                "aabb_overlap_volume": {"type": "number"},
                                "aabb_overlap_fraction": {"type": "number", "description": "Overlap box volume over the smaller bounding-box volume."},
                                "intersecting_tris": {"type": "integer", "description": "exact: triangle pairs whose surfaces cross."},
                                "intersection": {
                                    "anyOf": [
                                        {
                                            "type": "object",
                                            "properties": {"min": vec3(""), "max": vec3("")},
                                            "required": ["min", "max"]
                                        },
                                        {"type": "null"}
                                    ],
                                    "description": "exact: bounds of where the surfaces intersect; null when only contained."
                                },
                                "contained": {"type": ["string", "null"], "enum": ["a_in_b", "b_in_a", null], "description": "exact: one mesh lies entirely inside the other with no surface intersection."}
                            },
                            "required": ["a", "b", "aabb_overlap", "aabb_overlap_volume", "aabb_overlap_fraction"]
                        }
                    }
                },
                "required": ["mode", "frame", "objects_checked", "aabb_candidates", "overlap_count", "pairs"]
            }),
            examples: vec![
                CommandExample { params: json!({}), note: "All bounding-box overlaps among renderable objects.".into() },
                CommandExample { params: json!({"objects": ["Cube"], "against": ["Statue", "Terrain"], "exact": true}), note: "Does the cube's mesh actually intersect the statue or the terrain?".into() },
                CommandExample { params: json!({"objects": ["Rig"], "against": ["Desk"], "include_children": true, "exact": true}), note: "Does the rigged figure's mesh intersect the desk?".into() },
                CommandExample { params: json!({"exact": true, "ignore_same_hierarchy": true}), note: "Intersections between separate hierarchies only (a figure's own parts are not reported).".into() },
            ],
            mutating: false,
            scene_write: crate::schema::SceneWrite::Never,
            returns_image: false,
            plane: CommandPlane::Scene,
        },
    ]
}
