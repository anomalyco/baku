use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::{Map, Value, json};

fn vec3(description: &str) -> Value {
    json!({
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
        "description": description
    })
}

/// [`vec3`] with a static default.
fn vec3_default(description: &str, default: Value) -> Value {
    let mut schema = vec3(description);
    schema["default"] = default;
    schema
}

fn scalar_or_vec3(description: &str) -> Value {
    json!({
        "anyOf": [
            {"type": "number"},
            {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
        ],
        "description": description
    })
}

/// [`scalar_or_vec3`] with a static default.
fn scalar_or_vec3_default(description: &str, default: Value) -> Value {
    let mut schema = scalar_or_vec3(description);
    schema["default"] = default;
    schema
}

fn selection() -> Value {
    json!({
        "anyOf": [
            {"type": "string", "enum": ["all"]},
            {
                "type": "object",
                "properties": {
                    "verts": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Vertex indices."},
                    "edges": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Edge indices."},
                    "faces": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Polygon/face indices."},
                    "indices": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "Index list interpreted against the operation's primary element kind."}
                },
                "minProperties": 1,
                "maxProperties": 1,
                "additionalProperties": false
            }
        ],
        "default": "all",
        "description": "Elements to affect, indexed in the bmesh order at this step; faces map to their edges and vertices, edges to their vertices, never upward."
    })
}

/// Build one operation variant of the bmesh pipeline schema.
fn op(name: &str, description: &str, props: Value) -> Value {
    let mut properties = Map::new();
    properties.insert("op".into(), json!({"const": name}));
    if let Value::Object(extra) = props {
        for (key, value) in extra {
            properties.insert(key, value);
        }
    }
    json!({
        "type": "object",
        "description": description,
        "properties": Value::Object(properties),
        "required": ["op"],
        "additionalProperties": false
    })
}

fn mesh_result_schema() -> Value {
    json!({
        "type": "object",
        "required": ["object", "vertices", "triangles"],
        "properties": {
            "object": {"type": "string", "description": "Resulting mesh object."},
            "vertices": {"type": "integer", "minimum": 0, "description": "Vertex count after the operation."},
            "triangles": {"type": "integer", "minimum": 0, "description": "Triangle count after the operation."},
            "gpu_wait_ms": {"type": "number", "minimum": 0},
            "gpu_slot": {"type": "object"}
        },
        "additionalProperties": false
    })
}

fn bbox_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "min": vec3("Minimum corner, in object-local metres."),
            "max": vec3("Maximum corner in object-local metres."),
            "center": vec3("Bounding-box centre in object-local metres."),
            "dimensions": vec3("Bounding-box size per axis in metres.")
        },
        "required": ["min", "max", "center", "dimensions"]
    })
}

/// One boolean operand: a mesh object name or a closed primitive evaluated in world space.
fn operand_schema() -> Value {
    let center = || vec3_default("Centre in evaluated world Blender units.", json!([0, 0, 0]));
    json!({
        "description": "Solid operand: an existing mesh object name (evaluated in world space) or a closed primitive.",
        "oneOf": [
            {
                "type": "string",
                "minLength": 1,
                "description": "Existing mesh object name; its evaluated geometry is used in world space."
            },
            {
                "type": "object",
                "description": "Sphere primitive centred at center.",
                "required": ["type", "radius"],
                "additionalProperties": false,
                "properties": {
                    "type": {"type": "string", "enum": ["sphere"], "const": "sphere"},
                    "radius": {"type": "number", "exclusiveMinimum": 0.0, "description": "Sphere radius in Blender units."},
                    "center": center(),
                    "segments": {"type": "integer", "minimum": 3, "maximum": 2048, "default": 32, "description": "Longitude segments."},
                    "rings": {"type": "integer", "minimum": 2, "maximum": 1024, "default": 16, "description": "Latitude rings."}
                }
            },
            {
                "type": "object",
                "description": "Axis-aligned box primitive centred at center.",
                "required": ["type", "size"],
                "additionalProperties": false,
                "properties": {
                    "type": {"type": "string", "enum": ["box"], "const": "box"},
                    "size": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Full edge lengths [x, y, z] in Blender units, each positive."
                    },
                    "center": center()
                }
            },
            {
                "type": "object",
                "description": "Cylinder primitive centred at center with its axis along Z.",
                "required": ["type", "radius", "height"],
                "additionalProperties": false,
                "properties": {
                    "type": {"type": "string", "enum": ["cylinder"], "const": "cylinder"},
                    "radius": {"type": "number", "exclusiveMinimum": 0.0, "description": "Cylinder radius in Blender units."},
                    "height": {"type": "number", "exclusiveMinimum": 0.0, "description": "Cylinder height in Blender units along the Z axis."},
                    "segments": {"type": "integer", "minimum": 3, "maximum": 2048, "default": 32, "description": "Radial segments."},
                    "center": center()
                }
            }
        ]
    })
}

fn boolean_cutters_schema() -> Value {
    json!({
        "description": "One cutter operand, or a non-empty array of 1..4096 operands.",
        "oneOf": [
            operand_schema(),
            {
                "type": "array",
                "items": operand_schema(),
                "minItems": 1,
                "maxItems": 4096
            }
        ]
    })
}

fn inspect_result_schema(object_nullable: bool, allow_extra: bool) -> Value {
    let object = if object_nullable {
        json!({"type": ["string", "null"], "description": "Name of the new result object, or null when the boolean result is empty."})
    } else {
        json!({"type": "string", "description": "Inspected mesh object."})
    };
    json!({
        "type": "object",
        "required": [
            "object",
            "vertices",
            "triangles",
            "watertight",
            "non_manifold_edges",
            "boundary_edges",
            "connected_components",
            "genus",
            "signed_volume",
            "bbox"
        ],
        "properties": {
            "object": object,
            "vertices": {"type": "integer", "minimum": 0, "description": "Triangle-mesh vertex count."},
            "triangles": {"type": "integer", "minimum": 0, "description": "Triangle count."},
            "watertight": {"type": "boolean", "description": "True when the mesh is closed and every edge is shared by exactly two triangles."},
            "non_manifold_edges": {"type": "integer", "minimum": 0, "description": "Edges with non-manifold incidence (shared by more than two triangles)."},
            "boundary_edges": {"type": "integer", "minimum": 0, "description": "Edges incident to exactly one triangle (open borders)."},
            "connected_components": {"type": "integer", "minimum": 0, "description": "Connected components of the triangle surface."},
            "genus": {"type": ["integer", "null"], "minimum": 0, "description": "Surface genus when closed and well-defined; null otherwise."},
            "signed_volume": {"type": "number", "description": "Signed volume in cubic world Blender units; positive for outward-facing closed meshes."},
            "bbox": {
                "type": "object",
                "required": ["min", "max"],
                "properties": {
                    "min": vec3("Minimum corner in evaluated world Blender units."),
                    "max": vec3("Maximum corner in evaluated world Blender units.")
                },
                "additionalProperties": false
            }
        },
        "additionalProperties": allow_extra
    })
}

/// Every bmesh operation's closed schema: `op` plus its own parameters. The command schema lists
/// only the op names; each op's parameters are documented once, in the ops description
/// ([`ops_schema`]), and the handler checks an entry against its op's schema ([`op_schema`]).
fn op_table() -> Vec<Value> {
    vec![
        op(
            "subdivide",
            "Subdivide selected edges with optional smoothing and fractal displacement. Increases edge and face counts; use before noise_displace for a denser displacement mesh.",
            json!({
                "cuts": {"type": "integer", "minimum": 1, "maximum": 64, "default": 1, "description": "Cuts per selected edge."},
                "smoothness": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0, "description": "Subdivision surface smoothing, linear to fully smoothed."},
                "fractal": {"type": "number", "minimum": 0.0, "default": 0, "description": "Random fractal displacement added to new vertices."},
                "seed": {"type": "integer", "description": "Deterministic fractal random seed."},
                "use_grid_fill": {"type": "boolean", "description": "Fill subdivided regions with a grid instead of fans where possible."},
                "selection": selection()
            }),
        ),
        op(
            "extrude",
            "Extrude selected faces (or edges) and move/scale the new geometry. Adds side walls along the old boundary.",
            json!({
                "offset": vec3_default("Translation applied to the extruded region, in metres.", json!([0, 0, 0])),
                "scale": {"type": "number", "minimum": 0.0, "default": 1, "description": "Scale of the extruded region about its centre."},
                "selection": selection()
            }),
        ),
        op(
            "bevel",
            "Bevel selected edges or vertices, replacing sharp corners with rounded strips.",
            json!({
                "offset": {"type": "number", "minimum": 0.0, "default": 0.05, "description": "Bevel width in metres."},
                "segments": {"type": "integer", "minimum": 1, "maximum": 32, "default": 2, "description": "Bevel segments; more segments give a rounder result."},
                "affect": {"type": "string", "enum": ["EDGES", "VERTICES"], "default": "EDGES", "description": "Bevel edges or vertices."},
                "profile": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5, "description": "Bevel profile, concave to convex."},
                "clamp_overlap": {"type": "boolean", "default": true, "description": "Clamp the offset so bevels do not overlap neighbouring geometry."},
                "selection": selection()
            }),
        ),
        op(
            "smooth",
            "Relax vertex positions with iterative Laplacian-style smoothing. Shrinks fine detail; use small factors to preserve shape.",
            json!({
                "factor": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5, "description": "Smoothing amount per iteration."},
                "iterations": {"type": "integer", "minimum": 1, "maximum": 64, "default": 1, "description": "Smoothing passes."},
                "selection": selection()
            }),
        ),
        op(
            "triangulate",
            "Triangulate selected (or all) polygons, useful before export or collision work.",
            json!({
                "quad_method": {"type": "string", "enum": ["BEAUTY", "FIXED", "ALTERNATE", "SHORT_EDGE", "LONG_EDGE"], "default": "BEAUTY", "description": "Algorithm used to split quads."},
                "ngon_method": {"type": "string", "enum": ["BEAUTY", "EAR_CLIP"], "default": "BEAUTY", "description": "Algorithm used to split ngons."},
                "selection": selection()
            }),
        ),
        op(
            "recalc_normals",
            "Recalculate face normals so they point consistently outward. Run after extrude/join if shading looks inverted.",
            json!({
                "selection": selection()
            }),
        ),
        op(
            "scale_verts",
            "Scale vertices about a centre, optionally restricted to axes. Positions, not the object transform, are changed.",
            json!({
                "scale": scalar_or_vec3_default("Uniform scale factor, or per-axis factors [x, y, z].", json!(1)),
                "center": vec3_default("Scale centre in object-local metres.", json!([0, 0, 0])),
                "axis_mask": {"type": "string", "enum": ["x", "y", "z", "xy", "xz", "yz", "xyz"], "default": "xyz", "description": "Axes that receive the scale; other axes stay unchanged."},
                "selection": selection()
            }),
        ),
        op(
            "transform",
            "Translate, rotate (XYZ Euler degrees) and uniformly scale vertices about the object origin, baking the transform into geometry.",
            json!({
                "translate": vec3_default("Translation in metres.", json!([0, 0, 0])),
                "rotate_degrees": vec3_default("XYZ Euler rotation in degrees.", json!([0, 0, 0])),
                "scale": scalar_or_vec3_default("Uniform scale factor, or per-axis factors.", json!(1)),
                "selection": selection()
            }),
        ),
        op(
            "noise_displace",
            "Displace vertices along their normals with deterministic multi-fractal procedural noise. Useful for terrain, bark or any organic surface variation.",
            json!({
                "strength": {"type": "number", "default": 0.1, "description": "Peak displacement in metres."},
                "scale": {"type": "number", "exclusiveMinimum": 0.0, "default": 1, "description": "Noise frequency in cycles per metre; larger values give finer detail."},
                "seed": {"type": "integer", "description": "Deterministic noise seed."},
                "octaves": {"type": "integer", "minimum": 1, "maximum": 12, "default": 4, "description": "Fractal octaves."},
                "along_normal": {"type": "boolean", "default": true, "description": "Displace along vertex normals instead of along direction."},
                "direction": vec3_default("Fixed displacement direction, used when along_normal is false.", json!([0, 0, 1])),
                "selection": selection()
            }),
        ),
        op(
            "gaussian_deform",
            "Apply a smooth Gaussian-weighted bump or dent, for cheeks, brows, jowls and other soft sculpt-like shaping.",
            json!({
                "center": vec3("Bump/dent centre in object-local metres."),
                "radius": {"type": "number", "exclusiveMinimum": 0.0, "description": "Gaussian falloff radius in metres; vertices beyond roughly 3x this distance barely move."},
                "offset": vec3_default("Directional offset in metres, scaled by the Gaussian weight.", json!([0, 0, 0])),
                "delta": {"type": "number", "default": 0, "description": "Scalar offset along the normal, in metres."},
                "along_normal": {"type": "boolean", "default": true, "description": "Apply delta along each vertex normal instead of using offset."},
                "selection": selection()
            }),
        ),
        op(
            "merge_by_distance",
            "Merge vertices closer together than a distance threshold, welding duplicate seams after joins.",
            json!({
                "distance": {"type": "number", "exclusiveMinimum": 0.0, "description": "Merge radius in metres."},
                "selection": selection()
            }),
        ),
        op(
            "inset",
            "Inset selected faces (individually or as one region) with optional depth, creating a border ring.",
            json!({
                "thickness": {"type": "number", "minimum": 0.0, "default": 0.05, "description": "Inset width in metres."},
                "depth": {"type": "number", "default": 0, "description": "Inset depth along the face normal, in metres."},
                "individual": {"type": "boolean", "default": false, "description": "Inset each face separately instead of the region as a whole."},
                "use_even_offset": {"type": "boolean", "default": true, "description": "Keep the inset width even on non-flat corners."},
                "selection": selection()
            }),
        ),
        op(
            "set_smooth_shading",
            "Toggle smooth or flat face shading for selected (or all) faces. Changes shading flags only, never geometry.",
            json!({
                "smooth": {"type": "boolean", "default": true, "description": "Smooth shading when true, flat shading when false."},
                "selection": selection()
            }),
        ),
    ]
}

/// The op names, in documentation order.
pub fn op_names() -> Vec<String> {
    op_table()
        .iter()
        .filter_map(|op| op["properties"]["op"]["const"].as_str().map(str::to_string))
        .collect()
}

/// The closed schema one `ops` entry of op `name` must match; None for an unknown op.
pub fn op_schema(name: &str) -> Option<Value> {
    op_table()
        .into_iter()
        .find(|op| op["properties"]["op"]["const"] == name)
}

/// The ops list: each entry names its op; its parameters are listed per op in the description.
fn ops_schema() -> Value {
    let mut doc = String::from(
        "Operations applied in order, each {op, ...that op's parameters} on the geometry the earlier ones made. Every op takes selection: 'all' (default) or one of {verts | edges | faces | indices: [int]}, indexed in the bmesh order at that step. Ops take faces (triangulate, recalc_normals, inset, set_smooth_shading), edges (subdivide, bevel; vertices with affect VERTICES) or vertices (the rest), which indices name; faces map to their edges and vertices, edges to their vertices, never upward. extrude takes faces as a region, edges as strips, vertices as wires. Parameters per op:",
    );
    for op in op_table() {
        let name = op["properties"]["op"]["const"].as_str().unwrap_or_default();
        doc.push_str(&format!(
            "\n{name}: {}",
            op["description"].as_str().unwrap_or_default()
        ));
        for (param, schema) in op["properties"].as_object().into_iter().flatten() {
            if param == "op" || param == "selection" {
                continue;
            }
            let text = schema["description"].as_str().unwrap_or_default();
            let low = match (schema.get("minimum"), schema.get("exclusiveMinimum")) {
                (Some(min), _) => min.to_string(),
                (None, Some(min)) => format!(">{min}"),
                (None, None) => String::new(),
            };
            let high = schema
                .get("maximum")
                .map(Value::to_string)
                .unwrap_or_default();
            let bounds = if low.is_empty() && high.is_empty() {
                String::new()
            } else {
                format!(" ({low}..{high})")
            };
            let signature = crate::describe::param(param, schema, false);
            doc.push_str(&format!("\n  {signature}{bounds} {text}"));
        }
    }
    json!({
        "type": "array",
        "minItems": 1,
        "maxItems": 128,
        "title": "Each {op, ...that op's params}; the full describe lists them",
        "description": doc,
        "items": {
            "type": "object",
            "properties": {"op": {"type": "string", "enum": op_names()}},
            "required": ["op"]
        }
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            name: "mesh.bmesh_ops".into(),
            category: "mesh".into(),
            summary: "Runs ordered destructive bmesh operations (subdivide, extrude, bevel, ...) on a mesh. → script.run: other edits.".into(),
            description: "Transactional: if any operation fails, the mesh is left unchanged.\nBuild exact topology from scratch from script.run.".into(),
            side_effects: "Rewrites the object's mesh vertices/edges/faces and shading flags; modifiers, materials and the object transform are untouched.".into(),
            cost_hint: "Grows with vertex count times number of operations.".into(),
            params_schema: json!({
                "type": "object",
                "properties": {
                    "object": {"type": "string", "minLength": 1, "description": "Mesh object to edit."},
                    "ops": ops_schema()
                },
                "required": ["object", "ops"],
                "additionalProperties": false
            }),
            result_schema: json!({
                "type": "object",
                "properties": {
                    "object": {"type": "string"},
                    "vertices": {"type": "integer", "minimum": 0, "description": "Vertex count after the pipeline."},
                    "edges": {"type": "integer", "minimum": 0, "description": "Edge count after the pipeline."},
                    "polygons": {"type": "integer", "minimum": 0, "description": "Face count after the pipeline."},
                    "bbox": bbox_schema(),
                    "ops_applied": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Operation names in applied order."
                    }
                },
                "required": ["object", "vertices", "edges", "polygons", "bbox"]
            }),
            examples: vec![
                CommandExample {
                    params: json!({
                        "object": "Cube",
                        "ops": [
                            {"op": "subdivide", "cuts": 2},
                            {"op": "noise_displace", "strength": 0.05, "scale": 1.5, "seed": 3},
                            {"op": "gaussian_deform", "center": [0, 0, 1], "radius": 0.8, "delta": 0.2},
                            {"op": "smooth", "factor": 0.5, "iterations": 2},
                            {"op": "bevel", "offset": 0.02, "segments": 2, "affect": "EDGES"},
                            {"op": "recalc_normals"}
                        ]
                    }),
                    note: "Sculpt a bumpy, rounded cube from a primitive".into()
                },
                CommandExample {
                    params: json!({
                        "object": "Head",
                        "ops": [
                            {"op": "extrude", "offset": [0, 0, 0.1], "selection": {"faces": [0]}},
                            {"op": "triangulate"},
                            {"op": "set_smooth_shading", "smooth": true}
                        ]
                    }),
                    note: "Extrude one face, triangulate and smooth-shade".into()
                }
            ],
            mutating: true,
            scene_write: crate::schema::SceneWrite::Always,
            returns_image: false,
            plane: CommandPlane::Scene
        },
        sculpt_strokes(),
        remesh(),
        boolean_op(),
        inspect(),
        decimate(),
        from_buffers(), compare(), evaluate(),
    ]
}

fn sculpt_strokes() -> CommandSpec {
    let stroke = json!({
        "type":"object", "additionalProperties":false, "required":["op","radius"],
        "oneOf":[{"required":["at"]},{"required":["curve"]}],
        "anyOf":[
            {"properties":{"op":{"const":"grab"}},"required":["delta"]},
            {"properties":{"op":{"enum":["inflate","deflate","crease","ridge","clay"]}},"required":["strength"]},
            {"properties":{"op":{"enum":["flatten","pinch","smooth"]},"strength":{"type":"number","minimum":0,"maximum":1}},"required":["strength"]}
        ],
        "properties":{
            "op":{"type":"string","enum":["inflate","deflate","crease","ridge","flatten","pinch","grab","smooth","clay"]},
            "at":vec3("Pin in the chosen space, in metres. Use at or curve, never both."),
            "curve":{"type":"array","items":vec3("Polyline point in metres."),"minItems":2,"maxItems":1024},
            "radius":{"type":"number","exclusiveMinimum":0,"description":"Brush radius in metres."},
            "strength":{"type":"number","minimum":0,"description":"Required except for grab. Metres for inflate, deflate, crease, ridge and clay; 0..1 for flatten, pinch and smooth."},
            "delta":vec3("Grab translation in metres. Required for grab."),
            "falloff":{"type":"string","enum":["smooth","sphere","sharp","constant"],"default":"smooth"},
            "mirror":{"type":"string","enum":["none","x","y","z"],"default":"none","description":"Reflect across the chosen coordinate plane, including grab direction."},
            "topology_aware":{"type":"boolean","default":true,"description":"Follow edges from nearest vertices. False uses straight-line distance across gaps."},
            "mask_group":{"type":"string","minLength":1,"description":"Vertex group weights multiply influence. Unassigned vertices are locked."},
            "preserve_volume":{"type":"boolean","default":false,"description":"For smooth, follow the umbrella pass with Taubin's negative pass to counter shrinkage."}
        }
    });
    CommandSpec {
        name: "mesh.sculpt_strokes".into(),
        category: "mesh".into(),
        summary: "Sculpt mesh coordinates with ordered pin or polyline brushes.".into(),
        description: "Replay on the same base mesh. Each stroke sees previous edits. Normals follow face winding. Crease and ridge add a tangent pinch; flatten and clay use the local tangent plane and its offset. MCP: ba_exec with {command:'mesh.sculpt_strokes',params:{...}}.".into(),
        side_effects: "Writes only base mesh coordinates, shared by all users of that mesh.".into(),
        cost_hint: "One mesh read/write plus local brush neighbourhoods.".into(),
        params_schema: json!({
            "type":"object","additionalProperties":false,"required":["object","strokes"],
            "properties":{
                "object":{"type":"string","minLength":1,"description":"Mesh object in object mode."},
                "space":{"type":"string","enum":["object","world"],"default":"object"},
                "strokes":{"type":"array","items":stroke,"minItems":1,"maxItems":128,"description":"Ordered brush recipe. Use one at or curve per stroke."},
                "recalc_normals":{"type":"boolean","default":true,"description":"Refresh mesh geometry and derived normals after writing positions."}
            }
        }),
        result_schema: json!({
            "type":"object","required":["object","strokes_applied","vertices_affected","max_displacement_mm","bounds_delta"],
            "properties":{
                "object":{"type":"string"},
                "strokes_applied":{"type":"integer"},
                "vertices_affected":{"type":"integer","description":"Distinct vertices changed after f32 rounding."},
                "max_displacement_mm":{"type":"number","minimum":0},
                "bounds_delta":{"type":"object","required":["min","max"],"properties":{
                    "min":vec3("Change in minimum corner, in metres in the chosen space."),
                    "max":vec3("Change in maximum corner, in metres in the chosen space.")
                }}
            }
        }),
        examples: vec![CommandExample {
            params: json!({"object":"Head","strokes":[
                {"op":"inflate","at":[0.03,-0.08,0.04],"radius":0.025,"strength":0.004,"mirror":"x"},
                {"op":"crease","curve":[[0.01,-0.09,0.03],[0.04,-0.08,0.035]],"radius":0.009,"strength":0.002}
            ]}),
            note: "Raise both cheeks and draw one fold.".into(),
        }],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn remesh() -> CommandSpec {
    CommandSpec {
        name: "mesh.remesh".into(),
        category: "mesh".into(),
        summary: "Voxel remesh a mesh object into clean, manifold triangles.".into(),
        description: "Samples the surface on a voxel grid and extracts a new triangle mesh. dual_contour preserves sharp detail; surface_nets is faster and follows the surface directly. adaptivity 0 is uniform, higher values use fewer triangles in flat regions. All sizes are millimetres.".into(),
        side_effects: "Replaces the object's mesh with the remeshed geometry; modifiers, materials and the object transform stay unchanged.".into(),
        cost_hint: "Grows with surface area divided by voxel_size_mm squared.".into(),
        params_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["object", "voxel_size_mm"],
            "properties": {
                "object": {"type": "string", "minLength": 1, "description": "Mesh object to remesh."},
                "voxel_size_mm": {"type": "number", "exclusiveMinimum": 0.0, "description": "Voxel edge length in millimetres; smaller keeps more detail."},
                "mode": {"type": "string", "enum": ["dual_contour", "surface_nets"], "default": "dual_contour", "description": "Surface extraction method."},
                "adaptivity": {"type": "number", "minimum": 0.0, "exclusiveMaximum": 1.0, "default": 0.0, "description": "0 is uniform; toward 1 simplifies flat regions more."},
                "preserve_sharp": {"type": "boolean", "default": true, "description": "Keep sharp corners and creases where the voxel grid allows."},
                "transfer_attributes": {"type": "boolean", "default": true, "description": "Reproject the active UV layer and material indices. Other mesh attributes are discarded."}
            }
        }),
        result_schema: mesh_result_schema(),
        examples: vec![
            CommandExample {
                params: json!({"object": "Hero", "voxel_size_mm": 1.0}),
                note: "Remesh a sculpt at 1 mm voxels.".into(),
            },
            CommandExample {
                params: json!({"object": "Hero", "voxel_size_mm": 2.0, "mode": "surface_nets", "adaptivity": 0.3}),
                note: "Faster remesh with adaptive triangle density.".into(),
            },
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn boolean_op() -> CommandSpec {
    let mut result = inspect_result_schema(true, true);
    result["required"] = json!(["object", "vertices", "triangles"]);
    result["properties"]["bbox"]["type"] = json!(["object", "null"]);
    for key in ["gpu_wait_ms", "gpu_slot"] {
        result["properties"][key] = mesh_result_schema()["properties"][key].take();
    }
    CommandSpec {
        name: "mesh.boolean".into(),
        category: "mesh".into(),
        summary: "Boolean union, difference or intersection of closed meshes and primitives in world space.".into(),
        description: "Use operation, base and cutters for native manifold CSG (up to 2 million input triangles). Operands are evaluated mesh names or sphere, box or Z-cylinder primitives in world Blender units. Difference subtracts the union of all cutters; intersect keeps only their common overlap with base. Returns topology as in mesh.inspect, or object:null for an empty result. For in-place voxel CSG and smooth blends use a, b, op instead; voxel and blend sizes are in millimetres.".into(),
        side_effects: "Native CSG creates one new triangle mesh, preserving inputs. Voxel CSG replaces a's mesh and leaves b intact.".into(),
        cost_hint: "Grows with the triangle counts and overlap complexity of the operands.".into(),
        params_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "oneOf": [
                {"required":["operation","base","cutters"],"properties":{"operation":{},"base":{},"cutters":{},"name":{}},"additionalProperties":false},
                {"required":["a","b","op"],"properties":{"a":{},"b":{},"op":{},"voxel_size_mm":{},"smooth_radius_mm":{}},"additionalProperties":false}
            ],
            "properties": {
                "a": {"type": "string", "minLength": 1, "description": "Primary mesh object."},
                "b": {"type": "string", "minLength": 1, "description": "Second mesh object or cutter."},
                "op": {"type": "string", "enum": ["union", "difference", "intersect", "smooth_union", "smooth_difference"], "description": "Boolean operation."},
                "voxel_size_mm": {"type": "number", "exclusiveMinimum": 0.0, "default": 1.0, "description": "Voxel edge length in millimetres."},
                "smooth_radius_mm": {"type": "number", "minimum": 0.0, "default": 2.0, "description": "Blend radius for smooth_union and smooth_difference, in millimetres."},
                "operation": {"type": "string", "enum": ["union", "difference", "intersect"], "description": "union combines base and cutters; difference subtracts the union of cutters from base; intersect intersects base with all cutters."},
                "base": operand_schema(),
                "cutters": boolean_cutters_schema(),
                "name": {"type": "string", "minLength": 1, "default": "Boolean", "description": "Name for the new result object."}
            }
        }),
        result_schema: result,
        examples: vec![
            CommandExample {
                params: json!({"operation": "difference", "base": "Body", "cutters": "Cutter", "name": "BodyCut"}),
                note: "Subtract an existing mesh object from another and keep both inputs.".into(),
            },
            CommandExample {
                params: json!({
                    "operation": "union",
                    "base": "Cube",
                    "cutters": [
                        {"type": "sphere", "radius": 0.75, "center": [1.0, 0.0, 0.0]},
                        {"type": "cylinder", "radius": 0.4, "height": 2.0, "segments": 48, "center": [0.0, 0.0, 1.0]}
                    ]
                }),
                note: "Union an object with a sphere and a Z-axis cylinder; the new object defaults to 'Boolean'.".into(),
            },
            CommandExample {
                params: json!({
                    "operation": "intersect",
                    "base": {"type": "box", "size": [1.0, 1.0, 1.0]},
                    "cutters": {"type": "sphere", "radius": 0.7, "segments": 48, "rings": 24},
                    "name": "RoundedCube"
                }),
                note: "Intersect a box primitive with a sphere primitive.".into(),
            },
            CommandExample {
                params: json!({"a":"Head","b":"Nose","op":"smooth_union","voxel_size_mm":0.5,"smooth_radius_mm":3.0}),
                note: "Fuse two parts with a rounded voxel join in place.".into(),
            },
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn inspect() -> CommandSpec {
    CommandSpec {
        name: "mesh.inspect".into(),
        category: "mesh".into(),
        summary: "Inspect evaluated world-space mesh topology, volume and bounds.".into(),
        description: "Reads the object's evaluated mesh in world space (modifiers and object transform applied) and reports triangle-mesh topology: watertightness, non-manifold and boundary edge counts, connected components, genus (null when not closed or otherwise undefined), signed volume and world-space bounding box. Does not modify the scene.".into(),
        side_effects: "Reads only; evaluates the object in world space without changing it.".into(),
        cost_hint: "Linear in evaluated triangle count.".into(),
        params_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["object"],
            "properties": {
                "object": {"type": "string", "minLength": 1, "description": "Mesh object to inspect."}
            }
        }),
        result_schema: inspect_result_schema(false, false),
        examples: vec![CommandExample {
            params: json!({"object": "Cube"}),
            note: "Inspect a closed cube: counts, watertightness, genus, signed volume and world bounds.".into(),
        }],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn decimate() -> CommandSpec {
    CommandSpec {
        name: "mesh.decimate".into(),
        category: "mesh".into(),
        summary: "Reduce a mesh's triangle count while keeping its shape.".into(),
        description: "Give exactly one of ratio (fraction of triangles to keep, best effort under constraints) or target_tris (exact, reachable triangle count). preserve_uv_seams keeps UV seam edges; preserve_boundaries keeps open borders.".into(),
        side_effects: "Rewrites the object's mesh geometry; modifiers, materials and the object transform stay unchanged.".into(),
        cost_hint: "Grows with input triangle count times the simplification work.".into(),
        params_schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["object"],
            "oneOf": [{"required": ["ratio"]}, {"required": ["target_tris"]}],
            "properties": {
                "object": {"type": "string", "minLength": 1, "description": "Mesh object to decimate."},
                "ratio": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0, "description": "Fraction of triangles to keep, in (0, 1]."},
                "target_tris": {"type": "integer", "minimum": 1, "description": "Desired triangle count."},
                "preserve_sharp": {"type": "boolean", "default": true, "description": "Protect sharp dihedral edges during reduction."},
                "preserve_uv_seams": {"type": "boolean", "default": true, "description": "Keep UV seam edges from collapsing."},
                "preserve_boundaries": {"type": "boolean", "default": true, "description": "Keep open boundary edges in place."}
            }
        }),
        result_schema: mesh_result_schema(),
        examples: vec![
            CommandExample {
                params: json!({"object": "Hero", "ratio": 0.5}),
                note: "Keep half the triangles.".into(),
            },
            CommandExample {
                params: json!({"object": "Hero", "target_tris": 12000}),
                note: "Decimate to a triangle budget.".into(),
            },
        ],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn from_buffers() -> CommandSpec {
    CommandSpec {
        name: "mesh.from_buffers".into(),
        category: "mesh".into(),
        summary: "Build a triangle mesh from flat vertex buffers.".into(),
        description: "Code Mode accepts Float32Array columns, Uint16Array or Uint32Array indices and RGB(A) Uint8Array colors. Omit indices for triangle soup. Y-up rotates positions and normals to (x,-z,y). UVs are per point and expanded to loops. Attributes use {data,domain?,type?} or a bare column; domains POINT (default), CORNER, FACE; types INT, FLOAT, FLOAT2, FLOAT_VECTOR, FLOAT_COLOR, QUATERNION. Integer vectors split into numbered INT columns.".into(),
        side_effects: "Links a new object or, with replace, swaps a local mesh object's data.".into(),
        cost_hint: "Linear in buffer sizes plus Blender edge construction.".into(),
        params_schema: json!({
            "type":"object","required":["name","positions"],"additionalProperties":false,
            "properties": {
                "name": {"type":"string","minLength":1},
                "positions": {"type":"array","items":{"type":"number"},"description":"XYZ triples."},
                "indices": {"type":"array","items":{"type":"integer"},"description":"Triangle corner indices, zero based."},
                "normals": {"type":"array","items":{"type":"number"}},
                "uvs": {"oneOf":[{"type":"array"},{"type":"object"}],"description":"UV pairs or a map of named UV layers."},
                "colors": {"type":"array","items":{"type":"number"}},
                "attributes": {"type":"object","additionalProperties":true},
                "up_axis": {"type":"string","enum":["Z","Y"],"default":"Z"},
                "collection": {"type":"string","minLength":1},
                "material": {"type":"string","minLength":1},
                "replace": {"type":"boolean","default":false}
            }
        }),

        result_schema: json!({
            "type":"object","required":["object","mesh","vertices","triangles","up_axis","has_normals","uv_layers","color_layers","attributes","bounds_min","bounds_max","elapsed_ms"],
            "properties": {
                "object": {"type":"string"},
                "mesh": {"type":"string"},
                "vertices": {"type":"integer"},
                "triangles": {"type":"integer"},
                "up_axis": {"type":"string"},
                "has_normals": {"type":"boolean"},
                "uv_layers": {"type":"array"},
                "color_layers": {"type":"array"},
                "attributes": {"type":"array"},
                "bounds_min": {"type":"array"},
                "bounds_max": {"type":"array"},
                "elapsed_ms": {"type":"number"}
            }
        }),

        examples: vec![CommandExample {params:json!({"name":"Triangle","positions":[0,0,0,1,0,0,0,1,0]}),note:"One non-indexed triangle.".into()}],
        mutating: true,
        scene_write: crate::schema::SceneWrite::Always,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn evaluate() -> CommandSpec {
    CommandSpec {
        name: "mesh.evaluate".into(),
        category: "mesh".into(),
        summary: "Evaluate mesh modifiers in object-local space on GPU or Blender.".into(),
        description: "Returns evaluated vertex positions, vertex normals and polygon faces in object-local space, without the object transform. solver AUTO uses the GPU when every modifier in the stack is supported and falls back to Blender with fallback naming the reason; GPU refuses unsupported stacks; BLENDER always uses Blender's modifier evaluator. Frames default to the current frame. apply true requires exactly one object and evaluates at the current frame (omit frames or pass only the current frame), creating a new object with the evaluated mesh snapshot and returning its name in created.".into(),
        side_effects: "Temporarily sets the scene frame and restores it; evaluates the depsgraph. With apply true, links a new object with an evaluated mesh snapshot at the current frame.".into(),
        cost_hint: "One modifier-stack evaluation per object and frame; GPU evaluation uploads base geometry and runs vertex passes.".into(),
        params_schema: json!({
            "type":"object","additionalProperties":false,"required":["objects"],
            "properties":{
                "objects":{"type":"array","items":{"type":"string","minLength":1},"minItems":1,"description":"Mesh objects to evaluate."},
                "frames":{"type":"array","items":{"type":"integer","minimum":-1048574,"maximum":1048574},"minItems":1,"maxItems":256,"description":"Frames to evaluate; defaults to the current frame."},
                "solver":{"type":"string","enum":["AUTO","GPU","BLENDER"],"default":"AUTO","description":"AUTO tries the GPU and falls back to Blender; GPU refuses unsupported stacks; BLENDER uses Blender's evaluator."},
                "apply":{"type":"boolean","default":false,"description":"Create a new object holding the evaluated mesh snapshot at the current frame. Requires exactly one object."}
            }
        }),
        result_schema: json!({
            "type":"object","required":["results"],"properties":{
                "results":{"type":"array","items":{
                    "type":"object","required":["object","frame","solver","positions","normals","faces"],
                    "properties":{
                        "object":{"type":"string"},
                        "frame":{"type":"integer"},
                        "solver":{"type":"string","enum":["GPU","BLENDER"]},
                        "positions":{"type":"array","items":vec3("Vertex position in object-local metres.")},
                        "normals":{"type":"array","items":vec3("Vertex normal in object-local space.")},
                        "corner_normals":{"type":"array","items":vec3("Split normal in face-corner order when custom normals differ across a vertex.")},
                        "faces":{"type":"array","items":{"type":"array","items":{"type":"integer","minimum":0},"minItems":3}},
                        "fallback":{"type":"string","description":"Why AUTO fell back to Blender."},
                        "created":{"type":"string","description":"Name of the new object with the evaluated mesh snapshot when apply is true."}
                    }
                }}
            }
        }),
        examples: vec![CommandExample {params:json!({"objects":["Cube"],"frames":[1,10]}),note:"Evaluate a modified mesh at two frames.".into()}],
        mutating: true,
        scene_write: crate::schema::SceneWrite::When("apply".into()),
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}

fn compare() -> CommandSpec {
    CommandSpec {
        name: "mesh.compare".into(),
        category: "mesh".into(),
        summary: "Compare evaluated mesh surfaces, region clearances and silhouettes.".into(),
        description: "Bidirectional world-space vertex-to-triangle distances (mm), pooled nearest-rank quantiles and pixel-center silhouettes. Auto regions use regionId, dominant vertex groups or material slots. Views accept location/target/up or column-major view_matrix with fov_v in degrees or ortho_scale. Default: front, side, quarter fit jointly. Heatmap rows are frames; columns are views.".into(),
        side_effects: "Restores timeline; optionally writes a PNG.".into(),
        cost_hint: "Two surface BVHs per frame plus region pairs and linear image distance transforms.".into(),
        params_schema: json!({
            "type":"object","additionalProperties":false,"required":["a","b"],
            "properties": {
                "a": {"type":"string","minLength":1},
                "b": {"type":"string","minLength":1},
                "frames": {"type":"array","items":{"type":"integer","minimum":-1048574,"maximum":1048574},"minItems":1,"maxItems":256},
                "regions": {"oneOf":[{"type":"string","enum":["auto","none"]},{"type":"array","items":{"type":"string"},"minItems":1}]},
                "views": {"type":"array","items":{"type":"object","additionalProperties":true},"minItems":1,"maxItems":16},
                "resolution": {"type":"integer","minimum":8,"maximum":4096,"default":512},
                "gap_threshold_mm": {"type":"number","minimum":0,"default":2},
                "heatmap_out": {"type":"string","minLength":1,"description":"Output PNG path for the frame × view silhouette differences."}
            }
        }),
        result_schema: json!({
            "type":"object","required":["frames","summary","elapsed_ms"],
            "properties": {
                "frames": {"type":"array"},
                "summary": {"type":"object"},
                "heatmap_out": {"type":"string"},
                "elapsed_ms": {"type":"number"}
            }
        }),

        examples: vec![CommandExample {params:json!({"a":"Base","b":"Pose","frames":[1,10]}),note:"Compare two poses.".into()}],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}
