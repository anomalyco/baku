//! Native CPU map generation. Exposed through script.run and ba_exec without a dedicated MCP listing.
use crate::schema::{CommandExample, CommandPlane, CommandSpec, SceneWrite};
use serde_json::json;

pub fn specs() -> Vec<CommandSpec> {
    ["project", "delight", "extract"]
        .into_iter()
        .map(spec)
        .collect()
}

fn spec(op: &str) -> CommandSpec {
    let mut props = json!({
        "out":{"type":"string","minLength":1,"description":"Output directory. In scripts, under root."},
        "pbr":{"type":"boolean","default":false,"description":"Also generate estimated +Y tangent normal, roughness, height and cavity maps."},
        "strength":{"type":"number","minimum":0,"maximum":1,"default":0.85,"description":"Illumination correction when delighting."},
        "specular_suppress":{"type":"number","minimum":0,"maximum":1,"default":0.6,"description":"Highlight suppression when delighting."}
    });
    let mut required = vec!["out"];
    if op != "project" {
        props["image"] =
            json!({"type":"string","minLength":1,"description":"Source image file path (EXIF orientation applied automatically)."});
        required.push("image");
    }
    if op != "delight" {
        props["delight"] = json!({"type":"boolean","default":false,"description":"Separate low frequency illumination from color."});
    }
    let (summary, description, side_effects, example) = match op {
        "project" => {
            required.extend(["mesh", "views"]);
            props["mesh"] = json!({"type":"string","minLength":1,"description":"Static GLB, OBJ or JSON mesh file path. Non-overlapping UVs; JSON: positions, uvs, triangles, optional weights and materials."});
            props["views"] = json!({"type":"string","minLength":1,"description":"JSON file path to an array of cameras. Each has image, eye, target, up and ortho_width or focal:[fx,fy] in image units. Optional center:[cx,cy], mask or orthographic auto_bbox. Image and mask paths relative to the manifest."});
            props["material"] = json!({"type":"string","minLength":1,"description":"Select one receiving material by name. All triangles still occlude."});
            props["mask"] = json!({"type":"string","minLength":1,"description":"Grayscale UV mask file path at the output resolution."});
            props["size"] = json!({"type":"integer","minimum":512,"maximum":4096,"default":2048});
            props["gutter"] = json!({"type":"integer","minimum":0,"maximum":16,"default":12,"description":"RGB dilation distance outside the alpha footprint."});
            (
                "Project calibrated reference views onto selected UVs.",
                "Use camera coordinates in mesh space, e.g. [{\"image\":\"front.png\",\"eye\":[0,0,4],\"target\":[0,0,0],\"up\":[0,1,0],\"ortho_width\":2}]. Coverage counts direct observations only.",
                "Writes albedo.png, coverage.png and any requested micro maps. File overwrites participate in script rollback and snapshot restore.",
                json!({"mesh":"model.glb","views":"cameras.json","material":"Skin","out":"face","delight":true,"pbr":true}),
            )
        }
        "extract" => {
            props["size"] = json!({
                "oneOf":[
                    {"type":"integer","minimum":2,"maximum":4096},
                    {"type":"array","items":{"type":"integer","minimum":2,"maximum":4096},"minItems":2,"maxItems":2}
                ],
                "default":1024,
                "description":"Output size as N (square, or longer side with keep_aspect) or [w, h] in 2..4096."
            });
            props["keep_aspect"] = json!({"type":"boolean","default":false,"description":"Preserve natural aspect ratio of box/quad with the longer side set to size."});
            for (key, n, description) in [
                (
                    "quad",
                    8,
                    "Clockwise TL TR BR BL pixel centers in the EXIF-oriented image: x0,y0,...,x3,y3.",
                ),
                (
                    "box",
                    4,
                    "Inclusive x0,y0,x1,y1 from top left of the EXIF-oriented image.",
                ),
            ] {
                props[key] = json!({"type":"array","items":{"type":"number"},"minItems":n,"maxItems":n,"description":description});
            }
            props["tileable"] = json!({"type":"boolean","default":false,"description":"Quilt a seamless repeat using period-aligned minimum-error cuts."});
            props["period"] = json!({
                "oneOf":[
                    {"type":"string","enum":["auto"]},
                    {"type":"number","minimum":2,"maximum":4096},
                    {"type":"array","items":{"type":"number","minimum":2,"maximum":4096},"minItems":2,"maxItems":2}
                ],
                "description":"Optional lattice period hint in output pixels (N, [px_x, px_y], or \"auto\") when tileable is true; must be smaller than output dimensions."
            });
            props["meters_per_px"] = json!({"type":"number","exclusiveMinimum":0,"description":"Image-plane physical scale in metres per oriented source pixel; returns tile_size_m."});
            props["scale_points"] = json!({
                "type":"object",
                "properties":{
                    "a":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2},
                    "b":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2},
                    "meters":{"type":"number","exclusiveMinimum":0}
                },
                "required":["a","b","meters"],
                "additionalProperties":false,
                "description":"Two oriented source pixels and their image-plane real-world distance in metres; returns tile_size_m."
            });
            (
                "Rectify a decal or tileable swatch from a photograph.",
                "Supply exactly one box or quad. Coordinates are pixel centers measured from the top left after applying EXIF orientation.",
                "Writes albedo.png and any requested micro maps (normal.png, height.png, roughness.png, cavity.png). File overwrites participate in script rollback and snapshot restore.",
                json!({"image":"photo.png","box":[20,30,400,410],"tileable":true,"out":"tile"}),
            )
        }
        _ => (
            "Remove lighting gradients and suppress highlights.",
            "Estimate a smooth, chromaticity-preserving macro illumination field to flatten gradients and suppress specular highlights.",
            "Writes albedo.png and any requested micro maps (normal.png, height.png, roughness.png, cavity.png). File overwrites participate in script rollback and snapshot restore.",
            json!({"image":"photo.png","out":"material","pbr":true}),
        ),
    };
    let mut results = json!({
        "operation":{"type":"string"},"output":{"type":"string"},"maps":{"type":"array","items":{"type":"string"}},
        "files":{"type":"array","items":{"type":"string"}},"size":{"type":"array","items":{"type":"integer"}},"elapsed_ms":{"type":"number"}
    });
    let mut result_required = vec!["operation", "output", "size", "maps", "files", "elapsed_ms"];
    if op == "project" {
        results["coverage_pct"] = json!({"type":"number","description":"Percentage of selected UV texels directly observed by at least one camera."});
        results["seam_mae"] = json!({"type":["number","null"],"description":"Split UV edge MAE in 0..255 sRGB (null without paired split edges)."});
        result_required.extend(["coverage_pct", "seam_mae"]);
    } else {
        results["source_size"] = json!({"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2,"description":"EXIF-oriented source dimensions [w, h]."});
        results["exif_orientation"] = json!({"type":"integer","minimum":1,"maximum":8,"description":"EXIF orientation tag applied on decode (1..=8)."});
        result_required.extend(["source_size", "exif_orientation"]);
        if op == "extract" {
            results["mean_srgb"] = json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3,"description":"Alpha-weighted mean output albedo color in 0..=1 sRGB."});
            results["source_px_per_texel"] = json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2,"description":"Effective oriented source pixels per output texel [rx, ry] (accounting for tileable quilting span)."});
            results["seam_mae"] = json!({"type":"number","description":"Wrap-around quilt seam MAE in 0..=1 sRGB (present when tileable is true)."});
            results["tile_size_m"] = json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2,"description":"Physical output tile span [w_m, h_m] in metres (accounting for tileable quilting span; present when meters_per_px or scale_points is supplied)."});
            result_required.extend(["mean_srgb", "source_px_per_texel"]);
        }
    }
    let mut params_schema = json!({"type":"object","properties":props,"required":required,"additionalProperties":false});
    if op == "extract" {
        params_schema["oneOf"] = json!([{"required":["box"]},{"required":["quad"]}]);
    }
    CommandSpec {
        name: format!("texture.{op}"),
        category: "texture".into(),
        summary: summary.into(),
        description: format!(
            "{description} In script.run, pass root for file access; module paths are read-only. Via MCP use ba_exec with command and params or call await ba.texture.{op}(params) in script_run."
        ),
        side_effects: side_effects.into(),
        cost_hint: "CPU work scales with output pixels, views and geometry.".into(),
        params_schema,
        result_schema: json!({"type":"object","properties":results,"required":result_required,"additionalProperties":false}),
        examples: vec![CommandExample {
            params: example,
            note: summary.into(),
        }],
        mutating: false,
        scene_write: SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}