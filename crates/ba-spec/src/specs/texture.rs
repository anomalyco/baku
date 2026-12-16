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
            json!({"type":"string","minLength":1,"description":"Source image file path."});
        required.push("image");
    }
    if op != "delight" {
        props["delight"] = json!({"type":"boolean","default":false,"description":"Separate low frequency illumination from color."});
    }
    let (summary, description, example) = match op {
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
                json!({"mesh":"model.glb","views":"cameras.json","material":"Skin","out":"face","delight":true,"pbr":true}),
            )
        }
        "extract" => {
            props["size"] = json!({"type":"integer","minimum":2,"maximum":4096,"default":1024});
            for (key, n, description) in [
                (
                    "quad",
                    8,
                    "Clockwise TL TR BR BL pixel centers: x0,y0,...,x3,y3.",
                ),
                ("box", 4, "Inclusive x0,y0,x1,y1 from top left."),
            ] {
                props[key] = json!({"type":"array","items":{"type":"number"},"minItems":n,"maxItems":n,"description":description});
            }
            props["tileable"] = json!({"type":"boolean","default":false,"description":"Quilt a seamless repeat using minimum-error cuts."});
            (
                "Rectify a decal or tileable swatch from a photograph.",
                "Supply exactly one box or quad. Coordinates are pixel centers measured from the top left.",
                json!({"image":"photo.png","box":[20,30,400,410],"tileable":true,"out":"tile"}),
            )
        }
        _ => (
            "Remove lighting gradients and suppress highlights.",
            "Apply multiscale guided log-luminance correction to an image or atlas.",
            json!({"image":"photo.png","out":"material","pbr":true}),
        ),
    };
    let mut results = json!({
        "operation":{"type":"string"},"output":{"type":"string"},"maps":{"type":"array","items":{"type":"string"}},
        "files":{"type":"array","items":{"type":"string"}},"size":{"type":"array","items":{"type":"integer"}},"elapsed_ms":{"type":"number"}
    });
    if op == "project" {
        results["coverage_pct"] = json!({"type":"number"});
        results["seam_mae"] = json!({"type":["number","null"]});
    }
    let mut params_schema = json!({"type":"object","properties":props,"required":required,"additionalProperties":false});
    if op == "extract" {
        params_schema["oneOf"] = json!([{"required":["box"]},{"required":["quad"]}]);
    }
    CommandSpec{
        name:format!("texture.{op}"),category:"texture".into(),summary:summary.into(),
        description:format!("{description} In script.run, pass root for file access; module paths are read-only. Via MCP use ba_exec with command and params or call await ba.texture.{op}(params) in script_run."),
        side_effects:"Writes albedo.png, projection coverage.png and any requested micro maps. File overwrites participate in script rollback and snapshot restore.".into(),
        cost_hint:"CPU work scales with output pixels, views and geometry.".into(),
        params_schema,
        result_schema:json!({"type":"object","properties":results,"required":["operation","output","size","maps","files","elapsed_ms"],"additionalProperties":false}),
        examples:vec![CommandExample{params:example,note:summary.into()}],
        mutating:false,scene_write:SceneWrite::Never,returns_image:false,plane:CommandPlane::Scene
    }
}
