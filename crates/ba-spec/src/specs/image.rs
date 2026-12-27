//! Image file specs: an Image written to a file (image.save), as stock Image.save_render
//! writes it.

use crate::schema::{CommandExample, CommandPlane, CommandSpec};
use serde_json::json;

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        name: "image.save".into(),
        category: "image".into(),
        summary: "Writes an Image from bpy.data.images (a bake, a generated or loaded image) to a file, as Blender's Image.save_render does.".into(),
        description: "A colour image gets the scene's view transform, look and display device; a Non-Color (data) image is written as it is. Bit depth, compression, quality and dither are the scene's render output settings for the path's format.".into(),
        side_effects: "Writes or overwrites the file; the scene and the image are unchanged. A snapshot.restore puts back what it overwrote, unless the file changed outside Baku since.".into(),
        cost_hint: "Grows with the image's pixels.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "image": {"type": "string", "minLength": 1, "description": "Image name in bpy.data.images."},
                "raw": {"type":"boolean","description":"Write Image.pixels directly, without view transform, gamma, exposure, dithering or alpha conversion. PNG clamps and rounds to nearest; EXR retains HDR."},
                "bit_depth": {"type":"integer","enum":[8,16,32],"description":"Only with raw: true. PNG: 8 (default) or 16. EXR: 16 half or 32 float (default)."},
                "path": {"type": "string", "minLength": 1, "description": "Destination file; its extension picks the format: .png, .exr, .jpg/.jpeg, .webp, .tif/.tiff."}
            },
            "required": ["image", "path"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "format": {"type": "string"},
                "bytes": {"type": "integer"},
                "elapsed_ms": {"type": "number"}
            },
            "required": ["path", "format", "bytes", "elapsed_ms"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"image": "AtlasBake", "path": "/tmp/bake/atlas.png"}),
            note: "A baked atlas as PNG, view transform applied".into(),
        }],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }, measurement(false), measurement(true), resize_spec()]
}

fn resize_spec() -> CommandSpec {
    CommandSpec {
        name: "image.resize".into(),
        category: "image".into(),
        summary: "Resize a PNG, JPEG, WebP, TIFF or OpenEXR file to a PNG or JPEG (including --model <= 1568 px).".into(),
        description: "Reuses Baku's model-image scaler (Lanczos3; linear OpenEXR converted to clipped sRGB8). Pass exactly one of model:true (fits longest edge <= 1568 px within the 5 MiB base64 budget, never upscales), max_edge (fits longest edge, never upscales), or width + height (exact size). Output format follows out's extension (.png, .jpg, .jpeg).".into(),
        side_effects: "Reads path and writes or overwrites out; the scene is unchanged.".into(),
        cost_hint: "Linear in input and output pixels.".into(),
        params_schema: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "description": "Input image file path (PNG, JPEG, WebP, TIFF, or OpenEXR)."},
                "out": {"type": "string", "minLength": 1, "description": "Output image file path (.png, .jpg, or .jpeg)."},
                "model": {"type": "boolean", "description": "Fit longest edge <= 1568 px within the 5 MiB base64 budget (never upscales)."},
                "max_edge": {"type": "integer", "minimum": 1, "description": "Fit longest edge to at most N pixels, preserving aspect ratio (never upscales)."},
                "width": {"type": "integer", "minimum": 1, "description": "Exact output width in pixels (requires height)."},
                "height": {"type": "integer", "minimum": 1, "description": "Exact output height in pixels (requires width)."},
                "layer": {"type": "string", "minLength": 1, "description": "OpenEXR layer name or channel prefix (e.g. beauty, normal)."}
            },
            "required": ["path", "out"],
            "additionalProperties": false
        }),
        result_schema: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "source_width": {"type": "integer"},
                "source_height": {"type": "integer"},
                "mime": {"type": "string"},
                "bytes": {"type": "integer"},
                "quality": {"type": ["integer", "null"]}
            },
            "required": ["path", "width", "height", "source_width", "source_height", "mime", "bytes", "quality"],
            "additionalProperties": false
        }),
        examples: vec![CommandExample {
            params: json!({"path": "render.png", "out": "render_small.jpg", "model": true}),
            note: "Downscale a render to model-ready size (<= 1568 px long edge)".into(),
        }],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}
fn measurement(diff: bool) -> CommandSpec {
    let path = json!({"type":"string","minLength":1,"description":"Image file path."});
    let mut props = json!({
        "box":{"description":"Inclusive top-left x0,y0,x1,y1 pixels; use norm:0,0,1,1 for normalized coordinates.","anyOf":[{"type":"string"},{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4}]},
        "layer":{"type":"string","minLength":1,"description":"OpenEXR layer name or channel prefix (e.g. beauty, normal). Defaults to flat R/G/B, then beauty, Combined, ViewLayer.Combined."}
    });
    let (name, summary, example, choices) = if diff {
        props["a"] = path.clone();
        props["b"] = path.clone();
        props["threshold"] = json!({"type":"integer","minimum":0,"maximum":255,"default":0});
        props["sequence"] = json!({"type":"string","minLength":1,"description":"File glob; compare adjacent frames in frame-number order."});
        (
            "image.diff",
            "Compare RGB frames, counting pixels whose largest channel delta exceeds threshold.",
            json!({"a":"before.png","b":"after.png","threshold":1}),
            {
                let mut pair = props.clone();
                pair.as_object_mut().unwrap().remove("sequence");
                let mut series = props.clone();
                for key in ["a", "b"] {
                    series.as_object_mut().unwrap().remove(key);
                }
                json!([
                    {"required":["a","b"],"properties":pair,"additionalProperties":false},
                    {"required":["sequence"],"properties":series,"additionalProperties":false}
                ])
            },
        )
    } else {
        props["path"] = path.clone();
        props["paths"] = json!({"type":"array","minItems":1,"items":path,"description":"Image paths or globs, measured in order."});
        for key in ["luma_above", "luma_below"] {
            props[key] = json!({"type":"number","minimum":0,"maximum":255});
        }
        props["mask"] = json!({"type":"string","description":"Comma-separated RGB predicates, e.g. r>80,g<25,b<40."});
        (
            "image.stats",
            "Measure channel and Rec.709 luma distributions, mask coverage and centroid.",
            json!({"path":"frame.png","luma_above":200}),
            json!([{"required":["path"]},{"required":["paths"]}]),
        )
    };
    let mut fields = json!({"width":{"type":"integer"},"height":{"type":"integer"},"space":{"type":"string"},"box":{"type":"array","items":{"type":"integer"}}});
    if diff {
        for key in ["a", "b"] {
            fields[key] = json!({"type":"string"});
        }
        for key in [
            "mae",
            "rmse",
            "max_abs_diff",
            "changed_pixels",
            "changed_pct",
        ] {
            fields[key] = json!({"type":"number"});
        }
        fields["psnr_db"] = json!({"type":["number","null"]});
        fields["changed_bbox"] = json!({"type":["array","null"]});
        fields["identical"] = json!({"type":"boolean"});
    } else {
        fields["path"] = json!({"type":"string"});
        for key in ["luma", "r", "g", "b", "luma_above", "luma_below", "mask"] {
            fields[key] = json!({"type":"object"});
        }
    }
    let required: Vec<_> = fields
        .as_object()
        .unwrap()
        .keys()
        .filter(|k| !matches!(k.as_str(), "luma_above" | "luma_below" | "mask"))
        .cloned()
        .collect();
    let row = json!({"type":"object","properties":fields,"required":required,"additionalProperties":false});
    let batch = json!({"type":"object","properties":{"results":{"type":"array","minItems":1,"items":row}},"required":["results"],"additionalProperties":false});
    CommandSpec {
        name: name.into(),
        category: "image".into(),
        summary: summary.into(),
        description: format!(
            "{summary} Same sRGB8 measurements as ba image (alpha ignored). Single inputs return one row, paths or sequence return {{results:[...]}}. MCP: ba_exec with command and params."
        ),
        side_effects: "Reads images; writes nothing.".into(),
        cost_hint: "Linear in input pixels.".into(),
        params_schema: json!({"type":"object","properties":props,"oneOf":choices,"additionalProperties":false}),
        result_schema: json!({"type":"object","oneOf":[row,batch]}),
        examples: vec![CommandExample {
            params: example,
            note: summary.into(),
        }],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}
