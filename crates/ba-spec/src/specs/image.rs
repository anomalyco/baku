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
        side_effects: "Writes or overwrites the file; the scene and the image are unchanged. A failed atomic script.run puts back what it overwrote and removes what it made, a snapshot.restore what it overwrote, unless the file changed outside Baku since.".into(),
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
    }, measurement(false), measurement(true)]
}
fn lookdev_diff_params(path: &serde_json::Value) -> serde_json::Value {
    json!({
        "actual": path, "reference": path,
        "mask": {"type":"string","minLength":1,"description":"Image file of the same size limiting the measurement: white selects, or with id_value the pixels of an id AOV equal to it."},
        "reference_mask": {"type":"string","minLength":1,"description":"With mask: the reference's own mask file. iou then compares the two shapes and the errors cover their union."},
        "id_value": {"type":"number","description":"Object id selected in mask and reference_mask (render.frame aovs.id_map)."},
        "grid": {"type":"array","items":{"type":"integer","minimum":1,"maximum":4096},"minItems":2,"maxItems":2,"default":[8,8],"description":"[cols, rows] of the tile grid."},
        "worst_tiles": {"type":"integer","minimum":0,"maximum":64,"default":4},
        "threshold": {"type":"number","minimum":0,"default":0.02,"description":"over_threshold_pct counts pixels with any channel further apart than this."},
        "gain": {"type":"number","minimum":0.01,"maximum":10000,"default":3,"description":"Multiplies the difference in crop_out and heatmap_out."},
        "crop_out": {"type":"string","minLength":1,"description":"PNG file to write: one row per worst tile, actual | reference | difference."},
        "heatmap_out": {"type":"string","minLength":1,"description":"PNG file to write: full-frame error, black (equal) to pale yellow; grey outside the mask, magenta where a value is not finite."},
        "space": {"type":"string","enum":["auto","display","linear"],"default":"auto"}
    })
}

fn lookdev_stats_params() -> serde_json::Value {
    json!({
        "grid": {"type":"array","items":{"type":"integer","minimum":1,"maximum":1024},"minItems":2,"maxItems":2,"description":"[cols, rows]: one region per cell, named r0c0 from the top left."},
        "patches": {"type":"array","maxItems":1024,"items":{"type":"object","properties":{"name":{"type":"string"},"x":{"type":"integer","minimum":0},"y":{"type":"integer","minimum":0},"w":{"type":"integer","minimum":1},"h":{"type":"integer","minimum":1}},"required":["name","x","y","w","h"],"additionalProperties":false},"description":"Named pixel rectangles, top-left origin."},
        "highpass_radius": {"type":"integer","minimum":1,"maximum":256,"default":3,"description":"Box blur half-width in pixels for highpass_rms."},
        "profile_y": {"type":"number","minimum":0,"description":"Row of a horizontal scanline (pixel index, or a fraction below 1), as up to 48 bins of luma, r, g, b."},
        "profile_x": {"type":"number","minimum":0,"description":"Column of a vertical scanline."},
        "profile_bins": {"type":"integer","minimum":1,"maximum":64,"default":48},
        "id_value": {"type":"number","description":"Object id selected in mask (render.frame aovs.id_map)."},
        "space": {"type":"string","enum":["auto","display","linear"],"default":"auto"}
    })
}

fn lookdev_result(diff: bool) -> serde_json::Value {
    let triple = json!({"type":"array","items":{"type":"number"},"minItems":3,"maxItems":3});
    if diff {
        let tile = json!({"type":"object","properties":{
            "x":{"type":"integer"},"y":{"type":"integer"},"w":{"type":"integer"},"h":{"type":"integer"},"pixels":{"type":"integer"},
            "mae":{"type":"number"},"rmse":{"type":"number"},"max_delta":{"type":"number"},"bias_rgb":triple
        },"required":["x","y","w","h","pixels","mae","rmse","max_delta","bias_rgb"],"additionalProperties":false});
        return json!({"type":"object","properties":{
            "actual":{"type":"string"},"reference":{"type":"string"},
            "width":{"type":"integer"},"height":{"type":"integer"},
            "space":{"type":"string","enum":["display","linear"]},
            "pixels":{"type":"integer","description":"Pixels measured: inside the mask and finite in both images."},
            "nonfinite":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2,"description":"NaN or infinite pixels in actual and reference; excluded."},
            "identical":{"type":"boolean"},
            "mae":{"type":"number"},"rmse":{"type":"number"},
            "psnr_db":{"type":["number","null"],"description":"Peak 1; null for an exact match."},
            "ssim":{"type":"number","description":"Mean SSIM of luma, 11x11 Gaussian window."},
            "max_delta":{"type":"number"},"over_threshold_pct":{"type":"number"},
            "bias_rgb":triple,"bias_luma":{"type":"number","description":"Mean of actual minus reference: positive is brighter."},
            "ratio_rgb":{"type":"array","items":{"type":["number","null"]},"minItems":3,"maxItems":3,"description":"Mean of actual over mean of reference per channel; null where the reference mean is zero."},
            "ratio_luma":{"type":["number","null"],"description":"The same for luma. On a diffuse or specular pass: the light is this many times the reference's, so scale its strength by 1/ratio."},
            "iou":{"type":"object","properties":{"value":{"type":"number"},"source":{"type":"string","enum":["alpha","background","mask"]},"actual_pct":{"type":"number"},"reference_pct":{"type":"number"}},"required":["value","source","actual_pct","reference_pct"],"additionalProperties":false},
            "tiles":{"type":"array","items":tile,"description":"Worst tiles by mae, worst first; tiles without error are left out."},
            "hint":{"type":"string"},
            "crop_out":{"type":["string","null"],"description":"null when no tile differs."},
            "heatmap_out":{"type":"string"},
            "elapsed_ms":{"type":"number"}
        },"required":["actual","reference","width","height","space","pixels","nonfinite","identical","mae","rmse","psnr_db","ssim","max_delta","over_threshold_pct","bias_rgb","bias_luma","ratio_rgb","ratio_luma","iou","tiles","hint","elapsed_ms"],"additionalProperties":false});
    }
    let luma = json!({"type":"object","properties":{"min":{"type":"number"},"p5":{"type":"number"},"p50":{"type":"number"},"p95":{"type":"number"},"max":{"type":"number"},"mean":{"type":"number"},"std":{"type":"number"}},"required":["min","p5","p50","p95","max","mean","std"],"additionalProperties":false});
    let region = json!({"type":"object","properties":{
        "name":{"type":"string"},"x":{"type":"integer"},"y":{"type":"integer"},"w":{"type":"integer"},"h":{"type":"integer"},
        "pixels":{"type":"integer"},"nonfinite":{"type":"integer"},
        "mean":triple,"std":triple,"luma":luma,
        "saturation_mean":{"type":"number"},
        "dynamic_range_stops":{"type":"number","description":"log2 of linear p95 over linear p5 luma, floor 1/4096."},
        "clipped_white_pct":{"type":"number"},"crushed_black_pct":{"type":"number"},
        "highpass_rms":{"type":"number"}
    },"required":["name","x","y","w","h","pixels","nonfinite","mean","std","luma","saturation_mean","dynamic_range_stops","clipped_white_pct","crushed_black_pct","highpass_rms"],"additionalProperties":false});
    let series = json!({"type":"array","items":{"type":"number"}});
    let profile = json!({"type":"object","properties":{"at":{"type":"integer"},"luma":series,"r":series,"g":series,"b":series},"required":["at","luma","r","g","b"],"additionalProperties":false});
    json!({"type":"object","properties":{
        "path":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},
        "space":{"type":"string","enum":["display","linear"]},"channels":{"type":"integer"},
        "highpass_radius":{"type":"integer"},
        "whole":region,"regions":{"type":"array","items":region},
        "profile_y":profile,"profile_x":profile,
        "elapsed_ms":{"type":"number"}
    },"required":["path","width","height","space","channels","highpass_radius","whole","elapsed_ms"],"additionalProperties":false})
}

fn measurement(diff: bool) -> CommandSpec {
    let path = json!({"type":"string","minLength":1,"description":"Image file path."});
    let mut props = json!({
        "box":{"description":"Inclusive top-left x0,y0,x1,y1 pixels; use norm:0,0,1,1 for normalized coordinates.","anyOf":[{"type":"string"},{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4}]}
    });
    let (name, summary, example, choices) = if diff {
        props["a"] = path.clone();
        props["b"] = path.clone();
        props["threshold"] = json!({"type":"integer","minimum":0,"maximum":255,"default":0});
        props["sequence"] = json!({"type":"string","minLength":1,"description":"File glob; compare adjacent frames in frame-number order."});
        (
            "image.diff",
            "Compare two images: sRGB8 a/b or a sequence (changed pixels), or look-dev actual/reference in floats (bias, SSIM, IoU, worst tiles).",
            json!({"a":"before.png","b":"after.png","threshold":1}),
            {
                let mut pair = props.clone();
                pair.as_object_mut().unwrap().remove("sequence");
                let mut series = props.clone();
                for key in ["a", "b"] {
                    series.as_object_mut().unwrap().remove(key);
                }
                let lookdev = lookdev_diff_params(&path);
                for (key, value) in lookdev.as_object().unwrap() {
                    props[key] = value.clone();
                }
                // Each mode checks its own range: 0..255 integers for a/b, floats for look-dev.
                props["threshold"] = json!({"type":"number","minimum":0,"description":"a/b and sequence: integer 0..255, default 0. Look-dev: any channel further apart than this counts for over_threshold_pct, default 0.02."});
                json!([
                    {"required":["a","b"],"properties":pair,"additionalProperties":false},
                    {"required":["sequence"],"properties":series,"additionalProperties":false},
                    {"required":["actual","reference"],"properties":lookdev,"additionalProperties":false}
                ])
            },
        )
    } else {
        props["path"] = path.clone();
        props["paths"] = json!({"type":"array","minItems":1,"items":path,"description":"Image paths or globs, measured in order."});
        for key in ["luma_above", "luma_below"] {
            props[key] = json!({"type":"number","minimum":0,"maximum":255});
        }
        props["mask"] = json!({"type":"string","description":"Comma-separated RGB predicates, e.g. r>80,g<25,b<40. Look-dev: or a mask image file of the same size (white selects; with id_value an id AOV)."});
        for (key, value) in lookdev_stats_params().as_object().unwrap() {
            props[key] = value.clone();
        }
        (
            "image.stats",
            "Measure channel and Rec.709 luma distributions, mask coverage and centroid; with grid or patches per-region look-dev statistics and high-pass micro-detail.",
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
    let lookdev = lookdev_result(diff);
    let lookdev_text = if diff {
        " Look-dev: {actual, reference} compares floats in 0..1 (PNG/JPEG/WebP display values; EXR scene-linear; a mixed pair as display) and returns mae, rmse, psnr_db (peak 1), ssim, max_delta, over_threshold_pct, bias_rgb and bias_luma (actual minus reference), ratio_rgb and ratio_luma (actual over reference), silhouette iou, the worst grid tiles and a one-line hint; crop_out writes actual | reference | gain x difference crops of those tiles, heatmap_out the full-frame error. mask (with id_value: an id AOV) limits the measurement; mask + reference_mask are the two silhouettes."
    } else {
        " Look-dev: {path} with grid, patches, highpass_radius, profile_x or profile_y measures floats in 0..1 for the whole image and each region: mean and std RGB, luma min/p5/p50/p95/max, saturation_mean, dynamic_range_stops, clipped_white_pct, crushed_black_pct and highpass_rms (RMS of luma minus its box blur: low on waxy, over-smoothed surfaces, higher with crisp micro-detail; compare the same patch in render and target)."
    };
    CommandSpec {
        name: name.into(),
        category: "image".into(),
        summary: summary.into(),
        description: format!(
            "{summary} Same sRGB8 measurements as ba image (alpha ignored). Single inputs return one row, paths or sequence return {{results:[...]}}. In script.run set root; MCP: ba_exec with command and params.{lookdev_text}"
        ),
        side_effects: if diff {
            "Reads images; writes only crop_out and heatmap_out when given.".into()
        } else {
            "Reads images; writes nothing.".into()
        },
        cost_hint: "Linear in input pixels.".into(),
        params_schema: json!({"type":"object","properties":props,"oneOf":choices,"additionalProperties":false}),
        result_schema: json!({"type":"object","oneOf":[row,batch,lookdev]}),
        examples: vec![
            CommandExample {
                params: example,
                note: summary.into(),
            },
            if diff {
                CommandExample {
                    params: json!({"actual":"r3.png","reference":"target.png","crop_out":"r3-worst.png"}),
                    note: "Look-dev: how far and in which direction a render is from its target, and where".into(),
                }
            } else {
                CommandExample {
                    params: json!({"path":"r3.png","grid":[4,4],"highpass_radius":3}),
                    note: "Look-dev: per-region colour, luma and micro-detail".into(),
                }
            },
        ],
        mutating: false,
        scene_write: crate::schema::SceneWrite::Never,
        returns_image: false,
        plane: CommandPlane::Scene,
    }
}
