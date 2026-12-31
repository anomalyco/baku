//! Procedural texture nodes (noise, wave, voronoi, brick, checker, gradient, white noise).

use super::surface::Definition;
use ba_data_abi::blend::{Blend, material::Node};
use ba_data_abi::scene_graph::shader::Value;

fn integer(storage: Option<ba_data_abi::blend::Value<'_>>, name: &str, default: i64) -> i64 {
    storage.map_or(default, |value| {
        value.field(name).map_or(default, |field| field.int(""))
    })
}

fn real(storage: Option<ba_data_abi::blend::Value<'_>>, name: &str, default: f32) -> f32 {
    storage.map_or(default, |value| {
        value.field(name).map_or(default, |field| field.float(""))
    })
}

pub(super) fn describe(file: &Blend<'_>, n: &Node) -> Option<Definition> {
    match n.idname.as_str() {
        "ShaderNodeTexNoise" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"))?;
            let dimensions = match integer(Some(storage), "dimensions", 3) {
                1 => "1D",
                2 => "2D",
                3 => "3D",
                4 => "4D",
                _ => return None,
            };
            let noise_type = match integer(Some(storage), "type", 1) {
                0 => "multifractal",
                1 => "fBM",
                2 => "hybrid_multifractal",
                3 => "ridged_multifractal",
                4 => "hetero_terrain",
                _ => return None,
            };
            Some(
                Definition::new("noise_texture")
                    .input("Vector", "vector")
                    .input("W", "w")
                    .input("Scale", "scale")
                    .input("Detail", "detail")
                    .input("Roughness", "roughness")
                    .input("Lacunarity", "lacunarity")
                    .input("Offset", "offset")
                    .input("Gain", "gain")
                    .input("Distortion", "distortion")
                    .param("dimensions", Value::Enum(dimensions.to_owned()))
                    .param("type", Value::Enum(noise_type.to_owned()))
                    .param(
                        "use_normalize",
                        Value::Bool(integer(Some(storage), "normalize", 1) != 0),
                    )
                    .out("Factor", "fac")
                    .out("Color", "color"),
            )
        }
        "ShaderNodeTexWave" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            let wave_type = match integer(storage, "wave_type", 0) {
                0 => "bands",
                1 => "rings",
                _ => return None,
            };
            let bands_direction = match integer(storage, "bands_direction", 0) {
                0 => "x",
                1 => "y",
                2 => "z",
                3 => "diagonal",
                _ => return None,
            };
            let rings_direction = match integer(storage, "rings_direction", 0) {
                0 => "x",
                1 => "y",
                2 => "z",
                3 => "spherical",
                _ => return None,
            };
            let profile = match integer(storage, "wave_profile", 0) {
                0 => "sine",
                1 => "saw",
                2 => "tri",
                _ => return None,
            };
            Some(
                Definition::new("wave_texture")
                    .input("Vector", "vector")
                    .input("Scale", "scale")
                    .input("Distortion", "distortion")
                    .input("Detail", "detail")
                    .input("Detail Scale", "detail_scale")
                    .input("Detail Roughness", "detail_roughness")
                    .input("Phase Offset", "phase")
                    .param("wave_type", Value::Enum(wave_type.to_owned()))
                    .param("bands_direction", Value::Enum(bands_direction.to_owned()))
                    .param("rings_direction", Value::Enum(rings_direction.to_owned()))
                    .param("profile", Value::Enum(profile.to_owned()))
                    .out("Color", "color")
                    .out("Factor", "fac"),
            )
        }
        "ShaderNodeTexVoronoi" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            let dimensions = match integer(storage, "dimensions", 3) {
                1 => "1D",
                2 => "2D",
                3 => "3D",
                4 => "4D",
                _ => return None,
            };
            let feature = match integer(storage, "feature", 0) {
                0 => "f1",
                1 => "f2",
                2 => "smooth_f1",
                3 => "distance_to_edge",
                4 => "n_sphere_radius",
                _ => return None,
            };
            let metric = match integer(storage, "distance", 0) {
                0 => "euclidean",
                1 => "manhattan",
                2 => "chebychev",
                3 => "minkowski",
                _ => return None,
            };
            Some(
                Definition::new("voronoi_texture")
                    .input("Vector", "vector")
                    .input("W", "w")
                    .input("Scale", "scale")
                    .input("Detail", "detail")
                    .input("Roughness", "roughness")
                    .input("Lacunarity", "lacunarity")
                    .input("Smoothness", "smoothness")
                    .input("Exponent", "exponent")
                    .input("Randomness", "randomness")
                    .param("dimensions", Value::Enum(dimensions.to_owned()))
                    .param("feature", Value::Enum(feature.to_owned()))
                    .param("metric", Value::Enum(metric.to_owned()))
                    .param(
                        "use_normalize",
                        Value::Bool(integer(storage, "normalize", 0) != 0),
                    )
                    .out("Distance", "distance")
                    .out("Color", "color")
                    .out("Position", "position")
                    .out("W", "w")
                    .out("Radius", "radius"),
            )
        }
        "ShaderNodeTexBrick" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            Some(
                Definition::new("brick_texture")
                    .input("Vector", "vector")
                    .input("Color1", "color1")
                    .input("Color2", "color2")
                    .input("Mortar", "mortar")
                    .input("Scale", "scale")
                    .input("Mortar Size", "mortar_size")
                    .input("Mortar Smooth", "mortar_smooth")
                    .input("Bias", "bias")
                    .input("Brick Width", "brick_width")
                    .input("Row Height", "row_height")
                    .param("offset", Value::F32(real(storage, "offset", 0.5)))
                    .param("squash", Value::F32(real(storage, "squash", 1.0)))
                    .param(
                        "offset_frequency",
                        Value::I32(integer(storage, "offset_freq", 2) as i32),
                    )
                    .param(
                        "squash_frequency",
                        Value::I32(integer(storage, "squash_freq", 2) as i32),
                    )
                    .out("Color", "color")
                    .out("Factor", "fac"),
            )
        }
        "ShaderNodeTexChecker" => Some(
            Definition::new("checker_texture")
                .input("Vector", "vector")
                .input("Color1", "color1")
                .input("Color2", "color2")
                .input("Scale", "scale")
                .out("Color", "color")
                .out("Factor", "fac"),
        ),
        "ShaderNodeTexGradient" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            let gradient_type = match integer(storage, "gradient_type", 0) {
                0 => "linear",
                1 => "quadratic",
                2 => "easing",
                3 => "diagonal",
                4 => "radial",
                5 => "quadratic_sphere",
                6 => "spherical",
                _ => return None,
            };
            Some(
                Definition::new("gradient_texture")
                    .input("Vector", "vector")
                    .param("gradient_type", Value::Enum(gradient_type.to_owned()))
                    .out("Color", "color")
                    .out("Factor", "fac"),
            )
        }
        "ShaderNodeTexGabor" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            let gabor_type = match integer(storage, "type", 0) {
                0 => "2D",
                1 => "3D",
                _ => return None,
            };
            Some(
                Definition::new("gabor_texture")
                    .input("Vector", "vector")
                    .input("Scale", "scale")
                    .input("Frequency", "frequency")
                    .input("Anisotropy", "anisotropy")
                    .input("Orientation 2D", "orientation_2d")
                    .input("Orientation 3D", "orientation_3d")
                    .param("type", Value::Enum(gabor_type.to_owned()))
                    .out("Value", "value")
                    .out("Phase", "phase")
                    .out("Intensity", "intensity"),
            )
        }
        "ShaderNodeTexMagic" => {
            let storage = file.get(n.old).and_then(|value| value.follow("storage"));
            let depth = integer(storage, "depth", 2).clamp(0, 10) as i32;
            Some(
                Definition::new("magic_texture")
                    .input("Vector", "vector")
                    .input("Scale", "scale")
                    .input("Distortion", "distortion")
                    .param("depth", Value::I32(depth))
                    .out("Color", "color")
                    .out("Factor", "fac"),
            )
        }
        "ShaderNodeTexWhiteNoise" => {
            let dimensions = match i32::from(n.custom1) {
                1 => "1D",
                2 => "2D",
                3 => "3D",
                4 => "4D",
                _ => return None,
            };
            Some(
                Definition::new("white_noise_texture")
                    .input("Vector", "vector")
                    .input("W", "w")
                    .param("dimensions", Value::Enum(dimensions.to_owned()))
                    .out("Value", "value")
                    .out("Color", "color"),
            )
        }
        _ => None,
    }
}

pub(super) fn tex_ies(
    file: &Blend<'_>,
    n: &Node,
    scene: &mut ba_data_abi::scene_graph::Scene,
    base: &std::path::Path,
) -> Option<Definition> {
    let storage = file.get(n.old)?.follow("storage")?;
    let content = match storage.int("mode") {
        0 => {
            let mut bytes = Vec::new();
            if let Some(text) = file.get(n.id).filter(|t| t.ty() == "Text") {
                for line in text.list("lines") {
                    let len = usize::try_from(line.int("len")).ok()?;
                    if len > 0 {
                        bytes.extend_from_slice(line.data("line")?.get(..len)?);
                    }
                    bytes.push(b'\n');
                }
            }
            bytes
        }
        1 => {
            let raw = storage.string("filepath");
            let resolved = match raw.strip_prefix("//") {
                Some(rel) => base.join(rel),
                None => std::path::PathBuf::from(raw),
            };
            // Cycles treats an unreadable IES file as empty content. Keep
            // lease bytes beside the document; anything else is unreadable.
            let root = base.canonicalize().ok()?;
            resolved
                .canonicalize()
                .ok()
                .filter(|p| p.starts_with(&root) && p.is_file())
                .and_then(|p| std::fs::read(p).ok())
                .unwrap_or_default()
        }
        _ => return None,
    };
    let mut data = b"BAIES001".to_vec();
    data.extend_from_slice(&content);
    let hash = scene
        .assets
        .intern_encoded(vec![std::borrow::Cow::Owned(data)])
        .ok()?;
    Some(
        Definition::new("ies_light")
            .param("ies", Value::Asset(hash))
            .input("Vector", "vector")
            .input("Strength", "strength")
            .out("Factor", "fac"),
    )
}
