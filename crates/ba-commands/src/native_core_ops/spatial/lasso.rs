//! spatial.lasso: pure-Rust 2D lasso / rectangle -> 3D surface coordinates, normal, object
//! coverage, and optional annotated crop PNG.

use crate::native_core_ops::geom::capture;
use crate::native_core_ops::support::{not_found, shim, str_list, validation};
use crate::native_core_ops::{NativeCommandContext, NativeRegistry};
use ba_core::dom::NativeEngine;
use ba_core::lasso::{
    FrustumFilter, LassoRegion, LassoRequest, LassoSurface, bbox_2d, build_frustum_filter,
    convert_region, evaluate_lasso, load_lasso_image_or_dims, parse_margin, resolve_cam_meta,
    surfaces_from_engine_culled,
};
use ba_protocol::CommandError;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub fn register(reg: &mut NativeRegistry) {
    reg.register("spatial.lasso", handle_lasso);
}

fn collect_shown_surfaces(
    engine: &NativeEngine,
    objects: Option<&[String]>,
    exclude: Option<&[String]>,
    frustums: &FrustumFilter,
) -> Result<Vec<LassoSurface>, CommandError> {
    surfaces_from_engine_culled(engine, objects, exclude, frustums)
}

fn parse_region(params: &Value) -> Result<LassoRegion, CommandError> {
    let poly = params.get("polygon").filter(|v| !v.is_null());
    let poly_px = params.get("polygon_px").filter(|v| !v.is_null());
    let rect = params.get("rect").filter(|v| !v.is_null());
    let count = usize::from(poly.is_some()) + usize::from(poly_px.is_some()) + usize::from(rect.is_some());
    if count != 1 {
        return Err(validation(
            "Pass exactly one of 'polygon', 'polygon_px', or 'rect'",
        )
        .with_hint("Example: {\"image\": \"hero.png\", \"rect\": [0.35, 0.35, 0.65, 0.65]}."));
    }
    if poly.is_some() || poly_px.is_some() || rect.is_some() {
        ba_core::lasso::parse_region_params(params)
    } else {
        unreachable!()
    }
}

fn cam_meta_has_explicit_frame(cam_meta_param: Option<&Value>) -> bool {
    match cam_meta_param {
        None | Some(Value::Null) | Some(Value::String(_)) => true,
        Some(Value::Object(map)) => map.get("frame").is_some_and(|v| !v.is_null()),
        Some(_) => false,
    }
}

fn engine_has_geometry(engine: &NativeEngine) -> bool {
    // Blender ObjectType::Mesh == 1; also check evaluated surfaces so curves/text/geonodes count.
    engine.document().ids("OB").any(|ob| ob.int("type") == 1)
        || capture::surfaces(engine).is_ok_and(|s| !s.is_empty())
}

fn handle_lasso(
    ctx: &mut NativeCommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    let image_str = params
        .get("image")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            validation("Parameter 'image' is required")
                .with_hint("Pass the rendered PNG path in 'image'.")
        })?;
    let image_path = PathBuf::from(image_str);
    let region = parse_region(params)?;
    let cam_meta_param = params.get("cam_meta");
    let scene_param = params
        .get("scene")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let frame_param = match params.get("frame") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| validation("Parameter 'frame' must be an integer"))?,
        ),
    };
    let out_crop = params
        .get("out_crop")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let margin = parse_margin(params.get("margin"))?;
    let note = params
        .get("note")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let objects = str_list(params, "objects");
    let exclude = str_list(params, "exclude");

    let (img_dims, rgba) = load_lasso_image_or_dims(&image_path, out_crop.is_some())?;
    let (poly_px, _) = convert_region(&region, img_dims[0], img_dims[1])?;
    let frustums = {
        let bpx = bbox_2d(&poly_px);
        let cm = resolve_cam_meta(&image_path, cam_meta_param, img_dims)?;
        let f = build_frustum_filter(&cm.panels, bpx);
        (cm, f)
    };
    let (cam_meta, frustums) = frustums;
    let has_meta_frame = cam_meta_has_explicit_frame(cam_meta_param);

    let (eval_frame, mut surfaces) = if let Some(scene_raw) = scene_param {
        let scene_path = Path::new(scene_raw);
        if !scene_path.exists() {
            return Err(not_found(format!("Scene file '{}' not found", scene_path.display()))
                .with_hint("Pass an existing .blend file path in 'scene'."));
        }
        let mut temp_engine = NativeEngine::open(scene_path).map_err(shim)?;
        let target_frame = frame_param.unwrap_or_else(|| {
            if has_meta_frame {
                cam_meta.frame
            } else {
                temp_engine.frame()
            }
        });
        if temp_engine.frame() != target_frame {
            temp_engine.frame_set(target_frame).map_err(shim)?;
        }
        let surfs = collect_shown_surfaces(
            &temp_engine,
            objects.as_deref(),
            exclude.as_deref(),
            &frustums,
        )?;
        (target_frame, surfs)
    } else if engine_has_geometry(ctx.engine)
        || cam_meta
            .scene_path
            .as_deref()
            .is_none_or(|p| !Path::new(p).is_file())
    {
        let target_frame = frame_param.unwrap_or_else(|| {
            if has_meta_frame {
                cam_meta.frame
            } else {
                ctx.engine.frame()
            }
        });
        let surfs = capture::at_frame(ctx.engine, Some(target_frame), |eng| {
            collect_shown_surfaces(eng, objects.as_deref(), exclude.as_deref(), &frustums)
        })?;
        (target_frame, surfs)
    } else {
        let meta_path = Path::new(cam_meta.scene_path.as_deref().unwrap());
        let mut temp_engine = NativeEngine::open(meta_path).map_err(shim)?;
        let target_frame = frame_param.unwrap_or(cam_meta.frame);
        if temp_engine.frame() != target_frame {
            temp_engine.frame_set(target_frame).map_err(shim)?;
        }
        let surfs = collect_shown_surfaces(
            &temp_engine,
            objects.as_deref(),
            exclude.as_deref(),
            &frustums,
        )?;
        (target_frame, surfs)
    };

    let req = LassoRequest {
        image: image_path,
        region,
        cam_meta: cam_meta_param.cloned(),
        frame: frame_param,
        out_crop,
        margin,
        note,
    };
    evaluate_lasso(
        &req,
        img_dims,
        rgba.as_ref(),
        &cam_meta,
        eval_frame,
        &mut surfaces,
        started,
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::author;
    use crate::native_core_ops::{COMMANDS, NativeRegistry, check_result};
    use crate::state::SessionState;
    use ba_core::dom::ResetSpec;
    use ba_protocol::{BaConfig, ErrorCode};
    use ba_spec::SpecRegistry;
    use image::{Rgba, RgbaImage};
    use serde_json::json;

    struct TestEnv {
        engine: NativeEngine,
        state: SessionState,
        config: BaConfig,
        reg: NativeRegistry,
        specs: SpecRegistry,
        dir: tempfile::TempDir,
    }

    impl TestEnv {
        fn new(factory: bool) -> Self {
            let bytes = ResetSpec {
                factory,
                width: 512,
                height: 512,
                ..ResetSpec::default()
            }
            .encode()
            .expect("encode reset");
            Self {
                engine: NativeEngine::from_bytes(&bytes).expect("engine"),
                state: SessionState::new("spatial-lasso-unit"),
                config: BaConfig::default(),
                reg: NativeRegistry::new(),
                specs: SpecRegistry::load_all(),
                dir: tempfile::tempdir().expect("tempdir"),
            }
        }

        fn call(&mut self, params: Value) -> Result<Value, CommandError> {
            let out = self.reg.dispatch(
                "spatial.lasso",
                &params,
                &mut self.engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            )?;
            check_result(&self.specs, "spatial.lasso", &out).expect("matches result_schema");
            Ok(out)
        }

        fn write_test_png(&self, name: &str, w: u32, h: u32, rgba: [u8; 4]) -> PathBuf {
            let p = self.dir.path().join(name);
            RgbaImage::from_pixel(w, h, Rgba(rgba))
                .save(&p)
                .expect("save png");
            p
        }
    }

    fn as_vec3(v: &Value) -> [f64; 3] {
        let a = v.as_array().expect("vec3 array");
        [
            a[0].as_f64().unwrap(),
            a[1].as_f64().unwrap(),
            a[2].as_f64().unwrap(),
        ]
    }

    fn assert_vec3_close(actual: [f64; 3], expected: [f64; 3], tol: f64, label: &str) {
        for i in 0..3 {
            assert!(
                (actual[i] - expected[i]).abs() <= tol,
                "{label}[{i}]: got {:?}, expected {:?} (tol {tol})",
                actual,
                expected
            );
        }
    }

    #[test]
    fn command_is_listed_and_routed_via_exec() {
        assert!(COMMANDS.contains(&"spatial.lasso"));
        assert!(SpecRegistry::via_exec("spatial.lasso"));
    }

    #[test]
    fn perspective_raycast_on_cube_and_uv_sphere_matches_ground_truth_under_15ms() {
        let mut env = TestEnv::new(false);
        // 2m cube centered at (0, 0, 0): front face facing -Y is at y = -1.0.
        author::create_mesh_object(
            &mut env.engine,
            "TargetCube",
            &author::cube(1.0),
            Some([0.0, 0.0, 0.0]),
        )
        .unwrap();
        // High-tessellation UV sphere of radius 1.0 centered at (3.0, 0.0, 0.0):
        // closest point to a camera at (3.0, -6.0, 0.0) looking +Y is (3.0, -1.0, 0.0).
        author::create_mesh_object(
            &mut env.engine,
            "TargetSphere",
            &author::uv_sphere(1.0, 128, 64),
            Some([3.0, 0.0, 0.0]),
        )
        .unwrap();

        let img = env.write_test_png("persp.png", 512, 512, [90, 100, 110, 255]);
        // 50mm lens on 36mm sensor -> half-plane = 0.36 at depth 1 -> fov_y_rad = 2 * atan(0.36)
        let fov_y = 2.0 * 0.36_f64.atan();
        let cam_cube = json!({
            "name": "FrontCam",
            "projection": "perspective",
            "camera_pos": [0.0, -6.0, 0.0],
            "forward": [0.0, 1.0, 0.0],
            "right": [1.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "fov_y_rad": fov_y,
            "near": 0.1,
            "far": 100.0
        });

        // At y = -1 (depth 5 from camera at y = -6), view plane spans [-1.8, 1.8] x [-1.8, 1.8].
        // Normalized rect [0.45, 0.45, 0.55, 0.55] spans ndc [-0.1..0.1], which projects onto
        // x in [-0.18, 0.18], z in [-0.18, 0.18] on face y = -1.0!
        let cube_hit = env
            .call(json!({
                "image": img,
                "rect": [0.45, 0.45, 0.55, 0.55],
                "cam_meta": cam_cube,
                "note": "smooth front panel"
            }))
            .unwrap();
        let cube_ms = cube_hit["elapsed_ms"].as_f64().unwrap();
        assert!(
            cube_ms < 15.0,
            "expected cube spatial.lasso < 15 ms, took {cube_ms:.2} ms"
        );
        assert_eq!(cube_hit["hit"], true);
        assert_eq!(cube_hit["panel"], "FrontCam");
        assert_eq!(cube_hit["hit_objects"][0]["name"], "TargetCube");
        assert_eq!(cube_hit["hit_objects"][0]["coverage_pct"], 100.0);
        assert_eq!(cube_hit["hit_objects"][0]["hit_share_pct"], 100.0);
        assert_vec3_close(as_vec3(&cube_hit["center"]), [0.0, -1.0, 0.0], 1e-4, "cube center");
        assert_vec3_close(as_vec3(&cube_hit["nearest"]), [0.0, -1.0, 0.0], 5e-3, "cube nearest");
        assert_vec3_close(as_vec3(&cube_hit["normal"]), [0.0, -1.0, 0.0], 1e-6, "cube normal");
        assert_vec3_close(
            as_vec3(&cube_hit["bbox"]["min"]),
            [-0.18, -1.0, -0.18],
            5e-3,
            "cube bbox.min",
        );
        assert_vec3_close(
            as_vec3(&cube_hit["bbox"]["max"]),
            [0.18, -1.0, 0.18],
            5e-3,
            "cube bbox.max",
        );
        let cube_prompt = cube_hit["agent_prompt"].as_str().unwrap();
        assert!(cube_prompt.contains("smooth front panel"), "{cube_prompt}");
        assert!(
            cube_prompt.contains("Objects: TargetCube (100.0% of lasso rays, 100.0% hit share)"),
            "{cube_prompt}"
        );
        assert!(!cube_prompt.contains("% coverage"), "{cube_prompt}");
        assert!(cube_prompt.contains("
Surface Hit Center: ["), "{cube_prompt}");
        assert!(cube_prompt.contains("
Nearest Surface Hit: ["), "{cube_prompt}");
        assert!(cube_prompt.contains("
Surface Normal: ["), "{cube_prompt}");
        assert!(cube_prompt.contains("
Surface Hit BBox: min ["), "{cube_prompt}");
        assert!(cube_prompt.contains("
Surface Hit Radius: "), "{cube_prompt}");

        // Sphere centered at (3, 0, 0), camera at (3, -6, 0) looking +Y with explicit view_plane.
        // Tight lasso [0.49, 0.49, 0.51, 0.51] around the pole (3.0, -1.0, 0.0).
        let cam_sphere = json!({
            "name": "SphereCam",
            "projection": "perspective",
            "camera_pos": [3.0, -6.0, 0.0],
            "forward": [0.0, 1.0, 0.0],
            "right": [1.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "fov_y_rad": fov_y,
            "view_plane": [-0.36, 0.36, -0.36, 0.36],
            "near": 0.1,
            "far": 100.0
        });
        let sphere_hit = env
            .call(json!({
                "image": img,
                "rect": [0.49, 0.49, 0.51, 0.51],
                "cam_meta": cam_sphere
            }))
            .unwrap();
        let sphere_ms = sphere_hit["elapsed_ms"].as_f64().unwrap();
        assert!(
            sphere_ms < 15.0,
            "expected sphere spatial.lasso < 15 ms, took {sphere_ms:.2} ms"
        );
        assert_eq!(sphere_hit["hit"], true);
        assert_eq!(sphere_hit["hit_objects"][0]["name"], "TargetSphere");
        assert_vec3_close(
            as_vec3(&sphere_hit["center"]),
            [3.0, -1.0, 0.0],
            1e-3,
            "sphere center",
        );
        assert_vec3_close(
            as_vec3(&sphere_hit["nearest"]),
            [3.0, -1.0, 0.0],
            1e-3,
            "sphere nearest",
        );
        assert_vec3_close(
            as_vec3(&sphere_hit["normal"]),
            [0.0, -1.0, 0.0],
            1e-3,
            "sphere normal",
        );
    }

    #[test]
    fn multi_panel_contact_sheet_hits_perspective_and_ortho_panels_independently() {
        let mut env = TestEnv::new(false);
        author::create_mesh_object(
            &mut env.engine,
            "Block",
            &author::cube(1.0),
            Some([0.0, 0.0, 0.0]),
        )
        .unwrap();

        // 804 x 400 sheet: Panel 0 at [0, 0, 400, 400] (perspective front view, looking +Y),
        // 4px gutter, Panel 1 at [404, 0, 400, 400] (orthographic top view, looking -Z).
        let sheet = env.write_test_png("sheet.png", 804, 400, [40, 45, 52, 255]);
        let fov_y = 2.0 * 0.36_f64.atan();
        let meta = json!({
            "version": 1,
            "width": 804,
            "height": 400,
            "frame": 1,
            "panels": [
                {
                    "name": "FrontPersp",
                    "rect_px": [0, 0, 400, 400],
                    "projection": "perspective",
                    "camera_pos": [0.0, -6.0, 0.0],
                    "forward": [0.0, 1.0, 0.0],
                    "right": [1.0, 0.0, 0.0],
                    "up": [0.0, 0.0, 1.0],
                    "fov_y_rad": fov_y,
                    "near": 0.1,
                    "far": 100.0
                },
                {
                    "name": "TopOrtho",
                    "rect_px": [404, 0, 400, 400],
                    "projection": "ortho",
                    "camera_pos": [0.0, 0.0, 8.0],
                    "forward": [0.0, 0.0, -1.0],
                    "right": [1.0, 0.0, 0.0],
                    "up": [0.0, 1.0, 0.0],
                    "ortho_scale": 4.0,
                    "near": 0.1,
                    "far": 100.0
                }
            ]
        });

        // Lasso inside Panel 0 center ([180..220, 180..220] px) -> front face y = -1, normal [0, -1, 0].
        let p0 = env
            .call(json!({
                "image": sheet,
                "polygon_px": [[180, 180], [220, 180], [220, 220], [180, 220]],
                "cam_meta": meta
            }))
            .unwrap();
        assert_eq!(p0["hit"], true);
        assert_eq!(p0["panel"], "FrontPersp");
        assert_eq!(p0["panels_hit"], json!(["FrontPersp"]));
        assert_vec3_close(as_vec3(&p0["center"]), [0.0, -1.0, 0.0], 1e-4, "panel0 center");
        assert_vec3_close(as_vec3(&p0["normal"]), [0.0, -1.0, 0.0], 1e-6, "panel0 normal");

        // Lasso inside Panel 1 upper-right quadrant of top face:
        // Panel 1 rect is [404, 0, 400, 400], ortho_scale = 4.0 -> world x in [-2..2], y in [-2..2].
        // Pixels [604..704, 100..200] -> u_p in [0.5..0.75] => x in [0.0..1.0],
        // v_p in [0.25..0.5] => v_frame in [0.5..0.75] => y in [0.0..1.0], on top face z = +1.0!
        let p1 = env
            .call(json!({
                "image": sheet,
                "polygon_px": [[604, 100], [704, 100], [704, 200], [604, 200]],
                "cam_meta": meta
            }))
            .unwrap();
        assert_eq!(p1["hit"], true);
        assert_eq!(p1["panel"], "TopOrtho");
        assert_eq!(p1["panels_hit"], json!(["TopOrtho"]));
        assert_vec3_close(as_vec3(&p1["center"]), [0.5, 0.5, 1.0], 1e-3, "panel1 center");
        assert_vec3_close(as_vec3(&p1["normal"]), [0.0, 0.0, 1.0], 1e-6, "panel1 normal");
    }

    #[test]
    fn crop_png_out_of_bounds_empty_sky_and_near_clip() {
        let mut env = TestEnv::new(false);
        author::create_mesh_object(
            &mut env.engine,
            "MainBox",
            &author::cube(1.0),
            Some([0.0, 0.0, 0.0]),
        )
        .unwrap();
        // Blocker placed behind near clip plane (at y = -5.5, distance 0.5 < near = 2.0):
        // must be ignored because t_near advances the ray origin to near!
        author::create_mesh_object(
            &mut env.engine,
            "NearClipped",
            &author::cube(0.8),
            Some([0.0, -5.5, 0.0]),
        )
        .unwrap();

        let base_color = [120u8, 80, 60, 255];
        let img = env.write_test_png("base.png", 256, 256, base_color);
        let cam = json!({
            "name": "Cam",
            "projection": "perspective",
            "camera_pos": [0.0, -6.0, 0.0],
            "forward": [0.0, 1.0, 0.0],
            "right": [1.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "fov_y_rad": 2.0 * 0.36_f64.atan(),
            "near": 2.0,
            "far": 100.0
        });

        let crop_path = env.dir.path().join("crops/annotated.png");
        let res = env
            .call(json!({
                "image": img,
                "polygon": [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]],
                "cam_meta": cam,
                "out_crop": crop_path,
                "margin": 0.5
            }))
            .unwrap();
        assert_eq!(res["hit"], true);
        assert_eq!(res["hit_objects"].as_array().unwrap().len(), 1);
        assert_eq!(res["hit_objects"][0]["name"], "MainBox");
        assert_eq!(res["out_path"], crop_path.to_string_lossy().as_ref());
        assert_eq!(res["crop"]["path"], crop_path.to_string_lossy().as_ref());

        let decoded = image::open(&crop_path).expect("valid PNG").to_rgba8();
        assert_eq!(
            (decoded.width(), decoded.height()),
            (
                res["crop"]["width"].as_u64().unwrap() as u32,
                res["crop"]["height"].as_u64().unwrap() as u32
            )
        );
        // Interior center pixel stays pristine; outline pixels have high-contrast cyan stroke.
        let center_px = decoded.get_pixel(decoded.width() / 2, decoded.height() / 2).0;
        assert_eq!(center_px, base_color, "interior lasso pixel must stay unobstructed");
        let cyan_pixels = decoded
            .pixels()
            .filter(|p| p.0[1] > 180 && p.0[2] > 200 && p.0[0] < 40)
            .count();
        assert!(cyan_pixels > 20, "expected cyan outline pixels, got {cyan_pixels}");
        let differing = decoded.pixels().filter(|p| p.0 != base_color).count();
        assert!(differing > 100);

        // Empty-sky lasso (top-left corner [0.01..0.08] misses the 2m cube): graceful hit: false + crop written!
        let sky_crop = env.dir.path().join("crops/sky.png");
        let sky = env
            .call(json!({
                "image": img,
                "rect": [0.01, 0.01, 0.08, 0.08],
                "cam_meta": cam,
                "out_crop": sky_crop
            }))
            .unwrap();
        assert_eq!(sky["hit"], false);
        assert_eq!(sky["hit_count"], 0);
        assert_eq!(sky["hit_objects"], json!([]));
        assert_eq!(sky["center"], Value::Null);
        assert_eq!(sky["nearest"], Value::Null);
        assert_eq!(sky["normal"], Value::Null);
        assert_eq!(sky["bbox"], Value::Null);
        assert_eq!(sky["radius"], 0.0);
        assert!(sky_crop.is_file());
        assert!(
            sky["agent_prompt"]
                .as_str()
                .unwrap()
                .contains("0 geometry hits")
        );

        // Completely out-of-bounds lasso: graceful hit: false, zero rays, no panic!
        let oob = env
            .call(json!({
                "image": img,
                "rect": [1.25, 1.25, 1.65, 1.65],
                "cam_meta": cam
            }))
            .unwrap();
        assert_eq!(oob["hit"], false);
        assert_eq!(oob["rays_cast"], 0);
        assert_eq!(oob["hit_count"], 0);
        assert_eq!(oob["center"], Value::Null);
        assert_eq!(oob["crop"], Value::Null);

        // Degenerate collinear polygon is rejected with ValidationError.
        let err = env
            .call(json!({
                "image": img,
                "polygon": [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
                "cam_meta": cam
            }))
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::ValidationError);
    }

    #[test]
    fn filters_objects_exclude_hidden_haze_lens_shift_and_preserves_frame_checkpoint() {
        use crate::native_core_ops::camera::project::fixtures::volume_only_material;
        use ba_core::dom::Kind;

        let mut env = TestEnv::new(false);
        author::create_mesh_object(
            &mut env.engine,
            "FrontShield",
            &author::cube(1.0),
            Some([0.0, -2.0, 0.0]),
        )
        .unwrap();
        author::create_mesh_object(
            &mut env.engine,
            "BackTarget",
            &author::cube(1.0),
            Some([0.0, 1.0, 0.0]),
        )
        .unwrap();
        let haze_name = author::create_mesh_object(
            &mut env.engine,
            "FogBox",
            &author::cube(1.5),
            Some([0.0, -4.0, 0.0]),
        )
        .unwrap();
        let fog_mat = env.engine.create(Kind::Material, "VolumeFog").unwrap();
        env.engine.enable_nodes(fog_mat).unwrap();
        volume_only_material(&mut env.engine, fog_mat);
        let fog_mesh = author::mesh_handle(&env.engine, &haze_name).unwrap();
        env.engine.append_material(fog_mesh, fog_mat).unwrap();

        // Keyframe BackTarget at frame 1 (x = 0) and frame 10 (x = 1.5), then leave engine at frame 1.
        let back_handle = author::object_handle(&env.engine, "BackTarget").unwrap();
        env.engine
            .keyframe_insert(back_handle, "location", -1, Some(1.0))
            .unwrap();
        author::set_location(&mut env.engine, "BackTarget", [1.5, 1.0, 0.0]).unwrap();
        env.engine
            .keyframe_insert(back_handle, "location", -1, Some(10.0))
            .unwrap();
        env.engine.frame_set(1).unwrap();

        let saved_before = env.engine.exact_save().to_vec();
        let rev_before = env.engine.snapshot().revision();

        let img = env.write_test_png("shifted.png", 400, 400, [80, 90, 100, 255]);
        // Shifted view_plane [0.0, 0.5, -0.25, 0.25]: center pixel u=0.5, v=0.5 shoots along cx = 0.25, cy = 0.0!
        let shifted_cam = json!({
            "name": "ShiftCam",
            "projection": "perspective",
            "camera_pos": [0.0, -5.0, 0.0],
            "forward": [0.0, 1.0, 0.0],
            "right": [1.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_plane": [0.0, 0.5, -0.25, 0.25],
            "near": 0.1,
            "far": 100.0
        });

        // 1. Volume-only FogBox is ignored; FrontShield at y in [-3..-1] is hit at y = -3.0,
        //    depth = 2.0 from y = -5.0 => x = 2.0 * 0.25 = 0.5!
        let hit_front = env
            .call(json!({
                "image": img,
                "rect": [0.48, 0.48, 0.52, 0.52],
                "cam_meta": shifted_cam
            }))
            .unwrap();
        assert_eq!(hit_front["hit"], true);
        assert_eq!(hit_front["hit_objects"][0]["name"], "FrontShield");
        assert_vec3_close(as_vec3(&hit_front["center"]), [0.5, -3.0, 0.0], 1e-3, "shifted front");

        // 2. Exclude FrontShield and evaluate at frame 10: BackTarget moved to [1.5, 1.0, 0.0],
        //    front face at y = 0.0 (depth = 5.0 from y = -5.0 => ray hits x = 5.0 * 0.25 = 1.25,
        //    inside BackTarget's x in [0.5..2.5])!
        let hit_back_f10 = env
            .call(json!({
                "image": img,
                "rect": [0.48, 0.48, 0.52, 0.52],
                "cam_meta": shifted_cam,
                "exclude": ["FrontShield"],
                "frame": 10
            }))
            .unwrap();
        assert_eq!(hit_back_f10["hit"], true);
        assert_eq!(hit_back_f10["frame"], 10);
        assert_eq!(hit_back_f10["hit_objects"][0]["name"], "BackTarget");
        assert_vec3_close(as_vec3(&hit_back_f10["center"]), [1.25, 0.0, 0.0], 1e-3, "frame 10 shifted back");

        // Active engine playhead, revision, bytes, and dirty flag are 100% untouched!
        assert_eq!(env.engine.frame(), 1);
        assert_eq!(env.engine.snapshot().revision(), rev_before);
        assert_eq!(env.engine.exact_save(), saved_before.as_slice());
        assert!(!env.state.dirty);

        // 3. Explicit 'objects' filter naming only BackTarget at frame 1 (where BackTarget is x in [-1..1],
        //    so x = 1.25 misses BackTarget!):
        let miss_f1 = env
            .call(json!({
                "image": img,
                "rect": [0.48, 0.48, 0.52, 0.52],
                "cam_meta": shifted_cam,
                "objects": ["BackTarget"],
                "frame": 1
            }))
            .unwrap();
        assert_eq!(miss_f1["hit"], false);
    }
}