//! FBX cameras and lights, built on the shared camera/light reader in `asset::scene::camera`.

use glam::{DMat4, DVec3};
use ufbx_write::{Camera, LightDecay, LightType, Node, Vec3};

use super::super::scene::{Result, camera as shared, rna::R};
use super::{FbxCtx, decompose_dmat4};

const MM_TO_INCH: f64 = 1.0 / 25.4;

pub(super) fn write_camera(
    ctx: &mut FbxCtx<'_>,
    ob: R,
    node: Node,
    scene: R,
    fbx_local: DMat4,
) -> Result<Camera> {
    let data = ob.ptr("data")?;
    let cam = shared::read_camera(data, scene)?;
    if !matches!(cam.kind.as_str(), "PERSP" | "ORTHO") {
        ctx.warnings.push(format!(
            "camera '{}': FBX has no {} camera; exporting as perspective",
            cam.name, cam.kind
        ));
    }

    let fbx_cam = ctx.fbx.create_camera(node, &cam.name);
    let (loc, rot, _) = decompose_dmat4(fbx_local);
    let up = rot * DVec3::Y;
    let to = rot * DVec3::NEG_Z;
    let interest = loc + to;
    let gscale = ctx.global_scale;

    let film_w = (cam.sensor_width as f64) * MM_TO_INCH;
    let film_h = (cam.sensor_height as f64) * MM_TO_INCH;
    let film_aspect = if film_h > 0.0 { film_w / film_h } else { 1.5 };
    let offset_x = film_w * (cam.shift_x as f64);
    let offset_y = film_aspect * film_h * (cam.shift_y as f64);

    ctx.fbx
        .set_vec3(fbx_cam.0, "Position", super::to_vec3(loc))?;
    ctx.fbx
        .set_vec3(fbx_cam.0, "UpVector", super::to_vec3(up))?;
    ctx.fbx
        .set_vec3(fbx_cam.0, "InterestPosition", super::to_vec3(interest))?;

    ctx.fbx.set_int(fbx_cam.0, "AspectRatioMode", 2)?;
    ctx.fbx
        .set_real(fbx_cam.0, "AspectWidth", cam.res_x as f64)?;
    ctx.fbx
        .set_real(fbx_cam.0, "AspectHeight", cam.res_y as f64)?;
    ctx.fbx.set_real(
        fbx_cam.0,
        "PixelAspectRatio",
        (cam.pixel_aspect_x / cam.pixel_aspect_y) as f64,
    )?;

    ctx.fbx.set_real(fbx_cam.0, "FilmWidth", film_w)?;
    ctx.fbx.set_real(fbx_cam.0, "FilmHeight", film_h)?;
    ctx.fbx
        .set_real(fbx_cam.0, "FilmAspectRatio", film_aspect)?;
    ctx.fbx.set_real(fbx_cam.0, "FilmOffsetX", offset_x)?;
    ctx.fbx.set_real(fbx_cam.0, "FilmOffsetY", offset_y)?;

    ctx.fbx.set_int(fbx_cam.0, "ApertureMode", 3)?;
    ctx.fbx.set_int(fbx_cam.0, "GateFit", 2)?;
    ctx.fbx
        .set_real(fbx_cam.0, "FieldOfView", (cam.angle_x as f64).to_degrees())?;
    ctx.fbx
        .set_real(fbx_cam.0, "FieldOfViewX", (cam.angle_x as f64).to_degrees())?;
    ctx.fbx
        .set_real(fbx_cam.0, "FieldOfViewY", (cam.angle_y as f64).to_degrees())?;
    ctx.fbx
        .set_real(fbx_cam.0, "FocalLength", cam.lens as f64)?;

    ctx.fbx
        .set_bool(fbx_cam.0, "UseDepthOfField", cam.use_dof)?;
    ctx.fbx.set_real(
        fbx_cam.0,
        "FocusDistance",
        (cam.focus_distance as f64) * gscale,
    )?;

    let proj = if cam.kind == "ORTHO" { 1 } else { 0 };
    ctx.fbx.set_int(fbx_cam.0, "CameraProjectionType", proj)?;
    ctx.fbx
        .set_real(fbx_cam.0, "OrthoZoom", cam.ortho_scale as f64)?;

    ctx.fbx
        .set_real(fbx_cam.0, "NearPlane", (cam.clip_start as f64) * gscale)?;
    ctx.fbx
        .set_real(fbx_cam.0, "FarPlane", (cam.clip_end as f64) * gscale)?;
    ctx.fbx.set_int(fbx_cam.0, "BackPlaneDistanceMode", 1)?;
    ctx.fbx.set_real(
        fbx_cam.0,
        "BackPlaneDistance",
        (cam.clip_end as f64) * gscale,
    )?;

    Ok(fbx_cam)
}

pub(super) fn write_light(ctx: &mut FbxCtx<'_>, ob: R, node: Node) -> Result<()> {
    let data = ob.ptr("data")?;
    let l = shared::read_light(data)?;
    let light_type = match l.kind.as_str() {
        "POINT" => LightType::Point,
        "SUN" => LightType::Directional,
        "SPOT" => LightType::Spot,
        "AREA" => LightType::Area,
        other => {
            ctx.warnings.push(format!(
                "light '{}': unsupported light type {other}; exporting as point light",
                l.name
            ));
            LightType::Point
        }
    };

    let fbx_light = ctx.fbx.create_light(node, &l.name);
    ctx.fbx.light_set_type(fbx_light, light_type);
    ctx.fbx.light_set_color(
        fbx_light,
        Vec3 {
            x: l.color[0] as f64,
            y: l.color[1] as f64,
            z: l.color[2] as f64,
        },
    );
    let intensity = (l.energy as f64) * 100.0 * 2.0f64.powf(l.exposure as f64);
    ctx.fbx.light_set_intensity(fbx_light, intensity);
    ctx.fbx.light_set_decay(fbx_light, LightDecay::Quadratic);
    ctx.fbx
        .set_real(fbx_light.0, "DecayStart", 25.0 * ctx.global_scale)?;
    ctx.fbx.set_bool(fbx_light.0, "CastShadows", l.use_shadow)?;

    if l.kind == "SPOT" {
        let outer_deg = (l.spot_size as f64).to_degrees();
        let inner_deg = ((l.spot_size * (1.0 - l.spot_blend)) as f64).to_degrees();
        ctx.fbx.light_set_outer_angle(fbx_light, outer_deg);
        ctx.fbx.light_set_inner_angle(fbx_light, inner_deg);
    }
    if l.kind == "AREA" {
        ctx.fbx.set_int(fbx_light.0, "AreaLightShape", 0)?;
    }

    Ok(())
}
