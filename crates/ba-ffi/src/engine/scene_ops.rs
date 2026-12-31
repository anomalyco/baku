//! Scene queries, selection, saving, export, lint, beats and world settings
//! on an engine-backed scene.

use super::{
    BA_INVALID_ID, BA_OBJ_CAMERA, BA_OBJ_CURVE, BA_OBJ_CURVES, BA_OBJ_LIGHT, BA_OBJ_MESH,
    BA_OBJ_POINTCLOUD, BA_OBJ_TEXT, BA_OBJ_VOLUME, BaSceneInfo, EngineCtx, glob_match,
    object_kind_code, shim_err,
};
use crate::film::{BaWorldFog, BaWorldSky};
use crate::{Result, invalid};
use ba_core::dom::{Handle, Kind, StorageField};

fn dom<T>(result: ba_core::dom::Result<T>) -> Result<T> {
    result.map_err(shim_err)
}

fn nonnegative(values: impl IntoIterator<Item = f32>) -> bool {
    values
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0)
}

fn object_is_hidden(ctx: &EngineCtx<'_>, object: Handle) -> Result<bool> {
    let value = dom(ctx.engine.value(object))?;
    let flags = if value.field("visibility_flag").is_some() {
        value.int("visibility_flag")
    } else {
        value.int("restrictflag")
    };
    Ok(flags & (1 | 4) != 0)
}

fn mesh_sdna_count(value: &ba_blend::Value<'_>, primary: &str, fallback: &str) -> Result<u64> {
    let count = value.int(primary).max(value.int(fallback));
    u64::try_from(count).map_err(|_| invalid("negative mesh geometry count"))
}

pub(crate) fn scene_info(ctx: &mut EngineCtx<'_>) -> Result<BaSceneInfo> {
    let scene = dom(ctx.engine.active_scene())?;
    let (frame_start, frame_end, fps, fps_base, active_camera) = {
        let view = dom(ctx.engine.value(scene))?;
        (
            view.int("r.sfra"),
            view.int("r.efra"),
            view.int("r.frs_sec"),
            view.float("r.frs_sec_base"),
            dom(ctx.engine.ptr(scene, "camera"))?,
        )
    };
    let frame_current = ctx.engine.frame();
    let frame_start =
        i32::try_from(frame_start).map_err(|_| invalid("scene frame out of range"))?;
    let frame_end = i32::try_from(frame_end).map_err(|_| invalid("scene frame out of range"))?;
    let fps = u32::try_from(fps).map_err(|_| invalid("scene frame rate out of range"))?;

    let objects = ctx.engine.items(Kind::Object);
    let materials = ctx.engine.items(Kind::Material);
    let collections = ctx.engine.items(Kind::Collection);
    let object_count =
        u32::try_from(objects.len()).map_err(|_| invalid("scene object count overflow"))?;
    let material_count =
        u32::try_from(materials.len()).map_err(|_| invalid("scene material count overflow"))?;
    let collection_count =
        u32::try_from(collections.len()).map_err(|_| invalid("scene collection count overflow"))?;

    let mut mesh_count = 0u32;
    let mut light_count = 0u32;
    let mut camera_count = 0u32;
    let mut total_vertices = 0u64;
    let mut total_faces = 0u64;
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut has_bounds = false;
    for &object in &objects {
        let kind = object_kind_code(ctx.engine, object);
        match kind {
            BA_OBJ_MESH => {
                mesh_count = mesh_count
                    .checked_add(1)
                    .ok_or_else(|| invalid("scene mesh count overflow"))?;
                if let Some(data) = dom(ctx.engine.ptr(object, "data"))?
                    && dom(ctx.engine.kind(data))? == Kind::Mesh
                {
                    let value = dom(ctx.engine.value(data))?;
                    total_vertices = total_vertices
                        .checked_add(mesh_sdna_count(&value, "totvert", "verts_num")?)
                        .ok_or_else(|| invalid("scene vertex count overflow"))?;
                    total_faces = total_faces
                        .checked_add(mesh_sdna_count(&value, "totpoly", "faces_num")?)
                        .ok_or_else(|| invalid("scene face count overflow"))?;
                }
                if !object_is_hidden(ctx, object)? {
                    let bounds = ctx.world_bounds(object, false)?;
                    if bounds.min.iter().any(|v| !v.is_finite())
                        || bounds.max.iter().any(|v| !v.is_finite())
                    {
                        return Err(invalid("non-finite object bounds"));
                    }
                    has_bounds = true;
                    for axis in 0..3 {
                        min[axis] = min[axis].min(bounds.min[axis]);
                        max[axis] = max[axis].max(bounds.max[axis]);
                    }
                }
            }
            BA_OBJ_LIGHT => {
                light_count = light_count
                    .checked_add(1)
                    .ok_or_else(|| invalid("scene light count overflow"))?;
            }
            BA_OBJ_CAMERA => {
                camera_count = camera_count
                    .checked_add(1)
                    .ok_or_else(|| invalid("scene camera count overflow"))?;
            }
            _ => {}
        }
    }

    let (has_active_camera, active_camera_id) = match active_camera {
        Some(object) if dom(ctx.engine.kind(object))? == Kind::Object => {
            (1, ctx.intern_camera(object))
        }
        _ => (0, BA_INVALID_ID),
    };
    let (bound_min, bound_max) = if has_bounds {
        (min, max)
    } else {
        ([0.0; 3], [0.0; 3])
    };

    Ok(BaSceneInfo {
        object_count,
        mesh_count,
        material_count,
        light_count,
        camera_count,
        collection_count,
        frame_current,
        frame_start,
        frame_end,
        fps,
        fps_base,
        has_active_camera,
        active_camera_id,
        has_bounds: u32::from(has_bounds),
        bounds_min: bound_min,
        bounds_max: bound_max,
        total_vertices,
        total_faces,
        is_engine_backed: 1,
        _pad: 0,
    })
}

pub(crate) fn get_frame(ctx: &EngineCtx<'_>) -> Result<i32> {
    Ok(ctx.engine.frame())
}

pub(crate) fn set_frame(ctx: &mut EngineCtx<'_>, frame: u32) -> Result {
    let frame = i32::try_from(frame).map_err(|_| invalid("frame outside scene limits"))?;
    let changed = ctx.engine.frame() != frame;
    dom(ctx.engine.frame_set(frame))?;
    if changed {
        ctx.mark_edited();
    }
    Ok(())
}

pub(crate) fn set_frame_range(ctx: &mut EngineCtx<'_>, start: i32, end: i32) -> Result {
    let scene = dom(ctx.engine.active_scene())?;
    dom(ctx.engine.set_i32(scene, "frame_start", start))?;
    dom(ctx.engine.set_i32(scene, "frame_end", end))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_fps(ctx: &mut EngineCtx<'_>, fps: u32, fps_base: f32) -> Result {
    let scene = dom(ctx.engine.active_scene())?;
    let fps = i32::try_from(fps).map_err(|_| {
        invalid(&format!("the frame rate is {fps} | fix: pass a rate such as 24"))
    })?;
    dom(ctx.engine.set_i32(scene, "render.fps", fps))?;
    dom(ctx
        .engine
        .set_f64(scene, "render.fps_base", f64::from(fps_base)))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn find_object(ctx: &mut EngineCtx<'_>, name: &str) -> Result<u32> {
    if name.starts_with("Fluid.") && ctx.overlay.has_liquids() {
        let frame = ctx.engine.frame().max(0) as u32;
        super::overlay::materialize_overlay_to_engine(ctx.engine, ctx.overlay, frame)?;
    }
    match ctx.engine.find(Kind::Object, name) {
        Ok(object) => Ok(ctx.intern_object(object)),
        Err(error) if error.code == ba_core::dom::BA_ERR_NOT_FOUND => {
            let objects = ctx.engine.items(Kind::Object);
            let names: Vec<_> = objects.iter().map(|&object| ctx.object_name_str(object)).collect();
            Err(crate::unknown_name("object", name, &names))
        }
        Err(error) => Err(shim_err(error)),
    }
}

pub(crate) fn find_mesh(ctx: &mut EngineCtx<'_>, name: &str) -> Result<u32> {
    if name.starts_with("Fluid.") && ctx.overlay.has_liquids() {
        let frame = ctx.engine.frame().max(0) as u32;
        super::overlay::materialize_overlay_to_engine(ctx.engine, ctx.overlay, frame)?;
    }
    let id = find_object(ctx, name)?;
    let object = ctx.resolve_object(id)?;
    if object_kind_code(ctx.engine, object) != BA_OBJ_MESH {
        return Err(invalid(&format!("'{name}' is not a mesh, which this call needs | fix: pass the name of a mesh object")));
    }
    Ok(id)
}

pub(crate) fn objects(ctx: &mut EngineCtx<'_>, pattern: &str) -> Result<Vec<u32>> {
    let in_scene: Option<std::collections::HashSet<Handle>> = ctx
        .engine
        .active_scene()
        .ok()
        .and_then(|sc| ctx.engine.ptr(sc, "master_collection").ok().flatten())
        .and_then(|master| ctx.engine.collection_items(master, "all_objects").ok())
        .map(|items| items.into_iter().collect());
    let handles = ctx.engine.items(Kind::Object);
    let mut ids = Vec::new();
    for object in handles {
        // Hide unlinked library reference shadows (id.lib != 0 and not in master_collection)
        // that exist only as IDOverrideLibrary.reference targets.
        let is_linked = ctx.engine.value(object).is_ok_and(|v| v.ptr("id.lib") != 0);
        if is_linked && in_scene.as_ref().is_some_and(|set| !set.contains(&object)) {
            continue;
        }
        if !glob_match(pattern, &ctx.object_name_str(object)) {
            continue;
        }
        ids.push(ctx.intern_object(object));
    }
    Ok(ids)
}

pub(crate) fn selected(ctx: &mut EngineCtx<'_>) -> Result<Vec<u32>> {
    let handles = dom(ctx.engine.selected_objects())?;
    Ok(handles
        .into_iter()
        .map(|object| ctx.intern_object(object))
        .collect())
}

pub(crate) fn set_selected(ctx: &mut EngineCtx<'_>, ids: &[u32], active_id: u32) -> Result {
    let mut handles = Vec::with_capacity(ids.len());
    for &id in ids {
        handles.push(ctx.resolve_object(id)?);
    }
    let active = if active_id == BA_INVALID_ID {
        None
    } else {
        Some(ctx.resolve_object(active_id)?)
    };
    dom(ctx.engine.select(&handles, active))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn find_collection(ctx: &mut EngineCtx<'_>, name: &str) -> Result<u32> {
    let collection = dom(ctx.engine.find(Kind::Collection, name))?;
    Ok(ctx.intern_collection(collection))
}

pub(crate) fn collections(ctx: &mut EngineCtx<'_>) -> Result<Vec<u32>> {
    Ok(ctx
        .engine
        .items(Kind::Collection)
        .into_iter()
        .map(|collection| ctx.intern_collection(collection))
        .collect())
}

pub(crate) fn collection_name(ctx: &EngineCtx<'_>, id: u32) -> Result<String> {
    let collection = ctx.resolve_collection(id)?;
    Ok(dom(ctx.engine.value(collection))?.id_name().to_owned())
}

pub(crate) fn collection_objects(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    recursive: bool,
) -> Result<Vec<u32>> {
    let collection = ctx.resolve_collection(id)?;
    let key = if recursive { "all_objects" } else { "objects" };
    let handles = dom(ctx.engine.collection_items(collection, key))?;
    let mut ids = Vec::with_capacity(handles.len());
    for object in handles {
        if dom(ctx.engine.kind(object))? == Kind::Object {
            ids.push(ctx.intern_object(object));
        }
    }
    Ok(ids)
}

pub(crate) fn materials(ctx: &mut EngineCtx<'_>) -> Result<Vec<u32>> {
    ctx.seed_materials();
    Ok(ctx
        .engine
        .items(Kind::Material)
        .into_iter()
        .map(|material| ctx.intern_material(material))
        .collect())
}

pub(crate) fn lights(ctx: &mut EngineCtx<'_>) -> Result<Vec<u32>> {
    ctx.seed_lights();
    let handles = ctx.engine.items(Kind::Object);
    let mut ids = Vec::new();
    for object in handles {
        if object_kind_code(ctx.engine, object) == BA_OBJ_LIGHT {
            ids.push(ctx.intern_light(object));
        }
    }
    Ok(ids)
}

pub(crate) fn cameras(ctx: &mut EngineCtx<'_>) -> Result<Vec<u32>> {
    ctx.seed_cameras();
    let handles = ctx.engine.items(Kind::Object);
    let mut ids = Vec::new();
    for object in handles {
        if object_kind_code(ctx.engine, object) == BA_OBJ_CAMERA {
            ids.push(ctx.intern_camera(object));
        }
    }
    Ok(ids)
}

pub(crate) fn save_blend(ctx: &mut EngineCtx<'_>, path: &str) -> Result {
    if path.is_empty() {
        return Err(invalid("the save path is empty | fix: pass a file name ending in .blend"));
    }
    if ctx.overlay.has_liquids() {
        let frame = ctx.engine.frame().max(0) as u32;
        super::overlay::materialize_overlay_to_engine(ctx.engine, ctx.overlay, frame)?;
    }
    if ctx.overlay.has_snow() || ctx.overlay.has_liquids() {
        crate::sim_persist::engine_persist_sim_sources_for_save(
            ctx.engine,
            ctx.overlay,
            std::path::Path::new(path),
            false,
        )
        .map_err(crate::engine)?;
    }
    dom(ctx.engine.flush_deferred_eval())?;
    dom(ctx.engine.flush_deferred())?;
    dom(ctx.engine.file_save_exact(path))?;
    Ok(())
}

pub(crate) fn export_bsg1(
    ctx: &mut EngineCtx<'_>,
    descriptor: &str,
    arena: &str,
    width: u32,
    height: u32,
    samples: u32,
) -> Result {
    if descriptor == arena {
        return Err(invalid("descriptor and arena must differ"));
    }
    if descriptor.is_empty() || arena.is_empty() {
        return Err(invalid("export path must not be empty"));
    }
    if width == 0 || height == 0 {
        return Err(invalid("render dimensions must be positive"));
    }
    if width
        .checked_mul(height)
        .is_none_or(|pixels| pixels > i32::MAX as u32)
    {
        return Err(invalid("render dimensions are too large"));
    }
    if samples == 0 {
        return Err(invalid("sample count must be positive"));
    }
    if samples > i32::MAX as u32 {
        return Err(invalid("sample count exceeds BSG1 limit"));
    }
    let base = ctx.snapshot_for_render(None)?;
    let render = base.render_settings();
    let snapshot = base
        .patch_incremental(ba_scene_graph::SnapshotPatch {
            render: Some(ba_scene_graph::RenderSettings {
                width,
                height,
                samples,
                ..render
            }),
            ..Default::default()
        })
        .map_err(|error| invalid(&format!("invalid BSG1 render settings: {error}")))?;
    // The standalone worker takes the same reduced scene as the live one: no parents, no entity it cannot draw.
    let view = ba_core::cycles_live::render_view(&snapshot).map_err(crate::engine)?;
    let (descriptor_bytes, arena_bytes) =
        crate::scene::encode_snapshot(&view).map_err(crate::engine)?;
    std::fs::write(arena, arena_bytes).map_err(crate::io)?;
    std::fs::write(descriptor, descriptor_bytes).map_err(crate::io)?;
    Ok(())
}

pub(crate) fn lint(ctx: &mut EngineCtx<'_>) -> Result {
    let has_content = ctx.engine.items(Kind::Object).into_iter().any(|object| {
        matches!(
            object_kind_code(ctx.engine, object),
            BA_OBJ_MESH
                | BA_OBJ_CURVE
                | BA_OBJ_CURVES
                | BA_OBJ_TEXT
                | BA_OBJ_VOLUME
                | BA_OBJ_POINTCLOUD
        )
    });
    if !has_content {
        return Err(invalid("the scene has nothing to render | fix: add an object first"));
    }
    let snapshot = ctx.snapshot_for_render(None)?;
    crate::scene::encode_snapshot(&snapshot).map_err(crate::engine)?;
    Ok(())
}

fn marker_name(name: &str) -> Result<String> {
    if name.is_empty() || name.contains('\0') {
        return Err(invalid("invalid beat name"));
    }
    if name.len() < 64 {
        return Ok(name.to_owned());
    }
    let mut end = 63;
    while end > 0 && !name.is_char_boundary(end) {
        end -= 1;
    }
    if end == 0 {
        return Err(invalid("invalid beat name"));
    }
    Ok(name[..end].to_owned())
}

pub(crate) fn beat(ctx: &mut EngineCtx<'_>, frame: u32, name: &str) -> Result {
    let frame = i32::try_from(frame).map_err(|_| invalid("frame outside scene limits"))?;
    let name = marker_name(name)?;
    let scene = dom(ctx.engine.active_scene())?;
    let markers = dom(ctx.engine.collection_items(scene, "timeline_markers"))?;
    for marker in markers {
        let current = dom(ctx.engine.value(marker))?.int("frame");
        if current == i64::from(frame) {
            dom(ctx.engine.timeline_marker_remove(scene, marker))?;
        }
    }
    dom(ctx.engine.timeline_marker_new(scene, &name, frame))?;
    ctx.mark_edited();
    Ok(())
}

fn ensure_world(ctx: &mut EngineCtx<'_>) -> Result<Handle> {
    let scene = dom(ctx.engine.active_scene())?;
    if let Some(world) = dom(ctx.engine.ptr(scene, "world"))?
        && dom(ctx.engine.kind(world))? == Kind::World
    {
        return Ok(world);
    }
    let world = dom(ctx.engine.create(Kind::World, "World"))?;
    dom(ctx.engine.set_ptr(scene, "world", Some(world)))?;
    Ok(world)
}

fn ensure_shader_input(ctx: &mut EngineCtx<'_>, node: Handle, name: &str) -> Result<Handle> {
    match dom(ctx.engine.find_socket(node, name)) {
        Ok(socket) => Ok(socket),
        Err(_) => dom(ctx
            .engine
            .create_input_socket(node, "NodeSocketShader", name, name)),
    }
}

fn world_tree_and_output(
    ctx: &mut EngineCtx<'_>,
    world: Handle,
) -> Result<(Handle, Handle, Handle)> {
    dom(ctx.engine.enable_world_nodes(world))?;
    let tree =
        dom(ctx.engine.node_tree(world))?.ok_or_else(|| invalid("world has no node tree"))?;
    let output = {
        let nodes = dom(ctx.engine.nodes(tree))?;
        let mut found = None;
        for node in nodes {
            let idname = dom(ctx.engine.value(node))?.string("idname").to_owned();
            if idname == "ShaderNodeOutputWorld" {
                found = Some(node);
                break;
            }
        }
        found
    };
    let output = match output {
        Some(node) => node,
        None => dom(ctx.engine.create_node_at(
            tree,
            "ShaderNodeOutputWorld",
            "World Output",
            [300.0, 300.0],
        ))?,
    };
    let surface = ensure_shader_input(ctx, output, "Surface")?;
    let _volume = ensure_shader_input(ctx, output, "Volume")?;
    Ok((tree, output, surface))
}

fn is_fog_node(idname: &str) -> bool {
    matches!(
        idname,
        "ShaderNodeVolumePrincipled"
            | "ShaderNodeVolumeScatter"
            | "ShaderNodeVolumeAbsorption"
            | "ShaderNodeCameraData"
            | "ShaderNodeMapRange"
    )
}

fn clear_world_surface(ctx: &mut EngineCtx<'_>, tree: Handle) -> Result<()> {
    let nodes = dom(ctx.engine.nodes(tree))?;
    for node in nodes.into_iter().rev() {
        let idname = dom(ctx.engine.value(node))?.string("idname").to_owned();
        if idname == "ShaderNodeOutputWorld" || is_fog_node(&idname) {
            continue;
        }
        dom(ctx.engine.remove_node(tree, node))?;
    }
    Ok(())
}

fn reset_world_surface(
    ctx: &mut EngineCtx<'_>,
    world: Handle,
) -> Result<(Handle, Handle, Handle, Handle)> {
    let (tree, output_node, surface) = world_tree_and_output(ctx, world)?;
    clear_world_surface(ctx, tree)?;
    let background =
        dom(ctx
            .engine
            .create_node_at(tree, "ShaderNodeBackground", "Background", [10.0, 300.0]))?;
    let color =
        dom(ctx
            .engine
            .create_input_socket(background, "NodeSocketColor", "Color", "Color"))?;
    let strength =
        dom(ctx
            .engine
            .create_input_socket(background, "NodeSocketFloat", "Strength", "Strength"))?;
    let background_output = dom(ctx.engine.create_output_socket(
        background,
        "NodeSocketShader",
        "Background",
        "Background",
    ))?;
    dom(ctx
        .engine
        .create_link(tree, background, background_output, output_node, surface))?;
    Ok((tree, background, color, strength))
}

fn apply_sky(ctx: &mut EngineCtx<'_>, sky: BaWorldSky) -> Result {
    let world = ensure_world(ctx)?;
    let (tree, background, background_color, background_strength) =
        reset_world_surface(ctx, world)?;
    dom(ctx
        .engine
        .set_socket_color(background_color, [1.0, 1.0, 1.0, 1.0]))?;
    dom(ctx
        .engine
        .set_socket_float(background_strength, sky.strength))?;

    let node =
        dom(ctx
            .engine
            .create_node_at(tree, "ShaderNodeTexSky", "Sky Texture", [-200.0, 300.0]))?;
    let _vector =
        dom(ctx
            .engine
            .create_input_socket(node, "NodeSocketVector", "Vector", "Vector"))?;
    let color = dom(ctx
        .engine
        .create_output_socket(node, "NodeSocketColor", "Color", "Color"))?;
    let cos_elevation = sky.elevation.cos();
    let sun_direction = [
        sky.rotation.sin() * cos_elevation,
        -sky.rotation.cos() * cos_elevation,
        sky.elevation.sin(),
    ];
    let turbidity = [2.2_f32];
    let ground_albedo = [0.3_f32];
    let sun_size = [sky.sun_size];
    let sun_intensity = [sky.sun_intensity];
    let sun_elevation = [sky.elevation];
    let sun_rotation = [sky.rotation];
    let altitude = [sky.altitude];
    let air_density = [sky.air_density];
    let aerosol_density = [sky.aerosol_density];
    let ozone_density = [sky.ozone_density];
    dom(ctx.engine.create_node_storage(
        node,
        "NodeTexSky",
        &[
            StorageField::Int("sky_model", 3),
            StorageField::Int("sun_disc", i64::from(sky.sun_disc != 0)),
            StorageField::Floats("sun_direction", &sun_direction),
            StorageField::Floats("turbidity", &turbidity),
            StorageField::Floats("ground_albedo", &ground_albedo),
            StorageField::Floats("sun_size", &sun_size),
            StorageField::Floats("sun_intensity", &sun_intensity),
            StorageField::Floats("sun_elevation", &sun_elevation),
            StorageField::Floats("sun_rotation", &sun_rotation),
            StorageField::Floats("altitude", &altitude),
            StorageField::Floats("air_density", &air_density),
            StorageField::Floats("dust_density", &aerosol_density),
            StorageField::Floats("aerosol_density", &aerosol_density),
            StorageField::Floats("ozone_density", &ozone_density),
        ],
    ))?;
    dom(ctx
        .engine
        .create_link(tree, node, color, background, background_color))?;
    Ok(())
}

pub(crate) fn world_sky_color(ctx: &mut EngineCtx<'_>, r: f32, g: f32, b: f32) -> Result {
    if !nonnegative([r, g, b]) {
        return Err(invalid(&format!("sky color is [{r}, {g}, {b}] | fix: pass three numbers of 0 or more")));
    }
    let world = ensure_world(ctx)?;
    let (_tree, _background, background_color, background_strength) =
        reset_world_surface(ctx, world)?;
    dom(ctx.engine.set_vec(world, "color", &[r, g, b]))?;
    dom(ctx
        .engine
        .set_socket_color(background_color, [r, g, b, 1.0]))?;
    dom(ctx.engine.set_socket_float(background_strength, 1.0))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn world_atmosphere(
    ctx: &mut EngineCtx<'_>,
    elevation: f32,
    rotation: f32,
    aerosol: f32,
    strength: f32,
) -> Result {
    if !elevation.is_finite() || !rotation.is_finite() || !nonnegative([aerosol, strength]) {
        return Err(invalid(&format!("atmosphere got elevation {elevation}, rotation {rotation}, aerosol {aerosol} and strength {strength} | fix: pass finite angles in radians, and an aerosol and strength of 0 or more")));
    }
    apply_sky(
        ctx,
        BaWorldSky {
            elevation,
            rotation,
            altitude: 0.0,
            air_density: 1.0,
            aerosol_density: aerosol,
            ozone_density: 1.0,
            sun_size: 0.545_f32.to_radians(),
            sun_intensity: 1.0,
            sun_disc: 1,
            strength,
        },
    )?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn world_sky(ctx: &mut EngineCtx<'_>, cfg: &BaWorldSky) -> Result {
    let sky = *cfg;
    if !sky.elevation.is_finite()
        || !sky.rotation.is_finite()
        || !nonnegative([
            sky.altitude,
            sky.air_density,
            sky.aerosol_density,
            sky.ozone_density,
            sky.sun_size,
            sky.sun_intensity,
            sky.strength,
        ])
        || sky.sun_disc > 1
    {
        return Err(invalid("a world sky setting is negative or not finite | fix: pass finite angles, and densities, sun values and strength of 0 or more"));
    }
    apply_sky(ctx, sky)?;
    ctx.mark_edited();
    Ok(())
}

fn clear_world_fog(ctx: &mut EngineCtx<'_>, tree: Handle) -> Result<()> {
    let nodes = dom(ctx.engine.nodes(tree))?;
    for node in nodes.into_iter().rev() {
        let idname = dom(ctx.engine.value(node))?.string("idname").to_owned();
        if is_fog_node(&idname) {
            dom(ctx.engine.remove_node(tree, node))?;
        }
    }
    Ok(())
}

fn apply_world_fog(ctx: &mut EngineCtx<'_>, world: Handle, fog: BaWorldFog) -> Result {
    let (tree, output, _surface) = world_tree_and_output(ctx, world)?;
    clear_world_fog(ctx, tree)?;
    if fog.density <= 0.0 {
        return Ok(());
    }

    let volume = dom(ctx.engine.create_node_at(
        tree,
        "ShaderNodeVolumePrincipled",
        "World Volume",
        [-100.0, -100.0],
    ))?;
    let color = dom(ctx
        .engine
        .create_input_socket(volume, "NodeSocketColor", "Color", "Color"))?;
    dom(ctx
        .engine
        .set_socket_color(color, [fog.tint[0], fog.tint[1], fog.tint[2], 1.0]))?;
    let _color_attribute = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketString",
        "Color Attribute",
        "Color Attribute",
    ))?;
    let density =
        dom(ctx
            .engine
            .create_input_socket(volume, "NodeSocketFloat", "Density", "Density"))?;
    dom(ctx.engine.set_socket_float(density, fog.density))?;
    let density_attribute = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketString",
        "Density Attribute",
        "Density Attribute",
    ))?;
    dom(ctx.engine.set_socket_string(density_attribute, "density"))?;
    let anisotropy =
        dom(ctx
            .engine
            .create_input_socket(volume, "NodeSocketFloat", "Anisotropy", "Anisotropy"))?;
    dom(ctx.engine.set_socket_float(anisotropy, fog.anisotropy))?;
    let absorption = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketColor",
        "Absorption Color",
        "Absorption Color",
    ))?;
    dom(ctx
        .engine
        .set_socket_color(absorption, [0.0, 0.0, 0.0, 1.0]))?;
    let emission_strength = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketFloat",
        "Emission Strength",
        "Emission Strength",
    ))?;
    dom(ctx
        .engine
        .set_socket_float(emission_strength, fog.emission_strength))?;
    let emission_color = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketColor",
        "Emission Color",
        "Emission Color",
    ))?;
    dom(ctx.engine.set_socket_color(
        emission_color,
        [
            fog.emission_color[0],
            fog.emission_color[1],
            fog.emission_color[2],
            1.0,
        ],
    ))?;
    let blackbody_intensity = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketFloat",
        "Blackbody Intensity",
        "Blackbody Intensity",
    ))?;
    dom(ctx.engine.set_socket_float(blackbody_intensity, 0.0))?;
    let blackbody_tint = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketColor",
        "Blackbody Tint",
        "Blackbody Tint",
    ))?;
    dom(ctx
        .engine
        .set_socket_color(blackbody_tint, [1.0, 1.0, 1.0, 1.0]))?;
    let temperature = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketFloat",
        "Temperature",
        "Temperature",
    ))?;
    dom(ctx.engine.set_socket_float(temperature, 1000.0))?;
    let temperature_attribute = dom(ctx.engine.create_input_socket(
        volume,
        "NodeSocketString",
        "Temperature Attribute",
        "Temperature Attribute",
    ))?;
    dom(ctx
        .engine
        .set_socket_string(temperature_attribute, "temperature"))?;
    let volume_output =
        dom(ctx
            .engine
            .create_output_socket(volume, "NodeSocketShader", "Volume", "Volume"))?;
    let volume_in = ensure_shader_input(ctx, output, "Volume")?;

    if fog.start_m > 0.0 || fog.falloff_m > 0.0 {
        let camera = dom(ctx.engine.create_node_at(
            tree,
            "ShaderNodeCameraData",
            "Camera Data",
            [-600.0, -100.0],
        ))?;
        let _view_vector = dom(ctx.engine.create_output_socket(
            camera,
            "NodeSocketVector",
            "View Vector",
            "View Vector",
        ))?;
        let _view_z = dom(ctx.engine.create_output_socket(
            camera,
            "NodeSocketFloat",
            "View Z Depth",
            "View Z Depth",
        ))?;
        let view_distance = dom(ctx.engine.create_output_socket(
            camera,
            "NodeSocketFloat",
            "View Distance",
            "View Distance",
        ))?;

        let map = dom(ctx.engine.create_node_at(
            tree,
            "ShaderNodeMapRange",
            "Map Range",
            [-350.0, -100.0],
        ))?;
        let value = dom(ctx
            .engine
            .create_input_socket(map, "NodeSocketFloat", "Value", "Value"))?;
        let from_min =
            dom(ctx
                .engine
                .create_input_socket(map, "NodeSocketFloat", "From Min", "From Min"))?;
        let from_max =
            dom(ctx
                .engine
                .create_input_socket(map, "NodeSocketFloat", "From Max", "From Max"))?;
        let to_min =
            dom(ctx
                .engine
                .create_input_socket(map, "NodeSocketFloat", "To Min", "To Min"))?;
        let to_max =
            dom(ctx
                .engine
                .create_input_socket(map, "NodeSocketFloat", "To Max", "To Max"))?;
        let steps = dom(ctx
            .engine
            .create_input_socket(map, "NodeSocketFloat", "Steps", "Steps"))?;
        let result =
            dom(ctx
                .engine
                .create_output_socket(map, "NodeSocketFloat", "Result", "Result"))?;
        let _vector_out =
            dom(ctx
                .engine
                .create_output_socket(map, "NodeSocketVector", "Vector", "Vector"))?;

        let start = fog.start_m.max(0.0);
        let from_max_value = if fog.falloff_m > 0.0 {
            start + fog.falloff_m
        } else {
            start + 10.0
        };
        let to_min_value = if fog.start_m > 0.0 { 0.0 } else { fog.density };
        let to_max_value = if fog.falloff_m > 0.0 && fog.start_m == 0.0 {
            0.0
        } else {
            fog.density
        };
        dom(ctx.engine.set_socket_float(value, 0.0))?;
        dom(ctx.engine.set_socket_float(from_min, start))?;
        dom(ctx.engine.set_socket_float(from_max, from_max_value))?;
        dom(ctx.engine.set_socket_float(to_min, to_min_value))?;
        dom(ctx.engine.set_socket_float(to_max, to_max_value))?;
        dom(ctx.engine.set_socket_float(steps, 4.0))?;
        dom(ctx.engine.create_node_storage(
            map,
            "NodeMapRange",
            &[
                StorageField::Int("data_type", 10),
                StorageField::Int("interpolation_type", 0),
                StorageField::Int("clamp", 1),
            ],
        ))?;
        dom(ctx
            .engine
            .create_link(tree, camera, view_distance, map, value))?;
        dom(ctx.engine.create_link(tree, map, result, volume, density))?;
    }

    dom(ctx
        .engine
        .create_link(tree, volume, volume_output, output, volume_in))?;
    Ok(())
}

pub(crate) fn world_fog(ctx: &mut EngineCtx<'_>, cfg: &BaWorldFog) -> Result {
    let fog = *cfg;
    if !nonnegative([
        fog.density,
        fog.emission_strength,
        fog.start_m,
        fog.falloff_m,
    ]) || !nonnegative(fog.tint)
        || !nonnegative(fog.emission_color)
        || !(-1.0..=1.0).contains(&fog.anisotropy)
    {
        return Err(invalid("a world fog setting is out of range | fix: keep density, emission_strength, start_m, falloff_m and colors at 0 or more, and anisotropy from -1 to 1"));
    }
    let world = ensure_world(ctx)?;
    apply_world_fog(ctx, world, fog)?;
    ctx.mark_edited();
    Ok(())
}

fn hdri_image_name(path: &str) -> String {
    let trimmed = path.strip_prefix("//").unwrap_or(path);
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or("HDRI");
    if base.len() <= 63 {
        return base.to_owned();
    }
    let mut end = 63;
    while end > 0 && !base.is_char_boundary(end) {
        end -= 1;
    }
    base[..end].to_owned()
}

pub(crate) fn world_hdri(
    ctx: &mut EngineCtx<'_>,
    path: &str,
    strength: f32,
    rotation: f32,
    tint: [f32; 3],
) -> Result {
    if path.is_empty() || !rotation.is_finite() || !nonnegative([strength]) || !nonnegative(tint) {
        return Err(invalid(&format!("HDRI got path '{path}', strength {strength}, rotation {rotation} and tint {tint:?} | fix: pass an image path, a strength and tint of 0 or more and a finite rotation")));
    }
    let bytes = std::fs::read(path).map_err(crate::io_at(path))?;
    let image = dom(ctx
        .engine
        .create_packed_image(&hdri_image_name(path), path, &bytes))?;
    dom(ctx
        .engine
        .set_str(image, "colorspace_settings.name", "Linear Rec.709"))?;

    let world = ensure_world(ctx)?;
    let (tree, background, background_color, background_strength) =
        reset_world_surface(ctx, world)?;
    dom(ctx
        .engine
        .set_socket_color(background_color, [1.0, 1.0, 1.0, 1.0]))?;
    dom(ctx.engine.set_socket_float(background_strength, strength))?;

    let coordinates = dom(ctx.engine.create_node_at(
        tree,
        "ShaderNodeTexCoord",
        "Texture Coordinate",
        [-900.0, 300.0],
    ))?;
    let generated = dom(ctx.engine.create_output_socket(
        coordinates,
        "NodeSocketVector",
        "Generated",
        "Generated",
    ))?;

    let mapping =
        dom(ctx
            .engine
            .create_node_at(tree, "ShaderNodeMapping", "Mapping", [-650.0, 300.0]))?;
    let vector =
        dom(ctx
            .engine
            .create_input_socket(mapping, "NodeSocketVector", "Vector", "Vector"))?;
    let _location =
        dom(ctx
            .engine
            .create_input_socket(mapping, "NodeSocketVector", "Location", "Location"))?;
    let mapping_rotation =
        dom(ctx
            .engine
            .create_input_socket(mapping, "NodeSocketVector", "Rotation", "Rotation"))?;
    let scale = dom(ctx
        .engine
        .create_input_socket(mapping, "NodeSocketVector", "Scale", "Scale"))?;
    dom(ctx.engine.set_socket_vector(scale, [1.0, 1.0, 1.0]))?;
    let mapped =
        dom(ctx
            .engine
            .create_output_socket(mapping, "NodeSocketVector", "Vector", "Vector"))?;
    dom(ctx
        .engine
        .set_socket_vector(mapping_rotation, [0.0, 0.0, rotation]))?;
    dom(ctx.engine.set_str(mapping, "vector_type", "VECTOR"))?;

    let environment = dom(ctx.engine.create_node_at(
        tree,
        "ShaderNodeTexEnvironment",
        "Environment Texture",
        [-400.0, 300.0],
    ))?;
    let env_vector =
        dom(ctx
            .engine
            .create_input_socket(environment, "NodeSocketVector", "Vector", "Vector"))?;
    let env_color =
        dom(ctx
            .engine
            .create_output_socket(environment, "NodeSocketColor", "Color", "Color"))?;
    let _env_alpha =
        dom(ctx
            .engine
            .create_output_socket(environment, "NodeSocketFloat", "Alpha", "Alpha"))?;
    dom(ctx.engine.set_ptr(environment, "image", Some(image)))?;

    dom(ctx
        .engine
        .create_link(tree, coordinates, generated, mapping, vector))?;
    dom(ctx
        .engine
        .create_link(tree, mapping, mapped, environment, env_vector))?;

    if tint != [1.0, 1.0, 1.0] {
        let mix =
            dom(ctx
                .engine
                .create_node_at(tree, "ShaderNodeMixRGB", "Tint", [-150.0, 300.0]))?;
        let factor =
            dom(ctx
                .engine
                .create_input_socket(mix, "NodeSocketFloatFactor", "Fac", "Fac"))?;
        dom(ctx.engine.set_socket_float(factor, 1.0))?;
        let color1 =
            dom(ctx
                .engine
                .create_input_socket(mix, "NodeSocketColor", "Color1", "Color1"))?;
        let color2 =
            dom(ctx
                .engine
                .create_input_socket(mix, "NodeSocketColor", "Color2", "Color2"))?;
        dom(ctx
            .engine
            .set_socket_color(color2, [tint[0], tint[1], tint[2], 1.0]))?;
        let mixed = dom(ctx
            .engine
            .create_output_socket(mix, "NodeSocketColor", "Color", "Color"))?;
        dom(ctx.engine.set_str(mix, "blend_type", "MULTIPLY"))?;
        dom(ctx
            .engine
            .create_link(tree, environment, env_color, mix, color1))?;
        dom(ctx
            .engine
            .create_link(tree, mix, mixed, background, background_color))?;
    } else {
        dom(ctx
            .engine
            .create_link(tree, environment, env_color, background, background_color))?;
    }
    ctx.mark_edited();
    Ok(())
}


/// Create a collection named `name` (made unique if taken) under `parent`, or under the
/// scene's own collection when `parent` is `BA_INVALID_ID`.
pub(crate) fn collection_new(ctx: &mut EngineCtx<'_>, name: &str, parent: u32) -> Result<u32> {
    let parent = if parent == BA_INVALID_ID {
        dom(ctx.engine.active_scene())?
    } else {
        ctx.resolve_collection(parent)?
    };
    let collection = dom(ctx.engine.create(Kind::Collection, name))?;
    dom(ctx.engine.link_child(parent, collection))?;
    ctx.mark_edited();
    Ok(ctx.intern_collection(collection))
}

/// Link an object into a collection. With `move_`, it then leaves the scene's own collection
/// (if it was there), so it shows once in the outliner, under the collection.
pub(crate) fn collection_link_object(ctx: &mut EngineCtx<'_>, collection: u32, object: u32, move_: bool) -> Result {
    let collection = ctx.resolve_collection(collection)?;
    let object = ctx.resolve_object(object)?;
    dom(ctx.engine.link_object(collection, object))?;
    if move_ {
        let scene = dom(ctx.engine.active_scene())?;
        let _ = ctx.engine.unlink_object(scene, object);
    }
    ctx.mark_edited();
    Ok(())
}

/// Make `child` a child collection of `parent`. With `move_`, it then leaves the scene's own
/// collection (if it was there).
pub(crate) fn collection_link_child(ctx: &mut EngineCtx<'_>, parent: u32, child: u32, move_: bool) -> Result {
    let parent = ctx.resolve_collection(parent)?;
    let child = ctx.resolve_collection(child)?;
    dom(ctx.engine.link_child(parent, child))?;
    if move_ {
        let scene = dom(ctx.engine.active_scene())?;
        let _ = ctx.engine.unlink_child(scene, child);
    }
    ctx.mark_edited();
    Ok(())
}

/// Set a custom (ID) property from JSON text on the scene (kind 0), an object (1) or a
/// collection (2). Objects become nested property groups; scalar arrays typed arrays.
pub(crate) fn id_set_property(ctx: &mut EngineCtx<'_>, kind: u32, id: u32, key: &str, json: &str) -> Result {
    let target = match kind {
        0 => dom(ctx.engine.active_scene())?,
        1 => ctx.resolve_object(id)?,
        2 => ctx.resolve_collection(id)?,
        _ => return Err(invalid("kind must be 0 (scene), 1 (object) or 2 (collection)")),
    };
    let value: serde_json::Value = serde_json::from_str(json).map_err(|e| invalid(&format!("value is not JSON: {e}")))?;
    dom(ctx.engine.idprop_set(target, key, value))?;
    ctx.mark_edited();
    Ok(())
}
