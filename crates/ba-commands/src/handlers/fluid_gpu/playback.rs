//! Native seek + portable Blender playback. Keyed objects are ordinary local
//! meshes: variable topology, empty intervals and visibility survive a .blend
//! round trip and work in Blender's batched renderer without a frame callback.

use super::material::{self, Materials};
use super::{
    DEFAULT_OUTPUT_OBJECT, count, fluid_error, get, option, output_name, round_ms, validation,
};
use crate::handlers::asset::{
    Handles,
    rna::{Arg, R},
};
use ba_fluid_gpu::sequence::{Layer, Sequence, Surface, droplet_axes};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::{BlenderEngine, rna};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

#[cfg(feature = "farm")]
pub(crate) mod live;

const OWNER: &str = "baku_fluid_sequence";

fn error(message: String) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!("Fluid playback: {message}"),
    )
}

pub(super) fn field(mesh: R, name: &str, kind: &str, values: &mut [f32]) -> Result<(), String> {
    let attr = mesh
        .ptr("attributes")?
        .make("new", &[Arg::Str(name), Arg::Str(kind), Arg::Str("POINT")])?;
    attr.ptr("data")?
        .put(if kind == "FLOAT" { "value" } else { "vector" }, values)
}

fn has_attribute(mesh: R, name: &str) -> Result<bool, String> {
    Ok(mesh.ptr("attributes")?.named(name)?.is_some())
}

fn upload_scalars(
    data: R,
    scalars: Vec<(&'static str, Vec<f32>)>,
    mixed: bool,
    foam: bool,
) -> Result<(), String> {
    let mut columns = BTreeMap::new();
    for (name, values) in scalars {
        columns.entry(name).or_insert(values);
    }
    let is_channel = |name: &str| {
        matches!(
            name,
            "mix_color_r"
                | "mix_color_g"
                | "mix_color_b"
                | "mix_absorption_r"
                | "mix_absorption_g"
                | "mix_absorption_b"
        )
    };
    for (name, values) in columns.iter_mut() {
        let key = *name;
        if is_channel(key) {
            continue;
        }
        if !mixed && key.starts_with("mix_") {
            continue;
        }
        if !foam && matches!(key, "foam_density" | "foam_edge" | "foam_age") {
            continue;
        }
        if has_attribute(data, key)? {
            continue;
        }
        field(data, key, "FLOAT", values)?;
    }
    if mixed {
        for (target, channels) in [
            ("mix_color", ["mix_color_r", "mix_color_g", "mix_color_b"]),
            (
                "mix_absorption",
                ["mix_absorption_r", "mix_absorption_g", "mix_absorption_b"],
            ),
        ] {
            let mut present = 0;
            for channel in channels {
                if columns.contains_key(channel) {
                    present += 1;
                }
            }
            if present == 0 || has_attribute(data, target)? {
                continue;
            }
            if present != 3 {
                return Err(format!("incomplete scalar channels for '{target}'"));
            }
            let red = columns.get(channels[0]).unwrap();
            let green = columns.get(channels[1]).unwrap();
            let blue = columns.get(channels[2]).unwrap();
            if red.len() != green.len() || red.len() != blue.len() {
                return Err(format!("mismatched scalar channel lengths for '{target}'"));
            }
            let mut values = Vec::with_capacity(red.len() * 3);
            for i in 0..red.len() {
                values.extend_from_slice(&[red[i], green[i], blue[i]]);
            }
            field(data, target, "FLOAT_VECTOR", &mut values)?;
        }
    }
    if foam {
        for (source, alias) in [("foam_density", "foam"), ("foam_edge", "edge_foam")] {
            if columns.contains_key(alias) || has_attribute(data, alias)? {
                continue;
            }
            if let Some(values) = columns.get(source) {
                let mut alias_values = values.clone();
                field(data, alias, "FLOAT", &mut alias_values)?;
            }
        }
    }
    Ok(())
}

/// Cycles can sample these fields identically on a keyed mesh or a
/// random-access cache seek. No dependency on an earlier Blender frame.
/// The second backtrace crosses its reset while its weight is zero.
fn flow_fields(
    data: R,
    mesh: &ba_fluid_gpu::mesher::FluidMesh,
    time: f32,
    has_foam: bool,
) -> Result<(), String> {
    use glam::Vec3;
    let count = mesh.vertex_count();
    let mut bending = vec![0_f32; count];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let ix = tri.map(|i| i as usize);
        for (a, b) in [(ix[0], ix[1]), (ix[1], ix[2]), (ix[2], ix[0])] {
            let angle = 1. - Vec3::from(mesh.normals[a]).dot(Vec3::from(mesh.normals[b]));
            bending[a] = bending[a].max(angle);
            bending[b] = bending[b].max(angle);
        }
    }
    let period = 0.095;
    let t = (time / period).fract();
    let alpha = 0.5 + 0.5 * (std::f32::consts::TAU * t).cos();
    let mut ripple = Vec::with_capacity(count);
    let mut foam = if has_foam {
        Vec::new()
    } else {
        Vec::with_capacity(count)
    };
    let mut coords = Vec::with_capacity(count);
    for (i, &angle) in bending.iter().enumerate() {
        let speed = Vec3::from(mesh.velocities[i]).length();
        let bend = (3. * angle).clamp(0., 1.);
        let energy = (speed / (speed + 0.5)).clamp(0., 1.);
        ripple.push((0.035 + energy * (0.7 + 0.45 * bend)).min(1.));
        if !has_foam {
            foam.push((bend * energy * (mesh.normals[i][2] * 1.2 + 0.13)).clamp(0., 1.));
        }
    }
    for (name, phase) in [("flow_a", t), ("flow_b", (t + 0.5).fract())] {
        let dt = (phase - 0.5) * period;
        coords.clear();
        for (p, v) in mesh.positions.iter().zip(&mesh.velocities) {
            coords.push((Vec3::from(*p) - dt * Vec3::from(*v)).to_array());
        }
        field(data, name, "FLOAT_VECTOR", coords.as_flattened_mut())?;
    }
    field(data, "flow_mix", "FLOAT", &mut vec![alpha; count])?;
    field(data, "ripple", "FLOAT", &mut ripple)?;
    if !has_foam {
        field(data, "foam", "FLOAT", &mut foam)?;
    }
    Ok(())
}

/// Native point clouds retain material slots on the temporary copy. Replace
/// the point columns (including built-in radius) rather than appending aliases.
#[cfg(feature = "farm")]
pub(crate) fn upload_points(data: R, mut surface: Surface) -> Result<(), String> {
    let mesh = &mut surface.mesh;
    if !mesh.indices.is_empty() || mesh.vertex_count() > i32::MAX as usize {
        return Err("invalid spray point cloud".into());
    }
    data.exec("resize", &[Arg::Num(mesh.vertex_count() as f64)])?;
    if mesh.positions.is_empty() {
        return Ok(());
    }
    let attrs = data.ptr("attributes")?;
    let put = |name: &str, kind: &str, values: &mut [f32]| {
        if let Some(attr) = attrs.named(name)? {
            attr.ptr("data")?
                .put(if kind == "FLOAT" { "value" } else { "vector" }, values)
        } else {
            field(data, name, kind, values)
        }
    };
    put(
        "position",
        "FLOAT_VECTOR",
        mesh.positions.as_flattened_mut(),
    )?;
    put(
        "velocity",
        "FLOAT_VECTOR",
        mesh.velocities.as_flattened_mut(),
    )?;
    for (name, mut values) in surface.scalars {
        put(name, "FLOAT", &mut values)?;
    }
    Ok(())
}

/// The cache reader validates every index before it reaches this point. Reuse
/// the existing Mesh ID (and hence material slots, transforms and modifiers).
/// Blender 5.3 consumes POINT custom_normal float3s directly as vertex normals.
pub(crate) fn upload(
    engine: &BlenderEngine,
    name: &str,
    mut surface: Surface,
    time: f32,
    mixed: bool,
    foam: bool,
    skip_legacy: bool,
) -> Result<R, String> {
    let has_foam = skip_legacy
        || surface
            .scalars
            .iter()
            .any(|(key, _)| *key == "foam" || *key == "foam_density");
    let scalars = std::mem::take(&mut surface.scalars);
    let objects = R::data()?.ptr("objects")?;
    if let Some(ob) = objects.named(name)? {
        if ob.string("type")? != "MESH" || ob.string("mode")? != "OBJECT" {
            return Err(format!("'{name}' must be a mesh in Object mode"));
        }
        let data = ob.ptr("data")?;
        if data.boolean("is_editmode")? {
            return Err(format!(
                "'{name}' has a live edit mesh in another view layer"
            ));
        }
        if data.opt("library")?.is_some() || data.opt("override_library")?.is_some() {
            return Err(format!("'{name}' requires a local mesh"));
        }
    }
    let mesh = &mut surface.mesh;
    if mesh.vertex_count() > i32::MAX as usize || mesh.indices.len() > i32::MAX as usize {
        return Err("mesh exceeds Blender index limits".into());
    }
    engine
        .mesh_upload(
            name,
            mesh.positions.as_flattened(),
            bytemuck::cast_slice(&mesh.indices),
            &vec![3; mesh.triangle_count()],
            true,
        )
        .map_err(|e| e.message)?;
    let object = objects
        .named(name)?
        .ok_or_else(|| format!("mesh '{name}' not found after upload"))?;
    if !mesh.positions.is_empty() {
        let data = object.ptr("data")?;
        if !mesh.indices.is_empty() {
            flow_fields(data, mesh, time, has_foam)?;
            field(
                data,
                "custom_normal",
                "FLOAT_VECTOR",
                mesh.normals.as_flattened_mut(),
            )?;
        }
        field(
            data,
            "velocity",
            "FLOAT_VECTOR",
            mesh.velocities.as_flattened_mut(),
        )?;
        // Preserve droplet volume while stretching fast airborne spray
        // along the velocity vector. Foam and bubbles remain spherical.
        if let (Some((_, radii)), Some((_, kinds))) = (
            scalars.iter().find(|v| v.0 == "radius"),
            scalars.iter().find(|v| v.0 == "kind"),
        ) {
            let radii = scalars
                .iter()
                .find(|v| v.0 == "film_radius")
                .map_or(radii, |v| &v.1);
            let limits = scalars.iter().find(|v| v.0 == "wall_limit");
            let mut axes = Vec::with_capacity(mesh.vertex_count());
            for ((&r, &kind), &v) in radii.iter().zip(kinds).zip(&mesh.velocities) {
                let speed = glam::Vec3::from(v).length();
                let cap = limits.map_or(f32::MAX, |v| v.1[axes.len()]);
                axes.push(droplet_axes(r, kind, speed, cap));
            }
            field(data, "drop_axes", "FLOAT_VECTOR", axes.as_flattened_mut())?;
        }
        upload_scalars(data, scalars, mixed, foam)?;
    }
    Ok(object)
}

/// Publish a baked gas track as a native Blender Volume. The filename
/// padding comes from the writer; Blender indexes from 1, not frame_start.
pub(super) fn volume(
    ctx: &mut crate::CommandContext<'_>,
    dir: &Path,
    seq: &Sequence,
    name: &str,
) -> Result<(), CommandError> {
    let _handles = Handles::acquire().map_err(error)?;
    let anchor = std::path::absolute(dir.join(Layer::Vdb.file(seq.frame_start)))
        .map_err(|e| error(e.to_string()))?;
    let uid = (|| -> Result<i64, String> {
        let data = R::data()?;
        let objects = data.ptr("objects")?;
        let scene = R::context()?.ptr("scene")?;
        let volume = if let Some(ob) = objects.named(name)? {
            if ob.string("type")? != "VOLUME"
                || ob.opt("library")?.is_some()
                || ob.ptr("data")?.opt("library")?.is_some()
                || ob.ptr("data")?.int("users")? != 1
                || scene.ptr("objects")?.named(name)?.is_none()
            {
                return Err(format!(
                    "object '{name}' is in use; choose a new output_object"
                ));
            }
            ob.ptr("data")?
        } else {
            let volume = data.ptr("volumes")?.make("new", &[Arg::Str(name)])?;
            let ob = objects.make("new", &[Arg::Str(name), Arg::Ptr(volume)])?;
            scene
                .ptr("collection")?
                .ptr("objects")?
                .exec("link", &[Arg::Ptr(ob)])?;
            volume
        };
        let start = i32::try_from(seq.frame_start).map_err(|e| e.to_string())?;
        let duration =
            i32::try_from(seq.frame_end - seq.frame_start + 1).map_err(|e| e.to_string())?;
        volume.set_str("filepath", anchor.to_str().ok_or("invalid VDB path")?)?;
        volume.set_bool("is_sequence", true)?;
        volume.set_int("frame_start", start)?;
        volume.set_int("frame_duration", duration)?;
        volume.set_int("frame_offset", start - 1)?;
        volume.set_str("sequence_mode", "EXTEND")?;
        if seq.output.stride > 1 {
            // Hold each sparse sample until the next written frame.
            for i in 0..duration {
                volume.set_int(
                    "frame_offset",
                    start - 1 - (i as u32 % seq.output.stride) as i32,
                )?;
                rna::keyframe_insert(
                    volume.0,
                    "frame_offset",
                    -1,
                    Some(f64::from(start) + f64::from(i)),
                )
                .map_err(|e| e.message)?;
            }
        }
        Ok(i64::from(volume.int("session_uid")?))
    })()
    .map_err(error)?;
    if crate::render_executor::enabled() {
        ctx.state.inputs.volume_loaded(uid, anchor);
        ctx.state.inputs.refresh(ctx.engine)?;
    }
    Ok(())
}

pub(super) fn last(
    engine: &BlenderEngine,
    seq: &Sequence,
    base: &str,
    surfaces: BTreeMap<Layer, Surface>,
    materials: &BTreeMap<Layer, String>,
) -> Result<Vec<String>, CommandError> {
    let mut mode =
        crate::handlers::asset::ObjectModeGuard::enter(engine, Some(base)).map_err(error)?;
    let _handles = Handles::acquire().map_err(error)?;
    let mut materials = Materials::resolve(seq, materials).map_err(error)?;
    let mut names = vec![];
    for (layer, surface) in surfaces {
        let name = if layer == Layer::Liquid {
            base.to_owned()
        } else {
            format!("{base}.{}", layer.name())
        };
        let mixed = layer == Layer::Liquid && seq.mixed;
        let foam = layer == Layer::Liquid && seq.foam.is_some();
        let ob = upload(
            engine,
            &name,
            surface,
            seq.sample_time(seq.frame_end),
            mixed,
            foam,
            layer == Layer::Liquid && !seq.legacy_foam(),
        )
        .map_err(error)?;
        materials.bind(ob, layer, Some(ob)).map_err(error)?;
        names.push(name);
    }
    mode.restore().map_err(error)?;
    Ok(names)
}

pub(super) fn visibility(object: R, first: u32, after: u32) -> Result<(), String> {
    for property in ["hide_render", "hide_viewport"] {
        for (frame, hidden) in [
            (first as i64 - 1, true),
            (first as i64, false),
            (after as i64, true),
        ] {
            object.set_bool(property, hidden)?;
            rna::keyframe_insert(object.0, property, -1, Some(frame as f64))
                .map_err(|e| e.message)?;
        }
    }
    Ok(())
}

/// A keyed import's owner is a collection label. A render-time external
/// proxy instead needs a transient binding before its mesh is meaningful.
pub(crate) fn external_path(ob: R) -> Result<Option<String>, String> {
    let prop = |key: &str| {
        let value = rna::idprop_get(ob.0, key).ok()?;
        (value.tag == rna::STRING)
            .then(|| value.text().into_owned())
            .filter(|s| !s.is_empty())
    };
    // OWNER is provenance, not a cache path. Keyed objects can be moved,
    // renamed or linked without their original collection. Only explicit
    // path properties opt into external playback, even on an owned mesh.
    Ok([
        "baku_fluid_sequence_dir",
        "baku_fluid_path",
        "baku_fluid_bfluid_dir",
        "baku_fluid_dir",
        "baku_fluid_sequence_path",
    ]
    .into_iter()
    .find_map(prop))
}

fn owned(id: R, base: &str) -> bool {
    rna::idprop_get(id.0, OWNER).is_ok_and(|v| v.tag == rna::STRING && v.text() == base)
}

/// Only replace our own unshared collection in this scene. An object added
/// by the caller, or now linked elsewhere as well, is not disposable.
fn replaceable(group: R, base: &str, children: R) -> Result<bool, String> {
    if !owned(group, base)
        || children.named(base)?.is_none()
        || group.int("users")? != 1
        || group.ptr("children")?.len()? != 0
    {
        return Ok(false);
    }
    for ob in group.ptr("objects")?.items()? {
        if !owned(ob, base)
            || ob.int("users")? != 1
            || ob.string("type")? != "MESH"
            || ob.string("mode")? != "OBJECT"
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn remove_mesh(ob: R) -> Result<(), String> {
    let data = R::data()?;
    let mesh = ob.ptr("data")?;
    let action = ob
        .opt("animation_data")?
        .map(|anim| anim.opt("action"))
        .transpose()?
        .flatten();
    data.ptr("objects")?
        .exec("remove", &[Arg::Ptr(ob), Arg::Bool(true)])?;
    for (kind, item) in [("meshes", Some(mesh)), ("actions", action)] {
        if let Some(id) = item
            && id.int("users")? == 0
        {
            data.ptr(kind)?.exec("remove", &[Arg::Ptr(id)])?;
        }
    }
    Ok(())
}

fn remove_track(group: R) -> Result<(), String> {
    let data = R::data()?;
    for ob in group.ptr("objects")?.items()? {
        remove_mesh(ob)?;
    }
    data.ptr("collections")?
        .exec("remove", &[Arg::Ptr(group), Arg::Bool(true)])
}

pub(super) struct Track<'a> {
    base: &'a str,
    group: R,
    previous: Option<R>,
    staged: Vec<(R, String)>,
}

impl Track<'_> {
    /// A single-object seek must never discard the rest of a keyed take.
    pub(super) fn require_single(&self) -> Result<(), String> {
        if let Some(group) = self.previous {
            let objects = group.ptr("objects")?;
            if objects.len()? != 1 || objects.named(self.base)?.is_none() {
                return Err(format!("choose a separate seek object for '{}'", self.base));
            }
        }
        Ok(())
    }

    /// Use Blender's actual temporary name for uploads. A previous object may
    /// donate its look only when it belongs to the collection being replaced.
    pub(super) fn mesh(&mut self, name: String) -> Result<(R, Option<R>), String> {
        let data = R::data()?;
        let objects = data.ptr("objects")?;
        let prior = match self.previous {
            Some(group) => group.ptr("objects")?.named(&name)?,
            None => None,
        };
        if prior.is_none() && objects.named(&name)?.is_some() {
            return Err(format!(
                "object '{name}' is in use; choose a new output_object"
            ));
        }
        let mesh = data.ptr("meshes")?.make("new", &[Arg::Str(&name)])?;
        // Blender's numeric suffix for an occupied frame name can itself be
        // the name of a future sample when a retake extends the range.
        let temp = if prior.is_some() {
            "BA Fluid Staging"
        } else {
            &name
        };
        let ob = objects.make("new", &[Arg::Str(temp), Arg::Ptr(mesh)])?;
        self.group.ptr("objects")?.exec("link", &[Arg::Ptr(ob)])?;
        ob.custom(OWNER, Arg::Str(self.base))?;
        self.staged.push((ob, name));
        Ok((ob, prior))
    }
}

pub(super) fn check_limits(base: &str, end: u32) -> Result<(), CommandError> {
    if end > 1_048_574 || base.len() > 228 {
        return Err(validation(
            "Sequence exceeds Blender frame or name limits",
            "Use frames up to 1048574 and an output_object up to 228 bytes.",
        ));
    }
    Ok(())
}

/// Build unlinked, then swap the completed track into the scene. Missing or
/// damaged frames cannot leave partially visible animation or erase a retake.
pub(super) fn stage(
    engine: &BlenderEngine,
    base: &str,
    end: u32,
    build: impl FnOnce(&mut Track<'_>) -> Result<(), String>,
) -> Result<Vec<String>, CommandError> {
    check_limits(base, end)?;
    let _handles = Handles::acquire().map_err(error)?;
    let scene = R::context().and_then(|c| c.ptr("scene")).map_err(error)?;
    let children = scene
        .ptr("collection")
        .and_then(|root| root.ptr("children"))
        .map_err(error)?;
    let data = R::data().map_err(error)?;
    let collections = data.ptr("collections").map_err(error)?;
    let previous = collections.named(base).map_err(error)?;
    if let Some(group) = previous
        && !replaceable(group, base, children).map_err(error)?
    {
        return Err(error(format!(
            "collection '{base}' is in use; choose a new output_object"
        )));
    }
    let mut mode = crate::handlers::asset::ObjectModeGuard::enter(engine, None).map_err(error)?;
    let group = collections.make("new", &[Arg::Str(base)]).map_err(error)?;
    let mut track = Track {
        base,
        group,
        previous,
        staged: Vec::new(),
    };
    let built = (|| {
        group.custom(OWNER, Arg::Str(base))?;
        build(&mut track)?;
        if crate::handlers::jobs::is_cancelled() {
            return Err("cancelled".to_string());
        }
        children.exec("link", &[Arg::Ptr(group)])
    })();
    if let Err(message) = built {
        remove_track(group).map_err(error)?;
        return Err(if crate::handlers::jobs::is_cancelled() {
            fluid_error(ba_fluid_gpu::FluidError::Cancelled)
        } else {
            error(message)
        });
    }
    if let Some(old) = previous {
        remove_track(old).map_err(error)?;
        group.set_str("name", base).map_err(error)?;
        for (ob, name) in &track.staged {
            ob.set_str("name", name).map_err(error)?;
        }
    }
    scene
        .frame_set(
            scene.int("frame_current").map_err(error)?,
            scene.num("frame_subframe").map_err(error)?,
        )
        .map_err(error)?;
    mode.restore().map_err(error)?;
    Ok(track.staged.into_iter().map(|(_, name)| name).collect())
}

pub(super) fn keyed(
    engine: &BlenderEngine,
    dir: &Path,
    seq: &Sequence,
    base: &str,
    materials: &BTreeMap<Layer, String>,
) -> Result<Vec<String>, CommandError> {
    stage(engine, base, seq.frame_end, |staged| {
        let mut materials = Materials::resolve(seq, materials)?;
        let mut tracks: Vec<_> = seq
            .layers
            .iter()
            .map(|(&layer, track)| (layer, track))
            .collect();
        if seq.embedded_spray() {
            tracks.push((Layer::Spray, &seq.layers[&Layer::Liquid]));
        }
        for (layer, track) in tracks {
            if layer == Layer::Vdb {
                continue;
            }
            for sample in track {
                if crate::handlers::jobs::is_cancelled() {
                    return Err("cancelled".to_string());
                }
                let surface = seq
                    .load(dir, layer, sample.frame)
                    .map_err(|e| e.to_string())?;
                if surface.mesh.positions.is_empty() {
                    continue;
                }
                let name = format!("{base}.{}.{:04}", layer.name(), sample.frame);
                let (ob, prior) = staged.mesh(name)?;
                let mixed = layer == Layer::Liquid && seq.mixed;
                let foam = layer == Layer::Liquid && seq.foam.is_some();
                upload(
                    engine,
                    &ob.string("name")?,
                    surface,
                    seq.sample_time(sample.frame),
                    mixed,
                    foam,
                    layer == Layer::Liquid && !seq.legacy_foam(),
                )?;
                materials.bind(ob, layer, prior)?;
                let after = sample
                    .frame
                    .saturating_add(seq.output.stride)
                    .min(seq.frame_end + 1);
                visibility(ob, sample.frame, after)?;
            }
        }
        Ok(())
    })
}

pub(crate) fn bounds(positions: &[[f32; 3]]) -> Option<[[f32; 3]; 2]> {
    let mut lo = *positions.first()?;
    let mut hi = lo;
    for p in positions {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    Some([lo, hi])
}

pub(super) fn load(
    ctx: &crate::CommandContext<'_>,
    map: &Map<String, Value>,
    dir: &Path,
    import: bool,
) -> Result<Value, CommandError> {
    if dir
        .join(super::RAIN_MANIFEST)
        .try_exists()
        .map_err(|e| fluid_error(e.into()))?
    {
        return super::rain::load(ctx, map, dir, import);
    }
    let engine = ctx.engine;
    let started = Instant::now();
    let mut seq = Sequence::open(dir).map_err(fluid_error)?;
    if let Some(enabled) = option(map, "auto_material")? {
        seq.auto_material = Some(enabled);
    }
    if let Some(name) = option::<String>(map, "preset")? {
        seq.optics = None;
        seq.look = Some(name);
    }
    if let Some(fields) = get(map, "optics") {
        let look = material::resolved_look(&seq).map_err(error)?;
        seq.optics = Some(
            ba_fluid_gpu::LiquidRecipe::patch_optics(&look, fields.clone()).map_err(fluid_error)?,
        );
    }
    let materials = option(map, "materials")?.unwrap_or_default();
    if import {
        if seq.layers.keys().all(|&layer| layer == Layer::Vdb) {
            return Err(validation(
                "Sequence has no mesh layers",
                "Open a liquid, thin_film or shallow_water sequence.",
            ));
        }
        let base = output_name(map, "output_object")?;
        let names = keyed(engine, dir, &seq, &base, &materials)?;
        return Ok(json!({
            "collection": base, "uploads": names.len(), "layers": seq.summary(),
            "frame_start": seq.frame_start, "frame_end": seq.frame_end, "stride": seq.output.stride,
            "elapsed_ms": round_ms(started.elapsed().as_secs_f64()*1000.0),
        }));
    }
    let frame = count(get(map, "frame").unwrap_or(&Value::Null), "frame")?;
    let layer = option(map, "layer")?.unwrap_or(Layer::Liquid);
    if get(map, "object").is_none() {
        return Err(validation(
            "Missing target object",
            format!("Pass object: \"{DEFAULT_OUTPUT_OBJECT}\" or a mesh name."),
        ));
    }
    let object = output_name(map, "object")?;
    let surface = seq.load(dir, layer, frame).map_err(fluid_error)?;
    let vertices = surface.mesh.vertex_count();
    let triangles = surface.mesh.triangle_count();
    let bounds = bounds(&surface.mesh.positions);
    let decoded = started.elapsed();
    let mut mode =
        crate::handlers::asset::ObjectModeGuard::enter(engine, Some(&object)).map_err(error)?;
    let _handles = Handles::acquire().map_err(error)?;
    let mut materials = Materials::resolve(&seq, &materials).map_err(error)?;
    let mixed = layer == Layer::Liquid && seq.mixed;
    let foam = layer == Layer::Liquid && seq.foam.is_some();
    let ob = upload(
        engine,
        &object,
        surface,
        seq.sample_time(frame),
        mixed,
        foam,
        layer == Layer::Liquid && !seq.legacy_foam(),
    )
    .map_err(error)?;
    materials.bind(ob, layer, Some(ob)).map_err(error)?;
    mode.restore().map_err(error)?;
    let elapsed = started.elapsed();
    Ok(json!({
        "object":object, "frame":frame, "layer":layer, "vertices":vertices, "triangles":triangles,
        "attributes": seq.attributes(layer), "bounds":bounds, "uploads":1,
        "decode_ms":round_ms(decoded.as_secs_f64()*1000.0),
        "upload_ms":round_ms((elapsed-decoded).as_secs_f64()*1000.0),
        "elapsed_ms":round_ms(elapsed.as_secs_f64()*1000.0),
    }))
}
