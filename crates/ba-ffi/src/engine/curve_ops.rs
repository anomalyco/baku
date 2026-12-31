//! Hair Curves (`CV`) data-blocks for engine-backed scenes.

use super::{BA_OBJ_CURVES, EngineCtx, object_kind_code, shim_err};
use crate::objects::StrandGeometry;
use crate::{Result, invalid};
use ba_core::dom::{Handle, Kind, NativeEngine};

fn dom<T>(result: ba_core::dom::Result<T>) -> Result<T> {
    result.map_err(shim_err)
}

/// The Cycles default UV map is the first per-strand pair; this is the name
/// Blender itself gives a strand's attachment UV.
pub(crate) const SURFACE_UV: &str = "surface_uv_coordinate";

pub(crate) fn write_geometry(
    engine: &mut NativeEngine,
    curves: Handle,
    data: &StrandGeometry<'_>,
) -> Result {
    let sizes = data
        .offsets
        .windows(2)
        .map(|w| i32::try_from(w[1] - w[0]).map_err(|_| invalid("strand point count")))
        .collect::<Result<Vec<_>>>()?;
    dom(engine.curves_add(curves, &sizes))?;
    write_points(engine, curves, data.positions, Some(data.radii))?;
    if let Some(uv) = data.surface_uv {
        dom(engine.curves_attribute_set_floats(curves, SURFACE_UV, "CURVE", 2, uv.as_flattened()))?;
    }
    Ok(())
}

pub(crate) fn write_points(
    engine: &mut NativeEngine,
    curves: Handle,
    positions: &[[f32; 3]],
    radii: Option<&[f32]>,
) -> Result {
    let positions = positions.as_flattened();
    dom(engine.curves_attribute_set_floats(curves, "position", "POINT", 3, positions))?;
    if let Some(radii) = radii {
        dom(engine.curves_attribute_set_floats(curves, "radius", "POINT", 1, radii))?;
    }
    Ok(())
}

pub(crate) fn make_object(
    engine: &mut NativeEngine,
    name: &str,
    data: &StrandGeometry<'_>,
    material: Option<Handle>,
) -> Result<Handle> {
    let mut inner: Option<Result<Handle>> = None;
    let deferred = engine.defer_evaluation(|engine| {
        let res = (|| {
            let curves = dom(engine.create(Kind::Curves, name))?;
            write_geometry(engine, curves, data)?;
            if let Some(material) = material {
                dom(engine.append_material(curves, material))?;
            }
            dom(engine.create_object(name, Some(curves)))
        })();
        inner = Some(res);
        Ok(())
    });
    let object = inner.unwrap_or_else(|| Err(invalid("failed to create curves object")))?;
    dom(deferred)?;
    Ok(object)
}

pub(crate) type CurvesData = (Handle, Handle, Vec<[f32; 3]>, Vec<u32>);

pub(crate) fn read(ctx: &EngineCtx<'_>, id: u32) -> Result<CurvesData> {
    let object = ctx.resolve_object(id)?;
    let curves = resolve(ctx, id)?;
    let point_count = dom(ctx.engine.curves_point_count(curves))?;
    let curve_count = dom(ctx.engine.curves_curve_count(curves))?;
    if curve_count == 0 || point_count < 2 {
        return Err(invalid("curves object has no strands"));
    }
    let flat = dom(ctx.engine.curves_attribute_get_floats(curves, "position", 3))?;
    if flat.len() != point_count * 3 {
        return Err(invalid("curves position attribute length mismatch"));
    }
    let positions: Vec<[f32; 3]> = flat
        .as_chunks::<3>()
        .0
        .to_vec();
    let cv = dom(ctx.engine.value(curves))?;
    let off_bytes = cv
        .data("geometry.curve_offsets")
        .ok_or_else(|| invalid("curves object is missing curve_offsets"))?;
    let need = (curve_count + 1) * 4;
    if off_bytes.len() < need {
        return Err(invalid("curves curve_offsets is truncated"));
    }
    let endian = ctx.engine.document().header().endian;
    let mut offsets = Vec::with_capacity(curve_count + 1);
    for chunk in off_bytes[..need].as_chunks::<4>().0 {
        let v = match endian {
            ba_data_abi::blend::Endian::Little => i32::from_le_bytes(*chunk),
            ba_data_abi::blend::Endian::Big => i32::from_be_bytes(*chunk),
        };
        let u = u32::try_from(v).map_err(|_| invalid("negative curve offset"))?;
        offsets.push(u);
    }
    if offsets[0] != 0
        || *offsets.last().unwrap() as usize != point_count
        || offsets.windows(2).any(|w| w[1] < w[0] || w[1] - w[0] < 2)
    {
        return Err(invalid("invalid curve_offsets (each strand needs at least 2 points)"));
    }
    Ok((object, curves, positions, offsets))
}

fn resolve(ctx: &EngineCtx<'_>, id: u32) -> Result<Handle> {
    let object = ctx.resolve_object(id)?;
    if object_kind_code(ctx.engine, object) != BA_OBJ_CURVES {
        return Err(invalid(&format!("object {id} is not a curves object")));
    }
    dom(ctx.engine.ptr(object, "data"))?
        .ok_or_else(|| invalid(&format!("object {id} has no curves data")))
}

pub(crate) fn add(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    material: u32,
    data: &StrandGeometry<'_>,
) -> Result<u32> {
    let material = ctx.resolve_material(material)?;
    for object in ctx.engine.items(Kind::Object) {
        ctx.intern_object(object);
    }
    let object = make_object(ctx.engine, name, data, Some(material))?;
    ctx.mark_edited();
    Ok(ctx.intern_object(object))
}

pub(crate) fn update(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    positions: &[[f32; 3]],
    radii: Option<&[f32]>,
) -> Result {
    let curves = resolve(ctx, id)?;
    if dom(ctx.engine.curves_point_count(curves))? != positions.len() {
        return Err(invalid("curves update must keep the point count"));
    }
    let mut inner: Option<Result> = None;
    let deferred = ctx.engine.defer_evaluation(|engine| {
        inner = Some(write_points(engine, curves, positions, radii));
        Ok(())
    });
    inner.unwrap_or(Ok(()))?;
    dom(deferred)?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_attribute(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    per_strand: bool,
    components: usize,
    values: &[f32],
) -> Result {
    let curves = resolve(ctx, id)?;
    let domain = if per_strand { "CURVE" } else { "POINT" };
    dom(ctx
        .engine
        .curves_attribute_set_floats(curves, name, domain, components, values))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_shape(ctx: &mut EngineCtx<'_>, shape: u32, subdivisions: u32) -> Result {
    let scene = dom(ctx.engine.active_scene())?;
    dom(ctx.engine.idprop_set(
        scene,
        "cycles_curves",
        serde_json::json!({ "shape": shape, "subdivisions": subdivisions }),
    ))?;
    ctx.mark_edited();
    Ok(())
}
/// The snapshot writer has no Curves type: swap each strand proxy it wrote for
/// the data-block it stands for.
pub(crate) fn restore_curves(
    bytes: &[u8],
    doc: &crate::Document,
    snapshot: &ba_data_abi::blend::writer::Scene,
) -> Result<Vec<u8>> {
    let mut engine = dom(NativeEngine::from_bytes(bytes))?;
    for (&id, strands) in &doc.film.objects.curves {
        if doc.film.hidden.contains(&id) {
            continue;
        }
        let name = &doc.scene.meshes[id as usize].name;
        let mesh = snapshot
            .meshes
            .iter()
            .find(|mesh| &mesh.name == name)
            .ok_or_else(|| invalid("strand proxy is missing from the snapshot"))?;
        let material = mesh
            .geometry
            .material_indices
            .first()
            .and_then(|&index| snapshot.materials.get(usize::try_from(index).ok()?))
            .map(|material| dom(engine.find(Kind::Material, &material.name)))
            .transpose()?;
        let points = strands
            .frames
            .get((doc.film.frame as usize).min(strands.frames.len().saturating_sub(1)))
            .unwrap_or(&strands.rest);
        super::overlay::remove_object_and_orphan_mesh(&mut engine, name)?;
        let data = StrandGeometry::new(points, &strands.radii, &strands.offsets, None)?;
        let object = make_object(&mut engine, name, &data, material)?;
        let curves = dom(engine.ptr(object, "data"))?
            .ok_or_else(|| invalid("curves object has no data"))?;
        for (attribute, (per_strand, width, values)) in &strands.attributes {
            let domain = if *per_strand { "CURVE" } else { "POINT" };
            dom(engine.curves_attribute_set_floats(
                curves,
                attribute,
                domain,
                usize::from(*width),
                values,
            ))?;
        }
        let t = &mesh.transform;
        for (property, value) in [
            ("location", t.location),
            ("rotation_euler", t.rotation),
            ("scale", t.scale),
        ] {
            dom(engine.set_json(object, property, serde_json::json!(value)))?;
        }
    }
    Ok(engine.exact_save().to_vec())
}
