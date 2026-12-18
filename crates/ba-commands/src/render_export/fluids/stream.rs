//! A frame-local fast path for keyed .bfluid inputs. Only the validated disk
//! payload and a private, single-user proxy can opt in. A scene never supplies
//! a native device handle. Any other surface takes the existing RNA binding.
use super::*;
use crate::external::{self, Surface as Geometry};
use ba_fluid_gpu::{gpu_context::GpuContext, interop};

#[cfg(feature = "test-hooks")]
pub(super) static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn eligible(name: &str) -> Result<bool, String> {
    let _scope = Handles::acquire()?;
    let scene = R::context()?.ptr("scene")?;
    let render = scene.ptr("render")?;
    if render.string("engine")? != "CYCLES"
        || scene.ptr("cycles")?.string("device")? != "GPU"
        || render.boolean("use_motion_blur")?
        || render.boolean("use_multiview")?
        || render.boolean("use_freestyle")?
        || scene.opt("compositing_node_group")?.is_some()
        || scene
            .opt("sequence_editor")?
            .map(|v| v.ptr("strips")?.len())
            .transpose()?
            .unwrap_or(0)
            != 0
        || scene.ptr("view_layers")?.len()? != 1
    {
        return Ok(false);
    }
    let Some(ob) = scene.ptr("objects")?.named(name)? else {
        return Ok(false);
    };
    let mesh = ob.ptr("data")?;
    if ob.string("type")? != "MESH"
        || ob.string("mode")? != "OBJECT"
        || ob.matrix("matrix_world")? != glam::Mat4::IDENTITY
        || ob.opt("parent")?.is_some()
        || ob.ptr("modifiers")?.len()? != 0
        || ob.ptr("constraints")?.len()? != 0
        || ob.opt("animation_data")?.is_some()
        || ob.boolean("hide_render")?
        || ob.string("instance_type")? != "NONE"
        || mesh.int("users")? != 1
        || mesh.opt("shape_keys")?.is_some()
        || mesh.opt("animation_data")?.is_some()
        || ob.ptr("material_slots")?.len()? > 1
    {
        return Ok(false);
    }
    // CPU displacement, light sampling and custom attributes require real
    // host geometry; do not substitute bounds under arbitrary shader graphs.
    if let Some(mat) = ob.opt("active_material")? {
        if mat.opt("animation_data")?.is_some() {
            return Ok(false);
        }
        if let Some(tree) = mat.opt("node_tree")? {
            if tree.opt("animation_data")?.is_some() {
                return Ok(false);
            }
            for node in tree.ptr("nodes")?.items()? {
                match node.string("type")?.as_str() {
                    "OUTPUT_MATERIAL" | "BSDF_DIFFUSE" | "BSDF_GLASS" => {}
                    "BSDF_PRINCIPLED"
                        if node
                            .ptr("inputs")?
                            .named("Emission Strength")?
                            .is_some_and(|s| s.num("default_value") == Ok(0.)) => {}
                    _ => return Ok(false),
                }
            }
        }
    }
    Ok(true)
}

impl Local {
    pub(super) fn try_render<T>(
        &self,
        engine: &BlenderEngine,
        frame: i32,
        draw: &mut impl FnMut() -> Result<T, ba_protocol::CommandError>,
    ) -> Result<Option<T>, ba_protocol::CommandError> {
        let [(source, location, Some(seq))] = self.tracks.as_slice() else {
            return Ok(None);
        };
        if source.layer != Layer::Liquid
            || !engine.gpu_enabled()
            || !matches!(
                crate::handlers::render::last_cycles_device().as_deref(),
                Some("METAL" | "OPTIX")
            )
            || !eligible(&source.name).unwrap_or(false)
        {
            return Ok(None);
        }
        let Some(ctx) = self.gpu.get_or_init(|| GpuContext::for_interop().ok()) else {
            return Ok(None);
        };
        let frame = source.sample_frame(frame).map_err(super::playback_error)?;
        let proxy = Proxy::indexed(seq, &location.dir, source.layer, frame)
            .map_err(super::playback_error)?;
        let mesh = &proxy.surface.mesh;
        let Some([lo, hi]) = playback::bounds(&mesh.positions) else {
            return Ok(None);
        };
        let Some(buffer) = interop::cached_mesh(ctx, mesh) else {
            return Ok(None);
        };
        let geometry = Geometry {
            object: &source.name,
            count: mesh.vertex_count() as u32,
            triangles: mesh.triangle_count() as u32,
            bounds: [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]],
        };
        let mut result = None;
        // SAFETY: the cache reader has authenticated the sample, validated
        // every index and finite column. The RNA gate enforces the restricted
        // proxy contract. The render writes only the private staging result.
        let used = unsafe {
            external::with_surface(engine, geometry, buffer, || {
                result = Some(draw());
                Ok(())
            })
        }
        .map_err(super::playback_error)?;
        let value = result.transpose()?;
        if used.is_some() {
            #[cfg(feature = "test-hooks")]
            COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if std::env::var_os("BAKU_INTEROP_PROFILE").is_some() {
                eprintln!(
                    "[baku] streamed .bfluid sample {frame}: {} triangles",
                    mesh.triangle_count()
                );
            }
            Ok(value)
        } else {
            Ok(None)
        }
    }
}
