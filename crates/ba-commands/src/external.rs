//! One-shot hand-off for external GPU solver renders. No external handle can be
//! constructed by opening a .blend or invoking a command.
pub use ba_fluid_gpu::interop::Export;
use ba_core::dom::{NativeEngine, ShimError};

pub struct Surface<'a> {
    pub object: &'a str,
    pub count: u32,
    /// Zero selects sphere points.
    pub triangles: u32,
    /// Conservative world bounds, including the full radius of every point.
    pub bounds: [f32; 6],
}

/// Returns `None` when the regular datablock path must render the frame.
///
/// The standalone `ba-cycles-worker` external lease path is not yet wired into
/// [`NativeEngine::render_cycles`], so after validating the proxy bounds this
/// returns `Ok(None)` so the caller falls back (or refuses explicitly) without
/// consuming the handle.
///
/// # Safety
/// Requires an isolated synchronous offline render with a single local proxy
/// at identity, no instancing, modifiers, motion, shader attributes, emission,
/// displacement, or CPU geometry consumers. The producer must guarantee finite,
/// bounded coordinates, valid local indices and the V1 packed layout. `render`
/// must not recurse, change the document or retain the result in Cycles.
pub unsafe fn with_surface<T>(
    engine: &mut NativeEngine,
    surface: Surface<'_>,
    export: Export,
    _render: impl FnOnce(&mut NativeEngine) -> Result<T, ShimError>,
) -> Result<Option<T>, ShimError> {
    registered(engine, surface, export)
}

/// Render with an immutable solver texture in place of an existing named float
/// image. Returns `Ok(None)` when external image import is not wired so the
/// caller falls back to the regular datablock path.
pub fn with_image<T>(
    engine: &mut NativeEngine,
    name: &str,
    atlas: ba_fluid_gpu::interop::Atlas,
    _render: impl FnOnce(&mut NativeEngine) -> Result<T, ShimError>,
) -> Result<Option<T>, ShimError> {
    let [width, height] = atlas.size();
    let image = Surface {
        object: name,
        count: width,
        triangles: height,
        bounds: [0.0; 6],
    };
    registered(engine, image, atlas.into_export())
}

fn registered<T>(
    engine: &NativeEngine,
    surface: Surface<'_>,
    _export: Export,
) -> Result<Option<T>, ShimError> {
    if surface.object.contains('\0')
        || !engine.gpu_enabled()
        || surface.count < 2
        || !surface.bounds.iter().all(|x| x.is_finite())
        || (0..3).any(|i| surface.bounds[i] > surface.bounds[i + 3])
    {
        return Ok(None);
    }
    Ok(None)
}