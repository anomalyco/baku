//! Keep an explicitly persisted, single-layer take as a proxy while editing.
//! Public .blend saves stage its ordinary visibility-keyed objects for the
//! duration of the write. Internal renderer/checkpoint snapshots keep the
//! proxy and its authenticated cache binding.
use super::*;

const CACHE: &str = "baku_fluid_sequence_dir";
const LIVE: &str = "baku_keyed_liquid";

pub(crate) fn managed(ob: R) -> bool {
    rna::idprop_get(ob.0, LIVE).is_ok_and(|tag| {
        // A second RNA call can reuse the returned string storage.
        let name = tag.text().into_owned();
        tag.tag == rna::STRING && owned(ob, &name)
    })
}

fn tracks() -> Result<Vec<(R, R, String)>, String> {
    let scene = R::context()?.ptr("scene")?;
    let mut result = Vec::new();
    for group in scene.ptr("collection")?.ptr("children")?.items()? {
        let Ok(tag) = rna::idprop_get(group.0, LIVE) else {
            continue;
        };
        if tag.tag != rna::STRING {
            continue;
        }
        let base = tag.text().into_owned();
        if !owned(group, &base) {
            continue;
        }
        for ob in group.ptr("objects")?.items()? {
            if owned(ob, &base)
                && managed(ob)
                && let Ok(path) = rna::idprop_get(ob.0, CACHE)
                && path.tag == rna::STRING
            {
                result.push((group, ob, path.text().into_owned()));
            }
        }
    }
    Ok(result)
}

pub(crate) fn active() -> Result<bool, String> {
    let _handles = Handles::acquire()?;
    Ok(!tracks()?.is_empty())
}

/// A scratch bake has no persistent reader. Complex materials need per-frame
/// attributes in Main, and multilayer takes need independent visibility tracks.
pub(in crate::handlers::fluid_gpu) fn publish(
    engine: &BlenderEngine,
    cache: Option<&Path>,
    seq: &Sequence,
    base: &str,
    materials: &BTreeMap<Layer, String>,
) -> Result<Option<Vec<String>>, CommandError> {
    let Some(dir) = cache else { return Ok(None) };
    if !cfg!(any(target_os = "macos", target_os = "linux"))
        || (!engine.gpu_enabled() && !crate::render_executor::enabled())
        || seq.layers.len() != 1
        || seq
            .layers
            .get(&Layer::Liquid)
            .is_none_or(|track| track.len() < 2)
        || seq.embedded_spray()
        || seq.auto_material != Some(false)
        || !materials.is_empty()
        || seq.output.no_mesh
        || seq.mixed
        || seq.foam.is_some()
    {
        return Ok(None);
    }
    let Some(path) = dir.to_str().filter(|_| dir.is_absolute()) else {
        return Ok(None);
    };
    let _handles = Handles::acquire().map_err(error)?;
    let data = R::data().map_err(error)?;
    if data
        .ptr("objects")
        .and_then(|objects| objects.named(base))
        .map_err(error)?
        .is_some()
        || data
            .ptr("collections")
            .and_then(|groups| groups.named(base))
            .map_err(error)?
            .is_some()
    {
        return Ok(None);
    }
    stage(engine, base, seq.frame_end, |track| {
        track.group.custom(LIVE, Arg::Str(base))?;
        let (ob, _) = track.mesh(base.to_owned())?;
        ob.custom(LIVE, Arg::Str(base))?;
        ob.custom(CACHE, Arg::Str(path))?;
        Ok(())
    })
    .map(Some)
}

#[derive(Default)]
struct Portable {
    objects: Vec<R>,
    paths: Vec<(R, String)>,
}

impl Portable {
    fn stage(
        &mut self,
        engine: &BlenderEngine,
        group: R,
        proxy: R,
        path: String,
    ) -> Result<(), String> {
        let root = Path::new(&path);
        let seq = Sequence::open(root).map_err(|e| e.to_string())?;
        let name = proxy.string("name")?;
        let samples = seq
            .layers
            .get(&Layer::Liquid)
            .ok_or("missing liquid track")?;
        // Preserve user transforms, modifiers and material slots on the
        // exported objects; never key the live object's animation action.
        let data = R::data()?;
        for sample in samples {
            if crate::handlers::jobs::is_cancelled() {
                return Err("cancelled".into());
            }
            let surface = seq
                .load(root, Layer::Liquid, sample.frame)
                .map_err(|e| e.to_string())?;
            if surface.mesh.is_empty() {
                continue;
            }
            let label = format!("{name}.liquid.{:04}", sample.frame);
            let ob = proxy.make("copy", &[])?;
            self.objects.push(ob);
            let mesh = proxy.ptr("data")?.make("copy", &[])?;
            if let Err(e) = ob.set_ptr("data", Some(mesh)) {
                data.ptr("meshes")?.exec("remove", &[Arg::Ptr(mesh)])?;
                return Err(e);
            }
            ob.set_str("name", &label)?;
            if let Some(anim) = ob.opt("animation_data")?
                && let Some(action) = anim.opt("action")?
            {
                anim.set_ptr("action", Some(action.make("copy", &[])?))?;
            }
            group.ptr("objects")?.exec("link", &[Arg::Ptr(ob)])?;
            for key in [CACHE, LIVE] {
                rna::idprop_remove(ob.0, key).map_err(|e| e.message)?;
            }
            upload(
                engine,
                &ob.string("name")?,
                surface,
                seq.sample_time(sample.frame),
                false,
                false,
                !seq.legacy_foam(),
            )?;
            visibility(
                ob,
                sample.frame,
                sample
                    .frame
                    .saturating_add(seq.output.stride)
                    .min(seq.frame_end + 1),
            )?;
        }
        rna::idprop_remove(proxy.0, CACHE).map_err(|e| e.message)?;
        self.paths.push((proxy, path));
        Ok(())
    }

    fn restore(&mut self) -> Result<(), String> {
        let mut first = None;
        for (proxy, path) in self.paths.drain(..) {
            if let Err(e) = proxy.custom(CACHE, Arg::Str(&path)) {
                first.get_or_insert(e);
            }
        }
        for ob in self.objects.drain(..).rev() {
            if let Err(e) = remove_mesh(ob) {
                first.get_or_insert(e);
            }
        }
        first.map_or(Ok(()), Err)
    }
}
impl Drop for Portable {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

pub(crate) fn save<T>(
    engine: &BlenderEngine,
    write: impl FnOnce() -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let _handles = Handles::acquire().map_err(error)?;
    let mut portable = Portable::default();
    for (group, proxy, path) in tracks().map_err(error)? {
        portable.stage(engine, group, proxy, path).map_err(error)?;
    }
    let result = write();
    portable.restore().map_err(error)?;
    result
}
