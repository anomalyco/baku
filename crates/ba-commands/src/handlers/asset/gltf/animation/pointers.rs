//! KHR_animation_pointer tracks share the same timebase as TRS channels.
//! Sample through the scene so drivers and NLA evaluate with the source.
use super::{
    BlenderEngine, Channel, Clip, Doc, Object, Options, Path, R, Result, children, scene_bounds,
};
use crate::handlers::asset::gltf::{camera, material};
use blender_sys::rna;
use std::collections::HashSet;

enum Source {
    Custom(R, String),
    Color(R),
    Lens(R),
    Base(R),
}
struct Track {
    clip: String,
    path: String,
    start: i32,
    end: i32,
    source: Source,
    order: usize,
    samples: Vec<f32>,
}

fn timing(owner: R, options: &Options, scene: R) -> Result<Option<(String, i32, i32)>> {
    let Some(data) = owner.opt("animation_data")? else {
        return Ok(None);
    };
    if options.animation_mode == "SCENE" {
        let (start, end) = scene_bounds(scene);
        return Ok(Some((scene.string("name")?, start as i32, end as i32)));
    }
    if let Some(action) = data.opt("action")? {
        let bounds = action.array("frame_range")?;
        return Ok(Some((
            action.string("name")?,
            bounds[0] as i32,
            bounds[1] as i32,
        )));
    }
    for track in children(data, "nla_tracks") {
        if track.boolean("mute")? {
            continue;
        }
        if let Some(strip) = children(track, "strips").first() {
            return Ok(Some((
                track.string("name")?,
                strip.num("frame_start")? as i32,
                strip.num("frame_end")? as i32,
            )));
        }
    }
    Ok(None)
}

pub(super) fn gather(
    doc: &Doc,
    objects: &[Object],
    scene: R,
    engine: &BlenderEngine,
    options: &Options,
    fps: f32,
) -> Result<Vec<(String, usize, Channel)>> {
    let mut tracks = vec![];
    let mut add = |owner: R, source: Source, prefix: String, order: usize| -> Result<()> {
        let Some((clip, start, end)) = timing(owner, options, scene)? else {
            return Ok(());
        };
        if let Source::Custom(ob, _) = source {
            for (key, value) in doc
                .root
                .pointer(&format!("{prefix}/extras"))
                .and_then(|v| v.as_object())
                .into_iter()
                .flatten()
            {
                if value.is_number() {
                    let escaped = key.replace('~', "~0").replace('/', "~1");
                    tracks.push(Track {
                        clip: clip.clone(),
                        start,
                        end,
                        path: format!("{prefix}/extras/{escaped}"),
                        source: Source::Custom(ob, key.clone()),
                        order,
                        samples: vec![],
                    });
                }
            }
        } else {
            tracks.push(Track {
                clip,
                start,
                end,
                path: prefix,
                source,
                order,
                samples: vec![],
            });
        }
        Ok(())
    };
    let scene_mode = options.animation_mode == "SCENE";
    let actions = options.animation_mode == "ACTIONS";
    let custom = |ob| Source::Custom(ob, String::new());
    // The collection order of extras follows the add-on's object traversal.
    let mut ordered = objects.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|o| o.parent.is_none());
    for o in ordered {
        if !actions || o.joints.is_empty() {
            add(
                o.ob,
                custom(o.ob),
                format!("/nodes/{}", o.node),
                if actions { 0 } else { 6 },
            )?;
        }
        for j in o.joints.iter().rev() {
            let pose =
                o.ob.ptr("pose")?
                    .ptr("bones")?
                    .named(&j.name)?
                    .ok_or("missing bone")?;
            add(o.ob, custom(pose), format!("/nodes/{}", j.node), 2)?;
        }
        let n = &doc.root["nodes"][o.node];
        if let Some(id) = n["mesh"].as_u64() {
            let mesh = o.ob.ptr("data")?;
            add(mesh, custom(mesh), format!("/meshes/{id}"), 10)?;
        }
        if let Some(id) = n["camera"].as_u64() {
            let data = o.ob.ptr("data")?;
            add(
                data,
                Source::Lens(data),
                format!("/cameras/{id}/perspective/yfov"),
                5,
            )?;
            add(data, custom(data), format!("/cameras/{id}"), 9)?;
        }
        if let Some(id) = n["extensions"]["KHR_lights_punctual"]["light"].as_u64() {
            let data = o.ob.ptr("data")?;
            let path = format!("/extensions/KHR_lights_punctual/lights/{id}");
            add(data, Source::Color(data), format!("{path}/color"), 4)?;
            add(data, custom(data), path, 8)?;
        }
    }
    for (id, m) in doc.root["materials"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let Some(mat) = R::data()?
            .ptr("materials")?
            .named(m["name"].as_str().unwrap_or_default())?
        else {
            continue;
        };
        if let Some(tree) = mat.opt("node_tree")?
            && let Some(p) = material::surface_shaders(tree).0
        {
            add(
                tree,
                Source::Base(p),
                format!("/materials/{id}/pbrMetallicRoughness/baseColorFactor"),
                3,
            )?;
        }
        add(mat, custom(mat), format!("/materials/{id}"), 7)?;
    }
    let Some(first) = tracks.iter().map(|t| t.start).min() else {
        return Ok(vec![]);
    };
    let last = tracks.iter().map(|t| t.end).max().unwrap();
    let render = scene.ptr("render")?;
    let w = render.num("resolution_x")? * render.num("pixel_aspect_x")?;
    let h = render.num("resolution_y")? * render.num("pixel_aspect_y")?;
    for frame in first..=last {
        engine.scene_set_frame(frame).map_err(|e| e.message)?;
        for t in &mut tracks {
            if frame < t.start || frame > t.end {
                continue;
            }
            match &t.source {
                Source::Custom(ob, key) => {
                    let value = rna::idprop_get(ob.0, key).map_err(|e| e.message)?;
                    t.samples.push(value.num as f32);
                }
                Source::Lens(cam) => t.samples.push(camera::vertical_fov(
                    cam.num("angle")?,
                    w,
                    h,
                    &cam.string("sensor_fit")?,
                )),
                Source::Color(light) => t.samples.extend(light.array("color")?),
                Source::Base(p) => {
                    let inputs = p.ptr("inputs")?;
                    let mut rgba = inputs
                        .named("Base Color")?
                        .ok_or("no color socket")?
                        .array("default_value")?;
                    rgba[3] = inputs
                        .named("Alpha")?
                        .ok_or("no alpha socket")?
                        .num("default_value")?;
                    t.samples.extend(rgba);
                }
            }
        }
    }
    let mut pointers = vec![];
    for t in tracks {
        let width = match t.source {
            Source::Base(_) => 4,
            Source::Color(_) => 3,
            _ => 1,
        };
        if t.samples.is_empty() || super::is_constant(&t.samples, width) {
            continue;
        }
        let path = match width {
            3 => Path::Translation,
            4 => Path::Rotation,
            _ => Path::Weights,
        };
        let times = (t.start..=t.end)
            .map(|frame| (frame - first.min(0)) as f32 / fps)
            .collect();
        let channel = Channel {
            node: 0,
            path,
            times,
            values: t.samples,
            interpolation: "LINEAR",
            pointer: Some(t.path),
        };
        pointers.push((t.clip, t.order, channel));
    }
    if scene_mode {
        pointers.sort_by_key(|t| t.1);
    }
    Ok(pointers)
}

pub(super) fn merge(
    clips: &mut Vec<Clip>,
    pointers: Vec<(String, usize, Channel)>,
    options: &Options,
    scene: R,
) -> Result<()> {
    let scene_mode = options.animation_mode == "SCENE";
    let mut sorted: Vec<(String, Vec<(usize, Channel)>)> = vec![];
    let mut insert = |clip: String, order: usize, channel: Channel| {
        let idx = sorted
            .iter()
            .position(|(name, _)| *name == clip)
            .unwrap_or_else(|| {
                sorted.push((clip, vec![]));
                sorted.len() - 1
            });
        sorted[idx].1.push((order, channel));
    };
    for clip in std::mem::take(clips) {
        let name = if scene_mode {
            scene.string("name")?
        } else {
            clip.name
        };
        for channel in clip.channels {
            let order = if channel.path == Path::Weights { 3 } else { 1 };
            insert(name.clone(), order, channel);
        }
    }
    for (name, order, channel) in pointers {
        insert(name, order, channel);
    }
    for (name, mut channels) in sorted {
        channels.sort_by_key(|t| t.0);
        clips.push(Clip {
            name,
            channels: channels.into_iter().map(|t| t.1).collect(),
            seen: HashSet::new(),
        });
    }
    Ok(())
}
