//! Source properties not represented by the compact entity/light records.
//! Light linking runtime indices are evaluated data. Build the sets from
//! authored receiver/blocker collections rather than reading saved pointers.
use crate::blend_bridge::rigs::ObjectNames;
use ba_data_abi::blend::{Blend, Value};
use ba_data_abi::scene_graph::{Scene, wire};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(super) fn properties<'a>(id: Value<'a>, name: &str) -> Option<Value<'a>> {
    ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|field| id.follow(field))
        .find_map(|p| {
            p.list("data.group")
                .find(|p| p.int("type") == 6 && p.string("name") == name)
        })
}

pub(super) fn number(group: Option<Value<'_>>, name: &str) -> Option<f32> {
    let p = group?
        .list("data.group")
        .find(|p| p.string("name") == name)?;
    let v = match p.int("type") {
        1 | 10 => p.int("data.val") as f32,
        2 => p.float("data.val"),
        8 => {
            let bytes = [p.field("data.val")?.bytes(), p.field("data.val2")?.bytes()].concat();
            f64::from_bits(u64::from_le_bytes(bytes.try_into().ok()?)) as f32
        }
        _ => return None,
    };
    v.is_finite().then_some(v)
}

#[derive(Default)]
struct Sets {
    receiver: HashMap<u64, u8>,
    membership: HashMap<u64, u64>,
}

/// Why the light links of a file would not reach the renderer.
pub(crate) fn check_links(file: &Blend<'_>) -> Result<(), &'static str> {
    let objects: Vec<_> = file.ids("OB").collect();
    for field in ["receiver_collection", "blocker_collection"] {
        linking(&objects, field)?;
    }
    Ok(())
}

fn linking(objects: &[Value<'_>], field: &str) -> Result<Sets, &'static str> {
    let mut collections = BTreeMap::new();
    let mut emitters = Vec::new();
    for o in objects {
        if let Some(c) = o.follow("light_linking").and_then(|p| p.follow(field)) {
            let index = collections.len();
            let (id, _) = collections.entry(c.old()).or_insert((index, c));
            emitters.push((o.old(), *id));
        }
    }
    if collections.len() > 64 {
        return Err("more than 64 lights with links of their own");
    }
    let mut links = BTreeMap::<u64, (u64, u64)>::new();
    for (i, root) in collections.values() {
        let bit = 1u64 << i;
        let mut stack = vec![(*root, None, false)];
        let mut seen = HashSet::new();
        while let Some((c, inherited, visit)) = stack.pop() {
            if !visit {
                if !seen.insert((c.old(), inherited)) {
                    continue;
                }
                if c.ty() != "Collection" {
                    return Err("a light is linked to something other than a collection");
                }
                stack.push((c, inherited, true));
                let start = stack.len();
                for child in c.list("children") {
                    let state = inherited.unwrap_or(child.int("light_linking.link_state"));
                    let child = child.follow("collection").ok_or("a collection has an empty child")?;
                    stack.push((child, Some(state), false));
                }
                stack[start..].reverse();
                continue;
            }
            for item in c.list("gobject") {
                let state = inherited.unwrap_or(item.int("light_linking.link_state"));
                let old = item.ptr("ob");
                if old == 0 {
                    continue;
                }
                let pair = links.entry(old).or_default();
                if state == 0 {
                    pair.0 |= bit;
                    pair.1 &= !bit;
                } else {
                    pair.1 |= bit;
                    pair.0 &= !bit;
                }
            }
        }
    }
    let mut sets = Sets::default();
    let mut ids = HashMap::new();
    for (old, key) in links {
        let next = ids.len() + 1;
        let id = *ids.entry(key).or_insert(next);
        if id >= 64 {
            return Err("more than 63 groups of objects that differ in the lights linked to them");
        }
        sets.receiver.insert(old, id as u8);
    }
    for (old, i) in emitters {
        let (mut include, mut exclude) = (0u64, 0u64);
        for (&(yes, no), &id) in &ids {
            if yes & (1 << i) != 0 {
                include |= 1 << id;
            }
            if no & (1 << i) != 0 {
                exclude |= 1 << id;
            }
        }
        sets.membership.insert(
            old,
            (if include == 0 { u64::MAX } else { include }) & !exclude,
        );
    }
    Ok(sets)
}

pub(in crate::blend_bridge) struct LightCycles {
    pub cast_shadow: bool,
    pub mis: bool,
    pub portal: bool,
    pub caustics: bool,
    pub max_bounces: u32,
}

pub(in crate::blend_bridge) fn light_cycles(
    mode: i64,
    cycles: &dyn Fn(&str) -> Option<f32>,
) -> LightCycles {
    LightCycles {
        cast_shadow: mode & 1 != 0,
        mis: cycles("use_multiple_importance_sampling") != Some(0.),
        portal: cycles("is_portal") == Some(1.),
        caustics: cycles("is_caustics_light") == Some(1.),
        max_bounces: cycles("max_bounces")
            .filter(|v| v.is_finite() && (0.0..i32::MAX as f32).contains(v))
            .unwrap_or(1024.) as u32,
    }
}

pub(in crate::blend_bridge) fn caustic_settings(
    cycles: &dyn Fn(&str) -> Option<f32>,
) -> (bool, bool, bool) {
    (
        cycles("caustics_reflective") != Some(0.),
        cycles("caustics_refractive") != Some(0.),
        cycles("volume_biased") == Some(1.),
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::blend_bridge) struct AdaptiveProfile {
    pub use_adaptive_sampling: bool,
    pub adaptive_threshold: f32,
    pub adaptive_min_samples: i32,
    pub dither_intensity: f32,
}

pub(in crate::blend_bridge) fn adaptive_profile(
    cycles: &dyn Fn(&str) -> Option<f32>,
    dither: Option<f32>,
) -> AdaptiveProfile {
    AdaptiveProfile {
        use_adaptive_sampling: cycles("use_adaptive_sampling") != Some(0.),
        adaptive_threshold: cycles("adaptive_threshold")
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .unwrap_or(0.01),
        adaptive_min_samples: cycles("adaptive_min_samples")
            .filter(|v| v.is_finite() && (0.0..=i32::MAX as f32).contains(v))
            .unwrap_or(0.0) as i32,
        dither_intensity: dither
            .filter(|v| v.is_finite())
            .unwrap_or(1.0)
            .max(0.0),
    }
}

struct ObjectLightSettings {
    flags: u32,
    pass: u32,
    spread: f32,
    light_flags: u32,
    max_bounces: u32,
    l: (u8, u64),
    s: (u8, u64),
}

fn object_settings(
    o: &Value<'_>,
    lights: &Sets,
    shadows: &Sets,
) -> Option<ObjectLightSettings> {
    let visibility = o
        .field("visibility_flag")
        .or_else(|| o.field("restrictflag"))
        .map_or(0, |v| v.int(""));
    let mut flags = ((visibility as u32) >> 9) & 3;
    let pass = o.int("index").clamp(0, 32767) as u32;
    let mut spread = std::f32::consts::PI;
    let mut light_flags = 0u32;
    let mut max_bounces = 1024u32;
    if o.int("type") == 10
        && let Some(light) = o.follow("data")
        && matches!(light.ty(), "Light" | "Lamp")
    {
        if light.int("type") == 4
            && let Some(field) = light.field("area_spread")
        {
            let angle = field.float("");
            if (0.0..=std::f32::consts::PI).contains(&angle) {
                spread = angle;
            }
        }
        let cycles = properties(light, "cycles");
        let fields = light_cycles(light.int("mode"), &|name| number(cycles, name));
        if !fields.cast_shadow {
            flags |= 4;
        }
        if !fields.mis {
            flags |= 8;
        }
        light_flags = u32::from(fields.portal) | (u32::from(fields.caustics) << 1);
        max_bounces = fields.max_bounces;
    }
    let link = |sets: &Sets| {
        (
            *sets.receiver.get(&o.old()).unwrap_or(&0),
            *sets.membership.get(&o.old()).unwrap_or(&u64::MAX),
        )
    };
    let l = link(lights);
    let s = link(shadows);
    if flags == 0
        && pass == 0
        && spread == std::f32::consts::PI
        && light_flags == 0
        && max_bounces == 1024
        && l == (0, u64::MAX)
        && s == l
    {
        return None;
    }
    Some(ObjectLightSettings {
        flags,
        pass,
        spread,
        light_flags,
        max_bounces,
        l,
        s,
    })
}

fn append_object_settings(data: &mut Vec<u8>, settings: ObjectLightSettings) {
    data.extend(settings.flags.to_le_bytes());
    data.extend(settings.pass.to_le_bytes());
    data.extend(settings.spread.abs().to_le_bytes());
    for (set, mask) in [settings.l, settings.s] {
        data.push(set);
        data.extend(mask.to_le_bytes());
    }
    data.extend(settings.light_flags.to_le_bytes());
    data.extend(settings.max_bounces.to_le_bytes());
}

fn settings_header(
    file: &Blend<'_>,
    scene: &mut Scene,
    tag: &[u8],
) -> Option<(Vec<u8>, bool)> {
    let source = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())?;
    let group = properties(source, "cycles");
    let dither = source.field("r.dither_intensity").map(|f| f.float(""));
    let adaptive = adaptive_profile(&|name| number(group, name), dither);
    if scene.provenance.contains("\ncycles-v1 ")
        && !scene.provenance.contains("\ncycles-v2 ")
        && (adaptive.use_adaptive_sampling
            || adaptive.adaptive_threshold != 0.01
            || adaptive.adaptive_min_samples != 0
            || adaptive.dither_intensity != 0.0)
    {
        scene.provenance.push_str(&format!(
            "\ncycles-v2 {} {} {} {}",
            u32::from(adaptive.use_adaptive_sampling),
            adaptive.adaptive_threshold,
            adaptive.adaptive_min_samples,
            adaptive.dither_intensity
        ));
    }
    let (reflective, refractive, biased) = caustic_settings(&|name| number(group, name));
    let mut data = tag.to_vec();
    let settings = u32::from(reflective) | (u32::from(refractive) << 1) | (u32::from(biased) << 2);
    let steps = number(group, "volume_max_steps")
        .filter(|v| (2.0..i32::MAX as f32).contains(v))
        .unwrap_or(1024.) as u32;
    let rate = number(group, "volume_step_rate")
        .filter(|v| *v > 0.0)
        .unwrap_or(1.)
        .max(f32::MIN_POSITIVE);
    data.extend(settings.to_le_bytes());
    data.extend(steps.to_le_bytes());
    data.extend(rate.to_le_bytes());
    let sobol = number(group, "sampling_pattern") == Some(1.);
    let filter = number(group, "pixel_filter_type")
        .filter(|n| (0.0..=2.).contains(n))
        .unwrap_or(2.) as u32;
    let width = if filter == 0 {
        1.
    } else {
        number(group, "filter_width")
            .filter(|v| *v >= 0.0)
            .unwrap_or(1.5)
    };
    let threshold = number(group, "light_sampling_threshold")
        .unwrap_or(0.01)
        .clamp(0., 1.);
    data.extend(u32::from(sobol).to_le_bytes());
    data.extend(filter.to_le_bytes());
    data.extend(width.to_le_bytes());
    data.extend(threshold.abs().to_le_bytes());
    let default_header = settings == 3
        && steps == 1024
        && rate == 1.
        && !sobol
        && filter == 2
        && width == 1.5
        && threshold == 0.01;
    Some((data, default_header))
}

fn insert_light_settings(scene: &mut Scene, data: Vec<u8>) {
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    scene.assets.0.insert(hash[..16].try_into().unwrap(), data);
}

pub(in crate::blend_bridge) fn apply(file: &Blend<'_>, scene: &mut Scene) {
    let Some((mut data, default_header)) = settings_header(file, scene, b"BALIT001") else {
        return;
    };
    let objects: Vec<_> = file.ids("OB").collect();
    let lights = linking(&objects, "receiver_collection").unwrap_or_default();
    let shadows = linking(&objects, "blocker_collection").unwrap_or_default();
    let names = ObjectNames::from_file(file);
    for o in objects {
        let name = o.id_name();
        if name.is_empty() || !names.unique(file, name, o.old()) {
            continue;
        }
        let Some(settings) = object_settings(&o, &lights, &shadows) else {
            continue;
        };
        data.extend((name.len() as u32).to_le_bytes());
        data.extend(name.as_bytes());
        append_object_settings(&mut data, settings);
    }
    if data.len() == 36 && default_header {
        return;
    }
    insert_light_settings(scene, data);
}

#[allow(dead_code)]
pub(in crate::blend_bridge) fn sync_with_ids(
    file: &Blend<'_>,
    scene: &mut Scene,
    object_id: &impl Fn(u64) -> ba_data_abi::scene_graph::Id,
) {
    let Some((mut data, default_header)) = settings_header(file, scene, b"BALIT002") else {
        return;
    };
    let objects: Vec<_> = file.ids("OB").collect();
    let lights = linking(&objects, "receiver_collection").unwrap_or_default();
    let shadows = linking(&objects, "blocker_collection").unwrap_or_default();
    for o in objects {
        let Some(settings) = object_settings(&o, &lights, &shadows) else {
            continue;
        };
        data.extend(object_id(o.old()));
        append_object_settings(&mut data, settings);
    }
    if data.len() == 36 && default_header {
        return;
    }
    insert_light_settings(scene, data);
}

#[allow(dead_code)]
pub(in crate::blend_bridge) fn sync(file: &Blend<'_>, scene: &mut Scene) {
    apply(file, scene);
}
