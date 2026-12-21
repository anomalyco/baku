//! Source properties not represented by the compact entity/light records.
//! Light linking runtime indices are evaluated data. Build the sets from
//! authored receiver/blocker collections rather than reading saved pointers.
use ba_blend::{Blend, Value};
use ba_scene_graph::{Scene, wire};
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
            f64::from_bits(p.header().endian.u64(bytes.try_into().ok()?)) as f32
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

fn linking(objects: &[Value<'_>], field: &str) -> Option<Sets> {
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
        return None;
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
                    return None;
                }
                stack.push((c, inherited, true));
                let start = stack.len();
                for child in c.list("children") {
                    let state = inherited.unwrap_or(child.int("light_linking.link_state"));
                    stack.push((child.follow("collection")?, Some(state), false));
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
            return None;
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
    Some(sets)
}

pub(in crate::blend_bridge) struct LightCycles {
    pub cast_shadow: bool,
    pub mis: bool,
    pub portal: bool,
    pub caustics: bool,
    pub max_bounces: u32,
}

pub(in crate::blend_bridge) fn light_cycles(
    version: (u16, i64),
    legacy_shadow: bool,
    mode: i64,
    cycles: &dyn Fn(&str) -> Option<f32>,
) -> LightCycles {
    let cast_shadow = if legacy_shadow {
        cycles("cast_shadow") != Some(0.)
    } else {
        mode & 1 != 0
    };
    LightCycles {
        cast_shadow,
        mis: match cycles("use_multiple_importance_sampling") {
            Some(v) => v != 0.,
            None => version > (276, 5),
        },
        portal: cycles("is_portal") == Some(1.),
        caustics: cycles("is_caustics_light") == Some(1.),
        max_bounces: cycles("max_bounces")
            .filter(|v| (0.0..=1024.).contains(v))
            .unwrap_or(1024.) as u32,
    }
}

pub(in crate::blend_bridge) fn caustic_settings(
    version: (u16, i64),
    cycles: &dyn Fn(&str) -> Option<f32>,
) -> (bool, bool, bool) {
    let mut reflective = cycles("caustics_reflective");
    let mut refractive = cycles("caustics_refractive");
    if version <= (272, 0)
        && reflective.is_none()
        && refractive.is_none()
        && cycles("no_caustics").is_some_and(|v| v != 0.)
    {
        reflective = Some(0.);
        refractive = Some(0.);
    }
    (
        reflective != Some(0.),
        refractive != Some(0.),
        cycles("volume_biased") == Some(1.),
    )
}

pub(in crate::blend_bridge) fn apply(file: &Blend<'_>, scene: &mut Scene) {
    let Some(source) = file
        .ids("GLOB")
        .next()
        .and_then(|g| g.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| file.ids("SC").next())
    else {
        return;
    };
    let group = properties(source, "cycles");
    let version = (
        file.header().version,
        file.ids("GLOB").next().map_or(0, |v| v.int("subversion")),
    );
    let (reflective, refractive, biased) = caustic_settings(version, &|name| number(group, name));
    let mut data = b"BALIT001".to_vec();
    let settings = u32::from(reflective) | (u32::from(refractive) << 1) | (u32::from(biased) << 2);
    let steps = number(group, "volume_max_steps")
        .unwrap_or(1024.)
        .clamp(2., 65536.) as u32;
    let rate = number(group, "volume_step_rate")
        .unwrap_or(1.)
        .clamp(0.01, 100.);
    data.extend(settings.to_le_bytes());
    data.extend(steps.to_le_bytes());
    data.extend(rate.to_le_bytes());
    // Match Cycles version_update.py. Older projects explicitly kept
    // Tabulated Sobol when the background default changed to blue noise.
    let sobol = version <= (402, 52) || number(group, "sampling_pattern") == Some(1.);
    let filter = number(group, "pixel_filter_type")
        .or_else(|| {
            (version <= (276, 10))
                .then(|| number(group, "filter_type"))
                .flatten()
        })
        .filter(|n| (0.0..=2.).contains(n))
        .unwrap_or(if version <= (276, 8) { 1. } else { 2. }) as u32;
    let width = if filter == 0 {
        1.
    } else {
        number(group, "filter_width")
            .unwrap_or(1.5)
            .clamp(0.01, 10.)
    };
    let threshold = number(group, "light_sampling_threshold")
        .unwrap_or(if version <= (278, 2) { 0. } else { 0.01 })
        .clamp(0., 1.);
    data.extend(u32::from(sobol).to_le_bytes());
    data.extend(filter.to_le_bytes());
    data.extend(width.to_le_bytes());
    data.extend(threshold.abs().to_le_bytes());
    let objects: Vec<_> = file.ids("OB").collect();
    let lights = linking(&objects, "receiver_collection").unwrap_or_default();
    let shadows = linking(&objects, "blocker_collection").unwrap_or_default();
    let mut unique = HashMap::new();
    for o in &objects {
        *unique.entry(o.id_name()).or_insert(0usize) += 1;
    }
    // versioning_300.cc migrated these from add-on properties in 3.0.17.
    let legacy = version < (300, 17);
    let legacy_shadow = version < (402, 39);
    for o in objects {
        let name = o.id_name();
        if name.is_empty() || unique[name] != 1 {
            continue;
        }
        let visibility = o
            .field("visibility_flag")
            .or_else(|| o.field("restrictflag"))
            .map_or(0, |v| v.int(""));
        let mut flags = ((visibility as u32) >> 9) & 3;
        if legacy {
            let c = properties(o, "cycles");
            flags = u32::from(number(c, "is_holdout") == Some(1.))
                | (u32::from(number(c, "is_shadow_catcher") == Some(1.)) << 1);
            let vis = properties(o, "cycles_visibility");
            for (i, key) in [
                "camera",
                "diffuse",
                "glossy",
                "transmission",
                "scatter",
                "shadow",
            ]
            .iter()
            .enumerate()
            {
                if number(vis, key) == Some(0.) {
                    flags |= 1 << (4 + i);
                }
            }
            if o.int("type") == 10 {
                flags |= 2 | 16;
            }
        }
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
            let fields = light_cycles(version, legacy_shadow, light.int("mode"), &|name| {
                number(cycles, name)
            });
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
        let l = link(&lights);
        let s = link(&shadows);
        if flags == 0
            && pass == 0
            && spread == std::f32::consts::PI
            && light_flags == 0
            && max_bounces == 1024
            && l == (0, u64::MAX)
            && s == l
        {
            continue;
        }
        data.extend((name.len() as u32).to_le_bytes());
        data.extend(name.as_bytes());
        data.extend(flags.to_le_bytes());
        data.extend(pass.to_le_bytes());
        data.extend(spread.abs().to_le_bytes());
        for (set, mask) in [l, s] {
            data.push(set);
            data.extend(mask.to_le_bytes());
        }
        data.extend(light_flags.to_le_bytes());
        data.extend(max_bounces.to_le_bytes());
    }
    if data.len() == 36
        && settings == 3
        && steps == 1024
        && rate == 1.
        && !sobol
        && filter == 2
        && width == 1.5
        && threshold == 0.01
    {
        return;
    }
    let hash = wire::slab_hash(13, 1, 1, data.len() as u64, &data);
    scene.assets.0.insert(hash[..16].try_into().unwrap(), data);
}
