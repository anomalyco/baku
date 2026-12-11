//! The independent oracle: a small script.run program that reads Blender's data directly through
//! the RNA binding (not through any Baku handler) and returns the scene in the same shape
//! as [`crate::model::Scene::view`]: objects by name with type, parent, local transform, visibility,
//! collections, material slots, modifiers, constraints, custom properties, drivers and F-curve
//! key counts, plus mesh counts, material names and scene settings.

use super::client::Client;
use serde_json::{Value, json};
use tear_host::Failure;

pub const SCRIPT: &str = r#"
const list = (c) => { const out = []; for (const x of c) out.push(x); return out; };
const plain = (v) => {
  if (v === null || v === undefined) return null;
  if (typeof v !== 'object') return v;
  if (typeof v.toArray === 'function') return Array.from(v.toArray()).map(plain);
  if (Array.isArray(v)) return v.map(plain);
  if (typeof v.keys === 'function') {
    const out = {};
    for (const k of v.keys()) out[k] = plain(v.get(k));
    return out;
  }
  return v;
};
// Object.users_collection is not in the binding: read membership from the collection side.
const collectionsOf = {};
for (const coll of [C.scene.collection, ...list(D.collections)]) {
  for (const o of coll.objects) (collectionsOf[o.name] ||= []).push(coll.name);
}
const fcurves = (ad) => {
  if (!ad || !ad.action) return [];
  const act = ad.action, out = [];
  const slot = ad.action_slot !== undefined ? ad.action_slot : null;
  if (act.layers && act.layers.length) {
    for (const layer of act.layers) {
      for (const strip of layer.strips) {
        const bag = slot !== null ? strip.channelbag(slot) : null;
        if (bag) out.push(...list(bag.fcurves));
      }
    }
  } else if (act.fcurves) {
    out.push(...list(act.fcurves));
  }
  return out;
};
const byPath = (a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] - b[1]);
const objs = {};
for (const o of C.scene.objects) {
  const ad = o.animation_data;
  const me = o.type === 'MESH' ? o.data : null;
  objs[o.name] = {
    type: o.type,
    parent: o.parent ? o.parent.name : null,
    location: o.location.toArray(), rotation_euler: o.rotation_euler.toArray(), scale: o.scale.toArray(),
    hide_viewport: o.hide_viewport, hide_render: o.hide_render,
    collections: (collectionsOf[o.name] || []).slice().sort(),
    materials: list(o.material_slots).map((s) => (s.material ? s.material.name : null)),
    modifiers: list(o.modifiers).map((m) => ({name: m.name, type: m.type, show_viewport: m.show_viewport, show_render: m.show_render})),
    constraints: list(o.constraints).map((c) => ({name: c.name, type: c.type, target: (c.target ? c.target.name : null), influence: c.influence, mute: c.mute})),
    custom_props: Object.fromEntries(o.keys().filter((k) => !k.startsWith('_')).map((k) => [k, plain(o.get(k))])),
    drivers: (ad ? list(ad.drivers) : []).map((d) => [d.data_path, d.array_index, d.driver.expression]).sort(byPath),
    fcurves: fcurves(ad).map((f) => [f.data_path, f.array_index, f.keyframe_points.length, list(f.modifiers).map((m) => m.type).sort()]).sort(byPath),
    data: o.data ? o.data.name : null,
    mesh: me ? [me.vertices.length, me.edges.length, me.polygons.length] : null,
  };
}
const s = C.scene;
return {objects: objs, materials: list(D.materials).map((m) => m.name).sort(),
        scene: {frame_start: s.frame_start, frame_end: s.frame_end, fps: s.render.fps,
                resolution: [s.render.resolution_x, s.render.resolution_y], engine: s.render.engine}};
"#;

/// Runs [`SCRIPT`] and returns its result. A failure here is `probe`, not a property.
pub fn probe(c: &mut Client) -> Result<Value, Failure> {
    let r = c
        .call(
            "script.run",
            json!({ "code": SCRIPT, "full_result": true, "timeout_ms": 120_000 }),
        )?
        .expect_ok("probe")?;
    let Some(result) = r.get("result") else {
        return Err(Failure::assert(
            "probe",
            format!("probe returned no result: {r}"),
        ));
    };
    Ok(result.clone())
}
