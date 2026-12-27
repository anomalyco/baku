//! Adversarial model-based tests for bound extension actors as scene objects:
//! look preservation, linked overrides, part deletion/re-emit, visibility/hide
//! undo, and multi-actor isolation. All assertions drive the real ba-ffi C ABI
//! against an engine-backed scene and real native eval-v3 extension output.

use ba_core::dom::{Kind, NativeEngine};
use ba_ffi::*;
use std::ffi::{CString, c_char};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const PROBE_EVAL: *const c_char = c"baku.tear.probe.eval".as_ptr();
const PROBE_SLOT: &str = "baku.tear.probe.v1";
const PROBE_MAGIC: u32 = 0x3145_4250;

const PROBE_TOML: &str = r#"[extension]
schema = "baku.extension/2"
id = "baku.tear.probe"
version = "1.0.0"
name = "Tear actor probe"
summary = "Animated mesh and strands with frame-varying attributes"
license = "Apache-2.0"

[native]
abi_version = 2
library = "baku_tear_probe"
"#;

const PROBE_C: &str = r#"#include "baku.h"
#include "ba_ext_write.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PROBE_MAGIC 0x31454250u
#define MAX_POINTS 256u

typedef struct {
    uint32_t magic, mode, strands, keys;
} State;

static const BaHostApi *HOST;

static int parse(const uint8_t *p, size_t n, State *s) {
    if (!p || n != sizeof *s) return BA_EXT_ERR_VALIDATION;
    memcpy(s, p, sizeof *s);
    if (s->magic != PROBE_MAGIC || s->mode > 1) return BA_EXT_ERR_VALIDATION;
    if (s->keys < 2 || s->keys > 8 || s->strands > 32) return BA_EXT_ERR_VALIDATION;
    if (s->mode == 0 && s->strands < 1) return BA_EXT_ERR_VALIDATION;
    return BA_EXT_OK;
}

static int32_t default_state(void *ctx, BaExtBuffer *out) {
    (void)ctx;
    const State s = {PROBE_MAGIC, 0, 4, 3};
    BaWriter w = ba_writer(out);
    ba_w_bytes(&w, &s, sizeof s);
    return w.status;
}

static int32_t validate(void *ctx, const uint8_t *p, size_t n) {
    (void)ctx;
    State s;
    return parse(p, n, &s);
}

static int32_t eval(void *ctx, const uint8_t *slot, size_t slot_len, float frame,
                    const uint8_t *in, size_t in_len, BaExtBuffer *out) {
    (void)ctx;
    State s;
    int32_t status = parse(slot, slot_len, &s);
    if (status != BA_EXT_OK) return status;
    if (!isfinite(frame)) return BA_EXT_ERR_INVALID_ARG;

    float shift = 0.0f, bend = 0.0f;
    uint32_t omit = 0, hide_shell = 0;
    uint32_t channels = 0;
    const BaExtChannelValue *c = ba_inputs_channels(in, in_len, &channels);
    if (c && channels >= 4) {
        shift = c[0].v[0];
        bend = c[1].v[0];
        omit = c[2].id;
        hide_shell = c[3].id;
    }

    BaWriter w = ba_writer(out);
    ba_eval_begin(&w, 0);
    if (s.mode == 0) {
        float positions[9 * 3], frame_w[9], pick[24];
        uint32_t indices[24];
        uint32_t at = 0;
        for (uint32_t iy = 0; iy < 3; ++iy) {
            for (uint32_t ix = 0; ix < 3; ++ix) {
                const uint32_t v = iy * 3 + ix;
                positions[3 * v] = (float)ix * 0.5f - 0.5f + shift + 0.03f * frame +
                                   0.05f * sinf(frame * 0.37f + (float)v);
                positions[3 * v + 1] = (float)iy * 0.5f - 0.5f + bend;
                positions[3 * v + 2] = 0.08f * sinf(frame * 0.5f + (float)(ix + iy));
                frame_w[v] = frame + 0.125f * (float)v + shift;
            }
        }
        for (uint32_t iy = 0; iy < 2; ++iy) {
            for (uint32_t ix = 0; ix < 2; ++ix) {
                const uint32_t a = iy * 3 + ix;
                const uint32_t b = a + 1;
                const uint32_t d = a + 3;
                const uint32_t e = d + 1;
                indices[at++] = a; indices[at++] = b; indices[at++] = e;
                indices[at++] = a; indices[at++] = e; indices[at++] = d;
            }
        }
        for (uint32_t j = 0; j < 24; ++j) pick[j] = frame * 0.25f + (float)(j % 5) * 0.1f;

        const char *const materials[1] = {"Probe.Skin"};
        const BaEvalAttribute attributes[2] = {
            {"frame_w", BA_EVAL_DOMAIN_POINT, 1, frame_w},
            {"pick", BA_EVAL_DOMAIN_CORNER, 1, pick},
        };
        BaEvalMesh body;
        memset(&body, 0, sizeof body);
        body.name = "Shell";
        body.flags = BA_EVAL_MESH_TOPOLOGY | (hide_shell ? BA_EVAL_MESH_HIDDEN : 0u);
        body.topology_hash = ba_ext_hash64("probe.shell.v1");
        body.vertex_count = 9;
        body.face_count = 8;
        body.corner_count = 24;
        body.positions = positions;
        body.indices = indices;
        body.materials = materials;
        body.material_count = 1;
        body.attributes = attributes;
        body.attribute_count = 2;
        body.color[0] = 210; body.color[1] = 190; body.color[2] = 170; body.color[3] = 255;
        body.roughness = 0.45f;
        body.metallic = 0.0f;
        ba_eval_mesh(&w, &body);

        if (!omit) {
            const uint32_t points = s.strands * s.keys;
            float cpos[MAX_POINTS * 3], crad[MAX_POINTS], frame_t[MAX_POINTS], curl[32];
            uint32_t offsets[33];
            offsets[0] = 0;
            for (uint32_t i = 0; i < s.strands; ++i) {
                for (uint32_t k = 0; k < s.keys; ++k) {
                    const uint32_t p = i * s.keys + k;
                    const float t = (float)k / (float)(s.keys - 1);
                    cpos[3 * p] = shift * 0.25f + 0.15f * (float)i +
                                  0.02f * sinf(frame * 0.6f + 3.0f * t + (float)i);
                    cpos[3 * p + 1] = bend * 0.25f + 0.04f * t * cosf(frame * 0.4f + (float)i);
                    cpos[3 * p + 2] = 0.1f * (float)k + 0.05f * sinf(frame * 0.3f + 0.5f * (float)i);
                    crad[p] = 0.012f * (1.0f - 0.5f * t);
                    frame_t[p] = frame * 0.1f + 0.01f * (float)p + bend;
                }
                offsets[i + 1] = (i + 1) * s.keys;
                curl[i] = frame * 0.05f + 0.5f * (float)i;
            }
            char label[64];
            snprintf(label, sizeof label, "probe.fibre.v1.%u.%u", s.strands, s.keys);
            const BaEvalAttribute attributes[2] = {
                {"frame_t", BA_EVAL_DOMAIN_POINT, 1, frame_t},
                {"curl", BA_EVAL_DOMAIN_STRAND, 1, curl},
            };
            BaEvalCurves hair;
            memset(&hair, 0, sizeof hair);
            hair.name = "Fibre";
            hair.flags = BA_EVAL_CURVES_TOPOLOGY;
            hair.topology_hash = ba_ext_hash64(label);
            hair.point_count = points;
            hair.strand_count = s.strands;
            hair.positions = cpos;
            hair.radii = crad;
            hair.offsets = offsets;
            hair.material = "Probe.Hair";
            hair.attributes = attributes;
            hair.attribute_count = 2;
            hair.color[0] = 190; hair.color[1] = 170; hair.color[2] = 230; hair.color[3] = 255;
            hair.roughness = 0.35f;
            ba_eval_curves(&w, &hair);
        }
        ba_eval_metric(&w, "parts", omit ? 1.0f : 2.0f);
    }
    return ba_eval_end(&w, 0, NULL, 0);
}

static int find_material(uint64_t scene, const char *name, uint32_t *id) {
    uint32_t ids[128];
    size_t n = 0;
    if (!HOST || HOST->scene_materials(scene, ids, 128, &n) != BA_OK) return 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t text[128];
        size_t len = 0;
        if (HOST->material_name(scene, ids[i], text, sizeof text, &len) == BA_OK &&
            len == strlen(name) && memcmp(text, name, len) == 0) {
            *id = ids[i];
            return 1;
        }
    }
    return 0;
}

static int32_t make_material(uint64_t scene, const char *name, float r, float g, float b) {
    uint32_t mat = 0;
    if (find_material(scene, name, &mat)) return BA_EXT_OK;
    BaPbr pbr;
    memset(&pbr, 0, sizeof pbr);
    pbr.base_color[0] = r; pbr.base_color[1] = g; pbr.base_color[2] = b;
    pbr.roughness = 0.45f; pbr.ior = 1.45f; pbr.specular = 0.5f;
    return HOST->scene_pbr(scene, name, &pbr, &mat);
}

static int32_t setup(void *ctx, uint64_t scene, const char *entity,
                     const uint8_t *slot, size_t n) {
    (void)ctx; (void)entity;
    if (!HOST || HOST->struct_size < sizeof(BaHostApi)) return BA_EXT_ERR_INVALID_HANDLE;
    State s;
    int32_t st = parse(slot, n, &s);
    if (st != BA_EXT_OK) return st;
    st = make_material(scene, "Probe.Skin", 0.55f, 0.42f, 0.30f);
    if (st == BA_EXT_OK) st = make_material(scene, "Probe.Hair", 0.28f, 0.32f, 0.48f);
    return st;
}

static const BaExtChannelDesc CHANNELS[] = {
    {"shift", BA_CHANNEL_FLOAT, 0, {0, 0, 0, 0}, -20, 20},
    {"bend", BA_CHANNEL_FLOAT, 0, {0, 0, 0, 0}, -20, 20},
    {"omit", BA_CHANNEL_INT, 0, {0, 0, 0, 0}, 0, 0},
    {"hide_shell", BA_CHANNEL_INT, 0, {0, 0, 0, 0}, 0, 0},
};
static const BaExtStateSlotDesc SLOTS[] = {
    {PROBE_SLOT_ID, PROBE_MAGIC, 1, sizeof(State), 0, default_state, validate, NULL}};
static const BaExtEvaluatorDesc EVALS[] = {
    {"baku.tear.probe.eval", PROBE_SLOT_ID, BA_EXT_EVAL_OUTPUTS_MESH, 0, eval}};
static const BaExtActorDesc ACTORS[] = {
    {sizeof(BaExtActorDesc), 0, "baku.tear.probe.eval", CHANNELS, 4, setup}};
static const BaExtDescriptor DESC = {
    .abi_version = BA_EXT_ABI_VERSION,
    .struct_size = sizeof(BaExtDescriptor),
    .ext_id = "baku.tear.probe",
    .version = "1.0.0",
    .name = "Tear actor probe",
    .summary = "Animated mesh and strands with frame-varying attributes",
    .ops = NULL,
    .op_count = 0,
    .state_slots = SLOTS,
    .state_slot_count = 1,
    .evaluators = EVALS,
    .evaluator_count = 1,
    .panels = NULL,
    .panel_count = 0,
    .overlays = NULL,
    .overlay_count = 0,
    .actors = ACTORS,
    .actor_count = 1,
    .libraries = NULL,
    .library_count = 0,
};

void ba_ext_set_root(const char *package_root) { (void)package_root; }
const BaExtDescriptor *ba_ext_init(const void *host_api) {
    const BaHostApi *host = host_api;
    HOST = host && host->struct_size >= sizeof(BaHostApi) ? host : NULL;
    return &DESC;
}
"#;

fn ok(status: BaStatus) {
    assert_eq!(status, BaStatus::Ok, "{}", last_error_string());
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn probe_extension() -> &'static Path {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let package = dir.path().join("baku_tear_probe");
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(package.join("extension.toml"), PROBE_TOML).unwrap();
        let source = package.join("probe.c");
        std::fs::write(
            &source,
            PROBE_C.replace("PROBE_SLOT_ID", "\"baku.tear.probe.v1\""),
        )
        .unwrap();
        let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("crates");
        let library = package.join(format!(
            "{}{}.{}",
            std::env::consts::DLL_PREFIX,
            "baku_tear_probe",
            std::env::consts::DLL_EXTENSION
        ));
        let status = Command::new("cc")
            .args([
                "-std=c11", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-I",
            ])
            .arg(crates.join("ba-ext/include"))
            .arg("-I")
            .arg(crates.join("ba-ffi/include"))
            .arg(&source)
            .arg("-o")
            .arg(&library)
            .arg("-lm")
            .status()
            .unwrap();
        assert!(status.success(), "probe extension build failed");
        let package_c = c(package.to_str().unwrap());
        let mut id = [0u8; 64];
        let mut len = 0;
        ok(unsafe { ba_ext_load(package_c.as_ptr(), id.as_mut_ptr(), id.len(), &mut len) });
        assert_eq!(&id[..len], b"baku.tear.probe");
        dir
    })
    .path()
}

fn on<T>(engine: &mut NativeEngine, f: impl FnOnce(u64) -> T) -> T {
    with_engine_scene(engine, f).0
}

fn probe_state(mode: u32, strands: u32, keys: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(16);
    for value in [PROBE_MAGIC, mode, strands, keys] {
        bytes.extend(value.to_le_bytes());
    }
    bytes
}

fn bind_probe(engine: &mut NativeEngine, name: &str, mode: u32, strands: u32, keys: u32) {
    probe_extension();
    let state = probe_state(mode, strands, keys);
    let entity = c(name);
    on(engine, |s| {
        ok(unsafe {
            ba_actor_bind(
                s,
                entity.as_ptr(),
                PROBE_EVAL,
                state.as_ptr(),
                state.len(),
                std::ptr::null_mut(),
            )
        });
    });
}

fn update_probe_state(engine: &mut NativeEngine, name: &str, mode: u32, strands: u32, keys: u32) {
    let state = probe_state(mode, strands, keys);
    let (entity, slot) = (c(name), c(PROBE_SLOT));
    on(engine, |s| {
        ok(unsafe {
            ba_ext_state_set(
                s,
                entity.as_ptr(),
                slot.as_ptr(),
                state.as_ptr(),
                state.len(),
            )
        });
        ok(unsafe { ba_actor_update(s, entity.as_ptr()) });
    });
}

fn key_channel(
    engine: &mut NativeEngine,
    actor: &str,
    name: &str,
    kind: u32,
    frames: &[f32],
    values: &[[f32; 4]],
    ids: &[u32],
) {
    let (entity, channel) = (c(actor), c(name));
    on(engine, |s| {
        ok(unsafe {
            ba_actor_channel_keys(
                s,
                entity.as_ptr(),
                channel.as_ptr(),
                kind,
                frames.as_ptr(),
                values.as_flattened().as_ptr(),
                if ids.is_empty() {
                    std::ptr::null()
                } else {
                    ids.as_ptr()
                },
                frames.len(),
                0,
            )
        });
    });
}

fn channel_get(engine: &mut NativeEngine, actor: &str, name: &str, frame: f32) -> BaChannelValue {
    let (entity, channel) = (c(actor), c(name));
    let mut out = BaChannelValue::default();
    on(engine, |s| {
        ok(unsafe { ba_actor_channel_get(s, entity.as_ptr(), channel.as_ptr(), frame, &mut out) });
    });
    out
}

fn create_material(engine: &mut NativeEngine, name: &str) -> u32 {
    let name_c = c(name);
    on(engine, |s| {
        let pbr = BaPbr {
            base_color: [0.72, 0.18, 0.31],
            roughness: 0.62,
            metallic: 0.15,
            ior: 1.5,
            specular: 0.5,
            ..Default::default()
        };
        let mut id = 0;
        ok(unsafe { ba_scene_pbr(s, name_c.as_ptr(), &pbr, &mut id) });
        id
    })
}

fn object_name_of(s: u64, id: u32) -> String {
    let mut buf = [0u8; 128];
    let mut len = 0;
    ok(unsafe { ba_object_name(s, id, buf.as_mut_ptr(), buf.len(), &mut len) });
    String::from_utf8(buf[..len].to_vec()).unwrap()
}

fn part_object_name(engine: &mut NativeEngine, actor: &str, part: &str) -> String {
    let (actor_c, part_c) = (c(actor), c(part));
    on(engine, |s| unsafe {
        let mut id = 0;
        ok(ba_actor_part(s, actor_c.as_ptr(), part_c.as_ptr(), &mut id));
        object_name_of(s, id)
    })
}

fn find_object_id(s: u64, name: &str) -> u32 {
    let name_c = c(name);
    let mut id = 0;
    ok(unsafe { ba_scene_find_object(s, name_c.as_ptr(), &mut id) });
    id
}

fn material_names_on_part(engine: &NativeEngine, object_name: &str) -> Vec<Option<String>> {
    let object = engine.find(Kind::Object, object_name).unwrap(); // object
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .material_slots(data)
        .unwrap()
        .into_iter()
        .map(|slot| slot.map(|m| engine.value(m).unwrap().id_name().to_owned()))
        .collect()
}

fn assign_material_to_part(engine: &mut NativeEngine, object_name: &str, material: &str) {
    let material_c = c(material);
    on(engine, |s| unsafe {
        let object_id = find_object_id(s, object_name);
        let mut mat_id = 0;
        ok(ba_scene_find_material(s, material_c.as_ptr(), &mut mat_id));
        ok(ba_object_clear_materials(s, object_id));
        ok(ba_object_set_material_slot(s, object_id, 0, mat_id));
    });
}

fn set_color_attribute(engine: &mut NativeEngine, object_name: &str, attr: &str, rgba: &[f32]) {
    assert_eq!(rgba.len() % 4, 0);
    let attr_c = c(attr);
    on(engine, |s| unsafe {
        let object_id = find_object_id(s, object_name);
        ok(ba_mesh_attr_add(s, object_id, attr_c.as_ptr(), 0, 5));
        ok(ba_mesh_attr_set_colors(
            s,
            object_id,
            attr_c.as_ptr(),
            0,
            rgba.as_ptr(),
            rgba.len() / 4,
        ));
    });
}

fn read_color_attribute(engine: &mut NativeEngine, object_name: &str, attr: &str) -> Vec<f32> {
    let attr_c = c(attr);
    on(engine, |s| unsafe {
        let object_id = find_object_id(s, object_name);
        let mut cap = 256usize;
        loop {
            let mut out = vec![0.0f32; cap];
            let mut needed = 0usize;
            let status = ba_mesh_attr_read_colors(
                s,
                object_id,
                attr_c.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                &mut needed,
            );
            if status == BaStatus::BufferTooSmall {
                cap = needed.max(cap * 2);
                continue;
            }
            ok(status);
            out.truncate(needed);
            return out;
        }
    })
}

fn mesh_attribute_names(engine: &NativeEngine, object_name: &str) -> Vec<String> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .mesh_attributes(data)
        .unwrap()
        .into_iter()
        .map(|a| a.name)
        .collect()
}

fn mesh_attr_values(engine: &NativeEngine, object_name: &str, attr: &str) -> Vec<f32> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .foreach_get_floats(data, &format!("attributes.{attr}"), "value", 1)
        .unwrap()
}

fn curves_attr_values(engine: &NativeEngine, object_name: &str, attr: &str) -> Vec<f32> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine.curves_attribute_get_floats(data, attr, 1).unwrap()
}

fn positions(engine: &NativeEngine, object_name: &str) -> Vec<[f32; 3]> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine.mesh_geometry(data).unwrap().positions
}

fn curve_points(engine: &NativeEngine, object_name: &str) -> Vec<f32> {
    let object = engine.find(Kind::Object, object_name).unwrap();
    let data = engine.ptr(object, "data").unwrap().unwrap();
    engine
        .curves_attribute_get_floats(data, "position", 3)
        .unwrap()
}

fn set_hidden(engine: &mut NativeEngine, name: &str, hidden: bool) -> BaStatus {
    on(engine, |s| {
        let id = find_object_id(s, name);
        ba_object_set_hidden(s, id, u32::from(hidden))
    })
}

fn object_hidden(engine: &mut NativeEngine, name: &str) -> bool {
    on(engine, |s| unsafe {
        let id = find_object_id(s, name);
        let mut hidden = 0u32;
        ok(ba_object_is_hidden(s, id, &mut hidden));
        hidden != 0
    })
}

fn delete_object_named(engine: &mut NativeEngine, name: &str) -> BaStatus {
    on(engine, |s| {
        let id = find_object_id(s, name);
        ba_object_delete(s, id)
    })
}

fn actor_parts_names(engine: &mut NativeEngine, actor: &str) -> Vec<String> {
    let actor_c = c(actor);
    on(engine, |s| unsafe {
        let mut ids = [0u32; 16];
        let mut n = 0usize;
        ok(ba_actor_parts(
            s,
            actor_c.as_ptr(),
            ids.as_mut_ptr(),
            ids.len(),
            &mut n,
        ));
        ids[..n].iter().map(|&id| object_name_of(s, id)).collect()
    })
}

fn part_lookup_status(engine: &mut NativeEngine, actor: &str, part: &str) -> (BaStatus, String) {
    let (actor_c, part_c) = (c(actor), c(part));
    on(engine, |s| unsafe {
        let mut id = 0;
        let status = ba_actor_part(s, actor_c.as_ptr(), part_c.as_ptr(), &mut id);
        (status, last_error_string())
    })
}

fn set_flags_both(engine: &mut NativeEngine, object_name: &str, hidden: bool) {
    assert_eq!(set_hidden(engine, object_name, hidden), BaStatus::Ok);
}

#[test]
fn foreign_material_survives_animated_attributes_and_blend_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    bind_probe(&mut engine, "Canvas", 0, 3, 2);

    let shell = part_object_name(&mut engine, "Canvas", "Shell");
    let fibre = part_object_name(&mut engine, "Canvas", "Fibre");
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("Probe.Hair".into())]
    );

    create_material(&mut engine, "UserVelvet");
    assign_material_to_part(&mut engine, &shell, "UserVelvet");
    assign_material_to_part(&mut engine, &fibre, "UserVelvet");
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("UserVelvet".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("UserVelvet".into())]
    );

    key_channel(
        &mut engine,
        "Canvas",
        "shift",
        0,
        &[0.0, 25.0],
        &[[0.0; 4], [3.0, 0.0, 0.0, 0.0]],
        &[],
    );
    key_channel(
        &mut engine,
        "Canvas",
        "bend",
        0,
        &[0.0, 25.0],
        &[[0.0; 4], [-1.0, 0.0, 0.0, 0.0]],
        &[],
    );

    let mut previous_mesh_attr = f32::NAN;
    let mut previous_curve_attr = f32::NAN;
    let mut previous_x = f32::NAN;
    for frame in 0..=11 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&engine, &shell),
            vec![Some("UserVelvet".into())],
            "mesh material clobbered at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &fibre),
            vec![Some("UserVelvet".into())],
            "curves material clobbered at frame {frame}"
        );
        let mesh_attr = mesh_attr_values(&engine, &shell, "frame_w");
        let curve_attr = curves_attr_values(&engine, &fibre, "frame_t");
        assert!(
            mesh_attr.iter().all(|v| v.is_finite()),
            "mesh attrs must be finite at frame {frame}"
        );
        assert!(
            curve_attr.iter().all(|v| v.is_finite()),
            "curve attrs must be finite at frame {frame}"
        );
        if frame > 0 {
            assert!(
                (mesh_attr[0] - previous_mesh_attr).abs() > 0.5,
                "mesh attr did not animate at frame {frame}: {mesh_attr:?}"
            );
            assert!(
                (curve_attr[0] - previous_curve_attr).abs() > 0.05,
                "curve attr did not animate at frame {frame}: {curve_attr:?}"
            );
        }
        let x = positions(&engine, &shell)[0][0];
        if frame > 0 {
            assert!(
                x > previous_x + 0.05,
                "mesh geometry did not advance at frame {frame}"
            );
        }
        previous_mesh_attr = mesh_attr[0];
        previous_curve_attr = curve_attr[0];
        previous_x = x;
    }

    // Re-emit with a different strand layout: the curves data-block is replaced
    // while the look and foreign material must survive on both parts.
    update_probe_state(&mut engine, "Canvas", 0, 5, 2);
    engine.frame_set(12).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(curves_attr_values(&engine, &fibre, "frame_t").len(), 10);
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("UserVelvet".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("UserVelvet".into())]
    );

    for frame in 13..=28 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&engine, &shell),
            vec![Some("UserVelvet".into())],
            "mesh material clobbered after re-emit at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &fibre),
            vec![Some("UserVelvet".into())],
            "curves material clobbered after re-emit at frame {frame}"
        );
    }

    let blend_path = dir.path().join("foreign_material.blend");
    engine.frame_set(28).unwrap();
    engine.flush_deferred().unwrap();
    engine.save(&blend_path).unwrap();

    let mut reopened = NativeEngine::open(&blend_path).unwrap();
    reopened.frame_set(28).unwrap();
    reopened.flush_deferred().unwrap();
    assert_eq!(
        material_names_on_part(&reopened, &shell),
        vec![Some("UserVelvet".into())]
    );
    assert_eq!(
        material_names_on_part(&reopened, &fibre),
        vec![Some("UserVelvet".into())]
    );
    let attrs_before = mesh_attr_values(&reopened, &shell, "frame_w");
    for frame in 29..=36 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&reopened, &shell),
            vec![Some("UserVelvet".into())],
            "mesh material clobbered after reopen at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&reopened, &fibre),
            vec![Some("UserVelvet".into())],
            "curves material clobbered after reopen at frame {frame}"
        );
    }
    let attrs_after = mesh_attr_values(&reopened, &shell, "frame_w");
    assert!(
        (attrs_after[0] - attrs_before[0]).abs() > 0.5,
        "attributes stopped animating after reopen"
    );
    assert!(
        curve_points(&reopened, &fibre)
            .iter()
            .all(|v| v.is_finite())
    );
}

fn probe_master(dir: &Path) -> (PathBuf, Vec<u8>) {
    let master_path = dir.join("probe_master.blend");
    let mut master = NativeEngine::new().unwrap();
    bind_probe(&mut master, "Orbit", 0, 4, 3);
    master.flush_deferred().unwrap();
    master.save(&master_path).unwrap();
    let bytes = std::fs::read(&master_path).unwrap();
    (master_path, bytes)
}

#[test]
fn linked_actor_override_edits_survive_frames_and_blend() {
    let dir = tempfile::tempdir().unwrap();
    let (master_path, master_bytes) = probe_master(dir.path());

    // --- make_override = 1: local part/attr/material edits survive scrubbing and reopen.
    let mut shot = NativeEngine::new().unwrap();
    let master_c = c(master_path.to_str().unwrap());
    on(&mut shot, |s| unsafe {
        let mut ids = [0u32; 16];
        let mut count = 0usize;
        ok(ba_scene_link_asset(
            s,
            master_c.as_ptr(),
            c("Orbit").as_ptr(),
            1,
            ids.as_mut_ptr(),
            ids.len(),
            &mut count,
        ));
        assert!(!ids[..count].is_empty());
    });
    let actor = shot.find(Kind::Object, "Orbit").unwrap();
    assert_eq!(
        shot.value(actor).unwrap().ptr("id.lib"),
        0,
        "override actor must be local"
    );
    let shell = part_object_name(&mut shot, "Orbit", "Shell");
    let fibre = part_object_name(&mut shot, "Orbit", "Fibre");
    let shell_obj = shot.find(Kind::Object, &shell).unwrap();
    let shell_data = shot.ptr(shell_obj, "data").unwrap().unwrap();
    assert_eq!(
        shot.value(shell_data).unwrap().ptr("id.lib"),
        0,
        "override part data must be local"
    );

    update_probe_state(&mut shot, "Orbit", 0, 5, 3);
    create_material(&mut shot, "ShotVelvet");
    assign_material_to_part(&mut shot, &shell, "ShotVelvet");
    assign_material_to_part(&mut shot, &fibre, "ShotVelvet");
    let mut rgba = Vec::with_capacity(9 * 4);
    for i in 0..9 {
        rgba.extend_from_slice(&[0.1 + i as f32 * 0.05, 0.2, 0.9 - i as f32 * 0.03, 1.0]);
    }
    set_color_attribute(&mut shot, &shell, "shot_mask", &rgba);
    key_channel(
        &mut shot,
        "Orbit",
        "shift",
        0,
        &[0.0, 10.0],
        &[[0.0; 4], [2.0, 0.0, 0.0, 0.0]],
        &[],
    );

    for frame in 1..=8 {
        shot.frame_set(frame).unwrap();
        shot.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&shot, &shell),
            vec![Some("ShotVelvet".into())],
            "override mesh material lost at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&shot, &fibre),
            vec![Some("ShotVelvet".into())],
            "override curves material lost at frame {frame}"
        );
        let colors = read_color_attribute(&mut shot, &shell, "shot_mask");
        assert_eq!(colors.len(), rgba.len(), "local attr lost at frame {frame}");
        for (a, b) in colors.iter().zip(&rgba) {
            assert!((a - b).abs() < 1e-5, "local attr changed at frame {frame}");
        }
        let shift = channel_get(&mut shot, "Orbit", "shift", frame as f32).v[0];
        assert!(
            (shift - 0.2 * frame as f32).abs() < 1e-4,
            "override keyed channel wrong at frame {frame}: {shift}"
        );
    }
    assert_eq!(
        std::fs::read(&master_path).unwrap(),
        master_bytes,
        "master mutated by override edit"
    );

    let shot_path = dir.path().join("override_shot.blend");
    shot.frame_set(8).unwrap();
    shot.flush_deferred().unwrap();
    shot.save(&shot_path).unwrap();

    let mut reopened = NativeEngine::open(&shot_path).unwrap();
    reopened.frame_set(8).unwrap();
    reopened.flush_deferred().unwrap();
    let reopened_actor = reopened.find(Kind::Object, "Orbit").unwrap();
    assert_eq!(reopened.value(reopened_actor).unwrap().ptr("id.lib"), 0);
    assert_eq!(
        material_names_on_part(&reopened, &shell),
        vec![Some("ShotVelvet".into())],
        "local mesh material must survive override save/reopen"
    );
    assert_eq!(
        material_names_on_part(&reopened, &fibre),
        vec![Some("ShotVelvet".into())],
        "local curves material must survive override save/reopen"
    );
    let colors = read_color_attribute(&mut reopened, &shell, "shot_mask");
    assert_eq!(colors, rgba);
    assert!((channel_get(&mut reopened, "Orbit", "shift", 4.0).v[0] - 0.8).abs() < 1e-4);
    for frame in 9..=12 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&reopened, &shell),
            vec![Some("ShotVelvet".into())],
            "override material lost after reopen at frame {frame}"
        );
        let colors = read_color_attribute(&mut reopened, &shell, "shot_mask");
        assert_eq!(colors, rgba);
    }
    assert_eq!(std::fs::read(&master_path).unwrap(), master_bytes);
}

#[test]
fn linked_actor_without_override_stays_strictly_bound() {
    let dir = tempfile::tempdir().unwrap();
    let (master_path, master_bytes) = probe_master(dir.path());
    let master_c = c(master_path.to_str().unwrap());

    // --- make_override = 0: strictly bound to master, edits refused, frames reject.
    let mut strict = NativeEngine::new().unwrap();
    on(&mut strict, |s| unsafe {
        let mut ids = [0u32; 16];
        let mut count = 0usize;
        ok(ba_scene_link_asset(
            s,
            master_c.as_ptr(),
            c("Orbit").as_ptr(),
            0,
            ids.as_mut_ptr(),
            ids.len(),
            &mut count,
        ));
        assert!(!ids[..count].is_empty());
    });
    let strict_actor = strict.find(Kind::Object, "Orbit").unwrap();
    assert_ne!(
        strict.value(strict_actor).unwrap().ptr("id.lib"),
        0,
        "strict actor must stay linked"
    );
    let strict_shell = part_object_name(&mut strict, "Orbit", "Shell");
    let strict_fibre = part_object_name(&mut strict, "Orbit", "Fibre");
    let base_frame = strict.frame();
    strict.flush_deferred().unwrap();
    let original_positions = positions(&strict, &strict_shell);
    let original_curve_points = curve_points(&strict, &strict_fibre);
    assert_eq!(
        material_names_on_part(&strict, &strict_shell),
        vec![Some("Probe.Skin".into())]
    );

    let err = strict.frame_set(base_frame + 1).unwrap_err();
    assert!(
        err.message.contains("linked datablock"),
        "strict linked actor frame advance must fail loudly, got: {}",
        err.message
    );

    create_material(&mut strict, "StrictPaint");
    let (status, message) = on(&mut strict, |s| unsafe {
        let object_id = find_object_id(s, &strict_shell);
        let mut mat_id = 0;
        ok(ba_scene_find_material(
            s,
            c("StrictPaint").as_ptr(),
            &mut mat_id,
        ));
        let st = ba_object_clear_materials(s, object_id);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "clear on linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| unsafe {
        let object_id = find_object_id(s, &strict_shell);
        let mut mat_id = 0;
        ok(ba_scene_find_material(
            s,
            c("StrictPaint").as_ptr(),
            &mut mat_id,
        ));
        let st = ba_object_set_material_slot(s, object_id, 0, mat_id);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "slot edit on linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| unsafe {
        let object_id = find_object_id(s, &strict_shell);
        let st = ba_mesh_attr_add(s, object_id, c("sneaky").as_ptr(), 0, 0);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "attr add on linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| {
        let actor_id = find_object_id(s, "Orbit");
        let st = ba_object_set_hidden(s, actor_id, 1);
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "hide on linked actor must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let (status, message) = on(&mut strict, |s| unsafe {
        let actor_c = c("Orbit");
        let frames = [0.0f32, 2.0];
        let values = [[0.0f32; 4]; 2];
        let st = ba_actor_channel_keys(
            s,
            actor_c.as_ptr(),
            c("shift").as_ptr(),
            0,
            frames.as_ptr(),
            values.as_flattened().as_ptr(),
            std::ptr::null(),
            2,
            0,
        );
        (st, last_error_string())
    });
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "channel key on linked actor must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );
    let status = delete_object_named(&mut strict, &strict_fibre);
    let message = last_error_string();
    assert_eq!(
        status,
        BaStatus::InvalidArgument,
        "delete linked part must fail: {message}"
    );
    assert!(
        message.contains("linked datablock"),
        "unexpected error: {message}"
    );

    // The failed frame advance and refused edits never corrupted linked part data.
    strict.frame_set(base_frame).unwrap();
    strict.flush_deferred().unwrap();
    assert_eq!(positions(&strict, &strict_shell), original_positions);
    assert_eq!(curve_points(&strict, &strict_fibre), original_curve_points);
    assert_eq!(
        material_names_on_part(&strict, &strict_shell),
        vec![Some("Probe.Skin".into())]
    );
    assert!(!mesh_attribute_names(&strict, &strict_shell).contains(&"sneaky".to_string()));
    assert_eq!(actor_parts_names(&mut strict, "Orbit").len(), 2);
    assert_eq!(std::fs::read(&master_path).unwrap(), master_bytes);
}

#[test]
fn deleted_part_stays_deleted_and_reemit_recovers_siblings() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    bind_probe(&mut engine, "Hollow", 0, 4, 3);
    let shell = part_object_name(&mut engine, "Hollow", "Shell");
    let fibre = part_object_name(&mut engine, "Hollow", "Fibre");

    key_channel(
        &mut engine,
        "Hollow",
        "omit",
        3,
        &[0.0, 30.0, 32.0],
        &[[0.0; 4]; 3],
        &[0, 1, 0],
    );
    key_channel(
        &mut engine,
        "Hollow",
        "shift",
        0,
        &[0.0, 35.0],
        &[[0.0; 4], [3.5, 0.0, 0.0, 0.0]],
        &[],
    );

    assert_eq!(delete_object_named(&mut engine, &fibre), BaStatus::Ok);
    assert!(engine.find(Kind::Object, &fibre).is_err());
    assert_eq!(
        actor_parts_names(&mut engine, "Hollow"),
        vec![shell.clone()]
    );
    let (status, message) = part_lookup_status(&mut engine, "Hollow", "Fibre");
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(
        message.contains("Hollow") && message.contains("Fibre"),
        "got: {message}"
    );

    let mut previous_x = f32::NAN;
    for frame in 1..=15 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(
            engine.find(Kind::Object, &fibre).is_err(),
            "deleted part resurrected at frame {frame}"
        );
        assert!(
            engine.items(Kind::Curves).is_empty(),
            "deleted curves data recreated at frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &shell),
            vec![Some("Probe.Skin".into())],
            "sibling material changed at frame {frame}"
        );
        let x = positions(&engine, &shell)[0][0];
        if frame > 1 {
            assert!(
                x > previous_x + 0.02,
                "sibling stopped animating at frame {frame}"
            );
        }
        previous_x = x;
    }

    let blend_path = dir.path().join("deleted_part.blend");
    engine.frame_set(15).unwrap();
    engine.flush_deferred().unwrap();
    engine.save(&blend_path).unwrap();
    let mut reopened = NativeEngine::open(&blend_path).unwrap();
    for frame in 16..=25 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert!(
            reopened.find(Kind::Object, &fibre).is_err(),
            "deleted part resurrected after reopen at {frame}"
        );
        assert!(reopened.items(Kind::Curves).is_empty());
        assert!(reopened.find(Kind::Object, &shell).is_ok());
    }

    let shell_obj2 = reopened.find(Kind::Object, &shell).unwrap();
    let shell_data_before_reemit = reopened.ptr(shell_obj2, "data").unwrap().unwrap();
    // Evaluator omits Fibre at frame 31: deletion note clears without creating anything.
    reopened.frame_set(31).unwrap();
    reopened.flush_deferred().unwrap();
    assert!(reopened.find(Kind::Object, &fibre).is_err());
    assert!(reopened.items(Kind::Curves).is_empty());

    // Evaluator sends Fibre again at frame 32: it returns while Shell stays intact.
    reopened.frame_set(32).unwrap();
    reopened.flush_deferred().unwrap();
    assert!(reopened.find(Kind::Object, &fibre).is_ok());
    let shell_obj3 = reopened.find(Kind::Object, &shell).unwrap();
    assert_eq!(
        reopened.ptr(shell_obj3, "data").unwrap().unwrap(),
        shell_data_before_reemit
    );
    assert_eq!(actor_parts_names(&mut reopened, "Hollow").len(), 2);
    assert_eq!(
        material_names_on_part(&reopened, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert_eq!(
        material_names_on_part(&reopened, &fibre),
        vec![Some("Probe.Hair".into())]
    );
    assert_eq!(curve_points(&reopened, &fibre).len(), 4 * 3 * 3);
    assert!(mesh_attribute_names(&reopened, &shell).contains(&"frame_w".to_string()));

    for frame in 33..=36 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert!(reopened.find(Kind::Object, &fibre).is_ok());
        assert!(reopened.find(Kind::Object, &shell).is_ok());
        assert_eq!(
            reopened
                .ptr(reopened.find(Kind::Object, &shell).unwrap(), "data")
                .unwrap()
                .unwrap(),
            shell_data_before_reemit
        );
    }
}

#[test]
fn actor_hide_show_delete_and_snapshot_undo_exact() {
    let mut engine = NativeEngine::new().unwrap();
    let baseline_objects = engine.items(Kind::Object).len();
    let baseline_meshes = engine.items(Kind::Mesh).len();
    let baseline_curves = engine.items(Kind::Curves).len();
    let baseline_materials = engine.items(Kind::Material).len();

    bind_probe(&mut engine, "Stage", 0, 4, 2);
    let shell = part_object_name(&mut engine, "Stage", "Shell");
    let fibre = part_object_name(&mut engine, "Stage", "Fibre");
    key_channel(
        &mut engine,
        "Stage",
        "shift",
        0,
        &[0.0, 10.0],
        &[[0.0; 4], [1.0, 0.0, 0.0, 0.0]],
        &[],
    );

    // Scene hides Fibre by hand, then actor hides; showing actor must leave Fibre hidden.
    set_flags_both(&mut engine, &fibre, true);
    set_flags_both(&mut engine, "Stage", true);
    assert!(object_hidden(&mut engine, "Stage"));
    assert!(object_hidden(&mut engine, &shell));
    assert!(object_hidden(&mut engine, &fibre));
    for frame in 1..=4 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(object_hidden(&mut engine, "Stage"));
        assert!(object_hidden(&mut engine, &shell));
        assert!(object_hidden(&mut engine, &fibre));
    }
    set_flags_both(&mut engine, "Stage", false);
    assert!(!object_hidden(&mut engine, "Stage"));
    assert!(!object_hidden(&mut engine, &shell));
    assert!(
        object_hidden(&mut engine, &fibre),
        "manually hidden part must stay hidden"
    );
    for frame in 5..=6 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(!object_hidden(&mut engine, &shell));
        assert!(object_hidden(&mut engine, &fibre));
    }
    set_flags_both(&mut engine, &fibre, false);
    assert!(!object_hidden(&mut engine, &fibre));

    engine.frame_set(6).unwrap();
    engine.flush_deferred().unwrap();
    let shell_obj = engine.find(Kind::Object, &shell).unwrap();
    let shell_data_pre = engine.ptr(shell_obj, "data").unwrap().unwrap();
    let shell_geo_pre = positions(&engine, &shell);
    let fibre_geo_pre = curve_points(&engine, &fibre);
    let stage_obj = engine.find(Kind::Object, "Stage").unwrap();

    // Undo a material swap plus an added attribute across a frame scrub.
    let saved = engine.exact_save().to_vec();
    let checkpoint = engine.checkpoint();
    create_material(&mut engine, "UndoPaint");
    assign_material_to_part(&mut engine, &shell, "UndoPaint");
    let rgba = vec![0.5f32; 9 * 4];
    set_color_attribute(&mut engine, &shell, "undo_attr", &rgba);
    engine.frame_set(7).unwrap();
    engine.flush_deferred().unwrap();
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("UndoPaint".into())]
    );
    engine.restore(&checkpoint).unwrap();
    assert_eq!(engine.exact_save(), saved);
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert!(!mesh_attribute_names(&engine, &shell).contains(&"undo_attr".to_string()));
    assert!(engine.find(Kind::Material, "UndoPaint").is_err());
    assert_eq!(positions(&engine, &shell), shell_geo_pre);
    assert_eq!(curve_points(&engine, &fibre), fibre_geo_pre);

    // Undo a hide/shown mutation and frame advance.
    let saved_hide = engine.exact_save().to_vec();
    let cp_hide = engine.checkpoint();
    set_flags_both(&mut engine, "Stage", true);
    engine.frame_set(8).unwrap();
    engine.flush_deferred().unwrap();
    assert!(object_hidden(&mut engine, &shell));
    engine.restore(&cp_hide).unwrap();
    assert_eq!(engine.exact_save(), saved_hide);
    assert!(!object_hidden(&mut engine, "Stage"));
    assert!(!object_hidden(&mut engine, &shell));
    assert!(!object_hidden(&mut engine, &fibre));
    assert_eq!(positions(&engine, &shell), shell_geo_pre);

    // Undo whole-actor deletion; deletion removes parts and actor-made materials cleanly.
    let saved_delete = engine.exact_save().to_vec();
    let cp_delete = engine.checkpoint();
    assert_eq!(delete_object_named(&mut engine, "Stage"), BaStatus::Ok);
    assert!(engine.find(Kind::Object, "Stage").is_err());
    assert!(engine.find(Kind::Object, &shell).is_err());
    assert!(engine.find(Kind::Object, &fibre).is_err());
    assert!(
        engine.value(stage_obj).is_err(),
        "actor handle must be removed"
    );
    assert!(
        engine.value(shell_data_pre).is_err(),
        "part data handle must be removed"
    );
    assert_eq!(engine.items(Kind::Object).len(), baseline_objects);
    assert_eq!(engine.items(Kind::Mesh).len(), baseline_meshes);
    assert_eq!(engine.items(Kind::Curves).len(), baseline_curves);
    assert_eq!(engine.items(Kind::Material).len(), baseline_materials);
    assert!(engine.find(Kind::Material, "Probe.Skin").is_err());
    assert!(engine.find(Kind::Material, "Probe.Hair").is_err());
    assert!(bound_entities(&engine).iter().all(|name| name != "Stage"));
    let rebuilt = ba_core::scene::rebuild(&engine.snapshot()).unwrap();
    assert!(
        rebuilt
            .entities
            .values()
            .all(|e| !e.name.starts_with(b"Stage"))
    );
    let count_code = |engine: &NativeEngine, code: &str| engine.document().ids(code).count();
    let before_purge: Vec<(&str, usize)> = ["OB", "ME", "CV", "MA"]
        .into_iter()
        .map(|code| (code, count_code(&engine, code)))
        .collect();
    let actions_before = count_code(&engine, "AC");
    let removed = on(&mut engine, |s| {
        let mut removed = u32::MAX;
        unsafe { ok(ba_scene_purge_orphans(s, &mut removed)) };
        removed
    });
    for (code, before) in &before_purge {
        assert_eq!(
            count_code(&engine, code),
            *before,
            "deleting the actor left an orphan {code} datablock"
        );
    }
    let actions_after = count_code(&engine, "AC");
    assert_eq!(
        actions_before.saturating_sub(actions_after),
        removed as usize,
        "only the keyed action may be left for purge, got {removed} removed"
    );

    engine.restore(&cp_delete).unwrap();
    assert_eq!(engine.exact_save(), saved_delete);
    assert!(engine.find(Kind::Object, "Stage").is_ok());
    assert!(engine.find(Kind::Object, &shell).is_ok());
    assert!(engine.find(Kind::Object, &fibre).is_ok());
    assert!(bound_entities(&engine).iter().any(|name| name == "Stage"));
    assert_eq!(actor_parts_names(&mut engine, "Stage").len(), 2);
    assert_eq!(
        material_names_on_part(&engine, &shell),
        vec![Some("Probe.Skin".into())]
    );
    assert_eq!(
        material_names_on_part(&engine, &fibre),
        vec![Some("Probe.Hair".into())]
    );
    assert_eq!(positions(&engine, &shell), shell_geo_pre);
    assert_eq!(curve_points(&engine, &fibre), fibre_geo_pre);
    engine.frame_set(7).unwrap();
    engine.flush_deferred().unwrap();
    assert_ne!(positions(&engine, &shell), shell_geo_pre);
}

#[test]
fn multi_actor_isolation_boundaries_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = NativeEngine::new().unwrap();
    bind_probe(&mut engine, "Alpha", 0, 4, 3);
    bind_probe(&mut engine, "Beta", 0, 4, 3);
    let alpha_shell = part_object_name(&mut engine, "Alpha", "Shell");
    let alpha_fibre = part_object_name(&mut engine, "Alpha", "Fibre");
    let beta_shell = part_object_name(&mut engine, "Beta", "Shell");
    let beta_fibre = part_object_name(&mut engine, "Beta", "Fibre");
    assert_ne!(alpha_shell, beta_shell);
    assert_ne!(alpha_fibre, beta_fibre);

    key_channel(
        &mut engine,
        "Alpha",
        "shift",
        0,
        &[0.0, 12.0],
        &[[0.0; 4], [2.0, 0.0, 0.0, 0.0]],
        &[],
    );
    key_channel(
        &mut engine,
        "Beta",
        "shift",
        0,
        &[0.0, 12.0],
        &[[0.0; 4], [-2.0, 0.0, 0.0, 0.0]],
        &[],
    );

    create_material(&mut engine, "AlphaOnly");
    assign_material_to_part(&mut engine, &alpha_shell, "AlphaOnly");
    let mut alpha_rgba = Vec::with_capacity(9 * 4);
    for i in 0..9 {
        alpha_rgba.extend_from_slice(&[0.9, 0.1 + i as f32 * 0.04, 0.2, 1.0]);
    }
    set_color_attribute(&mut engine, &alpha_shell, "alpha_mask", &alpha_rgba);
    assert_eq!(delete_object_named(&mut engine, &alpha_fibre), BaStatus::Ok);
    set_flags_both(&mut engine, "Beta", true);

    let mut previous_alpha = f32::NAN;
    let mut previous_beta = f32::NAN;
    for frame in 0..=12 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();

        // Interleaved edits while frames advance.
        if frame == 2 {
            create_material(&mut engine, "BetaPaint");
            assign_material_to_part(&mut engine, &beta_fibre, "BetaPaint");
        }
        if frame == 4 {
            set_hidden(&mut engine, &alpha_shell, true); // intentionally hidden by scene
        }
        if frame == 5 {
            set_hidden(&mut engine, &alpha_shell, false);
        }

        assert!(
            engine.find(Kind::Object, &alpha_fibre).is_err(),
            "Alpha deletion leaked frame {frame}"
        );
        assert!(
            engine.find(Kind::Object, &beta_fibre).is_ok(),
            "Alpha deletion affected Beta frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &alpha_shell),
            vec![Some("AlphaOnly".into())],
            "Alpha material changed frame {frame}"
        );
        assert_eq!(
            material_names_on_part(&engine, &beta_shell),
            vec![Some("Probe.Skin".into())],
            "Beta material contaminated frame {frame}"
        );
        let expected_beta_fibre = if frame >= 2 {
            "BetaPaint"
        } else {
            "Probe.Hair"
        };
        assert_eq!(
            material_names_on_part(&engine, &beta_fibre),
            vec![Some(expected_beta_fibre.into())],
            "Beta fibre material wrong frame {frame}"
        );
        assert!(!mesh_attribute_names(&engine, &beta_shell).contains(&"alpha_mask".to_string()));
        assert_eq!(
            read_color_attribute(&mut engine, &alpha_shell, "alpha_mask"),
            alpha_rgba
        );

        assert!(
            object_hidden(&mut engine, "Beta"),
            "Beta must stay hidden frame {frame}"
        );
        assert!(object_hidden(&mut engine, &beta_shell));
        assert!(object_hidden(&mut engine, &beta_fibre));
        assert!(!object_hidden(&mut engine, "Alpha"));
        let alpha_hidden_expected = frame == 4;
        assert_eq!(
            object_hidden(&mut engine, &alpha_shell),
            alpha_hidden_expected
        );

        let alpha_x = positions(&engine, &alpha_shell)
            .iter()
            .map(|p| p[0])
            .fold(f32::MIN, f32::max);
        let beta_x = positions(&engine, &beta_shell)
            .iter()
            .map(|p| p[0])
            .fold(f32::MIN, f32::max);
        if frame > 0 {
            assert!(
                alpha_x > previous_alpha,
                "Alpha did not move right frame {frame}"
            );
            assert!(
                beta_x < previous_beta,
                "Beta did not move left frame {frame}"
            );
            assert!(
                alpha_x - beta_x > 0.15 * frame as f32,
                "actors collapsed frame {frame}"
            );
        }
        previous_alpha = alpha_x;
        previous_beta = beta_x;
    }
    let read_alpha = positions(&engine, &alpha_shell)
        .iter()
        .map(|p| p[0])
        .fold(f32::MIN, f32::max);
    let read_beta = positions(&engine, &beta_shell)
        .iter()
        .map(|p| p[0])
        .fold(f32::MIN, f32::max);
    assert!(
        read_alpha - read_beta > 3.0,
        "opposing shifts must separate actors"
    );

    // Save/reopen keeps both actors' independent local edits.
    let blend_path = dir.path().join("multi_actor.blend");
    engine.frame_set(12).unwrap();
    engine.flush_deferred().unwrap();
    engine.save(&blend_path).unwrap();
    let mut reopened = NativeEngine::open(&blend_path).unwrap();
    reopened.frame_set(12).unwrap();
    reopened.flush_deferred().unwrap();
    assert!(reopened.find(Kind::Object, &alpha_fibre).is_err());
    assert!(reopened.find(Kind::Object, &beta_fibre).is_ok());
    assert_eq!(
        material_names_on_part(&reopened, &alpha_shell),
        vec![Some("AlphaOnly".into())]
    );
    assert_eq!(
        material_names_on_part(&reopened, &beta_fibre),
        vec![Some("BetaPaint".into())]
    );
    assert_eq!(
        read_color_attribute(&mut reopened, &alpha_shell, "alpha_mask"),
        alpha_rgba
    );
    assert!(object_hidden(&mut reopened, "Beta"));
    for frame in 13..=16 {
        reopened.frame_set(frame).unwrap();
        reopened.flush_deferred().unwrap();
        assert_eq!(
            material_names_on_part(&reopened, &alpha_shell),
            vec![Some("AlphaOnly".into())]
        );
        assert_eq!(
            material_names_on_part(&reopened, &beta_fibre),
            vec![Some("BetaPaint".into())]
        );
        assert!(object_hidden(&mut reopened, "Beta"));
        assert!(!object_hidden(&mut reopened, "Alpha"));
    }

    // Empty/0-part actor: no part objects, no crash across frames, recovers on state change.
    bind_probe(&mut engine, "Void", 1, 4, 3);
    assert!(engine.find(Kind::Object, "Void").is_ok());
    assert!(actor_parts_names(&mut engine, "Void").is_empty());
    let (status, message) = part_lookup_status(&mut engine, "Void", "Shell");
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(
        message.contains("Void") && message.contains("Shell"),
        "got: {message}"
    );
    for frame in 13..=16 {
        engine.frame_set(frame).unwrap();
        engine.flush_deferred().unwrap();
        assert!(engine.find(Kind::Object, "Void.Shell").is_err());
        assert!(engine.find(Kind::Object, "Void.Fibre").is_err());
        assert!(actor_parts_names(&mut engine, "Void").is_empty());
    }
    let void_blend = dir.path().join("void.blend");
    engine.save(&void_blend).unwrap();
    let mut void_reopen = NativeEngine::open(&void_blend).unwrap();
    void_reopen.frame_set(16).unwrap();
    void_reopen.flush_deferred().unwrap();
    assert!(actor_parts_names(&mut void_reopen, "Void").is_empty());
    update_probe_state(&mut void_reopen, "Void", 0, 2, 3);
    void_reopen.frame_set(16).unwrap();
    void_reopen.flush_deferred().unwrap();
    assert_eq!(actor_parts_names(&mut void_reopen, "Void").len(), 2);
    assert_eq!(curve_points(&void_reopen, "Void.Fibre").len(), 2 * 3 * 3);

    // Unbinding an empty actor removes its binding but leaves the host object.
    bind_probe(&mut engine, "Void2", 1, 4, 3);
    on(&mut engine, |s| {
        ok(unsafe { ba_actor_unbind(s, c("Void2").as_ptr(), 0) });
    });
    assert!(engine.find(Kind::Object, "Void2").is_ok());
    let (status, message) = on(&mut engine, |s| unsafe {
        let mut ids = [0u32; 4];
        let mut n = 0;
        let st = ba_actor_parts(s, c("Void2").as_ptr(), ids.as_mut_ptr(), ids.len(), &mut n);
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("Void2"), "got: {message}");

    // Unknown actor / part / channel errors are loud and do not mutate the scene.
    let (status, message) = part_lookup_status(&mut engine, "Ghost", "Shell");
    assert_eq!(status, BaStatus::InvalidArgument, "{message}");
    assert!(message.contains("Ghost"), "{message}");
    let (status, message) = on(&mut engine, |s| unsafe {
        let mut ids = [0u32; 4];
        let mut n = 0;
        let st = ba_actor_parts(s, c("Ghost").as_ptr(), ids.as_mut_ptr(), ids.len(), &mut n);
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("Ghost"), "got: {message}");
    let (status, message) = on(&mut engine, |s| unsafe {
        let st = ba_actor_bind(
            s,
            c("").as_ptr(),
            PROBE_EVAL,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
        );
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("empty"), "got: {message}");
    let (status, message) = on(&mut engine, |s| unsafe {
        let frames = [0.0f32];
        let values = [[0.0f32; 4]];
        let st = ba_actor_channel_keys(
            s,
            c("Alpha").as_ptr(),
            c("bogus_channel").as_ptr(),
            0,
            frames.as_ptr(),
            values.as_flattened().as_ptr(),
            std::ptr::null(),
            1,
            0,
        );
        (st, last_error_string())
    });
    assert_eq!(status, BaStatus::InvalidArgument);
    assert!(message.contains("bogus_channel"), "got: {message}");
    for valid in ["shift", "bend", "omit", "hide_shell"] {
        assert!(
            message.contains(valid),
            "valid channel {valid} missing from: {message}"
        );
    }
}
