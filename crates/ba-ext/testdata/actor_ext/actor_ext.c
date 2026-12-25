/* actor_ext.c — generic test extension for bound actors ("baku.test_actor").
 *
 * A quad sphere that leans with the "sway" channel, covered in tapered strands
 * that follow it. Covers BEV2 version 3 (quads, two material slots, UVs, named
 * attributes, topology reuse, subdivision, strands), actor setup building shader
 * graphs through the host API, every channel kind and one library.
 *
 * State, 16 bytes little-endian: u32 magic, u32 strands, u32 keys per strand,
 * f32 strand length.
 */
#include "baku.h"
#include "ba_ext_write.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define STATE_MAGIC 0x314C4146u
#define RINGS 24u
#define SECTORS 48u

typedef struct {
    uint32_t magic, strands, keys;
    float length;
} State;

static const BaHostApi *HOST;
static char ROOT[4096];

static int parse(const uint8_t *p, size_t n, State *s) {
    if (!p || n != sizeof *s) return BA_EXT_ERR_VALIDATION;
    memcpy(s, p, sizeof *s);
    if (s->magic != STATE_MAGIC || s->keys < 2 || s->strands == 0 || !(s->length > 0.0f) ||
        !isfinite(s->length) || s->strands > UINT32_MAX / 4 / s->keys)
        return BA_EXT_ERR_VALIDATION;
    return BA_EXT_OK;
}
static int32_t put_state(BaExtBuffer *out, const State *s) {
    BaWriter w = ba_writer(out);
    ba_w_bytes(&w, s, sizeof *s);
    return w.status;
}
static int32_t default_state(void *ctx, BaExtBuffer *out) {
    (void)ctx;
    const State s = {STATE_MAGIC, 200, 6, 0.35f};
    return put_state(out, &s);
}
static int32_t validate(void *ctx, const uint8_t *p, size_t n) {
    State s;
    (void)ctx;
    return parse(p, n, &s);
}

static float hash01(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}
/* Lean along X, stronger with height, and turn by a quaternion. */
static void place(const float in[3], float sway, const float q[4], float out[3]) {
    const float h = in[2] + 1.0f;
    const float p[3] = {in[0] + sway * h * h * 0.25f, in[1], in[2]};
    const float t[3] = {2 * (q[1] * p[2] - q[2] * p[1]), 2 * (q[2] * p[0] - q[0] * p[2]),
                        2 * (q[0] * p[1] - q[1] * p[0])};
    out[0] = p[0] + q[3] * t[0] + q[1] * t[2] - q[2] * t[1];
    out[1] = p[1] + q[3] * t[1] + q[2] * t[0] - q[0] * t[2];
    out[2] = p[2] + q[3] * t[2] + q[0] * t[1] - q[1] * t[0];
}

static int32_t eval(void *ctx, const uint8_t *slot, size_t slot_len, float frame,
                    const uint8_t *in, size_t in_len, BaExtBuffer *out) {
    (void)ctx;
    State s;
    int32_t status = parse(slot, slot_len, &s);
    if (status != BA_EXT_OK) return status;
    if (!isfinite(frame)) return BA_EXT_ERR_INVALID_ARG;
    float sway = 0.0f, q[4] = {0, 0, 0, 1}, clip = 0.0f;
    uint32_t channels = 0;
    const BaExtChannelValue *c = ba_inputs_channels(in, in_len, &channels);
    if (channels >= 4) {
        sway = c[0].v[0];
        memcpy(q, c[1].v, sizeof q);
        clip = c[2].id == 1 ? 0.2f * sinf(6.2831853f * c[2].v[0]) * c[2].v[2] : 0.0f;
    }
    sway += clip;

    const uint32_t verts = (RINGS - 1) * SECTORS + 2, quads = (RINGS - 2) * SECTORS;
    const uint32_t faces = quads + 2 * SECTORS, corners = quads * 4 + 2 * SECTORS * 3;
    const uint32_t points = s.strands * s.keys;
    float *position = malloc(sizeof(float) * 3 * verts), *height = malloc(sizeof(float) * verts);
    uint32_t *index = malloc(sizeof(uint32_t) * 4 * faces), *slots = malloc(sizeof(uint32_t) * faces);
    float *uv = malloc(sizeof(float) * 2 * corners);
    float *key = malloc(sizeof(float) * 3 * (size_t)points), *radius = malloc(sizeof(float) * points);
    uint32_t *offset = malloc(sizeof(uint32_t) * ((size_t)s.strands + 1));
    float *root = malloc(sizeof(float) * 2 * s.strands), *tint = malloc(sizeof(float) * 4 * s.strands);
    float *along = malloc(sizeof(float) * points);
    if (!position || !height || !index || !slots || !uv || !key || !radius || !offset || !root ||
        !tint || !along) {
        status = BA_EXT_ERR_ENGINE;
        goto done;
    }
    for (uint32_t v = 0; v < verts; ++v) {
        float p[3] = {0, 0, v == 0 ? 1.0f : -1.0f};
        if (v > 0 && v + 1 < verts) {
            const float a = 3.14159265f * (float)((v - 1) / SECTORS + 1) / RINGS;
            const float b = 6.2831853f * (float)((v - 1) % SECTORS) / SECTORS;
            p[0] = sinf(a) * cosf(b); p[1] = sinf(a) * sinf(b); p[2] = cosf(a);
        }
        height[v] = p[2] * 0.5f + 0.5f;
        place(p, sway, q, position + 3 * v);
    }
    uint32_t f = 0, u = 0;
    for (uint32_t r = 0; r < RINGS; ++r)
        for (uint32_t k = 0; k < SECTORS; ++k, ++f) {
            const uint32_t n = (k + 1) % SECTORS;
            const uint32_t a = 1 + (r - 1) * SECTORS, b = 1 + r * SECTORS;
            const float u0 = (float)k / SECTORS, u1 = (float)(k + 1) / SECTORS;
            const float v0 = 1.0f - (float)r / RINGS, v1 = 1.0f - (float)(r + 1) / RINGS;
            uint32_t *i = index + 4 * f;
            slots[f] = r * 2 >= RINGS;
            if (r == 0) {
                i[0] = 0; i[1] = b + k; i[2] = b + n; i[3] = UINT32_MAX;
                const float t[6] = {(u0 + u1) * 0.5f, v0, u0, v1, u1, v1};
                memcpy(uv + u, t, sizeof t); u += 6;
            } else if (r + 1 == RINGS) {
                i[0] = a + k; i[1] = verts - 1; i[2] = a + n; i[3] = UINT32_MAX;
                const float t[6] = {u0, v0, (u0 + u1) * 0.5f, v1, u1, v0};
                memcpy(uv + u, t, sizeof t); u += 6;
            } else {
                i[0] = a + k; i[1] = b + k; i[2] = b + n; i[3] = a + n;
                const float t[8] = {u0, v0, u0, v1, u1, v1, u1, v0};
                memcpy(uv + u, t, sizeof t); u += 8;
            }
        }
    offset[0] = 0;
    for (uint32_t i = 0; i < s.strands; ++i) {
        const float z = 1.0f - 1.15f * ((float)i + 0.5f) / (float)s.strands;
        const float b = 2.39996323f * (float)i, w = sqrtf(1.0f - z * z);
        const float n[3] = {w * cosf(b), w * sinf(b), z};
        const float grain = hash01(i), curl = 6.2831853f * hash01(i + 77777u);
        root[2 * i] = fmodf(b / 6.2831853f, 1.0f);
        root[2 * i + 1] = acosf(-z) / 3.14159265f;
        const float g = 0.6f + 0.4f * grain;
        const float rgba[4] = {g, g * 0.8f, g * 0.6f, 1.0f};
        memcpy(tint + 4 * i, rgba, sizeof rgba);
        for (uint32_t k = 0; k < s.keys; ++k) {
            const uint32_t at = i * s.keys + k;
            const float t = (float)k / (float)(s.keys - 1);
            const float len = s.length * (0.75f + 0.5f * grain) * t;
            const float bend = 0.09f * t * t;
            const float p[3] = {n[0] * (1.0f + len) + bend * cosf(curl + 4.0f * t),
                                n[1] * (1.0f + len) + bend * sinf(curl + 4.0f * t),
                                n[2] * (1.0f + len) - 0.35f * len * t};
            place(p, sway, q, key + 3 * at);
            radius[at] = 0.0022f * (1.0f - 0.97f * t);
            along[at] = t;
        }
        offset[i + 1] = (i + 1) * s.keys;
    }

    BaWriter w = ba_writer(out);
    ba_eval_begin(&w, 0);
    const uint64_t body_hash = ba_ext_hash64("body.v1");
    const int body_held = ba_inputs_resident(in, in_len, body_hash);
    const char *const materials[2] = {"TestActor.Top", "TestActor.Base"};
    const BaEvalUv layer = {"UVMap", uv};
    const BaEvalAttribute body_attribute = {"height", BA_EVAL_DOMAIN_POINT, 1, height};
    BaEvalMesh body;
    memset(&body, 0, sizeof body);
    body.name = "Body";
    body.flags = BA_EVAL_MESH_QUADS | BA_EVAL_MESH_COLLIDER | (body_held ? 0 : BA_EVAL_MESH_TOPOLOGY);
    body.topology_hash = body_hash;
    body.vertex_count = verts; body.face_count = faces; body.corner_count = corners;
    body.positions = position; body.indices = index; body.face_slots = slots;
    body.materials = materials; body.material_count = 2;
    body.uvs = &layer; body.uv_count = 1;
    body.attributes = &body_attribute; body.attribute_count = 1;
    body.subdiv_render = 1;
    body.color[0] = body.color[1] = body.color[2] = body.color[3] = 255;
    body.roughness = 0.5f;
    ba_eval_mesh(&w, &body);

    char label[96];
    snprintf(label, sizeof label, "strands.v1.%u.%u", s.strands, s.keys);
    const uint64_t strand_hash = ba_ext_hash64(label);
    const int strands_held = ba_inputs_resident(in, in_len, strand_hash);
    const BaEvalAttribute strand_attributes[2] = {{"tint", BA_EVAL_DOMAIN_STRAND, 4, tint},
                                                  {"along", BA_EVAL_DOMAIN_POINT, 1, along}};
    const BaEvalSim sim = {.kind = BA_EVAL_SIM_STRANDS, .stiffness = 0.6f, .damping = 0.4f,
        .gravity = 1.0f, .thickness = 0.004f, .friction = 0.4f, .mass = 1300.0f};
    BaEvalCurves hair;
    memset(&hair, 0, sizeof hair);
    hair.name = "Strands";
    hair.flags = BA_EVAL_CURVES_SURFACE_UV | (strands_held ? 0 : BA_EVAL_CURVES_TOPOLOGY);
    hair.topology_hash = strand_hash;
    hair.point_count = points; hair.strand_count = s.strands;
    hair.positions = key; hair.radii = radius; hair.offsets = offset; hair.surface_uv = root;
    hair.material = "TestActor.Strands";
    hair.attributes = strand_attributes; hair.attribute_count = 2;
    hair.sim = &sim;
    ba_eval_curves(&w, &hair);

    const float head[3] = {0, 0, -1}, tail[3] = {0, 0, 1};
    const float world[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    ba_eval_bone(&w, "root", -1, head, tail, world);
    ba_eval_metric(&w, "strands", (float)s.strands);
    ba_eval_metric(&w, "topology_sent", (float)(!body_held + !strands_held));
    status = ba_eval_end(&w, 0, NULL, 0);
done:
    free(position); free(height); free(index); free(slots); free(uv); free(key);
    free(radius); free(offset); free(root); free(tint); free(along);
    return status;
}

static int find_material(BaScene scene, const char *name, uint32_t *id) {
    uint32_t ids[512];
    size_t n = 0;
    if (HOST->scene_materials(scene, ids, 512, &n) != BA_OK) return 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t text[256];
        size_t len = 0;
        if (HOST->material_name(scene, ids[i], text, sizeof text, &len) == BA_OK &&
            len == strlen(name) && memcmp(text, name, len) == 0) {
            *id = ids[i];
            return 1;
        }
    }
    return 0;
}
static int32_t surface(BaScene scene, const char *name, float r, float g, float b) {
    BaPbr pbr;
    uint32_t mat = 0;
    if (find_material(scene, name, &mat)) return BA_EXT_OK;
    memset(&pbr, 0, sizeof pbr);
    pbr.base_color[0] = r; pbr.base_color[1] = g; pbr.base_color[2] = b;
    pbr.roughness = 0.45f; pbr.ior = 1.45f; pbr.specular = 0.5f;
    return HOST->scene_pbr(scene, name, &pbr, &mat);
}
/* Chiang hair with its colour from the per-strand "tint" attribute. */
static int32_t strands_material(BaScene scene) {
    uint32_t mat = 0, hair = 0, tint = 0;
    if (find_material(scene, "TestActor.Strands", &mat)) return BA_EXT_OK;
    BaPbr pbr;
    memset(&pbr, 0, sizeof pbr);
    pbr.base_color[0] = pbr.base_color[1] = pbr.base_color[2] = 0.2f;
    pbr.roughness = 0.5f; pbr.ior = 1.55f;
    int32_t st = HOST->scene_pbr(scene, "TestActor.Strands", &pbr, &mat);
    if (st == BA_OK) st = HOST->shader_node_add(scene, mat, "principled_hair", &hair);
    if (st == BA_OK) st = HOST->shader_set_str(scene, mat, hair, "parametrization", "Direct coloring");
    if (st == BA_OK) st = HOST->shader_set_float(scene, mat, hair, "roughness", 0.25f);
    if (st == BA_OK) st = HOST->shader_set_float(scene, mat, hair, "radial_roughness", 0.3f);
    if (st == BA_OK) st = HOST->shader_set_float(scene, mat, hair, "random_roughness", 0.3f);
    if (st == BA_OK) st = HOST->shader_node_add(scene, mat, "attribute", &tint);
    if (st == BA_OK) st = HOST->shader_set_str(scene, mat, tint, "attribute", "tint");
    if (st == BA_OK) st = HOST->shader_link(scene, mat, tint, "color", hair, "color");
    if (st == BA_OK) st = HOST->shader_link(scene, mat, hair, "BSDF", 0, "surface");
    return st;
}
static int32_t setup(void *ctx, uint64_t scene, const char *entity, const uint8_t *slot, size_t n) {
    State s;
    (void)ctx; (void)entity;
    if (!HOST) return BA_EXT_ERR_INVALID_HANDLE;
    int32_t st = parse(slot, n, &s);
    if (st == BA_EXT_OK) st = surface(scene, "TestActor.Top", 0.55f, 0.22f, 0.12f);
    if (st == BA_EXT_OK) st = surface(scene, "TestActor.Base", 0.12f, 0.16f, 0.22f);
    if (st == BA_EXT_OK) st = strands_material(scene);
    return st;
}

static int32_t list(void *ctx, BaExtBuffer *out) {
    static const char *const items[3][3] = {{"rest", "Rest", "Still"},
                                            {"lean", "Lean", "Still"},
                                            {"long", "Long strands", "Shape"}};
    const uint8_t pixel[4] = {200, 120, 60, 255};
    BaWriter w = ba_writer(out);
    (void)ctx;
    ba_w_u32(&w, BA_EXT_MAGIC_LIBRARY_V1);
    ba_w_u32(&w, 1);
    ba_w_u32(&w, 3);
    for (int i = 0; i < 3; ++i) {
        ba_w_record(&w);
        for (int k = 0; k < 3; ++k) ba_w_str(&w, items[i][k]);
        ba_w_u32(&w, 1);
        ba_w_str(&w, "test");
        ba_w_u32(&w, 2);
        ba_w_u32(&w, 1);
        ba_w_u32(&w, 1);
        ba_w_u32(&w, 4);
        ba_w_bytes(&w, pixel, 4);
        ba_w_record_end(&w);
    }
    return w.status;
}
static int32_t apply(void *ctx, const char *item, const uint8_t *slot, size_t n, BaExtBuffer *out) {
    State s;
    BaWriter w = ba_writer(out);
    const int longer = strcmp(item, "long") == 0, lean = strcmp(item, "lean") == 0;
    (void)ctx;
    if (!longer && !lean && strcmp(item, "rest") != 0) return BA_EXT_ERR_NOT_FOUND;
    const int32_t st = parse(slot, n, &s);
    if (st != BA_EXT_OK) return st;
    s.length *= 1.5f;
    ba_w_u32(&w, BA_EXT_MAGIC_APPLY_V1);
    ba_w_u32(&w, longer ? 0x00010001u : 1u);
    ba_w_u32(&w, longer ? (uint32_t)sizeof s : 0);
    ba_w_u32(&w, longer ? 0 : 1);
    if (longer) ba_w_bytes(&w, &s, sizeof s);
    else {
        const float v[4] = {lean ? 0.8f : 0.0f, 0, 0, 0};
        ba_w_record(&w);
        ba_w_str(&w, "sway");
        ba_w_u32(&w, BA_CHANNEL_FLOAT);
        ba_w_bytes(&w, v, sizeof v);
        ba_w_u32(&w, 0);
        ba_w_record_end(&w);
    }
    return w.status;
}
static int32_t op_root(void *ctx, uint64_t scene, const uint8_t *req, size_t n, BaExtBuffer *out) {
    BaWriter w = ba_writer(out);
    (void)ctx; (void)scene; (void)req; (void)n;
    ba_w_bytes(&w, ROOT, strlen(ROOT));
    return w.status;
}

/* How often it ran, in a reply of 5000 bytes. */
static int32_t op_count(void *ctx, uint64_t scene, const uint8_t *req, size_t n, BaExtBuffer *out) {
    static uint32_t runs;
    static const uint8_t rest[4996];
    BaWriter w = ba_writer(out);
    (void)ctx; (void)scene; (void)req; (void)n;
    ba_w_u32(&w, ++runs);
    ba_w_bytes(&w, rest, sizeof rest);
    return w.status;
}

static const BaExtOpDesc OPS[] = {
    {"baku.test_actor.root", "Package root", 0, 0, 0, 0, op_root},
    {"baku.test_actor.count", "Runs so far", 0, 0, 0, 0, op_count}};
static const BaExtStateSlotDesc SLOTS[] = {
    {"baku.test_actor.v1", STATE_MAGIC, 1, sizeof(State), 0, default_state, validate, NULL}};
static const BaExtEvaluatorDesc EVALS[] = {
    {"baku.test_actor.eval", "baku.test_actor.v1", BA_EXT_EVAL_OUTPUTS_MESH, 0, eval}};
static const BaExtChannelDesc CHANNELS[] = {
    {"sway", BA_CHANNEL_FLOAT, 0, {0, 0, 0, 0}, -2, 2},
    {"turn", BA_CHANNEL_QUAT, 0, {0, 0, 0, 1}, 0, 0},
    {"wave", BA_CHANNEL_CLIP, 0, {0, 0, 1, 0}, 0, 0},
    {"mode", BA_CHANNEL_INT, 0, {0, 0, 0, 0}, 0, 0}};
static const BaExtActorDesc ACTORS[] = {
    {sizeof(BaExtActorDesc), 0, "baku.test_actor.eval", CHANNELS, 4, setup}};
static const BaExtLibraryDesc LIBRARIES[] = {{sizeof(BaExtLibraryDesc), 0, "baku.test_actor.poses",
                                              "Test poses", "baku.test_actor.v1", list, apply}};
static const BaExtDescriptor DESC = {
    .abi_version = BA_EXT_ABI_VERSION,
    .struct_size = sizeof(BaExtDescriptor),
    .ext_id = "baku.test_actor",
    .version = "1.0.0",
    .name = "Test actor",
    .summary = "Leaning sphere with strands",
    .ops = OPS, .op_count = 2,
    .state_slots = SLOTS, .state_slot_count = 1,
    .evaluators = EVALS, .evaluator_count = 1,
    .actors = ACTORS, .actor_count = 1,
    .libraries = LIBRARIES, .library_count = 1,
};

void ba_ext_set_root(const char *package_root) {
    snprintf(ROOT, sizeof ROOT, "%s", package_root);
}
const BaExtDescriptor *ba_ext_init(const void *host_api) {
    const BaHostApi *host = host_api;
    HOST = host && host->struct_size >= sizeof(BaHostApi) ? host : NULL;
    return &DESC;
}