/* sim_ext.c — generic test extension for baked secondary motion.
 *
 * A sphere that shifts with the "shift" channel wears a hanging tube of cloth
 * and a cap of long strands. Neither moves on its own: every swing is baked. */
#include "ba_ext_write.h"

#include <math.h>
#include <stdlib.h>

#define PI 3.14159265f
#define RINGS 24u
#define SECTORS 48u
#define ROWS 28u
#define COLUMNS 96u
#define STRANDS 6000u
#define KEYS 14u

typedef struct {
    float ball[(RINGS + 1) * SECTORS][3];
    uint32_t ball_faces[RINGS * SECTORS][4];
    float tube[ROWS * COLUMNS][3], pin[ROWS * COLUMNS];
    uint32_t tube_faces[(ROWS - 1) * COLUMNS][4];
    float strand[STRANDS * KEYS][3], radius[STRANDS * KEYS];
    uint32_t offset[STRANDS + 1];
} Shape;

static uint32_t grid(uint32_t faces[][4], uint32_t rows, uint32_t columns) {
    uint32_t n = 0;
    for (uint32_t r = 0; r + 1 < rows; ++r)
        for (uint32_t c = 0; c < columns; ++c, ++n) {
            const uint32_t e = (c + 1) % columns;
            faces[n][0] = r * columns + c;
            faces[n][1] = (r + 1) * columns + c;
            faces[n][2] = (r + 1) * columns + e;
            faces[n][3] = r * columns + e;
        }
    return n;
}
static void fill(Shape *s, float shift) {
    for (uint32_t r = 0; r <= RINGS; ++r)
        for (uint32_t c = 0; c < SECTORS; ++c) {
            /* Tiny holes at the poles keep every face a quad. */
            const float a = 0.01f + (PI - 0.02f) * (float)r / RINGS, b = 2 * PI * (float)c / SECTORS;
            float *p = s->ball[r * SECTORS + c];
            p[0] = sinf(a) * cosf(b) + shift; p[1] = sinf(a) * sinf(b); p[2] = cosf(a);
        }
    for (uint32_t r = 0; r < ROWS; ++r)
        for (uint32_t c = 0; c < COLUMNS; ++c) {
            const float t = (float)r / (ROWS - 1), b = 2 * PI * (float)c / COLUMNS;
            const float wide = 0.985f + 0.32f * t + 0.03f * t * sinf(12 * b);
            float *p = s->tube[r * COLUMNS + c];
            p[0] = wide * cosf(b) + shift; p[1] = wide * sinf(b); p[2] = -0.2f - 1.05f * t;
            s->pin[r * COLUMNS + c] = r == 0;
        }
    for (uint32_t i = 0; i < STRANDS; ++i) {
        const float z = 1.0f - 0.45f * ((float)i + 0.5f) / STRANDS, b = 2.39996323f * (float)i;
        const float start = acosf(z), grain = (float)(i * 2654435761u >> 16) / 65536.0f;
        s->offset[i] = i * KEYS;
        for (uint32_t k = 0; k < KEYS; ++k) {
            const float t = (float)k / (KEYS - 1), a = start + (1.0f + 0.25f * grain) * t;
            const float out = 1.0f + (0.03f + 0.10f * grain) * fminf(1.0f, 6 * t);
            const float across = a < PI / 2 ? out * sinf(a) : out;
            float *p = s->strand[i * KEYS + k];
            p[0] = across * cosf(b) + shift; p[1] = across * sinf(b);
            p[2] = a < PI / 2 ? out * cosf(a) : -(a - PI / 2) * out;
            s->radius[i * KEYS + k] = 0.0024f * (1 - 0.9f * t);
        }
    }
    s->offset[STRANDS] = STRANDS * KEYS;
}
static int32_t eval(void *ctx, const uint8_t *slot, size_t slot_len, float frame,
                    const uint8_t *in, size_t in_len, BaExtBuffer *out) {
    (void)ctx; (void)slot; (void)slot_len; (void)frame;
    uint32_t channels = 0;
    const BaExtChannelValue *c = ba_inputs_channels(in, in_len, &channels);
    Shape *s = malloc(sizeof *s);
    if (!s) return BA_EXT_ERR_ENGINE;
    fill(s, channels ? c[0].v[0] : 0.0f);
    const uint32_t ball = grid(s->ball_faces, RINGS + 1, SECTORS);
    const uint32_t tube = grid(s->tube_faces, ROWS, COLUMNS);
    const BaEvalAttribute pin = {"pin", BA_EVAL_DOMAIN_POINT, 1, s->pin};
    const BaEvalSim cloth = {.kind = BA_EVAL_SIM_CLOTH, .stiffness = 0.15f, .damping = 0.2f,
        .gravity = 1, .thickness = 0.012f, .friction = 0.3f, .mass = 0.18f, .pins = "pin"};
    const BaEvalSim strands = {.kind = BA_EVAL_SIM_STRANDS, .stiffness = 0.3f, .damping = 0.3f,
        .gravity = 1, .thickness = 0.012f, .friction = 0.2f};
    const BaEvalMesh meshes[2] = {
        {.name = "Ball", .flags = BA_EVAL_MESH_TOPOLOGY | BA_EVAL_MESH_QUADS | BA_EVAL_MESH_COLLIDER,
         .topology_hash = 1, .vertex_count = (RINGS + 1) * SECTORS, .face_count = ball,
         .corner_count = ball * 4, .positions = s->ball[0], .indices = s->ball_faces[0],
         .color = {120, 90, 70, 255}, .roughness = 0.5f},
        {.name = "Sheet", .flags = BA_EVAL_MESH_TOPOLOGY | BA_EVAL_MESH_QUADS | BA_EVAL_MESH_COLLIDER,
         .topology_hash = 2, .vertex_count = ROWS * COLUMNS, .face_count = tube,
         .corner_count = tube * 4, .positions = s->tube[0], .indices = s->tube_faces[0],
         .attributes = &pin, .attribute_count = 1, .color = {170, 60, 50, 255},
         .roughness = 0.8f, .sim = &cloth}};
    const BaEvalCurves fibres = {.name = "Fibres", .flags = BA_EVAL_CURVES_TOPOLOGY,
        .topology_hash = 3, .point_count = STRANDS * KEYS, .strand_count = STRANDS,
        .positions = s->strand[0], .radii = s->radius, .offsets = s->offset,
        .color = {60, 45, 35, 255}, .roughness = 0.35f, .sim = &strands};
    BaWriter w = ba_writer(out);
    ba_eval_begin(&w, 0);
    ba_eval_mesh(&w, &meshes[0]);
    ba_eval_mesh(&w, &meshes[1]);
    ba_eval_curves(&w, &fibres);
    const int32_t status = ba_eval_end(&w, 0, NULL, 0);
    free(s);
    return status;
}

static const BaExtEvaluatorDesc EVALUATORS[] = {{.eval_id = "baku.test_sim.eval", .eval = eval}};
static const BaExtChannelDesc CHANNELS[] = {{.name = "shift", .kind = BA_CHANNEL_FLOAT}};
static const BaExtActorDesc ACTORS[] = {{.struct_size = sizeof(BaExtActorDesc),
    .eval_id = "baku.test_sim.eval", .channels = CHANNELS, .channel_count = 1}};
static const BaExtDescriptor DESC = {
    .abi_version = BA_EXT_ABI_VERSION, .struct_size = (uint32_t)sizeof(BaExtDescriptor),
    .ext_id = "baku.test_sim", .version = "1.0.0", .name = "Test simulation", .summary = "",
    .evaluators = EVALUATORS, .evaluator_count = 1, .actors = ACTORS, .actor_count = 1,
};
const BaExtDescriptor *ba_ext_init(const void *host) { (void)host; return &DESC; }
