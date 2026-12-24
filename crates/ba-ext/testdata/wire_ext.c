/* Packs one of everything in BEV2 version 3, then the resident short form. */
#include "ba_ext_write.h"

static const float QUAD_AND_TRI[5][3] = {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{2,0,0}};
static const uint32_t FACES[2][4] = {{0,1,2,3},{1,4,2,0xFFFFFFFFu}};
static const uint32_t SLOTS[2] = {0, 1};
static const float UV[7][2] = {{0,0},{1,0},{1,1},{0,1},{.5f,0},{.5f,1},{.25f,1}};
static const float CORNER_NORMALS[7][3] = {{0,0,1},{0,0,1},{0,0,1},{0,0,1},{0,1,0},{0,1,0},{1,0,0}};
static const float WEIGHT[5] = {0, .25f, .5f, .75f, 1};
static const float CORNER_COLOR[7][4] = {{0},{0},{0},{0},{.1f,.2f,.3f,1},{.4f,.5f,.6f,1},{.7f,.8f,.9f,1}};
static const float FACE_ID[2] = {10, 11};
static const char *const MATERIALS[2] = {"Outer", ""};
static const float POINTS[5][3] = {{0,0,0},{0,0,1},{1,0,0},{1,0,1},{1,0,2}};
static const float RADII[5] = {.1f, 0, .2f, .1f, 0};
static const uint32_t OFFSETS[3] = {0, 2, 5};
static const float ROOT_UV[2][2] = {{.1f,.2f},{.3f,.4f}};
static const float TONE[2] = {.6f, .9f};

static int32_t eval(void *ctx, const uint8_t *slot, size_t slot_len, float frame,
                    const uint8_t *inputs, size_t inputs_len, BaExtBuffer *out) {
    (void)ctx; (void)slot; (void)slot_len;
    const uint8_t mask = 1; /* drops the quad */
    const int resident = ba_inputs_resident(inputs, inputs_len, 7);
    const BaEvalUv uv = {"Main", UV[0]};
    const BaEvalAttribute attributes[3] = {
        {"weight", BA_EVAL_DOMAIN_POINT, 1, WEIGHT},
        {"paint", BA_EVAL_DOMAIN_CORNER, 4, CORNER_COLOR[0]},
        {"id", BA_EVAL_DOMAIN_FACE, 1, FACE_ID},
    };
    const BaEvalSim sim = {.kind = BA_EVAL_SIM_CLOTH, .flags = BA_EVAL_SIM_SELF_COLLIDE,
        .substeps = 4, .stiffness = .5f, .damping = .1f, .gravity = 1, .thickness = .002f,
        .friction = .3f, .mass = .2f, .pins = "weight"};
    const BaEvalMesh mesh = {.name = "Sheet",
        .flags = (resident ? 0 : BA_EVAL_MESH_TOPOLOGY) | BA_EVAL_MESH_QUADS |
                 (resident ? 0 : BA_EVAL_MESH_CORNER_NORMALS) |
                 (frame > 0 ? BA_EVAL_MESH_FACE_MASK : 0) | BA_EVAL_MESH_COLLIDER,
        .topology_hash = 7, .vertex_count = 5, .face_count = 2, .corner_count = 7,
        .positions = QUAD_AND_TRI[0], .normals = CORNER_NORMALS[0], .indices = FACES[0],
        .face_slots = SLOTS, .face_mask = &mask, .materials = MATERIALS, .material_count = 2,
        .uvs = &uv, .uv_count = 1, .attributes = attributes, .attribute_count = resident ? 1 : 3,
        .subdiv_viewport = 1, .subdiv_render = 2, .color = {1, 2, 3, 4},
        .roughness = .4f, .metallic = .1f, .sim = &sim};
    const BaEvalAttribute tone = {"tone", BA_EVAL_DOMAIN_STRAND, 1, TONE};
    const BaEvalCurves curves = {.name = "Fibres",
        .flags = BA_EVAL_CURVES_TOPOLOGY | BA_EVAL_CURVES_SURFACE_UV,
        .topology_hash = 8, .point_count = 5, .strand_count = 2, .positions = POINTS[0],
        .radii = RADII, .offsets = OFFSETS, .surface_uv = ROOT_UV[0], .material = "Fibre",
        .attributes = &tone, .attribute_count = 1, .color = {5, 6, 7, 8}, .roughness = .3f};
    const float head[3] = {0, 0, 0}, tail[3] = {0, 0, 1};
    const float world[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};

    BaWriter w = ba_writer(out);
    ba_eval_begin(&w, 0);
    ba_eval_mesh(&w, &mesh);
    ba_eval_curves(&w, &curves);
    ba_eval_bone(&w, "root", -1, head, tail, world);
    ba_eval_metric(&w, "vertices", 5);
    return ba_eval_end(&w, 42, "blob", 4);
}

static const BaExtEvaluatorDesc EVALUATORS[] = {{.eval_id = "wire.eval", .eval = eval}};

/* An extension built before actors and libraries existed. */
static const BaExtDescriptor DESC = {
    .abi_version = BA_EXT_ABI_VERSION,
    .struct_size = (uint32_t)BA_EXT_DESCRIPTOR_V2_BYTES,
    .ext_id = "wire", .version = "1.0.0", .name = "Wire", .summary = "",
    .evaluators = EVALUATORS, .evaluator_count = 1,
    .actors = (const BaExtActorDesc *)(uintptr_t)16, .actor_count = 99,
};
const BaExtDescriptor *ba_ext_init(const void *host) { (void)host; return &DESC; }