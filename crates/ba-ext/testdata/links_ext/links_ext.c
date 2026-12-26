/* links_ext.c — generic CPU-only test extension for LNK1 + BND1 + COL1. */
#include "ba_ext_write.h"
#include <stddef.h>

#define NODES 11u

static int32_t eval(void *ctx, const uint8_t *slot, size_t slot_len, float frame,
                    const uint8_t *in, size_t in_len, BaExtBuffer *out) {
    (void)ctx; (void)slot; (void)slot_len; (void)frame; (void)in; (void)in_len;

    /* Flat floor collider at z = -0.10 with COL1. */
    const float floor_v[4][3] = {
        {-0.5f, -0.5f, -0.10f},
        { 0.5f, -0.5f, -0.10f},
        { 0.5f,  0.5f, -0.10f},
        {-0.5f,  0.5f, -0.10f},
    };
    const uint32_t floor_i[2][3] = {{0, 1, 2}, {0, 2, 3}};
    const BaEvalCollider col = {
        .group = 1u, .layer = 0, .friction = 0.3f, .thickness = 0.002f, .depth = 0.05f,
    };
    const BaEvalMesh floor_m = {
        .name = "Floor", .flags = BA_EVAL_MESH_TOPOLOGY | BA_EVAL_MESH_COLLIDER,
        .topology_hash = 10, .vertex_count = 4, .face_count = 2, .corner_count = 6,
        .positions = floor_v[0], .indices = floor_i[0],
        .color = {100, 100, 100, 255}, .roughness = 0.8f, .collider_info = &col,
    };

    /* Horizontal open rod from x = -0.2 to +0.2 at z = 0, pinned at node 0 only (swings down onto floor). */
    float rod_p[NODES][3], rod_r[NODES];
    for (uint32_t i = 0; i < NODES; ++i) {
        rod_p[i][0] = -0.2f + 0.4f * (float)i / (float)(NODES - 1u);
        rod_p[i][1] = 0.0f;
        rod_p[i][2] = 0.0f;
        rod_r[i] = 0.002f;
    }
    const uint32_t offsets[2] = {0u, NODES};
    const BaEvalLinkJoint pin = {
        .kind = 0u, /* POINT */
        .a_kind = 0u, .a_index = 0u, /* WORLD (actor root) */
        .b_kind = 1u, .b_index = 0u, /* NODE 0 of this rod */
        .a_at = {-0.2f, 0.0f, 0.0f},
    };
    const BaEvalLink rod_lnk = {
        .kind = BA_EVAL_LNK_ROD, .substeps = 8u, .closed = 0u, .collide = 1u,
        .radius = 0.002f, .kg_m = 0.02f, .stretch_n = 10000.0f,
        .friction = {0.3f, 0.3f}, .damping = 0.5f, .layer = 0,
        .joints = &pin, .joint_count = 1u,
    };
    const BaEvalCurves chain = {
        .name = "Chain", .flags = BA_EVAL_CURVES_TOPOLOGY, .topology_hash = 11,
        .point_count = NODES, .strand_count = 1u,
        .positions = rod_p[0], .radii = rod_r, .offsets = offsets,
        .color = {220, 190, 90, 255}, .roughness = 0.3f, .link = &rod_lnk,
    };

    /* One rigid triangle bound at link_s = 0.20 m (all 3 vertices share the same link_s!). */
    const float bead_v[3][3] = {
        {0.0f, -0.01f, 0.0f},
        {0.0f,  0.01f, 0.0f},
        {0.0f,  0.0f,  0.02f},
    };
    const uint32_t bead_i[1][3] = {{0, 1, 2}};
    const float link_s[3] = {0.20f, 0.20f, 0.20f};
    const BaEvalAttribute s_attr = {"link_s", BA_EVAL_DOMAIN_POINT, 1u, link_s};
    const BaEvalBind bind = {.strand = 0u, .target = "Chain", .attr = "link_s"};
    const BaEvalMesh bead = {
        .name = "Bead", .flags = BA_EVAL_MESH_TOPOLOGY, .topology_hash = 12,
        .vertex_count = 3, .face_count = 1, .corner_count = 3,
        .positions = bead_v[0], .indices = bead_i[0],
        .attributes = &s_attr, .attribute_count = 1u,
        .color = {200, 200, 200, 255}, .roughness = 0.4f, .bind = &bind,
    };

    BaWriter w = ba_writer(out);
    ba_eval_begin(&w, 0);
    ba_eval_mesh(&w, &floor_m);
    ba_eval_mesh(&w, &bead);
    ba_eval_curves(&w, &chain);
    return ba_eval_end(&w, 0, NULL, 0);
}

static const BaExtEvaluatorDesc EVALUATORS[] = {{.eval_id = "baku.test_links.eval", .eval = eval}};
static const BaExtActorDesc ACTORS[] = {{.struct_size = sizeof(BaExtActorDesc),
    .eval_id = "baku.test_links.eval"}};
static const BaExtDescriptor DESC = {
    .abi_version = BA_EXT_ABI_VERSION, .struct_size = (uint32_t)sizeof(BaExtDescriptor),
    .ext_id = "baku.test_links", .version = "1.0.0", .name = "Test links", .summary = "",
    .evaluators = EVALUATORS, .evaluator_count = 1, .actors = ACTORS, .actor_count = 1,
};
const BaExtDescriptor *ba_ext_init(const void *host) { (void)host; return &DESC; }
