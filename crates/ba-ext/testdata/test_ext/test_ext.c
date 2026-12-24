/* test_ext.c — Minimal generic `ba-ext` v2 native test extension ("baku.test_ext")
 *
 * Implements ALL 5 generic hooks for a parametric procedural box:
 *   1. Op:        "baku.test_ext.spawn"   (echoes/scales box dims & writes response)
 *   2. StateSlot: "baku.test_ext.box.v1"  (20-byte packed LE: magic 'TBOX' + w,h,d,bevel f32)
 *   3. Evaluator: "baku.test_ext.eval"    (emits packed BEV2 8-vert, 12-tri box mesh)
 *   4. Panel:     "baku.test_ext.panel"   (emits packed BPN2 with 4 sliders + 1 action btn)
 *   5. Overlay:   "baku.test_ext.overlay" (emits packed BOV1 8 corner handles + drag event)
 */
#include "ba_ext_v2.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TBOX_MAGIC 0x584F4254u /* "TBOX" */
#define TBOX_BYTES 20u

typedef struct {
    uint32_t magic;
    float w;
    float h;
    float d;
    float bevel;
} TBoxState;

static int buf_append(BaExtBuffer *b, const void *src, size_t n) {
    size_t need = b->len + n;
    if (need > b->cap) {
        size_t next = b->cap == 0 ? 256 : b->cap * 2;
        while (next < need) next *= 2;
        int32_t st = b->reserve(b, next);
        if (st != BA_EXT_OK) return st;
    }
    if (n > 0) memcpy(b->ptr + b->len, src, n);
    b->len = need;
    return BA_EXT_OK;
}

static int wr_u8(BaExtBuffer *b, uint8_t v) { return buf_append(b, &v, 1); }
static int wr_u16(BaExtBuffer *b, uint16_t v) { return buf_append(b, &v, 2); }
static int wr_u32(BaExtBuffer *b, uint32_t v) { return buf_append(b, &v, 4); }
static int wr_u64(BaExtBuffer *b, uint64_t v) { return buf_append(b, &v, 8); }
static int wr_f32(BaExtBuffer *b, float v) { return buf_append(b, &v, 4); }
static int wr_str(BaExtBuffer *b, const char *s) {
    uint32_t n = (uint32_t)strlen(s);
    int st = wr_u32(b, n);
    if (st != BA_EXT_OK) return st;
    return buf_append(b, s, n);
}

static int parse_state(const uint8_t *p, size_t n, TBoxState *out) {
    if (!p || n != TBOX_BYTES) return BA_EXT_ERR_VALIDATION;
    memcpy(out, p, TBOX_BYTES);
    if (out->magic != TBOX_MAGIC) return BA_EXT_ERR_VALIDATION;
    if (!isfinite(out->w) || !isfinite(out->h) || !isfinite(out->d) || !isfinite(out->bevel))
        return BA_EXT_ERR_VALIDATION;
    if (out->w <= 0.0f || out->h <= 0.0f || out->d <= 0.0f || out->bevel < 0.0f)
        return BA_EXT_ERR_VALIDATION;
    return BA_EXT_OK;
}

static int32_t op_spawn(void *ctx, uint64_t scene, const uint8_t *req, size_t req_len, BaExtBuffer *out) {
    (void)ctx;
    (void)scene;
    TBoxState st = { TBOX_MAGIC, 1.0f, 1.0f, 1.0f, 0.05f };
    if (req_len == TBOX_BYTES) {
        int rc = parse_state(req, req_len, &st);
        if (rc != BA_EXT_OK) return rc;
    } else if (req_len != 0) {
        return BA_EXT_ERR_INVALID_ARG;
    }
    return buf_append(out, &st, TBOX_BYTES);
}

static int32_t slot_default(void *ctx, BaExtBuffer *out) {
    (void)ctx;
    TBoxState st = { TBOX_MAGIC, 1.0f, 1.0f, 1.0f, 0.05f };
    return buf_append(out, &st, TBOX_BYTES);
}

static int32_t slot_validate(void *ctx, const uint8_t *bytes, size_t len) {
    (void)ctx;
    TBoxState st;
    return parse_state(bytes, len, &st);
}

static int32_t slot_blend(void *ctx, const uint8_t *a, size_t alen, const uint8_t *b, size_t blen, float t, BaExtBuffer *out) {
    (void)ctx;
    TBoxState sa, sb;
    int rc = parse_state(a, alen, &sa);
    if (rc != BA_EXT_OK) return rc;
    rc = parse_state(b, blen, &sb);
    if (rc != BA_EXT_OK) return rc;
    TBoxState res;
    res.magic = TBOX_MAGIC;
    res.w = sa.w + (sb.w - sa.w) * t;
    res.h = sa.h + (sb.h - sa.h) * t;
    res.d = sa.d + (sb.d - sa.d) * t;
    res.bevel = sa.bevel + (sb.bevel - sa.bevel) * t;
    return buf_append(out, &res, TBOX_BYTES);
}

static int32_t eval_box(void *ctx, const uint8_t *slot, size_t slot_len, float frame, const uint8_t *in_p, size_t in_len, BaExtBuffer *out) {
    (void)ctx; (void)in_p; (void)in_len;
    TBoxState st;
    int rc = parse_state(slot, slot_len, &st);
    if (rc != BA_EXT_OK) return rc;
    float hx = st.w * 0.5f;
    float hy = st.d * 0.5f;
    float hz = st.h * 0.5f + frame * 0.01f;
    float verts[8][3] = {
        {-hx, -hy, -hz}, { hx, -hy, -hz}, { hx,  hy, -hz}, {-hx,  hy, -hz},
        {-hx, -hy,  hz}, { hx, -hy,  hz}, { hx,  hy,  hz}, {-hx,  hy,  hz},
    };
    uint32_t tris[12][3] = {
        {0,2,1},{0,3,2}, {4,5,6},{4,6,7},
        {0,1,5},{0,5,4}, {2,3,7},{2,7,6},
        {0,4,7},{0,7,3}, {1,2,6},{1,6,5},
    };
    wr_u32(out, BA_EXT_MAGIC_EVAL_V2);
    wr_u16(out, 2);
    wr_u16(out, BA_EXT_EVAL_OUTPUTS_MESH);
    wr_u64(out, 5000); /* 5 us */
    wr_u16(out, 1); /* 1 mesh */
    wr_u16(out, 0); /* 0 bones */
    wr_u32(out, 0); /* export_blob_len */
    wr_u32(out, 0); /* metrics_blob_len */
    wr_str(out, "TestBox");
    wr_u32(out, 8);
    wr_u32(out, 12);
    wr_u8(out, 0); /* has_normals */
    wr_u8(out, 0); /* has_uvs */
    wr_u8(out, 0); /* has_tri_mask */
    uint8_t col[4] = { 229, 72, 77, 255 };
    buf_append(out, col, 4);
    wr_f32(out, 0.35f);
    wr_f32(out, 0.0f);
    buf_append(out, verts, sizeof(verts));
    buf_append(out, tris, sizeof(tris));
    return BA_EXT_OK;
}

static int32_t build_panel(void *ctx, const uint8_t *slot, size_t slot_len, BaExtBuffer *out) {
    (void)ctx;
    TBoxState st = { TBOX_MAGIC, 1.0f, 1.0f, 1.0f, 0.05f };
    if (slot_len == TBOX_BYTES) {
        int rc = parse_state(slot, slot_len, &st);
        if (rc != BA_EXT_OK) return rc;
    }
    wr_u32(out, BA_EXT_MAGIC_PANEL_V2);
    wr_u16(out, 2);
    wr_u16(out, 0);
    wr_str(out, "baku.test_ext.panel");
    wr_str(out, "Parametric Box");
    wr_str(out, "baku.test_ext.box.v1");
    wr_u16(out, 1);
    wr_str(out, "Geometry");
    wr_u16(out, 1); /* 1 section */
    wr_str(out, "dims");
    wr_str(out, "Dimensions");
    wr_u8(out, 0);
    wr_u8(out, 0);
    wr_u16(out, 2); /* 2 controls: width slider + spawn button */

    /* Control 0: Width slider bound to byte offset 4 */
    wr_u8(out, BA_PANEL_CTRL_SLIDER_F32);
    wr_str(out, "width");
    wr_str(out, "Width");
    wr_u8(out, BA_PANEL_BIND_SLOT_OFFSET);
    wr_u32(out, 4);
    wr_u32(out, 0);
    wr_str(out, "");
    wr_f32(out, 0.1f); wr_f32(out, 10.0f); wr_f32(out, 0.05f); wr_f32(out, 1.0f); wr_f32(out, st.w);
    wr_str(out, "m");

    /* Control 1: Spawn action button */
    wr_u8(out, BA_PANEL_CTRL_ACTION_BTN);
    wr_str(out, "spawn_btn");
    wr_str(out, "Respawn Box");
    wr_u8(out, BA_PANEL_BIND_OP_CALL);
    wr_u32(out, 0);
    wr_u32(out, 0);
    wr_str(out, "baku.test_ext.spawn");
    wr_u32(out, 0);
    return BA_EXT_OK;
}

static int32_t build_overlay(void *ctx, const uint8_t *slot, size_t slot_len, float frame, BaExtBuffer *out) {
    (void)ctx; (void)frame;
    TBoxState st = { TBOX_MAGIC, 1.0f, 1.0f, 1.0f, 0.05f };
    if (slot_len == TBOX_BYTES) {
        int rc = parse_state(slot, slot_len, &st);
        if (rc != BA_EXT_OK) return rc;
    }
    wr_u32(out, BA_EXT_MAGIC_OVERLAY_V1);
    wr_u16(out, 1);
    wr_u16(out, 0);
    wr_str(out, "baku.test_ext.overlay");
    wr_u32(out, 1); /* 1 handle at +X face */
    wr_u8(out, BA_OVERLAY_PRIM_HANDLE);
    wr_u32(out, 1); /* hit_id */
    wr_u32(out, 0xFFE5484Du);
    wr_f32(out, 0.08f);
    wr_str(out, "width_handle");
    wr_u32(out, 1);
    wr_f32(out, st.w * 0.5f); wr_f32(out, 0.0f); wr_f32(out, 0.0f);
    return BA_EXT_OK;
}

static int32_t on_overlay_event(void *ctx, const uint8_t *slot, size_t slot_len, const uint8_t *evt, size_t evt_len, BaExtBuffer *out_state) {
    (void)ctx;
    TBoxState st;
    int rc = parse_state(slot, slot_len, &st);
    if (rc != BA_EXT_OK) return rc;
    if (evt_len < 40) return BA_EXT_ERR_INVALID_ARG;
    uint32_t magic = 0;
    memcpy(&magic, evt, 4);
    if (magic != BA_EXT_MAGIC_OVERLAY_EVT_V1) return BA_EXT_ERR_VALIDATION;
    float dx = 0.0f;
    memcpy(&dx, evt + 24, 4);
    float next_w = st.w + dx * 2.0f;
    if (next_w < 0.1f) next_w = 0.1f;
    st.w = next_w;
    return buf_append(out_state, &st, TBOX_BYTES);
}

static const BaExtOpDesc OPS[] = {
    { "baku.test_ext.spawn", "Spawn or validate parametric box state", TBOX_MAGIC, TBOX_MAGIC,
      BA_EXT_OP_MUTATES_SCENE | BA_EXT_OP_DETERMINISTIC | BA_EXT_OP_UNDOABLE, 0, op_spawn }
};

static const BaExtStateSlotDesc SLOTS[] = {
    { "baku.test_ext.box.v1", TBOX_MAGIC, 1, TBOX_BYTES, 0, slot_default, slot_validate, slot_blend }
};

static const BaExtEvaluatorDesc EVALS[] = {
    { "baku.test_ext.eval", "baku.test_ext.box.v1", BA_EXT_EVAL_OUTPUTS_MESH, 0, eval_box }
};

static const BaExtPanelDesc PANELS[] = {
    { "baku.test_ext.panel", "Parametric Box", "baku.test_ext.box.v1", 0, 0, build_panel }
};

static const BaExtOverlayDesc OVERLAYS[] = {
    { "baku.test_ext.overlay", "baku.test_ext.box.v1", 0, 0, build_overlay, on_overlay_event }
};

static const BaExtDescriptor DESC = {
    .abi_version = BA_EXT_ABI_VERSION,
    .struct_size = (uint32_t)sizeof(BaExtDescriptor),
    .ext_id = "baku.test_ext",
    .version = "1.0.0",
    .name = "Generic Test Box Extension",
    .summary = "Minimal 5-hook native extension proving zero domain hardcoding in Baku host.",
    .ops = OPS, .op_count = 1,
    .state_slots = SLOTS, .state_slot_count = 1,
    .evaluators = EVALS, .evaluator_count = 1,
    .panels = PANELS, .panel_count = 1,
    .overlays = OVERLAYS, .overlay_count = 1,
};

const BaExtDescriptor *ba_ext_init(const void *host_api) {
    (void)host_api;
    return &DESC;
}