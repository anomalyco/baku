/* ba_ext_v2.h — Baku Generic Native Extension C11 ABI (abi_version = 2)
 *
 * Single entrypoint exported by any compiled native extension shared library
 * (lib<name>.{so,dylib,dll}):
 *
 *   const BaExtDescriptor *ba_ext_init(const void *host_api);
 *
 * Rules:
 * - 100% domain-agnostic; zero domain-specific types, symbols, or branches.
 * - Zero JSON on hot paths, wire frames, state slots, panels, overlays, or evals.
 * - All multi-byte integers and IEEE-754 floats are packed little-endian.
 * - Explicit `abi_version == 2` and `struct_size` validation for forward compatibility.
 * - Host owns output buffers via `BaExtBuffer::reserve` (zero cross-allocator mismatch,
 *   zero arbitrary payload size caps).
 */
#ifndef BA_EXT_V2_H
#define BA_EXT_V2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BA_EXT_ABI_VERSION          2u

/* Packed Little-Endian Binary Magic Tags (4CC) */
#define BA_EXT_MAGIC_PANEL_V2       0x324E5042u /* "BPN2" — baku.panel/2 */
#define BA_EXT_MAGIC_OVERLAY_V1     0x31564F42u /* "BOV1" — baku.overlay/1 */
#define BA_EXT_MAGIC_EVAL_V2        0x32564542u /* "BEV2" — realtime evaluator output */
#define BA_EXT_MAGIC_OVERLAY_EVT_V1 0x31455642u /* "BVE1" — overlay interaction event */

/* Status Codes (aligned with BaStatus in baku.h) */
#define BA_EXT_OK                   0
#define BA_EXT_ERR_INVALID_ARG      1
#define BA_EXT_ERR_INVALID_HANDLE   2
#define BA_EXT_ERR_BUFFER_TOO_SMALL 3
#define BA_EXT_ERR_IO               4
#define BA_EXT_ERR_ENGINE           5
#define BA_EXT_ERR_PANIC            6
#define BA_EXT_ERR_VALIDATION       7
#define BA_EXT_ERR_NOT_FOUND        8

/* Operation Capability Flags */
#define BA_EXT_OP_MUTATES_SCENE     (1u << 0)
#define BA_EXT_OP_DETERMINISTIC     (1u << 1)
#define BA_EXT_OP_UNDOABLE          (1u << 2)

/* Evaluator Output Capability Flags */
#define BA_EXT_EVAL_OUTPUTS_MESH    (1u << 0)
#define BA_EXT_EVAL_OUTPUTS_BONES   (1u << 1)
#define BA_EXT_EVAL_OUTPUTS_EXPORT  (1u << 2)

/* baku.panel/2 Control Kinds */
#define BA_PANEL_CTRL_SLIDER_F32    0u
#define BA_PANEL_CTRL_SLIDER_I32    1u
#define BA_PANEL_CTRL_DROPDOWN      2u
#define BA_PANEL_CTRL_TOGGLE        3u
#define BA_PANEL_CTRL_BITMASK       4u
#define BA_PANEL_CTRL_BLEND_PAD_2D  5u
#define BA_PANEL_CTRL_BLEND_TRI_3   6u
#define BA_PANEL_CTRL_ACTION_BTN    7u
#define BA_PANEL_CTRL_GROUP         8u
#define BA_PANEL_CTRL_READOUT       9u

/* baku.panel/2 Control Binding Modes */
#define BA_PANEL_BIND_SLOT_OFFSET   0u
#define BA_PANEL_BIND_PARAM_ID      1u
#define BA_PANEL_BIND_OP_CALL       2u

/* baku.overlay/1 Primitive Kinds */
#define BA_OVERLAY_PRIM_POINT       0u
#define BA_OVERLAY_PRIM_SEGMENT     1u
#define BA_OVERLAY_PRIM_RING        2u
#define BA_OVERLAY_PRIM_SPLINE      3u
#define BA_OVERLAY_PRIM_HANDLE      4u

/* baku.overlay/1 Event Phases */
#define BA_OVERLAY_PHASE_START      0u
#define BA_OVERLAY_PHASE_MOVE       1u
#define BA_OVERLAY_PHASE_END        2u
#define BA_OVERLAY_PHASE_CANCEL     3u

/* Host-owned growable byte buffer passed into extension callbacks.
 * Extensions call `buf->reserve(buf, needed)` then write into `buf->ptr` and set `buf->len`. */
typedef struct BaExtBuffer {
    uint8_t *ptr;
    size_t len;
    size_t cap;
    int32_t (*reserve)(struct BaExtBuffer *buf, size_t min_cap);
    void *user;
} BaExtBuffer;

/* 1. Typed Operations (`ops[]`) */
typedef struct BaExtOpDesc {
    const char *name;
    const char *doc;
    uint32_t req_schema_tag;
    uint32_t resp_schema_tag;
    uint32_t flags;
    uint32_t reserved;
    int32_t (*call)(
        void *ext_ctx,
        uint64_t scene_handle,
        const uint8_t *req_ptr,
        size_t req_len,
        BaExtBuffer *out_resp
    );
} BaExtOpDesc;

/* 2. Binary Object State Slots (`state_slots[]`) */
typedef struct BaExtStateSlotDesc {
    const char *slot_id;
    uint32_t magic;
    uint32_t version;
    uint32_t byte_size; /* fixed byte length, or 0 for variable-length */
    uint32_t reserved;
    int32_t (*default_bytes)(void *ext_ctx, BaExtBuffer *out_bytes);
    int32_t (*validate)(void *ext_ctx, const uint8_t *bytes_ptr, size_t bytes_len);
    /* Optional (NULL if non-blendable) */
    int32_t (*blend)(
        void *ext_ctx,
        const uint8_t *a_ptr,
        size_t a_len,
        const uint8_t *b_ptr,
        size_t b_len,
        float t,
        BaExtBuffer *out_bytes
    );
} BaExtStateSlotDesc;

/* 3. Realtime Deterministic Evaluators (`evaluators[]`) */
typedef struct BaExtEvaluatorDesc {
    const char *eval_id;
    const char *slot_id;
    uint32_t flags;
    uint32_t reserved;
    int32_t (*eval)(
        void *ext_ctx,
        const uint8_t *slot_ptr,
        size_t slot_len,
        float frame,
        const uint8_t *inputs_ptr,
        size_t inputs_len,
        BaExtBuffer *out_result
    );
} BaExtEvaluatorDesc;

/* 4. Declarative Binary Studio UI Panels (`baku.panel/2`, `panels[]`) */
typedef struct BaExtPanelDesc {
    const char *panel_id;
    const char *title;
    const char *slot_id; /* nullable */
    uint32_t flags;
    uint32_t reserved;
    int32_t (*build_panel)(
        void *ext_ctx,
        const uint8_t *slot_ptr,
        size_t slot_len,
        BaExtBuffer *out_panel
    );
} BaExtPanelDesc;

/* 5. Interactive 3D Viewport Overlays (`baku.overlay/1`, `overlays[]`) */
typedef struct BaExtOverlayDesc {
    const char *overlay_id;
    const char *slot_id; /* nullable */
    uint32_t flags;
    uint32_t reserved;
    int32_t (*build_overlay)(
        void *ext_ctx,
        const uint8_t *slot_ptr,
        size_t slot_len,
        float frame,
        BaExtBuffer *out_overlay
    );
    int32_t (*on_event)(
        void *ext_ctx,
        const uint8_t *slot_ptr,
        size_t slot_len,
        const uint8_t *event_ptr,
        size_t event_len,
        BaExtBuffer *out_state
    );
} BaExtOverlayDesc;

/* Root Extension Descriptor returned by `ba_ext_init(const void *host_api)` */
typedef struct BaExtDescriptor {
    uint32_t abi_version;   /* MUST == BA_EXT_ABI_VERSION (2) */
    uint32_t struct_size;   /* MUST >= sizeof(BaExtDescriptor) */
    const char *ext_id;
    const char *version;
    const char *name;
    const char *summary;
    void *ext_ctx;
    void (*shutdown)(void *ext_ctx);

    const BaExtOpDesc *ops;
    size_t op_count;

    const BaExtStateSlotDesc *state_slots;
    size_t state_slot_count;

    const BaExtEvaluatorDesc *evaluators;
    size_t evaluator_count;

    const BaExtPanelDesc *panels;
    size_t panel_count;

    const BaExtOverlayDesc *overlays;
    size_t overlay_count;
} BaExtDescriptor;

/* Single C ABI entrypoint exported by every compiled native extension cdylib.
 * `host_api` points to `const BaHostApi` (from `baku.h`) or NULL when loaded standalone
 * purely for offline evaluation / panel inspection (e.g., inside `baku-ui`). */
typedef const BaExtDescriptor *(*BaExtInitFn)(const void *host_api);

#ifdef __cplusplus
}
#endif

#endif /* BA_EXT_V2_H */