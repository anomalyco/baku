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
#define BA_EXT_MAGIC_INPUTS_V1      0x31494342u /* "BCI1" — evaluator inputs from the host */
#define BA_EXT_MAGIC_LIBRARY_V1     0x31424C42u /* "BLB1" — library listing */
#define BA_EXT_MAGIC_APPLY_V1       0x31414C42u /* "BLA1" — library apply result */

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

/* ---------------------------------------------------------------------------
 * BEV2 version 3: evaluator output.
 *
 * Version 2 output still decodes. Everything is little-endian and every record,
 * string and array starts on a 4-byte boundary relative to the payload start.
 *   str    = u32 byte length, UTF-8 bytes, zero padding to 4 bytes
 *   record = u32 record_bytes (this field included), then the listed fields
 * A reader skips what it does not know up to record_bytes, so records can grow.
 *
 *   header  u32 magic "BEV2"; u16 version = 3; u16 flags; u64 eval_ns;
 *           u32 mesh_count, curves_count, bone_count, metric_count;
 *           u32 export_bytes; u32 reserved = 0;
 *           then the records in that order, then export_bytes of blob.
 *
 *   mesh    u32 record_bytes; u32 flags (BA_EVAL_MESH_*); u64 topology_hash;
 *           u32 vertex_count, face_count, corner_count;
 *           u32 uv_count, attribute_count, slot_count;
 *           u32 subdiv_viewport, subdiv_render;
 *           u8 color_rgba[4]; f32 roughness, metallic;
 *           str name; str material[slot_count];
 *           f32 position[3 * vertex_count];
 *           f32 normal[3 * vertex_count]    when POINT_NORMALS, or
 *           f32 normal[3 * corner_count]    when CORNER_NORMALS;
 *           when TOPOLOGY:
 *             u32 index[3 * face_count], or index[4 * face_count] when QUADS
 *               (a fourth index of 0xFFFFFFFF makes the face a triangle);
 *             u32 face_slot[face_count]     when slot_count > 1;
 *             u8  face_mask[(face_count + 7) / 8], padded to 4, when FACE_MASK
 *               (a set bit drops the face: use it for faces another part covers);
 *             uv_count * { str name; f32 uv[2 * corner_count]; }
 *           attribute_count * attribute;
 *           extras up to record_bytes.
 *     Corners are listed face by face in index order: three for a triangle, four
 *     for a quad. An empty or absent material uses color, roughness and metallic.
 *
 *   curves  u32 record_bytes; u32 flags (BA_EVAL_CURVES_*); u64 topology_hash;
 *           u32 point_count, strand_count, attribute_count;
 *           u8 color_rgba[4]; f32 roughness;
 *           str name; str material;
 *           f32 position[3 * point_count];
 *           f32 radius[point_count]         when TOPOLOGY or RADIUS;
 *           when TOPOLOGY: u32 offset[strand_count + 1], first 0, last
 *             point_count, two or more points per strand;
 *             f32 surface_uv[2 * strand_count] when SURFACE_UV;
 *           attribute_count * attribute; extras up to record_bytes.
 *
 *   attribute  str name; u8 domain (BA_EVAL_DOMAIN_*); u8 components 1..4;
 *              u16 flags = 0; f32 value[components * elements]
 *              (1 float, 2 vec2, 3 vector, 4 linear RGBA)
 *   bone    u32 record_bytes; str name; i32 parent (-1 for a root);
 *           f32 head[3], tail[3]; f32 world[12] (row-major 3x4)
 *   metric  u32 record_bytes; str name; f32 value
 *   extra   u32 tag; u32 payload_bytes; payload, padded to 4
 *
 * topology_hash names everything that is not a per-frame value: faces, slots,
 * masks, UVs, strand offsets and the attributes sent with them. When the inputs
 * list a hash as resident the evaluator may clear TOPOLOGY and send positions
 * plus only the attributes and radii that changed. Zero means unnamed: the
 * record is complete and is rebuilt every time.
 * ------------------------------------------------------------------------- */
#define BA_EVAL_VERSION             3u

#define BA_EVAL_MESH_TOPOLOGY       (1u << 0)
#define BA_EVAL_MESH_QUADS          (1u << 1)
#define BA_EVAL_MESH_POINT_NORMALS  (1u << 2)
#define BA_EVAL_MESH_CORNER_NORMALS (1u << 3)
#define BA_EVAL_MESH_FACE_MASK      (1u << 4)
#define BA_EVAL_MESH_FLAT           (1u << 5) /* flat shading; default is smooth */
#define BA_EVAL_MESH_HIDDEN         (1u << 6) /* not rendered, still a collider */
#define BA_EVAL_MESH_COLLIDER       (1u << 7) /* simulated parts collide with it */

#define BA_EVAL_CURVES_TOPOLOGY     (1u << 0)
#define BA_EVAL_CURVES_RADIUS       (1u << 1)
#define BA_EVAL_CURVES_SURFACE_UV   (1u << 2)
#define BA_EVAL_CURVES_HIDDEN       (1u << 3)

#define BA_EVAL_DOMAIN_POINT        0u /* vertex or curve control point */
#define BA_EVAL_DOMAIN_CORNER       1u /* meshes */
#define BA_EVAL_DOMAIN_FACE         2u /* meshes */
#define BA_EVAL_DOMAIN_STRAND       3u /* curves */

/* Extra "SIM1": secondary motion baked by the host (ba_actor_bake).
 *   u32 kind (BA_EVAL_SIM_*); u32 flags; u32 substeps (8..20, 0 = 12);
 *   f32 stiffness 0..1, damping 0..1, gravity (1 = 9.81 m/s2 down), thickness
 *   metres (0 = 0.003), friction, mass (kg/m2 for cloth, kg/m3 for strands,
 *   0 = default);
 *   str pins: a POINT float attribute, 1 follows the evaluator, 0 is free and
 *   values between pull softly. Empty pins hold strand roots, and nothing of a
 *   cloth. u32 guides may follow for strands: how many are simulated, the rest
 *   follow them (0 or absent = the host decides). Strands also spring back to
 *   the evaluated shape by their stiffness, so the authored shape is their rest,
 *   and their damping works against the evaluated motion, not against still air.
 *   Strands with different values of a STRAND float attribute "sim_group" swing
 *   on their own. Lengths are metres in world space. Without a bake the record
 *   has no effect. */
#define BA_EVAL_EXTRA_SIM           0x314D4953u
#define BA_EVAL_SIM_CLOTH           1u
#define BA_EVAL_SIM_STRANDS         2u
#define BA_EVAL_SIM_SELF_COLLIDE    (1u << 0)

/* Extra "LNK1": generic implicit rod (on curves) or rigid body (on mesh) + joints.
 *   u32 kind (1 = rod, 2 = body); u32 substeps (0 = 12);
 *   rod:  u32 closed, collide; f32 radius, half_width, bridge, kg_m, stretch_n,
 *         bend, bend_flat, twist, friction[2], damping; i32 layer;
 *   body: f32 mass, com[3], inertia[6]; u32 collide; i32 layer;
 *         f32 friction[2], damping[2], radius; u32 kinematic;
 *   u32 joint_count; joint[joint_count]:
 *     u32 kind (0=point, 1=hinge, 2=weld), a_kind, a_index, b_kind, b_index;
 *     f32 a_at[3], b_at[3], a_axis[3], b_axis[3], limit[2], compliance, damping;
 *     str a_part, b_part (empty = this part, or actor root for WORLD). */
#define BA_EVAL_EXTRA_LNK           0x314B4E4Cu
#define BA_EVAL_LNK_ROD             1u
#define BA_EVAL_LNK_BODY            2u

/* Extra "BND1": mesh follows a LNK1 rod by a POINT float attribute (metres).
 * Equal values move rigidly so discrete links stay stiff.
 *   u32 strand; str target; str attr (empty = "link_s"). */
#define BA_EVAL_EXTRA_BND           0x31444E42u

/* Extra "COL1": layered collider metadata for a mesh.
 *   u32 group; i32 layer; f32 friction, thickness, depth;
 *   u32 face_group_count; u32 face_groups[face_group_count]. */
#define BA_EVAL_EXTRA_COL           0x314C4F43u

/* Extra "SLD1": volumetric soft solid (gravity defaults to 0: authored pose at rest).
 *   u32 resolution (0 = 12), substeps (0 = 12);
 *   f32 young, poisson, density, damping (1/s), friction, gravity, core_depth;
 *   str pins. */
#define BA_EVAL_EXTRA_SLD           0x31444C53u

/* ---------------------------------------------------------------------------
 * BCI1: what the host passes as evaluator inputs for a bound actor.
 *   u32 magic; u16 version = 1; u16 flags = 0;
 *   f32 frame (with fraction), fps;
 *   u32 channel_count, resident_count;
 *   channel_count  * BaExtChannelValue (40 bytes);
 *   resident_count * u64 topology_hash already held by the host.
 * Channels declared by the actor descriptor come first, in declaration order.
 * Every declared channel is always present; an unkeyed one has its default.
 * ------------------------------------------------------------------------- */
#define BA_CHANNEL_FLOAT            0u /* v[0] */
#define BA_CHANNEL_VEC3             1u /* v[0..2] */
#define BA_CHANNEL_QUAT             2u /* v = xyzw, unit length */
#define BA_CHANNEL_INT              3u /* id; steps between keys */
#define BA_CHANNEL_CLIP             4u /* id at time v[0] s, blended from previous_id
                                          at time v[1] s by weight v[2] 0..1; v[3] speed */

typedef struct BaExtChannelValue {
    uint64_t name_hash; /* FNV-1a 64 of the UTF-8 name */
    uint32_t kind;
    uint32_t reserved;
    float v[4];
    uint32_t id;
    uint32_t previous_id; /* 0xFFFFFFFF when there is nothing to blend from */
} BaExtChannelValue;

/* ---------------------------------------------------------------------------
 * BLB1: library listing.
 *   u32 magic; u16 version = 1; u16 reserved; u32 item_count;
 *   item  u32 record_bytes; str id, label, category; u32 tag_count; str tag[];
 *         u32 thumb_format (0 none, 1 PNG, 2 RGBA8), thumb_width, thumb_height,
 *         thumb_bytes; bytes, padded to 4
 * BLA1: what applying one item changes.
 *   u32 magic; u16 version = 1; u16 flags (1 = state follows);
 *   u32 state_bytes, channel_count; state, padded to 4;
 *   channel  u32 record_bytes; str name; u32 kind; f32 v[4]; u32 id
 *            (CLIP: v = start offset s, speed, blend-in s, 0)
 * ------------------------------------------------------------------------- */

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
 * Extensions call `buf->reserve(buf, needed)` then write into `buf->ptr` and set `buf->len`.
 * On a non-zero return status, a callback may write a plain UTF-8 diagnostic message
 * (no control characters other than \t, \r, \n; an optional single trailing NUL is stripped)
 * into `buf` for the host to surface in the call error. Leave `buf->len == 0` when none is
 * available; empty or non-text buffers fall back to the status code. */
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

/* 6. Actors (`actors[]`): how a bound evaluator is set up and driven.
 * The first member lets both sides grow the element; it is also the stride. */
typedef struct BaExtChannelDesc {
    const char *name;
    uint32_t kind;     /* BA_CHANNEL_* */
    uint32_t flags;
    float value[4];    /* default */
    float min, max;    /* UI range for FLOAT; equal means unbounded */
} BaExtChannelDesc;

#define BA_EXT_ACTOR_SETUP_ON_STATE (1u << 0) /* run setup again after a state change */

typedef struct BaExtActorDesc {
    uint32_t struct_size; /* sizeof(BaExtActorDesc) */
    uint32_t flags;
    const char *eval_id;
    const BaExtChannelDesc *channels;
    size_t channel_count;
    /* Optional. Runs once per bind, before the first evaluation, with a live
     * scene: build materials through the host API here and name them in the
     * evaluator output. `entity` is the bound object's name. */
    int32_t (*setup)(
        void *ext_ctx,
        uint64_t scene_handle,
        const char *entity,
        const uint8_t *slot_ptr,
        size_t slot_len
    );
} BaExtActorDesc;

/* 7. Libraries (`libraries[]`): browsable presets. */
typedef struct BaExtLibraryDesc {
    uint32_t struct_size; /* sizeof(BaExtLibraryDesc) */
    uint32_t flags;
    const char *library_id;
    const char *title;
    const char *slot_id; /* state the items change; nullable */
    int32_t (*list)(void *ext_ctx, BaExtBuffer *out_listing); /* BLB1 */
    int32_t (*apply)(
        void *ext_ctx,
        const char *item_id,
        const uint8_t *slot_ptr,
        size_t slot_len,
        BaExtBuffer *out_result /* BLA1 */
    );
} BaExtLibraryDesc;

/* Smallest descriptor the host accepts: everything before `actors`. */
#define BA_EXT_DESCRIPTOR_V2_BYTES offsetof(BaExtDescriptor, actors)

/* Root Extension Descriptor returned by `ba_ext_init(const void *host_api)` */
typedef struct BaExtDescriptor {
    uint32_t abi_version;   /* MUST == BA_EXT_ABI_VERSION (2) */
    uint32_t struct_size;   /* sizeof(BaExtDescriptor) the extension was built with */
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

    /* Read only when struct_size covers them. */
    const BaExtActorDesc *actors;
    size_t actor_count;

    const BaExtLibraryDesc *libraries;
    size_t library_count;
} BaExtDescriptor;

/* Single C ABI entrypoint exported by every compiled native extension cdylib.
 * `host_api` points to `const BaHostApi` (from `baku.h`) or NULL when loaded standalone
 * purely for offline evaluation / panel inspection (e.g., inside `baku-ui`).
 * Inside `eval()` (where no `BaScene` handle is present), extensions may invoke
 * scene-free `BaHostApi` slots such as `hair_settle_raw`, `hair_step_raw`,
 * `fur_children_raw`, and `fur_children_raw_free` after checking `struct_size`. */
typedef const BaExtDescriptor *(*BaExtInitFn)(const void *host_api);

/* Optional export `ba_ext_set_root`, called once before `ba_ext_init` with the
 * absolute UTF-8 path of the package: the directory holding extension.toml, or
 * the library's own directory when it is loaded without a manifest. Copy it. */
typedef void (*BaExtSetRootFn)(const char *package_root);

#ifdef __cplusplus
}
#endif

#endif /* BA_EXT_V2_H */