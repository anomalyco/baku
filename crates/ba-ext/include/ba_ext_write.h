/* ba_ext_write.h — header-only writers for the packed payloads in ba_ext_v2.h.
 *
 *   BaWriter w = ba_writer(out);
 *   ba_eval_begin(&w, 0);
 *   ba_eval_mesh(&w, &mesh);          // any number, meshes before curves
 *   ba_eval_curves(&w, &curves);
 *   ba_eval_bone(&w, "root", -1, head, tail, world);
 *   ba_eval_metric(&w, "vertices", 1234.0f);
 *   return ba_eval_end(&w, eval_ns, NULL, 0);
 *
 * Records must follow the order above. Errors are sticky and returned by the
 * final call. Requires a little-endian target, like the format itself.
 */
#ifndef BA_EXT_WRITE_H
#define BA_EXT_WRITE_H

#include "ba_ext_v2.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BaWriter {
    BaExtBuffer *out;
    int32_t status;
    size_t record;
    uint32_t counts[4];
} BaWriter;

static inline BaWriter ba_writer(BaExtBuffer *out) {
    BaWriter w;
    memset(&w, 0, sizeof w);
    w.out = out;
    w.status = out && out->reserve ? BA_EXT_OK : BA_EXT_ERR_INVALID_ARG;
    return w;
}

/* Append n bytes and return where they go, or NULL after an error. */
static inline uint8_t *ba_w_space(BaWriter *w, size_t n) {
    if (w->status != BA_EXT_OK) return NULL;
    BaExtBuffer *b = w->out;
    if (n > SIZE_MAX - b->len) { w->status = BA_EXT_ERR_INVALID_ARG; return NULL; }
    const size_t need = b->len + n;
    if (need > b->cap) {
        size_t next = b->cap > SIZE_MAX / 2 ? need : b->cap * 2;
        if (next < need) next = need;
        if (next < 4096) next = 4096;
        w->status = b->reserve(b, next);
        if (w->status != BA_EXT_OK) return NULL;
    }
    uint8_t *at = b->ptr + b->len;
    b->len = need;
    return at;
}
static inline void ba_w_bytes(BaWriter *w, const void *src, size_t n) {
    uint8_t *at = ba_w_space(w, n);
    if (at && n) memcpy(at, src, n);
}
static inline void ba_w_pad(BaWriter *w) {
    static const uint8_t zero[4] = {0, 0, 0, 0};
    if (w->status == BA_EXT_OK) ba_w_bytes(w, zero, (4 - (w->out->len & 3)) & 3);
}
static inline void ba_w_u32(BaWriter *w, uint32_t v) { ba_w_bytes(w, &v, 4); }
static inline void ba_w_u64(BaWriter *w, uint64_t v) { ba_w_bytes(w, &v, 8); }
static inline void ba_w_f32(BaWriter *w, float v) { ba_w_bytes(w, &v, 4); }
static inline void ba_w_array(BaWriter *w, const void *src, size_t count, size_t size) {
    if (count && (!src || count > SIZE_MAX / size)) {
        if (w->status == BA_EXT_OK) w->status = BA_EXT_ERR_INVALID_ARG;
        return;
    }
    ba_w_bytes(w, src, count * size);
}
static inline void ba_w_str(BaWriter *w, const char *s) {
    const size_t n = s ? strlen(s) : 0;
    ba_w_u32(w, (uint32_t)n);
    ba_w_bytes(w, s, n);
    ba_w_pad(w);
}
static inline void ba_w_record(BaWriter *w) {
    w->record = w->out ? w->out->len : 0;
    ba_w_u32(w, 0);
}
static inline void ba_w_record_end(BaWriter *w) {
    ba_w_pad(w);
    if (w->status != BA_EXT_OK) return;
    const size_t n = w->out->len - w->record;
    if (n > UINT32_MAX) { w->status = BA_EXT_ERR_INVALID_ARG; return; }
    const uint32_t size = (uint32_t)n;
    memcpy(w->out->ptr + w->record, &size, 4);
}

static inline uint64_t ba_ext_hash64(const char *name) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (; *name; ++name) h = (h ^ (uint8_t)*name) * 0x100000001b3ull;
    return h;
}

typedef struct BaEvalAttribute {
    const char *name;
    uint32_t domain, components;
    const float *values;
} BaEvalAttribute;
typedef struct BaEvalUv {
    const char *name;
    const float *uv; /* 2 * corner_count */
} BaEvalUv;
typedef struct BaEvalSim {
    uint32_t kind, flags, substeps;
    float stiffness, damping, gravity, thickness, friction, mass;
    const char *pins;
    uint32_t guides;                /* strands: how many are simulated, 0 = the host decides */
} BaEvalSim;
typedef struct BaEvalLinkJoint {
    uint32_t kind, a_kind, a_index, b_kind, b_index;
    float a_at[3], b_at[3], a_axis[3], b_axis[3];
    float limit[2], compliance, damping;
    const char *a_part, *b_part;    /* nullable/empty = this part (or actor root for WORLD) */
} BaEvalLinkJoint;
typedef struct BaEvalLink {
    uint32_t kind, substeps;        /* BA_EVAL_LNK_ROD (1) or BA_EVAL_LNK_BODY (2) */
    /* Rod fields (when kind == BA_EVAL_LNK_ROD): */
    uint32_t closed, collide;
    float radius, half_width, bridge;
    float kg_m, stretch_n, bend, bend_flat, twist;
    float friction[2], damping;
    int32_t layer;
    /* Body fields (when kind == BA_EVAL_LNK_BODY; reuses collide, layer, friction, radius): */
    float mass, com[3], inertia[6], angular_damping;
    uint32_t kinematic;
    const BaEvalLinkJoint *joints;
    uint32_t joint_count;
} BaEvalLink;
typedef struct BaEvalBind {
    uint32_t strand;
    const char *target;
    const char *attr;               /* nullable/empty = "link_s" */
} BaEvalBind;
typedef struct BaEvalCollider {
    uint32_t group;
    int32_t layer;
    float friction, thickness, depth;
    const uint32_t *face_groups;    /* nullable; if set, face_group_count == face_count */
    uint32_t face_group_count;
} BaEvalCollider;
typedef struct BaEvalSolid {
    uint32_t resolution, substeps;
    float young, poisson, density, damping, friction, gravity, core_depth;
    const char *pins;               /* nullable */
} BaEvalSolid;

/* A part is known by its name. As long as that stays, the scene keeps its object and all
 * that is bound to it, whatever its layout: do not put a choice such as a style into it. */
typedef struct BaEvalMesh {
    const char *name;
    uint32_t flags;
    uint64_t topology_hash;
    uint32_t vertex_count, face_count, corner_count;
    const float *positions;
    const float *normals;           /* read when a normals flag is set */
    const uint32_t *indices;
    const uint32_t *face_slots;     /* read when material_count > 1 */
    const uint8_t *face_mask;       /* read when FACE_MASK is set */
    const char *const *materials;
    uint32_t material_count;
    const BaEvalUv *uvs;
    uint32_t uv_count;
    const BaEvalAttribute *attributes;
    uint32_t attribute_count;
    uint32_t subdiv_viewport, subdiv_render;
    uint8_t color[4];
    float roughness, metallic;
    const BaEvalSim *sim;           /* nullable */
    const BaEvalLink *link;         /* nullable (LNK1 body) */
    const BaEvalBind *bind;         /* nullable (BND1) */
    const BaEvalCollider *collider_info; /* nullable (COL1) */
    const BaEvalSolid *solid;       /* nullable (SLD1) */
} BaEvalMesh;

typedef struct BaEvalCurves {
    const char *name;
    uint32_t flags;
    uint64_t topology_hash;
    uint32_t point_count, strand_count;
    const float *positions;
    const float *radii;
    const uint32_t *offsets;
    const float *surface_uv;
    const char *material;
    const BaEvalAttribute *attributes;
    uint32_t attribute_count;
    uint8_t color[4];
    float roughness;
    const BaEvalSim *sim;           /* nullable */
    const BaEvalLink *link;         /* nullable (LNK1 rod) */
} BaEvalCurves;

static inline void ba_eval_begin(BaWriter *w, uint16_t flags) {
    const uint32_t zero[6] = {0, 0, 0, 0, 0, 0};
    const uint16_t version = BA_EVAL_VERSION;
    if (w->status == BA_EXT_OK && w->out->len != 0) w->status = BA_EXT_ERR_INVALID_ARG;
    ba_w_u32(w, BA_EXT_MAGIC_EVAL_V2);
    ba_w_bytes(w, &version, 2);
    ba_w_bytes(w, &flags, 2);
    ba_w_u64(w, 0);
    ba_w_bytes(w, zero, sizeof zero);
}
static inline void ba_w_attributes(BaWriter *w, const BaEvalAttribute *a, uint32_t count,
                                   const size_t elements[4]) {
    for (uint32_t i = 0; i < count; ++i) {
        if (a[i].domain > 3 || a[i].components < 1 || a[i].components > 4) {
            if (w->status == BA_EXT_OK) w->status = BA_EXT_ERR_INVALID_ARG;
            return;
        }
        const uint8_t head[4] = {(uint8_t)a[i].domain, (uint8_t)a[i].components, 0, 0};
        ba_w_str(w, a[i].name);
        ba_w_bytes(w, head, 4);
        ba_w_array(w, a[i].values, elements[a[i].domain], 4 * (size_t)a[i].components);
    }
}
static inline void ba_w_sim(BaWriter *w, const BaEvalSim *s) {
    if (!s) return;
    const uint32_t name = s->pins ? (uint32_t)strlen(s->pins) : 0;
    ba_w_u32(w, BA_EVAL_EXTRA_SIM);
    ba_w_u32(w, 9 * 4 + 4 + ((name + 3) & ~3u) + 4);
    ba_w_u32(w, s->kind);
    ba_w_u32(w, s->flags);
    ba_w_u32(w, s->substeps);
    ba_w_f32(w, s->stiffness);
    ba_w_f32(w, s->damping);
    ba_w_f32(w, s->gravity);
    ba_w_f32(w, s->thickness);
    ba_w_f32(w, s->friction);
    ba_w_f32(w, s->mass);
    ba_w_str(w, s->pins);
    ba_w_u32(w, s->guides);
}
static inline uint32_t ba_w_str_size(const char *s) {
    const uint32_t n = s ? (uint32_t)strlen(s) : 0;
    return 4u + ((n + 3u) & ~3u);
}
static inline void ba_w_link(BaWriter *w, const BaEvalLink *l) {
    if (!l) return;
    uint32_t sz = 8u + (l->kind == BA_EVAL_LNK_ROD ? 14u * 4u : 18u * 4u) + 4u;
    for (uint32_t i = 0; i < l->joint_count; ++i) {
        sz += 21u * 4u + ba_w_str_size(l->joints[i].a_part) + ba_w_str_size(l->joints[i].b_part);
    }
    ba_w_u32(w, BA_EVAL_EXTRA_LNK);
    ba_w_u32(w, sz);
    ba_w_u32(w, l->kind);
    ba_w_u32(w, l->substeps);
    if (l->kind == BA_EVAL_LNK_ROD) {
        ba_w_u32(w, l->closed);
        ba_w_u32(w, l->collide);
        ba_w_f32(w, l->radius);
        ba_w_f32(w, l->half_width);
        ba_w_f32(w, l->bridge);
        ba_w_f32(w, l->kg_m);
        ba_w_f32(w, l->stretch_n);
        ba_w_f32(w, l->bend);
        ba_w_f32(w, l->bend_flat);
        ba_w_f32(w, l->twist);
        ba_w_f32(w, l->friction[0]);
        ba_w_f32(w, l->friction[1]);
        ba_w_f32(w, l->damping);
        ba_w_u32(w, (uint32_t)l->layer);
    } else {
        ba_w_f32(w, l->mass);
        ba_w_bytes(w, l->com, 12);
        ba_w_bytes(w, l->inertia, 24);
        ba_w_u32(w, l->collide);
        ba_w_u32(w, (uint32_t)l->layer);
        ba_w_f32(w, l->friction[0]);
        ba_w_f32(w, l->friction[1]);
        ba_w_f32(w, l->damping);
        ba_w_f32(w, l->angular_damping);
        ba_w_f32(w, l->radius);
        ba_w_u32(w, l->kinematic);
    }
    ba_w_u32(w, l->joint_count);
    for (uint32_t i = 0; i < l->joint_count; ++i) {
        const BaEvalLinkJoint *j = &l->joints[i];
        ba_w_u32(w, j->kind);
        ba_w_u32(w, j->a_kind);
        ba_w_u32(w, j->a_index);
        ba_w_u32(w, j->b_kind);
        ba_w_u32(w, j->b_index);
        ba_w_bytes(w, j->a_at, 12);
        ba_w_bytes(w, j->b_at, 12);
        ba_w_bytes(w, j->a_axis, 12);
        ba_w_bytes(w, j->b_axis, 12);
        ba_w_bytes(w, j->limit, 8);
        ba_w_f32(w, j->compliance);
        ba_w_f32(w, j->damping);
        ba_w_str(w, j->a_part);
        ba_w_str(w, j->b_part);
    }
}
static inline void ba_w_bind(BaWriter *w, const BaEvalBind *b) {
    if (!b) return;
    ba_w_u32(w, BA_EVAL_EXTRA_BND);
    ba_w_u32(w, 4u + ba_w_str_size(b->target) + ba_w_str_size(b->attr));
    ba_w_u32(w, b->strand);
    ba_w_str(w, b->target);
    ba_w_str(w, b->attr);
}
static inline void ba_w_collider(BaWriter *w, const BaEvalCollider *c) {
    if (!c) return;
    const uint32_t n = c->face_groups ? c->face_group_count : 0u;
    ba_w_u32(w, BA_EVAL_EXTRA_COL);
    ba_w_u32(w, 6u * 4u + n * 4u);
    ba_w_u32(w, c->group);
    ba_w_u32(w, (uint32_t)c->layer);
    ba_w_f32(w, c->friction);
    ba_w_f32(w, c->thickness);
    ba_w_f32(w, c->depth);
    ba_w_u32(w, n);
    if (n) ba_w_array(w, c->face_groups, n, 4);
}
static inline void ba_w_solid(BaWriter *w, const BaEvalSolid *s) {
    if (!s) return;
    ba_w_u32(w, BA_EVAL_EXTRA_SLD);
    ba_w_u32(w, 9u * 4u + ba_w_str_size(s->pins));
    ba_w_u32(w, s->resolution);
    ba_w_u32(w, s->substeps);
    ba_w_f32(w, s->young);
    ba_w_f32(w, s->poisson);
    ba_w_f32(w, s->density);
    ba_w_f32(w, s->damping);
    ba_w_f32(w, s->friction);
    ba_w_f32(w, s->gravity);
    ba_w_f32(w, s->core_depth);
    ba_w_str(w, s->pins);
}
static inline void ba_eval_mesh(BaWriter *w, const BaEvalMesh *m) {
    const size_t v = m->vertex_count, f = m->face_count, c = m->corner_count;
    const uint32_t topology = m->flags & BA_EVAL_MESH_TOPOLOGY;
    const size_t elements[4] = {v, c, f, 0};
    ba_w_record(w);
    ba_w_u32(w, m->flags);
    ba_w_u64(w, m->topology_hash);
    ba_w_u32(w, m->vertex_count);
    ba_w_u32(w, m->face_count);
    ba_w_u32(w, m->corner_count);
    ba_w_u32(w, topology ? m->uv_count : 0);
    ba_w_u32(w, m->attribute_count);
    ba_w_u32(w, m->material_count);
    ba_w_u32(w, m->subdiv_viewport);
    ba_w_u32(w, m->subdiv_render);
    ba_w_bytes(w, m->color, 4);
    ba_w_f32(w, m->roughness);
    ba_w_f32(w, m->metallic);
    ba_w_str(w, m->name);
    for (uint32_t i = 0; i < m->material_count; ++i) ba_w_str(w, m->materials[i]);
    ba_w_array(w, m->positions, v, 12);
    if (m->flags & BA_EVAL_MESH_POINT_NORMALS) ba_w_array(w, m->normals, v, 12);
    else if (m->flags & BA_EVAL_MESH_CORNER_NORMALS) ba_w_array(w, m->normals, c, 12);
    if (topology) {
        ba_w_array(w, m->indices, f, m->flags & BA_EVAL_MESH_QUADS ? 16 : 12);
        if (m->material_count > 1) ba_w_array(w, m->face_slots, f, 4);
        if (m->flags & BA_EVAL_MESH_FACE_MASK) {
            ba_w_array(w, m->face_mask, (f + 7) / 8, 1);
            ba_w_pad(w);
        }
        for (uint32_t i = 0; i < m->uv_count; ++i) {
            ba_w_str(w, m->uvs[i].name);
            ba_w_array(w, m->uvs[i].uv, c, 8);
        }
    }
    ba_w_attributes(w, m->attributes, m->attribute_count, elements);
    ba_w_sim(w, m->sim);
    ba_w_link(w, m->link);
    ba_w_bind(w, m->bind);
    ba_w_collider(w, m->collider_info);
    ba_w_solid(w, m->solid);
    ba_w_record_end(w);
    w->counts[0]++;
}
static inline void ba_eval_curves(BaWriter *w, const BaEvalCurves *g) {
    const size_t p = g->point_count, s = g->strand_count;
    const uint32_t topology = g->flags & BA_EVAL_CURVES_TOPOLOGY;
    const size_t elements[4] = {p, 0, 0, s};
    ba_w_record(w);
    ba_w_u32(w, g->flags);
    ba_w_u64(w, g->topology_hash);
    ba_w_u32(w, g->point_count);
    ba_w_u32(w, g->strand_count);
    ba_w_u32(w, g->attribute_count);
    ba_w_bytes(w, g->color, 4);
    ba_w_f32(w, g->roughness);
    ba_w_str(w, g->name);
    ba_w_str(w, g->material);
    ba_w_array(w, g->positions, p, 12);
    if (topology || (g->flags & BA_EVAL_CURVES_RADIUS)) ba_w_array(w, g->radii, p, 4);
    if (topology) {
        ba_w_array(w, g->offsets, s + 1, 4);
        if (g->flags & BA_EVAL_CURVES_SURFACE_UV) ba_w_array(w, g->surface_uv, s, 8);
    }
    ba_w_attributes(w, g->attributes, g->attribute_count, elements);
    ba_w_sim(w, g->sim);
    ba_w_link(w, g->link);
    ba_w_record_end(w);
    w->counts[1]++;
}
static inline void ba_eval_bone(BaWriter *w, const char *name, int32_t parent, const float head[3],
                                const float tail[3], const float world[12]) {
    ba_w_record(w);
    ba_w_str(w, name);
    ba_w_bytes(w, &parent, 4);
    ba_w_bytes(w, head, 12);
    ba_w_bytes(w, tail, 12);
    ba_w_bytes(w, world, 48);
    ba_w_record_end(w);
    w->counts[2]++;
}
static inline void ba_eval_metric(BaWriter *w, const char *name, float value) {
    ba_w_record(w);
    ba_w_str(w, name);
    ba_w_f32(w, value);
    ba_w_record_end(w);
    w->counts[3]++;
}
static inline int32_t ba_eval_end(BaWriter *w, uint64_t eval_ns, const void *blob, size_t bytes) {
    if (bytes > UINT32_MAX) return BA_EXT_ERR_INVALID_ARG;
    ba_w_array(w, blob, bytes, 1);
    if (w->status != BA_EXT_OK) return w->status;
    const uint32_t size = (uint32_t)bytes;
    memcpy(w->out->ptr + 8, &eval_ns, 8);
    memcpy(w->out->ptr + 16, w->counts, 16);
    memcpy(w->out->ptr + 32, &size, 4);
    return BA_EXT_OK;
}

/* Inputs: channel i in declaration order, or NULL when the call carries none. */
static inline const BaExtChannelValue *ba_inputs_channels(const uint8_t *in, size_t len,
                                                          uint32_t *count) {
    uint32_t magic = 0, channels = 0;
    if (count) *count = 0;
    if (!in || len < 24) return NULL;
    memcpy(&magic, in, 4);
    memcpy(&channels, in + 16, 4);
    if (magic != BA_EXT_MAGIC_INPUTS_V1 || channels > (len - 24) / sizeof(BaExtChannelValue))
        return NULL;
    if (count) *count = channels;
    return (const BaExtChannelValue *)(const void *)(in + 24);
}
/* True when the host already holds this topology and it need not be sent. */
static inline int ba_inputs_resident(const uint8_t *in, size_t len, uint64_t hash) {
    uint32_t channels = 0, resident = 0;
    if (!ba_inputs_channels(in, len, &channels)) return 0;
    memcpy(&resident, in + 20, 4);
    size_t at = 24 + (size_t)channels * sizeof(BaExtChannelValue);
    for (uint32_t i = 0; i < resident && len - at >= 8; ++i, at += 8) {
        uint64_t h;
        memcpy(&h, in + at, 8);
        if (h == hash) return hash != 0;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* BA_EXT_WRITE_H */
