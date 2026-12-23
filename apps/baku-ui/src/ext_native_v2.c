// Generic ba-ext v2 native dynamic extension loader & in-process evaluator bridge.
// Zero domain-specific hardcoding. Loads any native .dylib/.so exporting
// `const BaExtDescriptor *ba_ext_init(const void *host_api)` with abi_version == 2.

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BA_EXT_ABI_VERSION 2u
#define BAKU_MAX_EXT_SLOTS 64

typedef struct BaExtBuf {
    uint8_t *ptr;
    size_t   len;
    size_t   cap;
} BaExtBuf;

typedef void (*BaExtFreeBufFn)(uint8_t *ptr, size_t len, size_t cap);

typedef struct BaExtOpDesc {
    const char *name;
    const char *doc;
    uint32_t    req_tag;
    uint32_t    resp_tag;
    uint32_t    flags;
    int32_t (*call)(
        void *ctx,
        const uint8_t *req_ptr, size_t req_len,
        BaExtBuf *out_resp
    );
} BaExtOpDesc;

typedef struct BaExtStateSlotDesc {
    const char *slot_id;
    uint32_t    magic;
    uint32_t    version;
    uint32_t    byte_size;
    uint8_t     blendable;
    uint8_t     _pad[3];
    int32_t (*default_state)(void *ctx, BaExtBuf *out_state);
    int32_t (*validate_state)(void *ctx, const uint8_t *state_ptr, size_t state_len);
} BaExtStateSlotDesc;

typedef struct BaExtEvaluatorDesc {
    const char *eval_id;
    const char *slot_id;
    uint32_t    flags;
    uint32_t    _pad;
    int32_t (*eval)(
        void *ctx,
        const uint8_t *state_ptr, size_t state_len,
        float frame,
        const uint8_t *inputs_ptr, size_t inputs_len,
        BaExtBuf *out_bev2
    );
} BaExtEvaluatorDesc;

typedef struct BaExtPanelDesc {
    const char *panel_id;
    const char *title;
    const char *slot_id;
    uint32_t    flags;
    uint32_t    _pad;
    int32_t (*build_panel)(
        void *ctx,
        const uint8_t *state_ptr, size_t state_len,
        BaExtBuf *out_bpn2
    );
} BaExtPanelDesc;

typedef struct BaExtOverlayDesc {
    const char *overlay_id;
    const char *slot_id;
    uint32_t    flags;
    uint32_t    _pad;
    int32_t (*build_overlay)(
        void *ctx,
        const uint8_t *state_ptr, size_t state_len,
        float frame,
        BaExtBuf *out_bov1
    );
    int32_t (*handle_event)(
        void *ctx,
        const uint8_t *state_ptr, size_t state_len,
        const uint8_t *evt_ptr, size_t evt_len,
        BaExtBuf *out_updated_state
    );
} BaExtOverlayDesc;

typedef struct BaExtDescriptor {
    uint32_t abi_version;
    uint32_t struct_size;
    const char *ext_id;
    const char *version;
    const char *name;
    const char *summary;
    void *ctx;
    void (*shutdown)(void *ctx);
    BaExtFreeBufFn free_buf;

    const BaExtOpDesc        *ops;
    size_t                    op_count;
    const BaExtStateSlotDesc *slots;
    size_t                    slot_count;
    const BaExtEvaluatorDesc *evaluators;
    size_t                    eval_count;
    const BaExtPanelDesc     *panels;
    size_t                    panel_count;
    const BaExtOverlayDesc   *overlays;
    size_t                    overlay_count;
} BaExtDescriptor;

typedef const BaExtDescriptor *(*BaExtInitFn)(const void *host_api);
typedef void (*BloodThreadHookFn)(void);

typedef struct LoadedExtSlot {
    int64_t handle;
    void *dl_handle;
    const BaExtDescriptor *desc;
    BloodThreadHookFn thread_enter;
    BloodThreadHookFn thread_leave;
    char *library_path;
    uint8_t *pending_ptr;
    size_t pending_len;
} LoadedExtSlot;

static LoadedExtSlot g_ext_slots[BAKU_MAX_EXT_SLOTS];
static int64_t g_next_ext_handle = 1;

static LoadedExtSlot *find_slot(int64_t handle) {
    if (handle <= 0) return NULL;
    for (int i = 0; i < BAKU_MAX_EXT_SLOTS; i++) {
        if (g_ext_slots[i].handle == handle && g_ext_slots[i].desc != NULL) {
            return &g_ext_slots[i];
        }
    }
    return NULL;
}

static void free_ext_buf(const BaExtDescriptor *desc, BaExtBuf *buf) {
    if (!buf || !buf->ptr) return;
    if (desc && desc->free_buf) {
        desc->free_buf(buf->ptr, buf->len, buf->cap);
    } else {
        free(buf->ptr);
    }
    buf->ptr = NULL;
    buf->len = 0;
    buf->cap = 0;
}

static void clear_pending(LoadedExtSlot *slot) {
    if (!slot) return;
    if (slot->pending_ptr) {
        free(slot->pending_ptr);
        slot->pending_ptr = NULL;
    }
    slot->pending_len = 0;
}

static int64_t finish_buf_copy(LoadedExtSlot *slot, BaExtBuf *buf, uint8_t *out_ptr, size_t out_cap) {
    clear_pending(slot);
    if (!buf) return -1;
    if (buf->len == 0) {
        free_ext_buf(slot->desc, buf);
        return 0;
    }
    if (!buf->ptr) return -1;
    if (out_ptr && buf->len <= out_cap) {
        memcpy(out_ptr, buf->ptr, buf->len);
        int64_t n = (int64_t)buf->len;
        free_ext_buf(slot->desc, buf);
        return n;
    }
    uint8_t *copy = (uint8_t *)malloc(buf->len);
    if (!copy) {
        free_ext_buf(slot->desc, buf);
        return -1;
    }
    memcpy(copy, buf->ptr, buf->len);
    slot->pending_ptr = copy;
    slot->pending_len = buf->len;
    free_ext_buf(slot->desc, buf);
    return -2;
}

static void enter_ext(const LoadedExtSlot *slot) {
    if (slot && slot->thread_enter) slot->thread_enter();
}

static void leave_ext(const LoadedExtSlot *slot) {
    if (slot && slot->thread_leave) slot->thread_leave();
}

int64_t baku_ui_ext_load(const uint8_t *path_ptr, size_t path_len) {
    if (!path_ptr || path_len == 0 || path_len > 4095) return 0;

    int free_idx = -1;
    for (int i = 0; i < BAKU_MAX_EXT_SLOTS; i++) {
        if (g_ext_slots[i].handle == 0) {
            free_idx = i;
            break;
        }
    }
    if (free_idx < 0) return 0;

    char *path = (char *)malloc(path_len + 1);
    if (!path) return 0;
    memcpy(path, path_ptr, path_len);
    path[path_len] = '\0';

    void *dl = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        free(path);
        return 0;
    }

    BloodThreadHookFn t_enter = (BloodThreadHookFn)dlsym(dl, "blood_thread_enter");
    BloodThreadHookFn t_leave = (BloodThreadHookFn)dlsym(dl, "blood_thread_leave");
    BaExtInitFn init_fn = (BaExtInitFn)dlsym(dl, "ba_ext_init");
    if (!init_fn) {
        dlclose(dl);
        free(path);
        return 0;
    }

    if (t_enter) t_enter();
    const BaExtDescriptor *desc = init_fn(NULL);
    if (t_leave) t_leave();

    if (!desc || desc->abi_version != BA_EXT_ABI_VERSION ||
        desc->struct_size < (uint32_t)sizeof(BaExtDescriptor)) {
        dlclose(dl);
        free(path);
        return 0;
    }

    int64_t h = g_next_ext_handle++;
    if (g_next_ext_handle <= 0) g_next_ext_handle = 1;

    LoadedExtSlot *slot = &g_ext_slots[free_idx];
    memset(slot, 0, sizeof(*slot));
    slot->handle = h;
    slot->dl_handle = dl;
    slot->desc = desc;
    slot->thread_enter = t_enter;
    slot->thread_leave = t_leave;
    slot->library_path = path;
    return h;
}

int32_t baku_ui_ext_unload(int64_t handle) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot) return 0;
    clear_pending(slot);
    if (slot->desc && slot->desc->shutdown) {
        enter_ext(slot);
        slot->desc->shutdown(slot->desc->ctx);
        leave_ext(slot);
    }
    if (slot->dl_handle) dlclose(slot->dl_handle);
    if (slot->library_path) free(slot->library_path);
    memset(slot, 0, sizeof(*slot));
    return 1;
}

uint64_t baku_ui_ext_pending_len(int64_t handle) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot) return 0;
    return (uint64_t)slot->pending_len;
}

int64_t baku_ui_ext_take_pending(int64_t handle, uint8_t *out_ptr, size_t out_cap) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->pending_ptr || slot->pending_len == 0) return -1;
    if (!out_ptr || out_cap < slot->pending_len) return -2;
    size_t n = slot->pending_len;
    memcpy(out_ptr, slot->pending_ptr, n);
    clear_pending(slot);
    return (int64_t)n;
}

// Growable byte writer for BLV2 serialization
typedef struct DynBuf {
    uint8_t *data;
    size_t len;
    size_t cap;
    int oom;
} DynBuf;

static void db_ensure(DynBuf *b, size_t add) {
    if (b->oom) return;
    if (b->len + add <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2 : 512;
    while (ncap < b->len + add) ncap *= 2;
    uint8_t *np = (uint8_t *)realloc(b->data, ncap);
    if (!np) { b->oom = 1; return; }
    b->data = np;
    b->cap = ncap;
}

static void db_u8(DynBuf *b, uint8_t v) {
    db_ensure(b, 1);
    if (!b->oom) b->data[b->len++] = v;
}

static void db_u16(DynBuf *b, uint16_t v) {
    db_ensure(b, 2);
    if (!b->oom) {
        b->data[b->len++] = (uint8_t)(v & 0xffu);
        b->data[b->len++] = (uint8_t)((v >> 8) & 0xffu);
    }
}

static void db_u32(DynBuf *b, uint32_t v) {
    db_ensure(b, 4);
    if (!b->oom) {
        b->data[b->len++] = (uint8_t)(v & 0xffu);
        b->data[b->len++] = (uint8_t)((v >> 8) & 0xffu);
        b->data[b->len++] = (uint8_t)((v >> 16) & 0xffu);
        b->data[b->len++] = (uint8_t)((v >> 24) & 0xffu);
    }
}

static void db_str(DynBuf *b, const char *s) {
    if (!s) s = "";
    size_t n = strlen(s);
    db_u32(b, (uint32_t)n);
    db_ensure(b, n);
    if (!b->oom && n > 0) {
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
}

int64_t baku_ui_ext_describe_blv2(int64_t handle, uint8_t *out_ptr, size_t out_cap) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc) return -1;
    const BaExtDescriptor *d = slot->desc;

    DynBuf b = {0};
    db_u32(&b, 0x32564C42u); // BLV2
    db_u16(&b, 2u);
    db_u16(&b, 1u);
    db_str(&b, d->ext_id);
    db_str(&b, d->version);
    db_str(&b, d->name);
    db_str(&b, d->summary);
    db_str(&b, slot->library_path);

    db_u16(&b, (uint16_t)(d->ops ? d->op_count : 0));
    if (d->ops) {
        for (size_t i = 0; i < d->op_count; i++) {
            db_str(&b, d->ops[i].name);
            db_str(&b, d->ops[i].doc);
            db_u32(&b, d->ops[i].req_tag);
            db_u32(&b, d->ops[i].resp_tag);
            db_u32(&b, d->ops[i].flags);
        }
    }

    db_u16(&b, (uint16_t)(d->slots ? d->slot_count : 0));
    if (d->slots) {
        for (size_t i = 0; i < d->slot_count; i++) {
            db_str(&b, d->slots[i].slot_id);
            db_u32(&b, d->slots[i].magic);
            db_u32(&b, d->slots[i].version);
            db_u32(&b, d->slots[i].byte_size);
            db_u8(&b, d->slots[i].blendable);
        }
    }

    db_u16(&b, (uint16_t)(d->evaluators ? d->eval_count : 0));
    if (d->evaluators) {
        for (size_t i = 0; i < d->eval_count; i++) {
            db_str(&b, d->evaluators[i].eval_id);
            db_str(&b, d->evaluators[i].slot_id);
            db_u32(&b, d->evaluators[i].flags);
        }
    }

    db_u16(&b, (uint16_t)(d->panels ? d->panel_count : 0));
    if (d->panels) {
        for (size_t i = 0; i < d->panel_count; i++) {
            db_str(&b, d->panels[i].panel_id);
            db_str(&b, d->panels[i].title);
            db_str(&b, d->panels[i].slot_id);
            db_u32(&b, d->panels[i].flags);
        }
    }

    db_u16(&b, (uint16_t)(d->overlays ? d->overlay_count : 0));
    if (d->overlays) {
        for (size_t i = 0; i < d->overlay_count; i++) {
            db_str(&b, d->overlays[i].overlay_id);
            db_str(&b, d->overlays[i].slot_id);
            db_u32(&b, d->overlays[i].flags);
        }
    }

    if (b.oom) {
        free(b.data);
        return -1;
    }
    clear_pending(slot);
    if (out_ptr && b.len <= out_cap) {
        memcpy(out_ptr, b.data, b.len);
        int64_t n = (int64_t)b.len;
        free(b.data);
        return n;
    }
    slot->pending_ptr = b.data;
    slot->pending_len = b.len;
    return -2;
}

int64_t baku_ui_ext_eval(
    int64_t handle,
    uint32_t eval_idx,
    const uint8_t *slot_ptr, size_t slot_len,
    float frame,
    const uint8_t *inputs_ptr, size_t inputs_len,
    uint8_t *out_ptr, size_t out_cap
) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc || !slot->desc->evaluators || eval_idx >= slot->desc->eval_count) return -1;
    const BaExtEvaluatorDesc *ev = &slot->desc->evaluators[eval_idx];
    if (!ev->eval) return -1;

    BaExtBuf buf = {0};
    enter_ext(slot);
    int32_t rc = ev->eval(slot->desc->ctx, slot_ptr, slot_len, frame, inputs_ptr, inputs_len, &buf);
    leave_ext(slot);
    if (rc != 0) {
        free_ext_buf(slot->desc, &buf);
        return -1;
    }
    return finish_buf_copy(slot, &buf, out_ptr, out_cap);
}

int64_t baku_ui_ext_build_panel(
    int64_t handle,
    uint32_t panel_idx,
    const uint8_t *slot_ptr, size_t slot_len,
    uint8_t *out_ptr, size_t out_cap
) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc || !slot->desc->panels || panel_idx >= slot->desc->panel_count) return -1;
    const BaExtPanelDesc *pn = &slot->desc->panels[panel_idx];
    if (!pn->build_panel) return -1;

    BaExtBuf buf = {0};
    enter_ext(slot);
    int32_t rc = pn->build_panel(slot->desc->ctx, slot_ptr, slot_len, &buf);
    leave_ext(slot);
    if (rc != 0) {
        free_ext_buf(slot->desc, &buf);
        return -1;
    }
    return finish_buf_copy(slot, &buf, out_ptr, out_cap);
}

int64_t baku_ui_ext_build_overlay(
    int64_t handle,
    uint32_t overlay_idx,
    const uint8_t *slot_ptr, size_t slot_len,
    float frame,
    uint8_t *out_ptr, size_t out_cap
) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc || !slot->desc->overlays || overlay_idx >= slot->desc->overlay_count) return -1;
    const BaExtOverlayDesc *ov = &slot->desc->overlays[overlay_idx];
    if (!ov->build_overlay) return -1;

    BaExtBuf buf = {0};
    enter_ext(slot);
    int32_t rc = ov->build_overlay(slot->desc->ctx, slot_ptr, slot_len, frame, &buf);
    leave_ext(slot);
    if (rc != 0) {
        free_ext_buf(slot->desc, &buf);
        return -1;
    }
    return finish_buf_copy(slot, &buf, out_ptr, out_cap);
}

int64_t baku_ui_ext_overlay_event(
    int64_t handle,
    uint32_t overlay_idx,
    const uint8_t *slot_ptr, size_t slot_len,
    const uint8_t *evt_ptr, size_t evt_len,
    uint8_t *out_ptr, size_t out_cap
) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc || !slot->desc->overlays || overlay_idx >= slot->desc->overlay_count) return -1;
    const BaExtOverlayDesc *ov = &slot->desc->overlays[overlay_idx];
    if (!ov->handle_event) return -1;

    BaExtBuf buf = {0};
    enter_ext(slot);
    int32_t rc = ov->handle_event(slot->desc->ctx, slot_ptr, slot_len, evt_ptr, evt_len, &buf);
    leave_ext(slot);
    if (rc != 0) {
        free_ext_buf(slot->desc, &buf);
        return -1;
    }
    return finish_buf_copy(slot, &buf, out_ptr, out_cap);
}

int64_t baku_ui_ext_default_state(
    int64_t handle,
    uint32_t slot_idx,
    uint8_t *out_ptr, size_t out_cap
) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc || !slot->desc->slots || slot_idx >= slot->desc->slot_count) return -1;
    const BaExtStateSlotDesc *st = &slot->desc->slots[slot_idx];
    if (!st->default_state) return -1;

    BaExtBuf buf = {0};
    enter_ext(slot);
    int32_t rc = st->default_state(slot->desc->ctx, &buf);
    leave_ext(slot);
    if (rc != 0) {
        free_ext_buf(slot->desc, &buf);
        return -1;
    }
    return finish_buf_copy(slot, &buf, out_ptr, out_cap);
}

int32_t baku_ui_ext_validate_state(
    int64_t handle,
    uint32_t slot_idx,
    const uint8_t *slot_ptr, size_t slot_len
) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc || !slot->desc->slots || slot_idx >= slot->desc->slot_count) return 0;
    const BaExtStateSlotDesc *st = &slot->desc->slots[slot_idx];
    if (!st->validate_state) return 1;

    enter_ext(slot);
    int32_t rc = st->validate_state(slot->desc->ctx, slot_ptr, slot_len);
    leave_ext(slot);
    return rc == 0 ? 1 : 0;
}

int64_t baku_ui_ext_call_op(
    int64_t handle,
    uint32_t op_idx,
    const uint8_t *req_ptr, size_t req_len,
    uint8_t *out_ptr, size_t out_cap
) {
    LoadedExtSlot *slot = find_slot(handle);
    if (!slot || !slot->desc || !slot->desc->ops || op_idx >= slot->desc->op_count) return -1;
    const BaExtOpDesc *op = &slot->desc->ops[op_idx];
    if (!op->call) return -1;

    BaExtBuf buf = {0};
    enter_ext(slot);
    int32_t rc = op->call(slot->desc->ctx, req_ptr, req_len, &buf);
    leave_ext(slot);
    if (rc != 0) {
        free_ext_buf(slot->desc, &buf);
        return -1;
    }
    return finish_buf_copy(slot, &buf, out_ptr, out_cap);
}