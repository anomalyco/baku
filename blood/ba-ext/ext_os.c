/* Low-level C11 OS/ABI glue for pure-Blood ba-ext (ABI v3, symbol prefix ba_exos_).
 * Handles dynamic library loading, host lookup trampoline, BaExtBuffer callbacks,
 * registration recording, and callback invocation with the Blood trap firewall.
 * All manifest parsing, codecs, registration validation and registry logic live
 * in pure Blood. */

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#endif

#include <limits.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXOS_OK 0
#define EXOS_ERR_INVALID_ARG 1
#define EXOS_ERR_INVALID_HANDLE 2
#define EXOS_ERR_BUFFER_TOO_SMALL 3
#define EXOS_ERR_IO 4
#define EXOS_ERR_ENGINE 5
#define EXOS_ERR_PANIC 6
#define EXOS_ERR_VALIDATION 7
#define EXOS_ERR_NOT_FOUND 8

#define EXOS_ABI_VERSION 3u
#define EXOS_BLOOD_REG_MAGIC 0x424c4f44u /* "BLOD" */

_Static_assert(sizeof(float) == sizeof(uint32_t), "ba-ext requires 32-bit float");

typedef struct BaExtBuffer BaExtBuffer;
typedef int32_t (*ExosBufReserveFn)(BaExtBuffer *buf, size_t min_cap);

struct BaExtBuffer {
    uint8_t *ptr;
    size_t len;
    size_t cap;
    ExosBufReserveFn reserve;
    void *user;
};

typedef void *(*ExosLookupFn)(const uint8_t *name_ptr, size_t name_len);
typedef int32_t (*ExosEnterFn)(void);
typedef void (*ExosLeaveFn)(void);
typedef int32_t (*ExosTrapFn)(void);
typedef const char *(*ExosTrapMsgFn)(void);
typedef void (*ExosShutdownFn)(void *ctx);
typedef int32_t (*ExosOpCallFn)(void *ctx, uint64_t scene, const uint8_t *req, size_t req_len, BaExtBuffer *out);
typedef int32_t (*ExosSlotDefaultFn)(void *ctx, BaExtBuffer *out);
typedef int32_t (*ExosSlotValidateFn)(void *ctx, const uint8_t *data, size_t len);
typedef int32_t (*ExosSlotBlendFn)(void *ctx, const uint8_t *a, size_t alen, const uint8_t *b, size_t blen, float t, BaExtBuffer *out);
typedef int32_t (*ExosEvalFn)(void *ctx, const uint8_t *slot, size_t slot_len, float frame, const uint8_t *inputs, size_t inputs_len, BaExtBuffer *out);
typedef int32_t (*ExosPanelBuildFn)(void *ctx, const uint8_t *slot, size_t slot_len, BaExtBuffer *out);
typedef int32_t (*ExosOverlayBuildFn)(void *ctx, const uint8_t *slot, size_t slot_len, float frame, BaExtBuffer *out);
typedef int32_t (*ExosOverlayEventFn)(void *ctx, const uint8_t *slot, size_t slot_len, const uint8_t *ev, size_t ev_len, BaExtBuffer *out);
typedef int32_t (*ExosActorSetupFn)(void *ctx, uint64_t scene, const char *entity, const uint8_t *state, size_t state_len);
typedef int32_t (*ExosLibraryListFn)(void *ctx, BaExtBuffer *out);
typedef int32_t (*ExosLibraryApplyFn)(void *ctx, const char *item, const uint8_t *state, size_t state_len, BaExtBuffer *out);
typedef int32_t (*ExosInitBloodFn)(uint32_t abi_version, const uint8_t *assets_ptr, size_t assets_len, ExosLookupFn lookup, void *reg_ctx);

typedef struct ExosDepthEntry {
    uintptr_t key;
    uint64_t depth;
} ExosDepthEntry;

typedef struct ExosThread ExosThread;
typedef struct ExosCallState ExosCallState;

typedef struct ExosRegCtx {
    uint32_t magic;
    uint32_t pad;
    ExosThread *thread;
} ExosRegCtx;

struct ExosThread {
    ExosCallState *active_call;
    uint8_t *res_out;
    size_t res_out_len;
    size_t res_out_cap;
    int32_t res_out_invalid;
    uint8_t *reg_buf;
    size_t reg_len;
    size_t reg_cap;
    int32_t reg_first_error;
    ExosRegCtx reg_ctx;
    int32_t meta_seen;
    int32_t shutdown_seen;
    uint8_t *lib_path;
    size_t lib_path_len;
    size_t lib_path_cap;
    uint8_t *last_error;
    size_t last_error_len;
    size_t last_error_cap;
    int32_t trap_code;
    uint8_t *trap_msg;
    size_t trap_msg_len;
    size_t trap_msg_cap;
    ExosDepthEntry *depths;
    size_t depths_len;
    size_t depths_cap;
};

#ifdef _WIN32
static INIT_ONCE g_exos_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_exos_tls_fls = FLS_OUT_OF_INDEXES;
static _Thread_local ExosThread *g_exos_tls_ptr = NULL;

static VOID WINAPI exos_tls_destroy(PVOID raw) {
    ExosThread *t = (ExosThread *)raw;
    g_exos_tls_ptr = NULL;
    if (t) {
        free(t->res_out);
        free(t->reg_buf);
        free(t->lib_path);
        free(t->last_error);
        free(t->trap_msg);
        free(t->depths);
        free(t);
    }
}

static BOOL CALLBACK exos_tls_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    g_exos_tls_fls = FlsAlloc(exos_tls_destroy);
    return g_exos_tls_fls != FLS_OUT_OF_INDEXES ? TRUE : FALSE;
}

static ExosThread *exos_tls_get(int create) {
    if (g_exos_tls_ptr) {
        return g_exos_tls_ptr;
    }
    if (!create) {
        return NULL;
    }
    ExosThread *t = (ExosThread *)calloc(1, sizeof(ExosThread));
    if (!t) {
        return NULL;
    }
    t->reg_ctx.thread = t;
    if (!InitOnceExecuteOnce(&g_exos_tls_once, exos_tls_init, NULL, NULL)
        || !FlsSetValue(g_exos_tls_fls, t)) {
        free(t);
        return NULL;
    }
    g_exos_tls_ptr = t;
    return t;
}
#else
static pthread_once_t g_exos_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_exos_tls_key;
static _Thread_local ExosThread *g_exos_tls_ptr = NULL;

static void exos_tls_destroy_ptr(void *raw) {
    ExosThread *t = (ExosThread *)raw;
    g_exos_tls_ptr = NULL;
    if (t) {
        free(t->res_out);
        free(t->reg_buf);
        free(t->lib_path);
        free(t->last_error);
        free(t->trap_msg);
        free(t->depths);
        free(t);
    }
}

static void exos_tls_key_init(void) {
    (void)pthread_key_create(&g_exos_tls_key, exos_tls_destroy_ptr);
}

static ExosThread *exos_tls_get(int create) {
    if (g_exos_tls_ptr) {
        return g_exos_tls_ptr;
    }
    if (!create) {
        return NULL;
    }
    ExosThread *t = (ExosThread *)calloc(1, sizeof(ExosThread));
    if (!t) {
        return NULL;
    }
    t->reg_ctx.thread = t;
    (void)pthread_once(&g_exos_tls_once, exos_tls_key_init);
    if (pthread_setspecific(g_exos_tls_key, t) != 0) {
        free(t);
        return NULL;
    }
    g_exos_tls_ptr = t;
    return t;
}
#endif

static int32_t exos_out_reserve(BaExtBuffer *buf, size_t min_cap);
static _Atomic(uintptr_t) g_exos_default_lookup = 0;
static _Thread_local ExosLookupFn g_exos_active_lookup = NULL;

static int exos_reserve_bytes(uint8_t **ptr, size_t *cap, size_t need) {
    if (*cap >= need) {
        return 1;
    }
    size_t next = *cap ? *cap : 64u;
    while (next < need) {
        if (next > SIZE_MAX / 2u) {
            next = need;
            break;
        }
        next *= 2u;
    }
    if (next < need) {
        return 0;
    }
    uint8_t *grown = (uint8_t *)realloc(*ptr, next);
    if (!grown) {
        return 0;
    }
    *ptr = grown;
    *cap = next;
    return 1;
}

static int exos_bytes_assign(uint8_t **ptr, size_t *len, size_t *cap, const uint8_t *src, size_t n) {
    if (n > 0u && !src) {
        *len = 0u;
        return 0;
    }
    if (!exos_reserve_bytes(ptr, cap, n)) {
        return 0;
    }
    if (n > 0u) {
        memcpy(*ptr, src, n);
    }
    *len = n;
    return 1;
}

static void exos_set_last_error(ExosThread *t, const char *msg) {
    const uint8_t *unused = NULL;
    (void)unused;
    if (!t) {
        return;
    }
    if (!msg) {
        msg = "";
    }
    size_t n = strlen(msg);
    (void)exos_bytes_assign(&t->last_error, &t->last_error_len, &t->last_error_cap, (const uint8_t *)msg, n);
}

/* =========================================================================
 * Host OS / architecture reporting
 * ========================================================================= */

uint8_t ba_exos_host_os(void) {
#if defined(_WIN32)
    return 2u;
#elif defined(__APPLE__)
    return 1u;
#else
    return 0u;
#endif
}

uint8_t ba_exos_host_arch(void) {
#if defined(__x86_64__) || defined(__amd64__) || defined(_M_X64)
    return 0u;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return 1u;
#else
    return 2u;
#endif
}

/* =========================================================================
 * Dynamic library loading
 * ========================================================================= */

static char *exos_dup_cstr(const uint8_t *src, size_t n) {
    if (n > 0u && !src) {
        return NULL;
    }
    if (n > 0u && memchr(src, 0, n) != NULL) {
        return NULL;
    }
    char *out = (char *)malloc(n + 1u);
    if (!out) {
        return NULL;
    }
    if (n > 0u) {
        memcpy(out, src, n);
    }
    out[n] = '\0';
    return out;
}

#if defined(_WIN32)
static wchar_t *exos_utf8_to_wide(const uint8_t *src, size_t n) {
    if (n > 0u && !src) {
        return NULL;
    }
    if (n > 0u && memchr(src, 0, n) != NULL) {
        return NULL;
    }
    if (n > (size_t)INT_MAX) {
        return NULL;
    }
    int in_len = (int)n;
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)src, in_len, NULL, 0);
    if (wlen <= 0 && n > 0u) {
        return NULL;
    }
    size_t count = (size_t)(wlen > 0 ? wlen : 0) + 1u;
    if (count > SIZE_MAX / sizeof(wchar_t)) {
        return NULL;
    }
    wchar_t *w = (wchar_t *)malloc(count * sizeof(wchar_t));
    if (!w) {
        return NULL;
    }
    if (wlen > 0) {
        (void)MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)src, in_len, w, wlen);
    }
    w[wlen > 0 ? (size_t)wlen : 0u] = L'\0';
    return w;
}

static void exos_set_last_error_win(ExosThread *t, const char *what, DWORD code) {
    if (!t) {
        return;
    }
    char *msg = NULL;
    DWORD n = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL,
        code,
        0,
        (LPSTR)&msg,
        0,
        NULL
    );
    if (n > 0u && msg) {
        size_t mlen = strlen(msg);
        while (mlen > 0u && (msg[mlen - 1u] == '\n' || msg[mlen - 1u] == '\r')) {
            mlen--;
        }
        size_t wlen = strlen(what);
        size_t total = wlen + 2u + mlen;
        uint8_t *joined = (uint8_t *)malloc(total);
        if (joined) {
            memcpy(joined, what, wlen);
            joined[wlen] = ':';
            joined[wlen + 1u] = ' ';
            memcpy(joined + wlen + 2u, msg, mlen);
            (void)exos_bytes_assign(&t->last_error, &t->last_error_len, &t->last_error_cap, joined, total);
            free(joined);
        }
        LocalFree(msg);
        return;
    }
    if (msg) {
        LocalFree(msg);
    }
    exos_set_last_error(t, what);
}
#endif

uint64_t ba_exos_lib_open(const uint8_t *path_ptr, size_t path_len) {
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return 0u;
    }
    exos_set_last_error(t, "");
#if defined(_WIN32)
    wchar_t *w = exos_utf8_to_wide(path_ptr, path_len);
    if (!w) {
        exos_set_last_error(t, "path is not valid UTF-8");
        return 0u;
    }
    HMODULE mod = LoadLibraryW(w);
    if (!mod) {
        exos_set_last_error_win(t, "LoadLibraryW failed", GetLastError());
        free(w);
        return 0u;
    }
    free(w);
    return (uint64_t)(uintptr_t)mod;
#else
    char *copy = exos_dup_cstr(path_ptr, path_len);
    if (!copy) {
        exos_set_last_error(t, "path contains NUL or invalid pointer");
        return 0u;
    }
    (void)dlerror();
    void *handle = dlopen(copy, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char *err = dlerror();
        exos_set_last_error(t, err ? err : "dlopen failed");
        free(copy);
        return 0u;
    }
    free(copy);
    return (uint64_t)(uintptr_t)handle;
#endif
}

uint64_t ba_exos_lib_sym(uint64_t handle, const uint8_t *name_ptr, size_t name_len) {
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return 0u;
    }
    if (handle == 0u) {
        exos_set_last_error(t, "dlsym: null handle");
        return 0u;
    }
    char *copy = exos_dup_cstr(name_ptr, name_len);
    if (!copy) {
        exos_set_last_error(t, "symbol name contains NUL or invalid pointer");
        return 0u;
    }
#if defined(_WIN32)
    FARPROC sym = GetProcAddress((HMODULE)(uintptr_t)handle, copy);
    free(copy);
    if (!sym) {
        exos_set_last_error_win(t, "GetProcAddress failed", GetLastError());
        return 0u;
    }
    uintptr_t raw = 0u;
    size_t n = sizeof(raw) < sizeof(sym) ? sizeof(raw) : sizeof(sym);
    memcpy(&raw, &sym, n);
    return (uint64_t)raw;
#else
    (void)dlerror();
    void *sym = dlsym((void *)(uintptr_t)handle, copy);
    const char *err = dlerror();
    free(copy);
    if (err) {
        exos_set_last_error(t, err);
        return 0u;
    }
    return (uint64_t)(uintptr_t)sym;
#endif
}

int32_t ba_exos_lib_close(uint64_t handle) {
    if (handle == 0u) {
        return 0;
    }
#if defined(_WIN32)
    return FreeLibrary((HMODULE)(uintptr_t)handle) ? 0 : -1;
#else
    return dlclose((void *)(uintptr_t)handle) == 0 ? 0 : -1;
#endif
}

int32_t ba_exos_probe_library_loadable(const uint8_t *path_ptr, size_t path_len) {
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return -1;
    }
    exos_set_last_error(t, "");
#if defined(_WIN32)
    wchar_t *w = exos_utf8_to_wide(path_ptr, path_len);
    if (!w) {
        exos_set_last_error(t, "path is not valid UTF-8");
        return -1;
    }
    HMODULE mod = LoadLibraryW(w);
    if (!mod) {
        exos_set_last_error_win(t, "LoadLibraryW failed", GetLastError());
        free(w);
        return -1;
    }
    (void)FreeLibrary(mod);
    free(w);
    return 0;
#else
    char *copy = exos_dup_cstr(path_ptr, path_len);
    if (!copy) {
        exos_set_last_error(t, "path contains NUL or invalid pointer");
        return -1;
    }
    (void)dlerror();
    void *handle = dlopen(copy, RTLD_NOW | RTLD_LOCAL);
    free(copy);
    if (!handle) {
        const char *err = dlerror();
        exos_set_last_error(t, err ? err : "dlopen failed");
        return -1;
    }
    /* Keep the probe handle mapped: Blood cdylibs register TLS destructors. */
    return 0;
#endif
}

uint64_t ba_exos_last_error_len(void) {
    ExosThread *t = exos_tls_get(0);
    return t ? (uint64_t)t->last_error_len : 0u;
}

uint64_t ba_exos_last_error_copy(uint8_t *dst, size_t dst_len) {
    ExosThread *t = exos_tls_get(0);
    if (!t || !dst || dst_len == 0u || t->last_error_len == 0u) {
        return 0u;
    }
    size_t n = t->last_error_len < dst_len ? t->last_error_len : dst_len;
    memcpy(dst, t->last_error, n);
    return (uint64_t)n;
}

/* =========================================================================
 * Host lookup trampoline + default/active lookup state
 * ========================================================================= */

static int exos_is_finite_f32(float v) {
    return (v == v) && ((v - v) == 0.0f);
}

static int exos_utf8_valid(const uint8_t *s, size_t n) {
    size_t i = 0u;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80u) {
            i++;
            continue;
        }
        size_t need = 0u;
        uint32_t cp = 0u;
        if ((c & 0xe0u) == 0xc0u) {
            need = 1u;
            cp = (uint32_t)(c & 0x1fu);
            if (cp < 2u) {
                return 0;
            }
        } else if ((c & 0xf0u) == 0xe0u) {
            need = 2u;
            cp = (uint32_t)(c & 0x0fu);
        } else if ((c & 0xf8u) == 0xf0u) {
            need = 3u;
            cp = (uint32_t)(c & 0x07u);
            if (cp > 4u) {
                return 0;
            }
        } else {
            return 0;
        }
        if (i + need >= n) {
            return 0;
        }
        for (size_t j = 1u; j <= need; j++) {
            uint8_t b = s[i + j];
            if ((b & 0xc0u) != 0x80u) {
                return 0;
            }
            cp = (cp << 6) | (uint32_t)(b & 0x3fu);
        }
        if (need == 2u && cp < 0x800u) {
            return 0;
        }
        if (need == 3u && cp < 0x10000u) {
            return 0;
        }
        if (cp >= 0xd800u && cp <= 0xdfffu) {
            return 0;
        }
        if (cp > 0x10ffffu) {
            return 0;
        }
        i += need + 1u;
    }
    return 1;
}

/* Registration record tags. All integers and floats are packed little-endian. */
#define EXOS_REC_META 1u
#define EXOS_REC_SHUTDOWN 2u
#define EXOS_REC_OP 3u
#define EXOS_REC_SLOT 4u
#define EXOS_REC_EVAL 5u
#define EXOS_REC_ACTOR 6u
#define EXOS_REC_CHANNEL 7u
#define EXOS_REC_PANEL 8u
#define EXOS_REC_OVERLAY 9u
#define EXOS_REC_LIBRARY 10u

static void exos_put_u32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void exos_put_u64(uint8_t *dst, uint64_t v) {
    for (size_t i = 0u; i < 8u; i++) {
        dst[i] = (uint8_t)((v >> (i * 8u)) & 0xffu);
    }
}

static uint32_t exos_get_u32(const uint8_t *src) {
    return (uint32_t)src[0]
        | ((uint32_t)src[1] << 8)
        | ((uint32_t)src[2] << 16)
        | ((uint32_t)src[3] << 24);
}

static int exos_reg_append_raw(ExosThread *t, const uint8_t *data, size_t n) {
    if (n > SIZE_MAX - t->reg_len) {
        t->reg_first_error = EXOS_ERR_BUFFER_TOO_SMALL;
        return 0;
    }
    size_t need = t->reg_len + n;
    if (!exos_reserve_bytes(&t->reg_buf, &t->reg_cap, need)) {
        t->reg_first_error = EXOS_ERR_BUFFER_TOO_SMALL;
        return 0;
    }
    if (n > 0u) {
        memcpy(t->reg_buf + t->reg_len, data, n);
    }
    t->reg_len = need;
    return 1;
}

static int exos_reg_append_u8(ExosThread *t, uint8_t v) {
    return exos_reg_append_raw(t, &v, 1u);
}

static int exos_reg_append_u32(ExosThread *t, uint32_t v) {
    uint8_t b[4];
    exos_put_u32(b, v);
    return exos_reg_append_raw(t, b, 4u);
}

static int exos_reg_append_u64(ExosThread *t, uint64_t v) {
    uint8_t b[8];
    exos_put_u64(b, v);
    return exos_reg_append_raw(t, b, 8u);
}

static int exos_reg_append_str(ExosThread *t, const uint8_t *s, size_t n) {
    if (n > 0xffffffffu) {
        return 0;
    }
    if (!exos_reg_append_u32(t, (uint32_t)n)) {
        return 0;
    }
    return n == 0u || exos_reg_append_raw(t, s, n);
}

static int exos_reg_str_ok(const uint8_t *ptr, size_t len) {
    if (len == 0u) {
        return 1;
    }
    if (!ptr) {
        return 0;
    }
    if (memchr(ptr, 0, len) != NULL) {
        return 0;
    }
    return exos_utf8_valid(ptr, len);
}

static int exos_read_u32_at(const uint8_t *b, size_t len, size_t *pos, uint32_t *out) {
    if (*pos > len || len - *pos < 4u) {
        return 0;
    }
    *out = exos_get_u32(b + *pos);
    *pos += 4u;
    return 1;
}

static int exos_skip_bytes(const uint8_t *b, size_t len, size_t *pos, size_t n) {
    (void)b;
    if (*pos > len || len - *pos < n) {
        return 0;
    }
    *pos += n;
    return 1;
}

static int exos_skip_str(const uint8_t *b, size_t len, size_t *pos) {
    uint32_t n = 0u;
    if (!exos_read_u32_at(b, len, pos, &n)) {
        return 0;
    }
    return exos_skip_bytes(b, len, pos, (size_t)n);
}

/* Returns 1 when tag matches and keys were captured, 0 otherwise; *ok=0 on malformed buffer. */
static int exos_reg_record_scan(
    const ExosThread *t,
    uint8_t want_tag,
    int need_second,
    const uint8_t *key1,
    size_t key1_len,
    const uint8_t *key2,
    size_t key2_len,
    int *ok
) {
    *ok = 1;
    const uint8_t *b = t->reg_buf;
    size_t len = t->reg_len;
    size_t pos = 0u;
    while (pos < len) {
        uint8_t tag = b[pos];
        pos += 1u;
        int match = 0;
        if (tag == want_tag) {
            /* Capture first two strings without consuming the scan cursor. */
            size_t q = pos;
            uint32_t n1 = 0u, n2 = 0u;
            if (!exos_read_u32_at(b, len, &q, &n1) || !exos_skip_bytes(b, len, &q, 0u)) {
                *ok = 0;
                return 0;
            }
            if (q > len || len - q < (size_t)n1) {
                *ok = 0;
                return 0;
            }
            const uint8_t *s1 = b + q;
            q += (size_t)n1;
            int first_eq = ((size_t)n1 == key1_len) && (n1 == 0u || memcmp(s1, key1, (size_t)n1) == 0);
            if (first_eq) {
                if (!need_second) {
                    match = 1;
                } else if (exos_read_u32_at(b, len, &q, &n2)) {
                    if (q <= len && len - q >= (size_t)n2) {
                        const uint8_t *s2 = b + q;
                        match = ((size_t)n2 == key2_len) && (n2 == 0u || memcmp(s2, key2, (size_t)n2) == 0);
                    } else {
                        *ok = 0;
                        return 0;
                    }
                } else {
                    *ok = 0;
                    return 0;
                }
            }
        }
        /* Advance past record payload. */
        size_t p = pos;
        int good = 0;
        switch (tag) {
            case EXOS_REC_META:
                good = exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_bytes(b, len, &p, 8u);
                break;
            case EXOS_REC_SHUTDOWN:
                good = exos_skip_bytes(b, len, &p, 8u);
                break;
            case EXOS_REC_OP:
                good = exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_bytes(b, len, &p, 20u);
                break;
            case EXOS_REC_SLOT:
                good = exos_skip_str(b, len, &p) && exos_skip_bytes(b, len, &p, 36u);
                break;
            case EXOS_REC_EVAL:
                good = exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_bytes(b, len, &p, 12u);
                break;
            case EXOS_REC_ACTOR:
                good = exos_skip_str(b, len, &p) && exos_skip_bytes(b, len, &p, 12u);
                break;
            case EXOS_REC_CHANNEL:
                good = exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_bytes(b, len, &p, 32u);
                break;
            case EXOS_REC_PANEL:
                good = exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_str(b, len, &p) && exos_skip_bytes(b, len, &p, 12u);
                break;
            case EXOS_REC_OVERLAY:
                good = exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_bytes(b, len, &p, 20u);
                break;
            case EXOS_REC_LIBRARY:
                good = exos_skip_str(b, len, &p) && exos_skip_str(b, len, &p)
                    && exos_skip_str(b, len, &p) && exos_skip_bytes(b, len, &p, 20u);
                break;
            default:
                *ok = 0;
                return 0;
        }
        if (!good) {
            *ok = 0;
            return 0;
        }
        if (match) {
            return 1;
        }
        pos = p;
    }
    return 0;
}

static int exos_reg_has_one(const ExosThread *t, uint8_t tag, const uint8_t *key, size_t key_len) {
    int ok = 1;
    int got = exos_reg_record_scan(t, tag, 0, key, key_len, NULL, 0u, &ok);
    return got != 0;
}

static int exos_reg_has_channel(const ExosThread *t, const uint8_t *eval_id, size_t eval_len, const uint8_t *name, size_t name_len) {
    int ok = 1;
    int got = exos_reg_record_scan(t, EXOS_REC_CHANNEL, 1, eval_id, eval_len, name, name_len, &ok);
    return got != 0;
}

static ExosThread *exos_reg_thread(void *reg_ctx) {
    if (!reg_ctx) {
        return NULL;
    }
    ExosRegCtx *ctx = (ExosRegCtx *)reg_ctx;
    if (ctx->magic != EXOS_BLOOD_REG_MAGIC) {
        return NULL;
    }
    ExosThread *t = ctx->thread;
    if (!t || t != exos_tls_get(0)) {
        return NULL;
    }
    return t;
}

static int32_t exos_reg_fail(ExosThread *t, int32_t status) {
    if (t && t->reg_first_error == 0) {
        t->reg_first_error = status;
    }
    return status;
}

/* =========================================================================
 * Registration callbacks (resolved through host lookup as ba_ext_reg_*)
 * ========================================================================= */

int32_t ba_exos_reg_meta(
    void *reg_ctx,
    const uint8_t *ext_id_ptr,
    size_t ext_id_len,
    const uint8_t *version_ptr,
    size_t version_len,
    const uint8_t *name_ptr,
    size_t name_len,
    const uint8_t *summary_ptr,
    size_t summary_len,
    uint64_t ext_ctx
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(ext_id_ptr, ext_id_len) || !exos_reg_str_ok(version_ptr, version_len)
        || !exos_reg_str_ok(name_ptr, name_len) || !exos_reg_str_ok(summary_ptr, summary_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (t->meta_seen) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_META)
        || !exos_reg_append_str(t, ext_id_ptr, ext_id_len)
        || !exos_reg_append_str(t, version_ptr, version_len)
        || !exos_reg_append_str(t, name_ptr, name_len)
        || !exos_reg_append_str(t, summary_ptr, summary_len)
        || !exos_reg_append_u64(t, ext_ctx)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    t->meta_seen = 1;
    return EXOS_OK;
}

int32_t ba_exos_reg_shutdown(void *reg_ctx, uint64_t shutdown_fp) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (t->shutdown_seen) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_SHUTDOWN) || !exos_reg_append_u64(t, shutdown_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    t->shutdown_seen = 1;
    return EXOS_OK;
}

int32_t ba_exos_reg_op(
    void *reg_ctx,
    const uint8_t *name_ptr,
    size_t name_len,
    const uint8_t *doc_ptr,
    size_t doc_len,
    uint32_t req_schema_tag,
    uint32_t resp_schema_tag,
    uint32_t flags,
    uint64_t call_fp
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(name_ptr, name_len) || !exos_reg_str_ok(doc_ptr, doc_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (exos_reg_has_one(t, EXOS_REC_OP, name_ptr, name_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_OP)
        || !exos_reg_append_str(t, name_ptr, name_len)
        || !exos_reg_append_str(t, doc_ptr, doc_len)
        || !exos_reg_append_u32(t, req_schema_tag)
        || !exos_reg_append_u32(t, resp_schema_tag)
        || !exos_reg_append_u32(t, flags)
        || !exos_reg_append_u64(t, call_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_slot(
    void *reg_ctx,
    const uint8_t *slot_id_ptr,
    size_t slot_id_len,
    uint32_t magic,
    uint32_t version,
    uint32_t byte_size,
    uint64_t default_fp,
    uint64_t validate_fp,
    uint64_t blend_fp
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(slot_id_ptr, slot_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (exos_reg_has_one(t, EXOS_REC_SLOT, slot_id_ptr, slot_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_SLOT)
        || !exos_reg_append_str(t, slot_id_ptr, slot_id_len)
        || !exos_reg_append_u32(t, magic)
        || !exos_reg_append_u32(t, version)
        || !exos_reg_append_u32(t, byte_size)
        || !exos_reg_append_u64(t, default_fp)
        || !exos_reg_append_u64(t, validate_fp)
        || !exos_reg_append_u64(t, blend_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_eval(
    void *reg_ctx,
    const uint8_t *eval_id_ptr,
    size_t eval_id_len,
    const uint8_t *slot_id_ptr,
    size_t slot_id_len,
    uint32_t flags,
    uint64_t eval_fp
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(eval_id_ptr, eval_id_len) || !exos_reg_str_ok(slot_id_ptr, slot_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (exos_reg_has_one(t, EXOS_REC_EVAL, eval_id_ptr, eval_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_EVAL)
        || !exos_reg_append_str(t, eval_id_ptr, eval_id_len)
        || !exos_reg_append_str(t, slot_id_ptr, slot_id_len)
        || !exos_reg_append_u32(t, flags)
        || !exos_reg_append_u64(t, eval_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_actor(
    void *reg_ctx,
    const uint8_t *eval_id_ptr,
    size_t eval_id_len,
    uint32_t flags,
    uint64_t setup_fp
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(eval_id_ptr, eval_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (exos_reg_has_one(t, EXOS_REC_ACTOR, eval_id_ptr, eval_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_ACTOR)
        || !exos_reg_append_str(t, eval_id_ptr, eval_id_len)
        || !exos_reg_append_u32(t, flags)
        || !exos_reg_append_u64(t, setup_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_channel(
    void *reg_ctx,
    const uint8_t *eval_id_ptr,
    size_t eval_id_len,
    const uint8_t *name_ptr,
    size_t name_len,
    uint32_t kind,
    uint32_t flags,
    float v0,
    float v1,
    float v2,
    float v3,
    float min_v,
    float max_v
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(eval_id_ptr, eval_id_len) || !exos_reg_str_ok(name_ptr, name_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (name_len == 0u) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (kind > 4u) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_is_finite_f32(v0) || !exos_is_finite_f32(v1) || !exos_is_finite_f32(v2)
        || !exos_is_finite_f32(v3) || !exos_is_finite_f32(min_v) || !exos_is_finite_f32(max_v)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_has_one(t, EXOS_REC_ACTOR, eval_id_ptr, eval_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_NOT_FOUND);
    }
    if (exos_reg_has_channel(t, eval_id_ptr, eval_id_len, name_ptr, name_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    uint32_t bits[6];
    memcpy(&bits[0], &v0, sizeof(uint32_t));
    memcpy(&bits[1], &v1, sizeof(uint32_t));
    memcpy(&bits[2], &v2, sizeof(uint32_t));
    memcpy(&bits[3], &v3, sizeof(uint32_t));
    memcpy(&bits[4], &min_v, sizeof(uint32_t));
    memcpy(&bits[5], &max_v, sizeof(uint32_t));
    if (!exos_reg_append_u8(t, EXOS_REC_CHANNEL)
        || !exos_reg_append_str(t, eval_id_ptr, eval_id_len)
        || !exos_reg_append_str(t, name_ptr, name_len)
        || !exos_reg_append_u32(t, kind)
        || !exos_reg_append_u32(t, flags)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    for (size_t i = 0u; i < 6u; i++) {
        if (!exos_reg_append_u32(t, bits[i])) {
            return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
        }
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_panel(
    void *reg_ctx,
    const uint8_t *panel_id_ptr,
    size_t panel_id_len,
    const uint8_t *title_ptr,
    size_t title_len,
    const uint8_t *slot_id_ptr,
    size_t slot_id_len,
    uint32_t flags,
    uint64_t build_fp
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(panel_id_ptr, panel_id_len) || !exos_reg_str_ok(title_ptr, title_len)
        || !exos_reg_str_ok(slot_id_ptr, slot_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (exos_reg_has_one(t, EXOS_REC_PANEL, panel_id_ptr, panel_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_PANEL)
        || !exos_reg_append_str(t, panel_id_ptr, panel_id_len)
        || !exos_reg_append_str(t, title_ptr, title_len)
        || !exos_reg_append_str(t, slot_id_ptr, slot_id_len)
        || !exos_reg_append_u32(t, flags)
        || !exos_reg_append_u64(t, build_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_overlay(
    void *reg_ctx,
    const uint8_t *overlay_id_ptr,
    size_t overlay_id_len,
    const uint8_t *slot_id_ptr,
    size_t slot_id_len,
    uint32_t flags,
    uint64_t build_fp,
    uint64_t on_event_fp
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(overlay_id_ptr, overlay_id_len) || !exos_reg_str_ok(slot_id_ptr, slot_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (exos_reg_has_one(t, EXOS_REC_OVERLAY, overlay_id_ptr, overlay_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_OVERLAY)
        || !exos_reg_append_str(t, overlay_id_ptr, overlay_id_len)
        || !exos_reg_append_str(t, slot_id_ptr, slot_id_len)
        || !exos_reg_append_u32(t, flags)
        || !exos_reg_append_u64(t, build_fp)
        || !exos_reg_append_u64(t, on_event_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_library(
    void *reg_ctx,
    const uint8_t *library_id_ptr,
    size_t library_id_len,
    const uint8_t *title_ptr,
    size_t title_len,
    const uint8_t *slot_id_ptr,
    size_t slot_id_len,
    uint32_t flags,
    uint64_t list_fp,
    uint64_t apply_fp
) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!exos_reg_str_ok(library_id_ptr, library_id_len) || !exos_reg_str_ok(title_ptr, title_len)
        || !exos_reg_str_ok(slot_id_ptr, slot_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (exos_reg_has_one(t, EXOS_REC_LIBRARY, library_id_ptr, library_id_len)) {
        return exos_reg_fail(t, EXOS_ERR_INVALID_ARG);
    }
    if (!exos_reg_append_u8(t, EXOS_REC_LIBRARY)
        || !exos_reg_append_str(t, library_id_ptr, library_id_len)
        || !exos_reg_append_str(t, title_ptr, title_len)
        || !exos_reg_append_str(t, slot_id_ptr, slot_id_len)
        || !exos_reg_append_u32(t, flags)
        || !exos_reg_append_u64(t, list_fp)
        || !exos_reg_append_u64(t, apply_fp)) {
        return exos_reg_fail(t, EXOS_ERR_BUFFER_TOO_SMALL);
    }
    return EXOS_OK;
}

int32_t ba_exos_reg_lib_path(void *reg_ctx, uint8_t *out_ptr, size_t out_cap, size_t *out_len) {
    ExosThread *t = exos_reg_thread(reg_ctx);
    if (!t) {
        return EXOS_ERR_INVALID_HANDLE;
    }
    if (!out_len) {
        return EXOS_ERR_INVALID_ARG;
    }
    size_t len = t->lib_path_len;
    *out_len = len;
    if (!out_ptr || out_cap < len) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    if (len > 0u) {
        memcpy(out_ptr, t->lib_path, len);
    }
    return EXOS_OK;
}

/* =========================================================================
 * BaExtBuffer callbacks (resolved through host lookup as ba_ext_buf_*)
 * ========================================================================= */

int32_t ba_exos_buf_clear(BaExtBuffer *buf) {
    if (!buf) {
        return EXOS_ERR_INVALID_ARG;
    }
    buf->len = 0u;
    return EXOS_OK;
}

size_t ba_exos_buf_len(const BaExtBuffer *buf) {
    return buf ? buf->len : 0u;
}

size_t ba_exos_buf_cap(const BaExtBuffer *buf) {
    return buf ? buf->cap : 0u;
}

int32_t ba_exos_buf_reserve(BaExtBuffer *buf, size_t min_cap) {
    if (!buf) {
        return EXOS_ERR_INVALID_ARG;
    }
    if (min_cap <= buf->cap && (min_cap == 0u || buf->ptr != NULL)) {
        return EXOS_OK;
    }
    ExosBufReserveFn reserve = buf->reserve;
    if (!reserve) {
        return EXOS_ERR_INVALID_ARG;
    }
    int32_t st = reserve(buf, min_cap);
    if (st != EXOS_OK) {
        return st;
    }
    return (buf->cap >= min_cap && (min_cap == 0u || buf->ptr != NULL))
        ? EXOS_OK
        : EXOS_ERR_BUFFER_TOO_SMALL;
}

int32_t ba_exos_buf_write(BaExtBuffer *buf, const uint8_t *data_ptr, size_t data_len) {
    if (!buf) {
        return EXOS_ERR_INVALID_ARG;
    }
    if (data_len > 0u && !data_ptr) {
        return EXOS_ERR_INVALID_ARG;
    }
    if (data_len == 0u) {
        return EXOS_OK;
    }
    size_t len = buf->len;
    if (data_len > SIZE_MAX - len) {
        return EXOS_ERR_INVALID_ARG;
    }
    size_t end = len + data_len;
    if (end > buf->cap || !buf->ptr) {
        size_t doubled = buf->cap > SIZE_MAX / 2u ? SIZE_MAX : buf->cap * 2u;
        size_t want = doubled > end ? doubled : end;
        int32_t st = ba_exos_buf_reserve(buf, want);
        if (st != EXOS_OK) {
            return st;
        }
        if (!buf->ptr || buf->cap < end) {
            return EXOS_ERR_BUFFER_TOO_SMALL;
        }
    }
    if (!buf->ptr) {
        return EXOS_ERR_INVALID_ARG;
    }
    memcpy(buf->ptr + len, data_ptr, data_len);
    buf->len = end;
    return EXOS_OK;
}

int32_t ba_exos_buf_patch(BaExtBuffer *buf, size_t offset, const uint8_t *data_ptr, size_t data_len) {
    if (!buf) {
        return EXOS_ERR_INVALID_ARG;
    }
    if (data_len == 0u) {
        return EXOS_OK;
    }
    if (!data_ptr) {
        return EXOS_ERR_INVALID_ARG;
    }
    if (offset > SIZE_MAX - data_len) {
        return EXOS_ERR_INVALID_ARG;
    }
    size_t end = offset + data_len;
    if (end > buf->len || !buf->ptr) {
        return EXOS_ERR_INVALID_ARG;
    }
    memcpy(buf->ptr + offset, data_ptr, data_len);
    return EXOS_OK;
}

/* =========================================================================
 * Combined host lookup trampoline
 * ========================================================================= */

static void *exos_builtin_lookup(const uint8_t *name_ptr, size_t name_len, int *matched) {
    *matched = 1;
#define EXOS_MATCH(name_str, sym) \
    if (name_len == (sizeof(name_str) - 1u) && memcmp(name_ptr, name_str, sizeof(name_str) - 1u) == 0) { \
        return (void *)(uintptr_t)(sym); \
    }
    EXOS_MATCH("ba_ext_reg_meta", ba_exos_reg_meta)
    EXOS_MATCH("ba_ext_reg_shutdown", ba_exos_reg_shutdown)
    EXOS_MATCH("ba_ext_reg_op", ba_exos_reg_op)
    EXOS_MATCH("ba_ext_reg_slot", ba_exos_reg_slot)
    EXOS_MATCH("ba_ext_reg_eval", ba_exos_reg_eval)
    EXOS_MATCH("ba_ext_reg_actor", ba_exos_reg_actor)
    EXOS_MATCH("ba_ext_reg_channel", ba_exos_reg_channel)
    EXOS_MATCH("ba_ext_reg_panel", ba_exos_reg_panel)
    EXOS_MATCH("ba_ext_reg_overlay", ba_exos_reg_overlay)
    EXOS_MATCH("ba_ext_reg_library", ba_exos_reg_library)
    EXOS_MATCH("ba_ext_reg_lib_path", ba_exos_reg_lib_path)
    EXOS_MATCH("ba_ext_buf_clear", ba_exos_buf_clear)
    EXOS_MATCH("ba_ext_buf_len", ba_exos_buf_len)
    EXOS_MATCH("ba_ext_buf_cap", ba_exos_buf_cap)
    EXOS_MATCH("ba_ext_buf_reserve", ba_exos_buf_reserve)
    EXOS_MATCH("ba_ext_buf_write", ba_exos_buf_write)
    EXOS_MATCH("ba_ext_buf_patch", ba_exos_buf_patch)
#undef EXOS_MATCH
    *matched = 0;
    return NULL;
}

static void *ba_exos_host_lookup(const uint8_t *name_ptr, size_t name_len) {
    if (!name_ptr || name_len == 0u) {
        return NULL;
    }
    int matched = 0;
    void *builtin = exos_builtin_lookup(name_ptr, name_len, &matched);
    if (matched) {
        return builtin;
    }
    ExosLookupFn lookup = g_exos_active_lookup;
    if (!lookup) {
        lookup = (ExosLookupFn)(uintptr_t)atomic_load_explicit(&g_exos_default_lookup, memory_order_acquire);
    }
    if (!lookup) {
        return NULL;
    }
    return lookup(name_ptr, name_len);
}

void ba_exos_set_default_host_lookup(uint64_t fp) {
    atomic_store_explicit(&g_exos_default_lookup, (uintptr_t)fp, memory_order_release);
}

uint64_t ba_exos_default_host_lookup(void) {
    return (uint64_t)atomic_load_explicit(&g_exos_default_lookup, memory_order_acquire);
}

/* =========================================================================
 * Invocation helpers: per-thread/ per-library enter/leave + trap firewall
 * ========================================================================= */

typedef struct ExosHooks {
    ExosEnterFn enter;
    ExosLeaveFn leave;
    ExosTrapFn cdylib_trap;
    ExosTrapFn trap_code;
    ExosTrapMsgFn trap_msg;
} ExosHooks;

typedef struct ExosCallState {
    ExosThread *t;
    ExosHooks hooks;
    uintptr_t key;
    int armed_leave;
    int depth_tracked;
    BaExtBuffer pub_buf;
    uint8_t *owned_ptr;
    size_t owned_cap;
    int out_invalid;
    ExosCallState *prev_active;
} ExosCallState;

static int32_t exos_out_reserve(BaExtBuffer *buf, size_t min_cap) {
    if (!buf) {
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(0);
    if (!t) {
        return EXOS_ERR_INVALID_ARG;
    }
    ExosCallState *cs = t->active_call;
    while (cs && &cs->pub_buf != buf) {
        cs = cs->prev_active;
    }
    if (!cs) {
        return EXOS_ERR_INVALID_ARG;
    }
    if (buf->ptr != cs->owned_ptr || buf->cap != cs->owned_cap || buf->len > cs->owned_cap) {
        cs->out_invalid = 1;
        return EXOS_ERR_INVALID_ARG;
    }
    if (min_cap <= cs->owned_cap && (min_cap == 0u || cs->owned_ptr != NULL)) {
        return EXOS_OK;
    }
    size_t next = cs->owned_cap ? cs->owned_cap : 64u;
    while (next < min_cap) {
        if (next > SIZE_MAX / 2u) {
            next = min_cap;
            break;
        }
        next *= 2u;
    }
    if (next < min_cap) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    uint8_t *grown = (uint8_t *)realloc(cs->owned_ptr, next);
    if (!grown) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    cs->owned_ptr = grown;
    cs->owned_cap = next;
    buf->ptr = cs->owned_ptr;
    buf->cap = cs->owned_cap;
    return EXOS_OK;
}

static ExosHooks exos_hooks_from(uint64_t enter, uint64_t leave, uint64_t cdylib_trap, uint64_t trap_code, uint64_t trap_msg) {
    ExosHooks h;
    h.enter = (ExosEnterFn)(uintptr_t)enter;
    h.leave = (ExosLeaveFn)(uintptr_t)leave;
    h.cdylib_trap = (ExosTrapFn)(uintptr_t)cdylib_trap;
    h.trap_code = (ExosTrapFn)(uintptr_t)trap_code;
    h.trap_msg = (ExosTrapMsgFn)(uintptr_t)trap_msg;
    return h;
}

static int exos_depth_find(ExosThread *t, uintptr_t key) {
    for (size_t i = 0u; i < t->depths_len; i++) {
        if (t->depths[i].key == key) {
            return (int)i;
        }
    }
    return -1;
}

static int exos_depth_inc(ExosThread *t, uintptr_t key) {
    int idx = exos_depth_find(t, key);
    if (idx >= 0) {
        t->depths[(size_t)idx].depth += 1u;
        return 1;
    }
    if (t->depths_len == t->depths_cap) {
        size_t next = t->depths_cap ? t->depths_cap * 2u : 8u;
        if (next < t->depths_cap || next > SIZE_MAX / sizeof(ExosDepthEntry)) {
            return 0;
        }
        ExosDepthEntry *grown = (ExosDepthEntry *)realloc(t->depths, next * sizeof(ExosDepthEntry));
        if (!grown) {
            return 0;
        }
        t->depths = grown;
        t->depths_cap = next;
    }
    t->depths[t->depths_len].key = key;
    t->depths[t->depths_len].depth = 1u;
    t->depths_len++;
    return 0;
}

static void exos_depth_dec(ExosThread *t, uintptr_t key) {
    int idx = exos_depth_find(t, key);
    if (idx < 0) {
        return;
    }
    ExosDepthEntry *e = &t->depths[(size_t)idx];
    if (e->depth > 1u) {
        e->depth -= 1u;
        return;
    }
    size_t last = t->depths_len - 1u;
    if ((size_t)idx != last) {
        t->depths[(size_t)idx] = t->depths[last];
    }
    t->depths_len--;
}

static void exos_call_begin(ExosCallState *cs, ExosThread *t, const ExosHooks *h) {
    cs->t = t;
    cs->hooks = *h;
    memset(&cs->pub_buf, 0, sizeof(cs->pub_buf));
    cs->pub_buf.reserve = exos_out_reserve;
    cs->pub_buf.user = NULL;
    cs->owned_ptr = NULL;
    cs->owned_cap = 0u;
    cs->out_invalid = 0;
    cs->prev_active = t->active_call;
    t->active_call = cs;
    uintptr_t key = h->leave ? (uintptr_t)(void (*)(void))h->leave : 0u;
    cs->key = key;
    int nested = 0;
    if (key != 0u) {
        nested = exos_depth_inc(t, key);
        cs->depth_tracked = 1;
    } else {
        cs->depth_tracked = 0;
    }
    int entered = 1;
    if (nested) {
        entered = 1;
    } else if (h->enter) {
        entered = h->enter();
    }
    cs->armed_leave = (!nested && entered == 0 && h->leave != NULL) ? 1 : 0;
}

static int32_t exos_call_end(ExosCallState *cs, int32_t status) {
    ExosThread *t = cs->t;
    int32_t trapped = cs->hooks.cdylib_trap ? cs->hooks.cdylib_trap() : 0;
    int32_t tcode = cs->hooks.trap_code ? cs->hooks.trap_code() : 0;
    t->trap_code = 0;
    t->trap_msg_len = 0u;
    if (trapped != 0 || tcode != 0) {
        int32_t code = tcode != 0 ? tcode : trapped;
        t->trap_code = code;
        const char *msg = cs->hooks.trap_msg ? cs->hooks.trap_msg() : NULL;
        if (msg) {
            size_t n = strlen(msg);
            (void)exos_bytes_assign(&t->trap_msg, &t->trap_msg_len, &t->trap_msg_cap, (const uint8_t *)msg, n);
        }
    }
    if (cs->armed_leave && cs->hooks.leave) {
        cs->hooks.leave();
    }
    if (cs->depth_tracked) {
        exos_depth_dec(t, cs->key);
    }
    ExosCallState **link = &t->active_call;
    while (*link) {
        if (*link == cs) {
            *link = cs->prev_active;
            break;
        }
        link = &(*link)->prev_active;
    }
    int valid = !cs->out_invalid
        && cs->pub_buf.ptr == cs->owned_ptr
        && cs->pub_buf.cap == cs->owned_cap
        && cs->pub_buf.len <= cs->owned_cap
        && (cs->pub_buf.len == 0u || cs->owned_ptr != NULL);
    free(t->res_out);
    if (valid) {
        t->res_out = cs->owned_ptr;
        t->res_out_len = cs->pub_buf.len;
        t->res_out_cap = cs->owned_cap;
        t->res_out_invalid = 0;
    } else {
        free(cs->owned_ptr);
        t->res_out = NULL;
        t->res_out_len = 0u;
        t->res_out_cap = 0u;
        t->res_out_invalid = 1;
    }
    cs->owned_ptr = NULL;
    cs->owned_cap = 0u;
    return status;
}

static const uint8_t *exos_slice_ptr(const uint8_t *p, size_t n) {
    if (p) {
        return p;
    }
    return n == 0u ? (const uint8_t *)(const void *)"" : NULL;
}

/* =========================================================================
 * Registration init entry point
 * ========================================================================= */

int32_t ba_exos_run_init(
    uint64_t init_fn_u64,
    uint32_t abi_version,
    const uint8_t *assets_ptr,
    size_t assets_len,
    uint64_t host_lookup_u64,
    const uint8_t *lib_path_ptr,
    size_t lib_path_len,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp
) {
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    t->reg_len = 0u;
    t->reg_first_error = 0;
    t->meta_seen = 0;
    t->shutdown_seen = 0;
    t->trap_code = 0;
    t->trap_msg_len = 0u;
    if (!exos_bytes_assign(&t->lib_path, &t->lib_path_len, &t->lib_path_cap, lib_path_ptr, lib_path_len)) {
        t->reg_first_error = EXOS_ERR_BUFFER_TOO_SMALL;
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosInitBloodFn init_fn = (ExosInitBloodFn)(uintptr_t)init_fn_u64;
    if (!init_fn) {
        return EXOS_ERR_INVALID_ARG;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosLookupFn prev_active = g_exos_active_lookup;
    ExosLookupFn actual = host_lookup_u64
        ? (ExosLookupFn)(uintptr_t)host_lookup_u64
        : (ExosLookupFn)(uintptr_t)atomic_load_explicit(&g_exos_default_lookup, memory_order_acquire);
    g_exos_active_lookup = actual;
    t->reg_ctx.magic = EXOS_BLOOD_REG_MAGIC;
    t->reg_ctx.thread = t;
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *assets = exos_slice_ptr(assets_ptr, assets_len);
    int32_t status = init_fn(abi_version, assets ? assets : (const uint8_t *)(const void *)"", assets_len, ba_exos_host_lookup, &t->reg_ctx);
    t->reg_ctx.magic = 0u;
    status = exos_call_end(&cs, status);
    g_exos_active_lookup = prev_active;
    return status;
}

int32_t ba_exos_reg_first_error(void) {
    ExosThread *t = exos_tls_get(0);
    return t ? t->reg_first_error : 0;
}

uint64_t ba_exos_reg_len(void) {
    ExosThread *t = exos_tls_get(0);
    return t ? (uint64_t)t->reg_len : 0u;
}

uint64_t ba_exos_reg_copy(uint8_t *dst, size_t dst_len) {
    ExosThread *t = exos_tls_get(0);
    if (!t || !dst || dst_len == 0u || t->reg_len == 0u) {
        return 0u;
    }
    size_t n = t->reg_len < dst_len ? t->reg_len : dst_len;
    memcpy(dst, t->reg_buf, n);
    return (uint64_t)n;
}

int32_t ba_exos_trap_code(void) {
    ExosThread *t = exos_tls_get(0);
    return t ? t->trap_code : 0;
}

uint64_t ba_exos_trap_msg_len(void) {
    ExosThread *t = exos_tls_get(0);
    return t ? (uint64_t)t->trap_msg_len : 0u;
}

uint64_t ba_exos_trap_msg_copy(uint8_t *dst, size_t dst_len) {
    ExosThread *t = exos_tls_get(0);
    if (!t || !dst || dst_len == 0u || t->trap_msg_len == 0u) {
        return 0u;
    }
    size_t n = t->trap_msg_len < dst_len ? t->trap_msg_len : dst_len;
    memcpy(dst, t->trap_msg, n);
    return (uint64_t)n;
}

uint64_t ba_exos_out_len(void) {
    ExosThread *t = exos_tls_get(0);
    return t ? (uint64_t)t->res_out_len : 0u;
}

uint64_t ba_exos_out_copy(uint8_t *dst, size_t dst_len) {
    ExosThread *t = exos_tls_get(0);
    if (!t || !dst || dst_len == 0u || t->res_out_len == 0u || !t->res_out) {
        return 0u;
    }
    size_t n = t->res_out_len < dst_len ? t->res_out_len : dst_len;
    memcpy(dst, t->res_out, n);
    return (uint64_t)n;
}

int32_t ba_exos_out_invalid(void) {
    ExosThread *t = exos_tls_get(0);
    return t ? t->res_out_invalid : 0;
}

/* =========================================================================
 * Invocation wrappers
 * ========================================================================= */

int32_t ba_exos_invoke_shutdown(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp
) {
    ExosShutdownFn fn = (ExosShutdownFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    fn((void *)(uintptr_t)ctx_u64);
    return exos_call_end(&cs, EXOS_OK);
}

int32_t ba_exos_invoke_op(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    uint64_t scene_handle,
    const uint8_t *req_ptr,
    size_t req_len
) {
    ExosOpCallFn fn = (ExosOpCallFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *req = exos_slice_ptr(req_ptr, req_len);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, scene_handle, req ? req : (const uint8_t *)(const void *)"", req_len, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_slot_default(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp
) {
    ExosSlotDefaultFn fn = (ExosSlotDefaultFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_slot_validate(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    const uint8_t *data_ptr,
    size_t data_len
) {
    ExosSlotValidateFn fn = (ExosSlotValidateFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *data = exos_slice_ptr(data_ptr, data_len);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, data ? data : (const uint8_t *)(const void *)"", data_len);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_slot_blend(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    const uint8_t *a_ptr,
    size_t a_len,
    const uint8_t *b_ptr,
    size_t b_len,
    float t_factor
) {
    ExosSlotBlendFn fn = (ExosSlotBlendFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *a = exos_slice_ptr(a_ptr, a_len);
    const uint8_t *b = exos_slice_ptr(b_ptr, b_len);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, a ? a : (const uint8_t *)(const void *)"", a_len, b ? b : (const uint8_t *)(const void *)"", b_len, t_factor, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_eval(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    const uint8_t *slot_ptr,
    size_t slot_len,
    float frame,
    const uint8_t *inputs_ptr,
    size_t inputs_len
) {
    ExosEvalFn fn = (ExosEvalFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *slot = exos_slice_ptr(slot_ptr, slot_len);
    const uint8_t *inputs = exos_slice_ptr(inputs_ptr, inputs_len);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, slot ? slot : (const uint8_t *)(const void *)"", slot_len, frame, inputs ? inputs : (const uint8_t *)(const void *)"", inputs_len, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_panel_build(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    const uint8_t *slot_ptr,
    size_t slot_len
) {
    ExosPanelBuildFn fn = (ExosPanelBuildFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *slot = exos_slice_ptr(slot_ptr, slot_len);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, slot ? slot : (const uint8_t *)(const void *)"", slot_len, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_overlay_build(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    const uint8_t *slot_ptr,
    size_t slot_len,
    float frame
) {
    ExosOverlayBuildFn fn = (ExosOverlayBuildFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *slot = exos_slice_ptr(slot_ptr, slot_len);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, slot ? slot : (const uint8_t *)(const void *)"", slot_len, frame, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_overlay_event(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    const uint8_t *slot_ptr,
    size_t slot_len,
    const uint8_t *ev_ptr,
    size_t ev_len
) {
    ExosOverlayEventFn fn = (ExosOverlayEventFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *slot = exos_slice_ptr(slot_ptr, slot_len);
    const uint8_t *ev = exos_slice_ptr(ev_ptr, ev_len);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, slot ? slot : (const uint8_t *)(const void *)"", slot_len, ev ? ev : (const uint8_t *)(const void *)"", ev_len, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_actor_setup(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    uint64_t scene_handle,
    const uint8_t *entity_ptr,
    size_t entity_len,
    const uint8_t *state_ptr,
    size_t state_len
) {
    ExosActorSetupFn fn = (ExosActorSetupFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *ent = exos_slice_ptr(entity_ptr, entity_len);
    const uint8_t *state = exos_slice_ptr(state_ptr, state_len);
    const char *entity = ent ? (const char *)ent : "";
    int32_t st = fn((void *)(uintptr_t)ctx_u64, scene_handle, entity, state ? state : (const uint8_t *)(const void *)"", state_len);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_library_list(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp
) {
    ExosLibraryListFn fn = (ExosLibraryListFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    int32_t st = fn((void *)(uintptr_t)ctx_u64, &cs.pub_buf);
    return exos_call_end(&cs, st);
}

int32_t ba_exos_invoke_library_apply(
    uint64_t fn_u64,
    uint64_t ctx_u64,
    uint64_t enter_fp,
    uint64_t leave_fp,
    uint64_t cdylib_trap_fp,
    uint64_t trap_code_fp,
    uint64_t trap_msg_fp,
    const uint8_t *item_ptr,
    size_t item_len,
    const uint8_t *state_ptr,
    size_t state_len
) {
    ExosLibraryApplyFn fn = (ExosLibraryApplyFn)(uintptr_t)fn_u64;
    if (!fn) {
        ExosThread *t = exos_tls_get(0);
        if (t) {
            t->res_out_len = 0u;
            t->res_out_invalid = 0;
            t->trap_code = 0;
            t->trap_msg_len = 0u;
        }
        return EXOS_ERR_INVALID_ARG;
    }
    ExosThread *t = exos_tls_get(1);
    if (!t) {
        return EXOS_ERR_BUFFER_TOO_SMALL;
    }
    ExosHooks hooks = exos_hooks_from(enter_fp, leave_fp, cdylib_trap_fp, trap_code_fp, trap_msg_fp);
    ExosCallState cs;
    exos_call_begin(&cs, t, &hooks);
    const uint8_t *it = exos_slice_ptr(item_ptr, item_len);
    const uint8_t *state = exos_slice_ptr(state_ptr, state_len);
    const char *item = it ? (const char *)it : "";
    int32_t st = fn((void *)(uintptr_t)ctx_u64, item, state ? state : (const uint8_t *)(const void *)"", state_len, &cs.pub_buf);
    return exos_call_end(&cs, st);
}
