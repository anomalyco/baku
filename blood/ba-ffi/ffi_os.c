/* SPDX-License-Identifier: MIT */
/*
 * Minimal portable C11 OS/ABI runtime glue for pure-Blood ba_ffi.
 * Zero business logic, zero arbitrary buffer caps, zero arbitrary timeouts.
 *
 * Provides:
 *   - 16 atomic u64 singleton slots (for std.hot handle-table roots)
 *   - monotonic overflow-checked atomic u64 ID generator
 *   - yield helper for std.hot BUSY contention retries
 *   - per-thread dynamically grown TLS error buffer (ba_last_error) with
 *     deterministic thread-exit cleanup (pthread_key_create / FlsAlloc),
 *     including dropping Blood-owned std.hot TLS boxes via OP_BA_TLS_CLEANUP
 *   - per-thread held-claim stack for re-entrancy detection and automatic
 *     handle poisoning on Blood trap recovery (OP_BA_POISON_HELD)
 *   - per-thread dynamically grown TLS base_dir, preview_preset, and
 *     opaque u64 TLS slots (host args, reply cache, failure site, live hooks)
 *   - heap allocator for BaBytes (malloc/free)
 *   - trap-isolated guard_call around ba_ffi_dispatch_inner converting any
 *     Blood trap into BA_PANIC (6) and recording blood_last_trap_msg()
 *   - BaProgressFn indirect invocation helper
 *   - current-library path lookup, UTF-8 executable check, and real getcwd
 *   - raw backtrace address capture (Apple/glibc; empty on Windows/musl)
 */

#if defined(_WIN32)
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#if !defined(_GNU_SOURCE) && defined(__linux__)
#define _GNU_SOURCE
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <unistd.h>
#if defined(__APPLE__) || defined(__GLIBC__)
#include <execinfo.h>
#define BA_FOS_HAS_BACKTRACE 1
#endif
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BA_FOS_SLOTS 16u
#define BA_FOS_TLS_SLOTS 8u
#define BA_FOS_PANIC 6
#define BA_FOS_OP_POISON_HELD 1001u
#define BA_FOS_OP_TLS_CLEANUP 1002u

extern int32_t ba_ffi_dispatch_inner(uint32_t op, const uint64_t *args);

/* ---- Atomic singleton slots & monotonic IDs ---- */

#if defined(_WIN32)
static volatile LONG64 g_slots[BA_FOS_SLOTS];
static volatile LONG64 g_next_id = 1;

uint64_t ba_fos_slot_get(uint32_t idx) {
    if (idx >= BA_FOS_SLOTS) return 0u;
    return (uint64_t)InterlockedCompareExchange64(&g_slots[idx], 0, 0);
}

int32_t ba_fos_slot_cas(uint32_t idx, uint64_t expected, uint64_t desired) {
    if (idx >= BA_FOS_SLOTS) return 0;
    LONG64 prev = InterlockedCompareExchange64(
        &g_slots[idx], (LONG64)desired, (LONG64)expected);
    return ((uint64_t)prev == expected) ? 1 : 0;
}

uint64_t ba_fos_next_id(void) {
    for (;;) {
        uint64_t cur = (uint64_t)InterlockedCompareExchange64(&g_next_id, 0, 0);
        if (cur == UINT64_MAX) return 0u;
        uint64_t nxt = cur + 1u;
        LONG64 prev = InterlockedCompareExchange64(&g_next_id, (LONG64)nxt, (LONG64)cur);
        if ((uint64_t)prev == cur) return cur;
    }
}

void ba_fos_yield(void) {
    SwitchToThread();
}

uint64_t ba_fos_thread_id(void) {
    return (uint64_t)GetCurrentThreadId();
}
#else
static _Atomic uint64_t g_slots[BA_FOS_SLOTS];
static _Atomic uint64_t g_next_id = 1u;

uint64_t ba_fos_slot_get(uint32_t idx) {
    if (idx >= BA_FOS_SLOTS) return 0u;
    return atomic_load_explicit(&g_slots[idx], memory_order_acquire);
}

int32_t ba_fos_slot_cas(uint32_t idx, uint64_t expected, uint64_t desired) {
    if (idx >= BA_FOS_SLOTS) return 0;
    uint64_t exp = expected;
    return atomic_compare_exchange_strong_explicit(
        &g_slots[idx], &exp, desired,
        memory_order_acq_rel, memory_order_acquire) ? 1 : 0;
}

uint64_t ba_fos_next_id(void) {
    uint64_t cur = atomic_load_explicit(&g_next_id, memory_order_relaxed);
    for (;;) {
        if (cur == UINT64_MAX) return 0u;
        if (atomic_compare_exchange_weak_explicit(
                &g_next_id, &cur, cur + 1u,
                memory_order_relaxed, memory_order_relaxed)) {
            return cur;
        }
    }
}

void ba_fos_yield(void) {
    sched_yield();
}

uint64_t ba_fos_thread_id(void) {
    return (uint64_t)(uintptr_t)pthread_self();
}
#endif

/* ---- Per-thread state with destructor (no fixed error-length cap) ---- */

typedef struct {
    uint32_t slot_idx;
    uint32_t dir_idx;
    uint64_t box_id;
} BaFosClaim;

typedef struct {
    char *err_buf;
    size_t err_len;
    size_t err_cap;
    int err_oom;
    char *base_dir;
    size_t base_dir_len;
    int has_base_dir;
    uint32_t preview_preset;
    uint64_t slots[BA_FOS_TLS_SLOTS];
    BaFosClaim *held;
    size_t held_len;
    size_t held_cap;
} BaFosTls;

static const char g_empty_err[] = "";
static const char g_oom_err[] = "out of memory recording error message";
#if !defined(_WIN32)
static const char g_exit_err[] = "thread exiting";
#endif

static void ba_fos_tls_destroy(void *raw) {
    BaFosTls *t = (BaFosTls *)raw;
    if (!t) return;
    uint64_t saved[BA_FOS_TLS_SLOTS];
    int any_slot = 0;
    for (size_t i = 0u; i < BA_FOS_TLS_SLOTS; ++i) {
        saved[i] = t->slots[i];
        t->slots[i] = 0u;
        if (saved[i] != 0u) any_slot = 1;
    }
    if (any_slot) {
        (void)ba_ffi_dispatch_inner(BA_FOS_OP_TLS_CLEANUP, saved);
    }
    free(t->held);
    free(t->err_buf);
    free(t->base_dir);
    free(t);
}

#if defined(_WIN32)
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_tls_key = FLS_OUT_OF_INDEXES;

static VOID WINAPI ba_fos_fls_dtor(PVOID raw) {
    ba_fos_tls_destroy(raw);
}

static BOOL CALLBACK ba_fos_tls_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    g_tls_key = FlsAlloc(ba_fos_fls_dtor);
    return TRUE;
}

static BaFosTls *ba_fos_tls_get(int create) {
    InitOnceExecuteOnce(&g_tls_once, ba_fos_tls_init, NULL, NULL);
    if (g_tls_key == FLS_OUT_OF_INDEXES) return NULL;
    BaFosTls *t = (BaFosTls *)FlsGetValue(g_tls_key);
    if (!t && create) {
        t = (BaFosTls *)calloc(1u, sizeof(BaFosTls));
        if (t && !FlsSetValue(g_tls_key, t)) {
            free(t);
            return NULL;
        }
    }
    return t;
}
#else
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tls_key;
static int g_tls_ok = 0;

static void ba_fos_tls_init(void) {
    if (pthread_key_create(&g_tls_key, ba_fos_tls_destroy) == 0) {
        g_tls_ok = 1;
    }
}

static BaFosTls *ba_fos_tls_get(int create) {
    pthread_once(&g_tls_once, ba_fos_tls_init);
    if (!g_tls_ok) return NULL;
    BaFosTls *t = (BaFosTls *)pthread_getspecific(g_tls_key);
    if (!t && create) {
        t = (BaFosTls *)calloc(1u, sizeof(BaFosTls));
        if (t && pthread_setspecific(g_tls_key, t) != 0) {
            free(t);
            return NULL;
        }
    }
    return t;
}
#endif

/* ---- Per-thread held-claim tracking (re-entrancy + trap poisoning) ---- */

int32_t ba_fos_claim_push(uint32_t slot_idx, uint32_t dir_idx, uint64_t box_id) {
    BaFosTls *t = ba_fos_tls_get(1);
    if (!t) return 0;
    if (t->held_len == t->held_cap) {
        size_t ncap = (t->held_cap == 0u) ? 8u : t->held_cap * 2u;
        if (ncap < t->held_cap || ncap > SIZE_MAX / sizeof(BaFosClaim)) return 0;
        BaFosClaim *nb = (BaFosClaim *)realloc(t->held, ncap * sizeof(BaFosClaim));
        if (!nb) return 0;
        t->held = nb;
        t->held_cap = ncap;
    }
    t->held[t->held_len].slot_idx = slot_idx;
    t->held[t->held_len].dir_idx = dir_idx;
    t->held[t->held_len].box_id = box_id;
    t->held_len += 1u;
    return 1;
}

void ba_fos_claim_pop(uint64_t box_id) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t || t->held_len == 0u) return;
    for (size_t i = t->held_len; i > 0u; --i) {
        if (t->held[i - 1u].box_id == box_id) {
            size_t tail = t->held_len - i;
            if (tail > 0u) {
                memmove(&t->held[i - 1u], &t->held[i], tail * sizeof(BaFosClaim));
            }
            t->held_len -= 1u;
            return;
        }
    }
}

uint32_t ba_fos_claim_is_held(uint64_t box_id) {
    if (box_id == 0u) return 0u;
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t) return 0u;
    for (size_t i = 0u; i < t->held_len; ++i) {
        if (t->held[i].box_id == box_id) return 1u;
    }
    return 0u;
}

/* ---- TLS error buffer ---- */

static void ba_fos_err_set_raw(const char *prefix, size_t plen, const uint8_t *msg, size_t mlen) {
    BaFosTls *t = ba_fos_tls_get(1);
    if (!t) return;
    if (plen > SIZE_MAX - 1u || mlen > SIZE_MAX - 1u - plen) {
        t->err_oom = 1;
        t->err_len = 0u;
        return;
    }
    size_t total = plen + mlen;
    if (total == 0u) {
        t->err_oom = 0;
        t->err_len = 0u;
        if (t->err_buf) t->err_buf[0] = '\0';
        return;
    }
    size_t need = total + 1u;
    if (need > t->err_cap) {
        char *nb = (char *)realloc(t->err_buf, need);
        if (!nb) {
            t->err_oom = 1;
            t->err_len = 0u;
            return;
        }
        t->err_buf = nb;
        t->err_cap = need;
    }
    if (plen > 0u && prefix) memcpy(t->err_buf, prefix, plen);
    if (mlen > 0u && msg) memcpy(t->err_buf + plen, msg, mlen);
    t->err_buf[total] = '\0';
    t->err_len = total;
    t->err_oom = 0;
}

void ba_fos_err_set(const uint8_t *msg, size_t len) {
    ba_fos_err_set_raw(NULL, 0u, msg, len);
}

void ba_fos_err_clear(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t) return;
    t->err_oom = 0;
    t->err_len = 0u;
    if (t->err_buf) t->err_buf[0] = '\0';
}

const uint8_t *ba_fos_err_ptr(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t) {
#if !defined(_WIN32)
        if (!g_tls_ok) return (const uint8_t *)g_exit_err;
#endif
        return (const uint8_t *)g_empty_err;
    }
    if (t->err_oom) return (const uint8_t *)g_oom_err;
    if (!t->err_buf || t->err_len == 0u) return (const uint8_t *)g_empty_err;
    return (const uint8_t *)t->err_buf;
}

uint64_t ba_fos_err_len(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t) return 0u;
    if (t->err_oom) return (uint64_t)(sizeof(g_oom_err) - 1u);
    return (uint64_t)t->err_len;
}

uint64_t ba_fos_err_copy(uint8_t *dst, size_t cap) {
    const uint8_t *src = ba_fos_err_ptr();
    size_t n = (size_t)ba_fos_err_len();
    if (n > cap) n = cap;
    if (n > 0u && dst) memcpy(dst, src, n);
    return (uint64_t)n;
}

void ba_fos_base_dir_set(const uint8_t *path, size_t len, uint32_t present) {
    BaFosTls *t = ba_fos_tls_get(present ? 1 : 0);
    if (!t) return;
    if (!present) {
        free(t->base_dir);
        t->base_dir = NULL;
        t->base_dir_len = 0u;
        t->has_base_dir = 0;
        return;
    }
    if (len == SIZE_MAX) return;
    char *nb = (char *)malloc(len + 1u);
    if (!nb) return;
    if (len > 0u && path) memcpy(nb, path, len);
    nb[len] = '\0';
    free(t->base_dir);
    t->base_dir = nb;
    t->base_dir_len = len;
    t->has_base_dir = 1;
}

uint32_t ba_fos_base_dir_has(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    return (t && t->has_base_dir) ? 1u : 0u;
}

uint64_t ba_fos_base_dir_len(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    return (t && t->has_base_dir) ? (uint64_t)t->base_dir_len : 0u;
}

uint64_t ba_fos_base_dir_copy(uint8_t *dst, size_t cap) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t || !t->has_base_dir || !t->base_dir) return 0u;
    size_t n = t->base_dir_len;
    if (n > cap) n = cap;
    if (n > 0u && dst) memcpy(dst, t->base_dir, n);
    return (uint64_t)n;
}

uint32_t ba_fos_preview_get(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    return t ? t->preview_preset : 0u;
}

uint32_t ba_fos_preview_swap(uint32_t next) {
    BaFosTls *t = ba_fos_tls_get(next != 0u ? 1 : 0);
    if (!t) return 0u;
    uint32_t prev = t->preview_preset;
    t->preview_preset = next;
    return prev;
}

uint64_t ba_fos_tls_slot_get(uint32_t idx) {
    if (idx >= BA_FOS_TLS_SLOTS) return 0u;
    BaFosTls *t = ba_fos_tls_get(0);
    return t ? t->slots[idx] : 0u;
}

uint64_t ba_fos_tls_slot_swap(uint32_t idx, uint64_t val) {
    if (idx >= BA_FOS_TLS_SLOTS) return 0u;
    BaFosTls *t = ba_fos_tls_get(val != 0u ? 1 : 0);
    if (!t) return 0u;
    uint64_t prev = t->slots[idx];
    t->slots[idx] = val;
    return prev;
}

/* ---- BaBytes heap allocation & fast memcpy ---- */

uint64_t ba_fos_alloc(uint64_t size) {
    if (size == 0u || size > (uint64_t)PTRDIFF_MAX) return 0u;
    void *p = malloc((size_t)size);
    return (uint64_t)(uintptr_t)p;
}

void ba_fos_free(uint64_t addr) {
    if (addr == 0u) return;
    free((void *)(uintptr_t)addr);
}

void ba_fos_copy_from_raw(uint64_t src_addr, uint8_t *dst, size_t len) {
    if (len == 0u || src_addr == 0u || !dst) return;
    memcpy(dst, (const void *)(uintptr_t)src_addr, len);
}

void ba_fos_copy_to_raw(uint64_t dst_addr, const uint8_t *src, size_t len) {
    if (len == 0u || dst_addr == 0u || !src) return;
    memcpy((void *)(uintptr_t)dst_addr, src, len);
}

uint64_t ba_fos_cstr_len(uint64_t addr) {
    if (addr == 0u) return 0u;
    return (uint64_t)strlen((const char *)(uintptr_t)addr);
}

/* ---- Trap-isolated dispatch boundary ---- */

#if defined(_WIN32)
static int32_t ba_fos_trap_code(void) {
    HMODULE mod = NULL;
    if (!GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCSTR)&ba_fos_trap_code, &mod)) {
        return 0;
    }
    FARPROC fp = GetProcAddress(mod, "blood_last_trap_code");
    if (!fp) return 0;
    int32_t (*fn)(void) = (int32_t (*)(void))(uintptr_t)fp;
    return fn();
}

static const char *ba_fos_trap_msg(void) {
    HMODULE mod = NULL;
    if (!GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCSTR)&ba_fos_trap_msg, &mod)) {
        return NULL;
    }
    FARPROC fp = GetProcAddress(mod, "blood_last_trap_msg");
    if (!fp) return NULL;
    const char *(*fn)(void) = (const char *(*)(void))(uintptr_t)fp;
    return fn();
}
#else
__attribute__((weak)) int32_t blood_last_trap_code(void) { return 0; }
__attribute__((weak)) const char *blood_last_trap_msg(void) { return NULL; }

static int32_t ba_fos_trap_code(void) { return blood_last_trap_code(); }
static const char *ba_fos_trap_msg(void) { return blood_last_trap_msg(); }
#endif

int32_t ba_fos_guard_call(uint32_t op, const uint64_t *args, size_t nargs) {
    (void)nargs;
    BaFosTls *t0 = ba_fos_tls_get(0);
    size_t saved_depth = t0 ? t0->held_len : 0u;
    int32_t rc = ba_ffi_dispatch_inner(op, args);
    int32_t tc = ba_fos_trap_code();
    if (tc != 0) {
        /* Copy trap message BEFORE invoking OP_BA_POISON_HELD, which resets
         * Blood's per-thread trap record on entry. */
        const char *msg = ba_fos_trap_msg();
        if (!msg || msg[0] == '\0') msg = "no message";
        size_t mlen = strlen(msg);
        char *msg_copy = (char *)malloc(mlen + 1u);
        if (msg_copy) {
            memcpy(msg_copy, msg, mlen + 1u);
        }
        /* Poison any handle claims leaked by the trapping call so subsequent
         * callers fail with BA_ENGINE ("handle poisoned") instead of hanging. */
        BaFosTls *t1 = ba_fos_tls_get(0);
        if (t1 && t1->held_len > saved_depth) {
            while (t1->held_len > saved_depth) {
                BaFosClaim c = t1->held[t1->held_len - 1u];
                t1->held_len -= 1u;
                uint64_t pargs[3] = {
                    (uint64_t)c.slot_idx,
                    (uint64_t)c.dir_idx,
                    c.box_id,
                };
                (void)ba_ffi_dispatch_inner(BA_FOS_OP_POISON_HELD, pargs);
            }
        }
        static const char prefix[] = "engine panic: ";
        if (msg_copy) {
            ba_fos_err_set_raw(prefix, sizeof(prefix) - 1u,
                               (const uint8_t *)msg_copy, mlen);
            free(msg_copy);
        } else {
            static const char fb[] = "no message";
            ba_fos_err_set_raw(prefix, sizeof(prefix) - 1u,
                               (const uint8_t *)fb, sizeof(fb) - 1u);
        }
        return BA_FOS_PANIC;
    }
    return rc;
}

/* ---- BaProgressFn callback ---- */

typedef int32_t (*BaFosProgressFn)(
    uint32_t frame_index,
    uint32_t total_frames,
    uint32_t frame_number,
    double elapsed_ms,
    const char *path,
    void *user_data);

int32_t ba_fos_call_progress(
    uint64_t cb_addr,
    uint32_t frame_index,
    uint32_t total_frames,
    uint32_t frame_number,
    double elapsed_ms,
    const uint8_t *path_nul,
    size_t path_len,
    uint64_t user_data) {
    if (cb_addr == 0u) return 0;
    const char *p = (path_nul && path_len > 0u) ? (const char *)path_nul : "";
    BaFosProgressFn fn = (BaFosProgressFn)(uintptr_t)cb_addr;
    return fn(frame_index, total_frames, frame_number, elapsed_ms, p,
              (void *)(uintptr_t)user_data);
}

/* ---- Current module path (for bundled worker discovery) ---- */

uint64_t ba_fos_self_lib_path(uint8_t *dst, size_t cap) {
#if defined(_WIN32)
    HMODULE mod = NULL;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCWSTR)&ba_fos_self_lib_path, &mod)) {
        return 0u;
    }
    DWORD wcap = 260u;
    wchar_t *wbuf = NULL;
    DWORD wlen = 0u;
    for (;;) {
        wchar_t *nb = (wchar_t *)realloc(wbuf, (size_t)wcap * sizeof(wchar_t));
        if (!nb) { free(wbuf); return 0u; }
        wbuf = nb;
        wlen = GetModuleFileNameW(mod, wbuf, wcap);
        if (wlen == 0u) { free(wbuf); return 0u; }
        if (wlen < wcap) break;
        if (wcap > (DWORD)(UINT32_MAX / 2u)) { free(wbuf); return 0u; }
        wcap *= 2u;
    }
    int need = WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wlen, NULL, 0, NULL, NULL);
    if (need <= 0) { free(wbuf); return 0u; }
    if (dst && cap >= (size_t)need) {
        WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wlen, (char *)dst, need, NULL, NULL);
    }
    free(wbuf);
    return (uint64_t)need;
#else
    Dl_info info;
    memset(&info, 0, sizeof(info));
    if (dladdr((const void *)(uintptr_t)&ba_fos_self_lib_path, &info) == 0 || !info.dli_fname) {
        return 0u;
    }
    size_t n = strlen(info.dli_fname);
    if (dst && cap >= n && n > 0u) {
        memcpy(dst, info.dli_fname, n);
    }
    return (uint64_t)n;
#endif
}

/* ---- Actual process working directory (UTF-8, no fixed cap) ---- */

uint64_t ba_fos_getcwd(uint8_t *dst, size_t cap) {
#if defined(_WIN32)
    DWORD wneed = GetCurrentDirectoryW(0u, NULL);
    if (wneed == 0u) return 0u;
    wchar_t *wbuf = (wchar_t *)malloc((size_t)wneed * sizeof(wchar_t));
    if (!wbuf) return 0u;
    DWORD wlen = GetCurrentDirectoryW(wneed, wbuf);
    if (wlen == 0u || wlen >= wneed) { free(wbuf); return 0u; }
    int need = WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wlen, NULL, 0, NULL, NULL);
    if (need <= 0) { free(wbuf); return 0u; }
    if (dst && cap >= (size_t)need) {
        WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wlen, (char *)dst, need, NULL, NULL);
    }
    free(wbuf);
    return (uint64_t)need;
#else
    size_t bcap = 256u;
    char *buf = NULL;
    for (;;) {
        char *nb = (char *)realloc(buf, bcap);
        if (!nb) { free(buf); return 0u; }
        buf = nb;
        if (getcwd(buf, bcap) != NULL) break;
        if (errno != ERANGE || bcap > SIZE_MAX / 2u) { free(buf); return 0u; }
        bcap *= 2u;
    }
    size_t n = strlen(buf);
    if (dst && cap >= n && n > 0u) {
        memcpy(dst, buf, n);
    }
    free(buf);
    return (uint64_t)n;
#endif
}

/* ---- Raw backtrace capture for failure_site ---- */

uint64_t ba_fos_backtrace(uint64_t *out, size_t cap) {
#if defined(BA_FOS_HAS_BACKTRACE)
    if (!out || cap == 0u) return 0u;
    size_t want = cap > (size_t)INT_MAX ? (size_t)INT_MAX : cap;
    if (want > SIZE_MAX / sizeof(void *)) return 0u;
    void **tmp = (void **)malloc(want * sizeof(void *));
    if (!tmp) return 0u;
    int n = backtrace(tmp, (int)want);
    uint64_t got = (n > 0) ? (uint64_t)n : 0u;
    for (uint64_t i = 0u; i < got; ++i) {
        out[i] = (uint64_t)(uintptr_t)tmp[i];
    }
    free(tmp);
    return got;
#else
    (void)out; (void)cap;
    return 0u;
#endif
}

uint32_t ba_fos_is_executable(const uint8_t *path_nul, size_t len) {
    if (!path_nul || len == 0u) return 0u;
#if defined(_WIN32)
    int wneed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                    (const char *)path_nul, -1, NULL, 0);
    if (wneed <= 0) return 0u;
    wchar_t *wbuf = (wchar_t *)malloc((size_t)wneed * sizeof(wchar_t));
    if (!wbuf) return 0u;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                            (const char *)path_nul, -1, wbuf, wneed) <= 0) {
        free(wbuf);
        return 0u;
    }
    DWORD attrs = GetFileAttributesW(wbuf);
    free(wbuf);
    if (attrs == INVALID_FILE_ATTRIBUTES) return 0u;
    return (attrs & FILE_ATTRIBUTE_DIRECTORY) ? 0u : 1u;
#else
    return (access((const char *)path_nul, X_OK) == 0) ? 1u : 0u;
#endif
}

uint64_t ba_fos_pid(void) {
#if defined(_WIN32)
    return (uint64_t)GetCurrentProcessId();
#else
    return (uint64_t)getpid();
#endif
}