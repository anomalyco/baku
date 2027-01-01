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
#include <fcntl.h>
#include <io.h>
#else
#if !defined(_GNU_SOURCE) && defined(__linux__)
#define _GNU_SOURCE
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <spawn.h>
#include <stdatomic.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#define BA_FOS_ENVIRON (*_NSGetEnviron())
#else
extern char **environ;
#define BA_FOS_ENVIRON environ
#endif
#if defined(__APPLE__) || defined(__GLIBC__)
#include <execinfo.h>
#define BA_FOS_HAS_BACKTRACE 1
#endif
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BA_FOS_SLOTS 16u
#define BA_FOS_TLS_SLOTS 8u
#define BA_FOS_PANIC 6
#define BA_FOS_OP_POISON_HELD 1001u
#define BA_FOS_OP_TLS_CLEANUP 1002u

extern int32_t ba_ffi_dispatch_inner(uint32_t op, const uint64_t *args);

/* ---- Host-dispatch forwarding hook (4 atomic pointers) ---- */

typedef int32_t (*BaFfiGuardFn)(uint32_t op, const uint64_t *args, size_t nargs);
typedef const uint8_t *(*BaFfiErrPtrFn)(void);
typedef const void *(*BaFfiHostApiFn)(void);
typedef uint64_t (*BaFfiLookupSlotFn)(const uint8_t *name, size_t len);

int32_t ba_fos_guard_call(uint32_t op, const uint64_t *args, size_t nargs);
const uint8_t *ba_fos_err_ptr(void);
const uint8_t *ba_fos_host_api_ptr(void);
uint64_t ba_fos_lookup_slot(const uint8_t *name, size_t len);

#if defined(_WIN32)
#define BA_FOS_VISIBLE __declspec(dllexport)
static volatile LONG64 g_dispatch_fns[4];
static uintptr_t ba_fos_dispatch_load(uint32_t idx) {
    return (uintptr_t)InterlockedCompareExchange64(&g_dispatch_fns[idx], 0, 0);
}
static void ba_fos_dispatch_store(uint32_t idx, uintptr_t val) {
    (void)InterlockedExchange64(&g_dispatch_fns[idx], (LONG64)val);
}
#else
#define BA_FOS_VISIBLE __attribute__((visibility("default")))
static _Atomic uintptr_t g_dispatch_fns[4];
static uintptr_t ba_fos_dispatch_load(uint32_t idx) {
    return atomic_load_explicit(&g_dispatch_fns[idx], memory_order_acquire);
}
static void ba_fos_dispatch_store(uint32_t idx, uintptr_t val) {
    atomic_store_explicit(&g_dispatch_fns[idx], val, memory_order_release);
}
#endif

uint64_t ba_fos_dispatch_host_api_addr(void) {
    return (uint64_t)(uintptr_t)ba_fos_dispatch_load(2u);
}

uint64_t ba_fos_dispatch_lookup_slot_addr(void) {
    return (uint64_t)(uintptr_t)ba_fos_dispatch_load(3u);
}

BA_FOS_VISIBLE void ba_fos_bind_host_dispatch(
    uint64_t guard_fn,
    uint64_t err_ptr_fn,
    uint64_t host_api_fn,
    uint64_t lookup_slot_fn) {
    uintptr_t guard = (uintptr_t)guard_fn;
    uintptr_t errp = (uintptr_t)err_ptr_fn;
    uintptr_t hapi = (uintptr_t)host_api_fn;
    uintptr_t lslt = (uintptr_t)lookup_slot_fn;
    ba_fos_dispatch_store(0u, guard == (uintptr_t)&ba_fos_guard_call ? 0u : guard);
    ba_fos_dispatch_store(1u, errp == (uintptr_t)&ba_fos_err_ptr ? 0u : errp);
    ba_fos_dispatch_store(2u, hapi == (uintptr_t)&ba_fos_host_api_ptr ? 0u : hapi);
    ba_fos_dispatch_store(3u, lslt == (uintptr_t)&ba_fos_lookup_slot ? 0u : lslt);
}

#if !defined(_WIN32)
BA_FOS_VISIBLE __attribute__((weak))
void ba_ffi_bind_host_dispatch(
    uint64_t guard_fn,
    uint64_t err_ptr_fn,
    uint64_t host_api_fn,
    uint64_t lookup_slot_fn) {
    ba_fos_bind_host_dispatch(guard_fn, err_ptr_fn, host_api_fn, lookup_slot_fn);
}
#endif

void ba_fos_local_dispatch_addrs(uint64_t *out, size_t out_cap) {
    if (!out || out_cap < 4u) return;
    out[0] = (uint64_t)(uintptr_t)&ba_fos_guard_call;
    out[1] = (uint64_t)(uintptr_t)&ba_fos_err_ptr;
    out[2] = (uint64_t)(uintptr_t)&ba_fos_host_api_ptr;
    out[3] = (uint64_t)(uintptr_t)&ba_fos_lookup_slot;
}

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
    uint8_t *plugin_trap_msg;
    size_t plugin_trap_msg_len;
    size_t plugin_trap_msg_cap;
    uint8_t *stdout_buf;
    size_t stdout_len;
    size_t stdout_capacity;
    int stdout_active;
    int stdout_saved_fd;
    int stdout_tmp_fd;
#if defined(_WIN32)
    HANDLE stdout_saved_handle;
#endif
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
    free(t->plugin_trap_msg);
    free(t->stdout_buf);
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
    uintptr_t hook = ba_fos_dispatch_load(1u);
    if (hook != 0u && hook != (uintptr_t)&ba_fos_err_ptr) {
        BaFfiErrPtrFn fn = (BaFfiErrPtrFn)hook;
        return fn();
    }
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
    uintptr_t hook = ba_fos_dispatch_load(0u);
    if (hook != 0u && hook != (uintptr_t)&ba_fos_guard_call) {
        BaFfiGuardFn fn = (BaFfiGuardFn)hook;
        return fn(op, args, nargs);
    }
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

#if defined(_MSC_VER)
#define BA_FOS_FP_ATTR __declspec(noinline)
#elif defined(__clang__)
#define BA_FOS_FP_ATTR __attribute__((noinline))
#elif defined(__GNUC__)
#define BA_FOS_FP_ATTR __attribute__((noinline, optimize("no-omit-frame-pointer")))
#else
#define BA_FOS_FP_ATTR
#endif

#if !defined(_WIN32) && (defined(__linux__) || defined(__APPLE__))
static int ba_fos_stack_bounds(uintptr_t *lo, uintptr_t *hi) {
#if defined(__linux__)
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) != 0) return 0;
    void *addr = NULL;
    size_t size = 0u;
    int ok = pthread_attr_getstack(&attr, &addr, &size) == 0;
    pthread_attr_destroy(&attr);
    if (!ok || !addr || size == 0u) return 0;
    uintptr_t base = (uintptr_t)addr;
    if (base > UINTPTR_MAX - size) return 0;
    *lo = base;
    *hi = base + size;
    return 1;
#elif defined(__APPLE__)
    void *base = pthread_get_stackaddr_np(pthread_self());
    size_t size = pthread_get_stacksize_np(pthread_self());
    if (!base || size == 0u) return 0;
    uintptr_t top = (uintptr_t)base;
    if (top < (uintptr_t)size) return 0;
    *hi = top;
    *lo = top - (uintptr_t)size;
    return 1;
#else
    (void)lo;
    (void)hi;
    return 0;
#endif
}

static size_t ba_fos_fp_walk(uintptr_t *out, size_t cap) {
#if defined(__GNUC__) || defined(__clang__)
    uintptr_t lo = 0u;
    uintptr_t hi = 0u;
    if (!ba_fos_stack_bounds(&lo, &hi)) return 0u;
    uintptr_t fp = (uintptr_t)__builtin_frame_address(0);
    const uintptr_t align_mask = sizeof(void *) - 1u;
    const size_t frame_bytes = 2u * sizeof(void *);
    size_t n = 0u;
    while (n < cap) {
        if ((fp & align_mask) != 0u) break;
        if (fp < lo) break;
        if (hi < frame_bytes) break;
        if (fp > hi - frame_bytes) break;
        const uintptr_t *frame = (const uintptr_t *)(uintptr_t)fp;
        uintptr_t next_fp = frame[0];
        uintptr_t ret = frame[1];
        if (ret == 0u) break;
        out[n++] = ret;
        if (next_fp == 0u) break;
        if ((next_fp & align_mask) != 0u) break;
        if (next_fp <= fp) break;
        if (next_fp < lo) break;
        if (hi < frame_bytes) break;
        if (next_fp > hi - frame_bytes) break;
        fp = next_fp;
    }
    return n;
#else
    (void)out;
    (void)cap;
    return 0u;
#endif
}
#endif

BA_FOS_FP_ATTR
uint64_t ba_fos_backtrace(uint64_t *out, size_t cap) {
    if (!out || cap == 0u) return 0u;
    size_t want = cap > (size_t)INT_MAX ? (size_t)INT_MAX : cap;
    if (want > SIZE_MAX / sizeof(void *)) return 0u;
#if defined(_WIN32)
    void **tmp = (void **)malloc(want * sizeof(void *));
    if (!tmp) return 0u;
    USHORT n = CaptureStackBackTrace(0u, (ULONG)want, tmp, NULL);
    uint64_t got = (uint64_t)n;
    for (uint64_t i = 0u; i < got; ++i) {
        out[i] = (uint64_t)(uintptr_t)tmp[i];
    }
    free(tmp);
    return got;
#else
    uint64_t got = 0u;
#if defined(BA_FOS_HAS_BACKTRACE)
    void **tmp = (void **)malloc(want * sizeof(void *));
    if (tmp) {
        int n = backtrace(tmp, (int)want);
        if (n > 0) got = (uint64_t)n;
        for (uint64_t i = 0u; i < got; ++i) {
            out[i] = (uint64_t)(uintptr_t)tmp[i];
        }
        free(tmp);
    }
#endif
#if (defined(__linux__) || defined(__APPLE__)) && (defined(__GNUC__) || defined(__clang__))
    uintptr_t *fpbuf = (uintptr_t *)malloc(want * sizeof(uintptr_t));
    if (fpbuf) {
        uint64_t fp_got = (uint64_t)ba_fos_fp_walk(fpbuf, want);
        if (fp_got > got) {
            for (uint64_t i = 0u; i < fp_got; ++i) {
                out[i] = (uint64_t)fpbuf[i];
            }
            got = fp_got;
        }
        free(fpbuf);
    }
#endif
    return got;
#endif
}

/* ---- Failure-site address symbolization (dladdr + addr2line/llvm-symbolizer/atos) ---- */

#if !defined(_WIN32)
static int ba_fos_run_capture(char *const argv[], uint8_t **out, size_t *out_len) {
    *out = NULL;
    *out_len = 0u;
    int pipefd[2];
    if (pipe(pipefd) != 0) return 0;
    posix_spawn_file_actions_t acts;
    if (posix_spawn_file_actions_init(&acts) != 0) {
        (void)close(pipefd[0]);
        (void)close(pipefd[1]);
        return 0;
    }
    int ok = 1;
    if (posix_spawn_file_actions_adddup2(&acts, pipefd[1], 1) != 0) ok = 0;
    if (ok && posix_spawn_file_actions_addopen(&acts, 2, "/dev/null", O_WRONLY, 0) != 0) ok = 0;
    pid_t pid = 0;
    int rc = -1;
    if (ok) {
        rc = posix_spawnp(&pid, argv[0], &acts, NULL, argv, BA_FOS_ENVIRON);
    }
    posix_spawn_file_actions_destroy(&acts);
    (void)close(pipefd[1]);
    if (!ok || rc != 0) {
        (void)close(pipefd[0]);
        return 0;
    }
    uint8_t *buf = NULL;
    size_t len = 0u;
    size_t cap = 0u;
    for (;;) {
        uint8_t chunk[4096];
        ssize_t n = read(pipefd[0], chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        size_t un = (size_t)n;
        if (un > SIZE_MAX - len - 1u) break;
        size_t need = len + un + 1u;
        if (need > cap) {
            size_t ncap = cap == 0u ? 4096u : cap;
            while (ncap < need) {
                if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
                ncap *= 2u;
            }
            uint8_t *nb = (uint8_t *)realloc(buf, ncap);
            if (!nb) break;
            buf = nb;
            cap = ncap;
        }
        memcpy(buf + len, chunk, un);
        len += un;
    }
    (void)close(pipefd[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!buf) {
        buf = (uint8_t *)malloc(1u);
        if (!buf) return 0;
        cap = 1u;
    }
    buf[len] = '\0';
    (void)cap;
    *out = buf;
    *out_len = len;
    return 1;
}

static char *ba_fos_trim_span(char *s, size_t *out_len) {
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t n = strlen(s);
    while (n > 0u && (s[n - 1u] == ' ' || s[n - 1u] == '\t' || s[n - 1u] == '\r' || s[n - 1u] == '\n')) {
        s[n - 1u] = '\0';
        n--;
    }
    *out_len = n;
    return s;
}

static char *ba_fos_next_line(char **cursor) {
    char *start = *cursor;
    if (!start || *start == '\0') return NULL;
    char *nl = strchr(start, '\n');
    if (nl) {
        *nl = '\0';
        *cursor = nl + 1;
    } else {
        *cursor = start + strlen(start);
    }
    return start;
}

static int ba_fos_parse_u32_digits(const char *s, uint32_t *out) {
    if (!s || *s == '\0') return 0;
    uint64_t v = 0u;
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        v = v * 10u + (uint64_t)(*p - '0');
        if (v > 4294967295ull) return 0;
    }
    *out = (uint32_t)v;
    return 1;
}

static void ba_fos_parse_location(char *locline, char **path_out, uint32_t *line_out, uint32_t *col_out) {
    size_t n = 0u;
    char *s = ba_fos_trim_span(locline, &n);
    *path_out = NULL;
    *line_out = 0u;
    *col_out = 0u;
    if (n == 0u || strcmp(s, "??") == 0 || strcmp(s, "??:0") == 0) return;
    char *last = strrchr(s, ':');
    if (!last) return;
    uint32_t n1 = 0u;
    if (!ba_fos_parse_u32_digits(last + 1, &n1)) return;
    *last = '\0';
    uint32_t line = n1;
    uint32_t col = 0u;
    char *prev = strrchr(s, ':');
    if (prev) {
        uint32_t n2 = 0u;
        if (ba_fos_parse_u32_digits(prev + 1, &n2) && prev != s) {
            line = n2;
            col = n1;
            *prev = '\0';
        }
    }
    *path_out = s;
    *line_out = line;
    *col_out = col;
}

static int ba_fos_try_symbolizer_tool(
    const char *tool,
    const char *module,
    uintptr_t base,
    uintptr_t query,
    char **func_out,
    char **path_out,
    uint32_t *line_out,
    uint32_t *col_out
) {
    char hex_addr[64];
    char hex_base[64];
    char hex_query[64];
    (void)snprintf(hex_addr, sizeof(hex_addr), "0x%llx", (unsigned long long)(query - base));
    (void)snprintf(hex_base, sizeof(hex_base), "0x%llx", (unsigned long long)base);
    (void)snprintf(hex_query, sizeof(hex_query), "0x%llx", (unsigned long long)query);
    uint8_t *captured = NULL;
    size_t captured_len = 0u;
    int ran = 0;
#if defined(__APPLE__)
    if (strcmp(tool, "atos") == 0) {
        char *argv[8];
        argv[0] = (char *)"atos";
        argv[1] = (char *)"-o";
        argv[2] = (char *)module;
        argv[3] = (char *)"-l";
        argv[4] = hex_base;
        argv[5] = hex_query;
        argv[6] = NULL;
        ran = ba_fos_run_capture(argv, &captured, &captured_len);
    } else
#endif
    if (strcmp(tool, "addr2line") == 0) {
        char *argv[8];
        argv[0] = (char *)"addr2line";
        argv[1] = (char *)"-f";
        argv[2] = (char *)"-C";
        argv[3] = (char *)"-e";
        argv[4] = (char *)module;
        argv[5] = hex_addr;
        argv[6] = NULL;
        ran = ba_fos_run_capture(argv, &captured, &captured_len);
    } else {
        size_t mlen = strlen(module);
        char *objarg = (char *)malloc(mlen + 8u);
        if (!objarg) return 0;
        memcpy(objarg, "--obj=", 6u);
        memcpy(objarg + 6u, module, mlen + 1u);
        char *argv[8];
        argv[0] = (char *)"llvm-symbolizer";
        argv[1] = objarg;
        argv[2] = (char *)"-f";
        argv[3] = (char *)"-C";
        argv[4] = hex_addr;
        argv[5] = NULL;
        ran = ba_fos_run_capture(argv, &captured, &captured_len);
        free(objarg);
    }
    (void)captured_len;
    if (!ran || !captured) {
        free(captured);
        return 0;
    }
    int ok = 0;
#if defined(__APPLE__)
    if (strcmp(tool, "atos") == 0) {
        /* atos prints one line: "func (in binary) (file:line)" or
           "func (in binary) + offset" when no debug info is available. */
        char *acursor = (char *)captured;
        for (;;) {
            char *ln = ba_fos_next_line(&acursor);
            if (!ln) break;
            size_t ln_len = 0u;
            char *t = ba_fos_trim_span(ln, &ln_len);
            if (ln_len == 0u) continue;
            char *func_span = t;
            char *rest = NULL;
            char *in_marker = strstr(t, " (in ");
            if (in_marker) {
                *in_marker = '\0';
                char *in_end = strchr(in_marker + 5u, ')');
                if (in_end) rest = in_end + 1u;
            }
            if (rest) {
                while (*rest == ' ' || *rest == '\t') rest++;
            }
            if (rest && *rest == '(') {
                char *loc = rest + 1u;
                char *loc_end = strchr(loc, ')');
                if (loc_end) {
                    *loc_end = '\0';
                    char *path = NULL;
                    uint32_t line = 0u;
                    uint32_t col = 0u;
                    ba_fos_parse_location(loc, &path, &line, &col);
                    if (path && line > 0u) {
                        char *path_dup = strdup(path);
                        if (path_dup) {
                            *path_out = path_dup;
                            *line_out = line;
                            *col_out = col;
                            if (func_span[0] != '\0' && strcmp(func_span, "??") != 0) {
                                *func_out = strdup(func_span);
                            }
                            ok = 1;
                        }
                    }
                }
            }
            break;
        }
    } else
#endif
    {
        char *cursor = (char *)captured;
        char *func_line = NULL;
        char *loc_line = NULL;
        for (;;) {
            char *ln = ba_fos_next_line(&cursor);
            if (!ln) break;
            size_t ln_len = 0u;
            char *t = ba_fos_trim_span(ln, &ln_len);
            if (ln_len == 0u) continue;
            if (!func_line) {
                func_line = t;
            } else {
                loc_line = t;
                break;
            }
        }
        if (loc_line) {
            char *path = NULL;
            uint32_t line = 0u;
            uint32_t col = 0u;
            ba_fos_parse_location(loc_line, &path, &line, &col);
            if (path && line > 0u) {
                if (func_line && strcmp(func_line, "??") != 0) {
                    *func_out = strdup(func_line);
                }
                *path_out = strdup(path);
                *line_out = line;
                *col_out = col > 0u ? col : 0u;
                ok = (*path_out != NULL);
            }
        }
    }
    free(captured);
    return ok;
}
#endif

uint64_t ba_fos_symbolize_addr(uint64_t addr, uint8_t *dst, size_t cap) {
#if defined(_WIN32)
    (void)addr; (void)dst; (void)cap;
    return 0u;
#else
    if (addr == 0u) return 0u;
    uintptr_t raw = (uintptr_t)addr;
    uintptr_t query = raw > 0u ? raw - 1u : raw;
    Dl_info info;
    memset(&info, 0, sizeof(info));
    if (dladdr((const void *)query, &info) == 0 || !info.dli_fname) {
        memset(&info, 0, sizeof(info));
        if (dladdr((const void *)raw, &info) == 0 || !info.dli_fname) {
            return 0u;
        }
        query = raw;
    }
    const char *module = info.dli_fname;
    uintptr_t base = (uintptr_t)info.dli_fbase;
    char *func = NULL;
    char *path = NULL;
    uint32_t line = 0u;
    uint32_t col = 0u;
    Dl_info own_info;
    memset(&own_info, 0, sizeof(own_info));
    int skip_tool = 0;
    if (dladdr((const void *)(uintptr_t)&ba_fos_symbolize_addr, &own_info) != 0 &&
        own_info.dli_fbase && (uintptr_t)own_info.dli_fbase == base) {
        skip_tool = 1;
    }
    if (!skip_tool && base != 0u && query >= base) {
        if (!ba_fos_try_symbolizer_tool("addr2line", module, base, query, &func, &path, &line, &col)) {
            if (!ba_fos_try_symbolizer_tool("llvm-symbolizer", module, base, query, &func, &path, &line, &col)) {
#if defined(__APPLE__)
                (void)ba_fos_try_symbolizer_tool("atos", module, base, query, &func, &path, &line, &col);
#endif
            }
        }
    }
    if (!func && info.dli_sname && info.dli_sname[0] != '\0') {
        func = strdup(info.dli_sname);
    }
    const char *path_src = path ? path : module;
    size_t fn_len = func ? strlen(func) : 0u;
    size_t path_len = path_src ? strlen(path_src) : 0u;
    if (fn_len > 4294967295ull || path_len > 4294967295ull) {
        free(func); free(path);
        return 0u;
    }
    if (fn_len > SIZE_MAX - 16u || path_len > SIZE_MAX - 16u - fn_len) {
        free(func); free(path);
        return 0u;
    }
    uint64_t total64 = 16u + (uint64_t)fn_len + (uint64_t)path_len;
    if (total64 > (uint64_t)SIZE_MAX) {
        free(func); free(path);
        return 0u;
    }
    size_t total = (size_t)total64;
    if (dst && cap >= total) {
        uint32_t hdr[4];
        hdr[0] = line;
        hdr[1] = col;
        hdr[2] = (uint32_t)fn_len;
        hdr[3] = (uint32_t)path_len;
        memcpy(dst, hdr, 16u);
        if (fn_len > 0u && func) memcpy(dst + 16u, func, fn_len);
        if (path_len > 0u && path_src) memcpy(dst + 16u + fn_len, path_src, path_len);
    }
    free(func);
    free(path);
    return (uint64_t)total;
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

/* ---- Shared libba_ffi host-dispatch binding, plugin invocation & stdout capture ---- */

static void ba_fos_set_error2(const char *prefix, const char *detail) {
    size_t plen = prefix ? strlen(prefix) : 0u;
    size_t dlen = detail ? strlen(detail) : 0u;
    ba_fos_err_set_raw(prefix, plen, (const uint8_t *)detail, dlen);
}

#if defined(_WIN32)
static wchar_t *ba_fos_utf8_to_wide_path(const uint8_t *s, size_t len) {
    if (!s || len == 0u || len > (size_t)INT_MAX) return NULL;
    if (memchr(s, 0, len) != NULL) return NULL;
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                   (const char *)s, (int)len, NULL, 0);
    if (need <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                            (const char *)s, (int)len, w, need) <= 0) {
        free(w);
        return NULL;
    }
    w[need] = L'\0';
    return w;
}

static HMODULE ba_fos_load_pinned_win(const wchar_t *wpath) {
    HMODULE mod = LoadLibraryW(wpath);
    if (!mod) return NULL;
    HMODULE pinned = NULL;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, wpath, &pinned) || !pinned) {
        pinned = NULL;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN |
                                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                                (LPCWSTR)mod, &pinned) ||
            !pinned) {
            (void)FreeLibrary(mod);
            return NULL;
        }
    }
    return pinned;
}

static uint64_t ba_fos_win_sym(HMODULE mod, const char *name) {
    FARPROC p = GetProcAddress(mod, name);
    return (uint64_t)(uintptr_t)p;
}
#else
static char *ba_fos_dup_path_cstr(const uint8_t *path, size_t len) {
    if (!path || len == 0u || len == SIZE_MAX) return NULL;
    if (memchr(path, 0, len) != NULL) return NULL;
    char *s = (char *)malloc(len + 1u);
    if (!s) return NULL;
    memcpy(s, path, len);
    s[len] = '\0';
    return s;
}

static void *ba_fos_dlopen_pinned(const char *path) {
    int flags = RTLD_NOW | RTLD_LOCAL;
#if defined(RTLD_NODELETE)
    flags |= RTLD_NODELETE;
#endif
    return dlopen(path, flags);
}

static uint64_t ba_fos_posix_sym(void *h, const char *name) {
    (void)dlerror();
    void *p = dlsym(h, name);
    (void)dlerror();
    return (uint64_t)(uintptr_t)p;
}
#endif

#if defined(_WIN32)
static volatile LONG64 g_shared_bound = 0;
static int ba_fos_shared_is_bound(void) {
    return InterlockedCompareExchange64(&g_shared_bound, 0, 0) != 0;
}
static void ba_fos_shared_set_bound(void) {
    (void)InterlockedExchange64(&g_shared_bound, 1);
}
#else
static _Atomic int g_shared_bound = 0;
static int ba_fos_shared_is_bound(void) {
    return atomic_load_explicit(&g_shared_bound, memory_order_acquire) != 0;
}
static void ba_fos_shared_set_bound(void) {
    atomic_store_explicit(&g_shared_bound, 1, memory_order_release);
}
#endif

int32_t ba_fos_bind_shared_lib(const uint8_t *lib_path, size_t len) {
    if (ba_fos_shared_is_bound()) return 0;
    if (!lib_path || len == 0u) {
        ba_fos_set_error2("bind_shared_lib: ", "empty library path");
        return 1;
    }
#if defined(_WIN32)
    wchar_t *wpath = ba_fos_utf8_to_wide_path(lib_path, len);
    if (!wpath) {
        ba_fos_set_error2("bind_shared_lib: ", "invalid library path");
        return 1;
    }
    HMODULE mod = ba_fos_load_pinned_win(wpath);
    free(wpath);
    if (!mod) {
        ba_fos_set_error2("bind_shared_lib: ", "LoadLibraryW failed");
        return 1;
    }
    FARPROC sym = GetProcAddress(mod, "ba_ffi_bind_host_dispatch");
    if (!sym) {
        ba_fos_set_error2("bind_shared_lib: ", "missing ba_ffi_bind_host_dispatch");
        return 1;
    }
    uint64_t addrs[4];
    ba_fos_local_dispatch_addrs(addrs, 4u);
    typedef void (*BaFosBindFn)(uint64_t, uint64_t, uint64_t, uint64_t);
    BaFosBindFn bind = (BaFosBindFn)(uintptr_t)sym;
    bind(addrs[0], addrs[1], addrs[2], addrs[3]);
    ba_fos_shared_set_bound();
    return 0;
#else
    char *cpath = ba_fos_dup_path_cstr(lib_path, len);
    if (!cpath) {
        ba_fos_set_error2("bind_shared_lib: ", "invalid library path");
        return 1;
    }
    void *h = ba_fos_dlopen_pinned(cpath);
    if (!h) {
        const char *de = dlerror();
        ba_fos_set_error2("bind_shared_lib: dlopen failed: ", de ? de : "unknown error");
        free(cpath);
        return 1;
    }
    (void)dlerror();
    void *sym = dlsym(h, "ba_ffi_bind_host_dispatch");
    const char *de = dlerror();
    free(cpath);
    if (!sym || de) {
        ba_fos_set_error2("bind_shared_lib: ", "missing ba_ffi_bind_host_dispatch");
        return 1;
    }
    uint64_t addrs[4];
    ba_fos_local_dispatch_addrs(addrs, 4u);
    typedef void (*BaFosBindFn)(uint64_t, uint64_t, uint64_t, uint64_t);
    BaFosBindFn bind = (BaFosBindFn)(uintptr_t)sym;
    bind(addrs[0], addrs[1], addrs[2], addrs[3]);
    ba_fos_shared_set_bound();
    return 0;
#endif
}

int32_t ba_fos_plugin_dlopen_resolve(
    const uint8_t *plugin_path,
    size_t len,
    uint64_t *out,
    size_t out_cap) {
    if (!out || out_cap < 8u) {
        ba_fos_set_error2("plugin_dlopen_resolve: ", "output array too small");
        return 1;
    }
    for (size_t i = 0u; i < 8u; ++i) out[i] = 0u;
    if (!plugin_path || len == 0u) {
        ba_fos_set_error2("plugin_dlopen_resolve: ", "empty plugin path");
        return 1;
    }
#if defined(_WIN32)
    wchar_t *wpath = ba_fos_utf8_to_wide_path(plugin_path, len);
    if (!wpath) {
        ba_fos_set_error2("plugin_dlopen_resolve: ", "invalid plugin path");
        return 1;
    }
    HMODULE mod = ba_fos_load_pinned_win(wpath);
    free(wpath);
    if (!mod) {
        ba_fos_set_error2("plugin_dlopen_resolve: ", "LoadLibraryW failed");
        return 1;
    }
    uint64_t direct = ba_fos_win_sym(mod, "ba_blood_entry_direct");
    uint64_t legacy = ba_fos_win_sym(mod, "ba_blood_entry");
    if (direct == 0u && legacy == 0u) {
        ba_fos_set_error2("plugin_dlopen_resolve: ",
                          "plugin exports neither ba_blood_entry_direct nor ba_blood_entry");
        return 1;
    }
    out[0] = (direct != 0u) ? 1u : 0u;
    out[1] = (direct != 0u) ? direct : legacy;
    out[2] = ba_fos_win_sym(mod, "blood_thread_enter");
    out[3] = ba_fos_win_sym(mod, "blood_thread_leave");
    out[4] = ba_fos_win_sym(mod, "blood_cdylib_last_trap");
    out[5] = ba_fos_win_sym(mod, "blood_last_trap_code");
    out[6] = ba_fos_win_sym(mod, "blood_last_trap_msg");
    if (direct != 0u) {
        uint64_t tag_sym = ba_fos_win_sym(mod, "ba_blood_direct_abi_tag");
        if (tag_sym != 0u) {
            typedef uint64_t (*BaAbiTagFn)(void);
            out[7] = ((BaAbiTagFn)(uintptr_t)tag_sym)();
        }
    }
    return 0;
#else
    char *cpath = ba_fos_dup_path_cstr(plugin_path, len);
    if (!cpath) {
        ba_fos_set_error2("plugin_dlopen_resolve: ", "invalid plugin path");
        return 1;
    }
    void *h = ba_fos_dlopen_pinned(cpath);
    if (!h) {
        const char *de = dlerror();
        ba_fos_set_error2("plugin_dlopen_resolve: dlopen failed: ", de ? de : "unknown error");
        free(cpath);
        return 1;
    }
    free(cpath);
    uint64_t direct = ba_fos_posix_sym(h, "ba_blood_entry_direct");
    uint64_t legacy = ba_fos_posix_sym(h, "ba_blood_entry");
    if (direct == 0u && legacy == 0u) {
        ba_fos_set_error2("plugin_dlopen_resolve: ",
                          "plugin exports neither ba_blood_entry_direct nor ba_blood_entry");
        return 1;
    }
    out[0] = (direct != 0u) ? 1u : 0u;
    out[1] = (direct != 0u) ? direct : legacy;
    out[2] = ba_fos_posix_sym(h, "blood_thread_enter");
    out[3] = ba_fos_posix_sym(h, "blood_thread_leave");
    out[4] = ba_fos_posix_sym(h, "blood_cdylib_last_trap");
    out[5] = ba_fos_posix_sym(h, "blood_last_trap_code");
    out[6] = ba_fos_posix_sym(h, "blood_last_trap_msg");
    if (direct != 0u) {
        uint64_t tag_sym = ba_fos_posix_sym(h, "ba_blood_direct_abi_tag");
        if (tag_sym != 0u) {
            typedef uint64_t (*BaAbiTagFn)(void);
            out[7] = ((BaAbiTagFn)(uintptr_t)tag_sym)();
        }
    }
    return 0;
#endif
}

static void ba_fos_plugin_trap_set(const char *msg, size_t len) {
    BaFosTls *t = ba_fos_tls_get(1);
    if (!t) return;
    if (!msg || len == 0u) {
        t->plugin_trap_msg_len = 0u;
        return;
    }
    if (len > t->plugin_trap_msg_cap) {
        uint8_t *nb = (uint8_t *)realloc(t->plugin_trap_msg, len);
        if (!nb) {
            t->plugin_trap_msg_len = 0u;
            return;
        }
        t->plugin_trap_msg = nb;
        t->plugin_trap_msg_cap = len;
    }
    memcpy(t->plugin_trap_msg, msg, len);
    t->plugin_trap_msg_len = len;
}

uint64_t ba_fos_plugin_trap_msg_len(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    return t ? (uint64_t)t->plugin_trap_msg_len : 0u;
}

uint64_t ba_fos_plugin_trap_msg_copy(uint8_t *dst, size_t cap) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t || t->plugin_trap_msg_len == 0u) return 0u;
    size_t n = t->plugin_trap_msg_len;
    if (n > cap) n = cap;
    if (n > 0u && dst) memcpy(dst, t->plugin_trap_msg, n);
    return (uint64_t)n;
}

int32_t ba_fos_invoke_plugin(
    uint32_t is_direct,
    uint64_t entry_fn,
    uint64_t thread_enter_fn,
    uint64_t thread_leave_fn,
    uint64_t cdylib_trap_fn,
    uint64_t last_trap_code_fn,
    uint64_t last_trap_msg_fn,
    uint64_t scene_handle,
    int32_t *out_status,
    int32_t *out_trapped,
    int32_t *out_trap_code) {
    if (out_status) *out_status = 0;
    if (out_trapped) *out_trapped = 0;
    if (out_trap_code) *out_trap_code = 0;
    BaFosTls *t = ba_fos_tls_get(1);
    if (t) t->plugin_trap_msg_len = 0u;
    ba_fos_err_clear();
    if (entry_fn == 0u) {
        ba_fos_set_error2("plugin: ", "null entry function");
        if (out_status) *out_status = 1;
        return 1;
    }
    if (thread_enter_fn != 0u) {
        typedef int32_t (*BaFosEnterFn)(void);
        BaFosEnterFn enter = (BaFosEnterFn)(uintptr_t)thread_enter_fn;
        (void)enter();
    }
    int32_t status = 0;
    if (is_direct != 0u) {
        typedef int32_t (*BaFosDirectFn)(uint64_t);
        BaFosDirectFn entry = (BaFosDirectFn)(uintptr_t)entry_fn;
        status = entry(scene_handle);
    } else {
        typedef int32_t (*BaFosLegacyFn)(const void *, uint64_t);
        BaFosLegacyFn entry = (BaFosLegacyFn)(uintptr_t)entry_fn;
        status = entry((const void *)ba_fos_host_api_ptr(), scene_handle);
    }
    int32_t trapped = 0;
    if (cdylib_trap_fn != 0u) {
        typedef int32_t (*BaFosTrapFn)(void);
        BaFosTrapFn fn = (BaFosTrapFn)(uintptr_t)cdylib_trap_fn;
        trapped = fn();
    }
    int32_t trap_code = 0;
    if (last_trap_code_fn != 0u) {
        typedef int32_t (*BaFosTrapFn)(void);
        BaFosTrapFn fn = (BaFosTrapFn)(uintptr_t)last_trap_code_fn;
        trap_code = fn();
    }
    int32_t resolved = 0;
    if (trapped != 0 || trap_code != 0) {
        resolved = (trap_code != 0) ? trap_code : trapped;
        if (last_trap_msg_fn != 0u) {
            typedef const char *(*BaFosTrapMsgFn)(void);
            BaFosTrapMsgFn fn = (BaFosTrapMsgFn)(uintptr_t)last_trap_msg_fn;
            const char *msg = fn();
            if (msg) ba_fos_plugin_trap_set(msg, strlen(msg));
        }
    }
    if (thread_leave_fn != 0u) {
        typedef void (*BaFosLeaveFn)(void);
        BaFosLeaveFn leave = (BaFosLeaveFn)(uintptr_t)thread_leave_fn;
        leave();
    }
    if (out_status) *out_status = status;
    if (out_trapped) *out_trapped = trapped;
    if (out_trap_code) *out_trap_code = resolved;
    return status;
}

/* ---- Serialized stdout (fd 1) capture ---- */

#if defined(_WIN32)
static SRWLOCK g_stdout_cap_lock = SRWLOCK_INIT;
static void ba_fos_stdout_cap_lock(void) { AcquireSRWLockExclusive(&g_stdout_cap_lock); }
static void ba_fos_stdout_cap_unlock(void) { ReleaseSRWLockExclusive(&g_stdout_cap_lock); }

static int ba_fos_stdout_cap_tmp_fd(void) {
    DWORD need = GetTempPathW(0u, NULL);
    if (need == 0u) return -1;
    wchar_t *dir = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!dir) return -1;
    DWORD got = GetTempPathW(need, dir);
    if (got == 0u || got > need) {
        free(dir);
        return -1;
    }
    wchar_t *name = (wchar_t *)malloc((size_t)MAX_PATH * sizeof(wchar_t));
    if (!name) {
        free(dir);
        return -1;
    }
    UINT made = GetTempFileNameW(dir, L"bak", 0u, name);
    free(dir);
    if (made == 0u) {
        free(name);
        return -1;
    }
    HANDLE h = CreateFileW(name, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                           NULL);
    if (h == INVALID_HANDLE_VALUE) {
        (void)DeleteFileW(name);
        free(name);
        return -1;
    }
    (void)DeleteFileW(name);
    free(name);
    int fd = _open_osfhandle((intptr_t)h, _O_RDWR | _O_BINARY);
    if (fd < 0) {
        CloseHandle(h);
        return -1;
    }
    return fd;
}
#else
static pthread_mutex_t g_stdout_cap_mutex = PTHREAD_MUTEX_INITIALIZER;
static void ba_fos_stdout_cap_lock(void) { (void)pthread_mutex_lock(&g_stdout_cap_mutex); }
static void ba_fos_stdout_cap_unlock(void) { (void)pthread_mutex_unlock(&g_stdout_cap_mutex); }

static int ba_fos_stdout_cap_tmp_fd(void) {
    const char *dir = getenv("TMPDIR");
    if (!dir || dir[0] == '\0') dir = "/tmp";
    size_t dlen = strlen(dir);
    int need_slash = (dir[dlen - 1u] != '/') ? 1 : 0;
    static const char suffix[] = ".ba_fos_stdout_XXXXXX";
    if (dlen > SIZE_MAX - sizeof(suffix) - 2u) return -1;
    char *tmpl = (char *)malloc(dlen + (size_t)need_slash + sizeof(suffix));
    if (!tmpl) return -1;
    memcpy(tmpl, dir, dlen);
    size_t pos = dlen;
    if (need_slash) tmpl[pos++] = '/';
    memcpy(tmpl + pos, suffix, sizeof(suffix));
    int fd = mkstemp(tmpl);
    if (fd >= 0) {
        (void)unlink(tmpl);
    }
    free(tmpl);
    return fd;
}
#endif

static int ba_fos_stdout_buf_append(BaFosTls *t, const uint8_t *data, size_t n) {
    if (n == 0u) return 1;
    if (n > SIZE_MAX - t->stdout_len) return 0;
    size_t need = t->stdout_len + n;
    if (need > t->stdout_capacity) {
        size_t ncap = t->stdout_capacity ? t->stdout_capacity : 4096u;
        while (ncap < need) {
            if (ncap > SIZE_MAX / 2u) {
                ncap = need;
                break;
            }
            ncap *= 2u;
        }
        if (ncap < need) return 0;
        uint8_t *nb = (uint8_t *)realloc(t->stdout_buf, ncap);
        if (!nb) return 0;
        t->stdout_buf = nb;
        t->stdout_capacity = ncap;
    }
    memcpy(t->stdout_buf + t->stdout_len, data, n);
    t->stdout_len += n;
    return 1;
}

int32_t ba_fos_stdout_cap_begin(void) {
    BaFosTls *t = ba_fos_tls_get(1);
    if (!t) {
        ba_fos_set_error2("stdout_cap_begin: ", "thread state unavailable");
        return 1;
    }
    if (t->stdout_active) {
        ba_fos_set_error2("stdout_cap_begin: ", "stdout capture already active");
        return 1;
    }
    ba_fos_stdout_cap_lock();
    (void)fflush(NULL);
#if defined(_WIN32)
    HANDLE old_handle = GetStdHandle(STD_OUTPUT_HANDLE);
    int saved = _dup(1);
    if (saved < 0) {
        ba_fos_stdout_cap_unlock();
        ba_fos_set_error2("stdout_cap_begin: ", "dup of stdout failed");
        return 1;
    }
    int tmp = ba_fos_stdout_cap_tmp_fd();
    if (tmp < 0) {
        (void)_close(saved);
        ba_fos_stdout_cap_unlock();
        ba_fos_set_error2("stdout_cap_begin: ", "temporary capture file failed");
        return 1;
    }
    if (_dup2(tmp, 1) < 0) {
        (void)_close(tmp);
        (void)_close(saved);
        ba_fos_stdout_cap_unlock();
        ba_fos_set_error2("stdout_cap_begin: ", "redirecting stdout failed");
        return 1;
    }
    HANDLE hnew = (HANDLE)_get_osfhandle(1);
    if (hnew != NULL && hnew != INVALID_HANDLE_VALUE) {
        (void)SetStdHandle(STD_OUTPUT_HANDLE, hnew);
    }
    t->stdout_saved_handle = old_handle;
#else
    int saved = dup(1);
    if (saved < 0) {
        ba_fos_stdout_cap_unlock();
        ba_fos_set_error2("stdout_cap_begin: ", "dup of stdout failed");
        return 1;
    }
    int tmp = ba_fos_stdout_cap_tmp_fd();
    if (tmp < 0) {
        (void)close(saved);
        ba_fos_stdout_cap_unlock();
        ba_fos_set_error2("stdout_cap_begin: ", "temporary capture file failed");
        return 1;
    }
    if (dup2(tmp, 1) < 0) {
        (void)close(tmp);
        (void)close(saved);
        ba_fos_stdout_cap_unlock();
        ba_fos_set_error2("stdout_cap_begin: ", "redirecting stdout failed");
        return 1;
    }
#endif
    t->stdout_saved_fd = saved;
    t->stdout_tmp_fd = tmp;
    t->stdout_active = 1;
    t->stdout_len = 0u;
    return 0;
}

int32_t ba_fos_stdout_cap_end(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t || !t->stdout_active) {
        ba_fos_set_error2("stdout_cap_end: ", "stdout capture is not active");
        return 1;
    }
    int failed = 0;
    (void)fflush(NULL);
    int saved = t->stdout_saved_fd;
    int tmp = t->stdout_tmp_fd;
#if defined(_WIN32)
    if (_dup2(saved, 1) < 0) failed = 1;
    (void)SetStdHandle(STD_OUTPUT_HANDLE, t->stdout_saved_handle);
    (void)_close(saved);
#else
    if (dup2(saved, 1) < 0) failed = 1;
    (void)close(saved);
#endif
    (void)fflush(NULL);
    if (!failed) {
#if defined(_WIN32)
        if (_lseek(tmp, 0, SEEK_SET) < 0) failed = 1;
#else
        if (lseek(tmp, 0, SEEK_SET) < 0) failed = 1;
#endif
    }
    if (!failed) {
        uint8_t chunk[4096];
        for (;;) {
#if defined(_WIN32)
            int n = _read(tmp, chunk, (unsigned int)sizeof(chunk));
#else
            ssize_t n = read(tmp, chunk, sizeof(chunk));
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n < 0) {
                failed = 1;
                break;
            }
            if (n == 0) break;
            if (!ba_fos_stdout_buf_append(t, chunk, (size_t)n)) {
                failed = 1;
                break;
            }
        }
    }
#if defined(_WIN32)
    (void)_close(tmp);
#else
    (void)close(tmp);
#endif
    t->stdout_active = 0;
    t->stdout_saved_fd = -1;
    t->stdout_tmp_fd = -1;
    ba_fos_stdout_cap_unlock();
    if (failed) {
        ba_fos_set_error2("stdout_cap_end: ", "stdout capture restore/read failed");
        return 1;
    }
    return 0;
}

uint64_t ba_fos_stdout_cap_len(void) {
    BaFosTls *t = ba_fos_tls_get(0);
    return t ? (uint64_t)t->stdout_len : 0u;
}

uint64_t ba_fos_stdout_cap_copy(uint8_t *dst, size_t cap) {
    BaFosTls *t = ba_fos_tls_get(0);
    if (!t || t->stdout_len == 0u) return 0u;
    size_t n = t->stdout_len;
    if (n > cap) n = cap;
    if (n > 0u && dst) memcpy(dst, t->stdout_buf, n);
    return (uint64_t)n;
}
