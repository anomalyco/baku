/* SPDX-License-Identifier: MIT */
/*
 * Portable C11 host runtime glue for pure-Blood ba_host.
 * Linux/macOS POSIX plus Win32 UTF-8 support. All exported symbols are
 * prefixed ba_hos_. No business logic, no arbitrary caps, no arbitrary
 * timeouts. Thread-local buffers grow without bound.
 */

#if defined(_WIN32)
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <afunix.h>
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <intrin.h>
#else
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#if !defined(__linux__) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach-o/dyld.h>
#endif
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BA_HOS_SLOT_COUNT 64u
#define BA_HOS_ATOMIC_COUNT 32u
#define BA_HOS_TLS_SLOT_COUNT 32u

#define BA_HOS_ATOMIC_ENGINE_READY 0u
#define BA_HOS_ATOMIC_LAST_WORK_NS 1u
#define BA_HOS_ATOMIC_JOB_CB 2u
#define BA_HOS_ATOMIC_RENDER_CB 3u
#define BA_HOS_ATOMIC_HOOK_CTX 4u
#define BA_HOS_ATOMIC_ACTIVE_CANCEL_PTR 5u
#define BA_HOS_ATOMIC_ACTIVE_PROGRESS_CB 6u
#define BA_HOS_ATOMIC_ACTIVE_PROGRESS_CTX 7u
#define BA_HOS_ATOMIC_STOP_ALL_SEQ 8u
#define BA_HOS_ATOMIC_RENDER_CANCEL_SEQ 9u

#define BA_HOS_TLS_CANCEL_PTR 0u
#define BA_HOS_TLS_PROGRESS_CB 1u
#define BA_HOS_TLS_PROGRESS_CTX 2u
#define BA_HOS_TLS_PROGRESS_SEQ 3u

#if defined(_WIN32)

typedef SRWLOCK ba_hos_mutex;

static void ba_hos_mutex_init(ba_hos_mutex *m) { InitializeSRWLock(m); }
static void ba_hos_mutex_lock(ba_hos_mutex *m) { AcquireSRWLockExclusive(m); }
static void ba_hos_mutex_unlock(ba_hos_mutex *m) { ReleaseSRWLockExclusive(m); }

typedef volatile LONG64 ba_hos_atomic;

static uint64_t ba_hos_atomic_load(ba_hos_atomic *a) {
    return (uint64_t)InterlockedCompareExchange64(a, 0, 0);
}
static uint64_t ba_hos_atomic_swap(ba_hos_atomic *a, uint64_t v) {
    return (uint64_t)InterlockedExchange64(a, (LONG64)v);
}

#else

typedef pthread_mutex_t ba_hos_mutex;

static void ba_hos_mutex_init(ba_hos_mutex *m) { (void)pthread_mutex_init(m, NULL); }
static void ba_hos_mutex_lock(ba_hos_mutex *m) { (void)pthread_mutex_lock(m); }
static void ba_hos_mutex_unlock(ba_hos_mutex *m) { (void)pthread_mutex_unlock(m); }

typedef _Atomic uint64_t ba_hos_atomic;

static uint64_t ba_hos_atomic_load(ba_hos_atomic *a) {
    return atomic_load_explicit(a, memory_order_acquire);
}
static uint64_t ba_hos_atomic_swap(ba_hos_atomic *a, uint64_t v) {
    return atomic_exchange_explicit(a, v, memory_order_acq_rel);
}

#endif

/* ---- Growable byte buffers ---- */

typedef struct ba_hos_buf {
    uint8_t *data;
    size_t len;
    size_t cap;
} ba_hos_buf;

static int ba_hos_buf_reserve(ba_hos_buf *b, size_t need) {
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 64u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) {
            ncap = need;
            break;
        }
        ncap *= 2u;
    }
    if (ncap < need) return -1;
    uint8_t *nb = (uint8_t *)realloc(b->data, ncap);
    if (!nb) return -1;
    b->data = nb;
    b->cap = ncap;
    return 0;
}

static int ba_hos_buf_append(ba_hos_buf *b, const void *src, size_t n) {
    if (n == 0u) return 0;
    if (!src) return -1;
    if (n > SIZE_MAX - b->len) return -1;
    size_t need = b->len + n;
    if (ba_hos_buf_reserve(b, need) != 0) return -1;
    memcpy(b->data + b->len, src, n);
    b->len = need;
    return 0;
}

static int ba_hos_buf_set(ba_hos_buf *b, const void *src, size_t n) {
    if (n == 0u) {
        b->len = 0u;
        return 0;
    }
    if (!src) return -1;
    if (ba_hos_buf_reserve(b, n) != 0) return -1;
    memcpy(b->data, src, n);
    b->len = n;
    return 0;
}

static int ba_hos_buf_put_cstr(ba_hos_buf *b, const char *s) {
    if (!s) return 0;
    return ba_hos_buf_append(b, s, strlen(s));
}

static uint64_t ba_hos_buf_copy_out(const ba_hos_buf *b, uint8_t *dst, size_t cap) {
    if (!b || b->len == 0u) return 0u;
    size_t n = b->len;
    if (n > cap) n = cap;
    if (n > 0u && dst) memcpy(dst, b->data, n);
    return (uint64_t)n;
}

/* ---- Per-thread state ---- */

typedef struct ba_hos_cb_frame {
    const uint8_t *in_ptr;
    size_t in_len;
    ba_hos_buf out;
    int out_set;
    struct ba_hos_cb_frame *prev;
} ba_hos_cb_frame;

typedef struct ba_hos_capture {
    int active;
    int saved_fd;
#if defined(_WIN32)
    int tmp_fd;
#else
    FILE *tmp_file;
#endif
} ba_hos_capture;

typedef struct ba_hos_tls {
    ba_hos_buf out;
    ba_hos_buf err;
    ba_hos_buf cb_out;
    int dlerr_pending;
    uint64_t slots[BA_HOS_TLS_SLOT_COUNT];
    ba_hos_cb_frame *cb_top;
    ba_hos_capture capture;
} ba_hos_tls;

static void ba_hos_capture_abandon(ba_hos_tls *t) {
    if (!t || !t->capture.active) return;
#if defined(_WIN32)
    if (t->capture.saved_fd >= 0) {
        (void)_dup2(t->capture.saved_fd, 1);
        (void)_close(t->capture.saved_fd);
    }
    if (t->capture.tmp_fd >= 0) (void)_close(t->capture.tmp_fd);
#else
    if (t->capture.saved_fd >= 0) {
        (void)dup2(t->capture.saved_fd, 1);
        (void)close(t->capture.saved_fd);
    }
    if (t->capture.tmp_file) (void)fclose(t->capture.tmp_file);
#endif
    t->capture.active = 0;
    t->capture.saved_fd = -1;
#if defined(_WIN32)
    t->capture.tmp_fd = -1;
#else
    t->capture.tmp_file = NULL;
#endif
}

static void ba_hos_tls_destroy(void *raw) {
    ba_hos_tls *t = (ba_hos_tls *)raw;
    if (!t) return;
    ba_hos_capture_abandon(t);
    free(t->out.data);
    free(t->err.data);
    free(t->cb_out.data);
    free(t);
}

#if defined(_WIN32)
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_tls_key = FLS_OUT_OF_INDEXES;
#else
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tls_key;
static int g_tls_ok = 0;

static void ba_hos_tls_init_cb(void) {
    if (pthread_key_create(&g_tls_key, ba_hos_tls_destroy) == 0) g_tls_ok = 1;
}

static ba_hos_tls *ba_hos_tls_state(int create) {
    (void)pthread_once(&g_tls_once, ba_hos_tls_init_cb);
    if (!g_tls_ok) return NULL;
    ba_hos_tls *t = (ba_hos_tls *)pthread_getspecific(g_tls_key);
    if (!t && create) {
        t = (ba_hos_tls *)calloc(1u, sizeof(ba_hos_tls));
        if (!t) return NULL;
        t->capture.saved_fd = -1;
        if (pthread_setspecific(g_tls_key, t) != 0) {
            free(t);
            return NULL;
        }
    }
    return t;
}
#endif

static int ba_hos_err_set(ba_hos_tls *t, const char *msg) {
    t->dlerr_pending = 0;
    if (!msg) msg = "";
    if (ba_hos_buf_set(&t->err, msg, strlen(msg)) != 0) {
        t->err.len = 0u;
        return -1;
    }
    return 0;
}

#if defined(_WIN32)
static int ba_hos_err_set2(ba_hos_tls *t, const char *a, const char *b) {
    t->dlerr_pending = 0;
    t->err.len = 0u;
    if (ba_hos_buf_put_cstr(&t->err, a) != 0) return -1;
    if (ba_hos_buf_put_cstr(&t->err, b) != 0) return -1;
    return 0;
}
#endif

static int ba_hos_err_errno(ba_hos_tls *t, const char *prefix, int e) {
    const char *es = strerror(e);
    if (!es) es = "unknown error";
    t->err.len = 0u;
    t->dlerr_pending = 0;
    if (prefix && prefix[0] != '\0') {
        if (ba_hos_buf_put_cstr(&t->err, prefix) != 0) return -1;
        if (ba_hos_buf_put_cstr(&t->err, ": ") != 0) return -1;
    }
    if (ba_hos_buf_put_cstr(&t->err, es) != 0) return -1;
    return 0;
}

#if defined(_WIN32)
static VOID WINAPI ba_hos_tls_fls_destroy(PVOID raw) {
    ba_hos_tls_destroy(raw);
}

static BOOL CALLBACK ba_hos_tls_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    g_tls_key = FlsAlloc(ba_hos_tls_fls_destroy);
    return TRUE;
}

static ba_hos_tls *ba_hos_tls_state(int create) {
    if (!InitOnceExecuteOnce(&g_tls_once, ba_hos_tls_init_cb, NULL, NULL)) return NULL;
    if (g_tls_key == FLS_OUT_OF_INDEXES) return NULL;
    ba_hos_tls *t = (ba_hos_tls *)FlsGetValue(g_tls_key);
    if (!t && create) {
        t = (ba_hos_tls *)calloc(1u, sizeof(ba_hos_tls));
        if (!t) return NULL;
        t->capture.saved_fd = -1;
        t->capture.tmp_fd = -1;
        if (!FlsSetValue(g_tls_key, t)) {
            free(t);
            return NULL;
        }
    }
    return t;
}
#endif

/* ---- Mutex-protected 64 global pointer slots ---- */

static ba_hos_mutex g_slot_mtx[BA_HOS_SLOT_COUNT];
static uint64_t g_slot_ptr[BA_HOS_SLOT_COUNT];

#if defined(_MSC_VER)
#define BA_HOS_THREAD_LOCAL __declspec(thread)
#else
#define BA_HOS_THREAD_LOCAL _Thread_local
#endif

/* Per-thread bitmask of slots whose mutex this thread holds between
 * ba_hos_slot_take_locked and ba_hos_slot_set_unlock_held/abandon_held. */
static BA_HOS_THREAD_LOCAL uint64_t g_slot_held_mask = 0u;

#if defined(_WIN32)
static INIT_ONCE g_slots_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK ba_hos_slots_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    for (size_t i = 0u; i < BA_HOS_SLOT_COUNT; ++i) {
        ba_hos_mutex_init(&g_slot_mtx[i]);
        g_slot_ptr[i] = 0u;
    }
    return TRUE;
}

static void ba_hos_slots_init(void) {
    (void)InitOnceExecuteOnce(&g_slots_once, ba_hos_slots_init_cb, NULL, NULL);
}
#else
static pthread_once_t g_slots_once = PTHREAD_ONCE_INIT;

static void ba_hos_slots_init_cb(void) {
    for (size_t i = 0u; i < BA_HOS_SLOT_COUNT; ++i) {
        ba_hos_mutex_init(&g_slot_mtx[i]);
        g_slot_ptr[i] = 0u;
    }
}

static void ba_hos_slots_init(void) {
    (void)pthread_once(&g_slots_once, ba_hos_slots_init_cb);
}
#endif

uint64_t ba_hos_slot_lock_get(uint32_t idx) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    ba_hos_slots_init();
    ba_hos_mutex_lock(&g_slot_mtx[idx]);
    return g_slot_ptr[idx];
}

uint64_t ba_hos_slot_set_unlock(uint32_t idx, uint64_t ptr) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    uint64_t prev = g_slot_ptr[idx];
    g_slot_ptr[idx] = ptr;
    ba_hos_mutex_unlock(&g_slot_mtx[idx]);
    return prev;
}

uint64_t ba_hos_slot_get_atomic(uint32_t idx) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    ba_hos_slots_init();
    ba_hos_mutex_lock(&g_slot_mtx[idx]);
    uint64_t v = g_slot_ptr[idx];
    ba_hos_mutex_unlock(&g_slot_mtx[idx]);
    return v;
}

uint64_t ba_hos_slot_set_atomic(uint32_t idx, uint64_t ptr) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    ba_hos_slots_init();
    ba_hos_mutex_lock(&g_slot_mtx[idx]);
    uint64_t prev = g_slot_ptr[idx];
    g_slot_ptr[idx] = ptr;
    ba_hos_mutex_unlock(&g_slot_mtx[idx]);
    return prev;
}

/* Transactional slot access: take_locked clears the slot while keeping the
 * slot mutex held until set_unlock_held/abandon_held, so concurrent
 * take/put pairs cannot lose updates or duplicate box allocation. */
uint64_t ba_hos_slot_take_locked(uint32_t idx) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    ba_hos_slots_init();
    ba_hos_mutex_lock(&g_slot_mtx[idx]);
    uint64_t cur = g_slot_ptr[idx];
    g_slot_ptr[idx] = 0u;
    g_slot_held_mask |= ((uint64_t)1u << idx);
    return cur;
}

uint64_t ba_hos_slot_set_unlock_held(uint32_t idx, uint64_t ptr) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    uint64_t bit = (uint64_t)1u << idx;
    if ((g_slot_held_mask & bit) == 0u) return 0u;
    uint64_t prev = g_slot_ptr[idx];
    g_slot_ptr[idx] = ptr;
    g_slot_held_mask &= ~bit;
    ba_hos_mutex_unlock(&g_slot_mtx[idx]);
    return prev;
}

uint64_t ba_hos_slot_abandon_held(uint32_t idx) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    uint64_t bit = (uint64_t)1u << idx;
    if ((g_slot_held_mask & bit) == 0u) return 0u;
    uint64_t prev = g_slot_ptr[idx];
    g_slot_held_mask &= ~bit;
    ba_hos_mutex_unlock(&g_slot_mtx[idx]);
    return prev;
}

uint32_t ba_hos_slot_is_held(uint32_t idx) {
    if (idx >= BA_HOS_SLOT_COUNT) return 0u;
    return ((g_slot_held_mask & ((uint64_t)1u << idx)) != 0u) ? 1u : 0u;
}

/* ---- 32 atomic u64 slots + 32 TLS u64 slots ---- */

static ba_hos_atomic g_atomics[BA_HOS_ATOMIC_COUNT];

uint64_t ba_hos_atomic_get(uint32_t id) {
    if (id >= BA_HOS_ATOMIC_COUNT) return 0u;
    return ba_hos_atomic_load(&g_atomics[id]);
}

uint64_t ba_hos_atomic_set(uint32_t id, uint64_t v) {
    if (id >= BA_HOS_ATOMIC_COUNT) return 0u;
    return ba_hos_atomic_swap(&g_atomics[id], v);
}

uint64_t ba_hos_tls_get(uint32_t id) {
    if (id >= BA_HOS_TLS_SLOT_COUNT) return 0u;
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (!t) return 0u;
    return t->slots[id];
}

uint64_t ba_hos_tls_set(uint32_t id, uint64_t v) {
    if (id >= BA_HOS_TLS_SLOT_COUNT) return 0u;
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return 0u;
    uint64_t prev = t->slots[id];
    t->slots[id] = v;
    return prev;
}

uint32_t ba_hos_read_cancel_u8(uint64_t ptr) {
    if (ptr == 0u) return 0u;
#if defined(_WIN32)
    volatile char *p = (volatile char *)(uintptr_t)ptr;
    return (uint32_t)(uint8_t)_InterlockedCompareExchange8(p, 0, 0);
#else
    const _Atomic uint8_t *p = (const _Atomic uint8_t *)(const void *)(uintptr_t)ptr;
    return (uint32_t)atomic_load_explicit(p, memory_order_acquire);
#endif
}

/* ---- TLS output/error buffer accessors ---- */

uint64_t ba_hos_err_len(void) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    return t ? (uint64_t)t->err.len : 0u;
}

uint64_t ba_hos_err_copy(uint8_t *dst, size_t cap) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    return t ? ba_hos_buf_copy_out(&t->err, dst, cap) : 0u;
}

void ba_hos_err_clear(void) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (t) {
        t->err.len = 0u;
        t->dlerr_pending = 0;
    }
}

uint64_t ba_hos_out_len(void) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    return t ? (uint64_t)t->out.len : 0u;
}

uint64_t ba_hos_out_copy(uint8_t *dst, size_t cap) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    return t ? ba_hos_buf_copy_out(&t->out, dst, cap) : 0u;
}

void ba_hos_out_clear(void) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (t) t->out.len = 0u;
}

/* ---- Callback trampolines ---- */

typedef void (*ba_hos_write_out_fn)(uint64_t write_ctx, const uint8_t *ptr, size_t len);
typedef int32_t (*ba_hos_hook_fn)(uint64_t ctx, uint32_t op);
typedef void (*ba_hos_progress_fn)(uint64_t ctx);
typedef int32_t (*ba_hos_hook_tramp_fn)(uint64_t ctx, uint32_t op, const uint8_t *in_ptr, size_t in_len, ba_hos_write_out_fn write_out, uint64_t write_ctx);
typedef void (*ba_hos_progress_tramp_fn)(uint64_t ctx, const uint8_t *ptr, size_t len);

void ba_hos_set_progress_cb(uint64_t fn_addr) {
    (void)ba_hos_atomic_set(BA_HOS_ATOMIC_ACTIVE_PROGRESS_CB, fn_addr);
}

void ba_hos_set_job_cb(uint64_t fn_addr) {
    (void)ba_hos_atomic_set(BA_HOS_ATOMIC_JOB_CB, fn_addr);
}

void ba_hos_set_render_cb(uint64_t fn_addr) {
    (void)ba_hos_atomic_set(BA_HOS_ATOMIC_RENDER_CB, fn_addr);
}

static int32_t ba_hos_hook_tramp_invoke(
    uint32_t atomic_id,
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_hos_write_out_fn write_out,
    uint64_t write_ctx
) {
    uint64_t addr = ba_hos_atomic_get(atomic_id);
    if (addr == 0u) return -1;
    ba_hos_hook_fn fn = NULL;
    uintptr_t raw = (uintptr_t)addr;
    memcpy(&fn, &raw, sizeof(fn));
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    ba_hos_cb_frame frame;
    memset(&frame, 0, sizeof(frame));
    frame.in_ptr = in_ptr;
    frame.in_len = in_len;
    frame.prev = t->cb_top;
    t->cb_top = &frame;
    int32_t rc = fn(ctx, op);
    t->cb_top = frame.prev;
    if (write_out != NULL && frame.out_set) {
        static const uint8_t empty = 0u;
        const uint8_t *p = frame.out.len > 0u ? frame.out.data : &empty;
        write_out(write_ctx, p, frame.out.len);
    }
    if (frame.out_set) {
        (void)ba_hos_buf_set(&t->cb_out, frame.out.data, frame.out.len);
    } else {
        t->cb_out.len = 0u;
    }
    free(frame.out.data);
    return rc;
}

static int32_t ba_hos_job_tramp(
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_hos_write_out_fn write_out,
    uint64_t write_ctx
) {
    return ba_hos_hook_tramp_invoke(BA_HOS_ATOMIC_JOB_CB, ctx, op, in_ptr, in_len, write_out, write_ctx);
}

static int32_t ba_hos_render_tramp(
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_hos_write_out_fn write_out,
    uint64_t write_ctx
) {
    return ba_hos_hook_tramp_invoke(BA_HOS_ATOMIC_RENDER_CB, ctx, op, in_ptr, in_len, write_out, write_ctx);
}

static void ba_hos_progress_tramp(uint64_t ctx, const uint8_t *ptr, size_t len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return;
    uint64_t addr = t->slots[BA_HOS_TLS_PROGRESS_CB];
    if (addr == 0u) addr = ba_hos_atomic_get(BA_HOS_ATOMIC_ACTIVE_PROGRESS_CB);
    if (addr == 0u) return;
    ba_hos_progress_fn fn = NULL;
    uintptr_t raw = (uintptr_t)addr;
    memcpy(&fn, &raw, sizeof(fn));
    uint64_t call_ctx = ctx;
    if (call_ctx == 0u) call_ctx = t->slots[BA_HOS_TLS_PROGRESS_CTX];
    t->slots[BA_HOS_TLS_PROGRESS_SEQ] = t->slots[BA_HOS_TLS_PROGRESS_SEQ] + 1u;
    ba_hos_cb_frame frame;
    memset(&frame, 0, sizeof(frame));
    frame.in_ptr = ptr;
    frame.in_len = len;
    frame.prev = t->cb_top;
    t->cb_top = &frame;
    fn(call_ctx);
    t->cb_top = frame.prev;
    free(frame.out.data);
}

uint64_t ba_hos_progress_tramp_addr(void) {
    ba_hos_progress_tramp_fn fn = ba_hos_progress_tramp;
    uintptr_t raw = 0u;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

uint64_t ba_hos_job_tramp_addr(void) {
    ba_hos_hook_tramp_fn fn = ba_hos_job_tramp;
    uintptr_t raw = 0u;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

uint64_t ba_hos_render_tramp_addr(void) {
    ba_hos_hook_tramp_fn fn = ba_hos_render_tramp;
    uintptr_t raw = 0u;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

uint64_t ba_hos_cb_in_len(void) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (!t || !t->cb_top) return 0u;
    return (uint64_t)t->cb_top->in_len;
}

uint64_t ba_hos_cb_in_copy(uint8_t *dst, size_t cap) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (!t || !t->cb_top || !t->cb_top->in_ptr || t->cb_top->in_len == 0u) return 0u;
    size_t n = t->cb_top->in_len;
    if (n > cap) n = cap;
    if (n > 0u && dst) memcpy(dst, t->cb_top->in_ptr, n);
    return (uint64_t)n;
}

int32_t ba_hos_cb_set_out(const uint8_t *ptr, size_t len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (len > 0u && !ptr) return -1;
    ba_hos_buf *target = t->cb_top ? &t->cb_top->out : &t->cb_out;
    if (ba_hos_buf_set(target, ptr, len) != 0) return -1;
    if (t->cb_top) t->cb_top->out_set = 1;
    return 0;
}

uint64_t ba_hos_cb_out_len(void) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (!t) return 0u;
    if (t->cb_top) return t->cb_top->out_set ? (uint64_t)t->cb_top->out.len : 0u;
    return (uint64_t)t->cb_out.len;
}

uint64_t ba_hos_cb_out_copy(uint8_t *dst, size_t cap) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (!t) return 0u;
    if (t->cb_top) {
        if (!t->cb_top->out_set) return 0u;
        return ba_hos_buf_copy_out(&t->cb_top->out, dst, cap);
    }
    return ba_hos_buf_copy_out(&t->cb_out, dst, cap);
}

static void ba_hos_write_out_collect(uint64_t write_ctx, const uint8_t *ptr, size_t len) {
    if (write_ctx == 0u || len == 0u || !ptr) return;
    ba_hos_buf *dst = (ba_hos_buf *)(uintptr_t)write_ctx;
    (void)ba_hos_buf_append(dst, ptr, len);
}

int32_t ba_hos_call_hook(uint64_t fn_addr, uint64_t ctx, uint32_t op, const uint8_t *in_ptr, size_t in_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    t->cb_out.len = 0u;
    if (fn_addr == 0u) return -1;
    ba_hos_hook_tramp_fn fn = NULL;
    uintptr_t raw = (uintptr_t)fn_addr;
    memcpy(&fn, &raw, sizeof(fn));
    ba_hos_buf local = { NULL, 0u, 0u };
    static const uint8_t empty_byte = 0u;
    const uint8_t *p = (in_len > 0u && in_ptr) ? in_ptr : &empty_byte;
    int32_t rc = fn(ctx, op, p, in_len, ba_hos_write_out_collect, (uint64_t)(uintptr_t)&local);
    (void)ba_hos_buf_set(&t->cb_out, local.data, local.len);
    free(local.data);
    return rc;
}

void ba_hos_call_progress(uint64_t fn_addr, uint64_t ctx, const uint8_t *ptr, size_t len) {
    if (fn_addr == 0u) return;
    ba_hos_progress_tramp_fn fn = NULL;
    uintptr_t raw = (uintptr_t)fn_addr;
    memcpy(&fn, &raw, sizeof(fn));
    static const uint8_t empty_byte = 0u;
    const uint8_t *p = (len > 0u && ptr) ? ptr : &empty_byte;
    fn(ctx, p, len);
}

/* ---- Shared string / BSL helpers ---- */

static char *ba_hos_dup_bytes(const uint8_t *src, size_t n, int reject_nul) {
    if (reject_nul && n > 0u && src && memchr(src, 0, n) != NULL) return NULL;
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    if (n > 0u && src) memcpy(out, src, n);
    out[n] = '\0';
    return out;
}

static uint32_t ba_hos_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void ba_hos_put_u64_le(uint8_t *p, uint64_t v) {
    for (size_t i = 0u; i < 8u; ++i) p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
}

typedef struct ba_hos_strv {
    char **v;
    size_t n;
} ba_hos_strv;

static void ba_hos_strv_free(ba_hos_strv *s) {
    if (!s) return;
    for (size_t i = 0u; i < s->n; ++i) free(s->v[i]);
    free(s->v);
    s->v = NULL;
    s->n = 0u;
}

static int ba_hos_parse_bsl(const uint8_t *data, size_t len, ba_hos_strv *out, ba_hos_tls *t) {
    out->v = NULL;
    out->n = 0u;
    if (len == 0u) return 0;
    if (!data || len < 4u) {
        (void)ba_hos_err_set(t, "truncated BSL1 header");
        return -1;
    }
    uint32_t count = ba_hos_get_u32_le(data);
    size_t max_items = (len - 4u) / 4u;
    if ((uint64_t)count > (uint64_t)max_items) {
        (void)ba_hos_err_set(t, "truncated BSL1 item count");
        return -1;
    }
    if (count == 0u) return 0;
    if ((size_t)count > SIZE_MAX / sizeof(char *)) {
        (void)ba_hos_err_set(t, "BSL1 item count overflow");
        return -1;
    }
    char **items = (char **)calloc((size_t)count, sizeof(char *));
    if (!items) {
        (void)ba_hos_err_set(t, "out of memory decoding BSL1");
        return -1;
    }
    out->v = items;
    size_t pos = 4u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (pos + 4u > len || pos + 4u < pos) {
            (void)ba_hos_err_set(t, "truncated BSL1 item header");
            ba_hos_strv_free(out);
            return -1;
        }
        uint32_t n = ba_hos_get_u32_le(data + pos);
        pos += 4u;
        if ((size_t)n > len - pos) {
            (void)ba_hos_err_set(t, "truncated BSL1 item payload");
            ba_hos_strv_free(out);
            return -1;
        }
        if (n > 0u && memchr(data + pos, 0, (size_t)n) != NULL) {
            (void)ba_hos_err_set(t, "BSL1 item contains NUL byte");
            ba_hos_strv_free(out);
            return -1;
        }
        char *s = ba_hos_dup_bytes(data + pos, (size_t)n, 0);
        if (!s) {
            (void)ba_hos_err_set(t, "out of memory decoding BSL1");
            ba_hos_strv_free(out);
            return -1;
        }
        items[i] = s;
        out->n = (size_t)i + 1u;
        pos += (size_t)n;
    }
    return 0;
}

#if !defined(_WIN32)
static int ba_hos_env_override_key(const ba_hos_strv *kv, const char *key, size_t key_len) {
    for (size_t i = 0u; i + 1u < kv->n; i += 2u) {
        const char *k = kv->v[i];
        if (strlen(k) == key_len && memcmp(k, key, key_len) == 0) return 1;
    }
    return 0;
}
#endif

/* ---- Platform utility helpers ---- */

#if defined(_WIN32)

static wchar_t *ba_hos_utf8_to_wide(const uint8_t *s, size_t n, ba_hos_tls *t, const char *what) {
    if (n > 0u && s && memchr(s, 0, n) != NULL) {
        if (t) (void)ba_hos_err_set2(t, what, ": contains NUL byte");
        return NULL;
    }
    if (n > (size_t)INT_MAX) {
        if (t) (void)ba_hos_err_set2(t, what, ": path too long");
        return NULL;
    }
    char *tmp = ba_hos_dup_bytes(s, n, 0);
    if (!tmp) {
        if (t) (void)ba_hos_err_set2(t, what, ": out of memory");
        return NULL;
    }
    int need = 0;
    if (n > 0u) {
        need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, tmp, (int)n, NULL, 0);
    }
    if (n > 0u && need <= 0) {
        if (t) (void)ba_hos_err_set2(t, what, ": invalid UTF-8");
        free(tmp);
        return NULL;
    }
    size_t wl = (size_t)need + 1u;
    if (wl > SIZE_MAX / sizeof(wchar_t)) {
        free(tmp);
        if (t) (void)ba_hos_err_set2(t, what, ": path too long");
        return NULL;
    }
    wchar_t *w = (wchar_t *)malloc(wl * sizeof(wchar_t));
    if (!w) {
        if (t) (void)ba_hos_err_set2(t, what, ": out of memory");
        free(tmp);
        return NULL;
    }
    if (n > 0u) {
        int got = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, tmp, (int)n, w, need);
        if (got <= 0) {
            if (t) (void)ba_hos_err_set2(t, what, ": invalid UTF-8");
            free(w);
            free(tmp);
            return NULL;
        }
        w[got] = L'\0';
    } else {
        w[0] = L'\0';
    }
    free(tmp);
    return w;
}

static char *ba_hos_wide_to_utf8_alloc(const wchar_t *w, ba_hos_tls *t) {
    if (!w) return NULL;
    int need = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (need <= 0) {
        if (t) (void)ba_hos_err_set(t, "UTF-16 to UTF-8 conversion failed");
        return NULL;
    }
    char *out = (char *)malloc((size_t)need);
    if (!out) {
        if (t) (void)ba_hos_err_set(t, "out of memory");
        return NULL;
    }
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, out, need, NULL, NULL) <= 0) {
        free(out);
        return NULL;
    }
    return out;
}

static uint64_t ba_hos_wide_to_utf8_result(const wchar_t *w, uint8_t *dst, size_t cap, ba_hos_tls *t) {
    if (!w) return 0u;
    size_t n = wcslen(w);
    if (n > (size_t)INT_MAX) {
        if (t) (void)ba_hos_err_set(t, "path too long for UTF-8 conversion");
        return 0u;
    }
    int need = WideCharToMultiByte(CP_UTF8, 0, w, (int)n, NULL, 0, NULL, NULL);
    if (need < 0) {
        if (t) (void)ba_hos_err_set(t, "UTF-16 to UTF-8 conversion failed");
        return 0u;
    }
    size_t out_n = (size_t)need;
    if (dst && cap >= out_n && out_n > 0u) {
        if (WideCharToMultiByte(CP_UTF8, 0, w, (int)n, (char *)dst, need, NULL, NULL) <= 0) {
            if (t) (void)ba_hos_err_set(t, "UTF-16 to UTF-8 conversion failed");
            return 0u;
        }
    }
    return (uint64_t)out_n;
}

static int ba_hos_err_windows(ba_hos_tls *t, const char *prefix, DWORD code) {
    LPWSTR wbuf = NULL;
    DWORD n = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL, code, 0, (LPWSTR)(void *)&wbuf, 0, NULL);
    t->err.len = 0u;
    t->dlerr_pending = 0;
    if (prefix && prefix[0] != '\0') {
        if (ba_hos_buf_put_cstr(&t->err, prefix) != 0) return -1;
        if (ba_hos_buf_put_cstr(&t->err, ": ") != 0) return -1;
    }
    if (n > 0u && wbuf) {
        while (n > 0u && (wbuf[n - 1u] == L'\r' || wbuf[n - 1u] == L'\n' || wbuf[n - 1u] == L' ')) {
            wbuf[n - 1u] = L'\0';
            n--;
        }
        char *u = ba_hos_wide_to_utf8_alloc(wbuf, t);
        if (u) {
            (void)ba_hos_buf_put_cstr(&t->err, u);
            free(u);
        }
    } else {
        (void)ba_hos_buf_put_cstr(&t->err, "windows error");
    }
    if (wbuf) LocalFree((HLOCAL)wbuf);
    return 0;
}

static int ba_hos_mkdir_p_wide(const wchar_t *wpath, ba_hos_tls *t) {
    size_t n = wcslen(wpath);
    if (n == 0u) return 0;
    wchar_t *tmp = (wchar_t *)malloc((n + 1u) * sizeof(wchar_t));
    if (!tmp) {
        (void)ba_hos_err_set(t, "mkdir: out of memory");
        return -1;
    }
    memcpy(tmp, wpath, (n + 1u) * sizeof(wchar_t));
    for (size_t i = 1u; i < n; ++i) {
        if (tmp[i] == L'\\' || tmp[i] == L'/') {
            if (i == 2u && tmp[1] == L':') continue;
            wchar_t save = tmp[i];
            tmp[i] = L'\0';
            if (!CreateDirectoryW(tmp, NULL)) {
                DWORD e = GetLastError();
                if (e != ERROR_ALREADY_EXISTS) {
                    (void)ba_hos_err_windows(t, "mkdir", e);
                    free(tmp);
                    return -1;
                }
            }
            tmp[i] = save;
        }
    }
    if (!CreateDirectoryW(tmp, NULL)) {
        DWORD e = GetLastError();
        if (e != ERROR_ALREADY_EXISTS) {
            (void)ba_hos_err_windows(t, "mkdir", e);
            free(tmp);
            return -1;
        }
    }
    free(tmp);
    return 0;
}

static int ba_hos_mkdir_p(const uint8_t *path, size_t len, unsigned int mode) {
    (void)mode;
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (!path || len == 0u) return 0;
    wchar_t *w = ba_hos_utf8_to_wide(path, len, t, "mkdir");
    if (!w) return -1;
    int rc = ba_hos_mkdir_p_wide(w, t);
    free(w);
    return rc;
}

#else

static char **ba_hos_environ(void) {
#if defined(__APPLE__)
    char ***ep = _NSGetEnviron();
    return ep ? *ep : NULL;
#else
    extern char **environ;
    return environ;
#endif
}

static int ba_hos_mkdir_p(const uint8_t *path, size_t len, unsigned int mode) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (!path || len == 0u) return 0;
    if (memchr(path, 0, len) != NULL) {
        (void)ba_hos_err_set(t, "mkdir: path contains NUL byte");
        return -1;
    }
    char *p = ba_hos_dup_bytes(path, len, 0);
    if (!p) {
        (void)ba_hos_err_set(t, "mkdir: out of memory");
        return -1;
    }
    for (size_t i = 1u; i < len; ++i) {
        if (p[i] == '/') {
            p[i] = '\0';
            if (mkdir(p, (mode_t)mode) != 0) {
                int e = errno;
                if (e != EEXIST) {
                    (void)ba_hos_err_errno(t, "mkdir", e);
                    free(p);
                    return -1;
                }
            }
            p[i] = '/';
        }
    }
    int rc = 0;
    if (mkdir(p, (mode_t)mode) != 0) {
        int e = errno;
        if (e != EEXIST) {
            (void)ba_hos_err_errno(t, "mkdir", e);
            rc = -1;
        }
    }
    free(p);
    return rc;
}

static int ba_hos_chmod_mode(const uint8_t *path, size_t len, unsigned int mode) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    char *p = ba_hos_dup_bytes(path, len, 1);
    if (!p) return -1;
    int rc = chmod(p, (mode_t)mode);
    int e = errno;
    free(p);
    if (rc != 0) {
        (void)ba_hos_err_errno(t, "chmod", e);
        return -1;
    }
    return 0;
}

#endif

/* ---- current_exe / current_dir / canonicalize ---- */

uint64_t ba_hos_current_exe(uint8_t *dst, size_t cap) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return 0u;
#if defined(_WIN32)
    DWORD wcap = 260u;
    wchar_t *wbuf = NULL;
    for (;;) {
        if ((size_t)wcap > SIZE_MAX / sizeof(wchar_t)) {
            (void)ba_hos_err_set(t, "current_exe: path size overflow");
            free(wbuf);
            return 0u;
        }
        wchar_t *nb = (wchar_t *)realloc(wbuf, (size_t)wcap * sizeof(wchar_t));
        if (!nb) {
            (void)ba_hos_err_set(t, "current_exe: out of memory");
            free(wbuf);
            return 0u;
        }
        wbuf = nb;
        DWORD n = GetModuleFileNameW(NULL, wbuf, wcap);
        if (n == 0u) {
            DWORD e = GetLastError();
            (void)ba_hos_err_windows(t, "current_exe", e);
            free(wbuf);
            return 0u;
        }
        if (n < wcap) {
            wbuf[n] = L'\0';
            uint64_t r = ba_hos_wide_to_utf8_result(wbuf, dst, cap, t);
            free(wbuf);
            return r;
        }
        if (wcap > (DWORD)(UINT32_MAX / 2u)) {
            (void)ba_hos_err_set(t, "current_exe: path too long");
            free(wbuf);
            return 0u;
        }
        wcap *= 2u;
    }
#elif defined(__APPLE__)
    uint32_t size = 0u;
    (void)_NSGetExecutablePath(NULL, &size);
    if (size == 0u) {
        (void)ba_hos_err_set(t, "current_exe: unavailable");
        return 0u;
    }
    char *buf = (char *)malloc((size_t)size + 1u);
    if (!buf) {
        (void)ba_hos_err_set(t, "current_exe: out of memory");
        return 0u;
    }
    for (;;) {
        uint32_t got = size;
        if (_NSGetExecutablePath(buf, &got) == 0) {
            buf[size] = '\0';
            break;
        }
        if ((size_t)got + 1u <= (size_t)size) {
            free(buf);
            (void)ba_hos_err_set(t, "current_exe: path size failure");
            return 0u;
        }
        size = got + 1u;
        char *nb = (char *)realloc(buf, (size_t)size + 1u);
        if (!nb) {
            free(buf);
            (void)ba_hos_err_set(t, "current_exe: out of memory");
            return 0u;
        }
        buf = nb;
    }
    char *real = realpath(buf, NULL);
    const char *use = real ? real : buf;
    size_t n = strlen(use);
    if (dst && cap >= n && n > 0u) memcpy(dst, use, n);
    free(real);
    free(buf);
    return (uint64_t)n;
#else
    size_t bcap = 256u;
    char *buf = NULL;
    for (;;) {
        char *nb = (char *)realloc(buf, bcap);
        if (!nb) {
            (void)ba_hos_err_set(t, "current_exe: out of memory");
            free(buf);
            return 0u;
        }
        buf = nb;
        ssize_t n = readlink("/proc/self/exe", buf, bcap);
        if (n < 0) {
            int e = errno;
            (void)ba_hos_err_errno(t, "current_exe", e);
            free(buf);
            return 0u;
        }
        if ((size_t)n < bcap) {
            size_t len = (size_t)n;
            if (dst && cap >= len && len > 0u) memcpy(dst, buf, len);
            free(buf);
            return (uint64_t)len;
        }
        if (bcap > SIZE_MAX / 2u) {
            free(buf);
            (void)ba_hos_err_set(t, "current_exe: path too long");
            return 0u;
        }
        bcap *= 2u;
    }
#endif
}

uint64_t ba_hos_current_dir(uint8_t *dst, size_t cap) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return 0u;
#if defined(_WIN32)
    DWORD wcap = 260u;
    wchar_t *wbuf = NULL;
    for (;;) {
        if ((size_t)wcap > SIZE_MAX / sizeof(wchar_t)) {
            (void)ba_hos_err_set(t, "current_dir: path size overflow");
            free(wbuf);
            return 0u;
        }
        wchar_t *nb = (wchar_t *)realloc(wbuf, (size_t)wcap * sizeof(wchar_t));
        if (!nb) {
            (void)ba_hos_err_set(t, "current_dir: out of memory");
            free(wbuf);
            return 0u;
        }
        wbuf = nb;
        DWORD n = GetCurrentDirectoryW(wcap, wbuf);
        if (n == 0u) {
            DWORD e = GetLastError();
            (void)ba_hos_err_windows(t, "current_dir", e);
            free(wbuf);
            return 0u;
        }
        if (n < wcap) {
            uint64_t r = ba_hos_wide_to_utf8_result(wbuf, dst, cap, t);
            free(wbuf);
            return r;
        }
        if (n >= (DWORD)(UINT32_MAX / 2u)) {
            free(wbuf);
            (void)ba_hos_err_set(t, "current_dir: path too long");
            return 0u;
        }
        wcap = n + 1u;
    }
#else
    size_t bcap = 256u;
    char *buf = NULL;
    for (;;) {
        char *nb = (char *)realloc(buf, bcap);
        if (!nb) {
            (void)ba_hos_err_set(t, "current_dir: out of memory");
            free(buf);
            return 0u;
        }
        buf = nb;
        if (getcwd(buf, bcap) != NULL) {
            size_t n = strlen(buf);
            if (dst && cap >= n && n > 0u) memcpy(dst, buf, n);
            free(buf);
            return (uint64_t)n;
        }
        int e = errno;
        if (e != ERANGE) {
            (void)ba_hos_err_errno(t, "current_dir", e);
            free(buf);
            return 0u;
        }
        if (bcap > SIZE_MAX / 2u) {
            free(buf);
            (void)ba_hos_err_set(t, "current_dir: path too long");
            return 0u;
        }
        bcap *= 2u;
    }
#endif
}

uint64_t ba_hos_canonicalize(const uint8_t *path, size_t path_len, uint8_t *dst, size_t cap) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return 0u;
    if (!path || path_len == 0u) {
        (void)ba_hos_err_set(t, "canonicalize: empty path");
        return 0u;
    }
#if defined(_WIN32)
    wchar_t *w = ba_hos_utf8_to_wide(path, path_len, t, "canonicalize");
    if (!w) return 0u;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "canonicalize", e);
        return 0u;
    }
    DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (need == 0u) {
        DWORD e = GetLastError();
        CloseHandle(h);
        (void)ba_hos_err_windows(t, "canonicalize", e);
        return 0u;
    }
    wchar_t *wres = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!wres) {
        CloseHandle(h);
        (void)ba_hos_err_set(t, "canonicalize: out of memory");
        return 0u;
    }
    DWORD got = GetFinalPathNameByHandleW(h, wres, need + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (got == 0u) {
        DWORD e = GetLastError();
        CloseHandle(h);
        free(wres);
        (void)ba_hos_err_windows(t, "canonicalize", e);
        return 0u;
    }
    CloseHandle(h);
    const wchar_t *wout = wres;
    if (got >= 8u && wcsncmp(wres, L"\\\\?\\UNC\\", 8u) == 0) {
        wres[6] = L'\\';
        wout = wres + 6;
    } else if (got >= 6u && wcsncmp(wres, L"\\\\?\\", 4u) == 0 && wres[5] == L':') {
        wout = wres + 4;
    }
    uint64_t r = ba_hos_wide_to_utf8_result(wout, dst, cap, t);
    free(wres);
    return r;
#else
    char *p = ba_hos_dup_bytes(path, path_len, 1);
    if (!p) {
        (void)ba_hos_err_set(t, "canonicalize: invalid path");
        return 0u;
    }
    char *res = realpath(p, NULL);
    int saved = errno;
    free(p);
    if (!res) {
        (void)ba_hos_err_errno(t, "canonicalize", saved);
        return 0u;
    }
    size_t n = strlen(res);
    if (dst && cap >= n && n > 0u) memcpy(dst, res, n);
    free(res);
    return (uint64_t)n;
#endif
}

/* ---- file_stamp / is_executable ---- */

int32_t ba_hos_file_stamp(const uint8_t *path, size_t path_len, uint8_t *out16, size_t out16_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (!path || path_len == 0u || !out16 || out16_len < 16u) {
        (void)ba_hos_err_set(t, "file_stamp: invalid arguments");
        return -1;
    }
    uint64_t len = 0u;
    uint64_t mtime_ns = 0u;
#if defined(_WIN32)
    wchar_t *w = ba_hos_utf8_to_wide(path, path_len, t, "file_stamp");
    if (!w) return -1;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "file_stamp", e);
        return -1;
    }
    LARGE_INTEGER sz;
    if (GetFileSizeEx(h, &sz)) len = (uint64_t)sz.QuadPart;
    FILETIME ft;
    if (GetFileTime(h, NULL, NULL, &ft)) {
        uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
        const uint64_t epoch = 116444736000000000ULL;
        if (ticks > epoch) {
            uint64_t d = ticks - epoch;
            if (d > UINT64_MAX / 100u) mtime_ns = UINT64_MAX;
            else mtime_ns = d * 100u;
        }
    }
    CloseHandle(h);
#else
    char *p = ba_hos_dup_bytes(path, path_len, 1);
    if (!p) {
        (void)ba_hos_err_set(t, "file_stamp: invalid path");
        return -1;
    }
    struct stat st;
    int rc = stat(p, &st);
    free(p);
    if (rc != 0) {
        int e = errno;
        (void)ba_hos_err_errno(t, "file_stamp", e);
        return -1;
    }
    if (st.st_size >= 0) len = (uint64_t)st.st_size;
#if defined(__APPLE__)
    {
        int64_t s = (int64_t)st.st_mtimespec.tv_sec;
        long ns = st.st_mtimespec.tv_nsec;
        if (s >= 0) mtime_ns = (uint64_t)s * 1000000000ULL + (uint64_t)ns;
    }
#else
    {
        int64_t s = (int64_t)st.st_mtim.tv_sec;
        long ns = st.st_mtim.tv_nsec;
        if (s >= 0) mtime_ns = (uint64_t)s * 1000000000ULL + (uint64_t)ns;
    }
#endif
#endif
    ba_hos_put_u64_le(out16, len);
    ba_hos_put_u64_le(out16 + 8u, mtime_ns);
    return 0;
}

uint32_t ba_hos_is_executable(const uint8_t *path, size_t path_len) {
    if (!path || path_len == 0u) return 0u;
#if defined(_WIN32)
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return 0u;
    wchar_t *w = ba_hos_utf8_to_wide(path, path_len, t, "is_executable");
    if (!w) return 0u;
    DWORD attrs = GetFileAttributesW(w);
    free(w);
    if (attrs == INVALID_FILE_ATTRIBUTES) return 0u;
    return (attrs & FILE_ATTRIBUTE_DIRECTORY) ? 0u : 1u;
#else
    char *p = ba_hos_dup_bytes(path, path_len, 1);
    if (!p) return 0u;
    struct stat st;
    int rc = stat(p, &st);
    free(p);
    if (rc != 0) return 0u;
    if (!S_ISREG(st.st_mode)) return 0u;
    return (st.st_mode & 0111) != 0 ? 1u : 0u;
#endif
}

/* ---- os_arch / monotonic_ns / env ---- */

static const char *ba_hos_arch_name(void) {
#if defined(_M_X64) || defined(__x86_64__)
    return "x86_64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    return "aarch64";
#elif defined(_M_IX86) || defined(__i386__)
    return "x86";
#elif defined(__arm__)
    return "arm";
#elif defined(__riscv)
    return "riscv64";
#else
    return "unknown";
#endif
}

uint64_t ba_hos_os_arch(uint32_t field, uint8_t *dst, size_t cap) {
    const char *s = "";
    switch (field) {
        case 0u:
#if defined(_WIN32)
            s = "windows";
#elif defined(__APPLE__)
            s = "macos";
#elif defined(__linux__)
            s = "linux";
#else
            s = "unknown";
#endif
            break;
        case 1u:
            s = ba_hos_arch_name();
            break;
        case 2u:
#if defined(_WIN32)
            s = "dll";
#elif defined(__APPLE__)
            s = "dylib";
#else
            s = "so";
#endif
            break;
        case 3u:
#if defined(_WIN32)
            s = ".exe";
#else
            s = "";
#endif
            break;
        default:
            s = "";
            break;
    }
    size_t n = strlen(s);
    if (dst && cap >= n && n > 0u) memcpy(dst, s, n);
    return (uint64_t)n;
}

uint64_t ba_hos_monotonic_ns(void) {
#if defined(_WIN32)
    static volatile LONG64 freq64 = 0;
    LONGLONG f = (LONGLONG)InterlockedCompareExchange64(&freq64, 0, 0);
    if (f == 0) {
        LARGE_INTEGER qf;
        if (!QueryPerformanceFrequency(&qf) || qf.QuadPart <= 0) return 0u;
        (void)InterlockedExchange64(&freq64, qf.QuadPart);
        f = qf.QuadPart;
    }
    LARGE_INTEGER c;
    if (!QueryPerformanceCounter(&c)) return 0u;
    uint64_t cv = (uint64_t)c.QuadPart;
    uint64_t fq = (uint64_t)f;
    uint64_t whole = cv / fq;
    uint64_t rem = cv % fq;
    return whole * 1000000000ULL + (rem * 1000000000ULL) / fq;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

int32_t ba_hos_setenv(const uint8_t *key, size_t key_len, const uint8_t *val, size_t val_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (!key || key_len == 0u || memchr(key, 0, key_len) != NULL || memchr(key, '=', key_len) != NULL ||
        (val_len > 0u && (!val || memchr(val, 0, val_len) != NULL))) {
        (void)ba_hos_err_set(t, "setenv: invalid key or value");
        return -1;
    }
#if defined(_WIN32)
    wchar_t *wk = ba_hos_utf8_to_wide(key, key_len, t, "setenv");
    if (!wk) return -1;
    const uint8_t *vp = val ? val : (const uint8_t *)"";
    wchar_t *wv = ba_hos_utf8_to_wide(vp, val_len, t, "setenv");
    if (!wv) {
        free(wk);
        return -1;
    }
    if (!SetEnvironmentVariableW(wk, wv)) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "setenv", e);
        free(wk);
        free(wv);
        return -1;
    }
    free(wk);
    free(wv);
    return 0;
#else
    const uint8_t *vp = val ? val : (const uint8_t *)"";
    char *k = ba_hos_dup_bytes(key, key_len, 0);
    char *v = ba_hos_dup_bytes(vp, val_len, 0);
    if (!k || !v) {
        free(k); free(v);
        (void)ba_hos_err_set(t, "setenv: out of memory");
        return -1;
    }
    int rc = setenv(k, v, 1);
    int e = errno;
    free(k);
    free(v);
    if (rc != 0) {
        (void)ba_hos_err_errno(t, "setenv", e);
        return -1;
    }
    return 0;
#endif
}

int32_t ba_hos_unsetenv(const uint8_t *key, size_t key_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (!key || key_len == 0u || memchr(key, 0, key_len) != NULL || memchr(key, '=', key_len) != NULL) {
        (void)ba_hos_err_set(t, "unsetenv: invalid key");
        return -1;
    }
#if defined(_WIN32)
    wchar_t *wk = ba_hos_utf8_to_wide(key, key_len, t, "unsetenv");
    if (!wk) return -1;
    if (!SetEnvironmentVariableW(wk, NULL)) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "unsetenv", e);
        free(wk);
        return -1;
    }
    free(wk);
    return 0;
#else
    char *k = ba_hos_dup_bytes(key, key_len, 0);
    if (!k) {
        (void)ba_hos_err_set(t, "unsetenv: out of memory");
        return -1;
    }
    int rc = unsetenv(k);
    int e = errno;
    free(k);
    if (rc != 0) {
        (void)ba_hos_err_errno(t, "unsetenv", e);
        return -1;
    }
    return 0;
#endif
}

/* ---- File locks (growable handle table) ---- */

#if defined(_WIN32)
typedef struct ba_hos_lock_entry {
    int in_use;
    int64_t id;
    HANDLE handle;
} ba_hos_lock_entry;
static SRWLOCK g_lock_mtx = SRWLOCK_INIT;
#else
typedef struct ba_hos_lock_entry {
    int in_use;
    int64_t id;
    int fd;
} ba_hos_lock_entry;
static pthread_mutex_t g_lock_mtx = PTHREAD_MUTEX_INITIALIZER;
#endif

static ba_hos_lock_entry *g_locks = NULL;
static size_t g_locks_len = 0u;
static size_t g_locks_cap = 0u;
static int64_t g_next_lock_id = 1;

static void ba_hos_lock_mtx_lock(void) {
#if defined(_WIN32)
    AcquireSRWLockExclusive(&g_lock_mtx);
#else
    (void)pthread_mutex_lock(&g_lock_mtx);
#endif
}

static void ba_hos_lock_mtx_unlock(void) {
#if defined(_WIN32)
    ReleaseSRWLockExclusive(&g_lock_mtx);
#else
    (void)pthread_mutex_unlock(&g_lock_mtx);
#endif
}

int64_t ba_hos_file_lock_acquire(const uint8_t *path, size_t path_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (!path || path_len == 0u) {
        (void)ba_hos_err_set(t, "file_lock_acquire: empty path");
        return -1;
    }
    size_t cut = path_len;
    for (size_t i = path_len; i > 0u; --i) {
        uint8_t c = path[i - 1u];
#if defined(_WIN32)
        if (c == '/' || c == '\\') {
#else
        if (c == '/') {
#endif
            cut = i - 1u;
            break;
        }
    }
    if (cut > 0u && cut < path_len) {
        if (ba_hos_mkdir_p(path, cut, 0777u) != 0) return -1;
    }
#if defined(_WIN32)
    wchar_t *w = ba_hos_utf8_to_wide(path, path_len, t, "file_lock_acquire");
    if (!w) return -1;
    HANDLE h = CreateFileW(w, GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "file_lock_acquire", e);
        return -1;
    }
    {
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0u, 1u, 0u, &ov)) {
            DWORD e = GetLastError();
            CloseHandle(h);
            (void)ba_hos_err_windows(t, "file_lock_acquire", e);
            return -1;
        }
    }
#else
    char *p = ba_hos_dup_bytes(path, path_len, 1);
    if (!p) {
        (void)ba_hos_err_set(t, "file_lock_acquire: invalid path");
        return -1;
    }
    int fd = -1;
    for (;;) {
        fd = open(p, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
        if (fd >= 0) break;
        if (errno == EINTR) continue;
        int e = errno;
        free(p);
        (void)ba_hos_err_errno(t, "file_lock_acquire", e);
        return -1;
    }
    free(p);
    for (;;) {
        if (flock(fd, LOCK_EX) == 0) break;
        if (errno == EINTR) continue;
        int e = errno;
        (void)close(fd);
        (void)ba_hos_err_errno(t, "file_lock_acquire", e);
        return -1;
    }
#endif
    ba_hos_lock_mtx_lock();
    if (g_next_lock_id <= 0 || g_next_lock_id == INT64_MAX) {
        ba_hos_lock_mtx_unlock();
#if defined(_WIN32)
        CloseHandle(h);
#else
        (void)close(fd);
#endif
        (void)ba_hos_err_set(t, "file_lock_acquire: lock handle space exhausted");
        return -1;
    }
    size_t slot = g_locks_len;
    for (size_t j = 0u; j < g_locks_len; ++j) {
        if (!g_locks[j].in_use) {
            slot = j;
            break;
        }
    }
    if (slot == g_locks_len) {
        if (g_locks_len == g_locks_cap) {
            size_t ncap = g_locks_cap ? g_locks_cap * 2u : 16u;
            if (ncap < g_locks_cap || ncap > SIZE_MAX / sizeof(ba_hos_lock_entry)) {
                ba_hos_lock_mtx_unlock();
#if defined(_WIN32)
                CloseHandle(h);
#else
                (void)close(fd);
#endif
                (void)ba_hos_err_set(t, "file_lock_acquire: out of memory");
                return -1;
            }
            ba_hos_lock_entry *nb = (ba_hos_lock_entry *)realloc(g_locks, ncap * sizeof(ba_hos_lock_entry));
            if (!nb) {
                ba_hos_lock_mtx_unlock();
#if defined(_WIN32)
                CloseHandle(h);
#else
                (void)close(fd);
#endif
                (void)ba_hos_err_set(t, "file_lock_acquire: out of memory");
                return -1;
            }
            g_locks = nb;
            g_locks_cap = ncap;
        }
        g_locks_len += 1u;
    }
    int64_t id = g_next_lock_id;
    g_next_lock_id += 1;
    g_locks[slot].in_use = 1;
    g_locks[slot].id = id;
#if defined(_WIN32)
    g_locks[slot].handle = h;
#else
    g_locks[slot].fd = fd;
#endif
    ba_hos_lock_mtx_unlock();
    return id;
}

int32_t ba_hos_file_lock_release(int64_t handle) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (handle < 1) {
        if (t) (void)ba_hos_err_set(t, "file_lock_release: invalid handle");
        return -1;
    }
    ba_hos_lock_mtx_lock();
    for (size_t i = 0u; i < g_locks_len; ++i) {
        if (g_locks[i].in_use && g_locks[i].id == handle) {
            g_locks[i].in_use = 0;
            g_locks[i].id = 0;
#if defined(_WIN32)
            HANDLE h = g_locks[i].handle;
            g_locks[i].handle = INVALID_HANDLE_VALUE;
            ba_hos_lock_mtx_unlock();
            OVERLAPPED ov;
            memset(&ov, 0, sizeof(ov));
            (void)UnlockFileEx(h, 0, 1u, 0u, &ov);
            CloseHandle(h);
            return 0;
#else
            int fd = g_locks[i].fd;
            g_locks[i].fd = -1;
            ba_hos_lock_mtx_unlock();
            (void)flock(fd, LOCK_UN);
            (void)close(fd);
            return 0;
#endif
        }
    }
    ba_hos_lock_mtx_unlock();
    if (t) (void)ba_hos_err_set(t, "file_lock_release: unknown handle");
    return -1;
}

/* ---- run_process environment preparation ---- */

static int ba_hos_prepare_cache_dir(const ba_hos_strv *kv, ba_hos_tls *t) {
    (void)t;
    for (size_t i = 0u; i + 1u < kv->n; i += 2u) {
        const char *k = kv->v[i];
        const char *v = kv->v[i + 1u];
        if (strcmp(k, "BLOOD_CACHE_DIR") == 0 && v[0] != '\0') {
#if defined(_WIN32)
            wchar_t *wv = ba_hos_utf8_to_wide((const uint8_t *)v, strlen(v), t, "BLOOD_CACHE_DIR");
            if (!wv) return -1;
            int has_parent = 0;
            DWORD pn = GetEnvironmentVariableW(L"BLOOD_CACHE_DIR", NULL, 0);
            if (pn > 0u) {
                wchar_t *pv = (wchar_t *)malloc((size_t)pn * sizeof(wchar_t));
                if (pv) {
                    DWORD got = GetEnvironmentVariableW(L"BLOOD_CACHE_DIR", pv, pn);
                    if (got > 0u && got < pn) has_parent = 1;
                    free(pv);
                }
            }
            int rc = 0;
            if (!has_parent) rc = ba_hos_mkdir_p_wide(wv, t);
            free(wv);
            if (rc != 0) return -1;
#else
            int has_parent = 0;
            const char *pe = getenv("BLOOD_CACHE_DIR");
            if (pe && pe[0] != '\0') has_parent = 1;
            if (!has_parent) {
                if (ba_hos_mkdir_p((const uint8_t *)v, strlen(v), 0700u) != 0) return -1;
                if (ba_hos_chmod_mode((const uint8_t *)v, strlen(v), 0700u) != 0) return -1;
            }
#endif
        }
    }
    return 0;
}

#if !defined(_WIN32)

static int ba_hos_pipe_cloexec(int fds[2]) {
#if defined(__linux__)
    return pipe2(fds, O_CLOEXEC);
#else
    if (pipe(fds) != 0) return -1;
    if (fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 || fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
        int e = errno;
        (void)close(fds[0]);
        (void)close(fds[1]);
        errno = e;
        return -1;
    }
    return 0;
#endif
}

static char *ba_hos_resolve_exe(const char *name, const char *child_cwd, size_t child_cwd_len,
                                char **envp, size_t env_count) {
    if (strchr(name, '/') != NULL) {
        return ba_hos_dup_bytes((const uint8_t *)name, strlen(name), 0);
    }
    const char *path_val = NULL;
    for (size_t i = 0u; i < env_count; ++i) {
        const char *e = envp[i];
        if (strncmp(e, "PATH=", 5u) == 0) {
            path_val = e + 5;
            break;
        }
    }
    if (!path_val || path_val[0] == '\0') {
        path_val = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
    }
    const char *p = path_val;
    for (;;) {
        const char *colon = strchr(p, ':');
        size_t dlen = colon ? (size_t)(colon - p) : strlen(p);
        size_t nlen = strlen(name);
        char *dir = NULL;
        size_t dirlen = dlen;
        if (dlen > 0u) {
            dir = ba_hos_dup_bytes((const uint8_t *)p, dlen, 0);
            if (!dir) return NULL;
        } else {
            dir = ba_hos_dup_bytes((const uint8_t *)".", 1u, 0);
            if (!dir) return NULL;
            dirlen = 1u;
        }
        char *cand = NULL;
        if (dirlen > 0u && dir[0] == '/') {
            size_t need = dirlen + 1u + nlen + 1u;
            cand = (char *)malloc(need);
            if (!cand) { free(dir); return NULL; }
            memcpy(cand, dir, dirlen);
            cand[dirlen] = '/';
            memcpy(cand + dirlen + 1u, name, nlen);
            cand[dirlen + 1u + nlen] = '\0';
        } else if (child_cwd && child_cwd_len > 0u) {
            size_t sep = (child_cwd[child_cwd_len - 1u] == '/') ? 0u : 1u;
            size_t need = child_cwd_len + sep + dirlen + 1u + nlen + 1u;
            cand = (char *)malloc(need);
            if (!cand) { free(dir); return NULL; }
            size_t at = 0u;
            memcpy(cand, child_cwd, child_cwd_len);
            at += child_cwd_len;
            if (sep) cand[at++] = '/';
            memcpy(cand + at, dir, dirlen);
            at += dirlen;
            cand[at++] = '/';
            memcpy(cand + at, name, nlen);
            at += nlen;
            cand[at] = '\0';
        } else {
            size_t need = dirlen + 1u + nlen + 1u;
            cand = (char *)malloc(need);
            if (!cand) { free(dir); return NULL; }
            memcpy(cand, dir, dirlen);
            cand[dirlen] = '/';
            memcpy(cand + dirlen + 1u, name, nlen);
            cand[dirlen + 1u + nlen] = '\0';
        }
        free(dir);
        if (access(cand, X_OK) == 0) return cand;
        free(cand);
        if (!colon) break;
        p = colon + 1u;
    }
    errno = ENOENT;
    return NULL;
}

int32_t ba_hos_run_process(const uint8_t *argv_bsl, size_t argv_len, const uint8_t *cwd, size_t cwd_len,
                           const uint8_t *env_bsl, size_t env_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    t->out.len = 0u;
    t->err.len = 0u;
    t->dlerr_pending = 0;
    ba_hos_strv argv;
    ba_hos_strv env;
    memset(&argv, 0, sizeof(argv));
    memset(&env, 0, sizeof(env));
    if (ba_hos_parse_bsl(argv_bsl, argv_len, &argv, t) != 0) return -1;
    if (argv.n == 0u) {
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process requires non-empty argv");
        return -1;
    }
    if (ba_hos_parse_bsl(env_bsl, env_len, &env, t) != 0) {
        ba_hos_strv_free(&argv);
        return -1;
    }
    if ((env.n & 1u) != 0u) {
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process env BSL1 must have an even item count");
        return -1;
    }
    for (size_t i = 0u; i + 1u < env.n; i += 2u) {
        if (env.v[i][0] == '\0' || strchr(env.v[i], '=') != NULL) {
            ba_hos_strv_free(&env);
            ba_hos_strv_free(&argv);
            (void)ba_hos_err_set(t, "run_process env key is invalid");
            return -1;
        }
    }
    if (cwd_len > 0u && memchr(cwd, 0, cwd_len) != NULL) {
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process cwd contains NUL byte");
        return -1;
    }
    if (ba_hos_prepare_cache_dir(&env, t) != 0) {
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        return -1;
    }
    char *cwd_s = NULL;
    if (cwd_len > 0u) {
        cwd_s = ba_hos_dup_bytes(cwd, cwd_len, 0);
        if (!cwd_s) {
            ba_hos_strv_free(&env);
            ba_hos_strv_free(&argv);
            (void)ba_hos_err_set(t, "run_process: out of memory");
            return -1;
        }
    }
    char **av = (char **)calloc(argv.n + 1u, sizeof(char *));
    if (!av) {
        free(cwd_s);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process: out of memory");
        return -1;
    }
    for (size_t i = 0u; i < argv.n; ++i) av[i] = argv.v[i];
    av[argv.n] = NULL;
    char **base_env = ba_hos_environ();
    size_t base_n = 0u;
    if (base_env) while (base_env[base_n]) base_n++;
    size_t max_env = base_n + env.n + 1u;
    if (max_env < base_n || max_env > SIZE_MAX / sizeof(char *)) {
        free(av);
        free(cwd_s);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process: environment too large");
        return -1;
    }
    char **envp = (char **)malloc(max_env * sizeof(char *));
    if (!envp) {
        free(av);
        free(cwd_s);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process: out of memory");
        return -1;
    }
    size_t en = 0u;
    for (size_t i = 0u; i < base_n; ++i) {
        const char *entry = base_env[i];
        const char *eq = strchr(entry, '=');
        if (eq) {
            size_t klen = (size_t)(eq - entry);
            if (ba_hos_env_override_key(&env, entry, klen)) continue;
        }
        envp[en++] = (char *)entry;
    }
    size_t appended_start = en;
    int prep_oom = 0;
    for (size_t i = 0u; i + 1u < env.n; i += 2u) {
        const char *k = env.v[i];
        const char *v = env.v[i + 1u];
        if (strcmp(k, "BLOOD_DB") == 0 && v[0] == '\0') continue;
        size_t kl = strlen(k);
        size_t vl = strlen(v);
        char *e = (char *)malloc(kl + 1u + vl + 1u);
        if (!e) { prep_oom = 1; break; }
        memcpy(e, k, kl);
        e[kl] = '=';
        memcpy(e + kl + 1u, v, vl);
        e[kl + 1u + vl] = '\0';
        envp[en++] = e;
    }
    if (prep_oom) {
        for (size_t i = appended_start; i < en; ++i) free(envp[i]);
        free(envp);
        free(av);
        free(cwd_s);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process: out of memory");
        return -1;
    }
    envp[en] = NULL;
    char *exe = ba_hos_resolve_exe(argv.v[0], (const char *)cwd, cwd_len, envp, en);
    if (!exe) {
        int e = errno ? errno : ENOENT;
        for (size_t i = appended_start; i < en; ++i) free(envp[i]);
        free(envp);
        free(av);
        free(cwd_s);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_errno(t, "run_process", e);
        return -1;
    }
    int opipe[2] = {-1, -1};
    int epipe[2] = {-1, -1};
    int xpipe[2] = {-1, -1};
    if (ba_hos_pipe_cloexec(opipe) != 0 || ba_hos_pipe_cloexec(epipe) != 0 || ba_hos_pipe_cloexec(xpipe) != 0) {
        int e = errno;
        if (opipe[0] >= 0) { close(opipe[0]); close(opipe[1]); }
        if (epipe[0] >= 0) { close(epipe[0]); close(epipe[1]); }
        if (xpipe[0] >= 0) { close(xpipe[0]); close(xpipe[1]); }
        for (size_t i = appended_start; i < en; ++i) free(envp[i]);
        free(envp);
        free(exe);
        free(av);
        free(cwd_s);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_errno(t, "run_process: pipe", e);
        return -1;
    }
    int nullfd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    pid_t pid = fork();
    if (pid < 0) {
        int e = errno;
        if (nullfd >= 0) close(nullfd);
        close(opipe[0]); close(opipe[1]);
        close(epipe[0]); close(epipe[1]);
        close(xpipe[0]); close(xpipe[1]);
        for (size_t i = appended_start; i < en; ++i) free(envp[i]);
        free(envp);
        free(exe);
        free(av);
        free(cwd_s);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_errno(t, "run_process: fork", e);
        return -1;
    }
    if (pid == 0) {
        close(opipe[0]);
        close(epipe[0]);
        close(xpipe[0]);
        if (nullfd >= 0) {
            if (dup2(nullfd, 0) < 0) {
                int e = errno;
                (void)write(xpipe[1], &e, sizeof(e));
                _exit(127);
            }
            if (nullfd > 2) close(nullfd);
        }
        if (dup2(opipe[1], 1) < 0) {
            int e = errno;
            (void)write(xpipe[1], &e, sizeof(e));
            _exit(127);
        }
        if (dup2(epipe[1], 2) < 0) {
            int e = errno;
            (void)write(xpipe[1], &e, sizeof(e));
            _exit(127);
        }
        if (opipe[1] > 2) close(opipe[1]);
        if (epipe[1] > 2) close(epipe[1]);
        if (cwd_s && chdir(cwd_s) != 0) {
            int e = errno;
            (void)write(xpipe[1], &e, sizeof(e));
            _exit(127);
        }
        execve(exe, av, envp);
        int e = errno;
        (void)write(xpipe[1], &e, sizeof(e));
        _exit(127);
    }
    close(opipe[1]);
    close(epipe[1]);
    close(xpipe[1]);
    if (nullfd >= 0) close(nullfd);
    int child_err = 0;
    size_t xgot = 0u;
    while (xgot < sizeof(child_err)) {
        ssize_t r = read(xpipe[0], ((uint8_t *)&child_err) + xgot, sizeof(child_err) - xgot);
        if (r > 0) { xgot += (size_t)r; continue; }
        if (r == 0) break;
        if (errno == EINTR) continue;
        break;
    }
    close(xpipe[0]);
    for (size_t i = appended_start; i < en; ++i) free(envp[i]);
    free(envp);
    free(exe);
    free(av);
    free(cwd_s);
    if (xgot == sizeof(child_err)) {
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        close(opipe[0]);
        close(epipe[0]);
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        int e = child_err ? child_err : ENOEXEC;
        (void)ba_hos_err_errno(t, "run_process", e);
        return -1;
    }
    struct pollfd pfds[2];
    int ofd = opipe[0];
    int efd = epipe[0];
    int oopen = 1;
    int eopen = 1;
    uint8_t *chunk = (uint8_t *)malloc(65536u);
    if (!chunk) {
        if (ofd >= 0) close(ofd);
        if (efd >= 0) close(efd);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process: out of memory");
        return -1;
    }
    int read_fail = 0;
    while (oopen || eopen) {
        nfds_t nfds = 0u;
        int oidx = -1;
        int eidx = -1;
        if (oopen) {
            pfds[nfds].fd = ofd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            oidx = (int)nfds;
            nfds++;
        }
        if (eopen) {
            pfds[nfds].fd = efd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            eidx = (int)nfds;
            nfds++;
        }
        int pr = poll(pfds, nfds, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            read_fail = errno;
            break;
        }
        if (oidx >= 0 && (pfds[oidx].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            ssize_t r = read(ofd, chunk, 65536u);
            if (r > 0) {
                if (ba_hos_buf_append(&t->out, chunk, (size_t)r) != 0) {
                    read_fail = ENOMEM;
                    break;
                }
            } else if (r == 0) {
                close(ofd);
                ofd = -1;
                oopen = 0;
            } else if (errno != EINTR && errno != EAGAIN) {
                close(ofd);
                ofd = -1;
                oopen = 0;
            }
        }
        if (eidx >= 0 && (pfds[eidx].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            ssize_t r = read(efd, chunk, 65536u);
            if (r > 0) {
                if (ba_hos_buf_append(&t->err, chunk, (size_t)r) != 0) {
                    read_fail = ENOMEM;
                    break;
                }
            } else if (r == 0) {
                close(efd);
                efd = -1;
                eopen = 0;
            } else if (errno != EINTR && errno != EAGAIN) {
                close(efd);
                efd = -1;
                eopen = 0;
            }
        }
    }
    free(chunk);
    if (ofd >= 0) close(ofd);
    if (efd >= 0) close(efd);
    int status = 0;
    for (;;) {
        pid_t w = waitpid(pid, &status, 0);
        if (w == pid) break;
        if (w < 0 && errno == EINTR) continue;
        if (w < 0) { read_fail = errno; break; }
    }
    ba_hos_strv_free(&env);
    ba_hos_strv_free(&argv);
    if (read_fail != 0) {
        (void)ba_hos_err_errno(t, "run_process: read", read_fail);
        return -1;
    }
    if (WIFEXITED(status)) return (int32_t)WEXITSTATUS(status);
    return -1;
}

#endif

#if defined(_WIN32)

static int ba_hos_cmdline_append(wchar_t **out, size_t *len, size_t *cap, wchar_t c) {
    if (*len == *cap) {
        size_t ncap = *cap ? *cap * 2u : 128u;
        if (ncap < *cap || ncap > SIZE_MAX / sizeof(wchar_t)) return -1;
        wchar_t *nb = (wchar_t *)realloc(*out, ncap * sizeof(wchar_t));
        if (!nb) return -1;
        *out = nb;
        *cap = ncap;
    }
    (*out)[(*len)++] = c;
    return 0;
}

static int ba_hos_win_quote_arg(wchar_t **out, size_t *len, size_t *cap, const wchar_t *arg) {
    size_t n = wcslen(arg);
    int need_quote = (n == 0u);
    for (size_t i = 0u; i < n; ++i) {
        if (arg[i] == L' ' || arg[i] == L'\t' || arg[i] == L'"') {
            need_quote = 1;
            break;
        }
    }
    if (*len > 0u) {
        if (ba_hos_cmdline_append(out, len, cap, L' ') != 0) return -1;
    }
    if (!need_quote) {
        for (size_t i = 0u; i < n; ++i) {
            if (ba_hos_cmdline_append(out, len, cap, arg[i]) != 0) return -1;
        }
        return 0;
    }
    if (ba_hos_cmdline_append(out, len, cap, L'"') != 0) return -1;
    size_t bs = 0u;
    for (size_t i = 0u; i < n; ++i) {
        wchar_t c = arg[i];
        if (c == L'\\') {
            bs += 1u;
        } else if (c == L'"') {
            for (size_t j = 0u; j < bs * 2u + 1u; ++j) {
                if (ba_hos_cmdline_append(out, len, cap, L'\\') != 0) return -1;
            }
            if (ba_hos_cmdline_append(out, len, cap, L'"') != 0) return -1;
            bs = 0u;
        } else {
            for (size_t j = 0u; j < bs; ++j) {
                if (ba_hos_cmdline_append(out, len, cap, L'\\') != 0) return -1;
            }
            bs = 0u;
            if (ba_hos_cmdline_append(out, len, cap, c) != 0) return -1;
        }
    }
    for (size_t j = 0u; j < bs * 2u; ++j) {
        if (ba_hos_cmdline_append(out, len, cap, L'\\') != 0) return -1;
    }
    if (ba_hos_cmdline_append(out, len, cap, L'"') != 0) return -1;
    return 0;
}

static wchar_t *ba_hos_win_build_env(const ba_hos_strv *kv, ba_hos_tls *t) {
    wchar_t **items = NULL;
    size_t nitems = 0u;
    size_t icap = 0u;
    LPWCH block = GetEnvironmentStringsW();
    if (block) {
        const wchar_t *p = (const wchar_t *)block;
        int oom = 0;
        while (*p) {
            size_t n = wcslen(p);
            if (nitems == icap) {
                size_t ncap = icap ? icap * 2u : 32u;
                if (ncap < icap || ncap > SIZE_MAX / sizeof(wchar_t *)) { oom = 1; break; }
                wchar_t **nb = (wchar_t **)realloc(items, ncap * sizeof(wchar_t *));
                if (!nb) { oom = 1; break; }
                items = nb;
                icap = ncap;
            }
            wchar_t *copy = (wchar_t *)malloc((n + 1u) * sizeof(wchar_t));
            if (!copy) { oom = 1; break; }
            memcpy(copy, p, (n + 1u) * sizeof(wchar_t));
            items[nitems++] = copy;
            p += n + 1u;
        }
        (void)FreeEnvironmentStringsW(block);
        if (oom) {
            for (size_t i = 0u; i < nitems; ++i) free(items[i]);
            free(items);
            (void)ba_hos_err_set(t, "run_process: out of memory");
            return NULL;
        }
    }
    for (size_t i = 0u; i + 1u < kv->n; i += 2u) {
        const char *k = kv->v[i];
        const char *v = kv->v[i + 1u];
        wchar_t *wk = ba_hos_utf8_to_wide((const uint8_t *)k, strlen(k), t, "run_process env");
        if (!wk) {
            for (size_t j = 0u; j < nitems; ++j) free(items[j]);
            free(items);
            return NULL;
        }
        size_t klen = wcslen(wk);
        int remove = (strcmp(k, "BLOOD_DB") == 0 && v[0] == '\0');
        int found = -1;
        for (size_t j = 0u; j < nitems; ++j) {
            wchar_t *e = items[j];
            if (e[0] == L'=') continue;
            if (_wcsnicmp(e, wk, klen) == 0 && e[klen] == L'=') {
                found = (int)j;
                break;
            }
        }
        if (remove) {
            if (found >= 0) {
                free(items[found]);
                items[found] = items[nitems - 1u];
                nitems -= 1u;
            }
            free(wk);
            continue;
        }
        wchar_t *wv = ba_hos_utf8_to_wide((const uint8_t *)v, strlen(v), t, "run_process env");
        if (!wv) {
            free(wk);
            for (size_t j = 0u; j < nitems; ++j) free(items[j]);
            free(items);
            return NULL;
        }
        size_t vlen = wcslen(wv);
        size_t elen = klen + 1u + vlen + 1u;
        if (elen > SIZE_MAX / sizeof(wchar_t)) {
            free(wk); free(wv);
            for (size_t j = 0u; j < nitems; ++j) free(items[j]);
            free(items);
            (void)ba_hos_err_set(t, "run_process: environment entry too long");
            return NULL;
        }
        wchar_t *entry = (wchar_t *)malloc(elen * sizeof(wchar_t));
        if (!entry) {
            free(wk); free(wv);
            for (size_t j = 0u; j < nitems; ++j) free(items[j]);
            free(items);
            (void)ba_hos_err_set(t, "run_process: out of memory");
            return NULL;
        }
        memcpy(entry, wk, klen * sizeof(wchar_t));
        entry[klen] = L'=';
        memcpy(entry + klen + 1u, wv, (vlen + 1u) * sizeof(wchar_t));
        free(wk);
        free(wv);
        if (found >= 0) {
            free(items[found]);
            items[found] = entry;
        } else {
            if (nitems == icap) {
                size_t ncap = icap ? icap * 2u : 32u;
                if (ncap < icap || ncap > SIZE_MAX / sizeof(wchar_t *)) {
                    free(entry);
                    for (size_t j = 0u; j < nitems; ++j) free(items[j]);
                    free(items);
                    (void)ba_hos_err_set(t, "run_process: out of memory");
                    return NULL;
                }
                wchar_t **nb = (wchar_t **)realloc(items, ncap * sizeof(wchar_t *));
                if (!nb) {
                    free(entry);
                    for (size_t j = 0u; j < nitems; ++j) free(items[j]);
                    free(items);
                    (void)ba_hos_err_set(t, "run_process: out of memory");
                    return NULL;
                }
                items = nb;
                icap = ncap;
            }
            items[nitems++] = entry;
        }
    }
    for (size_t i = 1u; i < nitems; ++i) {
        wchar_t *cur = items[i];
        size_t j = i;
        while (j > 0u && _wcsicmp(items[j - 1u], cur) > 0) {
            items[j] = items[j - 1u];
            j -= 1u;
        }
        items[j] = cur;
    }
    size_t total = 1u;
    for (size_t i = 0u; i < nitems; ++i) {
        size_t l = wcslen(items[i]) + 1u;
        if (l > SIZE_MAX - total) {
            for (size_t j = 0u; j < nitems; ++j) free(items[j]);
            free(items);
            (void)ba_hos_err_set(t, "run_process: environment block overflow");
            return NULL;
        }
        total += l;
    }
    if (total > SIZE_MAX / sizeof(wchar_t)) {
        for (size_t i = 0u; i < nitems; ++i) free(items[i]);
        free(items);
        (void)ba_hos_err_set(t, "run_process: environment block overflow");
        return NULL;
    }
    wchar_t *env = (wchar_t *)malloc(total * sizeof(wchar_t));
    if (!env) {
        for (size_t i = 0u; i < nitems; ++i) free(items[i]);
        free(items);
        (void)ba_hos_err_set(t, "run_process: out of memory");
        return NULL;
    }
    size_t at = 0u;
    for (size_t i = 0u; i < nitems; ++i) {
        size_t l = wcslen(items[i]) + 1u;
        memcpy(env + at, items[i], l * sizeof(wchar_t));
        at += l;
        free(items[i]);
    }
    env[at++] = L'\0';
    free(items);
    return env;
}

static int ba_hos_win_read_pipe_once(HANDLE h, ba_hos_buf *dst, int *eof, DWORD *err_out) {
    DWORD avail = 0u;
    if (!PeekNamedPipe(h, NULL, 0u, NULL, &avail, NULL)) {
        DWORD e = GetLastError();
        if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) {
            *eof = 1;
            return 0;
        }
        *err_out = e;
        return -1;
    }
    if (avail == 0u) return 0;
    if (avail > 262144u) avail = 262144u;
    uint8_t *tmp = (uint8_t *)malloc(avail);
    if (!tmp) {
        *err_out = ERROR_NOT_ENOUGH_MEMORY;
        return -1;
    }
    DWORD got = 0u;
    BOOL ok = ReadFile(h, tmp, avail, &got, NULL);
    DWORD e = ok ? 0u : GetLastError();
    if (!ok) {
        free(tmp);
        if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) {
            *eof = 1;
            return 0;
        }
        *err_out = e;
        return -1;
    }
    if (ba_hos_buf_append(dst, tmp, (size_t)got) != 0) {
        free(tmp);
        *err_out = ERROR_NOT_ENOUGH_MEMORY;
        return -1;
    }
    free(tmp);
    return 0;
}

int32_t ba_hos_run_process(const uint8_t *argv_bsl, size_t argv_len, const uint8_t *cwd, size_t cwd_len,
                           const uint8_t *env_bsl, size_t env_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    t->out.len = 0u;
    t->err.len = 0u;
    t->dlerr_pending = 0;
    ba_hos_strv argv;
    ba_hos_strv env;
    memset(&argv, 0, sizeof(argv));
    memset(&env, 0, sizeof(env));
    if (ba_hos_parse_bsl(argv_bsl, argv_len, &argv, t) != 0) return -1;
    if (argv.n == 0u) {
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process requires non-empty argv");
        return -1;
    }
    if (ba_hos_parse_bsl(env_bsl, env_len, &env, t) != 0) {
        ba_hos_strv_free(&argv);
        return -1;
    }
    if ((env.n & 1u) != 0u) {
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process env BSL1 must have an even item count");
        return -1;
    }
    for (size_t i = 0u; i + 1u < env.n; i += 2u) {
        if (env.v[i][0] == '\0' || strchr(env.v[i], '=') != NULL) {
            ba_hos_strv_free(&env);
            ba_hos_strv_free(&argv);
            (void)ba_hos_err_set(t, "run_process env key is invalid");
            return -1;
        }
    }
    if (cwd_len > 0u && memchr(cwd, 0, cwd_len) != NULL) {
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        (void)ba_hos_err_set(t, "run_process cwd contains NUL byte");
        return -1;
    }
    if (ba_hos_prepare_cache_dir(&env, t) != 0) {
        ba_hos_strv_free(&env);
        ba_hos_strv_free(&argv);
        return -1;
    }
    int32_t rc = -1;
    wchar_t *cmdline = NULL;
    wchar_t *wenv = NULL;
    wchar_t *wcwd = NULL;
    HANDLE in_r = INVALID_HANDLE_VALUE;
    HANDLE out_r = INVALID_HANDLE_VALUE;
    HANDLE out_w = INVALID_HANDLE_VALUE;
    HANDLE err_r = INVALID_HANDLE_VALUE;
    HANDLE err_w = INVALID_HANDLE_VALUE;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi));
    size_t clen = 0u;
    size_t ccap = 0u;
    int built = 1;
    for (size_t i = 0u; i < argv.n && built; ++i) {
        wchar_t *wa = ba_hos_utf8_to_wide((const uint8_t *)argv.v[i], strlen(argv.v[i]), t, "run_process argv");
        if (!wa) { built = 0; break; }
        if (ba_hos_win_quote_arg(&cmdline, &clen, &ccap, wa) != 0) {
            built = 0;
            (void)ba_hos_err_set(t, "run_process: out of memory");
        }
        free(wa);
    }
    if (built) {
        if (ba_hos_cmdline_append(&cmdline, &clen, &ccap, L'\0') != 0) {
            built = 0;
            (void)ba_hos_err_set(t, "run_process: out of memory");
        }
    }
    if (built) {
        wenv = ba_hos_win_build_env(&env, t);
        if (!wenv) built = 0;
    }
    if (built && cwd_len > 0u) {
        wcwd = ba_hos_utf8_to_wide(cwd, cwd_len, t, "run_process cwd");
        if (!wcwd) built = 0;
    }
    if (built) {
        SECURITY_ATTRIBUTES sa;
        memset(&sa, 0, sizeof(sa));
        sa.nLength = (DWORD)sizeof(sa);
        sa.bInheritHandle = TRUE;
        in_r = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
            &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (in_r == INVALID_HANDLE_VALUE) {
            DWORD e = GetLastError();
            (void)ba_hos_err_windows(t, "run_process", e);
            built = 0;
        } else if (!CreatePipe(&out_r, &out_w, &sa, 0u)) {
            DWORD e = GetLastError();
            (void)ba_hos_err_windows(t, "run_process", e);
            built = 0;
        } else if (!CreatePipe(&err_r, &err_w, &sa, 0u)) {
            DWORD e = GetLastError();
            (void)ba_hos_err_windows(t, "run_process", e);
            built = 0;
        } else {
            (void)SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
            (void)SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);
        }
    }
    if (built) {
        STARTUPINFOW si;
        memset(&si, 0, sizeof(si));
        si.cb = (DWORD)sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = in_r;
        si.hStdOutput = out_w;
        si.hStdError = err_w;
        DWORD flags = CREATE_UNICODE_ENVIRONMENT;
        if (!CreateProcessW(NULL, cmdline, NULL, NULL, TRUE, flags, wenv, wcwd, &si, &pi)) {
            DWORD e = GetLastError();
            (void)ba_hos_err_windows(t, "run_process", e);
            built = 0;
        }
    }
    if (out_w != INVALID_HANDLE_VALUE) { CloseHandle(out_w); out_w = INVALID_HANDLE_VALUE; }
    if (err_w != INVALID_HANDLE_VALUE) { CloseHandle(err_w); err_w = INVALID_HANDLE_VALUE; }
    if (in_r != INVALID_HANDLE_VALUE) { CloseHandle(in_r); in_r = INVALID_HANDLE_VALUE; }
    if (built) {
        int out_eof = 0;
        int err_eof = 0;
        DWORD rd_err = 0u;
        while (!out_eof || !err_eof) {
            int moved = 0;
            if (!out_eof) {
                DWORD avail = 0u;
                if (!PeekNamedPipe(out_r, NULL, 0u, NULL, &avail, NULL)) {
                    DWORD e = GetLastError();
                    if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) {
                        out_eof = 1;
                        moved = 1;
                    } else {
                        rd_err = e;
                        out_eof = 1;
                        moved = 1;
                    }
                } else if (avail > 0u) {
                    if (ba_hos_win_read_pipe_once(out_r, &t->out, &out_eof, &rd_err) != 0) {
                        if (rd_err == 0u) rd_err = ERROR_READ_FAULT;
                        out_eof = 1;
                    }
                    moved = 1;
                }
            }
            if (!err_eof) {
                DWORD avail = 0u;
                if (!PeekNamedPipe(err_r, NULL, 0u, NULL, &avail, NULL)) {
                    DWORD e = GetLastError();
                    if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) {
                        err_eof = 1;
                        moved = 1;
                    } else {
                        if (rd_err == 0u) rd_err = e;
                        err_eof = 1;
                        moved = 1;
                    }
                } else if (avail > 0u) {
                    if (ba_hos_win_read_pipe_once(err_r, &t->err, &err_eof, &rd_err) != 0) {
                        if (rd_err == 0u) rd_err = ERROR_READ_FAULT;
                        err_eof = 1;
                    }
                    moved = 1;
                }
            }
            if (out_eof && err_eof) break;
            if (!moved) Sleep(1);
        }
        WaitForSingleObject(pi.hProcess, INFINITE);
        if (rd_err != 0u) {
            (void)ba_hos_err_windows(t, "run_process", rd_err);
            rc = -1;
        } else {
            DWORD code = 0u;
            if (GetExitCodeProcess(pi.hProcess, &code)) rc = (int32_t)code;
            else rc = -1;
        }
    }
    if (pi.hThread) CloseHandle(pi.hThread);
    if (pi.hProcess) CloseHandle(pi.hProcess);
    if (out_r != INVALID_HANDLE_VALUE) CloseHandle(out_r);
    if (err_r != INVALID_HANDLE_VALUE) CloseHandle(err_r);
    free(cmdline);
    free(wenv);
    free(wcwd);
    ba_hos_strv_free(&env);
    ba_hos_strv_free(&argv);
    return rc;
}

#endif

/* ---- dlopen / dlsym / dlerror ---- */

uint64_t ba_hos_dlopen_nodelete(const uint8_t *path, size_t path_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return 0u;
    if (!path || path_len == 0u) {
        (void)ba_hos_err_set(t, "dlopen: empty path");
        return 0u;
    }
#if defined(_WIN32)
    wchar_t *w = ba_hos_utf8_to_wide(path, path_len, t, "dlopen");
    if (!w) return 0u;
    t->err.len = 0u;
    t->dlerr_pending = 0;
    HMODULE mod = LoadLibraryW(w);
    if (!mod) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "dlopen", e);
        t->dlerr_pending = 1;
        free(w);
        return 0u;
    }
    HMODULE pinned = NULL;
    (void)GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
        (LPCWSTR)(const void *)mod, &pinned);
    free(w);
    return (uint64_t)(uintptr_t)mod;
#else
    char *p = ba_hos_dup_bytes(path, path_len, 1);
    if (!p) {
        (void)ba_hos_err_set(t, "dlopen: invalid path");
        return 0u;
    }
    t->err.len = 0u;
    t->dlerr_pending = 0;
    (void)dlerror();
    void *h = dlopen(p, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!h) {
        const char *e = dlerror();
        (void)ba_hos_err_set(t, e ? e : "dlopen failed");
        t->dlerr_pending = 1;
    }
    free(p);
    return (uint64_t)(uintptr_t)h;
#endif
}

uint64_t ba_hos_dlsym(uint64_t handle, const uint8_t *name, size_t name_len) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return 0u;
    if (handle == 0u || !name || name_len == 0u) {
        (void)ba_hos_err_set(t, "dlsym: invalid handle or name");
        t->dlerr_pending = 1;
        return 0u;
    }
#if defined(_WIN32)
    char *n = ba_hos_dup_bytes(name, name_len, 1);
    if (!n) {
        (void)ba_hos_err_set(t, "dlsym: invalid name");
        t->dlerr_pending = 1;
        return 0u;
    }
    t->err.len = 0u;
    t->dlerr_pending = 0;
    FARPROC sym = GetProcAddress((HMODULE)(uintptr_t)handle, n);
    if (!sym) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "dlsym", e);
        t->dlerr_pending = 1;
    }
    free(n);
    uintptr_t raw = 0u;
    memcpy(&raw, &sym, sizeof(raw));
    return (uint64_t)raw;
#else
    char *n = ba_hos_dup_bytes(name, name_len, 1);
    if (!n) {
        (void)ba_hos_err_set(t, "dlsym: invalid name");
        t->dlerr_pending = 1;
        return 0u;
    }
    t->err.len = 0u;
    t->dlerr_pending = 0;
    (void)dlerror();
    void *sym = dlsym((void *)(uintptr_t)handle, n);
    const char *e = dlerror();
    if (e) {
        (void)ba_hos_err_set(t, e);
        t->dlerr_pending = 1;
        sym = NULL;
    }
    free(n);
    return (uint64_t)(uintptr_t)sym;
#endif
}

int32_t ba_hos_dlerror(void) {
    ba_hos_tls *t = ba_hos_tls_state(0);
    if (!t) return 1;
    if (t->dlerr_pending) {
        t->dlerr_pending = 0;
        return 0;
    }
    return 1;
}

/* ---- stdout capture ---- */

#if defined(_WIN32)
static void ba_hos_win_wappend_u64(wchar_t *dst, size_t *at, size_t cap, uint64_t v) {
    char tmp[32];
    size_t n = 0u;
    do {
        tmp[n++] = (char)('0' + (int)(v % 10u));
        v /= 10u;
    } while (v != 0u && n < sizeof(tmp));
    while (n > 0u) {
        if (*at + 1u < cap) dst[(*at)++] = (wchar_t)tmp[--n];
        else n--;
    }
}

static int ba_hos_win_make_temp_fd(ba_hos_tls *t, int *out_fd) {
    DWORD need = GetTempPathW(0u, NULL);
    if (need == 0u) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "stdout_capture_begin", e);
        return -1;
    }
    if ((size_t)need + 1u > SIZE_MAX / sizeof(wchar_t)) {
        (void)ba_hos_err_set(t, "stdout_capture_begin: temp path overflow");
        return -1;
    }
    wchar_t *dir = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!dir) {
        (void)ba_hos_err_set(t, "stdout_capture_begin: out of memory");
        return -1;
    }
    DWORD got = GetTempPathW(need + 1u, dir);
    if (got == 0u || got > need) {
        DWORD e = GetLastError();
        (void)ba_hos_err_windows(t, "stdout_capture_begin", e);
        free(dir);
        return -1;
    }
    size_t dlen = (size_t)got;
    size_t reserve = dlen + 1u + 16u + 24u + 24u + 8u;
    wchar_t *full = (wchar_t *)malloc(reserve * sizeof(wchar_t));
    if (!full) {
        (void)ba_hos_err_set(t, "stdout_capture_begin: out of memory");
        free(dir);
        return -1;
    }
    uint64_t attempt = 0u;
    HANDLE h = INVALID_HANDLE_VALUE;
    for (;;) {
        size_t at = 0u;
        memcpy(full, dir, dlen * sizeof(wchar_t));
        at = dlen;
        if (at > 0u && full[at - 1u] != L'\\' && full[at - 1u] != L'/') {
            full[at++] = L'\\';
        }
        const wchar_t *pfx = L"ba_hos_";
        for (size_t i = 0u; pfx[i] != L'\0'; ++i) full[at++] = pfx[i];
        ba_hos_win_wappend_u64(full, &at, reserve, (uint64_t)GetCurrentProcessId());
        full[at++] = L'_';
        ba_hos_win_wappend_u64(full, &at, reserve, (uint64_t)GetTickCount64());
        full[at++] = L'_';
        ba_hos_win_wappend_u64(full, &at, reserve, attempt);
        full[at++] = L'.';
        full[at++] = L't';
        full[at++] = L'm';
        full[at++] = L'p';
        full[at] = L'\0';
        h = CreateFileW(full, GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, CREATE_NEW,
            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (h != INVALID_HANDLE_VALUE) break;
        DWORD e = GetLastError();
        if (e != ERROR_FILE_EXISTS && e != ERROR_ALREADY_EXISTS) {
            (void)ba_hos_err_windows(t, "stdout_capture_begin", e);
            free(full);
            free(dir);
            return -1;
        }
        attempt += 1u;
    }
    free(full);
    free(dir);
    int fd = _open_osfhandle((intptr_t)h, _O_RDWR | _O_BINARY);
    if (fd < 0) {
        CloseHandle(h);
        (void)ba_hos_err_set(t, "stdout_capture_begin: _open_osfhandle failed");
        return -1;
    }
    *out_fd = fd;
    return 0;
}
#endif

int32_t ba_hos_stdout_capture_begin(void) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (t->capture.active) {
        (void)ba_hos_err_set(t, "stdout_capture_begin: capture already active");
        return -1;
    }
    (void)fflush(stdout);
#if defined(_WIN32)
    int fd = -1;
    if (ba_hos_win_make_temp_fd(t, &fd) != 0) return -1;
    int saved = _dup(1);
    if (saved < 0) {
        int e = errno;
        _close(fd);
        (void)ba_hos_err_errno(t, "stdout_capture_begin", e);
        return -1;
    }
    if (_dup2(fd, 1) < 0) {
        int e = errno;
        _close(saved);
        _close(fd);
        (void)ba_hos_err_errno(t, "stdout_capture_begin", e);
        return -1;
    }
    t->capture.active = 1;
    t->capture.saved_fd = saved;
    t->capture.tmp_fd = fd;
    return 0;
#else
    FILE *f = tmpfile();
    if (!f) {
        int e = errno;
        (void)ba_hos_err_errno(t, "stdout_capture_begin", e);
        return -1;
    }
    int tmpfd = fileno(f);
    int saved = dup(1);
    if (saved < 0) {
        int e = errno;
        (void)fclose(f);
        (void)ba_hos_err_errno(t, "stdout_capture_begin", e);
        return -1;
    }
    if (dup2(tmpfd, 1) < 0) {
        int e = errno;
        (void)close(saved);
        (void)fclose(f);
        (void)ba_hos_err_errno(t, "stdout_capture_begin", e);
        return -1;
    }
    t->capture.active = 1;
    t->capture.saved_fd = saved;
    t->capture.tmp_file = f;
    return 0;
#endif
}

int64_t ba_hos_stdout_capture_end(void) {
    ba_hos_tls *t = ba_hos_tls_state(1);
    if (!t) return -1;
    if (!t->capture.active) {
        (void)ba_hos_err_set(t, "stdout_capture_end: no active capture");
        return -1;
    }
    (void)fflush(stdout);
#if defined(_WIN32)
    int fd = t->capture.tmp_fd;
    int saved = t->capture.saved_fd;
    t->capture.active = 0;
    t->capture.tmp_fd = -1;
    t->capture.saved_fd = -1;
    if (_dup2(saved, 1) < 0) {
        int e = errno;
        _close(saved);
        _close(fd);
        (void)ba_hos_err_errno(t, "stdout_capture_end", e);
        return -1;
    }
    _close(saved);
    if (_lseeki64(fd, 0, SEEK_SET) < 0) {
        int e = errno;
        _close(fd);
        (void)ba_hos_err_errno(t, "stdout_capture_end", e);
        return -1;
    }
    t->out.len = 0u;
    uint8_t *chunk = (uint8_t *)malloc(65536u);
    if (!chunk) {
        _close(fd);
        (void)ba_hos_err_set(t, "stdout_capture_end: out of memory");
        return -1;
    }
    int64_t total = -1;
    for (;;) {
        int r = _read(fd, chunk, 65536u);
        if (r > 0) {
            if (ba_hos_buf_append(&t->out, chunk, (size_t)r) != 0) {
                (void)ba_hos_err_set(t, "stdout_capture_end: out of memory");
                total = -1;
                break;
            }
        } else if (r == 0) {
            total = (int64_t)t->out.len;
            break;
        } else {
            int e = errno;
            (void)ba_hos_err_errno(t, "stdout_capture_end", e);
            total = -1;
            break;
        }
    }
    free(chunk);
    _close(fd);
    return total;
#else
    FILE *f = t->capture.tmp_file;
    int saved = t->capture.saved_fd;
    t->capture.active = 0;
    t->capture.tmp_file = NULL;
    t->capture.saved_fd = -1;
    if (dup2(saved, 1) < 0) {
        int e = errno;
        (void)close(saved);
        (void)fclose(f);
        (void)ba_hos_err_errno(t, "stdout_capture_end", e);
        return -1;
    }
    (void)close(saved);
    if (fseek(f, 0, SEEK_SET) != 0) {
        int e = errno;
        (void)fclose(f);
        (void)ba_hos_err_errno(t, "stdout_capture_end", e);
        return -1;
    }
    clearerr(f);
    t->out.len = 0u;
    uint8_t *chunk = (uint8_t *)malloc(65536u);
    if (!chunk) {
        (void)fclose(f);
        (void)ba_hos_err_set(t, "stdout_capture_end: out of memory");
        return -1;
    }
    int64_t total = -1;
    for (;;) {
        size_t r = fread(chunk, 1u, 65536u, f);
        if (r > 0u) {
            if (ba_hos_buf_append(&t->out, chunk, r) != 0) {
                (void)ba_hos_err_set(t, "stdout_capture_end: out of memory");
                total = -1;
                break;
            }
        }
        if (r < 65536u) {
            if (ferror(f)) {
                int e = errno;
                (void)ba_hos_err_errno(t, "stdout_capture_end", e);
                total = -1;
            } else {
                total = (int64_t)t->out.len;
            }
            break;
        }
    }
    free(chunk);
    (void)fclose(f);
    return total;
#endif
}

/* ---- Inherited AF_UNIX renderer socket handoff (Windows) ---- */

#if defined(_WIN32)
static BOOL CALLBACK ba_hos_wsa_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    WSADATA wd;
    return WSAStartup(MAKEWORD(2, 2), &wd) == 0 ? TRUE : FALSE;
}

static int ba_hos_wsa_ready(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    if (!InitOnceExecuteOnce(&once, ba_hos_wsa_init, NULL, NULL)) return -1;
    return 0;
}
#endif

int64_t ba_hos_win_inherit_socket(void) {
#if defined(_WIN32)
    if (ba_hos_wsa_ready() != 0) return -1;
    HANDLE in_h = GetStdHandle(STD_INPUT_HANDLE);
    if (in_h == NULL || in_h == INVALID_HANDLE_VALUE) return -1;
    WSAPROTOCOL_INFOW info;
    memset(&info, 0, sizeof(info));
    uint8_t *raw = (uint8_t *)&info;
    size_t need = sizeof(info);
    size_t got = 0u;
    while (got < need) {
        DWORD want = (DWORD)((need - got) > 0x7fffffffu ? 0x7fffffffu : (need - got));
        DWORD n = 0u;
        if (!ReadFile(in_h, raw + got, want, &n, NULL) || n == 0u) return -1;
        got += (size_t)n;
    }
    if (info.iAddressFamily != AF_UNIX) return -1;
    SOCKET sock = WSASocketW(
        info.iAddressFamily, info.iSocketType, info.iProtocol, &info, 0,
        WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT
    );
    if (sock == INVALID_SOCKET) return -1;
    return (int64_t)(uintptr_t)sock;
#else
    return -1;
#endif
}

int32_t ba_hos_win_sock_read_exact(int64_t s, uint8_t *dst, size_t len) {
#if defined(_WIN32)
    if (s < 0 || (len > 0u && !dst)) return -1;
    SOCKET sock = (SOCKET)(uintptr_t)s;
    size_t done = 0u;
    while (done < len) {
        int want = (len - done) > 0x7fffffffu ? 0x7fffffff : (int)(len - done);
        int r = recv(sock, (char *)(dst + done), want, 0);
        if (r == 0) return done == 0u ? 1 : -1;
        if (r < 0) {
            int e = WSAGetLastError();
            if (e == WSAEINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
#else
    (void)s; (void)dst; (void)len;
    return -1;
#endif
}

int32_t ba_hos_win_sock_write_all(int64_t s, const uint8_t *src, size_t len) {
#if defined(_WIN32)
    if (s < 0 || (len > 0u && !src)) return -1;
    SOCKET sock = (SOCKET)(uintptr_t)s;
    size_t done = 0u;
    while (done < len) {
        int want = (len - done) > 0x7fffffffu ? 0x7fffffff : (int)(len - done);
        int r = send(sock, (const char *)(src + done), want, 0);
        if (r <= 0) {
            if (r < 0 && WSAGetLastError() == WSAEINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
#else
    (void)s; (void)src; (void)len;
    return -1;
#endif
}

int32_t ba_hos_win_sock_poll_read(int64_t s, int32_t ms) {
#if defined(_WIN32)
    if (s < 0) return -1;
    WSAPOLLFD pfd;
    pfd.fd = (SOCKET)(uintptr_t)s;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int r = WSAPoll(&pfd, 1, ms);
    if (r < 0) {
        if (WSAGetLastError() == WSAEINTR) return 0;
        return -1;
    }
    if (r == 0) return 0;
    int32_t out = 0;
    if ((pfd.revents & (POLLIN | POLLRDNORM)) != 0) out |= 1;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) out |= 2;
    return out;
#else
    (void)s; (void)ms;
    return -1;
#endif
}

void ba_hos_win_sock_close(int64_t s) {
#if defined(_WIN32)
    if (s < 0) return;
    (void)closesocket((SOCKET)(uintptr_t)s);
#else
    (void)s;
#endif
}

