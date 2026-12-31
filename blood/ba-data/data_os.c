/*
 * Minimal portable C11 OS/ABI glue for pure-Blood ba_data.
 * Provides:
 *   - 16 atomic u64 singleton slots (for std.hot handle-table roots)
 *   - monotonic atomic u64 ID generator (backing_id / overlay_id / dna_id)
 *   - short spin/yield helper for std.hot BUSY retries
 *   - raw pointer extraction for pinned immutable Blood slices
 *   - re-entrant TLS callback-response stack for invoking Rust callbacks
 * Zero business logic, zero fixed buffer caps, zero arbitrary timeouts.
 */
#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#include <stdatomic.h>
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BA_DOS_SLOTS 16u

#ifdef _WIN32
static volatile LONG64 g_slots[BA_DOS_SLOTS];
static volatile LONG64 g_next_id = 1;

uint64_t ba_dos_slot_get(uint32_t idx) {
    if (idx >= BA_DOS_SLOTS) return 0u;
    return (uint64_t)InterlockedCompareExchange64(&g_slots[idx], 0, 0);
}

int32_t ba_dos_slot_cas(uint32_t idx, uint64_t expected, uint64_t desired) {
    if (idx >= BA_DOS_SLOTS) return 0;
    LONG64 prev = InterlockedCompareExchange64(
        &g_slots[idx], (LONG64)desired, (LONG64)expected);
    return ((uint64_t)prev == expected) ? 1 : 0;
}

uint64_t ba_dos_next_id(void) {
    LONG64 v = InterlockedIncrement64(&g_next_id);
    return (uint64_t)v;
}

void ba_dos_yield(void) {
    SwitchToThread();
}
#else
static _Atomic uint64_t g_slots[BA_DOS_SLOTS];
static _Atomic uint64_t g_next_id = 1u;

uint64_t ba_dos_slot_get(uint32_t idx) {
    if (idx >= BA_DOS_SLOTS) return 0u;
    return atomic_load_explicit(&g_slots[idx], memory_order_acquire);
}

int32_t ba_dos_slot_cas(uint32_t idx, uint64_t expected, uint64_t desired) {
    if (idx >= BA_DOS_SLOTS) return 0;
    uint64_t exp = expected;
    return atomic_compare_exchange_strong_explicit(
        &g_slots[idx], &exp, desired,
        memory_order_acq_rel, memory_order_acquire) ? 1 : 0;
}

uint64_t ba_dos_next_id(void) {
    return atomic_fetch_add_explicit(&g_next_id, 1u, memory_order_relaxed);
}

void ba_dos_yield(void) {
    (void)sched_yield();
}
#endif

uint64_t ba_dos_slice_ptr(const uint8_t *ptr, size_t len) {
    if (len == 0u || ptr == NULL) return 0u;
    return (uint64_t)(uintptr_t)ptr;
}

/* Re-entrant TLS stack for synchronous Rust callback responses. */
typedef void (*ba_dos_write_fn)(uint64_t ctx, const uint8_t *ptr, size_t len);
typedef int32_t (*ba_dos_rust_cb_fn)(
    uint64_t cb_ctx,
    uint32_t kind,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_dos_write_fn out_fn,
    uint64_t out_ctx);

typedef struct ba_dos_cb_frame {
    uint8_t *buf;
    size_t len;
    size_t cap;
    int oom;
    struct ba_dos_cb_frame *prev;
} ba_dos_cb_frame;

static _Thread_local ba_dos_cb_frame *g_cb_top = NULL;

static void ba_dos_cb_sink(uint64_t ctx, const uint8_t *ptr, size_t len) {
    ba_dos_cb_frame *f = (ba_dos_cb_frame *)(uintptr_t)ctx;
    if (!f || f->oom || len == 0u || !ptr) return;
    if (len > SIZE_MAX - f->len) {
        f->oom = 1;
        return;
    }
    size_t need = f->len + len;
    if (need > f->cap) {
        size_t ncap = f->cap == 0u ? 256u : f->cap;
        while (ncap < need) {
            if (ncap > SIZE_MAX / 2u) {
                ncap = need;
                break;
            }
            ncap *= 2u;
        }
        uint8_t *nb = (uint8_t *)realloc(f->buf, ncap);
        if (!nb) {
            f->oom = 1;
            return;
        }
        f->buf = nb;
        f->cap = ncap;
    }
    memcpy(f->buf + f->len, ptr, len);
    f->len = need;
}

/*
 * Pushes a response frame, invokes the Rust callback, and leaves the frame on
 * top of the TLS stack for ba_dos_cb_out_len / ba_dos_cb_out_copy / ba_dos_cb_out_pop.
 * Caller MUST call ba_dos_cb_out_pop() whenever this returns != -32768.
 */
int32_t ba_dos_invoke_rust_cb(
    uint64_t cb_fp,
    uint64_t cb_ctx,
    uint32_t kind,
    const uint8_t *in_ptr,
    size_t in_len) {
    if (cb_fp == 0u) return -32768;
    ba_dos_cb_frame *f = (ba_dos_cb_frame *)calloc(1u, sizeof(ba_dos_cb_frame));
    if (!f) return -32768;
    f->prev = g_cb_top;
    g_cb_top = f;

    uintptr_t raw = (uintptr_t)cb_fp;
    ba_dos_rust_cb_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));
    int32_t rc = fn(cb_ctx, kind, in_len > 0u ? in_ptr : NULL, in_len,
                    ba_dos_cb_sink, (uint64_t)(uintptr_t)f);
    if (f->oom) {
        return -32767;
    }
    return rc;
}

uint64_t ba_dos_cb_out_len(void) {
    return g_cb_top ? (uint64_t)g_cb_top->len : 0u;
}

uint64_t ba_dos_cb_out_copy(uint8_t *dst, size_t dst_len) {
    if (!g_cb_top || !dst || dst_len == 0u || g_cb_top->len == 0u || !g_cb_top->buf) {
        return 0u;
    }
    size_t n = g_cb_top->len < dst_len ? g_cb_top->len : dst_len;
    memcpy(dst, g_cb_top->buf, n);
    return (uint64_t)n;
}

void ba_dos_cb_out_pop(void) {
    ba_dos_cb_frame *f = g_cb_top;
    if (!f) return;
    g_cb_top = f->prev;
    free(f->buf);
    free(f);
}

/* Direct write_out trampoline so callers never need std.Unsafe in every helper. */
void ba_dos_write_out(uint64_t write_fp, uint64_t write_ctx, const uint8_t *ptr, size_t len) {
    if (write_fp == 0u || len == 0u || !ptr) return;
    uintptr_t raw = (uintptr_t)write_fp;
    ba_dos_write_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));
    fn(write_ctx, ptr, len);
}

/* Direct hair texture sampler callback: returns packed (exist_bits | (len_bits << 32)). */
typedef uint64_t (*ba_dos_hair_sample_fn)(
    uint64_t ctx, uint64_t face, float u0, float u1, float u2, float u3);

uint64_t ba_dos_call_hair_sampler(
    uint64_t fp, uint64_t ctx, uint64_t face,
    float u0, float u1, float u2, float u3) {
    if (fp == 0u) return 0x3f8000003f800000ULL; /* (1.0f, 1.0f) */
    uintptr_t raw = (uintptr_t)fp;
    ba_dos_hair_sample_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));
    return fn(ctx, face, u0, u1, u2, u3);
}