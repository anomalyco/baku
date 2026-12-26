/* Internal shared declarations for pure-Blood ba-daemon's C11 OS runtime.
 *
 * Layout:
 *   os_rt.c     - portable state & data structures shared once across all OSes
 *                 (TLS return/dlerror buffers, LE/BSL helpers, global slots,
 *                 atomics, mutex/cond wrappers, MPMC channel, byte box, KV map,
 *                 re-entrant callback trampolines, ct_eq, call_u64_fn0).
 *   os_posix.c  - POSIX (Linux / macOS) syscall adapter.
 *   os_win32.c  - Win32 / Winsock2 (Windows x64) syscall adapter.
 */
#ifndef BA_OS_RT_INTERNAL_H
#define BA_OS_RT_INTERNAL_H

#if defined(_WIN32)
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
#include <windows.h>
#else
#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#elif defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#endif
#include <pthread.h>
#include <time.h>
#endif

#include <errno.h>
#include <limits.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BA_OS_POLLIN_BIT   ((int16_t)1)
#define BA_OS_POLLOUT_BIT  ((int16_t)4)
#define BA_OS_POLLERR_BIT  ((int16_t)8)
#define BA_OS_STACK_PFDS   64
#define BA_OS_GLOBAL_SLOTS 64
#define BA_OS_THREAD_STACK (8u * 1024u * 1024u)

/* -------------------------------------------------------------------------
 * Thin cross-platform mutex & monotonic condvar primitives
 * ------------------------------------------------------------------------- */
#if defined(_WIN32)

typedef SRWLOCK ba_mtx_t;
typedef CONDITION_VARIABLE ba_cond_t;

static inline int ba_mtx_init(ba_mtx_t *m) {
    InitializeSRWLock(m);
    return 0;
}
static inline void ba_mtx_destroy(ba_mtx_t *m) { (void)m; }
static inline void ba_mtx_lock(ba_mtx_t *m) { AcquireSRWLockExclusive(m); }
static inline void ba_mtx_unlock(ba_mtx_t *m) { ReleaseSRWLockExclusive(m); }

static inline int ba_cond_init_mono(ba_cond_t *cv) {
    InitializeConditionVariable(cv);
    return 0;
}
static inline void ba_cond_destroy(ba_cond_t *cv) { (void)cv; }
static inline void ba_cond_wait(ba_cond_t *cv, ba_mtx_t *m) {
    (void)SleepConditionVariableSRW(cv, m, INFINITE, 0);
}
static inline int ba_cond_timedwait_rel_ns(ba_cond_t *cv, ba_mtx_t *m, uint64_t ns) {
    uint64_t ms = ns / 1000000ULL;
    if (ns > 0 && ms == 0) {
        ms = 1;
    } else if ((ns % 1000000ULL) != 0 && ms < (uint64_t)(INFINITE - 1u)) {
        ms++;
    }
    DWORD wait_ms = ms >= (uint64_t)(INFINITE - 1u) ? (DWORD)(INFINITE - 1u) : (DWORD)ms;
    if (SleepConditionVariableSRW(cv, m, wait_ms, 0)) {
        return 0;
    }
    DWORD err = GetLastError();
    return err == ERROR_TIMEOUT ? ETIMEDOUT : EINVAL;
}
static inline void ba_cond_signal(ba_cond_t *cv) { WakeConditionVariable(cv); }
static inline void ba_cond_broadcast(ba_cond_t *cv) { WakeAllConditionVariable(cv); }

#else /* POSIX */

typedef pthread_mutex_t ba_mtx_t;
typedef pthread_cond_t ba_cond_t;

static inline int ba_mtx_init(ba_mtx_t *m) { return pthread_mutex_init(m, NULL); }
static inline void ba_mtx_destroy(ba_mtx_t *m) { (void)pthread_mutex_destroy(m); }
static inline void ba_mtx_lock(ba_mtx_t *m) { (void)pthread_mutex_lock(m); }
static inline void ba_mtx_unlock(ba_mtx_t *m) { (void)pthread_mutex_unlock(m); }

static inline int ba_cond_init_mono(ba_cond_t *cv) {
#if defined(__APPLE__)
    return pthread_cond_init(cv, NULL);
#else
    pthread_condattr_t attr;
    int rc = pthread_condattr_init(&attr);
    if (rc != 0) {
        return rc;
    }
    rc = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    if (rc == 0) {
        rc = pthread_cond_init(cv, &attr);
    }
    (void)pthread_condattr_destroy(&attr);
    return rc;
#endif
}
static inline void ba_cond_destroy(ba_cond_t *cv) { (void)pthread_cond_destroy(cv); }
static inline void ba_cond_wait(ba_cond_t *cv, ba_mtx_t *m) {
    (void)pthread_cond_wait(cv, m);
}
static inline int ba_cond_timedwait_rel_ns(ba_cond_t *cv, ba_mtx_t *m, uint64_t ns) {
#if defined(__APPLE__)
    struct timespec rel;
    uint64_t secs = ns / 1000000000ULL;
    if (secs > 86400ULL * 365ULL) {
        secs = 86400ULL * 365ULL;
    }
    rel.tv_sec = (time_t)secs;
    rel.tv_nsec = (long)(ns % 1000000000ULL);
    return pthread_cond_timedwait_relative_np(cv, m, &rel);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return errno;
    }
    uint64_t add_sec = ns / 1000000000ULL;
    uint64_t add_nsec = ns % 1000000000ULL;
    if (add_sec > 86400ULL * 365ULL) {
        add_sec = 86400ULL * 365ULL;
    }
    uint64_t total_nsec = (uint64_t)ts.tv_nsec + add_nsec;
    ts.tv_sec += (time_t)(add_sec + total_nsec / 1000000000ULL);
    ts.tv_nsec = (long)(total_nsec % 1000000000ULL);
    return pthread_cond_timedwait(cv, m, &ts);
#endif
}
static inline void ba_cond_signal(ba_cond_t *cv) { (void)pthread_cond_signal(cv); }
static inline void ba_cond_broadcast(ba_cond_t *cv) { (void)pthread_cond_broadcast(cv); }

#endif /* _WIN32 */

/* -------------------------------------------------------------------------
 * Shared TLS / helper declarations (implemented in os_rt.c)
 * ------------------------------------------------------------------------- */
typedef struct ba_tls_buf {
    uint8_t *data;
    size_t len;
    size_t cap;
    uint32_t tag;
    uint64_t id;
    uint64_t aux;
    char *dlerr;
    size_t dlerr_len;
} ba_tls_buf_t;

typedef void (*ba_thread_entry_fn)(uint32_t, uint64_t);

void ba_os_set_errno(int err);
int32_t ba_os_last_errno(void);
ba_tls_buf_t *ba_os_tls_get(int create);
int ba_os_tls_set(const uint8_t *ptr, size_t len, uint32_t tag, uint64_t id, uint64_t aux);
int ba_os_tls_adopt(uint8_t *owned, size_t len, uint32_t tag, uint64_t id, uint64_t aux);
void ba_os_tls_save_dlerr(const char *msg);
uint64_t ba_os_get_thread_entry(void);

char *ba_os_dup_cstr(const uint8_t *s, size_t len, int allow_empty);
void ba_os_free_strv(char **v, size_t n);
char **ba_os_parse_bsl_cstrs(const uint8_t *bsl, size_t bsl_len, size_t *out_count);

static inline void os_put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xffU);
    dst[1] = (uint8_t)((v >> 8) & 0xffU);
    dst[2] = (uint8_t)((v >> 16) & 0xffU);
    dst[3] = (uint8_t)((v >> 24) & 0xffU);
}

static inline uint32_t os_get_u32_le(const uint8_t *src) {
    return (uint32_t)src[0]
        | ((uint32_t)src[1] << 8)
        | ((uint32_t)src[2] << 16)
        | ((uint32_t)src[3] << 24);
}

static inline void os_put_u64_le(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xffU);
    dst[1] = (uint8_t)((v >> 8) & 0xffU);
    dst[2] = (uint8_t)((v >> 16) & 0xffU);
    dst[3] = (uint8_t)((v >> 24) & 0xffU);
    dst[4] = (uint8_t)((v >> 32) & 0xffU);
    dst[5] = (uint8_t)((v >> 40) & 0xffU);
    dst[6] = (uint8_t)((v >> 48) & 0xffU);
    dst[7] = (uint8_t)((v >> 56) & 0xffU);
}

/* Cross-TU public declarations referenced by os_rt.c / adapters */
uint64_t ba_os_monotonic_ns(void);
uint64_t ba_os_realtime_ns(void);
uint64_t ba_os_random_u64(void);
uint32_t ba_os_getpid(void);
int32_t ba_os_signal_received(void);
int32_t ba_os_mkdir_parent_0700(const uint8_t *path, size_t path_len);
int32_t ba_os_unlink(const uint8_t *path, size_t path_len);
int32_t ba_os_set_cloexec(int32_t fd, int32_t on);
int32_t ba_os_set_blocking(int32_t fd, int32_t blocking);

static inline uint64_t os_now_ms(void) {
    return ba_os_monotonic_ns() / 1000000ULL;
}

static inline int os_remaining_ms(int32_t timeout_ms, uint64_t deadline_ms) {
    if (timeout_ms < 0) {
        return -1;
    }
    if (timeout_ms == 0) {
        return 0;
    }
    uint64_t now = os_now_ms();
    if (now >= deadline_ms) {
        return 0;
    }
    uint64_t rem = deadline_ms - now;
    if (rem > (uint64_t)INT_MAX) {
        return INT_MAX;
    }
    return (int)rem;
}

#endif /* BA_OS_RT_INTERNAL_H */
