/* Pure OS, threading, synchronization, socket, SHM, file, and process
 * primitives for pure-Blood ba-daemon. Zero daemon business logic.
 * Strict C11 (-std=c11 -Wall -Wextra -Werror -Wpedantic), portable across
 * Linux x86-64 (clang/glibc) and macOS arm64 (Apple clang/Darwin). */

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

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach/mach.h>
#include <spawn.h>
#elif defined(__linux__)
#include <sys/prctl.h>
#include <sys/syscall.h>
extern char **environ;
#else
extern char **environ;
#endif

#define BA_OS_POLLIN_BIT   ((int16_t)1)
#define BA_OS_POLLOUT_BIT  ((int16_t)4)
#define BA_OS_POLLERR_BIT  ((int16_t)8)
#define BA_OS_STACK_PFDS   64
#define BA_OS_GLOBAL_SLOTS 64
#define BA_OS_THREAD_STACK (8u * 1024u * 1024u)
#define BA_OS_ATFORK_SLOTS 32

static char **os_get_environ(void) {
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

/* =========================================================================
 * 1. Thread-local return buffer, dlerror buffer, and errno
 * ========================================================================= */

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

static _Thread_local int g_last_errno = 0;
static _Thread_local ba_tls_buf_t *g_tls_ptr = NULL;
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tls_key;

static void os_tls_destroy(void *raw) {
    ba_tls_buf_t *t = (ba_tls_buf_t *)raw;
    g_tls_ptr = NULL;
    if (!t) {
        return;
    }
    free(t->data);
    free(t->dlerr);
    free(t);
}

static void os_tls_init_key(void) {
    (void)pthread_key_create(&g_tls_key, os_tls_destroy);
}

static ba_tls_buf_t *os_tls_get(int create) {
    if (g_tls_ptr) {
        return g_tls_ptr;
    }
    if (!create) {
        return NULL;
    }
    (void)pthread_once(&g_tls_once, os_tls_init_key);
    ba_tls_buf_t *t = (ba_tls_buf_t *)calloc(1, sizeof(ba_tls_buf_t));
    if (!t) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    if (pthread_setspecific(g_tls_key, t) != 0) {
        free(t);
        g_last_errno = ENOMEM;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}

static int os_tls_set(
    const uint8_t *ptr,
    size_t len,
    uint32_t tag,
    uint64_t id,
    uint64_t aux
) {
    ba_tls_buf_t *t = os_tls_get(1);
    if (!t) {
        return -1;
    }
    if (len > t->cap) {
        size_t next_cap = t->cap == 0 ? 64 : t->cap;
        while (next_cap < len) {
            if (next_cap > SIZE_MAX / 2) {
                next_cap = len;
                break;
            }
            next_cap *= 2;
        }
        uint8_t *grown = (uint8_t *)realloc(t->data, next_cap);
        if (!grown) {
            g_last_errno = ENOMEM;
            return -1;
        }
        t->data = grown;
        t->cap = next_cap;
    }
    if (len > 0 && ptr) {
        memcpy(t->data, ptr, len);
    }
    t->len = len;
    t->tag = tag;
    t->id = id;
    t->aux = aux;
    return 0;
}

static int os_tls_adopt(
    uint8_t *owned,
    size_t len,
    uint32_t tag,
    uint64_t id,
    uint64_t aux
) {
    ba_tls_buf_t *t = os_tls_get(1);
    if (!t) {
        free(owned);
        return -1;
    }
    free(t->data);
    t->data = owned;
    t->len = len;
    t->cap = owned ? len : 0;
    t->tag = tag;
    t->id = id;
    t->aux = aux;
    return 0;
}

static void os_tls_save_dlerr(const char *msg) {
    ba_tls_buf_t *t = os_tls_get(msg != NULL);
    if (!t) {
        return;
    }
    free(t->dlerr);
    t->dlerr = NULL;
    t->dlerr_len = 0;
    if (msg) {
        size_t n = strlen(msg);
        char *copy = (char *)malloc(n + 1);
        if (copy) {
            memcpy(copy, msg, n + 1);
            t->dlerr = copy;
            t->dlerr_len = n;
        }
    }
}

uint64_t ba_os_tls_len(void) {
    ba_tls_buf_t *t = os_tls_get(0);
    return t ? (uint64_t)t->len : 0;
}

uint64_t ba_os_tls_copy(uint8_t *dst, size_t dst_len) {
    ba_tls_buf_t *t = os_tls_get(0);
    if (!t || !dst || dst_len == 0 || t->len == 0) {
        return 0;
    }
    size_t n = t->len < dst_len ? t->len : dst_len;
    memcpy(dst, t->data, n);
    return (uint64_t)n;
}

uint32_t ba_os_tls_tag(void) {
    ba_tls_buf_t *t = os_tls_get(0);
    return t ? t->tag : 0;
}

uint64_t ba_os_tls_id(void) {
    ba_tls_buf_t *t = os_tls_get(0);
    return t ? t->id : 0;
}

uint64_t ba_os_tls_aux(void) {
    ba_tls_buf_t *t = os_tls_get(0);
    return t ? t->aux : 0;
}

int32_t ba_os_last_errno(void) {
    return (int32_t)g_last_errno;
}

/* =========================================================================
 * 2. Small internal helpers (LE encoding, cstring dup, time, random)
 * ========================================================================= */

static void os_put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xffU);
    dst[1] = (uint8_t)((v >> 8) & 0xffU);
    dst[2] = (uint8_t)((v >> 16) & 0xffU);
    dst[3] = (uint8_t)((v >> 24) & 0xffU);
}

static uint32_t os_get_u32_le(const uint8_t *src) {
    return (uint32_t)src[0]
        | ((uint32_t)src[1] << 8)
        | ((uint32_t)src[2] << 16)
        | ((uint32_t)src[3] << 24);
}

static void os_put_u64_le(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xffU);
    dst[1] = (uint8_t)((v >> 8) & 0xffU);
    dst[2] = (uint8_t)((v >> 16) & 0xffU);
    dst[3] = (uint8_t)((v >> 24) & 0xffU);
    dst[4] = (uint8_t)((v >> 32) & 0xffU);
    dst[5] = (uint8_t)((v >> 40) & 0xffU);
    dst[6] = (uint8_t)((v >> 48) & 0xffU);
    dst[7] = (uint8_t)((v >> 56) & 0xffU);
}

static char *os_dup_cstr(const uint8_t *s, size_t len, int allow_empty) {
    if (len == 0) {
        if (!allow_empty) {
            g_last_errno = EINVAL;
            return NULL;
        }
        char *empty = (char *)malloc(1);
        if (!empty) {
            g_last_errno = ENOMEM;
            return NULL;
        }
        empty[0] = '\0';
        return empty;
    }
    if (!s || memchr(s, '\0', len) != NULL) {
        g_last_errno = EINVAL;
        return NULL;
    }
    if (len == SIZE_MAX) {
        g_last_errno = ENAMETOOLONG;
        return NULL;
    }
    char *copy = (char *)malloc(len + 1);
    if (!copy) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    memcpy(copy, s, len);
    copy[len] = '\0';
    return copy;
}

uint64_t ba_os_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t ba_os_realtime_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return 0;
    }
    if (ts.tv_sec < 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t os_now_ms(void) {
    return ba_os_monotonic_ns() / 1000000ULL;
}

static int os_remaining_ms(int32_t timeout_ms, uint64_t deadline_ms) {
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

uint64_t ba_os_random_u64(void) {
    uint64_t v = 0;
#if defined(__APPLE__)
    arc4random_buf(&v, sizeof(v));
    return v;
#else
    if (getentropy(&v, sizeof(v)) == 0) {
        return v;
    }
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        size_t got = 0;
        uint8_t *p = (uint8_t *)&v;
        while (got < sizeof(v)) {
            ssize_t r = read(fd, p + got, sizeof(v) - got);
            if (r > 0) {
                got += (size_t)r;
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        (void)close(fd);
        if (got == sizeof(v)) {
            return v;
        }
    }
    static _Atomic uint64_t fallback_ctr = 0x9e3779b97f4a7c15ULL;
    uint64_t c = atomic_fetch_add_explicit(&fallback_ctr, 0x9e3779b97f4a7c15ULL, memory_order_relaxed);
    v = ba_os_monotonic_ns() ^ ba_os_realtime_ns() ^ ((uint64_t)getpid() << 32) ^ c;
    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 27;
    v *= 0x94d049bb133111ebULL;
    v ^= v >> 31;
    return v;
#endif
}

/* =========================================================================
 * 3. Global atomic slots (64 slots)
 * ========================================================================= */

static _Atomic uint64_t g_slots[BA_OS_GLOBAL_SLOTS];

void ba_os_global_set(uint32_t slot, uint64_t val) {
    if (slot < BA_OS_GLOBAL_SLOTS) {
        atomic_store_explicit(&g_slots[slot], val, memory_order_seq_cst);
    }
}

uint64_t ba_os_global_get(uint32_t slot) {
    if (slot < BA_OS_GLOBAL_SLOTS) {
        return atomic_load_explicit(&g_slots[slot], memory_order_seq_cst);
    }
    return 0;
}

/* =========================================================================
 * 4. Real OS threads (pthread), sleep, pid, RSS
 * ========================================================================= */

typedef void (*ba_thread_entry_fn)(uint32_t, uint64_t);
static _Atomic uint64_t g_thread_entry = 0;

typedef struct ba_thread_start {
    uint32_t kind;
    uint64_t arg;
    ba_thread_entry_fn fn;
} ba_thread_start_t;

typedef struct ba_thread_handle {
    pthread_t tid;
} ba_thread_handle_t;

void ba_os_set_thread_entry(uint64_t fn_addr) {
    atomic_store_explicit(&g_thread_entry, fn_addr, memory_order_seq_cst);
}

static void *os_thread_bootstrap(void *raw) {
    ba_thread_start_t *st = (ba_thread_start_t *)raw;
    uint32_t kind = st->kind;
    uint64_t arg = st->arg;
    ba_thread_entry_fn fn = st->fn;
    free(st);
    if (fn) {
        fn(kind, arg);
    }
    return NULL;
}

uint64_t ba_os_thread_spawn(uint32_t kind, uint64_t arg, int32_t detached) {
    uint64_t addr = atomic_load_explicit(&g_thread_entry, memory_order_seq_cst);
    if (addr == 0) {
        g_last_errno = EINVAL;
        return 0;
    }
    uintptr_t raw_addr = (uintptr_t)addr;
    ba_thread_entry_fn fn = NULL;
    _Static_assert(sizeof(fn) == sizeof(raw_addr), "function pointer size mismatch");
    memcpy(&fn, &raw_addr, sizeof(fn));

    ba_thread_start_t *st = (ba_thread_start_t *)malloc(sizeof(ba_thread_start_t));
    if (!st) {
        g_last_errno = ENOMEM;
        return 0;
    }
    st->kind = kind;
    st->arg = arg;
    st->fn = fn;

    ba_thread_handle_t *handle = NULL;
    if (!detached) {
        handle = (ba_thread_handle_t *)malloc(sizeof(ba_thread_handle_t));
        if (!handle) {
            free(st);
            g_last_errno = ENOMEM;
            return 0;
        }
    }

    pthread_attr_t attr;
    int rc = pthread_attr_init(&attr);
    if (rc != 0) {
        free(handle);
        free(st);
        g_last_errno = rc;
        return 0;
    }
    (void)pthread_attr_setstacksize(&attr, (size_t)BA_OS_THREAD_STACK);
    if (detached) {
        (void)pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    }

    pthread_t tid;
    rc = pthread_create(&tid, &attr, os_thread_bootstrap, st);
    (void)pthread_attr_destroy(&attr);
    if (rc != 0) {
        free(handle);
        free(st);
        g_last_errno = rc;
        return 0;
    }

    if (detached) {
        return 1;
    }
    handle->tid = tid;
    return (uint64_t)(uintptr_t)handle;
}

int32_t ba_os_thread_join(uint64_t handle) {
    if (handle == 0 || handle == 1) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_thread_handle_t *h = (ba_thread_handle_t *)(uintptr_t)handle;
    int rc = pthread_join(h->tid, NULL);
    free(h);
    if (rc != 0) {
        g_last_errno = rc;
        return -1;
    }
    return 0;
}

void ba_os_sleep_ms(uint64_t ms) {
    if (ms == 0) {
        return;
    }
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000ULL);
    req.tv_nsec = (long)((ms % 1000ULL) * 1000000ULL);
    struct timespec rem;
    while (nanosleep(&req, &rem) != 0) {
        if (errno != EINTR) {
            break;
        }
        req = rem;
    }
}

uint32_t ba_os_getpid(void) {
    return (uint32_t)getpid();
}

uint64_t ba_os_rss_bytes(void) {
#if defined(__APPLE__)
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) {
        return 0;
    }
    return (uint64_t)info.resident_size;
#elif defined(__linux__)
    int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return 0;
    }
    char buf[128];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    (void)close(fd);
    if (n <= 0) {
        return 0;
    }
    buf[n] = '\0';
    unsigned long long total_pages = 0;
    unsigned long long rss_pages = 0;
    if (sscanf(buf, "%llu %llu", &total_pages, &rss_pages) != 2) {
        return 0;
    }
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        page_size = 4096;
    }
    return (uint64_t)rss_pages * (uint64_t)page_size;
#else
    return 0;
#endif
}

/* =========================================================================
 * 5. Atomics (u64 and refcounted u32 for cancel_ptr)
 * ========================================================================= */

typedef struct ba_atomic64 {
    _Atomic uint64_t v;
} ba_atomic64_t;

uint64_t ba_os_atomic_new(uint64_t init) {
    ba_atomic64_t *a = (ba_atomic64_t *)malloc(sizeof(ba_atomic64_t));
    if (!a) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&a->v, init);
    return (uint64_t)(uintptr_t)a;
}

uint64_t ba_os_atomic_load(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_load_explicit(&a->v, memory_order_seq_cst);
}

void ba_os_atomic_store(uint64_t h, uint64_t val) {
    if (!h) {
        return;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    atomic_store_explicit(&a->v, val, memory_order_seq_cst);
}

uint64_t ba_os_atomic_add(uint64_t h, uint64_t delta) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_fetch_add_explicit(&a->v, delta, memory_order_seq_cst);
}

uint64_t ba_os_atomic_sub(uint64_t h, uint64_t delta) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_fetch_sub_explicit(&a->v, delta, memory_order_seq_cst);
}

int32_t ba_os_atomic_cas(uint64_t h, uint64_t expected, uint64_t desired) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    uint64_t exp = expected;
    return atomic_compare_exchange_strong_explicit(
        &a->v, &exp, desired, memory_order_seq_cst, memory_order_seq_cst
    ) ? 1 : 0;
}

uint64_t ba_os_atomic_swap(uint64_t h, uint64_t desired) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_exchange_explicit(&a->v, desired, memory_order_seq_cst);
}

void ba_os_atomic_free(uint64_t h) {
    if (h) {
        free((void *)(uintptr_t)h);
    }
}

typedef struct ba_atomic32 {
    _Atomic uint64_t refs;
    _Atomic uint32_t v;
} ba_atomic32_t;

uint64_t ba_os_atomic32_new(uint32_t init) {
    ba_atomic32_t *a = (ba_atomic32_t *)malloc(sizeof(ba_atomic32_t));
    if (!a) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&a->refs, 1);
    atomic_init(&a->v, init);
    return (uint64_t)(uintptr_t)a;
}

uint64_t ba_os_atomic32_ptr(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    return (uint64_t)(uintptr_t)&a->v;
}

uint32_t ba_os_atomic32_load(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    return atomic_load_explicit(&a->v, memory_order_seq_cst);
}

void ba_os_atomic32_store(uint64_t h, uint32_t val) {
    if (!h) {
        return;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    atomic_store_explicit(&a->v, val, memory_order_seq_cst);
}

void ba_os_atomic32_retain(uint64_t h) {
    if (!h) {
        return;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    (void)atomic_fetch_add_explicit(&a->refs, 1, memory_order_relaxed);
}

void ba_os_atomic32_release(uint64_t h) {
    if (!h) {
        return;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    if (atomic_fetch_sub_explicit(&a->refs, 1, memory_order_acq_rel) == 1) {
        free(a);
    }
}

/* =========================================================================
 * 6. Mutex & Condvar (monotonic)
 * ========================================================================= */

static int os_cond_init_mono(pthread_cond_t *cv) {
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

static int os_cond_timedwait_rel_ns(pthread_cond_t *cv, pthread_mutex_t *mtx, uint64_t ns) {
#if defined(__APPLE__)
    struct timespec rel;
    uint64_t secs = ns / 1000000000ULL;
    if (secs > 86400ULL * 365ULL) {
        secs = 86400ULL * 365ULL;
    }
    rel.tv_sec = (time_t)secs;
    rel.tv_nsec = (long)(ns % 1000000000ULL);
    return pthread_cond_timedwait_relative_np(cv, mtx, &rel);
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
    return pthread_cond_timedwait(cv, mtx, &ts);
#endif
}

uint64_t ba_os_mutex_new(void) {
    pthread_mutex_t *m = (pthread_mutex_t *)malloc(sizeof(pthread_mutex_t));
    if (!m) {
        g_last_errno = ENOMEM;
        return 0;
    }
    int rc = pthread_mutex_init(m, NULL);
    if (rc != 0) {
        free(m);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)m;
}

void ba_os_mutex_lock(uint64_t h) {
    if (h) {
        (void)pthread_mutex_lock((pthread_mutex_t *)(uintptr_t)h);
    }
}

int32_t ba_os_mutex_trylock(uint64_t h) {
    if (!h) {
        g_last_errno = EINVAL;
        return -1;
    }
    int rc = pthread_mutex_trylock((pthread_mutex_t *)(uintptr_t)h);
    if (rc == 0) {
        return 0;
    }
    if (rc == EBUSY) {
        return 1;
    }
    g_last_errno = rc;
    return -1;
}

void ba_os_mutex_unlock(uint64_t h) {
    if (h) {
        (void)pthread_mutex_unlock((pthread_mutex_t *)(uintptr_t)h);
    }
}

void ba_os_mutex_free(uint64_t h) {
    if (h) {
        pthread_mutex_t *m = (pthread_mutex_t *)(uintptr_t)h;
        (void)pthread_mutex_destroy(m);
        free(m);
    }
}

uint64_t ba_os_cond_new(void) {
    pthread_cond_t *c = (pthread_cond_t *)malloc(sizeof(pthread_cond_t));
    if (!c) {
        g_last_errno = ENOMEM;
        return 0;
    }
    int rc = os_cond_init_mono(c);
    if (rc != 0) {
        free(c);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)c;
}

void ba_os_cond_wait(uint64_t c, uint64_t m) {
    if (c && m) {
        (void)pthread_cond_wait(
            (pthread_cond_t *)(uintptr_t)c,
            (pthread_mutex_t *)(uintptr_t)m
        );
    }
}

int32_t ba_os_cond_timedwait_ms(uint64_t c, uint64_t m, uint64_t ms) {
    if (!c || !m) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint64_t ns = ms > (UINT64_MAX / 1000000ULL) ? UINT64_MAX : ms * 1000000ULL;
    int rc = os_cond_timedwait_rel_ns(
        (pthread_cond_t *)(uintptr_t)c,
        (pthread_mutex_t *)(uintptr_t)m,
        ns
    );
    if (rc == 0) {
        return 0;
    }
    if (rc == ETIMEDOUT) {
        return 1;
    }
    g_last_errno = rc;
    return -1;
}

void ba_os_cond_signal(uint64_t c) {
    if (c) {
        (void)pthread_cond_signal((pthread_cond_t *)(uintptr_t)c);
    }
}

void ba_os_cond_broadcast(uint64_t c) {
    if (c) {
        (void)pthread_cond_broadcast((pthread_cond_t *)(uintptr_t)c);
    }
}

void ba_os_cond_free(uint64_t c) {
    if (c) {
        pthread_cond_t *cv = (pthread_cond_t *)(uintptr_t)c;
        (void)pthread_cond_destroy(cv);
        free(cv);
    }
}

/* =========================================================================
 * 7. Refcounted MPMC FIFO Channel
 * ========================================================================= */

typedef struct ba_chan_node {
    struct ba_chan_node *next;
    uint32_t tag;
    uint64_t id;
    uint64_t aux;
    uint8_t *data;
    size_t len;
} ba_chan_node_t;

typedef struct ba_chan {
    _Atomic uint64_t refs;
    pthread_mutex_t mtx;
    pthread_cond_t cv;
    ba_chan_node_t *head;
    ba_chan_node_t *tail;
    uint64_t count;
    int closed;
} ba_chan_t;

uint64_t ba_os_chan_new(void) {
    ba_chan_t *ch = (ba_chan_t *)calloc(1, sizeof(ba_chan_t));
    if (!ch) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&ch->refs, 1);
    int rc = pthread_mutex_init(&ch->mtx, NULL);
    if (rc != 0) {
        free(ch);
        g_last_errno = rc;
        return 0;
    }
    rc = os_cond_init_mono(&ch->cv);
    if (rc != 0) {
        (void)pthread_mutex_destroy(&ch->mtx);
        free(ch);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)ch;
}

void ba_os_chan_retain(uint64_t h) {
    if (!h) {
        return;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)atomic_fetch_add_explicit(&ch->refs, 1, memory_order_relaxed);
}

void ba_os_chan_release(uint64_t h) {
    if (!h) {
        return;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    if (atomic_fetch_sub_explicit(&ch->refs, 1, memory_order_acq_rel) == 1) {
        ba_chan_node_t *cur = ch->head;
        while (cur) {
            ba_chan_node_t *next = cur->next;
            free(cur->data);
            free(cur);
            cur = next;
        }
        (void)pthread_cond_destroy(&ch->cv);
        (void)pthread_mutex_destroy(&ch->mtx);
        free(ch);
    }
}

void ba_os_chan_close(uint64_t h) {
    if (!h) {
        return;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&ch->mtx);
    ch->closed = 1;
    (void)pthread_cond_broadcast(&ch->cv);
    (void)pthread_mutex_unlock(&ch->mtx);
}

int32_t ba_os_chan_is_closed(uint64_t h) {
    if (!h) {
        return 1;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&ch->mtx);
    int closed = ch->closed;
    (void)pthread_mutex_unlock(&ch->mtx);
    return closed ? 1 : 0;
}

uint64_t ba_os_chan_len(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&ch->mtx);
    uint64_t n = ch->count;
    (void)pthread_mutex_unlock(&ch->mtx);
    return n;
}

int32_t ba_os_chan_send(
    uint64_t h,
    uint32_t tag,
    uint64_t id,
    uint64_t aux,
    const uint8_t *ptr,
    size_t len
) {
    if (!h || (len > 0 && !ptr)) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_chan_node_t *node = (ba_chan_node_t *)malloc(sizeof(ba_chan_node_t));
    if (!node) {
        g_last_errno = ENOMEM;
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            free(node);
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(copy, ptr, len);
    }
    node->next = NULL;
    node->tag = tag;
    node->id = id;
    node->aux = aux;
    node->data = copy;
    node->len = len;

    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&ch->mtx);
    if (ch->closed) {
        (void)pthread_mutex_unlock(&ch->mtx);
        free(copy);
        free(node);
        return 1;
    }
    if (ch->tail) {
        ch->tail->next = node;
    } else {
        ch->head = node;
    }
    ch->tail = node;
    ch->count++;
    (void)pthread_cond_signal(&ch->cv);
    (void)pthread_mutex_unlock(&ch->mtx);
    return 0;
}

static int32_t os_chan_pop_locked(ba_chan_t *ch) {
    ba_chan_node_t *node = ch->head;
    ch->head = node->next;
    if (!ch->head) {
        ch->tail = NULL;
    }
    ch->count--;
    (void)pthread_mutex_unlock(&ch->mtx);

    int rc = os_tls_adopt(node->data, node->len, node->tag, node->id, node->aux);
    free(node);
    return rc == 0 ? 0 : -1;
}

int32_t ba_os_chan_try_recv(uint64_t h) {
    if (!h) {
        return 2;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&ch->mtx);
    if (ch->head) {
        return os_chan_pop_locked(ch);
    }
    int closed = ch->closed;
    (void)pthread_mutex_unlock(&ch->mtx);
    return closed ? 2 : 1;
}

int32_t ba_os_chan_recv_timeout_ms(uint64_t h, int64_t ms) {
    if (!h) {
        return 2;
    }
    if (ms == 0) {
        return ba_os_chan_try_recv(h);
    }
    uint64_t deadline_ns = 0;
    if (ms > 0) {
        uint64_t now = ba_os_monotonic_ns();
        uint64_t dur = (uint64_t)ms;
        uint64_t dur_ns = dur > (UINT64_MAX / 1000000ULL) ? UINT64_MAX : dur * 1000000ULL;
        deadline_ns = (UINT64_MAX - now < dur_ns) ? UINT64_MAX : now + dur_ns;
    }

    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&ch->mtx);
    while (!ch->head) {
        if (ch->closed) {
            (void)pthread_mutex_unlock(&ch->mtx);
            return 2;
        }
        if (ms < 0) {
            (void)pthread_cond_wait(&ch->cv, &ch->mtx);
        } else {
            uint64_t now = ba_os_monotonic_ns();
            if (now >= deadline_ns) {
                (void)pthread_mutex_unlock(&ch->mtx);
                return 1;
            }
            int rc = os_cond_timedwait_rel_ns(&ch->cv, &ch->mtx, deadline_ns - now);
            if (rc == ETIMEDOUT) {
                if (ch->head) {
                    break;
                }
                int closed = ch->closed;
                (void)pthread_mutex_unlock(&ch->mtx);
                return closed ? 2 : 1;
            }
        }
    }
    return os_chan_pop_locked(ch);
}

/* =========================================================================
 * 8. Mutex-protected Byte Box
 * ========================================================================= */

typedef struct ba_box {
    _Atomic uint64_t refs;
    pthread_mutex_t mtx;
    uint8_t *data;
    size_t len;
} ba_box_t;

uint64_t ba_os_box_new(void) {
    ba_box_t *b = (ba_box_t *)calloc(1, sizeof(ba_box_t));
    if (!b) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&b->refs, 1);
    int rc = pthread_mutex_init(&b->mtx, NULL);
    if (rc != 0) {
        free(b);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)b;
}

void ba_os_box_retain(uint64_t h) {
    if (!h) {
        return;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    (void)atomic_fetch_add_explicit(&b->refs, 1, memory_order_relaxed);
}

void ba_os_box_release(uint64_t h) {
    if (!h) {
        return;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    if (atomic_fetch_sub_explicit(&b->refs, 1, memory_order_acq_rel) == 1) {
        free(b->data);
        (void)pthread_mutex_destroy(&b->mtx);
        free(b);
    }
}

int32_t ba_os_box_set(uint64_t h, const uint8_t *ptr, size_t len) {
    if (!h || (len > 0 && !ptr)) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(copy, ptr, len);
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&b->mtx);
    uint8_t *old = b->data;
    b->data = copy;
    b->len = len;
    (void)pthread_mutex_unlock(&b->mtx);
    free(old);
    return 0;
}

int64_t ba_os_box_get(uint64_t h) {
    if (!h) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&b->mtx);
    size_t len = b->len;
    int rc = os_tls_set(b->data, len, 0, 0, 0);
    (void)pthread_mutex_unlock(&b->mtx);
    if (rc != 0 || len > (size_t)INT64_MAX) {
        return -1;
    }
    return (int64_t)len;
}

uint64_t ba_os_box_len(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&b->mtx);
    uint64_t n = (uint64_t)b->len;
    (void)pthread_mutex_unlock(&b->mtx);
    return n;
}

/* =========================================================================
 * 9. Mutex-protected Key-Value Map (open addressing, dynamic, no cap)
 * ========================================================================= */

#define BA_KV_EMPTY 0u
#define BA_KV_LIVE  1u
#define BA_KV_TOMB  2u

typedef struct ba_kv_slot {
    uint64_t hash;
    uint8_t *key;
    size_t klen;
    uint8_t *val;
    size_t vlen;
    uint8_t state;
} ba_kv_slot_t;

typedef struct ba_kv {
    pthread_mutex_t mtx;
    ba_kv_slot_t *slots;
    size_t cap;
    size_t len;
    size_t tombs;
    uint64_t seed;
} ba_kv_t;

static uint64_t os_kv_hash(uint64_t seed, const uint8_t *k, size_t klen) {
    uint64_t h = 14695981039346656037ULL ^ seed;
    for (size_t i = 0; i < klen; i++) {
        h ^= (uint64_t)k[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

static int os_kv_key_eq(const ba_kv_slot_t *s, uint64_t hash, const uint8_t *k, size_t klen) {
    if (s->hash != hash || s->klen != klen) {
        return 0;
    }
    if (klen == 0) {
        return 1;
    }
    return memcmp(s->key, k, klen) == 0;
}

static int os_kv_rehash(ba_kv_t *kv, size_t new_cap) {
    if (new_cap < 16) {
        new_cap = 16;
    }
    if (new_cap > SIZE_MAX / sizeof(ba_kv_slot_t)) {
        g_last_errno = ENOMEM;
        return -1;
    }
    ba_kv_slot_t *ns = (ba_kv_slot_t *)calloc(new_cap, sizeof(ba_kv_slot_t));
    if (!ns) {
        g_last_errno = ENOMEM;
        return -1;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state != BA_KV_LIVE) {
            continue;
        }
        size_t idx = (size_t)kv->slots[i].hash & mask;
        while (ns[idx].state == BA_KV_LIVE) {
            idx = (idx + 1) & mask;
        }
        ns[idx] = kv->slots[i];
    }
    free(kv->slots);
    kv->slots = ns;
    kv->cap = new_cap;
    kv->tombs = 0;
    return 0;
}

uint64_t ba_os_kv_new(void) {
    ba_kv_t *kv = (ba_kv_t *)calloc(1, sizeof(ba_kv_t));
    if (!kv) {
        g_last_errno = ENOMEM;
        return 0;
    }
    int rc = pthread_mutex_init(&kv->mtx, NULL);
    if (rc != 0) {
        free(kv);
        g_last_errno = rc;
        return 0;
    }
    kv->seed = ba_os_random_u64();
    return (uint64_t)(uintptr_t)kv;
}

void ba_os_kv_clear(uint64_t h) {
    if (!h) {
        return;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&kv->mtx);
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state == BA_KV_LIVE) {
            free(kv->slots[i].key);
            free(kv->slots[i].val);
        }
        kv->slots[i].key = NULL;
        kv->slots[i].val = NULL;
        kv->slots[i].klen = 0;
        kv->slots[i].vlen = 0;
        kv->slots[i].state = BA_KV_EMPTY;
    }
    kv->len = 0;
    kv->tombs = 0;
    (void)pthread_mutex_unlock(&kv->mtx);
}

void ba_os_kv_free(uint64_t h) {
    if (!h) {
        return;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state == BA_KV_LIVE) {
            free(kv->slots[i].key);
            free(kv->slots[i].val);
        }
    }
    free(kv->slots);
    (void)pthread_mutex_destroy(&kv->mtx);
    free(kv);
}

int32_t ba_os_kv_put(
    uint64_t h,
    const uint8_t *k,
    size_t klen,
    const uint8_t *v,
    size_t vlen
) {
    if (!h || (klen > 0 && !k) || (vlen > 0 && !v)) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint8_t *vcopy = NULL;
    if (vlen > 0) {
        vcopy = (uint8_t *)malloc(vlen);
        if (!vcopy) {
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(vcopy, v, vlen);
    }

    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&kv->mtx);
    if (kv->cap == 0 || (kv->len + kv->tombs + 1) * 10 >= kv->cap * 7) {
        size_t next_cap = kv->cap == 0 ? 16 : kv->cap;
        if (kv->len * 2 >= kv->cap && kv->cap > 0) {
            if (next_cap > SIZE_MAX / 2) {
                (void)pthread_mutex_unlock(&kv->mtx);
                free(vcopy);
                g_last_errno = ENOMEM;
                return -1;
            }
            next_cap *= 2;
        }
        if (os_kv_rehash(kv, next_cap) != 0) {
            (void)pthread_mutex_unlock(&kv->mtx);
            free(vcopy);
            return -1;
        }
    }

    uint64_t hash = os_kv_hash(kv->seed, k, klen);
    size_t mask = kv->cap - 1;
    size_t idx = (size_t)hash & mask;
    size_t first_tomb = SIZE_MAX;
    for (;;) {
        ba_kv_slot_t *s = &kv->slots[idx];
        if (s->state == BA_KV_EMPTY) {
            size_t dst_idx = first_tomb != SIZE_MAX ? first_tomb : idx;
            uint8_t *kcopy = NULL;
            if (klen > 0) {
                kcopy = (uint8_t *)malloc(klen);
                if (!kcopy) {
                    (void)pthread_mutex_unlock(&kv->mtx);
                    free(vcopy);
                    g_last_errno = ENOMEM;
                    return -1;
                }
                memcpy(kcopy, k, klen);
            }
            ba_kv_slot_t *dst = &kv->slots[dst_idx];
            if (dst->state == BA_KV_TOMB) {
                kv->tombs--;
            }
            dst->hash = hash;
            dst->key = kcopy;
            dst->klen = klen;
            dst->val = vcopy;
            dst->vlen = vlen;
            dst->state = BA_KV_LIVE;
            kv->len++;
            (void)pthread_mutex_unlock(&kv->mtx);
            return 0;
        }
        if (s->state == BA_KV_TOMB) {
            if (first_tomb == SIZE_MAX) {
                first_tomb = idx;
            }
        } else if (os_kv_key_eq(s, hash, k, klen)) {
            uint8_t *old = s->val;
            s->val = vcopy;
            s->vlen = vlen;
            (void)pthread_mutex_unlock(&kv->mtx);
            free(old);
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}

int32_t ba_os_kv_get(uint64_t h, const uint8_t *k, size_t klen) {
    if (!h || (klen > 0 && !k)) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&kv->mtx);
    if (kv->cap == 0 || kv->len == 0) {
        (void)pthread_mutex_unlock(&kv->mtx);
        return 1;
    }
    uint64_t hash = os_kv_hash(kv->seed, k, klen);
    size_t mask = kv->cap - 1;
    size_t idx = (size_t)hash & mask;
    for (;;) {
        ba_kv_slot_t *s = &kv->slots[idx];
        if (s->state == BA_KV_EMPTY) {
            (void)pthread_mutex_unlock(&kv->mtx);
            return 1;
        }
        if (s->state == BA_KV_LIVE && os_kv_key_eq(s, hash, k, klen)) {
            int rc = os_tls_set(s->val, s->vlen, 0, 0, 0);
            (void)pthread_mutex_unlock(&kv->mtx);
            return rc == 0 ? 0 : -1;
        }
        idx = (idx + 1) & mask;
    }
}

int32_t ba_os_kv_del(uint64_t h, const uint8_t *k, size_t klen) {
    if (!h || (klen > 0 && !k)) {
        return 1;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&kv->mtx);
    if (kv->cap == 0 || kv->len == 0) {
        (void)pthread_mutex_unlock(&kv->mtx);
        return 1;
    }
    uint64_t hash = os_kv_hash(kv->seed, k, klen);
    size_t mask = kv->cap - 1;
    size_t idx = (size_t)hash & mask;
    for (;;) {
        ba_kv_slot_t *s = &kv->slots[idx];
        if (s->state == BA_KV_EMPTY) {
            (void)pthread_mutex_unlock(&kv->mtx);
            return 1;
        }
        if (s->state == BA_KV_LIVE && os_kv_key_eq(s, hash, k, klen)) {
            uint8_t *ok = s->key;
            uint8_t *ov = s->val;
            s->key = NULL;
            s->val = NULL;
            s->klen = 0;
            s->vlen = 0;
            s->state = BA_KV_TOMB;
            kv->len--;
            kv->tombs++;
            (void)pthread_mutex_unlock(&kv->mtx);
            free(ok);
            free(ov);
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}

uint64_t ba_os_kv_len(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&kv->mtx);
    uint64_t n = (uint64_t)kv->len;
    (void)pthread_mutex_unlock(&kv->mtx);
    return n;
}

int32_t ba_os_kv_keys(uint64_t h) {
    if (!h) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    (void)pthread_mutex_lock(&kv->mtx);
    if (kv->len > (size_t)UINT32_MAX) {
        (void)pthread_mutex_unlock(&kv->mtx);
        g_last_errno = EOVERFLOW;
        return -1;
    }
    size_t total = 4;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state != BA_KV_LIVE) {
            continue;
        }
        size_t kl = kv->slots[i].klen;
        if (kl > (size_t)UINT32_MAX || total > SIZE_MAX - 4 - kl) {
            (void)pthread_mutex_unlock(&kv->mtx);
            g_last_errno = EOVERFLOW;
            return -1;
        }
        total += 4 + kl;
    }
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        (void)pthread_mutex_unlock(&kv->mtx);
        g_last_errno = ENOMEM;
        return -1;
    }
    os_put_u32_le(buf, (uint32_t)kv->len);
    size_t pos = 4;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state != BA_KV_LIVE) {
            continue;
        }
        size_t kl = kv->slots[i].klen;
        os_put_u32_le(buf + pos, (uint32_t)kl);
        pos += 4;
        if (kl > 0) {
            memcpy(buf + pos, kv->slots[i].key, kl);
            pos += kl;
        }
    }
    (void)pthread_mutex_unlock(&kv->mtx);
    return os_tls_adopt(buf, total, 0, 0, 0);
}

/* =========================================================================
 * 10. Re-entrant callback trampolines (separate TLS stack from g_tls_ptr)
 * ========================================================================= */

typedef struct ba_cb_frame {
    const uint8_t *in_ptr;
    size_t in_len;
    uint8_t *out_ptr;
    size_t out_len;
    int out_set;
    struct ba_cb_frame *prev;
} ba_cb_frame_t;

static _Thread_local ba_cb_frame_t *g_cb_top = NULL;

typedef void (*ba_progress_blood_fn)(uint64_t);
typedef int32_t (*ba_hook_blood_fn)(uint64_t, uint32_t);
typedef void (*ba_write_out_fn)(uint64_t, const uint8_t *, size_t);
typedef void (*ba_progress_tramp_fn)(uint64_t, const uint8_t *, size_t);
typedef int32_t (*ba_hook_tramp_fn)(uint64_t, uint32_t, const uint8_t *, size_t, ba_write_out_fn, uint64_t);

static _Atomic uint64_t g_progress_cb = 0;
static _Atomic uint64_t g_job_cb = 0;
static _Atomic uint64_t g_render_cb = 0;

static void os_progress_tramp(uint64_t ctx, const uint8_t *ptr, size_t len) {
    uint64_t addr = atomic_load_explicit(&g_progress_cb, memory_order_seq_cst);
    if (addr == 0) {
        if (ctx != 0) {
            (void)ba_os_chan_send(ctx, 1, 0, 0, ptr, len);
        }
        return;
    }
    uintptr_t raw = (uintptr_t)addr;
    ba_progress_blood_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));

    ba_cb_frame_t frame;
    frame.in_ptr = ptr;
    frame.in_len = len;
    frame.out_ptr = NULL;
    frame.out_len = 0;
    frame.out_set = 0;
    frame.prev = g_cb_top;
    g_cb_top = &frame;

    fn(ctx);

    g_cb_top = frame.prev;
    free(frame.out_ptr);
}

static int32_t os_invoke_hook(
    _Atomic uint64_t *slot,
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_write_out_fn write_out,
    uint64_t write_ctx
) {
    uint64_t addr = atomic_load_explicit(slot, memory_order_seq_cst);
    if (addr == 0) {
        return -1;
    }
    uintptr_t raw = (uintptr_t)addr;
    ba_hook_blood_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));

    ba_cb_frame_t frame;
    frame.in_ptr = in_ptr;
    frame.in_len = in_len;
    frame.out_ptr = NULL;
    frame.out_len = 0;
    frame.out_set = 0;
    frame.prev = g_cb_top;
    g_cb_top = &frame;

    int32_t rc = fn(ctx, op);

    g_cb_top = frame.prev;
    if (write_out && frame.out_set) {
        static const uint8_t k_empty = 0;
        const uint8_t *p = frame.out_len > 0 ? frame.out_ptr : &k_empty;
        write_out(write_ctx, p, frame.out_len);
    }
    free(frame.out_ptr);
    return rc;
}

static int32_t os_job_tramp(
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_write_out_fn write_out,
    uint64_t write_ctx
) {
    return os_invoke_hook(&g_job_cb, ctx, op, in_ptr, in_len, write_out, write_ctx);
}

static int32_t os_render_tramp(
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_write_out_fn write_out,
    uint64_t write_ctx
) {
    return os_invoke_hook(&g_render_cb, ctx, op, in_ptr, in_len, write_out, write_ctx);
}

void ba_os_set_progress_cb(uint64_t fn_addr) {
    atomic_store_explicit(&g_progress_cb, fn_addr, memory_order_seq_cst);
}

uint64_t ba_os_progress_tramp_addr(void) {
    ba_progress_tramp_fn fn = os_progress_tramp;
    uintptr_t raw = 0;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

void ba_os_set_job_cb(uint64_t fn_addr) {
    atomic_store_explicit(&g_job_cb, fn_addr, memory_order_seq_cst);
}

uint64_t ba_os_job_tramp_addr(void) {
    ba_hook_tramp_fn fn = os_job_tramp;
    uintptr_t raw = 0;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

void ba_os_set_render_cb(uint64_t fn_addr) {
    atomic_store_explicit(&g_render_cb, fn_addr, memory_order_seq_cst);
}

uint64_t ba_os_render_tramp_addr(void) {
    ba_hook_tramp_fn fn = os_render_tramp;
    uintptr_t raw = 0;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

uint64_t ba_os_cb_in_len(void) {
    return g_cb_top ? (uint64_t)g_cb_top->in_len : 0;
}

uint64_t ba_os_cb_in_copy(uint8_t *dst, size_t dst_len) {
    if (!g_cb_top || !dst || dst_len == 0 || g_cb_top->in_len == 0 || !g_cb_top->in_ptr) {
        return 0;
    }
    size_t n = g_cb_top->in_len < dst_len ? g_cb_top->in_len : dst_len;
    memcpy(dst, g_cb_top->in_ptr, n);
    return (uint64_t)n;
}

int32_t ba_os_cb_set_out(const uint8_t *ptr, size_t len) {
    if (!g_cb_top || (len > 0 && !ptr)) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(copy, ptr, len);
    }
    free(g_cb_top->out_ptr);
    g_cb_top->out_ptr = copy;
    g_cb_top->out_len = len;
    g_cb_top->out_set = 1;
    return 0;
}

/* =========================================================================
 * 11. Signals & fd helpers
 * ========================================================================= */

static volatile sig_atomic_t g_stop_sig = 0;

static void os_handle_stop(int sig) {
    if (g_stop_sig == 0) {
        g_stop_sig = (sig_atomic_t)sig;
    }
}

int32_t ba_os_install_signals(void) {
    g_stop_sig = 0;

    struct sigaction ign;
    memset(&ign, 0, sizeof(ign));
    ign.sa_handler = SIG_IGN;
    if (sigemptyset(&ign.sa_mask) < 0 || sigaction(SIGPIPE, &ign, NULL) < 0) {
        g_last_errno = errno;
        return -1;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = os_handle_stop;
    sa.sa_flags = 0; /* Omit SA_RESTART so poll() wakes promptly. */
    if (sigemptyset(&sa.sa_mask) < 0) {
        g_last_errno = errno;
        return -1;
    }

    const int sigs[3] = { SIGINT, SIGTERM, SIGHUP };
    for (size_t i = 0; i < 3; i++) {
        if (sigaction(sigs[i], &sa, NULL) < 0) {
            g_last_errno = errno;
            return -1;
        }
    }
    return 0;
}

int32_t ba_os_signal_received(void) {
    return (int32_t)g_stop_sig;
}

int32_t ba_os_set_cloexec(int32_t fd, int32_t on) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    int flags = fcntl((int)fd, F_GETFD);
    if (flags < 0) {
        g_last_errno = errno;
        return -1;
    }
    int next = on ? (flags | FD_CLOEXEC) : (flags & ~FD_CLOEXEC);
    if (next != flags && fcntl((int)fd, F_SETFD, next) < 0) {
        g_last_errno = errno;
        return -1;
    }
    return 0;
}

int32_t ba_os_dup_cloexec(int32_t fd) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    int nfd = fcntl((int)fd, F_DUPFD_CLOEXEC, 0);
    if (nfd < 0) {
        g_last_errno = errno;
        return -1;
    }
    return (int32_t)nfd;
}

static void os_set_nosigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#else
    (void)fd;
#endif
}

static size_t os_clamp_io(size_t want) {
#ifdef SSIZE_MAX
    if (want > (size_t)SSIZE_MAX) {
        return (size_t)SSIZE_MAX;
    }
#endif
    return want;
}

static ssize_t os_read_nb_fd(int fd, uint8_t *buf, size_t want) {
#if defined(__APPLE__)
    /* XNU can block on MSG_DONTWAIT over a blocking AF_UNIX SOCK_STREAM fd. */
    int flags = fcntl(fd, F_GETFL);
    int toggled = 0;
    if (flags >= 0 && (flags & O_NONBLOCK) == 0) {
        if (fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
            toggled = 1;
        }
    }
    ssize_t r = recv(fd, buf, want, MSG_DONTWAIT);
    if (r < 0 && errno == ENOTSOCK) {
        r = read(fd, buf, want);
    }
    int saved = errno;
    if (toggled) {
        (void)fcntl(fd, F_SETFL, flags);
    }
    errno = saved;
    return r;
#else
    ssize_t r = recv(fd, buf, want, MSG_DONTWAIT);
    if (r < 0 && errno == ENOTSOCK) {
        int flags = fcntl(fd, F_GETFL);
        int toggled = 0;
        if (flags >= 0 && (flags & O_NONBLOCK) == 0) {
            if (fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
                toggled = 1;
            }
        }
        r = read(fd, buf, want);
        int saved = errno;
        if (toggled) {
            (void)fcntl(fd, F_SETFL, flags);
        }
        errno = saved;
    }
    return r;
#endif
}

static ssize_t os_write_nb_fd(int fd, const uint8_t *buf, size_t want) {
    int send_flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
    send_flags |= MSG_NOSIGNAL;
#endif
#if defined(__APPLE__)
    /* XNU can block on MSG_DONTWAIT over a blocking AF_UNIX SOCK_STREAM fd. */
    int flags = fcntl(fd, F_GETFL);
    int toggled = 0;
    if (flags >= 0 && (flags & O_NONBLOCK) == 0) {
        if (fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
            toggled = 1;
        }
    }
    ssize_t w = send(fd, buf, want, send_flags);
    if (w < 0 && errno == ENOTSOCK) {
        w = write(fd, buf, want);
    }
    int saved = errno;
    if (toggled) {
        (void)fcntl(fd, F_SETFL, flags);
    }
    errno = saved;
    return w;
#else
    ssize_t w = send(fd, buf, want, send_flags);
    if (w < 0 && errno == ENOTSOCK) {
        int flags = fcntl(fd, F_GETFL);
        int toggled = 0;
        if (flags >= 0 && (flags & O_NONBLOCK) == 0) {
            if (fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
                toggled = 1;
            }
        }
        w = write(fd, buf, want);
        int saved = errno;
        if (toggled) {
            (void)fcntl(fd, F_SETFL, flags);
        }
        errno = saved;
    }
    return w;
#endif
}

void ba_os_close(int32_t fd) {
    if (fd >= 0) {
        (void)close((int)fd);
    }
}

int32_t ba_os_shutdown_fd(int32_t fd, int32_t how) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    int sh = SHUT_RDWR;
    if (how == 0) {
        sh = SHUT_RD;
    } else if (how == 1) {
        sh = SHUT_WR;
    } else if (how == 2) {
        sh = SHUT_RDWR;
    } else {
        g_last_errno = EINVAL;
        return -1;
    }
    if (shutdown((int)fd, sh) < 0) {
        g_last_errno = errno;
        return -1;
    }
    return 0;
}

int32_t ba_os_set_blocking(int32_t fd, int32_t blocking) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    int flags = fcntl((int)fd, F_GETFL);
    if (flags < 0) {
        g_last_errno = errno;
        return -1;
    }
    int next = blocking ? (flags & ~O_NONBLOCK) : (flags | O_NONBLOCK);
    if (next != flags && fcntl((int)fd, F_SETFL, next) < 0) {
        g_last_errno = errno;
        return -1;
    }
    return 0;
}

/* =========================================================================
 * 12. Directories, files, stat, flock (with pthread_atfork)
 * ========================================================================= */

static int os_mkdir_one(const char *dir, int *created) {
    if (mkdir(dir, 0700) == 0) {
        if (created) {
            *created = 1;
        }
        return 0;
    }
    if (errno == EEXIST) {
        struct stat st;
        if (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) {
            if (created) {
                *created = 0;
            }
            return 0;
        }
        g_last_errno = ENOTDIR;
        return -1;
    }
    g_last_errno = errno;
    return -1;
}

static int os_mkdir_p_cstr(char *copy) {
    size_t len = strlen(copy);
    while (len > 1 && copy[len - 1] == '/') {
        copy[--len] = '\0';
    }
    if (len == 0 || (len == 1 && copy[0] == '/')) {
        return 0;
    }
    for (char *p = copy + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (os_mkdir_one(copy, NULL) < 0) {
                return -1;
            }
            *p = '/';
        }
    }
    int created = 0;
    if (os_mkdir_one(copy, &created) < 0) {
        return -1;
    }
    if (created) {
        (void)chmod(copy, 0700);
    }
    return 0;
}

int32_t ba_os_mkdir_p_0700(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    int rc = os_mkdir_p_cstr(copy);
    free(copy);
    return (int32_t)rc;
}

int32_t ba_os_mkdir_parent_0700(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    char *slash = strrchr(copy, '/');
    if (!slash || slash == copy) {
        free(copy);
        return 0;
    }
    while (slash > copy && *slash == '/') {
        *slash = '\0';
        slash--;
    }
    if (copy[0] == '\0' || (copy[0] == '/' && copy[1] == '\0')) {
        free(copy);
        return 0;
    }
    int rc = os_mkdir_p_cstr(copy);
    free(copy);
    return (int32_t)rc;
}

int32_t ba_os_unlink(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    int rc = unlink(copy);
    int saved = errno;
    free(copy);
    if (rc == 0 || saved == ENOENT) {
        return 0;
    }
    g_last_errno = saved;
    return -1;
}

int32_t ba_os_stat_id(const uint8_t *path, size_t path_len, uint8_t *out16, size_t out16_len) {
    if (!out16 || out16_len < 16) {
        g_last_errno = EINVAL;
        return -1;
    }
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    struct stat st;
    int rc = lstat(copy, &st);
    int saved = errno;
    free(copy);
    if (rc != 0) {
        g_last_errno = saved;
        return -1;
    }
    os_put_u64_le(out16, (uint64_t)st.st_dev);
    os_put_u64_le(out16 + 8, (uint64_t)st.st_ino);
    return 0;
}

int32_t ba_os_fstat_id(int32_t fd, uint8_t *out16, size_t out16_len) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (!out16 || out16_len < 16) {
        g_last_errno = EINVAL;
        return -1;
    }
    struct stat st;
    if (fstat((int)fd, &st) != 0) {
        g_last_errno = errno;
        return -1;
    }
    os_put_u64_le(out16, (uint64_t)st.st_dev);
    os_put_u64_le(out16 + 8, (uint64_t)st.st_ino);
    return 0;
}

int32_t ba_os_file_exists(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return 0;
    }
    struct stat st;
    int rc = lstat(copy, &st);
    int saved = errno;
    free(copy);
    if (rc == 0) {
        return 1;
    }
    if (saved != ENOENT) {
        g_last_errno = saved;
    }
    return 0;
}

int32_t ba_os_is_regular_file(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return 0;
    }
    struct stat st;
    int rc = stat(copy, &st);
    int saved = errno;
    free(copy);
    if (rc == 0) {
        return S_ISREG(st.st_mode) ? 1 : 0;
    }
    if (saved != ENOENT) {
        g_last_errno = saved;
    }
    return 0;
}

static int os_read_fd_all_tls(int fd) {
    size_t cap = 4096;
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        uint64_t sz = (uint64_t)st.st_size;
        if (sz < (uint64_t)(SIZE_MAX - 1)) {
            cap = (size_t)sz + 1;
        }
    }
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        g_last_errno = ENOMEM;
        return -1;
    }
    size_t len = 0;
    for (;;) {
        if (len == cap) {
            if (cap > SIZE_MAX / 2) {
                free(buf);
                g_last_errno = ENOMEM;
                return -1;
            }
            size_t next_cap = cap * 2;
            uint8_t *grown = (uint8_t *)realloc(buf, next_cap);
            if (!grown) {
                free(buf);
                g_last_errno = ENOMEM;
                return -1;
            }
            buf = grown;
            cap = next_cap;
        }
        ssize_t r = read(fd, buf + len, os_clamp_io(cap - len));
        if (r > 0) {
            len += (size_t)r;
        } else if (r == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            g_last_errno = errno;
            free(buf);
            return -1;
        }
    }
    return os_tls_adopt(buf, len, 0, 0, 0);
}

int32_t ba_os_read_file(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    int fd = open(copy, O_RDONLY | O_CLOEXEC);
    int saved = errno;
    free(copy);
    if (fd < 0) {
        g_last_errno = saved;
        return -1;
    }
    int rc = os_read_fd_all_tls(fd);
    (void)close(fd);
    return (int32_t)rc;
}

static int os_pwrite_all(int fd, uint64_t off, const uint8_t *data, size_t len) {
    if (off > (uint64_t)INT64_MAX || (uint64_t)len > (uint64_t)INT64_MAX - off) {
        g_last_errno = EOVERFLOW;
        return -1;
    }
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, data + done, os_clamp_io(len - done), (off_t)(off + done));
        if (w > 0) {
            done += (size_t)w;
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            g_last_errno = w == 0 ? EIO : errno;
            return -1;
        }
    }
    return 0;
}

int32_t ba_os_write_atomic(const uint8_t *path, size_t path_len, const uint8_t *data, size_t data_len) {
    if (data_len > 0 && !data) {
        g_last_errno = EINVAL;
        return -1;
    }
    if (ba_os_mkdir_parent_0700(path, path_len) < 0) {
        return -1;
    }
    char *dst = os_dup_cstr(path, path_len, 0);
    if (!dst) {
        return -1;
    }
    size_t tmp_cap = path_len + 64;
    char *tmp = (char *)malloc(tmp_cap);
    if (!tmp) {
        free(dst);
        g_last_errno = ENOMEM;
        return -1;
    }

    int fd = -1;
    for (int attempt = 0; attempt < 16; attempt++) {
        uint64_t rnd = ba_os_random_u64();
        (void)snprintf(
            tmp, tmp_cap, "%s.tmp.%u.%016llx",
            dst, (unsigned)getpid(), (unsigned long long)rnd
        );
        fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0) {
            break;
        }
        if (errno != EEXIST) {
            g_last_errno = errno;
            free(tmp);
            free(dst);
            return -1;
        }
    }
    if (fd < 0) {
        g_last_errno = EEXIST;
        free(tmp);
        free(dst);
        return -1;
    }

    size_t written = 0;
    while (written < data_len) {
        ssize_t w = write(fd, data + written, os_clamp_io(data_len - written));
        if (w > 0) {
            written += (size_t)w;
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            g_last_errno = w == 0 ? EIO : errno;
            (void)close(fd);
            (void)unlink(tmp);
            free(tmp);
            free(dst);
            return -1;
        }
    }
    if (fsync(fd) != 0) {
        g_last_errno = errno;
        (void)close(fd);
        (void)unlink(tmp);
        free(tmp);
        free(dst);
        return -1;
    }
    if (close(fd) != 0) {
        g_last_errno = errno;
        (void)unlink(tmp);
        free(tmp);
        free(dst);
        return -1;
    }
    if (rename(tmp, dst) != 0) {
        g_last_errno = errno;
        (void)unlink(tmp);
        free(tmp);
        free(dst);
        return -1;
    }
    free(tmp);
    free(dst);
    return 0;
}

/* Close flock fds in forked children (matching ba-supervisor/src/liveness/unix.rs). */
static _Atomic int g_atfork_fds[BA_OS_ATFORK_SLOTS];
static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;

static void os_atfork_child(void) {
    for (size_t i = 0; i < BA_OS_ATFORK_SLOTS; i++) {
        int fd = atomic_load_explicit(&g_atfork_fds[i], memory_order_seq_cst);
        if (fd >= 0) {
            (void)close(fd);
        }
    }
}

static void os_atfork_init(void) {
    for (size_t i = 0; i < BA_OS_ATFORK_SLOTS; i++) {
        atomic_store_explicit(&g_atfork_fds[i], -1, memory_order_seq_cst);
    }
    (void)pthread_atfork(NULL, NULL, os_atfork_child);
}

static void os_atfork_register(int fd) {
    (void)pthread_once(&g_atfork_once, os_atfork_init);
    for (size_t i = 0; i < BA_OS_ATFORK_SLOTS; i++) {
        int exp = -1;
        if (atomic_compare_exchange_strong_explicit(
                &g_atfork_fds[i], &exp, fd, memory_order_seq_cst, memory_order_seq_cst)) {
            return;
        }
    }
}

static void os_atfork_forget(int fd) {
    (void)pthread_once(&g_atfork_once, os_atfork_init);
    for (size_t i = 0; i < BA_OS_ATFORK_SLOTS; i++) {
        int exp = fd;
        (void)atomic_compare_exchange_strong_explicit(
            &g_atfork_fds[i], &exp, -1, memory_order_seq_cst, memory_order_seq_cst
        );
    }
}

static int os_flock_retry(int fd, int op) {
    for (;;) {
        if (flock(fd, op) == 0) {
            return 0;
        }
        if (errno != EINTR) {
            return -1;
        }
        if ((op & LOCK_UN) == 0 && ba_os_signal_received() != 0) {
            errno = EINTR;
            return -1;
        }
    }
}

static int os_same_inode(int fd, const char *path) {
    struct stat a;
    struct stat b;
    if (fstat(fd, &a) != 0 || stat(path, &b) != 0) {
        return 0;
    }
    return (a.st_dev == b.st_dev && a.st_ino == b.st_ino) ? 1 : 0;
}

int32_t ba_os_flock_open(const uint8_t *path, size_t path_len, int32_t nonblock) {
    if (ba_os_mkdir_parent_0700(path, path_len) < 0) {
        return -1;
    }
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    int op = LOCK_EX | (nonblock ? LOCK_NB : 0);
    for (;;) {
        int fd = open(copy, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) {
            if (errno == EINTR) {
                if (ba_os_signal_received() != 0) {
                    g_last_errno = EINTR;
                    free(copy);
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            free(copy);
            return -1;
        }
        if (os_flock_retry(fd, op) != 0) {
            int saved = errno;
            (void)close(fd);
            free(copy);
            if (saved == EWOULDBLOCK || saved == EAGAIN) {
                g_last_errno = saved;
                return -2;
            }
            g_last_errno = saved;
            return -1;
        }
        if (!os_same_inode(fd, copy)) {
            (void)flock(fd, LOCK_UN);
            (void)close(fd);
            continue;
        }
        os_atfork_register(fd);
        free(copy);
        return (int32_t)fd;
    }
}

int32_t ba_os_flock_write(int32_t fd, const uint8_t *data, size_t data_len) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (data_len > 0 && !data) {
        g_last_errno = EINVAL;
        return -1;
    }
    while (ftruncate((int)fd, 0) != 0) {
        if (errno != EINTR) {
            g_last_errno = errno;
            return -1;
        }
    }
    if (data_len > 0 && os_pwrite_all((int)fd, 0, data, data_len) != 0) {
        return -1;
    }
    if (fsync((int)fd) != 0) {
        g_last_errno = errno;
        return -1;
    }
    return 0;
}

int32_t ba_os_flock_probe(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    for (;;) {
        int fd = open(copy, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == ENOENT) {
                free(copy);
                return 0;
            }
            g_last_errno = errno;
            free(copy);
            return -1;
        }
        int held = 0;
        if (os_flock_retry(fd, LOCK_SH | LOCK_NB) == 0) {
            (void)os_flock_retry(fd, LOCK_UN);
            held = 0;
        } else if (errno == EWOULDBLOCK || errno == EAGAIN) {
            held = 1;
        } else {
            g_last_errno = errno;
            (void)close(fd);
            free(copy);
            return -1;
        }

        if (held) {
            if (os_read_fd_all_tls(fd) != 0) {
                (void)os_tls_set(NULL, 0, 0, 0, 0);
            }
        }

        struct stat st_path;
        if (stat(copy, &st_path) != 0) {
            if (errno == ENOENT) {
                (void)close(fd);
                free(copy);
                return 0;
            }
        } else {
            struct stat st_fd;
            if (fstat(fd, &st_fd) == 0 &&
                (st_fd.st_dev != st_path.st_dev || st_fd.st_ino != st_path.st_ino)) {
                (void)close(fd);
                continue;
            }
        }

        (void)close(fd);
        free(copy);
        return held ? 1 : 0;
    }
}

void ba_os_flock_unlock_close(int32_t fd) {
    if (fd >= 0) {
        os_atfork_forget((int)fd);
        (void)os_flock_retry((int)fd, LOCK_UN);
        (void)close((int)fd);
    }
}

/* =========================================================================
 * 13. AF_UNIX sockets, poll, SCM_RIGHTS, SHM
 * ========================================================================= */

int32_t ba_os_listen_unix(const uint8_t *path, size_t path_len, int32_t backlog) {
    if (!path || path_len == 0 || memchr(path, '\0', path_len) != NULL) {
        g_last_errno = EINVAL;
        return -1;
    }
    struct sockaddr_un addr;
    if (path_len >= sizeof(addr.sun_path)) {
        g_last_errno = ENAMETOOLONG;
        return -1;
    }
    if (ba_os_mkdir_parent_0700(path, path_len) < 0) {
        return -1;
    }

    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    struct stat st;
    if (lstat(copy, &st) == 0 && S_ISDIR(st.st_mode)) {
        free(copy);
        g_last_errno = EISDIR;
        return -1;
    }
    free(copy);

    if (ba_os_unlink(path, path_len) < 0) {
        return -1;
    }

#if defined(__linux__)
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
#endif
    if (fd < 0) {
        g_last_errno = errno;
        return -1;
    }
#if !defined(__linux__)
    if (ba_os_set_cloexec((int32_t)fd, 1) < 0) {
        int saved = g_last_errno;
        (void)close(fd);
        g_last_errno = saved;
        return -1;
    }
#endif

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = '\0';

    socklen_t addr_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_len + 1);
    if (bind(fd, (struct sockaddr *)&addr, addr_len) < 0) {
        g_last_errno = errno;
        (void)close(fd);
        return -1;
    }
    if (chmod(addr.sun_path, 0600) < 0) {
        g_last_errno = errno;
        (void)close(fd);
        (void)unlink(addr.sun_path);
        return -1;
    }

    int bl = backlog > 0 ? (int)backlog : 128;
    if (listen(fd, bl) < 0) {
        g_last_errno = errno;
        (void)close(fd);
        (void)unlink(addr.sun_path);
        return -1;
    }
    if (ba_os_set_blocking((int32_t)fd, 0) < 0) {
        int saved = g_last_errno;
        (void)close(fd);
        (void)unlink(addr.sun_path);
        g_last_errno = saved;
        return -1;
    }
    return (int32_t)fd;
}

int32_t ba_os_accept_unix(int32_t listen_fd) {
    if (listen_fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
#if defined(__linux__)
    int cfd = accept4((int)listen_fd, NULL, NULL, SOCK_CLOEXEC | SOCK_NONBLOCK);
#else
    int cfd = accept((int)listen_fd, NULL, NULL);
#endif
    if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            return -2;
        }
        g_last_errno = errno;
        return -1;
    }
#if !defined(__linux__)
    if (ba_os_set_cloexec((int32_t)cfd, 1) < 0) {
        int saved = g_last_errno;
        (void)close(cfd);
        g_last_errno = saved;
        return -1;
    }
    os_set_nosigpipe(cfd);
    if (ba_os_set_blocking((int32_t)cfd, 0) < 0) {
        int saved = g_last_errno;
        (void)close(cfd);
        g_last_errno = saved;
        return -1;
    }
#else
    os_set_nosigpipe(cfd);
#endif
    return (int32_t)cfd;
}

int32_t ba_os_connect_unix(const uint8_t *path, size_t path_len) {
    if (!path || path_len == 0 || memchr(path, '\0', path_len) != NULL) {
        g_last_errno = EINVAL;
        return -1;
    }
    struct sockaddr_un addr;
    if (path_len >= sizeof(addr.sun_path)) {
        g_last_errno = ENAMETOOLONG;
        return -1;
    }
#if defined(__linux__)
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
#endif
    if (fd < 0) {
        g_last_errno = errno;
        return -1;
    }
#if !defined(__linux__)
    if (ba_os_set_cloexec((int32_t)fd, 1) < 0) {
        int saved = g_last_errno;
        (void)close(fd);
        g_last_errno = saved;
        return -1;
    }
#endif
    os_set_nosigpipe(fd);

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = '\0';
    socklen_t addr_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_len + 1);
    while (connect(fd, (struct sockaddr *)&addr, addr_len) < 0) {
        if (errno == EINTR) {
            continue;
        }
        g_last_errno = errno;
        (void)close(fd);
        return -1;
    }
    return (int32_t)fd;
}

int32_t ba_os_socketpair(int32_t *out2, size_t out2_len) {
    if (!out2 || out2_len < 2) {
        g_last_errno = EINVAL;
        return -1;
    }
    int sv[2] = { -1, -1 };
#if defined(__linux__)
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) < 0) {
        g_last_errno = errno;
        return -1;
    }
#else
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) < 0) {
        g_last_errno = errno;
        return -1;
    }
    if (ba_os_set_cloexec((int32_t)sv[0], 1) < 0 || ba_os_set_cloexec((int32_t)sv[1], 1) < 0) {
        int saved = g_last_errno;
        (void)close(sv[0]);
        (void)close(sv[1]);
        g_last_errno = saved;
        return -1;
    }
#endif
    os_set_nosigpipe(sv[0]);
    os_set_nosigpipe(sv[1]);
    out2[0] = (int32_t)sv[0];
    out2[1] = (int32_t)sv[1];
    return 0;
}

int64_t ba_os_recv_nb(int32_t fd, uint8_t *buf, size_t buf_cap) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (buf_cap == 0) {
        return 0;
    }
    if (!buf) {
        g_last_errno = EINVAL;
        return -1;
    }
    ssize_t r = os_read_nb_fd((int)fd, buf, os_clamp_io(buf_cap));
    if (r > 0) {
        return (int64_t)r;
    }
    if (r == 0) {
        return 0;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
        return -2;
    }
    g_last_errno = errno;
    return -1;
}

int64_t ba_os_send_nb(int32_t fd, const uint8_t *buf, size_t buf_len, uint64_t off) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (off >= (uint64_t)buf_len) {
        return 0;
    }
    if (!buf) {
        g_last_errno = EINVAL;
        return -1;
    }
    os_set_nosigpipe((int)fd);
    ssize_t w = os_write_nb_fd((int)fd, buf + (size_t)off, os_clamp_io(buf_len - (size_t)off));
    if (w > 0) {
        return (int64_t)w;
    }
    if (w == 0) {
        g_last_errno = EPIPE;
        return -1;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
        return -2;
    }
    g_last_errno = errno;
    return -1;
}

int64_t ba_os_read_exact(int32_t fd, uint8_t *buf, size_t buf_cap, uint64_t n, int32_t timeout_ms) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (n == 0) {
        return 0;
    }
    if (!buf || n > (uint64_t)buf_cap || n > (uint64_t)INT64_MAX) {
        g_last_errno = EINVAL;
        return -1;
    }

    uint64_t deadline_ms = 0;
    if (timeout_ms > 0) {
        deadline_ms = os_now_ms() + (uint64_t)timeout_ms;
    }

    uint64_t got = 0;
    while (got < n) {
        int wait_ms = os_remaining_ms(timeout_ms, deadline_ms);
        if (timeout_ms > 0 && wait_ms == 0) {
            g_last_errno = ETIMEDOUT;
            return -1;
        }

        struct pollfd pfd;
        pfd.fd = (int)fd;
        pfd.events = POLLIN;
        pfd.revents = 0;

        int prc = poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
        if (prc == 0) {
            g_last_errno = ETIMEDOUT;
            return -1;
        }
        if ((pfd.revents & POLLNVAL) != 0) {
            g_last_errno = EBADF;
            return -1;
        }

        size_t want = os_clamp_io((size_t)(n - got));
        ssize_t r = os_read_nb_fd((int)fd, buf + got, want);
        if (r > 0) {
            got += (uint64_t)r;
        } else if (r == 0) {
            return got == 0 ? 0 : -2;
        } else {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (timeout_ms == 0) {
                    g_last_errno = EAGAIN;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
    }
    return (int64_t)n;
}

int64_t ba_os_write_all(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t timeout_ms) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (buf_len == 0) {
        return 0;
    }
    if (!buf || buf_len > (size_t)INT64_MAX) {
        g_last_errno = EINVAL;
        return -1;
    }

    os_set_nosigpipe((int)fd);

    uint64_t deadline_ms = 0;
    if (timeout_ms > 0) {
        deadline_ms = os_now_ms() + (uint64_t)timeout_ms;
    }

    size_t sent = 0;
    while (sent < buf_len) {
        int wait_ms = os_remaining_ms(timeout_ms, deadline_ms);
        if (timeout_ms > 0 && wait_ms == 0) {
            g_last_errno = ETIMEDOUT;
            return -1;
        }

        struct pollfd pfd;
        pfd.fd = (int)fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;

        int prc = poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
        if (prc == 0) {
            g_last_errno = ETIMEDOUT;
            return -1;
        }
        if ((pfd.revents & POLLNVAL) != 0) {
            g_last_errno = EBADF;
            return -1;
        }

        size_t want = os_clamp_io(buf_len - sent);
        ssize_t w = os_write_nb_fd((int)fd, buf + sent, want);
        if (w > 0) {
            sent += (size_t)w;
        } else if (w == 0) {
            g_last_errno = EPIPE;
            return -1;
        } else {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (timeout_ms == 0) {
                    g_last_errno = EAGAIN;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
    }
    return (int64_t)buf_len;
}

int32_t ba_os_peer_closed(int32_t fd) {
    if (fd < 0) {
        return 1;
    }
    struct pollfd pfd;
    pfd.fd = (int)fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int prc = poll(&pfd, 1, 0);
    if (prc < 0) {
        return 0;
    }
    if (prc > 0 && (pfd.revents & POLLNVAL) != 0) {
        return 1;
    }
    uint8_t byte = 0;
    ssize_t n = recv((int)fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) {
        return 1;
    }
    if (n < 0 && (errno == ECONNRESET || errno == EPIPE || errno == ENOTCONN || errno == EBADF)) {
        return 1;
    }
    return 0;
}

int32_t ba_os_poll_read(int32_t fd, int32_t timeout_ms) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    struct pollfd pfd;
    pfd.fd = (int)fd;
    pfd.events = POLLIN;
    pfd.revents = 0;

    int rc = poll(&pfd, 1, (int)timeout_ms);
    if (rc < 0) {
        if (errno == EINTR) {
            return 0;
        }
        g_last_errno = errno;
        return -1;
    }
    if (rc == 0) {
        return 0;
    }
    if ((pfd.revents & POLLNVAL) != 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
        return 1;
    }
    return 0;
}

int32_t ba_os_poll_many(
    const int32_t *fds,
    size_t fds_len,
    const int16_t *events,
    size_t events_len,
    int16_t *revents,
    size_t revents_len,
    uint32_t nfds,
    int32_t timeout_ms
) {
    size_t count = (size_t)nfds;
    if (count > fds_len || count > events_len || count > revents_len) {
        g_last_errno = EINVAL;
        return -1;
    }
    if (count > 0 && (!fds || !events || !revents)) {
        g_last_errno = EINVAL;
        return -1;
    }

    struct pollfd stack_pfds[BA_OS_STACK_PFDS];
    struct pollfd *pfds = stack_pfds;
    if (count > BA_OS_STACK_PFDS) {
        if (count > SIZE_MAX / sizeof(struct pollfd)) {
            g_last_errno = ENOMEM;
            return -1;
        }
        pfds = (struct pollfd *)malloc(count * sizeof(struct pollfd));
        if (!pfds) {
            g_last_errno = ENOMEM;
            return -1;
        }
    }

    for (size_t i = 0; i < count; i++) {
        short ev = 0;
        if ((events[i] & BA_OS_POLLIN_BIT) != 0) {
            ev = (short)(ev | POLLIN);
        }
        if ((events[i] & BA_OS_POLLOUT_BIT) != 0) {
            ev = (short)(ev | POLLOUT);
        }
        pfds[i].fd = (int)fds[i];
        pfds[i].events = ev;
        pfds[i].revents = 0;
        revents[i] = 0;
    }

    int rc = poll(count > 0 ? pfds : NULL, (nfds_t)count, (int)timeout_ms);
    if (rc < 0) {
        int saved = errno;
        if (pfds != stack_pfds) {
            free(pfds);
        }
        if (saved == EINTR && timeout_ms != 0) {
            return 0;
        }
        g_last_errno = saved;
        return -1;
    }

    for (size_t i = 0; i < count; i++) {
        int16_t out = 0;
        if ((pfds[i].revents & POLLIN) != 0) {
            out = (int16_t)(out | BA_OS_POLLIN_BIT);
        }
        if ((pfds[i].revents & POLLOUT) != 0) {
            out = (int16_t)(out | BA_OS_POLLOUT_BIT);
        }
        if ((pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            out = (int16_t)(out | BA_OS_POLLERR_BIT);
        }
        revents[i] = out;
    }

    if (pfds != stack_pfds) {
        free(pfds);
    }
    return (int32_t)rc;
}

int64_t ba_os_send_fd(int32_t sock_fd, const uint8_t *data, size_t data_len, int32_t send_fd) {
    if (sock_fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (!data || data_len == 0) {
        g_last_errno = EINVAL;
        return -1;
    }
    os_set_nosigpipe((int)sock_fd);

    struct iovec iov;
    /* sendmsg does not mutate iov_base; cast away const per POSIX. */
    iov.iov_base = (void *)(uintptr_t)data;
    iov.iov_len = os_clamp_io(data_len);

    union {
        struct cmsghdr align;
        char buf[CMSG_SPACE(sizeof(int))];
    } cmsg_buf;

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    if (send_fd >= 0) {
        memset(&cmsg_buf, 0, sizeof(cmsg_buf));
        msg.msg_control = cmsg_buf.buf;
        msg.msg_controllen = (socklen_t)sizeof(cmsg_buf.buf);
        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = (socklen_t)CMSG_LEN(sizeof(int));
        int fd_val = (int)send_fd;
        memcpy(CMSG_DATA(cmsg), &fd_val, sizeof(fd_val));
        msg.msg_controllen = cmsg->cmsg_len;
    }

    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    for (;;) {
        ssize_t n = sendmsg((int)sock_fd, &msg, flags);
        if (n >= 0) {
            return (int64_t)n;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            return -2;
        }
        g_last_errno = errno;
        return -1;
    }
}

int64_t ba_os_recv_fd(int32_t sock_fd, uint8_t *buf, size_t buf_len, int32_t *out_fd, size_t out_fd_len) {
    if (sock_fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (!buf || buf_len == 0 || !out_fd || out_fd_len < 1) {
        g_last_errno = EINVAL;
        return -1;
    }
    out_fd[0] = -1;

    struct iovec iov;
    iov.iov_base = buf;
    iov.iov_len = os_clamp_io(buf_len);

    union {
        struct cmsghdr align;
        char buf[CMSG_SPACE(sizeof(int) * 4)];
    } cmsg_buf;
    memset(&cmsg_buf, 0, sizeof(cmsg_buf));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.buf;
    msg.msg_controllen = (socklen_t)sizeof(cmsg_buf.buf);

    int flags = 0;
#ifdef MSG_CMSG_CLOEXEC
    flags |= MSG_CMSG_CLOEXEC;
#endif
    ssize_t n;
    for (;;) {
        n = recvmsg((int)sock_fd, &msg, flags);
        if (n >= 0) {
            break;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            return -2;
        }
        g_last_errno = errno;
        return -1;
    }

    int got_fd = -1;
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg != NULL; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            size_t data_bytes = (size_t)cmsg->cmsg_len >= (size_t)CMSG_LEN(0)
                ? (size_t)cmsg->cmsg_len - (size_t)CMSG_LEN(0)
                : 0;
            size_t nfds = data_bytes / sizeof(int);
            const unsigned char *p = CMSG_DATA(cmsg);
            for (size_t i = 0; i < nfds; i++) {
                int rfd = -1;
                memcpy(&rfd, p + i * sizeof(int), sizeof(int));
                if (rfd < 0) {
                    continue;
                }
                if (got_fd < 0) {
                    (void)ba_os_set_cloexec((int32_t)rfd, 1);
                    got_fd = rfd;
                } else {
                    (void)close(rfd);
                }
            }
        }
    }
    out_fd[0] = (int32_t)got_fd;
    return (int64_t)n;
}

#if !defined(__linux__)
static int os_shm_mkstemp(const char *suffix, char **out_tmpl) {
    const char *dir = getenv("TMPDIR");
    if (!dir || dir[0] == '\0') {
        dir = "/tmp";
    }
    size_t dlen = strlen(dir);
    while (dlen > 1 && dir[dlen - 1] == '/') {
        dlen--;
    }
    size_t slen = strlen(suffix);
    if (dlen > SIZE_MAX - slen - 1) {
        g_last_errno = ENAMETOOLONG;
        return -1;
    }
    char *tmpl = (char *)malloc(dlen + slen + 1);
    if (!tmpl) {
        g_last_errno = ENOMEM;
        return -1;
    }
    memcpy(tmpl, dir, dlen);
    memcpy(tmpl + dlen, suffix, slen + 1);
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        g_last_errno = errno;
        free(tmpl);
        return -1;
    }
    if (ba_os_set_cloexec((int32_t)fd, 1) < 0) {
        int saved = g_last_errno;
        (void)unlink(tmpl);
        (void)close(fd);
        free(tmpl);
        g_last_errno = saved;
        return -1;
    }
    *out_tmpl = tmpl;
    return fd;
}
#endif

int32_t ba_os_shm_create(uint64_t size) {
    if (size > (uint64_t)INT64_MAX) {
        g_last_errno = EOVERFLOW;
        return -1;
    }
    int fd = -1;
#if defined(__linux__)
    fd = memfd_create("ba_shm", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    if (fd < 0) {
        g_last_errno = errno;
        return -1;
    }
#else
    char *tmpl = NULL;
    fd = os_shm_mkstemp("/.ba-shm-XXXXXX", &tmpl);
    if (fd < 0) {
        return -1;
    }
    (void)unlink(tmpl);
    free(tmpl);
#endif
    while (ftruncate(fd, (off_t)size) != 0) {
        if (errno != EINTR) {
            g_last_errno = errno;
            (void)close(fd);
            return -1;
        }
    }
#if defined(__linux__)
    if (fcntl(fd, F_ADD_SEALS, F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW) != 0) {
        g_last_errno = errno;
        (void)close(fd);
        return -1;
    }
#endif
    return (int32_t)fd;
}

int32_t ba_os_shm_create_pair(uint64_t size, int32_t *out2, size_t out2_len) {
    if (!out2 || out2_len < 2) {
        g_last_errno = EINVAL;
        return -1;
    }
    if (size > (uint64_t)INT64_MAX) {
        g_last_errno = EOVERFLOW;
        return -1;
    }
#if defined(__linux__)
    int wfd = memfd_create("ba_pool", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    if (wfd < 0) {
        g_last_errno = errno;
        return -1;
    }
    while (ftruncate(wfd, (off_t)size) != 0) {
        if (errno != EINTR) {
            g_last_errno = errno;
            (void)close(wfd);
            return -1;
        }
    }
    if (fcntl(wfd, F_ADD_SEALS, F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW) != 0) {
        g_last_errno = errno;
        (void)close(wfd);
        return -1;
    }
    char proc_path[64];
    (void)snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", wfd);
    int rfd = open(proc_path, O_RDONLY | O_CLOEXEC);
    if (rfd < 0) {
        g_last_errno = errno;
        (void)close(wfd);
        return -1;
    }
#else
    char *tmpl = NULL;
    int wfd = os_shm_mkstemp("/.ba-pool-XXXXXX", &tmpl);
    if (wfd < 0) {
        return -1;
    }
    int rfd = open(tmpl, O_RDONLY | O_CLOEXEC);
    int open_err = errno;
    (void)unlink(tmpl);
    free(tmpl);
    if (rfd < 0) {
        (void)close(wfd);
        g_last_errno = open_err;
        return -1;
    }
    struct stat ws;
    struct stat rs;
    if (fstat(wfd, &ws) != 0 || fstat(rfd, &rs) != 0 ||
        ws.st_dev != rs.st_dev || ws.st_ino != rs.st_ino || rs.st_nlink != 0) {
        (void)close(wfd);
        (void)close(rfd);
        g_last_errno = EINVAL;
        return -1;
    }
    while (ftruncate(wfd, (off_t)size) != 0) {
        if (errno != EINTR) {
            g_last_errno = errno;
            (void)close(wfd);
            (void)close(rfd);
            return -1;
        }
    }
#endif
    out2[0] = (int32_t)wfd;
    out2[1] = (int32_t)rfd;
    return 0;
}

int32_t ba_os_shm_create_sealed(const uint8_t *data, size_t data_len) {
    if (data_len == 0 || !data || (uint64_t)data_len > (uint64_t)INT64_MAX) {
        g_last_errno = EINVAL;
        return -1;
    }
#if defined(__linux__)
    int fd = memfd_create("bsg1-region", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    if (fd < 0) {
        g_last_errno = errno;
        return -1;
    }
    while (ftruncate(fd, (off_t)data_len) != 0) {
        if (errno != EINTR) {
            g_last_errno = errno;
            (void)close(fd);
            return -1;
        }
    }
    if (os_pwrite_all(fd, 0, data, data_len) != 0) {
        int saved = g_last_errno;
        (void)close(fd);
        g_last_errno = saved;
        return -1;
    }
    int seals = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
    if (fcntl(fd, F_ADD_SEALS, seals) != 0) {
        g_last_errno = errno;
        (void)close(fd);
        return -1;
    }
    return (int32_t)fd;
#else
    const char *dir = getenv("TMPDIR");
    if (!dir || dir[0] == '\0') {
        dir = "/tmp";
    }
    size_t dlen = strlen(dir);
    while (dlen > 1 && dir[dlen - 1] == '/') {
        dlen--;
    }
    const char *suffix = "/.bsg1-region-XXXXXX";
    size_t slen = strlen(suffix);
    if (dlen > SIZE_MAX - slen - 1) {
        g_last_errno = ENAMETOOLONG;
        return -1;
    }
    char *tmpl = (char *)malloc(dlen + slen + 1);
    if (!tmpl) {
        g_last_errno = ENOMEM;
        return -1;
    }
    memcpy(tmpl, dir, dlen);
    memcpy(tmpl + dlen, suffix, slen + 1);
    int wfd = mkstemp(tmpl);
    if (wfd < 0) {
        g_last_errno = errno;
        free(tmpl);
        return -1;
    }
    (void)ba_os_set_cloexec((int32_t)wfd, 1);
    int rfd = open(tmpl, O_RDONLY | O_CLOEXEC);
    int open_err = errno;
    (void)unlink(tmpl);
    free(tmpl);
    if (rfd < 0) {
        (void)close(wfd);
        g_last_errno = open_err;
        return -1;
    }
    struct stat ws;
    struct stat rs;
    if (fstat(wfd, &ws) != 0 || fstat(rfd, &rs) != 0 ||
        ws.st_dev != rs.st_dev || ws.st_ino != rs.st_ino || rs.st_nlink != 0) {
        (void)close(wfd);
        (void)close(rfd);
        g_last_errno = EINVAL;
        return -1;
    }
    while (ftruncate(wfd, (off_t)data_len) != 0) {
        if (errno != EINTR) {
            g_last_errno = errno;
            (void)close(wfd);
            (void)close(rfd);
            return -1;
        }
    }
    if (os_pwrite_all(wfd, 0, data, data_len) != 0) {
        int saved = g_last_errno;
        (void)close(wfd);
        (void)close(rfd);
        g_last_errno = saved;
        return -1;
    }
    (void)close(wfd);
    return (int32_t)rfd;
#endif
}

int32_t ba_os_shm_write(int32_t fd, uint64_t off, const uint8_t *data, size_t data_len) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (data_len == 0) {
        return 0;
    }
    if (!data) {
        g_last_errno = EINVAL;
        return -1;
    }
    return (int32_t)os_pwrite_all((int)fd, off, data, data_len);
}

int32_t ba_os_shm_read(int32_t fd, uint64_t off, uint8_t *buf, size_t buf_len) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (buf_len == 0) {
        return 0;
    }
    if (!buf) {
        g_last_errno = EINVAL;
        return -1;
    }
    if (off > (uint64_t)INT64_MAX || (uint64_t)buf_len > (uint64_t)INT64_MAX - off) {
        g_last_errno = EOVERFLOW;
        return -1;
    }
    size_t done = 0;
    while (done < buf_len) {
        ssize_t r = pread((int)fd, buf + done, os_clamp_io(buf_len - done), (off_t)(off + done));
        if (r > 0) {
            done += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            g_last_errno = r == 0 ? EIO : errno;
            return -1;
        }
    }
    return 0;
}

int64_t ba_os_shm_size(int32_t fd) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    struct stat st;
    if (fstat((int)fd, &st) != 0) {
        g_last_errno = errno;
        return -1;
    }
    return (int64_t)st.st_size;
}

/* =========================================================================
 * 14. Inherited fds, stdout flush, env, ct_eq, dlopen
 * ========================================================================= */

static int os_parse_fd_name(const char *name, int *out_fd) {
    if (!name || name[0] == '\0') {
        return 0;
    }
    long val = 0;
    for (const char *p = name; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') {
            return 0;
        }
        int digit = *p - '0';
        if (val > ((long)INT_MAX - digit) / 10) {
            return 0;
        }
        val = val * 10 + digit;
    }
    *out_fd = (int)val;
    return 1;
}

void ba_os_close_inherited_fds(void) {
#if defined(__linux__)
    const char *fd_dir = "/proc/self/fd";
#else
    const char *fd_dir = "/dev/fd";
#endif
    DIR *dir = opendir(fd_dir);
    if (!dir) {
        return;
    }
    int dfd = dirfd(dir);

    int *to_close = NULL;
    size_t count = 0;
    size_t cap = 0;

    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        int fd = -1;
        if (!os_parse_fd_name(ent->d_name, &fd)) {
            continue;
        }
        if (fd < 3 || fd == dfd) {
            continue;
        }
        if (count == cap) {
            size_t next_cap = cap == 0 ? 64 : cap * 2;
            if (next_cap < cap || next_cap > SIZE_MAX / sizeof(int)) {
                (void)close(fd);
                continue;
            }
            int *grown = (int *)realloc(to_close, next_cap * sizeof(int));
            if (!grown) {
                (void)close(fd);
                continue;
            }
            to_close = grown;
            cap = next_cap;
        }
        to_close[count++] = fd;
    }
    (void)closedir(dir);

    for (size_t i = 0; i < count; i++) {
        (void)close(to_close[i]);
    }
    free(to_close);
}

void ba_os_flush_stdout(void) {
    (void)fflush(stdout);
}

int32_t ba_os_setenv(const uint8_t *k, size_t klen, const uint8_t *v, size_t vlen) {
    char *kc = os_dup_cstr(k, klen, 0);
    if (!kc) {
        return -1;
    }
    char *vc = os_dup_cstr(v, vlen, 1);
    if (!vc) {
        free(kc);
        return -1;
    }
    int rc = setenv(kc, vc, 1);
    int saved = errno;
    free(kc);
    free(vc);
    if (rc != 0) {
        g_last_errno = saved;
        return -1;
    }
    return 0;
}

int32_t ba_os_ct_eq(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    if (alen != blen) {
        return 0;
    }
    if (alen == 0) {
        return 1;
    }
    if (!a || !b) {
        return 0;
    }
    volatile uint8_t diff = 0;
    for (size_t i = 0; i < alen; i++) {
        diff = (uint8_t)(diff | (uint8_t)(a[i] ^ b[i]));
    }
    return diff == 0 ? 1 : 0;
}

uint64_t ba_os_dlopen_nodelete(const uint8_t *path, size_t path_len) {
    char *copy = os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return 0;
    }
    (void)dlerror();
    os_tls_save_dlerr(NULL);
    void *h = dlopen(copy, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!h) {
        const char *err = dlerror();
        os_tls_save_dlerr(err ? err : "dlopen failed");
    }
    free(copy);
    return (uint64_t)(uintptr_t)h;
}

uint64_t ba_os_dlsym(uint64_t handle, const uint8_t *name, size_t name_len) {
    if (!handle) {
        os_tls_save_dlerr("dlsym: null handle");
        g_last_errno = EINVAL;
        return 0;
    }
    char *copy = os_dup_cstr(name, name_len, 0);
    if (!copy) {
        return 0;
    }
    (void)dlerror();
    os_tls_save_dlerr(NULL);
    void *sym = dlsym((void *)(uintptr_t)handle, copy);
    const char *err = dlerror();
    if (err) {
        os_tls_save_dlerr(err);
    }
    free(copy);
    return (uint64_t)(uintptr_t)sym;
}

int32_t ba_os_dlerror(void) {
    ba_tls_buf_t *t = os_tls_get(0);
    if (t && t->dlerr && t->dlerr_len > 0) {
        return os_tls_set((const uint8_t *)t->dlerr, t->dlerr_len, 0, 0, 0) == 0 ? 0 : -1;
    }
    const char *err = dlerror();
    if (err && err[0] != '\0') {
        return os_tls_set((const uint8_t *)err, strlen(err), 0, 0, 0) == 0 ? 0 : -1;
    }
    return 1;
}

uint64_t ba_os_call_u64_fn0(uint64_t fn_addr) {
    if (fn_addr == 0) {
        return 0;
    }
    typedef uint64_t (*u64_fn0_t)(void);
    uintptr_t raw = (uintptr_t)fn_addr;
    u64_fn0_t fn = NULL;
    _Static_assert(sizeof(fn) == sizeof(raw), "function pointer size mismatch");
    memcpy(&fn, &raw, sizeof(fn));
    return fn();
}

/* =========================================================================
 * 15. Child process spawn (with passed fd), waitpid_nb, kill
 * ========================================================================= */

static void os_free_strv(char **v, size_t n) {
    if (!v) {
        return;
    }
    for (size_t i = 0; i < n; i++) {
        free(v[i]);
    }
    free(v);
}

static char **os_parse_bsl_cstrs(const uint8_t *bsl, size_t bsl_len, size_t *out_count) {
    *out_count = 0;
    if (bsl_len == 0) {
        char **empty = (char **)calloc(1, sizeof(char *));
        if (!empty) {
            g_last_errno = ENOMEM;
        }
        return empty;
    }
    if (!bsl || bsl_len < 4) {
        g_last_errno = EINVAL;
        return NULL;
    }
    uint32_t count = os_get_u32_le(bsl);
    if ((size_t)count > (bsl_len - 4) / 4) {
        g_last_errno = EINVAL;
        return NULL;
    }
    char **arr = (char **)calloc((size_t)count + 1, sizeof(char *));
    if (!arr) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    size_t pos = 4;
    for (uint32_t i = 0; i < count; i++) {
        if (pos + 4 > bsl_len) {
            os_free_strv(arr, i);
            g_last_errno = EINVAL;
            return NULL;
        }
        uint32_t n = os_get_u32_le(bsl + pos);
        pos += 4;
        if ((size_t)n > bsl_len - pos) {
            os_free_strv(arr, i);
            g_last_errno = EINVAL;
            return NULL;
        }
        char *s = os_dup_cstr(bsl + pos, (size_t)n, 1);
        if (!s) {
            os_free_strv(arr, i);
            return NULL;
        }
        arr[i] = s;
        pos += (size_t)n;
    }
    arr[count] = NULL;
    *out_count = (size_t)count;
    return arr;
}

static char **os_build_merged_env(
    char **kv,
    size_t kv_count,
    char **unset,
    size_t unset_count,
    size_t *out_count
) {
    *out_count = 0;
    if ((kv_count & 1u) != 0) {
        g_last_errno = EINVAL;
        return NULL;
    }
    for (size_t u = 0; u < unset_count; u++) {
        if (unset[u][0] == '\0' || strchr(unset[u], '=') != NULL) {
            g_last_errno = EINVAL;
            return NULL;
        }
    }
    char **base = os_get_environ();
    size_t base_n = 0;
    if (base) {
        while (base[base_n] != NULL) {
            base_n++;
        }
    }
    size_t pairs = kv_count / 2;
    size_t cap = base_n + pairs + 1;
    char **envp = (char **)calloc(cap, sizeof(char *));
    if (!envp) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    size_t n = 0;
    for (size_t i = 0; i < base_n; i++) {
        int drop = 0;
        for (size_t u = 0; u < unset_count; u++) {
            size_t ul = strlen(unset[u]);
            if (strncmp(base[i], unset[u], ul) == 0 && base[i][ul] == '=') {
                drop = 1;
                break;
            }
        }
        if (drop) {
            continue;
        }
        size_t len = strlen(base[i]);
        char *c = (char *)malloc(len + 1);
        if (!c) {
            os_free_strv(envp, n);
            g_last_errno = ENOMEM;
            return NULL;
        }
        memcpy(c, base[i], len + 1);
        envp[n++] = c;
    }
    for (size_t i = 0; i < kv_count; i += 2) {
        const char *k = kv[i];
        const char *v = kv[i + 1];
        size_t kl = strlen(k);
        size_t vl = strlen(v);
        if (kl == 0 || strchr(k, '=') != NULL) {
            os_free_strv(envp, n);
            g_last_errno = EINVAL;
            return NULL;
        }
        char *entry = (char *)malloc(kl + 1 + vl + 1);
        if (!entry) {
            os_free_strv(envp, n);
            g_last_errno = ENOMEM;
            return NULL;
        }
        memcpy(entry, k, kl);
        entry[kl] = '=';
        memcpy(entry + kl + 1, v, vl + 1);

        int replaced = 0;
        for (size_t j = 0; j < n; j++) {
            if (strncmp(envp[j], k, kl) == 0 && envp[j][kl] == '=') {
                free(envp[j]);
                envp[j] = entry;
                replaced = 1;
                break;
            }
        }
        if (!replaced) {
            envp[n++] = entry;
        }
    }
    envp[n] = NULL;
    *out_count = n;
    return envp;
}

#if !defined(__APPLE__)
static void os_child_close_except(int keep_a, int keep_b) {
    /* Normalize keep_a <= keep_b, ignoring values < 3. */
    if (keep_a < 3) {
        keep_a = -1;
    }
    if (keep_b < 3) {
        keep_b = -1;
    }
    if (keep_a == keep_b) {
        keep_b = -1;
    }
    if (keep_a < 0 && keep_b >= 0) {
        keep_a = keep_b;
        keep_b = -1;
    } else if (keep_a >= 0 && keep_b >= 0 && keep_a > keep_b) {
        int t = keep_a;
        keep_a = keep_b;
        keep_b = t;
    }

#if defined(__linux__) && defined(SYS_close_range)
    int ok = 1;
    if (keep_a < 0) {
        if (syscall(SYS_close_range, 3u, ~0u, 0u) != 0) {
            ok = 0;
        }
    } else if (keep_b < 0) {
        if (keep_a > 3 && syscall(SYS_close_range, 3u, (unsigned)(keep_a - 1), 0u) != 0) {
            ok = 0;
        }
        if (ok && syscall(SYS_close_range, (unsigned)(keep_a + 1), ~0u, 0u) != 0) {
            ok = 0;
        }
    } else {
        if (keep_a > 3 && syscall(SYS_close_range, 3u, (unsigned)(keep_a - 1), 0u) != 0) {
            ok = 0;
        }
        if (ok && keep_b > keep_a + 1 &&
            syscall(SYS_close_range, (unsigned)(keep_a + 1), (unsigned)(keep_b - 1), 0u) != 0) {
            ok = 0;
        }
        if (ok && syscall(SYS_close_range, (unsigned)(keep_b + 1), ~0u, 0u) != 0) {
            ok = 0;
        }
    }
    if (ok) {
        return;
    }
#endif
    long max_fd = sysconf(_SC_OPEN_MAX);
    if (max_fd < 0 || max_fd > 65536) {
        max_fd = 65536;
    }
    for (int fd = 3; fd < (int)max_fd; fd++) {
        if (fd != keep_a && fd != keep_b) {
            (void)close(fd);
        }
    }
}
#endif

int64_t ba_os_spawn_worker(
    const uint8_t *exe,
    size_t exe_len,
    const uint8_t *argv_bsl,
    size_t argv_len,
    const uint8_t *env_bsl,
    size_t env_len,
    const uint8_t *unset_bsl,
    size_t unset_len,
    int32_t pass_fd,
    int32_t target_fd,
    const uint8_t *stderr_path,
    size_t stderr_len,
    int32_t stdout_null
) {
    char *exe_c = os_dup_cstr(exe, exe_len, 0);
    if (!exe_c) {
        return -1;
    }
    size_t argc = 0;
    char **argv = os_parse_bsl_cstrs(argv_bsl, argv_len, &argc);
    if (!argv) {
        free(exe_c);
        return -1;
    }
    if (argc == 0) {
        /* Ensure argv[0] is always present. */
        free(argv);
        argv = (char **)calloc(2, sizeof(char *));
        if (!argv) {
            free(exe_c);
            g_last_errno = ENOMEM;
            return -1;
        }
        argv[0] = os_dup_cstr(exe, exe_len, 0);
        if (!argv[0]) {
            free(argv);
            free(exe_c);
            return -1;
        }
        argc = 1;
    }

    size_t kv_n = 0;
    char **kv = os_parse_bsl_cstrs(env_bsl, env_len, &kv_n);
    if (!kv) {
        os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }
    size_t unset_n = 0;
    char **unset = os_parse_bsl_cstrs(unset_bsl, unset_len, &unset_n);
    if (!unset) {
        os_free_strv(kv, kv_n);
        os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }
    size_t env_n = 0;
    char **envp = os_build_merged_env(kv, kv_n, unset, unset_n, &env_n);
    os_free_strv(unset, unset_n);
    os_free_strv(kv, kv_n);
    if (!envp) {
        os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }

    int err_fd = -1;
    if (stderr_len > 0) {
        /* Fall back to inheriting stderr if creating parent dir or opening fails. */
        if (ba_os_mkdir_parent_0700(stderr_path, stderr_len) == 0) {
            char *sp = os_dup_cstr(stderr_path, stderr_len, 0);
            if (sp) {
                int oflags = O_WRONLY | O_CREAT | O_CLOEXEC;
                struct stat est;
                if (stat(sp, &est) == 0 && est.st_size > (off_t)(2 * 1024 * 1024)) {
                    oflags |= O_TRUNC;
                } else {
                    oflags |= O_APPEND;
                }
                err_fd = open(sp, oflags, 0600);
                free(sp);
            }
        }
    }
    int redir_stdout_null = (stdout_null != 0 && target_fd != 1);

#if defined(__APPLE__)
    posix_spawnattr_t attr;
    posix_spawn_file_actions_t fa;
    int rc = posix_spawnattr_init(&attr);
    if (rc != 0) {
        if (err_fd >= 0) {
            (void)close(err_fd);
        }
        os_free_strv(envp, env_n);
        os_free_strv(argv, argc);
        free(exe_c);
        g_last_errno = rc;
        return -1;
    }
    rc = posix_spawn_file_actions_init(&fa);
    if (rc != 0) {
        (void)posix_spawnattr_destroy(&attr);
        if (err_fd >= 0) {
            (void)close(err_fd);
        }
        os_free_strv(envp, env_n);
        os_free_strv(argv, argc);
        free(exe_c);
        g_last_errno = rc;
        return -1;
    }

    sigset_t sigdef;
    (void)sigemptyset(&sigdef);
    (void)sigaddset(&sigdef, SIGPIPE);
    (void)sigaddset(&sigdef, SIGINT);
    (void)sigaddset(&sigdef, SIGTERM);
    (void)sigaddset(&sigdef, SIGHUP);
    (void)posix_spawnattr_setsigdefault(&attr, &sigdef);
    (void)posix_spawnattr_setflags(&attr, (short)(POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETSIGDEF));

    int replaces_target = (pass_fd >= 0 && target_fd >= 0 && pass_fd != target_fd);
    if (!(replaces_target && target_fd == 0)) {
        (void)posix_spawn_file_actions_addinherit_np(&fa, 0);
    }
    if (!redir_stdout_null && !(replaces_target && target_fd == 1)) {
        (void)posix_spawn_file_actions_addinherit_np(&fa, 1);
    }
    if (err_fd >= 0) {
        if (!(replaces_target && target_fd == 2)) {
            if (err_fd == 2) {
                (void)posix_spawn_file_actions_addinherit_np(&fa, 2);
            } else {
                (void)posix_spawn_file_actions_adddup2(&fa, err_fd, 2);
            }
        }
    } else if (!(replaces_target && target_fd == 2)) {
        (void)posix_spawn_file_actions_addinherit_np(&fa, 2);
    }
    if (pass_fd >= 0 && target_fd >= 0) {
        if (pass_fd == target_fd) {
            if (target_fd >= 3) {
                (void)posix_spawn_file_actions_addinherit_np(&fa, (int)target_fd);
            }
        } else {
            (void)posix_spawn_file_actions_adddup2(&fa, (int)pass_fd, (int)target_fd);
        }
    }
    if (redir_stdout_null) {
        (void)posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0);
    }

    pid_t pid = -1;
    rc = posix_spawn(&pid, exe_c, &fa, &attr, argv, envp);
    (void)posix_spawn_file_actions_destroy(&fa);
    (void)posix_spawnattr_destroy(&attr);
    if (err_fd >= 0) {
        (void)close(err_fd);
    }
    os_free_strv(envp, env_n);
    os_free_strv(argv, argc);
    free(exe_c);
    if (rc != 0) {
        g_last_errno = rc;
        return -1;
    }
    return (int64_t)pid;
#else
    int epipe[2] = { -1, -1 };
    if (pipe2(epipe, O_CLOEXEC) != 0) {
        g_last_errno = errno;
        if (err_fd >= 0) {
            (void)close(err_fd);
        }
        os_free_strv(envp, env_n);
        os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }

#if defined(__linux__)
    pid_t parent_pid = getpid();
#endif
    pid_t pid = fork();
    if (pid < 0) {
        g_last_errno = errno;
        (void)close(epipe[0]);
        (void)close(epipe[1]);
        if (err_fd >= 0) {
            (void)close(err_fd);
        }
        os_free_strv(envp, env_n);
        os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }

    if (pid == 0) {
        (void)close(epipe[0]);
#if defined(__linux__)
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parent_pid) {
            _exit(127);
        }
#endif
        int pfd = (int)pass_fd;
        int tfd = (int)target_fd;
        int efd = epipe[1];

        /* Avoid clobbering efd if target_fd or a redirected stdio fd equals efd. */
        if ((pfd >= 0 && tfd >= 0 && tfd == efd) ||
            (redir_stdout_null && efd == 1) ||
            (err_fd >= 0 && efd == 2)) {
            int moved = fcntl(efd, F_DUPFD_CLOEXEC, 3);
            if (moved >= 0) {
                (void)close(efd);
                efd = moved;
            }
        }
        if (err_fd >= 0) {
            if (err_fd != 2) {
                if (pfd == 2) {
                    pfd = fcntl(pfd, F_DUPFD_CLOEXEC, 3);
                }
                if (dup2(err_fd, 2) < 0) {
                    int e = errno;
                    (void)write(efd, &e, sizeof(e));
                    _exit(127);
                }
            } else {
                if (fcntl(2, F_SETFD, 0) < 0) {
                    int e = errno;
                    (void)write(efd, &e, sizeof(e));
                    _exit(127);
                }
            }
        }
        if (pfd >= 0 && tfd >= 0) {
            if (pfd != tfd) {
                if (dup2(pfd, tfd) < 0) {
                    int e = errno;
                    (void)write(efd, &e, sizeof(e));
                    _exit(127);
                }
            } else {
                if (fcntl(tfd, F_SETFD, 0) < 0) {
                    int e = errno;
                    (void)write(efd, &e, sizeof(e));
                    _exit(127);
                }
            }
        }
        if (redir_stdout_null) {
            int nfd = open("/dev/null", O_WRONLY | O_CLOEXEC);
            if (nfd < 0) {
                int e = errno;
                (void)write(efd, &e, sizeof(e));
                _exit(127);
            }
            if (nfd != 1) {
                if (dup2(nfd, 1) < 0) {
                    int e = errno;
                    (void)close(nfd);
                    (void)write(efd, &e, sizeof(e));
                    _exit(127);
                }
                (void)close(nfd);
            } else {
                if (fcntl(1, F_SETFD, 0) < 0) {
                    int e = errno;
                    (void)write(efd, &e, sizeof(e));
                    _exit(127);
                }
            }
        }
        os_child_close_except((pfd >= 0 && tfd >= 0) ? tfd : -1, efd);

        (void)signal(SIGPIPE, SIG_DFL);
        (void)signal(SIGINT, SIG_DFL);
        (void)signal(SIGTERM, SIG_DFL);
        (void)signal(SIGHUP, SIG_DFL);

        (void)execve(exe_c, argv, envp);
        int e = errno;
        (void)write(efd, &e, sizeof(e));
        _exit(127);
    }

    (void)close(epipe[1]);
    if (err_fd >= 0) {
        (void)close(err_fd);
    }
    os_free_strv(envp, env_n);
    os_free_strv(argv, argc);
    free(exe_c);

    int child_err = 0;
    ssize_t r;
    do {
        r = read(epipe[0], &child_err, sizeof(child_err));
    } while (r < 0 && errno == EINTR);
    (void)close(epipe[0]);

    if (r == (ssize_t)sizeof(child_err) && child_err != 0) {
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
        }
        g_last_errno = child_err;
        return -1;
    }
    return (int64_t)pid;
#endif
}

int64_t ba_os_spawn_with_fd(
    const uint8_t *exe,
    size_t exe_len,
    const uint8_t *argv_bsl,
    size_t argv_len,
    const uint8_t *env_bsl,
    size_t env_len,
    int32_t pass_fd,
    int32_t target_fd,
    const uint8_t *stderr_path,
    size_t stderr_len
) {
    return ba_os_spawn_worker(
        exe, exe_len,
        argv_bsl, argv_len,
        env_bsl, env_len,
        NULL, 0,
        pass_fd, target_fd,
        stderr_path, stderr_len,
        0
    );
}

int32_t ba_os_waitpid_nb(int64_t pid, int32_t *out_status, size_t out_len) {
    if (pid <= 0 || !out_status || out_len < 2) {
        g_last_errno = EINVAL;
        return -1;
    }
    out_status[0] = 0;
    out_status[1] = 0;
    int st = 0;
    pid_t r;
    do {
        r = waitpid((pid_t)pid, &st, WNOHANG);
    } while (r < 0 && errno == EINTR);
    if (r == 0) {
        return 0;
    }
    if (r < 0) {
        g_last_errno = errno;
        return -1;
    }
    if (WIFEXITED(st)) {
        out_status[0] = (int32_t)WEXITSTATUS(st);
        out_status[1] = 0;
    } else if (WIFSIGNALED(st)) {
        out_status[0] = -1;
        out_status[1] = (int32_t)WTERMSIG(st);
    }
    return 1;
}

int32_t ba_os_kill(int64_t pid, int32_t sig) {
    if (pid <= 0) {
        g_last_errno = EINVAL;
        return -1;
    }
    if (kill((pid_t)pid, (int)sig) != 0) {
        g_last_errno = errno;
        return -1;
    }
    return 0;
}

void ba_os_exit_now(int32_t code) {
    _exit((int)code);
}
