/* SPDX-License-Identifier: MIT */
/*
 * Portable C11 OS shim for pure-Blood ba_bench (bench_os.c + os.blood).
 * Thread-safe across Linux, macOS and Windows.  Zero external dependencies
 * beyond libc and the platform libraries already linked by package.blood.
 */
#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _WIN32
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#endif
#endif

#include <errno.h>
#include <limits.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <afunix.h>
#include <bcrypt.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <process.h>
#include <wchar.h>
#ifndef ENOTSOCK
#define ENOTSOCK WSAENOTSOCK
#endif
#ifndef ENAMETOOLONG
#define ENAMETOOLONG 38
#endif
#ifndef EIO
#define EIO 5
#endif
#ifndef ENOMEM
#define ENOMEM 12
#endif
#ifndef EINVAL
#define EINVAL 22
#endif
#else
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/random.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <libproc.h>
#include <sys/proc.h>
#include <sys/proc_info.h>
#include <sys/sysctl.h>
#endif
#endif

#if defined(__APPLE__)
#ifndef KERN_ARGMAX
#define KERN_ARGMAX 8
#endif
#ifndef KERN_PROCARGS2
#define KERN_PROCARGS2 49
#endif
#endif

/* =========================================================================
 * Small cross-platform primitives: mutexes, locking, error state
 * ========================================================================= */

static _Thread_local int32_t g_err = 0;
static _Thread_local int32_t g_raw = 0;

static int32_t bos_seterr(int32_t code, int32_t raw) {
    g_err = code;
    g_raw = raw;
    return -1;
}

#ifdef _WIN32
static SRWLOCK g_table_lock = SRWLOCK_INIT;
static void table_lock(void) { AcquireSRWLockExclusive(&g_table_lock); }
static void table_unlock(void) { ReleaseSRWLockExclusive(&g_table_lock); }
#else
static pthread_mutex_t g_table_lock = PTHREAD_MUTEX_INITIALIZER;
static void table_lock(void) { (void)pthread_mutex_lock(&g_table_lock); }
static void table_unlock(void) { (void)pthread_mutex_unlock(&g_table_lock); }
#endif

typedef struct bos_mlock {
#ifdef _WIN32
    CRITICAL_SECTION cs;
#else
    pthread_mutex_t m;
#endif
} bos_mlock;

static void mlock_init(bos_mlock *l) {
#ifdef _WIN32
    InitializeCriticalSection(&l->cs);
#else
    (void)pthread_mutex_init(&l->m, NULL);
#endif
}
static void mlock_destroy(bos_mlock *l) {
#ifdef _WIN32
    DeleteCriticalSection(&l->cs);
#else
    (void)pthread_mutex_destroy(&l->m);
#endif
}
static void mlock_lock(bos_mlock *l) {
#ifdef _WIN32
    EnterCriticalSection(&l->cs);
#else
    (void)pthread_mutex_lock(&l->m);
#endif
}
static void mlock_unlock(bos_mlock *l) {
#ifdef _WIN32
    LeaveCriticalSection(&l->cs);
#else
    (void)pthread_mutex_unlock(&l->m);
#endif
}

/* Process-wide TMPDIR environment guard (B02): coordinates saving/restoring
 * process TMPDIR (TMP/TEMP on Windows) with concurrent spawns that read it. */
#ifdef _WIN32
static SRWLOCK g_tmp_env_mtx = SRWLOCK_INIT;
static void tmp_env_lock(void) { AcquireSRWLockExclusive(&g_tmp_env_mtx); }
static void tmp_env_unlock(void) { ReleaseSRWLockExclusive(&g_tmp_env_mtx); }
static const wchar_t *const g_tmp_env_names[3] = { L"TMPDIR", L"TMP", L"TEMP" };
static int g_tmp_env_held = 0;
static int g_tmp_env_saved = 0;
static int g_tmp_env_was_set[3] = { 0, 0, 0 };
static wchar_t *g_tmp_env_vals[3] = { NULL, NULL, NULL };

uint64_t ba_bos_env_tmp_lock_save(void) {
    tmp_env_lock();
    g_tmp_env_held = 1;
    wchar_t *vals[3] = { NULL, NULL, NULL };
    int was[3] = { 0, 0, 0 };
    for (int i = 0; i < 3; i++) {
        DWORD need = GetEnvironmentVariableW(g_tmp_env_names[i], NULL, 0);
        if (need == 0u) {
            DWORD e = GetLastError();
            if (e == ERROR_SUCCESS) {
                wchar_t *v = (wchar_t *)calloc(1u, sizeof(wchar_t));
                if (!v) {
                    for (int j = 0; j < i; j++) free(vals[j]);
                    g_tmp_env_held = 0;
                    tmp_env_unlock();
                    bos_seterr(11, ENOMEM);
                    return 0u;
                }
                vals[i] = v;
                was[i] = 1;
            }
            continue;
        }
        wchar_t *v = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
        if (!v) {
            for (int j = 0; j < i; j++) free(vals[j]);
            g_tmp_env_held = 0;
            tmp_env_unlock();
            bos_seterr(11, ENOMEM);
            return 0u;
        }
        DWORD got = GetEnvironmentVariableW(g_tmp_env_names[i], v, need);
        if (got == 0u || got >= need) {
            free(v);
            continue;
        }
        v[got] = 0;
        vals[i] = v;
        was[i] = 1;
    }
    for (int i = 0; i < 3; i++) {
        free(g_tmp_env_vals[i]);
        g_tmp_env_vals[i] = vals[i];
        g_tmp_env_was_set[i] = was[i];
    }
    g_tmp_env_saved = 1;
    return 1u;
}

void ba_bos_env_tmp_restore_unlock(void) {
    if (!g_tmp_env_held) return;
    if (g_tmp_env_saved) {
        for (int i = 0; i < 3; i++) {
            if (g_tmp_env_was_set[i] && g_tmp_env_vals[i]) {
                (void)SetEnvironmentVariableW(g_tmp_env_names[i], g_tmp_env_vals[i]);
            } else {
                (void)SetEnvironmentVariableW(g_tmp_env_names[i], NULL);
            }
            free(g_tmp_env_vals[i]);
            g_tmp_env_vals[i] = NULL;
            g_tmp_env_was_set[i] = 0;
        }
        g_tmp_env_saved = 0;
    }
    g_tmp_env_held = 0;
    tmp_env_unlock();
}
#else
static pthread_mutex_t g_tmp_env_mtx = PTHREAD_MUTEX_INITIALIZER;
static void tmp_env_lock(void) { (void)pthread_mutex_lock(&g_tmp_env_mtx); }
static void tmp_env_unlock(void) { (void)pthread_mutex_unlock(&g_tmp_env_mtx); }
static int g_tmp_env_held = 0;
static int g_tmp_env_saved = 0;
static int g_tmp_env_was_set = 0;
static char *g_tmp_env_val = NULL;

uint64_t ba_bos_env_tmp_lock_save(void) {
    tmp_env_lock();
    g_tmp_env_held = 1;
    const char *v = getenv("TMPDIR");
    char *copy = NULL;
    int was = 0;
    if (v) {
        was = 1;
        size_t n = strlen(v) + 1u;
        copy = (char *)malloc(n);
        if (!copy) {
            g_tmp_env_held = 0;
            tmp_env_unlock();
            bos_seterr(11, ENOMEM);
            return 0u;
        }
        memcpy(copy, v, n);
    }
    free(g_tmp_env_val);
    g_tmp_env_val = copy;
    g_tmp_env_was_set = was;
    g_tmp_env_saved = 1;
    return 1u;
}

void ba_bos_env_tmp_restore_unlock(void) {
    if (!g_tmp_env_held) return;
    if (g_tmp_env_saved) {
        if (g_tmp_env_was_set && g_tmp_env_val) {
            (void)setenv("TMPDIR", g_tmp_env_val, 1);
        } else {
            (void)unsetenv("TMPDIR");
        }
        free(g_tmp_env_val);
        g_tmp_env_val = NULL;
        g_tmp_env_saved = 0;
        g_tmp_env_was_set = 0;
    }
    g_tmp_env_held = 0;
    tmp_env_unlock();
}
#endif

#ifndef _WIN32
static int32_t err_from_posix(int e) {
    if (e == 0) return 0;
    if (e == ENOENT || e == ENOTDIR) return 1;
    if (e == ECONNREFUSED) return 2;
    if (e == ECONNRESET || e == ECONNABORTED) return 3;
    if (e == EPIPE) return 5;
    if (e == EACCES || e == EPERM) return 6;
    if (e == EAGAIN || e == EWOULDBLOCK) return 7;
    if (e == ETIMEDOUT) return 8;
    if (e == EINTR) return 9;
    if (e == ESRCH) return 10;
    return 11;
}
static int32_t bos_fail_posix(int e) {
    if (e == 0) e = EIO;
    g_err = err_from_posix(e);
    g_raw = e;
    return -1;
}
static int64_t bos_fail64_posix(int e) { return (int64_t)bos_fail_posix(e); }
#else
static int32_t err_from_win(DWORD e) {
    switch (e) {
        case ERROR_SUCCESS: return 0;
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND:
        case ERROR_INVALID_NAME:
        case ERROR_MOD_NOT_FOUND: return 1;
        case WSAECONNREFUSED: return 2;
        case WSAECONNRESET:
        case WSAECONNABORTED:
        case ERROR_CONNECTION_ABORTED: return 3;
        case ERROR_HANDLE_EOF:
        case ERROR_BROKEN_PIPE:
        case ERROR_NO_DATA: return 4;
        case ERROR_PIPE_NOT_CONNECTED: return 5;
        case ERROR_ACCESS_DENIED:
        case ERROR_PRIVILEGE_NOT_HELD: return 6;
        case WSAEWOULDBLOCK:
        case WSAEINPROGRESS:
        case ERROR_IO_PENDING: return 7;
        case WSAETIMEDOUT:
        case ERROR_TIMEOUT: return 8;
        case WSAEINTR:
        case ERROR_OPERATION_ABORTED: return 9;
        case ERROR_NOT_FOUND: return 1;
        default: return 11;
    }
}
static int32_t bos_fail_win(DWORD e) {
    if (e == 0) e = ERROR_GEN_FAILURE;
    g_err = err_from_win(e);
    g_raw = (int32_t)e;
    return -1;
}
static int64_t bos_fail64_win(DWORD e) { return (int64_t)bos_fail_win(e); }
static int32_t bos_fail_wsa(void) { return bos_fail_win((DWORD)WSAGetLastError()); }
static int64_t bos_fail64_wsa(void) { return (int64_t)bos_fail_wsa(); }
static int32_t bos_fail_last(void) { return bos_fail_win(GetLastError()); }
static int64_t bos_fail64_last(void) { return (int64_t)bos_fail_last(); }

static INIT_ONCE g_wsa_once = INIT_ONCE_STATIC_INIT;
static int g_wsa_ok = 0;
static BOOL CALLBACK bos_wsa_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    WSADATA d;
    g_wsa_ok = (WSAStartup(MAKEWORD(2, 2), &d) == 0) ? 1 : 0;
    return TRUE;
}
static int bos_net_init(void) {
    if (!InitOnceExecuteOnce(&g_wsa_once, bos_wsa_init_cb, NULL, NULL) || !g_wsa_ok) {
        (void)bos_seterr(11, WSAENETDOWN);
        return -1;
    }
    return 0;
}
#endif

/* =========================================================================
 * Thread-local byte buffer
 * ========================================================================= */

typedef struct bos_tls {
    uint8_t *data;
    size_t len;
    size_t cap;
} bos_tls;

#ifdef _WIN32
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_tls_fls = FLS_OUT_OF_INDEXES;
static _Thread_local bos_tls *g_tls_ptr = NULL;

static VOID WINAPI bos_tls_destroy(PVOID raw) {
    bos_tls *t = (bos_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}
static BOOL CALLBACK bos_tls_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    g_tls_fls = FlsAlloc(bos_tls_destroy);
    return g_tls_fls != FLS_OUT_OF_INDEXES ? TRUE : FALSE;
}
static bos_tls *tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    bos_tls *t = (bos_tls *)calloc(1, sizeof(bos_tls));
    if (!t) { g_err = 11; g_raw = ENOMEM; return NULL; }
    if (!InitOnceExecuteOnce(&g_tls_once, bos_tls_init_cb, NULL, NULL) ||
        !FlsSetValue(g_tls_fls, t)) {
        free(t);
        g_err = 11; g_raw = ENOMEM;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}
#else
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tls_key;
static _Thread_local bos_tls *g_tls_ptr = NULL;

static void bos_tls_destroy_ptr(void *raw) {
    bos_tls *t = (bos_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}
static void bos_tls_key_init(void) {
    (void)pthread_key_create(&g_tls_key, bos_tls_destroy_ptr);
}
static bos_tls *tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    bos_tls *t = (bos_tls *)calloc(1, sizeof(bos_tls));
    if (!t) { g_err = 11; g_raw = ENOMEM; return NULL; }
    (void)pthread_once(&g_tls_once, bos_tls_key_init);
    if (pthread_setspecific(g_tls_key, t) != 0) {
        free(t);
        g_err = 11; g_raw = ENOMEM;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}
#endif

static int32_t tls_set(const void *ptr, size_t len) {
    bos_tls *t = tls_get(1);
    if (!t) return -1;
    if (len > t->cap) {
        size_t cap = t->cap ? t->cap : 64u;
        while (cap < len) {
            if (cap > SIZE_MAX / 2u) { cap = len; break; }
            cap *= 2u;
        }
        uint8_t *grown = (uint8_t *)realloc(t->data, cap);
        if (!grown) { g_err = 11; g_raw = ENOMEM; return -1; }
        t->data = grown;
        t->cap = cap;
    }
    if (len > 0 && ptr) memcpy(t->data, ptr, len);
    t->len = len;
    return 0;
}

/* =========================================================================
 * Generic handle table (generation-tagged ids, refcounted objects)
 * ========================================================================= */

enum {
    BOS_K_WRITER = 1,
    BOS_K_CHILD = 2,
    BOS_K_STREAM = 3,
    BOS_K_HTTP = 4
};

typedef struct bos_obj {
    int kind;
    _Atomic int refs;
    void (*destroy)(void *);
    void *ptr;
} bos_obj;

typedef struct bos_slot {
    uint32_t gen;
    bos_obj *obj;
} bos_slot;

static bos_slot *g_slots = NULL;
static size_t g_slots_cap = 0;

static void obj_put(bos_obj *o) {
    if (!o) return;
    if (atomic_fetch_sub_explicit(&o->refs, 1, memory_order_acq_rel) == 1) {
        if (o->destroy) o->destroy(o->ptr);
        free(o);
    }
}

static int64_t table_add(int kind, void (*destroy)(void *), void *ptr) {
    bos_obj *o = (bos_obj *)calloc(1, sizeof(bos_obj));
    if (!o) { bos_seterr(11, ENOMEM); return -1; }
    o->kind = kind;
    atomic_init(&o->refs, 1);
    o->destroy = destroy;
    o->ptr = ptr;
    table_lock();
    size_t idx = 0;
    for (; idx < g_slots_cap; idx++) {
        if (!g_slots[idx].obj) break;
    }
    if (idx == g_slots_cap) {
        size_t nc = g_slots_cap ? g_slots_cap * 2u : 32u;
        if (nc <= idx) nc = idx + 1u;
        bos_slot *ns = (bos_slot *)realloc(g_slots, nc * sizeof(bos_slot));
        if (!ns) {
            table_unlock();
            free(o);
            bos_seterr(11, ENOMEM);
            return -1;
        }
        memset(ns + g_slots_cap, 0, (nc - g_slots_cap) * sizeof(bos_slot));
        g_slots = ns;
        g_slots_cap = nc;
    }
    g_slots[idx].gen += 1u;
    if (g_slots[idx].gen == 0u) g_slots[idx].gen = 1u;
    g_slots[idx].obj = o;
    uint64_t id = ((uint64_t)g_slots[idx].gen << 32) | (uint64_t)(idx + 1u);
    table_unlock();
    return (int64_t)id;
}

static bos_obj *table_lookup(int64_t id, int kind) {
    if (id <= 0) return NULL;
    uint64_t u = (uint64_t)id;
    uint32_t idx = (uint32_t)(u & 0xffffffffu);
    uint32_t gen = (uint32_t)(u >> 32);
    if (idx == 0u) return NULL;
    table_lock();
    bos_obj *out = NULL;
    if ((size_t)(idx - 1u) < g_slots_cap) {
        bos_slot *s = &g_slots[idx - 1u];
        if (s->obj && s->gen == gen && s->obj->kind == kind) {
            out = s->obj;
            atomic_fetch_add_explicit(&out->refs, 1, memory_order_relaxed);
        }
    }
    table_unlock();
    return out;
}

static void table_remove(int64_t id, int kind) {
    if (id <= 0) return;
    uint64_t u = (uint64_t)id;
    uint32_t idx = (uint32_t)(u & 0xffffffffu);
    uint32_t gen = (uint32_t)(u >> 32);
    if (idx == 0u) return;
    bos_obj *removed = NULL;
    table_lock();
    if ((size_t)(idx - 1u) < g_slots_cap) {
        bos_slot *s = &g_slots[idx - 1u];
        if (s->obj && s->gen == gen && s->obj->kind == kind) {
            removed = s->obj;
            s->obj = NULL;
        }
    }
    table_unlock();
    if (removed) obj_put(removed);
}

/* =========================================================================
 * 1. Error/TLS/time/random/sys
 * ========================================================================= */

int32_t ba_bos_last_errno(void) { return g_err; }
int32_t ba_bos_last_raw_errno(void) { return g_raw; }

uint64_t ba_bos_err_msg(uint8_t *out, size_t out_len) {
    const char *m;
    switch (g_err) {
        case 0: m = "ok"; break;
        case 1: m = "not found"; break;
        case 2: m = "connection refused"; break;
        case 3: m = "connection reset"; break;
        case 4: m = "unexpected end of stream"; break;
        case 5: m = "broken pipe"; break;
        case 6: m = "permission denied"; break;
        case 7: m = "operation would block"; break;
        case 8: m = "operation timed out"; break;
        case 9: m = "interrupted"; break;
        case 10: m = "no such process"; break;
        default: m = "I/O error"; break;
    }
    size_t n = strlen(m);
    if (out && out_len > 0) {
        size_t c = n < out_len ? n : out_len;
        memcpy(out, m, c);
    }
    return (uint64_t)n;
}

uint64_t ba_bos_tls_len(void) {
    bos_tls *t = tls_get(0);
    return t ? (uint64_t)t->len : 0u;
}
uint64_t ba_bos_tls_copy(uint8_t *dst, size_t dst_len) {
    bos_tls *t = tls_get(0);
    if (!t || !dst || dst_len == 0 || t->len == 0) return 0u;
    size_t n = t->len < dst_len ? t->len : dst_len;
    memcpy(dst, t->data, n);
    return (uint64_t)n;
}

uint32_t ba_bos_getpid(void) {
#ifdef _WIN32
    return (uint32_t)GetCurrentProcessId();
#else
    return (uint32_t)getpid();
#endif
}

uint64_t ba_bos_mono_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER c, f;
    if (!QueryPerformanceCounter(&c) || !QueryPerformanceFrequency(&f) || f.QuadPart == 0) return 0u;
    uint64_t freq = (uint64_t)f.QuadPart;
    uint64_t cnt = (uint64_t)c.QuadPart;
    uint64_t sec = cnt / freq;
    uint64_t rem = cnt % freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

uint64_t ba_bos_unix_ns(void) {
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    const uint64_t epoch = 116444736000000000ULL;
    if (ticks >= epoch) return (ticks - epoch) * 100ULL;
    return 0u;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

void ba_bos_sleep_us(uint64_t us) {
    if (us == 0u) return;
#ifdef _WIN32
    uint64_t ms = (us + 999ULL) / 1000ULL;
    if (ms == 0u) ms = 1u;
    if (ms > 0xffffffffULL) ms = 0xffffffffULL;
    Sleep((DWORD)ms);
#else
    struct timespec req;
    req.tv_sec = (time_t)(us / 1000000ULL);
    req.tv_nsec = (long)((us % 1000000ULL) * 1000ULL);
    while (nanosleep(&req, &req) != 0 && errno == EINTR) {}
#endif
}

int32_t ba_bos_random(uint8_t *out, size_t len) {
    if (len > 0 && !out) return bos_seterr(11, EINVAL);
    if (len == 0) return 0;
#ifdef _WIN32
    NTSTATUS st = BCryptGenRandom(NULL, out, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (st != 0) return bos_seterr(11, (int32_t)st);
    return 0;
#elif defined(__APPLE__)
    arc4random_buf(out, len);
    return 0;
#else
    size_t got = 0;
#if defined(__linux__)
    while (got < len) {
        ssize_t n = getrandom(out + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == ENOSYS) break;
            return bos_fail_posix(errno);
        }
        got += (size_t)n;
    }
    if (got == len) return 0;
#endif
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return bos_fail_posix(errno);
    while (got < len) {
        ssize_t r = read(fd, out + got, len - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            close(fd);
            return bos_fail_posix(e);
        }
        if (r == 0) { close(fd); return bos_seterr(11, EIO); }
        got += (size_t)r;
    }
    close(fd);
    return 0;
#endif
}

uint32_t ba_bos_cpu_count(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0u ? (uint32_t)si.dwNumberOfProcessors : 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (uint32_t)n : 1u;
#endif
}

int32_t ba_bos_host_arch(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
    return 0;
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
    return 1;
#else
    return 2;
#endif
}

double ba_bos_loadavg1(void) {
#ifdef _WIN32
    return 0.0;
#else
    double avg[3] = {0.0, 0.0, 0.0};
    if (getloadavg(avg, 3) < 1) return 0.0;
    return avg[0];
#endif
}

/* List same-machine process PIDs (macOS libproc; other platforms return 0). */
uint64_t ba_bos_proc_list_pids(uint32_t *out, size_t cap) {
#if defined(__APPLE__)
    int total_i = proc_listallpids(NULL, 0);
    if (total_i <= 0) return 0u;
    size_t total = (size_t)total_i;
    if (!out || cap == 0u) return (uint64_t)total;
    size_t want = total < cap ? total : cap;
    if (want > (size_t)INT_MAX / sizeof(pid_t)) {
        want = (size_t)INT_MAX / sizeof(pid_t);
    }
    int got = proc_listallpids((void *)out, (int)(want * sizeof(pid_t)));
    if (got <= 0) return 0u;
    size_t n = (size_t)got;
    if (n > cap) n = cap;
    return (uint64_t)n;
#else
    (void)out;
    (void)cap;
    return 0u;
#endif
}

/* Fetch a process's raw KERN_PROCARGS2 buffer. With cap == 0, returns the
 * kernel's KERN_ARGMAX buffer bound so callers can allocate without a fixed cap. */
int64_t ba_bos_procargs2(uint32_t pid, uint8_t *out, size_t cap) {
#if defined(__APPLE__)
    if (pid == 0u) return 0;
    int argmax = 0;
    size_t argmax_sz = sizeof(argmax);
    int mib_max[2] = { CTL_KERN, KERN_ARGMAX };
    if (sysctl(mib_max, 2u, &argmax, &argmax_sz, NULL, 0u) != 0 || argmax <= 0) {
        return -1;
    }
    if (!out || cap == 0u) return (int64_t)argmax;
    size_t bufsize = cap < (size_t)argmax ? cap : (size_t)argmax;
    int mib[3] = { CTL_KERN, KERN_PROCARGS2, (int)pid };
    size_t sz = bufsize;
    if (sysctl(mib, 3u, out, &sz, NULL, 0u) != 0) {
        if (errno == EINVAL || errno == EPERM || errno == ESRCH) return 0;
        return -1;
    }
    return (int64_t)sz;
#else
    (void)pid;
    (void)out;
    (void)cap;
    return 0;
#endif
}

/* Return a process's parent PID and zombie flag (macOS libproc; other platforms -1). */
int64_t ba_bos_proc_ppid_zombie(uint32_t pid, int32_t *out_zombie) {
#if defined(__APPLE__)
    if (out_zombie) *out_zombie = 0;
    if (pid == 0u) return -1;
    struct proc_bsdinfo info;
    int r = proc_pidinfo((int)pid, PROC_PIDTBSDINFO, 0, &info, (int)sizeof(info));
    if (r != (int)sizeof(info)) return -1;
    if (out_zombie) *out_zombie = (info.pbi_status == SZOMB) ? 1 : 0;
    return (int64_t)info.pbi_ppid;
#else
    (void)pid;
    if (out_zombie) *out_zombie = 0;
    return -1;
#endif
}

#ifdef _WIN32
static int32_t tls_set_wide(const wchar_t *w, int wlen) {
    if (!w) return tls_set("", 0);
    if (wlen < 0) wlen = (int)wcslen(w);
    if (wlen == 0) return tls_set("", 0);
    int need = WideCharToMultiByte(CP_UTF8, 0, w, wlen, NULL, 0, NULL, NULL);
    if (need <= 0) return bos_seterr(11, GetLastError());
    char *tmp = (char *)malloc((size_t)need);
    if (!tmp) return bos_seterr(11, ENOMEM);
    int got = WideCharToMultiByte(CP_UTF8, 0, w, wlen, tmp, need, NULL, NULL);
    if (got <= 0) {
        DWORD e = GetLastError();
        free(tmp);
        return bos_seterr(11, (int32_t)e);
    }
    int32_t rc = tls_set(tmp, (size_t)got);
    free(tmp);
    return rc;
}
#endif

int32_t ba_bos_self_exe(void) {
#ifdef _WIN32
    size_t cap = 256u;
    wchar_t *buf = (wchar_t *)malloc(cap * sizeof(wchar_t));
    if (!buf) return bos_seterr(11, ENOMEM);
    for (;;) {
        DWORD n = GetModuleFileNameW(NULL, buf, (DWORD)cap);
        if (n == 0) {
            DWORD e = GetLastError();
            free(buf);
            return bos_seterr(11, (int32_t)e);
        }
        if ((size_t)n < cap) {
            int32_t rc = tls_set_wide(buf, (int)n);
            free(buf);
            return rc;
        }
        if (cap > SIZE_MAX / 2u / sizeof(wchar_t)) { free(buf); return bos_seterr(11, ENAMETOOLONG); }
        cap *= 2u;
        wchar_t *nb = (wchar_t *)realloc(buf, cap * sizeof(wchar_t));
        if (!nb) { free(buf); return bos_seterr(11, ENOMEM); }
        buf = nb;
    }
#elif defined(__linux__)
    size_t cap = 256u;
    char *buf = (char *)malloc(cap);
    if (!buf) return bos_seterr(11, ENOMEM);
    for (;;) {
        ssize_t n = readlink("/proc/self/exe", buf, cap);
        if (n < 0) {
            int e = errno;
            free(buf);
            return bos_fail_posix(e);
        }
        if ((size_t)n < cap) {
            int32_t rc = tls_set(buf, (size_t)n);
            free(buf);
            return rc;
        }
        if (cap > SIZE_MAX / 2u) { free(buf); return bos_seterr(11, ENAMETOOLONG); }
        cap *= 2u;
        char *nb = (char *)realloc(buf, cap);
        if (!nb) { free(buf); return bos_seterr(11, ENOMEM); }
        buf = nb;
    }
#elif defined(__APPLE__)
    uint32_t cap = 512u;
    char *buf = (char *)malloc(cap);
    if (!buf) return bos_seterr(11, ENOMEM);
    for (;;) {
        uint32_t sz = cap;
        if (_NSGetExecutablePath(buf, &sz) == 0) break;
        if (sz <= cap) { free(buf); return bos_seterr(11, ENAMETOOLONG); }
        cap = sz;
        char *nb = (char *)realloc(buf, cap);
        if (!nb) { free(buf); return bos_seterr(11, ENOMEM); }
        buf = nb;
    }
    char *resolved = realpath(buf, NULL);
    int32_t rc;
    if (resolved) {
        rc = tls_set(resolved, strlen(resolved));
        free(resolved);
    } else {
        rc = tls_set(buf, strlen(buf));
    }
    free(buf);
    return rc;
#else
    return bos_seterr(11, ENOSYS);
#endif
}

int32_t ba_bos_cwd(void) {
#ifdef _WIN32
    DWORD cap = 256u;
    wchar_t *buf = (wchar_t *)malloc((size_t)cap * sizeof(wchar_t));
    if (!buf) return bos_seterr(11, ENOMEM);
    for (;;) {
        DWORD n = GetCurrentDirectoryW(cap, buf);
        if (n == 0) {
            DWORD e = GetLastError();
            free(buf);
            return bos_seterr(11, (int32_t)e);
        }
        if (n < cap) {
            int32_t rc = tls_set_wide(buf, (int)n);
            free(buf);
            return rc;
        }
        cap = n + 1u;
        wchar_t *nb = (wchar_t *)realloc(buf, (size_t)cap * sizeof(wchar_t));
        if (!nb) { free(buf); return bos_seterr(11, ENOMEM); }
        buf = nb;
    }
#else
    size_t cap = 256u;
    char *buf = (char *)malloc(cap);
    if (!buf) return bos_seterr(11, ENOMEM);
    for (;;) {
        if (getcwd(buf, cap) != NULL) {
            int32_t rc = tls_set(buf, strlen(buf));
            free(buf);
            return rc;
        }
        if (errno != ERANGE) {
            int e = errno;
            free(buf);
            return bos_fail_posix(e);
        }
        if (cap > SIZE_MAX / 2u) { free(buf); return bos_seterr(11, ENAMETOOLONG); }
        cap *= 2u;
        char *nb = (char *)realloc(buf, cap);
        if (!nb) { free(buf); return bos_seterr(11, ENOMEM); }
        buf = nb;
    }
#endif
}

static int32_t write_file_bytes(const uint8_t *path, size_t plen,
                                const uint8_t *data, size_t dlen,
                                uint32_t mode, int do_fsync) {
    if (!path || plen == 0) return bos_seterr(11, EINVAL);
    if (!data && dlen > 0) return bos_seterr(11, EINVAL);
#ifdef _WIN32
    if (memchr(path, 0, plen) != NULL) return bos_seterr(11, EINVAL);
    if (plen > (size_t)INT32_MAX) return bos_seterr(11, EINVAL);
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)plen, NULL, 0);
    if (need <= 0) return bos_seterr(11, EINVAL);
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!w) return bos_seterr(11, ENOMEM);
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)plen, w, need);
    w[need] = 0;
    HANDLE h = CreateFileW(w, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return bos_fail_last();
    size_t off = 0;
    while (off < dlen) {
        DWORD want = (dlen - off) > 0xffffffffULL ? 0xffffffffu : (DWORD)(dlen - off);
        DWORD wrote = 0;
        if (!WriteFile(h, data + off, want, &wrote, NULL)) {
            DWORD e = GetLastError();
            CloseHandle(h);
            return bos_seterr(11, (int32_t)e);
        }
        if (wrote == 0) { CloseHandle(h); return bos_seterr(11, EIO); }
        off += (size_t)wrote;
    }
    if (do_fsync) (void)FlushFileBuffers(h);
    CloseHandle(h);
    (void)mode;
    return 0;
#else
    if (memchr(path, 0, plen) != NULL) return bos_seterr(11, EINVAL);
    char *p = (char *)malloc(plen + 1u);
    if (!p) return bos_seterr(11, ENOMEM);
    memcpy(p, path, plen);
    p[plen] = 0;
    int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, (mode_t)(mode ? mode : 0600u));
    if (fd < 0) { int e = errno; free(p); return bos_fail_posix(e); }
    size_t off = 0;
    while (off < dlen) {
        ssize_t n = write(fd, data + off, dlen - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            close(fd);
            free(p);
            return bos_fail_posix(e);
        }
        if (n == 0) { close(fd); free(p); return bos_seterr(11, EIO); }
        off += (size_t)n;
    }
    int rc = 0;
    if (do_fsync && fsync(fd) != 0) rc = bos_fail_posix(errno);
    if (close(fd) != 0 && rc == 0) rc = bos_fail_posix(errno);
    free(p);
    return rc;
#endif
}

int32_t ba_bos_write_private(const uint8_t *path, size_t path_len,
                             const uint8_t *data, size_t data_len,
                             uint32_t mode, int32_t do_fsync) {
    return write_file_bytes(path, path_len, data, data_len, mode ? mode : 0600u, do_fsync != 0);
}

int32_t ba_bos_chmod(const uint8_t *path, size_t path_len, uint32_t mode) {
    if (!path || path_len == 0) return bos_seterr(11, EINVAL);
#ifdef _WIN32
    if (memchr(path, 0, path_len) != NULL) return bos_seterr(11, EINVAL);
    if (path_len > (size_t)INT32_MAX) return bos_seterr(11, EINVAL);
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)path_len, NULL, 0);
    if (need <= 0) return bos_seterr(11, EINVAL);
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!w) return bos_seterr(11, ENOMEM);
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)path_len, w, need);
    w[need] = 0;
    DWORD attrs = GetFileAttributesW(w);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError();
        free(w);
        return bos_seterr(11, (int32_t)e);
    }
    if ((mode & 0200u) == 0u) attrs |= FILE_ATTRIBUTE_READONLY;
    else attrs &= ~FILE_ATTRIBUTE_READONLY;
    BOOL ok = SetFileAttributesW(w, attrs);
    DWORD e = ok ? 0u : GetLastError();
    free(w);
    if (!ok) return bos_seterr(11, (int32_t)e);
    return 0;
#else
    if (memchr(path, 0, path_len) != NULL) return bos_seterr(11, EINVAL);
    char *p = (char *)malloc(path_len + 1u);
    if (!p) return bos_seterr(11, ENOMEM);
    memcpy(p, path, path_len);
    p[path_len] = 0;
    if (chmod(p, (mode_t)mode) != 0) {
        int e = errno;
        free(p);
        return bos_fail_posix(e);
    }
    free(p);
    return 0;
#endif
}

int32_t ba_bos_mkdir_mode(const uint8_t *path, size_t path_len, uint32_t mode) {
    if (!path || path_len == 0) return bos_seterr(11, EINVAL);
#ifdef _WIN32
    if (memchr(path, 0, path_len) != NULL) return bos_seterr(11, EINVAL);
    if (path_len > (size_t)INT32_MAX) return bos_seterr(11, EINVAL);
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)path_len, NULL, 0);
    if (need <= 0) return bos_seterr(11, EINVAL);
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!w) return bos_seterr(11, ENOMEM);
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)path_len, w, need);
    w[need] = 0;
    BOOL ok = CreateDirectoryW(w, NULL);
    DWORD e = ok ? 0u : GetLastError();
    free(w);
    if (!ok) return bos_seterr(11, (int32_t)e);
    (void)mode;
    return 0;
#else
    if (memchr(path, 0, path_len) != NULL) return bos_seterr(11, EINVAL);
    char *p = (char *)malloc(path_len + 1u);
    if (!p) return bos_seterr(11, ENOMEM);
    memcpy(p, path, path_len);
    p[path_len] = 0;
    if (mkdir(p, (mode_t)mode) != 0) {
        int e = errno;
        free(p);
        return bos_fail_posix(e);
    }
    free(p);
    return 0;
#endif
}

int32_t ba_bos_is_executable(const uint8_t *path, size_t path_len) {
    if (!path || path_len == 0) return 0;
#ifdef _WIN32
    if (memchr(path, 0, path_len) != NULL) return 0;
    if (path_len > (size_t)INT32_MAX) return 0;
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)path_len, NULL, 0);
    if (need <= 0) return 0;
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!w) return 0;
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)path_len, w, need);
    w[need] = 0;
    DWORD attrs = GetFileAttributesW(w);
    free(w);
    if (attrs == INVALID_FILE_ATTRIBUTES) return 0;
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u) return 0;
    return 1;
#else
    if (memchr(path, 0, path_len) != NULL) return 0;
    char *p = (char *)malloc(path_len + 1u);
    if (!p) return 0;
    memcpy(p, path, path_len);
    p[path_len] = 0;
    struct stat st;
    int ok = (access(p, X_OK) == 0 && stat(p, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
    free(p);
    return ok;
#endif
}

void ba_bos_ignore_sigpipe(void) {
#ifndef _WIN32
    (void)signal(SIGPIPE, SIG_IGN);
#endif
}

uint64_t ba_bos_next_seq(void) {
    static _Atomic uint64_t counter = 0;
    return atomic_fetch_add_explicit(&counter, 1u, memory_order_relaxed);
}

/* =========================================================================
 * 2. Stdout capture / report writers
 * ========================================================================= */

typedef struct bos_writer {
    bos_mlock lock;
#ifdef _WIN32
    HANDLE h;
#else
    int fd;
#endif
} bos_writer;

static void writer_destroy(void *p) {
    bos_writer *w = (bos_writer *)p;
    if (!w) return;
#ifdef _WIN32
    if (w->h != NULL && w->h != INVALID_HANDLE_VALUE) CloseHandle(w->h);
#else
    if (w->fd >= 0) close(w->fd);
#endif
    mlock_destroy(&w->lock);
    free(w);
}

static int32_t writer_write_all(bos_writer *w, const uint8_t *data, size_t len) {
#ifdef _WIN32
    size_t off = 0;
    while (off < len) {
        DWORD want = (len - off) > 0xffffffffULL ? 0xffffffffu : (DWORD)(len - off);
        DWORD wrote = 0;
        if (!WriteFile(w->h, data + off, want, &wrote, NULL)) return bos_fail_last();
        if (wrote == 0) return bos_seterr(11, EIO);
        off += (size_t)wrote;
    }
    return 0;
#else
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(w->fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return bos_fail_posix(errno);
        }
        if (n == 0) return bos_seterr(11, EIO);
        off += (size_t)n;
    }
    return 0;
#endif
}

int64_t ba_bos_stdout_dup(void) {
#ifdef _WIN32
    HANDLE cur = GetStdHandle(STD_OUTPUT_HANDLE);
    if (cur == NULL || cur == INVALID_HANDLE_VALUE) return bos_fail64_last();
    HANDLE dup = NULL;
    if (!DuplicateHandle(GetCurrentProcess(), cur, GetCurrentProcess(), &dup,
                         0, FALSE, DUPLICATE_SAME_ACCESS)) {
        return bos_fail64_last();
    }
    bos_writer *w = (bos_writer *)calloc(1, sizeof(bos_writer));
    if (!w) { CloseHandle(dup); return bos_fail64_last(); }
    mlock_init(&w->lock);
    w->h = dup;
    int64_t id = table_add(BOS_K_WRITER, writer_destroy, w);
    if (id < 0) { writer_destroy(w); }
    return id;
#else
    int fd = fcntl(1, F_DUPFD_CLOEXEC, 0);
    if (fd < 0) return bos_fail64_posix(errno);
    bos_writer *w = (bos_writer *)calloc(1, sizeof(bos_writer));
    if (!w) { close(fd); return bos_fail64_posix(ENOMEM); }
    mlock_init(&w->lock);
    w->fd = fd;
    int64_t id = table_add(BOS_K_WRITER, writer_destroy, w);
    if (id < 0) { writer_destroy(w); }
    return id;
#endif
}

int64_t ba_bos_stdout_capture(void) {
#ifdef _WIN32
    (void)fflush(stdout);
    HANDLE cur = GetStdHandle(STD_OUTPUT_HANDLE);
    if (cur == NULL || cur == INVALID_HANDLE_VALUE) return bos_fail64_last();
    HANDLE dup_h = NULL;
    if (!DuplicateHandle(GetCurrentProcess(), cur, GetCurrentProcess(), &dup_h,
                         0, FALSE, DUPLICATE_SAME_ACCESS)) {
        return bos_fail64_last();
    }
    HANDLE nul = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (nul == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        CloseHandle(dup_h);
        return bos_fail64_win(e);
    }
    (void)fflush(NULL);
    int fd = _open_osfhandle((intptr_t)nul, _O_WRONLY | _O_BINARY);
    if (fd < 0) {
        DWORD e = GetLastError();
        CloseHandle(nul);
        CloseHandle(dup_h);
        return bos_fail64_win(e);
    }
    int rc = _dup2(fd, 1);
    _close(fd);
    if (rc < 0) {
        DWORD e = GetLastError();
        CloseHandle(dup_h);
        return bos_fail64_win(e);
    }
    HANDLE newstd = (HANDLE)_get_osfhandle(1);
    if (newstd != NULL && newstd != INVALID_HANDLE_VALUE) {
        (void)SetStdHandle(STD_OUTPUT_HANDLE, newstd);
    }
    bos_writer *w = (bos_writer *)calloc(1, sizeof(bos_writer));
    if (!w) { CloseHandle(dup_h); return bos_fail64_win(ERROR_NOT_ENOUGH_MEMORY); }
    mlock_init(&w->lock);
    w->h = dup_h;
    int64_t id = table_add(BOS_K_WRITER, writer_destroy, w);
    if (id < 0) writer_destroy(w);
    return id;
#else
    (void)fflush(stdout);
    int saved = fcntl(1, F_DUPFD_CLOEXEC, 0);
    if (saved < 0) return bos_fail64_posix(errno);
    int dn = open("/dev/null", O_WRONLY);
    if (dn < 0) {
        int e = errno;
        close(saved);
        return bos_fail64_posix(e);
    }
    (void)fflush(NULL);
    if (dup2(dn, 1) < 0) {
        int e = errno;
        close(dn);
        close(saved);
        return bos_fail64_posix(e);
    }
    close(dn);
    bos_writer *w = (bos_writer *)calloc(1, sizeof(bos_writer));
    if (!w) { close(saved); return bos_fail64_posix(ENOMEM); }
    mlock_init(&w->lock);
    w->fd = saved;
    int64_t id = table_add(BOS_K_WRITER, writer_destroy, w);
    if (id < 0) writer_destroy(w);
    return id;
#endif
}

int32_t ba_bos_writer_write(int64_t h, const uint8_t *data, size_t len) {
    if (!data && len > 0) return bos_seterr(11, EINVAL);
    bos_obj *o = table_lookup(h, BOS_K_WRITER);
    if (!o) return bos_seterr(11, EBADF);
    bos_writer *w = (bos_writer *)o->ptr;
    int32_t rc;
    mlock_lock(&w->lock);
    rc = writer_write_all(w, data ? data : (const uint8_t *)"", len);
    mlock_unlock(&w->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_writer_flush(int64_t h) {
    bos_obj *o = table_lookup(h, BOS_K_WRITER);
    if (!o) return bos_seterr(11, EBADF);
    obj_put(o);
    return 0;
}

void ba_bos_writer_close(int64_t h) {
    table_remove(h, BOS_K_WRITER);
}

/* =========================================================================
 * 3. Progress callback trampoline and atomic counters
 * ========================================================================= */

typedef struct bos_counter {
    uint64_t id;
    _Atomic uint64_t val;
    int active;
} bos_counter;

static bos_counter *g_counters = NULL;
static size_t g_counters_n = 0;
static size_t g_counters_cap = 0;
static uint64_t g_counter_next = 1u;

static uint32_t rd_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void wr_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}
static void wr_u64le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

uint64_t ba_bos_counter_new(void) {
    table_lock();
    size_t idx = g_counters_n;
    int reused = 0;
    for (size_t i = 0; i < g_counters_n; i++) {
        if (!g_counters[i].active) { idx = i; reused = 1; break; }
    }
    if (idx == g_counters_n) {
        if (g_counters_n == g_counters_cap) {
            size_t nc = g_counters_cap ? g_counters_cap * 2u : 16u;
            bos_counter *ns = (bos_counter *)realloc(g_counters, nc * sizeof(bos_counter));
            if (!ns) {
                table_unlock();
                bos_seterr(11, ENOMEM);
                return 0u;
            }
            g_counters = ns;
            g_counters_cap = nc;
        }
        g_counters_n += 1u;
    }
    bos_counter *c = &g_counters[idx];
    c->id = g_counter_next++;
    if (g_counter_next == 0u) g_counter_next = 1u;
    if (reused) atomic_store_explicit(&c->val, 0u, memory_order_release);
    else atomic_init(&c->val, 0u);
    c->active = 1;
    uint64_t id = c->id;
    table_unlock();
    return id;
}

uint64_t ba_bos_counter_get(uint64_t id) {
    if (id == 0u) return 0u;
    table_lock();
    uint64_t v = 0u;
    for (size_t i = 0; i < g_counters_n; i++) {
        if (g_counters[i].active && g_counters[i].id == id) {
            v = atomic_load_explicit(&g_counters[i].val, memory_order_acquire);
            break;
        }
    }
    table_unlock();
    return v;
}

void ba_bos_counter_add(uint64_t id, uint64_t delta) {
    if (id == 0u) return;
    table_lock();
    for (size_t i = 0; i < g_counters_n; i++) {
        if (g_counters[i].active && g_counters[i].id == id) {
            atomic_fetch_add_explicit(&g_counters[i].val, delta, memory_order_release);
            break;
        }
    }
    table_unlock();
}

void ba_bos_counter_free(uint64_t id) {
    if (id == 0u) return;
    table_lock();
    for (size_t i = 0; i < g_counters_n; i++) {
        if (g_counters[i].active && g_counters[i].id == id) {
            g_counters[i].active = 0;
            atomic_store_explicit(&g_counters[i].val, 0u, memory_order_release);
            break;
        }
    }
    table_unlock();
}

void ba_bos_progress_tramp(uint64_t ctx, const uint8_t *ptr, size_t len) {
    if (ctx == 0u || !ptr || len < 29u) return;
    if (ptr[24] == 0u) return;
    uint32_t slen = rd_u32le(ptr + 25u);
    if (slen != 6u) return;
    if ((size_t)29u + (size_t)slen > len) return;
    if (memcmp(ptr + 29u, "render", 6u) != 0) return;
    ba_bos_counter_add(ctx, 1u);
}

uint64_t ba_bos_progress_tramp_addr(void) {
    void (*fn)(uint64_t, const uint8_t *, size_t) = ba_bos_progress_tramp;
    uintptr_t raw = 0;
    _Static_assert(sizeof(fn) == sizeof(raw), "function pointer size");
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

static _Thread_local uint64_t *g_scope_stack = NULL;
static _Thread_local size_t g_scope_depth = 0;
static _Thread_local size_t g_scope_cap = 0;
static _Thread_local uint64_t g_scope_overflow_drops = 0;
static _Atomic uint64_t g_progress_seq = 0;

void ba_bos_progress_scope_push(uint64_t id) {
    if (g_scope_depth == g_scope_cap) {
        uint64_t *ns = NULL;
        if (g_scope_cap <= (SIZE_MAX / sizeof(uint64_t)) / 2u) {
            size_t nc = g_scope_cap ? g_scope_cap * 2u : 16u;
            ns = (uint64_t *)realloc(g_scope_stack, nc * sizeof(uint64_t));
            if (ns) {
                g_scope_stack = ns;
                g_scope_cap = nc;
            }
        }
    }
    if (g_scope_depth < g_scope_cap) {
        g_scope_stack[g_scope_depth] = id;
        g_scope_depth += 1u;
    } else {
        g_scope_overflow_drops += 1u;
        g_scope_depth += 1u;
    }
}

void ba_bos_progress_scope_pop(void) {
    if (g_scope_depth > 0u) {
        if (g_scope_depth > g_scope_cap) {
            if (g_scope_overflow_drops > 0u) g_scope_overflow_drops -= 1u;
        }
        g_scope_depth -= 1u;
    }
}

void ba_bos_progress_emit_render(int32_t frame, int32_t done, int32_t total, float progress) {
    if (g_scope_depth == 0u || g_scope_depth > g_scope_cap) return;
    uint64_t id = g_scope_stack[g_scope_depth - 1u];
    if (id == 0u) return;
    uint8_t buf[64];
    memset(buf, 0, sizeof(buf));
    uint64_t seq = atomic_fetch_add_explicit(&g_progress_seq, 1u, memory_order_relaxed) + 1u;
    uint64_t ts = ba_bos_unix_ns() / 1000000ULL;
    double p = (double)progress;
    uint64_t bits = 0;
    memcpy(&bits, &p, sizeof(bits));
    wr_u64le(buf + 0u, seq);
    wr_u64le(buf + 8u, ts);
    wr_u64le(buf + 16u, bits);
    buf[24] = 1u;
    wr_u32le(buf + 25u, 6u);
    memcpy(buf + 29u, "render", 6u);
    size_t at = 35u;
    wr_u32le(buf + at, 0u); at += 4u; /* ext string */
    wr_u32le(buf + at, 0u); at += 4u; /* raw event */
    wr_u32le(buf + at, (uint32_t)frame); at += 4u;
    wr_u32le(buf + at, (uint32_t)done); at += 4u;
    wr_u32le(buf + at, (uint32_t)total); at += 4u;
    ba_bos_progress_tramp(id, buf, at);
}

/* =========================================================================
 * 4. Child processes (BSL1 encoding, handle table, POSIX + Windows)
 * ========================================================================= */

typedef struct bsl_strs {
    char **v;
    size_t n;
    char *storage;
} bsl_strs;

static void bsl_free(bsl_strs *b) {
    free(b->storage);
    free(b->v);
    b->v = NULL;
    b->storage = NULL;
    b->n = 0;
}

static int parse_bsl(const uint8_t *data, size_t len, bsl_strs *out) {
    memset(out, 0, sizeof(*out));
    if (!data && len > 0) { bos_seterr(11, EINVAL); return -3; }
    if (len == 0) {
        out->v = (char **)calloc(1, sizeof(char *));
        if (!out->v) { bos_seterr(11, ENOMEM); return -1; }
        return 0;
    }
    if (len < 4u) { bos_seterr(11, EINVAL); return -3; }
    uint32_t count = rd_u32le(data);
    size_t off = 4u;
    size_t total = 0u;
    for (uint32_t i = 0; i < count; i++) {
        if (off > len || len - off < 4u) { bos_seterr(11, EINVAL); return -3; }
        uint32_t l = rd_u32le(data + off);
        off += 4u;
        if ((size_t)l > len - off) { bos_seterr(11, EINVAL); return -3; }
        if (memchr(data + off, 0, l) != NULL) { bos_seterr(11, EINVAL); return -3; }
        if (total > SIZE_MAX - (size_t)l - 1u) { bos_seterr(11, ENOMEM); return -1; }
        total += (size_t)l + 1u;
        off += l;
    }
    if (off != len) { bos_seterr(11, EINVAL); return -3; }
    out->v = (char **)calloc((size_t)count + 1u, sizeof(char *));
    out->storage = (char *)malloc(total ? total : 1u);
    if (!out->v || !out->storage) {
        bsl_free(out);
        bos_seterr(11, ENOMEM);
        return -1;
    }
    off = 4u;
    size_t at = 0u;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t l = rd_u32le(data + off);
        off += 4u;
        out->v[i] = out->storage + at;
        if (l > 0) memcpy(out->storage + at, data + off, l);
        out->storage[at + l] = 0;
        at += (size_t)l + 1u;
        off += l;
    }
    out->n = count;
    return 0;
}

static char *dup_cstr(const char *s) {
    if (!s) s = "";
    size_t n = strlen(s) + 1u;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

typedef struct bos_envlist {
    char **v;
    size_t n;
    size_t cap;
} bos_envlist;

static void envlist_free(bos_envlist *e) {
    if (!e) return;
    for (size_t i = 0; i < e->n; i++) free(e->v[i]);
    free(e->v);
    e->v = NULL; e->n = 0; e->cap = 0;
}

static int envlist_push_n(bos_envlist *e, const char *s, size_t n) {
    if (e->n == e->cap) {
        size_t nc = e->cap ? e->cap * 2u : 16u;
        char **nv = (char **)realloc(e->v, nc * sizeof(char *));
        if (!nv) { bos_seterr(11, ENOMEM); return -1; }
        e->v = nv; e->cap = nc;
    }
    char *item = (char *)malloc(n + 1u);
    if (!item) { bos_seterr(11, ENOMEM); return -1; }
    if (n > 0) memcpy(item, s, n);
    item[n] = 0;
    e->v[e->n++] = item;
    return 0;
}
static int envlist_push(bos_envlist *e, const char *s) {
    return envlist_push_n(e, s, strlen(s));
}

static int env_name_eq(const char *entry, const char *key, size_t klen) {
    const char *eq = strchr(entry, '=');
    size_t n = eq ? (size_t)(eq - entry) : strlen(entry);
    if (n != klen) return 0;
#ifdef _WIN32
    return _strnicmp(entry, key, klen) == 0;
#else
    return memcmp(entry, key, klen) == 0;
#endif
}

static void envlist_remove(bos_envlist *e, const char *key, size_t klen) {
    size_t i = 0;
    while (i < e->n) {
        if (env_name_eq(e->v[i], key, klen)) {
            free(e->v[i]);
            memmove(&e->v[i], &e->v[i + 1u], (e->n - i - 1u) * sizeof(char *));
            e->n -= 1u;
        } else {
            i += 1u;
        }
    }
}

static int envlist_set(bos_envlist *e, const char *key, size_t klen, const char *val, size_t vlen) {
    if (klen == 0u || memchr(key, '=', klen) != NULL || memchr(key, 0, klen) != NULL) {
        bos_seterr(11, EINVAL);
        return -3;
    }
    if (vlen > 0u && memchr(val, 0, vlen) != NULL) { bos_seterr(11, EINVAL); return -3; }
    envlist_remove(e, key, klen);
    if (e->n == e->cap) {
        size_t nc = e->cap ? e->cap * 2u : 16u;
        char **nv = (char **)realloc(e->v, nc * sizeof(char *));
        if (!nv) { bos_seterr(11, ENOMEM); return -1; }
        e->v = nv; e->cap = nc;
    }
    char *item = (char *)malloc(klen + 1u + vlen + 1u);
    if (!item) { bos_seterr(11, ENOMEM); return -1; }
    memcpy(item, key, klen);
    item[klen] = '=';
    if (vlen > 0u) memcpy(item + klen + 1u, val, vlen);
    item[klen + 1u + vlen] = 0;
    e->v[e->n++] = item;
    return 0;
}

static const char *envlist_get(const bos_envlist *e, const char *key) {
    size_t klen = strlen(key);
    for (size_t i = 0; i < e->n; i++) {
        if (env_name_eq(e->v[i], key, klen)) {
            const char *eq = strchr(e->v[i], '=');
            return eq ? eq + 1 : "";
        }
    }
    return NULL;
}

#ifdef _WIN32
static char *wide_to_utf8_alloc(const wchar_t *w, int wlen) {
    if (wlen < 0) wlen = (int)wcslen(w);
    if (wlen <= 0) return dup_cstr("");
    int need = WideCharToMultiByte(CP_UTF8, 0, w, wlen, NULL, 0, NULL, NULL);
    if (need <= 0) return NULL;
    char *out = (char *)malloc((size_t)need + 1u);
    if (!out) return NULL;
    int got = WideCharToMultiByte(CP_UTF8, 0, w, wlen, out, need, NULL, NULL);
    if (got <= 0) { free(out); return NULL; }
    out[got] = 0;
    return out;
}
static void envlist_load_current(bos_envlist *e) {
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return;
    const wchar_t *p = block;
    while (*p) {
        int len = (int)wcslen(p);
        if (p[0] != L'=') {
            char *s = wide_to_utf8_alloc(p, len);
            if (s) {
                if (envlist_push(e, s) != 0) { free(s); break; }
                free(s);
            }
        }
        p += len + 1;
    }
    FreeEnvironmentStringsW(block);
}
#else
#if defined(__APPLE__)
#include <crt_externs.h>
static char **bos_environ(void) { return *_NSGetEnviron(); }
#else
extern char **environ;
static char **bos_environ(void) { return environ; }
#endif
static void envlist_load_current(bos_envlist *e) {
    char **env = bos_environ();
    for (char **p = env; p && *p; p++) {
        if (envlist_push(e, *p) != 0) break;
    }
}
#endif

static int envlist_build(int env_clear, const uint8_t *set_bsl, size_t set_len,
                         const uint8_t *unset_bsl, size_t unset_len, bos_envlist *out) {
    memset(out, 0, sizeof(*out));
    if (!env_clear) {
        tmp_env_lock();
        envlist_load_current(out);
        tmp_env_unlock();
    }
    bsl_strs unset;
    if (parse_bsl(unset_bsl, unset_len, &unset) != 0) { bsl_free(&unset); envlist_free(out); return -3; }
    for (size_t i = 0; i < unset.n; i++) {
        if (unset.v[i][0] == 0 || strchr(unset.v[i], '=') != NULL) {
            bsl_free(&unset); envlist_free(out); bos_seterr(11, EINVAL); return -3;
        }
        envlist_remove(out, unset.v[i], strlen(unset.v[i]));
    }
    bsl_free(&unset);
    bsl_strs set;
    if (parse_bsl(set_bsl, set_len, &set) != 0) { bsl_free(&set); envlist_free(out); return -3; }
    if ((set.n & 1u) != 0u) {
        bsl_free(&set); envlist_free(out); bos_seterr(11, EINVAL); return -3;
    }
    for (size_t i = 0; i < set.n; i += 2u) {
        const char *k = set.v[i];
        const char *v = set.v[i + 1u];
        int rc = envlist_set(out, k, strlen(k), v, strlen(v));
        if (rc != 0) {
            bsl_free(&set);
            envlist_free(out);
            return rc;
        }
    }
    bsl_free(&set);
    return 0;
}

#ifndef _WIN32

static int validate_path_bytes(const uint8_t *p, size_t n, char **out) {
    if (!p || n == 0u) { bos_seterr(11, EINVAL); return -3; }
    if (memchr(p, 0, n) != NULL) { bos_seterr(11, EINVAL); return -3; }
    char *s = (char *)malloc(n + 1u);
    if (!s) { bos_seterr(11, ENOMEM); return -1; }
    memcpy(s, p, n);
    s[n] = 0;
    *out = s;
    return 0;
}

/* ------------------------------ POSIX ---------------------------------- */

static int set_cloexec_fd(int fd) {
    int fl = fcntl(fd, F_GETFD);
    if (fl < 0) return -1;
    return fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
}

static int make_pipe_cloexec(int fds[2]) {
    if (pipe(fds) != 0) return -1;
    if (set_cloexec_fd(fds[0]) != 0 || set_cloexec_fd(fds[1]) != 0) {
        int e = errno;
        close(fds[0]); close(fds[1]);
        errno = e;
        return -1;
    }
    return 0;
}

static int raise_fd_posix(int *fd) {
    if (*fd > 2) return 0;
    int nf = fcntl(*fd, F_DUPFD, 3);
    if (nf < 0) return -1;
    if (set_cloexec_fd(nf) != 0) { int e = errno; close(nf); errno = e; return -1; }
    close(*fd);
    *fd = nf;
    return 0;
}

/* Move an owned fd into the >= 3 range with FD_CLOEXEC set.
 * Returns 1 if moved, 0 if already >= 3 (or negative), -1 on error. */
static int raise_fd_cloexec_to3(int *fd) {
    if (*fd < 0 || *fd > 2) return 0;
    int old = *fd;
    int nf = fcntl(old, F_DUPFD_CLOEXEC, 3);
    if (nf < 0) return -1;
    close(old);
    *fd = nf;
    return 1;
}

/* Precompute the fd close ceiling before fork (async-signal-safe in child). */
static long posix_fd_ceiling(void) {
    long maxfd = -1;
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        maxfd = rl.rlim_cur > (rlim_t)LONG_MAX ? LONG_MAX : (long)rl.rlim_cur;
    }
#if defined(__APPLE__)
    if (maxfd < 0) {
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("kern.maxfilesperproc", &val, &sz, NULL, 0) == 0 && val > 0) maxfd = (long)val;
    }
#endif
    if (maxfd < 0) {
        long sc = sysconf(_SC_OPEN_MAX);
        if (sc > 0) maxfd = sc;
    }
    if (maxfd < 3) maxfd = 3;
    return maxfd;
}

static int open_path_posix(const char *path, int append) {
    int flags = O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC);
    for (;;) {
        int fd = open(path, flags, 0666);
        if (fd < 0 && errno == EINTR) continue;
        if (fd >= 0) (void)set_cloexec_fd(fd);
        return fd;
    }
}

static int create_temp_posix(int *out_fd) {
    char *dir = NULL;
    int oom = 0;
    tmp_env_lock();
    const char *v = getenv("TMPDIR");
    if (v && *v) {
        size_t n = strlen(v) + 1u;
        dir = (char *)malloc(n);
        if (dir) memcpy(dir, v, n);
        else oom = 1;
    }
    tmp_env_unlock();
    if (oom) { bos_seterr(11, ENOMEM); return -1; }
    if (!dir) {
        dir = (char *)malloc(5u);
        if (!dir) { bos_seterr(11, ENOMEM); return -1; }
        memcpy(dir, "/tmp", 5u);
    }
    size_t dl = strlen(dir);
    char *path = (char *)malloc(dl + 80u);
    if (!path) { free(dir); bos_seterr(11, ENOMEM); return -1; }
    for (;;) {
        uint64_t r = 0;
        if (ba_bos_random((uint8_t *)&r, sizeof(r)) != 0) {
            r = (uint64_t)ba_bos_next_seq() ^ ((uint64_t)getpid() << 32);
        }
        snprintf(path, dl + 80u, "%s/ba-bench-%ld-%llu.tmp", dir, (long)getpid(), (unsigned long long)r);
        int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) {
            (void)unlink(path);
            (void)set_cloexec_fd(fd);
            free(path);
            free(dir);
            *out_fd = fd;
            return 0;
        }
        if (errno == EEXIST) continue;
        int e = errno;
        free(path);
        free(dir);
        return bos_fail_posix(e);
    }
}

static char *resolve_prog_posix(const char *prog, const bos_envlist *env) {
    if (strchr(prog, '/') != NULL) {
        char *r = dup_cstr(prog);
        if (!r) bos_seterr(11, ENOMEM);
        return r;
    }
    const char *path = envlist_get(env, "PATH");
    if (!path) path = "/usr/local/bin:/usr/bin:/bin";
    const char *p = path;
    for (;;) {
        const char *colon = strchr(p, ':');
        size_t dl = colon ? (size_t)(colon - p) : strlen(p);
        size_t pl = strlen(prog);
        size_t need = dl + 1u + pl + 1u;
        char *cand = (char *)malloc(need);
        if (!cand) { bos_seterr(11, ENOMEM); return NULL; }
        if (dl == 0u) {
            memcpy(cand, prog, pl + 1u);
        } else {
            memcpy(cand, p, dl);
            cand[dl] = '/';
            memcpy(cand + dl + 1u, prog, pl + 1u);
        }
        struct stat st;
        if (access(cand, X_OK) == 0 && stat(cand, &st) == 0 && S_ISREG(st.st_mode)) {
            return cand;
        }
        free(cand);
        if (!colon) break;
        p = colon + 1;
    }
    bos_seterr(1, ENOENT);
    return NULL;
}

typedef struct bos_child {
    bos_mlock lock;
    int32_t pid;
    int exited;
    int32_t exit_code;
    int reaped;
    int new_pgrp;
    int stdin_fd;
    int stdout_fd;
    int stderr_fd;
    int stdin_mode;
    int stdout_mode;
    int stderr_mode;
    int stderr_same;
    int stdout_is_pipe;
    int stderr_is_pipe;
    char *stdout_path;
    char *stderr_path;
} bos_child;

static void child_destroy(void *p) {
    bos_child *c = (bos_child *)p;
    if (!c) return;
    if (c->stdin_fd >= 0) close(c->stdin_fd);
    if (c->stdout_fd >= 0) close(c->stdout_fd);
    if (c->stderr_fd >= 0 && c->stderr_fd != c->stdout_fd) close(c->stderr_fd);
    free(c->stdout_path);
    free(c->stderr_path);
    mlock_destroy(&c->lock);
    free(c);
}

static void child_die(int fd, int e) {
    uint8_t b[4];
    wr_u32le(b, (uint32_t)e);
    size_t off = 0;
    while (off < 4u) {
        ssize_t n = write(fd, b + off, 4u - off);
        if (n < 0) { if (errno == EINTR) continue; break; }
        if (n == 0) break;
        off += (size_t)n;
    }
    _exit(127);
}

int64_t ba_bos_spawn(const uint8_t *prog, size_t prog_len,
                     const uint8_t *argv_bsl, size_t argv_len,
                     const uint8_t *cwd, size_t cwd_len,
                     int32_t env_clear,
                     const uint8_t *env_set_bsl, size_t env_set_len,
                     const uint8_t *env_unset_bsl, size_t env_unset_len,
                     int32_t stdin_mode, int32_t stdout_mode, int32_t stderr_mode,
                     const uint8_t *stdout_path, size_t stdout_path_len,
                     const uint8_t *stderr_path, size_t stderr_path_len,
                     int32_t new_pgrp, uint32_t *out_pid) {
    if (!out_pid) { bos_seterr(11, EINVAL); return -1; }
    *out_pid = 0u;
    if (new_pgrp < 0 || new_pgrp > 2) { bos_seterr(11, EINVAL); return -1; }
    if (stdin_mode < 0 || stdin_mode > 5) { bos_seterr(11, EINVAL); return -1; }
    if (stdout_mode < 0 || stdout_mode > 5) { bos_seterr(11, EINVAL); return -1; }
    if (stderr_mode < 0 || stderr_mode > 6) { bos_seterr(11, EINVAL); return -1; }

    char *prog_s = NULL;
    if (validate_path_bytes(prog, prog_len, &prog_s) != 0) return -1;
    char *cwd_s = NULL;
    if (cwd_len > 0) {
        if (validate_path_bytes(cwd, cwd_len, &cwd_s) != 0) { free(prog_s); return -1; }
    }
    char *out_path_s = NULL, *err_path_s = NULL;
    if (stdout_mode == 3 || stdout_mode == 4) {
        if (validate_path_bytes(stdout_path, stdout_path_len, &out_path_s) != 0) {
            free(prog_s); free(cwd_s); return -1;
        }
    }
    if (stderr_mode == 3 || stderr_mode == 4) {
        if (validate_path_bytes(stderr_path, stderr_path_len, &err_path_s) != 0) {
            free(prog_s); free(cwd_s); free(out_path_s); return -1;
        }
    }

    bsl_strs args;
    if (parse_bsl(argv_bsl, argv_len, &args) != 0) {
        free(prog_s); free(cwd_s); free(out_path_s); free(err_path_s);
        return -1;
    }
    size_t argc = args.n > 0 ? args.n : 1u;
    char **argv = (char **)calloc(argc + 1u, sizeof(char *));
    if (!argv) {
        bsl_free(&args); free(prog_s); free(cwd_s); free(out_path_s); free(err_path_s);
        bos_seterr(11, ENOMEM);
        return -1;
    }
    if (args.n > 0) {
        for (size_t i = 0; i < args.n; i++) argv[i] = args.v[i];
    } else {
        argv[0] = prog_s;
    }
    argv[argc] = NULL;

    bos_envlist env;
    if (envlist_build(env_clear != 0, env_set_bsl, env_set_len,
                      env_unset_bsl, env_unset_len, &env) != 0) {
        free(argv); bsl_free(&args); free(prog_s); free(cwd_s); free(out_path_s); free(err_path_s);
        return -1;
    }
    char **envp = (char **)calloc(env.n + 1u, sizeof(char *));
    if (!envp) {
        envlist_free(&env); free(argv); bsl_free(&args);
        free(prog_s); free(cwd_s); free(out_path_s); free(err_path_s);
        bos_seterr(11, ENOMEM);
        return -1;
    }
    for (size_t i = 0; i < env.n; i++) envp[i] = env.v[i];
    envp[env.n] = NULL;

    char *resolved = resolve_prog_posix(prog_s, &env);
    if (!resolved) {
        free(envp); envlist_free(&env); free(argv); bsl_free(&args);
        free(prog_s); free(cwd_s); free(out_path_s); free(err_path_s);
        return -1;
    }

    int child_in = -1, child_out = -1, child_err = -1;
    int parent_in = -1, parent_out = -1, parent_err = -1;
    int stdout_is_pipe = 0, stderr_is_pipe = 0, stderr_same = 0;
    int fail_e = 0;
    int ep[2] = { -1, -1 };
    bos_child *ch = NULL;

#define POSIX_OPEN_DEVNULL(flags, dst) do { \
        int _fd = open("/dev/null", (flags)); \
        if (_fd < 0) { fail_e = errno; goto spawn_cleanup; } \
        (void)set_cloexec_fd(_fd); \
        (dst) = _fd; \
    } while (0)

    if (stdin_mode == 0) {
        POSIX_OPEN_DEVNULL(O_RDONLY, child_in);
    } else if (stdin_mode == 1) {
        int fds[2];
        if (make_pipe_cloexec(fds) != 0) { fail_e = errno; goto spawn_cleanup; }
        child_in = fds[0];
        parent_in = fds[1];
    } else if (stdin_mode == 5) {
        child_in = -1;
    } else {
        fail_e = EINVAL; goto spawn_cleanup;
    }

    if (stdout_mode == 0) {
        POSIX_OPEN_DEVNULL(O_WRONLY, child_out);
    } else if (stdout_mode == 1) {
        int fds[2];
        if (make_pipe_cloexec(fds) != 0) { fail_e = errno; goto spawn_cleanup; }
        child_out = fds[1];
        parent_out = fds[0];
        stdout_is_pipe = 1;
    } else if (stdout_mode == 2) {
        int tfd = -1;
        if (create_temp_posix(&tfd) != 0) { fail_e = (g_raw ? g_raw : EIO); goto spawn_cleanup; }
        child_out = tfd;
        parent_out = tfd;
    } else if (stdout_mode == 3 || stdout_mode == 4) {
        int fd = open_path_posix(out_path_s, stdout_mode == 4);
        if (fd < 0) { fail_e = errno; goto spawn_cleanup; }
        child_out = fd;
    } else {
        child_out = -1;
    }

    if (stderr_mode == 6) {
        stderr_same = 1;
        child_err = child_out;
    } else if (stderr_mode == 0) {
        POSIX_OPEN_DEVNULL(O_WRONLY, child_err);
    } else if (stderr_mode == 1) {
        int fds[2];
        if (make_pipe_cloexec(fds) != 0) { fail_e = errno; goto spawn_cleanup; }
        child_err = fds[1];
        parent_err = fds[0];
        stderr_is_pipe = 1;
    } else if (stderr_mode == 2) {
        int tfd = -1;
        if (create_temp_posix(&tfd) != 0) { fail_e = (g_raw ? g_raw : EIO); goto spawn_cleanup; }
        child_err = tfd;
        parent_err = tfd;
    } else if (stderr_mode == 3 || stderr_mode == 4) {
        int fd = open_path_posix(err_path_s, stderr_mode == 4);
        if (fd < 0) { fail_e = errno; goto spawn_cleanup; }
        child_err = fd;
    } else {
        child_err = -1;
    }

    if (make_pipe_cloexec(ep) != 0) { fail_e = errno; goto spawn_cleanup; }
    if (raise_fd_posix(&ep[0]) != 0 || raise_fd_posix(&ep[1]) != 0) {
        fail_e = errno; goto spawn_cleanup;
    }

    /* Move owned redirection sources out of the std fd range (0/1/2). */
    {
        int moved = raise_fd_cloexec_to3(&child_in);
        if (moved < 0) { fail_e = errno; goto spawn_cleanup; }
    }
    {
        int old_out = child_out;
        int moved = raise_fd_cloexec_to3(&child_out);
        if (moved < 0) { fail_e = errno; goto spawn_cleanup; }
        if (moved > 0) {
            if (parent_out == old_out) parent_out = child_out;
            if (child_err == old_out) child_err = child_out;
            if (parent_err == old_out) parent_err = child_err;
        }
    }
    if (stderr_same) {
        child_err = child_out;
    } else {
        int old_err = child_err;
        int moved = raise_fd_cloexec_to3(&child_err);
        if (moved < 0) { fail_e = errno; goto spawn_cleanup; }
        if (moved > 0) {
            if (parent_err == old_err) parent_err = child_err;
        }
    }
    /* Also move parent-side pipe/temp ends out of the std fd range. */
    {
        int moved = raise_fd_cloexec_to3(&parent_in);
        if (moved < 0) { fail_e = errno; goto spawn_cleanup; }
    }
    {
        int moved = raise_fd_cloexec_to3(&parent_out);
        if (moved < 0) { fail_e = errno; goto spawn_cleanup; }
    }
    {
        int moved = raise_fd_cloexec_to3(&parent_err);
        if (moved < 0) { fail_e = errno; goto spawn_cleanup; }
    }

    long maxfd = posix_fd_ceiling();

    ch = (bos_child *)calloc(1, sizeof(bos_child));
    if (!ch) { fail_e = ENOMEM; goto spawn_cleanup; }
    mlock_init(&ch->lock);
    ch->stdin_fd = -1;
    ch->stdout_fd = -1;
    ch->stderr_fd = -1;

    pid_t pid = fork();
    if (pid < 0) { fail_e = errno; goto spawn_cleanup; }
    if (pid == 0) {
        close(ep[0]);
        if (new_pgrp == 1) {
            if (setpgid(0, 0) != 0) child_die(ep[1], errno);
        } else if (new_pgrp == 2) {
            if (setsid() < 0) child_die(ep[1], errno);
        }
        (void)signal(SIGPIPE, SIG_DFL);
        if (cwd_s && chdir(cwd_s) != 0) child_die(ep[1], errno);
        int targets[3] = { child_in, child_out, child_err };
        for (int i = 0; i < 3; i++) {
            if (targets[i] == i) {
                if (fcntl(i, F_SETFD, 0) < 0) child_die(ep[1], errno);
            } else if (targets[i] >= 0) {
                if (dup2(targets[i], i) < 0) child_die(ep[1], errno);
            }
        }
        int fds_closed = 0;
#if defined(__linux__) && defined(SYS_close_range)
        {
            int cr_ok = 1;
            if (ep[1] > 3) {
                if (syscall(SYS_close_range, 3u, (unsigned int)(ep[1] - 1), 0u) != 0) cr_ok = 0;
            }
            if (cr_ok && syscall(SYS_close_range, (unsigned int)(ep[1] + 1), ~0u, 0u) != 0) cr_ok = 0;
            fds_closed = cr_ok;
        }
#endif
        if (!fds_closed) {
            for (long fd = 3; fd < maxfd && fd <= (long)INT_MAX; fd++) {
                if (fd == (long)ep[1]) continue;
                close((int)fd);
            }
        }
        execve(resolved, argv, envp);
        child_die(ep[1], errno);
    }

    /* parent */
    if (ep[1] >= 0) { close(ep[1]); ep[1] = -1; }
    if (child_in >= 0 && child_in != parent_in && child_in != parent_out && child_in != parent_err) close(child_in);
    if (child_out >= 0 && child_out != parent_out && child_out != parent_err) close(child_out);
    if (child_err >= 0 && child_err != child_out && child_err != parent_out && child_err != parent_err) close(child_err);
    child_in = child_out = child_err = -1;

    int32_t child_errno = 0;
    uint8_t eb[4];
    size_t got = 0;
    for (;;) {
        ssize_t n = read(ep[0], eb + got, 4u - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            child_errno = errno;
            break;
        }
        if (n == 0) break;
        got += (size_t)n;
        if (got == 4u) break;
    }
    close(ep[0]); ep[0] = -1;
    if (got == 4u) child_errno = (int32_t)rd_u32le(eb);
    else if (got != 0u) child_errno = EIO;

    if (child_errno != 0) {
        if (new_pgrp != 0) (void)kill(-pid, SIGKILL);
        (void)kill(pid, SIGKILL);
        int st;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        if (parent_in >= 0) close(parent_in);
        if (parent_out >= 0) close(parent_out);
        if (parent_err >= 0 && parent_err != parent_out) close(parent_err);
        child_destroy(ch);
        free(envp); envlist_free(&env); free(argv); bsl_free(&args);
        free(resolved); free(prog_s); free(cwd_s); free(out_path_s); free(err_path_s);
        return bos_fail64_posix(child_errno);
    }

    free(envp); envlist_free(&env); free(argv); bsl_free(&args);
    free(resolved);

    ch->pid = (int32_t)pid;
    ch->new_pgrp = (int)new_pgrp;
    ch->stdin_fd = parent_in;
    ch->stdout_fd = parent_out;
    ch->stderr_fd = stderr_same ? -1 : parent_err;
    ch->stdin_mode = (int)stdin_mode;
    ch->stdout_mode = (int)stdout_mode;
    ch->stderr_mode = (int)stderr_mode;
    ch->stderr_same = stderr_same;
    ch->stdout_is_pipe = stdout_is_pipe;
    ch->stderr_is_pipe = stderr_is_pipe;
    ch->stdout_path = out_path_s;
    ch->stderr_path = err_path_s;
    *out_pid = (uint32_t)pid;
    int64_t id = table_add(BOS_K_CHILD, child_destroy, ch);
    if (id < 0) {
        *out_pid = 0u;
        if (ch->pid > 0) {
            if (ch->new_pgrp != 0) (void)kill(-ch->pid, SIGKILL);
            (void)kill(ch->pid, SIGKILL);
            int st;
            while (waitpid(ch->pid, &st, 0) < 0 && errno == EINTR) {}
        }
        child_destroy(ch);
        free(prog_s); free(cwd_s);
        return -1;
    }
    free(prog_s); free(cwd_s);
    return id;

spawn_cleanup:
    if (parent_in >= 0) close(parent_in);
    if (parent_out >= 0) close(parent_out);
    if (parent_err >= 0 && parent_err != parent_out) close(parent_err);
    if (child_in >= 0) close(child_in);
    if (child_out >= 0 && child_out != parent_out && child_out != parent_err) close(child_out);
    if (child_err >= 0 && child_err != child_out && child_err != parent_out && child_err != parent_err) close(child_err);
    if (ep[0] >= 0) close(ep[0]);
    if (ep[1] >= 0) close(ep[1]);
    if (ch) child_destroy(ch);
    free(envp); envlist_free(&env); free(argv); bsl_free(&args);
    free(resolved); free(prog_s); free(cwd_s); free(out_path_s); free(err_path_s);
    return bos_fail64_posix(fail_e ? fail_e : EINVAL);
#undef POSIX_OPEN_DEVNULL
}

static int32_t wait_decode_posix(int st) {
    if (WIFEXITED(st)) return (int32_t)WEXITSTATUS(st);
    if (WIFSIGNALED(st)) return -(int32_t)WTERMSIG(st);
    return 0;
}

int32_t ba_bos_child_try_wait(int64_t h, int32_t *out_code) {
    if (!out_code) return bos_seterr(11, EINVAL);
    *out_code = 0;
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int32_t rc;
    mlock_lock(&c->lock);
    if (c->exited) {
        *out_code = c->exit_code;
        rc = 1;
    } else {
        int st;
        pid_t r;
        do { r = waitpid(c->pid, &st, WNOHANG); } while (r < 0 && errno == EINTR);
        if (r == 0) {
            rc = 0;
        } else if (r == c->pid) {
            c->exited = 1;
            c->reaped = 1;
            c->exit_code = wait_decode_posix(st);
            *out_code = c->exit_code;
            rc = 1;
        } else if (r < 0 && errno == ECHILD) {
            c->exited = 1;
            c->reaped = 1;
            *out_code = c->exit_code;
            rc = 1;
        } else {
            rc = bos_seterr(11, errno);
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_wait(int64_t h, int32_t *out_code) {
    if (!out_code) return bos_seterr(11, EINVAL);
    *out_code = 0;
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int32_t rc;
    mlock_lock(&c->lock);
    if (c->exited) {
        *out_code = c->exit_code;
        rc = 1;
    } else {
        int st;
        pid_t r;
        do { r = waitpid(c->pid, &st, 0); } while (r < 0 && errno == EINTR);
        if (r == c->pid) {
            c->exited = 1;
            c->reaped = 1;
            c->exit_code = wait_decode_posix(st);
            *out_code = c->exit_code;
            rc = 1;
        } else if (r < 0 && errno == ECHILD) {
            c->exited = 1;
            c->reaped = 1;
            *out_code = c->exit_code;
            rc = 1;
        } else {
            rc = bos_seterr(11, errno);
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_kill(int64_t h, int32_t kill_group) {
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int32_t rc = 0;
    mlock_lock(&c->lock);
    if (!c->exited) {
        if (kill_group) rc = kill(-c->pid, SIGKILL);
        else rc = kill(c->pid, SIGKILL);
        if (rc != 0 && errno == ESRCH) rc = 0;
        if (rc != 0) rc = bos_fail_posix(errno);
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int64_t ba_bos_child_stdin_write(int64_t h, const uint8_t *data, size_t len) {
    if (!data && len > 0) return bos_fail64_posix(EINVAL);
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_fail64_posix(EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int64_t rc = 0;
    mlock_lock(&c->lock);
    if (c->stdin_fd < 0) {
        rc = bos_fail64_posix(EBADF);
    } else if (len == 0u) {
        rc = 0;
    } else {
        (void)signal(SIGPIPE, SIG_IGN);
        size_t off = 0;
        while (off < len) {
            ssize_t n = write(c->stdin_fd, data + off, len - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                rc = bos_fail64_posix(errno);
                break;
            }
            if (n == 0) { rc = bos_fail64_posix(EPIPE); break; }
            off += (size_t)n;
        }
        if (rc >= 0) rc = (int64_t)off;
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_stdin_close(int64_t h) {
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    mlock_lock(&c->lock);
    if (c->stdin_fd >= 0) {
        close(c->stdin_fd);
        c->stdin_fd = -1;
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return 0;
}

static int poll_read_posix(int fd, int timeout_ms) {
    if (timeout_ms < 0) {
        for (;;) {
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int r = poll(&pfd, 1, -1);
            if (r > 0) return 1;
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
    }
    uint64_t deadline = timeout_ms > 0 ? ba_bos_mono_ns() + (uint64_t)timeout_ms * 1000000ULL : 0u;
    for (;;) {
        int wait_ms = timeout_ms;
        if (timeout_ms > 0) {
            uint64_t now = ba_bos_mono_ns();
            if (now >= deadline) return 0;
            uint64_t left = (deadline - now) / 1000000ULL;
            if (left == 0u) left = 1u;
            wait_ms = left > 0x7fffffffULL ? 0x7fffffff : (int)left;
        }
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int r = poll(&pfd, 1, wait_ms);
        if (r > 0) return 1;
        if (r == 0) return 0;
        if (errno == EINTR) {
            if (timeout_ms == 0) return 0;
            continue;
        }
        return -1;
    }
}

int64_t ba_bos_child_read_pipe(int64_t h, int32_t which, uint8_t *out, size_t out_len, int32_t timeout_ms) {
    if (!out && out_len > 0) return bos_fail64_posix(EINVAL);
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_fail64_posix(EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int64_t rc;
    mlock_lock(&c->lock);
    int fd = -1;
    if (which == 1) {
        fd = c->stdout_is_pipe ? c->stdout_fd : -1;
    } else if (which == 2) {
        if (c->stderr_same) fd = c->stdout_is_pipe ? c->stdout_fd : -1;
        else fd = c->stderr_is_pipe ? c->stderr_fd : -1;
    }
    if (fd < 0) {
        rc = bos_fail64_posix(EINVAL);
    } else if (out_len == 0u) {
        rc = 0;
    } else {
        if (timeout_ms >= 0) {
            int pr = poll_read_posix(fd, timeout_ms);
            if (pr == 0) {
                g_err = timeout_ms == 0 ? 7 : 8;
                g_raw = timeout_ms == 0 ? EAGAIN : ETIMEDOUT;
                rc = -1;
            } else if (pr < 0) {
                rc = bos_fail64_posix(errno);
            } else {
                ssize_t n;
                do { n = read(fd, out, out_len); } while (n < 0 && errno == EINTR);
                if (n < 0) rc = bos_fail64_posix(errno);
                else rc = (int64_t)n;
            }
        } else {
            ssize_t n;
            do { n = read(fd, out, out_len); } while (n < 0 && errno == EINTR);
            if (n < 0) rc = bos_fail64_posix(errno);
            else rc = (int64_t)n;
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

static int read_stream_all_posix(int fd, const char *path, int use_pread,
                                 uint64_t max_bytes, uint8_t **out_data, size_t *out_len) {
    *out_data = NULL;
    *out_len = 0u;
    int own_fd = -1;
    if (path) {
        own_fd = open(path, O_RDONLY);
        if (own_fd < 0) return bos_fail_posix(errno);
        fd = own_fd;
    } else if (fd < 0) {
        return bos_seterr(11, EBADF);
    }
    size_t cap = 4096u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        if (own_fd >= 0) close(own_fd);
        return bos_seterr(11, ENOMEM);
    }
    size_t len = 0u;
    uint64_t off = 0u;
    for (;;) {
        size_t want = 65536u;
        if (max_bytes != 0u) {
            if ((uint64_t)len >= max_bytes) break;
            uint64_t left = max_bytes - (uint64_t)len;
            if (left < (uint64_t)want) want = (size_t)left;
        }
        if (len + want > cap) {
            size_t nc = cap;
            while (nc < len + want) {
                if (nc > SIZE_MAX / 2u) { nc = len + want; break; }
                nc *= 2u;
            }
            uint8_t *nb = (uint8_t *)realloc(buf, nc);
            if (!nb) {
                free(buf);
                if (own_fd >= 0) close(own_fd);
                return bos_seterr(11, ENOMEM);
            }
            buf = nb; cap = nc;
        }
        ssize_t n;
        if (use_pread) {
            n = pread(fd, buf + len, want, (off_t)off);
        } else {
            n = read(fd, buf + len, want);
        }
        if (n < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            free(buf);
            if (own_fd >= 0) close(own_fd);
            return bos_fail_posix(e);
        }
        if (n == 0) break;
        len += (size_t)n;
        off += (uint64_t)n;
    }
    if (own_fd >= 0) close(own_fd);
    *out_data = buf;
    *out_len = len;
    return 0;
}

static int64_t child_read_file_impl_posix(int64_t h, int32_t which, uint64_t max_bytes) {
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_fail64_posix(EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int64_t rc = -1;
    mlock_lock(&c->lock);
    if (which != 1 && which != 2) {
        rc = bos_fail64_posix(EINVAL);
    } else {
        if (which == 2 && c->stderr_same) which = 1;
        int mode;
        int fd;
        const char *path;
        if (which == 1) {
            mode = c->stdout_mode;
            fd = c->stdout_fd;
            path = c->stdout_path;
        } else {
            mode = c->stderr_mode;
            fd = c->stderr_fd;
            path = c->stderr_path;
        }
        if (mode == 2) {
            uint8_t *data = NULL;
            size_t len = 0u;
            if (read_stream_all_posix(fd, NULL, 1, max_bytes, &data, &len) != 0) {
                rc = -1;
            } else {
                if (tls_set(data, len) != 0) rc = -1;
                else rc = 0;
                free(data);
            }
        } else if (mode == 3 || mode == 4) {
            uint8_t *data = NULL;
            size_t len = 0u;
            if (!path) rc = bos_fail64_posix(EINVAL);
            else if (read_stream_all_posix(-1, path, 0, max_bytes, &data, &len) != 0) rc = -1;
            else {
                if (tls_set(data, len) != 0) rc = -1;
                else rc = 0;
                free(data);
            }
        } else {
            rc = bos_fail64_posix(EINVAL);
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_read_file_all(int64_t h, int32_t which) {
    return (int32_t)child_read_file_impl_posix(h, which, 0u);
}

int32_t ba_bos_child_read_file_head(int64_t h, int32_t which, uint64_t max_bytes) {
    return (int32_t)child_read_file_impl_posix(h, which, max_bytes);
}

void ba_bos_child_close(int64_t h, int32_t kill_if_running) {
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return;
    bos_child *c = (bos_child *)o->ptr;
    mlock_lock(&c->lock);
    if (!c->exited && kill_if_running) {
        if (c->new_pgrp != 0) (void)kill(-c->pid, SIGKILL);
        (void)kill(c->pid, SIGKILL);
    }
    if (!c->reaped) {
        int st;
        int flags = (kill_if_running || c->exited) ? 0 : WNOHANG;
        pid_t r;
        do { r = waitpid(c->pid, &st, flags); } while (r < 0 && errno == EINTR);
        if (r == c->pid) {
            c->exited = 1;
            c->reaped = 1;
            c->exit_code = wait_decode_posix(st);
        } else if (r < 0 && errno == ECHILD) {
            c->reaped = 1;
        }
    }
    mlock_unlock(&c->lock);
    table_remove(h, BOS_K_CHILD);
    obj_put(o);
}

static int posix_sig_from_kind(int32_t sig_kind, int *out_sig) {
    switch (sig_kind) {
        case 0: *out_sig = 0; return 0;
        case 1: *out_sig = SIGTERM; return 0;
        case 2: *out_sig = SIGKILL; return 0;
        case 3: *out_sig = SIGSTOP; return 0;
        case 4: *out_sig = SIGCONT; return 0;
        default: return -1;
    }
}

int32_t ba_bos_signal_pid(uint32_t pid, int32_t sig_kind) {
    if (pid <= 1u || pid > (uint32_t)INT_MAX) return bos_seterr(11, EINVAL);
    int sig = 0;
    if (posix_sig_from_kind(sig_kind, &sig) != 0) return bos_seterr(11, EINVAL);
    if (kill((pid_t)pid, sig) == 0) return 0;
    if (errno == ESRCH) return 1;
    return bos_fail_posix(errno);
}

int32_t ba_bos_signal_pgrp(uint32_t pgid, int32_t sig_kind) {
    if (pgid <= 1u || pgid > (uint32_t)INT_MAX) return bos_seterr(11, EINVAL);
    int sig = 0;
    if (posix_sig_from_kind(sig_kind, &sig) != 0) return bos_seterr(11, EINVAL);
    if (kill(-(pid_t)pgid, sig) == 0) return 0;
    if (errno == ESRCH) return 1;
    return bos_fail_posix(errno);
}

int32_t ba_bos_proc_alive(uint32_t pid) {
    if (pid == 0u || pid > (uint32_t)INT_MAX) return 0;
    if (kill((pid_t)pid, 0) != 0) {
        if (errno == ESRCH) return 0;
        if (errno == EPERM) return 1;
        return bos_fail_posix(errno);
    }
#if defined(__linux__)
    char path[64];
    snprintf(path, sizeof(path), "/proc/%u/stat", (unsigned)pid);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 1;
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return 1;
    buf[n] = 0;
    char *rp = strrchr(buf, ')');
    if (rp && rp[1] == ' ' && rp[2] != 0) {
        char st = rp[2];
        if (st == 'Z' || st == 'X' || st == 'x') return 0;
    }
    return 1;
#elif defined(__APPLE__)
    struct proc_bsdinfo info;
    int r = proc_pidinfo((int)pid, PROC_PIDTBSDINFO, 0, &info, (int)sizeof(info));
    if (r == (int)sizeof(info)) {
        if (info.pbi_status == SZOMB) return 0;
    }
    return 1;
#else
    return 1;
#endif
}

#else /* _WIN32 */

/* Windows child implementation is defined below. */

/* ------------------------------ Windows -------------------------------- */

static int win_utf8n_to_wide(const uint8_t *p, size_t n, wchar_t **out) {
    *out = NULL;
    if (!p && n > 0) return bos_seterr(11, EINVAL);
    if (n > 0 && memchr(p, 0, n) != NULL) return bos_seterr(11, EINVAL);
    if (n > (size_t)INT32_MAX) return bos_seterr(11, EINVAL);
    if (n == 0u) {
        wchar_t *w = (wchar_t *)calloc(1, sizeof(wchar_t));
        if (!w) return bos_seterr(11, ENOMEM);
        *out = w;
        return 0;
    }
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, NULL, 0);
    if (need <= 0) return bos_seterr(11, GetLastError());
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!w) return bos_seterr(11, ENOMEM);
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, w, need) <= 0) {
        DWORD e = GetLastError();
        free(w);
        return bos_seterr(11, (int32_t)e);
    }
    w[need] = 0;
    *out = w;
    return 0;
}

static int win_utf8_to_wide(const char *s, wchar_t **out) {
    if (!s) s = "";
    return win_utf8n_to_wide((const uint8_t *)s, strlen(s), out);
}

static int win_path_exists(const wchar_t *p) {
    DWORD attrs = GetFileAttributesW(p);
    if (attrs == INVALID_FILE_ATTRIBUTES) return 0;
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u) return 0;
    return 1;
}

static int win_temp_file_pair(HANDLE *parent, HANDLE *child) {
    *parent = INVALID_HANDLE_VALUE;
    *child = INVALID_HANDLE_VALUE;
    wchar_t *dir = NULL;
    tmp_env_lock();
    {
        static const wchar_t *names[3] = { L"TMPDIR", L"TMP", L"TEMP" };
        for (int i = 0; i < 3 && !dir; i++) {
            DWORD n = GetEnvironmentVariableW(names[i], NULL, 0);
            if (n > 0u) {
                wchar_t *v = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
                if (!v) {
                    tmp_env_unlock();
                    return bos_seterr(11, ENOMEM);
                }
                DWORD got = GetEnvironmentVariableW(names[i], v, n);
                if (got > 0u && got < n) dir = v;
                else free(v);
            }
        }
    }
    tmp_env_unlock();
    if (!dir) {
        DWORD cap = 260u;
        dir = (wchar_t *)malloc((size_t)cap * sizeof(wchar_t));
        if (!dir) return bos_seterr(11, ENOMEM);
        for (;;) {
            DWORD n = GetTempPathW(cap, dir);
            if (n == 0u) {
                DWORD e = GetLastError();
                free(dir);
                return bos_seterr(11, (int32_t)e);
            }
            if (n < cap) break;
            cap = n + 2u;
            wchar_t *nd = (wchar_t *)realloc(dir, (size_t)cap * sizeof(wchar_t));
            if (!nd) { free(dir); return bos_seterr(11, ENOMEM); }
            dir = nd;
        }
    }
    size_t dlen = wcslen(dir);
    int add_sep = (dlen == 0u || (dir[dlen - 1u] != L'\\' && dir[dlen - 1u] != L'/')) ? 1 : 0;
    size_t pcap = dlen + 96u;
    wchar_t *path = (wchar_t *)malloc(pcap * sizeof(wchar_t));
    if (!path) { free(dir); return bos_seterr(11, ENOMEM); }
    for (;;) {
        uint64_t r = 0;
        if (ba_bos_random((uint8_t *)&r, sizeof(r)) != 0) {
            r = ba_bos_next_seq() ^ ((uint64_t)GetCurrentProcessId() << 32);
        }
        swprintf(path, pcap, L"%ls%lsba-bench-%lu-%llu.tmp", dir,
                 add_sep ? L"\\" : L"", (unsigned long)GetCurrentProcessId(), (unsigned long long)r);
        HANDLE h = CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, CREATE_NEW,
                               FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            HANDLE dup = NULL;
            if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
                DWORD e = GetLastError();
                CloseHandle(h);
                free(path); free(dir);
                return bos_seterr(11, (int32_t)e);
            }
            *parent = h;
            *child = dup;
            free(path); free(dir);
            return 0;
        }
        DWORD e = GetLastError();
        if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) continue;
        free(path); free(dir);
        return bos_seterr(11, (int32_t)e);
    }
}

static int win_env_cmp_ci(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return _stricmp(sa, sb);
}

static int win_build_env_block(bos_envlist *env, wchar_t **out) {
    *out = NULL;
    if (env->n > 1u) qsort(env->v, env->n, sizeof(char *), win_env_cmp_ci);
    size_t total = 0u;
    for (size_t i = 0; i < env->n; i++) {
        int wl = MultiByteToWideChar(CP_UTF8, 0, env->v[i], -1, NULL, 0);
        if (wl <= 0) return bos_seterr(11, EINVAL);
        total += (size_t)wl;
    }
    wchar_t *blk = (wchar_t *)calloc(total + 2u, sizeof(wchar_t));
    if (!blk) return bos_seterr(11, ENOMEM);
    size_t at = 0u;
    for (size_t i = 0; i < env->n; i++) {
        int wl = MultiByteToWideChar(CP_UTF8, 0, env->v[i], -1, NULL, 0);
        if (wl <= 0) { free(blk); return bos_seterr(11, EINVAL); }
        MultiByteToWideChar(CP_UTF8, 0, env->v[i], -1, blk + at, wl);
        at += (size_t)wl;
    }
    blk[at] = 0;
    blk[at + 1u] = 0;
    *out = blk;
    return 0;
}

static int win_try_file_utf8(const char *cand, wchar_t **out) {
    wchar_t *w = NULL;
    if (win_utf8_to_wide(cand, &w) != 0) return -1;
    if (win_path_exists(w)) { *out = w; return 1; }
    free(w);
    return 0;
}

static int win_ends_with_ci(const char *s, const char *suffix) {
    size_t sl = strlen(s), fl = strlen(suffix);
    if (fl > sl) return 0;
    return _stricmp(s + sl - fl, suffix) == 0;
}

static int win_resolve_prog(const char *prog, const bos_envlist *env, wchar_t **out) {
    *out = NULL;
    if (strchr(prog, '\\') || strchr(prog, '/') || strchr(prog, ':')) {
        wchar_t *w = NULL;
        if (win_utf8_to_wide(prog, &w) != 0) return -1;
        if (win_path_exists(w)) { *out = w; return 0; }
        free(w);
        size_t pl = strlen(prog);
        int has_dot = 0;
        const char *slash = strrchr(prog, '\\');
        const char *slash2 = strrchr(prog, '/');
        const char *base = slash ? slash + 1 : prog;
        if (slash2 && slash2 + 1 > base) base = slash2 + 1;
        if (strchr(base, '.') != NULL) has_dot = 1;
        if (!has_dot) {
            char *alt = (char *)malloc(pl + 5u);
            if (!alt) { bos_seterr(11, ENOMEM); return -1; }
            memcpy(alt, prog, pl);
            memcpy(alt + pl, ".exe", 5u);
            int r = win_try_file_utf8(alt, out);
            free(alt);
            if (r == 1) return 0;
            if (r < 0) return -1;
        }
        bos_seterr(1, ERROR_FILE_NOT_FOUND);
        return -1;
    }
    const char *path = envlist_get(env, "PATH");
    if (!path || !*path) path = "C:\\Windows\\System32;C:\\Windows";
    const char *patext = envlist_get(env, "PATHEXT");
    if (!patext || !*patext) patext = ".COM;.EXE;.BAT;.CMD";
    size_t pl = strlen(prog);
    const char *p = path;
    for (;;) {
        const char *semi = strchr(p, ';');
        size_t dl = semi ? (size_t)(semi - p) : strlen(p);
        while (dl > 0u && (*p == ' ' || *p == '\t')) { p += 1; dl -= 1u; }
        while (dl > 0u && (p[dl - 1u] == ' ' || p[dl - 1u] == '\t')) dl -= 1u;
        const char *dir = p;
        size_t dlen = dl;
        if (dlen >= 2u && dir[0] == '"' && dir[dlen - 1u] == '"') { dir += 1; dlen -= 2u; }
        int need_sep = dlen > 0u && dir[dlen - 1u] != '\\' && dir[dlen - 1u] != '/';
        size_t clen = dlen + (need_sep ? 1u : 0u) + pl;
        char *cand = (char *)malloc(clen + 1u + 16u);
        if (!cand) { bos_seterr(11, ENOMEM); return -1; }
        size_t at = 0u;
        if (dlen > 0u) { memcpy(cand, dir, dlen); at = dlen; }
        if (need_sep) cand[at++] = '\\';
        memcpy(cand + at, prog, pl);
        at += pl;
        cand[at] = 0;
        int r = win_try_file_utf8(cand, out);
        if (r == 1) { free(cand); return 0; }
        if (r < 0) { free(cand); return -1; }
        const char *ex = patext;
        for (;;) {
            const char *esemi = strchr(ex, ';');
            size_t el = esemi ? (size_t)(esemi - ex) : strlen(ex);
            if (el > 0u) {
                char *ext = (char *)malloc(el + 1u);
                if (!ext) { free(cand); bos_seterr(11, ENOMEM); return -1; }
                memcpy(ext, ex, el);
                ext[el] = 0;
                int skip = win_ends_with_ci(prog, ext);
                if (!skip) {
                    char *alt = (char *)malloc(at + el + 1u);
                    if (!alt) { free(ext); free(cand); bos_seterr(11, ENOMEM); return -1; }
                    memcpy(alt, cand, at);
                    memcpy(alt + at, ext, el);
                    alt[at + el] = 0;
                    int rr = win_try_file_utf8(alt, out);
                    free(alt);
                    if (rr == 1) { free(ext); free(cand); return 0; }
                    if (rr < 0) { free(ext); free(cand); return -1; }
                }
                free(ext);
            }
            if (!esemi) break;
            ex = esemi + 1;
        }
        free(cand);
        if (!semi) break;
        p = semi + 1;
    }
    bos_seterr(1, ERROR_FILE_NOT_FOUND);
    return -1;
}

static int win_cmdline_append(const wchar_t *w, size_t wn, wchar_t **line, size_t *len, size_t *cap) {
    size_t need = wn * 2u + 8u;
    if (*len + need > *cap) {
        size_t nc = *cap ? *cap : 256u;
        while (nc < *len + need) {
            if (nc > SIZE_MAX / 2u / sizeof(wchar_t)) { bos_seterr(11, ENOMEM); return -1; }
            nc *= 2u;
        }
        wchar_t *nl = (wchar_t *)realloc(*line, nc * sizeof(wchar_t));
        if (!nl) { bos_seterr(11, ENOMEM); return -1; }
        *line = nl;
        *cap = nc;
    }
    (*line)[(*len)++] = L'"';
    size_t bs = 0u;
    for (size_t i = 0; i < wn; i++) {
        wchar_t ch = w[i];
        if (ch == L'\\') {
            bs += 1u;
        } else if (ch == L'"') {
            for (size_t k = 0; k < bs * 2u + 1u; k++) (*line)[(*len)++] = L'\\';
            bs = 0u;
            (*line)[(*len)++] = L'"';
        } else {
            for (size_t k = 0; k < bs; k++) (*line)[(*len)++] = L'\\';
            bs = 0u;
            (*line)[(*len)++] = ch;
        }
    }
    for (size_t k = 0; k < bs * 2u; k++) (*line)[(*len)++] = L'\\';
    (*line)[(*len)++] = L'"';
    (*line)[(*len)++] = L' ';
    (*line)[*len] = 0;
    return 0;
}

static int win_build_cmdline(const bsl_strs *args, const char *prog, wchar_t **out) {
    wchar_t *line = NULL;
    size_t len = 0u, cap = 0u;
    size_t count = args->n > 0 ? args->n : 1u;
    for (size_t i = 0; i < count; i++) {
        const char *a = args->n > 0 ? args->v[i] : prog;
        wchar_t *w = NULL;
        if (win_utf8_to_wide(a, &w) != 0) {
            free(line);
            return -1;
        }
        int rc = win_cmdline_append(w, wcslen(w), &line, &len, &cap);
        free(w);
        if (rc != 0) { free(line); return -1; }
    }
    if (!line) {
        line = (wchar_t *)calloc(1, sizeof(wchar_t));
        if (!line) { bos_seterr(11, ENOMEM); return -1; }
    }
    *out = line;
    return 0;
}

typedef struct bos_child {
    bos_mlock lock;
    int32_t pid;
    DWORD dwpid;
    HANDLE proc;
    HANDLE job;
    int exited;
    int32_t exit_code;
    int new_pgrp;
    HANDLE stdin_w;
    HANDLE stdout_r;
    HANDLE stderr_r;
    int stdin_mode;
    int stdout_mode;
    int stderr_mode;
    int stderr_same;
    int stdout_is_pipe;
    int stderr_is_pipe;
    wchar_t *stdout_path;
    wchar_t *stderr_path;
} bos_child;

static void child_destroy(void *p) {
    bos_child *c = (bos_child *)p;
    if (!c) return;
    if (c->stdin_w != NULL && c->stdin_w != INVALID_HANDLE_VALUE) CloseHandle(c->stdin_w);
    if (c->stdout_r != NULL && c->stdout_r != INVALID_HANDLE_VALUE) CloseHandle(c->stdout_r);
    if (c->stderr_r != NULL && c->stderr_r != INVALID_HANDLE_VALUE && c->stderr_r != c->stdout_r) CloseHandle(c->stderr_r);
    if (c->proc != NULL && c->proc != INVALID_HANDLE_VALUE) CloseHandle(c->proc);
    if (c->job != NULL && c->job != INVALID_HANDLE_VALUE) CloseHandle(c->job);
    free(c->stdout_path);
    free(c->stderr_path);
    mlock_destroy(&c->lock);
    free(c);
}

int64_t ba_bos_spawn(const uint8_t *prog, size_t prog_len,
                     const uint8_t *argv_bsl, size_t argv_len,
                     const uint8_t *cwd, size_t cwd_len,
                     int32_t env_clear,
                     const uint8_t *env_set_bsl, size_t env_set_len,
                     const uint8_t *env_unset_bsl, size_t env_unset_len,
                     int32_t stdin_mode, int32_t stdout_mode, int32_t stderr_mode,
                     const uint8_t *stdout_path, size_t stdout_path_len,
                     const uint8_t *stderr_path, size_t stderr_path_len,
                     int32_t new_pgrp, uint32_t *out_pid) {
    if (!out_pid) { bos_seterr(11, EINVAL); return -1; }
    *out_pid = 0u;
    if (new_pgrp < 0 || new_pgrp > 2) { bos_seterr(11, EINVAL); return -1; }
    if (stdin_mode < 0 || stdin_mode > 5) { bos_seterr(11, EINVAL); return -1; }
    if (stdout_mode < 0 || stdout_mode > 5) { bos_seterr(11, EINVAL); return -1; }
    if (stderr_mode < 0 || stderr_mode > 6) { bos_seterr(11, EINVAL); return -1; }

    wchar_t *prog_w = NULL;
    if (prog_len == 0u || !prog) { bos_seterr(11, EINVAL); return -1; }
    if (memchr(prog, 0, prog_len) != NULL) { bos_seterr(11, EINVAL); return -1; }
    if (prog_len > (size_t)INT32_MAX) { bos_seterr(11, EINVAL); return -1; }
    {
        int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)prog, (int)prog_len, NULL, 0);
        if (need <= 0) { bos_seterr(11, EINVAL); return -1; }
        prog_w = (wchar_t *)malloc(((size_t)need + 1u) * sizeof(wchar_t));
        if (!prog_w) { bos_seterr(11, ENOMEM); return -1; }
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)prog, (int)prog_len, prog_w, need);
        prog_w[need] = 0;
    }
    char *prog_s = (char *)malloc(prog_len + 1u);
    if (!prog_s) { free(prog_w); bos_seterr(11, ENOMEM); return -1; }
    memcpy(prog_s, prog, prog_len);
    prog_s[prog_len] = 0;

    wchar_t *cwd_w = NULL;
    if (cwd_len > 0u) {
        if (win_utf8n_to_wide(cwd, cwd_len, &cwd_w) != 0) { free(prog_s); free(prog_w); return -1; }
    }
    wchar_t *out_path_w = NULL, *err_path_w = NULL;
    if (stdout_mode == 3 || stdout_mode == 4) {
        if (win_utf8n_to_wide(stdout_path, stdout_path_len, &out_path_w) != 0) {
            free(prog_s); free(prog_w); free(cwd_w); return -1;
        }
    }
    if (stderr_mode == 3 || stderr_mode == 4) {
        if (win_utf8n_to_wide(stderr_path, stderr_path_len, &err_path_w) != 0) {
            free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); return -1;
        }
    }

    bsl_strs args;
    if (parse_bsl(argv_bsl, argv_len, &args) != 0) {
        free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); free(err_path_w);
        return -1;
    }
    bos_envlist env;
    if (envlist_build(env_clear != 0, env_set_bsl, env_set_len,
                      env_unset_bsl, env_unset_len, &env) != 0) {
        bsl_free(&args); free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); free(err_path_w);
        return -1;
    }
    wchar_t *app_w = NULL;
    if (win_resolve_prog(prog_s, &env, &app_w) != 0) {
        envlist_free(&env); bsl_free(&args);
        free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); free(err_path_w);
        return -1;
    }
    wchar_t *cmdline = NULL;
    if (win_build_cmdline(&args, prog_s, &cmdline) != 0) {
        free(app_w); envlist_free(&env); bsl_free(&args);
        free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); free(err_path_w);
        return -1;
    }
    wchar_t *envblk = NULL;
    if (win_build_env_block(&env, &envblk) != 0) {
        free(cmdline); free(app_w); envlist_free(&env); bsl_free(&args);
        free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); free(err_path_w);
        return -1;
    }

    bos_child *ch = (bos_child *)calloc(1, sizeof(bos_child));
    if (!ch) {
        free(cmdline); free(app_w); free(envblk); envlist_free(&env); bsl_free(&args);
        free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); free(err_path_w);
        bos_seterr(11, ENOMEM);
        return -1;
    }
    mlock_init(&ch->lock);

    SECURITY_ATTRIBUTES sa;
    sa.nLength = (DWORD)sizeof(sa);
    sa.lpSecurityDescriptor = NULL;
    sa.bInheritHandle = TRUE;
    HANDLE child_in = INVALID_HANDLE_VALUE, child_out = INVALID_HANDLE_VALUE, child_err = INVALID_HANDLE_VALUE;
    HANDLE par_in = INVALID_HANDLE_VALUE, par_out = INVALID_HANDLE_VALUE, par_err = INVALID_HANDLE_VALUE;
    int own_in = 0, own_out = 0, own_err = 0;
    int stdout_is_pipe = 0, stderr_is_pipe = 0, stderr_same = 0;
    int started = 0;
    HANDLE job = NULL;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi));
    DWORD fail_code = ERROR_INVALID_PARAMETER;
    LPPROC_THREAD_ATTRIBUTE_LIST attr_list = NULL;
    int attr_list_init = 0;

#define WIN_NULL_HANDLE(mode, access, dst, own) do { \
        (dst) = CreateFileW(L"NUL", (access), FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, \
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL); \
        if ((dst) == INVALID_HANDLE_VALUE) { fail_code = GetLastError(); goto win_cleanup; } \
        (own) = 1; \
    } while (0)

    if (stdin_mode == 0) {
        WIN_NULL_HANDLE(0, GENERIC_READ, child_in, own_in);
    } else if (stdin_mode == 1) {
        HANDLE r, w;
        if (!CreatePipe(&r, &w, &sa, 0)) { fail_code = GetLastError(); goto win_cleanup; }
        child_in = r; par_in = w; own_in = 1;
        if (!SetHandleInformation(par_in, HANDLE_FLAG_INHERIT, 0)) { fail_code = GetLastError(); goto win_cleanup; }
    } else if (stdin_mode == 5) {
        child_in = GetStdHandle(STD_INPUT_HANDLE);
        if (child_in == NULL || child_in == INVALID_HANDLE_VALUE) {
            WIN_NULL_HANDLE(0, GENERIC_READ, child_in, own_in);
        }
    } else {
        fail_code = ERROR_INVALID_PARAMETER; goto win_cleanup;
    }

    if (stdout_mode == 0) {
        WIN_NULL_HANDLE(0, GENERIC_WRITE, child_out, own_out);
    } else if (stdout_mode == 1) {
        HANDLE r, w;
        if (!CreatePipe(&r, &w, &sa, 0)) { fail_code = GetLastError(); goto win_cleanup; }
        child_out = w; par_out = r; own_out = 1; stdout_is_pipe = 1;
        if (!SetHandleInformation(par_out, HANDLE_FLAG_INHERIT, 0)) { fail_code = GetLastError(); goto win_cleanup; }
    } else if (stdout_mode == 2) {
        if (win_temp_file_pair(&par_out, &child_out) != 0) { fail_code = (DWORD)(g_raw ? g_raw : 11); goto win_cleanup; }
        own_out = 1;
    } else if (stdout_mode == 3 || stdout_mode == 4) {
        DWORD disp = stdout_mode == 3 ? CREATE_ALWAYS : OPEN_ALWAYS;
        child_out = CreateFileW(out_path_w, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, disp, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_out == INVALID_HANDLE_VALUE) { fail_code = GetLastError(); goto win_cleanup; }
        own_out = 1;
        if (stdout_mode == 4) {
            LARGE_INTEGER z;
            z.QuadPart = 0;
            (void)SetFilePointerEx(child_out, z, NULL, FILE_END);
        }
    } else {
        child_out = GetStdHandle(STD_OUTPUT_HANDLE);
        if (child_out == NULL || child_out == INVALID_HANDLE_VALUE) {
            WIN_NULL_HANDLE(0, GENERIC_WRITE, child_out, own_out);
        }
    }

    if (stderr_mode == 6) {
        stderr_same = 1;
        child_err = child_out;
    } else if (stderr_mode == 0) {
        WIN_NULL_HANDLE(0, GENERIC_WRITE, child_err, own_err);
    } else if (stderr_mode == 1) {
        HANDLE r, w;
        if (!CreatePipe(&r, &w, &sa, 0)) { fail_code = GetLastError(); goto win_cleanup; }
        child_err = w; par_err = r; own_err = 1; stderr_is_pipe = 1;
        if (!SetHandleInformation(par_err, HANDLE_FLAG_INHERIT, 0)) { fail_code = GetLastError(); goto win_cleanup; }
    } else if (stderr_mode == 2) {
        if (win_temp_file_pair(&par_err, &child_err) != 0) { fail_code = (DWORD)(g_raw ? g_raw : 11); goto win_cleanup; }
        own_err = 1;
    } else if (stderr_mode == 3 || stderr_mode == 4) {
        DWORD disp = stderr_mode == 3 ? CREATE_ALWAYS : OPEN_ALWAYS;
        child_err = CreateFileW(err_path_w, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, disp, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_err == INVALID_HANDLE_VALUE) { fail_code = GetLastError(); goto win_cleanup; }
        own_err = 1;
        if (stderr_mode == 4) {
            LARGE_INTEGER z;
            z.QuadPart = 0;
            (void)SetFilePointerEx(child_err, z, NULL, FILE_END);
        }
    } else {
        child_err = GetStdHandle(STD_ERROR_HANDLE);
        if (child_err == NULL || child_err == INVALID_HANDLE_VALUE) {
            WIN_NULL_HANDLE(0, GENERIC_WRITE, child_err, own_err);
        }
    }

    HANDLE std_in = child_in != INVALID_HANDLE_VALUE ? child_in : GetStdHandle(STD_INPUT_HANDLE);
    HANDLE std_out = child_out != INVALID_HANDLE_VALUE ? child_out : GetStdHandle(STD_OUTPUT_HANDLE);
    HANDLE std_err = child_err != INVALID_HANDLE_VALUE ? child_err : GetStdHandle(STD_ERROR_HANDLE);
    HANDLE inherit_list[3];
    DWORD inherit_count = 0;
    {
        HANDLE cand[3] = { std_in, std_out, std_err };
        for (int ci = 0; ci < 3; ci++) {
            HANDLE hh = cand[ci];
            if (hh == NULL || hh == INVALID_HANDLE_VALUE) continue;
            DWORD hflags = 0;
            if (!GetHandleInformation(hh, &hflags)) continue;
            if ((hflags & HANDLE_FLAG_INHERIT) == 0u) continue;
            int dup = 0;
            for (DWORD k = 0; k < inherit_count; k++) {
                if (inherit_list[k] == hh) { dup = 1; break; }
            }
            if (!dup) inherit_list[inherit_count++] = hh;
        }
    }
    STARTUPINFOEXW si;
    memset(&si, 0, sizeof(si));
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = std_in;
    si.StartupInfo.hStdOutput = std_out;
    si.StartupInfo.hStdError = std_err;
    DWORD creation = CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED;
    if (new_pgrp >= 1) creation |= CREATE_NEW_PROCESS_GROUP;
    if (new_pgrp == 2) creation |= DETACHED_PROCESS;
    BOOL inherit_handles = FALSE;
    if (inherit_count > 0u) {
        SIZE_T attr_size = 0;
        (void)InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
        if (attr_size == 0u) { fail_code = ERROR_INVALID_PARAMETER; goto win_cleanup; }
        attr_list = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size);
        if (!attr_list) { fail_code = ERROR_NOT_ENOUGH_MEMORY; goto win_cleanup; }
        if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size)) {
            fail_code = GetLastError();
            free(attr_list);
            attr_list = NULL;
            goto win_cleanup;
        }
        attr_list_init = 1;
        if (!UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                       inherit_list, (SIZE_T)inherit_count * sizeof(HANDLE),
                                       NULL, NULL)) {
            fail_code = GetLastError();
            goto win_cleanup;
        }
        si.StartupInfo.cb = (DWORD)sizeof(STARTUPINFOEXW);
        si.lpAttributeList = attr_list;
        creation |= EXTENDED_STARTUPINFO_PRESENT;
        inherit_handles = TRUE;
    } else {
        si.StartupInfo.cb = (DWORD)sizeof(STARTUPINFOW);
    }
    job = CreateJobObjectW(NULL, NULL);
    if (!job) { fail_code = GetLastError(); goto win_cleanup; }
    BOOL created = CreateProcessW(app_w, cmdline, NULL, NULL, inherit_handles, creation, envblk, cwd_w,
                                  (LPSTARTUPINFOW)&si, &pi);
    if (attr_list != NULL) {
        if (attr_list_init) DeleteProcThreadAttributeList(attr_list);
        free(attr_list);
        attr_list = NULL;
        attr_list_init = 0;
    }
    if (!created) {
        fail_code = GetLastError();
        goto win_cleanup;
    }
    started = 1;
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        fail_code = GetLastError();
        goto win_cleanup;
    }
    if (ResumeThread(pi.hThread) == (DWORD)-1) {
        fail_code = GetLastError();
        goto win_cleanup;
    }
    CloseHandle(pi.hThread);
    pi.hThread = NULL;

    if (own_in && child_in != INVALID_HANDLE_VALUE) { CloseHandle(child_in); child_in = INVALID_HANDLE_VALUE; }
    if (own_out && child_out != INVALID_HANDLE_VALUE) { CloseHandle(child_out); child_out = INVALID_HANDLE_VALUE; }
    if (own_err && child_err != INVALID_HANDLE_VALUE && child_err != child_out) { CloseHandle(child_err); child_err = INVALID_HANDLE_VALUE; }

    ch->pid = (int32_t)pi.dwProcessId;
    ch->dwpid = pi.dwProcessId;
    ch->proc = pi.hProcess;
    ch->job = job;
    ch->new_pgrp = (int)new_pgrp;
    ch->stdin_w = par_in;
    ch->stdout_r = par_out;
    ch->stderr_r = stderr_same ? INVALID_HANDLE_VALUE : par_err;
    ch->stdin_mode = (int)stdin_mode;
    ch->stdout_mode = (int)stdout_mode;
    ch->stderr_mode = (int)stderr_mode;
    ch->stderr_same = stderr_same;
    ch->stdout_is_pipe = stdout_is_pipe;
    ch->stderr_is_pipe = stderr_is_pipe;
    ch->stdout_path = out_path_w;
    ch->stderr_path = err_path_w;
    *out_pid = pi.dwProcessId;
    pi.hProcess = NULL;
    job = NULL;
    par_in = par_out = par_err = INVALID_HANDLE_VALUE;
    out_path_w = err_path_w = NULL;
    int64_t id = table_add(BOS_K_CHILD, child_destroy, ch);
    if (id < 0) {
        *out_pid = 0u;
        if (ch->job != NULL && ch->job != INVALID_HANDLE_VALUE) {
            (void)TerminateJobObject(ch->job, 1u);
        }
        if (ch->proc != NULL && ch->proc != INVALID_HANDLE_VALUE) {
            (void)TerminateProcess(ch->proc, 1u);
            (void)WaitForSingleObject(ch->proc, INFINITE);
        }
        child_destroy(ch);
        free(cmdline); free(app_w); free(envblk); envlist_free(&env); bsl_free(&args);
        free(prog_s); free(prog_w); free(cwd_w);
        return -1;
    }
    free(cmdline); free(app_w); free(envblk); envlist_free(&env); bsl_free(&args);
    free(prog_s); free(prog_w); free(cwd_w);
    return id;

win_cleanup:
    if (attr_list != NULL) {
        if (attr_list_init) DeleteProcThreadAttributeList(attr_list);
        free(attr_list);
        attr_list = NULL;
        attr_list_init = 0;
    }
    if (started && pi.hProcess) {
        if (job != NULL) (void)TerminateJobObject(job, 1u);
        (void)TerminateProcess(pi.hProcess, 1u);
        (void)WaitForSingleObject(pi.hProcess, INFINITE);
    }
    if (pi.hThread) CloseHandle(pi.hThread);
    if (pi.hProcess) CloseHandle(pi.hProcess);
    if (job) CloseHandle(job);
    if (own_in && child_in != INVALID_HANDLE_VALUE && child_in != GetStdHandle(STD_INPUT_HANDLE)) CloseHandle(child_in);
    if (own_out && child_out != INVALID_HANDLE_VALUE) CloseHandle(child_out);
    if (own_err && child_err != INVALID_HANDLE_VALUE && child_err != child_out) CloseHandle(child_err);
    if (par_in != INVALID_HANDLE_VALUE) CloseHandle(par_in);
    if (par_out != INVALID_HANDLE_VALUE) CloseHandle(par_out);
    if (par_err != INVALID_HANDLE_VALUE) CloseHandle(par_err);
    if (ch) child_destroy(ch);
    free(cmdline); free(app_w); free(envblk); envlist_free(&env); bsl_free(&args);
    free(prog_s); free(prog_w); free(cwd_w); free(out_path_w); free(err_path_w);
    return bos_fail64_win(fail_code ? fail_code : ERROR_INVALID_PARAMETER);
#undef WIN_NULL_HANDLE
}

int32_t ba_bos_child_try_wait(int64_t h, int32_t *out_code) {
    if (!out_code) return bos_seterr(11, EINVAL);
    *out_code = 0;
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int32_t rc;
    mlock_lock(&c->lock);
    if (c->exited) {
        *out_code = c->exit_code;
        rc = 1;
    } else {
        DWORD r = WaitForSingleObject(c->proc, 0);
        if (r == WAIT_TIMEOUT) {
            rc = 0;
        } else if (r == WAIT_OBJECT_0) {
            DWORD ec = 0;
            if (!GetExitCodeProcess(c->proc, &ec)) {
                rc = bos_fail_last();
            } else {
                c->exited = 1;
                c->exit_code = (int32_t)ec;
                *out_code = c->exit_code;
                rc = 1;
            }
        } else {
            rc = bos_fail_last();
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_wait(int64_t h, int32_t *out_code) {
    if (!out_code) return bos_seterr(11, EINVAL);
    *out_code = 0;
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int32_t rc;
    mlock_lock(&c->lock);
    if (c->exited) {
        *out_code = c->exit_code;
        rc = 1;
    } else {
        DWORD r = WaitForSingleObject(c->proc, INFINITE);
        if (r != WAIT_OBJECT_0) {
            rc = bos_fail_last();
        } else {
            DWORD ec = 0;
            if (!GetExitCodeProcess(c->proc, &ec)) {
                rc = bos_fail_last();
            } else {
                c->exited = 1;
                c->exit_code = (int32_t)ec;
                *out_code = c->exit_code;
                rc = 1;
            }
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_kill(int64_t h, int32_t kill_group) {
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    int32_t rc = 0;
    mlock_lock(&c->lock);
    if (!c->exited) {
        BOOL ok;
        if (kill_group && c->job != NULL && c->job != INVALID_HANDLE_VALUE) {
            ok = TerminateJobObject(c->job, 1u);
        } else {
            ok = TerminateProcess(c->proc, 1u);
        }
        if (!ok) {
            DWORD e = GetLastError();
            if (e != ERROR_ACCESS_DENIED) rc = bos_seterr(11, (int32_t)e);
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int64_t ba_bos_child_stdin_write(int64_t h, const uint8_t *data, size_t len) {
    if (!data && len > 0) return bos_fail64_win(ERROR_INVALID_PARAMETER);
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_fail64_win(ERROR_INVALID_HANDLE);
    bos_child *c = (bos_child *)o->ptr;
    int64_t rc = 0;
    mlock_lock(&c->lock);
    if (c->stdin_w == NULL || c->stdin_w == INVALID_HANDLE_VALUE) {
        rc = bos_fail64_win(ERROR_INVALID_HANDLE);
    } else if (len == 0u) {
        rc = 0;
    } else {
        size_t off = 0u;
        while (off < len) {
            DWORD want = (len - off) > 0xffffffffULL ? 0xffffffffu : (DWORD)(len - off);
            DWORD wrote = 0;
            if (!WriteFile(c->stdin_w, data + off, want, &wrote, NULL)) {
                rc = bos_fail64_last();
                break;
            }
            if (wrote == 0u) { rc = bos_fail64_win(ERROR_BROKEN_PIPE); break; }
            off += (size_t)wrote;
        }
        if (rc >= 0) rc = (int64_t)off;
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_stdin_close(int64_t h) {
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_seterr(11, EBADF);
    bos_child *c = (bos_child *)o->ptr;
    mlock_lock(&c->lock);
    if (c->stdin_w != NULL && c->stdin_w != INVALID_HANDLE_VALUE) {
        CloseHandle(c->stdin_w);
        c->stdin_w = INVALID_HANDLE_VALUE;
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return 0;
}

int64_t ba_bos_child_read_pipe(int64_t h, int32_t which, uint8_t *out, size_t out_len, int32_t timeout_ms) {
    if (!out && out_len > 0) return bos_fail64_win(ERROR_INVALID_PARAMETER);
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_fail64_win(ERROR_INVALID_HANDLE);
    bos_child *c = (bos_child *)o->ptr;
    int64_t rc;
    mlock_lock(&c->lock);
    HANDLE hp = INVALID_HANDLE_VALUE;
    if (which == 1) {
        hp = c->stdout_is_pipe ? c->stdout_r : INVALID_HANDLE_VALUE;
    } else if (which == 2) {
        if (c->stderr_same) hp = c->stdout_is_pipe ? c->stdout_r : INVALID_HANDLE_VALUE;
        else hp = c->stderr_is_pipe ? c->stderr_r : INVALID_HANDLE_VALUE;
    }
    if (hp == INVALID_HANDLE_VALUE) {
        rc = bos_fail64_win(ERROR_INVALID_PARAMETER);
    } else if (out_len == 0u) {
        rc = 0;
    } else if (timeout_ms < 0) {
        DWORD want = out_len > 0xffffffffULL ? 0xffffffffu : (DWORD)out_len;
        DWORD got = 0;
        if (!ReadFile(hp, out, want, &got, NULL)) {
            DWORD e = GetLastError();
            if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF) rc = 0;
            else rc = bos_fail64_win(e);
        } else {
            rc = (int64_t)got;
        }
    } else {
        uint64_t deadline = timeout_ms > 0 ? ba_bos_mono_ns() + (uint64_t)timeout_ms * 1000000ULL : 0u;
        for (;;) {
            DWORD avail = 0;
            if (!PeekNamedPipe(hp, NULL, 0, NULL, &avail, NULL)) {
                DWORD e = GetLastError();
                if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF) rc = 0;
                else rc = bos_fail64_win(e);
                break;
            }
            if (avail > 0u) {
                DWORD want = out_len > 0xffffffffULL ? 0xffffffffu : (DWORD)out_len;
                if (avail < want) want = avail;
                DWORD got = 0;
                if (!ReadFile(hp, out, want, &got, NULL)) {
                    DWORD e = GetLastError();
                    if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF) rc = 0;
                    else rc = bos_fail64_win(e);
                } else {
                    rc = (int64_t)got;
                }
                break;
            }
            if (timeout_ms == 0) {
                rc = bos_seterr(7, WSAEWOULDBLOCK);
                break;
            }
            if (ba_bos_mono_ns() >= deadline) {
                rc = bos_seterr(8, WSAETIMEDOUT);
                break;
            }
            Sleep(1);
        }
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

static int read_file_impl_win(int64_t h, int32_t which, uint64_t max_bytes, uint8_t **out_data, size_t *out_len) {
    *out_data = NULL;
    *out_len = 0u;
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return bos_fail_win(ERROR_INVALID_HANDLE);
    bos_child *c = (bos_child *)o->ptr;
    int rc = -1;
    mlock_lock(&c->lock);
    if (which != 1 && which != 2) {
        rc = bos_fail_win(ERROR_INVALID_PARAMETER);
    } else {
        if (which == 2 && c->stderr_same) which = 1;
        int mode;
        HANDLE hf = INVALID_HANDLE_VALUE;
        const wchar_t *path = NULL;
        if (which == 1) {
            mode = c->stdout_mode;
            hf = c->stdout_r;
            path = c->stdout_path;
        } else {
            mode = c->stderr_mode;
            hf = c->stderr_r;
            path = c->stderr_path;
        }
        int own_h = 0;
        if (mode == 2) {
            if (hf == NULL || hf == INVALID_HANDLE_VALUE) {
                rc = bos_fail_win(ERROR_INVALID_HANDLE);
                goto read_done;
            }
            LARGE_INTEGER z;
            z.QuadPart = 0;
            if (!SetFilePointerEx(hf, z, NULL, FILE_BEGIN)) {
                rc = bos_fail_last();
                goto read_done;
            }
        } else if (mode == 3 || mode == 4) {
            if (!path) {
                rc = bos_fail_win(ERROR_INVALID_PARAMETER);
                goto read_done;
            }
            hf = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            if (hf == INVALID_HANDLE_VALUE) {
                rc = bos_fail_last();
                goto read_done;
            }
            own_h = 1;
        } else {
            rc = bos_fail_win(ERROR_INVALID_PARAMETER);
            goto read_done;
        }
        size_t cap = 4096u;
        uint8_t *buf = (uint8_t *)malloc(cap);
        if (!buf) {
            rc = bos_fail_win(ERROR_NOT_ENOUGH_MEMORY);
            if (own_h) CloseHandle(hf);
            goto read_done;
        }
        size_t len = 0u;
        for (;;) {
            size_t want = 65536u;
            if (max_bytes != 0u) {
                if ((uint64_t)len >= max_bytes) break;
                uint64_t left = max_bytes - (uint64_t)len;
                if (left < (uint64_t)want) want = (size_t)left;
            }
            if (len + want > cap) {
                size_t nc = cap;
                while (nc < len + want) {
                    if (nc > SIZE_MAX / 2u) { nc = len + want; break; }
                    nc *= 2u;
                }
                uint8_t *nb = (uint8_t *)realloc(buf, nc);
                if (!nb) {
                    free(buf);
                    if (own_h) CloseHandle(hf);
                    rc = bos_fail_win(ERROR_NOT_ENOUGH_MEMORY);
                    goto read_done;
                }
                buf = nb; cap = nc;
            }
            DWORD got = 0;
            if (!ReadFile(hf, buf + len, (DWORD)want, &got, NULL)) {
                DWORD e = GetLastError();
                if (e == ERROR_HANDLE_EOF || e == ERROR_BROKEN_PIPE) break;
                free(buf);
                if (own_h) CloseHandle(hf);
                rc = bos_fail_win(e);
                goto read_done;
            }
            if (got == 0u) break;
            len += (size_t)got;
        }
        if (own_h) CloseHandle(hf);
        if (tls_set(buf, len) != 0) {
            free(buf);
            rc = -1;
        } else {
            free(buf);
            *out_data = NULL;
            *out_len = len;
            rc = 0;
        }
    }
read_done:
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_child_read_file_all(int64_t h, int32_t which) {
    uint8_t *data = NULL;
    size_t len = 0u;
    int rc = read_file_impl_win(h, which, 0u, &data, &len);
    (void)data; (void)len;
    return rc;
}

int32_t ba_bos_child_read_file_head(int64_t h, int32_t which, uint64_t max_bytes) {
    uint8_t *data = NULL;
    size_t len = 0u;
    int rc = read_file_impl_win(h, which, max_bytes, &data, &len);
    (void)data; (void)len;
    return rc;
}

void ba_bos_child_close(int64_t h, int32_t kill_if_running) {
    bos_obj *o = table_lookup(h, BOS_K_CHILD);
    if (!o) return;
    bos_child *c = (bos_child *)o->ptr;
    mlock_lock(&c->lock);
    if (!c->exited && kill_if_running) {
        if (c->job != NULL && c->job != INVALID_HANDLE_VALUE) (void)TerminateJobObject(c->job, 1u);
        else (void)TerminateProcess(c->proc, 1u);
        (void)WaitForSingleObject(c->proc, INFINITE);
        DWORD ec = 0;
        if (GetExitCodeProcess(c->proc, &ec)) {
            c->exited = 1;
            c->exit_code = (int32_t)ec;
        }
    }
    if (c->stdin_w != NULL && c->stdin_w != INVALID_HANDLE_VALUE) { CloseHandle(c->stdin_w); c->stdin_w = INVALID_HANDLE_VALUE; }
    if (c->stdout_r != NULL && c->stdout_r != INVALID_HANDLE_VALUE) { CloseHandle(c->stdout_r); c->stdout_r = INVALID_HANDLE_VALUE; }
    if (c->stderr_r != NULL && c->stderr_r != INVALID_HANDLE_VALUE && c->stderr_r != c->stdout_r) {
        CloseHandle(c->stderr_r);
    }
    c->stderr_r = INVALID_HANDLE_VALUE;
    if (c->proc != NULL && c->proc != INVALID_HANDLE_VALUE) { CloseHandle(c->proc); c->proc = INVALID_HANDLE_VALUE; }
    if (c->job != NULL && c->job != INVALID_HANDLE_VALUE) { CloseHandle(c->job); c->job = INVALID_HANDLE_VALUE; }
    mlock_unlock(&c->lock);
    table_remove(h, BOS_K_CHILD);
    obj_put(o);
}

#ifndef PROCESS_SUSPEND_RESUME
#define PROCESS_SUSPEND_RESUME 0x0800
#endif

typedef LONG (WINAPI *bos_nt_proc_fn)(HANDLE);

static int win_nt_proc_call(HANDLE proc, const wchar_t *name) {
    HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    if (!nt) return bos_seterr(11, ERROR_MOD_NOT_FOUND);
    bos_nt_proc_fn fn = NULL;
    FARPROC raw = GetProcAddress(nt, "NtSuspendProcess");
    if (wcscmp(name, L"NtResumeProcess") == 0) raw = GetProcAddress(nt, "NtResumeProcess");
    if (!raw) { bos_seterr(11, ERROR_PROC_NOT_FOUND); return -1; }
    memcpy(&fn, &raw, sizeof(fn));
    LONG st = fn(proc);
    if (st < 0) return bos_seterr(11, (int32_t)st);
    return 0;
}

int32_t ba_bos_signal_pid(uint32_t pid, int32_t sig_kind) {
    if (pid <= 1u) return bos_seterr(11, EINVAL);
    if (sig_kind < 0 || sig_kind > 4) return bos_seterr(11, EINVAL);
    DWORD target = (DWORD)pid;
    if (sig_kind == 0) {
        HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, target);
        if (!h) {
            DWORD e = GetLastError();
            if (e == ERROR_INVALID_PARAMETER) return 1;
            return bos_seterr(11, (int32_t)e);
        }
        DWORD ec = 0;
        int alive = (GetExitCodeProcess(h, &ec) && ec == STILL_ACTIVE) ? 1 : 0;
        CloseHandle(h);
        return alive ? 0 : 1;
    }
    if (sig_kind == 1 || sig_kind == 2) {
        HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, target);
        if (!h) {
            DWORD e = GetLastError();
            if (e == ERROR_INVALID_PARAMETER) return 1;
            return bos_seterr(11, (int32_t)e);
        }
        BOOL ok = TerminateProcess(h, 1u);
        DWORD e = ok ? 0u : GetLastError();
        CloseHandle(h);
        if (!ok) {
            if (e == ERROR_INVALID_PARAMETER) return 1;
            return bos_seterr(11, (int32_t)e);
        }
        return 0;
    }
    HANDLE h = OpenProcess(PROCESS_SUSPEND_RESUME | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, target);
    if (!h) {
        DWORD e = GetLastError();
        if (e == ERROR_INVALID_PARAMETER) return 1;
        return bos_seterr(11, (int32_t)e);
    }
    int rc = win_nt_proc_call(h, sig_kind == 3 ? L"NtSuspendProcess" : L"NtResumeProcess");
    CloseHandle(h);
    return rc;
}

static bos_obj *win_find_child_by_pid(uint32_t pid) {
    bos_obj *found = NULL;
    table_lock();
    for (size_t i = 0; i < g_slots_cap; i++) {
        bos_obj *o = g_slots[i].obj;
        if (o && o->kind == BOS_K_CHILD) {
            bos_child *c = (bos_child *)o->ptr;
            if ((uint32_t)c->pid == pid) {
                atomic_fetch_add_explicit(&o->refs, 1, memory_order_relaxed);
                found = o;
                break;
            }
        }
    }
    table_unlock();
    return found;
}

int32_t ba_bos_signal_pgrp(uint32_t pgid, int32_t sig_kind) {
    if (pgid <= 1u) return bos_seterr(11, EINVAL);
    if (sig_kind < 0 || sig_kind > 4) return bos_seterr(11, EINVAL);
    bos_obj *o = win_find_child_by_pid(pgid);
    if (!o) return ba_bos_signal_pid(pgid, sig_kind);
    bos_child *c = (bos_child *)o->ptr;
    int32_t rc = 0;
    mlock_lock(&c->lock);
    if (sig_kind == 1 || sig_kind == 2) {
        if (c->job != NULL && c->job != INVALID_HANDLE_VALUE) {
            if (!TerminateJobObject(c->job, 1u)) rc = bos_fail_last();
        } else if (!c->exited) {
            if (!TerminateProcess(c->proc, 1u)) rc = bos_fail_last();
        }
    } else if (sig_kind == 3 || sig_kind == 4) {
        if (!c->exited) rc = win_nt_proc_call(c->proc, sig_kind == 3 ? L"NtSuspendProcess" : L"NtResumeProcess");
    }
    mlock_unlock(&c->lock);
    obj_put(o);
    return rc;
}

int32_t ba_bos_proc_alive(uint32_t pid) {
    if (pid == 0u) return 0;
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) {
        DWORD e = GetLastError();
        if (e == ERROR_INVALID_PARAMETER) return 0;
        return bos_seterr(11, (int32_t)e);
    }
    DWORD ec = 0;
    int alive = (GetExitCodeProcess(h, &ec) && ec == STILL_ACTIVE) ? 1 : 0;
    CloseHandle(h);
    return alive;
}

#endif /* _WIN32 */

/* =========================================================================
 * 5. UDS / socketpair / stream handles / TCP connect
 * ========================================================================= */

typedef struct bos_stream {
    int is_socket;
#ifdef _WIN32
    uintptr_t s;
#else
    int fd;
#endif
} bos_stream;

static void stream_destroy(void *p) {
    bos_stream *s = (bos_stream *)p;
    if (!s) return;
#ifdef _WIN32
    if (s->s != 0) {
        if (s->is_socket) closesocket((SOCKET)s->s);
        else CloseHandle((HANDLE)s->s);
    }
#else
    if (s->fd >= 0) close(s->fd);
#endif
    free(s);
}

#ifdef _WIN32
static int64_t stream_add_win(SOCKET sk) {
    bos_stream *s = (bos_stream *)calloc(1, sizeof(bos_stream));
    if (!s) { bos_seterr(11, ERROR_NOT_ENOUGH_MEMORY); return -1; }
    (void)SetHandleInformation((HANDLE)sk, HANDLE_FLAG_INHERIT, 0);
    s->is_socket = 1;
    s->s = (uintptr_t)sk;
    int64_t id = table_add(BOS_K_STREAM, stream_destroy, s);
    if (id < 0) stream_destroy(s);
    return id;
}
#else
static void sock_no_sigpipe_posix(int fd) {
#if defined(__APPLE__)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#else
    (void)fd;
#endif
}
static int64_t stream_add_posix(int fd) {
    bos_stream *s = (bos_stream *)calloc(1, sizeof(bos_stream));
    if (!s) { close(fd); bos_fail64_posix(ENOMEM); return -1; }
    s->is_socket = 1;
    s->fd = fd;
    int64_t id = table_add(BOS_K_STREAM, stream_destroy, s);
    if (id < 0) stream_destroy(s);
    return id;
}
static void sock_set_nonblock_posix(int fd, int on) {
    int fl = fcntl(fd, F_GETFL);
    if (fl < 0) return;
    if (on) fl |= O_NONBLOCK;
    else fl &= ~O_NONBLOCK;
    (void)fcntl(fd, F_SETFL, fl);
}
#endif

int64_t ba_bos_uds_connect(const uint8_t *path, size_t path_len) {
    if (!path || path_len == 0u || memchr(path, 0, path_len) != NULL) {
        bos_seterr(11, EINVAL);
        return -1;
    }
#ifdef _WIN32
    if (bos_net_init() != 0) return -1;
    if (path_len > (size_t)INT32_MAX) { bos_seterr(11, EINVAL); return -1; }
    SOCKADDR_UN addr;
    memset(&addr, 0, sizeof(addr));
    if (path_len + 1u > sizeof(addr.sun_path)) { bos_seterr(11, ENAMETOOLONG); return -1; }
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = 0;
    SOCKET sk = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sk == INVALID_SOCKET) return bos_fail64_wsa();
    int slen = (int)(offsetof(SOCKADDR_UN, sun_path) + path_len + 1u);
    if (connect(sk, (SOCKADDR *)&addr, slen) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(sk);
        return bos_fail64_win(e);
    }
    return stream_add_win(sk);
#else
    if (path_len >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
        bos_seterr(11, ENAMETOOLONG);
        return -1;
    }
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return bos_fail64_posix(errno);
    (void)set_cloexec_fd(fd);
    sock_no_sigpipe_posix(fd);
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    memcpy(sun.sun_path, path, path_len);
    sun.sun_path[path_len] = 0;
    socklen_t sl = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_len + 1u);
    if (connect(fd, (struct sockaddr *)&sun, sl) != 0) {
        int e = errno;
        close(fd);
        return bos_fail64_posix(e);
    }
    return stream_add_posix(fd);
#endif
}

int32_t ba_bos_uds_pair(int64_t *out_a, int64_t *out_b) {
    if (!out_a || !out_b) return bos_seterr(11, EINVAL);
    *out_a = -1;
    *out_b = -1;
#ifdef _WIN32
    if (bos_net_init() != 0) return -1;
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) return bos_fail_wsa();
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    if (bind(ls, (SOCKADDR *)&sa, (int)sizeof(sa)) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(ls);
        return bos_seterr(11, (int32_t)e);
    }
    if (listen(ls, 1) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(ls);
        return bos_seterr(11, (int32_t)e);
    }
    struct sockaddr_in bound;
    int blen = (int)sizeof(bound);
    memset(&bound, 0, sizeof(bound));
    if (getsockname(ls, (SOCKADDR *)&bound, &blen) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(ls);
        return bos_seterr(11, (int32_t)e);
    }
    SOCKET c = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (c == INVALID_SOCKET) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(ls);
        return bos_seterr(11, (int32_t)e);
    }
    if (connect(c, (SOCKADDR *)&bound, blen) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(c);
        closesocket(ls);
        return bos_seterr(11, (int32_t)e);
    }
    SOCKET a = accept(ls, NULL, NULL);
    if (a == INVALID_SOCKET) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(c);
        closesocket(ls);
        return bos_seterr(11, (int32_t)e);
    }
    closesocket(ls);
    int one = 1;
    (void)setsockopt(a, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, (int)sizeof(one));
    (void)setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, (int)sizeof(one));
    int64_t ida = stream_add_win(a);
    if (ida < 0) { closesocket(c); return -1; }
    int64_t idb = stream_add_win(c);
    if (idb < 0) { table_remove(ida, BOS_K_STREAM); return -1; }
    *out_a = ida;
    *out_b = idb;
    return 0;
#else
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return bos_fail_posix(errno);
    (void)set_cloexec_fd(fds[0]);
    (void)set_cloexec_fd(fds[1]);
    sock_no_sigpipe_posix(fds[0]);
    sock_no_sigpipe_posix(fds[1]);
    int64_t ida = stream_add_posix(fds[0]);
    if (ida < 0) { int e = errno; close(fds[1]); return bos_fail_posix(e); }
    int64_t idb = stream_add_posix(fds[1]);
    if (idb < 0) {
        int e = errno;
        table_remove(ida, BOS_K_STREAM);
        return bos_fail_posix(e);
    }
    *out_a = ida;
    *out_b = idb;
    return 0;
#endif
}

int32_t ba_bos_uds_set_timeouts(int64_t fd, uint64_t read_ms, uint64_t write_ms) {
    bos_obj *o = table_lookup(fd, BOS_K_STREAM);
    if (!o) return bos_seterr(11, EBADF);
    bos_stream *s = (bos_stream *)o->ptr;
    int32_t rc = 0;
#ifdef _WIN32
    if (!s->is_socket) {
        rc = bos_seterr(11, ENOTSOCK);
    } else {
        DWORD rms = read_ms > 0xffffffffULL ? 0xffffffffu : (DWORD)read_ms;
        DWORD wms = write_ms > 0xffffffffULL ? 0xffffffffu : (DWORD)write_ms;
        if (setsockopt((SOCKET)s->s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rms, (int)sizeof(rms)) != 0) {
            rc = bos_fail_wsa();
        } else if (setsockopt((SOCKET)s->s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&wms, (int)sizeof(wms)) != 0) {
            rc = bos_fail_wsa();
        }
    }
#else
    if (!s->is_socket) {
        rc = bos_seterr(11, ENOTSOCK);
    } else {
        struct timeval rtv, wtv;
        rtv.tv_sec = (time_t)(read_ms / 1000ULL);
        rtv.tv_usec = (suseconds_t)((read_ms % 1000ULL) * 1000ULL);
        wtv.tv_sec = (time_t)(write_ms / 1000ULL);
        wtv.tv_usec = (suseconds_t)((write_ms % 1000ULL) * 1000ULL);
        if (setsockopt(s->fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rtv, (socklen_t)sizeof(rtv)) != 0) {
            rc = bos_fail_posix(errno);
        } else if (setsockopt(s->fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&wtv, (socklen_t)sizeof(wtv)) != 0) {
            rc = bos_fail_posix(errno);
        }
    }
#endif
    obj_put(o);
    return rc;
}

int64_t ba_bos_fd_read(int64_t fd, uint8_t *out, size_t out_len) {
#ifdef _WIN32
    if (!out && out_len > 0) return bos_fail64_win(ERROR_INVALID_PARAMETER);
    bos_obj *o = table_lookup(fd, BOS_K_STREAM);
    if (!o) return bos_fail64_win(ERROR_INVALID_HANDLE);
#else
    if (!out && out_len > 0) return bos_fail64_posix(EINVAL);
    bos_obj *o = table_lookup(fd, BOS_K_STREAM);
    if (!o) return bos_fail64_posix(EBADF);
#endif
    bos_stream *s = (bos_stream *)o->ptr;
    int64_t rc;
    if (out_len == 0u) {
        rc = 0;
    } else {
#ifdef _WIN32
        if (s->is_socket) {
            int want = out_len > 0x7fffffffu ? 0x7fffffff : (int)out_len;
            int n = recv((SOCKET)s->s, (char *)out, want, 0);
            if (n < 0) rc = bos_fail64_wsa();
            else rc = (int64_t)n;
        } else {
            DWORD got = 0;
            DWORD want = out_len > 0xffffffffULL ? 0xffffffffu : (DWORD)out_len;
            if (!ReadFile((HANDLE)s->s, out, want, &got, NULL)) {
                DWORD e = GetLastError();
                if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF) rc = 0;
                else rc = bos_fail64_win(e);
            } else {
                rc = (int64_t)got;
            }
        }
#else
        ssize_t n;
        do { n = recv(s->fd, out, out_len, 0); } while (n < 0 && errno == EINTR);
        if (n < 0) rc = bos_fail64_posix(errno);
        else rc = (int64_t)n;
#endif
    }
    obj_put(o);
    return rc;
}

int32_t ba_bos_fd_write_all(int64_t fd, const uint8_t *data, size_t len) {
    if (!data && len > 0) return bos_seterr(11, EINVAL);
    bos_obj *o = table_lookup(fd, BOS_K_STREAM);
    if (!o) return bos_seterr(11, EBADF);
    bos_stream *s = (bos_stream *)o->ptr;
    int32_t rc = 0;
#ifdef _WIN32
    size_t off = 0u;
    while (off < len) {
        if (s->is_socket) {
            int want = (len - off) > 0x7fffffffu ? 0x7fffffff : (int)(len - off);
            int n = send((SOCKET)s->s, (const char *)(data + off), want, 0);
            if (n == SOCKET_ERROR) { rc = bos_fail_wsa(); break; }
            if (n == 0) { rc = bos_seterr(5, WSAECONNRESET); break; }
            off += (size_t)n;
        } else {
            DWORD want = (len - off) > 0xffffffffULL ? 0xffffffffu : (DWORD)(len - off);
            DWORD wrote = 0;
            if (!WriteFile((HANDLE)s->s, data + off, want, &wrote, NULL)) {
                rc = bos_fail_last();
                break;
            }
            if (wrote == 0u) { rc = bos_seterr(5, ERROR_BROKEN_PIPE); break; }
            off += (size_t)wrote;
        }
    }
#else
    size_t off = 0u;
    while (off < len) {
#ifdef MSG_NOSIGNAL
        int flags = MSG_NOSIGNAL;
#else
        int flags = 0;
#endif
        ssize_t n = send(s->fd, data + off, len - off, flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            rc = bos_fail_posix(errno);
            break;
        }
        if (n == 0) { rc = bos_seterr(5, EPIPE); break; }
        off += (size_t)n;
    }
#endif
    obj_put(o);
    return rc;
}

int32_t ba_bos_fd_shutdown(int64_t fd) {
    bos_obj *o = table_lookup(fd, BOS_K_STREAM);
    if (!o) return bos_seterr(11, EBADF);
    bos_stream *s = (bos_stream *)o->ptr;
    int32_t rc = 0;
#ifdef _WIN32
    if (!s->is_socket) {
        rc = bos_seterr(11, ENOTSOCK);
    } else if (shutdown((SOCKET)s->s, SD_BOTH) == SOCKET_ERROR) {
        int e = WSAGetLastError();
        if (e == WSAENOTCONN) rc = 0;
        else rc = bos_seterr(11, (int32_t)e);
    }
#else
    if (!s->is_socket) {
        rc = bos_seterr(11, ENOTSOCK);
    } else if (shutdown(s->fd, SHUT_RDWR) != 0) {
        rc = bos_fail_posix(errno);
    }
#endif
    obj_put(o);
    return rc;
}

void ba_bos_fd_close(int64_t fd) {
    table_remove(fd, BOS_K_STREAM);
}

int64_t ba_bos_tcp_connect(const uint8_t *ip, size_t ip_len, uint16_t port, uint64_t timeout_ms) {
    if (!ip || ip_len == 0u || memchr(ip, 0, ip_len) != NULL || ip_len >= 64u) {
        bos_seterr(11, EINVAL);
        return -1;
    }
    char ipstr[64];
    memcpy(ipstr, ip, ip_len);
    ipstr[ip_len] = 0;
#ifdef _WIN32
    if (bos_net_init() != 0) return -1;
    struct in_addr v4;
    struct in6_addr v6;
    int family = AF_INET;
    unsigned char addrbytes[16];
    if (InetPtonA(AF_INET, ipstr, &v4) == 1) {
        family = AF_INET;
        memcpy(addrbytes, &v4, 4u);
    } else if (InetPtonA(AF_INET6, ipstr, &v6) == 1) {
        family = AF_INET6;
        memcpy(addrbytes, &v6, 16u);
    } else {
        bos_seterr(11, EINVAL);
        return -1;
    }
    SOCKET sk = socket(family, SOCK_STREAM, IPPROTO_TCP);
    if (sk == INVALID_SOCKET) return bos_fail64_wsa();
    struct sockaddr_in sa4;
    struct sockaddr_in6 sa6;
    struct sockaddr *sap;
    int salen;
    if (family == AF_INET) {
        memset(&sa4, 0, sizeof(sa4));
        sa4.sin_family = AF_INET;
        sa4.sin_port = htons(port);
        memcpy(&sa4.sin_addr, addrbytes, 4u);
        sap = (struct sockaddr *)&sa4;
        salen = (int)sizeof(sa4);
    } else {
        memset(&sa6, 0, sizeof(sa6));
        sa6.sin6_family = AF_INET6;
        sa6.sin6_port = htons(port);
        memcpy(&sa6.sin6_addr, addrbytes, 16u);
        sap = (struct sockaddr *)&sa6;
        salen = (int)sizeof(sa6);
    }
    int rc_connect;
    if (timeout_ms > 0u) {
        u_long nb = 1;
        (void)ioctlsocket(sk, FIONBIO, &nb);
        rc_connect = connect(sk, sap, salen);
        if (rc_connect == SOCKET_ERROR) {
            int we = WSAGetLastError();
            if (we != WSAEWOULDBLOCK && we != WSAEINPROGRESS) {
                closesocket(sk);
                return bos_fail64_wsa();
            }
            uint64_t deadline = ba_bos_mono_ns() + timeout_ms * 1000000ULL;
            for (;;) {
                uint64_t now = ba_bos_mono_ns();
                if (now >= deadline) {
                    closesocket(sk);
                    return bos_fail64_win(WSAETIMEDOUT);
                }
                uint64_t left_ms = (deadline - now) / 1000000ULL;
                if (left_ms == 0u) left_ms = 1u;
                struct timeval tv;
                tv.tv_sec = (long)(left_ms / 1000ULL);
                tv.tv_usec = (long)((left_ms % 1000ULL) * 1000ULL);
                fd_set wr, ex;
                FD_ZERO(&wr);
                FD_ZERO(&ex);
                FD_SET(sk, &wr);
                FD_SET(sk, &ex);
                int sr = select(0, NULL, &wr, &ex, &tv);
                if (sr < 0) {
                    closesocket(sk);
                    return bos_fail64_wsa();
                }
                if (sr == 0) continue;
                int soerr = 0;
                int sl = (int)sizeof(soerr);
                if (getsockopt(sk, SOL_SOCKET, SO_ERROR, (char *)&soerr, &sl) != 0) {
                    closesocket(sk);
                    return bos_fail64_wsa();
                }
                if (soerr != 0) {
                    closesocket(sk);
                    return bos_fail64_win((DWORD)soerr);
                }
                break;
            }
        }
        nb = 0;
        (void)ioctlsocket(sk, FIONBIO, &nb);
    } else {
        if (connect(sk, sap, salen) == SOCKET_ERROR) {
            DWORD e = (DWORD)WSAGetLastError();
            closesocket(sk);
            return bos_fail64_win(e);
        }
    }
    int one = 1;
    (void)setsockopt(sk, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, (int)sizeof(one));
    return stream_add_win(sk);
#else
    struct sockaddr_in sa4;
    struct sockaddr_in6 sa6;
    struct sockaddr *sap;
    socklen_t salen;
    int family;
    memset(&sa4, 0, sizeof(sa4));
    memset(&sa6, 0, sizeof(sa6));
    if (inet_pton(AF_INET, ipstr, &sa4.sin_addr) == 1) {
        sa4.sin_family = AF_INET;
        sa4.sin_port = htons(port);
        sap = (struct sockaddr *)&sa4;
        salen = (socklen_t)sizeof(sa4);
        family = AF_INET;
    } else if (inet_pton(AF_INET6, ipstr, &sa6.sin6_addr) == 1) {
        sa6.sin6_family = AF_INET6;
        sa6.sin6_port = htons(port);
        sap = (struct sockaddr *)&sa6;
        salen = (socklen_t)sizeof(sa6);
        family = AF_INET6;
    } else {
        bos_seterr(11, EINVAL);
        return -1;
    }
    int fd = socket(family, SOCK_STREAM, 0);
    if (fd < 0) return bos_fail64_posix(errno);
    (void)set_cloexec_fd(fd);
    sock_no_sigpipe_posix(fd);
    int rc_connect;
    if (timeout_ms > 0u) {
        sock_set_nonblock_posix(fd, 1);
        rc_connect = connect(fd, sap, salen);
        if (rc_connect != 0 && errno != EINPROGRESS) {
            int e = errno;
            close(fd);
            return bos_fail64_posix(e);
        }
        if (rc_connect != 0) {
            uint64_t deadline = ba_bos_mono_ns() + timeout_ms * 1000000ULL;
            for (;;) {
                uint64_t now = ba_bos_mono_ns();
                if (now >= deadline) {
                    close(fd);
                    return bos_fail64_posix(ETIMEDOUT);
                }
                uint64_t left_ms = (deadline - now) / 1000000ULL;
                if (left_ms == 0u) left_ms = 1u;
                int wait_ms = left_ms > 0x7fffffffULL ? 0x7fffffff : (int)left_ms;
                struct pollfd pfd;
                pfd.fd = fd;
                pfd.events = POLLOUT;
                pfd.revents = 0;
                int pr = poll(&pfd, 1, wait_ms);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    int e = errno;
                    close(fd);
                    return bos_fail64_posix(e);
                }
                if (pr == 0) continue;
                int soerr = 0;
                socklen_t sl = (socklen_t)sizeof(soerr);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0) {
                    int e = errno;
                    close(fd);
                    return bos_fail64_posix(e);
                }
                if (soerr != 0) {
                    close(fd);
                    return bos_fail64_posix(soerr);
                }
                break;
            }
        }
        sock_set_nonblock_posix(fd, 0);
    } else {
        for (;;) {
            if (connect(fd, sap, salen) == 0) break;
            if (errno == EINTR) continue;
            int e = errno;
            close(fd);
            return bos_fail64_posix(e);
        }
    }
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, (socklen_t)sizeof(one));
    return stream_add_posix(fd);
#endif
}

/* =========================================================================
 * 6. Loopback HTTP server
 * ========================================================================= */

#ifdef _WIN32
typedef SOCKET bos_sock_t;
#define BOS_BAD_SOCK INVALID_SOCKET
#else
typedef int bos_sock_t;
#define BOS_BAD_SOCK (-1)
#endif

static void hsock_close(bos_sock_t s) {
#ifdef _WIN32
    if (s != INVALID_SOCKET) closesocket(s);
#else
    if (s >= 0) close(s);
#endif
}

#ifndef _WIN32
static void hsock_no_sigpipe(bos_sock_t s) {
#if defined(__APPLE__)
    int one = 1;
    (void)setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#else
    (void)s;
#endif
}
#endif

static int hsock_set_blocking(bos_sock_t s) {
#ifdef _WIN32
    u_long nb = 0;
    return ioctlsocket(s, FIONBIO, &nb) == 0 ? 0 : -1;
#else
    sock_set_nonblock_posix(s, 0);
    return 0;
#endif
}

static int hsock_set_read_timeout(bos_sock_t s, int ms) {
#ifdef _WIN32
    DWORD d = (DWORD)ms;
    return setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&d, (int)sizeof(d)) == 0 ? 0 : -1;
#else
    struct timeval tv;
    tv.tv_sec = (time_t)(ms / 1000);
    tv.tv_usec = (suseconds_t)((ms % 1000) * 1000);
    return setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, (socklen_t)sizeof(tv)) == 0 ? 0 : -1;
#endif
}

static int hsock_set_write_timeout(bos_sock_t s, int ms) {
#ifdef _WIN32
    DWORD d = (DWORD)ms;
    return setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&d, (int)sizeof(d)) == 0 ? 0 : -1;
#else
    struct timeval tv;
    tv.tv_sec = (time_t)(ms / 1000);
    tv.tv_usec = (suseconds_t)((ms % 1000) * 1000);
    return setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tv, (socklen_t)sizeof(tv)) == 0 ? 0 : -1;
#endif
}

static int64_t hsock_recv(bos_sock_t s, uint8_t *buf, size_t cap) {
#ifdef _WIN32
    int want = cap > 0x7fffffffu ? 0x7fffffff : (int)cap;
    int n = recv(s, (char *)buf, want, 0);
    if (n < 0) return -1;
    return (int64_t)n;
#else
    ssize_t n = recv(s, buf, cap, 0);
    if (n < 0) return -1;
    return (int64_t)n;
#endif
}

static int hsock_send_all(bos_sock_t s, const uint8_t *data, size_t len, const _Atomic int *stop) {
    size_t off = 0u;
    while (off < len) {
        if (stop && atomic_load_explicit(stop, memory_order_seq_cst)) return -1;
#ifdef _WIN32
        int want = (len - off) > 0x7fffffffu ? 0x7fffffff : (int)(len - off);
        int n = send(s, (const char *)(data + off), want, 0);
        if (n == SOCKET_ERROR) return -1;
        if (n == 0) return -1;
        off += (size_t)n;
#else
#ifdef MSG_NOSIGNAL
        int flags = MSG_NOSIGNAL;
#else
        int flags = 0;
#endif
        ssize_t n = send(s, data + off, len - off, flags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        off += (size_t)n;
#endif
    }
    return 0;
}

static int hsock_bind_loopback(bos_sock_t *out_sock, uint16_t *out_port) {
    *out_sock = BOS_BAD_SOCK;
    *out_port = 0;
#ifdef _WIN32
    if (bos_net_init() != 0) return -1;
    SOCKET sk = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sk == INVALID_SOCKET) return bos_fail_wsa();
    (void)SetHandleInformation((HANDLE)sk, HANDLE_FLAG_INHERIT, 0);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    if (bind(sk, (SOCKADDR *)&sa, (int)sizeof(sa)) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(sk);
        return bos_seterr(11, (int32_t)e);
    }
    if (listen(sk, 16) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(sk);
        return bos_seterr(11, (int32_t)e);
    }
    struct sockaddr_in bound;
    int blen = (int)sizeof(bound);
    memset(&bound, 0, sizeof(bound));
    if (getsockname(sk, (SOCKADDR *)&bound, &blen) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(sk);
        return bos_seterr(11, (int32_t)e);
    }
    u_long nb = 1;
    if (ioctlsocket(sk, FIONBIO, &nb) != 0) {
        DWORD e = (DWORD)WSAGetLastError();
        closesocket(sk);
        return bos_seterr(11, (int32_t)e);
    }
    *out_sock = sk;
    *out_port = (uint16_t)ntohs(bound.sin_port);
    return 0;
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return bos_fail_posix(errno);
    (void)set_cloexec_fd(fd);
    hsock_no_sigpipe(fd);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    if (bind(fd, (struct sockaddr *)&sa, (socklen_t)sizeof(sa)) != 0) {
        int e = errno;
        close(fd);
        return bos_fail_posix(e);
    }
    if (listen(fd, 16) != 0) {
        int e = errno;
        close(fd);
        return bos_fail_posix(e);
    }
    struct sockaddr_in bound;
    socklen_t blen = (socklen_t)sizeof(bound);
    memset(&bound, 0, sizeof(bound));
    if (getsockname(fd, (struct sockaddr *)&bound, &blen) != 0) {
        int e = errno;
        close(fd);
        return bos_fail_posix(e);
    }
    sock_set_nonblock_posix(fd, 1);
    *out_sock = fd;
    *out_port = (uint16_t)ntohs(bound.sin_port);
    return 0;
#endif
}

static int hsock_accept_nb(bos_sock_t l, bos_sock_t *out) {
    *out = BOS_BAD_SOCK;
#ifdef _WIN32
    SOCKET c = accept(l, NULL, NULL);
    if (c == INVALID_SOCKET) {
        int e = WSAGetLastError();
        if (e == WSAEWOULDBLOCK || e == WSAEINTR) return 0;
        return -1;
    }
    (void)SetHandleInformation((HANDLE)c, HANDLE_FLAG_INHERIT, 0);
    *out = c;
    return 1;
#else
    int fd;
    do { fd = accept(l, NULL, NULL); } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        return -1;
    }
    (void)set_cloexec_fd(fd);
    hsock_no_sigpipe(fd);
    *out = fd;
    return 1;
#endif
}

static void hsock_self_connect(uint16_t port) {
#ifdef _WIN32
    if (bos_net_init() != 0) return;
    SOCKET sk = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sk == INVALID_SOCKET) return;
    (void)SetHandleInformation((HANDLE)sk, HANDLE_FLAG_INHERIT, 0);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = htons(port);
    (void)connect(sk, (SOCKADDR *)&sa, (int)sizeof(sa));
    closesocket(sk);
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return;
    (void)set_cloexec_fd(fd);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = htons(port);
    (void)connect(fd, (struct sockaddr *)&sa, (socklen_t)sizeof(sa));
    close(fd);
#endif
}

typedef struct bos_http_srv {
    bos_mlock lock;
    _Atomic int stop;
    _Atomic uint64_t gets;
    bos_sock_t listen_sock;
    bos_sock_t active_fd;
    int has_active;
    int stopping;
    uint16_t port;
    uint8_t *route;
    size_t route_len;
    uint8_t *body;
    size_t body_len;
    uint8_t *gets_file;
    size_t gets_file_len;
#ifdef _WIN32
    HANDLE thread;
#else
    pthread_t thread;
#endif
    int started;
    int joined;
    int sock_closed;
} bos_http_srv;

static int req_has_end(const uint8_t *req, size_t len, size_t *scanned) {
    size_t i = *scanned;
    if (len < 4u) return 0;
    while (i + 3u < len) {
        if (req[i] == '\r' && req[i + 1u] == '\n' && req[i + 2u] == '\r' && req[i + 3u] == '\n') {
            return 1;
        }
        i += 1u;
    }
    *scanned = len >= 3u ? len - 3u : 0u;
    return 0;
}

static void http_handle_conn(bos_http_srv *s, bos_sock_t conn) {
    (void)hsock_set_blocking(conn);
    (void)hsock_set_read_timeout(conn, 5000);
    (void)hsock_set_write_timeout(conn, 5000);
    size_t cap = 1024u;
    size_t len = 0u;
    size_t scanned = 0u;
    uint8_t *req = (uint8_t *)malloc(cap);
    if (!req) return;
    for (;;) {
        if (atomic_load_explicit(&s->stop, memory_order_seq_cst)) break;
        if (len == cap) {
            if (cap > SIZE_MAX / 2u) break;
            size_t nc = cap * 2u;
            uint8_t *nr = (uint8_t *)realloc(req, nc);
            if (!nr) break;
            req = nr; cap = nc;
        }
        int64_t n = hsock_recv(conn, req + len, cap - len);
        if (n <= 0) break;
        len += (size_t)n;
        if (req_has_end(req, len, &scanned)) break;
    }
    size_t line_end = 0u;
    while (line_end < len && req[line_end] != '\n') line_end += 1u;
    size_t le = line_end;
    if (le > 0u && req[le - 1u] == '\r') le -= 1u;
    size_t p = 0u;
    while (p < le && (req[p] == ' ' || req[p] == '\t' || req[p] == '\r')) p += 1u;
    size_t ms = p;
    while (p < le && req[p] != ' ' && req[p] != '\t' && req[p] != '\r') p += 1u;
    size_t method_len = p - ms;
    while (p < le && (req[p] == ' ' || req[p] == '\t' || req[p] == '\r')) p += 1u;
    size_t ps = p;
    while (p < le && req[p] != ' ' && req[p] != '\t' && req[p] != '\r') p += 1u;
    size_t path_len = p - ps;
    for (size_t i = 0u; i < path_len; i++) {
        if (req[ps + i] == '?') { path_len = i; break; }
    }
    int is_get = method_len == 3u && memcmp(req + ms, "GET", 3u) == 0;
    int is_head = method_len == 4u && memcmp(req + ms, "HEAD", 4u) == 0;
    int match = path_len == s->route_len &&
                (path_len == 0u || memcmp(req + ps, s->route, path_len) == 0);
    if (match && (is_get || is_head)) {
        if (is_get) {
            uint64_t count = atomic_fetch_add_explicit(&s->gets, 1u, memory_order_seq_cst) + 1u;
            if (s->gets_file_len > 0u) {
                char num[64];
                int nl = snprintf(num, sizeof(num), "%llu\n", (unsigned long long)count);
                if (nl > 0) {
                    (void)write_file_bytes(s->gets_file, s->gets_file_len,
                                           (const uint8_t *)num, (size_t)nl, 0666u, 0);
                }
            }
        }
        char hdr[256];
        int hl = snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 200 OK\r\nContent-Length: %llu\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n",
                          (unsigned long long)s->body_len);
        if (hl > 0) (void)hsock_send_all(conn, (const uint8_t *)hdr, (size_t)hl, &s->stop);
        if (is_get && s->body_len > 0u) (void)hsock_send_all(conn, s->body, s->body_len, &s->stop);
    } else {
        static const char nf404[] =
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        (void)hsock_send_all(conn, (const uint8_t *)nf404, sizeof(nf404) - 1u, &s->stop);
    }
    free(req);
}

static void http_begin_stop(bos_http_srv *s) {
    atomic_store_explicit(&s->stop, 1, memory_order_seq_cst);
    mlock_lock(&s->lock);
    if (s->has_active) {
#ifdef _WIN32
        (void)shutdown(s->active_fd, SD_BOTH);
#else
        (void)shutdown(s->active_fd, SHUT_RDWR);
#endif
        s->has_active = 0;
        s->active_fd = BOS_BAD_SOCK;
    }
    mlock_unlock(&s->lock);
}

static void http_join_close(bos_http_srv *s) {
    hsock_self_connect(s->port);
    if (s->started) {
#ifdef _WIN32
        if (s->thread) {
            WaitForSingleObject(s->thread, INFINITE);
            CloseHandle(s->thread);
            s->thread = NULL;
        }
#else
        (void)pthread_join(s->thread, NULL);
#endif
        s->joined = 1;
    }
    if (!s->sock_closed && s->listen_sock != BOS_BAD_SOCK) {
        hsock_close(s->listen_sock);
        s->listen_sock = BOS_BAD_SOCK;
        s->sock_closed = 1;
    }
}

#ifdef _WIN32
static DWORD WINAPI http_thread_proc(LPVOID arg) {
#else
static void *http_thread_proc(void *arg) {
#endif
    bos_http_srv *s = (bos_http_srv *)arg;
    for (;;) {
        if (atomic_load_explicit(&s->stop, memory_order_seq_cst)) break;
        bos_sock_t conn = BOS_BAD_SOCK;
        int ar = hsock_accept_nb(s->listen_sock, &conn);
        if (ar > 0) {
            mlock_lock(&s->lock);
            int stopping = atomic_load_explicit(&s->stop, memory_order_seq_cst);
            if (!stopping) {
                s->active_fd = conn;
                s->has_active = 1;
            }
            mlock_unlock(&s->lock);
            if (stopping) {
                hsock_close(conn);
                break;
            }
            http_handle_conn(s, conn);
            mlock_lock(&s->lock);
            if (s->has_active && s->active_fd == conn) {
                s->has_active = 0;
                s->active_fd = BOS_BAD_SOCK;
            }
            mlock_unlock(&s->lock);
            hsock_close(conn);
            continue;
        }
        if (ar < 0) break;
        ba_bos_sleep_us(5000u);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static void http_destroy(void *p) {
    bos_http_srv *s = (bos_http_srv *)p;
    if (!s) return;
    if (s->started && !s->joined) {
        http_begin_stop(s);
        http_join_close(s);
    }
    if (!s->sock_closed && s->listen_sock != BOS_BAD_SOCK) {
        hsock_close(s->listen_sock);
        s->sock_closed = 1;
    }
    free(s->route);
    free(s->body);
    free(s->gets_file);
    mlock_destroy(&s->lock);
    free(s);
}

int64_t ba_bos_http_srv_start(const uint8_t *route, size_t route_len,
                              const uint8_t *body, size_t body_len,
                              const uint8_t *gets_file, size_t gets_file_len,
                              uint16_t *out_port) {
    if (!out_port) { bos_seterr(11, EINVAL); return -1; }
    *out_port = 0u;
    if (!route && route_len > 0) { bos_seterr(11, EINVAL); return -1; }
    if (!body && body_len > 0) { bos_seterr(11, EINVAL); return -1; }
    if (!gets_file && gets_file_len > 0) { bos_seterr(11, EINVAL); return -1; }
    if (gets_file_len > 0 && memchr(gets_file, 0, gets_file_len) != NULL) {
        bos_seterr(11, EINVAL);
        return -1;
    }
    bos_sock_t ls = BOS_BAD_SOCK;
    uint16_t port = 0;
    if (hsock_bind_loopback(&ls, &port) != 0) return -1;
    if (gets_file_len > 0u) {
        (void)write_file_bytes(gets_file, gets_file_len, (const uint8_t *)"0\n", 2u, 0666u, 0);
    }
    bos_http_srv *s = (bos_http_srv *)calloc(1, sizeof(bos_http_srv));
    if (!s) {
        hsock_close(ls);
        bos_seterr(11, ENOMEM);
        return -1;
    }
    mlock_init(&s->lock);
    atomic_init(&s->stop, 0);
    atomic_init(&s->gets, 0u);
    s->listen_sock = ls;
    s->active_fd = BOS_BAD_SOCK;
    s->port = port;
    if (route_len > 0u) {
        s->route = (uint8_t *)malloc(route_len);
        if (!s->route) goto start_fail;
        memcpy(s->route, route, route_len);
        s->route_len = route_len;
    }
    if (body_len > 0u) {
        s->body = (uint8_t *)malloc(body_len);
        if (!s->body) goto start_fail;
        memcpy(s->body, body, body_len);
        s->body_len = body_len;
    }
    if (gets_file_len > 0u) {
        s->gets_file = (uint8_t *)malloc(gets_file_len);
        if (!s->gets_file) goto start_fail;
        memcpy(s->gets_file, gets_file, gets_file_len);
        s->gets_file_len = gets_file_len;
    }
#ifdef _WIN32
    s->thread = CreateThread(NULL, 0, http_thread_proc, s, 0, NULL);
    if (!s->thread) {
        s->thread = NULL;
        goto start_fail;
    }
#else
    if (pthread_create(&s->thread, NULL, http_thread_proc, s) != 0) goto start_fail;
#endif
    s->started = 1;
    int64_t id = table_add(BOS_K_HTTP, http_destroy, s);
    if (id < 0) {
        s->started = 1;
        http_destroy(s);
        return -1;
    }
    *out_port = port;
    return id;

start_fail:
    if (s->listen_sock != BOS_BAD_SOCK) hsock_close(s->listen_sock);
    s->sock_closed = 1;
    free(s->route);
    free(s->body);
    free(s->gets_file);
    mlock_destroy(&s->lock);
    free(s);
    (void)bos_seterr(11, ENOMEM);
    return -1;
}

uint64_t ba_bos_http_srv_gets(int64_t h) {
    bos_obj *o = table_lookup(h, BOS_K_HTTP);
    if (!o) return 0u;
    bos_http_srv *s = (bos_http_srv *)o->ptr;
    uint64_t v = atomic_load_explicit(&s->gets, memory_order_seq_cst);
    obj_put(o);
    return v;
}

void ba_bos_http_srv_stop(int64_t h) {
    bos_obj *o = table_lookup(h, BOS_K_HTTP);
    if (!o) return;
    bos_http_srv *s = (bos_http_srv *)o->ptr;
    int do_stop = 0;
    mlock_lock(&s->lock);
    if (!s->joined && !s->stopping) {
        s->stopping = 1;
        do_stop = 1;
    }
    mlock_unlock(&s->lock);
    if (do_stop) {
        http_begin_stop(s);
        http_join_close(s);
    }
    table_remove(h, BOS_K_HTTP);
    obj_put(o);
}
