/* SPDX-License-Identifier: MIT */
/*
 * Portable C11 OS shim for pure-Blood ba_chaos (ChaosOs, symbols ba_chos_*).
 * Linux, macOS and Windows. Thread-safe; no business logic beyond the
 * low-level process, socket, UDP proxy and loopback HTTP primitives.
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
#if defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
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
#include <psapi.h>
#include <tlhelp32.h>
#include <io.h>
#include <fcntl.h>
#include <process.h>
#include <sys/stat.h>
#include <wchar.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/random.h>
#elif defined(__APPLE__)
#include <crt_externs.h>
#include <libproc.h>
#include <sys/sysctl.h>
#endif
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define COS_THREAD_LOCAL __declspec(thread)
#else
#define COS_THREAD_LOCAL _Thread_local
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#define COS_ARCH_CODE 0
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
#define COS_ARCH_CODE 1
#else
#define COS_ARCH_CODE 2
#endif

/* =========================================================================
 * 1. Thread-local error state and return buffer
 * ========================================================================= */
static COS_THREAD_LOCAL int32_t g_raw_err = 0;
static COS_THREAD_LOCAL int32_t g_norm_err = 0;

static int32_t cos_norm_errno(int32_t raw) {
    if (raw == 0) return 0;
#ifdef _WIN32
    if (raw == ENOENT || raw == 3) return 1;
    if (raw == WSAECONNREFUSED || raw == ERROR_CONNECTION_REFUSED) return 2;
    if (raw == WSAECONNRESET || raw == WSAECONNABORTED ||
        raw == ERROR_CONNECTION_ABORTED) return 3;
    if (raw == EPIPE || raw == WSAESHUTDOWN || raw == WSAENOTCONN ||
        raw == ERROR_BROKEN_PIPE || raw == ERROR_NO_DATA) return 5;
    if (raw == EACCES || raw == EPERM || raw == ERROR_ACCESS_DENIED) return 6;
    if (raw == EAGAIN || raw == WSAEWOULDBLOCK) return 7;
    if (raw == WSAETIMEDOUT || raw == ERROR_TIMEOUT || raw == ERROR_SEM_TIMEOUT) return 8;
    if (raw == EINTR || raw == WSAEINTR) return 9;
    if (raw == ESRCH || raw == ERROR_NOT_FOUND || raw == ERROR_INVALID_PARAMETER) return 10;
    return 11;
#else
    switch (raw) {
        case ENOENT: case ENOTDIR: return 1;
        case ECONNREFUSED: return 2;
        case ECONNRESET: case ECONNABORTED: case EPROTO: return 3;
        case EPIPE: case ESHUTDOWN: return 5;
        case EACCES: case EPERM: return 6;
        case EAGAIN: return 7;
        case ETIMEDOUT: return 8;
        case EINTR: return 9;
        case ESRCH: return 10;
        default: return 11;
    }
#endif
}

static void cos_clear_err(void) {
    g_raw_err = 0;
    g_norm_err = 0;
}

static void cos_set_raw(int32_t raw) {
    g_raw_err = raw ? raw : 11;
    g_norm_err = cos_norm_errno(g_raw_err);
}

static int32_t cos_ok(void) {
    cos_clear_err();
    return 0;
}

static int32_t cos_fail_i32(int32_t raw) {
    cos_set_raw(raw);
    return -1;
}

static int64_t cos_fail_i64(int32_t raw) {
    cos_set_raw(raw);
    return -1;
}

static int cos_err_is_eintr(void);

#ifdef _WIN32
#define COS_EBADF_HANDLE ERROR_INVALID_HANDLE
#define COS_EINPROGRESS WSAEWOULDBLOCK
#else
#define COS_EBADF_HANDLE EBADF
#define COS_EINPROGRESS EINPROGRESS
#endif

typedef struct cos_tls {
    uint8_t *data;
    size_t len;
    size_t cap;
} cos_tls;

#ifdef _WIN32
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_tls_fls = FLS_OUT_OF_INDEXES;
static COS_THREAD_LOCAL cos_tls *g_tls_ptr = NULL;

static VOID WINAPI cos_tls_destroy(PVOID raw) {
    cos_tls *t = (cos_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}

static BOOL CALLBACK cos_tls_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    g_tls_fls = FlsAlloc(cos_tls_destroy);
    return g_tls_fls != FLS_OUT_OF_INDEXES ? TRUE : FALSE;
}

static cos_tls *cos_tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    cos_tls *t = (cos_tls *)calloc(1, sizeof(cos_tls));
    if (!t) {
        g_raw_err = ENOMEM;
        g_norm_err = 11;
        return NULL;
    }
    if (!InitOnceExecuteOnce(&g_tls_once, cos_tls_init, NULL, NULL) ||
        !FlsSetValue(g_tls_fls, t)) {
        free(t);
        g_raw_err = ENOMEM;
        g_norm_err = 11;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}
#else
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tls_key;
static COS_THREAD_LOCAL cos_tls *g_tls_ptr = NULL;

static void cos_tls_destroy_ptr(void *raw) {
    cos_tls *t = (cos_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}

static void cos_tls_key_init(void) {
    (void)pthread_key_create(&g_tls_key, cos_tls_destroy_ptr);
}

static cos_tls *cos_tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    cos_tls *t = (cos_tls *)calloc(1, sizeof(cos_tls));
    if (!t) {
        g_raw_err = ENOMEM;
        g_norm_err = 11;
        return NULL;
    }
    (void)pthread_once(&g_tls_once, cos_tls_key_init);
    if (pthread_setspecific(g_tls_key, t) != 0) {
        free(t);
        g_raw_err = ENOMEM;
        g_norm_err = 11;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}
#endif

static int32_t cos_tls_begin(void) {
    cos_tls *t = cos_tls_get(1);
    if (!t) return -1;
    t->len = 0;
    return 0;
}

static int32_t cos_tls_append(const void *ptr, size_t len) {
    cos_tls *t = cos_tls_get(1);
    if (!t) return -1;
    if (len == 0) return 0;
    size_t need = t->len + len;
    if (need < t->len) {
        g_raw_err = ENOMEM;
        g_norm_err = 11;
        return -1;
    }
    if (need > t->cap) {
        size_t cap = t->cap ? t->cap : 64;
        while (cap < need) {
            if (cap > SIZE_MAX / 2) {
                cap = need;
                break;
            }
            cap *= 2;
        }
        uint8_t *grown = (uint8_t *)realloc(t->data, cap);
        if (!grown) {
            g_raw_err = ENOMEM;
            g_norm_err = 11;
            return -1;
        }
        t->data = grown;
        t->cap = cap;
    }
    memcpy(t->data + t->len, ptr, len);
    t->len = need;
    return 0;
}

static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static uint32_t get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t cos_tls_set_bsl(const char **items, size_t n) {
    size_t total = 4;
    for (size_t i = 0; i < n; i++) {
        size_t l = items[i] ? strlen(items[i]) : 0;
        if (l > UINT32_MAX) return -1;
        if (total > SIZE_MAX - 4 - l) return -1;
        total += 4 + l;
    }
    cos_tls *t = cos_tls_get(1);
    if (!t) return -1;
    if (total > t->cap) {
        uint8_t *grown = (uint8_t *)realloc(t->data, total);
        if (!grown) {
            g_raw_err = ENOMEM;
            g_norm_err = 11;
            return -1;
        }
        t->data = grown;
        t->cap = total;
    }
    if (n > UINT32_MAX) return -1;
    put_u32_le(t->data, (uint32_t)n);
    size_t off = 4;
    for (size_t i = 0; i < n; i++) {
        const char *s = items[i] ? items[i] : "";
        size_t l = strlen(s);
        put_u32_le(t->data + off, (uint32_t)l);
        off += 4;
        if (l > 0) memcpy(t->data + off, s, l);
        off += l;
    }
    t->len = total;
    return 0;
}

static int32_t cos_tls_set_bsl_vec(char **items, size_t n) {
    return cos_tls_set_bsl((const char **)items, n);
}

/* =========================================================================
 * 2. Portable mutex / thread / time / sleep helpers
 * ========================================================================= */
#ifdef _WIN32
typedef SRWLOCK cos_mutex;
#define COS_MUTEX_INIT SRWLOCK_INIT
static void cos_mtx_init(cos_mutex *m) { InitializeSRWLock(m); }
static void cos_mtx_destroy(cos_mutex *m) { (void)m; }
static void cos_mtx_lock(cos_mutex *m) { AcquireSRWLockExclusive(m); }
static void cos_mtx_unlock(cos_mutex *m) { ReleaseSRWLockExclusive(m); }
#else
typedef pthread_mutex_t cos_mutex;
#define COS_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
static void cos_mtx_init(cos_mutex *m) { (void)pthread_mutex_init(m, NULL); }
static void cos_mtx_destroy(cos_mutex *m) { (void)pthread_mutex_destroy(m); }
static void cos_mtx_lock(cos_mutex *m) { (void)pthread_mutex_lock(m); }
static void cos_mtx_unlock(cos_mutex *m) { (void)pthread_mutex_unlock(m); }
#endif

static void cos_sleep_ns(uint64_t ns) {
    if (ns == 0) return;
#ifdef _WIN32
    uint64_t ms64 = ns / 1000000ULL;
    uint64_t rem_ns = ns % 1000000ULL;
    if (ms64 > 0) {
        DWORD ms = ms64 > 0x7fffffffULL ? 0x7fffffffUL : (DWORD)ms64;
        Sleep(ms);
    }
    if (rem_ns > 0) {
        LARGE_INTEGER f, a, b;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&a);
        uint64_t target = (rem_ns * (uint64_t)f.QuadPart) / 1000000000ULL;
        if (target == 0) target = 1;
        for (;;) {
            QueryPerformanceCounter(&b);
            if ((uint64_t)(b.QuadPart - a.QuadPart) >= target) break;
            SwitchToThread();
        }
    }
#else
    struct timespec ts;
    ts.tv_sec = (time_t)(ns / 1000000000ULL);
    ts.tv_nsec = (long)(ns % 1000000000ULL);
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
#endif
}

#ifdef _WIN32
static INIT_ONCE g_qpc_once = INIT_ONCE_STATIC_INIT;
static uint64_t g_qpc_freq = 0;

static BOOL CALLBACK cos_qpc_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    LARGE_INTEGER f;
    if (QueryPerformanceFrequency(&f) && f.QuadPart > 0) {
        g_qpc_freq = (uint64_t)f.QuadPart;
    } else {
        g_qpc_freq = 10000000ULL;
    }
    return TRUE;
}
#endif

static uint64_t cos_mono_ns(void) {
#ifdef _WIN32
    (void)InitOnceExecuteOnce(&g_qpc_once, cos_qpc_init, NULL, NULL);
    uint64_t freq = g_qpc_freq ? g_qpc_freq : 10000000ULL;
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    uint64_t t = (uint64_t)c.QuadPart;
    uint64_t sec = t / freq;
    uint64_t rem = t % freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static uint64_t cos_unix_ns(void) {
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    ULARGE_INTEGER ul;
    ul.LowPart = ft.dwLowDateTime;
    ul.HighPart = ft.dwHighDateTime;
    uint64_t ticks = (uint64_t)ul.QuadPart;
    const uint64_t epoch = 116444736000000000ULL;
    if (ticks <= epoch) return 0;
    return (ticks - epoch) * 100ULL;
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static _Atomic int cos_stop_flag = 0;

#ifndef _WIN32
static void cos_sig_handler(int sig) {
    (void)sig;
    atomic_store(&cos_stop_flag, 1);
}
#endif

#ifdef _WIN32
static BOOL WINAPI cos_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            atomic_store(&cos_stop_flag, 1);
            return TRUE;
        default:
            return FALSE;
    }
}
#endif

static int cos_is_interrupted_flag(void) {
    return atomic_load(&cos_stop_flag) != 0 ? 1 : 0;
}

/* =========================================================================
 * 3. Error text and simple filesystem helpers
 * ========================================================================= */
static void cos_err_text(int32_t raw, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    buf[0] = 0;
    if (raw == 0) return;
#ifdef _WIN32
    wchar_t wbuf[512];
    DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                             NULL, (DWORD)raw, 0, wbuf,
                             (DWORD)(sizeof(wbuf) / sizeof(wbuf[0])), NULL);
    if (n == 0) {
        snprintf(buf, cap, "os error %d", (int)raw);
        return;
    }
    while (n > 0 && (wbuf[n - 1] == L'\r' || wbuf[n - 1] == L'\n' || wbuf[n - 1] == L' ')) n--;
    int u = WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)n, buf, (int)(cap - 1), NULL, NULL);
    if (u < 0) {
        snprintf(buf, cap, "os error %d", (int)raw);
        return;
    }
    buf[u] = 0;
#else
#if defined(__linux__) && defined(__GLIBC__)
    char tmp[512];
    char *r = strerror_r(raw, tmp, sizeof(tmp));
    snprintf(buf, cap, "%s", r ? r : "unknown error");
#else
    char tmp[512];
    if (strerror_r(raw, tmp, sizeof(tmp)) != 0) {
        snprintf(buf, cap, "os error %d", (int)raw);
    } else {
        snprintf(buf, cap, "%s", tmp);
    }
#endif
#endif
}

#ifndef _WIN32
static int32_t cos_dup_cstr(const uint8_t *p, size_t n, char **out) {
    *out = NULL;
    if (!p && n > 0) return -1;
    if (n > 0 && memchr(p, 0, n) != NULL) return -1;
    char *s = (char *)malloc(n + 1);
    if (!s) {
        cos_set_raw(ENOMEM);
        return -1;
    }
    if (n > 0) memcpy(s, p, n);
    s[n] = 0;
    *out = s;
    return 0;
}
#endif

#ifdef _WIN32
static int32_t cos_utf8_to_wide(const uint8_t *p, size_t n, wchar_t **out) {
    *out = NULL;
    if (!p && n > 0) return -1;
    if (n > 0 && memchr(p, 0, n) != NULL) return -1;
    if (n > (size_t)INT_MAX) return -1;
    int wn = 0;
    if (n > 0) {
        wn = MultiByteToWideChar(CP_UTF8, 0, (const char *)p, (int)n, NULL, 0);
        if (wn <= 0) return -1;
    }
    wchar_t *w = (wchar_t *)malloc(((size_t)wn + 1) * sizeof(wchar_t));
    if (!w) {
        cos_set_raw(ENOMEM);
        return -1;
    }
    if (wn > 0) {
        if (MultiByteToWideChar(CP_UTF8, 0, (const char *)p, (int)n, w, wn) != wn) {
            free(w);
            return -1;
        }
    }
    w[wn] = 0;
    *out = w;
    return 0;
}

static char *cos_wide_to_utf8_alloc(const wchar_t *w) {
    if (!w) return NULL;
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (n <= 0) return NULL;
    char *s = (char *)malloc((size_t)n);
    if (!s) return NULL;
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL) <= 0) {
        free(s);
        return NULL;
    }
    return s;
}

static BOOL CALLBACK cos_wsa_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    WSADATA wd;
    return WSAStartup(MAKEWORD(2, 2), &wd) == 0 ? TRUE : FALSE;
}

static int32_t cos_wsa_ready(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    if (!InitOnceExecuteOnce(&once, cos_wsa_init_cb, NULL, NULL)) {
        cos_set_raw(EIO);
        return -1;
    }
    return 0;
}
#endif

static int32_t cos_bsl_parse(const uint8_t *data, size_t len, char ***out_v, size_t *out_n, char **out_storage) {
    *out_v = NULL;
    *out_n = 0;
    *out_storage = NULL;
    if (!data && len > 0) return -1;
    if (len == 0) {
        char **v = (char **)calloc(1, sizeof(char *));
        if (!v) {
            cos_set_raw(ENOMEM);
            return -1;
        }
        *out_v = v;
        return 0;
    }
    if (len < 4) return -1;
    uint32_t count = get_u32_le(data);
    if ((size_t)count > (len - 4) / 4) return -1;
    size_t off = 4;
    size_t total = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (off > len || len - off < 4) return -1;
        uint32_t l = get_u32_le(data + off);
        off += 4;
        if ((size_t)l > len - off) return -1;
        if (l > 0 && memchr(data + off, 0, l) != NULL) return -1;
        if (total > SIZE_MAX - ((size_t)l + 1)) return -1;
        total += (size_t)l + 1;
        off += l;
    }
    if (off != len) return -1;
    char **v = (char **)calloc((size_t)count + 1, sizeof(char *));
    char *storage = (char *)malloc(total ? total : 1);
    if (!v || !storage) {
        free(v);
        free(storage);
        cos_set_raw(ENOMEM);
        return -1;
    }
    off = 4;
    size_t at = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t l = get_u32_le(data + off);
        off += 4;
        v[i] = storage + at;
        if (l > 0) memcpy(storage + at, data + off, l);
        storage[at + l] = 0;
        at += (size_t)l + 1;
        off += l;
    }
    *out_v = v;
    *out_n = count;
    *out_storage = storage;
    return 0;
}

static void cos_bsl_free(char **v, char *storage) {
    free(v);
    free(storage);
}

/* =========================================================================
 * 4. Refcounted handle table and object base
 * ========================================================================= */
enum {
    COS_OBJ_STREAM = 1,
    COS_OBJ_CHILD = 2,
    COS_OBJ_PROXY = 3,
    COS_OBJ_HTTP = 4
};

typedef struct cos_obj {
    int kind;
    _Atomic int refs;
} cos_obj;

static void cos_obj_destroy(cos_obj *o);

static void cos_obj_retain(cos_obj *o) {
    atomic_fetch_add_explicit(&o->refs, 1, memory_order_relaxed);
}

static void cos_obj_release(cos_obj *o) {
    if (!o) return;
    if (atomic_fetch_sub_explicit(&o->refs, 1, memory_order_acq_rel) == 1) {
        cos_obj_destroy(o);
    }
}

typedef struct cos_slot {
    int64_t id;
    cos_obj *obj;
} cos_slot;

static cos_mutex g_tbl_mtx = COS_MUTEX_INIT;
static int64_t g_next_handle = 1;
static cos_slot *g_slots = NULL;
static size_t g_slots_len = 0;
static size_t g_slots_cap = 0;

static int64_t cos_handle_add(cos_obj *obj) {
    cos_mtx_lock(&g_tbl_mtx);
    if (g_slots_len == g_slots_cap) {
        size_t nc = g_slots_cap ? g_slots_cap * 2 : 32;
        cos_slot *ns = (cos_slot *)realloc(g_slots, nc * sizeof(cos_slot));
        if (!ns) {
            cos_mtx_unlock(&g_tbl_mtx);
            cos_set_raw(ENOMEM);
            return -1;
        }
        g_slots = ns;
        g_slots_cap = nc;
    }
    int64_t id = g_next_handle++;
    if (g_next_handle <= 0) g_next_handle = 1;
    g_slots[g_slots_len].id = id;
    g_slots[g_slots_len].obj = obj;
    g_slots_len++;
    cos_mtx_unlock(&g_tbl_mtx);
    return id;
}

static cos_obj *cos_handle_lookup(int64_t id, int kind) {
    if (id <= 0) return NULL;
    cos_mtx_lock(&g_tbl_mtx);
    cos_obj *found = NULL;
    for (size_t i = 0; i < g_slots_len; i++) {
        if (g_slots[i].id == id) {
            if (g_slots[i].obj->kind == kind) {
                found = g_slots[i].obj;
                cos_obj_retain(found);
            }
            break;
        }
    }
    cos_mtx_unlock(&g_tbl_mtx);
    return found;
}

static cos_obj *cos_handle_remove(int64_t id, int kind) {
    if (id <= 0) return NULL;
    cos_mtx_lock(&g_tbl_mtx);
    cos_obj *found = NULL;
    for (size_t i = 0; i < g_slots_len; i++) {
        if (g_slots[i].id == id) {
            if (g_slots[i].obj->kind == kind) {
                found = g_slots[i].obj;
                g_slots[i] = g_slots[g_slots_len - 1];
                g_slots_len--;
            }
            break;
        }
    }
    cos_mtx_unlock(&g_tbl_mtx);
    return found;
}

/* =========================================================================
 * 5. Stream objects (sockets, files, pipes) with refcounted handles
 * ========================================================================= */
enum {
    COS_STRM_SOCKET = 0,
    COS_STRM_FILE = 1,
    COS_STRM_PIPE = 2
};

typedef struct cos_stream {
    cos_obj hdr;
    int strm_kind;
    _Atomic int shut;
    uint64_t read_timeout_ms;
    uint64_t write_timeout_ms;
#ifdef _WIN32
    SOCKET sock;
    HANDLE handle;
#else
    int fd;
#endif
} cos_stream;

static void cos_stream_destroy(cos_obj *o) {
    cos_stream *s = (cos_stream *)o;
#ifdef _WIN32
    if (s->strm_kind == COS_STRM_SOCKET) {
        if (s->sock != INVALID_SOCKET) closesocket(s->sock);
    } else {
        if (s->handle != INVALID_HANDLE_VALUE) CloseHandle(s->handle);
    }
#else
    if (s->fd >= 0) (void)close(s->fd);
#endif
    free(s);
}

#ifndef _WIN32
static void cos_set_cloexec(int fd) {
    int fl = fcntl(fd, F_GETFD);
    if (fl >= 0) (void)fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
}

static int cos_open_socket(int domain, int type, int proto) {
    int fd = -1;
#ifdef __linux__
    fd = socket(domain, type | SOCK_CLOEXEC, proto);
    if (fd >= 0) return fd;
    if (errno != EINVAL) return -1;
#endif
    fd = socket(domain, type, proto);
    if (fd >= 0) cos_set_cloexec(fd);
    return fd;
}

static void cos_set_nosigpipe(int fd) {
#if defined(SO_NOSIGPIPE)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#else
    (void)fd;
#endif
}

static cos_stream *cos_stream_from_fd(int fd, int strm_kind) {
    cos_stream *s = (cos_stream *)calloc(1, sizeof(cos_stream));
    if (!s) {
        cos_set_raw(ENOMEM);
        return NULL;
    }
    s->hdr.kind = COS_OBJ_STREAM;
    atomic_init(&s->hdr.refs, 1);
    s->strm_kind = strm_kind;
    atomic_init(&s->shut, 0);
    s->fd = fd;
    cos_set_cloexec(fd);
    if (strm_kind == COS_STRM_SOCKET) cos_set_nosigpipe(fd);
    return s;
}
#else
static cos_stream *cos_stream_from_socket(SOCKET s) {
    cos_stream *st = (cos_stream *)calloc(1, sizeof(cos_stream));
    if (!st) {
        cos_set_raw(ENOMEM);
        return NULL;
    }
    st->hdr.kind = COS_OBJ_STREAM;
    atomic_init(&st->hdr.refs, 1);
    st->strm_kind = COS_STRM_SOCKET;
    atomic_init(&st->shut, 0);
    st->sock = s;
    st->handle = INVALID_HANDLE_VALUE;
    return st;
}

static cos_stream *cos_stream_from_handle(HANDLE h, int strm_kind) {
    cos_stream *st = (cos_stream *)calloc(1, sizeof(cos_stream));
    if (!st) {
        cos_set_raw(ENOMEM);
        return NULL;
    }
    st->hdr.kind = COS_OBJ_STREAM;
    atomic_init(&st->hdr.refs, 1);
    st->strm_kind = strm_kind;
    atomic_init(&st->shut, 0);
    st->sock = INVALID_SOCKET;
    st->handle = h;
    return st;
}
#endif

static uint64_t cos_deadline_from_ms(int64_t timeout_ms) {
    uint64_t now = cos_mono_ns();
    if (timeout_ms <= 0) return now;
    uint64_t ms = (uint64_t)timeout_ms;
    if (ms > (UINT64_MAX - now) / 1000000ULL) return UINT64_MAX;
    return now + ms * 1000000ULL;
}

#ifdef _WIN32
static int32_t cos_poll_socket_read(SOCKET s, int64_t timeout_ms) {
    uint64_t deadline = cos_deadline_from_ms(timeout_ms);
    int first = 1;
    for (;;) {
        int wait = -1;
        if (timeout_ms >= 0) {
            if (first && timeout_ms == 0) {
                wait = 0;
            } else if (first) {
                uint64_t ms = (uint64_t)timeout_ms;
                wait = ms > 0x7fffffffULL ? 0x7fffffff : (int)ms;
            } else {
                uint64_t now = cos_mono_ns();
                if (now >= deadline) return 0;
                uint64_t rem = (deadline - now + 999999ULL) / 1000000ULL;
                wait = rem > 0x7fffffffULL ? 0x7fffffff : (int)rem;
            }
        }
        first = 0;
        WSAPOLLFD pfd;
        pfd.fd = s;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = WSAPoll(&pfd, 1, wait);
        if (pr > 0) return 1;
        if (pr == 0) {
            if (timeout_ms >= 0 && cos_mono_ns() >= deadline) return 0;
            continue;
        }
        int e = WSAGetLastError();
        if (e == WSAEINTR) {
            if (timeout_ms >= 0 && cos_mono_ns() >= deadline) return 0;
            continue;
        }
        cos_set_raw((int32_t)e);
        return -1;
    }
}

static int32_t cos_poll_pipe_read(HANDLE h, int64_t timeout_ms) {
    uint64_t deadline = cos_deadline_from_ms(timeout_ms);
    for (;;) {
        DWORD avail = 0;
        if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) {
            DWORD e = GetLastError();
            if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED ||
                e == ERROR_INVALID_HANDLE || e == ERROR_NO_DATA) {
                return 1;
            }
            cos_set_raw((int32_t)e);
            return -1;
        }
        if (avail > 0) return 1;
        if (timeout_ms == 0) return 0;
        if (timeout_ms > 0 && cos_mono_ns() >= deadline) return 0;
        Sleep(1);
    }
}
#else
static int32_t cos_poll_fd_read(int fd, int64_t timeout_ms) {
    uint64_t deadline = cos_deadline_from_ms(timeout_ms);
    int first = 1;
    for (;;) {
        int wait = -1;
        if (timeout_ms >= 0) {
            if (first && timeout_ms == 0) {
                wait = 0;
            } else if (first) {
                uint64_t ms = (uint64_t)timeout_ms;
                wait = ms > (uint64_t)INT_MAX ? INT_MAX : (int)ms;
            } else {
                uint64_t now = cos_mono_ns();
                if (now >= deadline) return 0;
                uint64_t rem = (deadline - now + 999999ULL) / 1000000ULL;
                wait = rem > (uint64_t)INT_MAX ? INT_MAX : (int)rem;
            }
        }
        first = 0;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, wait);
        if (pr > 0) return 1;
        if (pr == 0) {
            if (timeout_ms >= 0 && cos_mono_ns() >= deadline) return 0;
            continue;
        }
        int e = errno;
        if (e == EINTR) {
            if (timeout_ms >= 0 && cos_mono_ns() >= deadline) return 0;
            continue;
        }
        cos_set_raw(e);
        return -1;
    }
}
#endif

static int32_t cos_stream_poll_read(cos_stream *s, int64_t timeout_ms) {
    if (!s) return cos_fail_i32(COS_EBADF_HANDLE);
    if (atomic_load(&s->shut) != 0) return 1;
#ifdef _WIN32
    if (s->strm_kind == COS_STRM_SOCKET) return cos_poll_socket_read(s->sock, timeout_ms);
    if (s->strm_kind == COS_STRM_FILE) return 1;
    return cos_poll_pipe_read(s->handle, timeout_ms);
#else
    return cos_poll_fd_read(s->fd, timeout_ms);
#endif
}

/* Returns bytes read (>0), 0 on EOF, -1 on error (sets raw errno). */
static int64_t cos_stream_read(cos_stream *s, uint8_t *buf, size_t len) {
    if (!s) return cos_fail_i64(COS_EBADF_HANDLE);
    if (len == 0) return 0;
    if (atomic_load(&s->shut) != 0) return 0;
#ifdef _WIN32
    if (s->strm_kind == COS_STRM_SOCKET) {
        int want = len > (size_t)INT_MAX ? INT_MAX : (int)len;
        int r = recv(s->sock, (char *)buf, want, 0);
        if (r == SOCKET_ERROR) {
            int e = WSAGetLastError();
            if (atomic_load(&s->shut) != 0) return 0;
            return cos_fail_i64(e);
        }
        return (int64_t)r;
    }
    if (s->strm_kind == COS_STRM_FILE) {
        DWORD want = len > 0x7fffffffu ? 0x7fffffffu : (DWORD)len;
        DWORD got = 0;
        if (!ReadFile(s->handle, buf, want, &got, NULL)) {
            DWORD e = GetLastError();
            if (e == ERROR_HANDLE_EOF) return 0;
            if (atomic_load(&s->shut) != 0) return 0;
            return cos_fail_i64((int32_t)e);
        }
        return (int64_t)got;
    }
    {
        uint64_t deadline = 0;
        if (s->read_timeout_ms > 0) {
            int64_t tmo = s->read_timeout_ms > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)s->read_timeout_ms;
            deadline = cos_deadline_from_ms(tmo);
        }
        for (;;) {
            if (atomic_load(&s->shut) != 0) return 0;
            DWORD avail = 0;
            if (!PeekNamedPipe(s->handle, NULL, 0, NULL, &avail, NULL)) {
                DWORD e = GetLastError();
                if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED ||
                    e == ERROR_INVALID_HANDLE || e == ERROR_NO_DATA) {
                    return 0;
                }
                return cos_fail_i64((int32_t)e);
            }
            if (avail > 0) {
                DWORD want = len < (size_t)avail ? (DWORD)len : avail;
                if (want > 0x7fffffffu) want = 0x7fffffffu;
                DWORD got = 0;
                if (!ReadFile(s->handle, buf, want, &got, NULL)) {
                    DWORD e = GetLastError();
                    if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) return 0;
                    return cos_fail_i64((int32_t)e);
                }
                return (int64_t)got;
            }
            if (s->read_timeout_ms > 0 && cos_mono_ns() >= deadline) return cos_fail_i64(WSAETIMEDOUT);
            Sleep(1);
        }
    }
#else
    if (s->strm_kind != COS_STRM_SOCKET && s->read_timeout_ms > 0) {
        int64_t tmo = s->read_timeout_ms > (uint64_t)INT64_MAX ? INT64_MAX : (int64_t)s->read_timeout_ms;
        int32_t pr = cos_poll_fd_read(s->fd, tmo);
        if (pr == 0) return cos_fail_i64(ETIMEDOUT);
        if (pr < 0) return -1;
    }
    ssize_t r;
    if (s->strm_kind == COS_STRM_SOCKET) {
        r = recv(s->fd, buf, len, 0);
    } else {
        r = read(s->fd, buf, len);
    }
    if (r < 0) {
        int e = errno;
        if (s->strm_kind == COS_STRM_SOCKET && atomic_load(&s->shut) != 0 &&
            (e == ECONNRESET || e == EBADF || e == ENOTCONN)) {
            return 0;
        }
        return cos_fail_i64(e);
    }
    return (int64_t)r;
#endif
}

static int32_t cos_stream_write_all(cos_stream *s, const uint8_t *data, size_t len) {
    if (!s) return cos_fail_i32(COS_EBADF_HANDLE);
    if (len == 0) return 0;
    size_t off = 0;
#ifdef _WIN32
    if (s->strm_kind == COS_STRM_SOCKET) {
        while (off < len) {
            if (atomic_load(&s->shut) != 0) return cos_fail_i32(EPIPE);
            size_t chunk = len - off;
            if (chunk > (size_t)INT_MAX) chunk = (size_t)INT_MAX;
            int r = send(s->sock, (const char *)(data + off), (int)chunk, 0);
            if (r == SOCKET_ERROR) {
                int e = WSAGetLastError();
                if (e == WSAEINTR) continue;
                return cos_fail_i32(e);
            }
            if (r == 0) return cos_fail_i32(EPIPE);
            off += (size_t)r;
        }
        return 0;
    }
    while (off < len) {
        if (atomic_load(&s->shut) != 0) return cos_fail_i32(EPIPE);
        size_t chunk = len - off;
        if (chunk > 0x7fffffffu) chunk = 0x7fffffffu;
        DWORD wrote = 0;
        if (!WriteFile(s->handle, data + off, (DWORD)chunk, &wrote, NULL)) {
            DWORD e = GetLastError();
            if (e == ERROR_BROKEN_PIPE || e == ERROR_NO_DATA) {
                return cos_fail_i32(ERROR_BROKEN_PIPE);
            }
            return cos_fail_i32((int32_t)e);
        }
        if (wrote == 0) return cos_fail_i32(EPIPE);
        off += (size_t)wrote;
    }
    return 0;
#else
    while (off < len) {
        if (atomic_load(&s->shut) != 0) return cos_fail_i32(EPIPE);
        ssize_t w;
        if (s->strm_kind == COS_STRM_SOCKET) {
            int flags = 0;
#if defined(MSG_NOSIGNAL)
            flags = MSG_NOSIGNAL;
#endif
            w = send(s->fd, data + off, len - off, flags);
        } else {
            w = write(s->fd, data + off, len - off);
        }
        if (w < 0) {
            int e = errno;
            if (e == EINTR) {
                if (cos_is_interrupted_flag()) return cos_fail_i32(EINTR);
                continue;
            }
            return cos_fail_i32(e);
        }
        if (w == 0) return cos_fail_i32(EPIPE);
        off += (size_t)w;
    }
    return 0;
#endif
}

static int32_t cos_stream_shutdown(cos_stream *s) {
    if (!s) return cos_fail_i32(COS_EBADF_HANDLE);
    atomic_store(&s->shut, 1);
#ifdef _WIN32
    if (s->strm_kind == COS_STRM_SOCKET) {
        (void)shutdown(s->sock, SD_BOTH);
    }
#else
    if (s->strm_kind == COS_STRM_SOCKET) {
        (void)shutdown(s->fd, SHUT_RDWR);
    }
#endif
    return 0;
}

static int32_t cos_stream_set_timeouts(cos_stream *s, uint64_t read_ms, uint64_t write_ms) {
    if (!s) return cos_fail_i32(COS_EBADF_HANDLE);
    s->read_timeout_ms = read_ms;
    s->write_timeout_ms = write_ms;
    if (s->strm_kind != COS_STRM_SOCKET) return 0;
#ifdef _WIN32
    DWORD r = read_ms > 0xffffffffULL ? 0xffffffffUL : (DWORD)read_ms;
    DWORD w = write_ms > 0xffffffffULL ? 0xffffffffUL : (DWORD)write_ms;
    if (setsockopt(s->sock, SOL_SOCKET, SO_RCVTIMEO, (const char *)&r, (int)sizeof(r)) != 0) {
        return cos_fail_i32(WSAGetLastError());
    }
    if (setsockopt(s->sock, SOL_SOCKET, SO_SNDTIMEO, (const char *)&w, (int)sizeof(w)) != 0) {
        return cos_fail_i32(WSAGetLastError());
    }
    return 0;
#else
    struct timeval tv;
    tv.tv_sec = (time_t)(read_ms / 1000);
    tv.tv_usec = (suseconds_t)((read_ms % 1000) * 1000);
    if (setsockopt(s->fd, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv)) != 0) {
        return cos_fail_i32(errno);
    }
    tv.tv_sec = (time_t)(write_ms / 1000);
    tv.tv_usec = (suseconds_t)((write_ms % 1000) * 1000);
    if (setsockopt(s->fd, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv)) != 0) {
        return cos_fail_i32(errno);
    }
    return 0;
#endif
}

/* =========================================================================
 * 6. Child process objects and spawning (POSIX)
 * ========================================================================= */
typedef struct cos_child {
    cos_obj hdr;
    cos_mutex mtx;
    uint32_t pid;
    int exited;
    int exit_code;
    int reaped;
    int new_pgrp;
    cos_stream *stdin_s;
    cos_stream *stdout_s;
    cos_stream *stderr_s;
#ifdef _WIN32
    HANDLE proc;
    HANDLE job;
#else
    pid_t pid_native;
#endif
} cos_child;

static void cos_stream_release_ptr(cos_stream **s) {
    if (*s) {
        cos_obj_release(&(*s)->hdr);
        *s = NULL;
    }
}

static void cos_child_destroy(cos_obj *o) {
    cos_child *c = (cos_child *)o;
    cos_stream_release_ptr(&c->stdin_s);
    cos_stream_release_ptr(&c->stdout_s);
    cos_stream_release_ptr(&c->stderr_s);
#ifdef _WIN32
    if (c->job != NULL) CloseHandle(c->job);
    if (c->proc != NULL) CloseHandle(c->proc);
#else
    (void)c->pid_native;
#endif
    cos_mtx_destroy(&c->mtx);
    free(c);
}

static cos_child *cos_child_alloc(void) {
    cos_child *c = (cos_child *)calloc(1, sizeof(cos_child));
    if (!c) {
        cos_set_raw(ENOMEM);
        return NULL;
    }
    c->hdr.kind = COS_OBJ_CHILD;
    atomic_init(&c->hdr.refs, 1);
    cos_mtx_init(&c->mtx);
#ifdef _WIN32
    c->proc = NULL;
    c->job = NULL;
#endif
    return c;
}

#ifndef _WIN32
typedef struct cos_reaper_arg {
    pid_t pid;
} cos_reaper_arg;

static void *cos_reaper_thread(void *raw) {
    cos_reaper_arg *a = (cos_reaper_arg *)raw;
    int st = 0;
    while (waitpid(a->pid, &st, 0) < 0 && errno == EINTR) {}
    free(a);
    return NULL;
}

static void cos_spawn_reaper(pid_t pid) {
    cos_reaper_arg *a = (cos_reaper_arg *)malloc(sizeof(cos_reaper_arg));
    if (!a) return;
    a->pid = pid;
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        free(a);
        return;
    }
    (void)pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_t th;
    if (pthread_create(&th, &attr, cos_reaper_thread, a) != 0) {
        free(a);
    }
    (void)pthread_attr_destroy(&attr);
}

static int cos_make_temp_pair(int *child_fd, int *parent_fd) {
    const char *dir = getenv("TMPDIR");
    if (!dir || !*dir) dir = getenv("TEMP");
    if (!dir || !*dir) dir = getenv("TMP");
    if (!dir || !*dir) dir = "/tmp";
    size_t dl = strlen(dir);
    char *tmpl = (char *)malloc(dl + 32);
    if (!tmpl) return cos_fail_i32(ENOMEM);
    memcpy(tmpl, dir, dl);
    if (dl > 0 && tmpl[dl - 1] == '/') {
        memcpy(tmpl + dl, "ba-chaos-XXXXXX", 16);
    } else {
        tmpl[dl] = '/';
        memcpy(tmpl + dl + 1, "ba-chaos-XXXXXX", 16);
    }
    int fd1 = mkstemp(tmpl);
    if (fd1 < 0) {
        int e = errno;
        free(tmpl);
        return cos_fail_i32(e);
    }
    int fd2 = open(tmpl, O_RDWR);
    int e2 = errno;
    (void)unlink(tmpl);
    free(tmpl);
    if (fd2 < 0) {
        (void)close(fd1);
        return cos_fail_i32(e2);
    }
    cos_set_cloexec(fd1);
    cos_set_cloexec(fd2);
    *child_fd = fd1;
    *parent_fd = fd2;
    return 0;
}

static int cos_posix_stdin(int mode, cos_stream **out_parent, int *out_child) {
    *out_parent = NULL;
    *out_child = -1;
    if (mode == 0) {
        int fd = open("/dev/null", O_RDONLY);
        if (fd < 0) return cos_fail_i32(errno);
        cos_set_cloexec(fd);
        *out_child = fd;
        return 0;
    }
    if (mode == 1) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return cos_fail_i32(errno);
        cos_set_cloexec(sv[0]);
        cos_set_cloexec(sv[1]);
        cos_set_nosigpipe(sv[0]);
        cos_set_nosigpipe(sv[1]);
        cos_stream *st = cos_stream_from_fd(sv[1], COS_STRM_SOCKET);
        if (!st) {
            (void)close(sv[0]);
            (void)close(sv[1]);
            return -1;
        }
        *out_parent = st;
        *out_child = sv[0];
        return 0;
    }
    if (mode == 2) {
        int cfd = -1, pfd = -1;
        if (cos_make_temp_pair(&cfd, &pfd) != 0) return -1;
        (void)close(pfd);
        *out_child = cfd;
        return 0;
    }
    if (mode == 5) {
        return 0;
    }
    return cos_fail_i32(EINVAL);
}

static int cos_posix_output(const uint8_t *path, size_t path_len, int mode,
                            cos_stream **out_parent, int *out_child) {
    *out_parent = NULL;
    *out_child = -1;
    if (mode == 0) {
        int fd = open("/dev/null", O_WRONLY);
        if (fd < 0) return cos_fail_i32(errno);
        cos_set_cloexec(fd);
        *out_child = fd;
        return 0;
    }
    if (mode == 1) {
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return cos_fail_i32(errno);
        cos_set_cloexec(sv[0]);
        cos_set_cloexec(sv[1]);
        cos_set_nosigpipe(sv[0]);
        cos_set_nosigpipe(sv[1]);
        cos_stream *st = cos_stream_from_fd(sv[1], COS_STRM_SOCKET);
        if (!st) {
            (void)close(sv[0]);
            (void)close(sv[1]);
            return -1;
        }
        *out_parent = st;
        *out_child = sv[0];
        return 0;
    }
    if (mode == 2) {
        int cfd = -1, pfd = -1;
        if (cos_make_temp_pair(&cfd, &pfd) != 0) return -1;
        cos_stream *st = cos_stream_from_fd(pfd, COS_STRM_FILE);
        if (!st) {
            (void)close(cfd);
            (void)close(pfd);
            return -1;
        }
        *out_parent = st;
        *out_child = cfd;
        return 0;
    }
    if (mode == 3 || mode == 4) {
        char *ps = NULL;
        if (path_len == 0) return cos_fail_i32(EINVAL);
        if (cos_dup_cstr(path, path_len, &ps) != 0) return -1;
        int flags = O_WRONLY | O_CREAT | (mode == 4 ? O_APPEND : O_TRUNC);
        int cfd = open(ps, flags, 0666);
        if (cfd < 0) {
            int e = errno;
            free(ps);
            return cos_fail_i32(e);
        }
        cos_set_cloexec(cfd);
        int pfd = open(ps, O_RDONLY);
        int e2 = errno;
        free(ps);
        if (pfd < 0) {
            (void)close(cfd);
            return cos_fail_i32(e2);
        }
        cos_set_cloexec(pfd);
        cos_stream *st = cos_stream_from_fd(pfd, COS_STRM_FILE);
        if (!st) {
            (void)close(cfd);
            (void)close(pfd);
            return -1;
        }
        *out_parent = st;
        *out_child = cfd;
        return 0;
    }
    if (mode == 5) {
        return 0;
    }
    return cos_fail_i32(EINVAL);
}

static void cos_close_unique3(int a, int b, int c) {
    if (a >= 0) (void)close(a);
    if (b >= 0 && b != a) (void)close(b);
    if (c >= 0 && c != a && c != b) (void)close(c);
}

static void cos_child_write_err(int fd, int e) {
    int32_t v = (int32_t)e;
    const uint8_t *p = (const uint8_t *)&v;
    size_t off = 0;
    while (off < sizeof(v)) {
        ssize_t w = write(fd, p + off, sizeof(v) - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (w == 0) break;
        off += (size_t)w;
    }
}

static char *const *cos_posix_environ(void) {
#ifdef __APPLE__
    char ***ep = _NSGetEnviron();
    return ep ? (char *const *)(*ep) : NULL;
#else
    extern char **environ;
    return (char *const *)environ;
#endif
}

int64_t ba_chos_spawn(const uint8_t *prog, size_t prog_len,
                     const uint8_t *argv_bsl, size_t argv_len,
                     const uint8_t *cwd, size_t cwd_len,
                     int32_t env_clear,
                     const uint8_t *env_set_bsl, size_t env_set_len,
                     const uint8_t *env_unset_bsl, size_t env_unset_len,
                     int32_t stdin_mode, int32_t stdout_mode, int32_t stderr_mode,
                     const uint8_t *stdout_path, size_t stdout_path_len,
                     const uint8_t *stderr_path, size_t stderr_path_len,
                     int32_t new_pgrp, uint32_t *out_pid) {
    cos_clear_err();
    if (out_pid) *out_pid = 0;
    if (!out_pid) return cos_fail_i64(EINVAL);
    char *prog_s = NULL;
    if (cos_dup_cstr(prog, prog_len, &prog_s) != 0) return cos_fail_i64(EINVAL);
    if (prog_len == 0) {
        free(prog_s);
        return cos_fail_i64(ENOENT);
    }
    char **argv_v = NULL, *argv_st = NULL, **envset_v = NULL, *envset_st = NULL,
         **unset_v = NULL, *unset_st = NULL;
    size_t argv_n = 0, envset_n = 0, unset_n = 0;
    if (cos_bsl_parse(argv_bsl, argv_len, &argv_v, &argv_n, &argv_st) != 0 ||
        cos_bsl_parse(env_set_bsl, env_set_len, &envset_v, &envset_n, &envset_st) != 0 ||
        cos_bsl_parse(env_unset_bsl, env_unset_len, &unset_v, &unset_n, &unset_st) != 0) {
        free(prog_s);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(EINVAL);
    }
    if (envset_n % 2 != 0) {
        free(prog_s);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(EINVAL);
    }
    char *cwd_s = NULL;
    if (cwd_len > 0) {
        if (cos_dup_cstr(cwd, cwd_len, &cwd_s) != 0) {
            free(prog_s);
            cos_bsl_free(argv_v, argv_st);
            cos_bsl_free(envset_v, envset_st);
            cos_bsl_free(unset_v, unset_st);
            return cos_fail_i64(EINVAL);
        }
    }
    char **av = (char **)calloc(argv_n + 2, sizeof(char *));
    size_t nkv = envset_n / 2;
    char **kv = (char **)calloc(nkv + 1, sizeof(char *));
    if (!av || !kv) {
        free(prog_s);
        free(av);
        free(kv);
        free(cwd_s);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(ENOMEM);
    }
    av[0] = prog_s;
    for (size_t i = 0; i < argv_n; i++) av[i + 1] = argv_v[i];
    av[argv_n + 1] = NULL;
    size_t kv_built = 0;
    for (size_t i = 0; i < nkv; i++) {
        const char *k = envset_v[i * 2];
        const char *v = envset_v[i * 2 + 1];
        int dup_later = 0;
        for (size_t j = i + 1; j < nkv && !dup_later; j++) {
            if (strcmp(envset_v[j * 2], k) == 0) dup_later = 1;
        }
        if (dup_later) continue;
        size_t kl = strlen(k), vl = strlen(v);
        char *s = (char *)malloc(kl + vl + 2);
        if (!s) {
            for (size_t j = 0; j < kv_built; j++) free(kv[j]);
            free(kv);
            free(av);
            free(prog_s);
            free(cwd_s);
            cos_bsl_free(argv_v, argv_st);
            cos_bsl_free(envset_v, envset_st);
            cos_bsl_free(unset_v, unset_st);
            return cos_fail_i64(ENOMEM);
        }
        memcpy(s, k, kl);
        s[kl] = '=';
        memcpy(s + kl + 1, v, vl + 1);
        kv[kv_built] = s;
        kv_built++;
    }
    char *const *base_env = cos_posix_environ();
    size_t base_n = 0;
    if (!env_clear && base_env) {
        while (base_env[base_n]) base_n++;
    }
    char **envp = (char **)calloc(base_n + kv_built + 1, sizeof(char *));
    if (!envp) {
        for (size_t j = 0; j < kv_built; j++) free(kv[j]);
        free(kv);
        free(av);
        free(prog_s);
        free(cwd_s);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(ENOMEM);
    }
    size_t ec = 0;
    for (size_t i = 0; i < base_n; i++) {
        const char *entry = base_env[i];
        const char *eq = strchr(entry, '=');
        size_t kl = eq ? (size_t)(eq - entry) : strlen(entry);
        int drop = 0;
        for (size_t j = 0; j < unset_n && !drop; j++) {
            if (strlen(unset_v[j]) == kl && strncmp(entry, unset_v[j], kl) == 0) drop = 1;
        }
        for (size_t j = 0; j < kv_built && !drop; j++) {
            const char *keq = strchr(kv[j], '=');
            size_t kkl = keq ? (size_t)(keq - kv[j]) : strlen(kv[j]);
            if (kkl == kl && strncmp(entry, kv[j], kl) == 0) drop = 1;
        }
        if (!drop) envp[ec++] = (char *)entry;
    }
    for (size_t j = 0; j < kv_built; j++) envp[ec++] = kv[j];
    envp[ec] = NULL;

    cos_stream *in_s = NULL, *out_s = NULL, *err_s = NULL;
    int in_child = -1, out_child = -1, err_child = -1;
    int ep[2];
    ep[0] = ep[1] = -1;
    int started = 0;
    char *cand_buf = NULL;
    pid_t pid = -1;
    int fail_e = EINVAL;
    if (cos_posix_stdin(stdin_mode, &in_s, &in_child) != 0) goto cleanup;
    if (cos_posix_output(stdout_path, stdout_path_len, stdout_mode, &out_s, &out_child) != 0) goto cleanup;
    if (stderr_mode == 6) {
        if (out_s) cos_obj_retain(&out_s->hdr);
        err_s = out_s;
        err_child = out_child;
    } else {
        if (cos_posix_output(stderr_path, stderr_path_len, stderr_mode, &err_s, &err_child) != 0) goto cleanup;
    }
    if (pipe(ep) != 0) {
        fail_e = errno;
        goto cleanup;
    }
    cos_set_cloexec(ep[0]);
    cos_set_cloexec(ep[1]);
    {
        size_t prog_len2 = strlen(prog_s);
        const char *path_env = NULL;
        for (char **e = envp; *e; e++) {
            if (strncmp(*e, "PATH=", 5) == 0) {
                path_env = *e + 5;
                break;
            }
        }
        if (!path_env) path_env = "/usr/local/bin:/usr/bin:/bin";
        size_t max_dlen = 0, cur_dlen = 0;
        const char *q = path_env;
        for (;;) {
            if (*q == ':' || *q == '\0') {
                if (cur_dlen > max_dlen) max_dlen = cur_dlen;
                cur_dlen = 0;
                if (*q == '\0') break;
            } else {
                cur_dlen++;
            }
            q++;
        }
        cand_buf = (char *)malloc(max_dlen + 1 + prog_len2 + 1);
        if (!cand_buf) {
            fail_e = ENOMEM;
            goto cleanup;
        }
    }
    pid = fork();
    if (pid < 0) {
        fail_e = errno;
        free(cand_buf);
        cand_buf = NULL;
        goto cleanup;
    }
    if (pid != 0) {
        free(cand_buf);
        cand_buf = NULL;
    }
    if (pid == 0) {
        (void)close(ep[0]);
        if (new_pgrp == 1) {
            (void)setpgid(0, 0);
        } else if (new_pgrp == 2) {
            (void)setsid();
        }
        int dup_fail = 0;
        if (in_child >= 0 && in_child != 0) {
            if (dup2(in_child, 0) < 0) dup_fail = errno;
        }
        if (!dup_fail && out_child >= 0 && out_child != 1) {
            if (dup2(out_child, 1) < 0) dup_fail = errno;
        }
        if (!dup_fail && err_child >= 0 && err_child != 2) {
            if (dup2(err_child, 2) < 0) dup_fail = errno;
        }
        if (dup_fail) {
            cos_child_write_err(ep[1], dup_fail);
            _exit(127);
        }
        {
            int stds[3];
            int nstds = 0;
            if (in_child == 0) stds[nstds++] = 0;
            if (out_child == 1) stds[nstds++] = 1;
            if (err_child == 2) stds[nstds++] = 2;
            for (int si = 0; si < nstds; si++) {
                int fl = fcntl(stds[si], F_GETFD);
                if (fl >= 0) (void)fcntl(stds[si], F_SETFD, fl & ~FD_CLOEXEC);
            }
        }
        if (in_child > 2) (void)close(in_child);
        if (out_child > 2 && out_child != in_child) (void)close(out_child);
        if (err_child > 2 && err_child != in_child && err_child != out_child) (void)close(err_child);
        if (cwd_s) {
            if (chdir(cwd_s) != 0) {
                cos_child_write_err(ep[1], errno);
                _exit(127);
            }
        }
        if (strchr(prog_s, '/') != NULL) {
            execve(prog_s, av, envp);
            cos_child_write_err(ep[1], errno);
            _exit(127);
        }
        const char *path = NULL;
        for (char **e = envp; *e; e++) {
            if (strncmp(*e, "PATH=", 5) == 0) {
                path = *e + 5;
                break;
            }
        }
        if (!path) path = "/usr/local/bin:/usr/bin:/bin";
        size_t prog_len2 = strlen(prog_s);
        int seen_err = 0;
        int saved_err = ENOENT;
        const char *p = path;
        for (;;) {
            const char *colon = strchr(p, ':');
            size_t dlen = colon ? (size_t)(colon - p) : strlen(p);
            char *cand = cand_buf;
            if (dlen > 0) memcpy(cand, p, dlen);
            cand[dlen] = '/';
            memcpy(cand + dlen + 1, prog_s, prog_len2 + 1);
            execve(cand, av, envp);
            int e = errno;
            if (e == EACCES || e == ENOEXEC || e == EISDIR || e == ENOTDIR || e == EPERM || e == ETIMEDOUT) {
                seen_err = 1;
                saved_err = e;
            } else if (e != ENOENT) {
                seen_err = 1;
                saved_err = e;
            }
            if (!colon) break;
            p = colon + 1;
        }
        cos_child_write_err(ep[1], seen_err ? saved_err : ENOENT);
        _exit(127);
    }
    started = 1;
    (void)close(ep[1]);
    ep[1] = -1;
    cos_close_unique3(in_child, out_child, err_child);
    in_child = out_child = err_child = -1;
    {
        int32_t child_err = 0;
        size_t got = 0;
        int read_fail = 0;
        while (got < sizeof(child_err)) {
            ssize_t r = read(ep[0], ((uint8_t *)&child_err) + got, sizeof(child_err) - got);
            if (r > 0) {
                got += (size_t)r;
            } else if (r == 0) {
                break;
            } else if (errno == EINTR) {
                continue;
            } else {
                read_fail = errno;
                break;
            }
        }
        (void)close(ep[0]);
        ep[0] = -1;
        if (got == sizeof(child_err) || read_fail != 0) {
            fail_e = read_fail != 0 ? read_fail : (child_err ? child_err : ENOEXEC);
            int st = 0;
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            started = 0;
            goto cleanup;
        }
        if (got != 0) {
            fail_e = EIO;
            (void)kill(pid, SIGKILL);
            int st = 0;
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            started = 0;
            goto cleanup;
        }
    }
    {
        cos_child *c = cos_child_alloc();
        if (!c) {
            fail_e = ENOMEM;
            (void)kill(pid, SIGKILL);
            int st = 0;
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            started = 0;
            goto cleanup;
        }
        c->pid = (uint32_t)pid;
        c->pid_native = pid;
        c->new_pgrp = new_pgrp;
        c->stdin_s = in_s;
        c->stdout_s = out_s;
        c->stderr_s = err_s;
        in_s = NULL;
        out_s = NULL;
        err_s = NULL;
        int64_t id = cos_handle_add(&c->hdr);
        if (id < 0) {
            cos_obj_release(&c->hdr);
            fail_e = ENOMEM;
            (void)kill(pid, SIGKILL);
            int st = 0;
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            started = 0;
            goto cleanup;
        }
        *out_pid = (uint32_t)pid;
        free(cand_buf);
        cand_buf = NULL;
        for (size_t j = 0; j < kv_built; j++) free(kv[j]);
        free(kv);
        free(envp);
        free(av);
        free(prog_s);
        free(cwd_s);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        cos_clear_err();
        return id;
    }

cleanup:
    if (ep[0] >= 0) (void)close(ep[0]);
    if (ep[1] >= 0) (void)close(ep[1]);
    if (started && pid > 0) {
        (void)kill(pid, SIGKILL);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    }
    cos_close_unique3(in_child, out_child, err_child);
    cos_stream_release_ptr(&in_s);
    cos_stream_release_ptr(&out_s);
    cos_stream_release_ptr(&err_s);
    free(cand_buf);
    for (size_t j = 0; j < kv_built; j++) free(kv[j]);
    free(kv);
    free(envp);
    free(av);
    free(prog_s);
    free(cwd_s);
    cos_bsl_free(argv_v, argv_st);
    cos_bsl_free(envset_v, envset_st);
    cos_bsl_free(unset_v, unset_st);
    return cos_fail_i64(fail_e);
}
#else /* _WIN32 spawn */

static int cos_win_append_w(wchar_t **buf, size_t *len, size_t *cap, const wchar_t *w, size_t wlen) {
    size_t need = *len + wlen + 1;
    if (need > *cap) {
        size_t nc = *cap ? *cap : 256;
        while (nc < need) {
            if (nc > SIZE_MAX / 2) {
                nc = need;
                break;
            }
            nc *= 2;
        }
        wchar_t *nb = (wchar_t *)realloc(*buf, nc * sizeof(wchar_t));
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    if (wlen > 0) memcpy(*buf + *len, w, wlen * sizeof(wchar_t));
    *len += wlen;
    (*buf)[*len] = 0;
    return 0;
}

static int cos_win_append_quoted(wchar_t **buf, size_t *len, size_t *cap, const wchar_t *arg, size_t wlen, int *first) {
    if (!*first) {
        if (cos_win_append_w(buf, len, cap, L" ", 1) != 0) return -1;
    }
    *first = 0;
    if (cos_win_append_w(buf, len, cap, L"\"", 1) != 0) return -1;
    size_t bs = 0;
    wchar_t tmp[4];
    for (size_t i = 0; i < wlen; i++) {
        wchar_t ch = arg[i];
        if (ch == L'\\') {
            bs++;
        } else if (ch == L'"') {
            for (size_t z = 0; z < bs * 2 + 1; z++) {
                tmp[0] = L'\\';
                if (cos_win_append_w(buf, len, cap, tmp, 1) != 0) return -1;
            }
            bs = 0;
            tmp[0] = L'"';
            if (cos_win_append_w(buf, len, cap, tmp, 1) != 0) return -1;
        } else {
            for (size_t z = 0; z < bs; z++) {
                tmp[0] = L'\\';
                if (cos_win_append_w(buf, len, cap, tmp, 1) != 0) return -1;
            }
            bs = 0;
            if (cos_win_append_w(buf, len, cap, &ch, 1) != 0) return -1;
        }
    }
    for (size_t z = 0; z < bs * 2; z++) {
        tmp[0] = L'\\';
        if (cos_win_append_w(buf, len, cap, tmp, 1) != 0) return -1;
    }
    if (cos_win_append_w(buf, len, cap, L"\"", 1) != 0) return -1;
    return 0;
}

static int cos_ascii_ci_eq_n(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + 32);
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + 32);
        if (ca != cb) return 0;
    }
    return 1;
}

static wchar_t *cos_win_env_block(int32_t env_clear, char **envset_v, size_t nkv,
                                  char **unset_v, size_t unset_n) {
    wchar_t **items = NULL;
    size_t count = 0, cap = 0;
    int oom = 0;
    if (!env_clear) {
        LPWCH block = GetEnvironmentStringsW();
        if (!block) return NULL;
        const wchar_t *p = block;
        while (*p) {
            int wl = (int)wcslen(p);
            int need = WideCharToMultiByte(CP_UTF8, 0, p, wl, NULL, 0, NULL, NULL);
            char *u8 = NULL;
            if (need >= 0) {
                u8 = (char *)malloc((size_t)need + 1);
                if (!u8) {
                    oom = 1;
                } else {
                    if (need > 0) WideCharToMultiByte(CP_UTF8, 0, p, wl, u8, need, NULL, NULL);
                    u8[need] = 0;
                }
            } else {
                oom = 1;
            }
            if (oom) break;
            const char *eq = strchr(u8, '=');
            size_t keylen = eq ? (size_t)(eq - u8) : (size_t)need;
            int drop = 0;
            for (size_t i = 0; i < unset_n && !drop; i++) {
                if (strlen(unset_v[i]) == keylen && cos_ascii_ci_eq_n(u8, unset_v[i], keylen)) drop = 1;
            }
            for (size_t i = 0; i < nkv && !drop; i++) {
                const char *k = envset_v[i * 2];
                if (strlen(k) == keylen && cos_ascii_ci_eq_n(u8, k, keylen)) drop = 1;
            }
            free(u8);
            if (!drop) {
                if (count == cap) {
                    size_t nc = cap ? cap * 2 : 32;
                    wchar_t **ni = (wchar_t **)realloc(items, nc * sizeof(wchar_t *));
                    if (!ni) {
                        oom = 1;
                        break;
                    }
                    items = ni;
                    cap = nc;
                }
                wchar_t *copy = (wchar_t *)malloc(((size_t)wl + 1) * sizeof(wchar_t));
                if (!copy) {
                    oom = 1;
                    break;
                }
                memcpy(copy, p, ((size_t)wl + 1) * sizeof(wchar_t));
                items[count++] = copy;
            }
            p += wl + 1;
        }
        FreeEnvironmentStringsW(block);
    }
    for (size_t i = 0; i < nkv && !oom; i++) {
        const char *k = envset_v[i * 2];
        const char *v = envset_v[i * 2 + 1];
        size_t kl = strlen(k), vl = strlen(v);
        int dup_later = 0;
        for (size_t j = i + 1; j < nkv && !dup_later; j++) {
            const char *k2 = envset_v[j * 2];
            if (strlen(k2) == kl && cos_ascii_ci_eq_n(k, k2, kl)) dup_later = 1;
        }
        if (dup_later) continue;
        char *kv = (char *)malloc(kl + vl + 2);
        if (!kv) {
            oom = 1;
            break;
        }
        memcpy(kv, k, kl);
        kv[kl] = '=';
        memcpy(kv + kl + 1, v, vl + 1);
        wchar_t *w = NULL;
        if (cos_utf8_to_wide((const uint8_t *)kv, kl + vl + 1, &w) != 0) {
            free(kv);
            oom = 1;
            break;
        }
        free(kv);
        if (count == cap) {
            size_t nc = cap ? cap * 2 : 32;
            wchar_t **ni = (wchar_t **)realloc(items, nc * sizeof(wchar_t *));
            if (!ni) {
                free(w);
                oom = 1;
                break;
            }
            items = ni;
            cap = nc;
        }
        items[count++] = w;
    }
    if (oom) {
        for (size_t i = 0; i < count; i++) free(items[i]);
        free(items);
        return NULL;
    }
    for (size_t i = 0; i < count; i++) {
        for (size_t j = i + 1; j < count; j++) {
            if (_wcsicmp(items[j], items[i]) < 0) {
                wchar_t *tmp = items[i];
                items[i] = items[j];
                items[j] = tmp;
            }
        }
    }
    size_t total = 0;
    for (size_t i = 0; i < count; i++) total += wcslen(items[i]) + 1;
    wchar_t *block = (wchar_t *)calloc(total + 2, sizeof(wchar_t));
    if (!block) {
        for (size_t i = 0; i < count; i++) free(items[i]);
        free(items);
        return NULL;
    }
    size_t at = 0;
    for (size_t i = 0; i < count; i++) {
        size_t l = wcslen(items[i]) + 1;
        memcpy(block + at, items[i], l * sizeof(wchar_t));
        at += l;
        free(items[i]);
    }
    free(items);
    return block;
}

typedef struct cos_win_stdio {
    HANDLE child;
    int child_owned;
    cos_stream *parent;
} cos_win_stdio;

static SECURITY_ATTRIBUTES cos_inherit_sa(void) {
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = (DWORD)sizeof(sa);
    sa.lpSecurityDescriptor = NULL;
    sa.bInheritHandle = TRUE;
    return sa;
}

static int cos_win_make_temp_pair(HANDLE *child_out, HANDLE *parent_out) {
    DWORD n = GetTempPathW(0, NULL);
    if (n == 0) {
        SetLastError(ERROR_PATH_NOT_FOUND);
        return -1;
    }
    wchar_t *dir = (wchar_t *)malloc(((size_t)n + 2) * sizeof(wchar_t));
    if (!dir) {
        SetLastError(ERROR_OUTOFMEMORY);
        return -1;
    }
    DWORD got = GetTempPathW(n + 1, dir);
    if (got == 0 || got > n) {
        free(dir);
        return -1;
    }
    SECURITY_ATTRIBUTES sa = cos_inherit_sa();
    static _Atomic uint64_t seq = 0;
    for (unsigned attempt = 0;; attempt++) {
        uint64_t r = 0;
        (void)BCryptGenRandom(NULL, (unsigned char *)&r, (ULONG)sizeof(r), BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        uint64_t s = atomic_fetch_add(&seq, 1) + 1;
        wchar_t name[96];
        swprintf(name, 96, L"bac-%llx-%llx.tmp", (unsigned long long)r, (unsigned long long)s);
        size_t need = wcslen(dir) + wcslen(name) + 2;
        wchar_t *path = (wchar_t *)malloc(need * sizeof(wchar_t));
        if (!path) {
            free(dir);
            SetLastError(ERROR_OUTOFMEMORY);
            return -1;
        }
        wcscpy(path, dir);
        wcscat(path, name);
        HANDLE c = CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               &sa, CREATE_NEW,
                               FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (c == INVALID_HANDLE_VALUE) {
            DWORD e = GetLastError();
            free(path);
            if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) {
                (void)attempt;
                continue;
            }
            free(dir);
            SetLastError(e);
            return -1;
        }
        HANDLE p = CreateFileW(path, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, OPEN_EXISTING,
                               FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        DWORD pe = GetLastError();
        free(path);
        free(dir);
        if (p == INVALID_HANDLE_VALUE) {
            CloseHandle(c);
            SetLastError(pe);
            return -1;
        }
        *child_out = c;
        *parent_out = p;
        return 0;
    }
}

static int cos_win_make_input(int32_t mode, cos_win_stdio *out) {
    out->child = INVALID_HANDLE_VALUE;
    out->child_owned = 0;
    out->parent = NULL;
    SECURITY_ATTRIBUTES sa = cos_inherit_sa();
    if (mode == 0) {
        HANDLE h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) return -1;
        out->child = h;
        out->child_owned = 1;
        return 0;
    }
    if (mode == 1) {
        HANDLE r = INVALID_HANDLE_VALUE, w = INVALID_HANDLE_VALUE;
        if (!CreatePipe(&r, &w, &sa, 0)) return -1;
        SetHandleInformation(w, HANDLE_FLAG_INHERIT, 0);
        cos_stream *st = cos_stream_from_handle(w, COS_STRM_PIPE);
        if (!st) {
            CloseHandle(r);
            CloseHandle(w);
            return -1;
        }
        out->child = r;
        out->child_owned = 1;
        out->parent = st;
        return 0;
    }
    if (mode == 2) {
        HANDLE c = INVALID_HANDLE_VALUE, p = INVALID_HANDLE_VALUE;
        if (cos_win_make_temp_pair(&c, &p) != 0) return -1;
        CloseHandle(p);
        out->child = c;
        out->child_owned = 1;
        return 0;
    }
    if (mode == 5) {
        HANDLE src = GetStdHandle(STD_INPUT_HANDLE);
        HANDLE dup = INVALID_HANDLE_VALUE;
        if (src != INVALID_HANDLE_VALUE && src != NULL &&
            DuplicateHandle(GetCurrentProcess(), src, GetCurrentProcess(), &dup, 0, TRUE,
                            DUPLICATE_SAME_ACCESS)) {
            out->child = dup;
            out->child_owned = 1;
            return 0;
        }
        HANDLE h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) return -1;
        out->child = h;
        out->child_owned = 1;
        return 0;
    }
    SetLastError(ERROR_INVALID_PARAMETER);
    return -1;
}

static int cos_win_make_output(int32_t mode, const uint8_t *path, size_t path_len, cos_win_stdio *out) {
    out->child = INVALID_HANDLE_VALUE;
    out->child_owned = 0;
    out->parent = NULL;
    SECURITY_ATTRIBUTES sa = cos_inherit_sa();
    if (mode == 0) {
        HANDLE h = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) return -1;
        out->child = h;
        out->child_owned = 1;
        return 0;
    }
    if (mode == 1) {
        HANDLE r = INVALID_HANDLE_VALUE, w = INVALID_HANDLE_VALUE;
        if (!CreatePipe(&r, &w, &sa, 0)) return -1;
        SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);
        cos_stream *st = cos_stream_from_handle(r, COS_STRM_PIPE);
        if (!st) {
            CloseHandle(r);
            CloseHandle(w);
            return -1;
        }
        out->child = w;
        out->child_owned = 1;
        out->parent = st;
        return 0;
    }
    if (mode == 2) {
        HANDLE c = INVALID_HANDLE_VALUE, p = INVALID_HANDLE_VALUE;
        if (cos_win_make_temp_pair(&c, &p) != 0) return -1;
        cos_stream *st = cos_stream_from_handle(p, COS_STRM_FILE);
        if (!st) {
            CloseHandle(c);
            CloseHandle(p);
            return -1;
        }
        out->child = c;
        out->child_owned = 1;
        out->parent = st;
        return 0;
    }
    if (mode == 3 || mode == 4) {
        if (path_len == 0) {
            SetLastError(ERROR_INVALID_PARAMETER);
            return -1;
        }
        wchar_t *wp = NULL;
        if (cos_utf8_to_wide(path, path_len, &wp) != 0) return -1;
        HANDLE c = CreateFileW(wp, GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               &sa, mode == 3 ? CREATE_ALWAYS : OPEN_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL, NULL);
        if (c == INVALID_HANDLE_VALUE) {
            free(wp);
            return -1;
        }
        if (mode == 4) {
            LARGE_INTEGER li;
            li.QuadPart = 0;
            (void)SetFilePointerEx(c, li, NULL, FILE_END);
        }
        HANDLE p = CreateFileW(wp, GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        DWORD pe = GetLastError();
        free(wp);
        if (p == INVALID_HANDLE_VALUE) {
            CloseHandle(c);
            SetLastError(pe);
            return -1;
        }
        cos_stream *st = cos_stream_from_handle(p, COS_STRM_FILE);
        if (!st) {
            CloseHandle(c);
            CloseHandle(p);
            return -1;
        }
        out->child = c;
        out->child_owned = 1;
        out->parent = st;
        return 0;
    }
    if (mode == 5) {
        HANDLE src = GetStdHandle(STD_OUTPUT_HANDLE);
        HANDLE dup = INVALID_HANDLE_VALUE;
        if (src != INVALID_HANDLE_VALUE && src != NULL &&
            DuplicateHandle(GetCurrentProcess(), src, GetCurrentProcess(), &dup, 0, TRUE,
                            DUPLICATE_SAME_ACCESS)) {
            out->child = dup;
            out->child_owned = 1;
            return 0;
        }
        HANDLE h = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) return -1;
        out->child = h;
        out->child_owned = 1;
        return 0;
    }
    SetLastError(ERROR_INVALID_PARAMETER);
    return -1;
}

int64_t ba_chos_spawn(const uint8_t *prog, size_t prog_len,
                     const uint8_t *argv_bsl, size_t argv_len,
                     const uint8_t *cwd, size_t cwd_len,
                     int32_t env_clear,
                     const uint8_t *env_set_bsl, size_t env_set_len,
                     const uint8_t *env_unset_bsl, size_t env_unset_len,
                     int32_t stdin_mode, int32_t stdout_mode, int32_t stderr_mode,
                     const uint8_t *stdout_path, size_t stdout_path_len,
                     const uint8_t *stderr_path, size_t stderr_path_len,
                     int32_t new_pgrp, uint32_t *out_pid) {
    cos_clear_err();
    if (out_pid) *out_pid = 0;
    if (!out_pid) return cos_fail_i64(EINVAL);
    if (cos_wsa_ready() != 0) return -1;
    char **argv_v = NULL, *argv_st = NULL, **envset_v = NULL, *envset_st = NULL,
         **unset_v = NULL, *unset_st = NULL;
    size_t argv_n = 0, envset_n = 0, unset_n = 0;
    if (cos_bsl_parse(argv_bsl, argv_len, &argv_v, &argv_n, &argv_st) != 0 ||
        cos_bsl_parse(env_set_bsl, env_set_len, &envset_v, &envset_n, &envset_st) != 0 ||
        cos_bsl_parse(env_unset_bsl, env_unset_len, &unset_v, &unset_n, &unset_st) != 0 ||
        envset_n % 2 != 0 || prog_len == 0 || memchr(prog, 0, prog_len) != NULL) {
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(EINVAL);
    }
    wchar_t *wprog = NULL;
    if (cos_utf8_to_wide(prog, prog_len, &wprog) != 0) {
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(EINVAL);
    }
    wchar_t *cmdline = NULL;
    size_t clen = 0, ccap = 0;
    int first = 1;
    if (cos_win_append_quoted(&cmdline, &clen, &ccap, wprog, wcslen(wprog), &first) != 0) {
        free(wprog);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(ENOMEM);
    }
    int build_fail = 0;
    for (size_t i = 0; i < argv_n && !build_fail; i++) {
        wchar_t *wa = NULL;
        const char *a = argv_v[i];
        if (cos_utf8_to_wide((const uint8_t *)a, strlen(a), &wa) != 0) {
            build_fail = 1;
            break;
        }
        if (cos_win_append_quoted(&cmdline, &clen, &ccap, wa, wcslen(wa), &first) != 0) {
            build_fail = 1;
        }
        free(wa);
    }
    wchar_t *wcwd = NULL;
    if (!build_fail && cwd_len > 0) {
        if (cos_utf8_to_wide(cwd, cwd_len, &wcwd) != 0) build_fail = 1;
    }
    wchar_t *wenv = NULL;
    if (!build_fail && (env_clear || envset_n > 0 || unset_n > 0)) {
        wenv = cos_win_env_block(env_clear, envset_v, envset_n / 2, unset_v, unset_n);
        if (!wenv) build_fail = 1;
    }
    if (build_fail) {
        DWORD e = GetLastError();
        free(wprog);
        free(cmdline);
        free(wcwd);
        free(wenv);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        return cos_fail_i64(e ? (int32_t)e : ENOMEM);
    }
    cos_win_stdio inw, outw, errw;
    memset(&inw, 0, sizeof(inw));
    memset(&outw, 0, sizeof(outw));
    memset(&errw, 0, sizeof(errw));
    inw.child = INVALID_HANDLE_VALUE;
    outw.child = INVALID_HANDLE_VALUE;
    errw.child = INVALID_HANDLE_VALUE;
    int fail_e = 0;
    LPPROC_THREAD_ATTRIBUTE_LIST attr_list = NULL;
    if (cos_win_make_input(stdin_mode, &inw) != 0) {
        fail_e = (int)GetLastError();
        goto wcleanup;
    }
    if (cos_win_make_output(stdout_mode, stdout_path, stdout_path_len, &outw) != 0) {
        fail_e = (int)GetLastError();
        goto wcleanup;
    }
    if (stderr_mode == 6) {
        if (outw.parent) cos_obj_retain(&outw.parent->hdr);
        errw.parent = outw.parent;
        errw.child = outw.child;
        errw.child_owned = 0;
    } else if (cos_win_make_output(stderr_mode, stderr_path, stderr_path_len, &errw) != 0) {
        fail_e = (int)GetLastError();
        goto wcleanup;
    }
    {
        STARTUPINFOEXW si;
        PROCESS_INFORMATION pi;
        memset(&si, 0, sizeof(si));
        memset(&pi, 0, sizeof(pi));
        si.StartupInfo.cb = (DWORD)sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = inw.child != INVALID_HANDLE_VALUE ? inw.child : GetStdHandle(STD_INPUT_HANDLE);
        si.StartupInfo.hStdOutput = outw.child != INVALID_HANDLE_VALUE ? outw.child : GetStdHandle(STD_OUTPUT_HANDLE);
        si.StartupInfo.hStdError = errw.child != INVALID_HANDLE_VALUE ? errw.child : GetStdHandle(STD_ERROR_HANDLE);
        HANDLE inherit[3];
        SIZE_T inherit_n = 0;
        HANDLE stds[3];
        stds[0] = si.StartupInfo.hStdInput;
        stds[1] = si.StartupInfo.hStdOutput;
        stds[2] = si.StartupInfo.hStdError;
        for (int hi = 0; hi < 3; hi++) {
            HANDLE hh = stds[hi];
            if (hh == NULL || hh == INVALID_HANDLE_VALUE) continue;
            int seen = 0;
            for (SIZE_T hj = 0; hj < inherit_n; hj++) {
                if (inherit[hj] == hh) seen = 1;
            }
            if (!seen) inherit[inherit_n++] = hh;
        }
        DWORD creation = 0;
        if (wenv) creation |= CREATE_UNICODE_ENVIRONMENT;
        if (new_pgrp != 0) creation |= CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED;
        if (inherit_n > 0) {
            SIZE_T attr_sz = 0;
            (void)InitializeProcThreadAttributeList(NULL, 1, 0, &attr_sz);
            attr_list = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_sz);
            if (!attr_list ||
                !InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_sz)) {
                free(attr_list);
                attr_list = NULL;
                fail_e = ENOMEM;
                goto wcleanup;
            }
            if (!UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                           inherit, inherit_n * sizeof(HANDLE), NULL, NULL)) {
                DWORD ae = GetLastError();
                DeleteProcThreadAttributeList(attr_list);
                free(attr_list);
                attr_list = NULL;
                fail_e = (int)ae;
                goto wcleanup;
            }
            si.lpAttributeList = attr_list;
            creation |= EXTENDED_STARTUPINFO_PRESENT;
        }
        BOOL created = CreateProcessW(NULL, cmdline, NULL, NULL,
                                      inherit_n > 0 ? TRUE : FALSE, creation, wenv, wcwd,
                                      &si.StartupInfo, &pi);
        DWORD ce = created ? 0 : GetLastError();
        if (attr_list) {
            DeleteProcThreadAttributeList(attr_list);
            free(attr_list);
            attr_list = NULL;
        }
        if (!created) {
            fail_e = (int)ce;
            goto wcleanup;
        }
        if (inw.child_owned && inw.child != INVALID_HANDLE_VALUE) CloseHandle(inw.child);
        if (outw.child_owned && outw.child != INVALID_HANDLE_VALUE) CloseHandle(outw.child);
        if (errw.child_owned && errw.child != INVALID_HANDLE_VALUE) CloseHandle(errw.child);
        inw.child_owned = 0;
        outw.child_owned = 0;
        errw.child_owned = 0;
        HANDLE job = NULL;
        if (new_pgrp != 0) {
            DWORD je = 0;
            job = CreateJobObjectW(NULL, NULL);
            if (job) {
                JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
                memset(&jeli, 0, sizeof(jeli));
                jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli,
                                             (DWORD)sizeof(jeli)) ||
                    !AssignProcessToJobObject(job, pi.hProcess)) {
                    je = GetLastError();
                    CloseHandle(job);
                    job = NULL;
                }
            } else {
                je = GetLastError();
            }
            if (!job) {
                TerminateProcess(pi.hProcess, 1);
                WaitForSingleObject(pi.hProcess, INFINITE);
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                fail_e = je ? (int)je : ENOMEM;
                goto wcleanup;
            }
            if (ResumeThread(pi.hThread) == (DWORD)-1) {
                DWORD re = GetLastError();
                (void)TerminateJobObject(job, 1);
                WaitForSingleObject(pi.hProcess, INFINITE);
                CloseHandle(job);
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                fail_e = (int)re;
                goto wcleanup;
            }
        }
        CloseHandle(pi.hThread);
        cos_child *c = cos_child_alloc();
        if (!c) {
            if (job) {
                (void)TerminateJobObject(job, 1);
                CloseHandle(job);
            } else {
                TerminateProcess(pi.hProcess, 1);
            }
            WaitForSingleObject(pi.hProcess, INFINITE);
            CloseHandle(pi.hProcess);
            fail_e = ENOMEM;
            goto wcleanup;
        }
        c->pid = (uint32_t)pi.dwProcessId;
        c->new_pgrp = new_pgrp;
        c->proc = pi.hProcess;
        c->job = job;
        c->stdin_s = inw.parent;
        c->stdout_s = outw.parent;
        c->stderr_s = errw.parent;
        inw.parent = NULL;
        outw.parent = NULL;
        errw.parent = NULL;
        int64_t id = cos_handle_add(&c->hdr);
        if (id < 0) {
            if (c->job) (void)TerminateJobObject(c->job, 1);
            else TerminateProcess(c->proc, 1);
            WaitForSingleObject(c->proc, INFINITE);
            cos_obj_release(&c->hdr);
            fail_e = ENOMEM;
            goto wcleanup;
        }
        *out_pid = (uint32_t)pi.dwProcessId;
        free(wprog);
        free(cmdline);
        free(wcwd);
        free(wenv);
        cos_bsl_free(argv_v, argv_st);
        cos_bsl_free(envset_v, envset_st);
        cos_bsl_free(unset_v, unset_st);
        cos_clear_err();
        return id;
    }
wcleanup:
    if (attr_list) {
        DeleteProcThreadAttributeList(attr_list);
        free(attr_list);
        attr_list = NULL;
    }
    if (inw.child_owned && inw.child != INVALID_HANDLE_VALUE) CloseHandle(inw.child);
    if (outw.child_owned && outw.child != INVALID_HANDLE_VALUE) CloseHandle(outw.child);
    if (errw.child_owned && errw.child != INVALID_HANDLE_VALUE) CloseHandle(errw.child);
    cos_stream_release_ptr(&inw.parent);
    cos_stream_release_ptr(&outw.parent);
    cos_stream_release_ptr(&errw.parent);
    free(wprog);
    free(cmdline);
    free(wcwd);
    free(wenv);
    cos_bsl_free(argv_v, argv_st);
    cos_bsl_free(envset_v, envset_st);
    cos_bsl_free(unset_v, unset_st);
    return cos_fail_i64(fail_e ? fail_e : EINVAL);
}

#endif /* _WIN32 spawn */

/* =========================================================================
 * 7. Child process operations
 * ========================================================================= */
static int32_t cos_child_kill_locked(cos_child *c, int kill_group) {
    if (c->exited) return 0;
#ifdef _WIN32
    if (kill_group && c->job != NULL) {
        if (!TerminateJobObject(c->job, 1)) return cos_fail_i32((int32_t)GetLastError());
        return 0;
    }
    if (!TerminateProcess(c->proc, 1)) {
        DWORD e = GetLastError();
        if (e == ERROR_ACCESS_DENIED) return 0;
        return cos_fail_i32((int32_t)e);
    }
    return 0;
#else
    int r;
    if (kill_group && c->new_pgrp != 0) {
        r = kill(-c->pid_native, SIGKILL);
    } else {
        r = kill(c->pid_native, SIGKILL);
    }
    if (r == 0) return 0;
    if (errno == ESRCH) return 0;
    return cos_fail_i32(errno);
#endif
}

int32_t ba_chos_child_try_wait(int64_t h, int32_t *out_code) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_child *c = (cos_child *)o;
    cos_mtx_lock(&c->mtx);
    int32_t rc = 0;
    int32_t code = 0;
    if (c->exited) {
        rc = 1;
        code = c->exit_code;
    } else {
#ifdef _WIN32
        DWORD wr = WaitForSingleObject(c->proc, 0);
        if (wr == WAIT_TIMEOUT) {
            rc = 0;
        } else if (wr == WAIT_OBJECT_0) {
            DWORD ec = 0;
            if (!GetExitCodeProcess(c->proc, &ec)) {
                rc = cos_fail_i32((int32_t)GetLastError());
            } else {
                c->exited = 1;
                c->exit_code = (int32_t)ec;
                rc = 1;
                code = c->exit_code;
            }
        } else {
            rc = cos_fail_i32((int32_t)GetLastError());
        }
#else
        int st = 0;
        pid_t r = waitpid(c->pid_native, &st, WNOHANG);
        if (r == 0) {
            rc = 0;
        } else if (r < 0) {
            if (errno == ECHILD) {
                c->exited = 1;
                c->reaped = 1;
                c->exit_code = -1;
                rc = 1;
                code = -1;
            } else {
                rc = cos_fail_i32(errno);
            }
        } else {
            c->exited = 1;
            c->reaped = 1;
            if (WIFEXITED(st)) {
                code = WEXITSTATUS(st);
            } else if (WIFSIGNALED(st)) {
                code = -WTERMSIG(st);
            } else {
                code = 0;
            }
            c->exit_code = code;
            rc = 1;
        }
#endif
    }
    cos_mtx_unlock(&c->mtx);
    cos_obj_release(o);
    if (rc < 0) return -1;
    if (out_code) *out_code = code;
    return rc;
}

int32_t ba_chos_child_wait(int64_t h, int32_t *out_code) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_child *c = (cos_child *)o;
    cos_mtx_lock(&c->mtx);
    int32_t rc = 1;
    int32_t code = c->exit_code;
    if (!c->exited) {
#ifdef _WIN32
        DWORD wr = WaitForSingleObject(c->proc, INFINITE);
        if (wr != WAIT_OBJECT_0) {
            rc = cos_fail_i32((int32_t)GetLastError());
        } else {
            DWORD ec = 0;
            if (!GetExitCodeProcess(c->proc, &ec)) {
                rc = cos_fail_i32((int32_t)GetLastError());
            } else {
                c->exited = 1;
                c->exit_code = (int32_t)ec;
                code = c->exit_code;
            }
        }
#else
        int st = 0;
        pid_t r;
        for (;;) {
            r = waitpid(c->pid_native, &st, 0);
            if (r < 0 && errno == EINTR) continue;
            break;
        }
        if (r < 0) {
            if (errno == ECHILD) {
                c->exited = 1;
                c->reaped = 1;
                c->exit_code = -1;
                code = -1;
            } else {
                rc = cos_fail_i32(errno);
            }
        } else {
            c->exited = 1;
            c->reaped = 1;
            if (WIFEXITED(st)) {
                code = WEXITSTATUS(st);
            } else if (WIFSIGNALED(st)) {
                code = -WTERMSIG(st);
            } else {
                code = 0;
            }
            c->exit_code = code;
        }
#endif
    }
    cos_mtx_unlock(&c->mtx);
    cos_obj_release(o);
    if (rc < 0) return -1;
    if (out_code) *out_code = code;
    return 1;
}

int32_t ba_chos_child_kill(int64_t h, int32_t kill_group) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_child *c = (cos_child *)o;
    cos_mtx_lock(&c->mtx);
    int32_t rc = cos_child_kill_locked(c, kill_group);
    cos_mtx_unlock(&c->mtx);
    cos_obj_release(o);
    if (rc < 0) return -1;
    return cos_ok();
}

static cos_stream *cos_child_fetch_stream(cos_child *c, int which) {
    cos_stream *s = NULL;
    cos_mtx_lock(&c->mtx);
    if (which == 1) s = c->stdout_s;
    else if (which == 2) s = c->stderr_s;
    if (s) cos_obj_retain(&s->hdr);
    cos_mtx_unlock(&c->mtx);
    return s;
}

int64_t ba_chos_child_stdin_write(int64_t h, const uint8_t *data, size_t len) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i64(COS_EBADF_HANDLE);
    cos_child *c = (cos_child *)o;
    cos_mtx_lock(&c->mtx);
    cos_stream *s = c->stdin_s;
    if (s) cos_obj_retain(&s->hdr);
    cos_mtx_unlock(&c->mtx);
    cos_obj_release(o);
    if (!s) return cos_fail_i64(COS_EBADF_HANDLE);
    int32_t rc = cos_stream_write_all(s, data, len);
    cos_obj_release(&s->hdr);
    if (rc != 0) return -1;
    return (int64_t)len;
}

int32_t ba_chos_child_stdin_close(int64_t h) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_child *c = (cos_child *)o;
    cos_mtx_lock(&c->mtx);
    cos_stream *s = c->stdin_s;
    c->stdin_s = NULL;
    cos_mtx_unlock(&c->mtx);
    cos_obj_release(o);
    if (s) cos_obj_release(&s->hdr);
    return cos_ok();
}

static int32_t cos_stream_rewind(cos_stream *s) {
#ifdef _WIN32
    if (s->strm_kind == COS_STRM_FILE) {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        if (!SetFilePointerEx(s->handle, li, NULL, FILE_BEGIN)) {
            return cos_fail_i32((int32_t)GetLastError());
        }
    }
    return 0;
#else
    if (s->strm_kind != COS_STRM_SOCKET) {
        if (lseek(s->fd, 0, SEEK_SET) < 0) return cos_fail_i32(errno);
    }
    return 0;
#endif
}

int64_t ba_chos_child_read_pipe(int64_t h, int32_t which, uint8_t *out, size_t out_len, int32_t timeout_ms) {
    cos_clear_err();
    if (out_len == 0) return 0;
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i64(COS_EBADF_HANDLE);
    cos_stream *s = cos_child_fetch_stream((cos_child *)o, which);
    cos_obj_release(o);
    if (!s) return cos_fail_i64(COS_EBADF_HANDLE);
    int64_t rc = -1;
#ifdef _WIN32
    if (s->strm_kind == COS_STRM_SOCKET) {
        for (;;) {
            WSAPOLLFD pfd;
            pfd.fd = s->sock;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int wait = timeout_ms < 0 ? -1 : timeout_ms;
            int pr = WSAPoll(&pfd, 1, wait);
            if (pr > 0) {
                rc = cos_stream_read(s, out, out_len);
                break;
            }
            if (pr == 0) {
                rc = cos_fail_i64(timeout_ms == 0 ? WSAEWOULDBLOCK : WSAETIMEDOUT);
                break;
            }
            int e = WSAGetLastError();
            if (e == WSAEINTR) {
                if (cos_is_interrupted_flag()) {
                    rc = cos_fail_i64(WSAEINTR);
                    break;
                }
                continue;
            }
            rc = cos_fail_i64(e);
            break;
        }
    } else if (s->strm_kind == COS_STRM_FILE) {
        rc = cos_stream_read(s, out, out_len);
    } else {
        uint64_t deadline = 0;
        int has_deadline = 0;
        if (timeout_ms > 0) {
            deadline = cos_mono_ns() + (uint64_t)timeout_ms * 1000000ULL;
            has_deadline = 1;
        }
        for (;;) {
            if (atomic_load(&s->shut) != 0) {
                rc = 0;
                break;
            }
            DWORD avail = 0;
            if (!PeekNamedPipe(s->handle, NULL, 0, NULL, &avail, NULL)) {
                DWORD e = GetLastError();
                if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED ||
                    e == ERROR_INVALID_HANDLE) {
                    rc = 0;
                } else {
                    rc = cos_fail_i64((int32_t)e);
                }
                break;
            }
            if (avail > 0) {
                DWORD want = out_len < (size_t)avail ? (DWORD)out_len : avail;
                if (want > 0x7fffffffu) want = 0x7fffffffu;
                DWORD got = 0;
                if (!ReadFile(s->handle, out, want, &got, NULL)) {
                    DWORD e = GetLastError();
                    if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) rc = 0;
                    else rc = cos_fail_i64((int32_t)e);
                } else {
                    rc = (int64_t)got;
                }
                break;
            }
            if (timeout_ms == 0) {
                rc = cos_fail_i64(WSAEWOULDBLOCK);
                break;
            }
            if (has_deadline) {
                uint64_t now = cos_mono_ns();
                if (now >= deadline) {
                    rc = cos_fail_i64(WSAETIMEDOUT);
                    break;
                }
                uint64_t rem_ms = (deadline - now) / 1000000ULL;
                Sleep(rem_ms > 0 ? (DWORD)rem_ms : 1);
            } else {
                Sleep(1);
            }
        }
    }
#else
    if (s->strm_kind == COS_STRM_SOCKET) {
        uint64_t deadline = 0;
        if (timeout_ms > 0) {
            deadline = cos_mono_ns() + (uint64_t)timeout_ms * 1000000ULL;
        }
        for (;;) {
            int wait_ms = -1;
            if (timeout_ms >= 0) {
                if (timeout_ms == 0) {
                    wait_ms = 0;
                } else {
                    uint64_t now = cos_mono_ns();
                    if (now >= deadline) {
                        rc = cos_fail_i64(ETIMEDOUT);
                        break;
                    }
                    uint64_t rem = (deadline - now) / 1000000ULL;
                    wait_ms = rem > 0x7fffffffULL ? 0x7fffffff : (int)(rem > 0 ? rem : 1);
                }
            } else {
                wait_ms = -1;
            }
            struct pollfd pfd;
            pfd.fd = s->fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, wait_ms);
            if (pr > 0) {
                rc = cos_stream_read(s, out, out_len);
                if (rc < 0 && cos_err_is_eintr() && !cos_is_interrupted_flag()) continue;
                break;
            }
            if (pr == 0) {
                rc = cos_fail_i64(timeout_ms == 0 ? EAGAIN : ETIMEDOUT);
                break;
            }
            if (errno == EINTR) {
                if (cos_is_interrupted_flag()) {
                    rc = cos_fail_i64(EINTR);
                    break;
                }
                continue;
            }
            rc = cos_fail_i64(errno);
            break;
        }
    } else {
        rc = cos_stream_read(s, out, out_len);
    }
#endif
    cos_obj_release(&s->hdr);
    return rc;
}

int32_t ba_chos_child_read_file_all(int64_t h, int32_t which) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_stream *s = cos_child_fetch_stream((cos_child *)o, which);
    cos_obj_release(o);
    if (!s) return cos_fail_i32(COS_EBADF_HANDLE);
    if (cos_stream_rewind(s) != 0) {
        cos_obj_release(&s->hdr);
        return -1;
    }
    if (cos_tls_begin() != 0) {
        cos_obj_release(&s->hdr);
        return -1;
    }
    uint8_t buf[65536];
    int32_t rc = 0;
    for (;;) {
        int64_t r = cos_stream_read(s, buf, sizeof(buf));
        if (r > 0) {
            if (cos_tls_append(buf, (size_t)r) != 0) {
                rc = -1;
                break;
            }
        } else if (r == 0) {
            break;
        } else {
            if (cos_err_is_eintr() && !cos_is_interrupted_flag()) continue;
            rc = -1;
            break;
        }
    }
    cos_obj_release(&s->hdr);
    if (rc == 0) cos_clear_err();
    return rc;
}

int32_t ba_chos_child_read_file_head(int64_t h, int32_t which, uint64_t max_bytes) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_stream *s = cos_child_fetch_stream((cos_child *)o, which);
    cos_obj_release(o);
    if (!s) return cos_fail_i32(COS_EBADF_HANDLE);
    if (cos_stream_rewind(s) != 0) {
        cos_obj_release(&s->hdr);
        return -1;
    }
    if (cos_tls_begin() != 0) {
        cos_obj_release(&s->hdr);
        return -1;
    }
    uint8_t buf[65536];
    uint64_t got = 0;
    int32_t rc = 0;
    for (;;) {
        size_t want = sizeof(buf);
        if (max_bytes > 0) {
            if (got >= max_bytes) break;
            uint64_t rem = max_bytes - got;
            if (rem < (uint64_t)want) want = (size_t)rem;
        }
        if (want == 0) break;
        int64_t r = cos_stream_read(s, buf, want);
        if (r > 0) {
            if (cos_tls_append(buf, (size_t)r) != 0) {
                rc = -1;
                break;
            }
            got += (uint64_t)r;
        } else if (r == 0) {
            break;
        } else {
            if (cos_err_is_eintr() && !cos_is_interrupted_flag()) continue;
            rc = -1;
            break;
        }
    }
    cos_obj_release(&s->hdr);
    if (rc == 0) cos_clear_err();
    return rc;
}

static int32_t cos_child_close_impl(int64_t h, int32_t kill_if_running) {
    cos_clear_err();
    cos_obj *o = cos_handle_remove(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_child *c = (cos_child *)o;
    cos_mtx_lock(&c->mtx);
#ifdef _WIN32
    if (!kill_if_running) {
        if (c->job != NULL) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
            memset(&jeli, 0, sizeof(jeli));
            jeli.BasicLimitInformation.LimitFlags = 0;
            (void)SetInformationJobObject(c->job, JobObjectExtendedLimitInformation, &jeli,
                                          (DWORD)sizeof(jeli));
        }
    } else if (!c->exited) {
        (void)cos_child_kill_locked(c, c->new_pgrp != 0 ? 1 : 0);
        (void)WaitForSingleObject(c->proc, INFINITE);
        DWORD ec = 0;
        if (GetExitCodeProcess(c->proc, &ec)) {
            c->exited = 1;
            c->exit_code = (int32_t)ec;
        }
    }
#else
    if (!c->exited) {
        if (kill_if_running) {
            (void)cos_child_kill_locked(c, c->new_pgrp != 0 ? 1 : 0);
            int st = 0;
            while (waitpid(c->pid_native, &st, 0) < 0 && errno == EINTR) {}
            c->exited = 1;
            c->reaped = 1;
            if (WIFEXITED(st)) c->exit_code = WEXITSTATUS(st);
            else if (WIFSIGNALED(st)) c->exit_code = -WTERMSIG(st);
            else c->exit_code = 0;
        } else {
            int st = 0;
            pid_t r = waitpid(c->pid_native, &st, WNOHANG);
            if (r == c->pid_native) {
                c->exited = 1;
                c->reaped = 1;
                if (WIFEXITED(st)) c->exit_code = WEXITSTATUS(st);
                else if (WIFSIGNALED(st)) c->exit_code = -WTERMSIG(st);
                else c->exit_code = 0;
            } else if (r == 0) {
                cos_spawn_reaper(c->pid_native);
                c->reaped = 1;
            } else if (errno == ECHILD) {
                c->exited = 1;
                c->reaped = 1;
            }
        }
    } else if (!c->reaped) {
        int st = 0;
        while (waitpid(c->pid_native, &st, 0) < 0 && errno == EINTR) {}
        c->reaped = 1;
    }
#endif
    cos_mtx_unlock(&c->mtx);
    cos_obj_release(o);
    return 0;
}

void ba_chos_child_close(int64_t h, int32_t kill_if_running) {
    (void)cos_child_close_impl(h, kill_if_running);
}

void ba_chos_child_detach(int64_t h) {
    (void)cos_child_close_impl(h, 0);
}

int64_t ba_chos_child_take_stdout(int64_t h) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_CHILD);
    if (!o) return cos_fail_i64(COS_EBADF_HANDLE);
    cos_child *c = (cos_child *)o;
    cos_mtx_lock(&c->mtx);
    cos_stream *s = c->stdout_s;
    if (s) cos_obj_retain(&s->hdr);
    cos_mtx_unlock(&c->mtx);
    cos_obj_release(o);
    if (!s) return cos_fail_i64(COS_EBADF_HANDLE);
    int64_t id = cos_handle_add(&s->hdr);
    if (id < 0) {
        cos_obj_release(&s->hdr);
        return -1;
    }
    cos_clear_err();
    return id;
}

int64_t ba_chos_child_stdout_fd(int64_t h) {
    return ba_chos_child_take_stdout(h);
}

/* =========================================================================
 * 8. Signals and process inspection
 * ========================================================================= */
#ifndef _WIN32
static int32_t cos_sig_number(int32_t sig_kind) {
    switch (sig_kind) {
        case 0: return 0;
        case 1: return SIGTERM;
        case 2: return SIGKILL;
#ifdef SIGSTOP
        case 3: return SIGSTOP;
#endif
#ifdef SIGCONT
        case 4: return SIGCONT;
#endif
        default: return -1;
    }
}
#endif

int32_t ba_chos_signal_pid(uint32_t pid, int32_t sig_kind) {
    cos_clear_err();
    if (pid <= 1) return cos_fail_i32(EINVAL);
#ifdef _WIN32
    if (sig_kind < 0 || sig_kind > 4) return cos_fail_i32(EINVAL);
    if (sig_kind == 3 || sig_kind == 4) {
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snap == INVALID_HANDLE_VALUE) return cos_fail_i32((int32_t)GetLastError());
        THREADENTRY32 te;
        memset(&te, 0, sizeof(te));
        te.dwSize = (DWORD)sizeof(te);
        int found = 0;
        if (Thread32First(snap, &te)) {
            do {
                if (te.th32OwnerProcessID == pid) {
                    HANDLE th = OpenThread(THREAD_SUSPEND_RESUME, FALSE, te.th32ThreadID);
                    if (th != NULL) {
                        found = 1;
                        if (sig_kind == 3) (void)SuspendThread(th);
                        else (void)ResumeThread(th);
                        CloseHandle(th);
                    }
                }
            } while (Thread32Next(snap, &te));
        }
        CloseHandle(snap);
        if (!found) return 1;
        return cos_ok();
    }
    if (sig_kind == 0) {
        HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        if (!h) {
            DWORD e = GetLastError();
            if (e == ERROR_INVALID_PARAMETER) return 1;
            if (e == ERROR_ACCESS_DENIED) return cos_fail_i32((int32_t)e);
            return 1;
        }
        DWORD wr = WaitForSingleObject(h, 0);
        int alive = 0;
        if (wr == WAIT_TIMEOUT) {
            alive = 1;
        } else if (wr == WAIT_OBJECT_0) {
            DWORD ec = 0;
            if (GetExitCodeProcess(h, &ec) && ec == STILL_ACTIVE) alive = 1;
        }
        CloseHandle(h);
        if (alive) return cos_ok();
        return 1;
    }
    HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
    if (!h) {
        DWORD e = GetLastError();
        if (e == ERROR_INVALID_PARAMETER) return 1;
        return cos_fail_i32((int32_t)e);
    }
    if (!TerminateProcess(h, 1)) {
        DWORD e = GetLastError();
        CloseHandle(h);
        if (e == ERROR_ACCESS_DENIED) return 0;
        return cos_fail_i32((int32_t)e);
    }
    CloseHandle(h);
    return cos_ok();
#else
    int32_t sig = cos_sig_number(sig_kind);
    if (sig < 0) return cos_fail_i32(EINVAL);
    if (pid > (uint32_t)INT_MAX) return cos_fail_i32(EINVAL);
    if (kill((pid_t)pid, sig) != 0) {
        if (errno == ESRCH) return 1;
        return cos_fail_i32(errno);
    }
    return cos_ok();
#endif
}

int32_t ba_chos_signal_pgrp(uint32_t pgid, int32_t sig_kind) {
    cos_clear_err();
    if (pgid <= 1) return cos_fail_i32(EINVAL);
#ifdef _WIN32
    if (sig_kind < 0 || sig_kind > 4) return cos_fail_i32(EINVAL);
    /* Search tracked child job objects for the matching group leader pid. */
    cos_mtx_lock(&g_tbl_mtx);
    int found_job = 0;
    HANDLE job = NULL;
    for (size_t i = 0; i < g_slots_len; i++) {
        if (g_slots[i].obj != NULL && g_slots[i].obj->kind == COS_OBJ_CHILD) {
            cos_child *c = (cos_child *)g_slots[i].obj;
            if (c->pid == pgid && c->job != NULL) {
                job = c->job;
                found_job = 1;
                break;
            }
        }
    }
    if (found_job && job && (sig_kind == 1 || sig_kind == 2)) {
        BOOL ok = TerminateJobObject(job, 1);
        int err = ok ? 0 : (int)GetLastError();
        cos_mtx_unlock(&g_tbl_mtx);
        if (!ok) return cos_fail_i32(err);
        return cos_ok();
    }
    cos_mtx_unlock(&g_tbl_mtx);
    return ba_chos_signal_pid(pgid, sig_kind);
#else
    int32_t sig = cos_sig_number(sig_kind);
    if (sig < 0) return cos_fail_i32(EINVAL);
    if (pgid > (uint32_t)INT_MAX) return cos_fail_i32(EINVAL);
    if (killpg((pid_t)pgid, sig) != 0) {
        if (errno == ESRCH) return 1;
        return cos_fail_i32(errno);
    }
    return cos_ok();
#endif
}

int32_t ba_chos_proc_alive(uint32_t pid) {
    cos_clear_err();
    if (pid == 0) return 0;
#ifndef _WIN32
    if (pid > (uint32_t)INT_MAX) return 0;
#endif
#ifdef _WIN32
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) {
        DWORD e = GetLastError();
        if (e == ERROR_ACCESS_DENIED) return 1;
        return 0;
    }
    DWORD wr = WaitForSingleObject(h, 0);
    int alive = 0;
    if (wr == WAIT_TIMEOUT) {
        DWORD ec = 0;
        if (GetExitCodeProcess(h, &ec) && ec == STILL_ACTIVE) alive = 1;
    }
    CloseHandle(h);
    return alive;
#else
    if (kill((pid_t)pid, 0) != 0 && errno == ESRCH) return 0;
#if defined(__linux__)
    char path[64];
    snprintf(path, sizeof(path), "/proc/%u/stat", (unsigned)pid);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    char buf[4096];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    (void)close(fd);
    if (n <= 0) return 0;
    buf[n] = 0;
    char *rp = strrchr(buf, ')');
    if (rp && rp[1] == ' ' && rp[2] != 0) {
        char st = rp[2];
        if (st == 'Z' || st == 'X' || st == 'x') return 0;
    }
    return 1;
#elif defined(__APPLE__)
    struct proc_bsdinfo info;
    memset(&info, 0, sizeof(info));
    int r = proc_pidinfo((int)pid, PROC_PIDTBSDINFO, 0, &info, (int)sizeof(info));
    if (r > 0) {
        if (info.pbi_status == 5) return 0;
        return 1;
    }
    if (errno == EPERM) return 1;
    return 0;
#else
    return 1;
#endif
#endif
}

int64_t ba_chos_proc_fd_count(uint32_t pid) {
    cos_clear_err();
    if (pid == 0) return -1;
#ifndef _WIN32
    if (pid > (uint32_t)INT_MAX) return -1;
#endif
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return cos_fail_i64((int32_t)GetLastError());
    DWORD cnt = 0;
    BOOL ok = GetProcessHandleCount(h, &cnt);
    DWORD e = GetLastError();
    CloseHandle(h);
    if (!ok) return cos_fail_i64((int32_t)e);
    return (int64_t)cnt;
#elif defined(__linux__)
    char path[64];
    snprintf(path, sizeof(path), "/proc/%u/fd", (unsigned)pid);
    DIR *d = opendir(path);
    if (!d) return cos_fail_i64(errno);
    int64_t count = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        count++;
    }
    (void)closedir(d);
    return count;
#elif defined(__APPLE__)
    int sz = proc_pidinfo((int)pid, PROC_PIDLISTFDS, 0, NULL, 0);
    if (sz <= 0) return -2;
    void *buf = malloc((size_t)sz + 4096);
    if (!buf) return -2;
    int got = proc_pidinfo((int)pid, PROC_PIDLISTFDS, 0, buf, sz + 4096);
    free(buf);
    if (got < 0) return -2;
    return (int64_t)(got / (int)sizeof(struct proc_fdinfo));
#else
    return -2;
#endif
}

static int cos_list_push(char ***items, size_t *n, size_t *cap, const char *s) {
    if (*n == *cap) {
        size_t nc = *cap ? *cap * 2 : 16;
        char **ni = (char **)realloc(*items, nc * sizeof(char *));
        if (!ni) return -1;
        *items = ni;
        *cap = nc;
    }
    char *dup = (char *)malloc(strlen(s) + 1);
    if (!dup) return -1;
    strcpy(dup, s);
    (*items)[(*n)++] = dup;
    return 0;
}

static void cos_list_free(char **items, size_t n) {
    for (size_t i = 0; i < n; i++) free(items[i]);
    free(items);
}

int32_t ba_chos_proc_list(void) {
    cos_clear_err();
#ifdef _WIN32
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return cos_fail_i32((int32_t)GetLastError());
    char **items = NULL;
    size_t n = 0, cap = 0;
    PROCESSENTRY32W pe;
    memset(&pe, 0, sizeof(pe));
    pe.dwSize = (DWORD)sizeof(pe);
    int ok = 1;
    if (Process32FirstW(snap, &pe)) {
        do {
            char pids[32], ppids[32];
            snprintf(pids, sizeof(pids), "%u", (unsigned)pe.th32ProcessID);
            snprintf(ppids, sizeof(ppids), "%u", (unsigned)pe.th32ParentProcessID);
            char *cmd = NULL;
            HANDLE ph = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pe.th32ProcessID);
            if (ph != NULL) {
                wchar_t wpath[4096];
                DWORD wlen = (DWORD)(sizeof(wpath) / sizeof(wpath[0]));
                if (QueryFullProcessImageNameW(ph, 0, wpath, &wlen)) {
                    cmd = cos_wide_to_utf8_alloc(wpath);
                }
                CloseHandle(ph);
            }
            if (!cmd) cmd = cos_wide_to_utf8_alloc(pe.szExeFile);
            if (!cmd) {
                ok = 0;
                break;
            }
            if (cos_list_push(&items, &n, &cap, pids) != 0 ||
                cos_list_push(&items, &n, &cap, ppids) != 0 ||
                cos_list_push(&items, &n, &cap, "R") != 0 ||
                cos_list_push(&items, &n, &cap, cmd) != 0) {
                free(cmd);
                ok = 0;
                break;
            }
            free(cmd);
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    if (!ok) {
        cos_list_free(items, n);
        return -1;
    }
    if (cos_tls_set_bsl((const char **)items, n) != 0) {
        cos_list_free(items, n);
        return -1;
    }
    cos_list_free(items, n);
    cos_clear_err();
    return 0;
#elif defined(__linux__)
    DIR *d = opendir("/proc");
    if (!d) return -2;
    char **items = NULL;
    size_t n = 0, cap = 0;
    int ok = 1;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const char *name = de->d_name;
        if (name[0] < '0' || name[0] > '9') continue;
        char *endp = NULL;
        unsigned long pid = strtoul(name, &endp, 10);
        if (!endp || *endp != 0 || pid == 0) continue;
        char path[96];
        snprintf(path, sizeof(path), "/proc/%lu/stat", pid);
        int fd = open(path, O_RDONLY);
        if (fd < 0) continue;
        char statbuf[4096];
        ssize_t sn = read(fd, statbuf, sizeof(statbuf) - 1);
        (void)close(fd);
        if (sn <= 0) continue;
        statbuf[sn] = 0;
        char *lp = strchr(statbuf, '(');
        char *rp = strrchr(statbuf, ')');
        if (!lp || !rp || rp <= lp) continue;
        size_t comm_len = (size_t)(rp - lp - 1);
        char state = '?';
        unsigned long ppid = 0;
        if (rp[1] == ' ' && rp[2] != 0) {
            state = rp[2];
            const char *q = rp + 4;
            if (*q) ppid = strtoul(q, NULL, 10);
        }
        snprintf(path, sizeof(path), "/proc/%lu/cmdline", pid);
        int cfd = open(path, O_RDONLY);
        char *cmdline = NULL;
        if (cfd >= 0) {
            size_t ccap = 256, clen = 0;
            cmdline = (char *)malloc(ccap);
            if (cmdline) {
                for (;;) {
                    uint8_t chunk[4096];
                    ssize_t r = read(cfd, chunk, sizeof(chunk));
                    if (r <= 0) break;
                    if (clen + (size_t)r + 1 > ccap) {
                        size_t nc = ccap;
                        while (nc < clen + (size_t)r + 1) {
                            if (nc > SIZE_MAX / 2) {
                                nc = clen + (size_t)r + 1;
                                break;
                            }
                            nc *= 2;
                        }
                        char *nb = (char *)realloc(cmdline, nc);
                        if (!nb) break;
                        cmdline = nb;
                        ccap = nc;
                    }
                    for (ssize_t i = 0; i < r; i++) {
                        cmdline[clen++] = chunk[i] == 0 ? ' ' : (char)chunk[i];
                    }
                }
                cmdline[clen] = 0;
                while (clen > 0 && cmdline[clen - 1] == ' ') clen--;
                cmdline[clen] = 0;
            }
            (void)close(cfd);
        }
        char pidbuf[32], ppidbuf[32], statebuf[2];
        snprintf(pidbuf, sizeof(pidbuf), "%lu", pid);
        snprintf(ppidbuf, sizeof(ppidbuf), "%lu", ppid);
        statebuf[0] = state;
        statebuf[1] = 0;
        char *comm = (char *)malloc(comm_len + 1);
        if (comm) {
            memcpy(comm, lp + 1, comm_len);
            comm[comm_len] = 0;
        }
        const char *cmd = (cmdline && cmdline[0]) ? cmdline : (comm ? comm : "");
        if (cos_list_push(&items, &n, &cap, pidbuf) != 0 ||
            cos_list_push(&items, &n, &cap, ppidbuf) != 0 ||
            cos_list_push(&items, &n, &cap, statebuf) != 0 ||
            cos_list_push(&items, &n, &cap, cmd) != 0) {
            ok = 0;
        }
        free(cmdline);
        free(comm);
        if (!ok) break;
    }
    (void)closedir(d);
    if (!ok) {
        cos_list_free(items, n);
        return -1;
    }
    if (cos_tls_set_bsl((const char **)items, n) != 0) {
        cos_list_free(items, n);
        return -1;
    }
    cos_list_free(items, n);
    cos_clear_err();
    return 0;
#else
    return -2;
#endif
}

static int cos_err_is_eintr(void) {
#ifdef _WIN32
    return g_raw_err == EINTR || g_raw_err == WSAEINTR;
#else
    return g_raw_err == EINTR;
#endif
}

/* =========================================================================
 * 9. Exported error / TLS / time / random / interrupt / filesystem helpers
 * ========================================================================= */
int32_t ba_chos_last_errno(void) { return g_norm_err; }
int32_t ba_chos_last_raw_errno(void) { return g_raw_err; }

uint64_t ba_chos_err_msg(uint8_t *out, size_t out_len) {
    char tmp[512];
    cos_err_text(g_raw_err, tmp, sizeof(tmp));
    size_t l = strlen(tmp);
    if (!out || out_len == 0) return 0;
    size_t n = l < out_len ? l : out_len;
    memcpy(out, tmp, n);
    return (uint64_t)n;
}

uint64_t ba_chos_tls_len(void) {
    cos_tls *t = cos_tls_get(0);
    return t ? (uint64_t)t->len : 0;
}

uint64_t ba_chos_tls_copy(uint8_t *dst, size_t dst_len) {
    cos_tls *t = cos_tls_get(0);
    if (!t || !dst || dst_len == 0 || t->len == 0) return 0;
    size_t n = t->len < dst_len ? t->len : dst_len;
    memcpy(dst, t->data, n);
    return (uint64_t)n;
}

uint32_t ba_chos_getpid(void) {
#ifdef _WIN32
    return (uint32_t)GetCurrentProcessId();
#else
    return (uint32_t)getpid();
#endif
}

uint64_t ba_chos_mono_ns(void) { return cos_mono_ns(); }
uint64_t ba_chos_unix_ns(void) { return cos_unix_ns(); }

void ba_chos_sleep_us(uint64_t us) {
    uint64_t ns = us > UINT64_MAX / 1000ULL ? UINT64_MAX : us * 1000ULL;
    cos_sleep_ns(ns);
}

#if !defined(_WIN32) && !defined(__APPLE__)
static int32_t cos_random_urandom_fd(uint8_t *out, size_t len) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return cos_fail_i32(errno);
    size_t off = 0;
    while (off < len) {
        ssize_t r = read(fd, out + off, len - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            (void)close(fd);
            return cos_fail_i32(e);
        }
        if (r == 0) {
            (void)close(fd);
            return cos_fail_i32(EIO);
        }
        off += (size_t)r;
    }
    (void)close(fd);
    return 0;
}
#endif

int32_t ba_chos_random(uint8_t *out, size_t len) {
    cos_clear_err();
    if (len == 0) return 0;
    if (!out) return cos_fail_i32(EINVAL);
#ifdef _WIN32
    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > 0x7fffffffu) chunk = 0x7fffffffu;
        int32_t st = (int32_t)BCryptGenRandom(NULL, out + off, (ULONG)chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        if (st != 0) return cos_fail_i32(st);
        off += chunk;
    }
    return cos_ok();
#elif defined(__APPLE__)
    arc4random_buf(out, len);
    return cos_ok();
#else
    size_t off = 0;
    while (off < len) {
        ssize_t r = getrandom(out + off, len - off, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == ENOSYS) return cos_random_urandom_fd(out + off, len - off);
            return cos_fail_i32(errno);
        }
        if (r == 0) return cos_fail_i32(EIO);
        off += (size_t)r;
    }
    return cos_ok();
#endif
}

int32_t ba_chos_install_ctrlc(void) {
    cos_clear_err();
#ifdef _WIN32
    if (!SetConsoleCtrlHandler(cos_ctrl_handler, TRUE)) {
        return cos_fail_i32((int32_t)GetLastError());
    }
    return cos_ok();
#else
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = cos_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    if (sigaction(SIGINT, &sa, NULL) != 0) return cos_fail_i32(errno);
    if (sigaction(SIGTERM, &sa, NULL) != 0) return cos_fail_i32(errno);
    return cos_ok();
#endif
}

void ba_chos_interrupt(void) { atomic_store(&cos_stop_flag, 1); }
int32_t ba_chos_is_interrupted(void) { return cos_is_interrupted_flag(); }
void ba_chos_reset_interrupt(void) { atomic_store(&cos_stop_flag, 0); }

void ba_chos_ignore_sigpipe(void) {
#ifndef _WIN32
#ifdef SIGPIPE
    (void)signal(SIGPIPE, SIG_IGN);
#endif
#endif
}

int32_t ba_chos_chmod(const uint8_t *path, size_t path_len, uint32_t mode) {
    cos_clear_err();
    if (!path && path_len > 0) return cos_fail_i32(EINVAL);
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (cos_utf8_to_wide(path, path_len, &wp) != 0) return cos_fail_i32(EINVAL);
    DWORD attrs = GetFileAttributesW(wp);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError();
        free(wp);
        return cos_fail_i32((int32_t)e);
    }
    if ((mode & 0200u) == 0) attrs |= FILE_ATTRIBUTE_READONLY;
    else attrs &= ~(DWORD)FILE_ATTRIBUTE_READONLY;
    if (!SetFileAttributesW(wp, attrs)) {
        DWORD e = GetLastError();
        free(wp);
        return cos_fail_i32((int32_t)e);
    }
    free(wp);
    return cos_ok();
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, path_len, &ps) != 0) return cos_fail_i32(EINVAL);
    int rc = chmod(ps, (mode_t)mode);
    int e = errno;
    free(ps);
    if (rc != 0) return cos_fail_i32(e);
    return cos_ok();
#endif
}

int32_t ba_chos_write_private(const uint8_t *path, size_t path_len,
                             const uint8_t *data, size_t data_len,
                             uint32_t mode, int32_t do_fsync) {
    cos_clear_err();
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (cos_utf8_to_wide(path, path_len, &wp) != 0) return cos_fail_i32(EINVAL);
    HANDLE h = CreateFileW(wp, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        free(wp);
        return cos_fail_i32((int32_t)e);
    }
    free(wp);
    size_t off = 0;
    while (off < data_len) {
        size_t chunk = data_len - off;
        if (chunk > 0x7fffffffu) chunk = 0x7fffffffu;
        DWORD wrote = 0;
        if (!WriteFile(h, data + off, (DWORD)chunk, &wrote, NULL)) {
            DWORD e = GetLastError();
            CloseHandle(h);
            return cos_fail_i32((int32_t)e);
        }
        if (wrote == 0) {
            CloseHandle(h);
            return cos_fail_i32(EIO);
        }
        off += (size_t)wrote;
    }
    (void)mode;
    if (do_fsync) (void)FlushFileBuffers(h);
    CloseHandle(h);
    return cos_ok();
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, path_len, &ps) != 0) return cos_fail_i32(EINVAL);
    int fd = open(ps, O_WRONLY | O_CREAT | O_TRUNC, (mode_t)mode);
    int e = errno;
    free(ps);
    if (fd < 0) return cos_fail_i32(e);
    (void)fchmod(fd, (mode_t)mode);
    size_t off = 0;
    while (off < data_len) {
        ssize_t w = write(fd, data + off, data_len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            e = errno;
            (void)close(fd);
            return cos_fail_i32(e);
        }
        if (w == 0) {
            (void)close(fd);
            return cos_fail_i32(EIO);
        }
        off += (size_t)w;
    }
    if (do_fsync && fsync(fd) != 0) {
        e = errno;
        (void)close(fd);
        return cos_fail_i32(e);
    }
    if (close(fd) != 0) return cos_fail_i32(errno);
    return cos_ok();
#endif
}

int32_t ba_chos_mkdir_mode(const uint8_t *path, size_t path_len, uint32_t mode) {
    cos_clear_err();
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (cos_utf8_to_wide(path, path_len, &wp) != 0) return cos_fail_i32(EINVAL);
    (void)mode;
    if (!CreateDirectoryW(wp, NULL)) {
        DWORD e = GetLastError();
        free(wp);
        if (e == ERROR_ALREADY_EXISTS) return cos_fail_i32(EEXIST);
        return cos_fail_i32((int32_t)e);
    }
    free(wp);
    return cos_ok();
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, path_len, &ps) != 0) return cos_fail_i32(EINVAL);
    if (mkdir(ps, (mode_t)mode) != 0) {
        int e = errno;
        free(ps);
        return cos_fail_i32(e);
    }
    if (chmod(ps, (mode_t)mode) != 0) {
        int e = errno;
        free(ps);
        return cos_fail_i32(e);
    }
    free(ps);
    return cos_ok();
#endif
}

int32_t ba_chos_try_flock_ex(const uint8_t *path, size_t path_len) {
    cos_clear_err();
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (cos_utf8_to_wide(path, path_len, &wp) != 0) {
        cos_set_raw(EINVAL);
        return -1;
    }
    HANDLE h = CreateFileW(wp, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        if (e == ERROR_ACCESS_DENIED) {
            h = CreateFileW(wp, GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        }
    }
    free(wp);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) {
            cos_clear_err();
            return 2;
        }
        cos_set_raw((int32_t)e);
        return -1;
    }
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    if (LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
        (void)UnlockFileEx(h, 0, 1, 0, &ov);
        CloseHandle(h);
        cos_clear_err();
        return 0;
    }
    DWORD e = GetLastError();
    CloseHandle(h);
    if (e == ERROR_LOCK_VIOLATION || e == ERROR_IO_PENDING) {
        cos_clear_err();
        return 1;
    }
    cos_set_raw((int32_t)e);
    return -1;
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, path_len, &ps) != 0) {
        cos_set_raw(EINVAL);
        return -1;
    }
    int fd = open(ps, O_RDWR);
    if (fd < 0 && errno == EACCES) fd = open(ps, O_RDONLY);
    if (fd < 0) {
        int e = errno;
        free(ps);
        if (e == ENOENT || e == ENOTDIR) {
            cos_clear_err();
            return 2;
        }
        cos_set_raw(e);
        return -1;
    }
    free(ps);
    cos_set_cloexec(fd);
    if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
        cos_clear_err();
        return 0;
    }
    int e = errno;
    (void)close(fd);
    if (e == EWOULDBLOCK || e == EAGAIN) {
        cos_clear_err();
        return 1;
    }
    cos_set_raw(e);
    return -1;
#endif
}


int64_t ba_chos_flock_acquire(const uint8_t *path, size_t len) {
    cos_clear_err();
    if (!path && len > 0) return cos_fail_i64(EINVAL);
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (cos_utf8_to_wide(path, len, &wp) != 0) return cos_fail_i64(EINVAL);
    HANDLE h = CreateFileW(wp, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD ce = GetLastError();
    free(wp);
    if (h == INVALID_HANDLE_VALUE) return cos_fail_i64((int64_t)ce);
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov)) {
        DWORD e = GetLastError();
        CloseHandle(h);
        return cos_fail_i64((int64_t)e);
    }
    cos_clear_err();
    return (int64_t)(uintptr_t)h;
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, len, &ps) != 0) return cos_fail_i64(EINVAL);
    int flags = O_RDWR | O_CREAT;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    int fd = open(ps, flags, 0600);
    int e = errno;
    free(ps);
    if (fd < 0) return cos_fail_i64(e);
#ifndef O_CLOEXEC
    cos_set_cloexec(fd);
#endif
    for (;;) {
        if (flock(fd, LOCK_EX) == 0) break;
        int le = errno;
        if (le == EINTR) continue;
        (void)close(fd);
        return cos_fail_i64(le);
    }
    cos_clear_err();
    return (int64_t)fd;
#endif
}

void ba_chos_flock_release(int64_t h) {
    if (h < 0) return;
#ifdef _WIN32
    HANDLE hh = (HANDLE)(uintptr_t)h;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    (void)UnlockFileEx(hh, 0, 1, 0, &ov);
    CloseHandle(hh);
#else
    int fd = (int)h;
    (void)flock(fd, LOCK_UN);
    (void)close(fd);
#endif
}

#ifndef _WIN32
static void cos_sig_name_set(const char *name, uint8_t *out, size_t out_len, uint64_t *out_n) {
    size_t n = strlen(name);
    *out_n = (uint64_t)n;
    if (out && out_len > 0) {
        size_t cp = n < out_len ? n : out_len;
        memcpy(out, name, cp);
    }
}
#endif

uint64_t ba_chos_signal_name(int32_t sig, uint8_t *out, size_t out_len) {
#ifdef _WIN32
    (void)sig;
    (void)out;
    (void)out_len;
    return 0;
#else
    uint64_t n = 0;
    switch (sig) {
#ifdef SIGHUP
        case SIGHUP: cos_sig_name_set("SIGHUP", out, out_len, &n); return n;
#endif
#ifdef SIGINT
        case SIGINT: cos_sig_name_set("SIGINT", out, out_len, &n); return n;
#endif
#ifdef SIGQUIT
        case SIGQUIT: cos_sig_name_set("SIGQUIT", out, out_len, &n); return n;
#endif
#ifdef SIGILL
        case SIGILL: cos_sig_name_set("SIGILL", out, out_len, &n); return n;
#endif
#ifdef SIGTRAP
        case SIGTRAP: cos_sig_name_set("SIGTRAP", out, out_len, &n); return n;
#endif
#ifdef SIGABRT
        case SIGABRT: cos_sig_name_set("SIGABRT", out, out_len, &n); return n;
#endif
#ifdef SIGBUS
        case SIGBUS: cos_sig_name_set("SIGBUS", out, out_len, &n); return n;
#endif
#ifdef SIGFPE
        case SIGFPE: cos_sig_name_set("SIGFPE", out, out_len, &n); return n;
#endif
#ifdef SIGKILL
        case SIGKILL: cos_sig_name_set("SIGKILL", out, out_len, &n); return n;
#endif
#ifdef SIGUSR1
        case SIGUSR1: cos_sig_name_set("SIGUSR1", out, out_len, &n); return n;
#endif
#ifdef SIGSEGV
        case SIGSEGV: cos_sig_name_set("SIGSEGV", out, out_len, &n); return n;
#endif
#ifdef SIGUSR2
        case SIGUSR2: cos_sig_name_set("SIGUSR2", out, out_len, &n); return n;
#endif
#ifdef SIGPIPE
        case SIGPIPE: cos_sig_name_set("SIGPIPE", out, out_len, &n); return n;
#endif
#ifdef SIGALRM
        case SIGALRM: cos_sig_name_set("SIGALRM", out, out_len, &n); return n;
#endif
#ifdef SIGTERM
        case SIGTERM: cos_sig_name_set("SIGTERM", out, out_len, &n); return n;
#endif
#ifdef SIGCHLD
        case SIGCHLD: cos_sig_name_set("SIGCHLD", out, out_len, &n); return n;
#endif
#ifdef SIGCONT
        case SIGCONT: cos_sig_name_set("SIGCONT", out, out_len, &n); return n;
#endif
#ifdef SIGSTOP
        case SIGSTOP: cos_sig_name_set("SIGSTOP", out, out_len, &n); return n;
#endif
#ifdef SIGTSTP
        case SIGTSTP: cos_sig_name_set("SIGTSTP", out, out_len, &n); return n;
#endif
        default: return 0;
    }
    (void)n;
    return 0;
#endif
}

int32_t ba_chos_is_executable(const uint8_t *path, size_t path_len) {
    cos_clear_err();
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (cos_utf8_to_wide(path, path_len, &wp) != 0) return 0;
    DWORD attrs = GetFileAttributesW(wp);
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        free(wp);
        return 0;
    }
    size_t plen = wcslen(wp);
    wchar_t *pathext = NULL;
    wchar_t envbuf[4096];
    DWORD en = GetEnvironmentVariableW(L"PATHEXT", envbuf,
                                       (DWORD)(sizeof(envbuf) / sizeof(envbuf[0])));
    const wchar_t *pe = L".COM;.EXE;.BAT;.CMD";
    if (en > 0 && en < (DWORD)(sizeof(envbuf) / sizeof(envbuf[0]))) {
        envbuf[en] = 0;
        pathext = envbuf;
        pe = pathext;
    }
    int found = 0;
    const wchar_t *p = pe;
    while (*p) {
        const wchar_t *semi = wcschr(p, L';');
        size_t sl = semi ? (size_t)(semi - p) : wcslen(p);
        if (sl > 0 && plen >= sl && _wcsnicmp(wp + plen - sl, p, sl) == 0) {
            found = 1;
            break;
        }
        if (!semi) break;
        p = semi + 1;
    }
    free(wp);
    return found;
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, path_len, &ps) != 0) return 0;
    struct stat st;
    int ok = 0;
    if (stat(ps, &st) == 0 && S_ISREG(st.st_mode) && access(ps, X_OK) == 0) ok = 1;
    free(ps);
    return ok;
#endif
}

uint32_t ba_chos_cpu_count(void) {
#ifdef _WIN32
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors;
    }
    return (uint32_t)(n > 0 ? n : 1);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0) n = sysconf(_SC_NPROCESSORS_CONF);
    return (uint32_t)(n > 0 ? n : 1);
#endif
}

int32_t ba_chos_host_arch(void) { return COS_ARCH_CODE; }

/* =========================================================================
 * 10. Stream handles, UDS, TCP and UDP sockets
 * ========================================================================= */
int64_t ba_chos_uds_connect(const uint8_t *path, size_t path_len) {
    cos_clear_err();
    if (!path || path_len == 0) return cos_fail_i64(EINVAL);
    if (memchr(path, 0, path_len) != NULL) return cos_fail_i64(EINVAL);
#ifdef _WIN32
    if (path_len >= sizeof(((struct sockaddr_un *)0)->sun_path)) return cos_fail_i64(EINVAL);
    if (cos_wsa_ready() != 0) return -1;
    SOCKET s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return cos_fail_i64((int32_t)WSAGetLastError());
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    memcpy(sun.sun_path, path, path_len);
    sun.sun_path[path_len] = 0;
    if (connect(s, (struct sockaddr *)&sun, (int)sizeof(sun)) != 0) {
        int32_t e = (int32_t)WSAGetLastError();
        closesocket(s);
        return cos_fail_i64(e);
    }
    cos_stream *st = cos_stream_from_socket(s);
    if (!st) {
        closesocket(s);
        return -1;
    }
    int64_t id = cos_handle_add(&st->hdr);
    if (id < 0) {
        cos_obj_release(&st->hdr);
        return -1;
    }
    cos_clear_err();
    return id;
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, path_len, &ps) != 0) return cos_fail_i64(EINVAL);
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    socklen_t alen = 0;
#if defined(__linux__)
    if (ps[0] == '@') {
        if (path_len >= sizeof(sun.sun_path) + 1) {
            free(ps);
            return cos_fail_i64(EINVAL);
        }
        memcpy(sun.sun_path + 1, ps + 1, path_len - 1);
        alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_len);
    } else
#endif
    {
        if (path_len >= sizeof(sun.sun_path)) {
            free(ps);
            return cos_fail_i64(EINVAL);
        }
        memcpy(sun.sun_path, ps, path_len + 1);
        alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_len + 1);
    }
    free(ps);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return cos_fail_i64(errno);
    int rc = connect(fd, (struct sockaddr *)&sun, alen);
    if (rc != 0) {
        int e = errno;
        (void)close(fd);
        return cos_fail_i64(e);
    }
    cos_stream *st = cos_stream_from_fd(fd, COS_STRM_SOCKET);
    if (!st) {
        (void)close(fd);
        return -1;
    }
    int64_t id = cos_handle_add(&st->hdr);
    if (id < 0) {
        cos_obj_release(&st->hdr);
        return -1;
    }
    cos_clear_err();
    return id;
#endif
}

int32_t ba_chos_uds_set_timeouts(int64_t fd, uint64_t read_ms, uint64_t write_ms) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    int32_t rc = cos_stream_set_timeouts((cos_stream *)o, read_ms, write_ms);
    cos_obj_release(o);
    if (rc == 0) cos_clear_err();
    return rc;
}

int64_t ba_chos_fd_read(int64_t fd, uint8_t *out, size_t out_len) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i64(COS_EBADF_HANDLE);
    int64_t rc = cos_stream_read((cos_stream *)o, out, out_len);
    cos_obj_release(o);
    return rc;
}

int32_t ba_chos_fd_poll_read(int64_t fd, int32_t timeout_ms) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    int32_t rc = cos_stream_poll_read((cos_stream *)o, (int64_t)timeout_ms);
    cos_obj_release(o);
    if (rc > 0) cos_clear_err();
    return rc;
}

int32_t ba_chos_fd_write_all(int64_t fd, const uint8_t *data, size_t len) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    int32_t rc = cos_stream_write_all((cos_stream *)o, data, len);
    cos_obj_release(o);
    if (rc == 0) cos_clear_err();
    return rc;
}

int32_t ba_chos_fd_shutdown(int64_t fd) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    int32_t rc = cos_stream_shutdown((cos_stream *)o);
    cos_obj_release(o);
    return rc;
}

void ba_chos_fd_close(int64_t fd) {
    cos_obj *o = cos_handle_remove(fd, COS_OBJ_STREAM);
    if (o) cos_obj_release(o);
}

int64_t ba_chos_fd_dup(int64_t fd) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i64(COS_EBADF_HANDLE);
    int64_t id = cos_handle_add(o);
    if (id < 0) {
        cos_obj_release(o);
        return -1;
    }
    cos_clear_err();
    return id;
}

int64_t ba_chos_tcp_connect(const uint8_t *ip, size_t ip_len, uint16_t port, uint64_t timeout_ms) {
    cos_clear_err();
    if (!ip || ip_len == 0) return cos_fail_i64(EINVAL);
#ifdef _WIN32
    if (cos_wsa_ready() != 0) return -1;
    char *host = (char *)malloc(ip_len + 1);
    if (!host) return cos_fail_i64(ENOMEM);
    memcpy(host, ip, ip_len);
    host[ip_len] = 0;
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%u", (unsigned)port);
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    int gai = getaddrinfo(host, portbuf, &hints, &res);
    free(host);
    if (gai != 0 || !res) return cos_fail_i64(ENOENT);
    int64_t result = -1;
    int32_t last_e = WSAECONNREFUSED;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        SOCKET s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == INVALID_SOCKET) {
            last_e = (int32_t)WSAGetLastError();
            continue;
        }
        u_long nb = 1;
        if (ioctlsocket(s, FIONBIO, &nb) != 0) {
            last_e = (int32_t)WSAGetLastError();
            closesocket(s);
            continue;
        }
        int rc = connect(s, ai->ai_addr, (int)ai->ai_addrlen);
        int connected = 0;
        int32_t err_code = 0;
        if (rc == 0) {
            connected = 1;
        } else {
            int e = WSAGetLastError();
            if (e == WSAEWOULDBLOCK || e == WSAEINPROGRESS || e == WSAEINVAL) {
                uint64_t deadline = timeout_ms > 0 ? cos_mono_ns() + timeout_ms * 1000000ULL : 0;
                for (;;) {
                    WSAPOLLFD pfd;
                    pfd.fd = s;
                    pfd.events = POLLOUT;
                    pfd.revents = 0;
                    int wait_ms = -1;
                    if (timeout_ms > 0) {
                        uint64_t now = cos_mono_ns();
                        if (now >= deadline) {
                            err_code = WSAETIMEDOUT;
                            break;
                        }
                        uint64_t rem = (deadline - now) / 1000000ULL;
                        wait_ms = rem > 0x7fffffffULL ? 0x7fffffff : (int)(rem > 0 ? rem : 1);
                    }
                    int pr = WSAPoll(&pfd, 1, wait_ms);
                    if (pr > 0) {
                        int soerr = 0, sl = (int)sizeof(soerr);
                        if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&soerr, &sl) != 0) {
                            err_code = (int32_t)WSAGetLastError();
                        } else if (soerr != 0) {
                            err_code = (int32_t)soerr;
                        } else {
                            connected = 1;
                        }
                        break;
                    }
                    if (pr == 0) {
                        err_code = WSAETIMEDOUT;
                        break;
                    }
                    int pe2 = WSAGetLastError();
                    if (pe2 == WSAEINTR) continue;
                    err_code = (int32_t)pe2;
                    break;
                }
            } else if (e == WSAEINTR) {
                err_code = (int32_t)e;
            } else {
                err_code = (int32_t)e;
            }
        }
        u_long blk = 0;
        (void)ioctlsocket(s, FIONBIO, &blk);
        if (!connected) {
            closesocket(s);
            last_e = err_code ? err_code : WSAECONNREFUSED;
            continue;
        }
        cos_stream *st = cos_stream_from_socket(s);
        if (!st) {
            closesocket(s);
            last_e = ENOMEM;
            continue;
        }
        int64_t id = cos_handle_add(&st->hdr);
        if (id < 0) {
            cos_obj_release(&st->hdr);
            last_e = ENOMEM;
            continue;
        }
        result = id;
        break;
    }
    freeaddrinfo(res);
    if (result < 0) return cos_fail_i64(last_e);
    cos_clear_err();
    return result;
#else
    char *host = NULL;
    if (cos_dup_cstr(ip, ip_len, &host) != 0) return cos_fail_i64(EINVAL);
    char portbuf[16];
    snprintf(portbuf, sizeof(portbuf), "%u", (unsigned)port);
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    int gai = getaddrinfo(host, portbuf, &hints, &res);
    free(host);
    if (gai != 0 || !res) return cos_fail_i64(ENOENT);
    int64_t result = -1;
    int32_t last_e = ECONNREFUSED;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) {
            last_e = errno;
            continue;
        }
        cos_set_cloexec(fd);
        cos_set_nosigpipe(fd);
        int connected = 0;
        int32_t err_code = 0;
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (rc == 0) {
            connected = 1;
        } else {
            int e = errno;
            if (e == EINPROGRESS || e == EWOULDBLOCK) {
                uint64_t deadline = timeout_ms > 0 ? cos_mono_ns() + timeout_ms * 1000000ULL : 0;
                for (;;) {
                    int wait_ms = -1;
                    if (timeout_ms > 0) {
                        uint64_t now = cos_mono_ns();
                        if (now >= deadline) {
                            err_code = ETIMEDOUT;
                            break;
                        }
                        uint64_t rem = (deadline - now) / 1000000ULL;
                        wait_ms = rem > 0x7fffffffULL ? 0x7fffffff : (int)(rem > 0 ? rem : 1);
                    }
                    struct pollfd pfd;
                    pfd.fd = fd;
                    pfd.events = POLLOUT;
                    pfd.revents = 0;
                    int pr = poll(&pfd, 1, wait_ms);
                    if (pr > 0) {
                        int soerr = 0;
                        socklen_t sl = sizeof(soerr);
                        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0) {
                            err_code = errno;
                        } else if (soerr != 0) {
                            err_code = soerr;
                        } else {
                            connected = 1;
                        }
                        break;
                    }
                    if (pr == 0) {
                        err_code = ETIMEDOUT;
                        break;
                    }
                    if (errno == EINTR) continue;
                    err_code = errno;
                    break;
                }
            } else {
                err_code = e;
            }
        }
        if (fl >= 0) (void)fcntl(fd, F_SETFL, fl);
        if (!connected) {
            (void)close(fd);
            last_e = err_code ? err_code : ECONNREFUSED;
            continue;
        }
        cos_stream *st = cos_stream_from_fd(fd, COS_STRM_SOCKET);
        if (!st) {
            (void)close(fd);
            last_e = ENOMEM;
            continue;
        }
        int64_t id = cos_handle_add(&st->hdr);
        if (id < 0) {
            cos_obj_release(&st->hdr);
            last_e = ENOMEM;
            continue;
        }
        result = id;
        break;
    }
    freeaddrinfo(res);
    if (result < 0) return cos_fail_i64(last_e);
    cos_clear_err();
    return result;
#endif
}

static void cos_enlarge_udp_buffers(
#ifdef _WIN32
    SOCKET s
#else
    int fd
#endif
) {
#ifdef _WIN32
    static const int sizes[3] = {4 << 20, 2 << 20, 1 << 20};
    for (int i = 0; i < 3; i++) {
        int sz = sizes[i];
        int r1 = setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char *)&sz, (int)sizeof(sz));
        int r2 = setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char *)&sz, (int)sizeof(sz));
        if (r1 == 0 && r2 == 0) break;
    }
#else
    static const int sizes[3] = {4 << 20, 2 << 20, 1 << 20};
    for (int i = 0; i < 3; i++) {
        int sz = sizes[i];
        int r1 = setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, (socklen_t)sizeof(sz));
        int r2 = setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, (socklen_t)sizeof(sz));
        if (r1 == 0 && r2 == 0) break;
    }
#endif
}

int64_t ba_chos_udp_bind(const uint8_t *ip, size_t ip_len, uint16_t port,
                        int32_t nonblocking, int32_t buf_bytes, uint16_t *out_port) {
    cos_clear_err();
    if (out_port) *out_port = 0;
    if (!out_port) return cos_fail_i64(EINVAL);
    struct in_addr addr;
    if (ip_len == 0) {
        addr.s_addr = htonl(INADDR_ANY);
    } else {
        if (ip_len >= 64 || memchr(ip, 0, ip_len) != NULL) return cos_fail_i64(EINVAL);
        char ips[64];
        memcpy(ips, ip, ip_len);
        ips[ip_len] = 0;
        if (inet_pton(AF_INET, ips, &addr) != 1) return cos_fail_i64(EINVAL);
    }
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons(port);
    sin.sin_addr = addr;
#ifdef _WIN32
    if (cos_wsa_ready() != 0) return -1;
    SOCKET s = socket(AF_INET, SOCK_DGRAM, 0);
    if (s == INVALID_SOCKET) return cos_fail_i64((int32_t)WSAGetLastError());
    if (bind(s, (struct sockaddr *)&sin, (int)sizeof(sin)) != 0) {
        int32_t e = (int32_t)WSAGetLastError();
        closesocket(s);
        return cos_fail_i64(e);
    }
    if (buf_bytes > 0) cos_enlarge_udp_buffers(s);
    if (nonblocking != 0) {
        u_long nb = 1;
        if (ioctlsocket(s, FIONBIO, &nb) != 0) {
            int32_t e = (int32_t)WSAGetLastError();
            closesocket(s);
            return cos_fail_i64(e);
        }
    }
    struct sockaddr_in got;
    int gl = (int)sizeof(got);
    memset(&got, 0, sizeof(got));
    if (getsockname(s, (struct sockaddr *)&got, &gl) != 0) {
        int32_t e = (int32_t)WSAGetLastError();
        closesocket(s);
        return cos_fail_i64(e);
    }
    *out_port = ntohs(got.sin_port);
    cos_stream *st = cos_stream_from_socket(s);
    if (!st) {
        closesocket(s);
        return -1;
    }
    int64_t id = cos_handle_add(&st->hdr);
    if (id < 0) {
        cos_obj_release(&st->hdr);
        return -1;
    }
    cos_clear_err();
    return id;
#else
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return cos_fail_i64(errno);
    if (bind(fd, (struct sockaddr *)&sin, (socklen_t)sizeof(sin)) != 0) {
        int32_t e = errno;
        (void)close(fd);
        return cos_fail_i64(e);
    }
    if (buf_bytes > 0) cos_enlarge_udp_buffers(fd);
    if (nonblocking != 0) {
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
            int32_t e = errno;
            (void)close(fd);
            return cos_fail_i64(e);
        }
    }
    struct sockaddr_in got;
    socklen_t gl = sizeof(got);
    memset(&got, 0, sizeof(got));
    if (getsockname(fd, (struct sockaddr *)&got, &gl) != 0) {
        int32_t e = errno;
        (void)close(fd);
        return cos_fail_i64(e);
    }
    *out_port = ntohs(got.sin_port);
    cos_stream *st = cos_stream_from_fd(fd, COS_STRM_SOCKET);
    if (!st) {
        (void)close(fd);
        return -1;
    }
    int64_t id = cos_handle_add(&st->hdr);
    if (id < 0) {
        cos_obj_release(&st->hdr);
        return -1;
    }
    cos_clear_err();
    return id;
#endif
}

int64_t ba_chos_udp_send_to(int64_t fd, const uint8_t *data, size_t len,
                           uint32_t ip_be, uint16_t port) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i64(COS_EBADF_HANDLE);
    cos_stream *s = (cos_stream *)o;
    if (s->strm_kind != COS_STRM_SOCKET) {
        cos_obj_release(o);
        return cos_fail_i64(EINVAL);
    }
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons(port);
    sin.sin_addr.s_addr = htonl(ip_be);
    static const uint8_t empty = 0;
    const uint8_t *ptr = (data && len > 0) ? data : &empty;
    int64_t rc;
#ifdef _WIN32
    size_t chunk = len > 0x7fffffffu ? 0x7fffffffu : len;
    int sent = sendto(s->sock, (const char *)ptr, (int)chunk, 0,
                      (struct sockaddr *)&sin, (int)sizeof(sin));
    if (sent == SOCKET_ERROR) {
        int32_t e = (int32_t)WSAGetLastError();
        cos_obj_release(o);
        return cos_fail_i64(e);
    }
    rc = (int64_t)sent;
#else
    ssize_t sent = sendto(s->fd, ptr, len, 0, (struct sockaddr *)&sin, (socklen_t)sizeof(sin));
    if (sent < 0) rc = cos_fail_i64(errno);
    else rc = (int64_t)sent;
#endif
    cos_obj_release(o);
    return rc;
}

int64_t ba_chos_udp_recv_from(int64_t fd, uint8_t *out, size_t out_len,
                             uint32_t *out_ip_be, uint16_t *out_port) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i64(COS_EBADF_HANDLE);
    cos_stream *s = (cos_stream *)o;
    if (s->strm_kind != COS_STRM_SOCKET) {
        cos_obj_release(o);
        return cos_fail_i64(EINVAL);
    }
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    int64_t rc = -1;
#ifdef _WIN32
    int sl = (int)sizeof(sin);
    int want = out_len > 0x7fffffffu ? 0x7fffffff : (int)out_len;
    int r = recvfrom(s->sock, (char *)out, want, 0, (struct sockaddr *)&sin, &sl);
    if (r == SOCKET_ERROR) {
        rc = cos_fail_i64((int32_t)WSAGetLastError());
    } else {
        rc = (int64_t)r;
    }
#else
    socklen_t sl = sizeof(sin);
    ssize_t r = recvfrom(s->fd, out, out_len, 0, (struct sockaddr *)&sin, &sl);
    if (r < 0) rc = cos_fail_i64(errno);
    else rc = (int64_t)r;
#endif
    if (rc >= 0) {
        if (out_ip_be) *out_ip_be = ntohl(sin.sin_addr.s_addr);
        if (out_port) *out_port = ntohs(sin.sin_port);
    }
    cos_obj_release(o);
    return rc;
}

int32_t ba_chos_udp_set_read_timeout(int64_t fd, uint64_t ms) {
    cos_clear_err();
    cos_obj *o = cos_handle_lookup(fd, COS_OBJ_STREAM);
    if (!o) return cos_fail_i32(COS_EBADF_HANDLE);
    cos_stream *s = (cos_stream *)o;
    int32_t rc = -1;
    if (s->strm_kind != COS_STRM_SOCKET) {
        rc = cos_fail_i32(EINVAL);
    } else {
#ifdef _WIN32
        DWORD val = ms > 0xffffffffULL ? 0xffffffffUL : (DWORD)ms;
        if (setsockopt(s->sock, SOL_SOCKET, SO_RCVTIMEO, (const char *)&val, (int)sizeof(val)) != 0) {
            rc = cos_fail_i32((int32_t)WSAGetLastError());
        } else {
            rc = 0;
        }
#else
        struct timeval tv;
        tv.tv_sec = (time_t)(ms / 1000);
        tv.tv_usec = (suseconds_t)((ms % 1000) * 1000);
        if (setsockopt(s->fd, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv)) != 0) {
            rc = cos_fail_i32(errno);
        } else {
            rc = 0;
        }
#endif
    }
    cos_obj_release(o);
    if (rc == 0) cos_clear_err();
    return rc;
}

void ba_chos_udp_close(int64_t fd) {
    cos_obj *o = cos_handle_remove(fd, COS_OBJ_STREAM);
    if (o) cos_obj_release(o);
}

/* =========================================================================
 * 11. UDP delay / bandwidth shaper proxy
 * ========================================================================= */
typedef struct cos_qpkt {
    uint64_t deliver_at;
    int slot;
    struct sockaddr_in client;
    uint8_t *payload;
    size_t len;
} cos_qpkt;

typedef struct cos_pktq {
    cos_qpkt *items;
    size_t cap;
    size_t head;
    size_t len;
} cos_pktq;

static int cos_pktq_push(cos_pktq *q, cos_qpkt pkt) {
    if (q->head + q->len == q->cap) {
        if (q->head > 0) {
            if (q->len > 0) {
                memmove(q->items, q->items + q->head, q->len * sizeof(cos_qpkt));
            }
            q->head = 0;
        }
        if (q->len == q->cap) {
            size_t nc = q->cap ? q->cap * 2 : 64;
            cos_qpkt *ni = (cos_qpkt *)realloc(q->items, nc * sizeof(cos_qpkt));
            if (!ni) return -1;
            q->items = ni;
            q->cap = nc;
        }
    }
    q->items[q->head + q->len] = pkt;
    q->len++;
    return 0;
}

static int cos_pktq_pop(cos_pktq *q, cos_qpkt *out) {
    if (q->len == 0) return 0;
    *out = q->items[q->head];
    q->head++;
    q->len--;
    if (q->len == 0) q->head = 0;
    return 1;
}

static void cos_pktq_free(cos_pktq *q) {
    if (q->items) {
        for (size_t i = 0; i < q->len; i++) free(q->items[q->head + i].payload);
        free(q->items);
    }
    q->items = NULL;
    q->cap = 0;
    q->head = 0;
    q->len = 0;
}

typedef struct cos_proxy {
    cos_obj hdr;
    cos_mutex mtx;
    int thread_started;
#ifdef _WIN32
    HANDLE tid;
    SOCKET front_sock;
    SOCKET pool_sock[4];
#else
    pthread_t tid;
    int front_fd;
    int pool_fd[4];
#endif
    struct sockaddr_in target;
    uint16_t front_port;
    uint16_t up_ports[4];
    uint64_t one_way_ns;
    uint64_t uplink_bps;
    _Atomic uint64_t loss_permille;
    _Atomic uint64_t jitter_us;
    _Atomic int32_t cut;
    _Atomic uint64_t dropped;
    _Atomic uint64_t pkts_up;
    _Atomic uint64_t pkts_down;
    _Atomic uint64_t bytes_up;
    _Atomic uint64_t bytes_down;
    _Atomic int32_t stop;
} cos_proxy;

typedef struct cos_proxy_client {
    struct sockaddr_in addr;
    int slot;
} cos_proxy_client;

static uint64_t cos_next_rng(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static int cos_proxy_should_drop(cos_proxy *p, uint64_t *rng) {
    if (atomic_load(&p->cut) != 0) {
        atomic_fetch_add(&p->dropped, 1);
        return 1;
    }
    uint64_t loss = atomic_load(&p->loss_permille);
    if (loss > 0 && (cos_next_rng(rng) % 1000ULL) < loss) {
        atomic_fetch_add(&p->dropped, 1);
        return 1;
    }
    return 0;
}

static uint64_t cos_proxy_sample_jitter(cos_proxy *p, uint64_t *rng) {
    uint64_t max_us = atomic_load(&p->jitter_us);
    if (max_us == 0) return 0;
    uint64_t v;
    if (max_us == UINT64_MAX) v = cos_next_rng(rng);
    else v = cos_next_rng(rng) % (max_us + 1ULL);
    if (v > UINT64_MAX / 1000ULL) return UINT64_MAX;
    return v * 1000ULL;
}

static int cos_proxy_same_client(const struct sockaddr_in *a, const struct sockaddr_in *b) {
    return a->sin_addr.s_addr == b->sin_addr.s_addr && a->sin_port == b->sin_port;
}

#ifdef _WIN32
static DWORD WINAPI cos_proxy_thread_main(LPVOID raw)
#else
static void *cos_proxy_thread_main(void *raw)
#endif
{
    cos_proxy *p = (cos_proxy *)raw;
    cos_proxy_client *clients = NULL;
    size_t clients_n = 0, clients_cap = 0;
    struct sockaddr_in slot_client[4];
    int slot_valid[4];
    memset(slot_client, 0, sizeof(slot_client));
    memset(slot_valid, 0, sizeof(slot_valid));
    uint64_t next_slot = 0;
    cos_pktq up_q, down_q;
    memset(&up_q, 0, sizeof(up_q));
    memset(&down_q, 0, sizeof(down_q));
    uint64_t next_uplink_slot = cos_mono_ns();
    uint64_t rng = 0x517cc1b727220a95ULL;
    uint8_t *buf = (uint8_t *)malloc(65536);
    if (!buf) goto done;
    while (atomic_load(&p->stop) == 0) {
        int did_work = 0;
        uint64_t now = cos_mono_ns();
        for (;;) {
            struct sockaddr_in from;
            memset(&from, 0, sizeof(from));
            int64_t r;
#ifdef _WIN32
            int fl = (int)sizeof(from);
            int got = recvfrom(p->front_sock, (char *)buf, 65536, 0, (struct sockaddr *)&from, &fl);
            if (got == SOCKET_ERROR) break;
            r = (int64_t)got;
#else
            socklen_t fl = sizeof(from);
            ssize_t got = recvfrom(p->front_fd, buf, 65536, 0, (struct sockaddr *)&from, &fl);
            if (got < 0) break;
            r = (int64_t)got;
#endif
            did_work = 1;
            int slot = -1;
            for (size_t i = 0; i < clients_n; i++) {
                if (cos_proxy_same_client(&clients[i].addr, &from)) {
                    slot = clients[i].slot;
                    break;
                }
            }
            if (slot < 0) {
                int chosen = (int)(next_slot % 4ULL);
                next_slot++;
                if (clients_n == clients_cap) {
                    size_t nc = clients_cap ? clients_cap * 2 : 16;
                    cos_proxy_client *ni = (cos_proxy_client *)realloc(clients, nc * sizeof(cos_proxy_client));
                    if (!ni) {
                        atomic_fetch_add(&p->dropped, 1);
                        continue;
                    }
                    clients = ni;
                    clients_cap = nc;
                }
                clients[clients_n].addr = from;
                clients[clients_n].slot = chosen;
                clients_n++;
                slot = chosen;
            }
            slot_client[slot] = from;
            slot_valid[slot] = 1;
            if (cos_proxy_should_drop(p, &rng)) continue;
            uint64_t base_ready = cos_mono_ns() + p->one_way_ns + cos_proxy_sample_jitter(p, &rng);
            uint64_t deliver = base_ready;
            if (p->uplink_bps > 0) {
                uint64_t serial_ns = ((uint64_t)r * 1000000000ULL) / p->uplink_bps;
                uint64_t start = next_uplink_slot > base_ready ? next_uplink_slot : base_ready;
                next_uplink_slot = start + serial_ns;
                deliver = next_uplink_slot;
            }
            size_t plen = (size_t)r;
            uint8_t *copy = (uint8_t *)malloc(plen ? plen : 1);
            if (!copy) {
                atomic_fetch_add(&p->dropped, 1);
                continue;
            }
            if (plen > 0) memcpy(copy, buf, plen);
            cos_qpkt qp;
            memset(&qp, 0, sizeof(qp));
            qp.deliver_at = deliver;
            qp.slot = slot;
            qp.client = from;
            qp.payload = copy;
            qp.len = plen;
            if (cos_pktq_push(&up_q, qp) != 0) {
                free(copy);
                atomic_fetch_add(&p->dropped, 1);
            }
        }
        for (int slot = 0; slot < 4; slot++) {
            for (;;) {
                int64_t r;
#ifdef _WIN32
                int got = recv(p->pool_sock[slot], (char *)buf, 65536, 0);
                if (got == SOCKET_ERROR) break;
                r = (int64_t)got;
#else
                ssize_t got = recv(p->pool_fd[slot], buf, 65536, 0);
                if (got < 0) break;
                r = (int64_t)got;
#endif
                did_work = 1;
                if (!slot_valid[slot]) continue;
                if (cos_proxy_should_drop(p, &rng)) continue;
                uint64_t deliver = cos_mono_ns() + p->one_way_ns + cos_proxy_sample_jitter(p, &rng);
                size_t plen = (size_t)r;
                uint8_t *copy = (uint8_t *)malloc(plen ? plen : 1);
                if (!copy) {
                    atomic_fetch_add(&p->dropped, 1);
                    continue;
                }
                if (plen > 0) memcpy(copy, buf, plen);
                cos_qpkt qp;
                memset(&qp, 0, sizeof(qp));
                qp.deliver_at = deliver;
                qp.slot = slot;
                qp.client = slot_client[slot];
                qp.payload = copy;
                qp.len = plen;
                if (cos_pktq_push(&down_q, qp) != 0) {
                    free(copy);
                    atomic_fetch_add(&p->dropped, 1);
                }
            }
        }
        uint64_t dispatch_now = cos_mono_ns();
        for (;;) {
            if (up_q.len == 0) break;
            cos_qpkt *front = &up_q.items[up_q.head];
            if (front->deliver_at > dispatch_now) break;
            cos_qpkt pkt;
            (void)cos_pktq_pop(&up_q, &pkt);
            int ok;
#ifdef _WIN32
            int sent = send(p->pool_sock[pkt.slot], (const char *)pkt.payload, (int)pkt.len, 0);
            ok = sent != SOCKET_ERROR;
#else
            int flags = 0;
#if defined(MSG_NOSIGNAL)
            flags = MSG_NOSIGNAL;
#endif
            ssize_t sent = send(p->pool_fd[pkt.slot], pkt.payload, pkt.len, flags);
            ok = sent >= 0;
#endif
            if (ok) {
                atomic_fetch_add(&p->pkts_up, 1);
                atomic_fetch_add(&p->bytes_up, (uint64_t)pkt.len);
                did_work = 1;
            }
            free(pkt.payload);
        }
        for (;;) {
            if (down_q.len == 0) break;
            cos_qpkt *front = &down_q.items[down_q.head];
            if (front->deliver_at > dispatch_now) break;
            cos_qpkt pkt;
            (void)cos_pktq_pop(&down_q, &pkt);
            int ok;
#ifdef _WIN32
            int sent = sendto(p->front_sock, (const char *)pkt.payload, (int)pkt.len, 0,
                              (struct sockaddr *)&pkt.client, (int)sizeof(pkt.client));
            ok = sent != SOCKET_ERROR;
#else
            ssize_t sent = sendto(p->front_fd, pkt.payload, pkt.len, 0,
                                  (struct sockaddr *)&pkt.client, (socklen_t)sizeof(pkt.client));
            ok = sent >= 0;
#endif
            if (ok) {
                atomic_fetch_add(&p->pkts_down, 1);
                atomic_fetch_add(&p->bytes_down, (uint64_t)pkt.len);
                did_work = 1;
            }
            free(pkt.payload);
        }
        if (!did_work) {
            uint64_t sleep_ns = 250000ULL;
            const cos_qpkt *nxt = NULL;
            if (up_q.len > 0) nxt = &up_q.items[up_q.head];
            if (down_q.len > 0) {
                const cos_qpkt *d = &down_q.items[down_q.head];
                if (!nxt || d->deliver_at < nxt->deliver_at) nxt = d;
            }
            if (nxt) {
                if (nxt->deliver_at > now) {
                    uint64_t rem = nxt->deliver_at - now;
                    if (rem < sleep_ns) sleep_ns = rem;
                } else {
                    sleep_ns = 0;
                }
            }
            if (sleep_ns > 0) cos_sleep_ns(sleep_ns);
        }
    }
done:
    free(buf);
    free(clients);
    cos_pktq_free(&up_q);
    cos_pktq_free(&down_q);
    return 0;
}

static void cos_proxy_stop_thread(cos_proxy *p) {
    atomic_store(&p->stop, 1);
    cos_mtx_lock(&p->mtx);
    int started = p->thread_started;
    p->thread_started = 0;
#ifdef _WIN32
    HANDLE tid = p->tid;
#else
    pthread_t tid = p->tid;
#endif
    cos_mtx_unlock(&p->mtx);
    if (!started) return;
#ifdef _WIN32
    WaitForSingleObject(tid, INFINITE);
    CloseHandle(tid);
#else
    (void)pthread_join(tid, NULL);
#endif
}

static void cos_proxy_destroy(cos_obj *o) {
    cos_proxy *p = (cos_proxy *)o;
    cos_proxy_stop_thread(p);
#ifdef _WIN32
    if (p->front_sock != INVALID_SOCKET) closesocket(p->front_sock);
    for (int i = 0; i < 4; i++) {
        if (p->pool_sock[i] != INVALID_SOCKET) closesocket(p->pool_sock[i]);
    }
#else
    if (p->front_fd >= 0) (void)close(p->front_fd);
    for (int i = 0; i < 4; i++) {
        if (p->pool_fd[i] >= 0) (void)close(p->pool_fd[i]);
    }
#endif
    cos_mtx_destroy(&p->mtx);
    free(p);
}

int64_t ba_chos_udp_proxy_start(uint32_t target_ip_be, uint16_t target_port,
                               uint64_t one_way_us, uint64_t uplink_bps,
                               uint16_t *out_port, uint16_t *out_up_ports, size_t out_up_len) {
    cos_clear_err();
    if (out_port) *out_port = 0;
    if (!out_port || !out_up_ports || out_up_len < 4) return cos_fail_i64(EINVAL);
    for (int i = 0; i < 4; i++) out_up_ports[i] = 0;
#ifdef _WIN32
    if (cos_wsa_ready() != 0) return -1;
#endif
    cos_proxy *p = (cos_proxy *)calloc(1, sizeof(cos_proxy));
    if (!p) return cos_fail_i64(ENOMEM);
    p->hdr.kind = COS_OBJ_PROXY;
    atomic_init(&p->hdr.refs, 1);
    cos_mtx_init(&p->mtx);
    atomic_init(&p->loss_permille, 0);
    atomic_init(&p->jitter_us, 0);
    atomic_init(&p->cut, 0);
    atomic_init(&p->dropped, 0);
    atomic_init(&p->pkts_up, 0);
    atomic_init(&p->pkts_down, 0);
    atomic_init(&p->bytes_up, 0);
    atomic_init(&p->bytes_down, 0);
    atomic_init(&p->stop, 0);
#ifdef _WIN32
    p->front_sock = INVALID_SOCKET;
    for (int i = 0; i < 4; i++) p->pool_sock[i] = INVALID_SOCKET;
#else
    p->front_fd = -1;
    for (int i = 0; i < 4; i++) p->pool_fd[i] = -1;
#endif
    p->one_way_ns = one_way_us > UINT64_MAX / 1000ULL ? UINT64_MAX : one_way_us * 1000ULL;
    p->uplink_bps = uplink_bps;
    memset(&p->target, 0, sizeof(p->target));
    p->target.sin_family = AF_INET;
    p->target.sin_port = htons(target_port);
    p->target.sin_addr.s_addr = htonl(target_ip_be);
    struct sockaddr_in local;
    memset(&local, 0, sizeof(local));
    local.sin_family = AF_INET;
    local.sin_port = 0;
    local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
#ifdef _WIN32
    p->front_sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (p->front_sock == INVALID_SOCKET) {
        cos_fail_i64((int32_t)WSAGetLastError());
        cos_obj_release(&p->hdr);
        return -1;
    }
    if (bind(p->front_sock, (struct sockaddr *)&local, (int)sizeof(local)) != 0) {
        cos_fail_i64((int32_t)WSAGetLastError());
        cos_obj_release(&p->hdr);
        return -1;
    }
    cos_enlarge_udp_buffers(p->front_sock);
    {
        u_long nb = 1;
        if (ioctlsocket(p->front_sock, FIONBIO, &nb) != 0) {
            cos_fail_i64((int32_t)WSAGetLastError());
            cos_obj_release(&p->hdr);
            return -1;
        }
    }
    {
        struct sockaddr_in got;
        int gl = (int)sizeof(got);
        memset(&got, 0, sizeof(got));
        if (getsockname(p->front_sock, (struct sockaddr *)&got, &gl) != 0) {
            cos_fail_i64((int32_t)WSAGetLastError());
            cos_obj_release(&p->hdr);
            return -1;
        }
        p->front_port = ntohs(got.sin_port);
    }
    for (int i = 0; i < 4; i++) {
        SOCKET s = socket(AF_INET, SOCK_DGRAM, 0);
        if (s == INVALID_SOCKET) {
            cos_fail_i64((int32_t)WSAGetLastError());
            cos_obj_release(&p->hdr);
            return -1;
        }
        p->pool_sock[i] = s;
        if (bind(s, (struct sockaddr *)&local, (int)sizeof(local)) != 0) {
            cos_fail_i64((int32_t)WSAGetLastError());
            cos_obj_release(&p->hdr);
            return -1;
        }
        cos_enlarge_udp_buffers(s);
        {
            u_long nb = 1;
            if (ioctlsocket(s, FIONBIO, &nb) != 0) {
                cos_fail_i64((int32_t)WSAGetLastError());
                cos_obj_release(&p->hdr);
                return -1;
            }
        }
        if (connect(s, (struct sockaddr *)&p->target, (int)sizeof(p->target)) != 0) {
            cos_fail_i64((int32_t)WSAGetLastError());
            cos_obj_release(&p->hdr);
            return -1;
        }
        {
            struct sockaddr_in got;
            int gl = (int)sizeof(got);
            memset(&got, 0, sizeof(got));
            if (getsockname(s, (struct sockaddr *)&got, &gl) != 0) {
                cos_fail_i64((int32_t)WSAGetLastError());
                cos_obj_release(&p->hdr);
                return -1;
            }
            p->up_ports[i] = ntohs(got.sin_port);
        }
    }
    p->tid = CreateThread(NULL, 0, cos_proxy_thread_main, p, 0, NULL);
    if (!p->tid) {
        cos_fail_i64((int32_t)GetLastError());
        cos_obj_release(&p->hdr);
        return -1;
    }
    p->thread_started = 1;
#else
    p->front_fd = cos_open_socket(AF_INET, SOCK_DGRAM, 0);
    if (p->front_fd < 0) {
        cos_fail_i64(errno);
        cos_obj_release(&p->hdr);
        return -1;
    }
    if (bind(p->front_fd, (struct sockaddr *)&local, (socklen_t)sizeof(local)) != 0) {
        cos_fail_i64(errno);
        cos_obj_release(&p->hdr);
        return -1;
    }
    cos_enlarge_udp_buffers(p->front_fd);
    {
        int fl = fcntl(p->front_fd, F_GETFL, 0);
        if (fl < 0 || fcntl(p->front_fd, F_SETFL, fl | O_NONBLOCK) != 0) {
            cos_fail_i64(errno);
            cos_obj_release(&p->hdr);
            return -1;
        }
    }
    {
        struct sockaddr_in got;
        socklen_t gl = sizeof(got);
        memset(&got, 0, sizeof(got));
        if (getsockname(p->front_fd, (struct sockaddr *)&got, &gl) != 0) {
            cos_fail_i64(errno);
            cos_obj_release(&p->hdr);
            return -1;
        }
        p->front_port = ntohs(got.sin_port);
    }
    for (int i = 0; i < 4; i++) {
        int fd = cos_open_socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) {
            cos_fail_i64(errno);
            cos_obj_release(&p->hdr);
            return -1;
        }
        p->pool_fd[i] = fd;
        if (bind(fd, (struct sockaddr *)&local, (socklen_t)sizeof(local)) != 0) {
            cos_fail_i64(errno);
            cos_obj_release(&p->hdr);
            return -1;
        }
        cos_enlarge_udp_buffers(fd);
        {
            int fl = fcntl(fd, F_GETFL, 0);
            if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
                cos_fail_i64(errno);
                cos_obj_release(&p->hdr);
                return -1;
            }
        }
        if (connect(fd, (struct sockaddr *)&p->target, (socklen_t)sizeof(p->target)) != 0) {
            cos_fail_i64(errno);
            cos_obj_release(&p->hdr);
            return -1;
        }
        {
            struct sockaddr_in got;
            socklen_t gl = sizeof(got);
            memset(&got, 0, sizeof(got));
            if (getsockname(fd, (struct sockaddr *)&got, &gl) != 0) {
                cos_fail_i64(errno);
                cos_obj_release(&p->hdr);
                return -1;
            }
            p->up_ports[i] = ntohs(got.sin_port);
        }
    }
    if (pthread_create(&p->tid, NULL, cos_proxy_thread_main, p) != 0) {
        cos_fail_i64(ENOMEM);
        cos_obj_release(&p->hdr);
        return -1;
    }
    p->thread_started = 1;
#endif
    int64_t id = cos_handle_add(&p->hdr);
    if (id < 0) {
        cos_obj_release(&p->hdr);
        return -1;
    }
    *out_port = p->front_port;
    for (int i = 0; i < 4; i++) out_up_ports[i] = p->up_ports[i];
    cos_clear_err();
    return id;
}

void ba_chos_udp_proxy_set_loss(int64_t h, uint64_t permille) {
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_PROXY);
    if (!o) return;
    cos_proxy *p = (cos_proxy *)o;
    atomic_store(&p->loss_permille, permille > 1000ULL ? 1000ULL : permille);
    cos_obj_release(o);
}

void ba_chos_udp_proxy_set_jitter(int64_t h, uint64_t jitter_us) {
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_PROXY);
    if (!o) return;
    cos_proxy *p = (cos_proxy *)o;
    atomic_store(&p->jitter_us, jitter_us);
    cos_obj_release(o);
}

void ba_chos_udp_proxy_set_cut(int64_t h, int32_t cut) {
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_PROXY);
    if (!o) return;
    cos_proxy *p = (cos_proxy *)o;
    atomic_store(&p->cut, cut != 0 ? 1 : 0);
    cos_obj_release(o);
}

void ba_chos_udp_proxy_stats(int64_t h, uint64_t *out, size_t out_len) {
    if (!out) return;
    for (size_t i = 0; i < out_len; i++) out[i] = 0;
    cos_obj *o = cos_handle_lookup(h, COS_OBJ_PROXY);
    if (!o) return;
    cos_proxy *p = (cos_proxy *)o;
    if (out_len >= 1) out[0] = atomic_load(&p->pkts_up);
    if (out_len >= 2) out[1] = atomic_load(&p->pkts_down);
    if (out_len >= 3) out[2] = atomic_load(&p->bytes_up);
    if (out_len >= 4) out[3] = atomic_load(&p->bytes_down);
    if (out_len >= 5) out[4] = atomic_load(&p->dropped);
    cos_obj_release(o);
}

void ba_chos_udp_proxy_stop(int64_t h) {
    cos_obj *o = cos_handle_remove(h, COS_OBJ_PROXY);
    if (!o) return;
    cos_proxy_stop_thread((cos_proxy *)o);
    cos_obj_release(o);
}

/* =========================================================================
 * 12. Loopback HTTP server
 * ========================================================================= */
typedef struct cos_http {
    cos_obj hdr;
    cos_mutex mtx;
    int thread_started;
#ifdef _WIN32
    HANDLE tid;
    SOCKET lsock;
    SOCKET active_sock;
#else
    pthread_t tid;
    int lfd;
    int active_fd;
#endif
    uint16_t port;
    uint8_t *route;
    size_t route_len;
    uint8_t *body;
    size_t body_len;
    uint8_t *gets_file;
    size_t gets_file_len;
    _Atomic int stop;
    _Atomic uint64_t gets;
} cos_http;

static void cos_http_self_connect(uint16_t port);

static void cos_http_stop_thread(cos_http *h) {
    atomic_store(&h->stop, 1);
    cos_mtx_lock(&h->mtx);
    int started = h->thread_started;
    h->thread_started = 0;
#ifdef _WIN32
    HANDLE tid = h->tid;
    if (h->active_sock != INVALID_SOCKET) {
        (void)shutdown(h->active_sock, SD_BOTH);
    }
#else
    pthread_t tid = h->tid;
    if (h->active_fd >= 0) {
        (void)shutdown(h->active_fd, SHUT_RDWR);
    }
#endif
    cos_mtx_unlock(&h->mtx);
    if (!started) return;
    if (h->port != 0) cos_http_self_connect(h->port);
#ifdef _WIN32
    WaitForSingleObject(tid, INFINITE);
    CloseHandle(tid);
#else
    (void)pthread_join(tid, NULL);
#endif
}

static void cos_http_destroy(cos_obj *o) {
    cos_http *h = (cos_http *)o;
    cos_http_stop_thread(h);
#ifdef _WIN32
    if (h->lsock != INVALID_SOCKET) closesocket(h->lsock);
#else
    if (h->lfd >= 0) (void)close(h->lfd);
#endif
    free(h->route);
    free(h->body);
    free(h->gets_file);
    cos_mtx_destroy(&h->mtx);
    free(h);
}

static void cos_http_write_count_file(const uint8_t *path, size_t path_len, uint64_t count) {
    char num[32];
    int nl = snprintf(num, sizeof(num), "%llu\n", (unsigned long long)count);
    if (nl <= 0) return;
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (cos_utf8_to_wide(path, path_len, &wp) != 0) return;
    HANDLE h = CreateFileW(wp, GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    free(wp);
    if (h == INVALID_HANDLE_VALUE) return;
    DWORD wrote = 0;
    (void)WriteFile(h, num, (DWORD)nl, &wrote, NULL);
    CloseHandle(h);
#else
    char *ps = NULL;
    if (cos_dup_cstr(path, path_len, &ps) != 0) return;
    int fd = open(ps, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    free(ps);
    if (fd < 0) return;
    ssize_t off = 0;
    while (off < nl) {
        ssize_t w = write(fd, num + off, (size_t)(nl - off));
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (w == 0) break;
        off += w;
    }
    (void)close(fd);
#endif
}

#ifdef _WIN32
static int cos_http_send_all_sock(cos_http *h, SOCKET s, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        if (atomic_load(&h->stop) != 0) return -1;
        size_t chunk = len - off;
        if (chunk > 0x7fffffffu) chunk = 0x7fffffffu;
        int w = send(s, (const char *)(data + off), (int)chunk, 0);
        if (w == SOCKET_ERROR) {
            if (WSAGetLastError() == WSAEINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}
#else
static int cos_http_send_all_fd(cos_http *h, int fd, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        if (atomic_load(&h->stop) != 0) return -1;
        size_t chunk = len - off;
#if defined(MSG_NOSIGNAL)
        ssize_t w = send(fd, data + off, chunk, MSG_NOSIGNAL);
#else
        ssize_t w = send(fd, data + off, chunk, 0);
#endif
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}
#endif

static int cos_http_find_hdr_end(const uint8_t *buf, size_t len, size_t from) {
    if (len < 4) return 0;
    size_t start = from > 3 ? from - 3 : 0;
    for (size_t i = start; i + 4 <= len; i++) {
        if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') {
            return 1;
        }
    }
    return 0;
}

#ifdef _WIN32
static DWORD WINAPI cos_http_thread_main(LPVOID raw)
#else
static void *cos_http_thread_main(void *raw)
#endif
{
    cos_http *h = (cos_http *)raw;
    while (atomic_load(&h->stop) == 0) {
#ifdef _WIN32
        SOCKET c = accept(h->lsock, NULL, NULL);
        if (c == INVALID_SOCKET) {
            if (atomic_load(&h->stop) != 0) break;
            int e = WSAGetLastError();
            if (e == WSAEINTR) continue;
            if (e == WSAECONNABORTED || e == WSAEWOULDBLOCK) continue;
            break;
        }
        if (atomic_load(&h->stop) != 0) {
            closesocket(c);
            break;
        }
        cos_mtx_lock(&h->mtx);
        h->active_sock = c;
        cos_mtx_unlock(&h->mtx);
#else
        int c = accept(h->lfd, NULL, NULL);
        if (c < 0) {
            if (atomic_load(&h->stop) != 0) break;
            if (errno == EINTR) continue;
            if (errno == ECONNABORTED) continue;
            break;
        }
        if (atomic_load(&h->stop) != 0) {
            (void)close(c);
            break;
        }
        cos_set_cloexec(c);
        cos_set_nosigpipe(c);
        cos_mtx_lock(&h->mtx);
        h->active_fd = c;
        cos_mtx_unlock(&h->mtx);
#endif
        /* Request read timeout of 5 seconds, matching the reference server. */
#ifdef _WIN32
        DWORD rto = 5000;
        (void)setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char *)&rto, (int)sizeof(rto));
        (void)setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, (const char *)&rto, (int)sizeof(rto));
#else
        struct timeval tv;
        tv.tv_sec = 5;
        tv.tv_usec = 0;
        (void)setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
        (void)setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
#endif
        uint8_t *req = NULL;
        size_t req_len = 0, req_cap = 0;
        for (;;) {
            if (atomic_load(&h->stop) != 0) break;
            uint8_t chunk[1024];
#ifdef _WIN32
            int n = recv(c, (char *)chunk, (int)sizeof(chunk), 0);
#else
            ssize_t n = recv(c, chunk, sizeof(chunk), 0);
#endif
            if (n <= 0) break;
            size_t un = (size_t)n;
            if (req_len + un > req_cap) {
                size_t nc = req_cap ? req_cap : 1024;
                while (nc < req_len + un) nc *= 2;
                uint8_t *nr = (uint8_t *)realloc(req, nc);
                if (!nr) break;
                req = nr;
                req_cap = nc;
            }
            memcpy(req + req_len, chunk, un);
            size_t old_len = req_len;
            req_len += un;
            if (cos_http_find_hdr_end(req, req_len, old_len)) break;
        }
        const uint8_t *line = req ? req : (const uint8_t *)"";
        size_t line_len = req ? req_len : 0;
        size_t line_end = 0;
        while (line_end < line_len && line[line_end] != '\r' && line[line_end] != '\n') line_end++;
        size_t p = 0;
        while (p < line_end && (line[p] == ' ' || line[p] == '\t')) p++;
        size_t mstart = p;
        while (p < line_end && line[p] != ' ' && line[p] != '\t') p++;
        size_t method_len = p - mstart;
        while (p < line_end && (line[p] == ' ' || line[p] == '\t')) p++;
        size_t pstart = p;
        while (p < line_end && line[p] != ' ' && line[p] != '\t') p++;
        size_t path_len = p - pstart;
        for (size_t i = 0; i < path_len; i++) {
            if (line[pstart + i] == '?') {
                path_len = i;
                break;
            }
        }
        int is_get = method_len == 3 && memcmp(line + mstart, "GET", 3) == 0;
        int is_head = method_len == 4 && memcmp(line + mstart, "HEAD", 4) == 0;
        int route_ok = 1;
        if (h->route_len > 0) {
            route_ok = path_len == h->route_len &&
                       (path_len == 0 || memcmp(line + pstart, h->route, path_len) == 0);
        }
        int serve = route_ok && (is_get || is_head);
        const uint8_t resp404[] = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        if (serve) {
            if (is_get) {
                uint64_t count = atomic_fetch_add(&h->gets, 1) + 1;
                if (h->gets_file_len > 0) {
                    cos_http_write_count_file(h->gets_file, h->gets_file_len, count);
                }
            }
            char hdr[256];
            int hl = snprintf(hdr, sizeof(hdr),
                              "HTTP/1.1 200 OK\r\nContent-Length: %llu\r\n"
                              "Content-Type: application/octet-stream\r\n"
                              "Connection: close\r\n\r\n",
                              (unsigned long long)h->body_len);
            if (hl > 0) {
                size_t hlen = (size_t)hl;
                if (hlen > sizeof(hdr)) hlen = sizeof(hdr);
#ifdef _WIN32
                (void)cos_http_send_all_sock(h, c, (const uint8_t *)hdr, hlen);
                if (is_get && h->body_len > 0) {
                    (void)cos_http_send_all_sock(h, c, h->body, h->body_len);
                }
#else
                (void)cos_http_send_all_fd(h, c, (const uint8_t *)hdr, hlen);
                if (is_get && h->body_len > 0) {
                    (void)cos_http_send_all_fd(h, c, h->body, h->body_len);
                }
#endif
            }
        } else {
#ifdef _WIN32
            (void)cos_http_send_all_sock(h, c, resp404, sizeof(resp404) - 1);
#else
            (void)cos_http_send_all_fd(h, c, resp404, sizeof(resp404) - 1);
#endif
        }
        free(req);
#ifdef _WIN32
        cos_mtx_lock(&h->mtx);
        if (h->active_sock == c) h->active_sock = INVALID_SOCKET;
        cos_mtx_unlock(&h->mtx);
        (void)shutdown(c, SD_SEND);
        closesocket(c);
#else
        cos_mtx_lock(&h->mtx);
        if (h->active_fd == c) h->active_fd = -1;
        cos_mtx_unlock(&h->mtx);
        (void)shutdown(c, SHUT_WR);
        (void)close(c);
#endif
    }
    return 0;
}

static void cos_http_self_connect(uint16_t port) {
#ifdef _WIN32
    if (cos_wsa_ready() != 0) return;
    SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return;
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons(port);
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    (void)connect(s, (struct sockaddr *)&sin, (int)sizeof(sin));
    closesocket(s);
#else
    int fd = cos_open_socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return;
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons(port);
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    (void)connect(fd, (struct sockaddr *)&sin, (socklen_t)sizeof(sin));
    (void)close(fd);
#endif
}

int64_t ba_chos_http_srv_start(const uint8_t *route, size_t route_len,
                              const uint8_t *body, size_t body_len,
                              const uint8_t *gets_file, size_t gets_file_len,
                              uint16_t *out_port) {
    cos_clear_err();
    if (out_port) *out_port = 0;
    if (!out_port) return cos_fail_i64(EINVAL);
    if (gets_file_len > 0 && (!gets_file || memchr(gets_file, 0, gets_file_len) != NULL)) {
        return cos_fail_i64(EINVAL);
    }
#ifdef _WIN32
    if (cos_wsa_ready() != 0) return -1;
#endif
    cos_http *h = (cos_http *)calloc(1, sizeof(cos_http));
    if (!h) return cos_fail_i64(ENOMEM);
    h->hdr.kind = COS_OBJ_HTTP;
    atomic_init(&h->hdr.refs, 1);
    cos_mtx_init(&h->mtx);
    atomic_init(&h->stop, 0);
    atomic_init(&h->gets, 0);
#ifdef _WIN32
    h->lsock = INVALID_SOCKET;
    h->active_sock = INVALID_SOCKET;
#else
    h->lfd = -1;
    h->active_fd = -1;
#endif
    if ((route_len > 0 && !route) || (body_len > 0 && !body) ||
        (route_len > 0 && memchr(route, 0, route_len) != NULL)) {
        cos_obj_release(&h->hdr);
        return cos_fail_i64(EINVAL);
    }
    if (route_len > 0) {
        h->route = (uint8_t *)malloc(route_len);
        if (!h->route) goto start_fail;
        memcpy(h->route, route, route_len);
        h->route_len = route_len;
    }
    if (body_len > 0) {
        h->body = (uint8_t *)malloc(body_len);
        if (!h->body) goto start_fail;
        memcpy(h->body, body, body_len);
        h->body_len = body_len;
    }
    if (gets_file_len > 0) {
        h->gets_file = (uint8_t *)malloc(gets_file_len);
        if (!h->gets_file) goto start_fail;
        memcpy(h->gets_file, gets_file, gets_file_len);
        h->gets_file_len = gets_file_len;
    }
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = 0;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
#ifdef _WIN32
    h->lsock = socket(AF_INET, SOCK_STREAM, 0);
    if (h->lsock == INVALID_SOCKET) goto start_fail;
    if (bind(h->lsock, (struct sockaddr *)&sin, (int)sizeof(sin)) != 0) goto start_fail;
    if (listen(h->lsock, SOMAXCONN) != 0) goto start_fail;
    {
        struct sockaddr_in got;
        int gl = (int)sizeof(got);
        memset(&got, 0, sizeof(got));
        if (getsockname(h->lsock, (struct sockaddr *)&got, &gl) != 0) goto start_fail;
        h->port = ntohs(got.sin_port);
    }
#else
    h->lfd = cos_open_socket(AF_INET, SOCK_STREAM, 0);
    if (h->lfd < 0) goto start_fail;
    {
        int one = 1;
        (void)setsockopt(h->lfd, SOL_SOCKET, SO_REUSEADDR, &one, (socklen_t)sizeof(one));
    }
    if (bind(h->lfd, (struct sockaddr *)&sin, (socklen_t)sizeof(sin)) != 0) goto start_fail;
    if (listen(h->lfd, SOMAXCONN) != 0) goto start_fail;
    {
        struct sockaddr_in got;
        socklen_t gl = sizeof(got);
        memset(&got, 0, sizeof(got));
        if (getsockname(h->lfd, (struct sockaddr *)&got, &gl) != 0) goto start_fail;
        h->port = ntohs(got.sin_port);
    }
#endif
    if (h->gets_file_len > 0) cos_http_write_count_file(h->gets_file, h->gets_file_len, 0);
#ifdef _WIN32
    h->tid = CreateThread(NULL, 0, cos_http_thread_main, h, 0, NULL);
    if (!h->tid) goto start_fail;
    h->thread_started = 1;
#else
    if (pthread_create(&h->tid, NULL, cos_http_thread_main, h) != 0) goto start_fail;
    h->thread_started = 1;
#endif
    {
        int64_t id = cos_handle_add(&h->hdr);
        if (id < 0) {
            cos_obj_release(&h->hdr);
            return -1;
        }
        *out_port = h->port;
        cos_clear_err();
        return id;
    }
start_fail:
    {
        int32_t e;
#ifdef _WIN32
        e = (int32_t)GetLastError();
#else
        e = errno;
#endif
        if (e == 0) e = ENOMEM;
        cos_obj_release(&h->hdr);
        return cos_fail_i64(e);
    }
}

uint64_t ba_chos_http_srv_gets(int64_t hnd) {
    cos_obj *o = cos_handle_lookup(hnd, COS_OBJ_HTTP);
    if (!o) return 0;
    cos_http *h = (cos_http *)o;
    uint64_t v = atomic_load(&h->gets);
    cos_obj_release(o);
    return v;
}

void ba_chos_http_srv_stop(int64_t hnd) {
    cos_obj *o = cos_handle_remove(hnd, COS_OBJ_HTTP);
    if (!o) return;
    cos_http *h = (cos_http *)o;
    cos_http_stop_thread(h);
    cos_obj_release(o);
}

/* =========================================================================
 * 13. Environment dump and object destructor dispatch
 * ========================================================================= */
int32_t ba_chos_env_all(void) {
    cos_clear_err();
    char **items = NULL;
    size_t n = 0, cap = 0;
    int ok = 1;
#ifdef _WIN32
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return cos_fail_i32((int32_t)GetLastError());
    const wchar_t *p = block;
    while (*p) {
        int wl = (int)wcslen(p);
        if (wl > 0 && p[0] != L'=') {
            const wchar_t *eq = wcschr(p, L'=');
            if (eq && eq > p) {
                int kl = (int)(eq - p);
                int kn = WideCharToMultiByte(CP_UTF8, 0, p, kl, NULL, 0, NULL, NULL);
                int vl = wl - kl - 1;
                int vn = vl > 0 ? WideCharToMultiByte(CP_UTF8, 0, eq + 1, vl, NULL, 0, NULL, NULL) : 0;
                if (kn < 0 || vn < 0) {
                    ok = 0;
                } else {
                    char *kb = (char *)malloc((size_t)kn + 1);
                    char *vb = (char *)malloc((size_t)vn + 1);
                    if (!kb || !vb) {
                        free(kb);
                        free(vb);
                        ok = 0;
                    } else {
                        if (kn > 0) WideCharToMultiByte(CP_UTF8, 0, p, kl, kb, kn, NULL, NULL);
                        kb[kn] = 0;
                        if (vn > 0) WideCharToMultiByte(CP_UTF8, 0, eq + 1, vl, vb, vn, NULL, NULL);
                        vb[vn] = 0;
                        if (cos_list_push(&items, &n, &cap, kb) != 0 ||
                            cos_list_push(&items, &n, &cap, vb) != 0) {
                            ok = 0;
                        }
                        free(kb);
                        free(vb);
                    }
                }
            }
        }
        if (!ok) break;
        p += wl + 1;
    }
    FreeEnvironmentStringsW(block);
#else
    char *const *env = cos_posix_environ();
    if (env) {
        for (size_t i = 0; env[i]; i++) {
            const char *entry = env[i];
            const char *eq = strchr(entry, '=');
            if (!eq || eq == entry) continue;
            size_t kl = (size_t)(eq - entry);
            const char *val = eq + 1;
            char *kb = (char *)malloc(kl + 1);
            if (!kb) {
                ok = 0;
                break;
            }
            memcpy(kb, entry, kl);
            kb[kl] = 0;
            if (cos_list_push(&items, &n, &cap, kb) != 0 ||
                cos_list_push(&items, &n, &cap, val) != 0) {
                ok = 0;
            }
            free(kb);
            if (!ok) break;
        }
    }
#endif
    if (!ok) {
        cos_list_free(items, n);
        return cos_fail_i32(ENOMEM);
    }
    if (cos_tls_set_bsl_vec(items, n) != 0) {
        cos_list_free(items, n);
        return -1;
    }
    cos_list_free(items, n);
    cos_clear_err();
    return 0;
}

static void cos_obj_destroy(cos_obj *o) {
    switch (o->kind) {
        case COS_OBJ_STREAM: cos_stream_destroy(o); break;
        case COS_OBJ_CHILD: cos_child_destroy(o); break;
        case COS_OBJ_PROXY: cos_proxy_destroy(o); break;
        case COS_OBJ_HTTP: cos_http_destroy(o); break;
        default: free(o); break;
    }
}
