/*
 * Portable C11 OS primitives for pure-Blood ba_supervisor.
 * Shared across Linux x86-64, macOS arm64 and Windows x64. Thread-safe;
 * no business logic beyond the supervisor's low-level OS contract.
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

#include <errno.h>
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
#include <winioctl.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <process.h>
#include <wchar.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <dlfcn.h>
#if defined(__linux__)
#include <sys/vfs.h>
#include <sys/random.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <libproc.h>
#endif
#endif

static _Thread_local int32_t g_err = 0;

static int32_t fail_errno(int e) {
    g_err = e;
    return -1;
}
static int64_t fail64(int e) {
    g_err = e;
    return -1;
}

/* =========================================================================
 * Thread-local return buffer
 * ========================================================================= */
typedef struct sup_tls {
    uint8_t *data;
    size_t len;
    size_t cap;
} sup_tls;

#ifdef _WIN32
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_tls_fls = FLS_OUT_OF_INDEXES;
static _Thread_local sup_tls *g_tls_ptr = NULL;

static VOID WINAPI sup_tls_destroy(PVOID raw) {
    sup_tls *t = (sup_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}
static BOOL CALLBACK sup_tls_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    g_tls_fls = FlsAlloc(sup_tls_destroy);
    return g_tls_fls != FLS_OUT_OF_INDEXES ? TRUE : FALSE;
}
static sup_tls *tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    sup_tls *t = (sup_tls *)calloc(1, sizeof(sup_tls));
    if (!t) { g_err = ENOMEM; return NULL; }
    if (!InitOnceExecuteOnce(&g_tls_once, sup_tls_init, NULL, NULL) ||
        !FlsSetValue(g_tls_fls, t)) {
        free(t);
        g_err = ENOMEM;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}
#else
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tls_key;
static _Thread_local sup_tls *g_tls_ptr = NULL;

static void sup_tls_destroy_ptr(void *raw) {
    sup_tls *t = (sup_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}
static void sup_tls_key_init(void) {
    (void)pthread_key_create(&g_tls_key, sup_tls_destroy_ptr);
}
static sup_tls *tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    sup_tls *t = (sup_tls *)calloc(1, sizeof(sup_tls));
    if (!t) { g_err = ENOMEM; return NULL; }
    (void)pthread_once(&g_tls_once, sup_tls_key_init);
    if (pthread_setspecific(g_tls_key, t) != 0) {
        free(t);
        g_err = ENOMEM;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}
#endif

static int32_t tls_set(const void *ptr, size_t len) {
    sup_tls *t = tls_get(1);
    if (!t) return -1;
    if (len > t->cap) {
        size_t cap = t->cap ? t->cap : 64;
        while (cap < len) {
            if (cap > SIZE_MAX / 2) { cap = len; break; }
            cap *= 2;
        }
        uint8_t *grown = (uint8_t *)realloc(t->data, cap);
        if (!grown) { g_err = ENOMEM; return -1; }
        t->data = grown;
        t->cap = cap;
    }
    if (len > 0 && ptr) memcpy(t->data, ptr, len);
    t->len = len;
    return 0;
}
static int32_t tls_set_str(const char *s) {
    return tls_set(s ? s : "", s ? strlen(s) : 0);
}

int32_t ba_sos_last_errno(void) { return g_err; }

uint64_t ba_sos_tls_len(void) {
    sup_tls *t = tls_get(0);
    return t ? (uint64_t)t->len : 0u;
}
uint64_t ba_sos_tls_copy(uint8_t *dst, size_t dst_len) {
    sup_tls *t = tls_get(0);
    if (!t || !dst || dst_len == 0 || t->len == 0) return 0u;
    size_t n = t->len < dst_len ? t->len : dst_len;
    memcpy(dst, t->data, n);
    return (uint64_t)n;
}

#if defined(__linux__)
static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}
#endif

#ifdef _WIN32
static int32_t parse_u64_hex(const char *s, uint64_t *out) {
    uint64_t v = 0;
    if (!s || !*s) return -1;
    for (const char *p = s; *p; p++) {
        uint64_t d;
        if (*p >= '0' && *p <= '9') d = (uint64_t)(*p - '0');
        else if (*p >= 'a' && *p <= 'f') d = (uint64_t)(*p - 'a' + 10);
        else if (*p >= 'A' && *p <= 'F') d = (uint64_t)(*p - 'A' + 10);
        else return -1;
        if (v > (UINT64_MAX - d) / 16u) return -1;
        v = v * 16u + d;
    }
    *out = v;
    return 0;
}
#endif

/* =========================================================================
 * Portable mutex
 * ========================================================================= */
#ifdef _WIN32
typedef SRWLOCK sup_mutex;
#define SUP_MUTEX_INIT SRWLOCK_INIT
static void sup_mtx_lock(sup_mutex *m) { AcquireSRWLockExclusive(m); }
static void sup_mtx_unlock(sup_mutex *m) { ReleaseSRWLockExclusive(m); }
#else
typedef pthread_mutex_t sup_mutex;
#define SUP_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
static void sup_mtx_lock(sup_mutex *m) { (void)pthread_mutex_lock(m); }
static void sup_mtx_unlock(sup_mutex *m) { (void)pthread_mutex_unlock(m); }
#endif

/* =========================================================================
 * Process-global handle table: u64 -> bytes with kind, ids start at 1
 * ========================================================================= */
typedef struct sup_ht_entry {
    uint64_t id;
    uint32_t kind;
    uint8_t *data;
    size_t len;
    struct sup_ht_entry *next;
} sup_ht_entry;

static sup_mutex g_ht_mtx = SUP_MUTEX_INIT;
static uint64_t g_ht_next_id = 1;
static sup_ht_entry *g_ht_head = NULL;

uint64_t ba_sos_ht_put(uint32_t kind, const uint8_t *data, size_t len) {
    if (len > 0 && !data) { g_err = EINVAL; return 0; }
    sup_ht_entry *e = (sup_ht_entry *)calloc(1, sizeof(*e));
    if (!e) { g_err = ENOMEM; return 0; }
    if (len > 0) {
        e->data = (uint8_t *)malloc(len);
        if (!e->data) { free(e); g_err = ENOMEM; return 0; }
        memcpy(e->data, data, len);
    }
    e->len = len;
    e->kind = kind;
    sup_mtx_lock(&g_ht_mtx);
    uint64_t id = g_ht_next_id++;
    if (id == 0) id = g_ht_next_id++;
    e->id = id;
    e->next = g_ht_head;
    g_ht_head = e;
    sup_mtx_unlock(&g_ht_mtx);
    return id;
}

static sup_ht_entry *ht_find_locked(uint64_t id, sup_ht_entry **prev) {
    sup_ht_entry *p = NULL;
    sup_ht_entry *e = g_ht_head;
    while (e) {
        if (e->id == id) { if (prev) *prev = p; return e; }
        p = e;
        e = e->next;
    }
    return NULL;
}
static void ht_unlink_locked(sup_ht_entry *e, sup_ht_entry *prev) {
    if (prev) prev->next = e->next;
    else g_ht_head = e->next;
    if (e->data) free(e->data);
    free(e);
}

int32_t ba_sos_ht_get(uint64_t id) {
    sup_mtx_lock(&g_ht_mtx);
    sup_ht_entry *e = ht_find_locked(id, NULL);
    int32_t rc = -1;
    if (e) {
        rc = tls_set(e->data, e->len);
    }
    sup_mtx_unlock(&g_ht_mtx);
    return rc;
}

int32_t ba_sos_ht_set(uint64_t id, const uint8_t *data, size_t len) {
    if (len > 0 && !data) { g_err = EINVAL; return 0; }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) { g_err = ENOMEM; return 0; }
        memcpy(copy, data, len);
    }
    sup_mtx_lock(&g_ht_mtx);
    sup_ht_entry *e = ht_find_locked(id, NULL);
    if (!e) {
        sup_mtx_unlock(&g_ht_mtx);
        free(copy);
        return 0;
    }
    free(e->data);
    e->data = copy;
    e->len = len;
    sup_mtx_unlock(&g_ht_mtx);
    return 1;
}

int32_t ba_sos_ht_take(uint64_t id) {
    sup_mtx_lock(&g_ht_mtx);
    sup_ht_entry *prev = NULL;
    sup_ht_entry *e = ht_find_locked(id, &prev);
    if (!e) {
        sup_mtx_unlock(&g_ht_mtx);
        g_err = ENOENT;
        return -1;
    }
    int32_t rc = tls_set(e->data, e->len);
    ht_unlink_locked(e, prev);
    sup_mtx_unlock(&g_ht_mtx);
    return rc;
}

int32_t ba_sos_ht_del(uint64_t id) {
    sup_mtx_lock(&g_ht_mtx);
    sup_ht_entry *prev = NULL;
    sup_ht_entry *e = ht_find_locked(id, &prev);
    if (!e) {
        sup_mtx_unlock(&g_ht_mtx);
        return 0;
    }
    ht_unlink_locked(e, prev);
    sup_mtx_unlock(&g_ht_mtx);
    return 1;
}

/* =========================================================================
 * Re-entrant cp_hook callback trampoline (same stack pattern as os_rt.c)
 * ========================================================================= */
typedef struct sup_cb_frame {
    const uint8_t *in_ptr;
    size_t in_len;
    uint8_t *out_ptr;
    size_t out_len;
    int out_set;
    struct sup_cb_frame *prev;
} sup_cb_frame;

static _Thread_local sup_cb_frame *g_cb_top = NULL;

typedef int32_t (*sup_cp_blood_fn)(uint64_t, uint32_t);
typedef void (*sup_write_out_fn)(uint64_t, const uint8_t *, size_t);
typedef int32_t (*sup_cp_tramp_fn)(uint64_t, uint32_t, const uint8_t *, size_t,
                                   sup_write_out_fn, uint64_t);

#ifdef _WIN32
static LONGLONG atomic_load64(volatile LONG64 *slot) {
    return InterlockedCompareExchange64(slot, 0, 0);
}
static void atomic_store64(volatile LONG64 *slot, int64_t v) {
    (void)InterlockedExchange64(slot, v);
}
#else
typedef _Atomic uint64_t sup_atomic_slot;
static uint64_t atomic_load64(sup_atomic_slot *slot) {
    return atomic_load_explicit(slot, memory_order_seq_cst);
}
static void atomic_store64(sup_atomic_slot *slot, uint64_t v) {
    atomic_store_explicit(slot, v, memory_order_seq_cst);
}
#endif

#ifdef _WIN32
static volatile LONG64 g_cp_cb = 0;
#else
static _Atomic uint64_t g_cp_cb = 0;
#endif

static int32_t sup_cp_tramp(uint64_t ctx, uint32_t op, const uint8_t *in_ptr,
                            size_t in_len, sup_write_out_fn write_out,
                            uint64_t write_ctx) {
    uint64_t addr = (uint64_t)atomic_load64(&g_cp_cb);
    if (addr == 0) return -1;
    uintptr_t raw = (uintptr_t)addr;
    sup_cp_blood_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));

    sup_cb_frame frame;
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
        static const uint8_t empty = 0;
        const uint8_t *p = frame.out_len > 0 ? frame.out_ptr : &empty;
        write_out(write_ctx, p, frame.out_len);
    }
    free(frame.out_ptr);
    return rc;
}

void ba_sos_set_cp_cb(uint64_t fn_addr) {
    atomic_store64(&g_cp_cb, (int64_t)fn_addr);
}
uint64_t ba_sos_cp_tramp_addr(void) {
    sup_cp_tramp_fn fn = sup_cp_tramp;
    uintptr_t raw = 0;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}
uint64_t ba_sos_cb_in_len(void) {
    return g_cb_top ? (uint64_t)g_cb_top->in_len : 0u;
}
uint64_t ba_sos_cb_in_copy(uint8_t *dst, size_t dst_len) {
    if (!g_cb_top || !dst || dst_len == 0 || g_cb_top->in_len == 0 || !g_cb_top->in_ptr) {
        return 0u;
    }
    size_t n = g_cb_top->in_len < dst_len ? g_cb_top->in_len : dst_len;
    memcpy(dst, g_cb_top->in_ptr, n);
    return (uint64_t)n;
}
int32_t ba_sos_cb_set_out(const uint8_t *ptr, size_t len) {
    if (!g_cb_top || (len > 0 && !ptr)) { g_err = EINVAL; return -1; }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) { g_err = ENOMEM; return -1; }
        memcpy(copy, ptr, len);
    }
    free(g_cb_top->out_ptr);
    g_cb_top->out_ptr = copy;
    g_cb_top->out_len = len;
    g_cb_top->out_set = 1;
    return 0;
}

/* =========================================================================
 * Basic platform properties, clocks, random
 * ========================================================================= */
int32_t ba_sos_os_kind(void) {
#if defined(_WIN32)
    return 2;
#elif defined(__APPLE__)
    return 1;
#else
    return 0;
#endif
}

uint64_t ba_sos_getpid(void) {
#ifdef _WIN32
    return (uint64_t)_getpid();
#else
    return (uint64_t)getpid();
#endif
}

uint32_t ba_sos_geteuid(void) {
#ifdef _WIN32
    return 0u;
#else
    return (uint32_t)geteuid();
#endif
}

uint64_t ba_sos_next_seq(void) {
#ifdef _WIN32
    static volatile LONG64 counter = 0;
    return (uint64_t)(InterlockedIncrement64(&counter) - 1);
#else
    static _Atomic uint64_t counter = 0;
    return atomic_fetch_add_explicit(&counter, 1u, memory_order_relaxed);
#endif
}

int64_t ba_sos_now_ns(void) {
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    const uint64_t epoch = 116444736000000000ULL;
    if (ticks >= epoch) {
        return (int64_t)((ticks - epoch) * 100ULL);
    }
    return 0;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

uint64_t ba_sos_mono_ms(void) {
#ifdef _WIN32
    return (uint64_t)GetTickCount64();
#else
    struct timespec ts;
#if defined(__APPLE__)
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
#else
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
#endif
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
#endif
}

void ba_sos_sleep_ms(uint64_t ms) {
#ifdef _WIN32
    Sleep((DWORD)(ms > 0xffffffffULL ? 0xffffffffu : ms));
#else
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000u);
    req.tv_nsec = (long)((ms % 1000u) * 1000000u);
    while (nanosleep(&req, &req) != 0 && errno == EINTR) {}
#endif
}

int32_t ba_sos_random(uint8_t *out, size_t len) {
    if (len > 0 && !out) return fail_errno(EINVAL);
#ifdef _WIN32
    if (len == 0) return 0;
    if (BCryptGenRandom(NULL, out, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        return fail_errno(EIO);
    }
    return 0;
#elif defined(__APPLE__)
    if (len > 0) arc4random_buf(out, len);
    return 0;
#else
    size_t got = 0;
    while (got < len) {
        ssize_t n = getrandom(out + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == ENOSYS) {
                int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
                if (fd < 0) return fail_errno(errno);
                while (got < len) {
                    ssize_t r = read(fd, out + got, len - got);
                    if (r < 0) { if (errno == EINTR) continue; int e = errno; close(fd); return fail_errno(e); }
                    if (r == 0) { close(fd); return fail_errno(EIO); }
                    got += (size_t)r;
                }
                close(fd);
                return 0;
            }
            return fail_errno(errno);
        }
        got += (size_t)n;
    }
    return 0;
#endif
}

int32_t ba_sos_nvidia_present(void) {
#if defined(_WIN32)
    char root[4096];
    const char *env = getenv("SystemRoot");
    if (!env || !*env) env = "C:\\Windows";
    snprintf(root, sizeof(root), "%s\\System32\\nvapi64.dll", env);
    DWORD attrs = GetFileAttributesA(root);
    return (attrs != INVALID_FILE_ATTRIBUTES) ? 1 : 0;
#elif defined(__linux__)
    struct stat st;
    return stat("/proc/driver/nvidia/version", &st) == 0 ? 1 : 0;
#else
    return 0;
#endif
}

/* =========================================================================
 * Byte utilities and stat packing
 * ========================================================================= */
static void put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}
static void put_u64le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static uint32_t get_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int pack_stat(uint8_t *out, size_t n, uint32_t kind, uint32_t mode, uint32_t uid,
                     uint64_t size, uint64_t dev, uint64_t ino, uint64_t mtime_ns) {
    if (!out || n < 48) return fail_errno(EINVAL);
    put_u32le(out + 0, kind);
    put_u32le(out + 4, mode);
    put_u32le(out + 8, uid);
    put_u32le(out + 12, 0u);
    put_u64le(out + 16, size);
    put_u64le(out + 24, dev);
    put_u64le(out + 32, ino);
    put_u64le(out + 40, mtime_ns);
    return 0;
}

#ifdef _WIN32
static int utf8_to_wide(const uint8_t *p, size_t n, wchar_t **out) {
    *out = NULL;
    if (!p || n == 0) return fail_errno(EINVAL);
    if (memchr(p, 0, n) != NULL) return fail_errno(EINVAL);
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, NULL, 0);
    if (need <= 0) return fail_errno(EINVAL);
    wchar_t *w = (wchar_t *)malloc(((size_t)need + 1) * sizeof(wchar_t));
    if (!w) return fail_errno(ENOMEM);
    if (MultiByteToWideChar(CP_UTF8, 0, (const char *)p, (int)n, w, need) != need) {
        free(w);
        return fail_errno(EINVAL);
    }
    w[need] = 0;
    *out = w;
    return 0;
}
static uint64_t filetime_to_unix_ns(const FILETIME *ft) {
    uint64_t t = ((uint64_t)ft->dwHighDateTime << 32) | (uint64_t)ft->dwLowDateTime;
    const uint64_t epoch = 116444736000000000ULL;
    if (t <= epoch) return 0;
    return (t - epoch) * 100ULL;
}
static uint64_t filetime_ticks(const FILETIME *ft) {
    return ((uint64_t)ft->dwHighDateTime << 32) | (uint64_t)ft->dwLowDateTime;
}
static uint32_t win_kind_from_attrs(DWORD attrs) {
    if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) return 3u;
    if (attrs & FILE_ATTRIBUTE_DIRECTORY) return 2u;
    return 1u;
}
static int win_pack_info(const BY_HANDLE_FILE_INFORMATION *fi, uint8_t *out, size_t n) {
    uint32_t kind = win_kind_from_attrs(fi->dwFileAttributes);
    uint64_t size = ((uint64_t)fi->nFileSizeHigh << 32) | (uint64_t)fi->nFileSizeLow;
    uint64_t ino = ((uint64_t)fi->nFileIndexHigh << 32) | (uint64_t)fi->nFileIndexLow;
    uint32_t mode = (kind == 2u) ? 0700u : 0600u;
    return pack_stat(out, n, kind, mode, 0u, size,
                     (uint64_t)fi->dwVolumeSerialNumber, ino,
                     filetime_to_unix_ns(&fi->ftLastWriteTime));
}
#else
static char *dup_cstr(const uint8_t *p, size_t n) {
    if (!p || n == 0 || memchr(p, 0, n) != NULL || n >= 4096) {
        g_err = (n >= 4096) ? ENAMETOOLONG : EINVAL;
        return NULL;
    }
    char *s = (char *)malloc(n + 1);
    if (!s) { g_err = ENOMEM; return NULL; }
    memcpy(s, p, n);
    s[n] = 0;
    return s;
}
static uint32_t unix_kind(mode_t m) {
    if (S_ISREG(m)) return 1u;
    if (S_ISDIR(m)) return 2u;
    if (S_ISLNK(m)) return 3u;
    return 0u;
}
static int unix_pack_stat(const struct stat *st, uint8_t *out, size_t n) {
    uint64_t mt;
#if defined(__APPLE__)
    mt = (uint64_t)st->st_mtimespec.tv_sec * 1000000000ULL + (uint64_t)st->st_mtimespec.tv_nsec;
#else
    mt = (uint64_t)st->st_mtim.tv_sec * 1000000000ULL + (uint64_t)st->st_mtim.tv_nsec;
#endif
    return pack_stat(out, n, unix_kind(st->st_mode), (uint32_t)(st->st_mode & 07777),
                     (uint32_t)st->st_uid, (uint64_t)st->st_size,
                     (uint64_t)st->st_dev, (uint64_t)st->st_ino, mt);
}
#endif

/* =========================================================================
 * Stat family
 * ========================================================================= */
int32_t ba_sos_stat(const uint8_t *path, size_t n, uint8_t *out, size_t out_len) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    DWORD attrs = GetFileAttributesW(w);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError();
        free(w);
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) { g_err = ENOENT; return 0; }
        return fail_errno((int)e);
    }
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) { g_err = ENOENT; return 0; }
        return fail_errno((int)e);
    }
    BY_HANDLE_FILE_INFORMATION fi;
    int ok = GetFileInformationByHandle(h, &fi);
    DWORD e = GetLastError();
    CloseHandle(h);
    if (!ok) return fail_errno((int)e);
    return win_pack_info(&fi, out, out_len) == 0 ? 1 : -1;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    struct stat st;
    int rc = stat(s, &st);
    int e = errno;
    free(s);
    if (rc != 0) {
        if (e == ENOENT || e == ENOTDIR) { g_err = ENOENT; return 0; }
        return fail_errno(e);
    }
    return unix_pack_stat(&st, out, out_len) == 0 ? 1 : -1;
#endif
}

int32_t ba_sos_lstat(const uint8_t *path, size_t n, uint8_t *out, size_t out_len) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    DWORD attrs = GetFileAttributesW(w);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError();
        free(w);
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) { g_err = ENOENT; return 0; }
        return fail_errno((int)e);
    }
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            return pack_stat(out, out_len, 3u, 0600u, 0u, 0u, 0u, 0u, 0u) == 0 ? 1 : -1;
        }
        DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) { g_err = ENOENT; return 0; }
        return fail_errno((int)e);
    }
    BY_HANDLE_FILE_INFORMATION fi;
    int ok = GetFileInformationByHandle(h, &fi);
    DWORD e = GetLastError();
    CloseHandle(h);
    if (!ok) return fail_errno((int)e);
    return win_pack_info(&fi, out, out_len) == 0 ? 1 : -1;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    struct stat st;
    int rc = lstat(s, &st);
    int e = errno;
    free(s);
    if (rc != 0) {
        if (e == ENOENT || e == ENOTDIR) { g_err = ENOENT; return 0; }
        return fail_errno(e);
    }
    return unix_pack_stat(&st, out, out_len) == 0 ? 1 : -1;
#endif
}

/* =========================================================================
 * Windows unified handle table (files and sockets share i64 ids)
 * ========================================================================= */
#ifdef _WIN32
typedef struct win_handle {
    int64_t id;
    int is_sock;
    HANDLE file;
    SOCKET sock;
    struct win_handle *next;
} win_handle;

static sup_mutex g_wh_mtx = SUP_MUTEX_INIT;
static int64_t g_wh_next = 1;
static win_handle *g_wh_head = NULL;

static int64_t win_handle_add(HANDLE file, SOCKET sock, int is_sock) {
    win_handle *e = (win_handle *)calloc(1, sizeof(*e));
    if (!e) { g_err = ENOMEM; return -1; }
    e->is_sock = is_sock;
    e->file = file;
    e->sock = sock;
    sup_mtx_lock(&g_wh_mtx);
    e->id = g_wh_next++;
    if (e->id <= 0) e->id = g_wh_next++;
    e->next = g_wh_head;
    g_wh_head = e;
    sup_mtx_unlock(&g_wh_mtx);
    return e->id;
}
static int win_handle_lookup(int64_t id, HANDLE *file, SOCKET *sock, int *is_sock) {
    if (id <= 0) return 0;
    sup_mtx_lock(&g_wh_mtx);
    win_handle *e = g_wh_head;
    while (e && e->id != id) e = e->next;
    if (e) {
        if (file) *file = e->file;
        if (sock) *sock = e->sock;
        if (is_sock) *is_sock = e->is_sock;
    }
    sup_mtx_unlock(&g_wh_mtx);
    return e != NULL;
}
static int win_handle_take(int64_t id, int *is_sock, HANDLE *file, SOCKET *sock) {
    if (id <= 0) return 0;
    sup_mtx_lock(&g_wh_mtx);
    win_handle **pp = &g_wh_head;
    win_handle *e = g_wh_head;
    while (e && e->id != id) { pp = &e->next; e = e->next; }
    if (!e) { sup_mtx_unlock(&g_wh_mtx); return 0; }
    *pp = e->next;
    if (is_sock) *is_sock = e->is_sock;
    if (file) *file = e->file;
    if (sock) *sock = e->sock;
    sup_mtx_unlock(&g_wh_mtx);
    free(e);
    return 1;
}
#endif

int32_t ba_sos_fstat(int64_t fd, uint8_t *out, size_t out_len) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) return fail_errno((int)GetLastError());
    return win_pack_info(&fi, out, out_len);
#else
    if (fd < 0) return fail_errno(EINVAL);
    struct stat st;
    if (fstat((int)fd, &st) != 0) return fail_errno(errno);
    return unix_pack_stat(&st, out, out_len);
#endif
}

/* =========================================================================
 * Directory and file path operations
 * ========================================================================= */
#ifdef _WIN32
static int win_mkdir_all_w(wchar_t *w, uint32_t mode) {
    (void)mode;
    DWORD attrs = GetFileAttributesW(w);
    if (attrs != INVALID_FILE_ATTRIBUTES) {
        if (attrs & FILE_ATTRIBUTE_DIRECTORY) return 0;
        return fail_errno(EEXIST);
    }
    if (!CreateDirectoryW(w, NULL)) {
        DWORD e = GetLastError();
        if (e == ERROR_ALREADY_EXISTS) {
            attrs = GetFileAttributesW(w);
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) return 0;
            return fail_errno(EEXIST);
        }
        if (e != ERROR_PATH_NOT_FOUND) return fail_errno((int)e);
        size_t len = wcslen(w);
        if (len == 0) return fail_errno(ENOENT);
        size_t cut = len;
        while (cut > 0 && w[cut - 1] != L'\\' && w[cut - 1] != L'/') cut--;
        if (cut <= 1) return fail_errno((int)e);
        cut--;
        while (cut > 0 && (w[cut - 1] == L'\\' || w[cut - 1] == L'/')) cut--;
        if (cut == 0) return fail_errno((int)e);
        wchar_t saved = w[cut];
        w[cut] = 0;
        int rc = win_mkdir_all_w(w, mode);
        w[cut] = saved;
        if (rc != 0) return rc;
        if (!CreateDirectoryW(w, NULL)) {
            DWORD e2 = GetLastError();
            if (e2 != ERROR_ALREADY_EXISTS) return fail_errno((int)e2);
        }
        return 0;
    }
    return 0;
}
#else
static int unix_mkdir_p(char *p, mode_t mode) {
    struct stat st;
    if (stat(p, &st) == 0) {
        if (S_ISDIR(st.st_mode)) return 0;
        return fail_errno(EEXIST);
    }
    if (mkdir(p, mode) == 0) return 0;
    int e = errno;
    if (e == EEXIST) {
        if (stat(p, &st) == 0 && S_ISDIR(st.st_mode)) return 0;
        return fail_errno(EEXIST);
    }
    if (e != ENOENT) return fail_errno(e);
    size_t len = strlen(p);
    while (len > 1 && p[len - 1] == '/') len--;
    if (len <= 1) return fail_errno(e);
    size_t cut = len;
    while (cut > 0 && p[cut - 1] != '/') cut--;
    if (cut <= 1) return fail_errno(e);
    while (cut > 1 && p[cut - 1] == '/') cut--;
    char saved = p[cut];
    p[cut] = 0;
    int rc = unix_mkdir_p(p, mode);
    p[cut] = saved;
    if (rc != 0) return rc;
    if (mkdir(p, mode) != 0 && errno != EEXIST) return fail_errno(errno);
    return 0;
}
#endif

int32_t ba_sos_mkdir_all(const uint8_t *path, size_t n, uint32_t mode) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    size_t len = wcslen(w);
    while (len > 1 && (w[len - 1] == L'\\' || w[len - 1] == L'/')) w[--len] = 0;
    int rc = win_mkdir_all_w(w, mode);
    free(w);
    return rc;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    size_t len = strlen(s);
    while (len > 1 && s[len - 1] == '/') s[--len] = 0;
    int rc = unix_mkdir_p(s, (mode_t)(mode & 07777));
    free(s);
    return rc;
#endif
}

int32_t ba_sos_chmod(const uint8_t *path, size_t n, uint32_t mode) {
#ifdef _WIN32
    (void)path; (void)n; (void)mode;
    return 0;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int rc = chmod(s, (mode_t)(mode & 07777));
    int e = errno;
    free(s);
    if (rc != 0) return fail_errno(e);
    return 0;
#endif
}

int32_t ba_sos_unlink(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    BOOL ok = DeleteFileW(w);
    DWORD e = GetLastError();
    free(w);
    if (!ok) return fail_errno((int)e);
    return 0;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int rc = unlink(s);
    int e = errno;
    free(s);
    if (rc != 0) return fail_errno(e);
    return 0;
#endif
}

int32_t ba_sos_rmdir(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    BOOL ok = RemoveDirectoryW(w);
    DWORD e = GetLastError();
    free(w);
    if (!ok) return fail_errno((int)e);
    return 0;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int rc = rmdir(s);
    int e = errno;
    free(s);
    if (rc != 0) return fail_errno(e);
    return 0;
#endif
}

#ifndef _WIN32
static int unix_remove_tree(const char *path, int depth) {
    if (depth > 64) return fail_errno(ELOOP);
    struct stat st;
    if (lstat(path, &st) != 0) {
        if (errno == ENOENT) return 0;
        return fail_errno(errno);
    }
    if (!S_ISDIR(st.st_mode)) {
        if (unlink(path) != 0 && errno != ENOENT) return fail_errno(errno);
        return 0;
    }
    DIR *d = opendir(path);
    if (!d) {
        if (errno == ENOENT) return 0;
        return fail_errno(errno);
    }
    int rc = 0;
    int saved = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        size_t plen = strlen(path);
        size_t nlen = strlen(ent->d_name);
        int need_sep = plen > 0 && path[plen - 1] != '/';
        char *child = (char *)malloc(plen + (size_t)need_sep + nlen + 1);
        if (!child) { saved = ENOMEM; rc = -1; break; }
        memcpy(child, path, plen);
        size_t at = plen;
        if (need_sep) child[at++] = '/';
        memcpy(child + at, ent->d_name, nlen + 1);
        int crc = unix_remove_tree(child, depth + 1);
        if (crc != 0) { saved = g_err; rc = -1; }
        free(child);
        if (rc != 0) break;
    }
    closedir(d);
    if (rc != 0) return fail_errno(saved ? saved : EIO);
    if (rmdir(path) != 0 && errno != ENOENT) return fail_errno(errno);
    return 0;
}
#else
static int win_remove_tree_w(const wchar_t *path, int depth) {
    if (depth > 64) return fail_errno(ELOOP);
    DWORD attrs = GetFileAttributesW(path);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
        return fail_errno((int)e);
    }
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        if (attrs & FILE_ATTRIBUTE_DIRECTORY) {
            if (!RemoveDirectoryW(path)) return fail_errno((int)GetLastError());
        } else {
            if (!DeleteFileW(path)) return fail_errno((int)GetLastError());
        }
        return 0;
    }
    if (!(attrs & FILE_ATTRIBUTE_DIRECTORY)) {
        if (!DeleteFileW(path)) return fail_errno((int)GetLastError());
        return 0;
    }
    size_t plen = wcslen(path);
    wchar_t *pat = (wchar_t *)malloc((plen + 3) * sizeof(wchar_t));
    if (!pat) return fail_errno(ENOMEM);
    wcscpy(pat, path);
    if (plen > 0 && pat[plen - 1] != L'\\' && pat[plen - 1] != L'/') wcscat(pat, L"\\");
    wcscat(pat, L"*");
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat, &fd);
    int rc = 0, saved = 0;
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
            size_t clen = wcslen(fd.cFileName);
            wchar_t *child = (wchar_t *)malloc((plen + clen + 3) * sizeof(wchar_t));
            if (!child) { saved = ENOMEM; rc = -1; break; }
            wcscpy(child, path);
            if (plen > 0 && child[plen - 1] != L'\\' && child[plen - 1] != L'/') wcscat(child, L"\\");
            wcscat(child, fd.cFileName);
            int crc = win_remove_tree_w(child, depth + 1);
            if (crc != 0) { saved = g_err; rc = -1; }
            free(child);
            if (rc != 0) break;
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    free(pat);
    if (rc != 0) return fail_errno(saved ? saved : EIO);
    if (!RemoveDirectoryW(path)) {
        DWORD e = GetLastError();
        if (e != ERROR_FILE_NOT_FOUND && e != ERROR_PATH_NOT_FOUND) return fail_errno((int)e);
    }
    return 0;
}
#endif

int32_t ba_sos_remove_tree(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    int rc = win_remove_tree_w(w, 0);
    free(w);
    return rc;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int rc = unix_remove_tree(s, 0);
    free(s);
    return rc;
#endif
}

int32_t ba_sos_rename(const uint8_t *from, size_t fn, const uint8_t *to, size_t tn) {
#ifdef _WIN32
    wchar_t *wf = NULL, *wt = NULL;
    if (utf8_to_wide(from, fn, &wf) != 0) return -1;
    if (utf8_to_wide(to, tn, &wt) != 0) { free(wf); return -1; }
    static const DWORD delays[4] = {10, 20, 40, 80};
    BOOL ok = FALSE;
    DWORD e = 0;
    for (int attempt = 0; attempt < 5; attempt++) {
        ok = MoveFileExW(wf, wt, MOVEFILE_REPLACE_EXISTING);
        if (ok) break;
        e = GetLastError();
        if (attempt < 4 && (e == 5 || e == 32 || e == 33)) {
            Sleep(delays[attempt]);
            continue;
        }
        break;
    }
    free(wf);
    free(wt);
    if (!ok) return fail_errno((int)e);
    return 0;
#else
    char *sf = dup_cstr(from, fn);
    if (!sf) return -1;
    char *st = dup_cstr(to, tn);
    if (!st) { free(sf); return -1; }
    int rc = rename(sf, st);
    int e = errno;
    free(sf);
    free(st);
    if (rc != 0) return fail_errno(e);
    return 0;
#endif
}

int32_t ba_sos_sync_dir(const uint8_t *path, size_t n) {
#ifdef _WIN32
    (void)path; (void)n;
    return 0;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int fd = open(s, O_RDONLY | O_CLOEXEC);
    int e = errno;
    free(s);
    if (fd < 0) return fail_errno(e);
    int rc = fsync(fd);
    e = errno;
    close(fd);
    if (rc != 0 && e != EINVAL && e != ENOTSUP && e != EOPNOTSUPP) return fail_errno(e);
    return 0;
#endif
}

int32_t ba_sos_symlink(const uint8_t *target, size_t tn, const uint8_t *link, size_t ln) {
#ifdef _WIN32
    wchar_t *wt = NULL, *wl = NULL;
    if (utf8_to_wide(target, tn, &wt) != 0) return -1;
    if (utf8_to_wide(link, ln, &wl) != 0) { free(wt); return -1; }
    DWORD attrs = GetFileAttributesW(wt);
    DWORD flags = (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY))
                      ? SYMBOLIC_LINK_FLAG_DIRECTORY
                      : 0;
    BOOL ok = CreateSymbolicLinkW(wl, wt, flags | 0x2 /* ALLOW_UNPRIVILEGED_CREATE */);
    DWORD e = GetLastError();
    if (!ok && e == ERROR_INVALID_PARAMETER) {
        ok = CreateSymbolicLinkW(wl, wt, flags);
        e = GetLastError();
    }
    free(wt);
    free(wl);
    if (!ok) return fail_errno((int)e);
    return 0;
#else
    char *st = dup_cstr(target, tn);
    if (!st) return -1;
    char *sl = dup_cstr(link, ln);
    if (!sl) { free(st); return -1; }
    int rc = symlink(st, sl);
    int e = errno;
    free(st);
    free(sl);
    if (rc != 0) return fail_errno(e);
    return 0;
#endif
}

/* =========================================================================
 * Reparse points / symlink reads (Windows junction support)
 * ========================================================================= */
#ifdef _WIN32
static HANDLE win_open_reparse_point(const wchar_t *w, int write) {
    DWORD access = write ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    HANDLE h = CreateFileW(w, access,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) fail_errno((int)GetLastError());
    return h;
}

static int win_get_reparse_target(const wchar_t *w, char *out, size_t cap) {
    HANDLE h = win_open_reparse_point(w, 0);
    if (h == INVALID_HANDLE_VALUE) return -1;
    uint8_t *data = (uint8_t *)calloc(1, 16384);
    if (!data) { CloseHandle(h); return fail_errno(ENOMEM); }
    DWORD size = 0;
    BOOL ok = DeviceIoControl(h, FSCTL_GET_REPARSE_POINT, NULL, 0, data, 16383, &size, NULL);
    DWORD e = GetLastError();
    CloseHandle(h);
    if (!ok) { free(data); return fail_errno((int)e); }
    uint32_t tag = get_u32le(data);
    if (tag != 0xA0000003u /* IO_REPARSE_TAG_MOUNT_POINT */ &&
        tag != 0xA000000Cu /* IO_REPARSE_TAG_SYMLINK */) {
        free(data);
        return fail_errno(EINVAL);
    }
    /* Reparse header: tag DWORD, data len WORD, reserved WORD; then 8-byte
       offsets/lengths (plus a 4-byte Flags field for IO_REPARSE_TAG_SYMLINK). */
    size_t hdr = (tag == 0xA000000Cu) ? 20u : 16u;
    if ((size_t)size < hdr) {
        free(data);
        return fail_errno(EINVAL);
    }
    uint16_t sub_off = (uint16_t)(data[8] | ((uint16_t)data[9] << 8));
    uint16_t sub_len = (uint16_t)(data[10] | ((uint16_t)data[11] << 8));
    if (hdr + (size_t)sub_off + (size_t)sub_len > (size_t)size) {
        free(data);
        return fail_errno(EINVAL);
    }
    const uint8_t *wbytes = data + hdr + sub_off;
    size_t wchars = sub_len / 2;
    const uint16_t *w16 = (const uint16_t *)(const void *)wbytes;
    if (wchars >= 4 && w16[0] == '\\' && w16[1] == '?' && w16[2] == '?' && w16[3] == '\\') {
        w16 += 4;
        wchars -= 4;
    }
    if (wchars * 4 + 8 > cap) { free(data); return fail_errno(ENAMETOOLONG); }
    int n = WideCharToMultiByte(CP_UTF8, 0, (const wchar_t *)w16, (int)wchars, out,
                                (int)cap - 1, NULL, NULL);
    free(data);
    if (n < 0) return fail_errno(EINVAL);
    out[n] = 0;
    return 0;
}
#endif

int32_t ba_sos_readlink(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    char buf[4096];
    int rc = win_get_reparse_target(w, buf, sizeof(buf));
    DWORD e = GetLastError();
    free(w);
    if (rc != 0) return fail_errno((int)(e ? e : EINVAL));
    return tls_set_str(buf);
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    char buf[4096];
    ssize_t got = readlink(s, buf, sizeof(buf) - 1);
    int e = errno;
    free(s);
    if (got < 0) return fail_errno(e);
    buf[got] = 0;
    return tls_set(buf, (size_t)got);
#endif
}

#ifdef _WIN32
static int win_build_mount_point_reparse(const wchar_t *full, uint8_t *data, size_t cap, DWORD *out_total) {
    const wchar_t *tgt = full;
    if (wcsncmp(tgt, L"\\\\?\\", 4) == 0) tgt += 4;
    size_t tlen = wcslen(tgt);
    if (tlen > 2000) return fail_errno(ENAMETOOLONG);
    uint16_t sub_bytes = (uint16_t)((4u + tlen) * 2u);
    uint16_t print_bytes = (uint16_t)(tlen * 2u);
    uint16_t path_bytes = (uint16_t)(sub_bytes + 2u + print_bytes + 2u);
    /* ReparseDataLength covers the 8-byte MountPointReparseBuffer offset/length
       metadata (bytes 8..15) plus PathBuffer (bytes 16..16+path_bytes-1). */
    uint16_t reparse_data_len = (uint16_t)(8u + path_bytes);
    DWORD total = (DWORD)(8u + (DWORD)reparse_data_len);
    if ((size_t)total > cap) return fail_errno(ENAMETOOLONG);
    memset(data, 0, (size_t)total);
    put_u32le(data + 0, 0xA0000003u); /* IO_REPARSE_TAG_MOUNT_POINT */
    data[4] = (uint8_t)(reparse_data_len & 0xffu);
    data[5] = (uint8_t)(reparse_data_len >> 8);
    data[6] = 0; data[7] = 0;
    data[8] = 0; data[9] = 0; /* SubstituteNameOffset */
    data[10] = (uint8_t)(sub_bytes & 0xffu);
    data[11] = (uint8_t)(sub_bytes >> 8);
    uint16_t print_off = (uint16_t)(sub_bytes + 2u);
    data[12] = (uint8_t)(print_off & 0xffu);
    data[13] = (uint8_t)(print_off >> 8);
    data[14] = (uint8_t)(print_bytes & 0xffu);
    data[15] = (uint8_t)(print_bytes >> 8);
    uint16_t *u16 = (uint16_t *)(void *)(data + 16);
    u16[0] = '\\'; u16[1] = '?'; u16[2] = '?'; u16[3] = '\\';
    for (size_t i = 0; i < tlen; i++) u16[4 + i] = (uint16_t)tgt[i];
    u16[4 + tlen] = 0;
    for (size_t i = 0; i < tlen; i++) u16[4 + tlen + 1 + i] = (uint16_t)tgt[i];
    u16[4 + tlen + 1 + tlen] = 0;
    *out_total = total;
    return 0;
}
#endif

int32_t ba_sos_junction_create(const uint8_t *target, size_t tn, const uint8_t *link, size_t ln) {
#ifdef _WIN32
    wchar_t *wt = NULL, *wl = NULL;
    if (utf8_to_wide(target, tn, &wt) != 0) return -1;
    if (utf8_to_wide(link, ln, &wl) != 0) { free(wt); return -1; }
    /* Resolve target to a full NT path. */
    DWORD need = GetFullPathNameW(wt, 0, NULL, NULL);
    wchar_t *full = NULL;
    if (need > 0) {
        full = (wchar_t *)malloc(((size_t)need + 1) * sizeof(wchar_t));
        if (!full) { free(wt); free(wl); return fail_errno(ENOMEM); }
        DWORD got = GetFullPathNameW(wt, need, full, NULL);
        if (got == 0 || got >= need) { free(full); full = NULL; }
    }
    free(wt);
    if (!full) { free(wl); return fail_errno(EINVAL); }
    uint8_t data[16384];
    DWORD total = 0;
    if (win_build_mount_point_reparse(full, data, sizeof(data), &total) != 0) {
        free(full); free(wl); return -1;
    }
    int created_dir = 0;
    if (CreateDirectoryW(wl, NULL)) {
        created_dir = 1;
    } else {
        DWORD e = GetLastError();
        if (e != ERROR_ALREADY_EXISTS) { free(full); free(wl); return fail_errno((int)e); }
    }
    HANDLE h = win_open_reparse_point(wl, 1);
    if (h == INVALID_HANDLE_VALUE) {
        int saved = g_err;
        if (created_dir) (void)RemoveDirectoryW(wl);
        free(full); free(wl);
        g_err = saved;
        return -1;
    }
    DWORD written = 0;
    BOOL ok = DeviceIoControl(h, FSCTL_SET_REPARSE_POINT, data, total, NULL, 0, &written, NULL);
    DWORD e = GetLastError();
    CloseHandle(h);
    if (!ok && created_dir) (void)RemoveDirectoryW(wl);
    free(full);
    free(wl);
    if (!ok) return fail_errno((int)e);
    return 0;
#else
    (void)target; (void)tn; (void)link; (void)ln;
    return fail_errno(ENOTSUP);
#endif
}

int32_t ba_sos_junction_get(const uint8_t *link, size_t n) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(link, n, &w) != 0) return -1;
    char buf[4096];
    int rc = win_get_reparse_target(w, buf, sizeof(buf));
    DWORD e = GetLastError();
    free(w);
    if (rc != 0) return fail_errno((int)(e ? e : EINVAL));
    return tls_set_str(buf);
#else
    (void)link; (void)n;
    return fail_errno(ENOTSUP);
#endif
}

int32_t ba_sos_junction_retarget(const uint8_t *link, size_t ln, const uint8_t *target, size_t tn) {
#ifdef _WIN32
    wchar_t *wl = NULL, *wt = NULL;
    if (utf8_to_wide(link, ln, &wl) != 0) return -1;
    if (utf8_to_wide(target, tn, &wt) != 0) { free(wl); return -1; }
    HANDLE dh = win_open_reparse_point(wl, 1);
    if (dh == INVALID_HANDLE_VALUE) { free(wl); free(wt); return -1; }
    DWORD need = GetFullPathNameW(wt, 0, NULL, NULL);
    wchar_t *full = NULL;
    if (need > 0) {
        full = (wchar_t *)malloc(((size_t)need + 1) * sizeof(wchar_t));
        if (full) {
            DWORD got = GetFullPathNameW(wt, need, full, NULL);
            if (got == 0 || got >= need) { free(full); full = NULL; }
        }
    }
    free(wt);
    if (!full) { CloseHandle(dh); free(wl); return fail_errno(EINVAL); }
    uint8_t data[16384];
    DWORD total = 0;
    if (win_build_mount_point_reparse(full, data, sizeof(data), &total) != 0) {
        CloseHandle(dh); free(full); free(wl); return -1;
    }
    DWORD written = 0;
    BOOL ok = DeviceIoControl(dh, FSCTL_SET_REPARSE_POINT, data, total, NULL, 0, &written, NULL);
    DWORD e = GetLastError();
    CloseHandle(dh);
    free(full);
    free(wl);
    if (!ok) return fail_errno((int)e);
    return 0;
#else
    (void)link; (void)ln; (void)target; (void)tn;
    return fail_errno(ENOTSUP);
#endif
}

/* =========================================================================
 * Network filesystem classification
 * ========================================================================= */
int32_t ba_sos_fs_network_name(const uint8_t *path, size_t n) {
#ifdef _WIN32
    (void)path; (void)n;
    return tls_set_str("");
#elif defined(__linux__)
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    struct statfs fs;
    int rc = statfs(s, &fs);
    int e = errno;
    free(s);
    if (rc != 0) { g_err = e; return tls_set_str(""); }
    int64_t t = (int64_t)fs.f_type;
    const char *name = "";
    switch (t) {
        case 0x6969: name = "nfs"; break;
        case 0x517b: name = "smb"; break;
        case 0xff534d42LL: name = "cifs"; break;
        case 0xfe534d42LL: name = "smb2"; break;
        case 0x01021997: name = "9p"; break;
        case 0x00c36400: name = "ceph"; break;
        case 0x5346414f: name = "afs"; break;
        case 0x0bd00bd0: name = "lustre"; break;
        case 0x47504653: name = "gpfs"; break;
        case 0x65735546: name = "fuse"; break;
        default: break;
    }
    return tls_set_str(name);
#elif defined(__APPLE__)
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    struct statfs fs;
    int rc = statfs(s, &fs);
    int e = errno;
    free(s);
    if (rc != 0) { g_err = e; return tls_set_str(""); }
    const char *t = fs.f_fstypename;
    const char *name = "";
    if (strcmp(t, "nfs") == 0 || strcmp(t, "smbfs") == 0 ||
        strcmp(t, "afpfs") == 0 || strcmp(t, "webdav") == 0 ||
        strcmp(t, "cifs") == 0 || strcmp(t, "macfuse") == 0 ||
        strcmp(t, "osxfuse") == 0) {
        name = t;
    }
    return tls_set_str(name);
#else
    (void)path; (void)n;
    return tls_set_str("");
#endif
}

/* =========================================================================
 * Fork child-close table (Unix, 64 slots) and file opening
 * ========================================================================= */
#ifndef _WIN32
static _Atomic int32_t g_fork_fds[64];
static int g_fork_init_done = 0;
static pthread_once_t g_fork_once = PTHREAD_ONCE_INIT;

static void fork_close_child(void) {
    for (size_t i = 0; i < 64; i++) {
        int fd = atomic_load_explicit(&g_fork_fds[i], memory_order_seq_cst);
        if (fd >= 0) close(fd);
    }
}
static void fork_init(void) {
    for (size_t i = 0; i < 64; i++) atomic_store_explicit(&g_fork_fds[i], -1, memory_order_seq_cst);
    (void)pthread_atfork(NULL, NULL, fork_close_child);
    g_fork_init_done = 1;
}
static void fork_register_fd(int fd) {
    (void)pthread_once(&g_fork_once, fork_init);
    if (!g_fork_init_done) return;
    for (size_t i = 0; i < 64; i++) {
        int expected = -1;
        if (atomic_compare_exchange_strong_explicit(&g_fork_fds[i], &expected, fd,
                                                     memory_order_seq_cst, memory_order_seq_cst)) {
            return;
        }
    }
}
static void fork_forget_fd(int fd) {
    if (!g_fork_init_done) return;
    for (size_t i = 0; i < 64; i++) {
        int expected = fd;
        (void)atomic_compare_exchange_strong_explicit(&g_fork_fds[i], &expected, -1,
                                                       memory_order_seq_cst, memory_order_seq_cst);
    }
}
#endif

int64_t ba_sos_open_file(const uint8_t *path, size_t n, uint32_t kind, uint32_t mode,
                         int32_t nofollow) {
#ifdef _WIN32
    (void)mode;
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    DWORD access, disp;
    if (kind == 0u) { access = GENERIC_READ; disp = OPEN_EXISTING; }
    else if (kind == 1u) { access = GENERIC_READ | GENERIC_WRITE; disp = OPEN_ALWAYS; }
    else if (kind == 2u) { access = GENERIC_WRITE | GENERIC_READ; disp = OPEN_ALWAYS; }
    else if (kind == 3u) { access = GENERIC_WRITE; disp = CREATE_NEW; }
    else { free(w); return fail64(EINVAL); }
    DWORD flags = FILE_ATTRIBUTE_NORMAL;
    if (nofollow) flags |= FILE_FLAG_OPEN_REPARSE_POINT;
    HANDLE h = CreateFileW(w, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, disp, flags, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return fail64((int)GetLastError());
    if (nofollow) {
        BY_HANDLE_FILE_INFORMATION fi;
        if (GetFileInformationByHandle(h, &fi) &&
            (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            CloseHandle(h);
            return fail64(ELOOP);
        }
    }
    if (kind == 2u) {
        LARGE_INTEGER li; li.QuadPart = 0;
        SetFilePointerEx(h, li, NULL, FILE_END);
    }
    int64_t id = win_handle_add(h, 0, 0);
    if (id < 0) CloseHandle(h);
    return id;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int flags;
    if (kind == 0u) flags = O_RDONLY;
    else if (kind == 1u) flags = O_RDWR | O_CREAT;
    else if (kind == 2u) flags = O_WRONLY | O_CREAT | O_APPEND;
    else if (kind == 3u) flags = O_WRONLY | O_CREAT | O_EXCL;
    else { free(s); return fail64(EINVAL); }
    flags |= O_CLOEXEC;
    if (nofollow) flags |= O_NOFOLLOW;
    mode_t m = (mode_t)((mode ? mode : 0600u) & 0777u);
    int fd = open(s, flags, m);
    int e = errno;
    free(s);
    if (fd < 0) return fail64(e);
    return (int64_t)fd;
#endif
}

int64_t ba_sos_open_lock(const uint8_t *path, size_t n, int32_t create, int32_t readonly_fallback) {
#ifdef _WIN32
    (void)readonly_fallback;
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    DWORD access = create ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    DWORD disp = create ? OPEN_ALWAYS : OPEN_EXISTING;
    HANDLE h = CreateFileW(w, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, disp, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        if (create && readonly_fallback) {
            /* cannot retry without path; caller can fall back itself */
        }
        return fail64((int)e);
    }
    int64_t id = win_handle_add(h, 0, 0);
    if (id < 0) CloseHandle(h);
    return id;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int flags = create ? (O_RDWR | O_CREAT) : O_RDONLY;
    flags |= O_CLOEXEC;
    int fd = open(s, flags, 0600);
    int e = errno;
    if (fd < 0 && create && readonly_fallback) {
        int rflags = O_RDWR | O_CLOEXEC;
        fd = open(s, rflags);
        e = errno;
    }
    free(s);
    if (fd < 0) return fail64(e);
    fork_register_fd(fd);
    return (int64_t)fd;
#endif
}

int64_t ba_sos_open_dir(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return -1;
    HANDLE h = CreateFileW(w, FILE_LIST_DIRECTORY,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return fail64((int)e);
    int64_t id = win_handle_add(h, 0, 0);
    if (id < 0) CloseHandle(h);
    return id;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    int fd = open(s, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    int e = errno;
    free(s);
    if (fd < 0) return fail64(e);
    return (int64_t)fd;
#endif
}

int32_t ba_sos_close(int64_t fd) {
#ifdef _WIN32
    int is_sock = 0; HANDLE h = NULL; SOCKET s = 0;
    if (!win_handle_take(fd, &is_sock, &h, &s)) return fail_errno(EBADF);
    if (is_sock) { if (closesocket(s) == SOCKET_ERROR) return fail_errno(WSAGetLastError()); }
    else { if (!CloseHandle(h)) return fail_errno((int)GetLastError()); }
    (void)h;
    return 0;
#else
    if (fd < 0) return fail_errno(EBADF);
    fork_forget_fd((int)fd);
    if (close((int)fd) != 0) return fail_errno(errno);
    return 0;
#endif
}

/* =========================================================================
 * Descriptor read/write/truncate/fsync/same-file/flock
 * ========================================================================= */
int32_t ba_sos_fd_read_all(int64_t fd) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    LARGE_INTEGER zero; zero.QuadPart = 0;
    if (!SetFilePointerEx(h, zero, NULL, FILE_BEGIN)) return fail_errno((int)GetLastError());
    size_t cap = 4096, len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return fail_errno(ENOMEM);
    for (;;) {
        if (len + 4096 > cap) {
            size_t nc = cap * 2;
            uint8_t *nb = (uint8_t *)realloc(buf, nc);
            if (!nb) { free(buf); return fail_errno(ENOMEM); }
            buf = nb; cap = nc;
        }
        DWORD got = 0;
        if (!ReadFile(h, buf + len, (DWORD)(cap - len), &got, NULL)) {
            DWORD e = GetLastError();
            if (e == ERROR_HANDLE_EOF) break;
            free(buf);
            return fail_errno((int)e);
        }
        len += got;
        if (got == 0) break;
    }
    int32_t rc = tls_set(buf, len);
    free(buf);
    return rc;
#else
    if (fd < 0) return fail_errno(EINVAL);
    int f = (int)fd;
    size_t cap = 4096, len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return fail_errno(ENOMEM);
    for (;;) {
        if (len + 4096 > cap) {
            size_t nc = cap * 2;
            uint8_t *nb = (uint8_t *)realloc(buf, nc);
            if (!nb) { free(buf); return fail_errno(ENOMEM); }
            buf = nb; cap = nc;
        }
        ssize_t r = pread(f, buf + len, 4096, (off_t)len);
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            free(buf);
            return fail_errno(e);
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    int32_t rc = tls_set(buf, len);
    free(buf);
    return rc;
#endif
}

#ifdef _WIN32
static int win_write_all_handle(HANDLE h, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        DWORD chunk = (DWORD)((len - off) > 0x7fffffffeULL ? 0xfffffffeULL : (len - off));
        DWORD wrote = 0;
        if (!WriteFile(h, data + off, chunk, &wrote, NULL)) return fail_errno((int)GetLastError());
        if (wrote == 0) return fail_errno(EIO);
        off += wrote;
    }
    return 0;
}
#else
static int unix_write_all_fd(int fd, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return fail_errno(errno);
        }
        if (w == 0) return fail_errno(EIO);
        off += (size_t)w;
    }
    return 0;
}
#endif

int32_t ba_sos_fd_write_replace(int64_t fd, const uint8_t *data, size_t len) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    LARGE_INTEGER zero; zero.QuadPart = 0;
    if (!SetFilePointerEx(h, zero, NULL, FILE_BEGIN)) return fail_errno((int)GetLastError());
    if (!SetEndOfFile(h)) return fail_errno((int)GetLastError());
    int rc = win_write_all_handle(h, data, len);
    if (rc != 0) return rc;
    if (!FlushFileBuffers(h)) return fail_errno((int)GetLastError());
    return 0;
#else
    if (fd < 0) return fail_errno(EINVAL);
    int f = (int)fd;
    if (ftruncate(f, 0) != 0) return fail_errno(errno);
    if (lseek(f, 0, SEEK_SET) < 0) return fail_errno(errno);
    int rc = unix_write_all_fd(f, data, len);
    if (rc != 0) return rc;
    if (fsync(f) != 0) return fail_errno(errno);
    return 0;
#endif
}

int32_t ba_sos_fd_append(int64_t fd, const uint8_t *data, size_t len) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    LARGE_INTEGER li; li.QuadPart = 0;
    if (!SetFilePointerEx(h, li, NULL, FILE_END)) return fail_errno((int)GetLastError());
    return win_write_all_handle(h, data, len);
#else
    if (fd < 0) return fail_errno(EINVAL);
    int f = (int)fd;
    if (lseek(f, 0, SEEK_END) < 0) return fail_errno(errno);
    return unix_write_all_fd(f, data, len);
#endif
}

int32_t ba_sos_fd_truncate(int64_t fd, uint64_t len) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    LARGE_INTEGER li; li.QuadPart = (LONGLONG)len;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) return fail_errno((int)GetLastError());
    if (!SetEndOfFile(h)) return fail_errno((int)GetLastError());
    return 0;
#else
    if (fd < 0) return fail_errno(EINVAL);
    if (len > 0x7fffffffffffffffULL) return fail_errno(EOVERFLOW);
    if (ftruncate((int)fd, (off_t)len) != 0) return fail_errno(errno);
    return 0;
#endif
}

int32_t ba_sos_fd_fsync(int64_t fd) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    if (!FlushFileBuffers(h)) {
        DWORD e = GetLastError();
        if (e == ERROR_INVALID_HANDLE || e == ERROR_NOT_SUPPORTED) return 0;
        if (e == ERROR_ACCESS_DENIED) {
            BY_HANDLE_FILE_INFORMATION fi;
            if (GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                return 0;
        }
        return fail_errno((int)e);
    }
    return 0;
#else
    if (fd < 0) return fail_errno(EINVAL);
    if (fsync((int)fd) != 0) {
        int e = errno;
        if (e == EINVAL || e == ENOTSUP || e == EOPNOTSUPP) return 0;
        return fail_errno(e);
    }
    return 0;
#endif
}

int32_t ba_sos_same_file(int64_t fd, const uint8_t *path, size_t n) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return 0;
    wchar_t *w = NULL;
    if (utf8_to_wide(path, n, &w) != 0) return 0;
    HANDLE ph = CreateFileW(w, FILE_READ_ATTRIBUTES,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(w);
    if (ph == INVALID_HANDLE_VALUE) return 0;
    BY_HANDLE_FILE_INFORMATION a, b;
    int ok = GetFileInformationByHandle(h, &a) && GetFileInformationByHandle(ph, &b);
    CloseHandle(ph);
    if (!ok) return 0;
    uint64_t ia = ((uint64_t)a.nFileIndexHigh << 32) | (uint64_t)a.nFileIndexLow;
    uint64_t ib = ((uint64_t)b.nFileIndexHigh << 32) | (uint64_t)b.nFileIndexLow;
    return (a.dwVolumeSerialNumber == b.dwVolumeSerialNumber && ia == ib) ? 1 : 0;
#else
    if (fd < 0) return 0;
    char *p = dup_cstr(path, n);
    if (!p) return 0;
    struct stat a, b;
    int ok = fstat((int)fd, &a) == 0 && stat(p, &b) == 0;
    free(p);
    if (!ok) return 0;
    return (a.st_dev == b.st_dev && a.st_ino == b.st_ino) ? 1 : 0;
#endif
}

/* Lock helpers: one byte at 1 GiB on Windows so offset 0 stays readable. */
#ifdef _WIN32
static int win_lock_range(int64_t fd, int exclusive, int wait) {
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    DWORD flags = 0;
    if (exclusive) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (!wait) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    if (LockFileEx(h, flags, 0, 1, 0, &ov)) return 1;
    DWORD e = GetLastError();
    if (!wait && e == ERROR_LOCK_VIOLATION) { g_err = EWOULDBLOCK; return 0; }
    return fail_errno((int)e);
}
static int win_unlock_range(int64_t fd) {
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return fail_errno(EINVAL);
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    if (!UnlockFileEx(h, 0, 1, 0, &ov)) return fail_errno((int)GetLastError());
    return 0;
}
#else
static int unix_flock_call(int64_t fd, int op) {
    if (fd < 0) return fail_errno(EBADF);
    for (;;) {
        if (flock((int)fd, op) == 0) return 1;
        int e = errno;
        if (e == EINTR) continue;
        if (e == EWOULDBLOCK || e == EAGAIN) { g_err = EWOULDBLOCK; return 0; }
        return fail_errno(e);
    }
}
#endif

int32_t ba_sos_flock_try_ex(int64_t fd) {
#ifdef _WIN32
    return win_lock_range(fd, 1, 0);
#else
    int r = unix_flock_call(fd, LOCK_EX | LOCK_NB);
    return r < 0 ? -1 : r;
#endif
}
int32_t ba_sos_flock_ex(int64_t fd) {
#ifdef _WIN32
    int r = win_lock_range(fd, 1, 1);
    return r == 1 ? 0 : -1;
#else
    int r = unix_flock_call(fd, LOCK_EX);
    return r < 0 ? -1 : (r == 1 ? 0 : 0);
#endif
}
int32_t ba_sos_flock_try_sh(int64_t fd) {
#ifdef _WIN32
    return win_lock_range(fd, 0, 0);
#else
    int r = unix_flock_call(fd, LOCK_SH | LOCK_NB);
    return r < 0 ? -1 : r;
#endif
}
int32_t ba_sos_flock_sh(int64_t fd) {
#ifdef _WIN32
    int r = win_lock_range(fd, 0, 1);
    return r == 1 ? 0 : -1;
#else
    int r = unix_flock_call(fd, LOCK_SH);
    return r < 0 ? -1 : 0;
#endif
}
int32_t ba_sos_flock_unlock(int64_t fd) {
#ifdef _WIN32
    return win_unlock_range(fd);
#else
    if (fd < 0) return fail_errno(EBADF);
    if (flock((int)fd, LOCK_UN) != 0) return fail_errno(errno);
    return 0;
#endif
}

/* =========================================================================
 * AF_UNIX SOCK_STREAM sockets with timeouts
 * ========================================================================= */
#ifdef _WIN32
static BOOL CALLBACK win_wsa_init(PINIT_ONCE once, PVOID param, PVOID *ctx);
static int sup_deadline_init(uint64_t timeout_ms, uint64_t *out_deadline) {
    if (timeout_ms == UINT64_MAX) { *out_deadline = UINT64_MAX; return 0; }
    uint64_t now = ba_sos_mono_ms();
    *out_deadline = (timeout_ms > UINT64_MAX - now) ? UINT64_MAX : (now + timeout_ms);
    return 1;
}
static uint64_t sup_deadline_rem(int bounded, uint64_t deadline) {
    if (!bounded) return UINT64_MAX;
    uint64_t now = ba_sos_mono_ms();
    return now >= deadline ? 0u : (deadline - now);
}
static int win_sock_ready(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    static int ok = 0;
    if (InitOnceExecuteOnce(&once, win_wsa_init, NULL, NULL)) ok = 1;
    return ok ? 0 : fail_errno(EINVAL);
}
static BOOL CALLBACK win_wsa_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    WSADATA wd;
    return WSAStartup(MAKEWORD(2, 2), &wd) == 0 ? TRUE : FALSE;
}
static int win_poll_sock(SOCKET s, int events, uint64_t timeout_ms) {
    uint64_t deadline = 0;
    int bounded = sup_deadline_init(timeout_ms, &deadline);
    for (;;) {
        int wait_ms = -1;
        if (bounded) {
            uint64_t rem = sup_deadline_rem(1, deadline);
            wait_ms = (int)(rem > 0x7fffffffULL ? 0x7fffffffULL : rem);
        }
        WSAPOLLFD pfd;
        pfd.fd = s;
        pfd.events = (short)events;
        pfd.revents = 0;
        int r = WSAPoll(&pfd, 1, wait_ms);
        if (r > 0) {
            if (pfd.revents & (POLLERR | POLLNVAL)) {
                int soerr = 0, sl = (int)sizeof(soerr);
                if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&soerr, &sl) == 0 && soerr != 0) {
                    g_err = soerr;
                } else {
                    g_err = (pfd.revents & POLLNVAL) ? EBADF : ECONNRESET;
                }
                return -1;
            }
            return r;
        }
        if (r == 0) return 0;
        int e = WSAGetLastError();
        if (e == WSAEINTR) continue;
        g_err = e;
        return -1;
    }
}
#else
static int sup_deadline_init(uint64_t timeout_ms, uint64_t *out_deadline) {
    if (timeout_ms == UINT64_MAX) { *out_deadline = UINT64_MAX; return 0; }
    uint64_t now = ba_sos_mono_ms();
    *out_deadline = (timeout_ms > UINT64_MAX - now) ? UINT64_MAX : (now + timeout_ms);
    return 1;
}
static uint64_t sup_deadline_rem(int bounded, uint64_t deadline) {
    if (!bounded) return UINT64_MAX;
    uint64_t now = ba_sos_mono_ms();
    return now >= deadline ? 0u : (deadline - now);
}
static int unix_poll_one(int fd, short events, uint64_t timeout_ms, short *rev) {
    uint64_t deadline = 0;
    int bounded = sup_deadline_init(timeout_ms, &deadline);
    for (;;) {
        int wait_ms = -1;
        if (bounded) {
            uint64_t rem = sup_deadline_rem(1, deadline);
            wait_ms = (int)(rem > 0x7fffffffULL ? 0x7fffffffULL : rem);
        }
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = events;
        pfd.revents = 0;
        int r = poll(&pfd, 1, wait_ms);
        if (r > 0) {
            if (rev) *rev = pfd.revents;
            return 1;
        }
        if (r == 0) return 0;
        if (errno == EINTR) continue;
        g_err = errno;
        return -1;
    }
}
static int unix_sun_addr(const char *path, struct sockaddr_un *sun, socklen_t *len) {
    size_t n = strlen(path);
    if (n == 0 || n >= sizeof(sun->sun_path)) return fail_errno(EINVAL);
#if defined(__linux__)
    memset(sun, 0, sizeof(*sun));
    sun->sun_family = AF_UNIX;
    if (path[0] == '@') {
        memcpy(sun->sun_path + 1, path + 1, n - 1);
        *len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n);
    } else {
        memcpy(sun->sun_path, path, n + 1);
        *len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1);
    }
#else
    memset(sun, 0, sizeof(*sun));
    sun->sun_family = AF_UNIX;
    memcpy(sun->sun_path, path, n + 1);
    *len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1);
#endif
    return 0;
}
#endif

int64_t ba_sos_unix_connect(const uint8_t *path, size_t n, uint64_t timeout_ms) {
#ifdef _WIN32
    if (win_sock_ready() != 0) return -1;
    if (!path || n == 0 || n >= 108) return fail64(EINVAL);
    if (memchr(path, 0, n) != NULL) return fail64(EINVAL);
    SOCKET s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return fail64(WSAGetLastError());
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    memcpy(sun.sun_path, (const char *)path, n);
    sun.sun_path[n] = 0;
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1);
    /* Keep the socket non-blocking so timed reads and large writes cannot stall
       past their deadline when the peer stops draining. */
    u_long nb = 1;
    if (ioctlsocket(s, FIONBIO, &nb) == SOCKET_ERROR) {
        int e = WSAGetLastError(); closesocket(s); return fail64(e);
    }
    int rc = connect(s, (struct sockaddr *)&sun, alen);
    if (rc == SOCKET_ERROR) {
        int e = WSAGetLastError();
        if (e != WSAEWOULDBLOCK && e != WSAEINPROGRESS) { closesocket(s); return fail64(e); }
        int pr = win_poll_sock(s, POLLOUT, timeout_ms);
        if (pr == 0) { closesocket(s); g_err = ETIMEDOUT; return -2; }
        if (pr < 0) { int ee = g_err; closesocket(s); g_err = ee; return -1; }
        int soerr = 0, sl = (int)sizeof(soerr);
        if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&soerr, &sl) == SOCKET_ERROR) {
            int se = WSAGetLastError(); closesocket(s); return fail64(se);
        }
        if (soerr != 0) { closesocket(s); return fail64(soerr); }
    }
    int64_t id = win_handle_add(NULL, s, 1);
    if (id < 0) closesocket(s);
    return id;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    struct sockaddr_un sun;
    socklen_t alen = 0;
    if (unix_sun_addr(s, &sun, &alen) != 0) { int e = g_err; free(s); return fail64(e); }
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    int e = errno;
    free(s);
    if (fd < 0) return fail64(e);
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    /* Keep the socket non-blocking so timed reads and large writes cannot stall
       past their deadline when the peer stops draining. */
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
        e = errno; close(fd); return fail64(e);
    }
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int rc = connect(fd, (struct sockaddr *)&sun, alen);
    if (rc != 0 && errno != EINPROGRESS) {
        e = errno; close(fd); return fail64(e);
    }
    if (rc != 0) {
        short rev = 0;
        int pr = unix_poll_one(fd, POLLOUT, timeout_ms, &rev);
        if (pr == 0) { close(fd); g_err = ETIMEDOUT; return -2; }
        if (pr < 0) { e = g_err; close(fd); return fail64(e); }
        int soerr = 0;
        socklen_t sl = sizeof(soerr);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0) {
            e = errno; close(fd); return fail64(e);
        }
        if (soerr != 0) { close(fd); return fail64(soerr); }
    }
    return (int64_t)fd;
#endif
}

int64_t ba_sos_unix_listen(const uint8_t *path, size_t n) {
#ifdef _WIN32
    if (win_sock_ready() != 0) return -1;
    if (!path || n == 0 || n >= 108) return fail64(EINVAL);
    if (memchr(path, 0, n) != NULL) return fail64(EINVAL);
    SOCKET s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return fail64(WSAGetLastError());
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    memcpy(sun.sun_path, path, n);
    sun.sun_path[n] = 0;
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1);
    if (bind(s, (struct sockaddr *)&sun, alen) == SOCKET_ERROR) {
        int e = WSAGetLastError(); closesocket(s); return fail64(e);
    }
    if (listen(s, 128) == SOCKET_ERROR) {
        int e = WSAGetLastError(); closesocket(s); return fail64(e);
    }
    int64_t id = win_handle_add(NULL, s, 1);
    if (id < 0) closesocket(s);
    return id;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    struct sockaddr_un sun;
    socklen_t alen = 0;
    if (unix_sun_addr(s, &sun, &alen) != 0) { int e = g_err; free(s); return fail64(e); }
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    int e = errno;
    if (fd < 0) { free(s); return fail64(e); }
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    if (bind(fd, (struct sockaddr *)&sun, alen) != 0) {
        e = errno; close(fd); free(s); return fail64(e);
    }
    if (chmod(s, 0600) != 0) { (void)chmod(s, 0600); }
    if (listen(fd, 128) != 0) {
        e = errno; close(fd); unlink(s); free(s); return fail64(e);
    }
    free(s);
    return (int64_t)fd;
#endif
}

int64_t ba_sos_unix_accept(int64_t lfd, uint64_t timeout_ms) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(lfd, &h, &s, &is_sock) || !is_sock) return fail64(EINVAL);
    int pr = win_poll_sock(s, POLLIN, timeout_ms);
    if (pr == 0) { g_err = ETIMEDOUT; return -2; }
    if (pr < 0) return -1;
    SOCKET a = accept(s, NULL, NULL);
    if (a == INVALID_SOCKET) return fail64(WSAGetLastError());
    u_long nb = 1;
    if (ioctlsocket(a, FIONBIO, &nb) == SOCKET_ERROR) {
        int e = WSAGetLastError(); closesocket(a); return fail64(e);
    }
    int64_t id = win_handle_add(NULL, a, 1);
    if (id < 0) closesocket(a);
    return id;
#else
    if (lfd < 0) return fail64(EINVAL);
    short rev = 0;
    int pr = unix_poll_one((int)lfd, POLLIN, timeout_ms, &rev);
    if (pr == 0) { g_err = ETIMEDOUT; return -2; }
    if (pr < 0) return -1;
    int fd = accept((int)lfd, NULL, NULL);
    if (fd < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) return fail64(EAGAIN);
        return fail64(errno);
    }
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
        int e = errno; close(fd); return fail64(e);
    }
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    return (int64_t)fd;
#endif
}

int32_t ba_sos_sock_read(int64_t fd, uint64_t max, uint64_t timeout_ms) {
    if (max == 0) max = 1;
    if (max > (uint64_t)SIZE_MAX) return fail_errno(EMSGSIZE);
    uint8_t *buf = (uint8_t *)malloc((size_t)max);
    if (!buf) return fail_errno(ENOMEM);
    uint64_t deadline = 0;
    int bounded = sup_deadline_init(timeout_ms, &deadline);
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || !is_sock) { free(buf); return fail_errno(EINVAL); }
    for (;;) {
        uint64_t rem = sup_deadline_rem(bounded, deadline);
        int pr = win_poll_sock(s, POLLIN, rem);
        if (pr == 0) { free(buf); g_err = ETIMEDOUT; return -2; }
        if (pr < 0) { int e = g_err; free(buf); return fail_errno(e); }
        int r = recv(s, (char *)buf, (int)(max > 0x7fffffffULL ? 0x7fffffffULL : max), 0);
        if (r == SOCKET_ERROR) {
            int e = WSAGetLastError();
            if (e == WSAEWOULDBLOCK || e == WSAEINTR) {
                if (bounded && ba_sos_mono_ms() >= deadline) { free(buf); g_err = ETIMEDOUT; return -2; }
                continue;
            }
            free(buf);
            return fail_errno(e);
        }
        int32_t rc = tls_set(buf, (size_t)r);
        free(buf);
        return rc;
    }
#else
    if (fd < 0) { free(buf); return fail_errno(EINVAL); }
    int rflags = 0;
#if defined(MSG_DONTWAIT)
    rflags |= MSG_DONTWAIT;
#endif
    for (;;) {
        uint64_t rem = sup_deadline_rem(bounded, deadline);
        short rev = 0;
        int pr = unix_poll_one((int)fd, POLLIN, rem, &rev);
        if (pr == 0) { free(buf); g_err = ETIMEDOUT; return -2; }
        if (pr < 0) { int e = g_err; free(buf); return fail_errno(e); }
        ssize_t r = recv((int)fd, buf, (size_t)max, rflags);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                if (bounded && ba_sos_mono_ms() >= deadline) { free(buf); g_err = ETIMEDOUT; return -2; }
                continue;
            }
            int e = errno; free(buf); return fail_errno(e);
        }
        int32_t rc = tls_set(buf, (size_t)r);
        free(buf);
        return rc;
    }
#endif
}

int32_t ba_sos_sock_read_exact(int64_t fd, uint64_t n, uint64_t timeout_ms) {
    if (n > (uint64_t)SIZE_MAX) return fail_errno(EMSGSIZE);
    uint8_t *buf = n ? (uint8_t *)malloc((size_t)n) : NULL;
    if (n && !buf) return fail_errno(ENOMEM);
    uint64_t got = 0;
    uint64_t deadline = 0;
    int bounded = sup_deadline_init(timeout_ms, &deadline);
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || !is_sock) { free(buf); return fail_errno(EINVAL); }
    while (got < n) {
        uint64_t rem = sup_deadline_rem(bounded, deadline);
        int pr = win_poll_sock(s, POLLIN, rem);
        if (pr == 0) { free(buf); g_err = ETIMEDOUT; return -2; }
        if (pr < 0) { int e = g_err; free(buf); return fail_errno(e); }
        DWORD want = (DWORD)((n - got) > 0x7fffffffULL ? 0x7fffffffULL : (n - got));
        int r = recv(s, (char *)buf + got, (int)want, 0);
        if (r == SOCKET_ERROR) {
            int e = WSAGetLastError();
            if (e == WSAEINTR || e == WSAEWOULDBLOCK) {
                if (bounded && ba_sos_mono_ms() >= deadline) { free(buf); g_err = ETIMEDOUT; return -2; }
                continue;
            }
            free(buf);
            return fail_errno(e);
        }
        if (r == 0) {
            if (got == 0) { free(buf); return 1; }
            free(buf); return fail_errno(ECONNRESET);
        }
        got += (uint64_t)r;
        if (bounded) (void)sup_deadline_init(timeout_ms, &deadline);
    }
#else
    if (fd < 0) { free(buf); return fail_errno(EINVAL); }
    int rflags = 0;
#if defined(MSG_DONTWAIT)
    rflags |= MSG_DONTWAIT;
#endif
    while (got < n) {
        uint64_t rem = sup_deadline_rem(bounded, deadline);
        short rev = 0;
        int pr = unix_poll_one((int)fd, POLLIN, rem, &rev);
        if (pr == 0) { free(buf); g_err = ETIMEDOUT; return -2; }
        if (pr < 0) { int e = g_err; free(buf); return fail_errno(e); }
        ssize_t r = recv((int)fd, buf + got, (size_t)(n - got), rflags);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                if (bounded && ba_sos_mono_ms() >= deadline) { free(buf); g_err = ETIMEDOUT; return -2; }
                continue;
            }
            int e = errno; free(buf); return fail_errno(e);
        }
        if (r == 0) {
            if (got == 0) { free(buf); return 1; }
            free(buf); return fail_errno(ECONNRESET);
        }
        got += (uint64_t)r;
        if (bounded) (void)sup_deadline_init(timeout_ms, &deadline);
    }
#endif
    int32_t rc = tls_set(buf, (size_t)n);
    free(buf);
    return rc;
}

int32_t ba_sos_sock_write_all(int64_t fd, const uint8_t *data, size_t len, uint64_t timeout_ms) {
    if (len > 0 && !data) return fail_errno(EINVAL);
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || !is_sock) return fail_errno(EINVAL);
    u_long nb = 1;
    (void)ioctlsocket(s, FIONBIO, &nb);
#else
    if (fd < 0) return fail_errno(EINVAL);
    int sflags = 0;
#if defined(MSG_NOSIGNAL)
    sflags |= MSG_NOSIGNAL;
#endif
#if defined(MSG_DONTWAIT)
    sflags |= MSG_DONTWAIT;
#endif
#endif
    uint64_t deadline = 0;
    int bounded = sup_deadline_init(timeout_ms, &deadline);
    size_t off = 0;
    while (off < len) {
        uint64_t rem = sup_deadline_rem(bounded, deadline);
#ifdef _WIN32
        int pr = win_poll_sock(s, POLLOUT, rem);
        if (pr == 0) { g_err = ETIMEDOUT; return -2; }
        if (pr < 0) return -1;
        size_t avail = len - off;
        int chunk = (int)(avail > (1024u * 1024u) ? (1024u * 1024u) : avail);
        int w = send(s, (const char *)data + off, chunk, 0);
        if (w == SOCKET_ERROR) {
            int e = WSAGetLastError();
            if (e == WSAEINTR || e == WSAEWOULDBLOCK) {
                if (bounded && ba_sos_mono_ms() >= deadline) { g_err = ETIMEDOUT; return -2; }
                continue;
            }
            return fail_errno(e);
        }
        if (w == 0) return fail_errno(EPIPE);
        off += (size_t)w;
        if (bounded) (void)sup_deadline_init(timeout_ms, &deadline);
#else
        short rev = 0;
        int pr = unix_poll_one((int)fd, POLLOUT, rem, &rev);
        if (pr == 0) { g_err = ETIMEDOUT; return -2; }
        if (pr < 0) return -1;
        ssize_t w = send((int)fd, data + off, len - off, sflags);
        if (w < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                if (bounded && ba_sos_mono_ms() >= deadline) { g_err = ETIMEDOUT; return -2; }
                continue;
            }
            return fail_errno(errno);
        }
        if (w == 0) return fail_errno(EPIPE);
        off += (size_t)w;
        if (bounded) (void)sup_deadline_init(timeout_ms, &deadline);
#endif
    }
    return 0;
}

int32_t ba_sos_sock_poll_read(int64_t fd, uint64_t timeout_ms) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || !is_sock) return -1;
    int pr = win_poll_sock(s, POLLIN, timeout_ms);
    return pr < 0 ? -1 : (pr == 0 ? 0 : 1);
#else
    if (fd < 0) return -1;
    short rev = 0;
    int pr = unix_poll_one((int)fd, POLLIN, timeout_ms, &rev);
    return pr < 0 ? -1 : (pr == 0 ? 0 : 1);
#endif
}

int32_t ba_sos_sock_shutdown(int64_t fd) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || !is_sock) return fail_errno(EINVAL);
    if (shutdown(s, SD_BOTH) == SOCKET_ERROR) return fail_errno(WSAGetLastError());
    return 0;
#else
    if (fd < 0) return fail_errno(EINVAL);
    if (shutdown((int)fd, SHUT_RDWR) != 0) return fail_errno(errno);
    return 0;
#endif
}

/* =========================================================================
 * Wake objects: AF_UNIX datagram on Unix, named event + marker on Windows
 * ========================================================================= */
#ifdef _WIN32
static uint64_t fnv1a64_bytes(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}
static int win_wake_event_name(const uint8_t *path, size_t n, wchar_t *out, size_t out_wchars) {
    /* path = <dir>/wake-<pid>-<hexhash>.sock */
    if (!path || n == 0) return -1;
    const char *p = (const char *)path;
    size_t base_at = n;
    for (size_t i = n; i > 0; i--) {
        if (p[i - 1] == '/' || p[i - 1] == '\\') { base_at = i; break; }
    }
    if (base_at == n) return -1; /* require parent dir */
    size_t dir_len = base_at;
    while (dir_len > 1 && (p[dir_len - 1] == '/' || p[dir_len - 1] == '\\')) dir_len--;
    const char *base = p + base_at;
    size_t blen = n - base_at;
    if (blen < 5 || strncmp(base, "wake-", 5) != 0) return -1;
    if (blen < 11 || memcmp(base + blen - 5, ".sock", 5) != 0) return -1;
    const char *rest = base + 5;
    size_t rest_len = blen - 5 - 5;
    const char *dash = NULL;
    for (size_t i = 0; i < rest_len; i++) if (rest[i] == '-') { dash = rest + i; break; }
    if (!dash) return -1;
    char pidbuf[32];
    size_t plen = (size_t)(dash - rest);
    if (plen == 0 || plen >= sizeof(pidbuf)) return -1;
    memcpy(pidbuf, rest, plen);
    pidbuf[plen] = 0;
    char *endp = NULL;
    unsigned long pid = strtoul(pidbuf, &endp, 10);
    if (!endp || *endp != 0) return -1;
    char hashbuf[32];
    size_t hlen = rest_len - plen - 1;
    if (hlen == 0 || hlen >= sizeof(hashbuf)) return -1;
    memcpy(hashbuf, dash + 1, hlen);
    hashbuf[hlen] = 0;
    uint64_t hash = 0;
    if (parse_u64_hex(hashbuf, &hash) != 0) return -1;
    uint64_t dirfnv = fnv1a64_bytes(p, dir_len);
    int wrote = _snwprintf(out, out_wchars, L"Local\\baku-wake-%016llx-%lu-%016llx",
                           (unsigned long long)dirfnv, pid, (unsigned long long)hash);
    if (wrote < 0 || (size_t)wrote >= out_wchars) return -1;
    out[wrote] = 0;
    return 0;
}
#endif

int64_t ba_sos_wake_bind(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t name[256];
    if (win_wake_event_name(path, n, name, 256) != 0) return fail64(EINVAL);
    HANDLE ev = CreateEventW(NULL, TRUE, FALSE, name);
    if (!ev) return fail64((int)GetLastError());
    wchar_t *wp = NULL;
    if (utf8_to_wide(path, n, &wp) != 0) { CloseHandle(ev); return -1; }
    HANDLE mf = CreateFileW(wp, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wp);
    if (mf != INVALID_HANDLE_VALUE) CloseHandle(mf);
    int64_t id = win_handle_add(ev, 0, 0);
    if (id < 0) CloseHandle(ev);
    return id;
#else
    char *s = dup_cstr(path, n);
    if (!s) return -1;
    (void)unlink(s);
    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0) { int e = errno; free(s); return fail64(e); }
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    struct sockaddr_un sun;
    socklen_t alen = 0;
    if (unix_sun_addr(s, &sun, &alen) != 0 || bind(fd, (struct sockaddr *)&sun, alen) != 0) {
        int e = g_err ? g_err : errno;
        close(fd);
        free(s);
        return fail64(e);
    }
    free(s);
    return (int64_t)fd;
#endif
}

int32_t ba_sos_wake_wait(int64_t fd, uint64_t timeout_ms) {
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock) return -1;
    DWORD wait = timeout_ms >= 0xffffffffULL ? INFINITE : (DWORD)timeout_ms;
    DWORD r = WaitForSingleObject(h, wait);
    if (r == WAIT_OBJECT_0) {
        ResetEvent(h);
        return 1;
    }
    if (r == WAIT_TIMEOUT) return 0;
    return -1;
#else
    if (fd < 0) return -1;
    short rev = 0;
    int pr = unix_poll_one((int)fd, POLLIN, timeout_ms, &rev);
    if (pr <= 0) return pr;
    char b = 0;
    (void)recv((int)fd, &b, 1, MSG_DONTWAIT);
    return 1;
#endif
}

int32_t ba_sos_wake_send(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t name[256];
    if (win_wake_event_name(path, n, name, 256) != 0) return 0;
    HANDLE ev = OpenEventW(EVENT_MODIFY_STATE, FALSE, name);
    if (ev) {
        SetEvent(ev);
        CloseHandle(ev);
    }
    return 0;
#else
    char *s = dup_cstr(path, n);
    if (!s) return 0;
    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd >= 0) {
        (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        struct sockaddr_un sun;
        socklen_t alen = 0;
        if (unix_sun_addr(s, &sun, &alen) == 0) {
            char byte = 0;
            (void)sendto(fd, &byte, 1, 0, (struct sockaddr *)&sun, alen);
        }
        close(fd);
    }
    free(s);
    return 0;
#endif
}

/* =========================================================================
 * Process liveness, CPU time, signalling, wait, detached spawn
 * ========================================================================= */
#if defined(__linux__)
#ifndef __NR_pidfd_open
#define __NR_pidfd_open 434
#endif
#ifndef __NR_pidfd_send_signal
#define __NR_pidfd_send_signal 424
#endif
#endif

int32_t ba_sos_proc_alive(uint32_t pid, uint64_t created_at) {
#ifdef _WIN32
    if (pid == 0) return 0;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) {
        DWORD e = GetLastError();
        return (e == ERROR_ACCESS_DENIED) ? 1 : 0;
    }
    DWORD code = 0;
    int ok = GetExitCodeProcess(h, &code) != 0;
    int alive = ok && code == STILL_ACTIVE;
    if (alive && created_at != 0) {
        FILETIME c, e, k, u;
        if (GetProcessTimes(h, &c, &e, &k, &u)) {
            if (filetime_ticks(&c) != created_at) alive = 0;
        }
    }
    CloseHandle(h);
    return alive;
#else
    (void)created_at;
    if (pid == 0 || pid > 0x7fffffffU) return 0;
    if (kill((pid_t)pid, 0) != 0 && errno != EPERM) return 0;
#if defined(__linux__)
    char path[64];
    snprintf(path, sizeof(path), "/proc/%u/stat", (unsigned)pid);
    FILE *f = fopen(path, "rb");
    if (f) {
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = 0;
        char *rp = strrchr(buf, ')');
        if (rp) {
            char *p = rp + 1;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == 'Z') return 0;
        }
    } else if (errno == ENOENT) {
        struct stat st;
        if (stat("/proc/self/stat", &st) == 0) return 0;
    }
#endif
    return 1;
#endif
}

uint64_t ba_sos_proc_created_at(uint32_t pid) {
#ifdef _WIN32
    if (pid == 0) return 0;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return 0;
    FILETIME c, e, k, u;
    int ok = GetProcessTimes(h, &c, &e, &k, &u);
    CloseHandle(h);
    return ok ? filetime_ticks(&c) : 0;
#else
    (void)pid;
    return 0;
#endif
}

uint64_t ba_sos_proc_cpu_ns(uint32_t pid) {
#ifdef _WIN32
    if (pid == 0) return 0;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return 0;
    FILETIME c, e, k, u;
    int ok = GetProcessTimes(h, &c, &e, &k, &u);
    CloseHandle(h);
    if (!ok) return 0;
    uint64_t ku = filetime_ticks(&k);
    uint64_t uu = filetime_ticks(&u);
    uint64_t sum = (ku > UINT64_MAX - uu) ? UINT64_MAX : ku + uu;
    if (sum > UINT64_MAX / 100ULL) return UINT64_MAX;
    return sum * 100ULL;
#elif defined(__linux__)
    char path[64];
    snprintf(path, sizeof(path), "/proc/%u/stat", (unsigned)pid);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = 0;
    char *rp = strrchr(buf, ')');
    if (!rp) return 0;
    char *save = NULL;
    int idx = 0;
    uint64_t utime = 0, stime = 0;
    for (char *tok = strtok_r(rp + 1, " \t\n", &save); tok; tok = strtok_r(NULL, " \t\n", &save), idx++) {
        if (idx == 11) utime = strtoull(tok, NULL, 10);
        if (idx == 12) { stime = strtoull(tok, NULL, 10); break; }
    }
    long ticks = sysconf(_SC_CLK_TCK);
    if (ticks <= 0) return 0;
    long double ns = (long double)(utime + stime) * 1000000000.0L / (long double)ticks;
    return (uint64_t)ns;
#elif defined(__APPLE__)
    struct proc_taskinfo info;
    memset(&info, 0, sizeof(info));
    int sz = (int)sizeof(info);
    int r = proc_pidinfo((int)pid, PROC_PIDTASKINFO, 0, &info, sz);
    if (r != sz) return 0;
    return (uint64_t)info.pti_total_user + (uint64_t)info.pti_total_system;
#else
    (void)pid;
    return 0;
#endif
}

int64_t ba_sos_pidfd_open(uint32_t pid) {
#if defined(__linux__)
    long fd = syscall(__NR_pidfd_open, (pid_t)pid, 0);
    if (fd < 0) {
        int e = errno;
        return fail64(e);
    }
    (void)fcntl((int)fd, F_SETFD, FD_CLOEXEC);
    return (int64_t)fd;
#else
    (void)pid;
    return fail64(ENOSYS);
#endif
}

int32_t ba_sos_pidfd_send(int64_t pidfd, int32_t sig_kill) {
#if defined(__linux__)
    if (pidfd < 0) return fail_errno(EINVAL);
    int sig = sig_kill ? SIGKILL : SIGTERM;
    long rc = syscall(__NR_pidfd_send_signal, (int)pidfd, sig, NULL, 0);
    if (rc == 0) return 0;
    int e = errno;
    if (e == ESRCH) return 1;
    return fail_errno(e);
#else
    (void)pidfd; (void)sig_kill;
    return fail_errno(ENOSYS);
#endif
}

int32_t ba_sos_proc_signal(uint32_t pid, uint64_t created_at, int32_t sig_kill) {
#ifdef _WIN32
    (void)sig_kill;
    if (pid == 0) return 1;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, FALSE, pid);
    if (!h) {
        DWORD e = GetLastError();
        if (e == ERROR_INVALID_PARAMETER) return 1;
        return fail_errno((int)e);
    }
    if (created_at != 0) {
        FILETIME c, e, k, u;
        int ok = GetProcessTimes(h, &c, &e, &k, &u);
        if (!ok) { CloseHandle(h); return 1; }
        if (filetime_ticks(&c) != created_at) { CloseHandle(h); return 1; }
    }
    BOOL term = TerminateProcess(h, 1);
    DWORD te = GetLastError();
    CloseHandle(h);
    if (term) return 0;
    if (te == ERROR_INVALID_PARAMETER) return 1;
    return fail_errno((int)te);
#else
    (void)created_at;
    if (pid == 0) return 1;
#if defined(__linux__)
    long pfd = syscall(__NR_pidfd_open, (pid_t)pid, 0);
    if (pfd < 0) {
        int e = errno;
        if (e == ESRCH) return 1;
        if (e == ENOSYS) {
            /* older kernels: plain kill fallback */
        } else return fail_errno(e);
    } else {
        int sig = sig_kill ? SIGKILL : SIGTERM;
        long rc = syscall(__NR_pidfd_send_signal, (int)pfd, sig, NULL, 0);
        int e = errno;
        close((int)pfd);
        if (rc == 0) return 0;
        if (e == ESRCH) return 1;
        return fail_errno(e);
    }
#endif
    int sig = sig_kill ? SIGKILL : SIGTERM;
    if (kill((pid_t)pid, sig) == 0) return 0;
    int e = errno;
    if (e == ESRCH) return 1;
    return fail_errno(e);
#endif
}

#ifdef _WIN32
/* Retain spawned child process handles until reaped by ba_sos_waitpid_nb or
   handed to ba_sos_reap_child_async, so fast-exiting daemons keep their exit
   code instead of disappearing before OpenProcess runs. */
typedef struct win_child_node {
    uint32_t pid;
    HANDLE h;
    struct win_child_node *next;
} win_child_node;

static sup_mutex g_wc_mtx = SUP_MUTEX_INIT;
static win_child_node *g_wc_head = NULL;

static void win_child_put(uint32_t pid, HANDLE h) {
    if (!h || h == INVALID_HANDLE_VALUE) return;
    win_child_node *n = (win_child_node *)calloc(1, sizeof(*n));
    if (!n) { CloseHandle(h); return; }
    n->pid = pid;
    n->h = h;
    HANDLE stale = NULL;
    sup_mtx_lock(&g_wc_mtx);
    win_child_node **pp = &g_wc_head;
    while (*pp) {
        if ((*pp)->pid == pid) {
            win_child_node *old = *pp;
            *pp = old->next;
            stale = old->h;
            free(old);
            break;
        }
        pp = &(*pp)->next;
    }
    n->next = g_wc_head;
    g_wc_head = n;
    sup_mtx_unlock(&g_wc_mtx);
    if (stale) CloseHandle(stale);
}

static HANDLE win_child_take(uint32_t pid) {
    HANDLE out = NULL;
    sup_mtx_lock(&g_wc_mtx);
    win_child_node **pp = &g_wc_head;
    while (*pp) {
        if ((*pp)->pid == pid) {
            win_child_node *old = *pp;
            *pp = old->next;
            out = old->h;
            free(old);
            break;
        }
        pp = &(*pp)->next;
    }
    sup_mtx_unlock(&g_wc_mtx);
    return out;
}

static int win_child_poll(uint32_t pid, int32_t *out_pair, int *out_err) {
    sup_mtx_lock(&g_wc_mtx);
    win_child_node **pp = &g_wc_head;
    while (*pp && (*pp)->pid != pid) pp = &(*pp)->next;
    if (!*pp) {
        sup_mtx_unlock(&g_wc_mtx);
        return 0;
    }
    HANDLE h = (*pp)->h;
    DWORD wr = WaitForSingleObject(h, 0);
    if (wr == WAIT_TIMEOUT) {
        sup_mtx_unlock(&g_wc_mtx);
        out_pair[0] = 0; out_pair[1] = 0;
        *out_err = 0;
        return 1;
    }
    win_child_node *old = *pp;
    *pp = old->next;
    free(old);
    sup_mtx_unlock(&g_wc_mtx);
    if (wr != WAIT_OBJECT_0) {
        int e = (int)GetLastError();
        CloseHandle(h);
        *out_err = e ? e : EIO;
        return 1;
    }
    DWORD code = 0;
    int ok = GetExitCodeProcess(h, &code) != 0;
    int e2 = (int)GetLastError();
    CloseHandle(h);
    if (!ok) {
        *out_err = e2 ? e2 : EIO;
        return 1;
    }
    out_pair[0] = 1; out_pair[1] = (int32_t)code;
    *out_err = 0;
    return 1;
}
#endif

int32_t ba_sos_waitpid_nb(uint32_t pid, int32_t *out_pair, size_t out_len) {
    if (!out_pair || out_len < 2) return fail_errno(EINVAL);
#ifdef _WIN32
    if (pid == 0) return fail_errno(EINVAL);
    int werr = 0;
    if (win_child_poll(pid, out_pair, &werr)) {
        if (werr != 0) return fail_errno(werr);
        return 0;
    }
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) {
        DWORD e = GetLastError();
        if (e == ERROR_INVALID_PARAMETER) {
            /* PID no longer exists: exited without a retained handle. */
            out_pair[0] = 3; out_pair[1] = 0;
            return 0;
        }
        return fail_errno((int)e);
    }
    DWORD wr = WaitForSingleObject(h, 0);
    if (wr == WAIT_TIMEOUT) {
        CloseHandle(h);
        out_pair[0] = 0; out_pair[1] = 0;
        return 0;
    }
    if (wr != WAIT_OBJECT_0) {
        int e = (int)GetLastError();
        CloseHandle(h);
        return fail_errno(e);
    }
    DWORD code = 0;
    int ok = GetExitCodeProcess(h, &code) != 0;
    int e2 = (int)GetLastError();
    CloseHandle(h);
    if (!ok) return fail_errno(e2);
    out_pair[0] = 1; out_pair[1] = (int32_t)code;
    return 0;
#else
    if (pid == 0) return fail_errno(EINVAL);
    int status = 0;
    pid_t r;
    do {
        r = waitpid((pid_t)pid, &status, WNOHANG);
    } while (r < 0 && errno == EINTR);
    if (r < 0) return fail_errno(errno);
    if (r == 0) { out_pair[0] = 0; out_pair[1] = 0; return 0; }
    if (WIFEXITED(status)) {
        out_pair[0] = 1; out_pair[1] = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        out_pair[0] = 2; out_pair[1] = WTERMSIG(status);
    } else {
        out_pair[0] = 0; out_pair[1] = 0;
    }
    return 0;
#endif
}

/* ---- Detached child reaper (prevents zombies in long-lived supervisors) ---- */
static void sup_write_exit_record(const char *path, uint32_t pid,
                                  int has_code, int code,
                                  int has_sig, int sig) {
    if (!path || path[0] == '\0') return;
    char body[256];
    char code_s[32], sig_s[32];
    if (has_code) snprintf(code_s, sizeof(code_s), "%d", code);
    else snprintf(code_s, sizeof(code_s), "null");
    if (has_sig) snprintf(sig_s, sizeof(sig_s), "%d", sig);
    else snprintf(sig_s, sizeof(sig_s), "null");
    int blen = snprintf(body, sizeof(body),
                        "{\"pid\":%u,\"code\":%s,\"signal\":%s,\"oom_hint\":%s}",
                        (unsigned)pid, code_s, sig_s,
                        (has_sig && sig == 9) ? "true" : "false");
    if (blen <= 0 || (size_t)blen >= sizeof(body)) return;
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 64);
    if (!tmp) return;
#ifdef _WIN32
    static volatile LONG g_reap_seq = 0;
    LONG seq = InterlockedIncrement(&g_reap_seq);
    snprintf(tmp, plen + 64, "%s.tmp.%lu.%ld", path,
             (unsigned long)GetCurrentProcessId(), (long)seq);
    wchar_t *wtmp = NULL, *wpath = NULL;
    if (utf8_to_wide((const uint8_t *)tmp, strlen(tmp), &wtmp) == 0 &&
        utf8_to_wide((const uint8_t *)path, plen, &wpath) == 0) {
        HANDLE fh = CreateFileW(wtmp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                                FILE_ATTRIBUTE_NORMAL, NULL);
        if (fh != INVALID_HANDLE_VALUE) {
            DWORD written = 0;
            BOOL ok = WriteFile(fh, body, (DWORD)blen, &written, NULL);
            CloseHandle(fh);
            if (ok && written == (DWORD)blen) {
                if (!MoveFileExW(wtmp, wpath, MOVEFILE_REPLACE_EXISTING)) {
                    (void)DeleteFileW(wtmp);
                }
            } else {
                (void)DeleteFileW(wtmp);
            }
        }
    }
    free(wtmp);
    free(wpath);
#else
    static _Atomic uint64_t g_reap_seq = 0;
    uint64_t seq = atomic_fetch_add_explicit(&g_reap_seq, 1u, memory_order_relaxed) + 1u;
    snprintf(tmp, plen + 64, "%s.tmp.%ld.%llu", path,
             (long)getpid(), (unsigned long long)seq);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd >= 0) {
        size_t off = 0;
        int ok = 1;
        while (off < (size_t)blen) {
            ssize_t w = write(fd, body + off, (size_t)blen - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                ok = 0;
                break;
            }
            if (w == 0) { ok = 0; break; }
            off += (size_t)w;
        }
        if (close(fd) != 0) ok = 0;
        if (!ok || rename(tmp, path) != 0) {
            (void)unlink(tmp);
        }
    }
#endif
    free(tmp);
}

typedef struct sup_reap_arg {
    uint32_t pid;
    char *exit_path;
#ifdef _WIN32
    HANDLE h;
#endif
} sup_reap_arg;

#ifdef _WIN32
static DWORD WINAPI sup_reap_thread(LPVOID raw) {
    sup_reap_arg *arg = (sup_reap_arg *)raw;
    int has_code = 0, code = 0;
    if (arg->h) {
        DWORD wr = WaitForSingleObject(arg->h, INFINITE);
        DWORD ec = 0;
        if (wr == WAIT_OBJECT_0 && GetExitCodeProcess(arg->h, &ec)) {
            has_code = 1;
            code = (int)ec;
        }
        CloseHandle(arg->h);
    }
    sup_write_exit_record(arg->exit_path, arg->pid, has_code, code, 0, 0);
    free(arg->exit_path);
    free(arg);
    return 0;
}
#else
static void *sup_reap_thread(void *raw) {
    sup_reap_arg *arg = (sup_reap_arg *)raw;
    int status = 0;
    pid_t r;
    do {
        r = waitpid((pid_t)arg->pid, &status, 0);
    } while (r < 0 && errno == EINTR);
    int has_code = 0, code = 0, has_sig = 0, sig = 0;
    if (r > 0) {
        if (WIFEXITED(status)) { has_code = 1; code = WEXITSTATUS(status); }
        else if (WIFSIGNALED(status)) { has_sig = 1; sig = WTERMSIG(status); }
    }
    sup_write_exit_record(arg->exit_path, arg->pid, has_code, code, has_sig, sig);
    free(arg->exit_path);
    free(arg);
    return NULL;
}
#endif

int32_t ba_sos_reap_child_async(uint32_t pid, const uint8_t *exit_path, size_t exit_len) {
    if (pid == 0) return fail_errno(EINVAL);
    sup_reap_arg *arg = (sup_reap_arg *)calloc(1, sizeof(*arg));
    if (!arg) return fail_errno(ENOMEM);
    arg->pid = pid;
    if (exit_len > 0) {
        if (!exit_path || memchr(exit_path, 0, exit_len) != NULL) {
            free(arg);
            return fail_errno(EINVAL);
        }
        arg->exit_path = (char *)malloc(exit_len + 1u);
        if (!arg->exit_path) { free(arg); return fail_errno(ENOMEM); }
        memcpy(arg->exit_path, exit_path, exit_len);
        arg->exit_path[exit_len] = '\0';
    }
#ifdef _WIN32
    arg->h = win_child_take(pid);
    if (!arg->h) {
        arg->h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    }
    if (!arg->h) {
        sup_write_exit_record(arg->exit_path, pid, 0, 0, 0, 0);
        free(arg->exit_path);
        free(arg);
        return 0;
    }
    HANDLE th = CreateThread(NULL, 0, sup_reap_thread, arg, 0, NULL);
    if (!th) {
        int e = (int)GetLastError();
        CloseHandle(arg->h);
        free(arg->exit_path);
        free(arg);
        return fail_errno(e);
    }
    CloseHandle(th);
    return 0;
#else
    pthread_attr_t attr;
    int rc = pthread_attr_init(&attr);
    if (rc != 0) { free(arg->exit_path); free(arg); return fail_errno(rc); }
    (void)pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_t th;
    rc = pthread_create(&th, &attr, sup_reap_thread, arg);
    (void)pthread_attr_destroy(&attr);
    if (rc != 0) { free(arg->exit_path); free(arg); return fail_errno(rc); }
    return 0;
#endif
}

/* ---- BSL1 string-list parser for spawn ---- */
typedef struct sup_strs {
    char **v;
    size_t n;
    char *storage;
} sup_strs;

static void strs_free(sup_strs *s) {
    free(s->v);
    free(s->storage);
    s->v = NULL;
    s->storage = NULL;
    s->n = 0;
}

static int parse_bsl_strs(const uint8_t *data, size_t len, sup_strs *out) {
    memset(out, 0, sizeof(*out));
    if (!data && len > 0) return fail_errno(EINVAL);
    if (len == 0) {
        out->v = (char **)calloc(1, sizeof(char *));
        return out->v ? 0 : fail_errno(ENOMEM);
    }
    if (len < 4) return fail_errno(EINVAL);
    uint32_t count = get_u32le(data);
    if (count > 65536u) return fail_errno(EINVAL);
    size_t off = 4, total = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (off > len || len - off < 4) return fail_errno(EINVAL);
        uint32_t l = get_u32le(data + off);
        off += 4;
        if (l > len - off) return fail_errno(EINVAL);
        if (memchr(data + off, 0, l) != NULL) return fail_errno(EINVAL);
        total += (size_t)l + 1;
        off += l;
    }
    if (off != len) return fail_errno(EINVAL);
    out->v = (char **)calloc((size_t)count + 1, sizeof(char *));
    out->storage = (char *)malloc(total ? total : 1);
    if (!out->v || !out->storage) { strs_free(out); return fail_errno(ENOMEM); }
    off = 4;
    size_t at = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t l = get_u32le(data + off);
        off += 4;
        out->v[i] = out->storage + at;
        memcpy(out->storage + at, data + off, l);
        out->storage[at + l] = 0;
        at += (size_t)l + 1;
        off += l;
    }
    out->n = count;
    return 0;
}

#ifndef _WIN32
static int env_key_matches(const char *entry, const char *key, size_t key_len, int case_fold) {
    (void)case_fold;
    if (strlen(entry) < key_len) return 0;
    if (entry[key_len] != '=') return 0;
    return strncmp(entry, key, key_len) == 0;
}
#endif

int32_t ba_sos_spawn_detached(const uint8_t *exe, size_t exe_len,
                              const uint8_t *argv_bsl, size_t argv_len,
                              const uint8_t *env_bsl, size_t env_len,
                              const uint8_t *unset_bsl, size_t unset_len,
                              const uint8_t *log_path, size_t log_len,
                              const uint8_t *cwd, size_t cwd_len,
                              uint64_t *out_pid, uint64_t *out_created) {
    if (!out_pid || !out_created) return fail_errno(EINVAL);
    *out_pid = 0; *out_created = 0;
    sup_strs argv, env, unset;
    memset(&argv, 0, sizeof(argv)); memset(&env, 0, sizeof(env)); memset(&unset, 0, sizeof(unset));
    if (parse_bsl_strs(argv_bsl, argv_len, &argv) != 0 ||
        parse_bsl_strs(env_bsl, env_len, &env) != 0 ||
        parse_bsl_strs(unset_bsl, unset_len, &unset) != 0) {
        int e = g_err ? g_err : EINVAL;
        strs_free(&argv); strs_free(&env); strs_free(&unset);
        return fail_errno(e);
    }
#ifdef _WIN32
    wchar_t *wexe = NULL, *wlog = NULL, *wcwd = NULL, *wenv = NULL;
    wchar_t *cmdline = NULL;
    size_t clen = 0;
    HANDLE hin = INVALID_HANDLE_VALUE, hlog = INVALID_HANDLE_VALUE;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi));
    int rc = -1;
    int saved = EINVAL;
    if (utf8_to_wide(exe, exe_len, &wexe) != 0) goto wdone;
    if (utf8_to_wide(log_path, log_len, &wlog) != 0) goto wdone;
    if (cwd_len > 0 && utf8_to_wide(cwd, cwd_len, &wcwd) != 0) goto wdone;
    /* simple command line builder using UTF-8 -> UTF-16 per arg */
    {
        int nargs = 1 + (int)argv.n;
        const char **all = (const char **)calloc((size_t)nargs + 1, sizeof(char *));
        if (!all) { saved = ENOMEM; goto wdone; }
        char *exe_dup = (char *)malloc(exe_len + 1);
        if (!exe_dup) { free(all); saved = ENOMEM; goto wdone; }
        memcpy(exe_dup, exe, exe_len); exe_dup[exe_len] = 0;
        all[0] = exe_dup;
        for (size_t i = 0; i < argv.n; i++) all[i + 1] = argv.v[i];
        size_t cap = 256;
        cmdline = (wchar_t *)malloc(cap * sizeof(wchar_t));
        if (!cmdline) { free(exe_dup); free(all); cmdline = NULL; saved = ENOMEM; goto wdone; }
        for (int i = 0; i < nargs; i++) {
            int wn = MultiByteToWideChar(CP_UTF8, 0, all[i], -1, NULL, 0);
            if (wn <= 0) { free(cmdline); free(exe_dup); free(all); cmdline = NULL; saved = EINVAL; goto wdone; }
            wchar_t *w = (wchar_t *)malloc((size_t)wn * sizeof(wchar_t));
            if (!w) { free(cmdline); free(exe_dup); free(all); cmdline = NULL; saved = ENOMEM; goto wdone; }
            MultiByteToWideChar(CP_UTF8, 0, all[i], -1, w, wn);
            size_t wlen = (size_t)wn - 1;
            while (clen + wlen * 2 + 16 >= cap) {
                cap *= 2;
                wchar_t *nb = (wchar_t *)realloc(cmdline, cap * sizeof(wchar_t));
                if (!nb) { free(w); free(cmdline); free(exe_dup); free(all); cmdline = NULL; saved = ENOMEM; goto wdone; }
                cmdline = nb;
            }
            if (i > 0) cmdline[clen++] = L' ';
            int need_quote = (wlen == 0);
            for (size_t k = 0; k < wlen && !need_quote; k++) {
                wchar_t ch = w[k];
                if (ch == L' ' || ch == L'\t' || ch == L'\n' || ch == L'\v' || ch == L'"') {
                    need_quote = 1;
                }
            }
            if (!need_quote) {
                memcpy(cmdline + clen, w, wlen * sizeof(wchar_t));
                clen += wlen;
            } else {
                cmdline[clen++] = L'"';
                size_t bs = 0;
                for (size_t k = 0; k < wlen; k++) {
                    wchar_t ch = w[k];
                    if (ch == L'\\') bs++;
                    else if (ch == L'"') {
                        for (size_t z = 0; z < bs * 2 + 1; z++) cmdline[clen++] = L'\\';
                        bs = 0;
                        cmdline[clen++] = L'"';
                    } else {
                        for (size_t z = 0; z < bs; z++) cmdline[clen++] = L'\\';
                        bs = 0;
                        cmdline[clen++] = ch;
                    }
                }
                for (size_t z = 0; z < bs * 2; z++) cmdline[clen++] = L'\\';
                cmdline[clen++] = L'"';
            }
            cmdline[clen] = 0;
            free(w);
        }
        free(exe_dup);
        free(all);
    }
    /* env block only when overrides/unsets exist */
    if (env.n > 0 || unset.n > 0) {
        LPWCH block = GetEnvironmentStringsW();
        if (!block) { saved = (int)GetLastError(); goto wdone; }
        size_t count = 0, cap = 64;
        wchar_t **items = (wchar_t **)malloc(cap * sizeof(wchar_t *));
        if (!items) { FreeEnvironmentStringsW(block); saved = ENOMEM; goto wdone; }
        int oom = 0;
        const wchar_t *p = block;
        while (*p) {
            int wl = (int)wcslen(p);
            int need = WideCharToMultiByte(CP_UTF8, 0, p, wl, NULL, 0, NULL, NULL);
            char *u8 = (char *)malloc((size_t)need + 1);
            if (!u8) { oom = 1; break; }
            WideCharToMultiByte(CP_UTF8, 0, p, wl, u8, need, NULL, NULL);
            u8[need] = 0;
            const char *eq = strchr(u8, '=');
            size_t keylen = eq ? (size_t)(eq - u8) : (size_t)need;
            int drop = 0;
            for (size_t i = 0; i < unset.n; i++) {
                if (keylen == strlen(unset.v[i]) && _strnicmp(u8, unset.v[i], keylen) == 0) { drop = 1; break; }
            }
            if (!drop) {
                for (size_t i = 0; i < env.n; i++) {
                    const char *kv = env.v[i];
                    const char *keq = strchr(kv, '=');
                    size_t kl = keq ? (size_t)(keq - kv) : strlen(kv);
                    if (kl == keylen && _strnicmp(kv, u8, kl) == 0) { drop = 1; break; }
                }
            }
            free(u8);
            if (!drop) {
                if (count + 2 > cap) {
                    cap *= 2;
                    wchar_t **ni = (wchar_t **)realloc(items, cap * sizeof(wchar_t *));
                    if (!ni) { oom = 1; break; }
                    items = ni;
                }
                wchar_t *copy = (wchar_t *)malloc(((size_t)wl + 1) * sizeof(wchar_t));
                if (!copy) { oom = 1; break; }
                memcpy(copy, p, ((size_t)wl + 1) * sizeof(wchar_t));
                items[count++] = copy;
            }
            p += wl + 1;
        }
        FreeEnvironmentStringsW(block);
        for (size_t i = 0; i < env.n && !oom; i++) {
            int wn = MultiByteToWideChar(CP_UTF8, 0, env.v[i], -1, NULL, 0);
            if (wn <= 0) { oom = 1; break; }
            if (count + 2 > cap) {
                cap *= 2;
                wchar_t **ni = (wchar_t **)realloc(items, cap * sizeof(wchar_t *));
                if (!ni) { oom = 1; break; }
                items = ni;
            }
            wchar_t *copy = (wchar_t *)malloc((size_t)wn * sizeof(wchar_t));
            if (!copy) { oom = 1; break; }
            MultiByteToWideChar(CP_UTF8, 0, env.v[i], -1, copy, wn);
            items[count++] = copy;
        }
        if (oom) {
            for (size_t i = 0; i < count; i++) free(items[i]);
            free(items);
            saved = ENOMEM;
            goto wdone;
        }
        /* sort case-insensitively */
        for (size_t i = 0; i < count; i++) {
            for (size_t j = i + 1; j < count; j++) {
                if (_wcsicmp(items[j], items[i]) < 0) {
                    wchar_t *tmp = items[i]; items[i] = items[j]; items[j] = tmp;
                }
            }
        }
        size_t total = 0;
        for (size_t i = 0; i < count; i++) total += wcslen(items[i]) + 1;
        wenv = (wchar_t *)malloc((total + 1) * sizeof(wchar_t));
        if (!wenv) {
            for (size_t i = 0; i < count; i++) free(items[i]);
            free(items);
            saved = ENOMEM;
            goto wdone;
        }
        size_t at = 0;
        for (size_t i = 0; i < count; i++) {
            size_t l = wcslen(items[i]) + 1;
            memcpy(wenv + at, items[i], l * sizeof(wchar_t));
            at += l;
            free(items[i]);
        }
        wenv[at++] = 0;
        free(items);
    }
    {
        SECURITY_ATTRIBUTES sa;
        sa.nLength = (DWORD)sizeof(sa);
        sa.lpSecurityDescriptor = NULL;
        sa.bInheritHandle = TRUE;
        hin = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hin == INVALID_HANDLE_VALUE) { saved = (int)GetLastError(); goto wdone; }
        hlog = CreateFileW(wlog, GENERIC_WRITE | GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hlog == INVALID_HANDLE_VALUE) { saved = (int)GetLastError(); goto wdone; }
        LARGE_INTEGER li; li.QuadPart = 0;
        SetFilePointerEx(hlog, li, NULL, FILE_END);
        /* Clear inherit on parent stdio pipes so command pipes do not leak to the daemon. */
        for (int si = 0; si < 3; si++) {
            DWORD which = si == 0 ? STD_INPUT_HANDLE : (si == 1 ? STD_OUTPUT_HANDLE : STD_ERROR_HANDLE);
            HANDLE sh = GetStdHandle(which);
            if (sh != INVALID_HANDLE_VALUE && sh != NULL && GetFileType(sh) == FILE_TYPE_PIPE) {
                SetHandleInformation(sh, HANDLE_FLAG_INHERIT, 0);
            }
        }
        STARTUPINFOW si;
        memset(&si, 0, sizeof(si));
        si.cb = (DWORD)sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = hin;
        si.hStdOutput = hlog;
        si.hStdError = hlog;
        DWORD creation = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
        if (wenv) creation |= CREATE_UNICODE_ENVIRONMENT;
        BOOL ok = CreateProcessW(wexe, cmdline, NULL, NULL, TRUE, creation, wenv, wcwd,
                                 &si, &pi);
        if (!ok) { saved = (int)GetLastError(); goto wdone; }
        FILETIME c, e, k, u;
        uint64_t created = 0;
        if (GetProcessTimes(pi.hProcess, &c, &e, &k, &u)) created = filetime_ticks(&c);
        *out_pid = (uint64_t)pi.dwProcessId;
        *out_created = created;
        CloseHandle(pi.hThread);
        win_child_put((uint32_t)pi.dwProcessId, pi.hProcess);
        rc = 0;
    }
wdone:
    if (hin != INVALID_HANDLE_VALUE) CloseHandle(hin);
    if (hlog != INVALID_HANDLE_VALUE) CloseHandle(hlog);
    free(wexe); free(wlog); free(wcwd); free(wenv); free(cmdline);
    strs_free(&argv); strs_free(&env); strs_free(&unset);
    if (rc != 0) return fail_errno(saved ? saved : EINVAL);
    return 0;
#else /* Unix */
    char *exe_s = dup_cstr(exe, exe_len);
    char *log_s = dup_cstr(log_path, log_len);
    char *cwd_s = (cwd_len > 0) ? dup_cstr(cwd, cwd_len) : NULL;
    if (!exe_s || !log_s || (cwd_len > 0 && !cwd_s)) {
        int e = g_err ? g_err : EINVAL;
        free(exe_s); free(log_s); free(cwd_s);
        strs_free(&argv); strs_free(&env); strs_free(&unset);
        return fail_errno(e);
    }
    /* Build argv: exe + provided args */
    char **av = (char **)calloc(argv.n + 2, sizeof(char *));
    if (!av) {
        free(exe_s); free(log_s); free(cwd_s);
        strs_free(&argv); strs_free(&env); strs_free(&unset);
        return fail_errno(ENOMEM);
    }
    av[0] = exe_s;
    for (size_t i = 0; i < argv.n; i++) av[i + 1] = argv.v[i];
    av[argv.n + 1] = NULL;
    /* Build envp */
    extern char **environ;
    size_t base = 0;
    while (environ && environ[base]) base++;
    char **envp = (char **)malloc((base + env.n + 1) * sizeof(char *));
    if (!envp) {
        free(av); free(exe_s); free(log_s); free(cwd_s);
        strs_free(&argv); strs_free(&env); strs_free(&unset);
        return fail_errno(ENOMEM);
    }
    size_t ec = 0;
    for (size_t i = 0; i < base; i++) {
        const char *entry = environ[i];
        int drop = 0;
        for (size_t j = 0; j < unset.n; j++) {
            if (env_key_matches(entry, unset.v[j], strlen(unset.v[j]), 0)) { drop = 1; break; }
        }
        if (!drop) {
            for (size_t j = 0; j < env.n; j++) {
                const char *kv = env.v[j];
                const char *eq = strchr(kv, '=');
                size_t kl = eq ? (size_t)(eq - kv) : strlen(kv);
                if (env_key_matches(entry, kv, kl, 0)) { drop = 1; break; }
            }
        }
        if (!drop) envp[ec++] = environ[i];
    }
    for (size_t i = 0; i < env.n; i++) envp[ec++] = env.v[i];
    envp[ec] = NULL;

    int logfd = open(log_s, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    int e = errno;
    if (logfd < 0) {
        free(envp); free(av); free(exe_s); free(log_s); free(cwd_s);
        strs_free(&argv); strs_free(&env); strs_free(&unset);
        return fail_errno(e);
    }
    int errpipe[2];
#if defined(__linux__)
    if (pipe2(errpipe, O_CLOEXEC) != 0) {
#else
    if (pipe(errpipe) != 0) {
#endif
        e = errno; close(logfd);
        free(envp); free(av); free(exe_s); free(log_s); free(cwd_s);
        strs_free(&argv); strs_free(&env); strs_free(&unset);
        return fail_errno(e);
    }
#if !defined(__linux__)
    (void)fcntl(errpipe[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(errpipe[1], F_SETFD, FD_CLOEXEC);
#endif
    pid_t pid = fork();
    if (pid < 0) {
        e = errno;
        close(errpipe[0]); close(errpipe[1]); close(logfd);
        free(envp); free(av); free(exe_s); free(log_s); free(cwd_s);
        strs_free(&argv); strs_free(&env); strs_free(&unset);
        return fail_errno(e);
    }
    if (pid == 0) {
        (void)setsid();
        close(errpipe[0]);
        int nullfd = open("/dev/null", O_RDONLY);
        if (nullfd >= 0) {
            (void)dup2(nullfd, 0);
            if (nullfd > 2) close(nullfd);
        }
        (void)dup2(logfd, 1);
        (void)dup2(logfd, 2);
        if (logfd > 2) close(logfd);
        if (cwd_s && chdir(cwd_s) != 0) {
            int ce = errno;
            (void)write(errpipe[1], &ce, sizeof(ce));
            _exit(127);
        }
        /* Mark every inherited fd >= 3 close-on-exec (no PDEATHSIG). */
        struct rlimit rl;
        int maxfd = 1024;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < 65536) {
            maxfd = (int)rl.rlim_cur;
        }
        for (int fd = 3; fd < maxfd; fd++) {
            int fl = fcntl(fd, F_GETFD);
            if (fl >= 0) (void)fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
        }
        execve(exe_s, av, envp);
        int ce = errno;
        (void)write(errpipe[1], &ce, sizeof(ce));
        _exit(127);
    }
    close(errpipe[1]);
    close(logfd);
    int child_errno = 0;
    ssize_t got = 0;
    {
        char *p = (char *)&child_errno;
        while (got < (ssize_t)sizeof(child_errno)) {
            ssize_t r = read(errpipe[0], p + got, sizeof(child_errno) - (size_t)got);
            if (r < 0) { if (errno == EINTR) continue; break; }
            if (r == 0) break;
            got += r;
        }
    }
    close(errpipe[0]);
    free(envp); free(av); free(log_s); free(cwd_s);
    strs_free(&argv); strs_free(&env); strs_free(&unset);
    /* exe_s must outlive until after fork; free now */
    free(exe_s);
    if (got == (ssize_t)sizeof(child_errno)) {
        int st = 0;
        (void)waitpid(pid, &st, 0);
        return fail_errno(child_errno ? child_errno : ENOEXEC);
    }
    *out_pid = (uint64_t)pid;
    *out_created = 0;
    return 0;
#endif
}

/* =========================================================================
 * OS error text
 * ========================================================================= */
int32_t ba_sos_err_string(int32_t e) {
#ifdef _WIN32
    char msg[512];
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                             NULL, (DWORD)e, 0, msg, (DWORD)sizeof(msg), NULL);
    if (n == 0) {
        snprintf(msg, sizeof(msg), "OS error %d", (int)e);
        n = (DWORD)strlen(msg);
    }
    while (n > 0 && (msg[n - 1] == '\r' || msg[n - 1] == '\n' || msg[n - 1] == ' ')) msg[--n] = 0;
    char out[600];
    snprintf(out, sizeof(out), "%s (os error %d)", msg, (int)e);
    return tls_set_str(out);
#else
    const char *s = strerror((int)e);
    char out[600];
    snprintf(out, sizeof(out), "%s (os error %d)", s ? s : "Unknown error", (int)e);
    return tls_set_str(out);
#endif
}

/* =========================================================================
 * Memory counters (RSS, total, available)
 * ========================================================================= */
int32_t ba_sos_mem_rss(uint64_t *out) {
    if (!out) return fail_errno(EINVAL);
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    memset(&pmc, 0, sizeof(pmc));
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, (DWORD)sizeof(pmc))) {
        return fail_errno((int)GetLastError());
    }
    *out = (uint64_t)pmc.WorkingSetSize;
    return 0;
#elif defined(__linux__)
    FILE *f = fopen("/proc/self/statm", "rb");
    if (!f) return fail_errno(errno);
    unsigned long long total = 0, rss_pages = 0;
    int got = fscanf(f, "%llu %llu", &total, &rss_pages);
    fclose(f);
    if (got != 2) return fail_errno(EINVAL);
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return fail_errno(EINVAL);
    *out = (uint64_t)rss_pages * (uint64_t)ps;
    return 0;
#elif defined(__APPLE__)
    struct proc_taskinfo info;
    memset(&info, 0, sizeof(info));
    int sz = (int)sizeof(info);
    int r = proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &info, sz);
    if (r != sz) return fail_errno(EINVAL);
    *out = (uint64_t)info.pti_resident_size;
    return 0;
#else
    (void)out;
    return fail_errno(ENOSYS);
#endif
}

int32_t ba_sos_mem_available(uint64_t *out) {
    if (!out) return fail_errno(EINVAL);
#ifdef _WIN32
    MEMORYSTATUSEX m;
    memset(&m, 0, sizeof(m));
    m.dwLength = (DWORD)sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return fail_errno((int)GetLastError());
    *out = (uint64_t)m.ullAvailPhys;
    return 0;
#elif defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "rb");
    if (!f) return fail_errno(errno);
    char line[512];
    int found = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0;
            if (sscanf(line + 13, "%llu", &kb) == 1) { *out = (uint64_t)kb * 1024ULL; found = 1; }
            break;
        }
    }
    fclose(f);
    return found ? 0 : fail_errno(ENOENT);
#elif defined(__APPLE__)
    mach_port_t host = mach_host_self();
    vm_statistics64_data_t vm;
    memset(&vm, 0, sizeof(vm));
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t kr = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    (void)mach_port_deallocate(mach_task_self(), host);
    if (kr != KERN_SUCCESS) {
        return fail_errno(EIO);
    }
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return fail_errno(EINVAL);
    *out = ((uint64_t)vm.free_count + (uint64_t)vm.inactive_count) * (uint64_t)ps;
    return 0;
#else
    (void)out;
    return fail_errno(ENOSYS);
#endif
}

int32_t ba_sos_mem_total(uint64_t *out) {
    if (!out) return fail_errno(EINVAL);
#ifdef _WIN32
    MEMORYSTATUSEX m;
    memset(&m, 0, sizeof(m));
    m.dwLength = (DWORD)sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return fail_errno((int)GetLastError());
    *out = (uint64_t)m.ullTotalPhys;
    return 0;
#elif defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "rb");
    if (!f) return fail_errno(errno);
    char line[512];
    int found = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemTotal:", 9) == 0) {
            unsigned long long kb = 0;
            if (sscanf(line + 9, "%llu", &kb) == 1) { *out = (uint64_t)kb * 1024ULL; found = 1; }
            break;
        }
    }
    fclose(f);
    return found ? 0 : fail_errno(ENOENT);
#elif defined(__APPLE__)
    long ps = sysconf(_SC_PAGESIZE);
    long pages = sysconf(_SC_PHYS_PAGES);
    if (ps <= 0 || pages <= 0) return fail_errno(EINVAL);
    *out = (uint64_t)ps * (uint64_t)pages;
    return 0;
#else
    (void)out;
    return fail_errno(ENOSYS);
#endif
}

/* =========================================================================
 * NVML lazy loading (never spawns nvidia-smi)
 * ========================================================================= */
typedef struct nvml_memory {
    uint64_t total;
    uint64_t free;
    uint64_t used;
} nvml_memory;

typedef struct nvml_process_info {
    uint32_t pid;
    uint64_t used_gpu_memory;
    uint32_t gpu_instance_id;
    uint32_t compute_instance_id;
} nvml_process_info;

#define NVML_SUCCESS 0
#define NVML_ERROR_INSUFFICIENT_SIZE 7
#define NVML_NOT_AVAILABLE UINT64_MAX

typedef int (*nvml_init_fn)(void);
typedef int (*nvml_count_fn)(unsigned int *);
typedef int (*nvml_by_index_fn)(unsigned int, void **);
typedef int (*nvml_mem_fn)(void *, nvml_memory *);
typedef int (*nvml_proc_fn)(void *, unsigned int *, nvml_process_info *);
typedef int (*nvml_driver_fn)(char *, unsigned int);
typedef int (*nvml_cuda_fn)(int *);

typedef struct nvml_lib {
    void *handle;
    nvml_count_fn device_count;
    nvml_by_index_fn device_by_index;
    nvml_mem_fn memory_info;
    nvml_proc_fn graphics_processes;
    nvml_proc_fn compute_processes;
    nvml_driver_fn driver_version;
    nvml_cuda_fn cuda_driver_version;
} nvml_lib;

static sup_mutex g_nvml_mtx = SUP_MUTEX_INIT;
static int g_nvml_state = 0; /* 0 uninit, 1 unavailable, 2 ready */
static nvml_lib g_nvml;

static int env_is_none(const char *name) {
    const char *v = getenv(name);
    if (!v) return 0;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') v++;
    const char *e = v + strlen(v);
    while (e > v && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) e--;
    return (e - v == 4 && strncmp(v, "none", 4) == 0) ? 1 : 0;
}

#ifdef _WIN32
static void *win_get_sym(HANDLE lib, const char *name) {
    FARPROC p = GetProcAddress((HMODULE)lib, name);
    void *out = NULL;
    memset(&out, 0, sizeof(out));
    memcpy(&out, &p, sizeof(out) < sizeof(p) ? sizeof(out) : sizeof(p));
    return out;
}
static void win_copy_fnptr(void *dst, size_t dst_sz, void *src) {
    memset(dst, 0, dst_sz);
    memcpy(dst, src, dst_sz < sizeof(void *) ? dst_sz : sizeof(void *));
}
#else
static void *unix_get_sym(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    return (p && *(void **)&p) ? p : NULL;
}
#endif

static nvml_lib *nvml_get(void) {
    sup_mtx_lock(&g_nvml_mtx);
    if (g_nvml_state != 0) {
        sup_mtx_unlock(&g_nvml_mtx);
        return g_nvml_state == 2 ? &g_nvml : NULL;
    }
    if (env_is_none("BAKU_GPU_MEMORY_PROBE") || !ba_sos_nvidia_present()) {
        g_nvml_state = 1;
        sup_mtx_unlock(&g_nvml_mtx);
        return NULL;
    }
    void *lib = NULL;
#ifdef _WIN32
    HMODULE h = LoadLibraryExW(L"nvml.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) { g_nvml_state = 1; sup_mtx_unlock(&g_nvml_mtx); return NULL; }
    lib = (void *)h;
#else
    lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
#endif
    if (!lib) { g_nvml_state = 1; sup_mtx_unlock(&g_nvml_mtx); return NULL; }
#ifdef _WIN32
    #define NVML_SYM(field, type, name) do { \
        void *p = win_get_sym((HANDLE)lib, name); \
        win_copy_fnptr(&g_nvml.field, sizeof(g_nvml.field), &p); \
    } while (0)
#else
    #define NVML_SYM(field, type, name) do { g_nvml.field = (type)unix_get_sym(lib, name); } while (0)
#endif
    nvml_init_fn init_fn = NULL;
#ifdef _WIN32
    void *ip = win_get_sym((HANDLE)lib, "nvmlInit_v2");
    win_copy_fnptr(&init_fn, sizeof(init_fn), &ip);
#else
    init_fn = (nvml_init_fn)unix_get_sym(lib, "nvmlInit_v2");
#endif
    if (!init_fn || init_fn() != NVML_SUCCESS) {
        g_nvml_state = 1;
        sup_mtx_unlock(&g_nvml_mtx);
        return NULL;
    }
    memset(&g_nvml, 0, sizeof(g_nvml));
    g_nvml.handle = lib;
    NVML_SYM(device_count, nvml_count_fn, "nvmlDeviceGetCount_v2");
    NVML_SYM(device_by_index, nvml_by_index_fn, "nvmlDeviceGetHandleByIndex_v2");
    NVML_SYM(memory_info, nvml_mem_fn, "nvmlDeviceGetMemoryInfo");
    if (!g_nvml.device_count || !g_nvml.device_by_index || !g_nvml.memory_info) {
        g_nvml_state = 1;
        sup_mtx_unlock(&g_nvml_mtx);
        return NULL;
    }
    NVML_SYM(graphics_processes, nvml_proc_fn, "nvmlDeviceGetGraphicsRunningProcesses_v3");
    NVML_SYM(compute_processes, nvml_proc_fn, "nvmlDeviceGetComputeRunningProcesses_v3");
    NVML_SYM(driver_version, nvml_driver_fn, "nvmlSystemGetDriverVersion");
#ifdef _WIN32
    void *cp = win_get_sym((HANDLE)lib, "nvmlSystemGetCudaDriverVersion_v2");
    if (!cp) cp = win_get_sym((HANDLE)lib, "nvmlSystemGetCudaDriverVersion");
    win_copy_fnptr(&g_nvml.cuda_driver_version, sizeof(g_nvml.cuda_driver_version), &cp);
#else
    g_nvml.cuda_driver_version = (nvml_cuda_fn)unix_get_sym(lib, "nvmlSystemGetCudaDriverVersion_v2");
    if (!g_nvml.cuda_driver_version) g_nvml.cuda_driver_version = (nvml_cuda_fn)unix_get_sym(lib, "nvmlSystemGetCudaDriverVersion");
#endif
    #undef NVML_SYM
    g_nvml_state = 2;
    sup_mtx_unlock(&g_nvml_mtx);
    return &g_nvml;
}

static int nvml_memory_on(nvml_lib *n, unsigned int index, uint64_t *total_mib,
                          uint64_t *used_mib, uint64_t *free_mib) {
    void *dev = NULL;
    if (n->device_by_index(index, &dev) != NVML_SUCCESS) return -1;
    nvml_memory mem;
    memset(&mem, 0, sizeof(mem));
    if (n->memory_info(dev, &mem) != NVML_SUCCESS) return -1;
    const uint64_t mib = 1024ULL * 1024ULL;
    if (total_mib) *total_mib = mem.total / mib;
    if (used_mib) *used_mib = mem.used / mib;
    if (free_mib) *free_mib = mem.free / mib;
    return 0;
}

int32_t ba_sos_nvml_query(uint64_t *total_mib, uint64_t *used_mib, uint64_t *free_mib) {
    nvml_lib *n = nvml_get();
    if (!n) return fail_errno(ENOENT);
    if (nvml_memory_on(n, 0, total_mib, used_mib, free_mib) != 0) return fail_errno(EIO);
    return 0;
}

int32_t ba_sos_nvml_backend(void) {
    return nvml_get() ? 1 : 0;
}

int32_t ba_sos_nvml_farm_free(uint64_t *out_mib) {
    if (!out_mib) return fail_errno(EINVAL);
    nvml_lib *n = nvml_get();
    if (!n) return fail_errno(ENOENT);
    unsigned int count = 0;
    if (n->device_count(&count) != NVML_SUCCESS) return fail_errno(EIO);
    if (count == 0u) return fail_errno(ENOENT);
    if (count == 1u) {
        uint64_t free_mib = 0;
        if (nvml_memory_on(n, 0, NULL, NULL, &free_mib) != 0) return fail_errno(EIO);
        *out_mib = free_mib;
        return 0;
    }
    uint64_t lowest = UINT64_MAX;
    for (unsigned int i = 0; i < count; i++) {
        uint64_t free_mib = 0;
        if (nvml_memory_on(n, i, NULL, NULL, &free_mib) != 0) free_mib = 0;
        if (free_mib < lowest) lowest = free_mib;
    }
    *out_mib = lowest;
    return 0;
}

int32_t ba_sos_nvml_proc_mib(uint32_t pid, uint64_t *out) {
    if (!out) return fail_errno(EINVAL);
    nvml_lib *n = nvml_get();
    if (!n) return -1;
    unsigned int count = 0;
    if (n->device_count(&count) != NVML_SUCCESS) return -1;
    const uint64_t mib = 1024ULL * 1024ULL;
    uint64_t total_for_pid = 0;
    int found = 0;
    for (unsigned int idx = 0; idx < count; idx++) {
        void *dev = NULL;
        if (n->device_by_index(idx, &dev) != NVML_SUCCESS) continue;
        uint64_t best = 0;
        int have_best = 0;
        nvml_proc_fn queries[2] = {n->graphics_processes, n->compute_processes};
        for (int qi = 0; qi < 2; qi++) {
            nvml_proc_fn q = queries[qi];
            if (!q) continue;
            size_t cap = 64;
            nvml_process_info *infos = (nvml_process_info *)calloc(cap, sizeof(nvml_process_info));
            if (!infos) continue;
            int done = 0, failed = 0;
            while (!done) {
                unsigned int cnt = (unsigned int)cap;
                memset(infos, 0, cap * sizeof(nvml_process_info));
                int rc = q(dev, &cnt, infos);
                if (rc == NVML_SUCCESS) {
                    for (unsigned int i = 0; i < cnt && i < cap; i++) {
                        if (infos[i].pid != pid) continue;
                        if (infos[i].used_gpu_memory == NVML_NOT_AVAILABLE) continue;
                        uint64_t m = infos[i].used_gpu_memory / mib;
                        if (!have_best || m > best) { best = m; have_best = 1; }
                    }
                    done = 1;
                } else if (rc == NVML_ERROR_INSUFFICIENT_SIZE) {
                    size_t ncap = (size_t)cnt + 16;
                    if (ncap <= cap) ncap = cap * 2;
                    nvml_process_info *ni = (nvml_process_info *)realloc(infos, ncap * sizeof(nvml_process_info));
                    if (!ni) { failed = 1; break; }
                    infos = ni;
                    cap = ncap;
                } else {
                    failed = 1;
                    done = 1;
                }
            }
            (void)failed;
            free(infos);
        }
        if (have_best) {
            found = 1;
            total_for_pid += best;
        }
    }
    if (!found) return 1;
    *out = total_for_pid;
    return 0;
}



int32_t ba_sos_nvml_driver(int32_t *out_has_driver, int32_t *has_cuda, int32_t *out_cuda) {
    if (!out_has_driver || !has_cuda || !out_cuda) return fail_errno(EINVAL);
    *out_has_driver = 0; *has_cuda = 0; *out_cuda = 0;
    nvml_lib *n = nvml_get();
    if (!n) { g_err = ENOENT; return -1; }
    char buf[96];
    memset(buf, 0, sizeof(buf));
    if (n->driver_version && n->driver_version(buf, (unsigned int)sizeof(buf)) == NVML_SUCCESS) {
        buf[sizeof(buf) - 1] = 0;
        *out_has_driver = 1;
    }
    int version = 0;
    if (n->cuda_driver_version && n->cuda_driver_version(&version) == NVML_SUCCESS) {
        *has_cuda = 1;
        *out_cuda = version;
    }
    return tls_set_str(buf);
}

/* =========================================================================
 * CPU and OS identity
 * ========================================================================= */
typedef struct sbuf {
    char *s;
    size_t len;
    size_t cap;
} sbuf;

static int sb_init(sbuf *b) {
    b->cap = 256;
    b->len = 0;
    b->s = (char *)malloc(b->cap);
    if (!b->s) return fail_errno(ENOMEM);
    b->s[0] = 0;
    return 0;
}
static int sb_reserve(sbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return 0;
    size_t nc = b->cap * 2;
    while (nc < b->len + extra + 1) nc *= 2;
    char *ns = (char *)realloc(b->s, nc);
    if (!ns) return fail_errno(ENOMEM);
    b->s = ns;
    b->cap = nc;
    return 0;
}
static int sb_puts(sbuf *b, const char *s) {
    size_t n = strlen(s);
    if (sb_reserve(b, n) != 0) return -1;
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = 0;
    return 0;
}
static int sb_putc(sbuf *b, char c) {
    if (sb_reserve(b, 1) != 0) return -1;
    b->s[b->len++] = c;
    b->s[b->len] = 0;
    return 0;
}
#if !defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
static int sb_put_u64(sbuf *b, uint64_t v) {
    char tmp[32];
    snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
    return sb_puts(b, tmp);
}
#endif
#if !defined(_WIN32)
static int sb_json_str(sbuf *b, const char *s, size_t n) {
    if (sb_putc(b, '"') != 0) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') { if (sb_puts(b, "\\\"") != 0) return -1; }
        else if (c == '\\') { if (sb_puts(b, "\\\\") != 0) return -1; }
        else if (c == '\b') { if (sb_puts(b, "\\b") != 0) return -1; }
        else if (c == '\f') { if (sb_puts(b, "\\f") != 0) return -1; }
        else if (c == '\n') { if (sb_puts(b, "\\n") != 0) return -1; }
        else if (c == '\r') { if (sb_puts(b, "\\r") != 0) return -1; }
        else if (c == '\t') { if (sb_puts(b, "\\t") != 0) return -1; }
        else if (c < 0x20) {
            char tmp[8];
            snprintf(tmp, sizeof(tmp), "\\u%04x", (unsigned)c);
            if (sb_puts(b, tmp) != 0) return -1;
        } else {
            if (sb_putc(b, (char)c) != 0) return -1;
        }
    }
    return sb_putc(b, '"');
}
#endif

#if !defined(_WIN32)
static uint8_t *sup_read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap = 8192, len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap + 1);
    if (!buf) { fclose(f); return NULL; }
    for (;;) {
        if (len == cap) {
            cap *= 2;
            uint8_t *nb = (uint8_t *)realloc(buf, cap + 1);
            if (!nb) { free(buf); fclose(f); return NULL; }
            buf = nb;
        }
        size_t got = fread(buf + len, 1, cap - len, f);
        len += got;
        if (got == 0) break;
    }
    int bad = ferror(f);
    fclose(f);
    if (bad) { free(buf); return NULL; }
    buf[len] = 0;
    *out_len = len;
    return buf;
}
#endif

#if defined(__linux__)
typedef struct cpu_kv {
    const char *key;
    char *val;
} cpu_kv;

typedef struct cpu_core {
    cpu_kv items[16];
    int n;
} cpu_core;

static const char *const CPU_KEYS[] = {
    "vendor_id", "cpu family", "model", "model name", "stepping", "microcode",
    "flags", "CPU implementer", "CPU architecture", "CPU variant", "CPU part",
    "CPU revision", "Features"
};

static const char *cpu_canon_key(const char *k, size_t n) {
    for (size_t i = 0; i < sizeof(CPU_KEYS) / sizeof(CPU_KEYS[0]); i++) {
        if (strlen(CPU_KEYS[i]) == n && strncmp(CPU_KEYS[i], k, n) == 0) return CPU_KEYS[i];
    }
    return NULL;
}
static const char *cpu_trim(char *s, size_t *out_len) {
    char *p = s;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    char *e = p + strlen(p);
    while (e > p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) e--;
    *e = 0;
    *out_len = (size_t)(e - p);
    return p;
}
static int core_cmp(const void *a, const void *b) {
    const cpu_core *x = (const cpu_core *)a;
    const cpu_core *y = (const cpu_core *)b;
    int i = 0;
    while (i < x->n && i < y->n) {
        int kc = strcmp(x->items[i].key, y->items[i].key);
        if (kc != 0) return kc;
        int vc = strcmp(x->items[i].val, y->items[i].val);
        if (vc != 0) return vc;
        i++;
    }
    if (x->n == y->n) return 0;
    return x->n < y->n ? -1 : 1;
}
static void core_sort_keys(cpu_core *c) {
    for (int i = 0; i < c->n; i++) {
        for (int j = i + 1; j < c->n; j++) {
            if (strcmp(c->items[j].key, c->items[i].key) < 0) {
                cpu_kv t = c->items[i]; c->items[i] = c->items[j]; c->items[j] = t;
            }
        }
    }
}
static int cpu_core_has(const cpu_core *c, const char *key) {
    for (int i = 0; i < c->n; i++) if (strcmp(c->items[i].key, key) == 0) return 1;
    return 0;
}
static void cpu_core_free(cpu_core *c) {
    for (int i = 0; i < c->n; i++) free(c->items[i].val);
    c->n = 0;
}
static int ba_sos_cpu_info_linux(void) {
    size_t len = 0;
    uint8_t *raw = sup_read_file("/proc/cpuinfo", &len);
    if (!raw) {
        char msg[256];
        snprintf(msg, sizeof(msg), "read CPU identity: %s", strerror(errno));
        return tls_set_str(msg) == 0 ? -1 : -1;
    }
    char *text = (char *)raw;
    /* trim whole text */
    char *start = text;
    while (*start == ' ' || *start == '\t' || *start == '\r' || *start == '\n') start++;
    char *end = text + len;
    while (end > start && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) end--;
    *end = 0;
    cpu_core *cores = NULL;
    size_t ncores = 0, capcores = 0;
    char *pos = start;
    int err_incomplete = 0, oom = 0;
    while (pos <= end) {
        char *blk_end = strstr(pos, "\n\n");
        size_t blen = blk_end ? (size_t)(blk_end - pos) : strlen(pos);
        char saved = pos[blen];
        pos[blen] = 0;
        cpu_core c;
        c.n = 0;
        char *line = pos;
        while (line && *line) {
            char *nl = strchr(line, '\n');
            if (nl) *nl = 0;
            char *colon = strchr(line, ':');
            if (colon) {
                *colon = 0;
                size_t klen = 0, vlen = 0;
                const char *k = cpu_trim(line, &klen);
                const char *v = cpu_trim(colon + 1, &vlen);
                const char *canon = cpu_canon_key(k, klen);
                if (canon && vlen > 0) {
                    int found = -1;
                    for (int i = 0; i < c.n; i++) if (strcmp(c.items[i].key, canon) == 0) { found = i; break; }
                    if (found >= 0) {
                        free(c.items[found].val);
                        c.items[found].val = xstrdup(v);
                        if (!c.items[found].val) oom = 1;
                    } else if (c.n < 16) {
                        c.items[c.n].key = canon;
                        c.items[c.n].val = xstrdup(v);
                        if (!c.items[c.n].val) oom = 1;
                        c.n++;
                    }
                }
            }
            if (!nl) break;
            line = nl + 1;
        }
        if (c.n > 0) {
            if (!((cpu_core_has(&c, "model name") || cpu_core_has(&c, "CPU part")) &&
                  (cpu_core_has(&c, "flags") || cpu_core_has(&c, "Features")))) {
                err_incomplete = 1;
            } else {
                core_sort_keys(&c);
                int dup = 0;
                for (size_t i = 0; i < ncores; i++) {
                    if (core_cmp(&cores[i], &c) == 0) { dup = 1; break; }
                }
                if (!dup) {
                    if (ncores == capcores) {
                        capcores = capcores ? capcores * 2 : 8;
                        cpu_core *nc = (cpu_core *)realloc(cores, capcores * sizeof(cpu_core));
                        if (!nc) oom = 1;
                        else cores = nc;
                    }
                    if (!oom) cores[ncores++] = c;
                    else cpu_core_free(&c);
                } else {
                    cpu_core_free(&c);
                }
            }
            if (err_incomplete) { cpu_core_free(&c); break; }
        }
        pos[blen] = saved;
        if (!blk_end) break;
        pos = blk_end + 2;
    }
    free(raw);
    if (oom) {
        for (size_t i = 0; i < ncores; i++) cpu_core_free(&cores[i]);
        free(cores);
        return tls_set_str("out of memory") == 0 ? -1 : -1;
    }
    if (err_incomplete) {
        for (size_t i = 0; i < ncores; i++) cpu_core_free(&cores[i]);
        free(cores);
        tls_set_str("incomplete CPU model or ISA");
        return -1;
    }
    if (ncores == 0) {
        free(cores);
        tls_set_str("unknown CPU model");
        return -1;
    }
    qsort(cores, ncores, sizeof(cpu_core), core_cmp);
    sbuf b;
    if (sb_init(&b) != 0) {
        for (size_t i = 0; i < ncores; i++) cpu_core_free(&cores[i]);
        free(cores);
        return -1;
    }
    sb_putc(&b, '[');
    for (size_t i = 0; i < ncores; i++) {
        if (i) sb_putc(&b, ',');
        sb_putc(&b, '{');
        for (int j = 0; j < cores[i].n; j++) {
            if (j) sb_putc(&b, ',');
            sb_json_str(&b, cores[i].items[j].key, strlen(cores[i].items[j].key));
            sb_putc(&b, ':');
            sb_json_str(&b, cores[i].items[j].val, strlen(cores[i].items[j].val));
        }
        sb_putc(&b, '}');
        cpu_core_free(&cores[i]);
    }
    sb_putc(&b, ']');
    free(cores);
    int32_t rc = tls_set(b.s, b.len);
    free(b.s);
    return rc;
}
#endif

#if defined(__APPLE__) && defined(__aarch64__)
static int mac_sysctl_int(const char *name, int *out) {
    int v = 0;
    size_t n = sizeof(v);
    if (sysctlbyname(name, &v, &n, NULL, 0) != 0) return -1;
    *out = v;
    return 0;
}
static int ba_sos_cpu_info_mac_arm(void) {
    char model[256];
    memset(model, 0, sizeof(model));
    size_t n = sizeof(model);
    if (sysctlbyname("machdep.cpu.brand_string", model, &n, NULL, 0) != 0 || n <= 1) {
        tls_set_str("unknown Apple CPU model");
        return -1;
    }
    int neon = 1, fp16 = 1, dotprod = 1;
    int v = 0;
    if (mac_sysctl_int("hw.optional.neon", &v) == 0) neon = v != 0;
    if (mac_sysctl_int("hw.optional.arm.FEAT_FP16", &v) == 0) fp16 = v != 0;
    if (mac_sysctl_int("hw.optional.arm.FEAT_DotProd", &v) == 0) dotprod = v != 0;
    sbuf b;
    if (sb_init(&b) != 0) return -1;
    sb_puts(&b, "{\"dotprod\":");
    sb_puts(&b, dotprod ? "true" : "false");
    sb_puts(&b, ",\"fp16\":");
    sb_puts(&b, fp16 ? "true" : "false");
    sb_puts(&b, ",\"model\":");
    sb_json_str(&b, model, n);
    sb_puts(&b, ",\"neon\":");
    sb_puts(&b, neon ? "true" : "false");
    sb_puts(&b, "}");
    int32_t rc = tls_set(b.s, b.len);
    free(b.s);
    return rc;
}
#endif

#if !defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
#ifdef _MSC_VER
#include <intrin.h>
static void sup_cpuid(unsigned leaf, unsigned sub, unsigned out[4]) {
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)sub);
    out[0] = (unsigned)regs[0]; out[1] = (unsigned)regs[1];
    out[2] = (unsigned)regs[2]; out[3] = (unsigned)regs[3];
}
static uint64_t sup_xgetbv0(void) { return _xgetbv(0); }
#else
#include <cpuid.h>
static void sup_cpuid(unsigned leaf, unsigned sub, unsigned out[4]) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, sub, a, b, c, d);
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
}
static uint64_t sup_xgetbv0(void) {
    unsigned eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}
#endif
static int ba_sos_cpu_info_x86(void) {
    unsigned r0[4], r1[4], r7[4], rmax[4];
    sup_cpuid(0, 0, r0);
    sup_cpuid(1, 0, r1);
    sup_cpuid(7, 0, r7);
    sup_cpuid(0x80000000u, 0, rmax);
    unsigned brand[12];
    memset(brand, 0, sizeof(brand));
    int bp = 0;
    if (rmax[0] >= 0x80000004u) {
        for (unsigned leaf = 0x80000002u; leaf <= 0x80000004u; leaf++) {
            unsigned rb[4];
            sup_cpuid(leaf, 0, rb);
            for (int i = 0; i < 4; i++) brand[bp++] = rb[i];
        }
    }
    uint64_t xcr0 = 0;
    if ((r1[2] & (1u << 27)) != 0) xcr0 = sup_xgetbv0();
    int os_avx = ((xcr0 & 0x6u) == 0x6u);
    int os_avx512 = ((xcr0 & 0xE6u) == 0xE6u);
    int avx2 = os_avx && ((r7[1] & (1u << 5)) != 0);
    int avx512 = os_avx512 && ((r7[1] & (1u << 16)) != 0);
    sbuf b;
    if (sb_init(&b) != 0) return -1;
    sb_puts(&b, "{\"avx2\":");
    sb_puts(&b, avx2 ? "true" : "false");
    sb_puts(&b, ",\"avx512\":");
    sb_puts(&b, avx512 ? "true" : "false");
    sb_puts(&b, ",\"brand\":[");
    for (int i = 0; i < 12; i++) { if (i) sb_putc(&b, ','); sb_put_u64(&b, brand[i]); }
    sb_puts(&b, "],\"isa\":[");
    unsigned isa[5] = {r1[2], r1[3], r7[1], r7[2], r7[3]};
    for (int i = 0; i < 5; i++) { if (i) sb_putc(&b, ','); sb_put_u64(&b, isa[i]); }
    sb_puts(&b, "],\"model\":");
    sb_put_u64(&b, r1[0]);
    sb_puts(&b, ",\"vendor\":[");
    sb_put_u64(&b, r0[1]); sb_putc(&b, ','); sb_put_u64(&b, r0[2]); sb_putc(&b, ',');
    sb_put_u64(&b, r0[3]);
    sb_puts(&b, "]}");
    int32_t rc = tls_set(b.s, b.len);
    free(b.s);
    return rc;
}
#endif

int32_t ba_sos_cpu_info(void) {
#if defined(__linux__)
    return ba_sos_cpu_info_linux();
#elif defined(__APPLE__) && defined(__aarch64__)
    return ba_sos_cpu_info_mac_arm();
#elif !defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
    return ba_sos_cpu_info_x86();
#else
    tls_set_str("CPU identity unavailable on this platform");
    return -1;
#endif
}

int32_t ba_sos_os_build(void) {
#if defined(__APPLE__)
    size_t len = 0;
    uint8_t *raw = sup_read_file("/System/Library/CoreServices/SystemVersion.plist", &len);
    if (!raw) {
        char msg[256];
        snprintf(msg, sizeof(msg), "read /System/Library/CoreServices/SystemVersion.plist: %s", strerror(errno));
        tls_set_str(msg);
        return -1;
    }
    int32_t rc = tls_set(raw, len);
    free(raw);
    return rc;
#else
    return tls_set_str("");
#endif
}

/* =========================================================================
 * Anonymous pipes, wakeable stdin reader, and detachable async stdout writer
 * (used by ba_mcp stdio transport so stdout disconnect wakes stdin and a full
 * stdout pipe never hangs shutdown past its grace period).
 * ========================================================================= */

int32_t ba_sos_pipe_open(int64_t *out_r, int64_t *out_w) {
    if (!out_r || !out_w) return fail_errno(EINVAL);
#ifdef _WIN32
    HANDLE rh = NULL, wh = NULL;
    if (!CreatePipe(&rh, &wh, NULL, 0)) return fail_errno((int)GetLastError());
    int64_t rid = win_handle_add(rh, 0, 0);
    if (rid < 0) { CloseHandle(rh); CloseHandle(wh); return -1; }
    int64_t wid = win_handle_add(wh, 0, 0);
    if (wid < 0) {
        int is_s = 0; HANDLE th = NULL; SOCKET ts = 0;
        (void)win_handle_take(rid, &is_s, &th, &ts);
        CloseHandle(rh); CloseHandle(wh);
        return -1;
    }
    *out_r = rid;
    *out_w = wid;
    return 0;
#else
    int fds[2] = {-1, -1};
    if (pipe(fds) != 0) return fail_errno(errno);
    (void)fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    *out_r = (int64_t)fds[0];
    *out_w = (int64_t)fds[1];
    return 0;
#endif
}

int32_t ba_sos_pipe_write(int64_t fd, const uint8_t *data, size_t len) {
    if (len > 0 && !data) return fail_errno(EINVAL);
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock || !h) return fail_errno(EBADF);
    size_t off = 0;
    while (off < len) {
        DWORD chunk = (DWORD)((len - off) > 0x7fffffffULL ? 0x7fffffffULL : (len - off));
        DWORD written = 0;
        if (!WriteFile(h, data + off, chunk, &written, NULL)) return fail_errno((int)GetLastError());
        if (written == 0) return fail_errno(EPIPE);
        off += (size_t)written;
    }
    return 0;
#else
    if (fd < 0) return fail_errno(EBADF);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write((int)fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return fail_errno(errno);
        }
        if (w == 0) return fail_errno(EPIPE);
        off += (size_t)w;
    }
    return 0;
#endif
}

int32_t ba_sos_pipe_read(int64_t fd, uint64_t max) {
    if (max == 0) max = 1;
    if (max > (16u * 1024u * 1024u)) max = 16u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc((size_t)max);
    if (!buf) return fail_errno(ENOMEM);
#ifdef _WIN32
    HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
    if (!win_handle_lookup(fd, &h, &s, &is_sock) || is_sock || !h) { free(buf); return fail_errno(EBADF); }
    DWORD got = 0;
    if (!ReadFile(h, buf, (DWORD)max, &got, NULL)) {
        DWORD e = GetLastError();
        free(buf);
        if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF) return tls_set(NULL, 0);
        return fail_errno((int)e);
    }
    int32_t rc = tls_set(buf, (size_t)got);
    free(buf);
    return rc;
#else
    if (fd < 0) { free(buf); return fail_errno(EBADF); }
    for (;;) {
        ssize_t r = read((int)fd, buf, (size_t)max);
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno; free(buf); return fail_errno(e);
        }
        int32_t rc = tls_set(buf, (size_t)r);
        free(buf);
        return rc;
    }
#endif
}

/* ---- Wakeable stdin reader ---- */
typedef struct sup_stdin {
    int64_t id;
    int refs;
    int woken;
    int closed;
    sup_mutex mtx;
#ifdef _WIN32
    CONDITION_VARIABLE cv;
    HANDLE in_h;
    int owns_h;
    int state; /* 0 = empty, 1 = data, 2 = eof, 3 = err */
    int err_code;
    uint8_t *buf;
    size_t len;
    size_t off;
#else
    int in_fd;
    int owns_fd;
    int wake_r;
    int wake_w;
#endif
    struct sup_stdin *next;
} sup_stdin;

static sup_mutex g_si_mtx = SUP_MUTEX_INIT;
static sup_stdin *g_si_head = NULL;
static int64_t g_si_next = 1;

static void sup_stdin_unref(sup_stdin *r) {
    int dead = 0;
    sup_mtx_lock(&g_si_mtx);
    r->refs -= 1;
    if (r->refs <= 0) dead = 1;
    sup_mtx_unlock(&g_si_mtx);
    if (!dead) return;
#ifdef _WIN32
    if (r->owns_h && r->in_h && r->in_h != INVALID_HANDLE_VALUE) CloseHandle(r->in_h);
    free(r->buf);
#else
    if (r->wake_r >= 0) close(r->wake_r);
    if (r->wake_w >= 0) close(r->wake_w);
    if (r->owns_fd && r->in_fd >= 0) close(r->in_fd);
    (void)pthread_mutex_destroy(&r->mtx);
#endif
    free(r);
}

static sup_stdin *sup_stdin_get(int64_t id) {
    if (id <= 0) return NULL;
    sup_mtx_lock(&g_si_mtx);
    sup_stdin *r = g_si_head;
    while (r && r->id != id) r = r->next;
    if (r) r->refs += 1;
    sup_mtx_unlock(&g_si_mtx);
    return r;
}

#ifdef _WIN32
static DWORD WINAPI sup_stdin_thread(LPVOID raw) {
    sup_stdin *r = (sup_stdin *)raw;
    const DWORD cap = 65536u;
    uint8_t *tmp = (uint8_t *)malloc(cap);
    if (!tmp) {
        sup_mtx_lock(&r->mtx);
        r->state = 3;
        r->err_code = ENOMEM;
        WakeAllConditionVariable(&r->cv);
        sup_mtx_unlock(&r->mtx);
        sup_stdin_unref(r);
        return 0;
    }
    for (;;) {
        sup_mtx_lock(&r->mtx);
        while (r->state == 1 && !r->closed && !r->woken) {
            SleepConditionVariableSRW(&r->cv, &r->mtx, INFINITE, 0);
        }
        int stop = r->closed || r->woken;
        sup_mtx_unlock(&r->mtx);
        if (stop) break;
        DWORD got = 0;
        BOOL ok = ReadFile(r->in_h, tmp, cap, &got, NULL);
        DWORD e = ok ? 0 : GetLastError();
        sup_mtx_lock(&r->mtx);
        if (!ok) {
            if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF) {
                r->state = 2;
            } else {
                r->state = 3;
                r->err_code = (int)(e ? e : EIO);
            }
            WakeAllConditionVariable(&r->cv);
            sup_mtx_unlock(&r->mtx);
            break;
        }
        if (got == 0) {
            r->state = 2;
            WakeAllConditionVariable(&r->cv);
            sup_mtx_unlock(&r->mtx);
            break;
        }
        memcpy(r->buf, tmp, (size_t)got);
        r->off = 0;
        r->len = (size_t)got;
        r->state = 1;
        WakeAllConditionVariable(&r->cv);
        sup_mtx_unlock(&r->mtx);
    }
    free(tmp);
    sup_stdin_unref(r);
    return 0;
}
#endif

int64_t ba_sos_stdin_open(int64_t fd_or_neg1) {
    sup_stdin *r = (sup_stdin *)calloc(1, sizeof(*r));
    if (!r) return fail64(ENOMEM);
#ifdef _WIN32
    InitializeSRWLock(&r->mtx);
    InitializeConditionVariable(&r->cv);
    if (fd_or_neg1 < 0) {
        r->in_h = GetStdHandle(STD_INPUT_HANDLE);
        r->owns_h = 0;
        if (!r->in_h || r->in_h == INVALID_HANDLE_VALUE) {
            free(r);
            return fail64(EBADF);
        }
    } else {
        HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
        if (!win_handle_lookup(fd_or_neg1, &h, &s, &is_sock) || is_sock || !h) {
            free(r);
            return fail64(EBADF);
        }
        HANDLE dup_h = NULL;
        if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup_h,
                             0, FALSE, DUPLICATE_SAME_ACCESS)) {
            int e = (int)GetLastError();
            free(r);
            return fail64(e);
        }
        r->in_h = dup_h;
        r->owns_h = 1;
    }
    r->buf = (uint8_t *)malloc(65536u);
    if (!r->buf) {
        if (r->owns_h) CloseHandle(r->in_h);
        free(r);
        return fail64(ENOMEM);
    }
    r->refs = 2;
    sup_mtx_lock(&g_si_mtx);
    r->id = g_si_next++;
    if (r->id <= 0) r->id = g_si_next++;
    r->next = g_si_head;
    g_si_head = r;
    int64_t id = r->id;
    sup_mtx_unlock(&g_si_mtx);
    HANDLE th = CreateThread(NULL, 0, sup_stdin_thread, r, 0, NULL);
    if (!th) {
        int e = (int)GetLastError();
        sup_mtx_lock(&g_si_mtx);
        sup_stdin **pp = &g_si_head;
        while (*pp && *pp != r) pp = &(*pp)->next;
        if (*pp) *pp = r->next;
        sup_mtx_unlock(&g_si_mtx);
        sup_stdin_unref(r);
        sup_stdin_unref(r);
        return fail64(e);
    }
    CloseHandle(th);
    return id;
#else
    if (pthread_mutex_init(&r->mtx, NULL) != 0) { free(r); return fail64(ENOMEM); }
    r->in_fd = -1;
    r->wake_r = -1;
    r->wake_w = -1;
    if (fd_or_neg1 < 0) {
        r->in_fd = STDIN_FILENO;
        r->owns_fd = 0;
    } else {
        int dfd = dup((int)fd_or_neg1);
        if (dfd < 0) {
            int e = errno;
            (void)pthread_mutex_destroy(&r->mtx);
            free(r);
            return fail64(e);
        }
        (void)fcntl(dfd, F_SETFD, FD_CLOEXEC);
        r->in_fd = dfd;
        r->owns_fd = 1;
    }
    int wfds[2] = {-1, -1};
    if (pipe(wfds) != 0) {
        int e = errno;
        if (r->owns_fd) close(r->in_fd);
        (void)pthread_mutex_destroy(&r->mtx);
        free(r);
        return fail64(e);
    }
    for (int i = 0; i < 2; i++) {
        (void)fcntl(wfds[i], F_SETFD, FD_CLOEXEC);
        int fl = fcntl(wfds[i], F_GETFL, 0);
        if (fl >= 0) (void)fcntl(wfds[i], F_SETFL, fl | O_NONBLOCK);
    }
#if defined(__APPLE__) && defined(F_SETNOSIGPIPE)
    (void)fcntl(wfds[1], F_SETNOSIGPIPE, 1);
#endif
    r->wake_r = wfds[0];
    r->wake_w = wfds[1];
    r->refs = 1;
    sup_mtx_lock(&g_si_mtx);
    r->id = g_si_next++;
    if (r->id <= 0) r->id = g_si_next++;
    r->next = g_si_head;
    g_si_head = r;
    int64_t id = r->id;
    sup_mtx_unlock(&g_si_mtx);
    return id;
#endif
}

/* Returns: 0 = bytes in TLS, 1 = EOF, 2 = woken (disconnect), -1 = error. */
int32_t ba_sos_stdin_read(int64_t id, uint64_t max) {
    sup_stdin *r = sup_stdin_get(id);
    if (!r) return fail_errno(EBADF);
    if (max == 0) max = 1;
    if (max > 65536u) max = 65536u;
#ifdef _WIN32
    sup_mtx_lock(&r->mtx);
    while (!r->woken && !r->closed && r->state == 0) {
        SleepConditionVariableSRW(&r->cv, &r->mtx, INFINITE, 0);
    }
    if (r->woken || r->closed) {
        sup_mtx_unlock(&r->mtx);
        sup_stdin_unref(r);
        return 2;
    }
    if (r->state == 2) {
        sup_mtx_unlock(&r->mtx);
        sup_stdin_unref(r);
        return 1;
    }
    if (r->state == 3) {
        int e = r->err_code;
        sup_mtx_unlock(&r->mtx);
        sup_stdin_unref(r);
        return fail_errno(e);
    }
    size_t avail = r->len - r->off;
    size_t take = avail > (size_t)max ? (size_t)max : avail;
    int32_t rc = tls_set(r->buf + r->off, take);
    r->off += take;
    if (r->off >= r->len) {
        r->off = 0;
        r->len = 0;
        r->state = 0;
        WakeAllConditionVariable(&r->cv);
    }
    sup_mtx_unlock(&r->mtx);
    sup_stdin_unref(r);
    return rc;
#else
    uint8_t *buf = (uint8_t *)malloc((size_t)max);
    if (!buf) { sup_stdin_unref(r); return fail_errno(ENOMEM); }
    int32_t ret = -1;
    for (;;) {
        sup_mtx_lock(&r->mtx);
        int woken = r->woken || r->closed;
        int in_fd = r->in_fd;
        int wake_r = r->wake_r;
        sup_mtx_unlock(&r->mtx);
        if (woken || wake_r < 0) { ret = 2; break; }
        struct pollfd pfds[2];
        pfds[0].fd = in_fd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = wake_r;
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;
        int pr = poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            ret = fail_errno(errno);
            break;
        }
        if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
            ret = 2;
            break;
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
            ssize_t n = read(in_fd, buf, (size_t)max);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                ret = fail_errno(errno);
                break;
            }
            if (n == 0) { ret = 1; break; }
            ret = tls_set(buf, (size_t)n);
            break;
        }
    }
    free(buf);
    sup_stdin_unref(r);
    return ret;
#endif
}

int32_t ba_sos_stdin_wake(int64_t id) {
    sup_stdin *r = sup_stdin_get(id);
    if (!r) return 0;
    sup_mtx_lock(&r->mtx);
    r->woken = 1;
#ifdef _WIN32
    WakeAllConditionVariable(&r->cv);
#else
    if (r->wake_w >= 0) {
        const uint8_t b = 1u;
        ssize_t ignored = write(r->wake_w, &b, 1);
        (void)ignored;
    }
#endif
    sup_mtx_unlock(&r->mtx);
    sup_stdin_unref(r);
    return 0;
}

int32_t ba_sos_stdin_close(int64_t id) {
    if (id <= 0) return 0;
    sup_stdin *r = NULL;
    sup_mtx_lock(&g_si_mtx);
    sup_stdin **pp = &g_si_head;
    while (*pp) {
        if ((*pp)->id == id) {
            r = *pp;
            *pp = r->next;
            break;
        }
        pp = &(*pp)->next;
    }
    sup_mtx_unlock(&g_si_mtx);
    if (!r) return 0;
    sup_mtx_lock(&r->mtx);
    r->closed = 1;
    r->woken = 1;
#ifdef _WIN32
    WakeAllConditionVariable(&r->cv);
#else
    if (r->wake_w >= 0) {
        const uint8_t b = 1u;
        ssize_t ignored = write(r->wake_w, &b, 1);
        (void)ignored;
        close(r->wake_w);
        r->wake_w = -1;
    }
#endif
    sup_mtx_unlock(&r->mtx);
    sup_stdin_unref(r);
    return 0;
}

/* ---- Detachable async stdout writer ---- */
typedef struct sup_wframe {
    uint8_t *data;
    size_t len;
    uint64_t seq; /* 0 for unordered */
    struct sup_wframe *next;
} sup_wframe;

typedef struct sup_writer {
    int64_t id;
    int refs;
    int64_t wake_stdin_id;
    sup_mutex mtx;
#ifdef _WIN32
    CONDITION_VARIABLE cv;
    HANDLE out_h;
    int owns_h;
#else
    pthread_cond_t cv;
    int out_fd;
    int owns_fd;
#endif
    sup_wframe *head;
    sup_wframe *tail;
    uint64_t next_seq;
    uint64_t acked_seq;
    int closed;
    int done;
    char err[256];
    struct sup_writer *next;
} sup_writer;

static sup_mutex g_sw_mtx = SUP_MUTEX_INIT;
static sup_writer *g_sw_head = NULL;
static int64_t g_sw_next = 1;

static void sup_writer_broadcast(sup_writer *w) {
#ifdef _WIN32
    WakeAllConditionVariable(&w->cv);
#else
    (void)pthread_cond_broadcast(&w->cv);
#endif
}

static void sup_writer_wait(sup_writer *w) {
#ifdef _WIN32
    SleepConditionVariableSRW(&w->cv, &w->mtx, INFINITE, 0);
#else
    (void)pthread_cond_wait(&w->cv, &w->mtx);
#endif
}

static void sup_writer_wait_ms(sup_writer *w, uint64_t ms) {
#ifdef _WIN32
    DWORD d = (DWORD)(ms > 0x7fffffffULL ? 0x7fffffffULL : ms);
    (void)SleepConditionVariableSRW(&w->cv, &w->mtx, d, 0);
#elif defined(__APPLE__)
    struct timespec rel;
    rel.tv_sec = (time_t)(ms / 1000u);
    rel.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)pthread_cond_timedwait_relative_np(&w->cv, &w->mtx, &rel);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return;
    uint64_t nsec = (uint64_t)ts.tv_nsec + (ms % 1000u) * 1000000ULL;
    ts.tv_sec += (time_t)(ms / 1000u) + (time_t)(nsec / 1000000000ULL);
    ts.tv_nsec = (long)(nsec % 1000000000ULL);
    (void)pthread_cond_timedwait(&w->cv, &w->mtx, &ts);
#endif
}

static void sup_writer_unref(sup_writer *w) {
    int dead = 0;
    sup_mtx_lock(&g_sw_mtx);
    w->refs -= 1;
    if (w->refs <= 0) dead = 1;
    sup_mtx_unlock(&g_sw_mtx);
    if (!dead) return;
    sup_wframe *f = w->head;
    while (f) {
        sup_wframe *nx = f->next;
        free(f->data);
        free(f);
        f = nx;
    }
#ifdef _WIN32
    if (w->owns_h && w->out_h && w->out_h != INVALID_HANDLE_VALUE) CloseHandle(w->out_h);
#else
    if (w->owns_fd && w->out_fd >= 0) close(w->out_fd);
    (void)pthread_cond_destroy(&w->cv);
    (void)pthread_mutex_destroy(&w->mtx);
#endif
    free(w);
}

static sup_writer *sup_writer_get(int64_t id) {
    if (id <= 0) return NULL;
    sup_mtx_lock(&g_sw_mtx);
    sup_writer *w = g_sw_head;
    while (w && w->id != id) w = w->next;
    if (w) w->refs += 1;
    sup_mtx_unlock(&g_sw_mtx);
    return w;
}

static int sup_writer_emit(sup_writer *w, const uint8_t *data, size_t len, char *ebuf, size_t ecap) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        DWORD chunk = (DWORD)((len - off) > 0x7fffffffULL ? 0x7fffffffULL : (len - off));
        DWORD written = 0;
        if (!WriteFile(w->out_h, data + off, chunk, &written, NULL)) {
            DWORD e = GetLastError();
            snprintf(ebuf, ecap, "stdout write failed (win32 error %lu)", (unsigned long)e);
            return -1;
        }
        if (written == 0) {
            snprintf(ebuf, ecap, "stdout write failed (broken pipe)");
            return -1;
        }
        off += (size_t)written;
#else
        ssize_t n = write(w->out_fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            snprintf(ebuf, ecap, "stdout write failed: %s", strerror(errno));
            return -1;
        }
        if (n == 0) {
            snprintf(ebuf, ecap, "stdout write failed: broken pipe");
            return -1;
        }
        off += (size_t)n;
#endif
    }
    return 0;
}

static void sup_writer_run(sup_writer *w) {
#ifndef _WIN32
    sigset_t ss;
    sigemptyset(&ss);
    sigaddset(&ss, SIGPIPE);
    (void)pthread_sigmask(SIG_BLOCK, &ss, NULL);
#endif
    int64_t wake_id = 0;
    int failed = 0;
    for (;;) {
        sup_mtx_lock(&w->mtx);
        while (!w->head && !w->closed) {
            sup_writer_wait(w);
        }
        sup_wframe *f = w->head;
        if (!f) {
            w->done = 1;
            sup_writer_broadcast(w);
            sup_mtx_unlock(&w->mtx);
            break;
        }
        w->head = f->next;
        if (!w->head) w->tail = NULL;
        sup_mtx_unlock(&w->mtx);

        char ebuf[256];
        ebuf[0] = '\0';
        int rc = sup_writer_emit(w, f->data, f->len, ebuf, sizeof(ebuf));
        uint64_t seq = f->seq;
        free(f->data);
        free(f);

        sup_mtx_lock(&w->mtx);
        if (rc != 0) {
            if (w->err[0] == '\0') {
                snprintf(w->err, sizeof(w->err), "%s", ebuf[0] ? ebuf : "stdout write failed");
            }
            w->done = 1;
            wake_id = w->wake_stdin_id;
            failed = 1;
            sup_writer_broadcast(w);
            sup_mtx_unlock(&w->mtx);
            break;
        }
        if (seq > w->acked_seq) {
            w->acked_seq = seq;
            sup_writer_broadcast(w);
        }
        sup_mtx_unlock(&w->mtx);
    }
    if (failed && wake_id > 0) {
        (void)ba_sos_stdin_wake(wake_id);
    }
    sup_writer_unref(w);
}

#ifdef _WIN32
static DWORD WINAPI sup_writer_thread(LPVOID raw) {
    sup_writer_run((sup_writer *)raw);
    return 0;
}
#else
static void *sup_writer_thread(void *raw) {
    sup_writer_run((sup_writer *)raw);
    return NULL;
}
#endif

int64_t ba_sos_writer_open(int64_t fd_or_neg1, int64_t wake_stdin_id) {
    sup_writer *w = (sup_writer *)calloc(1, sizeof(*w));
    if (!w) return fail64(ENOMEM);
    w->wake_stdin_id = wake_stdin_id;
#ifdef _WIN32
    InitializeSRWLock(&w->mtx);
    InitializeConditionVariable(&w->cv);
    if (fd_or_neg1 < 0) {
        w->out_h = GetStdHandle(STD_OUTPUT_HANDLE);
        w->owns_h = 0;
        if (!w->out_h || w->out_h == INVALID_HANDLE_VALUE) {
            free(w);
            return fail64(EBADF);
        }
    } else {
        HANDLE h = NULL; SOCKET s = 0; int is_sock = 0;
        if (!win_handle_lookup(fd_or_neg1, &h, &s, &is_sock) || is_sock || !h) {
            free(w);
            return fail64(EBADF);
        }
        HANDLE dup_h = NULL;
        if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup_h,
                             0, FALSE, DUPLICATE_SAME_ACCESS)) {
            int e = (int)GetLastError();
            free(w);
            return fail64(e);
        }
        w->out_h = dup_h;
        w->owns_h = 1;
    }
#else
    if (pthread_mutex_init(&w->mtx, NULL) != 0) { free(w); return fail64(ENOMEM); }
#if defined(__APPLE__)
    if (pthread_cond_init(&w->cv, NULL) != 0) {
        (void)pthread_mutex_destroy(&w->mtx);
        free(w);
        return fail64(ENOMEM);
    }
#else
    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        (void)pthread_mutex_destroy(&w->mtx);
        free(w);
        return fail64(ENOMEM);
    }
    (void)pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    int crc = pthread_cond_init(&w->cv, &cattr);
    (void)pthread_condattr_destroy(&cattr);
    if (crc != 0) {
        (void)pthread_mutex_destroy(&w->mtx);
        free(w);
        return fail64(crc);
    }
#endif
    if (fd_or_neg1 < 0) {
        w->out_fd = STDOUT_FILENO;
        w->owns_fd = 0;
    } else {
        int dfd = dup((int)fd_or_neg1);
        if (dfd < 0) {
            int e = errno;
            (void)pthread_cond_destroy(&w->cv);
            (void)pthread_mutex_destroy(&w->mtx);
            free(w);
            return fail64(e);
        }
        (void)fcntl(dfd, F_SETFD, FD_CLOEXEC);
        w->out_fd = dfd;
        w->owns_fd = 1;
    }
#if defined(__APPLE__) && defined(F_SETNOSIGPIPE)
    /* On macOS, SIGPIPE on a pipe is delivered process-wide rather than only to
       the calling thread, so per-thread pthread_sigmask alone cannot suppress it. */
    (void)fcntl(w->out_fd, F_SETNOSIGPIPE, 1);
#endif
#endif
    w->refs = 2;
    sup_mtx_lock(&g_sw_mtx);
    w->id = g_sw_next++;
    if (w->id <= 0) w->id = g_sw_next++;
    w->next = g_sw_head;
    g_sw_head = w;
    int64_t id = w->id;
    sup_mtx_unlock(&g_sw_mtx);
#ifdef _WIN32
    HANDLE th = CreateThread(NULL, 0, sup_writer_thread, w, 0, NULL);
    if (!th) {
        int e = (int)GetLastError();
        sup_mtx_lock(&g_sw_mtx);
        sup_writer **pp = &g_sw_head;
        while (*pp && *pp != w) pp = &(*pp)->next;
        if (*pp) *pp = w->next;
        sup_mtx_unlock(&g_sw_mtx);
        sup_writer_unref(w);
        sup_writer_unref(w);
        return fail64(e);
    }
    CloseHandle(th);
#else
    pthread_attr_t attr;
    int rc = pthread_attr_init(&attr);
    if (rc == 0) {
        (void)pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_t th;
        rc = pthread_create(&th, &attr, sup_writer_thread, w);
        (void)pthread_attr_destroy(&attr);
    }
    if (rc != 0) {
        sup_mtx_lock(&g_sw_mtx);
        sup_writer **pp = &g_sw_head;
        while (*pp && *pp != w) pp = &(*pp)->next;
        if (*pp) *pp = w->next;
        sup_mtx_unlock(&g_sw_mtx);
        sup_writer_unref(w);
        sup_writer_unref(w);
        return fail64(rc);
    }
#endif
    return id;
}

int32_t ba_sos_writer_push(int64_t id, const uint8_t *data, size_t len, int32_t ordered, uint64_t *out_seq) {
    if (len > 0 && !data) return fail_errno(EINVAL);
    sup_writer *w = sup_writer_get(id);
    if (!w) { tls_set_str("stdout writer closed"); return fail_errno(EBADF); }
    sup_wframe *f = (sup_wframe *)calloc(1, sizeof(*f));
    if (!f) { sup_writer_unref(w); tls_set_str("out of memory"); return fail_errno(ENOMEM); }
    if (len > 0) {
        f->data = (uint8_t *)malloc(len);
        if (!f->data) { free(f); sup_writer_unref(w); tls_set_str("out of memory"); return fail_errno(ENOMEM); }
        memcpy(f->data, data, len);
    }
    f->len = len;
    sup_mtx_lock(&w->mtx);
    if (w->closed || w->done) {
        tls_set_str(w->err[0] ? w->err : "stdout writer closed");
        sup_mtx_unlock(&w->mtx);
        free(f->data);
        free(f);
        sup_writer_unref(w);
        return fail_errno(EPIPE);
    }
    uint64_t seq = 0;
    if (ordered) {
        w->next_seq += 1u;
        seq = w->next_seq;
    }
    f->seq = seq;
    if (w->tail) w->tail->next = f;
    else w->head = f;
    w->tail = f;
    sup_writer_broadcast(w);
    sup_mtx_unlock(&w->mtx);
    if (out_seq) *out_seq = seq;
    sup_writer_unref(w);
    return 0;
}

int32_t ba_sos_writer_wait_seq(int64_t id, uint64_t seq) {
    sup_writer *w = sup_writer_get(id);
    if (!w) { tls_set_str("stdout writer closed"); return fail_errno(EBADF); }
    sup_mtx_lock(&w->mtx);
    while (w->acked_seq < seq && !w->done) {
        sup_writer_wait(w);
    }
    int32_t rc = 0;
    if (w->acked_seq < seq) {
        tls_set_str(w->err[0] ? w->err : "stdout writer closed");
        w->err[0] = '\0';
        rc = fail_errno(EPIPE);
    }
    sup_mtx_unlock(&w->mtx);
    sup_writer_unref(w);
    return rc;
}

/* Returns: 0 = ok, 1 = error (message in TLS, consumed). */
int32_t ba_sos_writer_check(int64_t id) {
    sup_writer *w = sup_writer_get(id);
    if (!w) return 0;
    int32_t rc = 0;
    sup_mtx_lock(&w->mtx);
    if (w->err[0] != '\0') {
        tls_set_str(w->err);
        w->err[0] = '\0';
        rc = 1;
    }
    sup_mtx_unlock(&w->mtx);
    sup_writer_unref(w);
    return rc;
}

/* Closes the queue and waits up to grace_ms for the detached writer thread to
   finish. Never joins a writer blocked past grace_ms.
   Returns: 0 = flushed cleanly, 1 = grace expired (detached), 2 = error in TLS. */
int32_t ba_sos_writer_close(int64_t id, uint64_t grace_ms) {
    if (id <= 0) return 0;
    sup_writer *w = NULL;
    sup_mtx_lock(&g_sw_mtx);
    sup_writer **pp = &g_sw_head;
    while (*pp) {
        if ((*pp)->id == id) {
            w = *pp;
            *pp = w->next;
            break;
        }
        pp = &(*pp)->next;
    }
    sup_mtx_unlock(&g_sw_mtx);
    if (!w) return 0;
    uint64_t deadline = 0;
    int bounded = sup_deadline_init(grace_ms, &deadline);
    sup_mtx_lock(&w->mtx);
    w->closed = 1;
    sup_writer_broadcast(w);
    while (!w->done) {
        uint64_t rem = sup_deadline_rem(bounded, deadline);
        if (bounded && rem == 0u) break;
        sup_writer_wait_ms(w, bounded ? rem : 60000u);
    }
    int32_t rc = w->done ? 0 : 1;
    if (w->err[0] != '\0') {
        tls_set_str(w->err);
        w->err[0] = '\0';
        rc = 2;
    }
    sup_mtx_unlock(&w->mtx);
    sup_writer_unref(w);
    return rc;
}
