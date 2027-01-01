/*
 * Portable C11 OS primitives for pure-Blood ba_frames.
 * Linux, macOS and Windows. Thread-safe. No arbitrary path or handle caps.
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
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>
#include <bcrypt.h>
typedef HANDLE fos_win_handle;
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/random.h>
#endif
typedef void *fos_win_handle;
#endif

/* =========================================================================
 * Thread-local output and error buffers
 * ========================================================================= */
typedef struct fos_tls {
    uint8_t *out;
    size_t out_len;
    size_t out_cap;
    uint8_t *err;
    size_t err_len;
    size_t err_cap;
} fos_tls;

#ifdef _WIN32
static INIT_ONCE g_fos_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_fos_tls_fls = FLS_OUT_OF_INDEXES;
static _Thread_local fos_tls *g_fos_tls_ptr = NULL;

static VOID WINAPI fos_tls_destroy(PVOID raw) {
    fos_tls *t = (fos_tls *)raw;
    g_fos_tls_ptr = NULL;
    if (t) {
        free(t->out);
        free(t->err);
        free(t);
    }
}
static BOOL CALLBACK fos_tls_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    g_fos_tls_fls = FlsAlloc(fos_tls_destroy);
    return g_fos_tls_fls != FLS_OUT_OF_INDEXES ? TRUE : FALSE;
}
static fos_tls *fos_tls_get(int create) {
    if (g_fos_tls_ptr) return g_fos_tls_ptr;
    if (!create) return NULL;
    fos_tls *t = (fos_tls *)calloc(1, sizeof(fos_tls));
    if (!t) return NULL;
    if (!InitOnceExecuteOnce(&g_fos_tls_once, fos_tls_init, NULL, NULL) ||
        !FlsSetValue(g_fos_tls_fls, t)) {
        free(t);
        return NULL;
    }
    g_fos_tls_ptr = t;
    return t;
}
#else
static pthread_once_t g_fos_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_fos_tls_key;
static _Thread_local fos_tls *g_fos_tls_ptr = NULL;

static void fos_tls_destroy_ptr(void *raw) {
    fos_tls *t = (fos_tls *)raw;
    g_fos_tls_ptr = NULL;
    if (t) {
        free(t->out);
        free(t->err);
        free(t);
    }
}
static void fos_tls_key_init(void) {
    (void)pthread_key_create(&g_fos_tls_key, fos_tls_destroy_ptr);
}
static fos_tls *fos_tls_get(int create) {
    if (g_fos_tls_ptr) return g_fos_tls_ptr;
    if (!create) return NULL;
    fos_tls *t = (fos_tls *)calloc(1, sizeof(fos_tls));
    if (!t) return NULL;
    (void)pthread_once(&g_fos_tls_once, fos_tls_key_init);
    if (pthread_setspecific(g_fos_tls_key, t) != 0) {
        free(t);
        return NULL;
    }
    g_fos_tls_ptr = t;
    return t;
}
#endif

static int fos_buf_set(uint8_t **pbuf, size_t *plen, size_t *pcap, const void *ptr, size_t len) {
    if (len > SIZE_MAX / 2) return -1;
    if (len > *pcap) {
        size_t cap = *pcap ? *pcap : 64;
        while (cap < len) {
            if (cap > SIZE_MAX / 2) { cap = len; break; }
            cap *= 2;
        }
        uint8_t *grown = (uint8_t *)realloc(*pbuf, cap);
        if (!grown) return -1;
        *pbuf = grown;
        *pcap = cap;
    }
    if (len > 0 && ptr) memcpy(*pbuf, ptr, len);
    *plen = len;
    return 0;
}

static void fos_out_clear(void) {
    fos_tls *t = fos_tls_get(1);
    if (t) t->out_len = 0;
}

static int fos_out_set(const void *ptr, size_t len) {
    fos_tls *t = fos_tls_get(1);
    if (!t) return -1;
    return fos_buf_set(&t->out, &t->out_len, &t->out_cap, ptr, len);
}

static int fos_out_append(const void *ptr, size_t len) {
    fos_tls *t = fos_tls_get(1);
    if (!t) return -1;
    if (len == 0) return 0;
    if (!ptr) return -1;
    if (len > SIZE_MAX - t->out_len) return -1;
    size_t total = t->out_len + len;
    if (total > t->out_cap) {
        size_t cap = t->out_cap ? t->out_cap : 64;
        while (cap < total) {
            if (cap > SIZE_MAX / 2) { cap = total; break; }
            cap *= 2;
        }
        uint8_t *grown = (uint8_t *)realloc(t->out, cap);
        if (!grown) return -1;
        t->out = grown;
        t->out_cap = cap;
    }
    memcpy(t->out + t->out_len, ptr, len);
    t->out_len = total;
    return 0;
}

static void fos_err_vset(const char *fmt, va_list ap) {
    fos_tls *t = fos_tls_get(1);
    if (!t) return;
    char stackbuf[512];
    va_list copy;
    va_copy(copy, ap);
    int needed = vsnprintf(stackbuf, sizeof(stackbuf), fmt, copy);
    va_end(copy);
    if (needed < 0) {
        (void)fos_buf_set(&t->err, &t->err_len, &t->err_cap, "operation failed", 16);
        return;
    }
    size_t n = (size_t)needed;
    if (n < sizeof(stackbuf)) {
        (void)fos_buf_set(&t->err, &t->err_len, &t->err_cap, stackbuf, n);
        return;
    }
    char *heap = (char *)malloc(n + 1);
    if (!heap) {
        (void)fos_buf_set(&t->err, &t->err_len, &t->err_cap, stackbuf, strlen(stackbuf));
        return;
    }
    (void)vsnprintf(heap, n + 1, fmt, ap);
    (void)fos_buf_set(&t->err, &t->err_len, &t->err_cap, heap, n);
    free(heap);
}

static void fos_set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fos_err_vset(fmt, ap);
    va_end(ap);
}

#ifndef _WIN32
static void fos_set_err_errno(const char *what, int e) {
    fos_set_err("%s: %s (errno %d)", what, strerror(e), e);
}
#endif

#ifdef _WIN32
static void fos_set_err_win(const char *what, DWORD e) {
    fos_set_err("%s: windows error %lu", what, (unsigned long)e);
}
#endif

uint64_t ba_frm_out_len(void) {
    fos_tls *t = fos_tls_get(0);
    return t ? (uint64_t)t->out_len : 0u;
}

uint64_t ba_frm_out_copy(uint8_t *dst, size_t dst_len) {
    fos_tls *t = fos_tls_get(0);
    if (!t || !dst || dst_len == 0 || t->out_len == 0) return 0u;
    size_t n = t->out_len < dst_len ? t->out_len : dst_len;
    memcpy(dst, t->out, n);
    return (uint64_t)n;
}

uint64_t ba_frm_err_len(void) {
    fos_tls *t = fos_tls_get(0);
    return t ? (uint64_t)t->err_len : 0u;
}

uint64_t ba_frm_err_copy(uint8_t *dst, size_t dst_len) {
    fos_tls *t = fos_tls_get(0);
    if (!t || !dst || dst_len == 0 || t->err_len == 0) return 0u;
    size_t n = t->err_len < dst_len ? t->err_len : dst_len;
    memcpy(dst, t->err, n);
    return (uint64_t)n;
}

/* =========================================================================
 * Small helpers
 * ========================================================================= */
#ifndef _WIN32
static void fos_put_u64_le(uint8_t *p, uint64_t v) {
    for (size_t i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (8u * i)) & 0xffu);
}
#endif

static int fos_fill_random(uint8_t *buf, size_t n) {
    if (n == 0) return 0;
#ifdef _WIN32
    size_t off = 0;
    while (off < n) {
        size_t rem = n - off;
        ULONG chunk = rem > 0xffffffffu ? 0xffffffffu : (ULONG)rem;
        if (BCryptGenRandom(NULL, buf + off, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) return -1;
        off += (size_t)chunk;
    }
    return 0;
#elif defined(__linux__)
    size_t off = 0;
    while (off < n) {
        ssize_t r = getrandom(buf + off, n - off, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        off += (size_t)r;
    }
    return 0;
#else
    arc4random_buf(buf, n);
    return 0;
#endif
}

static int fos_random_alnum(char *out, size_t n) {
    static const char ALPHABET[63] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    size_t filled = 0;
    uint8_t chunk[64];
    while (filled < n) {
        if (fos_fill_random(chunk, sizeof(chunk)) != 0) return -1;
        for (size_t i = 0; i < sizeof(chunk) && filled < n; i++) {
            uint8_t b = chunk[i];
            if (b < 248u) {
                out[filled] = ALPHABET[b % 62u];
                filled++;
            }
        }
    }
    out[n] = 0;
    return 0;
}

static int fos_is_sep(char c) {
#ifdef _WIN32
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
}

#ifdef _WIN32
static int fos_utf8_to_wide(const uint8_t *p, size_t n, wchar_t **out) {
    if (!out) return -1;
    *out = NULL;
    if (n > (SIZE_MAX / sizeof(wchar_t)) - 1) return -1;
    wchar_t *w = (wchar_t *)malloc((n + 1) * sizeof(wchar_t));
    if (!w) return -1;
    size_t wi = 0;
    size_t i = 0;
    while (i < n) {
        uint8_t b0 = p[i];
        uint32_t cp;
        size_t adv;
        if (b0 < 0x80u) {
            cp = b0;
            adv = 1;
        } else if ((b0 & 0xe0u) == 0xc0u) {
            if (i + 1 >= n) { free(w); return -1; }
            uint8_t b1 = p[i + 1];
            if ((b1 & 0xc0u) != 0x80u) { free(w); return -1; }
            cp = ((uint32_t)(b0 & 0x1fu) << 6) | (uint32_t)(b1 & 0x3fu);
            if (cp < 0x80u) { free(w); return -1; }
            adv = 2;
        } else if ((b0 & 0xf0u) == 0xe0u) {
            if (i + 2 >= n) { free(w); return -1; }
            uint8_t b1 = p[i + 1];
            uint8_t b2 = p[i + 2];
            if ((b1 & 0xc0u) != 0x80u || (b2 & 0xc0u) != 0x80u) { free(w); return -1; }
            cp = ((uint32_t)(b0 & 0x0fu) << 12) | ((uint32_t)(b1 & 0x3fu) << 6) | (uint32_t)(b2 & 0x3fu);
            if (cp < 0x800u || (cp >= 0xd800u && cp <= 0xdfffu)) { free(w); return -1; }
            adv = 3;
        } else if ((b0 & 0xf8u) == 0xf0u) {
            if (i + 3 >= n) { free(w); return -1; }
            uint8_t b1 = p[i + 1];
            uint8_t b2 = p[i + 2];
            uint8_t b3 = p[i + 3];
            if ((b1 & 0xc0u) != 0x80u || (b2 & 0xc0u) != 0x80u || (b3 & 0xc0u) != 0x80u) { free(w); return -1; }
            cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3fu) << 12) |
                 ((uint32_t)(b2 & 0x3fu) << 6) | (uint32_t)(b3 & 0x3fu);
            if (cp < 0x10000u || cp > 0x10ffffu) { free(w); return -1; }
            adv = 4;
        } else {
            free(w);
            return -1;
        }
        if (cp == 0u) { free(w); return -1; }
        if (cp <= 0xffffu) {
            w[wi++] = (wchar_t)cp;
        } else {
            uint32_t v = cp - 0x10000u;
            w[wi++] = (wchar_t)(0xd800u + (v >> 10));
            w[wi++] = (wchar_t)(0xdc00u + (v & 0x3ffu));
        }
        i += adv;
    }
    w[wi] = 0;
    *out = w;
    return 0;
}
#else
static int fos_path_c(const uint8_t *p, size_t n, char **out) {
    if (!out) return -1;
    *out = NULL;
    if (n > 0 && !p) return -1;
    if (n == SIZE_MAX) return -1;
    if (n > 0 && memchr(p, 0, n) != NULL) return -1;
    char *s = (char *)malloc(n + 1);
    if (!s) return -1;
    if (n > 0) memcpy(s, p, n);
    s[n] = 0;
    *out = s;
    return 0;
}
#endif

/* =========================================================================
 * Hash call counter
 * ========================================================================= */
static _Atomic uint64_t g_fos_hash_calls = 0u;

void ba_frm_hash_calls_inc(void) {
    (void)atomic_fetch_add(&g_fos_hash_calls, 1u);
}

uint64_t ba_frm_hash_calls_get(void) {
    return (uint64_t)atomic_load(&g_fos_hash_calls);
}

void ba_frm_hash_calls_set(uint64_t v) {
    atomic_store(&g_fos_hash_calls, (uint64_t)v);
}

/* =========================================================================
 * lstat token
 * ========================================================================= */
int32_t ba_frm_lstat_token(const uint8_t *path, size_t path_len, uint8_t *out_56, uint64_t *out_len) {
    if (!out_len) return 0;
    *out_len = 0u;
#ifdef _WIN32
    (void)path;
    (void)path_len;
    (void)out_56;
    return 0;
#else
    char *p = NULL;
    if (fos_path_c(path, path_len, &p) != 0) return 0;
    struct stat st;
    if (lstat(p, &st) != 0) {
        free(p);
        return 0;
    }
    free(p);
    if (!S_ISREG(st.st_mode)) return 0;
#if defined(__APPLE__)
    int64_t mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
    int64_t ctime_nsec = (int64_t)st.st_ctimespec.tv_nsec;
#else
    int64_t mtime_nsec = (int64_t)st.st_mtim.tv_nsec;
    int64_t ctime_nsec = (int64_t)st.st_ctim.tv_nsec;
#endif
    if (ctime_nsec == 0 || st.st_ino == 0) return 0;
    if (!out_56) return 0;
    fos_put_u64_le(out_56 + 0, (uint64_t)st.st_dev);
    fos_put_u64_le(out_56 + 8, (uint64_t)st.st_ino);
    fos_put_u64_le(out_56 + 16, (uint64_t)st.st_size);
    fos_put_u64_le(out_56 + 24, (uint64_t)(int64_t)st.st_mtime);
    fos_put_u64_le(out_56 + 32, (uint64_t)mtime_nsec);
    fos_put_u64_le(out_56 + 40, (uint64_t)(int64_t)st.st_ctime);
    fos_put_u64_le(out_56 + 48, (uint64_t)ctime_nsec);
    *out_len = 56u;
    return 1;
#endif
}

/* =========================================================================
 * Unbounded lock handle table
 * ========================================================================= */
typedef struct fos_lock_slot {
    int used;
    uint32_t gen;
#ifdef _WIN32
    HANDLE h;
#else
    int fd;
#endif
} fos_lock_slot;

#ifdef _WIN32
static SRWLOCK g_fos_lock_mu = SRWLOCK_INIT;
static void fos_lock_acquire_mu(void) { AcquireSRWLockExclusive(&g_fos_lock_mu); }
static void fos_lock_release_mu(void) { ReleaseSRWLockExclusive(&g_fos_lock_mu); }
#else
static pthread_mutex_t g_fos_lock_mu = PTHREAD_MUTEX_INITIALIZER;
static void fos_lock_acquire_mu(void) { (void)pthread_mutex_lock(&g_fos_lock_mu); }
static void fos_lock_release_mu(void) { (void)pthread_mutex_unlock(&g_fos_lock_mu); }
#endif

static fos_lock_slot *g_fos_locks = NULL;
static size_t g_fos_locks_len = 0;
static size_t g_fos_locks_cap = 0;
static uint32_t g_fos_lock_gen = 0;

static size_t fos_parent_len(const uint8_t *path, size_t n);
#ifdef _WIN32
static int fos_mkdir_all_wide(const wchar_t *w);
#else
static int fos_mkdir_all_c(const char *p);
#endif

static uint64_t fos_lock_register(int fd_or_invalid, fos_win_handle h_or_null) {
    uint64_t handle = 0;
    fos_lock_acquire_mu();
    size_t slot = SIZE_MAX;
    for (size_t i = 0; i < g_fos_locks_len; i++) {
        if (!g_fos_locks[i].used) { slot = i; break; }
    }
    if (slot == SIZE_MAX) {
        if (g_fos_locks_len == g_fos_locks_cap) {
            size_t next_cap = g_fos_locks_cap ? g_fos_locks_cap * 2 : 16;
            if (next_cap < g_fos_locks_cap || next_cap > ((size_t)0xfffffffeu)) {
                fos_lock_release_mu();
                return 0;
            }
            fos_lock_slot *grown = (fos_lock_slot *)realloc(g_fos_locks, next_cap * sizeof(fos_lock_slot));
            if (!grown) {
                fos_lock_release_mu();
                return 0;
            }
            memset(grown + g_fos_locks_cap, 0, (next_cap - g_fos_locks_cap) * sizeof(fos_lock_slot));
            g_fos_locks = grown;
            g_fos_locks_cap = next_cap;
        }
        slot = g_fos_locks_len++;
    }
    g_fos_lock_gen++;
    if (g_fos_lock_gen == 0u) g_fos_lock_gen = 1u;
    fos_lock_slot *s = &g_fos_locks[slot];
    s->used = 1;
    s->gen = g_fos_lock_gen;
#ifdef _WIN32
    (void)fd_or_invalid;
    s->h = (HANDLE)h_or_null;
#else
    (void)h_or_null;
    s->fd = fd_or_invalid;
#endif
    handle = (uint64_t)(slot + 1u) | ((uint64_t)s->gen << 32);
    fos_lock_release_mu();
    return handle;
}

static int fos_lock_take(uint64_t handle, int *fd_out, fos_win_handle *h_out) {
    if (handle == 0u) return 0;
    uint64_t low = handle & 0xffffffffu;
    uint32_t gen = (uint32_t)(handle >> 32);
    if (low == 0u) return 0;
    size_t idx = (size_t)(low - 1u);
    int ok = 0;
    fos_lock_acquire_mu();
    if (idx < g_fos_locks_len) {
        fos_lock_slot *s = &g_fos_locks[idx];
        if (s->used && s->gen == gen) {
            s->used = 0;
#ifdef _WIN32
            if (h_out) *h_out = (fos_win_handle)s->h;
            s->h = NULL;
            if (fd_out) *fd_out = -1;
#else
            if (fd_out) *fd_out = s->fd;
            s->fd = -1;
            if (h_out) *h_out = NULL;
#endif
            ok = 1;
        }
    }
    fos_lock_release_mu();
    return ok;
}

int64_t ba_frm_lock_open(const uint8_t *path, size_t path_len, uint32_t mode) {
    if (mode > 2u) {
        fos_set_err("lock_open: invalid mode %u", (unsigned)mode);
        return -1;
    }
#ifdef _WIN32
    if (path_len == 0u) {
        fos_set_err("lock_open: missing lock parent");
        return -1;
    }
    size_t plen = fos_parent_len(path, path_len);
    {
        uint8_t *parent = NULL;
        if (plen > 0u) {
            parent = (uint8_t *)malloc(plen);
            if (!parent) {
                fos_set_err("lock_open: out of memory");
                return -1;
            }
            memcpy(parent, path, plen);
        }
        const uint8_t *pdir = parent ? parent : (const uint8_t *)".";
        size_t pdir_len = parent ? plen : 1u;
        wchar_t *wp = NULL;
        if (fos_utf8_to_wide(pdir, pdir_len, &wp) != 0) {
            free(parent);
            fos_set_err("lock_open: invalid path");
            return -1;
        }
        int mk = fos_mkdir_all_wide(wp);
        free(wp);
        free(parent);
        if (mk != 0) return -1;
    }
    wchar_t *w = NULL;
    if (fos_utf8_to_wide(path, path_len, &w) != 0) {
        fos_set_err("lock_open: invalid path");
        return -1;
    }
    HANDLE h = CreateFileW(w, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        fos_set_err_win("lock_open", GetLastError());
        return -1;
    }
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    DWORD flags = 0;
    if (mode == 0u || mode == 2u) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (mode == 2u) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    for (;;) {
        if (LockFileEx(h, flags, 0, 1u, 0u, &ov)) break;
        DWORD e = GetLastError();
        if (mode == 2u && (e == ERROR_LOCK_VIOLATION || e == ERROR_IO_PENDING)) {
            CloseHandle(h);
            return 0;
        }
        CloseHandle(h);
        fos_set_err_win("lock_open", e);
        return -1;
    }
    uint64_t handle = fos_lock_register(-1, (fos_win_handle)h);
    if (handle == 0u) {
        CloseHandle(h);
        fos_set_err("lock_open: out of memory");
        return -1;
    }
    return (int64_t)handle;
#else
    if (path_len == 0u) {
        fos_set_err("lock_open: missing lock parent");
        return -1;
    }
    size_t plen = fos_parent_len(path, path_len);
    {
        uint8_t *parent = NULL;
        if (plen > 0u) {
            parent = (uint8_t *)malloc(plen);
            if (!parent) {
                fos_set_err("lock_open: out of memory");
                return -1;
            }
            memcpy(parent, path, plen);
        }
        const uint8_t *pdir = parent ? parent : (const uint8_t *)".";
        size_t pdir_len = parent ? plen : 1u;
        char *pc = NULL;
        if (fos_path_c(pdir, pdir_len, &pc) != 0) {
            free(parent);
            fos_set_err("lock_open: invalid path");
            return -1;
        }
        int mk = fos_mkdir_all_c(pc);
        free(pc);
        free(parent);
        if (mk != 0) return -1;
    }
    char *p = NULL;
    if (fos_path_c(path, path_len, &p) != 0) {
        fos_set_err("lock_open: invalid path");
        return -1;
    }
    int fd = -1;
    for (;;) {
        fd = open(p, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0 && errno == EINTR) continue;
        break;
    }
    int e = errno;
    free(p);
    if (fd < 0) {
        fos_set_err_errno("lock_open", e);
        return -1;
    }
    int op;
    if (mode == 0u || mode == 2u) {
        op = LOCK_EX | (mode == 2u ? LOCK_NB : 0);
    } else {
        op = LOCK_SH;
    }
    for (;;) {
        if (flock(fd, op) == 0) break;
        if (errno == EINTR) continue;
        e = errno;
        close(fd);
        if (mode == 2u && (e == EWOULDBLOCK || e == EAGAIN)) return 0;
        fos_set_err_errno("lock_open", e);
        return -1;
    }
    uint64_t handle = fos_lock_register(fd, NULL);
    if (handle == 0u) {
        close(fd);
        fos_set_err("lock_open: out of memory");
        return -1;
    }
    return (int64_t)handle;
#endif
}

int32_t ba_frm_lock_close(uint64_t handle) {
#ifdef _WIN32
    fos_win_handle h = NULL;
    if (!fos_lock_take(handle, NULL, &h)) {
        fos_set_err("lock_close: invalid handle");
        return -1;
    }
    if (h && !CloseHandle((HANDLE)h)) {
        fos_set_err_win("lock_close", GetLastError());
        return -1;
    }
    return 0;
#else
    int fd = -1;
    if (!fos_lock_take(handle, &fd, NULL)) {
        fos_set_err("lock_close: invalid handle");
        return -1;
    }
    if (fd >= 0 && close(fd) != 0) {
        fos_set_err_errno("lock_close", errno);
        return -1;
    }
    return 0;
#endif
}

/* =========================================================================
 * Directory sync, atomic write, permissions, temp files, stage directory
 * ========================================================================= */
int32_t ba_frm_sync_dir(const uint8_t *path, size_t path_len) {
#ifdef _WIN32
    (void)path;
    (void)path_len;
    return 0;
#else
    char *p = NULL;
    if (fos_path_c(path, path_len, &p) != 0) {
        fos_set_err("sync_dir: invalid path");
        return -1;
    }
    int fd = -1;
    for (;;) {
        fd = open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0 && errno == EINTR) continue;
        break;
    }
    int e = errno;
    free(p);
    if (fd < 0) {
        fos_set_err_errno("sync_dir", e);
        return -1;
    }
    for (;;) {
        if (fsync(fd) == 0) break;
        if (errno == EINTR) continue;
        e = errno;
        close(fd);
        fos_set_err_errno("sync_dir", e);
        return -1;
    }
    close(fd);
    return 0;
#endif
}

#ifdef _WIN32
static int fos_is_wsep(wchar_t c) {
    return c == L'\\' || c == L'/';
}

static int fos_mkdir_all_wide(const wchar_t *w) {
    size_t n = wcslen(w);
    if (n == 0) return 0;
    size_t start = 1;
    if (n >= 2u && fos_is_wsep(w[0]) && fos_is_wsep(w[1])) {
        if (n >= 4u && w[2] == L'?' && fos_is_wsep(w[3])) {
            if (n >= 8u && (w[4] == L'U' || w[4] == L'u')
                && (w[5] == L'N' || w[5] == L'n')
                && (w[6] == L'C' || w[6] == L'c')
                && fos_is_wsep(w[7])) {
                size_t p = 8u;
                while (p < n && !fos_is_wsep(w[p])) p++;
                if (p < n) p++;
                while (p < n && !fos_is_wsep(w[p])) p++;
                start = (p < n) ? p + 1u : n;
            } else if (n >= 6u && w[5] == L':') {
                start = 6u;
                if (start < n && fos_is_wsep(w[start])) start++;
            } else {
                start = n;
            }
        } else if (n >= 4u && w[2] == L'.' && fos_is_wsep(w[3])) {
            if (n >= 6u && w[5] == L':') {
                start = 6u;
                if (start < n && fos_is_wsep(w[start])) start++;
            } else {
                start = n;
            }
        } else {
            size_t p = 2u;
            while (p < n && !fos_is_wsep(w[p])) p++;
            if (p < n) p++;
            while (p < n && !fos_is_wsep(w[p])) p++;
            start = (p < n) ? p + 1u : n;
        }
    } else if (n >= 2u && w[1] == L':') {
        start = 2u;
        if (start < n && fos_is_wsep(w[start])) start++;
    } else if (fos_is_wsep(w[0])) {
        start = 1u;
    }
    if (start >= n) return 0;
    wchar_t *tmp = (wchar_t *)malloc((n + 1) * sizeof(wchar_t));
    if (!tmp) return -1;
    memcpy(tmp, w, (n + 1) * sizeof(wchar_t));
    for (size_t i = start; i <= n; i++) {
        if (tmp[i] == L'/' || tmp[i] == L'\\' || tmp[i] == 0) {
            wchar_t save = tmp[i];
            tmp[i] = 0;
            if (tmp[0] != 0 && !(wcslen(tmp) == 2 && tmp[1] == L':')) {
                if (!CreateDirectoryW(tmp, NULL)) {
                    DWORD e = GetLastError();
                    if (e != ERROR_ALREADY_EXISTS) {
                        free(tmp);
                        fos_set_err_win("create directory", e);
                        return -1;
                    }
                    DWORD attrs = GetFileAttributesW(tmp);
                    if (attrs == INVALID_FILE_ATTRIBUTES || !(attrs & FILE_ATTRIBUTE_DIRECTORY)) {
                        free(tmp);
                        fos_set_err("create directory: path exists and is not a directory");
                        return -1;
                    }
                }
            }
            tmp[i] = save;
        }
    }
    free(tmp);
    return 0;
}
#else
static int fos_mkdir_all_c(const char *p) {
    size_t n = strlen(p);
    if (n == 0) return 0;
    char *tmp = (char *)malloc(n + 1);
    if (!tmp) return -1;
    memcpy(tmp, p, n + 1);
    for (size_t i = 1; i <= n; i++) {
        if (tmp[i] == '/' || tmp[i] == 0) {
            char save = tmp[i];
            tmp[i] = 0;
            if (tmp[0] != 0) {
                if (mkdir(tmp, 0777) != 0) {
                    int e = errno;
                    if (e != EEXIST) {
                        free(tmp);
                        fos_set_err_errno("create directory", e);
                        return -1;
                    }
                    struct stat st;
                    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
                        free(tmp);
                        fos_set_err("create directory: path exists and is not a directory");
                        return -1;
                    }
                }
            }
            tmp[i] = save;
        }
    }
    free(tmp);
    return 0;
}
#endif

static size_t fos_parent_len(const uint8_t *path, size_t n) {
    while (n > 1u && fos_is_sep((char)path[n - 1])) n--;
    size_t i = n;
    while (i > 0u && !fos_is_sep((char)path[i - 1])) i--;
    if (i == 0u) return 0u;
    if (i == 1u) return 1u;
#ifdef _WIN32
    if (i == 3u && path[1] == ':' && n > 3u) return 3u;
#endif
    size_t plen = i - 1u;
    while (plen > 1u && fos_is_sep((char)path[plen - 1])) plen--;
    return plen;
}

#ifdef _WIN32
static int fos_write_all_handle(HANDLE h, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        size_t remain = len - off;
        DWORD chunk = remain > 0xffffffffu ? 0xffffffffu : (DWORD)remain;
        DWORD written = 0;
        if (!WriteFile(h, data + off, chunk, &written, NULL)) return -1;
        if (written == 0) return -1;
        off += (size_t)written;
    }
    return 0;
}
#else
static int fos_write_all_fd(int fd, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) { errno = EIO; return -1; }
        off += (size_t)w;
    }
    return 0;
}
#endif

static int fos_join_bytes(const uint8_t *dir, size_t dir_len, const char *name, size_t name_len,
                          uint8_t **out, size_t *out_len) {
    if (!out || !out_len) return -1;
    *out = NULL;
    *out_len = 0;
    if (dir_len > SIZE_MAX - name_len - 2u) return -1;
    int need_sep = 1;
    if (dir_len == 0u) need_sep = 0;
    else if (fos_is_sep((char)dir[dir_len - 1u])) need_sep = 0;
    size_t total = dir_len + (need_sep ? 1u : 0u) + name_len;
    uint8_t *buf = (uint8_t *)malloc(total + 1u);
    if (!buf) return -1;
    if (dir_len > 0u) memcpy(buf, dir, dir_len);
    size_t pos = dir_len;
    if (need_sep) {
#ifdef _WIN32
        buf[pos++] = '\\';
#else
        buf[pos++] = '/';
#endif
    }
    memcpy(buf + pos, name, name_len);
    buf[total] = 0;
    *out = buf;
    *out_len = total;
    return 0;
}

int32_t ba_frm_write_temp_in(const uint8_t *dir, size_t dir_len, const uint8_t *data, size_t data_len) {
    uint8_t *path = NULL;
    size_t path_len = 0;
    char name[32];
    for (;;) {
        if (fos_random_alnum(name + 8, 16u) != 0) {
            fos_set_err("write_temp_in: random generation failed");
            return -1;
        }
        memcpy(name, ".ba-tmp-", 8u);
        if (fos_join_bytes(dir, dir_len, name, 24u, &path, &path_len) != 0) {
            fos_set_err("write_temp_in: out of memory");
            return -1;
        }
#ifdef _WIN32
        wchar_t *w = NULL;
        if (fos_utf8_to_wide(path, path_len, &w) != 0) {
            free(path);
            fos_set_err("write_temp_in: invalid path");
            return -1;
        }
        HANDLE h = CreateFileW(w, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        free(w);
        if (h == INVALID_HANDLE_VALUE) {
            DWORD e = GetLastError();
            if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) {
                free(path);
                path = NULL;
                continue;
            }
            free(path);
            fos_set_err_win("write_temp_in", e);
            return -1;
        }
        if (fos_write_all_handle(h, data, data_len) != 0) {
            DWORD e = GetLastError();
            CloseHandle(h);
            wchar_t *dw = NULL;
            if (fos_utf8_to_wide(path, path_len, &dw) == 0) {
                DeleteFileW(dw);
                free(dw);
            }
            free(path);
            fos_set_err_win("write_temp_in", e);
            return -1;
        }
        if (!CloseHandle(h)) {
            DWORD e = GetLastError();
            free(path);
            fos_set_err_win("write_temp_in", e);
            return -1;
        }
#else
        char *cpath = NULL;
        if (fos_path_c(path, path_len, &cpath) != 0) {
            free(path);
            fos_set_err("write_temp_in: invalid path");
            return -1;
        }
        int fd = -1;
        for (;;) {
            fd = open(cpath, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (fd < 0 && errno == EINTR) continue;
            break;
        }
        if (fd < 0) {
            int e = errno;
            if (e == EEXIST) {
                free(cpath);
                free(path);
                path = NULL;
                continue;
            }
            free(cpath);
            free(path);
            fos_set_err_errno("write_temp_in", e);
            return -1;
        }
        if (fos_write_all_fd(fd, data, data_len) != 0) {
            int e = errno;
            close(fd);
            unlink(cpath);
            free(cpath);
            free(path);
            fos_set_err_errno("write_temp_in", e);
            return -1;
        }
        if (close(fd) != 0) {
            int e = errno;
            unlink(cpath);
            free(cpath);
            free(path);
            fos_set_err_errno("write_temp_in", e);
            return -1;
        }
        free(cpath);
#endif
        break;
    }
    int ok = fos_out_set(path, path_len);
    free(path);
    if (ok != 0) {
        fos_set_err("write_temp_in: out of memory");
        return -1;
    }
    return 0;
}

int32_t ba_frm_atomic_write(const uint8_t *path, size_t path_len, const uint8_t *data, size_t data_len, int32_t do_fsync) {
    if (path_len == 0u) {
        fos_set_err("atomic write: missing parent");
        return -1;
    }
    size_t plen = fos_parent_len(path, path_len);
    uint8_t *parent = NULL;
    size_t parent_len = 0;
    if (plen > 0u) {
        parent = (uint8_t *)malloc(plen);
        if (!parent) {
            fos_set_err("atomic write: out of memory");
            return -1;
        }
        memcpy(parent, path, plen);
        parent_len = plen;
    }
    const uint8_t *pdir = parent;
    size_t pdir_len = parent_len;
    if (parent == NULL) {
        pdir = (const uint8_t *)".";
        pdir_len = 1u;
    }
#ifdef _WIN32
    wchar_t *wp = NULL;
    if (fos_utf8_to_wide(pdir, pdir_len, &wp) != 0) {
        free(parent);
        fos_set_err("atomic write: invalid parent path");
        return -1;
    }
    if (fos_mkdir_all_wide(wp) != 0) {
        free(wp);
        free(parent);
        return -1;
    }
    free(wp);
#else
    char *pdir_c = NULL;
    if (fos_path_c(pdir, pdir_len, &pdir_c) != 0) {
        free(parent);
        fos_set_err("atomic write: invalid parent path");
        return -1;
    }
    if (fos_mkdir_all_c(pdir_c) != 0) {
        free(pdir_c);
        free(parent);
        return -1;
    }
    free(pdir_c);
#endif
    char name[32];
    int ok = 0;
    for (;;) {
        if (fos_random_alnum(name + 8, 16u) != 0) {
            fos_set_err("atomic write: random generation failed");
            ok = -1;
            break;
        }
        memcpy(name, ".ba-tmp-", 8u);
        uint8_t *tmp = NULL;
        size_t tmp_len = 0;
        if (fos_join_bytes(pdir, pdir_len, name, 24u, &tmp, &tmp_len) != 0) {
            fos_set_err("atomic write: out of memory");
            ok = -1;
            break;
        }
#ifdef _WIN32
        wchar_t *wt = NULL;
        if (fos_utf8_to_wide(tmp, tmp_len, &wt) != 0) {
            free(tmp);
            fos_set_err("atomic write: invalid temp path");
            ok = -1;
            break;
        }
        HANDLE h = CreateFileW(wt, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) {
            DWORD e = GetLastError();
            free(wt);
            free(tmp);
            if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) continue;
            fos_set_err_win("atomic write", e);
            ok = -1;
            break;
        }
        if (fos_write_all_handle(h, data, data_len) != 0) {
            DWORD e = GetLastError();
            CloseHandle(h);
            DeleteFileW(wt);
            free(wt);
            free(tmp);
            fos_set_err_win("atomic write", e);
            ok = -1;
            break;
        }
        if (do_fsync != 0 && !FlushFileBuffers(h)) {
            DWORD e = GetLastError();
            CloseHandle(h);
            DeleteFileW(wt);
            free(wt);
            free(tmp);
            fos_set_err_win("atomic write", e);
            ok = -1;
            break;
        }
        if (!CloseHandle(h)) {
            DWORD e = GetLastError();
            DeleteFileW(wt);
            free(wt);
            free(tmp);
            fos_set_err_win("atomic write", e);
            ok = -1;
            break;
        }
        wchar_t *wd = NULL;
        if (fos_utf8_to_wide(path, path_len, &wd) != 0) {
            DeleteFileW(wt);
            free(wt);
            free(tmp);
            fos_set_err("atomic write: invalid path");
            ok = -1;
            break;
        }
        DWORD mv = MOVEFILE_REPLACE_EXISTING | (do_fsync != 0 ? MOVEFILE_WRITE_THROUGH : 0u);
        if (!MoveFileExW(wt, wd, mv)) {
            DWORD e = GetLastError();
            DeleteFileW(wt);
            free(wd);
            free(wt);
            free(tmp);
            fos_set_err_win("atomic write", e);
            ok = -1;
            break;
        }
        free(wd);
        free(wt);
        free(tmp);
        break;
#else
        char *ctmp = NULL;
        if (fos_path_c(tmp, tmp_len, &ctmp) != 0) {
            free(tmp);
            fos_set_err("atomic write: invalid temp path");
            ok = -1;
            break;
        }
        int fd = -1;
        for (;;) {
            fd = open(ctmp, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (fd < 0 && errno == EINTR) continue;
            break;
        }
        if (fd < 0) {
            int e = errno;
            if (e == EEXIST) {
                free(ctmp);
                free(tmp);
                continue;
            }
            free(ctmp);
            free(tmp);
            fos_set_err_errno("atomic write", e);
            ok = -1;
            break;
        }
        if (fos_write_all_fd(fd, data, data_len) != 0) {
            int e = errno;
            close(fd);
            unlink(ctmp);
            free(ctmp);
            free(tmp);
            fos_set_err_errno("atomic write", e);
            ok = -1;
            break;
        }
        if (do_fsync != 0) {
            int synced = 0;
            for (;;) {
                if (fsync(fd) == 0) { synced = 1; break; }
                if (errno == EINTR) continue;
                break;
            }
            if (!synced) {
                int e = errno;
                close(fd);
                unlink(ctmp);
                free(ctmp);
                free(tmp);
                fos_set_err_errno("atomic write", e);
                ok = -1;
                break;
            }
        }
        if (close(fd) != 0) {
            int e = errno;
            unlink(ctmp);
            free(ctmp);
            free(tmp);
            fos_set_err_errno("atomic write", e);
            ok = -1;
            break;
        }
        char *cdst = NULL;
        if (fos_path_c(path, path_len, &cdst) != 0) {
            unlink(ctmp);
            free(ctmp);
            free(tmp);
            fos_set_err("atomic write: invalid path");
            ok = -1;
            break;
        }
        if (rename(ctmp, cdst) != 0) {
            int e = errno;
            unlink(ctmp);
            free(ctmp);
            free(cdst);
            free(tmp);
            fos_set_err_errno("atomic write", e);
            ok = -1;
            break;
        }
        free(ctmp);
        free(cdst);
        free(tmp);
        if (do_fsync != 0) {
            if (ba_frm_sync_dir(pdir, pdir_len) != 0) {
                ok = -1;
                break;
            }
        }
        break;
#endif
    }
    free(parent);
    return ok;
}

int32_t ba_frm_copy_perms(const uint8_t *src, size_t src_len, const uint8_t *dst, size_t dst_len) {
#ifdef _WIN32
    wchar_t *ws = NULL;
    wchar_t *wd = NULL;
    if (fos_utf8_to_wide(src, src_len, &ws) != 0) {
        fos_set_err("copy_perms: invalid source path");
        return -1;
    }
    if (fos_utf8_to_wide(dst, dst_len, &wd) != 0) {
        free(ws);
        fos_set_err("copy_perms: invalid destination path");
        return -1;
    }
    DWORD attrs = GetFileAttributesW(ws);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError();
        free(ws);
        free(wd);
        fos_set_err_win("copy_perms", e);
        return -1;
    }
    free(ws);
    if (!SetFileAttributesW(wd, attrs)) {
        DWORD e = GetLastError();
        free(wd);
        fos_set_err_win("copy_perms", e);
        return -1;
    }
    free(wd);
    return 0;
#else
    char *ps = NULL;
    char *pd = NULL;
    if (fos_path_c(src, src_len, &ps) != 0) {
        fos_set_err("copy_perms: invalid source path");
        return -1;
    }
    if (fos_path_c(dst, dst_len, &pd) != 0) {
        free(ps);
        fos_set_err("copy_perms: invalid destination path");
        return -1;
    }
    struct stat st;
    if (stat(ps, &st) != 0) {
        int e = errno;
        free(ps);
        free(pd);
        fos_set_err_errno("copy_perms", e);
        return -1;
    }
    free(ps);
    if (chmod(pd, st.st_mode & 07777) != 0) {
        int e = errno;
        free(pd);
        fos_set_err_errno("copy_perms", e);
        return -1;
    }
    free(pd);
    return 0;
#endif
}

int64_t ba_frm_create_stage_dir(const uint8_t *root, size_t root_len) {
    char suffix[32];
    uint8_t *dir = NULL;
    size_t dir_len = 0;
    for (;;) {
        if (fos_random_alnum(suffix + 11, 16u) != 0) {
            fos_set_err("create_stage_dir: random generation failed");
            return -1;
        }
        memcpy(suffix, ".ba-render-", 11u);
        if (fos_join_bytes(root, root_len, suffix, 27u, &dir, &dir_len) != 0) {
            fos_set_err("create_stage_dir: out of memory");
            return -1;
        }
#ifdef _WIN32
        wchar_t *wd = NULL;
        if (fos_utf8_to_wide(dir, dir_len, &wd) != 0) {
            free(dir);
            fos_set_err("create_stage_dir: invalid root path");
            return -1;
        }
        if (!CreateDirectoryW(wd, NULL)) {
            DWORD e = GetLastError();
            free(wd);
            if (e == ERROR_ALREADY_EXISTS) { free(dir); dir = NULL; continue; }
            free(dir);
            fos_set_err_win("create_stage_dir", e);
            return -1;
        }
        free(wd);
#else
        char *cdir = NULL;
        if (fos_path_c(dir, dir_len, &cdir) != 0) {
            free(dir);
            fos_set_err("create_stage_dir: invalid root path");
            return -1;
        }
        if (mkdir(cdir, 0700) != 0) {
            int e = errno;
            free(cdir);
            if (e == EEXIST) { free(dir); dir = NULL; continue; }
            free(dir);
            fos_set_err_errno("create_stage_dir", e);
            return -1;
        }
        free(cdir);
#endif
        break;
    }
    uint8_t *marker = NULL;
    size_t marker_len = 0;
    if (fos_join_bytes(dir, dir_len, ".ba-stage-v1", 12u, &marker, &marker_len) != 0) {
        free(dir);
        fos_set_err("create_stage_dir: out of memory");
        return -1;
    }
    char lockname[32];
    memcpy(lockname, ".ba-lock-", 9u);
    if (fos_random_alnum(lockname + 9, 16u) != 0) {
        free(marker);
        free(dir);
        fos_set_err("create_stage_dir: random generation failed");
        return -1;
    }
    uint8_t *locktmp = NULL;
    size_t locktmp_len = 0;
    if (fos_join_bytes(dir, dir_len, lockname, 25u, &locktmp, &locktmp_len) != 0) {
        free(marker);
        free(dir);
        fos_set_err("create_stage_dir: out of memory");
        return -1;
    }
#ifdef _WIN32
    wchar_t *wm = NULL;
    wchar_t *wt = NULL;
    if (fos_utf8_to_wide(marker, marker_len, &wm) != 0 ||
        fos_utf8_to_wide(locktmp, locktmp_len, &wt) != 0) {
        free(wm);
        free(wt);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err("create_stage_dir: invalid marker path");
        return -1;
    }
    HANDLE mh = CreateFileW(wt, GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    if (mh == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        free(wm);
        free(wt);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err_win("create_stage_dir", e);
        return -1;
    }
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    for (;;) {
        if (LockFileEx(mh, LOCKFILE_EXCLUSIVE_LOCK, 0, 1u, 0u, &ov)) break;
        DWORD e = GetLastError();
        CloseHandle(mh);
        DeleteFileW(wt);
        free(wm);
        free(wt);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err_win("create_stage_dir", e);
        return -1;
    }
    if (!MoveFileExW(wt, wm, MOVEFILE_REPLACE_EXISTING)) {
        DWORD e = GetLastError();
        CloseHandle(mh);
        DeleteFileW(wt);
        free(wm);
        free(wt);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err_win("create_stage_dir", e);
        return -1;
    }
    free(wt);
    uint64_t handle = fos_lock_register(-1, (fos_win_handle)mh);
    if (handle == 0u) {
        CloseHandle(mh);
        DeleteFileW(wm);
        free(wm);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err("create_stage_dir: out of memory");
        return -1;
    }
    free(wm);
#else
    char *cm = NULL;
    char *ct = NULL;
    if (fos_path_c(marker, marker_len, &cm) != 0 ||
        fos_path_c(locktmp, locktmp_len, &ct) != 0) {
        free(cm);
        free(ct);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err("create_stage_dir: invalid marker path");
        return -1;
    }
    int fd = -1;
    for (;;) {
        fd = open(ct, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0 && errno == EINTR) continue;
        break;
    }
    if (fd < 0) {
        int e = errno;
        free(ct);
        free(cm);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err_errno("create_stage_dir", e);
        return -1;
    }
    for (;;) {
        if (flock(fd, LOCK_EX) == 0) break;
        if (errno == EINTR) continue;
        int e = errno;
        close(fd);
        unlink(ct);
        free(ct);
        free(cm);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err_errno("create_stage_dir", e);
        return -1;
    }
    if (rename(ct, cm) != 0) {
        int e = errno;
        close(fd);
        unlink(ct);
        free(ct);
        free(cm);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err_errno("create_stage_dir", e);
        return -1;
    }
    free(ct);
    uint64_t handle = fos_lock_register(fd, NULL);
    if (handle == 0u) {
        close(fd);
        unlink(cm);
        rmdir(cm);
        free(cm);
        free(locktmp);
        free(marker);
        free(dir);
        fos_set_err("create_stage_dir: out of memory");
        return -1;
    }
    free(cm);
#endif
    int ok = fos_out_set(dir, dir_len);
    free(locktmp);
    free(marker);
    free(dir);
    if (ok != 0) {
        ba_frm_lock_close(handle);
        fos_set_err("create_stage_dir: out of memory");
        return -1;
    }
    return (int64_t)handle;
}

/* =========================================================================
 * EXR / PNG callbacks
 * ========================================================================= */
typedef void (*ba_frm_write_fn)(uint64_t ctx, const uint8_t *p, size_t n);
typedef int32_t (*ba_frm_exr_cb_fn)(const uint8_t *data, size_t len, int32_t has_size,
                                    uint32_t w, uint32_t h,
                                    ba_frm_write_fn write_out, uint64_t write_ctx);
typedef int32_t (*ba_frm_png_enc_cb_fn)(uint32_t w, uint32_t h, uint32_t channels,
                                        const uint8_t *data, size_t len,
                                        ba_frm_write_fn write_out, uint64_t write_ctx);

static _Atomic uintptr_t g_fos_exr_cb = 0u;
static _Atomic uintptr_t g_fos_png_enc_cb = 0u;

static void fos_write_out_cb(uint64_t ctx, const uint8_t *p, size_t n) {
    (void)ctx;
    if (!p || n == 0) return;
    (void)fos_out_append(p, n);
}

void ba_frm_set_exr_cb(uint64_t fp) {
    atomic_store(&g_fos_exr_cb, (uintptr_t)fp);
}

int32_t ba_frm_has_exr_cb(void) {
    return atomic_load(&g_fos_exr_cb) != 0u ? 1 : 0;
}

int32_t ba_frm_call_exr_cb(const uint8_t *data, size_t len, int32_t has_size, uint32_t w, uint32_t h) {
    uintptr_t raw = atomic_load(&g_fos_exr_cb);
    if (raw == 0u) {
        fos_set_err("EXR callback is not installed");
        return -1;
    }
    ba_frm_exr_cb_fn cb = (ba_frm_exr_cb_fn)raw;
    fos_out_clear();
    int32_t rc = cb(data, len, has_size, w, h, fos_write_out_cb, 0u);
    if (rc == 0) {
        fos_tls *t = fos_tls_get(0);
        if (!t || t->out_len != 64u) {
            fos_set_err("EXR callback returned invalid result length");
            fos_out_clear();
            return -1;
        }
    } else {
        fos_tls *t = fos_tls_get(0);
        if (!t || t->out_len == 0u) {
            fos_set_err("EXR validation failed");
        }
    }
    return rc;
}

void ba_frm_set_png_enc_cb(uint64_t fp) {
    atomic_store(&g_fos_png_enc_cb, (uintptr_t)fp);
}

int32_t ba_frm_has_png_enc_cb(void) {
    return atomic_load(&g_fos_png_enc_cb) != 0u ? 1 : 0;
}

int32_t ba_frm_call_png_enc_cb(uint32_t w, uint32_t h, uint32_t channels, const uint8_t *data, size_t len) {
    uintptr_t raw = atomic_load(&g_fos_png_enc_cb);
    if (raw == 0u) {
        fos_set_err("PNG encoder callback is not installed");
        return -1;
    }
    ba_frm_png_enc_cb_fn cb = (ba_frm_png_enc_cb_fn)raw;
    fos_out_clear();
    int32_t rc = cb(w, h, channels, data, len, fos_write_out_cb, 0u);
    if (rc == 0) {
        fos_tls *t = fos_tls_get(0);
        if (!t || t->out_len == 0u) {
            fos_set_err("PNG encoder callback returned empty output");
            return -1;
        }
    } else {
        fos_tls *t = fos_tls_get(0);
        if (!t || t->out_len == 0u) {
            fos_set_err("PNG encoding failed");
        }
    }
    return rc;
}
