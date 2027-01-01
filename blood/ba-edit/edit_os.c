/*
 * Portable C11 OS primitives for pure-Blood ba_edit (edit_os.c).
 * Shared across Linux, macOS and Windows. All exported symbols are prefixed
 * ba_ed_os_. Thread-safe; arbitrary-length data and error messages return
 * through a dynamically grown thread-local buffer.
 */
#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef WINVER
#define WINVER 0x0602
#endif
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#elif defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#elif defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <winternl.h>
#include <bcrypt.h>
#include <io.h>
#include <fcntl.h>
#include <process.h>
#include <sys/stat.h>
#include <wchar.h>

#ifndef OBJ_CASE_INSENSITIVE
#define OBJ_CASE_INSENSITIVE 0x00000040L
#endif
#ifndef OBJ_DONT_REPARSE
#define OBJ_DONT_REPARSE 0x00001000L
#endif
#ifndef FILE_OPEN_REPARSE_POINT
#define FILE_OPEN_REPARSE_POINT 0x00200000u
#endif
#ifndef FILE_DIRECTORY_FILE
#define FILE_DIRECTORY_FILE 0x00000001u
#endif
#ifndef FILE_NON_DIRECTORY_FILE
#define FILE_NON_DIRECTORY_FILE 0x00000040u
#endif
#ifndef FILE_SYNCHRONOUS_IO_NONALERT
#define FILE_SYNCHRONOUS_IO_NONALERT 0x00000020u
#endif
#ifndef SYMBOLIC_LINK_FLAG_DIRECTORY
#define SYMBOLIC_LINK_FLAG_DIRECTORY 0x1u
#endif
#ifndef SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE
#define SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE 0x2u
#endif
#ifndef ALL_PROCESSOR_GROUPS
#define ALL_PROCESSOR_GROUPS 0xffffu
#endif
#ifndef NTSYSAPI
#define NTSYSAPI __declspec(dllimport)
#endif
#ifndef NTAPI
#define NTAPI __stdcall
#endif
/* NtOpenFile and RtlNtStatusToDosError are declared by <winternl.h>. */
#else
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/random.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#ifndef RENAME_EXCL
#define RENAME_EXCL 0x00000004u
#endif
extern int renamex_np(const char *, const char *, unsigned int);
#endif
#endif

static _Thread_local int32_t g_err = 0;

#ifdef _WIN32
typedef SRWLOCK ed_os_mutex;
#define ED_OS_MUTEX_INIT SRWLOCK_INIT
static void ed_os_mutex_lock(ed_os_mutex *m) { AcquireSRWLockExclusive(m); }
static void ed_os_mutex_unlock(ed_os_mutex *m) { ReleaseSRWLockExclusive(m); }
#else
typedef pthread_mutex_t ed_os_mutex;
#define ED_OS_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
static void ed_os_mutex_lock(ed_os_mutex *m) { (void)pthread_mutex_lock(m); }
static void ed_os_mutex_unlock(ed_os_mutex *m) { (void)pthread_mutex_unlock(m); }
#endif

/* =========================================================================
 * Thread-local result buffer
 * ========================================================================= */
typedef struct ed_os_tls {
    uint8_t *data;
    size_t len;
    size_t cap;
} ed_os_tls;

#ifdef _WIN32
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_tls_fls = FLS_OUT_OF_INDEXES;
static int g_tls_ok = 0;
static _Thread_local ed_os_tls *g_tls_ptr = NULL;

static VOID WINAPI ed_os_tls_destroy(PVOID raw) {
    ed_os_tls *t = (ed_os_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}

static BOOL CALLBACK ed_os_tls_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    g_tls_fls = FlsAlloc(ed_os_tls_destroy);
    g_tls_ok = (g_tls_fls != FLS_OUT_OF_INDEXES) ? 1 : 0;
    return g_tls_ok ? TRUE : FALSE;
}

static ed_os_tls *ed_os_tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    ed_os_tls *t = (ed_os_tls *)calloc(1, sizeof(ed_os_tls));
    if (!t) {
        g_err = ENOMEM;
        return NULL;
    }
    if (!InitOnceExecuteOnce(&g_tls_once, ed_os_tls_init, NULL, NULL) ||
        !g_tls_ok || g_tls_fls == FLS_OUT_OF_INDEXES ||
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
static int g_tls_ok = 0;
static _Thread_local ed_os_tls *g_tls_ptr = NULL;

static void ed_os_tls_destroy(void *raw) {
    ed_os_tls *t = (ed_os_tls *)raw;
    g_tls_ptr = NULL;
    if (t) {
        free(t->data);
        free(t);
    }
}

static void ed_os_tls_key_init(void) {
    g_tls_ok = (pthread_key_create(&g_tls_key, ed_os_tls_destroy) == 0) ? 1 : 0;
}

static ed_os_tls *ed_os_tls_get(int create) {
    if (g_tls_ptr) return g_tls_ptr;
    if (!create) return NULL;
    ed_os_tls *t = (ed_os_tls *)calloc(1, sizeof(ed_os_tls));
    if (!t) {
        g_err = ENOMEM;
        return NULL;
    }
    if (pthread_once(&g_tls_once, ed_os_tls_key_init) != 0 || !g_tls_ok) {
        free(t);
        g_err = ENOMEM;
        return NULL;
    }
    if (pthread_setspecific(g_tls_key, t) != 0) {
        free(t);
        g_err = ENOMEM;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}
#endif

static uint8_t *ed_os_tls_alloc(size_t len) {
    ed_os_tls *t = ed_os_tls_get(1);
    if (!t) return NULL;
    if (len > t->cap) {
        size_t cap = t->cap ? t->cap : 64;
        while (cap < len) {
            if (cap > SIZE_MAX / 2) {
                cap = len;
                break;
            }
            cap *= 2;
        }
        uint8_t *grown = (uint8_t *)realloc(t->data, cap);
        if (!grown) {
            g_err = ENOMEM;
            return NULL;
        }
        t->data = grown;
        t->cap = cap;
    }
    t->len = len;
    return t->data;
}

static int32_t ed_os_tls_set(const void *ptr, size_t len) {
    if (len > 0 && !ptr) {
        g_err = EINVAL;
        return -1;
    }
    uint8_t *dst = ed_os_tls_alloc(len);
    if (!dst && len > 0) return -1;
    if (len > 0) memcpy(dst, ptr, len);
    return 0;
}

static int32_t ed_os_tls_set_str(const char *s) {
    if (!s) s = "";
    return ed_os_tls_set(s, strlen(s));
}

static int32_t ed_os_fail_msg(int e, const char *msg) {
    g_err = e;
    (void)ed_os_tls_set_str(msg ? msg : "");
    return -1;
}

static int32_t ed_os_fail(int e) {
    char suffix[64];
    int sw = snprintf(suffix, sizeof(suffix), " (os error %d)", (int)e);
    size_t slen = (sw > 0 && (size_t)sw < sizeof(suffix)) ? (size_t)sw : 0;
    g_err = e;
#ifdef _WIN32
    char *msg = NULL;
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS |
                                 FORMAT_MESSAGE_ALLOCATE_BUFFER,
                             NULL, (DWORD)e, 0, (LPSTR)&msg, 0, NULL);
    if (!msg) {
        char fallback[64];
        int fw = snprintf(fallback, sizeof(fallback), "OS error %d", (int)e);
        size_t fl = (fw > 0 && (size_t)fw < sizeof(fallback)) ? (size_t)fw : 0;
        uint8_t *dst = ed_os_tls_alloc(fl + slen);
        if (dst) {
            if (fl > 0) memcpy(dst, fallback, fl);
            if (slen > 0) memcpy(dst + fl, suffix, slen);
        }
        return -1;
    }
    if (n == 0) {
        LocalFree(msg);
        msg = NULL;
    } else {
        while (n > 0 && (msg[n - 1] == '\r' || msg[n - 1] == '\n' || msg[n - 1] == ' ')) {
            n--;
        }
        msg[n] = 0;
    }
    const char *base = msg ? msg : "OS error";
    size_t blen = strlen(base);
    uint8_t *dst = ed_os_tls_alloc(blen + slen);
    if (dst) {
        if (blen > 0) memcpy(dst, base, blen);
        if (slen > 0) memcpy(dst + blen, suffix, slen);
    }
    if (msg) LocalFree(msg);
    return -1;
#else
    const char *s = strerror(e);
    if (!s) s = "Unknown error";
    size_t blen = strlen(s);
    uint8_t *dst = ed_os_tls_alloc(blen + slen);
    if (dst) {
        if (blen > 0) memcpy(dst, s, blen);
        if (slen > 0) memcpy(dst + blen, suffix, slen);
    }
    return -1;
#endif
}

int32_t ba_ed_os_last_errno(void) { return g_err; }

uint64_t ba_ed_os_tls_len(void) {
    ed_os_tls *t = ed_os_tls_get(0);
    return t ? (uint64_t)t->len : 0u;
}

uint64_t ba_ed_os_tls_copy(uint8_t *dst, size_t dst_len) {
    ed_os_tls *t = ed_os_tls_get(0);
    if (!t || !dst || dst_len == 0 || t->len == 0) return 0u;
    size_t n = t->len < dst_len ? t->len : dst_len;
    memcpy(dst, t->data, n);
    return (uint64_t)n;
}

/* =========================================================================
 * FileId packing (64-byte little-endian record) and common parsing
 * ========================================================================= */
static void ed_os_put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void ed_os_put_u64le(uint8_t *p, uint64_t v) {
    for (size_t i = 0; i < 8; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xffu);
    }
}

static void ed_os_pack_file_id(uint8_t *out, uint64_t dev, uint64_t ino, uint64_t ino_hi,
                               uint64_t len, int64_t mtime_sec, uint32_t mtime_nsec,
                               int64_t ctime_sec, uint32_t ctime_nsec,
                               int is_file, int is_dir, int is_symlink) {
    memset(out, 0, 64);
    ed_os_put_u64le(out + 0, dev);
    ed_os_put_u64le(out + 8, ino);
    ed_os_put_u64le(out + 16, ino_hi);
    ed_os_put_u64le(out + 24, len);
    ed_os_put_u64le(out + 32, (uint64_t)mtime_sec);
    ed_os_put_u32le(out + 40, mtime_nsec);
    ed_os_put_u32le(out + 44, ctime_nsec);
    ed_os_put_u64le(out + 48, (uint64_t)ctime_sec);
    uint64_t flags = (is_file ? 1u : 0u) | (is_dir ? 2u : 0u) | (is_symlink ? 4u : 0u);
    ed_os_put_u64le(out + 56, flags);
}

typedef struct ed_os_part {
    const uint8_t *p;
    size_t n;
} ed_os_part;

static int32_t ed_os_parse_parts(const uint8_t *parts, size_t parts_n,
                                 ed_os_part **out_parts, size_t *out_n) {
    *out_parts = NULL;
    *out_n = 0;
    if (!parts || parts_n == 0 || parts[parts_n - 1] != 0) {
        return ed_os_fail_msg(EINVAL, "expected a project-relative file");
    }
    size_t count = 0;
    for (size_t i = 0; i < parts_n; i++) {
        if (parts[i] == 0) count++;
    }
    if (count == 0 || count > SIZE_MAX / sizeof(ed_os_part)) {
        return ed_os_fail_msg(EINVAL, "expected a project-relative file");
    }
    ed_os_part *ps = (ed_os_part *)malloc(count * sizeof(ed_os_part));
    if (!ps) return ed_os_fail(ENOMEM);
    size_t pos = 0;
    for (size_t k = 0; k < count; k++) {
        size_t start = pos;
        while (pos < parts_n && parts[pos] != 0) pos++;
        if (pos >= parts_n) {
            free(ps);
            return ed_os_fail_msg(EINVAL, "expected a project-relative file");
        }
        size_t len = pos - start;
        if (len == 0 ||
            (len == 1 && parts[start] == '.') ||
            (len == 2 && parts[start] == '.' && parts[start + 1] == '.')) {
            free(ps);
            return ed_os_fail_msg(EINVAL, "expected a project-relative file");
        }
        for (size_t j = 0; j < len; j++) {
            uint8_t ch = parts[start + j];
            if (ch == '/' || ch == '\\' || ch == ':') {
                free(ps);
                return ed_os_fail_msg(EINVAL, "expected a project-relative file");
            }
        }
        ps[k].p = parts + start;
        ps[k].n = len;
        pos++;
    }
    if (pos != parts_n) {
        free(ps);
        return ed_os_fail_msg(EINVAL, "expected a project-relative file");
    }
    *out_parts = ps;
    *out_n = count;
    return 0;
}

/* =========================================================================
 * POSIX helpers
 * ========================================================================= */
#ifndef _WIN32

static char *ed_os_dup_cstr(const uint8_t *p, size_t n) {
    if (n > 0 && !p) {
        ed_os_fail_msg(EINVAL, "invalid path");
        return NULL;
    }
    if (n > 0 && memchr(p, 0, n) != NULL) {
        ed_os_fail_msg(EINVAL, "path contains NUL byte");
        return NULL;
    }
    if (n == SIZE_MAX) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    char *s = (char *)malloc(n + 1);
    if (!s) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    if (n > 0) memcpy(s, p, n);
    s[n] = 0;
    return s;
}

static char *ed_os_posix_parent_of(const char *p) {
    size_t len = strlen(p);
    while (len > 1 && p[len - 1] == '/') len--;
    size_t cut = len;
    while (cut > 0 && p[cut - 1] != '/') cut--;
    if (cut == 0) {
        char *dot = (char *)malloc(2);
        if (!dot) {
            ed_os_fail(ENOMEM);
            return NULL;
        }
        dot[0] = '.';
        dot[1] = 0;
        return dot;
    }
    size_t sepidx = cut - 1;
    if (sepidx == 0) {
        char *root = (char *)malloc(2);
        if (!root) {
            ed_os_fail(ENOMEM);
            return NULL;
        }
        root[0] = '/';
        root[1] = 0;
        return root;
    }
    char *parent = (char *)malloc(sepidx + 1);
    if (!parent) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    memcpy(parent, p, sepidx);
    size_t pl = sepidx;
    while (pl > 1 && parent[pl - 1] == '/') pl--;
    parent[pl] = 0;
    return parent;
}

static int32_t ed_os_mkdir_all_posix(char *p) {
    struct stat st;
    if (stat(p, &st) == 0) {
        if (S_ISDIR(st.st_mode)) return 0;
        return ed_os_fail_msg(EEXIST, "path exists and is not a directory");
    }
    if (mkdir(p, 0777) == 0) return 0;
    int e = errno;
    if (e == EEXIST) {
        if (stat(p, &st) == 0 && S_ISDIR(st.st_mode)) return 0;
        return ed_os_fail_msg(EEXIST, "path exists and is not a directory");
    }
    if (e != ENOENT) return ed_os_fail(e);
    size_t len = strlen(p);
    while (len > 1 && p[len - 1] == '/') len--;
    if (len <= 1) return ed_os_fail(e);
    size_t cut = len;
    while (cut > 0 && p[cut - 1] != '/') cut--;
    if (cut == 0) return ed_os_fail(e);
    size_t plen = cut - 1;
    while (plen > 1 && p[plen - 1] == '/') plen--;
    if (plen == 0) return ed_os_fail(e);
    char saved = p[plen];
    p[plen] = 0;
    int32_t rc = ed_os_mkdir_all_posix(p);
    p[plen] = saved;
    if (rc != 0) return rc;
    if (mkdir(p, 0777) != 0) {
        int e2 = errno;
        if (e2 == EEXIST && stat(p, &st) == 0 && S_ISDIR(st.st_mode)) return 0;
        return ed_os_fail(e2);
    }
    return 0;
}

static void ed_os_stat_times(const struct stat *st, int64_t *msec, uint32_t *mnsec,
                             int64_t *csec, uint32_t *cnsec) {
#ifdef __APPLE__
    *msec = (int64_t)st->st_mtimespec.tv_sec;
    *mnsec = (uint32_t)st->st_mtimespec.tv_nsec;
    *csec = (int64_t)st->st_ctimespec.tv_sec;
    *cnsec = (uint32_t)st->st_ctimespec.tv_nsec;
#else
    *msec = (int64_t)st->st_mtim.tv_sec;
    *mnsec = (uint32_t)st->st_mtim.tv_nsec;
    *csec = (int64_t)st->st_ctim.tv_sec;
    *cnsec = (uint32_t)st->st_ctim.tv_nsec;
#endif
}

static void ed_os_stat_to_pack(const struct stat *st, uint8_t *out) {
    int64_t msec = 0;
    int64_t csec = 0;
    uint32_t mnsec = 0;
    uint32_t cnsec = 0;
    ed_os_stat_times(st, &msec, &mnsec, &csec, &cnsec);
    ed_os_pack_file_id(out,
                       (uint64_t)st->st_dev,
                       (uint64_t)st->st_ino,
                       0u,
                       (uint64_t)st->st_size,
                       msec, mnsec, csec, cnsec,
                       S_ISREG(st->st_mode) ? 1 : 0,
                       S_ISDIR(st->st_mode) ? 1 : 0,
                       S_ISLNK(st->st_mode) ? 1 : 0);
}

/* Dynamic pthread_atfork child-close table: never-freed fixed-size chunks
 * with atomic slots. The child handler only performs atomic loads/exchanges
 * and close(), so it is async-signal-safe. Chunks are appended under the
 * mutex and published with release semantics; they are never reallocated. */
#define ED_OS_FORK_CHUNK 64
typedef struct ed_os_fork_chunk {
    _Atomic int fds[ED_OS_FORK_CHUNK];
    _Atomic(struct ed_os_fork_chunk *) next;
} ed_os_fork_chunk;

static pthread_once_t g_fork_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_fork_mtx = PTHREAD_MUTEX_INITIALIZER;
static _Atomic(ed_os_fork_chunk *) g_fork_head = NULL;
static int g_fork_ok = 1;

static void ed_os_fork_child(void) {
    ed_os_fork_chunk *c = atomic_load_explicit(&g_fork_head, memory_order_acquire);
    while (c) {
        for (size_t i = 0; i < ED_OS_FORK_CHUNK; i++) {
            int fd = atomic_exchange_explicit(&c->fds[i], -1, memory_order_relaxed);
            if (fd >= 0) (void)close(fd);
        }
        c = atomic_load_explicit(&c->next, memory_order_acquire);
    }
}

static void ed_os_fork_init_once(void) {
    /* Chunks are never freed and published with release/acquire atomics, so a
     * child-only handler stays async-signal-safe and never leaves g_fork_mtx
     * locked in a forked child. */
    g_fork_ok = pthread_atfork(NULL, NULL, ed_os_fork_child) == 0 ? 1 : 0;
}

static int32_t ed_os_fork_register(int fd) {
    if (pthread_once(&g_fork_once, ed_os_fork_init_once) != 0) return -1;
    if (!g_fork_ok) return -1;
    if (pthread_mutex_lock(&g_fork_mtx) != 0) return -1;
    ed_os_fork_chunk *head = atomic_load_explicit(&g_fork_head, memory_order_acquire);
    for (ed_os_fork_chunk *c = head; c; c = atomic_load_explicit(&c->next, memory_order_acquire)) {
        for (size_t i = 0; i < ED_OS_FORK_CHUNK; i++) {
            int expect = -1;
            if (atomic_compare_exchange_strong_explicit(&c->fds[i], &expect, fd,
                                                        memory_order_release,
                                                        memory_order_relaxed)) {
                (void)pthread_mutex_unlock(&g_fork_mtx);
                return 0;
            }
        }
    }
    ed_os_fork_chunk *chunk = (ed_os_fork_chunk *)malloc(sizeof(ed_os_fork_chunk));
    if (!chunk) {
        (void)pthread_mutex_unlock(&g_fork_mtx);
        return -1;
    }
    for (size_t i = 0; i < ED_OS_FORK_CHUNK; i++) {
        atomic_init(&chunk->fds[i], -1);
    }
    atomic_init(&chunk->next, head);
    atomic_store_explicit(&chunk->fds[0], fd, memory_order_release);
    atomic_store_explicit(&g_fork_head, chunk, memory_order_release);
    (void)pthread_mutex_unlock(&g_fork_mtx);
    return 0;
}

static void ed_os_fork_forget(int fd) {
    if (pthread_once(&g_fork_once, ed_os_fork_init_once) != 0 || !g_fork_ok) return;
    if (pthread_mutex_lock(&g_fork_mtx) != 0) return;
    ed_os_fork_chunk *head = atomic_load_explicit(&g_fork_head, memory_order_acquire);
    for (ed_os_fork_chunk *c = head; c; c = atomic_load_explicit(&c->next, memory_order_acquire)) {
        for (size_t i = 0; i < ED_OS_FORK_CHUNK; i++) {
            int cur = atomic_load_explicit(&c->fds[i], memory_order_relaxed);
            if (cur == fd) {
                atomic_store_explicit(&c->fds[i], -1, memory_order_release);
            }
        }
    }
    (void)pthread_mutex_unlock(&g_fork_mtx);
}

static int32_t ed_os_random_fill(uint8_t *out, size_t len) {
    if (len == 0) return 0;
    if (!out) return ed_os_fail_msg(EINVAL, "invalid random buffer");
#if defined(__APPLE__)
    arc4random_buf(out, len);
    return 0;
#else
    size_t got = 0;
    while (got < len) {
        ssize_t n = getrandom(out + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == ENOSYS) {
                int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
                if (fd < 0) return ed_os_fail(errno);
                while (got < len) {
                    ssize_t r = read(fd, out + got, len - got);
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        int e = errno;
                        (void)close(fd);
                        return ed_os_fail(e);
                    }
                    if (r == 0) {
                        (void)close(fd);
                        return ed_os_fail_msg(EIO, "short read from /dev/urandom");
                    }
                    got += (size_t)r;
                }
                (void)close(fd);
                return 0;
            }
            return ed_os_fail(errno);
        }
        got += (size_t)n;
    }
    return 0;
#endif
}

static int32_t ed_os_temp_create_posix(const char *parent, char **out_path, int *out_fd) {
    for (;;) {
        uint64_t r = 0;
        if (ed_os_random_fill((uint8_t *)&r, sizeof(r)) != 0) return -1;
        char name[96];
        int w = snprintf(name, sizeof(name), ".ba-ed-tmp-%lu-%016llx",
                         (unsigned long)getpid(), (unsigned long long)r);
        if (w < 0 || (size_t)w >= sizeof(name)) {
            return ed_os_fail_msg(EOVERFLOW, "temporary name too long");
        }
        size_t pl = strlen(parent);
        int need_sep = pl > 0 && parent[pl - 1] != '/';
        if (pl > SIZE_MAX - (size_t)w - 2) return ed_os_fail(ENOMEM);
        size_t total = pl + (size_t)(need_sep ? 1 : 0) + (size_t)w;
        char *full = (char *)malloc(total + 1);
        if (!full) return ed_os_fail(ENOMEM);
        memcpy(full, parent, pl);
        size_t at = pl;
        if (need_sep) full[at++] = '/';
        memcpy(full + at, name, (size_t)w + 1);
        int fd = open(full, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        int e = errno;
        if (fd >= 0) {
            *out_path = full;
            *out_fd = fd;
            return 0;
        }
        free(full);
        if (e == EEXIST) continue;
        return ed_os_fail(e);
    }
}

static int32_t ed_os_write_all_fd_posix(int fd, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return ed_os_fail(errno);
        }
        if (w == 0) return ed_os_fail_msg(EIO, "short write");
        off += (size_t)w;
    }
    return 0;
}

static int32_t ed_os_fsync_fd_posix(int fd) {
    for (;;) {
        if (fsync(fd) == 0) return 0;
        if (errno == EINTR) continue;
        return ed_os_fail(errno);
    }
}

static int32_t ed_os_sync_dir_posix(const char *dir) {
    int fd = open(dir, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return ed_os_fail(errno);
    int32_t rc = 0;
    for (;;) {
        if (fsync(fd) == 0) break;
        int e = errno;
        if (e == EINTR) continue;
        if (e == EINVAL || e == ENOTSUP || e == EOPNOTSUPP) break;
        rc = ed_os_fail(e);
        break;
    }
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    return rc;
}

static int32_t ed_os_rename_noreplace_cstr(const char *src, const char *dst) {
#if defined(__linux__) && defined(SYS_renameat2)
    if (syscall(SYS_renameat2, AT_FDCWD, src, AT_FDCWD, dst, 1u) == 0) return 1;
    {
        int e = errno;
        if (e == EEXIST) return 0;
        if (e != ENOSYS && e != EINVAL && e != EOPNOTSUPP) return ed_os_fail(e);
    }
#elif defined(__APPLE__)
    if (renamex_np(src, dst, RENAME_EXCL) == 0) return 1;
    {
        int e = errno;
        if (e == EEXIST) return 0;
        if (e != ENOSYS && e != ENOTSUP && e != EINVAL && e != EOPNOTSUPP) return ed_os_fail(e);
    }
#endif
    struct stat st;
    if (lstat(src, &st) != 0) return ed_os_fail(errno);
    if (S_ISDIR(st.st_mode)) {
        return ed_os_fail_msg(EOPNOTSUPP, "atomic no-replace rename unsupported for directories");
    }
    if (linkat(AT_FDCWD, src, AT_FDCWD, dst, 0) == 0) {
        if (unlink(src) != 0) {
            int ue = errno;
            (void)unlink(dst);
            return ed_os_fail(ue);
        }
        return 1;
    }
    {
        int le = errno;
        if (le == EEXIST) return 0;
        if (le == EPERM || le == EOPNOTSUPP || le == ENOTSUP || le == EXDEV ||
            le == EMLINK || le == ENOSYS) {
            return ed_os_fail_msg(le, "atomic no-replace rename unsupported");
        }
        return ed_os_fail(le);
    }
}

static int32_t ed_os_remove_dir_contents_fd(int dirfd) {
    DIR *d = fdopendir(dirfd);
    if (!d) {
        int de = errno;
        (void)close(dirfd);
        return ed_os_fail(de);
    }
    int32_t rc = 0;
    int saved_err = 0;
    for (;;) {
        errno = 0;
        struct dirent *ent = readdir(d);
        if (!ent) {
            int e = errno;
            if (e != 0) {
                saved_err = e;
                rc = -1;
            }
            break;
        }
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        int child_fd = openat(dirfd, ent->d_name,
                              O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        if (child_fd >= 0) {
            if (ed_os_remove_dir_contents_fd(child_fd) != 0) {
                saved_err = g_err;
                rc = -1;
                break;
            }
            if (unlinkat(dirfd, ent->d_name, AT_REMOVEDIR) != 0) {
                int e = errno;
                if (e != ENOENT) {
                    saved_err = e;
                    rc = -1;
                    break;
                }
            }
        } else {
            int e = errno;
            if (e == ENOENT) continue;
            if (e == ENOTDIR || e == ELOOP) {
                if (unlinkat(dirfd, ent->d_name, 0) != 0 && errno != ENOENT) {
                    saved_err = errno;
                    rc = -1;
                    break;
                }
                continue;
            }
            saved_err = e;
            rc = -1;
            break;
        }
    }
    (void)closedir(d);
    if (rc != 0) {
        g_err = saved_err;
        return -1;
    }
    return 0;
}

static int32_t ed_os_remove_tree_posix(const char *path) {
    int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        int e = errno;
        if (e == ENOENT) return 0;
        if (e == ENOTDIR || e == ELOOP) {
            if (unlink(path) != 0) {
                int ue = errno;
                if (ue == ENOENT) return 0;
                return ed_os_fail(ue);
            }
            return 0;
        }
        return ed_os_fail(e);
    }
    if (ed_os_remove_dir_contents_fd(fd) != 0) return -1;
    if (rmdir(path) != 0) {
        int e = errno;
        if (e == ENOENT) return 0;
        return ed_os_fail(e);
    }
    return 0;
}

#else /* _WIN32 */

/* =========================================================================
 * Windows helpers
 * ========================================================================= */
static wchar_t *ed_os_utf8_to_wide(const uint8_t *p, size_t n) {
    if (n > 0 && !p) {
        ed_os_fail_msg(EINVAL, "invalid path");
        return NULL;
    }
    if (n > 0 && memchr(p, 0, n) != NULL) {
        ed_os_fail_msg(EINVAL, "path contains NUL byte");
        return NULL;
    }
    if (n > (size_t)INT_MAX) {
        ed_os_fail_msg(ENAMETOOLONG, "path too long");
        return NULL;
    }
    int need = 0;
    if (n > 0) {
        need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, NULL, 0);
        if (need <= 0) {
            ed_os_fail((int)GetLastError());
            return NULL;
        }
    }
    size_t wlen = (size_t)need;
    if (wlen > (SIZE_MAX / sizeof(wchar_t)) - 1) {
        ed_os_fail_msg(ENOMEM, "path too long");
        return NULL;
    }
    wchar_t *w = (wchar_t *)malloc((wlen + 1) * sizeof(wchar_t));
    if (!w) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    if (wlen > 0) {
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, w, need) <= 0) {
            DWORD e = GetLastError();
            free(w);
            ed_os_fail((int)e);
            return NULL;
        }
    }
    w[wlen] = 0;
    return w;
}

static int32_t ed_os_tls_set_wide(const wchar_t *w, size_t wlen) {
    if (wlen > (size_t)INT_MAX) return ed_os_fail_msg(ENAMETOOLONG, "path too long");
    int need = WideCharToMultiByte(CP_UTF8, 0, w, (int)wlen, NULL, 0, NULL, NULL);
    if (need <= 0) return ed_os_fail((int)GetLastError());
    uint8_t *dst = ed_os_tls_alloc((size_t)need);
    if (!dst) return -1;
    if (WideCharToMultiByte(CP_UTF8, 0, w, (int)wlen, (char *)dst, need, NULL, NULL) <= 0) {
        return ed_os_fail((int)GetLastError());
    }
    return 0;
}

static wchar_t *ed_os_win_strdup_len(const wchar_t *s, size_t len) {
    if (len > (SIZE_MAX / sizeof(wchar_t)) - 1) {
        ed_os_fail_msg(ENOMEM, "path too long");
        return NULL;
    }
    wchar_t *out = (wchar_t *)malloc((len + 1) * sizeof(wchar_t));
    if (!out) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    if (len > 0) memcpy(out, s, len * sizeof(wchar_t));
    out[len] = 0;
    return out;
}

static wchar_t *ed_os_win_parent_of(const wchar_t *p) {
    size_t len = wcslen(p);
    while (len > 1 && (p[len - 1] == L'\\' || p[len - 1] == L'/')) {
        if (len == 3 && p[1] == L':') break;
        len--;
    }
    size_t cut = len;
    while (cut > 0 && p[cut - 1] != L'\\' && p[cut - 1] != L'/') cut--;
    if (cut == 0) {
        wchar_t *dot = (wchar_t *)malloc(2 * sizeof(wchar_t));
        if (!dot) {
            ed_os_fail(ENOMEM);
            return NULL;
        }
        dot[0] = L'.';
        dot[1] = 0;
        return dot;
    }
    size_t sepidx = cut - 1;
    if (sepidx == 0) {
        wchar_t *root = (wchar_t *)malloc(2 * sizeof(wchar_t));
        if (!root) {
            ed_os_fail(ENOMEM);
            return NULL;
        }
        root[0] = L'\\';
        root[1] = 0;
        return root;
    }
    if (sepidx == 2 && p[1] == L':') {
        wchar_t *root = (wchar_t *)malloc(4 * sizeof(wchar_t));
        if (!root) {
            ed_os_fail(ENOMEM);
            return NULL;
        }
        root[0] = p[0];
        root[1] = L':';
        root[2] = L'\\';
        root[3] = 0;
        return root;
    }
    if (sepidx == 6 && p[0] == L'\\' && p[1] == L'\\' && p[2] == L'?' &&
        p[3] == L'\\' && p[5] == L':') {
        wchar_t *root = (wchar_t *)malloc(8 * sizeof(wchar_t));
        if (!root) {
            ed_os_fail(ENOMEM);
            return NULL;
        }
        memcpy(root, p, 6 * sizeof(wchar_t));
        root[6] = L'\\';
        root[7] = 0;
        return root;
    }
    wchar_t *parent = ed_os_win_strdup_len(p, sepidx);
    if (!parent) return NULL;
    size_t pl = sepidx;
    while (pl > 1 && (parent[pl - 1] == L'\\' || parent[pl - 1] == L'/')) {
        if (pl == 3 && parent[1] == L':') break;
        pl--;
    }
    parent[pl] = 0;
    return parent;
}

static wchar_t *ed_os_win_join(const wchar_t *a, const wchar_t *b) {
    size_t al = wcslen(a);
    size_t bl = wcslen(b);
    int need_sep = al > 0 && a[al - 1] != L'\\' && a[al - 1] != L'/';
    if (al > SIZE_MAX - bl - 2) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    size_t total = al + (size_t)(need_sep ? 1 : 0) + bl;
    if (total > (SIZE_MAX / sizeof(wchar_t)) - 1) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    wchar_t *out = (wchar_t *)malloc((total + 1) * sizeof(wchar_t));
    if (!out) {
        ed_os_fail(ENOMEM);
        return NULL;
    }
    if (al > 0) memcpy(out, a, al * sizeof(wchar_t));
    size_t at = al;
    if (need_sep) out[at++] = L'\\';
    if (bl > 0) memcpy(out + at, b, bl * sizeof(wchar_t));
    out[at + bl] = 0;
    return out;
}

static int32_t ed_os_win_mkdir_all_w(wchar_t *w) {
    DWORD attrs = GetFileAttributesW(w);
    if (attrs != INVALID_FILE_ATTRIBUTES) {
        if (attrs & FILE_ATTRIBUTE_DIRECTORY) return 0;
        return ed_os_fail_msg(EEXIST, "path exists and is not a directory");
    }
    if (CreateDirectoryW(w, NULL)) return 0;
    DWORD e = GetLastError();
    if (e == ERROR_ALREADY_EXISTS) {
        attrs = GetFileAttributesW(w);
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) return 0;
        return ed_os_fail_msg(EEXIST, "path exists and is not a directory");
    }
    if (e != ERROR_PATH_NOT_FOUND) return ed_os_fail((int)e);
    size_t len = wcslen(w);
    while (len > 1 && (w[len - 1] == L'\\' || w[len - 1] == L'/')) w[--len] = 0;
    size_t cut = len;
    while (cut > 0 && w[cut - 1] != L'\\' && w[cut - 1] != L'/') cut--;
    if (cut == 0) return ed_os_fail((int)e);
    size_t plen = cut - 1;
    while (plen > 1 && (w[plen - 1] == L'\\' || w[plen - 1] == L'/')) plen--;
    if (plen == 0 || (plen == 2 && w[1] == L':') ||
        (plen == 6 && w[0] == L'\\' && w[1] == L'\\' && w[2] == L'?' &&
         w[3] == L'\\' && w[5] == L':')) {
        return ed_os_fail((int)e);
    }
    wchar_t saved = w[plen];
    w[plen] = 0;
    int32_t rc = ed_os_win_mkdir_all_w(w);
    w[plen] = saved;
    if (rc != 0) return rc;
    if (!CreateDirectoryW(w, NULL)) {
        DWORD e2 = GetLastError();
        if (e2 == ERROR_ALREADY_EXISTS) {
            attrs = GetFileAttributesW(w);
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) return 0;
            return ed_os_fail_msg(EEXIST, "path exists and is not a directory");
        }
        return ed_os_fail((int)e2);
    }
    return 0;
}

static int32_t ed_os_win_ensure_parent_w(const wchar_t *path) {
    wchar_t *parent = ed_os_win_parent_of(path);
    if (!parent) return -1;
    int32_t rc = ed_os_win_mkdir_all_w(parent);
    free(parent);
    return rc;
}

static void ed_os_win_norm(const wchar_t *s, const wchar_t **start, size_t *len) {
    const wchar_t *p = s;
    size_t n = wcslen(p);
    if (n >= 4 && p[0] == L'\\' && p[1] == L'\\' && p[2] == L'?' && p[3] == L'\\') {
        p += 4;
        n -= 4;
    }
    while (n > 0 && (p[n - 1] == L'\\' || p[n - 1] == L'/')) n--;
    *start = p;
    *len = n;
}

static wchar_t ed_os_win_norm_char(wchar_t ch) {
    if (ch == L'/') return L'\\';
    if (ch >= L'A' && ch <= L'Z') return (wchar_t)(ch + 32);
    return ch;
}

static int ed_os_win_path_eq(const wchar_t *a, const wchar_t *b) {
    const wchar_t *pa = NULL;
    const wchar_t *pb = NULL;
    size_t na = 0;
    size_t nb = 0;
    ed_os_win_norm(a, &pa, &na);
    ed_os_win_norm(b, &pb, &nb);
    if (na != nb) return 0;
    for (size_t i = 0; i < na; i++) {
        if (ed_os_win_norm_char(pa[i]) != ed_os_win_norm_char(pb[i])) return 0;
    }
    return 1;
}

static int32_t ed_os_win_final_path(HANDLE h, wchar_t **out) {
    DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (need == 0) return ed_os_fail((int)GetLastError());
    size_t cap = (size_t)need + 1;
    if (cap < 256) cap = 256;
    for (;;) {
        if (cap > 0x7fffffffULL) return ed_os_fail_msg(ENAMETOOLONG, "path too long");
        wchar_t *buf = (wchar_t *)malloc(cap * sizeof(wchar_t));
        if (!buf) return ed_os_fail(ENOMEM);
        DWORD got = GetFinalPathNameByHandleW(h, buf, (DWORD)cap, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        if (got == 0) {
            DWORD e = GetLastError();
            free(buf);
            return ed_os_fail((int)e);
        }
        if ((size_t)got < cap) {
            buf[got] = 0;
            *out = buf;
            return 0;
        }
        free(buf);
        if ((size_t)got + 2 <= cap) cap = cap * 2;
        else cap = (size_t)got + 2;
    }
}

static int32_t ed_os_win_canonical_of_path(const wchar_t *path, wchar_t **out) {
    HANDLE h = CreateFileW(path, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)GetLastError());
    int32_t rc = ed_os_win_final_path(h, out);
    CloseHandle(h);
    return rc;
}

static int32_t ed_os_win_identity(HANDLE h, uint64_t *dev, uint64_t *ino, uint64_t *ino_hi) {
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) return ed_os_fail((int)GetLastError());
    *dev = (uint64_t)fi.dwVolumeSerialNumber;
    *ino = (uint64_t)fi.nFileIndexLow;
    *ino_hi = (uint64_t)fi.nFileIndexHigh;
    return 0;
}

static void ed_os_filetime_to_ns(const FILETIME *ft, int64_t *sec, uint32_t *nsec) {
    uint64_t ticks = ((uint64_t)ft->dwHighDateTime << 32) | (uint64_t)ft->dwLowDateTime;
    if (ticks == 0) {
        *sec = 0;
        *nsec = 0;
        return;
    }
    uint64_t whole = ticks / 10000000ULL;
    uint64_t rem = ticks % 10000000ULL;
    *sec = (int64_t)whole - 11644473600LL;
    *nsec = (uint32_t)(rem * 100ULL);
}

static int32_t ed_os_win_stat_handle(HANDLE h, uint8_t *out) {
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) return ed_os_fail((int)GetLastError());
    uint64_t len = ((uint64_t)fi.nFileSizeHigh << 32) | (uint64_t)fi.nFileSizeLow;
    int64_t msec = 0;
    int64_t csec = 0;
    uint32_t mnsec = 0;
    uint32_t cnsec = 0;
    ed_os_filetime_to_ns(&fi.ftLastWriteTime, &msec, &mnsec);
    ed_os_filetime_to_ns(&fi.ftCreationTime, &csec, &cnsec);
    uint32_t attrs = fi.dwFileAttributes;
    int is_dir = (attrs & FILE_ATTRIBUTE_DIRECTORY) ? 1 : 0;
    int is_reparse = (attrs & FILE_ATTRIBUTE_REPARSE_POINT) ? 1 : 0;
    int is_file = (!is_dir && !is_reparse) ? 1 : 0;
    ed_os_pack_file_id(out,
                       (uint64_t)fi.dwVolumeSerialNumber,
                       (uint64_t)fi.nFileIndexLow,
                       (uint64_t)fi.nFileIndexHigh,
                       len, msec, mnsec, csec, cnsec,
                       is_file, is_dir, is_reparse);
    return 0;
}

static int32_t ed_os_win_open_at(HANDLE parent, const wchar_t *name, size_t namelen,
                                 int directory, HANDLE *out) {
    if (namelen == 0 || namelen > 32767u) {
        return ed_os_fail_msg(ENAMETOOLONG, "path component too long");
    }
    UNICODE_STRING us;
    memset(&us, 0, sizeof(us));
    us.Length = (USHORT)(namelen * 2u);
    us.MaximumLength = us.Length;
    us.Buffer = (PWSTR)name;
    OBJECT_ATTRIBUTES oa;
    memset(&oa, 0, sizeof(oa));
    oa.Length = (ULONG)sizeof(OBJECT_ATTRIBUTES);
    oa.RootDirectory = parent;
    oa.ObjectName = &us;
    oa.Attributes = (ULONG)(OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE);
    IO_STATUS_BLOCK iosb;
    memset(&iosb, 0, sizeof(iosb));
    HANDLE h = NULL;
    ULONG opts = (directory ? FILE_DIRECTORY_FILE : FILE_NON_DIRECTORY_FILE) |
                 FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT;
    NTSTATUS status = NtOpenFile(&h, FILE_GENERIC_READ, &oa, &iosb,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, opts);
    if (status < 0 || !h) {
        DWORD err = (DWORD)RtlNtStatusToDosError(status);
        if (h) CloseHandle(h);
        return ed_os_fail((int)err);
    }
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) {
        DWORD e = GetLastError();
        CloseHandle(h);
        return ed_os_fail((int)e);
    }
    if (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
        CloseHandle(h);
        return ed_os_fail_msg(ELOOP, "project reparse point");
    }
    *out = h;
    return 0;
}

static int32_t ed_os_random_fill(uint8_t *out, size_t len) {
    if (len == 0) return 0;
    if (!out) return ed_os_fail_msg(EINVAL, "invalid random buffer");
    size_t off = 0;
    while (off < len) {
        size_t remain = len - off;
        ULONG chunk = remain > 0x7fffffffULL ? 0x7fffffffu : (ULONG)remain;
        NTSTATUS st = BCryptGenRandom(NULL, out + off, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        if (st < 0) {
            return ed_os_fail((int)RtlNtStatusToDosError(st));
        }
        off += (size_t)chunk;
    }
    return 0;
}

static int32_t ed_os_win_temp_create(const wchar_t *parent, size_t parent_len,
                                     wchar_t **out_path, HANDLE *out_h) {
    for (;;) {
        uint64_t r = 0;
        if (ed_os_random_fill((uint8_t *)&r, sizeof(r)) != 0) return -1;
        char name[96];
        int w = snprintf(name, sizeof(name), ".ba-ed-tmp-%d-%016llx",
                         (int)_getpid(), (unsigned long long)r);
        if (w < 0 || (size_t)w >= sizeof(name)) {
            return ed_os_fail_msg(EOVERFLOW, "temporary name too long");
        }
        int need_sep = parent_len > 0 && parent[parent_len - 1] != L'\\' && parent[parent_len - 1] != L'/';
        if (parent_len > SIZE_MAX - (size_t)w - 2) return ed_os_fail(ENOMEM);
        size_t total = parent_len + (size_t)(need_sep ? 1 : 0) + (size_t)w;
        wchar_t *full = (wchar_t *)malloc((total + 1) * sizeof(wchar_t));
        if (!full) return ed_os_fail(ENOMEM);
        if (parent_len > 0) memcpy(full, parent, parent_len * sizeof(wchar_t));
        size_t at = parent_len;
        if (need_sep) full[at++] = L'\\';
        for (int i = 0; i < w; i++) full[at + (size_t)i] = (wchar_t)(unsigned char)name[i];
        full[total] = 0;
        HANDLE h = CreateFileW(full, GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        DWORD e = GetLastError();
        if (h != INVALID_HANDLE_VALUE) {
            *out_path = full;
            *out_h = h;
            return 0;
        }
        free(full);
        if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) continue;
        return ed_os_fail((int)e);
    }
}

static int32_t ed_os_write_all_handle(HANDLE h, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        size_t remain = len - off;
        DWORD chunk = remain > 0x7fffffffULL ? 0x7fffffffu : (DWORD)remain;
        DWORD wrote = 0;
        if (!WriteFile(h, data + off, chunk, &wrote, NULL)) {
            return ed_os_fail((int)GetLastError());
        }
        if (wrote == 0) return ed_os_fail_msg(EIO, "short write");
        off += (size_t)wrote;
    }
    return 0;
}

static int32_t ed_os_rename_noreplace_wide(const wchar_t *src, const wchar_t *dst) {
    if (MoveFileExW(src, dst, 0)) return 1;
    DWORD e = GetLastError();
    if (e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS) return 0;
    return ed_os_fail((int)e);
}

static int32_t ed_os_win_mark_delete(HANDLE h) {
    FILE_DISPOSITION_INFO di;
    memset(&di, 0, sizeof(di));
    di.DeleteFile = TRUE;
    if (SetFileInformationByHandle(h, FileDispositionInfo, &di, sizeof(di))) return 0;
    DWORD e = GetLastError();
    if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
    return ed_os_fail((int)e);
}

static int32_t ed_os_win_open_child(HANDLE parent, const wchar_t *name, size_t namelen, HANDLE *out) {
    if (namelen == 0 || namelen > 32767u) {
        return ed_os_fail_msg(ENAMETOOLONG, "path component too long");
    }
    UNICODE_STRING us;
    memset(&us, 0, sizeof(us));
    us.Length = (USHORT)(namelen * 2u);
    us.MaximumLength = us.Length;
    us.Buffer = (PWSTR)name;
    OBJECT_ATTRIBUTES oa;
    memset(&oa, 0, sizeof(oa));
    oa.Length = (ULONG)sizeof(OBJECT_ATTRIBUTES);
    oa.RootDirectory = parent;
    oa.ObjectName = &us;
    oa.Attributes = (ULONG)(OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE);
    IO_STATUS_BLOCK iosb;
    memset(&iosb, 0, sizeof(iosb));
    HANDLE h = NULL;
    ULONG opts = FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT;
    ACCESS_MASK access = DELETE | SYNCHRONIZE | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY;
    NTSTATUS status = NtOpenFile(&h, access, &oa, &iosb,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, opts);
    if (status < 0 || !h) {
        DWORD err = (DWORD)RtlNtStatusToDosError(status);
        if (h) CloseHandle(h);
        return ed_os_fail((int)err);
    }
    *out = h;
    return 0;
}

static int32_t ed_os_win_remove_handle(HANDLE h) {
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) return ed_os_fail((int)GetLastError());
    DWORD attrs = fi.dwFileAttributes;
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) || !(attrs & FILE_ATTRIBUTE_DIRECTORY)) {
        return ed_os_win_mark_delete(h);
    }
    size_t cap = 4096;
    uint8_t *buf = NULL;
    int32_t rc = 0;
    for (;;) {
        if (!buf) {
            buf = (uint8_t *)malloc(cap);
            if (!buf) return ed_os_fail(ENOMEM);
        }
        if (cap > (size_t)0xffffffffULL) {
            free(buf);
            return ed_os_fail(EOVERFLOW);
        }
        SetLastError(0);
        if (!GetFileInformationByHandleEx(h, FileFullDirectoryInfo, buf, (DWORD)cap)) {
            DWORD e = GetLastError();
            if (e == ERROR_NO_MORE_FILES) break;
            if (e == ERROR_MORE_DATA || e == ERROR_INSUFFICIENT_BUFFER) {
                if (cap > (size_t)0x7fffffff) {
                    free(buf);
                    return ed_os_fail(ENOMEM);
                }
                cap *= 2;
                free(buf);
                buf = NULL;
                continue;
            }
            free(buf);
            return ed_os_fail((int)e);
        }
        uint8_t *cur = buf;
        for (;;) {
            FILE_FULL_DIR_INFO *info = (FILE_FULL_DIR_INFO *)cur;
            size_t offset = (size_t)(cur - buf);
            size_t nbytes = (size_t)info->FileNameLength;
            if (offset > cap || nbytes > cap - offset || (nbytes & 1u) != 0) {
                rc = ed_os_fail_msg(EIO, "invalid directory entry");
                break;
            }
            if (nbytes >= 2) {
                size_t nchars = nbytes / 2;
                const wchar_t *name = info->FileName;
                int dot = (nchars == 1 && name[0] == L'.') ||
                          (nchars == 2 && name[0] == L'.' && name[1] == L'.');
                if (!dot) {
                    HANDLE child = NULL;
                    if (ed_os_win_open_child(h, name, nchars, &child) != 0) {
                        rc = -1;
                        break;
                    }
                    rc = ed_os_win_remove_handle(child);
                    CloseHandle(child);
                    if (rc != 0) break;
                }
            }
            if (info->NextEntryOffset == 0) break;
            if ((size_t)info->NextEntryOffset > cap - offset) {
                rc = ed_os_fail_msg(EIO, "invalid directory entry");
                break;
            }
            cur += info->NextEntryOffset;
        }
        if (rc != 0) break;
    }
    free(buf);
    if (rc != 0) return -1;
    return ed_os_win_mark_delete(h);
}

static int32_t ed_os_win_remove_tree(const wchar_t *path) {
    HANDLE h = CreateFileW(path, DELETE | SYNCHRONIZE | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
        return ed_os_fail((int)e);
    }
    int32_t rc = ed_os_win_remove_handle(h);
    CloseHandle(h);
    return rc;
}

static wchar_t *ed_os_win_getenv_w(const wchar_t *name) {
    DWORD cap = 256;
    for (;;) {
        wchar_t *buf = (wchar_t *)malloc((size_t)cap * sizeof(wchar_t));
        if (!buf) return NULL;
        SetLastError(0);
        DWORD n = GetEnvironmentVariableW(name, buf, cap);
        if (n == 0) {
            free(buf);
            return NULL;
        }
        if (n < cap) {
            buf[n] = 0;
            return buf;
        }
        free(buf);
        if (n > 0x7ffffffdu) return NULL;
        cap = n + 2u;
    }
}

#endif /* _WIN32 */

/* =========================================================================
 * Stat, canonicalize, directory sync
 * ========================================================================= */
int32_t ba_ed_os_stat(const uint8_t *path, size_t n, uint8_t *out, size_t out_len) {
    if (!out || out_len < 64) return ed_os_fail_msg(EINVAL, "invalid stat buffer");
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    int32_t rc = ed_os_win_stat_handle(h, out);
    CloseHandle(h);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    struct stat st;
    int rc = stat(s, &st);
    int e = errno;
    free(s);
    if (rc != 0) return ed_os_fail(e);
    ed_os_stat_to_pack(&st, out);
    return 0;
#endif
}

int32_t ba_ed_os_lstat(const uint8_t *path, size_t n, uint8_t *out, size_t out_len) {
    if (!out || out_len < 64) return ed_os_fail_msg(EINVAL, "invalid stat buffer");
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    int32_t rc = ed_os_win_stat_handle(h, out);
    CloseHandle(h);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    struct stat st;
    int rc = lstat(s, &st);
    int e = errno;
    free(s);
    if (rc != 0) return ed_os_fail(e);
    ed_os_stat_to_pack(&st, out);
    return 0;
#endif
}

int32_t ba_ed_os_canonicalize(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    wchar_t *canon = NULL;
    int32_t rc = ed_os_win_canonical_of_path(w, &canon);
    free(w);
    if (rc != 0) return -1;
    rc = ed_os_tls_set_wide(canon, wcslen(canon));
    free(canon);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    char *real = realpath(s, NULL);
    int e = errno;
    free(s);
    if (!real) return ed_os_fail(e);
    int32_t rc = ed_os_tls_set_str(real);
    free(real);
    return rc;
#endif
}

int32_t ba_ed_os_sync_dir(const uint8_t *path, size_t n) {
#ifdef _WIN32
    (void)path;
    (void)n;
    return 0;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int32_t rc = ed_os_sync_dir_posix(s);
    free(s);
    return rc;
#endif
}

/* =========================================================================
 * Atomic writes, no-clobber installs, links, renames, file I/O
 * ========================================================================= */
int32_t ba_ed_os_atomic_write(const uint8_t *path, size_t n,
                              const uint8_t *data, size_t dlen, int32_t fsync_file) {
    if (dlen > 0 && !data) return ed_os_fail_msg(EINVAL, "invalid data buffer");
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(path, n);
    if (!wp) return -1;
    wchar_t *parent = ed_os_win_parent_of(wp);
    if (!parent) {
        free(wp);
        return -1;
    }
    if (ed_os_win_mkdir_all_w(parent) != 0) {
        free(parent);
        free(wp);
        return -1;
    }
    wchar_t *tmp = NULL;
    HANDLE h = INVALID_HANDLE_VALUE;
    if (ed_os_win_temp_create(parent, wcslen(parent), &tmp, &h) != 0) {
        free(parent);
        free(wp);
        return -1;
    }
    int32_t rc = 0;
    if (rc == 0) rc = ed_os_write_all_handle(h, data, dlen);
    if (rc == 0 && fsync_file) {
        if (!FlushFileBuffers(h)) rc = ed_os_fail((int)GetLastError());
    }
    if (!CloseHandle(h) && rc == 0) rc = ed_os_fail((int)GetLastError());
    int installed = 0;
    if (rc == 0) {
        if (MoveFileExW(tmp, wp, MOVEFILE_REPLACE_EXISTING)) {
            installed = 1;
        } else {
            rc = ed_os_fail((int)GetLastError());
        }
    }
    if (!installed) (void)DeleteFileW(tmp);
    free(tmp);
    free(parent);
    free(wp);
    return installed ? 0 : -1;
#else
    char *sp = ed_os_dup_cstr(path, n);
    if (!sp) return -1;
    char *parent = ed_os_posix_parent_of(sp);
    if (!parent) {
        free(sp);
        return -1;
    }
    if (ed_os_mkdir_all_posix(parent) != 0) {
        free(parent);
        free(sp);
        return -1;
    }
    char *tmp = NULL;
    int fd = -1;
    if (ed_os_temp_create_posix(parent, &tmp, &fd) != 0) {
        free(parent);
        free(sp);
        return -1;
    }
    int32_t rc = 0;
    if (rc == 0) rc = ed_os_write_all_fd_posix(fd, data, dlen);
    if (rc == 0 && fsync_file) rc = ed_os_fsync_fd_posix(fd);
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    int installed = 0;
    if (rc == 0) {
        if (rename(tmp, sp) == 0) {
            installed = 1;
        } else {
            rc = ed_os_fail(errno);
        }
    }
    if (!installed) (void)unlink(tmp);
    free(tmp);
    int32_t s = installed ? ed_os_sync_dir_posix(parent) : rc;
    free(parent);
    free(sp);
    return installed ? s : -1;
#endif
}

int32_t ba_ed_os_persist_noclobber(const uint8_t *path, size_t n,
                                   const uint8_t *data, size_t dlen, int32_t fsync_file) {
    if (dlen > 0 && !data) return ed_os_fail_msg(EINVAL, "invalid data buffer");
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(path, n);
    if (!wp) return -1;
    wchar_t *parent = ed_os_win_parent_of(wp);
    if (!parent) {
        free(wp);
        return -1;
    }
    if (ed_os_win_mkdir_all_w(parent) != 0) {
        free(parent);
        free(wp);
        return -1;
    }
    wchar_t *tmp = NULL;
    HANDLE h = INVALID_HANDLE_VALUE;
    if (ed_os_win_temp_create(parent, wcslen(parent), &tmp, &h) != 0) {
        free(parent);
        free(wp);
        return -1;
    }
    int32_t rc = 0;
    if (rc == 0) rc = ed_os_write_all_handle(h, data, dlen);
    if (rc == 0 && fsync_file) {
        if (!FlushFileBuffers(h)) rc = ed_os_fail((int)GetLastError());
    }
    if (!CloseHandle(h) && rc == 0) rc = ed_os_fail((int)GetLastError());
    int32_t out = -1;
    if (rc == 0) {
        int32_t r = ed_os_rename_noreplace_wide(tmp, wp);
        if (r == 1) out = 1;
        else if (r == 0) out = 0;
        else out = -1;
    }
    if (out != 1) (void)DeleteFileW(tmp);
    if (rc != 0) out = -1;
    free(tmp);
    free(parent);
    free(wp);
    return out;
#else
    char *sp = ed_os_dup_cstr(path, n);
    if (!sp) return -1;
    char *parent = ed_os_posix_parent_of(sp);
    if (!parent) {
        free(sp);
        return -1;
    }
    if (ed_os_mkdir_all_posix(parent) != 0) {
        free(parent);
        free(sp);
        return -1;
    }
    char *tmp = NULL;
    int fd = -1;
    if (ed_os_temp_create_posix(parent, &tmp, &fd) != 0) {
        free(parent);
        free(sp);
        return -1;
    }
    int32_t rc = 0;
    if (rc == 0) rc = ed_os_write_all_fd_posix(fd, data, dlen);
    if (rc == 0 && fsync_file) rc = ed_os_fsync_fd_posix(fd);
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    int32_t out = -1;
    if (rc == 0) {
        int32_t r = ed_os_rename_noreplace_cstr(tmp, sp);
        if (r == 1) out = 1;
        else if (r == 0) out = 0;
        else out = -1;
    }
    if (out != 1) (void)unlink(tmp);
    if (rc != 0) out = -1;
    if (out == 1) {
        if (ed_os_sync_dir_posix(parent) != 0) out = -1;
    }
    free(tmp);
    free(parent);
    free(sp);
    return out;
#endif
}

int32_t ba_ed_os_hard_link(const uint8_t *src, size_t sn, const uint8_t *dst, size_t dn) {
#ifdef _WIN32
    wchar_t *ws = ed_os_utf8_to_wide(src, sn);
    if (!ws) return -1;
    wchar_t *wd = ed_os_utf8_to_wide(dst, dn);
    if (!wd) {
        free(ws);
        return -1;
    }
    BOOL ok = CreateHardLinkW(wd, ws, NULL);
    DWORD e = GetLastError();
    free(ws);
    free(wd);
    if (ok) return 1;
    if (e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS) return 0;
    return ed_os_fail((int)e);
#else
    char *ss = ed_os_dup_cstr(src, sn);
    if (!ss) return -1;
    char *sd = ed_os_dup_cstr(dst, dn);
    if (!sd) {
        free(ss);
        return -1;
    }
    int rc = link(ss, sd);
    int e = errno;
    free(ss);
    free(sd);
    if (rc == 0) return 1;
    if (e == EEXIST) return 0;
    return ed_os_fail(e);
#endif
}

int32_t ba_ed_os_rename_noreplace(const uint8_t *src, size_t sn, const uint8_t *dst, size_t dn) {
#ifdef _WIN32
    wchar_t *ws = ed_os_utf8_to_wide(src, sn);
    if (!ws) return -1;
    wchar_t *wd = ed_os_utf8_to_wide(dst, dn);
    if (!wd) {
        free(ws);
        return -1;
    }
    int32_t rc = ed_os_rename_noreplace_wide(ws, wd);
    free(ws);
    free(wd);
    return rc;
#else
    char *ss = ed_os_dup_cstr(src, sn);
    if (!ss) return -1;
    char *sd = ed_os_dup_cstr(dst, dn);
    if (!sd) {
        free(ss);
        return -1;
    }
    int32_t rc = ed_os_rename_noreplace_cstr(ss, sd);
    free(ss);
    free(sd);
    return rc;
#endif
}

int32_t ba_ed_os_rename_replace(const uint8_t *src, size_t sn, const uint8_t *dst, size_t dn) {
#ifdef _WIN32
    wchar_t *ws = ed_os_utf8_to_wide(src, sn);
    if (!ws) return -1;
    wchar_t *wd = ed_os_utf8_to_wide(dst, dn);
    if (!wd) {
        free(ws);
        return -1;
    }
    BOOL ok = MoveFileExW(ws, wd, MOVEFILE_REPLACE_EXISTING);
    DWORD e = GetLastError();
    free(ws);
    free(wd);
    if (!ok) return ed_os_fail((int)e);
    return 0;
#else
    char *ss = ed_os_dup_cstr(src, sn);
    if (!ss) return -1;
    char *sd = ed_os_dup_cstr(dst, dn);
    if (!sd) {
        free(ss);
        return -1;
    }
    int rc = rename(ss, sd);
    int e = errno;
    free(ss);
    free(sd);
    if (rc != 0) return ed_os_fail(e);
    return 0;
#endif
}

int32_t ba_ed_os_set_file_len(const uint8_t *path, size_t n, uint64_t len) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    if (len > 0x7fffffffffffffffULL) {
        CloseHandle(h);
        return ed_os_fail_msg(EOVERFLOW, "file length overflow");
    }
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)len;
    int32_t rc = 0;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) rc = ed_os_fail((int)GetLastError());
    if (rc == 0 && !SetEndOfFile(h)) rc = ed_os_fail((int)GetLastError());
    CloseHandle(h);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int fd = open(s, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    int e = errno;
    free(s);
    if (fd < 0) return ed_os_fail(e);
    if (len > (uint64_t)INT64_MAX) {
        (void)close(fd);
        return ed_os_fail_msg(EOVERFLOW, "file length overflow");
    }
    int32_t rc = 0;
    if (ftruncate(fd, (off_t)len) != 0) rc = ed_os_fail(errno);
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    return rc;
#endif
}

int32_t ba_ed_os_write_at(const uint8_t *path, size_t n, uint64_t offset,
                          const uint8_t *data, size_t dlen) {
    if (dlen > 0 && !data) return ed_os_fail_msg(EINVAL, "invalid data buffer");
    if (offset > (uint64_t)INT64_MAX || (uint64_t)dlen > (uint64_t)INT64_MAX - offset) {
        return ed_os_fail_msg(EOVERFLOW, "write offset overflow");
    }
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)offset;
    int32_t rc = 0;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) {
        rc = ed_os_fail((int)GetLastError());
    } else {
        rc = ed_os_write_all_handle(h, data, dlen);
    }
    CloseHandle(h);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int fd = open(s, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    int e = errno;
    free(s);
    if (fd < 0) return ed_os_fail(e);
    size_t off = 0;
    int32_t rc = 0;
    while (off < dlen) {
        ssize_t w = pwrite(fd, data + off, dlen - off, (off_t)(offset + (uint64_t)off));
        if (w < 0) {
            if (errno == EINTR) continue;
            rc = ed_os_fail(errno);
            break;
        }
        if (w == 0) {
            rc = ed_os_fail_msg(EIO, "short write");
            break;
        }
        off += (size_t)w;
    }
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    return rc;
#endif
}

int32_t ba_ed_os_fsync_file(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        h = CreateFileW(w, GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    }
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    int32_t rc = 0;
    if (!FlushFileBuffers(h)) {
        DWORD fe = GetLastError();
        if (fe != ERROR_INVALID_HANDLE && fe != ERROR_NOT_SUPPORTED) rc = ed_os_fail((int)fe);
    }
    CloseHandle(h);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int fd = open(s, O_RDWR | O_CLOEXEC);
    if (fd < 0) fd = open(s, O_RDONLY | O_CLOEXEC);
    int e = errno;
    free(s);
    if (fd < 0) return ed_os_fail(e);
    int32_t rc = 0;
    for (;;) {
        if (fsync(fd) == 0) break;
        int fe = errno;
        if (fe == EINTR) continue;
        if (fe == EINVAL || fe == ENOTSUP || fe == EOPNOTSUPP) break;
        rc = ed_os_fail(fe);
        break;
    }
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    return rc;
#endif
}

int32_t ba_ed_os_create_new(const uint8_t *path, size_t n,
                            const uint8_t *data, size_t dlen) {
    if (dlen > 0 && !data) return ed_os_fail_msg(EINVAL, "invalid data buffer");
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) return 0;
        return ed_os_fail((int)e);
    }
    int32_t rc = ed_os_write_all_handle(h, data, dlen);
    if (!CloseHandle(h) && rc == 0) rc = ed_os_fail((int)GetLastError());
    if (rc != 0) {
        wchar_t *w2 = ed_os_utf8_to_wide(path, n);
        if (w2) {
            (void)DeleteFileW(w2);
            free(w2);
        }
        return -1;
    }
    return 1;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int fd = open(s, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    int e = errno;
    if (fd < 0) {
        free(s);
        if (e == EEXIST) return 0;
        return ed_os_fail(e);
    }
    int32_t rc = ed_os_write_all_fd_posix(fd, data, dlen);
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    if (rc != 0) {
        (void)unlink(s);
        free(s);
        return -1;
    }
    free(s);
    return 1;
#endif
}

int32_t ba_ed_os_symlink(const uint8_t *target, size_t tn, const uint8_t *link_path, size_t ln) {
#ifdef _WIN32
    wchar_t *wt = ed_os_utf8_to_wide(target, tn);
    if (!wt) return -1;
    wchar_t *wl = ed_os_utf8_to_wide(link_path, ln);
    if (!wl) {
        free(wt);
        return -1;
    }
    DWORD attrs = GetFileAttributesW(wt);
    DWORD flags = (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY))
                      ? SYMBOLIC_LINK_FLAG_DIRECTORY
                      : 0u;
    BOOL ok = CreateSymbolicLinkW(wl, wt, flags | SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE);
    DWORD e = GetLastError();
    if (!ok && e == ERROR_INVALID_PARAMETER) {
        ok = CreateSymbolicLinkW(wl, wt, flags);
        e = GetLastError();
    }
    free(wt);
    free(wl);
    if (!ok) return ed_os_fail((int)e);
    return 0;
#else
    char *st = ed_os_dup_cstr(target, tn);
    if (!st) return -1;
    char *sl = ed_os_dup_cstr(link_path, ln);
    if (!sl) {
        free(st);
        return -1;
    }
    int rc = symlink(st, sl);
    int e = errno;
    free(st);
    free(sl);
    if (rc != 0) return ed_os_fail(e);
    return 0;
#endif
}

/* =========================================================================
 * Scoped handle-anchored read
 * ========================================================================= */
int32_t ba_ed_os_is_reparse_or_symlink(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    DWORD attrs = GetFileAttributesW(w);
    DWORD e = GetLastError();
    free(w);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
        return ed_os_fail((int)e);
    }
    return (attrs & FILE_ATTRIBUTE_REPARSE_POINT) ? 1 : 0;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    struct stat st;
    int rc = lstat(s, &st);
    int e = errno;
    free(s);
    if (rc != 0) {
        if (e == ENOENT || e == ENOTDIR) return 0;
        return ed_os_fail(e);
    }
    return S_ISLNK(st.st_mode) ? 1 : 0;
#endif
}

/* =========================================================================
 * Locks
 * ========================================================================= */
static uint64_t ed_os_token_make(uint32_t gen, size_t idx) {
    return ((uint64_t)gen << 32) | (uint64_t)(idx + 1u);
}

static int ed_os_token_parse(uint64_t tok, uint32_t *gen, size_t *idx) {
    if (tok == 0u) return 0;
    uint32_t g = (uint32_t)(tok >> 32);
    uint64_t low = tok & 0xffffffffu;
    if (g == 0u || low == 0u) return 0;
    uint64_t i = low - 1u;
    if (i > (uint64_t)SIZE_MAX) return 0;
    *gen = g;
    *idx = (size_t)i;
    return 1;
}

typedef struct ed_os_lock_slot {
    uint32_t gen;
    uint32_t refcount;
    uint32_t users;
    uint8_t state;
    uint8_t registered;
#ifdef _WIN32
    HANDLE h;
#else
    int fd;
#endif
    uint64_t dev;
    uint64_t ino;
    uint64_t ino_hi;
} ed_os_lock_slot;

static ed_os_mutex g_lock_mtx = ED_OS_MUTEX_INIT;
static ed_os_lock_slot *g_lock_slots = NULL;
static size_t g_lock_cap = 0;

static ed_os_lock_slot *ed_os_lock_lookup_locked(uint64_t handle) {
    uint32_t gen = 0;
    size_t idx = 0;
    if (!ed_os_token_parse(handle, &gen, &idx)) return NULL;
    if (idx >= g_lock_cap) return NULL;
    ed_os_lock_slot *s = &g_lock_slots[idx];
    if (s->state != 1 || s->gen != gen) return NULL;
    return s;
}

static int32_t ed_os_lock_slot_add(uintptr_t raw, int registered, uint64_t dev,
                                   uint64_t ino, uint64_t ino_hi, uint64_t *out_handle) {
    ed_os_mutex_lock(&g_lock_mtx);
    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < g_lock_cap; i++) {
        if (g_lock_slots[i].state == 0 && g_lock_slots[i].gen < UINT32_MAX) {
            idx = i;
            break;
        }
    }
    if (idx == SIZE_MAX) {
        size_t old_cap = g_lock_cap;
        size_t new_cap = old_cap ? old_cap * 2 : 8;
        if (new_cap < old_cap || new_cap > SIZE_MAX / sizeof(ed_os_lock_slot)) {
            ed_os_mutex_unlock(&g_lock_mtx);
            return ed_os_fail(ENOMEM);
        }
        ed_os_lock_slot *grown = (ed_os_lock_slot *)realloc(g_lock_slots, new_cap * sizeof(ed_os_lock_slot));
        if (!grown) {
            ed_os_mutex_unlock(&g_lock_mtx);
            return ed_os_fail(ENOMEM);
        }
        memset(grown + old_cap, 0, (new_cap - old_cap) * sizeof(ed_os_lock_slot));
        g_lock_slots = grown;
        g_lock_cap = new_cap;
        idx = old_cap;
    }
    ed_os_lock_slot *s = &g_lock_slots[idx];
    uint32_t gen = s->gen + 1u;
    memset(s, 0, sizeof(*s));
    s->gen = gen;
    s->refcount = 1u;
    s->users = 0u;
    s->state = 1;
    s->registered = registered ? 1 : 0;
#ifdef _WIN32
    s->h = (HANDLE)raw;
#else
    s->fd = (int)raw;
#endif
    s->dev = dev;
    s->ino = ino;
    s->ino_hi = ino_hi;
    uint64_t tok = ed_os_token_make(gen, idx);
    ed_os_mutex_unlock(&g_lock_mtx);
    *out_handle = tok;
    return 0;
}

static void ed_os_lock_unlock_native(int fd, uintptr_t raw) {
#ifdef _WIN32
    (void)fd;
    HANDLE h = (HANDLE)raw;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    (void)UnlockFileEx(h, 0, 1, 0, &ov);
#else
    (void)raw;
    if (fd >= 0) (void)flock(fd, LOCK_UN);
#endif
}

static void ed_os_lock_close_native(int fd, uintptr_t raw, int registered) {
#ifdef _WIN32
    (void)fd;
    (void)registered;
    if (raw != 0u) CloseHandle((HANDLE)raw);
#else
    (void)raw;
    if (fd >= 0) {
        if (registered) ed_os_fork_forget(fd);
        (void)close(fd);
    }
#endif
}

static void ed_os_lock_detach_locked(ed_os_lock_slot *s, int *out_fd, uintptr_t *out_raw, int *out_reg) {
    *out_fd = -1;
    *out_raw = 0u;
    *out_reg = s->registered;
    s->registered = 0;
#ifdef _WIN32
    if (s->h) {
        *out_raw = (uintptr_t)s->h;
        s->h = NULL;
    }
#else
    if (s->fd >= 0) {
        *out_fd = s->fd;
        s->fd = -1;
    }
#endif
    s->state = 0;
}

int32_t ba_ed_os_lock_acquire(const uint8_t *path, size_t n, int32_t mode,
                              int32_t close_on_fork, uint64_t *out_handle,
                              uint64_t *out_dev, uint64_t *out_ino, uint64_t *out_ino_hi) {
    if (!out_handle || !out_dev || !out_ino || !out_ino_hi) {
        return ed_os_fail_msg(EINVAL, "invalid lock output");
    }
    *out_handle = 0u;
    *out_dev = 0u;
    *out_ino = 0u;
    *out_ino_hi = 0u;
    if (mode < 0 || mode > 3) return ed_os_fail_msg(EINVAL, "invalid lock mode");
    int exclusive = (mode == 0 || mode == 1) ? 1 : 0;
    int try_lock = (mode == 1 || mode == 3) ? 1 : 0;
#ifdef _WIN32
    (void)close_on_fork;
    wchar_t *wp = ed_os_utf8_to_wide(path, n);
    if (!wp) return -1;
    if (ed_os_win_ensure_parent_w(wp) != 0) {
        free(wp);
        return -1;
    }
    HANDLE h = CreateFileW(wp, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD e = GetLastError();
    free(wp);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    DWORD flags = 0;
    if (exclusive) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (try_lock) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    if (!LockFileEx(h, flags, 0, 1, 0, &ov)) {
        DWORD le = GetLastError();
        CloseHandle(h);
        if (try_lock && le == ERROR_LOCK_VIOLATION) return 1;
        return ed_os_fail((int)le);
    }
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t ino_hi = 0;
    if (ed_os_win_identity(h, &dev, &ino, &ino_hi) != 0) {
        (void)UnlockFileEx(h, 0, 1, 0, &ov);
        CloseHandle(h);
        return -1;
    }
    {
        uint64_t handle = 0u;
        if (ed_os_lock_slot_add((uintptr_t)h, 0, dev, ino, ino_hi, &handle) != 0) {
            (void)UnlockFileEx(h, 0, 1, 0, &ov);
            CloseHandle(h);
            return -1;
        }
        *out_handle = handle;
        *out_dev = dev;
        *out_ino = ino;
        *out_ino_hi = ino_hi;
    }
    return 0;
#else
    char *sp = ed_os_dup_cstr(path, n);
    if (!sp) return -1;
    {
        char *parent = ed_os_posix_parent_of(sp);
        if (!parent) {
            free(sp);
            return -1;
        }
        if (ed_os_mkdir_all_posix(parent) != 0) {
            free(parent);
            free(sp);
            return -1;
        }
        free(parent);
    }
    int fd = open(sp, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    int e = errno;
    free(sp);
    if (fd < 0) return ed_os_fail(e);
    int op = (exclusive ? LOCK_EX : LOCK_SH) | (try_lock ? LOCK_NB : 0);
    for (;;) {
        if (flock(fd, op) == 0) break;
        int fe = errno;
        if (fe == EINTR && !try_lock) continue;
        if (try_lock && (fe == EWOULDBLOCK || fe == EAGAIN)) {
            (void)close(fd);
            return 1;
        }
        if (fe == EINTR) continue;
        (void)close(fd);
        return ed_os_fail(fe);
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int fe = errno;
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
        return ed_os_fail(fe);
    }
    int registered = 0;
    if (close_on_fork) {
        if (ed_os_fork_register(fd) != 0) {
            (void)flock(fd, LOCK_UN);
            (void)close(fd);
            return ed_os_fail(ENOMEM);
        }
        registered = 1;
    }
    {
        uint64_t handle = 0u;
        if (ed_os_lock_slot_add((uintptr_t)(intptr_t)fd, registered,
                                (uint64_t)st.st_dev, (uint64_t)st.st_ino, 0u, &handle) != 0) {
            if (registered) ed_os_fork_forget(fd);
            (void)flock(fd, LOCK_UN);
            (void)close(fd);
            return -1;
        }
        *out_handle = handle;
        *out_dev = (uint64_t)st.st_dev;
        *out_ino = (uint64_t)st.st_ino;
        *out_ino_hi = 0u;
    }
    return 0;
#endif
}

int32_t ba_ed_os_lock_retain(uint64_t handle) {
    if (handle == 0u) return ed_os_fail_msg(EBADF, "invalid lock handle");
    ed_os_mutex_lock(&g_lock_mtx);
    ed_os_lock_slot *s = ed_os_lock_lookup_locked(handle);
    if (!s || s->refcount == UINT32_MAX) {
        ed_os_mutex_unlock(&g_lock_mtx);
        return ed_os_fail_msg(EBADF, "invalid lock handle");
    }
    s->refcount += 1u;
    ed_os_mutex_unlock(&g_lock_mtx);
    return 0;
}

int32_t ba_ed_os_lock_is_valid(uint64_t handle) {
    if (handle == 0u) return 0;
    ed_os_mutex_lock(&g_lock_mtx);
    ed_os_lock_slot *s = ed_os_lock_lookup_locked(handle);
    ed_os_mutex_unlock(&g_lock_mtx);
    return s ? 1 : 0;
}

int32_t ba_ed_os_lock_release(uint64_t handle) {
    if (handle == 0u) return 0;
    ed_os_mutex_lock(&g_lock_mtx);
    ed_os_lock_slot *s = ed_os_lock_lookup_locked(handle);
    if (!s) {
        ed_os_mutex_unlock(&g_lock_mtx);
        return 0;
    }
    if (s->refcount == 0u) {
        ed_os_mutex_unlock(&g_lock_mtx);
        return 0;
    }
    s->refcount -= 1u;
    if (s->refcount > 0u) {
        ed_os_mutex_unlock(&g_lock_mtx);
        return 0;
    }
    if (s->users > 0u) {
        /* Defer unlock and close until the last in-flight inspector finishes so
         * the fd/HANDLE cannot be closed and reused before unlock runs. */
        s->state = 2;
        ed_os_mutex_unlock(&g_lock_mtx);
        return 1;
    }
    int fd = -1;
    uintptr_t raw = 0u;
    int reg = 0;
    ed_os_lock_detach_locked(s, &fd, &raw, &reg);
    ed_os_mutex_unlock(&g_lock_mtx);
    ed_os_lock_unlock_native(fd, raw);
    ed_os_lock_close_native(fd, raw, reg);
    return 1;
}

int32_t ba_ed_os_lock_file_id(uint64_t handle, uint8_t *out, size_t out_len) {
    if (!out || out_len < 64) return ed_os_fail_msg(EINVAL, "invalid stat buffer");
    if (handle == 0u) return ed_os_fail_msg(EBADF, "invalid lock handle");
    ed_os_mutex_lock(&g_lock_mtx);
    ed_os_lock_slot *s = ed_os_lock_lookup_locked(handle);
    if (!s) {
        ed_os_mutex_unlock(&g_lock_mtx);
        return ed_os_fail_msg(EBADF, "invalid lock handle");
    }
    if (s->users == UINT32_MAX) {
        ed_os_mutex_unlock(&g_lock_mtx);
        return ed_os_fail_msg(EBUSY, "lock handle busy");
    }
    s->users += 1u;
#ifdef _WIN32
    uintptr_t raw = (uintptr_t)s->h;
    int fd = -1;
#else
    int fd = s->fd;
    uintptr_t raw = 0u;
#endif
    ed_os_mutex_unlock(&g_lock_mtx);
    int32_t rc = 0;
#ifdef _WIN32
    (void)fd;
    rc = ed_os_win_stat_handle((HANDLE)raw, out);
#else
    (void)raw;
    {
        struct stat st;
        if (fstat(fd, &st) != 0) rc = ed_os_fail(errno);
        else ed_os_stat_to_pack(&st, out);
    }
#endif
    ed_os_mutex_lock(&g_lock_mtx);
    {
        uint32_t gen = 0;
        size_t idx = 0;
        int do_close = 0;
        uintptr_t craw = 0u;
        int cfd = -1;
        int creg = 0;
        if (ed_os_token_parse(handle, &gen, &idx) && idx < g_lock_cap &&
            g_lock_slots[idx].gen == gen) {
            ed_os_lock_slot *f = &g_lock_slots[idx];
            if (f->users > 0u) f->users -= 1u;
            if (f->state == 2 && f->users == 0u) {
                ed_os_lock_detach_locked(f, &cfd, &craw, &creg);
                do_close = 1;
            }
        }
        ed_os_mutex_unlock(&g_lock_mtx);
        if (do_close) {
            ed_os_lock_unlock_native(cfd, craw);
            ed_os_lock_close_native(cfd, craw, creg);
        }
    }
    return rc;
}

int32_t ba_ed_os_try_lock_existing_exclusive(const uint8_t *path, size_t n,
                                             uint64_t *out_handle, uint64_t *out_dev,
                                             uint64_t *out_ino, uint64_t *out_ino_hi) {
    if (!out_handle || !out_dev || !out_ino || !out_ino_hi) {
        return ed_os_fail_msg(EINVAL, "invalid lock output");
    }
    *out_handle = 0u;
    *out_dev = 0u;
    *out_ino = 0u;
    *out_ino_hi = 0u;
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(path, n);
    if (!wp) return -1;
    HANDLE h = CreateFileW(wp, GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    DWORD e = GetLastError();
    free(wp);
    if (h == INVALID_HANDLE_VALUE) {
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
        return ed_os_fail((int)e);
    }
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) {
        DWORD fe = GetLastError();
        CloseHandle(h);
        return ed_os_fail((int)fe);
    }
    if ((fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
        (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        CloseHandle(h);
        return ed_os_fail_msg(EINVAL, "expected a regular file");
    }
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
        DWORD le = GetLastError();
        CloseHandle(h);
        if (le == ERROR_LOCK_VIOLATION) return 0;
        return ed_os_fail((int)le);
    }
    uint64_t dev = (uint64_t)fi.dwVolumeSerialNumber;
    uint64_t ino = (uint64_t)fi.nFileIndexLow;
    uint64_t hi = (uint64_t)fi.nFileIndexHigh;
    uint64_t handle = 0u;
    if (ed_os_lock_slot_add((uintptr_t)h, 0, dev, ino, hi, &handle) != 0) {
        (void)UnlockFileEx(h, 0, 1, 0, &ov);
        CloseHandle(h);
        return -1;
    }
    *out_handle = handle;
    *out_dev = dev;
    *out_ino = ino;
    *out_ino_hi = hi;
    return 1;
#else
    char *sp = ed_os_dup_cstr(path, n);
    if (!sp) return -1;
    int fd = open(sp, O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    int e = errno;
    free(sp);
    if (fd < 0) {
        if (e == ENOENT) return 0;
        return ed_os_fail(e);
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int fe = errno;
        (void)close(fd);
        return ed_os_fail(fe);
    }
    if (!S_ISREG(st.st_mode)) {
        (void)close(fd);
        return ed_os_fail_msg(EINVAL, "expected a regular file");
    }
    for (;;) {
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) break;
        int fe = errno;
        if (fe == EINTR) continue;
        if (fe == EWOULDBLOCK || fe == EAGAIN) {
            (void)close(fd);
            return 0;
        }
        (void)close(fd);
        return ed_os_fail(fe);
    }
    int registered = 0;
    if (ed_os_fork_register(fd) != 0) {
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
        return ed_os_fail(ENOMEM);
    }
    registered = 1;
    uint64_t handle = 0u;
    if (ed_os_lock_slot_add((uintptr_t)(intptr_t)fd, registered,
                            (uint64_t)st.st_dev, (uint64_t)st.st_ino, 0u, &handle) != 0) {
        ed_os_fork_forget(fd);
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
        return -1;
    }
    *out_handle = handle;
    *out_dev = (uint64_t)st.st_dev;
    *out_ino = (uint64_t)st.st_ino;
    *out_ino_hi = 0u;
    return 1;
#endif
}

int32_t ba_ed_os_lock_create_published(const uint8_t *path, size_t n,
                                       uint64_t *out_handle, uint64_t *out_dev,
                                       uint64_t *out_ino, uint64_t *out_ino_hi) {
    if (!out_handle || !out_dev || !out_ino || !out_ino_hi) {
        return ed_os_fail_msg(EINVAL, "invalid lock output");
    }
    *out_handle = 0u;
    *out_dev = 0u;
    *out_ino = 0u;
    *out_ino_hi = 0u;
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(path, n);
    if (!wp) return -1;
    wchar_t *parent = ed_os_win_parent_of(wp);
    if (!parent) {
        free(wp);
        return -1;
    }
    if (ed_os_win_mkdir_all_w(parent) != 0) {
        free(parent);
        free(wp);
        return -1;
    }
    wchar_t *tmp = NULL;
    HANDLE h = INVALID_HANDLE_VALUE;
    if (ed_os_win_temp_create(parent, wcslen(parent), &tmp, &h) != 0) {
        free(parent);
        free(wp);
        return -1;
    }
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov)) {
        DWORD le = GetLastError();
        CloseHandle(h);
        (void)DeleteFileW(tmp);
        free(tmp);
        free(parent);
        free(wp);
        return ed_os_fail((int)le);
    }
    if (!MoveFileExW(tmp, wp, MOVEFILE_REPLACE_EXISTING)) {
        DWORD me = GetLastError();
        (void)UnlockFileEx(h, 0, 1, 0, &ov);
        CloseHandle(h);
        (void)DeleteFileW(tmp);
        free(tmp);
        free(parent);
        free(wp);
        return ed_os_fail((int)me);
    }
    uint64_t dev = 0u;
    uint64_t ino = 0u;
    uint64_t hi = 0u;
    if (ed_os_win_identity(h, &dev, &ino, &hi) != 0) {
        (void)UnlockFileEx(h, 0, 1, 0, &ov);
        CloseHandle(h);
        (void)DeleteFileW(wp);
        free(tmp);
        free(parent);
        free(wp);
        return -1;
    }
    uint64_t handle = 0u;
    if (ed_os_lock_slot_add((uintptr_t)h, 0, dev, ino, hi, &handle) != 0) {
        (void)UnlockFileEx(h, 0, 1, 0, &ov);
        CloseHandle(h);
        (void)DeleteFileW(wp);
        free(tmp);
        free(parent);
        free(wp);
        return -1;
    }
    free(tmp);
    free(parent);
    free(wp);
    *out_handle = handle;
    *out_dev = dev;
    *out_ino = ino;
    *out_ino_hi = hi;
    return 0;
#else
    char *sp = ed_os_dup_cstr(path, n);
    if (!sp) return -1;
    char *parent = ed_os_posix_parent_of(sp);
    if (!parent) {
        free(sp);
        return -1;
    }
    if (ed_os_mkdir_all_posix(parent) != 0) {
        free(parent);
        free(sp);
        return -1;
    }
    char *tmp = NULL;
    int fd = -1;
    if (ed_os_temp_create_posix(parent, &tmp, &fd) != 0) {
        free(parent);
        free(sp);
        return -1;
    }
    for (;;) {
        if (flock(fd, LOCK_EX) == 0) break;
        int fe = errno;
        if (fe == EINTR) continue;
        (void)close(fd);
        (void)unlink(tmp);
        free(tmp);
        free(parent);
        free(sp);
        return ed_os_fail(fe);
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int fe = errno;
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
        (void)unlink(tmp);
        free(tmp);
        free(parent);
        free(sp);
        return ed_os_fail(fe);
    }
    if (ed_os_fork_register(fd) != 0) {
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
        (void)unlink(tmp);
        free(tmp);
        free(parent);
        free(sp);
        return ed_os_fail(ENOMEM);
    }
    uint64_t handle = 0u;
    if (ed_os_lock_slot_add((uintptr_t)(intptr_t)fd, 1,
                            (uint64_t)st.st_dev, (uint64_t)st.st_ino, 0u, &handle) != 0) {
        ed_os_fork_forget(fd);
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
        (void)unlink(tmp);
        free(tmp);
        free(parent);
        free(sp);
        return -1;
    }
    if (rename(tmp, sp) != 0) {
        int re = errno;
        (void)ba_ed_os_lock_release(handle);
        (void)unlink(tmp);
        free(tmp);
        free(parent);
        free(sp);
        return ed_os_fail(re);
    }
    free(tmp);
    free(parent);
    free(sp);
    *out_handle = handle;
    *out_dev = (uint64_t)st.st_dev;
    *out_ino = (uint64_t)st.st_ino;
    *out_ino_hi = 0u;
    return 0;
#endif
}

/* =========================================================================
 * Retained directory handles (generation-checked, refcounted)
 * ========================================================================= */
typedef struct ed_os_dir_slot {
    uint32_t gen;
    uint32_t refcount;
    uint8_t state;
#ifdef _WIN32
    HANDLE h;
    wchar_t *canon;
#else
    int fd;
    char *canon;
#endif
    uint64_t dev;
    uint64_t ino;
    uint64_t ino_hi;
} ed_os_dir_slot;

typedef struct ed_os_dir_ref {
    uint64_t handle;
    uint64_t dev;
    uint64_t ino;
    uint64_t ino_hi;
#ifdef _WIN32
    HANDLE h;
    const wchar_t *canon;
#else
    int fd;
    const char *canon;
#endif
} ed_os_dir_ref;

static ed_os_mutex g_dir_mtx = ED_OS_MUTEX_INIT;
static ed_os_dir_slot *g_dir_slots = NULL;
static size_t g_dir_cap = 0;

static int32_t ed_os_dir_slot_add(uintptr_t raw, void *canon, uint64_t dev,
                                  uint64_t ino, uint64_t ino_hi, uint64_t *out_handle) {
    ed_os_mutex_lock(&g_dir_mtx);
    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < g_dir_cap; i++) {
        if (g_dir_slots[i].state == 0 && g_dir_slots[i].gen < UINT32_MAX) {
            idx = i;
            break;
        }
    }
    if (idx == SIZE_MAX) {
        size_t old_cap = g_dir_cap;
        size_t new_cap = old_cap ? old_cap * 2 : 8;
        if (new_cap < old_cap || new_cap > SIZE_MAX / sizeof(ed_os_dir_slot)) {
            ed_os_mutex_unlock(&g_dir_mtx);
            return ed_os_fail(ENOMEM);
        }
        ed_os_dir_slot *grown = (ed_os_dir_slot *)realloc(g_dir_slots, new_cap * sizeof(ed_os_dir_slot));
        if (!grown) {
            ed_os_mutex_unlock(&g_dir_mtx);
            return ed_os_fail(ENOMEM);
        }
        memset(grown + old_cap, 0, (new_cap - old_cap) * sizeof(ed_os_dir_slot));
        g_dir_slots = grown;
        g_dir_cap = new_cap;
        idx = old_cap;
    }
    ed_os_dir_slot *s = &g_dir_slots[idx];
    uint32_t gen = s->gen + 1u;
    memset(s, 0, sizeof(*s));
    s->gen = gen;
    s->refcount = 1u;
    s->state = 1;
#ifdef _WIN32
    s->h = (HANDLE)raw;
    s->canon = (wchar_t *)canon;
#else
    s->fd = (int)raw;
    s->canon = (char *)canon;
#endif
    s->dev = dev;
    s->ino = ino;
    s->ino_hi = ino_hi;
    uint64_t tok = ed_os_token_make(gen, idx);
    ed_os_mutex_unlock(&g_dir_mtx);
    *out_handle = tok;
    return 0;
}

static ed_os_dir_slot *ed_os_dir_lookup_locked(uint64_t handle, size_t *out_idx) {
    uint32_t gen = 0;
    size_t idx = 0;
    if (!ed_os_token_parse(handle, &gen, &idx)) return NULL;
    if (idx >= g_dir_cap) return NULL;
    ed_os_dir_slot *s = &g_dir_slots[idx];
    if (s->state != 1 || s->gen != gen) return NULL;
    if (out_idx) *out_idx = idx;
    return s;
}

static int32_t ed_os_dir_ref_acquire(uint64_t handle, ed_os_dir_ref *out) {
    memset(out, 0, sizeof(*out));
    if (handle == 0u) return ed_os_fail_msg(EBADF, "invalid directory handle");
    ed_os_mutex_lock(&g_dir_mtx);
    ed_os_dir_slot *s = ed_os_dir_lookup_locked(handle, NULL);
    if (!s) {
        ed_os_mutex_unlock(&g_dir_mtx);
        return ed_os_fail_msg(EBADF, "invalid directory handle");
    }
    if (s->refcount == UINT32_MAX) {
        ed_os_mutex_unlock(&g_dir_mtx);
        return ed_os_fail_msg(EMFILE, "directory handle references exhausted");
    }
    s->refcount += 1u;
    out->handle = handle;
    out->dev = s->dev;
    out->ino = s->ino;
    out->ino_hi = s->ino_hi;
#ifdef _WIN32
    out->h = s->h;
    out->canon = s->canon;
#else
    out->fd = s->fd;
    out->canon = s->canon;
#endif
    ed_os_mutex_unlock(&g_dir_mtx);
    return 0;
}

static void ed_os_dir_dec(uint64_t handle) {
    if (handle == 0u) return;
    ed_os_mutex_lock(&g_dir_mtx);
    ed_os_dir_slot *s = ed_os_dir_lookup_locked(handle, NULL);
    if (!s || s->refcount == 0u) {
        ed_os_mutex_unlock(&g_dir_mtx);
        return;
    }
    s->refcount -= 1u;
    if (s->refcount > 0u) {
        ed_os_mutex_unlock(&g_dir_mtx);
        return;
    }
#ifdef _WIN32
    HANDLE h = s->h;
    wchar_t *canon = s->canon;
    s->h = NULL;
    s->canon = NULL;
#else
    int fd = s->fd;
    char *canon = s->canon;
    s->fd = -1;
    s->canon = NULL;
#endif
    s->state = 0;
    ed_os_mutex_unlock(&g_dir_mtx);
#ifdef _WIN32
    (void)h;
#endif
#ifdef _WIN32
    if (h) CloseHandle(h);
    free(canon);
#else
    if (fd >= 0) (void)close(fd);
    free(canon);
#endif
}

static void ed_os_dir_ref_release(ed_os_dir_ref *r) {
    if (!r || r->handle == 0u) return;
    uint64_t h = r->handle;
    r->handle = 0u;
    ed_os_dir_dec(h);
}

#ifdef _WIN32
static int ed_os_dir_ref_verify_win(const ed_os_dir_ref *r, const wchar_t *path) {
    HANDLE h = CreateFileW(path, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) return 0;
    BY_HANDLE_FILE_INFORMATION fi;
    BY_HANDLE_FILE_INFORMATION held;
    int ok = 0;
    if (GetFileInformationByHandle(h, &fi) && GetFileInformationByHandle(r->h, &held)) {
        uint64_t dev = (uint64_t)fi.dwVolumeSerialNumber;
        uint64_t ino = (uint64_t)fi.nFileIndexLow;
        uint64_t hi = (uint64_t)fi.nFileIndexHigh;
        int held_ok = (uint64_t)held.dwVolumeSerialNumber == r->dev &&
                      (uint64_t)held.nFileIndexLow == r->ino &&
                      (uint64_t)held.nFileIndexHigh == r->ino_hi;
        if (held_ok &&
            (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
            !(fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
            dev == r->dev && ino == r->ino && hi == r->ino_hi) {
            wchar_t *canon = NULL;
            if (ed_os_win_final_path(h, &canon) == 0) {
                ok = ed_os_win_path_eq(canon, r->canon);
                free(canon);
            }
        }
    }
    CloseHandle(h);
    return ok;
}
#else
static int ed_os_dir_ref_verify_posix(const ed_os_dir_ref *r, const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    if (S_ISLNK(st.st_mode)) return 0;
    struct stat held;
    if (fstat(r->fd, &held) != 0) return 0;
    if ((uint64_t)held.st_dev != r->dev || (uint64_t)held.st_ino != r->ino || r->ino_hi != 0u) {
        return 0;
    }
    if ((uint64_t)st.st_dev != r->dev || (uint64_t)st.st_ino != r->ino) return 0;
    char *canon = realpath(path, NULL);
    if (!canon) return 0;
    int ok = (strcmp(canon, r->canon) == 0);
    free(canon);
    return ok;
}
#endif

int32_t ba_ed_os_dir_open(const uint8_t *path, size_t n, uint64_t *out_handle,
                          uint8_t *out_id, size_t id_len) {
    if (!out_handle || !out_id || id_len < 64) {
        return ed_os_fail_msg(EINVAL, "invalid directory output");
    }
    *out_handle = 0u;
    memset(out_id, 0, 64);
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(path, n);
    if (!wp) return -1;
    HANDLE h = CreateFileW(wp, GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        free(wp);
        return ed_os_fail((int)e);
    }
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) {
        DWORD e = GetLastError();
        CloseHandle(h);
        free(wp);
        return ed_os_fail((int)e);
    }
    if (!(fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
        (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        CloseHandle(h);
        free(wp);
        return ed_os_fail_msg(EINVAL, "invalid project directory");
    }
    wchar_t *canon = NULL;
    if (ed_os_win_canonical_of_path(wp, &canon) != 0) {
        CloseHandle(h);
        free(wp);
        return -1;
    }
    uint8_t packed[64];
    if (ed_os_win_stat_handle(h, packed) != 0) {
        CloseHandle(h);
        free(canon);
        free(wp);
        return -1;
    }
    uint64_t dev = (uint64_t)fi.dwVolumeSerialNumber;
    uint64_t ino = (uint64_t)fi.nFileIndexLow;
    uint64_t hi = (uint64_t)fi.nFileIndexHigh;
    uint64_t handle = 0u;
    if (ed_os_dir_slot_add((uintptr_t)h, canon, dev, ino, hi, &handle) != 0) {
        CloseHandle(h);
        free(canon);
        free(wp);
        return -1;
    }
    free(wp);
    memcpy(out_id, packed, 64);
    *out_handle = handle;
    return 0;
#else
    char *sp = ed_os_dup_cstr(path, n);
    if (!sp) return -1;
    int fd = open(sp, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        int e = errno;
        free(sp);
        return ed_os_fail(e);
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        (void)close(fd);
        free(sp);
        return ed_os_fail(e);
    }
    if (!S_ISDIR(st.st_mode)) {
        (void)close(fd);
        free(sp);
        return ed_os_fail_msg(EINVAL, "invalid project directory");
    }
    char *canon = realpath(sp, NULL);
    if (!canon) {
        int e = errno;
        (void)close(fd);
        free(sp);
        return ed_os_fail(e);
    }
    uint8_t packed[64];
    ed_os_stat_to_pack(&st, packed);
    uint64_t handle = 0u;
    if (ed_os_dir_slot_add((uintptr_t)(intptr_t)fd, canon,
                           (uint64_t)st.st_dev, (uint64_t)st.st_ino, 0u, &handle) != 0) {
        (void)close(fd);
        free(canon);
        free(sp);
        return -1;
    }
    free(sp);
    memcpy(out_id, packed, 64);
    *out_handle = handle;
    return 0;
#endif
}

uint64_t ba_ed_os_dir_retain(uint64_t handle) {
    if (handle == 0u) return 0u;
    ed_os_mutex_lock(&g_dir_mtx);
    ed_os_dir_slot *s = ed_os_dir_lookup_locked(handle, NULL);
    if (!s || s->refcount == UINT32_MAX) {
        ed_os_mutex_unlock(&g_dir_mtx);
        return 0u;
    }
    s->refcount += 1u;
    ed_os_mutex_unlock(&g_dir_mtx);
    return handle;
}

void ba_ed_os_dir_close(uint64_t handle) {
    ed_os_dir_dec(handle);
}

int32_t ba_ed_os_dir_verify(uint64_t handle, const uint8_t *path, size_t n) {
    ed_os_dir_ref r;
    if (ed_os_dir_ref_acquire(handle, &r) != 0) return 0;
    int ok = 0;
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(path, n);
    if (wp) {
        ok = ed_os_dir_ref_verify_win(&r, wp);
        free(wp);
    }
#else
    char *sp = ed_os_dup_cstr(path, n);
    if (sp) {
        ok = ed_os_dir_ref_verify_posix(&r, sp);
        free(sp);
    }
#endif
    ed_os_dir_ref_release(&r);
    return ok ? 1 : 0;
}

/* =========================================================================
 * Scoped streaming file handles (generation-checked)
 * ========================================================================= */
typedef struct ed_os_scoped_slot {
    uint32_t gen;
    uint8_t state;
#ifdef _WIN32
    HANDLE h;
#else
    int fd;
#endif
    uint64_t dev;
    uint64_t ino;
    uint64_t ino_hi;
    uint64_t len;
    int64_t mtime_sec;
    uint32_t mtime_nsec;
    uint64_t max_bytes;
    uint64_t bytes_read;
} ed_os_scoped_slot;

static ed_os_mutex g_scoped_mtx = ED_OS_MUTEX_INIT;
static ed_os_scoped_slot *g_scoped_slots = NULL;
static size_t g_scoped_cap = 0;

static ed_os_scoped_slot *ed_os_scoped_lookup_locked(uint64_t handle) {
    uint32_t gen = 0;
    size_t idx = 0;
    if (!ed_os_token_parse(handle, &gen, &idx)) return NULL;
    if (idx >= g_scoped_cap) return NULL;
    ed_os_scoped_slot *s = &g_scoped_slots[idx];
    if (s->state != 1 || s->gen != gen) return NULL;
    return s;
}

static int32_t ed_os_scoped_slot_add(uintptr_t raw, uint64_t dev, uint64_t ino,
                                     uint64_t ino_hi, uint64_t len, int64_t mtime_sec,
                                     uint32_t mtime_nsec, uint64_t max_bytes,
                                     uint64_t *out_handle) {
    ed_os_mutex_lock(&g_scoped_mtx);
    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < g_scoped_cap; i++) {
        if (g_scoped_slots[i].state == 0 && g_scoped_slots[i].gen < UINT32_MAX) {
            idx = i;
            break;
        }
    }
    if (idx == SIZE_MAX) {
        size_t old_cap = g_scoped_cap;
        size_t new_cap = old_cap ? old_cap * 2 : 8;
        if (new_cap < old_cap || new_cap > SIZE_MAX / sizeof(ed_os_scoped_slot)) {
            ed_os_mutex_unlock(&g_scoped_mtx);
            return ed_os_fail(ENOMEM);
        }
        ed_os_scoped_slot *grown = (ed_os_scoped_slot *)realloc(g_scoped_slots, new_cap * sizeof(ed_os_scoped_slot));
        if (!grown) {
            ed_os_mutex_unlock(&g_scoped_mtx);
            return ed_os_fail(ENOMEM);
        }
        memset(grown + old_cap, 0, (new_cap - old_cap) * sizeof(ed_os_scoped_slot));
        g_scoped_slots = grown;
        g_scoped_cap = new_cap;
        idx = old_cap;
    }
    ed_os_scoped_slot *s = &g_scoped_slots[idx];
    uint32_t gen = s->gen + 1u;
    memset(s, 0, sizeof(*s));
    s->gen = gen;
    s->state = 1;
#ifdef _WIN32
    s->h = (HANDLE)raw;
#else
    s->fd = (int)raw;
#endif
    s->dev = dev;
    s->ino = ino;
    s->ino_hi = ino_hi;
    s->len = len;
    s->mtime_sec = mtime_sec;
    s->mtime_nsec = mtime_nsec;
    s->max_bytes = max_bytes;
    s->bytes_read = 0u;
    uint64_t tok = ed_os_token_make(gen, idx);
    ed_os_mutex_unlock(&g_scoped_mtx);
    *out_handle = tok;
    return 0;
}

#ifndef _WIN32
static int32_t ed_os_posix_open_rel(int root_fd, const ed_os_part *ps, size_t np, int *out_fd) {
    *out_fd = -1;
    if (np == 0) return ed_os_fail_msg(EINVAL, "expected a project-relative file");
    size_t max_part = 0;
    for (size_t i = 0; i < np; i++) {
        if (ps[i].n > max_part) max_part = ps[i].n;
    }
    if (max_part == SIZE_MAX) return ed_os_fail_msg(ENAMETOOLONG, "path component too long");
    char *comp = (char *)malloc(max_part + 1);
    if (!comp) return ed_os_fail(ENOMEM);
    int own = -1;
    int32_t rc = 0;
    for (size_t i = 0; i < np; i++) {
        memcpy(comp, ps[i].p, ps[i].n);
        comp[ps[i].n] = 0;
        int directory = (i + 1u < np) ? 1 : 0;
        int flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_NOCTTY;
        if (directory) flags |= O_DIRECTORY;
        int parent = (i == 0u) ? root_fd : own;
        int fd = openat(parent, comp, flags);
        if (fd < 0) {
            int e = errno;
            rc = ed_os_fail(e);
            break;
        }
        if (own >= 0) (void)close(own);
        own = fd;
    }
    free(comp);
    if (rc != 0) {
        if (own >= 0) (void)close(own);
        return -1;
    }
    *out_fd = own;
    return 0;
}
#endif

int32_t ba_ed_os_scoped_open(uint64_t dir_handle, const uint8_t *root, size_t root_n,
                             const uint8_t *parts, size_t parts_n, uint64_t max_bytes,
                             uint64_t *out_handle, uint8_t *out_id, size_t id_len) {
    if (!out_handle || !out_id || id_len < 64) {
        return ed_os_fail_msg(EINVAL, "invalid scoped output");
    }
    *out_handle = 0u;
    memset(out_id, 0, 64);
    ed_os_part *ps = NULL;
    size_t np = 0;
    if (ed_os_parse_parts(parts, parts_n, &ps, &np) != 0) return -1;
    ed_os_dir_ref dref;
    if (ed_os_dir_ref_acquire(dir_handle, &dref) != 0) {
        free(ps);
        return -1;
    }
    int32_t rc = -1;
#ifdef _WIN32
    wchar_t *root_w = ed_os_utf8_to_wide(root, root_n);
    wchar_t *comp = NULL;
    size_t max_part = 0;
    HANDLE own = INVALID_HANDLE_VALUE;
    HANDLE parent = dref.h;
    uint32_t out_mnsec = 0;
    uint64_t out_len = 0;
    uint64_t out_dev = 0;
    uint64_t out_ino = 0;
    uint64_t out_hi = 0;
    uint64_t handle = 0u;
    uint8_t packed[64];
    if (!root_w) goto done;
    if (!ed_os_dir_ref_verify_win(&dref, root_w)) {
        ed_os_fail_msg(EIO, "project directory moved");
        goto done;
    }
    for (size_t i = 0; i < np; i++) {
        if (ps[i].n > max_part) max_part = ps[i].n;
    }
    if (max_part > (SIZE_MAX / sizeof(wchar_t)) - 1) {
        ed_os_fail(ENOMEM);
        goto done;
    }
    comp = (wchar_t *)malloc((max_part + 1) * sizeof(wchar_t));
    if (!comp) {
        ed_os_fail(ENOMEM);
        goto done;
    }
    for (size_t i = 0; i < np; i++) {
        if (ps[i].n > (size_t)INT_MAX) {
            ed_os_fail_msg(ENAMETOOLONG, "path component too long");
            goto done;
        }
        int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                       (const char *)ps[i].p, (int)ps[i].n,
                                       comp, (int)max_part + 1);
        if (wlen <= 0) {
            ed_os_fail((int)GetLastError());
            goto done;
        }
        comp[wlen] = 0;
        int directory = (i + 1u < np) ? 1 : 0;
        HANDLE child = INVALID_HANDLE_VALUE;
        if (ed_os_win_open_at(parent, comp, (size_t)wlen, directory, &child) != 0) goto done;
        if (own != INVALID_HANDLE_VALUE) CloseHandle(own);
        own = child;
        parent = own;
    }
    {
        BY_HANDLE_FILE_INFORMATION before;
        if (!GetFileInformationByHandle(own, &before)) {
            DWORD e = GetLastError();
            ed_os_fail((int)e);
            goto done;
        }
        if ((before.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            (before.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            ed_os_fail_msg(EINVAL, "expected a regular project file");
            goto done;
        }
        out_len = ((uint64_t)before.nFileSizeHigh << 32) | (uint64_t)before.nFileSizeLow;
        if (out_len > max_bytes) {
            ed_os_fail_msg(EFBIG, "project file exceeds byte limit");
            goto done;
        }
        int64_t msec_i = 0;
        ed_os_filetime_to_ns(&before.ftLastWriteTime, &msec_i, &out_mnsec);
        if (msec_i < 0) msec_i = 0;
        out_dev = (uint64_t)before.dwVolumeSerialNumber;
        out_ino = (uint64_t)before.nFileIndexLow;
        out_hi = (uint64_t)before.nFileIndexHigh;
        if (ed_os_win_stat_handle(own, packed) != 0) goto done;
        if (ed_os_scoped_slot_add((uintptr_t)own, out_dev, out_ino, out_hi, out_len,
                                  msec_i, out_mnsec, max_bytes, &handle) != 0) {
            goto done;
        }
        own = INVALID_HANDLE_VALUE;
        memcpy(out_id, packed, 64);
        *out_handle = handle;
        rc = 0;
    }
done:
    if (own != INVALID_HANDLE_VALUE) CloseHandle(own);
    free(comp);
    free(root_w);
    ed_os_dir_ref_release(&dref);
    free(ps);
    return rc;
#else
    char *root_s = ed_os_dup_cstr(root, root_n);
    int fd = -1;
    struct stat st;
    uint64_t handle = 0u;
    uint8_t packed[64];
    if (!root_s) goto done;
    if (!ed_os_dir_ref_verify_posix(&dref, root_s)) {
        ed_os_fail_msg(EIO, "project directory moved");
        goto done;
    }
    if (ed_os_posix_open_rel(dref.fd, ps, np, &fd) != 0) goto done;
    if (fstat(fd, &st) != 0) {
        ed_os_fail(errno);
        goto done;
    }
    if (!S_ISREG(st.st_mode)) {
        ed_os_fail_msg(EINVAL, "expected a regular project file");
        goto done;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > max_bytes) {
        ed_os_fail_msg(EFBIG, "project file exceeds byte limit");
        goto done;
    }
    {
        int64_t msec = 0;
        int64_t csec = 0;
        uint32_t mnsec = 0;
        uint32_t cnsec = 0;
        ed_os_stat_times(&st, &msec, &mnsec, &csec, &cnsec);
        ed_os_stat_to_pack(&st, packed);
        if (ed_os_scoped_slot_add((uintptr_t)(intptr_t)fd, (uint64_t)st.st_dev,
                                  (uint64_t)st.st_ino, 0u, (uint64_t)st.st_size,
                                  msec, mnsec, max_bytes, &handle) != 0) {
            goto done;
        }
        fd = -1;
        memcpy(out_id, packed, 64);
        *out_handle = handle;
        rc = 0;
    }
done:
    if (fd >= 0) (void)close(fd);
    free(root_s);
    ed_os_dir_ref_release(&dref);
    free(ps);
    return rc;
#endif
}

int32_t ba_ed_os_scoped_read_chunk(uint64_t fh, uint8_t *buf, size_t buf_len, uint64_t *out_n) {
    if (!out_n) return ed_os_fail_msg(EINVAL, "invalid read output");
    *out_n = 0u;
    if (buf_len > 0 && !buf) return ed_os_fail_msg(EINVAL, "invalid read buffer");
    if (fh == 0u) return ed_os_fail_msg(EBADF, "invalid scoped handle");
    ed_os_mutex_lock(&g_scoped_mtx);
    ed_os_scoped_slot *s = ed_os_scoped_lookup_locked(fh);
    if (!s) {
        ed_os_mutex_unlock(&g_scoped_mtx);
        return ed_os_fail_msg(EBADF, "invalid scoped handle");
    }
    uint64_t rem_init = s->len > s->bytes_read ? s->len - s->bytes_read : 0u;
    uint64_t rem_max = s->max_bytes > s->bytes_read ? s->max_bytes - s->bytes_read : 0u;
    uint64_t allow = rem_init;
    if (rem_max < allow) allow = rem_max;
    if ((uint64_t)buf_len < allow) allow = (uint64_t)buf_len;
    if (allow == 0u) {
        ed_os_mutex_unlock(&g_scoped_mtx);
        return 0;
    }
#ifdef _WIN32
    if (allow > 0x7fffffffu) allow = 0x7fffffffu;
    {
        DWORD got = 0;
        if (!ReadFile(s->h, buf, (DWORD)allow, &got, NULL)) {
            DWORD e = GetLastError();
            ed_os_mutex_unlock(&g_scoped_mtx);
            return ed_os_fail((int)e);
        }
        s->bytes_read += (uint64_t)got;
        *out_n = (uint64_t)got;
    }
#else
    for (;;) {
        ssize_t r = read(s->fd, buf, (size_t)allow);
        if (r < 0) {
            int e = errno;
            if (e == EINTR) continue;
            ed_os_mutex_unlock(&g_scoped_mtx);
            return ed_os_fail(e);
        }
        s->bytes_read += (uint64_t)r;
        *out_n = (uint64_t)r;
        break;
    }
#endif
    ed_os_mutex_unlock(&g_scoped_mtx);
    return 0;
}

int32_t ba_ed_os_scoped_read_all(uint64_t fh, uint8_t *buf, size_t buf_len) {
    size_t filled = 0;
    while (filled < buf_len) {
        uint64_t got = 0u;
        if (ba_ed_os_scoped_read_chunk(fh, buf + filled, buf_len - filled, &got) != 0) {
            return -1;
        }
        if (got == 0u) break;
        filled += (size_t)got;
    }
    return 0;
}

int32_t ba_ed_os_scoped_finish(uint64_t fh, uint64_t dir_handle, const uint8_t *root,
                               size_t root_n, const uint8_t *parts, size_t parts_n,
                               int32_t require_eof) {
    if (fh == 0u) return ed_os_fail_msg(EBADF, "invalid scoped handle");
    ed_os_mutex_lock(&g_scoped_mtx);
    ed_os_scoped_slot *s = ed_os_scoped_lookup_locked(fh);
    if (!s) {
        ed_os_mutex_unlock(&g_scoped_mtx);
        return ed_os_fail_msg(EBADF, "invalid scoped handle");
    }
#ifdef _WIN32
    HANDLE native = s->h;
    s->h = NULL;
#else
    int native = s->fd;
    s->fd = -1;
#endif
    uint64_t dev = s->dev;
    uint64_t ino = s->ino;
    uint64_t ino_hi = s->ino_hi;
    uint64_t len = s->len;
    int64_t mtime_sec = s->mtime_sec;
    uint32_t mtime_nsec = s->mtime_nsec;
    uint64_t bytes_read = s->bytes_read;
    s->state = 0;
    ed_os_mutex_unlock(&g_scoped_mtx);

    ed_os_part *ps = NULL;
    size_t np = 0;
    ed_os_dir_ref dref;
    memset(&dref, 0, sizeof(dref));
    int dir_held = 0;
    int32_t rc = -1;
#ifdef _WIN32
    wchar_t *root_w = NULL;
    wchar_t *comp = NULL;
    HANDLE named_h = INVALID_HANDLE_VALUE;
    if (ed_os_parse_parts(parts, parts_n, &ps, &np) != 0) goto done;
    if (ed_os_dir_ref_acquire(dir_handle, &dref) != 0) goto done;
    dir_held = 1;
    root_w = ed_os_utf8_to_wide(root, root_n);
    if (!root_w) goto done;
    if (!ed_os_dir_ref_verify_win(&dref, root_w)) {
        ed_os_fail_msg(EIO, "project directory moved");
        goto done;
    }
    {
        BY_HANDLE_FILE_INFORMATION before;
        if (!GetFileInformationByHandle(native, &before)) {
            ed_os_fail((int)GetLastError());
            goto done;
        }
        if ((before.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            (before.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            ed_os_fail_msg(EINVAL, "expected a regular project file");
            goto done;
        }
        uint64_t olen = ((uint64_t)before.nFileSizeHigh << 32) | (uint64_t)before.nFileSizeLow;
        int64_t omsec = 0;
        uint32_t omnsec = 0;
        ed_os_filetime_to_ns(&before.ftLastWriteTime, &omsec, &omnsec);
        uint64_t odev = (uint64_t)before.dwVolumeSerialNumber;
        uint64_t oino = (uint64_t)before.nFileIndexLow;
        uint64_t ohi = (uint64_t)before.nFileIndexHigh;
        if (odev != dev || oino != ino || ohi != ino_hi || olen != len ||
            omsec != mtime_sec || omnsec != mtime_nsec) {
            ed_os_fail_msg(EIO, "project file changed during read");
            goto done;
        }
        if (require_eof && bytes_read != len) {
            ed_os_fail_msg(EIO, "short project file");
            goto done;
        }
    }
    {
        size_t max_part = 0;
        for (size_t i = 0; i < np; i++) {
            if (ps[i].n > max_part) max_part = ps[i].n;
        }
        if (max_part > (SIZE_MAX / sizeof(wchar_t)) - 1) {
            ed_os_fail(ENOMEM);
            goto done;
        }
        comp = (wchar_t *)malloc((max_part + 1) * sizeof(wchar_t));
        if (!comp) {
            ed_os_fail(ENOMEM);
            goto done;
        }
        HANDLE parent = dref.h;
        for (size_t i = 0; i < np; i++) {
            if (ps[i].n > (size_t)INT_MAX) {
                ed_os_fail_msg(ENAMETOOLONG, "path component too long");
                goto done;
            }
            int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                           (const char *)ps[i].p, (int)ps[i].n,
                                           comp, (int)max_part + 1);
            if (wlen <= 0) {
                ed_os_fail((int)GetLastError());
                goto done;
            }
            comp[wlen] = 0;
            int directory = (i + 1u < np) ? 1 : 0;
            HANDLE child = INVALID_HANDLE_VALUE;
            if (ed_os_win_open_at(parent, comp, (size_t)wlen, directory, &child) != 0) goto done;
            if (named_h != INVALID_HANDLE_VALUE) CloseHandle(named_h);
            named_h = child;
            parent = named_h;
        }
    }
    {
        BY_HANDLE_FILE_INFORMATION nfi;
        if (!GetFileInformationByHandle(named_h, &nfi)) {
            ed_os_fail((int)GetLastError());
            goto done;
        }
        uint64_t nlen = ((uint64_t)nfi.nFileSizeHigh << 32) | (uint64_t)nfi.nFileSizeLow;
        int64_t nmsec = 0;
        uint32_t nmnsec = 0;
        ed_os_filetime_to_ns(&nfi.ftLastWriteTime, &nmsec, &nmnsec);
        uint64_t ndev = (uint64_t)nfi.dwVolumeSerialNumber;
        uint64_t nino = (uint64_t)nfi.nFileIndexLow;
        uint64_t nhi = (uint64_t)nfi.nFileIndexHigh;
        if (ndev != dev || nino != ino || nhi != ino_hi || nlen != len ||
            nmsec != mtime_sec || nmnsec != mtime_nsec) {
            ed_os_fail_msg(EIO, "project file replaced");
            goto done;
        }
    }
    if (!ed_os_dir_ref_verify_win(&dref, root_w)) {
        ed_os_fail_msg(EIO, "project directory moved");
        goto done;
    }
    rc = 0;
done:
    if (named_h != INVALID_HANDLE_VALUE) CloseHandle(named_h);
    free(comp);
    free(root_w);
    if (dir_held) ed_os_dir_ref_release(&dref);
    if (native != INVALID_HANDLE_VALUE) CloseHandle(native);
    free(ps);
    return rc;
#else
    char *root_s = NULL;
    int named_fd = -1;
    if (ed_os_parse_parts(parts, parts_n, &ps, &np) != 0) goto done;
    if (ed_os_dir_ref_acquire(dir_handle, &dref) != 0) goto done;
    dir_held = 1;
    root_s = ed_os_dup_cstr(root, root_n);
    if (!root_s) goto done;
    if (!ed_os_dir_ref_verify_posix(&dref, root_s)) {
        ed_os_fail_msg(EIO, "project directory moved");
        goto done;
    }
    {
        struct stat opened;
        if (fstat(native, &opened) != 0) {
            ed_os_fail(errno);
            goto done;
        }
        int64_t omsec = 0;
        int64_t ocsec = 0;
        uint32_t omnsec = 0;
        uint32_t ocnsec = 0;
        ed_os_stat_times(&opened, &omsec, &omnsec, &ocsec, &ocnsec);
        if ((uint64_t)opened.st_dev != dev || (uint64_t)opened.st_ino != ino || ino_hi != 0u ||
            opened.st_size < 0 || (uint64_t)opened.st_size != len ||
            omsec != mtime_sec || omnsec != mtime_nsec) {
            ed_os_fail_msg(EIO, "project file changed during read");
            goto done;
        }
        if (require_eof && bytes_read != len) {
            ed_os_fail_msg(EIO, "short project file");
            goto done;
        }
    }
    if (ed_os_posix_open_rel(dref.fd, ps, np, &named_fd) != 0) goto done;
    {
        struct stat named;
        if (fstat(named_fd, &named) != 0) {
            ed_os_fail(errno);
            goto done;
        }
        int64_t nmsec = 0;
        int64_t ncsec = 0;
        uint32_t nmnsec = 0;
        uint32_t ncnsec = 0;
        ed_os_stat_times(&named, &nmsec, &nmnsec, &ncsec, &ncnsec);
        if ((uint64_t)named.st_dev != dev || (uint64_t)named.st_ino != ino ||
            named.st_size < 0 || (uint64_t)named.st_size != len ||
            nmsec != mtime_sec || nmnsec != mtime_nsec) {
            ed_os_fail_msg(EIO, "project file replaced");
            goto done;
        }
    }
    if (!ed_os_dir_ref_verify_posix(&dref, root_s)) {
        ed_os_fail_msg(EIO, "project directory moved");
        goto done;
    }
    rc = 0;
done:
    if (named_fd >= 0) (void)close(named_fd);
    free(root_s);
    if (dir_held) ed_os_dir_ref_release(&dref);
    if (native >= 0) (void)close(native);
    free(ps);
    return rc;
#endif
}

void ba_ed_os_scoped_close(uint64_t fh) {
    if (fh == 0u) return;
    ed_os_mutex_lock(&g_scoped_mtx);
    ed_os_scoped_slot *s = ed_os_scoped_lookup_locked(fh);
    if (!s) {
        ed_os_mutex_unlock(&g_scoped_mtx);
        return;
    }
#ifdef _WIN32
    HANDLE h = s->h;
    s->h = NULL;
#else
    int fd = s->fd;
    s->fd = -1;
#endif
    s->state = 0;
    ed_os_mutex_unlock(&g_scoped_mtx);
#ifdef _WIN32
    if (h) CloseHandle(h);
#else
    if (fd >= 0) (void)close(fd);
#endif
}

int32_t ba_ed_os_read_scoped(const uint8_t *root, size_t root_n,
                             const uint8_t *parts, size_t parts_n, uint64_t max_bytes) {
    uint64_t dh = 0u;
    uint8_t id[64];
    if (ba_ed_os_dir_open(root, root_n, &dh, id, sizeof(id)) != 0) return -1;
    uint64_t fh = 0u;
    int32_t rc = ba_ed_os_scoped_open(dh, root, root_n, parts, parts_n, max_bytes,
                                      &fh, id, sizeof(id));
    if (rc == 0) {
        uint64_t len = (uint64_t)id[24] | ((uint64_t)id[25] << 8) |
                       ((uint64_t)id[26] << 16) | ((uint64_t)id[27] << 24) |
                       ((uint64_t)id[28] << 32) | ((uint64_t)id[29] << 40) |
                       ((uint64_t)id[30] << 48) | ((uint64_t)id[31] << 56);
        if (len > (uint64_t)SIZE_MAX) {
            rc = ed_os_fail_msg(EOVERFLOW, "project file too large");
            ba_ed_os_scoped_close(fh);
        } else {
            uint8_t *dst = ed_os_tls_alloc((size_t)len);
            if (!dst && len > 0u) {
                rc = -1;
                ba_ed_os_scoped_close(fh);
            } else {
                rc = ba_ed_os_scoped_read_all(fh, dst, (size_t)len);
                if (rc == 0) {
                    rc = ba_ed_os_scoped_finish(fh, dh, root, root_n, parts, parts_n, 1);
                } else {
                    ba_ed_os_scoped_close(fh);
                }
            }
        }
    }
    ba_ed_os_dir_close(dh);
    return rc;
}

/* =========================================================================
 * Streaming staging files (generation-checked)
 * ========================================================================= */
typedef struct ed_os_stage_slot {
    uint32_t gen;
    uint8_t state;
#ifdef _WIN32
    HANDLE h;
    wchar_t *path;
#else
    int fd;
    char *path;
#endif
} ed_os_stage_slot;

static ed_os_mutex g_stage_mtx = ED_OS_MUTEX_INIT;
static ed_os_stage_slot *g_stage_slots = NULL;
static size_t g_stage_cap = 0;

static ed_os_stage_slot *ed_os_stage_lookup_locked(uint64_t handle) {
    uint32_t gen = 0;
    size_t idx = 0;
    if (!ed_os_token_parse(handle, &gen, &idx)) return NULL;
    if (idx >= g_stage_cap) return NULL;
    ed_os_stage_slot *s = &g_stage_slots[idx];
    if (s->state != 1 || s->gen != gen) return NULL;
    return s;
}

static int32_t ed_os_stage_slot_add(uintptr_t raw, void *path, uint64_t *out_handle) {
    ed_os_mutex_lock(&g_stage_mtx);
    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < g_stage_cap; i++) {
        if (g_stage_slots[i].state == 0 && g_stage_slots[i].gen < UINT32_MAX) {
            idx = i;
            break;
        }
    }
    if (idx == SIZE_MAX) {
        size_t old_cap = g_stage_cap;
        size_t new_cap = old_cap ? old_cap * 2 : 8;
        if (new_cap < old_cap || new_cap > SIZE_MAX / sizeof(ed_os_stage_slot)) {
            ed_os_mutex_unlock(&g_stage_mtx);
            return ed_os_fail(ENOMEM);
        }
        ed_os_stage_slot *grown = (ed_os_stage_slot *)realloc(g_stage_slots, new_cap * sizeof(ed_os_stage_slot));
        if (!grown) {
            ed_os_mutex_unlock(&g_stage_mtx);
            return ed_os_fail(ENOMEM);
        }
        memset(grown + old_cap, 0, (new_cap - old_cap) * sizeof(ed_os_stage_slot));
        g_stage_slots = grown;
        g_stage_cap = new_cap;
        idx = old_cap;
    }
    ed_os_stage_slot *s = &g_stage_slots[idx];
    uint32_t gen = s->gen + 1u;
    memset(s, 0, sizeof(*s));
    s->gen = gen;
    s->state = 1;
#ifdef _WIN32
    s->h = (HANDLE)raw;
    s->path = (wchar_t *)path;
#else
    s->fd = (int)raw;
    s->path = (char *)path;
#endif
    uint64_t tok = ed_os_token_make(gen, idx);
    ed_os_mutex_unlock(&g_stage_mtx);
    *out_handle = tok;
    return 0;
}

#ifndef _WIN32
static int32_t ed_os_stage_create_posix(const char *parent, const char *prefix,
                                        char **out_path, int *out_fd) {
    size_t pl = strlen(parent);
    size_t xl = strlen(prefix);
    int need_sep = pl > 0 && parent[pl - 1] != '/';
    for (;;) {
        uint64_t r = 0u;
        if (ed_os_random_fill((uint8_t *)&r, sizeof(r)) != 0) return -1;
        char suffix[17];
        for (int i = 0; i < 16; i++) {
            unsigned nib = (unsigned)((r >> (4 * (15 - i))) & 0xfu);
            suffix[i] = (char)(nib < 10u ? ('0' + nib) : ('a' + (nib - 10u)));
        }
        suffix[16] = 0;
        size_t extra = (size_t)(need_sep ? 1 : 0) + 1u + 16u;
        if (pl > SIZE_MAX - xl || pl + xl > SIZE_MAX - extra - 1u) {
            return ed_os_fail(ENOMEM);
        }
        size_t total = pl + (size_t)(need_sep ? 1 : 0) + xl + 1u + 16u;
        char *full = (char *)malloc(total + 1u);
        if (!full) return ed_os_fail(ENOMEM);
        memcpy(full, parent, pl);
        size_t at = pl;
        if (need_sep) full[at++] = '/';
        memcpy(full + at, prefix, xl);
        at += xl;
        full[at++] = '-';
        memcpy(full + at, suffix, 16u);
        at += 16u;
        full[at] = 0;
        int fd = open(full, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        int e = errno;
        if (fd >= 0) {
            *out_path = full;
            *out_fd = fd;
            return 0;
        }
        free(full);
        if (e == EEXIST) continue;
        return ed_os_fail(e);
    }
}
#endif

uint64_t ba_ed_os_stage_open(const uint8_t *parent, size_t pn,
                             const uint8_t *prefix, size_t xn) {
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(parent, pn);
    if (!wp) return 0u;
    wchar_t *wx = ed_os_utf8_to_wide(prefix, xn);
    if (!wx) {
        free(wp);
        return 0u;
    }
    if (ed_os_win_mkdir_all_w(wp) != 0) {
        free(wp);
        free(wx);
        return 0u;
    }
    size_t pl = wcslen(wp);
    size_t xl = wcslen(wx);
    int need_sep = pl > 0 && wp[pl - 1] != L'\\' && wp[pl - 1] != L'/';
    wchar_t *tmp = NULL;
    HANDLE h = INVALID_HANDLE_VALUE;
    for (;;) {
        uint64_t r = 0u;
        if (ed_os_random_fill((uint8_t *)&r, sizeof(r)) != 0) {
            free(wp);
            free(wx);
            return 0u;
        }
        char suffix[17];
        for (int i = 0; i < 16; i++) {
            unsigned nib = (unsigned)((r >> (4 * (15 - i))) & 0xfu);
            suffix[i] = (char)(nib < 10u ? ('0' + nib) : ('a' + (nib - 10u)));
        }
        suffix[16] = 0;
        size_t extra = (size_t)(need_sep ? 1 : 0) + 1u + 16u;
        if (pl > SIZE_MAX - xl || pl + xl > SIZE_MAX - extra - 1u) {
            ed_os_fail(ENOMEM);
            free(wp);
            free(wx);
            return 0u;
        }
        size_t total = pl + (size_t)(need_sep ? 1 : 0) + xl + 1u + 16u;
        if (total > (SIZE_MAX / sizeof(wchar_t)) - 1u) {
            ed_os_fail(ENOMEM);
            free(wp);
            free(wx);
            return 0u;
        }
        wchar_t *full = (wchar_t *)malloc((total + 1u) * sizeof(wchar_t));
        if (!full) {
            ed_os_fail(ENOMEM);
            free(wp);
            free(wx);
            return 0u;
        }
        memcpy(full, wp, pl * sizeof(wchar_t));
        size_t at = pl;
        if (need_sep) full[at++] = L'\\';
        memcpy(full + at, wx, xl * sizeof(wchar_t));
        at += xl;
        full[at++] = L'-';
        for (int i = 0; i < 16; i++) full[at + (size_t)i] = (wchar_t)(unsigned char)suffix[i];
        at += 16u;
        full[at] = 0;
        h = CreateFileW(full, GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            tmp = full;
            break;
        }
        DWORD e = GetLastError();
        free(full);
        if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) continue;
        (void)ed_os_fail((int)e);
        free(wp);
        free(wx);
        return 0u;
    }
    free(wp);
    free(wx);
    uint64_t handle = 0u;
    if (ed_os_stage_slot_add((uintptr_t)h, tmp, &handle) != 0) {
        CloseHandle(h);
        (void)DeleteFileW(tmp);
        free(tmp);
        return 0u;
    }
    return handle;
#else
    char *sp = ed_os_dup_cstr(parent, pn);
    if (!sp) return 0u;
    char *sx = ed_os_dup_cstr(prefix, xn);
    if (!sx) {
        free(sp);
        return 0u;
    }
    if (ed_os_mkdir_all_posix(sp) != 0) {
        free(sp);
        free(sx);
        return 0u;
    }
    char *tmp = NULL;
    int fd = -1;
    if (ed_os_stage_create_posix(sp, sx, &tmp, &fd) != 0) {
        free(sp);
        free(sx);
        return 0u;
    }
    free(sp);
    free(sx);
    uint64_t handle = 0u;
    if (ed_os_stage_slot_add((uintptr_t)(intptr_t)fd, tmp, &handle) != 0) {
        (void)close(fd);
        (void)unlink(tmp);
        free(tmp);
        return 0u;
    }
    return handle;
#endif
}

int32_t ba_ed_os_stage_write(uint64_t sh, const uint8_t *data, size_t dn) {
    if (dn > 0 && !data) return ed_os_fail_msg(EINVAL, "invalid staging data");
    if (sh == 0u) return ed_os_fail_msg(EBADF, "invalid staging handle");
    ed_os_mutex_lock(&g_stage_mtx);
    ed_os_stage_slot *s = ed_os_stage_lookup_locked(sh);
    if (!s) {
        ed_os_mutex_unlock(&g_stage_mtx);
        return ed_os_fail_msg(EBADF, "invalid staging handle");
    }
    int32_t rc = 0;
    size_t off = 0;
#ifdef _WIN32
    while (off < dn) {
        size_t remain = dn - off;
        DWORD chunk = remain > 0x7fffffffULL ? 0x7fffffffu : (DWORD)remain;
        DWORD wrote = 0;
        if (!WriteFile(s->h, data + off, chunk, &wrote, NULL)) {
            rc = ed_os_fail((int)GetLastError());
            break;
        }
        if (wrote == 0) {
            rc = ed_os_fail_msg(EIO, "short write");
            break;
        }
        off += (size_t)wrote;
    }
#else
    while (off < dn) {
        ssize_t w = write(s->fd, data + off, dn - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            rc = ed_os_fail(errno);
            break;
        }
        if (w == 0) {
            rc = ed_os_fail_msg(EIO, "short write");
            break;
        }
        off += (size_t)w;
    }
#endif
    ed_os_mutex_unlock(&g_stage_mtx);
    return rc;
}

int32_t ba_ed_os_stage_persist_noclobber(uint64_t sh, const uint8_t *dst, size_t dn,
                                         int32_t fsync_file, uint64_t *out_created) {
    if (!out_created) return ed_os_fail_msg(EINVAL, "invalid staging output");
    *out_created = 0u;
    if (sh == 0u) return ed_os_fail_msg(EBADF, "invalid staging handle");
    ed_os_mutex_lock(&g_stage_mtx);
    ed_os_stage_slot *s = ed_os_stage_lookup_locked(sh);
    if (!s) {
        ed_os_mutex_unlock(&g_stage_mtx);
        return ed_os_fail_msg(EBADF, "invalid staging handle");
    }
#ifdef _WIN32
    HANDLE h = s->h;
    wchar_t *tmp = s->path;
    s->h = NULL;
    s->path = NULL;
    s->state = 0;
#else
    int fd = s->fd;
    char *tmp = s->path;
    s->fd = -1;
    s->path = NULL;
    s->state = 0;
#endif
    ed_os_mutex_unlock(&g_stage_mtx);
#ifdef _WIN32
    wchar_t *wd = ed_os_utf8_to_wide(dst, dn);
    if (!wd) {
        CloseHandle(h);
        (void)DeleteFileW(tmp);
        free(tmp);
        return -1;
    }
    int32_t rc = 0;
    if (fsync_file) {
        if (!FlushFileBuffers(h)) rc = ed_os_fail((int)GetLastError());
    }
    if (!CloseHandle(h) && rc == 0) rc = ed_os_fail((int)GetLastError());
    if (rc != 0) {
        (void)DeleteFileW(tmp);
        free(tmp);
        free(wd);
        return -1;
    }
    {
        int32_t r = ed_os_rename_noreplace_wide(tmp, wd);
        if (r == 1) {
            free(tmp);
            free(wd);
            *out_created = 1u;
            return 0;
        }
        if (r == 0) {
            (void)DeleteFileW(tmp);
            free(tmp);
            free(wd);
            return 0;
        }
    }
    (void)DeleteFileW(tmp);
    free(tmp);
    free(wd);
    return -1;
#else
    char *dst_s = ed_os_dup_cstr(dst, dn);
    if (!dst_s) {
        (void)close(fd);
        (void)unlink(tmp);
        free(tmp);
        return -1;
    }
    int32_t rc = 0;
    if (fsync_file) rc = ed_os_fsync_fd_posix(fd);
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    if (rc != 0) {
        (void)unlink(tmp);
        free(tmp);
        free(dst_s);
        return -1;
    }
    {
        int32_t r = ed_os_rename_noreplace_cstr(tmp, dst_s);
        if (r == 1) {
            free(tmp);
            char *parent = ed_os_posix_parent_of(dst_s);
            int32_t src = 0;
            if (!parent) {
                free(dst_s);
                return -1;
            }
            src = ed_os_sync_dir_posix(parent);
            free(parent);
            free(dst_s);
            if (src != 0) return -1;
            *out_created = 1u;
            return 0;
        }
        if (r == 0) {
            (void)unlink(tmp);
            free(tmp);
            free(dst_s);
            return 0;
        }
    }
    (void)unlink(tmp);
    free(tmp);
    free(dst_s);
    return -1;
#endif
}

void ba_ed_os_stage_abort(uint64_t sh) {
    if (sh == 0u) return;
    ed_os_mutex_lock(&g_stage_mtx);
    ed_os_stage_slot *s = ed_os_stage_lookup_locked(sh);
    if (!s) {
        ed_os_mutex_unlock(&g_stage_mtx);
        return;
    }
#ifdef _WIN32
    HANDLE h = s->h;
    wchar_t *path = s->path;
    s->h = NULL;
    s->path = NULL;
#else
    int fd = s->fd;
    char *path = s->path;
    s->fd = -1;
    s->path = NULL;
#endif
    s->state = 0;
    ed_os_mutex_unlock(&g_stage_mtx);
#ifdef _WIN32
    if (h) CloseHandle(h);
    if (path) {
        (void)DeleteFileW(path);
        free(path);
    }
#else
    if (fd >= 0) (void)close(fd);
    if (path) {
        (void)unlink(path);
        free(path);
    }
#endif
}

/* =========================================================================
 * Shared atomic decode budgets (generation-checked)
 * ========================================================================= */
typedef struct ed_os_budget_slot {
    uint32_t gen;
    uint8_t live;
    uint64_t remaining;
} ed_os_budget_slot;

static ed_os_mutex g_budget_mtx = ED_OS_MUTEX_INIT;
static ed_os_budget_slot *g_budget_slots = NULL;
static size_t g_budget_cap = 0;

static ed_os_budget_slot *ed_os_budget_lookup_locked(uint64_t handle) {
    uint32_t gen = 0;
    size_t idx = 0;
    if (!ed_os_token_parse(handle, &gen, &idx)) return NULL;
    if (idx >= g_budget_cap) return NULL;
    ed_os_budget_slot *s = &g_budget_slots[idx];
    if (!s->live || s->gen != gen) return NULL;
    return s;
}

uint64_t ba_ed_os_budget_new(uint64_t initial) {
    ed_os_mutex_lock(&g_budget_mtx);
    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < g_budget_cap; i++) {
        if (!g_budget_slots[i].live && g_budget_slots[i].gen < UINT32_MAX) {
            idx = i;
            break;
        }
    }
    if (idx == SIZE_MAX) {
        size_t old_cap = g_budget_cap;
        size_t new_cap = old_cap ? old_cap * 2 : 8;
        if (new_cap < old_cap || new_cap > SIZE_MAX / sizeof(ed_os_budget_slot)) {
            ed_os_mutex_unlock(&g_budget_mtx);
            (void)ed_os_fail(ENOMEM);
            return 0u;
        }
        ed_os_budget_slot *grown = (ed_os_budget_slot *)realloc(g_budget_slots, new_cap * sizeof(ed_os_budget_slot));
        if (!grown) {
            ed_os_mutex_unlock(&g_budget_mtx);
            (void)ed_os_fail(ENOMEM);
            return 0u;
        }
        memset(grown + old_cap, 0, (new_cap - old_cap) * sizeof(ed_os_budget_slot));
        g_budget_slots = grown;
        g_budget_cap = new_cap;
        idx = old_cap;
    }
    ed_os_budget_slot *s = &g_budget_slots[idx];
    uint32_t gen = s->gen + 1u;
    s->gen = gen;
    s->live = 1;
    s->remaining = initial;
    uint64_t tok = ed_os_token_make(gen, idx);
    ed_os_mutex_unlock(&g_budget_mtx);
    return tok;
}

int32_t ba_ed_os_budget_charge(uint64_t handle, uint64_t amount) {
    ed_os_mutex_lock(&g_budget_mtx);
    ed_os_budget_slot *s = ed_os_budget_lookup_locked(handle);
    if (!s || s->remaining < amount) {
        ed_os_mutex_unlock(&g_budget_mtx);
        return 0;
    }
    s->remaining -= amount;
    ed_os_mutex_unlock(&g_budget_mtx);
    return 1;
}

uint64_t ba_ed_os_budget_remaining(uint64_t handle) {
    ed_os_mutex_lock(&g_budget_mtx);
    ed_os_budget_slot *s = ed_os_budget_lookup_locked(handle);
    uint64_t v = s ? s->remaining : 0u;
    ed_os_mutex_unlock(&g_budget_mtx);
    return v;
}

void ba_ed_os_budget_free(uint64_t handle) {
    ed_os_mutex_lock(&g_budget_mtx);
    ed_os_budget_slot *s = ed_os_budget_lookup_locked(handle);
    if (s) s->live = 0;
    ed_os_mutex_unlock(&g_budget_mtx);
}

/* =========================================================================
 * Processes, host, time, parallelism, randomness, temp directories
 * ========================================================================= */
uint32_t ba_ed_os_pid(void) {
#ifdef _WIN32
    return (uint32_t)_getpid();
#else
    return (uint32_t)getpid();
#endif
}

int32_t ba_ed_os_pid_alive(uint32_t pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, (DWORD)pid);
    if (!h) {
        DWORD e = GetLastError();
        return e == ERROR_ACCESS_DENIED ? 1 : 0;
    }
    DWORD st = WaitForSingleObject(h, 0);
    CloseHandle(h);
    return st == WAIT_TIMEOUT ? 1 : 0;
#else
    if (pid == 0u || pid > 0x7fffffffu) return 0;
    if (kill((pid_t)pid, 0) == 0) return 1;
    return errno == EPERM ? 1 : 0;
#endif
}

int32_t ba_ed_os_hostname(void) {
#ifdef _WIN32
    DWORD cap = 256;
    for (;;) {
        wchar_t *buf = (wchar_t *)malloc((size_t)cap * sizeof(wchar_t));
        if (!buf) {
            (void)ed_os_tls_set_str("");
            return 0;
        }
        DWORD n = cap;
        if (GetComputerNameExW(ComputerNameDnsHostname, buf, &n)) {
            int32_t rc = ed_os_tls_set_wide(buf, wcslen(buf));
            free(buf);
            if (rc != 0) (void)ed_os_tls_set_str("");
            return 0;
        }
        DWORD e = GetLastError();
        free(buf);
        if (e == ERROR_MORE_DATA) {
            if (n > cap && n < 0x7fffffffu) cap = n + 1;
            else if (cap < 0x40000000u) cap *= 2;
            else {
                (void)ed_os_tls_set_str("");
                return 0;
            }
            continue;
        }
        (void)ed_os_tls_set_str("");
        return 0;
    }
#else
    struct utsname u;
    if (uname(&u) != 0) {
        (void)ed_os_tls_set_str("");
        return 0;
    }
    u.nodename[sizeof(u.nodename) - 1] = 0;
    (void)ed_os_tls_set_str(u.nodename);
    return 0;
#endif
}

int32_t ba_ed_os_current_exe(void) {
#ifdef _WIN32
    DWORD cap = 256;
    for (;;) {
        wchar_t *buf = (wchar_t *)malloc((size_t)cap * sizeof(wchar_t));
        if (!buf) return ed_os_fail(ENOMEM);
        SetLastError(0);
        DWORD n = GetModuleFileNameW(NULL, buf, cap);
        if (n == 0) {
            DWORD e = GetLastError();
            free(buf);
            return ed_os_fail((int)(e ? e : EIO));
        }
        if (n < cap) {
            int32_t rc = ed_os_tls_set_wide(buf, (size_t)n);
            free(buf);
            return rc;
        }
        free(buf);
        if (cap > 0x40000000u) return ed_os_fail_msg(ENAMETOOLONG, "executable path too long");
        cap *= 2;
    }
#elif defined(__APPLE__)
    uint32_t cap = 256;
    for (;;) {
        char *buf = (char *)malloc(cap);
        if (!buf) return ed_os_fail(ENOMEM);
        uint32_t sz = cap;
        if (_NSGetExecutablePath(buf, &sz) == 0) {
            char *real = realpath(buf, NULL);
            int e = errno;
            if (!real) {
                free(buf);
                return ed_os_fail(e);
            }
            int32_t rc = ed_os_tls_set_str(real);
            free(real);
            free(buf);
            return rc;
        }
        free(buf);
        if (sz > cap) cap = sz + 16;
        else if (cap > 0x40000000u) return ed_os_fail_msg(ENAMETOOLONG, "executable path too long");
        else cap *= 2;
    }
#else
    size_t cap = 256;
    for (;;) {
        char *buf = (char *)malloc(cap);
        if (!buf) return ed_os_fail(ENOMEM);
        ssize_t n = readlink("/proc/self/exe", buf, cap);
        if (n < 0) {
            int e = errno;
            free(buf);
            return ed_os_fail(e);
        }
        if ((size_t)n < cap) {
            int32_t rc = ed_os_tls_set(buf, (size_t)n);
            free(buf);
            return rc;
        }
        free(buf);
        if (cap > SIZE_MAX / 2) return ed_os_fail_msg(ENAMETOOLONG, "executable path too long");
        cap *= 2;
    }
#endif
}

uint64_t ba_ed_os_unix_ms(void) {
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    const uint64_t epoch = 116444736000000000ULL;
    if (ticks <= epoch) return 0u;
    return (ticks - epoch) / 10000ULL;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0u;
    if (ts.tv_sec < 0) return 0u;
    uint64_t sec = (uint64_t)ts.tv_sec;
    if (sec > UINT64_MAX / 1000ULL) return UINT64_MAX;
    return sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
#endif
}

uint64_t ba_ed_os_available_parallelism(void) {
#ifdef _WIN32
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors;
    }
    return n > 0 ? (uint64_t)n : 1u;
#else
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int c = CPU_COUNT(&set);
        if (c > 0) return (uint64_t)c;
    }
#endif
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return (uint64_t)n;
    return 1u;
#endif
}

int32_t ba_ed_os_random(uint8_t *out, size_t len) {
    if (len > 0 && !out) return ed_os_fail_msg(EINVAL, "invalid random buffer");
    return ed_os_random_fill(out, len);
}

int32_t ba_ed_os_temp_dir(void) {
#ifdef _WIN32
    static const wchar_t *names[3] = { L"TMPDIR", L"TEMP", L"TMP" };
    for (size_t i = 0; i < 3; i++) {
        wchar_t *v = ed_os_win_getenv_w(names[i]);
        if (v) {
            if (v[0] != 0) {
                int32_t rc = ed_os_tls_set_wide(v, wcslen(v));
                free(v);
                (void)rc;
                return 0;
            }
            free(v);
        }
    }
    {
        DWORD need = GetTempPathW(0, NULL);
        if (need > 0 && need < 0xfffffff0u) {
            size_t cap = (size_t)need + 1;
            wchar_t *buf = (wchar_t *)malloc(cap * sizeof(wchar_t));
            if (buf) {
                DWORD got = GetTempPathW((DWORD)cap, buf);
                if (got > 0 && got < cap) {
                    buf[got] = 0;
                    (void)ed_os_tls_set_wide(buf, wcslen(buf));
                    free(buf);
                    return 0;
                }
                free(buf);
            }
        }
    }
    (void)ed_os_tls_set_str(".");
    return 0;
#else
    static const char *names[3] = { "TMPDIR", "TEMP", "TMP" };
    for (size_t i = 0; i < 3; i++) {
        const char *v = getenv(names[i]);
        if (v && v[0] != 0) {
            (void)ed_os_tls_set_str(v);
            return 0;
        }
    }
    (void)ed_os_tls_set_str("/tmp");
    return 0;
#endif
}

int32_t ba_ed_os_mkdtemp(const uint8_t *parent, size_t pn, const uint8_t *prefix, size_t xn) {
#ifdef _WIN32
    wchar_t *wp = ed_os_utf8_to_wide(parent, pn);
    if (!wp) return -1;
    wchar_t *wx = ed_os_utf8_to_wide(prefix, xn);
    if (!wx) {
        free(wp);
        return -1;
    }
    size_t plen = wcslen(wx);
    if (plen > (SIZE_MAX / sizeof(wchar_t)) - 20) {
        free(wp);
        free(wx);
        return ed_os_fail(ENOMEM);
    }
    wchar_t *name = (wchar_t *)malloc((plen + 20) * sizeof(wchar_t));
    if (!name) {
        free(wp);
        free(wx);
        return ed_os_fail(ENOMEM);
    }
    if (plen > 0) memcpy(name, wx, plen * sizeof(wchar_t));
    free(wx);
    for (;;) {
        uint64_t r = 0;
        if (ed_os_random_fill((uint8_t *)&r, sizeof(r)) != 0) {
            free(name);
            free(wp);
            return -1;
        }
        for (int i = 0; i < 16; i++) {
            unsigned nib = (unsigned)((r >> (4 * (15 - i))) & 0xfu);
            name[plen + (size_t)i] = (wchar_t)(nib < 10u ? ('0' + nib) : ('a' + (nib - 10u)));
        }
        name[plen + 16] = 0;
        wchar_t *full = ed_os_win_join(wp, name);
        if (!full) {
            free(name);
            free(wp);
            return -1;
        }
        if (CreateDirectoryW(full, NULL)) {
            int32_t rc = ed_os_tls_set_wide(full, wcslen(full));
            free(full);
            free(name);
            free(wp);
            return rc;
        }
        DWORD e = GetLastError();
        free(full);
        if (e == ERROR_ALREADY_EXISTS) continue;
        free(name);
        free(wp);
        return ed_os_fail((int)e);
    }
#else
    char *sp = ed_os_dup_cstr(parent, pn);
    if (!sp) return -1;
    char *sx = ed_os_dup_cstr(prefix, xn);
    if (!sx) {
        free(sp);
        return -1;
    }
    size_t pl = strlen(sp);
    size_t xl = strlen(sx);
    int need_sep = pl > 0 && sp[pl - 1] != '/';
    if (pl > SIZE_MAX - xl - 9) {
        free(sp);
        free(sx);
        return ed_os_fail(ENOMEM);
    }
    size_t total = pl + (size_t)(need_sep ? 1 : 0) + xl + 6;
    char *tmpl = (char *)malloc(total + 1);
    if (!tmpl) {
        free(sp);
        free(sx);
        return ed_os_fail(ENOMEM);
    }
    memcpy(tmpl, sp, pl);
    size_t at = pl;
    if (need_sep) tmpl[at++] = '/';
    memcpy(tmpl + at, sx, xl);
    at += xl;
    memcpy(tmpl + at, "XXXXXX", 7);
    free(sp);
    free(sx);
    char *res = mkdtemp(tmpl);
    if (!res) {
        int e = errno;
        free(tmpl);
        return ed_os_fail(e);
    }
    int32_t rc = ed_os_tls_set_str(res);
    free(tmpl);
    return rc;
#endif
}

int32_t ba_ed_os_is_unix(void) {
#ifdef _WIN32
    return 0;
#else
    return 1;
#endif
}

int32_t ba_ed_os_name(void) {
#if defined(_WIN32)
    (void)ed_os_tls_set_str("windows");
#elif defined(__APPLE__)
    (void)ed_os_tls_set_str("macos");
#else
    (void)ed_os_tls_set_str("linux");
#endif
    return 0;
}

int32_t ba_ed_os_arch(void) {
    const char *name = "unknown";
#if defined(__x86_64__) || defined(_M_X64)
    name = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    name = "aarch64";
#elif defined(__i386__) || defined(_M_IX86)
    name = "x86";
#elif defined(__arm__) || defined(_M_ARM)
    name = "arm";
#elif defined(__riscv) && defined(__riscv_xlen) && (__riscv_xlen == 64)
    name = "riscv64";
#elif defined(__powerpc64__)
    name = "powerpc64";
#elif defined(__s390x__)
    name = "s390x";
#elif defined(__loongarch64)
    name = "loongarch64";
#elif defined(__mips64__) || (defined(__mips__) && defined(__LP64__))
    name = "mips64";
#elif defined(__mips__)
    name = "mips";
#endif
    (void)ed_os_tls_set_str(name);
    return 0;
}

/* =========================================================================
 * Inode-matched removal, range reads, copies, directories, mtime
 * ========================================================================= */
int32_t ba_ed_os_remove_if_same_inode(const uint8_t *path, size_t n,
                                      uint64_t dev, uint64_t ino, uint64_t ino_hi) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        free(w);
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
        return ed_os_fail((int)e);
    }
    uint64_t fdev = 0;
    uint64_t fino = 0;
    uint64_t fhi = 0;
    if (ed_os_win_identity(h, &fdev, &fino, &fhi) != 0) {
        CloseHandle(h);
        free(w);
        return -1;
    }
    CloseHandle(h);
    if (fdev != dev || fino != ino || fhi != ino_hi) {
        free(w);
        return 0;
    }
    if (!DeleteFileW(w)) {
        DWORD e = GetLastError();
        free(w);
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
        return ed_os_fail((int)e);
    }
    free(w);
    return 1;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    struct stat st;
    if (lstat(s, &st) != 0) {
        int e = errno;
        free(s);
        if (e == ENOENT || e == ENOTDIR) return 0;
        return ed_os_fail(e);
    }
    if ((uint64_t)st.st_dev != dev || (uint64_t)st.st_ino != ino || ino_hi != 0u) {
        free(s);
        return 0;
    }
    if (unlink(s) != 0) {
        int e = errno;
        free(s);
        if (e == ENOENT) return 0;
        return ed_os_fail(e);
    }
    free(s);
    return 1;
#endif
}

int32_t ba_ed_os_read_range(const uint8_t *path, size_t n, uint64_t offset, uint64_t len) {
    if (offset > (uint64_t)INT64_MAX || len > (uint64_t)INT64_MAX - offset) {
        return ed_os_fail_msg(EOVERFLOW, "read range overflow");
    }
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    if (len > (uint64_t)SIZE_MAX) {
        CloseHandle(h);
        return ed_os_fail_msg(EOVERFLOW, "read range too large");
    }
    size_t want = (size_t)len;
    uint8_t *dst = ed_os_tls_alloc(want);
    if (!dst && want > 0) {
        CloseHandle(h);
        return -1;
    }
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)offset;
    int32_t rc = 0;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) {
        rc = ed_os_fail((int)GetLastError());
    } else {
        size_t done_read = 0;
        while (done_read < want) {
            size_t remain = want - done_read;
            DWORD chunk = remain > 0x7fffffffULL ? 0x7fffffffu : (DWORD)remain;
            DWORD got = 0;
            if (!ReadFile(h, dst + done_read, chunk, &got, NULL)) {
                DWORD re = GetLastError();
                if (re == ERROR_HANDLE_EOF) rc = ed_os_fail_msg(EIO, "short read");
                else rc = ed_os_fail((int)re);
                break;
            }
            if (got == 0) {
                rc = ed_os_fail_msg(EIO, "short read");
                break;
            }
            done_read += (size_t)got;
        }
    }
    CloseHandle(h);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int fd = open(s, O_RDONLY | O_CLOEXEC);
    int e = errno;
    free(s);
    if (fd < 0) return ed_os_fail(e);
    if (len > (uint64_t)SIZE_MAX) {
        (void)close(fd);
        return ed_os_fail_msg(EOVERFLOW, "read range too large");
    }
    size_t want = (size_t)len;
    uint8_t *dst = ed_os_tls_alloc(want);
    if (!dst && want > 0) {
        (void)close(fd);
        return -1;
    }
    size_t done_read = 0;
    int32_t rc = 0;
    while (done_read < want) {
        ssize_t r = pread(fd, dst + done_read, want - done_read,
                          (off_t)(offset + (uint64_t)done_read));
        if (r < 0) {
            if (errno == EINTR) continue;
            rc = ed_os_fail(errno);
            break;
        }
        if (r == 0) {
            rc = ed_os_fail_msg(EIO, "short read");
            break;
        }
        done_read += (size_t)r;
    }
    if (close(fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    return rc;
#endif
}

int32_t ba_ed_os_copy_file_noclobber(const uint8_t *src, size_t sn,
                                     const uint8_t *dst, size_t dn) {
#ifdef _WIN32
    wchar_t *ws = ed_os_utf8_to_wide(src, sn);
    if (!ws) return -1;
    wchar_t *wd = ed_os_utf8_to_wide(dst, dn);
    if (!wd) {
        free(ws);
        return -1;
    }
    HANDLE in_h = CreateFileW(ws, GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD ie = GetLastError();
    free(ws);
    if (in_h == INVALID_HANDLE_VALUE) {
        free(wd);
        return ed_os_fail((int)ie);
    }
    HANDLE out_h = CreateFileW(wd, GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD oe = GetLastError();
    if (out_h == INVALID_HANDLE_VALUE) {
        CloseHandle(in_h);
        if (oe == ERROR_FILE_EXISTS || oe == ERROR_ALREADY_EXISTS) {
            free(wd);
            return 0;
        }
        free(wd);
        return ed_os_fail((int)oe);
    }
    uint8_t *buf = (uint8_t *)malloc(65536);
    if (!buf) {
        CloseHandle(in_h);
        CloseHandle(out_h);
        (void)DeleteFileW(wd);
        free(wd);
        return ed_os_fail(ENOMEM);
    }
    int32_t rc = 0;
    for (;;) {
        DWORD got = 0;
        if (!ReadFile(in_h, buf, 65536u, &got, NULL)) {
            rc = ed_os_fail((int)GetLastError());
            break;
        }
        if (got == 0) break;
        size_t off = 0;
        while (off < (size_t)got) {
            DWORD wrote = 0;
            if (!WriteFile(out_h, buf + off, (DWORD)((size_t)got - off), &wrote, NULL)) {
                rc = ed_os_fail((int)GetLastError());
                break;
            }
            if (wrote == 0) {
                rc = ed_os_fail_msg(EIO, "short write");
                break;
            }
            off += (size_t)wrote;
        }
        if (rc != 0) break;
    }
    free(buf);
    if (!CloseHandle(in_h) && rc == 0) rc = ed_os_fail((int)GetLastError());
    if (!CloseHandle(out_h) && rc == 0) rc = ed_os_fail((int)GetLastError());
    if (rc != 0) {
        (void)DeleteFileW(wd);
        free(wd);
        return -1;
    }
    free(wd);
    return 1;
#else
    char *ss = ed_os_dup_cstr(src, sn);
    if (!ss) return -1;
    char *sd = ed_os_dup_cstr(dst, dn);
    if (!sd) {
        free(ss);
        return -1;
    }
    int in_fd = open(ss, O_RDONLY | O_CLOEXEC);
    int ie = errno;
    free(ss);
    if (in_fd < 0) {
        free(sd);
        return ed_os_fail(ie);
    }
    int out_fd = open(sd, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    int oe = errno;
    if (out_fd < 0) {
        (void)close(in_fd);
        free(sd);
        if (oe == EEXIST) return 0;
        return ed_os_fail(oe);
    }
    uint8_t *buf = (uint8_t *)malloc(65536);
    if (!buf) {
        (void)close(in_fd);
        (void)close(out_fd);
        (void)unlink(sd);
        free(sd);
        return ed_os_fail(ENOMEM);
    }
    int32_t rc = 0;
    for (;;) {
        ssize_t r = read(in_fd, buf, 65536);
        if (r < 0) {
            if (errno == EINTR) continue;
            rc = ed_os_fail(errno);
            break;
        }
        if (r == 0) break;
        rc = ed_os_write_all_fd_posix(out_fd, buf, (size_t)r);
        if (rc != 0) break;
    }
    free(buf);
    if (close(in_fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    if (close(out_fd) != 0 && rc == 0) rc = ed_os_fail(errno);
    if (rc != 0) {
        (void)unlink(sd);
        free(sd);
        return -1;
    }
    free(sd);
    return 1;
#endif
}

int32_t ba_ed_os_mkdir_all(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    int32_t rc = ed_os_win_mkdir_all_w(w);
    free(w);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    size_t len = strlen(s);
    while (len > 1 && s[len - 1] == '/') s[--len] = 0;
    int32_t rc = ed_os_mkdir_all_posix(s);
    free(s);
    return rc;
#endif
}

int32_t ba_ed_os_remove_file_if_exists(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    BOOL ok = DeleteFileW(w);
    DWORD e = GetLastError();
    free(w);
    if (ok) return 1;
    if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return 0;
    return ed_os_fail((int)e);
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int rc = unlink(s);
    int e = errno;
    free(s);
    if (rc == 0) return 1;
    if (e == ENOENT || e == ENOTDIR) return 0;
    return ed_os_fail(e);
#endif
}

int32_t ba_ed_os_remove_dir_all(const uint8_t *path, size_t n) {
#ifdef _WIN32
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    int32_t rc = ed_os_win_remove_tree(w);
    free(w);
    return rc;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    int32_t rc = ed_os_remove_tree_posix(s);
    free(s);
    return rc;
#endif
}

int32_t ba_ed_os_set_mtime_ns(const uint8_t *path, size_t n, int64_t sec, uint32_t nsec) {
    if (nsec >= 1000000000u) return ed_os_fail_msg(EINVAL, "invalid nanosecond value");
#ifdef _WIN32
    if (sec < -11644473600LL) return ed_os_fail_msg(EINVAL, "timestamp before epoch");
    if (sec > INT64_MAX - 11644473600LL) return ed_os_fail_msg(EOVERFLOW, "timestamp overflow");
    uint64_t base_sec = (uint64_t)(sec + 11644473600LL);
    if (base_sec > UINT64_MAX / 10000000ULL) return ed_os_fail_msg(EOVERFLOW, "timestamp overflow");
    uint64_t ticks = base_sec * 10000000ULL;
    uint64_t frac = (uint64_t)(nsec / 100u);
    if (ticks > UINT64_MAX - frac) return ed_os_fail_msg(EOVERFLOW, "timestamp overflow");
    ticks += frac;
    FILETIME ft;
    ft.dwLowDateTime = (DWORD)(ticks & 0xffffffffu);
    ft.dwHighDateTime = (DWORD)(ticks >> 32);
    wchar_t *w = ed_os_utf8_to_wide(path, n);
    if (!w) return -1;
    HANDLE h = CreateFileW(w, GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    DWORD e = GetLastError();
    free(w);
    if (h == INVALID_HANDLE_VALUE) return ed_os_fail((int)e);
    BOOL ok = SetFileTime(h, NULL, NULL, &ft);
    DWORD se = GetLastError();
    CloseHandle(h);
    if (!ok) return ed_os_fail((int)se);
    return 0;
#else
    char *s = ed_os_dup_cstr(path, n);
    if (!s) return -1;
    struct stat st;
    if (stat(s, &st) != 0) {
        int e = errno;
        free(s);
        return ed_os_fail(e);
    }
    struct timespec ts[2];
#ifdef __APPLE__
    ts[0] = st.st_atimespec;
#else
    ts[0] = st.st_atim;
#endif
    ts[1].tv_sec = (time_t)sec;
    ts[1].tv_nsec = (long)nsec;
    int rc = utimensat(AT_FDCWD, s, ts, 0);
    int e = errno;
    free(s);
    if (rc != 0) return ed_os_fail(e);
    return 0;
#endif
}
