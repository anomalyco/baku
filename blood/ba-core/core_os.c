/*
 * Portable C11 OS/GPU shim for pure-Blood ba_core.
 *
 * All exported symbols start with ba_cos_. Linux uses fork/execve for child
 * processes and dlopen("libvulkan.so.1") with hand-declared Vulkan ABI
 * structures for zero-copy GPU leases. macOS uses pure C dlopen/objc_msgSend
 * for Metal shared-memory leases. Windows uses Win32 processes, JobObjects
 * and UTF-8/UTF-16 conversions. No external SDK headers; uses standard OS APIs only.
 */

#if defined(__linux__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#elif defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#elif defined(_WIN32)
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
#endif

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#include <fcntl.h>
#include <io.h>
#include <wchar.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#else
#include <stdatomic.h>
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <poll.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#include <dlfcn.h>
#elif defined(__linux__)
#include <dlfcn.h>
#include <dirent.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#endif
#endif

#ifndef _WIN32
#if !defined(__APPLE__)
extern char **environ;
#endif
#endif

#define BA_COS_PROC_MAGIC 0x434F5350u
#define BA_COS_VK_MAGIC 0x564B4C53u
#define BA_COS_METAL_MAGIC 0x4D544C53u
#define BA_COS_ERR_CAP 1024u
#define BA_COS_UUID_LEN 16u

/* =========================================================================
 * Thread-local error state and runtime-dir override
 * ========================================================================= */
typedef struct ba_cos_thread {
    int32_t error_code;
    char error_text[BA_COS_ERR_CAP];
    uint8_t *runtime_dir;
    size_t runtime_dir_len;
} ba_cos_thread;

static void ba_cos_thread_destroy(ba_cos_thread *t) {
    if (!t) {
        return;
    }
    free(t->runtime_dir);
    t->runtime_dir = NULL;
    t->runtime_dir_len = 0;
    free(t);
}

#ifdef _WIN32
static INIT_ONCE g_cos_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_cos_tls_index = FLS_OUT_OF_INDEXES;

static VOID WINAPI cos_tls_destroy_cb(PVOID raw) {
    ba_cos_thread_destroy((ba_cos_thread *)raw);
}

static BOOL CALLBACK cos_tls_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    g_cos_tls_index = FlsAlloc(cos_tls_destroy_cb);
    return g_cos_tls_index != FLS_OUT_OF_INDEXES ? TRUE : FALSE;
}

static ba_cos_thread *cos_thread_get(int create) {
    if (!InitOnceExecuteOnce(&g_cos_tls_once, cos_tls_init_cb, NULL, NULL)) {
        return NULL;
    }
    ba_cos_thread *t = (ba_cos_thread *)FlsGetValue(g_cos_tls_index);
    if (!t && create) {
        t = (ba_cos_thread *)calloc(1, sizeof(*t));
        if (!t) {
            return NULL;
        }
        if (!FlsSetValue(g_cos_tls_index, t)) {
            free(t);
            return NULL;
        }
    }
    return t;
}
#else
static pthread_key_t g_cos_tls_key;
static pthread_once_t g_cos_tls_once = PTHREAD_ONCE_INIT;

static void cos_tls_destroy_cb(void *raw) {
    ba_cos_thread_destroy((ba_cos_thread *)raw);
}

static void cos_tls_init_cb(void) {
    (void)pthread_key_create(&g_cos_tls_key, cos_tls_destroy_cb);
}

static ba_cos_thread *cos_thread_get(int create) {
    (void)pthread_once(&g_cos_tls_once, cos_tls_init_cb);
    ba_cos_thread *t = (ba_cos_thread *)pthread_getspecific(g_cos_tls_key);
    if (!t && create) {
        t = (ba_cos_thread *)calloc(1, sizeof(*t));
        if (!t) {
            return NULL;
        }
        if (pthread_setspecific(g_cos_tls_key, t) != 0) {
            free(t);
            return NULL;
        }
    }
    return t;
}
#endif

static void cos_clear_error(void) {
    ba_cos_thread *t = cos_thread_get(0);
    if (t) {
        t->error_code = 0;
        t->error_text[0] = '\0';
    }
}

static void cos_set_error(int32_t code, const char *fmt, ...) {
    ba_cos_thread *t = cos_thread_get(1);
    if (!t) {
        return;
    }
    t->error_code = code;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(t->error_text, sizeof(t->error_text), fmt, ap);
    va_end(ap);
}

#ifndef _WIN32
#if defined(__GLIBC__)
static void cos_errno_text(int err, char *buf, size_t cap) {
    char tmp[160];
    char *s = strerror_r(err, tmp, sizeof(tmp));
    (void)snprintf(buf, cap, "%s", s ? s : "system error");
}
#else
static void cos_errno_text(int err, char *buf, size_t cap) {
    char tmp[160];
    int rc = strerror_r(err, tmp, sizeof(tmp));
    if (rc == 0) {
        (void)snprintf(buf, cap, "%s", tmp);
    } else {
        (void)snprintf(buf, cap, "error %d", err);
    }
}
#endif

static void cos_set_os_error(int err, const char *what) {
    char text[160];
    cos_errno_text(err ? err : errno, text, sizeof(text));
    cos_set_error(err ? err : errno, "%s: %s", what, text);
}
#endif

#ifdef _WIN32
static void cos_wide_to_utf8_alloc(const wchar_t *w, int wlen, char **out);

static void cos_set_win_error_extra(DWORD err, const char *what) {
    wchar_t *wbuf = NULL;
    DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                 FORMAT_MESSAGE_IGNORE_INSERTS,
                             NULL, err, 0, (LPWSTR)&wbuf, 0, NULL);
    if (n > 0 && wbuf) {
        while (n > 0 && (wbuf[n - 1] == L'\r' || wbuf[n - 1] == L'\n' ||
                         wbuf[n - 1] == L' ' || wbuf[n - 1] == L'.')) {
            wbuf[--n] = L'\0';
        }
        char *utf8 = NULL;
        cos_wide_to_utf8_alloc(wbuf, (int)n, &utf8);
        LocalFree(wbuf);
        if (utf8) {
            cos_set_error((int32_t)err, "%s: %s", what, utf8);
            free(utf8);
            return;
        }
    } else if (wbuf) {
        LocalFree(wbuf);
    }
    cos_set_error((int32_t)err, "%s: error %lu", what, (unsigned long)err);
}

static void cos_set_win_error(const char *what) {
    cos_set_win_error_extra(GetLastError(), what);
}
#endif

int32_t ba_cos_last_error(void) {
    ba_cos_thread *t = cos_thread_get(0);
    return t ? t->error_code : 0;
}

uint64_t ba_cos_error_len(void) {
    ba_cos_thread *t = cos_thread_get(0);
    return t ? (uint64_t)strlen(t->error_text) : 0u;
}

uint64_t ba_cos_error_copy(uint8_t *dst, size_t dst_len) {
    ba_cos_thread *t = cos_thread_get(0);
    if (!t) {
        return 0u;
    }
    size_t n = strlen(t->error_text);
    if (dst && dst_len > 0) {
        size_t copy = n < dst_len ? n : dst_len;
        if (copy > 0) {
            memcpy(dst, t->error_text, copy);
        }
    }
    return (uint64_t)n;
}

void ba_cos_error_clear(void) {
    cos_clear_error();
}

/* =========================================================================
 * Mutex, atomics, byte buffer
 * ========================================================================= */
#ifdef _WIN32
typedef SRWLOCK ba_cos_mutex;
#define BA_COS_MUTEX_INIT SRWLOCK_INIT
static void cos_mutex_init(ba_cos_mutex *m) { InitializeSRWLock(m); }
static void cos_mutex_lock(ba_cos_mutex *m) { AcquireSRWLockExclusive(m); }
static void cos_mutex_unlock(ba_cos_mutex *m) { ReleaseSRWLockExclusive(m); }
static void cos_mutex_destroy(ba_cos_mutex *m) { (void)m; }
#else
typedef pthread_mutex_t ba_cos_mutex;
#define BA_COS_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
static void cos_mutex_init(ba_cos_mutex *m) { (void)pthread_mutex_init(m, NULL); }
static void cos_mutex_lock(ba_cos_mutex *m) { (void)pthread_mutex_lock(m); }
static void cos_mutex_unlock(ba_cos_mutex *m) { (void)pthread_mutex_unlock(m); }
static void cos_mutex_destroy(ba_cos_mutex *m) { (void)pthread_mutex_destroy(m); }
#endif

#ifdef _WIN32
static uint64_t cos_load_acquire_u64(const void *p) {
#if defined(__clang__) || defined(__GNUC__)
    return __atomic_load_n((const uint64_t *)p, __ATOMIC_ACQUIRE);
#else
    uintptr_t addr = (uintptr_t)p;
    if ((addr & 7u) != 0u) {
        return 0u;
    }
    uint64_t v = *(const volatile uint64_t *)addr;
#if defined(_M_ARM64) || defined(_M_ARM64EC)
    __dmb(_ARM64_BARRIER_ISHLD);
#endif
    _ReadWriteBarrier();
    return v;
#endif
}
static void cos_fence_seq_cst(void) { MemoryBarrier(); }
#else
static uint64_t cos_load_acquire_u64(const void *p) {
    const _Atomic uint64_t *a = (const _Atomic uint64_t *)p;
    return atomic_load_explicit(a, memory_order_acquire);
}
static void cos_fence_seq_cst(void) { atomic_thread_fence(memory_order_seq_cst); }
#endif

typedef struct ba_cos_bytes {
    uint8_t *data;
    size_t len;
    size_t cap;
} ba_cos_bytes;

static void cos_bytes_free(ba_cos_bytes *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static int cos_bytes_reserve(ba_cos_bytes *b, size_t add) {
    if (add > SIZE_MAX - b->len) {
        return -1;
    }
    size_t need = b->len + add;
    if (need <= b->cap) {
        return 0;
    }
    size_t cap = b->cap ? b->cap : 256u;
    while (cap < need) {
        if (cap > SIZE_MAX / 2u) {
            cap = need;
            break;
        }
        cap *= 2u;
    }
    uint8_t *grown = (uint8_t *)realloc(b->data, cap);
    if (!grown) {
        return -1;
    }
    b->data = grown;
    b->cap = cap;
    return 0;
}

static int cos_bytes_append(ba_cos_bytes *b, const void *src, size_t n) {
    if (n == 0) {
        return 0;
    }
    if (!src) {
        return -1;
    }
    if (cos_bytes_reserve(b, n) != 0) {
        return -1;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

/* =========================================================================
 * Global owned-buffer handle table (ba_cos_buf_*)
 * ========================================================================= */
typedef struct ba_cos_buf_slot {
    uint64_t handle;
    uint8_t *data;
    size_t len;
} ba_cos_buf_slot;

static ba_cos_mutex g_cos_buf_mutex = BA_COS_MUTEX_INIT;
static ba_cos_buf_slot *g_cos_bufs = NULL;
static size_t g_cos_bufs_len = 0u;
static size_t g_cos_bufs_cap = 0u;
static uint64_t g_cos_next_buf_handle = 1u;

static uint64_t cos_buf_register_take(uint8_t *data, size_t len) {
    cos_mutex_lock(&g_cos_buf_mutex);
    if (g_cos_bufs_len == g_cos_bufs_cap) {
        size_t next = g_cos_bufs_cap ? g_cos_bufs_cap * 2u : 32u;
        if (next < g_cos_bufs_cap || next > SIZE_MAX / sizeof(ba_cos_buf_slot)) {
            cos_mutex_unlock(&g_cos_buf_mutex);
            free(data);
            cos_set_error(ENOMEM, "buffer handle table overflow");
            return 0u;
        }
        ba_cos_buf_slot *grown = (ba_cos_buf_slot *)realloc(g_cos_bufs, next * sizeof(ba_cos_buf_slot));
        if (!grown) {
            cos_mutex_unlock(&g_cos_buf_mutex);
            free(data);
            cos_set_error(ENOMEM, "buffer handle table allocation failed");
            return 0u;
        }
        g_cos_bufs = grown;
        g_cos_bufs_cap = next;
    }
    uint64_t handle = g_cos_next_buf_handle++;
    if (handle == 0u) {
        handle = g_cos_next_buf_handle++;
    }
    g_cos_bufs[g_cos_bufs_len].handle = handle;
    g_cos_bufs[g_cos_bufs_len].data = data;
    g_cos_bufs[g_cos_bufs_len].len = len;
    g_cos_bufs_len++;
    cos_mutex_unlock(&g_cos_buf_mutex);
    return handle;
}

static uint64_t cos_buf_register_copy(const void *src, size_t len) {
    uint8_t *copy = NULL;
    if (len > 0) {
        if (!src) {
            cos_set_error(EINVAL, "buffer copy from null source");
            return 0u;
        }
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            cos_set_error(ENOMEM, "buffer copy allocation failed");
            return 0u;
        }
        memcpy(copy, src, len);
    }
    return cos_buf_register_take(copy, len);
}

int32_t ba_cos_buf_copy_free(uint64_t handle, uint8_t *dst, size_t dst_len) {
    if (handle == 0u) {
        cos_set_error(EINVAL, "invalid buffer handle");
        return -1;
    }
    cos_mutex_lock(&g_cos_buf_mutex);
    size_t found = g_cos_bufs_len;
    for (size_t i = 0; i < g_cos_bufs_len; i++) {
        if (g_cos_bufs[i].handle == handle) {
            found = i;
            break;
        }
    }
    if (found == g_cos_bufs_len) {
        cos_mutex_unlock(&g_cos_buf_mutex);
        cos_set_error(EINVAL, "unknown buffer handle");
        return -1;
    }
    ba_cos_buf_slot slot = g_cos_bufs[found];
    if (slot.len > 0 && (!dst || dst_len < slot.len)) {
        cos_mutex_unlock(&g_cos_buf_mutex);
        cos_set_error(ERANGE, "buffer copy target too small");
        return -1;
    }
    if (slot.len > 0) {
        memcpy(dst, slot.data, slot.len);
    }
    g_cos_bufs[found] = g_cos_bufs[g_cos_bufs_len - 1u];
    g_cos_bufs_len--;
    cos_mutex_unlock(&g_cos_buf_mutex);
    free(slot.data);
    return 0;
}

uint64_t ba_cos_buf_len(uint64_t handle) {
    if (handle == 0u) {
        return 0u;
    }
    cos_mutex_lock(&g_cos_buf_mutex);
    uint64_t len = 0u;
    int found = 0;
    for (size_t i = 0; i < g_cos_bufs_len; i++) {
        if (g_cos_bufs[i].handle == handle) {
            len = (uint64_t)g_cos_bufs[i].len;
            found = 1;
            break;
        }
    }
    cos_mutex_unlock(&g_cos_buf_mutex);
    if (!found) {
        cos_set_error(EINVAL, "unknown buffer handle");
        return 0u;
    }
    return len;
}

void ba_cos_buf_free(uint64_t handle) {
    if (handle == 0u) {
        return;
    }
    cos_mutex_lock(&g_cos_buf_mutex);
    size_t found = g_cos_bufs_len;
    for (size_t i = 0; i < g_cos_bufs_len; i++) {
        if (g_cos_bufs[i].handle == handle) {
            found = i;
            break;
        }
    }
    uint8_t *data = NULL;
    if (found < g_cos_bufs_len) {
        data = g_cos_bufs[found].data;
        g_cos_bufs[found] = g_cos_bufs[g_cos_bufs_len - 1u];
        g_cos_bufs_len--;
    }
    cos_mutex_unlock(&g_cos_buf_mutex);
    free(data);
}

/* =========================================================================
 * Path / UTF-8 / UTF-16 helpers and little-endian codecs
 * ========================================================================= */
static uint32_t cos_le_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t cos_le_u64(const uint8_t *p) {
    return (uint64_t)cos_le_u32(p) | ((uint64_t)cos_le_u32(p + 4) << 32);
}

static double cos_le_f64(const uint8_t *p) {
    uint64_t bits = cos_le_u64(p);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int cos_is_finite_f32(float v) {
    return (v == v) && (v <= 3.402823466e38f) && (v >= -3.402823466e38f);
}

static int cos_is_finite_f64(double v) {
    return (v == v) && (v <= 1.7976931348623157e308) && (v >= -1.7976931348623157e308);
}

#ifndef _WIN32
static int cos_path_to_cstr(const uint8_t *path, size_t path_len, char **out) {
    if (!out) {
        return -1;
    }
    *out = NULL;
    if (!path || path_len == 0u || path_len == SIZE_MAX) {
        cos_set_error(EINVAL, "invalid path");
        return -1;
    }
    if (memchr(path, 0, path_len) != NULL) {
        cos_set_error(EINVAL, "path contains NUL");
        return -1;
    }
    char *s = (char *)malloc(path_len + 1u);
    if (!s) {
        cos_set_error(ENOMEM, "path allocation failed");
        return -1;
    }
    memcpy(s, path, path_len);
    s[path_len] = '\0';
    *out = s;
    return 0;
}
#endif

#ifdef _WIN32
static int cos_utf8_to_wide(const uint8_t *src, size_t len, wchar_t **out) {
    if (!out) {
        return -1;
    }
    *out = NULL;
    if (len > 0u && !src) {
        cos_set_error(EINVAL, "invalid UTF-8 string");
        return -1;
    }
    if (len > 0u && memchr(src, 0, len) != NULL) {
        cos_set_error(EINVAL, "UTF-8 string contains NUL");
        return -1;
    }
    if (len > (size_t)INT32_MAX) {
        cos_set_error(EOVERFLOW, "UTF-8 string too long");
        return -1;
    }
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                   len ? (const char *)src : "", (int)len, NULL, 0);
    if (wlen <= 0) {
        cos_set_win_error("MultiByteToWideChar");
        return -1;
    }
    wchar_t *w = (wchar_t *)malloc(((size_t)wlen + 1u) * sizeof(wchar_t));
    if (!w) {
        cos_set_error(ENOMEM, "wide string allocation failed");
        return -1;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                            len ? (const char *)src : "", (int)len, w, wlen) != wlen) {
        cos_set_win_error("MultiByteToWideChar");
        free(w);
        return -1;
    }
    w[wlen] = L'\0';
    *out = w;
    return 0;
}

static void cos_wide_to_utf8_alloc(const wchar_t *w, int wlen, char **out) {
    *out = NULL;
    if (!w || wlen < 0) {
        return;
    }
    int need = WideCharToMultiByte(CP_UTF8, 0, w, wlen, NULL, 0, NULL, NULL);
    if (need < 0) {
        return;
    }
    char *s = (char *)malloc((size_t)need + 1u);
    if (!s) {
        return;
    }
    if (need > 0 && WideCharToMultiByte(CP_UTF8, 0, w, wlen, s, need, NULL, NULL) != need) {
        free(s);
        return;
    }
    s[need] = '\0';
    *out = s;
}
#endif

/* =========================================================================
 * Shared-memory frame reader (cycles_live.rs layout)
 * ========================================================================= */
#ifndef _WIN32
static int cos_file_read_at_posix(int fd, uint64_t off, uint8_t *dst, size_t len) {
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (r == 0) {
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}
#endif

#ifdef _WIN32
static int cos_win_read_at(HANDLE file, uint64_t off, uint8_t *dst, size_t len) {
    LARGE_INTEGER pos;
    pos.QuadPart = (LONGLONG)off;
    if (!SetFilePointerEx(file, pos, NULL, FILE_BEGIN)) {
        return -1;
    }
    size_t done = 0u;
    while (done < len) {
        DWORD got = 0;
        DWORD chunk = (DWORD)((len - done) > 0x40000000u ? 0x40000000u : (len - done));
        if (!ReadFile(file, dst + done, chunk, &got, NULL)) {
            return -1;
        }
        if (got == 0) {
            return -1;
        }
        done += (size_t)got;
    }
    return 0;
}
#endif

int32_t ba_cos_shm_read_frame(const uint8_t *path, size_t path_len,
                              uint64_t expected_seq, uint32_t width, uint32_t height,
                              int32_t want_linear,
                              uint8_t *out_hdr64, size_t hdr_len,
                              uint8_t *out_rgba8, size_t rgba8_len,
                              uint8_t *out_linear, size_t linear_len) {
    cos_clear_error();
    if (!path || path_len == 0u) {
        cos_set_error(EINVAL, "invalid shm path");
        return -1;
    }
    uint64_t pixels = (uint64_t)width * (uint64_t)height;
    if (pixels > (UINT64_MAX - 64u) / 20u) {
        cos_set_error(EOVERFLOW, "shm frame size overflow");
        return -1;
    }
    uint64_t expected = 64u + pixels * 20u;
    if (expected > (uint64_t)SIZE_MAX) {
        cos_set_error(EOVERFLOW, "shm frame exceeds address space");
        return -1;
    }
    uint64_t rgba_bytes = pixels * 4u;
    uint64_t linear_bytes = pixels * 16u;
    if (hdr_len != 64u) {
        cos_set_error(EINVAL, "shm header buffer must be 64 bytes");
        return -2;
    }
    if ((uint64_t)rgba8_len != rgba_bytes) {
        cos_set_error(EINVAL, "shm rgba buffer size mismatch");
        return -2;
    }
    if (want_linear) {
        if ((uint64_t)linear_len != linear_bytes) {
            cos_set_error(EINVAL, "shm linear buffer size mismatch");
            return -2;
        }
        if (linear_bytes > 0u && !out_linear) {
            cos_set_error(EINVAL, "shm linear buffer is null");
            return -1;
        }
    }
    if (!out_hdr64) {
        cos_set_error(EINVAL, "shm header buffer is null");
        return -1;
    }
    if (rgba_bytes > 0u && !out_rgba8) {
        cos_set_error(EINVAL, "shm rgba buffer is null");
        return -1;
    }

#ifdef _WIN32
    wchar_t *wpath = NULL;
    if (cos_utf8_to_wide(path, path_len, &wpath) != 0) {
        return -1;
    }
    HANDLE file = CreateFileW(wpath, GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wpath);
    if (file == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND ||
            err == ERROR_INVALID_NAME) {
            cos_set_error(ENOENT, "shm frame not found");
            return 2;
        }
        cos_set_win_error_extra(err, "open shm frame");
        return -3;
    }
    LARGE_INTEGER fsize;
    if (!GetFileSizeEx(file, &fsize)) {
        cos_set_win_error("shm frame size");
        CloseHandle(file);
        return -3;
    }
    if ((uint64_t)fsize.QuadPart != expected) {
        cos_set_error(EINVAL, "shm frame size mismatch");
        CloseHandle(file);
        return -2;
    }
    HANDLE map = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 8, NULL);
    if (!map) {
        cos_set_win_error("map shm sequence");
        CloseHandle(file);
        return -3;
    }
    const void *seq_view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 8);
    CloseHandle(map);
    if (!seq_view) {
        cos_set_win_error("view shm sequence");
        CloseHandle(file);
        return -3;
    }
    if (((uintptr_t)seq_view & 7u) != 0u) {
        UnmapViewOfFile(seq_view);
        CloseHandle(file);
        cos_set_error(EIO, "shm sequence view is misaligned");
        return -3;
    }
    uint64_t first = cos_load_acquire_u64(seq_view);
    if (first != expected_seq) {
        UnmapViewOfFile(seq_view);
        CloseHandle(file);
        return 1;
    }
    int read_failed = cos_win_read_at(file, 0u, out_hdr64, 64u) != 0;
    if (!read_failed && rgba_bytes > 0u) {
        read_failed = cos_win_read_at(file, 64u, out_rgba8, (size_t)rgba_bytes) != 0;
    }
    if (!read_failed && want_linear && linear_bytes > 0u) {
        read_failed = cos_win_read_at(file, 64u + rgba_bytes, out_linear,
                                      (size_t)linear_bytes) != 0;
    }
    if (read_failed) {
        UnmapViewOfFile(seq_view);
        CloseHandle(file);
        cos_set_error(EIO, "read shm frame failed");
        return -3;
    }
    cos_fence_seq_cst();
    uint64_t second = cos_load_acquire_u64(seq_view);
    UnmapViewOfFile(seq_view);
    CloseHandle(file);
    if (second != first) {
        return 1;
    }
#else
    char *cpath = NULL;
    if (cos_path_to_cstr(path, path_len, &cpath) != 0) {
        return -1;
    }
    int fd = open(cpath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        free(cpath);
        if (e == ENOENT || e == ENOTDIR) {
            cos_set_error(ENOENT, "shm frame not found");
            return 2;
        }
        cos_set_os_error(e, "open shm frame");
        return -3;
    }
    free(cpath);
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        cos_set_os_error(e, "stat shm frame");
        return -3;
    }
    if ((uint64_t)st.st_size != expected) {
        close(fd);
        cos_set_error(EINVAL, "shm frame size mismatch");
        return -2;
    }
    void *seq_map = mmap(NULL, 8u, PROT_READ, MAP_SHARED, fd, 0);
    if (seq_map == MAP_FAILED) {
        int e = errno;
        close(fd);
        cos_set_os_error(e, "map shm sequence");
        return -3;
    }
    if (((uintptr_t)seq_map & 7u) != 0u) {
        munmap(seq_map, 8u);
        close(fd);
        cos_set_error(EIO, "shm sequence mapping is misaligned");
        return -3;
    }
    uint64_t first = cos_load_acquire_u64(seq_map);
    if (first != expected_seq) {
        munmap(seq_map, 8u);
        close(fd);
        return 1;
    }
    int io_fail = 0;
    if (cos_file_read_at_posix(fd, 0u, out_hdr64, 64u) != 0) {
        io_fail = 1;
    }
    if (!io_fail && rgba_bytes > 0u &&
        cos_file_read_at_posix(fd, 64u, out_rgba8, (size_t)rgba_bytes) != 0) {
        io_fail = 1;
    }
    if (!io_fail && want_linear && linear_bytes > 0u &&
        cos_file_read_at_posix(fd, 64u + rgba_bytes, out_linear, (size_t)linear_bytes) != 0) {
        io_fail = 1;
    }
    if (io_fail) {
        munmap(seq_map, 8u);
        close(fd);
        cos_set_error(EIO, "read shm frame failed");
        return -3;
    }
    cos_fence_seq_cst();
    uint64_t second = cos_load_acquire_u64(seq_map);
    munmap(seq_map, 8u);
    close(fd);
    if (second != first) {
        return 1;
    }
#endif

    if (cos_le_u64(out_hdr64) != expected_seq) {
        cos_set_error(EINVAL, "shm frame_seq mismatch");
        return -1;
    }
    if (cos_le_u32(out_hdr64 + 20u) != width || cos_le_u32(out_hdr64 + 24u) != height) {
        cos_set_error(EINVAL, "shm dimensions mismatch");
        return -1;
    }
    if (cos_le_u32(out_hdr64 + 28u) > 1u) {
        cos_set_error(EINVAL, "shm denoised flag invalid");
        return -1;
    }
    double elapsed = cos_le_f64(out_hdr64 + 32u);
    if (!cos_is_finite_f64(elapsed) || elapsed < 0.0) {
        cos_set_error(EINVAL, "shm elapsed_ms invalid");
        return -1;
    }
    if (want_linear && linear_bytes > 0u) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        for (uint64_t i = 0u; i < pixels * 4u; i++) {
            uint8_t *p = out_linear + i * 4u;
            uint8_t t0 = p[0], t1 = p[1];
            p[0] = p[3];
            p[3] = t0;
            p[1] = p[2];
            p[2] = t1;
        }
#endif
        for (uint64_t i = 0u; i < pixels * 4u; i++) {
            float v;
            memcpy(&v, out_linear + i * 4u, sizeof(v));
            if (!cos_is_finite_f32(v)) {
                cos_set_error(EINVAL, "shm linear framebuffer contains non-finite value");
                return -1;
            }
        }
    }
    return 0;
}

/* =========================================================================
 * Filesystem / platform helpers
 * ========================================================================= */
#ifndef _WIN32
static int cos_mkdir_one_posix(const char *path) {
    if (mkdir(path, 0700) == 0) {
        return 0;
    }
    if (errno == EEXIST) {
        struct stat st;
        if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
            return 0;
        }
        cos_set_error(EEXIST, "%s: exists and is not a directory", path);
        return -1;
    }
    cos_set_os_error(errno, path);
    return -1;
}

static int cos_mkdir_p_posix(char *path) {
    size_t len = strlen(path);
    if (len == 0u) {
        cos_set_error(EINVAL, "empty directory path");
        return -1;
    }
    for (size_t i = 1u; i < len; i++) {
        if (path[i] == '/') {
            if (path[i - 1] == '/') {
                continue;
            }
            path[i] = '\0';
            int rc = cos_mkdir_one_posix(path);
            path[i] = '/';
            if (rc != 0) {
                return -1;
            }
        }
    }
    return cos_mkdir_one_posix(path);
}

static int cos_mkdir_parents_posix(char *path) {
    char *slash = strrchr(path, '/');
    if (!slash || slash == path) {
        return 0;
    }
    *slash = '\0';
    int rc = cos_mkdir_p_posix(path);
    *slash = '/';
    return rc;
}
#endif

#ifdef _WIN32
static int cos_win_mkdir_piece(wchar_t *w, size_t n) {
    if (n == 0u) {
        return 0;
    }
    if (n == 2u && w[1] == L':') {
        return 0;
    }
    wchar_t saved = w[n];
    w[n] = L'\0';
    if (CreateDirectoryW(w, NULL)) {
        w[n] = saved;
        return 0;
    }
    DWORD err = GetLastError();
    if (err == ERROR_ALREADY_EXISTS) {
        DWORD attrs = GetFileAttributesW(w);
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) {
            w[n] = saved;
            return 0;
        }
    }
    w[n] = saved;
    cos_set_win_error_extra(err, "CreateDirectoryW");
    return -1;
}

static int cos_win_mkdir_p(wchar_t *w) {
    size_t len = wcslen(w);
    if (len == 0u) {
        cos_set_error(EINVAL, "empty directory path");
        return -1;
    }
    size_t sep_runs = 0u;
    for (size_t i = 0u; i < len; i++) {
        if ((w[i] == L'\\' || w[i] == L'/') && i > 0u) {
            if (w[i - 1] == L'\\' || w[i - 1] == L'/') {
                continue;
            }
            sep_runs++;
            wchar_t saved = w[i];
            w[i] = L'\0';
            if (sep_runs == 1u && i == 2u && w[1] == L':') {
                w[i] = saved;
                continue;
            }
            if (w[0] == L'\\' && w[1] == L'\\' && sep_runs <= 2u) {
                w[i] = saved;
                continue;
            }
            if (cos_win_mkdir_piece(w, i) != 0) {
                w[i] = saved;
                return -1;
            }
            w[i] = saved;
        }
    }
    return cos_win_mkdir_piece(w, len);
}

static int cos_win_mkdir_parents(wchar_t *w) {
    size_t len = wcslen(w);
    size_t last = (size_t)-1;
    for (size_t i = 0u; i < len; i++) {
        if (w[i] == L'\\' || w[i] == L'/') {
            last = i;
        }
    }
    if (last == (size_t)-1 || last == 0u) {
        return 0;
    }
    if (last == 2u && w[1] == L':') {
        return 0;
    }
    wchar_t saved = w[last];
    w[last] = L'\0';
    int rc = cos_win_mkdir_p(w);
    w[last] = saved;
    return rc;
}
#endif

int32_t ba_cos_is_executable(const uint8_t *path, size_t path_len) {
    if (!path || path_len == 0u) {
        return 0;
    }
#ifdef _WIN32
    wchar_t *w = NULL;
    if (cos_utf8_to_wide(path, path_len, &w) != 0) {
        return 0;
    }
    DWORD attrs = GetFileAttributesW(w);
    free(w);
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY)) {
        return 0;
    }
    return 1;
#else
    char *p = NULL;
    if (cos_path_to_cstr(path, path_len, &p) != 0) {
        return 0;
    }
    struct stat st;
    int ok = 0;
    if (stat(p, &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0111) != 0) {
        ok = 1;
    }
    free(p);
    return ok;
#endif
}

int32_t ba_cos_write_owner_only(const uint8_t *path, size_t path_len,
                                const uint8_t *data, size_t data_len) {
    cos_clear_error();
    if (!path || path_len == 0u) {
        cos_set_error(EINVAL, "invalid path");
        return -1;
    }
    if (data_len > 0u && !data) {
        cos_set_error(EINVAL, "null write data");
        return -1;
    }
#ifdef _WIN32
    wchar_t *w = NULL;
    if (cos_utf8_to_wide(path, path_len, &w) != 0) {
        return -1;
    }
    HANDLE h = CreateFileW(w, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) {
        cos_set_win_error("create file");
        return -1;
    }
    size_t done = 0u;
    while (done < data_len) {
        DWORD chunk = (DWORD)((data_len - done) > 0x40000000u ? 0x40000000u : (data_len - done));
        DWORD wrote = 0;
        if (!WriteFile(h, data + done, chunk, &wrote, NULL) || wrote == 0) {
            cos_set_win_error("write file");
            CloseHandle(h);
            return -1;
        }
        done += (size_t)wrote;
    }
    CloseHandle(h);
    return 0;
#else
    char *p = NULL;
    if (cos_path_to_cstr(path, path_len, &p) != 0) {
        return -1;
    }
    int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        int e = errno;
        free(p);
        cos_set_os_error(e, "open file");
        return -1;
    }
    (void)fchmod(fd, 0600);
    size_t done = 0u;
    while (done < data_len) {
        ssize_t w = write(fd, data + done, data_len - done);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            int e = errno;
            close(fd);
            free(p);
            cos_set_os_error(e, "write file");
            return -1;
        }
        if (w == 0) {
            close(fd);
            free(p);
            cos_set_error(EIO, "write file: short write");
            return -1;
        }
        done += (size_t)w;
    }
    int rc = close(fd);
    if (rc != 0) {
        int e = errno;
        free(p);
        cos_set_os_error(e, "close file");
        return -1;
    }
    free(p);
    return 0;
#endif
}

int32_t ba_cos_mkdir_owner_only(const uint8_t *path, size_t path_len) {
    cos_clear_error();
    if (!path || path_len == 0u) {
        cos_set_error(EINVAL, "invalid directory path");
        return -1;
    }
#ifdef _WIN32
    wchar_t *w = NULL;
    if (cos_utf8_to_wide(path, path_len, &w) != 0) {
        return -1;
    }
    int rc = cos_win_mkdir_p(w);
    free(w);
    return rc;
#else
    char *p = NULL;
    if (cos_path_to_cstr(path, path_len, &p) != 0) {
        return -1;
    }
    int rc = cos_mkdir_p_posix(p);
    free(p);
    return rc;
#endif
}

int32_t ba_cos_replace_file(const uint8_t *from, size_t from_len,
                            const uint8_t *to, size_t to_len) {
    cos_clear_error();
    if (!from || from_len == 0u || !to || to_len == 0u) {
        cos_set_error(EINVAL, "invalid replace paths");
        return -1;
    }
#ifdef _WIN32
    wchar_t *wf = NULL, *wt = NULL;
    if (cos_utf8_to_wide(from, from_len, &wf) != 0) {
        return -1;
    }
    if (cos_utf8_to_wide(to, to_len, &wt) != 0) {
        free(wf);
        return -1;
    }
    for (int attempt = 0; attempt < 5; attempt++) {
        if (MoveFileExW(wf, wt, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            free(wf);
            free(wt);
            return 0;
        }
        DWORD err = GetLastError();
        if (attempt < 4 && (err == 5u || err == 32u || err == 33u)) {
            Sleep((DWORD)(10u << attempt));
            continue;
        }
        cos_set_win_error_extra(err, "MoveFileExW");
        free(wf);
        free(wt);
        return -1;
    }
    free(wf);
    free(wt);
    return -1;
#else
    char *cf = NULL, *ct = NULL;
    if (cos_path_to_cstr(from, from_len, &cf) != 0) {
        return -1;
    }
    if (cos_path_to_cstr(to, to_len, &ct) != 0) {
        free(cf);
        return -1;
    }
    if (rename(cf, ct) != 0) {
        int e = errno;
        free(cf);
        free(ct);
        cos_set_os_error(e, "rename");
        return -1;
    }
    free(cf);
    free(ct);
    return 0;
#endif
}

#ifdef _WIN32
static int cos_fill_random(uint8_t *buf, size_t len) {
    if (len == 0u) {
        return 0;
    }
    while (len > 0u) {
        ULONG chunk = (ULONG)(len > 0xFFFFFFFFu ? 0xFFFFFFFFu : len);
        NTSTATUS st = BCryptGenRandom(NULL, buf, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        if (st != 0) {
            cos_set_error(EIO, "BCryptGenRandom failed");
            return -1;
        }
        buf += chunk;
        len -= chunk;
    }
    return 0;
}
#else
static int cos_fill_random(uint8_t *buf, size_t len) {
    if (len == 0u) {
        return 0;
    }
#if defined(__APPLE__)
    arc4random_buf(buf, len);
    return 0;
#else
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        cos_set_os_error(errno, "open /dev/urandom");
        return -1;
    }
    size_t done = 0u;
    while (done < len) {
        ssize_t r = read(fd, buf + done, len - done);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            int e = errno;
            close(fd);
            cos_set_os_error(e, "read /dev/urandom");
            return -1;
        }
        if (r == 0) {
            close(fd);
            cos_set_error(EIO, "short read from /dev/urandom");
            return -1;
        }
        done += (size_t)r;
    }
    close(fd);
    return 0;
#endif
}
#endif

int64_t ba_cos_mkdtemp(const uint8_t *prefix, size_t prefix_len,
                       uint8_t *out, size_t out_cap) {
    cos_clear_error();
    if (!prefix || prefix_len == 0u || memchr(prefix, 0, prefix_len) != NULL) {
        cos_set_error(EINVAL, "invalid mkdtemp prefix");
        return -1;
    }
    if (prefix_len > SIZE_MAX - 6u) {
        cos_set_error(EOVERFLOW, "mkdtemp prefix overflow");
        return -1;
    }
    size_t total = prefix_len + 6u;
    if (!out || out_cap < total) {
        cos_set_error(ERANGE, "mkdtemp output buffer too small");
        return -1;
    }
    static const char alphabet[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    uint8_t *candidate = (uint8_t *)malloc(total + 1u);
    if (!candidate) {
        cos_set_error(ENOMEM, "mkdtemp allocation failed");
        return -1;
    }
    memcpy(candidate, prefix, prefix_len);
    for (;;) {
        uint8_t rnd[6];
        if (cos_fill_random(rnd, sizeof(rnd)) != 0) {
            free(candidate);
            return -1;
        }
        for (size_t i = 0u; i < 6u; i++) {
            candidate[prefix_len + i] = (uint8_t)alphabet[rnd[i] % 62u];
        }
#ifdef _WIN32
        wchar_t *w = NULL;
        if (cos_utf8_to_wide(candidate, total, &w) != 0) {
            free(candidate);
            return -1;
        }
        if (CreateDirectoryW(w, NULL)) {
            free(w);
            memcpy(out, candidate, total);
            free(candidate);
            return (int64_t)total;
        }
        DWORD err = GetLastError();
        free(w);
        if (err == ERROR_ALREADY_EXISTS) {
            continue;
        }
        cos_set_win_error_extra(err, "CreateDirectoryW");
        free(candidate);
        return -1;
#else
        candidate[total] = '\0';
        if (mkdir((const char *)candidate, 0700) == 0) {
            memcpy(out, candidate, total);
            free(candidate);
            return (int64_t)total;
        }
        if (errno == EEXIST) {
            continue;
        }
        int e = errno;
        free(candidate);
        cos_set_os_error(e, "mkdir temp directory");
        return -1;
#endif
    }
}

int32_t ba_cos_usable_device_node(const uint8_t *path, size_t path_len,
                                  uint32_t major_no, uint32_t minor_no) {
    cos_clear_error();
#if defined(__linux__)
    if (!path || path_len == 0u) {
        cos_set_error(EINVAL, "invalid device path");
        return 0;
    }
    char *p = NULL;
    if (cos_path_to_cstr(path, path_len, &p) != 0) {
        return 0;
    }
    struct stat st;
    int ok = 0;
    if (lstat(p, &st) == 0 && S_ISCHR(st.st_mode) &&
        major(st.st_rdev) == (unsigned int)major_no &&
        minor(st.st_rdev) == (unsigned int)minor_no) {
        int fd = open(p, O_RDWR | O_NOFOLLOW | O_NOCTTY | O_CLOEXEC);
        if (fd >= 0) {
            struct stat fst;
            if (fstat(fd, &fst) == 0 && S_ISCHR(fst.st_mode) &&
                major(fst.st_rdev) == (unsigned int)major_no &&
                minor(fst.st_rdev) == (unsigned int)minor_no) {
                ok = 1;
            }
            close(fd);
        }
    }
    free(p);
    return ok;
#else
    (void)path;
    (void)path_len;
    (void)major_no;
    (void)minor_no;
    return 0;
#endif
}

int32_t ba_cos_file_mtime_size(const uint8_t *path, size_t path_len,
                               uint64_t *out_mtime_ns, uint64_t *out_size) {
    cos_clear_error();
    if (!path || path_len == 0u || (!out_mtime_ns && !out_size)) {
        cos_set_error(EINVAL, "invalid file_mtime_size arguments");
        return -1;
    }
#ifdef _WIN32
    wchar_t *w = NULL;
    if (cos_utf8_to_wide(path, path_len, &w) != 0) {
        return -1;
    }
    WIN32_FILE_ATTRIBUTE_DATA data;
    memset(&data, 0, sizeof(data));
    if (!GetFileAttributesExW(w, GetFileExInfoStandard, &data)) {
        cos_set_win_error("GetFileAttributesExW");
        free(w);
        return -1;
    }
    free(w);
    if (out_size) {
        *out_size = ((uint64_t)data.nFileSizeHigh << 32) | (uint64_t)data.nFileSizeLow;
    }
    if (out_mtime_ns) {
        uint64_t ticks = ((uint64_t)data.ftLastWriteTime.dwHighDateTime << 32) |
                         (uint64_t)data.ftLastWriteTime.dwLowDateTime;
        const uint64_t epoch = 116444736000000000ULL;
        *out_mtime_ns = ticks > epoch ? (ticks - epoch) * 100ULL : 0ULL;
    }
    return 0;
#else
    char *p = NULL;
    if (cos_path_to_cstr(path, path_len, &p) != 0) {
        return -1;
    }
    struct stat st;
    if (stat(p, &st) != 0) {
        int e = errno;
        free(p);
        cos_set_os_error(e, "stat");
        return -1;
    }
    free(p);
    if (out_size) {
        *out_size = st.st_size > 0 ? (uint64_t)st.st_size : 0ULL;
    }
    if (out_mtime_ns) {
#if defined(__APPLE__)
        int64_t sec = (int64_t)st.st_mtimespec.tv_sec;
        long nsec = st.st_mtimespec.tv_nsec;
#else
        int64_t sec = (int64_t)st.st_mtim.tv_sec;
        long nsec = st.st_mtim.tv_nsec;
#endif
        if (sec < 0 || nsec < 0) {
            *out_mtime_ns = 0ULL;
        } else {
            *out_mtime_ns = (uint64_t)sec * 1000000000ULL + (uint64_t)nsec;
        }
    }
    return 0;
#endif
}

uint64_t ba_cos_pid(void) {
#ifdef _WIN32
    return (uint64_t)GetCurrentProcessId();
#else
    return (uint64_t)getpid();
#endif
}

void ba_cos_sleep_ms(uint64_t ms) {
    if (ms == 0u) {
        return;
    }
#ifdef _WIN32
    uint64_t remaining = ms;
    while (remaining > 0u) {
        DWORD chunk = (DWORD)(remaining > 0xFFFFFFFFu ? 0xFFFFFFFFu : remaining);
        Sleep(chunk);
        remaining -= (uint64_t)chunk;
    }
#else
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    while (nanosleep(&ts, &ts) != 0) {
        if (errno != EINTR) {
            break;
        }
    }
#endif
}

#ifdef _WIN32
static INIT_ONCE g_cos_qpc_once = INIT_ONCE_STATIC_INIT;
static uint64_t g_cos_qpc_freq = 0;

static BOOL CALLBACK cos_qpc_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    LARGE_INTEGER freq;
    if (QueryPerformanceFrequency(&freq) && freq.QuadPart > 0) {
        g_cos_qpc_freq = (uint64_t)freq.QuadPart;
    }
    return TRUE;
}
#endif

uint64_t ba_cos_monotonic_ns(void) {
#ifdef _WIN32
    (void)InitOnceExecuteOnce(&g_cos_qpc_once, cos_qpc_init_cb, NULL, NULL);
    uint64_t f = g_cos_qpc_freq;
    if (f == 0u) {
        return 0u;
    }
    LARGE_INTEGER counter;
    if (!QueryPerformanceCounter(&counter)) {
        return 0u;
    }
    uint64_t c = (uint64_t)counter.QuadPart;
    uint64_t whole = c / f;
    uint64_t rem = c % f;
    return whole * 1000000000ULL + (rem * 1000000000ULL) / f;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

uint64_t ba_cos_unix_ns(void) {
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    const uint64_t epoch = 116444736000000000ULL;
    return ticks > epoch ? (ticks - epoch) * 100ULL : 0ULL;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

int32_t ba_cos_host_arch(void) {
#if defined(__x86_64__) || defined(__amd64__) || defined(_M_X64)
    return 1;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return 2;
#else
    return 0;
#endif
}

/* =========================================================================
 * Control-plane hook
 * ========================================================================= */
typedef void (*ba_cos_write_out_fn)(uint64_t write_ctx, const uint8_t *ptr, size_t len);
typedef int32_t (*ba_cos_cp_hook_fn)(uint64_t ctx, uint32_t op, const uint8_t *in_ptr,
                                     size_t in_len, ba_cos_write_out_fn write_out,
                                     uint64_t write_ctx);

static ba_cos_mutex g_cos_hook_mutex = BA_COS_MUTEX_INIT;
static uint64_t g_cos_hook_cb = 0u;
static uint64_t g_cos_hook_ctx = 0u;

void ba_cos_cp_hook_install(uint64_t cb, uint64_t ctx) {
    cos_mutex_lock(&g_cos_hook_mutex);
    g_cos_hook_cb = cb;
    g_cos_hook_ctx = ctx;
    cos_mutex_unlock(&g_cos_hook_mutex);
}

int32_t ba_cos_cp_hook_is_installed(void) {
    cos_mutex_lock(&g_cos_hook_mutex);
    int32_t installed = g_cos_hook_cb != 0u ? 1 : 0;
    cos_mutex_unlock(&g_cos_hook_mutex);
    return installed;
}

typedef struct ba_cos_cp_collector {
    ba_cos_bytes buf;
    int failed;
} ba_cos_cp_collector;

static void cos_cp_write_out(uint64_t write_ctx, const uint8_t *ptr, size_t len) {
    if (write_ctx == 0u || len == 0u || !ptr) {
        return;
    }
    ba_cos_cp_collector *c = (ba_cos_cp_collector *)(uintptr_t)write_ctx;
    if (c->failed) {
        return;
    }
    if (cos_bytes_append(&c->buf, ptr, len) != 0) {
        c->failed = 1;
    }
}

int32_t ba_cos_cp_hook_call(uint32_t op, const uint8_t *in_ptr, size_t in_len,
                            uint64_t *out_buf, uint64_t *out_len, int32_t *out_rc) {
    cos_clear_error();
    if (!out_buf || !out_len || !out_rc) {
        cos_set_error(EINVAL, "invalid cp_hook output arguments");
        return -1;
    }
    *out_buf = 0u;
    *out_len = 0u;
    *out_rc = 0;
    if (in_len > 0u && !in_ptr) {
        cos_set_error(EINVAL, "invalid cp_hook input buffer");
        return -1;
    }
    cos_mutex_lock(&g_cos_hook_mutex);
    uint64_t cb = g_cos_hook_cb;
    uint64_t ctx = g_cos_hook_ctx;
    cos_mutex_unlock(&g_cos_hook_mutex);
    if (cb == 0u) {
        return 1;
    }
    ba_cos_cp_hook_fn fn;
    memset(&fn, 0, sizeof(fn));
    {
        size_t n = sizeof(fn) < sizeof(cb) ? sizeof(fn) : sizeof(cb);
        memcpy(&fn, &cb, n);
    }
    ba_cos_cp_collector collector;
    memset(&collector, 0, sizeof(collector));
    const uint8_t *use_in = in_len > 0u ? in_ptr : NULL;
    int32_t rc = fn(ctx, op, use_in, in_len, cos_cp_write_out,
                    (uint64_t)(uintptr_t)&collector);
    if (collector.failed) {
        cos_bytes_free(&collector.buf);
        cos_set_error(ENOMEM, "cp_hook output append failed");
        return -1;
    }
    uint64_t handle = 0u;
    uint64_t out_n = (uint64_t)collector.buf.len;
    if (collector.buf.len > 0u) {
        uint8_t *ptr = collector.buf.data;
        size_t len = collector.buf.len;
        collector.buf.data = NULL;
        collector.buf.len = 0u;
        collector.buf.cap = 0u;
        handle = cos_buf_register_take(ptr, len);
        if (handle == 0u) {
            return -1;
        }
    }
    cos_bytes_free(&collector.buf);
    *out_buf = handle;
    *out_len = out_n;
    *out_rc = rc;
    return 0;
}

/* =========================================================================
 * Global 64-bit atomic slots
 * ========================================================================= */
#ifdef _WIN32
static volatile LONG64 g_cos_slots[64];
static uint64_t cos_slot_load_raw(uint32_t slot) {
    return (uint64_t)InterlockedCompareExchange64(&g_cos_slots[slot], 0, 0);
}
static void cos_slot_store_raw(uint32_t slot, uint64_t val) {
    (void)InterlockedExchange64(&g_cos_slots[slot], (LONG64)val);
}
#else
static _Atomic uint64_t g_cos_slots[64];
static uint64_t cos_slot_load_raw(uint32_t slot) {
    return atomic_load_explicit(&g_cos_slots[slot], memory_order_seq_cst);
}
static void cos_slot_store_raw(uint32_t slot, uint64_t val) {
    atomic_store_explicit(&g_cos_slots[slot], val, memory_order_seq_cst);
}
#endif

uint64_t ba_cos_slot_load(uint32_t slot) {
    if (slot >= 64u) {
        cos_set_error(EINVAL, "slot index out of range");
        return 0u;
    }
    return cos_slot_load_raw(slot);
}

void ba_cos_slot_store(uint32_t slot, uint64_t val) {
    if (slot >= 64u) {
        cos_set_error(EINVAL, "slot index out of range");
        return;
    }
    cos_slot_store_raw(slot, val);
}

int32_t ba_cos_slot_cas(uint32_t slot, uint64_t expected, uint64_t desired) {
    if (slot >= 64u) {
        cos_set_error(EINVAL, "slot index out of range");
        return -1;
    }
#ifdef _WIN32
    LONG64 prev = InterlockedCompareExchange64(&g_cos_slots[slot], (LONG64)desired,
                                               (LONG64)expected);
    return (uint64_t)prev == expected ? 1 : 0;
#else
    uint64_t exp = expected;
    int ok = atomic_compare_exchange_strong_explicit(&g_cos_slots[slot], &exp, desired,
                                                     memory_order_seq_cst,
                                                     memory_order_seq_cst);
    return ok ? 1 : 0;
#endif
}

uint64_t ba_cos_slot_fetch_add(uint32_t slot, uint64_t delta) {
    if (slot >= 64u) {
        cos_set_error(EINVAL, "slot index out of range");
        return 0u;
    }
#ifdef _WIN32
    LONG64 prev = InterlockedExchangeAdd64(&g_cos_slots[slot], (LONG64)delta);
    return (uint64_t)prev;
#else
    return atomic_fetch_add_explicit(&g_cos_slots[slot], delta, memory_order_seq_cst);
#endif
}

/* =========================================================================
 * Dynamic generation-checked 64-bit atomic flags (ba_cos_flag_*)
 * ========================================================================= */
#ifdef _WIN32
typedef volatile LONG64 ba_cos_atomic_u64;
static ba_cos_atomic_u64 *cos_atomic_u64_new(uint64_t initial) {
    ba_cos_atomic_u64 *cell = (ba_cos_atomic_u64 *)malloc(sizeof(*cell));
    if (!cell) {
        return NULL;
    }
    (void)InterlockedExchange64(cell, (LONG64)initial);
    return cell;
}
static uint64_t cos_atomic_u64_load(ba_cos_atomic_u64 *cell) {
    return (uint64_t)InterlockedCompareExchange64(cell, 0, 0);
}
static void cos_atomic_u64_store(ba_cos_atomic_u64 *cell, uint64_t val) {
    (void)InterlockedExchange64(cell, (LONG64)val);
}
static uint64_t cos_atomic_u64_fetch_add(ba_cos_atomic_u64 *cell, uint64_t delta) {
    return (uint64_t)InterlockedExchangeAdd64(cell, (LONG64)delta);
}
#else
typedef _Atomic uint64_t ba_cos_atomic_u64;
static ba_cos_atomic_u64 *cos_atomic_u64_new(uint64_t initial) {
    ba_cos_atomic_u64 *cell = (ba_cos_atomic_u64 *)malloc(sizeof(*cell));
    if (!cell) {
        return NULL;
    }
    atomic_init(cell, initial);
    return cell;
}
static uint64_t cos_atomic_u64_load(ba_cos_atomic_u64 *cell) {
    return atomic_load_explicit(cell, memory_order_acquire);
}
static void cos_atomic_u64_store(ba_cos_atomic_u64 *cell, uint64_t val) {
    atomic_store_explicit(cell, val, memory_order_release);
}
static uint64_t cos_atomic_u64_fetch_add(ba_cos_atomic_u64 *cell, uint64_t delta) {
    return atomic_fetch_add_explicit(cell, delta, memory_order_acq_rel);
}
#endif

typedef struct ba_cos_flag_slot {
    uint64_t id;
    ba_cos_atomic_u64 *cell;
} ba_cos_flag_slot;

static ba_cos_mutex g_cos_flag_mutex = BA_COS_MUTEX_INIT;
static ba_cos_flag_slot *g_cos_flags = NULL;
static size_t g_cos_flags_len = 0u;
static size_t g_cos_flags_cap = 0u;
static uint64_t g_cos_next_flag_id = 1u;

static size_t cos_flag_find_locked(uint64_t id) {
    for (size_t i = 0u; i < g_cos_flags_len; i++) {
        if (g_cos_flags[i].id == id) {
            return i;
        }
    }
    return g_cos_flags_len;
}

uint64_t ba_cos_flag_alloc(uint64_t initial) {
    cos_clear_error();
    ba_cos_atomic_u64 *cell = cos_atomic_u64_new(initial);
    if (!cell) {
        cos_set_error(ENOMEM, "flag allocation failed");
        return 0u;
    }
    cos_mutex_lock(&g_cos_flag_mutex);
    if (g_cos_flags_len == g_cos_flags_cap) {
        size_t next = g_cos_flags_cap ? g_cos_flags_cap * 2u : 32u;
        if (next < g_cos_flags_cap || next > SIZE_MAX / sizeof(ba_cos_flag_slot)) {
            cos_mutex_unlock(&g_cos_flag_mutex);
            free((void *)(uintptr_t)cell);
            cos_set_error(ENOMEM, "flag table overflow");
            return 0u;
        }
        ba_cos_flag_slot *grown =
            (ba_cos_flag_slot *)realloc(g_cos_flags, next * sizeof(ba_cos_flag_slot));
        if (!grown) {
            cos_mutex_unlock(&g_cos_flag_mutex);
            free((void *)(uintptr_t)cell);
            cos_set_error(ENOMEM, "flag table allocation failed");
            return 0u;
        }
        g_cos_flags = grown;
        g_cos_flags_cap = next;
    }
    uint64_t id = g_cos_next_flag_id++;
    if (id == 0u) {
        id = g_cos_next_flag_id++;
    }
    g_cos_flags[g_cos_flags_len].id = id;
    g_cos_flags[g_cos_flags_len].cell = cell;
    g_cos_flags_len++;
    cos_mutex_unlock(&g_cos_flag_mutex);
    return id;
}

uint64_t ba_cos_flag_load(uint64_t id) {
    cos_clear_error();
    if (id == 0u) {
        return 0u;
    }
    cos_mutex_lock(&g_cos_flag_mutex);
    size_t found = cos_flag_find_locked(id);
    uint64_t val = found < g_cos_flags_len
                       ? cos_atomic_u64_load(g_cos_flags[found].cell)
                       : 0u;
    cos_mutex_unlock(&g_cos_flag_mutex);
    return val;
}

void ba_cos_flag_store(uint64_t id, uint64_t val) {
    cos_clear_error();
    if (id == 0u) {
        return;
    }
    cos_mutex_lock(&g_cos_flag_mutex);
    size_t found = cos_flag_find_locked(id);
    if (found < g_cos_flags_len) {
        cos_atomic_u64_store(g_cos_flags[found].cell, val);
    }
    cos_mutex_unlock(&g_cos_flag_mutex);
}

uint64_t ba_cos_flag_fetch_add(uint64_t id, uint64_t delta) {
    cos_clear_error();
    if (id == 0u) {
        return 0u;
    }
    cos_mutex_lock(&g_cos_flag_mutex);
    size_t found = cos_flag_find_locked(id);
    uint64_t prev = found < g_cos_flags_len
                        ? cos_atomic_u64_fetch_add(g_cos_flags[found].cell, delta)
                        : 0u;
    cos_mutex_unlock(&g_cos_flag_mutex);
    return prev;
}

void ba_cos_flag_free(uint64_t id) {
    if (id == 0u) {
        return;
    }
    cos_mutex_lock(&g_cos_flag_mutex);
    size_t found = cos_flag_find_locked(id);
    ba_cos_atomic_u64 *cell = NULL;
    if (found < g_cos_flags_len) {
        cell = g_cos_flags[found].cell;
        g_cos_flags[found] = g_cos_flags[g_cos_flags_len - 1u];
        g_cos_flags_len--;
    }
    cos_mutex_unlock(&g_cos_flag_mutex);
    free((void *)(uintptr_t)cell);
}

/* =========================================================================
 * Thread-local runtime directory override
 * ========================================================================= */
int32_t ba_cos_tls_runtime_dir_set(const uint8_t *path, size_t path_len) {
    cos_clear_error();
    ba_cos_thread *t = cos_thread_get(1);
    if (!t) {
        cos_set_error(ENOMEM, "thread state allocation failed");
        return -1;
    }
    if (path_len == 0u) {
        free(t->runtime_dir);
        t->runtime_dir = NULL;
        t->runtime_dir_len = 0u;
        return 0;
    }
    if (!path || memchr(path, 0, path_len) != NULL) {
        cos_set_error(EINVAL, "invalid runtime dir path");
        return -1;
    }
    uint8_t *copy = (uint8_t *)malloc(path_len);
    if (!copy) {
        cos_set_error(ENOMEM, "runtime dir allocation failed");
        return -1;
    }
    memcpy(copy, path, path_len);
    free(t->runtime_dir);
    t->runtime_dir = copy;
    t->runtime_dir_len = path_len;
    return 0;
}

void ba_cos_tls_runtime_dir_clear(void) {
    ba_cos_thread *t = cos_thread_get(0);
    if (!t) {
        return;
    }
    free(t->runtime_dir);
    t->runtime_dir = NULL;
    t->runtime_dir_len = 0u;
}

uint64_t ba_cos_tls_runtime_dir_get(uint8_t *dst, size_t dst_len) {
    ba_cos_thread *t = cos_thread_get(0);
    if (!t || t->runtime_dir_len == 0u) {
        return 0u;
    }
    if (dst && dst_len > 0u) {
        size_t copy = t->runtime_dir_len < dst_len ? t->runtime_dir_len : dst_len;
        memcpy(dst, t->runtime_dir, copy);
    }
    return (uint64_t)t->runtime_dir_len;
}

/* =========================================================================
 * File descriptor helpers
 * ========================================================================= */
int32_t ba_cos_fd_dup_cloexec(int32_t fd) {
    cos_clear_error();
    if (fd < 0) {
        cos_set_error(EINVAL, "invalid descriptor");
        return -1;
    }
#ifdef _WIN32
    int nfd = _dup(fd);
    if (nfd < 0) {
        cos_set_error(errno, "_dup failed");
        return -1;
    }
    intptr_t h = _get_osfhandle(nfd);
    if (h != -1) {
        (void)SetHandleInformation((HANDLE)h, HANDLE_FLAG_INHERIT, 0);
    }
    return (int32_t)nfd;
#else
    int nfd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (nfd < 0) {
        cos_set_os_error(errno, "F_DUPFD_CLOEXEC");
        return -1;
    }
    return (int32_t)nfd;
#endif
}

int32_t ba_cos_fd_close(int32_t fd) {
    cos_clear_error();
    if (fd < 0) {
        cos_set_error(EINVAL, "invalid descriptor");
        return -1;
    }
#ifdef _WIN32
    if (_close(fd) != 0) {
        cos_set_error(errno, "_close failed");
        return -1;
    }
    return 0;
#else
    if (close(fd) != 0) {
        cos_set_os_error(errno, "close");
        return -1;
    }
    return 0;
#endif
}

/* =========================================================================
 * Process supervisor — shared packed-list decoding
 * ========================================================================= */
typedef struct ba_cos_strlist {
    char **items;
    size_t count;
    char *storage;
} ba_cos_strlist;

static void cos_strlist_free(ba_cos_strlist *l) {
    free(l->items);
    free(l->storage);
    l->items = NULL;
    l->storage = NULL;
    l->count = 0u;
}

static int cos_parse_packed(const uint8_t *data, size_t len, ba_cos_strlist *out) {
    memset(out, 0, sizeof(*out));
    if (len > 0u && !data) {
        cos_set_error(EINVAL, "packed string list is null");
        return -1;
    }
    if (len == 0u) {
        out->items = (char **)calloc(1u, sizeof(char *));
        if (!out->items) {
            cos_set_error(ENOMEM, "packed list allocation failed");
            return -1;
        }
        return 0;
    }
    size_t off = 0u;
    size_t count = 0u;
    size_t storage = 0u;
    while (off < len) {
        if (len - off < 4u) {
            cos_set_error(EINVAL, "truncated packed item length");
            return -1;
        }
        uint32_t item_len = cos_le_u32(data + off);
        off += 4u;
        if ((size_t)item_len > len - off) {
            cos_set_error(EINVAL, "truncated packed item payload");
            return -1;
        }
        if (item_len > 0u && memchr(data + off, 0, item_len) != NULL) {
            cos_set_error(EINVAL, "packed item contains NUL");
            return -1;
        }
        if ((size_t)item_len + 1u > SIZE_MAX - storage) {
            cos_set_error(EOVERFLOW, "packed list storage overflow");
            return -1;
        }
        storage += (size_t)item_len + 1u;
        if (count == SIZE_MAX / sizeof(char *) - 1u) {
            cos_set_error(EOVERFLOW, "packed list count overflow");
            return -1;
        }
        count++;
        off += (size_t)item_len;
    }
    out->items = (char **)calloc(count + 1u, sizeof(char *));
    out->storage = (char *)malloc(storage > 0u ? storage : 1u);
    if (!out->items || !out->storage) {
        cos_set_error(ENOMEM, "packed list allocation failed");
        return -1;
    }
    off = 0u;
    size_t at = 0u;
    for (size_t i = 0u; i < count; i++) {
        uint32_t item_len = cos_le_u32(data + off);
        off += 4u;
        out->items[i] = out->storage + at;
        if (item_len > 0u) {
            memcpy(out->storage + at, data + off, item_len);
        }
        out->storage[at + item_len] = '\0';
        at += (size_t)item_len + 1u;
        off += (size_t)item_len;
    }
    out->count = count;
    return 0;
}

#ifndef _WIN32
static char **cos_get_environ_base(void) {
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}
#endif

/* =========================================================================
 * Process supervisor — POSIX
 * ========================================================================= */
#ifndef _WIN32
typedef struct ba_cos_proc {
    uint32_t magic;
    int32_t pid;
    int32_t stdin_fd;
    int32_t stdout_fd;
    int32_t stderr_fd;
    int eof;
    int reaped;
    int32_t exit_code;
    int32_t raw_exit_code;
    int32_t exit_signal;
    ba_cos_bytes line;
    ba_cos_mutex state_lock;
    ba_cos_mutex stdin_lock;
    ba_cos_mutex stdout_lock;
} ba_cos_proc;

static int32_t cos_wait_status_code(int status) {
    if (WIFEXITED(status)) {
        return (int32_t)WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return (int32_t)(128 + WTERMSIG(status));
    }
    return 0;
}

static void cos_proc_record_wait(ba_cos_proc *p, int st) {
    p->reaped = 1;
    p->exit_code = cos_wait_status_code(st);
    p->raw_exit_code = WIFEXITED(st) ? (int32_t)WEXITSTATUS(st) : 0;
    p->exit_signal = WIFSIGNALED(st) ? (int32_t)WTERMSIG(st) : 0;
    p->pid = -1;
}

static int cos_raise_fd(int fd) {
    if (fd >= 3) {
        return fd;
    }
    int moved = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (moved < 0) {
        return -1;
    }
    (void)close(fd);
    return moved;
}

static int cos_make_pipe(int fds[2]) {
#if defined(__linux__)
    if (pipe2(fds, O_CLOEXEC) != 0) {
        cos_set_os_error(errno, "pipe2");
        return -1;
    }
#else
    if (pipe(fds) != 0) {
        cos_set_os_error(errno, "pipe");
        return -1;
    }
    (void)fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(fds[1], F_SETFD, FD_CLOEXEC);
#endif
    int r0 = cos_raise_fd(fds[0]);
    if (r0 < 0) {
        cos_set_os_error(errno, "raise pipe fd");
        (void)close(fds[0]);
        (void)close(fds[1]);
        return -1;
    }
    fds[0] = r0;
    int r1 = cos_raise_fd(fds[1]);
    if (r1 < 0) {
        cos_set_os_error(errno, "raise pipe fd");
        (void)close(fds[0]);
        (void)close(fds[1]);
        return -1;
    }
    fds[1] = r1;
    return 0;
}

static int cos_env_split(const char *item, size_t *key_len, int *has_eq) {
    size_t len = strlen(item);
    const char *eq = (const char *)memchr(item, '=', len);
    if (!eq) {
        if (len == 0u) {
            return -1;
        }
        *key_len = len;
        *has_eq = 0;
        return 0;
    }
    size_t kl = (size_t)(eq - item);
    if (kl == 0u) {
        return -1;
    }
    *key_len = kl;
    *has_eq = 1;
    return 0;
}

static int cos_env_key_matches(const char *entry, const char *key, size_t key_len) {
    if (strlen(entry) < key_len + 1u) {
        return 0;
    }
    return entry[key_len] == '=' && memcmp(entry, key, key_len) == 0;
}

static int cos_build_envp_posix(const ba_cos_strlist *delta, char ***out_envp) {
    *out_envp = NULL;
    for (size_t i = 0u; i < delta->count; i++) {
        size_t kl = 0u;
        int eq = 0;
        if (cos_env_split(delta->items[i], &kl, &eq) != 0) {
            cos_set_error(EINVAL, "invalid environment delta entry");
            return -1;
        }
    }
    char **base = cos_get_environ_base();
    size_t base_n = 0u;
    if (base) {
        while (base[base_n]) {
            base_n++;
        }
    }
    if (delta->count > SIZE_MAX - base_n - 1u) {
        cos_set_error(EOVERFLOW, "environment block overflow");
        return -1;
    }
    char **envp = (char **)malloc((base_n + delta->count + 1u) * sizeof(char *));
    if (!envp) {
        cos_set_error(ENOMEM, "environment block allocation failed");
        return -1;
    }
    size_t n = 0u;
    for (size_t i = 0u; i < base_n; i++) {
        const char *entry = base[i];
        int drop = 0;
        for (size_t j = 0u; j < delta->count; j++) {
            size_t kl = 0u;
            int eq = 0;
            (void)cos_env_split(delta->items[j], &kl, &eq);
            if (cos_env_key_matches(entry, delta->items[j], kl)) {
                drop = 1;
                break;
            }
        }
        if (!drop) {
            envp[n++] = (char *)entry;
        }
    }
    for (size_t i = 0u; i < delta->count; i++) {
        size_t kl = 0u;
        int eq = 0;
        (void)cos_env_split(delta->items[i], &kl, &eq);
        if (!eq) {
            continue;
        }
        int superseded = 0;
        for (size_t j = i + 1u; j < delta->count; j++) {
            size_t kl2 = 0u;
            int eq2 = 0;
            (void)cos_env_split(delta->items[j], &kl2, &eq2);
            if (kl2 == kl && memcmp(delta->items[j], delta->items[i], kl) == 0) {
                superseded = 1;
                break;
            }
        }
        if (!superseded) {
            envp[n++] = delta->items[i];
        }
    }
    envp[n] = NULL;
    *out_envp = envp;
    return 0;
}

static int cos_sort_unique_ints(int *vals, size_t *count) {
    size_t n = *count;
    for (size_t i = 1u; i < n; i++) {
        int key = vals[i];
        size_t j = i;
        while (j > 0u && vals[j - 1u] > key) {
            vals[j] = vals[j - 1u];
            j--;
        }
        vals[j] = key;
    }
    size_t w = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (w == 0u || vals[i] != vals[w - 1u]) {
            vals[w++] = vals[i];
        }
    }
    *count = w;
    return 0;
}

static int cos_fd_is_kept(int fd, const int *kept, size_t nkept) {
    for (size_t i = 0u; i < nkept; i++) {
        if (kept[i] == fd) {
            return 1;
        }
        if (kept[i] > fd) {
            break;
        }
    }
    return 0;
}

static int cos_open_fds_snapshot(int **out_fds, size_t *out_n) {
    *out_fds = NULL;
    *out_n = 0u;
#if defined(__linux__)
    const char *dir = "/proc/self/fd";
#else
    const char *dir = "/dev/fd";
#endif
    DIR *d = opendir(dir);
    if (!d) {
        return -1;
    }
    int dfd = dirfd(d);
    int *fds = NULL;
    size_t n = 0u;
    size_t cap = 0u;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const char *name = ent->d_name;
        if (name[0] == '\0' || (name[0] < '0' || name[0] > '9')) {
            continue;
        }
        char *end = NULL;
        long v = strtol(name, &end, 10);
        if (!end || *end != '\0' || v < 3 || v > INT_MAX) {
            continue;
        }
        if ((int)v == dfd) {
            continue;
        }
        if (n == cap) {
            size_t next = cap ? cap * 2u : 32u;
            if (next > SIZE_MAX / sizeof(int)) {
                break;
            }
            int *grown = (int *)realloc(fds, next * sizeof(int));
            if (!grown) {
                break;
            }
            fds = grown;
            cap = next;
        }
        fds[n++] = (int)v;
    }
    closedir(d);
    *out_fds = fds;
    *out_n = n;
    return 0;
}

static void cos_child_fail(int errfd, int err) {
    int32_t e = (int32_t)err;
    const uint8_t *p = (const uint8_t *)&e;
    size_t left = sizeof(e);
    while (left > 0u) {
        ssize_t w = write(errfd, p, left);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (w == 0) {
            break;
        }
        p += w;
        left -= (size_t)w;
    }
    _exit(127);
}

static void cos_child_close_others(const int *kept, size_t nkept,
                                   const int *snap, size_t nsnap, long open_max) {
#if defined(__linux__) && defined(SYS_close_range)
    uint64_t start = 3u;
    int ok = 1;
    for (size_t i = 0u; i < nkept; i++) {
        int k = kept[i];
        if (k < 3) {
            continue;
        }
        if ((uint64_t)(uint32_t)k > start) {
            if (syscall(SYS_close_range, (unsigned int)start,
                        (unsigned int)((uint64_t)(uint32_t)k - 1u), 0u) != 0) {
                ok = 0;
                break;
            }
        }
        start = (uint64_t)(uint32_t)k + 1u;
    }
    if (ok) {
        if (start <= (uint64_t)UINT32_MAX &&
            syscall(SYS_close_range, (unsigned int)start, ~0u, 0u) == 0) {
            return;
        }
    }
#endif
    if (snap && nsnap > 0u) {
        for (size_t i = 0u; i < nsnap; i++) {
            int fd = snap[i];
            if (fd >= 3 && !cos_fd_is_kept(fd, kept, nkept)) {
                (void)close(fd);
            }
        }
        return;
    }
    if (open_max <= 4) {
        return;
    }
    for (long fd = 3; fd < open_max; fd++) {
        if (!cos_fd_is_kept((int)fd, kept, nkept)) {
            (void)close((int)fd);
        }
    }
}

static ba_cos_proc *cos_proc_lookup(uint64_t handle) {
    if (handle == 0u) {
        cos_set_error(EINVAL, "invalid process handle");
        return NULL;
    }
    ba_cos_proc *p = (ba_cos_proc *)(uintptr_t)handle;
    if (p->magic != BA_COS_PROC_MAGIC) {
        cos_set_error(EINVAL, "invalid process handle");
        return NULL;
    }
    return p;
}

static int32_t cos_proc_spawn_posix(const uint8_t *exe, size_t exe_len,
                                    const uint8_t *argv, size_t argv_len,
                                    const uint8_t *env_delta, size_t env_len,
                                    const uint8_t *cwd, size_t cwd_len,
                                    const uint8_t *stderr_path, size_t stderr_len,
                                    const int32_t *keep_fds, size_t keep_fds_len,
                                    int capture_stderr_pipe, int stdin_null,
                                    ba_cos_proc **out_proc, uint64_t *out_pid) {
    if (!out_proc || !out_pid) {
        cos_set_error(EINVAL, "invalid spawn output arguments");
        return -1;
    }
    *out_proc = NULL;
    *out_pid = 0u;
    char *exe_c = NULL;
    char *cwd_c = NULL;
    char *stderr_c = NULL;
    ba_cos_strlist args;
    ba_cos_strlist delta;
    memset(&args, 0, sizeof(args));
    memset(&delta, 0, sizeof(delta));
    char **av = NULL;
    char **envp = NULL;
    int *kept = NULL;
    size_t kept_n = 0u;
    int *snap = NULL;
    size_t snap_n = 0u;
    long open_max = 0;
    int in_r = -1, in_w = -1;
    int out_r = -1, out_w = -1;
    int err_p_r = -1, err_p_w = -1;
    int err_r = -1, err_w = -1;
    int stderr_fd = -1;
    int stdin_null_fd = -1;
    ba_cos_proc *proc = NULL;
    int32_t result = -1;
    pid_t pid = -1;

    if (cos_path_to_cstr(exe, exe_len, &exe_c) != 0) {
        goto done;
    }
    if (cos_parse_packed(argv, argv_len, &args) != 0) {
        goto done;
    }
    if (cos_parse_packed(env_delta, env_len, &delta) != 0) {
        goto done;
    }
    if (cwd_len > 0u) {
        if (cos_path_to_cstr(cwd, cwd_len, &cwd_c) != 0) {
            goto done;
        }
    }
    if (keep_fds_len > 0u && !keep_fds) {
        cos_set_error(EINVAL, "keep_fds is null");
        goto done;
    }
    if (keep_fds_len > SIZE_MAX / sizeof(int) - 1u) {
        cos_set_error(EOVERFLOW, "keep_fds overflow");
        goto done;
    }
    kept = (int *)malloc((keep_fds_len + 1u) * sizeof(int));
    if (!kept) {
        cos_set_error(ENOMEM, "keep_fds allocation failed");
        goto done;
    }
    for (size_t i = 0u; i < keep_fds_len; i++) {
        int32_t fd = keep_fds[i];
        if (fd < 3 || fcntl(fd, F_GETFD) < 0) {
            cos_set_error(EBADF, "invalid keep_fd %d", (int)fd);
            goto done;
        }
        kept[kept_n++] = (int)fd;
    }
    if (!capture_stderr_pipe) {
        if (stderr_len == 0u) {
            stderr_fd = open("/dev/null", O_WRONLY | O_CLOEXEC);
            if (stderr_fd < 0) {
                cos_set_os_error(errno, "open /dev/null");
                goto done;
            }
            stderr_fd = cos_raise_fd(stderr_fd);
            if (stderr_fd < 0) {
                cos_set_os_error(errno, "raise stderr fd");
                goto done;
            }
        } else if (stderr_len == 1u && stderr_path && stderr_path[0] == '-') {
            stderr_fd = -2;
        } else {
            if (cos_path_to_cstr(stderr_path, stderr_len, &stderr_c) != 0) {
                goto done;
            }
            char *parent_copy = (char *)malloc(stderr_len + 1u);
            if (!parent_copy) {
                cos_set_error(ENOMEM, "stderr path allocation failed");
                goto done;
            }
            memcpy(parent_copy, stderr_c, stderr_len + 1u);
            if (cos_mkdir_parents_posix(parent_copy) != 0) {
                free(parent_copy);
                goto done;
            }
            free(parent_copy);
            stderr_fd = open(stderr_c, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
            if (stderr_fd < 0) {
                cos_set_os_error(errno, "open stderr path");
                goto done;
            }
            stderr_fd = cos_raise_fd(stderr_fd);
            if (stderr_fd < 0) {
                cos_set_os_error(errno, "raise stderr fd");
                goto done;
            }
        }
    }
    if (cos_build_envp_posix(&delta, &envp) != 0) {
        goto done;
    }
    av = (char **)malloc((args.count + 2u) * sizeof(char *));
    if (!av) {
        cos_set_error(ENOMEM, "argv allocation failed");
        goto done;
    }
    av[0] = exe_c;
    for (size_t i = 0u; i < args.count; i++) {
        av[i + 1u] = args.items[i];
    }
    av[args.count + 1u] = NULL;

    if (stdin_null) {
        stdin_null_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (stdin_null_fd < 0) {
            cos_set_os_error(errno, "open /dev/null");
            goto done;
        }
        stdin_null_fd = cos_raise_fd(stdin_null_fd);
        if (stdin_null_fd < 0) {
            cos_set_os_error(errno, "raise stdin fd");
            goto done;
        }
    } else {
        int fds[2];
        if (cos_make_pipe(fds) != 0) {
            goto done;
        }
        in_r = fds[0];
        in_w = fds[1];
    }
    {
        int fds[2];
        if (cos_make_pipe(fds) != 0) {
            goto done;
        }
        out_r = fds[0];
        out_w = fds[1];
    }
    if (capture_stderr_pipe) {
        int fds[2];
        if (cos_make_pipe(fds) != 0) {
            goto done;
        }
        err_p_r = fds[0];
        err_p_w = fds[1];
    }
    {
        int fds[2];
        if (cos_make_pipe(fds) != 0) {
            goto done;
        }
        err_r = fds[0];
        err_w = fds[1];
    }
    kept[kept_n++] = err_w;
    (void)cos_sort_unique_ints(kept, &kept_n);
    (void)cos_open_fds_snapshot(&snap, &snap_n);
    open_max = sysconf(_SC_OPEN_MAX);
    if (open_max <= 0) {
        open_max = 65536;
    }

    proc = (ba_cos_proc *)calloc(1, sizeof(*proc));
    if (!proc) {
        cos_set_error(ENOMEM, "process handle allocation failed");
        goto done;
    }
    proc->magic = BA_COS_PROC_MAGIC;
    proc->pid = -1;
    proc->stdin_fd = -1;
    proc->stdout_fd = -1;
    proc->stderr_fd = -1;
    proc->exit_code = 0;
    proc->raw_exit_code = 0;
    proc->exit_signal = 0;
    cos_mutex_init(&proc->state_lock);
    cos_mutex_init(&proc->stdin_lock);
    cos_mutex_init(&proc->stdout_lock);

    pid = fork();
    if (pid < 0) {
        cos_set_os_error(errno, "fork");
        goto done;
    }
    if (pid == 0) {
        (void)close(err_r);
        if (in_w >= 0) (void)close(in_w);
        (void)close(out_r);
        if (err_p_r >= 0) (void)close(err_p_r);
        if (stdin_null_fd >= 0) {
            if (dup2(stdin_null_fd, 0) < 0) cos_child_fail(err_w, errno);
            (void)close(stdin_null_fd);
        } else {
            if (dup2(in_r, 0) < 0) cos_child_fail(err_w, errno);
            (void)close(in_r);
        }
        if (dup2(out_w, 1) < 0) cos_child_fail(err_w, errno);
        (void)close(out_w);
        if (capture_stderr_pipe) {
            if (dup2(err_p_w, 2) < 0) cos_child_fail(err_w, errno);
            (void)close(err_p_w);
        } else if (stderr_fd == -2) {
            int fl = fcntl(2, F_GETFD);
            if (fl >= 0) {
                if (fcntl(2, F_SETFD, fl & ~FD_CLOEXEC) < 0) cos_child_fail(err_w, errno);
            }
        } else {
            if (dup2(stderr_fd, 2) < 0) cos_child_fail(err_w, errno);
            (void)close(stderr_fd);
        }
        for (size_t i = 0u; i < keep_fds_len; i++) {
            int fd = (int)keep_fds[i];
            if (fcntl(fd, F_SETFD, 0) < 0) {
                cos_child_fail(err_w, errno);
            }
        }
        cos_child_close_others(kept, kept_n, snap, snap_n, open_max);
        if (cwd_c && chdir(cwd_c) != 0) {
            cos_child_fail(err_w, errno);
        }
        (void)signal(SIGPIPE, SIG_DFL);
        (void)signal(SIGINT, SIG_DFL);
        (void)signal(SIGTERM, SIG_DFL);
        (void)signal(SIGHUP, SIG_DFL);
        (void)signal(SIGCHLD, SIG_DFL);
        execve(exe_c, av, envp);
        cos_child_fail(err_w, errno);
    }
    /* parent */
    if (in_r >= 0) (void)close(in_r);
    (void)close(out_w);
    (void)close(err_w);
    if (capture_stderr_pipe) {
        if (err_p_w >= 0) (void)close(err_p_w);
    } else if (stderr_fd >= 0) {
        (void)close(stderr_fd);
    }
    if (stdin_null_fd >= 0) (void)close(stdin_null_fd);
    err_w = -1;
    in_r = -1;
    out_w = -1;
    err_p_w = -1;
    stderr_fd = -1;
    stdin_null_fd = -1;
    {
        int32_t child_err = 0;
        size_t got = 0u;
        while (got < sizeof(child_err)) {
            ssize_t r = read(err_r, ((uint8_t *)&child_err) + got, sizeof(child_err) - got);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if (r == 0) {
                break;
            }
            got += (size_t)r;
        }
        (void)close(err_r);
        err_r = -1;
        if (got == sizeof(child_err)) {
            int st = 0;
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
            }
            cos_set_os_error(child_err ? (int)child_err : ENOEXEC, "spawn child");
            if (in_w >= 0) (void)close(in_w);
            if (out_r >= 0) (void)close(out_r);
            if (err_p_r >= 0) (void)close(err_p_r);
            in_w = -1;
            out_r = -1;
            err_p_r = -1;
            pid = -1;
            goto done;
        }
    }
    proc->pid = (int32_t)pid;
    proc->stdin_fd = in_w;
    proc->stdout_fd = out_r;
    proc->stderr_fd = capture_stderr_pipe ? err_p_r : -1;
    in_w = -1;
    out_r = -1;
    err_p_r = -1;
    *out_proc = proc;
    *out_pid = (uint64_t)pid;
    pid = -1;
    result = 0;

done:
    if (pid > 0) {
        /* fork succeeded but a later error: child is already executing */
        (void)kill(pid, SIGKILL);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
        }
    }
    if (in_r >= 0) (void)close(in_r);
    if (in_w >= 0) (void)close(in_w);
    if (out_r >= 0) (void)close(out_r);
    if (out_w >= 0) (void)close(out_w);
    if (err_p_r >= 0) (void)close(err_p_r);
    if (err_p_w >= 0) (void)close(err_p_w);
    if (err_r >= 0) (void)close(err_r);
    if (err_w >= 0) (void)close(err_w);
    if (stderr_fd >= 0) (void)close(stderr_fd);
    if (stdin_null_fd >= 0) (void)close(stdin_null_fd);
    if (proc && result != 0) {
        cos_mutex_destroy(&proc->state_lock);
        cos_mutex_destroy(&proc->stdin_lock);
        cos_mutex_destroy(&proc->stdout_lock);
        cos_bytes_free(&proc->line);
        free(proc);
    }
    free(av);
    free(envp);
    free(kept);
    free(snap);
    cos_strlist_free(&args);
    cos_strlist_free(&delta);
    free(exe_c);
    free(cwd_c);
    free(stderr_c);
    return result;
}

int32_t ba_cos_proc_spawn(const uint8_t *exe, size_t exe_len,
                          const uint8_t *argv, size_t argv_len,
                          const uint8_t *env_delta, size_t env_len,
                          const uint8_t *cwd, size_t cwd_len,
                          const uint8_t *stderr_path, size_t stderr_len,
                          const int32_t *keep_fds, size_t keep_fds_len,
                          uint64_t *out_handle, uint64_t *out_pid) {
    cos_clear_error();
    ba_cos_proc *proc = NULL;
    uint64_t pid = 0u;
    int32_t rc = cos_proc_spawn_posix(exe, exe_len, argv, argv_len, env_delta, env_len,
                                       cwd, cwd_len, stderr_path, stderr_len,
                                       keep_fds, keep_fds_len, 0, 0, &proc, &pid);
    if (rc != 0) {
        return rc;
    }
    if (!out_handle || !out_pid) {
        cos_set_error(EINVAL, "spawn output pointers are null");
        (void)kill(proc->pid, SIGKILL);
        int st = 0;
        while (waitpid(proc->pid, &st, 0) < 0 && errno == EINTR) {
        }
        cos_proc_record_wait(proc, st);
        if (proc->stdin_fd >= 0) (void)close(proc->stdin_fd);
        if (proc->stdout_fd >= 0) (void)close(proc->stdout_fd);
        if (proc->stderr_fd >= 0) (void)close(proc->stderr_fd);
        cos_mutex_destroy(&proc->state_lock);
        cos_mutex_destroy(&proc->stdin_lock);
        cos_mutex_destroy(&proc->stdout_lock);
        free(proc);
        return -1;
    }
    *out_handle = (uint64_t)(uintptr_t)proc;
    *out_pid = pid;
    return 0;
}

int32_t ba_cos_proc_write(uint64_t handle, const uint8_t *data, size_t len) {
    cos_clear_error();
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    if (len > 0u && !data) {
        cos_set_error(EINVAL, "null write buffer");
        return -1;
    }
    if (len == 0u) {
        return 0;
    }
    cos_mutex_lock(&p->stdin_lock);
    int fd = p->stdin_fd;
    if (fd < 0) {
        cos_mutex_unlock(&p->stdin_lock);
        cos_set_error(EPIPE, "process stdin is closed");
        return -1;
    }
    sigset_t sigpipe_set;
    sigset_t old_set;
    sigset_t pending;
    sigemptyset(&sigpipe_set);
    sigaddset(&sigpipe_set, SIGPIPE);
    sigpending(&pending);
    int was_pending = sigismember(&pending, SIGPIPE);
    (void)pthread_sigmask(SIG_BLOCK, &sigpipe_set, &old_set);
    size_t done = 0u;
    int err = 0;
    while (done < len) {
        ssize_t w = write(fd, data + done, len - done);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = errno;
            break;
        }
        if (w == 0) {
            err = EPIPE;
            break;
        }
        done += (size_t)w;
    }
    if (err == EPIPE && !was_pending) {
        sigpending(&pending);
        if (sigismember(&pending, SIGPIPE)) {
            int sig = 0;
            (void)sigwait(&sigpipe_set, &sig);
        }
    }
    (void)pthread_sigmask(SIG_SETMASK, &old_set, NULL);
    cos_mutex_unlock(&p->stdin_lock);
    if (err != 0) {
        cos_set_os_error(err, "write child stdin");
        return -1;
    }
    return 0;
}

static uint64_t cos_now_ms(void);

int32_t ba_cos_proc_write_poll(uint64_t handle, const uint8_t *data, size_t len,
                               int64_t poll_ms, uint64_t *out_written) {
    cos_clear_error();
    if (!out_written) {
        cos_set_error(EINVAL, "invalid write_poll output argument");
        return -1;
    }
    *out_written = 0u;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    if (len > 0u && !data) {
        cos_set_error(EINVAL, "null write buffer");
        return -1;
    }
    if (len == 0u) {
        return 0;
    }
    cos_mutex_lock(&p->stdin_lock);
    int fd = p->stdin_fd;
    if (fd < 0) {
        cos_mutex_unlock(&p->stdin_lock);
        cos_set_error(EPIPE, "process stdin is closed");
        return -1;
    }
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) {
        int e = errno;
        cos_mutex_unlock(&p->stdin_lock);
        cos_set_os_error(e, "fcntl child stdin");
        return -1;
    }
    int set_nonblock = (flags & O_NONBLOCK) == 0;
    if (set_nonblock && fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        int e = errno;
        cos_mutex_unlock(&p->stdin_lock);
        cos_set_os_error(e, "fcntl child stdin nonblock");
        return -1;
    }
    sigset_t sigpipe_set;
    sigset_t old_set;
    sigset_t pending;
    sigemptyset(&sigpipe_set);
    sigaddset(&sigpipe_set, SIGPIPE);
    sigpending(&pending);
    int was_pending = sigismember(&pending, SIGPIPE);
    (void)pthread_sigmask(SIG_BLOCK, &sigpipe_set, &old_set);
    int infinite = poll_ms < 0;
    int immediate = poll_ms == 0;
    uint64_t deadline = 0u;
    if (!infinite && !immediate) {
        uint64_t now = cos_now_ms();
        uint64_t want = (uint64_t)poll_ms;
        deadline = want > UINT64_MAX - now ? UINT64_MAX : now + want;
    }
    size_t done = 0u;
    int err = 0;
    int32_t result = -1;
    for (;;) {
        int timeout = -1;
        if (immediate) {
            timeout = 0;
        } else if (!infinite) {
            uint64_t now = cos_now_ms();
            if (now >= deadline) {
                result = 1;
                break;
            }
            uint64_t rem = deadline - now;
            timeout = rem > (uint64_t)INT_MAX ? INT_MAX : (int)rem;
        }
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int pr = poll(&pfd, 1u, timeout);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = errno;
            result = -1;
            break;
        }
        if (pr == 0) {
            result = 1;
            break;
        }
        if (pfd.revents & POLLNVAL) {
            err = EBADF;
            result = -1;
            break;
        }
        if (!(pfd.revents & POLLOUT)) {
            if (pfd.revents & (POLLERR | POLLHUP)) {
                err = EPIPE;
                result = -1;
                break;
            }
            continue;
        }
        ssize_t w = write(fd, data, len);
        if (w > 0) {
            done = (size_t)w;
            result = 0;
            break;
        }
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (immediate) {
                    result = 1;
                    break;
                }
                continue;
            }
            err = errno;
            result = -1;
            break;
        }
        err = EPIPE;
        result = -1;
        break;
    }
    if (err == EPIPE && !was_pending) {
        sigpending(&pending);
        if (sigismember(&pending, SIGPIPE)) {
            int sig = 0;
            (void)sigwait(&sigpipe_set, &sig);
        }
    }
    (void)pthread_sigmask(SIG_SETMASK, &old_set, NULL);
    if (set_nonblock) {
        (void)fcntl(fd, F_SETFL, flags);
    }
    cos_mutex_unlock(&p->stdin_lock);
    *out_written = (uint64_t)done;
    if (result < 0) {
        cos_set_os_error(err ? err : EIO, "write_poll child stdin");
        return -1;
    }
    return result;
}

int32_t ba_cos_proc_close_stdin(uint64_t handle) {
    cos_clear_error();
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->stdin_lock);
    if (p->stdin_fd >= 0) {
        (void)close(p->stdin_fd);
        p->stdin_fd = -1;
    }
    cos_mutex_unlock(&p->stdin_lock);
    return 0;
}

static uint64_t cos_now_ms(void) {
    return ba_cos_monotonic_ns() / 1000000u;
}

int32_t ba_cos_proc_read_line(uint64_t handle, int64_t poll_ms,
                              uint64_t *out_buf, uint64_t *out_len) {
    cos_clear_error();
    if (!out_buf || !out_len) {
        cos_set_error(EINVAL, "invalid read_line output arguments");
        return -1;
    }
    *out_buf = 0u;
    *out_len = 0u;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    int infinite = poll_ms < 0;
    int immediate = poll_ms == 0;
    uint64_t deadline = 0u;
    if (!infinite && !immediate) {
        uint64_t now = cos_now_ms();
        uint64_t want = (uint64_t)poll_ms;
        deadline = want > UINT64_MAX - now ? UINT64_MAX : now + want;
    }
    cos_mutex_lock(&p->stdout_lock);
    int32_t result = -1;
    for (;;) {
        if (p->line.len > 0u) {
            uint8_t *nl = (uint8_t *)memchr(p->line.data, '\n', p->line.len);
            if (nl) {
                size_t pos = (size_t)(nl - p->line.data);
                size_t take = pos;
                if (take > 0u && p->line.data[take - 1u] == '\r') {
                    take--;
                }
                uint64_t h = take > 0u ? cos_buf_register_copy(p->line.data, take) : 0u;
                if (take > 0u && h == 0u) {
                    result = -1;
                    break;
                }
                size_t consumed = pos + 1u;
                memmove(p->line.data, p->line.data + consumed, p->line.len - consumed);
                p->line.len -= consumed;
                *out_buf = h;
                *out_len = (uint64_t)take;
                result = 0;
                break;
            }
        }
        if (p->eof) {
            if (p->line.len > 0u) {
                size_t take = p->line.len;
                uint64_t h = cos_buf_register_copy(p->line.data, take);
                if (h == 0u) {
                    result = -1;
                    break;
                }
                p->line.len = 0u;
                *out_buf = h;
                *out_len = (uint64_t)take;
                result = 0;
                break;
            }
            result = 2;
            break;
        }
        if (p->stdout_fd < 0) {
            p->eof = 1;
            continue;
        }
        if (!infinite && !immediate) {
            uint64_t now = cos_now_ms();
            if (now >= deadline) {
                result = 1;
                break;
            }
        }
        int timeout = -1;
        if (immediate) {
            timeout = 0;
        } else if (!infinite) {
            uint64_t now = cos_now_ms();
            uint64_t rem = deadline > now ? deadline - now : 0u;
            if (rem == 0u) {
                result = 1;
                break;
            }
            timeout = rem > (uint64_t)INT_MAX ? INT_MAX : (int)rem;
        }
        struct pollfd pfd;
        pfd.fd = p->stdout_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1u, timeout);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            cos_set_os_error(errno, "poll child stdout");
            result = -1;
            break;
        }
        if (pr == 0) {
            if (poll_ms == 0) {
                result = 1;
                break;
            }
            continue;
        }
        if (pfd.revents & (POLLIN | POLLHUP | POLLERR)) {
            uint8_t chunk[65536];
            ssize_t r = read(p->stdout_fd, chunk, sizeof(chunk));
            if (r > 0) {
                if (cos_bytes_append(&p->line, chunk, (size_t)r) != 0) {
                    cos_set_error(ENOMEM, "line buffer allocation failed");
                    result = -1;
                    break;
                }
                continue;
            }
            if (r == 0) {
                p->eof = 1;
                continue;
            }
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (poll_ms == 0) {
                    result = 1;
                    break;
                }
                continue;
            }
            cos_set_os_error(errno, "read child stdout");
            result = -1;
            break;
        }
        if (pfd.revents & POLLNVAL) {
            cos_set_error(EBADF, "child stdout closed unexpectedly");
            result = -1;
            break;
        }
    }
    cos_mutex_unlock(&p->stdout_lock);
    return result;
}

static int32_t cos_proc_try_wait_locked(ba_cos_proc *p, int32_t *out_exited, int32_t *out_code,
                                        int32_t *out_raw_code, int32_t *out_signal) {
    *out_exited = 0;
    *out_code = 0;
    if (out_raw_code) {
        *out_raw_code = 0;
    }
    if (out_signal) {
        *out_signal = 0;
    }
    if (p->reaped) {
        *out_exited = 1;
        *out_code = p->exit_code;
        if (out_raw_code) {
            *out_raw_code = p->raw_exit_code;
        }
        if (out_signal) {
            *out_signal = p->exit_signal;
        }
        return 0;
    }
    if (p->pid <= 0) {
        cos_set_error(ESRCH, "process not running");
        return -1;
    }
    int st = 0;
    pid_t r;
    do {
        r = waitpid((pid_t)p->pid, &st, WNOHANG);
    } while (r < 0 && errno == EINTR);
    if (r == 0) {
        return 0;
    }
    if (r < 0) {
        cos_set_os_error(errno, "waitpid");
        return -1;
    }
    cos_proc_record_wait(p, st);
    *out_exited = 1;
    *out_code = p->exit_code;
    if (out_raw_code) {
        *out_raw_code = p->raw_exit_code;
    }
    if (out_signal) {
        *out_signal = p->exit_signal;
    }
    return 0;
}

int32_t ba_cos_proc_try_wait(uint64_t handle, int32_t *out_exited, int32_t *out_code) {
    cos_clear_error();
    if (!out_exited || !out_code) {
        cos_set_error(EINVAL, "invalid try_wait output arguments");
        return -1;
    }
    *out_exited = 0;
    *out_code = 0;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->state_lock);
    int32_t exited = 0;
    int32_t code = 0;
    int32_t rc = cos_proc_try_wait_locked(p, &exited, &code, NULL, NULL);
    cos_mutex_unlock(&p->state_lock);
    if (rc != 0) {
        return -1;
    }
    *out_exited = exited;
    *out_code = code;
    return 0;
}

int32_t ba_cos_proc_try_wait_status(uint64_t handle, int32_t *out_exited, int32_t *out_code,
                                    int32_t *out_signal) {
    cos_clear_error();
    if (!out_exited || !out_code || !out_signal) {
        cos_set_error(EINVAL, "invalid try_wait_status output arguments");
        return -1;
    }
    *out_exited = 0;
    *out_code = 0;
    *out_signal = 0;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->state_lock);
    int32_t exited = 0;
    int32_t legacy_code = 0;
    int32_t raw_code = 0;
    int32_t signal = 0;
    int32_t rc = cos_proc_try_wait_locked(p, &exited, &legacy_code, &raw_code, &signal);
    cos_mutex_unlock(&p->state_lock);
    if (rc != 0) {
        return -1;
    }
    *out_exited = exited;
    *out_code = raw_code;
    *out_signal = signal;
    return 0;
}

int32_t ba_cos_proc_wait(uint64_t handle, int32_t *out_code) {
    cos_clear_error();
    if (!out_code) {
        cos_set_error(EINVAL, "invalid wait output argument");
        return -1;
    }
    *out_code = 0;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    for (;;) {
        cos_mutex_lock(&p->state_lock);
        if (p->reaped) {
            *out_code = p->exit_code;
            cos_mutex_unlock(&p->state_lock);
            return 0;
        }
        pid_t pid = (pid_t)p->pid;
        cos_mutex_unlock(&p->state_lock);
        if (pid <= 0) {
            cos_set_error(ESRCH, "process not running");
            return -1;
        }
        int st = 0;
        pid_t r = waitpid(pid, &st, 0);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == ECHILD) {
                cos_mutex_lock(&p->state_lock);
                if (p->reaped) {
                    *out_code = p->exit_code;
                    cos_mutex_unlock(&p->state_lock);
                    return 0;
                }
                cos_mutex_unlock(&p->state_lock);
            }
            cos_set_os_error(errno, "waitpid");
            return -1;
        }
        cos_mutex_lock(&p->state_lock);
        if (!p->reaped) {
            cos_proc_record_wait(p, st);
        }
        *out_code = p->exit_code;
        cos_mutex_unlock(&p->state_lock);
        return 0;
    }
}

int32_t ba_cos_proc_kill(uint64_t handle) {
    cos_clear_error();
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->state_lock);
    if (p->reaped) {
        cos_mutex_unlock(&p->state_lock);
        return 0;
    }
    int pid = p->pid;
    if (pid <= 0) {
        cos_mutex_unlock(&p->state_lock);
        return 0;
    }
    int rc = kill((pid_t)pid, SIGKILL);
    int e = errno;
    cos_mutex_unlock(&p->state_lock);
    if (rc != 0 && e != ESRCH) {
        cos_set_os_error(e, "kill");
        return -1;
    }
    return 0;
}

void ba_cos_proc_free(uint64_t handle) {
    if (handle == 0u) {
        return;
    }
    ba_cos_proc *p = (ba_cos_proc *)(uintptr_t)handle;
    if (p->magic != BA_COS_PROC_MAGIC) {
        return;
    }
    p->magic = 0u;
    if (p->stdin_fd >= 0) (void)close(p->stdin_fd);
    if (p->stdout_fd >= 0) (void)close(p->stdout_fd);
    if (p->stderr_fd >= 0) (void)close(p->stderr_fd);
    if (!p->reaped && p->pid > 0) {
        (void)kill((pid_t)p->pid, SIGKILL);
        int st = 0;
        while (waitpid((pid_t)p->pid, &st, 0) < 0 && errno == EINTR) {
        }
        cos_proc_record_wait(p, st);
    }
    cos_bytes_free(&p->line);
    cos_mutex_destroy(&p->state_lock);
    cos_mutex_destroy(&p->stdin_lock);
    cos_mutex_destroy(&p->stdout_lock);
    free(p);
}

int32_t ba_cos_proc_run_capture(const uint8_t *exe, size_t exe_len,
                                const uint8_t *argv, size_t argv_len,
                                const uint8_t *env_delta, size_t env_len,
                                const uint8_t *cwd, size_t cwd_len,
                                const int32_t *keep_fds, size_t keep_fds_len,
                                int32_t *out_code, uint64_t *out_stdout_h,
                                uint64_t *out_stdout_len, uint64_t *out_stderr_h,
                                uint64_t *out_stderr_len) {
    cos_clear_error();
    if (!out_code || !out_stdout_h || !out_stdout_len || !out_stderr_h || !out_stderr_len) {
        cos_set_error(EINVAL, "invalid run_capture output arguments");
        return -1;
    }
    *out_code = 0;
    *out_stdout_h = 0u;
    *out_stdout_len = 0u;
    *out_stderr_h = 0u;
    *out_stderr_len = 0u;
    ba_cos_proc *proc = NULL;
    uint64_t pid = 0u;
    int32_t rc = cos_proc_spawn_posix(exe, exe_len, argv, argv_len, env_delta, env_len,
                                       cwd, cwd_len, NULL, 0u, keep_fds, keep_fds_len,
                                       1, 1, &proc, &pid);
    if (rc != 0) {
        return rc;
    }
    ba_cos_bytes out;
    ba_cos_bytes err;
    memset(&out, 0, sizeof(out));
    memset(&err, 0, sizeof(err));
    int out_open = 1;
    int err_open = 1;
    int32_t result = -1;
    while (out_open || err_open) {
        struct pollfd fds[2];
        int idx_out = -1;
        int idx_err = -1;
        nfds_t nfds = 0u;
        if (out_open) {
            fds[nfds].fd = proc->stdout_fd;
            fds[nfds].events = POLLIN;
            fds[nfds].revents = 0;
            idx_out = (int)nfds;
            nfds++;
        }
        if (err_open) {
            fds[nfds].fd = proc->stderr_fd;
            fds[nfds].events = POLLIN;
            fds[nfds].revents = 0;
            idx_err = (int)nfds;
            nfds++;
        }
        int pr = poll(fds, nfds, -1);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            cos_set_os_error(errno, "poll capture fds");
            goto cap_done;
        }
        for (nfds_t i = 0u; i < nfds; i++) {
            if (fds[i].revents == 0) {
                continue;
            }
            int is_out = idx_out >= 0 && (int)i == idx_out;
            int is_err = idx_err >= 0 && (int)i == idx_err;
            if (!is_out && !is_err) {
                continue;
            }
            if (fds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                int fd = fds[i].fd;
                uint8_t chunk[65536];
                ssize_t r = read(fd, chunk, sizeof(chunk));
                if (r > 0) {
                    ba_cos_bytes *dst = is_out ? &out : &err;
                    if (cos_bytes_append(dst, chunk, (size_t)r) != 0) {
                        cos_set_error(ENOMEM, "capture buffer allocation failed");
                        goto cap_done;
                    }
                } else if (r == 0) {
                    if (is_out) {
                        (void)close(proc->stdout_fd);
                        proc->stdout_fd = -1;
                        out_open = 0;
                    } else {
                        (void)close(proc->stderr_fd);
                        proc->stderr_fd = -1;
                        err_open = 0;
                    }
                } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                    cos_set_os_error(errno, "read capture fd");
                    goto cap_done;
                }
            } else if (fds[i].revents & POLLNVAL) {
                if (is_out) {
                    out_open = 0;
                    proc->stdout_fd = -1;
                } else {
                    err_open = 0;
                    proc->stderr_fd = -1;
                }
            }
        }
    }
    {
        int32_t code = 0;
        if (ba_cos_proc_wait((uint64_t)(uintptr_t)proc, &code) != 0) {
            goto cap_done;
        }
        uint64_t h_out = 0u, h_err = 0u;
        uint64_t n_out = (uint64_t)out.len;
        uint64_t n_err = (uint64_t)err.len;
        if (out.len > 0u) {
            uint8_t *ptr = out.data;
            size_t len = out.len;
            out.data = NULL;
            out.len = 0u;
            out.cap = 0u;
            h_out = cos_buf_register_take(ptr, len);
            if (h_out == 0u) {
                goto cap_done;
            }
        }
        if (err.len > 0u) {
            uint8_t *ptr = err.data;
            size_t len = err.len;
            err.data = NULL;
            err.len = 0u;
            err.cap = 0u;
            h_err = cos_buf_register_take(ptr, len);
            if (h_err == 0u) {
                if (h_out != 0u) ba_cos_buf_free(h_out);
                goto cap_done;
            }
        }
        *out_code = code;
        *out_stdout_h = h_out;
        *out_stdout_len = n_out;
        *out_stderr_h = h_err;
        *out_stderr_len = n_err;
        result = 0;
    }
cap_done:
    cos_bytes_free(&out);
    cos_bytes_free(&err);
    if (result != 0) {
        if (proc->stdout_fd >= 0) {
            (void)close(proc->stdout_fd);
            proc->stdout_fd = -1;
        }
        if (proc->stderr_fd >= 0) {
            (void)close(proc->stderr_fd);
            proc->stderr_fd = -1;
        }
        if (!proc->reaped && proc->pid > 0) {
            (void)kill((pid_t)proc->pid, SIGKILL);
            int st = 0;
            while (waitpid((pid_t)proc->pid, &st, 0) < 0 && errno == EINTR) {
            }
            cos_proc_record_wait(proc, st);
        }
    }
    ba_cos_proc_free((uint64_t)(uintptr_t)proc);
    return result;
}
#endif /* !_WIN32 */

/* =========================================================================
 * Process supervisor — Windows
 * ========================================================================= */
#ifdef _WIN32
typedef struct ba_cos_proc {
    uint32_t magic;
    DWORD pid;
    HANDLE process;
    HANDLE job;
    HANDLE stdin_w;
    HANDLE stdout_r;
    HANDLE stderr_r;
    int eof;
    int exited;
    int32_t exit_code;
    int32_t exit_signal;
    ba_cos_bytes line;
    ba_cos_mutex state_lock;
    ba_cos_mutex stdin_lock;
    ba_cos_mutex stdout_lock;
} ba_cos_proc;

typedef struct ba_cos_wstr {
    wchar_t *data;
    size_t len;
    size_t cap;
} ba_cos_wstr;

static void cos_wstr_free(ba_cos_wstr *s) {
    free(s->data);
    s->data = NULL;
    s->len = 0u;
    s->cap = 0u;
}

static int cos_wstr_reserve(ba_cos_wstr *s, size_t add) {
    if (add > SIZE_MAX - s->len - 1u) {
        return -1;
    }
    size_t need = s->len + add + 1u;
    if (need <= s->cap) {
        return 0;
    }
    size_t cap = s->cap ? s->cap : 64u;
    while (cap < need) {
        if (cap > SIZE_MAX / 2u) {
            cap = need;
            break;
        }
        cap *= 2u;
    }
    wchar_t *grown = (wchar_t *)realloc(s->data, cap * sizeof(wchar_t));
    if (!grown) {
        return -1;
    }
    s->data = grown;
    s->cap = cap;
    return 0;
}

static int cos_wstr_push(ba_cos_wstr *s, wchar_t ch) {
    if (cos_wstr_reserve(s, 1u) != 0) {
        return -1;
    }
    s->data[s->len++] = ch;
    s->data[s->len] = L'\0';
    return 0;
}

static int cos_wstr_push_ws(ba_cos_wstr *s, const wchar_t *w, size_t n) {
    if (n == 0u) {
        return 0;
    }
    if (cos_wstr_reserve(s, n) != 0) {
        return -1;
    }
    memcpy(s->data + s->len, w, n * sizeof(wchar_t));
    s->len += n;
    s->data[s->len] = L'\0';
    return 0;
}

static int cos_win_quote_arg(ba_cos_wstr *cmd, const wchar_t *arg) {
    size_t n = wcslen(arg);
    int need_quote = n == 0u;
    for (size_t i = 0u; i < n && !need_quote; i++) {
        wchar_t c = arg[i];
        if (c == L' ' || c == L'\t' || c == L'\n' || c == L'\v' || c == L'"') {
            need_quote = 1;
        }
    }
    if (!need_quote) {
        return cos_wstr_push_ws(cmd, arg, n);
    }
    if (cos_wstr_push(cmd, L'"') != 0) {
        return -1;
    }
    size_t bs = 0u;
    for (size_t i = 0u; i < n; i++) {
        wchar_t c = arg[i];
        if (c == L'\\') {
            bs++;
        } else if (c == L'"') {
            for (size_t j = 0u; j < bs * 2u + 1u; j++) {
                if (cos_wstr_push(cmd, L'\\') != 0) return -1;
            }
            bs = 0u;
            if (cos_wstr_push(cmd, L'"') != 0) return -1;
        } else {
            for (size_t j = 0u; j < bs; j++) {
                if (cos_wstr_push(cmd, L'\\') != 0) return -1;
            }
            bs = 0u;
            if (cos_wstr_push(cmd, c) != 0) return -1;
        }
    }
    for (size_t j = 0u; j < bs * 2u; j++) {
        if (cos_wstr_push(cmd, L'\\') != 0) return -1;
    }
    return cos_wstr_push(cmd, L'"');
}

static int cos_win_build_cmdline(const wchar_t *exe_w, const ba_cos_strlist *args,
                                 wchar_t **out_cmdline) {
    *out_cmdline = NULL;
    ba_cos_wstr cmd;
    memset(&cmd, 0, sizeof(cmd));
    if (cos_wstr_push(&cmd, 0) != 0) {
        goto fail_oom;
    }
    cmd.len = 0u;
    if (cos_win_quote_arg(&cmd, exe_w) != 0) {
        goto fail_oom;
    }
    for (size_t i = 0u; i < args->count; i++) {
        if (cos_wstr_push(&cmd, L' ') != 0) {
            goto fail_oom;
        }
        wchar_t *arg_w = NULL;
        if (cos_utf8_to_wide((const uint8_t *)args->items[i], strlen(args->items[i]), &arg_w) != 0) {
            cos_wstr_free(&cmd);
            return -1;
        }
        int rc = cos_win_quote_arg(&cmd, arg_w);
        free(arg_w);
        if (rc != 0) {
            goto fail_oom;
        }
    }
    if (cos_wstr_push(&cmd, L'\0') != 0) {
        goto fail_oom;
    }
    *out_cmdline = cmd.data;
    return 0;
fail_oom:
    cos_wstr_free(&cmd);
    cos_set_error(ENOMEM, "command line allocation failed");
    return -1;
}

static wchar_t cos_wchar_lower(wchar_t c) {
    if (c >= L'A' && c <= L'Z') {
        return (wchar_t)(c - L'A' + L'a');
    }
    return c;
}

static int cos_win_env_split_w(const wchar_t *item, size_t *key_len, int *has_eq) {
    size_t len = wcslen(item);
    const wchar_t *eq = wcschr(item, L'=');
    if (!eq) {
        if (len == 0u) {
            return -1;
        }
        *key_len = len;
        *has_eq = 0;
        return 0;
    }
    size_t kl = (size_t)(eq - item);
    if (kl == 0u) {
        return -1;
    }
    *key_len = kl;
    *has_eq = 1;
    return 0;
}

static int cos_win_env_key_eq(const wchar_t *entry, const wchar_t *key, size_t key_len) {
    size_t i = 0u;
    while (i < key_len) {
        if (cos_wchar_lower(entry[i]) != cos_wchar_lower(key[i])) {
            return 0;
        }
        i++;
    }
    return entry[i] == L'=';
}

static int cos_win_build_env_block(const ba_cos_strlist *delta, wchar_t **out_block) {
    *out_block = NULL;
    size_t n = delta->count;
    if (n == 0u) {
        return 0;
    }
    wchar_t **witems = (wchar_t **)calloc(n, sizeof(wchar_t *));
    if (!witems) {
        cos_set_error(ENOMEM, "environment allocation failed");
        return -1;
    }
    int rc = 0;
    for (size_t i = 0u; i < n; i++) {
        if (cos_utf8_to_wide((const uint8_t *)delta->items[i], strlen(delta->items[i]),
                             &witems[i]) != 0) {
            rc = -1;
            break;
        }
        size_t kl = 0u;
        int eq = 0;
        if (cos_win_env_split_w(witems[i], &kl, &eq) != 0) {
            cos_set_error(EINVAL, "invalid environment delta entry");
            rc = -1;
            break;
        }
    }
    if (rc != 0) {
        for (size_t i = 0u; i < n; i++) free(witems[i]);
        free(witems);
        return -1;
    }
    ba_cos_wstr block;
    memset(&block, 0, sizeof(block));
    LPWCH base = GetEnvironmentStringsW();
    if (base) {
        const wchar_t *p = base;
        while (*p != L'\0') {
            size_t elen = wcslen(p);
            size_t key_len = 0u;
            while (key_len < elen && p[key_len] != L'=') {
                key_len++;
            }
            int drop = 0;
            for (size_t i = 0u; i < n; i++) {
                size_t kl = 0u;
                int eq = 0;
                (void)cos_win_env_split_w(witems[i], &kl, &eq);
                if (key_len == kl && cos_win_env_key_eq(p, witems[i], kl)) {
                    drop = 1;
                    break;
                }
            }
            if (!drop) {
                if (cos_wstr_push_ws(&block, p, elen) != 0 ||
                    cos_wstr_push(&block, L'\0') != 0) {
                    rc = -1;
                    break;
                }
            }
            p += elen + 1u;
        }
        FreeEnvironmentStringsW(base);
    }
    for (size_t i = 0u; i < n && rc == 0; i++) {
        size_t kl = 0u;
        int eq = 0;
        (void)cos_win_env_split_w(witems[i], &kl, &eq);
        if (!eq) {
            continue;
        }
        int superseded = 0;
        for (size_t j = i + 1u; j < n; j++) {
            size_t kl2 = 0u;
            int eq2 = 0;
            (void)cos_win_env_split_w(witems[j], &kl2, &eq2);
            if (kl2 == kl && cos_win_env_key_eq(witems[i], witems[j], kl)) {
                superseded = 1;
                break;
            }
        }
        if (!superseded) {
            size_t elen = wcslen(witems[i]);
            if (cos_wstr_push_ws(&block, witems[i], elen) != 0 ||
                cos_wstr_push(&block, L'\0') != 0) {
                rc = -1;
            }
        }
    }
    for (size_t i = 0u; i < n; i++) free(witems[i]);
    free(witems);
    if (rc != 0) {
        cos_wstr_free(&block);
        cos_set_error(ENOMEM, "environment block allocation failed");
        return -1;
    }
    if (block.len == 0u) {
        if (cos_wstr_push(&block, L'\0') != 0) {
            cos_wstr_free(&block);
            cos_set_error(ENOMEM, "environment block allocation failed");
            return -1;
        }
    }
    if (cos_wstr_push(&block, L'\0') != 0) {
        cos_wstr_free(&block);
        cos_set_error(ENOMEM, "environment block allocation failed");
        return -1;
    }
    *out_block = block.data;
    return 0;
}

static ba_cos_proc *cos_proc_lookup(uint64_t handle) {
    if (handle == 0u) {
        cos_set_error(EINVAL, "invalid process handle");
        return NULL;
    }
    ba_cos_proc *p = (ba_cos_proc *)(uintptr_t)handle;
    if (p->magic != BA_COS_PROC_MAGIC) {
        cos_set_error(EINVAL, "invalid process handle");
        return NULL;
    }
    return p;
}

static int32_t cos_proc_spawn_win(const uint8_t *exe, size_t exe_len,
                                  const uint8_t *argv, size_t argv_len,
                                  const uint8_t *env_delta, size_t env_len,
                                  const uint8_t *cwd, size_t cwd_len,
                                  const uint8_t *stderr_path, size_t stderr_len,
                                  const int32_t *keep_fds, size_t keep_fds_len,
                                  int capture_stderr_pipe, int stdin_null,
                                  ba_cos_proc **out_proc, uint64_t *out_pid) {
    if (!out_proc || !out_pid) {
        cos_set_error(EINVAL, "invalid spawn output arguments");
        return -1;
    }
    *out_proc = NULL;
    *out_pid = 0u;
    if (keep_fds_len > 0u) {
        (void)keep_fds;
        cos_set_error(ENOTSUP, "keep_fds inheritance is unsupported on Windows");
        return -1;
    }
    ba_cos_strlist args;
    ba_cos_strlist delta;
    memset(&args, 0, sizeof(args));
    memset(&delta, 0, sizeof(delta));
    wchar_t *exe_w = NULL;
    wchar_t *cwd_w = NULL;
    wchar_t *cmdline = NULL;
    wchar_t *env_block = NULL;
    wchar_t *stderr_w = NULL;
    HANDLE in_r = NULL, in_w = NULL;
    HANDLE out_r = NULL, out_w = NULL;
    HANDLE err_r = NULL, err_w = NULL;
    HANDLE stderr_h = NULL;
    LPPROC_THREAD_ATTRIBUTE_LIST attr_list = NULL;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi));
    ba_cos_proc *proc = NULL;
    int32_t result = -1;
    HANDLE inherit[3];
    DWORD inherit_n = 0u;

    if (cos_utf8_to_wide(exe, exe_len, &exe_w) != 0) {
        goto done;
    }
    if (wcslen(exe_w) == 0u) {
        cos_set_error(EINVAL, "empty executable path");
        goto done;
    }
    if (cos_parse_packed(argv, argv_len, &args) != 0) {
        goto done;
    }
    if (cos_parse_packed(env_delta, env_len, &delta) != 0) {
        goto done;
    }
    if (cwd_len > 0u) {
        if (cos_utf8_to_wide(cwd, cwd_len, &cwd_w) != 0) {
            goto done;
        }
    }
    if (cos_win_build_cmdline(exe_w, &args, &cmdline) != 0) {
        goto done;
    }
    if (delta.count > 0u) {
        if (cos_win_build_env_block(&delta, &env_block) != 0) {
            goto done;
        }
    }
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = (DWORD)sizeof(sa);
    sa.bInheritHandle = TRUE;

    if (stdin_null) {
        in_r = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (in_r == INVALID_HANDLE_VALUE) {
            in_r = NULL;
            cos_set_win_error("open NUL stdin");
            goto done;
        }
        inherit[inherit_n++] = in_r;
    } else {
        if (!CreatePipe(&in_r, &in_w, &sa, 0)) {
            in_r = NULL;
            in_w = NULL;
            cos_set_win_error("CreatePipe stdin");
            goto done;
        }
        if (!SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0)) {
            cos_set_win_error("SetHandleInformation stdin");
            goto done;
        }
        inherit[inherit_n++] = in_r;
    }
    if (!CreatePipe(&out_r, &out_w, &sa, 0)) {
        out_r = NULL;
        out_w = NULL;
        cos_set_win_error("CreatePipe stdout");
        goto done;
    }
    if (!SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0)) {
        cos_set_win_error("SetHandleInformation stdout");
        goto done;
    }
    inherit[inherit_n++] = out_w;

    if (capture_stderr_pipe) {
        if (!CreatePipe(&err_r, &err_w, &sa, 0)) {
            err_r = NULL;
            err_w = NULL;
            cos_set_win_error("CreatePipe stderr");
            goto done;
        }
        if (!SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0)) {
            cos_set_win_error("SetHandleInformation stderr");
            goto done;
        }
        stderr_h = err_w;
        inherit[inherit_n++] = err_w;
    } else if (stderr_len == 0u) {
        stderr_h = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (stderr_h == INVALID_HANDLE_VALUE) {
            stderr_h = NULL;
            cos_set_win_error("open NUL stderr");
            goto done;
        }
        inherit[inherit_n++] = stderr_h;
    } else if (stderr_len == 1u && stderr_path && stderr_path[0] == '-') {
        HANDLE parent_err = GetStdHandle(STD_ERROR_HANDLE);
        if (!parent_err || parent_err == INVALID_HANDLE_VALUE) {
            stderr_h = CreateFileW(L"NUL", GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            if (stderr_h == INVALID_HANDLE_VALUE) {
                stderr_h = NULL;
                cos_set_win_error("open NUL stderr");
                goto done;
            }
            inherit[inherit_n++] = stderr_h;
        } else {
            if (!DuplicateHandle(GetCurrentProcess(), parent_err, GetCurrentProcess(),
                                 &stderr_h, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
                cos_set_win_error("DuplicateHandle stderr");
                goto done;
            }
            inherit[inherit_n++] = stderr_h;
        }
    } else {
        if (cos_utf8_to_wide(stderr_path, stderr_len, &stderr_w) != 0) {
            goto done;
        }
        if (cos_win_mkdir_parents(stderr_w) != 0) {
            goto done;
        }
        stderr_h = CreateFileW(stderr_w, FILE_APPEND_DATA,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (stderr_h == INVALID_HANDLE_VALUE) {
            stderr_h = NULL;
            cos_set_win_error("open stderr log");
            goto done;
        }
        inherit[inherit_n++] = stderr_h;
    }

    proc = (ba_cos_proc *)calloc(1u, sizeof(*proc));
    if (!proc) {
        cos_set_error(ENOMEM, "process handle allocation failed");
        goto done;
    }
    proc->magic = BA_COS_PROC_MAGIC;
    proc->pid = 0;
    proc->process = NULL;
    proc->job = NULL;
    proc->stdin_w = NULL;
    proc->stdout_r = NULL;
    proc->stderr_r = NULL;
    proc->exit_code = 0;
    proc->exit_signal = 0;
    cos_mutex_init(&proc->state_lock);
    cos_mutex_init(&proc->stdin_lock);
    cos_mutex_init(&proc->stdout_lock);

    STARTUPINFOEXW si;
    memset(&si, 0, sizeof(si));
    si.StartupInfo.cb = (DWORD)sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = in_r;
    si.StartupInfo.hStdOutput = out_w;
    si.StartupInfo.hStdError = stderr_h;
    SIZE_T attr_size = 0u;
    (void)InitializeProcThreadAttributeList(NULL, 1u, 0u, &attr_size);
    attr_list = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size ? attr_size : 1u);
    if (!attr_list ||
        !InitializeProcThreadAttributeList(attr_list, 1u, 0u, &attr_size) ||
        !UpdateProcThreadAttribute(attr_list, 0u, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   inherit, (SIZE_T)inherit_n * sizeof(HANDLE),
                                   NULL, NULL)) {
        cos_set_win_error("proc thread attribute list");
        goto done;
    }
    si.lpAttributeList = attr_list;
    DWORD flags = CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW |
                  EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED;
    if (!CreateProcessW(exe_w, cmdline, NULL, NULL, TRUE, flags,
                        env_block ? env_block : NULL, cwd_w ? cwd_w : NULL,
                        &si.StartupInfo, &pi)) {
        cos_set_win_error("CreateProcessW");
        goto done;
    }
    {
        HANDLE job = CreateJobObjectW(NULL, NULL);
        if (!job) {
            cos_set_win_error("CreateJobObjectW");
            (void)TerminateProcess(pi.hProcess, 1);
            (void)WaitForSingleObject(pi.hProcess, INFINITE);
            goto done;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jli;
        memset(&jli, 0, sizeof(jli));
        jli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jli,
                                     (DWORD)sizeof(jli)) ||
            !AssignProcessToJobObject(job, pi.hProcess)) {
            cos_set_win_error("assign job object");
            (void)CloseHandle(job);
            (void)TerminateProcess(pi.hProcess, 1);
            (void)WaitForSingleObject(pi.hProcess, INFINITE);
            goto done;
        }
        if (ResumeThread(pi.hThread) == (DWORD)-1) {
            cos_set_win_error("ResumeThread");
            (void)CloseHandle(job);
            (void)TerminateProcess(pi.hProcess, 1);
            (void)WaitForSingleObject(pi.hProcess, INFINITE);
            goto done;
        }
        (void)CloseHandle(pi.hThread);
        pi.hThread = NULL;
        proc->job = job;
    }
    proc->pid = pi.dwProcessId;
    proc->process = pi.hProcess;
    pi.hProcess = NULL;
    proc->stdin_w = in_w;
    proc->stdout_r = out_r;
    proc->stderr_r = capture_stderr_pipe ? err_r : NULL;
    in_w = NULL;
    out_r = NULL;
    err_r = NULL;

    if (in_r) (void)CloseHandle(in_r);
    if (out_w) (void)CloseHandle(out_w);
    if (err_w) (void)CloseHandle(err_w);
    if (!capture_stderr_pipe && stderr_h) (void)CloseHandle(stderr_h);
    in_r = out_w = err_w = stderr_h = NULL;

    *out_proc = proc;
    *out_pid = (uint64_t)pi.dwProcessId;
    proc = NULL;
    result = 0;

done:
    if (pi.hThread) (void)CloseHandle(pi.hThread);
    if (pi.hProcess) (void)CloseHandle(pi.hProcess);
    if (in_r) (void)CloseHandle(in_r);
    if (in_w) (void)CloseHandle(in_w);
    if (out_r) (void)CloseHandle(out_r);
    if (out_w) (void)CloseHandle(out_w);
    if (err_r) (void)CloseHandle(err_r);
    if (err_w) (void)CloseHandle(err_w);
    if (stderr_h && stderr_h != err_w) (void)CloseHandle(stderr_h);
    if (attr_list) {
        DeleteProcThreadAttributeList(attr_list);
        free(attr_list);
    }
    if (proc) {
        free(proc);
    }
    free(exe_w);
    free(cwd_w);
    free(cmdline);
    free(env_block);
    free(stderr_w);
    cos_strlist_free(&args);
    cos_strlist_free(&delta);
    return result;
}

void ba_cos_proc_free(uint64_t handle);

int32_t ba_cos_proc_spawn(const uint8_t *exe, size_t exe_len,
                          const uint8_t *argv, size_t argv_len,
                          const uint8_t *env_delta, size_t env_len,
                          const uint8_t *cwd, size_t cwd_len,
                          const uint8_t *stderr_path, size_t stderr_len,
                          const int32_t *keep_fds, size_t keep_fds_len,
                          uint64_t *out_handle, uint64_t *out_pid) {
    cos_clear_error();
    ba_cos_proc *proc = NULL;
    uint64_t pid = 0u;
    int32_t rc = cos_proc_spawn_win(exe, exe_len, argv, argv_len, env_delta, env_len,
                                    cwd, cwd_len, stderr_path, stderr_len,
                                    keep_fds, keep_fds_len, 0, 0, &proc, &pid);
    if (rc != 0) {
        return rc;
    }
    if (!out_handle || !out_pid) {
        cos_set_error(EINVAL, "spawn output pointers are null");
        ba_cos_proc_free((uint64_t)(uintptr_t)proc);
        return -1;
    }
    *out_handle = (uint64_t)(uintptr_t)proc;
    *out_pid = pid;
    return 0;
}

int32_t ba_cos_proc_write(uint64_t handle, const uint8_t *data, size_t len) {
    cos_clear_error();
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    if (len > 0u && !data) {
        cos_set_error(EINVAL, "null write buffer");
        return -1;
    }
    if (len == 0u) {
        return 0;
    }
    cos_mutex_lock(&p->stdin_lock);
    HANDLE h = p->stdin_w;
    if (!h) {
        cos_mutex_unlock(&p->stdin_lock);
        cos_set_error(EPIPE, "process stdin is closed");
        return -1;
    }
    size_t done = 0u;
    int failed = 0;
    while (done < len) {
        DWORD chunk = (DWORD)((len - done) > 0x40000000u ? 0x40000000u : (len - done));
        DWORD wrote = 0;
        if (!WriteFile(h, data + done, chunk, &wrote, NULL) || wrote == 0) {
            failed = 1;
            break;
        }
        done += (size_t)wrote;
    }
    if (failed) {
        cos_set_win_error("write child stdin");
    }
    cos_mutex_unlock(&p->stdin_lock);
    return failed ? -1 : 0;
}

int32_t ba_cos_proc_close_stdin(uint64_t handle) {
    cos_clear_error();
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->stdin_lock);
    if (p->stdin_w) {
        (void)CloseHandle(p->stdin_w);
        p->stdin_w = NULL;
    }
    cos_mutex_unlock(&p->stdin_lock);
    return 0;
}

static uint64_t cos_now_ms_win(void) {
    return ba_cos_monotonic_ns() / 1000000ULL;
}

typedef struct ba_cos_io_status_block {
    union {
        int32_t status;
        void *pointer;
    } u;
    uintptr_t information;
} ba_cos_io_status_block;

typedef struct ba_cos_file_pipe_local_info {
    uint32_t named_pipe_type;
    uint32_t named_pipe_configuration;
    uint32_t maximum_instances;
    uint32_t current_instances;
    uint32_t inbound_quota;
    uint32_t read_data_available;
    uint32_t outbound_quota;
    uint32_t write_quota_available;
    uint32_t named_pipe_state;
    uint32_t named_pipe_end;
} ba_cos_file_pipe_local_info;

typedef int32_t (WINAPI *ba_cos_nt_query_information_file_fn)(
    HANDLE, ba_cos_io_status_block *, void *, uint32_t, uint32_t);

static int cos_win_pipe_write_available(HANDLE h, uint64_t *out_avail) {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (!ntdll) {
        return -1;
    }
    FARPROC proc = GetProcAddress(ntdll, "NtQueryInformationFile");
    if (!proc) {
        return -1;
    }
    ba_cos_nt_query_information_file_fn query = NULL;
    {
        size_t n = sizeof(query) < sizeof(proc) ? sizeof(query) : sizeof(proc);
        memcpy(&query, &proc, n);
    }
    if (!query) {
        return -1;
    }
    ba_cos_io_status_block iosb;
    memset(&iosb, 0, sizeof(iosb));
    ba_cos_file_pipe_local_info info;
    memset(&info, 0, sizeof(info));
    int32_t status = query(h, &iosb, &info, (uint32_t)sizeof(info), 24u);
    if (status < 0) {
        return -1;
    }
    *out_avail = (uint64_t)info.write_quota_available;
    return 0;
}

int32_t ba_cos_proc_write_poll(uint64_t handle, const uint8_t *data, size_t len,
                               int64_t poll_ms, uint64_t *out_written) {
    cos_clear_error();
    if (!out_written) {
        cos_set_error(EINVAL, "invalid write_poll output argument");
        return -1;
    }
    *out_written = 0u;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    if (len > 0u && !data) {
        cos_set_error(EINVAL, "null write buffer");
        return -1;
    }
    if (len == 0u) {
        return 0;
    }
    cos_mutex_lock(&p->stdin_lock);
    HANDLE h = p->stdin_w;
    if (!h) {
        cos_mutex_unlock(&p->stdin_lock);
        cos_set_error(EPIPE, "process stdin is closed");
        return -1;
    }
    int infinite = poll_ms < 0;
    int immediate = poll_ms == 0;
    uint64_t deadline = 0u;
    if (!infinite && !immediate) {
        uint64_t now = cos_now_ms_win();
        uint64_t want = (uint64_t)poll_ms;
        deadline = want > UINT64_MAX - now ? UINT64_MAX : now + want;
    }
    size_t done = 0u;
    int32_t result = -1;
    DWORD win_err = 0;
    for (;;) {
        uint64_t avail = 0u;
        if (cos_win_pipe_write_available(h, &avail) != 0) {
            cos_mutex_unlock(&p->stdin_lock);
            cos_set_error(ENOTSUP, "query pipe write availability");
            return -1;
        }
        if (avail > 0u) {
            size_t want = (size_t)(avail < (uint64_t)len ? avail : len);
            if (want > 0x40000000u) {
                want = 0x40000000u;
            }
            DWORD wrote = 0;
            if (!WriteFile(h, data, (DWORD)want, &wrote, NULL) || wrote == 0u) {
                win_err = GetLastError();
                if (win_err == ERROR_BROKEN_PIPE || win_err == ERROR_NO_DATA ||
                    win_err == ERROR_PIPE_NOT_CONNECTED) {
                    cos_mutex_unlock(&p->stdin_lock);
                    cos_set_error(EPIPE, "process stdin is closed");
                    return -1;
                }
                result = -1;
                break;
            }
            done = (size_t)wrote;
            result = 0;
            break;
        }
        if (immediate) {
            result = 1;
            break;
        }
        if (!infinite) {
            uint64_t now = cos_now_ms_win();
            if (now >= deadline) {
                result = 1;
                break;
            }
            uint64_t rem = deadline - now;
            Sleep(rem > 1u ? 1u : (DWORD)rem);
        } else {
            Sleep(1u);
        }
    }
    cos_mutex_unlock(&p->stdin_lock);
    *out_written = (uint64_t)done;
    if (result < 0) {
        cos_set_win_error_extra(win_err, "write_poll child stdin");
        return -1;
    }
    return result;
}

int32_t ba_cos_proc_read_line(uint64_t handle, int64_t poll_ms,
                              uint64_t *out_buf, uint64_t *out_len) {
    cos_clear_error();
    if (!out_buf || !out_len) {
        cos_set_error(EINVAL, "invalid read_line output arguments");
        return -1;
    }
    *out_buf = 0u;
    *out_len = 0u;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    int infinite = poll_ms < 0;
    uint64_t deadline = 0u;
    if (!infinite) {
        uint64_t now = cos_now_ms_win();
        uint64_t want = (uint64_t)poll_ms;
        deadline = want > UINT64_MAX - now ? UINT64_MAX : now + want;
    }
    cos_mutex_lock(&p->stdout_lock);
    int32_t result = -1;
    for (;;) {
        if (p->line.len > 0u) {
            uint8_t *nl = (uint8_t *)memchr(p->line.data, '\n', p->line.len);
            if (nl) {
                size_t pos = (size_t)(nl - p->line.data);
                size_t take = pos;
                if (take > 0u && p->line.data[take - 1u] == '\r') {
                    take--;
                }
                uint64_t h = take > 0u ? cos_buf_register_copy(p->line.data, take) : 0u;
                if (take > 0u && h == 0u) {
                    result = -1;
                    break;
                }
                size_t consumed = pos + 1u;
                memmove(p->line.data, p->line.data + consumed, p->line.len - consumed);
                p->line.len -= consumed;
                *out_buf = h;
                *out_len = (uint64_t)take;
                result = 0;
                break;
            }
        }
        if (p->eof) {
            if (p->line.len > 0u) {
                size_t take = p->line.len;
                uint64_t h = cos_buf_register_copy(p->line.data, take);
                if (h == 0u) {
                    result = -1;
                    break;
                }
                p->line.len = 0u;
                *out_buf = h;
                *out_len = (uint64_t)take;
                result = 0;
                break;
            }
            result = 2;
            break;
        }
        if (!p->stdout_r) {
            p->eof = 1;
            continue;
        }
        DWORD avail = 0;
        if (!PeekNamedPipe(p->stdout_r, NULL, 0, NULL, &avail, NULL)) {
            DWORD err = GetLastError();
            if (err == ERROR_BROKEN_PIPE || err == ERROR_PIPE_NOT_CONNECTED ||
                err == ERROR_NO_DATA) {
                p->eof = 1;
                continue;
            }
            cos_set_win_error_extra(err, "PeekNamedPipe");
            result = -1;
            break;
        }
        if (avail > 0u) {
            DWORD want = avail > 65536u ? 65536u : avail;
            if (cos_bytes_reserve(&p->line, (size_t)want) != 0) {
                cos_set_error(ENOMEM, "line buffer allocation failed");
                result = -1;
                break;
            }
            DWORD got = 0;
            if (!ReadFile(p->stdout_r, p->line.data + p->line.len, want, &got, NULL)) {
                DWORD err = GetLastError();
                if (err == ERROR_BROKEN_PIPE || err == ERROR_PIPE_NOT_CONNECTED ||
                    err == ERROR_NO_DATA) {
                    p->eof = 1;
                    continue;
                }
                cos_set_win_error_extra(err, "ReadFile child stdout");
                result = -1;
                break;
            }
            if (got == 0u) {
                p->eof = 1;
                continue;
            }
            p->line.len += (size_t)got;
            continue;
        }
        if (poll_ms == 0) {
            result = 1;
            break;
        }
        if (!infinite) {
            uint64_t now = cos_now_ms_win();
            if (now >= deadline) {
                result = 1;
                break;
            }
            uint64_t rem = deadline - now;
            Sleep(rem > 1u ? 1u : (DWORD)rem);
        } else {
            Sleep(1u);
        }
    }
    cos_mutex_unlock(&p->stdout_lock);
    return result;
}

int32_t ba_cos_proc_try_wait(uint64_t handle, int32_t *out_exited, int32_t *out_code) {
    cos_clear_error();
    if (!out_exited || !out_code) {
        cos_set_error(EINVAL, "invalid try_wait output arguments");
        return -1;
    }
    *out_exited = 0;
    *out_code = 0;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->state_lock);
    if (p->exited) {
        *out_exited = 1;
        *out_code = p->exit_code;
        cos_mutex_unlock(&p->state_lock);
        return 0;
    }
    if (!p->process) {
        cos_mutex_unlock(&p->state_lock);
        cos_set_error(ECHILD, "process handle closed");
        return -1;
    }
    DWORD w = WaitForSingleObject(p->process, 0u);
    if (w == WAIT_TIMEOUT) {
        cos_mutex_unlock(&p->state_lock);
        *out_exited = 0;
        *out_code = 0;
        return 0;
    }
    if (w != WAIT_OBJECT_0) {
        cos_set_win_error("WaitForSingleObject");
        cos_mutex_unlock(&p->state_lock);
        return -1;
    }
    DWORD code = 0;
    if (!GetExitCodeProcess(p->process, &code)) {
        cos_set_win_error("GetExitCodeProcess");
        cos_mutex_unlock(&p->state_lock);
        return -1;
    }
    p->exited = 1;
    p->exit_code = (int32_t)code;
    p->exit_signal = 0;
    *out_exited = 1;
    *out_code = p->exit_code;
    cos_mutex_unlock(&p->state_lock);
    return 0;
}

int32_t ba_cos_proc_try_wait_status(uint64_t handle, int32_t *out_exited, int32_t *out_code,
                                    int32_t *out_signal) {
    cos_clear_error();
    if (!out_exited || !out_code || !out_signal) {
        cos_set_error(EINVAL, "invalid try_wait_status output arguments");
        return -1;
    }
    *out_signal = 0;
    int32_t rc = ba_cos_proc_try_wait(handle, out_exited, out_code);
    if (rc != 0) {
        return -1;
    }
    *out_signal = 0;
    return 0;
}

int32_t ba_cos_proc_wait(uint64_t handle, int32_t *out_code) {
    cos_clear_error();
    if (!out_code) {
        cos_set_error(EINVAL, "invalid wait output argument");
        return -1;
    }
    *out_code = 0;
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->state_lock);
    if (p->exited) {
        *out_code = p->exit_code;
        cos_mutex_unlock(&p->state_lock);
        return 0;
    }
    HANDLE h = p->process;
    cos_mutex_unlock(&p->state_lock);
    if (!h) {
        cos_set_error(ECHILD, "process handle closed");
        return -1;
    }
    DWORD w = WaitForSingleObject(h, INFINITE);
    if (w != WAIT_OBJECT_0) {
        cos_set_win_error("WaitForSingleObject");
        return -1;
    }
    DWORD code = 0;
    if (!GetExitCodeProcess(h, &code)) {
        cos_set_win_error("GetExitCodeProcess");
        return -1;
    }
    cos_mutex_lock(&p->state_lock);
    p->exited = 1;
    p->exit_code = (int32_t)code;
    p->exit_signal = 0;
    *out_code = p->exit_code;
    cos_mutex_unlock(&p->state_lock);
    return 0;
}

int32_t ba_cos_proc_kill(uint64_t handle) {
    cos_clear_error();
    ba_cos_proc *p = cos_proc_lookup(handle);
    if (!p) {
        return -1;
    }
    cos_mutex_lock(&p->state_lock);
    if (p->exited) {
        cos_mutex_unlock(&p->state_lock);
        return 0;
    }
    if (p->process && WaitForSingleObject(p->process, 0u) == WAIT_OBJECT_0) {
        p->exited = 1;
        DWORD code = 0;
        if (GetExitCodeProcess(p->process, &code)) {
            p->exit_code = (int32_t)code;
        }
        cos_mutex_unlock(&p->state_lock);
        return 0;
    }
    BOOL ok = 0;
    if (p->job) {
        ok = TerminateJobObject(p->job, 1u);
    } else if (p->process) {
        ok = TerminateProcess(p->process, 1u);
    }
    if (!ok) {
        DWORD err = GetLastError();
        if (p->process && WaitForSingleObject(p->process, 0u) == WAIT_OBJECT_0) {
            cos_mutex_unlock(&p->state_lock);
            return 0;
        }
        cos_set_win_error_extra(err, "terminate process");
        cos_mutex_unlock(&p->state_lock);
        return -1;
    }
    cos_mutex_unlock(&p->state_lock);
    return 0;
}

void ba_cos_proc_free(uint64_t handle) {
    if (handle == 0u) {
        return;
    }
    ba_cos_proc *p = (ba_cos_proc *)(uintptr_t)handle;
    if (p->magic != BA_COS_PROC_MAGIC) {
        return;
    }
    p->magic = 0u;
    if (p->stdin_w) (void)CloseHandle(p->stdin_w);
    if (p->stdout_r) (void)CloseHandle(p->stdout_r);
    if (p->stderr_r) (void)CloseHandle(p->stderr_r);
    if (p->job) (void)CloseHandle(p->job);
    if (p->process) (void)CloseHandle(p->process);
    cos_bytes_free(&p->line);
    cos_mutex_destroy(&p->state_lock);
    cos_mutex_destroy(&p->stdin_lock);
    cos_mutex_destroy(&p->stdout_lock);
    free(p);
}

typedef struct ba_cos_win_reader {
    HANDLE h;
    ba_cos_bytes buf;
    volatile LONG failed;
    HANDLE job;
    HANDLE process;
} ba_cos_win_reader;

static void cos_win_terminate_reader_target(HANDLE job, HANDLE process) {
    if (job) {
        (void)TerminateJobObject(job, 1u);
    }
    if (process) {
        if (!job || WaitForSingleObject(process, 0u) == WAIT_TIMEOUT) {
            (void)TerminateProcess(process, 1u);
        }
    }
}

static int cos_win_read_all_handle(HANDLE h, ba_cos_bytes *b) {
    for (;;) {
        uint8_t chunk[65536];
        DWORD got = 0;
        if (!ReadFile(h, chunk, (DWORD)sizeof(chunk), &got, NULL)) {
            DWORD err = GetLastError();
            if (err == ERROR_BROKEN_PIPE || err == ERROR_PIPE_NOT_CONNECTED ||
                err == ERROR_NO_DATA) {
                return 0;
            }
            cos_set_win_error_extra(err, "ReadFile capture");
            return -1;
        }
        if (got == 0u) {
            return 0;
        }
        if (cos_bytes_append(b, chunk, (size_t)got) != 0) {
            cos_set_error(ENOMEM, "capture buffer allocation failed");
            return -1;
        }
    }
}

static DWORD WINAPI cos_win_reader_thread(LPVOID raw) {
    ba_cos_win_reader *r = (ba_cos_win_reader *)raw;
    if (cos_win_read_all_handle(r->h, &r->buf) != 0) {
        (void)InterlockedExchange(&r->failed, 1);
        cos_win_terminate_reader_target(r->job, r->process);
    }
    return 0u;
}

int32_t ba_cos_proc_run_capture(const uint8_t *exe, size_t exe_len,
                                const uint8_t *argv, size_t argv_len,
                                const uint8_t *env_delta, size_t env_len,
                                const uint8_t *cwd, size_t cwd_len,
                                const int32_t *keep_fds, size_t keep_fds_len,
                                int32_t *out_code, uint64_t *out_stdout_h,
                                uint64_t *out_stdout_len, uint64_t *out_stderr_h,
                                uint64_t *out_stderr_len) {
    cos_clear_error();
    if (!out_code || !out_stdout_h || !out_stdout_len || !out_stderr_h || !out_stderr_len) {
        cos_set_error(EINVAL, "invalid run_capture output arguments");
        return -1;
    }
    *out_code = 0;
    *out_stdout_h = 0u;
    *out_stdout_len = 0u;
    *out_stderr_h = 0u;
    *out_stderr_len = 0u;
    ba_cos_proc *proc = NULL;
    uint64_t pid = 0u;
    int32_t rc = cos_proc_spawn_win(exe, exe_len, argv, argv_len, env_delta, env_len,
                                    cwd, cwd_len, NULL, 0u, keep_fds, keep_fds_len,
                                    1, 1, &proc, &pid);
    if (rc != 0) {
        return rc;
    }
    ba_cos_bytes out;
    ba_cos_bytes err;
    memset(&out, 0, sizeof(out));
    memset(&err, 0, sizeof(err));
    ba_cos_win_reader reader;
    memset(&reader, 0, sizeof(reader));
    reader.h = proc->stderr_r;
    reader.job = proc->job;
    reader.process = proc->process;
    HANDLE thread = CreateThread(NULL, 0u, cos_win_reader_thread, &reader, 0u, NULL);
    int32_t result = -1;
    if (!thread) {
        cos_set_win_error("CreateThread capture");
        goto cap_done;
    }
    if (cos_win_read_all_handle(proc->stdout_r, &out) != 0) {
        (void)InterlockedExchange(&reader.failed, 1);
        cos_win_terminate_reader_target(proc->job, proc->process);
        if (proc->stdout_r) {
            (void)CloseHandle(proc->stdout_r);
            proc->stdout_r = NULL;
        }
        (void)WaitForSingleObject(thread, INFINITE);
        (void)CloseHandle(thread);
        goto cap_done;
    }
    (void)WaitForSingleObject(thread, INFINITE);
    (void)CloseHandle(thread);
    if (reader.failed != 0) {
        cos_set_error(EIO, "capture stderr read failed");
        goto cap_done;
    }
    err = reader.buf;
    memset(&reader.buf, 0, sizeof(reader.buf));
    {
        int32_t code = 0;
        if (ba_cos_proc_wait((uint64_t)(uintptr_t)proc, &code) != 0) {
            goto cap_done;
        }
        uint64_t h_out = 0u, h_err = 0u;
        uint64_t n_out = (uint64_t)out.len;
        uint64_t n_err = (uint64_t)err.len;
        if (out.len > 0u) {
            uint8_t *ptr = out.data;
            size_t len = out.len;
            out.data = NULL;
            out.len = 0u;
            out.cap = 0u;
            h_out = cos_buf_register_take(ptr, len);
            if (h_out == 0u) {
                goto cap_done;
            }
        }
        if (err.len > 0u) {
            uint8_t *ptr = err.data;
            size_t len = err.len;
            err.data = NULL;
            err.len = 0u;
            err.cap = 0u;
            h_err = cos_buf_register_take(ptr, len);
            if (h_err == 0u) {
                if (h_out != 0u) ba_cos_buf_free(h_out);
                goto cap_done;
            }
        }
        *out_code = code;
        *out_stdout_h = h_out;
        *out_stdout_len = n_out;
        *out_stderr_h = h_err;
        *out_stderr_len = n_err;
        result = 0;
    }
cap_done:
    cos_bytes_free(&out);
    cos_bytes_free(&err);
    cos_bytes_free(&reader.buf);
    if (result != 0) {
        (void)ba_cos_proc_kill((uint64_t)(uintptr_t)proc);
    }
    ba_cos_proc_free((uint64_t)(uintptr_t)proc);
    return result;
}
#endif /* _WIN32 */

/* =========================================================================
 * Zero-copy GPU leases — Linux Vulkan (dlopen, no SDK headers)
 * ========================================================================= */
#if defined(__linux__)
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;
typedef uint32_t VkStructureType;
typedef uint32_t VkPhysicalDeviceType;
typedef uint32_t VkQueueFlags;
typedef uint32_t VkMemoryPropertyFlags;
typedef uint32_t VkExternalMemoryHandleTypeFlags;
typedef uint32_t VkExternalMemoryFeatureFlags;
typedef uint32_t VkExternalSemaphoreHandleTypeFlags;
typedef uint32_t VkExternalSemaphoreFeatureFlags;
typedef uint32_t VkBufferUsageFlags;
typedef uint32_t VkBufferCreateFlags;
typedef uint32_t VkSharingMode;
typedef uint32_t VkDeviceCreateFlags;
typedef uint32_t VkDeviceQueueCreateFlags;
typedef uint32_t VkInstanceCreateFlags;
typedef uint32_t VkMemoryMapFlags;
typedef uint32_t VkSemaphoreType;
typedef uint32_t VkSemaphoreCreateFlags;
typedef uint32_t VkFenceCreateFlags;
typedef uint32_t VkPipelineStageFlags;
typedef uint32_t VkAccessFlags;
typedef uint32_t VkDependencyFlags;
typedef uint32_t VkCommandPoolCreateFlags;
typedef uint32_t VkCommandBufferLevel;
typedef uint32_t VkCommandBufferUsageFlags;
typedef uint32_t VkCommandBufferResetFlags;

typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T *VkDevice;
typedef struct VkQueue_T *VkQueue;
typedef struct VkBuffer_T *VkBuffer;
typedef struct VkImage_T *VkImage;
typedef struct VkDeviceMemory_T *VkDeviceMemory;
typedef struct VkSemaphore_T *VkSemaphore;
typedef struct VkFence_T *VkFence;
typedef struct VkCommandPool_T *VkCommandPool;
typedef struct VkCommandBuffer_T *VkCommandBuffer;
typedef void (*PFN_vkVoidFunction)(void);

typedef struct VkApplicationInfo {
    VkStructureType sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkInstanceCreateFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkDeviceQueueCreateFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkPhysicalDeviceFeatures {
    VkBool32 robustBufferAccess;
    VkBool32 fullDrawIndexUint32;
    VkBool32 imageCubeArray;
    VkBool32 independentBlend;
    VkBool32 geometryShader;
    VkBool32 tessellationShader;
    VkBool32 sampleRateShading;
    VkBool32 dualSrcBlend;
    VkBool32 logicOp;
    VkBool32 multiDrawIndirect;
    VkBool32 drawIndirectFirstInstance;
    VkBool32 depthClamp;
    VkBool32 depthBiasClamp;
    VkBool32 fillModeNonSolid;
    VkBool32 depthBounds;
    VkBool32 wideLines;
    VkBool32 largePoints;
    VkBool32 alphaToOne;
    VkBool32 multiViewport;
    VkBool32 samplerAnisotropy;
    VkBool32 textureCompressionETC2;
    VkBool32 textureCompressionASTC_LDR;
    VkBool32 textureCompressionBC;
    VkBool32 occlusionQueryPrecise;
    VkBool32 pipelineStatisticsQuery;
    VkBool32 vertexPipelineStoresAndAtomics;
    VkBool32 fragmentStoresAndAtomics;
    VkBool32 shaderTessellationAndGeometryPointSize;
    VkBool32 shaderImageGatherExtended;
    VkBool32 shaderStorageImageExtendedFormats;
    VkBool32 shaderStorageImageMultisample;
    VkBool32 shaderStorageImageReadWithoutFormat;
    VkBool32 shaderStorageImageWriteWithoutFormat;
    VkBool32 shaderUniformBufferArrayDynamicIndexing;
    VkBool32 shaderSampledImageArrayDynamicIndexing;
    VkBool32 shaderStorageBufferArrayDynamicIndexing;
    VkBool32 shaderStorageImageArrayDynamicIndexing;
    VkBool32 shaderClipDistance;
    VkBool32 shaderCullDistance;
    VkBool32 shaderFloat64;
    VkBool32 shaderInt64;
    VkBool32 shaderInt16;
    VkBool32 shaderResourceResidency;
    VkBool32 shaderResourceMinLod;
    VkBool32 sparseBinding;
    VkBool32 sparseResidencyBuffer;
    VkBool32 sparseResidencyImage2D;
    VkBool32 sparseResidencyImage3D;
    VkBool32 sparseResidency2Samples;
    VkBool32 sparseResidency4Samples;
    VkBool32 sparseResidency8Samples;
    VkBool32 sparseResidency16Samples;
    VkBool32 sparseResidencyAliased;
    VkBool32 variableMultisampleRate;
    VkBool32 inheritedQueries;
} VkPhysicalDeviceFeatures;

typedef struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void *pNext;
    VkPhysicalDeviceFeatures features;
} VkPhysicalDeviceFeatures2;

typedef struct VkPhysicalDeviceTimelineSemaphoreFeatures {
    VkStructureType sType;
    void *pNext;
    VkBool32 timelineSemaphore;
} VkPhysicalDeviceTimelineSemaphoreFeatures;

typedef struct VkPhysicalDeviceLimits {
    uint64_t opaque_words[63];
} VkPhysicalDeviceLimits;

typedef struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    VkPhysicalDeviceType deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    VkPhysicalDeviceLimits limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct VkPhysicalDeviceIDProperties {
    VkStructureType sType;
    void *pNext;
    uint8_t deviceUUID[16];
    uint8_t driverUUID[16];
    uint8_t deviceLUID[8];
    uint32_t deviceNodeMask;
    VkBool32 deviceLUIDValid;
} VkPhysicalDeviceIDProperties;

typedef struct VkPhysicalDeviceProperties2 {
    VkStructureType sType;
    void *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct VkMemoryType {
    VkMemoryPropertyFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct VkQueueFamilyProperties {
    VkQueueFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct VkExternalMemoryProperties {
    VkExternalMemoryFeatureFlags externalMemoryFeatures;
    VkExternalMemoryHandleTypeFlags exportFromImportedHandleTypes;
    VkExternalMemoryHandleTypeFlags compatibleHandleTypes;
} VkExternalMemoryProperties;

typedef struct VkPhysicalDeviceExternalBufferInfo {
    VkStructureType sType;
    const void *pNext;
    VkBufferCreateFlags flags;
    VkBufferUsageFlags usage;
    VkExternalMemoryHandleTypeFlags handleType;
} VkPhysicalDeviceExternalBufferInfo;

typedef struct VkExternalBufferProperties {
    VkStructureType sType;
    void *pNext;
    VkExternalMemoryProperties externalMemoryProperties;
} VkExternalBufferProperties;

typedef struct VkPhysicalDeviceExternalSemaphoreInfo {
    VkStructureType sType;
    const void *pNext;
    VkExternalSemaphoreHandleTypeFlags handleType;
} VkPhysicalDeviceExternalSemaphoreInfo;

typedef struct VkExternalSemaphoreProperties {
    VkStructureType sType;
    void *pNext;
    VkExternalSemaphoreHandleTypeFlags exportFromImportedHandleTypes;
    VkExternalSemaphoreHandleTypeFlags compatibleHandleTypes;
    VkExternalSemaphoreFeatureFlags externalSemaphoreFeatures;
} VkExternalSemaphoreProperties;

typedef struct VkExternalMemoryBufferCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkExternalMemoryHandleTypeFlags handleTypes;
} VkExternalMemoryBufferCreateInfo;

typedef struct VkBufferCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkBufferCreateFlags flags;
    VkDeviceSize size;
    VkBufferUsageFlags usage;
    VkSharingMode sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkExportMemoryAllocateInfo {
    VkStructureType sType;
    const void *pNext;
    VkExternalMemoryHandleTypeFlags handleTypes;
} VkExportMemoryAllocateInfo;

typedef struct VkMemoryDedicatedAllocateInfo {
    VkStructureType sType;
    const void *pNext;
    VkImage image;
    VkBuffer buffer;
} VkMemoryDedicatedAllocateInfo;

typedef struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkMemoryGetFdInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkDeviceMemory memory;
    VkExternalMemoryHandleTypeFlags handleType;
} VkMemoryGetFdInfoKHR;

typedef struct VkExportSemaphoreCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkExternalSemaphoreHandleTypeFlags handleTypes;
} VkExportSemaphoreCreateInfo;

typedef struct VkSemaphoreTypeCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkSemaphoreType semaphoreType;
    uint64_t initialValue;
} VkSemaphoreTypeCreateInfo;

typedef struct VkSemaphoreCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkSemaphoreCreateFlags flags;
} VkSemaphoreCreateInfo;

typedef struct VkSemaphoreGetFdInfoKHR {
    VkStructureType sType;
    const void *pNext;
    VkSemaphore semaphore;
    VkExternalSemaphoreHandleTypeFlags handleType;
} VkSemaphoreGetFdInfoKHR;

typedef struct VkSemaphoreSignalInfo {
    VkStructureType sType;
    const void *pNext;
    VkSemaphore semaphore;
    uint64_t value;
} VkSemaphoreSignalInfo;

typedef struct VkSemaphoreWaitInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t semaphoreCount;
    const VkSemaphore *pSemaphores;
    const uint64_t *pValues;
} VkSemaphoreWaitInfo;

typedef struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct VkMemoryBarrier {
    VkStructureType sType;
    const void *pNext;
    VkAccessFlags srcAccessMask;
    VkAccessFlags dstAccessMask;
} VkMemoryBarrier;

typedef struct VkBufferMemoryBarrier {
    VkStructureType sType;
    const void *pNext;
    VkAccessFlags srcAccessMask;
    VkAccessFlags dstAccessMask;
    uint32_t srcQueueFamilyIndex;
    uint32_t dstQueueFamilyIndex;
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize size;
} VkBufferMemoryBarrier;

typedef struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkCommandPoolCreateFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    VkStructureType sType;
    const void *pNext;
    VkCommandPool commandPool;
    VkCommandBufferLevel level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void *pNext;
    VkCommandBufferUsageFlags flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkSubmitInfo {
    VkStructureType sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const VkSemaphore *pWaitSemaphores;
    const VkPipelineStageFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const VkSemaphore *pSignalSemaphores;
} VkSubmitInfo;

typedef struct VkFenceCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFenceCreateFlags flags;
} VkFenceCreateInfo;

typedef struct VkDeviceCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkDeviceCreateFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

_Static_assert(sizeof(VkApplicationInfo) == 48, "VkApplicationInfo size");
_Static_assert(sizeof(VkInstanceCreateInfo) == 64, "VkInstanceCreateInfo size");
_Static_assert(sizeof(VkDeviceQueueCreateInfo) == 40, "VkDeviceQueueCreateInfo size");
_Static_assert(sizeof(VkDeviceCreateInfo) == 72, "VkDeviceCreateInfo size");
_Static_assert(sizeof(VkPhysicalDeviceFeatures) == 220, "VkPhysicalDeviceFeatures size");
_Static_assert(sizeof(VkPhysicalDeviceFeatures2) == 240, "VkPhysicalDeviceFeatures2 size");
_Static_assert(sizeof(VkPhysicalDeviceTimelineSemaphoreFeatures) == 24,
               "VkPhysicalDeviceTimelineSemaphoreFeatures size");
_Static_assert(sizeof(VkPhysicalDeviceLimits) == 504, "VkPhysicalDeviceLimits size");
_Static_assert(sizeof(VkPhysicalDeviceProperties) == 824, "VkPhysicalDeviceProperties size");
_Static_assert(sizeof(VkPhysicalDeviceIDProperties) == 64, "VkPhysicalDeviceIDProperties size");
_Static_assert(sizeof(VkPhysicalDeviceProperties2) == 840, "VkPhysicalDeviceProperties2 size");
_Static_assert(sizeof(VkMemoryType) == 8, "VkMemoryType size");
_Static_assert(sizeof(VkMemoryHeap) == 16, "VkMemoryHeap size");
_Static_assert(sizeof(VkPhysicalDeviceMemoryProperties) == 520,
               "VkPhysicalDeviceMemoryProperties size");
_Static_assert(sizeof(VkExtent3D) == 12, "VkExtent3D size");
_Static_assert(sizeof(VkQueueFamilyProperties) == 24, "VkQueueFamilyProperties size");
_Static_assert(sizeof(VkExtensionProperties) == 260, "VkExtensionProperties size");
_Static_assert(sizeof(VkExternalMemoryProperties) == 12, "VkExternalMemoryProperties size");
_Static_assert(sizeof(VkPhysicalDeviceExternalBufferInfo) == 32,
               "VkPhysicalDeviceExternalBufferInfo size");
_Static_assert(sizeof(VkExternalBufferProperties) == 32, "VkExternalBufferProperties size");
_Static_assert(sizeof(VkPhysicalDeviceExternalSemaphoreInfo) == 24,
               "VkPhysicalDeviceExternalSemaphoreInfo size");
_Static_assert(sizeof(VkExternalSemaphoreProperties) == 32,
               "VkExternalSemaphoreProperties size");
_Static_assert(sizeof(VkExternalMemoryBufferCreateInfo) == 24,
               "VkExternalMemoryBufferCreateInfo size");
_Static_assert(sizeof(VkBufferCreateInfo) == 56, "VkBufferCreateInfo size");
_Static_assert(sizeof(VkMemoryRequirements) == 24, "VkMemoryRequirements size");
_Static_assert(sizeof(VkExportMemoryAllocateInfo) == 24, "VkExportMemoryAllocateInfo size");
_Static_assert(sizeof(VkMemoryDedicatedAllocateInfo) == 32,
               "VkMemoryDedicatedAllocateInfo size");
_Static_assert(sizeof(VkMemoryAllocateInfo) == 32, "VkMemoryAllocateInfo size");
_Static_assert(sizeof(VkMemoryGetFdInfoKHR) == 32, "VkMemoryGetFdInfoKHR size");
_Static_assert(sizeof(VkExportSemaphoreCreateInfo) == 24, "VkExportSemaphoreCreateInfo size");
_Static_assert(sizeof(VkSemaphoreTypeCreateInfo) == 32, "VkSemaphoreTypeCreateInfo size");
_Static_assert(sizeof(VkSemaphoreCreateInfo) == 24, "VkSemaphoreCreateInfo size");
_Static_assert(sizeof(VkSemaphoreGetFdInfoKHR) == 32, "VkSemaphoreGetFdInfoKHR size");
_Static_assert(sizeof(VkSemaphoreSignalInfo) == 32, "VkSemaphoreSignalInfo size");
_Static_assert(sizeof(VkSemaphoreWaitInfo) == 40, "VkSemaphoreWaitInfo size");
_Static_assert(sizeof(VkBufferCopy) == 24, "VkBufferCopy size");
_Static_assert(sizeof(VkMemoryBarrier) == 24, "VkMemoryBarrier size");
_Static_assert(sizeof(VkBufferMemoryBarrier) == 56, "VkBufferMemoryBarrier size");
_Static_assert(sizeof(VkCommandPoolCreateInfo) == 24, "VkCommandPoolCreateInfo size");
_Static_assert(sizeof(VkCommandBufferAllocateInfo) == 32, "VkCommandBufferAllocateInfo size");
_Static_assert(sizeof(VkCommandBufferBeginInfo) == 32, "VkCommandBufferBeginInfo size");
_Static_assert(sizeof(VkSubmitInfo) == 72, "VkSubmitInfo size");
_Static_assert(sizeof(VkFenceCreateInfo) == 24, "VkFenceCreateInfo size");

/* Vulkan constants */
#define VK_SUCCESS_RC 0
#define VK_VERSION_1_2 4202496u
#define VK_ST_APPLICATION_INFO 0u
#define VK_ST_INSTANCE_CREATE_INFO 1u
#define VK_ST_DEVICE_QUEUE_CREATE_INFO 2u
#define VK_ST_DEVICE_CREATE_INFO 3u
#define VK_ST_SUBMIT_INFO 4u
#define VK_ST_MEMORY_ALLOCATE_INFO 5u
#define VK_ST_FENCE_CREATE_INFO 8u
#define VK_ST_SEMAPHORE_CREATE_INFO 9u
#define VK_ST_BUFFER_CREATE_INFO 12u
#define VK_ST_BUFFER_MEMORY_BARRIER 44u
#define VK_ST_MEMORY_BARRIER 46u
#define VK_ST_COMMAND_POOL_CREATE_INFO 39u
#define VK_ST_COMMAND_BUFFER_ALLOCATE_INFO 40u
#define VK_ST_COMMAND_BUFFER_BEGIN_INFO 42u
#define VK_ST_PHYSICAL_DEVICE_FEATURES_2 1000059000u
#define VK_ST_PHYSICAL_DEVICE_PROPERTIES_2 1000059001u
#define VK_ST_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO 1000071002u
#define VK_ST_EXTERNAL_BUFFER_PROPERTIES 1000071003u
#define VK_ST_PHYSICAL_DEVICE_ID_PROPERTIES 1000071004u
#define VK_ST_EXTERNAL_MEMORY_BUFFER_CREATE_INFO 1000072000u
#define VK_ST_EXPORT_MEMORY_ALLOCATE_INFO 1000072002u
#define VK_ST_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO 1000076000u
#define VK_ST_EXTERNAL_SEMAPHORE_PROPERTIES 1000076001u
#define VK_ST_EXPORT_SEMAPHORE_CREATE_INFO 1000077000u
#define VK_ST_MEMORY_GET_FD_INFO_KHR 1000074002u
#define VK_ST_SEMAPHORE_GET_FD_INFO_KHR 1000079001u
#define VK_ST_MEMORY_DEDICATED_ALLOCATE_INFO 1000127001u
#define VK_ST_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES 1000207000u
#define VK_ST_SEMAPHORE_TYPE_CREATE_INFO 1000207002u
#define VK_ST_SEMAPHORE_SIGNAL_INFO 1000207005u
#define VK_ST_SEMAPHORE_WAIT_INFO 1000207004u

#define VK_PHYS_TYPE_DISCRETE 2u
#define VK_PHYS_TYPE_INTEGRATED 1u
#define VK_PHYS_TYPE_VIRTUAL 3u
#define VK_Q_GRAPHICS 1u
#define VK_Q_COMPUTE 2u
#define VK_Q_TRANSFER 4u
#define VK_MEM_DEVICE_LOCAL 1u
#define VK_MEM_HOST_VISIBLE 2u
#define VK_MEM_HOST_COHERENT 4u
#define VK_BUF_TRANSFER_SRC 1u
#define VK_BUF_TRANSFER_DST 2u
#define VK_BUF_STORAGE 32u
#define VK_EXT_MEM_HANDLE_FD 1u
#define VK_EXT_MEM_DEDICATED_ONLY 1u
#define VK_EXT_MEM_EXPORTABLE 2u
#define VK_EXT_SEM_EXPORTABLE 1u
#define VK_EXTERNAL_QUEUE_FAMILY 0xFFFFFFFEu
#define VK_SEMAPHORE_TIMELINE 1u
#define VK_CMD_POOL_RESET_BUFFER 2u
#define VK_CMD_LEVEL_PRIMARY 0u
#define VK_CMD_USAGE_ONE_TIME 1u
#define VK_STAGE_TRANSFER 4096u
#define VK_STAGE_BOTTOM 8192u
#define VK_STAGE_HOST 16384u
#define VK_STAGE_ALL_COMMANDS 65536u
#define VK_ACCESS_SHADER_WRITE 64u
#define VK_ACCESS_TRANSFER_WRITE 4096u
#define VK_ACCESS_TRANSFER_READ 2048u
#define VK_ACCESS_HOST_WRITE 16384u
#define VK_WHOLE_SIZE (~(VkDeviceSize)0)

typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance instance, const char *pName);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice device, const char *pName);
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (*PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (*PFN_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
typedef void (*PFN_vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2 *);
typedef void (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *,
                                                             VkQueueFamilyProperties *);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice,
                                                        VkPhysicalDeviceMemoryProperties *);
typedef void (*PFN_vkGetPhysicalDeviceExternalBufferProperties)(
    VkPhysicalDevice, const VkPhysicalDeviceExternalBufferInfo *, VkExternalBufferProperties *);
typedef void (*PFN_vkGetPhysicalDeviceExternalSemaphoreProperties)(
    VkPhysicalDevice, const VkPhysicalDeviceExternalSemaphoreInfo *,
    VkExternalSemaphoreProperties *);
typedef VkResult (*PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char *,
                                                             uint32_t *, VkExtensionProperties *);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *,
                                       VkDevice *);
typedef void (*PFN_vkDestroyDevice)(VkDevice, const void *);
typedef VkResult (*PFN_vkDeviceWaitIdle)(VkDevice);
typedef void (*PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (*PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void (*PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void (*PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *,
                                         VkDeviceMemory *);
typedef void (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (*PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize,
                                    VkMemoryMapFlags, void **);
typedef void (*PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (*PFN_vkCreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo *, const void *,
                                          VkSemaphore *);
typedef void (*PFN_vkDestroySemaphore)(VkDevice, VkSemaphore, const void *);
typedef VkResult (*PFN_vkSignalSemaphore)(VkDevice, const VkSemaphoreSignalInfo *);
typedef VkResult (*PFN_vkWaitSemaphores)(VkDevice, const VkSemaphoreWaitInfo *, uint64_t);
typedef VkResult (*PFN_vkGetMemoryFdKHR)(VkDevice, const VkMemoryGetFdInfoKHR *, int32_t *);
typedef VkResult (*PFN_vkGetSemaphoreFdKHR)(VkDevice, const VkSemaphoreGetFdInfoKHR *, int32_t *);
typedef VkResult (*PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *,
                                            VkCommandPool *);
typedef void (*PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
typedef VkResult (*PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *,
                                                 VkCommandBuffer *);
typedef void (*PFN_vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t,
                                         const VkCommandBuffer *);
typedef VkResult (*PFN_vkResetCommandBuffer)(VkCommandBuffer, VkCommandBufferResetFlags);
typedef VkResult (*PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (*PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void (*PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t,
                                    const VkBufferCopy *);
typedef void (*PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkPipelineStageFlags,
                                         VkPipelineStageFlags, VkDependencyFlags, uint32_t,
                                         const VkMemoryBarrier *, uint32_t,
                                         const VkBufferMemoryBarrier *, uint32_t, const void *);
typedef VkResult (*PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (*PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
typedef void (*PFN_vkDestroyFence)(VkDevice, VkFence, const void *);
typedef VkResult (*PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (*PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);

typedef struct ba_cos_vk_fn {
    PFN_vkDestroyInstance destroy_instance;
    PFN_vkEnumeratePhysicalDevices enum_phys;
    PFN_vkGetPhysicalDeviceProperties2 get_props2;
    PFN_vkGetPhysicalDeviceFeatures2 get_feats2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf_props;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props;
    PFN_vkGetPhysicalDeviceExternalBufferProperties get_ext_buf;
    PFN_vkGetPhysicalDeviceExternalSemaphoreProperties get_ext_sem;
    PFN_vkEnumerateDeviceExtensionProperties enum_dev_ext;
    PFN_vkCreateDevice create_device;
    PFN_vkGetDeviceProcAddr get_device_proc;
    PFN_vkDestroyDevice destroy_device;
    PFN_vkDeviceWaitIdle wait_idle;
    PFN_vkGetDeviceQueue get_queue;
    PFN_vkCreateBuffer create_buffer;
    PFN_vkDestroyBuffer destroy_buffer;
    PFN_vkGetBufferMemoryRequirements get_buf_reqs;
    PFN_vkAllocateMemory allocate_memory;
    PFN_vkFreeMemory free_memory;
    PFN_vkBindBufferMemory bind_buffer_memory;
    PFN_vkMapMemory map_memory;
    PFN_vkUnmapMemory unmap_memory;
    PFN_vkCreateSemaphore create_semaphore;
    PFN_vkDestroySemaphore destroy_semaphore;
    PFN_vkSignalSemaphore signal_semaphore;
    PFN_vkWaitSemaphores wait_semaphores;
    PFN_vkGetMemoryFdKHR get_memory_fd;
    PFN_vkGetSemaphoreFdKHR get_semaphore_fd;
    PFN_vkCreateCommandPool create_pool;
    PFN_vkDestroyCommandPool destroy_pool;
    PFN_vkAllocateCommandBuffers alloc_cmds;
    PFN_vkFreeCommandBuffers free_cmds;
    PFN_vkResetCommandBuffer reset_cmd;
    PFN_vkBeginCommandBuffer begin_cmd;
    PFN_vkEndCommandBuffer end_cmd;
    PFN_vkCmdCopyBuffer cmd_copy;
    PFN_vkCmdPipelineBarrier cmd_barrier;
    PFN_vkQueueSubmit queue_submit;
    PFN_vkCreateFence create_fence;
    PFN_vkDestroyFence destroy_fence;
    PFN_vkWaitForFences wait_fences;
    PFN_vkResetFences reset_fences;
} ba_cos_vk_fn;

#define VK_UUID_LEN 16u

static ba_cos_mutex g_cos_vk_mutex = BA_COS_MUTEX_INIT;
static int g_cos_vk_state = 0;
static void *g_cos_vk_lib = NULL;
static PFN_vkGetInstanceProcAddr g_cos_vk_gipa = NULL;

static int cos_vk_load_loader(void) {
    cos_mutex_lock(&g_cos_vk_mutex);
    if (g_cos_vk_state == 1) {
        cos_mutex_unlock(&g_cos_vk_mutex);
        return 0;
    }
    if (g_cos_vk_state == -1) {
        cos_mutex_unlock(&g_cos_vk_mutex);
        cos_set_error(ENOENT, "libvulkan.so.1 unavailable");
        return -1;
    }
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        const char *msg = dlerror();
        g_cos_vk_state = -1;
        cos_mutex_unlock(&g_cos_vk_mutex);
        cos_set_error(ENOENT, "dlopen libvulkan.so.1 failed: %s", msg ? msg : "unknown error");
        return -1;
    }
    void *sym = dlsym(lib, "vkGetInstanceProcAddr");
    if (!sym) {
        (void)dlclose(lib);
        g_cos_vk_state = -1;
        cos_mutex_unlock(&g_cos_vk_mutex);
        cos_set_error(ENOENT, "vkGetInstanceProcAddr missing from libvulkan.so.1");
        return -1;
    }
    PFN_vkGetInstanceProcAddr gipa;
    memset(&gipa, 0, sizeof(gipa));
    {
        size_t n = sizeof(gipa) < sizeof(sym) ? sizeof(gipa) : sizeof(sym);
        memcpy(&gipa, &sym, n);
    }
    g_cos_vk_lib = lib;
    g_cos_vk_gipa = gipa;
    g_cos_vk_state = 1;
    cos_mutex_unlock(&g_cos_vk_mutex);
    return 0;
}

static int cos_vk_take_fn(PFN_vkVoidFunction raw, void *out, size_t out_sz) {
    if (!raw) {
        return -1;
    }
    memset(out, 0, out_sz);
    size_t n = out_sz < sizeof(raw) ? out_sz : sizeof(raw);
    memcpy(out, &raw, n);
    return 0;
}

static int cos_vk_bind_inst(PFN_vkGetInstanceProcAddr gipa, VkInstance inst,
                            const char *name, void *out, size_t out_sz) {
    return cos_vk_take_fn(gipa(inst, name), out, out_sz);
}

static int cos_vk_bind_dev(PFN_vkGetDeviceProcAddr gdpa, VkDevice dev,
                           const char *name, void *out, size_t out_sz) {
    return cos_vk_take_fn(gdpa(dev, name), out, out_sz);
}

typedef struct ba_cos_vk_lease {
    uint32_t magic;
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkSemaphore semaphore;
    VkFence fence;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkBuffer staging_buffer;
    VkDeviceMemory staging_memory;
    void *mapped;
    uint8_t *staging_map;
    VkDeviceSize buffer_size;
    VkDeviceSize alloc_size;
    int32_t mem_fd;
    int32_t sem_fd;
    uint64_t last_signal;
    int has_signal;
    int direct;
    ba_cos_vk_fn *fn;
    ba_cos_mutex lock;
    size_t refs;
    int closing;
} ba_cos_vk_lease;

typedef struct ba_cos_vk_slot {
    uint64_t handle;
    ba_cos_vk_lease *lease;
} ba_cos_vk_slot;

static ba_cos_mutex g_cos_vk_leases_mutex = BA_COS_MUTEX_INIT;
static ba_cos_vk_slot *g_cos_vk_leases = NULL;
static size_t g_cos_vk_leases_len = 0u;
static size_t g_cos_vk_leases_cap = 0u;
static uint64_t g_cos_next_vk_lease_id = 1u;

static uint64_t cos_vk_lease_register(ba_cos_vk_lease *lease) {
    cos_mutex_lock(&g_cos_vk_leases_mutex);
    if (g_cos_vk_leases_len == g_cos_vk_leases_cap) {
        size_t next = g_cos_vk_leases_cap ? g_cos_vk_leases_cap * 2u : 16u;
        if (next < g_cos_vk_leases_cap || next > SIZE_MAX / sizeof(ba_cos_vk_slot)) {
            cos_mutex_unlock(&g_cos_vk_leases_mutex);
            cos_set_error(ENOMEM, "Vulkan lease table overflow");
            return 0u;
        }
        ba_cos_vk_slot *grown =
            (ba_cos_vk_slot *)realloc(g_cos_vk_leases, next * sizeof(ba_cos_vk_slot));
        if (!grown) {
            cos_mutex_unlock(&g_cos_vk_leases_mutex);
            cos_set_error(ENOMEM, "Vulkan lease table allocation failed");
            return 0u;
        }
        g_cos_vk_leases = grown;
        g_cos_vk_leases_cap = next;
    }
    uint64_t id = g_cos_next_vk_lease_id++;
    if (id == 0u) {
        id = g_cos_next_vk_lease_id++;
    }
    g_cos_vk_leases[g_cos_vk_leases_len].handle = id;
    g_cos_vk_leases[g_cos_vk_leases_len].lease = lease;
    g_cos_vk_leases_len++;
    cos_mutex_unlock(&g_cos_vk_leases_mutex);
    return id;
}

static ba_cos_vk_lease *cos_vk_lease_acquire(uint64_t handle) {
    if (handle == 0u) {
        cos_set_error(EINVAL, "invalid Vulkan lease handle");
        return NULL;
    }
    ba_cos_vk_lease *lease = NULL;
    cos_mutex_lock(&g_cos_vk_leases_mutex);
    for (size_t i = 0u; i < g_cos_vk_leases_len; i++) {
        if (g_cos_vk_leases[i].handle == handle) {
            lease = g_cos_vk_leases[i].lease;
            lease->refs++;
            break;
        }
    }
    cos_mutex_unlock(&g_cos_vk_leases_mutex);
    if (!lease) {
        cos_set_error(EINVAL, "invalid Vulkan lease handle");
        return NULL;
    }
    return lease;
}

static void cos_vk_lease_release(ba_cos_vk_lease *l) {
    if (!l) {
        return;
    }
    l->magic = 0u;
    ba_cos_vk_fn *fn = l->fn;
    if (fn) {
        if (fn->wait_idle && l->device) {
            (void)fn->wait_idle(l->device);
        }
        if (fn->unmap_memory && l->device) {
            if (l->mapped && l->memory) {
                fn->unmap_memory(l->device, l->memory);
            }
            if (l->staging_map && l->staging_memory) {
                fn->unmap_memory(l->device, l->staging_memory);
            }
        }
        if (fn->destroy_fence && l->device && l->fence) {
            fn->destroy_fence(l->device, l->fence, NULL);
        }
        if (fn->destroy_pool && l->device && l->pool) {
            fn->destroy_pool(l->device, l->pool, NULL);
        }
        if (fn->destroy_buffer && l->device && l->staging_buffer) {
            fn->destroy_buffer(l->device, l->staging_buffer, NULL);
        }
        if (fn->free_memory && l->device && l->staging_memory) {
            fn->free_memory(l->device, l->staging_memory, NULL);
        }
        if (fn->destroy_buffer && l->device && l->buffer) {
            fn->destroy_buffer(l->device, l->buffer, NULL);
        }
        if (fn->free_memory && l->device && l->memory) {
            fn->free_memory(l->device, l->memory, NULL);
        }
        if (fn->destroy_semaphore && l->device && l->semaphore) {
            fn->destroy_semaphore(l->device, l->semaphore, NULL);
        }
        if (fn->destroy_device && l->device) {
            fn->destroy_device(l->device, NULL);
        }
        if (fn->destroy_instance && l->instance) {
            fn->destroy_instance(l->instance, NULL);
        }
    }
    if (l->mem_fd >= 0) {
        (void)close(l->mem_fd);
    }
    if (l->sem_fd >= 0) {
        (void)close(l->sem_fd);
    }
    free(fn);
    cos_mutex_destroy(&l->lock);
    free(l);
}

static void cos_vk_lease_put(ba_cos_vk_lease *lease) {
    int do_free = 0;
    cos_mutex_lock(&g_cos_vk_leases_mutex);
    if (lease->refs > 0u) {
        lease->refs--;
    }
    if (lease->closing && lease->refs == 0u) {
        do_free = 1;
    }
    cos_mutex_unlock(&g_cos_vk_leases_mutex);
    if (do_free) {
        cos_vk_lease_release(lease);
    }
}

static int cos_vk_find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                                uint32_t need, int need_local) {
    for (uint32_t i = 0u; i < mp->memoryTypeCount && i < 32u; i++) {
        if ((bits & (1u << i)) == 0u) {
            continue;
        }
        uint32_t flags = mp->memoryTypes[i].propertyFlags;
        if ((flags & need) != need) {
            continue;
        }
        if (need_local && (flags & VK_MEM_DEVICE_LOCAL) == 0u) {
            continue;
        }
        return (int)i;
    }
    return -1;
}

#define COS_VK_BIND_INST_OR_FAIL(field, name)                                               \
    do {                                                                                   \
        if (cos_vk_bind_inst(gipa, lease->instance, name, &fn->field,                      \
                             sizeof(fn->field)) != 0) {                                    \
            cos_set_error(ENOENT, "missing Vulkan instance function %s", name);            \
            cos_vk_lease_release(lease);                                                   \
            return -1;                                                                     \
        }                                                                                  \
    } while (0)

#define COS_VK_BIND_DEV_OR_FAIL(field, name)                                                \
    do {                                                                                   \
        if (cos_vk_bind_dev(gdpa, lease->device, name, &fn->field,                         \
                            sizeof(fn->field)) != 0) {                                     \
            cos_set_error(ENOENT, "missing Vulkan device function %s", name);              \
            cos_vk_lease_release(lease);                                                   \
            return -1;                                                                     \
        }                                                                                  \
    } while (0)

int32_t ba_cos_vk_lease_create(uint64_t min_bytes, uint64_t *out_handle,
                               int32_t *out_mem_fd, int32_t *out_sem_fd,
                               uint64_t *out_alloc_bytes, uint8_t *out_uuid16,
                               size_t uuid_len) {
    cos_clear_error();
    if (out_handle) *out_handle = 0u;
    if (out_mem_fd) *out_mem_fd = -1;
    if (out_sem_fd) *out_sem_fd = -1;
    if (out_alloc_bytes) *out_alloc_bytes = 0u;
    if (!out_handle || !out_mem_fd || !out_sem_fd || !out_alloc_bytes || !out_uuid16 ||
        uuid_len < VK_UUID_LEN) {
        cos_set_error(EINVAL, "invalid Vulkan lease output arguments");
        return -1;
    }
    if (min_bytes == 0u || min_bytes > (uint64_t)SIZE_MAX) {
        cos_set_error(EINVAL, "invalid Vulkan lease size");
        return -1;
    }
    if (cos_vk_load_loader() != 0) {
        return -1;
    }
    ba_cos_vk_lease *lease = (ba_cos_vk_lease *)calloc(1, sizeof(*lease));
    if (!lease) {
        cos_set_error(ENOMEM, "Vulkan lease allocation failed");
        return -1;
    }
    lease->magic = BA_COS_VK_MAGIC;
    lease->mem_fd = -1;
    lease->sem_fd = -1;
    cos_mutex_init(&lease->lock);
    lease->fn = (ba_cos_vk_fn *)calloc(1, sizeof(ba_cos_vk_fn));
    if (!lease->fn) {
        cos_set_error(ENOMEM, "Vulkan function table allocation failed");
        cos_vk_lease_release(lease);
        return -1;
    }
    ba_cos_vk_fn *fn = lease->fn;
    PFN_vkGetInstanceProcAddr gipa = g_cos_vk_gipa;
    PFN_vkCreateInstance create_instance = NULL;
    if (cos_vk_bind_inst(gipa, NULL, "vkCreateInstance", &create_instance,
                         sizeof(create_instance)) != 0) {
        cos_set_error(ENOENT, "vkCreateInstance unavailable");
        cos_vk_lease_release(lease);
        return -1;
    }
    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_ST_APPLICATION_INFO;
    app.pApplicationName = "ba_core";
    app.applicationVersion = 1u;
    app.pEngineName = "ba_core";
    app.engineVersion = 1u;
    app.apiVersion = VK_VERSION_1_2;
    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_ST_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkResult res = create_instance(&ici, NULL, &lease->instance);
    if (res != 0 || !lease->instance) {
        cos_set_error(EIO, "vkCreateInstance failed (%d)", (int)res);
        cos_vk_lease_release(lease);
        return -1;
    }
    COS_VK_BIND_INST_OR_FAIL(destroy_instance, "vkDestroyInstance");
    COS_VK_BIND_INST_OR_FAIL(enum_phys, "vkEnumeratePhysicalDevices");
    COS_VK_BIND_INST_OR_FAIL(get_props2, "vkGetPhysicalDeviceProperties2");
    COS_VK_BIND_INST_OR_FAIL(get_feats2, "vkGetPhysicalDeviceFeatures2");
    COS_VK_BIND_INST_OR_FAIL(get_qf_props, "vkGetPhysicalDeviceQueueFamilyProperties");
    COS_VK_BIND_INST_OR_FAIL(get_mem_props, "vkGetPhysicalDeviceMemoryProperties");
    COS_VK_BIND_INST_OR_FAIL(get_ext_buf, "vkGetPhysicalDeviceExternalBufferProperties");
    COS_VK_BIND_INST_OR_FAIL(get_ext_sem, "vkGetPhysicalDeviceExternalSemaphoreProperties");
    COS_VK_BIND_INST_OR_FAIL(enum_dev_ext, "vkEnumerateDeviceExtensionProperties");
    COS_VK_BIND_INST_OR_FAIL(create_device, "vkCreateDevice");
    COS_VK_BIND_INST_OR_FAIL(get_device_proc, "vkGetDeviceProcAddr");
    uint32_t dev_count = 0u;
    res = fn->enum_phys(lease->instance, &dev_count, NULL);
    if (res != 0 || dev_count == 0u) {
        cos_set_error(EIO, "no Vulkan physical devices");
        cos_vk_lease_release(lease);
        return -1;
    }
    VkPhysicalDevice *devices = (VkPhysicalDevice *)malloc((size_t)dev_count * sizeof(*devices));
    if (!devices) {
        cos_set_error(ENOMEM, "physical device list allocation failed");
        cos_vk_lease_release(lease);
        return -1;
    }
    res = fn->enum_phys(lease->instance, &dev_count, devices);
    if (res != 0) {
        free(devices);
        cos_set_error(EIO, "vkEnumeratePhysicalDevices failed (%d)", (int)res);
        cos_vk_lease_release(lease);
        return -1;
    }
    VkPhysicalDevice best_phys = NULL;
    int best_score = -1;
    uint8_t best_uuid[16];
    memset(best_uuid, 0, sizeof(best_uuid));
    uint32_t best_family = 0u;
    int best_dedicated = 0;
    for (uint32_t di = 0u; di < dev_count; di++) {
        VkPhysicalDevice phys = devices[di];
        VkPhysicalDeviceIDProperties idp;
        memset(&idp, 0, sizeof(idp));
        idp.sType = VK_ST_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 p2;
        memset(&p2, 0, sizeof(p2));
        p2.sType = VK_ST_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &idp;
        fn->get_props2(phys, &p2);
        if (p2.properties.apiVersion < VK_VERSION_1_2) {
            continue;
        }
        VkPhysicalDeviceTimelineSemaphoreFeatures tsf;
        memset(&tsf, 0, sizeof(tsf));
        tsf.sType = VK_ST_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        VkPhysicalDeviceFeatures2 f2;
        memset(&f2, 0, sizeof(f2));
        f2.sType = VK_ST_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &tsf;
        fn->get_feats2(phys, &f2);
        if (!tsf.timelineSemaphore) {
            continue;
        }
        uint32_t ext_count = 0u;
        res = fn->enum_dev_ext(phys, NULL, &ext_count, NULL);
        if (res != 0 && res != 5) {
            continue;
        }
        int has_mem_ext = 0;
        int has_sem_ext = 0;
        if (ext_count > 0u) {
            VkExtensionProperties *exts =
                (VkExtensionProperties *)malloc((size_t)ext_count * sizeof(*exts));
            if (exts) {
                res = fn->enum_dev_ext(phys, NULL, &ext_count, exts);
                if (res == 0 || res == 5) {
                    for (uint32_t ei = 0u; ei < ext_count; ei++) {
                        if (strcmp(exts[ei].extensionName, "VK_KHR_external_memory_fd") == 0) {
                            has_mem_ext = 1;
                        } else if (strcmp(exts[ei].extensionName,
                                          "VK_KHR_external_semaphore_fd") == 0) {
                            has_sem_ext = 1;
                        }
                    }
                }
                free(exts);
            }
        }
        if (!has_mem_ext || !has_sem_ext) {
            continue;
        }
        {
            VkSemaphoreTypeCreateInfo stci;
            memset(&stci, 0, sizeof(stci));
            stci.sType = VK_ST_SEMAPHORE_TYPE_CREATE_INFO;
            stci.semaphoreType = VK_SEMAPHORE_TIMELINE;
            stci.initialValue = 0u;
            VkPhysicalDeviceExternalSemaphoreInfo esi;
            memset(&esi, 0, sizeof(esi));
            esi.sType = VK_ST_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
            esi.pNext = &stci;
            esi.handleType = VK_EXT_MEM_HANDLE_FD;
            VkExternalSemaphoreProperties esp;
            memset(&esp, 0, sizeof(esp));
            esp.sType = VK_ST_EXTERNAL_SEMAPHORE_PROPERTIES;
            fn->get_ext_sem(phys, &esi, &esp);
            if ((esp.externalSemaphoreFeatures & VK_EXT_SEM_EXPORTABLE) == 0u) {
                continue;
            }
        }
        int dedicated = 0;
        {
            VkPhysicalDeviceExternalBufferInfo ebi;
            memset(&ebi, 0, sizeof(ebi));
            ebi.sType = VK_ST_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
            ebi.usage = VK_BUF_STORAGE | VK_BUF_TRANSFER_DST;
            ebi.handleType = VK_EXT_MEM_HANDLE_FD;
            VkExternalBufferProperties ebp;
            memset(&ebp, 0, sizeof(ebp));
            ebp.sType = VK_ST_EXTERNAL_BUFFER_PROPERTIES;
            fn->get_ext_buf(phys, &ebi, &ebp);
            VkExternalMemoryFeatureFlags feat =
                ebp.externalMemoryProperties.externalMemoryFeatures;
            if ((feat & VK_EXT_MEM_EXPORTABLE) == 0u) {
                continue;
            }
            dedicated = (feat & VK_EXT_MEM_DEDICATED_ONLY) != 0u ? 1 : 0;
        }
        uint32_t qf_count = 0u;
        fn->get_qf_props(phys, &qf_count, NULL);
        int found_family = 0;
        uint32_t family = 0u;
        if (qf_count > 0u) {
            VkQueueFamilyProperties *qfs =
                (VkQueueFamilyProperties *)malloc((size_t)qf_count * sizeof(*qfs));
            if (qfs) {
                fn->get_qf_props(phys, &qf_count, qfs);
                for (uint32_t qi = 0u; qi < qf_count; qi++) {
                    if (qfs[qi].queueCount > 0u &&
                        (qfs[qi].queueFlags &
                         (VK_Q_GRAPHICS | VK_Q_COMPUTE | VK_Q_TRANSFER)) != 0u) {
                        family = qi;
                        found_family = 1;
                        break;
                    }
                }
                free(qfs);
            }
        }
        if (!found_family) {
            continue;
        }
        int type_score = 0;
        uint32_t dt = p2.properties.deviceType;
        if (dt == VK_PHYS_TYPE_DISCRETE) {
            type_score = 3;
        } else if (dt == VK_PHYS_TYPE_INTEGRATED) {
            type_score = 2;
        } else if (dt == VK_PHYS_TYPE_VIRTUAL) {
            type_score = 1;
        }
        int score = type_score * 2;
        VkPhysicalDeviceMemoryProperties mp;
        memset(&mp, 0, sizeof(mp));
        fn->get_mem_props(phys, &mp);
        for (uint32_t mi = 0u; mi < mp.memoryTypeCount && mi < 32u; mi++) {
            VkMemoryPropertyFlags mf = mp.memoryTypes[mi].propertyFlags;
            if ((mf & (VK_MEM_DEVICE_LOCAL | VK_MEM_HOST_VISIBLE | VK_MEM_HOST_COHERENT)) ==
                (VK_MEM_DEVICE_LOCAL | VK_MEM_HOST_VISIBLE | VK_MEM_HOST_COHERENT)) {
                score += 1;
                break;
            }
        }
        if (score > best_score) {
            best_score = score;
            best_phys = phys;
            memcpy(best_uuid, idp.deviceUUID, sizeof(best_uuid));
            best_family = family;
            best_dedicated = dedicated;
        }
    }
    free(devices);
    if (!best_phys) {
        cos_set_error(ENODEV, "no suitable Vulkan device with external memory/semaphore");
        cos_vk_lease_release(lease);
        return -1;
    }
    {
        float priority = 1.0f;
        VkDeviceQueueCreateInfo qci;
        memset(&qci, 0, sizeof(qci));
        qci.sType = VK_ST_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = best_family;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &priority;
        VkPhysicalDeviceTimelineSemaphoreFeatures tsf;
        memset(&tsf, 0, sizeof(tsf));
        tsf.sType = VK_ST_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        tsf.timelineSemaphore = 1u;
        const char *exts[2];
        exts[0] = "VK_KHR_external_memory_fd";
        exts[1] = "VK_KHR_external_semaphore_fd";
        VkDeviceCreateInfo dci;
        memset(&dci, 0, sizeof(dci));
        dci.sType = VK_ST_DEVICE_CREATE_INFO;
        dci.pNext = &tsf;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 2u;
        dci.ppEnabledExtensionNames = exts;
        res = fn->create_device(best_phys, &dci, NULL, &lease->device);
        if (res != 0 || !lease->device) {
            cos_set_error(EIO, "vkCreateDevice failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
    }
    lease->queue_family = best_family;
    {
        PFN_vkGetDeviceProcAddr gdpa = fn->get_device_proc;
        COS_VK_BIND_DEV_OR_FAIL(destroy_device, "vkDestroyDevice");
        COS_VK_BIND_DEV_OR_FAIL(wait_idle, "vkDeviceWaitIdle");
        COS_VK_BIND_DEV_OR_FAIL(get_queue, "vkGetDeviceQueue");
        COS_VK_BIND_DEV_OR_FAIL(create_buffer, "vkCreateBuffer");
        COS_VK_BIND_DEV_OR_FAIL(destroy_buffer, "vkDestroyBuffer");
        COS_VK_BIND_DEV_OR_FAIL(get_buf_reqs, "vkGetBufferMemoryRequirements");
        COS_VK_BIND_DEV_OR_FAIL(allocate_memory, "vkAllocateMemory");
        COS_VK_BIND_DEV_OR_FAIL(free_memory, "vkFreeMemory");
        COS_VK_BIND_DEV_OR_FAIL(bind_buffer_memory, "vkBindBufferMemory");
        COS_VK_BIND_DEV_OR_FAIL(map_memory, "vkMapMemory");
        COS_VK_BIND_DEV_OR_FAIL(unmap_memory, "vkUnmapMemory");
        COS_VK_BIND_DEV_OR_FAIL(create_semaphore, "vkCreateSemaphore");
        COS_VK_BIND_DEV_OR_FAIL(destroy_semaphore, "vkDestroySemaphore");
        COS_VK_BIND_DEV_OR_FAIL(signal_semaphore, "vkSignalSemaphore");
        COS_VK_BIND_DEV_OR_FAIL(wait_semaphores, "vkWaitSemaphores");
        COS_VK_BIND_DEV_OR_FAIL(get_memory_fd, "vkGetMemoryFdKHR");
        COS_VK_BIND_DEV_OR_FAIL(get_semaphore_fd, "vkGetSemaphoreFdKHR");
        COS_VK_BIND_DEV_OR_FAIL(create_pool, "vkCreateCommandPool");
        COS_VK_BIND_DEV_OR_FAIL(destroy_pool, "vkDestroyCommandPool");
        COS_VK_BIND_DEV_OR_FAIL(alloc_cmds, "vkAllocateCommandBuffers");
        COS_VK_BIND_DEV_OR_FAIL(free_cmds, "vkFreeCommandBuffers");
        COS_VK_BIND_DEV_OR_FAIL(reset_cmd, "vkResetCommandBuffer");
        COS_VK_BIND_DEV_OR_FAIL(begin_cmd, "vkBeginCommandBuffer");
        COS_VK_BIND_DEV_OR_FAIL(end_cmd, "vkEndCommandBuffer");
        COS_VK_BIND_DEV_OR_FAIL(cmd_copy, "vkCmdCopyBuffer");
        COS_VK_BIND_DEV_OR_FAIL(cmd_barrier, "vkCmdPipelineBarrier");
        COS_VK_BIND_DEV_OR_FAIL(queue_submit, "vkQueueSubmit");
        COS_VK_BIND_DEV_OR_FAIL(create_fence, "vkCreateFence");
        COS_VK_BIND_DEV_OR_FAIL(destroy_fence, "vkDestroyFence");
        COS_VK_BIND_DEV_OR_FAIL(wait_fences, "vkWaitForFences");
        COS_VK_BIND_DEV_OR_FAIL(reset_fences, "vkResetFences");
    }
    fn->get_queue(lease->device, best_family, 0u, &lease->queue);
    if (!lease->queue) {
        cos_set_error(EIO, "vkGetDeviceQueue returned null");
        cos_vk_lease_release(lease);
        return -1;
    }
    lease->buffer_size = (VkDeviceSize)min_bytes;
    {
        VkExternalMemoryBufferCreateInfo emb;
        memset(&emb, 0, sizeof(emb));
        emb.sType = VK_ST_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        emb.handleTypes = VK_EXT_MEM_HANDLE_FD;
        VkBufferCreateInfo bci;
        memset(&bci, 0, sizeof(bci));
        bci.sType = VK_ST_BUFFER_CREATE_INFO;
        bci.pNext = &emb;
        bci.size = lease->buffer_size;
        bci.usage = VK_BUF_STORAGE | VK_BUF_TRANSFER_DST;
        bci.sharingMode = 0u;
        res = fn->create_buffer(lease->device, &bci, NULL, &lease->buffer);
        if (res != 0 || !lease->buffer) {
            cos_set_error(EIO, "vkCreateBuffer failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
    }
    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    fn->get_buf_reqs(lease->device, lease->buffer, &req);
    if (req.size == 0u || req.size > (uint64_t)SIZE_MAX) {
        cos_set_error(EIO, "invalid Vulkan buffer memory requirements");
        cos_vk_lease_release(lease);
        return -1;
    }
    lease->alloc_size = req.size;
    VkPhysicalDeviceMemoryProperties mp;
    memset(&mp, 0, sizeof(mp));
    fn->get_mem_props(best_phys, &mp);
    int mem_type = cos_vk_find_mem_type(&mp, req.memoryTypeBits,
                                        VK_MEM_DEVICE_LOCAL | VK_MEM_HOST_VISIBLE |
                                            VK_MEM_HOST_COHERENT,
                                        0);
    int direct = 1;
    if (mem_type < 0) {
        mem_type = cos_vk_find_mem_type(&mp, req.memoryTypeBits, VK_MEM_DEVICE_LOCAL, 1);
        if (mem_type >= 0) {
            direct = 0;
        }
    }
    if (mem_type < 0) {
        mem_type = cos_vk_find_mem_type(&mp, req.memoryTypeBits,
                                        VK_MEM_HOST_VISIBLE | VK_MEM_HOST_COHERENT, 0);
        direct = 1;
    }
    if (mem_type < 0) {
        cos_set_error(EIO, "no suitable Vulkan memory type");
        cos_vk_lease_release(lease);
        return -1;
    }
    lease->direct = direct;
    {
        VkMemoryDedicatedAllocateInfo ded;
        memset(&ded, 0, sizeof(ded));
        ded.sType = VK_ST_MEMORY_DEDICATED_ALLOCATE_INFO;
        ded.image = NULL;
        ded.buffer = lease->buffer;
        VkExportMemoryAllocateInfo exp_info;
        memset(&exp_info, 0, sizeof(exp_info));
        exp_info.sType = VK_ST_EXPORT_MEMORY_ALLOCATE_INFO;
        exp_info.handleTypes = VK_EXT_MEM_HANDLE_FD;
        exp_info.pNext = best_dedicated ? &ded : NULL;
        VkMemoryAllocateInfo mai;
        memset(&mai, 0, sizeof(mai));
        mai.sType = VK_ST_MEMORY_ALLOCATE_INFO;
        mai.pNext = &exp_info;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = (uint32_t)mem_type;
        res = fn->allocate_memory(lease->device, &mai, NULL, &lease->memory);
        if (res != 0 && !best_dedicated) {
            exp_info.pNext = &ded;
            res = fn->allocate_memory(lease->device, &mai, NULL, &lease->memory);
        }
        if (res != 0 || !lease->memory) {
            cos_set_error(EIO, "vkAllocateMemory failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        res = fn->bind_buffer_memory(lease->device, lease->buffer, lease->memory, 0u);
        if (res != 0) {
            cos_set_error(EIO, "vkBindBufferMemory failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
    }
    if (direct) {
        res = fn->map_memory(lease->device, lease->memory, 0u, req.size, 0u, &lease->mapped);
        if (res != 0 || !lease->mapped) {
            cos_set_error(EIO, "vkMapMemory failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
    } else {
        VkBufferCreateInfo sbci;
        memset(&sbci, 0, sizeof(sbci));
        sbci.sType = VK_ST_BUFFER_CREATE_INFO;
        sbci.size = lease->buffer_size;
        sbci.usage = VK_BUF_TRANSFER_SRC;
        sbci.sharingMode = 0u;
        res = fn->create_buffer(lease->device, &sbci, NULL, &lease->staging_buffer);
        if (res != 0 || !lease->staging_buffer) {
            cos_set_error(EIO, "vkCreateBuffer staging failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        VkMemoryRequirements sreq;
        memset(&sreq, 0, sizeof(sreq));
        fn->get_buf_reqs(lease->device, lease->staging_buffer, &sreq);
        int stype = cos_vk_find_mem_type(&mp, sreq.memoryTypeBits,
                                         VK_MEM_HOST_VISIBLE | VK_MEM_HOST_COHERENT, 0);
        if (stype < 0 || sreq.size == 0u || sreq.size > (uint64_t)SIZE_MAX) {
            cos_set_error(EIO, "no host-visible Vulkan memory for staging");
            cos_vk_lease_release(lease);
            return -1;
        }
        VkMemoryAllocateInfo smai;
        memset(&smai, 0, sizeof(smai));
        smai.sType = VK_ST_MEMORY_ALLOCATE_INFO;
        smai.allocationSize = sreq.size;
        smai.memoryTypeIndex = (uint32_t)stype;
        res = fn->allocate_memory(lease->device, &smai, NULL, &lease->staging_memory);
        if (res != 0 || !lease->staging_memory) {
            cos_set_error(EIO, "vkAllocateMemory staging failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        res = fn->bind_buffer_memory(lease->device, lease->staging_buffer,
                                     lease->staging_memory, 0u);
        if (res != 0) {
            cos_set_error(EIO, "vkBindBufferMemory staging failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        void *smap = NULL;
        res = fn->map_memory(lease->device, lease->staging_memory, 0u, sreq.size, 0u, &smap);
        if (res != 0 || !smap) {
            cos_set_error(EIO, "vkMapMemory staging failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        lease->staging_map = (uint8_t *)smap;
    }
    {
        VkFenceCreateInfo fci;
        memset(&fci, 0, sizeof(fci));
        fci.sType = VK_ST_FENCE_CREATE_INFO;
        res = fn->create_fence(lease->device, &fci, NULL, &lease->fence);
        if (res != 0 || !lease->fence) {
            cos_set_error(EIO, "vkCreateFence failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        VkCommandPoolCreateInfo pci;
        memset(&pci, 0, sizeof(pci));
        pci.sType = VK_ST_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_CMD_POOL_RESET_BUFFER;
        pci.queueFamilyIndex = best_family;
        res = fn->create_pool(lease->device, &pci, NULL, &lease->pool);
        if (res != 0 || !lease->pool) {
            cos_set_error(EIO, "vkCreateCommandPool failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        VkCommandBufferAllocateInfo cai;
        memset(&cai, 0, sizeof(cai));
        cai.sType = VK_ST_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = lease->pool;
        cai.level = VK_CMD_LEVEL_PRIMARY;
        cai.commandBufferCount = 1u;
        res = fn->alloc_cmds(lease->device, &cai, &lease->cmd);
        if (res != 0 || !lease->cmd) {
            cos_set_error(EIO, "vkAllocateCommandBuffers failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
    }
    {
        VkSemaphoreTypeCreateInfo stci;
        memset(&stci, 0, sizeof(stci));
        stci.sType = VK_ST_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TIMELINE;
        stci.initialValue = 0u;
        VkExportSemaphoreCreateInfo sexp;
        memset(&sexp, 0, sizeof(sexp));
        sexp.sType = VK_ST_EXPORT_SEMAPHORE_CREATE_INFO;
        sexp.pNext = &stci;
        sexp.handleTypes = VK_EXT_MEM_HANDLE_FD;
        VkSemaphoreCreateInfo sci;
        memset(&sci, 0, sizeof(sci));
        sci.sType = VK_ST_SEMAPHORE_CREATE_INFO;
        sci.pNext = &sexp;
        res = fn->create_semaphore(lease->device, &sci, NULL, &lease->semaphore);
        if (res != 0 || !lease->semaphore) {
            cos_set_error(EIO, "vkCreateSemaphore failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        int32_t mfd = -1;
        VkMemoryGetFdInfoKHR mgfi;
        memset(&mgfi, 0, sizeof(mgfi));
        mgfi.sType = VK_ST_MEMORY_GET_FD_INFO_KHR;
        mgfi.memory = lease->memory;
        mgfi.handleType = VK_EXT_MEM_HANDLE_FD;
        res = fn->get_memory_fd(lease->device, &mgfi, &mfd);
        if (res != 0 || mfd < 0) {
            cos_set_error(EIO, "vkGetMemoryFdKHR failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        lease->mem_fd = mfd;
        int32_t sfd = -1;
        VkSemaphoreGetFdInfoKHR sgfi;
        memset(&sgfi, 0, sizeof(sgfi));
        sgfi.sType = VK_ST_SEMAPHORE_GET_FD_INFO_KHR;
        sgfi.semaphore = lease->semaphore;
        sgfi.handleType = VK_EXT_MEM_HANDLE_FD;
        res = fn->get_semaphore_fd(lease->device, &sgfi, &sfd);
        if (res != 0 || sfd < 0) {
            cos_set_error(EIO, "vkGetSemaphoreFdKHR failed (%d)", (int)res);
            cos_vk_lease_release(lease);
            return -1;
        }
        lease->sem_fd = sfd;
        (void)fcntl(lease->mem_fd, F_SETFD, FD_CLOEXEC);
        (void)fcntl(lease->sem_fd, F_SETFD, FD_CLOEXEC);
    }
    {
        int32_t out_m = fcntl(lease->mem_fd, F_DUPFD_CLOEXEC, 3);
        if (out_m < 0) {
            cos_set_os_error(errno, "dup memory fd");
            cos_vk_lease_release(lease);
            return -1;
        }
        int32_t out_s = fcntl(lease->sem_fd, F_DUPFD_CLOEXEC, 3);
        if (out_s < 0) {
            cos_set_os_error(errno, "dup semaphore fd");
            (void)close(out_m);
            cos_vk_lease_release(lease);
            return -1;
        }
        uint64_t lease_id = cos_vk_lease_register(lease);
        if (lease_id == 0u) {
            (void)close(out_m);
            (void)close(out_s);
            cos_vk_lease_release(lease);
            return -1;
        }
        *out_handle = lease_id;
        *out_mem_fd = out_m;
        *out_sem_fd = out_s;
        *out_alloc_bytes = (uint64_t)lease->alloc_size;
        memcpy(out_uuid16, best_uuid, VK_UUID_LEN);
    }
    return 0;
}

static int32_t cos_vk_lease_upload_and_signal_impl(ba_cos_vk_lease *lease,
                                                   const uint8_t *data, size_t len,
                                                   uint64_t offset, uint64_t signal_value) {
    if (len > 0u && !data) {
        cos_set_error(EINVAL, "null upload data");
        return -1;
    }
    cos_mutex_lock(&lease->lock);
    if (offset > (uint64_t)lease->buffer_size ||
        (uint64_t)len > (uint64_t)lease->buffer_size - offset) {
        cos_mutex_unlock(&lease->lock);
        cos_set_error(EINVAL, "upload range exceeds Vulkan buffer");
        return -1;
    }
    if (signal_value <= lease->last_signal) {
        cos_mutex_unlock(&lease->lock);
        cos_set_error(EINVAL, "timeline signal value must be strictly increasing");
        return -1;
    }
    ba_cos_vk_fn *fn = lease->fn;
    VkResult r = fn->reset_fences(lease->device, 1u, &lease->fence);
    if (r == 0) {
        r = fn->reset_cmd(lease->cmd, 0u);
    }
    if (r == 0) {
        VkCommandBufferBeginInfo bi;
        memset(&bi, 0, sizeof(bi));
        bi.sType = VK_ST_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_CMD_USAGE_ONE_TIME;
        r = fn->begin_cmd(lease->cmd, &bi);
    }
    if (r == 0) {
        if (len > 0u) {
            if (lease->direct) {
                memcpy((uint8_t *)lease->mapped + offset, data, len);
            } else {
                memcpy(lease->staging_map, data, len);
                VkMemoryBarrier mb;
                memset(&mb, 0, sizeof(mb));
                mb.sType = VK_ST_MEMORY_BARRIER;
                mb.srcAccessMask = VK_ACCESS_HOST_WRITE;
                mb.dstAccessMask = VK_ACCESS_TRANSFER_READ;
                fn->cmd_barrier(lease->cmd, VK_STAGE_HOST, VK_STAGE_TRANSFER, 0u, 1u, &mb,
                                0u, NULL, 0u, NULL);
                VkBufferCopy region;
                region.srcOffset = 0u;
                region.dstOffset = (VkDeviceSize)offset;
                region.size = (VkDeviceSize)len;
                fn->cmd_copy(lease->cmd, lease->staging_buffer, lease->buffer, 1u, &region);
            }
        }
        VkBufferMemoryBarrier bmb;
        memset(&bmb, 0, sizeof(bmb));
        bmb.sType = VK_ST_BUFFER_MEMORY_BARRIER;
        if (lease->direct) {
            bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE | VK_ACCESS_TRANSFER_WRITE |
                                VK_ACCESS_HOST_WRITE;
        } else {
            bmb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE;
        }
        bmb.dstAccessMask = 0u;
        bmb.srcQueueFamilyIndex = lease->queue_family;
        bmb.dstQueueFamilyIndex = VK_EXTERNAL_QUEUE_FAMILY;
        bmb.buffer = lease->buffer;
        bmb.offset = 0u;
        bmb.size = VK_WHOLE_SIZE;
        fn->cmd_barrier(lease->cmd, VK_STAGE_ALL_COMMANDS | VK_STAGE_HOST, VK_STAGE_BOTTOM,
                        0u, 0u, NULL, 1u, &bmb, 0u, NULL);
        r = fn->end_cmd(lease->cmd);
    }
    if (r == 0) {
        VkSubmitInfo si;
        memset(&si, 0, sizeof(si));
        si.sType = VK_ST_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &lease->cmd;
        r = fn->queue_submit(lease->queue, 1u, &si, lease->fence);
    }
    if (r == 0) {
        r = fn->wait_fences(lease->device, 1u, &lease->fence, 1u, UINT64_MAX);
    }
    if (r == 0) {
        VkSemaphoreSignalInfo ssi;
        memset(&ssi, 0, sizeof(ssi));
        ssi.sType = VK_ST_SEMAPHORE_SIGNAL_INFO;
        ssi.semaphore = lease->semaphore;
        ssi.value = signal_value;
        r = fn->signal_semaphore(lease->device, &ssi);
    }
    if (r != 0) {
        cos_mutex_unlock(&lease->lock);
        cos_set_error(EIO, "Vulkan lease upload failed (%d)", (int)r);
        return -1;
    }
    lease->last_signal = signal_value;
    lease->has_signal = 1;
    cos_mutex_unlock(&lease->lock);
    return 0;
}

int32_t ba_cos_vk_lease_upload_and_signal(uint64_t handle, const uint8_t *data, size_t len,
                                          uint64_t offset, uint64_t signal_value) {
    cos_clear_error();
    ba_cos_vk_lease *lease = cos_vk_lease_acquire(handle);
    if (!lease) {
        return -1;
    }
    int32_t rc = cos_vk_lease_upload_and_signal_impl(lease, data, len, offset, signal_value);
    cos_vk_lease_put(lease);
    return rc;
}

static int32_t cos_vk_lease_signal_impl(ba_cos_vk_lease *lease, uint64_t signal_value) {
    cos_mutex_lock(&lease->lock);
    if (signal_value <= lease->last_signal) {
        cos_mutex_unlock(&lease->lock);
        cos_set_error(EINVAL, "timeline signal value must be strictly increasing");
        return -1;
    }
    VkSemaphoreSignalInfo ssi;
    memset(&ssi, 0, sizeof(ssi));
    ssi.sType = VK_ST_SEMAPHORE_SIGNAL_INFO;
    ssi.semaphore = lease->semaphore;
    ssi.value = signal_value;
    VkResult r = lease->fn->signal_semaphore(lease->device, &ssi);
    if (r != 0) {
        cos_mutex_unlock(&lease->lock);
        cos_set_error(EIO, "vkSignalSemaphore failed (%d)", (int)r);
        return -1;
    }
    lease->last_signal = signal_value;
    lease->has_signal = 1;
    cos_mutex_unlock(&lease->lock);
    return 0;
}

int32_t ba_cos_vk_lease_signal(uint64_t handle, uint64_t signal_value) {
    cos_clear_error();
    ba_cos_vk_lease *lease = cos_vk_lease_acquire(handle);
    if (!lease) {
        return -1;
    }
    int32_t rc = cos_vk_lease_signal_impl(lease, signal_value);
    cos_vk_lease_put(lease);
    return rc;
}

int32_t ba_cos_vk_lease_destroy(uint64_t handle) {
    cos_clear_error();
    if (handle == 0u) {
        cos_set_error(EINVAL, "invalid Vulkan lease handle");
        return -1;
    }
    ba_cos_vk_lease *lease = NULL;
    int do_free = 0;
    cos_mutex_lock(&g_cos_vk_leases_mutex);
    for (size_t i = 0u; i < g_cos_vk_leases_len; i++) {
        if (g_cos_vk_leases[i].handle == handle) {
            lease = g_cos_vk_leases[i].lease;
            g_cos_vk_leases[i] = g_cos_vk_leases[g_cos_vk_leases_len - 1u];
            g_cos_vk_leases_len--;
            lease->closing = 1;
            do_free = lease->refs == 0u ? 1 : 0;
            break;
        }
    }
    cos_mutex_unlock(&g_cos_vk_leases_mutex);
    if (!lease) {
        return 0;
    }
    if (do_free) {
        cos_vk_lease_release(lease);
    }
    return 0;
}
#endif /* __linux__ */

/* =========================================================================
 * Zero-copy GPU leases — macOS Metal (dlopen/objc_msgSend, pure C11)
 * ========================================================================= */
#if defined(__APPLE__)
typedef void *ba_cos_metal_id;
typedef void *ba_cos_metal_sel;

typedef void *(*CosMetalSelReg)(const char *);
typedef ba_cos_metal_id (*CosMetalCreateDevice)(void);
typedef ba_cos_metal_id (*CosMetalMsgNewBuf)(ba_cos_metal_id, ba_cos_metal_sel, void *,
                                             unsigned long, unsigned long, ba_cos_metal_id);
typedef uint64_t (*CosMetalMsgRegistry)(ba_cos_metal_id, ba_cos_metal_sel);
typedef void (*CosMetalMsgRelease)(ba_cos_metal_id, ba_cos_metal_sel);
typedef int32_t (*CosMetalMsgWaitEvent)(ba_cos_metal_id, ba_cos_metal_sel, uint64_t, uint64_t);

typedef struct ba_cos_metal_api {
    int state;
    void *objc_lib;
    void *metal_lib;
    void *msg_send_addr;
    CosMetalSelReg sel_register;
    CosMetalCreateDevice create_default_device;
} ba_cos_metal_api;

static ba_cos_mutex g_cos_metal_mutex = BA_COS_MUTEX_INIT;
static ba_cos_metal_api g_cos_metal = {0, NULL, NULL, NULL, NULL, NULL};

static void cos_metal_copy_fn(const void *src, size_t src_sz, void *out, size_t out_sz) {
    memset(out, 0, out_sz);
    size_t n = out_sz < src_sz ? out_sz : src_sz;
    memcpy(out, src, n);
}

static int cos_metal_load(void) {
    cos_mutex_lock(&g_cos_metal_mutex);
    if (g_cos_metal.state == 1) {
        cos_mutex_unlock(&g_cos_metal_mutex);
        return 0;
    }
    if (g_cos_metal.state == -1) {
        cos_mutex_unlock(&g_cos_metal_mutex);
        cos_set_error(ENOENT, "Metal framework unavailable");
        return -1;
    }
    void *objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!objc) {
        objc = dlopen("/usr/lib/libobjc.dylib", RTLD_NOW | RTLD_LOCAL);
    }
    if (!objc) {
        g_cos_metal.state = -1;
        cos_mutex_unlock(&g_cos_metal_mutex);
        cos_set_error(ENOENT, "libobjc unavailable");
        return -1;
    }
    void *msg = dlsym(objc, "objc_msgSend");
    if (!msg) {
        msg = dlsym(objc, "_objc_msgSend");
    }
    void *selreg_sym = dlsym(objc, "sel_registerName");
    if (!msg || !selreg_sym) {
        (void)dlclose(objc);
        g_cos_metal.state = -1;
        cos_mutex_unlock(&g_cos_metal_mutex);
        cos_set_error(ENOENT, "Objective-C runtime symbols unavailable");
        return -1;
    }
    CosMetalSelReg selreg;
    cos_metal_copy_fn(&selreg_sym, sizeof(selreg_sym), &selreg, sizeof(selreg));
    void *metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal",
                         RTLD_NOW | RTLD_LOCAL);
    if (!metal) {
        (void)dlclose(objc);
        g_cos_metal.state = -1;
        cos_mutex_unlock(&g_cos_metal_mutex);
        cos_set_error(ENOENT, "Metal framework dlopen failed");
        return -1;
    }
    void *createdev_sym = dlsym(metal, "MTLCreateSystemDefaultDevice");
    if (!createdev_sym) {
        (void)dlclose(metal);
        (void)dlclose(objc);
        g_cos_metal.state = -1;
        cos_mutex_unlock(&g_cos_metal_mutex);
        cos_set_error(ENOENT, "MTLCreateSystemDefaultDevice unavailable");
        return -1;
    }
    CosMetalCreateDevice createdev;
    cos_metal_copy_fn(&createdev_sym, sizeof(createdev_sym), &createdev, sizeof(createdev));
    g_cos_metal.objc_lib = objc;
    g_cos_metal.metal_lib = metal;
    g_cos_metal.msg_send_addr = msg;
    g_cos_metal.sel_register = selreg;
    g_cos_metal.create_default_device = createdev;
    g_cos_metal.state = 1;
    cos_mutex_unlock(&g_cos_metal_mutex);
    return 0;
}

static ba_cos_metal_sel cos_metal_sel(const char *name) {
    return g_cos_metal.sel_register(name);
}

typedef struct ba_cos_metal_lease {
    uint32_t magic;
    uint8_t *mapped;
    size_t length;
    int32_t fd;
    ba_cos_metal_id buffer;
    size_t refs;
    int closing;
} ba_cos_metal_lease;

typedef struct ba_cos_metal_slot {
    uint64_t handle;
    ba_cos_metal_lease *lease;
} ba_cos_metal_slot;

static ba_cos_mutex g_cos_metal_leases_mutex = BA_COS_MUTEX_INIT;
static ba_cos_metal_slot *g_cos_metal_leases = NULL;
static size_t g_cos_metal_leases_len = 0u;
static size_t g_cos_metal_leases_cap = 0u;
static uint64_t g_cos_next_metal_lease_id = 1u;

static uint64_t cos_metal_lease_register(ba_cos_metal_lease *lease) {
    cos_mutex_lock(&g_cos_metal_leases_mutex);
    if (g_cos_metal_leases_len == g_cos_metal_leases_cap) {
        size_t next = g_cos_metal_leases_cap ? g_cos_metal_leases_cap * 2u : 16u;
        if (next < g_cos_metal_leases_cap ||
            next > SIZE_MAX / sizeof(ba_cos_metal_slot)) {
            cos_mutex_unlock(&g_cos_metal_leases_mutex);
            cos_set_error(ENOMEM, "Metal lease table overflow");
            return 0u;
        }
        ba_cos_metal_slot *grown =
            (ba_cos_metal_slot *)realloc(g_cos_metal_leases,
                                         next * sizeof(ba_cos_metal_slot));
        if (!grown) {
            cos_mutex_unlock(&g_cos_metal_leases_mutex);
            cos_set_error(ENOMEM, "Metal lease table allocation failed");
            return 0u;
        }
        g_cos_metal_leases = grown;
        g_cos_metal_leases_cap = next;
    }
    uint64_t id = g_cos_next_metal_lease_id++;
    if (id == 0u) {
        id = g_cos_next_metal_lease_id++;
    }
    g_cos_metal_leases[g_cos_metal_leases_len].handle = id;
    g_cos_metal_leases[g_cos_metal_leases_len].lease = lease;
    g_cos_metal_leases_len++;
    cos_mutex_unlock(&g_cos_metal_leases_mutex);
    return id;
}

static void cos_metal_lease_release(ba_cos_metal_lease *lease) {
    if (!lease) {
        return;
    }
    lease->magic = 0u;
    if (lease->buffer) {
        CosMetalMsgRelease rel;
        cos_metal_copy_fn(&g_cos_metal.msg_send_addr, sizeof(g_cos_metal.msg_send_addr),
                          &rel, sizeof(rel));
        rel(lease->buffer, cos_metal_sel("release"));
    }
    if (lease->mapped) {
        (void)munmap(lease->mapped, lease->length);
    }
    if (lease->fd >= 0) {
        (void)close(lease->fd);
    }
    free(lease);
}

static ba_cos_metal_lease *cos_metal_lease_acquire(uint64_t handle) {
    if (handle == 0u) {
        cos_set_error(EINVAL, "invalid Metal lease handle");
        return NULL;
    }
    ba_cos_metal_lease *lease = NULL;
    cos_mutex_lock(&g_cos_metal_leases_mutex);
    for (size_t i = 0u; i < g_cos_metal_leases_len; i++) {
        if (g_cos_metal_leases[i].handle == handle) {
            lease = g_cos_metal_leases[i].lease;
            lease->refs++;
            break;
        }
    }
    cos_mutex_unlock(&g_cos_metal_leases_mutex);
    if (!lease) {
        cos_set_error(EINVAL, "invalid Metal lease handle");
        return NULL;
    }
    return lease;
}

static void cos_metal_lease_put(ba_cos_metal_lease *lease) {
    int do_free = 0;
    cos_mutex_lock(&g_cos_metal_leases_mutex);
    if (lease->refs > 0u) {
        lease->refs--;
    }
    if (lease->closing && lease->refs == 0u) {
        do_free = 1;
    }
    cos_mutex_unlock(&g_cos_metal_leases_mutex);
    if (do_free) {
        cos_metal_lease_release(lease);
    }
}

int32_t ba_cos_metal_lease_create(uint64_t min_bytes, uint64_t *out_handle,
                                  int32_t *out_fd, uint64_t *out_alloc_bytes,
                                  uint64_t *out_registry_id) {
    cos_clear_error();
    if (out_handle) *out_handle = 0u;
    if (out_fd) *out_fd = -1;
    if (out_alloc_bytes) *out_alloc_bytes = 0u;
    if (out_registry_id) *out_registry_id = 0u;
    if (!out_handle || !out_fd || !out_alloc_bytes || !out_registry_id) {
        cos_set_error(EINVAL, "invalid Metal lease output arguments");
        return -1;
    }
    if (min_bytes == 0u || min_bytes > UINT64_MAX - 16383u) {
        cos_set_error(EINVAL, "invalid Metal lease size");
        return -1;
    }
    uint64_t length64 = (min_bytes + 16383u) & ~(uint64_t)16383u;
    if (length64 > (uint64_t)SIZE_MAX || length64 > (uint64_t)INT64_MAX) {
        cos_set_error(EOVERFLOW, "Metal lease size overflow");
        return -1;
    }
    size_t length = (size_t)length64;
    if (cos_metal_load() != 0) {
        return -1;
    }
    int32_t fd = -1;
    for (;;) {
        uint64_t random_u64 = 0u;
        arc4random_buf(&random_u64, sizeof(random_u64));
        char name[64];
        (void)snprintf(name, sizeof(name), "/ba-%016llx",
                       (unsigned long long)random_u64);
        fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) {
            if (shm_unlink(name) != 0) {
                int e = errno;
                (void)close(fd);
                cos_set_os_error(e, "shm_unlink");
                return -1;
            }
            break;
        }
        if (errno == EEXIST) {
            continue;
        }
        cos_set_os_error(errno, "shm_open");
        return -1;
    }
    if (ftruncate(fd, (off_t)length) != 0) {
        int e = errno;
        (void)close(fd);
        cos_set_os_error(e, "ftruncate");
        return -1;
    }
    void *base = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        int e = errno;
        (void)close(fd);
        cos_set_os_error(e, "mmap Metal lease");
        return -1;
    }
    if (((uintptr_t)base % 16384u) != 0u) {
        (void)munmap(base, length);
        (void)close(fd);
        cos_set_error(EINVAL, "Metal lease mapping is not 16 KiB aligned");
        return -1;
    }
    uint8_t *mapped = (uint8_t *)base;
    ba_cos_metal_id device = g_cos_metal.create_default_device();
    if (!device) {
        (void)munmap(mapped, length);
        (void)close(fd);
        cos_set_error(EIO, "MTLCreateSystemDefaultDevice returned null");
        return -1;
    }
    CosMetalMsgRegistry registry_fn;
    cos_metal_copy_fn(&g_cos_metal.msg_send_addr, sizeof(g_cos_metal.msg_send_addr),
                      &registry_fn, sizeof(registry_fn));
    uint64_t registry = registry_fn(device, cos_metal_sel("registryID"));
    CosMetalMsgNewBuf new_buf_fn;
    cos_metal_copy_fn(&g_cos_metal.msg_send_addr, sizeof(g_cos_metal.msg_send_addr),
                      &new_buf_fn, sizeof(new_buf_fn));
    ba_cos_metal_sel sel_new_buf =
        cos_metal_sel("newBufferWithBytesNoCopy:length:options:deallocator:");
    ba_cos_metal_id buffer = new_buf_fn(device, sel_new_buf, mapped,
                                        (unsigned long)length, 0u, NULL);
    if (!buffer) {
        (void)munmap(mapped, length);
        (void)close(fd);
        cos_set_error(EIO, "newBufferWithBytesNoCopy failed");
        return -1;
    }
    int32_t out_fd_copy = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (out_fd_copy < 0) {
        int e = errno;
        CosMetalMsgRelease rel;
        cos_metal_copy_fn(&g_cos_metal.msg_send_addr, sizeof(g_cos_metal.msg_send_addr),
                          &rel, sizeof(rel));
        rel(buffer, cos_metal_sel("release"));
        (void)munmap(mapped, length);
        (void)close(fd);
        cos_set_os_error(e, "dup Metal lease fd");
        return -1;
    }
    ba_cos_metal_lease *lease = (ba_cos_metal_lease *)calloc(1, sizeof(*lease));
    if (!lease) {
        CosMetalMsgRelease rel;
        cos_metal_copy_fn(&g_cos_metal.msg_send_addr, sizeof(g_cos_metal.msg_send_addr),
                          &rel, sizeof(rel));
        rel(buffer, cos_metal_sel("release"));
        (void)munmap(mapped, length);
        (void)close(fd);
        (void)close(out_fd_copy);
        cos_set_error(ENOMEM, "Metal lease allocation failed");
        return -1;
    }
    lease->magic = BA_COS_METAL_MAGIC;
    lease->mapped = mapped;
    lease->length = length;
    lease->fd = fd;
    lease->buffer = buffer;
    uint64_t lease_id = cos_metal_lease_register(lease);
    if (lease_id == 0u) {
        cos_metal_lease_release(lease);
        (void)close(out_fd_copy);
        return -1;
    }
    *out_handle = lease_id;
    *out_fd = out_fd_copy;
    *out_alloc_bytes = length64;
    *out_registry_id = registry;
    return 0;
}

static int32_t cos_metal_lease_write_impl(ba_cos_metal_lease *lease,
                                          const uint8_t *data, size_t len,
                                          uint64_t offset) {
    if (len > 0u && !data) {
        cos_set_error(EINVAL, "null Metal lease write data");
        return -1;
    }
    if (offset > (uint64_t)lease->length ||
        (uint64_t)len > (uint64_t)lease->length - offset) {
        cos_set_error(EINVAL, "Metal lease write exceeds allocation");
        return -1;
    }
    if (len > 0u) {
        memcpy(lease->mapped + offset, data, len);
        cos_fence_seq_cst();
    }
    return 0;
}

int32_t ba_cos_metal_lease_write(uint64_t handle, const uint8_t *data, size_t len,
                                 uint64_t offset) {
    cos_clear_error();
    ba_cos_metal_lease *lease = cos_metal_lease_acquire(handle);
    if (!lease) {
        return -1;
    }
    int32_t rc = cos_metal_lease_write_impl(lease, data, len, offset);
    cos_metal_lease_put(lease);
    return rc;
}

int32_t ba_cos_metal_lease_destroy(uint64_t handle) {
    cos_clear_error();
    if (handle == 0u) {
        cos_set_error(EINVAL, "invalid Metal lease handle");
        return -1;
    }
    ba_cos_metal_lease *lease = NULL;
    int do_free = 0;
    cos_mutex_lock(&g_cos_metal_leases_mutex);
    for (size_t i = 0u; i < g_cos_metal_leases_len; i++) {
        if (g_cos_metal_leases[i].handle == handle) {
            lease = g_cos_metal_leases[i].lease;
            g_cos_metal_leases[i] = g_cos_metal_leases[g_cos_metal_leases_len - 1u];
            g_cos_metal_leases_len--;
            lease->closing = 1;
            do_free = lease->refs == 0u ? 1 : 0;
            break;
        }
    }
    cos_mutex_unlock(&g_cos_metal_leases_mutex);
    if (!lease) {
        return 0;
    }
    if (do_free) {
        cos_metal_lease_release(lease);
    }
    return 0;
}

int32_t ba_cos_metal_shared_event_wait(uint64_t event_ptr, uint64_t value) {
    cos_clear_error();
    if (event_ptr == 0u) {
        cos_set_error(EINVAL, "invalid Metal shared event");
        return -1;
    }
    if (cos_metal_load() != 0) {
        return -1;
    }
    CosMetalMsgWaitEvent wait_fn;
    cos_metal_copy_fn(&g_cos_metal.msg_send_addr, sizeof(g_cos_metal.msg_send_addr),
                      &wait_fn, sizeof(wait_fn));
    ba_cos_metal_sel sel = cos_metal_sel("waitUntilSignaledValue:timeoutMS:");
    ba_cos_metal_id event = (ba_cos_metal_id)(uintptr_t)event_ptr;
    for (;;) {
        int32_t signaled = wait_fn(event, sel, value, 60000u);
        if (signaled) {
            return 0;
        }
    }
}
#endif /* __APPLE__ */

/* =========================================================================
 * Non-Linux Vulkan lease stubs
 * ========================================================================= */
#if !defined(__linux__)
int32_t ba_cos_vk_lease_create(uint64_t min_bytes, uint64_t *out_handle,
                               int32_t *out_mem_fd, int32_t *out_sem_fd,
                               uint64_t *out_alloc_bytes, uint8_t *out_uuid16,
                               size_t uuid_len) {
    (void)min_bytes;
    (void)out_uuid16;
    (void)uuid_len;
    cos_clear_error();
    if (out_handle) *out_handle = 0u;
    if (out_mem_fd) *out_mem_fd = -1;
    if (out_sem_fd) *out_sem_fd = -1;
    if (out_alloc_bytes) *out_alloc_bytes = 0u;
    cos_set_error(ENOTSUP, "Vulkan lease export is unsupported on this platform");
    return -1;
}

int32_t ba_cos_vk_lease_upload_and_signal(uint64_t handle, const uint8_t *data, size_t len,
                                          uint64_t offset, uint64_t signal_value) {
    (void)handle;
    (void)data;
    (void)len;
    (void)offset;
    (void)signal_value;
    cos_clear_error();
    cos_set_error(ENOTSUP, "Vulkan lease export is unsupported on this platform");
    return -1;
}

int32_t ba_cos_vk_lease_signal(uint64_t handle, uint64_t signal_value) {
    (void)handle;
    (void)signal_value;
    cos_clear_error();
    cos_set_error(ENOTSUP, "Vulkan lease export is unsupported on this platform");
    return -1;
}

int32_t ba_cos_vk_lease_destroy(uint64_t handle) {
    (void)handle;
    cos_clear_error();
    cos_set_error(ENOTSUP, "Vulkan lease export is unsupported on this platform");
    return -1;
}
#endif

/* =========================================================================
 * Non-Apple Metal lease stubs
 * ========================================================================= */
#if !defined(__APPLE__)
int32_t ba_cos_metal_lease_create(uint64_t min_bytes, uint64_t *out_handle,
                                  int32_t *out_fd, uint64_t *out_alloc_bytes,
                                  uint64_t *out_registry_id) {
    (void)min_bytes;
    cos_clear_error();
    if (out_handle) *out_handle = 0u;
    if (out_fd) *out_fd = -1;
    if (out_alloc_bytes) *out_alloc_bytes = 0u;
    if (out_registry_id) *out_registry_id = 0u;
    cos_set_error(ENOTSUP, "Metal lease export is unsupported on this platform");
    return -1;
}

int32_t ba_cos_metal_lease_write(uint64_t handle, const uint8_t *data, size_t len,
                                 uint64_t offset) {
    (void)handle;
    (void)data;
    (void)len;
    (void)offset;
    cos_clear_error();
    cos_set_error(ENOTSUP, "Metal lease export is unsupported on this platform");
    return -1;
}

int32_t ba_cos_metal_lease_destroy(uint64_t handle) {
    (void)handle;
    cos_clear_error();
    cos_set_error(ENOTSUP, "Metal lease export is unsupported on this platform");
    return -1;
}

int32_t ba_cos_metal_shared_event_wait(uint64_t event_ptr, uint64_t value) {
    (void)event_ptr;
    (void)value;
    cos_clear_error();
    cos_set_error(ENOTSUP, "Metal shared event wait is unsupported on this platform");
    return -1;
}
#endif






