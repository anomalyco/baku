/*
 * Portable C11 OS backing for pure-Blood ba_scene_graph leases (BSG1).
 *
 * All symbols are prefixed ba_bsg_. Linux uses an unnamed sealed memfd;
 * other Unix platforms use an unlinked private temporary file with an
 * O_RDONLY reader; Windows uses an unnamed page-file section handle.
 * Error text is kept in thread-local storage for the Blood layer.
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

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#define BA_BSG_ERR_CAP 512u

static _Thread_local int32_t g_ba_bsg_error_code = 0;
static _Thread_local char g_ba_bsg_error_text[BA_BSG_ERR_CAP];

static void ba_bsg_clear_error_internal(void) {
    g_ba_bsg_error_code = 0;
    g_ba_bsg_error_text[0] = '\0';
}

static void ba_bsg_set_message(int32_t code, const char *msg) {
    g_ba_bsg_error_code = code;
    if (!msg) {
        g_ba_bsg_error_text[0] = '\0';
        return;
    }
    (void)snprintf(g_ba_bsg_error_text, sizeof(g_ba_bsg_error_text), "%s", msg);
}

#ifndef _WIN32
static void ba_bsg_set_os_error(int32_t code, const char *prefix) {
    int e = (int)code;
    if (e < 0) {
        e = errno;
    }
    g_ba_bsg_error_code = code;
    (void)snprintf(g_ba_bsg_error_text, sizeof(g_ba_bsg_error_text), "%s: %s",
                   prefix, strerror(e));
}
#endif

#ifdef _WIN32
static void ba_bsg_set_win_error(const char *prefix) {
    DWORD code = GetLastError();
    char *buf = NULL;
    DWORD n = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
            FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL, code, 0, (LPSTR)&buf, 0, NULL);
    g_ba_bsg_error_code = (int32_t)code;
    if (n > 0 && buf) {
        while (n > 0 && (buf[n - 1] == '\r' || buf[n - 1] == '\n' ||
                         buf[n - 1] == ' ' || buf[n - 1] == '.')) {
            buf[n - 1] = '\0';
            n--;
        }
        (void)snprintf(g_ba_bsg_error_text, sizeof(g_ba_bsg_error_text),
                       "%s: %s", prefix, buf);
        LocalFree(buf);
    } else {
        if (buf) {
            LocalFree(buf);
        }
        (void)snprintf(g_ba_bsg_error_text, sizeof(g_ba_bsg_error_text),
                       "%s: error %lu", prefix, (unsigned long)code);
    }
}
#endif

int32_t ba_bsg_last_error(void) {
    return g_ba_bsg_error_code;
}

void ba_bsg_clear_error(void) {
    ba_bsg_clear_error_internal();
}

uint64_t ba_bsg_error_len(void) {
    return (uint64_t)strlen(g_ba_bsg_error_text);
}

uint64_t ba_bsg_error_copy(uint8_t *dst, size_t dst_len) {
    size_t n = strlen(g_ba_bsg_error_text);
    if (dst && dst_len > 0) {
        size_t copy = n < dst_len ? n : dst_len;
        if (copy > 0) {
            memcpy(dst, g_ba_bsg_error_text, copy);
        }
    }
    return (uint64_t)n;
}

static _Atomic uint64_t g_ba_bsg_next_lease = 1u;

uint64_t ba_bsg_next_lease_id(void) {
    uint64_t cur = atomic_load_explicit(&g_ba_bsg_next_lease,
                                        memory_order_relaxed);
    for (;;) {
        if (cur == 0u || cur == UINT64_MAX) {
            ba_bsg_set_message((int32_t)EOVERFLOW, "lease id space exhausted");
            return 0u;
        }
        uint64_t next = cur + 1u;
        if (atomic_compare_exchange_weak_explicit(
                &g_ba_bsg_next_lease, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            return cur;
        }
    }
}

typedef struct ba_bsg_region {
#ifdef _WIN32
    HANDLE section;
    void *writable;
    uint64_t len;
    int committed;
#else
    int fd;
    int writer_fd;
    void *writable;
    uint64_t len;
    int committed;
#endif
} ba_bsg_region;

static ba_bsg_region *ba_bsg_region_cast(uint64_t handle) {
    return (ba_bsg_region *)(uintptr_t)handle;
}

#ifdef __linux__
static const int BA_BSG_LINUX_SEALS =
    F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
#endif

uint64_t ba_bsg_region_begin(uint64_t len) {
    ba_bsg_clear_error_internal();
    if (len == 0u || len > (uint64_t)INT64_MAX ||
        (uint64_t)(size_t)len != len) {
        ba_bsg_set_message(EINVAL, "region length");
        return 0u;
    }
    ba_bsg_region *r = (ba_bsg_region *)calloc(1, sizeof(ba_bsg_region));
    if (!r) {
        ba_bsg_set_message(ENOMEM, "region allocation");
        return 0u;
    }
#ifdef _WIN32
    r->len = len;
    {
        HANDLE h = CreateFileMappingW(
            INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
            (DWORD)(len >> 32), (DWORD)(len & 0xffffffffu), NULL);
        if (!h) {
            ba_bsg_set_win_error("CreateFileMappingW");
            free(r);
            return 0u;
        }
        r->section = h;
    }
#elif defined(__linux__)
    r->len = len;
    r->writer_fd = -1;
    {
        int fd = memfd_create("bsg1-region", MFD_ALLOW_SEALING | MFD_CLOEXEC);
        if (fd < 0) {
            ba_bsg_set_os_error(errno, "memfd_create");
            free(r);
            return 0u;
        }
        if (ftruncate(fd, (off_t)len) != 0) {
            int e = errno;
            close(fd);
            ba_bsg_set_os_error(e, "ftruncate");
            free(r);
            return 0u;
        }
        r->fd = fd;
    }
#else
    r->len = len;
    r->writer_fd = -1;
    r->fd = -1;
    {
        const char *tmp = getenv("TMPDIR");
        if (!tmp || tmp[0] == '\0') {
            tmp = "/tmp";
        }
        const char *suffix = "/bsg1-region-XXXXXX";
        size_t tmp_len = strlen(tmp);
        size_t suffix_len = strlen(suffix);
        if (tmp_len > SIZE_MAX - suffix_len - 1u) {
            ba_bsg_set_message(ENOMEM, "temporary path length");
            free(r);
            return 0u;
        }
        char *path = (char *)malloc(tmp_len + suffix_len + 1u);
        if (!path) {
            ba_bsg_set_message(ENOMEM, "temporary path allocation");
            free(r);
            return 0u;
        }
        memcpy(path, tmp, tmp_len);
        memcpy(path + tmp_len, suffix, suffix_len + 1u);
        int writer = mkstemp(path);
        if (writer < 0) {
            int e = errno;
            free(path);
            ba_bsg_set_os_error(e, "mkstemp");
            free(r);
            return 0u;
        }
        (void)fcntl(writer, F_SETFD, FD_CLOEXEC);
        int reader = open(path, O_RDONLY | O_CLOEXEC);
        if (reader < 0) {
            int e = errno;
            (void)unlink(path);
            free(path);
            close(writer);
            ba_bsg_set_os_error(e, "open reader");
            free(r);
            return 0u;
        }
        if (unlink(path) != 0) {
            int e = errno;
            free(path);
            close(reader);
            close(writer);
            ba_bsg_set_os_error(e, "unlink private region");
            free(r);
            return 0u;
        }
        free(path);
        struct stat sw;
        struct stat sr;
        if (fstat(writer, &sw) != 0 || fstat(reader, &sr) != 0) {
            int e = errno;
            close(reader);
            close(writer);
            ba_bsg_set_os_error(e, "fstat private region");
            free(r);
            return 0u;
        }
        if (!S_ISREG(sw.st_mode) || !S_ISREG(sr.st_mode) ||
            sw.st_dev != sr.st_dev || sw.st_ino != sr.st_ino ||
            sr.st_nlink != 0 || sw.st_nlink != 0) {
            close(reader);
            close(writer);
            ba_bsg_set_message(EINVAL, "private backing identity");
            free(r);
            return 0u;
        }
        if (ftruncate(writer, (off_t)len) != 0) {
            int e = errno;
            close(reader);
            close(writer);
            ba_bsg_set_os_error(e, "ftruncate");
            free(r);
            return 0u;
        }
        r->fd = reader;
        r->writer_fd = writer;
    }
#endif
    return (uint64_t)(uintptr_t)r;
}

uint64_t ba_bsg_region_writable_ptr(uint64_t handle) {
    ba_bsg_clear_error_internal();
    ba_bsg_region *r = ba_bsg_region_cast(handle);
    if (!r) {
        ba_bsg_set_message(EINVAL, "invalid region handle");
        return 0u;
    }
    if (r->committed) {
        ba_bsg_set_message(EINVAL, "region already committed");
        return 0u;
    }
    if (r->writable) {
        return (uint64_t)(uintptr_t)r->writable;
    }
#ifdef _WIN32
    {
        void *p = MapViewOfFile(r->section, FILE_MAP_WRITE, 0, 0,
                                (SIZE_T)r->len);
        if (!p) {
            ba_bsg_set_win_error("MapViewOfFile writable");
            return 0u;
        }
        r->writable = p;
        return (uint64_t)(uintptr_t)p;
    }
#else
    {
        int mfd = r->writer_fd >= 0 ? r->writer_fd : r->fd;
        void *p = mmap(NULL, (size_t)r->len, PROT_READ | PROT_WRITE,
                       MAP_SHARED, mfd, 0);
        if (p == MAP_FAILED) {
            ba_bsg_set_os_error(errno, "mmap writable");
            return 0u;
        }
        r->writable = p;
        return (uint64_t)(uintptr_t)p;
    }
#endif
}

int32_t ba_bsg_region_commit(uint64_t handle) {
    ba_bsg_clear_error_internal();
    ba_bsg_region *r = ba_bsg_region_cast(handle);
    if (!r) {
        ba_bsg_set_message(EINVAL, "invalid region handle");
        return -1;
    }
    if (r->committed) {
        ba_bsg_set_message(EINVAL, "region already committed");
        return -1;
    }
#ifdef _WIN32
    if (r->writable) {
        UnmapViewOfFile(r->writable);
        r->writable = NULL;
    }
    {
        HANDLE ro = NULL;
        if (!DuplicateHandle(GetCurrentProcess(), r->section,
                             GetCurrentProcess(), &ro, FILE_MAP_READ,
                             FALSE, 0)) {
            ba_bsg_set_win_error("DuplicateHandle region");
            return -1;
        }
        CloseHandle(r->section);
        r->section = ro;
    }
    r->committed = 1;
    return 0;
#else
    if (r->writable) {
        if (munmap(r->writable, (size_t)r->len) != 0) {
            ba_bsg_set_os_error(errno, "munmap writable");
            return -1;
        }
        r->writable = NULL;
    }
#ifdef __linux__
    if (fcntl(r->fd, F_ADD_SEALS, BA_BSG_LINUX_SEALS) != 0) {
        ba_bsg_set_os_error(errno, "F_ADD_SEALS");
        return -1;
    }
#else
    if (r->writer_fd >= 0) {
        close(r->writer_fd);
        r->writer_fd = -1;
    }
    {
        int flags = fcntl(r->fd, F_GETFL);
        if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY) {
            ba_bsg_set_message(EINVAL, "writable backing");
            return -1;
        }
    }
#endif
    r->committed = 1;
    return 0;
#endif
}

uint64_t ba_bsg_region_from_fd(int64_t fd_in) {
    ba_bsg_clear_error_internal();
    if (fd_in < 0 || fd_in > INT32_MAX) {
        ba_bsg_set_message(EINVAL, "invalid region descriptor");
        return 0u;
    }
#ifdef _WIN32
    (void)fd_in;
    ba_bsg_set_message(ENOTSUP, "descriptor import unavailable on Windows");
    return 0u;
#else
    int fd = (int)fd_in;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        ba_bsg_set_os_error(e, "fstat region");
        return 0u;
    }
    if (!S_ISREG(st.st_mode) || st.st_nlink != 0) {
        close(fd);
        ba_bsg_set_message(EINVAL, "not a private file");
        return 0u;
    }
#ifdef __linux__
    {
        int seals = fcntl(fd, F_GET_SEALS);
        if (seals < 0 || (seals & BA_BSG_LINUX_SEALS) != BA_BSG_LINUX_SEALS) {
            close(fd);
            ba_bsg_set_message(EINVAL, "missing memfd seals");
            return 0u;
        }
    }
#else
    {
        int flags = fcntl(fd, F_GETFL);
        if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY) {
            close(fd);
            ba_bsg_set_message(EINVAL, "writable backing");
            return 0u;
        }
    }
#endif
    ba_bsg_region *r = (ba_bsg_region *)calloc(1, sizeof(ba_bsg_region));
    if (!r) {
        close(fd);
        ba_bsg_set_message(ENOMEM, "region allocation");
        return 0u;
    }
    r->fd = fd;
    r->writer_fd = -1;
    r->len = (uint64_t)st.st_size;
    r->committed = 1;
    return (uint64_t)(uintptr_t)r;
#endif
}

uint64_t ba_bsg_region_from_handle(uint64_t raw_handle) {
    ba_bsg_clear_error_internal();
#ifdef _WIN32
    if (raw_handle == 0u) {
        ba_bsg_set_message(EINVAL, "invalid section handle");
        return 0u;
    }
    ba_bsg_region *r = (ba_bsg_region *)calloc(1, sizeof(ba_bsg_region));
    if (!r) {
        CloseHandle((HANDLE)(uintptr_t)raw_handle);
        ba_bsg_set_message(ENOMEM, "region allocation");
        return 0u;
    }
    r->section = (HANDLE)(uintptr_t)raw_handle;
    r->len = (uint64_t)INT64_MAX;
    r->committed = 1;
    return (uint64_t)(uintptr_t)r;
#else
    (void)raw_handle;
    ba_bsg_set_message(ENOTSUP, "handle import requires Windows");
    return 0u;
#endif
}

uint64_t ba_bsg_region_map_ro(uint64_t handle, uint64_t len) {
    ba_bsg_clear_error_internal();
    ba_bsg_region *r = ba_bsg_region_cast(handle);
    if (!r) {
        ba_bsg_set_message(EINVAL, "invalid region handle");
        return 0u;
    }
    if (!r->committed) {
        ba_bsg_set_message(EINVAL, "unsealed region");
        return 0u;
    }
    if (len == 0u || len > (uint64_t)INT64_MAX ||
        (uint64_t)(size_t)len != len) {
        ba_bsg_set_message(EINVAL, "mapping length");
        return 0u;
    }
#ifdef _WIN32
    if (len > r->len) {
        ba_bsg_set_message(EINVAL, "mapping length");
        return 0u;
    }
    {
        void *p = MapViewOfFile(r->section, FILE_MAP_READ, 0, 0,
                                (SIZE_T)len);
        if (!p) {
            ba_bsg_set_win_error("MapViewOfFile read");
            return 0u;
        }
        return (uint64_t)(uintptr_t)p;
    }
#else
    if (len != r->len) {
        ba_bsg_set_message(EINVAL, "mapping length");
        return 0u;
    }
    {
        void *p = mmap(NULL, (size_t)len, PROT_READ, MAP_SHARED, r->fd, 0);
        if (p == MAP_FAILED) {
            ba_bsg_set_os_error(errno, "mmap read");
            return 0u;
        }
        return (uint64_t)(uintptr_t)p;
    }
#endif
}

int32_t ba_bsg_unmap_ro(uint64_t ptr, uint64_t len) {
    ba_bsg_clear_error_internal();
    if (ptr == 0u) {
        ba_bsg_set_message(EINVAL, "invalid mapping pointer");
        return -1;
    }
#ifdef _WIN32
    (void)len;
    if (!UnmapViewOfFile((LPCVOID)(uintptr_t)ptr)) {
        ba_bsg_set_win_error("UnmapViewOfFile");
        return -1;
    }
    return 0;
#else
    if (len == 0u || len > (uint64_t)INT64_MAX ||
        (uint64_t)(size_t)len != len) {
        ba_bsg_set_message(EINVAL, "mapping length");
        return -1;
    }
    if (munmap((void *)(uintptr_t)ptr, (size_t)len) != 0) {
        ba_bsg_set_os_error(errno, "munmap");
        return -1;
    }
    return 0;
#endif
}

int32_t ba_bsg_close_region(uint64_t handle) {
    ba_bsg_clear_error_internal();
    ba_bsg_region *r = ba_bsg_region_cast(handle);
    if (!r) {
        ba_bsg_set_message(EINVAL, "invalid region handle");
        return -1;
    }
#ifdef _WIN32
    if (r->writable) {
        UnmapViewOfFile(r->writable);
        r->writable = NULL;
    }
    if (r->section) {
        CloseHandle(r->section);
        r->section = NULL;
    }
#else
    if (r->writable) {
        (void)munmap(r->writable, (size_t)r->len);
        r->writable = NULL;
    }
    if (r->writer_fd >= 0) {
        close(r->writer_fd);
        r->writer_fd = -1;
    }
    if (r->fd >= 0) {
        close(r->fd);
        r->fd = -1;
    }
#endif
    free(r);
    return 0;
}

int64_t ba_bsg_dup_fd(uint64_t handle) {
    ba_bsg_clear_error_internal();
    ba_bsg_region *r = ba_bsg_region_cast(handle);
    if (!r) {
        ba_bsg_set_message(EINVAL, "invalid region handle");
        return -1;
    }
#ifdef _WIN32
    {
        HANDLE out = NULL;
        if (!DuplicateHandle(GetCurrentProcess(), r->section,
                             GetCurrentProcess(), &out, FILE_MAP_READ,
                             FALSE, 0)) {
            ba_bsg_set_win_error("DuplicateHandle dup");
            return -1;
        }
        return (int64_t)(uintptr_t)out;
    }
#else
    {
        int out = fcntl(r->fd, F_DUPFD_CLOEXEC, 0);
        if (out < 0) {
            ba_bsg_set_os_error(errno, "dup region");
            return -1;
        }
        return (int64_t)out;
    }
#endif
}

uint64_t ba_bsg_win_dup_to_proc(uint64_t handle, uint64_t process_handle) {
    ba_bsg_clear_error_internal();
#ifdef _WIN32
    ba_bsg_region *r = ba_bsg_region_cast(handle);
    if (!r || process_handle == 0u) {
        ba_bsg_set_message(EINVAL, "invalid region or process handle");
        return 0u;
    }
    {
        HANDLE out = NULL;
        if (!DuplicateHandle(GetCurrentProcess(), r->section,
                             (HANDLE)(uintptr_t)process_handle, &out,
                             FILE_MAP_READ, FALSE, 0)) {
            ba_bsg_set_win_error("DuplicateHandle to process");
            return 0u;
        }
        return (uint64_t)(uintptr_t)out;
    }
#else
    (void)handle;
    (void)process_handle;
    ba_bsg_set_message(ENOTSUP, "handle duplication requires Windows");
    return 0u;
#endif
}

int32_t ba_bsg_copy_from_ptr(uint64_t dst, uint64_t dst_len, uint64_t at,
                             const uint8_t *src, size_t src_len) {
    ba_bsg_clear_error_internal();
    if (dst == 0u) {
        ba_bsg_set_message(EINVAL, "invalid destination pointer");
        return -1;
    }
    uint64_t n = (uint64_t)src_len;
    if (src_len > 0u && !src) {
        ba_bsg_set_message(EINVAL, "invalid source pointer");
        return -1;
    }
    if (at > dst_len || n > dst_len - at) {
        ba_bsg_set_message(EINVAL, "copy range");
        return -1;
    }
    if (n > 0u) {
        memcpy((uint8_t *)(uintptr_t)dst + (size_t)at, src, src_len);
    }
    return 0;
}

int32_t ba_bsg_read_bytes(uint64_t src, uint64_t src_len, uint64_t at,
                         uint8_t *dst, size_t dst_len, uint64_t n) {
    ba_bsg_clear_error_internal();
    if (src == 0u) {
        ba_bsg_set_message(EINVAL, "invalid source pointer");
        return -1;
    }
    if (dst_len > 0u && !dst) {
        ba_bsg_set_message(EINVAL, "invalid destination pointer");
        return -1;
    }
    if (at > src_len || n > src_len - at) {
        ba_bsg_set_message(EINVAL, "read range");
        return -1;
    }
    if (n > (uint64_t)dst_len) {
        ba_bsg_set_message(EINVAL, "destination too small");
        return -1;
    }
    if (n > 0u) {
        memcpy(dst, (const uint8_t *)(uintptr_t)src + (size_t)at, (size_t)n);
    }
    return 0;
}
