/* POSIX (Linux x86-64 / macOS arm64) syscall adapter for pure-Blood ba-daemon.
 * Portable data structures and sync wrappers live in os_rt.c. */

#ifndef _WIN32

#include "os_rt_internal.h"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <crt_externs.h>
#include <spawn.h>
#elif defined(__linux__)
#include <sys/prctl.h>
#include <sys/syscall.h>
extern char **environ;
#else
extern char **environ;
#endif

#define BA_OS_ATFORK_SLOTS 32

static char **os_get_environ(void) {
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}


uint64_t ba_os_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#if !defined(__APPLE__)
static uint64_t os_realtime_ns_local(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        return 0;
    }
    if (ts.tv_sec < 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

uint64_t os_platform_random_u64(void) {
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
    v = ba_os_monotonic_ns() ^ os_realtime_ns_local() ^ ((uint64_t)getpid() << 32) ^ c;
    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 27;
    v *= 0x94d049bb133111ebULL;
    v ^= v >> 31;
    return v;
#endif
}

typedef struct ba_thread_start {
    uint32_t kind;
    uint64_t arg;
    ba_thread_entry_fn fn;
} ba_thread_start_t;

typedef struct ba_thread_handle {
    pthread_t tid;
} ba_thread_handle_t;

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
    uint64_t addr = ba_os_get_thread_entry();
    if (addr == 0) {
        ba_os_set_errno(EINVAL);
        return 0;
    }
    uintptr_t raw_addr = (uintptr_t)addr;
    ba_thread_entry_fn fn = NULL;
    _Static_assert(sizeof(fn) == sizeof(raw_addr), "function pointer size mismatch");
    memcpy(&fn, &raw_addr, sizeof(fn));

    ba_thread_start_t *st = (ba_thread_start_t *)malloc(sizeof(ba_thread_start_t));
    if (!st) {
        ba_os_set_errno(ENOMEM);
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
            ba_os_set_errno(ENOMEM);
            return 0;
        }
    }

    pthread_attr_t attr;
    int rc = pthread_attr_init(&attr);
    if (rc != 0) {
        free(handle);
        free(st);
        ba_os_set_errno(rc);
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
        ba_os_set_errno(rc);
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
        ba_os_set_errno(EINVAL);
        return -1;
    }
    ba_thread_handle_t *h = (ba_thread_handle_t *)(uintptr_t)handle;
    int rc = pthread_join(h->tid, NULL);
    free(h);
    if (rc != 0) {
        ba_os_set_errno(rc);
        return -1;
    }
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
        ba_os_set_errno(errno);
        return -1;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = os_handle_stop;
    sa.sa_flags = 0; /* Omit SA_RESTART so poll() wakes promptly. */
    if (sigemptyset(&sa.sa_mask) < 0) {
        ba_os_set_errno(errno);
        return -1;
    }

    const int sigs[3] = { SIGINT, SIGTERM, SIGHUP };
    for (size_t i = 0; i < 3; i++) {
        if (sigaction(sigs[i], &sa, NULL) < 0) {
            ba_os_set_errno(errno);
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
        ba_os_set_errno(EBADF);
        return -1;
    }
    int flags = fcntl((int)fd, F_GETFD);
    if (flags < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    int next = on ? (flags | FD_CLOEXEC) : (flags & ~FD_CLOEXEC);
    if (next != flags && fcntl((int)fd, F_SETFD, next) < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    return 0;
}

int32_t ba_os_dup_cloexec(int32_t fd) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    int nfd = fcntl((int)fd, F_DUPFD_CLOEXEC, 0);
    if (nfd < 0) {
        ba_os_set_errno(errno);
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
        ba_os_set_errno(EBADF);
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
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (shutdown((int)fd, sh) < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    return 0;
}

int32_t ba_os_set_blocking(int32_t fd, int32_t blocking) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    int flags = fcntl((int)fd, F_GETFL);
    if (flags < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    int next = blocking ? (flags & ~O_NONBLOCK) : (flags | O_NONBLOCK);
    if (next != flags && fcntl((int)fd, F_SETFL, next) < 0) {
        ba_os_set_errno(errno);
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
        ba_os_set_errno(ENOTDIR);
        return -1;
    }
    ba_os_set_errno(errno);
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

int32_t ba_os_mkdir_parent_0700(const uint8_t *path, size_t path_len) {
    char *copy = ba_os_dup_cstr(path, path_len, 0);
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
    char *copy = ba_os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    int rc = unlink(copy);
    int saved = errno;
    free(copy);
    if (rc == 0 || saved == ENOENT) {
        return 0;
    }
    ba_os_set_errno(saved);
    return -1;
}

int32_t ba_os_stat_id(const uint8_t *path, size_t path_len, uint8_t *out16, size_t out16_len) {
    if (!out16 || out16_len < 16) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    char *copy = ba_os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    struct stat st;
    int rc = lstat(copy, &st);
    int saved = errno;
    free(copy);
    if (rc != 0) {
        ba_os_set_errno(saved);
        return -1;
    }
    os_put_u64_le(out16, (uint64_t)st.st_dev);
    os_put_u64_le(out16 + 8, (uint64_t)st.st_ino);
    return 0;
}

int32_t ba_os_fstat_id(int32_t fd, uint8_t *out16, size_t out16_len) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (!out16 || out16_len < 16) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    struct stat st;
    if (fstat((int)fd, &st) != 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    os_put_u64_le(out16, (uint64_t)st.st_dev);
    os_put_u64_le(out16 + 8, (uint64_t)st.st_ino);
    return 0;
}

int32_t ba_os_is_regular_file(const uint8_t *path, size_t path_len) {
    char *copy = ba_os_dup_cstr(path, path_len, 0);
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
        ba_os_set_errno(saved);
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
        ba_os_set_errno(ENOMEM);
        return -1;
    }
    size_t len = 0;
    for (;;) {
        if (len == cap) {
            if (cap > SIZE_MAX / 2) {
                free(buf);
                ba_os_set_errno(ENOMEM);
                return -1;
            }
            size_t next_cap = cap * 2;
            uint8_t *grown = (uint8_t *)realloc(buf, next_cap);
            if (!grown) {
                free(buf);
                ba_os_set_errno(ENOMEM);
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
            ba_os_set_errno(errno);
            free(buf);
            return -1;
        }
    }
    return ba_os_tls_adopt(buf, len, 0, 0, 0);
}

static int os_pwrite_all(int fd, uint64_t off, const uint8_t *data, size_t len) {
    if (off > (uint64_t)INT64_MAX || (uint64_t)len > (uint64_t)INT64_MAX - off) {
        ba_os_set_errno(EOVERFLOW);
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
            ba_os_set_errno(w == 0 ? EIO : errno);
            return -1;
        }
    }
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
    char *copy = ba_os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    int op = LOCK_EX | (nonblock ? LOCK_NB : 0);
    for (;;) {
        int fd = open(copy, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) {
            if (errno == EINTR) {
                if (ba_os_signal_received() != 0) {
                    ba_os_set_errno(EINTR);
                    free(copy);
                    return -1;
                }
                continue;
            }
            ba_os_set_errno(errno);
            free(copy);
            return -1;
        }
        if (os_flock_retry(fd, op) != 0) {
            int saved = errno;
            (void)close(fd);
            free(copy);
            if (saved == EWOULDBLOCK || saved == EAGAIN) {
                ba_os_set_errno(saved);
                return -2;
            }
            ba_os_set_errno(saved);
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
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (data_len > 0 && !data) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    while (ftruncate((int)fd, 0) != 0) {
        if (errno != EINTR) {
            ba_os_set_errno(errno);
            return -1;
        }
    }
    if (data_len > 0 && os_pwrite_all((int)fd, 0, data, data_len) != 0) {
        return -1;
    }
    if (fsync((int)fd) != 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    return 0;
}

int32_t ba_os_flock_probe(const uint8_t *path, size_t path_len) {
    char *copy = ba_os_dup_cstr(path, path_len, 0);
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
            ba_os_set_errno(errno);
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
            ba_os_set_errno(errno);
            (void)close(fd);
            free(copy);
            return -1;
        }

        if (held) {
            if (os_read_fd_all_tls(fd) != 0) {
                (void)ba_os_tls_set(NULL, 0, 0, 0, 0);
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
        ba_os_set_errno(EINVAL);
        return -1;
    }
    struct sockaddr_un addr;
    if (path_len >= sizeof(addr.sun_path)) {
        ba_os_set_errno(ENAMETOOLONG);
        return -1;
    }
    if (ba_os_mkdir_parent_0700(path, path_len) < 0) {
        return -1;
    }

    char *copy = ba_os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return -1;
    }
    struct stat st;
    if (lstat(copy, &st) == 0 && S_ISDIR(st.st_mode)) {
        free(copy);
        ba_os_set_errno(EISDIR);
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
        ba_os_set_errno(errno);
        return -1;
    }
#if !defined(__linux__)
    if (ba_os_set_cloexec((int32_t)fd, 1) < 0) {
        int saved = ba_os_last_errno();
        (void)close(fd);
        ba_os_set_errno(saved);
        return -1;
    }
#endif

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = '\0';

    socklen_t addr_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_len + 1);
    if (bind(fd, (struct sockaddr *)&addr, addr_len) < 0) {
        ba_os_set_errno(errno);
        (void)close(fd);
        return -1;
    }
    if (chmod(addr.sun_path, 0600) < 0) {
        ba_os_set_errno(errno);
        (void)close(fd);
        (void)unlink(addr.sun_path);
        return -1;
    }

    int bl = backlog > 0 ? (int)backlog : 128;
    if (listen(fd, bl) < 0) {
        ba_os_set_errno(errno);
        (void)close(fd);
        (void)unlink(addr.sun_path);
        return -1;
    }
    if (ba_os_set_blocking((int32_t)fd, 0) < 0) {
        int saved = ba_os_last_errno();
        (void)close(fd);
        (void)unlink(addr.sun_path);
        ba_os_set_errno(saved);
        return -1;
    }
    return (int32_t)fd;
}

int32_t ba_os_accept_unix(int32_t listen_fd) {
    if (listen_fd < 0) {
        ba_os_set_errno(EBADF);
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
        ba_os_set_errno(errno);
        return -1;
    }
#if !defined(__linux__)
    if (ba_os_set_cloexec((int32_t)cfd, 1) < 0) {
        int saved = ba_os_last_errno();
        (void)close(cfd);
        ba_os_set_errno(saved);
        return -1;
    }
    os_set_nosigpipe(cfd);
    if (ba_os_set_blocking((int32_t)cfd, 0) < 0) {
        int saved = ba_os_last_errno();
        (void)close(cfd);
        ba_os_set_errno(saved);
        return -1;
    }
#else
    os_set_nosigpipe(cfd);
#endif
    return (int32_t)cfd;
}

int32_t ba_os_socketpair(int32_t *out2, size_t out2_len) {
    if (!out2 || out2_len < 2) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    int sv[2] = { -1, -1 };
#if defined(__linux__)
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
#else
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    if (ba_os_set_cloexec((int32_t)sv[0], 1) < 0 || ba_os_set_cloexec((int32_t)sv[1], 1) < 0) {
        int saved = ba_os_last_errno();
        (void)close(sv[0]);
        (void)close(sv[1]);
        ba_os_set_errno(saved);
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
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (buf_cap == 0) {
        return 0;
    }
    if (!buf) {
        ba_os_set_errno(EINVAL);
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
    ba_os_set_errno(errno);
    return -1;
}

int64_t ba_os_send_nb(int32_t fd, const uint8_t *buf, size_t buf_len, uint64_t off) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (off >= (uint64_t)buf_len) {
        return 0;
    }
    if (!buf) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    os_set_nosigpipe((int)fd);
    ssize_t w = os_write_nb_fd((int)fd, buf + (size_t)off, os_clamp_io(buf_len - (size_t)off));
    if (w > 0) {
        return (int64_t)w;
    }
    if (w == 0) {
        ba_os_set_errno(EPIPE);
        return -1;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
        return -2;
    }
    ba_os_set_errno(errno);
    return -1;
}

int64_t ba_os_read_exact(int32_t fd, uint8_t *buf, size_t buf_cap, uint64_t n, int32_t timeout_ms) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (n == 0) {
        return 0;
    }
    if (!buf || n > (uint64_t)buf_cap || n > (uint64_t)INT64_MAX) {
        ba_os_set_errno(EINVAL);
        return -1;
    }

    uint64_t deadline_ms = 0;
    if (timeout_ms > 0) {
        uint64_t now = os_now_ms();
        deadline_ms = ((uint64_t)timeout_ms > UINT64_MAX - now) ? UINT64_MAX : now + (uint64_t)timeout_ms;
    }

    uint64_t got = 0;
    while (got < n) {
        int wait_ms = os_remaining_ms(timeout_ms, deadline_ms);
        if (timeout_ms > 0 && wait_ms == 0) {
            ba_os_set_errno(ETIMEDOUT);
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
                    ba_os_set_errno(EINTR);
                    return -1;
                }
                continue;
            }
            ba_os_set_errno(errno);
            return -1;
        }
        if (prc == 0) {
            ba_os_set_errno(ETIMEDOUT);
            return -1;
        }
        if ((pfd.revents & POLLNVAL) != 0) {
            ba_os_set_errno(EBADF);
            return -1;
        }

        size_t want = os_clamp_io((size_t)(n - got));
        ssize_t r = os_read_nb_fd((int)fd, buf + got, want);
        if (r > 0) {
            got += (uint64_t)r;
            if (timeout_ms > 0) {
                uint64_t now = os_now_ms();
                deadline_ms = ((uint64_t)timeout_ms > UINT64_MAX - now) ? UINT64_MAX : now + (uint64_t)timeout_ms;
            }
        } else if (r == 0) {
            return got == 0 ? 0 : -2;
        } else {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    ba_os_set_errno(EINTR);
                    return -1;
                }
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (timeout_ms == 0) {
                    ba_os_set_errno(EAGAIN);
                    return -1;
                }
                continue;
            }
            ba_os_set_errno(errno);
            return -1;
        }
    }
    return (int64_t)n;
}

int64_t ba_os_write_all(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t timeout_ms) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (buf_len == 0) {
        return 0;
    }
    if (!buf || buf_len > (size_t)INT64_MAX) {
        ba_os_set_errno(EINVAL);
        return -1;
    }

    os_set_nosigpipe((int)fd);

    uint64_t deadline_ms = 0;
    if (timeout_ms > 0) {
        uint64_t now = os_now_ms();
        deadline_ms = ((uint64_t)timeout_ms > UINT64_MAX - now) ? UINT64_MAX : now + (uint64_t)timeout_ms;
    }

    size_t sent = 0;
    while (sent < buf_len) {
        int wait_ms = os_remaining_ms(timeout_ms, deadline_ms);
        if (timeout_ms > 0 && wait_ms == 0) {
            ba_os_set_errno(ETIMEDOUT);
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
                    ba_os_set_errno(EINTR);
                    return -1;
                }
                continue;
            }
            ba_os_set_errno(errno);
            return -1;
        }
        if (prc == 0) {
            ba_os_set_errno(ETIMEDOUT);
            return -1;
        }
        if ((pfd.revents & POLLNVAL) != 0) {
            ba_os_set_errno(EBADF);
            return -1;
        }
        if ((pfd.revents & POLLERR) != 0) {
            ba_os_set_errno(EPIPE);
            return -1;
        }

        size_t want = os_clamp_io(buf_len - sent);
        ssize_t w = os_write_nb_fd((int)fd, buf + sent, want);
        if (w > 0) {
            sent += (size_t)w;
            if (timeout_ms > 0) {
                uint64_t now = os_now_ms();
                deadline_ms = ((uint64_t)timeout_ms > UINT64_MAX - now) ? UINT64_MAX : now + (uint64_t)timeout_ms;
            }
        } else if (w == 0) {
            ba_os_set_errno(EPIPE);
            return -1;
        } else {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    ba_os_set_errno(EINTR);
                    return -1;
                }
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (timeout_ms == 0) {
                    ba_os_set_errno(EAGAIN);
                    return -1;
                }
                continue;
            }
            ba_os_set_errno(errno);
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
        ba_os_set_errno(EBADF);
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
        ba_os_set_errno(errno);
        return -1;
    }
    if (rc == 0) {
        return 0;
    }
    if ((pfd.revents & POLLNVAL) != 0) {
        ba_os_set_errno(EBADF);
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
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (count > 0 && (!fds || !events || !revents)) {
        ba_os_set_errno(EINVAL);
        return -1;
    }

    struct pollfd stack_pfds[BA_OS_STACK_PFDS];
    struct pollfd *pfds = stack_pfds;
    if (count > BA_OS_STACK_PFDS) {
        if (count > SIZE_MAX / sizeof(struct pollfd)) {
            ba_os_set_errno(ENOMEM);
            return -1;
        }
        pfds = (struct pollfd *)malloc(count * sizeof(struct pollfd));
        if (!pfds) {
            ba_os_set_errno(ENOMEM);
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
        ba_os_set_errno(saved);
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
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (!data || data_len == 0) {
        ba_os_set_errno(EINVAL);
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
        ba_os_set_errno(errno);
        return -1;
    }
}

int64_t ba_os_recv_fd(int32_t sock_fd, uint8_t *buf, size_t buf_len, int32_t *out_fd, size_t out_fd_len) {
    if (sock_fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (!buf || buf_len == 0 || !out_fd || out_fd_len < 1) {
        ba_os_set_errno(EINVAL);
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
        ba_os_set_errno(errno);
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
        ba_os_set_errno(ENAMETOOLONG);
        return -1;
    }
    char *tmpl = (char *)malloc(dlen + slen + 1);
    if (!tmpl) {
        ba_os_set_errno(ENOMEM);
        return -1;
    }
    memcpy(tmpl, dir, dlen);
    memcpy(tmpl + dlen, suffix, slen + 1);
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        ba_os_set_errno(errno);
        free(tmpl);
        return -1;
    }
    if (ba_os_set_cloexec((int32_t)fd, 1) < 0) {
        int saved = ba_os_last_errno();
        (void)unlink(tmpl);
        (void)close(fd);
        free(tmpl);
        ba_os_set_errno(saved);
        return -1;
    }
    *out_tmpl = tmpl;
    return fd;
}
#endif

int32_t ba_os_shm_create(uint64_t size) {
    if (size > (uint64_t)INT64_MAX) {
        ba_os_set_errno(EOVERFLOW);
        return -1;
    }
    int fd = -1;
#if defined(__linux__)
    fd = memfd_create("ba_shm", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    if (fd < 0) {
        ba_os_set_errno(errno);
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
            ba_os_set_errno(errno);
            (void)close(fd);
            return -1;
        }
    }
#if defined(__linux__)
    if (fcntl(fd, F_ADD_SEALS, F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW) != 0) {
        ba_os_set_errno(errno);
        (void)close(fd);
        return -1;
    }
#endif
    return (int32_t)fd;
}

int32_t ba_os_shm_create_pair(uint64_t size, int32_t *out2, size_t out2_len) {
    if (!out2 || out2_len < 2) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (size > (uint64_t)INT64_MAX) {
        ba_os_set_errno(EOVERFLOW);
        return -1;
    }
#if defined(__linux__)
    int wfd = memfd_create("ba_pool", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    if (wfd < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    while (ftruncate(wfd, (off_t)size) != 0) {
        if (errno != EINTR) {
            ba_os_set_errno(errno);
            (void)close(wfd);
            return -1;
        }
    }
    if (fcntl(wfd, F_ADD_SEALS, F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW) != 0) {
        ba_os_set_errno(errno);
        (void)close(wfd);
        return -1;
    }
    char proc_path[64];
    (void)snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", wfd);
    int rfd = open(proc_path, O_RDONLY | O_CLOEXEC);
    if (rfd < 0) {
        ba_os_set_errno(errno);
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
        ba_os_set_errno(open_err);
        return -1;
    }
    struct stat ws;
    struct stat rs;
    if (fstat(wfd, &ws) != 0 || fstat(rfd, &rs) != 0 ||
        ws.st_dev != rs.st_dev || ws.st_ino != rs.st_ino || rs.st_nlink != 0) {
        (void)close(wfd);
        (void)close(rfd);
        ba_os_set_errno(EINVAL);
        return -1;
    }
    while (ftruncate(wfd, (off_t)size) != 0) {
        if (errno != EINTR) {
            ba_os_set_errno(errno);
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
        ba_os_set_errno(EINVAL);
        return -1;
    }
#if defined(__linux__)
    int fd = memfd_create("bsg1-region", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    if (fd < 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    while (ftruncate(fd, (off_t)data_len) != 0) {
        if (errno != EINTR) {
            ba_os_set_errno(errno);
            (void)close(fd);
            return -1;
        }
    }
    if (os_pwrite_all(fd, 0, data, data_len) != 0) {
        int saved = ba_os_last_errno();
        (void)close(fd);
        ba_os_set_errno(saved);
        return -1;
    }
    int seals = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
    if (fcntl(fd, F_ADD_SEALS, seals) != 0) {
        ba_os_set_errno(errno);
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
        ba_os_set_errno(ENAMETOOLONG);
        return -1;
    }
    char *tmpl = (char *)malloc(dlen + slen + 1);
    if (!tmpl) {
        ba_os_set_errno(ENOMEM);
        return -1;
    }
    memcpy(tmpl, dir, dlen);
    memcpy(tmpl + dlen, suffix, slen + 1);
    int wfd = mkstemp(tmpl);
    if (wfd < 0) {
        ba_os_set_errno(errno);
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
        ba_os_set_errno(open_err);
        return -1;
    }
    struct stat ws;
    struct stat rs;
    if (fstat(wfd, &ws) != 0 || fstat(rfd, &rs) != 0 ||
        ws.st_dev != rs.st_dev || ws.st_ino != rs.st_ino || rs.st_nlink != 0) {
        (void)close(wfd);
        (void)close(rfd);
        ba_os_set_errno(EINVAL);
        return -1;
    }
    while (ftruncate(wfd, (off_t)data_len) != 0) {
        if (errno != EINTR) {
            ba_os_set_errno(errno);
            (void)close(wfd);
            (void)close(rfd);
            return -1;
        }
    }
    if (os_pwrite_all(wfd, 0, data, data_len) != 0) {
        int saved = ba_os_last_errno();
        (void)close(wfd);
        (void)close(rfd);
        ba_os_set_errno(saved);
        return -1;
    }
    (void)close(wfd);
    return (int32_t)rfd;
#endif
}

int32_t ba_os_shm_write(int32_t fd, uint64_t off, const uint8_t *data, size_t data_len) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (data_len == 0) {
        return 0;
    }
    if (!data) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    return (int32_t)os_pwrite_all((int)fd, off, data, data_len);
}

int32_t ba_os_shm_read(int32_t fd, uint64_t off, uint8_t *buf, size_t buf_len) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (buf_len == 0) {
        return 0;
    }
    if (!buf) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (off > (uint64_t)INT64_MAX || (uint64_t)buf_len > (uint64_t)INT64_MAX - off) {
        ba_os_set_errno(EOVERFLOW);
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
            ba_os_set_errno(r == 0 ? EIO : errno);
            return -1;
        }
    }
    return 0;
}

int64_t ba_os_shm_size(int32_t fd) {
    if (fd < 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    struct stat st;
    if (fstat((int)fd, &st) != 0) {
        ba_os_set_errno(errno);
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


uint64_t ba_os_dlopen_nodelete(const uint8_t *path, size_t path_len) {
    char *copy = ba_os_dup_cstr(path, path_len, 0);
    if (!copy) {
        return 0;
    }
    (void)dlerror();
    ba_os_tls_save_dlerr(NULL);
    void *h = dlopen(copy, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!h) {
        const char *err = dlerror();
        ba_os_tls_save_dlerr(err ? err : "dlopen failed");
    }
    free(copy);
    return (uint64_t)(uintptr_t)h;
}

uint64_t ba_os_dlsym(uint64_t handle, const uint8_t *name, size_t name_len) {
    if (!handle) {
        ba_os_tls_save_dlerr("dlsym: null handle");
        ba_os_set_errno(EINVAL);
        return 0;
    }
    char *copy = ba_os_dup_cstr(name, name_len, 0);
    if (!copy) {
        return 0;
    }
    (void)dlerror();
    ba_os_tls_save_dlerr(NULL);
    void *sym = dlsym((void *)(uintptr_t)handle, copy);
    const char *err = dlerror();
    if (err) {
        ba_os_tls_save_dlerr(err);
    }
    free(copy);
    return (uint64_t)(uintptr_t)sym;
}

int32_t ba_os_dlerror(void) {
    ba_tls_buf_t *t = ba_os_tls_get(0);
    if (t && t->dlerr && t->dlerr_len > 0) {
        return ba_os_tls_set((const uint8_t *)t->dlerr, t->dlerr_len, 0, 0, 0) == 0 ? 0 : -1;
    }
    const char *err = dlerror();
    if (err && err[0] != '\0') {
        return ba_os_tls_set((const uint8_t *)err, strlen(err), 0, 0, 0) == 0 ? 0 : -1;
    }
    return 1;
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
        ba_os_set_errno(EINVAL);
        return NULL;
    }
    for (size_t u = 0; u < unset_count; u++) {
        if (unset[u][0] == '\0' || strchr(unset[u], '=') != NULL) {
            ba_os_set_errno(EINVAL);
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
        ba_os_set_errno(ENOMEM);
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
            ba_os_free_strv(envp, n);
            ba_os_set_errno(ENOMEM);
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
            ba_os_free_strv(envp, n);
            ba_os_set_errno(EINVAL);
            return NULL;
        }
        char *entry = (char *)malloc(kl + 1 + vl + 1);
        if (!entry) {
            ba_os_free_strv(envp, n);
            ba_os_set_errno(ENOMEM);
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
    char *exe_c = ba_os_dup_cstr(exe, exe_len, 0);
    if (!exe_c) {
        return -1;
    }
    size_t argc = 0;
    char **argv = ba_os_parse_bsl_cstrs(argv_bsl, argv_len, &argc);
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
            ba_os_set_errno(ENOMEM);
            return -1;
        }
        argv[0] = ba_os_dup_cstr(exe, exe_len, 0);
        if (!argv[0]) {
            free(argv);
            free(exe_c);
            return -1;
        }
        argc = 1;
    }

    size_t kv_n = 0;
    char **kv = ba_os_parse_bsl_cstrs(env_bsl, env_len, &kv_n);
    if (!kv) {
        ba_os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }
    size_t unset_n = 0;
    char **unset = ba_os_parse_bsl_cstrs(unset_bsl, unset_len, &unset_n);
    if (!unset) {
        ba_os_free_strv(kv, kv_n);
        ba_os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }
    size_t env_n = 0;
    char **envp = os_build_merged_env(kv, kv_n, unset, unset_n, &env_n);
    ba_os_free_strv(unset, unset_n);
    ba_os_free_strv(kv, kv_n);
    if (!envp) {
        ba_os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }

    int err_fd = -1;
    if (stderr_len > 0) {
        /* Fall back to inheriting stderr if creating parent dir or opening fails. */
        if (ba_os_mkdir_parent_0700(stderr_path, stderr_len) == 0) {
            char *sp = ba_os_dup_cstr(stderr_path, stderr_len, 0);
            if (sp) {
                int oflags = O_WRONLY | O_CREAT | O_CLOEXEC | O_APPEND;
                struct stat est;
                if (stat(sp, &est) == 0 && est.st_size > (off_t)(2 * 1024 * 1024)) {
                    size_t sp_len = strlen(sp);
                    char *rot = (char *)malloc(sp_len + 3u);
                    if (rot) {
                        memcpy(rot, sp, sp_len);
                        memcpy(rot + sp_len, ".1", 3u);
                        (void)rename(sp, rot);
                        free(rot);
                    }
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
        ba_os_free_strv(envp, env_n);
        ba_os_free_strv(argv, argc);
        free(exe_c);
        ba_os_set_errno(rc);
        return -1;
    }
    rc = posix_spawn_file_actions_init(&fa);
    if (rc != 0) {
        (void)posix_spawnattr_destroy(&attr);
        if (err_fd >= 0) {
            (void)close(err_fd);
        }
        ba_os_free_strv(envp, env_n);
        ba_os_free_strv(argv, argc);
        free(exe_c);
        ba_os_set_errno(rc);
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
    ba_os_free_strv(envp, env_n);
    ba_os_free_strv(argv, argc);
    free(exe_c);
    if (rc != 0) {
        ba_os_set_errno(rc);
        return -1;
    }
    return (int64_t)pid;
#else
    int epipe[2] = { -1, -1 };
    if (pipe2(epipe, O_CLOEXEC) != 0) {
        ba_os_set_errno(errno);
        if (err_fd >= 0) {
            (void)close(err_fd);
        }
        ba_os_free_strv(envp, env_n);
        ba_os_free_strv(argv, argc);
        free(exe_c);
        return -1;
    }

#if defined(__linux__)
    pid_t parent_pid = getpid();
#endif
    pid_t pid = fork();
    if (pid < 0) {
        ba_os_set_errno(errno);
        (void)close(epipe[0]);
        (void)close(epipe[1]);
        if (err_fd >= 0) {
            (void)close(err_fd);
        }
        ba_os_free_strv(envp, env_n);
        ba_os_free_strv(argv, argc);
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
    ba_os_free_strv(envp, env_n);
    ba_os_free_strv(argv, argc);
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
        ba_os_set_errno(child_err);
        return -1;
    }
    return (int64_t)pid;
#endif
}


int32_t ba_os_waitpid_nb(int64_t pid, int32_t *out_status, size_t out_len) {
    if (pid <= 0 || !out_status || out_len < 2) {
        ba_os_set_errno(EINVAL);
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
        ba_os_set_errno(errno);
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
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (kill((pid_t)pid, (int)sig) != 0) {
        ba_os_set_errno(errno);
        return -1;
    }
    return 0;
}

void ba_os_exit_now(int32_t code) {
    _exit((int)code);
}
#endif /* !_WIN32 */
