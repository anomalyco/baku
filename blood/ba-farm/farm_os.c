#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
/*
 * Small OS shim for the pure-Blood farm runtime.
 * Covers primitives missing from or non-shareable in Blood std:
 * AF_UNIX helpers, timed descriptor I/O, anchored nofollow file operations,
 * locks, sandboxed process launch, startup environment, and Windows DPAPI/Job Objects.
 * All entry points are thread-safe except env_snapshot/unsetenv (startup only).
 */

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local int g_err;

static int err_ret(int e) { g_err = e; return -1; }
static int inv_ret(void) { g_err = EINVAL; return -3; }
static int buf_ret(uint64_t *out_len, uint64_t need) {
    if (out_len) *out_len = need;
    g_err = ENOSPC;
    return -4;
}

#ifndef _WIN32
static int put_mem(uint8_t *out, size_t out_len, uint64_t *need_out, const void *src, size_t n) {
    if (!need_out) return inv_ret();
    if (!out || out_len < n) return buf_ret(need_out, (uint64_t)n);
    if (n > 0) memcpy(out, src, n);
    *need_out = (uint64_t)n;
    return 0;
}
#endif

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
                     uint32_t nlink, uint64_t size, uint64_t dev, uint64_t ino, int64_t mtime) {
    if (n < 48) { g_err = EINVAL; return -4; }
    put_u32le(out, kind);
    put_u32le(out + 4, mode);
    put_u32le(out + 8, uid);
    put_u32le(out + 12, nlink);
    put_u64le(out + 16, size);
    put_u64le(out + 24, dev);
    put_u64le(out + 32, ino);
    put_u64le(out + 40, mtime < 0 ? 0 : (uint64_t)mtime);
    return 0;
}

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
    if (!data && len > 0) return inv_ret();
    if (len == 0) {
        out->v = calloc(1, sizeof(char *));
        return out->v ? 0 : err_ret(ENOMEM);
    }
    if (len < 4) return inv_ret();
    uint32_t count = get_u32le(data);
    if (count > 65536u) return inv_ret();
    size_t off = 4, total = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (off > len || len - off < 4) return inv_ret();
        uint32_t l = get_u32le(data + off);
        off += 4;
        if (l > len - off) return inv_ret();
        if (memchr(data + off, 0, l) != NULL) return inv_ret();
        total += (size_t)l + 1;
        off += l;
    }
    if (off != len) return inv_ret();
    out->v = calloc((size_t)count + 1, sizeof(char *));
    out->storage = malloc(total ? total : 1);
    if (!out->v || !out->storage) { bsl_free(out); return err_ret(ENOMEM); }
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

static int copy_path(const uint8_t *p, size_t n, char *dst, size_t cap) {
    if (!p || n == 0) return inv_ret();
    if (n >= cap) { g_err = ENAMETOOLONG; return -3; }
    if (memchr(p, 0, n) != NULL) return inv_ret();
    memcpy(dst, p, n);
    dst[n] = 0;
    return 0;
}

static int copy_name(const uint8_t *p, size_t n, char *dst, size_t cap) {
    if (copy_path(p, n, dst, cap) != 0) return -3;
    if (strchr(dst, '/') != NULL || strcmp(dst, ".") == 0 || strcmp(dst, "..") == 0)
        return inv_ret();
#ifdef _WIN32
    if (strchr(dst, '\\') != NULL || strchr(dst, ':') != NULL) return inv_ret();
#endif
    return 0;
}

#ifndef _WIN32

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#ifndef SYS_close_range
#ifdef __NR_close_range
#define SYS_close_range __NR_close_range
#else
#define SYS_close_range 436
#endif
#endif
#elif defined(__APPLE__)
#include <sys/mount.h>
#include <crt_externs.h>
#include <mach-o/dyld.h>
#endif

#if defined(__APPLE__)
static char **os_environ(void) { return *_NSGetEnviron(); }
#else
extern char **environ;
static char **os_environ(void) { return environ; }
#endif

static int64_t mono_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000);
}

static int fd_cloexec(int fd) {
    int fl = fcntl(fd, F_GETFD);
    if (fl < 0) return -1;
    return fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
}

static int set_nonblock(int fd, int on) {
    int fl = fcntl(fd, F_GETFL);
    if (fl < 0) return -1;
    if (on) fl |= O_NONBLOCK;
    else fl &= ~O_NONBLOCK;
    return fcntl(fd, F_SETFL, fl);
}

static int poll_wait(int fd, short events, int timeout_ms, short *rev) {
    int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0;
    for (;;) {
        int wait_ms = -1;
        if (timeout_ms >= 0) {
            int64_t left = deadline - mono_ms();
            wait_ms = left > 0 ? (int)left : 0;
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
        if (r == 0) {
            if (timeout_ms >= 0) return 0;
            continue;
        }
        if (errno == EINTR) continue;
        return -1;
    }
}

static int make_pipe(int fds[2]) {
#if defined(__linux__)
    if (pipe2(fds, O_CLOEXEC) == 0) return 0;
    if (errno != ENOSYS) return -1;
#endif
    if (pipe(fds) != 0) return -1;
    if (fd_cloexec(fds[0]) != 0 || fd_cloexec(fds[1]) != 0) {
        int e = errno;
        close(fds[0]);
        close(fds[1]);
        errno = e;
        return -1;
    }
    return 0;
}

/* Post-fork child helper: close every fd >= 3 except keep_fd. Async-signal-safe:
   raw syscalls only, no malloc/opendir, no glibc close_range() wrapper (Rocky 8 has glibc 2.28).
   Returns 0 only after a complete close (close_range success or a clean EOF directory
   scan); on failure returns -1 with errno set so the child fails before execve. */
static int close_extra_fds(int keep_fd) {
#if defined(__linux__)
    {
        unsigned int start = 3u;
        int cr_ok = 1;
        if (keep_fd >= 3) {
            if ((unsigned int)keep_fd > start) {
                if (syscall(SYS_close_range, start, (unsigned int)keep_fd - 1u, 0u) != 0) cr_ok = 0;
            }
            start = (unsigned int)keep_fd + 1u;
        }
        if (cr_ok && syscall(SYS_close_range, start, ~0u, 0u) == 0) return 0;
    }
#if defined(SYS_getdents64)
    {
        struct ba_linux_dirent64 {
            uint64_t d_ino;
            int64_t d_off;
            unsigned short d_reclen;
            unsigned char d_type;
            char d_name[];
        };
        int dfd;
        do {
            dfd = open("/proc/self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        } while (dfd < 0 && errno == EINTR);
        if (dfd < 0) return -1;
        union {
            char b[4096];
            uint64_t align;
        } du;
        int complete = 0;
        for (;;) {
            long n = syscall(SYS_getdents64, dfd, du.b, sizeof(du.b));
            if (n < 0) {
                if (errno == EINTR) continue;
                int e = errno;
                (void)close(dfd);
                errno = e ? e : EIO;
                return -1;
            }
            if (n == 0) {
                complete = 1;
                break;
            }
            long off = 0;
            size_t hdr = offsetof(struct ba_linux_dirent64, d_name);
            while (off + (long)hdr < n) {
                const struct ba_linux_dirent64 *de =
                    (const struct ba_linux_dirent64 *)(const void *)(du.b + off);
                if (de->d_reclen < (unsigned short)(hdr + 1u) ||
                    off + (long)de->d_reclen > n) {
                    (void)close(dfd);
                    errno = EIO;
                    return -1;
                }
                size_t name_cap = (size_t)de->d_reclen - hdr;
                unsigned int fd = 0u;
                int numeric = 1, any = 0;
                size_t si;
                for (si = 0u; si < name_cap; si++) {
                    char ch = de->d_name[si];
                    if (ch == '\0') break;
                    if (ch < '0' || ch > '9') { numeric = 0; break; }
                    any = 1;
                    if (fd > 0x0fffffffu) { numeric = 0; break; }
                    fd = fd * 10u + (unsigned int)(ch - '0');
                }
                if (si == name_cap) numeric = 0;
                if (numeric && any && fd >= 3u && fd <= 0x7fffffffu &&
                    (int)fd != keep_fd && (int)fd != dfd) {
                    (void)close((int)fd);
                }
                off += (long)de->d_reclen;
            }
            if (off != n) {
                (void)close(dfd);
                errno = EIO;
                return -1;
            }
        }
        (void)close(dfd);
        if (complete) return 0;
        errno = EIO;
        return -1;
    }
#else
    errno = ENOSYS;
    return -1;
#endif
#else
    long limit = -1;
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        if (rl.rlim_cur > (rlim_t)0x7fffffff) limit = 0x7fffffffL;
        else limit = (long)rl.rlim_cur;
    }
    if (limit <= 0) {
        long sc = sysconf(_SC_OPEN_MAX);
        if (sc > 0) limit = sc;
    }
    if (limit <= 0 || limit > 0x7fffffffL) limit = 1048576L;
    for (long fd = 3; fd < limit; fd++) {
        if (fd != (long)keep_fd) (void)close((int)fd);
    }
    return 0;
#endif
}

static int open_cloexec(const char *path, int flags, mode_t mode) {
    int fd;
    do {
        fd = open(path, flags | O_CLOEXEC, mode);
    } while (fd < 0 && errno == EINTR);
    return fd;
}

static int sun_addr(const char *path, size_t n, struct sockaddr_un *sun, socklen_t *len) {
    if (n >= sizeof(sun->sun_path)) { g_err = ENAMETOOLONG; return -3; }
    memset(sun, 0, sizeof(*sun));
    sun->sun_family = AF_UNIX;
    memcpy(sun->sun_path, path, n + 1);
    *len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1);
    return 0;
}

int32_t ba_fos_last_errno(void) { return g_err; }
uint32_t ba_fos_geteuid(void) { return (uint32_t)geteuid(); }
uint32_t ba_fos_getpid(void) { return (uint32_t)getpid(); }

int32_t ba_fos_is_pipe_fd(int32_t fd) {
    if (fd < 0) return inv_ret();
    struct stat st;
    if (fstat(fd, &st) != 0) return err_ret(errno);
    return (S_ISFIFO(st.st_mode) || S_ISSOCK(st.st_mode)) ? 1 : 0;
}

int32_t ba_fos_is_tty_fd(int32_t fd) {
    if (fd < 0) return inv_ret();
    return isatty(fd) == 1 ? 1 : 0;
}

int32_t ba_fos_hostname(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    char tmp[256];
    if (gethostname(tmp, sizeof(tmp)) != 0) return err_ret(errno);
    tmp[sizeof(tmp) - 1] = 0;
    size_t n = strlen(tmp);
    if (!out || out_len < n) return buf_ret(need_out, (uint64_t)n);
    if (n > 0) memcpy(out, tmp, n);
    *need_out = (uint64_t)n;
    return 0;
}

int32_t ba_fos_current_exe(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
#if defined(__APPLE__)
    uint32_t size = 0;
    (void)_NSGetExecutablePath(NULL, &size);
    if (size == 0) return err_ret(ENOENT);
    char *buf = malloc((size_t)size + 1u);
    if (!buf) return err_ret(ENOMEM);
    for (;;) {
        uint32_t got = size + 1u;
        if (_NSGetExecutablePath(buf, &got) == 0) {
            buf[size] = 0;
            break;
        }
        size = got + 1u;
        char *next = realloc(buf, (size_t)size + 1u);
        if (!next) {
            free(buf);
            return err_ret(ENOMEM);
        }
        buf = next;
    }
    char *real = realpath(buf, NULL);
    int rc = real
        ? put_mem(out, out_len, need_out, real, strlen(real))
        : put_mem(out, out_len, need_out, buf, strlen(buf));
    free(real);
    free(buf);
    return rc;
#else
    size_t cap = 256u;
    char *buf = malloc(cap);
    if (!buf) return err_ret(ENOMEM);
    for (;;) {
        ssize_t n = readlink("/proc/self/exe", buf, cap);
        if (n < 0) {
            int e = errno;
            free(buf);
            return err_ret(e);
        }
        if ((size_t)n < cap) {
            int rc = put_mem(out, out_len, need_out, buf, (size_t)n);
            free(buf);
            return rc;
        }
        cap *= 2u;
        char *next = realloc(buf, cap);
        if (!next) {
            free(buf);
            return err_ret(ENOMEM);
        }
        buf = next;
    }
#endif
}

int32_t ba_fos_current_dir(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    size_t cap = 128u;
    char *buf = malloc(cap);
    if (!buf) return err_ret(ENOMEM);
    for (;;) {
        if (getcwd(buf, cap) != NULL) {
            int rc = put_mem(out, out_len, need_out, buf, strlen(buf));
            free(buf);
            return rc;
        }
        int e = errno;
        if (e != ERANGE) {
            free(buf);
            return err_ret(e);
        }
        cap *= 2u;
        char *next = realloc(buf, cap);
        if (!next) {
            free(buf);
            return err_ret(ENOMEM);
        }
        buf = next;
    }
}

int32_t ba_fos_canonicalize(const uint8_t *path, size_t n,
                            uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    if (!path || n == 0) return inv_ret();
    if (memchr(path, 0, n) != NULL) return inv_ret();
    char *p = malloc(n + 1u);
    if (!p) return err_ret(ENOMEM);
    memcpy(p, path, n);
    p[n] = 0;
    char *res = realpath(p, NULL);
    int saved = errno;
    free(p);
    if (!res) return err_ret(saved);
    int rc = put_mem(out, out_len, need_out, res, strlen(res));
    free(res);
    return rc;
}

int32_t ba_fos_fd_path(int32_t fd, uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (fd < 0 || !need_out) return inv_ret();
#if defined(__linux__)
    char link[64];
    int ln = snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    if (ln <= 0 || (size_t)ln >= sizeof(link)) return inv_ret();
    size_t cap = 256u;
    char *buf = malloc(cap);
    if (!buf) return err_ret(ENOMEM);
    for (;;) {
        ssize_t n = readlink(link, buf, cap);
        if (n < 0) {
            int e = errno;
            free(buf);
            return err_ret(e);
        }
        if ((size_t)n < cap) {
            if (n == 0) { free(buf); return err_ret(ENOENT); }
            int rc = put_mem(out, out_len, need_out, buf, (size_t)n);
            free(buf);
            return rc;
        }
        if (cap > SIZE_MAX / 2u) {
            free(buf);
            return err_ret(ENAMETOOLONG);
        }
        cap *= 2u;
        char *next = realloc(buf, cap);
        if (!next) {
            free(buf);
            return err_ret(ENOMEM);
        }
        buf = next;
    }
#elif defined(__APPLE__)
    char buf[4096];
    if (fcntl(fd, F_GETPATH, buf) != 0) return err_ret(errno);
    size_t n = strnlen(buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return err_ret(ENOENT);
    return put_mem(out, out_len, need_out, buf, n);
#else
    (void)out;
    (void)out_len;
    g_err = ENOTSUP;
    return -7;
#endif
}

static ssize_t write_nosig(int fd, const void *buf, size_t len) {
#if defined(MSG_NOSIGNAL)
    ssize_t r = send(fd, buf, len, MSG_NOSIGNAL);
    if (r < 0 && errno == ENOTSOCK) r = write(fd, buf, len);
    return r;
#else
    return write(fd, buf, len);
#endif
}

int32_t ba_fos_fd_read(int32_t fd, uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    short rev = 0;
    int pr = poll_wait(fd, POLLIN, timeout_ms, &rev);
    if (pr == 0) return -2;
    if (pr < 0) return err_ret(errno);
    ssize_t r;
    do {
        r = read(fd, buf, len);
    } while (r < 0 && errno == EINTR);
    if (r < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) return -2;
        return err_ret(errno);
    }
    *out_n = (uint64_t)r;
    return 0;
}

int32_t ba_fos_fd_write(int32_t fd, const uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    for (;;) {
        short rev = 0;
        int pr = poll_wait(fd, POLLOUT, timeout_ms, &rev);
        if (pr == 0) return -2;
        if (pr < 0) return err_ret(errno);
        ssize_t r = write_nosig(fd, buf, len);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return -2;
            return err_ret(errno);
        }
        if (r == 0) return -5;
        *out_n = (uint64_t)r;
        return 0;
    }
}

int32_t ba_fos_fd_poll(int32_t fd, int32_t events, int32_t timeout_ms) {
    if (fd < 0 || events == 0 || (events & ~(1 | 4)) != 0) return inv_ret();
    short ev = 0;
    if (events & 1) ev |= POLLIN;
    if (events & 4) ev |= POLLOUT;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = ev;
    pfd.revents = 0;
    int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0;
    for (;;) {
        int wait_ms = -1;
        if (timeout_ms >= 0) {
            int64_t left = deadline - mono_ms();
            wait_ms = left > 0 ? (int)left : 0;
        }
        int r = poll(&pfd, 1, wait_ms);
        if (r > 0) {
            int32_t out = 0;
            if (pfd.revents & POLLIN) out |= 1;
            if (pfd.revents & POLLOUT) out |= 4;
            if (pfd.revents & (POLLERR | POLLNVAL)) out |= 8;
            if (pfd.revents & POLLHUP) out |= 16;
            return out;
        }
        if (r == 0) return 0;
        if (errno == EINTR) continue;
        return err_ret(errno);
    }
}

int32_t ba_fos_fd_shutdown(int32_t fd, int32_t how) {
    if (fd < 0 || how < 0 || how > 2) return inv_ret();
    int h = how == 0 ? SHUT_RD : (how == 1 ? SHUT_WR : SHUT_RDWR);
    if (shutdown(fd, h) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_fd_close(int32_t fd) {
    if (fd < 0) return inv_ret();
    if (close(fd) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_unix_listen(const uint8_t *path, size_t n, uint32_t mode, int32_t backlog, int32_t unlink_first) {
    if (backlog < 0) return inv_ret();
    char pbuf[sizeof(((struct sockaddr_un *)0)->sun_path)];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    struct sockaddr_un sun;
    socklen_t alen;
    if (sun_addr(pbuf, strlen(pbuf), &sun, &alen) != 0) return -3;
    if (unlink_first) {
        struct stat st;
        if (lstat(pbuf, &st) == 0) {
            if (!S_ISSOCK(st.st_mode)) { g_err = EEXIST; return -6; }
            if (unlink(pbuf) != 0) return err_ret(errno);
        } else if (errno != ENOENT) {
            return err_ret(errno);
        }
    }
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return err_ret(errno);
    if (fd_cloexec(fd) != 0) { int e = errno; close(fd); return err_ret(e); }
    if (bind(fd, (struct sockaddr *)&sun, alen) != 0) {
        int e = errno; close(fd); return err_ret(e);
    }
    if (mode != 0) {
        mode_t m = (mode_t)(mode & 0777);
        if (fchmod(fd, m) != 0 && chmod(pbuf, m) != 0) {
            int e = errno; unlink(pbuf); close(fd); return err_ret(e);
        }
    }
    if (listen(fd, backlog) != 0) {
        int e = errno; unlink(pbuf); close(fd); return err_ret(e);
    }
    return fd;
}

int32_t ba_fos_unix_accept(int32_t listen_fd, int32_t timeout_ms) {
    if (listen_fd < 0) return inv_ret();
    int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0;
    for (;;) {
        int wait_ms = -1;
        if (timeout_ms >= 0) {
            int64_t left = deadline - mono_ms();
            wait_ms = left > 0 ? (int)left : 0;
        }
        struct pollfd pfd;
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr == 0) return -2;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return err_ret(errno);
        }
        int fd = accept(listen_fd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return err_ret(errno);
        }
        if (fd_cloexec(fd) != 0) { int e = errno; close(fd); return err_ret(e); }
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        return fd;
    }
}

int32_t ba_fos_unix_connect(const uint8_t *path, size_t n, int32_t timeout_ms) {
    char pbuf[sizeof(((struct sockaddr_un *)0)->sun_path)];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    struct sockaddr_un sun;
    socklen_t alen;
    if (sun_addr(pbuf, strlen(pbuf), &sun, &alen) != 0) return -3;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return err_ret(errno);
    if (fd_cloexec(fd) != 0 || set_nonblock(fd, 1) != 0) {
        int e = errno; close(fd); return err_ret(e);
    }
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int rc = connect(fd, (struct sockaddr *)&sun, alen);
    if (rc != 0 && errno != EINPROGRESS) {
        int e = errno; close(fd); return err_ret(e);
    }
    if (rc != 0) {
        short rev = 0;
        int pr = poll_wait(fd, POLLOUT, timeout_ms, &rev);
        if (pr == 0) { close(fd); return -2; }
        if (pr < 0) { int e = errno; close(fd); return err_ret(e); }
        int soerr = 0;
        socklen_t sl = sizeof(soerr);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0) {
            int e = errno; close(fd); return err_ret(e);
        }
        if (soerr != 0) { close(fd); return err_ret(soerr); }
    }
    if (set_nonblock(fd, 0) != 0) {
        int e = errno; close(fd); return err_ret(e);
    }
    return fd;
}

int32_t ba_fos_unix_peer(int32_t fd, uint32_t *out_uid, uint32_t *out_pid) {
    if (fd < 0 || !out_uid || !out_pid) return inv_ret();
    *out_uid = 0;
    *out_pid = 0;
#if defined(__linux__)
    struct ucred cred;
    socklen_t len = sizeof(cred);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0) return err_ret(errno);
    *out_uid = (uint32_t)cred.uid;
    *out_pid = (uint32_t)cred.pid;
    return 0;
#elif defined(__APPLE__)
    uid_t uid = 0;
    gid_t gid = 0;
    if (getpeereid(fd, &uid, &gid) != 0) return err_ret(errno);
    *out_uid = (uint32_t)uid;
#if defined(LOCAL_PEERPID) && defined(SOL_LOCAL)
    pid_t pid = 0;
    socklen_t plen = sizeof(pid);
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &plen) == 0 && pid > 0)
        *out_pid = (uint32_t)pid;
#endif
    return 0;
#else
    return 0;
#endif
}

int32_t ba_fos_abstract_guard(const uint8_t *name, size_t n) {
#if defined(__linux__)
    if (!name || n == 0 || n >= sizeof(((struct sockaddr_un *)0)->sun_path)) return inv_ret();
    if (memchr(name, 0, n) != NULL) return inv_ret();
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return err_ret(errno);
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    sun.sun_path[0] = 0;
    memcpy(sun.sun_path + 1, name, n);
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + n);
    if (bind(fd, (struct sockaddr *)&sun, alen) != 0) {
        int e = errno; close(fd);
        if (e == EADDRINUSE) { g_err = e; return -2; }
        return err_ret(e);
    }
    return fd;
#else
    (void)name; (void)n;
    g_err = ENOTSUP;
    return -7;
#endif
}

static uint32_t stat_kind(mode_t m) {
    if (S_ISREG(m)) return 1;
    if (S_ISDIR(m)) return 2;
    if (S_ISLNK(m)) return 3;
    if (S_ISSOCK(m)) return 4;
    if (S_ISFIFO(m)) return 5;
    return 0;
}

static int pack_st(uint8_t *out, size_t n, const struct stat *st) {
#if defined(__APPLE__)
    int64_t mt = (int64_t)st->st_mtimespec.tv_sec;
#else
    int64_t mt = (int64_t)st->st_mtim.tv_sec;
#endif
    return pack_stat(out, n, stat_kind(st->st_mode), (uint32_t)(st->st_mode & 07777),
                     (uint32_t)st->st_uid, (uint32_t)st->st_nlink, (uint64_t)st->st_size,
                     (uint64_t)st->st_dev, (uint64_t)st->st_ino, mt);
}

int32_t ba_fos_disk_free(const uint8_t *path, size_t n, uint64_t *out_free, uint64_t *out_total) {
    if (!out_free || !out_total) return inv_ret();
    char pbuf[4096];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    struct statvfs vfs;
    if (statvfs(pbuf, &vfs) != 0) return err_ret(errno);
    *out_free = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    *out_total = (uint64_t)vfs.f_blocks * (uint64_t)vfs.f_frsize;
    return 0;
}

int32_t ba_fos_is_local_fs(const uint8_t *path, size_t n) {
    char pbuf[4096];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
#if defined(__linux__)
    struct statfs fs;
    if (statfs(pbuf, &fs) != 0) return err_ret(errno);
    int64_t t = (int64_t)fs.f_type;
    int net = t == 0x6969 || t == 0x517b || t == 0xff534d42 || t == 0xfe534d42 ||
              t == 0x01021997 || t == 0x00c36400 || t == 0x5346414f ||
              t == 0x0bd00bd0 || t == 0x47504653 || t == 0x01161970 ||
              t == 0x7461636f || t == 0x65735546;
    return net ? 0 : 1;
#elif defined(__APPLE__)
    struct statfs fs;
    if (statfs(pbuf, &fs) != 0) return err_ret(errno);
    const char *t = fs.f_fstypename;
    int net = strcmp(t, "nfs") == 0 || strcmp(t, "smbfs") == 0 ||
              strcmp(t, "afpfs") == 0 || strcmp(t, "webdav") == 0 ||
              strcmp(t, "cifs") == 0 || strcmp(t, "macfuse") == 0 ||
              strcmp(t, "osxfuse") == 0;
    return net ? 0 : 1;
#else
    return 1;
#endif
}

static int open_flags_posix(uint32_t flags) {
    uint32_t acc = flags & 3u;
    int o;
    if (acc == 0) o = O_RDONLY;
    else if (acc == 1) o = O_WRONLY;
    else if (acc == 2) o = O_RDWR;
    else return -1;
    if (flags & 4u) o |= O_CREAT;
    if (flags & 8u) o |= O_EXCL;
    if (flags & 16u) o |= O_TRUNC;
    if (flags & 32u) o |= O_APPEND;
    if (flags & 64u) o |= O_DIRECTORY;
    if (flags & 128u) o |= O_NONBLOCK;
    return o | O_NOFOLLOW | O_CLOEXEC;
}

int32_t ba_fos_open_nofollow(const uint8_t *path, size_t n, uint32_t flags, uint32_t mode) {
    if ((flags & ~255u) != 0) return inv_ret();
    int of = open_flags_posix(flags);
    if (of < 0) return inv_ret();
    char pbuf[4096];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    int fd = open(pbuf, of, (mode_t)(mode & 0777));
    if (fd < 0) {
        int e = errno;
        if (e == ELOOP) { g_err = e; return -6; }
        if (e == ENOTDIR) {
            struct stat ls;
            if (lstat(pbuf, &ls) == 0 && S_ISLNK(ls.st_mode)) { g_err = ELOOP; return -6; }
        }
        return err_ret(e);
    }
    return fd;
}

int32_t ba_fos_open_dir_anchored(const uint8_t *abs_path, size_t n, int32_t create_last, uint32_t mode) {
    char pbuf[4096];
    if (copy_path(abs_path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    if (pbuf[0] != '/') return inv_ret();
    int dirfd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) return err_ret(errno);
    const char *p = pbuf;
    while (*p == '/') p++;
    while (*p) {
        const char *slash = strchr(p, '/');
        size_t clen = slash ? (size_t)(slash - p) : strlen(p);
        if (clen >= 256) { close(dirfd); g_err = ENAMETOOLONG; return -3; }
        char comp[256];
        memcpy(comp, p, clen);
        comp[clen] = 0;
        if (strcmp(comp, ".") == 0 || strcmp(comp, "..") == 0) {
            close(dirfd);
            return inv_ret();
        }
        const char *next = slash ? slash : p + clen;
        while (*next == '/') next++;
        int last = *next == 0;
        int of = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
        int nfd = openat(dirfd, comp, of);
        if (nfd < 0 && last && create_last && errno == ENOENT) {
            if (mkdirat(dirfd, comp, (mode_t)(mode & 0777)) != 0 && errno != EEXIST) {
                int e = errno; close(dirfd); return err_ret(e);
            }
            nfd = openat(dirfd, comp, of);
        }
        if (nfd < 0) {
            int e = errno;
            int is_link = e == ELOOP;
            if (e == ENOTDIR) {
                struct stat lst;
                if (fstatat(dirfd, comp, &lst, AT_SYMLINK_NOFOLLOW) == 0 && S_ISLNK(lst.st_mode))
                    is_link = 1;
            }
            close(dirfd);
            if (is_link) { g_err = ELOOP; return -6; }
            return err_ret(e);
        }
        close(dirfd);
        dirfd = nfd;
        if (!slash) break;
        p = next;
    }
    return dirfd;
}

int32_t ba_fos_openat_nofollow(int32_t dirfd, const uint8_t *name, size_t n, uint32_t flags, uint32_t mode) {
    if (dirfd < 0 || (flags & ~255u) != 0) return inv_ret();
    int of = open_flags_posix(flags);
    if (of < 0) return inv_ret();
    char nbuf[256];
    if (copy_name(name, n, nbuf, sizeof(nbuf)) != 0) return -3;
    int fd = openat(dirfd, nbuf, of, (mode_t)(mode & 0777));
    if (fd < 0) {
        int e = errno;
        if (e == ELOOP) { g_err = e; return -6; }
        return err_ret(e);
    }
    return fd;
}

int32_t ba_fos_mkdirat(int32_t dirfd, const uint8_t *name, size_t n, uint32_t mode) {
    if (dirfd < 0) return inv_ret();
    char nbuf[256];
    if (copy_name(name, n, nbuf, sizeof(nbuf)) != 0) return -3;
    if (mkdirat(dirfd, nbuf, (mode_t)(mode & 0777)) == 0) return 0;
    if (errno == EEXIST) {
        struct stat st;
        if (fstatat(dirfd, nbuf, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode))
            return 1;
        return err_ret(EEXIST);
    }
    return err_ret(errno);
}

int32_t ba_fos_renameat(int32_t dirfd, const uint8_t *old_name, size_t old_n,
                        const uint8_t *new_name, size_t new_n) {
    if (dirfd < 0) return inv_ret();
    char obuf[256], nbuf[256];
    if (copy_name(old_name, old_n, obuf, sizeof(obuf)) != 0) return -3;
    if (copy_name(new_name, new_n, nbuf, sizeof(nbuf)) != 0) return -3;
    if (renameat(dirfd, obuf, dirfd, nbuf) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_unlinkat(int32_t dirfd, const uint8_t *name, size_t n, int32_t is_dir) {
    if (dirfd < 0) return inv_ret();
    char nbuf[256];
    if (copy_name(name, n, nbuf, sizeof(nbuf)) != 0) return -3;
    if (unlinkat(dirfd, nbuf, is_dir ? AT_REMOVEDIR : 0) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_fstat(int32_t fd, uint8_t *out, size_t n) {
    if (fd < 0) return inv_ret();
    struct stat st;
    if (fstat(fd, &st) != 0) return err_ret(errno);
    return pack_st(out, n, &st);
}

int32_t ba_fos_lstat(const uint8_t *path, size_t n, uint8_t *out, size_t out_len) {
    char pbuf[4096];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    struct stat st;
    if (lstat(pbuf, &st) != 0) return err_ret(errno);
    return pack_st(out, out_len, &st);
}

int32_t ba_fos_fstatat_nofollow(int32_t dirfd, const uint8_t *name, size_t n,
                                uint8_t *out, size_t out_len) {
    if (dirfd < 0) return inv_ret();
    char nbuf[256];
    if (copy_name(name, n, nbuf, sizeof(nbuf)) != 0) return -3;
    struct stat st;
    if (fstatat(dirfd, nbuf, &st, AT_SYMLINK_NOFOLLOW) != 0) return err_ret(errno);
    return pack_st(out, out_len, &st);
}

int32_t ba_fos_fchmod(int32_t fd, uint32_t mode) {
    if (fd < 0) return inv_ret();
    if (fchmod(fd, (mode_t)(mode & 07777)) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_fsync(int32_t fd, int32_t allow_unsup) {
    if (fd < 0) return inv_ret();
    if (fsync(fd) == 0) return 0;
    int e = errno;
    if (allow_unsup && (e == EINVAL || e == EOPNOTSUPP || e == ENOTSUP || e == EROFS))
        return 0;
    return err_ret(e);
}

int32_t ba_fos_ftruncate(int32_t fd, uint64_t len) {
    if (fd < 0) return inv_ret();
    if (len > 0x7fffffffffffffffULL) { g_err = EOVERFLOW; return -3; }
    if (ftruncate(fd, (off_t)len) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_pread(int32_t fd, uint8_t *buf, size_t len, uint64_t off, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    if (off > 0x7fffffffffffffffULL) return inv_ret();
    ssize_t r;
    do {
        r = pread(fd, buf, len, (off_t)off);
    } while (r < 0 && errno == EINTR);
    if (r < 0) return err_ret(errno);
    *out_n = (uint64_t)r;
    return 0;
}

int32_t ba_fos_pwrite(int32_t fd, const uint8_t *buf, size_t len, uint64_t off, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    if (off > 0x7fffffffffffffffULL) return inv_ret();
    ssize_t r;
    do {
        r = pwrite(fd, buf, len, (off_t)off);
    } while (r < 0 && errno == EINTR);
    if (r < 0) return err_ret(errno);
    *out_n = (uint64_t)r;
    return 0;
}

int32_t ba_fos_flock(int32_t fd, int32_t mode) {
    if (fd < 0 || mode < 0 || mode > 4) return inv_ret();
    int op;
    switch (mode) {
    case 0: op = LOCK_UN; break;
    case 1: op = LOCK_SH; break;
    case 2: op = LOCK_EX; break;
    case 3: op = LOCK_SH | LOCK_NB; break;
    default: op = LOCK_EX | LOCK_NB; break;
    }
    if (flock(fd, op) != 0) {
        int e = errno;
        if (e == EWOULDBLOCK || e == EAGAIN) { g_err = e; return -2; }
        return err_ret(e);
    }
    return 0;
}

int32_t ba_fos_sync_dir(const uint8_t *path, size_t n) {
    char pbuf[4096];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    int fd = open(pbuf, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        if (e == ELOOP) { g_err = e; return -6; }
        if (e == ENOTDIR) {
            struct stat ls;
            if (lstat(pbuf, &ls) == 0 && S_ISLNK(ls.st_mode)) { g_err = ELOOP; return -6; }
        }
        return err_ret(e);
    }
    int rc = fsync(fd);
    int e = errno;
    close(fd);
    if (rc != 0) return err_ret(e);
    return 0;
}

int32_t ba_fos_chmod_path(const uint8_t *path, size_t n, uint32_t mode) {
    char pbuf[4096];
    if (copy_path(path, n, pbuf, sizeof(pbuf)) != 0) return -3;
    int fd = open(pbuf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        int e = errno;
        if (e == ELOOP) { g_err = e; return -6; }
        return err_ret(e);
    }
    int rc = fchmod(fd, (mode_t)(mode & 07777));
    int e = errno;
    close(fd);
    if (rc != 0) return err_ret(e);
    return 0;
}

static int env_key_len(const char *entry) {
    const char *eq = strchr(entry, '=');
    return eq ? (int)(eq - entry) : (int)strlen(entry);
}

static int env_overrides(const char *entry, const bsl_strs *given) {
    int kl = env_key_len(entry);
    for (size_t j = 0; j < given->n; j++) {
        if ((int)strlen(given->v[j]) == kl && strncmp(entry, given->v[j], (size_t)kl) == 0)
            return 1;
    }
    return 0;
}

static int build_env(const uint8_t *env_bsl, size_t env_len, int exact,
                     char ***out_envp, char ***out_merged, bsl_strs *given) {
    *out_envp = NULL;
    *out_merged = NULL;
    if (parse_bsl(env_bsl, env_len, given) != 0) {
        bsl_free(given);
        return -3;
    }
    if (exact) {
        *out_envp = given->v;
        return 0;
    }
    if (given->n == 0) {
        *out_envp = os_environ();
        return 0;
    }
    char **base = os_environ();
    size_t base_n = 0;
    while (base && base[base_n]) base_n++;
    size_t keep = 0;
    for (size_t i = 0; i < base_n; i++) if (!env_overrides(base[i], given)) keep++;
    size_t total = keep + given->n;
    char **merged = calloc(total + 1, sizeof(char *));
    if (!merged) { bsl_free(given); return err_ret(ENOMEM); }
    size_t k = 0;
    for (size_t i = 0; i < base_n; i++) {
        if (!env_overrides(base[i], given)) merged[k++] = base[i];
    }
    for (size_t j = 0; j < given->n; j++) merged[k++] = given->v[j];
    merged[k] = NULL;
    *out_envp = merged;
    *out_merged = merged;
    return 0;
}

static void write_err_code(int fd, int code) {
    uint8_t b[4];
    put_u32le(b, (uint32_t)code);
    ssize_t r = write(fd, b, 4);
    (void)r;
}

static int resolve_exe(const char *name, char **envp, char *out, size_t cap) {
    const char *path = NULL;
    for (char **e = envp; e && *e; e++) {
        if (strncmp(*e, "PATH=", 5) == 0) { path = *e + 5; break; }
    }
    if (!path) path = "/bin:/usr/bin";
    const char *p = path;
    size_t nl = strlen(name);
    for (;;) {
        const char *colon = strchr(p, ':');
        size_t dl = colon ? (size_t)(colon - p) : strlen(p);
        if (dl + 1 + nl >= cap) { errno = ENAMETOOLONG; return -1; }
        if (dl == 0) {
            memcpy(out, name, nl + 1);
        } else {
            memcpy(out, p, dl);
            out[dl] = '/';
            memcpy(out + dl + 1, name, nl + 1);
        }
        if (access(out, X_OK) == 0) return 0;
        if (!colon) break;
        p = colon + 1;
    }
    errno = ENOENT;
    return -1;
}

int32_t ba_fos_spawn(const uint8_t *argv_bsl, size_t argv_len,
                     const uint8_t *env_bsl, size_t env_len,
                     const uint8_t *cwd, size_t cwd_len, uint32_t flags,
                     uint64_t *out_pid, int32_t *out_in, int32_t *out_out, int32_t *out_err) {
    if (!out_pid || !out_in || !out_out || !out_err) return inv_ret();
    *out_pid = 0; *out_in = -1; *out_out = -1; *out_err = -1;
    bsl_strs argv;
    if (parse_bsl(argv_bsl, argv_len, &argv) != 0) { bsl_free(&argv); return -3; }
    if (argv.n == 0) { bsl_free(&argv); return inv_ret(); }
    char cwd_buf[4096];
    cwd_buf[0] = 0;
    if (cwd_len > 0 && copy_path(cwd, cwd_len, cwd_buf, sizeof(cwd_buf)) != 0) {
        bsl_free(&argv);
        return -3;
    }
    char **envp = NULL;
    char **merged_env = NULL;
    bsl_strs given_env;
    if (build_env(env_bsl, env_len, (flags & 1u) != 0, &envp, &merged_env, &given_env) != 0) {
        bsl_free(&argv);
        return -3;
    }
    char exe_buf[4096];
    const char *exe_path = argv.v[0];
    if (strchr(exe_path, '/') == NULL) {
        if (resolve_exe(argv.v[0], envp, exe_buf, sizeof(exe_buf)) != 0) {
            int e = errno ? errno : ENOENT;
            free(merged_env);
            bsl_free(&given_env);
            bsl_free(&argv);
            return err_ret(e);
        }
        exe_path = exe_buf;
    }
    int p_in[2] = {-1, -1}, p_out[2] = {-1, -1}, p_err[2] = {-1, -1};
    int null_in = -1, null_out = -1, null_err = -1;
    int ep[2] = {-1, -1};
    int fail_err = 0;
    pid_t pid = -1;
    if (flags & 8u) { if (make_pipe(p_in) != 0) { fail_err = errno; goto cleanup; } }
    if (flags & 16u) { if (make_pipe(p_out) != 0) { fail_err = errno; goto cleanup; } }
    if (flags & 32u) { if (make_pipe(p_err) != 0) { fail_err = errno; goto cleanup; } }
    if (!(flags & 8u) && (flags & 64u)) {
        null_in = open_cloexec("/dev/null", O_RDONLY, 0);
        if (null_in < 0) { fail_err = errno; goto cleanup; }
    }
    if (!(flags & 16u) && (flags & 128u)) {
        null_out = open_cloexec("/dev/null", O_WRONLY, 0);
        if (null_out < 0) { fail_err = errno; goto cleanup; }
    }
    if (!(flags & 32u) && (flags & 256u)) {
        null_err = open_cloexec("/dev/null", O_WRONLY, 0);
        if (null_err < 0) { fail_err = errno; goto cleanup; }
    }
    if (make_pipe(ep) != 0) { fail_err = errno; goto cleanup; }
#if defined(__linux__)
    int parent_pid = (int)getpid();
#endif
    pid = fork();
    if (pid < 0) { fail_err = errno; goto cleanup; }
    if (pid == 0) {
        close(ep[0]);
        if (flags & 4u) {
            (void)setsid();
        } else if (flags & 2u) {
            (void)setpgid(0, 0);
#if defined(__linux__)
            (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
            if ((int)getppid() != parent_pid) {
                write_err_code(ep[1], (int)ESRCH);
                _exit(128 + SIGKILL);
            }
#endif
        }
        if (p_in[0] >= 0) {
            if (dup2(p_in[0], 0) < 0) { write_err_code(ep[1], errno); _exit(127); }
        } else if (null_in >= 0) {
            if (dup2(null_in, 0) < 0) { write_err_code(ep[1], errno); _exit(127); }
        }
        if (p_out[1] >= 0) {
            if (dup2(p_out[1], 1) < 0) { write_err_code(ep[1], errno); _exit(127); }
        } else if (null_out >= 0) {
            if (dup2(null_out, 1) < 0) { write_err_code(ep[1], errno); _exit(127); }
        }
        if (p_err[1] >= 0) {
            if (dup2(p_err[1], 2) < 0) { write_err_code(ep[1], errno); _exit(127); }
        } else if (null_err >= 0) {
            if (dup2(null_err, 2) < 0) { write_err_code(ep[1], errno); _exit(127); }
        }
        if (flags & 1024u) {
            if (close_extra_fds(ep[1]) != 0) {
                int e = errno;
                write_err_code(ep[1], e ? e : EIO);
                _exit(127);
            }
        } else {
            int known[] = {p_in[0], p_in[1], p_out[0], p_out[1], p_err[0], p_err[1],
                           null_in, null_out, null_err, ep[0]};
            for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++) {
                int x = known[i];
                if (x >= 3 && x != ep[1]) (void)close(x);
            }
        }
        if (cwd_buf[0] != 0 && chdir(cwd_buf) != 0) {
            write_err_code(ep[1], errno);
            _exit(127);
        }
        execve(exe_path, argv.v, envp);
        write_err_code(ep[1], errno);
        _exit(127);
    }
    close(ep[1]);
    ep[1] = -1;
    if (p_in[0] >= 0) { close(p_in[0]); p_in[0] = -1; }
    if (p_out[1] >= 0) { close(p_out[1]); p_out[1] = -1; }
    if (p_err[1] >= 0) { close(p_err[1]); p_err[1] = -1; }
    if (null_in >= 0) { close(null_in); null_in = -1; }
    if (null_out >= 0) { close(null_out); null_out = -1; }
    if (null_err >= 0) { close(null_err); null_err = -1; }
    uint8_t ebuf[4];
    size_t got = 0;
    int read_err = 0;
    while (got < 4) {
        ssize_t r = read(ep[0], ebuf + got, 4 - got);
        if (r > 0) {
            got += (size_t)r;
        } else if (r == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            read_err = errno;
            break;
        }
    }
    close(ep[0]);
    ep[0] = -1;
    if (got == 4 || read_err != 0) {
        int e = got == 4 ? (int)get_u32le(ebuf) : read_err;
        if (read_err != 0) (void)kill(pid, SIGKILL);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        free(merged_env);
        bsl_free(&given_env);
        bsl_free(&argv);
        if (p_in[1] >= 0) close(p_in[1]);
        if (p_out[0] >= 0) close(p_out[0]);
        if (p_err[0] >= 0) close(p_err[0]);
        return err_ret(e);
    }
    *out_pid = (uint64_t)pid;
    *out_in = p_in[1];
    *out_out = p_out[0];
    *out_err = p_err[0];
    p_in[1] = -1;
    p_out[0] = -1;
    p_err[0] = -1;
    free(merged_env);
    bsl_free(&given_env);
    bsl_free(&argv);
    return 0;

cleanup:
    if (p_in[0] >= 0) close(p_in[0]);
    if (p_in[1] >= 0) close(p_in[1]);
    if (p_out[0] >= 0) close(p_out[0]);
    if (p_out[1] >= 0) close(p_out[1]);
    if (p_err[0] >= 0) close(p_err[0]);
    if (p_err[1] >= 0) close(p_err[1]);
    if (null_in >= 0) close(null_in);
    if (null_out >= 0) close(null_out);
    if (null_err >= 0) close(null_err);
    if (ep[0] >= 0) close(ep[0]);
    if (ep[1] >= 0) close(ep[1]);
    free(merged_env);
    bsl_free(&given_env);
    bsl_free(&argv);
    return err_ret(fail_err ? fail_err : EINVAL);
}

int32_t ba_fos_kill_pg(uint64_t pid, int32_t sig) {
    if (pid == 0 || pid > 0x7fffffffULL || sig < 0) return inv_ret();
    if (kill(-(pid_t)pid, sig) == 0) return 0;
    if (errno == ESRCH) {
        if (kill((pid_t)pid, sig) == 0) return 0;
    }
    return err_ret(errno);
}

int32_t ba_fos_wait_pid(uint64_t pid, int32_t timeout_ms, int32_t *out_code, int32_t *out_sig) {
    if (pid == 0 || pid > 0x7fffffffULL) return inv_ret();
    int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0;
    long sleep_us = 1000;
    for (;;) {
        int status = 0;
        pid_t r = waitpid((pid_t)pid, &status, timeout_ms < 0 ? 0 : WNOHANG);
        if (r > 0) {
            if (WIFEXITED(status)) {
                if (out_code) *out_code = WEXITSTATUS(status);
                if (out_sig) *out_sig = 0;
            } else if (WIFSIGNALED(status)) {
                if (out_code) *out_code = 0;
                if (out_sig) *out_sig = WTERMSIG(status);
            } else {
                if (out_code) *out_code = 0;
                if (out_sig) *out_sig = 0;
            }
            return 0;
        }
        if (r < 0) {
            if (errno == EINTR) continue;
            return err_ret(errno);
        }
        if (timeout_ms < 0) continue;
        if (mono_ms() >= deadline) return -2;
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = sleep_us * 1000;
        nanosleep(&ts, NULL);
        sleep_us = sleep_us < 10000 ? sleep_us * 2 : 10000;
        if (sleep_us > 10000) sleep_us = 10000;
    }
}

int32_t ba_fos_exec_replace(const uint8_t *argv_bsl, size_t argv_len) {
    bsl_strs argv;
    if (parse_bsl(argv_bsl, argv_len, &argv) != 0) { bsl_free(&argv); return -3; }
    if (argv.n == 0) { bsl_free(&argv); return inv_ret(); }
    execv(argv.v[0], argv.v);
    int e = errno;
    bsl_free(&argv);
    return err_ret(e);
}

int32_t ba_fos_detach_stdout(void) {
    int duped = dup(1);
    if (duped < 0) return err_ret(errno);
    if (fd_cloexec(duped) != 0) { int e = errno; close(duped); return err_ret(e); }
    int nul = open_cloexec("/dev/null", O_WRONLY, 0);
    if (nul < 0) { int e = errno; close(duped); return err_ret(e); }
    if (dup2(nul, 1) < 0) {
        int e = errno; close(nul); close(duped); return err_ret(e);
    }
    close(nul);
    return duped;
}

int32_t ba_fos_env_snapshot(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    char **env = os_environ();
    size_t count = 0;
    uint64_t total = 4;
    while (env && env[count]) {
        size_t l = strlen(env[count]);
        total += 4 + l;
        count++;
    }
    if (!out || out_len < total) return buf_ret(need_out, total);
    put_u32le(out, (uint32_t)count);
    size_t at = 4;
    for (size_t i = 0; i < count; i++) {
        size_t l = strlen(env[i]);
        put_u32le(out + at, (uint32_t)l);
        at += 4;
        memcpy(out + at, env[i], l);
        at += l;
    }
    *need_out = total;
    return 0;
}

int32_t ba_fos_unsetenv(const uint8_t *name, size_t n) {
    char nbuf[1024];
    if (copy_path(name, n, nbuf, sizeof(nbuf)) != 0) return -3;
    if (strchr(nbuf, '=') != NULL) return inv_ret();
    if (unsetenv(nbuf) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_read_password(const uint8_t *prompt, size_t prompt_len,
                             uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!out || !need_out) return inv_ret();
    *need_out = 0;
    int tty = open("/dev/tty", O_RDWR | O_CLOEXEC);
    if (tty < 0) return err_ret(errno);
    if (prompt && prompt_len > 0) {
        size_t off = 0;
        while (off < prompt_len) {
            ssize_t w = write(tty, prompt + off, prompt_len - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                int e = errno; close(tty); return err_ret(e);
            }
            off += (size_t)w;
        }
    }
    struct termios oldt, newt;
    int have_term = tcgetattr(tty, &oldt) == 0;
    if (have_term) {
        newt = oldt;
        newt.c_lflag &= ~(tcflag_t)ECHO;
        (void)tcsetattr(tty, TCSANOW, &newt);
    }
    size_t got = 0;
    int rc = 0;
    int full = 0;
    while (got < out_len) {
        uint8_t ch;
        ssize_t r = read(tty, &ch, 1);
        if (r < 0) {
            if (errno == EINTR) continue;
            rc = err_ret(errno);
            break;
        }
        if (r == 0 || ch == '\n') break;
        if (ch == '\r') continue;
        out[got++] = ch;
    }
    if (rc == 0 && got == out_len) full = 1;
    if (have_term) (void)tcsetattr(tty, TCSANOW, &oldt);
    (void)write(tty, "\n", 1);
    close(tty);
    if (rc != 0) return rc;
    if (full) return buf_ret(need_out, got + 1);
    *need_out = (uint64_t)got;
    return 0;
}

int32_t ba_fos_dpapi(int32_t protect, const uint8_t *in, size_t in_len,
                     uint8_t *out, size_t out_len, uint64_t *out_len_io) {
    (void)protect; (void)in; (void)in_len; (void)out; (void)out_len; (void)out_len_io;
    g_err = ENOTSUP;
    return -7;
}

void ba_fos_exit_now(int32_t code) { _exit(code); }

#else /* _WIN32 */

#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <afunix.h>
#include <wincrypt.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <process.h>
#include <wchar.h>

static BOOL CALLBACK win_wsa_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    WSADATA wd;
    return WSAStartup(MAKEWORD(2, 2), &wd) == 0;
}

static int win_sock_ready(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    if (!InitOnceExecuteOnce(&once, win_wsa_init, NULL, NULL)) return err_ret(EINVAL);
    return 0;
}

static int win_path(const uint8_t *p, size_t n, wchar_t **out) {
    *out = NULL;
    if (!p || n == 0) return inv_ret();
    if (memchr(p, 0, n) != NULL) return inv_ret();
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, NULL, 0);
    if (need <= 0) return err_ret(EINVAL);
    wchar_t *w = malloc(((size_t)need + 1) * sizeof(wchar_t));
    if (!w) return err_ret(ENOMEM);
    if (MultiByteToWideChar(CP_UTF8, 0, (const char *)p, (int)n, w, need) != need) {
        free(w);
        return err_ret(EINVAL);
    }
    w[need] = 0;
    *out = w;
    return 0;
}

static int win_utf8_arg(const char *s, size_t n, wchar_t **out) {
    *out = NULL;
    int need = MultiByteToWideChar(CP_UTF8, 0, s, (int)n, NULL, 0);
    if (need < 0) return -3;
    wchar_t *w = malloc(((size_t)need + 1) * sizeof(wchar_t));
    if (!w) return err_ret(ENOMEM);
    if (need > 0 && MultiByteToWideChar(CP_UTF8, 0, s, (int)n, w, need) != need) {
        free(w);
        return err_ret(EINVAL);
    }
    w[need] = 0;
    *out = w;
    return 0;
}

static int win_wput_utf8(const wchar_t *w, size_t wlen,
                         uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    int n = WideCharToMultiByte(CP_UTF8, 0, w, (int)wlen, NULL, 0, NULL, NULL);
    if (n < 0) return err_ret(EINVAL);
    if (!out || out_len < (size_t)n) return buf_ret(need_out, (uint64_t)n);
    if (n > 0 && WideCharToMultiByte(CP_UTF8, 0, w, (int)wlen, (char *)out, n, NULL, NULL) != n)
        return err_ret(EINVAL);
    *need_out = (uint64_t)n;
    return 0;
}

static void win_invalid_parameter_noop(const wchar_t *expression, const wchar_t *function,
                                       const wchar_t *file, unsigned int line, uintptr_t reserved) {
    (void)expression; (void)function; (void)file; (void)line; (void)reserved;
}

static HANDLE win_fd_handle(int32_t fd) {
    if (fd < 0) return INVALID_HANDLE_VALUE;
    _invalid_parameter_handler prev = _set_thread_local_invalid_parameter_handler(win_invalid_parameter_noop);
    intptr_t raw = _get_osfhandle(fd);
    (void)_set_thread_local_invalid_parameter_handler(prev);
    if (raw == -1 || raw == 0) return INVALID_HANDLE_VALUE;
    HANDLE h = (HANDLE)raw;
    if (h == INVALID_HANDLE_VALUE || h == NULL) return INVALID_HANDLE_VALUE;
    return h;
}

static int win_fd_from_handle(HANDLE h) {
    if (h == INVALID_HANDLE_VALUE || h == NULL) return err_ret(EINVAL);
    int fd = _open_osfhandle((intptr_t)h, _O_BINARY);
    if (fd < 0) { CloseHandle(h); return err_ret(EINVAL); }
    (void)_setmode(fd, _O_BINARY);
    return fd;
}

static int win_is_socket_fd(int32_t fd) {
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    SOCKET s = (SOCKET)(uintptr_t)h;
    int type = 0;
    int len = (int)sizeof(type);
    return getsockopt(s, SOL_SOCKET, SO_TYPE, (char *)&type, &len) == 0;
}

static int64_t win_tick_ms(void) { return (int64_t)GetTickCount64(); }

static int win_poll_fd(int32_t fd, int32_t events, int32_t timeout_ms) {
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    if (win_is_socket_fd(fd)) {
        SOCKET s = (SOCKET)(uintptr_t)h;
        int64_t deadline = timeout_ms >= 0 ? win_tick_ms() + timeout_ms : 0;
        for (;;) {
            int wait_ms = -1;
            if (timeout_ms >= 0) {
                int64_t left = deadline - win_tick_ms();
                wait_ms = left > 0 ? (int)left : 0;
            }
            WSAPOLLFD pfd;
            pfd.fd = s;
            pfd.events = 0;
            if (events & 1) pfd.events |= POLLIN;
            if (events & 4) pfd.events |= POLLOUT;
            pfd.revents = 0;
            int r = WSAPoll(&pfd, 1, wait_ms);
            if (r > 0) {
                int32_t out = 0;
                if (pfd.revents & POLLIN) out |= 1;
                if (pfd.revents & POLLOUT) out |= 4;
                if (pfd.revents & (POLLERR | POLLNVAL)) out |= 8;
                if (pfd.revents & POLLHUP) out |= 16;
                return out;
            }
            if (r == 0) return 0;
            int e = WSAGetLastError();
            if (e == WSAEINTR) continue;
            return err_ret(e);
        }
    }
    DWORD ft = GetFileType(h);
    int64_t deadline = timeout_ms >= 0 ? win_tick_ms() + timeout_ms : 0;
    for (;;) {
        int32_t out = 0;
        if (events & 1) {
            if (ft == FILE_TYPE_PIPE) {
                DWORD avail = 0;
                if (PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) {
                    if (avail > 0) out |= 1;
                } else {
                    DWORD e = GetLastError();
                    if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) out |= 16 | 8;
                    else out |= 1;
                }
            } else {
                out |= 1;
            }
        }
        if (events & 4) out |= 4;
        if (out != 0) return out;
        if (timeout_ms == 0) return 0;
        if (timeout_ms > 0 && win_tick_ms() >= deadline) return 0;
        Sleep(1);
    }
}

static uint64_t win_filetime_secs(const FILETIME *ft) {
    uint64_t t = ((uint64_t)ft->dwHighDateTime << 32) | (uint64_t)ft->dwLowDateTime;
    const uint64_t epoch = 116444736000000000ULL;
    return t > epoch ? (t - epoch) / 10000000ULL : 0;
}

static uint32_t win_kind(DWORD attrs) {
    if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) return 3;
    if (attrs & FILE_ATTRIBUTE_DIRECTORY) return 2;
    return 1;
}

static int win_stat_handle(HANDLE h, uint8_t *out, size_t n) {
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) return err_ret((int)GetLastError());
    uint32_t kind = win_kind(fi.dwFileAttributes);
    uint64_t size = ((uint64_t)fi.nFileSizeHigh << 32) | (uint64_t)fi.nFileSizeLow;
    uint64_t ino = ((uint64_t)fi.nFileIndexHigh << 32) | (uint64_t)fi.nFileIndexLow;
    return pack_stat(out, n, kind, kind == 2 ? 0700u : 0600u, 0u, fi.nNumberOfLinks,
                     size, (uint64_t)fi.dwVolumeSerialNumber, ino,
                     (int64_t)win_filetime_secs(&fi.ftLastWriteTime));
}

static int win_stat_path(const wchar_t *w, uint8_t *out, size_t n) {
    DWORD attrs = GetFileAttributesW(w);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return err_ret(ENOENT);
        return err_ret((int)e);
    }
    if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) {
        WIN32_FIND_DATAW fd;
        HANDLE fh = FindFirstFileW(w, &fd);
        uint32_t kind = 3u;
        if (fh != INVALID_HANDLE_VALUE) {
            if (fd.dwReserved0 == 0x80000023u /* IO_REPARSE_TAG_AF_UNIX */) kind = 4u;
            FindClose(fh);
        }
        return pack_stat(out, n, kind, 0600u, 0u, 1u, 0, 0, 0, 0);
    }
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) return err_ret((int)GetLastError());
    int rc = win_stat_handle(h, out, n);
    int e = errno;
    CloseHandle(h);
    if (rc < 0) g_err = e;
    return rc;
}

static int win_dir_join(int32_t dirfd, const uint8_t *name, size_t n, wchar_t **out) {
    if (dirfd < 0) return inv_ret();
    char nb[256];
    if (copy_name(name, n, nb, sizeof(nb)) != 0) return -3;
    HANDLE h = win_fd_handle(dirfd);
    if (h == INVALID_HANDLE_VALUE) return err_ret(EINVAL);
    DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (need == 0) return err_ret((int)GetLastError());
    wchar_t *base = malloc(((size_t)need + 2) * sizeof(wchar_t));
    if (!base) return err_ret(ENOMEM);
    DWORD got = GetFinalPathNameByHandleW(h, base, need + 1, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (got == 0 || got > need) {
        int e = got == 0 ? (int)GetLastError() : EINVAL;
        free(base);
        return err_ret(e);
    }
    wchar_t *nw = NULL;
    if (win_utf8_arg(nb, strlen(nb), &nw) != 0) { free(base); return -3; }
    size_t nlen = wcslen(nw);
    wchar_t *full = malloc(((size_t)got + nlen + 3) * sizeof(wchar_t));
    if (!full) { free(nw); free(base); return err_ret(ENOMEM); }
    wcscpy(full, base);
    if (got > 0 && full[got - 1] != L'\\' && full[got - 1] != L'/') wcscat(full, L"\\");
    wcscat(full, nw);
    free(base);
    free(nw);
    *out = full;
    return 0;
}

static int win_open_w(const wchar_t *w, uint32_t flags, uint32_t mode) {
    (void)mode;
    if ((flags & ~255u) != 0) return inv_ret();
    DWORD attrs = GetFileAttributesW(w);
    int exists = attrs != INVALID_FILE_ATTRIBUTES;
    if (exists && (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) { g_err = ELOOP; return -6; }
    if (exists && (attrs & FILE_ATTRIBUTE_DIRECTORY) && !(flags & 64u)) { g_err = EISDIR; return -1; }
    if (!exists && (flags & 64u)) { g_err = ENOENT; return -1; }
    if (flags & 64u) {
        HANDLE h = CreateFileW(w, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, OPEN_EXISTING,
                               FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
        if (h == INVALID_HANDLE_VALUE) return err_ret((int)GetLastError());
        BY_HANDLE_FILE_INFORMATION fi;
        if (GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            CloseHandle(h);
            g_err = ELOOP;
            return -6;
        }
        return win_fd_from_handle(h);
    }
    DWORD acc = flags & 3u;
    DWORD access;
    if (acc == 0) access = GENERIC_READ;
    else if (acc == 1) access = GENERIC_WRITE;
    else if (acc == 2) access = GENERIC_READ | GENERIC_WRITE;
    else return inv_ret();
    DWORD disp;
    if ((flags & 4u) && (flags & 8u)) disp = CREATE_NEW;
    else if ((flags & 4u) && (flags & 16u)) disp = CREATE_ALWAYS;
    else if (flags & 4u) disp = OPEN_ALWAYS;
    else if (flags & 16u) disp = TRUNCATE_EXISTING;
    else disp = OPEN_EXISTING;
    HANDLE h = CreateFileW(w, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, disp, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        int e = (int)GetLastError();
        if (e == ERROR_CANT_ACCESS_FILE || e == ERROR_TOO_MANY_LINKS) { g_err = ELOOP; return -6; }
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return err_ret(ENOENT);
        return err_ret(e);
    }
    BY_HANDLE_FILE_INFORMATION fi;
    if (GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        CloseHandle(h);
        g_err = ELOOP;
        return -6;
    }
    int fd = win_fd_from_handle(h);
    if (fd < 0) return fd;
    if (flags & 32u) (void)_lseeki64(fd, 0, SEEK_END);
    return fd;
}

int32_t ba_fos_last_errno(void) { return g_err; }
uint32_t ba_fos_geteuid(void) { return 0u; }
uint32_t ba_fos_getpid(void) { return (uint32_t)_getpid(); }

int32_t ba_fos_is_pipe_fd(int32_t fd) {
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    if (win_is_socket_fd(fd)) return 1;
    return GetFileType(h) == FILE_TYPE_PIPE ? 1 : 0;
}

int32_t ba_fos_is_tty_fd(int32_t fd) {
    if (fd < 0) return inv_ret();
    return _isatty(fd) ? 1 : 0;
}

int32_t ba_fos_hostname(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    WCHAR wbuf[256];
    DWORD wn = (DWORD)(sizeof(wbuf) / sizeof(wbuf[0]));
    if (!GetComputerNameW(wbuf, &wn)) return err_ret((int)GetLastError());
    char tmp[1024];
    int n = WideCharToMultiByte(CP_UTF8, 0, wbuf, (int)wn, tmp, (int)sizeof(tmp), NULL, NULL);
    if (n < 0) return err_ret(EINVAL);
    if (!out || out_len < (size_t)n) return buf_ret(need_out, (uint64_t)n);
    if (n > 0) memcpy(out, tmp, (size_t)n);
    *need_out = (uint64_t)n;
    return 0;
}

int32_t ba_fos_current_exe(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    DWORD cap = 260u;
    wchar_t *buf = malloc((size_t)cap * sizeof(wchar_t));
    if (!buf) return err_ret(ENOMEM);
    for (;;) {
        DWORD n = GetModuleFileNameW(NULL, buf, cap);
        if (n == 0) {
            DWORD e = GetLastError();
            free(buf);
            return err_ret((int)e);
        }
        if (n < cap) {
            int rc = win_wput_utf8(buf, (size_t)n, out, out_len, need_out);
            free(buf);
            return rc;
        }
        if (cap > 0x7FFFFFFFu) {
            free(buf);
            return err_ret(ENOMEM);
        }
        cap *= 2u;
        wchar_t *next = realloc(buf, (size_t)cap * sizeof(wchar_t));
        if (!next) {
            free(buf);
            return err_ret(ENOMEM);
        }
        buf = next;
    }
}

int32_t ba_fos_current_dir(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    DWORD cap = 260u;
    wchar_t *buf = malloc((size_t)cap * sizeof(wchar_t));
    if (!buf) return err_ret(ENOMEM);
    for (;;) {
        DWORD n = GetCurrentDirectoryW(cap, buf);
        if (n == 0) {
            DWORD e = GetLastError();
            free(buf);
            return err_ret((int)e);
        }
        if (n < cap) {
            int rc = win_wput_utf8(buf, (size_t)n, out, out_len, need_out);
            free(buf);
            return rc;
        }
        if (cap > 0x7FFFFFFEu) {
            free(buf);
            return err_ret(ENOMEM);
        }
        cap = n + 1u;
        wchar_t *next = realloc(buf, (size_t)cap * sizeof(wchar_t));
        if (!next) {
            free(buf);
            return err_ret(ENOMEM);
        }
        buf = next;
    }
}

int32_t ba_fos_canonicalize(const uint8_t *path, size_t n,
                            uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    wchar_t *w = NULL;
    int prc = win_path(path, n, &w);
    if (prc != 0) return prc;
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return err_ret((int)GetLastError());
    DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (need == 0) {
        DWORD e = GetLastError();
        CloseHandle(h);
        return err_ret((int)e);
    }
    wchar_t *wres = malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!wres) {
        CloseHandle(h);
        return err_ret(ENOMEM);
    }
    DWORD got = GetFinalPathNameByHandleW(h, wres, need + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    DWORD got_err = got == 0 ? GetLastError() : 0;
    CloseHandle(h);
    if (got == 0) {
        free(wres);
        return err_ret((int)got_err);
    }
    if (got > need) {
        free(wres);
        return err_ret(EINVAL);
    }
    const wchar_t *wout = wres;
    size_t wlen = (size_t)got;
    if (wlen >= 8u && wcsncmp(wres, L"\\\\?\\UNC\\", 8u) == 0) {
        wres[6] = L'\\';
        wout = wres + 6;
        wlen -= 6u;
    } else if (wlen >= 6u && wcsncmp(wres, L"\\\\?\\", 4u) == 0 && wres[5] == L':') {
        wout = wres + 4;
        wlen -= 4u;
    }
    int rc = win_wput_utf8(wout, wlen, out, out_len, need_out);
    free(wres);
    return rc;
}

int32_t ba_fos_fd_path(int32_t fd, uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (need == 0) return err_ret((int)GetLastError());
    wchar_t *wres = malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!wres) return err_ret(ENOMEM);
    DWORD got = GetFinalPathNameByHandleW(h, wres, need + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    DWORD got_err = got == 0 ? GetLastError() : 0;
    if (got == 0) {
        free(wres);
        return err_ret((int)got_err);
    }
    if (got > need) {
        free(wres);
        return err_ret(EINVAL);
    }
    const wchar_t *wout = wres;
    size_t wlen = (size_t)got;
    if (wlen >= 8u && wcsncmp(wres, L"\\\\?\\UNC\\", 8u) == 0) {
        wres[6] = L'\\';
        wout = wres + 6;
        wlen -= 6u;
    } else if (wlen >= 6u && wcsncmp(wres, L"\\\\?\\", 4u) == 0 && wres[5] == L':') {
        wout = wres + 4;
        wlen -= 4u;
    }
    int rc = win_wput_utf8(wout, wlen, out, out_len, need_out);
    free(wres);
    return rc;
}

int32_t ba_fos_fd_read(int32_t fd, uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    int pr = win_poll_fd(fd, 1, timeout_ms);
    if (pr == -2) return -2;
    if (pr < 0) return -1;
    if (pr == 0) return -2;
    if (win_is_socket_fd(fd)) {
        SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd);
        int r = recv(s, (char *)buf, len > 0x7fffffff ? 0x7fffffff : (int)len, 0);
        if (r == SOCKET_ERROR) {
            int e = WSAGetLastError();
            if (e == WSAEWOULDBLOCK) return -2;
            return err_ret(e);
        }
        *out_n = (uint64_t)r;
        return 0;
    }
    DWORD got = 0;
    DWORD want = len > 0xffffffffULL ? 0xffffffffu : (DWORD)len;
    if (!ReadFile(win_fd_handle(fd), buf, want, &got, NULL)) {
        DWORD e = GetLastError();
        if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF || e == ERROR_PIPE_NOT_CONNECTED) return 0;
        return err_ret((int)e);
    }
    *out_n = (uint64_t)got;
    return 0;
}

int32_t ba_fos_fd_write(int32_t fd, const uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    int pr = win_poll_fd(fd, 4, timeout_ms);
    if (pr == -2) return -2;
    if (pr < 0) return -1;
    if (pr == 0) return -2;
    if (win_is_socket_fd(fd)) {
        SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd);
        int r = send(s, (const char *)buf, len > 0x7fffffff ? 0x7fffffff : (int)len, 0);
        if (r == SOCKET_ERROR) {
            int e = WSAGetLastError();
            if (e == WSAEWOULDBLOCK) return -2;
            return err_ret(e);
        }
        if (r == 0) return -5;
        *out_n = (uint64_t)r;
        return 0;
    }
    DWORD wrote = 0;
    DWORD want = len > 0xffffffffULL ? 0xffffffffu : (DWORD)len;
    if (!WriteFile(win_fd_handle(fd), buf, want, &wrote, NULL)) return err_ret((int)GetLastError());
    if (wrote == 0) return -5;
    *out_n = (uint64_t)wrote;
    return 0;
}

int32_t ba_fos_fd_poll(int32_t fd, int32_t events, int32_t timeout_ms) {
    if (fd < 0 || events == 0 || (events & ~(1 | 4)) != 0) return inv_ret();
    return win_poll_fd(fd, events, timeout_ms);
}

int32_t ba_fos_fd_shutdown(int32_t fd, int32_t how) {
    if (fd < 0 || how < 0 || how > 2) return inv_ret();
    if (!win_is_socket_fd(fd)) return err_ret(EINVAL);
    SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd);
    int h = how == 0 ? SD_RECEIVE : (how == 1 ? SD_SEND : SD_BOTH);
    if (shutdown(s, h) == SOCKET_ERROR) return err_ret(WSAGetLastError());
    return 0;
}

int32_t ba_fos_fd_close(int32_t fd) {
    if (fd < 0) return inv_ret();
    if (win_is_socket_fd(fd)) {
        SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd);
        if (closesocket(s) == SOCKET_ERROR) return err_ret(WSAGetLastError());
        return 0;
    }
    if (win_fd_handle(fd) == INVALID_HANDLE_VALUE) {
        g_err = EBADF;
        return -1;
    }
    if (_close(fd) != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_unix_listen(const uint8_t *path, size_t n, uint32_t mode, int32_t backlog, int32_t unlink_first) {
    (void)mode;
    if (backlog < 0) return inv_ret();
    if (!path || n == 0 || n >= sizeof(((struct sockaddr_un *)0)->sun_path)) return inv_ret();
    if (memchr(path, 0, n) != NULL) return inv_ret();
    if (win_sock_ready() != 0) return -1;
    wchar_t *wp = NULL;
    if (win_path(path, n, &wp) != 0) return -3;
    if (unlink_first) {
        DWORD attrs = GetFileAttributesW(wp);
        if (attrs != INVALID_FILE_ATTRIBUTES) {
            if (attrs & FILE_ATTRIBUTE_DIRECTORY) { free(wp); g_err = EEXIST; return -6; }
            (void)DeleteFileW(wp);
        }
    }
    free(wp);
    SOCKET s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return err_ret(WSAGetLastError());
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    for (size_t i = 0; i < n; i++) sun.sun_path[i] = path[i] == '/' ? '\\' : (char)path[i];
    sun.sun_path[n] = 0;
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1);
    if (bind(s, (struct sockaddr *)&sun, alen) == SOCKET_ERROR) {
        int e = WSAGetLastError(); closesocket(s); return err_ret(e);
    }
    if (listen(s, backlog) == SOCKET_ERROR) {
        int e = WSAGetLastError(); closesocket(s); return err_ret(e);
    }
    return win_fd_from_handle((HANDLE)(uintptr_t)s);
}

int32_t ba_fos_unix_accept(int32_t listen_fd, int32_t timeout_ms) {
    if (listen_fd < 0 || !win_is_socket_fd(listen_fd)) return inv_ret();
    int pr = win_poll_fd(listen_fd, 1, timeout_ms);
    if (pr == 0) return -2;
    if (pr < 0) return -1;
    SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(listen_fd);
    SOCKET a = accept(s, NULL, NULL);
    if (a == INVALID_SOCKET) return err_ret(WSAGetLastError());
    return win_fd_from_handle((HANDLE)(uintptr_t)a);
}

int32_t ba_fos_unix_connect(const uint8_t *path, size_t n, int32_t timeout_ms) {
    if (!path || n == 0 || n >= sizeof(((struct sockaddr_un *)0)->sun_path)) return inv_ret();
    if (memchr(path, 0, n) != NULL) return inv_ret();
    if (win_sock_ready() != 0) return -1;
    SOCKET s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return err_ret(WSAGetLastError());
    struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun));
    sun.sun_family = AF_UNIX;
    for (size_t i = 0; i < n; i++) sun.sun_path[i] = path[i] == '/' ? '\\' : (char)path[i];
    sun.sun_path[n] = 0;
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1);
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    int rc = connect(s, (struct sockaddr *)&sun, alen);
    if (rc == SOCKET_ERROR) {
        int e = WSAGetLastError();
        if (e != WSAEWOULDBLOCK && e != WSAEINPROGRESS) { closesocket(s); return err_ret(e); }
        int fd = win_fd_from_handle((HANDLE)(uintptr_t)s);
        if (fd < 0) return fd;
        int pr = win_poll_fd(fd, 4, timeout_ms);
        if (pr == 0) { (void)ba_fos_fd_close(fd); return -2; }
        if (pr < 0) { (void)ba_fos_fd_close(fd); return -1; }
        int soerr = 0, sl = (int)sizeof(soerr);
        if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&soerr, &sl) == SOCKET_ERROR) {
            int se = WSAGetLastError(); (void)ba_fos_fd_close(fd); return err_ret(se);
        }
        if (soerr != 0) { (void)ba_fos_fd_close(fd); return err_ret(soerr); }
        nb = 0;
        ioctlsocket(s, FIONBIO, &nb);
        return fd;
    }
    nb = 0;
    ioctlsocket(s, FIONBIO, &nb);
    return win_fd_from_handle((HANDLE)(uintptr_t)s);
}

int32_t ba_fos_unix_peer(int32_t fd, uint32_t *out_uid, uint32_t *out_pid) {
    if (fd < 0 || !out_uid || !out_pid) return inv_ret();
    *out_uid = 0u;
    *out_pid = 0u;
    return 0;
}

int32_t ba_fos_abstract_guard(const uint8_t *name, size_t n) {
    (void)name; (void)n;
    g_err = ENOTSUP;
    return -7;
}

int32_t ba_fos_disk_free(const uint8_t *path, size_t n, uint64_t *out_free, uint64_t *out_total) {
    if (!out_free || !out_total) return inv_ret();
    wchar_t *w = NULL;
    if (win_path(path, n, &w) != 0) return -3;
    ULARGE_INTEGER avail, total;
    if (!GetDiskFreeSpaceExW(w, &avail, &total, NULL)) {
        int e = (int)GetLastError(); free(w); return err_ret(e);
    }
    free(w);
    *out_free = (uint64_t)avail.QuadPart;
    *out_total = (uint64_t)total.QuadPart;
    return 0;
}

int32_t ba_fos_is_local_fs(const uint8_t *path, size_t n) {
    wchar_t *w = NULL;
    if (win_path(path, n, &w) != 0) return -3;
    const wchar_t *p = w;
    if (wcsncmp(p, L"\\\\?\\", 4) == 0) p += 4;
    if (p[0] == L'\\' && p[1] == L'\\') { free(w); return 0; }
    if (!(p[0] && p[1] == L':' && (p[2] == L'\\' || p[2] == L'/') && p[3] == 0)) {
        if (!(p[0] && p[1] == L':' && (p[2] == L'\\' || p[2] == L'/') && p[3] != 0)) {
            free(w); return inv_ret();
        }
    }
    wchar_t root[4] = {p[0], L':', L'\\', 0};
    UINT kind = GetDriveTypeW(root);
    free(w);
    if (kind == DRIVE_REMOTE) return 0;
    if (kind == DRIVE_UNKNOWN || kind == DRIVE_NO_ROOT_DIR) return err_ret(EINVAL);
    return 1;
}

int32_t ba_fos_open_nofollow(const uint8_t *path, size_t n, uint32_t flags, uint32_t mode) {
    wchar_t *w = NULL;
    if (win_path(path, n, &w) != 0) return -3;
    int fd = win_open_w(w, flags, mode);
    free(w);
    return fd;
}

int32_t ba_fos_open_dir_anchored(const uint8_t *abs_path, size_t n, int32_t create_last, uint32_t mode) {
    (void)mode;
    wchar_t *w = NULL;
    if (win_path(abs_path, n, &w) != 0) return -3;
    const wchar_t *wp = w;
    if (wcsncmp(wp, L"\\\\?\\", 4) == 0 && wp[4] && wp[5] == L':') wp += 4;
    if (!(wp[0] && wp[1] == L':' && (wp[2] == L'\\' || wp[2] == L'/'))) {
        free(w); return inv_ret();
    }
    wchar_t cur[4096];
    size_t clen = 0;
    cur[clen++] = wp[0];
    cur[clen++] = L':';
    cur[clen++] = L'\\';
    cur[clen] = 0;
    const wchar_t *p = wp + 3;
    while (*p == L'\\' || *p == L'/') p++;
    while (*p) {
        const wchar_t *slash = p;
        while (*slash && *slash != L'\\' && *slash != L'/') slash++;
        size_t plen = (size_t)(slash - p);
        if (plen >= 256) { free(w); return inv_ret(); }
        if ((plen == 1 && p[0] == L'.') || (plen == 2 && p[0] == L'.' && p[1] == L'.')) {
            free(w); return inv_ret();
        }
        const wchar_t *next = slash;
        while (*next == L'\\' || *next == L'/') next++;
        int last = *next == 0;
        if (clen + plen + 2 >= 4096) { free(w); g_err = ENAMETOOLONG; return -3; }
        wmemcpy(cur + clen, p, plen);
        clen += plen;
        cur[clen] = 0;
        DWORD attrs = GetFileAttributesW(cur);
        if (attrs == INVALID_FILE_ATTRIBUTES) {
            DWORD e = GetLastError();
            if (last && create_last && (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND)) {
                if (!CreateDirectoryW(cur, NULL)) {
                    DWORD ce = GetLastError();
                    if (ce != ERROR_ALREADY_EXISTS) { free(w); return err_ret((int)ce); }
                }
                attrs = GetFileAttributesW(cur);
            } else {
                free(w);
                return err_ret(e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? ENOENT : (int)e);
            }
        }
        if (attrs == INVALID_FILE_ATTRIBUTES) { free(w); return err_ret(ENOENT); }
        if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) { free(w); g_err = ELOOP; return -6; }
        if (!(attrs & FILE_ATTRIBUTE_DIRECTORY)) { free(w); return err_ret(ENOTDIR); }
        if (*slash) {
            cur[clen++] = L'\\';
            cur[clen] = 0;
        }
        if (*slash == 0) break;
        p = next;
    }
    free(w);
    HANDLE h = CreateFileW(cur, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) return err_ret((int)GetLastError());
    return win_fd_from_handle(h);
}

int32_t ba_fos_openat_nofollow(int32_t dirfd, const uint8_t *name, size_t n, uint32_t flags, uint32_t mode) {
    wchar_t *full = NULL;
    if (win_dir_join(dirfd, name, n, &full) != 0) return -3;
    int fd = win_open_w(full, flags, mode);
    free(full);
    return fd;
}

int32_t ba_fos_mkdirat(int32_t dirfd, const uint8_t *name, size_t n, uint32_t mode) {
    (void)mode;
    wchar_t *full = NULL;
    if (win_dir_join(dirfd, name, n, &full) != 0) return -3;
    if (CreateDirectoryW(full, NULL)) { free(full); return 0; }
    DWORD e = GetLastError();
    if (e == ERROR_ALREADY_EXISTS) {
        DWORD attrs = GetFileAttributesW(full);
        free(full);
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) &&
            !(attrs & FILE_ATTRIBUTE_REPARSE_POINT))
            return 1;
        return err_ret(EEXIST);
    }
    free(full);
    return err_ret((int)e);
}

int32_t ba_fos_renameat(int32_t dirfd, const uint8_t *old_name, size_t old_n,
                        const uint8_t *new_name, size_t new_n) {
    wchar_t *oldp = NULL, *newp = NULL;
    if (win_dir_join(dirfd, old_name, old_n, &oldp) != 0) return -3;
    if (win_dir_join(dirfd, new_name, new_n, &newp) != 0) { free(oldp); return -3; }
    BOOL ok = MoveFileExW(oldp, newp, MOVEFILE_REPLACE_EXISTING);
    int e = (int)GetLastError();
    free(oldp);
    free(newp);
    if (!ok) return err_ret(e);
    return 0;
}

int32_t ba_fos_unlinkat(int32_t dirfd, const uint8_t *name, size_t n, int32_t is_dir) {
    wchar_t *full = NULL;
    if (win_dir_join(dirfd, name, n, &full) != 0) return -3;
    BOOL ok = is_dir ? RemoveDirectoryW(full) : DeleteFileW(full);
    int e = (int)GetLastError();
    free(full);
    if (!ok) return err_ret(e);
    return 0;
}

int32_t ba_fos_fstat(int32_t fd, uint8_t *out, size_t n) {
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    return win_stat_handle(h, out, n);
}

int32_t ba_fos_lstat(const uint8_t *path, size_t n, uint8_t *out, size_t out_len) {
    wchar_t *w = NULL;
    if (win_path(path, n, &w) != 0) return -3;
    int rc = win_stat_path(w, out, out_len);
    free(w);
    return rc;
}

int32_t ba_fos_fstatat_nofollow(int32_t dirfd, const uint8_t *name, size_t n,
                                uint8_t *out, size_t out_len) {
    wchar_t *full = NULL;
    if (win_dir_join(dirfd, name, n, &full) != 0) return -3;
    int rc = win_stat_path(full, out, out_len);
    free(full);
    return rc;
}

int32_t ba_fos_fchmod(int32_t fd, uint32_t mode) {
    (void)fd; (void)mode;
    g_err = ENOTSUP;
    return -7;
}

int32_t ba_fos_fsync(int32_t fd, int32_t allow_unsup) {
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    if (FlushFileBuffers(h)) return 0;
    DWORD e = GetLastError();
    if (e == ERROR_ACCESS_DENIED || e == ERROR_INVALID_HANDLE || e == ERROR_NOT_SUPPORTED) {
        BY_HANDLE_FILE_INFORMATION fi;
        if (GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
            return 0;
    }
    if (allow_unsup && (e == ERROR_INVALID_HANDLE || e == ERROR_NOT_SUPPORTED ||
                        e == ERROR_WRITE_PROTECT || e == ERROR_ACCESS_DENIED))
        return 0;
    return err_ret((int)e);
}

int32_t ba_fos_ftruncate(int32_t fd, uint64_t len) {
    if (len > 0x7fffffffffffffffULL) return inv_ret();
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)len;
    if (!SetFilePointerEx(h, li, NULL, FILE_BEGIN)) return err_ret((int)GetLastError());
    if (!SetEndOfFile(h)) return err_ret((int)GetLastError());
    return 0;
}

int32_t ba_fos_pread(int32_t fd, uint8_t *buf, size_t len, uint64_t off, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    DWORD want = len > 0xffffffffULL ? 0xffffffffu : (DWORD)len;
    DWORD got = 0;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(off & 0xffffffffULL);
    ov.OffsetHigh = (DWORD)(off >> 32);
    if (!ReadFile(h, buf, want, &got, &ov)) {
        DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) return 0;
        return err_ret((int)e);
    }
    *out_n = (uint64_t)got;
    return 0;
}

int32_t ba_fos_pwrite(int32_t fd, const uint8_t *buf, size_t len, uint64_t off, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret();
    if (len == 0) return 0;
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    DWORD want = len > 0xffffffffULL ? 0xffffffffu : (DWORD)len;
    DWORD wrote = 0;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = (DWORD)(off & 0xffffffffULL);
    ov.OffsetHigh = (DWORD)(off >> 32);
    if (!WriteFile(h, buf, want, &wrote, &ov)) return err_ret((int)GetLastError());
    *out_n = (uint64_t)wrote;
    return 0;
}

int32_t ba_fos_flock(int32_t fd, int32_t mode) {
    if (fd < 0 || mode < 0 || mode > 4) return inv_ret();
    HANDLE h = win_fd_handle(fd);
    if (h == INVALID_HANDLE_VALUE) return inv_ret();
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = 0x40000000u;
    if (mode == 0) {
        if (!UnlockFileEx(h, 0, 1, 0, &ov)) return err_ret((int)GetLastError());
        return 0;
    }
    DWORD flags = 0;
    if (mode == 2 || mode == 4) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (mode == 3 || mode == 4) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    if (!LockFileEx(h, flags, 0, 1, 0, &ov)) {
        DWORD e = GetLastError();
        if (e == ERROR_LOCK_VIOLATION) { g_err = EWOULDBLOCK; return -2; }
        return err_ret((int)e);
    }
    return 0;
}

int32_t ba_fos_sync_dir(const uint8_t *path, size_t n) {
    wchar_t *w = NULL;
    if (win_path(path, n, &w) != 0) return -3;
    free(w);
    return 0;
}

int32_t ba_fos_chmod_path(const uint8_t *path, size_t n, uint32_t mode) {
    (void)path; (void)n; (void)mode;
    g_err = ENOTSUP;
    return -7;
}

int32_t ba_fos_dpapi(int32_t protect, const uint8_t *in, size_t in_len,
                     uint8_t *out, size_t out_len, uint64_t *out_len_io) {
    if (!out_len_io) return inv_ret();
    if (!in && in_len > 0) return inv_ret();
    if (in_len > 0xffffffffULL) return inv_ret();
    DATA_BLOB input;
    input.cbData = (DWORD)in_len;
    input.pbData = (BYTE *)(uintptr_t)in;
    DATA_BLOB result;
    memset(&result, 0, sizeof(result));
    BOOL ok;
    if (protect) {
        ok = CryptProtectData(&input, NULL, NULL, NULL, NULL, CRYPTPROTECT_UI_FORBIDDEN, &result);
    } else {
        ok = CryptUnprotectData(&input, NULL, NULL, NULL, NULL, CRYPTPROTECT_UI_FORBIDDEN, &result);
    }
    if (!ok) return err_ret((int)GetLastError());
    if (!out || out_len < (size_t)result.cbData) {
        uint64_t need = (uint64_t)result.cbData;
        if (result.pbData) LocalFree(result.pbData);
        return buf_ret(out_len_io, need);
    }
    if (result.cbData > 0 && result.pbData) memcpy(out, result.pbData, result.cbData);
    *out_len_io = (uint64_t)result.cbData;
    if (result.pbData) LocalFree(result.pbData);
    return 0;
}

typedef struct win_job_slot {
    DWORD pid;
    HANDLE job;
    HANDLE proc;
} win_job_slot;

static win_job_slot g_win_jobs[128];
static SRWLOCK g_win_jobs_lock = SRWLOCK_INIT;

static int win_env_block(const uint8_t *env_bsl, size_t env_len, int exact, wchar_t **out) {
    *out = NULL;
    bsl_strs g;
    if (parse_bsl(env_bsl, env_len, &g) != 0) { bsl_free(&g); return -3; }
    if (!exact && g.n == 0) { bsl_free(&g); return 0; }
    size_t total = 0;
    for (size_t i = 0; i < g.n; i++) {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, g.v[i], -1, NULL, 0);
        if (wlen <= 0) { bsl_free(&g); return -3; }
        total += (size_t)wlen;
    }
    wchar_t *blk = malloc((total + 2) * sizeof(wchar_t));
    if (!blk) { bsl_free(&g); return err_ret(ENOMEM); }
    size_t at = 0;
    for (size_t i = 0; i < g.n; i++) {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, g.v[i], -1, NULL, 0);
        MultiByteToWideChar(CP_UTF8, 0, g.v[i], -1, blk + at, wlen);
        at += (size_t)wlen;
    }
    blk[at++] = 0;
    blk[at] = 0;
    *out = blk;
    bsl_free(&g);
    return 1;
}

static int win_append_arg(const char *arg, wchar_t **line, size_t *len, size_t *cap) {
    wchar_t *w = NULL;
    if (win_utf8_arg(arg, strlen(arg), &w) != 0) return -3;
    size_t wn = wcslen(w);
    size_t need = wn * 2 + 8;
    if (*len + need > *cap) {
        size_t nc = *cap ? *cap : 256;
        while (nc < *len + need) nc *= 2;
        wchar_t *nb = realloc(*line, nc * sizeof(wchar_t));
        if (!nb) { free(w); return err_ret(ENOMEM); }
        *line = nb;
        *cap = nc;
    }
    (*line)[(*len)++] = L'"';
    size_t bs = 0;
    for (size_t i = 0; i < wn; i++) {
        wchar_t ch = w[i];
        if (ch == L'\\') {
            bs++;
        } else if (ch == L'"') {
            for (size_t k = 0; k < bs * 2 + 1; k++) (*line)[(*len)++] = L'\\';
            bs = 0;
            (*line)[(*len)++] = L'"';
        } else {
            for (size_t k = 0; k < bs; k++) (*line)[(*len)++] = L'\\';
            bs = 0;
            (*line)[(*len)++] = ch;
        }
    }
    for (size_t k = 0; k < bs * 2; k++) (*line)[(*len)++] = L'\\';
    (*line)[(*len)++] = L'"';
    (*line)[(*len)++] = L' ';
    (*line)[*len] = 0;
    free(w);
    return 0;
}

int32_t ba_fos_spawn(const uint8_t *argv_bsl, size_t argv_len,
                     const uint8_t *env_bsl, size_t env_len,
                     const uint8_t *cwd, size_t cwd_len, uint32_t flags,
                     uint64_t *out_pid, int32_t *out_in, int32_t *out_out, int32_t *out_err) {
    if (!out_pid || !out_in || !out_out || !out_err) return inv_ret();
    *out_pid = 0; *out_in = -1; *out_out = -1; *out_err = -1;
    bsl_strs argv;
    if (parse_bsl(argv_bsl, argv_len, &argv) != 0) { bsl_free(&argv); return -3; }
    if (argv.n == 0) { bsl_free(&argv); return inv_ret(); }
    wchar_t *cmd = NULL;
    size_t clen = 0, ccap = 0;
    wchar_t *app = NULL;
    wchar_t *cwdw = NULL;
    wchar_t *envw = NULL;
    HANDLE child_in = INVALID_HANDLE_VALUE, child_out = INVALID_HANDLE_VALUE,
           child_err = INVALID_HANDLE_VALUE;
    HANDLE par_in = INVALID_HANDLE_VALUE, par_out = INVALID_HANDLE_VALUE,
           par_err = INVALID_HANDLE_VALUE;
    HANDLE job = NULL;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi));
    int started = 0;
    int fail_err = 0;
    int fd_in = -1, fd_out = -1, fd_err = -1;
    for (size_t i = 0; i < argv.n; i++) {
        if (win_append_arg(argv.v[i], &cmd, &clen, &ccap) != 0) { fail_err = EINVAL; goto wcleanup; }
    }
    if (win_utf8_arg(argv.v[0], strlen(argv.v[0]), &app) != 0) { fail_err = EINVAL; goto wcleanup; }
    if (cwd_len > 0 && win_path(cwd, cwd_len, &cwdw) != 0) { fail_err = EINVAL; goto wcleanup; }
    int envkind = win_env_block(env_bsl, env_len, (flags & 1u) != 0, &envw);
    if (envkind < 0) { fail_err = EINVAL; goto wcleanup; }
    SECURITY_ATTRIBUTES sa;
    sa.nLength = (DWORD)sizeof(sa);
    sa.lpSecurityDescriptor = NULL;
    sa.bInheritHandle = TRUE;
    if (flags & 8u) {
        HANDLE r, w;
        if (!CreatePipe(&r, &w, &sa, 0)) { fail_err = (int)GetLastError(); goto wcleanup; }
        child_in = r;
        par_in = w;
        SetHandleInformation(w, HANDLE_FLAG_INHERIT, 0);
    } else if (flags & 64u) {
        child_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_in == INVALID_HANDLE_VALUE) { fail_err = (int)GetLastError(); goto wcleanup; }
    }
    if (flags & 16u) {
        HANDLE r, w;
        if (!CreatePipe(&r, &w, &sa, 0)) { fail_err = (int)GetLastError(); goto wcleanup; }
        child_out = w;
        par_out = r;
        SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);
    } else if (flags & 128u) {
        child_out = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_out == INVALID_HANDLE_VALUE) { fail_err = (int)GetLastError(); goto wcleanup; }
    }
    if (flags & 32u) {
        HANDLE r, w;
        if (!CreatePipe(&r, &w, &sa, 0)) { fail_err = (int)GetLastError(); goto wcleanup; }
        child_err = w;
        par_err = r;
        SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);
    } else if (flags & 256u) {
        child_err = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_err == INVALID_HANDLE_VALUE) { fail_err = (int)GetLastError(); goto wcleanup; }
    }
    HANDLE si_in = child_in != INVALID_HANDLE_VALUE ? child_in : GetStdHandle(STD_INPUT_HANDLE);
    HANDLE si_out = child_out != INVALID_HANDLE_VALUE ? child_out : GetStdHandle(STD_OUTPUT_HANDLE);
    HANDLE si_err = child_err != INVALID_HANDLE_VALUE ? child_err : GetStdHandle(STD_ERROR_HANDLE);
    DWORD creation = 0;
    if (envw) creation |= CREATE_UNICODE_ENVIRONMENT;
    if (flags & 2u) creation |= CREATE_NO_WINDOW;
    if (flags & 4u) creation |= DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
    BOOL ok = FALSE;
    int spawn_err = 0;
    if (flags & 1024u) {
        HANDLE cand[3] = {si_in, si_out, si_err};
        HANDLE inherit_list[3];
        DWORD n_inherit = 0;
        for (int i = 0; i < 3; i++) {
            HANDLE h = cand[i];
            if (h == NULL || h == INVALID_HANDLE_VALUE) continue;
            DWORD hflags = 0;
            if (!GetHandleInformation(h, &hflags) || (hflags & HANDLE_FLAG_INHERIT) == 0) continue;
            int dup = 0;
            for (DWORD k = 0; k < n_inherit; k++) {
                if (inherit_list[k] == h) { dup = 1; break; }
            }
            if (!dup && n_inherit < 3) inherit_list[n_inherit++] = h;
        }
        if (n_inherit == 0) {
            STARTUPINFOW si;
            memset(&si, 0, sizeof(si));
            si.cb = (DWORD)sizeof(si);
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdInput = si_in;
            si.hStdOutput = si_out;
            si.hStdError = si_err;
            ok = CreateProcessW(app, cmd, NULL, NULL, FALSE, creation, envw, cwdw, &si, &pi);
            if (!ok) spawn_err = (int)GetLastError();
        } else {
            STARTUPINFOEXW six;
            memset(&six, 0, sizeof(six));
            six.StartupInfo.cb = (DWORD)sizeof(STARTUPINFOEXW);
            six.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            six.StartupInfo.hStdInput = si_in;
            six.StartupInfo.hStdOutput = si_out;
            six.StartupInfo.hStdError = si_err;
            SIZE_T attr_size = 0;
            (void)InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
            LPPROC_THREAD_ATTRIBUTE_LIST attrs =
                (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size ? attr_size : 1);
            if (!attrs) {
                spawn_err = ERROR_NOT_ENOUGH_MEMORY;
            } else {
                if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size)) {
                    spawn_err = (int)GetLastError();
                } else {
                    if (!UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                                   inherit_list,
                                                   (SIZE_T)n_inherit * sizeof(HANDLE),
                                                   NULL, NULL)) {
                        spawn_err = (int)GetLastError();
                    } else {
                        six.lpAttributeList = attrs;
                        ok = CreateProcessW(app, cmd, NULL, NULL, TRUE,
                                            creation | EXTENDED_STARTUPINFO_PRESENT,
                                            envw, cwdw, &six.StartupInfo, &pi);
                        if (!ok) spawn_err = (int)GetLastError();
                    }
                    DeleteProcThreadAttributeList(attrs);
                }
                free(attrs);
            }
        }
    } else {
        STARTUPINFOW si;
        memset(&si, 0, sizeof(si));
        si.cb = (DWORD)sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = si_in;
        si.hStdOutput = si_out;
        si.hStdError = si_err;
        ok = CreateProcessW(app, cmd, NULL, NULL, TRUE, creation, envw, cwdw, &si, &pi);
        if (!ok) spawn_err = (int)GetLastError();
    }
    if (!ok) { fail_err = spawn_err ? spawn_err : (int)GetLastError(); goto wcleanup; }
    started = 1;
    if (child_in != INVALID_HANDLE_VALUE) { CloseHandle(child_in); child_in = INVALID_HANDLE_VALUE; }
    if (child_out != INVALID_HANDLE_VALUE) { CloseHandle(child_out); child_out = INVALID_HANDLE_VALUE; }
    if (child_err != INVALID_HANDLE_VALUE) { CloseHandle(child_err); child_err = INVALID_HANDLE_VALUE; }
    if ((flags & 2u) && !(flags & 4u)) {
        job = CreateJobObjectW(NULL, NULL);
        if (!job) { fail_err = (int)GetLastError(); goto wcleanup; }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
        memset(&jeli, 0, sizeof(jeli));
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, (DWORD)sizeof(jeli))) {
            fail_err = (int)GetLastError();
            goto wcleanup;
        }
        if (!AssignProcessToJobObject(job, pi.hProcess)) {
            fail_err = (int)GetLastError();
            goto wcleanup;
        }
    }
    if (par_in != INVALID_HANDLE_VALUE) {
        HANDLE h = par_in;
        par_in = INVALID_HANDLE_VALUE;
        fd_in = win_fd_from_handle(h);
        if (fd_in < 0) { fail_err = EINVAL; goto wcleanup; }
    }
    if (par_out != INVALID_HANDLE_VALUE) {
        HANDLE h = par_out;
        par_out = INVALID_HANDLE_VALUE;
        fd_out = win_fd_from_handle(h);
        if (fd_out < 0) { fail_err = EINVAL; goto wcleanup; }
    }
    if (par_err != INVALID_HANDLE_VALUE) {
        HANDLE h = par_err;
        par_err = INVALID_HANDLE_VALUE;
        fd_err = win_fd_from_handle(h);
        if (fd_err < 0) { fail_err = EINVAL; goto wcleanup; }
    }
    HANDLE keep_proc = (flags & 4u) ? NULL : pi.hProcess;
    if (job || keep_proc) {
        int stored = 0;
        AcquireSRWLockExclusive(&g_win_jobs_lock);
        for (int i = 0; i < 128; i++) {
            if (g_win_jobs[i].job == NULL && g_win_jobs[i].proc == NULL) {
                g_win_jobs[i].pid = pi.dwProcessId;
                g_win_jobs[i].job = job;
                g_win_jobs[i].proc = keep_proc;
                job = NULL;
                keep_proc = NULL;
                stored = 1;
                break;
            }
        }
        ReleaseSRWLockExclusive(&g_win_jobs_lock);
        if (!stored && job) { fail_err = ENOSPC; goto wcleanup; }
    }
    *out_pid = (uint64_t)pi.dwProcessId;
    *out_in = fd_in;
    *out_out = fd_out;
    *out_err = fd_err;
    fd_in = -1; fd_out = -1; fd_err = -1;
    CloseHandle(pi.hThread);
    if ((flags & 4u) || keep_proc != NULL) CloseHandle(pi.hProcess);
    free(cmd);
    free(app);
    free(cwdw);
    free(envw);
    bsl_free(&argv);
    return 0;

wcleanup:
    if (started) {
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    if (job) CloseHandle(job);
    if (child_in != INVALID_HANDLE_VALUE) CloseHandle(child_in);
    if (child_out != INVALID_HANDLE_VALUE) CloseHandle(child_out);
    if (child_err != INVALID_HANDLE_VALUE) CloseHandle(child_err);
    if (par_in != INVALID_HANDLE_VALUE) CloseHandle(par_in);
    if (par_out != INVALID_HANDLE_VALUE) CloseHandle(par_out);
    if (par_err != INVALID_HANDLE_VALUE) CloseHandle(par_err);
    if (fd_in >= 0) (void)ba_fos_fd_close(fd_in);
    if (fd_out >= 0) (void)ba_fos_fd_close(fd_out);
    if (fd_err >= 0) (void)ba_fos_fd_close(fd_err);
    free(cmd);
    free(app);
    free(cwdw);
    free(envw);
    bsl_free(&argv);
    return err_ret(fail_err ? fail_err : EINVAL);
}

int32_t ba_fos_kill_pg(uint64_t pid, int32_t sig) {
    if (pid == 0 || pid > 0xffffffffULL || sig < 0) return inv_ret();
    DWORD target = (DWORD)pid;
    DWORD code = (DWORD)(127 + sig);
    AcquireSRWLockExclusive(&g_win_jobs_lock);
    for (int i = 0; i < 128; i++) {
        if (g_win_jobs[i].job != NULL && g_win_jobs[i].pid == target) {
            HANDLE job = g_win_jobs[i].job;
            ReleaseSRWLockExclusive(&g_win_jobs_lock);
            if (!TerminateJobObject(job, code)) return err_ret((int)GetLastError());
            return 0;
        }
    }
    ReleaseSRWLockExclusive(&g_win_jobs_lock);
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, target);
    if (!h) return err_ret((int)GetLastError());
    BOOL ok = TerminateProcess(h, code);
    int e = (int)GetLastError();
    CloseHandle(h);
    if (!ok) return err_ret(e);
    return 0;
}

int32_t ba_fos_wait_pid(uint64_t pid, int32_t timeout_ms, int32_t *out_code, int32_t *out_sig) {
    if (pid == 0 || pid > 0xffffffffULL) return inv_ret();
    DWORD target = (DWORD)pid;
    HANDLE h = NULL;
    int owned_open = 0;
    AcquireSRWLockExclusive(&g_win_jobs_lock);
    for (int i = 0; i < 128; i++) {
        if (g_win_jobs[i].proc != NULL && g_win_jobs[i].pid == target) {
            h = g_win_jobs[i].proc;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_win_jobs_lock);
    if (!h) {
        h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, target);
        if (!h) return err_ret((int)GetLastError());
        owned_open = 1;
    }
    DWORD wait = timeout_ms < 0 ? INFINITE : (DWORD)timeout_ms;
    DWORD wr = WaitForSingleObject(h, wait);
    if (wr == WAIT_TIMEOUT) {
        if (owned_open) CloseHandle(h);
        return -2;
    }
    DWORD code = 0;
    int err = 0;
    if (wr != WAIT_OBJECT_0) {
        err = (int)GetLastError();
    } else if (!GetExitCodeProcess(h, &code)) {
        err = (int)GetLastError();
    }
    if (owned_open) CloseHandle(h);
    HANDLE rel_job = NULL, rel_proc = NULL;
    AcquireSRWLockExclusive(&g_win_jobs_lock);
    for (int i = 0; i < 128; i++) {
        if ((g_win_jobs[i].job != NULL || g_win_jobs[i].proc != NULL) && g_win_jobs[i].pid == target) {
            rel_job = g_win_jobs[i].job;
            rel_proc = g_win_jobs[i].proc;
            g_win_jobs[i].job = NULL;
            g_win_jobs[i].proc = NULL;
            g_win_jobs[i].pid = 0;
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_win_jobs_lock);
    if (rel_proc) CloseHandle(rel_proc);
    if (rel_job) CloseHandle(rel_job);
    if (err != 0) return err_ret(err);
    if (out_code) *out_code = (int32_t)code;
    if (out_sig) *out_sig = 0;
    return 0;
}

int32_t ba_fos_exec_replace(const uint8_t *argv_bsl, size_t argv_len) {
    (void)argv_bsl; (void)argv_len;
    g_err = ENOTSUP;
    return -7;
}

int32_t ba_fos_detach_stdout(void) {
    int duped = _dup(1);
    if (duped < 0) return err_ret(errno);
    HANDLE h = win_fd_handle(duped);
    if (h != INVALID_HANDLE_VALUE) SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
    int nul = _open("NUL", _O_WRONLY | _O_BINARY);
    if (nul < 0) { int e = errno; _close(duped); return err_ret(e); }
    if (_dup2(nul, 1) < 0) { int e = errno; _close(nul); _close(duped); return err_ret(e); }
    _close(nul);
    return duped;
}

int32_t ba_fos_env_snapshot(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return err_ret((int)GetLastError());
    size_t count = 0;
    uint64_t total = 4;
    const wchar_t *p = block;
    while (*p) {
        size_t wlen = wcslen(p);
        if (*p != L'=' && wlen > 0) {
            int n = WideCharToMultiByte(CP_UTF8, 0, p, (int)wlen, NULL, 0, NULL, NULL);
            if (n <= 0) { FreeEnvironmentStringsW(block); return err_ret(EINVAL); }
            total += 4 + (uint64_t)n;
            count++;
        }
        p += wlen + 1;
    }
    if (!out || out_len < total) {
        FreeEnvironmentStringsW(block);
        return buf_ret(need_out, total);
    }
    put_u32le(out, (uint32_t)count);
    size_t at = 4;
    p = block;
    while (*p) {
        size_t wlen = wcslen(p);
        if (*p != L'=' && wlen > 0) {
            int bytes = WideCharToMultiByte(CP_UTF8, 0, p, (int)wlen, NULL, 0, NULL, NULL);
            put_u32le(out + at, (uint32_t)bytes);
            at += 4;
            if (bytes > 0) {
                WideCharToMultiByte(CP_UTF8, 0, p, (int)wlen, (char *)out + at, bytes, NULL, NULL);
            }
            at += (size_t)bytes;
        }
        p += wlen + 1;
    }
    FreeEnvironmentStringsW(block);
    *need_out = total;
    return 0;
}

int32_t ba_fos_unsetenv(const uint8_t *name, size_t n) {
    char nbuf[1024];
    if (copy_path(name, n, nbuf, sizeof(nbuf)) != 0) return -3;
    if (strchr(nbuf, '=') != NULL) return inv_ret();
    if (_putenv_s(nbuf, "") != 0) return err_ret(errno);
    return 0;
}

int32_t ba_fos_read_password(const uint8_t *prompt, size_t prompt_len,
                             uint8_t *out, size_t out_len, uint64_t *need_out) {
    (void)prompt; (void)prompt_len; (void)out; (void)out_len; (void)need_out;
    g_err = ENOTSUP;
    return -7;
}

void ba_fos_exit_now(int32_t code) { ExitProcess((UINT)code); }

#endif /* _WIN32 */
