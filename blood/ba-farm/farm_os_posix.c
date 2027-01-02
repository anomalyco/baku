// SPDX-License-Identifier: MIT
// POSIX OS shim for the pure-Blood farm runtime: AF_UNIX helpers, timed descriptor I/O,
// anchored nofollow file operations, locks, sandboxed process launch, startup environment.
// Thread-safe except env_snapshot/unsetenv (startup only).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
static _Thread_local int g_err;
static int err_ret(int e) { g_err = e; return -1; }
static int inv_ret(void) { g_err = EINVAL; return -3; }
static int buf_ret(uint64_t *out_len, uint64_t need) { if (out_len) *out_len = need; g_err = ENOSPC; return -4; }
static int put_mem(uint8_t *out, size_t out_len, uint64_t *need_out, const void *src, size_t n) {
    if (!need_out) return inv_ret(); if (!out || out_len < n) return buf_ret(need_out, (uint64_t)n); if (n > 0) memcpy(out, src, n);
    *need_out = (uint64_t)n; return 0;
}
static void put_u32le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static void put_u64le(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static uint32_t get_u32le(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static int pack_stat(uint8_t *out, size_t n, uint32_t kind, uint32_t mode, uint32_t uid, uint32_t nlink,
                     uint64_t size, uint64_t dev, uint64_t ino, int64_t mtime) {
    if (!out || n < 48u) { g_err = EINVAL; return -4; }
    put_u32le(out, kind); put_u32le(out + 4, mode); put_u32le(out + 8, uid); put_u32le(out + 12, nlink);
    put_u64le(out + 16, size); put_u64le(out + 24, dev); put_u64le(out + 32, ino);
    put_u64le(out + 40, mtime < 0 ? 0u : (uint64_t)mtime); return 0;
}
typedef struct bsl_strs { char **v; size_t n; char *storage; } bsl_strs;
static void bsl_free(bsl_strs *b) { free(b->storage); free(b->v); b->v = NULL; b->storage = NULL; b->n = 0; }
static int parse_bsl(const uint8_t *data, size_t len, bsl_strs *out) {
    memset(out, 0, sizeof(*out)); if (!data && len > 0) return inv_ret();
    if (len == 0) { out->v = calloc(1, sizeof(char *)); return out->v ? 0 : err_ret(ENOMEM); }
    if (len < 4u) return inv_ret();
    uint32_t count = get_u32le(data);
    if ((uint64_t)count > (uint64_t)(len - 4u) / 4u || (size_t)count > SIZE_MAX / sizeof(char *) - 1u) return inv_ret();
    size_t off = 4u, total = 0u; for (uint32_t i = 0; i < count; i++) {
        if (len - off < 4u) return inv_ret();
        uint32_t l = get_u32le(data + off); off += 4u; if ((size_t)l > len - off || memchr(data + off, 0, l) != NULL) return inv_ret();
        if ((size_t)l + 1u > SIZE_MAX - total) return err_ret(ENOMEM); total += (size_t)l + 1u; off += (size_t)l;
    }
    if (off != len) return inv_ret(); out->v = calloc((size_t)count + 1u, sizeof(char *)); out->storage = malloc(total ? total : 1u);
    if (!out->v || !out->storage) { bsl_free(out); return err_ret(ENOMEM); }
    off = 4u; size_t at = 0u; for (uint32_t i = 0; i < count; i++) {
        uint32_t l = get_u32le(data + off); off += 4u; out->v[i] = out->storage + at;
        memcpy(out->storage + at, data + off, l); out->storage[at + l] = 0; at += (size_t)l + 1u; off += (size_t)l;
    }
    out->n = count; return 0;
}
static int dup_path(const uint8_t *p, size_t n, int is_name, char **out) {
    *out = NULL;
    if (!p || n == 0 || memchr(p, 0, n) != NULL) return inv_ret();
    if (is_name && (memchr(p, '/', n) != NULL || (n == 1u && p[0] == '.') || (n == 2u && p[0] == '.' && p[1] == '.'))) return inv_ret();
    if (n == SIZE_MAX) return err_ret(ENOMEM); char *s = malloc(n + 1u); if (!s) return err_ret(ENOMEM);
    memcpy(s, p, n); s[n] = 0; *out = s; return 0;
}
static int64_t mono_ms(void) {
    struct timespec ts; return clock_gettime(CLOCK_MONOTONIC, &ts) == 0 ? (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000) : 0;
}
static int fd_cloexec(int fd) { int fl = fcntl(fd, F_GETFD); return fl < 0 ? -1 : fcntl(fd, F_SETFD, fl | FD_CLOEXEC); }
static int set_nonblock(int fd, int on) { int fl = fcntl(fd, F_GETFL); return fl < 0 ? -1 : fcntl(fd, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK)); }
static int poll_wait(int fd, short events, int timeout_ms, short *rev) {
    int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0; for (;;) {
        int wait_ms = -1; if (timeout_ms >= 0) { int64_t left = deadline - mono_ms(); wait_ms = left > 0 ? (int)left : 0; }
        struct pollfd pfd = { fd, events, 0 }; int r = poll(&pfd, 1, wait_ms); if (r > 0) { if (rev) *rev = pfd.revents; return 1; }
        if (r == 0) { if (timeout_ms >= 0) return 0; continue; }
        if (errno == EINTR) continue; return -1;
    }
}
static int make_pipe(int fds[2]) {
#if defined(__linux__)
    if (pipe2(fds, O_CLOEXEC) == 0) return 0; if (errno != ENOSYS) return -1;
#endif
    if (pipe(fds) != 0) return -1;
    if (fd_cloexec(fds[0]) != 0 || fd_cloexec(fds[1]) != 0) { int e = errno; close(fds[0]); close(fds[1]); errno = e; return -1; }
    return 0;
}
/* Post-fork child helper: close every fd >= 3 except keep_fd. Raw syscalls only
   (no malloc/opendir, no glibc close_range wrapper: Rocky 8 has glibc 2.28).
   Returns 0 only after a complete close, else -1 with errno set. */
static int close_extra_fds(int keep_fd) {
#if defined(__linux__)
    unsigned int start = 3u; int cr_ok = 1; if (keep_fd >= 3) {
        if ((unsigned int)keep_fd > start && syscall(SYS_close_range, start, (unsigned int)keep_fd - 1u, 0u) != 0) cr_ok = 0;
        start = (unsigned int)keep_fd + 1u;
    }
    if (cr_ok && syscall(SYS_close_range, start, ~0u, 0u) == 0) return 0;
#if defined(SYS_getdents64)
    struct ba_dirent64 { uint64_t d_ino; int64_t d_off; unsigned short d_reclen; unsigned char d_type; char d_name[]; }; int dfd;
    do { dfd = open("/proc/self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC); } while (dfd < 0 && errno == EINTR); if (dfd < 0) return -1;
    union { char b[4096]; uint64_t align; } du; for (;;) {
        long n = syscall(SYS_getdents64, dfd, du.b, sizeof(du.b));
        if (n < 0) { if (errno == EINTR) continue; int e = errno; (void)close(dfd); errno = e ? e : EIO; return -1; }
        if (n == 0) break; long off = 0; size_t hdr = offsetof(struct ba_dirent64, d_name); while (off + (long)hdr < n) {
            const struct ba_dirent64 *de = (const struct ba_dirent64 *)(const void *)(du.b + off);
            if (de->d_reclen < (unsigned short)(hdr + 1u) || off + (long)de->d_reclen > n) { (void)close(dfd); errno = EIO; return -1; }
            size_t cap = (size_t)de->d_reclen - hdr, si; unsigned int fd = 0u; int num = 1, any = 0; for (si = 0u; si < cap; si++) {
                char ch = de->d_name[si]; if (ch == '\0') break; if (ch < '0' || ch > '9') { num = 0; break; }
                any = 1; if (fd > 0x0fffffffu) { num = 0; break; }
                fd = fd * 10u + (unsigned int)(ch - '0');
            }
            if (si == cap) num = 0;
            if (num && any && fd >= 3u && fd <= 0x7fffffffu && (int)fd != keep_fd && (int)fd != dfd) (void)close((int)fd);
            off += (long)de->d_reclen;
        }
        if (off != n) { (void)close(dfd); errno = EIO; return -1; }
    }
    (void)close(dfd); return 0;
#else
    errno = ENOSYS; return -1;
#endif
#else
    long limit = 0; struct rlimit rl; if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
        limit = rl.rlim_cur > (rlim_t)INT_MAX ? INT_MAX : (long)rl.rlim_cur;
    if (limit <= 0) { long sc = sysconf(_SC_OPEN_MAX); if (sc > 0) limit = sc > INT_MAX ? INT_MAX : sc; }
    if (limit <= 0) { errno = ENOSYS; return -1; }
    for (long fd = 3; fd < limit; fd++) if (fd != (long)keep_fd) (void)close((int)fd); return 0;
#endif
}
static int open_cloexec(const char *path, int flags, mode_t mode) {
    int fd; do { fd = open(path, flags | O_CLOEXEC, mode); } while (fd < 0 && errno == EINTR); return fd;
}
static int sun_addr(const char *path, size_t n, struct sockaddr_un *sun, socklen_t *len) {
    if (n >= sizeof(sun->sun_path)) { g_err = ENAMETOOLONG; return -3; }
    memset(sun, 0, sizeof(*sun)); sun->sun_family = AF_UNIX; memcpy(sun->sun_path, path, n + 1u);
    *len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1u); return 0;
}
int32_t ba_farmos_last_errno(void) { return g_err; }
uint32_t ba_farmos_geteuid(void) { return (uint32_t)geteuid(); }
uint32_t ba_farmos_getpid(void) { return (uint32_t)getpid(); }
int32_t ba_farmos_is_pipe_fd(int32_t fd) {
    if (fd < 0) return inv_ret(); struct stat st;
    return fstat(fd, &st) != 0 ? err_ret(errno) : ((S_ISFIFO(st.st_mode) || S_ISSOCK(st.st_mode)) ? 1 : 0);
}
int32_t ba_farmos_is_tty_fd(int32_t fd) { return fd < 0 ? inv_ret() : (isatty(fd) == 1 ? 1 : 0); }
int32_t ba_farmos_current_exe(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret();
#if defined(__APPLE__)
    uint32_t size = 0; (void)_NSGetExecutablePath(NULL, &size); if (size == 0) return err_ret(ENOENT);
    char *buf = malloc((size_t)size + 1u); if (!buf) return err_ret(ENOMEM); for (;;) {
        uint32_t got = size + 1u; if (_NSGetExecutablePath(buf, &got) == 0) { buf[size] = 0; break; }
        size = got + 1u; char *next = realloc(buf, (size_t)size + 1u); if (!next) { free(buf); return err_ret(ENOMEM); }
        buf = next;
    }
    char *real = realpath(buf, NULL);
    int rc = real ? put_mem(out, out_len, need_out, real, strlen(real)) : put_mem(out, out_len, need_out, buf, strlen(buf));
    free(real); free(buf); return rc;
#else
    size_t cap = 256u; char *buf = malloc(cap); if (!buf) return err_ret(ENOMEM); for (;;) {
        ssize_t n = readlink("/proc/self/exe", buf, cap); if (n < 0) { int e = errno; free(buf); return err_ret(e); }
        if ((size_t)n < cap) { int rc = put_mem(out, out_len, need_out, buf, (size_t)n); free(buf); return rc; }
        if (cap > SIZE_MAX / 2u) { free(buf); return err_ret(ENAMETOOLONG); }
        cap *= 2u; char *next = realloc(buf, cap); if (!next) { free(buf); return err_ret(ENOMEM); }
        buf = next;
    }
#endif
}
int32_t ba_farmos_fd_path(int32_t fd, uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (fd < 0 || !need_out) return inv_ret();
#if defined(__linux__)
    char link[64]; int ln = snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    if (ln <= 0 || (size_t)ln >= sizeof(link)) return inv_ret(); size_t cap = 256u; char *buf = malloc(cap);
    if (!buf) return err_ret(ENOMEM); for (;;) {
        ssize_t n = readlink(link, buf, cap); if (n < 0) { int e = errno; free(buf); return err_ret(e); }
        if ((size_t)n < cap) {
            if (n == 0) { free(buf); return err_ret(ENOENT); }
            int rc = put_mem(out, out_len, need_out, buf, (size_t)n); free(buf); return rc;
        }
        if (cap > SIZE_MAX / 2u) { free(buf); return err_ret(ENAMETOOLONG); }
        cap *= 2u; char *next = realloc(buf, cap); if (!next) { free(buf); return err_ret(ENOMEM); }
        buf = next;
    }
#elif defined(__APPLE__)
    char buf[4096]; if (fcntl(fd, F_GETPATH, buf) != 0) return err_ret(errno); size_t n = strnlen(buf, sizeof(buf));
    return (n == 0 || n >= sizeof(buf)) ? err_ret(ENOENT) : put_mem(out, out_len, need_out, buf, n);
#else
    (void)out; (void)out_len; g_err = ENOTSUP; return -7;
#endif
}
static ssize_t write_nosig(int fd, const void *buf, size_t len) {
#if defined(MSG_NOSIGNAL)
    ssize_t r = send(fd, buf, len, MSG_NOSIGNAL); return (r < 0 && errno == ENOTSOCK) ? write(fd, buf, len) : r;
#else
    return write(fd, buf, len);
#endif
}
int32_t ba_farmos_fd_read(int32_t fd, uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret(); if (len == 0) return 0; int pr = poll_wait(fd, POLLIN, timeout_ms, NULL); if (pr == 0) return -2;
    if (pr < 0) return err_ret(errno); ssize_t r; do { r = read(fd, buf, len); } while (r < 0 && errno == EINTR);
    if (r < 0) return (errno == EAGAIN || errno == EWOULDBLOCK) ? -2 : err_ret(errno);
    *out_n = (uint64_t)r; return 0;
}
int32_t ba_farmos_fd_write(int32_t fd, const uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) {
    if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret(); if (len == 0) return 0; for (;;) {
        int pr = poll_wait(fd, POLLOUT, timeout_ms, NULL); if (pr == 0) return -2; if (pr < 0) return err_ret(errno);
        ssize_t r = write_nosig(fd, buf, len);
        if (r < 0) { if (errno == EINTR) continue; return (errno == EAGAIN || errno == EWOULDBLOCK) ? -2 : err_ret(errno); }
        if (r == 0) return -5;
        *out_n = (uint64_t)r; return 0;
    }
}
int32_t ba_farmos_fd_poll(int32_t fd, int32_t events, int32_t timeout_ms) {
    if (fd < 0 || events == 0 || (events & ~(1 | 4)) != 0) return inv_ret();
    short ev = (short)((events & 1 ? POLLIN : 0) | (events & 4 ? POLLOUT : 0));
    int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0; for (;;) {
        int wait_ms = -1; if (timeout_ms >= 0) { int64_t left = deadline - mono_ms(); wait_ms = left > 0 ? (int)left : 0; }
        struct pollfd pfd = { fd, ev, 0 }; int r = poll(&pfd, 1, wait_ms); if (r > 0) {
            int32_t out = 0; if (pfd.revents & POLLIN) out |= 1; if (pfd.revents & POLLOUT) out |= 4;
            if (pfd.revents & (POLLERR | POLLNVAL)) out |= 8; if (pfd.revents & POLLHUP) out |= 16; return out;
        }
        if (r == 0) return 0; if (errno == EINTR) continue; return err_ret(errno);
    }
}
int32_t ba_farmos_fd_shutdown(int32_t fd, int32_t how) {
    if (fd < 0 || how < 0 || how > 2) return inv_ret();
    return shutdown(fd, how == 0 ? SHUT_RD : (how == 1 ? SHUT_WR : SHUT_RDWR)) != 0 ? err_ret(errno) : 0;
}
int32_t ba_farmos_fd_close(int32_t fd) { return fd < 0 ? inv_ret() : (close(fd) != 0 ? err_ret(errno) : 0); }
int32_t ba_farmos_unix_listen(const uint8_t *path, size_t n, uint32_t mode, int32_t backlog, int32_t unlink_first) {
    if (backlog < 0) return inv_ret(); char *pbuf = NULL; int prc = dup_path(path, n, 0, &pbuf); if (prc != 0) return prc;
    struct sockaddr_un sun; socklen_t alen; if (sun_addr(pbuf, strlen(pbuf), &sun, &alen) != 0) { free(pbuf); return -3; }
    if (unlink_first) {
        struct stat st; if (lstat(pbuf, &st) == 0) {
            if (!S_ISSOCK(st.st_mode)) { free(pbuf); g_err = EEXIST; return -6; }
            if (unlink(pbuf) != 0) { int e = errno; free(pbuf); return err_ret(e); }
        } else if (errno != ENOENT) { int e = errno; free(pbuf); return err_ret(e); }
    }
    int fd = socket(AF_UNIX, SOCK_STREAM, 0); if (fd < 0) { int e = errno; free(pbuf); return err_ret(e); }
    if (fd_cloexec(fd) != 0) { int e = errno; close(fd); free(pbuf); return err_ret(e); }
    if (bind(fd, (struct sockaddr *)&sun, alen) != 0) { int e = errno; close(fd); free(pbuf); return err_ret(e); }
    if (mode != 0) {
        mode_t m = (mode_t)(mode & 0777);
        if (fchmod(fd, m) != 0 && chmod(pbuf, m) != 0) { int e = errno; unlink(pbuf); close(fd); free(pbuf); return err_ret(e); }
    }
    if (listen(fd, backlog) != 0) { int e = errno; unlink(pbuf); close(fd); free(pbuf); return err_ret(e); }
    free(pbuf); return fd;
}
int32_t ba_farmos_unix_accept(int32_t listen_fd, int32_t timeout_ms) {
    if (listen_fd < 0) return inv_ret(); int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0; for (;;) {
        int wait_ms = -1; if (timeout_ms >= 0) { int64_t left = deadline - mono_ms(); wait_ms = left > 0 ? (int)left : 0; }
        struct pollfd pfd = { listen_fd, POLLIN, 0 }; int pr = poll(&pfd, 1, wait_ms); if (pr == 0) return -2;
        if (pr < 0) { if (errno == EINTR) continue; return err_ret(errno); }
        int fd = accept(listen_fd, NULL, NULL);
        if (fd < 0) { if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue; return err_ret(errno); }
        if (fd_cloexec(fd) != 0) { int e = errno; close(fd); return err_ret(e); }
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
        int one = 1; (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        return fd;
    }
}
int32_t ba_farmos_unix_connect(const uint8_t *path, size_t n, int32_t timeout_ms) {
    char *pbuf = NULL; int prc = dup_path(path, n, 0, &pbuf); if (prc != 0) return prc; struct sockaddr_un sun; socklen_t alen;
    int src = sun_addr(pbuf, strlen(pbuf), &sun, &alen); free(pbuf); if (src != 0) return -3; int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return err_ret(errno); if (fd_cloexec(fd) != 0 || set_nonblock(fd, 1) != 0) { int e = errno; close(fd); return err_ret(e); }
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
    int one = 1; (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int rc = connect(fd, (struct sockaddr *)&sun, alen);
    if (rc != 0 && errno != EINPROGRESS) { int e = errno; close(fd); return err_ret(e); }
    if (rc != 0) {
        int pr = poll_wait(fd, POLLOUT, timeout_ms, NULL); if (pr == 0) { close(fd); return -2; }
        if (pr < 0) { int e = errno; close(fd); return err_ret(e); }
        int soerr = 0; socklen_t sl = sizeof(soerr);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0) { int e = errno; close(fd); return err_ret(e); }
        if (soerr != 0) { close(fd); return err_ret(soerr); }
    }
    if (set_nonblock(fd, 0) != 0) { int e = errno; close(fd); return err_ret(e); }
    return fd;
}
int32_t ba_farmos_unix_peer(int32_t fd, uint32_t *out_uid, uint32_t *out_pid) {
    if (fd < 0 || !out_uid || !out_pid) return inv_ret();
    *out_uid = 0; *out_pid = 0;
#if defined(__linux__)
    struct ucred cred; socklen_t len = sizeof(cred); if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0) return err_ret(errno);
    *out_uid = (uint32_t)cred.uid; *out_pid = (uint32_t)cred.pid; return 0;
#elif defined(__APPLE__)
    uid_t uid = 0; gid_t gid = 0; if (getpeereid(fd, &uid, &gid) != 0) return err_ret(errno);
    *out_uid = (uint32_t)uid;
#if defined(LOCAL_PEERPID) && defined(SOL_LOCAL)
    pid_t pid = 0; socklen_t plen = sizeof(pid);
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &plen) == 0 && pid > 0) *out_pid = (uint32_t)pid;
#endif
    return 0;
#else
    return 0;
#endif
}
int32_t ba_farmos_abstract_guard(const uint8_t *name, size_t n) {
#if defined(__linux__)
    if (!name || n == 0 || n >= sizeof(((struct sockaddr_un *)0)->sun_path) || memchr(name, 0, n) != NULL) return inv_ret();
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0); if (fd < 0) return err_ret(errno); struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun)); sun.sun_family = AF_UNIX; sun.sun_path[0] = 0; memcpy(sun.sun_path + 1, name, n);
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1u + n); if (bind(fd, (struct sockaddr *)&sun, alen) != 0) {
        int e = errno; close(fd); if (e == EADDRINUSE) { g_err = e; return -2; }
        return err_ret(e);
    }
    return fd;
#else
    (void)name; (void)n; g_err = ENOTSUP; return -7;
#endif
}
static uint32_t stat_kind(mode_t m) { return S_ISREG(m) ? 1u : S_ISDIR(m) ? 2u : S_ISLNK(m) ? 3u : S_ISSOCK(m) ? 4u : S_ISFIFO(m) ? 5u : 0u; }
static int pack_st(uint8_t *out, size_t n, const struct stat *st) {
#if defined(__APPLE__)
    int64_t mt = (int64_t)st->st_mtimespec.tv_sec;
#else
    int64_t mt = (int64_t)st->st_mtim.tv_sec;
#endif
    return pack_stat(out, n, stat_kind(st->st_mode), (uint32_t)(st->st_mode & 07777), (uint32_t)st->st_uid,
                     (uint32_t)st->st_nlink, (uint64_t)st->st_size, (uint64_t)st->st_dev, (uint64_t)st->st_ino, mt);
}
int32_t ba_farmos_disk_free(const uint8_t *path, size_t n, uint64_t *out_free, uint64_t *out_total) {
    if (!out_free || !out_total) return inv_ret(); char *pbuf = NULL; int prc = dup_path(path, n, 0, &pbuf); if (prc != 0) return prc;
    struct statvfs vfs; if (statvfs(pbuf, &vfs) != 0) { int e = errno; free(pbuf); return err_ret(e); }
    free(pbuf);
    *out_free = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    *out_total = (uint64_t)vfs.f_blocks * (uint64_t)vfs.f_frsize;
    return 0;
}
int32_t ba_farmos_is_local_fs(const uint8_t *path, size_t n) {
    char *pbuf = NULL; int prc = dup_path(path, n, 0, &pbuf); if (prc != 0) return prc;
#if defined(__linux__)
    struct statfs fs; if (statfs(pbuf, &fs) != 0) { int e = errno; free(pbuf); return err_ret(e); }
    free(pbuf); int64_t t = (int64_t)fs.f_type;
    int net = t == 0x6969 || t == 0x517b || t == 0xff534d42 || t == 0xfe534d42 || t == 0x01021997 ||
              t == 0x00c36400 || t == 0x5346414f || t == 0x0bd00bd0 || t == 0x47504653 ||
              t == 0x01161970 || t == 0x7461636f || t == 0x65735546;
    return net ? 0 : 1;
#elif defined(__APPLE__)
    struct statfs fs; if (statfs(pbuf, &fs) != 0) { int e = errno; free(pbuf); return err_ret(e); }
    free(pbuf); const char *t = fs.f_fstypename; int net = strcmp(t, "nfs") == 0 || strcmp(t, "smbfs") == 0 || strcmp(t, "afpfs") == 0 ||
              strcmp(t, "webdav") == 0 || strcmp(t, "cifs") == 0 || strcmp(t, "macfuse") == 0 || strcmp(t, "osxfuse") == 0;
    return net ? 0 : 1;
#else
    free(pbuf); return 1;
#endif
}
static int open_flags_posix(uint32_t flags) {
    uint32_t acc = flags & 3u; int o = acc == 0 ? O_RDONLY : (acc == 1 ? O_WRONLY : (acc == 2 ? O_RDWR : -1)); if (o < 0) return -1;
    if (flags & 4u) o |= O_CREAT; if (flags & 8u) o |= O_EXCL; if (flags & 16u) o |= O_TRUNC; if (flags & 32u) o |= O_APPEND;
    if (flags & 64u) o |= O_DIRECTORY; if (flags & 128u) o |= O_NONBLOCK; return o | O_NOFOLLOW | O_CLOEXEC;
}
int32_t ba_farmos_open_nofollow(const uint8_t *path, size_t n, uint32_t flags, uint32_t mode) {
    if ((flags & ~255u) != 0) return inv_ret(); int of = open_flags_posix(flags); if (of < 0) return inv_ret(); char *pbuf = NULL;
    int prc = dup_path(path, n, 0, &pbuf); if (prc != 0) return prc; int fd = open(pbuf, of, (mode_t)(mode & 0777)); if (fd < 0) {
        int e = errno; if (e == ELOOP) { free(pbuf); g_err = e; return -6; }
        if (e == ENOTDIR) { struct stat ls; if (lstat(pbuf, &ls) == 0 && S_ISLNK(ls.st_mode)) { free(pbuf); g_err = ELOOP; return -6; } }
        free(pbuf); return err_ret(e);
    }
    free(pbuf); return fd;
}
#ifdef __APPLE__
static const char *macos_os_prefix(const char *p) {
    if (strcmp(p, "/var") == 0 || strncmp(p, "/var/", 5u) == 0) return "var";
    if (strcmp(p, "/tmp") == 0 || strncmp(p, "/tmp/", 5u) == 0) return "tmp";
    if (strcmp(p, "/etc") == 0 || strncmp(p, "/etc/", 5u) == 0) return "etc";
    return NULL;
}
static int macos_os_prefix_is_root_link(const char *name) {
    char orig[8]; size_t nl = strlen(name); if (nl == 0u || nl > 3u) return 0;
    orig[0] = '/'; memcpy(orig + 1u, name, nl + 1u); struct stat st;
    if (lstat(orig, &st) != 0 || !S_ISLNK(st.st_mode)) return 0;
    char link[64]; ssize_t rl = readlink(orig, link, sizeof(link) - 1u);
    if (rl <= 0 || (size_t)rl >= sizeof(link)) return 0;
    link[rl] = 0; size_t ll = (size_t)rl;
    if (ll == 8u + nl && memcmp(link, "private/", 8u) == 0 && memcmp(link + 8u, name, nl) == 0) return 1;
    if (ll == 9u + nl && memcmp(link, "/private/", 9u) == 0 && memcmp(link + 9u, name, nl) == 0) return 1;
    return 0;
}
#endif
int32_t ba_farmos_open_dir_anchored(const uint8_t *abs_path, size_t n, int32_t create_last, uint32_t mode) {
    char *pbuf = NULL; int prc = dup_path(abs_path, n, 0, &pbuf); if (prc != 0) return prc;
    if (pbuf[0] != '/') { free(pbuf); return inv_ret(); }
#ifdef __APPLE__
    { const char *osn = macos_os_prefix(pbuf);
      if (osn && macos_os_prefix_is_root_link(osn)) {
          size_t len = strlen(pbuf); if (len > SIZE_MAX - 9u) { free(pbuf); return err_ret(ENOMEM); }
          char *rew = malloc(len + 9u); if (!rew) { free(pbuf); return err_ret(ENOMEM); }
          memcpy(rew, "/private", 8u); memcpy(rew + 8u, pbuf, len + 1u); free(pbuf); pbuf = rew;
      } }
#endif
    int dirfd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC); if (dirfd < 0) { int e = errno; free(pbuf); return err_ret(e); }
    char *cur = pbuf; while (*cur == '/') cur++; while (*cur) {
        char *slash = strchr(cur, '/'); char *after = slash ? slash + 1u : cur + strlen(cur); while (*after == '/') after++;
        if (slash) *slash = 0; if (strcmp(cur, ".") == 0 || strcmp(cur, "..") == 0) { close(dirfd); free(pbuf); return inv_ret(); }
        int last = *after == 0, of = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC; int nfd = openat(dirfd, cur, of);
        if (nfd < 0 && last && create_last && errno == ENOENT) {
            if (mkdirat(dirfd, cur, (mode_t)(mode & 0777)) != 0 && errno != EEXIST) { int e = errno; close(dirfd); free(pbuf); return err_ret(e); }
            nfd = openat(dirfd, cur, of);
        }
        if (nfd < 0) {
            int e = errno, is_link = e == ELOOP;
            if (e == ENOTDIR) { struct stat lst; if (fstatat(dirfd, cur, &lst, AT_SYMLINK_NOFOLLOW) == 0 && S_ISLNK(lst.st_mode)) is_link = 1; }
            close(dirfd); free(pbuf); if (is_link) { g_err = ELOOP; return -6; }
            return err_ret(e);
        }
        close(dirfd); dirfd = nfd; if (!slash) break; cur = after;
    }
    free(pbuf); return dirfd;
}
int32_t ba_farmos_openat_nofollow(int32_t dirfd, const uint8_t *name, size_t n, uint32_t flags, uint32_t mode) {
    if (dirfd < 0 || (flags & ~255u) != 0) return inv_ret(); int of = open_flags_posix(flags); if (of < 0) return inv_ret();
    char *nbuf = NULL; int prc = dup_path(name, n, 1, &nbuf); if (prc != 0) return prc;
    int fd = openat(dirfd, nbuf, of, (mode_t)(mode & 0777)), e = errno; free(nbuf);
    if (fd < 0) { if (e == ELOOP) { g_err = e; return -6; } return err_ret(e); }
    return fd;
}
int32_t ba_farmos_mkdirat(int32_t dirfd, const uint8_t *name, size_t n, uint32_t mode) {
    if (dirfd < 0) return inv_ret(); char *nbuf = NULL; int prc = dup_path(name, n, 1, &nbuf); if (prc != 0) return prc;
    int rc = mkdirat(dirfd, nbuf, (mode_t)(mode & 0777)), e = errno; if (rc == 0) { free(nbuf); return 0; }
    if (e == EEXIST) {
        struct stat st; int ok = fstatat(dirfd, nbuf, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode);
        free(nbuf); return ok ? 1 : err_ret(EEXIST);
    }
    free(nbuf); return err_ret(e);
}
int32_t ba_farmos_renameat(int32_t dirfd, const uint8_t *old_name, size_t old_n, const uint8_t *new_name, size_t new_n) {
    if (dirfd < 0) return inv_ret(); char *obuf = NULL, *nbuf = NULL; int rc = dup_path(old_name, old_n, 1, &obuf); if (rc != 0) return rc;
    rc = dup_path(new_name, new_n, 1, &nbuf); if (rc != 0) { free(obuf); return rc; }
    rc = renameat(dirfd, obuf, dirfd, nbuf); int e = errno; free(obuf); free(nbuf); return rc != 0 ? err_ret(e) : 0;
}
int32_t ba_farmos_unlinkat(int32_t dirfd, const uint8_t *name, size_t n, int32_t is_dir) {
    if (dirfd < 0) return inv_ret(); char *nbuf = NULL; int prc = dup_path(name, n, 1, &nbuf); if (prc != 0) return prc;
    int rc = unlinkat(dirfd, nbuf, is_dir ? AT_REMOVEDIR : 0), e = errno; free(nbuf); return rc != 0 ? err_ret(e) : 0;
}
int32_t ba_farmos_fstat(int32_t fd, uint8_t *out, size_t n) {
    if (fd < 0) return inv_ret(); struct stat st; return fstat(fd, &st) != 0 ? err_ret(errno) : pack_st(out, n, &st);
}
int32_t ba_farmos_fstatat_nofollow(int32_t dirfd, const uint8_t *name, size_t n, uint8_t *out, size_t out_len) {
    if (dirfd < 0) return inv_ret(); char *nbuf = NULL; int prc = dup_path(name, n, 1, &nbuf); if (prc != 0) return prc; struct stat st;
    int rc = fstatat(dirfd, nbuf, &st, AT_SYMLINK_NOFOLLOW), e = errno; free(nbuf);
    return rc != 0 ? err_ret(e) : pack_st(out, out_len, &st);
}
int32_t ba_farmos_fchmod(int32_t fd, uint32_t mode) {
    return fd < 0 ? inv_ret() : (fchmod(fd, (mode_t)(mode & 07777)) != 0 ? err_ret(errno) : 0);
}
int32_t ba_farmos_fsync(int32_t fd, int32_t allow_unsup) {
    if (fd < 0) return inv_ret(); int rc;
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    rc = fcntl(fd, F_FULLFSYNC); if (rc != 0 && (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) rc = fsync(fd);
#else
    rc = fsync(fd);
#endif
    if (rc == 0) return 0; int e = errno; if (allow_unsup && (e == EINVAL || e == EOPNOTSUPP || e == ENOTSUP || e == EROFS)) return 0;
    return err_ret(e);
}
int32_t ba_farmos_flock(int32_t fd, int32_t mode) {
    if (fd < 0 || mode < 0 || mode > 4) return inv_ret();
    int op = mode == 0 ? LOCK_UN : mode == 1 ? LOCK_SH : mode == 2 ? LOCK_EX : mode == 3 ? (LOCK_SH | LOCK_NB) : (LOCK_EX | LOCK_NB);
    if (flock(fd, op) != 0) { int e = errno; if (e == EWOULDBLOCK || e == EAGAIN) { g_err = e; return -2; } return err_ret(e); }
    return 0;
}
int32_t ba_farmos_dpapi(int32_t protect, const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len, uint64_t *out_len_io) {
    (void)protect; (void)in; (void)in_len; (void)out; (void)out_len; (void)out_len_io; g_err = ENOTSUP; return -7;
}
static int env_overrides(const char *entry, const bsl_strs *given) {
    const char *eq = strchr(entry, '='); size_t kl = eq ? (size_t)(eq - entry) : strlen(entry); for (size_t j = 0; j < given->n; j++) {
        const char *g = given->v[j], *geq = strchr(g, '=');
        if ((geq ? (size_t)(geq - g) : strlen(g)) == kl && memcmp(entry, g, kl) == 0) return 1;
    }
    return 0;
}
static int build_env(const uint8_t *env_bsl, size_t env_len, int exact, char ***out_envp, char ***out_merged, bsl_strs *given) {
    *out_envp = NULL; *out_merged = NULL;
    if (parse_bsl(env_bsl, env_len, given) != 0) { bsl_free(given); return -3; }
    if (exact) { *out_envp = given->v; return 0; }
    if (given->n == 0) { *out_envp = os_environ(); return 0; }
    char **base = os_environ(); size_t base_n = 0; while (base && base[base_n]) base_n++; size_t keep = 0;
    for (size_t i = 0; i < base_n; i++) if (!env_overrides(base[i], given)) keep++;
    if (keep > SIZE_MAX - given->n - 1u || keep + given->n + 1u > SIZE_MAX / sizeof(char *)) { bsl_free(given); return err_ret(ENOMEM); }
    char **merged = calloc(keep + given->n + 1u, sizeof(char *)); if (!merged) { bsl_free(given); return err_ret(ENOMEM); }
    size_t k = 0; for (size_t i = 0; i < base_n; i++) if (!env_overrides(base[i], given)) merged[k++] = base[i];
    for (size_t j = 0; j < given->n; j++) merged[k++] = given->v[j]; merged[k] = NULL;
    *out_envp = merged; *out_merged = merged; return 0;
}
static void write_err_code(int fd, int code) { uint8_t b[4]; put_u32le(b, (uint32_t)code); ssize_t r = write(fd, b, 4); (void)r; }
static int resolve_exe(const char *name, char **envp, char **out) {
    const char *path = NULL; for (char **e = envp; e && *e; e++) if (strncmp(*e, "PATH=", 5) == 0) { path = *e + 5; break; }
    if (!path) path = "/bin:/usr/bin"; const char *p = path; size_t nl = strlen(name); for (;;) {
        const char *colon = strchr(p, ':'); size_t dl = colon ? (size_t)(colon - p) : strlen(p), need;
        if (dl == 0) { if (nl == SIZE_MAX) { errno = ENAMETOOLONG; return -1; } need = nl + 1u; }
        else { if (dl > SIZE_MAX - nl - 2u) { errno = ENAMETOOLONG; return -1; } need = dl + 1u + nl + 1u; }
        char *cand = malloc(need); if (!cand) { errno = ENOMEM; return -1; }
        if (dl == 0) memcpy(cand, name, nl + 1u);
        else { memcpy(cand, p, dl); cand[dl] = '/'; memcpy(cand + dl + 1u, name, nl + 1u); }
        if (access(cand, X_OK) == 0) { *out = cand; return 0; }
        free(cand); if (!colon) break; p = colon + 1;
    }
    errno = ENOENT; return -1;
}
int32_t ba_farmos_spawn(const uint8_t *argv_bsl, size_t argv_len, const uint8_t *env_bsl, size_t env_len,
                        const uint8_t *cwd, size_t cwd_len, uint32_t flags,
                        uint64_t *out_pid, int32_t *out_in, int32_t *out_out, int32_t *out_err) {
    if (!out_pid || !out_in || !out_out || !out_err) return inv_ret();
    *out_pid = 0; *out_in = -1; *out_out = -1; *out_err = -1;
    bsl_strs argv; memset(&argv, 0, sizeof(argv)); if (parse_bsl(argv_bsl, argv_len, &argv) != 0) { bsl_free(&argv); return -3; }
    if (argv.n == 0) { bsl_free(&argv); return inv_ret(); }
    char *cwd_buf = NULL; if (cwd_len > 0 && dup_path(cwd, cwd_len, 0, &cwd_buf) != 0) { bsl_free(&argv); return -3; }
    char **envp = NULL, **merged_env = NULL; bsl_strs given_env; memset(&given_env, 0, sizeof(given_env));
    if (build_env(env_bsl, env_len, (flags & 1u) != 0, &envp, &merged_env, &given_env) != 0) { free(cwd_buf); bsl_free(&argv); return -3; }
    char *exe_alloc = NULL; const char *exe_path = argv.v[0]; if (strchr(exe_path, '/') == NULL) {
        if (resolve_exe(argv.v[0], envp, &exe_alloc) != 0) {
            int e = errno ? errno : ENOENT; free(cwd_buf); free(merged_env); bsl_free(&given_env); bsl_free(&argv); return err_ret(e);
        }
        exe_path = exe_alloc;
    }
    int p_in[2] = {-1, -1}, p_out[2] = {-1, -1}, p_err[2] = {-1, -1};
    int null_in = -1, null_out = -1, null_err = -1, ep[2] = {-1, -1}, fail_err = 0; pid_t pid = -1;
    if (flags & 8u) { if (make_pipe(p_in) != 0) { fail_err = errno; goto cleanup; } }
    if (flags & 16u) { if (make_pipe(p_out) != 0) { fail_err = errno; goto cleanup; } }
    if (flags & 32u) { if (make_pipe(p_err) != 0) { fail_err = errno; goto cleanup; } }
    if (!(flags & 8u) && (flags & 64u)) { null_in = open_cloexec("/dev/null", O_RDONLY, 0); if (null_in < 0) { fail_err = errno; goto cleanup; } }
    if (!(flags & 16u) && (flags & 128u)) { null_out = open_cloexec("/dev/null", O_WRONLY, 0); if (null_out < 0) { fail_err = errno; goto cleanup; } }
    if (!(flags & 32u) && (flags & 256u)) { null_err = open_cloexec("/dev/null", O_WRONLY, 0); if (null_err < 0) { fail_err = errno; goto cleanup; } }
    if (make_pipe(ep) != 0) { fail_err = errno; goto cleanup; }
#if defined(__linux__)
    int parent_pid = (int)getpid();
#endif
    pid = fork(); if (pid < 0) { fail_err = errno; goto cleanup; }
    if (pid == 0) {
        close(ep[0]); if (flags & 4u) (void)setsid();
        else if (flags & 2u) {
            (void)setpgid(0, 0);
#if defined(__linux__)
            (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
            if ((int)getppid() != parent_pid) { write_err_code(ep[1], (int)ESRCH); _exit(128 + SIGKILL); }
#endif
        }
        int src0 = p_in[0] >= 0 ? p_in[0] : null_in; if (src0 >= 0 && dup2(src0, 0) < 0) { write_err_code(ep[1], errno); _exit(127); }
        int src1 = p_out[1] >= 0 ? p_out[1] : null_out; if (src1 >= 0 && dup2(src1, 1) < 0) { write_err_code(ep[1], errno); _exit(127); }
        int src2 = p_err[1] >= 0 ? p_err[1] : null_err; if (src2 >= 0 && dup2(src2, 2) < 0) { write_err_code(ep[1], errno); _exit(127); }
        if (flags & 1024u) {
            if (close_extra_fds(ep[1]) != 0) { int e = errno; write_err_code(ep[1], e ? e : EIO); _exit(127); }
        } else {
            int known[] = {p_in[0], p_in[1], p_out[0], p_out[1], p_err[0], p_err[1], null_in, null_out, null_err, ep[0]};
            for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++) { int x = known[i]; if (x >= 3 && x != ep[1]) (void)close(x); }
        }
        if (cwd_buf && chdir(cwd_buf) != 0) { write_err_code(ep[1], errno); _exit(127); }
        execve(exe_path, argv.v, envp); write_err_code(ep[1], errno); _exit(127);
    }
    close(ep[1]); ep[1] = -1; if (p_in[0] >= 0) { close(p_in[0]); p_in[0] = -1; }
    if (p_out[1] >= 0) { close(p_out[1]); p_out[1] = -1; }
    if (p_err[1] >= 0) { close(p_err[1]); p_err[1] = -1; }
    if (null_in >= 0) { close(null_in); null_in = -1; }
    if (null_out >= 0) { close(null_out); null_out = -1; }
    if (null_err >= 0) { close(null_err); null_err = -1; }
    uint8_t ebuf[4]; size_t got = 0; int read_err = 0; while (got < 4) {
        ssize_t r = read(ep[0], ebuf + got, 4 - got); if (r > 0) got += (size_t)r;
        else if (r == 0) break;
        else if (errno == EINTR) continue;
        else { read_err = errno; break; }
    }
    close(ep[0]); ep[0] = -1; if (got == 4 || read_err != 0) {
        int e = got == 4 ? (int)get_u32le(ebuf) : read_err; if (read_err != 0) (void)kill(pid, SIGKILL); int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        if (p_in[1] >= 0) close(p_in[1]); if (p_out[0] >= 0) close(p_out[0]); if (p_err[0] >= 0) close(p_err[0]);
        free(exe_alloc); free(cwd_buf); free(merged_env); bsl_free(&given_env); bsl_free(&argv); return err_ret(e);
    }
    *out_pid = (uint64_t)pid; *out_in = p_in[1]; *out_out = p_out[0]; *out_err = p_err[0];
    free(exe_alloc); free(cwd_buf); free(merged_env); bsl_free(&given_env); bsl_free(&argv); return 0;
cleanup:
    if (p_in[0] >= 0) close(p_in[0]); if (p_in[1] >= 0) close(p_in[1]); if (p_out[0] >= 0) close(p_out[0]);
    if (p_out[1] >= 0) close(p_out[1]); if (p_err[0] >= 0) close(p_err[0]); if (p_err[1] >= 0) close(p_err[1]);
    if (null_in >= 0) close(null_in); if (null_out >= 0) close(null_out); if (null_err >= 0) close(null_err); if (ep[0] >= 0) close(ep[0]);
    if (ep[1] >= 0) close(ep[1]); free(exe_alloc); free(cwd_buf); free(merged_env); bsl_free(&given_env); bsl_free(&argv);
    return err_ret(fail_err ? fail_err : EINVAL);
}
int32_t ba_farmos_kill_pg(uint64_t pid, int32_t sig) {
    if (pid == 0 || pid > 0x7fffffffULL || sig < 0) return inv_ret(); if (kill(-(pid_t)pid, sig) == 0) return 0;
    if (errno == ESRCH && kill((pid_t)pid, sig) == 0) return 0; return err_ret(errno);
}
int32_t ba_farmos_wait_pid(uint64_t pid, int32_t timeout_ms, int32_t *out_code, int32_t *out_sig) {
    if (pid == 0 || pid > 0x7fffffffULL) return inv_ret(); int64_t deadline = timeout_ms >= 0 ? mono_ms() + timeout_ms : 0;
    long sleep_us = 1000; for (;;) {
        int status = 0; pid_t r = waitpid((pid_t)pid, &status, timeout_ms < 0 ? 0 : WNOHANG); if (r > 0) {
            if (WIFEXITED(status)) { if (out_code) *out_code = WEXITSTATUS(status); if (out_sig) *out_sig = 0; }
            else if (WIFSIGNALED(status)) { if (out_code) *out_code = 0; if (out_sig) *out_sig = WTERMSIG(status); }
            else { if (out_code) *out_code = 0; if (out_sig) *out_sig = 0; }
            return 0;
        }
        if (r < 0) { if (errno == EINTR) continue; return err_ret(errno); }
        if (timeout_ms < 0) continue; if (mono_ms() >= deadline) return -2; struct timespec ts = { 0, sleep_us * 1000 };
        (void)nanosleep(&ts, NULL); sleep_us = sleep_us < 10000 ? sleep_us * 2 : 10000; if (sleep_us > 10000) sleep_us = 10000;
    }
}
int32_t ba_farmos_exec_replace(const uint8_t *argv_bsl, size_t argv_len) {
    bsl_strs argv; memset(&argv, 0, sizeof(argv)); if (parse_bsl(argv_bsl, argv_len, &argv) != 0) { bsl_free(&argv); return -3; }
    if (argv.n == 0) { bsl_free(&argv); return inv_ret(); }
    execv(argv.v[0], argv.v); int e = errno; bsl_free(&argv); return err_ret(e);
}
int32_t ba_farmos_detach_stdout(void) {
    int duped = dup(1); if (duped < 0) return err_ret(errno);
    if (fd_cloexec(duped) != 0) { int e = errno; close(duped); return err_ret(e); }
    int nul = open_cloexec("/dev/null", O_WRONLY, 0); if (nul < 0) { int e = errno; close(duped); return err_ret(e); }
    if (dup2(nul, 1) < 0) { int e = errno; close(nul); close(duped); return err_ret(e); }
    close(nul); return duped;
}
int32_t ba_farmos_env_snapshot(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret(); char **env = os_environ(); size_t count = 0; uint64_t total = 4; while (env && env[count]) {
        size_t l = strlen(env[count]);
        if (count >= (size_t)UINT32_MAX || l > (size_t)UINT32_MAX || total > UINT64_MAX - 4u - (uint64_t)l) return err_ret(EOVERFLOW);
        total += 4u + (uint64_t)l; count++;
    }
    if (!out || (uint64_t)out_len < total) return buf_ret(need_out, total); put_u32le(out, (uint32_t)count); size_t at = 4;
    for (size_t i = 0; i < count; i++) {
        size_t l = strlen(env[i]); put_u32le(out + at, (uint32_t)l); at += 4; memcpy(out + at, env[i], l); at += l;
    }
    *need_out = total; return 0;
}
int32_t ba_farmos_unsetenv(const uint8_t *name, size_t n) {
    char *nbuf = NULL; int prc = dup_path(name, n, 0, &nbuf); if (prc != 0) return prc;
    if (strchr(nbuf, '=') != NULL) { free(nbuf); return inv_ret(); }
    int rc = unsetenv(nbuf), e = errno; free(nbuf); return rc != 0 ? err_ret(e) : 0;
}
void ba_farmos_exit_now(int32_t code) { _exit(code); }
