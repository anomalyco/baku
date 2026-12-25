/* AF_UNIX server socket, I/O, and signal helpers for pure-Blood ba-daemon.
 * Portable across Linux x86-64 and macOS arm64 (C11). */

#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define DSOCK_POLLIN_BIT  ((int16_t)1)
#define DSOCK_POLLOUT_BIT ((int16_t)4)
#define DSOCK_POLLERR_BIT ((int16_t)8)
#define DSOCK_STACK_PFDS  64

static volatile sig_atomic_t g_stop_sig = 0;
static _Thread_local int g_last_errno = 0;

static void dsock_handle_stop(int sig) {
    if (g_stop_sig == 0) {
        g_stop_sig = (sig_atomic_t)sig;
    }
}

static uint64_t dsock_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static int dsock_remaining_ms(int32_t timeout_ms, uint64_t deadline_ms) {
    if (timeout_ms < 0) {
        return -1;
    }
    if (timeout_ms == 0) {
        return 0;
    }
    uint64_t now = dsock_now_ms();
    if (now >= deadline_ms) {
        return 0;
    }
    uint64_t rem = deadline_ms - now;
    if (rem > (uint64_t)INT_MAX) {
        return INT_MAX;
    }
    return (int)rem;
}

static int dsock_set_cloexec(int fd) {
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0) {
        g_last_errno = errno;
        return -1;
    }
    if (fcntl(fd, F_SETFD, flags | FD_CLOEXEC) < 0) {
        g_last_errno = errno;
        return -1;
    }
    return 0;
}

static void dsock_set_nosigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#else
    (void)fd;
#endif
}

static size_t dsock_clamp_io(size_t want) {
#ifdef SSIZE_MAX
    if (want > (size_t)SSIZE_MAX) {
        return (size_t)SSIZE_MAX;
    }
#endif
    return want;
}

/* Nonblocking single read: uses recv(..., MSG_DONTWAIT) on sockets, and
 * temporarily toggles O_NONBLOCK for non-socket fds (pipes/files). */
static ssize_t dsock_read_nb_fd(int fd, uint8_t *buf, size_t want) {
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
}

/* Nonblocking single write: uses send(..., MSG_DONTWAIT | MSG_NOSIGNAL) on
 * sockets, and temporarily toggles O_NONBLOCK for non-socket fds. */
static ssize_t dsock_write_nb_fd(int fd, const uint8_t *buf, size_t want) {
    int send_flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
    send_flags |= MSG_NOSIGNAL;
#endif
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
}

static void dsock_put_u64_le(uint8_t *dst, uint64_t v) {
    dst[0] = (uint8_t)(v & 0xffU);
    dst[1] = (uint8_t)((v >> 8) & 0xffU);
    dst[2] = (uint8_t)((v >> 16) & 0xffU);
    dst[3] = (uint8_t)((v >> 24) & 0xffU);
    dst[4] = (uint8_t)((v >> 32) & 0xffU);
    dst[5] = (uint8_t)((v >> 40) & 0xffU);
    dst[6] = (uint8_t)((v >> 48) & 0xffU);
    dst[7] = (uint8_t)((v >> 56) & 0xffU);
}

static char *dsock_dup_cpath(const uint8_t *path, size_t path_len) {
    if (!path || path_len == 0) {
        g_last_errno = EINVAL;
        return NULL;
    }
    if (memchr(path, '\0', path_len) != NULL) {
        g_last_errno = EINVAL;
        return NULL;
    }
    if (path_len == SIZE_MAX) {
        g_last_errno = ENAMETOOLONG;
        return NULL;
    }
    char *copy = (char *)malloc(path_len + 1);
    if (!copy) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    memcpy(copy, path, path_len);
    copy[path_len] = '\0';
    return copy;
}

static int dsock_mkdir_one(const char *dir) {
    if (mkdir(dir, 0700) == 0) {
        return 0;
    }
    if (errno == EEXIST) {
        struct stat st;
        if (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) {
            return 0;
        }
        g_last_errno = ENOTDIR;
        return -1;
    }
    g_last_errno = errno;
    return -1;
}

int32_t ba_dsock_last_errno(void) {
    return (int32_t)g_last_errno;
}

void ba_dsock_close(int32_t fd) {
    if (fd >= 0) {
        (void)close((int)fd);
    }
}

int32_t ba_dsock_set_blocking(int32_t fd, int32_t blocking) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    int flags = fcntl((int)fd, F_GETFL);
    if (flags < 0) {
        g_last_errno = errno;
        return -1;
    }
    int next = blocking ? (flags & ~O_NONBLOCK) : (flags | O_NONBLOCK);
    if (next != flags && fcntl((int)fd, F_SETFL, next) < 0) {
        g_last_errno = errno;
        return -1;
    }
    return 0;
}

int64_t ba_dsock_recv_nb(int32_t fd, uint8_t *buf, size_t buf_cap) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (buf_cap == 0) {
        return 0;
    }
    if (!buf) {
        g_last_errno = EINVAL;
        return -1;
    }
    size_t want = dsock_clamp_io(buf_cap);
    ssize_t r = dsock_read_nb_fd((int)fd, buf, want);
    if (r > 0) {
        return (int64_t)r;
    }
    if (r == 0) {
        return 0;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
        return -2;
    }
    g_last_errno = errno;
    return -1;
}

int64_t ba_dsock_send_nb(int32_t fd, const uint8_t *buf, size_t buf_len, uint64_t off) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (off >= (uint64_t)buf_len) {
        return 0;
    }
    if (!buf) {
        g_last_errno = EINVAL;
        return -1;
    }
    dsock_set_nosigpipe((int)fd);
    size_t want = dsock_clamp_io(buf_len - (size_t)off);
    ssize_t w = dsock_write_nb_fd((int)fd, buf + (size_t)off, want);
    if (w > 0) {
        return (int64_t)w;
    }
    if (w == 0) {
        g_last_errno = EPIPE;
        return -1;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
        return -2;
    }
    g_last_errno = errno;
    return -1;
}

int64_t ba_dsock_read_exact(int32_t fd, uint8_t *buf, size_t buf_cap, uint64_t n, int32_t timeout_ms) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (n == 0) {
        return 0;
    }
    if (!buf || n > (uint64_t)buf_cap || n > (uint64_t)INT64_MAX) {
        g_last_errno = EINVAL;
        return -1;
    }

    uint64_t deadline_ms = 0;
    if (timeout_ms > 0) {
        deadline_ms = dsock_now_ms() + (uint64_t)timeout_ms;
    }

    uint64_t got = 0;
    while (got < n) {
        int wait_ms = dsock_remaining_ms(timeout_ms, deadline_ms);
        if (timeout_ms > 0 && wait_ms == 0) {
            g_last_errno = ETIMEDOUT;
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
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
        if (prc == 0) {
            g_last_errno = ETIMEDOUT;
            return -1;
        }
        if ((pfd.revents & POLLNVAL) != 0) {
            g_last_errno = EBADF;
            return -1;
        }

        size_t want = dsock_clamp_io((size_t)(n - got));
        ssize_t r = dsock_read_nb_fd((int)fd, buf + got, want);
        if (r > 0) {
            got += (uint64_t)r;
        } else if (r == 0) {
            return got == 0 ? 0 : -2;
        } else {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (timeout_ms == 0) {
                    g_last_errno = EAGAIN;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
    }
    return (int64_t)n;
}

int64_t ba_dsock_write_all(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t timeout_ms) {
    if (fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if (buf_len == 0) {
        return 0;
    }
    if (!buf || buf_len > (size_t)INT64_MAX) {
        g_last_errno = EINVAL;
        return -1;
    }

    dsock_set_nosigpipe((int)fd);

    uint64_t deadline_ms = 0;
    if (timeout_ms > 0) {
        deadline_ms = dsock_now_ms() + (uint64_t)timeout_ms;
    }

    size_t sent = 0;
    while (sent < buf_len) {
        int wait_ms = dsock_remaining_ms(timeout_ms, deadline_ms);
        if (timeout_ms > 0 && wait_ms == 0) {
            g_last_errno = ETIMEDOUT;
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
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
        if (prc == 0) {
            g_last_errno = ETIMEDOUT;
            return -1;
        }
        if ((pfd.revents & POLLNVAL) != 0) {
            g_last_errno = EBADF;
            return -1;
        }

        size_t want = dsock_clamp_io(buf_len - sent);
        ssize_t w = dsock_write_nb_fd((int)fd, buf + sent, want);
        if (w > 0) {
            sent += (size_t)w;
        } else if (w == 0) {
            g_last_errno = EPIPE;
            return -1;
        } else {
            if (errno == EINTR) {
                if (g_stop_sig != 0) {
                    g_last_errno = EINTR;
                    return -1;
                }
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (timeout_ms == 0) {
                    g_last_errno = EAGAIN;
                    return -1;
                }
                continue;
            }
            g_last_errno = errno;
            return -1;
        }
    }
    return (int64_t)buf_len;
}

int32_t ba_dsock_mkdir_parent_0700(const uint8_t *path, size_t path_len) {
    char *copy = dsock_dup_cpath(path, path_len);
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

    for (char *p = copy + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (dsock_mkdir_one(copy) < 0) {
                free(copy);
                return -1;
            }
            *p = '/';
        }
    }
    if (dsock_mkdir_one(copy) < 0) {
        free(copy);
        return -1;
    }
    (void)chmod(copy, 0700);
    free(copy);
    return 0;
}

int32_t ba_dsock_unlink_path(const uint8_t *path, size_t path_len) {
    char *copy = dsock_dup_cpath(path, path_len);
    if (!copy) {
        return -1;
    }
    int rc = unlink(copy);
    int saved = errno;
    free(copy);
    if (rc == 0 || saved == ENOENT) {
        return 0;
    }
    g_last_errno = saved;
    return -1;
}

/* Match crates/ba-daemon/src/lib.rs::file_identity (std::fs::metadata -> stat). */
int32_t ba_dsock_stat_id(const uint8_t *path, size_t path_len, uint8_t *out16, size_t out16_len) {
    if (!out16 || out16_len < 16) {
        g_last_errno = EINVAL;
        return -1;
    }
    char *copy = dsock_dup_cpath(path, path_len);
    if (!copy) {
        return -1;
    }
    struct stat st;
    int rc = stat(copy, &st);
    int saved = errno;
    free(copy);
    if (rc != 0) {
        g_last_errno = saved;
        return -1;
    }
    dsock_put_u64_le(out16, (uint64_t)st.st_dev);
    dsock_put_u64_le(out16 + 8, (uint64_t)st.st_ino);
    return 0;
}

int32_t ba_dsock_listen_unix(const uint8_t *path, size_t path_len, int32_t backlog) {
    if (!path || path_len == 0 || memchr(path, '\0', path_len) != NULL) {
        g_last_errno = EINVAL;
        return -1;
    }

    struct sockaddr_un addr;
    if (path_len >= sizeof(addr.sun_path)) {
        g_last_errno = ENAMETOOLONG;
        return -1;
    }

    if (ba_dsock_mkdir_parent_0700(path, path_len) < 0) {
        return -1;
    }
    if (ba_dsock_unlink_path(path, path_len) < 0) {
        return -1;
    }

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        g_last_errno = errno;
        return -1;
    }
    if (dsock_set_cloexec(fd) < 0) {
        int saved = g_last_errno;
        (void)close(fd);
        g_last_errno = saved;
        return -1;
    }

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = '\0';

    socklen_t addr_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + path_len + 1);
    if (bind(fd, (struct sockaddr *)&addr, addr_len) < 0) {
        g_last_errno = errno;
        (void)close(fd);
        return -1;
    }
    if (chmod(addr.sun_path, 0600) < 0) {
        g_last_errno = errno;
        (void)close(fd);
        (void)unlink(addr.sun_path);
        return -1;
    }

    int bl = backlog > 0 ? (int)backlog : 128;
    if (listen(fd, bl) < 0) {
        g_last_errno = errno;
        (void)close(fd);
        (void)unlink(addr.sun_path);
        return -1;
    }
    if (ba_dsock_set_blocking((int32_t)fd, 0) < 0) {
        int saved = g_last_errno;
        (void)close(fd);
        (void)unlink(addr.sun_path);
        g_last_errno = saved;
        return -1;
    }

    return (int32_t)fd;
}

int32_t ba_dsock_accept_unix(int32_t listen_fd) {
    if (listen_fd < 0) {
        g_last_errno = EBADF;
        return -1;
    }
    int cfd = accept((int)listen_fd, NULL, NULL);
    if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            return -2;
        }
        g_last_errno = errno;
        return -1;
    }
    if (dsock_set_cloexec(cfd) < 0) {
        int saved = g_last_errno;
        (void)close(cfd);
        g_last_errno = saved;
        return -1;
    }
    dsock_set_nosigpipe(cfd);
    if (ba_dsock_set_blocking((int32_t)cfd, 0) < 0) {
        int saved = g_last_errno;
        (void)close(cfd);
        g_last_errno = saved;
        return -1;
    }
    return (int32_t)cfd;
}

int32_t ba_dsock_poll_read(int32_t fd, int32_t timeout_ms) {
    if (fd < 0) {
        g_last_errno = EBADF;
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
        g_last_errno = errno;
        return -1;
    }
    if (rc == 0) {
        return 0;
    }
    if ((pfd.revents & POLLNVAL) != 0) {
        g_last_errno = EBADF;
        return -1;
    }
    if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
        return 1;
    }
    return 0;
}

int32_t ba_dsock_poll_many(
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
        g_last_errno = EINVAL;
        return -1;
    }
    if (count > 0 && (!fds || !events || !revents)) {
        g_last_errno = EINVAL;
        return -1;
    }

    struct pollfd stack_pfds[DSOCK_STACK_PFDS];
    struct pollfd *pfds = stack_pfds;
    if (count > DSOCK_STACK_PFDS) {
        if (count > SIZE_MAX / sizeof(struct pollfd)) {
            g_last_errno = ENOMEM;
            return -1;
        }
        pfds = (struct pollfd *)malloc(count * sizeof(struct pollfd));
        if (!pfds) {
            g_last_errno = ENOMEM;
            return -1;
        }
    }

    for (size_t i = 0; i < count; i++) {
        short ev = 0;
        if ((events[i] & DSOCK_POLLIN_BIT) != 0) {
            ev = (short)(ev | POLLIN);
        }
        if ((events[i] & DSOCK_POLLOUT_BIT) != 0) {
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
        g_last_errno = saved;
        return -1;
    }

    for (size_t i = 0; i < count; i++) {
        int16_t out = 0;
        if ((pfds[i].revents & POLLIN) != 0) {
            out = (int16_t)(out | DSOCK_POLLIN_BIT);
        }
        if ((pfds[i].revents & POLLOUT) != 0) {
            out = (int16_t)(out | DSOCK_POLLOUT_BIT);
        }
        if ((pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            out = (int16_t)(out | DSOCK_POLLERR_BIT);
        }
        revents[i] = out;
    }

    if (pfds != stack_pfds) {
        free(pfds);
    }
    return (int32_t)rc;
}

int32_t ba_dsock_install_signals(void) {
    g_stop_sig = 0;

    struct sigaction ign;
    memset(&ign, 0, sizeof(ign));
    ign.sa_handler = SIG_IGN;
    if (sigemptyset(&ign.sa_mask) < 0 || sigaction(SIGPIPE, &ign, NULL) < 0) {
        g_last_errno = errno;
        return -1;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = dsock_handle_stop;
    sa.sa_flags = 0; /* Deliberately omit SA_RESTART so poll() wakes cleanly. */
    if (sigemptyset(&sa.sa_mask) < 0) {
        g_last_errno = errno;
        return -1;
    }

    const int sigs[3] = { SIGINT, SIGTERM, SIGHUP };
    for (size_t i = 0; i < 3; i++) {
        if (sigaction(sigs[i], &sa, NULL) < 0) {
            g_last_errno = errno;
            return -1;
        }
    }
    return 0;
}

int32_t ba_dsock_signal_received(void) {
    return (int32_t)g_stop_sig;
}

static int dsock_parse_fd_name(const char *name, int *out_fd) {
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

void ba_dsock_close_inherited_fds(void) {
#ifdef __linux__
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
        if (!dsock_parse_fd_name(ent->d_name, &fd)) {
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

uint32_t ba_dsock_getpid(void) {
    return (uint32_t)getpid();
}

void ba_dsock_flush_stdout(void) {
    (void)fflush(stdout);
}
