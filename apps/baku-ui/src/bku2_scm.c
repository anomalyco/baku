#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static void set_cloexec(int fd) {
    if (fd < 0) return;
    int flags = fcntl(fd, F_GETFD);
    if (flags >= 0) {
        (void)fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    }
}

static void set_nonblock(int fd) {
    if (fd < 0) return;
    int flags = fcntl(fd, F_GETFL);
    if (flags >= 0) {
        (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

int32_t baku_poll_fds(struct pollfd *fds, size_t fds_cap, uint32_t nfds, int32_t timeout_ms) {
    if (!fds && nfds > 0) return -1;
    size_t count = (size_t)nfds;
    if (count > fds_cap) count = fds_cap;
    int rc;
    do {
        rc = poll(fds, (nfds_t)count, (int)timeout_ms);
    } while (rc < 0 && errno == EINTR && timeout_ms == 0);
    if (rc < 0 && errno == EINTR) return 0;
    return (int32_t)rc;
}

int64_t baku_scm_recv(
    int32_t fd,
    uint8_t *buf,
    size_t buf_cap,
    int32_t *out_fds,
    size_t out_fds_cap,
    int32_t *out_fd_count
) {
    if (out_fd_count) *out_fd_count = 0;
    if (fd < 0 || !buf || buf_cap == 0) return -1;

    struct iovec iov;
    iov.iov_base = buf;
    iov.iov_len = buf_cap;

    union {
        struct cmsghdr align;
        char control[CMSG_SPACE(sizeof(int) * 16)];
    } cmsg_buf;
    memset(&cmsg_buf, 0, sizeof(cmsg_buf));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.control;
    msg.msg_controllen = sizeof(cmsg_buf.control);

    int flags = 0;
#ifdef MSG_CMSG_CLOEXEC
    flags |= MSG_CMSG_CLOEXEC;
#endif

    ssize_t n = recvmsg((int)fd, &msg, flags);
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            return -2;
        }
        return -1;
    }

    size_t stored = 0;
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg != NULL; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            if (cmsg->cmsg_len < CMSG_LEN(0)) continue;
            size_t payload = (size_t)cmsg->cmsg_len - (size_t)CMSG_LEN(0);
            size_t count = payload / sizeof(int);
            const unsigned char *raw_fds = CMSG_DATA(cmsg);
            for (size_t i = 0; i < count; i++) {
                int received_fd = -1;
                memcpy(&received_fd, raw_fds + i * sizeof(int), sizeof(int));
                if (received_fd < 0) continue;
                set_cloexec(received_fd);
                if (out_fds && stored < out_fds_cap) {
                    out_fds[stored++] = (int32_t)received_fd;
                } else {
                    (void)close(received_fd);
                }
            }
        }
    }
    if (out_fd_count) *out_fd_count = (int32_t)stored;
    if ((msg.msg_flags & MSG_CTRUNC) != 0) {
        for (size_t i = 0; i < stored; i++) {
            (void)close((int)out_fds[i]);
        }
        if (out_fd_count) *out_fd_count = 0;
        return -1;
    }
    return (int64_t)n;
}

int64_t baku_scm_send(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t pass_fd) {
    if (fd < 0 || (!buf && buf_len > 0)) return -1;

    struct iovec iov;
    iov.iov_base = (void *)(uintptr_t)buf;
    iov.iov_len = buf_len;

    union {
        struct cmsghdr align;
        char control[CMSG_SPACE(sizeof(int))];
    } cmsg_buf;
    memset(&cmsg_buf, 0, sizeof(cmsg_buf));

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    if (pass_fd >= 0) {
        msg.msg_control = cmsg_buf.control;
        msg.msg_controllen = sizeof(cmsg_buf.control);
        struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(sizeof(int));
        int raw_fd = (int)pass_fd;
        memcpy(CMSG_DATA(cmsg), &raw_fd, sizeof(int));
    }

    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    ssize_t n = sendmsg((int)fd, &msg, flags);
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
            return -2;
        }
        return -1;
    }
    return (int64_t)n;
}

int32_t baku_scm_read_slice(
    int32_t fd,
    uint64_t map_len,
    uint64_t slice_offset,
    uint64_t slice_len,
    uint8_t *out,
    size_t out_cap,
    uint32_t close_after
) {
    if (fd < 0) return 0;
    int ok = 0;
    if (slice_len == 0 && slice_offset <= map_len) {
        ok = 1;
    } else if (
        out != NULL &&
        map_len > 0 &&
        slice_offset <= map_len &&
        slice_len <= map_len - slice_offset &&
        slice_len <= (uint64_t)out_cap &&
        map_len <= (uint64_t)SIZE_MAX
    ) {
        struct stat st;
        if (fstat((int)fd, &st) == 0 && st.st_size >= 0 && (uint64_t)st.st_size >= map_len) {
            void *mapped = mmap(NULL, (size_t)map_len, PROT_READ, MAP_SHARED, (int)fd, 0);
            if (mapped != MAP_FAILED) {
                memcpy(out, ((const uint8_t *)mapped) + (size_t)slice_offset, (size_t)slice_len);
                (void)munmap(mapped, (size_t)map_len);
                ok = 1;
            }
        }
    }
    if (close_after != 0) {
        (void)close((int)fd);
    }
    return (int32_t)ok;
}

int64_t baku_scm_fd_size(int32_t fd) {
    if (fd < 0) return -1;
    struct stat st;
    if (fstat((int)fd, &st) != 0 || st.st_size < 0) return -1;
    return (int64_t)st.st_size;
}

int32_t baku_scm_close_fd(int32_t fd) {
    if (fd < 0) return 0;
    return close((int)fd) == 0 ? 1 : 0;
}

int32_t baku_scm_mem_fd(const uint8_t *bytes, size_t len) {
    char tmpl[] = "/tmp/baku-scm-XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return -1;
    (void)unlink(tmpl);
    set_cloexec(fd);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, bytes + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            return -1;
        }
        off += (size_t)w;
    }
    (void)lseek(fd, 0, SEEK_SET);
    return (int32_t)fd;
}

int32_t baku_scm_socketpair(int32_t *pair, size_t pair_cap) {
    if (!pair || pair_cap < 2) return 0;
    int fds[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 0;
    set_cloexec(fds[0]);
    set_cloexec(fds[1]);
    set_nonblock(fds[0]);
    set_nonblock(fds[1]);
    pair[0] = (int32_t)fds[0];
    pair[1] = (int32_t)fds[1];
    return 1;
}

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <stdio.h>

int32_t baku_scm_host_info(
    uint8_t *host_buf,
    size_t host_cap,
    uint8_t *chip_buf,
    size_t chip_cap,
    int32_t *out_lens,
    size_t out_lens_cap
) {
    if (!host_buf || host_cap == 0 || !chip_buf || chip_cap == 0 || !out_lens || out_lens_cap < 2) {
        return 0;
    }
    char htmp[128];
    memset(htmp, 0, sizeof(htmp));
    if (gethostname(htmp, sizeof(htmp) - 1) != 0 || htmp[0] == '\0') {
        memcpy(htmp, "localhost", 9);
    }
    for (size_t i = 0; htmp[i] != '\0'; i++) {
        if (htmp[i] == '.') {
            htmp[i] = '\0';
            break;
        }
    }
    size_t hlen = strlen(htmp);
    if (hlen > host_cap) hlen = host_cap;
    memcpy(host_buf, htmp, hlen);

    char ctmp[128];
    memset(ctmp, 0, sizeof(ctmp));
#ifdef __APPLE__
    size_t clen = sizeof(ctmp) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", ctmp, &clen, NULL, 0) != 0 || ctmp[0] == '\0') {
        memcpy(ctmp, "Apple Silicon", 13);
    }
#else
    FILE *fp = fopen("/proc/cpuinfo", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "model name", 10) == 0) {
                const char *colon = strchr(line, ':');
                if (colon) {
                    colon++;
                    while (*colon == ' ' || *colon == '\t') colon++;
                    size_t n = strlen(colon);
                    while (n > 0 && (colon[n - 1] == '\n' || colon[n - 1] == '\r' || colon[n - 1] == ' ')) n--;
                    if (n >= sizeof(ctmp)) n = sizeof(ctmp) - 1;
                    memcpy(ctmp, colon, n);
                    ctmp[n] = '\0';
                    break;
                }
            }
        }
        fclose(fp);
    }
    if (ctmp[0] == '\0') {
        memcpy(ctmp, "Local CPU", 9);
    }
#endif
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
    const char *plat = "macOS arm64";
#elif defined(__APPLE__)
    const char *plat = "macOS x86_64";
#elif defined(__aarch64__) || defined(__arm64__)
    const char *plat = "Linux arm64";
#else
    const char *plat = "Linux x86_64";
#endif
    char full_chip[192];
    int written = snprintf(full_chip, sizeof(full_chip), "%s  ·  %s", plat, ctmp);
    size_t out_clen = written > 0 ? (size_t)written : strlen(ctmp);
    if (out_clen >= sizeof(full_chip)) out_clen = sizeof(full_chip) - 1;
    if (out_clen > chip_cap) out_clen = chip_cap;
    memcpy(chip_buf, full_chip, out_clen);

    out_lens[0] = (int32_t)hlen;
    out_lens[1] = (int32_t)out_clen;
    return 1;
}