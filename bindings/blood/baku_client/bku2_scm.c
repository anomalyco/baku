#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <bcrypt.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef WSA_FLAG_NO_HANDLE_INHERIT
#define WSA_FLAG_NO_HANDLE_INHERIT 0x80
#endif

/* Matches baku_client.PollFd (@repr(C), 8 bytes, POSIX event bit numbers). */
typedef struct baku_pollfd {
    int32_t fd;
    int16_t events;
    int16_t revents;
} baku_pollfd_t;

typedef struct baku_sockaddr_un {
    USHORT sun_family;
    char sun_path[108];
} baku_sockaddr_un_t;

#define BAKU_POLLIN  ((int16_t)1)
#define BAKU_POLLOUT ((int16_t)4)
#define BAKU_POLLERR ((int16_t)8)
#define BAKU_POLLHUP ((int16_t)16)
#define BAKU_FD_BASE 3

typedef enum baku_fd_kind {
    BAKU_FD_FREE = 0,
    BAKU_FD_SOCK = 1,
    BAKU_FD_FILE = 2
} baku_fd_kind_t;

typedef struct baku_fd_slot {
    baku_fd_kind_t kind;
    SOCKET sock;
    HANDLE handle;
} baku_fd_slot_t;

static INIT_ONCE g_baku_wsa_once = INIT_ONCE_STATIC_INIT;
static SRWLOCK g_baku_fd_lock = SRWLOCK_INIT;
static baku_fd_slot_t *g_baku_fds = NULL;
static size_t g_baku_fds_cap = 0;

static BOOL CALLBACK baku_wsa_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    WSADATA d;
    return WSAStartup(MAKEWORD(2, 2), &d) == 0 ? TRUE : FALSE;
}

static int baku_wsa_ensure(void) {
    return InitOnceExecuteOnce(&g_baku_wsa_once, baku_wsa_init, NULL, NULL) ? 0 : -1;
}

static int32_t baku_fd_alloc(baku_fd_kind_t kind, SOCKET s, HANDLE h) {
    AcquireSRWLockExclusive(&g_baku_fd_lock);
    size_t idx = g_baku_fds_cap;
    for (size_t i = 0; i < g_baku_fds_cap; i++) {
        if (g_baku_fds[i].kind == BAKU_FD_FREE) { idx = i; break; }
    }
    if (idx == g_baku_fds_cap) {
        size_t next = g_baku_fds_cap == 0 ? 32 : g_baku_fds_cap * 2;
        if (next < g_baku_fds_cap || next > (size_t)(INT32_MAX - BAKU_FD_BASE) ||
            next > SIZE_MAX / sizeof(baku_fd_slot_t)) {
            ReleaseSRWLockExclusive(&g_baku_fd_lock);
            return -1;
        }
        baku_fd_slot_t *grown = (baku_fd_slot_t *)realloc(g_baku_fds, next * sizeof(baku_fd_slot_t));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_baku_fd_lock);
            return -1;
        }
        memset(grown + g_baku_fds_cap, 0, (next - g_baku_fds_cap) * sizeof(baku_fd_slot_t));
        g_baku_fds = grown;
        g_baku_fds_cap = next;
    }
    g_baku_fds[idx].kind = kind;
    g_baku_fds[idx].sock = s;
    g_baku_fds[idx].handle = h;
    ReleaseSRWLockExclusive(&g_baku_fd_lock);
    return (int32_t)(idx + BAKU_FD_BASE);
}

static int baku_fd_get(int32_t fd, baku_fd_slot_t *out) {
    if (fd < BAKU_FD_BASE) return -1;
    size_t idx = (size_t)(fd - BAKU_FD_BASE);
    AcquireSRWLockShared(&g_baku_fd_lock);
    if (idx >= g_baku_fds_cap || g_baku_fds[idx].kind == BAKU_FD_FREE) {
        ReleaseSRWLockShared(&g_baku_fd_lock);
        return -1;
    }
    *out = g_baku_fds[idx];
    ReleaseSRWLockShared(&g_baku_fd_lock);
    return 0;
}

static int baku_fd_take(int32_t fd, baku_fd_slot_t *out) {
    if (fd < BAKU_FD_BASE) return -1;
    size_t idx = (size_t)(fd - BAKU_FD_BASE);
    AcquireSRWLockExclusive(&g_baku_fd_lock);
    if (idx >= g_baku_fds_cap || g_baku_fds[idx].kind == BAKU_FD_FREE) {
        ReleaseSRWLockExclusive(&g_baku_fd_lock);
        return -1;
    }
    *out = g_baku_fds[idx];
    memset(&g_baku_fds[idx], 0, sizeof(baku_fd_slot_t));
    ReleaseSRWLockExclusive(&g_baku_fd_lock);
    return 0;
}

static SOCKET baku_fd_sock(int32_t fd) {
    baku_fd_slot_t e;
    if (baku_fd_get(fd, &e) != 0 || e.kind != BAKU_FD_SOCK) return INVALID_SOCKET;
    return e.sock;
}

static int baku_set_nonblock(SOCKET s) {
    u_long nb = 1;
    return ioctlsocket(s, (long)FIONBIO, &nb) == 0 ? 0 : -1;
}

int32_t baku_scm_dial(int32_t fd, const void *addr, uint32_t addr_len) {
    (void)addr_len;
    SOCKET s = baku_fd_sock(fd);
    if (s == INVALID_SOCKET || !addr) return -1;
    if (connect(s, (const struct sockaddr *)addr, (int)sizeof(baku_sockaddr_un_t)) == 0) {
        return 0;
    }
    return -1;
}

int32_t baku_scm_connect_unix(const void *addr, uint32_t addr_len) {
    (void)addr_len;
    if (!addr || baku_wsa_ensure() != 0) return -1;
    SOCKET s = WSASocketW(
        AF_UNIX, SOCK_STREAM, 0, NULL, 0,
        WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT
    );
    if (s == INVALID_SOCKET) return -1;
    /* Connect before switching to non-blocking so local AF_UNIX completes cleanly. */
    if (connect(s, (const struct sockaddr *)addr, (int)sizeof(baku_sockaddr_un_t)) == SOCKET_ERROR ||
        baku_set_nonblock(s) != 0) {
        (void)closesocket(s);
        return -1;
    }
    int32_t fd = baku_fd_alloc(BAKU_FD_SOCK, s, NULL);
    if (fd < 0) (void)closesocket(s);
    return fd;
}

int32_t baku_poll_fds(baku_pollfd_t *fds, size_t fds_cap, uint32_t nfds, int32_t timeout_ms) {
    if (!fds && nfds > 0) return -1;
    size_t count = (size_t)nfds;
    if (count > fds_cap) count = fds_cap;
    if (count == 0) {
        if (timeout_ms > 0) Sleep((DWORD)timeout_ms);
        return 0;
    }
    if (baku_wsa_ensure() != 0) return -1;
    WSAPOLLFD stack_buf[32];
    WSAPOLLFD *wfds = count <= 32 ? stack_buf : (WSAPOLLFD *)malloc(count * sizeof(WSAPOLLFD));
    if (!wfds) return -1;
    for (size_t i = 0; i < count; i++) {
        SHORT ev = 0;
        if ((fds[i].events & BAKU_POLLIN) != 0) ev = (SHORT)(ev | POLLRDNORM);
        if ((fds[i].events & BAKU_POLLOUT) != 0) ev = (SHORT)(ev | POLLWRNORM);
        wfds[i].fd = fds[i].fd >= 0 ? baku_fd_sock(fds[i].fd) : INVALID_SOCKET;
        wfds[i].events = ev;
        wfds[i].revents = 0;
        fds[i].revents = 0;
    }
    int rc;
    do {
        rc = WSAPoll(wfds, (ULONG)count, (INT)timeout_ms);
    } while (rc == SOCKET_ERROR && WSAGetLastError() == WSAEINTR && timeout_ms == 0);
    if (rc == SOCKET_ERROR) {
        int err = WSAGetLastError();
        if (wfds != stack_buf) free(wfds);
        return err == WSAEINTR ? 0 : -1;
    }
    for (size_t i = 0; i < count; i++) {
        int16_t out = 0;
        if ((wfds[i].revents & (POLLRDNORM | POLLRDBAND)) != 0) out = (int16_t)(out | BAKU_POLLIN);
        if ((wfds[i].revents & POLLWRNORM) != 0) out = (int16_t)(out | BAKU_POLLOUT);
        if ((wfds[i].revents & (POLLERR | POLLNVAL)) != 0) out = (int16_t)(out | BAKU_POLLERR);
        if ((wfds[i].revents & POLLHUP) != 0) out = (int16_t)(out | BAKU_POLLHUP);
        fds[i].revents = out;
    }
    if (wfds != stack_buf) free(wfds);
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
    (void)out_fds;
    (void)out_fds_cap;
    if (out_fd_count) *out_fd_count = 0;
    SOCKET s = baku_fd_sock(fd);
    if (s == INVALID_SOCKET || !buf || buf_cap == 0) return -1;
    int want = buf_cap > (size_t)INT_MAX ? INT_MAX : (int)buf_cap;
    int n = recv(s, (char *)buf, want, 0);
    if (n == SOCKET_ERROR) {
        int err = WSAGetLastError();
        if (err == WSAEWOULDBLOCK || err == WSAEINTR) return -2;
        return -1;
    }
    return (int64_t)n;
}

int64_t baku_scm_send(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t pass_fd) {
    /* Winsock AF_UNIX has no SCM_RIGHTS; BKU2 negotiates inline blobs on Windows. */
    if (pass_fd >= 0) return -1;
    SOCKET s = baku_fd_sock(fd);
    if (s == INVALID_SOCKET || (!buf && buf_len > 0)) return -1;
    if (buf_len == 0) return 0;
    int want = buf_len > (size_t)INT_MAX ? INT_MAX : (int)buf_len;
    int n = send(s, (const char *)buf, want, 0);
    if (n == SOCKET_ERROR) {
        int err = WSAGetLastError();
        if (err == WSAEWOULDBLOCK || err == WSAEINTR) return -2;
        return -1;
    }
    return (int64_t)n;
}

int32_t baku_scm_close_fd(int32_t fd) {
    baku_fd_slot_t e;
    if (baku_fd_take(fd, &e) != 0) return 0;
    if (e.kind == BAKU_FD_SOCK) return closesocket(e.sock) == 0 ? 1 : 0;
    if (e.handle && e.handle != INVALID_HANDLE_VALUE) return CloseHandle(e.handle) ? 1 : 0;
    return 1;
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
    baku_fd_slot_t e;
    if (baku_fd_get(fd, &e) != 0 || e.kind != BAKU_FD_FILE) return 0;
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
        LARGE_INTEGER sz;
        if (GetFileSizeEx(e.handle, &sz) && sz.QuadPart >= 0 && (uint64_t)sz.QuadPart >= map_len) {
            HANDLE map = CreateFileMappingW(e.handle, NULL, PAGE_READONLY, 0, 0, NULL);
            if (map) {
                void *view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, (SIZE_T)map_len);
                if (view) {
                    memcpy(out, ((const uint8_t *)view) + (size_t)slice_offset, (size_t)slice_len);
                    (void)UnmapViewOfFile(view);
                    ok = 1;
                }
                (void)CloseHandle(map);
            }
        }
    }
    if (close_after != 0) (void)baku_scm_close_fd(fd);
    return (int32_t)ok;
}

int64_t baku_scm_fd_size(int32_t fd) {
    baku_fd_slot_t e;
    if (baku_fd_get(fd, &e) != 0 || e.kind != BAKU_FD_FILE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(e.handle, &sz) || sz.QuadPart < 0) return -1;
    return (int64_t)sz.QuadPart;
}

int32_t baku_scm_mem_fd(const uint8_t *bytes, size_t len) {
    if (!bytes && len > 0) return -1;
    wchar_t dir[MAX_PATH];
    DWORD dl = GetTempPathW(MAX_PATH, dir);
    if (dl == 0 || dl >= MAX_PATH) return -1;
    wchar_t path[MAX_PATH];
    uint64_t rnd = 0;
    (void)BCryptGenRandom(NULL, (PUCHAR)&rnd, (ULONG)sizeof(rnd), BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (_snwprintf(path, MAX_PATH, L"%lsbaku-scm-%lx-%016llx.tmp",
                   dir, (unsigned long)GetCurrentProcessId(), (unsigned long long)rnd) <= 0) {
        return -1;
    }
    path[MAX_PATH - 1] = L'\0';
    HANDLE h = CreateFileW(
        path, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_NEW,
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL
    );
    if (h == INVALID_HANDLE_VALUE) return -1;
    size_t off = 0;
    while (off < len) {
        DWORD want = (len - off) > 0x40000000u ? 0x40000000u : (DWORD)(len - off);
        DWORD wrote = 0;
        if (!WriteFile(h, bytes + off, want, &wrote, NULL) || wrote == 0) {
            (void)CloseHandle(h);
            return -1;
        }
        off += (size_t)wrote;
    }
    LARGE_INTEGER zero;
    zero.QuadPart = 0;
    (void)SetFilePointerEx(h, zero, NULL, FILE_BEGIN);
    int32_t fd = baku_fd_alloc(BAKU_FD_FILE, INVALID_SOCKET, h);
    if (fd < 0) (void)CloseHandle(h);
    return fd;
}

int32_t baku_scm_socketpair(int32_t *pair, size_t pair_cap) {
    if (!pair || pair_cap < 2 || baku_wsa_ensure() != 0) return 0;
    wchar_t wdir[MAX_PATH];
    DWORD dl = GetEnvironmentVariableW(L"BAKU_RUNTIME_DIR", wdir, MAX_PATH);
    if (dl == 0 || dl >= MAX_PATH) dl = GetTempPathW(MAX_PATH, wdir);
    if (dl == 0 || dl >= MAX_PATH) return 0;
    char dir[MAX_PATH * 3];
    int un = WideCharToMultiByte(CP_UTF8, 0, wdir, -1, dir, (int)sizeof(dir), NULL, NULL);
    if (un <= 1) return 0;
    size_t dlen = (size_t)(un - 1);
    while (dlen > 0 && (dir[dlen - 1] == '\\' || dir[dlen - 1] == '/')) dir[--dlen] = '\0';

    baku_sockaddr_un_t addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    uint64_t rnd = 0;
    (void)BCryptGenRandom(NULL, (PUCHAR)&rnd, (ULONG)sizeof(rnd), BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    int pn = snprintf(addr.sun_path, sizeof(addr.sun_path), "%s\\bku-%lx-%016llx",
                      dir, (unsigned long)GetCurrentProcessId(), (unsigned long long)rnd);
    if (pn <= 0 || (size_t)pn >= sizeof(addr.sun_path)) return 0;

    SOCKET lst = WSASocketW(AF_UNIX, SOCK_STREAM, 0, NULL, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
    SOCKET a = INVALID_SOCKET, b = INVALID_SOCKET;
    if (lst == INVALID_SOCKET) return 0;
    if (bind(lst, (const struct sockaddr *)&addr, (int)sizeof(addr)) == SOCKET_ERROR ||
        listen(lst, 1) == SOCKET_ERROR) {
        (void)closesocket(lst);
        (void)DeleteFileA(addr.sun_path);
        return 0;
    }
    a = WSASocketW(AF_UNIX, SOCK_STREAM, 0, NULL, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
    if (a == INVALID_SOCKET ||
        connect(a, (const struct sockaddr *)&addr, (int)sizeof(addr)) == SOCKET_ERROR) {
        goto fail;
    }
    b = accept(lst, NULL, NULL);
    if (b == INVALID_SOCKET) goto fail;
    (void)SetHandleInformation((HANDLE)(uintptr_t)b, HANDLE_FLAG_INHERIT, 0);
    (void)closesocket(lst);
    lst = INVALID_SOCKET;
    (void)DeleteFileA(addr.sun_path);
    if (baku_set_nonblock(a) != 0 || baku_set_nonblock(b) != 0) goto fail;
    int32_t fa = baku_fd_alloc(BAKU_FD_SOCK, a, NULL);
    if (fa < 0) goto fail;
    int32_t fb = baku_fd_alloc(BAKU_FD_SOCK, b, NULL);
    if (fb < 0) { (void)baku_scm_close_fd(fa); a = INVALID_SOCKET; goto fail; }
    pair[0] = fa;
    pair[1] = fb;
    return 1;

fail:
    if (b != INVALID_SOCKET) (void)closesocket(b);
    if (a != INVALID_SOCKET) (void)closesocket(a);
    if (lst != INVALID_SOCKET) { (void)closesocket(lst); (void)DeleteFileA(addr.sun_path); }
    return 0;
}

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
    DWORD hsz = (DWORD)(sizeof(htmp) - 1);
    if (!GetComputerNameExA(ComputerNameDnsHostname, htmp, &hsz) || htmp[0] == '\0') {
        memcpy(htmp, "localhost", 9);
    }
    for (size_t i = 0; htmp[i] != '\0'; i++) {
        if (htmp[i] == '.') { htmp[i] = '\0'; break; }
    }
    size_t hlen = strlen(htmp);
    if (hlen > host_cap) hlen = host_cap;
    memcpy(host_buf, htmp, hlen);

    char ctmp[128];
    memset(ctmp, 0, sizeof(ctmp));
    DWORD csz = (DWORD)(sizeof(ctmp) - 1);
    if (RegGetValueA(
            HKEY_LOCAL_MACHINE,
            "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
            "ProcessorNameString",
            RRF_RT_REG_SZ, NULL, ctmp, &csz
        ) != ERROR_SUCCESS || ctmp[0] == '\0') {
        memcpy(ctmp, "Local CPU", 9);
    }
#if defined(_M_ARM64) || defined(__aarch64__)
    const char *plat = "Windows arm64";
#else
    const char *plat = "Windows x86_64";
#endif
    char full_chip[192];
    int written = snprintf(full_chip, sizeof(full_chip), "%s  \xc2\xb7  %s", plat, ctmp);
    size_t out_clen = written > 0 ? (size_t)written : strlen(ctmp);
    if (out_clen >= sizeof(full_chip)) out_clen = sizeof(full_chip) - 1;
    if (out_clen > chip_cap) out_clen = chip_cap;
    memcpy(chip_buf, full_chip, out_clen);

    out_lens[0] = (int32_t)hlen;
    out_lens[1] = (int32_t)out_clen;
    return 1;
}

#else /* POSIX */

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

int32_t baku_scm_dial(int32_t fd, const void *addr, uint32_t addr_len) {
    if (fd < 0 || !addr) return -1;
    return connect((int)fd, (const struct sockaddr *)addr, (socklen_t)addr_len) == 0 ? 0 : -1;
}

int32_t baku_scm_connect_unix(const void *addr, uint32_t addr_len) {
    if (!addr) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    set_cloexec(fd);
    set_nonblock(fd);
    if (connect(fd, (const struct sockaddr *)addr, (socklen_t)addr_len) != 0) {
        (void)close(fd);
        return -1;
    }
    return (int32_t)fd;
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

#endif /* _WIN32 */
