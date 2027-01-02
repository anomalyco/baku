// SPDX-License-Identifier: MIT
// Windows OS shim for the pure-Blood farm runtime: AF_UNIX helpers, timed descriptor I/O,
// anchored nofollow file operations, locks, sandboxed process launch, startup environment,
// DPAPI secret protection, and dynamically tracked Job Objects.
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _CRT_NONSTDC_NO_DEPRECATE
#define _CRT_NONSTDC_NO_DEPRECATE
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <afunix.h>
#include <wincrypt.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <process.h>
#include <wchar.h>
#ifndef ELOOP
#define ELOOP 114
#endif
#ifndef ENAMETOOLONG
#define ENAMETOOLONG 38
#endif
#ifndef ENOTSUP
#define ENOTSUP 95
#endif
#ifndef EWOULDBLOCK
#define EWOULDBLOCK EAGAIN
#endif

static _Thread_local int g_err;
static int err_ret(int e) { g_err = e; return -1; }
static int inv_ret(void) { g_err = EINVAL; return -3; }
static int buf_ret(uint64_t *out_len, uint64_t need) { if (out_len) *out_len = need; g_err = ENOSPC; return -4; }
static void put_u32le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static void put_u64le(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static uint32_t get_u32le(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static int pack_stat(uint8_t *out, size_t n, uint32_t kind, uint32_t mode, uint32_t uid, uint32_t nlink,
                     uint64_t size, uint64_t dev, uint64_t ino, int64_t mtime) {
    if (!out || n < 48u) { g_err = EINVAL; return -4; }
    put_u32le(out, kind); put_u32le(out + 4, mode); put_u32le(out + 8, uid); put_u32le(out + 12, nlink);
    put_u64le(out + 16, size); put_u64le(out + 24, dev); put_u64le(out + 32, ino); put_u64le(out + 40, mtime < 0 ? 0u : (uint64_t)mtime); return 0;
}
typedef struct bsl_strs { char **v; size_t n; char *storage; } bsl_strs;
static void bsl_free(bsl_strs *b) { free(b->storage); free(b->v); b->v = NULL; b->storage = NULL; b->n = 0; }
static int parse_bsl(const uint8_t *data, size_t len, bsl_strs *out) {
    memset(out, 0, sizeof(*out)); if (!data && len > 0) return inv_ret(); if (len == 0) { out->v = calloc(1, sizeof(char *)); return out->v ? 0 : err_ret(ENOMEM); }
    if (len < 4u) return inv_ret();
    uint32_t count = get_u32le(data); if ((uint64_t)count > (uint64_t)(len - 4u) / 4u || (size_t)count > SIZE_MAX / sizeof(char *) - 1u) return inv_ret();
    size_t off = 4u, total = 0u; for (uint32_t i = 0; i < count; i++) { if (len - off < 4u) return inv_ret();
        uint32_t l = get_u32le(data + off); off += 4u; if ((size_t)l > len - off || memchr(data + off, 0, l) != NULL) return inv_ret();
        if ((size_t)l + 1u > SIZE_MAX - total) return err_ret(ENOMEM); total += (size_t)l + 1u; off += (size_t)l;
    }
    if (off != len) return inv_ret(); out->v = calloc((size_t)count + 1u, sizeof(char *)); out->storage = malloc(total ? total : 1u);
    if (!out->v || !out->storage) { bsl_free(out); return err_ret(ENOMEM); }
    off = 4u; size_t at = 0u; for (uint32_t i = 0; i < count; i++) { uint32_t l = get_u32le(data + off); off += 4u; out->v[i] = out->storage + at;
        memcpy(out->storage + at, data + off, l); out->storage[at + l] = 0; at += (size_t)l + 1u; off += (size_t)l;
    }
    out->n = count; return 0;
}
static int dup_path(const uint8_t *p, size_t n, int is_name, char **out) {
    *out = NULL;
    if (!p || n == 0 || memchr(p, 0, n) != NULL) return inv_ret(); if (is_name && (memchr(p, '/', n) != NULL || memchr(p, '\\', n) != NULL || memchr(p, ':', n) != NULL ||
                     (n == 1u && p[0] == '.') || (n == 2u && p[0] == '.' && p[1] == '.'))) return inv_ret();
    if (n == SIZE_MAX) return err_ret(ENOMEM); char *s = malloc(n + 1u); if (!s) return err_ret(ENOMEM); memcpy(s, p, n); s[n] = 0; *out = s; return 0;
}

static BOOL CALLBACK win_wsa_init(PINIT_ONCE once, PVOID param, PVOID *ctx) { (void)once; (void)param; (void)ctx; WSADATA wd; return WSAStartup(MAKEWORD(2, 2), &wd) == 0;
}
static int win_sock_ready(void) { static INIT_ONCE once = INIT_ONCE_STATIC_INIT; return InitOnceExecuteOnce(&once, win_wsa_init, NULL, NULL) ? 0 : err_ret(EINVAL);
}
static int win_path(const uint8_t *p, size_t n, wchar_t **out) {
    *out = NULL;
    if (!p || n == 0 || memchr(p, 0, n) != NULL) return inv_ret(); if (n > (size_t)INT_MAX) return err_ret(ENAMETOOLONG);
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)p, (int)n, NULL, 0);
    if (need <= 0 || (size_t)need > SIZE_MAX / sizeof(wchar_t) - 1u) return need <= 0 ? inv_ret() : err_ret(ENOMEM);
    wchar_t *w = malloc(((size_t)need + 1u) * sizeof(wchar_t)); if (!w) return err_ret(ENOMEM);
    if (MultiByteToWideChar(CP_UTF8, 0, (const char *)p, (int)n, w, need) != need) { free(w); return inv_ret(); }
    w[need] = 0; *out = w; return 0;
}
static int win_utf8_arg(const char *s, size_t n, wchar_t **out) {
    *out = NULL;
    if (n > (size_t)INT_MAX) return err_ret(ENAMETOOLONG); int need = MultiByteToWideChar(CP_UTF8, 0, s, (int)n, NULL, 0);
    if (need < 0 || (need > 0 && (size_t)need > SIZE_MAX / sizeof(wchar_t) - 1u)) return inv_ret(); wchar_t *w = malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!w) return err_ret(ENOMEM); if (need > 0 && MultiByteToWideChar(CP_UTF8, 0, s, (int)n, w, need) != need) { free(w); return inv_ret(); }
    w[need] = 0; *out = w; return 0;
}
static int win_wput_utf8(const wchar_t *w, size_t wlen, uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret(); if (wlen > (size_t)INT_MAX) return err_ret(ENAMETOOLONG); int n = WideCharToMultiByte(CP_UTF8, 0, w, (int)wlen, NULL, 0, NULL, NULL);
    if (n < 0) return inv_ret(); if (!out || out_len < (size_t)n) return buf_ret(need_out, (uint64_t)n);
    if (n > 0 && WideCharToMultiByte(CP_UTF8, 0, w, (int)wlen, (char *)out, n, NULL, NULL) != n) return inv_ret();
    *need_out = (uint64_t)n; return 0;
}
static void win_invalid_parameter_noop(const wchar_t *expression, const wchar_t *function,
                                       const wchar_t *file, unsigned int line, uintptr_t reserved) {
    (void)expression; (void)function; (void)file; (void)line; (void)reserved;
}
#define BA_WIN_SOCK_FD_BASE 0x40000000
int32_t ba_farmos_win_sock_alloc(SOCKET s); SOCKET ba_farmos_win_sock_get(int32_t fd); SOCKET ba_farmos_win_sock_take(int32_t fd);
int ba_farmos_win_peer_same_user(SOCKET s, uint32_t *out_pid);
BOOL ba_farmos_win_mkdir_mode(const wchar_t *path, uint32_t mode, DWORD *out_err);
HANDLE ba_farmos_win_create_file(const wchar_t *path, DWORD access, DWORD disp, uint32_t flags, uint32_t mode, DWORD *out_err);
void ba_farmos_win_stat_sec(HANDLE h, int is_dir, uint32_t *out_uid, uint32_t *out_mode); int ba_farmos_win_set_private_dacl(HANDLE h, DWORD *out_err);
static HANDLE win_fd_handle(int32_t fd) {
    if (fd >= BA_WIN_SOCK_FD_BASE) { SOCKET s = ba_farmos_win_sock_get(fd); return s == INVALID_SOCKET ? INVALID_HANDLE_VALUE : (HANDLE)(uintptr_t)s; }
    if (fd < 0) return INVALID_HANDLE_VALUE; _invalid_parameter_handler prev = _set_thread_local_invalid_parameter_handler(win_invalid_parameter_noop);
    intptr_t raw = _get_osfhandle(fd); (void)_set_thread_local_invalid_parameter_handler(prev); if (raw == -1 || raw == 0) return INVALID_HANDLE_VALUE;
    HANDLE h = (HANDLE)raw; return (h == INVALID_HANDLE_VALUE || h == NULL) ? INVALID_HANDLE_VALUE : h;
}
static int win_fd_from_handle(HANDLE h) { if (h == INVALID_HANDLE_VALUE || h == NULL) return err_ret(EINVAL); int fd = _open_osfhandle((intptr_t)h, _O_BINARY);
    if (fd < 0) { CloseHandle(h); return err_ret(EINVAL); }
    (void)_setmode(fd, _O_BINARY); return fd;
}
static int win_is_socket_fd(int32_t fd) {
    if (fd >= BA_WIN_SOCK_FD_BASE) return ba_farmos_win_sock_get(fd) != INVALID_SOCKET;
    HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return 0; SOCKET s = (SOCKET)(uintptr_t)h; int type = 0; int len = (int)sizeof(type);
    return getsockopt(s, SOL_SOCKET, SO_TYPE, (char *)&type, &len) == 0;
}
static int64_t win_tick_ms(void) { return (int64_t)GetTickCount64(); }
static int win_poll_fd(int32_t fd, int32_t events, int32_t timeout_ms) {
    HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return inv_ret(); if (win_is_socket_fd(fd)) {
        SOCKET s = (SOCKET)(uintptr_t)h; int64_t deadline = timeout_ms >= 0 ? win_tick_ms() + timeout_ms : 0; for (;;) {
            int wait_ms = -1; if (timeout_ms >= 0) { int64_t left = deadline - win_tick_ms(); wait_ms = left > 0 ? (int)left : 0; }
            WSAPOLLFD pfd; pfd.fd = s; pfd.events = 0; pfd.revents = 0; if (events & 1) pfd.events |= POLLIN; if (events & 4) pfd.events |= POLLOUT;
            int r = WSAPoll(&pfd, 1, wait_ms); if (r > 0) {
                int32_t out = 0; if (pfd.revents & POLLIN) out |= 1; if (pfd.revents & POLLOUT) out |= 4; if (pfd.revents & (POLLERR | POLLNVAL)) out |= 8;
                if (pfd.revents & POLLHUP) out |= 16; return out;
            }
            if (r == 0) return 0; int e = WSAGetLastError(); if (e == WSAEINTR) continue; return err_ret(e);
        }
    }
    DWORD ft = GetFileType(h); int64_t deadline = timeout_ms >= 0 ? win_tick_ms() + timeout_ms : 0; for (;;) {
        int32_t out = 0; if (events & 1) {
            if (ft == FILE_TYPE_PIPE) { DWORD avail = 0; if (PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) { if (avail > 0) out |= 1; }
                else { DWORD e = GetLastError(); if (e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED) out |= 16 | 8; else out |= 1; }
            } else out |= 1;
        }
        if (events & 4) out |= 4; if (out != 0) return out; if (timeout_ms == 0) return 0; if (timeout_ms > 0 && win_tick_ms() >= deadline) return 0; Sleep(1);
    }
}
static uint64_t win_filetime_secs(const FILETIME *ft) {
    uint64_t t = ((uint64_t)ft->dwHighDateTime << 32) | (uint64_t)ft->dwLowDateTime; const uint64_t epoch = 116444736000000000ULL;
    return t > epoch ? (t - epoch) / 10000000ULL : 0;
}
static uint32_t win_kind(DWORD attrs) { return (attrs & FILE_ATTRIBUTE_REPARSE_POINT) ? 3u : ((attrs & FILE_ATTRIBUTE_DIRECTORY) ? 2u : 1u);
}
static int win_stat_handle(HANDLE h, uint8_t *out, size_t n) {
    BY_HANDLE_FILE_INFORMATION fi; if (!GetFileInformationByHandle(h, &fi)) return err_ret((int)GetLastError());
    uint32_t kind = win_kind(fi.dwFileAttributes); uint64_t size = ((uint64_t)fi.nFileSizeHigh << 32) | (uint64_t)fi.nFileSizeLow;
    uint64_t ino = ((uint64_t)fi.nFileIndexHigh << 32) | (uint64_t)fi.nFileIndexLow;
    uint32_t suid = 0u, smode = kind == 2u ? 0700u : 0600u; ba_farmos_win_stat_sec(h, kind == 2u, &suid, &smode);
    return pack_stat(out, n, kind, smode, suid, fi.nNumberOfLinks, size,
                     (uint64_t)fi.dwVolumeSerialNumber, ino, (int64_t)win_filetime_secs(&fi.ftLastWriteTime));
}
static int win_stat_path(const wchar_t *w, uint8_t *out, size_t n) {
    DWORD attrs = GetFileAttributesW(w); if (attrs == INVALID_FILE_ATTRIBUTES) {
        DWORD e = GetLastError(); return err_ret((e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) ? ENOENT : (int)e);
    }
    if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) { WIN32_FIND_DATAW fd; uint32_t kind = 3u; HANDLE fh = FindFirstFileW(w, &fd);
        if (fh != INVALID_HANDLE_VALUE) { if (fd.dwReserved0 == 0x80000023u) kind = 4u; FindClose(fh); }
        return pack_stat(out, n, kind, 0600u, 0u, 1u, 0, 0, 0, 0);
    }
    HANDLE h = CreateFileW(w, FILE_READ_ATTRIBUTES | READ_CONTROL, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h == INVALID_HANDLE_VALUE) return err_ret((int)GetLastError()); int rc = win_stat_handle(h, out, n); CloseHandle(h); return rc;
}
static int win_dir_join(int32_t dirfd, const uint8_t *name, size_t n, wchar_t **out) {
    *out = NULL;
    if (dirfd < 0) return inv_ret(); char *nb = NULL; int prc = dup_path(name, n, 1, &nb); if (prc != 0) return prc; HANDLE h = win_fd_handle(dirfd);
    if (h == INVALID_HANDLE_VALUE) { free(nb); return err_ret(EINVAL); }
    DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (need == 0) { int e = (int)GetLastError(); free(nb); return err_ret(e); }
    if ((size_t)need + 2u > SIZE_MAX / sizeof(wchar_t)) { free(nb); return err_ret(ENOMEM); }
    wchar_t *base = malloc(((size_t)need + 2u) * sizeof(wchar_t)); if (!base) { free(nb); return err_ret(ENOMEM); }
    DWORD got = GetFinalPathNameByHandleW(h, base, need + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (got == 0 || got > need) { int e = got == 0 ? (int)GetLastError() : EINVAL; free(base); free(nb); return err_ret(e); }
    wchar_t *nw = NULL; int urc = win_utf8_arg(nb, strlen(nb), &nw); free(nb); if (urc != 0) { free(base); return urc; }
    size_t nlen = wcslen(nw), flen = (size_t)got;
    if (nlen > SIZE_MAX - flen - 3u || flen + nlen + 3u > SIZE_MAX / sizeof(wchar_t)) { free(base); free(nw); return err_ret(ENOMEM); }
    wchar_t *full = realloc(base, (flen + nlen + 3u) * sizeof(wchar_t)); if (!full) { free(base); free(nw); return err_ret(ENOMEM); }
    if (flen > 0 && full[flen - 1] != L'\\' && full[flen - 1] != L'/') full[flen++] = L'\\'; wmemcpy(full + flen, nw, nlen + 1u); free(nw); *out = full; return 0;
}
static int win_open_w(const wchar_t *w, uint32_t flags, uint32_t mode) {
    (void)mode; if ((flags & ~255u) != 0) return inv_ret(); DWORD attrs = GetFileAttributesW(w); int exists = attrs != INVALID_FILE_ATTRIBUTES;
    if (exists && (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) { g_err = ELOOP; return -6; }
    if (exists && (attrs & FILE_ATTRIBUTE_DIRECTORY) && !(flags & 64u)) { g_err = EISDIR; return -1; }
    if (!exists && (flags & 64u)) { g_err = ENOENT; return -1; }
    if (flags & 64u) {
        HANDLE h = CreateFileW(w, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | READ_CONTROL,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                               FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
        if (h == INVALID_HANDLE_VALUE) return err_ret((int)GetLastError()); BY_HANDLE_FILE_INFORMATION fi;
        if (GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) { CloseHandle(h); g_err = ELOOP; return -6;
        }
        return win_fd_from_handle(h);
    }
    DWORD acc = flags & 3u, access; if (acc == 0) access = GENERIC_READ;
    else if (acc == 1) access = GENERIC_WRITE;
    else if (acc == 2) access = GENERIC_READ | GENERIC_WRITE;
    else return inv_ret(); DWORD disp; if ((flags & 4u) && (flags & 8u)) disp = CREATE_NEW;
    else if ((flags & 4u) && (flags & 16u)) disp = CREATE_ALWAYS;
    else if (flags & 4u) disp = OPEN_ALWAYS;
    else if (flags & 16u) disp = TRUNCATE_EXISTING;
    else disp = OPEN_EXISTING; DWORD cfe = 0u; HANDLE h = ba_farmos_win_create_file(w, access, disp, flags, mode, &cfe);
    if (h == INVALID_HANDLE_VALUE) { int e = (int)cfe; if (e == ERROR_CANT_ACCESS_FILE || e == ERROR_TOO_MANY_LINKS) { g_err = ELOOP; return -6; }
        return err_ret((e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) ? ENOENT : e);
    }
    BY_HANDLE_FILE_INFORMATION fi; if (GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
        CloseHandle(h); g_err = ELOOP; return -6;
    }
    int fd = win_fd_from_handle(h); if (fd < 0) return fd; if (flags & 32u) (void)_lseeki64(fd, 0, SEEK_END); return fd;
}

int32_t ba_farmos_last_errno(void) { return g_err; }
uint32_t ba_farmos_geteuid(void) { return 0u; }
uint32_t ba_farmos_getpid(void) { return (uint32_t)_getpid(); }
int32_t ba_farmos_is_pipe_fd(int32_t fd) {
    HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return inv_ret(); return win_is_socket_fd(fd) ? 1 : (GetFileType(h) == FILE_TYPE_PIPE ? 1 : 0);
}
int32_t ba_farmos_is_tty_fd(int32_t fd) { return fd < 0 ? inv_ret() : (fd >= BA_WIN_SOCK_FD_BASE ? 0 : (_isatty(fd) ? 1 : 0)); }
int32_t ba_farmos_current_exe(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret(); DWORD cap = 260u; wchar_t *buf = malloc((size_t)cap * sizeof(wchar_t)); if (!buf) return err_ret(ENOMEM); for (;;) {
        DWORD n = GetModuleFileNameW(NULL, buf, cap); if (n == 0) { int e = (int)GetLastError(); free(buf); return err_ret(e); }
        if (n < cap) { int rc = win_wput_utf8(buf, (size_t)n, out, out_len, need_out); free(buf); return rc; }
        if (cap > 0x7FFFFFFFu || (size_t)cap > SIZE_MAX / 2u / sizeof(wchar_t)) { free(buf); return err_ret(ENOMEM); }
        cap *= 2u; wchar_t *next = realloc(buf, (size_t)cap * sizeof(wchar_t)); if (!next) { free(buf); return err_ret(ENOMEM); }
        buf = next;
    }
}
int32_t ba_farmos_fd_path(int32_t fd, uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret(); HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return inv_ret();
    DWORD need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS); if (need == 0) return err_ret((int)GetLastError());
    if ((size_t)need + 1u > SIZE_MAX / sizeof(wchar_t)) return err_ret(ENOMEM); wchar_t *wres = malloc(((size_t)need + 1u) * sizeof(wchar_t));
    if (!wres) return err_ret(ENOMEM); DWORD got = GetFinalPathNameByHandleW(h, wres, need + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (got == 0) { int e = (int)GetLastError(); free(wres); return err_ret(e); }
    if (got > need) { free(wres); return err_ret(EINVAL); }
    const wchar_t *wout = wres; size_t wlen = (size_t)got; if (wlen >= 8u && wcsncmp(wres, L"\\\\?\\UNC\\", 8u) == 0) { wres[6] = L'\\'; wout = wres + 6; wlen -= 6u; }
    else if (wlen >= 6u && wcsncmp(wres, L"\\\\?\\", 4u) == 0 && wres[5] == L':') { wout = wres + 4; wlen -= 4u; }
    int rc = win_wput_utf8(wout, wlen, out, out_len, need_out); free(wres); return rc;
}
int32_t ba_farmos_fd_read(int32_t fd, uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) { if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret(); if (len == 0) return 0; int pr = win_poll_fd(fd, 1, timeout_ms); if (pr == -2 || pr == 0) return -2; if (pr < 0) return -1;
    if (win_is_socket_fd(fd)) { SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd); int r = recv(s, (char *)buf, len > 0x7fffffffULL ? 0x7fffffff : (int)len, 0);
        if (r == SOCKET_ERROR) { int e = WSAGetLastError(); return e == WSAEWOULDBLOCK ? -2 : err_ret(e); }
        *out_n = (uint64_t)r; return 0;
    }
    DWORD got = 0, want = len > 0xffffffffULL ? 0xffffffffu : (DWORD)len; if (!ReadFile(win_fd_handle(fd), buf, want, &got, NULL)) {
        DWORD e = GetLastError(); if (e == ERROR_BROKEN_PIPE || e == ERROR_HANDLE_EOF || e == ERROR_PIPE_NOT_CONNECTED) return 0; return err_ret((int)e);
    }
    *out_n = (uint64_t)got; return 0;
}
int32_t ba_farmos_fd_write(int32_t fd, const uint8_t *buf, size_t len, int32_t timeout_ms, uint64_t *out_n) { if (fd < 0 || !out_n) return inv_ret();
    *out_n = 0;
    if (!buf && len > 0) return inv_ret(); if (len == 0) return 0; int pr = win_poll_fd(fd, 4, timeout_ms); if (pr == -2 || pr == 0) return -2; if (pr < 0) return -1;
    if (win_is_socket_fd(fd)) { SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd); int r = send(s, (const char *)buf, len > 0x7fffffffULL ? 0x7fffffff : (int)len, 0);
        if (r == SOCKET_ERROR) { int e = WSAGetLastError(); return e == WSAEWOULDBLOCK ? -2 : err_ret(e); }
        if (r == 0) return -5;
        *out_n = (uint64_t)r; return 0;
    }
    DWORD wrote = 0, want = len > 0xffffffffULL ? 0xffffffffu : (DWORD)len;
    if (!WriteFile(win_fd_handle(fd), buf, want, &wrote, NULL)) return err_ret((int)GetLastError()); if (wrote == 0) return -5;
    *out_n = (uint64_t)wrote; return 0;
}
int32_t ba_farmos_fd_poll(int32_t fd, int32_t events, int32_t timeout_ms) {
    if (fd < 0 || events == 0 || (events & ~(1 | 4)) != 0) return inv_ret(); return win_poll_fd(fd, events, timeout_ms);
}
int32_t ba_farmos_fd_shutdown(int32_t fd, int32_t how) {
    if (fd < 0 || how < 0 || how > 2) return inv_ret(); if (!win_is_socket_fd(fd)) return err_ret(EINVAL); SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd);
    int h = how == 0 ? SD_RECEIVE : (how == 1 ? SD_SEND : SD_BOTH); return shutdown(s, h) == SOCKET_ERROR ? err_ret(WSAGetLastError()) : 0;
}
int32_t ba_farmos_fd_close(int32_t fd) {
    if (fd < 0) return inv_ret(); if (fd >= BA_WIN_SOCK_FD_BASE) { SOCKET s = ba_farmos_win_sock_take(fd);
        if (s == INVALID_SOCKET) { g_err = EBADF; return -1; } return closesocket(s) == SOCKET_ERROR ? err_ret(WSAGetLastError()) : 0; }
    if (win_is_socket_fd(fd)) { SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(fd); return closesocket(s) == SOCKET_ERROR ? err_ret(WSAGetLastError()) : 0; }
    if (win_fd_handle(fd) == INVALID_HANDLE_VALUE) { g_err = EBADF; return -1; }
    return _close(fd) != 0 ? err_ret(errno) : 0;
}
int32_t ba_farmos_unix_listen(const uint8_t *path, size_t n, uint32_t mode, int32_t backlog, int32_t unlink_first) { (void)mode; if (backlog < 0) return inv_ret();
    if (!path || n == 0 || n >= sizeof(((struct sockaddr_un *)0)->sun_path) || memchr(path, 0, n) != NULL) return inv_ret(); if (win_sock_ready() != 0) return -1;
    wchar_t *wp = NULL; int prc = win_path(path, n, &wp); if (prc != 0) return prc; if (unlink_first) {
        DWORD attrs = GetFileAttributesW(wp); if (attrs != INVALID_FILE_ATTRIBUTES) { if (attrs & FILE_ATTRIBUTE_DIRECTORY) { free(wp); g_err = EEXIST; return -6; }
            (void)DeleteFileW(wp);
        }
    }
    free(wp); SOCKET s = socket(AF_UNIX, SOCK_STREAM, 0); if (s == INVALID_SOCKET) return err_ret(WSAGetLastError()); struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun)); sun.sun_family = AF_UNIX; for (size_t i = 0; i < n; i++) sun.sun_path[i] = path[i] == '/' ? '\\' : (char)path[i]; sun.sun_path[n] = 0;
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1u);
    if (bind(s, (struct sockaddr *)&sun, alen) == SOCKET_ERROR) { int e = WSAGetLastError(); closesocket(s); return err_ret(e); }
    if (listen(s, backlog) == SOCKET_ERROR) { int e = WSAGetLastError(); closesocket(s); return err_ret(e); }
    int sfd = ba_farmos_win_sock_alloc(s); return sfd < 0 ? err_ret(ENOMEM) : sfd;
}
int32_t ba_farmos_unix_accept(int32_t listen_fd, int32_t timeout_ms) {
    if (listen_fd < 0 || !win_is_socket_fd(listen_fd)) return inv_ret(); int pr = win_poll_fd(listen_fd, 1, timeout_ms); if (pr == 0) return -2; if (pr < 0) return -1;
    SOCKET s = (SOCKET)(uintptr_t)win_fd_handle(listen_fd); SOCKET a = accept(s, NULL, NULL); if (a == INVALID_SOCKET) return err_ret(WSAGetLastError());
    int afd = ba_farmos_win_sock_alloc(a); return afd < 0 ? err_ret(ENOMEM) : afd;
}
int32_t ba_farmos_unix_connect(const uint8_t *path, size_t n, int32_t timeout_ms) {
    if (!path || n == 0 || n >= sizeof(((struct sockaddr_un *)0)->sun_path) || memchr(path, 0, n) != NULL) return inv_ret(); if (win_sock_ready() != 0) return -1;
    SOCKET s = socket(AF_UNIX, SOCK_STREAM, 0); if (s == INVALID_SOCKET) return err_ret(WSAGetLastError()); struct sockaddr_un sun;
    memset(&sun, 0, sizeof(sun)); sun.sun_family = AF_UNIX; for (size_t i = 0; i < n; i++) sun.sun_path[i] = path[i] == '/' ? '\\' : (char)path[i]; sun.sun_path[n] = 0;
    socklen_t alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + 1u); u_long nb = 1; (void)ioctlsocket(s, FIONBIO, &nb);
    int rc = connect(s, (struct sockaddr *)&sun, alen); if (rc == SOCKET_ERROR) {
        int e = WSAGetLastError(); if (e != WSAEWOULDBLOCK && e != WSAEINPROGRESS) { closesocket(s); return err_ret(e); }
        int fd = ba_farmos_win_sock_alloc(s); if (fd < 0) return err_ret(ENOMEM); int pr = win_poll_fd(fd, 4, timeout_ms);
        if (pr <= 0) { (void)ba_farmos_fd_close(fd); return pr == 0 ? -2 : -1; }
        int soerr = 0, sl = (int)sizeof(soerr); if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&soerr, &sl) == SOCKET_ERROR) {
            int se = WSAGetLastError(); (void)ba_farmos_fd_close(fd); return err_ret(se);
        }
        if (soerr != 0) { (void)ba_farmos_fd_close(fd); return err_ret(soerr); }
        nb = 0; (void)ioctlsocket(s, FIONBIO, &nb); return fd;
    }
    nb = 0; (void)ioctlsocket(s, FIONBIO, &nb); int cfd = ba_farmos_win_sock_alloc(s); return cfd < 0 ? err_ret(ENOMEM) : cfd;
}
int32_t ba_farmos_unix_peer(int32_t fd, uint32_t *out_uid, uint32_t *out_pid) { if (fd < 0 || !out_uid || !out_pid || !win_is_socket_fd(fd)) return inv_ret();
    uint32_t pid = 0u; if (!ba_farmos_win_peer_same_user((SOCKET)(uintptr_t)win_fd_handle(fd), &pid)) return err_ret(EACCES);
    *out_uid = 0u; *out_pid = pid; return 0; }
int32_t ba_farmos_abstract_guard(const uint8_t *name, size_t n) { (void)name; (void)n; g_err = ENOTSUP; return -7;
}
int32_t ba_farmos_disk_free(const uint8_t *path, size_t n, uint64_t *out_free, uint64_t *out_total) {
    if (!out_free || !out_total) return inv_ret(); wchar_t *w = NULL; int prc = win_path(path, n, &w); if (prc != 0) return prc; ULARGE_INTEGER avail, total;
    if (!GetDiskFreeSpaceExW(w, &avail, &total, NULL)) { int e = (int)GetLastError(); free(w); return err_ret(e); }
    free(w); *out_free = (uint64_t)avail.QuadPart; *out_total = (uint64_t)total.QuadPart; return 0;
}
int32_t ba_farmos_is_local_fs(const uint8_t *path, size_t n) {
    wchar_t *w = NULL; int prc = win_path(path, n, &w); if (prc != 0) return prc; const wchar_t *p = w; if (wcsncmp(p, L"\\\\?\\", 4u) == 0) p += 4;
    if (p[0] == L'\\' && p[1] == L'\\') { free(w); return 0; }
    if (!(p[0] && p[1] == L':' && (p[2] == L'\\' || p[2] == L'/'))) { free(w); return inv_ret(); }
    wchar_t root[4] = { p[0], L':', L'\\', 0 }; UINT kind = GetDriveTypeW(root); free(w); if (kind == DRIVE_REMOTE) return 0;
    if (kind == DRIVE_UNKNOWN || kind == DRIVE_NO_ROOT_DIR) return err_ret(EINVAL); return 1;
}
int32_t ba_farmos_open_nofollow(const uint8_t *path, size_t n, uint32_t flags, uint32_t mode) {
    wchar_t *w = NULL; int prc = win_path(path, n, &w); if (prc != 0) return prc; int fd = win_open_w(w, flags, mode); free(w); return fd;
}
int32_t ba_farmos_open_dir_anchored(const uint8_t *abs_path, size_t n, int32_t create_last, uint32_t mode) {
    (void)mode; wchar_t *w = NULL; int prc = win_path(abs_path, n, &w); if (prc != 0) return prc; const wchar_t *wp = w;
    if (wcsncmp(wp, L"\\\\?\\", 4u) == 0 && wp[4] && wp[5] == L':') wp += 4;
    if (!(wp[0] && wp[1] == L':' && (wp[2] == L'\\' || wp[2] == L'/'))) { free(w); return inv_ret(); }
    size_t cap = wcslen(wp) + 8u; wchar_t *cur = malloc(cap * sizeof(wchar_t)); if (!cur) { free(w); return err_ret(ENOMEM); }
    size_t clen = 0; cur[clen++] = wp[0]; cur[clen++] = L':'; cur[clen++] = L'\\'; cur[clen] = 0; const wchar_t *p = wp + 3; while (*p == L'\\' || *p == L'/') p++;
    while (*p) { const wchar_t *slash = p; while (*slash && *slash != L'\\' && *slash != L'/') slash++; size_t plen = (size_t)(slash - p);
        if ((plen == 1u && p[0] == L'.') || (plen == 2u && p[0] == L'.' && p[1] == L'.')) { free(cur); free(w); return inv_ret(); }
        const wchar_t *next = slash; while (*next == L'\\' || *next == L'/') next++; int last = *next == 0; if (plen > SIZE_MAX - clen - 2u || clen + plen + 2u > cap) {
            size_t nc = cap; while (nc < clen + plen + 2u) { if (nc > SIZE_MAX / 2u) { free(cur); free(w); return err_ret(ENOMEM); } nc *= 2u; }
            if (nc > SIZE_MAX / sizeof(wchar_t)) { free(cur); free(w); return err_ret(ENOMEM); }
            wchar_t *nb = realloc(cur, nc * sizeof(wchar_t)); if (!nb) { free(cur); free(w); return err_ret(ENOMEM); }
            cur = nb; cap = nc;
        }
        wmemcpy(cur + clen, p, plen); clen += plen; cur[clen] = 0; DWORD attrs = GetFileAttributesW(cur); if (attrs == INVALID_FILE_ATTRIBUTES) {
            DWORD e = GetLastError(); if (last && create_last && (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND)) {
                DWORD ce = 0u; if (!ba_farmos_win_mkdir_mode(cur, mode, &ce) && ce != ERROR_ALREADY_EXISTS) { free(cur); free(w); return err_ret((int)ce); }
                attrs = GetFileAttributesW(cur);
            } else { free(cur); free(w); return err_ret((e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) ? ENOENT : (int)e); }
        }
        if (attrs == INVALID_FILE_ATTRIBUTES) { free(cur); free(w); return err_ret(ENOENT); }
        if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) { free(cur); free(w); g_err = ELOOP; return -6; }
        if (!(attrs & FILE_ATTRIBUTE_DIRECTORY)) { free(cur); free(w); return err_ret(ENOTDIR); }
        if (*slash) { if (clen + 2u > cap) { free(cur); free(w); return err_ret(ENOMEM); }
            cur[clen++] = L'\\'; cur[clen] = 0;
        }
        if (*slash == 0) break; p = next;
    }
    free(w); HANDLE h = CreateFileW(cur, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | READ_CONTROL,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    int e = h == INVALID_HANDLE_VALUE ? (int)GetLastError() : 0; free(cur); if (h == INVALID_HANDLE_VALUE) return err_ret(e); return win_fd_from_handle(h);
}
int32_t ba_farmos_openat_nofollow(int32_t dirfd, const uint8_t *name, size_t n, uint32_t flags, uint32_t mode) {
    wchar_t *full = NULL; int prc = win_dir_join(dirfd, name, n, &full); if (prc != 0) return prc; int fd = win_open_w(full, flags, mode); free(full); return fd;
}
int32_t ba_farmos_mkdirat(int32_t dirfd, const uint8_t *name, size_t n, uint32_t mode) {
    wchar_t *full = NULL; int prc = win_dir_join(dirfd, name, n, &full); if (prc != 0) return prc;
    DWORD e = 0u; if (ba_farmos_win_mkdir_mode(full, mode, &e)) { free(full); return 0; } if (e == ERROR_ALREADY_EXISTS) { DWORD attrs = GetFileAttributesW(full); free(full);
        return (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) && !(attrs & FILE_ATTRIBUTE_REPARSE_POINT)) ? 1 : err_ret(EEXIST);
    }
    free(full); return err_ret((int)e);
}
int32_t ba_farmos_renameat(int32_t dirfd, const uint8_t *old_name, size_t old_n, const uint8_t *new_name, size_t new_n) {
    wchar_t *oldp = NULL, *newp = NULL; int prc = win_dir_join(dirfd, old_name, old_n, &oldp); if (prc != 0) return prc;
    prc = win_dir_join(dirfd, new_name, new_n, &newp); if (prc != 0) { free(oldp); return prc; }
    BOOL ok = MoveFileExW(oldp, newp, MOVEFILE_REPLACE_EXISTING); int e = (int)GetLastError(); free(oldp); free(newp); return ok ? 0 : err_ret(e);
}
int32_t ba_farmos_unlinkat(int32_t dirfd, const uint8_t *name, size_t n, int32_t is_dir) {
    wchar_t *full = NULL; int prc = win_dir_join(dirfd, name, n, &full); if (prc != 0) return prc; BOOL ok = is_dir ? RemoveDirectoryW(full) : DeleteFileW(full);
    int e = (int)GetLastError(); free(full); return ok ? 0 : err_ret(e);
}
int32_t ba_farmos_fstat(int32_t fd, uint8_t *out, size_t n) {
    HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return inv_ret(); return win_stat_handle(h, out, n);
}
int32_t ba_farmos_fstatat_nofollow(int32_t dirfd, const uint8_t *name, size_t n, uint8_t *out, size_t out_len) {
    wchar_t *full = NULL; int prc = win_dir_join(dirfd, name, n, &full); if (prc != 0) return prc; int rc = win_stat_path(full, out, out_len); free(full); return rc;
}
int32_t ba_farmos_fchmod(int32_t fd, uint32_t mode) { HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return inv_ret(); if ((mode & 077u) != 0u) { g_err = ENOTSUP; return -7; } DWORD e = 0u; return ba_farmos_win_set_private_dacl(h, &e) ? 0 : err_ret((int)e); }
int32_t ba_farmos_fsync(int32_t fd, int32_t allow_unsup) {
    HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return inv_ret(); if (FlushFileBuffers(h)) return 0; DWORD e = GetLastError();
    if (e == ERROR_ACCESS_DENIED || e == ERROR_INVALID_HANDLE || e == ERROR_NOT_SUPPORTED) {
        BY_HANDLE_FILE_INFORMATION fi; if (GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return 0;
    }
    if (allow_unsup && (e == ERROR_INVALID_HANDLE || e == ERROR_NOT_SUPPORTED || e == ERROR_WRITE_PROTECT || e == ERROR_ACCESS_DENIED)) return 0; return err_ret((int)e);
}
int32_t ba_farmos_flock(int32_t fd, int32_t mode) {
    if (fd < 0 || mode < 0 || mode > 4) return inv_ret(); HANDLE h = win_fd_handle(fd); if (h == INVALID_HANDLE_VALUE) return inv_ret(); OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov)); ov.Offset = 0x40000000u; if (mode == 0) return UnlockFileEx(h, 0, 1, 0, &ov) ? 0 : err_ret((int)GetLastError()); DWORD flags = 0;
    if (mode == 2 || mode == 4) flags |= LOCKFILE_EXCLUSIVE_LOCK; if (mode == 3 || mode == 4) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    if (!LockFileEx(h, flags, 0, 1, 0, &ov)) { DWORD e = GetLastError(); if (e == ERROR_LOCK_VIOLATION) { g_err = EWOULDBLOCK; return -2; }
        return err_ret((int)e);
    }
    return 0;
}
int32_t ba_farmos_dpapi(int32_t protect, const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len, uint64_t *out_len_io) {
    if (!out_len_io) return inv_ret(); if (!in && in_len > 0) return inv_ret(); if (in_len > 0xffffffffULL) return inv_ret(); DATA_BLOB input;
    input.cbData = (DWORD)in_len; input.pbData = (BYTE *)(uintptr_t)in; DATA_BLOB result; memset(&result, 0, sizeof(result));
    BOOL ok = protect ? CryptProtectData(&input, NULL, NULL, NULL, NULL, CRYPTPROTECT_UI_FORBIDDEN, &result)
                      : CryptUnprotectData(&input, NULL, NULL, NULL, NULL, CRYPTPROTECT_UI_FORBIDDEN, &result);
    if (!ok) return err_ret((int)GetLastError()); if (!out || out_len < (size_t)result.cbData) {
        uint64_t need = (uint64_t)result.cbData; if (result.pbData) LocalFree(result.pbData); return buf_ret(out_len_io, need);
    }
    if (result.cbData > 0 && result.pbData) memcpy(out, result.pbData, result.cbData);
    *out_len_io = (uint64_t)result.cbData;
    if (result.pbData) LocalFree(result.pbData); return 0;
}

typedef struct win_job_slot { DWORD pid; HANDLE job; HANDLE proc; } win_job_slot;
static win_job_slot *g_jobs = NULL;
static size_t g_jobs_len = 0, g_jobs_cap = 0;
static SRWLOCK g_jobs_lock = SRWLOCK_INIT;
static int win_job_store_locked(DWORD pid, HANDLE job, HANDLE proc) {
    for (size_t i = 0; i < g_jobs_len; i++) {
        if (g_jobs[i].job == NULL && g_jobs[i].proc == NULL) { g_jobs[i].pid = pid; g_jobs[i].job = job; g_jobs[i].proc = proc; return 0; }
    }
    if (g_jobs_len == g_jobs_cap) { size_t nc = g_jobs_cap ? g_jobs_cap : 16u; if (g_jobs_cap) { if (nc > SIZE_MAX / 2u) return ENOMEM; nc *= 2u; }
        if (nc > SIZE_MAX / sizeof(win_job_slot)) return ENOMEM; win_job_slot *nb = realloc(g_jobs, nc * sizeof(win_job_slot)); if (!nb) return ENOMEM;
        g_jobs = nb; g_jobs_cap = nc;
    }
    g_jobs[g_jobs_len].pid = pid; g_jobs[g_jobs_len].job = job; g_jobs[g_jobs_len].proc = proc; g_jobs_len++; return 0;
}
static size_t win_wkey_len(const wchar_t *s) { const wchar_t *eq = wcschr(s, L'='); return eq ? (size_t)(eq - s) : wcslen(s); }
static int win_wkey_eq(const wchar_t *a, size_t an, const wchar_t *b, size_t bn) {
    if (an != bn) return 0; for (size_t i = 0; i < an; i++) {
        wchar_t x = a[i], y = b[i]; if (x >= L'A' && x <= L'Z') x = (wchar_t)(x + 32); if (y >= L'A' && y <= L'Z') y = (wchar_t)(y + 32); if (x != y) return 0;
    }
    return 1;
}
static int win_wappend(wchar_t **buf, size_t *len, size_t *cap, const wchar_t *src, size_t n) {
    if (*len > SIZE_MAX - 2u || n > SIZE_MAX - *len - 2u) return err_ret(ENOMEM); size_t need = *len + n + 2u; if (need > *cap) {
        size_t nc = *cap ? *cap : 64u; while (nc < need) { if (nc > SIZE_MAX / 2u) return err_ret(ENOMEM); nc *= 2u; }
        if (nc > SIZE_MAX / sizeof(wchar_t)) return err_ret(ENOMEM); wchar_t *nb = realloc(*buf, nc * sizeof(wchar_t)); if (!nb) return err_ret(ENOMEM);
        *buf = nb; *cap = nc;
    }
    wmemcpy(*buf + *len, src, n); *len += n; return 0;
}
static int win_env_block(const uint8_t *env_bsl, size_t env_len, int exact, wchar_t **out) {
    *out = NULL;
    bsl_strs g; memset(&g, 0, sizeof(g)); if (parse_bsl(env_bsl, env_len, &g) != 0) { bsl_free(&g); return -3; }
    if (!exact && g.n == 0) { bsl_free(&g); return 0; }
    if (g.n > SIZE_MAX / sizeof(wchar_t *) - 1u) { bsl_free(&g); return err_ret(ENOMEM); }
    wchar_t **gw = calloc(g.n + 1u, sizeof(wchar_t *)); if (!gw) { bsl_free(&g); return err_ret(ENOMEM); }
    int fail = 0, brc = 0; for (size_t i = 0; i < g.n; i++) { brc = win_utf8_arg(g.v[i], strlen(g.v[i]), &gw[i]); if (brc != 0) { fail = 1; break; }
    }
    wchar_t *blk = NULL; size_t blen = 0, bcap = 0; LPWCH block = NULL;
    if (!fail && !exact) { block = GetEnvironmentStringsW(); if (!block) { fail = 1; brc = err_ret((int)GetLastError()); } }
    if (!fail && block) {
        for (const wchar_t *p = block; *p;) { size_t wl = wcslen(p), kl = win_wkey_len(p); int over = 0;
            for (size_t j = 0; j < g.n; j++) if (win_wkey_eq(p, kl, gw[j], win_wkey_len(gw[j]))) { over = 1; break; }
            if (!over) { brc = win_wappend(&blk, &blen, &bcap, p, wl + 1u); if (brc != 0) { fail = 1; break; } }
            p += wl + 1u;
        }
    }
    if (block) FreeEnvironmentStringsW(block); for (size_t i = 0; !fail && i < g.n; i++) {
        brc = win_wappend(&blk, &blen, &bcap, gw[i], wcslen(gw[i]) + 1u); if (brc != 0) fail = 1;
    }
    if (!fail) {
        if (!blk || blen > SIZE_MAX - 2u || blen + 2u > bcap) {
            size_t nc = bcap ? bcap : 4u; while (nc < blen + 2u) { if (nc > SIZE_MAX / 2u) { fail = 1; brc = err_ret(ENOMEM); break; } nc *= 2u; }
            if (!fail) { wchar_t *nb = realloc(blk, nc * sizeof(wchar_t)); if (!nb) { fail = 1; brc = err_ret(ENOMEM); }
                else { blk = nb; bcap = nc; }
            }
        }
        if (!fail) { blk[blen] = 0; blk[blen + 1u] = 0; *out = blk; }
    }
    for (size_t i = 0; i < g.n; i++) free(gw[i]); free(gw); bsl_free(&g); if (fail) { if (blk) free(blk); return brc < 0 ? brc : err_ret(ENOMEM); }
    return 1;
}
static int win_append_arg(const char *arg, wchar_t **line, size_t *len, size_t *cap) {
    wchar_t *w = NULL; int rc = win_utf8_arg(arg, strlen(arg), &w); if (rc != 0) return rc; size_t wn = wcslen(w);
    if (wn > (SIZE_MAX - 8u) / 2u) { free(w); return err_ret(ENOMEM); }
    size_t need = wn * 2u + 8u; if (*len > SIZE_MAX - need) { free(w); return err_ret(ENOMEM); }
    if (*len + need > *cap) { size_t nc = *cap ? *cap : 256u; while (nc < *len + need) { if (nc > SIZE_MAX / 2u) { free(w); return err_ret(ENOMEM); } nc *= 2u; }
        if (nc > SIZE_MAX / sizeof(wchar_t)) { free(w); return err_ret(ENOMEM); }
        wchar_t *nb = realloc(*line, nc * sizeof(wchar_t)); if (!nb) { free(w); return err_ret(ENOMEM); }
        *line = nb; *cap = nc;
    }
    (*line)[(*len)++] = L'"'; size_t bs = 0; for (size_t i = 0; i < wn; i++) { wchar_t ch = w[i]; if (ch == L'\\') bs++;
        else if (ch == L'"') { for (size_t k = 0; k < bs * 2u + 1u; k++) (*line)[(*len)++] = L'\\'; bs = 0; (*line)[(*len)++] = L'"';
        } else { for (size_t k = 0; k < bs; k++) (*line)[(*len)++] = L'\\'; bs = 0; (*line)[(*len)++] = ch;
        }
    }
    for (size_t k = 0; k < bs * 2u; k++) (*line)[(*len)++] = L'\\'; (*line)[(*len)++] = L'"'; (*line)[(*len)++] = L' '; (*line)[*len] = 0; free(w); return 0;
}
int32_t ba_farmos_spawn(const uint8_t *argv_bsl, size_t argv_len, const uint8_t *env_bsl, size_t env_len,
                        const uint8_t *cwd, size_t cwd_len, uint32_t flags,
                        uint64_t *out_pid, int32_t *out_in, int32_t *out_out, int32_t *out_err) {
    if (!out_pid || !out_in || !out_out || !out_err) return inv_ret();
    *out_pid = 0; *out_in = -1; *out_out = -1; *out_err = -1;
    bsl_strs argv; memset(&argv, 0, sizeof(argv)); if (parse_bsl(argv_bsl, argv_len, &argv) != 0) { bsl_free(&argv); return -3; }
    if (argv.n == 0) { bsl_free(&argv); return inv_ret(); }
    wchar_t *cmd = NULL, *app = NULL, *cwdw = NULL, *envw = NULL; size_t clen = 0, ccap = 0;
    HANDLE child_in = INVALID_HANDLE_VALUE, child_out = INVALID_HANDLE_VALUE, child_err = INVALID_HANDLE_VALUE;
    HANDLE par_in = INVALID_HANDLE_VALUE, par_out = INVALID_HANDLE_VALUE, par_err = INVALID_HANDLE_VALUE; HANDLE job = NULL; PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi)); int started = 0, fail_err = 0, fail_rc = 0, fd_in = -1, fd_out = -1, fd_err = -1; for (size_t i = 0; i < argv.n; i++) {
        int rc = win_append_arg(argv.v[i], &cmd, &clen, &ccap); if (rc != 0) { fail_rc = rc; goto wcleanup; }
    }
    { int rc = win_utf8_arg(argv.v[0], strlen(argv.v[0]), &app); if (rc != 0) { fail_rc = rc; goto wcleanup; }
    }
    if (cwd_len > 0) { int rc = win_path(cwd, cwd_len, &cwdw); if (rc != 0) { fail_rc = rc; goto wcleanup; }
    }
    { int envkind = win_env_block(env_bsl, env_len, (flags & 1u) != 0, &envw); if (envkind < 0) { fail_rc = envkind; goto wcleanup; }
    }
    SECURITY_ATTRIBUTES sa; sa.nLength = (DWORD)sizeof(sa); sa.lpSecurityDescriptor = NULL; sa.bInheritHandle = TRUE; if (flags & 8u) {
        HANDLE r, w; if (!CreatePipe(&r, &w, &sa, 0)) { fail_err = (int)GetLastError(); goto wcleanup; }
        child_in = r; par_in = w; (void)SetHandleInformation(w, HANDLE_FLAG_INHERIT, 0);
    } else if (flags & 64u) { child_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_in == INVALID_HANDLE_VALUE) { fail_err = (int)GetLastError(); goto wcleanup; }
    }
    if (flags & 16u) { HANDLE r, w; if (!CreatePipe(&r, &w, &sa, 0)) { fail_err = (int)GetLastError(); goto wcleanup; }
        child_out = w; par_out = r; (void)SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);
    } else if (flags & 128u) { child_out = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_out == INVALID_HANDLE_VALUE) { fail_err = (int)GetLastError(); goto wcleanup; }
    }
    if (flags & 32u) { HANDLE r, w; if (!CreatePipe(&r, &w, &sa, 0)) { fail_err = (int)GetLastError(); goto wcleanup; }
        child_err = w; par_err = r; (void)SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);
    } else if (flags & 256u) { child_err = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (child_err == INVALID_HANDLE_VALUE) { fail_err = (int)GetLastError(); goto wcleanup; }
    }
    HANDLE si_in = child_in != INVALID_HANDLE_VALUE ? child_in : GetStdHandle(STD_INPUT_HANDLE);
    HANDLE si_out = child_out != INVALID_HANDLE_VALUE ? child_out : GetStdHandle(STD_OUTPUT_HANDLE);
    HANDLE si_err = child_err != INVALID_HANDLE_VALUE ? child_err : GetStdHandle(STD_ERROR_HANDLE); DWORD creation = 0; if (envw) creation |= CREATE_UNICODE_ENVIRONMENT;
    int use_job = ((flags & 2u) && !(flags & 4u)) ? 1 : 0; if (use_job) creation |= CREATE_SUSPENDED;
    if (flags & 2u) creation |= CREATE_NO_WINDOW; if (flags & 4u) creation |= DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP; BOOL ok = FALSE; int spawn_err = 0;
    if (flags & 1024u) {
        HANDLE cand[3] = { si_in, si_out, si_err }; HANDLE inherit_list[3]; DWORD n_inherit = 0; for (int i = 0; i < 3; i++) {
            HANDLE hc = cand[i]; if (hc == NULL || hc == INVALID_HANDLE_VALUE) continue; DWORD hflags = 0;
            if (!GetHandleInformation(hc, &hflags) || (hflags & HANDLE_FLAG_INHERIT) == 0) continue; int dup = 0;
            for (DWORD k = 0; k < n_inherit; k++) if (inherit_list[k] == hc) { dup = 1; break; }
            if (!dup && n_inherit < 3u) inherit_list[n_inherit++] = hc;
        }
        if (n_inherit == 0) { STARTUPINFOW si; memset(&si, 0, sizeof(si));
            si.cb = (DWORD)sizeof(si); si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = si_in; si.hStdOutput = si_out; si.hStdError = si_err;
            ok = CreateProcessW(app, cmd, NULL, NULL, FALSE, creation, envw, cwdw, &si, &pi); if (!ok) spawn_err = (int)GetLastError();
        } else { STARTUPINFOEXW six; memset(&six, 0, sizeof(six)); six.StartupInfo.cb = (DWORD)sizeof(STARTUPINFOEXW); six.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            six.StartupInfo.hStdInput = si_in; six.StartupInfo.hStdOutput = si_out; six.StartupInfo.hStdError = si_err; SIZE_T attr_size = 0;
            (void)InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
            LPPROC_THREAD_ATTRIBUTE_LIST attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size ? attr_size : 1u); if (!attrs) spawn_err = ERROR_NOT_ENOUGH_MEMORY;
            else { if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size)) spawn_err = (int)GetLastError();
                else {
                    if (!UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit_list,
                                                   (SIZE_T)n_inherit * sizeof(HANDLE), NULL, NULL)) spawn_err = (int)GetLastError();
                    else { six.lpAttributeList = attrs;
                        ok = CreateProcessW(app, cmd, NULL, NULL, TRUE, creation | EXTENDED_STARTUPINFO_PRESENT, envw, cwdw, &six.StartupInfo, &pi);
                        if (!ok) spawn_err = (int)GetLastError();
                    }
                    DeleteProcThreadAttributeList(attrs);
                }
                free(attrs);
            }
        }
    } else { STARTUPINFOW si; memset(&si, 0, sizeof(si));
        si.cb = (DWORD)sizeof(si); si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = si_in; si.hStdOutput = si_out; si.hStdError = si_err;
        ok = CreateProcessW(app, cmd, NULL, NULL, TRUE, creation, envw, cwdw, &si, &pi); if (!ok) spawn_err = (int)GetLastError();
    }
    if (!ok) { fail_err = spawn_err ? spawn_err : (int)GetLastError(); goto wcleanup; }
    started = 1; if (child_in != INVALID_HANDLE_VALUE) { CloseHandle(child_in); child_in = INVALID_HANDLE_VALUE; }
    if (child_out != INVALID_HANDLE_VALUE) { CloseHandle(child_out); child_out = INVALID_HANDLE_VALUE; }
    if (child_err != INVALID_HANDLE_VALUE) { CloseHandle(child_err); child_err = INVALID_HANDLE_VALUE; }
    if ((flags & 2u) && !(flags & 4u)) { job = CreateJobObjectW(NULL, NULL); if (!job) { fail_err = (int)GetLastError(); goto wcleanup; }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli; memset(&jeli, 0, sizeof(jeli)); jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, (DWORD)sizeof(jeli))) { fail_err = (int)GetLastError(); goto wcleanup; }
        if (!AssignProcessToJobObject(job, pi.hProcess)) { fail_err = (int)GetLastError(); goto wcleanup; }
        if (ResumeThread(pi.hThread) == (DWORD)-1) { fail_err = (int)GetLastError(); goto wcleanup; }
    }
    if (par_in != INVALID_HANDLE_VALUE) { fd_in = win_fd_from_handle(par_in); par_in = INVALID_HANDLE_VALUE; if (fd_in < 0) { fail_err = EINVAL; goto wcleanup; } }
    if (par_out != INVALID_HANDLE_VALUE) { fd_out = win_fd_from_handle(par_out); par_out = INVALID_HANDLE_VALUE; if (fd_out < 0) { fail_err = EINVAL; goto wcleanup; } }
    if (par_err != INVALID_HANDLE_VALUE) { fd_err = win_fd_from_handle(par_err); par_err = INVALID_HANDLE_VALUE; if (fd_err < 0) { fail_err = EINVAL; goto wcleanup; } }
    HANDLE keep_proc = (flags & 4u) ? NULL : pi.hProcess; if (job || keep_proc) {
        int se; AcquireSRWLockExclusive(&g_jobs_lock); se = win_job_store_locked(pi.dwProcessId, job, keep_proc); ReleaseSRWLockExclusive(&g_jobs_lock);
        if (se != 0) { fail_err = se; goto wcleanup; }
        job = NULL; keep_proc = NULL;
    }
    *out_pid = (uint64_t)pi.dwProcessId; *out_in = fd_in; *out_out = fd_out; *out_err = fd_err;
    fd_in = -1; fd_out = -1; fd_err = -1; CloseHandle(pi.hThread); if ((flags & 4u) || keep_proc != NULL) CloseHandle(pi.hProcess);
    free(cmd); free(app); free(cwdw); free(envw); bsl_free(&argv); return 0;
wcleanup:
    if (started) { TerminateProcess(pi.hProcess, 1); CloseHandle(pi.hThread); CloseHandle(pi.hProcess); }
    if (job) CloseHandle(job); if (child_in != INVALID_HANDLE_VALUE) CloseHandle(child_in); if (child_out != INVALID_HANDLE_VALUE) CloseHandle(child_out);
    if (child_err != INVALID_HANDLE_VALUE) CloseHandle(child_err); if (par_in != INVALID_HANDLE_VALUE) CloseHandle(par_in);
    if (par_out != INVALID_HANDLE_VALUE) CloseHandle(par_out); if (par_err != INVALID_HANDLE_VALUE) CloseHandle(par_err); if (fd_in >= 0) (void)ba_farmos_fd_close(fd_in);
    if (fd_out >= 0) (void)ba_farmos_fd_close(fd_out); if (fd_err >= 0) (void)ba_farmos_fd_close(fd_err); free(cmd); free(app); free(cwdw); free(envw); bsl_free(&argv);
    if (fail_rc < 0) return fail_rc; return err_ret(fail_err ? fail_err : EINVAL);
}
int32_t ba_farmos_kill_pg(uint64_t pid, int32_t sig) {
    if (pid == 0 || pid > 0xffffffffULL || sig < 0) return inv_ret(); DWORD target = (DWORD)pid, code = (DWORD)(127 + sig); HANDLE job = NULL;
    AcquireSRWLockExclusive(&g_jobs_lock); for (size_t i = 0; i < g_jobs_len; i++) if (g_jobs[i].job != NULL && g_jobs[i].pid == target) { job = g_jobs[i].job; break; }
    ReleaseSRWLockExclusive(&g_jobs_lock); if (job) return TerminateJobObject(job, code) ? 0 : err_ret((int)GetLastError());
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, target); if (!h) return err_ret((int)GetLastError()); BOOL ok = TerminateProcess(h, code);
    int e = (int)GetLastError(); CloseHandle(h); return ok ? 0 : err_ret(e);
}
int32_t ba_farmos_wait_pid(uint64_t pid, int32_t timeout_ms, int32_t *out_code, int32_t *out_sig) {
    if (pid == 0 || pid > 0xffffffffULL) return inv_ret(); DWORD target = (DWORD)pid; HANDLE h = NULL; int owned_open = 0; AcquireSRWLockExclusive(&g_jobs_lock);
    for (size_t i = 0; i < g_jobs_len; i++) if (g_jobs[i].proc != NULL && g_jobs[i].pid == target) { h = g_jobs[i].proc; break; }
    ReleaseSRWLockExclusive(&g_jobs_lock); if (!h) {
        h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, target); if (!h) return err_ret((int)GetLastError()); owned_open = 1;
    }
    DWORD wait = timeout_ms < 0 ? INFINITE : (DWORD)timeout_ms; DWORD wr = WaitForSingleObject(h, wait);
    if (wr == WAIT_TIMEOUT) { if (owned_open) CloseHandle(h); return -2; }
    DWORD code = 0; int err = 0; if (wr != WAIT_OBJECT_0) err = (int)GetLastError();
    else if (!GetExitCodeProcess(h, &code)) err = (int)GetLastError(); if (owned_open) CloseHandle(h); HANDLE rel_job = NULL, rel_proc = NULL;
    AcquireSRWLockExclusive(&g_jobs_lock); for (size_t i = 0; i < g_jobs_len; i++) {
        if ((g_jobs[i].job != NULL || g_jobs[i].proc != NULL) && g_jobs[i].pid == target) {
            rel_job = g_jobs[i].job; rel_proc = g_jobs[i].proc; g_jobs[i].job = NULL; g_jobs[i].proc = NULL; g_jobs[i].pid = 0; break;
        }
    }
    ReleaseSRWLockExclusive(&g_jobs_lock); if (rel_proc) CloseHandle(rel_proc); if (rel_job) CloseHandle(rel_job); if (err != 0) return err_ret(err);
    if (out_code) *out_code = (int32_t)code; if (out_sig) *out_sig = 0; return 0;
}
int32_t ba_farmos_exec_replace(const uint8_t *argv_bsl, size_t argv_len) { (void)argv_bsl; (void)argv_len; g_err = ENOTSUP; return -7;
}
int32_t ba_farmos_detach_stdout(void) { int duped = _dup(1); if (duped < 0) return err_ret(errno); HANDLE h = win_fd_handle(duped);
    if (h != INVALID_HANDLE_VALUE) (void)SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0); int nul = _open("NUL", _O_WRONLY | _O_BINARY);
    if (nul < 0) { int e = errno; _close(duped); return err_ret(e); }
    if (_dup2(nul, 1) < 0) { int e = errno; _close(nul); _close(duped); return err_ret(e); }
    _close(nul); return duped;
}
int32_t ba_farmos_env_snapshot(uint8_t *out, size_t out_len, uint64_t *need_out) {
    if (!need_out) return inv_ret(); LPWCH block = GetEnvironmentStringsW(); if (!block) return err_ret((int)GetLastError()); size_t count = 0; uint64_t total = 4;
    const wchar_t *p = block; while (*p) {
        size_t wlen = wcslen(p); if (*p != L'=' && wlen > 0) { if (wlen > (size_t)INT_MAX) { FreeEnvironmentStringsW(block); return err_ret(ENAMETOOLONG); }
            int n = WideCharToMultiByte(CP_UTF8, 0, p, (int)wlen, NULL, 0, NULL, NULL);
            if (n <= 0 || count >= (size_t)UINT32_MAX || total > UINT64_MAX - 4u - (uint64_t)n) {
                FreeEnvironmentStringsW(block); return err_ret(n <= 0 ? EINVAL : EOVERFLOW);
            }
            total += 4u + (uint64_t)n; count++;
        }
        p += wlen + 1u;
    }
    if (!out || (uint64_t)out_len < total) { FreeEnvironmentStringsW(block); return buf_ret(need_out, total); }
    put_u32le(out, (uint32_t)count); size_t at = 4; p = block; while (*p) {
        size_t wlen = wcslen(p); if (*p != L'=' && wlen > 0) {
            int bytes = WideCharToMultiByte(CP_UTF8, 0, p, (int)wlen, NULL, 0, NULL, NULL); if (bytes <= 0) { FreeEnvironmentStringsW(block); return err_ret(EINVAL); }
            put_u32le(out + at, (uint32_t)bytes); at += 4; if (WideCharToMultiByte(CP_UTF8, 0, p, (int)wlen, (char *)out + at, bytes, NULL, NULL) != bytes) {
                FreeEnvironmentStringsW(block); return err_ret(EINVAL);
            }
            at += (size_t)bytes;
        }
        p += wlen + 1u;
    }
    FreeEnvironmentStringsW(block);
    *need_out = total; return 0;
}
int32_t ba_farmos_unsetenv(const uint8_t *name, size_t n) {
    char *nbuf = NULL; int prc = dup_path(name, n, 0, &nbuf); if (prc != 0) return prc; if (strchr(nbuf, '=') != NULL) { free(nbuf); return inv_ret(); }
    int rc = _putenv_s(nbuf, ""); free(nbuf); return rc != 0 ? err_ret(rc) : 0;
}
void ba_farmos_exit_now(int32_t code) { ExitProcess((UINT)code); }
