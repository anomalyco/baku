/* Win32 / Winsock2 (Windows x64) syscall adapter for pure-Blood ba-daemon.
 * Portable data structures and sync wrappers live in os_rt.c.
 *
 * Interoperability invariants (must match the Rust crates):
 *   - IPC: Winsock2 AF_UNIX SOCK_STREAM, UTF-8 path 1..=107 bytes; shutdown
 *     also calls CancelIoEx (crates/ba-protocol/src/transport.rs).
 *   - LifeLock: LockFileEx / UnlockFileEx on 1 byte at offset 0x40000000 (1 GiB)
 *     with FILE_SHARE_READ|WRITE|DELETE (crates/ba-supervisor/src/liveness/windows.rs).
 *   - stat_id: (volume_serial, file_index) for openable files so it matches
 *     fstat_id; (creation_time, last_write_time) fallback for AF_UNIX endpoints
 *     (crates/ba-daemon/src/lib.rs).
 *   - spawn_worker: assigns child to a KILL_ON_JOB_CLOSE Job Object and, when
 *     passing a socket on target_fd == 0, sends WSAPROTOCOL_INFOW over a piped
 *     stdin (crates/ba-daemon/src/renderer/windows.rs).
 */

#ifdef _WIN32

#include "os_rt_internal.h"

#include <bcrypt.h>
#include <process.h>
#include <signal.h>
#include <wchar.h>

#ifndef WSA_FLAG_NO_HANDLE_INHERIT
#define WSA_FLAG_NO_HANDLE_INHERIT 0x80
#endif
#ifndef ENOTSUP
#define ENOTSUP 129
#endif
#ifndef EOVERFLOW
#define EOVERFLOW 132
#endif

#define BA_WIN_LOCK_OFFSET ((DWORD)0x40000000u)
#define BA_WIN_LOCK_LENGTH ((DWORD)1u)
#define BA_WIN_SHARE_ALL   (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
#define BA_WIN_UNIX_PATH_MAX 108
#define BA_WIN_IO_MAX      ((size_t)0x7fffffffu)
#define BA_WIN_FD_BASE     3

/* ABI-identical to Windows SDK <afunix.h> SOCKADDR_UN. */
typedef struct ba_sockaddr_un {
    USHORT sun_family;
    char sun_path[BA_WIN_UNIX_PATH_MAX];
} ba_sockaddr_un_t;

/* -------------------------------------------------------------------------
 * Error mapping & UTF-8 <-> UTF-16 helpers
 * ------------------------------------------------------------------------- */

static int win_err_to_errno(DWORD err) {
    switch (err) {
        case ERROR_SUCCESS:             return 0;
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND:
        case ERROR_INVALID_DRIVE:       return ENOENT;
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION:   return EACCES;
        case ERROR_LOCK_VIOLATION:      return EWOULDBLOCK;
        case ERROR_ALREADY_EXISTS:
        case ERROR_FILE_EXISTS:         return EEXIST;
        case ERROR_INVALID_HANDLE:      return EBADF;
        case ERROR_NOT_ENOUGH_MEMORY:
        case ERROR_OUTOFMEMORY:         return ENOMEM;
        case ERROR_INVALID_PARAMETER:   return EINVAL;
        case ERROR_BUFFER_OVERFLOW:
        case ERROR_FILENAME_EXCED_RANGE:return ENAMETOOLONG;
        case ERROR_BROKEN_PIPE:
        case ERROR_NO_DATA:             return EPIPE;
        case ERROR_DISK_FULL:
        case ERROR_HANDLE_DISK_FULL:    return ENOSPC;
        case ERROR_OPERATION_ABORTED:   return EINTR;
        case ERROR_TIMEOUT:
        case WAIT_TIMEOUT:              return ETIMEDOUT;
        case ERROR_DIRECTORY:           return ENOTDIR;
        case ERROR_NOT_SUPPORTED:       return ENOTSUP;
        default:                        return EIO;
    }
}

static int wsa_err_to_errno(int err) {
    switch (err) {
        case 0:                 return 0;
        case WSAEINTR:          return EINTR;
        case WSAEBADF:
        case WSAENOTSOCK:       return EBADF;
        case WSAEACCES:         return EACCES;
        case WSAEINVAL:         return EINVAL;
        case WSAEMFILE:         return EMFILE;
        case WSAEWOULDBLOCK:    return EWOULDBLOCK;
        case WSAEINPROGRESS:    return EINPROGRESS;
        case WSAEALREADY:       return EALREADY;
        case WSAEADDRINUSE:     return EADDRINUSE;
        case WSAEADDRNOTAVAIL:  return EADDRNOTAVAIL;
        case WSAECONNABORTED:   return ECONNABORTED;
        case WSAECONNRESET:     return ECONNRESET;
        case WSAENOBUFS:        return ENOBUFS;
        case WSAENOTCONN:       return ENOTCONN;
        case WSAESHUTDOWN:      return EPIPE;
        case WSAETIMEDOUT:      return ETIMEDOUT;
        case WSAECONNREFUSED:   return ECONNREFUSED;
        case WSAENAMETOOLONG:   return ENAMETOOLONG;
        case WSAEOPNOTSUPP:     return ENOTSUP;
        case WSA_OPERATION_ABORTED: return EINTR;
        default:                return EIO;
    }
}

static wchar_t *win_utf8_to_wide(const uint8_t *s, size_t len, int allow_empty) {
    if (len == 0) {
        if (!allow_empty) {
            ba_os_set_errno(EINVAL);
            return NULL;
        }
        wchar_t *empty = (wchar_t *)malloc(sizeof(wchar_t));
        if (!empty) {
            ba_os_set_errno(ENOMEM);
            return NULL;
        }
        empty[0] = L'\0';
        return empty;
    }
    if (!s || len > (size_t)INT_MAX || memchr(s, '\0', len) != NULL) {
        ba_os_set_errno(EINVAL);
        return NULL;
    }
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)s, (int)len, NULL, 0);
    if (n <= 0) {
        ba_os_set_errno(EINVAL);
        return NULL;
    }
    wchar_t *w = (wchar_t *)malloc(((size_t)n + 1u) * sizeof(wchar_t));
    if (!w) {
        ba_os_set_errno(ENOMEM);
        return NULL;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)s, (int)len, w, n) != n) {
        free(w);
        ba_os_set_errno(EINVAL);
        return NULL;
    }
    w[n] = L'\0';
    return w;
}

static wchar_t *win_cstr_to_wide(const char *s, int allow_empty) {
    if (!s) {
        ba_os_set_errno(EINVAL);
        return NULL;
    }
    return win_utf8_to_wide((const uint8_t *)s, strlen(s), allow_empty);
}

static char *win_wide_to_utf8(const wchar_t *w) {
    if (!w) {
        return NULL;
    }
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (n <= 0) {
        return NULL;
    }
    char *s = (char *)malloc((size_t)n);
    if (!s) {
        return NULL;
    }
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL) != n) {
        free(s);
        return NULL;
    }
    return s;
}

static void win_save_last_dlerr(const char *prefix, DWORD err) {
    wchar_t *wmsg = NULL;
    DWORD n = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL, err, 0, (LPWSTR)&wmsg, 0, NULL
    );
    char *umsg = (n > 0 && wmsg) ? win_wide_to_utf8(wmsg) : NULL;
    if (wmsg) {
        LocalFree(wmsg);
    }
    if (umsg) {
        size_t len = strlen(umsg);
        while (len > 0 && (umsg[len - 1] == '\r' || umsg[len - 1] == '\n' || umsg[len - 1] == ' ')) {
            umsg[--len] = '\0';
        }
        ba_os_tls_save_dlerr(umsg);
        free(umsg);
    } else {
        char buf[96];
        (void)snprintf(buf, sizeof(buf), "%s (Win32 error %lu)", prefix, (unsigned long)err);
        ba_os_tls_save_dlerr(buf);
    }
}

/* -------------------------------------------------------------------------
 * Winsock2 once-init
 * ------------------------------------------------------------------------- */

static INIT_ONCE g_wsa_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK win_wsa_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    WSADATA data;
    return WSAStartup(MAKEWORD(2, 2), &data) == 0 ? TRUE : FALSE;
}

static int win_wsa_ensure(void) {
    if (!InitOnceExecuteOnce(&g_wsa_once, win_wsa_init_cb, NULL, NULL)) {
        ba_os_set_errno(EIO);
        return -1;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Clocks, random, threads, sleep, pid
 * ------------------------------------------------------------------------- */

static INIT_ONCE g_qpc_once = INIT_ONCE_STATIC_INIT;
static uint64_t g_qpc_freq = 0;

static BOOL CALLBACK win_qpc_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    LARGE_INTEGER f;
    if (QueryPerformanceFrequency(&f) && f.QuadPart > 0) {
        g_qpc_freq = (uint64_t)f.QuadPart;
    }
    return TRUE;
}

uint64_t ba_os_monotonic_ns(void) {
    (void)InitOnceExecuteOnce(&g_qpc_once, win_qpc_init_cb, NULL, NULL);
    LARGE_INTEGER c;
    if (g_qpc_freq == 0 || !QueryPerformanceCounter(&c) || c.QuadPart < 0) {
        return 0;
    }
    uint64_t ticks = (uint64_t)c.QuadPart;
    uint64_t secs = ticks / g_qpc_freq;
    uint64_t rem = ticks % g_qpc_freq;
    return secs * 1000000000ULL + (rem * 1000000000ULL) / g_qpc_freq;
}

static uint64_t os_realtime_ns_local(void) {
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t t = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    const uint64_t unix_epoch_100ns = 116444736000000000ULL;
    if (t <= unix_epoch_100ns) {
        return 0;
    }
    return (t - unix_epoch_100ns) * 100ULL;
}

uint64_t os_platform_random_u64(void) {
    uint64_t v = 0;
    if (BCryptGenRandom(NULL, (PUCHAR)&v, (ULONG)sizeof(v), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0) {
        return v;
    }
    static _Atomic uint64_t fallback_ctr = 0x9e3779b97f4a7c15ULL;
    uint64_t c = atomic_fetch_add_explicit(&fallback_ctr, 0x9e3779b97f4a7c15ULL, memory_order_relaxed);
    v = ba_os_monotonic_ns() ^ os_realtime_ns_local() ^ ((uint64_t)GetCurrentProcessId() << 32) ^ c;
    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 27;
    v *= 0x94d049bb133111ebULL;
    v ^= v >> 31;
    return v;
}

typedef struct ba_thread_start {
    uint32_t kind;
    uint64_t arg;
    ba_thread_entry_fn fn;
} ba_thread_start_t;

typedef struct ba_thread_handle {
    HANDLE h;
} ba_thread_handle_t;

static unsigned __stdcall win_thread_bootstrap(void *raw) {
    ba_thread_start_t *st = (ba_thread_start_t *)raw;
    uint32_t kind = st->kind;
    uint64_t arg = st->arg;
    ba_thread_entry_fn fn = st->fn;
    free(st);
    if (fn) {
        fn(kind, arg);
    }
    return 0;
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

    ba_thread_handle_t *wrap = NULL;
    if (!detached) {
        wrap = (ba_thread_handle_t *)malloc(sizeof(ba_thread_handle_t));
        if (!wrap) {
            free(st);
            ba_os_set_errno(ENOMEM);
            return 0;
        }
    }

    uintptr_t th = _beginthreadex(
        NULL,
        (unsigned)BA_OS_THREAD_STACK,
        win_thread_bootstrap,
        st,
        STACK_SIZE_PARAM_IS_A_RESERVATION,
        NULL
    );
    if (th == 0) {
        int saved = errno != 0 ? errno : EAGAIN;
        free(wrap);
        free(st);
        ba_os_set_errno(saved);
        return 0;
    }
    if (detached) {
        (void)CloseHandle((HANDLE)th);
        return 1;
    }
    wrap->h = (HANDLE)th;
    return (uint64_t)(uintptr_t)wrap;
}

int32_t ba_os_thread_join(uint64_t handle) {
    if (handle == 0 || handle == 1) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    ba_thread_handle_t *wrap = (ba_thread_handle_t *)(uintptr_t)handle;
    DWORD rc = WaitForSingleObject(wrap->h, INFINITE);
    DWORD err = rc == WAIT_FAILED ? GetLastError() : 0;
    (void)CloseHandle(wrap->h);
    free(wrap);
    if (rc != WAIT_OBJECT_0) {
        ba_os_set_errno(win_err_to_errno(err));
        return -1;
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Console control signals
 * ------------------------------------------------------------------------- */

static _Atomic int32_t g_stop_sig = 0;

static BOOL WINAPI win_ctrl_handler(DWORD ctrl_type) {
    int32_t sig = 0;
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
            sig = SIGINT;
            break;
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            sig = SIGTERM;
            break;
        default:
            return FALSE;
    }
    int32_t expected = 0;
    (void)atomic_compare_exchange_strong_explicit(
        &g_stop_sig, &expected, sig, memory_order_seq_cst, memory_order_relaxed
    );
    return TRUE;
}

int32_t ba_os_install_signals(void) {
    atomic_store_explicit(&g_stop_sig, 0, memory_order_seq_cst);
    if (!SetConsoleCtrlHandler(win_ctrl_handler, TRUE)) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        return -1;
    }
    return 0;
}

int32_t ba_os_signal_received(void) {
    return atomic_load_explicit(&g_stop_sig, memory_order_acquire);
}

/* -------------------------------------------------------------------------
 * Unified growable int32_t descriptor table (avoids 64-bit HANDLE/SOCKET
 * truncation and unifies close/dup across sockets, lock files, and SHM).
 * ------------------------------------------------------------------------- */

typedef enum ba_fd_kind {
    BA_FD_FREE = 0,
    BA_FD_SOCK = 1,
    BA_FD_FILE = 2,
    BA_FD_SHM  = 3
} ba_fd_kind_t;

typedef struct ba_fd_slot {
    ba_fd_kind_t kind;
    int flags; /* SOCK: 1 = nonblocking; SHM: 1 = readonly */
    SOCKET sock;
    HANDLE handle;
    uint64_t size;
} ba_fd_slot_t;

static SRWLOCK g_fd_lock = SRWLOCK_INIT;
static ba_fd_slot_t *g_fds = NULL;
static size_t g_fds_cap = 0;

static int32_t win_fd_alloc(ba_fd_slot_t entry) {
    AcquireSRWLockExclusive(&g_fd_lock);
    size_t idx = g_fds_cap;
    for (size_t i = 0; i < g_fds_cap; i++) {
        if (g_fds[i].kind == BA_FD_FREE) {
            idx = i;
            break;
        }
    }
    if (idx == g_fds_cap) {
        size_t next = g_fds_cap == 0 ? 64 : g_fds_cap * 2;
        if (next < g_fds_cap || next > (size_t)(INT32_MAX - BA_WIN_FD_BASE) ||
            next > SIZE_MAX / sizeof(ba_fd_slot_t)) {
            ReleaseSRWLockExclusive(&g_fd_lock);
            ba_os_set_errno(EMFILE);
            return -1;
        }
        ba_fd_slot_t *grown = (ba_fd_slot_t *)realloc(g_fds, next * sizeof(ba_fd_slot_t));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_fd_lock);
            ba_os_set_errno(ENOMEM);
            return -1;
        }
        memset(grown + g_fds_cap, 0, (next - g_fds_cap) * sizeof(ba_fd_slot_t));
        g_fds = grown;
        g_fds_cap = next;
    }
    g_fds[idx] = entry;
    ReleaseSRWLockExclusive(&g_fd_lock);
    return (int32_t)(idx + BA_WIN_FD_BASE);
}

static int win_fd_get(int32_t fd, ba_fd_slot_t *out) {
    if (fd < BA_WIN_FD_BASE) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    size_t idx = (size_t)(fd - BA_WIN_FD_BASE);
    AcquireSRWLockShared(&g_fd_lock);
    if (idx >= g_fds_cap || g_fds[idx].kind == BA_FD_FREE) {
        ReleaseSRWLockShared(&g_fd_lock);
        ba_os_set_errno(EBADF);
        return -1;
    }
    *out = g_fds[idx];
    ReleaseSRWLockShared(&g_fd_lock);
    return 0;
}

static int win_fd_take(int32_t fd, ba_fd_slot_t *out) {
    if (fd < BA_WIN_FD_BASE) {
        return -1;
    }
    size_t idx = (size_t)(fd - BA_WIN_FD_BASE);
    AcquireSRWLockExclusive(&g_fd_lock);
    if (idx >= g_fds_cap || g_fds[idx].kind == BA_FD_FREE) {
        ReleaseSRWLockExclusive(&g_fd_lock);
        return -1;
    }
    *out = g_fds[idx];
    memset(&g_fds[idx], 0, sizeof(ba_fd_slot_t));
    ReleaseSRWLockExclusive(&g_fd_lock);
    return 0;
}

static int32_t win_fd_alloc_sock(SOCKET s, int nonblock) {
    ba_fd_slot_t e;
    memset(&e, 0, sizeof(e));
    e.kind = BA_FD_SOCK;
    e.flags = nonblock ? 1 : 0;
    e.sock = s;
    return win_fd_alloc(e);
}

static int32_t win_fd_alloc_file(HANDLE h) {
    ba_fd_slot_t e;
    memset(&e, 0, sizeof(e));
    e.kind = BA_FD_FILE;
    e.handle = h;
    return win_fd_alloc(e);
}

static int32_t win_fd_alloc_shm(HANDLE h, uint64_t size, int readonly) {
    ba_fd_slot_t e;
    memset(&e, 0, sizeof(e));
    e.kind = BA_FD_SHM;
    e.flags = readonly ? 1 : 0;
    e.handle = h;
    e.size = size;
    return win_fd_alloc(e);
}

static SOCKET win_fd_sock(int32_t fd, int *out_nb) {
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0 || e.kind != BA_FD_SOCK) {
        ba_os_set_errno(EBADF);
        return INVALID_SOCKET;
    }
    if (out_nb) {
        *out_nb = e.flags;
    }
    return e.sock;
}

void ba_os_close(int32_t fd) {
    ba_fd_slot_t e;
    if (win_fd_take(fd, &e) != 0) {
        return;
    }
    if (e.kind == BA_FD_SOCK) {
        (void)closesocket(e.sock);
    } else if (e.handle && e.handle != INVALID_HANDLE_VALUE) {
        (void)CloseHandle(e.handle);
    }
}

int32_t ba_os_shutdown_fd(int32_t fd, int32_t how) {
    SOCKET s = win_fd_sock(fd, NULL);
    if (s == INVALID_SOCKET) {
        return -1;
    }
    int sh = SD_BOTH;
    if (how == 0) {
        sh = SD_RECEIVE;
    } else if (how == 1) {
        sh = SD_SEND;
    } else if (how != 2) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    int rc = shutdown(s, sh);
    int saved = rc == SOCKET_ERROR ? WSAGetLastError() : 0;
    /* Wake a recv already blocked on a silent AF_UNIX peer (transport.rs). */
    (void)CancelIoEx((HANDLE)(uintptr_t)s, NULL);
    if (rc == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(saved));
        return -1;
    }
    return 0;
}

int32_t ba_os_set_blocking(int32_t fd, int32_t blocking) {
    SOCKET s = win_fd_sock(fd, NULL);
    if (s == INVALID_SOCKET) {
        return -1;
    }
    u_long mode = blocking ? 0u : 1u;
    if (ioctlsocket(s, (long)FIONBIO, &mode) == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        return -1;
    }
    size_t idx = (size_t)(fd - BA_WIN_FD_BASE);
    AcquireSRWLockExclusive(&g_fd_lock);
    if (idx < g_fds_cap && g_fds[idx].kind == BA_FD_SOCK && g_fds[idx].sock == s) {
        g_fds[idx].flags = blocking ? 0 : 1;
    }
    ReleaseSRWLockExclusive(&g_fd_lock);
    return 0;
}

int32_t ba_os_set_cloexec(int32_t fd, int32_t on) {
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0) {
        return -1;
    }
    HANDLE h = e.kind == BA_FD_SOCK ? (HANDLE)(uintptr_t)e.sock : e.handle;
    if (!h || h == INVALID_HANDLE_VALUE) {
        return 0;
    }
    if (!SetHandleInformation(h, HANDLE_FLAG_INHERIT, on ? 0 : HANDLE_FLAG_INHERIT)) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        return -1;
    }
    return 0;
}

int32_t ba_os_dup_cloexec(int32_t fd) {
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0) {
        return -1;
    }
    if (e.kind == BA_FD_SOCK) {
        WSAPROTOCOL_INFOW info;
        memset(&info, 0, sizeof(info));
        if (WSADuplicateSocketW(e.sock, GetCurrentProcessId(), &info) != 0) {
            ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
            return -1;
        }
        SOCKET ns = WSASocketW(
            info.iAddressFamily, info.iSocketType, info.iProtocol,
            &info, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT
        );
        if (ns == INVALID_SOCKET) {
            ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
            return -1;
        }
        int32_t nfd = win_fd_alloc_sock(ns, e.flags);
        if (nfd < 0) {
            (void)closesocket(ns);
        }
        return nfd;
    }
    HANDLE dup = NULL;
    if (e.handle && e.handle != INVALID_HANDLE_VALUE) {
        HANDLE self = GetCurrentProcess();
        if (!DuplicateHandle(self, e.handle, self, &dup, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            return -1;
        }
    }
    int32_t nfd = e.kind == BA_FD_FILE
        ? win_fd_alloc_file(dup)
        : win_fd_alloc_shm(dup, e.size, e.flags);
    if (nfd < 0 && dup) {
        (void)CloseHandle(dup);
    }
    return nfd;
}

/* -------------------------------------------------------------------------
 * Directories, unlink, stat_id, is_regular_file, LifeLock (LockFileEx)
 * ------------------------------------------------------------------------- */

static int win_is_sep(wchar_t c) {
    return c == L'\\' || c == L'/';
}

static int win_mkdir_one(const wchar_t *dir) {
    if (CreateDirectoryW(dir, NULL)) {
        return 0;
    }
    DWORD err = GetLastError();
    if (err == ERROR_ALREADY_EXISTS || err == ERROR_ACCESS_DENIED) {
        DWORD attr = GetFileAttributesW(dir);
        if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            return 0;
        }
        if (err == ERROR_ALREADY_EXISTS) {
            ba_os_set_errno(ENOTDIR);
            return -1;
        }
    }
    ba_os_set_errno(win_err_to_errno(err));
    return -1;
}

static int win_mkdir_p_wide(wchar_t *w) {
    size_t len = wcslen(w);
    for (size_t i = 0; i < len; i++) {
        if (w[i] == L'/') {
            w[i] = L'\\';
        }
    }
    size_t root_end = 0;
    if (len >= 4 && w[0] == L'\\' && w[1] == L'\\' && (w[2] == L'?' || w[2] == L'.') && w[3] == L'\\') {
        root_end = 4;
        if (len >= 6 && w[5] == L':') {
            root_end = (len >= 7 && w[6] == L'\\') ? 7 : 6;
        }
    } else if (len >= 2 && w[1] == L':') {
        root_end = (len >= 3 && w[2] == L'\\') ? 3 : 2;
    } else if (len >= 2 && w[0] == L'\\' && w[1] == L'\\') {
        size_t i = 2;
        while (i < len && w[i] != L'\\') i++;
        if (i < len) i++;
        while (i < len && w[i] != L'\\') i++;
        root_end = i < len ? i + 1 : len;
    } else if (len >= 1 && w[0] == L'\\') {
        root_end = 1;
    }
    while (len > root_end && w[len - 1] == L'\\') {
        w[--len] = L'\0';
    }
    if (len <= root_end) {
        return 0;
    }
    for (size_t i = root_end; i < len; i++) {
        if (w[i] == L'\\') {
            w[i] = L'\0';
            if (win_mkdir_one(w) < 0) {
                return -1;
            }
            w[i] = L'\\';
        }
    }
    return win_mkdir_one(w);
}

int32_t ba_os_mkdir_parent_0700(const uint8_t *path, size_t path_len) {
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return -1;
    }
    size_t len = wcslen(w);
    size_t sep = len;
    for (size_t i = len; i > 0; i--) {
        if (win_is_sep(w[i - 1])) {
            sep = i - 1;
            break;
        }
    }
    if (sep == len || sep == 0) {
        free(w);
        return 0;
    }
    w[sep] = L'\0';
    int rc = win_mkdir_p_wide(w);
    free(w);
    return (int32_t)rc;
}

int32_t ba_os_unlink(const uint8_t *path, size_t path_len) {
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return -1;
    }
    BOOL ok = DeleteFileW(w);
    DWORD err = ok ? 0 : GetLastError();
    free(w);
    if (ok || err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
        return 0;
    }
    ba_os_set_errno(win_err_to_errno(err));
    return -1;
}

static int win_handle_id(HANDLE h, uint64_t *out_a, uint64_t *out_b) {
    BY_HANDLE_FILE_INFORMATION info;
    memset(&info, 0, sizeof(info));
    if (!GetFileInformationByHandle(h, &info)) {
        return -1;
    }
    *out_a = (uint64_t)info.dwVolumeSerialNumber;
    *out_b = ((uint64_t)info.nFileIndexHigh << 32) | (uint64_t)info.nFileIndexLow;
    return 0;
}

static int win_path_id(const wchar_t *w, uint64_t *out_a, uint64_t *out_b) {
    HANDLE h = CreateFileW(
        w, 0, BA_WIN_SHARE_ALL, NULL, OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL
    );
    if (h != INVALID_HANDLE_VALUE) {
        int rc = win_handle_id(h, out_a, out_b);
        DWORD err = rc == 0 ? 0 : GetLastError();
        (void)CloseHandle(h);
        if (rc == 0) {
            return 0;
        }
        ba_os_set_errno(win_err_to_errno(err));
        return -1;
    }
    /* AF_UNIX socket reparse points cannot always be opened with CreateFileW;
     * match crates/ba-daemon/src/lib.rs::file_identity using timestamps. */
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (GetFileAttributesExW(w, GetFileExInfoStandard, &fad)) {
        *out_a = ((uint64_t)fad.ftCreationTime.dwHighDateTime << 32) |
                 (uint64_t)fad.ftCreationTime.dwLowDateTime;
        *out_b = ((uint64_t)fad.ftLastWriteTime.dwHighDateTime << 32) |
                 (uint64_t)fad.ftLastWriteTime.dwLowDateTime;
        return 0;
    }
    ba_os_set_errno(win_err_to_errno(GetLastError()));
    return -1;
}

int32_t ba_os_stat_id(const uint8_t *path, size_t path_len, uint8_t *out16, size_t out16_len) {
    if (!out16 || out16_len < 16) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return -1;
    }
    uint64_t a = 0, b = 0;
    int rc = win_path_id(w, &a, &b);
    free(w);
    if (rc != 0) {
        return -1;
    }
    os_put_u64_le(out16, a);
    os_put_u64_le(out16 + 8, b);
    return 0;
}

int32_t ba_os_fstat_id(int32_t fd, uint8_t *out16, size_t out16_len) {
    if (!out16 || out16_len < 16) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0 || e.kind != BA_FD_FILE) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    uint64_t a = 0, b = 0;
    if (win_handle_id(e.handle, &a, &b) != 0) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        return -1;
    }
    os_put_u64_le(out16, a);
    os_put_u64_le(out16 + 8, b);
    return 0;
}

int32_t ba_os_is_regular_file(const uint8_t *path, size_t path_len) {
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return 0;
    }
    HANDLE h = CreateFileW(w, 0, BA_WIN_SHARE_ALL, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        free(w);
        if (err != ERROR_FILE_NOT_FOUND && err != ERROR_PATH_NOT_FOUND) {
            ba_os_set_errno(win_err_to_errno(err));
        }
        return 0;
    }
    DWORD ftype = GetFileType(h);
    BY_HANDLE_FILE_INFORMATION info;
    BOOL got = GetFileInformationByHandle(h, &info);
    (void)CloseHandle(h);
    free(w);
    return (ftype == FILE_TYPE_DISK && got && (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) ? 1 : 0;
}

static int win_lock_range(HANDLE h, int exclusive, int nonblock) {
    DWORD flags = 0;
    if (exclusive) flags |= LOCKFILE_EXCLUSIVE_LOCK;
    if (nonblock) flags |= LOCKFILE_FAIL_IMMEDIATELY;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = BA_WIN_LOCK_OFFSET;
    if (LockFileEx(h, flags, 0, BA_WIN_LOCK_LENGTH, 0, &ov)) {
        return 0;
    }
    DWORD err = GetLastError();
    if (nonblock && err == ERROR_LOCK_VIOLATION) {
        ba_os_set_errno(EWOULDBLOCK);
        return -2;
    }
    ba_os_set_errno(win_err_to_errno(err));
    return -1;
}

static void win_unlock_range(HANDLE h) {
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset = BA_WIN_LOCK_OFFSET;
    (void)UnlockFileEx(h, 0, BA_WIN_LOCK_LENGTH, 0, &ov);
}

static int win_same_file(HANDLE h, const wchar_t *w) {
    uint64_t ha = 0, hb = 0, pa = 0, pb = 0;
    if (win_handle_id(h, &ha, &hb) != 0) {
        return 0;
    }
    HANDLE cur = CreateFileW(w, 0, BA_WIN_SHARE_ALL, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (cur == INVALID_HANDLE_VALUE) {
        return 0;
    }
    int ok = win_handle_id(cur, &pa, &pb) == 0 && ha == pa && hb == pb;
    (void)CloseHandle(cur);
    return ok;
}

static int win_read_handle_all_tls(HANDLE h) {
    LARGE_INTEGER zero;
    zero.QuadPart = 0;
    (void)SetFilePointerEx(h, zero, NULL, FILE_BEGIN);
    size_t cap = 256, len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        ba_os_set_errno(ENOMEM);
        return -1;
    }
    for (;;) {
        if (len == cap) {
            if (cap > SIZE_MAX / 2) {
                free(buf);
                ba_os_set_errno(ENOMEM);
                return -1;
            }
            size_t next = cap * 2;
            uint8_t *grown = (uint8_t *)realloc(buf, next);
            if (!grown) {
                free(buf);
                ba_os_set_errno(ENOMEM);
                return -1;
            }
            buf = grown;
            cap = next;
        }
        DWORD want = (cap - len) > (size_t)0x40000000u ? 0x40000000u : (DWORD)(cap - len);
        DWORD got = 0;
        if (!ReadFile(h, buf + len, want, &got, NULL)) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            free(buf);
            return -1;
        }
        if (got == 0) {
            break;
        }
        len += (size_t)got;
    }
    return ba_os_tls_adopt(buf, len, 0, 0, 0);
}

int32_t ba_os_flock_open(const uint8_t *path, size_t path_len, int32_t nonblock) {
    if (ba_os_mkdir_parent_0700(path, path_len) < 0) {
        return -1;
    }
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return -1;
    }
    for (;;) {
        HANDLE h = CreateFileW(
            w, GENERIC_READ | GENERIC_WRITE, BA_WIN_SHARE_ALL,
            NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL
        );
        if (h == INVALID_HANDLE_VALUE) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            free(w);
            return -1;
        }
        int lrc = win_lock_range(h, 1, nonblock != 0);
        if (lrc != 0) {
            (void)CloseHandle(h);
            free(w);
            return (int32_t)lrc;
        }
        if (!win_same_file(h, w)) {
            win_unlock_range(h);
            (void)CloseHandle(h);
            continue;
        }
        int32_t fd = win_fd_alloc_file(h);
        if (fd < 0) {
            win_unlock_range(h);
            (void)CloseHandle(h);
        }
        free(w);
        return fd;
    }
}

int32_t ba_os_flock_write(int32_t fd, const uint8_t *data, size_t data_len) {
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0 || e.kind != BA_FD_FILE) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (data_len > 0 && !data) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    LARGE_INTEGER zero;
    zero.QuadPart = 0;
    if (!SetFilePointerEx(e.handle, zero, NULL, FILE_BEGIN) || !SetEndOfFile(e.handle)) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        return -1;
    }
    size_t done = 0;
    while (done < data_len) {
        DWORD want = (data_len - done) > (size_t)0x40000000u ? 0x40000000u : (DWORD)(data_len - done);
        DWORD wrote = 0;
        if (!WriteFile(e.handle, data + done, want, &wrote, NULL) || wrote == 0) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            return -1;
        }
        done += (size_t)wrote;
    }
    if (!FlushFileBuffers(e.handle)) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        return -1;
    }
    return 0;
}

int32_t ba_os_flock_probe(const uint8_t *path, size_t path_len) {
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return -1;
    }
    for (;;) {
        HANDLE h = CreateFileW(
            w, GENERIC_READ, BA_WIN_SHARE_ALL,
            NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
        );
        if (h == INVALID_HANDLE_VALUE) {
            DWORD err = GetLastError();
            free(w);
            if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
                return 0;
            }
            ba_os_set_errno(win_err_to_errno(err));
            return -1;
        }
        int held = 0;
        int lrc = win_lock_range(h, 0, 1);
        if (lrc == 0) {
            win_unlock_range(h);
        } else if (lrc == -2) {
            held = 1;
        } else {
            (void)CloseHandle(h);
            free(w);
            return -1;
        }
        if (held && win_read_handle_all_tls(h) != 0) {
            (void)ba_os_tls_set(NULL, 0, 0, 0, 0);
        }
        DWORD attr = GetFileAttributesW(w);
        if (attr == INVALID_FILE_ATTRIBUTES) {
            DWORD err = GetLastError();
            if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
                (void)CloseHandle(h);
                free(w);
                return 0;
            }
        } else if (!win_same_file(h, w)) {
            (void)CloseHandle(h);
            continue;
        }
        (void)CloseHandle(h);
        free(w);
        return held ? 1 : 0;
    }
}

void ba_os_flock_unlock_close(int32_t fd) {
    ba_fd_slot_t e;
    if (win_fd_take(fd, &e) != 0) {
        return;
    }
    if (e.kind == BA_FD_FILE && e.handle && e.handle != INVALID_HANDLE_VALUE) {
        win_unlock_range(e.handle);
        (void)CloseHandle(e.handle);
    }
}

/* -------------------------------------------------------------------------
 * Winsock2 AF_UNIX sockets, WSAPoll, SHM (CreateFileMappingW)
 * ------------------------------------------------------------------------- */

static SOCKET win_new_unix_socket(void) {
    if (win_wsa_ensure() != 0) {
        return INVALID_SOCKET;
    }
    SOCKET s = WSASocketW(
        AF_UNIX, SOCK_STREAM, 0, NULL, 0,
        WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT
    );
    if (s == INVALID_SOCKET) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
    }
    return s;
}

static int win_poll_one(SOCKET s, SHORT events, int timeout_ms, SHORT *out_revents) {
    WSAPOLLFD pfd;
    pfd.fd = s;
    pfd.events = events;
    pfd.revents = 0;
    int rc = WSAPoll(&pfd, 1, timeout_ms);
    if (out_revents) {
        *out_revents = pfd.revents;
    }
    return rc;
}

int32_t ba_os_listen_unix(const uint8_t *path, size_t path_len, int32_t backlog) {
    if (!path || path_len == 0 || memchr(path, '\0', path_len) != NULL) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (path_len >= BA_WIN_UNIX_PATH_MAX) {
        ba_os_set_errno(ENAMETOOLONG);
        return -1;
    }
    if (ba_os_mkdir_parent_0700(path, path_len) < 0) {
        return -1;
    }
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return -1;
    }
    DWORD attr = GetFileAttributesW(w);
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        free(w);
        ba_os_set_errno(EISDIR);
        return -1;
    }
    if (ba_os_unlink(path, path_len) < 0) {
        free(w);
        return -1;
    }
    SOCKET s = win_new_unix_socket();
    if (s == INVALID_SOCKET) {
        free(w);
        return -1;
    }
    ba_sockaddr_un_t addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, path_len);
    addr.sun_path[path_len] = '\0';

    if (bind(s, (const struct sockaddr *)&addr, (int)sizeof(addr)) == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        (void)closesocket(s);
        free(w);
        return -1;
    }
    int bl = backlog > 0 ? (int)backlog : 128;
    if (listen(s, bl) == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        (void)closesocket(s);
        (void)DeleteFileW(w);
        free(w);
        return -1;
    }
    u_long nb = 1;
    if (ioctlsocket(s, (long)FIONBIO, &nb) == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        (void)closesocket(s);
        (void)DeleteFileW(w);
        free(w);
        return -1;
    }
    int32_t fd = win_fd_alloc_sock(s, 1);
    if (fd < 0) {
        (void)closesocket(s);
        (void)DeleteFileW(w);
    }
    free(w);
    return fd;
}

int32_t ba_os_accept_unix(int32_t listen_fd) {
    SOCKET ls = win_fd_sock(listen_fd, NULL);
    if (ls == INVALID_SOCKET) {
        return -1;
    }
    SOCKET cs = accept(ls, NULL, NULL);
    if (cs == INVALID_SOCKET) {
        int err = WSAGetLastError();
        if (err == WSAEWOULDBLOCK || err == WSAEINTR) {
            return -2;
        }
        ba_os_set_errno(wsa_err_to_errno(err));
        return -1;
    }
    (void)SetHandleInformation((HANDLE)(uintptr_t)cs, HANDLE_FLAG_INHERIT, 0);
    u_long nb = 1;
    if (ioctlsocket(cs, (long)FIONBIO, &nb) == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        (void)closesocket(cs);
        return -1;
    }
    int32_t fd = win_fd_alloc_sock(cs, 1);
    if (fd < 0) {
        (void)closesocket(cs);
    }
    return fd;
}

int32_t ba_os_socketpair(int32_t *out2, size_t out2_len) {
    if (!out2 || out2_len < 2) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (win_wsa_ensure() != 0) {
        return -1;
    }
    /* Must be real AF_UNIX (not TCP loopback): renderer/windows.rs checks
     * WSAPROTOCOL_INFOW.iAddressFamily == AF_UNIX. */
    wchar_t wdir[MAX_PATH];
    DWORD dlen = GetEnvironmentVariableW(L"BAKU_RUNTIME_DIR", wdir, MAX_PATH);
    if (dlen == 0 || dlen >= MAX_PATH) {
        dlen = GetTempPathW(MAX_PATH, wdir);
    }
    char *dir = (dlen > 0 && dlen < MAX_PATH) ? win_wide_to_utf8(wdir) : NULL;
    if (!dir) {
        ba_os_set_errno(ENOENT);
        return -1;
    }
    size_t dl = strlen(dir);
    while (dl > 0 && (dir[dl - 1] == '\\' || dir[dl - 1] == '/')) {
        dir[--dl] = '\0';
    }

    ba_sockaddr_un_t addr;
    SOCKET lst = INVALID_SOCKET, a = INVALID_SOCKET, b = INVALID_SOCKET;
    wchar_t *wpath = NULL;
    for (int attempt = 0; attempt < 8; attempt++) {
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        uint64_t rnd = os_platform_random_u64();
        int pn = snprintf(
            addr.sun_path, sizeof(addr.sun_path), "%s\\bap-%lx-%016llx",
            dir, (unsigned long)GetCurrentProcessId(), (unsigned long long)rnd
        );
        if (pn <= 0 || (size_t)pn >= sizeof(addr.sun_path)) {
            free(dir);
            ba_os_set_errno(ENAMETOOLONG);
            return -1;
        }
        lst = win_new_unix_socket();
        if (lst == INVALID_SOCKET) {
            free(dir);
            return -1;
        }
        if (bind(lst, (const struct sockaddr *)&addr, (int)sizeof(addr)) == 0) {
            wpath = win_cstr_to_wide(addr.sun_path, 0);
            break;
        }
        int err = WSAGetLastError();
        (void)closesocket(lst);
        lst = INVALID_SOCKET;
        if (err != WSAEADDRINUSE) {
            free(dir);
            ba_os_set_errno(wsa_err_to_errno(err));
            return -1;
        }
    }
    free(dir);
    if (lst == INVALID_SOCKET) {
        ba_os_set_errno(EADDRINUSE);
        return -1;
    }
    if (listen(lst, 1) == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        goto fail;
    }
    a = win_new_unix_socket();
    if (a == INVALID_SOCKET) {
        goto fail;
    }
    if (connect(a, (const struct sockaddr *)&addr, (int)sizeof(addr)) == SOCKET_ERROR) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        goto fail;
    }
    b = accept(lst, NULL, NULL);
    if (b == INVALID_SOCKET) {
        ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
        goto fail;
    }
    (void)SetHandleInformation((HANDLE)(uintptr_t)b, HANDLE_FLAG_INHERIT, 0);
    (void)closesocket(lst);
    lst = INVALID_SOCKET;
    if (wpath) {
        (void)DeleteFileW(wpath);
        free(wpath);
        wpath = NULL;
    }
    int32_t fa = win_fd_alloc_sock(a, 0);
    if (fa < 0) {
        goto fail;
    }
    int32_t fb = win_fd_alloc_sock(b, 0);
    if (fb < 0) {
        ba_os_close(fa);
        a = INVALID_SOCKET;
        goto fail;
    }
    out2[0] = fa;
    out2[1] = fb;
    return 0;

fail:
    if (b != INVALID_SOCKET) (void)closesocket(b);
    if (a != INVALID_SOCKET) (void)closesocket(a);
    if (lst != INVALID_SOCKET) (void)closesocket(lst);
    if (wpath) {
        (void)DeleteFileW(wpath);
        free(wpath);
    }
    return -1;
}

static int win_clamp_io(size_t n) {
    return n > BA_WIN_IO_MAX ? (int)BA_WIN_IO_MAX : (int)n;
}

static int64_t win_recv_once_nb(SOCKET s, int is_nb, uint8_t *buf, size_t len) {
    if (!is_nb) {
        SHORT rev = 0;
        int prc = win_poll_one(s, POLLRDNORM, 0, &rev);
        if (prc == 0) return -2;
        if (prc == SOCKET_ERROR) {
            int err = WSAGetLastError();
            if (err == WSAEINTR) return -2;
            ba_os_set_errno(wsa_err_to_errno(err));
            return -1;
        }
        if ((rev & POLLNVAL) != 0) {
            ba_os_set_errno(EBADF);
            return -1;
        }
    }
    int r = recv(s, (char *)buf, win_clamp_io(len), 0);
    if (r >= 0) {
        return (int64_t)r;
    }
    int err = WSAGetLastError();
    if (err == WSAEWOULDBLOCK || err == WSAEINTR) {
        return -2;
    }
    ba_os_set_errno(wsa_err_to_errno(err));
    return -1;
}

static int64_t win_send_once_nb(SOCKET s, int is_nb, const uint8_t *buf, size_t len) {
    if (!is_nb) {
        SHORT rev = 0;
        int prc = win_poll_one(s, POLLWRNORM, 0, &rev);
        if (prc == 0) return -2;
        if (prc == SOCKET_ERROR) {
            int err = WSAGetLastError();
            if (err == WSAEINTR) return -2;
            ba_os_set_errno(wsa_err_to_errno(err));
            return -1;
        }
        if ((rev & POLLNVAL) != 0) {
            ba_os_set_errno(EBADF);
            return -1;
        }
    }
    int w = send(s, (const char *)buf, win_clamp_io(len), 0);
    if (w > 0) {
        return (int64_t)w;
    }
    if (w == 0) {
        ba_os_set_errno(EPIPE);
        return -1;
    }
    int err = WSAGetLastError();
    if (err == WSAEWOULDBLOCK || err == WSAEINTR) {
        return -2;
    }
    ba_os_set_errno(wsa_err_to_errno(err));
    return -1;
}

int64_t ba_os_recv_nb(int32_t fd, uint8_t *buf, size_t buf_cap) {
    int is_nb = 0;
    SOCKET s = win_fd_sock(fd, &is_nb);
    if (s == INVALID_SOCKET) return -1;
    if (buf_cap == 0) return 0;
    if (!buf) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    return win_recv_once_nb(s, is_nb, buf, buf_cap);
}

int64_t ba_os_send_nb(int32_t fd, const uint8_t *buf, size_t buf_len, uint64_t off) {
    int is_nb = 0;
    SOCKET s = win_fd_sock(fd, &is_nb);
    if (s == INVALID_SOCKET) return -1;
    if (off >= (uint64_t)buf_len) return 0;
    if (!buf) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    return win_send_once_nb(s, is_nb, buf + (size_t)off, buf_len - (size_t)off);
}

int64_t ba_os_read_exact(int32_t fd, uint8_t *buf, size_t buf_cap, uint64_t n, int32_t timeout_ms) {
    int is_nb = 0;
    SOCKET s = win_fd_sock(fd, &is_nb);
    if (s == INVALID_SOCKET) return -1;
    if (n == 0) return 0;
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
        SHORT rev = 0;
        int prc = win_poll_one(s, POLLRDNORM, wait_ms, &rev);
        if (prc == SOCKET_ERROR) {
            int err = WSAGetLastError();
            if (err == WSAEINTR && ba_os_signal_received() == 0) continue;
            ba_os_set_errno(wsa_err_to_errno(err));
            return -1;
        }
        if (prc == 0) {
            ba_os_set_errno(ETIMEDOUT);
            return -1;
        }
        if ((rev & POLLNVAL) != 0) {
            ba_os_set_errno(EBADF);
            return -1;
        }
        int64_t r = win_recv_once_nb(s, 1, buf + got, (size_t)(n - got));
        if (r > 0) {
            got += (uint64_t)r;
            if (timeout_ms > 0) {
                uint64_t now = os_now_ms();
                deadline_ms = ((uint64_t)timeout_ms > UINT64_MAX - now) ? UINT64_MAX : now + (uint64_t)timeout_ms;
            }
        } else if (r == 0) {
            return got == 0 ? 0 : -2;
        } else if (r == -2) {
            if (timeout_ms == 0) {
                ba_os_set_errno(EAGAIN);
                return -1;
            }
        } else {
            return -1;
        }
    }
    return (int64_t)n;
}

int64_t ba_os_write_all(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t timeout_ms) {
    int is_nb = 0;
    SOCKET s = win_fd_sock(fd, &is_nb);
    if (s == INVALID_SOCKET) return -1;
    if (buf_len == 0) return 0;
    if (!buf || buf_len > (size_t)INT64_MAX) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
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
        SHORT rev = 0;
        int prc = win_poll_one(s, POLLWRNORM, wait_ms, &rev);
        if (prc == SOCKET_ERROR) {
            int err = WSAGetLastError();
            if (err == WSAEINTR && ba_os_signal_received() == 0) continue;
            ba_os_set_errno(wsa_err_to_errno(err));
            return -1;
        }
        if (prc == 0) {
            ba_os_set_errno(ETIMEDOUT);
            return -1;
        }
        if ((rev & POLLNVAL) != 0) {
            ba_os_set_errno(EBADF);
            return -1;
        }
        if ((rev & POLLERR) != 0) {
            ba_os_set_errno(EPIPE);
            return -1;
        }
        int64_t w = win_send_once_nb(s, 1, buf + sent, buf_len - sent);
        if (w > 0) {
            sent += (size_t)w;
            if (timeout_ms > 0) {
                uint64_t now = os_now_ms();
                deadline_ms = ((uint64_t)timeout_ms > UINT64_MAX - now) ? UINT64_MAX : now + (uint64_t)timeout_ms;
            }
        } else if (w == -2) {
            if (timeout_ms == 0) {
                ba_os_set_errno(EAGAIN);
                return -1;
            }
        } else {
            return -1;
        }
    }
    return (int64_t)buf_len;
}

int32_t ba_os_peer_closed(int32_t fd) {
    int is_nb = 0;
    SOCKET s = win_fd_sock(fd, &is_nb);
    if (s == INVALID_SOCKET) {
        return 1;
    }
    SHORT rev = 0;
    int prc = win_poll_one(s, POLLRDNORM, 0, &rev);
    if (prc <= 0) {
        return 0;
    }
    if ((rev & (POLLNVAL | POLLERR | POLLHUP)) != 0 && (rev & POLLRDNORM) == 0) {
        return 1;
    }
    char byte = 0;
    int n = recv(s, &byte, 1, MSG_PEEK);
    if (n == 0) {
        return 1;
    }
    if (n == SOCKET_ERROR) {
        int err = WSAGetLastError();
        if (err == WSAECONNRESET || err == WSAECONNABORTED || err == WSAESHUTDOWN ||
            err == WSAENOTCONN || err == WSAENOTSOCK) {
            return 1;
        }
    }
    return 0;
}

int32_t ba_os_poll_read(int32_t fd, int32_t timeout_ms) {
    SOCKET s = win_fd_sock(fd, NULL);
    if (s == INVALID_SOCKET) return -1;
    SHORT rev = 0;
    int rc = win_poll_one(s, POLLRDNORM, (int)timeout_ms, &rev);
    if (rc == SOCKET_ERROR) {
        int err = WSAGetLastError();
        if (err == WSAEINTR) return 0;
        ba_os_set_errno(wsa_err_to_errno(err));
        return -1;
    }
    if (rc == 0) return 0;
    if ((rev & POLLNVAL) != 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    return (rev & (POLLRDNORM | POLLRDBAND | POLLHUP | POLLERR)) != 0 ? 1 : 0;
}

int32_t ba_os_poll_many(
    const int32_t *fds, size_t fds_len,
    const int16_t *events, size_t events_len,
    int16_t *revents, size_t revents_len,
    uint32_t nfds, int32_t timeout_ms
) {
    size_t count = (size_t)nfds;
    if (count > fds_len || count > events_len || count > revents_len) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (count == 0) {
        if (timeout_ms > 0) {
            uint64_t ms = (uint64_t)timeout_ms;
            while (ms > 0) {
                DWORD chunk = ms > (uint64_t)(INFINITE - 1u) ? (DWORD)(INFINITE - 1u) : (DWORD)ms;
                Sleep(chunk);
                ms -= (uint64_t)chunk;
            }
        }
        return 0;
    }
    if (!fds || !events || !revents) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    if (win_wsa_ensure() != 0) {
        return -1;
    }
    WSAPOLLFD stack_pfds[BA_OS_STACK_PFDS];
    WSAPOLLFD *pfds = stack_pfds;
    if (count > BA_OS_STACK_PFDS) {
        if (count > SIZE_MAX / sizeof(WSAPOLLFD)) {
            ba_os_set_errno(ENOMEM);
            return -1;
        }
        pfds = (WSAPOLLFD *)malloc(count * sizeof(WSAPOLLFD));
        if (!pfds) {
            ba_os_set_errno(ENOMEM);
            return -1;
        }
    }
    for (size_t i = 0; i < count; i++) {
        SHORT ev = 0;
        if ((events[i] & BA_OS_POLLIN_BIT) != 0) ev = (SHORT)(ev | POLLRDNORM);
        if ((events[i] & BA_OS_POLLOUT_BIT) != 0) ev = (SHORT)(ev | POLLWRNORM);
        pfds[i].fd = fds[i] >= 0 ? win_fd_sock(fds[i], NULL) : INVALID_SOCKET;
        pfds[i].events = ev;
        pfds[i].revents = 0;
        revents[i] = 0;
    }
    int rc = WSAPoll(pfds, (ULONG)count, (INT)timeout_ms);
    if (rc == SOCKET_ERROR) {
        int err = WSAGetLastError();
        if (pfds != stack_pfds) free(pfds);
        if (err == WSAEINTR && timeout_ms != 0) return 0;
        ba_os_set_errno(wsa_err_to_errno(err));
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        int16_t out = 0;
        if ((pfds[i].revents & (POLLRDNORM | POLLRDBAND)) != 0) out = (int16_t)(out | BA_OS_POLLIN_BIT);
        if ((pfds[i].revents & POLLWRNORM) != 0) out = (int16_t)(out | BA_OS_POLLOUT_BIT);
        if ((pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) out = (int16_t)(out | BA_OS_POLLERR_BIT);
        revents[i] = out;
    }
    if (pfds != stack_pfds) free(pfds);
    return (int32_t)rc;
}

/* Winsock AF_UNIX has no SCM_RIGHTS; BKU2 negotiates ALL_REMOTE_CAPS on Windows. */
int64_t ba_os_send_fd(int32_t sock_fd, const uint8_t *data, size_t data_len, int32_t send_fd) {
    if (send_fd >= 0) {
        ba_os_set_errno(ENOTSUP);
        return -1;
    }
    return ba_os_send_nb(sock_fd, data, data_len, 0);
}

int64_t ba_os_recv_fd(int32_t sock_fd, uint8_t *buf, size_t buf_len, int32_t *out_fd, size_t out_fd_len) {
    if (!buf || buf_len == 0 || !out_fd || out_fd_len < 1) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    out_fd[0] = -1;
    return ba_os_recv_nb(sock_fd, buf, buf_len);
}

static HANDLE win_shm_alloc_handle(uint64_t size) {
    if (size == 0) {
        return NULL;
    }
    DWORD hi = (DWORD)(size >> 32);
    DWORD lo = (DWORD)(size & 0xffffffffULL);
    HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, hi, lo, NULL);
    if (!h) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
    }
    return h;
}

int32_t ba_os_shm_create(uint64_t size) {
    HANDLE h = win_shm_alloc_handle(size);
    if (size > 0 && !h) return -1;
    int32_t fd = win_fd_alloc_shm(h, size, 0);
    if (fd < 0 && h) (void)CloseHandle(h);
    return fd;
}

int32_t ba_os_shm_create_pair(uint64_t size, int32_t *out2, size_t out2_len) {
    if (!out2 || out2_len < 2) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    HANDLE rw = win_shm_alloc_handle(size);
    if (size > 0 && !rw) return -1;
    HANDLE ro = NULL;
    if (rw) {
        HANDLE self = GetCurrentProcess();
        if (!DuplicateHandle(self, rw, self, &ro, FILE_MAP_READ, FALSE, 0)) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            (void)CloseHandle(rw);
            return -1;
        }
    }
    int32_t wfd = win_fd_alloc_shm(rw, size, 0);
    if (wfd < 0) {
        if (ro) (void)CloseHandle(ro);
        if (rw) (void)CloseHandle(rw);
        return -1;
    }
    int32_t rfd = win_fd_alloc_shm(ro, size, 1);
    if (rfd < 0) {
        ba_os_close(wfd);
        if (ro) (void)CloseHandle(ro);
        return -1;
    }
    out2[0] = wfd;
    out2[1] = rfd;
    return 0;
}

static int win_shm_copy(HANDLE h, uint64_t total, uint64_t off, void *buf, size_t len, int is_write) {
    if (len == 0) return 0;
    if (off > total || (uint64_t)len > total - off) {
        ba_os_set_errno(EIO);
        return -1;
    }
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint64_t gran = si.dwAllocationGranularity ? (uint64_t)si.dwAllocationGranularity : 65536ULL;
    uint64_t base = (off / gran) * gran;
    size_t delta = (size_t)(off - base);
    if (len > SIZE_MAX - delta) {
        ba_os_set_errno(EOVERFLOW);
        return -1;
    }
    DWORD access = is_write ? FILE_MAP_WRITE : FILE_MAP_READ;
    void *view = MapViewOfFile(h, access, (DWORD)(base >> 32), (DWORD)(base & 0xffffffffULL), delta + len);
    if (!view) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        return -1;
    }
    if (is_write) {
        memcpy((uint8_t *)view + delta, buf, len);
    } else {
        memcpy(buf, (const uint8_t *)view + delta, len);
    }
    (void)UnmapViewOfFile(view);
    return 0;
}

int32_t ba_os_shm_create_sealed(const uint8_t *data, size_t data_len) {
    if (data_len > 0 && !data) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    HANDLE rw = win_shm_alloc_handle((uint64_t)data_len);
    if (data_len > 0 && !rw) return -1;
    if (data_len > 0 && win_shm_copy(rw, (uint64_t)data_len, 0, (void *)(uintptr_t)data, data_len, 1) != 0) {
        (void)CloseHandle(rw);
        return -1;
    }
    HANDLE ro = NULL;
    if (rw) {
        HANDLE self = GetCurrentProcess();
        BOOL ok = DuplicateHandle(self, rw, self, &ro, FILE_MAP_READ, FALSE, 0);
        DWORD err = ok ? 0 : GetLastError();
        (void)CloseHandle(rw);
        if (!ok) {
            ba_os_set_errno(win_err_to_errno(err));
            return -1;
        }
    }
    int32_t fd = win_fd_alloc_shm(ro, (uint64_t)data_len, 1);
    if (fd < 0 && ro) (void)CloseHandle(ro);
    return fd;
}

int32_t ba_os_shm_write(int32_t fd, uint64_t off, const uint8_t *data, size_t data_len) {
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0 || e.kind != BA_FD_SHM) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (e.flags != 0) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (data_len == 0) return 0;
    if (!data) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    return (int32_t)win_shm_copy(e.handle, e.size, off, (void *)(uintptr_t)data, data_len, 1);
}

int32_t ba_os_shm_read(int32_t fd, uint64_t off, uint8_t *buf, size_t buf_len) {
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0 || e.kind != BA_FD_SHM) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    if (buf_len == 0) return 0;
    if (!buf) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    return (int32_t)win_shm_copy(e.handle, e.size, off, buf, buf_len, 0);
}

int64_t ba_os_shm_size(int32_t fd) {
    ba_fd_slot_t e;
    if (win_fd_get(fd, &e) != 0 || e.kind != BA_FD_SHM) {
        ba_os_set_errno(EBADF);
        return -1;
    }
    return e.size > (uint64_t)INT64_MAX ? -1 : (int64_t)e.size;
}

/* -------------------------------------------------------------------------
 * Inherited fds & dynamic library loading (LoadLibraryW + PIN)
 * ------------------------------------------------------------------------- */

void ba_os_close_inherited_fds(void) {
    /* Windows handles created by this runtime are non-inheritable by default. */
}

uint64_t ba_os_dlopen_nodelete(const uint8_t *path, size_t path_len) {
    wchar_t *w = win_utf8_to_wide(path, path_len, 0);
    if (!w) {
        return 0;
    }
    ba_os_tls_save_dlerr(NULL);
    HMODULE mod = LoadLibraryW(w);
    if (!mod) {
        win_save_last_dlerr("LoadLibraryW failed", GetLastError());
        free(w);
        return 0;
    }
    /* Pin the module for process lifetime (Windows equivalent of RTLD_NODELETE). */
    HMODULE pinned = NULL;
    (void)GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
        (LPCWSTR)(const void *)mod,
        &pinned
    );
    free(w);
    return (uint64_t)(uintptr_t)mod;
}

uint64_t ba_os_dlsym(uint64_t handle, const uint8_t *name, size_t name_len) {
    if (!handle) {
        ba_os_tls_save_dlerr("GetProcAddress: null handle");
        ba_os_set_errno(EINVAL);
        return 0;
    }
    char *copy = ba_os_dup_cstr(name, name_len, 0);
    if (!copy) {
        return 0;
    }
    ba_os_tls_save_dlerr(NULL);
    FARPROC sym = GetProcAddress((HMODULE)(uintptr_t)handle, copy);
    if (!sym) {
        win_save_last_dlerr("GetProcAddress failed", GetLastError());
    }
    free(copy);
    uintptr_t raw = 0;
    _Static_assert(sizeof(raw) == sizeof(sym), "FARPROC size mismatch");
    memcpy(&raw, &sym, sizeof(raw));
    return (uint64_t)raw;
}

int32_t ba_os_dlerror(void) {
    ba_tls_buf_t *t = ba_os_tls_get(0);
    if (t && t->dlerr && t->dlerr_len > 0) {
        return ba_os_tls_set((const uint8_t *)t->dlerr, t->dlerr_len, 0, 0, 0) == 0 ? 0 : -1;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Child process spawn (Job Object + WSADuplicateSocketW), waitpid_nb, kill
 * ------------------------------------------------------------------------- */

typedef struct ba_child_slot {
    DWORD pid;
    HANDLE proc;
    HANDLE job;
} ba_child_slot_t;

static SRWLOCK g_child_lock = SRWLOCK_INIT;
static ba_child_slot_t *g_children = NULL;
static size_t g_children_len = 0;
static size_t g_children_cap = 0;

static int win_child_add(DWORD pid, HANDLE proc, HANDLE job) {
    AcquireSRWLockExclusive(&g_child_lock);
    if (g_children_len == g_children_cap) {
        size_t next = g_children_cap == 0 ? 16 : g_children_cap * 2;
        if (next < g_children_cap || next > SIZE_MAX / sizeof(ba_child_slot_t)) {
            ReleaseSRWLockExclusive(&g_child_lock);
            return -1;
        }
        ba_child_slot_t *grown = (ba_child_slot_t *)realloc(g_children, next * sizeof(ba_child_slot_t));
        if (!grown) {
            ReleaseSRWLockExclusive(&g_child_lock);
            return -1;
        }
        g_children = grown;
        g_children_cap = next;
    }
    g_children[g_children_len].pid = pid;
    g_children[g_children_len].proc = proc;
    g_children[g_children_len].job = job;
    g_children_len++;
    ReleaseSRWLockExclusive(&g_child_lock);
    return 0;
}

static int win_wbuf_push(wchar_t **buf, size_t *len, size_t *cap, wchar_t ch) {
    if (*len + 1 >= *cap) {
        size_t next = *cap == 0 ? 256 : *cap * 2;
        wchar_t *grown = (wchar_t *)realloc(*buf, next * sizeof(wchar_t));
        if (!grown) {
            ba_os_set_errno(ENOMEM);
            return -1;
        }
        *buf = grown;
        *cap = next;
    }
    (*buf)[(*len)++] = ch;
    return 0;
}

static wchar_t *win_build_cmdline(char **argv, size_t argc) {
    wchar_t *buf = NULL;
    size_t len = 0, cap = 0;
    for (size_t i = 0; i < argc; i++) {
        if (i > 0 && win_wbuf_push(&buf, &len, &cap, L' ') != 0) goto fail;
        wchar_t *arg = win_cstr_to_wide(argv[i], 1);
        if (!arg) goto fail;
        int need_quote = arg[0] == L'\0';
        for (const wchar_t *p = arg; *p; p++) {
            if (*p == L' ' || *p == L'\t' || *p == L'\n' || *p == L'\v' || *p == L'"') {
                need_quote = 1;
                break;
            }
        }
        if (!need_quote) {
            for (const wchar_t *p = arg; *p; p++) {
                if (win_wbuf_push(&buf, &len, &cap, *p) != 0) { free(arg); goto fail; }
            }
        } else {
            if (win_wbuf_push(&buf, &len, &cap, L'"') != 0) { free(arg); goto fail; }
            size_t bs = 0;
            for (const wchar_t *p = arg; *p; p++) {
                if (*p == L'\\') {
                    bs++;
                } else if (*p == L'"') {
                    for (size_t k = 0; k < bs * 2 + 1; k++) {
                        if (win_wbuf_push(&buf, &len, &cap, L'\\') != 0) { free(arg); goto fail; }
                    }
                    bs = 0;
                    if (win_wbuf_push(&buf, &len, &cap, L'"') != 0) { free(arg); goto fail; }
                } else {
                    for (size_t k = 0; k < bs; k++) {
                        if (win_wbuf_push(&buf, &len, &cap, L'\\') != 0) { free(arg); goto fail; }
                    }
                    bs = 0;
                    if (win_wbuf_push(&buf, &len, &cap, *p) != 0) { free(arg); goto fail; }
                }
            }
            for (size_t k = 0; k < bs * 2; k++) {
                if (win_wbuf_push(&buf, &len, &cap, L'\\') != 0) { free(arg); goto fail; }
            }
            if (win_wbuf_push(&buf, &len, &cap, L'"') != 0) { free(arg); goto fail; }
        }
        free(arg);
    }
    if (win_wbuf_push(&buf, &len, &cap, L'\0') != 0) goto fail;
    return buf;
fail:
    free(buf);
    return NULL;
}

static int win_env_key_eq(const wchar_t *entry, const wchar_t *key) {
    size_t kl = wcslen(key);
    return _wcsnicmp(entry, key, kl) == 0 && entry[kl] == L'=';
}

static wchar_t *win_build_env_block(char **kv, size_t kv_count, char **unset, size_t unset_count) {
    if ((kv_count & 1u) != 0) {
        ba_os_set_errno(EINVAL);
        return NULL;
    }
    wchar_t **wunset = unset_count ? (wchar_t **)calloc(unset_count, sizeof(wchar_t *)) : NULL;
    wchar_t **wkv = kv_count ? (wchar_t **)calloc(kv_count, sizeof(wchar_t *)) : NULL;
    if ((unset_count && !wunset) || (kv_count && !wkv)) {
        free(wunset);
        free(wkv);
        ba_os_set_errno(ENOMEM);
        return NULL;
    }
    wchar_t *buf = NULL;
    size_t len = 0, cap = 0;
    LPWCH base = NULL;
    for (size_t i = 0; i < unset_count; i++) {
        if (unset[i][0] == '\0' || strchr(unset[i], '=') != NULL) {
            ba_os_set_errno(EINVAL);
            goto fail;
        }
        wunset[i] = win_cstr_to_wide(unset[i], 0);
        if (!wunset[i]) goto fail;
    }
    for (size_t i = 0; i < kv_count; i += 2) {
        if (kv[i][0] == '\0' || strchr(kv[i], '=') != NULL) {
            ba_os_set_errno(EINVAL);
            goto fail;
        }
        wkv[i] = win_cstr_to_wide(kv[i], 0);
        wkv[i + 1] = win_cstr_to_wide(kv[i + 1], 1);
        if (!wkv[i] || !wkv[i + 1]) goto fail;
    }
    base = GetEnvironmentStringsW();
    if (base) {
        for (const wchar_t *p = base; *p != L'\0'; p += wcslen(p) + 1) {
            int drop = 0;
            for (size_t u = 0; u < unset_count; u++) {
                if (win_env_key_eq(p, wunset[u])) { drop = 1; break; }
            }
            for (size_t k = 0; !drop && k < kv_count; k += 2) {
                if (win_env_key_eq(p, wkv[k])) { drop = 1; break; }
            }
            if (drop) continue;
            for (const wchar_t *c = p; *c; c++) {
                if (win_wbuf_push(&buf, &len, &cap, *c) != 0) goto fail;
            }
            if (win_wbuf_push(&buf, &len, &cap, L'\0') != 0) goto fail;
        }
        (void)FreeEnvironmentStringsW(base);
        base = NULL;
    }
    for (size_t k = 0; k < kv_count; k += 2) {
        for (const wchar_t *c = wkv[k]; *c; c++) {
            if (win_wbuf_push(&buf, &len, &cap, *c) != 0) goto fail;
        }
        if (win_wbuf_push(&buf, &len, &cap, L'=') != 0) goto fail;
        for (const wchar_t *c = wkv[k + 1]; *c; c++) {
            if (win_wbuf_push(&buf, &len, &cap, *c) != 0) goto fail;
        }
        if (win_wbuf_push(&buf, &len, &cap, L'\0') != 0) goto fail;
    }
    if (len == 0 && win_wbuf_push(&buf, &len, &cap, L'\0') != 0) goto fail;
    if (win_wbuf_push(&buf, &len, &cap, L'\0') != 0) goto fail;
    for (size_t i = 0; i < unset_count; i++) free(wunset[i]);
    for (size_t i = 0; i < kv_count; i++) free(wkv[i]);
    free(wunset);
    free(wkv);
    return buf;

fail:
    if (base) (void)FreeEnvironmentStringsW(base);
    for (size_t i = 0; i < unset_count; i++) free(wunset[i]);
    for (size_t i = 0; i < kv_count; i++) free(wkv[i]);
    free(wunset);
    free(wkv);
    free(buf);
    return NULL;
}

int64_t ba_os_spawn_worker(
    const uint8_t *exe, size_t exe_len,
    const uint8_t *argv_bsl, size_t argv_len,
    const uint8_t *env_bsl, size_t env_len,
    const uint8_t *unset_bsl, size_t unset_len,
    int32_t pass_fd, int32_t target_fd,
    const uint8_t *stderr_path, size_t stderr_len,
    int32_t stdout_null
) {
    SOCKET pass_sock = INVALID_SOCKET;
    if (pass_fd >= 0) {
        if (target_fd != 0) {
            ba_os_set_errno(ENOTSUP);
            return -1;
        }
        pass_sock = win_fd_sock(pass_fd, NULL);
        if (pass_sock == INVALID_SOCKET) {
            return -1;
        }
    }

    wchar_t *wexe = win_utf8_to_wide(exe, exe_len, 0);
    if (!wexe) return -1;

    size_t argc = 0, kv_n = 0, unset_n = 0;
    char **argv = ba_os_parse_bsl_cstrs(argv_bsl, argv_len, &argc);
    char **kv = ba_os_parse_bsl_cstrs(env_bsl, env_len, &kv_n);
    char **unset = ba_os_parse_bsl_cstrs(unset_bsl, unset_len, &unset_n);
    wchar_t *cmdline = NULL;
    wchar_t *envblk = NULL;
    HANDLE in_rd = NULL, in_wr = NULL, out_h = NULL, err_h = NULL, job = NULL;
    int close_out = 0, close_err = 0;
    LPPROC_THREAD_ATTRIBUTE_LIST attr_list = NULL;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi));

    if (!argv || !kv || !unset) goto fail;
    if (argc == 0) {
        free(argv);
        argv = (char **)calloc(2, sizeof(char *));
        if (!argv) { ba_os_set_errno(ENOMEM); goto fail; }
        argv[0] = ba_os_dup_cstr(exe, exe_len, 0);
        if (!argv[0]) goto fail;
        argc = 1;
    }
    cmdline = win_build_cmdline(argv, argc);
    envblk = win_build_env_block(kv, kv_n, unset, unset_n);
    if (!cmdline || !envblk) goto fail;

    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE inherit[3];
    DWORD inherit_n = 0;

    if (pass_sock != INVALID_SOCKET) {
        if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            goto fail;
        }
        (void)SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
        inherit[inherit_n++] = in_rd;
    } else {
        in_rd = CreateFileW(L"NUL", GENERIC_READ, BA_WIN_SHARE_ALL, &sa, OPEN_EXISTING, 0, NULL);
        if (in_rd == INVALID_HANDLE_VALUE) { in_rd = NULL; }
        else { inherit[inherit_n++] = in_rd; }
    }

    if (stdout_null) {
        out_h = CreateFileW(L"NUL", GENERIC_WRITE, BA_WIN_SHARE_ALL, &sa, OPEN_EXISTING, 0, NULL);
        if (out_h == INVALID_HANDLE_VALUE) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            out_h = NULL;
            goto fail;
        }
        close_out = 1;
        inherit[inherit_n++] = out_h;
    } else {
        out_h = GetStdHandle(STD_OUTPUT_HANDLE);
    }

    if (stderr_len > 0) {
        if (ba_os_mkdir_parent_0700(stderr_path, stderr_len) < 0) goto fail;
        wchar_t *werr = win_utf8_to_wide(stderr_path, stderr_len, 0);
        if (!werr) goto fail;
        err_h = CreateFileW(
            werr, FILE_APPEND_DATA, BA_WIN_SHARE_ALL, &sa,
            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL
        );
        free(werr);
        if (err_h == INVALID_HANDLE_VALUE) {
            ba_os_set_errno(win_err_to_errno(GetLastError()));
            err_h = NULL;
            goto fail;
        }
        close_err = 1;
        inherit[inherit_n++] = err_h;
    } else {
        err_h = GetStdHandle(STD_ERROR_HANDLE);
    }

    STARTUPINFOEXW si;
    memset(&si, 0, sizeof(si));
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = in_rd;
    si.StartupInfo.hStdOutput = out_h;
    si.StartupInfo.hStdError = err_h;

    DWORD create_flags = CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW;
    if (inherit_n > 0) {
        SIZE_T attr_sz = 0;
        (void)InitializeProcThreadAttributeList(NULL, 1, 0, &attr_sz);
        attr_list = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_sz);
        if (!attr_list ||
            !InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_sz) ||
            !UpdateProcThreadAttribute(
                attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                inherit, (SIZE_T)inherit_n * sizeof(HANDLE), NULL, NULL
            )) {
            ba_os_set_errno(ENOMEM);
            goto fail;
        }
        si.lpAttributeList = attr_list;
        create_flags |= EXTENDED_STARTUPINFO_PRESENT;
    }

    if (!CreateProcessW(
            wexe, cmdline, NULL, NULL, inherit_n > 0 ? TRUE : FALSE,
            create_flags, envblk, NULL, &si.StartupInfo, &pi
        )) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        goto fail;
    }
    (void)CloseHandle(pi.hThread);
    pi.hThread = NULL;

    /* Assign to a KILL_ON_JOB_CLOSE job before handing the worker its socket. */
    job = CreateJobObjectW(NULL, NULL);
    if (!job) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        goto fail_proc;
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION jli;
    memset(&jli, 0, sizeof(jli));
    jli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jli, (DWORD)sizeof(jli)) ||
        !AssignProcessToJobObject(job, pi.hProcess)) {
        ba_os_set_errno(win_err_to_errno(GetLastError()));
        goto fail_proc;
    }

    if (pass_sock != INVALID_SOCKET) {
        WSAPROTOCOL_INFOW info;
        memset(&info, 0, sizeof(info));
        if (WSADuplicateSocketW(pass_sock, pi.dwProcessId, &info) != 0) {
            ba_os_set_errno(wsa_err_to_errno(WSAGetLastError()));
            goto fail_proc;
        }
        const uint8_t *raw = (const uint8_t *)&info;
        size_t done = 0;
        while (done < sizeof(info)) {
            DWORD wrote = 0;
            if (!WriteFile(in_wr, raw + done, (DWORD)(sizeof(info) - done), &wrote, NULL) || wrote == 0) {
                ba_os_set_errno(win_err_to_errno(GetLastError()));
                goto fail_proc;
            }
            done += (size_t)wrote;
        }
    }

    if (win_child_add(pi.dwProcessId, pi.hProcess, job) != 0) {
        ba_os_set_errno(ENOMEM);
        goto fail_proc;
    }

    if (attr_list) { DeleteProcThreadAttributeList(attr_list); free(attr_list); }
    if (in_rd) (void)CloseHandle(in_rd);
    if (in_wr) (void)CloseHandle(in_wr);
    if (close_out && out_h) (void)CloseHandle(out_h);
    if (close_err && err_h) (void)CloseHandle(err_h);
    free(envblk);
    free(cmdline);
    ba_os_free_strv(unset, unset_n);
    ba_os_free_strv(kv, kv_n);
    ba_os_free_strv(argv, argc);
    free(wexe);
    return (int64_t)pi.dwProcessId;

fail_proc:
    (void)TerminateProcess(pi.hProcess, 1);
    (void)WaitForSingleObject(pi.hProcess, 5000);
    (void)CloseHandle(pi.hProcess);
    if (job) (void)CloseHandle(job);
fail:
    if (attr_list) { DeleteProcThreadAttributeList(attr_list); free(attr_list); }
    if (in_rd) (void)CloseHandle(in_rd);
    if (in_wr) (void)CloseHandle(in_wr);
    if (close_out && out_h) (void)CloseHandle(out_h);
    if (close_err && err_h) (void)CloseHandle(err_h);
    free(envblk);
    free(cmdline);
    ba_os_free_strv(unset, unset_n);
    ba_os_free_strv(kv, kv_n);
    ba_os_free_strv(argv, argc);
    free(wexe);
    return -1;
}

int32_t ba_os_waitpid_nb(int64_t pid, int32_t *out_status, size_t out_len) {
    if (pid <= 0 || !out_status || out_len < 2) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    out_status[0] = 0;
    out_status[1] = 0;

    AcquireSRWLockExclusive(&g_child_lock);
    size_t found = g_children_len;
    for (size_t i = 0; i < g_children_len; i++) {
        if (g_children[i].pid == (DWORD)pid) {
            found = i;
            break;
        }
    }
    if (found == g_children_len) {
        ReleaseSRWLockExclusive(&g_child_lock);
        ba_os_set_errno(ECHILD);
        return -1;
    }
    HANDLE proc = g_children[found].proc;
    DWORD wrc = WaitForSingleObject(proc, 0);
    if (wrc == WAIT_TIMEOUT) {
        ReleaseSRWLockExclusive(&g_child_lock);
        return 0;
    }
    if (wrc != WAIT_OBJECT_0) {
        DWORD err = GetLastError();
        ReleaseSRWLockExclusive(&g_child_lock);
        ba_os_set_errno(win_err_to_errno(err));
        return -1;
    }
    DWORD code = 0;
    (void)GetExitCodeProcess(proc, &code);
    HANDLE job = g_children[found].job;
    g_children[found] = g_children[g_children_len - 1];
    g_children_len--;
    ReleaseSRWLockExclusive(&g_child_lock);

    (void)CloseHandle(proc);
    if (job) (void)CloseHandle(job);
    out_status[0] = (int32_t)code;
    out_status[1] = 0;
    return 1;
}

int32_t ba_os_kill(int64_t pid, int32_t sig) {
    if (pid <= 0) {
        ba_os_set_errno(EINVAL);
        return -1;
    }
    HANDLE proc = NULL;
    int close_proc = 0;
    AcquireSRWLockShared(&g_child_lock);
    for (size_t i = 0; i < g_children_len; i++) {
        if (g_children[i].pid == (DWORD)pid) {
            proc = g_children[i].proc;
            break;
        }
    }
    ReleaseSRWLockShared(&g_child_lock);
    if (!proc) {
        DWORD access = sig == 0 ? PROCESS_QUERY_LIMITED_INFORMATION : PROCESS_TERMINATE;
        proc = OpenProcess(access, FALSE, (DWORD)pid);
        if (!proc) {
            ba_os_set_errno(ESRCH);
            return -1;
        }
        close_proc = 1;
    }
    int32_t rc = 0;
    if (sig == 0) {
        DWORD code = 0;
        if (!GetExitCodeProcess(proc, &code) || code != STILL_ACTIVE) {
            ba_os_set_errno(ESRCH);
            rc = -1;
        }
    } else if (!TerminateProcess(proc, 1)) {
        DWORD err = GetLastError();
        ba_os_set_errno(err == ERROR_ACCESS_DENIED ? EPERM : ESRCH);
        rc = -1;
    }
    if (close_proc) (void)CloseHandle(proc);
    return rc;
}

void ba_os_exit_now(int32_t code) {
    ExitProcess((UINT)code);
}

#endif /* _WIN32 */
