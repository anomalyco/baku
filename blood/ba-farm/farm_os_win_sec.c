// SPDX-License-Identifier: MIT
// Windows socket-descriptor table (avoids CRT _open_osfhandle leaks),
// AF_UNIX same-user SID verification, and owner-only protected DACL helpers.
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mstcpip.h>
#include <windows.h>
#include <sddl.h>
#include <aclapi.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#ifndef SIO_AF_UNIX_GETPEERPID
#define SIO_AF_UNIX_GETPEERPID _WSAIOR(IOC_VENDOR, 256)
#endif

#define BA_WIN_SOCK_FD_BASE 0x40000000

static SRWLOCK g_socks_lock = SRWLOCK_INIT;
static SOCKET *g_socks = NULL;
static size_t g_socks_cap = 0u;

int32_t ba_farmos_win_sock_alloc(SOCKET s) {
    if (s == INVALID_SOCKET) return -1;
    AcquireSRWLockExclusive(&g_socks_lock);
    for (size_t i = 0u; i < g_socks_cap; i++) {
        if (g_socks[i] == INVALID_SOCKET) {
            if (i > (size_t)(INT32_MAX - BA_WIN_SOCK_FD_BASE)) {
                ReleaseSRWLockExclusive(&g_socks_lock);
                closesocket(s);
                return -1;
            }
            g_socks[i] = s;
            ReleaseSRWLockExclusive(&g_socks_lock);
            return (int32_t)(BA_WIN_SOCK_FD_BASE + (int32_t)i);
        }
    }
    size_t ncap = g_socks_cap == 0u ? 16u : g_socks_cap * 2u;
    if (ncap < g_socks_cap || ncap > SIZE_MAX / sizeof(SOCKET) ||
        g_socks_cap > (size_t)(INT32_MAX - BA_WIN_SOCK_FD_BASE)) {
        ReleaseSRWLockExclusive(&g_socks_lock);
        closesocket(s);
        return -1;
    }
    SOCKET *nb = (SOCKET *)realloc(g_socks, ncap * sizeof(SOCKET));
    if (!nb) {
        ReleaseSRWLockExclusive(&g_socks_lock);
        closesocket(s);
        return -1;
    }
    for (size_t i = g_socks_cap; i < ncap; i++) nb[i] = INVALID_SOCKET;
    size_t idx = g_socks_cap;
    nb[idx] = s;
    g_socks = nb;
    g_socks_cap = ncap;
    ReleaseSRWLockExclusive(&g_socks_lock);
    return (int32_t)(BA_WIN_SOCK_FD_BASE + (int32_t)idx);
}

SOCKET ba_farmos_win_sock_get(int32_t fd) {
    if (fd < BA_WIN_SOCK_FD_BASE) return INVALID_SOCKET;
    size_t idx = (size_t)(fd - BA_WIN_SOCK_FD_BASE);
    AcquireSRWLockShared(&g_socks_lock);
    SOCKET s = idx < g_socks_cap ? g_socks[idx] : INVALID_SOCKET;
    ReleaseSRWLockShared(&g_socks_lock);
    return s;
}

SOCKET ba_farmos_win_sock_take(int32_t fd) {
    if (fd < BA_WIN_SOCK_FD_BASE) return INVALID_SOCKET;
    size_t idx = (size_t)(fd - BA_WIN_SOCK_FD_BASE);
    AcquireSRWLockExclusive(&g_socks_lock);
    SOCKET s = INVALID_SOCKET;
    if (idx < g_socks_cap) {
        s = g_socks[idx];
        g_socks[idx] = INVALID_SOCKET;
    }
    ReleaseSRWLockExclusive(&g_socks_lock);
    return s;
}

static TOKEN_USER *win_proc_token_user(HANDLE proc) {
    HANDLE tok = NULL;
    if (!OpenProcessToken(proc, TOKEN_QUERY, &tok)) return NULL;
    DWORD need = 0u;
    (void)GetTokenInformation(tok, TokenUser, NULL, 0u, &need);
    if (need == 0u) { CloseHandle(tok); return NULL; }
    TOKEN_USER *tu = (TOKEN_USER *)malloc((size_t)need);
    if (!tu) { CloseHandle(tok); return NULL; }
    if (!GetTokenInformation(tok, TokenUser, tu, need, &need)) {
        free(tu);
        CloseHandle(tok);
        return NULL;
    }
    CloseHandle(tok);
    return tu;
}

int ba_farmos_win_peer_same_user(SOCKET s, uint32_t *out_pid) {
    if (s == INVALID_SOCKET || !out_pid) return 0;
    ULONG pid = 0u;
    DWORD bytes = 0u;
    if (WSAIoctl(s, SIO_AF_UNIX_GETPEERPID, NULL, 0u, &pid, (DWORD)sizeof(pid), &bytes, NULL, NULL) != 0) {
        return 0;
    }
    /* Windows afunix.sys sets pid and returns 0 while leaving lpcbBytesReturned == 0. */
    if (pid == 0u) return 0;
    HANDLE peer = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!peer) return 0;
    TOKEN_USER *self_u = win_proc_token_user(GetCurrentProcess());
    TOKEN_USER *peer_u = win_proc_token_user(peer);
    CloseHandle(peer);
    int ok = 0;
    if (self_u && peer_u && EqualSid(self_u->User.Sid, peer_u->User.Sid)) {
        *out_pid = (uint32_t)pid;
        ok = 1;
    }
    free(self_u);
    free(peer_u);
    return ok;
}

int ba_farmos_win_private_sa(int is_dir, SECURITY_ATTRIBUTES *sa, PSECURITY_DESCRIPTOR *out_sd) {
    if (!sa || !out_sd) return 0;
    *out_sd = NULL;
    TOKEN_USER *tu = win_proc_token_user(GetCurrentProcess());
    if (!tu) return 0;
    LPWSTR sid_s = NULL;
    BOOL ok = ConvertSidToStringSidW(tu->User.Sid, &sid_s);
    free(tu);
    if (!ok || !sid_s) return 0;
    const wchar_t *pre = is_dir ? L"D:P(A;OICI;GA;;;" : L"D:P(A;;GA;;;";
    const wchar_t *suf = is_dir ? L")(A;OICI;GA;;;SY)" : L")(A;;GA;;;SY)";
    size_t n = wcslen(pre) + wcslen(sid_s) + wcslen(suf) + 1u;
    wchar_t *sddl = (wchar_t *)malloc(n * sizeof(wchar_t));
    if (!sddl) { LocalFree(sid_s); return 0; }
    sddl[0] = 0;
    wcscat(sddl, pre);
    wcscat(sddl, sid_s);
    wcscat(sddl, suf);
    LocalFree(sid_s);
    PSECURITY_DESCRIPTOR sd = NULL;
    ok = ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &sd, NULL);
    free(sddl);
    if (!ok || !sd) return 0;
    sa->nLength = (DWORD)sizeof(SECURITY_ATTRIBUTES);
    sa->lpSecurityDescriptor = sd;
    sa->bInheritHandle = FALSE;
    *out_sd = sd;
    return 1;
}

void ba_farmos_win_free_sd(PSECURITY_DESCRIPTOR sd) {
    if (sd) LocalFree(sd);
}

BOOL ba_farmos_win_mkdir_mode(const wchar_t *path, uint32_t mode, DWORD *out_err) {
    SECURITY_ATTRIBUTES sa;
    PSECURITY_DESCRIPTOR sd = NULL;
    SECURITY_ATTRIBUTES *sap = NULL;
    if ((mode & 077u) == 0u) {
        if (!ba_farmos_win_private_sa(1, &sa, &sd)) {
            if (out_err) *out_err = ERROR_ACCESS_DENIED;
            return FALSE;
        }
        sap = &sa;
    }
    BOOL ok = CreateDirectoryW(path, sap);
    DWORD e = ok ? 0u : GetLastError();
    ba_farmos_win_free_sd(sd);
    if (out_err) *out_err = e;
    return ok;
}

HANDLE ba_farmos_win_create_file(const wchar_t *path, DWORD access, DWORD disp, uint32_t flags, uint32_t mode, DWORD *out_err) {
    SECURITY_ATTRIBUTES sa;
    PSECURITY_DESCRIPTOR sd = NULL;
    SECURITY_ATTRIBUTES *sap = NULL;
    if ((flags & 4u) && (mode & 077u) == 0u) {
        if (!ba_farmos_win_private_sa(0, &sa, &sd)) {
            if (out_err) *out_err = ERROR_ACCESS_DENIED;
            return INVALID_HANDLE_VALUE;
        }
        sap = &sa;
    }
    HANDLE h = CreateFileW(path, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           sap, disp, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    DWORD e = h == INVALID_HANDLE_VALUE ? GetLastError() : 0u;
    ba_farmos_win_free_sd(sd);
    if (out_err) *out_err = e;
    return h;
}

static int win_sid_trusted(PSID sid, PSID self_sid) {
    if (!sid || !IsValidSid(sid)) return 0;
    if (self_sid && EqualSid(sid, self_sid)) return 1;
    if (IsWellKnownSid(sid, WinLocalSystemSid)) return 1;
    if (IsWellKnownSid(sid, WinBuiltinAdministratorsSid)) return 1;
    return 0;
}

void ba_farmos_win_stat_sec(HANDLE h, int is_dir, uint32_t *out_uid, uint32_t *out_mode) {
    *out_uid = 1u;
    *out_mode = is_dir ? 0777u : 0666u;
    TOKEN_USER *tu = win_proc_token_user(GetCurrentProcess());
    if (!tu) return;
    PSID owner = NULL;
    PACL dacl = NULL;
    PSECURITY_DESCRIPTOR sd = NULL;
    DWORD rc = GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                               &owner, NULL, &dacl, NULL, &sd);
    if (rc != ERROR_SUCCESS) {
        free(tu);
        return;
    }
    if (win_sid_trusted(owner, tu->User.Sid)) *out_uid = 0u;
    int priv_ok = 0;
    if (dacl != NULL) {
        priv_ok = 1;
        for (DWORD i = 0u; i < (DWORD)dacl->AceCount; i++) {
            LPVOID ace_p = NULL;
            if (!GetAce(dacl, i, &ace_p) || !ace_p) { priv_ok = 0; break; }
            ACE_HEADER *hdr = (ACE_HEADER *)ace_p;
            if (hdr->AceType == ACCESS_DENIED_ACE_TYPE ||
                hdr->AceType == ACCESS_DENIED_CALLBACK_ACE_TYPE ||
                hdr->AceType == ACCESS_DENIED_OBJECT_ACE_TYPE ||
                hdr->AceType == ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE) {
                continue;
            }
            if (hdr->AceType == ACCESS_ALLOWED_ACE_TYPE ||
                hdr->AceType == ACCESS_ALLOWED_CALLBACK_ACE_TYPE) {
                ACCESS_ALLOWED_ACE *aa = (ACCESS_ALLOWED_ACE *)ace_p;
                PSID sid = (PSID)&aa->SidStart;
                if ((hdr->AceFlags & INHERIT_ONLY_ACE) && IsWellKnownSid(sid, WinCreatorOwnerSid)) continue;
                if (!win_sid_trusted(sid, tu->User.Sid)) { priv_ok = 0; break; }
            } else {
                priv_ok = 0;
                break;
            }
        }
    }
    if (priv_ok) *out_mode = is_dir ? 0700u : 0600u;
    if (sd) LocalFree(sd);
    free(tu);
}

int ba_farmos_win_set_private_dacl(HANDLE h, DWORD *out_err) {
    BY_HANDLE_FILE_INFORMATION fi;
    if (!GetFileInformationByHandle(h, &fi)) { if (out_err) *out_err = GetLastError(); return 0; }
    int is_dir = (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? 1 : 0;
    SECURITY_ATTRIBUTES sa;
    PSECURITY_DESCRIPTOR sd = NULL;
    if (!ba_farmos_win_private_sa(is_dir, &sa, &sd)) { if (out_err) *out_err = ERROR_ACCESS_DENIED; return 0; }
    BOOL present = FALSE, defaulted = FALSE;
    PACL dacl = NULL;
    if (!GetSecurityDescriptorDacl(sd, &present, &dacl, &defaulted) || !present || !dacl) {
        ba_farmos_win_free_sd(sd);
        if (out_err) *out_err = ERROR_ACCESS_DENIED;
        return 0;
    }
    /* Try SetSecurityInfo on h first; if opened without WRITE_DAC, reopen by
     * final path with FILE_FLAG_OPEN_REPARSE_POINT and verify same file ID
     * (ReOpenFile refuses to add WRITE_DAC on Windows directory handles). */
    DWORD rc = SetSecurityInfo(h, SE_FILE_OBJECT,
                               DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                               NULL, NULL, dacl, NULL);
    if (rc == ERROR_ACCESS_DENIED) {
        DWORD need = GetFinalPathNameByHandleW(h, NULL, 0u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        if (need > 0u && (size_t)need + 2u <= SIZE_MAX / sizeof(wchar_t)) {
            wchar_t *fp = (wchar_t *)malloc(((size_t)need + 2u) * sizeof(wchar_t));
            if (fp) {
                DWORD got = GetFinalPathNameByHandleW(h, fp, need + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
                if (got > 0u && got <= need) {
                    HANDLE wh = CreateFileW(fp, WRITE_DAC | READ_CONTROL | FILE_READ_ATTRIBUTES,
                                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                            NULL, OPEN_EXISTING,
                                            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
                    if (wh != INVALID_HANDLE_VALUE) {
                        BY_HANDLE_FILE_INFORMATION fi2;
                        if (GetFileInformationByHandle(wh, &fi2) &&
                            !(fi2.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
                            fi2.dwVolumeSerialNumber == fi.dwVolumeSerialNumber &&
                            fi2.nFileIndexHigh == fi.nFileIndexHigh &&
                            fi2.nFileIndexLow == fi.nFileIndexLow) {
                            rc = SetSecurityInfo(wh, SE_FILE_OBJECT,
                                                 DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                                                 NULL, NULL, dacl, NULL);
                        } else {
                            rc = ERROR_ACCESS_DENIED;
                        }
                        CloseHandle(wh);
                    } else {
                        rc = GetLastError();
                    }
                }
                free(fp);
            }
        }
    }
    ba_farmos_win_free_sd(sd);
    if (out_err) *out_err = rc;
    return rc == ERROR_SUCCESS ? 1 : 0;
}
