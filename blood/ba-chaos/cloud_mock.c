// SPDX-License-Identifier: MIT
// Loopback cloud mock, TCP throttle proxy, and port/LAN helpers for ba-chaos.
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
int32_t ba_chos_lan_ipv4(uint8_t *out, size_t len) { (void)out; (void)len; return -1; }
int32_t ba_chos_pick_udp_port(uint16_t *out_port) { (void)out_port; return -1; }
int32_t ba_chos_pick_tcp_port(uint16_t *out_port) { (void)out_port; return -1; }
int32_t ba_chos_symlink(const uint8_t *t, size_t tl, const uint8_t *l, size_t ll) { (void)t; (void)tl; (void)l; (void)ll; return -1; }
int64_t ba_chos_tcp_throttle_start(uint32_t ip, uint16_t port, uint64_t bps, uint16_t *out_port) { (void)ip; (void)port; (void)bps; (void)out_port; return -1; }
void ba_chos_tcp_throttle_stop(int64_t h) { (void)h; }
void ba_chos_tcp_throttle_set_pause(int64_t h, int32_t paused) { (void)h; (void)paused; }
void ba_chos_tcp_throttle_set_bps(int64_t h, uint64_t bps) { (void)h; (void)bps; }
uint64_t ba_chos_tcp_throttle_accepted(int64_t h) { (void)h; return 0u; }
int32_t ba_chos_cloud_mock_outage(int64_t h, int32_t mode, uint32_t code) { (void)h; (void)mode; (void)code; return -1; }
int64_t ba_chos_cloud_mock_start(const uint8_t *d, size_t dl, const uint8_t *dev, size_t devl, const uint8_t *cw, size_t cwl, const uint8_t *root, size_t rl, uint16_t *op) { (void)d; (void)dl; (void)dev; (void)devl; (void)cw; (void)cwl; (void)root; (void)rl; (void)op; return -1; }
void ba_chos_cloud_mock_stop(int64_t h) { (void)h; }
int32_t ba_chos_cloud_mock_fault(int64_t h, int32_t t, int32_t a, uint32_t c) { (void)h; (void)t; (void)a; (void)c; return -1; }
int32_t ba_chos_cloud_mock_stats(int64_t h, uint64_t *o, size_t l) { (void)h; (void)o; (void)l; return -1; }
#else
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <errno.h>
#include <time.h>
#include <strings.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/select.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <pthread.h>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif

static void cm_msleep(uint64_t ms) {
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000ull);
    nanosleep(&ts, NULL);
}

static int cm_slice_ptr(const uint8_t *src, size_t len, char **out) {
    char *s = (char *)malloc(len + 1u);
    if (!s) return -1;
    if (len > 0u && src) memcpy(s, src, len);
    s[len] = '\0';
    *out = s;
    return 0;
}

int32_t ba_chos_lan_ipv4(uint8_t *out, size_t len) {
    if (!out || len < 4u) return -1;
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in dst;
    memset(&dst, 0, sizeof(dst));
    dst.sin_family = AF_INET;
    dst.sin_port = htons(9);
    dst.sin_addr.s_addr = htonl(0x08080808u);
    if (connect(fd, (struct sockaddr *)&dst, sizeof(dst)) != 0) { close(fd); return -1; }
    struct sockaddr_in src;
    socklen_t sl = sizeof(src);
    memset(&src, 0, sizeof(src));
    if (getsockname(fd, (struct sockaddr *)&src, &sl) != 0) { close(fd); return -1; }
    close(fd);
    uint32_t ip = src.sin_addr.s_addr;
    uint8_t *b = (uint8_t *)&ip;
    if (b[0] == 127u) return -1;
    memcpy(out, b, 4u);
    return 0;
}

int32_t ba_chos_pick_udp_port(uint16_t *out_port) {
    if (!out_port) return -1;
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(0u);
    sa.sin_port = 0;
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) { close(fd); return -1; }
    socklen_t sl = sizeof(sa);
    if (getsockname(fd, (struct sockaddr *)&sa, &sl) != 0) { close(fd); return -1; }
    *out_port = ntohs(sa.sin_port);
    close(fd);
    return 0;
}

int32_t ba_chos_pick_tcp_port(uint16_t *out_port) {
    if (!out_port) return -1;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(0x7f000001u);
    sa.sin_port = 0;
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) { close(fd); return -1; }
    socklen_t sl = sizeof(sa);
    if (getsockname(fd, (struct sockaddr *)&sa, &sl) != 0) { close(fd); return -1; }
    *out_port = ntohs(sa.sin_port);
    close(fd);
    return 0;
}

int32_t ba_chos_symlink(const uint8_t *target, size_t target_len,
                        const uint8_t *link_path, size_t link_len) {
    char *t = NULL, *l = NULL;
    if (cm_slice_ptr(target, target_len, &t) != 0) return -1;
    if (cm_slice_ptr(link_path, link_len, &l) != 0) { free(t); return -1; }
    int rc = symlink(t, l);
    free(t); free(l);
    return rc == 0 ? 0 : -1;
}

static int cm_write_all(int fd, const char *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, buf + off, n - off);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

/* ---------------- TCP throttle proxy ---------------- */
typedef struct TProxy TProxy;
typedef struct TProxyConn {
    TProxy *owner;
    int cfd;
    int sfd;
    int active;
    int joinable;
    int worker;
    pthread_t th;
} TProxyConn;
struct TProxy {
    int lfd;
    uint16_t port;
    uint32_t ip_be;
    uint16_t target_port;
    uint64_t bps;
    int stop;
    int pause_workers;
    int conn_seq;
    pthread_t accept_th;
    TProxyConn conns[64];
    pthread_mutex_t mtx;
};

static void *cm_proxy_conn(void *arg) {
    TProxyConn *c = (TProxyConn *)arg;
    TProxy *t = c->owner;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(t->ip_be);
    sa.sin_port = htons(t->target_port);
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd >= 0) {
        (void)fcntl(sfd, F_SETFD, FD_CLOEXEC);
        if (c->worker) {
            int rcv = 4096;
            (void)setsockopt(sfd, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
        }
    }
    if (sfd < 0 || connect(sfd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        if (sfd >= 0) close(sfd);
        pthread_mutex_lock(&t->mtx);
        int cfd = c->cfd;
        c->cfd = -1;
        c->sfd = -1;
        pthread_mutex_unlock(&t->mtx);
        if (cfd >= 0) close(cfd);
        pthread_mutex_lock(&t->mtx);
        c->active = 0;
        pthread_mutex_unlock(&t->mtx);
        return NULL;
    }
    pthread_mutex_lock(&t->mtx);
    c->sfd = sfd;
    pthread_mutex_unlock(&t->mtx);
    char buf[8192];
    while (1) {
        pthread_mutex_lock(&t->mtx);
        int stop = t->stop;
        int worker = c->worker;
        int paused = (worker && t->pause_workers) ? 1 : 0;
        uint64_t bps = t->bps;
        pthread_mutex_unlock(&t->mtx);
        if (stop) break;
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(c->cfd, &rfds);
        if (!paused) FD_SET(sfd, &rfds);
        int maxfd = c->cfd > sfd ? c->cfd : sfd;
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = paused ? 20000 : 200000;
        int r = select(maxfd + 1, &rfds, NULL, NULL, &tv);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) continue;
        int src = -1, dst = -1;
        if (FD_ISSET(c->cfd, &rfds)) { src = c->cfd; dst = sfd; }
        else if (FD_ISSET(sfd, &rfds)) { src = sfd; dst = c->cfd; }
        if (src < 0) continue;
        size_t want = (worker && src == sfd && bps > 0u) ? 1024u : sizeof(buf);
        ssize_t n = read(src, buf, want);
        if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; }
        if (cm_write_all(dst, buf, (size_t)n) != 0) break;
        if (worker && src == sfd && bps > 0u) {
            uint64_t ms = ((uint64_t)n * 1000ull) / bps;
            if (ms == 0u) ms = 1u;
            if (ms < 2000u) cm_msleep(ms);
        }
    }
    pthread_mutex_lock(&t->mtx);
    int cfd = c->cfd;
    int csfd = c->sfd;
    c->sfd = -1;
    c->cfd = -1;
    pthread_mutex_unlock(&t->mtx);
    if (csfd >= 0) close(csfd);
    if (cfd >= 0) close(cfd);
    pthread_mutex_lock(&t->mtx);
    c->active = 0;
    pthread_mutex_unlock(&t->mtx);
    return NULL;
}

static void *cm_proxy_accept(void *arg) {
    TProxy *t = (TProxy *)arg;
    while (1) {
        pthread_mutex_lock(&t->mtx);
        int stop = t->stop;
        pthread_mutex_unlock(&t->mtx);
        if (stop) break;
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(t->lfd, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 200000;
        int r = select(t->lfd + 1, &rfds, NULL, NULL, &tv);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) continue;
        int cfd = accept(t->lfd, NULL, NULL);
        if (cfd >= 0) (void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
        if (cfd < 0) { if (errno == EINTR) continue; break; }
        int slot = -1;
        int need_join = 0;
        pthread_t old_th;
        memset(&old_th, 0, sizeof(old_th));
        pthread_mutex_lock(&t->mtx);
        for (int i = 0; i < 64; i++) if (!t->conns[i].active) { slot = i; break; }
        if (slot >= 0) {
            TProxyConn *c = &t->conns[slot];
            if (c->joinable) {
                need_join = 1;
                old_th = c->th;
                c->joinable = 0;
            }
            c->owner = t;
            c->cfd = cfd;
            c->sfd = -1;
            c->active = 1;
            c->worker = (t->conn_seq >= 1) ? 1 : 0;
            t->conn_seq++;
        }
        pthread_mutex_unlock(&t->mtx);
        if (slot < 0) { close(cfd); continue; }
        if (need_join) pthread_join(old_th, NULL);
        if (pthread_create(&t->conns[slot].th, NULL, cm_proxy_conn, &t->conns[slot]) != 0) {
            pthread_mutex_lock(&t->mtx);
            t->conns[slot].cfd = -1;
            t->conns[slot].sfd = -1;
            pthread_mutex_unlock(&t->mtx);
            close(cfd);
            pthread_mutex_lock(&t->mtx);
            t->conns[slot].active = 0;
            t->conns[slot].joinable = 0;
            pthread_mutex_unlock(&t->mtx);
        } else {
            pthread_mutex_lock(&t->mtx);
            t->conns[slot].joinable = 1;
            pthread_mutex_unlock(&t->mtx);
        }
    }
    return NULL;
}

int64_t ba_chos_tcp_throttle_start(uint32_t ip_be, uint16_t target_port, uint64_t bps, uint16_t *out_port) {
    if (!out_port) return -1;
    TProxy *t = (TProxy *)calloc(1, sizeof(TProxy));
    if (!t) return -1;
    pthread_mutex_init(&t->mtx, NULL);
    for (int i = 0; i < 64; i++) {
        t->conns[i].cfd = -1;
        t->conns[i].sfd = -1;
    }
    t->ip_be = ip_be;
    t->target_port = target_port;
    t->bps = bps;
    t->lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (t->lfd >= 0) (void)fcntl(t->lfd, F_SETFD, FD_CLOEXEC);
    if (t->lfd < 0) { pthread_mutex_destroy(&t->mtx); free(t); return -1; }
    int one = 1;
    (void)setsockopt(t->lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(t->ip_be);
    sa.sin_port = 0;
    if (bind(t->lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(t->lfd, 64) != 0) {
        close(t->lfd); pthread_mutex_destroy(&t->mtx); free(t); return -1;
    }
    socklen_t sl = sizeof(sa);
    memset(&sa, 0, sizeof(sa));
    if (getsockname(t->lfd, (struct sockaddr *)&sa, &sl) != 0) {
        close(t->lfd); pthread_mutex_destroy(&t->mtx); free(t); return -1;
    }
    t->port = ntohs(sa.sin_port);
    if (pthread_create(&t->accept_th, NULL, cm_proxy_accept, t) != 0) {
        close(t->lfd); pthread_mutex_destroy(&t->mtx); free(t); return -1;
    }
    *out_port = t->port;
    return (int64_t)(uintptr_t)t;
}

void ba_chos_tcp_throttle_stop(int64_t h) {
    if (h <= 0) return;
    TProxy *t = (TProxy *)(uintptr_t)h;
    pthread_mutex_lock(&t->mtx);
    t->stop = 1;
    pthread_mutex_unlock(&t->mtx);
    shutdown(t->lfd, SHUT_RDWR);
    pthread_join(t->accept_th, NULL);
    close(t->lfd);
    for (int i = 0; i < 64; i++) {
        pthread_mutex_lock(&t->mtx);
        int joinable = t->conns[i].joinable;
        pthread_t th = t->conns[i].th;
        t->conns[i].joinable = 0;
        if (t->conns[i].cfd >= 0) shutdown(t->conns[i].cfd, SHUT_RDWR);
        if (t->conns[i].sfd >= 0) shutdown(t->conns[i].sfd, SHUT_RDWR);
        pthread_mutex_unlock(&t->mtx);
        if (joinable) {
            pthread_join(th, NULL);
        }
    }
    pthread_mutex_destroy(&t->mtx);
    free(t);
}

void ba_chos_tcp_throttle_set_pause(int64_t h, int32_t paused) {
    if (h <= 0) return;
    TProxy *t = (TProxy *)(uintptr_t)h;
    pthread_mutex_lock(&t->mtx);
    t->pause_workers = paused ? 1 : 0;
    pthread_mutex_unlock(&t->mtx);
}

void ba_chos_tcp_throttle_set_bps(int64_t h, uint64_t bps) {
    if (h <= 0) return;
    TProxy *t = (TProxy *)(uintptr_t)h;
    pthread_mutex_lock(&t->mtx);
    t->bps = bps;
    pthread_mutex_unlock(&t->mtx);
}

uint64_t ba_chos_tcp_throttle_accepted(int64_t h) {
    if (h <= 0) return 0u;
    TProxy *t = (TProxy *)(uintptr_t)h;
    pthread_mutex_lock(&t->mtx);
    uint64_t n = t->conn_seq > 0 ? (uint64_t)t->conn_seq : 0u;
    pthread_mutex_unlock(&t->mtx);
    return n;
}

/* ---------------- Cloud provider loopback mock ---------------- */
#define CM_MAX_LEASES 64
#define CM_MAX_FAULTS 256
typedef struct CmFault { int target; int action; int code; } CmFault;
typedef struct CmLease {
    char id[32];
    char tag[160];
    char sku[80];
    pid_t pid;
    int stdin_fd;
    int deleted;
    int reaped;
} CmLease;
typedef struct CloudMock {
    int lfd;
    uint16_t port;
    char *daemon;
    char *device;
    char *cw;
    char *root;
    int stop;
    pthread_t th;
    pthread_mutex_t mtx;
    uint64_t requests;
    uint64_t creates;
    uint64_t deletes;
    uint64_t faults_injected;
    uint64_t list_calls;
    uint64_t status_calls;
    uint64_t quote_calls;
    int outage_mode;
    uint32_t outage_code;
    CmLease leases[CM_MAX_LEASES];
    int lease_count;
    CmFault faults[CM_MAX_FAULTS];
    int fhead;
    int ftail;
} CloudMock;

static char *cm_slice_str(const uint8_t *src, size_t len) {
    char *s = (char *)malloc(len + 1u);
    if (!s) return NULL;
    if (len > 0u && src) memcpy(s, src, len);
    s[len] = '\0';
    return s;
}

static int cm_mkdir_p(const char *path) {
    char tmp[1024];
    size_t n = strlen(path);
    if (n == 0u || n >= sizeof(tmp)) return -1;
    memcpy(tmp, path, n + 1u);
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int cm_write_file(const char *path, const char *data) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    int rc = cm_write_all(fd, data, strlen(data));
    close(fd);
    return rc;
}

static int cm_json_str(const char *body, size_t n, const char *key, char *out, size_t osz) {
    char needle[160];
    int nl = snprintf(needle, sizeof(needle), "\"%s\"", key);
    if (nl <= 0 || (size_t)nl >= sizeof(needle)) return -1;
    for (size_t i = 0; i + (size_t)nl <= n; i++) {
        if (memcmp(body + i, needle, (size_t)nl) != 0) continue;
        size_t j = i + (size_t)nl;
        while (j < n && (body[j] == ' ' || body[j] == '\t' || body[j] == '\n' || body[j] == '\r')) j++;
        if (j >= n || body[j] != ':') continue;
        j++;
        while (j < n && (body[j] == ' ' || body[j] == '\t' || body[j] == '\n' || body[j] == '\r')) j++;
        if (j >= n || body[j] != '"') continue;
        j++;
        size_t k = 0;
        while (j < n && body[j] != '"') {
            if (body[j] == '\\' && j + 1u < n) j++;
            if (k + 1u < osz) out[k++] = body[j];
            j++;
        }
        out[k] = '\0';
        return (j < n && body[j] == '"') ? 0 : -1;
    }
    return -1;
}

static void cm_reap_locked(CloudMock *m) {
    for (int i = 0; i < m->lease_count; i++) {
        CmLease *l = &m->leases[i];
        if (l->pid > 0 && !l->reaped) {
            int st = 0;
            pid_t r = waitpid(l->pid, &st, WNOHANG);
            if (r == l->pid || (r < 0 && errno == ECHILD)) {
                l->reaped = 1;
                if (l->stdin_fd >= 0) { close(l->stdin_fd); l->stdin_fd = -1; }
            }
        }
    }
}

static int cm_live_pids_locked(CloudMock *m) {
    cm_reap_locked(m);
    int n = 0;
    for (int i = 0; i < m->lease_count; i++) {
        if (m->leases[i].pid > 0 && !m->leases[i].reaped) n++;
    }
    return n;
}

static int cm_active_locked(CloudMock *m) {
    int n = 0;
    for (int i = 0; i < m->lease_count; i++) if (!m->leases[i].deleted) n++;
    return n;
}

static void cm_kill_pid(pid_t pid) {
    if (pid <= 0) return;
    kill(-pid, SIGKILL);
    kill(pid, SIGKILL);
}

static void cm_kill_lease_locked(CmLease *l) {
    if (l->stdin_fd >= 0) { close(l->stdin_fd); l->stdin_fd = -1; }
    if (l->pid > 0 && !l->reaped) {
        cm_kill_pid(l->pid);
        int st = 0;
        for (int tries = 0; tries < 200; tries++) {
            pid_t r = waitpid(l->pid, &st, WNOHANG);
            if (r == l->pid || (r < 0 && errno == ECHILD)) { l->reaped = 1; break; }
            cm_msleep(10u);
        }
    }
}

static int cm_spawn_worker_locked(CloudMock *m, int idx, const char *token) {
    CmLease *l = &m->leases[idx];
    char sb[768], p1[1024], p2[1024], p3[1024], p4[1024], p5[1024], p6[1024], p7[1024], p8[1024], p9[1024], p10[1024], p11[1024];
    snprintf(sb, sizeof(sb), "%s/%s", m->root, l->id);
    snprintf(p1, sizeof(p1), "%s/home", sb);
    snprintf(p2, sizeof(p2), "%s/config", sb);
    snprintf(p3, sizeof(p3), "%s/config/baku", sb);
    snprintf(p4, sizeof(p4), "%s/state", sb);
    snprintf(p5, sizeof(p5), "%s/rt", sb);
    snprintf(p6, sizeof(p6), "%s/cache", sb);
    snprintf(p7, sizeof(p7), "%s/tmp", sb);
    snprintf(p8, sizeof(p8), "%s/run", sb);
    snprintf(p9, sizeof(p9), "%s/assets", sb);
    snprintf(p10, sizeof(p10), "%s/farm-policy.json", p3);
    snprintf(p11, sizeof(p11), "%s/config.json", p3);
    if (cm_mkdir_p(sb) != 0 || cm_mkdir_p(p1) != 0 || cm_mkdir_p(p2) != 0 || cm_mkdir_p(p3) != 0 ||
        cm_mkdir_p(p4) != 0 || cm_mkdir_p(p5) != 0 || cm_mkdir_p(p6) != 0 || cm_mkdir_p(p7) != 0 ||
        cm_mkdir_p(p8) != 0 || cm_mkdir_p(p9) != 0) return -1;
    char pol[512], cfg[512];
    snprintf(pol, sizeof(pol), "{\"loopback\":true,\"relay\":false,\"mdns\":false,\"device\":\"%s\"}", m->device);
    if (cm_write_file(p10, pol) != 0) return -1;
    snprintf(cfg, sizeof(cfg), "{\"farm\":true,\"cycles_device\":\"%s\"}", m->device);
    if (cm_write_file(p11, cfg) != 0) return -1;
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    char logp[1024];
    snprintf(logp, sizeof(logp), "%s/worker.log", sb);
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); return -1; }
    if (pid == 0) {
        close(pfd[1]);
        (void)setpgid(0, 0);
        (void)dup2(pfd[0], STDIN_FILENO);
        close(pfd[0]);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) { (void)dup2(dn, STDOUT_FILENO); if (dn > 2) close(dn); }
        int lg = open(logp, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (lg >= 0) { (void)dup2(lg, STDERR_FILENO); if (lg > 2) close(lg); }
        (void)chdir(sb);
        unsetenv("BAKU_TOKEN");
        unsetenv("BAKU_JOIN_TOKEN");
        unsetenv("BAKU_FRAME_STORE");
        unsetenv("BAKU_SOCKET");
        setenv("HOME", p1, 1);
        setenv("USERPROFILE", p1, 1);
        setenv("XDG_CONFIG_HOME", p2, 1);
        setenv("XDG_STATE_HOME", p4, 1);
        setenv("XDG_CACHE_HOME", p6, 1);
        setenv("XDG_RUNTIME_DIR", p8, 1);
        setenv("BAKU_RUNTIME_DIR", p5, 1);
        setenv("BAKU_STATE_DIR", p4, 1);
        setenv("BAKU_CONFIG", p11, 1);
        setenv("BAKU_CONFIG_DIR", p3, 1);
        setenv("BAKU_FARM_ASSET_ROOT", p9, 1);
        setenv("TMPDIR", p7, 1);
        setenv("TMP", p7, 1);
        setenv("TEMP", p7, 1);
        const char *path = getenv("PATH");
        setenv("PATH", (path && *path) ? path : "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin", 1);
        setenv("LANG", "C", 1);
        setenv("LC_ALL", "C", 1);
        char mock_addr[64];
        snprintf(mock_addr, sizeof(mock_addr), "127.0.0.1:%u", (unsigned)m->port);
        setenv("BAKU_FARM_MOCK_HTTP", mock_addr, 1);
        setenv("BAKU_MOCK_API_KEY", "baku-mock-key", 1);
        if (m->cw && *m->cw) {
            setenv("BA_CYCLES_WORKER", m->cw, 1);
            setenv("BAKU_CYCLES_WORKER", m->cw, 1);
        }
        const char *pass[] = {"BAKU_EDIT_LIB_DIR", "BAKU_BLOOD_SDK", "BA_BLOOD_CYCLES", "BLOOD", "BA_BLOOD_BIN",
                              "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "OCIO", NULL};
        for (int i = 0; pass[i]; i++) {
            const char *v = getenv(pass[i]);
            if (v && *v) setenv(pass[i], v, 1);
        }
        char *argv[4];
        argv[0] = m->daemon;
        argv[1] = "--farm-worker";
        argv[2] = "--ephemeral";
        argv[3] = NULL;
        execv(m->daemon, argv);
        _exit(127);
    }
    close(pfd[0]);
    char line[4200];
    int n = snprintf(line, sizeof(line), "%s\n", token);
    if (n <= 0 || (size_t)n >= sizeof(line) || cm_write_all(pfd[1], line, (size_t)n) != 0) {
        close(pfd[1]);
        cm_kill_pid(pid);
        return -1;
    }
    (void)fcntl(pfd[1], F_SETFD, FD_CLOEXEC);
    l->stdin_fd = pfd[1];
    l->pid = pid;
    l->reaped = 0;
    return 0;
}

static int cm_pop_fault_locked(CloudMock *m, int target, CmFault *out) {
    if (m->fhead == m->ftail) return 0;
    int n = (m->ftail - m->fhead + CM_MAX_FAULTS) % CM_MAX_FAULTS;
    int found = -1;
    for (int i = 0; i < n; i++) {
        int idx = (m->fhead + i) % CM_MAX_FAULTS;
        if (m->faults[idx].target == target) { found = idx; break; }
    }
    if (found < 0) return 0;
    *out = m->faults[found];
    /* remove found by shifting subsequent entries left */
    for (int i = found; i != m->ftail; i = (i + 1) % CM_MAX_FAULTS) {
        int next = (i + 1) % CM_MAX_FAULTS;
        if (next == m->ftail) break;
        m->faults[i] = m->faults[next];
    }
    m->ftail = (m->ftail - 1 + CM_MAX_FAULTS) % CM_MAX_FAULTS;
    m->faults_injected++;
    return 1;
}

typedef struct CmResp {
    int drop;
    int status;
    char body[CM_MAX_LEASES * 512 + 64];
    size_t len;
} CmResp;

static int cm_append_str(char *dst, size_t cap, size_t *off, const char *src, size_t slen) {
    if (*off >= cap || slen >= cap - *off) return -1;
    if (slen > 0u) memcpy(dst + *off, src, slen);
    *off += slen;
    dst[*off] = '\0';
    return 0;
}

static void cm_resp(CmResp *r, int status, const char *body) {
    r->status = status;
    r->len = strlen(body);
    if (r->len >= sizeof(r->body)) r->len = sizeof(r->body) - 1u;
    memcpy(r->body, body, r->len);
    r->body[r->len] = '\0';
}

static void cm_resp_row(CmResp *r, CmLease *l) {
    char buf[1024];
    int n = snprintf(buf, sizeof(buf), "{\"id\":\"%s\",\"tag\":\"%s\",\"sku\":\"%s\",\"gpu\":\"%s\",\"status\":\"active\"}", l->id, l->tag, l->sku, l->sku);
    if (n < 0) n = 0;
    if ((size_t)n >= sizeof(buf)) n = (int)sizeof(buf) - 1;
    cm_resp(r, 200, buf);
}

static int cm_read_req(int fd, char *method, size_t msz, char *path, size_t psz, char *body, size_t bcap, size_t *blen) {
    if (msz < 16u || psz < 512u) return -1;
    char buf[65536];
    size_t used = 0, hdr_end = 0;
    while (used + 1u < sizeof(buf)) {
        ssize_t n = recv(fd, buf + used, sizeof(buf) - 1u - used, 0);
        if (n <= 0) return -1;
        used += (size_t)n;
        buf[used] = '\0';
        for (size_t i = 0; i + 3u < used; i++) {
            if (buf[i] == '\r' && buf[i+1] == '\n' && buf[i+2] == '\r' && buf[i+3] == '\n') { hdr_end = i + 4u; break; }
        }
        if (hdr_end != 0u) break;
    }
    if (hdr_end == 0u) return -1;
    char *line_end = strstr(buf, "\r\n");
    if (!line_end) return -1;
    char reqline[1024], ver[32];
    size_t rl = (size_t)(line_end - buf);
    if (rl >= sizeof(reqline)) return -1;
    memcpy(reqline, buf, rl);
    reqline[rl] = '\0';
    if (sscanf(reqline, "%15s %511s %31s", method, path, ver) != 3) return -1;
    size_t content_len = 0;
    char *p = line_end + 2;
    while (p < buf + hdr_end - 2u) {
        char *e = strstr(p, "\r\n");
        if (!e || e > buf + hdr_end) break;
        char hline[512];
        size_t hl = (size_t)(e - p);
        if (hl >= sizeof(hline)) hl = sizeof(hline) - 1u;
        memcpy(hline, p, hl);
        hline[hl] = '\0';
        if (strncasecmp(hline, "Content-Length:", 15) == 0) content_len = (size_t)strtoull(hline + 15, NULL, 10);
        p = e + 2;
    }
    if (content_len >= bcap) return -1;
    size_t have = used - hdr_end;
    if (have > content_len) have = content_len;
    if (have > 0u) memcpy(body, buf + hdr_end, have);
    while (have < content_len) {
        ssize_t n = recv(fd, body + have, content_len - have, 0);
        if (n <= 0) return -1;
        have += (size_t)n;
    }
    body[content_len] = '\0';
    *blen = content_len;
    return 0;
}

static void cm_handle(CloudMock *self, int fd) {
    char method[16], path[512], body[32768];
    size_t blen = 0;
    CmResp r;
    memset(&r, 0, sizeof(r));
    if (cm_read_req(fd, method, sizeof(method), path, sizeof(path), body, sizeof(body), &blen) != 0) return;
    pthread_mutex_lock(&self->mtx);
    self->requests++;
    int target = -1, is_quote = 0, is_create = 0, is_list = 0, is_status = 0, is_delete = 0;
    char lease_id[64] = "", sku[80] = "";
    if (strcmp(method, "GET") == 0 && strncmp(path, "/v1/rates/", 10) == 0) {
        target = 0; is_quote = 1; snprintf(sku, sizeof(sku), "%s", path + 10);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/leases") == 0) {
        target = 1; is_create = 1;
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/leases") == 0) {
        target = 2; is_list = 1;
    } else if (strcmp(method, "GET") == 0 && strncmp(path, "/v1/leases/", 11) == 0) {
        target = 3; is_status = 1; snprintf(lease_id, sizeof(lease_id), "%s", path + 11);
    } else if (strcmp(method, "DELETE") == 0 && strncmp(path, "/v1/leases/", 11) == 0) {
        target = 4; is_delete = 1; snprintf(lease_id, sizeof(lease_id), "%s", path + 11);
    } else {
        cm_resp(&r, 404, "{\"detail\":\"not found\"}");
    }
    int outage = self->outage_mode;
    uint32_t outage_code = self->outage_code;
    if (outage == 1) {
        char eb[128];
        snprintf(eb, sizeof(eb), "{\"detail\":\"provider outage %u\"}", outage_code);
        cm_resp(&r, (int)outage_code, eb);
        target = -1;
    } else if (outage >= 2) {
        r.drop = 1;
        target = -1;
    }
    if (target >= 0) {
        CmFault f;
        int faulted = cm_pop_fault_locked(self, target, &f);
        if (faulted && f.action == 1) {
            r.drop = 1;
        } else if (faulted && f.action != 3) {
            char eb[128];
            snprintf(eb, sizeof(eb), "{\"detail\":\"injected fault %d\"}", f.code);
            cm_resp(&r, f.code, eb);
        } else if (!r.drop && r.status == 0) {
            if (is_quote) {
                self->quote_calls++;
                char qb[256];
                int micro = (strcmp(sku, "render2") == 0) ? 1100000 : 1550000;
                int vram = (strcmp(sku, "render2") == 0) ? 48 : 96;
                snprintf(qb, sizeof(qb), "{\"sku\":\"%s\",\"vram_gb\":%d,\"hourly_micro_usd\":%d}", sku, vram, micro);
                cm_resp(&r, 200, qb);
            } else if (is_create) {
                char tag[160], token[4200], csku[80];
                int have_sku = cm_json_str(body, blen, "gpu", csku, sizeof(csku)) == 0;
                if (!have_sku) have_sku = cm_json_str(body, blen, "sku", csku, sizeof(csku)) == 0;
                if (cm_json_str(body, blen, "tag", tag, sizeof(tag)) != 0 ||
                    cm_json_str(body, blen, "BAKU_JOIN_TOKEN", token, sizeof(token)) != 0 ||
                    !have_sku ||
                    tag[0] == '\0' || token[0] == '\0' || csku[0] == '\0') {
                    cm_resp(&r, 400, "{\"detail\":\"invalid create body\"}");
                } else if (self->lease_count >= CM_MAX_LEASES) {
                    cm_resp(&r, 503, "{\"detail\":\"mock capacity exhausted\"}");
                } else {
                    CmLease *l = &self->leases[self->lease_count];
                    memset(l, 0, sizeof(*l));
                    l->stdin_fd = -1;
                    snprintf(l->id, sizeof(l->id), "lease-%d", self->lease_count + 1);
                    snprintf(l->tag, sizeof(l->tag), "%s", tag);
                    snprintf(l->sku, sizeof(l->sku), "%s", csku);
                    int idx = self->lease_count;
                    self->lease_count++;
                    if (cm_spawn_worker_locked(self, idx, token) != 0) {
                        l->deleted = 1;
                        cm_resp(&r, 500, "{\"detail\":\"mock worker spawn failed\"}");
                    } else {
                        self->creates++;
                        cm_resp_row(&r, l);
                    }
                }
            } else if (is_list) {
                self->list_calls++;
                size_t off = 0;
                int ok = (cm_append_str(r.body, sizeof(r.body), &off, "[", 1u) == 0);
                int first = 1;
                for (int i = 0; ok && i < self->lease_count; i++) {
                    CmLease *l = &self->leases[i];
                    if (l->deleted) continue;
                    char row[512];
                    int rn = snprintf(row, sizeof(row), "{\"id\":\"%s\",\"tag\":\"%s\",\"sku\":\"%s\",\"status\":\"active\"}", l->id, l->tag, l->sku);
                    if (rn < 0 || (size_t)rn >= sizeof(row)) { ok = 0; break; }
                    if (!first && cm_append_str(r.body, sizeof(r.body), &off, ",", 1u) != 0) { ok = 0; break; }
                    first = 0;
                    if (cm_append_str(r.body, sizeof(r.body), &off, row, (size_t)rn) != 0) { ok = 0; break; }
                }
                if (ok && cm_append_str(r.body, sizeof(r.body), &off, "]", 1u) == 0) {
                    r.status = 200;
                    r.len = off;
                } else {
                    cm_resp(&r, 500, "{\"detail\":\"mock lease list overflow\"}");
                }
            } else if (is_status) {
                self->status_calls++;
                CmLease *found = NULL;
                for (int i = 0; i < self->lease_count; i++) {
                    if (!self->leases[i].deleted && strcmp(self->leases[i].id, lease_id) == 0) { found = &self->leases[i]; break; }
                }
                if (!found) cm_resp(&r, 404, "null"); else cm_resp_row(&r, found);
            } else if (is_delete) {
                CmLease *found = NULL;
                for (int i = 0; i < self->lease_count; i++) {
                    if (strcmp(self->leases[i].id, lease_id) == 0) { found = &self->leases[i]; break; }
                }
                if (!found || found->deleted) {
                    cm_resp(&r, 404, "null");
                } else {
                    cm_kill_lease_locked(found);
                    found->deleted = 1;
                    self->deletes++;
                    r.status = 204; r.len = 0; r.body[0] = '\0';
                }
            }
        }
    }
    pthread_mutex_unlock(&self->mtx);
    if (r.drop) return;
    char hdr[512];
    if (r.status == 0) r.status = 200;
    const char *reason = "OK";
    if (r.status == 204) reason = "No Content";
    else if (r.status == 404) reason = "Not Found";
    else if (r.status == 400) reason = "Bad Request";
    else if (r.status == 503) reason = "Service Unavailable";
    else if (r.status >= 500) reason = "Internal Server Error";
    int hl = snprintf(hdr, sizeof(hdr), "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", r.status, reason, r.len);
    if (hl <= 0 || (size_t)hl >= sizeof(hdr)) return;
    (void)cm_write_all(fd, hdr, (size_t)hl);
    if (r.len > 0u) (void)cm_write_all(fd, r.body, r.len);
}

static int cm_open_listener(CloudMock *m) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(0x7f000001u);
    sa.sin_port = htons(m->port);
    if (bind(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(fd, 64) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void *cm_server_main(void *arg) {
    CloudMock *m = (CloudMock *)arg;
    while (1) {
        pthread_mutex_lock(&m->mtx);
        int stop = m->stop;
        int lfd = m->lfd;
        pthread_mutex_unlock(&m->mtx);
        if (stop) break;
        if (lfd < 0) { cm_msleep(20u); continue; }
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 50000;
        int r = select(lfd + 1, &rfds, NULL, NULL, &tv);
        if (r < 0) { if (errno == EINTR || errno == EBADF || errno == EINVAL) continue; break; }
        if (r == 0) continue;
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) { if (errno == EINTR || errno == EBADF || errno == EINVAL) continue; break; }
        (void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
        cm_handle(m, cfd);
        close(cfd);
    }
    return NULL;
}

int32_t ba_chos_cloud_mock_outage(int64_t h, int32_t mode, uint32_t code) {
    if (h <= 0) return -1;
    CloudMock *m = (CloudMock *)(uintptr_t)h;
    pthread_mutex_lock(&m->mtx);
    int old = m->outage_mode;
    m->outage_mode = (int)mode;
    m->outage_code = code;
    int rc = 0;
    if (mode == 3 && old != 3) {
        if (m->lfd >= 0) { shutdown(m->lfd, SHUT_RDWR); close(m->lfd); m->lfd = -1; }
    } else if (mode != 3 && old == 3) {
        for (int attempt = 0; attempt < 25; attempt++) {
            m->lfd = cm_open_listener(m);
            if (m->lfd >= 0) break;
            cm_msleep(20u);
        }
        if (m->lfd < 0) rc = -1;
    }
    pthread_mutex_unlock(&m->mtx);
    return rc;
}

int64_t ba_chos_cloud_mock_start(const uint8_t *daemon, size_t daemon_len,
                                 const uint8_t *device, size_t device_len,
                                 const uint8_t *cw, size_t cw_len,
                                 const uint8_t *root, size_t root_len,
                                 uint16_t *out_port) {
    if (!out_port || !daemon || daemon_len == 0u || !device || device_len == 0u || !root || root_len == 0u) return -1;
    CloudMock *m = (CloudMock *)calloc(1, sizeof(CloudMock));
    if (!m) return -1;
    pthread_mutex_init(&m->mtx, NULL);
    m->daemon = cm_slice_str(daemon, daemon_len);
    m->device = cm_slice_str(device, device_len);
    m->cw = cm_slice_str(cw ? cw : (const uint8_t *)"", cw ? cw_len : 0u);
    m->root = cm_slice_str(root, root_len);
    if (!m->daemon || !m->device || !m->cw || !m->root) goto fail0;
    if (cm_mkdir_p(m->root) != 0) goto fail0;
    m->lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (m->lfd < 0) goto fail0;
    (void)fcntl(m->lfd, F_SETFD, FD_CLOEXEC);
    int one = 1;
    (void)setsockopt(m->lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(0x7f000001u);
    sa.sin_port = 0;
    if (bind(m->lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(m->lfd, 64) != 0) { close(m->lfd); goto fail0; }
    socklen_t sl = sizeof(sa);
    if (getsockname(m->lfd, (struct sockaddr *)&sa, &sl) != 0) { close(m->lfd); goto fail0; }
    m->port = ntohs(sa.sin_port);
    if (pthread_create(&m->th, NULL, cm_server_main, m) != 0) { close(m->lfd); goto fail0; }
    *out_port = m->port;
    return (int64_t)(uintptr_t)m;
fail0:
    free(m->daemon); free(m->device); free(m->cw); free(m->root);
    pthread_mutex_destroy(&m->mtx); free(m);
    return -1;
}

void ba_chos_cloud_mock_stop(int64_t h) {
    if (h <= 0) return;
    CloudMock *m = (CloudMock *)(uintptr_t)h;
    pthread_mutex_lock(&m->mtx);
    m->stop = 1;
    pthread_mutex_unlock(&m->mtx);
    if (m->lfd >= 0) { shutdown(m->lfd, SHUT_RDWR); close(m->lfd); m->lfd = -1; }
    pthread_join(m->th, NULL);
    pthread_mutex_lock(&m->mtx);
    for (int i = 0; i < m->lease_count; i++) cm_kill_lease_locked(&m->leases[i]);
    pthread_mutex_unlock(&m->mtx);
    free(m->daemon); free(m->device); free(m->cw); free(m->root);
    pthread_mutex_destroy(&m->mtx);
    free(m);
}

int32_t ba_chos_cloud_mock_fault(int64_t h, int32_t target, int32_t action, uint32_t code) {
    if (h <= 0) return -1;
    CloudMock *m = (CloudMock *)(uintptr_t)h;
    pthread_mutex_lock(&m->mtx);
    int next = (m->ftail + 1) % CM_MAX_FAULTS;
    if (next == m->fhead) { pthread_mutex_unlock(&m->mtx); return -1; }
    m->faults[m->ftail].target = target;
    m->faults[m->ftail].action = action;
    m->faults[m->ftail].code = (int)code;
    m->ftail = next;
    pthread_mutex_unlock(&m->mtx);
    return 0;
}

int32_t ba_chos_cloud_mock_stats(int64_t h, uint64_t *out, size_t len) {
    if (h <= 0 || !out || len < 9u) return -1;
    CloudMock *m = (CloudMock *)(uintptr_t)h;
    pthread_mutex_lock(&m->mtx);
    cm_reap_locked(m);
    out[0] = m->requests;
    out[1] = m->creates;
    out[2] = m->deletes;
    out[3] = (uint64_t)cm_active_locked(m);
    out[4] = (uint64_t)cm_live_pids_locked(m);
    out[5] = m->faults_injected;
    out[6] = m->list_calls;
    out[7] = m->status_calls;
    out[8] = m->quote_calls;
    pthread_mutex_unlock(&m->mtx);
    return 0;
}
#endif
