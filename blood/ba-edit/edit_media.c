// Dynamic FFmpeg 8 ABI bridge for ba_edit's bundled edit codecs (libba_media).
// Strict C11, no FFmpeg headers: only opaque handles and byte slices cross
// the Blood boundary. All C symbols are prefixed ba_ed_av_*.

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <sys/stat.h>
#else
#if defined(__linux__)
#define _GNU_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ED_EOF (-541478725)
#define ED_AGAIN (-EAGAIN)
#define ED_FLTP 8
#define ED_AU 1024
#define ED_HZ 48000

#ifdef _WIN32
#define ED_TLS __declspec(thread)
#else
#define ED_TLS _Thread_local
#endif

// ---- FFmpeg 8 ABI prefix structures (64-bit) ----

typedef struct EdCodec {
    const char *name;
    const char *long_name;
    int32_t kind;
    int32_t id;
} EdCodec;

typedef struct EdLayout {
    int32_t order;
    int32_t channels;
    uint64_t mask;
    void *opaque;
} EdLayout;

typedef struct EdParams {
    int32_t kind;
    int32_t id;
    uint32_t tag;
    uint8_t *extra;
    int32_t extra_len;
    void *coded;
    int32_t side;
    int32_t format;
    int64_t bitrate;
    int32_t coded_bits;
    int32_t raw_bits;
    int32_t profile;
    int32_t level;
    int32_t w;
    int32_t h;
    int32_t sar[2];
    int32_t rate[2];
    int32_t order;
    int32_t range;
    int32_t primaries;
    int32_t transfer;
    int32_t space;
    int32_t chroma;
    int32_t delay;
    EdLayout layout;
    int32_t sample_rate;
    int32_t block;
    int32_t frame_size;
    int32_t priming;
} EdParams;

typedef struct EdPacket {
    void *buf;
    int64_t pts;
    int64_t dts;
    uint8_t *data;
    int32_t size;
    int32_t stream;
    int32_t flags;
    void *side;
    int32_t side_count;
    int64_t duration;
} EdPacket;

typedef struct EdFrame {
    uint8_t *data[8];
    int32_t stride[8];
    void *extended;
    int32_t w;
    int32_t h;
    int32_t samples;
    int32_t format;
    int32_t pict;
    int32_t aspect[2];
    int64_t pts;
    int64_t dts;
    int32_t time_base[2];
    int32_t quality;
    void *opaque;
    int32_t repeat;
    int32_t sample_rate;
    void *buf[8];
    void *extra;
    int32_t extra_count;
    void *side;
    int32_t side_count;
    int32_t flags;
    int32_t range;
    int32_t primaries;
    int32_t transfer;
    int32_t space;
    int32_t chroma;
    int64_t best_pts;
    void *metadata;
    int32_t decode_errors;
    void *hw;
    void *opaque_ref;
    size_t crop[4];
    void *private_data;
    EdLayout layout;
} EdFrame;

typedef struct EdStream {
    void *cls;
    int32_t index;
    int32_t id;
    EdParams *params;
    void *private_data;
    int32_t clock[2];
    int64_t start;
    int64_t duration;
    int64_t frames;
    int32_t disposition;
    int32_t discard;
    int32_t aspect[2];
    void *metadata;
    int32_t fps[2];
} EdStream;

typedef struct EdFormat {
    void *cls;
    void *iformat;
    void *oformat;
    void *private_data;
    void *io;
    int32_t flags;
    uint32_t count;
    EdStream **streams;
} EdFormat;

_Static_assert(offsetof(EdFrame, layout) == 384, "AVFrame layout offset");
_Static_assert(offsetof(EdFrame, pts) == 136, "AVFrame pts offset");
_Static_assert(offsetof(EdParams, priming) == 164, "AVCodecParameters priming offset");
_Static_assert(offsetof(EdParams, layout) == 128, "AVCodecParameters layout offset");
_Static_assert(offsetof(EdStream, fps) == 88, "AVStream fps offset");
_Static_assert(offsetof(EdFormat, streams) == 48, "AVFormatContext streams offset");
_Static_assert(offsetof(EdPacket, duration) == 64, "AVPacket duration offset");

typedef uint32_t (*ed_fn_version)(void);
typedef void (*ed_fn_log_set_level)(int32_t);
typedef int32_t (*ed_fn_strerror)(int32_t, char *, size_t);
typedef int32_t (*ed_fn_get_pix_fmt)(const char *);
typedef int32_t (*ed_fn_opt_set)(void *, const char *, const char *, int32_t);
typedef int32_t (*ed_fn_dict_set)(void **, const char *, const char *, int32_t);
typedef void (*ed_fn_dict_free)(void **);
typedef void *(*ed_fn_mallocz)(size_t);
typedef void (*ed_fn_channel_layout_default)(EdLayout *, int32_t);
typedef EdParams *(*ed_fn_parameters_alloc)(void);
typedef void (*ed_fn_parameters_free)(EdParams **);
typedef int32_t (*ed_fn_parameters_from_context)(EdParams *, void *);
typedef int32_t (*ed_fn_parameters_to_context)(void *, const EdParams *);
typedef void *(*ed_fn_alloc_context3)(const EdCodec *);
typedef void (*ed_fn_free_context)(void **);
typedef const EdCodec *(*ed_fn_find_encoder)(const char *);
typedef const EdCodec *(*ed_fn_find_decoder)(int32_t);
typedef int32_t (*ed_fn_open2)(void *, const EdCodec *, void **);
typedef int32_t (*ed_fn_send_frame)(void *, const EdFrame *);
typedef int32_t (*ed_fn_receive_frame)(void *, EdFrame *);
typedef int32_t (*ed_fn_send_packet)(void *, const EdPacket *);
typedef int32_t (*ed_fn_receive_packet)(void *, EdPacket *);
typedef EdFrame *(*ed_fn_frame_alloc)(void);
typedef void (*ed_fn_frame_free)(EdFrame **);
typedef int32_t (*ed_fn_frame_get_buffer)(EdFrame *, int32_t);
typedef int32_t (*ed_fn_frame_make_writable)(EdFrame *);
typedef void (*ed_fn_frame_unref)(EdFrame *);
typedef EdPacket *(*ed_fn_packet_alloc)(void);
typedef void (*ed_fn_packet_free)(EdPacket **);
typedef void (*ed_fn_packet_unref)(EdPacket *);
typedef int32_t (*ed_fn_new_packet)(EdPacket *, int32_t);
typedef int32_t (*ed_fn_alloc_output_context2)(EdFormat **, void *, const char *, const char *);
typedef EdStream *(*ed_fn_new_stream)(EdFormat *, const EdCodec *);
typedef int32_t (*ed_fn_write_header)(EdFormat *, void **);
typedef int32_t (*ed_fn_interleaved_write_frame)(EdFormat *, EdPacket *);
typedef int32_t (*ed_fn_write_trailer)(EdFormat *);
typedef void (*ed_fn_free_format)(EdFormat *);
typedef int32_t (*ed_fn_avio_open)(void **, const char *, int32_t);
typedef int32_t (*ed_fn_avio_closep)(void **);
typedef int32_t (*ed_fn_open_input)(EdFormat **, const char *, void *, void **);
typedef int32_t (*ed_fn_find_stream_info)(EdFormat *, void **);
typedef int32_t (*ed_fn_read_frame)(EdFormat *, EdPacket *);
typedef void (*ed_fn_close_input)(EdFormat **);

typedef struct EdAv {
    void *lib;
    char *path;
    char *identity;
    int32_t pq_fmt;
    int32_t yuv_fmt;
    int32_t jpeg_fmt;
    ed_fn_version avcodec_version;
    ed_fn_version avformat_version;
    ed_fn_version avutil_version;
    ed_fn_log_set_level av_log_set_level;
    ed_fn_strerror av_strerror;
    ed_fn_get_pix_fmt av_get_pix_fmt;
    ed_fn_opt_set av_opt_set;
    ed_fn_dict_set av_dict_set;
    ed_fn_dict_free av_dict_free;
    ed_fn_mallocz av_mallocz;
    ed_fn_channel_layout_default av_channel_layout_default;
    ed_fn_parameters_alloc avcodec_parameters_alloc;
    ed_fn_parameters_free avcodec_parameters_free;
    ed_fn_parameters_from_context avcodec_parameters_from_context;
    ed_fn_parameters_to_context avcodec_parameters_to_context;
    ed_fn_alloc_context3 avcodec_alloc_context3;
    ed_fn_free_context avcodec_free_context;
    ed_fn_find_encoder avcodec_find_encoder_by_name;
    ed_fn_find_decoder avcodec_find_decoder;
    ed_fn_open2 avcodec_open2;
    ed_fn_send_frame avcodec_send_frame;
    ed_fn_receive_frame avcodec_receive_frame;
    ed_fn_send_packet avcodec_send_packet;
    ed_fn_receive_packet avcodec_receive_packet;
    ed_fn_frame_alloc av_frame_alloc;
    ed_fn_frame_free av_frame_free;
    ed_fn_frame_get_buffer av_frame_get_buffer;
    ed_fn_frame_make_writable av_frame_make_writable;
    ed_fn_frame_unref av_frame_unref;
    ed_fn_packet_alloc av_packet_alloc;
    ed_fn_packet_free av_packet_free;
    ed_fn_packet_unref av_packet_unref;
    ed_fn_new_packet av_new_packet;
    ed_fn_alloc_output_context2 avformat_alloc_output_context2;
    ed_fn_new_stream avformat_new_stream;
    ed_fn_write_header avformat_write_header;
    ed_fn_interleaved_write_frame av_interleaved_write_frame;
    ed_fn_write_trailer av_write_trailer;
    ed_fn_free_format avformat_free_context;
    ed_fn_avio_open avio_open;
    ed_fn_avio_closep avio_closep;
    ed_fn_open_input avformat_open_input;
    ed_fn_find_stream_info avformat_find_stream_info;
    ed_fn_read_frame av_read_frame;
    ed_fn_close_input avformat_close_input;
} EdAv;

// ---- locks, TLS error buffer, byte buffers ----

#ifdef _WIN32
static SRWLOCK g_lock = SRWLOCK_INIT;
static void ed_lock(void) { AcquireSRWLockExclusive(&g_lock); }
static void ed_unlock(void) { ReleaseSRWLockExclusive(&g_lock); }
#else
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static void ed_lock(void) { (void)pthread_mutex_lock(&g_lock); }
static void ed_unlock(void) { (void)pthread_mutex_unlock(&g_lock); }
#endif

typedef struct EdTls {
    char *buf;
    size_t len;
    size_t cap;
} EdTls;

static ED_TLS EdTls g_err_tls;
static ED_TLS char g_err_fallback[256];
static ED_TLS size_t g_err_fallback_len;

#ifdef _WIN32
static INIT_ONCE g_err_once = INIT_ONCE_STATIC_INIT;
static DWORD g_err_fls = FLS_OUT_OF_INDEXES;
static int g_err_fls_ok = 0;

static VOID WINAPI ed_tls_destructor(PVOID value) {
    EdTls *t = (EdTls *)value;
    if (!t) return;
    free(t->buf);
    t->buf = NULL;
    t->len = 0u;
    t->cap = 0u;
}

static BOOL CALLBACK ed_tls_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    DWORD idx = FlsAlloc(ed_tls_destructor);
    if (idx != FLS_OUT_OF_INDEXES) {
        g_err_fls = idx;
        g_err_fls_ok = 1;
    }
    return TRUE;
}

static EdTls *ed_err_tls_get(void) {
    if (!InitOnceExecuteOnce(&g_err_once, ed_tls_init, NULL, NULL)) {
        g_err_fls_ok = 0;
    }
    if (g_err_fls_ok) {
        if (FlsGetValue(g_err_fls) == (PVOID)&g_err_tls) return &g_err_tls;
        if (FlsSetValue(g_err_fls, (PVOID)&g_err_tls) != 0) return &g_err_tls;
    }
    return NULL;
}
#else
static pthread_once_t g_err_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_err_key;
static int g_err_key_ok = 0;

static void ed_tls_destructor(void *value) {
    EdTls *t = (EdTls *)value;
    if (!t) return;
    free(t->buf);
    t->buf = NULL;
    t->len = 0u;
    t->cap = 0u;
}

static void ed_tls_init(void) {
    if (pthread_key_create(&g_err_key, ed_tls_destructor) == 0) {
        g_err_key_ok = 1;
    }
}

static EdTls *ed_err_tls_get(void) {
    if (pthread_once(&g_err_once, ed_tls_init) != 0) {
        g_err_key_ok = 0;
    }
    if (g_err_key_ok) {
        if (pthread_getspecific(g_err_key) == &g_err_tls) return &g_err_tls;
        if (pthread_setspecific(g_err_key, &g_err_tls) == 0) return &g_err_tls;
    }
    return NULL;
}
#endif

static int ed_reserve_bytes(char **ptr, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t nc = *cap ? *cap : 128u;
    while (nc < need) {
        if (nc > SIZE_MAX / 2u) {
            nc = need;
            break;
        }
        nc *= 2u;
    }
    char *nb = (char *)realloc(*ptr, nc);
    if (!nb) return -1;
    *ptr = nb;
    *cap = nc;
    return 0;
}

static int ed_buf_reserve(uint8_t **ptr, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t nc = *cap ? *cap : 256u;
    while (nc < need) {
        if (nc > SIZE_MAX / 2u) {
            nc = need;
            break;
        }
        nc *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(*ptr, nc);
    if (!nb) return -1;
    *ptr = nb;
    *cap = nc;
    return 0;
}

static int ed_buf_append(uint8_t **ptr, size_t *len, size_t *cap, const void *src, size_t n) {
    if (n == 0) return 0;
    if (*len > SIZE_MAX - n) return -1;
    size_t need = *len + n;
    if (ed_buf_reserve(ptr, cap, need) != 0) return -1;
    memcpy(*ptr + *len, src, n);
    *len = need;
    return 0;
}

static int ed_buf_set(uint8_t **ptr, size_t *len, size_t *cap, const void *src, size_t n) {
    *len = 0;
    return ed_buf_append(ptr, len, cap, src, n);
}

static void ed_err_fmt(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    EdTls *t = ed_err_tls_get();
    if (need < 0) {
        va_end(ap2);
        if (t) t->len = 0;
        else g_err_fallback_len = 0;
        return;
    }
    size_t n = (size_t)need;
    if (!t) {
        size_t cap = sizeof(g_err_fallback);
        int w = vsnprintf(g_err_fallback, cap, fmt, ap2);
        va_end(ap2);
        if (w < 0) {
            g_err_fallback[0] = 0;
            g_err_fallback_len = 0;
            return;
        }
        size_t len = (size_t)w;
        if (len >= cap) len = cap - 1u;
        g_err_fallback_len = len;
        return;
    }
    if (n == SIZE_MAX || ed_reserve_bytes(&t->buf, &t->cap, n + 1u) != 0) {
        va_end(ap2);
        t->len = 0;
        return;
    }
    vsnprintf(t->buf, n + 1u, fmt, ap2);
    va_end(ap2);
    t->len = n;
}

static int ed_check(EdAv *av, int32_t rc) {
    if (rc >= 0) return 0;
    char buf[256];
    memset(buf, 0, sizeof(buf));
    av->av_strerror(rc, buf, sizeof(buf));
    buf[sizeof(buf) - 1] = 0;
    ed_err_fmt("libav: %s (%d)", buf, (int)rc);
    return -1;
}

static char *ed_strdup_n(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1u);
    if (!p) return NULL;
    if (n > 0) memcpy(p, s, n);
    p[n] = 0;
    return p;
}

static char *ed_strdup(const char *s) {
    return ed_strdup_n(s, strlen(s));
}

static uint32_t ed_tag4(const char *s) {
    return (uint32_t)(uint8_t)s[0]
        | ((uint32_t)(uint8_t)s[1] << 8)
        | ((uint32_t)(uint8_t)s[2] << 16)
        | ((uint32_t)(uint8_t)s[3] << 24);
}

static int ed_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return -1;
    *out = a * b;
    return 0;
}

// ---- SHA-256 for the loaded library identity ----

typedef struct EdSha256 {
    uint32_t h[8];
    uint64_t total;
    uint8_t block[64];
    size_t fill;
} EdSha256;

static uint32_t ed_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void ed_sha256_compress(EdSha256 *c, const uint8_t *p) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    size_t i;
    for (i = 0; i < 16u; i++) {
        w[i] = ((uint32_t)p[i * 4u] << 24)
            | ((uint32_t)p[i * 4u + 1u] << 16)
            | ((uint32_t)p[i * 4u + 2u] << 8)
            | (uint32_t)p[i * 4u + 3u];
    }
    for (i = 16u; i < 64u; i++) {
        uint32_t s0 = ed_rotr32(w[i - 15u], 7u) ^ ed_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = ed_rotr32(w[i - 2u], 17u) ^ ed_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3];
    uint32_t e = c->h[4], f = c->h[5], g = c->h[6], h = c->h[7];
    for (i = 0; i < 64u; i++) {
        uint32_t s1 = ed_rotr32(e, 6u) ^ ed_rotr32(e, 11u) ^ ed_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = ed_rotr32(a, 2u) ^ ed_rotr32(a, 13u) ^ ed_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = cc;
        cc = b;
        b = a;
        a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
    c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}

static void ed_sha256_init(EdSha256 *c) {
    c->h[0] = 0x6a09e667u; c->h[1] = 0xbb67ae85u;
    c->h[2] = 0x3c6ef372u; c->h[3] = 0xa54ff53au;
    c->h[4] = 0x510e527fu; c->h[5] = 0x9b05688cu;
    c->h[6] = 0x1f83d9abu; c->h[7] = 0x5be0cd19u;
    c->total = 0;
    c->fill = 0;
}

static void ed_sha256_update(EdSha256 *c, const uint8_t *p, size_t n) {
    c->total += (uint64_t)n;
    while (n > 0) {
        size_t take = 64u - c->fill;
        if (take > n) take = n;
        memcpy(c->block + c->fill, p, take);
        c->fill += take;
        p += take;
        n -= take;
        if (c->fill == 64u) {
            ed_sha256_compress(c, c->block);
            c->fill = 0;
        }
    }
}

static void ed_sha256_final(EdSha256 *c, uint8_t out[32]) {
    uint64_t bits = c->total * 8u;
    uint8_t pad[72];
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    size_t padlen = c->fill < 56u ? (56u - c->fill) : (120u - c->fill);
    ed_sha256_update(c, pad, padlen);
    uint8_t lenb[8];
    for (int i = 0; i < 8; i++) lenb[7 - i] = (uint8_t)(bits >> (i * 8));
    ed_sha256_update(c, lenb, 8u);
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (uint8_t)(c->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)c->h[i];
    }
}

// ---- cross-platform path and environment helpers ----

#ifdef _WIN32
static wchar_t *ed_utf8_to_wide(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, n) <= 0) {
        free(w);
        return NULL;
    }
    return w;
}

static char *ed_wide_to_utf8(const wchar_t *w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (n <= 0) return NULL;
    char *s = (char *)malloc((size_t)n);
    if (!s) return NULL;
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL) <= 0) {
        free(s);
        return NULL;
    }
    return s;
}
#endif

static int ed_is_sep(char c) {
#ifdef _WIN32
    return c == '\\' || c == '/';
#else
    return c == '/';
#endif
}

static int ed_path_is_abs(const char *p) {
    if (!p) return 0;
    size_t n = strlen(p);
#ifdef _WIN32
    if (n >= 3u && ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z'))
        && p[1] == ':' && ed_is_sep(p[2])) {
        return 1;
    }
    if (n >= 4u && p[0] == '\\' && p[1] == '\\' && p[2] == '?' && p[3] == '\\') {
        return 1;
    }
    if (n >= 3u && ed_is_sep(p[0]) && ed_is_sep(p[1]) && p[2] != 0 && !ed_is_sep(p[2])) {
        return 1;
    }
    return 0;
#else
    return n > 0 && p[0] == '/';
#endif
}

static char *ed_path_join(const char *base, const char *child) {
    if (ed_path_is_abs(child)) return ed_strdup(child);
    size_t bl = strlen(base);
    size_t cl = strlen(child);
    int sep = (bl > 0u && !ed_is_sep(base[bl - 1u])) ? 1 : 0;
    if (bl > SIZE_MAX - cl - 4u) return NULL;
    char *r = (char *)malloc(bl + cl + (size_t)sep + 1u);
    if (!r) return NULL;
    memcpy(r, base, bl);
    size_t at = bl;
#ifdef _WIN32
    if (sep) r[at++] = '\\';
#else
    if (sep) r[at++] = '/';
#endif
    memcpy(r + at, child, cl);
    r[at + cl] = 0;
    return r;
}

static char *ed_path_parent(const char *p) {
    size_t n = strlen(p);
    while (n > 1u && ed_is_sep(p[n - 1u])) n--;
    if (n == 0u) return NULL;
    size_t i = n;
    while (i > 0u && !ed_is_sep(p[i - 1u])) i--;
    if (i == 0u) return NULL;
    size_t end = i - 1u;
    if (end == 0u) return ed_strdup_n(p, 1u);
#ifdef _WIN32
    if (end == 2u && ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) && p[1] == ':') {
        return ed_strdup_n(p, 3u);
    }
#endif
    return ed_strdup_n(p, end);
}

static int ed_path_is_file(const char *path) {
#ifdef _WIN32
    wchar_t *w = ed_utf8_to_wide(path);
    if (!w) return 0;
    DWORD attr = GetFileAttributesW(w);
    free(w);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static char *ed_getenv_utf8(const char *name) {
#ifdef _WIN32
    wchar_t wname[128];
    int wn = MultiByteToWideChar(CP_UTF8, 0, name, -1, wname, 128);
    if (wn <= 0) return NULL;
    DWORD need = GetEnvironmentVariableW(wname, NULL, 0);
    if (need == 0) return NULL;
    wchar_t *val = (wchar_t *)malloc((size_t)need * sizeof(wchar_t));
    if (!val) return NULL;
    DWORD got = GetEnvironmentVariableW(wname, val, need);
    if (got == 0 || got >= need) {
        free(val);
        return NULL;
    }
    char *r = ed_wide_to_utf8(val);
    free(val);
    return r;
#else
    const char *v = getenv(name);
    if (!v) return NULL;
    return ed_strdup(v);
#endif
}

static char *ed_current_exe(void) {
#ifdef _WIN32
    size_t cap = 512u;
    wchar_t *buf = (wchar_t *)malloc(cap * sizeof(wchar_t));
    if (!buf) return NULL;
    for (;;) {
        DWORD n = GetModuleFileNameW(NULL, buf, (DWORD)cap);
        if (n == 0) {
            free(buf);
            return NULL;
        }
        if ((size_t)n < cap - 1u) {
            DWORD full = GetFullPathNameW(buf, 0, NULL, NULL);
            if (full == 0) {
                free(buf);
                return NULL;
            }
            wchar_t *fb = (wchar_t *)malloc((size_t)full * sizeof(wchar_t));
            if (!fb) {
                free(buf);
                return NULL;
            }
            DWORD got = GetFullPathNameW(buf, full, fb, NULL);
            free(buf);
            if (got == 0 || got >= full) {
                free(fb);
                return NULL;
            }
            char *r = ed_wide_to_utf8(fb);
            free(fb);
            return r;
        }
        if (cap > SIZE_MAX / 4u) {
            free(buf);
            return NULL;
        }
        cap *= 2u;
        wchar_t *nb = (wchar_t *)realloc(buf, cap * sizeof(wchar_t));
        if (!nb) {
            free(buf);
            return NULL;
        }
        buf = nb;
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    (void)_NSGetExecutablePath(NULL, &sz);
    if (sz == 0) return NULL;
    char *raw = (char *)malloc((size_t)sz + 1u);
    if (!raw) return NULL;
    if (_NSGetExecutablePath(raw, &sz) != 0) {
        free(raw);
        return NULL;
    }
    char *real = realpath(raw, NULL);
    free(raw);
    return real;
#else
    size_t cap = 256u;
    char *raw = (char *)malloc(cap);
    if (!raw) return NULL;
    for (;;) {
        ssize_t n = readlink("/proc/self/exe", raw, cap - 1u);
        if (n < 0) {
            free(raw);
            return NULL;
        }
        if ((size_t)n < cap - 1u) {
            raw[n] = 0;
            break;
        }
        if (cap > SIZE_MAX / 2u) {
            free(raw);
            return NULL;
        }
        cap *= 2u;
        char *nb = (char *)realloc(raw, cap);
        if (!nb) {
            free(raw);
            return NULL;
        }
        raw = nb;
    }
    char *real = realpath(raw, NULL);
    free(raw);
    return real;
#endif
}

static int ed_sha256_file(const char *path, char out_hex[65]) {
#ifdef _WIN32
    wchar_t *w = ed_utf8_to_wide(path);
    if (!w) return -1;
    FILE *fp = NULL;
    if (_wfopen_s(&fp, w, L"rb") != 0) fp = NULL;
    free(w);
#else
    FILE *fp = fopen(path, "rb");
#endif
    if (!fp) return -1;
    EdSha256 c;
    ed_sha256_init(&c);
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1u, sizeof(buf), fp)) > 0u) {
        ed_sha256_update(&c, buf, n);
    }
    int bad = ferror(fp);
    fclose(fp);
    if (bad) return -1;
    uint8_t d[32];
    ed_sha256_final(&c, d);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2] = hexd[d[i] >> 4];
        out_hex[i * 2 + 1] = hexd[d[i] & 15];
    }
    out_hex[64] = 0;
    return 0;
}

// ---- dynamic library loading and symbol resolution ----

static const char *ed_lib_name(void) {
#if defined(_WIN32)
    return "ba_media.dll";
#elif defined(__APPLE__)
    return "libba_media.dylib";
#else
    return "libba_media.so";
#endif
}

static const char *ed_install_hint(void) {
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
    return "Reinstall Baku for Windows x64 with lib/edit/ba_media.dll and its FFmpeg 8 DLLs in bin, or supply an absolute BAKU_EDIT_LIB_DIR.";
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
    return "Install the latest macOS arm64 package or set BAKU_EDIT_LIB_DIR to an absolute directory containing libba_media.dylib (FFmpeg 8).";
#elif defined(__linux__) && (defined(__x86_64__) || defined(_M_X64))
    return "Reinstall the Linux x86-64 package or set BAKU_EDIT_LIB_DIR to an absolute directory containing the FFmpeg 8 edit bundle.";
#else
    return "Prebuilt edit codecs are available on Linux x86-64, macOS arm64 and Windows x64.";
#endif
}

static void ed_err_bundle(const char *path) {
    ed_err_fmt("Cannot load Baku Edit movie codecs at %s. %s", path, ed_install_hint());
}

static int ed_dl_open(const char *path, void **out_lib) {
#ifdef _WIN32
    wchar_t *w = ed_utf8_to_wide(path);
    if (!w) return -1;
    HMODULE mod = LoadLibraryW(w);
    free(w);
    if (!mod) return -1;
    *out_lib = (void *)mod;
    return 0;
#else
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) return -1;
    *out_lib = lib;
    return 0;
#endif
}

static void ed_dl_close(void *lib) {
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    (void)dlclose(lib);
#endif
}

static int ed_dl_sym(void *lib, const char *name, void *out, size_t out_size) {
#ifdef _WIN32
    FARPROC proc = GetProcAddress((HMODULE)lib, name);
    if (!proc) return -1;
    size_t n = out_size < sizeof(proc) ? out_size : sizeof(proc);
    memcpy(out, &proc, n);
#else
    void *sym = dlsym(lib, name);
    if (!sym) return -1;
    size_t n = out_size < sizeof(sym) ? out_size : sizeof(sym);
    memcpy(out, &sym, n);
#endif
    return 0;
}

static EdAv g_av;
static int g_loaded = 0;
static char **g_extra_dirs = NULL;
static size_t g_extra_count = 0;
static size_t g_extra_cap = 0;

static int ed_load_symbols(EdAv *av) {
#define ED_SYM(field, name) do { \
        if (ed_dl_sym(av->lib, name, &av->field, sizeof(av->field)) != 0) { \
            ed_err_fmt("libba_media: missing symbol %s", name); \
            return -1; \
        } \
    } while (0)
    ED_SYM(avcodec_version, "avcodec_version");
    ED_SYM(avformat_version, "avformat_version");
    ED_SYM(avutil_version, "avutil_version");
    ED_SYM(av_log_set_level, "av_log_set_level");
    ED_SYM(av_strerror, "av_strerror");
    ED_SYM(av_get_pix_fmt, "av_get_pix_fmt");
    ED_SYM(av_opt_set, "av_opt_set");
    ED_SYM(av_dict_set, "av_dict_set");
    ED_SYM(av_dict_free, "av_dict_free");
    ED_SYM(av_mallocz, "av_mallocz");
    ED_SYM(av_channel_layout_default, "av_channel_layout_default");
    ED_SYM(avcodec_parameters_alloc, "avcodec_parameters_alloc");
    ED_SYM(avcodec_parameters_free, "avcodec_parameters_free");
    ED_SYM(avcodec_parameters_from_context, "avcodec_parameters_from_context");
    ED_SYM(avcodec_parameters_to_context, "avcodec_parameters_to_context");
    ED_SYM(avcodec_alloc_context3, "avcodec_alloc_context3");
    ED_SYM(avcodec_free_context, "avcodec_free_context");
    ED_SYM(avcodec_find_encoder_by_name, "avcodec_find_encoder_by_name");
    ED_SYM(avcodec_find_decoder, "avcodec_find_decoder");
    ED_SYM(avcodec_open2, "avcodec_open2");
    ED_SYM(avcodec_send_frame, "avcodec_send_frame");
    ED_SYM(avcodec_receive_frame, "avcodec_receive_frame");
    ED_SYM(avcodec_send_packet, "avcodec_send_packet");
    ED_SYM(avcodec_receive_packet, "avcodec_receive_packet");
    ED_SYM(av_frame_alloc, "av_frame_alloc");
    ED_SYM(av_frame_free, "av_frame_free");
    ED_SYM(av_frame_get_buffer, "av_frame_get_buffer");
    ED_SYM(av_frame_make_writable, "av_frame_make_writable");
    ED_SYM(av_frame_unref, "av_frame_unref");
    ED_SYM(av_packet_alloc, "av_packet_alloc");
    ED_SYM(av_packet_free, "av_packet_free");
    ED_SYM(av_packet_unref, "av_packet_unref");
    ED_SYM(av_new_packet, "av_new_packet");
    ED_SYM(avformat_alloc_output_context2, "avformat_alloc_output_context2");
    ED_SYM(avformat_new_stream, "avformat_new_stream");
    ED_SYM(avformat_write_header, "avformat_write_header");
    ED_SYM(av_interleaved_write_frame, "av_interleaved_write_frame");
    ED_SYM(av_write_trailer, "av_write_trailer");
    ED_SYM(avformat_free_context, "avformat_free_context");
    ED_SYM(avio_open, "avio_open");
    ED_SYM(avio_closep, "avio_closep");
    ED_SYM(avformat_open_input, "avformat_open_input");
    ED_SYM(avformat_find_stream_info, "avformat_find_stream_info");
    ED_SYM(av_read_frame, "av_read_frame");
    ED_SYM(avformat_close_input, "avformat_close_input");
#undef ED_SYM
    return 0;
}

static int ed_do_load_locked(const char *path) {
    if (g_loaded) return 0;
    char ident[65];
    if (ed_sha256_file(path, ident) != 0) {
        ed_err_bundle(path);
        return -1;
    }
    void *lib = NULL;
    if (ed_dl_open(path, &lib) != 0) {
        ed_err_bundle(path);
        return -1;
    }
    EdAv tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.lib = lib;
    if (ed_load_symbols(&tmp) != 0) {
        ed_dl_close(lib);
        return -1;
    }
    uint32_t vc = tmp.avcodec_version();
    uint32_t vf = tmp.avformat_version();
    uint32_t vu = tmp.avutil_version();
    if ((vc >> 16) != 62u || (vf >> 16) != 62u || (vu >> 16) != 60u) {
        ed_err_fmt("unsupported edit library ABI (need FFmpeg 8)");
        ed_dl_close(lib);
        return -1;
    }
    tmp.av_log_set_level(16);
    tmp.pq_fmt = tmp.av_get_pix_fmt("yuv420p10le");
    tmp.yuv_fmt = tmp.av_get_pix_fmt("yuv420p");
    tmp.jpeg_fmt = tmp.av_get_pix_fmt("yuvj420p");
    tmp.path = ed_strdup(path);
    tmp.identity = ed_strdup_n(ident, 64u);
    if (!tmp.path || !tmp.identity) {
        free(tmp.path);
        free(tmp.identity);
        ed_dl_close(lib);
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    g_av = tmp;
    g_loaded = 1;
    return 0;
}

static int ed_add_candidate_locked(char ***list, size_t *count, size_t *cap, const char *path) {
    for (size_t i = 0; i < *count; i++) {
        if (strcmp((*list)[i], path) == 0) return 0;
    }
    if (*count == *cap) {
        size_t nc = *cap ? *cap * 2u : 4u;
        if (nc < *cap || nc > SIZE_MAX / sizeof(char *)) {
            ed_err_fmt("integer overflow");
            return -1;
        }
        char **nb = (char **)realloc(*list, nc * sizeof(char *));
        if (!nb) {
            ed_err_fmt("libav allocation failed");
            return -1;
        }
        *list = nb;
        *cap = nc;
    }
    char *copy = ed_strdup(path);
    if (!copy) {
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    (*list)[*count] = copy;
    *count += 1u;
    return 0;
}

static void ed_free_candidates_locked(char **list, size_t count) {
    for (size_t i = 0; i < count; i++) free(list[i]);
    free(list);
}

static int ed_do_load_auto_locked(void) {
    if (g_loaded) return 0;
    const char *lib_name = ed_lib_name();
    char *env_dir = ed_getenv_utf8("BAKU_EDIT_LIB_DIR");
    if (env_dir) {
        if (!ed_path_is_abs(env_dir)) {
            free(env_dir);
            ed_err_fmt("BAKU_EDIT_LIB_DIR must be absolute");
            return -1;
        }
        char *full = ed_path_join(env_dir, lib_name);
        free(env_dir);
        if (!full) {
            ed_err_fmt("libav allocation failed");
            return -1;
        }
        int rc = ed_do_load_locked(full);
        free(full);
        return rc;
    }
    char **cands = NULL;
    size_t count = 0;
    size_t cap = 0;
    char *exe = ed_current_exe();
    if (exe) {
        char *bin = ed_path_parent(exe);
        if (bin) {
            char *prefix = ed_path_parent(bin);
            if (prefix) {
                char *dir = ed_path_join(prefix, "lib/edit");
                if (dir) {
                    if (ed_add_candidate_locked(&cands, &count, &cap, dir) != 0) {
                        free(dir);
                        free(prefix);
                        free(bin);
                        free(exe);
                        ed_free_candidates_locked(cands, count);
                        return -1;
                    }
                    free(dir);
                }
                free(prefix);
            }
            free(bin);
        }
        free(exe);
    }
    for (size_t i = 0; i < g_extra_count; i++) {
        if (ed_add_candidate_locked(&cands, &count, &cap, g_extra_dirs[i]) != 0) {
            ed_free_candidates_locked(cands, count);
            return -1;
        }
    }
    char *home = ed_getenv_utf8("HOME");
    if (home && home[0] != 0) {
        char *installed = ed_path_join(home, ".local/share/baku/current/lib/edit");
        if (installed) {
            if (ed_add_candidate_locked(&cands, &count, &cap, installed) != 0) {
                free(installed);
                free(home);
                ed_free_candidates_locked(cands, count);
                return -1;
            }
            free(installed);
        }
    }
    free(home);
    if (count == 0u) {
        ed_free_candidates_locked(cands, count);
        ed_err_fmt("missing installation prefix");
        return -1;
    }
    char *found = NULL;
    for (size_t i = 0; i < count; i++) {
        char *full = ed_path_join(cands[i], lib_name);
        if (!full) continue;
        if (ed_path_is_file(full)) {
            found = full;
            break;
        }
        free(full);
    }
    if (!found) {
        found = ed_path_join(cands[0], lib_name);
        if (!found) {
            ed_free_candidates_locked(cands, count);
            ed_err_fmt("libav allocation failed");
            return -1;
        }
    }
    ed_free_candidates_locked(cands, count);
    int rc = ed_do_load_locked(found);
    free(found);
    return rc;
}

static EdAv *ed_av_get_or_load(void) {
    ed_lock();
    if (!g_loaded) {
        (void)ed_do_load_auto_locked();
    }
    EdAv *p = g_loaded ? &g_av : NULL;
    ed_unlock();
    return p;
}

static uint64_t ed_copy_out(const char *src, size_t src_len, uint8_t *dst, size_t dst_len) {
    if (!dst || dst_len == 0u || !src) return 0u;
    size_t n = src_len < dst_len ? src_len : dst_len;
    if (n > 0u) memcpy(dst, src, n);
    return (uint64_t)n;
}

// ---- opaque handle table ----

enum {
    ED_HK_VENC = 1,
    ED_HK_AENC = 2,
    ED_HK_MUX = 3,
    ED_HK_SESSION = 4
};

typedef struct EdEnc EdEnc;
typedef struct EdMux EdMux;
typedef struct EdSession EdSession;

static void ed_enc_free(EdEnc *e);
static void ed_mux_free(EdMux *m);
static void ed_session_free(EdSession *s);

#ifdef _WIN32
typedef SRWLOCK EdMutex;
static int ed_mutex_init(EdMutex *m) {
    InitializeSRWLock(m);
    return 0;
}
static void ed_mutex_lock(EdMutex *m) { AcquireSRWLockExclusive(m); }
static void ed_mutex_unlock(EdMutex *m) { ReleaseSRWLockExclusive(m); }
static void ed_mutex_destroy(EdMutex *m) { (void)m; }
#else
typedef pthread_mutex_t EdMutex;
static int ed_mutex_init(EdMutex *m) {
    return pthread_mutex_init(m, NULL) == 0 ? 0 : -1;
}
static void ed_mutex_lock(EdMutex *m) { (void)pthread_mutex_lock(m); }
static void ed_mutex_unlock(EdMutex *m) { (void)pthread_mutex_unlock(m); }
static void ed_mutex_destroy(EdMutex *m) { (void)pthread_mutex_destroy(m); }
#endif

typedef struct EdSlot {
    uint64_t id;
    int kind;
    void *ptr;
    uint32_t refs;
    int closing;
    EdMutex mtx;
} EdSlot;

static EdSlot **g_slots = NULL;
static size_t g_slot_count = 0;
static size_t g_slot_cap = 0;
static uint64_t g_next_id = 1u;

static void ed_slot_destroy(EdSlot *s) {
    if (!s) return;
    if (s->kind == ED_HK_VENC || s->kind == ED_HK_AENC) {
        ed_enc_free((EdEnc *)s->ptr);
    } else if (s->kind == ED_HK_MUX) {
        ed_mux_free((EdMux *)s->ptr);
    } else if (s->kind == ED_HK_SESSION) {
        ed_session_free((EdSession *)s->ptr);
    }
    ed_mutex_destroy(&s->mtx);
    free(s);
}

static uint64_t ed_slot_add(int kind, void *ptr) {
    EdSlot *s = (EdSlot *)calloc(1u, sizeof(EdSlot));
    if (!s) {
        ed_err_fmt("libav allocation failed");
        return 0u;
    }
    if (ed_mutex_init(&s->mtx) != 0) {
        free(s);
        ed_err_fmt("libav allocation failed");
        return 0u;
    }
    s->kind = kind;
    s->ptr = ptr;
    ed_lock();
    if (g_slot_count == g_slot_cap) {
        size_t nc = g_slot_cap ? g_slot_cap * 2u : 8u;
        if (nc < g_slot_cap || nc > SIZE_MAX / sizeof(EdSlot *)) {
            ed_unlock();
            ed_mutex_destroy(&s->mtx);
            free(s);
            ed_err_fmt("integer overflow");
            return 0u;
        }
        EdSlot **nb = (EdSlot **)realloc(g_slots, nc * sizeof(EdSlot *));
        if (!nb) {
            ed_unlock();
            ed_mutex_destroy(&s->mtx);
            free(s);
            ed_err_fmt("libav allocation failed");
            return 0u;
        }
        g_slots = nb;
        g_slot_cap = nc;
    }
    uint64_t id = g_next_id;
    g_next_id += 1u;
    if (g_next_id == 0u) g_next_id = 1u;
    if (id == 0u) id = g_next_id;
    s->id = id;
    g_slots[g_slot_count] = s;
    g_slot_count += 1u;
    ed_unlock();
    return id;
}

static int ed_slot_acquire(uint64_t id, int kind, void **out, EdSlot **out_slot) {
    *out = NULL;
    *out_slot = NULL;
    if (id == 0u) {
        ed_err_fmt("invalid handle");
        return -1;
    }
    ed_lock();
    for (size_t i = 0; i < g_slot_count; i++) {
        EdSlot *s = g_slots[i];
        if (s->id == id && s->kind == kind && !s->closing) {
            s->refs += 1u;
            *out = s->ptr;
            *out_slot = s;
            ed_unlock();
            ed_mutex_lock(&s->mtx);
            return 0;
        }
    }
    ed_unlock();
    ed_err_fmt("invalid handle");
    return -1;
}

static void ed_slot_release(EdSlot *slot) {
    if (!slot) return;
    ed_mutex_unlock(&slot->mtx);
    EdSlot *victim = NULL;
    ed_lock();
    if (slot->refs > 0u) slot->refs -= 1u;
    if (slot->closing && slot->refs == 0u) {
        for (size_t i = 0; i < g_slot_count; i++) {
            if (g_slots[i] == slot) {
                g_slots[i] = g_slots[g_slot_count - 1u];
                g_slot_count -= 1u;
                break;
            }
        }
        victim = slot;
    }
    ed_unlock();
    if (victim) ed_slot_destroy(victim);
}

static void ed_slot_close(uint64_t id, int kind) {
    if (id == 0u) return;
    EdSlot *victim = NULL;
    ed_lock();
    for (size_t i = 0; i < g_slot_count; i++) {
        EdSlot *s = g_slots[i];
        if (s->id == id && s->kind == kind && !s->closing) {
            s->closing = 1;
            s->id = 0u;
            if (s->refs == 0u) {
                g_slots[i] = g_slots[g_slot_count - 1u];
                g_slot_count -= 1u;
                victim = s;
            }
            break;
        }
    }
    ed_unlock();
    if (victim) ed_slot_destroy(victim);
}

// ---- FFmpeg options and codec parameter helpers ----

typedef struct EdOptions {
    void *dict;
} EdOptions;

static int ed_opts_set(EdAv *av, EdOptions *o, const char *key, const char *value) {
    int32_t rc = av->av_dict_set(&o->dict, key, value, 0);
    return ed_check(av, rc);
}

static int ed_opts_consumed(const EdOptions *o) {
    if (o->dict != NULL) {
        ed_err_fmt("codec rejected one or more required options");
        return -1;
    }
    return 0;
}

static void ed_opts_free(EdAv *av, EdOptions *o) {
    if (o->dict != NULL) {
        av->av_dict_free(&o->dict);
        o->dict = NULL;
    }
}

static uint32_t ed_gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static int ed_rate_validate(uint32_t num, uint32_t den) {
    if (num == 0u || den == 0u) {
        ed_err_fmt("rate %u/%u must be positive", num, den);
        return -1;
    }
    if (ed_gcd_u32(num, den) != 1u) {
        ed_err_fmt("rate %u/%u is not reduced", num, den);
        return -1;
    }
    return 0;
}

static void ed_tags(int hdr, int32_t *primaries, int32_t *transfer, int32_t *space) {
    if (hdr) {
        *primaries = 9;
        *transfer = 16;
        *space = 9;
    } else {
        *primaries = 1;
        *transfer = 13;
        *space = 1;
    }
}

static const EdCodec *ed_find_encoder(EdAv *av, int kind) {
    const char *name;
    if (kind == 0) name = "libx264";
    else if (kind == 1) name = "libx265";
    else if (kind == 2) name = "prores_ks";
    else name = "aac";
    const EdCodec *c = av->avcodec_find_encoder_by_name(name);
    if (!c) {
        if (kind == 2) {
            ed_err_fmt("ProRes encoder 'prores_ks' is not available in bundled libba_media");
        } else {
            ed_err_fmt("edit codec \"%s\" is not available", name);
        }
    }
    return c;
}

static int32_t ed_kind_format(EdAv *av, int kind) {
    if (kind == 0) return av->av_get_pix_fmt("yuv420p");
    if (kind == 1) return av->av_get_pix_fmt("yuv420p10le");
    if (kind == 2) return av->av_get_pix_fmt("yuv422p10le");
    return ED_FLTP;
}

static int ed_configure_picture(EdAv *av, int hdr, EdParams *p, uint32_t w, uint32_t h,
                                uint32_t rate_num, uint32_t rate_den) {
    const EdCodec *codec = ed_find_encoder(av, hdr ? 1 : 0);
    if (!codec) return -1;
    p->kind = codec->kind;
    p->id = codec->id;
    p->format = ed_kind_format(av, hdr ? 1 : 0);
    if (p->format < 0) {
        ed_err_fmt("unsupported pixel format");
        return -1;
    }
    if (ed_rate_validate(rate_num, rate_den) != 0) return -1;
    if (w > (uint32_t)INT32_MAX || h > (uint32_t)INT32_MAX
        || rate_num > (uint32_t)INT32_MAX || rate_den > (uint32_t)INT32_MAX) {
        ed_err_fmt("out of range integral type conversion attempted");
        return -1;
    }
    if (!(w >= 2u && w <= 16384u && h >= 2u && h <= 16384u && (w % 2u) == 0u && (h % 2u) == 0u)) {
        ed_err_fmt("expected even video dimensions (2..=16384)");
        return -1;
    }
    p->w = (int32_t)w;
    p->h = (int32_t)h;
    p->rate[0] = (int32_t)rate_num;
    p->rate[1] = (int32_t)rate_den;
    p->sar[0] = 1;
    p->sar[1] = 1;
    p->range = 1;
    ed_tags(hdr, &p->primaries, &p->transfer, &p->space);
    if (hdr) p->tag = ed_tag4("hvc1");
    return 0;
}

static int ed_configure_sound(EdAv *av, EdParams *p) {
    const EdCodec *codec = ed_find_encoder(av, 3);
    if (!codec) return -1;
    p->kind = codec->kind;
    p->id = codec->id;
    p->format = ED_FLTP;
    if (p->format < 0) {
        ed_err_fmt("unsupported pixel format");
        return -1;
    }
    p->bitrate = 192000;
    p->sample_rate = ED_HZ;
    p->frame_size = (int32_t)ED_AU;
    av->av_channel_layout_default(&p->layout, 2);
    return 0;
}

// ---- encoders ----

struct EdEnc {
    EdAv *av;
    int kind;
    void *ctx;
    EdParams *params;
    EdFrame *frame;
    EdPacket *pkt;
    uint8_t *header;
    size_t header_len;
    int32_t priming;
    uint8_t *pkt_buf;
    size_t pkt_len;
    size_t pkt_cap;
    uint64_t units;
    uint64_t sent;
    int flushing;
    uint32_t w;
    uint32_t h;
    uint32_t rate_num;
    uint32_t rate_den;
};

static void ed_enc_free(EdEnc *e) {
    if (!e) return;
    EdAv *av = e->av;
    if (av) {
        if (e->ctx) av->avcodec_free_context(&e->ctx);
        if (e->params) av->avcodec_parameters_free(&e->params);
        if (e->frame) av->av_frame_free(&e->frame);
        if (e->pkt) av->av_packet_free(&e->pkt);
    }
    free(e->header);
    free(e->pkt_buf);
    free(e);
}

static int ed_configure_video_frame(EdAv *av, EdEnc *e) {
    if (e->kind <= 1) {
        int ok = e->params->format == ed_kind_format(av, e->kind == 1 ? 1 : 0)
            && e->params->w == (int32_t)e->w
            && e->params->h == (int32_t)e->h;
        if (!ok) {
            ed_err_fmt("encoder changed video format");
            return -1;
        }
        e->frame->w = e->params->w;
        e->frame->h = e->params->h;
    } else {
        e->frame->format = e->params->format;
        e->frame->w = (int32_t)e->w;
        e->frame->h = (int32_t)e->h;
        e->frame->range = 1;
        ed_tags(0, &e->frame->primaries, &e->frame->transfer, &e->frame->space);
    }
    int32_t rc = av->av_frame_get_buffer(e->frame, 0);
    return ed_check(av, rc);
}

uint64_t ba_ed_av_venc_open(uint32_t kind, uint32_t w, uint32_t h,
                            uint32_t rate_num, uint32_t rate_den, uint32_t crf) {
    if (kind > 2u) {
        ed_err_fmt("invalid video encoder kind");
        return 0u;
    }
    EdAv *av = ed_av_get_or_load();
    if (!av) return 0u;
    EdEnc *e = (EdEnc *)calloc(1u, sizeof(EdEnc));
    if (!e) {
        ed_err_fmt("libav allocation failed");
        return 0u;
    }
    e->av = av;
    e->kind = (int)kind;
    e->w = w;
    e->h = h;
    e->rate_num = rate_num;
    e->rate_den = rate_den;
    EdOptions opts;
    memset(&opts, 0, sizeof(opts));
    const EdCodec *desc = ed_find_encoder(av, e->kind);
    if (!desc) goto fail;
    e->ctx = av->avcodec_alloc_context3(desc);
    if (!e->ctx) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    e->params = av->avcodec_parameters_alloc();
    if (!e->params) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    if (kind <= 1u) {
        if (ed_configure_picture(av, kind == 1u, e->params, w, h, rate_num, rate_den) != 0) goto fail;
    } else {
        int32_t pix = av->av_get_pix_fmt("yuv422p10le");
        if (pix < 0) {
            ed_err_fmt("yuv422p10le pixel format unavailable");
            goto fail;
        }
        if (w == 0u || h == 0u) {
            ed_err_fmt("empty frame: %ux%u", w, h);
            goto fail;
        }
        if ((w % 2u) != 0u) {
            ed_err_fmt("ProRes 422 HQ requires even width, got %ux%u", w, h);
            goto fail;
        }
        if (w > (uint32_t)INT32_MAX || h > (uint32_t)INT32_MAX
            || rate_num > (uint32_t)INT32_MAX || rate_den > (uint32_t)INT32_MAX) {
            ed_err_fmt("out of range integral type conversion attempted");
            goto fail;
        }
        e->params->kind = desc->kind;
        e->params->id = desc->id;
        e->params->format = pix;
        e->params->w = (int32_t)w;
        e->params->h = (int32_t)h;
        e->params->rate[0] = (int32_t)rate_num;
        e->params->rate[1] = (int32_t)rate_den;
        e->params->sar[0] = 1;
        e->params->sar[1] = 1;
        e->params->range = 1;
        ed_tags(0, &e->params->primaries, &e->params->transfer, &e->params->space);
        e->params->tag = ed_tag4("apch");
    }
    int32_t rc = av->avcodec_parameters_to_context(e->ctx, e->params);
    if (ed_check(av, rc) != 0) goto fail;
    char tb[64];
    snprintf(tb, sizeof(tb), "%u/%u", rate_den, rate_num);
    if (kind == 2u) {
        if (ed_opts_set(av, &opts, "time_base", tb) != 0) goto fail;
        if (ed_opts_set(av, &opts, "profile", "3") != 0) goto fail;
        if (ed_opts_set(av, &opts, "vendor", "apl0") != 0) goto fail;
        if (ed_opts_set(av, &opts, "threads", "4") != 0) goto fail;
    } else {
        if (ed_opts_set(av, &opts, "flags", "+global_header") != 0) goto fail;
        if (ed_opts_set(av, &opts, "threads", "2") != 0) goto fail;
        if (ed_opts_set(av, &opts, "time_base", tb) != 0) goto fail;
        if (ed_opts_set(av, &opts, "preset", "veryfast") != 0) goto fail;
        char crfs[32];
        snprintf(crfs, sizeof(crfs), "%u", crf);
        if (ed_opts_set(av, &opts, "crf", crfs) != 0) goto fail;
        if (ed_opts_set(av, &opts, "bf", "0") != 0) goto fail;
        if (ed_opts_set(av, &opts, "g", "48") != 0) goto fail;
        if (kind == 1u) {
            const char *x265 = "pools=none:frame-threads=1:log-level=error:open-gop=0:bframes=0:scenecut=0:keyint=48:repeat-headers=0:hdr10=1:master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1):max-cll=203,203";
            if (ed_opts_set(av, &opts, "x265-params", x265) != 0) goto fail;
        } else {
            const char *x264 = "open-gop=0:scenecut=0:bframes=0:keyint=48:repeat-headers=0";
            if (ed_opts_set(av, &opts, "x264-params", x264) != 0) goto fail;
        }
    }
    rc = av->avcodec_open2(e->ctx, desc, &opts.dict);
    if (ed_check(av, rc) != 0) goto fail;
    if (ed_opts_consumed(&opts) != 0) goto fail;
    ed_opts_free(av, &opts);
    rc = av->avcodec_parameters_from_context(e->params, e->ctx);
    if (ed_check(av, rc) != 0) goto fail;
    int32_t elen = e->params->extra_len;
    if (kind <= 1u) {
        if (elen <= 0 || !e->params->extra) {
            ed_err_fmt("missing codec configuration");
            goto fail;
        }
    }
    if (elen > 0 && e->params->extra) {
        e->header = (uint8_t *)malloc((size_t)elen);
        if (!e->header) {
            ed_err_fmt("libav allocation failed");
            goto fail;
        }
        memcpy(e->header, e->params->extra, (size_t)elen);
        e->header_len = (size_t)elen;
    }
    e->priming = e->params->priming;
    e->frame = av->av_frame_alloc();
    if (!e->frame) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    e->frame->format = e->params->format;
    if (ed_configure_video_frame(av, e) != 0) goto fail;
    e->pkt = av->av_packet_alloc();
    if (!e->pkt) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    uint64_t id = ed_slot_add(ED_HK_VENC, e);
    if (id == 0u) goto fail;
    return id;
fail:
    ed_opts_free(av, &opts);
    ed_enc_free(e);
    return 0u;
}

uint64_t ba_ed_av_aenc_open(void) {
    EdAv *av = ed_av_get_or_load();
    if (!av) return 0u;
    EdEnc *e = (EdEnc *)calloc(1u, sizeof(EdEnc));
    if (!e) {
        ed_err_fmt("libav allocation failed");
        return 0u;
    }
    e->av = av;
    e->kind = 3;
    EdOptions opts;
    memset(&opts, 0, sizeof(opts));
    const EdCodec *desc = ed_find_encoder(av, 3);
    if (!desc) goto fail;
    e->ctx = av->avcodec_alloc_context3(desc);
    if (!e->ctx) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    e->params = av->avcodec_parameters_alloc();
    if (!e->params) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    if (ed_configure_sound(av, e->params) != 0) goto fail;
    int32_t rc = av->avcodec_parameters_to_context(e->ctx, e->params);
    if (ed_check(av, rc) != 0) goto fail;
    if (ed_opts_set(av, &opts, "flags", "+global_header") != 0) goto fail;
    if (ed_opts_set(av, &opts, "threads", "2") != 0) goto fail;
    if (ed_opts_set(av, &opts, "time_base", "1/48000") != 0) goto fail;
    rc = av->avcodec_open2(e->ctx, desc, &opts.dict);
    if (ed_check(av, rc) != 0) goto fail;
    if (ed_opts_consumed(&opts) != 0) goto fail;
    ed_opts_free(av, &opts);
    rc = av->avcodec_parameters_from_context(e->params, e->ctx);
    if (ed_check(av, rc) != 0) goto fail;
    if (e->params->extra_len <= 0 || !e->params->extra) {
        ed_err_fmt("missing codec configuration");
        goto fail;
    }
    e->header = (uint8_t *)malloc((size_t)e->params->extra_len);
    if (!e->header) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    memcpy(e->header, e->params->extra, (size_t)e->params->extra_len);
    e->header_len = (size_t)e->params->extra_len;
    e->priming = e->params->priming;
    e->frame = av->av_frame_alloc();
    if (!e->frame) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    e->frame->format = e->params->format;
    if (!(e->params->frame_size == (int32_t)ED_AU && e->params->format == ED_FLTP && e->params->priming > 0)) {
        ed_err_fmt("unsupported AAC encoder");
        goto fail;
    }
    e->frame->samples = e->params->frame_size;
    e->frame->sample_rate = e->params->sample_rate;
    av->av_channel_layout_default(&e->frame->layout, 2);
    rc = av->av_frame_get_buffer(e->frame, 0);
    if (ed_check(av, rc) != 0) goto fail;
    e->pkt = av->av_packet_alloc();
    if (!e->pkt) {
        ed_err_fmt("libav allocation failed");
        goto fail;
    }
    uint64_t id = ed_slot_add(ED_HK_AENC, e);
    if (id == 0u) goto fail;
    return id;
fail:
    ed_opts_free(av, &opts);
    ed_enc_free(e);
    return 0u;
}

static int ed_copy_plane_rows(EdAv *av, EdEnc *e, int c, const uint8_t *src, size_t slen,
                              uint64_t row, uint64_t height, const char *errmsg) {
    int32_t st = e->frame->stride[c];
    if (st < 0 || src == NULL || e->frame->data[c] == NULL) {
        ed_err_fmt("%s", errmsg);
        return -1;
    }
    uint64_t plen = 0;
    if (ed_mul_u64(row, height, &plen) != 0) {
        ed_err_fmt("integer overflow");
        return -1;
    }
    if ((uint64_t)st < row || (uint64_t)slen != plen) {
        ed_err_fmt("%s", errmsg);
        return -1;
    }
    (void)av;
    for (uint64_t y = 0; y < height; y++) {
        memcpy(e->frame->data[c] + (size_t)y * (size_t)st,
               src + (size_t)y * (size_t)row, (size_t)row);
    }
    return 0;
}

int32_t ba_ed_av_venc_send_frame(uint64_t h, int64_t pts, int32_t hold,
                                 const uint8_t *p0, size_t n0,
                                 const uint8_t *p1, size_t n1,
                                 const uint8_t *p2, size_t n2) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return -1;
    EdAv *av = e->av;
    int32_t result = -1;
    if (hold != 0) {
        if (e->kind == 2) {
            ed_err_fmt("hold frames are not supported for ProRes");
            goto done;
        }
        if (e->sent == 0u) {
            ed_err_fmt("GOP cannot begin with a hold");
            goto done;
        }
        e->frame->pts = pts;
        int32_t rc = av->avcodec_send_frame(e->ctx, e->frame);
        if (ed_check(av, rc) != 0) goto done;
        e->flushing = 0;
        e->sent += 1u;
        result = 0;
        goto done;
    }
    int32_t rc = av->av_frame_make_writable(e->frame);
    if (ed_check(av, rc) != 0) goto done;
    e->frame->pts = pts;
    const uint8_t *ptrs[3] = { p0, p1, p2 };
    size_t lens[3] = { n0, n1, n2 };
    if (e->kind <= 1) {
        int hdr = e->kind == 1;
        for (int c = 0; c < 3; c++) {
            uint64_t row = ((uint64_t)e->w >> (c != 0 ? 1 : 0)) << (hdr ? 1 : 0);
            uint64_t height = (uint64_t)e->h >> (c != 0 ? 1 : 0);
            if (ed_copy_plane_rows(av, e, c, ptrs[c], lens[c], row, height, "invalid image stride") != 0) goto done;
        }
    } else {
        for (int c = 0; c < 3; c++) {
            uint64_t row = ((uint64_t)e->w >> (c != 0 ? 1 : 0)) * 2u;
            uint64_t height = (uint64_t)e->h;
            if (ed_copy_plane_rows(av, e, c, ptrs[c], lens[c], row, height, "invalid ProRes plane stride") != 0) goto done;
        }
    }
    rc = av->avcodec_send_frame(e->ctx, e->frame);
    if (ed_check(av, rc) != 0) goto done;
    e->flushing = 0;
    e->sent += 1u;
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

int32_t ba_ed_av_venc_flush(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return -1;
    int32_t rc = e->av->avcodec_send_frame(e->ctx, NULL);
    if (ed_check(e->av, rc) != 0) {
        ed_slot_release(slot);
        return -1;
    }
    e->flushing = 1;
    ed_slot_release(slot);
    return 0;
}

static int32_t ed_enc_drain(EdEnc *e, int64_t *out_pts, int64_t *out_dts, int32_t *out_flags) {
    EdAv *av = e->av;
    int32_t rc = av->avcodec_receive_packet(e->ctx, e->pkt);
    if (rc == ED_EOF) return 0;
    if (rc == ED_AGAIN) {
        if (e->kind == 2) return 0;
        if (!e->flushing) return 0;
        ed_check(av, rc);
        return -1;
    }
    if (rc < 0) {
        ed_check(av, rc);
        return -1;
    }
    EdPacket *p = e->pkt;
    if (e->kind != 2) {
        uint64_t i = e->units;
        int64_t expected = (e->kind == 3)
            ? ((int64_t)i * ED_AU - (int64_t)e->priming)
            : (int64_t)i;
        if (!(p->pts == expected && p->dts == expected && p->size > 0 && p->data != NULL)) {
            ed_err_fmt("unexpected packet timestamps %lld:%lld (expected %lld) or empty payload",
                       (long long)p->pts, (long long)p->dts, (long long)expected);
            av->av_packet_unref(e->pkt);
            return -1;
        }
        if (e->kind == 0 || e->kind == 1) {
            if (((p->flags & 1) != 0) != (i == 0u)) {
                ed_err_fmt("unexpected intra frame at %llu", (unsigned long long)i);
                av->av_packet_unref(e->pkt);
                return -1;
            }
        }
    } else {
        if (!e->flushing) {
            if (!(p->size > 0 && p->data != NULL)) {
                ed_err_fmt("empty ProRes packet");
                av->av_packet_unref(e->pkt);
                return -1;
            }
        }
        if (p->size < 0) {
            ed_err_fmt("empty ProRes packet");
            av->av_packet_unref(e->pkt);
            return -1;
        }
    }
    size_t n = (size_t)p->size;
    if (n > 0u && p->data == NULL) {
        ed_err_fmt("empty packet payload");
        av->av_packet_unref(e->pkt);
        return -1;
    }
    if (ed_buf_set(&e->pkt_buf, &e->pkt_len, &e->pkt_cap, n > 0u ? p->data : NULL, n) != 0) {
        ed_err_fmt("integer overflow");
        av->av_packet_unref(e->pkt);
        return -1;
    }
    if (out_pts) *out_pts = p->pts;
    if (out_dts) *out_dts = p->dts;
    if (out_flags) *out_flags = p->flags;
    av->av_packet_unref(e->pkt);
    e->units += 1u;
    return 1;
}
int32_t ba_ed_av_venc_drain_packet(uint64_t h, int64_t *out_pts, int64_t *out_dts, int32_t *out_flags) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return -1;
    int32_t rc = ed_enc_drain(e, out_pts, out_dts, out_flags);
    ed_slot_release(slot);
    return rc;
}

uint64_t ba_ed_av_venc_pkt_len(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = (uint64_t)e->pkt_len;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_venc_pkt_copy(uint64_t h, uint8_t *dst, size_t dst_len) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = ed_copy_out((const char *)e->pkt_buf, e->pkt_len, dst, dst_len);
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_venc_priming(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return 0;
    int32_t v = e->priming;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_venc_extradata_len(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = (uint64_t)e->header_len;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_venc_extradata_copy(uint64_t h, uint8_t *dst, size_t dst_len) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_VENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = ed_copy_out((const char *)e->header, e->header_len, dst, dst_len);
    ed_slot_release(slot);
    return v;
}

void ba_ed_av_venc_close(uint64_t h) {
    ed_slot_close(h, ED_HK_VENC);
}

int32_t ba_ed_av_aenc_send_pcm(uint64_t h, int64_t block_index, const float *pcm, size_t pcm_len) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return -1;
    int32_t result = -1;
    if (!pcm || pcm_len == 0u || (pcm_len % 2u) != 0u) {
        ed_err_fmt("expected stereo PCM");
        goto done;
    }
    size_t frames = pcm_len / 2u;
    if (frames < 1u || frames > (size_t)ED_AU) {
        ed_err_fmt("invalid PCM buffer");
        goto done;
    }
    if (block_index > INT64_MAX / ED_AU || block_index < INT64_MIN / ED_AU) {
        ed_err_fmt("integer overflow");
        goto done;
    }
    int64_t pts = block_index * ED_AU;
    EdAv *av = e->av;
    int32_t rc = av->av_frame_make_writable(e->frame);
    if (ed_check(av, rc) != 0) goto done;
    EdFrame *f = e->frame;
    f->pts = pts;
    f->samples = (int32_t)frames;
    for (int c = 0; c < 2; c++) {
        if (f->data[c] == NULL || f->stride[0] < f->samples * 4) {
            ed_err_fmt("invalid PCM buffer");
            goto done;
        }
        uint8_t *dst = f->data[c];
        for (size_t j = 0; j < frames; j++) {
            float v = pcm[j * 2u + (size_t)c];
            memcpy(dst + j * 4u, &v, sizeof(v));
        }
    }
    rc = av->avcodec_send_frame(e->ctx, f);
    if (ed_check(av, rc) != 0) goto done;
    e->flushing = 0;
    e->sent += 1u;
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

int32_t ba_ed_av_aenc_flush(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return -1;
    int32_t rc = e->av->avcodec_send_frame(e->ctx, NULL);
    if (ed_check(e->av, rc) != 0) {
        ed_slot_release(slot);
        return -1;
    }
    e->flushing = 1;
    ed_slot_release(slot);
    return 0;
}

int32_t ba_ed_av_aenc_drain_packet(uint64_t h, int64_t *out_pts, int64_t *out_dts, int32_t *out_flags) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return -1;
    int32_t rc = ed_enc_drain(e, out_pts, out_dts, out_flags);
    ed_slot_release(slot);
    return rc;
}

uint64_t ba_ed_av_aenc_pkt_len(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = (uint64_t)e->pkt_len;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_aenc_pkt_copy(uint64_t h, uint8_t *dst, size_t dst_len) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = ed_copy_out((const char *)e->pkt_buf, e->pkt_len, dst, dst_len);
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_aenc_priming(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return 0;
    int32_t v = e->priming;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_aenc_extradata_len(uint64_t h) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = (uint64_t)e->header_len;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_aenc_extradata_copy(uint64_t h, uint8_t *dst, size_t dst_len) {
    EdEnc *e = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_AENC, (void **)&e, &slot) != 0) return 0u;
    uint64_t v = ed_copy_out((const char *)e->header, e->header_len, dst, dst_len);
    ed_slot_release(slot);
    return v;
}

void ba_ed_av_aenc_close(uint64_t h) {
    ed_slot_close(h, ED_HK_AENC);
}

int32_t ba_ed_av_get_pix_fmt(const uint8_t *name, size_t name_len) {
    if (!name || name_len == 0u) return -1;
    if (memchr(name, 0, name_len) != NULL) {
        ed_err_fmt("invalid pixel format name");
        return -1;
    }
    char *s = ed_strdup_n((const char *)name, name_len);
    if (!s) {
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    EdAv *av = ed_av_get_or_load();
    if (!av) {
        free(s);
        return -1;
    }
    int32_t r = av->av_get_pix_fmt(s);
    free(s);
    return r;
}

int32_t ba_ed_av_is_idr(const uint8_t *data, size_t data_len, int32_t hdr) {
    if (!data || data_len < 4u) return 0;
    for (size_t i = 0; i + 3u < data_len; i++) {
        if (data[i] == 0u && data[i + 1u] == 0u && data[i + 2u] == 1u) {
            uint8_t b = data[i + 3u];
            if (hdr) {
                int t = (int)((b >> 1) & 63u);
                if (t == 19 || t == 20) return 1;
            } else if ((b & 31u) == 5u) {
                return 1;
            }
        }
    }
    return 0;
}

// ---- muxer ----

enum {
    ED_MUX_INIT = 0,
    ED_MUX_HEADER = 1,
    ED_MUX_DONE = 2,
    ED_MUX_FAILED = 3
};

struct EdMux {
    EdAv *av;
    EdFormat *fmt;
    EdPacket *pkt;
    EdOptions opts;
    char *path;
    uint32_t rate_num;
    uint32_t container;
    int state;
};

static void ed_mux_free(EdMux *m) {
    if (!m) return;
    EdAv *av = m->av;
    if (av) {
        if (m->fmt) {
            if (m->fmt->io != NULL) av->avio_closep(&m->fmt->io);
            av->avformat_free_context(m->fmt);
        }
        if (m->pkt) av->av_packet_free(&m->pkt);
        ed_opts_free(av, &m->opts);
    }
    free(m->path);
    free(m);
}

uint64_t ba_ed_av_mux_open(const uint8_t *path, size_t path_len, uint32_t container, uint32_t rate_num) {
    if (container > 1u) {
        ed_err_fmt("invalid container");
        return 0u;
    }
    if (!path && path_len > 0u) {
        ed_err_fmt("non-UTF-8 media path");
        return 0u;
    }
    if (path_len > 0u && memchr(path, 0, path_len) != NULL) {
        ed_err_fmt(container == 1u ? "non-UTF-8 output path" : "non-UTF-8 media path");
        return 0u;
    }
    char *cpath = ed_strdup_n(path ? (const char *)path : "", path_len);
    if (!cpath) {
        ed_err_fmt("libav allocation failed");
        return 0u;
    }
    if (!ed_path_is_abs(cpath)) {
        ed_err_fmt("movie path must be absolute");
        free(cpath);
        return 0u;
    }
    EdAv *av = ed_av_get_or_load();
    if (!av) {
        free(cpath);
        return 0u;
    }
    EdMux *m = (EdMux *)calloc(1u, sizeof(EdMux));
    if (!m) {
        ed_err_fmt("libav allocation failed");
        free(cpath);
        return 0u;
    }
    m->av = av;
    m->path = cpath;
    m->container = container;
    m->rate_num = rate_num;
    const char *fmt_name = container == 1u ? "mov" : "mp4";
    EdFormat *fmt = NULL;
    int32_t rc = av->avformat_alloc_output_context2(&fmt, NULL, fmt_name, cpath);
    if (ed_check(av, rc) != 0) {
        if (fmt) av->avformat_free_context(fmt);
        ed_mux_free(m);
        return 0u;
    }
    if (!fmt) {
        ed_err_fmt(container == 1u ? "MOV muxer unavailable" : "MP4 muxer unavailable");
        ed_mux_free(m);
        return 0u;
    }
    m->fmt = fmt;
    m->pkt = av->av_packet_alloc();
    if (!m->pkt) {
        ed_err_fmt("libav allocation failed");
        ed_mux_free(m);
        return 0u;
    }
    char ts[32];
    snprintf(ts, sizeof(ts), "%u", rate_num);
    if (ed_opts_set(av, &m->opts, "movie_timescale", "48000") != 0
        || ed_opts_set(av, &m->opts, "video_track_timescale", ts) != 0
        || ed_opts_set(av, &m->opts, "movflags", "+faststart") != 0
        || ed_opts_set(av, &m->opts, "use_editlist", "1") != 0) {
        ed_mux_free(m);
        return 0u;
    }
    uint64_t id = ed_slot_add(ED_HK_MUX, m);
    if (id == 0u) ed_mux_free(m);
    return id;
}

int32_t ba_ed_av_mux_add_video(uint64_t h, uint32_t kind, uint32_t w, uint32_t h_px,
                               uint32_t rate_num, uint32_t rate_den, int32_t priming,
                               const uint8_t *header, size_t header_len) {
    EdMux *m = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_MUX, (void **)&m, &slot) != 0) return -1;
    int32_t result = -1;
    if (m->state != ED_MUX_INIT) {
        ed_err_fmt("muxer is not accepting streams");
        goto done;
    }
    if (kind > 1u) {
        ed_err_fmt("invalid video encoder kind");
        goto done;
    }
    if (!header || header_len == 0u || header_len > (size_t)(1u << 20)) {
        ed_err_fmt("invalid codec header");
        goto done;
    }
    EdAv *av = m->av;
    EdStream *s = av->avformat_new_stream(m->fmt, NULL);
    if (!s) {
        ed_err_fmt("new stream");
        goto done;
    }
    EdParams *p = s->params;
    if (!p) {
        ed_err_fmt("new stream parameters");
        goto done;
    }
    if (ed_configure_picture(av, kind == 1u, p, w, h_px, rate_num, rate_den) != 0) goto done;
    s->clock[0] = 1;
    s->clock[1] = p->rate[0];
    s->fps[0] = p->rate[0];
    s->fps[1] = p->rate[1];
    p->priming = priming;
    p->extra_len = (int32_t)header_len;
    p->extra = (uint8_t *)av->av_mallocz(header_len + 64u);
    if (!p->extra) {
        ed_err_fmt("codec header allocation");
        goto done;
    }
    memcpy(p->extra, header, header_len);
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

int32_t ba_ed_av_mux_add_audio(uint64_t h, int32_t priming, const uint8_t *header, size_t header_len) {
    EdMux *m = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_MUX, (void **)&m, &slot) != 0) return -1;
    int32_t result = -1;
    if (m->state != ED_MUX_INIT) {
        ed_err_fmt("muxer is not accepting streams");
        goto done;
    }
    EdAv *av = m->av;
    EdStream *s = av->avformat_new_stream(m->fmt, NULL);
    if (!s) {
        ed_err_fmt(m->container == 1u ? "new MOV audio stream" : "new stream");
        goto done;
    }
    EdParams *p = s->params;
    if (!p) {
        ed_err_fmt(m->container == 1u ? "audio stream params" : "new stream parameters");
        goto done;
    }
    if (ed_configure_sound(av, p) != 0) goto done;
    s->clock[0] = 1;
    s->clock[1] = ED_HZ;
    p->priming = priming;
    if (m->container == 0u) {
        if (!header || header_len == 0u || header_len > (size_t)(1u << 20)) {
            ed_err_fmt("invalid codec header");
            goto done;
        }
    }
    if (header_len > (size_t)INT32_MAX) {
        ed_err_fmt("out of range integral type conversion attempted");
        goto done;
    }
    if (header_len > 0u && !header) {
        ed_err_fmt("invalid codec header");
        goto done;
    }
    p->extra_len = (int32_t)header_len;
    p->extra = (uint8_t *)av->av_mallocz(header_len + 64u);
    if (!p->extra) {
        ed_err_fmt(m->container == 1u ? "audio extradata allocation" : "codec header allocation");
        goto done;
    }
    if (header_len > 0u) memcpy(p->extra, header, header_len);
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

int32_t ba_ed_av_mux_add_video_prores(uint64_t h, uint64_t venc) {
    EdMux *m = NULL;
    EdSlot *mslot = NULL;
    if (ed_slot_acquire(h, ED_HK_MUX, (void **)&m, &mslot) != 0) return -1;
    EdEnc *e = NULL;
    EdSlot *eslot = NULL;
    int32_t result = -1;
    if (m->state != ED_MUX_INIT) {
        ed_err_fmt("muxer is not accepting streams");
        goto done;
    }
    if (ed_slot_acquire(venc, ED_HK_VENC, (void **)&e, &eslot) != 0) goto done;
    if (e->kind != 2) {
        ed_err_fmt("expected ProRes encoder");
        goto done;
    }
    EdAv *av = m->av;
    EdStream *s = av->avformat_new_stream(m->fmt, NULL);
    if (!s) {
        ed_err_fmt("new ProRes video stream");
        goto done;
    }
    EdParams *p = s->params;
    if (!p) {
        ed_err_fmt("video stream params");
        goto done;
    }
    int32_t rc = av->avcodec_parameters_from_context(p, e->ctx);
    if (ed_check(av, rc) != 0) goto done;
    p->tag = ed_tag4("apch");
    p->range = 1;
    ed_tags(0, &p->primaries, &p->transfer, &p->space);
    s->fps[0] = (int32_t)e->rate_num;
    s->fps[1] = (int32_t)e->rate_den;
    s->clock[0] = 1;
    s->clock[1] = (int32_t)e->rate_num;
    result = 0;
done:
    if (eslot) ed_slot_release(eslot);
    ed_slot_release(mslot);
    return result;
}

int32_t ba_ed_av_mux_write_header(uint64_t h) {
    EdMux *m = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_MUX, (void **)&m, &slot) != 0) return -1;
    int32_t result = -1;
    if (m->state != ED_MUX_INIT) {
        ed_err_fmt("muxer header already written or failed");
        m->state = ED_MUX_FAILED;
        goto done;
    }
    if (!m->fmt->streams || m->fmt->count < 1u) {
        ed_err_fmt("missing stream table");
        m->state = ED_MUX_FAILED;
        goto done;
    }
    EdAv *av = m->av;
    int32_t rc = av->avio_open(&m->fmt->io, m->path, 2);
    if (ed_check(av, rc) != 0) {
        m->state = ED_MUX_FAILED;
        goto done;
    }
    rc = av->avformat_write_header(m->fmt, &m->opts.dict);
    if (ed_check(av, rc) != 0) {
        m->state = ED_MUX_FAILED;
        goto done;
    }
    if (ed_opts_consumed(&m->opts) != 0) {
        m->state = ED_MUX_FAILED;
        goto done;
    }
    ed_opts_free(av, &m->opts);
    if (m->container == 0u) {
        if (!m->fmt->streams || m->fmt->count < 2u) {
            ed_err_fmt("missing stream table");
            m->state = ED_MUX_FAILED;
            goto done;
        }
        for (int i = 0; i < 2; i++) {
            int32_t ts = i == 0 ? (int32_t)m->rate_num : ED_HZ;
            EdStream *st = m->fmt->streams[i];
            if (!st) {
                ed_err_fmt("missing stream table");
                m->state = ED_MUX_FAILED;
                goto done;
            }
            if (!(st->clock[0] == 1 && st->clock[1] == ts)) {
                ed_err_fmt("MP4 changed track clock");
                m->state = ED_MUX_FAILED;
                goto done;
            }
        }
    }
    m->state = ED_MUX_HEADER;
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

int32_t ba_ed_av_mux_write_packet(uint64_t h, int32_t stream, int64_t pts, int64_t dts,
                                  int64_t dur, int32_t key, const uint8_t *data, size_t data_len) {
    EdMux *m = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_MUX, (void **)&m, &slot) != 0) return -1;
    int32_t result = -1;
    if (m->state != ED_MUX_HEADER) {
        ed_err_fmt("muxer has no open header");
        m->state = ED_MUX_FAILED;
        goto done;
    }
    if (data_len == 0u || dur <= 0 || !data) {
        ed_err_fmt("empty or untimed packet");
        m->state = ED_MUX_FAILED;
        goto done;
    }
    if (data_len > (size_t)INT32_MAX) {
        ed_err_fmt("out of range integral type conversion attempted");
        m->state = ED_MUX_FAILED;
        goto done;
    }
    EdAv *av = m->av;
    int32_t rc = av->av_new_packet(m->pkt, (int32_t)data_len);
    if (ed_check(av, rc) != 0) {
        m->state = ED_MUX_FAILED;
        goto done;
    }
    EdPacket *p = m->pkt;
    memcpy(p->data, data, data_len);
    p->stream = stream;
    p->pts = pts;
    p->dts = dts;
    p->duration = dur;
    p->flags = key != 0 ? 1 : 0;
    rc = av->av_interleaved_write_frame(m->fmt, m->pkt);
    if (ed_check(av, rc) != 0) {
        m->state = ED_MUX_FAILED;
        goto done;
    }
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

int32_t ba_ed_av_mux_write_trailer(uint64_t h) {
    EdMux *m = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_MUX, (void **)&m, &slot) != 0) return -1;
    int32_t result = -1;
    if (m->state != ED_MUX_HEADER) {
        ed_err_fmt("muxer has no open header");
        m->state = ED_MUX_FAILED;
        goto done;
    }
    EdAv *av = m->av;
    int32_t rc = av->av_write_trailer(m->fmt);
    if (ed_check(av, rc) != 0) {
        m->state = ED_MUX_FAILED;
        goto done;
    }
    rc = av->avio_closep(&m->fmt->io);
    if (ed_check(av, rc) != 0) {
        m->state = ED_MUX_FAILED;
        goto done;
    }
    m->state = ED_MUX_DONE;
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

void ba_ed_av_mux_close(uint64_t h) {
    ed_slot_close(h, ED_HK_MUX);
}
// ---- demuxer and pull-based decoder session ----

typedef struct EdDec {
    int64_t stream_index;
    int kind;
    void *ctx;
    EdFrame *frame;
    int flushing;
    int flush_started;
    int flush_done;
} EdDec;

struct EdSession {
    EdAv *av;
    EdFormat *fmt;
    int mode;
    EdPacket *pkt;
    int pkt_live;
    int demux_eof;
    EdDec *decs;
    size_t dec_count;
    size_t dec_cap;
    int active_dec;
    size_t flush_idx;
    int pack_enabled;
    int ev_valid;
    int ev_kind;
    int64_t ev_stream;
    int64_t ev_pts;
    int64_t ev_dts;
    int32_t ev_w;
    int32_t ev_h;
    int32_t ev_samples;
    int32_t ev_format;
    int32_t ev_sample_rate;
    int32_t ev_channels;
    int32_t ev_flags;
    int32_t ev_range;
    int32_t ev_primaries;
    int32_t ev_transfer;
    int32_t ev_space;
    int32_t ev_decode_errors;
    uint8_t *ev_buf;
    size_t ev_len;
    size_t ev_cap;
    size_t plane_len[3];
    size_t plane_off[3];
    uint8_t *last_pkt;
    size_t last_pkt_len;
    size_t last_pkt_cap;
};

static void ed_session_free(EdSession *s) {
    if (!s) return;
    EdAv *av = s->av;
    if (av) {
        for (size_t i = 0; i < s->dec_count; i++) {
            if (s->decs[i].ctx) av->avcodec_free_context(&s->decs[i].ctx);
            if (s->decs[i].frame) av->av_frame_free(&s->decs[i].frame);
        }
        if (s->pkt) {
            if (s->pkt_live) av->av_packet_unref(s->pkt);
            av->av_packet_free(&s->pkt);
        }
        if (s->fmt) av->avformat_close_input(&s->fmt);
    }
    free(s->decs);
    free(s->ev_buf);
    free(s->last_pkt);
    free(s);
}

static uint64_t ed_available_parallelism(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (si.dwNumberOfProcessors > 0u) return (uint64_t)si.dwNumberOfProcessors;
    return 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return (uint64_t)n;
    return 1u;
#endif
}

static int ed_session_stream_at(EdSession *s, uint64_t idx, EdStream **out_s, EdParams **out_p) {
    if (!s->fmt || !s->fmt->streams) {
        ed_err_fmt("missing stream table");
        return -1;
    }
    if (idx >= (uint64_t)s->fmt->count) {
        ed_err_fmt("invalid movie stream index");
        return -1;
    }
    EdStream *st = s->fmt->streams[idx];
    if (!st) {
        ed_err_fmt("missing movie stream");
        return -1;
    }
    if (!st->params) {
        ed_err_fmt("missing movie parameters");
        return -1;
    }
    *out_s = st;
    *out_p = st->params;
    return 0;
}

static int ed_session_find_dec(EdSession *s, int64_t stream_index, size_t *out_idx) {
    for (size_t i = 0; i < s->dec_count; i++) {
        if (s->decs[i].stream_index == stream_index) {
            *out_idx = i;
            return 0;
        }
    }
    return -1;
}

static void ed_audio_sample(const uint8_t *p, int base, float *out) {
    switch (base) {
    case 0: {
        uint8_t v = 0;
        memcpy(&v, p, sizeof(v));
        *out = ((float)v - 128.0f) / 128.0f;
        break;
    }
    case 1: {
        int16_t v = 0;
        memcpy(&v, p, sizeof(v));
        *out = (float)v / 32768.0f;
        break;
    }
    case 2: {
        int32_t v = 0;
        memcpy(&v, p, sizeof(v));
        *out = (float)((double)v / 2147483648.0);
        break;
    }
    case 3: {
        float v = 0.0f;
        memcpy(&v, p, sizeof(v));
        *out = v;
        break;
    }
    case 4: {
        double v = 0.0;
        memcpy(&v, p, sizeof(v));
        *out = (float)v;
        break;
    }
    default:
        *out = 0.0f;
        break;
    }
}

static int ed_session_emit(EdSession *s, EdDec *d) {
    EdFrame *f = d->frame;
    EdAv *av = s->av;
    s->ev_stream = d->stream_index;
    s->ev_kind = d->kind;
    s->ev_pts = f->pts;
    s->ev_dts = f->dts;
    s->ev_w = f->w;
    s->ev_h = f->h;
    s->ev_samples = f->samples;
    s->ev_format = f->format;
    s->ev_flags = f->flags;
    s->ev_range = f->range;
    s->ev_primaries = f->primaries;
    s->ev_transfer = f->transfer;
    s->ev_space = f->space;
    s->ev_decode_errors = f->decode_errors;
    s->ev_sample_rate = f->sample_rate;
    s->ev_channels = f->layout.channels;
    s->ev_len = 0u;
    for (int i = 0; i < 3; i++) {
        s->plane_len[i] = 0u;
        s->plane_off[i] = 0u;
    }
    if (d->kind == 0) {
        if (f->w < 0 || f->h < 0) {
            ed_err_fmt("out of range integral type conversion attempted");
            return -1;
        }
        int ten_bit = f->format == av->pq_fmt ? 1 : 0;
        uint64_t pw = (uint64_t)(uint32_t)f->w;
        uint64_t ph = (uint64_t)(uint32_t)f->h;
        for (int i = 0; i < 3; i++) {
            uint64_t width = (pw >> (i != 0 ? 1 : 0)) << (ten_bit ? 1 : 0);
            uint64_t height = ph >> (i != 0 ? 1 : 0);
            int32_t st = f->stride[i];
            if (st < 0 || f->data[i] == NULL || (uint64_t)st < width) {
                ed_err_fmt("unexpected decoder plane");
                return -1;
            }
            uint64_t plen = 0u;
            if (ed_mul_u64(width, height, &plen) != 0) {
                ed_err_fmt("integer overflow");
                return -1;
            }
            s->plane_off[i] = s->ev_len;
            s->plane_len[i] = (size_t)plen;
            if (s->pack_enabled) {
                for (uint64_t row = 0; row < height; row++) {
                    if (ed_buf_append(&s->ev_buf, &s->ev_len, &s->ev_cap,
                                      f->data[i] + (size_t)row * (size_t)st,
                                      (size_t)width) != 0) {
                        ed_err_fmt("integer overflow");
                        return -1;
                    }
                }
            }
        }
    } else if (d->kind == 1) {
        int sfmt = f->format;
        if (sfmt < 0 || sfmt > 9) {
            ed_err_fmt("unsupported audio sample format");
            return -1;
        }
        int planar = sfmt >= 5 ? 1 : 0;
        int base = planar ? sfmt - 5 : sfmt;
        int bpe = 0;
        if (base == 0) bpe = 1;
        else if (base == 1) bpe = 2;
        else if (base == 2) bpe = 4;
        else if (base == 3) bpe = 4;
        else if (base == 4) bpe = 8;
        if (bpe == 0) {
            ed_err_fmt("unsupported audio sample format");
            return -1;
        }
        if (f->samples < 0) {
            ed_err_fmt("invalid audio frame");
            return -1;
        }
        int32_t ch32 = f->layout.channels;
        if (ch32 <= 0) {
            ed_err_fmt("invalid audio channel layout");
            return -1;
        }
        uint64_t ns = (uint64_t)(uint32_t)f->samples;
        uint64_t nch = (uint64_t)(uint32_t)ch32;
        uint64_t samples_channels = 0u;
        if (ed_mul_u64(ns, nch, &samples_channels) != 0) {
            ed_err_fmt("integer overflow");
            return -1;
        }
        uint64_t total_bytes = 0u;
        if (ed_mul_u64(samples_channels, 4u, &total_bytes) != 0) {
            ed_err_fmt("integer overflow");
            return -1;
        }
        uint64_t plane_bytes = 0u;
        if (ed_mul_u64(ns, (uint64_t)bpe, &plane_bytes) != 0) {
            ed_err_fmt("integer overflow");
            return -1;
        }
        int32_t st = f->stride[0];
        if (planar) {
            if (st < 0 || (uint64_t)st < plane_bytes) {
                ed_err_fmt("unexpected decoder plane");
                return -1;
            }
        } else {
            uint64_t packed_bytes = 0u;
            if (ed_mul_u64(plane_bytes, nch, &packed_bytes) != 0) {
                ed_err_fmt("integer overflow");
                return -1;
            }
            if (st < 0 || (uint64_t)st < packed_bytes) {
                ed_err_fmt("unexpected decoder plane");
                return -1;
            }
            if (f->data[0] == NULL) {
                ed_err_fmt("missing audio plane");
                return -1;
            }
        }
        if (ed_buf_reserve(&s->ev_buf, &s->ev_cap, (size_t)total_bytes) != 0) {
            ed_err_fmt("libav allocation failed");
            return -1;
        }
        s->ev_len = (size_t)total_bytes;
        s->plane_len[0] = (size_t)total_bytes;
        s->plane_off[0] = 0u;
        if (planar) {
            uint8_t **ext = (uint8_t **)f->extended;
            for (uint64_t c = 0; c < nch; c++) {
                uint8_t *src = (c < 8u) ? f->data[c] : (ext ? ext[c] : NULL);
                if (!src) {
                    ed_err_fmt("missing audio plane");
                    return -1;
                }
                for (uint64_t i = 0; i < ns; i++) {
                    float v = 0.0f;
                    ed_audio_sample(src + (size_t)i * (size_t)bpe, base, &v);
                    memcpy(s->ev_buf + (size_t)((i * nch + c) * 4u), &v, sizeof(v));
                }
            }
        } else {
            const uint8_t *src = f->data[0];
            for (uint64_t i = 0; i < ns; i++) {
                for (uint64_t c = 0; c < nch; c++) {
                    float v = 0.0f;
                    ed_audio_sample(src + (size_t)((i * nch + c) * (uint64_t)bpe), base, &v);
                    memcpy(s->ev_buf + (size_t)((i * nch + c) * 4u), &v, sizeof(v));
                }
            }
        }
    } else {
        ed_err_fmt("unsupported stream kind");
        return -1;
    }
    s->ev_valid = 1;
    return 0;
}
uint64_t ba_ed_av_session_open(const uint8_t *path, size_t path_len, uint32_t mode) {
    if (mode > 2u) {
        ed_err_fmt("invalid session mode");
        return 0u;
    }
    if (!path && path_len > 0u) {
        ed_err_fmt("non-UTF-8 media path");
        return 0u;
    }
    if (path_len > 0u && memchr(path, 0, path_len) != NULL) {
        ed_err_fmt("non-UTF-8 media path");
        return 0u;
    }
    char *cpath = ed_strdup_n(path ? (const char *)path : "", path_len);
    if (!cpath) {
        ed_err_fmt("libav allocation failed");
        return 0u;
    }
    if (mode == 0u) {
        if (!ed_path_is_abs(cpath)) {
            ed_err_fmt("movie path must be absolute");
            free(cpath);
            return 0u;
        }
    } else if (mode == 1u) {
        if (!ed_path_is_abs(cpath) || !ed_path_is_file(cpath)) {
            ed_err_fmt("expected an absolute movie file path");
            free(cpath);
            return 0u;
        }
    }
    EdAv *av = ed_av_get_or_load();
    if (!av) {
        free(cpath);
        return 0u;
    }
    EdOptions opts;
    memset(&opts, 0, sizeof(opts));
    const char *fw = (mode == 2u)
        ? "mp3,aac,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2"
        : "mov,mp4,m4a,3gp,3g2,mj2";
    int opts_ok = ed_opts_set(av, &opts, "protocol_whitelist", "file") == 0
        && ed_opts_set(av, &opts, "format_whitelist", fw) == 0;
    if (opts_ok && mode == 2u) {
        opts_ok = ed_opts_set(av, &opts, "advanced_editlist", "0") == 0
            && ed_opts_set(av, &opts, "ignore_editlist", "1") == 0;
    }
    if (!opts_ok) {
        ed_opts_free(av, &opts);
        free(cpath);
        return 0u;
    }
    EdFormat *fmt = NULL;
    int32_t rc = av->avformat_open_input(&fmt, cpath, NULL, &opts.dict);
    ed_opts_free(av, &opts);
    if (ed_check(av, rc) != 0) {
        free(cpath);
        return 0u;
    }
    if (!fmt) {
        ed_err_fmt("libav allocation failed");
        free(cpath);
        return 0u;
    }
    rc = av->avformat_find_stream_info(fmt, NULL);
    if (ed_check(av, rc) != 0) {
        av->avformat_close_input(&fmt);
        free(cpath);
        return 0u;
    }
    if (!fmt->streams) {
        ed_err_fmt("missing stream table");
        av->avformat_close_input(&fmt);
        free(cpath);
        return 0u;
    }
    EdSession *s = (EdSession *)calloc(1u, sizeof(EdSession));
    if (!s) {
        ed_err_fmt("libav allocation failed");
        av->avformat_close_input(&fmt);
        free(cpath);
        return 0u;
    }
    s->av = av;
    s->fmt = fmt;
    s->mode = (int)mode;
    s->active_dec = -1;
    s->pack_enabled = 1;
    s->pkt = av->av_packet_alloc();
    if (!s->pkt) {
        ed_err_fmt("libav allocation failed");
        ed_session_free(s);
        free(cpath);
        return 0u;
    }
    free(cpath);
    uint64_t id = ed_slot_add(ED_HK_SESSION, s);
    if (id == 0u) ed_session_free(s);
    return id;
}

int64_t ba_ed_av_session_stream_count(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int64_t v = s->fmt ? (int64_t)s->fmt->count : 0;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_stream_field(uint64_t h, uint64_t idx, uint32_t field, int64_t *out) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return -1;
    int32_t result = -1;
    if (!out) {
        ed_err_fmt("invalid out parameter");
        goto done;
    }
    EdStream *st = NULL;
    EdParams *p = NULL;
    if (ed_session_stream_at(s, idx, &st, &p) != 0) goto done;
    int64_t v = 0;
    switch (field) {
    case 0: v = st->index; break;
    case 1: v = p->kind; break;
    case 2: v = p->id; break;
    case 3: v = (int64_t)(uint64_t)p->tag; break;
    case 4: v = p->format; break;
    case 5: v = p->w; break;
    case 6: v = p->h; break;
    case 7: v = p->sar[0]; break;
    case 8: v = p->sar[1]; break;
    case 9: v = p->rate[0]; break;
    case 10: v = p->rate[1]; break;
    case 11: v = st->fps[0]; break;
    case 12: v = st->fps[1]; break;
    case 13: v = st->clock[0]; break;
    case 14: v = st->clock[1]; break;
    case 15: v = st->frames; break;
    case 16: v = st->duration; break;
    case 17: v = p->range; break;
    case 18: v = p->primaries; break;
    case 19: v = p->transfer; break;
    case 20: v = p->space; break;
    case 21: v = p->sample_rate; break;
    case 22: v = p->layout.channels; break;
    case 23: v = p->frame_size; break;
    case 24: v = p->priming; break;
    case 25: v = st->disposition; break;
    case 26: v = p->bitrate; break;
    case 27: v = st->start; break;
    default:
        ed_err_fmt("invalid stream field");
        goto done;
    }
    *out = v;
    result = 0;
done:
    ed_slot_release(slot);
    return result;
}

static int32_t ed_session_add_decoder_locked(EdSession *s, int64_t stream_index, int32_t threads) {
    if (stream_index < 0 || stream_index > (int64_t)INT32_MAX) {
        ed_err_fmt("invalid movie stream index");
        return -1;
    }
    if (!s->fmt || !s->fmt->streams) {
        ed_err_fmt("missing stream table");
        return -1;
    }
    EdStream *st = NULL;
    for (uint32_t i = 0; i < s->fmt->count; i++) {
        EdStream *cand = s->fmt->streams[i];
        if (cand && (int64_t)cand->index == stream_index) {
            st = cand;
            break;
        }
    }
    if (!st) {
        ed_err_fmt("invalid movie stream index");
        return -1;
    }
    size_t existing = 0;
    if (ed_session_find_dec(s, stream_index, &existing) == 0) {
        ed_err_fmt("duplicate decoder");
        return -1;
    }
    EdParams *p = st->params;
    if (!p) {
        ed_err_fmt("missing decoder parameters");
        return -1;
    }
    EdAv *av = s->av;
    const EdCodec *codec = av->avcodec_find_decoder(p->id);
    if (!codec) {
        ed_err_fmt("missing decoder");
        return -1;
    }
    void *ctx = av->avcodec_alloc_context3(codec);
    if (!ctx) {
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    int32_t rc = av->avcodec_parameters_to_context(ctx, p);
    if (ed_check(av, rc) != 0) {
        av->avcodec_free_context(&ctx);
        return -1;
    }
    int32_t use_threads = threads;
    if (use_threads <= 0) {
        if (p->kind == 0) {
            if (p->w < 0 || p->h < 0) {
                av->avcodec_free_context(&ctx);
                ed_err_fmt("out of range integral type conversion attempted");
                return -1;
            }
            uint64_t pixels = (uint64_t)(uint32_t)p->w * (uint64_t)(uint32_t)p->h;
            uint64_t divisor = pixels > 0u ? pixels : 1u;
            uint64_t memory = (32u << 20) / divisor;
            if (memory < 1u) memory = 1u;
            if (memory > 24u) memory = 24u;
            uint64_t avail = ed_available_parallelism();
            if (avail < 1u) avail = 1u;
            uint64_t workers = avail < memory ? avail : memory;
            if (workers > 10u) workers = 10u;
            use_threads = (int32_t)workers;
        } else {
            use_threads = 1;
        }
    }
    char tbuf[32];
    snprintf(tbuf, sizeof(tbuf), "%d", (int)use_threads);
    rc = av->av_opt_set(ctx, "threads", tbuf, 0);
    if (ed_check(av, rc) != 0) {
        av->avcodec_free_context(&ctx);
        return -1;
    }
    rc = av->av_opt_set(ctx, "err_detect", "explode", 0);
    if (ed_check(av, rc) != 0) {
        av->avcodec_free_context(&ctx);
        return -1;
    }
    /* For Ogg Vorbis in audio-ingest mode, apply Vorbis I first-packet discard
     * and EOS granulepos trimming in the caller so FFmpeg's oggdec does not
     * subtract the priming packet's duration twice from the final packet. */
    if (s->mode == 2 && p->id == 86021) {
        rc = av->av_opt_set(ctx, "flags2", "+skip_manual", 0);
        if (ed_check(av, rc) != 0) {
            av->avcodec_free_context(&ctx);
            return -1;
        }
    }
    rc = av->avcodec_open2(ctx, codec, NULL);
    if (ed_check(av, rc) != 0) {
        av->avcodec_free_context(&ctx);
        return -1;
    }
    EdFrame *frame = av->av_frame_alloc();
    if (!frame) {
        av->avcodec_free_context(&ctx);
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    if (s->dec_count == s->dec_cap) {
        size_t nc = s->dec_cap ? s->dec_cap * 2u : 4u;
        if (nc < s->dec_cap || nc > SIZE_MAX / sizeof(EdDec)) {
            av->av_frame_free(&frame);
            av->avcodec_free_context(&ctx);
            ed_err_fmt("integer overflow");
            return -1;
        }
        EdDec *nd = (EdDec *)realloc(s->decs, nc * sizeof(EdDec));
        if (!nd) {
            av->av_frame_free(&frame);
            av->avcodec_free_context(&ctx);
            ed_err_fmt("libav allocation failed");
            return -1;
        }
        s->decs = nd;
        s->dec_cap = nc;
    }
    EdDec *slot = &s->decs[s->dec_count];
    memset(slot, 0, sizeof(*slot));
    slot->stream_index = stream_index;
    slot->kind = p->kind;
    slot->ctx = ctx;
    slot->frame = frame;
    s->dec_count += 1u;
    return 0;
}

int32_t ba_ed_av_session_add_decoder(uint64_t h, int64_t stream_index, int32_t threads) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return -1;
    int32_t rc = ed_session_add_decoder_locked(s, stream_index, threads);
    ed_slot_release(slot);
    return rc;
}

int32_t ba_ed_av_session_set_pack(uint64_t h, int32_t enabled) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return -1;
    s->pack_enabled = enabled != 0 ? 1 : 0;
    ed_slot_release(slot);
    return 0;
}

static int ed_session_feed(EdSession *s, size_t di, EdPacket *p) {
    EdDec *d = &s->decs[di];
    EdAv *av = s->av;
    if (d->kind == 1) {
        if (p->size > 0 && p->data != NULL) {
            if (ed_buf_set(&s->last_pkt, &s->last_pkt_len, &s->last_pkt_cap,
                           p->data, (size_t)p->size) != 0) {
                ed_err_fmt("integer overflow");
                return -1;
            }
        } else {
            s->last_pkt_len = 0u;
        }
    }
    int32_t rc = av->avcodec_send_packet(d->ctx, p);
    if (ed_check(av, rc) != 0) return -1;
    s->pkt_live = 1;
    s->active_dec = (int)di;
    d->flushing = 0;
    return 0;
}

static int32_t ed_session_next_locked(EdSession *s) {
    s->ev_valid = 0;
    EdAv *av = s->av;
    for (;;) {
        if (s->active_dec >= 0) {
            size_t di = (size_t)s->active_dec;
            if (di >= s->dec_count) {
                ed_err_fmt("invalid decoder");
                return -1;
            }
            EdDec *d = &s->decs[di];
            int32_t rc = av->avcodec_receive_frame(d->ctx, d->frame);
            if (rc == ED_EOF || (!d->flushing && rc == ED_AGAIN)) {
                if (d->flushing) {
                    d->flushing = 0;
                    d->flush_done = 1;
                }
                if (s->pkt_live) {
                    av->av_packet_unref(s->pkt);
                    s->pkt_live = 0;
                }
                s->active_dec = -1;
                continue;
            }
            if (rc == ED_AGAIN && d->flushing) {
                ed_check(av, rc);
                return -1;
            }
            if (rc < 0) {
                ed_check(av, rc);
                return -1;
            }
            int er = ed_session_emit(s, d);
            av->av_frame_unref(d->frame);
            if (er != 0) return -1;
            return 1;
        }
        if (!s->demux_eof) {
            int32_t rc = av->av_read_frame(s->fmt, s->pkt);
            if (rc == ED_EOF) {
                s->demux_eof = 1;
            } else if (rc < 0) {
                ed_check(av, rc);
                return -1;
            } else {
                EdPacket *p = s->pkt;
                if (s->mode == 0) {
                    if (!(p->stream >= 0 && p->stream < 2 && (p->flags & 2) == 0
                          && p->dts == p->pts && p->size > 0)) {
                        ed_err_fmt("corrupt or reordered packet");
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    size_t di = 0;
                    if (ed_session_find_dec(s, (int64_t)p->stream, &di) != 0) {
                        ed_err_fmt("missing decoder");
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    if (ed_session_feed(s, di, p) != 0) {
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    continue;
                } else if (s->mode == 1) {
                    if (!(p->stream >= 0 && (uint32_t)p->stream < s->fmt->count)) {
                        ed_err_fmt("invalid movie stream index");
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    size_t di = 0;
                    if (ed_session_find_dec(s, (int64_t)p->stream, &di) != 0) {
                        av->av_packet_unref(s->pkt);
                        continue;
                    }
                    if (!((p->flags & 2) == 0 && p->size > 0 && p->data != NULL)) {
                        ed_err_fmt("corrupt video packet");
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    if (ed_session_feed(s, di, p) != 0) {
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    continue;
                } else {
                    size_t di = 0;
                    if (ed_session_find_dec(s, (int64_t)p->stream, &di) != 0) {
                        av->av_packet_unref(s->pkt);
                        continue;
                    }
                    if (p->size < 0) {
                        ed_err_fmt("corrupt audio packet");
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    if (ed_session_feed(s, di, p) != 0) {
                        av->av_packet_unref(s->pkt);
                        return -1;
                    }
                    continue;
                }
            }
        }
        if (s->flush_idx < s->dec_count) {
            EdDec *d = &s->decs[s->flush_idx];
            if (d->flush_done) {
                s->flush_idx += 1u;
                continue;
            }
            if (!d->flush_started) {
                int32_t rc = av->avcodec_send_packet(d->ctx, NULL);
                if (ed_check(av, rc) != 0) return -1;
                d->flush_started = 1;
                d->flushing = 1;
                s->active_dec = (int)s->flush_idx;
                continue;
            }
            ed_err_fmt("decoder flush stalled");
            return -1;
        }
        if (s->active_dec >= 0) continue;
        return 0;
    }
}

int32_t ba_ed_av_session_next(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return -1;
    int32_t rc = ed_session_next_locked(s);
    ed_slot_release(slot);
    return rc;
}

int64_t ba_ed_av_session_event_stream(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int64_t v = s->ev_stream;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_kind(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_kind;
    ed_slot_release(slot);
    return v;
}

int64_t ba_ed_av_session_event_pts(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int64_t v = s->ev_pts;
    ed_slot_release(slot);
    return v;
}

int64_t ba_ed_av_session_event_dts(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int64_t v = s->ev_dts;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_w(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_w;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_h(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_h;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_samples(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_samples;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_format(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_format;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_sample_rate(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_sample_rate;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_channels(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_channels;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_flags(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_flags;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_range(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_range;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_primaries(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_primaries;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_transfer(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_transfer;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_space(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_space;
    ed_slot_release(slot);
    return v;
}

int32_t ba_ed_av_session_event_decode_errors(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0;
    int32_t v = s->ev_decode_errors;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_session_event_len(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0u;
    uint64_t v = (uint64_t)s->ev_len;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_session_event_copy(uint64_t h, uint8_t *dst, size_t dst_len) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0u;
    uint64_t v = ed_copy_out((const char *)s->ev_buf, s->ev_len, dst, dst_len);
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_session_event_plane_len(uint64_t h, uint32_t idx) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0u;
    uint64_t v = idx < 3u ? (uint64_t)s->plane_len[idx] : 0u;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_session_event_plane_offset(uint64_t h, uint32_t idx) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0u;
    uint64_t v = idx < 3u ? (uint64_t)s->plane_off[idx] : 0u;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_session_last_pkt_len(uint64_t h) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0u;
    uint64_t v = (uint64_t)s->last_pkt_len;
    ed_slot_release(slot);
    return v;
}

uint64_t ba_ed_av_session_last_pkt_copy(uint64_t h, uint8_t *dst, size_t dst_len) {
    EdSession *s = NULL;
    EdSlot *slot = NULL;
    if (ed_slot_acquire(h, ED_HK_SESSION, (void **)&s, &slot) != 0) return 0u;
    uint64_t v = ed_copy_out((const char *)s->last_pkt, s->last_pkt_len, dst, dst_len);
    ed_slot_release(slot);
    return v;
}

void ba_ed_av_session_close(uint64_t h) {
    ed_slot_close(h, ED_HK_SESSION);
}

// ---- library loading and thread-local error exports ----

int32_t ba_ed_av_load(const uint8_t *path, size_t path_len) {
    if (!path && path_len > 0u) {
        ed_err_fmt("non-UTF-8 media path");
        return -1;
    }
    if (path_len > 0u && memchr(path, 0, path_len) != NULL) {
        ed_err_fmt("non-UTF-8 media path");
        return -1;
    }
    char *c = ed_strdup_n(path ? (const char *)path : "", path_len);
    if (!c) {
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    ed_lock();
    int32_t rc = 0;
    if (!g_loaded) rc = ed_do_load_locked(c);
    ed_unlock();
    free(c);
    return rc;
}

int32_t ba_ed_av_load_auto(void) {
    ed_lock();
    int32_t rc = ed_do_load_auto_locked();
    ed_unlock();
    return rc;
}

int32_t ba_ed_av_is_loaded(void) {
    ed_lock();
    int loaded = g_loaded;
    ed_unlock();
    return loaded ? 1 : 0;
}

int32_t ba_ed_av_register_dir(const uint8_t *dir, size_t dir_len) {
    if (!dir && dir_len > 0u) return 0;
    if (dir_len > 0u && memchr(dir, 0, dir_len) != NULL) return 0;
    char *c = ed_strdup_n(dir ? (const char *)dir : "", dir_len);
    if (!c) {
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    if (!ed_path_is_abs(c)) {
        free(c);
        return 0;
    }
    ed_lock();
    for (size_t i = 0; i < g_extra_count; i++) {
        if (strcmp(g_extra_dirs[i], c) == 0) {
            ed_unlock();
            free(c);
            return 0;
        }
    }
    if (g_extra_count == g_extra_cap) {
        size_t nc = g_extra_cap ? g_extra_cap * 2u : 4u;
        if (nc < g_extra_cap || nc > SIZE_MAX / sizeof(char *)) {
            ed_unlock();
            free(c);
            ed_err_fmt("integer overflow");
            return -1;
        }
        char **nb = (char **)realloc(g_extra_dirs, nc * sizeof(char *));
        if (!nb) {
            ed_unlock();
            free(c);
            ed_err_fmt("libav allocation failed");
            return -1;
        }
        g_extra_dirs = nb;
        g_extra_cap = nc;
    }
    g_extra_dirs[g_extra_count] = c;
    g_extra_count += 1u;
    ed_unlock();
    return 0;
}

uint64_t ba_ed_av_extra_dir_count(void) {
    ed_lock();
    uint64_t n = (uint64_t)g_extra_count;
    ed_unlock();
    return n;
}

uint64_t ba_ed_av_extra_dir_len(uint64_t idx) {
    ed_lock();
    uint64_t n = 0u;
    if (idx < (uint64_t)g_extra_count) {
        n = (uint64_t)strlen(g_extra_dirs[idx]);
    }
    ed_unlock();
    return n;
}

uint64_t ba_ed_av_extra_dir_copy(uint64_t idx, uint8_t *dst, size_t dst_len) {
    ed_lock();
    uint64_t copied = 0u;
    if (idx < (uint64_t)g_extra_count && dst && dst_len > 0u) {
        const char *src = g_extra_dirs[idx];
        size_t len = strlen(src);
        size_t n = len < dst_len ? len : dst_len;
        if (n > 0u) memcpy(dst, src, n);
        copied = (uint64_t)n;
    }
    ed_unlock();
    return copied;
}

uint64_t ba_ed_av_identity_len(void) {
    ed_lock();
    uint64_t n = (g_loaded && g_av.identity) ? (uint64_t)strlen(g_av.identity) : 0u;
    ed_unlock();
    return n;
}

uint64_t ba_ed_av_identity_copy(uint8_t *dst, size_t dst_len) {
    ed_lock();
    uint64_t copied = 0u;
    if (g_loaded && g_av.identity && dst && dst_len > 0u) {
        copied = ed_copy_out(g_av.identity, strlen(g_av.identity), dst, dst_len);
    }
    ed_unlock();
    return copied;
}

uint64_t ba_ed_av_loaded_path_len(void) {
    ed_lock();
    uint64_t n = (g_loaded && g_av.path) ? (uint64_t)strlen(g_av.path) : 0u;
    ed_unlock();
    return n;
}

uint64_t ba_ed_av_loaded_path_copy(uint8_t *dst, size_t dst_len) {
    ed_lock();
    uint64_t copied = 0u;
    if (g_loaded && g_av.path && dst && dst_len > 0u) {
        copied = ed_copy_out(g_av.path, strlen(g_av.path), dst, dst_len);
    }
    ed_unlock();
    return copied;
}

int32_t ba_ed_av_fill_bundle_error(const uint8_t *path, size_t path_len) {
    if (!path && path_len > 0u) {
        ed_err_fmt("non-UTF-8 media path");
        return -1;
    }
    char *c = ed_strdup_n(path ? (const char *)path : "", path_len);
    if (!c) {
        ed_err_fmt("libav allocation failed");
        return -1;
    }
    ed_err_bundle(c);
    free(c);
    return 0;
}

uint64_t ba_ed_av_err_len(void) {
    EdTls *t = ed_err_tls_get();
    if (!t) return (uint64_t)g_err_fallback_len;
    return (uint64_t)t->len;
}

uint64_t ba_ed_av_err_copy(uint8_t *dst, size_t dst_len) {
    if (!dst || dst_len == 0u) return 0u;
    EdTls *t = ed_err_tls_get();
    if (!t) {
        if (g_err_fallback_len == 0u) return 0u;
        size_t n = g_err_fallback_len < dst_len ? g_err_fallback_len : dst_len;
        memcpy(dst, g_err_fallback, n);
        return (uint64_t)n;
    }
    if (t->len == 0u || !t->buf) return 0u;
    size_t n = t->len < dst_len ? t->len : dst_len;
    memcpy(dst, t->buf, n);
    return (uint64_t)n;
}

// ---- compatibility aliases for the descriptive primitive names ----

uint64_t ba_ed_av_extra_dir_get(uint64_t idx, uint8_t *dst, size_t dst_len) {
    return ba_ed_av_extra_dir_copy(idx, dst, dst_len);
}

int32_t ba_ed_av_aenc_send_pcm_f32_interleaved(uint64_t h, int64_t block_index,
                                                const float *pcm, size_t pcm_len) {
    return ba_ed_av_aenc_send_pcm(h, block_index, pcm, pcm_len);
}

int32_t ba_ed_av_session_next_frame(uint64_t h) {
    return ba_ed_av_session_next(h);
}
