/* Portable C11 runtime primitives for pure-Blood ba-daemon, shared once across
 * Linux x86-64, macOS arm64, and Windows x64. Zero daemon business logic.
 * OS-specific syscalls live in os_posix.c and os_win32.c. */

#include "os_rt_internal.h"

/* =========================================================================
 * 1. Thread-local return buffer, dlerror buffer, and errno
 * ========================================================================= */

static _Thread_local int g_last_errno = 0;
static _Thread_local ba_tls_buf_t *g_tls_ptr = NULL;

void ba_os_set_errno(int err) {
    g_last_errno = err;
}

static void os_tls_free_buf(void *raw) {
    ba_tls_buf_t *t = (ba_tls_buf_t *)raw;
    g_tls_ptr = NULL;
    if (!t) {
        return;
    }
    free(t->data);
    free(t->dlerr);
    free(t);
}

#if defined(_WIN32)
static INIT_ONCE g_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD g_tls_fls = FLS_OUT_OF_INDEXES;

static VOID WINAPI os_tls_fls_destroy(PVOID raw) {
    os_tls_free_buf(raw);
}

static BOOL CALLBACK os_tls_init_key(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    g_tls_fls = FlsAlloc(os_tls_fls_destroy);
    return g_tls_fls != FLS_OUT_OF_INDEXES ? TRUE : FALSE;
}

static int os_tls_register(ba_tls_buf_t *t) {
    if (!InitOnceExecuteOnce(&g_tls_once, os_tls_init_key, NULL, NULL)) {
        return -1;
    }
    return FlsSetValue(g_tls_fls, t) ? 0 : -1;
}
#else
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_tls_key;

static void os_tls_init_key(void) {
    (void)pthread_key_create(&g_tls_key, os_tls_free_buf);
}

static int os_tls_register(ba_tls_buf_t *t) {
    (void)pthread_once(&g_tls_once, os_tls_init_key);
    return pthread_setspecific(g_tls_key, t) == 0 ? 0 : -1;
}
#endif

ba_tls_buf_t *ba_os_tls_get(int create) {
    if (g_tls_ptr) {
        return g_tls_ptr;
    }
    if (!create) {
        return NULL;
    }
    ba_tls_buf_t *t = (ba_tls_buf_t *)calloc(1, sizeof(ba_tls_buf_t));
    if (!t) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    if (os_tls_register(t) != 0) {
        free(t);
        g_last_errno = ENOMEM;
        return NULL;
    }
    g_tls_ptr = t;
    return t;
}

int ba_os_tls_set(
    const uint8_t *ptr,
    size_t len,
    uint32_t tag,
    uint64_t id,
    uint64_t aux
) {
    ba_tls_buf_t *t = ba_os_tls_get(1);
    if (!t) {
        return -1;
    }
    if (len > t->cap) {
        size_t next_cap = t->cap == 0 ? 64 : t->cap;
        while (next_cap < len) {
            if (next_cap > SIZE_MAX / 2) {
                next_cap = len;
                break;
            }
            next_cap *= 2;
        }
        uint8_t *grown = (uint8_t *)realloc(t->data, next_cap);
        if (!grown) {
            g_last_errno = ENOMEM;
            return -1;
        }
        t->data = grown;
        t->cap = next_cap;
    }
    if (len > 0 && ptr) {
        memcpy(t->data, ptr, len);
    }
    t->len = len;
    t->tag = tag;
    t->id = id;
    t->aux = aux;
    return 0;
}

int ba_os_tls_adopt(
    uint8_t *owned,
    size_t len,
    uint32_t tag,
    uint64_t id,
    uint64_t aux
) {
    ba_tls_buf_t *t = ba_os_tls_get(1);
    if (!t) {
        free(owned);
        return -1;
    }
    free(t->data);
    t->data = owned;
    t->len = len;
    t->cap = owned ? len : 0;
    t->tag = tag;
    t->id = id;
    t->aux = aux;
    return 0;
}

void ba_os_tls_save_dlerr(const char *msg) {
    ba_tls_buf_t *t = ba_os_tls_get(msg != NULL);
    if (!t) {
        return;
    }
    free(t->dlerr);
    t->dlerr = NULL;
    t->dlerr_len = 0;
    if (msg) {
        size_t n = strlen(msg);
        char *copy = (char *)malloc(n + 1);
        if (copy) {
            memcpy(copy, msg, n + 1);
            t->dlerr = copy;
            t->dlerr_len = n;
        }
    }
}

uint64_t ba_os_tls_len(void) {
    ba_tls_buf_t *t = ba_os_tls_get(0);
    return t ? (uint64_t)t->len : 0;
}

uint64_t ba_os_tls_copy(uint8_t *dst, size_t dst_len) {
    ba_tls_buf_t *t = ba_os_tls_get(0);
    if (!t || !dst || dst_len == 0 || t->len == 0) {
        return 0;
    }
    size_t n = t->len < dst_len ? t->len : dst_len;
    memcpy(dst, t->data, n);
    return (uint64_t)n;
}

uint32_t ba_os_tls_tag(void) {
    ba_tls_buf_t *t = ba_os_tls_get(0);
    return t ? t->tag : 0;
}

uint64_t ba_os_tls_id(void) {
    ba_tls_buf_t *t = ba_os_tls_get(0);
    return t ? t->id : 0;
}

uint64_t ba_os_tls_aux(void) {
    ba_tls_buf_t *t = ba_os_tls_get(0);
    return t ? t->aux : 0;
}

int32_t ba_os_last_errno(void) {
    return (int32_t)g_last_errno;
}

/* =========================================================================
 * 2. Small portable helpers (cstring dup, BSL1 string-list decoder)
 * ========================================================================= */

char *ba_os_dup_cstr(const uint8_t *s, size_t len, int allow_empty) {
    if (len == 0) {
        if (!allow_empty) {
            g_last_errno = EINVAL;
            return NULL;
        }
        char *empty = (char *)malloc(1);
        if (!empty) {
            g_last_errno = ENOMEM;
            return NULL;
        }
        empty[0] = '\0';
        return empty;
    }
    if (!s || memchr(s, '\0', len) != NULL) {
        g_last_errno = EINVAL;
        return NULL;
    }
    if (len == SIZE_MAX) {
        g_last_errno = ENAMETOOLONG;
        return NULL;
    }
    char *copy = (char *)malloc(len + 1);
    if (!copy) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    memcpy(copy, s, len);
    copy[len] = '\0';
    return copy;
}

void ba_os_free_strv(char **v, size_t n) {
    if (!v) {
        return;
    }
    for (size_t i = 0; i < n; i++) {
        free(v[i]);
    }
    free(v);
}

char **ba_os_parse_bsl_cstrs(const uint8_t *bsl, size_t bsl_len, size_t *out_count) {
    *out_count = 0;
    if (bsl_len == 0) {
        char **empty = (char **)calloc(1, sizeof(char *));
        if (!empty) {
            g_last_errno = ENOMEM;
        }
        return empty;
    }
    if (!bsl || bsl_len < 4) {
        g_last_errno = EINVAL;
        return NULL;
    }
    uint32_t count = os_get_u32_le(bsl);
    if ((size_t)count > (bsl_len - 4) / 4) {
        g_last_errno = EINVAL;
        return NULL;
    }
    char **arr = (char **)calloc((size_t)count + 1, sizeof(char *));
    if (!arr) {
        g_last_errno = ENOMEM;
        return NULL;
    }
    size_t pos = 4;
    for (uint32_t i = 0; i < count; i++) {
        if (pos + 4 > bsl_len) {
            ba_os_free_strv(arr, i);
            g_last_errno = EINVAL;
            return NULL;
        }
        uint32_t n = os_get_u32_le(bsl + pos);
        pos += 4;
        if ((size_t)n > bsl_len - pos) {
            ba_os_free_strv(arr, i);
            g_last_errno = EINVAL;
            return NULL;
        }
        char *s = ba_os_dup_cstr(bsl + pos, (size_t)n, 1);
        if (!s) {
            ba_os_free_strv(arr, i);
            return NULL;
        }
        arr[i] = s;
        pos += (size_t)n;
    }
    arr[count] = NULL;
    *out_count = (size_t)count;
    return arr;
}
/* =========================================================================
 * 3. Global atomic slots (64 slots)
 * ========================================================================= */

static _Atomic uint64_t g_slots[BA_OS_GLOBAL_SLOTS];

void ba_os_global_set(uint32_t slot, uint64_t val) {
    if (slot < BA_OS_GLOBAL_SLOTS) {
        atomic_store_explicit(&g_slots[slot], val, memory_order_seq_cst);
    }
}

uint64_t ba_os_global_get(uint32_t slot) {
    if (slot < BA_OS_GLOBAL_SLOTS) {
        return atomic_load_explicit(&g_slots[slot], memory_order_seq_cst);
    }
    return 0;
}


static _Atomic uint64_t g_thread_entry = 0;

void ba_os_set_thread_entry(uint64_t fn_addr) {
    atomic_store_explicit(&g_thread_entry, fn_addr, memory_order_seq_cst);
}

uint64_t ba_os_get_thread_entry(void) {
    return atomic_load_explicit(&g_thread_entry, memory_order_seq_cst);
}

/* =========================================================================
 * 5. Atomics (u64 and refcounted u32 for cancel_ptr)
 * ========================================================================= */

typedef struct ba_atomic64 {
    _Atomic uint64_t v;
} ba_atomic64_t;

uint64_t ba_os_atomic_new(uint64_t init) {
    ba_atomic64_t *a = (ba_atomic64_t *)malloc(sizeof(ba_atomic64_t));
    if (!a) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&a->v, init);
    return (uint64_t)(uintptr_t)a;
}

uint64_t ba_os_atomic_load(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_load_explicit(&a->v, memory_order_seq_cst);
}

void ba_os_atomic_store(uint64_t h, uint64_t val) {
    if (!h) {
        return;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    atomic_store_explicit(&a->v, val, memory_order_seq_cst);
}

uint64_t ba_os_atomic_add(uint64_t h, uint64_t delta) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_fetch_add_explicit(&a->v, delta, memory_order_seq_cst);
}

uint64_t ba_os_atomic_sub(uint64_t h, uint64_t delta) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_fetch_sub_explicit(&a->v, delta, memory_order_seq_cst);
}

int32_t ba_os_atomic_cas(uint64_t h, uint64_t expected, uint64_t desired) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    uint64_t exp = expected;
    return atomic_compare_exchange_strong_explicit(
        &a->v, &exp, desired, memory_order_seq_cst, memory_order_seq_cst
    ) ? 1 : 0;
}

uint64_t ba_os_atomic_swap(uint64_t h, uint64_t desired) {
    if (!h) {
        return 0;
    }
    ba_atomic64_t *a = (ba_atomic64_t *)(uintptr_t)h;
    return atomic_exchange_explicit(&a->v, desired, memory_order_seq_cst);
}

void ba_os_atomic_free(uint64_t h) {
    if (h) {
        free((void *)(uintptr_t)h);
    }
}

typedef struct ba_atomic32 {
    _Atomic uint64_t refs;
    _Atomic uint32_t v;
} ba_atomic32_t;

uint64_t ba_os_atomic32_new(uint32_t init) {
    ba_atomic32_t *a = (ba_atomic32_t *)malloc(sizeof(ba_atomic32_t));
    if (!a) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&a->refs, 1);
    atomic_init(&a->v, init);
    return (uint64_t)(uintptr_t)a;
}

uint64_t ba_os_atomic32_ptr(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    return (uint64_t)(uintptr_t)&a->v;
}

uint32_t ba_os_atomic32_load(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    return atomic_load_explicit(&a->v, memory_order_seq_cst);
}

void ba_os_atomic32_store(uint64_t h, uint32_t val) {
    if (!h) {
        return;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    atomic_store_explicit(&a->v, val, memory_order_seq_cst);
}

void ba_os_atomic32_retain(uint64_t h) {
    if (!h) {
        return;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    (void)atomic_fetch_add_explicit(&a->refs, 1, memory_order_relaxed);
}

void ba_os_atomic32_release(uint64_t h) {
    if (!h) {
        return;
    }
    ba_atomic32_t *a = (ba_atomic32_t *)(uintptr_t)h;
    if (atomic_fetch_sub_explicit(&a->refs, 1, memory_order_acq_rel) == 1) {
        free(a);
    }
}

/* =========================================================================
 * 6. Mutex & Condvar (monotonic, over ba_mtx_t / ba_cond_t)
 * ========================================================================= */
uint64_t ba_os_mutex_new(void) {
    ba_mtx_t *m = (ba_mtx_t *)malloc(sizeof(ba_mtx_t));
    if (!m) {
        g_last_errno = ENOMEM;
        return 0;
    }
    int rc = ba_mtx_init(m);
    if (rc != 0) {
        free(m);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)m;
}

void ba_os_mutex_lock(uint64_t h) {
    if (h) {
        ba_mtx_lock((ba_mtx_t *)(uintptr_t)h);
    }
}

void ba_os_mutex_unlock(uint64_t h) {
    if (h) {
        ba_mtx_unlock((ba_mtx_t *)(uintptr_t)h);
    }
}

void ba_os_mutex_free(uint64_t h) {
    if (h) {
        ba_mtx_t *m = (ba_mtx_t *)(uintptr_t)h;
        ba_mtx_destroy(m);
        free(m);
    }
}

uint64_t ba_os_cond_new(void) {
    ba_cond_t *c = (ba_cond_t *)malloc(sizeof(ba_cond_t));
    if (!c) {
        g_last_errno = ENOMEM;
        return 0;
    }
    int rc = ba_cond_init_mono(c);
    if (rc != 0) {
        free(c);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)c;
}

int32_t ba_os_cond_timedwait_ms(uint64_t c, uint64_t m, uint64_t ms) {
    if (!c || !m) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint64_t ns = ms > (UINT64_MAX / 1000000ULL) ? UINT64_MAX : ms * 1000000ULL;
    int rc = ba_cond_timedwait_rel_ns(
        (ba_cond_t *)(uintptr_t)c,
        (ba_mtx_t *)(uintptr_t)m,
        ns
    );
    if (rc == 0) {
        return 0;
    }
    if (rc == ETIMEDOUT) {
        return 1;
    }
    g_last_errno = rc;
    return -1;
}

void ba_os_cond_broadcast(uint64_t c) {
    if (c) {
        ba_cond_broadcast((ba_cond_t *)(uintptr_t)c);
    }
}

void ba_os_cond_free(uint64_t c) {
    if (c) {
        ba_cond_t *cv = (ba_cond_t *)(uintptr_t)c;
        ba_cond_destroy(cv);
        free(cv);
    }
}

/* =========================================================================
 * 7. Refcounted MPMC FIFO Channel
 * ========================================================================= */

typedef struct ba_chan_node {
    struct ba_chan_node *next;
    uint32_t tag;
    uint64_t id;
    uint64_t aux;
    uint8_t *data;
    size_t len;
} ba_chan_node_t;

typedef struct ba_chan {
    _Atomic uint64_t refs;
    ba_mtx_t mtx;
    ba_cond_t cv;
    ba_chan_node_t *head;
    ba_chan_node_t *tail;
    uint64_t count;
    int closed;
} ba_chan_t;

uint64_t ba_os_chan_new(void) {
    ba_chan_t *ch = (ba_chan_t *)calloc(1, sizeof(ba_chan_t));
    if (!ch) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&ch->refs, 1);
    int rc = ba_mtx_init(&ch->mtx);
    if (rc != 0) {
        free(ch);
        g_last_errno = rc;
        return 0;
    }
    rc = ba_cond_init_mono(&ch->cv);
    if (rc != 0) {
        ba_mtx_destroy(&ch->mtx);
        free(ch);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)ch;
}

void ba_os_chan_retain(uint64_t h) {
    if (!h) {
        return;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    (void)atomic_fetch_add_explicit(&ch->refs, 1, memory_order_relaxed);
}

void ba_os_chan_release(uint64_t h) {
    if (!h) {
        return;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    if (atomic_fetch_sub_explicit(&ch->refs, 1, memory_order_acq_rel) == 1) {
        ba_chan_node_t *cur = ch->head;
        while (cur) {
            ba_chan_node_t *next = cur->next;
            free(cur->data);
            free(cur);
            cur = next;
        }
        ba_cond_destroy(&ch->cv);
        ba_mtx_destroy(&ch->mtx);
        free(ch);
    }
}

void ba_os_chan_close(uint64_t h) {
    if (!h) {
        return;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    ba_mtx_lock(&ch->mtx);
    ch->closed = 1;
    ba_cond_broadcast(&ch->cv);
    ba_mtx_unlock(&ch->mtx);
}

int32_t ba_os_chan_is_closed(uint64_t h) {
    if (!h) {
        return 1;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    ba_mtx_lock(&ch->mtx);
    int closed = ch->closed;
    ba_mtx_unlock(&ch->mtx);
    return closed ? 1 : 0;
}

uint64_t ba_os_chan_len(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    ba_mtx_lock(&ch->mtx);
    uint64_t n = ch->count;
    ba_mtx_unlock(&ch->mtx);
    return n;
}

int32_t ba_os_chan_send(
    uint64_t h,
    uint32_t tag,
    uint64_t id,
    uint64_t aux,
    const uint8_t *ptr,
    size_t len
) {
    if (!h || (len > 0 && !ptr)) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_chan_node_t *node = (ba_chan_node_t *)malloc(sizeof(ba_chan_node_t));
    if (!node) {
        g_last_errno = ENOMEM;
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            free(node);
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(copy, ptr, len);
    }
    node->next = NULL;
    node->tag = tag;
    node->id = id;
    node->aux = aux;
    node->data = copy;
    node->len = len;

    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    ba_mtx_lock(&ch->mtx);
    if (ch->closed) {
        ba_mtx_unlock(&ch->mtx);
        free(copy);
        free(node);
        return 1;
    }
    if (ch->tail) {
        ch->tail->next = node;
    } else {
        ch->head = node;
    }
    ch->tail = node;
    ch->count++;
    ba_cond_signal(&ch->cv);
    ba_mtx_unlock(&ch->mtx);
    return 0;
}

static int32_t os_chan_pop_locked(ba_chan_t *ch) {
    ba_chan_node_t *node = ch->head;
    ch->head = node->next;
    if (!ch->head) {
        ch->tail = NULL;
    }
    ch->count--;
    ba_mtx_unlock(&ch->mtx);

    int rc = ba_os_tls_adopt(node->data, node->len, node->tag, node->id, node->aux);
    free(node);
    return rc == 0 ? 0 : -1;
}

int32_t ba_os_chan_try_recv(uint64_t h) {
    if (!h) {
        return 2;
    }
    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    ba_mtx_lock(&ch->mtx);
    if (ch->head) {
        return os_chan_pop_locked(ch);
    }
    int closed = ch->closed;
    ba_mtx_unlock(&ch->mtx);
    return closed ? 2 : 1;
}

int32_t ba_os_chan_recv_timeout_ms(uint64_t h, int64_t ms) {
    if (!h) {
        return 2;
    }
    if (ms == 0) {
        return ba_os_chan_try_recv(h);
    }
    uint64_t deadline_ns = 0;
    if (ms > 0) {
        uint64_t now = ba_os_monotonic_ns();
        uint64_t dur = (uint64_t)ms;
        uint64_t dur_ns = dur > (UINT64_MAX / 1000000ULL) ? UINT64_MAX : dur * 1000000ULL;
        deadline_ns = (UINT64_MAX - now < dur_ns) ? UINT64_MAX : now + dur_ns;
    }

    ba_chan_t *ch = (ba_chan_t *)(uintptr_t)h;
    ba_mtx_lock(&ch->mtx);
    while (!ch->head) {
        if (ch->closed) {
            ba_mtx_unlock(&ch->mtx);
            return 2;
        }
        if (ms < 0) {
            ba_cond_wait(&ch->cv, &ch->mtx);
        } else {
            uint64_t now = ba_os_monotonic_ns();
            if (now >= deadline_ns) {
                ba_mtx_unlock(&ch->mtx);
                return 1;
            }
            int rc = ba_cond_timedwait_rel_ns(&ch->cv, &ch->mtx, deadline_ns - now);
            if (rc == ETIMEDOUT) {
                if (ch->head) {
                    break;
                }
                int closed = ch->closed;
                ba_mtx_unlock(&ch->mtx);
                return closed ? 2 : 1;
            }
        }
    }
    return os_chan_pop_locked(ch);
}

/* =========================================================================
 * 8. Mutex-protected Byte Box
 * ========================================================================= */

typedef struct ba_box {
    _Atomic uint64_t refs;
    ba_mtx_t mtx;
    uint8_t *data;
    size_t len;
} ba_box_t;

uint64_t ba_os_box_new(void) {
    ba_box_t *b = (ba_box_t *)calloc(1, sizeof(ba_box_t));
    if (!b) {
        g_last_errno = ENOMEM;
        return 0;
    }
    atomic_init(&b->refs, 1);
    int rc = ba_mtx_init(&b->mtx);
    if (rc != 0) {
        free(b);
        g_last_errno = rc;
        return 0;
    }
    return (uint64_t)(uintptr_t)b;
}

void ba_os_box_retain(uint64_t h) {
    if (!h) {
        return;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    (void)atomic_fetch_add_explicit(&b->refs, 1, memory_order_relaxed);
}

void ba_os_box_release(uint64_t h) {
    if (!h) {
        return;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    if (atomic_fetch_sub_explicit(&b->refs, 1, memory_order_acq_rel) == 1) {
        free(b->data);
        ba_mtx_destroy(&b->mtx);
        free(b);
    }
}

int32_t ba_os_box_set(uint64_t h, const uint8_t *ptr, size_t len) {
    if (!h || (len > 0 && !ptr)) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(copy, ptr, len);
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    ba_mtx_lock(&b->mtx);
    uint8_t *old = b->data;
    b->data = copy;
    b->len = len;
    ba_mtx_unlock(&b->mtx);
    free(old);
    return 0;
}

int64_t ba_os_box_get(uint64_t h) {
    if (!h) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    ba_mtx_lock(&b->mtx);
    size_t len = b->len;
    int rc = ba_os_tls_set(b->data, len, 0, 0, 0);
    ba_mtx_unlock(&b->mtx);
    if (rc != 0 || len > (size_t)INT64_MAX) {
        return -1;
    }
    return (int64_t)len;
}

uint64_t ba_os_box_len(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_box_t *b = (ba_box_t *)(uintptr_t)h;
    ba_mtx_lock(&b->mtx);
    uint64_t n = (uint64_t)b->len;
    ba_mtx_unlock(&b->mtx);
    return n;
}

/* =========================================================================
 * 9. Mutex-protected Key-Value Map (open addressing, dynamic, no cap)
 * ========================================================================= */

#define BA_KV_EMPTY 0u
#define BA_KV_LIVE  1u
#define BA_KV_TOMB  2u

typedef struct ba_kv_slot {
    uint64_t hash;
    uint8_t *key;
    size_t klen;
    uint8_t *val;
    size_t vlen;
    uint8_t state;
} ba_kv_slot_t;

typedef struct ba_kv {
    ba_mtx_t mtx;
    ba_kv_slot_t *slots;
    size_t cap;
    size_t len;
    size_t tombs;
    uint64_t seed;
} ba_kv_t;

static uint64_t os_kv_hash(uint64_t seed, const uint8_t *k, size_t klen) {
    uint64_t h = 14695981039346656037ULL ^ seed;
    for (size_t i = 0; i < klen; i++) {
        h ^= (uint64_t)k[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

static int os_kv_key_eq(const ba_kv_slot_t *s, uint64_t hash, const uint8_t *k, size_t klen) {
    if (s->hash != hash || s->klen != klen) {
        return 0;
    }
    if (klen == 0) {
        return 1;
    }
    return memcmp(s->key, k, klen) == 0;
}

static int os_kv_rehash(ba_kv_t *kv, size_t new_cap) {
    if (new_cap < 16) {
        new_cap = 16;
    }
    if (new_cap > SIZE_MAX / sizeof(ba_kv_slot_t)) {
        g_last_errno = ENOMEM;
        return -1;
    }
    ba_kv_slot_t *ns = (ba_kv_slot_t *)calloc(new_cap, sizeof(ba_kv_slot_t));
    if (!ns) {
        g_last_errno = ENOMEM;
        return -1;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state != BA_KV_LIVE) {
            continue;
        }
        size_t idx = (size_t)kv->slots[i].hash & mask;
        while (ns[idx].state == BA_KV_LIVE) {
            idx = (idx + 1) & mask;
        }
        ns[idx] = kv->slots[i];
    }
    free(kv->slots);
    kv->slots = ns;
    kv->cap = new_cap;
    kv->tombs = 0;
    return 0;
}

uint64_t ba_os_kv_new(void) {
    ba_kv_t *kv = (ba_kv_t *)calloc(1, sizeof(ba_kv_t));
    if (!kv) {
        g_last_errno = ENOMEM;
        return 0;
    }
    int rc = ba_mtx_init(&kv->mtx);
    if (rc != 0) {
        free(kv);
        g_last_errno = rc;
        return 0;
    }
    kv->seed = os_platform_random_u64();
    return (uint64_t)(uintptr_t)kv;
}

void ba_os_kv_clear(uint64_t h) {
    if (!h) {
        return;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    ba_mtx_lock(&kv->mtx);
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state == BA_KV_LIVE) {
            free(kv->slots[i].key);
            free(kv->slots[i].val);
        }
        kv->slots[i].key = NULL;
        kv->slots[i].val = NULL;
        kv->slots[i].klen = 0;
        kv->slots[i].vlen = 0;
        kv->slots[i].state = BA_KV_EMPTY;
    }
    kv->len = 0;
    kv->tombs = 0;
    ba_mtx_unlock(&kv->mtx);
}

void ba_os_kv_free(uint64_t h) {
    if (!h) {
        return;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state == BA_KV_LIVE) {
            free(kv->slots[i].key);
            free(kv->slots[i].val);
        }
    }
    free(kv->slots);
    ba_mtx_destroy(&kv->mtx);
    free(kv);
}

int32_t ba_os_kv_put(
    uint64_t h,
    const uint8_t *k,
    size_t klen,
    const uint8_t *v,
    size_t vlen
) {
    if (!h || (klen > 0 && !k) || (vlen > 0 && !v)) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint8_t *vcopy = NULL;
    if (vlen > 0) {
        vcopy = (uint8_t *)malloc(vlen);
        if (!vcopy) {
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(vcopy, v, vlen);
    }

    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    ba_mtx_lock(&kv->mtx);
    if (kv->cap == 0 || (kv->len + kv->tombs + 1) * 10 >= kv->cap * 7) {
        size_t next_cap = kv->cap == 0 ? 16 : kv->cap;
        if (kv->len * 2 >= kv->cap && kv->cap > 0) {
            if (next_cap > SIZE_MAX / 2) {
                ba_mtx_unlock(&kv->mtx);
                free(vcopy);
                g_last_errno = ENOMEM;
                return -1;
            }
            next_cap *= 2;
        }
        if (os_kv_rehash(kv, next_cap) != 0) {
            ba_mtx_unlock(&kv->mtx);
            free(vcopy);
            return -1;
        }
    }

    uint64_t hash = os_kv_hash(kv->seed, k, klen);
    size_t mask = kv->cap - 1;
    size_t idx = (size_t)hash & mask;
    size_t first_tomb = SIZE_MAX;
    for (;;) {
        ba_kv_slot_t *s = &kv->slots[idx];
        if (s->state == BA_KV_EMPTY) {
            size_t dst_idx = first_tomb != SIZE_MAX ? first_tomb : idx;
            uint8_t *kcopy = NULL;
            if (klen > 0) {
                kcopy = (uint8_t *)malloc(klen);
                if (!kcopy) {
                    ba_mtx_unlock(&kv->mtx);
                    free(vcopy);
                    g_last_errno = ENOMEM;
                    return -1;
                }
                memcpy(kcopy, k, klen);
            }
            ba_kv_slot_t *dst = &kv->slots[dst_idx];
            if (dst->state == BA_KV_TOMB) {
                kv->tombs--;
            }
            dst->hash = hash;
            dst->key = kcopy;
            dst->klen = klen;
            dst->val = vcopy;
            dst->vlen = vlen;
            dst->state = BA_KV_LIVE;
            kv->len++;
            ba_mtx_unlock(&kv->mtx);
            return 0;
        }
        if (s->state == BA_KV_TOMB) {
            if (first_tomb == SIZE_MAX) {
                first_tomb = idx;
            }
        } else if (os_kv_key_eq(s, hash, k, klen)) {
            uint8_t *old = s->val;
            s->val = vcopy;
            s->vlen = vlen;
            ba_mtx_unlock(&kv->mtx);
            free(old);
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}

int32_t ba_os_kv_get(uint64_t h, const uint8_t *k, size_t klen) {
    if (!h || (klen > 0 && !k)) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    ba_mtx_lock(&kv->mtx);
    if (kv->cap == 0 || kv->len == 0) {
        ba_mtx_unlock(&kv->mtx);
        return 1;
    }
    uint64_t hash = os_kv_hash(kv->seed, k, klen);
    size_t mask = kv->cap - 1;
    size_t idx = (size_t)hash & mask;
    for (;;) {
        ba_kv_slot_t *s = &kv->slots[idx];
        if (s->state == BA_KV_EMPTY) {
            ba_mtx_unlock(&kv->mtx);
            return 1;
        }
        if (s->state == BA_KV_LIVE && os_kv_key_eq(s, hash, k, klen)) {
            int rc = ba_os_tls_set(s->val, s->vlen, 0, 0, 0);
            ba_mtx_unlock(&kv->mtx);
            return rc == 0 ? 0 : -1;
        }
        idx = (idx + 1) & mask;
    }
}

int32_t ba_os_kv_del(uint64_t h, const uint8_t *k, size_t klen) {
    if (!h || (klen > 0 && !k)) {
        return 1;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    ba_mtx_lock(&kv->mtx);
    if (kv->cap == 0 || kv->len == 0) {
        ba_mtx_unlock(&kv->mtx);
        return 1;
    }
    uint64_t hash = os_kv_hash(kv->seed, k, klen);
    size_t mask = kv->cap - 1;
    size_t idx = (size_t)hash & mask;
    for (;;) {
        ba_kv_slot_t *s = &kv->slots[idx];
        if (s->state == BA_KV_EMPTY) {
            ba_mtx_unlock(&kv->mtx);
            return 1;
        }
        if (s->state == BA_KV_LIVE && os_kv_key_eq(s, hash, k, klen)) {
            uint8_t *ok = s->key;
            uint8_t *ov = s->val;
            s->key = NULL;
            s->val = NULL;
            s->klen = 0;
            s->vlen = 0;
            s->state = BA_KV_TOMB;
            kv->len--;
            kv->tombs++;
            ba_mtx_unlock(&kv->mtx);
            free(ok);
            free(ov);
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}

uint64_t ba_os_kv_len(uint64_t h) {
    if (!h) {
        return 0;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    ba_mtx_lock(&kv->mtx);
    uint64_t n = (uint64_t)kv->len;
    ba_mtx_unlock(&kv->mtx);
    return n;
}

int32_t ba_os_kv_keys(uint64_t h) {
    if (!h) {
        g_last_errno = EINVAL;
        return -1;
    }
    ba_kv_t *kv = (ba_kv_t *)(uintptr_t)h;
    ba_mtx_lock(&kv->mtx);
    if (kv->len > (size_t)UINT32_MAX) {
        ba_mtx_unlock(&kv->mtx);
        g_last_errno = EOVERFLOW;
        return -1;
    }
    size_t total = 4;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state != BA_KV_LIVE) {
            continue;
        }
        size_t kl = kv->slots[i].klen;
        if (kl > (size_t)UINT32_MAX || total > SIZE_MAX - 4 - kl) {
            ba_mtx_unlock(&kv->mtx);
            g_last_errno = EOVERFLOW;
            return -1;
        }
        total += 4 + kl;
    }
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        ba_mtx_unlock(&kv->mtx);
        g_last_errno = ENOMEM;
        return -1;
    }
    os_put_u32_le(buf, (uint32_t)kv->len);
    size_t pos = 4;
    for (size_t i = 0; i < kv->cap; i++) {
        if (kv->slots[i].state != BA_KV_LIVE) {
            continue;
        }
        size_t kl = kv->slots[i].klen;
        os_put_u32_le(buf + pos, (uint32_t)kl);
        pos += 4;
        if (kl > 0) {
            memcpy(buf + pos, kv->slots[i].key, kl);
            pos += kl;
        }
    }
    ba_mtx_unlock(&kv->mtx);
    return ba_os_tls_adopt(buf, total, 0, 0, 0);
}

/* =========================================================================
 * 10. Re-entrant callback trampolines (separate TLS stack from g_tls_ptr)
 * ========================================================================= */

typedef struct ba_cb_frame {
    const uint8_t *in_ptr;
    size_t in_len;
    uint8_t *out_ptr;
    size_t out_len;
    int out_set;
    struct ba_cb_frame *prev;
} ba_cb_frame_t;

static _Thread_local ba_cb_frame_t *g_cb_top = NULL;

typedef void (*ba_progress_blood_fn)(uint64_t);
typedef int32_t (*ba_hook_blood_fn)(uint64_t, uint32_t);
typedef void (*ba_write_out_fn)(uint64_t, const uint8_t *, size_t);
typedef void (*ba_progress_tramp_fn)(uint64_t, const uint8_t *, size_t);
typedef int32_t (*ba_hook_tramp_fn)(uint64_t, uint32_t, const uint8_t *, size_t, ba_write_out_fn, uint64_t);

static _Atomic uint64_t g_progress_cb = 0;
static _Atomic uint64_t g_job_cb = 0;
static _Atomic uint64_t g_render_cb = 0;

static void os_progress_tramp(uint64_t ctx, const uint8_t *ptr, size_t len) {
    uint64_t addr = atomic_load_explicit(&g_progress_cb, memory_order_seq_cst);
    if (addr == 0) {
        if (ctx != 0) {
            (void)ba_os_chan_send(ctx, 1, 0, 0, ptr, len);
        }
        return;
    }
    uintptr_t raw = (uintptr_t)addr;
    ba_progress_blood_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));

    ba_cb_frame_t frame;
    frame.in_ptr = ptr;
    frame.in_len = len;
    frame.out_ptr = NULL;
    frame.out_len = 0;
    frame.out_set = 0;
    frame.prev = g_cb_top;
    g_cb_top = &frame;

    fn(ctx);

    g_cb_top = frame.prev;
    free(frame.out_ptr);
}

static int32_t os_invoke_hook(
    _Atomic uint64_t *slot,
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_write_out_fn write_out,
    uint64_t write_ctx
) {
    uint64_t addr = atomic_load_explicit(slot, memory_order_seq_cst);
    if (addr == 0) {
        return -1;
    }
    uintptr_t raw = (uintptr_t)addr;
    ba_hook_blood_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));

    ba_cb_frame_t frame;
    frame.in_ptr = in_ptr;
    frame.in_len = in_len;
    frame.out_ptr = NULL;
    frame.out_len = 0;
    frame.out_set = 0;
    frame.prev = g_cb_top;
    g_cb_top = &frame;

    int32_t rc = fn(ctx, op);

    g_cb_top = frame.prev;
    if (write_out && frame.out_set) {
        static const uint8_t k_empty = 0;
        const uint8_t *p = frame.out_len > 0 ? frame.out_ptr : &k_empty;
        write_out(write_ctx, p, frame.out_len);
    }
    free(frame.out_ptr);
    return rc;
}

static int32_t os_job_tramp(
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_write_out_fn write_out,
    uint64_t write_ctx
) {
    return os_invoke_hook(&g_job_cb, ctx, op, in_ptr, in_len, write_out, write_ctx);
}

static int32_t os_render_tramp(
    uint64_t ctx,
    uint32_t op,
    const uint8_t *in_ptr,
    size_t in_len,
    ba_write_out_fn write_out,
    uint64_t write_ctx
) {
    return os_invoke_hook(&g_render_cb, ctx, op, in_ptr, in_len, write_out, write_ctx);
}

void ba_os_set_progress_cb(uint64_t fn_addr) {
    atomic_store_explicit(&g_progress_cb, fn_addr, memory_order_seq_cst);
}

uint64_t ba_os_progress_tramp_addr(void) {
    ba_progress_tramp_fn fn = os_progress_tramp;
    uintptr_t raw = 0;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

void ba_os_set_job_cb(uint64_t fn_addr) {
    atomic_store_explicit(&g_job_cb, fn_addr, memory_order_seq_cst);
}

uint64_t ba_os_job_tramp_addr(void) {
    ba_hook_tramp_fn fn = os_job_tramp;
    uintptr_t raw = 0;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

void ba_os_set_render_cb(uint64_t fn_addr) {
    atomic_store_explicit(&g_render_cb, fn_addr, memory_order_seq_cst);
}

uint64_t ba_os_render_tramp_addr(void) {
    ba_hook_tramp_fn fn = os_render_tramp;
    uintptr_t raw = 0;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

uint64_t ba_os_cb_in_len(void) {
    return g_cb_top ? (uint64_t)g_cb_top->in_len : 0;
}

uint64_t ba_os_cb_in_copy(uint8_t *dst, size_t dst_len) {
    if (!g_cb_top || !dst || dst_len == 0 || g_cb_top->in_len == 0 || !g_cb_top->in_ptr) {
        return 0;
    }
    size_t n = g_cb_top->in_len < dst_len ? g_cb_top->in_len : dst_len;
    memcpy(dst, g_cb_top->in_ptr, n);
    return (uint64_t)n;
}

int32_t ba_os_cb_set_out(const uint8_t *ptr, size_t len) {
    if (!g_cb_top || (len > 0 && !ptr)) {
        g_last_errno = EINVAL;
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            g_last_errno = ENOMEM;
            return -1;
        }
        memcpy(copy, ptr, len);
    }
    free(g_cb_top->out_ptr);
    g_cb_top->out_ptr = copy;
    g_cb_top->out_len = len;
    g_cb_top->out_set = 1;
    return 0;
}

/* =========================================================================
 * Portable leaf helpers
 * ========================================================================= */

void ba_os_flush_stdout(void) {
    (void)fflush(stdout);
}

uint64_t ba_os_call_u64_fn0(uint64_t fn_addr) {
    if (fn_addr == 0) {
        return 0;
    }
    typedef uint64_t (*u64_fn0_t)(void);
    uintptr_t raw = (uintptr_t)fn_addr;
    u64_fn0_t fn = NULL;
    _Static_assert(sizeof(fn) == sizeof(raw), "function pointer size mismatch");
    memcpy(&fn, &raw, sizeof(fn));
    return fn();
}
