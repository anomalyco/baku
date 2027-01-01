/*
 * Portable C11 OS primitives for pure-Blood ba_gpu.
 *
 * Shared across Linux x86-64, macOS arm64 and Windows x64. Provides:
 *   1. A re-entrant thread-local callback trampoline for the Rust GPU hook
 *      (same frame pattern as ba_supervisor's control-plane trampoline).
 *   2. A lazily spawned dedicated GPU worker thread with an 8 MiB stack. The
 *      thread owns the Blood "provide { Metal/Vulkan }" scope across calls.
 *   3. Worker-side job bridge functions used by the Blood worker main loop.
 *
 * No timeouts, caps or limits: callers block until the worker responds, exits,
 * or (for release_idle) a non-blocking trylock finds the worker busy.
 */
#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <stdatomic.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define BA_GOS_TLS __declspec(thread)
#else
#define BA_GOS_TLS _Thread_local
#endif

/* =========================================================================
 * Portable synchronization (mutexes + condition variables)
 * ========================================================================= */
#ifdef _WIN32
typedef CRITICAL_SECTION gos_mutex;
typedef CONDITION_VARIABLE gos_cond;

static INIT_ONCE g_gos_sync_once = INIT_ONCE_STATIC_INIT;
static gos_mutex g_call_mu;
static gos_mutex g_state_mu;
static gos_cond g_state_cv;
static gos_cond g_work_cv;
static gos_cond g_done_cv;

static BOOL CALLBACK gos_sync_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    InitializeCriticalSection(&g_call_mu);
    InitializeCriticalSection(&g_state_mu);
    InitializeConditionVariable(&g_state_cv);
    InitializeConditionVariable(&g_work_cv);
    InitializeConditionVariable(&g_done_cv);
    return TRUE;
}
static void gos_sync_ensure(void) {
    (void)InitOnceExecuteOnce(&g_gos_sync_once, gos_sync_init_cb, NULL, NULL);
}
static void gos_mutex_lock(gos_mutex *m) {
    gos_sync_ensure();
    EnterCriticalSection(m);
}
static int gos_mutex_trylock(gos_mutex *m) {
    gos_sync_ensure();
    return TryEnterCriticalSection(m) ? 1 : 0;
}
static void gos_mutex_unlock(gos_mutex *m) {
    LeaveCriticalSection(m);
}
static void gos_cond_wait(gos_cond *cv, gos_mutex *m) {
    (void)SleepConditionVariableCS(cv, m, INFINITE);
}
static void gos_cond_signal(gos_cond *cv) {
    WakeConditionVariable(cv);
}
static void gos_cond_broadcast(gos_cond *cv) {
    WakeAllConditionVariable(cv);
}
#else
typedef pthread_mutex_t gos_mutex;
typedef pthread_cond_t gos_cond;

static gos_mutex g_call_mu = PTHREAD_MUTEX_INITIALIZER;
static gos_mutex g_state_mu = PTHREAD_MUTEX_INITIALIZER;
static gos_cond g_state_cv = PTHREAD_COND_INITIALIZER;
static gos_cond g_work_cv = PTHREAD_COND_INITIALIZER;
static gos_cond g_done_cv = PTHREAD_COND_INITIALIZER;

static void gos_mutex_lock(gos_mutex *m) {
    (void)pthread_mutex_lock(m);
}
static int gos_mutex_trylock(gos_mutex *m) {
    return pthread_mutex_trylock(m) == 0 ? 1 : 0;
}
static void gos_mutex_unlock(gos_mutex *m) {
    (void)pthread_mutex_unlock(m);
}
static void gos_cond_wait(gos_cond *cv, gos_mutex *m) {
    (void)pthread_cond_wait(cv, m);
}
static void gos_cond_signal(gos_cond *cv) {
    (void)pthread_cond_signal(cv);
}
static void gos_cond_broadcast(gos_cond *cv) {
    (void)pthread_cond_broadcast(cv);
}
#endif

/* =========================================================================
 * Portable 64-bit atomic slots (callback / hook addresses)
 * ========================================================================= */
#ifdef _WIN32
typedef volatile LONG64 gos_atomic64;
static uint64_t gos_load64(gos_atomic64 *slot) {
    return (uint64_t)InterlockedCompareExchange64(slot, 0, 0);
}
static void gos_store64(gos_atomic64 *slot, uint64_t v) {
    (void)InterlockedExchange64(slot, (LONG64)v);
}
#else
typedef _Atomic uint64_t gos_atomic64;
static uint64_t gos_load64(gos_atomic64 *slot) {
    return atomic_load_explicit(slot, memory_order_seq_cst);
}
static void gos_store64(gos_atomic64 *slot, uint64_t v) {
    atomic_store_explicit(slot, v, memory_order_seq_cst);
}
#endif

static gos_atomic64 g_gpu_cb = 0;
static gos_atomic64 g_worker_cb = 0;
static gos_atomic64 g_enter_fn = 0;
static gos_atomic64 g_leave_fn = 0;
static gos_atomic64 g_trap_code_fn = 0;
static gos_atomic64 g_trap_msg_fn = 0;

/* =========================================================================
 * Re-entrant GPU callback trampoline (same stack pattern as sup_os.c)
 * ========================================================================= */
typedef struct gos_cb_frame {
    const uint8_t *in_ptr;
    size_t in_len;
    uint8_t *out_ptr;
    size_t out_len;
    int out_set;
    struct gos_cb_frame *prev;
} gos_cb_frame;

static BA_GOS_TLS gos_cb_frame *g_cb_top = NULL;

typedef int32_t (*gos_gpu_blood_fn)(uint64_t, uint32_t);
typedef void (*gos_write_out_fn)(uint64_t, const uint8_t *, size_t);
typedef int32_t (*gos_gpu_tramp_fn)(uint64_t, uint32_t, const uint8_t *, size_t,
                                    gos_write_out_fn, uint64_t);

_Static_assert(sizeof(gos_gpu_blood_fn) == sizeof(uintptr_t),
               "function pointer size mismatch");

static int32_t gos_gpu_tramp(uint64_t ctx, uint32_t op, const uint8_t *in_ptr,
                             size_t in_len, gos_write_out_fn write_out,
                             uint64_t write_ctx) {
    uint64_t addr = gos_load64(&g_gpu_cb);
    if (addr == 0u) {
        return -1;
    }
    uintptr_t raw = (uintptr_t)addr;
    gos_gpu_blood_fn fn = NULL;
    memcpy(&fn, &raw, sizeof(fn));

    gos_cb_frame frame;
    frame.in_ptr = in_ptr;
    frame.in_len = in_len;
    frame.out_ptr = NULL;
    frame.out_len = 0u;
    frame.out_set = 0;
    frame.prev = g_cb_top;
    g_cb_top = &frame;

    int32_t rc = fn(ctx, op);

    g_cb_top = frame.prev;
    if (write_out && frame.out_set) {
        static const uint8_t empty = 0;
        const uint8_t *p = frame.out_len > 0u ? frame.out_ptr : &empty;
        write_out(write_ctx, p, frame.out_len);
    }
    free(frame.out_ptr);
    return rc;
}

void ba_gos_set_gpu_cb(uint64_t fn_addr) {
    gos_store64(&g_gpu_cb, fn_addr);
}

uint64_t ba_gos_gpu_tramp_addr(void) {
    gos_gpu_tramp_fn fn = gos_gpu_tramp;
    uintptr_t raw = 0u;
    memcpy(&raw, &fn, sizeof(raw));
    return (uint64_t)raw;
}

uint64_t ba_gos_cb_in_len(void) {
    return g_cb_top ? (uint64_t)g_cb_top->in_len : 0u;
}

uint64_t ba_gos_cb_in_copy(uint8_t *dst, size_t dst_len) {
    if (!g_cb_top || !dst || dst_len == 0u || g_cb_top->in_len == 0u || !g_cb_top->in_ptr) {
        return 0u;
    }
    size_t n = g_cb_top->in_len < dst_len ? g_cb_top->in_len : dst_len;
    memcpy(dst, g_cb_top->in_ptr, n);
    return (uint64_t)n;
}

int32_t ba_gos_cb_set_out(const uint8_t *ptr, size_t len) {
    if (!g_cb_top || (len > 0u && !ptr)) {
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0u) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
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
 * Dedicated GPU worker thread + job bridge state
 * ========================================================================= */
static void gos_worker_bootstrap(void);

#ifdef _WIN32
typedef HANDLE gos_thread;
#define GOS_WORKER_STACK_BYTES ((size_t)8u * 1024u * 1024u)

static DWORD WINAPI gos_worker_thread_proc(LPVOID arg) {
    (void)arg;
    gos_worker_bootstrap();
    return 0u;
}
static int gos_thread_start(gos_thread *out) {
    HANDLE h = CreateThread(NULL, (SIZE_T)GOS_WORKER_STACK_BYTES,
                            gos_worker_thread_proc, NULL,
                            STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (!h) {
        return -1;
    }
    *out = h;
    return 0;
}
static void gos_thread_join(gos_thread h) {
    if (h) {
        (void)WaitForSingleObject(h, INFINITE);
        (void)CloseHandle(h);
    }
}
#else
typedef pthread_t gos_thread;

static void *gos_worker_thread_proc(void *arg) {
    (void)arg;
    gos_worker_bootstrap();
    return NULL;
}
static int gos_thread_start(gos_thread *out) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return -1;
    }
    (void)pthread_attr_setstacksize(&attr, (size_t)8u * 1024u * 1024u);
    int rc = pthread_create(out, &attr, gos_worker_thread_proc, NULL);
    (void)pthread_attr_destroy(&attr);
    return rc == 0 ? 0 : -1;
}
static void gos_thread_join(gos_thread tid) {
    (void)pthread_join(tid, NULL);
}
#endif

static gos_thread g_worker_thread;
static int g_running = 0;
static int g_ready = 0;
static int g_exited = 0;
static int g_stop = 0;
static int g_has_job = 0;
static int g_job_done = 0;
static int32_t g_job_rc = 0;
static uint32_t g_job_op = 0u;
static const uint8_t *g_job_in_ptr = NULL;
static size_t g_job_in_len = 0u;
static uint8_t *g_job_out_ptr = NULL;
static size_t g_job_out_len = 0u;
static const uint8_t *g_w_in_ptr = NULL;
static size_t g_w_in_len = 0u;
static uint8_t *g_init_err = NULL;
static size_t g_init_err_len = 0u;
static int32_t g_init_rc = 0;
static uint8_t *g_exit_err = NULL;
static size_t g_exit_err_len = 0u;

typedef int32_t (*gos_worker_entry_fn)(uint64_t);
typedef int32_t (*gos_enter_fn)(void);
typedef void (*gos_leave_fn)(void);
typedef int32_t (*gos_trap_code_fn)(void);
typedef const char *(*gos_trap_msg_fn)(void);

/* Caller holds g_state_mu. Frees buffers and resets worker job/error state. */
static void gos_worker_clear_locked(void) {
    free(g_job_out_ptr);
    g_job_out_ptr = NULL;
    g_job_out_len = 0u;
    free(g_init_err);
    g_init_err = NULL;
    g_init_err_len = 0u;
    g_init_rc = 0;
    free(g_exit_err);
    g_exit_err = NULL;
    g_exit_err_len = 0u;
    g_ready = 0;
    g_exited = 0;
    g_stop = 0;
    g_has_job = 0;
    g_job_done = 0;
    g_job_rc = 0;
    g_job_op = 0u;
    g_job_in_ptr = NULL;
    g_job_in_len = 0u;
    g_w_in_ptr = NULL;
    g_w_in_len = 0u;
}

/* Caller holds g_call_mu (not g_state_mu). Joins any worker thread and clears
 * all worker state. */
static void gos_worker_shutdown_locked_mu(void) {
    gos_thread th;
    int running;
    gos_mutex_lock(&g_state_mu);
    running = g_running;
    if (running) {
        th = g_worker_thread;
    }
    gos_mutex_unlock(&g_state_mu);
    if (running) {
        gos_thread_join(th);
    }
    gos_mutex_lock(&g_state_mu);
    g_running = 0;
    gos_worker_clear_locked();
    gos_mutex_unlock(&g_state_mu);
}

static void gos_store_exit_err(const char *msg) {
    size_t len = msg ? strlen(msg) : 0u;
    uint8_t *copy = NULL;
    if (len > 0u) {
        copy = (uint8_t *)malloc(len);
        if (copy) {
            memcpy(copy, msg, len);
        }
    }
    gos_mutex_lock(&g_state_mu);
    free(g_exit_err);
    g_exit_err = copy;
    g_exit_err_len = copy ? len : 0u;
    gos_mutex_unlock(&g_state_mu);
}

static void gos_worker_bootstrap(void) {
    uint64_t addr = gos_load64(&g_enter_fn);
    if (addr != 0u) {
        uintptr_t raw = (uintptr_t)addr;
        gos_enter_fn fn = NULL;
        memcpy(&fn, &raw, sizeof(fn));
        (void)fn();
    }

    addr = gos_load64(&g_worker_cb);
    if (addr != 0u) {
        uintptr_t raw = (uintptr_t)addr;
        gos_worker_entry_fn fn = NULL;
        memcpy(&fn, &raw, sizeof(fn));
        int32_t wrc = fn(0u);
        (void)wrc;
    }

    addr = gos_load64(&g_trap_code_fn);
    if (addr != 0u) {
        uintptr_t raw = (uintptr_t)addr;
        gos_trap_code_fn tcode = NULL;
        memcpy(&tcode, &raw, sizeof(tcode));
        int32_t code = tcode();
        if (code != 0) {
            uint64_t maddr = gos_load64(&g_trap_msg_fn);
            const char *msg = NULL;
            if (maddr != 0u) {
                uintptr_t mraw = (uintptr_t)maddr;
                gos_trap_msg_fn tmsg = NULL;
                memcpy(&tmsg, &mraw, sizeof(tmsg));
                msg = tmsg();
            }
            if (msg != NULL && msg[0] != '\0') {
                gos_store_exit_err(msg);
            } else {
                gos_store_exit_err("GPU worker trapped");
            }
        }
    }

    addr = gos_load64(&g_leave_fn);
    if (addr != 0u) {
        uintptr_t raw = (uintptr_t)addr;
        gos_leave_fn fn = NULL;
        memcpy(&fn, &raw, sizeof(fn));
        fn();
    }

    gos_mutex_lock(&g_state_mu);
    g_exited = 1;
    gos_cond_broadcast(&g_done_cv);
    gos_cond_broadcast(&g_state_cv);
    gos_mutex_unlock(&g_state_mu);
}

void ba_gos_set_worker_cb(uint64_t fn_addr) {
    gos_store64(&g_worker_cb, fn_addr);
}

void ba_gos_set_thread_hooks(uint64_t enter_fn, uint64_t leave_fn,
                             uint64_t trap_code_fn, uint64_t trap_msg_fn) {
    gos_store64(&g_enter_fn, enter_fn);
    gos_store64(&g_leave_fn, leave_fn);
    gos_store64(&g_trap_code_fn, trap_code_fn);
    gos_store64(&g_trap_msg_fn, trap_msg_fn);
}

int32_t ba_gos_worker_call(uint32_t op, const uint8_t *in_ptr, size_t in_len) {
    gos_mutex_lock(&g_call_mu);

    /* Join a dead handle from a previous call and reset state. */
    int need_join;
    gos_mutex_lock(&g_state_mu);
    need_join = g_running && g_exited;
    gos_mutex_unlock(&g_state_mu);
    if (need_join) {
        gos_worker_shutdown_locked_mu();
    }

    /* Ensure a worker thread exists. */
    gos_mutex_lock(&g_state_mu);
    int spawned = 0;
    if (!g_running) {
        if (gos_load64(&g_worker_cb) == 0u) {
            gos_mutex_unlock(&g_state_mu);
            (void)ba_gos_cb_set_out((const uint8_t *)"GPU worker callback is not installed",
                                    strlen("GPU worker callback is not installed"));
            gos_mutex_unlock(&g_call_mu);
            return -1;
        }
        gos_worker_clear_locked();
        g_running = 1;
        spawned = 1;
    }
    gos_mutex_unlock(&g_state_mu);
    if (spawned) {
        gos_thread th;
        if (gos_thread_start(&th) != 0) {
            gos_mutex_lock(&g_state_mu);
            g_running = 0;
            gos_worker_clear_locked();
            gos_mutex_unlock(&g_state_mu);
            (void)ba_gos_cb_set_out((const uint8_t *)"failed to spawn GPU worker thread",
                                    strlen("failed to spawn GPU worker thread"));
            gos_mutex_unlock(&g_call_mu);
            return -1;
        }
        gos_mutex_lock(&g_state_mu);
        g_worker_thread = th;
        gos_mutex_unlock(&g_state_mu);
    }

    /* Wait for worker initialization to finish (no timeout). */
    gos_mutex_lock(&g_state_mu);
    while (!g_ready && !g_exited) {
        gos_cond_wait(&g_state_cv, &g_state_mu);
    }
    if (!g_ready || g_exited) {
        int32_t out_rc;
        const uint8_t *msg;
        size_t msg_len;
        static const char init_fallback[] = "GPU worker exited during initialization";
        if (g_init_err_len > 0u) {
            out_rc = g_init_rc != 0 ? g_init_rc : 2;
            msg = g_init_err;
            msg_len = g_init_err_len;
        } else if (g_exit_err_len > 0u) {
            out_rc = g_init_rc != 0 ? g_init_rc : -1;
            msg = g_exit_err;
            msg_len = g_exit_err_len;
        } else {
            out_rc = g_init_rc != 0 ? g_init_rc : -1;
            msg = (const uint8_t *)init_fallback;
            msg_len = sizeof(init_fallback) - 1u;
        }
        gos_mutex_unlock(&g_state_mu);
        (void)ba_gos_cb_set_out(msg, msg_len);
        gos_worker_shutdown_locked_mu();
        gos_mutex_unlock(&g_call_mu);
        return out_rc;
    }

    /* Post the job and wait for completion or worker exit (no timeout). */
    g_job_op = op;
    g_job_in_ptr = in_ptr;
    g_job_in_len = in_len;
    g_job_rc = 0;
    g_job_done = 0;
    free(g_job_out_ptr);
    g_job_out_ptr = NULL;
    g_job_out_len = 0u;
    g_has_job = 1;
    gos_cond_signal(&g_work_cv);
    while (!g_job_done && !g_exited) {
        gos_cond_wait(&g_done_cv, &g_state_mu);
    }
    if (g_job_done) {
        int32_t rc = g_job_rc;
        uint8_t *out_ptr = g_job_out_ptr;
        size_t out_len = g_job_out_len;
        g_job_out_ptr = NULL;
        g_job_out_len = 0u;
        g_job_done = 0;
        g_has_job = 0;
        g_job_in_ptr = NULL;
        g_job_in_len = 0u;
        g_job_op = 0u;
        gos_mutex_unlock(&g_state_mu);
        if (g_cb_top) {
            free(g_cb_top->out_ptr);
            g_cb_top->out_ptr = out_ptr;
            g_cb_top->out_len = out_len;
            g_cb_top->out_set = 1;
        } else {
            free(out_ptr);
        }
        gos_mutex_unlock(&g_call_mu);
        return rc;
    }

    /* Worker exited unexpectedly without finishing the job. */
    static const char exit_fallback[] = "GPU worker exited unexpectedly";
    const uint8_t *msg = (const uint8_t *)exit_fallback;
    size_t msg_len = sizeof(exit_fallback) - 1u;
    if (g_exit_err_len > 0u) {
        msg = g_exit_err;
        msg_len = g_exit_err_len;
    }
    uint8_t *leftover = g_job_out_ptr;
    g_job_out_ptr = NULL;
    g_job_out_len = 0u;
    g_job_done = 0;
    g_has_job = 0;
    g_job_in_ptr = NULL;
    g_job_in_len = 0u;
    g_job_op = 0u;
    gos_mutex_unlock(&g_state_mu);
    free(leftover);
    (void)ba_gos_cb_set_out(msg, msg_len);
    gos_worker_shutdown_locked_mu();
    gos_mutex_unlock(&g_call_mu);
    return -1;
}

int32_t ba_gos_worker_release_idle(void) {
    if (!gos_mutex_trylock(&g_call_mu)) {
        return 0;
    }
    gos_mutex_lock(&g_state_mu);
    int running = g_running;
    if (running && !g_exited) {
        g_stop = 1;
        gos_cond_broadcast(&g_work_cv);
        gos_cond_broadcast(&g_done_cv);
        gos_cond_broadcast(&g_state_cv);
    }
    gos_mutex_unlock(&g_state_mu);
    if (!running) {
        gos_mutex_lock(&g_state_mu);
        gos_worker_clear_locked();
        gos_mutex_unlock(&g_state_mu);
        gos_mutex_unlock(&g_call_mu);
        return 0;
    }
    gos_worker_shutdown_locked_mu();
    gos_mutex_unlock(&g_call_mu);
    return 1;
}

/* Worker-side bridge (called from the Blood worker main loop). */
void ba_gos_worker_ready(void) {
    gos_mutex_lock(&g_state_mu);
    g_ready = 1;
    gos_cond_broadcast(&g_state_cv);
    gos_mutex_unlock(&g_state_mu);
}

void ba_gos_worker_fail_init(int32_t rc, const uint8_t *msg, size_t len) {
    uint8_t *copy = NULL;
    size_t copy_len = 0u;
    if (len > 0u && msg) {
        copy = (uint8_t *)malloc(len);
        if (copy) {
            memcpy(copy, msg, len);
            copy_len = len;
        }
    }
    gos_mutex_lock(&g_state_mu);
    free(g_init_err);
    g_init_err = copy;
    g_init_err_len = copy_len;
    g_init_rc = rc;
    gos_mutex_unlock(&g_state_mu);
}

uint32_t ba_gos_worker_wait_job(void) {
    gos_mutex_lock(&g_state_mu);
    while (!g_stop && !g_has_job) {
        gos_cond_wait(&g_work_cv, &g_state_mu);
    }
    if (g_stop) {
        gos_mutex_unlock(&g_state_mu);
        return 0u;
    }
    g_has_job = 0;
    g_w_in_ptr = g_job_in_ptr;
    g_w_in_len = g_job_in_len;
    free(g_job_out_ptr);
    g_job_out_ptr = NULL;
    g_job_out_len = 0u;
    uint32_t op = g_job_op;
    gos_mutex_unlock(&g_state_mu);
    return op;
}

uint64_t ba_gos_worker_in_len(void) {
    return (uint64_t)g_w_in_len;
}

uint64_t ba_gos_worker_in_copy(uint8_t *dst, size_t dst_len) {
    if (!dst || dst_len == 0u || g_w_in_len == 0u || !g_w_in_ptr) {
        return 0u;
    }
    size_t n = g_w_in_len < dst_len ? g_w_in_len : dst_len;
    memcpy(dst, g_w_in_ptr, n);
    return (uint64_t)n;
}

int32_t ba_gos_worker_set_out(const uint8_t *ptr, size_t len) {
    if (len > 0u && !ptr) {
        return -1;
    }
    uint8_t *copy = NULL;
    if (len > 0u) {
        copy = (uint8_t *)malloc(len);
        if (!copy) {
            return -1;
        }
        memcpy(copy, ptr, len);
    }
    gos_mutex_lock(&g_state_mu);
    free(g_job_out_ptr);
    g_job_out_ptr = copy;
    g_job_out_len = len;
    gos_mutex_unlock(&g_state_mu);
    return 0;
}

void ba_gos_worker_finish_job(int32_t rc) {
    gos_mutex_lock(&g_state_mu);
    g_job_rc = rc;
    g_job_done = 1;
    gos_cond_broadcast(&g_done_cv);
    gos_mutex_unlock(&g_state_mu);
}

/* =========================================================================
 * Self-call test helper (drives the real C trampoline end-to-end)
 * ========================================================================= */
typedef struct gos_self_buf {
    uint8_t *ptr;
    size_t len;
} gos_self_buf;

static BA_GOS_TLS gos_self_buf g_self = { NULL, 0u };

static void gos_self_reset(void) {
    free(g_self.ptr);
    g_self.ptr = NULL;
    g_self.len = 0u;
}

static void gos_self_write_out(uint64_t write_ctx, const uint8_t *ptr, size_t len) {
    (void)write_ctx;
    gos_self_reset();
    if (len > 0u && ptr) {
        uint8_t *copy = (uint8_t *)malloc(len);
        if (copy) {
            memcpy(copy, ptr, len);
            g_self.ptr = copy;
            g_self.len = len;
        }
    }
}

int32_t ba_gos_self_call(uint32_t op, const uint8_t *in_ptr, size_t in_len) {
    gos_self_reset();
    return gos_gpu_tramp(0u, op, in_ptr, in_len, gos_self_write_out, 0u);
}

uint64_t ba_gos_self_out_len(void) {
    return (uint64_t)g_self.len;
}

uint64_t ba_gos_self_out_copy(uint8_t *dst, size_t dst_len) {
    if (!dst || dst_len == 0u || g_self.len == 0u || !g_self.ptr) {
        return 0u;
    }
    size_t n = g_self.len < dst_len ? g_self.len : dst_len;
    memcpy(dst, g_self.ptr, n);
    return (uint64_t)n;
}

void ba_gos_self_out_clear(void) {
    gos_self_reset();
}
