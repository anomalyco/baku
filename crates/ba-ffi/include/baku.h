#ifndef BAKU_H
#define BAKU_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque, nonzero tokens. Never dereference. A free invalidates every copy. */
typedef uint64_t BaScene;
typedef uint64_t BaFluid;
typedef int32_t BaStatus;
enum {
  BA_OK = 0, BA_INVALID_ARGUMENT = 1, BA_INVALID_HANDLE = 2,
  BA_BUFFER_TOO_SMALL = 3, BA_IO = 4, BA_ENGINE = 5, BA_PANIC = 6
};
enum {
  BA_COVERAGE = 0, BA_BUBBLE_OPACITY = 1, BA_SPRAY = 2,
  BA_HEIGHT = 3, BA_NORMAL = 4
};

/* All strings are NUL-terminated UTF-8. Caller owns buffers, which must be
 * aligned, live and valid for their declared sizes throughout each call.
 * Outputs must be writable and must not overlap inputs or other outputs. */
/* Borrowed error text, valid until next Baku status call on this thread. */
const char *ba_last_error(void);

BaStatus ba_scene_new(BaScene *out);
BaStatus ba_scene_open_blend(const char *path, BaScene *out);
BaStatus ba_scene_save_blend(BaScene scene, const char *path);
BaStatus ba_scene_free(BaScene scene);
/* xyz has 3*vertex_count floats; indices has 3*triangle_count zero-based
 * indices. Mesh IDs are zero-based scene mesh ordinals. */
BaStatus ba_scene_add_mesh(BaScene scene, const char *name,
                           const float *xyz, size_t vertex_count,
                           const uint32_t *indices, size_t triangle_count,
                           uint32_t *mesh_id);
/* 9 floats: translation XYZ, XYZ Euler radians, scale XYZ. */
BaStatus ba_scene_set_transform(BaScene scene, uint32_t mesh_id, const float *trs);
BaStatus ba_scene_export_bsg1(BaScene scene, const char *descriptor, const char *arena,
                              uint32_t width, uint32_t height, uint32_t samples);
/* Apply a column-major affine matrix and subdivision to mesh geometry. */
BaStatus ba_geonodes_eval(BaScene scene, uint32_t mesh_id,
                          const float *matrix, uint32_t subdivision_levels);
/* Evaluate the named armature in the opened blend at absolute frame time. */
BaStatus ba_anim_eval_frame(BaScene scene, const char *armature, float frame);

typedef struct {
  float x_offset_m, aft_m, radius_m, immersion;
} BaProp;
typedef struct {
  uint32_t width, height;
  float v_boat_m_s, beam_m, length_m, meters_per_px, transom_px[2];
  uint32_t prop_count; /* 1 or 2 */
  BaProp props[2];
} BaWakeConfig;
/* +x starboard, +y aft. Step samples absolute nanoseconds, including seeks. */
BaStatus ba_fluid_create(const BaWakeConfig *config, BaFluid *out);
BaStatus ba_fluid_step_ns(BaFluid sim, uint64_t t_ns);
/* Row-major floats; normal is interleaved XYZ; height in metres.
 * Capacity is in floats. On BA_BUFFER_TOO_SMALL, *required receives the
 * float count; pass NULL,0 to query it after a successful step. */
BaStatus ba_fluid_read_mask(BaFluid sim, uint32_t pass_kind, float *out_buf,
                            size_t capacity, size_t *required);
BaStatus ba_fluid_free(BaFluid sim);

/* Run a standalone worker synchronously. Device: CPU, OPTIX or METAL.
 * For beauty-only rendering pass NULL or "" for aovs.
 * worker is the path of ba-cycles-worker. NULL or "" selects, in order:
 * BA_CORE_CYCLES_WORKER or BA_CYCLES_WORKER, the worker shipped with this
 * library (cycles/ beside it, or lib/cycles/ beside the bin/ that holds it),
 * PATH. BA_IO reports that none was found. */
BaStatus ba_render_bsg1(const char *worker, const char *descriptor, const char *arena,
                        const char *out_exr, const char *device, const char *aovs);
/* For ba_scene_export_bsg1 scenes. Zero initialization selects opaque film.
 * transparent_film (0 or 1) requires named AOVs. holdout_object_id is the
 * zero-based mesh ordinal + 1 (0 disables); requires the holdout AOV and
 * opaque film. First mesh: 1. */
typedef struct {
  uint32_t transparent_film;
  uint64_t holdout_object_id;
} BaRenderOptions;
BaStatus ba_render_bsg1_with_options(const char *worker, const char *descriptor, const char *arena,
                                     const char *out_exr, const char *device, const char *aovs,
                                     const BaRenderOptions *options);
#ifdef __cplusplus
}
#endif
#endif
