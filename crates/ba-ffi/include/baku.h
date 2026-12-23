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

/* Film authoring. All IDs are zero-based ordinals local to scene. Distances
 * in metres, colors linear RGB, angles in radians. Frame numbers start at 0.
 * A frame seek affects save_blend and export_bsg1; render takes explicit frames.
 * Saves are evaluated snapshots (one camera and first light as a point). */
enum { BA_BOX, BA_PLANE, BA_SPHERE, BA_CYLINDER, BA_CONE, BA_TUBE };
/* Box XYZ full dimensions, plane XY, sphere radius, cylinder/cone radius
 * and height, tube outer radius, height and inner radius. Centered on Z. */
BaStatus ba_scene_primitive(BaScene scene, const char *name, uint32_t kind,
                            float a, float b, float c, uint32_t segments, uint32_t *mesh_id);
/* One (u,v) per face corner in index order. */
BaStatus ba_scene_uv(BaScene scene, uint32_t mesh_id, const float *uv, size_t corners);
enum { BA_LOCATION, BA_ROTATION, BA_SCALE, BA_KEY_LOCATION, BA_KEY_ROTATION };
/* Linear keys clamp outside their range; frame ignored for unkeyed channels. */
BaStatus ba_scene_pose(BaScene scene, uint32_t mesh_id, uint32_t channel,
                       uint32_t frame, float x, float y, float z);
BaStatus ba_scene_parent(BaScene scene, uint32_t child, uint32_t parent);
typedef struct {
  float rgb[3], metallic, roughness, emission[3], strength, transmission, bump, noise_scale;
} BaMaterial;
BaStatus ba_scene_material(BaScene scene, const char *name, const BaMaterial *mat, uint32_t *id);
BaStatus ba_scene_assign(BaScene scene, uint32_t mesh_id, uint32_t material);
BaStatus ba_scene_texture(BaScene scene, uint32_t material, const char *path);
BaStatus ba_scene_sky(BaScene scene, float r, float g, float b);
/* Multiple-scattering sky replaces the constant background for Cycles. */
BaStatus ba_scene_atmosphere(BaScene scene, float elevation, float rotation,
                             float aerosol, float strength);
typedef struct {
  float eye[3], target[3], lens_mm, focus_m, fstop;
} BaCamera;
/* Hard cut. Set focus_m and fstop both to zero to disable depth of field. */
BaStatus ba_scene_shot(BaScene scene, uint32_t frame, const char *name, const BaCamera *camera);
BaStatus ba_scene_beat(BaScene scene, uint32_t frame, const char *name);
enum { BA_POINT = 1, BA_SUN, BA_SPOT, BA_AREA };
/* First explicit lamp replaces the default. Size: radius, sun angle, or
 * square side. Positive kelvin tints rgb. Spot blend is a fraction. */
typedef struct {
  uint32_t kind;
  float eye[3], target[3], rgb[3], energy, size, kelvin, angle, blend;
} BaLight;
BaStatus ba_scene_light(BaScene scene, const BaLight *light);

typedef struct {
  float min[3], max[3];
  uint32_t grid[3];
  float fps, origin[3], velocity[3], radius;
  uint32_t first, last;
  float rate, weber, eject, spread, turbulence; /* spread: half-angle; turbulence: RMS fraction */
} BaJet;
/* Inclusive emission window. Velocity gives jet direction and speed.
 * Positive rate enables air shear. Native preset e.g. "blood". */
BaStatus ba_scene_jet(BaScene scene, const char *preset, uint32_t material, const BaJet *jet);
typedef struct {
  uint32_t drops, seed;
  float fps, rate_mm_hr, min[3], max[3], wind[2], center[2], radius[2], road_z;
} BaRain;
/* Blood rain. Two positive radius values enable a GPU puddle receiver. */
BaStatus ba_scene_rain(BaScene scene, uint32_t material, const BaRain *rain);
/* Native liquid/spray cache. Frame numbers are the cache's own numbers. */
BaStatus ba_scene_sequence(BaScene scene, uint32_t material, const char *directory);
BaStatus ba_scene_frame(BaScene scene, uint32_t frame);
typedef struct {
  uint32_t width, height, samples, columns;
} BaFilm;
/* columns = 0: one still. Otherwise a labeled sheet in requested order.
 * Device and worker discovery as for ba_render_bsg1 with NULL worker. */
BaStatus ba_scene_render(BaScene scene, const BaFilm *film, const char *device,
                         const uint32_t *frames, size_t count, const char *png);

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
