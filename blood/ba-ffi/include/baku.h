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
void ba_set_last_error(const uint8_t *msg, size_t len);

/* Owned binary buffer allocated by Baku. Release with ba_bytes_free.
 * Zero-initialized {NULL, 0, 0} is valid and freeing it is a no-op. */
typedef struct {
  uint8_t *data;
  size_t len;
  size_t capacity;
} BaBytes;
BaStatus ba_bytes_free(BaBytes *bytes);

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
/* Curved shapes use 60 degree auto normals. -1 selects flat shading.
 * Profile is np XY or radius/Z pairs. segments=0 sweeps along nt XYZ points;
 * otherwise revolve about Z (path ignored, closed=1 for a hollow profile). */
BaStatus ba_scene_rounded_box(BaScene, const char *name, float x, float y, float z,
                              float radius, uint32_t segments, uint32_t *mesh);
BaStatus ba_scene_shading(BaScene, uint32_t mesh, float degrees);
BaStatus ba_scene_profile(BaScene, const char *name, const float *profile, size_t np,
                          const float *path, size_t nt, uint32_t segments,
                          uint32_t closed, uint32_t *out);
/* bevel(width,0,segments), subsurf(0,0,levels), displace(height,scale,depth),
 * x/y/z(about,0,0) mirror. A rounded box is a box with bevel. */
BaStatus ba_scene_modify(BaScene, uint32_t mesh, const char *op, float x, float y, uint32_t n);
/* union, difference, intersect. Hides the cutter on success. */
BaStatus ba_scene_boolean(BaScene, uint32_t mesh, uint32_t cutter, const char *op);
BaStatus ba_scene_clearance(BaScene, uint32_t a, uint32_t b, float *signed_aabb_gap);
BaStatus ba_scene_lint(BaScene);
BaStatus ba_scene_blank(const char *image, uint32_t *blank);
/* Append visible geometry. kind: 0 blend, 1 GLB, add 2 to require a rig. */
BaStatus ba_scene_import(BaScene, const char *path, uint32_t kind, uint32_t *asset);
BaStatus ba_scene_part(BaScene, uint32_t asset, const char *name, uint32_t *mesh);
/* 0 location, 1 rotation, 2 scale, 3 local bone rotation (name required). */
BaStatus ba_scene_asset_pose(BaScene, uint32_t asset, uint32_t channel,
                             const char *name, float x, float y, float z);
/* In a live scene the clip becomes keys of the rig, one per frame from start on, and
 * takes the place of what moved these joints before; until start its first frame stands.
 * A clip that repeats does so for good. If it walks, an empty Asset.<n>.Motion carries the
 * asset. Joints that were posed keep their pose. */
BaStatus ba_scene_motion(BaScene, uint32_t asset, const char *bmot, uint32_t start);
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
typedef struct {
  float base_color[3], metallic, roughness, ior, specular, coat, coat_roughness;
  float transmission, sss, aniso, emission[3], emission_strength;
  float volume_absorption_color[3], volume_absorption_density;
  float volume_scatter_color[3], volume_scatter_density, volume_anisotropy;
  uint32_t thin_wall;
  float bump, noise_scale;
} BaPbr;
BaStatus ba_scene_pbr(BaScene, const char *name, const BaPbr *, uint32_t *material);
enum { BA_ALBEDO, BA_TANGENT_NORMAL, BA_ROUGHNESS, BA_METALLIC, BA_EMISSION };
BaStatus ba_scene_map(BaScene, uint32_t material, uint32_t channel, const char *path, float strength);
BaStatus ba_scene_uv_scale(BaScene, uint32_t material, float u, float v);
/* Edit a material's native graph. Its initial Principled node is 1. New
 * nodes receive stable material-local IDs. Constants and links replace each
 * other. Node and socket names use the case-sensitive Cycles vocabulary.
 * Only nodes reachable from the three outputs are sent to the worker. */
BaStatus ba_shader_node_add(BaScene, uint32_t mat, const char *type, uint32_t *node);
BaStatus ba_shader_set_float(BaScene, uint32_t mat, uint32_t node, const char *key, float value);
BaStatus ba_shader_set_int(BaScene, uint32_t mat, uint32_t node, const char *key, int32_t value);
BaStatus ba_shader_set_vec(BaScene, uint32_t mat, uint32_t node, const char *key, const float xyz[3]);
BaStatus ba_shader_set_str(BaScene, uint32_t mat, uint32_t node, const char *key, const char *value);
BaStatus ba_shader_set_bool(BaScene, uint32_t mat, uint32_t node, const char *key, uint32_t value);
BaStatus ba_shader_set_image(BaScene, uint32_t mat, uint32_t node, const char *path);
/* Nondecreasing positions in [0,1], four linear floats per stop. */
BaStatus ba_shader_set_ramp(BaScene, uint32_t mat, uint32_t node,
                            const float *pos, const float *rgba, size_t count);
BaStatus ba_shader_link(BaScene, uint32_t mat, uint32_t src, const char *output,
                        uint32_t dst, const char *input);
BaStatus ba_shader_output(BaScene, uint32_t mat, const char *slot, uint32_t src, const char *output);

enum { BA_FRONT, BA_BACK, BA_LEFT, BA_RIGHT, BA_TOP, BA_BOTTOM, BA_FACE_INDEX };
/* Axis in object space (-Y,+Y,-X,+X,+Z,-Z) or BA_FACE_INDEX+polygon.
 * Fractional center on projected bounds, radians CCW, aspect-fit within
 * size in metres (one zero side auto). Returns a parented overlay mesh. */
typedef struct { uint32_t face; float at_u, at_v, size_x, size_y, rotation; } BaDecal;
BaStatus ba_scene_decal(BaScene, uint32_t target, const char *path, const BaDecal *, uint32_t *mesh);
enum { BA_POINT_DOMAIN, BA_CORNER_DOMAIN, BA_FACE_DOMAIN };
/* count is the number of tuples before triangulation; components: 1, 3 or 4. */
BaStatus ba_mesh_set_attribute(BaScene, uint32_t mesh, const char *name, uint32_t domain,
                                uint32_t components, const float *data, size_t count);
/* Absolute local XYZ target, one per basis point. Additive weights; setting
 * a constant clears the key's linear animation track. */
BaStatus ba_mesh_add_shape_key(BaScene, uint32_t mesh, const char *name,
                                const float *xyz, size_t count, uint32_t *key);
BaStatus ba_mesh_set_shape_key(BaScene, uint32_t mesh, uint32_t key, float weight);
BaStatus ba_mesh_key_shape_key(BaScene, uint32_t mesh, uint32_t key, uint32_t frame, float weight);
enum { BA_RAY_CAMERA=1, BA_RAY_DIFFUSE=2, BA_RAY_GLOSSY=4, BA_RAY_TRANSMISSION=8,
       BA_RAY_VOLUME=16, BA_RAY_SHADOW=32, BA_RAY_ALL=63 };
BaStatus ba_object_set_visibility(BaScene, uint32_t mesh, uint32_t rays, uint32_t holdout,
                                  uint32_t shadow_catcher);
/* Hair curves. offsets[strands+1] starts at 0 and ends at count, at least two keys
 * per strand; radius tapers along the strand. */
BaStatus ba_scene_curves(BaScene, const char *name, uint32_t mat, const float *xyz,
                          const float *radius, size_t count, const uint32_t *offsets,
                          size_t strands, uint32_t *mesh);

/* Synchronous GPU bakes, frame zero included. Cloth: weights in [0,1],
 * one per point. Colliders are scene mesh IDs, evaluated each frame. */
enum { BA_COTTON_TWILL, BA_DENIM, BA_WOOL_COAT, BA_SILK, BA_LEATHER, BA_JERSEY, BA_LINEN };
#define BA_CUSTOM_FABRIC UINT32_MAX
typedef struct {
  uint32_t frames;
  float fps, gravity[3], wind[3], damping;
  uint32_t substeps, iterations;
  float thickness, self_distance, pin_compliance, speed_limit;
  uint32_t budget_mb, relax_pins, fabric;
  float kg_m2, stretch, shear, bend, drag, lift, friction;
} BaCloth;
/* Pins are one weight per vertex. In a live scene the mesh stays as it is in the
 * document, and the solved points take its place in every frame that is read or
 * rendered while the scene is open, as with garments; they are not saved with it.
 * Pins and colliders are sampled in every frame. Another solve replaces the last. */
BaStatus ba_scene_cloth(BaScene, uint32_t mesh, const BaCloth *, const float *pins,
                         size_t count, const uint32_t *colliders, size_t collider_count);
/* Volumetric XPBD: use cloth time/solver settings, pins and collider IDs.
 * Material order: flesh, muscle, foam, silicone, jelly, firm rubber;
 * UINT32_MAX selects the supplied SI coefficients. */
typedef struct {
  uint32_t resolution, material;
  float density, young, poisson, damping, friction;
} BaSoftBody;
BaStatus ba_scene_soft_body(BaScene, uint32_t mesh, const BaCloth *, const BaSoftBody *,
                             const float *pins, size_t count,
                             const uint32_t *colliders, size_t collider_count);
/* Optional rod dynamics on existing curves. Uniform native discretization
 * (16/32/64/128 segments per strand); spheres are world XYZR tuples. */
typedef struct {
  uint32_t frames;
  float fps;
  uint32_t substeps, iterations;
  float diameter, young, density, poisson, gravity[3], wind[3], tip_force[3], end_torque;
  float viscosity, air_density, cross_drag, axial_drag, exposure, friction, kinetic, margin;
  uint32_t elastic;
  float coupling, pressure, pitch;
} BaHair;
BaStatus ba_scene_hair(BaScene, uint32_t mesh, const BaHair *, const float *spheres, size_t count);

typedef struct {
  uint32_t frames;
  float fps, gravity[3];
  uint32_t substeps, iterations;
  uint64_t budget_bytes;
} BaRigid;
enum { BA_BODY_BOX, BA_BODY_SPHERE, BA_BODY_CAPSULE, BA_BODY_HULL, BA_BODY_MESH };
/* half: world half extents, sphere radius, or capsule radius/half segment.
 * Hull and mesh use the object's scaled geometry. Mass zero is kinematic.
 * In a live scene the dynamic bodies get linear location and rotation keys from
 * frame 0 on, which are saved with it. They must have no parent, constraints or
 * keys of their own; another bake replaces the keys of the last. */
typedef struct {
  BaScene scene;
  uint32_t id, shape;
  float half[3], mass, velocity[3], angular_velocity[3], friction, restitution;
  float linear_damping, angular_damping;
} BaBody;
BaStatus ba_scene_rigid(BaScene, const BaRigid *, const BaBody *, size_t count);

BaStatus ba_scene_hdri(BaScene, const char *path, float strength, float rotation);
BaStatus ba_scene_sky(BaScene scene, float r, float g, float b);
/* Multiple-scattering sky replaces the constant background for Cycles. */
BaStatus ba_scene_atmosphere(BaScene scene, float elevation, float rotation,
                             float aerosol, float strength);
typedef struct {
  float eye[3], target[3], lens_mm, focus_m, fstop;
  /* Frame units. Zero disables. Explicit [open,close] wins over centered
   * shutter duration. Intervals must start, end or center at frame time. */
  float shutter, shutter_open, shutter_close;
  uint32_t continuous; /* interpolate to this shot from previous camera */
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
/* UINT32_MAX keeps native per-layer optics. custom=0 inherits the preset.
 * A scene of zero selects an analytic box; otherwise freeze mesh id in world space. */
#define BA_NATIVE_OPTICS UINT32_MAX
typedef struct {
  uint32_t custom;
  float ior, roughness, transmission, sss, base_color[3];
  float absorption_color[3], absorption_density, scatter_color[3], scatter_density;
  float anisotropy, coat, coat_roughness;
} BaLiquidLook;
typedef struct {
  BaScene scene;
  uint32_t id, sticky;
  float center[3], half_extents[3];
} BaCollider;
BaStatus ba_scene_fluid(BaScene, const char *preset, uint32_t material,
                        const BaJet *, const BaLiquidLook *, const BaCollider *obstacles,
                        size_t count, uint32_t particles_per_cell, float jitter);
enum {
  BA_OBSTACLE_STICKY = 1,
  BA_OBSTACLE_KIND_MASK = 0xff << 8,
  BA_OBSTACLE_STATIC = 0,
  BA_OBSTACLE_DEFORMING_MESH = 1 << 8,
  BA_OBSTACLE_ACTOR = 2 << 8,
  /* BA_OBSTACLE_SPHERE: scene = 0, id = 0, center = center[3],
   * half_extents = { radius, 0, 0 }. */
  BA_OBSTACLE_SPHERE = 3 << 8,
  /* BA_OBSTACLE_CAPSULE: scene = 0, center = a[3], half_extents = b[3],
   * id = IEEE-754 binary32 bits of radius, e.g.
   * memcpy(&ob.id, &radius, sizeof(radius)); */
  BA_OBSTACLE_CAPSULE = 4 << 8
};
typedef struct {
  BaScene scene;
  uint32_t id, sticky; /* bit 0: sticky; bits 8..15: BA_OBSTACLE_* kind */
  float center[3], half_extents[3]; /* sphere: center + radius in [0]; capsule: a + b */
  float adhesion, friction; /* negative inherits domain default */
} BaObstacle;
/* Emitter kinds: 0=Jet, 1=Box, 2=Sphere, 3=Cylinder, 4=MeshVolume, 5=MeshSurface, 6=CrownRing, 7=WallSplat. */
typedef struct {
  BaScene scene;
  uint32_t kind, id, continuous, start_frame, end_frame, particles_per_cell;
  float p0[3], p1[3], velocity[3], r0, r1, spread, turbulence, jitter;
} BaEmitter;
typedef struct {
  float min[3], max[3];
  uint32_t grid[3];
  float fps;
  uint32_t particles_per_cell;
  float jitter, rate, weber, eject;
  uint32_t custom_adhesion;
  float adhesion_strength, contact_angle_deg, wall_friction, yield_stress, detach_velocity, band_voxels, pin_noise;
  uint32_t custom_splash, splash_enabled;
  float velocity_threshold, crest_threshold, radius_min_m, radius_max_m, lifetime_s, air_drag;
  uint32_t max_particles, max_whitewater;
  float viscosity, surface_tension;
} BaLiquidDomain;
BaStatus ba_scene_liquid(BaScene, const char *preset, uint32_t material,
                         const BaLiquidDomain *, const BaLiquidLook *,
                         const BaEmitter *emitters, size_t emitter_count,
                         const BaObstacle *obstacles, size_t obstacle_count);
typedef struct {
  float tint[3], width, opacity, roughness, glint;
  uint32_t show_streaks, override_optics;
  float shutter_angle, min_mm, max_mm, gust, shear, splash, depth_mm;
  uint32_t resolution;
  float shape_noise, wet_rim_m;
  uint32_t preroll, water_grid[2];
  float water_origin[2], water_size[2], water_depth, water_z, drag;
  uint32_t film_grid[2];
  float film_origin[3], film_u[3], film_v[3], film_size[2], viscosity, tension;
  float surface_origin[3], surface_u[3], surface_v[3], surface_size[2];
  uint32_t count, sliding;
  float mist;
} BaWeather;
/* A null weather pointer keeps the native rain preset. Zero grids and count
 * disable shallow water, thin film and surface drops respectively. */
BaStatus ba_scene_weather(BaScene, const char *preset, uint32_t material,
                          const BaRain *, const BaLiquidLook *, const BaWeather *,
                          const char *puddle_preset, const char *surface_preset);
typedef struct {
  float min[3], max[3];
  uint32_t grid[3];
  float fps, center[3], radius;
  uint32_t first, last;
  float density, temperature_k, speed, emission_rate, color[3], density_scale, anisotropy, threshold;
} BaSmoke;
BaStatus ba_scene_smoke(BaScene, const BaSmoke *, uint32_t *source);
BaStatus ba_scene_vdb(BaScene, uint32_t source, uint32_t frame, const char *path);
/* Native liquid/spray cache. Frame numbers are the cache's own numbers. */
BaStatus ba_scene_sequence(BaScene scene, uint32_t material, const char *directory);
BaStatus ba_scene_frame(BaScene scene, uint32_t frame);
typedef struct {
  uint32_t width, height, samples, columns;
  float shutter; /* zero inherits the camera, positive overrides duration */
} BaFilm;
/* columns = 0: one still. Otherwise a labeled sheet in requested order.
 * Device and worker discovery as for ba_render_bsg1 with NULL worker. */
BaStatus ba_scene_render(BaScene scene, const BaFilm *film, const char *device,
                         const uint32_t *frames, size_t count, const char *png);
/* Same as ba_scene_render, with optional OpenImageDenoise (denoise: 0 or 1). */
BaStatus ba_scene_render_ex(BaScene scene, const BaFilm *film, const char *device,
                            const uint32_t *frames, size_t count, uint32_t denoise,
                            const char *png);

/* Single frame, columns=0. Bake ignores shutter. filter is optional CSV of
 * DIRECT,INDIRECT,COLOR. Output .png or .exr. Named AOV CSV needs EXR;
 * standalone "ao" and "clay" are material override renders (PNG or EXR). */
BaStatus ba_scene_bake(BaScene, const BaFilm *, const char *device, uint32_t frame,
                        uint32_t mesh, const char *type, uint32_t margin, const char *filter,
                        const char *out);
BaStatus ba_scene_render_aovs(BaScene, const BaFilm *, const char *device, uint32_t frame,
                               const char *passes, const char *out);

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

/* Scene-owned images; copy width*height interleaved RGBA tuples, top row first.
 * space is an OCIO name. alpha: straight, premul, none or auto. The new raw
 * BARGBA01 asset requires a matching Cycles worker. No image files are staged. */
BaStatus ba_image_from_rgba8(BaScene scene, const char *name, uint32_t width, uint32_t height,
                             const uint8_t *rgba, const char *space, const char *alpha, uint32_t *id);
BaStatus ba_image_from_rgba32f(BaScene scene, const char *name, uint32_t width, uint32_t height,
                               const float *rgba, const char *space, const char *alpha, uint32_t *id);
BaStatus ba_image_load(BaScene scene, const char *path, const char *space, const char *alpha, uint32_t *id);
BaStatus ba_image_save_png(BaScene scene, uint32_t image, const char *path);
/* Sparse UDIM: count distinct (number >= 1001, single image ID) pairs. */
BaStatus ba_image_udim(BaScene scene, const char *name, const uint32_t (*tiles)[2], size_t count,
                       const char *space, const char *alpha, uint32_t *id);
BaStatus ba_shader_set_image_id(BaScene scene, uint32_t mat, uint32_t node, uint32_t image);
BaStatus ba_scene_map_image(BaScene scene, uint32_t mat, uint32_t channel, uint32_t image, float strength);
/* UVMap is active; read other names with Attribute ".cycles.uv.NAME" Vector.
 * smart packs signed axes, angle packs face charts, box overlays axis projections.
 * margin is a fraction of each chart cell in [0,0.5). */
BaStatus ba_mesh_set_uv_named(BaScene scene, uint32_t mesh, const char *name, const float *uv, size_t corners);
BaStatus ba_mesh_uv_unwrap(BaScene scene, uint32_t mesh, const char *name, const char *method, float margin);
/* CPU photo tools: sRGB RGBA8 in, new sRGB RGBA8 image ID out. Quad in
 * top-left, top-right, bottom-right, bottom-left pixel-centre coordinates. */
BaStatus ba_texture_extract(BaScene scene, uint32_t image, const double quad[8],
                            uint32_t width, uint32_t height, uint32_t *id);
BaStatus ba_texture_delight(BaScene scene, uint32_t image, float strength, float specular_suppress, uint32_t *id);
typedef struct {
  uint32_t image;
  float eye[3], target[3], up[3], focal[2], center[2], ortho_width;
  uint32_t custom_center;
} BaPhoto;
/* focal and center in pixels. center defaults to image centre. Set ortho_width
 * in metres instead of focal for an orthographic photo. Uses evaluated world geometry. */
BaStatus ba_texture_project(BaScene scene, uint32_t mesh, const char *uv_name, const BaPhoto *views,
                            size_t count, uint32_t size, uint32_t gutter, uint32_t *id, double *coverage_pct);

/* Inspection. An empty ID list selects all visible meshes. No camera edits.
 * four_angles, six_angles, or turntable (steps > 0); film dimensions per tile.
 * Rulers appear only on orthographic views. */
BaStatus ba_scene_find_mesh(BaScene scene, const char *name, uint32_t *id);
BaStatus ba_scene_views(BaScene scene, const BaFilm *film, const char *device, uint32_t frame,
                        const char *preset, const uint32_t *ids, size_t count,
                        uint32_t rulers, uint32_t steps, const char *png);
/* Current frame. Azimuth zero is front (-Y), positive toward +X, angles
 * in radians. Project XYZ to (x,y,axial depth metres), origin top-left;
 * inverse=1 reverses that mapping. Perspective, sensor auto-fit 36mm. */
BaStatus ba_camera_fit(BaScene scene, const uint32_t *ids, size_t count, uint32_t width, uint32_t height,
                       float azimuth, float elevation, float fill, float lens_mm, BaCamera *out);
BaStatus ba_camera_project(const BaCamera *camera, uint32_t width, uint32_t height,
                           const float input[3], uint32_t inverse, float out[3]);
typedef struct {
  double signed_distance, surface_distance, p_a[3], p_b[3];
  uint32_t intersects;
} BaClearance;
typedef struct { uint32_t a, b; BaClearance contact; } BaOverlap;
typedef struct { double a[3], b[3]; } BaSegment;
/* Exact closest points; negative signed distance is the shared spatial
 * kernel's witnessed penetration (not a general minimum translation vector). */
BaStatus ba_spatial_clearance_exact(BaScene scene, uint32_t a, uint32_t b, BaClearance *out);
/* Variable results: pass NULL,0 to query required; resize and retry on
 * BA_BUFFER_TOO_SMALL. Overlaps excludes mere contact. Section emits
 * world-space triangle cut segments, excluding coplanar triangles. */
BaStatus ba_spatial_overlaps(BaScene scene, const uint32_t *ids, size_t count,
                             BaOverlap *out, size_t capacity, size_t *required);
BaStatus ba_spatial_section(BaScene scene, uint32_t mesh, const double origin[3], const double normal[3],
                            BaSegment *out, size_t capacity, size_t *required);

typedef struct {
  uint32_t width, height;
  double mean_luma, min_luma, max_luma, std_luma, clipped_pct;
  uint32_t is_blank;
} BaImageStats;
typedef struct {
  double psnr_db, ssim, mse, mean_abs_diff, max_abs_diff, changed_pct;
  uint32_t bbox_2d[4];
  float bbox_3d[6];
  uint32_t has_2d, has_3d;
} BaDiff;
/* Display RGB8 in 0..1, including alpha if either image is translucent.
 * PSNR +inf for identical pixels. SSIM on 8x8 luma windows. Inclusive
 * [xmin,ymin,xmax,ymax] pixel bounds. Scene comparisons also return world
 * [minXYZ,maxXYZ] of added/removed/moved triangles; test has_2d/has_3d. */
BaStatus ba_image_stats(const char *path, BaImageStats *out);
BaStatus ba_image_diff(const char *before, const char *after, const char *heatmap_png, BaDiff *out);
BaStatus ba_visual_diff(const char *before, const char *after, const char *sheet_png, BaDiff *out);
BaStatus ba_visual_diff_scenes(BaScene before, uint32_t frame_a, BaScene after, uint32_t frame_b,
                               const BaFilm *film, const char *device, const char *sheet_png, BaDiff *out);

/* Warm-session delta editing helpers: lookup & update materials, lights and meshes in place. */
BaStatus ba_scene_find_material(BaScene scene, const char *name, uint32_t *id);
BaStatus ba_scene_set_pbr(BaScene scene, uint32_t material, const BaPbr *pbr);
BaStatus ba_scene_clear_lights(BaScene scene);
BaStatus ba_scene_set_light(BaScene scene, uint32_t index, const BaLight *light);
BaStatus ba_scene_light_count(BaScene scene, uint32_t *count);
BaStatus ba_scene_remove_mesh(BaScene scene, uint32_t mesh);

/* Film workbench: warm sequence render, native ba-edit video/audio encoding,
 * and single-call beat stills + labeled contact sheets. */
enum {
  BA_SEQ_PNG = 0,
  BA_SEQ_EXR = 1,
};

enum {
  BA_VIDEO_PREVIEW = 0,
  BA_VIDEO_MASTER  = 1,
  BA_VIDEO_SOCIAL  = 2,
  BA_VIDEO_PRORES  = 3,
};

enum {
  BA_SHEET_GRID     = 0,
  BA_SHEET_HERO_TOP = 1,
};

/* Optional progress callback invoked after each rendered or resumed frame.
 * Return 0 to continue, non-zero to cancel cleanly. */
typedef int32_t (*BaProgressFn)(
    uint32_t frame_index,
    uint32_t total_frames,
    uint32_t frame_number,
    double elapsed_ms,
    const char *path,
    void *user_data);

typedef struct {
  uint32_t start_frame;
  uint32_t end_frame;
  uint32_t step;          /* 0 defaults to 1 */
  uint32_t format;        /* BA_SEQ_PNG (0) or BA_SEQ_EXR (1) */
  uint32_t overwrite;     /* 0 = resume (skip existing non-empty), 1 = overwrite */
  uint32_t denoise;       /* 0 = raw Cycles, 1 = OpenImageDenoise */
  uint32_t log_progress;  /* 0 = quiet, 1 = print progress lines to stderr */
} BaSequenceOptions;

typedef struct {
  const char *path;
  double start_seconds;
  float gain_db;
} BaAudioTrack;

typedef struct {
  uint32_t fps_num;       /* 0 defaults to 24 */
  uint32_t fps_den;       /* 0 defaults to 1 */
  uint32_t preset;        /* BA_VIDEO_PREVIEW..BA_VIDEO_PRORES */
  uint32_t crf;           /* 0 = preset default, or 1..=51 */
} BaVideoOptions;

typedef struct {
  uint32_t frame;
  const char *label;      /* nullable/empty -> auto "F%03u" */
} BaBeatMark;

typedef struct {
  uint32_t layout;        /* BA_SHEET_GRID (0) or BA_SHEET_HERO_TOP (1) */
  uint32_t columns;       /* 0 = auto */
  uint32_t denoise;       /* 0 = raw Cycles, 1 = OpenImageDenoise */
  uint32_t log_progress;  /* 0 = quiet, 1 = print progress lines to stderr */
  const char *title;      /* nullable optional contact-sheet header title */
} BaBeatsOptions;

BaStatus ba_scene_render_sequence(
    BaScene scene,
    const BaFilm *film,
    const char *device,
    const char *out_dir,
    const char *pattern,
    const uint32_t *sparse_frames,
    size_t sparse_count,
    const BaSequenceOptions *options,
    BaProgressFn progress_cb,
    void *progress_user_data);

BaStatus ba_edit_encode_video(
    const char *const *frame_paths,
    size_t frame_count,
    const BaAudioTrack *audio_tracks,
    size_t audio_count,
    const BaVideoOptions *options,
    const char *out_path);

BaStatus ba_edit_encode_sequence(
    const char *frames_dir,
    const char *pattern,
    uint32_t start_frame,
    uint32_t end_frame,
    uint32_t step,
    const BaAudioTrack *audio_tracks,
    size_t audio_count,
    const BaVideoOptions *options,
    const char *out_path);

BaStatus ba_scene_render_video(
    BaScene scene,
    const BaFilm *film,
    const char *device,
    const char *keep_frames_dir,
    const BaSequenceOptions *seq_options,
    const BaAudioTrack *audio_tracks,
    size_t audio_count,
    const BaVideoOptions *video_options,
    const char *out_path,
    BaProgressFn progress_cb,
    void *progress_user_data);

BaStatus ba_scene_render_beats(
    BaScene scene,
    const BaFilm *film,
    const char *device,
    const char *out_dir,
    const BaBeatMark *beats,
    size_t beat_count,
    const BaBeatsOptions *options,
    BaProgressFn progress_cb,
    void *progress_user_data);

/* Complete Blood SDK Subsystem C ABI: in-place mesh update, BMesh & modifier stack,
 * keyframed lights/world/fog/camera/constraints/F-curves, dynamics/force-fields/fire VDB,
 * OCIO/glare/EXR/GPU-bake, and universal asset I/O. */

enum {
  BA_MOD_SUBSURF = 0,
  BA_MOD_BEVEL = 1,
  BA_MOD_SOLIDIFY = 2,
  BA_MOD_DISPLACE = 3,
  BA_MOD_SHRINKWRAP = 4,
  BA_MOD_DATA_TRANSFER = 5,
  BA_MOD_ARMATURE = 6,
  BA_MOD_MASK = 7,
  BA_MOD_MESH_SEQUENCE_CACHE = 8
};

enum {
  BA_INTERP_LINEAR = 0,
  BA_INTERP_BEZIER = 1,
  BA_INTERP_STEP = 2
};

enum {
  BA_CONSTRAINT_TRACK_TO = 0,
  BA_CONSTRAINT_COPY_TRANSFORMS = 1,
  /* The object stays where it is and goes with the target from the current frame on. */
  BA_CONSTRAINT_CHILD_OF = 2
};

enum {
  BA_FORCE_WIND = 0,
  BA_FORCE_GRAVITY = 1,
  BA_FORCE_TURBULENCE = 2,
  BA_FORCE_VORTEX = 3
};

typedef struct BaModifierSpec {
  uint32_t kind;
  float param0;
  float param1;
  float param2;
  float param3;
  uint32_t count;
  uint32_t flags;
  uint32_t target_id;
  const char *text;
} BaModifierSpec;

typedef struct BaWorldFog {
  float density;
  float anisotropy;
  float tint[3];
  float emission_color[3];
  float emission_strength;
  float start_m;
  float falloff_m;
} BaWorldFog;

typedef struct BaWorldSky {
  float elevation;
  float rotation;
  float altitude;
  float air_density;
  float aerosol_density;
  float ozone_density;
  float sun_size;
  float sun_intensity;
  uint32_t sun_disc;
  float strength;
} BaWorldSky;

typedef struct BaCameraEx {
  uint32_t projection;
  uint32_t sensor_fit;
  float sensor_x_mm;
  float sensor_y_mm;
  float shift_x;
  float shift_y;
  float ortho_scale;
  float near;
  float far;
  uint32_t blades;
  float blade_rotation;
  float aperture_ratio;
} BaCameraEx;

typedef struct BaForceField {
  uint32_t kind;
  float strength;
  float direction[3];
  float origin[3];
  float noise_scale;
  float falloff;
} BaForceField;

typedef struct BaColliderConfig {
  uint32_t mesh_id;
  float friction;
  float sticky;
  float thickness;
} BaColliderConfig;

typedef struct BaGasEmitter {
  uint32_t shape;
  float center[3];
  float size[3];
  float density;
  float temperature_k;
  float fuel;
  float speed;
  float emission_rate;
  uint32_t start_frame;
  uint32_t end_frame;
} BaGasEmitter;

typedef struct BaSmokeEx {
  float min[3];
  float max[3];
  uint32_t grid[3];
  float fps;
  uint32_t preset;
  uint32_t open_boundaries;
  float gravity[3];
  float wind[3];
  float vortex_strength;
  float buoyancy_alpha;
  float buoyancy_beta;
  float vorticity;
  float density_dissipation;
  float temp_cooling;
  float burn_rate;
  float heat_release_k;
  float soot_rate;
  float expansion_rate;
  float color[3];
  float density_scale;
  float anisotropy;
  float threshold;
  float emission_strength;
  float emission_color[3];
  float blackbody_intensity;
  float blackbody_tint[3];
  float temperature_scale;
} BaSmokeEx;

typedef struct BaColorConfig {
  const char *view_transform;
  const char *look;
  float exposure;
  float gamma;
} BaColorConfig;

typedef struct BaGlareConfig {
  uint32_t enabled;
  float threshold;
  float mix;
  uint32_t size;
  float intensity;
  float tint[3];
} BaGlareConfig;

typedef struct BaBakeConfig {
  uint32_t target_id;
  uint32_t high_id;
  uint32_t cage_id;
  uint32_t resolution;
  uint32_t map_kind;
  uint32_t directx;
  uint32_t aa;
  uint32_t ao_samples;
  float ao_distance;
  float cage_extrusion;
  float max_ray_distance;
  uint32_t margin_px;
  uint32_t format;
} BaBakeConfig;

BaStatus ba_scene_update_mesh(BaScene scene, uint32_t mesh_id, const float *xyz, size_t xyz_len,
                              const float *normals, size_t normals_len, const uint32_t *indices,
                              size_t indices_len);
BaStatus ba_mesh_bevel(BaScene scene, uint32_t id, float width, uint32_t segments, float profile,
                       uint32_t affect_verts);
BaStatus ba_mesh_subdivide(BaScene scene, uint32_t id, uint32_t cuts, float smoothness);
BaStatus ba_mesh_extrude(BaScene scene, uint32_t id, float ox, float oy, float oz, float scale);
BaStatus ba_mesh_solidify(BaScene scene, uint32_t id, float thickness, float offset);
BaStatus ba_mesh_smooth_verts(BaScene scene, uint32_t id, float factor, uint32_t iterations);
BaStatus ba_mesh_recalc_normals(BaScene scene, uint32_t id, uint32_t inside);
BaStatus ba_mesh_merge_by_distance(BaScene scene, uint32_t id, float distance);
BaStatus ba_mesh_remesh(BaScene scene, uint32_t id, float voxel_size);
BaStatus ba_mesh_decimate(BaScene scene, uint32_t id, float ratio);
BaStatus ba_mesh_shrinkwrap(BaScene scene, uint32_t id, uint32_t target_id, float offset);
BaStatus ba_mesh_array(BaScene scene, uint32_t id, uint32_t count, float ox, float oy, float oz);
BaStatus ba_mesh_mirror_axes(BaScene scene, uint32_t id, uint32_t axis_mask);
BaStatus ba_mesh_add_modifier(BaScene scene, uint32_t id, const char *name,
                              const BaModifierSpec *spec);
BaStatus ba_mesh_clear_modifiers(BaScene scene, uint32_t id);
BaStatus ba_mesh_set_vertex_group(BaScene scene, uint32_t id, const char *name,
                                  const float *weights, size_t count);
BaStatus ba_mesh_set_creases(BaScene scene, uint32_t id, const float *values, size_t count);
BaStatus ba_mesh_set_sharp_edges(BaScene scene, uint32_t id, const uint32_t *edges,
                                 size_t pair_count);
BaStatus ba_scene_add_light(BaScene scene, const BaLight *light, uint32_t *out_id);
BaStatus ba_light_key_energy(BaScene scene, uint32_t id, uint32_t frame, float watts);
BaStatus ba_light_key_color(BaScene scene, uint32_t id, uint32_t frame, float r, float g, float b);
BaStatus ba_light_key_temperature(BaScene scene, uint32_t id, uint32_t frame, float kelvin);
BaStatus ba_light_set_spread(BaScene scene, uint32_t id, float radians);
BaStatus ba_light_set_visibility(BaScene scene, uint32_t id, uint32_t mask);
/* Link a light to these objects alone, or with exclude = 1 to all but these, in
 * place of its links so far. BA_LINK_LIGHT: what it shines on. BA_LINK_SHADOW: what
 * casts a shadow in its light. Both may be given. Excluding no objects removes the
 * links. Children of an object are not included. Needs an engine-backed scene
 * (`ba run` or ba_scene_open_native). */
enum { BA_LINK_LIGHT = 1, BA_LINK_SHADOW = 2 };
BaStatus ba_light_link(BaScene scene, uint32_t id, uint32_t links, const uint32_t *objects,
                       size_t count, uint32_t exclude);
BaStatus ba_scene_world_fog(BaScene scene, const BaWorldFog *cfg);
BaStatus ba_scene_world_sky(BaScene scene, const BaWorldSky *cfg);
BaStatus ba_scene_world_hdri_ex(BaScene scene, const char *path, float strength, float rotation,
                                const float *tint_rgb);
BaStatus ba_scene_camera_set_ex(BaScene scene, const BaCameraEx *cfg);
BaStatus ba_camera_key_loc(BaScene scene, uint32_t frame, float x, float y, float z);
BaStatus ba_camera_key_target(BaScene scene, uint32_t frame, float x, float y, float z);
BaStatus ba_camera_key_lens(BaScene scene, uint32_t frame, float lens_mm);
BaStatus ba_camera_key_dof(BaScene scene, uint32_t frame, float focus_m, float fstop);
BaStatus ba_camera_set_shutter(BaScene scene, float shutter);
BaStatus ba_anim_set_interpolation(BaScene scene, uint32_t id, uint32_t channel, uint32_t mode);
BaStatus ba_object_add_constraint(BaScene scene, uint32_t id, uint32_t kind, uint32_t target_id,
                                  float influence, uint32_t track_axis, uint32_t up_axis);
BaStatus ba_object_clear_constraints(BaScene scene, uint32_t id);
BaStatus ba_scene_add_force_field(BaScene scene, const BaForceField *cfg);
BaStatus ba_scene_clear_force_fields(BaScene scene);
BaStatus ba_scene_cloth_vgroup(BaScene scene, uint32_t id, const BaCloth *cfg,
                               const char *pin_group, const uint32_t *colliders, size_t count);
BaStatus ba_scene_cloth_ex(BaScene scene, uint32_t id, const BaCloth *cfg, const float *pins,
                           size_t pin_count, const BaColliderConfig *colliders,
                           size_t collider_count);
BaStatus ba_scene_soft_body_vgroup(BaScene scene, uint32_t id, const BaCloth *cfg,
                                   const BaSoftBody *solid, const char *pin_group,
                                   const uint32_t *colliders, size_t count);
BaStatus ba_scene_hair_ex(BaScene scene, uint32_t id, const BaHair *cfg, const float *spheres,
                          size_t sphere_count, const uint32_t *collider_meshes, size_t mesh_count);
BaStatus ba_scene_smoke_ex(BaScene scene, const BaSmokeEx *cfg, const BaGasEmitter *emitters,
                           size_t emitter_count, const uint32_t *colliders, size_t collider_count,
                           uint32_t *out_id);
BaStatus ba_scene_set_color_config(BaScene scene, const BaColorConfig *cfg);
/* The curves of the colour management, as Blender's use_curve_mapping: they act on
 * scene-linear colour, before exposure and view transform. Part of the scene like the view:
 * every render and export uses them, and a saved file keeps them. Off unless set. */
typedef struct {
  float x, y;
  uint32_t handle; /* BA_CURVE_AUTO bends smoothly, _AUTO_CLAMPED without overshoot, _VECTOR is straight */
} BaCurvePoint;
typedef struct {
  uint32_t struct_size; /* sizeof(BaViewCurves) */
  /* BA_TONE_STANDARD: each channel through its own curve and then the combined one, which
   * may change the hue. BA_TONE_FILMLIKE: the combined curve alone, keeping the hue. */
  uint32_t tone;
  uint32_t extend;    /* past the ends: BA_CURVE_EXTRAPOLATED goes on straight, _HORIZONTAL level */
  uint32_t counts[4]; /* points of the red, green, blue and combined curve; 0 changes nothing */
  /* What the curves see as 0 and 1. White lies above black. */
  float black_level[3], white_level[3];
} BaViewCurves;
enum { BA_TONE_STANDARD = 0, BA_TONE_FILMLIKE = 1 };
enum { BA_CURVE_EXTRAPOLATED = 0, BA_CURVE_HORIZONTAL = 1 };
enum { BA_CURVE_AUTO = 0, BA_CURVE_AUTO_CLAMPED = 1, BA_CURVE_VECTOR = 2 };
/* points holds all four curves one after the other, each from left to right; they may lie
 * outside 0 to 1. Null curves turn them off again. */
BaStatus ba_scene_set_view_curves(BaScene scene, const BaViewCurves *curves,
                                  const BaCurvePoint *points, size_t count);
/* How far light travels and how it is sampled. Part of the scene: every render
 * and export uses it, and Baku saves it. Set struct_size, read, change, write back. */
typedef struct {
  uint32_t struct_size; /* sizeof(BaRenderSettings) */
  /* 0..1024. max_bounces limits the sum of the others, transparent apart. Hair
   * counts as glossy. */
  uint32_t max_bounces, diffuse_bounces, glossy_bounces, transmission_bounces;
  uint32_t transparent_max_bounces;
  float clamp_direct, clamp_indirect; /* brightest single sample, 0 = no limit */
  float adaptive_threshold;           /* noise at which a pixel is done, 0..1, 0 = automatic */
  uint32_t denoise_prefilter;         /* BA_PREFILTER_*, used when denoising */
} BaRenderSettings;
enum { BA_PREFILTER_NONE = 1, BA_PREFILTER_FAST = 2, BA_PREFILTER_ACCURATE = 3 };
/* Need an engine-backed scene (`ba run` or ba_scene_open_native). A successful
 * set keeps ba_last_error, so settings can be put back after a failed render. */
BaStatus ba_scene_get_render_settings(BaScene scene, BaRenderSettings *settings);
BaStatus ba_scene_set_render_settings(BaScene scene, const BaRenderSettings *settings);
/* Set the thread-local scoped preview engine ("CYCLES", "", "WORKBENCH",
 * "BLENDER_WORKBENCH", or "WIREFRAME") without mutating scene SDNA. Writes the
 * previous tag (0=CYCLES, 1=WORKBENCH, 2=WIREFRAME) to out_prev if non-null.
 * A successful set keeps ba_last_error. */
BaStatus ba_scene_set_film_engine(BaScene scene, const char *engine_name, uint32_t *out_prev);
BaStatus ba_scene_set_glare(BaScene scene, const BaGlareConfig *cfg);
BaStatus ba_image_apply_glare(const char *in_path, const BaGlareConfig *cfg, const char *out_path);
BaStatus ba_scene_render_exr(BaScene scene, const BaFilm *film, const char *device, uint32_t frame,
                             const char *passes, uint32_t denoise, uint32_t transparent_film,
                             const char *path);
BaStatus ba_scene_bake_selected(BaScene scene, uint32_t frame, const BaBakeConfig *cfg,
                                const char *out_path);
BaStatus ba_scene_import_asset(BaScene scene, const char *path, uint32_t *out_asset_id);
BaStatus ba_scene_export_asset(BaScene scene, uint32_t frame, const char *path);

/* Direct NativeEngine Scene Query & In-Place Mutation ABI */
enum {
  BA_OBJ_UNKNOWN = 0, BA_OBJ_MESH = 1, BA_OBJ_CURVE = 2, BA_OBJ_LIGHT = 3,
  BA_OBJ_CAMERA = 4, BA_OBJ_EMPTY = 5, BA_OBJ_ARMATURE = 6, BA_OBJ_TEXT = 7,
  BA_OBJ_VOLUME = 8, BA_OBJ_CURVES = 9, BA_OBJ_POINTCLOUD = 10, BA_OBJ_LATTICE = 11,
  BA_OBJ_SPEAKER = 12, BA_OBJ_LIGHTPROBE = 13
};

enum {
  BA_ALIGN_CENTER = 0, BA_ALIGN_MIN = 1, BA_ALIGN_MAX = 2,
  BA_ALIGN_MIN_TO_MAX = 3, BA_ALIGN_MAX_TO_MIN = 4
};

enum {
  BA_MAT_METALLIC = 0, BA_MAT_ROUGHNESS = 1, BA_MAT_IOR = 2, BA_MAT_ALPHA = 3,
  BA_MAT_SUBSURFACE = 4, BA_MAT_SUBSURFACE_SCALE = 5, BA_MAT_SPECULAR = 6,
  BA_MAT_ANISOTROPIC = 7, BA_MAT_TRANSMISSION = 8, BA_MAT_COAT = 9,
  BA_MAT_COAT_ROUGHNESS = 10, BA_MAT_COAT_IOR = 11, BA_MAT_SHEEN = 12,
  BA_MAT_SHEEN_ROUGHNESS = 13, BA_MAT_EMISSION_STRENGTH = 14,
  BA_MAT_THIN_FILM_THICKNESS = 15, BA_MAT_THIN_FILM_IOR = 16,
  BA_MAT_DIFFUSE_ROUGHNESS = 17
};

enum {
  BA_MAT_BASE_COLOR = 100, BA_MAT_EMISSION_COLOR = 101, BA_MAT_SPECULAR_TINT = 102,
  BA_MAT_COAT_TINT = 103, BA_MAT_SHEEN_TINT = 104, BA_MAT_SUBSURFACE_RADIUS = 105
};

#define BA_INVALID_ID 0xFFFFFFFFu

typedef struct BaSceneInfo {
  uint32_t object_count;
  uint32_t mesh_count;
  uint32_t material_count;
  uint32_t light_count;
  uint32_t camera_count;
  uint32_t collection_count;
  int32_t frame_current;
  int32_t frame_start;
  int32_t frame_end;
  uint32_t fps;
  float fps_base;
  uint32_t has_active_camera;
  uint32_t active_camera_id;
  uint32_t has_bounds;
  float bounds_min[3];
  float bounds_max[3];
  uint64_t total_vertices;
  uint64_t total_faces;
  uint32_t is_engine_backed;
  uint32_t _pad;
} BaSceneInfo;

typedef struct BaBounds {
  float min[3];
  float max[3];
} BaBounds;

BaStatus ba_scene_open_native(const char *path, BaScene *out);
BaStatus ba_scene_info(BaScene scene, BaSceneInfo *out);
BaStatus ba_scene_get_frame(BaScene scene, int32_t *out_frame);
BaStatus ba_scene_set_frame_range(BaScene scene, int32_t start, int32_t end);
BaStatus ba_scene_set_fps(BaScene scene, uint32_t fps, float fps_base);
BaStatus ba_scene_find_object(BaScene scene, const char *name, uint32_t *out_id);
BaStatus ba_scene_objects(BaScene scene, const char *pattern, uint32_t *out_ids, size_t cap,
                              size_t *out_len);
BaStatus ba_scene_selected(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
BaStatus ba_scene_set_selected(BaScene scene, const uint32_t *ids, size_t count,
                              uint32_t active_id);
BaStatus ba_scene_find_collection(BaScene scene, const char *name, uint32_t *out_id);
BaStatus ba_scene_collections(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
BaStatus ba_collection_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
BaStatus ba_collection_objects(BaScene scene, uint32_t id, uint32_t recursive, uint32_t *out_ids,
                              size_t cap, size_t *out_len);
BaStatus ba_scene_materials(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
BaStatus ba_scene_lights(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
BaStatus ba_scene_cameras(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
/* Links once: after BA_BUFFER_TOO_SMALL the same call with more room gets the ids. */
BaStatus ba_scene_link_asset(BaScene scene, const char *blend_path, const char *name,
                              uint32_t make_override, uint32_t *out_ids, size_t cap,
                              size_t *out_len);
BaStatus ba_object_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap, size_t *out_len);
BaStatus ba_object_kind(BaScene scene, uint32_t id, uint32_t *out_kind);
BaStatus ba_object_bounds(BaScene scene, uint32_t id, uint32_t evaluated, BaBounds *out);
BaStatus ba_object_get_pos(BaScene scene, uint32_t id, float out_xyz[3]);
BaStatus ba_object_get_rot(BaScene scene, uint32_t id, float out_xyz[3]);
BaStatus ba_object_get_scale(BaScene scene, uint32_t id, float out_xyz[3]);
BaStatus ba_object_move_by(BaScene scene, uint32_t id, float dx, float dy, float dz);
BaStatus ba_object_rotate_by(BaScene scene, uint32_t id, float drx, float dry, float drz);
BaStatus ba_object_get_parent(BaScene scene, uint32_t id, uint32_t *out_has_parent,
                              uint32_t *out_parent_id);
BaStatus ba_object_unparent(BaScene scene, uint32_t id);
BaStatus ba_object_children(BaScene scene, uint32_t id, uint32_t *out_ids, size_t cap,
                              size_t *out_len);
BaStatus ba_object_duplicate(BaScene scene, uint32_t id, const char *new_name,
                              uint32_t linked_data, uint32_t *out_id);
BaStatus ba_object_delete(BaScene scene, uint32_t id);
BaStatus ba_object_set_hidden(BaScene scene, uint32_t id, uint32_t hidden);
BaStatus ba_object_is_hidden(BaScene scene, uint32_t id, uint32_t *out_hidden);
BaStatus ba_object_place_on(BaScene scene, uint32_t id, uint32_t target_id, float gap);
BaStatus ba_object_align_to(BaScene scene, uint32_t id, uint32_t target_id, uint32_t axis_mask,
                              uint32_t mode);
BaStatus ba_object_material_slots(BaScene scene, uint32_t id, uint32_t *out_mat_ids, size_t cap,
                              size_t *out_len);
BaStatus ba_object_modifiers(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
BaStatus ba_object_shape_keys(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
BaStatus ba_object_attributes(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
BaStatus ba_mesh_join(BaScene scene, uint32_t target_id, const uint32_t *other_ids, size_t count);
BaStatus ba_mesh_set_modifier_param(BaScene scene, uint32_t id, const char *mod_name,
                              const char *param_name, float value);
BaStatus ba_mesh_remove_modifier(BaScene scene, uint32_t id, const char *mod_name);
BaStatus ba_mesh_apply_modifiers(BaScene scene, uint32_t id);
BaStatus ba_mesh_set_shape_key_name(BaScene scene, uint32_t id, const char *key_name, float value);
BaStatus ba_mesh_key_shape_key_name(BaScene scene, uint32_t id, const char *key_name,
                              uint32_t frame, float value);
BaStatus ba_material_name(BaScene scene, uint32_t mat_id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
BaStatus ba_material_set_float(BaScene scene, uint32_t mat_id, uint32_t param, float value);
BaStatus ba_material_get_float(BaScene scene, uint32_t mat_id, uint32_t param, float *out_value);
BaStatus ba_material_set_color(BaScene scene, uint32_t mat_id, uint32_t param, float r, float g,
                              float b, float a);
BaStatus ba_material_get_color(BaScene scene, uint32_t mat_id, uint32_t param, float out_rgba[4]);
BaStatus ba_light_find(BaScene scene, const char *name, uint32_t *out_id);
BaStatus ba_light_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap, size_t *out_len);
BaStatus ba_light_as_object(BaScene scene, uint32_t id, uint32_t *out_obj_id);
BaStatus ba_light_get_pos(BaScene scene, uint32_t id, float out_xyz[3]);
BaStatus ba_light_set_pos(BaScene scene, uint32_t id, float x, float y, float z);
BaStatus ba_light_look_at(BaScene scene, uint32_t id, float tx, float ty, float tz);
BaStatus ba_light_set_energy(BaScene scene, uint32_t id, float watts);
BaStatus ba_light_get_energy(BaScene scene, uint32_t id, float *out_watts);
BaStatus ba_light_set_color(BaScene scene, uint32_t id, float r, float g, float b);
BaStatus ba_light_get_color(BaScene scene, uint32_t id, float out_rgb[3]);
BaStatus ba_light_set_temperature(BaScene scene, uint32_t id, float kelvin);
BaStatus ba_light_set_shadow(BaScene scene, uint32_t id, uint32_t enabled);
BaStatus ba_camera_find(BaScene scene, const char *name, uint32_t *out_id);
BaStatus ba_camera_active(BaScene scene, uint32_t *out_id);
BaStatus ba_camera_set_active(BaScene scene, uint32_t id);
BaStatus ba_camera_add(BaScene scene, const char *name, const BaCamera *cam, uint32_t *out_id);
BaStatus ba_camera_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap, size_t *out_len);
BaStatus ba_camera_as_object(BaScene scene, uint32_t id, uint32_t *out_obj_id);
BaStatus ba_camera_get_pos(BaScene scene, uint32_t id, float out_xyz[3]);
BaStatus ba_camera_set_pos(BaScene scene, uint32_t id, float x, float y, float z);
BaStatus ba_camera_look_at(BaScene scene, uint32_t id, float tx, float ty, float tz);
BaStatus ba_camera_set_lens(BaScene scene, uint32_t id, float lens_mm);
BaStatus ba_camera_get_lens(BaScene scene, uint32_t id, float *out_lens_mm);
BaStatus ba_camera_set_dof(BaScene scene, uint32_t id, float focus_m, float fstop);
BaStatus ba_camera_set_shift(BaScene scene, uint32_t id, float shift_x, float shift_y);
BaStatus ba_camera_frame_object(BaScene scene, uint32_t cam_id, uint32_t obj_id, float margin);
/* Snow is declared after the solids it collides with are keyed. Snow frame n
 * matches film frame n; film frame 0 is the initial state. Covers sample world
 * geometry at frame 0. cache_dir may be null; otherwise frames are cached under
 * a directory named by the first 16 hex digits of the configuration's BLAKE3. */
enum {
  BA_SNOW_SOLID_MESH = 0, BA_SNOW_SOLID_PLANE = 1, BA_SNOW_SOLID_BOX = 2,
  BA_SNOW_SOLID_SPHERE = 3, BA_SNOW_SOLID_CAPSULE = 4, BA_SNOW_SOLID_CYLINDER = 5,
  BA_SNOW_SOLID_DEFORMING_MESH = 6, BA_SNOW_SOLID_ACTOR = 7
};
typedef struct {
  float density, youngs, poisson, stiffening, crush, crush_hardening;
  float tensile, cohesion, strength_hardening, friction_deg;
  float crack_opening, crack_slip, healing, sinter_time, residual;
  float displacement, damping, variation, wetness;
} BaSnowMaterial;
typedef struct {
  float cell, fps, min[3], max[3], gravity[3];
  uint32_t substeps;
  float courant, rest_speed;
  uint32_t rest_frames, measure_contact, last_frame;
} BaSnowConfig;
typedef struct {
  uint32_t id, kind; /* kind 0 uses mesh id; plane p0 point, p1 normal */
  float p0[3], p1[3], r, h;
  float friction, adhesion, shell;
} BaSnowSolid;
typedef struct {
  float depth_m, min[2], max[2], max_slope_deg, edge_rounding_m, overhang_m;
  float undulation, undulation_scale_m, grain, clearance_m, sky_exposure;
  float wind[2];
  uint32_t material, seed, first_receiver, receiver_count;
  float feather_m; /* outer perimeter taper width in metres; 0 disables */
  const uint32_t *holds; /* receiver_count flags; null holds on all receivers */
} BaSnowCover;
typedef struct {
  uint32_t kind, id; /* 0 box min/max, 1 ball center/radius, 2 mesh id */
  float min[3], max[3], center[3], radius, velocity[3];
  uint32_t material, at_rest;
} BaSnowVolume;
typedef struct {
  float velocity[3], gust, turbulence, eddy, cell;
  uint32_t seed;
} BaSnowWind;
typedef struct {
  uint32_t flakes;
  float size[2], mix[4], accumulation;
  uint32_t material, seed;
} BaSnowFall;
typedef struct {
  uint32_t capacity;
  float threshold, rate, radius[2];
  uint32_t seed;
} BaSnowPowder;
typedef struct {
  uint32_t snow_material, flake_material, powder_material, show_powder_mesh;
  float mist_density, mist_cell;
} BaSnowLook;
typedef struct {
  uint32_t frame, substeps, sorts, particles, active, blocks;
  uint32_t active_blocks, grid_blocks, escaped, limited;
  float max_speed;
} BaSnowStats;
BaStatus ba_scene_snow(BaScene scene, const BaSnowConfig *cfg,
                       const BaSnowMaterial *materials, size_t material_count,
                       const BaSnowSolid *solids, size_t solid_count,
                       const BaSnowCover *covers, size_t cover_count,
                       const uint32_t *receivers, size_t receiver_count,
                       const BaSnowVolume *volumes, size_t volume_count,
                       const BaSnowWind *wind, const BaSnowFall *fall,
                       const BaSnowPowder *powder, const BaSnowLook *look,
                       const char *cache_dir, uint32_t *out);
BaStatus ba_scene_snow_stats(BaScene scene, uint32_t index, BaSnowStats *stats);
/* Impulse and angular impulse on a solid over the last solved frame. Needs measure_contact. */
BaStatus ba_scene_snow_contact(BaScene scene, uint32_t index, uint32_t solid, float out[6]);
/* Per-vertex [snow_pack, snow_wet, stain_r, stain_g, stain_b, stain_a] (length-query, out may be NULL). */
BaStatus ba_scene_snow_vertex_contact(BaScene scene, uint32_t index, uint32_t solid,
                                      float *out, size_t cap, size_t *out_len);
/* Solve through frame and write snow_pack, snow_wet, snow_stain point attributes onto tracked solids. */
BaStatus ba_scene_snow_apply_contact(BaScene scene, uint32_t index, uint32_t frame);
/* Return (or create) the shared built-in "Snow.Look" Cycles material for static terrain/props. */
BaStatus ba_scene_snow_look(BaScene scene, uint32_t *out);
BaStatus ba_snow_material(const char *name, BaSnowMaterial *out);
/* Two-way GPU snow <-> liquid coupling. Auto-enabled when overlapping snow and liquid coexist;
 * pass null to restore smart defaults or set enabled = 0 to disable with zero overhead. */
typedef struct {
  uint32_t enabled;
  float momentum_transfer, wet_rate, melt_rate, porosity_drag;
  float stain_absorption, stain_wicking, stain_color[3], solid_threshold;
  float liquid_temp_c, snow_temp_c, thermal_conductance;
} BaSnowLiquidCoupling;
BaStatus ba_scene_couple_snow_liquid(BaScene scene, const BaSnowLiquidCoupling *cfg);

/* Extended liquid options: every field is 4-byte aligned with zero implicit
 * padding (sizeof == 92). abi_size must be 92 and version must be 1. */
typedef struct {
  int32_t frame;
  float center[3];
} BaWindowKey;

#define BA_LIQUID_HAS_TRANSFORM (1u << 0)
#define BA_LIQUID_HAS_BOUNDARIES (1u << 1)
#define BA_LIQUID_SPARSE_ENABLED (1u << 2)
#define BA_LIQUID_SPARSE_HOST_PAGING (1u << 3)
#define BA_LIQUID_WINDOW_ENABLED (1u << 4)
#define BA_LIQUID_WINDOW_OUTFLOW_ONLY (1u << 5)
#define BA_LIQUID_NESTED_ENABLED (1u << 6)
#define BA_LIQUID_HAS_CLOSING_ITERS (1u << 7)
#define BA_LIQUID_CULL_INTERIOR_CAVITIES (1u << 8)

typedef struct {
  uint32_t abi_size;
  uint32_t version;
  uint32_t flags;
  uint32_t boundary_closed_mask; /* bits 0..5: x-,x+,y-,y+,z-,z+ closed */
  float origin[3];
  float rotation_xyzw[4];
  uint32_t sparse_ghost_bricks;
  uint32_t sparse_sleep_frames;
  float sparse_sleep_speed;
  float window_anchor_offset[3];
  uint32_t window_sponge_cells;
  float window_sponge_strength;
  uint32_t nested_band_cells;
  float nested_relax_rate;
  uint32_t nested_ppc;
  uint32_t reserved; /* closing_iters when BA_LIQUID_HAS_CLOSING_ITERS is set, else 0 */
} BaLiquidOptions;

/* Version-2 extended liquid options (224 bytes, align 4, zero implicit padding).
 * Pass &opts.base to ba_scene_liquid_ex: base.abi_size must be 224 and
 * base.version must be 2. Only fields whose BA_LIQUID_V2_HAS_* bit is set in
 * flags_v2 are validated and applied; unset fields preserve solver/preset
 * defaults. ba_scene_liquid_ex also accepts v1 BaLiquidOptions (92 bytes,
 * version 1) unchanged. */
#define BA_LIQUID_OPTIONS_V2_SIZE 224u
#define BA_LIQUID_V2_HAS_GRAVITY (1u << 0)
#define BA_LIQUID_V2_HAS_FLIP_RATIO (1u << 1)
#define BA_LIQUID_V2_HAS_PRESSURE_ITERS (1u << 2)
#define BA_LIQUID_V2_HAS_MAX_SUBSTEPS (1u << 3)
#define BA_LIQUID_V2_HAS_NARROW_BAND (1u << 4)
#define BA_LIQUID_V2_HAS_PREROLL (1u << 5)
#define BA_LIQUID_V2_HAS_MESHING (1u << 6)
#define BA_LIQUID_V2_HAS_FOAM (1u << 7)
#define BA_LIQUID_V2_KNOWN_FLAGS 255u
#define BA_LIQUID_MESH_ENABLED (1u << 0)
#define BA_LIQUID_MESH_ANISOTROPIC (1u << 1)
#define BA_LIQUID_MESH_CULL_INTERIOR_CAVITIES (1u << 2)
#define BA_LIQUID_MESH_SMOOTH_NORMALS (1u << 3)
#define BA_LIQUID_MESH_FRAGMENT_DROPLETS (1u << 4)
#define BA_LIQUID_MESH_KNOWN_FLAGS 31u

typedef struct {
  BaLiquidOptions base; /* abi_size = 224, version = 2; base first at offset 0 */
  uint32_t flags_v2;    /* BA_LIQUID_V2_HAS_* mask */
  float gravity[3];     /* default { 0, 0, -9.81 } */
  float flip_ratio;     /* [0, 1]; applied only when BA_LIQUID_V2_HAS_FLIP_RATIO is set */
  uint32_t pressure_iters;
  uint32_t max_substeps;
  uint32_t narrow_band; /* 0 or 1 */
  uint32_t preroll;     /* frames pre-stepped before frame 0 */
  uint32_t mesh_flags;  /* BA_LIQUID_MESH_* mask */
  uint32_t mesh_surface_scale; /* 1 or 2 */
  float mesh_anisotropic_kr;
  float mesh_particle_radius_voxels;
  float mesh_iso_level;
  uint32_t mesh_sdf_smoothing_iters;
  uint32_t mesh_closing_iters;
  uint32_t mesh_taubin_iters;
  float mesh_simplify_error_voxels;
  uint32_t mesh_max_vertices;  /* 0 = unbounded */
  uint32_t mesh_max_triangles; /* 0 = unbounded */
  uint32_t foam_enabled;       /* 0 or 1 */
  float foam_tint[3];
  float foam_trapped_air_rate;
  float foam_nucleation_rate;
  float foam_crest_threshold;
  float foam_edge_affinity;
  float foam_edge_shear_threshold;
  float foam_vorticity_threshold;
  float foam_clumping;
  float foam_dissolve_rate_s;
  float foam_bubble_radius_mm;
  /* Bubble buoyancy/rise velocity is physically derived by the whitewater
   * solver from gravity, rest_density, viscosity and bubble_radius_mm
   * (Archimedes + Stokes/inertial drag); there is no separate buoyancy field. */
} BaLiquidOptionsV2;

/* Bake a map for target_id using Cycles, optionally from source_ids in selected-to-active mode.
 * opts_json is a UTF-8 JSON object (nullable or empty for defaults); it selects pass type,
 * resolution, samples, margin, normal swizzle, cage, device, format, output path or image_name,
 * frame and UV layer. A relative path resolves against the host base directory. */
BaStatus ba_scene_bake_ex(BaScene scene, uint32_t target_id, const uint32_t *source_ids,
                          size_t source_count, const char *opts_json);
/* Write the mesh's UV layer names as a NUL-separated list into out. out_len receives bytes. */
BaStatus ba_mesh_uv_layers(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len);
/* Add a named UV layer to the mesh. Duplicate names are rejected. */
BaStatus ba_mesh_uv_add(BaScene scene, uint32_t id, const char *name);
/* Remove the named UV layer; the active/base layer is kept. */
BaStatus ba_mesh_uv_remove(BaScene scene, uint32_t id, const char *name);
/* Make the named UV layer active; set_render also makes it the render layer. */
BaStatus ba_mesh_uv_set_active(BaScene scene, uint32_t id, const char *name, uint32_t set_render);
/* Smart-project the named UV layer using angle_deg and island_margin. */
BaStatus ba_mesh_uv_smart_project(BaScene scene, uint32_t id, const char *name, float angle_deg,
                                  float island_margin);
/* Pack the named UV layer into the unit square for lightmapping with margin in UV space. */
BaStatus ba_mesh_uv_lightmap_pack(BaScene scene, uint32_t id, const char *name, float margin);
/* Write mesh attribute names as a NUL-separated list into out. out_len receives bytes. */
BaStatus ba_mesh_attr_names(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len);
/* Add a mesh attribute: domain 0 point, 1 corner, 2 face, 3 edge; kind 0 float, 1 int,
 * 2 bool, 3 float2, 4 float vector, 5 float color, 6 byte color. */
BaStatus ba_mesh_attr_add(BaScene scene, uint32_t id, const char *name, uint32_t domain,
                          uint32_t kind);
/* Remove the named mesh attribute. */
BaStatus ba_mesh_attr_remove(BaScene scene, uint32_t id, const char *name);
/* Write count RGBA colors to the named color attribute on the given domain. */
BaStatus ba_mesh_attr_set_colors(BaScene scene, uint32_t id, const char *name, uint32_t domain,
                                 const float *rgba, size_t count);
/* Read color attribute values into out_rgba (cap_floats floats); out_floats receives the
 * required float count, returning BA_BUFFER_TOO_SMALL when cap_floats is too small. */
BaStatus ba_mesh_attr_read_colors(BaScene scene, uint32_t id, const char *name, float *out_rgba,
                                  size_t cap_floats, size_t *out_floats);
typedef struct {
  uint32_t struct_size; /* sizeof(BaMeshInfo) */
  uint32_t reserved;    /* 0 */
  /* Room on the way in, number on the way out. uvs is the number of corners, or 0
   * without a UV map. */
  uint64_t points, corners, faces, triangles, sharp_edges, uvs;
  float matrix_world[16]; /* column-major, from the mesh's space to the world */
} BaMeshInfo;
/* Read a mesh of an engine-backed scene in its own space: as it is stored, or with
 * evaluated = 1 as its shape keys, armature and modifiers leave it at the current frame,
 * simulations apart. NULL skips an array. Ask with all of them NULL for the numbers, then
 * for the arrays; BA_BUFFER_TOO_SMALL also reports the numbers.
 *   positions      3 per point          uvs            2 per corner, active UV map
 *   face_offsets   faces + 1: face f has the corners face_offsets[f] to [f + 1]
 *   corner_points  1 per corner         face_materials material slot per face
 *   face_flat      1 for a face without smooth shading
 *   triangles      3 corners each       triangle_faces the face each one is from
 *   sharp_edges    2 points each */
BaStatus ba_mesh_read(BaScene scene, uint32_t id, uint32_t evaluated, BaMeshInfo *info,
                      float *positions, float *uvs,
                      uint32_t *face_offsets, uint32_t *corner_points,
                      uint32_t *face_materials, uint8_t *face_flat, uint32_t *triangles,
                      uint32_t *triangle_faces, uint32_t *sharp_edges);
/* Set material slot to mat_id on the object; UINT32_MAX clears the slot. */
BaStatus ba_object_set_material_slot(BaScene scene, uint32_t id, uint32_t slot, uint32_t mat_id);
/* Clear every material slot on the object. */
BaStatus ba_object_clear_materials(BaScene scene, uint32_t id);
/* Save the image to path; the format is chosen from the extension (.png or .exr). */
BaStatus ba_image_save_ex(BaScene scene, uint32_t id, const char *path);
/* Pack the image's pixels into the scene document. */
BaStatus ba_image_pack(BaScene scene, uint32_t id);
/* Save the scene to path with relative path remapping, autopack, compression and copy flags. */
BaStatus ba_scene_save_blend_ex(BaScene scene, const char *path, uint32_t relative_remap,
                                uint32_t autopack, uint32_t compress, uint32_t copy);
/* Export the scene as an asset (GLB and other formats) with a UTF-8 JSON options object. */
BaStatus ba_scene_export_asset_ex(BaScene scene, const char *path, const char *opts_json);
/* Remove unused orphan data-blocks and write the removed count to out_removed. */
BaStatus ba_scene_purge_orphans(BaScene scene, uint32_t *out_removed);
/* Count the object's evaluated mesh vertices, faces and triangles. */
BaStatus ba_object_poly_count(BaScene scene, uint32_t id, uint64_t *out_verts,
                              uint64_t *out_faces, uint64_t *out_tris);
/* Materialize the snow system at frame into a mesh object named name and write its ID. */
BaStatus ba_scene_snow_materialize(BaScene scene, uint32_t snow_index, uint32_t frame,
                                   const char *name, uint32_t *out_id);
/* Bake snow maps for the snow system at frame according to the JSON options object. */
BaStatus ba_scene_snow_bake_maps(BaScene scene, uint32_t snow_index, uint32_t frame,
                                 const char *opts_json);
/* Find an image data-block by name and write its ID. */
BaStatus ba_scene_find_image(BaScene scene, const char *name, uint32_t *out_id);
/* Return the number of CLI arguments bound to the active ba run invocation. */
BaStatus ba_host_arg_count(uint32_t *out_count);
/* Look up the last CLI argument matching key; sets *out_found to 1 if present. */
BaStatus ba_host_arg_get(const char *key, uint8_t *out_buf, size_t cap,
                         size_t *out_len, uint32_t *out_found);
/* Read the (key, value) CLI argument at zero-based index. */
BaStatus ba_host_arg_at(uint32_t index, uint8_t *out_key, size_t key_cap,
                        size_t *out_key_len, uint8_t *out_val, size_t val_cap,
                        size_t *out_val_len);
/* Set the active scene's render engine (CYCLES, BLENDER_EEVEE, BLENDER_WORKBENCH). */
BaStatus ba_scene_set_render_engine(BaScene scene, const char *engine_name);

/* Garments: meshes deformed by the GPU cloth engine over the film, all of one
 * call solved together so that layers push both ways. Declare them last: bodies
 * and pins are sampled from frame 0 to last_frame + 1 (rigid, skinned,
 * shape-keyed or simulated, with a constant triangle list). Film frame 0 is the
 * start; frames are solved when a render first asks for them. Modifiers up to
 * the last one that carries the mesh (armature, lattice, hook, ...) move the
 * pins, all later ones (solidify, subdivision, ...) run on the solved cloth.
 * SI units. Lists are spans of two shared pools, weights and indices. */
enum { BA_GARMENT_REST_MESH = 0, BA_GARMENT_REST_POSE = 1, BA_GARMENT_REST_UV = 2 };
enum { BA_GARMENT_FOLDS_AUTO = 0, BA_GARMENT_FOLDS_FLAT = 1, BA_GARMENT_FOLDS_SHAPE = 2 };
enum {
  BA_GARMENT_ZONE_PIN = 0,
  BA_GARMENT_ZONE_ELASTIC = 1,
  BA_GARMENT_ZONE_STIFFEN = 2,
  BA_GARMENT_ZONE_PIN_STIFFNESS = 3 /* value[0] in N/m (INFINITY = hard pin) */
};
typedef struct {
  float kg_m2, stretch[2], shear, poisson, max_stretch[2]; /* warp, weft; N/m */
  float bend[3], bend_hardening; /* warp, weft, bias; N m */
  float crease_angle, crease_rate; /* radians, 1/s; INFINITY never creases */
  float damping[2], thickness;
  float friction[2], body_friction[2]; /* static, kinetic */
  float drag, skin_drag, lift;
} BaGarmentMaterial;
typedef struct {
  uint32_t struct_size; /* sizeof(BaGarmentConfig) */
  float fps, gravity[3], air_density, damping;
  uint32_t substeps; /* 0 picks them from the speed and the mesh */
  uint32_t self_collision;
  uint32_t settle_frames; /* solved before frame 0 with everything held still */
  uint32_t last_frame;
  uint32_t timeout_ms; /* 0 = no deadline (default), UINT32_MAX = no deadline */
} BaGarmentConfig;
typedef struct {
  uint32_t struct_size; /* sizeof(BaGarment) */
  uint32_t id, material, layer; /* a higher layer stays outside every lower one */
  uint32_t rest;  /* the modelled mesh, the pose at frame 0 or the UV map as pattern */
  uint32_t folds; /* AUTO is FLAT for a UV pattern, else SHAPE */
  float warp[3];     /* thread direction in the object's space; a UV pattern has it along v */
  float uv_scale[2]; /* metres per UV unit; 0, 0 matches the area of the mesh */
  uint32_t smooth;   /* smooth normals instead of the modelled ones */
  uint32_t first_face_material, face_material_count; /* indices: one per face, or none */
  uint32_t first_face_layer, face_layer_count;       /* indices: optional layer per face */
  uint32_t first_face_part, face_part_count;         /* indices: optional part ID per face */
} BaGarment;
typedef struct {
  uint32_t struct_size; /* sizeof(BaGarmentAttachment) */
  uint32_t garment, vertex, body, triangle;
  float barycentric[3], offset;
  float normal_stiffness, tangent_stiffness; /* N/m */
} BaGarmentAttachment;
typedef struct {
  uint32_t struct_size; /* sizeof(BaGarmentTie) */
  uint32_t garment_a, vertex_a, garment_b, vertex_b[2];
  float t, rest_length, stiffness; /* t in [0, 1]; stiffness in N/m (INFINITY = rigid) */
} BaGarmentTie;
typedef struct {
  uint32_t struct_size; /* sizeof(BaGarmentCollisionPair) */
  uint32_t part_a, part_b;
} BaGarmentCollisionPair;
typedef struct {
  uint32_t garment, kind;
  uint32_t group; /* line of names; UINT32_MAX uses weights, or 1 everywhere without any */
  uint32_t first, count; /* weights: one per vertex, 0 to 1 */
  float value[2]; /* pin strength; warp and weft size; stiffness factor */
} BaGarmentZone;
typedef struct {
  uint32_t garment, first, count; /* indices: vertex pairs; count 0 sews edges without faces */
  uint32_t start_frame, frames;   /* 0, 0 starts closed */
} BaGarmentSeam;
typedef struct {
  uint32_t garment, first, count; /* indices: edges; count 0 takes all folded by min_angle */
  uint32_t keep_angle; /* keeps the modelled fold instead of angle */
  float angle, min_angle, stiffness; /* radians; relative to the fabric */
} BaGarmentCrease;
typedef struct {
  uint32_t garment, first, count; /* indices: faces; count 0 takes the whole garment */
  float pressure; /* Pa above the air around it */
  uint32_t sealed;
} BaGarmentChamber;
typedef struct { uint32_t id; float friction, gap; } BaGarmentBody;
typedef struct { float velocity[3], gust, turbulence, eddy; uint32_t seed; } BaGarmentWind;
typedef struct {
  uint32_t frame, vertices, triangles;
  uint32_t solved, loaded, damaged; /* frames so far; damaged ones were solved again */
  uint32_t crossings, inside; /* crossing triangle pairs, vertices inside bodies */
  float warp[2], weft[2]; /* 1st and 99th percentile of the strain */
  float solve_ms;
} BaGarmentStats;
/* names holds vertex group names, one per line. wind, names and cache_dir may be
 * null. Cached frames live in a folder named by the first 16 hex digits of the
 * BLAKE3 of every input and the solver. */
BaStatus ba_scene_garments(BaScene scene, const BaGarmentConfig *cfg,
                           const BaGarment *garments, size_t garment_count,
                           const BaGarmentMaterial *materials, size_t material_count,
                           const BaGarmentZone *zones, size_t zone_count,
                           const BaGarmentSeam *seams, size_t seam_count,
                           const BaGarmentCrease *creases, size_t crease_count,
                           const BaGarmentChamber *chambers, size_t chamber_count,
                           const BaGarmentBody *bodies, size_t body_count,
                           const BaGarmentWind *wind,
                           const float *weights, size_t weight_count,
                           const uint32_t *indices, size_t index_count,
                           const char *names, const char *cache_dir, uint32_t *out);
/* Extended garment solve adding body-triangle attachments, cross-garment ties
 * and disabled part-collision pairs. */
BaStatus ba_scene_garments_ex(BaScene scene, const BaGarmentConfig *cfg,
                              const BaGarment *garments, size_t garment_count,
                              const BaGarmentMaterial *materials, size_t material_count,
                              const BaGarmentZone *zones, size_t zone_count,
                              const BaGarmentSeam *seams, size_t seam_count,
                              const BaGarmentCrease *creases, size_t crease_count,
                              const BaGarmentChamber *chambers, size_t chamber_count,
                              const BaGarmentBody *bodies, size_t body_count,
                              const BaGarmentAttachment *attachments, size_t attachment_count,
                              const BaGarmentTie *ties, size_t tie_count,
                              const BaGarmentCollisionPair *disabled_collisions,
                              size_t disabled_collision_count,
                              const BaGarmentWind *wind,
                              const float *weights, size_t weight_count,
                              const uint32_t *indices, size_t index_count,
                              const char *names, const char *cache_dir, uint32_t *out);
/* Measures the frame evaluated last. */
BaStatus ba_scene_garment_stats(BaScene scene, uint32_t index, BaGarmentStats *stats);
/* silk_charmeuse, chiffon, cotton_poplin, knit_jersey, heavy_fleece, linen,
 * wool_suiting, heavy_denim, leather. */
BaStatus ba_garment_material(const char *name, BaGarmentMaterial *out);
/* Variable-length CSR XPBD-Cosserat hair & fur dynamics, one-shot settle, and
 * multi-layer child strand interpolation (ba-hair-gpu). */
typedef struct BaHairGroom {
  uint32_t struct_size;
  uint32_t frames;
  float fps;
  uint32_t substeps;
  uint32_t iterations;
  float gravity[3];
  float wind[3];
  float wind_turbulence;
  float wind_frequency;
  float wind_speed;
  float bend_compliance;
  float twist_compliance;
  float root_stiffness;
  float stiffness_taper;
  float damping;
  float angular_damping;
  float air_density;
  float normal_drag;
  float tangent_drag;
  float density;
  float margin;
  float static_friction;
  float kinetic_friction;
  float cell_size;
  float repulsion;
  float target_density;
  float inter_friction;
  float clump;
  float cohesion;
  uint32_t settle_steps;
  float settle_tol;
  uint32_t double_sided;
  /* Appended in v2 (v1 struct_size = offsetof(BaHairGroom, young_modulus) stays accepted). */
  float young_modulus;           /* Pa; 0 = derive from bend_compliance (0.002 -> 3e9 Pa) */
  float poisson;                 /* [0, 0.5); GJ = EI / (1 + poisson), default 0.35 */
  uint32_t gravity_compensation; /* 1 = exact inverse-gravity rest shape from styled pose */
  uint32_t self_contact;         /* 1 = solid segment-segment capsule-capsule contact */
  float contact_radius;          /* m; 0 = strand radius, >0 = max(radius, contact_radius) */
  /* Appended in v3 (v1 and v2 struct_size prefixes stay accepted). */
  float styled_gravity[3];       /* m/s^2 in rest-pose styling frame; [0,0,0] = -Z with |gravity| (or 9.80665) */
} BaHairGroom;

#define BA_HAIR_RAW_FORCE_CPU (1u << 0)
#define BA_HAIR_RAW_REST_ONLY (1u << 1) /* ba_hair_settle_raw: only compute out_rest_darboux */
#define BA_HAIR_RAW_SKIN_COLLIDE (1u << 2)
#define BA_HAIR_RAW_REQUIRE_GPU (1u << 3)

#define BA_SOFT_LAYER_API 1
#define BA_SOFT_REQUIRE_GPU 2u
/* Scene-free tetrahedra. All positions are xyz metres. Supply nodes rest
 * points, optional initial positions, node pins [0,1], four indices per tet,
 * and optionally two material directions (xyz, effective axial modulus Pa)
 * per tet. Goals: frames x nodes. Collider: (frames+1) x collider_points,
 * starting with the initial body. Output: final nodes. force_cpu: 0 auto,
 * 1 deterministic CPU. Input and output buffers must be disjoint. */
typedef struct {
  uint32_t struct_size, force_cpu;
  size_t nodes, tetrahedra, frames, collider_points, collider_faces;
  const float *rest, *initial, *pins;
  const uint32_t *tets;
  const float *reinforcement, *goals, *collider;
  const uint32_t *triangles;
  float gravity[3], fps, density, young, poisson, damping, friction, thickness;
  uint32_t substeps, iterations;
} BaSoftRawInput;
BaStatus ba_soft_step_raw(const BaSoftRawInput *input, float *out);

/* Reduced incompressible cells. xyz = two surface tangents and outward
 * normal. Each row of loads has samples float4s (gravity minus carrier
 * acceleration m/s^2 in that frame, elapsed seconds; first dt=0 settles).
 * Output: count records, disjoint from input. */
typedef struct {
  float material[4];  /* effective depth m, shear Pa, density kg/m^3, damping ratio */
  float envelope[4];  /* x/y extra restraint, cubic skin and -y fibre, relative to shear */
  float reference[4]; /* modelled acceleration xyz, support/tangent stiffness */
  float support[4];   /* garment target offset xyz m, normal contact limit m or FLT_MAX */
} BaSoftLayer;
typedef struct {
  float motion[4];   /* surface offset m, relative in-plane stretch */
  float unload[4];   /* offset to unloaded m, relative in-plane stretch */
  float velocity[4]; /* relative speed m/s, absolute thickness stretch */
} BaSoftResponse;
BaStatus ba_soft_layer_raw(const BaSoftLayer *cells, size_t count, const float *loads,
                           size_t samples, uint32_t force_cpu, BaSoftResponse *out);
/* In-place skin transfer. points = count xyz triples; faces = triangles index triples.
 * delta = desired motion xyz m and pressure mobility [0,1]; plane: n.x >= w
 * (zero normal disables). region 1..count conserves flux; 0 or zero mobility
 * leaves a point untouched. Capsules act on the given region or all if 0.
 * Arrays must not overlap. Keeps the iterate with the least residual reached under contact. */
typedef struct { float delta[4], plane[4]; uint32_t region; } BaSoftConstraint;
typedef struct { float a[3], radius, b[3]; uint32_t region; } BaSoftCapsule;
BaStatus ba_soft_skin_raw(float *points, size_t count, const uint32_t *faces, size_t triangles,
                          const BaSoftConstraint *constraints, const BaSoftCapsule *capsules,
                          size_t obstacles);

/* Scene-free raw buffer input for ba_hair_settle_raw / ba_hair_step_raw /
 * ba_fur_children_raw. Callable from native v2 extensions inside eval()
 * with zero BaScene handle required. */
typedef struct BaHairRawInput {
  uint32_t struct_size;
  uint32_t flags;
  const uint32_t *offsets;            /* strand_count + 1 */
  size_t strand_count;
  const float *rest_positions;        /* 3 * point_count */
  const float *initial_positions;     /* optional; 3 * point_count (warm-start) */
  const float *initial_velocities;    /* optional; 3 * point_count (step_raw) */
  const float *radii;                 /* optional; point_count (NULL = 35e-6 m) */
  size_t point_count;
  const uint32_t *clump_ids;          /* optional; strand_count */
  const uint32_t *part_ids;           /* optional; strand_count */
  const float *stiffness_scale;       /* optional; strand_count */
  const float *prev_rigid;            /* optional; 7 floats [ox,oy,oz,qx,qy,qz,qw] */
  const float *curr_rigid;            /* optional; 7 floats [ox,oy,oz,qx,qy,qz,qw] */
  const float *skin_verts;            /* optional; 3 * skin_vert_count */
  const float *skin_prev_verts;       /* optional; 3 * skin_vert_count */
  size_t skin_vert_count;
  const uint32_t *skin_tris;          /* optional; 3 * skin_tri_count */
  size_t skin_tri_count;
  const float *spheres;               /* optional; 4 * sphere_count */
  size_t sphere_count;
  const float *capsules;              /* optional; 7 * capsule_count */
  size_t capsule_count;
  const float *collider_verts;        /* optional; 3 * collider_vert_count */
  const float *collider_prev_verts;   /* optional; 3 * collider_vert_count */
  size_t collider_vert_count;
  const uint32_t *collider_tris;      /* optional; 3 * collider_tri_count */
  size_t collider_tri_count;
  const uint32_t *collider_tri_flags; /* optional; collider_tri_count (bit 0 = double-sided) */
  /* Appended in v2 (v1 struct_size = offsetof(BaHairRawInput, rest_darboux) stays accepted).
   * edge_count = point_count - strand_count. */
  const float *rest_darboux;          /* optional; 3 * edge_count precomputed zero-gravity Darboux vectors */
  const float *initial_orientations;  /* optional; 4 * edge_count [qx,qy,qz,qw] edge material frames (twist) */
  float *out_orientations;            /* optional; 4 * edge_count [qx,qy,qz,qw] written on settle/step */
  float *out_rest_darboux;            /* optional; 3 * edge_count written with (contact-aware) rest_darboux */
} BaHairRawInput;

/* Host-allocated output of ba_fur_children_raw; release with ba_fur_children_raw_free. */
typedef struct BaFurChildrenRaw {
  uint32_t *offsets;   /* strand_count + 1 */
  float *points;       /* 3 * point_count */
  float *radii;        /* point_count */
  float *surface_uv;   /* 2 * strand_count */
  uint32_t *layer_ids; /* strand_count */
  float *random;       /* strand_count */
  size_t strand_count;
  size_t point_count;
} BaFurChildrenRaw;

typedef struct BaHairSettleStats {
  uint32_t steps;
  uint32_t converged;
  float max_disp;
  float peak_strain;
  float max_penetration;
  float elapsed_ms;
} BaHairSettleStats;

/* kind: 0 = undercoat, 1 = guard, 2 = whisker (single-guide exact), 3 = hair. */
typedef struct BaFurLayer {
  uint32_t kind;
  uint32_t count;
  uint32_t segments;
  uint32_t max_guides;
  float length_scale;
  float length_jitter;
  float root_radius;
  float tip_radius;
  float taper_power;
  float clump;
  float clump_power;
  float curl_amplitude;
  float curl_frequency;
  float kink_amplitude;
  float kink_frequency;
  float frizz;
  uint64_t seed;
} BaFurLayer;

BaStatus ba_scene_hair_groom(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                             uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                             const float *capsules, size_t capsule_count,
                             const uint32_t *collider_meshes, size_t mesh_count);
BaStatus ba_scene_hair_settle(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                              uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                              const float *capsules, size_t capsule_count,
                              const uint32_t *collider_meshes, size_t mesh_count,
                              BaHairSettleStats *out_stats);
BaStatus ba_scene_fur_children(BaScene scene, uint32_t guides_id, uint32_t skin_mesh_id,
                               uint32_t material_id, const char *name,
                               const BaFurLayer *layers, size_t layer_count,
                               const float *density_weights, size_t density_count,
                               const uint32_t *part_ids, size_t part_count, uint32_t *out_id);
BaStatus ba_scene_hair_groom_ex(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                const float *capsules, size_t capsule_count,
                                const uint32_t *collider_meshes, size_t mesh_count,
                                const float *initial_positions, size_t initial_point_count);
BaStatus ba_scene_hair_settle_ex(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                 uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                 const float *capsules, size_t capsule_count,
                                 const uint32_t *collider_meshes, size_t mesh_count,
                                 const float *initial_positions, size_t initial_point_count,
                                 BaHairSettleStats *out_stats);
BaStatus ba_hair_settle_raw(const BaHairGroom *cfg, const BaHairRawInput *input,
                            float *out_positions, BaHairSettleStats *out_stats);
BaStatus ba_hair_step_raw(const BaHairGroom *cfg, const BaHairRawInput *input,
                          float *out_positions, float *out_velocities,
                          BaHairSettleStats *out_stats);
BaStatus ba_fur_children_raw(const BaHairRawInput *input, const float *skin_uvs,
                             const BaFurLayer *layers, size_t layer_count,
                             const float *density_weights, size_t density_count,
                             const uint32_t *part_ids, size_t part_count,
                             BaFurChildrenRaw *out);
BaStatus ba_fur_children_raw_free(BaFurChildrenRaw *out);

#define BA_CLOTH_RAW_SELF_COLLIDE 1u
#define BA_CLOTH_RAW_FLAT_BEND 2u
typedef struct BaClothRawInput {
  uint32_t struct_size;
  uint32_t flags;
  const float *rest_positions;
  const float *initial_positions;
  size_t vert_count;
  const uint32_t *tris;
  size_t tri_count;
  const float *pins;
  const float *target_positions;
  const float *collider_verts;
  size_t collider_vert_count;
  const uint32_t *collider_tris;
  size_t collider_tri_count;
  const uint32_t *layer_ids;
  float stiffness;
  float bend_stiffness;
  float damping;
  float gravity[3];
  float thickness;
  float friction;
  float mass;
  uint32_t substeps;
  uint32_t settle_steps;
  float settle_tol;
  float dt;
  const char *material_name;
} BaClothRawInput;
typedef struct BaClothBendHinge {
  float origin[3];
  float axis[3];
  float limb_dir[3];
  float bend_rad;
  float radius;
  float span;
  float amplitude;
  float frequency;
  float sharpness;
} BaClothBendHinge;
BaStatus ba_cloth_settle_raw(const BaClothRawInput *input, float *out_positions,
                             float *out_folds);
BaStatus ba_cloth_folds_raw(const float *rest_pos, const float *posed_pos, size_t vert_count,
                            const uint32_t *tris, size_t tri_count,
                            const BaClothBendHinge *hinges, size_t hinge_count,
                            float *out_pos, float *out_slack);
BaStatus ba_hair_clamp_raw(const uint32_t *offsets, size_t strand_count, const float *positions,
                           const float *radii, size_t point_count,
                           const float *skin_verts, size_t skin_vert_count,
                           const uint32_t *skin_tris, size_t skin_tri_count,
                           float clearance, float max_depth, uint32_t flags,
                           float *out_positions, uint32_t *out_lifted);
/* In-process warm-session host vtable for hot-loaded Blood scripts (ba run *.blood). */
#define BA_HOST_ABI_VERSION 3u

/* Hair curves with an optional UV pair per strand, the point of the surface
 * each strand grows from. offsets is as in ba_scene_curves, which is this call
 * without UVs. In an engine-backed scene the object is a Curves data-block. */
BaStatus ba_scene_curves_uv(BaScene scene, const char *name, uint32_t mat, const float *xyz,
                            const float *radius, size_t count, const uint32_t *offsets,
                            size_t strands, const float *surface_uv, uint32_t *id);
/* Move the points of a curves object in place. radius may be NULL to keep it.
 * The strand layout, attributes and resident renderer geometry are reused. */
BaStatus ba_curves_update(BaScene scene, uint32_t id, const float *xyz, const float *radius,
                          size_t count);
enum { BA_CURVE_POINT_DOMAIN, BA_CURVE_STRAND_DOMAIN };
/* components: 1 float, 2 vec2, 3 vector, 4 linear RGBA. Read it in a shader with
 * an attribute node of the same name. */
BaStatus ba_curves_set_attribute(BaScene scene, uint32_t id, const char *name, uint32_t domain,
                                 uint32_t components, const float *data, size_t count);
/* Every strand in the scene: 0 rounded ribbon (default), 1 round tube, 2 linear tube.
 * subdivisions 0..24 refine ribbons (default 2). */
BaStatus ba_scene_curves_shape(BaScene scene, uint32_t shape, uint32_t subdivisions);

/* Extension actor flags (ba-ext v2 actor registration) and eval input flags. */
#define BA_EXT_ACTOR_PLACED 2u
#define BA_EXT_ACTOR_RIG 4u
#define BA_EXT_ACTOR_HEARS_HIDDEN 8u
#define BA_INPUTS_PLACED 1u
/* Loft flags for ba_scene_loft. */
#define BA_LOFT_CAP_START 1u
#define BA_LOFT_CAP_END 2u
#define BA_LOFT_CLOSED 4u
/* Tube-path and sweep flags for ba_scene_tube_path and ba_scene_sweep_with. */
#define BA_SWEEP_CAPS 1u
#define BA_SWEEP_CLOSED 2u
/* Extrude flags for ba_scene_extrude_2d. */
#define BA_EXTRUDE_CAPS 1u

/* Extension actors. An actor is an object (created as an empty when missing)
 * bound to an evaluator. Its meshes and curves become child objects named
 * "<entity>.<part>", refreshed whenever the frame, state or a channel changes,
 * in renders and inside an open shutter. Everything saves with the scene.
 * These calls need an engine-backed scene (`ba run`, ba_scene_open_native).
 * An empty state keeps the entity's slot or uses the extension's default. */
BaStatus ba_actor_bind(BaScene scene, const char *entity, const char *eval_id,
                       const uint8_t *state, size_t state_len, uint32_t *object);
/* keep_parts leaves the current meshes and curves behind as plain objects. */
BaStatus ba_actor_unbind(BaScene scene, const char *entity, uint32_t keep_parts);
/* Evaluate now instead of at the next frame change or render. NULL: all actors. */
BaStatus ba_actor_update(BaScene scene, const char *entity);
BaStatus ba_actor_parts(BaScene scene, const char *entity, uint32_t *ids, size_t cap,
                        size_t *out_len);
BaStatus ba_actor_part(BaScene scene, const char *entity, const char *part, uint32_t *id);
/* Complete BEV2 bytes at any time, without changing the scene or adding a bake. */
BaStatus ba_actor_eval(BaScene scene, const char *entity, float frame, uint8_t *out, size_t cap,
                       size_t *out_len);

/* Channels are custom properties with ordinary F-curves on the entity.
 * v always has four floats. Meaning per kind:
 *   FLOAT v[0]; VEC3 v[0..2]; QUAT xyzw; INT uses id;
 *   CLIP uses id with v = start offset s, speed, blend-in s, unused. */
enum { BA_CHANNEL_KIND_FLOAT, BA_CHANNEL_KIND_VEC3, BA_CHANNEL_KIND_QUAT,
       BA_CHANNEL_KIND_INT, BA_CHANNEL_KIND_CLIP };
typedef struct {
  uint64_t name_hash;
  uint32_t kind, reserved;
  float v[4];
  uint32_t id, previous_id;
} BaChannelValue;
/* Hold a value and drop the channel's keys. */
BaStatus ba_actor_channel_set(BaScene scene, const char *entity, const char *name, uint32_t kind,
                              const float *v, uint32_t id);
/* frames rise strictly; values has 4 floats per key; ids is NULL or one per key.
 * interpolation: 0 linear, 1 bezier, 2 constant. INT and CLIP always step. */
BaStatus ba_actor_channel_keys(BaScene scene, const char *entity, const char *name, uint32_t kind,
                               const float *frames, const float *values, const uint32_t *ids,
                               size_t count, uint32_t interpolation);
/* The value the evaluator would receive at that frame. */
BaStatus ba_actor_channel_get(BaScene scene, const char *entity, const char *name, float frame,
                              BaChannelValue *out);
BaStatus ba_actor_channel_clear(BaScene scene, const char *entity, const char *name);

/* Absolute UTF-8 package root of a loaded extension. */
BaStatus ba_ext_root(const char *ext_id, uint8_t *out, size_t cap, size_t *out_len);
/* Packed BLB1 listing of an extension's presets. */
BaStatus ba_ext_library(const char *library_id, uint8_t *out, size_t cap, size_t *out_len);
enum { BA_APPLY_KEY = 1 };
/* Apply one preset. With BA_APPLY_KEY its channels are keyed at frame,
 * otherwise they are held. */
BaStatus ba_actor_apply(BaScene scene, const char *entity, const char *library_id,
                        const char *item_id, float frame, uint32_t flags);

/* Simulate the parts that carry a SIM1 record from first to last
 * and play the result back from then on, at any frame and inside a shutter. The
 * parts collide with the actor's COLLIDER meshes. Frames outside the range hold
 * its ends. Needs a GPU and runs to completion; the scene keeps its frame.
 * Playback adds displacements to the evaluator's pose, so small later edits
 * keep the motion. An edit that changes a baked part's layout drops the bake,
 * as does binding again. Zeroed options take their defaults. */
typedef struct {
  uint32_t struct_size; /* sizeof(BaActorBake) */
  int32_t first, last;
  uint32_t settle; /* frames simulated in the first pose before recording; the
                    * parts then start at the body's speed, with 0 from rest */
  uint32_t guides; /* strands simulated per set, the rest follow; 0 = what each set asks for, else 1024 */
  float wind[3];   /* m/s, world space */
} BaActorBake;
typedef struct {
  uint32_t baked;
  uint32_t current; /* 1 while state and channels over the range are the baked ones */
  int32_t first, last;
  uint32_t parts, reserved;
  uint64_t bytes;
} BaActorBakeInfo;
/* path_opt: where to keep the bake; NULL uses the runtime folder. A renderer on
 * another machine needs the file at the same path. */
BaStatus ba_actor_bake(BaScene scene, const char *entity, const BaActorBake *options,
                       const char *path_opt);
/* Back to the evaluator's own motion. The file stays, so undo works. */
BaStatus ba_actor_bake_clear(BaScene scene, const char *entity);
BaStatus ba_actor_bake_info(BaScene scene, const char *entity, BaActorBakeInfo *out);

/* Generic implicit rods, chains, attached rigid bodies, joints & layered contact (CPU). */
typedef uint64_t BaLinks;
enum { BA_LINK_WORLD = 0, BA_LINK_NODE = 1, BA_LINK_BODY = 2, BA_LINK_SURFACE = 3 };
enum { BA_JOINT_POINT = 0, BA_JOINT_HINGE = 1, BA_JOINT_WELD = 2, BA_JOINT_CONE = 3 };
typedef struct {
  uint32_t first, count, closed, collide; /* collide: group bits */
  float radius, half_width, bridge;       /* m; bridge 0 = radius */
  float kg_m, stretch_n, bend, bend_flat, twist; /* kg/m, N, N m2 */
  float friction[2], damping;             /* [static, kinetic] (geometric mean w/ collider), 1/s */
  int32_t layer;                          /* outside layers <= layer, inside higher layers */
} BaLinksRod;                             /* 64 bytes */
typedef struct {
  float mass, com[3], inertia[6];         /* inertia about com: ixx, iyy, izz, ixy, ixz, iyz */
  uint32_t first_point, point_count, collide;
  int32_t layer;
  float friction[2], damping[2], radius;  /* damping: [linear, angular] 1/s */
  uint32_t kinematic;
} BaLinksBody;                            /* 80 bytes */
typedef struct {
  uint32_t kind, a_kind, a, b_kind, b;
  float a_at[3], b_at[3], a_axis[3], b_axis[3]; /* SURFACE: barycentric [u,v,w] */
  float limit[2], compliance, damping;    /* hinge limit [min,max] rad, active when min < max */
} BaLinksJoint;                           /* 84 bytes */
typedef struct {
  uint32_t a, b;
  float friction[2];
} BaLinksPair;                            /* 16 bytes */
typedef struct {
  uint32_t first_vertex, vertex_count, first_triangle, triangle_count;
  uint32_t group;
  int32_t layer;
  float thickness, friction, depth;
  uint32_t face_groups;                   /* first entry in face_groups, or UINT32_MAX */
} BaLinksCollider;                        /* 40 bytes */
typedef struct {
  uint32_t struct_size, substeps, settle; /* settle: 0=step, 1=solve to rest, >1=max steps */
  float dt, gravity[3], wind[3];
} BaLinksStep;                            /* 40 bytes */
typedef struct {
  uint32_t struct_size, substeps, solves, contacts;
  float stretch, penetration, speed, ms;
} BaLinksStats;                           /* 32 bytes */

/* Triangle indices reference the global `vertices` array within [first_vertex, first_vertex+vertex_count). */
BaStatus ba_links_new(const float *nodes, size_t node_count,
                      const BaLinksRod *rods, size_t rod_count,
                      const BaLinksBody *bodies, size_t body_count,
                      const float *body_points, size_t body_point_count,
                      const BaLinksJoint *joints, size_t joint_count,
                      const BaLinksCollider *colliders, size_t collider_count,
                      const uint32_t *triangles, size_t triangle_count,
                      const uint32_t *face_groups, size_t face_group_count,
                      BaLinks *out);
BaStatus ba_links_pose(BaLinks links, const float *nodes, size_t node_count,
                       const float *poses, size_t pose_count); /* xyz + xyzw, at rest */
BaStatus ba_links_speed(BaLinks links, const float *speeds, size_t body_count);
BaStatus ba_links_pairs(BaLinks links, const BaLinksPair *pairs, size_t pair_count);
BaStatus ba_links_step(BaLinks links, const BaLinksStep *step,
                       const float *vertices, size_t vertex_count,
                       const float *targets, size_t target_count, /* row-major 3x4 per WORLD target */
                       BaLinksStats *stats);
BaStatus ba_links_read(BaLinks links, float *nodes, size_t node_count,
                       float *node_quats, size_t quat_count,
                       float *poses, size_t pose_count); /* xyz + xyzw */
BaStatus ba_links_free(BaLinks links);

typedef struct BaBoneDef {
  uint32_t name_off;
  uint32_t name_len;
  int32_t parent;
  float head[3];
  float tail[3];
  float roll;
} BaBoneDef;

typedef struct BaHostApi {
  uint32_t abi_version;
  uint32_t struct_size;
  const char *(*last_error)(void);
  BaStatus (*scene_new)(BaScene *out);
  BaStatus (*scene_open_blend)(const char *path, BaScene *out);
  BaStatus (*scene_save_blend)(BaScene scene, const char *path);
  BaStatus (*scene_free)(BaScene scene);
  BaStatus (*scene_add_mesh)(BaScene scene, const char *name, const float *xyz, size_t vertex_count,
                             const uint32_t *indices, size_t triangle_count, uint32_t *mesh_id);
  BaStatus (*scene_set_transform)(BaScene scene, uint32_t mesh_id, const float *trs);
  BaStatus (*scene_export_bsg1)(BaScene scene, const char *descriptor, const char *arena,
                                uint32_t width, uint32_t height, uint32_t samples);
  BaStatus (*geonodes_eval)(BaScene scene, uint32_t mesh_id, const float *matrix, uint32_t subdivision_levels);
  BaStatus (*anim_eval_frame)(BaScene scene, const char *armature, float frame);
  BaStatus (*scene_primitive)(BaScene scene, const char *name, uint32_t kind,
                              float a, float b, float c, uint32_t segments, uint32_t *mesh_id);
  BaStatus (*scene_rounded_box)(BaScene scene, const char *name, float x, float y, float z,
                                float radius, uint32_t segments, uint32_t *mesh);
  BaStatus (*scene_shading)(BaScene scene, uint32_t mesh, float degrees);
  BaStatus (*scene_profile)(BaScene scene, const char *name, const float *profile, size_t np,
                            const float *path, size_t nt, uint32_t segments, uint32_t closed, uint32_t *out);
  BaStatus (*scene_modify)(BaScene scene, uint32_t mesh, const char *op, float x, float y, uint32_t n);
  BaStatus (*scene_boolean)(BaScene scene, uint32_t mesh, uint32_t cutter, const char *op);
  BaStatus (*scene_clearance)(BaScene scene, uint32_t a, uint32_t b, float *signed_aabb_gap);
  BaStatus (*scene_lint)(BaScene scene);
  BaStatus (*scene_blank)(const char *image, uint32_t *blank);
  BaStatus (*scene_import)(BaScene scene, const char *path, uint32_t kind, uint32_t *asset);
  BaStatus (*scene_part)(BaScene scene, uint32_t asset, const char *name, uint32_t *mesh);
  BaStatus (*scene_asset_pose)(BaScene scene, uint32_t asset, uint32_t channel,
                               const char *name, float x, float y, float z);
  BaStatus (*scene_motion)(BaScene scene, uint32_t asset, const char *bmot, uint32_t start);
  BaStatus (*scene_uv)(BaScene scene, uint32_t mesh_id, const float *uv, size_t corners);
  BaStatus (*scene_pose)(BaScene scene, uint32_t mesh_id, uint32_t channel,
                         uint32_t frame, float x, float y, float z);
  BaStatus (*scene_parent)(BaScene scene, uint32_t child, uint32_t parent);
  BaStatus (*scene_material)(BaScene scene, const char *name, const BaMaterial *mat, uint32_t *id);
  BaStatus (*scene_assign)(BaScene scene, uint32_t mesh_id, uint32_t material);
  BaStatus (*scene_texture)(BaScene scene, uint32_t material, const char *path);
  BaStatus (*scene_pbr)(BaScene scene, const char *name, const BaPbr *pbr, uint32_t *material);
  BaStatus (*scene_map)(BaScene scene, uint32_t material, uint32_t channel, const char *path, float strength);
  BaStatus (*scene_uv_scale)(BaScene scene, uint32_t material, float u, float v);
  BaStatus (*shader_node_add)(BaScene scene, uint32_t mat, const char *type, uint32_t *node);
  BaStatus (*shader_set_float)(BaScene scene, uint32_t mat, uint32_t node, const char *key, float value);
  BaStatus (*shader_set_int)(BaScene scene, uint32_t mat, uint32_t node, const char *key, int32_t value);
  BaStatus (*shader_set_vec)(BaScene scene, uint32_t mat, uint32_t node, const char *key, const float xyz[3]);
  BaStatus (*shader_set_str)(BaScene scene, uint32_t mat, uint32_t node, const char *key, const char *value);
  BaStatus (*shader_set_bool)(BaScene scene, uint32_t mat, uint32_t node, const char *key, uint32_t value);
  BaStatus (*shader_set_image)(BaScene scene, uint32_t mat, uint32_t node, const char *path);
  BaStatus (*shader_set_ramp)(BaScene scene, uint32_t mat, uint32_t node,
                              const float *pos, const float *rgba, size_t count);
  BaStatus (*shader_link)(BaScene scene, uint32_t mat, uint32_t src, const char *output,
                          uint32_t dst, const char *input);
  BaStatus (*shader_output)(BaScene scene, uint32_t mat, const char *slot, uint32_t src, const char *output);
  BaStatus (*scene_decal)(BaScene scene, uint32_t target, const char *path, const BaDecal *decal, uint32_t *mesh);
  BaStatus (*mesh_set_attribute)(BaScene scene, uint32_t mesh, const char *name, uint32_t domain,
                                 uint32_t components, const float *data, size_t count);
  BaStatus (*mesh_add_shape_key)(BaScene scene, uint32_t mesh, const char *name,
                                 const float *xyz, size_t count, uint32_t *key);
  BaStatus (*mesh_set_shape_key)(BaScene scene, uint32_t mesh, uint32_t key, float weight);
  BaStatus (*mesh_key_shape_key)(BaScene scene, uint32_t mesh, uint32_t key, uint32_t frame, float weight);
  BaStatus (*object_set_visibility)(BaScene scene, uint32_t mesh, uint32_t rays, uint32_t holdout,
                                    uint32_t shadow_catcher);
  BaStatus (*scene_curves)(BaScene scene, const char *name, uint32_t mat, const float *xyz,
                           const float *radius, size_t count, const uint32_t *offsets,
                           size_t strands, uint32_t *mesh);
  BaStatus (*scene_cloth)(BaScene scene, uint32_t mesh, const BaCloth *cloth, const float *pins,
                          size_t count, const uint32_t *colliders, size_t collider_count);
  BaStatus (*scene_soft_body)(BaScene scene, uint32_t mesh, const BaCloth *cloth, const BaSoftBody *solid,
                              const float *pins, size_t count,
                              const uint32_t *colliders, size_t collider_count);
  BaStatus (*scene_hair)(BaScene scene, uint32_t mesh, const BaHair *hair, const float *spheres, size_t count);
  BaStatus (*scene_rigid)(BaScene scene, const BaRigid *rigid, const BaBody *bodies, size_t count);
  BaStatus (*scene_hdri)(BaScene scene, const char *path, float strength, float rotation);
  BaStatus (*scene_sky)(BaScene scene, float r, float g, float b);
  BaStatus (*scene_atmosphere)(BaScene scene, float elevation, float rotation, float aerosol, float strength);
  BaStatus (*scene_shot)(BaScene scene, uint32_t frame, const char *name, const BaCamera *camera);
  BaStatus (*scene_beat)(BaScene scene, uint32_t frame, const char *name);
  BaStatus (*scene_light)(BaScene scene, const BaLight *light);
  BaStatus (*scene_jet)(BaScene scene, const char *preset, uint32_t material, const BaJet *jet);
  BaStatus (*scene_rain)(BaScene scene, uint32_t material, const BaRain *rain);
  BaStatus (*scene_fluid)(BaScene scene, const char *preset, uint32_t material,
                          const BaJet *jet, const BaLiquidLook *look, const BaCollider *obstacles,
                          size_t count, uint32_t particles_per_cell, float jitter);
  BaStatus (*scene_weather)(BaScene scene, const char *preset, uint32_t material,
                            const BaRain *rain, const BaLiquidLook *look, const BaWeather *weather,
                            const char *puddle_preset, const char *surface_preset);
  BaStatus (*scene_smoke)(BaScene scene, const BaSmoke *smoke, uint32_t *source);
  BaStatus (*scene_vdb)(BaScene scene, uint32_t source, uint32_t frame, const char *path);
  BaStatus (*scene_sequence)(BaScene scene, uint32_t material, const char *directory);
  BaStatus (*scene_frame)(BaScene scene, uint32_t frame);
  BaStatus (*scene_render)(BaScene scene, const BaFilm *film, const char *device,
                           const uint32_t *frames, size_t count, const char *png);
  BaStatus (*scene_bake)(BaScene scene, const BaFilm *film, const char *device, uint32_t frame,
                         uint32_t mesh, const char *type, uint32_t margin, const char *filter,
                         const char *out);
  BaStatus (*scene_render_aovs)(BaScene scene, const BaFilm *film, const char *device, uint32_t frame,
                                const char *passes, const char *out);
  BaStatus (*fluid_create)(const BaWakeConfig *config, BaFluid *out);
  BaStatus (*fluid_step_ns)(BaFluid sim, uint64_t t_ns);
  BaStatus (*fluid_read_mask)(BaFluid sim, uint32_t pass_kind, float *out_buf,
                              size_t capacity, size_t *required);
  BaStatus (*fluid_free)(BaFluid sim);
  BaStatus (*render_bsg1)(const char *worker, const char *descriptor, const char *arena,
                          const char *out_exr, const char *device, const char *aovs);
  BaStatus (*render_bsg1_with_options)(const char *worker, const char *descriptor, const char *arena,
                                       const char *out_exr, const char *device, const char *aovs,
                                       const BaRenderOptions *options);
  BaStatus (*image_from_rgba8)(BaScene scene, const char *name, uint32_t width, uint32_t height,
                               const uint8_t *rgba, const char *space, const char *alpha, uint32_t *id);
  BaStatus (*image_from_rgba32f)(BaScene scene, const char *name, uint32_t width, uint32_t height,
                                 const float *rgba, const char *space, const char *alpha, uint32_t *id);
  BaStatus (*image_load)(BaScene scene, const char *path, const char *space, const char *alpha, uint32_t *id);
  BaStatus (*image_save_png)(BaScene scene, uint32_t image, const char *path);
  BaStatus (*image_udim)(BaScene scene, const char *name, const uint32_t (*tiles)[2], size_t count,
                         const char *space, const char *alpha, uint32_t *id);
  BaStatus (*shader_set_image_id)(BaScene scene, uint32_t mat, uint32_t node, uint32_t image);
  BaStatus (*scene_map_image)(BaScene scene, uint32_t mat, uint32_t channel, uint32_t image, float strength);
  BaStatus (*mesh_set_uv_named)(BaScene scene, uint32_t mesh, const char *name, const float *uv, size_t corners);
  BaStatus (*mesh_uv_unwrap)(BaScene scene, uint32_t mesh, const char *name, const char *method, float margin);
  BaStatus (*texture_extract)(BaScene scene, uint32_t image, const double quad[8],
                              uint32_t width, uint32_t height, uint32_t *id);
  BaStatus (*texture_delight)(BaScene scene, uint32_t image, float strength, float specular_suppress, uint32_t *id);
  BaStatus (*texture_project)(BaScene scene, uint32_t mesh, const char *uv_name, const BaPhoto *views,
                              size_t count, uint32_t size, uint32_t gutter, uint32_t *id, double *coverage_pct);
  BaStatus (*scene_find_mesh)(BaScene scene, const char *name, uint32_t *id);
  BaStatus (*scene_views)(BaScene scene, const BaFilm *film, const char *device, uint32_t frame,
                          const char *preset, const uint32_t *ids, size_t count,
                          uint32_t rulers, uint32_t steps, const char *png);
  BaStatus (*camera_fit)(BaScene scene, const uint32_t *ids, size_t count, uint32_t width, uint32_t height,
                         float azimuth, float elevation, float fill, float lens_mm, BaCamera *out);
  BaStatus (*camera_project)(const BaCamera *camera, uint32_t width, uint32_t height,
                             const float input[3], uint32_t inverse, float out[3]);
  BaStatus (*spatial_clearance_exact)(BaScene scene, uint32_t a, uint32_t b, BaClearance *out);
  BaStatus (*spatial_overlaps)(BaScene scene, const uint32_t *ids, size_t count,
                               BaOverlap *out, size_t capacity, size_t *required);
  BaStatus (*spatial_section)(BaScene scene, uint32_t mesh, const double origin[3], const double normal[3],
                              BaSegment *out, size_t capacity, size_t *required);
  BaStatus (*image_stats)(const char *path, BaImageStats *out);
  BaStatus (*image_diff)(const char *before, const char *after, const char *heatmap_png, BaDiff *out);
  BaStatus (*visual_diff)(const char *before, const char *after, const char *sheet_png, BaDiff *out);
  BaStatus (*visual_diff_scenes)(BaScene before, uint32_t frame_a, BaScene after, uint32_t frame_b,
                                 const BaFilm *film, const char *device, const char *sheet_png, BaDiff *out);
  BaStatus (*scene_find_material)(BaScene scene, const char *name, uint32_t *id);
  BaStatus (*scene_set_pbr)(BaScene scene, uint32_t material, const BaPbr *pbr);
  BaStatus (*scene_clear_lights)(BaScene scene);
  BaStatus (*scene_set_light)(BaScene scene, uint32_t index, const BaLight *light);
  BaStatus (*scene_light_count)(BaScene scene, uint32_t *count);
  BaStatus (*scene_remove_mesh)(BaScene scene, uint32_t mesh);
  BaStatus (*ext_discover)(const char *search_dirs_opt, uint32_t *out_count);
  BaStatus (*ext_load)(const char *manifest_or_lib_path, uint8_t *out_id_buf, size_t out_id_cap, size_t *out_id_len);
  BaStatus (*ext_call)(BaScene scene, const char *op_name, const uint8_t *req_ptr, size_t req_len,
                       uint8_t *out_ptr, size_t out_cap, size_t *out_len);
  BaStatus (*ext_state_get)(BaScene scene, const char *entity_name, const char *slot_id,
                            uint8_t *out_ptr, size_t out_cap, size_t *out_len);
  BaStatus (*ext_state_set)(BaScene scene, const char *entity_name, const char *slot_id,
                            const uint8_t *bytes_ptr, size_t bytes_len);
  BaStatus (*ext_eval)(const char *eval_id, const uint8_t *slot_ptr, size_t slot_len, float frame,
                       const uint8_t *inputs_ptr, size_t inputs_len,
                       uint8_t *out_ptr, size_t out_cap, size_t *out_len);
  BaStatus (*ext_panel)(const char *panel_id, const uint8_t *slot_ptr, size_t slot_len,
                        uint8_t *out_ptr, size_t out_cap, size_t *out_len);
  BaStatus (*ext_overlay)(const char *overlay_id, const uint8_t *slot_ptr, size_t slot_len, float frame,
                          uint8_t *out_ptr, size_t out_cap, size_t *out_len);
  BaStatus (*armature_set_bone_pose)(BaScene scene, uint32_t object_id, const char *bone_name, uint32_t frame,
                                     const float quat_xyzw[4], const float loc_xyz_opt[3]);
  BaStatus (*anim_solve_fullbody_ik)(BaScene scene, uint32_t object_id, uint32_t frame, const char *end_bone,
                                     uint32_t chain_len, const float target_xyz[3],
                                     const float pole_xyz_opt[3], uint32_t iterations);
  BaStatus (*scene_render_sequence)(BaScene scene, const BaFilm *film, const char *device,
                                    const char *out_dir, const char *pattern,
                                    const uint32_t *sparse_frames, size_t sparse_count,
                                    const BaSequenceOptions *options,
                                    BaProgressFn progress_cb, void *progress_user_data);
  BaStatus (*edit_encode_video)(const char *const *frame_paths, size_t frame_count,
                                const BaAudioTrack *audio_tracks, size_t audio_count,
                                const BaVideoOptions *options, const char *out_path);
  BaStatus (*edit_encode_sequence)(const char *frames_dir, const char *pattern,
                                   uint32_t start_frame, uint32_t end_frame, uint32_t step,
                                   const BaAudioTrack *audio_tracks, size_t audio_count,
                                   const BaVideoOptions *options, const char *out_path);
  BaStatus (*scene_render_video)(BaScene scene, const BaFilm *film, const char *device,
                                 const char *keep_frames_dir, const BaSequenceOptions *seq_options,
                                 const BaAudioTrack *audio_tracks, size_t audio_count,
                                 const BaVideoOptions *video_options, const char *out_path,
                                 BaProgressFn progress_cb, void *progress_user_data);
  BaStatus (*scene_render_beats)(BaScene scene, const BaFilm *film, const char *device,
                                 const char *out_dir, const BaBeatMark *beats, size_t beat_count,
                                 const BaBeatsOptions *options,
                                 BaProgressFn progress_cb, void *progress_user_data);
  BaStatus (*scene_liquid)(BaScene scene, const char *preset, uint32_t material,
                           const BaLiquidDomain *domain, const BaLiquidLook *look,
                           const BaEmitter *emitters, size_t emitter_count,
                           const BaObstacle *obstacles, size_t obstacle_count);
  BaStatus (*scene_update_mesh)(BaScene scene, uint32_t mesh_id, const float *xyz, size_t xyz_len,
                                const float *normals, size_t normals_len, const uint32_t *indices,
                                size_t indices_len);
  BaStatus (*mesh_bevel)(BaScene scene, uint32_t id, float width, uint32_t segments, float profile,
                         uint32_t affect_verts);
  BaStatus (*mesh_subdivide)(BaScene scene, uint32_t id, uint32_t cuts, float smoothness);
  BaStatus (*mesh_extrude)(BaScene scene, uint32_t id, float ox, float oy, float oz, float scale);
  BaStatus (*mesh_solidify)(BaScene scene, uint32_t id, float thickness, float offset);
  BaStatus (*mesh_smooth_verts)(BaScene scene, uint32_t id, float factor, uint32_t iterations);
  BaStatus (*mesh_recalc_normals)(BaScene scene, uint32_t id, uint32_t inside);
  BaStatus (*mesh_merge_by_distance)(BaScene scene, uint32_t id, float distance);
  BaStatus (*mesh_remesh)(BaScene scene, uint32_t id, float voxel_size);
  BaStatus (*mesh_decimate)(BaScene scene, uint32_t id, float ratio);
  BaStatus (*mesh_shrinkwrap)(BaScene scene, uint32_t id, uint32_t target_id, float offset);
  BaStatus (*mesh_array)(BaScene scene, uint32_t id, uint32_t count, float ox, float oy, float oz);
  BaStatus (*mesh_mirror_axes)(BaScene scene, uint32_t id, uint32_t axis_mask);
  BaStatus (*mesh_add_modifier)(BaScene scene, uint32_t id, const char *name,
                                const BaModifierSpec *spec);
  BaStatus (*mesh_clear_modifiers)(BaScene scene, uint32_t id);
  BaStatus (*mesh_set_vertex_group)(BaScene scene, uint32_t id, const char *name,
                                    const float *weights, size_t count);
  BaStatus (*mesh_set_creases)(BaScene scene, uint32_t id, const float *values, size_t count);
  BaStatus (*mesh_set_sharp_edges)(BaScene scene, uint32_t id, const uint32_t *edges,
                                   size_t pair_count);
  BaStatus (*scene_add_light)(BaScene scene, const BaLight *light, uint32_t *out_id);
  BaStatus (*light_key_energy)(BaScene scene, uint32_t id, uint32_t frame, float watts);
  BaStatus (*light_key_color)(BaScene scene, uint32_t id, uint32_t frame, float r, float g,
                              float b);
  BaStatus (*light_key_temperature)(BaScene scene, uint32_t id, uint32_t frame, float kelvin);
  BaStatus (*light_set_spread)(BaScene scene, uint32_t id, float radians);
  BaStatus (*light_set_visibility)(BaScene scene, uint32_t id, uint32_t mask);
  BaStatus (*scene_world_fog)(BaScene scene, const BaWorldFog *cfg);
  BaStatus (*scene_world_sky)(BaScene scene, const BaWorldSky *cfg);
  BaStatus (*scene_world_hdri_ex)(BaScene scene, const char *path, float strength, float rotation,
                                  const float *tint_rgb);
  BaStatus (*scene_camera_set_ex)(BaScene scene, const BaCameraEx *cfg);
  BaStatus (*camera_key_loc)(BaScene scene, uint32_t frame, float x, float y, float z);
  BaStatus (*camera_key_target)(BaScene scene, uint32_t frame, float x, float y, float z);
  BaStatus (*camera_key_lens)(BaScene scene, uint32_t frame, float lens_mm);
  BaStatus (*camera_key_dof)(BaScene scene, uint32_t frame, float focus_m, float fstop);
  BaStatus (*camera_set_shutter)(BaScene scene, float shutter);
  BaStatus (*anim_set_interpolation)(BaScene scene, uint32_t id, uint32_t channel, uint32_t mode);
  BaStatus (*object_add_constraint)(BaScene scene, uint32_t id, uint32_t kind, uint32_t target_id,
                                    float influence, uint32_t track_axis, uint32_t up_axis);
  BaStatus (*object_clear_constraints)(BaScene scene, uint32_t id);
  BaStatus (*scene_add_force_field)(BaScene scene, const BaForceField *cfg);
  BaStatus (*scene_clear_force_fields)(BaScene scene);
  BaStatus (*scene_cloth_vgroup)(BaScene scene, uint32_t id, const BaCloth *cfg,
                                 const char *pin_group, const uint32_t *colliders, size_t count);
  BaStatus (*scene_cloth_ex)(BaScene scene, uint32_t id, const BaCloth *cfg, const float *pins,
                             size_t pin_count, const BaColliderConfig *colliders,
                             size_t collider_count);
  BaStatus (*scene_soft_body_vgroup)(BaScene scene, uint32_t id, const BaCloth *cfg,
                                     const BaSoftBody *solid, const char *pin_group,
                                     const uint32_t *colliders, size_t count);
  BaStatus (*scene_hair_ex)(BaScene scene, uint32_t id, const BaHair *cfg, const float *spheres,
                            size_t sphere_count, const uint32_t *collider_meshes,
                            size_t mesh_count);
  BaStatus (*scene_smoke_ex)(BaScene scene, const BaSmokeEx *cfg, const BaGasEmitter *emitters,
                             size_t emitter_count, const uint32_t *colliders, size_t collider_count,
                             uint32_t *out_id);
  BaStatus (*scene_set_color_config)(BaScene scene, const BaColorConfig *cfg);
  BaStatus (*scene_set_glare)(BaScene scene, const BaGlareConfig *cfg);
  BaStatus (*image_apply_glare)(const char *in_path, const BaGlareConfig *cfg,
                                const char *out_path);
  BaStatus (*scene_render_exr)(BaScene scene, const BaFilm *film, const char *device,
                               uint32_t frame, const char *passes, uint32_t denoise,
                               uint32_t transparent_film, const char *path);
  BaStatus (*scene_bake_selected)(BaScene scene, uint32_t frame, const BaBakeConfig *cfg,
                                  const char *out_path);
  BaStatus (*scene_import_asset)(BaScene scene, const char *path, uint32_t *out_asset_id);
  BaStatus (*scene_export_asset)(BaScene scene, uint32_t frame, const char *path);
  BaStatus (*scene_open_native)(const char *path, BaScene *out);
  BaStatus (*scene_info)(BaScene scene, BaSceneInfo *out);
  BaStatus (*scene_get_frame)(BaScene scene, int32_t *out_frame);
  BaStatus (*scene_set_frame_range)(BaScene scene, int32_t start, int32_t end);
  BaStatus (*scene_set_fps)(BaScene scene, uint32_t fps, float fps_base);
  BaStatus (*scene_find_object)(BaScene scene, const char *name, uint32_t *out_id);
  BaStatus (*scene_objects)(BaScene scene, const char *pattern, uint32_t *out_ids, size_t cap,
                              size_t *out_len);
  BaStatus (*scene_selected)(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
  BaStatus (*scene_set_selected)(BaScene scene, const uint32_t *ids, size_t count,
                              uint32_t active_id);
  BaStatus (*scene_find_collection)(BaScene scene, const char *name, uint32_t *out_id);
  BaStatus (*scene_collections)(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
  BaStatus (*collection_name)(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
  BaStatus (*collection_objects)(BaScene scene, uint32_t id, uint32_t recursive, uint32_t *out_ids,
                              size_t cap, size_t *out_len);
  BaStatus (*scene_materials)(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
  BaStatus (*scene_lights)(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
  BaStatus (*scene_cameras)(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len);
  BaStatus (*scene_link_asset)(BaScene scene, const char *blend_path, const char *name,
                              uint32_t make_override, uint32_t *out_ids, size_t cap,
                              size_t *out_len);
  BaStatus (*object_name)(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
  BaStatus (*object_kind)(BaScene scene, uint32_t id, uint32_t *out_kind);
  BaStatus (*object_bounds)(BaScene scene, uint32_t id, uint32_t evaluated, BaBounds *out);
  BaStatus (*object_get_pos)(BaScene scene, uint32_t id, float out_xyz[3]);
  BaStatus (*object_get_rot)(BaScene scene, uint32_t id, float out_xyz[3]);
  BaStatus (*object_get_scale)(BaScene scene, uint32_t id, float out_xyz[3]);
  BaStatus (*object_move_by)(BaScene scene, uint32_t id, float dx, float dy, float dz);
  BaStatus (*object_rotate_by)(BaScene scene, uint32_t id, float drx, float dry, float drz);
  BaStatus (*object_get_parent)(BaScene scene, uint32_t id, uint32_t *out_has_parent,
                              uint32_t *out_parent_id);
  BaStatus (*object_unparent)(BaScene scene, uint32_t id);
  BaStatus (*object_children)(BaScene scene, uint32_t id, uint32_t *out_ids, size_t cap,
                              size_t *out_len);
  BaStatus (*object_duplicate)(BaScene scene, uint32_t id, const char *new_name,
                              uint32_t linked_data, uint32_t *out_id);
  BaStatus (*object_delete)(BaScene scene, uint32_t id);
  BaStatus (*object_set_hidden)(BaScene scene, uint32_t id, uint32_t hidden);
  BaStatus (*object_is_hidden)(BaScene scene, uint32_t id, uint32_t *out_hidden);
  BaStatus (*object_place_on)(BaScene scene, uint32_t id, uint32_t target_id, float gap);
  BaStatus (*object_align_to)(BaScene scene, uint32_t id, uint32_t target_id, uint32_t axis_mask,
                              uint32_t mode);
  BaStatus (*object_material_slots)(BaScene scene, uint32_t id, uint32_t *out_mat_ids, size_t cap,
                              size_t *out_len);
  BaStatus (*object_modifiers)(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
  BaStatus (*object_shape_keys)(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
  BaStatus (*object_attributes)(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
  BaStatus (*mesh_join)(BaScene scene, uint32_t target_id, const uint32_t *other_ids, size_t count);
  BaStatus (*mesh_set_modifier_param)(BaScene scene, uint32_t id, const char *mod_name,
                              const char *param_name, float value);
  BaStatus (*mesh_remove_modifier)(BaScene scene, uint32_t id, const char *mod_name);
  BaStatus (*mesh_apply_modifiers)(BaScene scene, uint32_t id);
  BaStatus (*mesh_set_shape_key_name)(BaScene scene, uint32_t id, const char *key_name,
                              float value);
  BaStatus (*mesh_key_shape_key_name)(BaScene scene, uint32_t id, const char *key_name,
                              uint32_t frame, float value);
  BaStatus (*material_name)(BaScene scene, uint32_t mat_id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
  BaStatus (*material_set_float)(BaScene scene, uint32_t mat_id, uint32_t param, float value);
  BaStatus (*material_get_float)(BaScene scene, uint32_t mat_id, uint32_t param, float *out_value);
  BaStatus (*material_set_color)(BaScene scene, uint32_t mat_id, uint32_t param, float r, float g,
                              float b, float a);
  BaStatus (*material_get_color)(BaScene scene, uint32_t mat_id, uint32_t param, float out_rgba[4]);
  BaStatus (*light_find)(BaScene scene, const char *name, uint32_t *out_id);
  BaStatus (*light_name)(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap, size_t *out_len);
  BaStatus (*light_as_object)(BaScene scene, uint32_t id, uint32_t *out_obj_id);
  BaStatus (*light_get_pos)(BaScene scene, uint32_t id, float out_xyz[3]);
  BaStatus (*light_set_pos)(BaScene scene, uint32_t id, float x, float y, float z);
  BaStatus (*light_look_at)(BaScene scene, uint32_t id, float tx, float ty, float tz);
  BaStatus (*light_set_energy)(BaScene scene, uint32_t id, float watts);
  BaStatus (*light_get_energy)(BaScene scene, uint32_t id, float *out_watts);
  BaStatus (*light_set_color)(BaScene scene, uint32_t id, float r, float g, float b);
  BaStatus (*light_get_color)(BaScene scene, uint32_t id, float out_rgb[3]);
  BaStatus (*light_set_temperature)(BaScene scene, uint32_t id, float kelvin);
  BaStatus (*light_set_shadow)(BaScene scene, uint32_t id, uint32_t enabled);
  BaStatus (*camera_find)(BaScene scene, const char *name, uint32_t *out_id);
  BaStatus (*camera_active)(BaScene scene, uint32_t *out_id);
  BaStatus (*camera_set_active)(BaScene scene, uint32_t id);
  BaStatus (*camera_add)(BaScene scene, const char *name, const BaCamera *cam, uint32_t *out_id);
  BaStatus (*camera_name)(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len);
  BaStatus (*camera_as_object)(BaScene scene, uint32_t id, uint32_t *out_obj_id);
  BaStatus (*camera_get_pos)(BaScene scene, uint32_t id, float out_xyz[3]);
  BaStatus (*camera_set_pos)(BaScene scene, uint32_t id, float x, float y, float z);
  BaStatus (*camera_look_at)(BaScene scene, uint32_t id, float tx, float ty, float tz);
  BaStatus (*camera_set_lens)(BaScene scene, uint32_t id, float lens_mm);
  BaStatus (*camera_get_lens)(BaScene scene, uint32_t id, float *out_lens_mm);
  BaStatus (*camera_set_dof)(BaScene scene, uint32_t id, float focus_m, float fstop);
  BaStatus (*camera_set_shift)(BaScene scene, uint32_t id, float shift_x, float shift_y);
  BaStatus (*camera_frame_object)(BaScene scene, uint32_t cam_id, uint32_t obj_id, float margin);
  BaStatus (*scene_snow)(BaScene scene, const BaSnowConfig *cfg,
                         const BaSnowMaterial *materials, size_t material_count,
                         const BaSnowSolid *solids, size_t solid_count,
                         const BaSnowCover *covers, size_t cover_count,
                         const uint32_t *receivers, size_t receiver_count,
                         const BaSnowVolume *volumes, size_t volume_count,
                         const BaSnowWind *wind, const BaSnowFall *fall,
                         const BaSnowPowder *powder, const BaSnowLook *look,
                         const char *cache_dir, uint32_t *out);
  BaStatus (*scene_snow_stats)(BaScene scene, uint32_t index, BaSnowStats *stats);
  BaStatus (*scene_snow_contact)(BaScene scene, uint32_t index, uint32_t solid, float out[6]);
  BaStatus (*snow_material)(const char *name, BaSnowMaterial *out);
  BaStatus (*scene_curves_uv)(BaScene scene, const char *name, uint32_t mat, const float *xyz, const float *radius,
      size_t count, const uint32_t *offsets, size_t strands, const float *surface_uv, uint32_t *id);
  BaStatus (*curves_update)(BaScene scene, uint32_t id, const float *xyz, const float *radius, size_t count);
  BaStatus (*curves_set_attribute)(BaScene scene, uint32_t id, const char *name, uint32_t domain, uint32_t components,
      const float *data, size_t count);
  BaStatus (*scene_curves_shape)(BaScene scene, uint32_t shape, uint32_t subdivisions);
  BaStatus (*ext_root)(const char *ext_id, uint8_t *out, size_t cap, size_t *out_len);
  BaStatus (*ext_library)(const char *library_id, uint8_t *out, size_t cap, size_t *out_len);
  BaStatus (*actor_bind)(BaScene scene, const char *entity, const char *eval_id, const uint8_t *state,
      size_t state_len, uint32_t *object);
  BaStatus (*actor_unbind)(BaScene scene, const char *entity, uint32_t keep_parts);
  BaStatus (*actor_update)(BaScene scene, const char *entity);
  BaStatus (*actor_parts)(BaScene scene, const char *entity, uint32_t *ids, size_t cap, size_t *out_len);
  BaStatus (*actor_part)(BaScene scene, const char *entity, const char *part, uint32_t *id);
  BaStatus (*actor_eval)(BaScene scene, const char *entity, float frame, uint8_t *out, size_t cap, size_t *out_len);
  BaStatus (*actor_channel_set)(BaScene scene, const char *entity, const char *name, uint32_t kind, const float *v,
      uint32_t id);
  BaStatus (*actor_channel_keys)(BaScene scene, const char *entity, const char *name, uint32_t kind, const float *frames,
      const float *values, const uint32_t *ids, size_t count, uint32_t interpolation);
  BaStatus (*actor_channel_get)(BaScene scene, const char *entity, const char *name, float frame, BaChannelValue *out);
  BaStatus (*actor_channel_clear)(BaScene scene, const char *entity, const char *name);
  BaStatus (*actor_apply)(BaScene scene, const char *entity, const char *library_id, const char *item_id,
      float frame, uint32_t flags);
  BaStatus (*actor_bake)(BaScene scene, const char *entity, const BaActorBake *options, const char *path_opt);
  BaStatus (*actor_bake_clear)(BaScene scene, const char *entity);
  BaStatus (*actor_bake_info)(BaScene scene, const char *entity, BaActorBakeInfo *out);
  BaStatus (*scene_render_ex)(BaScene scene, const BaFilm *film, const char *device,
                              const uint32_t *frames, size_t count, uint32_t denoise,
                              const char *png);
  BaStatus (*scene_couple_snow_liquid)(BaScene scene, const BaSnowLiquidCoupling *cfg);
  BaStatus (*scene_bake_ex)(BaScene scene, uint32_t target_id, const uint32_t *source_ids,
      size_t source_count, const char *opts_json);
  BaStatus (*mesh_uv_layers)(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len);
  BaStatus (*mesh_uv_add)(BaScene scene, uint32_t id, const char *name);
  BaStatus (*mesh_uv_remove)(BaScene scene, uint32_t id, const char *name);
  BaStatus (*mesh_uv_set_active)(BaScene scene, uint32_t id, const char *name, uint32_t set_render);
  BaStatus (*mesh_uv_smart_project)(BaScene scene, uint32_t id, const char *name, float angle_deg,
      float island_margin);
  BaStatus (*mesh_uv_lightmap_pack)(BaScene scene, uint32_t id, const char *name, float margin);
  BaStatus (*mesh_attr_names)(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len);
  BaStatus (*mesh_attr_add)(BaScene scene, uint32_t id, const char *name, uint32_t domain,
      uint32_t kind);
  BaStatus (*mesh_attr_remove)(BaScene scene, uint32_t id, const char *name);
  BaStatus (*mesh_attr_set_colors)(BaScene scene, uint32_t id, const char *name, uint32_t domain,
      const float *rgba, size_t count);
  BaStatus (*mesh_attr_read_colors)(BaScene scene, uint32_t id, const char *name, float *out_rgba,
      size_t cap_floats, size_t *out_floats);
  BaStatus (*object_set_material_slot)(BaScene scene, uint32_t id, uint32_t slot, uint32_t mat_id);
  BaStatus (*object_clear_materials)(BaScene scene, uint32_t id);
  BaStatus (*image_save_ex)(BaScene scene, uint32_t id, const char *path);
  BaStatus (*image_pack)(BaScene scene, uint32_t id);
  BaStatus (*scene_save_blend_ex)(BaScene scene, const char *path, uint32_t relative_remap,
      uint32_t autopack, uint32_t compress, uint32_t copy);
  BaStatus (*scene_export_asset_ex)(BaScene scene, const char *path, const char *opts_json);
  BaStatus (*scene_purge_orphans)(BaScene scene, uint32_t *out_removed);
  BaStatus (*object_poly_count)(BaScene scene, uint32_t id, uint64_t *out_verts,
      uint64_t *out_faces, uint64_t *out_tris);
  BaStatus (*scene_snow_materialize)(BaScene scene, uint32_t snow_index, uint32_t frame,
      const char *name, uint32_t *out_id);
  BaStatus (*scene_snow_bake_maps)(BaScene scene, uint32_t snow_index, uint32_t frame,
      const char *opts_json);
  BaStatus (*scene_find_image)(BaScene scene, const char *name, uint32_t *out_id);
  BaStatus (*host_arg_count)(uint32_t *out_count);
  BaStatus (*host_arg_get)(const char *key, uint8_t *out_buf, size_t cap,
      size_t *out_len, uint32_t *out_found);
  BaStatus (*host_arg_at)(uint32_t index, uint8_t *out_key, size_t key_cap,
      size_t *out_key_len, uint8_t *out_val, size_t val_cap,
      size_t *out_val_len);
  BaStatus (*scene_set_render_engine)(BaScene scene, const char *engine_name);
  BaStatus (*scene_garments)(BaScene scene, const BaGarmentConfig *cfg,
                             const BaGarment *garments, size_t garment_count,
                             const BaGarmentMaterial *materials, size_t material_count,
                             const BaGarmentZone *zones, size_t zone_count,
                             const BaGarmentSeam *seams, size_t seam_count,
                             const BaGarmentCrease *creases, size_t crease_count,
                             const BaGarmentChamber *chambers, size_t chamber_count,
                             const BaGarmentBody *bodies, size_t body_count,
                             const BaGarmentWind *wind,
                             const float *weights, size_t weight_count,
                             const uint32_t *indices, size_t index_count,
                             const char *names, const char *cache_dir, uint32_t *out);
  BaStatus (*scene_garment_stats)(BaScene scene, uint32_t index, BaGarmentStats *stats);
  BaStatus (*garment_material)(const char *name, BaGarmentMaterial *out);
  BaStatus (*scene_get_render_settings)(BaScene scene, BaRenderSettings *settings);
  BaStatus (*scene_set_render_settings)(BaScene scene, const BaRenderSettings *settings);
  BaStatus (*light_link)(BaScene scene, uint32_t id, uint32_t links, const uint32_t *objects,
                         size_t count, uint32_t exclude);
  BaStatus (*mesh_read)(BaScene scene, uint32_t id, uint32_t evaluated, BaMeshInfo *info,
                        float *positions, float *uvs,
                        uint32_t *face_offsets, uint32_t *corner_points,
                        uint32_t *face_materials, uint8_t *face_flat, uint32_t *triangles,
                        uint32_t *triangle_faces, uint32_t *sharp_edges);
  BaStatus (*scene_set_view_curves)(BaScene scene, const BaViewCurves *curves,
                                    const BaCurvePoint *points, size_t count);
  BaStatus (*links_new)(const float *nodes, size_t node_count,
                        const BaLinksRod *rods, size_t rod_count,
                        const BaLinksBody *bodies, size_t body_count,
                        const float *body_points, size_t body_point_count,
                        const BaLinksJoint *joints, size_t joint_count,
                        const BaLinksCollider *colliders, size_t collider_count,
                        const uint32_t *triangles, size_t triangle_count,
                        const uint32_t *face_groups, size_t face_group_count,
                        BaLinks *out);
  BaStatus (*links_pose)(BaLinks links, const float *nodes, size_t node_count,
                         const float *poses, size_t pose_count);
  BaStatus (*links_step)(BaLinks links, const BaLinksStep *step,
                         const float *vertices, size_t vertex_count,
                         const float *targets, size_t target_count,
                         BaLinksStats *stats);
  BaStatus (*links_read)(BaLinks links, float *nodes, size_t node_count,
                         float *node_quats, size_t quat_count,
                         float *poses, size_t pose_count);
  BaStatus (*links_free)(BaLinks links);
  BaStatus (*scene_set_film_engine)(BaScene scene, const char *engine_name, uint32_t *out_prev);
  BaStatus (*scene_garments_ex)(BaScene scene, const BaGarmentConfig *cfg,
                                const BaGarment *garments, size_t garment_count,
                                const BaGarmentMaterial *materials, size_t material_count,
                                const BaGarmentZone *zones, size_t zone_count,
                                const BaGarmentSeam *seams, size_t seam_count,
                                const BaGarmentCrease *creases, size_t crease_count,
                                const BaGarmentChamber *chambers, size_t chamber_count,
                                const BaGarmentBody *bodies, size_t body_count,
                                const BaGarmentAttachment *attachments, size_t attachment_count,
                                const BaGarmentTie *ties, size_t tie_count,
                                const BaGarmentCollisionPair *disabled_collisions,
                                size_t disabled_collision_count,
                                const BaGarmentWind *wind,
                                const float *weights, size_t weight_count,
                                const uint32_t *indices, size_t index_count,
                                const char *names, const char *cache_dir, uint32_t *out);
  BaStatus (*scene_hair_groom)(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                               uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                               const float *capsules, size_t capsule_count,
                               const uint32_t *collider_meshes, size_t mesh_count);
  BaStatus (*scene_hair_settle)(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                const float *capsules, size_t capsule_count,
                                const uint32_t *collider_meshes, size_t mesh_count,
                                BaHairSettleStats *out_stats);
  BaStatus (*scene_fur_children)(BaScene scene, uint32_t guides_id, uint32_t skin_mesh_id,
                                 uint32_t material_id, const char *name,
                                 const BaFurLayer *layers, size_t layer_count,
                                 const float *density_weights, size_t density_count,
                                 const uint32_t *part_ids, size_t part_count, uint32_t *out_id);
  BaStatus (*scene_hair_groom_ex)(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                  uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                  const float *capsules, size_t capsule_count,
                                  const uint32_t *collider_meshes, size_t mesh_count,
                                  const float *initial_positions, size_t initial_point_count);
  BaStatus (*scene_hair_settle_ex)(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                   uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                   const float *capsules, size_t capsule_count,
                                   const uint32_t *collider_meshes, size_t mesh_count,
                                   const float *initial_positions, size_t initial_point_count,
                                   BaHairSettleStats *out_stats);
  BaStatus (*hair_settle_raw)(const BaHairGroom *cfg, const BaHairRawInput *input,
                              float *out_positions, BaHairSettleStats *out_stats);
  BaStatus (*hair_step_raw)(const BaHairGroom *cfg, const BaHairRawInput *input,
                            float *out_positions, float *out_velocities,
                            BaHairSettleStats *out_stats);
  BaStatus (*fur_children_raw)(const BaHairRawInput *input, const float *skin_uvs,
                               const BaFurLayer *layers, size_t layer_count,
                               const float *density_weights, size_t density_count,
                               const uint32_t *part_ids, size_t part_count,
                               BaFurChildrenRaw *out);
  BaStatus (*fur_children_raw_free)(BaFurChildrenRaw *out);
  BaStatus (*soft_step_raw)(const BaSoftRawInput *input, float *out);
  BaStatus (*soft_layer_raw)(const BaSoftLayer *cells, size_t count, const float *loads,
                             size_t samples, uint32_t force_cpu, BaSoftResponse *out);
  BaStatus (*soft_skin_raw)(float *points, size_t count, const uint32_t *faces, size_t triangles,
                            const BaSoftConstraint *constraints, const BaSoftCapsule *capsules,
                            size_t obstacles);
  BaStatus (*scene_snow_look)(BaScene scene, uint32_t *out);
  void (*set_last_error)(const uint8_t *msg, size_t len);
  BaStatus (*scene_snow_vertex_contact)(BaScene scene, uint32_t index, uint32_t solid,
                                        float *out, size_t cap, size_t *out_len);
  BaStatus (*scene_snow_apply_contact)(BaScene scene, uint32_t index, uint32_t frame);
  BaStatus (*cloth_settle_raw)(const BaClothRawInput *input, float *out_positions,
                               float *out_folds);
  BaStatus (*cloth_folds_raw)(const float *rest_pos, const float *posed_pos, size_t vert_count,
                              const uint32_t *tris, size_t tri_count,
                              const BaClothBendHinge *hinges, size_t hinge_count,
                              float *out_pos, float *out_slack);
  BaStatus (*hair_clamp_raw)(const uint32_t *offsets, size_t strand_count, const float *positions,
                             const float *radii, size_t point_count,
                             const float *skin_verts, size_t skin_vert_count,
                             const uint32_t *skin_tris, size_t skin_tri_count,
                             float clearance, float max_depth, uint32_t flags,
                             float *out_positions, uint32_t *out_lifted);
  BaStatus (*links_speed)(BaLinks links, const float *speeds, size_t body_count);
  BaStatus (*links_pairs)(BaLinks links, const BaLinksPair *pairs, size_t pair_count);
  BaStatus (*armature_bones)(BaScene scene, uint32_t object, uint8_t *out_ptr, size_t out_cap,
                             size_t *out_len);
  BaStatus (*armature_bone_matrix)(BaScene scene, uint32_t object, const char *bone, float frame,
                                   float *out_mat3x4);
  BaStatus (*object_parent_bone)(BaScene scene, uint32_t object, uint32_t target, const char *bone);
  BaStatus (*armature_put)(BaScene scene, uint32_t object, const BaBoneDef *bones,
                           size_t bone_count, const uint8_t *names, size_t names_len);
  BaStatus (*armature_key_bones)(BaScene scene, uint32_t object, const char *layer, uint32_t mode,
                                 const float *frames, size_t frame_count,
                                 const uint8_t *bone_names, size_t bone_names_len,
                                 size_t bone_count, const float *quats_xyzw,
                                 const float *locations_opt);
  BaStatus (*armature_add_ik)(BaScene scene, uint32_t object, const char *bone, uint32_t target,
                              const char *subtarget_opt, uint32_t pole_target,
                              const char *pole_subtarget_opt, float pole_angle, uint32_t chain_len,
                              uint32_t iterations);
  BaStatus (*scene_instances)(BaScene scene, const char *name, uint32_t prototype,
                              const float *transforms, size_t count, uint32_t *out_id);
  BaStatus (*scene_instances_trs)(BaScene scene, const char *name, uint32_t prototype,
                                  const float *positions, const float *rotations, uint32_t rot_mode,
                                  const float *scales, uint32_t scale_stride, size_t count,
                                  uint32_t *out_id);
  BaStatus (*scene_point_cloud)(BaScene scene, const char *name, const float *positions,
                                const float *radii, size_t count, uint32_t *out_id);
  BaStatus (*object_set_instance_ids)(BaScene scene, uint32_t object, const uint32_t *ids,
                                      size_t count);
  BaStatus (*scene_liquid_ex)(BaScene scene, const char *preset, uint32_t material,
      const BaLiquidDomain *domain, const BaLiquidLook *look,
      const BaEmitter *emitters, size_t emitter_count,
      const BaObstacle *obstacles, size_t obstacle_count,
      const BaLiquidOptions *options, const BaWindowKey *window_keys, size_t window_key_count,
      const char *nested_parent_dir, const char *nested_export_dir);
  BaStatus (*scene_loft)(BaScene scene, const char *name,
                         const float *points, size_t total_points,
                         const uint32_t *ring_lengths, size_t ring_count,
                         uint32_t flags, uint32_t *out_id);
  BaStatus (*scene_tube_path)(BaScene scene, const char *name,
                              const float *path, size_t path_count,
                              float radius, const float *radii, uint32_t radius_stride,
                              uint32_t segments, const float *up,
                              uint32_t flags, uint32_t *out_id);
  BaStatus (*scene_sweep_with)(BaScene scene, const char *name,
                               const float *profile, size_t profile_count,
                               const float *path, size_t path_count,
                               const float *scales, uint32_t scale_stride,
                               float twist_deg, const float *twists_deg,
                               const float *up, uint32_t flags, uint32_t *out_id);
  BaStatus (*scene_extrude_2d)(BaScene scene, const char *name,
                               const float *outline, size_t outline_count,
                               const float *holes, size_t total_hole_points,
                               const uint32_t *hole_lengths, size_t hole_count,
                               float z0, float depth, float bevel,
                               uint32_t bevel_segments, uint32_t flags,
                               uint32_t *out_id);
  BaStatus (*material_set_extras_json)(BaScene scene, uint32_t mat_id,
                                       const char *json, uint32_t merge);
  BaStatus (*material_get_extras_json)(BaScene scene, uint32_t mat_id,
                                       uint8_t *out_buf, size_t cap,
                                       size_t *out_len);
  BaStatus (*curves_read)(BaScene scene, uint32_t id, float *xyz, float *radius, uint32_t *offsets, size_t *count, size_t *strands);
  BaStatus (*mesh_vertex_group_names)(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len);
  BaStatus (*mesh_read_vertex_group)(BaScene scene, uint32_t id, const char *name, float *out_weights, size_t cap, size_t *out_len);
  BaStatus (*mesh_read_attribute)(BaScene scene, uint32_t id, const char *name, uint32_t *out_domain, uint32_t *out_components, float *out_values, size_t cap_floats, size_t *out_floats);
} BaHostApi;

/* Generic Native Extension API (ba-ext v2) & Armature Pose / Full-Body IK */
BaStatus ba_ext_discover(const char *search_dirs_opt, uint32_t *out_count);
BaStatus ba_ext_load(const char *manifest_or_lib_path, uint8_t *out_id_buf, size_t out_id_cap, size_t *out_id_len);
/* The operation runs once. If out_cap is too small, BA_BUFFER_TOO_SMALL reports the size
 * and the reply is kept: the same call again, with room for it and before any other
 * ba_ext_call on this thread, delivers it without running the operation again. */
BaStatus ba_ext_call(BaScene scene, const char *op_name, const uint8_t *req_ptr, size_t req_len,
                     uint8_t *out_ptr, size_t out_cap, size_t *out_len);
BaStatus ba_ext_state_get(BaScene scene, const char *entity_name, const char *slot_id,
                          uint8_t *out_ptr, size_t out_cap, size_t *out_len);
BaStatus ba_ext_state_set(BaScene scene, const char *entity_name, const char *slot_id,
                          const uint8_t *bytes_ptr, size_t bytes_len);
BaStatus ba_ext_eval(const char *eval_id, const uint8_t *slot_ptr, size_t slot_len, float frame,
                     const uint8_t *inputs_ptr, size_t inputs_len,
                     uint8_t *out_ptr, size_t out_cap, size_t *out_len);
BaStatus ba_ext_panel(const char *panel_id, const uint8_t *slot_ptr, size_t slot_len,
                      uint8_t *out_ptr, size_t out_cap, size_t *out_len);
BaStatus ba_ext_overlay(const char *overlay_id, const uint8_t *slot_ptr, size_t slot_len, float frame,
                        uint8_t *out_ptr, size_t out_cap, size_t *out_len);
BaStatus ba_armature_set_bone_pose(BaScene scene, uint32_t object_id, const char *bone_name, uint32_t frame,
                                   const float quat_xyzw[4], const float loc_xyz_opt[3]);
BaStatus ba_anim_solve_fullbody_ik(BaScene scene, uint32_t object_id, uint32_t frame, const char *end_bone,
                                   uint32_t chain_len, const float target_xyz[3],
                                   const float pole_xyz_opt[3], uint32_t iterations);
BaStatus ba_armature_bones(BaScene scene, uint32_t object, uint8_t *out_ptr, size_t out_cap,
                           size_t *out_len);
BaStatus ba_armature_bone_matrix(BaScene scene, uint32_t object, const char *bone, float frame,
                                 float *out_mat3x4);
BaStatus ba_object_parent_bone(BaScene scene, uint32_t object, uint32_t target, const char *bone);
BaStatus ba_armature_put(BaScene scene, uint32_t object, const BaBoneDef *bones, size_t bone_count,
                         const uint8_t *names, size_t names_len);
BaStatus ba_armature_key_bones(BaScene scene, uint32_t object, const char *layer, uint32_t mode,
                               const float *frames, size_t frame_count, const uint8_t *bone_names,
                               size_t bone_names_len, size_t bone_count, const float *quats_xyzw,
                               const float *locations_opt);
BaStatus ba_armature_add_ik(BaScene scene, uint32_t object, const char *bone, uint32_t target,
                            const char *subtarget_opt, uint32_t pole_target,
                            const char *pole_subtarget_opt, float pole_angle, uint32_t chain_len,
                            uint32_t iterations);

/* Bulk mesh instance cloud: N local-space row-major 3x4 affine transforms
 * referencing a prototype mesh object; the cloud owns one entity transform,
 * visibility, motion and rays while all instances share its prototype BLAS.
 * rotations is null or rot_mode 0 XYZ Euler radians (3*N) / 1 xyzw quats
 * (4*N); scales is null or scale_stride 1 uniform (N) / 3 xyz (3*N). */
BaStatus ba_scene_instances(BaScene scene, const char *name, uint32_t prototype,
                            const float *transforms, size_t count, uint32_t *out_id);
BaStatus ba_scene_instances_trs(BaScene scene, const char *name, uint32_t prototype,
                                const float *positions, const float *rotations, uint32_t rot_mode,
                                const float *scales, uint32_t scale_stride, size_t count,
                                uint32_t *out_id);
/* Native point cloud with xyz triples, non-negative radii, and point attributes
 * supplied by ba_mesh_set_attribute (point domain). */
BaStatus ba_scene_point_cloud(BaScene scene, const char *name, const float *positions,
                              const float *radii, size_t count, uint32_t *out_id);
/* Per-instance random ids for an instance cloud object. */
BaStatus ba_object_set_instance_ids(BaScene scene, uint32_t object, const uint32_t *ids,
                                    size_t count);
BaStatus ba_scene_liquid_ex(BaScene scene, const char *preset, uint32_t material,
                            const BaLiquidDomain *domain, const BaLiquidLook *look,
                            const BaEmitter *emitters, size_t emitter_count,
                            const BaObstacle *obstacles, size_t obstacle_count,
                            const BaLiquidOptions *options, const BaWindowKey *window_keys,
                            size_t window_key_count, const char *nested_parent_dir,
                            const char *nested_export_dir);
/* Loft rings: points holds total_points XYZ triples; ring_lengths holds the
 * vertex count of each of ring_count consecutive rings and must sum to
 * total_points. Each ring has 1 vertex (shared apex) or 3 or more; a 1-point
 * ring, or an all-coincident end ring on an open loft, collapses to a shared
 * apex. Every point must be finite. flags is a bitwise OR of
 * BA_LOFT_CAP_START, BA_LOFT_CAP_END and BA_LOFT_CLOSED. name is a non-empty
 * unique UTF-8 mesh name; out_id is required. */
BaStatus ba_scene_loft(BaScene scene, const char *name,
                       const float *points, size_t total_points,
                       const uint32_t *ring_lengths, size_t ring_count,
                       uint32_t flags, uint32_t *out_id);
/* Sweep a circle or ellipse along path (path_count XYZ triples). radius_stride
 * 0 uses constant radius (radii is ignored and may be NULL); stride 1 reads
 * path_count radii (0 at an open end gives a shared apex tip); stride 2 reads
 * 2 * path_count X/Y radii (both 0 at an open end gives a shared apex tip).
 * Other strides are invalid. segments >= 3. up is NULL or a finite, non-zero
 * three-component vector. flags is BA_SWEEP_CAPS | BA_SWEEP_CLOSED. name,
 * out_id and finite path contract as for ba_scene_loft. */
BaStatus ba_scene_tube_path(BaScene scene, const char *name,
                            const float *path, size_t path_count,
                            float radius, const float *radii, uint32_t radius_stride,
                            uint32_t segments, const float *up,
                            uint32_t flags, uint32_t *out_id);
/* Sweep profile (profile_count XY pairs) along path (path_count XYZ triples).
 * scale_stride 0 uses unit scale (scales is ignored and may be NULL); stride 1
 * reads path_count uniform floats; stride 2 reads 2 * path_count X/Y floats
 * (0 at an open end gives a shared apex tip). twist_deg is a total twist in
 * degrees distributed along the path; twists_deg is NULL or path_count finite
 * per-point twist angles (do not combine non-zero twist_deg with non-NULL
 * twists_deg). up is NULL or a finite, non-zero three-component vector.
 * flags is BA_SWEEP_CAPS | BA_SWEEP_CLOSED. */
BaStatus ba_scene_sweep_with(BaScene scene, const char *name,
                             const float *profile, size_t profile_count,
                             const float *path, size_t path_count,
                             const float *scales, uint32_t scale_stride,
                             float twist_deg, const float *twists_deg,
                             const float *up, uint32_t flags, uint32_t *out_id);
/* Extrude a closed 2D outline (outline_count XY pairs) from z0 by depth with
 * optional holes (total_hole_points XY pairs in hole_count rings described by
 * hole_lengths; when hole_count is 0 total_hole_points must be 0 and holes /
 * hole_lengths may be NULL). bevel is the rim bevel width (0 disables bevel;
 * bevel_segments >= 1 is required when bevel > 0). flags is BA_EXTRUDE_CAPS. */
BaStatus ba_scene_extrude_2d(BaScene scene, const char *name,
                             const float *outline, size_t outline_count,
                             const float *holes, size_t total_hole_points,
                             const uint32_t *hole_lengths, size_t hole_count,
                             float z0, float depth, float bevel,
                             uint32_t bevel_segments, uint32_t flags,
                             uint32_t *out_id);
/* Set the material's glTF extras JSON object. merge != 0 merges top-level keys
 * into the existing object (keeping unrelated keys); merge == 0 replaces it.
 * An empty object ("{}") with merge == 0 removes the stored extras. json is a
 * NUL-terminated UTF-8 JSON object; arrays, scalars, null and non-finite
 * numbers are rejected. */
BaStatus ba_material_set_extras_json(BaScene scene, uint32_t mat_id,
                                     const char *json, uint32_t merge);
/* Copy the material's glTF extras JSON object into out_buf. Writes the byte
 * length to out_len; returns BA_BUFFER_TOO_SMALL when cap is smaller than the
 * encoded object. Unset extras are "{}". */
BaStatus ba_material_get_extras_json(BaScene scene, uint32_t mat_id,
                                     uint8_t *out_buf, size_t cap,
                                     size_t *out_len);
/* Read the stored strands of a curves object in its own space, laid out as
 * ba_scene_curves takes them: xyz 3 floats per point, radius 1 per point,
 * offsets strands + 1 entries. On entry *count and *strands hold the room in
 * points and strands; on return they hold the numbers stored. NULL skips an
 * array; ask with all three NULL for the numbers. BA_BUFFER_TOO_SMALL also
 * reports them. Strands without a stored radius read 0.01. */
BaStatus ba_curves_read(BaScene scene, uint32_t id, float *xyz, float *radius, uint32_t *offsets, size_t *count, size_t *strands);
/* Write vertex group names as a NUL-separated list into out. out_len receives bytes. */
BaStatus ba_mesh_vertex_group_names(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len);
/* Read one weight per vertex of the named group, 0 where the group has none.
 * out_len receives the vertex count; BA_BUFFER_TOO_SMALL when cap is smaller. */
BaStatus ba_mesh_read_vertex_group(BaScene scene, uint32_t id, const char *name, float *out_weights, size_t cap, size_t *out_len);
/* Read any named attribute of a mesh, point cloud or curves object as floats.
 * out_domain (may be NULL) receives the domain ba_mesh_set_attribute or
 * ba_curves_set_attribute takes, out_components (may be NULL) the floats per
 * element. Ints and bools read as numbers, colors as linear RGBA, UV layers as
 * 2 floats per corner. out_floats receives the required float count;
 * BA_BUFFER_TOO_SMALL when cap_floats is smaller. */
BaStatus ba_mesh_read_attribute(BaScene scene, uint32_t id, const char *name, uint32_t *out_domain, uint32_t *out_components, float *out_values, size_t cap_floats, size_t *out_floats);

const BaHostApi *ba_host_api(void);
typedef int32_t (*BaBloodEntryFn)(const BaHostApi *api, BaScene scene);

#ifdef __cplusplus
}
#endif
#endif
