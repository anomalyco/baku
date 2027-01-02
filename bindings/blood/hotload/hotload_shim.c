/* In-process BaHostApi vtable dispatch shim for hot-loaded Blood shared libraries.
 * Every symbol stays hidden inside the dlopen(RTLD_LOCAL) module and dispatches
 * directly through the thread-local BaHostApi pointer passed to ba_blood_entry. */
#include "baku.h"

#if defined(_WIN32)
#define BA_HIDDEN
#if defined(_MSC_VER)
#define BA_TLS __declspec(thread)
#else
#define BA_TLS _Thread_local
#endif
#else
#define BA_HIDDEN __attribute__((visibility("hidden")))
#define BA_TLS __thread
#endif

static BA_TLS const BaHostApi *BA_TLS_HOST = NULL;

/* The table's slots differ between builds even at one ABI version. `ba` explains this status. */
#define BA_HOTLOAD_OTHER_BUILD 100

BA_HIDDEN int32_t ba_hotload_bind(uint64_t api_addr) {
  const BaHostApi *api = (const BaHostApi *)(uintptr_t)api_addr;
  if (!api) {
    return BA_INVALID_ARGUMENT;
  }
  if (api->abi_version != BA_HOST_ABI_VERSION || api->struct_size != (uint32_t)sizeof(BaHostApi)) {
    return BA_HOTLOAD_OTHER_BUILD;
  }
  BA_TLS_HOST = api;
  return BA_OK;
}

BA_HIDDEN void ba_hotload_unbind(void) {
  BA_TLS_HOST = NULL;
}

#define BA_REQ_API() do { if (!BA_TLS_HOST) return BA_INVALID_HANDLE; } while (0)

BA_HIDDEN const char *ba_last_error(void) {
  return BA_TLS_HOST ? BA_TLS_HOST->last_error() : "BaHostApi not bound";
}

BA_HIDDEN BaStatus ba_scene_new(BaScene *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_new(out);
}
BA_HIDDEN BaStatus ba_scene_open_blend(const char *path, BaScene *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_open_blend(path, out);
}
BA_HIDDEN BaStatus ba_scene_save_blend(BaScene scene, const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->scene_save_blend(scene, path);
}
BA_HIDDEN BaStatus ba_scene_free(BaScene scene) {
  BA_REQ_API(); return BA_TLS_HOST->scene_free(scene);
}
BA_HIDDEN BaStatus ba_scene_add_mesh(BaScene scene, const char *name, const float *xyz, size_t vertex_count,
                                     const uint32_t *indices, size_t triangle_count, uint32_t *mesh_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_add_mesh(scene, name, xyz, vertex_count, indices, triangle_count, mesh_id);
}
BA_HIDDEN BaStatus ba_scene_set_transform(BaScene scene, uint32_t mesh_id, const float *trs) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_transform(scene, mesh_id, trs);
}
BA_HIDDEN BaStatus ba_scene_export_bsg1(BaScene scene, const char *descriptor, const char *arena,
                                        uint32_t width, uint32_t height, uint32_t samples) {
  BA_REQ_API(); return BA_TLS_HOST->scene_export_bsg1(scene, descriptor, arena, width, height, samples);
}
BA_HIDDEN BaStatus ba_geonodes_eval(BaScene scene, uint32_t mesh_id, const float *matrix, uint32_t subdivision_levels) {
  BA_REQ_API(); return BA_TLS_HOST->geonodes_eval(scene, mesh_id, matrix, subdivision_levels);
}
BA_HIDDEN BaStatus ba_anim_eval_frame(BaScene scene, const char *armature, float frame) {
  BA_REQ_API(); return BA_TLS_HOST->anim_eval_frame(scene, armature, frame);
}
BA_HIDDEN BaStatus ba_scene_primitive(BaScene scene, const char *name, uint32_t kind,
                                      float a, float b, float c, uint32_t segments, uint32_t *mesh_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_primitive(scene, name, kind, a, b, c, segments, mesh_id);
}
BA_HIDDEN BaStatus ba_scene_rounded_box(BaScene s, const char *name, float x, float y, float z,
                                        float radius, uint32_t segments, uint32_t *mesh) {
  BA_REQ_API(); return BA_TLS_HOST->scene_rounded_box(s, name, x, y, z, radius, segments, mesh);
}
BA_HIDDEN BaStatus ba_scene_shading(BaScene s, uint32_t mesh, float degrees) {
  BA_REQ_API(); return BA_TLS_HOST->scene_shading(s, mesh, degrees);
}
BA_HIDDEN BaStatus ba_scene_profile(BaScene s, const char *name, const float *profile, size_t np,
                                    const float *path, size_t nt, uint32_t segments, uint32_t closed, uint32_t *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_profile(s, name, profile, np, path, nt, segments, closed, out);
}
BA_HIDDEN BaStatus ba_scene_modify(BaScene s, uint32_t mesh, const char *op, float x, float y, uint32_t n) {
  BA_REQ_API(); return BA_TLS_HOST->scene_modify(s, mesh, op, x, y, n);
}
BA_HIDDEN BaStatus ba_scene_boolean(BaScene s, uint32_t mesh, uint32_t cutter, const char *op) {
  BA_REQ_API(); return BA_TLS_HOST->scene_boolean(s, mesh, cutter, op);
}
BA_HIDDEN BaStatus ba_scene_clearance(BaScene s, uint32_t a, uint32_t b, float *signed_aabb_gap) {
  BA_REQ_API(); return BA_TLS_HOST->scene_clearance(s, a, b, signed_aabb_gap);
}
BA_HIDDEN BaStatus ba_scene_lint(BaScene s) {
  BA_REQ_API(); return BA_TLS_HOST->scene_lint(s);
}
BA_HIDDEN BaStatus ba_scene_blank(const char *image, uint32_t *blank) {
  BA_REQ_API(); return BA_TLS_HOST->scene_blank(image, blank);
}
BA_HIDDEN BaStatus ba_scene_import(BaScene s, const char *path, uint32_t kind, uint32_t *asset) {
  BA_REQ_API(); return BA_TLS_HOST->scene_import(s, path, kind, asset);
}
BA_HIDDEN BaStatus ba_scene_part(BaScene s, uint32_t asset, const char *name, uint32_t *mesh) {
  BA_REQ_API(); return BA_TLS_HOST->scene_part(s, asset, name, mesh);
}
BA_HIDDEN BaStatus ba_scene_asset_pose(BaScene s, uint32_t asset, uint32_t channel,
                                       const char *name, float x, float y, float z) {
  BA_REQ_API(); return BA_TLS_HOST->scene_asset_pose(s, asset, channel, name, x, y, z);
}
BA_HIDDEN BaStatus ba_scene_motion(BaScene s, uint32_t asset, const char *bmot, uint32_t start) {
  BA_REQ_API(); return BA_TLS_HOST->scene_motion(s, asset, bmot, start);
}
BA_HIDDEN BaStatus ba_scene_uv(BaScene scene, uint32_t mesh_id, const float *uv, size_t corners) {
  BA_REQ_API(); return BA_TLS_HOST->scene_uv(scene, mesh_id, uv, corners);
}
BA_HIDDEN BaStatus ba_scene_pose(BaScene scene, uint32_t mesh_id, uint32_t channel,
                                 uint32_t frame, float x, float y, float z) {
  BA_REQ_API(); return BA_TLS_HOST->scene_pose(scene, mesh_id, channel, frame, x, y, z);
}
BA_HIDDEN BaStatus ba_scene_parent(BaScene scene, uint32_t child, uint32_t parent) {
  BA_REQ_API(); return BA_TLS_HOST->scene_parent(scene, child, parent);
}
BA_HIDDEN BaStatus ba_scene_material(BaScene scene, const char *name, const BaMaterial *mat, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_material(scene, name, mat, id);
}
BA_HIDDEN BaStatus ba_scene_assign(BaScene scene, uint32_t mesh_id, uint32_t material) {
  BA_REQ_API(); return BA_TLS_HOST->scene_assign(scene, mesh_id, material);
}
BA_HIDDEN BaStatus ba_scene_texture(BaScene scene, uint32_t material, const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->scene_texture(scene, material, path);
}
BA_HIDDEN BaStatus ba_scene_pbr(BaScene s, const char *name, const BaPbr *pbr, uint32_t *material) {
  BA_REQ_API(); return BA_TLS_HOST->scene_pbr(s, name, pbr, material);
}
BA_HIDDEN BaStatus ba_scene_map(BaScene s, uint32_t material, uint32_t channel, const char *path, float strength) {
  BA_REQ_API(); return BA_TLS_HOST->scene_map(s, material, channel, path, strength);
}
BA_HIDDEN BaStatus ba_scene_uv_scale(BaScene s, uint32_t material, float u, float v) {
  BA_REQ_API(); return BA_TLS_HOST->scene_uv_scale(s, material, u, v);
}
BA_HIDDEN BaStatus ba_shader_node_add(BaScene s, uint32_t mat, const char *type, uint32_t *node) {
  BA_REQ_API(); return BA_TLS_HOST->shader_node_add(s, mat, type, node);
}
BA_HIDDEN BaStatus ba_shader_set_float(BaScene s, uint32_t mat, uint32_t node, const char *key, float value) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_float(s, mat, node, key, value);
}
BA_HIDDEN BaStatus ba_shader_set_int(BaScene s, uint32_t mat, uint32_t node, const char *key, int32_t value) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_int(s, mat, node, key, value);
}
BA_HIDDEN BaStatus ba_shader_set_vec(BaScene s, uint32_t mat, uint32_t node, const char *key, const float xyz[3]) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_vec(s, mat, node, key, xyz);
}
BA_HIDDEN BaStatus ba_shader_set_str(BaScene s, uint32_t mat, uint32_t node, const char *key, const char *value) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_str(s, mat, node, key, value);
}
BA_HIDDEN BaStatus ba_shader_set_bool(BaScene s, uint32_t mat, uint32_t node, const char *key, uint32_t value) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_bool(s, mat, node, key, value);
}
BA_HIDDEN BaStatus ba_shader_set_image(BaScene s, uint32_t mat, uint32_t node, const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_image(s, mat, node, path);
}
BA_HIDDEN BaStatus ba_shader_set_ramp(BaScene s, uint32_t mat, uint32_t node,
                                      const float *pos, const float *rgba, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_ramp(s, mat, node, pos, rgba, count);
}
BA_HIDDEN BaStatus ba_shader_link(BaScene s, uint32_t mat, uint32_t src, const char *output,
                                  uint32_t dst, const char *input) {
  BA_REQ_API(); return BA_TLS_HOST->shader_link(s, mat, src, output, dst, input);
}
BA_HIDDEN BaStatus ba_shader_output(BaScene s, uint32_t mat, const char *slot, uint32_t src, const char *output) {
  BA_REQ_API(); return BA_TLS_HOST->shader_output(s, mat, slot, src, output);
}
BA_HIDDEN BaStatus ba_scene_decal(BaScene s, uint32_t target, const char *path, const BaDecal *decal, uint32_t *mesh) {
  BA_REQ_API(); return BA_TLS_HOST->scene_decal(s, target, path, decal, mesh);
}
BA_HIDDEN BaStatus ba_mesh_set_attribute(BaScene s, uint32_t mesh, const char *name, uint32_t domain,
                                         uint32_t components, const float *data, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_attribute(s, mesh, name, domain, components, data, count);
}
BA_HIDDEN BaStatus ba_mesh_add_shape_key(BaScene s, uint32_t mesh, const char *name,
                                         const float *xyz, size_t count, uint32_t *key) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_add_shape_key(s, mesh, name, xyz, count, key);
}
BA_HIDDEN BaStatus ba_mesh_set_shape_key(BaScene s, uint32_t mesh, uint32_t key, float weight) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_shape_key(s, mesh, key, weight);
}
BA_HIDDEN BaStatus ba_mesh_key_shape_key(BaScene s, uint32_t mesh, uint32_t key, uint32_t frame, float weight) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_key_shape_key(s, mesh, key, frame, weight);
}
BA_HIDDEN BaStatus ba_object_set_visibility(BaScene s, uint32_t mesh, uint32_t rays, uint32_t holdout,
                                            uint32_t shadow_catcher) {
  BA_REQ_API(); return BA_TLS_HOST->object_set_visibility(s, mesh, rays, holdout, shadow_catcher);
}
BA_HIDDEN BaStatus ba_scene_curves(BaScene s, const char *name, uint32_t mat, const float *xyz,
                                   const float *radius, size_t count, const uint32_t *offsets,
                                   size_t strands, uint32_t *mesh) {
  BA_REQ_API(); return BA_TLS_HOST->scene_curves(s, name, mat, xyz, radius, count, offsets, strands, mesh);
}
BA_HIDDEN BaStatus ba_scene_cloth(BaScene s, uint32_t mesh, const BaCloth *cloth, const float *pins,
                                  size_t count, const uint32_t *colliders, size_t collider_count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_cloth(s, mesh, cloth, pins, count, colliders, collider_count);
}
BA_HIDDEN BaStatus ba_scene_soft_body(BaScene s, uint32_t mesh, const BaCloth *cloth, const BaSoftBody *solid,
                                      const float *pins, size_t count,
                                      const uint32_t *colliders, size_t collider_count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_soft_body(s, mesh, cloth, solid, pins, count, colliders, collider_count);
}
BA_HIDDEN BaStatus ba_scene_hair(BaScene s, uint32_t mesh, const BaHair *hair, const float *spheres, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_hair(s, mesh, hair, spheres, count);
}
BA_HIDDEN BaStatus ba_scene_rigid(BaScene s, const BaRigid *rigid, const BaBody *bodies, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_rigid(s, rigid, bodies, count);
}
BA_HIDDEN BaStatus ba_scene_hdri(BaScene s, const char *path, float strength, float rotation) {
  BA_REQ_API(); return BA_TLS_HOST->scene_hdri(s, path, strength, rotation);
}
BA_HIDDEN BaStatus ba_scene_sky(BaScene scene, float r, float g, float b) {
  BA_REQ_API(); return BA_TLS_HOST->scene_sky(scene, r, g, b);
}
BA_HIDDEN BaStatus ba_scene_atmosphere(BaScene scene, float elevation, float rotation, float aerosol, float strength) {
  BA_REQ_API(); return BA_TLS_HOST->scene_atmosphere(scene, elevation, rotation, aerosol, strength);
}
BA_HIDDEN BaStatus ba_scene_shot(BaScene scene, uint32_t frame, const char *name, const BaCamera *camera) {
  BA_REQ_API(); return BA_TLS_HOST->scene_shot(scene, frame, name, camera);
}
BA_HIDDEN BaStatus ba_scene_beat(BaScene scene, uint32_t frame, const char *name) {
  BA_REQ_API(); return BA_TLS_HOST->scene_beat(scene, frame, name);
}
BA_HIDDEN BaStatus ba_scene_light(BaScene scene, const BaLight *light) {
  BA_REQ_API(); return BA_TLS_HOST->scene_light(scene, light);
}
BA_HIDDEN BaStatus ba_scene_jet(BaScene scene, const char *preset, uint32_t material, const BaJet *jet) {
  BA_REQ_API(); return BA_TLS_HOST->scene_jet(scene, preset, material, jet);
}
BA_HIDDEN BaStatus ba_scene_rain(BaScene scene, uint32_t material, const BaRain *rain) {
  BA_REQ_API(); return BA_TLS_HOST->scene_rain(scene, material, rain);
}
BA_HIDDEN BaStatus ba_scene_fluid(BaScene s, const char *preset, uint32_t material,
                                  const BaJet *jet, const BaLiquidLook *look, const BaCollider *obstacles,
                                  size_t count, uint32_t particles_per_cell, float jitter) {
  BA_REQ_API(); return BA_TLS_HOST->scene_fluid(s, preset, material, jet, look, obstacles, count, particles_per_cell, jitter);
}
BA_HIDDEN BaStatus ba_scene_weather(BaScene s, const char *preset, uint32_t material,
                                    const BaRain *rain, const BaLiquidLook *look, const BaWeather *weather,
                                    const char *puddle_preset, const char *surface_preset) {
  BA_REQ_API(); return BA_TLS_HOST->scene_weather(s, preset, material, rain, look, weather, puddle_preset, surface_preset);
}
BA_HIDDEN BaStatus ba_scene_smoke(BaScene s, const BaSmoke *smoke, uint32_t *source) {
  BA_REQ_API(); return BA_TLS_HOST->scene_smoke(s, smoke, source);
}
BA_HIDDEN BaStatus ba_scene_vdb(BaScene s, uint32_t source, uint32_t frame, const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->scene_vdb(s, source, frame, path);
}
BA_HIDDEN BaStatus ba_scene_sequence(BaScene scene, uint32_t material, const char *directory) {
  BA_REQ_API(); return BA_TLS_HOST->scene_sequence(scene, material, directory);
}
BA_HIDDEN BaStatus ba_scene_frame(BaScene scene, uint32_t frame) {
  BA_REQ_API(); return BA_TLS_HOST->scene_frame(scene, frame);
}
BA_HIDDEN BaStatus ba_scene_render(BaScene scene, const BaFilm *film, const char *device,
                                   const uint32_t *frames, size_t count, const char *png) {
  BA_REQ_API(); return BA_TLS_HOST->scene_render(scene, film, device, frames, count, png);
}
BA_HIDDEN BaStatus ba_scene_bake(BaScene s, const BaFilm *film, const char *device, uint32_t frame,
                                 uint32_t mesh, const char *type, uint32_t margin, const char *filter,
                                 const char *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_bake(s, film, device, frame, mesh, type, margin, filter, out);
}
BA_HIDDEN BaStatus ba_scene_render_aovs(BaScene s, const BaFilm *film, const char *device, uint32_t frame,
                                        const char *passes, const char *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_render_aovs(s, film, device, frame, passes, out);
}
BA_HIDDEN BaStatus ba_fluid_create(const BaWakeConfig *config, BaFluid *out) {
  BA_REQ_API(); return BA_TLS_HOST->fluid_create(config, out);
}
BA_HIDDEN BaStatus ba_fluid_step_ns(BaFluid sim, uint64_t t_ns) {
  BA_REQ_API(); return BA_TLS_HOST->fluid_step_ns(sim, t_ns);
}
BA_HIDDEN BaStatus ba_fluid_read_mask(BaFluid sim, uint32_t pass_kind, float *out_buf,
                                      size_t capacity, size_t *required) {
  BA_REQ_API(); return BA_TLS_HOST->fluid_read_mask(sim, pass_kind, out_buf, capacity, required);
}
BA_HIDDEN BaStatus ba_fluid_free(BaFluid sim) {
  BA_REQ_API(); return BA_TLS_HOST->fluid_free(sim);
}
BA_HIDDEN BaStatus ba_render_bsg1(const char *worker, const char *descriptor, const char *arena,
                                  const char *out_exr, const char *device, const char *aovs) {
  BA_REQ_API(); return BA_TLS_HOST->render_bsg1(worker, descriptor, arena, out_exr, device, aovs);
}
BA_HIDDEN BaStatus ba_render_bsg1_with_options(const char *worker, const char *descriptor, const char *arena,
                                               const char *out_exr, const char *device, const char *aovs,
                                               const BaRenderOptions *options) {
  BA_REQ_API(); return BA_TLS_HOST->render_bsg1_with_options(worker, descriptor, arena, out_exr, device, aovs, options);
}
BA_HIDDEN BaStatus ba_image_from_rgba8(BaScene scene, const char *name, uint32_t width, uint32_t height,
                                       const uint8_t *rgba, const char *space, const char *alpha, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->image_from_rgba8(scene, name, width, height, rgba, space, alpha, id);
}
BA_HIDDEN BaStatus ba_image_from_rgba32f(BaScene scene, const char *name, uint32_t width, uint32_t height,
                                         const float *rgba, const char *space, const char *alpha, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->image_from_rgba32f(scene, name, width, height, rgba, space, alpha, id);
}
BA_HIDDEN BaStatus ba_image_load(BaScene scene, const char *path, const char *space, const char *alpha, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->image_load(scene, path, space, alpha, id);
}
BA_HIDDEN BaStatus ba_image_save_png(BaScene scene, uint32_t image, const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->image_save_png(scene, image, path);
}
BA_HIDDEN BaStatus ba_image_udim(BaScene scene, const char *name, const uint32_t (*tiles)[2], size_t count,
                                 const char *space, const char *alpha, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->image_udim(scene, name, tiles, count, space, alpha, id);
}
BA_HIDDEN BaStatus ba_shader_set_image_id(BaScene scene, uint32_t mat, uint32_t node, uint32_t image) {
  BA_REQ_API(); return BA_TLS_HOST->shader_set_image_id(scene, mat, node, image);
}
BA_HIDDEN BaStatus ba_scene_map_image(BaScene scene, uint32_t mat, uint32_t channel, uint32_t image, float strength) {
  BA_REQ_API(); return BA_TLS_HOST->scene_map_image(scene, mat, channel, image, strength);
}
BA_HIDDEN BaStatus ba_mesh_set_uv_named(BaScene scene, uint32_t mesh, const char *name, const float *uv, size_t corners) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_uv_named(scene, mesh, name, uv, corners);
}
BA_HIDDEN BaStatus ba_mesh_uv_unwrap(BaScene scene, uint32_t mesh, const char *name, const char *method, float margin) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_uv_unwrap(scene, mesh, name, method, margin);
}
BA_HIDDEN BaStatus ba_texture_extract(BaScene scene, uint32_t image, const double quad[8],
                                      uint32_t width, uint32_t height, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->texture_extract(scene, image, quad, width, height, id);
}
BA_HIDDEN BaStatus ba_texture_delight(BaScene scene, uint32_t image, float strength, float specular_suppress, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->texture_delight(scene, image, strength, specular_suppress, id);
}
BA_HIDDEN BaStatus ba_texture_project(BaScene scene, uint32_t mesh, const char *uv_name, const BaPhoto *views,
                                      size_t count, uint32_t size, uint32_t gutter, uint32_t *id, double *coverage_pct) {
  BA_REQ_API(); return BA_TLS_HOST->texture_project(scene, mesh, uv_name, views, count, size, gutter, id, coverage_pct);
}
BA_HIDDEN BaStatus ba_scene_find_mesh(BaScene scene, const char *name, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_find_mesh(scene, name, id);
}
BA_HIDDEN BaStatus ba_scene_views(BaScene scene, const BaFilm *film, const char *device, uint32_t frame,
                                  const char *preset, const uint32_t *ids, size_t count,
                                  uint32_t rulers, uint32_t steps, const char *png) {
  BA_REQ_API(); return BA_TLS_HOST->scene_views(scene, film, device, frame, preset, ids, count, rulers, steps, png);
}
BA_HIDDEN BaStatus ba_camera_fit(BaScene scene, const uint32_t *ids, size_t count, uint32_t width, uint32_t height,
                                 float azimuth, float elevation, float fill, float lens_mm, BaCamera *out) {
  BA_REQ_API(); return BA_TLS_HOST->camera_fit(scene, ids, count, width, height, azimuth, elevation, fill, lens_mm, out);
}
BA_HIDDEN BaStatus ba_camera_project(const BaCamera *camera, uint32_t width, uint32_t height,
                                     const float input[3], uint32_t inverse, float out[3]) {
  BA_REQ_API(); return BA_TLS_HOST->camera_project(camera, width, height, input, inverse, out);
}
BA_HIDDEN BaStatus ba_spatial_clearance_exact(BaScene scene, uint32_t a, uint32_t b, BaClearance *out) {
  BA_REQ_API(); return BA_TLS_HOST->spatial_clearance_exact(scene, a, b, out);
}
BA_HIDDEN BaStatus ba_spatial_overlaps(BaScene scene, const uint32_t *ids, size_t count,
                                       BaOverlap *out, size_t capacity, size_t *required) {
  BA_REQ_API(); return BA_TLS_HOST->spatial_overlaps(scene, ids, count, out, capacity, required);
}
BA_HIDDEN BaStatus ba_spatial_section(BaScene scene, uint32_t mesh, const double origin[3], const double normal[3],
                                      BaSegment *out, size_t capacity, size_t *required) {
  BA_REQ_API(); return BA_TLS_HOST->spatial_section(scene, mesh, origin, normal, out, capacity, required);
}
BA_HIDDEN BaStatus ba_image_stats(const char *path, BaImageStats *out) {
  BA_REQ_API(); return BA_TLS_HOST->image_stats(path, out);
}
BA_HIDDEN BaStatus ba_image_diff(const char *before, const char *after, const char *heatmap_png, BaDiff *out) {
  BA_REQ_API(); return BA_TLS_HOST->image_diff(before, after, heatmap_png, out);
}
BA_HIDDEN BaStatus ba_visual_diff(const char *before, const char *after, const char *sheet_png, BaDiff *out) {
  BA_REQ_API(); return BA_TLS_HOST->visual_diff(before, after, sheet_png, out);
}
BA_HIDDEN BaStatus ba_visual_diff_scenes(BaScene before, uint32_t frame_a, BaScene after, uint32_t frame_b,
                                         const BaFilm *film, const char *device, const char *sheet_png, BaDiff *out) {
  BA_REQ_API(); return BA_TLS_HOST->visual_diff_scenes(before, frame_a, after, frame_b, film, device, sheet_png, out);
}
BA_HIDDEN BaStatus ba_scene_find_material(BaScene scene, const char *name, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_find_material(scene, name, id);
}
BA_HIDDEN BaStatus ba_scene_set_pbr(BaScene scene, uint32_t material, const BaPbr *pbr) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_pbr(scene, material, pbr);
}
BA_HIDDEN BaStatus ba_scene_clear_lights(BaScene scene) {
  BA_REQ_API(); return BA_TLS_HOST->scene_clear_lights(scene);
}
BA_HIDDEN BaStatus ba_scene_set_light(BaScene scene, uint32_t index, const BaLight *light) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_light(scene, index, light);
}
BA_HIDDEN BaStatus ba_scene_light_count(BaScene scene, uint32_t *count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_light_count(scene, count);
}
BA_HIDDEN BaStatus ba_scene_remove_mesh(BaScene scene, uint32_t mesh) {
  BA_REQ_API(); return BA_TLS_HOST->scene_remove_mesh(scene, mesh);
}
BA_HIDDEN BaStatus ba_scene_liquid(BaScene s, const char *preset, uint32_t material,
                                   const BaLiquidDomain *domain, const BaLiquidLook *look,
                                   const BaEmitter *emitters, size_t emitter_count,
                                   const BaObstacle *obstacles, size_t obstacle_count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_liquid(s, preset, material, domain, look, emitters, emitter_count, obstacles, obstacle_count);
}BA_HIDDEN BaStatus ba_ext_discover(const char *search_dirs_opt, uint32_t *out_count) {
  BA_REQ_API(); return BA_TLS_HOST->ext_discover(search_dirs_opt, out_count);
}
BA_HIDDEN BaStatus ba_ext_load(const char *manifest_or_lib_path, uint8_t *out_id_buf, size_t out_id_cap, size_t *out_id_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_load(manifest_or_lib_path, out_id_buf, out_id_cap, out_id_len);
}
BA_HIDDEN BaStatus ba_ext_call(BaScene scene, const char *op_name, const uint8_t *req_ptr, size_t req_len,
                               uint8_t *out_ptr, size_t out_cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_call(scene, op_name, req_ptr, req_len, out_ptr, out_cap, out_len);
}
BA_HIDDEN BaStatus ba_ext_state_get(BaScene scene, const char *entity_name, const char *slot_id,
                                    uint8_t *out_ptr, size_t out_cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_state_get(scene, entity_name, slot_id, out_ptr, out_cap, out_len);
}
BA_HIDDEN BaStatus ba_ext_state_set(BaScene scene, const char *entity_name, const char *slot_id,
                                    const uint8_t *bytes_ptr, size_t bytes_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_state_set(scene, entity_name, slot_id, bytes_ptr, bytes_len);
}
BA_HIDDEN BaStatus ba_ext_eval(const char *eval_id, const uint8_t *slot_ptr, size_t slot_len, float frame,
                               const uint8_t *inputs_ptr, size_t inputs_len,
                               uint8_t *out_ptr, size_t out_cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_eval(eval_id, slot_ptr, slot_len, frame, inputs_ptr, inputs_len, out_ptr, out_cap, out_len);
}
BA_HIDDEN BaStatus ba_ext_panel(const char *panel_id, const uint8_t *slot_ptr, size_t slot_len,
                                uint8_t *out_ptr, size_t out_cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_panel(panel_id, slot_ptr, slot_len, out_ptr, out_cap, out_len);
}
BA_HIDDEN BaStatus ba_ext_overlay(const char *overlay_id, const uint8_t *slot_ptr, size_t slot_len, float frame,
                                  uint8_t *out_ptr, size_t out_cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_overlay(overlay_id, slot_ptr, slot_len, frame, out_ptr, out_cap, out_len);
}
BA_HIDDEN BaStatus ba_armature_set_bone_pose(BaScene scene, uint32_t object_id, const char *bone_name, uint32_t frame,
                                             const float quat_xyzw[4], const float loc_xyz_opt[3]) {
  BA_REQ_API(); return BA_TLS_HOST->armature_set_bone_pose(scene, object_id, bone_name, frame, quat_xyzw, loc_xyz_opt);
}
BA_HIDDEN BaStatus ba_anim_solve_fullbody_ik(BaScene scene, uint32_t object_id, uint32_t frame, const char *end_bone,
                                             uint32_t chain_len, const float target_xyz[3],
                                             const float pole_xyz_opt[3], uint32_t iterations) {
  BA_REQ_API(); return BA_TLS_HOST->anim_solve_fullbody_ik(scene, object_id, frame, end_bone, chain_len, target_xyz, pole_xyz_opt, iterations);
}
BA_HIDDEN BaStatus ba_scene_render_sequence(BaScene scene, const BaFilm *film, const char *device,
                                            const char *out_dir, const char *pattern,
                                            const uint32_t *sparse_frames, size_t sparse_count,
                                            const BaSequenceOptions *options,
                                            BaProgressFn progress_cb, void *progress_user_data) {
  BA_REQ_API(); return BA_TLS_HOST->scene_render_sequence(scene, film, device, out_dir, pattern, sparse_frames, sparse_count, options, progress_cb, progress_user_data);
}
BA_HIDDEN BaStatus ba_edit_encode_video(const char *const *frame_paths, size_t frame_count,
                                        const BaAudioTrack *audio_tracks, size_t audio_count,
                                        const BaVideoOptions *options, const char *out_path) {
  BA_REQ_API(); return BA_TLS_HOST->edit_encode_video(frame_paths, frame_count, audio_tracks, audio_count, options, out_path);
}
BA_HIDDEN BaStatus ba_edit_encode_sequence(const char *frames_dir, const char *pattern,
                                           uint32_t start_frame, uint32_t end_frame, uint32_t step,
                                           const BaAudioTrack *audio_tracks, size_t audio_count,
                                           const BaVideoOptions *options, const char *out_path) {
  BA_REQ_API(); return BA_TLS_HOST->edit_encode_sequence(frames_dir, pattern, start_frame, end_frame, step, audio_tracks, audio_count, options, out_path);
}
BA_HIDDEN BaStatus ba_scene_render_video(BaScene scene, const BaFilm *film, const char *device,
                                         const char *keep_frames_dir, const BaSequenceOptions *seq_options,
                                         const BaAudioTrack *audio_tracks, size_t audio_count,
                                         const BaVideoOptions *video_options, const char *out_path,
                                         BaProgressFn progress_cb, void *progress_user_data) {
  BA_REQ_API(); return BA_TLS_HOST->scene_render_video(scene, film, device, keep_frames_dir, seq_options, audio_tracks, audio_count, video_options, out_path, progress_cb, progress_user_data);
}
BA_HIDDEN BaStatus ba_scene_render_beats(BaScene scene, const BaFilm *film, const char *device,
                                         const char *out_dir, const BaBeatMark *beats, size_t beat_count,
                                         const BaBeatsOptions *options,
                                         BaProgressFn progress_cb, void *progress_user_data) {
  BA_REQ_API(); return BA_TLS_HOST->scene_render_beats(scene, film, device, out_dir, beats, beat_count, options, progress_cb, progress_user_data);
}
BA_HIDDEN BaStatus ba_scene_update_mesh(BaScene scene, uint32_t mesh_id, const float *xyz, size_t xyz_len,
                                        const float *normals, size_t normals_len, const uint32_t *indices,
                                        size_t indices_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_update_mesh(scene, mesh_id, xyz, xyz_len, normals, normals_len, indices, indices_len);
}
BA_HIDDEN BaStatus ba_mesh_bevel(BaScene scene, uint32_t id, float width, uint32_t segments, float profile,
                                 uint32_t affect_verts) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_bevel(scene, id, width, segments, profile, affect_verts);
}
BA_HIDDEN BaStatus ba_mesh_subdivide(BaScene scene, uint32_t id, uint32_t cuts, float smoothness) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_subdivide(scene, id, cuts, smoothness);
}
BA_HIDDEN BaStatus ba_mesh_extrude(BaScene scene, uint32_t id, float ox, float oy, float oz, float scale) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_extrude(scene, id, ox, oy, oz, scale);
}
BA_HIDDEN BaStatus ba_mesh_solidify(BaScene scene, uint32_t id, float thickness, float offset) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_solidify(scene, id, thickness, offset);
}
BA_HIDDEN BaStatus ba_mesh_smooth_verts(BaScene scene, uint32_t id, float factor, uint32_t iterations) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_smooth_verts(scene, id, factor, iterations);
}
BA_HIDDEN BaStatus ba_mesh_recalc_normals(BaScene scene, uint32_t id, uint32_t inside) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_recalc_normals(scene, id, inside);
}
BA_HIDDEN BaStatus ba_mesh_merge_by_distance(BaScene scene, uint32_t id, float distance) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_merge_by_distance(scene, id, distance);
}
BA_HIDDEN BaStatus ba_mesh_remesh(BaScene scene, uint32_t id, float voxel_size) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_remesh(scene, id, voxel_size);
}
BA_HIDDEN BaStatus ba_mesh_decimate(BaScene scene, uint32_t id, float ratio) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_decimate(scene, id, ratio);
}
BA_HIDDEN BaStatus ba_mesh_shrinkwrap(BaScene scene, uint32_t id, uint32_t target_id, float offset) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_shrinkwrap(scene, id, target_id, offset);
}
BA_HIDDEN BaStatus ba_mesh_array(BaScene scene, uint32_t id, uint32_t count, float ox, float oy, float oz) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_array(scene, id, count, ox, oy, oz);
}
BA_HIDDEN BaStatus ba_mesh_mirror_axes(BaScene scene, uint32_t id, uint32_t axis_mask) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_mirror_axes(scene, id, axis_mask);
}
BA_HIDDEN BaStatus ba_mesh_add_modifier(BaScene scene, uint32_t id, const char *name,
                                        const BaModifierSpec *spec) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_add_modifier(scene, id, name, spec);
}
BA_HIDDEN BaStatus ba_mesh_clear_modifiers(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_clear_modifiers(scene, id);
}
BA_HIDDEN BaStatus ba_mesh_set_vertex_group(BaScene scene, uint32_t id, const char *name,
                                            const float *weights, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_vertex_group(scene, id, name, weights, count);
}
BA_HIDDEN BaStatus ba_mesh_set_creases(BaScene scene, uint32_t id, const float *values, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_creases(scene, id, values, count);
}
BA_HIDDEN BaStatus ba_mesh_set_sharp_edges(BaScene scene, uint32_t id, const uint32_t *edges,
                                           size_t pair_count) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_sharp_edges(scene, id, edges, pair_count);
}
BA_HIDDEN BaStatus ba_scene_add_light(BaScene scene, const BaLight *light, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_add_light(scene, light, out_id);
}
BA_HIDDEN BaStatus ba_light_key_energy(BaScene scene, uint32_t id, uint32_t frame, float watts) {
  BA_REQ_API(); return BA_TLS_HOST->light_key_energy(scene, id, frame, watts);
}
BA_HIDDEN BaStatus ba_light_key_color(BaScene scene, uint32_t id, uint32_t frame, float r, float g, float b) {
  BA_REQ_API(); return BA_TLS_HOST->light_key_color(scene, id, frame, r, g, b);
}
BA_HIDDEN BaStatus ba_light_key_temperature(BaScene scene, uint32_t id, uint32_t frame, float kelvin) {
  BA_REQ_API(); return BA_TLS_HOST->light_key_temperature(scene, id, frame, kelvin);
}
BA_HIDDEN BaStatus ba_light_set_spread(BaScene scene, uint32_t id, float radians) {
  BA_REQ_API(); return BA_TLS_HOST->light_set_spread(scene, id, radians);
}
BA_HIDDEN BaStatus ba_light_set_visibility(BaScene scene, uint32_t id, uint32_t mask) {
  BA_REQ_API(); return BA_TLS_HOST->light_set_visibility(scene, id, mask);
}
BA_HIDDEN BaStatus ba_scene_world_fog(BaScene scene, const BaWorldFog *cfg) {
  BA_REQ_API(); return BA_TLS_HOST->scene_world_fog(scene, cfg);
}
BA_HIDDEN BaStatus ba_scene_world_sky(BaScene scene, const BaWorldSky *cfg) {
  BA_REQ_API(); return BA_TLS_HOST->scene_world_sky(scene, cfg);
}
BA_HIDDEN BaStatus ba_scene_world_hdri_ex(BaScene scene, const char *path, float strength, float rotation,
                                          const float *tint_rgb) {
  BA_REQ_API(); return BA_TLS_HOST->scene_world_hdri_ex(scene, path, strength, rotation, tint_rgb);
}
BA_HIDDEN BaStatus ba_scene_camera_set_ex(BaScene scene, const BaCameraEx *cfg) {
  BA_REQ_API(); return BA_TLS_HOST->scene_camera_set_ex(scene, cfg);
}
BA_HIDDEN BaStatus ba_camera_key_loc(BaScene scene, uint32_t frame, float x, float y, float z) {
  BA_REQ_API(); return BA_TLS_HOST->camera_key_loc(scene, frame, x, y, z);
}
BA_HIDDEN BaStatus ba_camera_key_target(BaScene scene, uint32_t frame, float x, float y, float z) {
  BA_REQ_API(); return BA_TLS_HOST->camera_key_target(scene, frame, x, y, z);
}
BA_HIDDEN BaStatus ba_camera_key_lens(BaScene scene, uint32_t frame, float lens_mm) {
  BA_REQ_API(); return BA_TLS_HOST->camera_key_lens(scene, frame, lens_mm);
}
BA_HIDDEN BaStatus ba_camera_key_dof(BaScene scene, uint32_t frame, float focus_m, float fstop) {
  BA_REQ_API(); return BA_TLS_HOST->camera_key_dof(scene, frame, focus_m, fstop);
}
BA_HIDDEN BaStatus ba_camera_set_shutter(BaScene scene, float shutter) {
  BA_REQ_API(); return BA_TLS_HOST->camera_set_shutter(scene, shutter);
}
BA_HIDDEN BaStatus ba_anim_set_interpolation(BaScene scene, uint32_t id, uint32_t channel, uint32_t mode) {
  BA_REQ_API(); return BA_TLS_HOST->anim_set_interpolation(scene, id, channel, mode);
}
BA_HIDDEN BaStatus ba_object_add_constraint(BaScene scene, uint32_t id, uint32_t kind, uint32_t target_id,
                                            float influence, uint32_t track_axis, uint32_t up_axis) {
  BA_REQ_API(); return BA_TLS_HOST->object_add_constraint(scene, id, kind, target_id, influence, track_axis, up_axis);
}
BA_HIDDEN BaStatus ba_object_clear_constraints(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->object_clear_constraints(scene, id);
}
BA_HIDDEN BaStatus ba_scene_add_force_field(BaScene scene, const BaForceField *cfg) {
  BA_REQ_API(); return BA_TLS_HOST->scene_add_force_field(scene, cfg);
}
BA_HIDDEN BaStatus ba_scene_clear_force_fields(BaScene scene) {
  BA_REQ_API(); return BA_TLS_HOST->scene_clear_force_fields(scene);
}
BA_HIDDEN BaStatus ba_scene_cloth_vgroup(BaScene scene, uint32_t id, const BaCloth *cfg,
                                         const char *pin_group, const uint32_t *colliders, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_cloth_vgroup(scene, id, cfg, pin_group, colliders, count);
}
BA_HIDDEN BaStatus ba_scene_cloth_ex(BaScene scene, uint32_t id, const BaCloth *cfg, const float *pins,
                                     size_t pin_count, const BaColliderConfig *colliders,
                                     size_t collider_count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_cloth_ex(scene, id, cfg, pins, pin_count, colliders, collider_count);
}
BA_HIDDEN BaStatus ba_scene_soft_body_vgroup(BaScene scene, uint32_t id, const BaCloth *cfg,
                                             const BaSoftBody *solid, const char *pin_group,
                                             const uint32_t *colliders, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_soft_body_vgroup(scene, id, cfg, solid, pin_group, colliders, count);
}
BA_HIDDEN BaStatus ba_scene_hair_ex(BaScene scene, uint32_t id, const BaHair *cfg, const float *spheres,
                                    size_t sphere_count, const uint32_t *collider_meshes, size_t mesh_count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_hair_ex(scene, id, cfg, spheres, sphere_count, collider_meshes, mesh_count);
}
BA_HIDDEN BaStatus ba_scene_smoke_ex(BaScene scene, const BaSmokeEx *cfg, const BaGasEmitter *emitters,
                                     size_t emitter_count, const uint32_t *colliders, size_t collider_count,
                                     uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_smoke_ex(scene, cfg, emitters, emitter_count, colliders, collider_count, out_id);
}
BA_HIDDEN BaStatus ba_scene_set_color_config(BaScene scene, const BaColorConfig *cfg) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_color_config(scene, cfg);
}
BA_HIDDEN BaStatus ba_scene_set_glare(BaScene scene, const BaGlareConfig *cfg) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_glare(scene, cfg);
}
BA_HIDDEN BaStatus ba_image_apply_glare(const char *in_path, const BaGlareConfig *cfg, const char *out_path) {
  BA_REQ_API(); return BA_TLS_HOST->image_apply_glare(in_path, cfg, out_path);
}
BA_HIDDEN BaStatus ba_scene_render_exr(BaScene scene, const BaFilm *film, const char *device, uint32_t frame,
                                       const char *passes, uint32_t denoise, uint32_t transparent_film,
                                       const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->scene_render_exr(scene, film, device, frame, passes, denoise, transparent_film, path);
}
BA_HIDDEN BaStatus ba_scene_bake_selected(BaScene scene, uint32_t frame, const BaBakeConfig *cfg,
                                          const char *out_path) {
  BA_REQ_API(); return BA_TLS_HOST->scene_bake_selected(scene, frame, cfg, out_path);
}
BA_HIDDEN BaStatus ba_scene_import_asset(BaScene scene, const char *path, uint32_t *out_asset_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_import_asset(scene, path, out_asset_id);
}
BA_HIDDEN BaStatus ba_scene_export_asset(BaScene scene, uint32_t frame, const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->scene_export_asset(scene, frame, path);
}
BA_HIDDEN BaStatus ba_scene_open_native(const char *path, BaScene *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_open_native(path, out);
}
BA_HIDDEN BaStatus ba_scene_info(BaScene scene, BaSceneInfo *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_info(scene, out);
}
BA_HIDDEN BaStatus ba_scene_get_frame(BaScene scene, int32_t *out_frame) {
  BA_REQ_API(); return BA_TLS_HOST->scene_get_frame(scene, out_frame);
}
BA_HIDDEN BaStatus ba_scene_set_frame_range(BaScene scene, int32_t start, int32_t end) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_frame_range(scene, start, end);
}
BA_HIDDEN BaStatus ba_scene_set_fps(BaScene scene, uint32_t fps, float fps_base) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_fps(scene, fps, fps_base);
}
BA_HIDDEN BaStatus ba_scene_find_object(BaScene scene, const char *name, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_find_object(scene, name, out_id);
}
BA_HIDDEN BaStatus ba_scene_objects(BaScene scene, const char *pattern, uint32_t *out_ids,
                              size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_objects(scene, pattern, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_scene_selected(BaScene scene, uint32_t *out_ids, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_selected(scene, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_scene_set_selected(BaScene scene, const uint32_t *ids, size_t count,
                              uint32_t active_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_selected(scene, ids, count, active_id);
}
BA_HIDDEN BaStatus ba_scene_find_collection(BaScene scene, const char *name, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_find_collection(scene, name, out_id);
}
BA_HIDDEN BaStatus ba_scene_collections(BaScene scene, uint32_t *out_ids, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_collections(scene, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_collection_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->collection_name(scene, id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_collection_objects(BaScene scene, uint32_t id, uint32_t recursive,
                              uint32_t *out_ids, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->collection_objects(scene, id, recursive, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_scene_materials(BaScene scene, uint32_t *out_ids, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_materials(scene, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_scene_lights(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_lights(scene, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_scene_cameras(BaScene scene, uint32_t *out_ids, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_cameras(scene, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_scene_link_asset(BaScene scene, const char *blend_path, const char *name,
                              uint32_t make_override, uint32_t *out_ids, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_link_asset(scene, blend_path, name, make_override, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_object_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->object_name(scene, id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_object_kind(BaScene scene, uint32_t id, uint32_t *out_kind) {
  BA_REQ_API(); return BA_TLS_HOST->object_kind(scene, id, out_kind);
}
BA_HIDDEN BaStatus ba_object_bounds(BaScene scene, uint32_t id, uint32_t evaluated, BaBounds *out) {
  BA_REQ_API(); return BA_TLS_HOST->object_bounds(scene, id, evaluated, out);
}
BA_HIDDEN BaStatus ba_object_get_pos(BaScene scene, uint32_t id, float out_xyz[3]) {
  BA_REQ_API(); return BA_TLS_HOST->object_get_pos(scene, id, out_xyz);
}
BA_HIDDEN BaStatus ba_object_get_rot(BaScene scene, uint32_t id, float out_xyz[3]) {
  BA_REQ_API(); return BA_TLS_HOST->object_get_rot(scene, id, out_xyz);
}
BA_HIDDEN BaStatus ba_object_get_scale(BaScene scene, uint32_t id, float out_xyz[3]) {
  BA_REQ_API(); return BA_TLS_HOST->object_get_scale(scene, id, out_xyz);
}
BA_HIDDEN BaStatus ba_object_move_by(BaScene scene, uint32_t id, float dx, float dy, float dz) {
  BA_REQ_API(); return BA_TLS_HOST->object_move_by(scene, id, dx, dy, dz);
}
BA_HIDDEN BaStatus ba_object_rotate_by(BaScene scene, uint32_t id, float drx, float dry,
                              float drz) {
  BA_REQ_API(); return BA_TLS_HOST->object_rotate_by(scene, id, drx, dry, drz);
}
BA_HIDDEN BaStatus ba_object_get_parent(BaScene scene, uint32_t id, uint32_t *out_has_parent,
                              uint32_t *out_parent_id) {
  BA_REQ_API(); return BA_TLS_HOST->object_get_parent(scene, id, out_has_parent, out_parent_id);
}
BA_HIDDEN BaStatus ba_object_unparent(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->object_unparent(scene, id);
}
BA_HIDDEN BaStatus ba_object_children(BaScene scene, uint32_t id, uint32_t *out_ids, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->object_children(scene, id, out_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_object_duplicate(BaScene scene, uint32_t id, const char *new_name,
                              uint32_t linked_data, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->object_duplicate(scene, id, new_name, linked_data, out_id);
}
BA_HIDDEN BaStatus ba_object_delete(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->object_delete(scene, id);
}
BA_HIDDEN BaStatus ba_object_set_hidden(BaScene scene, uint32_t id, uint32_t hidden) {
  BA_REQ_API(); return BA_TLS_HOST->object_set_hidden(scene, id, hidden);
}
BA_HIDDEN BaStatus ba_object_is_hidden(BaScene scene, uint32_t id, uint32_t *out_hidden) {
  BA_REQ_API(); return BA_TLS_HOST->object_is_hidden(scene, id, out_hidden);
}
BA_HIDDEN BaStatus ba_object_place_on(BaScene scene, uint32_t id, uint32_t target_id, float gap) {
  BA_REQ_API(); return BA_TLS_HOST->object_place_on(scene, id, target_id, gap);
}
BA_HIDDEN BaStatus ba_object_align_to(BaScene scene, uint32_t id, uint32_t target_id,
                              uint32_t axis_mask, uint32_t mode) {
  BA_REQ_API(); return BA_TLS_HOST->object_align_to(scene, id, target_id, axis_mask, mode);
}
BA_HIDDEN BaStatus ba_object_material_slots(BaScene scene, uint32_t id, uint32_t *out_mat_ids,
                              size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->object_material_slots(scene, id, out_mat_ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_object_modifiers(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->object_modifiers(scene, id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_object_shape_keys(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->object_shape_keys(scene, id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_object_attributes(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->object_attributes(scene, id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_mesh_join(BaScene scene, uint32_t target_id, const uint32_t *other_ids,
                              size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_join(scene, target_id, other_ids, count);
}
BA_HIDDEN BaStatus ba_mesh_set_modifier_param(BaScene scene, uint32_t id, const char *mod_name,
                              const char *param_name, float value) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_modifier_param(scene, id, mod_name, param_name, value);
}
BA_HIDDEN BaStatus ba_mesh_remove_modifier(BaScene scene, uint32_t id, const char *mod_name) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_remove_modifier(scene, id, mod_name);
}
BA_HIDDEN BaStatus ba_mesh_apply_modifiers(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_apply_modifiers(scene, id);
}
BA_HIDDEN BaStatus ba_mesh_set_shape_key_name(BaScene scene, uint32_t id, const char *key_name,
                              float value) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_set_shape_key_name(scene, id, key_name, value);
}
BA_HIDDEN BaStatus ba_mesh_key_shape_key_name(BaScene scene, uint32_t id, const char *key_name,
                              uint32_t frame, float value) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_key_shape_key_name(scene, id, key_name, frame, value);
}
BA_HIDDEN BaStatus ba_material_name(BaScene scene, uint32_t mat_id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->material_name(scene, mat_id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_material_set_float(BaScene scene, uint32_t mat_id, uint32_t param,
                              float value) {
  BA_REQ_API(); return BA_TLS_HOST->material_set_float(scene, mat_id, param, value);
}
BA_HIDDEN BaStatus ba_material_get_float(BaScene scene, uint32_t mat_id, uint32_t param,
                              float *out_value) {
  BA_REQ_API(); return BA_TLS_HOST->material_get_float(scene, mat_id, param, out_value);
}
BA_HIDDEN BaStatus ba_material_set_color(BaScene scene, uint32_t mat_id, uint32_t param, float r,
                              float g, float b, float a) {
  BA_REQ_API(); return BA_TLS_HOST->material_set_color(scene, mat_id, param, r, g, b, a);
}
BA_HIDDEN BaStatus ba_material_get_color(BaScene scene, uint32_t mat_id, uint32_t param,
                              float out_rgba[4]) {
  BA_REQ_API(); return BA_TLS_HOST->material_get_color(scene, mat_id, param, out_rgba);
}
BA_HIDDEN BaStatus ba_light_find(BaScene scene, const char *name, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->light_find(scene, name, out_id);
}
BA_HIDDEN BaStatus ba_light_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->light_name(scene, id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_light_as_object(BaScene scene, uint32_t id, uint32_t *out_obj_id) {
  BA_REQ_API(); return BA_TLS_HOST->light_as_object(scene, id, out_obj_id);
}
BA_HIDDEN BaStatus ba_light_get_pos(BaScene scene, uint32_t id, float out_xyz[3]) {
  BA_REQ_API(); return BA_TLS_HOST->light_get_pos(scene, id, out_xyz);
}
BA_HIDDEN BaStatus ba_light_set_pos(BaScene scene, uint32_t id, float x, float y, float z) {
  BA_REQ_API(); return BA_TLS_HOST->light_set_pos(scene, id, x, y, z);
}
BA_HIDDEN BaStatus ba_light_look_at(BaScene scene, uint32_t id, float tx, float ty, float tz) {
  BA_REQ_API(); return BA_TLS_HOST->light_look_at(scene, id, tx, ty, tz);
}
BA_HIDDEN BaStatus ba_light_set_energy(BaScene scene, uint32_t id, float watts) {
  BA_REQ_API(); return BA_TLS_HOST->light_set_energy(scene, id, watts);
}
BA_HIDDEN BaStatus ba_light_get_energy(BaScene scene, uint32_t id, float *out_watts) {
  BA_REQ_API(); return BA_TLS_HOST->light_get_energy(scene, id, out_watts);
}
BA_HIDDEN BaStatus ba_light_set_color(BaScene scene, uint32_t id, float r, float g, float b) {
  BA_REQ_API(); return BA_TLS_HOST->light_set_color(scene, id, r, g, b);
}
BA_HIDDEN BaStatus ba_light_get_color(BaScene scene, uint32_t id, float out_rgb[3]) {
  BA_REQ_API(); return BA_TLS_HOST->light_get_color(scene, id, out_rgb);
}
BA_HIDDEN BaStatus ba_light_set_temperature(BaScene scene, uint32_t id, float kelvin) {
  BA_REQ_API(); return BA_TLS_HOST->light_set_temperature(scene, id, kelvin);
}
BA_HIDDEN BaStatus ba_light_set_shadow(BaScene scene, uint32_t id, uint32_t enabled) {
  BA_REQ_API(); return BA_TLS_HOST->light_set_shadow(scene, id, enabled);
}
BA_HIDDEN BaStatus ba_camera_find(BaScene scene, const char *name, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->camera_find(scene, name, out_id);
}
BA_HIDDEN BaStatus ba_camera_active(BaScene scene, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->camera_active(scene, out_id);
}
BA_HIDDEN BaStatus ba_camera_set_active(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->camera_set_active(scene, id);
}
BA_HIDDEN BaStatus ba_camera_add(BaScene scene, const char *name, const BaCamera *cam,
                              uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->camera_add(scene, name, cam, out_id);
}
BA_HIDDEN BaStatus ba_camera_name(BaScene scene, uint32_t id, uint8_t *out_buf, size_t cap,
                              size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->camera_name(scene, id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_camera_as_object(BaScene scene, uint32_t id, uint32_t *out_obj_id) {
  BA_REQ_API(); return BA_TLS_HOST->camera_as_object(scene, id, out_obj_id);
}
BA_HIDDEN BaStatus ba_camera_get_pos(BaScene scene, uint32_t id, float out_xyz[3]) {
  BA_REQ_API(); return BA_TLS_HOST->camera_get_pos(scene, id, out_xyz);
}
BA_HIDDEN BaStatus ba_camera_set_pos(BaScene scene, uint32_t id, float x, float y, float z) {
  BA_REQ_API(); return BA_TLS_HOST->camera_set_pos(scene, id, x, y, z);
}
BA_HIDDEN BaStatus ba_camera_look_at(BaScene scene, uint32_t id, float tx, float ty, float tz) {
  BA_REQ_API(); return BA_TLS_HOST->camera_look_at(scene, id, tx, ty, tz);
}
BA_HIDDEN BaStatus ba_camera_set_lens(BaScene scene, uint32_t id, float lens_mm) {
  BA_REQ_API(); return BA_TLS_HOST->camera_set_lens(scene, id, lens_mm);
}
BA_HIDDEN BaStatus ba_camera_get_lens(BaScene scene, uint32_t id, float *out_lens_mm) {
  BA_REQ_API(); return BA_TLS_HOST->camera_get_lens(scene, id, out_lens_mm);
}
BA_HIDDEN BaStatus ba_camera_set_dof(BaScene scene, uint32_t id, float focus_m, float fstop) {
  BA_REQ_API(); return BA_TLS_HOST->camera_set_dof(scene, id, focus_m, fstop);
}
BA_HIDDEN BaStatus ba_camera_set_shift(BaScene scene, uint32_t id, float shift_x, float shift_y) {
  BA_REQ_API(); return BA_TLS_HOST->camera_set_shift(scene, id, shift_x, shift_y);
}
BA_HIDDEN BaStatus ba_camera_frame_object(BaScene scene, uint32_t cam_id, uint32_t obj_id,
                              float margin) {
  BA_REQ_API(); return BA_TLS_HOST->camera_frame_object(scene, cam_id, obj_id, margin);
}
BA_HIDDEN BaStatus ba_scene_snow(BaScene scene, const BaSnowConfig *cfg,
                                 const BaSnowMaterial *materials, size_t material_count,
                                 const BaSnowSolid *solids, size_t solid_count,
                                 const BaSnowCover *covers, size_t cover_count,
                                 const uint32_t *receivers, size_t receiver_count,
                                 const BaSnowVolume *volumes, size_t volume_count,
                                 const BaSnowWind *wind, const BaSnowFall *fall,
                                 const BaSnowPowder *powder, const BaSnowLook *look,
                                 const char *cache_dir, uint32_t *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow(scene, cfg, materials, material_count, solids, solid_count,
    covers, cover_count, receivers, receiver_count, volumes, volume_count, wind, fall, powder, look, cache_dir, out);
}
BA_HIDDEN BaStatus ba_scene_snow_stats(BaScene scene, uint32_t index, BaSnowStats *stats) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow_stats(scene, index, stats);
}
BA_HIDDEN BaStatus ba_scene_snow_contact(BaScene scene, uint32_t index, uint32_t solid, float out[6]) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow_contact(scene, index, solid, out);
}
BA_HIDDEN BaStatus ba_snow_material(const char *name, BaSnowMaterial *out) {
  BA_REQ_API(); return BA_TLS_HOST->snow_material(name, out);
}
BA_HIDDEN BaStatus ba_scene_curves_uv(BaScene scene, const char *name, uint32_t mat, const float *xyz, const float *radius,
    size_t count, const uint32_t *offsets, size_t strands, const float *surface_uv, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_curves_uv(scene, name, mat, xyz, radius, count, offsets, strands, surface_uv, id);
}
BA_HIDDEN BaStatus ba_curves_update(BaScene scene, uint32_t id, const float *xyz, const float *radius, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->curves_update(scene, id, xyz, radius, count);
}
BA_HIDDEN BaStatus ba_curves_set_attribute(BaScene scene, uint32_t id, const char *name, uint32_t domain, uint32_t components,
    const float *data, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->curves_set_attribute(scene, id, name, domain, components, data, count);
}
BA_HIDDEN BaStatus ba_scene_curves_shape(BaScene scene, uint32_t shape, uint32_t subdivisions) {
  BA_REQ_API(); return BA_TLS_HOST->scene_curves_shape(scene, shape, subdivisions);
}
BA_HIDDEN BaStatus ba_ext_root(const char *ext_id, uint8_t *out, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_root(ext_id, out, cap, out_len);
}
BA_HIDDEN BaStatus ba_ext_library(const char *library_id, uint8_t *out, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->ext_library(library_id, out, cap, out_len);
}
BA_HIDDEN BaStatus ba_actor_bind(BaScene scene, const char *entity, const char *eval_id, const uint8_t *state,
    size_t state_len, uint32_t *object) {
  BA_REQ_API(); return BA_TLS_HOST->actor_bind(scene, entity, eval_id, state, state_len, object);
}
BA_HIDDEN BaStatus ba_actor_unbind(BaScene scene, const char *entity, uint32_t keep_parts) {
  BA_REQ_API(); return BA_TLS_HOST->actor_unbind(scene, entity, keep_parts);
}
BA_HIDDEN BaStatus ba_actor_update(BaScene scene, const char *entity) {
  BA_REQ_API(); return BA_TLS_HOST->actor_update(scene, entity);
}
BA_HIDDEN BaStatus ba_actor_parts(BaScene scene, const char *entity, uint32_t *ids, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->actor_parts(scene, entity, ids, cap, out_len);
}
BA_HIDDEN BaStatus ba_actor_part(BaScene scene, const char *entity, const char *part, uint32_t *id) {
  BA_REQ_API(); return BA_TLS_HOST->actor_part(scene, entity, part, id);
}
BA_HIDDEN BaStatus ba_actor_eval(BaScene scene, const char *entity, float frame, uint8_t *out, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->actor_eval(scene, entity, frame, out, cap, out_len);
}
BA_HIDDEN BaStatus ba_actor_channel_set(BaScene scene, const char *entity, const char *name, uint32_t kind, const float *v,
    uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->actor_channel_set(scene, entity, name, kind, v, id);
}
BA_HIDDEN BaStatus ba_actor_channel_keys(BaScene scene, const char *entity, const char *name, uint32_t kind, const float *frames,
    const float *values, const uint32_t *ids, size_t count, uint32_t interpolation) {
  BA_REQ_API(); return BA_TLS_HOST->actor_channel_keys(scene, entity, name, kind, frames, values, ids, count, interpolation);
}
BA_HIDDEN BaStatus ba_actor_channel_get(BaScene scene, const char *entity, const char *name, float frame, BaChannelValue *out) {
  BA_REQ_API(); return BA_TLS_HOST->actor_channel_get(scene, entity, name, frame, out);
}
BA_HIDDEN BaStatus ba_actor_channel_clear(BaScene scene, const char *entity, const char *name) {
  BA_REQ_API(); return BA_TLS_HOST->actor_channel_clear(scene, entity, name);
}
BA_HIDDEN BaStatus ba_actor_apply(BaScene scene, const char *entity, const char *library_id, const char *item_id,
    float frame, uint32_t flags) {
  BA_REQ_API(); return BA_TLS_HOST->actor_apply(scene, entity, library_id, item_id, frame, flags);
}
BA_HIDDEN BaStatus ba_actor_bake(BaScene scene, const char *entity, const BaActorBake *options, const char *path_opt) {
  BA_REQ_API(); return BA_TLS_HOST->actor_bake(scene, entity, options, path_opt);
}
BA_HIDDEN BaStatus ba_actor_bake_clear(BaScene scene, const char *entity) {
  BA_REQ_API(); return BA_TLS_HOST->actor_bake_clear(scene, entity);
}
BA_HIDDEN BaStatus ba_actor_bake_info(BaScene scene, const char *entity, BaActorBakeInfo *out) {
  BA_REQ_API(); return BA_TLS_HOST->actor_bake_info(scene, entity, out);
}
BA_HIDDEN BaStatus ba_scene_render_ex(BaScene scene, const BaFilm *film, const char *device,
                                      const uint32_t *frames, size_t count, uint32_t denoise,
                                      const char *png) {
  BA_REQ_API(); return BA_TLS_HOST->scene_render_ex(scene, film, device, frames, count, denoise, png);
}
BA_HIDDEN BaStatus ba_scene_couple_snow_liquid(BaScene scene, const BaSnowLiquidCoupling *cfg) {
  BA_REQ_API(); return BA_TLS_HOST->scene_couple_snow_liquid(scene, cfg);
}
BA_HIDDEN BaStatus ba_scene_bake_ex(BaScene scene, uint32_t target_id, const uint32_t *source_ids,
                                    size_t source_count, const char *opts_json) {
  BA_REQ_API(); return BA_TLS_HOST->scene_bake_ex(scene, target_id, source_ids, source_count, opts_json);
}
BA_HIDDEN BaStatus ba_mesh_uv_layers(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_uv_layers(scene, id, out, cap, out_len);
}
BA_HIDDEN BaStatus ba_mesh_uv_add(BaScene scene, uint32_t id, const char *name) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_uv_add(scene, id, name);
}
BA_HIDDEN BaStatus ba_mesh_uv_remove(BaScene scene, uint32_t id, const char *name) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_uv_remove(scene, id, name);
}
BA_HIDDEN BaStatus ba_mesh_uv_set_active(BaScene scene, uint32_t id, const char *name, uint32_t set_render) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_uv_set_active(scene, id, name, set_render);
}
BA_HIDDEN BaStatus ba_mesh_uv_smart_project(BaScene scene, uint32_t id, const char *name, float angle_deg,
                                            float island_margin) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_uv_smart_project(scene, id, name, angle_deg, island_margin);
}
BA_HIDDEN BaStatus ba_mesh_uv_lightmap_pack(BaScene scene, uint32_t id, const char *name, float margin) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_uv_lightmap_pack(scene, id, name, margin);
}
BA_HIDDEN BaStatus ba_mesh_attr_names(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_attr_names(scene, id, out, cap, out_len);
}
BA_HIDDEN BaStatus ba_mesh_attr_add(BaScene scene, uint32_t id, const char *name, uint32_t domain,
                                    uint32_t kind) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_attr_add(scene, id, name, domain, kind);
}
BA_HIDDEN BaStatus ba_mesh_attr_remove(BaScene scene, uint32_t id, const char *name) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_attr_remove(scene, id, name);
}
BA_HIDDEN BaStatus ba_mesh_attr_set_colors(BaScene scene, uint32_t id, const char *name, uint32_t domain,
                                           const float *rgba, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_attr_set_colors(scene, id, name, domain, rgba, count);
}
BA_HIDDEN BaStatus ba_mesh_attr_read_colors(BaScene scene, uint32_t id, const char *name, float *out_rgba,
                                            size_t cap_floats, size_t *out_floats) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_attr_read_colors(scene, id, name, out_rgba, cap_floats, out_floats);
}
BA_HIDDEN BaStatus ba_object_set_material_slot(BaScene scene, uint32_t id, uint32_t slot, uint32_t mat_id) {
  BA_REQ_API(); return BA_TLS_HOST->object_set_material_slot(scene, id, slot, mat_id);
}
BA_HIDDEN BaStatus ba_object_clear_materials(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->object_clear_materials(scene, id);
}
BA_HIDDEN BaStatus ba_image_save_ex(BaScene scene, uint32_t id, const char *path) {
  BA_REQ_API(); return BA_TLS_HOST->image_save_ex(scene, id, path);
}
BA_HIDDEN BaStatus ba_image_pack(BaScene scene, uint32_t id) {
  BA_REQ_API(); return BA_TLS_HOST->image_pack(scene, id);
}
BA_HIDDEN BaStatus ba_scene_save_blend_ex(BaScene scene, const char *path, uint32_t relative_remap,
                                          uint32_t autopack, uint32_t compress, uint32_t copy) {
  BA_REQ_API(); return BA_TLS_HOST->scene_save_blend_ex(scene, path, relative_remap, autopack, compress, copy);
}
BA_HIDDEN BaStatus ba_scene_export_asset_ex(BaScene scene, const char *path, const char *opts_json) {
  BA_REQ_API(); return BA_TLS_HOST->scene_export_asset_ex(scene, path, opts_json);
}
BA_HIDDEN BaStatus ba_scene_purge_orphans(BaScene scene, uint32_t *out_removed) {
  BA_REQ_API(); return BA_TLS_HOST->scene_purge_orphans(scene, out_removed);
}
BA_HIDDEN BaStatus ba_object_poly_count(BaScene scene, uint32_t id, uint64_t *out_verts,
                                        uint64_t *out_faces, uint64_t *out_tris) {
  BA_REQ_API(); return BA_TLS_HOST->object_poly_count(scene, id, out_verts, out_faces, out_tris);
}
BA_HIDDEN BaStatus ba_scene_snow_materialize(BaScene scene, uint32_t snow_index, uint32_t frame,
                                             const char *name, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow_materialize(scene, snow_index, frame, name, out_id);
}
BA_HIDDEN BaStatus ba_scene_snow_bake_maps(BaScene scene, uint32_t snow_index, uint32_t frame,
                                           const char *opts_json) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow_bake_maps(scene, snow_index, frame, opts_json);
}
BA_HIDDEN BaStatus ba_scene_find_image(BaScene scene, const char *name, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_find_image(scene, name, out_id);
}
BA_HIDDEN BaStatus ba_host_arg_count(uint32_t *out_count) {
  BA_REQ_API(); return BA_TLS_HOST->host_arg_count(out_count);
}
BA_HIDDEN BaStatus ba_host_arg_get(const char *key, uint8_t *out_buf, size_t cap,
                                   size_t *out_len, uint32_t *out_found) {
  BA_REQ_API(); return BA_TLS_HOST->host_arg_get(key, out_buf, cap, out_len, out_found);
}
BA_HIDDEN BaStatus ba_host_arg_at(uint32_t index, uint8_t *out_key, size_t key_cap,
                                  size_t *out_key_len, uint8_t *out_val, size_t val_cap,
                                  size_t *out_val_len) {
  BA_REQ_API(); return BA_TLS_HOST->host_arg_at(index, out_key, key_cap, out_key_len, out_val, val_cap, out_val_len);
}
BA_HIDDEN BaStatus ba_scene_set_render_engine(BaScene scene, const char *engine_name) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_render_engine(scene, engine_name);
}
BA_HIDDEN BaStatus ba_scene_garments(BaScene scene, const BaGarmentConfig *cfg,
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
                                     const char *names, const char *cache_dir, uint32_t *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_garments(scene, cfg, garments, garment_count, materials, material_count,
    zones, zone_count, seams, seam_count, creases, crease_count, chambers, chamber_count, bodies, body_count, wind,
    weights, weight_count, indices, index_count, names, cache_dir, out);
}
BA_HIDDEN BaStatus ba_scene_garment_stats(BaScene scene, uint32_t index, BaGarmentStats *stats) {
  BA_REQ_API(); return BA_TLS_HOST->scene_garment_stats(scene, index, stats);
}
BA_HIDDEN BaStatus ba_garment_material(const char *name, BaGarmentMaterial *out) {
  BA_REQ_API(); return BA_TLS_HOST->garment_material(name, out);
}
BA_HIDDEN BaStatus ba_scene_get_render_settings(BaScene scene, BaRenderSettings *settings) {
  BA_REQ_API(); return BA_TLS_HOST->scene_get_render_settings(scene, settings);
}
BA_HIDDEN BaStatus ba_scene_set_render_settings(BaScene scene, const BaRenderSettings *settings) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_render_settings(scene, settings);
}
BA_HIDDEN BaStatus ba_light_link(BaScene scene, uint32_t id, uint32_t links,
                                 const uint32_t *objects, size_t count, uint32_t exclude) {
  BA_REQ_API(); return BA_TLS_HOST->light_link(scene, id, links, objects, count, exclude);
}
BA_HIDDEN BaStatus ba_mesh_read(BaScene scene, uint32_t id, uint32_t evaluated, BaMeshInfo *info,
                                float *positions, float *uvs,
                                uint32_t *face_offsets, uint32_t *corner_points,
                                uint32_t *face_materials, uint8_t *face_flat, uint32_t *triangles,
                                uint32_t *triangle_faces, uint32_t *sharp_edges) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_read(scene, id, evaluated, info, positions, uvs, face_offsets,
                                         corner_points, face_materials, face_flat, triangles,
                                         triangle_faces, sharp_edges);
}
BA_HIDDEN BaStatus ba_scene_set_view_curves(BaScene scene, const BaViewCurves *curves,
                                            const BaCurvePoint *points, size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_view_curves(scene, curves, points, count);
}
BA_HIDDEN BaStatus ba_links_new(const float *nodes, size_t node_count,
                                const BaLinksRod *rods, size_t rod_count,
                                const BaLinksBody *bodies, size_t body_count,
                                const float *body_points, size_t body_point_count,
                                const BaLinksJoint *joints, size_t joint_count,
                                const BaLinksCollider *colliders, size_t collider_count,
                                const uint32_t *triangles, size_t triangle_count,
                                const uint32_t *face_groups, size_t face_group_count,
                                BaLinks *out) {
  BA_REQ_API(); return BA_TLS_HOST->links_new(nodes, node_count, rods, rod_count,
                                              bodies, body_count, body_points, body_point_count,
                                              joints, joint_count, colliders, collider_count,
                                              triangles, triangle_count, face_groups, face_group_count,
                                              out);
}
BA_HIDDEN BaStatus ba_links_pose(BaLinks links, const float *nodes, size_t node_count,
                                 const float *poses, size_t pose_count) {
  BA_REQ_API(); return BA_TLS_HOST->links_pose(links, nodes, node_count, poses, pose_count);
}
BA_HIDDEN BaStatus ba_links_step(BaLinks links, const BaLinksStep *step,
                                 const float *vertices, size_t vertex_count,
                                 const float *targets, size_t target_count,
                                 BaLinksStats *stats) {
  BA_REQ_API(); return BA_TLS_HOST->links_step(links, step, vertices, vertex_count,
                                               targets, target_count, stats);
}
BA_HIDDEN BaStatus ba_links_read(BaLinks links, float *nodes, size_t node_count,
                                 float *node_quats, size_t quat_count,
                                 float *poses, size_t pose_count) {
  BA_REQ_API(); return BA_TLS_HOST->links_read(links, nodes, node_count,
                                               node_quats, quat_count, poses, pose_count);
}
BA_HIDDEN BaStatus ba_links_free(BaLinks links) {
  BA_REQ_API(); return BA_TLS_HOST->links_free(links);
}
BA_HIDDEN BaStatus ba_scene_set_film_engine(BaScene scene, const char *engine_name,
                                            uint32_t *out_prev) {
  BA_REQ_API(); return BA_TLS_HOST->scene_set_film_engine(scene, engine_name, out_prev);
}
BA_HIDDEN BaStatus ba_scene_garments_ex(BaScene scene, const BaGarmentConfig *cfg,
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
                                        const char *names, const char *cache_dir, uint32_t *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_garments_ex(scene, cfg, garments, garment_count, materials, material_count,
    zones, zone_count, seams, seam_count, creases, crease_count, chambers, chamber_count, bodies, body_count,
    attachments, attachment_count, ties, tie_count, disabled_collisions, disabled_collision_count, wind,
    weights, weight_count, indices, index_count, names, cache_dir, out);
}
BA_HIDDEN BaStatus ba_scene_hair_groom(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                       uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                       const float *capsules, size_t capsule_count,
                                       const uint32_t *collider_meshes, size_t mesh_count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_hair_groom(scene, id, cfg, skin_mesh_id, spheres, sphere_count,
    capsules, capsule_count, collider_meshes, mesh_count);
}
BA_HIDDEN BaStatus ba_scene_hair_settle(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                        uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                        const float *capsules, size_t capsule_count,
                                        const uint32_t *collider_meshes, size_t mesh_count,
                                        BaHairSettleStats *out_stats) {
  BA_REQ_API(); return BA_TLS_HOST->scene_hair_settle(scene, id, cfg, skin_mesh_id, spheres, sphere_count,
    capsules, capsule_count, collider_meshes, mesh_count, out_stats);
}
BA_HIDDEN BaStatus ba_scene_fur_children(BaScene scene, uint32_t guides_id, uint32_t skin_mesh_id,
                                         uint32_t material_id, const char *name,
                                         const BaFurLayer *layers, size_t layer_count,
                                         const float *density_weights, size_t density_count,
                                         const uint32_t *part_ids, size_t part_count, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_fur_children(scene, guides_id, skin_mesh_id, material_id, name,
    layers, layer_count, density_weights, density_count, part_ids, part_count, out_id);
}
BA_HIDDEN BaStatus ba_scene_hair_groom_ex(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                          uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                          const float *capsules, size_t capsule_count,
                                          const uint32_t *collider_meshes, size_t mesh_count,
                                          const float *initial_positions, size_t initial_point_count) {
  BA_REQ_API(); return BA_TLS_HOST->scene_hair_groom_ex(scene, id, cfg, skin_mesh_id, spheres, sphere_count,
    capsules, capsule_count, collider_meshes, mesh_count, initial_positions, initial_point_count);
}
BA_HIDDEN BaStatus ba_scene_hair_settle_ex(BaScene scene, uint32_t id, const BaHairGroom *cfg,
                                           uint32_t skin_mesh_id, const float *spheres, size_t sphere_count,
                                           const float *capsules, size_t capsule_count,
                                           const uint32_t *collider_meshes, size_t mesh_count,
                                           const float *initial_positions, size_t initial_point_count,
                                           BaHairSettleStats *out_stats) {
  BA_REQ_API(); return BA_TLS_HOST->scene_hair_settle_ex(scene, id, cfg, skin_mesh_id, spheres, sphere_count,
    capsules, capsule_count, collider_meshes, mesh_count, initial_positions, initial_point_count, out_stats);
}
BA_HIDDEN BaStatus ba_hair_settle_raw(const BaHairGroom *cfg, const BaHairRawInput *input,
                                      float *out_positions, BaHairSettleStats *out_stats) {
  BA_REQ_API(); return BA_TLS_HOST->hair_settle_raw(cfg, input, out_positions, out_stats);
}
BA_HIDDEN BaStatus ba_hair_step_raw(const BaHairGroom *cfg, const BaHairRawInput *input,
                                    float *out_positions, float *out_velocities,
                                    BaHairSettleStats *out_stats) {
  BA_REQ_API(); return BA_TLS_HOST->hair_step_raw(cfg, input, out_positions, out_velocities, out_stats);
}
BA_HIDDEN BaStatus ba_fur_children_raw(const BaHairRawInput *input, const float *skin_uvs,
                                       const BaFurLayer *layers, size_t layer_count,
                                       const float *density_weights, size_t density_count,
                                       const uint32_t *part_ids, size_t part_count,
                                       BaFurChildrenRaw *out) {
  BA_REQ_API(); return BA_TLS_HOST->fur_children_raw(input, skin_uvs, layers, layer_count,
    density_weights, density_count, part_ids, part_count, out);
}
BA_HIDDEN BaStatus ba_fur_children_raw_free(BaFurChildrenRaw *out) {
  BA_REQ_API(); return BA_TLS_HOST->fur_children_raw_free(out);
}
BA_HIDDEN BaStatus ba_soft_step_raw(const BaSoftRawInput *input, float *out) {
  BA_REQ_API(); return BA_TLS_HOST->soft_step_raw(input, out);
}
BA_HIDDEN BaStatus ba_soft_layer_raw(const BaSoftLayer *cells, size_t count, const float *loads,
                                     size_t samples, uint32_t force_cpu, BaSoftResponse *out) {
  BA_REQ_API(); return BA_TLS_HOST->soft_layer_raw(cells, count, loads, samples, force_cpu, out);
}
BA_HIDDEN BaStatus ba_soft_skin_raw(float *points, size_t count, const uint32_t *faces,
                                    size_t triangles, const BaSoftConstraint *constraints,
                                    const BaSoftCapsule *capsules, size_t obstacles) {
  BA_REQ_API(); return BA_TLS_HOST->soft_skin_raw(points, count, faces, triangles, constraints,
    capsules, obstacles);
}
BA_HIDDEN BaStatus ba_scene_snow_look(BaScene scene, uint32_t *out) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow_look(scene, out);
}
BA_HIDDEN void ba_set_last_error(const uint8_t *msg, size_t len) {
  if (BA_TLS_HOST && BA_TLS_HOST->set_last_error) {
    BA_TLS_HOST->set_last_error(msg, len);
  }
}
BA_HIDDEN BaStatus ba_scene_snow_vertex_contact(BaScene scene, uint32_t index, uint32_t solid,
                                                float *out, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow_vertex_contact(scene, index, solid, out, cap, out_len);
}
BA_HIDDEN BaStatus ba_scene_snow_apply_contact(BaScene scene, uint32_t index, uint32_t frame) {
  BA_REQ_API(); return BA_TLS_HOST->scene_snow_apply_contact(scene, index, frame);
}
BA_HIDDEN BaStatus ba_cloth_settle_raw(const BaClothRawInput *input, float *out_positions,
                                   float *out_folds) {
  BA_REQ_API(); return BA_TLS_HOST->cloth_settle_raw(input, out_positions, out_folds);
}
BA_HIDDEN BaStatus ba_cloth_folds_raw(const float *rest_pos, const float *posed_pos, size_t vert_count,
                                      const uint32_t *tris, size_t tri_count,
                                      const BaClothBendHinge *hinges, size_t hinge_count,
                                      float *out_pos, float *out_slack) {
  BA_REQ_API(); return BA_TLS_HOST->cloth_folds_raw(rest_pos, posed_pos, vert_count, tris, tri_count,
                                                    hinges, hinge_count, out_pos, out_slack);
}
BA_HIDDEN BaStatus ba_hair_clamp_raw(const uint32_t *offsets, size_t strand_count, const float *positions,
                                     const float *radii, size_t point_count,
                                     const float *skin_verts, size_t skin_vert_count,
                                     const uint32_t *skin_tris, size_t skin_tri_count,
                                     float clearance, float max_depth, uint32_t flags,
                                     float *out_positions, uint32_t *out_lifted) {
  BA_REQ_API(); return BA_TLS_HOST->hair_clamp_raw(offsets, strand_count, positions, radii, point_count,
                                                   skin_verts, skin_vert_count, skin_tris, skin_tri_count,
                                                   clearance, max_depth, flags, out_positions, out_lifted);
}
BA_HIDDEN BaStatus ba_links_speed(BaLinks links, const float *speeds, size_t body_count) {
  BA_REQ_API(); return BA_TLS_HOST->links_speed(links, speeds, body_count);
}
BA_HIDDEN BaStatus ba_links_pairs(BaLinks links, const BaLinksPair *pairs, size_t pair_count) {
  BA_REQ_API(); return BA_TLS_HOST->links_pairs(links, pairs, pair_count);
}
BA_HIDDEN BaStatus ba_armature_bones(BaScene scene, uint32_t object, uint8_t *out_ptr, size_t out_cap,
                                     size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->armature_bones(scene, object, out_ptr, out_cap, out_len);
}
BA_HIDDEN BaStatus ba_armature_bone_matrix(BaScene scene, uint32_t object, const char *bone, float frame,
                                           float *out_mat3x4) {
  BA_REQ_API(); return BA_TLS_HOST->armature_bone_matrix(scene, object, bone, frame, out_mat3x4);
}
BA_HIDDEN BaStatus ba_object_parent_bone(BaScene scene, uint32_t object, uint32_t target, const char *bone) {
  BA_REQ_API(); return BA_TLS_HOST->object_parent_bone(scene, object, target, bone);
}
BA_HIDDEN BaStatus ba_armature_put(BaScene scene, uint32_t object, const BaBoneDef *bones,
                                   size_t bone_count, const uint8_t *names, size_t names_len) {
  BA_REQ_API(); return BA_TLS_HOST->armature_put(scene, object, bones, bone_count, names, names_len);
}
BA_HIDDEN BaStatus ba_armature_key_bones(BaScene scene, uint32_t object, const char *layer, uint32_t mode,
                                         const float *frames, size_t frame_count,
                                         const uint8_t *bone_names, size_t bone_names_len,
                                         size_t bone_count, const float *quats_xyzw,
                                         const float *locations_opt) {
  BA_REQ_API(); return BA_TLS_HOST->armature_key_bones(scene, object, layer, mode, frames, frame_count,
                                                       bone_names, bone_names_len, bone_count, quats_xyzw,
                                                       locations_opt);
}
BA_HIDDEN BaStatus ba_armature_add_ik(BaScene scene, uint32_t object, const char *bone, uint32_t target,
                                      const char *subtarget_opt, uint32_t pole_target,
                                      const char *pole_subtarget_opt, float pole_angle, uint32_t chain_len,
                                      uint32_t iterations) {
  BA_REQ_API(); return BA_TLS_HOST->armature_add_ik(scene, object, bone, target, subtarget_opt,
                                                   pole_target, pole_subtarget_opt, pole_angle, chain_len,
                                                   iterations);
}
BA_HIDDEN BaStatus ba_scene_instances(BaScene scene, const char *name, uint32_t prototype,
                                      const float *transforms, size_t count, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_instances(scene, name, prototype, transforms, count, out_id);
}
BA_HIDDEN BaStatus ba_scene_instances_trs(BaScene scene, const char *name, uint32_t prototype,
                                          const float *positions, const float *rotations, uint32_t rot_mode,
                                          const float *scales, uint32_t scale_stride, size_t count,
                                          uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_instances_trs(scene, name, prototype, positions, rotations,
                                                       rot_mode, scales, scale_stride, count, out_id);
}
BA_HIDDEN BaStatus ba_scene_point_cloud(BaScene scene, const char *name, const float *positions,
                                        const float *radii, size_t count, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_point_cloud(scene, name, positions, radii, count, out_id);
}
BA_HIDDEN BaStatus ba_object_set_instance_ids(BaScene scene, uint32_t object, const uint32_t *ids,
                                              size_t count) {
  BA_REQ_API(); return BA_TLS_HOST->object_set_instance_ids(scene, object, ids, count);
}
BA_HIDDEN BaStatus ba_scene_liquid_ex(BaScene s, const char *preset, uint32_t material,
                                      const BaLiquidDomain *domain, const BaLiquidLook *look,
                                      const BaEmitter *emitters, size_t emitter_count,
                                      const BaObstacle *obstacles, size_t obstacle_count,
                                      const BaLiquidOptions *options, const BaWindowKey *window_keys,
                                      size_t window_key_count, const char *nested_parent_dir,
                                      const char *nested_export_dir) {
  BA_REQ_API(); return BA_TLS_HOST->scene_liquid_ex(s, preset, material, domain, look, emitters, emitter_count, obstacles, obstacle_count, options, window_keys, window_key_count, nested_parent_dir, nested_export_dir);
}
BA_HIDDEN BaStatus ba_scene_loft(BaScene s, const char *name,
                                 const float *points, size_t total_points,
                                 const uint32_t *ring_lengths, size_t ring_count,
                                 uint32_t flags, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_loft(s, name, points, total_points, ring_lengths, ring_count, flags, out_id);
}
BA_HIDDEN BaStatus ba_scene_tube_path(BaScene s, const char *name,
                                      const float *path, size_t path_count,
                                      float radius, const float *radii, uint32_t radius_stride,
                                      uint32_t segments, const float *up,
                                      uint32_t flags, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_tube_path(s, name, path, path_count, radius, radii, radius_stride, segments, up, flags, out_id);
}
BA_HIDDEN BaStatus ba_scene_sweep_with(BaScene s, const char *name,
                                       const float *profile, size_t profile_count,
                                       const float *path, size_t path_count,
                                       const float *scales, uint32_t scale_stride,
                                       float twist_deg, const float *twists_deg,
                                       const float *up, uint32_t flags, uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_sweep_with(s, name, profile, profile_count, path, path_count, scales, scale_stride, twist_deg, twists_deg, up, flags, out_id);
}
BA_HIDDEN BaStatus ba_scene_extrude_2d(BaScene s, const char *name,
                                       const float *outline, size_t outline_count,
                                       const float *holes, size_t total_hole_points,
                                       const uint32_t *hole_lengths, size_t hole_count,
                                       float z0, float depth, float bevel,
                                       uint32_t bevel_segments, uint32_t flags,
                                       uint32_t *out_id) {
  BA_REQ_API(); return BA_TLS_HOST->scene_extrude_2d(s, name, outline, outline_count, holes, total_hole_points, hole_lengths, hole_count, z0, depth, bevel, bevel_segments, flags, out_id);
}
BA_HIDDEN BaStatus ba_material_set_extras_json(BaScene s, uint32_t mat_id,
                                               const char *json, uint32_t merge) {
  BA_REQ_API(); return BA_TLS_HOST->material_set_extras_json(s, mat_id, json, merge);
}
BA_HIDDEN BaStatus ba_material_get_extras_json(BaScene s, uint32_t mat_id,
                                               uint8_t *out_buf, size_t cap,
                                               size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->material_get_extras_json(s, mat_id, out_buf, cap, out_len);
}
BA_HIDDEN BaStatus ba_curves_read(BaScene scene, uint32_t id, float *xyz, float *radius, uint32_t *offsets, size_t *count, size_t *strands) {
  BA_REQ_API(); return BA_TLS_HOST->curves_read(scene, id, xyz, radius, offsets, count, strands);
}
BA_HIDDEN BaStatus ba_mesh_vertex_group_names(BaScene scene, uint32_t id, char *out, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_vertex_group_names(scene, id, out, cap, out_len);
}
BA_HIDDEN BaStatus ba_mesh_read_vertex_group(BaScene scene, uint32_t id, const char *name, float *out_weights, size_t cap, size_t *out_len) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_read_vertex_group(scene, id, name, out_weights, cap, out_len);
}
BA_HIDDEN BaStatus ba_mesh_read_attribute(BaScene scene, uint32_t id, const char *name, uint32_t *out_domain, uint32_t *out_components, float *out_values, size_t cap_floats, size_t *out_floats) {
  BA_REQ_API(); return BA_TLS_HOST->mesh_read_attribute(scene, id, name, out_domain, out_components, out_values, cap_floats, out_floats);
}
