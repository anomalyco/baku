/* Run in an empty scratch directory. Optional argv[1] is the worker path;
 * "" renders with the worker shipped beside the library. */
#include "baku.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { BaStatus s_ = (call); if (s_ != BA_OK) { \
  fprintf(stderr, "%s: %d: %s\n", #call, s_, ba_last_error()); return 1; \
} } while (0)

int main(int argc, char **argv) {
  BaScene scene, reopened;
  uint32_t id;
  const float vertices[] = {-1,-1,0, 1,-1,0, 0,1,0};
  const uint32_t faces[] = {0,1,2};
  const float trs[] = {0.25f,0,0, 0,0,0, 1,1,1};
  const float matrix[] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0.1f,1};
  assert(ba_scene_new(NULL) == BA_INVALID_ARGUMENT && strlen(ba_last_error()));
  CHECK(ba_scene_new(&scene));
  CHECK(ba_scene_add_mesh(scene, "Triangle", vertices, 3, faces, 1, &id));
  CHECK(ba_scene_set_transform(scene, id, trs));
  CHECK(ba_geonodes_eval(scene, id, matrix, 1));
  {
    const BaHostApi *api = ba_host_api();
    assert(api && api->abi_version == BA_HOST_ABI_VERSION &&
           api->struct_size == sizeof(BaHostApi));
    assert(api->scene_loft && api->scene_loft == ba_scene_loft);
    assert(api->scene_tube_path && api->scene_tube_path == ba_scene_tube_path);
    assert(api->scene_sweep_with && api->scene_sweep_with == ba_scene_sweep_with);
    assert(api->scene_extrude_2d && api->scene_extrude_2d == ba_scene_extrude_2d);
    assert(api->material_set_extras_json &&
           api->material_set_extras_json == ba_material_set_extras_json);
    assert(api->material_get_extras_json &&
           api->material_get_extras_json == ba_material_get_extras_json);

    const float loft_pts[] = {
      -0.5f, -0.5f, 0.0f, 0.5f, -0.5f, 0.0f, 0.5f, 0.5f, 0.0f, -0.5f, 0.5f, 0.0f,
      -0.25f, -0.25f, 1.0f, 0.25f, -0.25f, 1.0f, 0.25f, 0.25f, 1.0f, -0.25f, 0.25f, 1.0f
    };
    const uint32_t loft_lens[] = {4u, 4u};
    uint32_t out_id = 0u;
    CHECK(api->scene_loft(scene, "SmokeLoft", loft_pts, 8u, loft_lens, 2u,
                          BA_LOFT_CAP_START | BA_LOFT_CAP_END, &out_id));

    const float tube_path[] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    CHECK(api->scene_tube_path(scene, "SmokeTube", tube_path, 2u, 0.2f, NULL, 0u,
                               12u, NULL, BA_SWEEP_CAPS, &out_id));

    const float profile[] = {-0.1f, -0.05f, 0.1f, -0.05f, 0.1f, 0.05f, -0.1f, 0.05f};
    const float sweep_path[] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    CHECK(api->scene_sweep_with(scene, "SmokeSweep", profile, 4u, sweep_path, 2u,
                                NULL, 0u, 0.0f, NULL, NULL, BA_SWEEP_CAPS, &out_id));

    const float outline[] = {-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f};
    CHECK(api->scene_extrude_2d(scene, "SmokeExtrude", outline, 4u, NULL, 0u,
                                NULL, 0u, 0.0f, 0.5f, 0.02f, 1u, BA_EXTRUDE_CAPS,
                                &out_id));

    const BaMaterial mat = {{0.8f, 0.8f, 0.8f}, 0.0f, 0.5f, {0.0f, 0.0f, 0.0f},
                            0.0f, 0.0f, 0.0f, 1.0f};
    uint32_t mat_id = BA_INVALID_ID;
    CHECK(ba_scene_material(scene, "ExtrasMat", &mat, &mat_id));
    CHECK(ba_material_set_extras_json(
        scene, mat_id, "{\"overdriveTint\":[0.25,0.5,0.75]}", 1u));
    const char *want_extras = "{\"overdriveTint\":[0.25,0.5,0.75]}";
    size_t elen = 0u;
    assert(ba_material_get_extras_json(scene, mat_id, NULL, 0u, &elen) ==
           BA_BUFFER_TOO_SMALL);
    assert(elen == strlen(want_extras));
    char *ebuf = malloc(elen);
    assert(ebuf);
    CHECK(ba_material_get_extras_json(scene, mat_id, (uint8_t *)ebuf, elen, &elen));
    assert(elen == strlen(want_extras));
    assert(memcmp(ebuf, want_extras, elen) == 0);
    free(ebuf);
  }
  CHECK(ba_scene_save_blend(scene, "smoke.blend"));
  CHECK(ba_scene_free(scene));
  assert(ba_scene_free(scene) == BA_INVALID_HANDLE);
  CHECK(ba_scene_open_blend("smoke.blend", &reopened));
  CHECK(ba_scene_export_bsg1(reopened, "smoke.bsg", "smoke.bin", 64, 64, 4));
  CHECK(ba_scene_free(reopened));
  if (argc > 1) {
    CHECK(ba_render_bsg1(argv[1], "smoke.bsg", "smoke.bin", "beauty.exr", "CPU", NULL));
    CHECK(ba_render_bsg1(argv[1], "smoke.bsg", "smoke.bin", "passes.exr", "CPU",
          "beauty,alpha,normal,depth,albedo,emission,diffuse_direct,glossy_direct,transmittance,holdout"));
  }
  if (argc > 3) {
    CHECK(ba_scene_open_blend(argv[2], &scene));
    CHECK(ba_anim_eval_frame(scene, argv[3], 30.0f));
    CHECK(ba_scene_free(scene));
  }
  BaFluid sim;
  const BaWakeConfig cfg = {64,128, 9,2.5f,7,0.125f,{32,4},2,
      {{-0.6f,0.2f,0.22f,1},{0.6f,0.2f,0.22f,0.8f}}};
  CHECK(ba_fluid_create(&cfg, &sim));
  CHECK(ba_fluid_step_ns(sim, 250000000));
  for (uint32_t pass = BA_COVERAGE; pass <= BA_NORMAL; ++pass) {
    size_t n;
    assert(ba_fluid_read_mask(sim, pass, NULL, 0, &n) == BA_BUFFER_TOO_SMALL);
    assert(n == 64 * 128 * (pass == BA_NORMAL ? 3 : 1));
    float *data = malloc(n * sizeof(float));
    assert(data);
    CHECK(ba_fluid_read_mask(sim, pass, data, n, &n));
    for (size_t i = 0; i < n; ++i) assert(isfinite(data[i]));
    free(data);
  }
  for (unsigned i = 0; i < 100; ++i) {
    BaFluid tmp;
    CHECK(ba_fluid_create(&cfg, &tmp));
    CHECK(ba_fluid_step_ns(tmp, (uint64_t)i * 16666667));
    CHECK(ba_fluid_free(tmp));
    assert(ba_fluid_free(tmp) == BA_INVALID_HANDLE);
  }
  CHECK(ba_fluid_free(sim));
  puts("ba-ffi C smoke passed");
  return 0;
}
