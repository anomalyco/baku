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
