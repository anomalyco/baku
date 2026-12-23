/* Strict C11 end-to-end verification of the raw ba_farm_* C ABI in baku.h.
 * Optional argv[1] supplies a ba-cycles-worker executable path to also run
 * a multi-worker sequence render with a C progress callback and frame verify. */
#include "baku.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { BaStatus s_ = (call); if (s_ != BA_OK) { \
  fprintf(stderr, "%s failed (%d): %s\n", #call, s_, ba_last_error()); return 1; \
} } while (0)

struct FrameProgress {
  uint32_t count;
  int32_t frames[16];
};

static void on_frame_verified(const BaFarmFrameEvent *ev, void *user_data) {
  struct FrameProgress *p = (struct FrameProgress *)user_data;
  if (p->count < 16) {
    p->frames[p->count] = ev->frame;
  }
  p->count++;
}

int main(int argc, char **argv) {
  const char *worker_bin = (argc > 1 && argv[1][0] != '\0') ? argv[1] : NULL;

  assert(ba_farm_start_home(NULL, NULL) == BA_INVALID_ARGUMENT);
  assert(ba_farm_watch_fd(999999) == -1);
  assert(strlen(ba_last_error()) > 0);

  BaFarmHomeConfig home_cfg;
  memset(&home_cfg, 0, sizeof(home_cfg));
  home_cfg.loopback_only = 1;
  home_cfg.device = BA_FARM_DEVICE_CPU;
  home_cfg.worker_binary = worker_bin;

  BaFarm home = 0;
  CHECK(ba_farm_start_home(&home_cfg, &home));
  assert(home != 0);

  BaFarmEndpointInfo info;
  memset(&info, 0, sizeof(info));
  CHECK(ba_farm_endpoint_info(home, &info));
  assert(strlen(info.node_id_hex) == 64);
  assert(info.bound_port > 0);
  assert(strlen(info.invite_ticket) > 0);

  BaFarm attached = 0;
  CHECK(ba_farm_connect(info.runtime_dir, info.cap_path, &attached));
  assert(attached != 0);

  BaFarmWatch watch = 0;
  CHECK(ba_farm_watch_open(home, &watch));
  assert(ba_farm_watch_fd(watch) >= 0);

  BaFarmWatchEvent ev;
  memset(&ev, 0, sizeof(ev));
  CHECK(ba_farm_watch_poll(watch, 0, &ev));
  assert(ev.kind == BA_FARM_EVENT_NONE);

  BaFarmWorkerConfig w1_cfg;
  memset(&w1_cfg, 0, sizeof(w1_cfg));
  w1_cfg.home_farm = home;
  w1_cfg.loopback_only = 1;
  w1_cfg.hostname = "c11-worker-1";
  w1_cfg.worker_binary = worker_bin;
  BaFarmWorker worker1 = 0;
  CHECK(ba_farm_start_worker(&w1_cfg, &worker1));

  BaFarmWorkerConfig w2_cfg;
  memset(&w2_cfg, 0, sizeof(w2_cfg));
  w2_cfg.invite_ticket = info.invite_ticket;
  w2_cfg.loopback_only = 1;
  w2_cfg.hostname = "c11-worker-2";
  w2_cfg.worker_binary = worker_bin;
  BaFarmWorker worker2 = 0;
  CHECK(ba_farm_start_worker(&w2_cfg, &worker2));

  CHECK(ba_farm_watch_poll(watch, 5000, &ev));
  assert(ev.kind == BA_FARM_EVENT_PEER_JOINED || ev.kind == BA_FARM_EVENT_PEER_STATE_CHANGED);

  BaFarmPeer *peers = NULL;
  size_t peer_count = 0;
  CHECK(ba_farm_peers(attached, &peers, &peer_count));
  assert(peer_count == 3);
  CHECK(ba_farm_peers_free(peers, peer_count));

  /* Multi-MB raw BLAKE3 CAS staging across QUIC mesh (6 MiB + 19 bytes). */
  const size_t blob_len = 6u * 1024u * 1024u + 19u;
  uint8_t *blob = (uint8_t *)malloc(blob_len);
  assert(blob != NULL);
  for (size_t i = 0; i < blob_len; ++i) {
    blob[i] = (uint8_t)((i * 97u + 31u) & 0xffu);
  }
  BaHash32 hash;
  CHECK(ba_farm_cas_put(home, blob, blob_len, &hash));
  uint32_t present = 0;
  CHECK(ba_farm_cas_has(worker1, &hash, &present));
  assert(present == 1);

  BaBytes fetched = {NULL, 0, 0};
  CHECK(ba_farm_cas_get(worker2, &hash, &fetched));
  assert(fetched.len == blob_len);
  assert(memcmp(fetched.data, blob, blob_len) == 0);
  CHECK(ba_bytes_free(&fetched));
  assert(fetched.data == NULL && fetched.len == 0);
  free(blob);

  if (worker_bin != NULL) {
    BaScene scene = 0;
    uint32_t mesh_id = 0;
    const float vertices[] = {-1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const uint32_t faces[] = {0, 1, 2};
    CHECK(ba_scene_new(&scene));
    CHECK(ba_scene_add_mesh(scene, "C11Tri", vertices, 3, faces, 1, &mesh_id));
    CHECK(ba_scene_export_bsg1(scene, "c11_farm.bsg", "c11_farm.bin", 64, 64, 4));
    CHECK(ba_scene_free(scene));

    const int32_t seq_frames[3] = {1, 5, 9};
    BaFarmSceneDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.bsg_descriptor_path = "c11_farm.bsg";
    desc.bsg_arena_path = "c11_farm.bin";
    desc.frames = seq_frames;
    desc.frame_count = 3;
    desc.width = 64;
    desc.height = 64;
    desc.samples = 4;
    desc.device = BA_FARM_DEVICE_CPU;
    desc.output_format = BA_FARM_OUTPUT_PNG;

    BaFarmJob job = 0;
    CHECK(ba_farm_submit_scene(home, &desc, &job));

    struct FrameProgress prog;
    memset(&prog, 0, sizeof(prog));
    BaFarmJobStatus st;
    memset(&st, 0, sizeof(st));
    CHECK(ba_farm_job_wait(home, job, 60000, on_frame_verified, &prog, &st));
    assert(st.state == BA_FARM_JOB_COMPLETED);
    assert(st.verified_frames == 3);
    assert(prog.count == 3);

    for (size_t i = 0; i < 3; ++i) {
      BaBytes frame_png = {NULL, 0, 0};
      CHECK(ba_farm_job_read_frame(home, job, seq_frames[i], &frame_png));
      assert(frame_png.len > 64);
      assert(frame_png.data[0] == 0x89 && frame_png.data[1] == 'P' &&
             frame_png.data[2] == 'N' && frame_png.data[3] == 'G');
      CHECK(ba_bytes_free(&frame_png));
    }
  }

  CHECK(ba_farm_watch_close(watch));
  CHECK(ba_farm_endpoint_info_free(&info));
  CHECK(ba_farm_free(attached));
  CHECK(ba_farm_shutdown(worker2));
  CHECK(ba_farm_free(worker2));
  CHECK(ba_farm_shutdown(worker1));
  CHECK(ba_farm_free(worker1));
  CHECK(ba_farm_shutdown(home));
  CHECK(ba_farm_free(home));
  assert(ba_farm_free(home) == BA_INVALID_HANDLE);

  puts("ba-ffi C11 farm smoke passed");
  return 0;
}