/* A hot-loaded program, as `ba run` compiles one from Blood. The first run in a
 * session binds an actor and keys a float, a quaternion and a clip; every run
 * then checks what each frame shows. The float jumps at frame 4. */
#include "baku.h"

#define TRY(call) do { const BaStatus st = (call); if (st != BA_OK) return st; } while (0)

int32_t ba_blood_entry(const BaHostApi *h, uint64_t s) {
    uint32_t id = 0;
    if (h->actor_part(s, "Leaner", "Body", &id) != BA_OK) {
        const float sway_frames[2] = {1, 4}, turn_frames[2] = {1, 6}, wave_frames[2] = {1, 5};
        const float sway[8] = {-1, 0, 0, 0, 1, 0, 0, 0};
        const float turn[8] = {0, 0, 0, 1, 0, 0, 0.17364818f, 0.98480775f};
        const float wave[8] = {0, 1, 0, 0, 0, 1, 0, 0};
        const uint32_t clips[2] = {2, 3};
        const BaCamera camera = {.eye = {0, -7, 1}, .target = {0, 0, 0}, .lens_mm = 45,
                                 .focus_m = 7, .fstop = 22};
        TRY(h->scene_sky(s, 0.9f, 0.9f, 0.9f));
        TRY(h->scene_shot(s, 1, "Lean", &camera));
        TRY(h->actor_bind(s, "Leaner", "baku.test_actor.eval", NULL, 0, &id));
        TRY(h->actor_channel_keys(s, "Leaner", "sway", BA_CHANNEL_KIND_FLOAT, sway_frames, sway,
                                  NULL, 2, 2));
        TRY(h->actor_channel_keys(s, "Leaner", "turn", BA_CHANNEL_KIND_QUAT, turn_frames, turn,
                                  NULL, 2, 1));
        TRY(h->actor_channel_keys(s, "Leaner", "wave", BA_CHANNEL_KIND_CLIP, wave_frames, wave,
                                  clips, 2, 2));
    }
    for (uint32_t frame = 1; frame <= 6; ++frame) {
        BaBounds box;
        BaChannelValue value;
        TRY(h->scene_frame(s, frame));
        TRY(h->actor_part(s, "Leaner", "Body", &id));
        TRY(h->object_bounds(s, id, 1, &box));
        const float lean = box.min[0] + box.max[0];
        if (frame < 4 ? lean > -0.2f : lean < 0.2f) return 1000 + (int32_t)frame;
        TRY(h->actor_channel_get(s, "Leaner", "turn", (float)frame, &value));
        if ((frame == 1) != (value.v[2] == 0.0f)) return 2000 + (int32_t)frame;
        TRY(h->actor_channel_get(s, "Leaner", "wave", (float)frame, &value));
        if (value.id != (frame < 5 ? 2u : 3u)) return 3000 + (int32_t)frame;
    }
    return h->scene_frame(s, 1);
}
