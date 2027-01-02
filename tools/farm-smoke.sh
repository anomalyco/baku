#!/usr/bin/env bash
# Linux CPU integration: real CLI, two paired identities, QUIC, bwrap and
# Cycles. The only scene editing is a local Baku command on the home session.
# Usage: tools/farm-smoke.sh target/release [--stress]
set -euo pipefail
umask 077
bin=$(realpath "${1:-target/release}")
[[ -x "$bin/ba" ]]
mkdir -p target
t=$(mktemp -d "$PWD/target/fm.XXXXXX")
unset BAKU_CONFIG BAKU_TOKEN BAKU_SESSION BAKU_SOCKET BAKU_REQUIRE_CHECKPOINT
export BAKU_GPU=0 BAKU_CYCLES_DEVICE=CPU CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export BAKU_DAEMON_BIN="$bin/ba" BAKU_TASKS=false
for node in h a b; do
    mkdir -p "$t/$node/c/baku" "$t/$node/r" "$t/$node/tmp" "$t/$node/s"
    printf '%s\n' '{"loopback":true}' >"$t/$node/c/baku/farm-policy.json"
done
at() (
    local base="$t/$1"; shift
    export HOME="$base" TMPDIR="$base/tmp" XDG_CONFIG_HOME="$base/c" XDG_CACHE_HOME="$base/cache"
    export BAKU_RUNTIME_DIR="$base/r" BAKU_STATE_DIR="$base/s" BAKU_GPU_SLOT_PREFIX="$base/locks/gpu"
    "$@"
)
home() { at h "$bin/ba" --session film "$@"; }
status() { at h "$bin/ba" status; }
cleanup() {
    local rc=$?
    set +e
    home --no-start session.shutdown >/dev/null 2>&1
    local id w
    id=$(jq -r .self_id "$t/h/c/baku/workers.json" 2>/dev/null)
    for w in a b; do
        if [[ -n "$id" ]]; then
            at "$w" "$bin/ba" worker revoke "$id" >/dev/null 2>&1
        fi
        if [[ -f "$t/$w/c/baku/workers.json" ]]; then
            home worker revoke "$(jq -r .self_id "$t/$w/c/baku/workers.json")" >/dev/null 2>&1
        fi
    done
    if (( rc == 0 )); then rm -rf "$t"; else echo "isolated failure root: $t" >&2; fi
}
trap cleanup EXIT
wait_status() {
    local filter=$1
    for ((i=0;i<300;i++)); do
        if status >"$t/status" && jq -e "$filter" "$t/status" >/dev/null; then return; fi
        sleep .1
    done
    cat "$t/status" >&2
    return 1
}
home session.reset --width 256 --height 144 >/dev/null
# The standard Baku scene editor is not installed in the render child.
home script.run --json '{"code":"const sc=C.scene; sc.render.engine=\"CYCLES\"; sc.cycles.device=\"CPU\"; sc.cycles.use_denoising=false; sc.render.dither_intensity=0; const cam=D.objects.new(\"Cam\", D.cameras.new(\"Cam\")); sc.collection.objects.link(cam); cam.location=[4,-4,3]; cam.rotation_euler=Vector([0,0,0]).sub(cam.location).to_track_quat(\"-Z\",\"Y\").to_euler(); sc.camera=cam; await bpy.ops.mesh.primitive_cube_add({size:1.4}); const l=D.objects.new(\"Key\", D.lights.new(\"Key\", \"POINT\")); sc.collection.objects.link(l); l.data.energy=800; l.location=[3,-2,4]; return true;"}' >/dev/null
for w in a b; do
    id=$(at "$w" "$bin/ba" daemon serve --farm-admin id)
    [[ ${#id} == 64 ]]
    home worker host "$id" | at "$w" "$bin/ba" worker join -
done
wait_status '[.farm.workers[] | select(.state=="idle")]|length==3'
jq -c '{role:.farm.role, workers:[.farm.workers[]|{state,path,rtt_ms}]}' "$t/status"
ffmpeg -loglevel error -nostdin -f lavfi -i 'sine=frequency=440:sample_rate=48000:duration=0.5' -threads 1 "$t/audio.wav"
for pass in cold warm; do
    home render.sequence --json "{\"width\":256,\"height\":144,\"samples\":8,\"frame_start\":1,\"frame_end\":24,\"chunk_size\":2,\"encode_mp4\":\"review.mp4\",\"audio\":\"$t/audio.wav\",\"out_dir\":\"$t/$pass\"}" >"$t/$pass.json"
    jq -c '(.result//.)|{warnings,frames_rendered,resolution,device,elapsed_ms}' "$t/$pass.json"
    wait_status '.farm.jobs[0].verified==24 and .farm.jobs[0].stage=="complete" and (.farm.jobs|length)>='$(if [[ $pass == cold ]]; then echo 1; else echo 2; fi)
    jq -c '.farm.jobs[0]' "$t/status"
    jq -e '.farm.jobs[0] | .home_frames>0 and .home_frames<24 and (.lanes|length)==2 and .retries==0' "$t/status" >/dev/null
    if [[ $pass == warm ]]; then
        jq -e '.farm.jobs[0].cache_hit_bytes>0' "$t/status" >/dev/null
    fi
    for n in $(seq -w 1 24); do [[ -s "$t/$pass/frame_00$n.png" ]]; done
    [[ -s "$t/$pass/review.mp4" ]]
    [[ $(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$t/$pass/review.mp4") == 24 ]]
    [[ $(ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$t/$pass/review.mp4") == aac ]]
done
home render.contact_sheet --json "{\"frames\":[1,3,5,7,9,11,13,15,17,19,21,23],\"tile_width\":256,\"tile_height\":144,\"samples\":8,\"preset\":\"scene\",\"path\":\"$t/sheet.png\"}" >"$t/sheet.json"
wait_status '.farm.jobs[0].verified==12 and .farm.jobs[0].stage=="complete"'
jq -e '.farm.jobs[0] | .home_frames>0 and .home_frames<12 and .retries==0' "$t/status"
jq -c '.farm.jobs[0]' "$t/status"
echo 'CPU distributed sequence + sheet: PASS'
if [[ ${2:-} == --stress ]]; then
    # The same shared demand lock is held by interactive CPU renders.
    peer=$(jq -r .self_id "$t/a/c/baku/workers.json")
    exec 8<>"$t/a/r/farm/foreground"
    flock -s 8
    wait_status ".farm.workers | any(.id==\"$peer\" and .state==\"yielded\" and .reason==\"local_priority\")"
    flock -u 8
    exec 8>&-
    wait_status '[.farm.workers[] | select(.state=="idle")]|length==3'

    # Kill only the broker holding this trial's private lock, *after* the
    # isolated Blender child has received a lease and its immutable input.
    job=$(home render.sequence --json "{\"width\":256,\"height\":144,\"samples\":16,\"frame_start\":1,\"frame_end\":24,\"chunk_size\":2,\"out_dir\":\"$t/retry\",\"background\":true}" | jq -er '(.result//.).job_id')
    for ((i=0;i<500;i++)); do
        if compgen -G "$t/a/s/farm/render-*/scene.blend" >/dev/null; then break; fi
        sleep .02
    done
    compgen -G "$t/a/s/farm/render-*/scene.blend" >/dev/null
    pid=$(fuser "$t/a/r/farm/broker.lock" 2>/dev/null | xargs)
    [[ $pid =~ ^[0-9]+$ && $(readlink "/proc/$pid/exe") == "$bin/ba" ]]
    grep -aq -- '--farm-worker' "/proc/$pid/cmdline"
    kill -KILL "$pid"
    home job.wait --job_id "$job" --timeout_ms 120000 >"$t/retry.json"
    jq -e '.state=="succeeded"' "$t/retry.json" >/dev/null
    wait_status ".farm.jobs | any(.job==\"$job\" and .verified==24 and .retries>=1)"
    jq -c '.farm.jobs[0] | {stage,verified,total,retries}' "$t/status"
    for n in $(seq -w 1 24); do [[ -s "$t/retry/frame_00$n.png" ]]; done
    at a "$bin/ba" worker join </dev/null
    wait_status '[.farm.workers[] | select(.state=="idle")]|length==3'

    mkdir "$t/cancel"
    echo previous >"$t/cancel/frame_0001.png"
    job=$(home render.sequence --json "{\"width\":640,\"height\":360,\"samples\":48,\"frame_start\":1,\"frame_end\":80,\"chunk_size\":2,\"out_dir\":\"$t/cancel\",\"background\":true,\"encode_mp4\":\"cancelled.mp4\"}" | jq -er '(.result//.).job_id')
    wait_status ".farm.jobs[0].job==\"$job\" and (.farm.workers|any(.id!=\"home\" and .state==\"rendering\"))"
    home job.cancel --job_id "$job" >/dev/null
    home job.wait --job_id "$job" --timeout_ms 60000 >"$t/cancel.json"
    jq -e '.state=="cancelled"' "$t/cancel.json" >/dev/null
    [[ $(cat "$t/cancel/frame_0001.png") == previous && ! -e "$t/cancel/frame_0002.png" && ! -e "$t/cancel/cancelled.mp4" ]]
    wait_status '[.farm.workers[] | select(.state=="idle")]|length==3'
    home worker revoke "$peer" >/dev/null
    wait_status ".farm.workers | all(.id!=\"$peer\")"
    home script.run --json "{\"code\":\"D.images.load(params.path); return true;\",\"params\":{\"path\":\"$t/cold/frame_0001.png\"}}" >/dev/null
    home render.sequence --json "{\"width\":256,\"height\":144,\"samples\":1,\"frame_start\":1,\"frame_end\":3,\"out_dir\":\"$t/local\"}" >"$t/local.json"
    jq -e '(.result//.)|.frames_rendered==3 and (.warnings|tostring|contains("asset_outside_root"))' "$t/local.json" >/dev/null
    wait_status '.farm.reason=="asset_outside_root"'
    echo 'local priority, SIGKILL retry, resume, cancel and revoke: PASS'
fi
