# Rig differential oracle

From the workspace root, use a new output directory and a dedicated
`ba 0.0.0-dev-77` session. Capture reads the evaluated pose matrices
(armature space, column major) and mesh positions (mesh local space).
The production `.blend` is opened read-only. The optional `armature_only`
flag isolates the deformation stage by temporarily disabling unrelated
modifiers, including geometry nodes that change vertex count. It restores
those flags and the frame before writing the reference.

```sh
out=$(mktemp -d)
src="$HOME/work/diorama-detail-pass/assets/team/ryan.blend"
ba --session rig-reference session.open --path "$src" --read_only true
ba --session rig-reference script.run --root "$out" \
  --path "$PWD/crates/ba-geonodes-gpu/examples/rig_oracle/capture.js" \
  --params '{"rig":"ryan_rig","out":"ref.json","armature_only":true}'
ba --session rig-reference session.shutdown
cargo build --release --locked -p ba-geonodes-gpu --example rig_oracle
target/release/examples/rig_oracle "$src" "$out/ref.json"
```

Repeat for `luke` or `jay` with the corresponding object name. The source
character files store a posed rig with muted NLA tracks: five frames check
that the result stays stable. The animated playback fixture tests motion.
The executable requires frames 1, 30, 60, 90 and 120. It rejects nonfinite
values and fails if either the largest absolute bone matrix component
difference or largest Euclidean vertex distance is at least `1e-4`.
Set `RIG_VERBOSE=1` to print individual out-of-tolerance matrices.

For throughput, pass `FILE --bench RIG MESH...`. The timer starts after
binding and a warm-up frame, and includes all 120 pose evaluations,
shape coefficients, palette updates, GPU deformation, normals and a
final queue fence. The Linux `VmHWM` includes setup. Measure in a separate
process from the differential run so the reference JSON and per-frame
downloads do not inflate the playback high-water mark.

## Animated fixture

The generator creates 60 bones (two pole-target IK chains and two hand
constraints), 50,000 vertices, 49,551 quads, 8 animated relative shape keys
and 120 dense samples. Generate and capture once; reopen in a fresh daemon
to separate playback RSS from fixture construction and serialization.

```sh
scripts="$PWD/crates/ba-geonodes-gpu/examples/rig_oracle"
out=$(mktemp -d)
ba --session rig-build session.reset
ba --session rig-build script.run --root "$out" --path "$scripts/build_stress.js" \
  --params "{\"savePath\":\"$out/stress.blend\"}"
ba --session rig-build session.shutdown
ba --session rig-capture session.open --path "$out/stress.blend" --read_only true
ba --session rig-capture script.run --root "$out" --path "$scripts/capture.js" \
  --params '{"rig":"Armature","out":"stress.json"}'
ba --session rig-capture session.shutdown
target/release/examples/rig_oracle "$out/stress.blend" "$out/stress.json"

ba --session rig-timing session.open --path "$out/stress.blend" --read_only true
pid=$(ba --session rig-timing session.info | python3 -c 'import sys,json;print(json.load(sys.stdin)["pid"])')
for i in 1 2 3 4 5; do
  ba --session rig-timing script.run --root "$out" --path "$scripts/benchmark.js" \
    --params '{"mesh":"StressMesh"}'
done
grep VmHWM "/proc/$pid/status"
ba --session rig-timing session.shutdown
target/release/examples/rig_oracle "$out/stress.blend" --bench Armature StressMesh
```

Use the median of five warm runs. The reference timer measures `frame_set`
plus an evaluated mesh access inside the daemon; it excludes CLI startup,
session opening, JSON serialization and restore. Native playback submits
the complete deformation and normal passes and waits for completion at the
end, without mapping per-frame vertex data. These are end-to-end playback
paths, not a kernel-to-kernel comparison. RSS is process memory, not VRAM.

## Validation run (Linux, GeForce RTX 5090, dev-77 / 69626e6)

Largest errors over frames 1, 30, 60, 90 and 120. Each production file has
47 bones and the same controller pose. Every mesh with a matching armature
modifier is included, with the modifier isolation described above.

| Source | Meshes | Vertices per sample | Max position distance | Max bone component |
| --- | ---: | ---: | ---: | ---: |
| Ryan | 10 | 6,280 | 0.000000324 | 0.000000536 |
| Luke | 10 | 5,992 | 0.000000324 | 0.000000536 |
| Jay | 8 | 3,976 | 0.000000324 | 0.000000536 |
| Animated fixture | 1 | 50,000 | 0.000011150 | 0.000029147 |

| 120-frame playback | Elapsed samples (ms) | Median | Peak RSS (KiB) |
| --- | --- | ---: | ---: |
| dev-77 | 77, 72, 92, 70, 63 | 72 ms | 385,708 |
| Native GPU | 2.727, 3.075, 2.647, 3.132, 4.403 | 3.075 ms | 203,400 |

On this fixture the ratio of medians is 23.41× and peak RSS is 47.3% lower.

### Extra production motion check

For a moving comparison as well as the original saved poses, copy each asset
to the scratch directory first. Use `sign=1` for Ryan and `-1` for Luke.

```sh
cp "$src" "$out/input.blend"
ba --session rig-motion session.open --path "$out/input.blend"
ba --session rig-motion script.run --root "$out" --path "$scripts/motion.js" \
  --params "{\"rig\":\"ryan_rig\",\"sign\":1,\"out\":\"$out/moving.blend\"}"
ba --session rig-motion session.shutdown
```

Capture `moving.blend` in a fresh read-only session using the same procedure
as above. This adds root translation, root rotation and neck rotation keys
at frames 1, 23, 47, 83 and 120. Intermediate samples exercise Bezier
interpolation and connected B-Bone handles. The maximum (vertex, bone)
errors were `(5.17e-7, 8.34e-7)` for Ryan and `(4.78e-7, 1.073e-6)` for Luke.
