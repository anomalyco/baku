# Native rig playback

`ba-anim` consumes SDNA snapshots from `ba-blend`. No Blender session is
needed to bind a rig, sample an action, run IK or prepare skinning inputs.
`ba-geonodes-gpu::AnimatedRig` owns the dynamic palettes and reuses one
prepared deformation graph per mesh.

```rust,ignore
let file = ba_blend::Blend::parse(&bytes)?;
let rig = ba_anim::rig::Rig::read(&file, "Rig", &["Body", "Coat"])?;
let engine = ba_geonodes_gpu::Engine::gpu()?;
let mut player = ba_geonodes_gpu::AnimatedRig::prepare(&engine, rig)?;
for time in [1., 30., 60., 90., 120.] {
    let (frame, meshes) = player.evaluate(time)?;
    // frame.world * frame.bones[i] is the world transform of bone i.
    // Consume meshes on this queue before the next evaluation reuses them.
}
engine.wait()?;
```

The file's rest matrices, pose matrices and mesh-space skinning matrices
are different quantities. Pose solving uses armature space. The LBS palette for
mesh `M`, armature `A`, rest matrix `R` and solved pose `P` is
`inverse(M) * A * P * inverse(R) * inverse(A) * M`. `glam` matrices use
columns; quaternion RNA indices are WXYZ. DQS blends in armature space
before converting the result back to mesh space. `ShapeKeys` drive relative
deltas or absolute interpolation coefficients. Deformation computes shape
and skin in one position kernel, then face and vertex normals from the
result. The CPU backend can evaluate the same inputs without a GPU.

Segmented bones use automatic connected handles, default ease and
straight mapping at bind time. Custom handles and remapping after
shape or object motion are outside this adapter.

The evaluator targets vertex-group armature deformation. A modifier
stack that creates geometry must supply its resulting topology and weights
to the deformation stage. Envelope-only deformation, masks on the
armature modifier, overlapping IK chains and cross-armature bone targets
are outside the `Rig` adapter's scope. It does not execute embedded code.

The action evaluator supports keyframe layers, clip strips and cycles.
NLA transitions, meta strips, strip-local animated time, and other
F-modifiers require additional evaluation. Simple expression drivers
read custom properties at bind time; transform-based variables are not
evaluated. The IK solver supports position targets, without stiffness,
stretch or joint limits. Override resolution uses persisted local data
and references, not a rebase against changes in the master file.

## Gates

```sh
cargo tree --locked --target all -p ba-anim -p ba-blend -p ba-geonodes-gpu
cargo clippy --locked --all-targets -p ba-anim -p ba-blend -p ba-geonodes-gpu -- -D warnings
cargo test --locked -p ba-anim -p ba-blend -p ba-geonodes-gpu
cargo test --manifest-path tear/Cargo.toml --test pbt_native_rigs
```

See [`rig_oracle`](../ba-geonodes-gpu/examples/rig_oracle/) for independent
Blender measurements.
