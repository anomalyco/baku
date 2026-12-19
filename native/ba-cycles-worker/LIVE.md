# Progressive worker protocol

Run `ba-cycles-worker --serve stdio --device OPTIX` from the same package as
the one-shot worker. `CPU` (Embree) and `METAL` are also accepted. This is
a local, trusted parent/child protocol. Keep stdin open, read stdout
continuously and use stderr for diagnostics. No daemon or MCP changes.

Send one JSON object per line (at most 16,382 bytes before LF):

```json
{"revision":1,"bsg_path":"/work/scene.bsg","arena_path":"/work/scene.bin","width":1280,"height":720,"progressive_samples":[1,4,16,64],"denoise_start_sample":1,"cancel_previous":true}
```

* Both paths refer to the same immutable BSG1 snapshot. Unix also accepts
  `fd:N` for an inherited regular file or memfd. The descriptor's revision
  must match. Use monotonically increasing unsigned 64-bit revisions.
  Don't overwrite an input while the worker could be reading it.
* Dimensions override the snapshot, including the camera's aspect ratio
  (1–16,384 each; at most 16,777,216 pixels). Supply 1–64 strictly
  increasing sample counts in 1–65,536. The last count sets the length of
  the blue-noise sequence. One full-resolution accumulation grows across
  milestones, including non-power-of-two counts.
* From `denoise_start_sample` onward (0 disables denoised output), previews
  show OptiX denoising on NVIDIA, CPU OIDN otherwise. The last frame uses
  the unfiltered Combined pass for one-shot parity. `--oidn` requests CPU
  OIDN throughout, including the last frame. The worker keeps both passes;
  Cycles may run its end-of-subset denoiser even for a raw publication.
* `cancel_previous` must be true. There's one replaceable pending request.
  The worker drops superseded outputs and interrupts active work. A frame
  already in the pipe can predate your write; discard notifications below
  your latest revision. EOF drains the last request and exits. Invalid
  control messages are fatal. On a render or snapshot error, close stdin
  after the `error` notification and restart the process.

Each stdout line announces a committed frame. `shm_path` is one of two
worker-owned mapped files (`/dev/shm` on Linux, temporary file on macOS
and Windows). Open read-only. On Windows allow shared access and deletion.
Resize replaces files; old mappings remain valid but no longer advance.
Files are removed on clean exit. `frame_seq` starts at one and increases
across revisions. `elapsed_ms` starts on receipt of the control line.

| Byte offset | Little-endian value |
|---:|---|
| 0 | `frame_seq` u64, zero during overwrite |
| 8 | `revision` u64 |
| 16 | `samples_done` u32 |
| 20, 24 | `width`, `height` u32 |
| 28 | `denoised` u32 (0/1) |
| 32 | `elapsed_ms` f64 |
| 40 | 24 reserved bytes |
| 64 | top-to-bottom straight-alpha sRGB AgX RGBA8 |
| 64 + 4 × width × height | top-to-bottom associated scene-linear RGBA float32 |

Acquire-load the aligned sequence, copy the frame, issue a read fence,
and re-read the sequence. Both values must equal the notification; skip
overwritten or retired slots. Don't hold pointers for later asynchronous
use. There is no per-reader queue or acknowledgement.

`camera`, `objects`, `meshes`, `shaders` count worker sync operations.
`blas_builds`, `tlas_builds`, `tlas_refits`, `vertex_bytes` instrument the
pinned OptiX build and packed vertex paths. Fixed-layout position edits
can update a subrange; topology changes can require repacking shared
buffers or rebuilding BVHs with changed primitive offsets. Shader nodes
are reused; Cycles owns compilation and packing of the common SVM table.
