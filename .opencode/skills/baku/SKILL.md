---
name: baku
description: Native agent-first 3D engine. Use `ba run` (Blood 0.0.23) for linked masters, multi-camera continuity, warm incremental workbench blocking, PBR/MatGraph, animation, GPU physics, Cycles rendering, baking, and `ba edit` for video, sheets, and audio.
---

# Baku

Author 3D scenes in Blood 0.0.23 with `use baku;` (Z-up, meters, XYZ Euler radians, scene-linear RGB via `baku.srgb`). `ba run` caches compiles, rolls back atomically on error, runs inline QA, and enables OIDN. For Blood syntax, run `blood guide` or load the `blood` skill.

## Core Workflows

1. **Warm Live-Session Loop:** Build or open once into `--session NAME`, iterate in place with tiny stdin edits via `ba run -` + `--preset workbench`, then save and render finals in Cycles.
2. **Reusable Linked Masters (`s.link_asset`):** Author shared assets once in `assets/<name>.blend`; link with `s.link_asset("assets/hero.blend", "Hero", true)?` for editable local overrides of the full hierarchy/collection; master edits propagate on reopen.
3. **One Continuous Scene per Beat (`s.shot`):** Keep connected cuts on one timeline and switch angles with `s.shot(baku.Shot { frame, name, camera })?` (dedicated camera per cut; `.glide()` for smooth motion).
4. **Built-in GPU Physics, `ba edit` & Farm:** `s.snow()` + `s.snow_look()`, `s.liquid(baku.Fluid { look: baku.liquid(.Water|.ArterialBlood|...), ... })` (`material: .None` for Beer-Lambert optics), `s.couple_snow_liquid(true)`, `o.hair`, `o.cloth`/`s.wardrobe`, `o.soft_body`, `ba edit` (`--project .`), and `ba farm` / `ba worker`.

## Cloud Farm & Extensions

- **URL extensions (fetch once, compile once, P2P fan-out):** `ba run --cloud-only --ext-source <id>=https://.../ext.tar.zst#sha256=<64hex>` or register once with `ba farm ext add <id> --source https://... [--sha256 <64hex>] [--blake3 <64hex>]`. Supports `.baext`, `.tar`, `.tar.gz`, `.tar.zst`, `.git`, `<id>@<target>=...`, `#sha256=`/`#blake3=`, and `$BAKU_EXT_REGISTRY_URL`. One worker pod per target triple downloads and verifies it (0 bytes through Home), compiles it natively with Blood when source-only, and fans it out to sibling pods via P2P.
- **Local extensions & shared assets:** local `--ext-source` directories and shared project assets in `ba run --cloud-only` are chunked on file boundaries and uploaded at most once from Home; parallel or subsequent shots (including separate `--session s1` / `--session s2`) pull cached BLAKE3 chunks pod-to-pod via P2P.
- **Keep the default shared `BAKU_RUNTIME_DIR`** across sessions so they share the singleton Home broker, remote extension cache, and pod-to-pod CAS pool.
- **Multi-cluster locality & hierarchical fan-out:** set `BAKU_CLUSTER_ID` (e.g. `lan`, `cloud:runpod:us-east`, `cloud:voyager:eu-west`, or `BAKU_CLOUD_PROVIDER` + `BAKU_CLOUD_REGION`) or `"cluster_id"` in `farm-policy.json`; peers fan out intra-cluster first, then DC-to-DC via one gateway per cluster, with at most one upload from Home's WAN.
- **Dynamic CAS budget:** workers size their chunk cache to `min(70% of available disk, disk - 4 GiB headroom)` with no fixed 32 GiB cap; override with `cache_budget_gb` in `farm-policy.json` or `BAKU_FARM_CACHE_GB`.

## Quick Start (Warm Incremental Loop)

```sh
# 1. Build once (or open: ba --session s01 session.open --path shot.blend)
cat <<'EOF' > build.blood
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.08, 0.11, 0.16)?
    let hero = s.link_asset("assets/hero.blend", "Hero", true)?
    let _ = hero[0].key_loc(0u32, -1.0, 0.0, 0.5)?.key_loc(24u32, 1.4, 0.0, 0.5)?
    let _ = s.light(baku.area(140.0, 1.4).at(-1.6, -1.5, 2.4).look_at(0.0, 0.0, 0.5))?.hide_from_camera()?
    s.shot(baku.Shot { frame: 0u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5) })?
    s.shot(baku.Shot { frame: 12u32, name: "Close", camera: baku.camera(75.0).at(1.2, -2.6, 1.0).look_at(0.2, 0.0, 0.5) })?
    s.lint()?
}
EOF
ba run build.blood --session s01 --preset workbench --render block.png

# 2. Iterate in place (< 0.5 s) — mutate only what changed on the open session
ba run - --session s01 --preset workbench --render check.png <<'EOF'
use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("Hero")?.at(0.2, 0.0, 0.5)?
    s.shot(baku.Shot { frame: 12u32, name: "Close", camera: baku.camera(65.0).at(1.0, -2.4, 1.1).look_at(0.2, 0.0, 0.5) })?
}
EOF

# 3. Save & render Cycles final once locked, then shut down
ba --session s01 session.save --path shot.blend
ba --session s01 render.frame --device GPU --samples 128 --path final.png
ba --session s01 session.shutdown
```

## Key Conventions & Discovery

- **In-place lookups & chaining:** `s.object(name)?`, `s.find_material(name)?`, `s.find_light(name)?`. Bind unused handles with `let _ = ...`; end builds with `s.lint()?`.
- **Render & color:** `s.render_settings(baku.RenderSettings { max_bounces: 64, glossy_bounces: 48 })?` (or `Film.settings`); `s.color_config(baku.ColorConfig { view_transform: "Standard", curves: .Some(baku.CurveMapping { tone: "FILMLIKE", combined: [...] }) })?`; `.hide_from_camera()` on frame-crossing lights.
- **SDK:** `s.sphere(name, r, n)`; `s.render_exr(film, frame, baku.ExrOptions { denoise: true }, "out.exr")?`; `m.graph()` and `g.bsdf()` are infallible; `g.node`, `g.noise`, `.float`, `.vec`, `.input` fail with `BaError` (`?`). Full signatures: `references/*.md`, `bindings/blood/*.blood`.
- **Guides:** Run `ba guide` for the section & extension index, `ba guide <section>` (`run`, `edit`, `shape`, `materials`, `shaders`, `bake`, `assets`, `snow`, `fluid`, `rig`, `scene`, `qa`, `farm`, `all`), `ba guide <ext-id> [topic]`, `ba commands`, `ba search <q>`, or `ba describe <cmd> [--full]`.
