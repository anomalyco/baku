# Agent-usage evaluation

How fresh agents that had never seen Baku used it, measured over five rounds. Between rounds, the descriptions, errors and behaviours that caused mistakes were fixed. Raw data stays outside the repo (`~/work/ba-r2-eval/` on the evaluation machine): per-run event logs, extracted calls, judge output and the scripts.

## Setup

- **Agents:** `opencode run --standalone --format json` with a clean config (only the model provider plugin: no skills, memory plugins or project instructions that mention Baku). One fresh session per run, in its own work directory with copies of the fixtures, its own Baku session and its own config file.
- **Models:** `opencode/deepseek-v4.1-flash`, `claude-agent/claude-opus-5-5`, `claude-agent/claude-fable-5-2`.
- **Front doors** (each run gets exactly one):
  - **CLI:** shell plus file read/write. The prompt points to `ba --help`, `ba describe`, `ba search` and `docs/AGENT_GUIDE.md`, and forbids reading the source.
  - **MCP direct:** only `ba mcp` as an MCP server with its tools listed up front (`--no-output-schema` from round 3). No shell, no file tools, no AGENT_GUIDE.
  - **MCP code mode** (from round 3; the recommended front door): the same server through OpenCode code mode. Tools are not listed; the agent finds them with `search()` and calls `tools.ba.*` from JavaScript. No shell, no file tools, no AGENT_GUIDE.
- **GPU:** every session ran with `BAKU_GPU=1` behind the built-in GPU admission (2 slots, 4000 MiB free VRAM). In round 2 the card was mostly held by an unrelated process, which shows up as GPU waits.

## Tasks

Fixtures: `shots.blend` (three cameras, an animated ball, no markers), `driver.blend` (a driver variable pointing at a misspelled property), `cutoff.blend` (a camera that crops two objects), `longrender.blend` (Cycles, 512 samples). Task wording never names commands.

| # | Task |
|---|---|
| T1 | Build a small scene from scratch (ground, red cube, sphere, sun, camera) and save it. |
| T2 | Aim the camera so both objects are fully in frame and span about 60% of its width; report their screen bounds. |
| T3 | Find and fix the invalid driver (keep it), confirm it is valid. |
| T4 | Set the timeline up for a cut list (three shots, three cameras) and verify the shot list. |
| T5 | Make one preview image with one tile per shot. |
| T6 | Which objects does the camera crop, on which edges, and how much of each is visible? |
| T7 | Start a long render, don't wait idle for it, do T8 and T9, then confirm it finished. |
| T8 | Record the state, move and rename objects, report exactly what changed, restore. |
| T9 | Add a floating cube, make it rest on another, check overlaps with numbers. |
| T10 | (from round 3) For every shot, make the ball fully in frame and at least 25% of frame height at the shot's first and last frame; fix only failing cameras, keep their direction; prove it. |

## Scoring

- **Deterministic, from the event logs:** tool calls, ba commands issued inside code-mode scripts, `python.exec`/`python.run_file` calls, validation errors, sleep calls, whether `job.wait` was used, and prompt tokens per model step.
- **Judge:** one `claude-opus-5-5` pass per run over the full call log and final answer. It scores each task and lists every misuse (wrong command, Python where a command exists, misread description, wrong params, sleep or polling, unclear error, ba bug, search miss), marking whether ba or the agent caused it.
- **Caveats:**
  - **Small sample:** one run per model and front door per round.
  - **Judge noise:** the judge is a model; treat counts as ±1–2 per run. Round 1's judge saw one run's prompt for all runs.
  - **Scope:** rounds 1–2 have 9 tasks, rounds 3–5 have 10.
  - **First-step prompt** includes the harness's own system prompt, which differs per front door and provider, so compare it within a front door.

## What changed between rounds

| After round | Fixes (commits on main) |
|---|---|
| 1 | Driver variables and targets in `scene.object_inspect`, the broken target in `scene.validate`, `rna.get/set` on driver paths with a repair hint (c3f3fd9). `ba mcp` honours `BAKU_GPU`, GPU-free hints lead with a per-call retry, `job.wait` over `job.status`, a camera override on renders, near-plane projection, effective render settings (46ee897). MCP tool list cut from ~80k to ~20k tokens and made valid JSON Schema 2020-12 (e7f2fab, 5bafff7). |
| 2 | Renames in snapshot diffs (b03b259). `rna.set` type errors with paste-ready params, driver fix values (f3bdd64). Bounded GPU wait, OOM hints, `camera.fit fill_axis` (87464aa). `include_children` and `ignore_same_hierarchy` (5b243c5). |
| Item 8 (code mode) | Typed results and `outputSchema`, structured errors and one error table (bf8d2c2, faf3ca0). One canonical name per concept with hidden deprecated aliases (b3552de…4fe1e8b, fe1bee0, 10b695b, 3758191). MCP over HTTP with per-client sessions (1ff6cc3, 67d07a5). Code-mode guide with a tested example (9d5946b). |
| 3 | `camera.fit` across frames and `exact`; projection follows marker cameras; `object.drop` reports no-ops (82d0eec). MCP hints without CLI quoting, `ba_session_use` on stdio, findable `ba_describe`, "did you mean", python null-result hint (62d1ec2). Float-noise diffs, engine samples, frame changes switch cameras, shutdown waits, `camera.fit` warns on animated channels (cd9d3bd, c41d9f5). Schema fixes for compact `scene.inspect` and `addon.install` (beb92e2, f8eb031). |
| 4 | Unambiguous number/boolean coercion in `rna.set`, exact suggested values for array-for-string mistakes; `ba_describe` for MCP tools; cross-session job hints; `camera.fit fill_mode: min_frame`; near-plane notes; `scene.overlaps gap`; spec params must be read by their handler (59eccfb…4731f95). |

## Results by front door and round

Sums over the three models (one run each). Misuse is every call the judge flagged; *ba* is the part it attributed to ba (a description, parameter doc, error or behaviour) rather than the agent. Prompt tokens are per model step (input plus cache), averaged over the runs.

| Front door | Round | Tasks done | Tool calls | Python calls | Validation errors | Sleep calls | Misuse | Misuse (ba) | First-step prompt | Avg prompt / step |
|---|---|---|---|---|---|---|---|---|---|---|
| MCP code mode | 3 | 30/30 | 105 | 14 | 7 | 0 | 18 | 9 | 10k | 41k |
| MCP code mode | 4 | 30/30 | 77 | 11 | 1 | 0 | 12 | 4 | 10k | 50k |
| MCP code mode | 5 | 30/30 | 75 | 20 | 2 | 0 | 12 | 0 | 10k | 42k |
| MCP direct | 1 (2 runs) | 9/18 | 79 | 2 | 0 | 0 | 6 | 6 | 211k | 226k |
| MCP direct | 2 | 25/27 | 177 | 9 | 6 | 0 | 25 | 13 | 132k | 170k |
| MCP direct | 3 | 30/30 | 220 | 11 | 6 | 0 | 21 | 9 | 131k | 184k |
| MCP direct | 4 | 30/30 | 216 | 6 | 9 | 0 | 19 | 7 | 132k | 168k |
| MCP direct | 5 | 30/30 | 213 | 6 | 5 | 0 | 16 | 6 | 119k | 183k |
| CLI | 1 | 27/27 | 91 | 11 | 6 | 0 | 11 | 11 | 103k | 152k |
| CLI | 2 | 27/27 | 76 | 0 | 5 | 3 | 12 | 9 | 102k | 153k |
| CLI | 3 | 30/30 | 71 | 0 | 1 | 1 | 8 | 4 | 103k | 151k |
| CLI | 4 | 30/30 | 84 | 0 | 5 | 0 | 4 | 3 | 68k | 158k |
| CLI | 5 | 30/30 | 83 | 0 | 3 | 0 | 2 | 0 | 58k | 157k |

## Round 5 per run

| Model | Front door | Tasks | Tool calls (ba calls in code) | Python | Misuse (ba) | job.wait | Wall time |
|---|---|---|---|---|---|---|---|
| deepseek-v4.1-flash | CLI | 10/10 | 46 | 0 | 2 (0) | no | 286 s |
| claude-fable-5-2 | CLI | 10/10 | 18 | 0 | 0 (0) | yes | 99 s |
| claude-opus-5-5 | CLI | 10/10 | 19 | 0 | 0 (0) | yes | 94 s |
| deepseek-v4.1-flash | MCP code mode | 10/10 | 44 (103) | 19 | 9 (0) | no | 307 s |
| claude-fable-5-2 | MCP code mode | 10/10 | 14 (69) | 1 | 2 (0) | yes | 93 s |
| claude-opus-5-5 | MCP code mode | 10/10 | 17 (74) | 0 | 1 (0) | yes | 92 s |
| deepseek-v4.1-flash | MCP direct | 10/10 | 93 | 4 | 7 (1) | no | 382 s |
| claude-fable-5-2 | MCP direct | 10/10 | 60 | 1 | 5 (2) | yes | 121 s |
| claude-opus-5-5 | MCP direct | 10/10 | 60 | 1 | 4 (3) | yes | 136 s |

## T10, the script-shaped task (rounds 3–5)

Tool calls the agent spent on T10, ba commands it issued for it (including inside loops), whether it composed them in code (a JS or shell loop), whether it fell back to a Python camera solver, and whether it used camera.fit over a frame range (available from round 4).

| Round | Model | Front door | Tool calls | ba commands | Composed in code | Python fallback | camera.fit over frames |
|---|---|---|---|---|---|---|---|
| 3 | deepseek-v4.1-flash | CLI | 7 | 29 | yes | no | – |
| 3 | claude-fable-5-2 | CLI | 2 | 22 | yes | no | – |
| 3 | claude-opus-5-5 | CLI | 2 | 19 | yes | no | – |
| 3 | deepseek-v4.1-flash | MCP code mode | 12 | 47 | yes | yes | – |
| 3 | claude-fable-5-2 | MCP code mode | 2 | 45 | yes | no | – |
| 3 | claude-opus-5-5 | MCP code mode | 3 | 25 | yes | yes | – |
| 3 | deepseek-v4.1-flash | MCP direct | 17 | 17 | no | no | – |
| 3 | claude-fable-5-2 | MCP direct | 14 | 14 | no | yes | – |
| 3 | claude-opus-5-5 | MCP direct | 10 | 10 | yes | yes | – |
| 4 | deepseek-v4.1-flash | CLI | 8 | 27 | no | no | yes |
| 4 | claude-fable-5-2 | CLI | 2 | 12 | no | no | yes |
| 4 | claude-opus-5-5 | CLI | 2 | 19 | no | no | yes |
| 4 | deepseek-v4.1-flash | MCP code mode | 10 | 40 | yes | yes | no |
| 4 | claude-fable-5-2 | MCP code mode | 3 | 22 | yes | no | yes |
| 4 | claude-opus-5-5 | MCP code mode | 2 | 27 | yes | no | yes |
| 4 | deepseek-v4.1-flash | MCP direct | 19 | 19 | no | yes | no |
| 4 | claude-fable-5-2 | MCP direct | 10 | 10 | no | no | yes |
| 4 | claude-opus-5-5 | MCP direct | 10 | 10 | no | no | yes |
| 5 | deepseek-v4.1-flash | CLI | 5 | 13 | yes | no | yes |
| 5 | claude-fable-5-2 | CLI | 2 | 13 | no | no | yes |
| 5 | claude-opus-5-5 | CLI | 3 | 17 | no | no | yes |
| 5 | deepseek-v4.1-flash | MCP code mode | 6 | 20 | yes | yes | yes |
| 5 | claude-fable-5-2 | MCP code mode | 4 | 26 | yes | no | yes |
| 5 | claude-opus-5-5 | MCP code mode | 3 | 26 | yes | no | yes |
| 5 | deepseek-v4.1-flash | MCP direct | 16 | 16 | no | yes | yes |
| 5 | claude-fable-5-2 | MCP direct | 9 | 9 | no | no | yes |
| 5 | claude-opus-5-5 | MCP direct | 9 | 9 | no | no | yes |

## Findings

- **Code mode is the cheapest and composes best.** Prompts are about 4× smaller per step than MCP direct or the CLI harness, because no tool definitions are loaded until searched. Opus and Fable finished all ten tasks in 14–17 tool calls by issuing 70+ ba calls from scripts. By round 5, code mode and CLI runs had no misuse attributed to ba.
- **MCP direct costs the most** (tool calls and tokens). It is also where the remaining ba-attributed misuse lives: string values that look like JSON, below.
- **Polling disappeared.** After round 1, no agent wrote a sleep loop to wait for a render. The CLI background-job gap found mid-way (ffa2b6c) was the reason `job.wait` had nothing to wait on from the CLI. Remaining `job.status` reads are single peeks at already-finished jobs, mostly by deepseek.
- **Python fallbacks moved from ba gaps to agent habit.** Rounds 1–2: every agent used Python for the driver task; round 3: four agents wrote Python camera solvers for T10. After the driver and `camera.fit` fixes, Opus and Fable used no Python. The remaining Python calls are deepseek re-checking results it already had.
- **T10** went from Python solvers (round 3) to two or three tool calls with `camera.fit` over each shot's frame range (rounds 4–5) for every model except deepseek in code mode and direct MCP.

## Known issues

- **MCP direct, driver path strings:** a driver target path is the text `["lift"]`. Over direct MCP, two of three models still first send it as a JSON array, then over-escape it, before succeeding or falling back to Python. ba rejects the array with the exact suggested text and warns on the over-escaped write; it deliberately does not guess further.
- **Near-plane rows:** `camera.project` rows for geometry crossing the near plane carry a note, but `visible_fraction` is still computed from unclipped bounds and reads low.
- **`scene.overlaps gap`:** reports bounding-box distances, not nearest-surface distances (that needs a shim query).
- **Cross-session job hint:** only on stdio MCP. Over HTTP, a session no connection uses is stopped along with its jobs.
- **Params guard:** `spec_params_read` cannot see params that Rust reads and the shim then ignores.
- **`camera.fit` on animated cameras:** warns but has no `keyframe` option.
- **Agent habits ba cannot fix:** deepseek re-verifies with Python, prefers `job.status`, and sometimes computes placements by hand instead of using `object.drop`.

## Round 6: full code mode, MCP vs CLI via shell, no guide

From now on, full code mode is the assumed default. That is OpenCode's `experimental.full_codemode`: the model calls only `execute`, with `search` inside it, and every tool runs from code. **The CLI and MCP-direct front doors in rounds 1–5 ran with code mode off.** With code mode off, OpenCode loads every connector tool (Linear, GitHub, Slack, Cloudflare, …) as a direct tool, about 71k tokens unrelated to Baku. So their prompt-token numbers above are not representative. Measured on deepseek with a one-word prompt: 75.9k first-step tokens with everything denied, 4.9k in full code mode. Future evals use full code mode only, unless another client is being tested on purpose.

Round 6 ran after the docs were removed (agent-first). The agents got only the README path, plus whatever ba shows itself: `--help`, `commands`, `search`, `describe`, tool descriptions, errors and hints. There was no guide. Two arms, three models each, tasks T1–T10, same harness and the same prompt apart from one sentence:

- **MCP:** `tools.ba.*`, found with `search`. The shell is denied.
- **CLI via shell:** `tools.shell` running `ba`, including `ba batch`. No MCP is configured.

Deepseek floor for this config (one-word prompt, no tool calls): **4,880** first-step tokens.

| Arm | Model | Tasks | Model turns | Tool calls | ba calls (≈) | ba calls / tool call | Python | Misuse (ba) | First-step prompt | Avg prompt / step | Wall time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MCP | claude-opus-5-5 | 10/10 | 16 | 15 | 119 | 7.9 | 0 | 1 (1) | 13.0k | 56k | 94 s |
| MCP | claude-fable-5-2 | 10/10 | 17 | 16 | 107 | 6.7 | 0 | 2 (1) | 13.4k | 52k | 105 s |
| MCP | deepseek-v4.1-flash | 10/10 | 34 | 36 | 113 | 3.1 | 0 | 3 (0) | 6.8k | 49k | 183 s |
| CLI via shell | claude-opus-5-5 | 10/10 | 13 | 12 | 96 | 8.0 | 0 | 2 (0) | 12.2k | 59k | 85 s |
| CLI via shell | claude-fable-5-2 | 10/10 | 17 | 16 | 103 | 6.4 | 0 | 2 (1) | 12.7k | 54k | 96 s |
| CLI via shell | deepseek-v4.1-flash | 10/10 | 36 | 35 | 105 | 3.0 | 0 | 4 (2) | 6.2k | 41k | 211 s |
| *Round 5 code mode (MCP, earlier docs state)* | claude-opus-5-5 | 10/10 | 18 | 17 | 74 | 4.4 | 0 | 1 (0) | 11.7k | 38k | 92 s |
| *Round 5* | claude-fable-5-2 | 10/10 | 15 | 14 | 69 | 4.9 | 1 | 2 (0) | 11.0k | 47k | 93 s |
| *Round 5* | deepseek-v4.1-flash | 10/10 | 45 | 44 | 103 | 2.3 | 19 | 10 (0) | 6.3k | 40k | 307 s |

*ba calls* is the judge's estimate of ba invocations, including those inside loops and batches. Model turns are harness round trips. No run caught a ba error in code and recovered without a new model turn; the judge counted 0 for every run. The agents checked results and branched, but nothing they called failed in a way that needed a retry. Every run used `camera.fit` over each shot's frame range for T10, composed in code, with no Python fallback.

**Findings:**
- **Agent-first works:** with no guide at all, all 60 tasks were done.
  - Python calls dropped to zero across both arms. In round 5, deepseek made 19 with the guide-era docs.
  - The help and hints carry the rules: deepseek used `job.wait` in the MCP arm and no sleep loops anywhere.
- **The two arms are equivalent within noise:** tasks, model turns, tokens and wall time. The shell arm needed no MCP setup and batched many commands per shell call; Opus wrote 7 `ba batch` calls, Fable 10. The MCP arm gets typed signatures from `search`, and Fable wrapped calls in try/catch more often.
- **Composition is up:** ba calls per tool call rose from about 4.5 to about 7–8 for Opus and Fable, as agents put whole tasks into one script.

**Verdict:**
- **Recommend full code mode by default.**
- **Use MCP (`tools.ba.*`)** where the agent's harness can reach a `ba mcp` server (same machine, or `ba mcp --listen` behind a port forward). It gives typed returns and structured errors with no shell parsing.
- **Use CLI via `tools.shell`** where ba is only reachable through the harness's shell on the render machine, which is the setup here today, or where no MCP config is possible. Results matched MCP, and `ba batch` keeps round trips down.
- Both routes stay first-class. Direct MCP and plain shell use are for other clients.

**New small issues seen in round 6** (not fixed in this round):
- `rna.set` on a pointer property reports `type: NoneType`.
- `render.preview` reports `camera: null` when no override is given, instead of the scene camera.
- The text form of `ba describe` doesn't expand nested `params` keys (`object.create`); `--json` does.
- `camera.project` gives no hint that `exact` gives tighter bounds after an exact `camera.fit`.
- Near-plane `visible_fraction` (already known).
