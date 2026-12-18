# Baku UI: what goes wrong in pro video apps, and what this console does instead

Research for the `feat/baku-ui` redesign (2026-12-16). Baku UI is a director
console for work an agent does: you watch the cut and its sound arrive, scrub,
compare takes, read lint, pin retake notes to an exact frame and steer a `ba`
session. You never trim, keyframe or drag an effect. That difference decides
which lessons from editing apps apply here and which don't.

## How this was gathered

Twenty-five `opencode/deepseek-v4.1-flash-ultra-fast` workers ran in parallel
under one lead that wrote this page and the code.

- **Workers 1–15** searched the web for real complaints and post-mortems about
  DaVinci Resolve, Premiere Pro, Final Cut Pro, After Effects, Nuke, Fusion,
  Blender, Frame.io, SyncSketch, ShotGrid/RV, render queues and farms, AI
  agent tools, generative video tools, destructive-action safety, alert
  fatigue, dark-UI legibility, audio lanes and meters, and Linear/Raycast/
  Apple craft. Each returned six to nine pitfalls with a source, a verdict for
  an agent-first console (keep, adapt, discard) and a testable rule.
- **Workers 16–25** checked the design system, the OpenCode theme and
  the upstream Blood `pkg/ui` + `pkg/ui_kit`. The lead verified the reported
  tokens against the original files.

**How far to trust the web findings.** The workers cited 140 distinct URLs.
All 140 resolve: 119 returned 200, 16 returned 202 (the Blackmagic forum's
bot interstitial) and 5 returned 403 to a script. The quotations were
extracted by the workers and were not re-read one by one, so treat them as
leads to a thread rather than verbatim text. Nothing here depends on a single
quote: every rule that shipped is one several sources agree on, or one that
stands on its own. The workers' unedited reports and the URL check are in
[`research/`](research/).

## The filter

Kept: anything about finding your place, reading what is on screen, knowing
which version a thing is, knowing whether work is running, and not destroying
work by accident. Discarded: trimming and ripple modes, track targeting and
patching, effect stacks and keyframes, bins, codec and export settings, node
graphs, magnetic-timeline debates, share links and client approval, on-call
paging. Those solve problems this console does not have.

## Five pitfalls that shaped the design

| # | The pitfall, in the apps people use today | What Baku UI does | Where |
|---|---|---|---|
| 1 | **Zoom and scroll lose your place.** Resolve "jerks back to where the playhead was" on zoom and jumps "from about 1.5 hours to about 6 hours" in one wheel notch; Premiere's zoom anchor changed between releases; a stray trackpad move changes both axes. [1][2][3][4] | Keys and buttons zoom about the playhead, which keeps its exact place on screen. A wheel over the timeline only slides the view; with Cmd (Ctrl on Linux) it zooms about the frame under the pointer, a fifth at a time. None of them move the playhead or the selection. `0` fits the film, a strip along the bottom shows the whole film, and a **Playhead** button appears when the view has left it behind: the view is never pulled back. | `model.blood` `zoom_to`, `pan`; `app.blood` wheel; `timeline.blood` `navigator` |
| 2 | **You can't tell which version a note or a picture belongs to.** Frame.io's API returned comments only for the newest version of a stack; imported notes "slide away" after a re-edit; in a split view "watching the right-hand film … does not establish where the comment will be attached"; SyncSketch users have waited years for takes grouped per shot. [5][6][7][8] | A note is pinned to (revision, shot, take, frame) and the row above the Pin button shows that address before you press. A pin whose shot has since moved to another take says so (`Take moved on: p2 → p3 since r20`); a pin whose shot left the cut says that. Pins are never re-timed or dropped. A/B shows the nearest other take at the same source frame, names both slots, and is a look, never a pick: the header reads `comparing, not picked` and the copied context still names the picked take. | `inspector.blood` `standing`, `flags_panel`; `stage.blood` `monitor_head`; `baku_data.blood` `rival`, `take_path` |
| 3 | **You can't tell working from stuck, or what just changed.** Deadline tasks sit "at 100% … not able to complete"; Blender's bar "stays at 0%" while frames advance; Cursor shows "N working" over a blocked sub-agent; Claude Code users "only see problems after the edit is complete". [9][10][11][12] | The state pill is a word and a colour: `No session`, `Idle`, `Rendering 212/600`, `Stalled 4 m`. Stalled is its own state: a job whose farm heartbeat is older than ninety seconds. Progress is verified frames of total and appears only when the farm reports both; no percentage is ever invented. The revision carries what changed since the last revision you acknowledged, computed by comparing two committed timelines and shot records, and every shot and cue the agent touched carries a dot until you press **Mark reviewed**. | `view.blood` `pulse`, `status`; `diff.blood` `review`; `inspector.blood` `changes` |
| 4 | **Stopping a long job is one stray key away, or hidden.** "I have just lost 35 precious hours rendering" to Esc in Blender; in Claude Code Esc both closed a dialog and interrupted the agent; elsewhere Stop hides in an overflow menu while credits burn. NN/g: keep destructive and confirming actions far apart. [13][14][15][16] | Cancel Job is a labelled button beside the job state, away from Build. It is Rune's confirm-in-place: the first press arms it for four seconds as `Confirm cancel job-41?`, the second runs `ba job.cancel`. Escape, any other action and the deadline relax it. No key cancels a job, and with nothing to cancel the button is dimmed and says so. | `rune_kit.blood` `confirm`; `model.blood` `.Cancel`, `ARMED_NS` |
| 5 | **The interface gets between you and the picture, or the words.** Nuke and Fusion bury the image under handles; Frame.io's controls "block the video"; Resolve's text is "gray on gray"; Linear's muted text measures 3.45:1; Resolve's own chrome is blue enough to bias colour judgement. [17][18][19][20][21] | Nothing is ever drawn over the picture: what would be a HUD lives in the bar above it. The matte and all chrome are neutral greys with R = G = B. Every word is at least 4.5:1 on the surface it sits on, every status is a word plus a shape plus a colour, and one accent is reserved for the playhead, what the agent changed and what is live. A test holds the contrast floor and the neutral chrome. | `stage.blood`; `rune_theme.blood`; test "every ink reads on every ground…" |

Sources: [1] forum.blackmagicdesign.com/viewtopic.php?f=21&t=48631
[2] forum.blackmagicdesign.com/viewtopic.php?f=33&t=184996
[3] community.adobe.com/questions-729/p-alt-scroll-zoom-behaves-different-on-v24-4-0-1411648
[4] emilyannstone.com/project/timeline
[5] forum.frame.io/t/version-stack-comments-not-returning/2626
[6] sharedsequence.com/workflows/frame-io-v4-premiere-pro-review-version-stacks-comment-reimport/
[7] imagild.com/en/guides/frameio-comparison-feedback-attached-wrong-asset
[8] feedback.syncsketch.com/feature-requests/p/version-stacks
[9] forums.thinkboxsoftware.com/t/33851
[10] projects.blender.org/blender/blender/issues/134070
[11] forum.cursor.com/t/subagent-waiting-for-user-action-is-hidden/169164
[12] github.com/anthropics/claude-code/issues/21762
[13] blenderartists.org/t/a-complain-about-esc-stop-rendering/546656
[14] github.com/anthropics/claude-code/issues/10910
[15] community.topazlabs.com/t/education-how-to-cancel-a-render-in-topaz-studio-astra/101347
[16] nngroup.com/articles/proximity-consequential-options/
[17] conradolson.com/four-nuke-preferences-i-always-change-immediately
[18] forum.frame.io/t/video-review-floating-control-popup/3370/1
[19] forum.blackmagicdesign.com/viewtopic.php?f=21&t=159729
[20] uxmachine.app/en/cases/linear-2026-09-14-081300-en
[21] creativecow.net/forums/thread/resolve-ui-background-is-blue-biased/

## Every rule that shipped

**Finding your place**

- Ruler labels step so two can never touch at any zoom: the finest of 1, 2, 5,
  10 frames, then 1, 2, 5, 10, 30, 60, 120, 300 seconds whose labels are at
  least 112 points apart. Each major tick shows the time and the frame.
  (v1 printed nine fixed labels that collided with the playhead.)
- Time and frame are one pair everywhere: transport, playhead badge, ruler,
  pins, and the copied context. The time string is the one the context
  carries, so what you read is what the agent gets. After Effects changes
  units with zoom and Resolve disagrees between pages; here the unit never
  changes.
- The ruler has two bands. Labels own the lower one; the playhead's frame
  badge and the pins own the upper one. A pin under the badge is drawn by the
  badge.
- Cuts are a two-point seam between shots and a dashed tick up into the ruler.
- Only the ruler scrubs. Shots and cues select; nothing drags, trims or moves.
- Moving the playhead never changes which cue is selected.
- While a note is being typed, Space, the brackets and the zoom keys type.
  (v1 bound them window-wide.)

**Reading the timeline**

- A shot shows more as it gets wider, never less: its name, then its take,
  then the agent's mark. No file path is ever drawn on a strip.
- One row of shots and four fixed lane groups. Simultaneous cues go to
  separate sublanes and never stack hit targets.
- A cue's hue says which role it is and nothing else. Selection is a brighter
  rim; an agent change is the accent dot.
- Each cue draws its measured envelope, read from its own PCM WAV, on a
  compressive curve so quiet audio keeps a shape. Silence draws nothing. A
  source that is missing or not integer PCM draws no waveform rather than a
  made-up one. Names and tags sit on a plate of the cue's own fill so no
  letter lands on the waveform.
- `S`, `M` and `–` on a lane solo, set aside or fold it. Each is a letter in a
  shape with a colour; a set-aside lane says `MUTED`. They are looks for the
  review: they change nothing in the mix and publish nothing.
- The loudness readout is labelled as what it is, the configured delivery
  target (`−16.0 LUFS-I`, `TP −1.5 dBTP`), on a fixed scale. An analysed cue
  shows where it sits on that scale. v1 drew the target as if it were a level.

**Knowing what is on screen**

- The monitor bar names the view, shot, the take on screen, camera and lens,
  and the lint count. During a compare the take pill turns amber and the bar
  says `comparing, not picked`.
- A take with no decodable frame shows a card that says so. It never shows
  black, and never the previous shot's pixels.
- One playhead. No skimmer, no hover preview that could be mistaken for it.

**Knowing what the agent did**

- The baseline is the revision you last acknowledged, kept per project. The
  first time a project is opened it is the revision before the open one.
- The diff counts takes added, picks changed (named when there are one or
  two), cuts added, recut or removed, shots re-rendered, and cues added,
  changed or removed. A cue that was re-applied with the same content is not
  a change.
- Routine success is silent. There are no toasts and no banners. One quiet
  line beside the transport says what the last action did.

**Lint**

- A finding is a severity word, a mark and a colour. Choosing one selects the
  first object it names; in Scene, the objects a finding names carry its mark.

**Not destroying work**

- See pitfall 4. Also: Build is dimmed on a read-only take and Lint without a
  session, instead of failing after the press.

## Advice we did not take, and why

The workers' rules were written without knowing what `ba` can do or what Rune
looks like. These were rejected or changed.

| Suggested | Decision |
|---|---|
| Hold-to-confirm for 600–800 ms to stop a job. | Rune's two-step confirm instead. The same source notes that a screen reader "activates a button with a bare click, which cannot hold"; two plain presses work for the keyboard, VoiceOver and Haunt alike. |
| A modal dialog naming what is lost, with three stop modes (pause after frame, stop and keep, stop and discard). | `ba` has one verb, `job.cancel`. The console does not invent farm semantics. The question names the job in place; no modal. |
| Lock Commit while any lane is muted or soloed. | Here those are looks, not mix state. Locking Build on a view filter would be a false alarm. |
| A −23 LUFS target marker (EBU R128). | The project's own configured target is shown. Hard-coding a broadcast standard over a −16 project would be wrong. |
| A camera and lens chip over the picture. | It is in the bar above. Nothing goes over the picture. |
| Per-job credit ledger with refund status. | `ba` has no credit model. |
| Text no smaller than 12 points anywhere. | Cue names are 10 to 10.5 points in an 18-point sublane so that nine sublanes fit under the ruler at 1440×900. They pass 7:1, and folding a lane or zooming gives the others up to 26 points. This is a real trade-off, not a solved problem. |
| Three type sizes only; no gradients anywhere. | Rune's scale and its top-lit rim are the brief. The rim is one device pixel and the only gradient in the window. |
| Wheel zoom capped at 1.25× per notch. | Taken for the wheel (1.2×). The `-` / `+` keys still halve and double: a key press is deliberate. |
| A "guessed" state on auto-assigned stem roles. | Roles come from the timeline as `ba` committed them; the console has no guess to flag. |

## Not built

Named so nobody assumes they exist: takes nested under their shot in the
timeline; a search or filter strip; per-lane live meters and a drawn ducking
curve (there is no audio playback yet); wipe and side-by-side compare; note
states (open, fixed in rNN) and replies; viewing an older revision; a
"since you left" summary of finished jobs; a shortcut sheet; a high-contrast
theme. The wheel, hover and rolling-digit paths are covered by tests on the
model but have not been exercised in a live window on this branch: test
windows are not opened on the machine it was built on.

## Rune, token for token

Rune's neutrals, borders and type are OpenCode v2's; its status roles,
accent, button materials, radii and rims come from the shared kit. Rune blends
authored alphas in sRGB, so each tint is resolved over its ground into one
opaque colour (`mix`) and renders identically on Metal and wgpu.

| Token | Value | From |
|---|---|---|
| Deep, page, base | `#080808`, `#121212`, `#161616` | `v2-background-bg-deep`, `background-base`, `v2-background-bg-base` |
| Card | `#1b1b1d` | `surface.rs` `SurfaceLevel::Card` |
| Layers 1–3 | `#242424`, `#2e2e2e`, `#3a3a3a` | `v2-background-bg-layer-01…03` |
| Text, muted, faint | `#fafafa`, `#aeaeae`, `#808080` | `v2-text-text-base/muted/faint` |
| Borders | white 8%, 10% | `v2-border-border-muted/base` |
| Hover, pressed | white 6%, 10% | `v2-overlay-simple-overlay-hover/pressed` |
| Accent ink | `#8cb8ff` | `color.rs` `Accent` (its fill and focus colours have no use here yet) |
| Ok, warn, danger ink | `#8de8b8`, `#fcbe54`, `#fc9382` | `color.rs` `StatusPalette::dark` |
| Ok, warn, danger signal | `#46c97f`, `#f0b429`, `#eb5a46` | same |
| Wash, rim of a role | 8%, 20% of its signal | `color.rs` `WASH`, `RIM` |
| Primary button | `#e4e4e7` fill, `#111111` ink, `#efefef` hover, `#d6d6da` pressed | `button.rs` |
| Neutral button | `#262628`, `#2f2f32` hover, `#212123` pressed, rim white 14% → 7% | `button.rs` |
| Danger button | signal at 12%, 18%, 22%; rim 30%; ink lifted 25% to white | `button.rs` `DANGER_*` |
| Button sizes | 28 pt tall, 12 pt sides, md corner; 24 pt, 8 pt, sm corner | `button.rs` `ButtonSize` |
| Confirm | armed 4 s, danger capsule, relaxes on Escape, blur, deadline | `confirm_button.rs` |
| Segmented | 26 pt groove, 2 pt inset, black 24–34%, plate white 14% | `segmented.rs`, Vault profile |
| Pill | 20 pt (16 compact), 8 pt sides, 6 pt dot | `status_pill.rs` |
| Radii (Vault) | 5, 7, 10 | `theme/profiles.rs` `sm`, `md`, `lg` |
| Header | 48 pt | `theme.rs` `HEADER_H` |
| Type | 11 micro, 12 small and mono, 13 interface, 14 title, 22 headline | `theme.rs` `Paint` |
| Live dot | breathes between 1 and 0.45 every two seconds | `theme.rs` `PULSE` |

**On Blood 0.0.6**

| Rune | `pkg/ui` / `pkg/ui_kit` |
|---|---|
| Top-lit half-point rim (`border_gradient`) | `ui.GlassRim` with its glow off and one device pixel wide (`rune_kit.blood` `lit`), on buttons, cards, the segmented plate and the transport deck |
| Continuous corners | `Style.squircle`; capsules and dots by `ui.CornerShape` |
| Sliding segmented plate | the `ui_kit.segments` mold on `ui.motion.SNAP`, rebuilt in Rune's materials because every segment must carry a `baku.` identity and neutral greys |
| Rolling label, tabular figures | `ui_kit.rolling_number` and `ui_kit.Odometer`, one wheel per digit, in `ui.FACE_TABULAR_MONO` |
| Field | `ui_kit.field` under Rune's control wash and rim |
| Icons | SF Symbols through `View.sf_symbol` on macOS; each one again as a line drawing on `ui.canvas` where the host has none (Linux) |
| Live pulse, waveforms, ruler ticks | `ui.canvas` strokes; the pulse is `Drift.Breathe`, so it animates with no redraw |
| Hover and press | read from the window's ephemera each turn and passed to the kit; fills are resolved colours, so they match Rune's overlays exactly |
| Frosted glass for floating surfaces | not used. Nothing floats over the picture, and every surface is opaque by rule |

`ui_kit.toggle` and `ui_kit.segments` are not called directly: neither can
give its buttons the `baku.` identity that the Haunt contract and the audit
test require of every control.

## What holds it

`scripts/blood test src/studio_tests.blood` runs 27 tests on macOS and
Linux. The fourteen from v1 are unchanged in what they assert, except that
the pointer test now finds Flag Retake by its identity instead of a pixel.
The new ones cover the two-step cancel, zoom and pan, ruler spacing, the
revision diff, A/B, note drift, the typing guard and lane keys, lint
selection, WAV envelopes, agent state, an idle frame drawing nothing, the
whole film at full zoom with every envelope read, and contrast. `audit_frame`
reports zero warnings on every tab, in Edit and Scene, at rest and at full
zoom.