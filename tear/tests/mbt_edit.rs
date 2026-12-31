//! M-EDIT: a shrinkable, deterministic program against the public Project
//! API. The reference copy owns only plain clip parameters, two stacks and
//! named states. It never calls the timeline planner, formatter or mixer.
#[path = "support/edit.rs"]
mod edit;

use anyhow::{Context, Result, ensure};
use ba_edit::{Item, Op, Project, Timeline, codec::Video, time::Rate};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};
use tear_pbt::prelude::*;

const NAMES: [&str; 2] = ["main", "alt"];
const LEVELS: [f32; 3] = [0.03125, 0.125, 0.25];
const HERO_ORIGIN: i32 = 3086;
const TAIL_ORIGIN: i32 = -7;

#[derive(Debug, Clone)]
enum Action {
    AddMedia(u8),
    Select(bool),
    SwapTake(bool),
    Cut(u8),
    Trim(u8),
    Retime(u8),
    Slip,
    MixStem(u8, u8),
    Save(u8),
    Restore(u8),
    Undo,
    Redo,
    BranchAfterUndo,
    BranchAfterRestore(u8),
    Reload,
    Build,
}

fn generate() -> Gen<Action> {
    use Action::*;
    r#gen::tuple((r#gen::u8_range(0..=16), r#gen::u8_range(0..=11))).map(|(kind, x)| match kind {
        0 => AddMedia(x),
        1 => Select(x % 2 == 1),
        2 => SwapTake(x % 2 == 1),
        3 => Cut(3 + x % 5),
        4 => Trim(9 + x % 6),
        5 => Retime(x % 5),
        6 | 7 => MixStem(x % 3, 1 + x % 6),
        8 => Save(x % 2),
        9 => Restore(x % 2),
        10 => Undo,
        11 => Redo,
        12 => BranchAfterUndo,
        13 => BranchAfterRestore(x % 2),
        14 => Reload,
        15 => Slip,
        _ => Build,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cut {
    alt: bool,
    split: u8,
    end: u8,
    timing: u8,
    slip: u8,
    voice: u8,
    quarter_gain: u8,
}
impl Cut {
    fn frame(self, f: u8) -> u8 {
        if f >= self.split {
            return 160 + (f - self.split);
        }
        let source = match self.timing {
            0 => f,
            1 => f * self.split.div_ceil(2) / self.split,
            2 => 2 * f,
            3 if f < 2 => 0,
            3 => 1 + 2 * (f - 2),
            4 => 12 - f,
            _ => unreachable!(),
        };
        (if self.alt { 64 } else { 16 }) + source + self.slip
    }

    fn clips(self) -> Vec<Op> {
        let n = self.split;
        let (start, knots) = match self.timing {
            0 => (0, vec![]),
            1 => (0, vec![[0, 0], [n, n.div_ceil(2)]]),
            2 => (0, vec![[0, 0], [n, 2 * n]]),
            3 => (0, vec![[0, 0], [2, 1], [n, 1 + 2 * (n - 2)]]),
            4 => (12, vec![[0, 12], [n, 12 - n]]),
            _ => unreachable!(),
        };
        let origin = HERO_ORIGIN + i32::from(self.slip);
        let knots: Vec<_> = knots
            .into_iter()
            .map(|[t, f]| [i32::from(t), origin + i32::from(f)])
            .collect();
        serde_json::from_value(json!([
            {"op":"clip.set","clip":{"id":"A","shot":"hero","at":[0,n],"source_in":origin+start,"ramp":knots}},
            {"op":"clip.set","clip":{"id":"B","shot":"tail","at":[n,self.end],"source_in":TAIL_ORIGIN}}
        ])).unwrap()
    }
}

#[derive(Debug, Clone)]
struct State {
    active: usize,
    cuts: Vec<Cut>,
    bin: BTreeMap<String, u8>,
}
type Saved = (u64, State);

struct Machine {
    p: Project,
    state: State,
    undo: Vec<Saved>,
    redo: Vec<Saved>,
    marks: BTreeMap<String, Saved>,
    rev: u64,
    committed: Vec<Vec<u8>>,
}

fn open(root: &Path) -> Result<Project> {
    Ok(Project::open(root)?.with_store(ba_data_abi::frames::Store::new(root.join(".test-source"))))
}

impl Machine {
    fn new(root: &Path) -> Result<Self> {
        let p = open(root)?;
        // IDs are visible in eight large black/white luma bars. This also
        // exercises frame-numbered ingestion, handles and immutable blobs.
        let reel = |name: &str, base: u8, origin: i32| -> Result<serde_json::Value> {
            let dir = root.join(name);
            fs::create_dir(&dir)?;
            let mut events = vec![];
            for i in 0..14 {
                let source = origin + i32::from(i);
                let id = base + i;
                edit::bars(id).save(ba_data_abi::frames::path(&dir, source))?;
                // One trigger per source picture. Its identity can be
                // compared directly with the ID decoded from the movie.
                events.push(json!({"id":format!("hit{id}"),"kind":"contact",
                    "source_frame":source,"sample_offset":i32::from(id)-80}));
            }
            Ok(json!({"available":[origin,origin+14],"events":events,
                "source":{"kind":"frames","directory":name}}))
        };
        for (i, a) in LEVELS.iter().enumerate() {
            edit::wave(&root.join(format!("v{i}.wav")), *a, 30_000);
        }
        let t: Timeline = serde_json::from_value(json!({
            "schema":"baku.edit/1","canvas":edit::SIZE,"rate":[24,1],
            "shots":{"hero":{"pick":"a","takes":{"a":reel("a",16,HERO_ORIGIN)?,"b":reel("b",64,HERO_ORIGIN)?}},
                     "tail":{"pick":"c","takes":{"c":reel("c",160,TAIL_ORIGIN)?}}},
            "clips":[{"id":"A","shot":"hero","at":[0,5],"source_in":HERO_ORIGIN},
                     {"id":"B","shot":"tail","at":[5,10],"source_in":TAIL_ORIGIN}],
            "stems":[{"id":"vox","source":"v0.wav","role":"dialogue"}]
        }))?;
        p.init(t)?;
        let cut = Cut {
            alt: false,
            split: 5,
            end: 10,
            timing: 0,
            slip: 0,
            voice: 0,
            quarter_gain: 4,
        };
        let state = State {
            active: 0,
            cuts: vec![cut],
            bin: BTreeMap::new(),
        };
        let mut m = Self {
            p,
            state,
            undo: vec![],
            redo: vec![],
            marks: BTreeMap::new(),
            rev: 0,
            committed: vec![],
        };
        m.check()?;
        Ok(m)
    }

    /// M-EDIT-1. Check *every* earlier commit after *every* attempted
    /// operation, including illegal history transitions and reloads.
    fn check(&mut self) -> Result<()> {
        let head = self.p.summary()?;
        ensure!(
            head.revision == self.rev && head.catalog.active == NAMES[self.state.active],
            "M-EDIT-1: head"
        );
        ensure!(
            head.undo == self.undo.last().map(|s| s.0)
                && head.redo == self.redo.last().map(|s| s.0),
            "M-EDIT-1: stacks"
        );
        let marks: BTreeMap<_, _> = self
            .marks
            .iter()
            .map(|(k, (r, _))| (k.clone(), *r))
            .collect();
        ensure!(head.snapshots == marks, "M-EDIT-1: snapshots");
        let history = self.p.directory().join("history/revisions");
        ensure!(
            fs::read_dir(&history)?.count() == self.rev as usize + 1,
            "M-EDIT-1: skipped or extra revision"
        );
        for r in 0..=self.rev as usize {
            let bytes = fs::read(history.join(format!("{r}.json")))?;
            if r == self.committed.len() {
                self.committed.push(bytes);
            } else {
                ensure!(self.committed[r] == bytes, "M-EDIT-1: overwritten r{r}");
            }
        }
        let log = self.p.deltas(0, 256)?;
        ensure!(
            log.iter().map(|d| d.committed.revision).eq(1..=self.rev),
            "M-EDIT-1: unordered log"
        );
        if let Some(last) = log.last() {
            ensure!(last.committed.root == head.root, "M-EDIT-1: root");
        }
        ensure!(
            head.catalog.timelines.len() == self.state.cuts.len(),
            "M-EDIT-2: cut count"
        );
        for (name, k) in &self.state.bin {
            let src = self.p.directory().join(format!("v{k}.wav"));
            ensure!(
                self.p.asset(name)?.blob.sha256 == ba_data_abi::frames::file_hash(&src)?,
                "M-EDIT-2: bin {name}"
            );
        }
        ensure!(
            head.catalog
                .media
                .keys()
                .filter(|id| id.starts_with("cue"))
                .count()
                == self.state.bin.len(),
            "M-EDIT-2: leaked bin entry"
        );
        for (name, &cut) in NAMES.iter().zip(&self.state.cuts) {
            let t = self.p.timeline(name)?;
            ensure!(
                t.revision == self.rev
                    && t.end() == u32::from(cut.end)
                    && t.clips.len() == 2
                    && t.clips[0].at[1] == u32::from(cut.split),
                "M-EDIT-2: {name} edges"
            );
            let pick = &t.shots["hero"].pick;
            ensure!(
                pick == if cut.alt { "b" } else { "a" },
                "M-EDIT-2: {name} pick"
            );
            // M-EDIT-4: preserve signed origins through sealing and reload.
            // A change of time map or selected take remaps every event.
            let events = t.resolve_events(None)?;
            ensure!(
                events.len() == usize::from(cut.end),
                "M-EDIT-4: missing or extra events"
            );
            for f in 0..cut.end {
                let (i, start, base) = if f < cut.split {
                    (0, HERO_ORIGIN, if cut.alt { 64 } else { 16 })
                } else {
                    (1, TAIL_ORIGIN, 160)
                };
                let clip = &t.clips[i];
                let id = cut.frame(f);
                let source = start + i32::from(id - base);
                ensure!(
                    t.selected(&clip.shot)?.available == [start, start + 14]
                        && clip.source_at(f.into())? == source,
                    "M-EDIT-2: {name} map {f}"
                );
                let e = &events[usize::from(f)];
                ensure!(
                    e.record_frame == u32::from(f)
                        && e.clip_id == clip.id
                        && e.source_frame == source
                        && e.event_id == format!("hit{id}")
                        && e.kind == "contact"
                        && e.sample == i64::from(f) * 2000 + i64::from(id) - 80,
                    "M-EDIT-4: {name} frame {f} expected ID {id}, got {e:?}"
                );
            }
            let window = t.window(None, None, None, 8)?;
            let id = window
                .items
                .iter()
                .find_map(|item| match item {
                    Item::Stem { media, .. } => media.as_deref(),
                    _ => None,
                })
                .context("M-EDIT-2: missing waveform")?;
            let asset = self.p.asset(id)?;
            ensure!(
                t.stems.len() == 1
                    && t.stems[0].sha256 == asset.blob.sha256
                    && t.stems[0].fx.len() == usize::from(cut.quarter_gain % 2)
                    && 4 * t.stems[0].gain_ratio[0]
                        == u32::from(cut.quarter_gain) * t.stems[0].gain_ratio[1],
                "M-EDIT-2: {name} audio binding"
            );
            let index = self.p.asset_index(id)?;
            ensure!(
                index.peak_levels[0].channels[0][0][1] == LEVELS[cut.voice as usize],
                "M-EDIT-2: {name} waveform"
            );
        }
        Ok(())
    }

    /// M-EDIT-3. Decode each frame of each requested movie, draw no
    /// conclusion from the planner's own segment or timing receipts.
    fn build(&self) -> Result<()> {
        let cut = self.state.cuts[self.state.active];
        let b = self.p.build(Some(self.rev))?;
        let file = self
            .p
            .directory()
            .join("masters")
            .join(b.generation)
            .join("sdr.mp4");
        let ids: Vec<_> = (0..cut.end).map(|f| cut.frame(f)).collect();
        let spec = Video {
            rate: Rate::new(24, 1)?,
            size: edit::SIZE,
            hdr: false,
            crf: 16,
        };
        let decoded = edit::check_movie("M-EDIT-3", &file, spec, &ids);
        ensure!(decoded.iter().any(|s| *s != 0.), "M-EDIT-3: silent master");
        let audio = self.p.audio_source(Some(self.rev))?;
        let n = u64::from(cut.end) * 2000;
        ensure!(audio.samples == n, "M-EDIT-3: sound duration");
        let mut source = f64::from(LEVELS[cut.voice as usize]);
        if cut.quarter_gain % 2 == 1 {
            source = source.tanh();
        }
        let value = (source * f64::from(cut.quarter_gain) / 4.) as f32;
        for at in [0, n / 2, n - 1] {
            ensure!(
                audio.read(at, 1)? == [value, value],
                "M-EDIT-3: master PCM at {at}"
            );
        }
        // M-EDIT-5. After any journal traversal the exported take must
        // still agree with the independent per-picture model and gain.
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("take");
        let receipt = self.p.export_take(&path, Some(self.rev))?;
        let doc: serde_json::Value = serde_json::from_slice(&fs::read(path.join("sources.json"))?)?;
        let take: serde_json::Value =
            serde_json::from_slice(&fs::read(receipt["take"].as_str().context("take")?)?)?;
        ensure!(
            doc["clips"][1]["at"][0] == cut.split && take["available"] == json!([0, cut.end]),
            "M-EDIT-5: cut"
        );
        for (f, id) in ids.iter().enumerate() {
            let e = &take["events"][f];
            ensure!(
                e["source_frame"] == f
                    && e["meta"]["event"] == format!("hit{id}")
                    && e["sample_offset"] == i32::from(*id) - 80,
                "M-EDIT-5: wrong occurrence {f}: {e}"
            );
        }
        let mut stem =
            hound::WavReader::open(path.join(take["audio"][0]["path"].as_str().context("voice")?))?;
        ensure!(
            stem.duration() == n as u32 && stem.spec().bits_per_sample == 24,
            "M-EDIT-5: stem format"
        );
        ensure!(
            (stem.samples::<i32>().next().context("empty stem")?? as f32 / 8388608. - value).abs()
                <= 1. / 8388608.,
            "M-EDIT-5: stem gain"
        );
        Ok(())
    }

    fn step(&mut self, action: Action) -> Result<()> {
        use Action::*;
        let id = format!("op-{}", self.rev + 1);
        let current = (self.rev, self.state.clone());
        match action {
            Reload => self.p = open(self.p.directory())?,
            Build => self.build()?,
            Undo | Redo => {
                let undo = matches!(action, Undo);
                let result = if undo {
                    self.p.undo(self.rev, &id)
                } else {
                    self.p.redo(self.rev, &id)
                };
                let (from, to) = if undo {
                    (&mut self.undo, &mut self.redo)
                } else {
                    (&mut self.redo, &mut self.undo)
                };
                if let Some((_, previous)) = from.pop() {
                    result?;
                    to.push(current);
                    self.state = previous;
                    self.rev += 1;
                } else {
                    ensure!(result.is_err(), "M-EDIT-1: accepted empty stack");
                }
            }
            Save(key) => {
                let label = format!("v{key}");
                let saved = self.p.snapshot_save(self.rev, &id, &label);
                if let std::collections::btree_map::Entry::Vacant(slot) = self.marks.entry(label) {
                    saved?;
                    slot.insert(current);
                    self.rev += 1;
                } else {
                    ensure!(saved.is_err(), "M-EDIT-1: replaced bookmark");
                }
            }
            Restore(key) => {
                let label = format!("v{key}");
                let restored = self.p.snapshot_restore(self.rev, &id, &label);
                if let Some((_, target)) = self.marks.get(&label) {
                    restored?;
                    self.undo.push(current);
                    self.redo.clear();
                    self.rev += 1;
                    self.state = target.clone();
                } else {
                    ensure!(restored.is_err(), "M-EDIT-1: restored absent bookmark");
                }
            }
            BranchAfterUndo | BranchAfterRestore(_) => {
                if let BranchAfterRestore(k) = action {
                    if !self.marks.contains_key(&format!("v{k}")) {
                        self.step(Save(k))?;
                    }
                    self.step(Restore(k))?;
                } else {
                    if self.undo.is_empty() {
                        self.step(SwapTake(true))?;
                    }
                    self.step(Undo)?;
                }
                self.step(SwapTake(!self.state.cuts[self.state.active].alt))?;
                self.step(Redo)?;
            }
            _ => {
                let mut next = self.state.clone();
                let cut = &mut next.cuts[next.active];
                let ops = match action {
                    AddMedia(x) => {
                        let name = format!("cue{}", x % 2);
                        next.bin.insert(name.clone(), x % 3);
                        vec![Op::Media {
                            id: name,
                            path: format!("v{}.wav", x % 3),
                            kind: ba_edit::MediaKind::Dialogue,
                        }]
                    }
                    Select(alt) => {
                        let n = usize::from(alt);
                        let mut ops = Vec::new();
                        if n == next.cuts.len() {
                            next.cuts.push(next.cuts[0]);
                            ops.push(Op::TimelineAdd {
                                id: "alt".into(),
                                copy_from: Some("main".into()),
                            });
                        }
                        next.active = n;
                        ops.push(Op::Select {
                            id: NAMES[n].into(),
                        });
                        ops
                    }
                    SwapTake(alt) => {
                        cut.alt = alt;
                        vec![Op::Pick {
                            shot: "hero".into(),
                            take: if alt { "b" } else { "a" }.into(),
                        }]
                    }
                    Cut(n) => {
                        cut.split = n;
                        cut.clips()
                    }
                    Trim(n) => {
                        cut.end = n;
                        cut.clips()
                    }
                    Retime(n) => {
                        cut.timing = n;
                        cut.clips()
                    }
                    Slip => {
                        cut.slip ^= 1;
                        vec![Op::Slip {
                            clip: "A".into(),
                            delta: if cut.slip == 1 { 1 } else { -1 },
                        }]
                    }
                    MixStem(k, g) => {
                        cut.voice = k;
                        cut.quarter_gain = g;
                        serde_json::from_value(json!([
                            {"op":"stem.set","stem":{"id":"vox","source":format!("v{k}.wav"),"role":"dialogue","fx":if g%2==1 {json!([{"kind":"soft_clip"}])}else{json!([])}}},
                            {"op":"audio.set","stem":"vox","gain_ratio":[g,4]}
                        ]))?
                    }
                    _ => unreachable!(),
                };
                let result = self.p.apply(self.rev, &id, ops.clone())?;
                ensure!(
                    self.p.apply(self.rev, &id, ops)? == result,
                    "M-EDIT-1: non-idempotent edit"
                );
                self.undo.push(current);
                self.redo.clear();
                self.state = next;
                self.rev += 1;
            }
        }
        self.check()
    }
}

/// M-EDIT-1/2/3/4. The explicit traces keep all transition types covered
/// even at one generated case. Shrink programs as ordinary vectors. Bound
/// trial counts rather than the time spent on durable writes and codecs.
#[tear_pbt::test(profile = "pr")]
fn m_edit_project_history_and_presentation() {
    use Action::*;
    property(r#gen::vec(generate(), 10..=24), |cx, program| {
        let dir = tempfile::tempdir().unwrap();
        let mut m = Machine::new(dir.path()).expect("M-EDIT-1: fixture");
        for (i, action) in program.into_iter().enumerate() {
            cx.collect(format!("{action:?}").split('(').next().unwrap());
            m.step(action.clone())
                .unwrap_or_else(|e| panic!("M-EDIT at step {i} {action:?}: {e:#}"));
        }
        m.step(Build).expect("M-EDIT-3: final delivery");
    })
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-EDIT")
    .title("Seeded project journal vs independent two-stack and picture model")
    .seed(0xBA_ED_17)
    .runs(6)
    .example(vec![
        Retime(1),
        Cut(7),
        Slip,
        Build,
        Retime(2),
        Build,
        Retime(4),
        Slip,
        Trim(9),
        Build,
        Undo,
        Reload,
        Redo,
    ])
    .example(vec![
        AddMedia(0),
        Save(0),
        Select(true),
        SwapTake(true),
        Cut(7),
        Trim(14),
        Retime(3),
        MixStem(2, 5),
        Build,
        Select(false),
        Build,
        Select(true),
        Undo,
        Undo,
        Save(1),
        Reload,
        Redo,
        Redo,
        BranchAfterUndo,
        Build,
        BranchAfterRestore(0),
        Reload,
        Restore(1),
        Build,
    ])
    .check();
}

fn linear_to_code(value: f32) -> u8 {
    let v = value.max(0.0);
    let s = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn sheet_palette(index: usize) -> [u8; 3] {
    const PALETTE: [[u8; 3]; 13] = [
        [220, 40, 40],
        [40, 200, 80],
        [50, 80, 230],
        [230, 180, 30],
        [180, 50, 210],
        [30, 200, 210],
        [240, 120, 40],
        [120, 80, 40],
        [80, 220, 160],
        [200, 100, 160],
        [90, 160, 240],
        [210, 210, 90],
        [150, 150, 150],
    ];
    PALETTE[index % PALETTE.len()]
}

fn sheet_tile(index: usize, width: u32, height: u32, label: Option<String>) -> ba_imaging::RgbTile {
    let base = sheet_palette(index);
    let accent = [base[0] / 2, base[1] / 2, base[2] / 2];
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let pixel = if x < 2 || y < 2 { accent } else { base };
            rgb.extend_from_slice(&pixel);
        }
    }
    ba_imaging::RgbTile {
        width,
        height,
        rgb,
        frame: index as i64 + 1,
        label,
        alpha: None,
    }
}

/// A transparent-sky premultiplied EXR with AOV layers: alpha 0 must pass
/// the background through, 0.5 edges must have no dark/bright fringe, HDR
/// values above 1 must survive without clamping, and layers must be selectable.
#[test]
fn transparent_sky_exr_premultiplied_over_background_and_aovs() {
    use ba_edit::Grade;
    use ba_edit::compositor::{Blend, Frame, Layer, Plan};
    use ba_imaging::{
        ExrCodec, ExrDepth, ExrPass, ExrWindow, encode_exr_multilayer, exr_dimensions_from_bytes,
        read_exr_rgba_from_bytes, verify_exr,
    };
    use std::sync::Arc;

    let premult: Vec<[f32; 4]> = vec![
        [0.0, 0.0, 0.0, 0.0],    // transparent sky
        [0.4, 0.2, 0.1, 0.5],    // semi-transparent edge, associated RGB
        [4.0, 2.0, 0.5, 1.0],    // opaque HDR highlight
        [1.5, 0.75, 0.25, 0.25], // associated HDR edge
    ];
    let channel = |index: usize| -> Vec<f32> { premult.iter().map(|pixel| pixel[index]).collect() };
    let passes = vec![
        ExrPass {
            name: "ViewLayer.Combined",
            channels: vec![
                ("R", channel(0)),
                ("G", channel(1)),
                ("B", channel(2)),
                ("A", channel(3)),
            ],
        },
        ExrPass {
            name: "ViewLayer.Normal",
            channels: vec![
                ("R", vec![0.0, 1.0, 0.0, 0.0]),
                ("G", vec![0.0, 0.0, 1.0, 0.0]),
                ("B", vec![1.0, 0.0, 0.0, 1.0]),
            ],
        },
        ExrPass {
            name: "ViewLayer.Depth",
            channels: vec![("Z", vec![1.0, 2.0, 3.0, 4.0])],
        },
    ];
    let exr = encode_exr_multilayer(
        &passes,
        ExrDepth::Float,
        ExrCodec::Zip,
        ExrWindow::full(4, 1),
    )
    .unwrap();
    assert_eq!(
        exr_dimensions_from_bytes(&exr, Some("ViewLayer.Depth")).unwrap(),
        [4, 1]
    );
    let verified = verify_exr(&exr, Some([4, 1]), |_| {}).unwrap();
    assert_eq!(verified.display_size, [4, 1]);
    assert!(verified.layers.iter().any(|l| l == "ViewLayer.Combined"));
    assert!(verified.layers.iter().any(|l| l == "ViewLayer.Normal"));
    let err = verify_exr(&exr, Some([4, 2]), |_| {}).unwrap_err();
    assert!(err.contains("expected EXR dimensions"), "{err}");

    let combined = read_exr_rgba_from_bytes(&exr, None).unwrap();
    assert_eq!(combined.layer.as_deref(), Some("ViewLayer.Combined"));
    assert!(combined.has_alpha);
    assert_eq!(
        combined.pixels, premult,
        "HDR values preserved without clamping"
    );
    let normal = read_exr_rgba_from_bytes(&exr, Some("ViewLayer.Normal")).unwrap();
    assert_eq!(normal.layer.as_deref(), Some("ViewLayer.Normal"));
    assert!(!normal.has_alpha);
    assert_eq!(normal.pixels[0], [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(normal.pixels[1], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(normal.pixels[2], [0.0, 1.0, 0.0, 1.0]);
    let depth = read_exr_rgba_from_bytes(&exr, Some("ViewLayer.Depth")).unwrap();
    assert_eq!(
        depth.pixels,
        vec![
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 1.0],
            [3.0, 3.0, 3.0, 1.0],
            [4.0, 4.0, 4.0, 1.0],
        ]
    );
    let err = read_exr_rgba_from_bytes(&exr, Some("bogus")).unwrap_err();
    assert!(
        err.contains("bogus") && err.contains("ViewLayer.Normal"),
        "{err}"
    );

    // Premultiplied RGBA over a non-black background.
    let background = vec![[0.1f32, 0.25, 0.6, 1.0]; 4];
    let plan = Plan::new([4, 1], [4, 1], Grade::default()).unwrap();
    let frame = Frame {
        a: &background,
        b: &[],
        blend: Blend::Single,
    };
    let base = plan.cpu(&frame).unwrap();
    let layer = Layer {
        pixels: Arc::new(combined.pixels.clone()),
        size: [4, 1],
        x: 0,
        y: 0,
        scale: 1.0,
        opacity: 1.0,
    };
    let out = plan
        .cpu_layers(&frame, std::slice::from_ref(&layer))
        .unwrap();
    for (i, pixel) in premult.iter().enumerate() {
        let bg = background[i];
        let alpha = pixel[3];
        let expected = [
            pixel[0] + bg[0] * (1.0 - alpha),
            pixel[1] + bg[1] * (1.0 - alpha),
            pixel[2] + bg[2] * (1.0 - alpha),
        ];
        let got = out.get_pixel(i as u32, 0).0;
        for c in 0..3 {
            let want = linear_to_code(expected[c]);
            assert!(
                got[c].abs_diff(want) <= 1,
                "pixel {i} channel {c}: {} vs {want} (linear {expected:?})",
                got[c]
            );
        }
    }
    assert_eq!(
        out.get_pixel(0, 0),
        base.get_pixel(0, 0),
        "alpha=0 sky passes background"
    );
    // Semi-transparent edge stays in linear light: no double-darkened or
    // un-premultiplied fringe.
    let edge = out.get_pixel(1, 0).0;
    assert!(edge[1] > linear_to_code(background[1][1]), "edge {edge:?}");
    assert!(
        edge[1] != linear_to_code(0.2 * 0.5 + 0.125),
        "dark fringe {edge:?}"
    );

    // HDR emission must not be clamped before opacity is applied: 4.0 * 0.25
    // stays above 1.0 instead of collapsing to 0.25 ("guard" only clamps at 65504).
    let hdr = vec![[4.0f32, 2.0, 0.5, 1.0]];
    let black = vec![[0.0f32; 4]];
    let hdr_plan = Plan::new([1, 1], [1, 1], Grade::default()).unwrap();
    let hdr_frame = Frame {
        a: &black,
        b: &[],
        blend: Blend::Single,
    };
    let hdr_layer = Layer {
        pixels: Arc::new(hdr),
        size: [1, 1],
        x: 0,
        y: 0,
        scale: 1.0,
        opacity: 0.25,
    };
    let hdr_out = hdr_plan
        .cpu_layers(&hdr_frame, std::slice::from_ref(&hdr_layer))
        .unwrap();
    let got = hdr_out.get_pixel(0, 0).0;
    for (c, linear) in [1.0f32, 0.5, 0.125].into_iter().enumerate() {
        assert!(
            got[c].abs_diff(linear_to_code(linear)) <= 1,
            "HDR channel {c}: {} vs {}",
            got[c],
            linear_to_code(linear)
        );
    }
    assert!(got[0] > 200, "HDR highlight was clamped: {got:?}");
}

#[test]
fn exr_nan_and_inf_pixels_are_rejected_not_composited() {
    use ba_imaging::{
        ExrChannels, ExrCodec, ExrDepth, ExrOptions, ExrWindow, encode_exr_single,
        read_exr_rgba_from_bytes,
    };
    let init_project = |root: &Path, overlay: &str| {
        let p = Project::open(root).unwrap().with_gpu(false);
        p.init(
            serde_json::from_value(json!({
                "schema":"baku.edit/1","canvas":[4,4],"rate":[24,1],
                "shots":{"s":{"pick":"v","takes":{"v":{"available":[0,1],"source":{"kind":"solid","rgb":[20,30,40]}}}}},
                "clips":[{"id":"c","shot":"s","at":[0,1]}],
                "overlays":[{"id":"bad","at":[0,1],"path":overlay}]
            }))
            .unwrap(),
        )
        .unwrap();
        p
    };
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let bad = encode_exr_single(
        &[[f32::NAN, 0.0, 0.0, 1.0], [0.0, f32::INFINITY, 0.0, 1.0]],
        ExrOptions {
            depth: ExrDepth::Float,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow::full(2, 1),
        },
    )
    .unwrap();
    let decoded = read_exr_rgba_from_bytes(&bad, None).unwrap();
    assert!(!decoded.pixels[0][0].is_finite() && !decoded.pixels[1][1].is_finite());
    fs::write(root.join("bad.exr"), &bad).unwrap();
    let p = init_project(root, "bad.exr");
    let err = p.export_take(&root.join("out"), None).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("invalid EXR pixel"), "{msg}");

    let dir2 = tempfile::tempdir().unwrap();
    let root2 = dir2.path();
    let bad_alpha = encode_exr_single(
        &[[0.2, 0.3, 0.4, f32::INFINITY]],
        ExrOptions {
            depth: ExrDepth::Float,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow::full(1, 1),
        },
    )
    .unwrap();
    fs::write(root2.join("inf-alpha.exr"), &bad_alpha).unwrap();
    let p2 = init_project(root2, "inf-alpha.exr");
    let err = p2.export_take(&root2.join("out"), None).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("invalid EXR pixel"), "{msg}");
}

#[test]
fn exr_mismatched_layer_and_raster_dimensions_fail_loudly() {
    use ba_edit::Grade;
    use ba_edit::compositor::{Blend, Frame, Layer, Plan};
    use ba_imaging::{ExrCodec, ExrDepth, ExrPass, ExrWindow, encode_exr_multilayer, verify_exr};

    let err = encode_exr_multilayer(
        &[
            ExrPass {
                name: "ViewLayer.Combined",
                channels: vec![
                    ("R", vec![1.0; 4]),
                    ("G", vec![1.0; 4]),
                    ("B", vec![1.0; 4]),
                ],
            },
            ExrPass {
                name: "ViewLayer.Depth",
                channels: vec![("Z", vec![1.0; 3])],
            },
        ],
        ExrDepth::Float,
        ExrCodec::Zip,
        ExrWindow::full(2, 2),
    )
    .unwrap_err();
    assert!(err.contains("3 samples") && err.contains("2x2"), "{err}");

    let good = encode_exr_multilayer(
        &[ExrPass {
            name: "ViewLayer.Combined",
            channels: vec![
                ("R", vec![1.0; 4]),
                ("G", vec![1.0; 4]),
                ("B", vec![1.0; 4]),
            ],
        }],
        ExrDepth::Float,
        ExrCodec::Zip,
        ExrWindow::full(2, 2),
    )
    .unwrap();
    let err = verify_exr(&good, Some([2, 3]), |_| {}).unwrap_err();
    assert!(err.contains("expected EXR dimensions"), "{err}");

    let a = vec![[0.1f32, 0.2, 0.3, 1.0]; 4];
    let frame = Frame {
        a: &a,
        b: &[],
        blend: Blend::Single,
    };
    let plan = Plan::new([2, 2], [2, 2], Grade::default()).unwrap();
    let wrong_buffer = Layer {
        pixels: vec![[1.0f32, 0.0, 0.0, 1.0]; 3].into(),
        size: [2, 2],
        x: 0,
        y: 0,
        scale: 1.0,
        opacity: 1.0,
    };
    let err = plan.cpu_layers(&frame, &[wrong_buffer]).unwrap_err();
    assert!(err.to_string().contains("wrong layer raster"), "{err:#}");
    let wrong_size = Layer {
        pixels: vec![[1.0f32, 0.0, 0.0, 1.0]; 4].into(),
        size: [3, 2],
        x: 0,
        y: 0,
        scale: 1.0,
        opacity: 1.0,
    };
    let err = plan.cpu_layers(&frame, &[wrong_size]).unwrap_err();
    assert!(err.to_string().contains("wrong layer raster"), "{err:#}");
}

#[test]
fn contact_sheets_odd_counts_labels_and_mixed_aspects() {
    use ba_imaging::{
        ContactSheetOptions, DEFAULT_BACKGROUND, DEFAULT_LABEL_PLATE, LabelPosition, auto_cols,
        compose_contact_sheet_image, compose_contact_sheet_rgb8, label_band_height,
        title_strip_height,
    };
    let counts = [1usize, 2, 3, 5, 7, 13];
    let cell = (48u32, 32u32);
    let border = 2u32;
    let scale = 1u32;
    for count in counts {
        for position in [
            LabelPosition::Above,
            LabelPosition::Over,
            LabelPosition::None,
        ] {
            let title = (position == LabelPosition::Above)
                .then(|| "Review — long title 30° 2× → …".to_string());
            let options = ContactSheetOptions {
                cols: 0,
                border,
                label_scale: scale,
                cell: Some(cell),
                title: title.clone(),
                label_position: position,
                ..Default::default()
            };
            let mut tiles = Vec::with_capacity(count);
            for i in 0..count {
                let (w, h) = if i.is_multiple_of(2) {
                    (40, 16)
                } else {
                    (18, 30)
                };
                let label = match i % 5 {
                    0 => Some(String::new()),
                    1 => Some("very long label ".repeat(24)),
                    2 => Some("café — 30° 2× → … \u{2603}".to_string()),
                    3 => None,
                    _ => Some(format!("shot {i}/{} — straight", i + 1)),
                };
                tiles.push(sheet_tile(i, w, h, label));
            }
            let distinct: std::collections::BTreeSet<_> = (0..count).map(sheet_palette).collect();
            assert_eq!(distinct.len(), count);

            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("sheet.png");
            let info = compose_contact_sheet_rgb8(tiles.clone(), &options, &path).unwrap();
            let cols = auto_cols(count);
            let rows = count.div_ceil(cols);
            let header = title_strip_height(title.as_deref(), scale);
            let band = label_band_height(position, scale);
            let expected_w = cols as u32 * cell.0 + (cols as u32 + 1) * border;
            let expected_h = header + rows as u32 * (band + cell.1) + (rows as u32 + 1) * border;
            assert_eq!(
                (info.width, info.height),
                (expected_w, expected_h),
                "count {count} {position:?}"
            );
            assert_eq!((info.cols, info.rows), (cols as u32, rows as u32));
            assert_eq!(info.tiles, count);
            let png = image::open(&path).unwrap().to_rgb8();
            assert_eq!(png.dimensions(), (expected_w, expected_h));
            let in_memory = compose_contact_sheet_image(tiles.clone(), &options).unwrap();
            assert_eq!(png.as_raw(), in_memory.as_raw());
            if title.is_some() {
                assert_eq!(png.get_pixel(0, 0).0, DEFAULT_LABEL_PLATE);
            }
            assert_eq!(info.cells.len(), count);
            for (i, info_cell) in info.cells.iter().enumerate() {
                let (w, h) = if i.is_multiple_of(2) {
                    (40u32, 16u32)
                } else {
                    (18u32, 30u32)
                };
                let col = i % cols;
                let row = i / cols;
                let cell_x = border + col as u32 * (cell.0 + border);
                let band_y = header + border + row as u32 * (band + cell.1 + border);
                let cell_y = band_y + band;
                let px = cell_x + (cell.0 - w) / 2;
                let py = cell_y + (cell.1 - h) / 2;
                assert_eq!(
                    info_cell.rect,
                    [px, py, w, h],
                    "count {count} {position:?} cell {i}"
                );
                let base = sheet_palette(i);
                let center = png.get_pixel(px + w / 2, py + h / 2).0;
                assert_eq!(center, base, "tile {i} distinct non-blank center");
                let corner = png.get_pixel(px + 1, py + h - 1).0;
                assert_ne!(corner, center, "tile {i} structured pixels");
                assert_ne!(center, DEFAULT_BACKGROUND);
                if position == LabelPosition::Above {
                    let mut changed = false;
                    for y in band_y..band_y + band {
                        for x in cell_x..cell_x + cell.0 {
                            if png.get_pixel(x, y).0 != DEFAULT_BACKGROUND {
                                changed = true;
                            }
                        }
                    }
                    assert!(changed, "missing label band count {count} cell {i}");
                }
                if position != LabelPosition::None {
                    let gutter = cell_x - 1;
                    let (y0, y1) = if band > 0 {
                        (band_y, band_y + band)
                    } else {
                        (cell_y, cell_y + cell.1)
                    };
                    for y in y0..y1 {
                        assert_eq!(
                            png.get_pixel(gutter, y).0,
                            DEFAULT_BACKGROUND,
                            "label bleed count {count} {position:?} cell {i}"
                        );
                    }
                }
            }
            let used_last = count - (rows - 1) * cols;
            for col in used_last..cols {
                let cell_x = border + col as u32 * (cell.0 + border);
                let band_y = header + border + (rows - 1) as u32 * (band + cell.1 + border);
                for y in band_y..band_y + band + cell.1 {
                    for x in cell_x..cell_x + cell.0 {
                        assert_eq!(
                            png.get_pixel(x, y).0,
                            DEFAULT_BACKGROUND,
                            "empty cell count {count} {position:?}"
                        );
                    }
                }
            }
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let opts = ContactSheetOptions::default();
    assert!(compose_contact_sheet_image(vec![], &opts).is_err());
    let mut bad = sheet_tile(0, 8, 8, None);
    bad.rgb.pop();
    assert!(compose_contact_sheet_image(vec![bad], &opts).is_err());
    let limited = ContactSheetOptions {
        cell: Some((32, 32)),
        ..Default::default()
    };
    assert!(compose_contact_sheet_image(vec![sheet_tile(0, 64, 64, None)], &limited).is_err());
    let tiny = ContactSheetOptions {
        max_pixels: 1,
        ..Default::default()
    };
    assert!(compose_contact_sheet_image(vec![sheet_tile(0, 8, 8, None)], &tiny).is_err());
    let alpha_opts = ContactSheetOptions {
        alpha: true,
        ..Default::default()
    };
    assert!(
        compose_contact_sheet_rgb8(
            vec![sheet_tile(0, 8, 8, None)],
            &alpha_opts,
            &dir.path().join("alpha.png")
        )
        .is_ok()
    );
    let mut bad_alpha = sheet_tile(0, 8, 8, None);
    bad_alpha.alpha = Some(vec![255; 7]);
    assert!(
        compose_contact_sheet_rgb8(vec![bad_alpha], &alpha_opts, &dir.path().join("bad.png"))
            .is_err()
    );
}

#[test]
fn evidence_sheets_handle_odd_frame_counts_and_mixed_frames() -> Result<()> {
    use ba_imaging::{LabelPosition, label_band_height, title_strip_height};
    use image::Rgb;
    for frames in [1u32, 2, 3, 5, 7, 13] {
        let dir = tempfile::tempdir()?;
        let read = |frame: u32| -> Result<image::RgbImage> {
            let (w, h) = if frame.is_multiple_of(2) {
                (40, 20)
            } else {
                (20, 40)
            };
            let base = sheet_palette(frame as usize);
            Ok(image::RgbImage::from_fn(w, h, |x, y| {
                if x < 2 || y < 2 {
                    Rgb([base[0] / 2, base[1] / 2, base[2] / 2])
                } else {
                    Rgb(base)
                }
            }))
        };
        let cuts = vec![0, frames / 2, frames - 1];
        let beats = vec![0, frames - 1];
        let evidence = ba_edit::evidence::sheets(dir.path(), frames, &cuts, &beats, read)?;
        assert_eq!(evidence.frames, frames);
        assert_eq!(evidence.contact.frames, (0..frames).collect::<Vec<u32>>());
        let cols = usize::min(4, frames as usize);
        let rows = (frames as usize).div_ceil(cols);
        let header = title_strip_height(Some(&format!("contact 0-{}", frames - 1)), 2);
        let band = label_band_height(LabelPosition::Above, 2);
        let border = 2u32;
        let cell = (320u32, 180u32);
        let expected = (
            cols as u32 * cell.0 + (cols as u32 + 1) * border,
            header + rows as u32 * (band + cell.1) + (rows as u32 + 1) * border,
        );
        let png = image::open(dir.path().join(&evidence.contact.file))?.to_rgb8();
        assert_eq!(png.dimensions(), expected, "frames {frames}");
        for (i, &frame) in evidence.contact.frames.iter().enumerate() {
            let (w, h) = if frame.is_multiple_of(2) {
                (40u32, 20u32)
            } else {
                (20u32, 40u32)
            };
            let col = i % cols;
            let row = i / cols;
            let cell_x = border + col as u32 * (cell.0 + border);
            let band_y = header + border + row as u32 * (band + cell.1 + border);
            let cell_y = band_y + band;
            let px = cell_x + (cell.0 - w) / 2;
            let py = cell_y + (cell.1 - h) / 2;
            let center = png.get_pixel(px + w / 2, py + h / 2).0;
            assert_eq!(center, sheet_palette(frame as usize), "frame {frame}");
        }
        let unique_cuts: std::collections::BTreeSet<u32> = cuts.into_iter().collect();
        assert_eq!(evidence.seams.len(), unique_cuts.len());
        for page in evidence.seams.iter().chain(&evidence.beats) {
            assert!(!page.frames.is_empty());
            let metadata = fs::metadata(dir.path().join(&page.file))?;
            assert!(metadata.len() > 0, "{}", page.file);
            let page_png = image::open(dir.path().join(&page.file))?.to_rgb8();
            assert!(page_png.width() > 0 && page_png.height() > 0);
        }
        assert_eq!(evidence.beats.len(), 1);
        assert!(ba_edit::evidence::sheets(dir.path(), 0, &[], &[], read).is_err());
        assert!(ba_edit::evidence::sheets(dir.path(), frames, &[frames], &[], read).is_err());
        assert!(ba_edit::evidence::sheets(dir.path(), frames, &[], &[frames], read).is_err());
    }
    Ok(())
}
