use super::*;
use std::collections::BTreeMap;

variants!(Call {
    0x30 => FarmWatch {},
    0x20 => EditPeers {},
    0x21 => EditListProjects {},
    0x22 => EditSnapshot { project_id: String, since_rev: Option<u64> },
    0x23 => EditFrame { project_id: String, shot: String, take: String, source_frame: i32, max_width: u32, max_height: u32, format: u8, slot: u8, generation: u64, prefetch: bool, client_id:u64 },
    0x24 => EditApply { project_id: String, expected_rev: u64, client_op_id: String, op: EditOp },
    0x25 => EditBuild { project_id: String, expected_rev: u64 },
    0x26 => EditBuildStatus { project_id: String },
    0x27 => EditPeerNames {},
    1 => List{},
    2 => Watch { session: String, interval_ms: u32 },
    3 => Snapshot { session: String },
    4 => Preview { session: String, width: u32, height: u32, camera: Option<String> },
    5 => SetFrame { session: String, frame: i32 },
    6 => PlaybackPack { session: String, frame_start: Option<i32>, frame_end: Option<i32>, include_skin: Option<bool> },
    7 => ExtList { session: String },
    8 => ExtPanel { session: String, id: String, selection: Vec<String> },
    9 => ExtInvoke { session: String, id: String, operation: String, input: BinVal },
    10 => Lint { session: String, include_static: bool, top: u32, rig: bool },
    12 => ExtOverlay { session: String, id: String, selection: Vec<String> },
    13 => AnimKeysList { session: String },
    14 => AnimKeysEdit { session: String, operation: String, input: BinVal },
    0x0f => SessionInfo { session: String, want_digest: bool, camera: Option<String> },
    0x10 => RenderFrame {
        session: String,
        frame: i32,
        width: u32,
        height: u32,
        percentage: u32,
        samples: u32,
        engine: u8,
        device: u8,
        file_format: u8,
        film_transparent: bool,
        camera: Option<String>,
        scene: Option<String>,
        passes: Vec<String>,
        path: Option<String>,
        use_cache: bool,
    },
    0x1a => RenderSequence {
        session: String,
        start: Option<i32>,
        end: Option<i32>,
        step: Option<i32>,
        frames: Vec<i32>,
        width: u32,
        height: u32,
        percentage: u32,
        samples: u32,
        engine: u8,
        device: u8,
        file_format: u8,
        film_transparent: bool,
        camera: Option<String>,
        scene: Option<String>,
        passes: Vec<String>,
        output_dir: Option<String>,
        use_cache: bool,
    },
    0x1b => ProgramRun {
        session: String,
        mode: u8,
        program: String,
        cwd: String,
        inputs: Vec<String>,
        args: Vec<ProgramArg>,
        denoise: bool,
        include_qa: bool,
    },
    0x31 => RemoteRun {
        session: String,
        permit: String,
        worker: String,
        bundle_path: String,
        result_path: String,
    },
    0x32 => PullScene {
        session: String,
        permit: String,
        dest_path: String,
    },
    0x33 => RemoteSceneInfo {
        session: String,
    }
});
impl Call {
    pub fn session(&self) -> Option<&str> {
        match self {
            Self::FarmWatch {}
            | Self::List {}
            | Self::EditPeers {}
            | Self::EditPeerNames {}
            | Self::EditListProjects {}
            | Self::EditSnapshot { .. }
            | Self::EditFrame { .. }
            | Self::EditApply { .. }
            | Self::EditBuild { .. }
            | Self::EditBuildStatus { .. } => None,
            Self::Watch { session, .. }
            | Self::Snapshot { session }
            | Self::Preview { session, .. }
            | Self::SetFrame { session, .. }
            | Self::PlaybackPack { session, .. }
            | Self::ExtList { session }
            | Self::ExtPanel { session, .. }
            | Self::ExtInvoke { session, .. }
            | Self::Lint { session, .. }
            | Self::ExtOverlay { session, .. }
            | Self::AnimKeysList { session }
            | Self::AnimKeysEdit { session, .. }
            | Self::SessionInfo { session, .. }
            | Self::RenderFrame { session, .. }
            | Self::RenderSequence { session, .. }
            | Self::ProgramRun { session, .. }
            | Self::RemoteRun { session, .. }
            | Self::PullScene { session, .. }
            | Self::RemoteSceneInfo { session } => Some(session),
        }
    }
    pub fn requires_control(&self) -> bool {
        matches!(
            self,
            Self::SetFrame { .. }
                | Self::ExtInvoke { .. }
                | Self::AnimKeysEdit { .. }
                | Self::EditApply { .. }
                | Self::EditBuild { .. }
                | Self::RenderFrame { .. }
                | Self::RenderSequence { .. }
                | Self::ProgramRun { .. }
                | Self::RemoteRun { .. }
                | Self::PullScene { .. }
        )
    }
    pub(super) fn valid(&self) -> bool {
        if self.is_edit() {
            return self.valid_edit();
        }
        if self
            .session()
            .is_some_and(|s| s.is_empty() || s.contains('\0'))
        {
            return false;
        }
        match self {
            Self::Watch { interval_ms, .. } => matches!(*interval_ms, 0 | 8..=60000),
            Self::Preview {
                width,
                height,
                camera,
                ..
            } => {
                (4..=2048).contains(width)
                    && (4..=2048).contains(height)
                    && width * height <= 1_000_000
                    && camera
                        .as_ref()
                        .is_none_or(|c| !c.is_empty() && !c.contains('\0'))
            }
            Self::SetFrame { frame, .. } => (-1_048_574..=1_048_574).contains(frame),
            Self::PlaybackPack {
                frame_start,
                frame_end,
                include_skin,
                ..
            } => playback::Range {
                frame_start: *frame_start,
                frame_end: *frame_end,
                include_skin: *include_skin,
            }
            .valid(),
            Self::ExtPanel { id, selection, .. } => {
                !id.is_empty() && selection.iter().all(|s| !s.is_empty() && !s.contains('\0'))
            }
            Self::ExtInvoke { id, operation, .. } => !id.is_empty() && !operation.is_empty(),
            Self::ExtOverlay { id, selection, .. } => {
                !id.is_empty() && selection.iter().all(|s| !s.is_empty() && !s.contains('\0'))
            }
            Self::AnimKeysList { .. } => true,
            Self::AnimKeysEdit { operation, .. } => !operation.is_empty(),
            Self::SessionInfo { camera, .. } => {
                camera.as_ref().is_none_or(|c| !c.is_empty() && !c.contains('\0'))
            }
            Self::RenderFrame {
                frame,
                width,
                height,
                percentage,
                samples,
                engine,
                device,
                file_format,
                camera,
                scene,
                passes,
                path,
                ..
            } => {
                let ok_opt = |v: &Option<String>| {
                    v.as_ref().is_none_or(|s| !s.is_empty() && !s.contains('\0'))
                };
                (-1_048_574..=1_048_574).contains(frame)
                    && (*width == 0 || (4..=65_536).contains(width))
                    && (*height == 0 || (4..=65_536).contains(height))
                    && (*percentage == 0 || (1..=32_767).contains(percentage))
                    && (*samples == 0 || (1..=16_777_216).contains(samples))
                    && *engine <= 3
                    && *device <= 4
                    && *file_format <= 2
                    && ok_opt(camera)
                    && ok_opt(scene)
                    && ok_opt(path)
                    && passes.iter().all(|p| !p.is_empty() && !p.contains('\0'))
            }
            Self::RenderSequence {
                start,
                end,
                step,
                frames,
                width,
                height,
                percentage,
                samples,
                engine,
                device,
                file_format,
                camera,
                scene,
                passes,
                output_dir,
                ..
            } => {
                let ok_opt = |v: &Option<String>| {
                    v.as_ref().is_none_or(|s| !s.is_empty() && !s.contains('\0'))
                };
                let ok_frame = |f: &i32| (-1_048_574..=1_048_574).contains(f);
                start.as_ref().is_none_or(ok_frame)
                    && end.as_ref().is_none_or(ok_frame)
                    && step.as_ref().is_none_or(|s| (1..=1_048_574).contains(s))
                    && frames.iter().all(ok_frame)
                    && (*width == 0 || (4..=65_536).contains(width))
                    && (*height == 0 || (4..=65_536).contains(height))
                    && (*percentage == 0 || (1..=32_767).contains(percentage))
                    && (*samples == 0 || (1..=16_777_216).contains(samples))
                    && *engine <= 3
                    && *device <= 4
                    && *file_format <= 2
                    && ok_opt(camera)
                    && ok_opt(scene)
                    && ok_opt(output_dir)
                    && passes.iter().all(|p| !p.is_empty() && !p.contains('\0'))
            }
            Self::ProgramRun {
                mode,
                program,
                cwd,
                inputs,
                args,
                ..
            } => {
                let ok_program = if *mode == 1 {
                    !program.is_empty() && !program.contains('\0')
                } else {
                    !program.trim().is_empty() && !program.contains('\0')
                };
                *mode <= 2
                    && ok_program
                    && !cwd.contains('\0')
                    && inputs.iter().all(|s| !s.is_empty() && !s.contains('\0'))
                    && args.iter().all(|a| {
                        !a.key.is_empty() && !a.key.contains('\0') && !a.value.contains('\0')
                    })
            }
            Self::RemoteRun {
                permit,
                worker,
                bundle_path,
                result_path,
                ..
            } => {
                !permit.contains('\0')
                    && !worker.contains('\0')
                    && !bundle_path.trim().is_empty()
                    && !bundle_path.contains('\0')
                    && !result_path.trim().is_empty()
                    && !result_path.contains('\0')
            }
            Self::PullScene {
                permit, dest_path, ..
            } => {
                !permit.contains('\0')
                    && !dest_path.trim().is_empty()
                    && !dest_path.contains('\0')
            }
            Self::Lint { top, .. } => (0..=1000).contains(top),
            _ => true,
        }
    }
    pub fn accepts(&self, op: u8) -> bool {
        op == 0x80
            || op == 0x81
            || op
                == match self {
                    Self::FarmWatch {} => 0xb0,
                    Self::List {} => 0x82,
                    Self::Watch { .. } => 0x83,
                    _ => self.op() | 0x80,
                }
    }
}

record!(Session {
    name: String,
    peer: String,
    blend_path: String,
    dirty: bool,
    frame: i32,
    readonly: bool
});
record!(PanelSpec {
    title: String,
    icon: Option<String>,
    state_op: String,
    overlay_op: Option<String>,
    drag_op: Option<String>,
    select_op: Option<String>,
    actions: Vec<String>
});
record!(Extension { id: String, version: String, summary: String, operations: Vec<String>, panel: Option<PanelSpec> });
record!(Section { id: String, title: String, collapsible: bool, controls: Vec<Control> });
record!(Choice {
    value: String,
    label: String
});
record!(SegmentedChoice {
    value: String,
    label: String,
    shortcut: Option<String>
});
record!(ToolbarItem {
    id: String,
    label: String,
    shortcut: Option<String>,
    icon: Option<String>,
    active: bool,
    tone: String,
    group: u8,
    op: String,
    input: BinVal
});
record!(Drawer {
    tab: String,
    tab_op: String,
    tabs: Vec<Choice>,
    groups: Vec<DrawerGroup>
});
record!(DrawerGroup {
    id: String,
    title: String,
    action_label: Option<String>,
    action_op: Option<String>,
    action_input: BinVal,
    controls: Vec<Control>
});
record!(InspectorCard {
    title: String,
    subtitle: Option<String>,
    badge: Option<String>,
    badge_tone: Option<String>,
    sections: Vec<Section>
});
record!(OverlayBone { a: [f32;3], b: [f32;3], color: u32, width: f32 });
record!(OverlayHandle {
    id: String,
    label: String,
    pos: [f32;3],
    rot: [f32;4],
    color: u32,
    radius: f32,
    pinned: bool,
    selected: bool,
    gizmo: u8
});
record!(AnimKey { frame: i32, author: u8, ease_in: u8, ease_out: u8 });
record!(AnimTrack {
    actor: String,
    clip: String,
    length: i32,
    fps: f32,
    looping: bool,
    keys: Vec<AnimKey>,
    sparkline: Vec<f32>
});
record!(Finding { severity: u8, code: u32, message: u32, triangle: i32, objects: Vec<u32> });
record!(RenderedFrame { frame: i32, path: String, cached: bool });
record!(ProgramArg { key: String, value: String });
variants!(Control {
    0 => Slider { id: String, label: String, op: String, param: String, value: f32, min: f32, max: f32, step: f32, unit: Option<String> },
    1 => Toggle { id: String, label: String, op: String, param: String, value: bool },
    2 => Select { id: String, label: String, op: String, param: String, value: String, options: Vec<Choice> },
    3 => Color { id: String, label: String, op: String, param: String, value: [f32;3] },
    4 => Button { id: String, label: String, op: String, input: BinVal },
    5 => Readonly { id: String, label: String, value: BinVal },
    6 => Segmented { id: String, label: String, op: String, param: String, value: String, input: BinVal, options: Vec<SegmentedChoice> },
    7 => Number { id: String, label: String, op: String, param: String, value: f32, min: f32, max: f32, step: f32, unit: Option<String> },
    8 => Vec2 { id: String, label: String, op: String, param_x: String, param_y: String, axis_x: String, axis_y: String, value: [f32;2], min: f32, max: f32, step: f32 },
    9 => Badge { id: String, label: String, text: String, tone: String },
    10 => ClipRow { id: String, label: String, selected: bool, looping: bool, tag: Option<String>, select_op: String, input: BinVal, rename_op: Option<String>, duplicate_op: Option<String>, delete_op: Option<String> }
});
impl Wire for Control {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        Self::decode(d.get()?, d)
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.put(&self.op())?;
        self.encode(e)
    }
}
variants!(Response {
    0xb0 => FarmWatch {},
    0xa0 => EditPeers { peers: Vec<String> },
    0xa1 => EditListProjects { projects: Vec<EditCard> },
    0xa2 => EditSnapshot { snapshot: Option<EditView> },
    0xa3 => EditFrame { width: u32, height: u32, format: u8, source_frame: i32, slot: u8, generation: u64, byte_len:u32 },
    0xa4 => EditApply { new_rev: u64, op: EditOp },
    0xa5 => EditBuild { job: EditJob },
    0xa6 => EditBuildStatus { job: EditJob },
    0xa7 => EditPeerNames { names: Vec<EditPeer> },
    0x80 => Error { code: String, message: String, fix_hint: String },
    0x81 => Heartbeat{},
    0x82 => List { sessions: Vec<Session> },
    0x83 => Scene { delta: Delta },
    0x84 => Preview { mime: u8 },
    0x85 => SetFrame { frame: i32, revision: u64 },
    0x86 => PlaybackPack { pack: Pack },
    0x87 => ExtList { extensions: Vec<Extension> },
    0x88 => ExtPanel {
        sections: Vec<Section>,
        toolbar: Vec<ToolbarItem>,
        drawer: Option<Drawer>,
        inspector: Option<InspectorCard>
    },
    0x89 => ExtInvoke { ok: bool, revision: u64, output: BinVal },
    0x8a => Lint { errors: u32, warnings: u32, strings: Vec<String>, findings: Vec<Finding> },
    0x8c => ExtOverlay {
        show_joints: bool,
        studio_floor: bool,
        bones: Vec<OverlayBone>,
        handles: Vec<OverlayHandle>
    },
    0x8d => AnimKeysList { active_clip: String, tracks: Vec<AnimTrack> },
    0x8e => AnimKeysEdit { ok: bool, revision: u64, output: BinVal },
    0x8f => SessionInfo {
        session_id: String,
        pid: u32,
        producer_generation: u64,
        scene: String,
        filepath: String,
        dirty: bool,
        sequence_digest: Option<String>,
    },
    0x90 => RenderFrame {
        path: String,
        frame: i32,
        width: u32,
        height: u32,
        file_format: u8,
        bytes: u64,
        producer_generation: u64,
        cached: bool,
    },
    0x9a => RenderSequence {
        sequence_digest: String,
        producer_generation: u64,
        cached_count: u32,
        rendered_count: u32,
        frames: Vec<RenderedFrame>,
    },
    0x9b => ProgramRun {
        cache_hit: bool,
        compile_ms: f64,
        dlopen_exec_ms: f64,
        sync_ms: f64,
        flush_ms: f64,
        worker_render_ms: f64,
        worker_pid: u32,
        artifact_hash: String,
    },
    0xb1 => RemoteRun {
        ok: bool,
        result_bytes: u64,
    },
    0xb2 => PullScene {
        bytes: u64,
        sha256_hex: String,
    },
    0xb3 => RemoteSceneInfo {
        pinned: bool,
        provider: String,
        preset: String,
        volume_id: String,
        seeder_hex: String,
        manifest_hex: String,
        logical_bytes: u64,
    }
});

#[derive(Debug, PartialEq, Clone)]
pub enum BinVal {
    Null,
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(String),
    Bytes(Vec<u8>),
    Array(Vec<Self>),
    Map(BTreeMap<String, Self>),
}
impl Wire for BinVal {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        Self::decode(d, 1)
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        self.encode(e, 1)
    }
}
impl BinVal {
    fn decode(d: &mut Decoder<'_>, depth: usize) -> Result<Self> {
        check(depth <= MAX_DEPTH)?;
        Ok(match d.get::<u8>()? {
            0 => Self::Null,
            1 => Self::Bool(d.get()?),
            2 => Self::I64(d.get()?),
            3 => Self::F64(d.get()?),
            4 => Self::Str(d.get()?),
            5 => Self::Bytes(d.bytes()?),
            6 => Self::Array(
                (0..d.count()?)
                    .map(|_| Self::decode(d, depth + 1))
                    .collect::<Result<_>>()?,
            ),
            7 => {
                let mut map = BTreeMap::new();
                for _ in 0..d.count()? {
                    let key = d.get()?;
                    check(map.insert(key, Self::decode(d, depth + 1)?).is_none())?;
                }
                Self::Map(map)
            }
            _ => return Err(invalid()),
        })
    }
    fn encode(&self, e: &mut Encoder, depth: usize) -> Result<()> {
        check(depth <= MAX_DEPTH)?;
        match self {
            Self::Null => e.put(&0u8),
            Self::Bool(v) => {
                e.put(&1u8)?;
                e.put(v)
            }
            Self::I64(v) => {
                e.put(&2u8)?;
                e.put(v)
            }
            Self::F64(v) => {
                e.put(&3u8)?;
                e.put(v)
            }
            Self::Str(v) => {
                e.put(&4u8)?;
                e.put(v)
            }
            Self::Bytes(v) => {
                e.put(&5u8)?;
                e.blob(v)
            }
            Self::Array(v) => {
                e.put(&6u8)?;
                e.count(v.len())?;
                v.iter().try_for_each(|x| x.encode(e, depth + 1))
            }
            Self::Map(v) => {
                e.put(&7u8)?;
                e.count(v.len())?;
                for (k, x) in v {
                    e.put(k)?;
                    x.encode(e, depth + 1)?
                }
                Ok(())
            }
        }
    }
}
