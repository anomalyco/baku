//! Edit records are packed in declaration order. All intervals are half-open.
//! A project id is an opaque handle from EditListProjects, never a path.
use super::*;

// The final field is one length-delimited byte slice, not a collection
// of independently decoded records. Check the tighter cap before allocation.
macro_rules! with_bytes {
    ($name:ident { $($field:ident: $ty:ty),+ ; $bytes:ident, $cap:literal }) => {
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name { $(pub $field: $ty,)+ pub $bytes:Vec<u8> }
        impl Wire for $name {
            fn read(d:&mut Decoder<'_>)->Result<Self>{
                $(let $field=d.get()?;)+
                let len=d.get::<u32>()? as usize;
                check(len<=$cap && len<=d.left)?;
                let mut $bytes=vec![0;len];
                d.take(&mut $bytes)?;
                Ok(Self{$($field,)+$bytes})
            }
            fn write(&self,e:&mut Encoder)->Result<()> {
                $(e.put(&self.$field)?;)+
                check(self.$bytes.len()<=$cap)?;
                e.blob(&self.$bytes)
            }
        }
    }
}
record!(EditPeer {
    peer: String,
    name: String
});
with_bytes!(EditCard {
    project_id: String, display_name: String, host_label: String, revision: u64,
    fps_num: u32, fps_den: u32, total_frames: u32, shot_count: u32,
    upgraded_count: u32, editable: bool, last_modified_unix: u64; poster, 16384
});
record!(EditRange {
    start: i32,
    end: i32
});
record!(EditTake {
    id: String, start: i32, end: i32, registered: bool,
    camera: String, lens: f32, objects: Vec<String>, ranges: Vec<EditRange>
});
record!(EditShot { id: String, pick: String, retake: bool, takes: Vec<EditTake> });
record!(EditKnot {
    record: i32,
    source: i32
});
record!(EditClip {
    id: String, shot: String, start: u32, end: u32, source_in: i32, ramp: Vec<EditKnot>
});
with_bytes!(EditStem { id: String, start: i64, duration: i64, gain: f32; peaks, 512 });
record!(EditJob {
    id: u64,
    revision: u64,
    state: u8,
    progress: u32,
    error: String,
    hash: String
});
record!(EditView {
    revision: u64, label: String, timeline: String, editable: bool, fps_num: u32,
    fps_den: u32, total_frames: u32, width: u32, height: u32, clips: Vec<EditClip>,
    shots: Vec<EditShot>, stems: Vec<EditStem>, job: EditJob
});

variants!(EditOp {
    0 => TakePick { shot: String, take: String },
    1 => FlagRetake { shot: String },
    2 => ClearRetake { shot: String },
    3 => TakeAdd { shot: String, take: String, from_take: String }
});
impl Wire for EditOp {
    fn read(d: &mut Decoder<'_>) -> Result<Self> {
        Self::decode(d.get()?, d)
    }
    fn write(&self, e: &mut Encoder) -> Result<()> {
        e.put(&self.op())?;
        self.encode(e)
    }
}

fn name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 256 && !s.chars().any(char::is_control)
}
impl Call {
    pub fn edit_project(&self) -> Option<&str> {
        match self {
            Self::EditSnapshot { project_id, .. }
            | Self::EditFrame { project_id, .. }
            | Self::EditApply { project_id, .. }
            | Self::EditBuild { project_id, .. }
            | Self::EditBuildStatus { project_id } => Some(project_id),
            _ => None,
        }
    }
    pub fn is_edit(&self) -> bool {
        matches!(
            self,
            Self::EditPeers {} | Self::EditPeerNames {} | Self::EditListProjects {}
        ) || self.edit_project().is_some()
    }
    pub(super) fn valid_edit(&self) -> bool {
        if let Some(id) = self.edit_project()
            && (id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return false;
        }
        match self {
            Self::EditFrame {
                shot,
                take,
                max_width,
                max_height,
                format,
                slot,
                ..
            } => {
                name(shot)
                    && name(take)
                    && *max_width <= 8192
                    && *max_height <= 8192
                    && *format <= 3
                    && *slot < 2
            }
            Self::EditApply {
                client_op_id, op, ..
            } => {
                name(client_op_id)
                    && match op {
                        EditOp::TakePick { shot, take } => name(shot) && name(take),
                        EditOp::FlagRetake { shot } | EditOp::ClearRetake { shot } => name(shot),
                        EditOp::TakeAdd {
                            shot,
                            take,
                            from_take,
                        } => name(shot) && name(take) && name(from_take),
                    }
            }
            _ => true,
        }
    }
}
pub(super) fn frame_size(w: u32, h: u32, format: u8, n: usize) -> bool {
    let pixels = u64::from(w) * u64::from(h);
    (1..=8192).contains(&w)
        && (1..=8192).contains(&h)
        && pixels <= 16_777_216
        && (1..=64 * 1024 * 1024).contains(&n)
        && match format {
            0 | 1 => pixels * (3 + u64::from(format)) == n as u64,
            2 | 3 => true,
            _ => false,
        }
}
