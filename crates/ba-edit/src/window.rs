//! A single read barrier for all the tracks in a viewport. The opaque
//! continuation is bound to both the revision and the query.
use crate::{
    Chapter, Clip, Note, Project, Range, Timeline,
    mix::Role,
    time::{Beat, Rate},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Window {
    pub revision: u64,
    pub timeline: String,
    pub end: u32,
    pub rate: Rate,
    pub canvas: [u32; 2],
    pub range: Range,
    pub items: Vec<Item>,
    pub next: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Item {
    Overlay {
        overlay: crate::Overlay,
    },
    Clip {
        clip: Clip,
        pick: String,
        take_hash: String,
        available: [i32; 2],
    },
    Take {
        shot: String,
        take: String,
        selected: bool,
        hash: String,
        scene: Option<String>,
        scene_hash: Option<String>,
        available: [i32; 2],
    },
    Chapter {
        chapter: Chapter,
    },
    Beat {
        beat: Beat,
        frame: i64,
        residual: i64,
    },
    Stem {
        id: String,
        media: Option<String>,
        role: Role,
        at: i64,
        samples: u64,
        gain_ratio: [u32; 2],
    },
    Note {
        note: Note,
    },
}

impl Project {
    pub fn edit_get(
        &self,
        range: Option<Range>,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<Window> {
        self.snapshot()?.window(range, None, cursor, limit)
    }
}

impl Timeline {
    /// Repeated scrolls can reuse this immutable snapshot without a filesystem
    /// round-trip. Binary search clip and beat edges; never copy image/PCM data.
    pub fn window(
        &self,
        range: Option<Range>,
        shot: Option<&str>,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<Window> {
        let [a, b] = range.unwrap_or([0, self.end()]);
        const MAX_PAGE: usize = 256;
        ensure!(
            (1..=MAX_PAGE).contains(&limit),
            "edit get --limit must be 1..={MAX_PAGE} (got {limit}); pass the returned next token as --cursor to continue"
        );
        ensure!(
            (a < b || (a == 0 && b == 0 && self.end() == 0)) && b <= self.end(),
            "invalid viewport {a}:{b}: expected 0 <= start < end <= {}",
            self.end()
        );
        let token = ba_data_abi::frames::key("view:v2", &(self.revision, &self.name, a, b, shot))?;
        let offset = match cursor {
            Some(c) => {
                let (guard, index) = c.split_once(':').context("invalid cursor")?;
                ensure!(guard == token, "REV_CONFLICT: stale viewport cursor");
                index.parse::<usize>()?
            }
            None => 0,
        };
        let mut n = 0;
        let mut items = Vec::new();
        let mut next = None;
        let mut push = |item: Item| {
            if n >= offset && items.len() < limit {
                items.push(item);
            } else if items.len() == limit {
                next = Some(format!("{token}:{n}"));
                return false;
            }
            n += 1;
            true
        };
        'page: {
            if let Some(name) = shot {
                let s = self.shots.get(name).context("unknown shot")?;
                for (id, t) in &s.takes {
                    if !push(Item::Take {
                        shot: name.into(),
                        take: id.clone(),
                        selected: *id == s.pick,
                        hash: t.digest()?,
                        scene: t.scene.clone(),
                        scene_hash: t.scene_hash.clone(),
                        available: t.available,
                    }) {
                        break 'page;
                    }
                }
            }
            // A join at c reads BOTH clips on [c-left,c+right). Widen the
            // candidate interval before pagination. Joins cannot overlap,
            // so at most one adjacent clip at either end can contribute.
            let mut start = self.clips.partition_point(|c| c.at[1] <= a);
            if let Some(c) = self.clips.get(start)
                && c.transition
                    .is_some_and(|t| c.at[0].saturating_add(t.right) > a)
            {
                start = start.saturating_sub(1);
            }
            for c in self.clips[start..]
                .iter()
                .take_while(|c| c.at[0].saturating_sub(c.transition.map_or(0, |t| t.left)) < b)
                .filter(|c| shot.is_none_or(|id| id == c.shot))
            {
                let take = self.selected(&c.shot)?;
                if !push(Item::Clip {
                    clip: c.clone(),
                    pick: self.shots[&c.shot].pick.clone(),
                    take_hash: take.digest()?,
                    available: take.available,
                }) {
                    break 'page;
                }
            }
            for note in self
                .notes
                .iter()
                .filter(|n| (a..b).contains(&n.record_frame) && shot.is_none_or(|id| id == n.shot))
            {
                if !push(Item::Note { note: note.clone() }) {
                    break 'page;
                }
            }
            if shot.is_some() {
                break 'page;
            }
            for overlay in self.overlays.iter().filter(|o| o.at[0] < b && o.at[1] > a) {
                if !push(Item::Overlay {
                    overlay: overlay.clone(),
                }) {
                    break 'page;
                }
            }
            for chapter in self.chapters.iter().filter(|c| c.at[0] < b && c.at[1] > a) {
                if !push(Item::Chapter {
                    chapter: chapter.clone(),
                }) {
                    break 'page;
                }
            }
            let (x, y) = (self.rate.sample(a.into())?, self.rate.sample(b.into())?);
            for s in &self.stems {
                if s.at < y
                    && i128::from(s.at) + i128::from(s.samples) > i128::from(x)
                    && !push(Item::Stem {
                        id: s.id.clone(),
                        media: s.media.clone(),
                        role: s.role,
                        at: s.at,
                        samples: s.samples,
                        gain_ratio: s.gain_ratio,
                    })
                {
                    break 'page;
                }
            }
            let start = self.beats.partition_point(|b| b.sample < x);
            for beat in self.beats[start..].iter().take_while(|b| b.sample < y) {
                let frame = self.rate.nearest_frame(beat.sample)?;
                if !push(Item::Beat {
                    beat: beat.clone(),
                    frame,
                    residual: self.rate.sample(frame)? - beat.sample,
                }) {
                    break 'page;
                }
            }
        }
        Ok(Window {
            revision: self.revision,
            timeline: self.name.clone(),
            end: self.end(),
            rate: self.rate,
            canvas: self.canvas,
            range: [a, b],
            items,
            next,
        })
    }
}
