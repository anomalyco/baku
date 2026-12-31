//! Exact integer timeline time: `Tick` in 1/254,016,000,000 s, `Rate` as reduced `p/q` frames per
//! second, and record positions as signed 48 kHz samples. Conversions are exact `i128` rationals,
//! rounded nearest with ties away from zero and checked into `i64`; `Tick` JSON is a number while
//! JavaScript-safe and a decimal string beyond, and `Rate` JSON is `[num, den]`.

use std::fmt;

use anyhow::{Result, anyhow, ensure};
use serde::de;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const SAMPLE_RATE: u32 = 48_000;
pub const TICKS_PER_SECOND: i64 = 254_016_000_000;
const TICKS_PER_SAMPLE: i64 = TICKS_PER_SECOND / SAMPLE_RATE as i64;
const SAMPLES_PER_MINUTE: i64 = SAMPLE_RATE as i64 * 60;
const JS_SAFE: i64 = 9_007_199_254_740_991;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tick(pub i64);

impl Tick {
    pub fn from_samples(samples: i64) -> Result<Self> {
        i64::try_from(samples as i128 * TICKS_PER_SAMPLE as i128)
            .map(Self)
            .map_err(|_| anyhow!("{samples} samples overflow a tick count"))
    }
}

impl Serialize for Tick {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if (-JS_SAFE..=JS_SAFE).contains(&self.0) {
            serializer.serialize_i64(self.0)
        } else {
            serializer.serialize_str(&self.0.to_string())
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TickRepr {
    Number(i64),
    String(String),
}

impl<'de> Deserialize<'de> for Tick {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match TickRepr::deserialize(deserializer)? {
            TickRepr::Number(value) => Ok(Tick(value)),
            TickRepr::String(value) => value.parse().map(Tick).map_err(de::Error::custom),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "[u32; 2]", try_from = "[u32; 2]")]
pub struct Rate {
    pub num: u32,
    pub den: u32,
}

impl Default for Rate {
    fn default() -> Self {
        Self { num: 24, den: 1 }
    }
}

impl Rate {
    pub fn new(num: u32, den: u32) -> Result<Self> {
        ensure!(num > 0 && den > 0, "rate {num}/{den} must be positive");
        let gcd = gcd(num as i128, den as i128) as u32;
        let (num, den) = (num / gcd, den / gcd);
        Ok(Self { num, den })
    }

    pub fn validate(self) -> Result<()> {
        ensure!(self.num > 0 && self.den > 0, "rate {self} must be positive");
        let reduced = gcd(self.num as i128, self.den as i128) == 1;
        ensure!(reduced, "rate {self} is not reduced");
        Ok(())
    }

    pub fn sample(self, frame: i64) -> Result<i64> {
        self.validate()?;
        let n = frame as i128 * SAMPLE_RATE as i128 * self.den as i128;
        div_round(n, self.num as i128, "sample")
    }

    pub fn nearest_frame(self, sample: i64) -> Result<i64> {
        self.validate()?;
        let n = sample as i128 * self.num as i128;
        div_round(n, SAMPLE_RATE as i128 * self.den as i128, "frame")
    }

    pub fn residual(self, sample: i64) -> Result<i64> {
        Ok(self.sample(self.nearest_frame(sample)?)? - sample)
    }

    pub fn tick(self, frame: i64) -> Result<Tick> {
        self.validate()?;
        let n = (frame as i128)
            .checked_mul(TICKS_PER_SECOND as i128)
            .and_then(|n| n.checked_mul(self.den as i128))
            .ok_or_else(|| anyhow!("tick for frame {frame} at {self} overflows"))?;
        Ok(Tick(div_round(n, self.num as i128, "tick")?))
    }
}

impl fmt::Display for Rate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

impl From<Rate> for [u32; 2] {
    fn from(rate: Rate) -> Self {
        [rate.num, rate.den]
    }
}

impl TryFrom<[u32; 2]> for Rate {
    type Error = anyhow::Error;

    fn try_from([num, den]: [u32; 2]) -> Result<Self> {
        Self::new(num, den)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Beat {
    pub id: String,
    pub sample: i64,
    pub bar: u32,
    pub beat: u32,
    pub down: bool,
    pub bpm: [u32; 2],
}

impl Default for Beat {
    fn default() -> Self {
        Self {
            id: String::new(),
            sample: 0,
            bar: 1,
            beat: 1,
            down: true,
            bpm: [120, 1],
        }
    }
}

pub fn infer_tempo(samples: i64, beats: u32) -> Result<[u32; 2]> {
    ensure!(samples > 0 && beats > 0, "tempo needs samples and beats");
    let num = beats as i128 * SAMPLES_PER_MINUTE as i128;
    let gcd = gcd(num, samples as i128);
    let part = |v: i128| u32::try_from(v).map_err(|_| anyhow!("tempo {v} exceeds u32"));
    Ok([part(num / gcd)?, part(samples as i128 / gcd)?])
}

pub fn beat_grid(start: i64, bpm: [u32; 2], beats_per_bar: u32, count: u32) -> Result<Vec<Beat>> {
    ensure!(beats_per_bar > 0, "beats_per_bar must be positive");
    ensure!(bpm[0] > 0 && bpm[1] > 0, "tempo must be positive");
    let gcd = gcd(bpm[0] as i128, bpm[1] as i128) as u32;
    let bpm = [bpm[0] / gcd, bpm[1] / gcd];
    let (num, den) = (bpm[0] as i128, bpm[1] as i128);
    (0..count as i128)
        .map(|i| {
            let offset = div_round(i * SAMPLES_PER_MINUTE as i128 * den, num, "beat")?;
            let sample = start
                .checked_add(offset)
                .ok_or_else(|| anyhow!("beat {i} from {start} overflows a sample position"))?;
            let (bar, beat) = (1 + i / beats_per_bar as i128, 1 + i % beats_per_bar as i128);
            Ok(Beat {
                id: format!("b{bar}.{beat}"),
                sample,
                bar: bar as u32,
                beat: beat as u32,
                down: beat == 1,
                bpm,
            })
        })
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Playback {
    pub start: i64,
    pub consumed: i64,
    pub latency: i64,
    pub presented: u64,
    pub dropped: u64,
    pub seeks: u32,
    pub last: Option<i64>,
}

impl Playback {
    pub fn position(&self) -> i64 {
        self.start
            .saturating_add(self.consumed.saturating_sub(self.latency.max(0)).max(0))
    }

    pub fn frame(&self, rate: Rate) -> Result<i64> {
        let sample = self.position();
        let frame = rate.nearest_frame(sample)?;
        if rate.sample(frame)? <= sample {
            return Ok(frame);
        }
        frame
            .checked_sub(1)
            .ok_or_else(|| anyhow!("frame underflow"))
    }

    pub fn consume(&mut self, samples: i64) -> Result<()> {
        ensure!(samples >= 0, "negative sample count {samples}");
        self.consumed = self
            .consumed
            .checked_add(samples)
            .ok_or_else(|| anyhow!("consumed cursor overflows i64"))?;
        Ok(())
    }

    /// Return a picture only when due. If presentation fell behind, count
    /// skipped pictures; the monotonic audio cursor is never corrected.
    pub fn next_picture(&mut self, rate: Rate) -> Result<Option<i64>> {
        let frame = self.frame(rate)?;
        if let Some(last) = self.last {
            if frame == last {
                return Ok(None);
            }
            self.dropped = self
                .dropped
                .saturating_add(frame.saturating_sub(last).saturating_sub(1).max(0) as u64);
        }
        self.last = Some(frame);
        self.presented = self.presented.saturating_add(1);
        Ok(Some(frame))
    }

    pub fn seek(&mut self, to: i64) {
        self.start = to;
        self.consumed = 0;
        self.last = None;
        self.seeks = self.seeks.saturating_add(1);
    }
}

fn div_round(n: i128, d: i128, what: &str) -> Result<i64> {
    debug_assert!(d > 0);
    let q = n / d;
    let r = n % d;
    let q = if r.abs() * 2 >= d { q + n.signum() } else { q };
    i64::try_from(q).map_err(|_| anyhow!("{what} overflows i64"))
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rate(num: u32, den: u32) -> Rate {
        Rate::new(num, den).unwrap()
    }
    fn eq<A: PartialEq<B> + std::fmt::Debug, B: std::fmt::Debug>(got: A, want: B) {
        assert_eq!(got, want);
    }
    fn bad<T, E>(result: std::result::Result<T, E>) {
        assert!(result.is_err());
    }
    #[test]
    fn rates_and_conversions_are_exact() {
        eq((Rate::default().num, Rate::default().den), (24, 1));
        bad(Rate::new(0, 1));
        bad(Rate { num: 48, den: 2 }.validate());
        let json = serde_json::to_string(&rate(30000, 1001)).unwrap();
        eq(json, "[30000,1001]");
        eq(serde_json::from_str::<Rate>("[48,2]").unwrap(), rate(24, 1));
        let r = Rate::default();
        for (frame, sample) in [(0, 0), (1, 2000), (-1, -2000), (30, 60_000), (-30, -60_000)] {
            eq(r.sample(frame).unwrap(), sample);
            eq(r.nearest_frame(sample).unwrap(), frame);
        }
        eq(r.nearest_frame(1000).unwrap(), 1);
        eq(r.residual(60_043).unwrap(), -43);
        let ntsc = rate(30000, 1001);
        eq(ntsc.sample(1).unwrap(), 1602);
        eq(infer_tempo(24_000, 1).unwrap(), [120, 1]);
        eq(r.tick(1).unwrap(), Tick(10_584_000_000));
        eq(r.tick(-1).unwrap(), Tick(-10_584_000_000));
        eq(rate(30000, 1001).tick(1).unwrap(), Tick(8_475_667_200));
        eq(Tick::from_samples(-1).unwrap(), Tick(-TICKS_PER_SAMPLE));
        bad(r.tick(i64::MAX));
        bad(rate(1, 1).sample(i64::MAX));
    }
    #[test]
    fn tick_json_is_exact_beyond_the_javascript_range() {
        let long = Tick::from_samples(10 * 3600 * SAMPLE_RATE as i64).unwrap();
        assert!(long.0 > JS_SAFE);
        let json = serde_json::to_string(&long).unwrap();
        eq(json, format!(r#""{}""#, long.0));
        for value in [0, -1, JS_SAFE, -JS_SAFE, i64::MAX, i64::MIN] {
            let json = serde_json::to_string(&Tick(value)).unwrap();
            eq(serde_json::from_str::<Tick>(&json).unwrap(), Tick(value));
        }
        bad(serde_json::from_str::<Tick>("1.5"));
    }
    #[test]
    fn beats_grids_and_playback_follow_their_rules() {
        let grid = beat_grid(60_043, [120, 1], 4, 6).unwrap();
        let samples: Vec<_> = grid.iter().map(|b| b.sample).collect();
        let want = [60_043, 84_043, 108_043, 132_043, 156_043, 180_043];
        eq(samples.as_slice(), want.as_slice());
        eq((grid[0].id.as_str(), grid[0].down), ("b1.1", true));
        eq((grid[3].bar, grid[3].beat, grid[3].down), (1, 4, false));
        bad(beat_grid(0, [120, 1], 0, 4));
        assert!(beat_grid(0, [120, 1], 4, 0).unwrap().is_empty());
        let grid = beat_grid(0, [181, 2], 4, 1001).unwrap();
        for i in [0usize, 1, 999, 1000] {
            eq(grid[i].sample, (i as i64 * 5_760_000 + 90) / 181);
        }
        eq(grid[1000].sample, 31_823_204);
        assert_ne!(grid[1000].sample, 1000 * grid[1].sample);
        let parsed: Beat = serde_json::from_str(r#"{"sample":60043}"#).unwrap();
        eq(parsed.bpm, [120, 1]);
        let mut play = Playback {
            start: 100_000,
            latency: 480,
            ..Default::default()
        };
        play.consume(100).unwrap();
        eq(play.position(), 100_000);
        play.consume(480).unwrap();
        let at = (play.position(), play.frame(Rate::default()).unwrap());
        eq(at, (100_100, 50));
        play.seek(60_043);
        eq((play.position(), play.consumed, play.seeks), (60_043, 0, 1));
        play.consume(480 + 2000).unwrap();
        let at = (play.position(), play.frame(Rate::default()).unwrap());
        eq(at, (62_043, 31));
        let mut before = Playback::default();
        before.seek(-60_043);
        before.consume(2000).unwrap();
        let at = (before.position(), before.frame(Rate::default()).unwrap());
        eq(at, (-58_043, -30));
        before.seek(1_999);
        eq(before.frame(Rate::default()).unwrap(), 0);
        before.consume(1).unwrap();
        eq(before.frame(Rate::default()).unwrap(), 1);
        eq(before.next_picture(Rate::default()).unwrap(), Some(1));
        eq(before.next_picture(Rate::default()).unwrap(), None);
        before.consume(6000).unwrap();
        eq(before.next_picture(Rate::default()).unwrap(), Some(4));
        eq((before.dropped, before.position()), (2, 8000));
    }
}
