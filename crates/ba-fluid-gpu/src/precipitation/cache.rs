//! `rain.json` seals one lossless file per exposure. RN01 is five little-endian
//! u32s (magic, absolute frame, three record counts), followed by the streaks,
//! water and film as little-endian f32 lanes. No mesh or solver is serialized.
use super::{PrecipitationField, RainConfig, RainFrame, Streak};
use crate::{FluidError, FluidResult, export::all_finite, sequence::Surface};
use bytemuck::{Zeroable, bytes_of, cast_slice, cast_slice_mut};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};
use tempfile::{NamedTempFile, TempPath};

pub const RAIN_MANIFEST: &str = "rain.json";
const VERSION: u32 = 1;
const MANIFEST_LIMIT: u64 = 256 << 20;
type Header = [u32; 5];

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    streaks: u32,
    blake3: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RainSequence {
    version: u32,
    pub config: RainConfig,
    pub first: u32,
    pub last: u32,
    samples: Vec<Sample>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index<T> {
    sequence: T,
    blake3: String,
}

fn invalid(msg: impl Into<String>) -> FluidError {
    FluidError::InvalidGeometry(msg.into())
}

fn json_error(e: serde_json::Error) -> FluidError {
    invalid(format!("{RAIN_MANIFEST}: {e}"))
}

fn frame_file(frame: u32) -> String {
    format!("rain_{frame:04}.bin")
}

fn open_file(path: &Path) -> FluidResult<File> {
    if !path.symlink_metadata()?.is_file() {
        return Err(invalid(format!(
            "not a regular rain cache file: {}",
            path.display()
        )));
    }
    Ok(File::open(path)?)
}

fn check_window(first: u32, last: u32) -> FluidResult<()> {
    if first == 0 || first > last || last > 1_048_574 {
        return Err(FluidError::InvalidConfig(
            "rain requires 1 <= first <= last <= 1048574".into(),
        ));
    }
    Ok(())
}

// Called after config validation bounds the grids. Each has bulk + wave planes.
fn records([x, y]: [u32; 2]) -> u32 {
    2 * x * y
}

fn receiver_counts(c: &RainConfig) -> [u32; 2] {
    [
        c.shallow_water
            .as_ref()
            .map_or(0, |w| records(w.resolution)),
        c.thin_film.as_ref().map_or(0, |f| records(f.resolution)),
    ]
}

fn header(frame: u32, streaks: u32, [water, film]: [u32; 2]) -> Header {
    [u32::from_le_bytes(*b"RN01"), frame, streaks, water, film].map(u32::to_le)
}

fn swap_if_big_endian(values: &mut [f32]) {
    if cfg!(target_endian = "big") {
        for v in values {
            *v = f32::from_bits(v.to_bits().swap_bytes());
        }
    }
}

impl RainFrame {
    pub fn water_surface(&self, config: &RainConfig) -> Option<Surface> {
        let water = config.shallow_water.as_ref()?;
        water.validate().ok()?;
        let cap = water.capillary.as_ref()?;
        if self.water.len() != records(water.resolution) as usize {
            return None;
        }
        let (bulk, wave) = self.water.split_at(self.water.len() / 2);
        // Only a shore needs cut cells and side walls. A continuous patch
        // uses the existing indexed grid with a single thin-wall crossing.
        if cap.pool.is_some()
            || cap.grout.is_some()
            || !cap.bed.is_empty()
            || !water.bed.is_empty()
            || bulk.iter().any(|s| s[0] <= 1e-5)
        {
            return Some(water.surface(&self.water));
        }
        let mut cells = bulk.to_vec();
        for (s, ripple) in cells.iter_mut().zip(wave) {
            s[3] += ripple[0].max(-s[0] + 1e-6);
        }
        let mut surface = water.regular_grid(&cells);
        for (velocity, ripple) in surface.mesh.velocities.iter_mut().zip(wave) {
            velocity[2] = ripple[1];
        }
        surface
            .scalars
            .push(("thickness", bulk.iter().map(|s| s[0]).collect()));
        surface.scalars.push(("wet_mask", vec![1.; bulk.len()]));
        Some(surface)
    }

    pub fn film_surface(&self, config: &RainConfig) -> Option<Surface> {
        let film = config.thin_film.as_ref()?;
        film.validate().ok()?;
        (film.capillary.is_some() && self.film.len() == records(film.resolution) as usize)
            .then(|| film.surface(&self.film, 1e-6, 1.))
    }

    fn planes(&mut self) -> [&mut [f32]; 3] {
        [
            cast_slice_mut(&mut self.streaks),
            cast_slice_mut(&mut self.water),
            cast_slice_mut(&mut self.film),
        ]
    }

    fn check_records(&self) -> FluidResult<()> {
        if self
            .streaks
            .iter()
            .any(|s| s.head[3] <= 0. || s.tail[3] < 0. || !matches!(s.motion[3], 0. | 1. | 2. | 3.))
        {
            return Err(invalid("invalid rain streak width, glint or kind"));
        }
        // The wave plane contains signed displacements, not depths.
        if self.water[..self.water.len() / 2].iter().any(|w| w[0] < 0.)
            || self.film[..self.film.len() / 2]
                .iter()
                .any(|f| f[0] < 0. || !(0.0..=1.).contains(&f[3]))
        {
            return Err(invalid("invalid rain receiver depth or wet mask"));
        }
        Ok(())
    }

    fn write(mut self, file: &mut File, config: &RainConfig) -> FluidResult<Sample> {
        let counts = receiver_counts(config);
        if self.streaks.len() > 5 * config.drops as usize
            || [self.water.len(), self.film.len()] != counts.map(|n| n as usize)
        {
            return Err(invalid("wrong rain render state size"));
        }
        self.check_records()?;
        let streaks = self.streaks.len() as u32;
        let head = header(self.frame, streaks, counts);
        let mut hash = blake3::Hasher::new();
        file.write_all(bytes_of(&head))?;
        hash.update(bytes_of(&head));
        for plane in self.planes() {
            if !all_finite(plane) {
                return Err(invalid("non-finite rain render state"));
            }
            swap_if_big_endian(plane);
            let bytes = cast_slice(plane);
            file.write_all(bytes)?;
            hash.update(bytes);
        }
        file.sync_all()?;
        Ok(Sample {
            streaks,
            blake3: hash.finalize().to_string(),
        })
    }
}

impl RainSequence {
    fn digest(&self) -> FluidResult<String> {
        let mut hash = blake3::Hasher::new();
        serde_json::to_writer(&mut hash, self).map_err(json_error)?;
        Ok(hash.finalize().to_string())
    }

    pub fn bake(
        config: &RainConfig,
        first: u32,
        last: u32,
        dir: &Path,
        cancelled: impl Fn() -> bool,
    ) -> FluidResult<Self> {
        check_window(first, last)?;
        config.validate()?;
        if cancelled() {
            return Err(FluidError::Cancelled);
        }
        fs::create_dir_all(dir)?;
        if !dir.symlink_metadata()?.is_dir() || fs::read_dir(dir)?.next().is_some() {
            return Err(FluidError::InvalidConfig(
                "rain needs a new or empty directory".into(),
            ));
        }

        // Stage under private names until the last cancellation check.
        let mut seal = NamedTempFile::new_in(dir)?;
        if fs::read_dir(dir)?.nth(1).is_some() {
            return Err(invalid("rain cache directory is in use"));
        }
        let mut pending = Vec::new();
        let mut field = PrecipitationField::new(config.clone())?;
        let mut samples = Vec::new();
        for frame in first..=last {
            if cancelled() {
                return Err(FluidError::Cancelled);
            }
            let data = field.frame_until(frame, &cancelled)?;
            let mut file = NamedTempFile::new_in(dir)?;
            samples.push(data.write(file.as_file_mut(), config)?);
            pending.push(file.into_temp_path());
        }
        drop(field);
        let sequence = Self {
            version: VERSION,
            config: config.clone(),
            first,
            last,
            samples,
        };
        let index = Index {
            sequence: &sequence,
            blake3: sequence.digest()?,
        };
        {
            let mut out = BufWriter::new(&mut seal);
            serde_json::to_writer(&mut out, &index).map_err(json_error)?;
            out.flush()?;
        }
        if seal.as_file().metadata()?.len() > MANIFEST_LIMIT {
            return Err(invalid("oversized rain manifest"));
        }
        seal.as_file().sync_all()?;
        if cancelled() {
            return Err(FluidError::Cancelled);
        }
        if fs::read_dir(dir)?.nth(pending.len() + 1).is_some() {
            return Err(invalid("rain cache directory changed during bake"));
        }
        // Only successful, no-clobber installations get rollback guards.
        // Never sweep the destination; the manifest is the commit point.
        let mut owned = Vec::with_capacity(pending.len());
        for (frame, file) in (first..=last).zip(pending) {
            let path = dir.join(frame_file(frame));
            file.persist_noclobber(&path).map_err(|e| e.error)?;
            owned.push(TempPath::try_from_path(path)?);
        }
        seal.persist_noclobber(dir.join(RAIN_MANIFEST))
            .map_err(|e| e.error)?;
        for mut path in owned {
            path.disable_cleanup(true);
        }
        Ok(sequence)
    }

    pub fn open(dir: &Path) -> FluidResult<Self> {
        let file = open_file(&dir.join(RAIN_MANIFEST))?;
        if file.metadata()?.len() > MANIFEST_LIMIT {
            return Err(invalid("oversized rain manifest"));
        }
        let Index { sequence, blake3 }: Index<Self> =
            serde_json::from_reader(BufReader::new(file.take(MANIFEST_LIMIT + 1)))
                .map_err(json_error)?;
        check_window(sequence.first, sequence.last)?;
        sequence.config.validate()?;
        if sequence.version != VERSION
            || sequence.samples.len() != (sequence.last - sequence.first + 1) as usize
            || sequence.samples.iter().any(|s| {
                s.streaks > 5 * sequence.config.drops || blake3::Hash::from_hex(&s.blake3).is_err()
            })
        {
            return Err(invalid("invalid or unsupported rain manifest"));
        }
        if sequence.digest()? != blake3 {
            return Err(invalid("rain manifest checksum mismatch"));
        }
        Ok(sequence)
    }

    pub fn load(&self, dir: &Path, frame: u32) -> FluidResult<RainFrame> {
        check_window(self.first, self.last)?;
        if !(self.first..=self.last).contains(&frame) {
            return Err(invalid(format!("rain frame {frame} outside cache range")));
        }
        // Public configuration may have changed since open.
        self.config.validate()?;
        let sample = self
            .samples
            .get((frame - self.first) as usize)
            .filter(|s| s.streaks <= 5 * self.config.drops)
            .ok_or_else(|| invalid("missing or oversized rain sample"))?;
        let [water, film] = receiver_counts(&self.config);
        let expected = header(frame, sample.streaks, [water, film]);
        let mut file = open_file(&dir.join(frame_file(frame)))?;
        let mut head = [0u32; 5];
        file.read_exact(cast_slice_mut(&mut head))?;
        let mut lanes = 12 * sample.streaks + 4 * (water + film);
        let offset = size_of::<Header>() as u64;
        if head != expected || file.metadata()?.len() != offset + 4 * u64::from(lanes) {
            return Err(invalid("wrong rain frame header or length"));
        }

        // Preflight in bounded scratch before allocating any render arrays.
        // Recheck the digest during the direct, aligned read to catch changes.
        let mut hash = blake3::Hasher::new();
        hash.update(bytes_of(&head));
        let mut chunk = [0f32; 16384];
        while lanes != 0 {
            let n = chunk.len().min(lanes as usize);
            let values = &mut chunk[..n];
            file.read_exact(cast_slice_mut(values))?;
            hash.update(cast_slice(values));
            swap_if_big_endian(values);
            if !all_finite(values) {
                return Err(invalid("non-finite rain cache data"));
            }
            lanes -= n as u32;
        }
        let digest = hash.finalize();
        if digest.to_hex().as_str() != sample.blake3 {
            return Err(invalid("rain frame checksum mismatch"));
        }
        file.seek(SeekFrom::Start(offset))?;
        let mut data = RainFrame {
            frame,
            streaks: vec![Streak::zeroed(); sample.streaks as usize],
            water: vec![[0.; 4]; water as usize],
            film: vec![[0.; 4]; film as usize],
        };
        let mut check = blake3::Hasher::new();
        check.update(bytes_of(&head));
        for plane in data.planes() {
            file.read_exact(cast_slice_mut(plane))?;
            check.update(cast_slice(plane));
            swap_if_big_endian(plane);
        }
        if check.finalize() != digest || file.read(&mut [0])? != 0 {
            return Err(invalid("rain frame changed during read"));
        }
        data.check_records()?;
        Ok(data)
    }

    pub fn summary(&self) -> Value {
        let frames = self.samples.len() as u64;
        let streaks: u64 = self.samples.iter().map(|s| u64::from(s.streaks)).sum();
        let first = frame_file(self.first);
        let mut layers = json!({"rain": {
            "frames": frames, "first": first, "streaks": streaks,
            "bytes": frames * size_of::<Header>() as u64 + streaks * size_of::<Streak>() as u64,
            "nonempty": self.samples.iter().filter(|s| s.streaks != 0).count(),
            "attributes": ["rain_weight", "rain_kind"],
        }});
        for (name, n) in ["shallow_water", "thin_film"]
            .into_iter()
            .zip(receiver_counts(&self.config))
        {
            if n > 0 {
                layers[name] =
                    json!({"frames":frames, "first":first, "bytes":frames * u64::from(n) * 16});
            }
        }
        layers
    }
}
