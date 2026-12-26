//! A held raster pins one immutable blob. Sequences pin one per source slot,
//! without an intermediate PNG conversion or a lossy trip through display RGB.
use crate::{Blob, PngImages, Project, Source, Take};
use anyhow::{Context, Result, ensure};

pub(crate) fn raster_path(path: &str, first: i32, offset: u32) -> Result<String> {
    ensure!(
        !path.is_empty()
            && path.len() <= 4096
            && !path.contains(['\\', ':', '\0'])
            && path.split('/').all(|part| !matches!(part, "" | "." | "..")),
        "expected project-relative raster path"
    );
    let Some(start) = path.find('#') else {
        return Ok(path.to_owned());
    };
    let suffix = path[start..].trim_start_matches('#');
    let width = path.len() - start - suffix.len();
    ensure!(
        width <= 10 && !suffix.contains('#'),
        "expected one run of 1..10 hashes"
    );
    let frame =
        i32::try_from(i64::from(first) + i64::from(offset)).context("raster frame overflow")?;
    Ok(format!("{}{frame:0width$}{suffix}", &path[..start]))
}

impl Project {
    /// Validate all locators before they are used as file-version cache keys.
    /// A single blob holds for the entire take. Other pages cover every slot.
    pub(crate) fn raster_blobs(&self, take: &Take) -> Result<Vec<Blob>> {
        let Source::RasterReel { index } = &take.source else {
            anyhow::bail!("expected raster reel")
        };
        let blobs: Vec<Blob> = self.get_page("rasters", index)?;
        let [a, b] = take.available;
        ensure!(
            a < b
                && b.abs_diff(a) <= 1_000_000
                && (blobs.len() == 1 || blobs.len() == b.abs_diff(a) as usize),
            "incomplete raster page"
        );
        for blob in &blobs {
            Self::validate_locator(blob)?;
            ensure!(blob.bytes <= 128 << 20, "raster byte limit");
        }
        Ok(blobs)
    }

    /// Number only explicit templates. Discovery and conform already resolved
    /// exact file order, including signed handles, repetitions and mixed formats.
    pub(crate) fn seal_raster(&self, take: &mut Take) -> Result<()> {
        let Source::Raster { path, first } = &take.source else {
            return Ok(());
        };
        let [a, b] = take.available;
        ensure!(a < b && b.abs_diff(a) <= 1_000_000, "invalid raster range");
        let slots = b.abs_diff(a) as usize;
        let mut blobs = Vec::new();
        let mut pin = |hint: &str| -> Result<()> {
            let file = self.media(hint)?;
            let data = self.read_local(&file, 128 << 20)?;
            crate::picture::raster_size(&data)?;
            blobs.push(self.ingest_bytes(&data)?);
            Ok(())
        };
        match path {
            PngImages::Path(pattern) => {
                let count = if pattern.contains('#') { slots } else { 1 };
                for i in 0..count {
                    pin(&raster_path(pattern, *first, i.try_into()?)?)?;
                }
            }
            PngImages::List(paths) => {
                ensure!(
                    *first == 0 && (paths.len() == 1 || paths.len() == slots),
                    "raster list must be one still or cover every source slot"
                );
                for path in paths {
                    pin(path)?;
                }
            }
        }
        take.source = Source::RasterReel {
            index: self.put_page("rasters", &blobs)?,
        };
        Ok(())
    }
}
