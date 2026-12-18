//! A held raster pins one immutable blob. Sequences pin one per source slot,
//! without an intermediate PNG conversion or a lossy trip through display RGB.
use crate::{Blob, Project, Source, Take};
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

/// Infer padding from the first file, then verify every expanded path. This
/// also handles the width transition in e.g. shot9.jpg -> shot10.jpg.
pub(crate) fn raster_source(paths: &[String]) -> Result<Source> {
    let path = paths.first().context("missing raster")?;
    ensure!(!path.contains('#'), "ambiguous raster filename");
    let (path, first) = if paths.len() == 1 {
        (path.clone(), 0)
    } else {
        let stem = path.rsplit_once('.').context("missing extension")?.0;
        let end = stem
            .rfind(|c: char| c.is_ascii_digit())
            .context("expected numbered images")?
            + 1;
        let start = stem[..end]
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .len();
        let first = stem[start..end].parse()?;
        let pattern = format!(
            "{}{}{}",
            &path[..start],
            "#".repeat(end - start),
            &path[end..]
        );
        for (i, name) in paths.iter().enumerate() {
            ensure!(
                raster_path(&pattern, first, i.try_into()?)? == *name,
                "expected contiguous numbered images"
            );
        }
        (pattern, first)
    };
    Ok(Source::Raster {
        path,
        first,
        index: String::new(),
    })
}

fn count(path: &str, [a, b]: [i32; 2]) -> Result<usize> {
    ensure!(a < b && b.abs_diff(a) <= 1_000_000, "invalid raster range");
    Ok(if path.contains('#') {
        b.abs_diff(a) as usize
    } else {
        1
    })
}

impl Project {
    /// Verify locators before using them even as file-version cache keys.
    /// The cut verifies original bytes with the same policy as sealed reels.
    pub(crate) fn raster_blobs(&self, take: &Take) -> Result<Vec<Blob>> {
        let Source::Raster { path, index, .. } = &take.source else {
            anyhow::bail!("expected raster")
        };
        let blobs: Vec<Blob> = self.get_page("rasters", index)?;
        ensure!(
            blobs.len() == count(path, take.available)?,
            "incomplete raster page"
        );
        for blob in &blobs {
            Self::validate_locator(blob)?;
            ensure!(blob.bytes <= 128 << 20, "raster byte limit");
        }
        Ok(blobs)
    }

    pub(crate) fn seal_raster(&self, take: &mut Take) -> Result<()> {
        let Source::Raster { path, first, index } = &mut take.source else {
            return Ok(());
        };
        let mut blobs = Vec::new();
        for i in 0..count(path, take.available)? {
            let hint = raster_path(path, *first, i.try_into()?)?;
            let data = self.read_scoped(&hint, 128 << 20)?;
            crate::picture::raster_size(&data)?;
            blobs.push(self.ingest_bytes(&data)?);
        }
        let actual = self.put_page("rasters", &blobs)?;
        ensure!(index.is_empty() || *index == actual, "stale raster index");
        *index = actual;
        Ok(())
    }
}
