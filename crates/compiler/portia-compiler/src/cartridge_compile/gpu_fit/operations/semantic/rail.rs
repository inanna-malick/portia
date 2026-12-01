//! The normal exporter opens the signed transport archive beside the positive manifest.
use anyhow::{ensure, Context, Result};
use portia_arch::wire::{RailConsumerWitness, RailInitPolicy, WireCartridgeManifestJson};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader},
    path::{Component, Path, PathBuf},
};

fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut BufReader::new(File::open(path)?), &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

pub(super) fn check(source: &Path, w: &RailConsumerWitness) -> Result<PathBuf> {
    let name = Path::new(&w.capture_file);
    ensure!(
        matches!(
            name.components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        ) && name.file_name() == Some(name.as_os_str()),
        "rail capture must be one sibling filename"
    );
    let file = source.join(name);
    ensure!(
        file.symlink_metadata()?.file_type().is_file() && digest(&file)? == w.capture_sha256,
        "rail capture changed or is not a regular sibling"
    );
    Ok(file)
}

pub(in crate::cartridge_compile::gpu_fit) fn publish_sidecars(
    manifest: &WireCartridgeManifestJson,
    source: &Path,
    output: &Path,
) -> Result<()> {
    let dest = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    for pin in &manifest.pin_intents {
        let RailInitPolicy::FittedSemantic(f) = &pin.rail_init else {
            continue;
        };
        let Some(w) = &f.rail else { continue };
        let src = check(source, w)?;
        let target = dest.join(&w.capture_file);
        ensure!(
            output.file_name() != target.file_name(),
            "positive manifest would replace its rail capture"
        );
        if target.try_exists()? {
            check(dest, w)?;
            continue;
        }
        let mut tmp = tempfile::NamedTempFile::new_in(dest)?;
        io::copy(&mut BufReader::new(File::open(src)?), tmp.as_file_mut())?;
        tmp.as_file().sync_all()?;
        ensure!(
            digest(tmp.path())? == w.capture_sha256,
            "rail capture changed during publication"
        );
        if let Err(e) = tmp.persist_noclobber(&target) {
            if e.error.kind() != io::ErrorKind::AlreadyExists {
                return Err(e.error).context("publishing immutable rail capture");
            }
            check(dest, w)?;
        }
    }
    Ok(())
}
