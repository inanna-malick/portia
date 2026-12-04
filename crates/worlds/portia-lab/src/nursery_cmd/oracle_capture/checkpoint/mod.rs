//! A completed physical tree is independent of the worker's KV cache. Save its measured rows
//! and evidence as one immutable directory, then resume in the original tree and row order.
mod rejected;
mod source;
mod worker;
#[cfg(any(test, feature = "test-support"))]
pub use source::checkpoint_files;
mod tokenizer;
pub use tokenizer::open_capture_tokenizer;
pub(in crate::nursery_cmd) use tokenizer::{encode_span, mode_first_tokens};
#[cfg(any(test, feature = "test-support"))]
pub use tokenizer::synthetic_router_tokenizer;
pub(super) use portia_arch::bpe_encoder::TokenizerBinding;
pub(super) use tokenizer::CaptureTokenizer;
use super::{
    parallel::{frontier::ReferenceAcquisition, HarvesterShard}, procedural::{rollout::RegisteredReports, ProceduralHarvestWorkUnit}, HarvestGeometrySetup,
    CaptureWorker, OracleCaptureHarvestConfig,
};
use anyhow::{ensure, Context, Result};
use portia_compiler::CaptureRows;
use portia_runtime::hash_local_file_sha256;
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

const MATRIX_FILES: [&str; 4] = ["pre.f64", "residual.f64", "aux-pre.f64", "aux-residual.f64"];

fn matrices(shard: &mut HarvesterShard) -> [&mut CaptureRows; 4] {
    [
        &mut shard.pre_rows,
        &mut shard.res_rows,
        &mut shard.aux_pre_rows,
        &mut shard.aux_res_rows,
    ]
}

#[derive(Serialize, Deserialize)]
struct SavedTree {
    run: String,
    unit: String,
    index: usize,
    rows: [usize; 4],
    width: usize,
    metadata_sha256: String,
    matrix_sha256: [String; 4],
}

fn write_synced<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut writer = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer(&mut writer, value)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(())
}

pub(super) struct Checkpoints {
    _output_lock: File,
    _reference_lock: File,
    dir: PathBuf,
    publication_dir: PathBuf,
    reusable: bool,
    trees_acquired: AtomicUsize,
    trees_reused: AtomicUsize,
    companion_trees_replayed: AtomicUsize,
    pub(super) output: PathBuf,
    pub(super) rollout_reports: RegisteredReports,
    identity: String,
    units: Vec<String>,
    worker_slots: std::collections::BTreeMap<usize, String>,
    width: usize,
}

impl Checkpoints {
    pub(super) fn open<'a, W: CaptureWorker + 'a>(
        output: &Path,
        setup: &HarvestGeometrySetup,
        config: &OracleCaptureHarvestConfig,
        units: &[ProceduralHarvestWorkUnit],
        reference_acquisition: &ReferenceAcquisition,
        workers: impl IntoIterator<Item = (usize, &'a mut W)>,
    ) -> Result<Self> {
        let parts = output.with_added_extension("parts");
        std::fs::create_dir_all(&parts)?;
        File::open(output_parent(output))?.sync_all()?;
        // Keep the lock inode after successful runs so a concurrent writer cannot lock an unlinked inode.
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(parts.join("lock"))?;
        lock.try_lock()
            .with_context(|| format!("capture output {} is already in use", output.display()))?;
        // The frozen reports belong only to this publication. Every reference
        // tree can be reconstructed and authenticated before any report rows
        // are appended to its in-memory copy.
        ensure!(config.rollout_reports.iter().all(|(_, bank)| config.reference_bank_sha256.as_ref().is_none_or(|expected| expected == bank)),
            "rollout report registration differs from the opened reference bank");
        let rollout_reports = RegisteredReports::new(&config.rollout_reports)?;
        let source = source::Source::new(setup, config, units, reference_acquisition, workers)?;
        let identity = source::digest(&source)?;
        let reference_root = if source.stable_producer {
            output_parent(output).join(".portia-reference-captures")
        } else {
            parts.clone()
        };
        std::fs::create_dir_all(&reference_root)?;
        File::open(output_parent(output))?.sync_all()?;
        let dir = source.run_dir(&reference_root, &identity)?;
        std::fs::create_dir_all(&dir)?;
        // Sibling outputs may request the same physical source concurrently.
        // Serialize that source only; unrelated banks and models can acquire in parallel.
        let reference_lock = File::options().create(true).truncate(false).read(true).write(true)
            .open(dir.join("lock"))?;
        reference_lock.lock().with_context(|| format!("locking reference capture {}", dir.display()))?;
        let binding = dir.join("source.json");
        if binding.exists() {
            let value: serde_json::Value =
                serde_json::from_reader(BufReader::new(File::open(&binding)?))?;
            ensure!(
                value == serde_json::to_value(&source)?,
                "saved capture source binding changed"
            );
        } else {
            let staging = tempfile::tempdir_in(&dir)?;
            let staged = staging.path().join("source.json");
            write_synced(&staged, &source)?;
            std::fs::rename(staged, binding)?;
        }
        // Only this run's abandoned, unpublished tree writes are scratch.
        for f in std::fs::read_dir(&dir)? {
            let f = f?;
            if f.file_type()?.is_dir()
                && f.file_name()
                    .to_string_lossy()
                    .starts_with(".tree-pending-")
            {
                std::fs::remove_dir_all(f.path())?;
            }
        }
        File::open(&dir)?.sync_all()?;
        File::open(&reference_root)?.sync_all()?;
        Ok(Self {
            _output_lock: lock,
            _reference_lock: reference_lock,
            dir,
            publication_dir: parts,
            reusable: source.stable_producer,
            trees_acquired: AtomicUsize::new(0),
            trees_reused: AtomicUsize::new(0),
            companion_trees_replayed: AtomicUsize::new(0),
            output: output.to_owned(),
            rollout_reports,
            identity,
            units: source.units,
            worker_slots: source.worker_slots,
            width: setup.expected_hidden_dim,
        })
    }

    pub(super) fn run(
        &self,
        index: usize,
        worker_slot: usize,
        unit: &ProceduralHarvestWorkUnit,
        harvest: impl FnOnce() -> Result<HarvesterShard>,
    ) -> Result<HarvesterShard> {
        if let Some(shard) = self.recover(index)? {
            return Ok(shard);
        }
        let dir = self.dir.join(format!("tree_{index:04}"));
        // An uncommitted tree has no witness for any of its rows. Reacquire
        // that unit; a *committed* checksum mismatch above remains an error.
        if dir.try_exists()? {
            std::fs::remove_dir_all(&dir)
                .with_context(|| format!("discarding incomplete reference tree {}", dir.display()))?;
        }
        let mut shard = match harvest() {
            Ok(shard) => shard,
            Err(error) => {
                if let Err(write_error) = self.record_rejected_thinking(index, worker_slot, unit, &error) {
                    return Err(error.context(format!("persisting rejected thinking observation: {write_error:#}")));
                }
                return Err(error);
            }
        };
        let staging = tempfile::Builder::new()
            .prefix(".tree-pending-")
            .tempdir_in(&self.dir)?;
        let tmp = staging.path();
        shard.write_metadata(tmp)?;
        let metadata_sha256 = hash_local_file_sha256(&tmp.join("metadata.json"))?.0;
        let mut rows = [0; 4];
        let mut matrix_sha256 = std::array::from_fn(|_| String::new());
        for (i, matrix) in matrices(&mut shard).into_iter().enumerate() {
            rows[i] = matrix.len();
            let path = tmp.join(MATRIX_FILES[i]);
            matrix.spill(&path)?;
            File::open(&path)?.sync_all()?;
            matrix_sha256[i] = hash_local_file_sha256(&path)?.0;
        }
        let saved = SavedTree {
            run: self.identity.clone(),
            unit: self.units[index].clone(),
            index,
            rows,
            width: self.width,
            metadata_sha256,
            matrix_sha256,
        };
        write_synced(&tmp.join("complete.json"), &saved)?;
        File::open(tmp)?.sync_all()?;
        std::fs::rename(tmp, &dir)?;
        File::open(&self.dir)?.sync_all()?;
        self.trees_acquired.fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "[oracle-capture] checkpointed tree {} of {} ({} captured rows)",
            index + 1,
            self.units.len(),
            rows[0]
        );
        Ok(shard)
    }

    pub(super) fn recover(&self, index: usize) -> Result<Option<HarvesterShard>> {
        let dir = self.dir.join(format!("tree_{index:04}"));
        if dir.join("complete.json").try_exists()? {
            let shard = self.restore(index, &dir).with_context(|| {
                format!(
                    "invalid completed capture tree {index} at {}",
                    dir.display()
                )
            })?;
            eprintln!(
                "[oracle-capture] recovered tree {} of {}",
                index + 1,
                self.units.len()
            );
            self.trees_reused.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(shard));
        }
        Ok(None)
    }

    pub(super) fn record_companion_replay_count(&self, count: usize) {
        self.companion_trees_replayed.store(count, Ordering::Relaxed);
    }

    pub(super) fn companion_trees_replayed(&self) -> usize {
        self.companion_trees_replayed.load(Ordering::Relaxed)
    }

    pub(super) fn reference_tree_counts(&self) -> (usize, usize) {
        (self.trees_acquired.load(Ordering::Relaxed), self.trees_reused.load(Ordering::Relaxed))
    }

    fn restore(&self, index: usize, dir: &Path) -> Result<HarvesterShard> {
        let saved: SavedTree =
            serde_json::from_reader(BufReader::new(File::open(dir.join("complete.json"))?))?;
        ensure!(
            saved.run == self.identity
                && saved.index == index
                && self.units.get(index) == Some(&saved.unit)
                && saved.width == self.width
                && saved.rows[0] == saved.rows[1]
                && saved.rows[2] == saved.rows[3]
                && saved.rows[2] <= saved.rows[0],
            "capture tree identity or matrix dimensions changed"
        );
        ensure!(
            hash_local_file_sha256(&dir.join("metadata.json"))?.0 == saved.metadata_sha256,
            "capture tree metadata checksum mismatch"
        );
        let mut shard = HarvesterShard::read_metadata(dir)?;
        for (i, matrix) in matrices(&mut shard).into_iter().enumerate() {
            let path = dir.join(MATRIX_FILES[i]);
            ensure!(
                hash_local_file_sha256(&path)?.0 == saved.matrix_sha256[i],
                "capture tree {} checksum mismatch",
                MATRIX_FILES[i]
            );
            *matrix = CaptureRows::open(&path, saved.rows[i], saved.width)?;
        }
        Ok(shard)
    }

    pub(super) fn pending_sidecar(&self) -> PathBuf {
        self.publication_dir.join("activations.pending")
    }

    /// Keep the original filename on fresh captures. When a previous publication still
    /// points to different bytes, publish the new sidecar under its own immutable name.
    pub(super) fn sidecar_name(&self, digest: &str) -> Result<String> {
        let canonical = super::activation_sidecar_name(&self.output)?;
        let path = self.output.with_file_name(&canonical);
        if !self.output.is_file() || !path.exists() {
            return Ok(canonical);
        }
        if hash_local_file_sha256(&path)?.0 == digest {
            return Ok(canonical);
        }
        let name = format!("{canonical}.{digest}.safetensors");
        let existing = self.output.with_file_name(&name);
        if existing.is_file() {
            ensure!(
                hash_local_file_sha256(&existing)?.0 == digest,
                "conflicting published capture sidecar at {}",
                existing.display()
            );
        }
        Ok(name)
    }

    /// Publish complete, fsynced bytes before replacing the one public JSON pointer.
    pub(super) fn publish(&self, sidecar: &str, metadata: &impl Serialize) -> Result<()> {
        let staged = self.publication_dir.join("metadata.pending");
        let mut writer = BufWriter::new(File::create(&staged)?);
        serde_json::to_writer(&mut writer, metadata)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        let matrix = self.pending_sidecar();
        File::open(&matrix)?.sync_all()?;
        let public_dir = File::open(output_parent(&self.output))?;
        std::fs::rename(matrix, self.output.with_file_name(sidecar))?;
        public_dir.sync_all()?;
        std::fs::rename(staged, &self.output)?;
        public_dir.sync_all()?;
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<()> {
        if !self.reusable {
            std::fs::remove_dir_all(&self.dir).context("releasing opaque reference capture")?;
        }
        Ok(())
    }
}

fn output_parent(output: &Path) -> &Path {
    output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacing_a_publication_keeps_prior_sidecar_bytes_readable() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path().join("staged");
        std::fs::create_dir(&dir)?;
        let output = tmp.path().join("capture.json");
        let store = Checkpoints {
            rollout_reports: RegisteredReports::default(),
            _output_lock: File::create_new(tmp.path().join("output-lock"))?,
            _reference_lock: File::create_new(tmp.path().join("reference-lock"))?,
            publication_dir: dir.clone(),
            reusable: true,
            trees_acquired: AtomicUsize::new(0),
            trees_reused: AtomicUsize::new(0),
            companion_trees_replayed: AtomicUsize::new(0),
            dir,
            output: output.clone(),
            identity: String::new(),
            units: Vec::new(),
            worker_slots: Default::default(),
            width: 0,
        };
        std::fs::write(store.pending_sidecar(), b"old weights")?;
        let canonical = store.sidecar_name(&hash_local_file_sha256(&store.pending_sidecar())?.0)?;
        store.publish(&canonical, &canonical)?;
        assert_eq!(canonical, "capture.json.activations.safetensors");
        std::fs::write(store.pending_sidecar(), b"new weights")?;
        let versioned = store.sidecar_name(&hash_local_file_sha256(&store.pending_sidecar())?.0)?;
        assert_ne!(canonical, versioned);
        assert_eq!(
            serde_json::from_reader::<_, String>(File::open(&output)?)?,
            canonical
        );
        store.publish(&versioned, &versioned)?;
        assert_eq!(
            std::fs::read(output.with_file_name(canonical))?,
            b"old weights"
        );
        let published: String = serde_json::from_reader(File::open(&output)?)?;
        assert_eq!(published, versioned);
        assert_eq!(
            std::fs::read(output.with_file_name(published))?,
            b"new weights"
        );
        Ok(())
    }
}
