use crate::checkpoint::{DestinationInit, PlannedRewrite, Preflight, Shard};
use crate::read::{discover, exists};
use crate::{
    mmap, tensor, CheckpointPatchPlan, CheckpointTopology, OutputStrategy, PatchReceipt,
    ShardDisposition, ShardReceipt, SurgeonError,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

fn io_error(path: &Path, source: io::Error) -> SurgeonError {
    SurgeonError::Io {
        path: path.into(),
        source,
    }
}
fn format_error(path: &Path) -> SurgeonError {
    SurgeonError::SafetensorsFormat {
        path: path.into(),
        message: "byte accounting overflow".into(),
    }
}
fn delta(path: &Path, after: u64, before: u64) -> Result<i64, SurgeonError> {
    i64::try_from(i128::from(after) - i128::from(before)).map_err(|_| format_error(path))
}
struct HashWriter<W> {
    inner: W,
    hash: Sha256,
}
impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
fn hash_file(path: &Path) -> Result<String, SurgeonError> {
    let file = File::open(path).map_err(|e| io_error(path, e))?;
    let len = file.metadata().map_err(|e| io_error(path, e))?.len();
    let mut reader = mmap::Reader::new(&file, path)?;
    let mut sink = HashWriter {
        inner: io::sink(),
        hash: Sha256::new(),
    };
    reader.copy_range(
        0,
        usize::try_from(len).map_err(|_| format_error(path))?,
        &mut sink,
    )?;
    Ok(format!("{:x}", sink.hash.finalize()))
}
fn rewrite(
    shard: &Shard,
    planned: &PlannedRewrite,
    dest: &Path,
    plan: &CheckpointPatchPlan,
) -> Result<String, SurgeonError> {
    let bytes = &planned.header_bytes;
    let temporary = tempfile::NamedTempFile::new_in(dest.parent().expect("staging directory"))
        .map_err(|e| io_error(dest, e))?;
    let file = temporary.reopen().map_err(|e| io_error(dest, e))?;
    let mut writer = HashWriter {
        inner: BufWriter::with_capacity(1024 * 1024, file),
        hash: Sha256::new(),
    };
    writer
        .write_all(&(bytes.len() as u64).to_le_bytes())
        .map_err(|e| io_error(dest, e))?;
    writer.write_all(bytes).map_err(|e| io_error(dest, e))?;
    let input = File::open(&shard.path).map_err(|e| io_error(&shard.path, e))?;
    let mut reader = mmap::Reader::new(&input, &shard.path)?;
    let mut buffer = vec![0; tensor::BUFFER_BYTES];
    for (name, info) in &shard.tensors {
        match plan.edits.get(name) {
            Some(edit) => tensor::write(
                name,
                info,
                &mut reader,
                shard.data_start,
                edit,
                &mut buffer,
                &mut writer,
            )?,
            None => reader.copy_range(
                shard.data_start + info.data_offsets.0 as u64,
                info.data_offsets.1 - info.data_offsets.0,
                &mut writer,
            )?,
        }
    }
    writer.flush().map_err(|e| io_error(dest, e))?;
    writer
        .inner
        .get_ref()
        .sync_all()
        .map_err(|e| io_error(dest, e))?;
    let hash = format!("{:x}", writer.hash.finalize());
    drop(writer.inner);
    temporary
        .persist(dest)
        .map_err(|e| io_error(dest, e.error))?;
    Ok(hash)
}
fn link_or_copy(
    source: &Path,
    dest: &Path,
    strategy: OutputStrategy,
) -> Result<ShardDisposition, SurgeonError> {
    link_with(source, dest, strategy, |a, b| fs::hard_link(a, b))
}
fn sync_staged_file(path: &Path) -> Result<(), SurgeonError> {
    let f = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .or_else(|_| File::open(path))
        .map_err(|e| io_error(path, e))?;
    f.sync_all().map_err(|e| io_error(path, e))
}

fn read_metadata_from_open_reader(
    reader: &mut mmap::Reader<'_>,
    file_len: u64,
    path: &Path,
) -> Result<(u64, safetensors::tensor::Metadata), SurgeonError> {
    const MAX_HEADER_BYTES: u64 = 100_000_000;
    if file_len < 8 {
        return Err(SurgeonError::OpenFdVerificationFailed {
            path: path.to_path_buf(),
            detail: "staged shard is shorter than 8-byte header prefix".to_owned(),
        });
    }
    let mut prefix = [0u8; 8];
    reader.read_exact(0, &mut prefix)?;
    let header_len_u64 = u64::from_le_bytes(prefix);
    if header_len_u64 > MAX_HEADER_BYTES {
        return Err(SurgeonError::OpenFdVerificationFailed {
            path: path.to_path_buf(),
            detail: format!("staged safetensors header ({header_len_u64}) exceeds 100,000,000 bytes"),
        });
    }
    let data_start = header_len_u64.saturating_add(8);
    if data_start > file_len {
        return Err(SurgeonError::OpenFdVerificationFailed {
            path: path.to_path_buf(),
            detail: format!("header data_start ({data_start}) exceeds file_len ({file_len})"),
        });
    }
    let header_len = usize::try_from(header_len_u64).map_err(|_| format_error(path))?;
    let mut header_bytes = vec![0u8; header_len];
    reader.read_exact(8, &mut header_bytes)?;
    let meta: safetensors::tensor::Metadata =
        serde_json::from_slice(&header_bytes).map_err(|e| SurgeonError::OpenFdVerificationFailed {
            path: path.to_path_buf(),
            detail: format!("invalid safetensors header JSON: {e}"),
        })?;
    let data_len = u64::try_from(meta.data_len()).map_err(|_| format_error(path))?;
    if data_start.checked_add(data_len) != Some(file_len) {
        return Err(SurgeonError::OpenFdVerificationFailed {
            path: path.to_path_buf(),
            detail: format!(
                "header data_start ({data_start}) + data_len ({data_len}) != file_len ({file_len})"
            ),
        });
    }
    Ok((data_start, meta))
}

fn link_with(
    source: &Path,
    dest: &Path,
    strategy: OutputStrategy,
    hard_link: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> Result<ShardDisposition, SurgeonError> {
    match strategy {
        OutputStrategy::ShareUnmodifiedShards => {
            let canonical = fs::canonicalize(source).map_err(|e| io_error(source, e))?;
            match hard_link(&canonical, dest) {
                Ok(()) => return Ok(ShardDisposition::UnmodifiedHardlinked),
                Err(e) if e.kind() == io::ErrorKind::CrossesDevices => {
                    // Cross-device references survive the staging-directory rename. Only a
                    // content-addressed immutable input may back an installed checkpoint.
                    let digest = hash_file(&canonical)?;
                    if canonical.file_name().and_then(|name| name.to_str()) != Some(&digest) {
                        return Err(SurgeonError::OpenFdVerificationFailed {
                            path: canonical,
                            detail: "cross-filesystem sharing requires a SHA-256-named source blob; stage alongside the source or request a portable copy".into(),
                        });
                    }
                    #[cfg(unix)]
                    std::os::unix::fs::symlink(&canonical, dest).map_err(|e| io_error(dest, e))?;
                    #[cfg(windows)]
                    std::os::windows::fs::symlink_file(&canonical, dest).map_err(|e| io_error(dest, e))?;
                    return Ok(ShardDisposition::UnmodifiedReferenced);
                }
                Err(e) => return Err(io_error(dest, e)),
            }
        }
        OutputStrategy::CopyUnmodifiedShards => {}
    }
    fs::copy(source, dest).map_err(|e| io_error(dest, e))?;
    sync_staged_file(dest)?;
    Ok(ShardDisposition::UnmodifiedCopied)
}
fn json_file(path: &Path, value: &serde_json::Value) -> Result<(), SurgeonError> {
    let mut file = File::create(path).map_err(|e| io_error(path, e))?;
    serde_json::to_writer(&mut file, value).map_err(|source| SurgeonError::Json {
        path: path.into(),
        source,
    })?;
    file.sync_all().map_err(|e| io_error(path, e))
}
fn stage_all(
    mut pre: Preflight,
    plan: &CheckpointPatchPlan,
) -> Result<(tempfile::TempDir, PathBuf, DestinationInit, PatchReceipt), SurgeonError> {
    let parent = pre.output_dir.parent().unwrap_or(Path::new("."));
    let stage = tempfile::Builder::new()
        .prefix(".safetensors-surgeon-stage-")
        .tempdir_in(parent)
        .map_err(|e| io_error(parent, e))?;
    let mut receipts = Vec::new();
    let mut total = 0u64;
    for shard in &pre.shards {
        let dest = stage.path().join(&shard.filename);
        let (sha256, payload, disposition) = if let Some(planned) = &shard.rewrite {
            (
                rewrite(shard, planned, &dest, plan)?,
                planned.payload_bytes,
                ShardDisposition::Rewritten,
            )
        } else {
            let disp = link_or_copy(&shard.path, &dest, plan.output_strategy)?;
            (
                hash_file(&dest)?,
                shard
                    .tensors
                    .values()
                    .map(|t| (t.data_offsets.1 - t.data_offsets.0) as u64)
                    .sum(),
                disp,
            )
        };
        total = total
            .checked_add(payload)
            .ok_or_else(|| format_error(&dest))?;
        let bytes = fs::metadata(&dest).map_err(|e| io_error(&dest, e))?.len();
        receipts.push(ShardReceipt {
            filename: shard.filename.clone(),
            disposition,
            bytes,
            input_bytes: shard.bytes,
            byte_delta: delta(&dest, bytes, shard.bytes)?,
            sha256,
        });
    }
    for (name, source) in &pre.auxiliaries {
        let dest = stage.path().join(name);
        fs::copy(source, &dest).map_err(|e| io_error(&dest, e))?;
        sync_staged_file(&dest)?;
    }
    if let Some(config) = &pre.config {
        json_file(&stage.path().join("config.json"), config)?;
    }
    if let Some(index) = pre.index.as_mut() {
        index["metadata"]["total_size"] = total.into();
        json_file(&stage.path().join("model.safetensors.index.json"), index)?;
    }
    let receipt = PatchReceipt {
        topology: if pre.index.is_some() {
            CheckpointTopology::ShardedIndex
        } else {
            CheckpointTopology::SingleFile
        },
        total_tensor_bytes: total,
        total_input_tensor_bytes: pre.total_tensor_bytes,
        tensor_byte_delta: delta(&pre.output_dir, total, pre.total_tensor_bytes)?,
        tensors_modified: plan.edits.len(),
        shards: receipts,
    };
    Ok((stage, pre.output_dir, pre.destination_init, receipt))
}

pub(crate) fn apply(
    pre: Preflight,
    plan: &CheckpointPatchPlan,
) -> Result<PatchReceipt, SurgeonError> {
    let (stage, output_dir, destination_init, receipt) = stage_all(pre, plan)?;
    match destination_init {
        DestinationInit::CreateViaRename => {
            fs::rename(stage.path(), &output_dir).map_err(|e| io_error(&output_dir, e))?;
            let _ = stage.keep();
        }
        DestinationInit::PopulateExistingEmptyDir => {
            publish_empty(stage.path(), &output_dir, |a, b| fs::rename(a, b))?;
        }
    }
    Ok(receipt)
}

/// Staged sibling-directory checkpoint handle supporting pre-publish metadata/tokenizer writes,
/// open-FD SHA-256 & header reload verification, and atomic no-clobber publication (`R2-16`).
pub struct StagedCheckpointPublication {
    stage_dir: tempfile::TempDir,
    output_dir: PathBuf,
    receipt: PatchReceipt,
}

pub(crate) fn stage(
    pre: Preflight,
    plan: &CheckpointPatchPlan,
) -> Result<StagedCheckpointPublication, SurgeonError> {
    let (stage_dir, output_dir, destination_init, receipt) = stage_all(pre, plan)?;
    debug_assert_eq!(destination_init, DestinationInit::CreateViaRename);
    Ok(StagedCheckpointPublication {
        stage_dir,
        output_dir,
        receipt,
    })
}

impl StagedCheckpointPublication {
    #[inline]
    #[must_use]
    pub fn stage_dir(&self) -> &Path {
        self.stage_dir.path()
    }

    #[inline]
    #[must_use]
    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    #[inline]
    #[must_use]
    pub const fn patch_receipt(&self) -> &PatchReceipt {
        &self.receipt
    }

    /// Verify every staged `.safetensors` shard on an open `File` descriptor (SHA-256 + header/offset
    /// reload) and verify `config.json`, `model.safetensors.index.json`, and `tokenizer.json` before
    /// publishing `stage_dir` to `output_dir`.
    pub fn verify_open_fds_and_reload_headers(&self) -> Result<(), SurgeonError> {
        let mut discovered_owners = BTreeMap::new();
        let mut sum_tensor_bytes = 0u64;
        for shard_rec in &self.receipt.shards {
            let shard_path = self.stage_dir.path().join(&shard_rec.filename);
            let file = File::open(&shard_path).map_err(|e| io_error(&shard_path, e))?;
            file.sync_all().map_err(|e| io_error(&shard_path, e))?;
            let file_len = file.metadata().map_err(|e| io_error(&shard_path, e))?.len();
            if file_len != shard_rec.bytes {
                return Err(SurgeonError::OpenFdVerificationFailed {
                    path: shard_path,
                    detail: format!(
                        "staged shard byte length ({file_len}) != receipt ({})",
                        shard_rec.bytes
                    ),
                });
            }
            let mut reader = mmap::Reader::new(&file, &shard_path)?;
            let mut sink = HashWriter {
                inner: io::sink(),
                hash: Sha256::new(),
            };
            reader.copy_range(
                0,
                usize::try_from(file_len).map_err(|_| format_error(&shard_path))?,
                &mut sink,
            )?;
            let actual_sha = format!("{:x}", sink.hash.finalize());
            if actual_sha != shard_rec.sha256 {
                return Err(SurgeonError::OpenFdVerificationFailed {
                    path: shard_path,
                    detail: format!(
                        "open-FD SHA-256 ({actual_sha}) != receipt ({})",
                        shard_rec.sha256
                    ),
                });
            }
            let (data_start, meta) =
                read_metadata_from_open_reader(&mut reader, file_len, &shard_path)?;
            let mut shard_payload_bytes = 0u64;
            for (t_name, info) in meta.tensors() {
                if info.data_offsets.1 < info.data_offsets.0 {
                    return Err(SurgeonError::OpenFdVerificationFailed {
                        path: shard_path.clone(),
                        detail: format!("invalid offsets on tensor {t_name:?}"),
                    });
                }
                let t_len = (info.data_offsets.1 - info.data_offsets.0) as u64;
                shard_payload_bytes = shard_payload_bytes
                    .checked_add(t_len)
                    .ok_or_else(|| format_error(&shard_path))?;
                if discovered_owners
                    .insert(t_name.clone(), shard_rec.filename.clone())
                    .is_some()
                {
                    return Err(SurgeonError::OpenFdVerificationFailed {
                        path: shard_path.clone(),
                        detail: format!("duplicate tensor {t_name:?} across staged shards"),
                    });
                }
            }
            if data_start.saturating_add(shard_payload_bytes) != file_len {
                return Err(SurgeonError::OpenFdVerificationFailed {
                    path: shard_path,
                    detail: format!(
                        "header data_start ({data_start}) + payload ({shard_payload_bytes}) != file_len ({file_len})"
                    ),
                });
            }
            sum_tensor_bytes = sum_tensor_bytes
                .checked_add(shard_payload_bytes)
                .ok_or_else(|| format_error(&shard_path))?;
        }
        if sum_tensor_bytes != self.receipt.total_tensor_bytes {
            return Err(SurgeonError::OpenFdVerificationFailed {
                path: self.stage_dir.path().to_path_buf(),
                detail: format!(
                    "summed staged tensor payload ({sum_tensor_bytes}) != receipt ({})",
                    self.receipt.total_tensor_bytes
                ),
            });
        }

        let (idx_opt, weight_map, _) = discover(self.stage_dir.path())?;
        if idx_opt.is_some() && weight_map != discovered_owners {
            return Err(SurgeonError::OpenFdVerificationFailed {
                path: self.stage_dir.path().join("model.safetensors.index.json"),
                detail: "staged index weight_map mismatches staged shard headers".to_owned(),
            });
        }

        for json_name in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "portia_model_provenance.json",
            "portia_export_receipt.json",
        ] {
            let p = self.stage_dir.path().join(json_name);
            if exists(&p)? {
                sync_staged_file(&p)?;
                let f = File::open(&p).map_err(|e| io_error(&p, e))?;
                let val: serde_json::Value =
                    serde_json::from_reader(f).map_err(|source| SurgeonError::Json {
                        path: p.clone(),
                        source,
                    })?;
                if !val.is_object() {
                    return Err(SurgeonError::OpenFdVerificationFailed {
                        path: p,
                        detail: format!("{json_name} root must be a JSON object"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Publish the staged directory to `output_dir` via a single no-clobber directory rename (`R2-16`).
    pub fn publish_no_clobber(self) -> Result<PatchReceipt, SurgeonError> {
        publish_checkpoint_dir_no_clobber(self.stage_dir.path(), &self.output_dir)?;
        let _ = self.stage_dir.keep();
        Ok(self.receipt)
    }
}

/// Promote a completed, verified checkpoint using the same no-clobber publication as a staged patch.
pub fn publish_checkpoint_dir_no_clobber(stage: &Path, output: &Path) -> Result<(), SurgeonError> {
    if let Ok(dir) = File::open(stage) {
        let _ = dir.sync_all();
    }
    rename_dir_no_clobber(stage, output)?;
    let mut parents = std::collections::BTreeSet::new();
    parents.extend(stage.parent());
    parents.extend(output.parent());
    for parent in parents {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

fn rename_dir_no_clobber(stage: &Path, output: &Path) -> Result<(), SurgeonError> {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        #[cfg(target_arch = "x86_64")]
        const SYS_RENAMEAT2: std::ffi::c_long = 316;
        #[cfg(target_arch = "aarch64")]
        const SYS_RENAMEAT2: std::ffi::c_long = 276;
        const AT_FDCWD: std::ffi::c_int = -100;
        const RENAME_NOREPLACE: std::ffi::c_uint = 1;

        extern "C" {
            fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
        }

        if let (Ok(src_c), Ok(dst_c)) = (
            CString::new(stage.as_os_str().as_bytes()),
            CString::new(output.as_os_str().as_bytes()),
        ) {
            // SAFETY: `src_c` and `dst_c` are valid NUL-terminated C strings borrowed for the duration
            // of the kernel `renameat2(AT_FDCWD, src, AT_FDCWD, dst, RENAME_NOREPLACE)` syscall.
            let rc = unsafe {
                syscall(
                    SYS_RENAMEAT2,
                    AT_FDCWD,
                    src_c.as_ptr(),
                    AT_FDCWD,
                    dst_c.as_ptr(),
                    RENAME_NOREPLACE,
                )
            };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::AlreadyExists {
                return Err(SurgeonError::DestinationAlreadyExists {
                    path: output.to_path_buf(),
                });
            }
            if !matches!(err.raw_os_error(), Some(22 | 38 | 95)) {
                return Err(io_error(output, err));
            }
        }
    }

    if exists(output)? {
        return Err(SurgeonError::DestinationAlreadyExists {
            path: output.to_path_buf(),
        });
    }
    fs::rename(stage, output).map_err(|e| {
        if e.kind() == io::ErrorKind::AlreadyExists {
            SurgeonError::DestinationAlreadyExists {
                path: output.to_path_buf(),
            }
        } else {
            io_error(output, e)
        }
    })
}

fn publish_empty(
    stage: &Path,
    output: &Path,
    mut rename: impl FnMut(&Path, &Path) -> io::Result<()>,
) -> Result<(), SurgeonError> {
    let mut names: Vec<_> = fs::read_dir(stage)
        .map_err(|e| io_error(stage, e))?
        .map(|entry| entry.map(|e| e.file_name()))
        .collect::<Result<_, _>>()
        .map_err(|e| io_error(stage, e))?;
    names.sort_by_key(|name| {
        (
            name == "config.json" || name == "model.safetensors.index.json",
            name.clone(),
        )
    });
    let mut published = Vec::new();
    for name in names {
        let dest = output.join(&name);
        if let Err(e) = rename(&stage.join(&name), &dest) {
            let mut cleanup_error = None;
            for path in published {
                if let Err(error) = fs::remove_file(path) {
                    cleanup_error.get_or_insert(error);
                }
            }
            if let Some(error) = cleanup_error {
                return Err(io_error(output, error));
            }
            return Err(io_error(&dest, e));
        }
        published.push(dest);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_header_matches_emitted_mixed_tensor_shard() {
        use crate::{checkpoint::preflight, RowFill, TensorEdit};
        use safetensors::{tensor::TensorView, Dtype, SafeTensors};
        let input = tempfile::tempdir().unwrap();
        let parent = tempfile::tempdir().unwrap();
        let dest = parent.path().join("output");
        let floats = 2f32.to_le_bytes();
        let half = half::f16::from_f32(3.).to_le_bytes();
        let nan = 0x7fc1u16.to_le_bytes();
        let tensors = [
            (
                "a",
                TensorView::new(Dtype::F32, vec![1, 1], &floats).unwrap(),
            ),
            (
                "b",
                TensorView::new(Dtype::U8, vec![3], &[7, 8, 9]).unwrap(),
            ),
            ("c", TensorView::new(Dtype::F16, vec![1, 1], &half).unwrap()),
            ("d", TensorView::new(Dtype::BF16, vec![1, 1], &nan).unwrap()),
        ];
        fs::write(
            input.path().join("model.safetensors"),
            safetensors::serialize(tensors, None).unwrap(),
        )
        .unwrap();
        let mut plan = CheckpointPatchPlan::default();
        assert!(preflight(input.path(), &dest, &plan).unwrap().shards[0]
            .rewrite
            .is_none());
        for name in ["a", "c"] {
            plan.insert_edit(
                name,
                TensorEdit::AddDense2D {
                    rows: 1,
                    cols: 1,
                    delta_row_major: vec![0.5],
                },
            )
            .unwrap();
        }
        plan.insert_edit(
            "d",
            TensorEdit::AppendRows2D {
                fill: RowFill::Values {
                    added_rows: std::num::NonZeroUsize::new(1).unwrap(),
                    data: vec![4.],
                },
            },
        )
        .unwrap();
        let pre = preflight(input.path(), &dest, &plan).unwrap();
        let planned = pre.shards[0].rewrite.as_ref().unwrap();
        let header = planned.header_bytes.clone();
        let payload_bytes = planned.payload_bytes;
        assert_eq!(header.len() % 8, 0);
        let receipt = apply(pre, &plan).unwrap();
        let bytes = fs::read(dest.join("model.safetensors")).unwrap();
        assert_eq!(
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            header.len() as u64
        );
        assert_eq!(&bytes[8..8 + header.len()], header);
        assert_eq!(receipt.total_tensor_bytes, payload_bytes);
        assert_eq!(bytes.len() as u64, 8 + header.len() as u64 + payload_bytes);
        let parsed = SafeTensors::deserialize(&bytes).unwrap();
        assert_eq!(parsed.tensor("a").unwrap().data(), 2.5f32.to_le_bytes());
        assert_eq!(parsed.tensor("b").unwrap().data(), [7, 8, 9]);
        assert_eq!(
            parsed.tensor("c").unwrap().data(),
            half::f16::from_f32(3.5).to_le_bytes()
        );
        let appended = [nan, half::bf16::from_f32(4.).to_le_bytes()].concat();
        assert_eq!(parsed.tensor("d").unwrap().data(), appended);
    }

    #[test]
    fn cross_device_sharing_requires_a_digest_addressed_blob() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join(format!("{:x}", Sha256::digest(b"payload")));
        let dest = dir.path().join("dest");
        fs::write(&source, b"payload").unwrap();
        let mutable_name = dir.path().join("mutable");
        fs::write(&mutable_name, b"payload").unwrap();
        assert!(link_with(
            &mutable_name, &dest, OutputStrategy::ShareUnmodifiedShards,
            |_, _| Err(io::Error::from(io::ErrorKind::CrossesDevices)),
        ).is_err());
        assert!(!dest.exists());
        assert_eq!(
            link_with(
                &source,
                &dest,
                OutputStrategy::ShareUnmodifiedShards,
                |_, _| Err(io::Error::from(io::ErrorKind::CrossesDevices))
            )
            .unwrap(),
            ShardDisposition::UnmodifiedReferenced
        );
        assert_eq!(fs::read_link(&dest).unwrap(), fs::canonicalize(&source).unwrap());
        assert_eq!(fs::read(dest).unwrap(), b"payload");
        assert!(link_with(
            &source,
            &dir.path().join("denied"),
            OutputStrategy::ShareUnmodifiedShards,
            |_, _| Err(io::Error::from(io::ErrorKind::PermissionDenied))
        )
        .is_err());
    }
    #[test]
    fn failed_publication_rolls_back() {
        let stage = tempfile::tempdir().unwrap();
        let out = tempfile::tempdir().unwrap();
        fs::write(stage.path().join("a"), b"a").unwrap();
        fs::write(stage.path().join("b"), b"b").unwrap();
        let mut count = 0;
        assert!(publish_empty(stage.path(), out.path(), |a, b| {
            count += 1;
            if count == 2 {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            } else {
                fs::rename(a, b)
            }
        })
        .is_err());
        assert_eq!(fs::read_dir(out.path()).unwrap().count(), 0);
    }

    #[test]
    fn preserves_provenance_vocab_merges_jinja_and_preprocessor_auxiliaries() {
        use crate::{apply_checkpoint_patch, RowFill, TensorEdit};
        use safetensors::{tensor::TensorView, Dtype};
        let input = tempfile::tempdir().unwrap();
        let parent = tempfile::tempdir().unwrap();
        let dest = parent.path().join("out");
        let raw = 1.0_f32.to_le_bytes();
        let view = TensorView::new(Dtype::F32, vec![1, 1], &raw).unwrap();
        fs::write(
            input.path().join("model.safetensors"),
            safetensors::serialize([("w", view)], None).unwrap(),
        )
        .unwrap();
        let aux_files = [
            "portia_model_provenance.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
            "preprocessor_config.json",
        ];
        for name in aux_files {
            fs::write(input.path().join(name), format!("aux:{name}")).unwrap();
        }
        let mut plan = CheckpointPatchPlan::default();
        plan.insert_edit(
            "w",
            TensorEdit::AppendRows2D {
                fill: RowFill::Zeros {
                    added_rows: std::num::NonZeroUsize::new(1).unwrap(),
                },
            },
        )
        .unwrap();
        apply_checkpoint_patch(input.path(), &dest, &plan).unwrap();
        for name in aux_files {
            assert_eq!(
                fs::read_to_string(dest.join(name)).unwrap(),
                format!("aux:{name}")
            );
        }
    }

    #[test]
    fn open_fd_verification_reloads_headers_and_validates_staged_tokenizer_config_json() {
        use crate::{stage_checkpoint_patch_no_clobber, TensorEdit};
        use safetensors::{tensor::TensorView, Dtype};
        let input = tempfile::tempdir().unwrap();
        let parent = tempfile::tempdir().unwrap();
        let dest = parent.path().join("staged_out");
        let raw = [1.0_f32, 2.0_f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let view_a = TensorView::new(Dtype::F32, vec![2, 1], &raw).unwrap();
        fs::write(
            input.path().join("model.safetensors"),
            safetensors::serialize([("a", view_a)], None).unwrap(),
        )
        .unwrap();

        let mut plan = CheckpointPatchPlan::default();
        plan.insert_edit(
            "a",
            TensorEdit::ReplaceRows2D {
                append: None,
                rows_by_index: BTreeMap::from([(0, vec![9.0_f32])]),
            },
        )
        .unwrap();

        let staged = stage_checkpoint_patch_no_clobber(input.path(), &dest, &plan).unwrap();
        fs::write(
            staged.stage_dir().join("tokenizer_config.json"),
            b"[1, 2, 3]",
        )
        .unwrap();
        assert!(matches!(
            staged.verify_open_fds_and_reload_headers(),
            Err(SurgeonError::OpenFdVerificationFailed { .. })
        ));
        fs::write(
            staged.stage_dir().join("tokenizer_config.json"),
            br#"{"tokenizer_class":"PreTrainedTokenizerFast"}"#,
        )
        .unwrap();
        staged.verify_open_fds_and_reload_headers().unwrap();
        let published = staged.publish_no_clobber().unwrap();
        assert_eq!(published.tensors_modified, 1);
    }
}
