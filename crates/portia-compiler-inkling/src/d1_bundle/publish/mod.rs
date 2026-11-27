//! Generational `D1` bundle validator, hydrated loader, publisher, natural-key upserter,
//! staged episode merger, and `h0_pass` backfiller (`[R2-15]`).

use super::lock::acquire_d1_bundle_lock;
use super::manifest::{
    open_and_sha256_file_64k, prune_stale_d1_generations, resolve_d1_bundle_read_paths_detailed,
    sha256_hex_file, verify_manifest_against_digests, D1BundleValidationReport,
    D1CommittedAttemptSpan, D1GenerationManifest, D1ManifestVerifyError, D1_BUNDLE_SCHEMA_VERSION,
    D1_CURRENT_SYMLINK_NAME, D1_GENERATIONS_DIRNAME, D1_GENERATION_MANIFEST_FILENAME,
};
use super::parquet_io::{
    build_anchors_record_batch, build_attn_spans_record_batch, build_expert_fires_record_batch,
    read_d1_anchors_parquet, read_d1_anchors_parquet_from_file, read_d1_attn_spans_parquet,
    read_d1_attn_spans_parquet_from_file, read_d1_expert_fires_parquet,
    read_d1_expert_fires_parquet_from_file, write_parquet_batch_atomic,
};
use super::states_io::{
    hydrate_lab_states_from_open_file, merge_optional_row_bf16, write_states_safetensors_atomic,
    D1StatesTensors,
};
use super::{
    bundle_io_err, fsync_dir_best_effort, generate_generation_uuid_hex, hardlink_or_copy_atomic,
    normalize_d1_anchor_kind, sibling_tmp_path, D1AppendBundleRequest, D1AttnSpanRecord,
    D1ExpertFireRecord,
};
use crate::inkling::{D1AnchorRecord, HydratedLabStatesBundle, InklingCompilerError};
use arrow_array::RecordBatch;
use portia_core::exo::{D1AnchorKind, ParquetSafetensorsBundlePaths, TrajectoryRole};
use portia_core::{AnchorId, AnchorParent};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Write;
use std::path::Path;

struct VerifiedOpenBundleMembers {
    paths: ParquetSafetensorsBundlePaths,
    anchors: Vec<D1AnchorRecord>,
    fires: Vec<D1ExpertFireRecord>,
    spans: Vec<D1AttnSpanRecord>,
    states_file: File,
    member_digests: BTreeMap<String, String>,
    manifest: Option<D1GenerationManifest>,
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn compute_bundle_composite_sha256(digests: &BTreeMap<String, String>) -> String {
    let mut h = Sha256::new();
    for (k, v) in digests {
        h.update(k.as_bytes());
        h.update(b":");
        h.update(v.as_bytes());
        h.update(b"\n");
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn compute_append_request_digest_sha256(req: &D1AppendBundleRequest) -> String {
    let mut h = Sha256::new();
    h.update([u8::from(req.upsert_existing_ids)]);
    h.update((req.anchors.len() as u64).to_le_bytes());
    for a in &req.anchors {
        let json = serde_json::to_vec(a).unwrap_or_default();
        h.update((json.len() as u64).to_le_bytes());
        h.update(&json);
    }
    h.update((req.expert_fires.len() as u64).to_le_bytes());
    for ef in &req.expert_fires {
        let json = serde_json::to_vec(ef).unwrap_or_default();
        h.update((json.len() as u64).to_le_bytes());
        h.update(&json);
    }
    h.update((req.attn_spans.len() as u64).to_le_bytes());
    for sp in &req.attn_spans {
        let json = serde_json::to_vec(sp).unwrap_or_default();
        h.update((json.len() as u64).to_le_bytes());
        h.update(&json);
    }
    if let Some(ref st) = req.states {
        h.update((st.n_anchors as u64).to_le_bytes());
        h.update((st.hidden_size as u64).to_le_bytes());
        for &sv in &st.site_visits {
            h.update(sv.to_le_bytes());
        }
        for &v in &st.mlp_in_bf16 {
            h.update(v.to_le_bytes());
        }
        for &v in &st.resid_post_bf16 {
            h.update(v.to_le_bytes());
        }
        if let Some(ref hf) = st.h_final_bf16 {
            h.update([1u8]);
            for &v in hf {
                h.update(v.to_le_bytes());
            }
        } else {
            h.update([0u8]);
        }
        if let Some(ref mask) = st.h_final_present {
            for &b in mask {
                h.update([u8::from(b)]);
            }
        }
    } else {
        h.update([0xFFu8]);
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn refresh_top_level_compat_links(
    gen_paths: &ParquetSafetensorsBundlePaths,
    root_dir: &Path,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(root_dir);
    if gen_paths.anchors_parquet != top_paths.anchors_parquet {
        hardlink_or_copy_atomic(&gen_paths.anchors_parquet, &top_paths.anchors_parquet)?;
    }
    if gen_paths.expert_fires_parquet != top_paths.expert_fires_parquet {
        hardlink_or_copy_atomic(
            &gen_paths.expert_fires_parquet,
            &top_paths.expert_fires_parquet,
        )?;
    }
    if gen_paths.attn_spans_parquet != top_paths.attn_spans_parquet {
        hardlink_or_copy_atomic(&gen_paths.attn_spans_parquet, &top_paths.attn_spans_parquet)?;
    }
    if gen_paths.states_safetensors != top_paths.states_safetensors {
        hardlink_or_copy_atomic(&gen_paths.states_safetensors, &top_paths.states_safetensors)?;
    }
    fsync_dir_best_effort(root_dir);
    Ok(top_paths)
}

fn manifest_present_or_required(pinned_dir: &Path, is_generational: bool) -> bool {
    is_generational
        || std::fs::symlink_metadata(pinned_dir.join(D1_GENERATION_MANIFEST_FILENAME)).is_ok()
}

fn open_and_verify_bundle_members(
    bundle_dir: &Path,
) -> Result<VerifiedOpenBundleMembers, InklingCompilerError> {
    let resolved = resolve_d1_bundle_read_paths_detailed(bundle_dir);
    let paths = resolved.paths;

    let (anchors_file, anchors_sha) = open_and_sha256_file_64k(&paths.anchors_parquet)?;
    let (fires_file, fires_sha) = open_and_sha256_file_64k(&paths.expert_fires_parquet)?;
    let (spans_file, spans_sha) = open_and_sha256_file_64k(&paths.attn_spans_parquet)?;
    let (states_file, states_sha) = open_and_sha256_file_64k(&paths.states_safetensors)?;

    let mut member_digests = BTreeMap::new();
    member_digests.insert(
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME.to_string(),
        anchors_sha.clone(),
    );
    member_digests.insert(
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME.to_string(),
        fires_sha.clone(),
    );
    member_digests.insert(
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME.to_string(),
        spans_sha.clone(),
    );
    member_digests.insert(
        ParquetSafetensorsBundlePaths::STATES_FILENAME.to_string(),
        states_sha.clone(),
    );

    let check_manifest = manifest_present_or_required(&resolved.pinned_dir, resolved.is_generational);
    let manifest = if check_manifest {
        let mut digests = BTreeMap::new();
        digests.insert(ParquetSafetensorsBundlePaths::ANCHORS_FILENAME, anchors_sha);
        digests.insert(
            ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
            fires_sha,
        );
        digests.insert(
            ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
            spans_sha,
        );
        digests.insert(ParquetSafetensorsBundlePaths::STATES_FILENAME, states_sha);
        Some(verify_manifest_against_digests(
            &resolved.pinned_dir,
            None,
            &digests,
        )?)
    } else {
        None
    };

    let anchors = read_d1_anchors_parquet_from_file(anchors_file, &paths.anchors_parquet)?;
    let fires = read_d1_expert_fires_parquet_from_file(fires_file, &paths.expert_fires_parquet)?;
    let spans = read_d1_attn_spans_parquet_from_file(spans_file, &paths.attn_spans_parquet)?;

    let n_anchors = anchors.len();
    for ef in &fires {
        if (ef.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &paths.expert_fires_parquet,
                format!(
                    "expert_fires anchor_id={} >= n_anchors={n_anchors}",
                    ef.anchor_id
                ),
            ));
        }
    }
    for sp in &spans {
        if (sp.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &paths.attn_spans_parquet,
                format!(
                    "attn_spans anchor_id={} >= n_anchors={n_anchors}",
                    sp.anchor_id
                ),
            ));
        }
    }

    if let Some(ref m) = manifest {
        if m.n_anchors != n_anchors {
            return Err(D1ManifestVerifyError::AnchorCountMismatch {
                manifest_path: resolved.pinned_dir.join(D1_GENERATION_MANIFEST_FILENAME),
                expected_from_manifest: m.n_anchors,
                manifest_n_anchors: m.n_anchors,
                actual_n_anchors: n_anchors,
            }
            .into());
        }
    }

    Ok(VerifiedOpenBundleMembers {
        paths,
        anchors,
        fires,
        spans,
        states_file,
        member_digests,
        manifest,
    })
}

/// Pin `<bundle_dir>/current` once to an immutable `generations/gen_<uuid>` directory (when present),
/// verify `generation_manifest.json` (`schema_version`, `n_anchors`, and streaming `64 KiB` SHA-256
/// digests on all 4 open member file descriptors), and validate Parquet & `.safetensors` schemas (`[R2-15]`).
pub fn validate_d1_bundle_dir(
    bundle_dir: &Path,
) -> Result<D1BundleValidationReport, InklingCompilerError> {
    let verified = open_and_verify_bundle_members(bundle_dir)?;
    let states = D1StatesTensors::read_from_safetensors_file(
        &verified.states_file,
        &verified.paths.states_safetensors,
    )?;
    let n_anchors = verified.anchors.len();
    if states.n_anchors != n_anchors {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "validate_d1_bundle_dir::anchor_count",
            expected: n_anchors,
            actual: states.n_anchors,
        });
    }
    Ok(D1BundleValidationReport {
        paths: verified.paths,
        n_anchors,
        n_sites: states.site_visits.len(),
        hidden_size: states.hidden_size,
        n_expert_fires: verified.fires.len(),
        n_attn_spans: verified.spans.len(),
        manifest: verified.manifest,
    })
}

/// Load a complete 4-file `D1` bundle (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`,
/// `states.safetensors`) in pure Rust (`0` Python subprocesses), pinning `<bundle_dir>/current` once
/// to an immutable `generations/gen_<uuid>` snapshot and verifying `generation_manifest.json` member
/// SHA-256 digests and `0..N-1` `n_anchors` parity across all 4 open file descriptors (`R-8`, `[R2-15]`).
pub fn load_hydrated_d1_bundle(
    bundle_dir: &Path,
) -> Result<(Vec<D1AnchorRecord>, HydratedLabStatesBundle), InklingCompilerError> {
    let verified = open_and_verify_bundle_members(bundle_dir)?;
    let states = hydrate_lab_states_from_open_file(
        &verified.states_file,
        &verified.paths.states_safetensors,
    )?;
    let n_anchors = verified.anchors.len();
    if states.n_anchors != n_anchors {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "load_hydrated_d1_bundle::anchor_count",
            expected: n_anchors,
            actual: states.n_anchors,
        });
    }
    Ok((verified.anchors, states))
}

enum GenerationPayload<'a> {
    Fresh {
        ef_batch: &'a RecordBatch,
        as_batch: &'a RecordBatch,
        states: &'a D1StatesTensors,
    },
    ReuseExisting(&'a ParquetSafetensorsBundlePaths),
}

fn publish_d1_generation_unlocked(
    root_dir: &Path,
    n_anchors: usize,
    anchors_batch: &RecordBatch,
    payload: GenerationPayload<'_>,
    committed_attempts: BTreeMap<String, D1CommittedAttemptSpan>,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let gen_uuid = generate_generation_uuid_hex();
    let gens_root = root_dir.join(D1_GENERATIONS_DIRNAME);
    let gen_dir_name = format!("gen_{gen_uuid}");
    let gen_dir = gens_root.join(&gen_dir_name);
    std::fs::create_dir_all(&gen_dir).map_err(|e| bundle_io_err(&gen_dir, e.to_string()))?;

    let gen_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&gen_dir);
    write_parquet_batch_atomic(anchors_batch, &gen_paths.anchors_parquet)?;

    match payload {
        GenerationPayload::Fresh {
            ef_batch,
            as_batch,
            states,
        } => {
            write_parquet_batch_atomic(ef_batch, &gen_paths.expert_fires_parquet)?;
            write_parquet_batch_atomic(as_batch, &gen_paths.attn_spans_parquet)?;
            write_states_safetensors_atomic(states, &gen_paths.states_safetensors)?;
        }
        GenerationPayload::ReuseExisting(reuse) => {
            hardlink_or_copy_atomic(&reuse.expert_fires_parquet, &gen_paths.expert_fires_parquet)?;
            hardlink_or_copy_atomic(&reuse.attn_spans_parquet, &gen_paths.attn_spans_parquet)?;
            hardlink_or_copy_atomic(&reuse.states_safetensors, &gen_paths.states_safetensors)?;
        }
    }

    let mut files = BTreeMap::new();
    files.insert(
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.anchors_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.expert_fires_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.attn_spans_parquet)?,
    );
    files.insert(
        ParquetSafetensorsBundlePaths::STATES_FILENAME.to_string(),
        sha256_hex_file(&gen_paths.states_safetensors)?,
    );

    let manifest = D1GenerationManifest {
        schema_version: D1_BUNDLE_SCHEMA_VERSION.to_string(),
        generation_uuid: gen_uuid.clone(),
        n_anchors,
        files,
        committed_attempts,
    };
    let manifest_path = gen_dir.join(D1_GENERATION_MANIFEST_FILENAME);
    let manifest_tmp = sibling_tmp_path(&manifest_path);
    {
        let mut mf =
            File::create(&manifest_tmp).map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        let raw_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.write_all(format!("{raw_json}\n").as_bytes())
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.sync_all()
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
    }
    std::fs::rename(&manifest_tmp, &manifest_path)
        .map_err(|e| bundle_io_err(&manifest_path, e.to_string()))?;
    fsync_dir_best_effort(&gen_dir);
    fsync_dir_best_effort(&gens_root);

    let current_link = root_dir.join(D1_CURRENT_SYMLINK_NAME);
    let tmp_link = root_dir.join(format!(
        ".{D1_CURRENT_SYMLINK_NAME}.tmp.{}.{}",
        std::process::id(),
        &gen_uuid[..8]
    ));
    let _ = std::fs::remove_file(&tmp_link);
    #[cfg(unix)]
    {
        let rel_target = Path::new(D1_GENERATIONS_DIRNAME).join(&gen_dir_name);
        std::os::unix::fs::symlink(&rel_target, &tmp_link)
            .map_err(|e| bundle_io_err(&tmp_link, format!("creating current symlink: {e}")))?;
    }
    std::fs::rename(&tmp_link, &current_link).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_link);
        bundle_io_err(&current_link, format!("swapping current symlink: {e}"))
    })?;
    fsync_dir_best_effort(root_dir);

    let top_paths = refresh_top_level_compat_links(&gen_paths, root_dir)?;

    // Age+count-gated cleanup: retains at least 4 newest generations AND any generation < 60s old
    // so concurrent lock-free readers that resolved `current` right before the swap never see ENOENT.
    prune_stale_d1_generations(root_dir, &gen_dir_name);

    Ok(top_paths)
}

/// Atomically verify a 4-member staging directory (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) against optional `expected_digests`, seal
/// `generation_manifest.json`, install `<root_dir>/generations/gen_<uuid>`, atomically flip
/// `<root_dir>/current`, refresh top-level compatibility hardlinks, and return the immutable
/// generation paths (`B11`).
pub fn install_verified_d1_generation_from_staging(
    staging_dir: &Path,
    root_dir: &Path,
    expected_digests: Option<&BTreeMap<String, String>>,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let staged_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(staging_dir);
    let (anchors_file, anchors_sha) = open_and_sha256_file_64k(&staged_paths.anchors_parquet)?;
    let (fires_file, fires_sha) = open_and_sha256_file_64k(&staged_paths.expert_fires_parquet)?;
    let (spans_file, spans_sha) = open_and_sha256_file_64k(&staged_paths.attn_spans_parquet)?;
    let (states_file, states_sha) = open_and_sha256_file_64k(&staged_paths.states_safetensors)?;

    let mut actual_files = BTreeMap::new();
    actual_files.insert(
        ParquetSafetensorsBundlePaths::ANCHORS_FILENAME.to_string(),
        anchors_sha,
    );
    actual_files.insert(
        ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME.to_string(),
        fires_sha,
    );
    actual_files.insert(
        ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME.to_string(),
        spans_sha,
    );
    actual_files.insert(
        ParquetSafetensorsBundlePaths::STATES_FILENAME.to_string(),
        states_sha,
    );

    if let Some(expected_map) = expected_digests {
        let diag_path = staging_dir.join(D1_GENERATION_MANIFEST_FILENAME);
        for (member, actual_sha) in &actual_files {
            let Some(exp_raw) = expected_map.get(member) else {
                return Err(D1ManifestVerifyError::MissingMemberEntry {
                    manifest_path: diag_path,
                    member: member.clone(),
                }
                .into());
            };
            let exp_norm = exp_raw.trim().to_ascii_lowercase();
            if &exp_norm != actual_sha {
                return Err(D1ManifestVerifyError::MemberDigestMismatch {
                    manifest_path: diag_path,
                    member: member.clone(),
                    expected_sha256: exp_norm,
                    actual_sha256: actual_sha.clone(),
                }
                .into());
            }
        }
    }

    let anchors = read_d1_anchors_parquet_from_file(anchors_file, &staged_paths.anchors_parquet)?;
    let fires =
        read_d1_expert_fires_parquet_from_file(fires_file, &staged_paths.expert_fires_parquet)?;
    let spans = read_d1_attn_spans_parquet_from_file(spans_file, &staged_paths.attn_spans_parquet)?;
    let states =
        D1StatesTensors::read_from_safetensors_file(&states_file, &staged_paths.states_safetensors)?;

    let n_anchors = anchors.len();
    if states.n_anchors != n_anchors {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "install_verified_d1_generation_from_staging::anchor_count",
            expected: n_anchors,
            actual: states.n_anchors,
        });
    }
    for ef in &fires {
        if (ef.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &staged_paths.expert_fires_parquet,
                format!(
                    "expert_fires anchor_id={} >= n_anchors={n_anchors}",
                    ef.anchor_id
                ),
            ));
        }
    }
    for sp in &spans {
        if (sp.anchor_id.get() as usize) >= n_anchors {
            return Err(bundle_io_err(
                &staged_paths.attn_spans_parquet,
                format!(
                    "attn_spans anchor_id={} >= n_anchors={n_anchors}",
                    sp.anchor_id
                ),
            ));
        }
    }

    let _guard = acquire_d1_bundle_lock(root_dir)?;
    let gen_uuid = generate_generation_uuid_hex();
    let gens_root = root_dir.join(D1_GENERATIONS_DIRNAME);
    std::fs::create_dir_all(&gens_root).map_err(|e| bundle_io_err(&gens_root, e.to_string()))?;
    let gen_dir_name = format!("gen_{gen_uuid}");
    let gen_dir = gens_root.join(&gen_dir_name);
    std::fs::create_dir_all(&gen_dir).map_err(|e| bundle_io_err(&gen_dir, e.to_string()))?;

    let gen_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&gen_dir);
    hardlink_or_copy_atomic(&staged_paths.anchors_parquet, &gen_paths.anchors_parquet)?;
    hardlink_or_copy_atomic(
        &staged_paths.expert_fires_parquet,
        &gen_paths.expert_fires_parquet,
    )?;
    hardlink_or_copy_atomic(&staged_paths.attn_spans_parquet, &gen_paths.attn_spans_parquet)?;
    hardlink_or_copy_atomic(
        &staged_paths.states_safetensors,
        &gen_paths.states_safetensors,
    )?;

    let manifest = D1GenerationManifest {
        schema_version: D1_BUNDLE_SCHEMA_VERSION.to_string(),
        generation_uuid: gen_uuid.clone(),
        n_anchors,
        files: actual_files,
        committed_attempts: BTreeMap::new(),
    };
    let manifest_path = gen_dir.join(D1_GENERATION_MANIFEST_FILENAME);
    let manifest_tmp = sibling_tmp_path(&manifest_path);
    {
        let mut mf =
            File::create(&manifest_tmp).map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        let raw_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.write_all(format!("{raw_json}\n").as_bytes())
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
        mf.sync_all()
            .map_err(|e| bundle_io_err(&manifest_tmp, e.to_string()))?;
    }
    std::fs::rename(&manifest_tmp, &manifest_path)
        .map_err(|e| bundle_io_err(&manifest_path, e.to_string()))?;
    fsync_dir_best_effort(&gen_dir);
    fsync_dir_best_effort(&gens_root);

    let current_link = root_dir.join(D1_CURRENT_SYMLINK_NAME);
    let tmp_link = root_dir.join(format!(
        ".{D1_CURRENT_SYMLINK_NAME}.tmp.{}.{}",
        std::process::id(),
        &gen_uuid[..8]
    ));
    let _ = std::fs::remove_file(&tmp_link);
    #[cfg(unix)]
    {
        let rel_target = Path::new(D1_GENERATIONS_DIRNAME).join(&gen_dir_name);
        std::os::unix::fs::symlink(&rel_target, &tmp_link)
            .map_err(|e| bundle_io_err(&tmp_link, format!("creating current symlink: {e}")))?;
    }
    std::fs::rename(&tmp_link, &current_link).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_link);
        bundle_io_err(&current_link, format!("swapping current symlink: {e}"))
    })?;
    fsync_dir_best_effort(root_dir);

    let _ = refresh_top_level_compat_links(&gen_paths, root_dir)?;
    prune_stale_d1_generations(root_dir, &gen_dir_name);

    Ok(ParquetSafetensorsBundlePaths {
        bundle_dir: root_dir.to_path_buf(),
        anchors_parquet: gen_paths.anchors_parquet,
        expert_fires_parquet: gen_paths.expert_fires_parquet,
        attn_spans_parquet: gen_paths.attn_spans_parquet,
        states_safetensors: gen_paths.states_safetensors,
    })
}

fn write_d1_bundle_unlocked_with_commits(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
    committed_attempts: BTreeMap<String, D1CommittedAttemptSpan>,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    if states.n_anchors != anchors.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "write_d1_bundle::n_anchors",
            expected: anchors.len(),
            actual: states.n_anchors,
        });
    }
    let anchors_batch = build_anchors_record_batch(anchors)?;
    let ef_batch = build_expert_fires_record_batch(expert_fires, anchors.len())?;
    let as_batch = build_attn_spans_record_batch(attn_spans, anchors.len())?;

    publish_d1_generation_unlocked(
        bundle_dir,
        anchors.len(),
        &anchors_batch,
        GenerationPayload::Fresh {
            ef_batch: &ef_batch,
            as_batch: &as_batch,
            states,
        },
        committed_attempts,
    )
}

fn write_d1_bundle_unlocked(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    write_d1_bundle_unlocked_with_commits(
        bundle_dir,
        anchors,
        states,
        expert_fires,
        attn_spans,
        BTreeMap::new(),
    )
}

/// Atomically write all 4 `D1` bundle files (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) + `generation_manifest.json` inside
/// `<bundle_dir>/generations/gen_<uuid>/`, `fsync`, swap `<bundle_dir>/current`, and refresh
/// top-level hardlinks under `.d1.lock` (`R-8`, `[R2-15]`).
pub fn write_d1_bundle(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    write_d1_bundle_unlocked(bundle_dir, anchors, states, expert_fires, attn_spans)
}

/// Upsert episode anchors by `(run_id, actor_id, turn_seq, anchor_kind, trajectory_role)`
/// and append divergence rows with their captured states. Verify the prior generation's
/// manifest and publish the updated bundle under `.d1.lock`.
pub fn append_or_upsert_d1_bundle(
    bundle_dir: &Path,
    req: &D1AppendBundleRequest,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
    let resolved_read = resolve_d1_bundle_read_paths_detailed(bundle_dir);
    let read_paths = &resolved_read.paths;

    let (existing_anchors, existing_ef, existing_as, mut existing_states, mut committed_attempts) =
        if manifest_present_or_required(&resolved_read.pinned_dir, resolved_read.is_generational) {
            let verified = open_and_verify_bundle_members(bundle_dir)?;
            let st = D1StatesTensors::read_from_safetensors_file(
                &verified.states_file,
                &verified.paths.states_safetensors,
            )?;
            let commits = verified
                .manifest
                .map(|m| m.committed_attempts)
                .unwrap_or_default();
            (
                verified.anchors,
                verified.fires,
                verified.spans,
                Some(st),
                commits,
            )
        } else {
            let anchors = if read_paths.anchors_parquet.is_file()
                && std::fs::metadata(&read_paths.anchors_parquet).is_ok_and(|m| m.len() > 0)
            {
                read_d1_anchors_parquet(&read_paths.anchors_parquet)?
            } else {
                Vec::new()
            };
            let ef = if read_paths.expert_fires_parquet.is_file()
                && std::fs::metadata(&read_paths.expert_fires_parquet).is_ok_and(|m| m.len() > 0)
            {
                read_d1_expert_fires_parquet(&read_paths.expert_fires_parquet)?
            } else {
                Vec::new()
            };
            let spans = if read_paths.attn_spans_parquet.is_file()
                && std::fs::metadata(&read_paths.attn_spans_parquet).is_ok_and(|m| m.len() > 0)
            {
                read_d1_attn_spans_parquet(&read_paths.attn_spans_parquet)?
            } else {
                Vec::new()
            };
            let st = if read_paths.states_safetensors.is_file()
                && std::fs::metadata(&read_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
            {
                Some(D1StatesTensors::read_from_safetensors_path(
                    &read_paths.states_safetensors,
                )?)
            } else {
                None
            };
            (anchors, ef, spans, st, BTreeMap::new())
        };

    let explicit_req_attempt = req
        .attempt_id
        .as_deref()
        .or_else(|| req.extra_metadata.get("attempt_id").map(String::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!("append:{s}"));
    let req_digest_sha256 = explicit_req_attempt
        .as_ref()
        .map(|_| compute_append_request_digest_sha256(req));
    if let (Some(ref key), Some(ref req_sha)) = (&explicit_req_attempt, &req_digest_sha256) {
        if let Some(prev_span) = committed_attempts.get(key) {
            if &prev_span.staging_digest_sha256 != req_sha {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "append_or_upsert_d1_bundle::conflicting_attempt_id",
                    reason: format!(
                        "attempt_id {key:?} already committed with digest {}, got {req_sha}",
                        prev_span.staging_digest_sha256
                    ),
                });
            }
            return refresh_top_level_compat_links(read_paths, bundle_dir);
        }
    }

    // Prefer pre-streamed top-level `states.safetensors` when `GymTraceDeck` / worker grew it ahead
    // of `current/` prior to Parquet flush; preserve any measured `h_final` rows from `current/`.
    if req.states.is_none()
        && top_paths.states_safetensors != read_paths.states_safetensors
        && top_paths.states_safetensors.is_file()
        && std::fs::metadata(&top_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
    {
        if let Ok(mut top_st) =
            D1StatesTensors::read_from_safetensors_path(&top_paths.states_safetensors)
        {
            if existing_states
                .as_ref()
                .is_none_or(|cur_st| top_st.n_anchors > cur_st.n_anchors)
            {
                if let Some(ref cur_st) = existing_states {
                    if top_st.h_final_bf16.is_none()
                        && cur_st.h_final_bf16.is_some()
                        && top_st.hidden_size == cur_st.hidden_size
                        && top_st.n_anchors >= cur_st.n_anchors
                    {
                        let extra_rows = top_st.n_anchors - cur_st.n_anchors;
                        let (merged_hf, merged_mask) = merge_optional_row_bf16(
                            cur_st.n_anchors,
                            cur_st.h_final_bf16.clone(),
                            cur_st.h_final_present.clone(),
                            extra_rows,
                            None,
                            None,
                            top_st.hidden_size,
                            "append_or_upsert_d1_bundle::prestream_h_final_preserve",
                        )?;
                        top_st.h_final_bf16 = merged_hf;
                        top_st.h_final_present = merged_mask;
                    }
                }
                existing_states = Some(top_st);
            }
        }
    }

    let n_existing = existing_anchors.len();
    let (
        site_visits,
        eff_d,
        mut merged_meta,
        base_mlp,
        base_res,
        base_hf,
        base_hf_present,
        base_alpha,
        base_alpha_cols,
        base_alpha_present,
    ) = match existing_states {
        Some(st) => (
            st.site_visits,
            st.hidden_size,
            st.extra_metadata,
            st.mlp_in_bf16,
            st.resid_post_bf16,
            st.h_final_bf16,
            st.h_final_present,
            st.final_input_alpha_bf16,
            st.final_input_alpha_cols,
            st.final_input_alpha_present,
        ),
        None => {
            if n_existing > 0 {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "append_or_upsert_d1_bundle::missing_existing_states",
                    reason: format!(
                        "existing bundle has {n_existing} anchor rows without states.safetensors; zero-padding BF16 states is forbidden"
                    ),
                });
            }
            let sv = req
                .states
                .as_ref()
                .map(|s| s.site_visits.clone())
                .or_else(|| req.site_visits.clone())
                .unwrap_or_else(|| vec![41_i16]);
            let d = req
                .states
                .as_ref()
                .map_or_else(|| req.hidden_size.max(1), |s| s.hidden_size.max(1));
            (
                sv,
                d,
                BTreeMap::new(),
                Vec::new(),
                Vec::new(),
                None,
                None,
                None,
                0usize,
                None,
            )
        }
    };

    let n_sites = site_visits.len();
    let mut merged_rows = existing_anchors;
    #[allow(clippy::type_complexity)]
    let mut natural_keys: HashMap<(String, String, u32, D1AnchorKind, TrajectoryRole), usize> =
        merged_rows
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                !matches!(r.anchor_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
            })
            .map(|(idx, r)| {
                (
                    (
                        r.run_id.clone(),
                        r.actor_id.clone(),
                        r.turn_seq,
                        r.anchor_kind,
                        r.trajectory_role,
                    ),
                    idx,
                )
            })
            .collect();

    let mut appended_rows: Vec<D1AnchorRecord> = Vec::new();
    let mut id_remap: HashMap<i64, usize> = HashMap::new();
    let mut assigned_ids_in_req: Vec<u64> = Vec::with_capacity(req.anchors.len());

    for item in &req.anchors {
        let in_run_id = item
            .run_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        let in_actor = item
            .actor_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("root");
        let raw_in_turn = item.turn_seq.unwrap_or(0);
        let in_turn =
            u32::try_from(raw_in_turn).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "append_or_upsert_d1_bundle::turn_seq",
                reason: format!("negative turn_seq={raw_in_turn}"),
            })?;
        let in_kind =
            normalize_d1_anchor_kind(item.anchor_kind.as_deref().unwrap_or("cot_end_handoff"))?;
        let in_role = match item.trajectory_role.as_deref().filter(|s| !s.trim().is_empty()) {
            Some(raw_role) => raw_role.parse::<TrajectoryRole>().map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "append_or_upsert_d1_bundle::trajectory_role",
                    reason: e.to_string(),
                }
            })?,
            None => TrajectoryRole::PrimaryEpisode,
        };
        let nat_key = (
            in_run_id.to_owned(),
            in_actor.to_owned(),
            in_turn,
            in_kind,
            in_role,
        );

        let mut upsert_target_idx: Option<usize> = None;
        if req.upsert_existing_ids
            && req
                .states
                .as_ref()
                .is_none_or(|s| s.n_anchors < req.anchors.len())
            && !matches!(in_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
        {
            if let Some(req_aid) = item.requested_anchor_id {
                if let Ok(req_u) = usize::try_from(req_aid) {
                    if req_u < n_existing
                        && merged_rows[req_u].run_id == in_run_id
                        && merged_rows[req_u].trajectory_role == in_role
                    {
                        upsert_target_idx = Some(req_u);
                    }
                }
            }
            if upsert_target_idx.is_none() {
                upsert_target_idx = natural_keys.get(&nat_key).copied();
            }
        }

        if let Some(target_idx) = upsert_target_idx {
            let mut remapped_item = item.clone();
            if let Some(raw_pid) = remapped_item.parent_anchor_id {
                if let Some(&mapped_pid) = id_remap.get(&raw_pid) {
                    remapped_item.parent_anchor_id = Some(mapped_pid as i64);
                }
            }
            if target_idx < merged_rows.len() {
                remapped_item.apply_upsert_onto(&mut merged_rows[target_idx])?;
                merged_rows[target_idx].anchor_id = AnchorId::new(target_idx as u64);
            } else {
                let app_idx = target_idx - merged_rows.len();
                remapped_item.apply_upsert_onto(&mut appended_rows[app_idx])?;
                appended_rows[app_idx].anchor_id = AnchorId::new(target_idx as u64);
            }
            if let Some(req_aid) = item.requested_anchor_id {
                id_remap.insert(req_aid, target_idx);
            }
            assigned_ids_in_req.push(target_idx as u64);
        } else {
            let assigned_id = merged_rows.len() + appended_rows.len();
            if let Some(req_aid) = item.requested_anchor_id {
                id_remap.insert(req_aid, assigned_id);
            }
            let built = item.clone().into_record_with_id(assigned_id, &id_remap)?;
            if !matches!(
                built.anchor_kind,
                D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor
            ) {
                natural_keys.insert(nat_key, assigned_id);
            }
            appended_rows.push(built);
            assigned_ids_in_req.push(assigned_id as u64);
        }
    }

    let n_appended = appended_rows.len();
    merged_rows.extend(appended_rows);
    let total_anchors = merged_rows.len();

    if n_sites == 0
        && merged_rows.iter().any(|r| {
            matches!(r.anchor_kind, D1AnchorKind::KDiv | D1AnchorKind::KDivPreCursor)
                || !r.trajectory_role.is_primary_episode()
        })
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "append_or_upsert_d1_bundle::zero_site_counterfactual",
            reason: "k_div and counterfactual rows require n_sites >= 1 captured hidden states"
                .to_string(),
        });
    }

    let row_stride = n_sites * eff_d;
    let existing_elems = n_existing * row_stride;
    let target_elems = total_anchors * row_stride;
    let (mut total_mlp, mut total_res) = (base_mlp, base_res);
    let (mut total_hf, mut total_hf_present) = (base_hf, base_hf_present);
    let (mut total_alpha, mut total_alpha_cols, mut total_alpha_present) =
        (base_alpha, base_alpha_cols, base_alpha_present);

    if let Some(ref incoming_states) = req.states {
        if total_mlp.len() != existing_elems || total_res.len() != existing_elems {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "append_or_upsert_d1_bundle::existing_states_vs_anchors",
                expected: existing_elems,
                actual: total_mlp.len().min(total_res.len()),
            });
        }
        if incoming_states.n_anchors != n_appended {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "append_or_upsert_d1_bundle::states_batch",
                expected: n_appended,
                actual: incoming_states.n_anchors,
            });
        }
        if incoming_states.site_visits != site_visits || incoming_states.hidden_size != eff_d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "append_or_upsert_d1_bundle::states_shape",
                expected: row_stride,
                actual: incoming_states.site_visits.len() * incoming_states.hidden_size,
            });
        }
        total_mlp.extend_from_slice(&incoming_states.mlp_in_bf16);
        total_res.extend_from_slice(&incoming_states.resid_post_bf16);

        let (merged_hf, merged_hf_mask) = merge_optional_row_bf16(
            n_existing,
            total_hf.take(),
            total_hf_present.take(),
            n_appended,
            incoming_states.h_final_bf16.as_deref(),
            incoming_states.h_final_present.as_deref(),
            eff_d,
            "append_or_upsert_d1_bundle::h_final",
        )?;
        total_hf = merged_hf;
        total_hf_present = merged_hf_mask;

        let alpha_cols = match (
            total_alpha.as_ref().map(|_| total_alpha_cols),
            incoming_states
                .final_input_alpha_bf16
                .as_ref()
                .map(|_| incoming_states.final_input_alpha_cols),
        ) {
            (None, None) => None,
            (Some(c1), Some(c2)) => {
                if c1 != c2 {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "append_or_upsert_d1_bundle::final_input_alpha_cols",
                        expected: c1,
                        actual: c2,
                    });
                }
                Some(c1)
            }
            (Some(c), None) | (None, Some(c)) => Some(c),
        };
        if let Some(acols) = alpha_cols {
            let (ma, mm) = merge_optional_row_bf16(
                n_existing,
                total_alpha.take(),
                total_alpha_present.take(),
                n_appended,
                incoming_states.final_input_alpha_bf16.as_deref(),
                incoming_states.final_input_alpha_present.as_deref(),
                acols,
                "append_or_upsert_d1_bundle::final_input_alpha",
            )?;
            total_alpha = ma;
            total_alpha_cols = if total_alpha.is_some() { acols } else { 0 };
            total_alpha_present = mm;
        }

        for (k, v) in &incoming_states.extra_metadata {
            merged_meta.insert(k.clone(), v.clone());
        }
    } else if total_mlp.len() == target_elems && total_res.len() == target_elems {
        if let Some(hf) = total_hf.take() {
            let target_hf_elems = total_anchors * eff_d;
            if hf.len() < target_hf_elems {
                if hf.len() % eff_d != 0 {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "append_or_upsert_d1_bundle::prepopulated_h_final",
                        expected: target_hf_elems,
                        actual: hf.len(),
                    });
                }
                let hf_rows = hf.len() / eff_d;
                let extra_rows = total_anchors - hf_rows;
                let (merged_hf, merged_hf_mask) = merge_optional_row_bf16(
                    hf_rows,
                    Some(hf),
                    total_hf_present.take(),
                    extra_rows,
                    None,
                    None,
                    eff_d,
                    "append_or_upsert_d1_bundle::prepopulated_h_final_pad",
                )?;
                total_hf = merged_hf;
                total_hf_present = merged_hf_mask;
            } else if hf.len() > target_hf_elems {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "append_or_upsert_d1_bundle::prepopulated_h_final",
                    expected: target_hf_elems,
                    actual: hf.len(),
                });
            } else {
                total_hf = Some(hf);
            }
        }
        if let Some(alpha) = total_alpha.take() {
            if total_alpha_cols >= 1 {
                let target_alpha_elems = total_anchors * total_alpha_cols;
                if alpha.len() < target_alpha_elems && alpha.len() % total_alpha_cols == 0 {
                    let a_rows = alpha.len() / total_alpha_cols;
                    let extra_rows = total_anchors - a_rows;
                    let (ma, mm) = merge_optional_row_bf16(
                        a_rows,
                        Some(alpha),
                        total_alpha_present.take(),
                        extra_rows,
                        None,
                        None,
                        total_alpha_cols,
                        "append_or_upsert_d1_bundle::prepopulated_alpha_pad",
                    )?;
                    total_alpha = ma;
                    total_alpha_present = mm;
                } else if alpha.len() == target_alpha_elems {
                    total_alpha = Some(alpha);
                } else {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "append_or_upsert_d1_bundle::prepopulated_final_input_alpha",
                        expected: target_alpha_elems,
                        actual: alpha.len(),
                    });
                }
            }
        }
    } else if n_appended > 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "append_or_upsert_d1_bundle::missing_states",
            reason: format!(
                "cannot append {n_appended} new anchor rows with states=None (zero-padding BF16 states is forbidden; only metadata upserts onto existing anchor_ids or pre-streamed states may omit states)"
            ),
        });
    } else {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "append_or_upsert_d1_bundle::states_alignment",
            expected: target_elems,
            actual: total_mlp.len(),
        });
    }

    for (k, v) in &req.extra_metadata {
        merged_meta.insert(k.clone(), v.clone());
    }

    let mut total_ef = existing_ef;
    for ef in &req.expert_fires {
        let mapped_aid = if let Some(&m) = id_remap.get(&ef.anchor_id) {
            AnchorId::new(m as u64)
        } else {
            AnchorId::try_from(ef.anchor_id).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "append_or_upsert_d1_bundle::expert_fires",
                reason: format!("negative unmapped expert_fires anchor_id={}", ef.anchor_id),
            })?
        };
        if let Some(existing_slot) = total_ef.iter_mut().find(|prev| {
            prev.anchor_id == mapped_aid && prev.visit_idx == ef.visit_idx && prev.layer == ef.layer
        }) {
            existing_slot.top8_ids.clone_from(&ef.top8_ids);
            existing_slot.top8_weights.clone_from(&ef.top8_weights);
        } else {
            total_ef.push(D1ExpertFireRecord {
                anchor_id: mapped_aid,
                visit_idx: ef.visit_idx,
                layer: ef.layer,
                top8_ids: ef.top8_ids.clone(),
                top8_weights: ef.top8_weights.clone(),
            });
        }
    }

    let mut total_as = existing_as;
    for sp in &req.attn_spans {
        let mapped_aid = if let Some(&m) = id_remap.get(&sp.anchor_id) {
            AnchorId::new(m as u64)
        } else {
            AnchorId::try_from(sp.anchor_id).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "append_or_upsert_d1_bundle::attn_spans",
                reason: format!("negative unmapped attn_spans anchor_id={}", sp.anchor_id),
            })?
        };
        if let Some(existing_span) = total_as.iter_mut().find(|prev| {
            prev.anchor_id == mapped_aid
                && prev.visit_idx == sp.visit_idx
                && prev.head_id == sp.head_id
                && prev.span_kind == sp.span_kind
        }) {
            existing_span.attn_mass = sp.attn_mass;
        } else {
            total_as.push(D1AttnSpanRecord {
                anchor_id: mapped_aid,
                visit_idx: sp.visit_idx,
                head_id: sp.head_id,
                span_kind: sp.span_kind.clone(),
                attn_mass: sp.attn_mass,
            });
        }
    }

    if let (Some(key), Some(req_sha)) = (explicit_req_attempt, req_digest_sha256) {
        let start_aid = assigned_ids_in_req
            .first()
            .copied()
            .unwrap_or(n_existing as u64);
        committed_attempts.insert(
            key.clone(),
            D1CommittedAttemptSpan {
                attempt_id: key,
                staging_digest_sha256: req_sha,
                start_anchor_id: start_aid,
                anchor_count: assigned_ids_in_req.len(),
                anchor_ids: assigned_ids_in_req,
            },
        );
    }

    let final_states = D1StatesTensors {
        site_visits,
        n_anchors: total_anchors,
        hidden_size: eff_d,
        mlp_in_bf16: total_mlp,
        resid_post_bf16: total_res,
        h_final_bf16: total_hf,
        h_final_present: total_hf_present,
        final_input_alpha_bf16: total_alpha,
        final_input_alpha_cols: total_alpha_cols,
        final_input_alpha_present: total_alpha_present,
        extra_metadata: merged_meta,
    };

    write_d1_bundle_unlocked_with_commits(
        &top_paths.bundle_dir,
        &merged_rows,
        &final_states,
        &total_ef,
        &total_as,
        committed_attempts,
    )
}

fn reconstruct_remap_from_committed_span(
    span: &D1CommittedAttemptSpan,
    n_staged: usize,
) -> BTreeMap<i64, AnchorId> {
    let mut id_remap = BTreeMap::new();
    for idx in 0..n_staged {
        let assigned = span
            .anchor_ids
            .get(idx)
            .copied()
            .unwrap_or_else(|| span.start_anchor_id + (idx as u64));
        id_remap.insert(idx as i64, AnchorId::new(assigned));
    }
    id_remap
}

/// Atomically merge an isolated per-episode staged 4-file `D1` bundle (`staging_dir`) into a
/// shared `root_bundle_dir`, verifying `generation_manifest.json` SHA-256 digests and rebasing
/// every staged `anchor_id` and `parent_anchor_id` contiguously onto `root_bundle_dir`'s next
/// `AnchorId` across all 4 files (`1:1` row alignment). Retrying an already-committed attempt
/// after `current` switched heals top-level compatibility links and returns the original remap
/// without duplicating rows (`B12`).
pub fn merge_episode_d1_bundle_into_root(
    staging_dir: &Path,
    root_bundle_dir: &Path,
) -> Result<(ParquetSafetensorsBundlePaths, BTreeMap<i64, AnchorId>), InklingCompilerError> {
    merge_episode_d1_bundle_into_root_with_attempt_id(staging_dir, root_bundle_dir, None)
}

/// Like [`merge_episode_d1_bundle_into_root`], with an optional explicit `attempt_id` recorded in
/// `<root_bundle_dir>/current/generation_manifest.json` (`committed_attempts`) for idempotent retry.
pub fn merge_episode_d1_bundle_into_root_with_attempt_id(
    staging_dir: &Path,
    root_bundle_dir: &Path,
    explicit_attempt_id: Option<&str>,
) -> Result<(ParquetSafetensorsBundlePaths, BTreeMap<i64, AnchorId>), InklingCompilerError> {
    let staged_verified = open_and_verify_bundle_members(staging_dir)?;
    let staged_states = D1StatesTensors::read_from_safetensors_file(
        &staged_verified.states_file,
        &staged_verified.paths.states_safetensors,
    )?;
    let staging_digest_sha256 = compute_bundle_composite_sha256(&staged_verified.member_digests);
    let staged_anchors = staged_verified.anchors;
    let staged_ef = staged_verified.fires;
    let staged_as = staged_verified.spans;

    let n_staged = staged_anchors.len();
    if staged_states.n_anchors != n_staged {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "merge_episode_d1_bundle_into_root::staged_states_vs_anchors",
            expected: n_staged,
            actual: staged_states.n_anchors,
        });
    }

    let named_attempt_key: Option<String> = explicit_attempt_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!("attempt:{s}"))
        .or_else(|| {
            staged_states
                .extra_metadata
                .get("attempt_id")
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| format!("attempt:{s}"))
        })
        .or_else(|| {
            if staging_dir
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                == Some(".episodes_staging")
            {
                staging_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .map(|slug| format!("episode_stage:{slug}"))
            } else {
                None
            }
        });
    let digest_attempt_key = format!("stage_sha256:{staging_digest_sha256}");

    let _guard = acquire_d1_bundle_lock(root_bundle_dir)?;
    let root_top = ParquetSafetensorsBundlePaths::from_bundle_dir(root_bundle_dir);
    let root_resolved = resolve_d1_bundle_read_paths_detailed(root_bundle_dir);
    let root_read = &root_resolved.paths;

    let root_has_manifest =
        manifest_present_or_required(&root_resolved.pinned_dir, root_resolved.is_generational);
    let has_root_anchors = root_read.anchors_parquet.is_file()
        && std::fs::metadata(&root_read.anchors_parquet).is_ok_and(|m| m.len() > 0);
    let has_root_states = root_read.states_safetensors.is_file()
        && std::fs::metadata(&root_read.states_safetensors).is_ok_and(|m| m.len() > 0);

    let record_commit = |commits: &mut BTreeMap<String, D1CommittedAttemptSpan>,
                         start_aid: u64,
                         remap: &BTreeMap<i64, AnchorId>| {
        let assigned_vec: Vec<u64> = (0..n_staged)
            .map(|i| {
                remap
                    .get(&(i as i64))
                    .map_or(start_aid + (i as u64), |a| a.get())
            })
            .collect();
        if let Some(ref nkey) = named_attempt_key {
            commits.insert(
                nkey.clone(),
                D1CommittedAttemptSpan {
                    attempt_id: nkey.clone(),
                    staging_digest_sha256: staging_digest_sha256.clone(),
                    start_anchor_id: start_aid,
                    anchor_count: n_staged,
                    anchor_ids: assigned_vec.clone(),
                },
            );
        }
        commits.insert(
            digest_attempt_key.clone(),
            D1CommittedAttemptSpan {
                attempt_id: named_attempt_key
                    .clone()
                    .unwrap_or_else(|| sha256_hex_bytes(staging_dir.as_os_str().as_encoded_bytes())),
                staging_digest_sha256: staging_digest_sha256.clone(),
                start_anchor_id: start_aid,
                anchor_count: n_staged,
                anchor_ids: assigned_vec,
            },
        );
    };

    if !root_has_manifest && !has_root_anchors && !has_root_states {
        let mut id_remap = BTreeMap::new();
        for idx in 0..n_staged {
            id_remap.insert(idx as i64, AnchorId::new(idx as u64));
        }
        let mut commits = BTreeMap::new();
        if n_staged > 0 {
            record_commit(&mut commits, 0, &id_remap);
        }
        let written = write_d1_bundle_unlocked_with_commits(
            &root_top.bundle_dir,
            &staged_anchors,
            &staged_states,
            &staged_ef,
            &staged_as,
            commits,
        )?;
        return Ok((written, id_remap));
    }

    let (mut merged_anchors, mut merged_ef, mut merged_as, existing_states, mut committed_attempts) =
        if root_has_manifest {
            let root_verified = open_and_verify_bundle_members(root_bundle_dir)?;
            let st = D1StatesTensors::read_from_safetensors_file(
                &root_verified.states_file,
                &root_verified.paths.states_safetensors,
            )?;
            let commits = root_verified
                .manifest
                .map(|m| m.committed_attempts)
                .unwrap_or_default();
            (
                root_verified.anchors,
                root_verified.fires,
                root_verified.spans,
                st,
                commits,
            )
        } else {
            if has_root_anchors != has_root_states {
                return Err(bundle_io_err(
                    &root_top.bundle_dir,
                    format!(
                        "incomplete root D1 bundle at {}: anchors_exists={has_root_anchors}, states_exists={has_root_states}",
                        root_top.bundle_dir.display()
                    ),
                ));
            }
            let anchors = read_d1_anchors_parquet(&root_read.anchors_parquet)?;
            let ef = if root_read.expert_fires_parquet.is_file()
                && std::fs::metadata(&root_read.expert_fires_parquet).is_ok_and(|m| m.len() > 0)
            {
                read_d1_expert_fires_parquet(&root_read.expert_fires_parquet)?
            } else {
                Vec::new()
            };
            let spans = if root_read.attn_spans_parquet.is_file()
                && std::fs::metadata(&root_read.attn_spans_parquet).is_ok_and(|m| m.len() > 0)
            {
                read_d1_attn_spans_parquet(&root_read.attn_spans_parquet)?
            } else {
                Vec::new()
            };
            let st = D1StatesTensors::read_from_safetensors_path(&root_read.states_safetensors)?;
            (anchors, ef, spans, st, BTreeMap::new())
        };

    // B12 idempotency guard: if this attempt was already published into `current` (e.g. a prior
    // call failed while refreshing top-level compatibility hardlinks after switching `current`),
    // heal top-level compatibility links and return the already-assigned `AnchorId`s without duplicating rows.
    if let Some(ref nkey) = named_attempt_key {
        if let Some(prev_span) = committed_attempts.get(nkey) {
            if prev_span.staging_digest_sha256 != staging_digest_sha256
                || prev_span.anchor_count != n_staged
            {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "merge_episode_d1_bundle_into_root::conflicting_attempt_id",
                    reason: format!(
                        "attempt_id {nkey:?} already committed in root generation (expected digest={}, count={}) but retry supplied (digest={staging_digest_sha256}, count={n_staged})",
                        prev_span.staging_digest_sha256, prev_span.anchor_count
                    ),
                });
            }
            let healed_top = refresh_top_level_compat_links(root_read, root_bundle_dir)?;
            let remap = reconstruct_remap_from_committed_span(prev_span, n_staged);
            return Ok((healed_top, remap));
        }
    } else if let Some(prev_span) = committed_attempts.get(&digest_attempt_key) {
        if prev_span.anchor_count == n_staged {
            let healed_top = refresh_top_level_compat_links(root_read, root_bundle_dir)?;
            let remap = reconstruct_remap_from_committed_span(prev_span, n_staged);
            return Ok((healed_top, remap));
        }
    }

    let n_existing = merged_anchors.len();
    if existing_states.n_anchors != n_existing {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "merge_episode_d1_bundle_into_root::existing_states_vs_anchors",
            expected: n_existing,
            actual: existing_states.n_anchors,
        });
    }

    if n_staged == 0 {
        let healed_top = refresh_top_level_compat_links(root_read, root_bundle_dir)?;
        return Ok((healed_top, BTreeMap::new()));
    }

    if n_existing == 0 {
        let mut id_remap = BTreeMap::new();
        for idx in 0..n_staged {
            id_remap.insert(idx as i64, AnchorId::new(idx as u64));
        }
        let mut adopted_states = staged_states;
        for (k, v) in existing_states.extra_metadata {
            adopted_states.extra_metadata.entry(k).or_insert(v);
        }
        record_commit(&mut committed_attempts, 0, &id_remap);
        let written = write_d1_bundle_unlocked_with_commits(
            &root_top.bundle_dir,
            &staged_anchors,
            &adopted_states,
            &staged_ef,
            &staged_as,
            committed_attempts,
        )?;
        return Ok((written, id_remap));
    }

    let row_stride = existing_states.site_visits.len() * existing_states.hidden_size;
    if staged_states.site_visits != existing_states.site_visits
        || staged_states.hidden_size != existing_states.hidden_size
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "merge_episode_d1_bundle_into_root::states_shape",
            expected: row_stride,
            actual: staged_states.site_visits.len() * staged_states.hidden_size,
        });
    }

    let base_offset = n_existing as u64;
    let total_anchors = n_existing + n_staged;
    let d = existing_states.hidden_size;
    let mut id_remap = BTreeMap::new();

    merged_anchors.reserve(n_staged);
    for (local_idx, mut rec) in staged_anchors.into_iter().enumerate() {
        let assigned = AnchorId::new(base_offset + (local_idx as u64));
        id_remap.insert(local_idx as i64, assigned);
        rec.anchor_id = assigned;
        rec.parent_anchor_id = match rec.parent_anchor_id {
            AnchorParent::Root => AnchorParent::Root,
            AnchorParent::ChildOf(old_parent) => {
                AnchorParent::ChildOf(AnchorId::new(base_offset + old_parent.get()))
            }
        };
        merged_anchors.push(rec);
    }

    merged_ef.reserve(staged_ef.len());
    for mut ef in staged_ef {
        ef.anchor_id = AnchorId::new(base_offset + ef.anchor_id.get());
        merged_ef.push(ef);
    }

    merged_as.reserve(staged_as.len());
    for mut sp in staged_as {
        sp.anchor_id = AnchorId::new(base_offset + sp.anchor_id.get());
        merged_as.push(sp);
    }

    let mut total_mlp = existing_states.mlp_in_bf16;
    total_mlp.extend_from_slice(&staged_states.mlp_in_bf16);
    let mut total_res = existing_states.resid_post_bf16;
    total_res.extend_from_slice(&staged_states.resid_post_bf16);

    let (total_hf, total_hf_present) = merge_optional_row_bf16(
        n_existing,
        existing_states.h_final_bf16,
        existing_states.h_final_present,
        n_staged,
        staged_states.h_final_bf16.as_deref(),
        staged_states.h_final_present.as_deref(),
        d,
        "merge_episode_d1_bundle_into_root::h_final",
    )?;

    let alpha_cols = match (
        existing_states
            .final_input_alpha_bf16
            .as_ref()
            .map(|_| existing_states.final_input_alpha_cols),
        staged_states
            .final_input_alpha_bf16
            .as_ref()
            .map(|_| staged_states.final_input_alpha_cols),
    ) {
        (None, None) => None,
        (Some(c1), Some(c2)) => {
            if c1 != c2 {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "merge_episode_d1_bundle_into_root::final_input_alpha_cols",
                    expected: c1,
                    actual: c2,
                });
            }
            Some(c1)
        }
        (Some(c), None) | (None, Some(c)) => Some(c),
    };
    let (total_alpha, total_alpha_cols, total_alpha_present) = if let Some(acols) = alpha_cols {
        let (ma, mm) = merge_optional_row_bf16(
            n_existing,
            existing_states.final_input_alpha_bf16,
            existing_states.final_input_alpha_present,
            n_staged,
            staged_states.final_input_alpha_bf16.as_deref(),
            staged_states.final_input_alpha_present.as_deref(),
            acols,
            "merge_episode_d1_bundle_into_root::final_input_alpha",
        )?;
        let eff_c = if ma.is_some() { acols } else { 0 };
        (ma, eff_c, mm)
    } else {
        (None, 0, None)
    };

    let mut merged_meta = existing_states.extra_metadata;
    for (k, v) in staged_states.extra_metadata {
        merged_meta.insert(k, v);
    }

    let final_states = D1StatesTensors {
        site_visits: existing_states.site_visits,
        n_anchors: total_anchors,
        hidden_size: d,
        mlp_in_bf16: total_mlp,
        resid_post_bf16: total_res,
        h_final_bf16: total_hf,
        h_final_present: total_hf_present,
        final_input_alpha_bf16: total_alpha,
        final_input_alpha_cols: total_alpha_cols,
        final_input_alpha_present: total_alpha_present,
        extra_metadata: merged_meta,
    };

    record_commit(&mut committed_attempts, base_offset, &id_remap);

    let written = write_d1_bundle_unlocked_with_commits(
        &root_top.bundle_dir,
        &merged_anchors,
        &final_states,
        &merged_ef,
        &merged_as,
        committed_attempts,
    )?;
    Ok((written, id_remap))
}

/// Atomically backfill `h0_pass` strictly onto `TrajectoryRole::PrimaryEpisode` rows in
/// `<bundle_dir>` under `.d1.lock`, verifying `generation_manifest.json` SHA-256 digests on the
/// pinned generation before reusing member files (`M-3`, `R-8`, `[R2-15]`, `0` Python spawns).
pub fn backfill_d1_h0_pass_parquet(
    bundle_dir: &Path,
    task_id: Option<&str>,
    run_id: Option<&str>,
    h0_pass: bool,
) -> Result<usize, InklingCompilerError> {
    if !bundle_dir.exists() {
        return Ok(0);
    }
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    let resolved_read = resolve_d1_bundle_read_paths_detailed(bundle_dir);
    let read_paths = &resolved_read.paths;
    let check_manifest =
        manifest_present_or_required(&resolved_read.pinned_dir, resolved_read.is_generational);

    if !check_manifest && !read_paths.anchors_parquet.is_file() {
        return Ok(0);
    }

    let (mut rows, prior_commits) = if check_manifest {
        let verified = open_and_verify_bundle_members(bundle_dir)?;
        let commits = verified
            .manifest
            .map(|m| m.committed_attempts)
            .unwrap_or_default();
        (verified.anchors, commits)
    } else {
        (
            read_d1_anchors_parquet(&read_paths.anchors_parquet)?,
            BTreeMap::new(),
        )
    };

    let eff_task = task_id.filter(|s| !s.is_empty());
    let eff_run = run_id.filter(|s| !s.is_empty());

    let mut matched = 0usize;
    let mut mutated = false;
    for row in &mut rows {
        if !row.trajectory_role.is_primary_episode() {
            continue;
        }
        let match_task = eff_task.is_none_or(|t| row.task_id == t);
        let match_run = eff_run.is_none_or(|r| row.run_id == r);
        if match_task && match_run {
            matched += 1;
            if row.episode_verdict.to_optional_bool() != Some(h0_pass) {
                row.set_h0_pass(Some(h0_pass));
                mutated = true;
            }
        }
    }
    if mutated {
        let batch = build_anchors_record_batch(&rows)?;
        if read_paths.expert_fires_parquet.is_file()
            && read_paths.attn_spans_parquet.is_file()
            && read_paths.states_safetensors.is_file()
        {
            let _ = publish_d1_generation_unlocked(
                bundle_dir,
                rows.len(),
                &batch,
                GenerationPayload::ReuseExisting(read_paths),
                prior_commits,
            )?;
        } else {
            let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
            write_parquet_batch_atomic(&batch, &top_paths.anchors_parquet)?;
        }
    }
    Ok(matched)
}
