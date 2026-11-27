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
use crate::{D1AnchorRecord, HydratedLabStatesBundle, InklingCompilerError};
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

mod generation;
pub use generation::{install_verified_d1_generation_from_staging, write_d1_bundle};
use generation::{
    publish_d1_generation_unlocked, write_d1_bundle_unlocked_with_commits, GenerationPayload,
};

mod upsert;
pub use upsert::append_or_upsert_d1_bundle;
use upsert::reconstruct_remap_from_committed_span;

mod merge;
pub use merge::{
    backfill_d1_h0_pass_parquet, merge_episode_d1_bundle_into_root,
    merge_episode_d1_bundle_into_root_with_attempt_id,
};
