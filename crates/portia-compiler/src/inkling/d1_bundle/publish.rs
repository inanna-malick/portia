//! Generational `D1` bundle validator, hydrated loader, publisher, natural-key upserter,
//! staged episode merger, and `h0_pass` backfiller (`[R2-15]`).

use super::lock::acquire_d1_bundle_lock;
use super::manifest::{
    open_and_sha256_file_64k, prune_stale_d1_generations, resolve_d1_bundle_read_paths_detailed,
    sha256_hex_file, verify_manifest_against_digests, D1BundleValidationReport,
    D1GenerationManifest, D1ManifestVerifyError, D1_BUNDLE_SCHEMA_VERSION, D1_CURRENT_SYMLINK_NAME,
    D1_GENERATIONS_DIRNAME, D1_GENERATION_MANIFEST_FILENAME,
};
use super::parquet_io::{
    build_anchors_record_batch, build_attn_spans_record_batch, build_expert_fires_record_batch,
    read_d1_anchors_parquet, read_d1_anchors_parquet_from_file, read_d1_attn_spans_parquet,
    read_d1_attn_spans_parquet_from_file, read_d1_expert_fires_parquet,
    read_d1_expert_fires_parquet_from_file, write_parquet_batch_atomic,
};
use super::states_io::{
    hydrate_lab_states_from_open_file, write_states_safetensors_atomic, D1StatesTensors,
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
    manifest: Option<D1GenerationManifest>,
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

    let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(root_dir);
    hardlink_or_copy_atomic(&gen_paths.anchors_parquet, &top_paths.anchors_parquet)?;
    hardlink_or_copy_atomic(
        &gen_paths.expert_fires_parquet,
        &top_paths.expert_fires_parquet,
    )?;
    hardlink_or_copy_atomic(&gen_paths.attn_spans_parquet, &top_paths.attn_spans_parquet)?;
    hardlink_or_copy_atomic(&gen_paths.states_safetensors, &top_paths.states_safetensors)?;
    fsync_dir_best_effort(root_dir);

    // Age+count-gated cleanup: retains at least 4 newest generations AND any generation < 60s old
    // so concurrent lock-free readers that resolved `current` right before the swap never see ENOENT.
    prune_stale_d1_generations(root_dir, &gen_dir_name);

    Ok(top_paths)
}

fn write_d1_bundle_unlocked(
    bundle_dir: &Path,
    anchors: &[D1AnchorRecord],
    states: &D1StatesTensors,
    expert_fires: &[D1ExpertFireRecord],
    attn_spans: &[D1AttnSpanRecord],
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

/// Atomically append or upsert rows into a canonical 4-file `D1` bundle (`1:1` parity with
/// `bundle_io.append_to_unified_bundle`: natural-key `(run_id, actor_id, turn_seq, anchor_kind, trajectory_role)`
/// upsert, `k_div` non-clobbering append, banning `bf16::ZERO` state fabrication on appended rows,
/// manifest SHA-256 verification of prior generations, and generational publication under `.d1.lock`).
pub fn append_or_upsert_d1_bundle(
    bundle_dir: &Path,
    req: &D1AppendBundleRequest,
) -> Result<ParquetSafetensorsBundlePaths, InklingCompilerError> {
    let _guard = acquire_d1_bundle_lock(bundle_dir)?;
    let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
    let resolved_read = resolve_d1_bundle_read_paths_detailed(bundle_dir);
    let read_paths = &resolved_read.paths;

    let (existing_anchors, existing_ef, existing_as, mut existing_states) =
        if manifest_present_or_required(&resolved_read.pinned_dir, resolved_read.is_generational) {
            let verified = open_and_verify_bundle_members(bundle_dir)?;
            let st = D1StatesTensors::read_from_safetensors_file(
                &verified.states_file,
                &verified.paths.states_safetensors,
            )?;
            (verified.anchors, verified.fires, verified.spans, Some(st))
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
            (anchors, ef, spans, st)
        };

    // Prefer pre-streamed top-level `states.safetensors` when `GymTraceDeck` / worker grew it ahead
    // of `current/` prior to Parquet flush; otherwise read from `read_paths.states_safetensors`.
    if req.states.is_none()
        && top_paths.states_safetensors != read_paths.states_safetensors
        && top_paths.states_safetensors.is_file()
        && std::fs::metadata(&top_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
    {
        if let Ok(top_st) = D1StatesTensors::read_from_safetensors_path(&top_paths.states_safetensors)
        {
            if existing_states
                .as_ref()
                .is_none_or(|cur_st| top_st.n_anchors > cur_st.n_anchors)
            {
                existing_states = Some(top_st);
            }
        }
    }

    let n_existing = existing_anchors.len();
    let (site_visits, eff_d, mut merged_meta, base_mlp, base_res, base_hf) = match existing_states {
        Some(st) => {
            let sv = st.site_visits;
            let d = st.hidden_size;
            (
                sv,
                d,
                st.extra_metadata,
                st.mlp_in_bf16,
                st.resid_post_bf16,
                st.h_final_bf16,
            )
        }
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
            (sv, d, BTreeMap::new(), Vec::new(), Vec::new(), None)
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
    let (mut total_mlp, mut total_res, mut total_hf) = (base_mlp, base_res, base_hf);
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
        total_hf = match (total_hf.take(), &incoming_states.h_final_bf16) {
            (Some(mut existing_hf), Some(new_hf)) => {
                existing_hf.extend_from_slice(new_hf);
                Some(existing_hf)
            }
            (Some(existing_hf), None) if n_appended == 0 => Some(existing_hf),
            (None, Some(new_hf)) if n_existing == 0 => Some(new_hf.clone()),
            _ => None,
        };
        for (k, v) in &incoming_states.extra_metadata {
            merged_meta.insert(k.clone(), v.clone());
        }
    } else if total_mlp.len() == target_elems && total_res.len() == target_elems {
        if let Some(ref hf) = total_hf {
            let target_hf_elems = total_anchors * eff_d;
            if hf.len() < target_hf_elems {
                total_hf = None;
            } else if hf.len() > target_hf_elems {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "append_or_upsert_d1_bundle::prepopulated_h_final",
                    expected: target_hf_elems,
                    actual: hf.len(),
                });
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

    let final_states = D1StatesTensors {
        site_visits,
        n_anchors: total_anchors,
        hidden_size: eff_d,
        mlp_in_bf16: total_mlp,
        resid_post_bf16: total_res,
        h_final_bf16: total_hf,
        extra_metadata: merged_meta,
    };

    write_d1_bundle_unlocked(
        &top_paths.bundle_dir,
        &merged_rows,
        &final_states,
        &total_ef,
        &total_as,
    )
}

/// Atomically merge an isolated per-episode staged 4-file `D1` bundle (`staging_dir`) into a
/// shared `root_bundle_dir`, verifying `generation_manifest.json` SHA-256 digests and rebasing
/// every staged `anchor_id` and `parent_anchor_id` contiguously onto `root_bundle_dir`'s next
/// `AnchorId` across all 4 files (`1:1` row alignment).
pub fn merge_episode_d1_bundle_into_root(
    staging_dir: &Path,
    root_bundle_dir: &Path,
) -> Result<(ParquetSafetensorsBundlePaths, BTreeMap<i64, AnchorId>), InklingCompilerError> {
    let staged_verified = open_and_verify_bundle_members(staging_dir)?;
    let staged_states = D1StatesTensors::read_from_safetensors_file(
        &staged_verified.states_file,
        &staged_verified.paths.states_safetensors,
    )?;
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

    if !root_has_manifest && !has_root_anchors && !has_root_states {
        let mut id_remap = BTreeMap::new();
        for idx in 0..n_staged {
            id_remap.insert(idx as i64, AnchorId::new(idx as u64));
        }
        let written = write_d1_bundle_unlocked(
            &root_top.bundle_dir,
            &staged_anchors,
            &staged_states,
            &staged_ef,
            &staged_as,
        )?;
        return Ok((written, id_remap));
    }

    let (mut merged_anchors, mut merged_ef, mut merged_as, existing_states) = if root_has_manifest {
        let root_verified = open_and_verify_bundle_members(root_bundle_dir)?;
        let st = D1StatesTensors::read_from_safetensors_file(
            &root_verified.states_file,
            &root_verified.paths.states_safetensors,
        )?;
        (
            root_verified.anchors,
            root_verified.fires,
            root_verified.spans,
            st,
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
        (anchors, ef, spans, st)
    };

    let n_existing = merged_anchors.len();
    if existing_states.n_anchors != n_existing {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "merge_episode_d1_bundle_into_root::existing_states_vs_anchors",
            expected: n_existing,
            actual: existing_states.n_anchors,
        });
    }

    if n_staged == 0 {
        return Ok((root_top, BTreeMap::new()));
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
        let written = write_d1_bundle_unlocked(
            &root_top.bundle_dir,
            &staged_anchors,
            &adopted_states,
            &staged_ef,
            &staged_as,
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

    let total_hf = match (existing_states.h_final_bf16, staged_states.h_final_bf16) {
        (Some(mut ex_hf), Some(st_hf)) => {
            ex_hf.extend_from_slice(&st_hf);
            Some(ex_hf)
        }
        (Some(ex_hf), None) if staged_states.n_anchors == 0 => Some(ex_hf),
        (None, Some(st_hf)) if n_existing == 0 => Some(st_hf),
        _ => None,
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
        extra_metadata: merged_meta,
    };

    let written = write_d1_bundle_unlocked(
        &root_top.bundle_dir,
        &merged_anchors,
        &final_states,
        &merged_ef,
        &merged_as,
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

    let mut rows = if check_manifest {
        open_and_verify_bundle_members(bundle_dir)?.anchors
    } else {
        read_d1_anchors_parquet(&read_paths.anchors_parquet)?
    };

    let eff_task = task_id.filter(|s| !s.is_empty());
    let eff_run = run_id.filter(|s| !s.is_empty());

    let mut updated = 0usize;
    for row in &mut rows {
        if !row.trajectory_role.is_primary_episode() {
            continue;
        }
        let match_task = eff_task.is_none_or(|t| row.task_id == t);
        let match_run = eff_run.is_none_or(|r| row.run_id == r);
        if match_task && match_run {
            row.set_h0_pass(Some(h0_pass));
            updated += 1;
        }
    }
    if updated > 0 {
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
            )?;
        } else {
            let top_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
            write_parquet_batch_atomic(&batch, &top_paths.anchors_parquet)?;
        }
    }
    Ok(updated)
}
