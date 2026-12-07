use super::*;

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

    let mut final_states = D1StatesTensors {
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
        captured_lm_head_token_ids: existing_states.captured_lm_head_token_ids,
        captured_lm_head_rows_bf16: existing_states.captured_lm_head_rows_bf16,
        extra_metadata: merged_meta,
    };
    final_states.merge_captured_lm_head_table(
        &staged_states.captured_lm_head_token_ids,
        &staged_states.captured_lm_head_rows_bf16,
    )?;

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
                &rows,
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
