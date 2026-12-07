use super::*;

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
                    if top_st.captured_lm_head_token_ids.is_empty()
                        && !cur_st.captured_lm_head_token_ids.is_empty()
                        && top_st.hidden_size == cur_st.hidden_size
                    {
                        top_st.merge_captured_lm_head_table(
                            &cur_st.captured_lm_head_token_ids,
                            &cur_st.captured_lm_head_rows_bf16,
                        )?;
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
        base_cap_lm_ids,
        base_cap_lm_rows,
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
            st.captured_lm_head_token_ids,
            st.captured_lm_head_rows_bf16,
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
                Vec::new(),
                Vec::new(),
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

    let mut final_states = D1StatesTensors {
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
        captured_lm_head_token_ids: base_cap_lm_ids,
        captured_lm_head_rows_bf16: base_cap_lm_rows,
        extra_metadata: merged_meta,
    };
    if let Some(ref incoming_states) = req.states {
        final_states.merge_captured_lm_head_table(
            &incoming_states.captured_lm_head_token_ids,
            &incoming_states.captured_lm_head_rows_bf16,
        )?;
    }

    write_d1_bundle_unlocked_with_commits(
        &top_paths.bundle_dir,
        &merged_rows,
        &final_states,
        &total_ef,
        &total_as,
        committed_attempts,
    )
}

pub(super) fn reconstruct_remap_from_committed_span(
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
