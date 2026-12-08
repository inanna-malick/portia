use super::*;

/// Resolve the isolated per-episode `D1` staging directory `<root_bundle_dir>/.episodes_staging/<sanitized_episode_id>`
/// used by `portia-lab gym` so concurrent `--jobs >= 2` workers never interleave `states.safetensors`
/// rows ahead of `anchors.parquet`.
#[must_use]
pub fn episode_staging_bundle_dir(root_bundle_dir: &Path, episode_id: &str) -> PathBuf {
    let sanitized: String = episode_id
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let safe_slug = if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        "episode".to_string()
    } else {
        sanitized
    };
    root_bundle_dir.join(".episodes_staging").join(safe_slug)
}

/// Compute the exact number of D1 anchor rows persisted across `turn_records` under `anchor_kinds`
/// (falling back to each turn's `wire_profile.default_capture_anchor_kinds()` when `anchor_kinds` is empty).
#[must_use]
pub fn expected_d1_anchor_count_for_turn_records(
    turn_records: &[ActorTurnStreamRecord],
    anchor_kinds: &[ExoAnchorKind],
) -> usize {
    turn_records
        .iter()
        .map(|rec| {
            let rec_kinds_len = if anchor_kinds.is_empty() {
                rec.wire_profile.default_capture_anchor_kinds().len()
            } else {
                anchor_kinds.len()
            }
            .max(1);
            if let Some(tel) = rec
                .anchor_telemetry
                .as_ref()
                .filter(|t| !t.captured_anchor_kinds.is_empty())
            {
                tel.captured_anchor_kinds.len()
            } else if rec.visit41_anchor_id.is_some() {
                rec_kinds_len
            } else {
                1
            }
        })
        .sum()
}

/// Remove an episode's temporary staging directory and best-effort prune `<root>/.episodes_staging`
/// once the last concurrent episode finishes (`std::fs::remove_dir` is a no-op if non-empty).
pub fn cleanup_episode_staging_bundle_dir(staging_dir: &Path) {
    let _ = std::fs::remove_dir_all(staging_dir);
    if let Some(parent) = staging_dir.parent() {
        if parent.file_name().and_then(|s| s.to_str()) == Some(".episodes_staging") {
            let _ = std::fs::remove_dir(parent);
        }
    }
}

/// Finalize a per-episode staged `D1` bundle (`truncating any orphaned trailing state rows from a
/// timed-out turn`, flushing `anchors.parquet` + `h0_pass`, atomically merging and rebasing `(anchors, states, expert_fires, attn_spans)` into
/// `root_bundle_dir`, rebasing `turn_records[*].visit41_anchor_id` in-place, and removing
/// `staging_dir`).
#[allow(clippy::too_many_arguments)]
pub fn finalize_and_merge_staged_episode_d1_bundle(
    staging_dir: &Path,
    root_bundle_dir: &Path,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    anchor_kinds: &[ExoAnchorKind],
    turn_records: &mut [ActorTurnStreamRecord],
    episode_passed: Option<bool>,
) -> Result<
    (
        ParquetSafetensorsBundlePaths,
        std::collections::BTreeMap<i64, AnchorId>,
    ),
    GymError,
> {
    let resolve_rec_default_kinds = |rec: &ActorTurnStreamRecord| -> &[ExoAnchorKind] {
        if anchor_kinds.is_empty() {
            rec.wire_profile.default_capture_anchor_kinds()
        } else {
            anchor_kinds
        }
    };

    // B12: If `root_bundle_dir`'s active generation ALREADY contains published `PrimaryEpisode`
    // rows for `episode_id` (e.g. retry after `current` switched before compatibility-copy refresh
    // or SQLite remap completed), reconcile `id_remap` idempotently without duplicating rows!
    let existing_root_read = resolve_d1_bundle_read_paths(root_bundle_dir);
    if existing_root_read.anchors_parquet.is_file() {
        if let Ok(existing_rows) = read_d1_anchors_parquet(&existing_root_read.anchors_parquet) {
            let mut ep_rows: Vec<_> = existing_rows
                .into_iter()
                .filter(|r| {
                    r.run_id == episode_id
                        && r.trajectory_role == portia_core::exo::TrajectoryRole::PrimaryEpisode
                })
                .collect();
            if !ep_rows.is_empty() {
                ep_rows.sort_by_key(|r| r.anchor_id);
                let mut local_ids: Vec<i64> = Vec::new();
                for (idx, rec) in turn_records.iter().enumerate() {
                    let rec_kinds_len = resolve_rec_default_kinds(rec).len().max(1);
                    if let Some(tel) = rec
                        .anchor_telemetry
                        .as_ref()
                        .filter(|t| !t.captured_anchor_kinds.is_empty())
                    {
                        for (k_off, kind) in tel.captured_anchor_kinds.iter().enumerate() {
                            if let Some(&aid) = tel.anchor_ids_by_kind.get(kind) {
                                local_ids.push(aid);
                            } else if let Some(base) = rec.visit41_anchor_id {
                                local_ids
                                    .push(base.saturating_add(i64::try_from(k_off).unwrap_or(0)));
                            }
                        }
                    } else if let Some(base) = rec.visit41_anchor_id {
                        for k_off in 0..rec_kinds_len {
                            local_ids.push(base.saturating_add(i64::try_from(k_off).unwrap_or(0)));
                        }
                    } else if let Ok(aid) = i64::try_from(idx) {
                        local_ids.push(aid);
                    }
                }
                let mut id_remap = std::collections::BTreeMap::new();
                for (loc, row) in local_ids.into_iter().zip(ep_rows.iter()) {
                    id_remap.insert(loc, row.anchor_id);
                }
                if let Some(passed) = episode_passed {
                    let _ = backfill_episode_h0_pass_parquet(
                        root_bundle_dir,
                        Some(task_id),
                        Some(episode_id),
                        passed,
                    )?;
                }
                let i64_remap: std::collections::BTreeMap<i64, i64> =
                    id_remap.iter().map(|(&l, &g)| (l, g.as_i64())).collect();
                for rec in turn_records.iter_mut() {
                    if let Some(local_aid) = rec.visit41_anchor_id {
                        if let Some(&global_aid) = id_remap.get(&local_aid) {
                            rec.visit41_anchor_id = Some(global_aid.as_i64());
                        }
                    }
                    if let Some(ref mut tel) = rec.anchor_telemetry {
                        tel.rebase_anchor_ids(&i64_remap);
                    }
                }
                cleanup_episode_staging_bundle_dir(staging_dir);
                return Ok((
                    ParquetSafetensorsBundlePaths::from_bundle_dir(root_bundle_dir),
                    id_remap,
                ));
            }
        }
    }

    let expected_staged_anchors =
        expected_d1_anchor_count_for_turn_records(turn_records, anchor_kinds);

    let staging_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(staging_dir);
    truncate_d1_states_safetensors_to_anchors(
        &staging_paths.states_safetensors,
        expected_staged_anchors,
    )
    .map_err(|e| GymError::ParquetBundleWrite {
        path: staging_paths.states_safetensors.display().to_string(),
        detail: e.to_string(),
    })?;

    write_episode_anchors_parquet(
        staging_dir,
        episode_id,
        task_id,
        arm,
        anchor_kinds,
        turn_records,
        episode_passed,
    )?;
    if let Some(passed) = episode_passed {
        let _ =
            backfill_episode_h0_pass_parquet(staging_dir, Some(task_id), Some(episode_id), passed)?;
    }

    let root_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(root_bundle_dir);
    let (merged_paths, id_remap) = merge_episode_d1_bundle_into_root(staging_dir, root_bundle_dir)
        .map_err(|e| GymError::ParquetBundleWrite {
            path: root_paths.anchors_parquet.display().to_string(),
            detail: format!("{e}; retained episode capture at {}", staging_dir.display()),
        })?;

    let i64_remap: std::collections::BTreeMap<i64, i64> =
        id_remap.iter().map(|(&l, &g)| (l, g.as_i64())).collect();
    for rec in turn_records.iter_mut() {
        if let Some(local_aid) = rec.visit41_anchor_id {
            if let Some(&global_aid) = id_remap.get(&local_aid) {
                rec.visit41_anchor_id = Some(global_aid.as_i64());
            }
        }
        if let Some(ref mut tel) = rec.anchor_telemetry {
            tel.rebase_anchor_ids(&i64_remap);
        }
    }
    cleanup_episode_staging_bundle_dir(staging_dir);

    Ok((merged_paths, id_remap))
}

/// Atomically backfill `h0_pass` in `<bundle_dir>/anchors.parquet` in pure Rust (`S3 P1-3`,
/// restricted to `TrajectoryRole::PrimaryEpisode` rows per `M-3`).
pub fn backfill_episode_h0_pass_parquet(
    bundle_dir: &Path,
    task_id: Option<&str>,
    run_id: Option<&str>,
    h0_pass: bool,
) -> Result<usize, GymError> {
    let bundle = portia_compiler_inkling::resolve_d1_bundle_read_paths(bundle_dir);
    if !bundle.anchors_parquet.is_file() {
        return Ok(0);
    }

    backfill_d1_h0_pass_parquet(bundle_dir, task_id, run_id, h0_pass).map_err(|e| {
        GymError::ParquetBundleWrite {
            path: bundle.anchors_parquet.display().to_string(),
            detail: e.to_string(),
        }
    })
}

pub(super) fn d1_int32(
    bundle_dir: &Path,
    field: &str,
    value: impl TryInto<i32> + std::fmt::Display + Copy,
) -> Result<i32, GymError> {
    value.try_into().map_err(|_| GymError::ParquetBundleWrite {
        path: bundle_dir.display().to_string(),
        detail: format!("{field} value {value} exceeds the D1 Int32 column range"),
    })
}

/// Write or atomically append episode turn anchor metadata into the canonical 4-file `D1` bundle
/// (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`, `states.safetensors`) in pure Rust.
pub fn write_episode_anchors_parquet(
    bundle_dir: &Path,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    anchor_kinds: &[ExoAnchorKind],
    turn_records: &[ActorTurnStreamRecord],
    episode_passed: Option<bool>,
) -> Result<PathBuf, GymError> {
    let repo_slug = portia_core::exo::RepoSlug::infer_from_task_id(task_id);
    let resolve_rec_kinds = |rec: &ActorTurnStreamRecord| -> &[ExoAnchorKind] {
        if anchor_kinds.is_empty() {
            rec.wire_profile.default_capture_anchor_kinds()
        } else {
            anchor_kinds
        }
    };

    let mut anchors = Vec::with_capacity(turn_records.len() * anchor_kinds.len().max(1));
    let mut expert_fires = Vec::new();
    let mut attn_spans = Vec::new();
    for (idx, rec) in turn_records.iter().enumerate() {
        let posture = serde_json::to_value(rec.posture_after)?;
        let posture_txt = posture.as_str().unwrap_or("clean");
        let actor_str = rec.actor_id.as_str();
        let actor_path = if actor_str == "root" {
            "/root".to_string()
        } else {
            format!("/root/{actor_str}")
        };
        let handoff_tok_idx = rec
            .bank_spans
            .iter()
            .find(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ModeLabel | RelayPhase::PostThinkingPrefill
                )
            })
            .map_or_else(
                || rec.bank_spans.last().map_or(0, |s| s.token_hi),
                |s| s.token_lo,
            );
        let kv_tokens = rec
            .bank_spans
            .last()
            .map_or(handoff_tok_idx, |s| s.token_hi);
        let mutated = if rec.outcome_ok
            && (matches!(
                rec.channel,
                ExoChannel::Edit | ExoChannel::Commit | ExoChannel::Rewind
            ) || (matches!(
                rec.wire_profile,
                portia_core::exo::ExoWireProfile::TmlNativeBash
                    | portia_core::exo::ExoWireProfile::TmlNativeTools
            ) && rec.channel == ExoChannel::Bash))
        {
            let before = RecordedVcsCoordinate::<portia_core::coords::JjOpId>::from_raw(
                &rec.pre_turn_jj_op_id,
            );
            let after =
                RecordedVcsCoordinate::<portia_core::coords::JjOpId>::from_raw(&rec.jj_op_id);
            match (before, after) {
                (RecordedVcsCoordinate::Valid(a), RecordedVcsCoordinate::Valid(b)) => Some(a != b),
                _ => None,
            }
        } else {
            Some(false)
        };
        let bounced = !rec.outcome_ok;
        let obs_preview =
            if !rec.outcome_ok && rec.posture_after == WorktreePosture::IntegrationUnverified {
                "integration_unverified".to_string()
            } else if rec.outcome_ok {
                format!("ok:{posture_txt}")
            } else {
                format!("err:{posture_txt}")
            };
        let phenom_tag = if !rec.outcome_ok && rec.channel == ExoChannel::Respond {
            Some("mech:premature_respond_bounce")
        } else if rec.posture_after == WorktreePosture::IntegrationUnverified {
            Some("mech:integration_unverified")
        } else {
            None
        };

        let effective_kinds = resolve_rec_kinds(rec);
        let tel_opt = rec.anchor_telemetry.as_ref();
        let kinds: &[ExoAnchorKind] =
            if let Some(tel) = tel_opt.filter(|t| !t.captured_anchor_kinds.is_empty()) {
                &tel.captured_anchor_kinds
            } else if rec.visit41_anchor_id.is_some() {
                effective_kinds
            } else {
                &effective_kinds[..1]
            };

        let mut emitted_anchor_ids = std::collections::BTreeSet::new();
        for (k_offset, kind) in kinds.iter().enumerate() {
            let aid = tel_opt
                .and_then(|t| t.anchor_ids_by_kind.get(kind).copied())
                .or_else(|| match rec.visit41_anchor_id {
                    Some(base) => i64::try_from(k_offset)
                        .ok()
                        .and_then(|offset| base.checked_add(offset)),
                    None => i64::try_from(idx).ok(),
                })
                .ok_or_else(|| GymError::ParquetBundleWrite {
                    path: bundle_dir.display().to_string(),
                    detail: "episode anchor ID exceeds the D1 Int64 column range".to_owned(),
                })?;
            emitted_anchor_ids.insert(aid);

            let measured_tok_idx = tel_opt
                .and_then(|t| t.anchor_token_indices.get(kind).copied())
                .unwrap_or(handoff_tok_idx);
            let emitted_token_id =
                match tel_opt.and_then(|t| t.anchor_emitted_token_ids.get(kind).copied()) {
                    Some(tid) => Some(d1_int32(bundle_dir, "emitted_token_id", tid)?),
                    None => matches!(kind, ExoAnchorKind::CotEndHandoff)
                        .then(|| {
                            let fallback_tid_opt = match rec.wire_profile {
                                portia_core::exo::ExoWireProfile::LegacyJson
                                | portia_core::exo::ExoWireProfile::NativeSympathetic => {
                                    Some(rec.channel.token_id())
                                }
                                portia_core::exo::ExoWireProfile::TmlNativeBash => {
                                    Some(portia_core::exo::TOK_H200K_BASH_NAME)
                                }
                                portia_core::exo::ExoWireProfile::TmlNativeTools => {
                                    match rec.channel {
                                        ExoChannel::Bash => {
                                            Some(portia_core::exo::TOK_H200K_BASH_NAME)
                                        }
                                        ExoChannel::Respond => {
                                            Some(portia_core::exo::TOK_CONTENT_TEXT)
                                        }
                                        ExoChannel::Read
                                        | ExoChannel::Edit
                                        | ExoChannel::Rg
                                        | ExoChannel::Fork
                                        | ExoChannel::Rewind
                                        | ExoChannel::MsgSubagent
                                        | ExoChannel::MsgParent
                                        | ExoChannel::Commit
                                        | ExoChannel::Escalate
                                        | ExoChannel::Fold
                                        | ExoChannel::Python => None,
                                    }
                                }
                            };
                            fallback_tid_opt
                                .map(|tid| d1_int32(bundle_dir, "emitted_token_id", tid))
                                .transpose()
                        })
                        .transpose()?
                        .flatten(),
                };
            let opcode_margin_logits = tel_opt
                .and_then(|t| t.anchor_opcode_margins.get(kind).copied().flatten())
                .or_else(|| {
                    matches!(kind, ExoAnchorKind::CotEndHandoff)
                        .then(|| tel_opt.and_then(|t| t.opcode_margin_logits))
                        .flatten()
                })
                .filter(|m| m.is_finite());

            anchors.push(D1IncomingAnchor {
                capture_provenance: rec.capture_provenance.clone(),
                requested_anchor_id: Some(aid),
                run_id: Some(episode_id.to_owned()),
                task_id: Some(task_id.to_owned()),
                repo_slug: Some(repo_slug.as_str().to_owned()),
                trajectory_role: Some(
                    portia_core::exo::TrajectoryRole::PrimaryEpisode.to_wire_string(),
                ),
                arm: Some(arm.as_str().to_owned()),
                habitat: Some("swe".to_owned()),
                actor_id: Some(actor_str.to_owned()),
                actor_path: Some(actor_path.clone()),
                role_stance: Some(rec.role_stance.as_str().to_owned()),
                turn_seq: Some(d1_int32(bundle_dir, "turn_seq", rec.global_step)?),
                anchor_kind: Some(kind.as_str().to_owned()),
                tok_idx: Some(d1_int32(bundle_dir, "tok_idx", measured_tok_idx)?),
                channel: Some(rec.channel.as_str().to_owned()),
                mutated,
                bounced: Some(bounced),
                kv_tokens: Some(d1_int32(bundle_dir, "kv_tokens", kv_tokens)?),
                h0_pass: episode_passed,
                opcode_margin_logits,
                emitted_token_id,
                v41_whitened_max_lag4_cos: rec.v41_whitened_max_lag4_cos,
                obs_preview: Some(obs_preview.clone()),
                payload_preview: Some(format!("turn_id={} posture={posture_txt}", rec.turn_id.0)),
                route_score_domain: Some("exo_isa_13".to_owned()),
                phenomenon_tag: phenom_tag.map(str::to_owned),
                ..D1IncomingAnchor::default()
            });
        }

        // B4: Forward ONLY real worker-measured MoE router choices (`expert_fires`) and per-head
        // attention rows (`attn_spans`) — `0` fabricated Visit-47/head-0 projections!
        if let Some(tel) = tel_opt {
            for ef in &tel.top8_expert_fires {
                if emitted_anchor_ids.contains(&ef.anchor_id)
                    && ef.top8_ids.len() == ef.top8_weights.len()
                    && ef.top8_weights.iter().all(|w| w.is_finite())
                {
                    let parsed_ids: Result<Vec<ExpertIndex>, _> = ef
                        .top8_ids
                        .iter()
                        .map(|&id| ExpertIndex::try_new(id))
                        .collect();
                    let top8_ids = parsed_ids.map_err(|e| GymError::ParquetBundleWrite {
                        path: bundle_dir.display().to_string(),
                        detail: format!("invalid ExpertIndex in top8_expert_fires: {e}"),
                    })?;
                    expert_fires.push(D1IncomingExpertFire {
                        anchor_id: ef.anchor_id,
                        visit_idx: VisitStepIndex::new(usize::from(ef.visit_idx)),
                        layer: LayerIndex::new(usize::from(ef.layer)),
                        top8_ids,
                        top8_weights: ef.top8_weights.to_vec(),
                    });
                }
            }
            for sp in &tel.attn_spans {
                if emitted_anchor_ids.contains(&sp.anchor_id) && sp.attn_mass.is_finite() {
                    attn_spans.push(D1IncomingAttnSpan {
                        anchor_id: sp.anchor_id,
                        visit_idx: VisitStepIndex::new(usize::from(sp.visit_idx)),
                        head_id: sp.head_id,
                        span_kind: sp.span_kind.clone(),
                        attn_mass: sp.attn_mass,
                    });
                }
            }
        }
    }

    let existing = portia_compiler_inkling::resolve_d1_bundle_read_paths(bundle_dir);
    let req = D1AppendBundleRequest {
        anchors,
        expert_fires,
        attn_spans,
        site_visits: (!existing.states_safetensors.is_file()).then(Vec::new),
        ..D1AppendBundleRequest::default()
    };
    let bundle =
        append_or_upsert_d1_bundle(bundle_dir, &req).map_err(|e| GymError::ParquetBundleWrite {
            path: existing.anchors_parquet.display().to_string(),
            detail: e.to_string(),
        })?;
    Ok(bundle.anchors_parquet)
}

pub(super) fn extract_captured_sites_row_f32(
    captured_sites: &portia_core::coords::SiteMap<portia_core::CapturedLayerState>,
    site_visits: &[i16],
    hidden_size: usize,
    vault_path: &Path,
    label: &str,
) -> Result<(Vec<f32>, Vec<f32>), GymError> {
    use portia_core::coords::{RecurrentLoopTopology, VisitStepIndex};

    if captured_sites.is_empty() {
        return Err(GymError::ParquetBundleWrite {
            path: vault_path.display().to_string(),
            detail: format!(
                "{label} has empty captured_sites; appending Phenomenon Vault rows without real [n_sites, D] states is forbidden"
            ),
        });
    }
    let mut mlp_row = Vec::with_capacity(site_visits.len() * hidden_size);
    let mut res_row = Vec::with_capacity(site_visits.len() * hidden_size);
    for &vs_i16 in site_visits {
        let vs_usize = usize::try_from(vs_i16).map_err(|_| GymError::ParquetBundleWrite {
            path: vault_path.display().to_string(),
            detail: format!("negative site_visit={vs_i16} in Phenomenon Vault"),
        })?;
        let coord = RecurrentLoopTopology::INKLING_2_MINI_3PASS
            .step_to_site(VisitStepIndex::new(vs_usize))
            .ok_or_else(|| GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!("invalid site_visit={vs_usize} for INKLING_2_MINI_3PASS"),
            })?;
        let st = captured_sites
            .get(&coord)
            .ok_or_else(|| GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!(
                    "{label} missing captured_sites entry for site {coord} (step {vs_usize})"
                ),
            })?;
        if st.pre_mlp.len() != hidden_size || st.pre_mlp.iter().any(|x| !x.is_finite()) {
            return Err(GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!(
                    "{label} site {coord} pre_mlp length={} (expected {hidden_size}) or non-finite",
                    st.pre_mlp.len()
                ),
            });
        }
        let Some(ref res_vec) = st.residual else {
            return Err(GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!("{label} site {coord} missing residual (`resid_post`) vector"),
            });
        };
        if res_vec.len() != hidden_size || res_vec.iter().any(|x| !x.is_finite()) {
            return Err(GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!(
                    "{label} site {coord} residual length={} (expected {hidden_size}) or non-finite",
                    res_vec.len()
                ),
            });
        }
        mlp_row.extend(st.pre_mlp.iter().map(|&v| v as f32));
        res_row.extend(res_vec.iter().map(|&v| v as f32));
    }
    Ok((mlp_row, res_row))
}
