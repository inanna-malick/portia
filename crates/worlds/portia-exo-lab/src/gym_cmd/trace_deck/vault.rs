use super::*;

/// Append `(Sibling_Pass ⊥ Sibling_Fail)` `k_div_pre_cursor` + `k_div` contrast rows from a
/// [`SiblingMiningReceipt`] into a canonical `D1` Phenomenon Vault (`anchors.parquet` +
/// `states.safetensors`), stamping explicit [`portia_core::exo::TrajectoryRole`] and [`portia_core::exo::RepoSlug`],
/// computing real `first_token_divergence` on `turn_tokens`, and requiring real `[n_sites, D]` state tensors (`M-3`, `M-4`).
#[allow(clippy::too_many_arguments)]
pub fn append_mined_siblings_to_phenomenon_vault(
    vault_dir: &Path,
    run_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    parent_anchor_id: Option<i64>,
    phenomenon_tag: Option<&str>,
    mining: &SiblingMiningReceipt,
) -> Result<ParquetSafetensorsBundlePaths, GymError> {
    use portia_compiler::inkling::{
        first_token_divergence, resolve_d1_bundle_read_paths, D1StatesTensors,
    };
    use portia_core::coords::RecurrentLoopTopology;
    use portia_core::exo::{RepoSlug, TrajectoryRole};

    let read_paths = resolve_d1_bundle_read_paths(vault_dir);
    let divergent_siblings: Vec<(&MinedSiblingRollout, usize)> = mining
        .siblings
        .iter()
        .filter_map(|sib| {
            let k_div = first_token_divergence(&sib.turn_tokens, &mining.baseline_fail_tokens)?;
            (k_div < sib.turn_tokens.len() && k_div < mining.baseline_fail_tokens.len())
                .then_some((sib, k_div))
        })
        .collect();

    if divergent_siblings.is_empty() {
        if read_paths.anchors_parquet.is_file() {
            return Ok(ParquetSafetensorsBundlePaths::from_bundle_dir(vault_dir));
        }
        return Err(GymError::ParquetBundleWrite {
            path: read_paths.anchors_parquet.display().to_string(),
            detail: "no mined sibling diverged from baseline_fail_tokens (skipping synthetic k_div fabrication)"
                .to_string(),
        });
    }

    let existing_states = if read_paths.states_safetensors.is_file()
        && std::fs::metadata(&read_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
    {
        Some(
            D1StatesTensors::read_from_safetensors_path(&read_paths.states_safetensors).map_err(
                |e| GymError::ParquetBundleWrite {
                    path: read_paths.states_safetensors.display().to_string(),
                    detail: e.to_string(),
                },
            )?,
        )
    } else {
        None
    };

    let has_measured_cursors = !mining.baseline_k_div_cursors.is_empty()
        || divergent_siblings
            .iter()
            .any(|(sib, _)| sib.k_div_post_cursor.is_some() || sib.k_div_pre_cursor.is_some());

    let (site_visits, hidden_size) = if let Some(ref st) = existing_states {
        (st.site_visits.clone(), st.hidden_size)
    } else {
        let sample_map = if let Some(cur) = mining.baseline_k_div_cursors.first() {
            &cur.captured_sites
        } else if let Some(cur) = divergent_siblings[0].0.k_div_post_cursor.as_ref() {
            &cur.captured_sites
        } else if !mining.baseline_captured_sites.is_empty() {
            &mining.baseline_captured_sites
        } else {
            &divergent_siblings[0].0.captured_sites
        };
        if sample_map.is_empty() {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail:
                    "cannot initialize Phenomenon Vault without captured_sites on mined siblings"
                        .to_string(),
            });
        }
        let mut sv = Vec::with_capacity(sample_map.len());
        let mut d_opt = None;
        for (&coord, st) in sample_map {
            let step = RecurrentLoopTopology::INKLING_2_MINI_3PASS
                .site_to_step(coord)
                .ok_or_else(|| GymError::ParquetBundleWrite {
                    path: read_paths.states_safetensors.display().to_string(),
                    detail: format!("invalid site {coord} in captured_sites"),
                })?;
            sv.push(i16::try_from(step.get()).unwrap_or(41));
            if d_opt.is_none() {
                d_opt = Some(st.pre_mlp.len());
            }
        }
        sv.sort_unstable();
        let d = d_opt
            .filter(|&d| d > 0)
            .ok_or_else(|| GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "captured_sites pre_mlp has hidden_size == 0".to_string(),
            })?;
        (sv, d)
    };

    // B2: When appending to an existing flight/episode vault (`existing_states.is_some()`), require
    // an exact in-bounds `parent_anchor_id` rather than substituting `global_step` or leaving `None`!
    let existing_parent = if let Some(ref st) = existing_states {
        let Some(pid) = parent_anchor_id else {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "missing parent_anchor_id when appending counterfactual siblings into an existing vault (B2)"
                    .to_string(),
            });
        };
        let pid_u = usize::try_from(pid).map_err(|_| GymError::ParquetBundleWrite {
            path: read_paths.states_safetensors.display().to_string(),
            detail: format!("negative parent_anchor_id={pid} for existing vault"),
        })?;
        if pid_u >= st.n_anchors {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: format!(
                    "parent_anchor_id={pid_u} >= existing states.n_anchors={} (missing parent anchor in vault)",
                    st.n_anchors
                ),
            });
        }
        Some(pid)
    } else {
        None
    };

    let shared = D1IncomingAnchor {
        capture_provenance: mining.baseline_capture_provenance.clone(),
        run_id: Some(run_id.to_owned()),
        task_id: Some(task_id.to_owned()),
        repo_slug: Some(RepoSlug::infer_from_task_id(task_id).as_str().to_owned()),
        arm: Some(arm.as_str().to_owned()),
        habitat: Some("swe".to_owned()),
        actor_id: Some("root".to_owned()),
        actor_path: Some("/root".to_owned()),
        role_stance: Some("implementer".to_owned()),
        turn_seq: Some(d1_int32(vault_dir, "turn_seq", mining.target_turn_id.0)?),
        route_score_domain: Some("exo_isa_13".to_owned()),
        phenomenon_tag: phenomenon_tag.map(str::to_owned),
        ..D1IncomingAnchor::default()
    };
    let token_position = |field, offset| {
        d1_int32(
            vault_dir,
            field,
            mining.prefix_unchanged_tokens.saturating_add(offset),
        )
    };

    let mut anchors = Vec::new();
    let mut batch_mlp_f32 = Vec::new();
    let mut batch_res_f32 = Vec::new();

    if has_measured_cursors {
        // B2 + B3: True measured pre-divergence (`k_div - 1` -> `k_div_pre_cursor`) and post-divergence
        // (`k_div` -> `k_div`) cursor coordinates for BOTH baseline and divergent siblings, with
        // `h0_pass` restricted strictly to verified `HeldOutVerifierSpec` root-patch verdicts!
        let base_map: std::collections::BTreeMap<usize, &ExoCursorSiteCapture> = mining
            .baseline_k_div_cursors
            .iter()
            .map(|c| (c.turn_token_offset, c))
            .collect();

        let mut next_temp_aid: i64 = -1;
        let mut alloc_temp_aid = || -> i64 {
            let cur = next_temp_aid;
            next_temp_aid -= 1;
            cur
        };

        let mut base_post_aid_by_kdiv: std::collections::BTreeMap<usize, i64> =
            std::collections::BTreeMap::new();

        for (sib, k_div) in divergent_siblings {
            let role = TrajectoryRole::CounterfactualSibling {
                sibling_idx: u32::try_from(sib.sibling_index).map_err(|_| {
                    GymError::ParquetBundleWrite {
                        path: vault_dir.display().to_string(),
                        detail: format!("sibling index {} exceeds u32", sib.sibling_index),
                    }
                })?,
            };
            let sib_post =
                sib.k_div_post_cursor
                    .as_ref()
                    .ok_or_else(|| GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "sibling#{} missing measured k_div_post_cursor at k_div={k_div} (B2)",
                            sib.sibling_index
                        ),
                    })?;
            if sib_post.turn_token_offset != k_div || sib_post.token_id != sib.turn_tokens[k_div] {
                return Err(GymError::ParquetBundleWrite {
                    path: read_paths.states_safetensors.display().to_string(),
                    detail: format!(
                        "sibling#{} k_div_post_cursor coordinate mismatch: got (offset={}, token={}), expected ({k_div}, {})",
                        sib.sibling_index,
                        sib_post.turn_token_offset,
                        sib_post.token_id,
                        sib.turn_tokens[k_div]
                    ),
                });
            }
            let sib_pre_opt = if k_div > 0 {
                let pre =
                    sib.k_div_pre_cursor
                        .as_ref()
                        .ok_or_else(|| GymError::ParquetBundleWrite {
                            path: read_paths.states_safetensors.display().to_string(),
                            detail: format!(
                            "sibling#{} missing measured k_div_pre_cursor at k_div - 1 = {} (B2)",
                            sib.sibling_index,
                            k_div - 1
                        ),
                        })?;
                if pre.turn_token_offset != k_div - 1 || pre.token_id != sib.turn_tokens[k_div - 1]
                {
                    return Err(GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "sibling#{} k_div_pre_cursor coordinate mismatch at offset {}",
                            sib.sibling_index,
                            k_div - 1
                        ),
                    });
                }
                Some(pre)
            } else {
                None
            };

            let sib_pre_aid_for_distinct_base = alloc_temp_aid();
            let base_post_aid = if let Some(&cached_aid) = base_post_aid_by_kdiv.get(&k_div) {
                cached_aid
            } else {
                let base_post_cap = base_map.get(&k_div).copied().ok_or_else(|| {
                    GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "missing baseline_k_div_cursors entry at k_div={k_div} (refusing to substitute handoff vector, B2)"
                        ),
                    }
                })?;
                if base_post_cap.token_id != mining.baseline_fail_tokens[k_div] {
                    return Err(GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "baseline k_div={k_div} token mismatch ({} != {})",
                            base_post_cap.token_id, mining.baseline_fail_tokens[k_div]
                        ),
                    });
                }
                let is_first_kdiv = base_post_aid_by_kdiv.is_empty();
                let base_chain_parent = if is_first_kdiv {
                    existing_parent
                } else {
                    Some(sib_pre_aid_for_distinct_base)
                };
                if k_div > 0 {
                    let base_pre_cap = base_map.get(&(k_div - 1)).copied().ok_or_else(|| {
                        GymError::ParquetBundleWrite {
                            path: read_paths.states_safetensors.display().to_string(),
                            detail: format!(
                                "missing baseline_k_div_cursors entry at k_div - 1 = {} (B2)",
                                k_div - 1
                            ),
                        }
                    })?;
                    let (b_pre_mlp, b_pre_res) = extract_captured_sites_row_f32(
                        &base_pre_cap.captured_sites,
                        &site_visits,
                        hidden_size,
                        &read_paths.states_safetensors,
                        &format!("baseline_pre_cursor@{}", k_div - 1),
                    )?;
                    let b_pre_aid = alloc_temp_aid();
                    anchors.push(D1IncomingAnchor {
                        requested_anchor_id: Some(b_pre_aid),
                        parent_anchor_id: base_chain_parent,
                        trajectory_role: Some(
                            TrajectoryRole::CounterfactualBaseline.to_wire_string(),
                        ),
                        anchor_kind: Some("k_div_pre_cursor".to_owned()),
                        tok_idx: Some(token_position("tok_idx", k_div - 1)?),
                        channel: Some("content_text".to_owned()),
                        mutated: Some(false),
                        bounced: Some(true),
                        kv_tokens: Some(token_position(
                            "kv_tokens",
                            mining.baseline_fail_tokens.len(),
                        )?),
                        h0_pass: mining.baseline_held_out_h0_pass,
                        emitted_token_id: Some(d1_int32(
                            vault_dir,
                            "emitted_token_id",
                            base_pre_cap.token_id,
                        )?),
                        payload_preview: Some(format!(
                            "baseline pre_cursor k_div={k_div} turn_id={}",
                            mining.target_turn_id.0
                        )),
                        obs_preview: Some("baseline_pre_cursor".to_owned()),
                        ..shared.clone()
                    });
                    batch_mlp_f32.extend_from_slice(&b_pre_mlp);
                    batch_res_f32.extend_from_slice(&b_pre_res);
                }

                let (b_post_mlp, b_post_res) = extract_captured_sites_row_f32(
                    &base_post_cap.captured_sites,
                    &site_visits,
                    hidden_size,
                    &read_paths.states_safetensors,
                    &format!("baseline_k_div@{k_div}"),
                )?;
                let b_post_aid = alloc_temp_aid();
                anchors.push(D1IncomingAnchor {
                    requested_anchor_id: Some(b_post_aid),
                    parent_anchor_id: base_chain_parent,
                    trajectory_role: Some(TrajectoryRole::CounterfactualBaseline.to_wire_string()),
                    anchor_kind: Some("k_div".to_owned()),
                    tok_idx: Some(token_position("tok_idx", k_div)?),
                    channel: Some("content_text".to_owned()),
                    mutated: Some(false),
                    bounced: Some(true),
                    kv_tokens: Some(token_position(
                        "kv_tokens",
                        mining.baseline_fail_tokens.len(),
                    )?),
                    h0_pass: mining.baseline_held_out_h0_pass,
                    emitted_token_id: Some(d1_int32(
                        vault_dir,
                        "emitted_token_id",
                        base_post_cap.token_id,
                    )?),
                    payload_preview: Some(format!(
                        "baseline k_div={k_div} turn_id={}",
                        mining.target_turn_id.0
                    )),
                    obs_preview: Some("baseline_k_div".to_owned()),
                    ..shared.clone()
                });
                batch_mlp_f32.extend_from_slice(&b_post_mlp);
                batch_res_f32.extend_from_slice(&b_post_res);
                base_post_aid_by_kdiv.insert(k_div, b_post_aid);
                b_post_aid
            };

            let sib_phenom = Some(
                phenomenon_tag
                    .unwrap_or(if sib.passed {
                        "mech:k_div_sibling_pass"
                    } else {
                        "mech:k_div_sibling_fail"
                    })
                    .to_owned(),
            );
            let sib_obs = Some(format!(
                "sib#{} local_check={} k_div={k_div}",
                sib.sibling_index, sib.passed
            ));

            if let Some(sib_pre) = sib_pre_opt {
                let (s_pre_mlp, s_pre_res) = extract_captured_sites_row_f32(
                    &sib_pre.captured_sites,
                    &site_visits,
                    hidden_size,
                    &read_paths.states_safetensors,
                    &format!("sibling#{}_pre_cursor", sib.sibling_index),
                )?;
                anchors.push(D1IncomingAnchor {
                    requested_anchor_id: Some(sib_pre_aid_for_distinct_base),
                    parent_anchor_id: Some(base_post_aid),
                    capture_provenance: sib.capture_provenance.clone(),
                    trajectory_role: Some(role.to_wire_string()),
                    anchor_kind: Some("k_div_pre_cursor".to_owned()),
                    tok_idx: Some(token_position("tok_idx", k_div - 1)?),
                    channel: Some(sib.channel.as_str().to_owned()),
                    mutated: Some(sib.passed),
                    bounced: Some(!sib.passed),
                    kv_tokens: Some(token_position("kv_tokens", sib.turn_tokens.len())?),
                    h0_pass: sib.held_out_h0_pass,
                    emitted_token_id: Some(d1_int32(
                        vault_dir,
                        "emitted_token_id",
                        sib_pre.token_id,
                    )?),
                    phenomenon_tag: sib_phenom.clone(),
                    payload_preview: Some(sib.raw_payload.chars().take(120).collect()),
                    obs_preview: sib_obs.clone(),
                    ..shared.clone()
                });
                batch_mlp_f32.extend_from_slice(&s_pre_mlp);
                batch_res_f32.extend_from_slice(&s_pre_res);
            }

            let (s_post_mlp, s_post_res) = extract_captured_sites_row_f32(
                &sib_post.captured_sites,
                &site_visits,
                hidden_size,
                &read_paths.states_safetensors,
                &format!("sibling#{}_k_div", sib.sibling_index),
            )?;
            let s_post_req_aid = sib_pre_opt
                .is_none()
                .then_some(sib_pre_aid_for_distinct_base);
            anchors.push(D1IncomingAnchor {
                requested_anchor_id: s_post_req_aid,
                parent_anchor_id: Some(base_post_aid),
                capture_provenance: sib.capture_provenance.clone(),
                trajectory_role: Some(role.to_wire_string()),
                anchor_kind: Some("k_div".to_owned()),
                tok_idx: Some(token_position("tok_idx", k_div)?),
                channel: Some(sib.channel.as_str().to_owned()),
                mutated: Some(sib.passed),
                bounced: Some(!sib.passed),
                kv_tokens: Some(token_position("kv_tokens", sib.turn_tokens.len())?),
                h0_pass: sib.held_out_h0_pass,
                emitted_token_id: Some(d1_int32(vault_dir, "emitted_token_id", sib_post.token_id)?),
                phenomenon_tag: sib_phenom,
                payload_preview: Some(sib.raw_payload.chars().take(120).collect()),
                obs_preview: sib_obs,
                ..shared.clone()
            });
            batch_mlp_f32.extend_from_slice(&s_post_mlp);
            batch_res_f32.extend_from_slice(&s_post_res);
        }
    } else {
        // Legacy mock fallback (`0` measured `k_div` cursor maps, allowed ONLY when all divergent
        // siblings share a single `k_div` offset rather than duplicating one vector across positions):
        let distinct_k_divs: std::collections::BTreeSet<usize> =
            divergent_siblings.iter().map(|(_, kd)| *kd).collect();
        if distinct_k_divs.len() > 1 {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: format!(
                    "refusing to duplicate unmeasured handoff vector across {} distinct k_div offsets {:?} (provide measured baseline_k_div_cursors & k_div_post_cursor, B2)",
                    distinct_k_divs.len(),
                    distinct_k_divs
                ),
            });
        }
        if existing_states.is_some() && mining.baseline_captured_sites.is_empty() {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "refusing to substitute parent handoff vector for unmeasured k_div cursor in existing vault (B2)"
                    .to_string(),
            });
        }

        let baseline_rows_opt = if !mining.baseline_captured_sites.is_empty() {
            Some(extract_captured_sites_row_f32(
                &mining.baseline_captured_sites,
                &site_visits,
                hidden_size,
                &read_paths.states_safetensors,
                "baseline_captured_sites",
            )?)
        } else if existing_states.is_none()
            && divergent_siblings.iter().any(|(s, _)| s.passed)
            && divergent_siblings.iter().any(|(s, _)| !s.passed)
        {
            None
        } else {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "cannot append counterfactual baseline without measured cursor states (B2)"
                    .to_string(),
            });
        };

        let base_k_div = divergent_siblings[0].1;
        let branch_parent = if let Some((base_mlp, base_res)) = &baseline_rows_opt {
            let requested_anchor_id = Some(-1_i64);
            anchors.push(D1IncomingAnchor {
                requested_anchor_id,
                parent_anchor_id: existing_parent,
                trajectory_role: Some(TrajectoryRole::CounterfactualBaseline.to_wire_string()),
                anchor_kind: Some("k_div".to_owned()),
                tok_idx: Some(token_position("tok_idx", base_k_div)?),
                channel: Some("content_text".to_owned()),
                mutated: Some(false),
                bounced: Some(true),
                kv_tokens: Some(token_position(
                    "kv_tokens",
                    mining.baseline_fail_tokens.len(),
                )?),
                h0_pass: mining.baseline_held_out_h0_pass,
                emitted_token_id: Some(d1_int32(
                    vault_dir,
                    "emitted_token_id",
                    mining.baseline_fail_tokens[base_k_div],
                )?),
                payload_preview: Some(format!(
                    "baseline k_div={base_k_div} turn_id={}",
                    mining.target_turn_id.0
                )),
                obs_preview: Some("baseline_k_div".to_owned()),
                ..shared.clone()
            });
            batch_mlp_f32.extend_from_slice(base_mlp);
            batch_res_f32.extend_from_slice(base_res);
            requested_anchor_id
        } else {
            existing_parent
        };

        for (sib, k_div) in divergent_siblings {
            let (sib_mlp_row, sib_res_row) = extract_captured_sites_row_f32(
                &sib.captured_sites,
                &site_visits,
                hidden_size,
                &read_paths.states_safetensors,
                &format!("sibling#{}", sib.sibling_index),
            )?;
            let role = TrajectoryRole::CounterfactualSibling {
                sibling_idx: u32::try_from(sib.sibling_index).map_err(|_| {
                    GymError::ParquetBundleWrite {
                        path: vault_dir.display().to_string(),
                        detail: format!("sibling index {} exceeds u32", sib.sibling_index),
                    }
                })?,
            };
            anchors.push(D1IncomingAnchor {
                parent_anchor_id: branch_parent,
                capture_provenance: sib.capture_provenance.clone(),
                trajectory_role: Some(role.to_wire_string()),
                anchor_kind: Some("k_div".to_owned()),
                tok_idx: Some(token_position("tok_idx", k_div)?),
                channel: Some(sib.channel.as_str().to_owned()),
                mutated: Some(sib.passed),
                bounced: Some(!sib.passed),
                kv_tokens: Some(token_position("kv_tokens", sib.turn_tokens.len())?),
                h0_pass: sib.held_out_h0_pass,
                emitted_token_id: Some(d1_int32(
                    vault_dir,
                    "emitted_token_id",
                    sib.turn_tokens[k_div],
                )?),
                phenomenon_tag: Some(
                    phenomenon_tag
                        .unwrap_or(if sib.passed {
                            "mech:k_div_sibling_pass"
                        } else {
                            "mech:k_div_sibling_fail"
                        })
                        .to_owned(),
                ),
                payload_preview: Some(sib.raw_payload.chars().take(120).collect()),
                obs_preview: Some(format!(
                    "sib#{} local_check={} k_div={k_div}",
                    sib.sibling_index, sib.passed
                )),
                ..shared.clone()
            });
            batch_mlp_f32.extend_from_slice(&sib_mlp_row);
            batch_res_f32.extend_from_slice(&sib_res_row);
        }
    }

    let incoming_states = D1StatesTensors::from_f32_slices(
        site_visits,
        anchors.len(),
        hidden_size,
        &batch_mlp_f32,
        &batch_res_f32,
        None,
    )
    .map_err(|e| GymError::ParquetBundleWrite {
        path: read_paths.states_safetensors.display().to_string(),
        detail: e.to_string(),
    })?;

    let req = D1AppendBundleRequest {
        anchors,
        states: Some(incoming_states),
        upsert_existing_ids: false,
        ..D1AppendBundleRequest::default()
    };
    append_or_upsert_d1_bundle(vault_dir, &req).map_err(|e| GymError::ParquetBundleWrite {
        path: read_paths.anchors_parquet.display().to_string(),
        detail: e.to_string(),
    })
}
