use super::*;

/// The sequential fallback implements the deflated arm only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiblingDiscovery {
    Require(InklingDiscoveryArm),
    AllowDeflatedFallback,
}

pub struct SiblingMiningRequest<'a> {
    pub state_at_t_minus_1: &'a ExoEpisodeState,
    pub turn_id: TurnId,
    pub pre_turn_jj_op_id: &'a str,
    pub pre_turn_snapshot_id: &'a SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub baseline_fail_tokens: &'a [u32],
    pub baseline_turn_spans: Vec<ReplaySuffixSpan>,
    pub k_siblings: usize,
    pub base_seed: u64,
    pub discovery: SiblingDiscovery,
    pub whitening: &'a Visit41WhiteningSpec,
    pub tokenizer_harness: Option<&'a TokenizerHarness>,
    pub deflation_vault_dir: Option<&'a Path>,
}

/// Restore the same sandbox and token prefix for each sibling, then grade its first divergent turn.
pub async fn mine_visit41_siblings_at_turn<P, W, F>(
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    request: SiblingMiningRequest<'_>,
    mut evaluate_sibling: F,
) -> Result<SiblingMiningReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: AsyncFnMut(
        &mut JjSandbox<P>,
        usize,
        ExoChannel,
        Option<ExoToolCall>,
        String,
        Option<ExoToolOutcome>,
    ) -> Result<bool, GymError>,
{
    let SiblingMiningRequest {
        state_at_t_minus_1, turn_id, pre_turn_jj_op_id, pre_turn_snapshot_id,
        prefix_unchanged_tokens, baseline_fail_tokens, baseline_turn_spans,
        k_siblings, base_seed, discovery, whitening, tokenizer_harness, deflation_vault_dir,
    } = request;
    let discovery_arm = match discovery {
        SiblingDiscovery::Require(arm) => arm,
        SiblingDiscovery::AllowDeflatedFallback => InklingDiscoveryArm::Deflated,
    };
    if k_siblings == 0 {
        return Ok(SiblingMiningReceipt {
            baseline_capture_provenance: None,
            target_turn_id: turn_id,
            restored_pre_turn_jj_op_id: pre_turn_jj_op_id.to_string(),
            restored_pre_turn_snapshot_id: pre_turn_snapshot_id.clone(),
            prefix_unchanged_tokens,
            baseline_fail_tokens: baseline_fail_tokens.to_vec(),
            discovery_arm: Some(discovery_arm),
            deflation_unavailable_fallback: false,
            baseline_held_out_h0_pass: None,
            siblings: Vec::new(),
            best_k_div: None,
            best_unforced_locus: None,
            basis_rank: 0,
            stem_token_counts: Vec::new(),
            max_pairwise_whitened_abs_cos: None,
            basis_safetensors_path: None,
            basis_spec_sha16: None,
            baseline_k_div_cursors: Vec::new(),
            baseline_captured_sites: std::collections::BTreeMap::new(),
        });
    }

    let coordinate = RecordedVcsCoordinate::from_raw(pre_turn_jj_op_id);
    let pre_turn_jj_op_id = coordinate.rewind_target(turn_id)?.as_str();
    let tip_digest = sandbox.tracked_tree_digest().await?;
    let t_usize = usize::try_from(turn_id.0).unwrap_or(0);
    let base_spec = state_at_t_minus_1.open_turn_spec(t_usize).map_err(|e| {
        portia_exo::HarnessInternalError::SchemaLowering {
            detail: e.to_string(),
        }
    })?;

    let v41_site = visit41_site_coord();
    let provenance = worker.provenance();
    let source = portia_core::exo::lab_bridge::CaptureCartridgeSource::from_worker(
        provenance.cartridge_path.map(PathBuf::from), provenance.cartridge_sha256, provenance.cartridge_mounted,
    ).map_err(portia_exo::HarnessInternalError::CoreProtocol)?;
    let bank_policy = worker.bank_resolution_policy();
    let mut siblings = Vec::with_capacity(k_siblings);
    let mut best_k_div: Option<usize> = None;
    let mut best_unforced_locus: Option<FirstUnforcedLocus> = None;

    let prefix = &state_at_t_minus_1.context_tree;
    let snapshot_sha =
        (!portia_exo::scheduler::engine::tree_has_any_deflated_turn(prefix)).then(|| {
            portia_exo::compute_resolved_token_tape_prefix_sha256(
                prefix,
                &bank_policy,
                prefix_unchanged_tokens,
            )
        });
    let restore_prefix = |worker: &mut W| -> Result<(), GymError> {
        if let Some(sha) = &snapshot_sha {
            if worker
                .replay_from_snapshot_with_sha(
                    pre_turn_snapshot_id.clone(),
                    prefix_unchanged_tokens,
                    Some(sha.clone()),
                    Vec::new(),
                    None,
                )
                .is_ok()
            {
                return Ok(());
            }
        }
        crate::flight_cmd::prefill_context_tree_spans(worker, prefix)?;
        Ok(())
    };
    restore_prefix(worker)?;

    let mut base_turn = base_spec.clone();
    base_turn.sampling.seed = Some(base_seed);
    let baseline_provenance = portia_core::exo::lab_bridge::D1CaptureProvenance::new(
        base_turn.effort, base_turn.sampling.clone(),
        source.clone(),
    ).map_err(portia_exo::HarnessInternalError::CoreProtocol)?;
    // B2: When targeting an existing `D1` vault (such as a `48`-visit flight bundle), capture ALL
    // `site_visits` present in `states.safetensors` so appending divergent siblings never aborts on missing visits!
    if let Some(vault_dir) = deflation_vault_dir {
        let vault_paths = resolve_d1_bundle_read_paths(vault_dir);
        if vault_paths.states_safetensors.is_file()
            && std::fs::metadata(&vault_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
        {
            let existing_st =
                portia_compiler::inkling::D1StatesTensors::read_from_safetensors_path(
                    &vault_paths.states_safetensors,
                )
                .map_err(|e| GymError::ParquetBundleWrite {
                    path: vault_paths.states_safetensors.display().to_string(),
                    detail: e.to_string(),
                })?;
            for &vs_i16 in &existing_st.site_visits {
                if let Ok(vs_u) = usize::try_from(vs_i16) {
                    if let Some(coord) =
                        portia_core::coords::RecurrentLoopTopology::INKLING_2_MINI_3PASS
                            .step_to_site(VisitStepIndex::new(vs_u))
                    {
                        if !base_turn.capture_sites.contains(&coord) {
                            base_turn.capture_sites.push(coord);
                        }
                    }
                }
            }
        }
    }
    if !base_turn.capture_sites.contains(&v41_site) {
        base_turn.capture_sites.push(v41_site);
    }
    base_turn.capture_residual = true;

    let whitener_spec = match base_turn.visit41_deflator.take() {
        Some(mut ws) => {
            if let Some(vault_dir) = deflation_vault_dir {
                if !ws.prior_whitened_vectors.is_empty() {
                    ws = build_deflation_wire_spec_safetensors(
                        vault_dir,
                        &ws.prior_whitened_vectors,
                    )?;
                }
            }
            Some(ws)
        }
        None => None,
    };

    let temp_basis_dir = if deflation_vault_dir.is_none() {
        Some(tempfile::tempdir()?)
    } else {
        None
    };
    let requested_basis_out: Option<PathBuf> = if let Some(vault_dir) = deflation_vault_dir {
        let specs_dir = vault_dir.join("deflation_specs");
        std::fs::create_dir_all(&specs_dir)?;
        Some(specs_dir.join(format!(
            ".mined_siblings_t{}_seed{:016x}.{}.safetensors",
            turn_id.0,
            base_seed,
            std::process::id()
        )))
    } else {
        temp_basis_dir
            .as_ref()
            .map(|td| td.path().join("mined_siblings_basis.safetensors"))
    };

    let eff_gamma = if discovery_arm == InklingDiscoveryArm::Random {
        0.0
    } else {
        DEFAULT_DEFLATED_SIBLING_GAMMA
    };
    let one_rtt_outcome = if k_siblings <= MAX_DEFLATED_SIBLINGS {
        let deflated_req = ExoDeflatedSiblingsRequest {
            base_turn: base_turn.clone(),
            k_siblings,
            stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
            gamma: eff_gamma,
            arm: discovery_arm,
            whitener_spec,
            basis_safetensors_out: requested_basis_out.clone(),
            emit_basis_blob: false,
            seed_base: Some(base_seed),
            target_kv_slots: Vec::new(),
            baseline_turn_spans,
        };
        match worker.generate_deflated_siblings(deflated_req) {
            Ok(reply) => Some(reply),
            Err(err)
                if discovery == SiblingDiscovery::AllowDeflatedFallback
                    && err
                        .downcast_ref::<WorkerFatalError>()
                        .is_some_and(|wfe| matches!(wfe, WorkerFatalError::UnknownOp { .. })) =>
            {
                None
            }
            Err(other_err) => {
                if let Some(ref tmp_out) = requested_basis_out {
                    let _ = std::fs::remove_file(tmp_out);
                }
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(other_err.into());
            }
        }
    } else if matches!(discovery, SiblingDiscovery::Require(_)) {
        if let Some(ref tmp_out) = requested_basis_out {
            let _ = std::fs::remove_file(tmp_out);
        }
        let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
        return Err(portia_runtime::RuntimeError::from(
            portia_core::CoreProtocolError::BoundaryViolation(format!(
                "k_siblings ({k_siblings}) exceeds MAX_DEFLATED_SIBLINGS ({MAX_DEFLATED_SIBLINGS})"
            )),
        )
        .into());
    } else {
        None
    };

    if let Some(reply) = one_rtt_outcome {
        let mut persisted_basis_path: Option<PathBuf> = None;
        let mut persisted_spec_sha16: Option<String> = None;

        let disk_basis_candidate = reply
            .basis_safetensors_path
            .as_ref()
            .or(requested_basis_out.as_ref())
            .filter(|p| p.is_file());

        if let Some(st_path) = disk_basis_candidate {
            let loaded_basis = match read_deflation_basis_safetensors(st_path) {
                Ok(rows) => rows,
                Err(read_err) => {
                    if let Some(ref tmp_out) = requested_basis_out {
                        let _ = std::fs::remove_file(tmp_out);
                    }
                    let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                    return Err(read_err);
                }
            };
            if reply.basis_rank > 0 && loaded_basis.len() != reply.basis_rank {
                if let Some(ref tmp_out) = requested_basis_out {
                    let _ = std::fs::remove_file(tmp_out);
                }
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(portia_exo::HarnessInternalError::SafetensorsSidecar {
                    path: st_path.display().to_string(),
                    detail: format!(
                        "loaded Visit-41 basis row count ({}) != reply.basis_rank ({})",
                        loaded_basis.len(),
                        reply.basis_rank
                    ),
                }
                .into());
            }
            if let Some(vault_dir) = deflation_vault_dir {
                if !loaded_basis.is_empty() {
                    let (sha16, canon_path) =
                        persist_deflation_basis_safetensors(vault_dir, &loaded_basis)?;
                    persisted_spec_sha16 = Some(sha16);
                    persisted_basis_path = Some(canon_path);
                }
            }
        }
        if let Some(ref tmp_out) = requested_basis_out {
            if persisted_basis_path.as_ref() != Some(tmp_out) {
                let _ = std::fs::remove_file(tmp_out);
            }
        }

        for (sib_idx, span_out) in reply.siblings.into_iter().enumerate() {
            let sib_seed = base_seed.wrapping_add(sib_idx as u64);
            let rollout = grade_completed_sibling_turn(
                sandbox,
                &tip_digest.jj_op_id,
                pre_turn_jj_op_id,
                turn_id,
                sib_idx,
                sib_seed,
                &source,
                &bank_policy,
                &base_turn,
                span_out,
                baseline_fail_tokens,
                tokenizer_harness,
                &mut best_k_div,
                &mut best_unforced_locus,
                &mut evaluate_sibling,
            )
            .await?;
            siblings.push(rollout);
        }

        let baseline_captured_sites = siblings
            .iter()
            .find(|sib| {
                !sib.passed
                    && sib.turn_tokens == baseline_fail_tokens
                    && !sib.captured_sites.is_empty()
            })
            .or_else(|| {
                siblings.iter().find(|sib| {
                    sib.turn_tokens == baseline_fail_tokens && !sib.captured_sites.is_empty()
                })
            })
            .map(|sib| sib.captured_sites.clone())
            .unwrap_or_default();

        sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;
        return Ok(SiblingMiningReceipt {
            target_turn_id: turn_id,
            restored_pre_turn_jj_op_id: pre_turn_jj_op_id.to_string(),
            restored_pre_turn_snapshot_id: pre_turn_snapshot_id.clone(),
            prefix_unchanged_tokens,
            baseline_fail_tokens: baseline_fail_tokens.to_vec(),
            discovery_arm: Some(reply.discovery_arm),
            deflation_unavailable_fallback: false,
            baseline_held_out_h0_pass: None,
            siblings,
            best_k_div,
            best_unforced_locus,
            basis_rank: reply.basis_rank,
            stem_token_counts: reply.stem_token_counts,
            max_pairwise_whitened_abs_cos: Some(reply.max_pairwise_whitened_abs_cos),
            basis_safetensors_path: persisted_basis_path.or(reply.basis_safetensors_path),
            basis_spec_sha16: persisted_spec_sha16,
            baseline_k_div_cursors: reply.baseline_k_div_cursors,
            baseline_capture_provenance: Some(baseline_provenance),
            baseline_captured_sites,
        });
    }

    if let Some(ref tmp_out) = requested_basis_out {
        let _ = std::fs::remove_file(tmp_out);
    }

    // Legacy unit-test mock fallback (`WorkerFatalError::UnknownOp` only): sequential `generate_span`
    // turns reading `st.residual` (`resid_post`) strictly.
    let capture_req = CaptureRequest {
        layers: Vec::new(),
        sites: base_turn.capture_sites.clone(),
        values: CaptureValues::PreMlpAndResidual,
    };
    let mut qr_basis: Vec<Vec<f32>> = Vec::new();

    for sib_idx in 0..k_siblings {
        if sib_idx > 0 {
            if let Err(prefill_err) = restore_prefix(worker) {
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(prefill_err);
            }
        }

        let mut spec = base_spec.clone();
        let sib_seed = base_seed
            .wrapping_add((u64::from(turn_id.0) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(sib_idx as u64);
        spec.sampling.seed = Some(sib_seed);
        spec.capture_sites.clone_from(&base_turn.capture_sites);
        spec.capture_residual = true;
        for branch in &mut spec.branches {
            if let Some(ref mut gear) = branch.plan_gear_shift {
                gear.arm_visit41_deflator = !qr_basis.is_empty();
            }
        }
        spec.visit41_deflator = if qr_basis.is_empty() {
            None
        } else if let Some(vault_dir) = deflation_vault_dir {
            Some(build_deflation_wire_spec_safetensors(vault_dir, &qr_basis)?)
        } else {
            Some(Visit41DeflationWireSpec {
                gamma: 1.0,
                prior_whitened_vectors: qr_basis.clone(),
                rut_cosine_threshold: Some(0.98),
                ..Visit41DeflationWireSpec::default()
            })
        };

        let span_out = worker.generate_span(spec.clone(), &capture_req)?;
        let raw_dir: Vec<f32> = match span_out.captured_sites.get(&v41_site) {
            None => {
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(GymError::MissingVisit41Capture {
                    turn_id,
                    sibling_index: sib_idx,
                    site: v41_site,
                    detail: "worker returned no captured_sites entry for requested site 17@2"
                        .to_string(),
                });
            }
            Some(st) => {
                let Some(src) = st.residual.as_deref() else {
                    let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                    return Err(GymError::MissingVisit41Capture {
                        turn_id,
                        sibling_index: sib_idx,
                        site: v41_site,
                        detail: "worker returned no Visit-41 residual (`resid_post`) for site 17@2"
                            .to_string(),
                    });
                };
                if src.is_empty() || src.iter().any(|x| !x.is_finite()) {
                    let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                    return Err(GymError::MissingVisit41Capture {
                        turn_id,
                        sibling_index: sib_idx,
                        site: v41_site,
                        detail: format!(
                            "captured Visit-41 resid_post vector is empty or non-finite (len={})",
                            src.len()
                        ),
                    });
                }
                src.iter().map(|&x| x as f32).collect()
            }
        };

        let _ = append_orthonormal_visit41_direction_whitened(&mut qr_basis, &raw_dir, whitening);

        let rollout = grade_completed_sibling_turn(
            sandbox,
            &tip_digest.jj_op_id,
            pre_turn_jj_op_id,
            turn_id,
            sib_idx,
            sib_seed,
            &source,
            &bank_policy,
            &spec,
            span_out,
            baseline_fail_tokens,
            tokenizer_harness,
            &mut best_k_div,
            &mut best_unforced_locus,
            &mut evaluate_sibling,
        )
        .await?;
        siblings.push(rollout);
    }

    let (basis_spec_sha16, basis_safetensors_path) = match deflation_vault_dir {
        Some(vault_dir) if !qr_basis.is_empty() => {
            let (sha16, path) = persist_deflation_basis_safetensors(vault_dir, &qr_basis)?;
            (Some(sha16), Some(path))
        }
        Some(_) | None => (None, None),
    };

    let baseline_capture = siblings
        .iter()
        .find(|sib| {
            !sib.passed && sib.turn_tokens == baseline_fail_tokens && !sib.captured_sites.is_empty()
        })
        .or_else(|| {
            siblings.iter().find(|sib| {
                sib.turn_tokens == baseline_fail_tokens && !sib.captured_sites.is_empty()
            })
        });
    let baseline_captured_sites = baseline_capture.map(|sib| sib.captured_sites.clone()).unwrap_or_default();
    let baseline_capture_provenance = baseline_capture.and_then(|sib| sib.capture_provenance.clone());

    sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;

    Ok(SiblingMiningReceipt {
        target_turn_id: turn_id,
        restored_pre_turn_jj_op_id: pre_turn_jj_op_id.to_string(),
        restored_pre_turn_snapshot_id: pre_turn_snapshot_id.clone(),
        prefix_unchanged_tokens,
        baseline_fail_tokens: baseline_fail_tokens.to_vec(),
        discovery_arm: None,
        deflation_unavailable_fallback: true,
        baseline_held_out_h0_pass: None,
        siblings,
        best_k_div,
        best_unforced_locus,
        basis_rank: qr_basis.len(),
        stem_token_counts: Vec::new(),
        max_pairwise_whitened_abs_cos: None,
        basis_safetensors_path,
        basis_spec_sha16,
        baseline_k_div_cursors: Vec::new(),
        baseline_capture_provenance,
        baseline_captured_sites,
    })
}
