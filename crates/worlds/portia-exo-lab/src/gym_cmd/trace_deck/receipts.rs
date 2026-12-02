use super::*;

/// Single `Visit-41` QR-deflated sibling rollout sampled from `t - 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinedSiblingRollout {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_provenance: Option<portia_core::exo::lab_bridge::D1CaptureProvenance>,
    pub sibling_index: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_arm: Option<InklingDiscoveryArm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane_basis_sha16: Option<String>,
    pub channel: ExoChannel,
    pub raw_payload: String,
    pub turn_tokens: Vec<u32>,
    /// Local workspace check / `VerifiedDiff` posture outcome (`NOT` a held-out verifier verdict; see [`Self::held_out_h0_pass`]).
    pub passed: bool,
    /// Independent `HeldOutVerifierSpec` verdict on this branch's exported root patch (`None` when only local check ran, `B3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_h0_pass: Option<bool>,
    pub k_div_vs_baseline_fail: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_unforced_locus: Option<FirstUnforcedLocus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div_pre_cursor: Option<ExoCursorSiteCapture>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div_post_cursor: Option<ExoCursorSiteCapture>,
    #[serde(
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty",
        with = "portia_core::coords::keyed_by_site"
    )]
    pub captured_sites: portia_core::coords::SiteMap<portia_core::CapturedLayerState>,
}

/// Paired `Pass ⊥ Fail` `t - 1` counterfactual sibling bundle produced by `--mine-siblings`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingMiningReceipt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_capture_provenance: Option<portia_core::exo::lab_bridge::D1CaptureProvenance>,
    pub target_turn_id: TurnId,
    pub restored_pre_turn_jj_op_id: String,
    pub restored_pre_turn_snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub baseline_fail_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_arm: Option<InklingDiscoveryArm>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub deflation_unavailable_fallback: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_held_out_h0_pass: Option<bool>,
    pub siblings: Vec<MinedSiblingRollout>,
    /// Earliest `k_div = first_diff(Pass, Fail)` across passing siblings (`None` if 0 passed).
    pub best_k_div: Option<usize>,
    /// Earliest `FirstUnforcedLocus` across passing siblings (`None` if 0 passed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_unforced_locus: Option<FirstUnforcedLocus>,
    pub basis_rank: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stem_token_counts: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pairwise_whitened_abs_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_spec_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline_k_div_cursors: Vec<ExoCursorSiteCapture>,
    #[serde(
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty",
        with = "portia_core::coords::keyed_by_site"
    )]
    pub baseline_captured_sites: portia_core::coords::SiteMap<portia_core::CapturedLayerState>,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn grade_completed_sibling_turn<P, F>(
    sandbox: &mut JjSandbox<P>,
    tip_jj_op_id: &str,
    pre_turn_jj_op_id: &str,
    turn_id: TurnId,
    sib_idx: usize,
    sib_seed: u64,
    source: &portia_core::exo::lab_bridge::CaptureCartridgeSource,
    bank_policy: &portia_core::relay::BankResolutionPolicy,
    spec: &ExoIsaTurnRequestSpec,
    span_out: ExoIsaTurnOutput,
    baseline_fail_tokens: &[u32],
    tokenizer_harness: Option<&TokenizerHarness>,
    best_k_div: &mut Option<usize>,
    best_unforced_locus: &mut Option<FirstUnforcedLocus>,
    evaluate_sibling: &mut F,
) -> Result<MinedSiblingRollout, GymError>
where
    P: GuestExecPort,
    F: AsyncFnMut(
        &mut JjSandbox<P>,
        usize,
        ExoChannel,
        Option<ExoToolCall>,
        String,
        Option<ExoToolOutcome>,
    ) -> Result<bool, GymError>,
{
    sandbox.rewind_to_op(pre_turn_jj_op_id).await?;

    let eff_seed = span_out
        .effective_seed
        .or_else(|| {
            span_out
                .deflated_intervention
                .as_ref()
                .map(|iv| iv.effective_seed)
        })
        .unwrap_or(sib_seed);
    let discovery_arm = span_out
        .discovery_arm
        .or_else(|| span_out.deflated_intervention.as_ref().map(|iv| iv.arm));
    let lane_basis_sha16 = span_out
        .deflated_intervention
        .as_ref()
        .filter(|iv| !iv.lane_basis_vectors.is_empty())
        .map(|iv| iv.lane_basis_sha256.chars().take(16).collect());
    let k_div_pre_cursor = span_out.k_div_pre_cursor.clone();
    let k_div_post_cursor = span_out.k_div_post_cursor.clone();
    let captured_sites = span_out.captured_sites.clone();
    let completed = match InklingExoIsaProtocol::finalize_span_output(bank_policy, spec, span_out) {
        Ok(c) => c,
        Err(core_err) => {
            let _ = sandbox.rewind_to_op(tip_jj_op_id).await;
            return Err(portia_exo::HarnessInternalError::CoreProtocol(core_err).into());
        }
    };

    let turn_tokens: Vec<u32> = completed
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();

    let (parsed_call_opt, tool_outcome_opt) =
        match parse_channel_payload(spec.wire_profile, completed.mode, &completed.action.raw_payload) {
            Ok(call) if !completed.action.payload_truncated => match execute_exo_tool_call(sandbox, turn_id, &call).await {
                Ok(Ok(ok_out)) => (Some(call), Some(ok_out)),
                Ok(Err(model_err)) => (
                    Some(call),
                    Some(ExoToolOutcome::ModelError {
                        channel: completed.mode,
                        error: model_err,
                    }),
                ),
                Err(harness_err) => {
                    let _ = sandbox.rewind_to_op(tip_jj_op_id).await;
                    return Err(GymError::ExoHarness(harness_err));
                }
            },
            Ok(_) | Err(_) => (None, None),
        };

    let passed = match evaluate_sibling(
        sandbox,
        sib_idx,
        completed.mode,
        parsed_call_opt,
        completed.action.raw_payload.clone(),
        tool_outcome_opt,
    )
    .await
    {
        Ok(p) => p,
        Err(eval_err) => {
            let _ = sandbox.rewind_to_op(tip_jj_op_id).await;
            return Err(eval_err);
        }
    };

    let (k_div_vs_baseline_fail, first_unforced_locus) = if passed {
        let kd = compute_k_div_first_diff(&turn_tokens, baseline_fail_tokens);
        if let Some(k_val) = kd {
            *best_k_div = Some(best_k_div.map_or(k_val, |prev| prev.min(k_val)));
        }
        let locus = detect_turn_first_unforced_locus(
            &turn_tokens,
            baseline_fail_tokens,
            &spec.branches,
            tokenizer_harness,
        );
        if let Some(ref loc) = locus {
            let replace_best = best_unforced_locus
                .as_ref()
                .is_none_or(|prev| loc.locus_index < prev.locus_index);
            if replace_best {
                *best_unforced_locus = Some(loc.clone());
            }
        }
        (kd, locus)
    } else {
        (None, None)
    };

    Ok(MinedSiblingRollout {
        capture_provenance: Some(portia_core::exo::lab_bridge::D1CaptureProvenance::new(
            spec.effort,
            portia_core::ExoSamplingParams { seed: Some(eff_seed), ..spec.sampling.clone() },
            source.clone(),
        ).map_err(portia_exo::HarnessInternalError::CoreProtocol)?),
        sibling_index: sib_idx,
        seed: eff_seed,
        discovery_arm,
        lane_basis_sha16,
        channel: completed.mode,
        raw_payload: completed.action.raw_payload,
        turn_tokens,
        passed,
        held_out_h0_pass: None,
        k_div_vs_baseline_fail,
        first_unforced_locus,
        k_div_pre_cursor,
        k_div_post_cursor,
        captured_sites,
    })
}

/// Rewind `sandbox` to `pre_turn_jj_op_id` AND roll `worker` KV cache back to
/// `(pre_turn_snapshot_id, prefix_unchanged_tokens)` (`ΔPrefix == 0`) before every sibling in
/// `0..k_siblings`, using default `Visit-41` carrier-spike whitening (`Spec 02 §3.2`, `§5.1`).
#[allow(clippy::too_many_arguments)]
pub async fn mine_visit41_siblings_at_turn<P, W, F>(
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    state_at_t_minus_1: &ExoEpisodeState,
    turn_id: TurnId,
    pre_turn_jj_op_id: &str,
    pre_turn_snapshot_id: &SnapshotId,
    prefix_unchanged_tokens: usize,
    baseline_fail_tokens: &[u32],
    k_siblings: usize,
    base_seed: u64,
    mut evaluate_sibling: F,
) -> Result<SiblingMiningReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: AsyncFnMut(
        &mut JjSandbox<P>,
        usize,
        ExoChannel,
        String,
        Option<ExoToolOutcome>,
    ) -> Result<bool, GymError>,
{
    mine_visit41_siblings_at_turn_with_options(
        sandbox,
        worker,
        state_at_t_minus_1,
        turn_id,
        pre_turn_jj_op_id,
        pre_turn_snapshot_id,
        prefix_unchanged_tokens,
        baseline_fail_tokens,
        k_siblings,
        base_seed,
        &Visit41WhiteningSpec::default(),
        None,
        async |sb, sib_idx, ch, _call_opt, raw_payload, outcome_opt| {
            evaluate_sibling(sb, sib_idx, ch, raw_payload, outcome_opt).await
        },
    )
    .await
}
