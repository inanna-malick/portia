use super::*;
use portia_core::coords::{GitCommitSha, JjOpId};

/// An observed VCS coordinate. Valid IDs retain the historical string wire format.
/// Missing observations serialize as null, malformed observations retain the input text.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum RecordedVcsCoordinate<T> {
    Valid(T),
    Invalid {
        invalid_raw: String,
    },
    #[default]
    Missing,
}

pub trait RecordedVcsId: AsRef<str> + FromStr {
    const LEGACY_PLACEHOLDER: &'static str;
}

impl RecordedVcsId for JjOpId {
    const LEGACY_PLACEHOLDER: &'static str = "0";
}

impl RecordedVcsId for GitCommitSha {
    const LEGACY_PLACEHOLDER: &'static str = "0000000";
}

impl<T: RecordedVcsId> RecordedVcsCoordinate<T> {
    pub(crate) fn from_raw(raw: &str) -> Self {
        if raw.is_empty() {
            return Self::Missing;
        }
        if raw.trim() != T::LEGACY_PLACEHOLDER {
            if let Ok(id) = raw.parse() {
                return Self::Valid(id);
            }
        }
        Self::Invalid {
            invalid_raw: raw.to_owned(),
        }
    }

    /// v1 checkpoint writers substituted a hex placeholder when the turn's raw
    /// coordinate failed parsing. Recover that observation when the trace survives.
    pub(crate) fn recover_from_trace(&mut self, raw: &str) {
        let replaced = matches!(self, Self::Invalid { invalid_raw } if invalid_raw.trim() == T::LEGACY_PLACEHOLDER);
        if !raw.is_empty() && (replaced || matches!(self, Self::Missing)) {
            *self = Self::from_raw(raw);
        }
    }

    pub(crate) fn preview(&self, width: usize) -> String {
        match self {
            Self::Valid(id) => id.as_ref().chars().take(width).collect(),
            Self::Invalid { .. } => "[invalid]".to_owned(),
            Self::Missing => "[missing]".to_owned(),
        }
    }
}

impl<'de, T: RecordedVcsId> Deserialize<'de> for RecordedVcsCoordinate<T> {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Observed(String),
            Invalid { invalid_raw: String },
        }
        Ok(match Option::<Wire>::deserialize(de)? {
            Some(Wire::Observed(raw)) => Self::from_raw(&raw),
            Some(Wire::Invalid { invalid_raw }) => Self::Invalid { invalid_raw },
            None => Self::Missing,
        })
    }
}

impl RecordedVcsCoordinate<JjOpId> {
    pub(crate) fn rewind_target(&self, turn: TurnId) -> Result<&JjOpId, GymError> {
        match self {
            Self::Valid(id) => Ok(id),
            Self::Missing => Err(GymError::UnusableRewindCoordinate { turn, raw: None }),
            Self::Invalid { invalid_raw } => Err(GymError::UnusableRewindCoordinate {
                turn,
                raw: Some(invalid_raw.clone()),
            }),
        }
    }
}

/// Milestone node along an episode's `jj` commit / op-log DAG (`Spec 02 §3.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JjMilestoneNode {
    pub milestone_index: usize,
    pub global_step: u32,
    pub actor_id: ActorId,
    pub turn_id: TurnId,
    #[serde(default)]
    pub jj_op_id: RecordedVcsCoordinate<JjOpId>,
    #[serde(default)]
    pub jj_commit_id: RecordedVcsCoordinate<GitCommitSha>,
}

/// Result of `O(log_2 M)` `jj` milestone bisection (`Spec 02 §3.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JjBisectOutcome {
    /// Last milestone index where `predicate_holds == true` (`None` if milestone `0` already failed).
    pub last_passing_index: Option<usize>,
    /// First milestone index where `predicate_holds == false` (`None` if all milestones passed).
    pub first_failing_milestone: Option<JjMilestoneNode>,
    /// Total predicate probe executions (`<= ceil(log_2(M)) + 1`).
    pub probes_executed: usize,
}

/// Extract deduplicated `jj` commit milestones in causal execution order from `turn_records`.
#[must_use]
pub fn extract_jj_milestones_from_turns(
    turn_records: &[ActorTurnStreamRecord],
) -> Vec<JjMilestoneNode> {
    let mut milestones: Vec<JjMilestoneNode> = Vec::new();
    for rec in turn_records {
        let commit = RecordedVcsCoordinate::from_raw(&rec.jj_commit_id);
        let same_commit = matches!(commit, RecordedVcsCoordinate::Valid(_))
            && milestones
                .last()
                .is_some_and(|prev| prev.jj_commit_id == commit);
        if !same_commit {
            milestones.push(JjMilestoneNode {
                milestone_index: milestones.len(),
                global_step: rec.global_step,
                actor_id: rec.actor_id.clone(),
                turn_id: rec.turn_id,
                jj_op_id: RecordedVcsCoordinate::from_raw(&rec.jj_op_id),
                jj_commit_id: commit,
            });
        }
    }
    milestones
}

/// Bisect `milestones` in `O(log_2 M)` `jj op restore` hops to isolate the exact first milestone
/// where `holds_at_milestone` flips from `true` to `false`, restoring the original tip `jj_op_id`
/// on exit (`Spec 02 §3.1`).
pub async fn bisect_jj_milestones<P, F>(
    sandbox: &mut JjSandbox<P>,
    milestones: &[JjMilestoneNode],
    mut holds_at_milestone: F,
) -> Result<JjBisectOutcome, GymError>
where
    P: GuestExecPort,
    F: AsyncFnMut(&mut JjSandbox<P>, &JjMilestoneNode) -> Result<bool, GymError>,
{
    if milestones.is_empty() {
        return Ok(JjBisectOutcome {
            last_passing_index: None,
            first_failing_milestone: None,
            probes_executed: 0,
        });
    }

    let tip_digest = sandbox.tracked_tree_digest().await?;
    let mut probes = 0usize;
    let mut eval_idx = async |idx: usize, sb: &mut JjSandbox<P>| -> Result<bool, GymError> {
        let node = &milestones[idx];
        let target = node.jj_op_id.rewind_target(node.turn_id)?;
        sb.rewind_to_op(target.as_str()).await?;
        probes += 1;
        holds_at_milestone(sb, node).await
    };

    let result: Result<Option<usize>, GymError> = async {
        let last_idx = milestones.len() - 1;
        if eval_idx(last_idx, sandbox).await? {
            return Ok(None);
        }
        let mut lo = 0usize;
        let mut hi = last_idx;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if eval_idx(mid, sandbox).await? {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(Some(lo))
    }
    .await;
    // A bad historical ID or a failing predicate must not strand the caller on a probe.
    if probes > 0 {
        sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;
    }
    let first_failing = result?;
    Ok(JjBisectOutcome {
        last_passing_index: first_failing.unwrap_or(milestones.len()).checked_sub(1),
        first_failing_milestone: first_failing.map(|idx| milestones[idx].clone()),
        probes_executed: probes,
    })
}

/// Compute exact first divergence cursor `k_div = first_diff(tokens_pass, tokens_fail)` (`Spec 02 §5.1`).
/// Returns `None` iff both token sequences are identical.
#[must_use]
pub fn compute_k_div_first_diff(tokens_pass: &[u32], tokens_fail: &[u32]) -> Option<usize> {
    let common_prefix = tokens_pass
        .iter()
        .zip(tokens_fail.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if common_prefix == tokens_pass.len() && common_prefix == tokens_fail.len() {
        None
    } else {
        Some(common_prefix)
    }
}

/// Background centering, diagonal precision whitening, `OutlierMaskPolicy` /
/// `INKLING_2_MINI_HIDDEN_SIZE` (`2_304`) empirical outlier zeroing, and carrier-spike clipping
/// configuration applied before `Visit-41` Modified Gram-Schmidt (`Spec 02 §3.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Visit41WhiteningSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu_bg: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision_scale: Option<Vec<f32>>,
    pub zero_empirical_outliers: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlier_policy: Option<OutlierMaskPolicy>,
    pub carrier_spike_rms_clip: Option<f64>,
}

impl Default for Visit41WhiteningSpec {
    fn default() -> Self {
        Self {
            mu_bg: None,
            precision_scale: None,
            zero_empirical_outliers: true,
            outlier_policy: None,
            carrier_spike_rms_clip: Some(6.0),
        }
    }
}

impl Visit41WhiteningSpec {
    #[must_use]
    pub fn with_background_whitening(mu_bg: Vec<f32>, precision_scale: Vec<f32>) -> Self {
        Self {
            mu_bg: Some(mu_bg),
            precision_scale: Some(precision_scale),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_outlier_policy(mut self, policy: OutlierMaskPolicy) -> Self {
        self.outlier_policy = Some(policy);
        self
    }
}

/// Center, precision-whiten, zero `EMPIRICAL_OUTLIER_COORDS` (`dim == INKLING_2_MINI_HIDDEN_SIZE`),
/// clip `+32.4` RMS carrier spikes against trimmed bulk RMS, and append `candidate` into an
/// orthonormal `Visit-41` basis (`Q_k`) via two-pass `f64` Modified Gram-Schmidt
/// (`||I - gamma Q_k Q_k^T||_2 == 1.0`).
pub fn append_orthonormal_visit41_direction_whitened(
    basis: &mut Vec<Vec<f32>>,
    candidate: &[f32],
    whitening: &Visit41WhiteningSpec,
) -> bool {
    if candidate.is_empty() || candidate.iter().any(|x| !x.is_finite()) {
        return false;
    }
    let dim = candidate.len();
    let mut v: Vec<f64> = candidate.iter().map(|&x| f64::from(x)).collect();

    if let Some(ref mu) = whitening.mu_bg {
        if mu.len() != dim || mu.iter().any(|x| !x.is_finite()) {
            return false;
        }
        for (vi, &mi) in v.iter_mut().zip(mu.iter()) {
            *vi -= f64::from(mi);
        }
    }

    if let Some(ref scale) = whitening.precision_scale {
        if scale.len() != dim || scale.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return false;
        }
        for (vi, &si) in v.iter_mut().zip(scale.iter()) {
            *vi *= f64::from(si);
        }
    }

    let outlier_coords: &[usize] = match &whitening.outlier_policy {
        Some(policy) => policy.coords_for_dim(dim),
        None if whitening.zero_empirical_outliers => empirical_outlier_coords_for_dim(dim),
        None => &[],
    };
    for &coord in outlier_coords {
        if coord < dim {
            v[coord] = 0.0;
        }
    }

    if let Some(clip_mult) = whitening
        .carrier_spike_rms_clip
        .filter(|&m| m.is_finite() && m > 0.0)
    {
        if dim >= 16 {
            let mut sq_sorted: Vec<f64> = v.iter().map(|&x| x * x).collect();
            sq_sorted.sort_by(|a, b| a.total_cmp(b));
            let trimmed_count = dim.saturating_sub((dim / 32).max(1)).max(1);
            let bulk_mean_sq: f64 =
                sq_sorted[..trimmed_count].iter().sum::<f64>() / (trimmed_count as f64);
            let bulk_rms = bulk_mean_sq.sqrt();
            if bulk_rms > 1e-12 {
                let cap = clip_mult * bulk_rms;
                for vi in &mut v {
                    *vi = vi.clamp(-cap, cap);
                }
            }
        }
    }

    // Two-pass Modified Gram-Schmidt for full numerical orthogonality.
    for _pass in 0..2 {
        for q in basis.iter() {
            if q.len() != dim {
                continue;
            }
            let dot: f64 = q
                .iter()
                .zip(v.iter())
                .map(|(&qi, &vi)| f64::from(qi) * vi)
                .sum();
            for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                *vi -= dot * f64::from(qi);
            }
        }
    }

    let norm_sq: f64 = v.iter().map(|x| x * x).sum();
    if !norm_sq.is_finite() || norm_sq < 1e-12 {
        return false;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    let unit_vec: Vec<f32> = v.into_iter().map(|x| (x * inv_norm) as f32).collect();
    basis.push(unit_vec);
    true
}

/// Append `candidate` into an orthonormal `Visit-41` basis (`Q_k`) using default carrier-spike
/// filtering (`EMPIRICAL_OUTLIER_COORDS` zeroed when `dim == INKLING_2_MINI_HIDDEN_SIZE` + trimmed
/// bulk-RMS spike clip) and two-pass `f64` Modified Gram-Schmidt (`Spec 02 §3.2`).
pub fn append_orthonormal_visit41_direction(basis: &mut Vec<Vec<f32>>, candidate: &[f32]) -> bool {
    append_orthonormal_visit41_direction_whitened(
        basis,
        candidate,
        &Visit41WhiteningSpec::default(),
    )
}

fn locate_turn_channel_and_payload(tokens: &[u32]) -> Option<(usize, ExoChannel, &[u32])> {
    let ch_pos = tokens
        .iter()
        .rposition(|&t| ExoChannel::from_token_id(t).is_some())?;
    let channel = ExoChannel::from_token_id(tokens[ch_pos])?;
    let after = &tokens[ch_pos + 1..];
    let end_rel = after
        .iter()
        .position(|&t| t == TOK_END_MESSAGE || t == TOK_MODEL_END_SAMPLING)
        .unwrap_or(after.len());
    Some((ch_pos, channel, &after[..end_rel]))
}

fn rebase_payload_unforced_locus(
    loc: FirstUnforcedLocus,
    payload_offset: usize,
    prior_choice_count: usize,
    mut prior_choices: Vec<usize>,
) -> FirstUnforcedLocus {
    let rebased_prefix: Vec<usize> = loc
        .prefix_choice_indices
        .into_iter()
        .map(|idx| payload_offset + idx)
        .collect();
    prior_choices.extend(rebased_prefix);
    FirstUnforcedLocus {
        locus_index: payload_offset + loc.locus_index,
        raw_divergence_index: payload_offset + loc.raw_divergence_index,
        choice_ordinal: prior_choice_count + loc.choice_ordinal,
        byte_offset: loc.byte_offset,
        pass_token_id: loc.pass_token_id,
        fail_token_id: loc.fail_token_id,
        allowed_token_count: loc.allowed_token_count,
        prefix_choice_indices: prior_choices,
    }
}

fn count_turn_prefix_choices(
    tokens: &[u32],
    up_to_exclusive: usize,
    num_branches: usize,
) -> Vec<usize> {
    let limit = up_to_exclusive.min(tokens.len());
    tokens[..limit]
        .iter()
        .enumerate()
        .scan(None, |prev: &mut Option<u32>, (idx, &tok)| {
            let prev_tok = prev.replace(tok);
            let is_forced_framing = (idx == 0 && tok == TOK_MESSAGE_MODEL)
                || (idx == 1 && tok == TOK_CONTENT_THINKING)
                || (tok == TOK_MESSAGE_MODEL && prev_tok == Some(TOK_END_MESSAGE))
                || tok == TOK_MODEL_END_SAMPLING;
            let keep = if is_forced_framing {
                false
            } else if ExoChannel::from_token_id(tok).is_some() {
                num_branches >= 2
            } else {
                true
            };
            Some(keep.then_some(idx))
        })
        .flatten()
        .collect()
}

fn cached_synthetic_byte_harness() -> Option<&'static TokenizerHarness> {
    static BYTE_HARNESS: OnceLock<Option<TokenizerHarness>> = OnceLock::new();
    BYTE_HARNESS
        .get_or_init(|| TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").ok())
        .as_ref()
}

/// Detect the [`FirstUnforcedLocus`] where `turn_tokens` (passing sibling) diverges from
/// `baseline_fail_tokens` across `ThinkingBody`, `ModeLabel`, and Held-Karp `.lark` `PayloadBody`.
#[must_use]
pub fn detect_turn_first_unforced_locus(
    turn_tokens: &[u32],
    baseline_fail_tokens: &[u32],
    branches: &[ExoIsaBranchSpec],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Option<FirstUnforcedLocus> {
    let k_div = compute_k_div_first_diff(turn_tokens, baseline_fail_tokens)?;
    let pass_parts = locate_turn_channel_and_payload(turn_tokens);
    let fail_parts = locate_turn_channel_and_payload(baseline_fail_tokens);

    if let (Some((ch_idx, pass_ch, pass_payload)), Some((fail_ch_idx, fail_ch, fail_payload))) =
        (pass_parts, fail_parts)
    {
        if ch_idx == fail_ch_idx && pass_ch == fail_ch && k_div > ch_idx {
            let payload_offset = ch_idx + 1;
            let prior_choices =
                count_turn_prefix_choices(turn_tokens, payload_offset, branches.len());
            let prior_count = prior_choices.len();
            if let Some(branch) = branches.iter().find(|b| b.channel == pass_ch) {
                if let GrammarCartridgeSpec::LarkGrammar(ref grammar_lark) = branch.payload_grammar
                {
                    if let Some(harness) = tokenizer_harness {
                        if let Ok(verifier) = GrammarVerifier::new(
                            harness.clone(),
                            GrammarUnderTest::Lark(grammar_lark.as_ref().clone()),
                        ) {
                            if let Ok(Some(loc)) =
                                verifier.first_unforced_divergence(pass_payload, fail_payload)
                            {
                                return Some(rebase_payload_unforced_locus(
                                    loc,
                                    payload_offset,
                                    prior_count,
                                    prior_choices,
                                ));
                            }
                        }
                    } else if pass_payload.iter().all(|&t| (1..=256).contains(&t))
                        && fail_payload.iter().all(|&t| (1..=256).contains(&t))
                    {
                        if let Some(byte_harness) = cached_synthetic_byte_harness() {
                            if let Ok(verifier) = GrammarVerifier::new(
                                byte_harness.clone(),
                                GrammarUnderTest::Lark(grammar_lark.as_ref().clone()),
                            ) {
                                let pass_b0: Vec<u32> =
                                    pass_payload.iter().map(|&t| t - 1).collect();
                                let fail_b0: Vec<u32> =
                                    fail_payload.iter().map(|&t| t - 1).collect();
                                if let Ok(Some(mut loc)) =
                                    verifier.first_unforced_divergence(&pass_b0, &fail_b0)
                                {
                                    loc.pass_token_id = loc.pass_token_id.map(|t| t + 1);
                                    loc.fail_token_id = loc.fail_token_id.map(|t| t + 1);
                                    return Some(rebase_payload_unforced_locus(
                                        loc,
                                        payload_offset,
                                        prior_count,
                                        prior_choices,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut prefix_choices = count_turn_prefix_choices(turn_tokens, k_div, branches.len());
    let pass_tok = turn_tokens.get(k_div).copied();
    let fail_tok = baseline_fail_tokens.get(k_div).copied();
    let allowed_token_count = if pass_tok.is_some_and(|t| ExoChannel::from_token_id(t).is_some()) {
        branches.len()
    } else {
        INKLING_NATURAL_VOCAB_LIMIT as usize
    };
    let choice_ordinal = prefix_choices.len();
    if allowed_token_count >= 2 {
        prefix_choices.push(k_div);
    }
    Some(FirstUnforcedLocus {
        locus_index: k_div,
        raw_divergence_index: k_div,
        choice_ordinal,
        byte_offset: 0,
        pass_token_id: pass_tok,
        fail_token_id: fail_tok,
        allowed_token_count,
        prefix_choice_indices: prefix_choices,
    })
}

#[cfg(test)]
mod vcs_coordinate_tests {
    use super::*;

    #[test]
    fn recorded_vcs_coordinates_keep_valid_ids_and_historical_evidence() {
        let op: RecordedVcsCoordinate<JjOpId> = serde_json::from_str(r#""ab00cd""#).unwrap();
        assert_eq!(op.rewind_target(TurnId(2)).unwrap().as_str(), "ab00cd");
        assert_eq!(serde_json::to_string(&op).unwrap(), r#""ab00cd""#);
        for raw in ["0", "op-42", "   "] {
            let op: RecordedVcsCoordinate<JjOpId> = serde_json::from_value(raw.into()).unwrap();
            assert!(
                matches!(op.rewind_target(TurnId(2)), Err(GymError::UnusableRewindCoordinate { raw: Some(ref saved), .. }) if saved == raw)
            );
            assert_eq!(
                serde_json::from_value::<RecordedVcsCoordinate<JjOpId>>(
                    serde_json::to_value(&op).unwrap()
                )
                .unwrap(),
                op
            );
        }
        let missing: RecordedVcsCoordinate<JjOpId> = serde_json::from_str("null").unwrap();
        assert!(matches!(
            missing.rewind_target(TurnId(2)),
            Err(GymError::UnusableRewindCoordinate { raw: None, .. })
        ));
        let full = "0".repeat(40);
        assert!(
            matches!(RecordedVcsCoordinate::<GitCommitSha>::from_raw(&full), RecordedVcsCoordinate::Valid(id) if id.as_str() == full)
        );
        assert_eq!(
            RecordedVcsCoordinate::<GitCommitSha>::from_raw("0000000"),
            RecordedVcsCoordinate::Invalid {
                invalid_raw: "0000000".into()
            }
        );
    }
}
