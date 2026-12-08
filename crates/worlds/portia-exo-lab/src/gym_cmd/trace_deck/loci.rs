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

struct LocatedTurnPayload<'a> {
    mode_start_idx: usize,
    invoke_close_idx: Option<usize>,
    payload_offset: usize,
    channel: ExoChannel,
    payload: &'a [u32],
}

fn decode_token_slice_bytes(
    slice: &[u32],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Option<Vec<u8>> {
    if let Some(harness) = tokenizer_harness {
        let trie = harness.tok_env().tok_trie();
        let vocab_sz = trie.vocab_size();
        if slice.iter().all(|&tid| (tid as usize) < vocab_sz) {
            let mut out = Vec::new();
            for &tid in slice {
                out.extend_from_slice(trie.token(tid));
            }
            return Some(out);
        }
    }
    None
}

fn resolve_tml_tool_channel_from_header_and_payload(
    hdr_tokens: &[u32],
    payload: &[u32],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> ExoChannel {
    if hdr_tokens == [portia_core::exo::TOK_H200K_BASH_NAME] {
        return ExoChannel::Bash;
    }
    if let Some(bytes) = decode_token_slice_bytes(hdr_tokens, tokenizer_harness) {
        if let Ok(s) = std::str::from_utf8(&bytes) {
            if let Some(kind) = portia_core::exo::TmlNativeToolKind::from_tool_name(s.trim()) {
                return kind.exo_channel();
            }
        }
    }
    if hdr_tokens.iter().all(|&t| (1..=256).contains(&t)) {
        let shifted: Vec<u8> = hdr_tokens.iter().map(|&t| (t - 1) as u8).collect();
        if let Ok(s) = std::str::from_utf8(&shifted) {
            if let Some(kind) = portia_core::exo::TmlNativeToolKind::from_tool_name(s.trim()) {
                return kind.exo_channel();
            }
        }
    }
    if hdr_tokens.iter().all(|&t| t <= 255) {
        let direct: Vec<u8> = hdr_tokens.iter().map(|&t| t as u8).collect();
        if let Ok(s) = std::str::from_utf8(&direct) {
            if let Some(kind) = portia_core::exo::TmlNativeToolKind::from_tool_name(s.trim()) {
                return kind.exo_channel();
            }
        }
    }
    if let Some(chunks) =
        decode_payload_token_bytes_for_channel(ExoChannel::Read, payload, tokenizer_harness)
    {
        let flat: Vec<u8> = chunks.into_iter().flatten().collect();
        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&flat) {
            if let Some(name) = val.get("name").and_then(serde_json::Value::as_str) {
                if let Some(kind) = portia_core::exo::TmlNativeToolKind::from_tool_name(name.trim())
                {
                    return kind.exo_channel();
                }
            }
        }
    }
    ExoChannel::Bash
}

fn locate_turn_channel_and_payload<'a>(
    tokens: &'a [u32],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Option<LocatedTurnPayload<'a>> {
    if let Some(ch_pos) = tokens
        .iter()
        .rposition(|&t| ExoChannel::from_token_id(t).is_some())
    {
        let channel = ExoChannel::from_token_id(tokens[ch_pos])?;
        let after = &tokens[ch_pos + 1..];
        let end_rel = after
            .iter()
            .position(|&t| t == TOK_END_MESSAGE || t == TOK_MODEL_END_SAMPLING)
            .unwrap_or(after.len());
        return Some(LocatedTurnPayload {
            mode_start_idx: ch_pos,
            invoke_close_idx: None,
            payload_offset: ch_pos + 1,
            channel,
            payload: &after[..end_rel],
        });
    }

    // `TmlNativeBash` / `TmlNativeTools` structured tool invocation:
    // `[..., TOK_MESSAGE_MODEL (200_001), plain_hdr.., TOK_INVOKE_TOOL_JSON (200_049), ...payload...]`.
    if let Some(invoke_pos) = tokens
        .iter()
        .rposition(|&t| t == portia_core::exo::TOK_INVOKE_TOOL_JSON)
    {
        let mut hdr_start = invoke_pos;
        while hdr_start > 0 && tokens[hdr_start - 1] < INKLING_NATURAL_VOCAB_LIMIT {
            hdr_start -= 1;
        }
        if hdr_start == invoke_pos {
            return None;
        }
        if hdr_start > 0 && tokens[hdr_start - 1] != TOK_MESSAGE_MODEL {
            return None;
        }
        let after = &tokens[invoke_pos + 1..];
        let end_rel = after
            .iter()
            .position(|&t| t == TOK_END_MESSAGE || t == TOK_MODEL_END_SAMPLING)
            .unwrap_or(after.len());
        let payload = &after[..end_rel];
        let channel = resolve_tml_tool_channel_from_header_and_payload(
            &tokens[hdr_start..invoke_pos],
            payload,
            tokenizer_harness,
        );
        return Some(LocatedTurnPayload {
            mode_start_idx: hdr_start,
            invoke_close_idx: Some(invoke_pos),
            payload_offset: invoke_pos + 1,
            channel,
            payload,
        });
    }

    // `TmlNativeTools` plain-text completion (`ExoChannel::Respond`):
    // `[..., TOK_MESSAGE_MODEL (200_001), TOK_CONTENT_TEXT (200_004), ...response_text...]`.
    let text_pos = (1..tokens.len())
        .rev()
        .find(|&i| tokens[i] == portia_core::exo::TOK_CONTENT_TEXT && tokens[i - 1] == TOK_MESSAGE_MODEL)?;
    let after = &tokens[text_pos + 1..];
    let end_rel = after
        .iter()
        .position(|&t| t == TOK_END_MESSAGE || t == TOK_MODEL_END_SAMPLING)
        .unwrap_or(after.len());
    Some(LocatedTurnPayload {
        mode_start_idx: text_pos,
        invoke_close_idx: Some(text_pos),
        payload_offset: text_pos + 1,
        channel: ExoChannel::Respond,
        payload: &after[..end_rel],
    })
}

fn decode_payload_token_bytes_for_channel(
    channel: ExoChannel,
    payload: &[u32],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Option<Vec<Vec<u8>>> {
    if let Some(harness) = tokenizer_harness {
        let trie = harness.tok_env().tok_trie();
        let vocab_sz = trie.vocab_size();
        let mut out = Vec::with_capacity(payload.len());
        for &tid in payload {
            if (tid as usize) >= vocab_sz {
                return None;
            }
            out.push(trie.token(tid).to_vec());
        }
        return Some(out);
    }

    if channel == ExoChannel::Bash {
        if payload.iter().all(|&t| t <= 255) {
            let direct: Vec<Vec<u8>> = payload.iter().map(|&t| vec![t as u8]).collect();
            let scanned =
                portia_core::exo::scan_tml_bash_command_loci(direct.iter().map(Vec::as_slice));
            if scanned.command_head.is_some() {
                return Some(direct);
            }
        }
        if payload.iter().all(|&t| (1..=256).contains(&t)) {
            let shifted: Vec<Vec<u8>> = payload.iter().map(|&t| vec![(t - 1) as u8]).collect();
            let scanned =
                portia_core::exo::scan_tml_bash_command_loci(shifted.iter().map(Vec::as_slice));
            if scanned.command_head.is_some() {
                return Some(shifted);
            }
        }
        return None;
    }

    if channel == ExoChannel::Respond {
        if payload.iter().all(|&t| (1..=256).contains(&t)) {
            return Some(payload.iter().map(|&t| vec![(t - 1) as u8]).collect());
        }
        if payload.iter().all(|&t| t <= 255) {
            return Some(payload.iter().map(|&t| vec![t as u8]).collect());
        }
        return None;
    }

    if payload.iter().all(|&t| t <= 255) {
        let flat: Vec<u8> = payload.iter().map(|&t| t as u8).collect();
        if serde_json::from_slice::<serde_json::Value>(&flat).is_ok() {
            return Some(flat.into_iter().map(|b| vec![b]).collect());
        }
    }
    if payload.iter().all(|&t| (1..=256).contains(&t)) {
        let flat: Vec<u8> = payload.iter().map(|&t| (t - 1) as u8).collect();
        if serde_json::from_slice::<serde_json::Value>(&flat).is_ok() {
            return Some(flat.into_iter().map(|b| vec![b]).collect());
        }
    }
    None
}

fn scan_tml_json_args_value_loci(
    token_bytes: &[Vec<u8>],
    byte_offsets: &[usize],
) -> portia_core::exo::TmlBashCommandLoci {
    let flat: Vec<u8> = token_bytes.iter().flatten().copied().collect();
    let Ok(text) = std::str::from_utf8(&flat) else {
        return portia_core::exo::TmlBashCommandLoci::default();
    };
    let map_byte_to_hit = |byte_pos: usize| -> Option<portia_core::exo::TmlBashCommandTokenHit> {
        if token_bytes.is_empty() || byte_pos >= flat.len() {
            return None;
        }
        let tok_idx = byte_offsets
            .partition_point(|&off| off <= byte_pos)
            .saturating_sub(1)
            .min(token_bytes.len() - 1);
        Some(portia_core::exo::TmlBashCommandTokenHit {
            token_index: tok_idx,
            byte_offset: byte_pos,
        })
    };

    // Locate `"args"` (or unwrapped `{`) and scan top-level key:value pairs inside the args object
    // so `command_head` lands on the first argument value token and `subcommand_head` on the second.
    let args_brace = text
        .find("\"args\"")
        .and_then(|pos| {
            let rest = &text[pos + "\"args\"".len()..];
            let brace_rel = rest.find('{')?;
            Some(pos + "\"args\"".len() + brace_rel)
        })
        .or_else(|| text.find('{'));
    let Some(open_idx) = args_brace else {
        return portia_core::exo::TmlBashCommandLoci::default();
    };

    let bytes = text.as_bytes();
    let mut i = open_idx + 1;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut expecting_val = false;
    let mut value_starts: Vec<usize> = Vec::new();

    while i < bytes.len() && value_starts.len() < 2 {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if expecting_val && depth == 0 {
            let val_pos = if b == b'"' && i + 1 < bytes.len() && bytes[i + 1] != b'"' {
                i + 1
            } else {
                i
            };
            value_starts.push(val_pos);
            expecting_val = false;
        }
        match b {
            b'"' => in_str = true,
            b':' if depth == 0 => expecting_val = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            _ => {}
        }
        i += 1;
    }

    portia_core::exo::TmlBashCommandLoci {
        command_head: value_starts.first().copied().and_then(map_byte_to_hit),
        subcommand_head: value_starts.get(1).copied().and_then(map_byte_to_hit),
    }
}

fn resolve_tml_payload_loci(
    channel: ExoChannel,
    payload: &[u32],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> (
    Option<portia_core::exo::TmlBashCommandLoci>,
    Option<Vec<usize>>,
) {
    let Some(token_bytes) =
        decode_payload_token_bytes_for_channel(channel, payload, tokenizer_harness)
    else {
        return (None, None);
    };
    let mut byte_offsets = Vec::with_capacity(token_bytes.len() + 1);
    let mut acc = 0usize;
    for chunk in &token_bytes {
        byte_offsets.push(acc);
        acc += chunk.len();
    }
    byte_offsets.push(acc);

    let loci = match channel {
        ExoChannel::Bash => {
            portia_core::exo::scan_tml_bash_command_loci(token_bytes.iter().map(Vec::as_slice))
        }
        ExoChannel::Respond => portia_core::exo::TmlBashCommandLoci {
            command_head: (!token_bytes.is_empty()).then_some(
                portia_core::exo::TmlBashCommandTokenHit {
                    token_index: 0,
                    byte_offset: 0,
                },
            ),
            subcommand_head: None,
        },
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
        | ExoChannel::Python => scan_tml_json_args_value_loci(&token_bytes, &byte_offsets),
    };
    (Some(loci), Some(byte_offsets))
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

fn count_turn_prefix_choices_with_skips(
    tokens: &[u32],
    up_to_exclusive: usize,
    num_branches: usize,
    tml_mode_range: Option<std::ops::Range<usize>>,
    skipped_payload_prefix: Option<std::ops::Range<usize>>,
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
                || tok == TOK_MODEL_END_SAMPLING
                || tok == portia_core::exo::TOK_INVOKE_TOOL_JSON
                || skipped_payload_prefix
                    .as_ref()
                    .is_some_and(|r| r.contains(&idx));
            let keep = if is_forced_framing {
                false
            } else if let Some(ref mode_r) = tml_mode_range {
                if mode_r.contains(&idx) {
                    // On `TmlNativeBash`, the first plain header token (`33131` `'bash'` vs `200004`)
                    // is the `cot_end_handoff` protocol choice; trailing header bytes/close are fixed.
                    idx == mode_r.start
                } else {
                    true
                }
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

/// Detect the [`FirstUnforcedLocus`] where `turn_tokens` (passing sibling, or single-turn `Stock`
/// when `baseline_fail_tokens` is empty) diverges across `ThinkingBody`, `ModeLabel`, and
/// Held-Karp `.lark` or `TmlNativeBash` `PayloadBody`.
#[must_use]
pub fn detect_turn_first_unforced_locus(
    turn_tokens: &[u32],
    baseline_fail_tokens: &[u32],
    branches: &[ExoIsaBranchSpec],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Option<FirstUnforcedLocus> {
    if turn_tokens.is_empty() {
        return None;
    }

    let pass_parts = locate_turn_channel_and_payload(turn_tokens, tokenizer_harness);

    // Single-turn `Stock` locus resolution (`baseline_fail_tokens.is_empty()`):
    // Under `TmlNativeBash` / `TmlNativeTools`, skip the deterministic `{"name":"...","args":{...}}`
    // JSON wrapper (and leading `cd <non-meta-arg> && ` / `; ` on `Bash`) to pinpoint the primary
    // semantic action token (`subcommand_head.or(command_head)` on `Bash`, `command_head` on
    // `Read`/`Edit`/`Rg`/`Respond`).
    if baseline_fail_tokens.is_empty() {
        if let Some(ref p_parts) = pass_parts {
            if let Some(invoke_pos) = p_parts.invoke_close_idx {
                let (loci_opt, _) =
                    resolve_tml_payload_loci(p_parts.channel, p_parts.payload, tokenizer_harness);
                if let Some(loci) = loci_opt {
                    let target_hit = if p_parts.channel == ExoChannel::Bash {
                        loci.subcommand_head.or(loci.command_head)
                    } else {
                        loci.command_head
                    };
                    if let Some(action_hit) = target_hit {
                        let locus_idx = p_parts.payload_offset + action_hit.token_index;
                        let mode_range = Some(p_parts.mode_start_idx..(invoke_pos + 1));
                        let skip_range = (locus_idx > p_parts.payload_offset)
                            .then_some(p_parts.payload_offset..locus_idx);
                        let mut prefix_choices = count_turn_prefix_choices_with_skips(
                            turn_tokens,
                            locus_idx,
                            branches.len(),
                            mode_range,
                            skip_range,
                        );
                        let choice_ordinal = prefix_choices.len();
                        let allowed_token_count = INKLING_NATURAL_VOCAB_LIMIT as usize;
                        prefix_choices.push(locus_idx);
                        return Some(FirstUnforcedLocus {
                            locus_index: locus_idx,
                            raw_divergence_index: locus_idx,
                            choice_ordinal,
                            byte_offset: action_hit.byte_offset,
                            pass_token_id: turn_tokens.get(locus_idx).copied(),
                            fail_token_id: None,
                            allowed_token_count,
                            prefix_choice_indices: prefix_choices,
                        });
                    }
                }
            }
        }
    }

    let k_div = compute_k_div_first_diff(turn_tokens, baseline_fail_tokens)?;
    let fail_parts = locate_turn_channel_and_payload(baseline_fail_tokens, tokenizer_harness);

    let mut tml_mode_range: Option<std::ops::Range<usize>> = None;
    let mut tml_wrapper_skip: Option<std::ops::Range<usize>> = None;
    let mut tml_k_div_byte_offset: usize = 0;

    if let Some(ref p_parts) = pass_parts {
        if let Some(invoke_pos) = p_parts.invoke_close_idx {
            tml_mode_range = Some(p_parts.mode_start_idx..(invoke_pos + 1));
            let (loci_opt, byte_offsets_opt) =
                resolve_tml_payload_loci(p_parts.channel, p_parts.payload, tokenizer_harness);
            if let Some(cmd_hit) = loci_opt.and_then(|l| l.command_head) {
                if cmd_hit.token_index > 0 {
                    tml_wrapper_skip = Some(
                        p_parts.payload_offset..(p_parts.payload_offset + cmd_hit.token_index),
                    );
                }
            }
            if k_div >= p_parts.payload_offset {
                let rel_idx = k_div - p_parts.payload_offset;
                if let Some(ref offs) = byte_offsets_opt {
                    if let Some(&b_off) = offs.get(rel_idx) {
                        tml_k_div_byte_offset = b_off;
                    }
                }
            }
        }
    }

    if let (Some(p_parts), Some(f_parts)) = (&pass_parts, &fail_parts) {
        if p_parts.payload_offset == f_parts.payload_offset
            && p_parts.channel == f_parts.channel
            && k_div >= p_parts.payload_offset
        {
            let payload_offset = p_parts.payload_offset;
            let prior_choices = count_turn_prefix_choices_with_skips(
                turn_tokens,
                payload_offset,
                branches.len(),
                tml_mode_range.clone(),
                None,
            );
            let prior_count = prior_choices.len();
            if let Some(branch) = branches.iter().find(|b| b.channel == p_parts.channel) {
                if let GrammarCartridgeSpec::LarkGrammar(ref grammar_lark) = branch.payload_grammar
                {
                    if let Some(harness) = tokenizer_harness {
                        if let Ok(verifier) = GrammarVerifier::new(
                            harness.clone(),
                            GrammarUnderTest::Lark(grammar_lark.as_ref().clone()),
                        ) {
                            if let Ok(Some(loc)) = verifier
                                .first_unforced_divergence(p_parts.payload, f_parts.payload)
                            {
                                return Some(rebase_payload_unforced_locus(
                                    loc,
                                    payload_offset,
                                    prior_count,
                                    prior_choices,
                                ));
                            }
                        }
                    } else if p_parts.payload.iter().all(|&t| (1..=256).contains(&t))
                        && f_parts.payload.iter().all(|&t| (1..=256).contains(&t))
                    {
                        if let Some(byte_harness) = cached_synthetic_byte_harness() {
                            if let Ok(verifier) = GrammarVerifier::new(
                                byte_harness.clone(),
                                GrammarUnderTest::Lark(grammar_lark.as_ref().clone()),
                            ) {
                                let pass_b0: Vec<u32> =
                                    p_parts.payload.iter().map(|&t| t - 1).collect();
                                let fail_b0: Vec<u32> =
                                    f_parts.payload.iter().map(|&t| t - 1).collect();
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

    let mut prefix_choices = count_turn_prefix_choices_with_skips(
        turn_tokens,
        k_div,
        branches.len(),
        tml_mode_range,
        tml_wrapper_skip,
    );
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
        byte_offset: tml_k_div_byte_offset,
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

    #[test]
    fn tml_native_bash_first_unforced_locus_skips_json_wrapper_and_cd_prefix_and_preserves_k_div() {
        let mut merges: Vec<Vec<u8>> = vec![
            b"bash".to_vec(),
            b"{\"name\":\"bash\",\"args\":{\"command\":\"".to_vec(),
            b"pytest".to_vec(),
            b"cd".to_vec(),
            b" /testbed".to_vec(),
            b" && ".to_vec(),
            b"echo".to_vec(),
            b" COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT".to_vec(),
        ];
        merges.retain(|m| m.len() > 1);
        let harness = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap();

        let build_tml_turn = |think_txt: &str, cmd: &str| -> (Vec<u32>, usize) {
            let mut toks = vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING];
            toks.extend(harness.tok_env().tokenize_bytes(think_txt.as_bytes()));
            toks.extend([
                TOK_END_MESSAGE,
                TOK_MESSAGE_MODEL,
                portia_core::exo::TOK_H200K_BASH_NAME,
                portia_core::exo::TOK_INVOKE_TOOL_JSON,
            ]);
            let payload_start = toks.len();
            let json = portia_core::exo::encode_tml_native_bash_invoke_payload(cmd);
            toks.extend(harness.tok_env().tokenize_bytes(json.as_bytes()));
            toks.extend([TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]);
            (toks, payload_start)
        };

        let branch = ExoIsaBranchSpec {
            channel: ExoChannel::Bash,
            payload_bank: portia_core::CartridgeBank::ExoPayload(ExoChannel::Bash),
            payload_grammar: GrammarCartridgeSpec::Unconstrained,
            prefill_hud_text: None,
            max_payload_tokens: 256,
            plan_gear_shift: None,
        };

        // 1. Single-turn `Stock` on `pytest -q` skips `{"name":"bash","args":{"command":"` to `pytest`:
        let (pytest_turn, pytest_pl_off) = build_tml_turn("run tests", "pytest -q");
        let pytest_tid = harness.tok_env().tokenize_bytes(b"pytest")[0];
        let loc_pytest =
            detect_turn_first_unforced_locus(&pytest_turn, &[], std::slice::from_ref(&branch), Some(&harness))
                .expect("stock locus on pytest -q");
        assert_eq!(loc_pytest.pass_token_id, Some(pytest_tid));
        assert_eq!(loc_pytest.fail_token_id, None);
        assert!(loc_pytest.locus_index > pytest_pl_off);
        assert!(
            !loc_pytest
                .prefix_choice_indices
                .iter()
                .any(|&i| (pytest_pl_off..loc_pytest.locus_index).contains(&i)),
            "deterministic JSON wrapper tokens must be excluded from prefix_choice_indices"
        );

        // 2. Single-turn `Stock` on `cd /testbed && echo COMPLETE...` skips BOTH JSON wrapper AND `cd /testbed && `:
        let (cd_echo_turn, cd_pl_off) = build_tml_turn(
            "submit",
            "cd /testbed && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        );
        let echo_tid = harness.tok_env().tokenize_bytes(b"echo")[0];
        let cd_tid = harness.tok_env().tokenize_bytes(b"cd")[0];
        assert_ne!(echo_tid, cd_tid);
        let loc_cd_echo = detect_turn_first_unforced_locus(
            &cd_echo_turn,
            &[],
            std::slice::from_ref(&branch),
            Some(&harness),
        )
        .expect("stock locus on cd /testbed && echo");
        assert_eq!(loc_cd_echo.pass_token_id, Some(echo_tid));
        assert!(
            (loc_cd_echo.locus_index - cd_pl_off) > (loc_pytest.locus_index - pytest_pl_off),
            "cd /testbed && echo must skip more payload tokens than pytest -q"
        );
        assert!(loc_cd_echo.locus_index > cd_pl_off);

        // 3. Paired `(Pass ⊥ Fail)` siblings preserve exact `k_div` divergence:
        let (sib_pass, _) = build_tml_turn("same think", "cd /testbed && pytest -q");
        let (sib_fail, _) = build_tml_turn(
            "same think",
            "cd /testbed && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        );
        let expected_k_div = compute_k_div_first_diff(&sib_pass, &sib_fail).unwrap();
        let loc_sib = detect_turn_first_unforced_locus(
            &sib_pass,
            &sib_fail,
            std::slice::from_ref(&branch),
            Some(&harness),
        )
        .expect("sibling locus");
        assert_eq!(loc_sib.locus_index, expected_k_div);
        assert_eq!(loc_sib.raw_divergence_index, expected_k_div);
        assert_eq!(loc_sib.pass_token_id, Some(pytest_tid));
        assert_eq!(loc_sib.fail_token_id, Some(echo_tid));
    }

    #[test]
    fn tml_native_tools_resolves_read_edit_grep_bash_and_respond_channels_and_loci() {
        use portia_core::exo::ParsedTmlNativeToolCall;

        let merges: Vec<Vec<u8>> = vec![
            b"bash".to_vec(),
            b"read".to_vec(),
            b"edit".to_vec(),
            b"grep".to_vec(),
            b"app.py".to_vec(),
            b"def val".to_vec(),
            b"Fixed".to_vec(),
        ];
        let harness = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap();

        let branches: Vec<ExoIsaBranchSpec> =
            portia_core::exo::LEGAL_TML_NATIVE_TOOLS_EXO_CHANNELS
                .into_iter()
                .map(|ch| ExoIsaBranchSpec {
                    channel: ch,
                    payload_bank: portia_core::CartridgeBank::ExoPayload(ch),
                    payload_grammar: GrammarCartridgeSpec::Unconstrained,
                    prefill_hud_text: None,
                    max_payload_tokens: 256,
                    plan_gear_shift: None,
                })
                .collect();

        let build_tool_turn = |call: ParsedTmlNativeToolCall| -> Vec<u32> {
            let mut toks = vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING];
            toks.extend(harness.tok_env().tokenize_bytes(b"inspect"));
            toks.extend([TOK_END_MESSAGE, TOK_MESSAGE_MODEL]);
            toks.extend(
                harness
                    .tok_env()
                    .tokenize_bytes(call.tool_kind().as_tool_name().as_bytes()),
            );
            toks.push(portia_core::exo::TOK_INVOKE_TOOL_JSON);
            toks.extend(
                harness
                    .tok_env()
                    .tokenize_bytes(call.encode_invoke_json().as_bytes()),
            );
            toks.extend([TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]);
            toks
        };

        let grep_toks = build_tool_turn(ParsedTmlNativeToolCall::Grep {
            pattern: "def val".to_string(),
            path: Some("app.py".to_string()),
            glob: None,
            case_insensitive: false,
            context_lines: None,
            max_hits: None,
        });
        let read_toks = build_tool_turn(ParsedTmlNativeToolCall::Read {
            path: "app.py".to_string(),
            start_line: Some(1),
            end_line: Some(10),
        });
        let edit_toks = build_tool_turn(ParsedTmlNativeToolCall::Edit {
            path: "app.py".to_string(),
            old_string: "return 0".to_string(),
            new_string: "return 1".to_string(),
            replace_all: false,
        });
        let mut respond_toks = vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING];
        respond_toks.extend(harness.tok_env().tokenize_bytes(b"inspect"));
        respond_toks.extend([
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            portia_core::exo::TOK_CONTENT_TEXT,
        ]);
        respond_toks.extend(harness.tok_env().tokenize_bytes(b"Fixed bug cleanly."));
        respond_toks.extend([TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]);

        assert_eq!(
            locate_turn_channel_and_payload(&grep_toks, Some(&harness))
                .unwrap()
                .channel,
            ExoChannel::Rg
        );
        assert_eq!(
            locate_turn_channel_and_payload(&read_toks, Some(&harness))
                .unwrap()
                .channel,
            ExoChannel::Read
        );
        assert_eq!(
            locate_turn_channel_and_payload(&edit_toks, Some(&harness))
                .unwrap()
                .channel,
            ExoChannel::Edit
        );
        assert_eq!(
            locate_turn_channel_and_payload(&respond_toks, Some(&harness))
                .unwrap()
                .channel,
            ExoChannel::Respond
        );

        let app_tid = harness.tok_env().tokenize_bytes(b"app.py")[0];
        let loc_read =
            detect_turn_first_unforced_locus(&read_toks, &[], &branches, Some(&harness))
                .expect("stock locus on read");
        assert_eq!(loc_read.pass_token_id, Some(app_tid));

        let fixed_tid = harness.tok_env().tokenize_bytes(b"Fixed")[0];
        let loc_resp =
            detect_turn_first_unforced_locus(&respond_toks, &[], &branches, Some(&harness))
                .expect("stock locus on respond");
        assert_eq!(loc_resp.pass_token_id, Some(fixed_tid));

        // Cross-channel `CotEndHandoff` divergence (`read` vs `<|content_text|>`):
        let loc_handoff = detect_turn_first_unforced_locus(
            &read_toks,
            &respond_toks,
            &branches,
            Some(&harness),
        )
        .expect("cot_end_handoff divergence");
        assert_eq!(
            loc_handoff.pass_token_id,
            Some(harness.tok_env().tokenize_bytes(b"read")[0])
        );
        assert_eq!(
            loc_handoff.fail_token_id,
            Some(portia_core::exo::TOK_CONTENT_TEXT)
        );
    }
}
