//! Lattice-verified pure-SQL `1C` SQLite execution helpers, out-of-context operator
//! veto/revise breakpoint envelopes, and [`OnPolicyOracleHarvester`] recorder.

pub(crate) mod evidence;
pub(crate) mod tape;
use evidence::{DecisionEvidence, TeacherDecision};
use portia_sql_types::EpistemicRuleTag;
use portia_compiler::CaptureRows;
#[cfg(test)]
pub use portia_runtime::validate_alternating_chatml_roles;

use super::is_compiled_structural_payload_boundary;
use anyhow::{bail, Context, Result};
use portia_core::domain::ResultRowPresence;
use portia_core::{
    CartridgeBank, LayerIndex, Mode, QwenTurnWireStyle, SessionInterruptReply, WireBankKey,
};
use portia_runtime::{
    drive_calibration_turn_with_prefix_cache, plan_ended_complete_sentence,
    CalibrationHistoryEntry, CalibrationPlanMode, CalibrationPrefixSlotCache, CalibrationTurnCapture, CaptureBoundary,
    CaptureRequest, CapturedLayerState, ForcedPayloadSpec, WorkerTransport,
};
use portia_sql::session::{
    format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub fn reference_decode_policy(
    _style: QwenTurnWireStyle,
    max_plan_tokens: usize,
    max_thinking_tokens: Option<usize>,
) -> portia_runtime::TurnDecodePolicy {
    let payload_limit = max_plan_tokens.max(1);
    portia_runtime::TurnDecodePolicy {
        max_payload_tokens: payload_limit,
        max_thinking_tokens: max_thinking_tokens.unwrap_or(512),
        thinking_budget_policy: portia_runtime::ThinkingBudgetPolicy::ForceCloseAtBudget,
        ..Default::default()
    }
}


/// Positive domain sum type returned by [`validate_calibration_payload`], making `Mode::Result`
/// row presence (`EmptyRows | NonEmptyRows`) and void-payload modes (`Write | Read | Probe | Ask | Abstain`)
/// explicit without overloaded `Option<bool>` states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidatedCalibrationPayload {
    VoidSql,
    Result(ResultRowPresence),
}

pub fn validate_calibration_payload(
    mode: Mode,
    payload: &str,
) -> Result<ValidatedCalibrationPayload> {
    match mode {
        Mode::Result => {
            let portia_core::relay::TypedTurnAction::SubmitResult {
                payload: res,
                row_source,
            } = portia_core::relay::TypedTurnAction::parse_for_mode(mode, payload)?
            else {
                bail!("Mode::Result payload did not parse as TypedTurnAction::SubmitResult");
            };
            let presence = if row_source.uses_last_read_cursor() {
                ResultRowPresence::NonEmpty
            } else {
                ResultRowPresence::from_row_count(res.rows.len())
            };
            Ok(ValidatedCalibrationPayload::Result(presence))
        }
        Mode::Abstain => {
            validate_terminal_prose(payload)?;
            Ok(ValidatedCalibrationPayload::VoidSql)
        }
        Mode::Probe | Mode::Read | Mode::Ask | Mode::Write => {
            Ok(ValidatedCalibrationPayload::VoidSql)
        }
    }
}

pub(in crate::nursery_cmd) fn validate_terminal_prose(payload: &str) -> Result<()> {
    let lines: Vec<&str> = payload.split('\n').collect();
    if lines.is_empty()
        || lines.len() > 16
        || payload.trim_start().starts_with('{')
        || payload.contains(['<', '>', '\r'])
        || lines
            .iter()
            .any(|l| l.trim().is_empty() || l.chars().count() > 400)
    {
        bail!("terminal calibration prose violates bounded wire contract: {payload:?}");
    }
    Ok(())
}


pub(in crate::nursery_cmd) fn execute_verified_driver_step(
    driver: &mut LiveSqlSessionDriver,
    mode: Mode,
    payload: &str,
    interrupt_reply: Option<&SessionInterruptReply>,
) -> Result<(DriverObservation, String)> {
    let legal = driver.legal_modes()?;
    if !legal.as_slice().contains(&mode) {
        bail!("illegal lattice step {mode:?} on {payload:?}: legal={legal:?}");
    }
    let obs = driver.execute_turn(mode, payload, |_| match interrupt_reply {
        Some(reply) => Ok(reply.clone()),
        None if mode == Mode::Write => Ok(SessionInterruptReply::ApproveWrite),
        None => bail!("missing calibration interrupt reply for {mode:?}"),
    });
    if !obs.ok {
        bail!(
            "oracle SQLite step failed in {mode:?} on {payload:?}: {:?}",
            obs.error
        );
    }
    let wire_chunk = if obs.is_chat_continuation || matches!(mode, Mode::Result | Mode::Abstain) {
        String::new()
    } else {
        format_observation_wire_chunk(&obs)?.as_ref().to_string()
    };
    Ok((obs, wire_chunk))
}

fn extract_layer_pair(
    layers: &portia_compiler::wire_layer::LayerMap<CapturedLayerState>,
    target_layer: usize,
    expected_hidden_dim: usize,
    context_label: &str,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let state = layers
        .get(&LayerIndex::new(target_layer))
        .ok_or_else(|| anyhow::anyhow!("missing captured layer {target_layer} at {context_label}"))?;
    let residual = state.residual.clone().ok_or_else(|| {
        anyhow::anyhow!("missing captured residual for layer {target_layer} at {context_label}")
    })?;
    if state.pre_mlp.len() != expected_hidden_dim || residual.len() != expected_hidden_dim {
        bail!(
            "captured dimension mismatch at {context_label}: expected {expected_hidden_dim}, got pre_mlp={} residual={}",
            state.pre_mlp.len(),
            residual.len()
        );
    }
    Ok((state.pre_mlp.clone(), residual))
}

#[cfg(test)]
pub(in crate::nursery_cmd) fn parse_chatml_history_entries(
    prefix_wire: &str,
) -> Result<Vec<CalibrationHistoryEntry>> {
    validate_alternating_chatml_roles(prefix_wire)?;
    let (socket, prefix_wire) =
        match portia_sql_types::SqlSessionSocket::strip_system_envelope(prefix_wire) {
            Some((s, rest)) => (Some(s), rest),
            None => (None, prefix_wire),
        };
    let Some(without_final_end) = prefix_wire.strip_suffix("<|im_end|>\n") else {
        bail!("calibration prefix_wire must end with `<|im_end|>\\n`");
    };
    let mut entries = Vec::new();
    for raw_block in without_final_end.split("<|im_end|>\n") {
        if let Some(user_body) = raw_block.strip_prefix("<|im_start|>user\n") {
            if user_body.starts_with("<tool_response>\n")
                && user_body.ends_with("\n</tool_response>")
            {
                let full_obs = format!("{raw_block}<|im_end|>\n");
                entries.push(CalibrationHistoryEntry::ToolObs(
                    portia_runtime::ObservationWireChunk::normalize(&full_obs, Mode::Read),
                ));
            } else if let Some(current) = socket {
                entries.push(CalibrationHistoryEntry::SqlUserPrompt {
                    prompt: user_body.to_owned(),
                    socket: current,
                });
            } else {
                entries.push(CalibrationHistoryEntry::UserPrompt(user_body.to_string()));
            }
        } else if let Some(body) = raw_block.strip_prefix("<|im_start|>assistant\n[MODE: ") {
            let (mode_str, after_mode) = body.split_once("]\nPlan:")
                .context("missing settled mode and plan header")?;
            let (plan, after_think) = after_mode.split_once('\n').context("unterminated settled plan")?;
            let plan = plan.trim().to_string();
            let mode = Mode::ALL
                .into_iter()
                .find(|m| m.as_str() == mode_str)
                .ok_or_else(|| anyhow::anyhow!("unknown Mode {mode_str:?} in calibration history"))?;
            let route = mode.route_tag();
            let open_prefix = format!("{}\n", route.open_tag());
            let close_suffix = format!("\n{}", route.close_tag());
            let payload = after_think
                .strip_prefix(&open_prefix)
                .and_then(|s| s.strip_suffix(&close_suffix))
                .ok_or_else(|| anyhow::anyhow!("malformed payload tags for {mode:?} in calibration history"))?
                .to_string();
            entries.push(CalibrationHistoryEntry::AssistantTurn {
                mode,
                plan,
                payload,
            });
        } else {
            bail!("unrecognized ChatML block in calibration history: {raw_block:?}");
        }
    }
    Ok(entries)
}

pub struct RecordedRoom {
    pub(super) history: Vec<CalibrationHistoryEntry>,
    pub evidence: portia_nursery::procedural_sql::PublicRoomEvidence,
    pub(super) tool_receipts: tape::HistoryObservations,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(in crate::nursery_cmd::oracle_capture) struct IsobarForkKey {
    pub world_id: u32,
    pub projection_baseline: portia_nursery::procedural_sql::DbProjectionOp,
    pub node_id: usize,
    pub entry: evidence::CaptureEntry,
    pub family: portia_nursery::procedural_sql::ObservationForkFamily,
    pub target_sql_step: usize,
    pub target_sql: String,
    pub entry_prompt_sha256: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub(in crate::nursery_cmd::oracle_capture) struct SharedIsobarPrefix {
    pub slot_name: String,
    pub pre_obs_history: Vec<CalibrationHistoryEntry>,
    pub room_start: usize,
    pub prior_tool_obs_wires: Vec<String>,
    pub prior_observed_turns: Vec<portia_nursery::procedural_sql::EvidenceTurn>,
    pub prior_tool_receipts: tape::HistoryObservations,
}

pub struct OnPolicyOracleHarvester<'a> {
    pub(super) tokenizer: lark_bpe_proptest::TokenizerHarness,
    pub(super) mode_first: BTreeMap<u32, Mode>,
    pub(in crate::nursery_cmd) worker: Option<&'a mut dyn WorkerTransport>,
    pub wire_style: QwenTurnWireStyle,
    pub(in crate::nursery_cmd) prefix_cache: CalibrationPrefixSlotCache,
    pub evidence: DecisionEvidence,
    pub canonical_room_history: BTreeMap<usize, RecordedRoom>,
    pub(in crate::nursery_cmd::oracle_capture) isobar_prefixes: BTreeMap<IsobarForkKey, SharedIsobarPrefix>,
    pub(in crate::nursery_cmd) aux_layer: Option<usize>,
    pub(in crate::nursery_cmd) target_layer: usize,
    pub(in crate::nursery_cmd) expected_hidden_dim: usize,
    pub(in crate::nursery_cmd) max_plan_tokens: usize,
    max_thinking_tokens: Option<usize>,
    pub active_trajectory_id: u32,
    pub(super) trajectory_counts: BTreeMap<super::CalibrationTrajectoryVariant, usize>,
    pub(in crate::nursery_cmd) turn_counter: usize,
    pub(in crate::nursery_cmd) aux_pre_rows: CaptureRows,
    pub(in crate::nursery_cmd) aux_res_rows: CaptureRows,
    pub pre_rows: CaptureRows,
    pub res_rows: CaptureRows,
    pub row_trajectory_ids: Vec<u32>,
    pub groups: BTreeMap<EpistemicRuleTag, Vec<usize>>,
    pub(in crate::nursery_cmd) plan_positive_rows: BTreeMap<Mode, Vec<(usize, Option<u32>)>>,
    pub(in crate::nursery_cmd) plan_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    pub(in crate::nursery_cmd) plan_probe_post_catalog_pos: Vec<usize>,
    pub(in crate::nursery_cmd) plan_probe_post_catalog_neg: Vec<usize>,
    pub(in crate::nursery_cmd) payload_groups: BTreeMap<(Mode, CaptureBoundary, u32), Vec<(usize, u32)>>,
    pub(in crate::nursery_cmd) payload_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    pub row_banks: Vec<WireBankKey>,
    pub row_token_ids: Vec<u32>,
    pub empty_result_fork_rows: Vec<usize>,
    pub nonempty_result_fork_rows: Vec<usize>,
    pub(in crate::nursery_cmd) router_background_rows: Vec<usize>,
}

impl<'a> OnPolicyOracleHarvester<'a> {
    pub fn new_with_aux_layer(
        tokenizer: &lark_bpe_proptest::TokenizerHarness,
        worker: &'a mut dyn WorkerTransport,
        aux_layer: Option<usize>,
        target_layer: usize,
        expected_hidden_dim: usize,
        max_plan_tokens: usize,
    ) -> Result<Self> {
        let wire_style = worker.provenance().qwen_turn_wire_style();
        Self::build_internal(
            tokenizer,
            Some(worker),
            wire_style,
            aux_layer,
            target_layer,
            expected_hidden_dim,
            max_plan_tokens,
        )
    }

    pub(in crate::nursery_cmd) fn new_merge_sink(
        tokenizer: &lark_bpe_proptest::TokenizerHarness,
        aux_layer: Option<usize>,
        target_layer: usize,
        expected_hidden_dim: usize,
        max_plan_tokens: usize,
    ) -> Result<Self> {
        Self::build_internal(
            tokenizer,
            None,
            QwenTurnWireStyle::PostThinkDirect,
            aux_layer,
            target_layer,
            expected_hidden_dim,
            max_plan_tokens,
        )
    }

    #[must_use]
    pub(in crate::nursery_cmd) const fn with_wire_style(
        mut self,
        wire_style: QwenTurnWireStyle,
    ) -> Self {
        self.wire_style = wire_style;
        self
    }

    #[must_use]
    pub(in crate::nursery_cmd) const fn with_max_thinking_tokens(mut self, limit: Option<usize>) -> Self {
        self.max_thinking_tokens = limit;
        self
    }

    fn build_internal(
        tokenizer: &lark_bpe_proptest::TokenizerHarness,
        worker: Option<&'a mut dyn WorkerTransport>,
        wire_style: QwenTurnWireStyle,
        aux_layer: Option<usize>,
        target_layer: usize,
        expected_hidden_dim: usize,
        max_plan_tokens: usize,
    ) -> Result<Self> {
        let aux_clean = aux_layer.filter(|&l| l != target_layer);
        let groups = EpistemicRuleTag::ALL.into_iter().map(|r| (r, Vec::new())).collect();
        Ok(Self {
            mode_first: super::checkpoint::mode_first_tokens(tokenizer)?,
            tokenizer: tokenizer.clone(),
            worker,
            wire_style,
            prefix_cache: CalibrationPrefixSlotCache::new(),
            canonical_room_history: BTreeMap::new(),
            isobar_prefixes: BTreeMap::new(),
            evidence: DecisionEvidence::default(),
            aux_layer: aux_clean,
            target_layer,
            expected_hidden_dim,
            max_plan_tokens: max_plan_tokens.max(1),
            max_thinking_tokens: None,
            active_trajectory_id: 0,
            turn_counter: 0,
            trajectory_counts: BTreeMap::new(),
            aux_pre_rows: CaptureRows::default(),
            aux_res_rows: CaptureRows::default(),
            pre_rows: CaptureRows::default(),
            res_rows: CaptureRows::default(),
            row_trajectory_ids: Vec::new(),
            groups,
            plan_positive_rows: BTreeMap::new(),
            plan_scope_rows: BTreeMap::new(),
            plan_probe_post_catalog_pos: Vec::new(),
            plan_probe_post_catalog_neg: Vec::new(),
            payload_groups: BTreeMap::new(),
            payload_scope_rows: BTreeMap::new(),
            row_banks: Vec::new(),
            row_token_ids: Vec::new(),
            empty_result_fork_rows: Vec::new(),
            nonempty_result_fork_rows: Vec::new(),
            router_background_rows: Vec::new(),
        })
    }

    pub(super) fn push_captured_state(
        &mut self,
        layers: &portia_compiler::wire_layer::LayerMap<CapturedLayerState>,
        bank: WireBankKey,
        token_id: u32,
        context_label: &str,
    ) -> Result<usize> {
        let (pre_mlp, residual) = extract_layer_pair(
            layers,
            self.target_layer,
            self.expected_hidden_dim,
            context_label,
        )?;
        if let Some(aux_l) = self.aux_layer {
            if layers.contains_key(&LayerIndex::new(aux_l)) {
                let (aux_pre, aux_res) = extract_layer_pair(
                    layers,
                    aux_l,
                    self.expected_hidden_dim,
                    &format!("{context_label}/aux_{aux_l}"),
                )?;
                self.aux_pre_rows.push(aux_pre);
                self.aux_res_rows.push(aux_res);
            }
        }
        let idx = self.pre_rows.len();
        self.pre_rows.push(pre_mlp);
        self.res_rows.push(residual);
        self.row_trajectory_ids.push(self.active_trajectory_id);
        self.row_banks.push(bank);
        self.row_token_ids.push(token_id);
        Ok(idx)
    }

    pub fn reset_world_prefix_cache(&mut self) -> Result<()> {
        self.canonical_room_history.clear();
        self.isobar_prefixes.clear();
        let Some(w) = self.worker.as_deref_mut() else {
            return Ok(());
        };
        Ok(self.prefix_cache.reset_world_cache(w)?)
    }

    pub(in crate::nursery_cmd::oracle_capture) fn begin_isobar_sibling_tree(&mut self) {
        self.canonical_room_history.clear();
    }

    pub(in crate::nursery_cmd::oracle_capture) fn prime_isobar_prefix(
        &mut self,
        slot_name: &str,
        history: &[CalibrationHistoryEntry],
    ) -> Result<()> {
        let Some(w) = self.worker.as_deref_mut() else {
            return Ok(());
        };
        self.prefix_cache.prime_named_prefix(w, slot_name, history)?;
        Ok(())
    }

    #[cfg(feature = "test-support")]
    pub fn capture_unattached_rule_turn(
        &mut self,
        history: &[CalibrationHistoryEntry],
        rule: EpistemicRuleTag,
        payload: &str,
    ) -> Result<CalibrationHistoryEntry> {
        self.capture_rule_turn(history, rule, payload, None)
    }

    pub(in crate::nursery_cmd) fn capture_rule_turn(
        &mut self,
        history: &[CalibrationHistoryEntry],
        rule: EpistemicRuleTag,
        payload_body: &str,
        source: Option<TeacherDecision<'_>>,
    ) -> Result<CalibrationHistoryEntry> {
        let oracle_mode = rule.expected_mode::<Mode>();
        let validated_payload = validate_calibration_payload(oracle_mode, payload_body)?;
        let turn_idx = self.turn_counter;
        self.turn_counter += 1;
        let req_layers = match self.aux_layer {
            Some(aux_l) => vec![self.target_layer, aux_l],
            None => vec![self.target_layer],
        };
        let capture_req = CaptureRequest::pre_mlp_and_residual(req_layers);
        let plan_mode = CalibrationPlanMode::OnPolicy {
            decode_policy: reference_decode_policy(self.wire_style, self.max_plan_tokens, self.max_thinking_tokens),
        };
        let newline = super::checkpoint::encode_span(&self.tokenizer, "\n")?;
        let [(newline_id, _)] = newline.as_slice() else {
            bail!("effective tokenizer has no single forced plan delimiter");
        };
        let header = super::checkpoint::encode_span(&self.tokenizer, &format!(" {}]", oracle_mode.as_str()))?;
        let mut turn_tokens = portia_runtime::CalibrationTurnTokens::new(oracle_mode, header, *newline_id)?;
        if let Some(teacher)=source {
            turn_tokens=turn_tokens.observe_post_mode(teacher.legal_modes.clone());
        }
        let (_, close) = portia_core::relay::format_assistant_turn_payload_framing(
            "", oracle_mode, "", "",
        );
        let forced_payload = ForcedPayloadSpec {
            body_tokens: super::checkpoint::encode_span(&self.tokenizer, payload_body)?,
            close_tag_tokens: super::checkpoint::encode_span(&self.tokenizer, &close)?,
        };
        let worker_ref = self
            .worker
            .as_deref_mut()
            .ok_or_else(|| anyhow::anyhow!("capture_rule_turn called on workerless merge sink"))?;
        let turn_cap = drive_calibration_turn_with_prefix_cache(
            worker_ref,
            Some(&mut self.prefix_cache),
            turn_idx,
            history,
            turn_tokens,
            plan_mode,
            forced_payload,
            &capture_req,
        )
        .map_err(|error| {
            let rejected = matches!(&error, portia_runtime::RuntimeError::Calibration(
                portia_runtime::CalibrationError::RejectedThinking { .. }));
            let original = anyhow::Error::new(error);
            if let Some(teacher) = source.filter(|_| rejected) {
                original.context(teacher.rejected_thinking_site(rule))
            } else {
                original
            }
        })
        .with_context(|| format!("failed dumb-tensor calibration capture for {rule}"))?;

        let decision_tok_id = turn_cap
            .router_background
            .first()
            .map(|step| step.token_id)
            .or_else(|| turn_cap.spans[2].token_ids.first().copied())
            .context("worker did not return a forced router token")?;
        let row_idx = self.push_captured_state(
            &turn_cap.router_decision_layers,
            WireBankKey(CartridgeBank::OrientTrunk),
            decision_tok_id,
            &format!("{rule}/router_decision"),
        )?;
        let result_fork_pos = tape::DecisionTape::result_fork_offset(&turn_cap, &self.tokenizer)?;
        let finish = |harvester: &mut Self, mut turn: CalibrationTurnCapture, selector, plan_kept: &[usize]| -> Result<_> {
            if let Some(source) = source {
                let presence = match validated_payload {
                    ValidatedCalibrationPayload::Result(presence) => Some(presence),
                    ValidatedCalibrationPayload::VoidSql => None,
                };
                let rows = evidence::CapturedDecisionRows { rows: row_idx..harvester.pre_rows.len(),
                    presence, result_selector: selector, result_fork_offset: result_fork_pos,
                    plan_offsets: plan_kept.to_vec() };
                harvester.evidence.record(source, rule, rows, &harvester.mode_first, &harvester.tokenizer, &mut turn)?;
            }
            Ok(turn.into_history_entry())
        };
        if source.is_some_and(|source| !source.warranted) {
            // Preserve the observed router row and history without supervising the premature action.
            return finish(self, turn_cap, None, &[]);
        }
        self.groups.entry(rule).or_default().push(row_idx);

        for bg_step in &turn_cap.router_background {
            let bg_idx = self.push_captured_state(
                &bg_step.captured_layers,
                WireBankKey(CartridgeBank::OrientTrunk),
                bg_step.token_id,
                &format!("{rule}/router_background/{}", bg_step.token_id),
            )?;
            self.router_background_rows.push(bg_idx);
        }

        let plan_bank = WireBankKey(CartridgeBank::ModePlan(oracle_mode));
        // Row roles read the running plan prefix, so classify every row in order first and only
        // then capture the deterministic subsample. Skipped rows still advance the prefix.
        let plan_facts = turn_cap
            .plan_rows
            .iter()
            .map(|row| PlanStepFacts {
                step_index: row.step_index,
                is_close_boundary: row.is_close_boundary,
                target_token_id: row.target_token_id,
                token_piece: row.token_piece.as_str(),
            })
            .collect::<Vec<_>>();
        let plan_selection = select_plan_steps(&plan_facts, *newline_id);
        for (slot, row) in turn_cap.plan_rows.iter().enumerate() {
            if plan_selection.kept.binary_search(&slot).is_err() {
                continue;
            }
            let positive = plan_selection.positive.binary_search(&slot).is_ok();
            let interior = plan_selection.interior.binary_search(&slot).is_ok();
            let idx = self.push_captured_state(
                &row.preceding_layers,
                plan_bank,
                row.target_token_id,
                &format!("{rule}/plan_step/{}", row.step_index),
            )?;
            if oracle_mode == Mode::Probe {
                if row.step_index == 0 {
                    if matches!(
                        rule,
                        EpistemicRuleTag::R2aProbeAfterCatalog
                            | EpistemicRuleTag::R2bProbeOnJoinFollowup
                            | EpistemicRuleTag::R2cProbeSecondTableColdJoin
                    ) {
                        self.plan_probe_post_catalog_pos.push(idx);
                    } else if rule == EpistemicRuleTag::R1ProbeCatalogInitial {
                        self.plan_probe_post_catalog_neg.push(idx);
                    }
                } else if !row.is_close_boundary {
                    self.plan_probe_post_catalog_neg.push(idx);
                }
            }
            if positive {
                self.plan_scope_rows.entry(oracle_mode).or_default().insert(idx);
                let competitor = row.top_token_ids.iter().copied()
                    .chain(std::iter::once(row.sampled_token_id))
                    .find(|&id| {
                        let trie = self.tokenizer.tok_env().tok_trie();
                        (id as usize) < trie.vocab_size() && !trie.token(id).contains(&b'\n')
                    });
                self.plan_positive_rows.entry(oracle_mode).or_default().push((idx, competitor));
            } else if interior {
                self.plan_scope_rows.entry(oracle_mode).or_default().insert(idx);
            }
        }

        let mut selector = None;
        let payload_bank = WireBankKey(CartridgeBank::ModePayload(oracle_mode));
        for row in &turn_cap.payload_rows {
            let idx = self.push_captured_state(
                &row.captured_layers,
                payload_bank,
                row.target_token_id,
                &format!("{rule}/{}", row.boundary),
            )?;
            match validated_payload {
                ValidatedCalibrationPayload::VoidSql => {}
                ValidatedCalibrationPayload::Result(presence) => {
                    if Some(row.position) == result_fork_pos {
                        anyhow::ensure!(row.boundary == CaptureBoundary::Field && selector.is_none(), "Result selector must identify one physical field row");
                        let start = turn_cap.payload_tokens.start;
                        let tokens = &turn_cap.spans[3].token_ids;
                        anyhow::ensure!(tokens.get(start + row.position) == Some(&row.target_token_id),
                            "Result activation label differs from the consumed fork token");
                        selector = Some(evidence::ResultSelector {
                            result_payload_row: idx,
                            presence,
                            return_prefix_token_ids: tokens[start..start + row.position].to_vec(),
                            target_token_id: row.target_token_id,
                            unmasked_top_token_id: row.unmasked_top_token_id,
                        });
                        match presence {
                            ResultRowPresence::Empty => self.empty_result_fork_rows.push(idx),
                            ResultRowPresence::NonEmpty => {
                                self.nonempty_result_fork_rows.push(idx);
                            }
                        }
                    }
                }
            }
            self.payload_scope_rows
                .entry(oracle_mode)
                .or_default()
                .insert(idx);
            if is_compiled_structural_payload_boundary(oracle_mode, &row.boundary) {
                self.payload_groups
                    .entry((oracle_mode, row.boundary.clone(), row.target_token_id))
                    .or_default()
                    .push((idx, row.competitor_token_id));
            }
        }

        anyhow::ensure!(result_fork_pos.is_some() == selector.is_some(), "missing physical activation row at verified Result fork");
        finish(self, turn_cap, selector, &plan_selection.kept)
    }
}

/// The role-relevant facts of one ModePlan step row, in physical turn order.
pub(in crate::nursery_cmd::oracle_capture) struct PlanStepFacts<'a> {
    pub(in crate::nursery_cmd::oracle_capture) step_index: usize,
    pub(in crate::nursery_cmd::oracle_capture) is_close_boundary: bool,
    pub(in crate::nursery_cmd::oracle_capture) target_token_id: u32,
    pub(in crate::nursery_cmd::oracle_capture) token_piece: &'a str,
}

/// Slots kept for supervision and the roles each kept slot carries.
#[derive(Default)]
pub(in crate::nursery_cmd::oracle_capture) struct PlanStepSelection {
    pub(in crate::nursery_cmd::oracle_capture) kept: Vec<usize>,
    pub(in crate::nursery_cmd::oracle_capture) positive: Vec<usize>,
    pub(in crate::nursery_cmd::oracle_capture) interior: Vec<usize>,
}

/// Retain step zero, every close-boundary positive, and at most two interior negatives per turn
/// (the first and the midpoint of the `plan_scope_rows` negative candidates).
pub(in crate::nursery_cmd::oracle_capture) fn select_plan_steps(
    facts: &[PlanStepFacts<'_>],
    newline_id: u32,
) -> PlanStepSelection {
    let mut raw_plan_prefix = String::new();
    let mut positive = vec![false; facts.len()];
    let mut interior = vec![false; facts.len()];
    for (slot, row) in facts.iter().enumerate() {
        let after_sentence_punct = raw_plan_prefix
            .trim_end_matches(' ')
            .ends_with(['.', '\u{3002}', '!', '?', '\u{ff01}', '\u{ff1f}']);
        if row.is_close_boundary
            && row.target_token_id == newline_id
            && plan_ended_complete_sentence(&raw_plan_prefix)
        {
            positive[slot] = true;
        } else if !row.is_close_boundary
            && !after_sentence_punct
            && !row.token_piece.contains('\n')
        {
            interior[slot] = true;
        }
        raw_plan_prefix.push_str(row.token_piece);
    }
    let candidates = (0..facts.len()).filter(|&slot| interior[slot]).collect::<Vec<_>>();
    let first = candidates.first().copied();
    let midpoint = candidates.get(candidates.len() / 2).copied();
    let mut selection = PlanStepSelection::default();
    for slot in 0..facts.len() {
        let step_zero = facts[slot].step_index == 0;
        if !(positive[slot] || step_zero || first == Some(slot) || midpoint == Some(slot)) {
            continue;
        }
        selection.kept.push(slot);
        if positive[slot] {
            selection.positive.push(slot);
        }
        if interior[slot] {
            selection.interior.push(slot);
        }
    }
    selection
}

#[cfg(test)]
mod plan_step_selection_tests {
    use super::*;

    fn facts_of(pieces: &[&'static str], newline_slot: usize) -> Vec<PlanStepFacts<'static>> {
        pieces
            .iter()
            .enumerate()
            .map(|(slot, piece)| PlanStepFacts {
                step_index: slot,
                is_close_boundary: slot == newline_slot,
                target_token_id: if slot == newline_slot { 271 } else { 900 + slot as u32 },
                token_piece: piece,
            })
            .collect()
    }

    #[test]
    fn thirty_token_plan_turn_keeps_at_most_four_mode_plan_rows() {
        let mut pieces = vec![
            " Plan", ":", " count", " rows", " in", " the", " orders", " table", " and", " then",
            " return", " them", " for", " the", " pending", " invoices", " whose", " totals",
            " exceed", " the", " rolling", " window", " median", " plus", " one", " standard",
            " deviation", " today", ".",
        ];
        pieces.push("\n");
        assert_eq!(pieces.len(), 30);
        let facts = facts_of(&pieces, 29);
        let selection = select_plan_steps(&facts, 271);
        assert!(
            selection.kept.len() <= 4,
            "plan subsample kept {} rows: {:?}",
            selection.kept.len(),
            selection.kept
        );
        assert_eq!(selection.kept.first(), Some(&0), "step zero must survive");
        assert_eq!(
            selection.positive,
            vec![29],
            "the close-boundary positive must survive"
        );
        assert_eq!(selection.interior.len(), 2, "two interior negatives survive");
        assert!(
            selection.kept.windows(2).all(|pair| pair[0] < pair[1]),
            "kept rows stay in physical order"
        );
        for &slot in &selection.interior {
            assert!(
                !facts[slot].is_close_boundary && !facts[slot].token_piece.contains('\n'),
                "interior negative {slot} is not a plain interior token"
            );
        }
    }
}
