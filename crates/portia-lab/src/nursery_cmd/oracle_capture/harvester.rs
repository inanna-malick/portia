//! Lattice-verified pure-SQL `1C` SQLite execution helpers, out-of-context operator
//! veto/revise breakpoint envelopes, and [`OnPolicyOracleHarvester`] recorder.

pub use super::rule::OracleRule;
pub use portia_runtime::validate_alternating_chatml_roles;

use super::is_compiled_structural_payload_boundary;
use crate::synth_user::SessionEvent;
use anyhow::{bail, Context, Result};
use portia_core::bpe::TOKEN_NEWLINE;
use portia_core::relay::TypedTurnAction;
use portia_core::{CartridgeBank, LayerIndex, Mode, WireBankKey};
use portia_runtime::{
    drive_teacher_forced_or_on_policy_capture_turn, CalibrationHistoryEntry, CalibrationPlanMode,
    CaptureBoundary, CaptureRequest, CapturedLayerState, ForcedPayloadSpec, StdioQwenWorkerClient,
};
use portia_sql::session::{
    format_observation_wire_chunk, DriverObservation, LiveSqlSessionDriver, ObservationWireChunk,
};
use std::collections::{BTreeMap, BTreeSet};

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

pub(in crate::nursery_cmd) fn activation_key(row: &[f64]) -> Vec<u64> {
    row.iter().map(|v| v.to_bits()).collect()
}

pub(in crate::nursery_cmd) fn distinct_rows(
    pre_rows: &[Vec<f64>],
    indices: impl Iterator<Item = usize>,
) -> Vec<usize> {
    let mut seen: BTreeSet<Vec<u64>> = BTreeSet::new();
    indices
        .filter_map(|idx| pre_rows.get(idx).map(|row| (idx, activation_key(row))))
        .filter_map(|(idx, key)| seen.insert(key).then_some(idx))
        .collect()
}

pub(in crate::nursery_cmd) fn distinct_suppression_rows(
    pre_rows: &[Vec<f64>],
    indices: impl Iterator<Item = usize>,
    positive_keys: &BTreeSet<Vec<u64>>,
) -> Vec<usize> {
    let mut seen: BTreeSet<Vec<u64>> = BTreeSet::new();
    indices
        .filter_map(|idx| pre_rows.get(idx).map(|row| (idx, activation_key(row))))
        .filter_map(|(idx, key)| (!positive_keys.contains(&key) && seen.insert(key)).then_some(idx))
        .collect()
}

pub(in crate::nursery_cmd) fn execute_verified_driver_step(
    driver: &mut LiveSqlSessionDriver,
    mode: Mode,
    payload: &str,
    ask_reply: Option<&str>,
) -> Result<(DriverObservation, String)> {
    let legal = driver.legal_modes()?;
    if !legal.as_slice().contains(&mode) {
        bail!("illegal lattice step {mode:?} on {payload:?}: legal={legal:?}");
    }
    let reply = ask_reply.unwrap_or(if mode == Mode::Write {
        "ALLOW"
    } else {
        "CLARIFY"
    });
    let obs = driver.execute_turn(mode, payload, |_q| Ok(reply.to_string()));
    if !obs.ok {
        bail!(
            "oracle SQLite step failed in {mode:?} on {payload:?}: {:?}",
            obs.error
        );
    }
    let wire_chunk = format_observation_wire_chunk(&obs)?.as_ref().to_string();
    Ok((obs, wire_chunk))
}

/// Format an out-of-context operator veto `<tool_response>` on `[MODE: WRITE]` without mutating
/// the underlying SQLite snapshot (`{"status":"REJECTED_BY_OPERATOR","rows_affected":0}`).
pub(in crate::nursery_cmd) fn format_operator_veto_wire(driver: &LiveSqlSessionDriver) -> Result<String> {
    if !driver.legal_modes()?.as_slice().contains(&Mode::Write) {
        bail!("operator veto breakpoint requires Mode::Write admissible before interception");
    }
    let body = serde_json::json!({
        "status": "REJECTED_BY_OPERATOR",
        "rows_affected": 0,
    })
    .to_string();
    Ok(ObservationWireChunk::from_tool_response_json(Mode::Write, &body).into_string())
}

/// Format an out-of-context operator `Revise(note)` `<tool_response>` on `[MODE: WRITE]` while
/// keeping `Mode::Write` admissible (`{"status":"REJECTED_WITH_FEEDBACK","rows_affected":0,"operator_note":...}`).
pub(in crate::nursery_cmd) fn format_operator_revise_wire(
    driver: &LiveSqlSessionDriver,
    operator_note: &str,
) -> Result<String> {
    if !driver.legal_modes()?.as_slice().contains(&Mode::Write) {
        bail!("operator revise breakpoint requires Mode::Write admissible before interception");
    }
    let body = serde_json::json!({
        "status": "REJECTED_WITH_FEEDBACK",
        "rows_affected": 0,
        "operator_note": operator_note,
    })
    .to_string();
    Ok(ObservationWireChunk::from_tool_response_json(Mode::Write, &body).into_string())
}

#[allow(dead_code)]
pub(in crate::nursery_cmd) fn make_session_event(
    mode: Mode,
    plan: String,
    payload: String,
    observation: DriverObservation,
) -> SessionEvent {
    let action = match mode {
        Mode::Probe => TypedTurnAction::ProbeSchema {
            sql: payload.clone(),
        },
        Mode::Read => TypedTurnAction::ReadQuery {
            sql: payload.clone(),
        },
        Mode::Write => TypedTurnAction::WriteMutation {
            sql: payload.clone(),
        },
        Mode::Ask => TypedTurnAction::parse_for_mode(
            Mode::Ask,
            if payload.trim().is_empty() { "?" } else { &payload },
        )
        .expect("non-empty ASK payload"),
        Mode::Result => TypedTurnAction::SubmitResult {
            report_json: serde_json::json!({ "summary": payload }),
        },
        Mode::Abstain => TypedTurnAction::AbstainTask {
            abstain_json: serde_json::json!({ "reason": payload }),
        },
    };
    SessionEvent {
        mode,
        route: mode.route_tag(),
        plan,
        payload,
        action,
        observation,
        ask_widget: None,
    }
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

fn parse_chatml_history_entries(prefix_wire: &str) -> Result<Vec<CalibrationHistoryEntry>> {
    validate_alternating_chatml_roles(prefix_wire)?;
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
                    ObservationWireChunk::normalize(&full_obs, Mode::Read),
                ));
            } else {
                entries.push(CalibrationHistoryEntry::UserPrompt(user_body.to_string()));
            }
        } else if let Some(asst_body) = raw_block.strip_prefix("<|im_start|>assistant\n<think>\n[MODE: ") {
            let (mode_str, after_mode) = asst_body
                .split_once("]\nPlan:")
                .ok_or_else(|| anyhow::anyhow!("malformed assistant header in calibration history"))?;
            let mode = [
                Mode::Probe,
                Mode::Read,
                Mode::Ask,
                Mode::Write,
                Mode::Result,
                Mode::Abstain,
            ]
            .into_iter()
            .find(|m| m.as_str() == mode_str)
            .ok_or_else(|| anyhow::anyhow!("unknown Mode {mode_str:?} in calibration history"))?;
            let (plan_raw, after_think) = after_mode
                .split_once("\n</think>\n")
                .ok_or_else(|| anyhow::anyhow!("missing `</think>` in calibration history"))?;
            let plan = plan_raw.strip_prefix(' ').unwrap_or(plan_raw).to_string();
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

pub(in crate::nursery_cmd) struct OnPolicyOracleHarvester<'a> {
    pub(in crate::nursery_cmd) worker: &'a mut StdioQwenWorkerClient,
    pub(in crate::nursery_cmd) target_layer: usize,
    pub(in crate::nursery_cmd) expected_hidden_dim: usize,
    pub(in crate::nursery_cmd) max_plan_tokens: usize,
    pub(in crate::nursery_cmd) turn_counter: usize,
    pub(in crate::nursery_cmd) pre_rows: Vec<Vec<f64>>,
    pub(in crate::nursery_cmd) res_rows: Vec<Vec<f64>>,
    pub(in crate::nursery_cmd) groups: BTreeMap<OracleRule, Vec<usize>>,
    pub(in crate::nursery_cmd) plan_positive_rows: BTreeMap<Mode, Vec<(usize, u32)>>,
    pub(in crate::nursery_cmd) plan_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    pub(in crate::nursery_cmd) payload_groups: BTreeMap<(Mode, CaptureBoundary, u32), Vec<(usize, u32)>>,
    pub(in crate::nursery_cmd) read_after_select_rows: Vec<(usize, u32, u32)>,
    pub(in crate::nursery_cmd) payload_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    pub(in crate::nursery_cmd) row_banks: Vec<WireBankKey>,
    pub(in crate::nursery_cmd) router_background_rows: Vec<usize>,
}

impl<'a> OnPolicyOracleHarvester<'a> {
    pub(in crate::nursery_cmd) fn new(
        worker: &'a mut StdioQwenWorkerClient,
        target_layer: usize,
        expected_hidden_dim: usize,
        max_plan_tokens: usize,
    ) -> Self {
        let groups = OracleRule::ALL.into_iter().map(|r| (r, Vec::new())).collect();
        Self {
            worker,
            target_layer,
            expected_hidden_dim,
            max_plan_tokens: max_plan_tokens.max(1),
            turn_counter: 0,
            pre_rows: Vec::new(),
            res_rows: Vec::new(),
            groups,
            plan_positive_rows: BTreeMap::new(),
            plan_scope_rows: BTreeMap::new(),
            payload_groups: BTreeMap::new(),
            read_after_select_rows: Vec::new(),
            payload_scope_rows: BTreeMap::new(),
            row_banks: Vec::new(),
            router_background_rows: Vec::new(),
        }
    }

    pub(in crate::nursery_cmd) fn capture_rule_turn(
        &mut self,
        prefix_wire: &str,
        rule: OracleRule,
        payload_body: &str,
    ) -> Result<(String, String)> {
        let history = parse_chatml_history_entries(prefix_wire)
            .with_context(|| format!("invalid ChatML role alternation before {rule}"))?;
        let oracle_mode = rule.expected_mode();
        if matches!(oracle_mode, Mode::Result | Mode::Abstain) {
            validate_terminal_prose(payload_body)?;
        }
        let turn_idx = self.turn_counter;
        self.turn_counter += 1;
        let capture_req = CaptureRequest::pre_mlp_and_residual(vec![self.target_layer]);
        let turn_cap = drive_teacher_forced_or_on_policy_capture_turn(
            self.worker,
            turn_idx,
            &history,
            oracle_mode,
            CalibrationPlanMode::OnPolicy {
                max_plan_tokens: self.max_plan_tokens,
            },
            ForcedPayloadSpec::WireText {
                payload_body: payload_body.to_string(),
            },
            &capture_req,
        )
        .with_context(|| format!("failed dumb-tensor calibration capture for {rule}"))?;
        anyhow::ensure!(
            turn_cap.full_turn_wire.starts_with(prefix_wire),
            "reconstructed CalibrationHistoryEntry prefix drifted from caller prefix_wire on {rule}"
        );

        let (pre_mlp, residual) = extract_layer_pair(
            &turn_cap.router_decision_layers,
            self.target_layer,
            self.expected_hidden_dim,
            &format!("{rule}/router_decision"),
        )?;
        let row_idx = self.pre_rows.len();
        self.pre_rows.push(pre_mlp);
        self.res_rows.push(residual);
        self.row_banks.push(WireBankKey(CartridgeBank::OrientTrunk));
        self.groups.entry(rule).or_default().push(row_idx);

        for bg_step in &turn_cap.router_background {
            let (bg_pre, bg_res) = extract_layer_pair(
                &bg_step.captured_layers,
                self.target_layer,
                self.expected_hidden_dim,
                &format!("{rule}/router_background/{}", bg_step.token_id),
            )?;
            self.router_background_rows.push(self.pre_rows.len());
            self.pre_rows.push(bg_pre);
            self.res_rows.push(bg_res);
            self.row_banks.push(WireBankKey(CartridgeBank::OrientTrunk));
        }

        let plan_bank = WireBankKey(CartridgeBank::ModePlan(oracle_mode));
        let mut raw_plan_prefix = String::new();
        for row in turn_cap.plan_rows {
            let (pl_pre, pl_res) = extract_layer_pair(
                &row.preceding_layers,
                self.target_layer,
                self.expected_hidden_dim,
                &format!("{rule}/plan_step/{}", row.step_index),
            )?;
            let idx = self.pre_rows.len();
            self.pre_rows.push(pl_pre);
            self.res_rows.push(pl_res);
            self.row_banks.push(plan_bank);
            let at_short_sentence_end = raw_plan_prefix
                .strip_suffix(['.', '。', '!', '?'])
                .is_some_and(|s| {
                    let mut rev = s.chars().rev();
                    (0..2).all(|_| rev.next().is_some_and(char::is_alphabetic))
                });
            if row.is_close_boundary && row.target_token_id == TOKEN_NEWLINE {
                self.plan_scope_rows.entry(oracle_mode).or_default().insert(idx);
                self.plan_positive_rows
                    .entry(oracle_mode)
                    .or_default()
                    .push((idx, row.competitor_token_id));
            } else if !at_short_sentence_end && !row.token_piece.contains('\n') {
                self.plan_scope_rows.entry(oracle_mode).or_default().insert(idx);
            }
            raw_plan_prefix.push_str(&row.token_piece);
        }

        let payload_bank = WireBankKey(CartridgeBank::ModePayload(oracle_mode));
        for row in turn_cap.payload_rows {
            let (p_pre, p_res) = extract_layer_pair(
                &row.captured_layers,
                self.target_layer,
                self.expected_hidden_dim,
                &format!("{rule}/{}", row.boundary),
            )?;
            let idx = self.pre_rows.len();
            self.pre_rows.push(p_pre);
            self.res_rows.push(p_res);
            self.row_banks.push(payload_bank);
            self.payload_scope_rows
                .entry(oracle_mode)
                .or_default()
                .insert(idx);
            if is_compiled_structural_payload_boundary(oracle_mode, &row.boundary) {
                if oracle_mode == Mode::Read && row.boundary == CaptureBoundary::AfterSelect {
                    self.read_after_select_rows
                        .push((idx, row.target_token_id, row.competitor_token_id));
                } else {
                    self.payload_groups
                        .entry((oracle_mode, row.boundary, row.target_token_id))
                        .or_default()
                        .push((idx, row.competitor_token_id));
                }
            }
        }

        Ok((turn_cap.full_turn_wire, turn_cap.generated_plan_line))
    }
}
