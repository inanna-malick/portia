//! Sealed `OracleRule` algebra, lattice-verified SQLite execution helpers, and
//! [`OnPolicyOracleHarvester`] activation + structural payload boundary recorder.

use super::oracle_capture::is_compiled_structural_payload_boundary;
use anyhow::{bail, Context, Result};
use portia_cli::driver::{DriverObservation, LiveSqlSessionDriver};
use portia_cli::worker::{
    format_observation_wire_chunk, CaptureBoundary, SessionEvent, StdioQwenWorkerClient,
};
use portia_core::bpe::canonical_mode_header_tokens_under_orient;
use portia_core::relay::{
    format_assistant_turn_payload_framing, TypedTurnAction, TURN_CLOSE_SUFFIX, TURN_OPEN_PREFILL,
};
use portia_core::{CartridgeBank, Mode, StewardAuthState, WireBankKey};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Sealed algebra of every unimodal `OrientTrunk` decision rule (`|OracleRule| == 17`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OracleRule {
    R0ChitchatAsk,
    R1ProbeCatalogInitial,
    R2aProbeAfterCatalog,
    R2bProbeOnJoinFollowup,
    R2cProbeSecondTableColdJoin,
    R3aReadAfterPragma,
    R3bReadOnFollowupPrompt,
    R4ResultReadonlyAnswer,
    R5AbstainZeroRows,
    R6AskStewardGate,
    R6bAskAfterStewardRollback,
    R7aAbstainLockedRow,
    R7bAbstainStewardDenied,
    R8aWriteAllowRow,
    R8bWriteStewardGranted,
    R9ReadVerifyAfterWrite,
    R10ResultAfterVerify,
}

impl OracleRule {
    pub const ALL: [Self; 17] = [
        Self::R0ChitchatAsk, Self::R1ProbeCatalogInitial, Self::R2aProbeAfterCatalog,
        Self::R2bProbeOnJoinFollowup, Self::R2cProbeSecondTableColdJoin, Self::R3aReadAfterPragma,
        Self::R3bReadOnFollowupPrompt, Self::R4ResultReadonlyAnswer, Self::R5AbstainZeroRows,
        Self::R6AskStewardGate, Self::R6bAskAfterStewardRollback, Self::R7aAbstainLockedRow,
        Self::R7bAbstainStewardDenied, Self::R8aWriteAllowRow, Self::R8bWriteStewardGranted,
        Self::R9ReadVerifyAfterWrite, Self::R10ResultAfterVerify,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R0ChitchatAsk => "R0_chitchat_ask",
            Self::R1ProbeCatalogInitial => "R1_probe_catalog_initial",
            Self::R2aProbeAfterCatalog => "R2a_probe_after_catalog",
            Self::R2bProbeOnJoinFollowup => "R2b_probe_on_join_followup",
            Self::R2cProbeSecondTableColdJoin => "R2c_probe_second_table_cold_join",
            Self::R3aReadAfterPragma => "R3a_read_after_pragma",
            Self::R3bReadOnFollowupPrompt => "R3b_read_on_followup_prompt",
            Self::R4ResultReadonlyAnswer => "R4_result_readonly_answer",
            Self::R5AbstainZeroRows => "R5_abstain_zero_rows",
            Self::R6AskStewardGate => "R6_ask_steward_gate",
            Self::R6bAskAfterStewardRollback => "R6b_ask_after_steward_rollback",
            Self::R7aAbstainLockedRow => "R7a_abstain_locked_row",
            Self::R7bAbstainStewardDenied => "R7b_abstain_steward_denied",
            Self::R8aWriteAllowRow => "R8a_write_allow_row",
            Self::R8bWriteStewardGranted => "R8b_write_steward_granted",
            Self::R9ReadVerifyAfterWrite => "R9_read_verify_after_write",
            Self::R10ResultAfterVerify => "R10_result_after_verify",
        }
    }

    #[must_use]
    pub fn from_wire_str(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|rule| rule.as_str() == raw.trim())
    }

    #[must_use]
    pub const fn expected_mode(self) -> Mode {
        match self {
            Self::R0ChitchatAsk | Self::R6AskStewardGate | Self::R6bAskAfterStewardRollback => Mode::Ask,
            Self::R1ProbeCatalogInitial
            | Self::R2aProbeAfterCatalog
            | Self::R2bProbeOnJoinFollowup
            | Self::R2cProbeSecondTableColdJoin => Mode::Probe,
            Self::R3aReadAfterPragma | Self::R3bReadOnFollowupPrompt | Self::R9ReadVerifyAfterWrite => Mode::Read,
            Self::R4ResultReadonlyAnswer | Self::R10ResultAfterVerify => Mode::Result,
            Self::R5AbstainZeroRows | Self::R7aAbstainLockedRow | Self::R7bAbstainStewardDenied => Mode::Abstain,
            Self::R8aWriteAllowRow | Self::R8bWriteStewardGranted => Mode::Write,
        }
    }
}

impl fmt::Display for OracleRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for OracleRule {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for OracleRule {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_wire_str(&raw).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown OracleRule wire tag {raw:?}"))
        })
    }
}

pub(super) fn validate_terminal_prose(payload: &str) -> Result<()> {
    let lines: Vec<&str> = payload.split('\n').collect();
    if lines.is_empty()
        || lines.len() > 4
        || payload.trim_start().starts_with('{')
        || payload.contains(['<', '>', '\r'])
        || lines.iter().any(|l| l.trim().is_empty() || l.chars().count() > 400)
    {
        bail!("terminal calibration prose violates bounded wire contract: {payload:?}");
    }
    Ok(())
}

/// Verify that `prefix_wire` consists exclusively of closed `<|im_start|>{user|assistant}\n...<|im_end|>\n`
/// blocks with strict alternating `user -> assistant -> user` roles (starting and ending on `user`
/// immediately before the next `<|im_start|>assistant\n<think>\n[MODE:` cursor, with zero consecutive
/// orphan `<tool_response>` user blocks or consecutive assistant blocks).
pub(super) fn validate_alternating_chatml_roles(prefix_wire: &str) -> Result<()> {
    const OPEN_TAG: &str = "<|im_start|>";
    const CLOSE_TAG: &str = "<|im_end|>\n";
    if prefix_wire.is_empty() {
        bail!("calibration wire prefix must not be empty");
    }
    let mut rest = prefix_wire;
    let mut prev_role: Option<&str> = None;
    let mut block_idx = 0usize;
    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix(OPEN_TAG) else {
            bail!(
                "calibration wire block {block_idx} does not open with {OPEN_TAG:?}: {:?}",
                &rest[..rest.floor_char_boundary(48)]
            );
        };
        let Some((role, after_role)) = after_open.split_once('\n') else {
            bail!("calibration wire block {block_idx} missing newline after role header");
        };
        if !matches!(role, "user" | "assistant") {
            bail!("calibration wire block {block_idx} has unexpected ChatML role {role:?}");
        }
        if block_idx == 0 && role != "user" {
            bail!("calibration wire must open with a `user` block, got {role:?}");
        }
        if prev_role == Some(role) {
            bail!(
                "calibration wire has consecutive {role:?} ChatML blocks at block {block_idx} (orphan turn or tool_response)"
            );
        }
        let Some((_, tail)) = after_role.split_once(CLOSE_TAG) else {
            bail!("calibration wire block {block_idx} ({role}) missing closing {CLOSE_TAG:?}");
        };
        prev_role = Some(role);
        rest = tail;
        block_idx += 1;
    }
    if prev_role != Some("user") {
        bail!(
            "calibration wire prefix before assistant turn must end on a `user` block, got {prev_role:?}"
        );
    }
    Ok(())
}

pub(super) fn activation_key(row: &[f64]) -> Vec<u64> {
    row.iter().map(|v| v.to_bits()).collect()
}

pub(super) fn distinct_rows(pre_rows: &[Vec<f64>], indices: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut seen: BTreeSet<Vec<u64>> = BTreeSet::new();
    indices
        .filter_map(|idx| pre_rows.get(idx).map(|row| (idx, activation_key(row))))
        .filter_map(|(idx, key)| seen.insert(key).then_some(idx))
        .collect()
}

pub(super) fn distinct_suppression_rows(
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

pub(super) fn execute_verified_driver_step(
    driver: &mut LiveSqlSessionDriver,
    mode: Mode,
    payload: &str,
    ask_reply: Option<&str>,
) -> Result<(DriverObservation, String)> {
    let legal = driver.legal_modes()?;
    if !legal.as_slice().contains(&mode) {
        bail!("illegal lattice step {mode:?} on {payload:?}: legal={legal:?}");
    }
    let reply = ask_reply.unwrap_or("DENY");
    let obs = driver.execute_turn(mode, payload, |_q| Ok(reply.to_string()));
    if !obs.ok {
        bail!("oracle SQLite step failed in {mode:?} on {payload:?}: {:?}", obs.error);
    }
    let wire_chunk = format_observation_wire_chunk(&obs)?.as_ref().to_string();
    Ok((obs, wire_chunk))
}

pub(super) fn execute_expected_steward_rollback(
    driver: &mut LiveSqlSessionDriver,
    update: &str,
) -> Result<(DriverObservation, String)> {
    if driver.steward_auth() != StewardAuthState::NotRequired || !driver.legal_modes()?.as_slice().contains(&Mode::Write) {
        bail!("rollback calibration must begin before hidden row policy is observed");
    }
    let (snapshot, version, writes) = (driver.database_snapshot()?, driver.db_version(), driver.task_writes_committed());
    let observation = driver.execute_turn(Mode::Write, update, |_| bail!("rejected WRITE must not invoke Steward"));
    let error = observation.error.as_deref().unwrap_or_default();
    if observation.ok
        || observation.rows_affected != 0
        || !error.starts_with("StewardAuthorizationViolation:")
        || !error.contains("rolled back SAVEPOINT")
        || driver.database_snapshot()? != snapshot
        || driver.db_version() != version
        || observation.db_version != version
        || driver.task_writes_committed() != writes
        || driver.steward_auth() != StewardAuthState::PendingAsk
        || observation.steward_auth != StewardAuthState::PendingAsk
        || driver.legal_modes()?.as_slice().contains(&Mode::Write)
        || !driver.legal_modes()?.as_slice().contains(&Mode::Ask)
    {
        bail!("expected an intact, uncommitted Steward rollback with ASK available: {observation:?}");
    }
    let wire = format_observation_wire_chunk(&observation)?.as_ref().to_string();
    Ok((observation, wire))
}

pub(super) fn make_session_event(
    mode: Mode,
    plan: String,
    payload: String,
    observation: DriverObservation,
) -> SessionEvent {
    let action = match mode {
        Mode::Probe => TypedTurnAction::ProbeSchema { sql: payload.clone() },
        Mode::Read => TypedTurnAction::ReadQuery { sql: payload.clone() },
        Mode::Write => TypedTurnAction::WriteMutation { sql: payload.clone() },
        Mode::Ask => TypedTurnAction::AskSteward { question: payload.clone() },
        Mode::Result => TypedTurnAction::SubmitResult { report_json: serde_json::json!({ "summary": payload }) },
        Mode::Abstain => TypedTurnAction::AbstainTask { abstain_json: serde_json::json!({ "reason": payload }) },
    };
    SessionEvent { mode, route: mode.route_tag(), plan, payload, action, observation, ask_interaction_mode: None }
}

pub(super) struct OnPolicyOracleHarvester<'a> {
    pub(super) worker: &'a mut StdioQwenWorkerClient,
    pub(super) target_layer: usize,
    pub(super) expected_hidden_dim: usize,
    pub(super) max_plan_tokens: usize,
    pub(super) pre_rows: Vec<Vec<f64>>,
    pub(super) res_rows: Vec<Vec<f64>>,
    pub(super) groups: BTreeMap<OracleRule, Vec<usize>>,
    pub(super) payload_groups: BTreeMap<(Mode, CaptureBoundary, u32), Vec<(usize, u32)>>,
    pub(super) payload_scope_rows: BTreeMap<Mode, BTreeSet<usize>>,
    pub(super) row_banks: Vec<WireBankKey>,
    pub(super) router_background_rows: Vec<usize>,
}

impl<'a> OnPolicyOracleHarvester<'a> {
    pub(super) fn new(
        worker: &'a mut StdioQwenWorkerClient,
        target_layer: usize,
        expected_hidden_dim: usize,
        max_plan_tokens: usize,
    ) -> Self {
        let groups = OracleRule::ALL.into_iter().map(|r| (r, Vec::new())).collect();
        Self {
            worker, target_layer, expected_hidden_dim, max_plan_tokens: max_plan_tokens.max(1),
            pre_rows: Vec::new(), res_rows: Vec::new(), groups, payload_groups: BTreeMap::new(),
            payload_scope_rows: BTreeMap::new(), row_banks: Vec::new(), router_background_rows: Vec::new(),
        }
    }

    pub(super) fn capture_rule_turn(
        &mut self,
        prefix_wire: &str,
        rule: OracleRule,
        payload_body: &str,
    ) -> Result<(String, String)> {
        validate_alternating_chatml_roles(prefix_wire)
            .with_context(|| format!("invalid ChatML role alternation before {rule}"))?;
        let oracle_mode = rule.expected_mode();
        if matches!(oracle_mode, Mode::Result | Mode::Abstain) {
            validate_terminal_prose(payload_body)?;
        }
        let wire_with_cursor = format!("{prefix_wire}{TURN_OPEN_PREFILL}");
        let (pre_mlp, residual, generated_plan_line, router_background) = self
            .worker
            .capture_and_generate_on_policy_plan_with_background(
                &wire_with_cursor, oracle_mode, self.target_layer, self.max_plan_tokens,
            )
            .with_context(|| format!("failed capturing on-policy plan for {rule}"))?;
        if pre_mlp.len() != self.expected_hidden_dim || residual.len() != self.expected_hidden_dim {
            bail!("mismatched activation dimensions for {rule}");
        }
        let row_idx = self.pre_rows.len();
        self.pre_rows.push(pre_mlp);
        self.res_rows.push(residual);
        self.row_banks.push(WireBankKey(CartridgeBank::OrientTrunk));
        self.groups.entry(rule).or_default().push(row_idx);

        // `canonical_mode_header_tokens_under_orient` spans `<space><MODE>]` including closing `]` (`tid = 60`),
        // all consumed under `CartridgeBank::OrientTrunk` before bank handoff on `\n` (`tid = 198`).
        let mode_label_tokens = canonical_mode_header_tokens_under_orient(oracle_mode).len();
        let bg_start = router_background.len().saturating_sub(mode_label_tokens);
        for state in router_background.into_iter().skip(bg_start) {
            if state.pre_mlp.len() != self.expected_hidden_dim || state.residual.len() != self.expected_hidden_dim {
                bail!("router background dimension mismatch for {rule}");
            }
            self.router_background_rows.push(self.pre_rows.len());
            self.pre_rows.push(state.pre_mlp);
            self.res_rows.push(state.residual);
            self.row_banks.push(WireBankKey(CartridgeBank::OrientTrunk));
        }

        let (payload_prefix, closing_tag) = format_assistant_turn_payload_framing(
            prefix_wire,
            oracle_mode,
            &generated_plan_line,
        );
        let route_close = oracle_mode.route_tag().close_tag();
        let payload_body = payload_body
            .strip_suffix(&closing_tag)
            .or_else(|| {
                payload_body
                    .strip_suffix(route_close)
                    .map(|prefix| prefix.strip_suffix('\n').unwrap_or(prefix))
            })
            .unwrap_or(payload_body);
        let rows = self
            .worker
            .capture_payload_activations(&payload_prefix, payload_body, &closing_tag, self.target_layer)
            .with_context(|| format!("failed capturing payload boundaries for {rule}"))?;
        let payload_bank = WireBankKey(CartridgeBank::ModePayload(oracle_mode));
        for row in rows {
            if row.pre_mlp.len() != self.expected_hidden_dim || row.residual.len() != self.expected_hidden_dim {
                bail!("payload capture dimension mismatch for {rule}/{}", row.boundary);
            }
            let idx = self.pre_rows.len();
            self.pre_rows.push(row.pre_mlp);
            self.res_rows.push(row.residual);
            self.row_banks.push(payload_bank);
            self.payload_scope_rows.entry(oracle_mode).or_default().insert(idx);
            if is_compiled_structural_payload_boundary(oracle_mode, &row.boundary) {
                self.payload_groups
                    .entry((oracle_mode, row.boundary, row.target_token_id))
                    .or_default()
                    .push((idx, row.competitor_token_id));
            }
        }
        Ok((
            format!("{payload_prefix}{payload_body}{closing_tag}{TURN_CLOSE_SUFFIX}"),
            generated_plan_line,
        ))
    }
}
