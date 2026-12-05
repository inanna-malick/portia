//! Retained self-contained [`ForensicFailurePacket`] construction, `<= 512`-char head+tail
//! abort payload previews, reference vs. actual `TableDiff` extraction, and `--failures-jsonl` output.

use super::ProceduralTreeRunConfig;
use crate::synth_user::OpenAiCoronerDiagnosis;
use anyhow::{Context, Result};
use portia_core::{CoreProtocolError, Mode};
use portia_nursery::procedural_sql::{
    execute_statement, FrozenRoom, TypedDbSnapshot, NodeOracleSpec,
    ScenarioBranchNode, ScenarioOutcomeStatus, TableDiff, WriteApprovalPolicy,
};
use portia_runtime::SessionRunError;
use serde::{Deserialize, Serialize};
use std::io::Write as _;
use std::path::Path;

/// Maximum character budget for `offending_payload_preview` on mid-turn aborts.
pub const MAX_ABORT_PREVIEW_CHARS: usize = 512;

/// Slice `text` to at most `max_chars` Unicode scalar values, preserving both the leading prefix
/// and trailing loop tail when `text` exceeds `max_chars`.
#[must_use]
pub fn head_tail_preview(text: &str, max_chars: usize) -> String {
    let budget = max_chars.max(32);
    let total = text.chars().count();
    if total <= budget {
        return text.to_string();
    }
    let marker_reserve = 32usize;
    let keep = budget.saturating_sub(marker_reserve).max(16);
    let head_len = keep / 2;
    let tail_len = keep - head_len;
    let omitted = total.saturating_sub(head_len + tail_len);
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total - tail_len).collect();
    let candidate = format!("{head} ... [{omitted} chars] ... {tail}");
    if candidate.chars().count() <= budget {
        candidate
    } else {
        candidate.chars().take(budget).collect()
    }
}

/// Concise summary of an ancestor wave (`0..depth`) leading into a failed `depth > 0` branch node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AncestorWaveSummary {
    pub node_id: usize,
    pub depth: usize,
    pub user_prompt: String,
    pub committed_sql: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_mode: Option<Mode>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub terminal_payload: String,
}

/// Full per-turn forensic record inside [`ForensicFailurePacket`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForensicTurnRecord {
    pub turn_index: usize,
    pub plan: String,
    pub action: portia_nursery::procedural_sql::ObservedTurnStep,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_error: Option<String>,
}

/// Closed taxonomy of mid-turn session or protocol aborts (`0` error-message substring sniffing).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AbortKind {
    TokenBudgetExceeded { phase: String },
    RepeatedTurn,
    Cancelled { phase: String },
    BoundaryViolation,
    InvalidModeLabel,
    SinglePenViolation,
    IllegalModeForState { mode: Mode },
    SessionAbort,
}

/// Structured mid-turn abort diagnostic (`TokenBudgetExceeded`, `RepeatedTurn`, `BoundaryViolation`,
/// or worker/parse failure) carrying a bounded `<= 512`-char head+tail preview of the offending span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidTurnAbortDiagnostic {
    pub abort_kind: AbortKind,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_flight_mode: Option<Mode>,
    pub offending_payload_preview: String,
}

/// Self-contained failure artifact retained whenever any explored branch node fails or aborts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForensicFailurePacket {
    pub episode_index: usize,
    pub tree_id: String,
    pub node_id: usize,
    pub parent_node_id: Option<usize>,
    pub depth: usize,
    pub seed: u64,
    pub schema_traits: String,
    pub table_count: usize,
    pub columns_per_table: usize,
    pub language: portia_nursery::procedural_sql::ScenarioLanguage,
    pub task_kind: portia_nursery::procedural_sql::BranchTaskKind,
    pub read_only: bool,
    pub operator_policy: WriteApprovalPolicy,
    pub replay_command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_intent: Option<String>,
    pub user_prompt: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ancestor_waves: Vec<AncestorWaveSummary>,
    pub ddl_sql: String,
    pub turns: Vec<ForensicTurnRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abort_diagnostic: Option<MidTurnAbortDiagnostic>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coroner_diagnosis: Option<OpenAiCoronerDiagnosis>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_c_diagnosis: Option<super::ClaimCDiagnosis>,
    pub reference_sql: Vec<String>,
    pub expected_status: ScenarioOutcomeStatus,
    pub observed_status: ScenarioOutcomeStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub table_diff: Vec<TableDiff>,
    pub failure: portia_nursery::procedural_sql::OracleFailure,
}

/// Live streaming tracker capturing the in-flight `(mode, plan, payload)` before a mid-turn abort.
#[derive(Debug, Clone, Default)]
pub(in crate::nursery_cmd) struct InFlightTurnTracker {
    pub(in crate::nursery_cmd) mode: Option<Mode>,
    pub(in crate::nursery_cmd) plan: String,
    pub(in crate::nursery_cmd) payload: String,
}

impl InFlightTurnTracker {
    pub(in crate::nursery_cmd) fn clear_for_new_turn(&mut self) {
        self.mode = None;
        self.plan.clear();
        self.payload.clear();
    }
}

pub(in crate::nursery_cmd) fn build_abort_diagnostic(
    err: &anyhow::Error,
    tracker: &InFlightTurnTracker,
) -> MidTurnAbortDiagnostic {
    if let Some(run_err) = err.chain().find_map(|c| c.downcast_ref::<SessionRunError>()) {
        return match run_err {
            SessionRunError::TokenBudgetExceeded {
                partial_text,
                phase_at_exhaustion,
                ..
            } => {
                let raw = if !tracker.payload.is_empty() {
                    tracker.payload.as_str()
                } else if !tracker.plan.is_empty() {
                    tracker.plan.as_str()
                } else {
                    partial_text.as_str()
                };
                MidTurnAbortDiagnostic {
                    abort_kind: AbortKind::TokenBudgetExceeded {
                        phase: phase_at_exhaustion.clone(),
                    },
                    message: run_err.to_string(),
                    in_flight_mode: tracker.mode,
                    offending_payload_preview: head_tail_preview(raw, MAX_ABORT_PREVIEW_CHARS),
                }
            }
            SessionRunError::RepeatedTurn { mode, payload, .. } => MidTurnAbortDiagnostic {
                abort_kind: AbortKind::RepeatedTurn,
                message: run_err.to_string(),
                in_flight_mode: Some(*mode),
                offending_payload_preview: head_tail_preview(payload, MAX_ABORT_PREVIEW_CHARS),
            },
            SessionRunError::RepeatedExoTurn { payload, .. } => MidTurnAbortDiagnostic {
                abort_kind: AbortKind::RepeatedTurn,
                message: run_err.to_string(),
                in_flight_mode: tracker.mode,
                offending_payload_preview: head_tail_preview(payload, MAX_ABORT_PREVIEW_CHARS),
            },
            SessionRunError::Cancelled {
                phase_at_cancel, ..
            } => MidTurnAbortDiagnostic {
                abort_kind: AbortKind::Cancelled {
                    phase: phase_at_cancel.clone(),
                },
                message: run_err.to_string(),
                in_flight_mode: tracker.mode,
                offending_payload_preview: head_tail_preview(
                    &tracker.payload,
                    MAX_ABORT_PREVIEW_CHARS,
                ),
            },
        };
    }

    let abort_kind = if let Some(proto_err) = err
        .chain()
        .find_map(|c| c.downcast_ref::<CoreProtocolError>())
    {
        match proto_err {
            CoreProtocolError::BoundaryViolation(_) => AbortKind::BoundaryViolation,
            CoreProtocolError::InvalidModeLabel(_) => AbortKind::InvalidModeLabel,
            CoreProtocolError::SinglePenViolation { .. } => AbortKind::SinglePenViolation,
            CoreProtocolError::IllegalModeForState { mode, .. } => {
                AbortKind::IllegalModeForState { mode: *mode }
            }
        }
    } else {
        AbortKind::SessionAbort
    };

    let full_msg = format!("{err:#}");
    let candidate = if !tracker.payload.is_empty() {
        tracker.payload.as_str()
    } else if !tracker.plan.is_empty() {
        tracker.plan.as_str()
    } else {
        full_msg.as_str()
    };
    MidTurnAbortDiagnostic {
        abort_kind,
        message: full_msg.clone(),
        in_flight_mode: tracker.mode,
        offending_payload_preview: head_tail_preview(candidate, MAX_ABORT_PREVIEW_CHARS),
    }
}

pub(super) fn extract_reference_sql(node: &ScenarioBranchNode) -> Vec<String> {
    match &node.oracle {
        NodeOracleSpec::ReadQuery { reference_sql, .. } => vec![reference_sql.clone()],
        NodeOracleSpec::CommitWrite {
            causal_probe_sql,
            committed_sql,
            verify_read_sql,
            ..
        } => vec![
            causal_probe_sql.clone(),
            committed_sql.clone(),
            verify_read_sql.clone(),
        ],
        NodeOracleSpec::OperatorVetoAbstain {
            causal_probe_sql,
            proposed_write_sql,
        } => vec![causal_probe_sql.clone(), proposed_write_sql.clone()],
        NodeOracleSpec::PolicyHold { evidence_sql, .. } => vec![evidence_sql.clone()],
        NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql,
            ..
        } => vec![diagnostic_probe_sql.clone()],
        NodeOracleSpec::ChitchatAsk => Vec::new(),
    }
}

pub(super) fn compute_expected_vs_actual_diff(
    node: &ScenarioBranchNode, pre: &FrozenRoom, post: &FrozenRoom,
) -> Vec<TableDiff> {
    let Ok(actual_snap) = post.open().and_then(|db| TypedDbSnapshot::capture(&db)) else {
        return Vec::new();
    };
    let Ok(room) = pre.fork() else { return Vec::new() };
    let Ok(ref_conn) = room.open() else { return Vec::new() };
    if let NodeOracleSpec::CommitWrite { committed_sql, .. } = &node.oracle {
        if execute_statement(&ref_conn, committed_sql).is_err() {
            return Vec::new();
        }
    }
    let Ok(expected_snap) = TypedDbSnapshot::capture(&ref_conn) else {
        return Vec::new();
    };
    expected_snap.diff(&actual_snap).tables
}

pub(super) fn format_replay_command(
    cfg: &ProceduralTreeRunConfig,
    episode_index: usize,
    node_id: usize,
) -> String {
    let mut cmd = if let Some(ref bank_path) = cfg.load_bank_path {
        format!(
            "portia-lab nursery --load-bank-json {:?} --only-episode {episode_index} --only-node {node_id}",
            bank_path
        )
    } else if let Some(act) = cfg.act_filter {
        format!(
            "portia-lab nursery --seed {} --act {} --only-episode {episode_index} --only-node {node_id}",
            cfg.seed,
            act.as_cli_slug()
        )
    } else {
        format!(
            "portia-lab nursery --seed {} --only-episode {episode_index} --only-node {node_id} --branch-factor {} --user-turns {}",
            cfg.seed, cfg.branch_factor, cfg.max_depth
        )
    };
    if cfg.dialect == portia_nursery::procedural_sql::NurseryDialect::Postgres {
        cmd.push_str(" --dialect postgres");
    }
    if cfg.load_bank_path.is_some() {
        if let Some(act) = cfg.act_filter {
            cmd.push_str(&format!(" --act {}", act.as_cli_slug()));
        }
    }
    if cfg.self_check {
        cmd.push_str(" --self-check");
    } else {
        if cfg.decode_preset == super::NurseryDecodePreset::WindTunnelRapid {
            cmd.push_str(" --decode-preset wind-tunnel-rapid");
        }
        if let Some(policy) = cfg.thinking_budget_policy {
            let value = match policy {
                portia_runtime::ThinkingBudgetPolicy::AbortOnBudget => "abort-on-budget",
                portia_runtime::ThinkingBudgetPolicy::ForceCloseAtBudget => "force-close-at-budget",
            };
            cmd.push_str(&format!(" --thinking-budget-policy {value}"));
        }
        cmd.push_str(&format!(" --model {:?}", cfg.model));
        if let Some(cart) = cfg.cartridge.cli_arg() {
            cmd.push_str(&format!(" --cartridge {:?}", cart));
        }
    }
    if cfg.load_bank_path.is_none() && cfg.act_filter.is_none() {
        if let Some(band) = cfg.scale_band {
            cmd.push_str(&format!(
                " --scale-band {}",
                crate::nursery_cmd::format_scale_band_cli_slug(band)
            ));
        }
    }
    if cfg.channel.is_subagent() {
        cmd.push_str(" --channel subagent");
    }
    if cfg.blind_schema {
        cmd.push_str(" --blind-schema");
    }
    if cfg.rewriter.is_some() {
        cmd.push_str(" --synth-user luna");
    }
    cmd
}

pub(super) fn write_failures_jsonl(path: &Path, packets: &[ForensicFailurePacket]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating parent directory for {path:?}"))?;
    }
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed creating failures JSONL {path:?}"))?;
    let mut writer = std::io::BufWriter::new(file);
    for pkt in packets {
        serde_json::to_writer(&mut writer, pkt)
            .context("failed serializing ForensicFailurePacket to JSONL")?;
        writer
            .write_all(b"\n")
            .context("failed writing newline to failures JSONL")?;
    }
    writer.flush().context("failed flushing failures JSONL")
}

/// An independent finding can coexist with any final agent verdict.
#[derive(Serialize)]
pub struct SpecDefectPacket<'a> {
    pub bank_content_sha256: &'a str,
    pub bank_partition: portia_nursery::WorldPartition,
    pub seed: u64,
    pub model_id: &'a str,
    pub cartridge_sha256: Option<&'a str>,
    pub episode_index: usize,
    pub lineage: super::LineageContinuity,
    pub verdict: &'a portia_nursery::procedural_sql::NodeEvalVerdict,
    pub review: &'a super::spec_defect::SpecDefectReview,
}

impl super::ProceduralTreeSweepReport {
    pub fn write_spec_defects_jsonl(&self, path: &Path) -> Result<()> {
        use std::collections::BTreeMap;
        let identity = self.bank_identity.as_ref().context("archived report lacks spec-defect bank binding")?;
        let mut packets = BTreeMap::new();
        for room in self.episodes.iter().flat_map(|ep| &ep.nodes) {
            for review in room.spec_reviews.iter().filter(|review| review.is_confirmed()) {
                anyhow::ensure!(review.evidence.bank_content_sha256.as_ref() == Some(&identity.bank_content_sha256)
                    && review.evidence.tree_id == room.tree_id && review.evidence.node_id == room.node_id,
                    "spec defect does not match its room or bank");
                let index = review.ask_turn_index();
                let ask = room.turns.get(index).context("spec finding has no recorded Ask")?;
                anyhow::ensure!(matches!(&ask.action, portia_nursery::procedural_sql::ObservedTurnStep::Ask {
                    question, resolution: portia_nursery::procedural_sql::AskResolution::OperatorClarified,
                } if portia_sql::format_ask_payload_for_display(question) == review.evidence.question)
                    && matches!(portia_sql::session::parse_sql_tool_response_wire(&ask.observation),
                        Ok(portia_sql::session::ParsedSqlToolResponse::AskClarified { clarification })
                        if clarification == review.evidence.operator_reply),
                    "spec finding does not match the recorded Ask and reply");
                anyhow::ensure!(room.user_prompt == review.evidence.user_prompt
                    && room.inherited_history == review.evidence.prior_rooms
                    && room.turns[..index].iter().map(super::CompactNodeTranscriptTurn::evidence)
                        .eq(review.evidence.prefix.iter().cloned()),
                    "spec finding does not match its visible context");
                let mut checked = super::spec_defect::SpecDefectReview::prepare(
                    review.evidence.clone(), review.basis.clone())?;
                checked.adjudicate(Some(review), false)?;
                anyhow::ensure!(&checked == review, "spec finding has an invalid decision or evidence digest");
                let key = (&room.tree_id, room.node_id, index);
                let packet = SpecDefectPacket {
                    bank_content_sha256: &identity.bank_content_sha256,
                    bank_partition: identity.bank_partition, seed: self.seed, model_id: &self.model_id,
                    cartridge_sha256: self.cartridge_sha256.as_deref(), episode_index: room.episode_index,
                    lineage: room.lineage, verdict: &room.verdict, review,
                };
                let bytes = serde_json::to_vec(&packet)?;
                if let Some(previous) = packets.insert(key, bytes.clone()) {
                    anyhow::ensure!(previous == bytes, "conflicting spec defect receipts at the same coordinate");
                }
            }
        }
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir)?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        for packet in packets.values() {
            tmp.write_all(packet)?;
            tmp.write_all(b"\n")?;
        }
        tmp.flush()?;
        tmp.persist(path).context("publishing spec defect packets")?;
        Ok(())
    }
}
