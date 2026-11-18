//! Interactive `UnifiedRustAstScenarioSession` state machine driving `CleanroomRustHyloSpec`
//! episodes across `Mode::Probe`, `Mode::Read`, `Mode::Ask`, `Mode::Write`, `Mode::Result`,
//! and `Mode::Abstain`.

pub(super) mod affordances;
mod write;

use std::collections::BTreeSet;

use portia_core::{CoreProtocolError, Mode};
use serde::{Deserialize, Serialize};

use crate::nursery_scenario::{
    CleanroomRustHyloSpec, HyloCartridgePhase, RustHyloPipelineStage, ScenarioEpisodeSummary,
    ScenarioWipeoutDiagnosis,
};

use super::cst_extract::{
    extract_rust_todo_holes, format_rust_ast_outline, slice_rust_fn_window,
    verify_balanced_rust_delimiters,
};
use super::grammar::RustAstHoleGrammarCartridge;

/// Sealed per-turn outcome status eliminating `(ok: true, error_message: Some(_))` and
/// `(ok: false, error_message: None)` state desynchronization (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RustAstTurnStatus {
    Ok,
    Failed { error_message: String },
}

impl RustAstTurnStatus {
    #[inline]
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    #[inline]
    #[must_use]
    pub fn error_message(&self) -> Option<&str> {
        match self {
            Self::Ok => None,
            Self::Failed { error_message } => Some(error_message.as_str()),
        }
    }
}

/// Per-turn step outcome returned by [`UnifiedRustAstScenarioSession::step_turn`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustAstTurnOutcome {
    pub turn_index: usize,
    pub mode: Mode,
    pub status: RustAstTurnStatus,
    pub active_pipeline_stage: RustHyloPipelineStage,
    pub tool_response: Option<String>,
    pub remaining_todo_holes: usize,
    pub response_bytes: usize,
    pub estimated_bpe_tokens: usize,
    pub turn_wipeout_diagnoses: Vec<ScenarioWipeoutDiagnosis>,
    pub episode_summary: Option<ScenarioEpisodeSummary>,
}

impl RustAstTurnOutcome {
    #[inline]
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        self.status.is_ok()
    }

    #[inline]
    #[must_use]
    pub fn error_message(&self) -> Option<&str> {
        self.status.error_message()
    }

    /// Transition this turn outcome to [`RustAstTurnStatus::Failed`] and keep any attached
    /// [`ScenarioEpisodeSummary`] synchronized (`cleared = false`).
    pub fn fail_with(&mut self, error_message: impl Into<String>) {
        self.status = RustAstTurnStatus::Failed {
            error_message: error_message.into(),
        };
        if let Some(summary) = &mut self.episode_summary {
            summary.cleared = false;
        }
    }
}

/// Interactive step-by-step coalgebra driving a [`CleanroomRustHyloSpec`] across `Mode::Probe`,
/// `Mode::Read`, `Mode::Ask`, `Mode::Write`, `Mode::Result`, and `Mode::Abstain`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnifiedRustAstScenarioSession {
    pub spec: CleanroomRustHyloSpec,
    pub current_source: String,
    pub turn_index: usize,
    pub pipeline_stage_cursor: usize,
    pub probed_ast_outline: bool,
    pub inspected_fn_holes: BTreeSet<String>,
    pub filled_fn_holes: BTreeSet<String>,
    pub approved_crates: BTreeSet<String>,
    pub asked_clarification: bool,
    pub requested_ecosystem_crate: bool,
    pub reviewed_scaffold_before_fanout: bool,
    pub scaffold_ast_valid: bool,
    pub cumulative_response_bytes: usize,
    pub cumulative_estimated_bpe_tokens: usize,
    pub wipeout_diagnoses: Vec<ScenarioWipeoutDiagnosis>,
}

/// Alias for [`UnifiedRustAstScenarioSession`].
pub type RustAstHyloSession = UnifiedRustAstScenarioSession;

impl UnifiedRustAstScenarioSession {
    /// Create a new interactive [`UnifiedRustAstScenarioSession`] from a [`CleanroomRustHyloSpec`].
    pub fn new(spec: CleanroomRustHyloSpec) -> Result<Self, CoreProtocolError> {
        verify_balanced_rust_delimiters(&spec.ast_valid_token_zero_skeleton)?;
        let current_source = spec.ast_valid_token_zero_skeleton.clone();
        Ok(Self {
            spec,
            current_source,
            turn_index: 0,
            pipeline_stage_cursor: 0,
            probed_ast_outline: false,
            inspected_fn_holes: BTreeSet::new(),
            filled_fn_holes: BTreeSet::new(),
            approved_crates: BTreeSet::new(),
            asked_clarification: false,
            requested_ecosystem_crate: false,
            reviewed_scaffold_before_fanout: false,
            scaffold_ast_valid: true,
            cumulative_response_bytes: 0,
            cumulative_estimated_bpe_tokens: 0,
            wipeout_diagnoses: Vec::new(),
        })
    }

    /// Return the currently active [`RustHyloPipelineStage`] in the $2 \times 2$ Cartridge Matrix schedule.
    pub fn active_pipeline_stage(&self) -> RustHyloPipelineStage {
        self.spec
            .pipeline_schedule
            .get(self.pipeline_stage_cursor)
            .copied()
            .unwrap_or(RustHyloPipelineStage::OctoMerge {
                merged_hole_count: self.spec.todo_holes.len(),
            })
    }

    /// Return the live [`RustAstHoleGrammarCartridge`] for the remaining `todo!("...")` holes
    /// in `self.current_source` and any approved ecosystem crate.
    pub fn hole_grammar_cartridge(&self) -> RustAstHoleGrammarCartridge {
        let hole_fn_names = extract_rust_todo_holes(&self.current_source)
            .map(|holes| holes.into_iter().map(|h| h.fn_name).collect())
            .unwrap_or_else(|_| {
                self.spec
                    .todo_holes
                    .iter()
                    .map(|h| h.fn_name.clone())
                    .collect()
            });
        let approved_crate_name = self.approved_crates.iter().next().cloned();
        RustAstHoleGrammarCartridge {
            hole_fn_names,
            approved_crate_name,
        }
    }

    /// Execute one interactive OODA turn (`Probe`, `Read`, `Ask`, `Write`, `Result`, `Abstain`).
    pub fn step_turn(&mut self, mode: Mode, payload: &str) -> RustAstTurnOutcome {
        let turn_index = self.turn_index;
        self.turn_index += 1;
        let mut turn_diags = Vec::new();
        let mut tool_response = None;
        let mut error_message = None;
        let mut episode_summary = None;

        match mode {
            Mode::Probe => {
                match format_rust_ast_outline(&self.spec.module_name, &self.current_source) {
                    Ok(outline) => {
                        self.probed_ast_outline = true;
                        if self.pipeline_stage_cursor == 0 {
                            self.pipeline_stage_cursor = 1;
                        }
                        tool_response = Some(outline);
                    }
                    Err(err) => {
                        self.scaffold_ast_valid = false;
                        let detail = err.to_string();
                        self.record_diagnosis(
                            &mut turn_diags,
                            ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                                detail: detail.clone(),
                            },
                        );
                        error_message = Some(detail);
                    }
                }
            }
            Mode::Read => {
                let target_fn = payload
                    .trim()
                    .strip_prefix("fn ")
                    .unwrap_or(payload.trim())
                    .trim_matches('`')
                    .trim();
                match slice_rust_fn_window(&self.current_source, target_fn) {
                    Ok(window) => {
                        self.inspected_fn_holes.insert(target_fn.to_string());
                        if matches!(
                            self.active_pipeline_stage(),
                            RustHyloPipelineStage::CartridgeCell {
                                phase: HyloCartridgePhase::Scaffold,
                                ..
                            }
                        ) {
                            self.pipeline_stage_cursor =
                                2.min(self.spec.pipeline_schedule.len() - 1);
                        }
                        tool_response = Some(window);
                    }
                    Err(err) => {
                        error_message = Some(err.to_string());
                    }
                }
            }
            Mode::Ask => {
                let reply_parts = self.apply_matching_dialogic_affordances(payload, true);
                if !reply_parts.is_empty() {
                    tool_response = Some(reply_parts.join("\n"));
                }
            }
            Mode::Write => {
                let (resp, err) = self.step_write_turn(payload, &mut turn_diags);
                tool_response = resp;
                error_message = err;
            }
            Mode::Result | Mode::Abstain => {
                let remaining = extract_rust_todo_holes(&self.current_source)
                    .map(|h| h.len())
                    .unwrap_or(0);
                if mode == Mode::Result {
                    error_message = match portia_core::relay::TypedTurnAction::parse_for_mode(mode, payload) {
                        Err(err) => Some(err.to_string()),
                        Ok(_) if remaining > 0 => Some(format!(
                            "terminated with Mode::Result while {remaining} todo! holes remain unfilled"
                        )),
                        Ok(_) => None,
                    };
                }
                if let Some(detail) = &error_message {
                    self.record_diagnosis(
                        &mut turn_diags,
                        ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                            detail: detail.clone(),
                        },
                    );
                }

                let cleared = self.wipeout_diagnoses.is_empty()
                    && turn_diags.is_empty()
                    && (mode == Mode::Abstain || remaining == 0);
                episode_summary = Some(ScenarioEpisodeSummary {
                    cleared,
                    wipeout_diagnoses: self.wipeout_diagnoses.clone(),
                    total_turns: self.turn_index,
                    total_response_bytes: self.cumulative_response_bytes,
                    total_bpe_tokens: self.cumulative_estimated_bpe_tokens,
                });
                tool_response = Some(format!(
                    "{{\"status\": \"{}\", \"cleared\": {}}}",
                    mode.as_str(),
                    cleared
                ));
            }
        }

        let response_bytes = tool_response.as_ref().map(|s| s.len()).unwrap_or(0);
        let estimated_bpe_tokens = response_bytes.div_ceil(4);
        self.cumulative_response_bytes += response_bytes;
        self.cumulative_estimated_bpe_tokens += estimated_bpe_tokens;

        let remaining_todo_holes = extract_rust_todo_holes(&self.current_source)
            .map(|h| h.len())
            .unwrap_or(0);
        let cleared_or_nonterminal = episode_summary.as_ref().map(|s| s.cleared).unwrap_or(true);
        let status = if turn_diags.is_empty() && error_message.is_none() && cleared_or_nonterminal {
            RustAstTurnStatus::Ok
        } else {
            let msg = error_message.unwrap_or_else(|| {
                if !turn_diags.is_empty() {
                    format!("turn failed with coroner diagnoses: {turn_diags:?}")
                } else {
                    format!(
                        "episode failed to clear at {} due to prior wipeout diagnoses: {:?}",
                        mode.as_str(),
                        self.wipeout_diagnoses
                    )
                }
            });
            RustAstTurnStatus::Failed { error_message: msg }
        };

        RustAstTurnOutcome {
            turn_index,
            mode,
            status,
            active_pipeline_stage: self.active_pipeline_stage(),
            tool_response,
            remaining_todo_holes,
            response_bytes,
            estimated_bpe_tokens,
            turn_wipeout_diagnoses: turn_diags,
            episode_summary,
        }
    }
}
