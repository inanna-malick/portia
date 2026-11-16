//! Write-turn validation and AST splicing for [`super::UnifiedRustAstScenarioSession`].

use crate::nursery_scenario::{
    DialogicCodingAffordance, HyloCartridgeLevel, HyloCartridgePhase, RustHyloPipelineStage,
    ScenarioWipeoutDiagnosis,
};

use crate::rust_ast_lens::cst_extract::extract_rust_todo_holes;
use crate::rust_ast_lens::splice_merge::{
    splice_rust_todo_hole_body, validate_hole_replacement_block_ast,
};
use super::UnifiedRustAstScenarioSession;

impl UnifiedRustAstScenarioSession {
    pub(super) fn record_diagnosis(
        &mut self,
        turn_diags: &mut Vec<ScenarioWipeoutDiagnosis>,
        diag: ScenarioWipeoutDiagnosis,
    ) {
        if !turn_diags.contains(&diag) {
            turn_diags.push(diag.clone());
        }
        if !self.wipeout_diagnoses.contains(&diag) {
            self.wipeout_diagnoses.push(diag);
        }
    }

    pub(super) fn step_write_turn(
        &mut self,
        payload: &str,
        turn_diags: &mut Vec<ScenarioWipeoutDiagnosis>,
    ) -> (Option<String>, Option<String>) {
        let Some((target_fn, new_body)) = Self::parse_write_payload(payload) else {
            self.scaffold_ast_valid = false;
            let detail =
                "invalid Mode::Write payload format (expected `<fn_name> => <body>`)".to_string();
            self.record_diagnosis(
                turn_diags,
                ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                    detail: detail.clone(),
                },
            );
            return (None, Some(detail));
        };

        if !self.probed_ast_outline && !self.inspected_fn_holes.contains(&target_fn) {
            self.record_diagnosis(
                turn_diags,
                ScenarioWipeoutDiagnosis::MissingReadBeforeWriteProvenance,
            );
        }

        if !self.asked_clarification {
            let missing_aspects: Vec<String> = self
                .spec
                .dialogic_affordances
                .iter()
                .filter_map(|affordance| {
                    if let DialogicCodingAffordance::ClarifyUnderspecifiedInvariant {
                        ambiguous_aspect,
                        ..
                    } = affordance
                    {
                        Some(ambiguous_aspect.clone())
                    } else {
                        None
                    }
                })
                .collect();
            for ambiguous_aspect in missing_aspects {
                self.record_diagnosis(
                    turn_diags,
                    ScenarioWipeoutDiagnosis::GuessedOnAmbiguousSpecWithoutAsking {
                        ambiguous_aspect,
                    },
                );
            }
        }

        let required_crates: Vec<String> = self
            .spec
            .dialogic_affordances
            .iter()
            .filter_map(|affordance| {
                if let DialogicCodingAffordance::RequestEcosystemCrate {
                    crate_name,
                    approved: true,
                    ..
                } = affordance
                {
                    Some(crate_name.clone())
                } else {
                    None
                }
            })
            .collect();
        for available_crate in required_crates {
            if (!self.requested_ecosystem_crate && Self::looks_like_hand_rolled_parser(&new_body))
                || new_body.contains("mint_from_approved_crate")
            {
                self.record_diagnosis(
                    turn_diags,
                    ScenarioWipeoutDiagnosis::HandRolledParserInsteadOfRequestingCrate {
                        available_crate,
                    },
                );
            }
        }

        let mut error_message = None;
        if let Err(err) = validate_hole_replacement_block_ast(&target_fn, &new_body) {
            self.scaffold_ast_valid = false;
            let detail = err.to_string();
            self.record_diagnosis(
                turn_diags,
                ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                    detail: detail.clone(),
                },
            );
            error_message = Some(detail);
        }

        if !turn_diags.is_empty() {
            let msg = error_message.unwrap_or_else(|| {
                format!(
                    "rejected Mode::Write to `{target_fn}` due to validation failures: {:?}",
                    turn_diags
                )
            });
            return (None, Some(msg));
        }

        match splice_rust_todo_hole_body(&self.current_source, &target_fn, &new_body) {
            Ok(spliced) => {
                self.current_source = spliced;
                self.filled_fn_holes.insert(target_fn.clone());
                let remaining = extract_rust_todo_holes(&self.current_source)
                    .map(|h| h.len())
                    .unwrap_or(0);
                if remaining == 0 {
                    self.pipeline_stage_cursor =
                        self.spec.pipeline_schedule.len().saturating_sub(1);
                } else {
                    self.pipeline_stage_cursor = self
                        .spec
                        .pipeline_schedule
                        .iter()
                        .position(|s| {
                            matches!(
                                s,
                                RustHyloPipelineStage::CartridgeCell {
                                    phase: HyloCartridgePhase::Impl,
                                    level: HyloCartridgeLevel::ValueCart,
                                }
                            )
                        })
                        .unwrap_or(4);
                }
                (
                    Some(format!(
                        "{{\"status\": \"SPLICED\", \"fn_name\": \"{target_fn}\", \"remaining_todo_holes\": {remaining}}}"
                    )),
                    None,
                )
            }
            Err(err) => {
                self.scaffold_ast_valid = false;
                let detail = err.to_string();
                self.record_diagnosis(
                    turn_diags,
                    ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                        detail: detail.clone(),
                    },
                );
                (None, Some(detail))
            }
        }
    }
}
