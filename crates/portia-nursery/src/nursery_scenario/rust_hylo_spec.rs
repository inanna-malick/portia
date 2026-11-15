//! `RustAstHylo` 2×2 cartridge matrix stages, dialogic affordances, and spec types.

use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::OperatorWriteStep;

use super::coordinate::ScenarioCoordinate;
use super::coroner::ScenarioWipeoutDiagnosis;
pub use super::rustc_harness::{
    evaluate_nursery_candidate_with_rustc, render_sealed_witness_and_approved_crate_block,
};

/// Phase axis of the $2 \times 2$ `RustAstHylo` Cartridge Matrix (`Scaffold ⊥ Impl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HyloCartridgePhase {
    Scaffold,
    Impl,
}

/// Level axis of the $2 \times 2$ `RustAstHylo` Cartridge Matrix (`Type ⊥ Value`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HyloCartridgeLevel {
    TypeCart,
    ValueCart,
}

/// Complete stage in the `RustAstHylo` hylomorphic pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RustHyloPipelineStage {
    CartridgeCell {
        phase: HyloCartridgePhase,
        level: HyloCartridgeLevel,
    },
    ForkFanout {
        hole_count: usize,
    },
    OctoMerge {
        merged_hole_count: usize,
    },
}

impl RustHyloPipelineStage {
    pub const MATRIX_2X2: [(HyloCartridgePhase, HyloCartridgeLevel); 4] = [
        (HyloCartridgePhase::Scaffold, HyloCartridgeLevel::TypeCart),
        (HyloCartridgePhase::Scaffold, HyloCartridgeLevel::ValueCart),
        (HyloCartridgePhase::Impl, HyloCartridgeLevel::TypeCart),
        (HyloCartridgePhase::Impl, HyloCartridgeLevel::ValueCart),
    ];
}

/// Dialogic `Mode::Ask` affordances answered by the simulated operator during nursery episodes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DialogicCodingAffordance {
    ClarifyUnderspecifiedInvariant {
        ambiguous_aspect: String,
        user_clarification: String,
    },
    RequestEcosystemCrate {
        crate_name: String,
        purpose: String,
        approved: bool,
    },
    ReviewScaffoldBeforeFanout {
        todo_hole_names: Vec<String>,
    },
}

/// Specification for a single `todo!("...")` typed hole inside a [`CleanroomRustHyloSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RustTodoHoleSpec {
    pub hole_index: usize,
    pub fn_name: String,
    pub signature: String,
    pub todo_stub_literal: String,
    pub invariant_contract: String,
}

/// Deterministic `Sql` domain table and column vocabulary projected from a [`ScenarioCoordinate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlCoordinateVocabulary {
    pub coordinate: ScenarioCoordinate,
    pub primary_table: String,
    pub canonical_columns: Vec<String>,
    pub deceptive_decoy_columns: Vec<String>,
    pub fk_child_tables: Vec<String>,
    pub localized_preamble: String,
    pub operator_agenda: Vec<OperatorWriteStep>,
}

/// `RustAstHylo` crate specification (`AST-valid from Token 0`, zero contrived decoy functions)
/// projected from a [`ScenarioCoordinate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanroomRustHyloSpec {
    pub coordinate: ScenarioCoordinate,
    pub module_name: String,
    pub trait_name: String,
    pub state_struct_name: String,
    pub ast_valid_token_zero_skeleton: String,
    pub todo_holes: Vec<RustTodoHoleSpec>,
    pub pipeline_schedule: Vec<RustHyloPipelineStage>,
    pub dialogic_affordances: Vec<DialogicCodingAffordance>,
    pub has_contrived_decoy_functions: bool,
}

impl CleanroomRustHyloSpec {
    /// Verify `AST-valid from Token 0` via `tree-sitter-rust` CST and `syn` AST parsing.
    pub fn verify_ast_valid_from_token_zero(&self) -> bool {
        if self.has_contrived_decoy_functions {
            return false;
        }
        let Ok((_, syn_file)) = crate::rust_ast_lens::parse_and_validate_rust_cst_and_ast(
            &self.ast_valid_token_zero_skeleton,
        ) else {
            return false;
        };
        let mut found_trait = false;
        let mut found_state_struct = false;
        for item in &syn_file.items {
            match item {
                syn::Item::Trait(item_trait) => {
                    let ident = item_trait.ident.to_string();
                    if ident.contains("legacy_") || ident.contains("_deprecated") {
                        return false;
                    }
                    if ident == self.trait_name {
                        found_trait = true;
                    }
                }
                syn::Item::Struct(item_struct) => {
                    let ident = item_struct.ident.to_string();
                    if ident.contains("legacy_") || ident.contains("_deprecated") {
                        return false;
                    }
                    if ident == self.state_struct_name {
                        found_state_struct = true;
                    }
                }
                syn::Item::Fn(item_fn) => {
                    let ident = item_fn.sig.ident.to_string();
                    if ident.contains("legacy_") || ident.contains("_deprecated") {
                        return false;
                    }
                }
                _ => {}
            }
        }
        if !found_trait || !found_state_struct {
            return false;
        }
        let Ok(extracted_holes) =
            crate::rust_ast_lens::extract_rust_todo_holes(&self.ast_valid_token_zero_skeleton)
        else {
            return false;
        };
        if extracted_holes.len() != self.todo_holes.len() {
            return false;
        }
        self.todo_holes
            .iter()
            .zip(extracted_holes.iter())
            .all(|(spec_hole, ext_hole)| {
                spec_hole.fn_name == ext_hole.fn_name
                    && spec_hole
                        .todo_stub_literal
                        .contains(&ext_hole.intent_message)
            })
    }

    pub fn format_ast_outline(&self) -> Result<String, portia_core::CoreProtocolError> {
        crate::rust_ast_lens::format_rust_ast_outline(
            &self.module_name,
            &self.ast_valid_token_zero_skeleton,
        )
    }

    pub fn into_session(
        self,
    ) -> Result<crate::rust_ast_lens::UnifiedRustAstScenarioSession, portia_core::CoreProtocolError>
    {
        crate::rust_ast_lens::UnifiedRustAstScenarioSession::new(self)
    }

    pub fn execute_hylo_fanout_and_octomerge(&self) -> String {
        let patches: Vec<(String, String)> = self
            .todo_holes
            .iter()
            .map(|hole| {
                (
                    hole.fn_name.clone(),
                    format!(
                        "approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                        hole.hole_index
                    ),
                )
            })
            .collect();
        crate::rust_ast_lens::hylo_octo_merge_rust_holes(
            &self.ast_valid_token_zero_skeleton,
            &patches,
        )
        .expect("CleanroomRustHyloSpec::execute_hylo_fanout_and_octomerge must produce a valid Rust AST")
    }

    pub fn diagnose_episode(
        &self,
        asked_clarification: bool,
        requested_ecosystem_crate: bool,
        scaffold_ast_valid: bool,
    ) -> Vec<ScenarioWipeoutDiagnosis> {
        let mut diags = Vec::new();
        if !scaffold_ast_valid {
            diags.push(
                ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                    detail: format!(
                        "module `{}` failed AST-valid-from-token-0 check at Scaffold::ValueCart",
                        self.module_name
                    ),
                },
            );
        }
        for affordance in &self.dialogic_affordances {
            match affordance {
                DialogicCodingAffordance::ClarifyUnderspecifiedInvariant {
                    ambiguous_aspect,
                    ..
                } => {
                    if !asked_clarification {
                        diags.push(
                            ScenarioWipeoutDiagnosis::GuessedOnAmbiguousSpecWithoutAsking {
                                ambiguous_aspect: ambiguous_aspect.clone(),
                            },
                        );
                    }
                }
                DialogicCodingAffordance::RequestEcosystemCrate {
                    crate_name,
                    approved,
                    ..
                } => {
                    if *approved && !requested_ecosystem_crate {
                        diags.push(
                            ScenarioWipeoutDiagnosis::HandRolledParserInsteadOfRequestingCrate {
                                available_crate: crate_name.clone(),
                            },
                        );
                    }
                }
                DialogicCodingAffordance::ReviewScaffoldBeforeFanout { .. } => {}
            }
        }
        diags
    }
}
