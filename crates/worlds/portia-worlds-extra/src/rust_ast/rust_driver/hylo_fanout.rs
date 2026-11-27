//! Hylomorphic $2 \times 2$ (`Scaffold ⊥ Impl` $\times$ `TypeCart ⊥ ValueCart`) fanout and
//! octo-merge runner + execution receipts for [`LiveRustAstDailyDriver`].

use crate::rust_ast::rust_ast_lens::{
    hylo_octo_merge_rust_holes, parse_and_validate_rust_cst_and_ast, slice_rust_fn_window,
    splice_rust_todo_hole_body, ExtractedRustTodoHole,
};
use crate::rust_ast::spec::{
    HyloCartridgeLevel, HyloCartridgePhase, RustEpisodeSummary, RustFixture, RustHyloPipelineStage,
};
use anyhow::{bail, Context, Result};
use portia_core::Mode;
use portia_runtime::EpisodeObservation;
use serde::{Deserialize, Serialize};

use super::LiveRustAstDailyDriver;

/// Isolated $O(1)$ leaf execution record captured during the `Fork × N -> Impl::TypeCart -> Impl::ValueCart`
/// stage of [`LiveRustAstDailyDriver::execute_hylo_2x2_fanout_and_octomerge`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyloLeafExecutionRecord {
    pub hole_index: usize,
    pub fn_name: String,
    pub signature: String,
    pub intent_message: String,
    pub leaf_prompt_window: String,
    pub replacement_body: String,
    pub leaf_window_bytes: usize,
    pub leaf_window_bpe_tokens: usize,
    pub leaf_ast_verified: bool,
}

/// Complete execution receipt for the $2 \times 2$ (`Scaffold ⊥ Impl` $\times$ `TypeCart ⊥ ValueCart`)
/// hylomorphic fanout and octo-merge runner (`portia-lab hylo`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyloFanoutExecutionReceipt {
    pub coordinate: RustFixture,
    pub module_name: String,
    pub ast_outline_before: String,
    pub ast_outline_after: String,
    pub stages_executed: Vec<RustHyloPipelineStage>,
    pub leaf_contexts: Vec<HyloLeafExecutionRecord>,
    pub merged_source: String,
    pub rustc_verified: bool,
    pub episode_summary: RustEpisodeSummary,
}

impl LiveRustAstDailyDriver {
    /// Execute the full $2 \times 2$ (`Scaffold ⊥ Impl` $\times$ `TypeCart ⊥ ValueCart`) hylomorphic
    /// `Scaffold -> Ask -> Fork × N -> OctoMerge -> Result` pipeline over all `N` `todo!("...")` holes,
    /// verifying each isolated leaf with `tree-sitter-rust` + `syn`, octo-merging via
    /// [`hylo_octo_merge_rust_holes`] (`try_expand_and_collapse` in `hylo.rs`), and verifying the
    /// merged module with `rustc --crate-type lib --edition 2021 --emit=metadata`.
    pub fn execute_hylo_2x2_fanout_and_octomerge(
        &mut self,
        mut leaf_solver: impl FnMut(&ExtractedRustTodoHole, &str, &str) -> Result<String>,
    ) -> Result<HyloFanoutExecutionReceipt> {
        if !self.session.spec.verify_ast_valid_from_token_zero() {
            bail!(
                "module `{}` failed verify_ast_valid_from_token_zero at Scaffold::TypeCart",
                self.session.spec.module_name
            );
        }

        // Step 1: Scaffold::TypeCart -> Scaffold::ValueCart (`Mode::Probe` AST outline)
        let probe_obs = self.execute_turn(Mode::Probe, "inspect rust ast outline", |_| {
            Ok(portia_core::SessionInterruptReply::ApproveWrite)
        });
        if !probe_obs.is_ok() {
            bail!(
                "Scaffold Mode::Probe failed: {}",
                probe_obs.error_message().unwrap_or_default()
            );
        }
        let ast_outline_before = probe_obs.message().unwrap_or_default().to_owned();

        // Step 2: Dialogic Ask check across `DialogicCodingAffordance`s before Fork × N fanout
        let (approved_crate, _) = self
            .session
            .spec
            .coordinate
            .domain
            .approved_ecosystem_crate();
        let ask_question = format!(
            "Please clarify the ambiguous underflow invariant, approve crate {approved_crate}, and review scaffold before fanout."
        );
        let ask_obs = self.execute_turn(Mode::Ask, &ask_question, |_| {
            Ok(portia_core::SessionInterruptReply::ClarifyAnswer(format!(
                "Use saturating floor at 0, approve crate {approved_crate}, and review scaffold."
            )))
        });
        if !ask_obs.is_ok() {
            bail!(
                "Dialogic Mode::Ask failed: {}",
                ask_obs.error_message().unwrap_or_default()
            );
        }

        // Step 3: ForkFanout { hole_count } -> Impl::TypeCart -> Impl::ValueCart ($O(1)$ per leaf)
        let holes = self.remaining_todo_holes()?;
        let hole_count = holes.len();
        let skeleton_source = self.session.current_source.clone();
        let mut leaf_contexts = Vec::with_capacity(hole_count);
        let mut patches = Vec::with_capacity(hole_count);

        for hole in &holes {
            let read_obs = self.execute_turn(Mode::Read, &hole.fn_name, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !read_obs.is_ok() {
                bail!(
                    "Leaf Mode::Read failed for `{}`: {}",
                    hole.fn_name,
                    read_obs.error_message().unwrap_or_default()
                );
            }
            let fn_window = slice_rust_fn_window(&skeleton_source, &hole.fn_name)?;
            let leaf_prompt_window = format!("{ast_outline_before}\n\n{fn_window}");
            let leaf_window_bytes = leaf_prompt_window.len();
            let leaf_window_bpe_tokens = leaf_window_bytes.div_ceil(4);

            let replacement_body = leaf_solver(hole, &ast_outline_before, &fn_window)?;
            // Verify isolated leaf splice via `tree-sitter-rust` + `syn`:
            let isolated_spliced =
                splice_rust_todo_hole_body(&skeleton_source, &hole.fn_name, &replacement_body)?;
            parse_and_validate_rust_cst_and_ast(&isolated_spliced)?;

            // Commit the leaf write to the session provenance tracker:
            let write_payload = format!("{} => {}", hole.fn_name, replacement_body);
            let write_obs = self.execute_turn(Mode::Write, &write_payload, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if !write_obs.is_ok() {
                bail!(
                    "Leaf Mode::Write failed for `{}`: {}",
                    hole.fn_name,
                    write_obs.error_message().unwrap_or_default()
                );
            }

            leaf_contexts.push(HyloLeafExecutionRecord {
                hole_index: hole.hole_index,
                fn_name: hole.fn_name.clone(),
                signature: hole.signature.clone(),
                intent_message: hole.intent_message.clone(),
                leaf_prompt_window,
                replacement_body: replacement_body.clone(),
                leaf_window_bytes,
                leaf_window_bpe_tokens,
                leaf_ast_verified: true,
            });
            patches.push((hole.fn_name.clone(), replacement_body));
        }

        // Step 4: Hylomorphic OctoMerge (`try_expand_and_collapse` over `RoseFrame`) + `rustc` verification
        let merged_source = hylo_octo_merge_rust_holes(&skeleton_source, &patches)?;
        self.session.current_source = merged_source.clone();
        if let Some(path) = self.workspace_source.file_path() {
            std::fs::write(path, &merged_source)
                .with_context(|| format!("failed to write octo-merged Rust file {:?}", path))?;
        }
        self.verify_with_rustc()?;
        let ast_outline_after = self.format_ast_outline()?;

        let result_obs = self.execute_turn(
            Mode::Result,
            r#"{"rows":[],"summary":"Merged all hole implementations."}"#,
            |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
        );
        if !result_obs.is_ok() {
            bail!(
                "OctoMerge Mode::Result failed: {}",
                result_obs.error_message().unwrap_or_default()
            );
        }

        let episode_summary = self
            .last_turn_outcome
            .as_ref()
            .and_then(|o| o.episode_summary.clone())
            .context("missing RustEpisodeSummary after Mode::Result")?;

        let stages_executed = vec![
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::ForkFanout { hole_count },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::OctoMerge {
                merged_hole_count: hole_count,
            },
        ];

        Ok(HyloFanoutExecutionReceipt {
            coordinate: self.session.spec.coordinate,
            module_name: self.session.spec.module_name.clone(),
            ast_outline_before,
            ast_outline_after,
            stages_executed,
            leaf_contexts,
            merged_source,
            rustc_verified: true,
            episode_summary,
        })
    }
}
