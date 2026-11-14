//! `portia-sql` `v2` Submerged Pointer-ISA & First-Class `EpistemicBridge` (`v2_pointer_bridge`).
//!
//! Bridges live SQLite relational schemas ([`crate::relational_ast::RelationalSchemaGraph`],
//! [`crate::relational_ast::ForeignKeyEdge`]) to `portia-compiler`'s compositional [`Circuit`] ISA:
//! 1. **First-Class `EpistemicBridge` ([`Circuit::epistemic_bridge`]):**
//!    - Stamps [`EpistemicAxis::Provenance`] (`<schema>`/`CREATE TABLE`) and
//!      [`EpistemicAxis::Verification`] (`<think>` scratchpad) inside
//!      $\ker(\mathbf{W}_V) \cap \ker(\mathbf{W}_{U,\text{top}})$ (`0.000` KV-value leak),
//!    - Queries signed [`EpistemicAxis`] operator expressions (`Provenance - 0.75 * Verification`)
//!      across `symbolic_copy_heads` with automatic co-mounted reader-cursor self-stamp inhibition.
//! 2. **Submerged Foreign-Key Pointer Routing ([`Organ::SubmergedPointer`]):**
//!    - Steers typed [`PointerActuation`] (`CoupledGazeAndGate`) across validated [`GqaWindow`]s.

mod dual_span;
mod fk_route;
mod gqa_eval;
mod qwen_loader;

pub use dual_span::{
    build_bank_foreign_key_pointer_route_intent, build_dual_span_plan_and_sql_pointer_program,
    build_per_mode_think_and_sql_pointer_programs, DualSpanSqlHandles, PerModeThinkAndSqlPrograms,
};
pub use fk_route::{
    build_foreign_key_pointer_route_intent, build_relational_schema_pointer_program,
    synthesize_fk_passthrough_query_delta, validate_fk_edge_in_schema,
};
pub use gqa_eval::{apply_partial_rope_in_place, GqaCandidateForwardResult, Qwen35GqaEvalBlock};
pub use qwen_loader::{
    find_latest_hf_snapshot, load_qwen35_gqa_eval_block, load_selective_bf16_rows,
    rotate_chordal_submerged,
};

use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::{
    Circuit, EpistemicBus, GqaWindow, HeadPartition, HostSpan, Locus, NonEmptyHeads,
    PointerActuation,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::V2CompilerError;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode};
use serde::{Deserialize, Serialize};

/// Hygienic [`Locus`] handles minted for a SQL `EpistemicBridge` (`Provenance` stamp,
/// `Verification` stamp, and `ModePayload` SQL reader).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqlBridgeHandles {
    pub schema_stamp: Locus,
    pub scratchpad_stamp: Locus,
    pub sql_reader: Locus,
}

impl SqlBridgeHandles {
    #[must_use]
    #[track_caller]
    pub fn mint() -> Self {
        Self {
            schema_stamp: Locus::new(),
            scratchpad_stamp: Locus::new(),
            sql_reader: Locus::new(),
        }
    }
}

impl Default for SqlBridgeHandles {
    fn default() -> Self {
        Self::mint()
    }
}

/// Hardware window & head-routing parameters for SQLite `EpistemicBridge` + Pointer compilation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SqlPointerBridgeConfig {
    pub window: GqaWindow,
    #[serde(alias = "symbolic_copy_heads")]
    pub copy_heads: Vec<usize>,
    #[serde(alias = "broad_semantic_heads")]
    pub distractor_heads: Vec<usize>,
    pub write_asid_angle: ChordalAngleRad,
    pub read_asid_angle: ChordalAngleRad,
    pub pointer_route_angle: ChordalAngleRad,
    pub read_mode: Mode,
}

impl SqlPointerBridgeConfig {
    /// Canonical `Qwen3.5-0.8B-Base` (`d=1024`, `24`L) `L14 -> L15` mid-stack GQA configuration.
    #[must_use]
    pub fn qwen35_08b_l14_to_l15(copy_heads: Vec<usize>, distractor_heads: Vec<usize>) -> Self {
        Self {
            window: GqaWindow::qwen35_window(LayerIndex::new(15), 24).expect("valid L14->L15"),
            copy_heads,
            distractor_heads,
            write_asid_angle: ChordalAngleRad::new(0.42),
            read_asid_angle: ChordalAngleRad::new(0.45),
            pointer_route_angle: ChordalAngleRad::new(0.48),
            read_mode: Mode::Read,
        }
    }

    /// Canonical `Qwen3.5-0.8B-Base` (`d=1024`, `24`L) `L18 -> L19` (`83%` depth) GQA configuration.
    #[must_use]
    pub fn qwen35_08b_l18_to_l19(copy_heads: Vec<usize>, distractor_heads: Vec<usize>) -> Self {
        Self {
            window: GqaWindow::qwen35_window(LayerIndex::new(19), 24).expect("valid L18->L19"),
            copy_heads,
            distractor_heads,
            write_asid_angle: ChordalAngleRad::new(0.45),
            read_asid_angle: ChordalAngleRad::new(0.45),
            pointer_route_angle: ChordalAngleRad::new(0.48),
            read_mode: Mode::Read,
        }
    }

    /// Canonical `Qwen3.5-4B-Base` (`d=2560`, `32`L) `L22 -> L23` (`75%` depth) GQA configuration.
    #[must_use]
    pub fn qwen35_4b_l22_to_l23(copy_heads: Vec<usize>, distractor_heads: Vec<usize>) -> Self {
        Self {
            window: GqaWindow::qwen35_window(LayerIndex::new(23), 32).expect("valid L22->L23"),
            copy_heads,
            distractor_heads,
            write_asid_angle: ChordalAngleRad::new(0.42),
            read_asid_angle: ChordalAngleRad::new(0.45),
            pointer_route_angle: ChordalAngleRad::new(0.48),
            read_mode: Mode::Read,
        }
    }

    /// Canonical `Qwen3.5-4B-Base` (`d=2560`, `32`L) `L26 -> L27` (`87.5%` depth) GQA configuration.
    #[must_use]
    pub fn qwen35_4b_l26_to_l27(copy_heads: Vec<usize>, distractor_heads: Vec<usize>) -> Self {
        Self {
            window: GqaWindow::qwen35_window(LayerIndex::new(27), 32).expect("valid L26->L27"),
            copy_heads,
            distractor_heads,
            write_asid_angle: ChordalAngleRad::new(0.45),
            read_asid_angle: ChordalAngleRad::new(0.45),
            pointer_route_angle: ChordalAngleRad::new(0.48),
            read_mode: Mode::Read,
        }
    }

    pub fn head_partition(&self) -> Result<HeadPartition, V2CompilerError> {
        HeadPartition::disjoint(self.copy_heads.clone(), self.distractor_heads.clone())
    }

    pub fn non_empty_copy_heads(&self) -> Result<NonEmptyHeads, V2CompilerError> {
        NonEmptyHeads::try_new(self.copy_heads.iter().copied())
    }

    #[track_caller]
    pub fn mint_epistemic_bus(&self) -> Result<EpistemicBus, V2CompilerError> {
        Ok(EpistemicBus::new(self.window, self.non_empty_copy_heads()?))
    }

    pub fn pointer_actuation(&self, passthrough_delta: Vec<f64>) -> Result<PointerActuation, V2CompilerError> {
        PointerActuation::coupled_default(&self.head_partition()?, passthrough_delta)
    }

    pub fn validate(&self) -> Result<(), V2CompilerError> {
        let _ = self.non_empty_copy_heads()?;
        let _ = self.head_partition()?;
        Ok(())
    }
}

/// Build an [`EpistemicBus`] leaf-fusion circuit stamping `Provenance` (`<schema>`) and
/// `Verification` (`<think>` scratchpad) while reading `Provenance - 0.75 * Verification`
/// during `ModePayload(read_mode)`.
pub fn build_sql_epistemic_bridge_intent(
    bus: &EpistemicBus,
    handles: &SqlBridgeHandles,
    config: &SqlPointerBridgeConfig,
    name_prefix: &str,
    read_grammar: GrammarCartridgeSpec,
) -> Result<Circuit, V2CompilerError> {
    config.validate()?;
    let mut read_span = HostSpan::dynamic_bank(CartridgeBank::ModePayload(config.read_mode));
    if read_grammar.is_constrained() {
        read_span = read_span.with_mode_grammar(config.read_mode, read_grammar);
    }
    let stamps = bus
        .stamp(
            EpistemicAxis::Provenance,
            handles.schema_stamp,
            config.write_asid_angle,
        )
        .named("stamp_provenance")
        .and(
            bus.stamp(
                EpistemicAxis::Verification,
                handles.scratchpad_stamp,
                config.write_asid_angle,
            )
            .named("stamp_verification"),
        )
        .mounted_on(HostSpan::permanent_static());
    let sql_read = bus
        .try_read(
            EpistemicAxis::Provenance - 0.75 * EpistemicAxis::Verification,
            handles.sql_reader,
            config.read_asid_angle,
        )?
        .mounted_on(read_span)
        .named("sql_read");
    Ok(stamps
        .and(sql_read)
        .scoped(format!("{name_prefix}_epistemic_bus")))
}
