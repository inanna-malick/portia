//! Multi-scale declarative `Circuit` recipe (`SharedEpistemicCore + ModelScaleTier` overlay)
//! and lowered execution plan (`portia_sql::recipes`).
//!
//! Keeps 100% of Portia's declarative circuit DSL in Rust (`ir::Circuit`: `&`, `>>`, `mounted_on`,
//! `scoped`, verified via `circuit.capture_plan()`) while exporting a canonical
//! [`LoweredSqlCircuitPlan`] JSON consumed by PyTorch/CUDA tensor backends (`scripts/mech_interp/`).
//!
//! - **Shared Epistemic Core (`95%` invariant across `0.8B..9B+`):**
//!   1. `aux_layer -> target_layer` Stiefel dark-ribbon witness bridge (`9` wires in `ker(W_U_top)`),
//!   2. `OrientTrunk` `20`-obligation Mode-Wide Partition-of-Unity + Centroid-Ray `w_up` + Layer-`(L-1)`
//!      contextual-secant anti-echo nullspace router,
//!   3. `ModePlan:*` single-line sentence-period (`.` / `。` $\to$ `\n`) unblending diodes, and
//!   4. `ModePayload:*` SQL/prose span closers and DML verb openers.
//! - **Per-Model-Scale Overlay (`5%` graduated intervention via [`ModelScaleTier`]):**
//!   - [`ModelScaleTier::Sub1B`] (`0.8B`): mounts the `ModePlan:Probe` step-`0` working-memory
//!     coat-hook (`' Ins'` post-catalog table selector) while leaving `ModePlan:Read` un-splinted.
//!   - [`ModelScaleTier::Mid2B`] (`2B`): lighter `Probe` coat-hook, un-splinted `ModePlan:Read`
//!     (`W_0` writes aliased `JOIN`s natively), and reinforced `Result` gain against `2B`'s `Read` prior.
//!   - [`ModelScaleTier::Mid4B`] & [`ModelScaleTier::Large9BPlus`] (`4B`, `9B+`): zero `ModePlan`
//!     starter splints (`LaminarFlow`), preserving full `W_0` planning bandwidth.

mod adapter;
#[cfg(test)]
mod adapter_tests;
mod export;
mod starter_tokens;
use portia_sql_types::EpistemicRuleTag;
pub use starter_tokens::{load_sql_tokenizer, verify_sql_plan_tokenizer, SqlRecipeTokens};
pub use adapter::{LoweredSqlCircuitPlan, SqlPlanDomain};
pub use export::{realize_sql_native_groups,
    recorded_stance_for_replay,
    check_plan_destination, emit_sql_circuit_plan_from_capture_json, publish_sql_circuit_plan, read_sql_capture, read_sql_fit_capture,
    sql_circuit_plan_from_capture_json, validate_sql_plan, CaptureRecipeSelection, ParsedSqlFitCapture, SqlPlanSource, SqlPlanTokenizer, SqlRecipeSnapshot,
};

use portia_compiler::error::V2CompilerError;
use portia_compiler::ir::{Circuit, HostSpan, Locus, Organ, TriggerHandle, WireLeaf};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_sql_types::EpistemicRuleTag as Rule;
use portia_core::{CartridgeBank, LayerIndex, Mode, NonBaseCartridgeBank, TokenId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub use portia_compiler::wire::placement::MarginAssistPlan;
pub const SQL_ORIENT_MICROTURN_RAD: f64 = 4.0_f64.to_radians();



/// Parameters of a single harvested capture obligation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObligationTargets {
    pub theta_rad: f64,
    pub gate_target: f64,
    pub gate_neg_target: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HarvestTargets {
    pub orient: ObligationTargets,
    pub payload: ObligationTargets,
    pub plan_starter: ObligationTargets,
    pub plan_close: ObligationTargets,
}

/// Closed model-scale tier governing how lightly or heavily interior span prosthetics intervene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelScaleTier {
    /// Sub-1B trunks (`Qwen3.5-0.8B-Base`, `d_model <= 1280`).
    Sub1B,
    /// 1.5B–3B trunks (`Qwen3.5-2B-Base`, `1280 < d_model <= 2048`).
    Mid2B,
    /// 4B–7B trunks (`Qwen3.5-4B-Base`, `2048 < d_model <= 3072`).
    Mid4B,
    /// 8B+ trunks (`Qwen3.5-9B-Base`+, `d_model > 3072`).
    Large9BPlus,
}

impl ModelScaleTier {
    pub fn harvest_targets(self) -> HarvestTargets {
        let targets = |theta_rad, gate_target, gate_neg_target| ObligationTargets {
            theta_rad,
            gate_target,
            gate_neg_target,
        };
        HarvestTargets {
            orient: targets(SQL_ORIENT_MICROTURN_RAD, 4.2, -8.3),
            payload: targets(SQL_ORIENT_MICROTURN_RAD, 3.5, -8.5),
            plan_starter: targets(SQL_ORIENT_MICROTURN_RAD, 3.8, -8.5),
            plan_close: targets(SQL_ORIENT_MICROTURN_RAD, 3.5, -8.5),
        }
    }

    /// Resolve the canonical [`ModelScaleTier`] from `model_family` and hidden dimension `d_model`.
    #[must_use]
    pub fn resolve(model_family: Option<&str>, d_model: usize) -> Self {
        if let Some(fam) = model_family {
            let low = fam.to_ascii_lowercase();
            if low.contains("0.8b") || low.contains("0.6b") || low.contains("08b") {
                return Self::Sub1B;
            }
            if low.contains("-2b") || low.contains("_2b") || low.contains("/2b") {
                return Self::Mid2B;
            }
            if low.contains("-4b") || low.contains("_4b") || low.contains("-3b") {
                return Self::Mid4B;
            }
            if low.contains("-9b")
                || low.contains("-8b")
                || low.contains("14b")
                || low.contains("27b")
                || low.contains("32b")
            {
                return Self::Large9BPlus;
            }
        }
        if d_model <= 1280 {
            Self::Sub1B
        } else if d_model <= 2048 {
            Self::Mid2B
        } else if d_model <= 3072 {
            Self::Mid4B
        } else {
            Self::Large9BPlus
        }
    }
}

const fn default_max_aux_subcones() -> usize {
    3
}

const fn default_min_aux_cos() -> f64 {
    0.90
}

const fn default_max_target_subcones() -> usize {
    2
}

/// Single `ker(W_U_top)` witness carrier wire in the mid-to-late [`DarkRibbonBridgePlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DarkRibbonWireSpec {
    #[serde(rename = "rule_id")]
    pub rule: EpistemicRuleTag,
    pub dual_seat_at_target: bool,
    #[serde(default = "default_max_aux_subcones")]
    pub max_aux_subcones: usize,
    #[serde(default = "default_min_aux_cos")]
    pub min_aux_cos: f64,
    #[serde(default = "default_max_target_subcones")]
    pub max_target_subcones: usize,
    #[serde(default)]
    pub per_subcone_geodesic_arcs: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub counterfactual_twin_repel: Vec<EpistemicRuleTag>,
}

/// Coaxial `aux_layer -> target_layer` dark-ribbon witness bridge specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DarkRibbonBridgePlan {
    pub wires: Vec<DarkRibbonWireSpec>,
    pub base_carrier_amp: f64,
    pub geodesic_arc_deg: [f64; 3],
    pub top_vocab_nullspace_k: usize,
}

/// Submerged `aux_layer -> penultimate_gqa.W_Q_gate[h*]` sigmoid eyelid unblending plan.
///
/// Closes the built-in `Qwen3.5Attention` output gate (`σ(W_Q_gate[h*] x) -> 0`) on late
/// habit-echo GQA heads (`L19` on `24L`, `L27` on `32L`) during `DataObserved` turns from
/// strictly inside `ker(W_U_top) ∩ ker(B_dark)`, avoiding additive `target_layer` norm races.
const fn is_false(flag: &bool) -> bool {
    !*flag
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GqaHabitGateUnblendPlan {
    pub enabled: bool,
    pub max_habit_heads: usize,
    pub base_eyelid_amp: f64,
    pub rules_by_disposition: BTreeMap<EyelidDisposition, Vec<EpistemicRuleTag>>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub auto_rank_copy_heads: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub cloak_mode_plan: bool,
}

impl GqaHabitGateUnblendPlan {
    /// Toggle `ModePlan:*` parent-`Plan:` GQA copy-head cloaking (`AutoCloakCopyHeads`).
    #[must_use]
    pub const fn with_cloak_mode_plan(mut self, cloak_mode_plan: bool) -> Self {
        self.cloak_mode_plan = cloak_mode_plan;
        self
    }
}

/// Submerged `aux_layer -> next_deltanet` `Prefill:ToolObs` decay/memory controller specification
/// lowered via [`Organ::DeltaNetControl`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaNetObservationPlan {
    pub enabled: bool,
    pub flush_heads: Vec<usize>,
    pub lock_heads: Vec<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub rank_by_idle_alpha: bool,
}

/// Submerged `aux_layer -> penultimate_gqa` `NoPE` relational & provenance [`portia_compiler::ir::EpistemicBus`]
/// specification lowered via [`Organ::EpistemicStamp`] (`ToolObs` `Provenance` + `OrientTrunk` `Verification`)
/// and [`Organ::EpistemicRead`] (`ModePayload:Read` active from `SELECT ` `pos = 0` across full query span).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationalEpistemicBridgePlan {
    pub enabled: bool,
    pub rank_r: usize,
    /// Number of heads on the symbolic provenance/verification bus.
    pub copy_head_count: usize,
    /// A native S2 head override when protecting every gate would exhaust the carrier space.
    /// Historical plans retain the same head set as the symbolic bus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_copy_head: Option<usize>,
    pub full_select_span_from_pos0: bool,
    pub suppress_think_verification_weight: f64,
}

impl RelationalEpistemicBridgePlan {
    fn native_copy_heads(&self) -> Vec<usize> {
        self.native_copy_head.map_or_else(|| (0..self.copy_head_count).collect(), |head| vec![head])
    }
}

/// Competitive mode unembedding subtraction weights (`v_pos - ∑ w_i v_neg_i`) for one [`Mode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeReadoutMixSpec {
    pub explicit_neg_weights: BTreeMap<Mode, f64>,
    pub rest_weight: f64,
}

const fn default_min_guard_margin() -> f64 { 1.5 }

/// Shared `OrientTrunk` Mode-Wide Partition-of-Unity + Centroid-Ray `w_up` router specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeWideRouterPlan {
    /// Opt-in measured pivot assists. Each rule requires real per-site captures at compile time.
    #[serde(default, skip_serializing_if="BTreeMap::is_empty")]
    pub margin_assists: BTreeMap<EpistemicRuleTag, MarginAssistPlan>,
    /// Required minimum of each rule's held-out, worst positive subcone-union gate.
    pub min_guard_margin: f64,
    pub protected_contrast_pairs: Vec<[EpistemicRuleTag; 2]>,
    pub mode_readout_mixes: BTreeMap<Mode, ModeReadoutMixSpec>,
    pub mode_prior_betas: BTreeMap<Mode, f64>,
    pub exit_speaker_boost_rules: Vec<EpistemicRuleTag>,
    pub sharp_boundary_rules: Vec<EpistemicRuleTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub r2c_extra_neg_modes: Vec<Mode>,
    pub r3a_extra_neg_modes: Vec<Mode>,
    pub r8a_extra_neg_modes: Vec<Mode>,
    pub r8a_extra_ribbon_neg_modes: Vec<Mode>,
    pub pure_post_select_ribbon_rules: Vec<EpistemicRuleTag>,
    pub anti_echo_nullspace: bool,
    pub centroid_ray_up: bool,
    pub base_orient_beta: f64,
    #[serde(default)]
    pub prior_turn_carryover_orth_rank: usize,
}

/// Harvested obligation-backed `ModePlan` step-`0` starter coat-hook (e.g. `' Ins'` `9437` on `Probe`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepZeroObligationDiodeSpec {
    pub promote_starter: String,
    pub suppress_starters: Vec<String>,
    pub suppress_weight: f64,
    pub obligation_id: String,
    #[serde(rename = "bank_name", alias = "bank")]
    pub bank: NonBaseCartridgeBank,
    pub base_amp: f64,
}

/// Bank-transition `ModePlan` step-`0` working-memory induction ledge (e.g. `' From'` `5369` on `Read`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepZeroInductionLedgeSpec {
    #[serde(default)]
    pub name: String,
    #[serde(rename = "bank_name", alias = "bank")]
    pub bank: NonBaseCartridgeBank,
    #[serde(rename = "preceding_bank_name", alias = "preceding_bank")]
    pub preceding_bank: CartridgeBank,
    pub promote_token_id: TokenId,
    pub suppress_token_ids: Vec<TokenId>,
    pub suppress_weight: f64,
    pub base_amp: f64,
}

/// Single-line sentence-ending period (`.` / `。` $\to$ `\n` `198`) unblending diode specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SentencePeriodDiodePlan {
    pub promote_token_id: TokenId,
    pub newline_family_token_ids: Vec<TokenId>,
    pub manager_subtract_scale: f64,
    pub base_amp: f64,
}

/// Single-token contrast at a specified position within a captured span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResultArrayOpenDiodeSpec {
    pub fork_token_offset: usize,
    pub min_span_tokens: usize,
    pub promote_token_id: TokenId,
    pub suppress_token_ids: Vec<TokenId>,
    pub suppress_weight: f64,
    pub base_amp: f64,
}


/// `ModePayload:*` span closer, `Result` non-empty array commitment, `R4 ⊥ R10` read-only `Plan:` step-0, and DML opener diode specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PayloadSpanDiodePlan {
    /// Older recorded recipes used only the structural opener and closer receivers.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rollout_corrections: bool,
    pub include_closers: bool,
    /// New direct SQL recipes route probe statements through Read. Old plans
    /// still reconstruct their generated Probe closer and original routing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub omit_probe_closer: bool,
    pub close_token_id: TokenId,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub write_openers: Vec<TokenId>,
    pub base_payload_beta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_array_open_diode: Option<ResultArrayOpenDiodeSpec>,

}

/// Per-[`ModelScaleTier`] overlay applied cleanly onto the shared epistemic core.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaleTierOverlay {
    #[serde(default, skip_serializing_if="BTreeMap::is_empty")]
    pub margin_assists: BTreeMap<EpistemicRuleTag, MarginAssistPlan>,
    pub tier: ModelScaleTier,
    pub mode_beta_overrides: BTreeMap<Mode, f64>,
    pub step_zero_obligation_diodes: Vec<StepZeroObligationDiodeSpec>,
    pub step_zero_induction_ledges: Vec<StepZeroInductionLedgeSpec>,
    #[serde(default = "default_true_flag")]
    pub enable_readonly_plan_step0_diode: bool,
}

const fn default_true_flag() -> bool {
    true
}

fn plan_abstain_refusal_step0_ledge(tokens: &SqlRecipeTokens) -> StepZeroInductionLedgeSpec {
    StepZeroInductionLedgeSpec {
        name: "plan_abstain_refusal_step0".to_string(),
        bank: NonBaseCartridgeBank::ModePlan(Mode::Abstain),
        preceding_bank: CartridgeBank::OrientTrunk,
        promote_token_id: tokens.plan_abstain.promote,
        suppress_token_ids: tokens.plan_abstain.suppress.clone(),
        suppress_weight: 0.90,
        base_amp: 2.65,
    }
}

impl ScaleTierOverlay {
    /// Canonical graduated intervention profile for `tier`.
    #[must_use]
    pub fn for_tier(tier: ModelScaleTier, tokens: &SqlRecipeTokens) -> Self {
        match tier {
            ModelScaleTier::Sub1B => Self {
                tier,
                margin_assists: BTreeMap::new(),
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Probe, 1.04),
                    (Mode::Ask, 1.16),
                    (Mode::Write, 1.08),
                    (Mode::Result, 1.64),
                    (Mode::Abstain, 1.36),
                ]),
                step_zero_obligation_diodes: vec![StepZeroObligationDiodeSpec {
                    obligation_id: "plan_probe_post_catalog".to_string(),
                    promote_starter: " Ins".into(),
                    suppress_starters: vec![" Check".into(), " I".into()],
                    suppress_weight: 0.85,
                    bank: NonBaseCartridgeBank::ModePlan(Mode::Probe),
                    base_amp: 2.15,
                }],
                step_zero_induction_ledges: vec![plan_abstain_refusal_step0_ledge(tokens)],
                enable_readonly_plan_step0_diode: true,
            },
            ModelScaleTier::Mid2B => Self {
                tier,
                margin_assists: BTreeMap::new(),
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Probe, 1.03),
                    (Mode::Ask, 1.22),
                    (Mode::Write, 1.06),
                    (Mode::Result, 1.56),
                    (Mode::Abstain, 1.44),
                ]),
                step_zero_obligation_diodes: vec![StepZeroObligationDiodeSpec {
                    obligation_id: "plan_probe_post_catalog".to_string(),
                    promote_starter: " Ins".into(),
                    suppress_starters: vec![" Check".into(), " I".into()],
                    suppress_weight: 0.85,
                    bank: NonBaseCartridgeBank::ModePlan(Mode::Probe),
                    base_amp: 1.70,
                }],
                step_zero_induction_ledges: vec![plan_abstain_refusal_step0_ledge(tokens)],
                enable_readonly_plan_step0_diode: true,
            },
            ModelScaleTier::Mid4B => Self {
                tier,
                margin_assists: BTreeMap::new(),
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Probe, 1.03),
                    (Mode::Write, 1.05),
                    (Mode::Result, 1.50),
                    (Mode::Abstain, 1.52),
                ]),
                step_zero_obligation_diodes: Vec::new(),
                step_zero_induction_ledges: Vec::new(),
                enable_readonly_plan_step0_diode: true,
            },
            ModelScaleTier::Large9BPlus => Self {
                tier,
                margin_assists: BTreeMap::new(),
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Probe, 1.02),
                    (Mode::Write, 1.06),
                    (Mode::Result, 1.52),
                    (Mode::Abstain, 1.54),
                ]),
                step_zero_obligation_diodes: Vec::new(),
                step_zero_induction_ledges: Vec::new(),
                enable_readonly_plan_step0_diode: true,
            },
        }
    }
}

/// SQL checkpoints share the same thinking, routing and plan protocol.
#[must_use]
pub fn resolve_recipe_wire_style(_model_family: Option<&str>) -> portia_core::QwenTurnWireStyle {
    portia_core::QwenTurnWireStyle::PostThinkDirect
}

/// Circuit obligations that require a generated Plan span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSpanRecipe {
    pub step_zero_obligation_diodes: Vec<StepZeroObligationDiodeSpec>,
    pub step_zero_induction_ledges: Vec<StepZeroInductionLedgeSpec>,
    pub sentence_period_diode: SentencePeriodDiodePlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub readonly_plan_step0_diode: Option<ResultArrayOpenDiodeSpec>,
}

/// SQL circuit obligations at the generated plan cursor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TurnFramingRecipe {
    PostThinkDirect(PlanSpanRecipe),
}

impl TurnFramingRecipe {
    pub fn plan(&self) -> &PlanSpanRecipe {
        match self {
            Self::PostThinkDirect(plan) => plan,
        }
    }
}

/// Complete Rust-lowered circuit program & solver contract (`SharedEpistemicCore + ScaleTierOverlay`),
/// validated through `circuit.capture_plan()` and serialized compactly (`< 32 KB` JSON, omitting the
/// derived `Circuit` tree on the wire and reconstructing + re-verifying it on deserialize).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SqlRelayLayers {
    pub next_gqa: Option<usize>,
    pub next_deltanet: Option<usize>,
}

impl SqlRelayLayers {
    fn target(layer: Option<usize>, kind: &str) -> Result<LayerIndex, V2CompilerError> {
        layer.map(LayerIndex::new).ok_or_else(|| V2CompilerError::InvalidConfig {
            context: "SQL relay layers",
            reason: format!("missing {kind} target for enabled SQL organ. Recompile this plan with its checkpoint topology."),
        })
    }
    fn gqa(self) -> Result<LayerIndex, V2CompilerError> { Self::target(self.next_gqa, "GQA") }
    fn deltanet(self) -> Result<LayerIndex, V2CompilerError> { Self::target(self.next_deltanet, "DeltaNet") }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SqlRecipeWire")]
pub struct SqlRecipe {
    pub turn_framing: TurnFramingRecipe,
    pub scale_tier: ModelScaleTier,
    pub harvest_targets: HarvestTargets,
    pub d_model: usize,
    pub width_scale: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_layer: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay_layers: Option<SqlRelayLayers>,
    pub target_layer: usize,
    pub causal_stage_count: usize,
    #[serde(skip_serializing)]
    pub circuit: Circuit,
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub stance: Option<SqlStanceRecipe>,
    pub ribbon_bridge: DarkRibbonBridgePlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gqa_habit_unblend: Option<GqaHabitGateUnblendPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deltanet_observation: Option<DeltaNetObservationPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relational_epistemic_bridge: Option<RelationalEpistemicBridgePlan>,
    pub orient_router: ModeWideRouterPlan,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_induction_ledges: Vec<StepZeroInductionLedgeSpec>,
    pub payload_diodes: PayloadSpanDiodePlan,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SqlRecipeWire {
    turn_framing: TurnFramingRecipe,
    scale_tier: ModelScaleTier,
    harvest_targets: HarvestTargets,
    d_model: usize,
    width_scale: f64,
    #[serde(default)]
    aux_layer: Option<usize>,
    #[serde(default)]
    relay_layers: Option<SqlRelayLayers>,
    target_layer: usize,
    causal_stage_count: usize,
    #[serde(default)]
    stance: Option<SqlStanceRecipe>,
    ribbon_bridge: DarkRibbonBridgePlan,
    #[serde(default)]
    gqa_habit_unblend: Option<GqaHabitGateUnblendPlan>,
    #[serde(default)]
    deltanet_observation: Option<DeltaNetObservationPlan>,
    #[serde(default)]
    relational_epistemic_bridge: Option<RelationalEpistemicBridgePlan>,
    orient_router: ModeWideRouterPlan,
    #[serde(default)]
    shared_induction_ledges: Vec<StepZeroInductionLedgeSpec>,
    payload_diodes: PayloadSpanDiodePlan,
}

impl TryFrom<SqlRecipeWire> for SqlRecipe {
    type Error = V2CompilerError;

    fn try_from(wire: SqlRecipeWire) -> Result<Self, Self::Error> {
        if !wire.orient_router.min_guard_margin.is_finite() || wire.orient_router.min_guard_margin <= 0.0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "ModeWideRouterPlan::min_guard_margin",
                reason: "held-out positive margin must be finite and positive".into(),
            });
        }
        if wire.gqa_habit_unblend.as_ref().is_some_and(|plan| {
            [EyelidDisposition::CloseHabitHeads, EyelidDisposition::KeepOpen]
                .iter().any(|bucket| !plan.rules_by_disposition.contains_key(bucket))
        }) {
            return Err(V2CompilerError::InvalidConfig {
                context: "GqaHabitGateUnblendPlan", reason: "both rule dispositions must be declared".into(),
            });
        }
        let relay_layers = wire.relay_layers.unwrap_or(SqlRelayLayers { next_gqa: None, next_deltanet: None });
        if wire.payload_diodes.write_openers.len() != 3 {
            return Err(V2CompilerError::InvalidConfig {
                context: "SQL payload_write_opener",
                reason: "SQL write routing requires three measured DML readouts. Recompile this plan with its checkpoint tokenizer.".into(),
            });
        }
        let (circuit, stage_count) = build_sql_scale_circuit(
            wire.scale_tier,
            &wire.turn_framing,
            wire.d_model,
            wire.aux_layer,
            wire.target_layer,
            &wire.orient_router.margin_assists,
            wire.stance.as_ref(),
            relay_layers,
            &wire.ribbon_bridge,
            wire.gqa_habit_unblend.as_ref(),
            wire.deltanet_observation.as_ref(),
            wire.relational_epistemic_bridge.as_ref(),
            &wire.shared_induction_ledges,
            &wire.payload_diodes,
        )?;
        if wire.causal_stage_count != stage_count {
            return Err(V2CompilerError::InvalidConfig {
                context: "LoweredSqlCircuitPlan::try_from",
                reason: format!(
                    "causal_stage_count {} disagrees with verified circuit stages ({stage_count})",
                    wire.causal_stage_count
                ),
            });
        }
        Ok(Self {
            turn_framing: wire.turn_framing,
            scale_tier: wire.scale_tier,
            harvest_targets: wire.harvest_targets,
            d_model: wire.d_model,
            width_scale: wire.width_scale,
            aux_layer: wire.aux_layer,
            relay_layers: wire.relay_layers,
            target_layer: wire.target_layer,
            causal_stage_count: stage_count,
            circuit,
            stance: wire.stance,
            ribbon_bridge: wire.ribbon_bridge,
            gqa_habit_unblend: wire.gqa_habit_unblend,
            deltanet_observation: wire.deltanet_observation,
            relational_epistemic_bridge: wire.relational_epistemic_bridge,
            orient_router: wire.orient_router,
            shared_induction_ledges: wire.shared_induction_ledges,
            payload_diodes: wire.payload_diodes,
        })
    }
}

impl SqlRecipe {
    /// Rebuild this SQL recipe with `ModePlan:*` GQA copy-head cloaking toggled explicitly.
    pub fn with_cloak_mode_plan(mut self, cloak_mode_plan: bool) -> Result<Self, V2CompilerError> {
        if let Some(ref mut unblend) = self.gqa_habit_unblend {
            unblend.cloak_mode_plan = cloak_mode_plan;
        }
        let relay_layers = self
            .relay_layers
            .unwrap_or(SqlRelayLayers { next_gqa: None, next_deltanet: None });
        let (circuit, stage_count) = build_sql_scale_circuit(
            self.scale_tier,
            &self.turn_framing,
            self.d_model,
            self.aux_layer,
            self.target_layer,
            &self.orient_router.margin_assists,
            self.stance.as_ref(),
            relay_layers,
            &self.ribbon_bridge,
            self.gqa_habit_unblend.as_ref(),
            self.deltanet_observation.as_ref(),
            self.relational_epistemic_bridge.as_ref(),
            &self.shared_induction_ledges,
            &self.payload_diodes,
        )?;
        self.circuit = circuit;
        self.causal_stage_count = stage_count;
        Ok(self)
    }
}

mod readouts;
pub use readouts::{eyelid_disposition, shared_sentence_period_diode_plan, EyelidDisposition};
use readouts::{shared_gqa_habit_unblend_plan, shared_orient_router_plan, shared_ribbon_bridge_plan};
mod elaborate;
use elaborate::build_sql_scale_circuit;
pub use elaborate::{
    elaborate_sql_scale_circuit_plan, SqlRecipeHardware, SqlStanceRecipe, ClipboardPulse, SqlMeasurementDuty,SqlMeasurementLeaf,  SqlRailReceiver,
    shared_payload_span_diode_plan,
};
#[cfg(test)]
mod tests;
