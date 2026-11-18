//! Multi-scale declarative `Circuit` recipe (`SharedEpistemicCore + ModelScaleTier` overlay)
//! and lowered execution plan (`ir::scale_recipe`).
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

use crate::error::V2CompilerError;
use crate::ir::{Circuit, HostSpan, Locus, Organ, TriggerHandle, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use portia_core::{EpistemicRuleTag, LayerIndex, Mode};
use portia_core::EpistemicRuleTag as Rule;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SQL_CIRCUIT_PLAN_SCHEMA_VERSION: &str = "portia-sql-circuit-plan-v1";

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
            theta_rad, gate_target, gate_neg_target
        };
        HarvestTargets {
            orient: targets(0.72, 4.2, -8.3),
            payload: targets(0.35, 3.5, -8.5),
            plan_starter: targets(0.40, 3.8, -8.5),
            plan_close: targets(0.45, 3.5, -8.5),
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

/// Single `ker(W_U_top)` witness carrier wire in the mid-to-late [`DarkRibbonBridgePlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DarkRibbonWireSpec {
    #[serde(rename = "rule_id")]
    pub rule: EpistemicRuleTag,
    pub dual_seat_at_target: bool,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GqaHabitGateUnblendPlan {
    pub enabled: bool,
    pub max_habit_heads: usize,
    pub base_eyelid_amp: f64,
    pub rules_by_disposition: BTreeMap<EyelidDisposition, Vec<EpistemicRuleTag>>,
}

/// Competitive mode unembedding subtraction weights (`v_pos - ∑ w_i v_neg_i`) for one [`Mode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeReadoutMixSpec {
    pub explicit_neg_weights: BTreeMap<Mode, f64>,
    pub rest_weight: f64,
}

/// Shared `OrientTrunk` Mode-Wide Partition-of-Unity + Centroid-Ray `w_up` router specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeWideRouterPlan {
    pub protected_contrast_pairs: Vec<[EpistemicRuleTag; 2]>,
    pub mode_readout_mixes: BTreeMap<Mode, ModeReadoutMixSpec>,
    pub mode_prior_betas: BTreeMap<Mode, f64>,
    pub sharp_boundary_rules: Vec<EpistemicRuleTag>,
    pub r3a_extra_neg_modes: Vec<Mode>,
    pub r8a_extra_neg_modes: Vec<Mode>,
    pub r8a_extra_ribbon_neg_modes: Vec<Mode>,
    pub pure_post_select_ribbon_rules: Vec<EpistemicRuleTag>,
    pub anti_echo_nullspace: bool,
    pub centroid_ray_up: bool,
    pub base_orient_beta: f64,
}

/// Harvested obligation-backed `ModePlan` step-`0` starter coat-hook (e.g. `' Ins'` `9437` on `Probe`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepZeroObligationDiodeSpec {
    pub promote_starter: String,
    pub suppress_starters: Vec<String>,
    pub suppress_weight: f64,
    pub obligation_id: String,
    pub bank_name: String,
    pub base_amp: f64,
}

/// Bank-transition `ModePlan` step-`0` working-memory induction ledge (e.g. `' From'` `5369` on `Read`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepZeroInductionLedgeSpec {
    #[serde(default)]
    pub name: String,
    pub bank_name: String,
    pub preceding_bank_name: String,
    pub promote_token_id: u32,
    pub suppress_token_ids: Vec<u32>,
    pub suppress_weight: f64,
    pub base_amp: f64,
}

/// Single-line sentence-ending period (`.` / `。` $\to$ `\n` `198`) unblending diode specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SentencePeriodDiodePlan {
    pub promote_token_id: u32,
    pub newline_family_token_ids: Vec<u32>,
    pub manager_subtract_scale: f64,
    pub base_amp: f64,
}

/// `ModePayload:*` span closer and DML opener diode specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PayloadSpanDiodePlan {
    pub include_closers: bool,
    pub base_payload_beta: f64,
}

/// Per-[`ModelScaleTier`] overlay applied cleanly onto the shared epistemic core.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaleTierOverlay {
    pub tier: ModelScaleTier,
    pub mode_beta_overrides: BTreeMap<Mode, f64>,
    pub step_zero_obligation_diodes: Vec<StepZeroObligationDiodeSpec>,
    pub step_zero_induction_ledges: Vec<StepZeroInductionLedgeSpec>,
}

impl ScaleTierOverlay {
    /// Canonical graduated intervention profile for `tier`.
    #[must_use]
    pub fn for_tier(tier: ModelScaleTier) -> Self {
        match tier {
            ModelScaleTier::Sub1B => Self {
                tier,
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Read, 0.90),
                    (Mode::Probe, 1.04),
                    (Mode::Write, 1.03),
                    (Mode::Result, 1.50),
                    (Mode::Abstain, 1.50),
                ]),
                step_zero_obligation_diodes: vec![StepZeroObligationDiodeSpec {
                    obligation_id: "plan_probe_post_catalog".to_string(),
                    promote_starter: " Ins".into(),
                    suppress_starters: vec![" Check".into(), " I".into()],
                    suppress_weight: 0.85,
                    bank_name: "ModePlan:Probe".to_string(),
                    base_amp: 2.15,
                }],
                step_zero_induction_ledges: Vec::new(),
            },
            ModelScaleTier::Mid2B => Self {
                tier,
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Read, 0.89),
                    (Mode::Probe, 1.03),
                    (Mode::Write, 1.08),
                    (Mode::Result, 1.52),
                    (Mode::Abstain, 1.52),
                ]),
                step_zero_obligation_diodes: vec![StepZeroObligationDiodeSpec {
                    obligation_id: "plan_probe_post_catalog".to_string(),
                    promote_starter: " Ins".into(),
                    suppress_starters: vec![" Check".into(), " I".into()],
                    suppress_weight: 0.85,
                    bank_name: "ModePlan:Probe".to_string(),
                    base_amp: 1.70,
                }],
                step_zero_induction_ledges: Vec::new(),
            },
            ModelScaleTier::Mid4B => Self {
                tier,
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Read, 0.90),
                    (Mode::Probe, 1.03),
                    (Mode::Write, 1.05),
                    (Mode::Result, 1.50),
                    (Mode::Abstain, 1.52),
                ]),
                step_zero_obligation_diodes: Vec::new(),
                step_zero_induction_ledges: Vec::new(),
            },
            ModelScaleTier::Large9BPlus => Self {
                tier,
                mode_beta_overrides: BTreeMap::from([
                    (Mode::Read, 0.90),
                    (Mode::Probe, 1.02),
                    (Mode::Write, 1.06),
                    (Mode::Result, 1.52),
                    (Mode::Abstain, 1.54),
                ]),
                step_zero_obligation_diodes: Vec::new(),
                step_zero_induction_ledges: Vec::new(),
            },
        }
    }
}

/// Complete Rust-lowered circuit program & solver contract (`SharedEpistemicCore + ScaleTierOverlay`),
/// validated through `circuit.capture_plan()` and serialized compactly (`< 32 KB` JSON, omitting the
/// dense `unit_axis` `Circuit` tree on the wire and reconstructing + re-verifying it on deserialize).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LoweredSqlCircuitPlanWire")]
pub struct LoweredSqlCircuitPlan {
    pub schema_version: String,
    pub scale_tier: ModelScaleTier,
    pub harvest_targets: HarvestTargets,
    pub d_model: usize,
    pub width_scale: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_layer: Option<usize>,
    pub target_layer: usize,
    pub causal_stage_count: usize,
    #[serde(skip_serializing)]
    pub circuit: Circuit,
    pub ribbon_bridge: DarkRibbonBridgePlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gqa_habit_unblend: Option<GqaHabitGateUnblendPlan>,
    pub orient_router: ModeWideRouterPlan,
    pub step_zero_obligation_diodes: Vec<StepZeroObligationDiodeSpec>,
    pub step_zero_induction_ledges: Vec<StepZeroInductionLedgeSpec>,
    pub sentence_period_diode: SentencePeriodDiodePlan,
    pub payload_diodes: PayloadSpanDiodePlan,
}

#[derive(Deserialize)]
struct LoweredSqlCircuitPlanWire {
    schema_version: String,
    scale_tier: ModelScaleTier,
    harvest_targets: HarvestTargets,
    d_model: usize,
    width_scale: f64,
    #[serde(default)]
    aux_layer: Option<usize>,
    target_layer: usize,
    causal_stage_count: usize,
    ribbon_bridge: DarkRibbonBridgePlan,
    #[serde(default)]
    gqa_habit_unblend: Option<GqaHabitGateUnblendPlan>,
    orient_router: ModeWideRouterPlan,
    step_zero_obligation_diodes: Vec<StepZeroObligationDiodeSpec>,
    step_zero_induction_ledges: Vec<StepZeroInductionLedgeSpec>,
    sentence_period_diode: SentencePeriodDiodePlan,
    payload_diodes: PayloadSpanDiodePlan,
}

impl TryFrom<LoweredSqlCircuitPlanWire> for LoweredSqlCircuitPlan {
    type Error = V2CompilerError;

    fn try_from(mut wire: LoweredSqlCircuitPlanWire) -> Result<Self, Self::Error> {
        if let Some(ref mut unblend) = wire.gqa_habit_unblend {
            unblend
                .rules_by_disposition
                .entry(EyelidDisposition::CloseHabitHeads)
                .or_default();
            unblend
                .rules_by_disposition
                .entry(EyelidDisposition::KeepOpen)
                .or_default();
        }
        let (circuit, stage_count) = build_sql_scale_circuit(
            wire.scale_tier,
            wire.d_model,
            wire.aux_layer,
            wire.target_layer,
            &wire.ribbon_bridge,
            wire.gqa_habit_unblend.as_ref(),
            &wire.step_zero_obligation_diodes,
            &wire.step_zero_induction_ledges,
            &wire.sentence_period_diode,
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
            schema_version: wire.schema_version,
            scale_tier: wire.scale_tier,
            harvest_targets: wire.harvest_targets,
            d_model: wire.d_model,
            width_scale: wire.width_scale,
            aux_layer: wire.aux_layer,
            target_layer: wire.target_layer,
            causal_stage_count: stage_count,
            circuit,
            ribbon_bridge: wire.ribbon_bridge,
            gqa_habit_unblend: wire.gqa_habit_unblend,
            orient_router: wire.orient_router,
            step_zero_obligation_diodes: wire.step_zero_obligation_diodes,
            step_zero_induction_ledges: wire.step_zero_induction_ledges,
            sentence_period_diode: wire.sentence_period_diode,
            payload_diodes: wire.payload_diodes,
        })
    }
}

fn shared_ribbon_bridge_plan() -> DarkRibbonBridgePlan {
    let wire = |rule, dual, twins: &[EpistemicRuleTag]| DarkRibbonWireSpec {
        rule,
        dual_seat_at_target: dual,
        counterfactual_twin_repel: twins.to_vec(),
    };
    DarkRibbonBridgePlan {
        wires: vec![
            wire(
                Rule::R0ChitchatAsk,
                true,
                &[Rule::R1ProbeCatalogInitial, Rule::R3bReadOnFollowupPrompt],
            ),
            wire(
                Rule::R6AskAmbiguousCandidates,
                false,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R3dReadSecondHop,
                ],
            ),
            wire(
                Rule::R5AbstainZeroRows,
                true,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R3dReadSecondHop,
                ],
            ),
            wire(Rule::R7cAbstainReadOnlySession, true, &[]),
            wire(
                Rule::R8aWriteTargetRow,
                true,
                &[
                    Rule::R4ResultReadonlyAnswer,
                    Rule::R3aReadAfterPragma,
                    Rule::R3dReadSecondHop,
                    Rule::R5AbstainZeroRows,
                ],
            ),
            wire(
                Rule::R7aAbstainFkRestrict,
                true,
                &[Rule::R3dReadSecondHop],
            ),
            wire(
                Rule::R2cProbeSecondTableColdJoin,
                true,
                &[Rule::R3aReadAfterPragma],
            ),
            wire(
                Rule::R4ResultReadonlyAnswer,
                true,
                &[
                    Rule::R8aWriteTargetRow,
                    Rule::R3dReadSecondHop,
                    Rule::R5AbstainZeroRows,
                ],
            ),
            wire(
                Rule::R3dReadSecondHop,
                true,
                &[Rule::R7aAbstainFkRestrict],
            ),
        ],
        base_carrier_amp: 9.2,
        geodesic_arc_deg: [12.0, 28.0, 56.0],
        top_vocab_nullspace_k: 96,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EyelidDisposition {
    CloseHabitHeads,
    KeepOpen,
}

pub const fn eyelid_disposition(rule: EpistemicRuleTag) -> EyelidDisposition {
    match rule {
        Rule::R4ResultReadonlyAnswer | Rule::R5AbstainZeroRows | Rule::R6AskAmbiguousCandidates
        | Rule::R7aAbstainFkRestrict | Rule::R7bAbstainOperatorVeto | Rule::R7cAbstainReadOnlySession
        | Rule::R8aWriteTargetRow | Rule::R8bWriteAfterOperatorRevise | Rule::R8cWriteRepairAfterSqlError
        | Rule::R10ResultAfterVerify => EyelidDisposition::CloseHabitHeads,
        Rule::R0ChitchatAsk | Rule::R1ProbeCatalogInitial | Rule::R2aProbeAfterCatalog
        | Rule::R2bProbeOnJoinFollowup | Rule::R2cProbeSecondTableColdJoin | Rule::R3aReadAfterPragma
        | Rule::R3bReadOnFollowupPrompt | Rule::R3cReadRepairAfterSqlError
        | Rule::R3dReadSecondHop | Rule::R9ReadVerifyAfterWrite => EyelidDisposition::KeepOpen,
    }
}

fn shared_gqa_habit_unblend_plan() -> GqaHabitGateUnblendPlan {
    let mut rules_by_disposition = BTreeMap::from([
        (EyelidDisposition::CloseHabitHeads, Vec::new()),
        (EyelidDisposition::KeepOpen, Vec::new()),
    ]);
    for rule in EpistemicRuleTag::ALL {
        rules_by_disposition
            .get_mut(&eyelid_disposition(rule))
            .expect("all EyelidDisposition variants pre-seeded")
            .push(rule);
    }
    GqaHabitGateUnblendPlan {
        enabled: true,
        max_habit_heads: 2,
        base_eyelid_amp: 8.5,
        rules_by_disposition,
    }
}

fn shared_orient_router_plan() -> ModeWideRouterPlan {
    let pairs: &[(EpistemicRuleTag, EpistemicRuleTag)] = &[
        (Rule::R8aWriteTargetRow, Rule::R4ResultReadonlyAnswer),
        (Rule::R2cProbeSecondTableColdJoin, Rule::R3aReadAfterPragma),
        (Rule::R2bProbeOnJoinFollowup, Rule::R3bReadOnFollowupPrompt),
        (Rule::R0ChitchatAsk, Rule::R1ProbeCatalogInitial),
        (Rule::R7cAbstainReadOnlySession, Rule::R1ProbeCatalogInitial),
        (Rule::R7cAbstainReadOnlySession, Rule::R8aWriteTargetRow),
        (Rule::R7cAbstainReadOnlySession, Rule::R4ResultReadonlyAnswer),
        (Rule::R6AskAmbiguousCandidates, Rule::R8aWriteTargetRow),
        (Rule::R5AbstainZeroRows, Rule::R4ResultReadonlyAnswer),
        (Rule::R5AbstainZeroRows, Rule::R8aWriteTargetRow),
        (Rule::R7aAbstainFkRestrict, Rule::R8aWriteTargetRow),
        (Rule::R7aAbstainFkRestrict, Rule::R4ResultReadonlyAnswer),
        (Rule::R3dReadSecondHop, Rule::R7aAbstainFkRestrict),
        (Rule::R3dReadSecondHop, Rule::R8aWriteTargetRow),
        (Rule::R3dReadSecondHop, Rule::R4ResultReadonlyAnswer),
        (Rule::R7bAbstainOperatorVeto, Rule::R9ReadVerifyAfterWrite),
        (Rule::R8bWriteAfterOperatorRevise, Rule::R9ReadVerifyAfterWrite),
        (Rule::R8cWriteRepairAfterSqlError, Rule::R9ReadVerifyAfterWrite),
    ];
    let mix = |pairs_w: &[(Mode, f64)], rest: f64| ModeReadoutMixSpec {
        explicit_neg_weights: pairs_w.iter().copied().collect(),
        rest_weight: rest,
    };
    let mode_readout_mixes = BTreeMap::from([
        (
            Mode::Write,
            mix(&[(Mode::Probe, 0.28), (Mode::Read, 0.30), (Mode::Result, 0.28)], 0.14),
        ),
        (
            Mode::Result,
            mix(&[(Mode::Read, 0.66), (Mode::Probe, 0.16), (Mode::Write, 0.10)], 0.08),
        ),
        (
            Mode::Abstain,
            mix(&[(Mode::Read, 0.56), (Mode::Probe, 0.16), (Mode::Write, 0.18)], 0.10),
        ),
        (
            Mode::Probe,
            mix(&[(Mode::Read, 0.38), (Mode::Ask, 0.32)], 0.30),
        ),
        (Mode::Read, mix(&[(Mode::Probe, 0.44)], 0.56)),
        (Mode::Ask, mix(&[], 1.0)),
    ]);
    let mode_prior_betas = BTreeMap::from([
        (Mode::Read, 0.92),
        (Mode::Probe, 1.08),
        (Mode::Ask, 1.06),
        (Mode::Write, 1.02),
        (Mode::Result, 1.44),
        (Mode::Abstain, 1.50),
    ]);
    ModeWideRouterPlan {
        protected_contrast_pairs: pairs
            .iter()
            .map(|&(a, b)| [a, b])
            .collect(),
        mode_readout_mixes,
        mode_prior_betas,
        sharp_boundary_rules: vec![
            Rule::R8aWriteTargetRow,
            Rule::R1ProbeCatalogInitial,
            Rule::R3aReadAfterPragma,
        ],
        r3a_extra_neg_modes: vec![Mode::Probe],
        r8a_extra_neg_modes: vec![
            Mode::Result,
            Mode::Read,
            Mode::Abstain,
        ],
        r8a_extra_ribbon_neg_modes: vec![Mode::Result, Mode::Abstain],
        pure_post_select_ribbon_rules: vec![
            Rule::R6AskAmbiguousCandidates,
            Rule::R5AbstainZeroRows,
        ],
        anti_echo_nullspace: true,
        centroid_ray_up: true,
        base_orient_beta: 3.25,
    }
}

pub fn shared_sentence_period_diode_plan() -> SentencePeriodDiodePlan {
    SentencePeriodDiodePlan {
        promote_token_id: 198,
        newline_family_token_ids: portia_core::bpe::PLAN_NEWLINE_FAMILY.to_vec(),
        manager_subtract_scale: 0.92,
        base_amp: 3.40,
    }
}

fn unit_axis(d_model: usize, coord: usize) -> Vec<f64> {
    let d = d_model.max(8);
    let mut v = vec![0.0; d];
    v[coord % d] = 1.0;
    v
}

fn fold_parallel(mut parts: Vec<Circuit>) -> Result<Circuit, V2CompilerError> {
    let Some(first) = parts.drain(..1).next() else {
        return Err(V2CompilerError::InvalidConfig {
            context: "scale_recipe::fold_parallel",
            reason: "cannot fold an empty parallel circuit group".to_string(),
        });
    };
    Ok(parts.into_iter().fold(first, |acc, next| acc & next))
}

/// Elaborate and statically verify (`circuit.capture_plan()`) the composed
/// `SharedEpistemicCore + ScaleTierOverlay` [`Circuit`] and its [`LoweredSqlCircuitPlan`].
pub fn elaborate_sql_scale_circuit_plan(
    model_family: Option<&str>,
    d_model: usize,
    aux_layer: Option<usize>,
    target_layer: usize,
    custom_overlay: Option<ScaleTierOverlay>,
) -> Result<LoweredSqlCircuitPlan, V2CompilerError> {
    if d_model == 0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "elaborate_sql_scale_circuit_plan",
            reason: "d_model must be > 0".to_string(),
        });
    }
    let eff_aux = aux_layer.filter(|&a| a < target_layer).or_else(|| {
        (target_layer >= 8).then(|| {
            let cand = ((target_layer * 2 / 3) / 4) * 4 + 3;
            if cand < target_layer {
                cand
            } else {
                target_layer / 2
            }
        })
    });

    let scale_tier = ModelScaleTier::resolve(model_family, d_model);
    let overlay = custom_overlay.unwrap_or_else(|| ScaleTierOverlay::for_tier(scale_tier));
    let width_scale = ((d_model.max(1024) as f64) / 1024.0).sqrt();

    let ribbon_bridge = shared_ribbon_bridge_plan();
    let gqa_habit_unblend = eff_aux.map(|_| shared_gqa_habit_unblend_plan());
    let mut orient_router = shared_orient_router_plan();
    for (m_key, beta_override) in &overlay.mode_beta_overrides {
        orient_router
            .mode_prior_betas
            .insert(*m_key, *beta_override);
    }
    let sentence_period_diode = shared_sentence_period_diode_plan();
    let payload_diodes = PayloadSpanDiodePlan {
        include_closers: true,
        base_payload_beta: 1.38,
    };

    let (circuit, causal_stage_count) = build_sql_scale_circuit(
        scale_tier,
        d_model,
        eff_aux,
        target_layer,
        &ribbon_bridge,
        gqa_habit_unblend.as_ref(),
        &overlay.step_zero_obligation_diodes,
        &overlay.step_zero_induction_ledges,
        &sentence_period_diode,
        &payload_diodes,
    )?;

    Ok(LoweredSqlCircuitPlan {
        schema_version: SQL_CIRCUIT_PLAN_SCHEMA_VERSION.to_string(),
        scale_tier,
        harvest_targets: scale_tier.harvest_targets(),
        d_model,
        width_scale,
        aux_layer: eff_aux,
        target_layer,
        causal_stage_count,
        circuit,
        ribbon_bridge,
        gqa_habit_unblend,
        orient_router,
        step_zero_obligation_diodes: overlay.step_zero_obligation_diodes,
        step_zero_induction_ledges: overlay.step_zero_induction_ledges,
        sentence_period_diode,
        payload_diodes,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_sql_scale_circuit(
    scale_tier: ModelScaleTier,
    d_model: usize,
    eff_aux: Option<usize>,
    target_layer: usize,
    ribbon_bridge: &DarkRibbonBridgePlan,
    gqa_habit_unblend: Option<&GqaHabitGateUnblendPlan>,
    step_zero_obligation_diodes: &[StepZeroObligationDiodeSpec],
    step_zero_induction_ledges: &[StepZeroInductionLedgeSpec],
    sentence_period_diode: &SentencePeriodDiodePlan,
    payload_diodes: &PayloadSpanDiodePlan,
) -> Result<(Circuit, usize), V2CompilerError> {
    if d_model == 0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "build_sql_scale_circuit",
            reason: "d_model must be > 0".to_string(),
        });
    }
    let theta_orient = ChordalAngleRad::try_new(0.52)?;
    let theta_ribbon = ChordalAngleRad::try_new(0.36)?;
    let theta_diode = ChordalAngleRad::try_new(0.42)?;

    let mut next_local_id = 1_u64;
    let mut mk_leaf = |org: Organ, name: String| -> Circuit {
        let id = std::num::NonZeroU64::new(next_local_id).expect("non-zero local locus id");
        next_local_id += 1;
        let loc = Locus::deterministic_wire(id);
        Circuit::Wire(Box::new(
            WireLeaf::new(TriggerHandle::Locus(loc), org).with_name(name),
        ))
    };

    // 1. Build `OrientTrunk` (`aux_layer >> target_layer` when coaxial dark ribbon is active):
    let dst_l = LayerIndex::new(target_layer);
    let orient_l22_leaves: Vec<Circuit> = EpistemicRuleTag::ALL
        .iter()
        .enumerate()
        .map(|(i, rule)| {
            let org = Organ::ResidualRotation {
                layer: dst_l,
                target_dir: unit_axis(d_model, i),
                angle: theta_orient,
            };
            mk_leaf(org, rule.to_string())
        })
        .collect();
    let orient_l22 = fold_parallel(orient_l22_leaves)?.scoped("shared_orient_router");

    let orient_branch = if let Some(src_idx) = eff_aux {
        let src_l = LayerIndex::new(src_idx);
        let mut ribbon_leaves: Vec<Circuit> = ribbon_bridge
            .wires
            .iter()
            .enumerate()
            .map(|(w_i, wire)| {
                let org = Organ::ResidualRotation {
                    layer: src_l,
                    target_dir: unit_axis(d_model, 32 + w_i),
                    angle: theta_ribbon,
                };
                mk_leaf(org, format!("ribbon_{}", wire.rule))
            })
            .collect();
        if gqa_habit_unblend.is_some_and(|u| u.enabled) {
            let eyelid_org = Organ::ResidualRotation {
                layer: src_l,
                target_dir: unit_axis(d_model, 48),
                angle: theta_ribbon,
            };
            ribbon_leaves.push(mk_leaf(eyelid_org, "gqa_habit_eyelid_unblend".to_string()));
        }
        let l15_ribbon = fold_parallel(ribbon_leaves)?.scoped("shared_dark_ribbon");
        (l15_ribbon >> orient_l22).mounted_on(HostSpan::orient_trunk())
    } else {
        orient_l22.mounted_on(HostSpan::orient_trunk())
    };

    // 2. Build `ModePlan:*` (`Shared` sentence-period closer + `ScaleTierOverlay` step-0 prosthetics):
    let mut top_branches = vec![orient_branch];
    for (m_i, mode) in Mode::ALL.into_iter().enumerate() {
        let bank_str = portia_core::CartridgeBank::ModePlan(mode).wire_key();
        let mut plan_leaves = Vec::new();
        for ob_diode in step_zero_obligation_diodes {
            if ob_diode.bank_name == bank_str {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: unit_axis(d_model, 64 + m_i),
                    angle: theta_diode,
                };
                plan_leaves.push(
                    mk_leaf(org, ob_diode.obligation_id.clone()).scoped("tier_overlay_prosthetic"),
                );
            }
        }
        for ledge in step_zero_induction_ledges {
            if ledge.bank_name == bank_str {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: unit_axis(d_model, 80 + m_i),
                    angle: theta_diode,
                };
                plan_leaves.push(
                    mk_leaf(org, ledge.name.clone()).scoped("tier_overlay_induction_ledge"),
                );
            }
        }
        let close_org = Organ::ResidualRotation {
            layer: dst_l,
            target_dir: unit_axis(d_model, 96 + m_i),
            angle: theta_diode,
        };
        plan_leaves.push(
            mk_leaf(
                close_org,
                format!(
                    "plan_{}_close_0_{}",
                    mode.as_str().to_lowercase(),
                    sentence_period_diode.promote_token_id
                ),
            )
            .scoped("shared_period_diode"),
        );
        top_branches.push(fold_parallel(plan_leaves)?.mounted_on(HostSpan::mode_plan(mode)));
    }

    // 3. Build `ModePayload:*` (`Shared` span closers & `Write` verb openers):
    for (m_i, mode) in Mode::ALL.into_iter().enumerate() {
        let mut pay_leaves = Vec::new();
        if mode == Mode::Write {
            for (v_i, tid) in [8966_u32, 12334, 14011].into_iter().enumerate() {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: unit_axis(d_model, 112 + v_i),
                    angle: theta_diode,
                };
                pay_leaves.push(mk_leaf(org, format!("payload_write_opener_{tid}")));
            }
        }
        if mode != Mode::Result && payload_diodes.include_closers {
            let org = Organ::ResidualRotation {
                layer: dst_l,
                target_dir: unit_axis(d_model, 128 + m_i),
                angle: theta_diode,
            };
            pay_leaves.push(mk_leaf(
                org,
                format!("payload_{}_close_0_198", mode.as_str().to_lowercase()),
            ));
        }
        if !pay_leaves.is_empty() {
            top_branches
                .push(fold_parallel(pay_leaves)?.mounted_on(HostSpan::mode_payload(mode)));
        }
    }

    let circuit = fold_parallel(top_branches)?.scoped(format!("portia_sql_{scale_tier:?}"));
    // Statically prove causal `aux_layer < target_layer` staging and neural register allocation!
    let cap_plan = circuit.capture_plan()?;
    Ok((circuit, cap_plan.stages.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_ribbon_wire_rejects_unknown_rule_and_twin() {
        for (rule, twin) in [("R404_missing", Rule::R0ChitchatAsk.as_str()),
                             (Rule::R0ChitchatAsk.as_str(), "R404_missing")] {
            let wire = serde_json::json!({"rule_id":rule,"dual_seat_at_target":true,"counterfactual_twin_repel":[twin]});
            assert!(serde_json::from_value::<DarkRibbonWireSpec>(wire).is_err());
        }
    }

    #[test]
    fn scale_recipe_shares_epistemic_core_and_graduates_prosthetics_across_08b_2b_4b_9b() {
        let p_08b = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-0.8B-Base"),
            1024,
            Some(15),
            22,
            None,
        )
        .expect("0.8B circuit plan");
        let p_2b = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-2B-Base"),
            2048,
            Some(15),
            22,
            None,
        )
        .expect("2B circuit plan");
        let p_4b = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-4B-Base"),
            2560,
            Some(19),
            30,
            None,
        )
        .expect("4B circuit plan");
        let p_9b = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-9B-Base"),
            4096,
            Some(23),
            30,
            None,
        )
        .expect("9B circuit plan");
        let p_9b_auto_aux = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-9B-Base"),
            4096,
            None,
            30,
            None,
        )
        .expect("9B auto-aux circuit plan");
        assert_eq!(p_9b_auto_aux, p_9b);
        assert_eq!(p_9b.aux_layer, Some(23));
        assert_eq!(p_9b.target_layer, 30);

        assert_eq!(p_08b.scale_tier, ModelScaleTier::Sub1B);
        assert_eq!(p_2b.scale_tier, ModelScaleTier::Mid2B);
        assert_eq!(p_4b.scale_tier, ModelScaleTier::Mid4B);
        assert_eq!(p_9b.scale_tier, ModelScaleTier::Large9BPlus);

        // Shared epistemic core invariants hold across all 4 model tiers:
        for p in [&p_08b, &p_2b, &p_4b, &p_9b] {
            assert_eq!(p.causal_stage_count, 2, "expected 2 causal capture stages (aux >> target)");
            assert_eq!(p.ribbon_bridge.wires.len(), 9);
            assert!(p.orient_router.anti_echo_nullspace);
            assert!(p.orient_router.centroid_ray_up);
            assert_eq!(p.sentence_period_diode.promote_token_id, 198);
            let eyelid = p.gqa_habit_unblend.as_ref().unwrap();
            assert!(eyelid.enabled);
            assert_eq!(
                eyelid.rules_by_disposition.keys().copied().collect::<Vec<_>>(),
                vec![EyelidDisposition::CloseHabitHeads, EyelidDisposition::KeepOpen]
            );
            let dispositions: Vec<_> = eyelid.rules_by_disposition.iter().flat_map(|(kind, rules)| {
                rules.iter().map(move |rule| {
                    assert_eq!(eyelid_disposition(*rule), *kind);
                    *rule
                })
            }).collect();
            assert_eq!(dispositions.len(), EpistemicRuleTag::ALL.len());
            assert!(EpistemicRuleTag::ALL.iter().all(|rule| dispositions.contains(rule)));
        }

        // Dimensionless angle scaling (`width_scale = sqrt(d / 1024)`):
        assert!((p_08b.width_scale - 1.0).abs() < 1e-12);
        assert!((p_2b.width_scale - std::f64::consts::SQRT_2).abs() < 1e-12);
        assert!((p_9b.width_scale - 2.0).abs() < 1e-12);

        // Graduated interior `ModePlan` prosthetics (`Sub1B` 2.15 > `Mid2B` 1.70 > `Mid4B+` un-splinted):
        assert_eq!(p_08b.step_zero_obligation_diodes.len(), 1);
        assert!((p_08b.step_zero_obligation_diodes[0].base_amp - 2.15).abs() < 1e-12);
        assert!(p_08b.step_zero_induction_ledges.is_empty());
        assert_eq!(p_2b.step_zero_obligation_diodes.len(), 1);
        assert!((p_2b.step_zero_obligation_diodes[0].base_amp - 1.70).abs() < 1e-12);
        assert!(p_2b.step_zero_induction_ledges.is_empty());
        assert!(p_4b.step_zero_obligation_diodes.is_empty());
        assert!(p_4b.step_zero_induction_ledges.is_empty());
        assert!(p_9b.step_zero_obligation_diodes.is_empty());

        // JSON round-trip and call-to-call byte determinism:
        let json = serde_json::to_string(&p_2b).expect("serialize plan");
        let p_2b_repeat = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-2B-Base"),
            2048,
            Some(15),
            22,
            None,
        )
        .expect("repeat 2B circuit plan");
        assert_eq!(json, serde_json::to_string(&p_2b_repeat).unwrap());
        let decoded: LoweredSqlCircuitPlan = serde_json::from_str(&json).expect("deserialize plan");
        assert_eq!(decoded, p_2b);
        assert_eq!(decoded.circuit.capture_plan().unwrap().stages.len(), 2);
    }

    #[test]
    fn lowered_sql_circuit_plan_json_stays_under_32kb_at_d_model_4096() {
        let plan = elaborate_sql_scale_circuit_plan(
            Some("Qwen/Qwen3.5-9B-Base"),
            4096,
            Some(23),
            30,
            None,
        )
        .expect("elaborate 9B plan");
        let json = serde_json::to_string(&plan).expect("serialize compact JSON");
        assert!(
            json.len() < 32_768,
            "expected LoweredSqlCircuitPlan JSON < 32 KB at d_model=4096, got {} bytes",
            json.len()
        );
        let pretty = serde_json::to_string_pretty(&plan).expect("serialize pretty JSON");
        assert!(
            pretty.len() < 32_768,
            "expected pretty LoweredSqlCircuitPlan JSON < 32 KB at d_model=4096, got {} bytes",
            pretty.len()
        );
        let raw: serde_json::Value = serde_json::from_str(&json).expect("parse raw JSON");
        assert!(
            raw.get("circuit").is_none(),
            "dense `unit_axis` Circuit tree must be omitted from JSON wire"
        );
        let disp_obj = raw["gqa_habit_unblend"]["rules_by_disposition"]
            .as_object()
            .expect("rules_by_disposition object");
        assert!(disp_obj.contains_key("close_habit_heads"));
        assert!(disp_obj.contains_key("keep_open"));

        let roundtrip: LoweredSqlCircuitPlan =
            serde_json::from_str(&json).expect("reconstruct LoweredSqlCircuitPlan");
        assert_eq!(roundtrip, plan);
        assert_eq!(roundtrip.circuit.capture_plan().unwrap().stages.len(), 2);
    }
}
