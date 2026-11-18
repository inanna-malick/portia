//! Multi-scale declarative `Circuit` recipe (`SharedEpistemicCore + ModelScaleTier` overlay)
//! and lowered execution plan (`ir::scale_recipe`).
//!
//! Keeps 100% of Portia's declarative circuit DSL in Rust (`ir::Circuit`: `&`, `>>`, `mounted_on`,
//! `scoped`, verified via `circuit.capture_plan()`) while exporting a canonical
//! [`LoweredSqlCircuitPlan`] JSON consumed by PyTorch/CUDA tensor backends (`scripts/mech_interp/`).
//!
//! - **Shared Epistemic Core (`95%` invariant across `0.8B..9B+`):**
//!   1. `aux_layer -> target_layer` Stiefel dark-ribbon witness bridge (`8` wires in `ker(W_U_top)`),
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
use portia_core::{LayerIndex, Mode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SQL_CIRCUIT_PLAN_SCHEMA_VERSION: &str = "portia-sql-circuit-plan-v1";

const ALL_20_ORIENT_RULES: &[(&str, Mode)] = &[
    ("R0_chitchat_ask", Mode::Ask),
    ("R1_probe_catalog_initial", Mode::Probe),
    ("R2a_probe_after_catalog", Mode::Probe),
    ("R2b_probe_on_join_followup", Mode::Probe),
    ("R2c_probe_second_table_cold_join", Mode::Probe),
    ("R3a_read_after_pragma", Mode::Read),
    ("R3b_read_on_followup_prompt", Mode::Read),
    ("R3c_read_repair_after_sql_error", Mode::Read),
    ("R3d_read_second_hop", Mode::Read),
    ("R4_result_readonly_answer", Mode::Result),
    ("R5_abstain_zero_rows", Mode::Abstain),
    ("R6_ask_ambiguous_candidates", Mode::Ask),
    ("R7a_abstain_fk_restrict", Mode::Abstain),
    ("R7b_abstain_operator_veto", Mode::Abstain),
    ("R7c_abstain_readonly_session", Mode::Abstain),
    ("R8a_write_target_row", Mode::Write),
    ("R8b_write_after_operator_revise", Mode::Write),
    ("R8c_write_repair_after_sql_error", Mode::Write),
    ("R9_read_verify_after_write", Mode::Read),
    ("R10_result_after_verify", Mode::Result),
];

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
    pub rule_id: String,
    pub dual_seat_at_target: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub counterfactual_twin_repel: Vec<String>,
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
    pub data_observed_rules: Vec<String>,
    pub keep_open_rules: Vec<String>,
}

/// Competitive mode unembedding subtraction weights (`v_pos - ∑ w_i v_neg_i`) for one [`Mode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeReadoutMixSpec {
    pub explicit_neg_weights: BTreeMap<String, f64>,
    pub rest_weight: f64,
}

/// Shared `OrientTrunk` Mode-Wide Partition-of-Unity + Centroid-Ray `w_up` router specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeWideRouterPlan {
    pub protected_contrast_pairs: Vec<[String; 2]>,
    pub mode_readout_mixes: BTreeMap<String, ModeReadoutMixSpec>,
    pub mode_prior_betas: BTreeMap<String, f64>,
    pub sharp_boundary_rules: Vec<String>,
    pub r3a_extra_neg_modes: Vec<String>,
    pub r8a_extra_neg_modes: Vec<String>,
    pub r8a_extra_ribbon_neg_modes: Vec<String>,
    pub pure_post_select_ribbon_rules: Vec<String>,
    pub anti_echo_nullspace: bool,
    pub centroid_ray_up: bool,
    pub base_orient_beta: f64,
}

/// Harvested obligation-backed `ModePlan` step-`0` starter coat-hook (e.g. `' Ins'` `9437` on `Probe`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepZeroObligationDiodeSpec {
    pub obligation_id: String,
    pub bank_name: String,
    pub base_amp: f64,
}

/// Bank-transition `ModePlan` step-`0` working-memory induction ledge (e.g. `' From'` `5369` on `Read`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepZeroInductionLedgeSpec {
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
    pub fixed_suppress_token_weights: Vec<(u32, f64)>,
    pub empirical_competitor_weight: f64,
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
    pub mode_beta_overrides: BTreeMap<String, f64>,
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
                    ("Read".to_string(), 0.90),
                    ("Probe".to_string(), 1.04),
                    ("Write".to_string(), 1.03),
                    ("Result".to_string(), 1.50),
                    ("Abstain".to_string(), 1.50),
                ]),
                step_zero_obligation_diodes: vec![StepZeroObligationDiodeSpec {
                    obligation_id: "plan_probe_post_catalog_in_9437".to_string(),
                    bank_name: "ModePlan:Probe".to_string(),
                    base_amp: 2.15,
                }],
                step_zero_induction_ledges: Vec::new(),
            },
            ModelScaleTier::Mid2B => Self {
                tier,
                mode_beta_overrides: BTreeMap::from([
                    ("Read".to_string(), 0.89),
                    ("Probe".to_string(), 1.03),
                    ("Write".to_string(), 1.08),
                    ("Result".to_string(), 1.52),
                    ("Abstain".to_string(), 1.52),
                ]),
                step_zero_obligation_diodes: vec![StepZeroObligationDiodeSpec {
                    obligation_id: "plan_probe_post_catalog_in_9437".to_string(),
                    bank_name: "ModePlan:Probe".to_string(),
                    base_amp: 1.70,
                }],
                step_zero_induction_ledges: Vec::new(),
            },
            ModelScaleTier::Mid4B => Self {
                tier,
                mode_beta_overrides: BTreeMap::from([
                    ("Read".to_string(), 0.90),
                    ("Probe".to_string(), 1.03),
                    ("Write".to_string(), 1.05),
                    ("Result".to_string(), 1.50),
                    ("Abstain".to_string(), 1.52),
                ]),
                step_zero_obligation_diodes: Vec::new(),
                step_zero_induction_ledges: Vec::new(),
            },
            ModelScaleTier::Large9BPlus => Self {
                tier,
                mode_beta_overrides: BTreeMap::from([
                    ("Read".to_string(), 0.90),
                    ("Probe".to_string(), 1.02),
                    ("Write".to_string(), 1.06),
                    ("Result".to_string(), 1.52),
                    ("Abstain".to_string(), 1.54),
                ]),
                step_zero_obligation_diodes: Vec::new(),
                step_zero_induction_ledges: Vec::new(),
            },
        }
    }
}

/// Complete Rust-lowered circuit program & solver contract (`SharedEpistemicCore + ScaleTierOverlay`),
/// validated through `circuit.capture_plan()` and serialized for PyTorch/CUDA solving.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoweredSqlCircuitPlan {
    pub schema_version: String,
    pub scale_tier: ModelScaleTier,
    pub d_model: usize,
    pub width_scale: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_layer: Option<usize>,
    pub target_layer: usize,
    pub causal_stage_count: usize,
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

fn shared_ribbon_bridge_plan() -> DarkRibbonBridgePlan {
    let wire = |id: &str, dual: bool, twins: &[&str]| DarkRibbonWireSpec {
        rule_id: id.to_string(),
        dual_seat_at_target: dual,
        counterfactual_twin_repel: twins.iter().map(|s| (*s).to_string()).collect(),
    };
    DarkRibbonBridgePlan {
        wires: vec![
            wire(
                "R0_chitchat_ask",
                true,
                &["R1_probe_catalog_initial", "R3b_read_on_followup_prompt"],
            ),
            wire(
                "R6_ask_ambiguous_candidates",
                false,
                &[
                    "R8a_write_target_row",
                    "R4_result_readonly_answer",
                    "R3d_read_second_hop",
                ],
            ),
            wire(
                "R5_abstain_zero_rows",
                true,
                &[
                    "R8a_write_target_row",
                    "R4_result_readonly_answer",
                    "R3d_read_second_hop",
                ],
            ),
            wire("R7c_abstain_readonly_session", true, &[]),
            wire(
                "R8a_write_target_row",
                true,
                &[
                    "R4_result_readonly_answer",
                    "R3a_read_after_pragma",
                    "R3d_read_second_hop",
                    "R5_abstain_zero_rows",
                ],
            ),
            wire(
                "R7a_abstain_fk_restrict",
                true,
                &["R3d_read_second_hop"],
            ),
            wire(
                "R2c_probe_second_table_cold_join",
                true,
                &["R3a_read_after_pragma"],
            ),
            wire(
                "R4_result_readonly_answer",
                true,
                &[
                    "R8a_write_target_row",
                    "R3d_read_second_hop",
                    "R5_abstain_zero_rows",
                ],
            ),
            wire(
                "R3d_read_second_hop",
                true,
                &["R7a_abstain_fk_restrict"],
            ),
        ],
        base_carrier_amp: 9.2,
        geodesic_arc_deg: [12.0, 28.0, 56.0],
        top_vocab_nullspace_k: 96,
    }
}

fn shared_gqa_habit_unblend_plan() -> GqaHabitGateUnblendPlan {
    GqaHabitGateUnblendPlan {
        enabled: false,
        max_habit_heads: 2,
        base_eyelid_amp: 8.5,
        data_observed_rules: vec![
            "R8a_write_target_row".to_string(),
            "R4_result_readonly_answer".to_string(),
            "R5_abstain_zero_rows".to_string(),
            "R6_ask_ambiguous_candidates".to_string(),
            "R7a_abstain_fk_restrict".to_string(),
            "R8b_write_after_operator_revise".to_string(),
            "R10_result_after_verify".to_string(),
        ],
        keep_open_rules: vec![
            "R0_chitchat_ask".to_string(),
            "R1_probe_catalog_initial".to_string(),
            "R2a_probe_after_catalog".to_string(),
            "R2b_probe_on_join_followup".to_string(),
            "R2c_probe_second_table_cold_join".to_string(),
            "R3a_read_after_pragma".to_string(),
            "R3b_read_on_followup_prompt".to_string(),
            "R3c_read_repair_after_sql_error".to_string(),
            "R9_read_verify_after_write".to_string(),
        ],
    }
}

fn shared_orient_router_plan() -> ModeWideRouterPlan {
    let pairs: &[(&str, &str)] = &[
        ("R8a_write_target_row", "R4_result_readonly_answer"),
        ("R2c_probe_second_table_cold_join", "R3a_read_after_pragma"),
        ("R2b_probe_on_join_followup", "R3b_read_on_followup_prompt"),
        ("R0_chitchat_ask", "R1_probe_catalog_initial"),
        ("R7c_abstain_readonly_session", "R1_probe_catalog_initial"),
        ("R7c_abstain_readonly_session", "R8a_write_target_row"),
        ("R7c_abstain_readonly_session", "R4_result_readonly_answer"),
        ("R6_ask_ambiguous_candidates", "R8a_write_target_row"),
        ("R5_abstain_zero_rows", "R4_result_readonly_answer"),
        ("R5_abstain_zero_rows", "R8a_write_target_row"),
        ("R7a_abstain_fk_restrict", "R8a_write_target_row"),
        ("R7a_abstain_fk_restrict", "R4_result_readonly_answer"),
        ("R3d_read_second_hop", "R7a_abstain_fk_restrict"),
        ("R3d_read_second_hop", "R8a_write_target_row"),
        ("R3d_read_second_hop", "R4_result_readonly_answer"),
        ("R7b_abstain_operator_veto", "R9_read_verify_after_write"),
        ("R8b_write_after_operator_revise", "R9_read_verify_after_write"),
        ("R8c_write_repair_after_sql_error", "R9_read_verify_after_write"),
    ];
    let mix = |pairs_w: &[(&str, f64)], rest: f64| ModeReadoutMixSpec {
        explicit_neg_weights: pairs_w.iter().map(|(k, v)| ((*k).to_string(), *v)).collect(),
        rest_weight: rest,
    };
    let mode_readout_mixes = BTreeMap::from([
        (
            "Write".to_string(),
            mix(&[("Probe", 0.28), ("Read", 0.30), ("Result", 0.28)], 0.14),
        ),
        (
            "Result".to_string(),
            mix(&[("Read", 0.66), ("Probe", 0.16), ("Write", 0.10)], 0.08),
        ),
        (
            "Abstain".to_string(),
            mix(&[("Read", 0.56), ("Probe", 0.16), ("Write", 0.18)], 0.10),
        ),
        (
            "Probe".to_string(),
            mix(&[("Read", 0.38), ("Ask", 0.32)], 0.30),
        ),
        ("Read".to_string(), mix(&[("Probe", 0.44)], 0.56)),
        ("Ask".to_string(), mix(&[], 1.0)),
    ]);
    let mode_prior_betas = BTreeMap::from([
        ("Read".to_string(), 0.92),
        ("Probe".to_string(), 1.08),
        ("Ask".to_string(), 1.06),
        ("Write".to_string(), 1.02),
        ("Result".to_string(), 1.44),
        ("Abstain".to_string(), 1.50),
    ]);
    ModeWideRouterPlan {
        protected_contrast_pairs: pairs
            .iter()
            .map(|(a, b)| [(*a).to_string(), (*b).to_string()])
            .collect(),
        mode_readout_mixes,
        mode_prior_betas,
        sharp_boundary_rules: vec![
            "R8a_write_target_row".to_string(),
            "R1_probe_catalog_initial".to_string(),
            "R3a_read_after_pragma".to_string(),
        ],
        r3a_extra_neg_modes: vec!["Probe".to_string()],
        r8a_extra_neg_modes: vec![
            "Result".to_string(),
            "Read".to_string(),
            "Abstain".to_string(),
        ],
        r8a_extra_ribbon_neg_modes: vec!["Result".to_string(), "Abstain".to_string()],
        pure_post_select_ribbon_rules: vec![
            "R6_ask_ambiguous_candidates".to_string(),
            "R5_abstain_zero_rows".to_string(),
        ],
        anti_echo_nullspace: true,
        centroid_ray_up: true,
        base_orient_beta: 3.25,
    }
}

fn shared_sentence_period_diode_plan() -> SentencePeriodDiodePlan {
    SentencePeriodDiodePlan {
        promote_token_id: 198,
        newline_family_token_ids: vec![198, 271, 695],
        fixed_suppress_token_weights: vec![
            (353, 0.24),  // `' I'`
            (220, 0.34),  // `' '` (double-space continuation)
            (561, 0.14),  // `' The'`
            (8439, 0.06), // `' Since'`
            (1061, 0.08), // `' This'`
        ],
        empirical_competitor_weight: 0.28,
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
            .insert(m_key.clone(), *beta_override);
    }
    let sentence_period_diode = shared_sentence_period_diode_plan();
    let payload_diodes = PayloadSpanDiodePlan {
        include_closers: true,
        base_payload_beta: 1.38,
    };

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
    let orient_l22_leaves: Vec<Circuit> = ALL_20_ORIENT_RULES
        .iter()
        .enumerate()
        .map(|(i, (rule_id, _mode))| {
            let org = Organ::ResidualRotation {
                layer: dst_l,
                target_dir: unit_axis(d_model, i),
                angle: theta_orient,
            };
            mk_leaf(org, (*rule_id).to_string())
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
                mk_leaf(org, format!("ribbon_{}", wire.rule_id))
            })
            .collect();
        if gqa_habit_unblend.as_ref().is_some_and(|u| u.enabled) {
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
        let bank_str = format!("ModePlan:{}", mode.as_str());
        let mut plan_leaves = Vec::new();
        for ob_diode in &overlay.step_zero_obligation_diodes {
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
        for ledge in &overlay.step_zero_induction_ledges {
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
        if payload_diodes.include_closers {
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

    Ok(LoweredSqlCircuitPlan {
        schema_version: SQL_CIRCUIT_PLAN_SCHEMA_VERSION.to_string(),
        scale_tier,
        d_model,
        width_scale,
        aux_layer: eff_aux,
        target_layer,
        causal_stage_count: cap_plan.stages.len(),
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

#[cfg(test)]
mod tests {
    use super::*;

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
            34,
            None,
        )
        .expect("9B circuit plan");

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
        assert_eq!(decoded.scale_tier, ModelScaleTier::Mid2B);
        assert_eq!(decoded.ribbon_bridge, p_2b.ribbon_bridge);
        assert_eq!(decoded.orient_router, p_2b.orient_router);
        assert_eq!(decoded.circuit.capture_plan().unwrap().stages.len(), 2);
    }
}
