//! Gate labels and steering directions belong to the evidence that produced them.
use super::super::harvest_support::QuantitativeBoundaryReceipt;
use super::*;
use portia_core::domain::epistemic::CognitiveHabit;
use portia_worlds_extra::category::reduction::quantitative::QuantitativeTwinFamily;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarvestSupervisionMode {
    StochasticRescue,
    EquationStyle,
    TargetLookalike,
    MagnitudeFlinch,
    SignedIntermediate,
    ClauseOrder,
    IsolateDistractor,
    UnitScale,
}

impl HarvestSupervisionMode {
    pub fn obligation(self) -> &'static str {
        match self {
            Self::StochasticRescue => "stochastic_rescue",
            Self::EquationStyle => "equation_style",
            Self::TargetLookalike => "target_lookalike",
            Self::MagnitudeFlinch => "trust_verified_magnitude",
            Self::SignedIntermediate => "trust_verified_signed_intermediate",
            Self::ClauseOrder => "clause_order",
            Self::IsolateDistractor => "isolate_distractors",
            Self::UnitScale => "unit_scale",
        }
    }

    fn correction_towards_gate_on(self) -> bool {
        matches!(self, Self::EquationStyle | Self::TargetLookalike)
    }

    fn habit(self) -> Option<CognitiveHabit> {
        match self {
            Self::MagnitudeFlinch | Self::SignedIntermediate => {
                Some(CognitiveHabit::TrustVerifiedOutliers)
            }
            Self::IsolateDistractor => Some(CognitiveHabit::IsolateDistractors),
            _ => None,
        }
    }

    pub(super) fn from_boundary(edge: &QuantitativeBoundaryReceipt) -> Self {
        match edge.flipped_axis {
            QuantitativeTwinFamily::MagnitudeFlinch => Self::MagnitudeFlinch,
            QuantitativeTwinFamily::ClauseOrderAndSign
                if edge.fail.evidence.witness.first_balance < 0
                    && edge.pass.evidence.witness.first_balance >= 0 =>
            {
                Self::SignedIntermediate
            }
            QuantitativeTwinFamily::ClauseOrderAndSign => Self::ClauseOrder,
            QuantitativeTwinFamily::RelevantDistractor => Self::IsolateDistractor,
            QuantitativeTwinFamily::UnitScale => Self::UnitScale,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HarvestFitWitness {
    Sibling { pair_id: String },
    Quantitative { boundary_row: usize },
    LabelPermutation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarvestFitRow {
    pub root: LatentRootId,
    pub witness: HarvestFitWitness,
}

/// Index i addresses row i of both obligation-scoped safetensors matrices. Repeated
/// stochastic continuations of the same root remain a single independent world.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarvestSupervision {
    pub mode: HarvestSupervisionMode,
    pub habit: Option<CognitiveHabit>,
    pub obligation_id: String,
    pub rows: Vec<HarvestFitRow>,
}

/// Features entering the gate and the unnormalized residual at that exact cursor.
#[derive(Clone, Debug)]
pub(super) struct GateActivation {
    pub pre_mlp: Vec<f64>,
    pub residual: Vec<f64>,
}
impl GateActivation {
    pub fn captured(state: &portia_core::CapturedLayerState) -> Option<Self> {
        Some(Self { pre_mlp: state.pre_mlp.clone(), residual: state.residual.clone()? })
    }
    pub fn read(mats: &portia_compiler::ir::lowered_plan::SidecarRowMatrices, prefix: &str, layer: usize, row: usize) -> Option<Self> {
        Some(Self {
            pre_mlp: mats.get(&format!("{prefix}.{layer}"))?.get(row)?.clone(),
            residual: mats.get(&format!("{prefix}_residual.{layer}"))?.get(row)?.clone(),
        })
    }
}
#[derive(Default)]
pub(super) struct GateRows {
    pub on: Vec<Vec<f64>>,
    pub off: Vec<Vec<f64>>,
    pub on_residuals: Vec<Vec<f64>>,
    pub off_residuals: Vec<Vec<f64>>,
    pub provenance: Vec<HarvestFitRow>,
}

impl GateRows {
    pub fn push(
        &mut self,
        on: GateActivation,
        off: GateActivation,
        root: &LatentRootId,
        witness: HarvestFitWitness,
    ) {
        self.on.push(on.pre_mlp);
        self.off.push(off.pre_mlp);
        self.on_residuals.push(on.residual);
        self.off_residuals.push(off.residual);
        self.provenance.push(HarvestFitRow {
            root: root.clone(),
            witness,
        });
    }

    pub fn readout(&self, mode: HarvestSupervisionMode, d: usize) -> Result<Vec<f64>> {
        ensure!(
            !self.on.is_empty()
                && self.on.len() == self.off.len()
                && self.on.len() == self.provenance.len()
                && self.on_residuals.len() == self.on.len() && self.off_residuals.len() == self.off.len(),
            "empty or unpaired supervision for {}",
            mode.obligation()
        );
        let mut direction = vec![0.0; d];
        let sign = if mode.correction_towards_gate_on() {
            1.0
        } else {
            -1.0
        };
        let mut samples_per_root = BTreeMap::new();
        for row in &self.provenance {
            *samples_per_root.entry(&row.root).or_insert(0usize) += 1;
        }
        ensure!(self.on.iter().chain(&self.off).all(|x| x.len() == d && x.iter().all(|v| v.is_finite())), "invalid gate features for {}", mode.obligation());
        for ((on, off), row) in self.on_residuals.iter().zip(&self.off_residuals).zip(&self.provenance) {
            let weight = sign / samples_per_root[&row.root] as f64;
            ensure!(
                on.len() == d && off.len() == d,
                "wrong activation width in {}",
                mode.obligation()
            );
            for (result, (p, n)) in direction.iter_mut().zip(on.iter().zip(off)) {
                *result += weight * (p - n);
            }
        }
        let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        ensure!(
            norm.is_finite() && norm > 1e-12,
            "degenerate readout in {}",
            mode.obligation()
        );
        for x in &mut direction {
            *x /= norm;
        }
        Ok(direction)
    }

    pub fn receipt(self, mode: HarvestSupervisionMode) -> HarvestSupervision {
        HarvestSupervision {
            mode,
            habit: mode.habit(),
            obligation_id: mode.obligation().into(),
            rows: self.provenance,
        }
    }
}

pub(super) fn fit_evidence(groups: &BTreeMap<HarvestSupervisionMode, GateRows>) -> portia_compiler::cartridge_compile::gpu_fit::FitEvidence {
    use portia_compiler::cartridge_compile::gpu_fit::{FitEvidence, EvidenceFold, EvidenceRole, EvidenceRow};
    let stages = groups.iter().map(|(&mode, group)| {
        let pack = mode.habit().map_or(mode.obligation(), |h| match h {
            CognitiveHabit::TrustVerifiedOutliers => "trust_verified_outliers",
            CognitiveHabit::IsolateDistractors => "isolate_distractors",
            _ => unreachable!("quantitative warrants"),
        });
        let rows = group.provenance.iter().enumerate().flat_map(|(row, provenance)| {
            let r = &provenance.root;
            let world_id = format!("{}/{}/{}/{}", r.partition, r.domain, r.root_seed, r.root_index);
            [EvidenceRole::Positive, EvidenceRole::Negative].map(|role| EvidenceRow {
                world_id: world_id.clone(), pack: pack.into(), fold: EvidenceFold::Fit, role, row,
            })
        }).collect();
        (mode.obligation().into(), rows)
    }).collect();
    FitEvidence { stages }
}

pub(super) fn declare_subcones(
    groups: &BTreeMap<HarvestSupervisionMode, GateRows>,
    inspect_layer: usize,
    d: usize,
    exact_bf16_zero: bool,
    protect_stems: bool,
) -> Result<(
    portia_compiler::ir::Circuit,
    Vec<CategorySlotObligationSpec>,
)> {
    use portia_compiler::cartridge_compile::category_v2::GateRowSource;
    use portia_compiler::ir::{Circuit, HostSpan, Locus, Organ};
    use portia_compiler::numerics::sod::ChordalAngleRad;
    let mut leaves = Vec::with_capacity(groups.len());
    let mut slot_obligations = Vec::with_capacity(groups.len());
    for (&mode, group) in groups {
        let name = mode.obligation();
        let direction = group.readout(mode, d)?;
        let angle = ChordalAngleRad::try_new(0.25)?;
        let locus =
            Locus::deterministic_wire(std::num::NonZeroU64::new(1 + leaves.len() as u64).unwrap());
        leaves.push(Circuit::try_named_subcone_union(
            [(locus, name)],
            Organ::ResidualRotation {
                layer: LayerIndex::new(inspect_layer),
                target_dir: direction.clone(),
                angle,
            },
        )?);
        let sibling_pair_ids = group
            .provenance
            .iter()
            .filter_map(|row| match &row.witness {
                HarvestFitWitness::Sibling { pair_id } => Some(pair_id.clone()),
                _ => None,
            })
            .collect();
        slot_obligations.push(CategorySlotObligationSpec {
            obligation_id: name.into(),
            layer_idx: inspect_layer,
            mount: Some(MountTarget::resolved(MountPolicy::PermanentStatic)),
            stratum: Some(name.into()),
            gate_rows: GateRowSource::ScopedSidecar { sibling_pair_ids },
            target_readout_vector: direction,
            write_scale: angle.radians(),
            require_exact_bf16_zero: Some(exact_bf16_zero),
            protect_stock_pass_stems: Some(protect_stems),
            ..Default::default()
        });
    }
    let circuit = Circuit::try_all(leaves)?.mounted_on(HostSpan::permanent_static());
    Ok((circuit, slot_obligations))
}
