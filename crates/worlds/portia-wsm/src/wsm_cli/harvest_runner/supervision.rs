//! Gate labels and steering directions belong to the evidence that produced them.
use super::super::harvest_support::QuantitativeBoundaryReceipt;
use super::*;
use portia_compiler::cartridge_compile::category_v2::{
    CorrectionTarget, ResidualContrastSite, ScopedReadout,
};
use portia_compiler::cartridge_compile::gpu_fit::{
    EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence,
};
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
            Self::IsolateDistractor => "isolate_distractors",
            Self::UnitScale => "unit_scale",
        }
    }

    fn stage_name(self, offset: u8) -> String {
        if offset == 0 {
            self.obligation().into()
        } else {
            format!("{}_turn_{}", self.obligation(), 1 + offset)
        }
    }

    fn readout(self) -> ScopedReadout {
        use CorrectionTarget::{GateOff, GateOn};
        use ResidualContrastSite::{PostMlpResidual, PreMlpResidual};
        let (site, towards) = match self {
            Self::StochasticRescue => (PostMlpResidual, GateOff),
            Self::EquationStyle => (PostMlpResidual, GateOn),
            Self::TargetLookalike => (PreMlpResidual, GateOn),
            Self::MagnitudeFlinch
            | Self::SignedIntermediate
            | Self::IsolateDistractor
            | Self::UnitScale => (PreMlpResidual, GateOff),
        };
        ScopedReadout { site, towards }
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

    pub(super) fn from_boundary(edge: &QuantitativeBoundaryReceipt) -> Option<Self> {
        Some(match edge.flipped_axis {
            QuantitativeTwinFamily::MagnitudeFlinch => Self::MagnitudeFlinch,
            QuantitativeTwinFamily::ClauseOrderAndSign
                if edge.fail.evidence.witness.first_balance < 0
                    && edge.pass.evidence.witness.first_balance >= 0 =>
            {
                Self::SignedIntermediate
            }
            QuantitativeTwinFamily::ClauseOrderAndSign => return None,
            QuantitativeTwinFamily::RelevantDistractor => Self::IsolateDistractor,
            QuantitativeTwinFamily::UnitScale => Self::UnitScale,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HarvestFitWitness {
    Sibling { pair_id: String },
    Quantitative { boundary_row: usize },
    LabelPermutation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarvestPack {
    Category(CategoryDomainKind),
    Quantitative(QuantitativeTwinFamily),
}

impl HarvestPack {
    pub(super) fn of(pair: &TwinPair) -> Self {
        use portia_worlds_extra::category::{ReductionTwinKind, TwinMorphism};
        match &pair.morphism {
            TwinMorphism::Reduction(ReductionTwinKind::Quantitative { family, .. }) => {
                Self::Quantitative(*family)
            }
            _ => Self::Category(pair.root_id.domain),
        }
    }
    fn slug(self) -> &'static str {
        match self {
            Self::Category(CategoryDomainKind::Discourse) => "category_discourse",
            Self::Category(CategoryDomainKind::Reduction) => "category_reduction",
            Self::Quantitative(f) => f.as_str(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarvestFitRow {
    pub pack: HarvestPack,
    pub root: LatentRootId,
    pub witness: HarvestFitWitness,
}

impl HarvestFitRow {
    fn world_id(&self) -> String {
        let r = &self.root;
        format!(
            "{}/{}/{}/{}",
            r.partition, r.domain, r.root_seed, r.root_index
        )
    }
}

pub(super) enum CorrectionObservation {
    Incoming,
    BlockOutput { on: Vec<f64>, off: Vec<f64> },
}

/// Index i addresses row i of both obligation-scoped safetensors matrices. Repeated
/// stochastic continuations of the same root remain a single independent world.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarvestSupervision {
    pub mode: HarvestSupervisionMode,
    pub habit: Option<CognitiveHabit>,
    pub readout: ScopedReadout,
    pub obligation_id: String,
    pub rows: Vec<HarvestFitRow>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GateCursor {
    pub tokens: Vec<u32>,
    pub intervention: Option<portia_compiler::lowering::RecordedDeflation>,
}

impl From<Vec<u32>> for GateCursor {
    fn from(tokens: Vec<u32>) -> Self { Self { tokens, intervention: None } }
}

/// Features entering the gate and the unnormalized residual at that exact cursor.
#[derive(Clone, Debug)]
pub(super) struct GateActivation {
    pub pre_mlp: Vec<f64>,
    pub residual: Vec<f64>,
    pub cursor: Option<GateCursor>,
}
impl GateActivation {
    pub fn captured(state: &portia_core::CapturedLayerState) -> Option<Self> {
        Some(Self {
            pre_mlp: state.pre_mlp.clone(),
            residual: state.residual.clone()?,
            cursor: None,
        })
    }
    pub fn read(
        mats: &portia_compiler::ir::lowered_plan::SidecarRowMatrices,
        prefix: &str,
        layer: usize,
        row: usize,
    ) -> Option<Self> {
        Some(Self {
            pre_mlp: mats.get(&format!("{prefix}.{layer}"))?.get(row)?.clone(),
            residual: mats
                .get(&format!("{prefix}_residual.{layer}"))?
                .get(row)?
                .clone(),
            cursor: None,
        })
    }
}

#[derive(Default)]
pub(super) struct GateHistoryPair {
    pub on: Option<GateCursor>,
    pub off: Option<GateCursor>,
}

#[derive(Default)]
pub(super) struct GateRows {
    pub on: Vec<Vec<f64>>,
    pub off: Vec<Vec<f64>>,
    pub on_residuals: Vec<Vec<f64>>,
    pub off_residuals: Vec<Vec<f64>>,
    pub on_block_outputs: Vec<Vec<f64>>,
    pub off_block_outputs: Vec<Vec<f64>>,
    pub provenance: Vec<HarvestFitRow>,
    pub histories: Vec<GateHistoryPair>,
}

impl GateRows {
    pub fn append(&mut self, mut other: Self) {
        self.on.append(&mut other.on);
        self.off.append(&mut other.off);
        self.on_residuals.append(&mut other.on_residuals);
        self.off_residuals.append(&mut other.off_residuals);
        self.on_block_outputs.append(&mut other.on_block_outputs);
        self.off_block_outputs.append(&mut other.off_block_outputs);
        self.provenance.append(&mut other.provenance);
        self.histories.append(&mut other.histories);
    }

    pub fn push(
        &mut self,
        on: GateActivation,
        off: GateActivation,
        root: &LatentRootId,
        pack: HarvestPack,
        witness: HarvestFitWitness,
        correction: CorrectionObservation,
    ) {
        if let CorrectionObservation::BlockOutput { on, off } = correction {
            self.on_block_outputs.push(on);
            self.off_block_outputs.push(off);
        }
        self.histories.push(GateHistoryPair {
            on: on.cursor,
            off: off.cursor,
        });
        self.on.push(on.pre_mlp);
        self.off.push(off.pre_mlp);
        self.on_residuals.push(on.residual);
        self.off_residuals.push(off.residual);
        self.provenance.push(HarvestFitRow {
            root: root.clone(),
            pack,
            witness,
        });
    }

    pub fn readout(&self, mode: HarvestSupervisionMode, d: usize) -> Result<Vec<f64>> {
        ensure!(
            !self.on.is_empty()
                && self.on.len() == self.off.len()
                && self.on.len() == self.provenance.len()
                && self.on_residuals.len() == self.on.len()
                && self.off_residuals.len() == self.off.len(),
            "empty or unpaired supervision for {}",
            mode.obligation()
        );
        ensure!(
            self.on
                .iter()
                .chain(&self.off)
                .chain(&self.on_residuals)
                .chain(&self.off_residuals)
                .all(|x| x.len() == d && x.iter().all(|v| v.is_finite())),
            "invalid gate geometry for {}",
            mode.obligation()
        );
        let readout = mode.readout();
        let (positive, negative) = match readout.site {
            ResidualContrastSite::PreMlpResidual => (&self.on_residuals, &self.off_residuals),
            ResidualContrastSite::PostMlpResidual => {
                (&self.on_block_outputs, &self.off_block_outputs)
            }
        };
        ensure!(
            positive.len() == self.provenance.len()
                && positive.first().is_some_and(|v| v.len() == d),
            "missing same-cursor readout measurements in {}",
            mode.obligation()
        );
        readout.measure(positive, negative, &self.evidence_rows())
    }

    fn evidence_rows(&self) -> Vec<EvidenceRow> {
        self.provenance
            .iter()
            .enumerate()
            .flat_map(|(row, provenance)| {
                let pack = provenance.pack.slug();
                let world_id = provenance.world_id();
                let fold = if provenance.root.partition.is_allowed_for_fit() {
                    EvidenceFold::Fit
                } else {
                    EvidenceFold::Guard
                };
                [EvidenceRole::Positive, EvidenceRole::Negative].map(|role| EvidenceRow {
                    world_id: world_id.clone(),
                    pack: pack.into(),
                    fold,
                    role,
                    row,
                })
            })
            .collect()
    }

    pub fn receipt(self, mode: HarvestSupervisionMode) -> HarvestSupervision {
        HarvestSupervision {
            mode,
            habit: mode.habit(),
            readout: mode.readout(),
            obligation_id: mode.obligation().into(),
            rows: self.provenance,
        }
    }
}

#[derive(Default)]
pub(super) struct PairedPostMeans {
    pub positive: Vec<Vec<f64>>,
    pub negative: Vec<Vec<f64>>,
    pub pairs: Vec<portia_compiler::cartridge_compile::gpu_fit::FitSiblingPair>,
}

/// Bind the post-decision observations to the exact pre-decision pair selected for this gate.
pub(super) fn paired_post_means(
    groups: &BTreeMap<HarvestSupervisionMode, GateRows>,
    siblings: &[SiblingPairObservation],
    layer: usize,
) -> Result<BTreeMap<HarvestSupervisionMode, PairedPostMeans>> {
    use portia_compiler::cartridge_compile::gpu_fit::FitSiblingPair;
    use portia_core::relay::protocol::LayerHookPoint;
    let by_id: BTreeMap<_, _> = siblings.iter().map(|p| (&p.pair_id, p)).collect();
    ensure!(
        by_id.len() == siblings.len(),
        "duplicate physical sibling IDs"
    );
    let mut output = BTreeMap::new();
    for (&mode, group) in groups {
        let mut measured = PairedPostMeans::default();
        for (gate_row, row) in group.provenance.iter().enumerate() {
            if !row.root.partition.is_allowed_for_fit() {
                continue;
            }
            let HarvestFitWitness::Sibling { pair_id } = &row.witness else {
                continue;
            };
            let sibling = by_id
                .get(pair_id)
                .context("gate row references missing physical sibling")?;
            let Some(means) = &sibling.post_means else {
                continue;
            };
            let gate = sibling
                .pre_decision()
                .context("paired suffix means have no fit cursor")?;
            ensure!(
                sibling.layer_idx == Some(layer)
                    && sibling.hook_point == Some(LayerHookPoint::PreMlpNormalized)
                    && gate.positive == group.on[gate_row]
                    && gate.negative == group.off[gate_row],
                "paired suffixes disagree with measured gate cursor"
            );
            measured.pairs.push(FitSiblingPair {
                pair_id: pair_id.clone(),
                world_id: row.world_id(),
                gate_row,
            });
            measured.positive.push(means.positive.clone());
            measured.negative.push(means.negative.clone());
        }
        if !measured.pairs.is_empty() {
            output.insert(mode, measured);
        }
    }
    Ok(output)
}

pub(super) fn attach_histories(
    evidence: &mut portia_compiler::cartridge_compile::gpu_fit::FitEvidence,
    groups: &BTreeMap<HarvestSupervisionMode, GateRows>,
    background: &super::super::harvest_support::CapturedBf16Background,
    hosts: HarvestHosts,
) -> Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::{EvidenceRole, PhysicalFitHistories};
    use portia_compiler::lowering::{CaptureBankSpan, CaptureHistory};
    let mut stages = BTreeMap::new();
    for (mode, group) in groups {
        let rows = evidence
            .stages
            .get(mode.obligation())
            .context("missing root stage evidence")?;
        let histories = rows
            .iter()
            .map(|r| {
                let cursor = match r.role {
                    EvidenceRole::Positive => group.histories[r.row].on.clone(),
                    EvidenceRole::Negative => group.histories[r.row].off.clone(),
                    EvidenceRole::Background => background.cursor_tokens.get(r.row).cloned().map(Into::into),
                };
                cursor.map(|c| CaptureHistory {
                    intervention: c.intervention,
                    world_id: r.world_id.clone(),
                    pack: r.pack.clone(),
                    fold: r.fold,
                    role: r.role,
                    spans: vec![CaptureBankSpan {
                        requested_bank: CartridgeBank::Base,
                        bank: CartridgeBank::Base,
                        token_ids: c.tokens,
                    }],
                })
            })
            .collect::<Vec<_>>();
        stages.insert(mode.stage_name(0), histories.clone());
        if let Some((_, n)) = hosts.sequence {
            let logical_rows = rows.clone();
            for i in 1..n {
                let name = mode.stage_name(i);
                // Later entries describe *what to replay*. Their gate rows are measured
                // only after mounting the specified predecessors at the selected site.
                evidence.stages.insert(name.clone(), logical_rows.clone());
                stages.insert(name, histories.clone());
            }
        }
    }
    evidence.physical_histories = PhysicalFitHistories::from_stages(stages);
    Ok(())
}

pub(super) fn fit_evidence(groups: &BTreeMap<HarvestSupervisionMode, GateRows>) -> FitEvidence {
    let stages = groups
        .iter()
        .map(|(&mode, group)| (mode.obligation().to_owned(), group.evidence_rows()))
        .collect();
    FitEvidence {
        stages,
        ..FitEvidence::default()
    }
}

/// A one-site category diagnostic or the consecutive actuators of a quantitative assist.
/// The first host is the layer that actually supplied the first-step rows.
#[derive(Clone, Copy)]
pub(super) struct HarvestHosts {
    pub inspect: usize,
    pub sequence: Option<(portia_compiler::ir::StageBand, u8)>,
}
pub(super) const MOTOR_ANGLE: f64 = 4.0_f64.to_radians();

impl HarvestHosts {
    pub fn new(
        source: WsmWorldSource,
        layers: usize,
        inspect: usize,
        turns: Option<u8>,
    ) -> Result<Self> {
        use portia_compiler::ir::StageBand;
        use portia_core::{RecurrentLoopTopology, VisitStepIndex};
        ensure!(
            inspect < layers,
            "inspect layer {inspect} exceeds {layers}-layer checkpoint"
        );
        let count = turns.or((source == WsmWorldSource::Quantitative).then_some(2));
        let sequence = count
            .map(|n| -> Result<_> {
                ensure!(
                    (2..=4).contains(&n),
                    "WSM motor sequence requires 2..=4 turns"
                );
                let last = inspect
                    .checked_add(usize::from(n) - 1)
                    .context("motor band overflow")?;
                let t = RecurrentLoopTopology::feed_forward(layers);
                let band =
                    StageBand::new(t, VisitStepIndex::new(inspect), VisitStepIndex::new(last))
                        .map_err(anyhow::Error::msg)?;
                Ok((band, n))
            })
            .transpose()?;
        Ok(Self { inspect, sequence })
    }
}

pub(super) fn fit_program(
    source: WsmWorldSource,
    hosts: HarvestHosts,
    equation: bool,
) -> portia_compiler::cartridge_compile::gpu_fit::FitProgram {
    let required_packs = match source {
        WsmWorldSource::Quantitative => QuantitativeTwinFamily::ALL
            .into_iter()
            .map(|family| family.as_str().to_string())
            .collect(),
        WsmWorldSource::Category => [CategoryDomainKind::Discourse, CategoryDomainKind::Reduction]
            .map(|d| HarvestPack::Category(d).slug().to_string())
            .into(),
    };
    use HarvestSupervisionMode::*;
    let mut required = Vec::new();
    if source == WsmWorldSource::Quantitative {
        required.extend([
            MagnitudeFlinch,
            SignedIntermediate,
            IsolateDistractor,
            UnitScale,
        ]);
    }
    if equation {
        required.push(EquationStyle);
    }
    let count = hosts.sequence.map_or(1, |(_, n)| n);
    let required_stages = required
        .into_iter()
        .flat_map(|m| (0..count).map(move |i| m.stage_name(i)))
        .collect();
    portia_compiler::cartridge_compile::gpu_fit::FitProgram {
        required_packs,
        required_stages,
        ..Default::default()
    }
}

pub(super) fn declare_subcones(
    groups: &BTreeMap<HarvestSupervisionMode, GateRows>,
    hosts: HarvestHosts,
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
        let angle = ChordalAngleRad::try_new(MOTOR_ANGLE)?;
        let scope = portia_arch::ir_id::IrScope::recipe(&format!(
            "portia.wsm.harvest.{}",
            mode.obligation()
        ));
        let symbol = std::num::NonZeroU64::MIN;
        let group_id = portia_arch::ir_id::ConsecutiveGroupId::recipe(scope, symbol);
        let locus = Locus::in_scope(scope, symbol);
        let count = hosts.sequence.map_or(1, |(_, n)| n);
        let mut turns = Vec::with_capacity(usize::from(count));
        for offset in 0..count {
            let stage_name = mode.stage_name(offset);
            let mut wire = portia_compiler::ir::WireLeaf::new(
                locus.into(),
                Organ::ResidualRotation {
                    layer: LayerIndex::new(hosts.inspect + usize::from(offset)),
                    target_dir: direction.clone(),
                    angle,
                },
            )
            .with_name(stage_name);
            if let Some((band, length)) = hosts.sequence {
                let constraint = band
                    .in_sequence(portia_arch::wire::placement::ConsecutiveStep {
                        group: group_id,
                        offset,
                        length,
                    })
                    .map_err(anyhow::Error::msg)?;
                wire = wire.with_placement(portia_compiler::ir::StagePlacement::ProfileGuided {
                    role: portia_compiler::ir::OrganRole::ActuatorTransmission,
                    constraint,
                });
            }
            turns.push(Circuit::wire(wire));
        }
        leaves.push(
            turns
                .into_iter()
                .reduce(Circuit::then)
                .context("empty motor sequence")?,
        );
        let sibling_rows = group
            .provenance
            .iter()
            .enumerate()
            .filter_map(|(index, row)| match &row.witness {
                HarvestFitWitness::Sibling { pair_id } => Some((pair_id.clone(), index)),
                _ => None,
            })
            .collect();
        slot_obligations.push(CategorySlotObligationSpec {
            obligation_id: name.into(),
            layer_idx: hosts.inspect,
            mount: Some(MountTarget::resolved(MountPolicy::PermanentStatic)),
            stratum: Some(name.into()),
            gate_rows: GateRowSource::ScopedSidecar {
                sibling_rows,
                readout: mode.readout(),
            },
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
