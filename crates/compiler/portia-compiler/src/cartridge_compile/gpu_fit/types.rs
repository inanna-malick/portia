//! Numerical kernels known to the Rust lowering. Tensor names are addresses in a measured
//! archive, never deployment addresses. The fitter cannot choose its host, bank or slot range.
mod acquisition;
pub use acquisition::AcquisitionMount;
mod payload;
pub use payload::{PayloadCorrectionDuty, PayloadForkSource, PayloadTokenPair};

use crate::cartridge_compile::{MountTarget, PipeSlotObligationSpec};
use crate::ir::PlacementProfileReceipt;
use crate::wire::fitting::{CompilationMode, FitDisposition, FitOmission, WorldFolds};
use portia_core::{CheckpointCompatibilityKey, LayerIndex};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FitKernel {
    FisherDiode {
        slots: usize,
        angle_rad: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_column: Option<usize>,
    },
    LaminarTransport {
        dst_layer: LayerIndex,
        channels: usize,
        probe_rank: usize,
        fd_eps: f64,
    },
    NopeRelationalBridge {
        rank: usize,
        gqa_layer: LayerIndex,
        copy_heads: Vec<usize>,
    },
    SemanticDarkControl {
        ridge: f64,
        margin: f64,
    },
    /// W2-C1: Null-safe clipped margin-deficit pedal (`δ_m = τ * b - m`, `-8.4` off-cursor clamp,
    /// `neg_up <= 0.02` + `±0.08` BF16 cushions, `0` `L0 PhaseCarrier` dependency).
    NullsafeDeficitPedal {
        slots: usize,
        angle_rad: f64,
        tau: f64,
        delta_sat: f64,
        g_pos: f64,
        g_neg: f64,
        max_l2_leak: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_softcap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        up_softcap: Option<f64>,
    },
    /// W2-C2a: Attention / linear-attention OV cotangent pullback into `ker(W_U_top)`.
    OvCotangentPullback {
        attn_layer: LayerIndex,
        heads: Vec<usize>,
        include_residual_identity: bool,
    },
    /// W2-C2b: `RightKanExt` 4-guild (`Rust ∩ C ∩ SQL ∩ Math`) dark subspace intersection SVD.
    RanIntersectionSvd {
        subspace_rank_per_guild: usize,
        output_rank: usize,
        min_worst_guild_cos: f64,
        protect_w_u_top: bool,
    },
    /// W2-C3: `DarkLens.iso_norm` gated `so(d)` Judo rotation (`u_protector -> v_scout`, `0` RMS cooling).
    #[serde(rename = "skew_judo_2slot")]
    SkewJudo2Slot {
        angle_rad: f64,
        g_pos: f64,
        g_neg: f64,
        max_l2_leak: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_softcap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        up_softcap: Option<f64>,
    },
    /// W2-C4: 2-port SwiGLU RF heterodyne mixer (`w_g ⊥ w_u`, `neg_up = 0` + `±0.08` BF16 cushions).
    #[serde(rename = "heterodyne_2port")]
    Heterodyne2Port {
        slots: usize,
        angle_rad: f64,
        g_pos: f64,
        g_neg: f64,
        max_l2_leak: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_softcap: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        up_softcap: Option<f64>,
    },
}
impl FitKernel {
    #[inline]
    #[must_use]
    pub const fn is_direct_leaf_kernel(&self) -> bool {
        matches!(
            self,
            Self::FisherDiode { .. }
                | Self::NullsafeDeficitPedal { .. }
                | Self::SkewJudo2Slot { .. }
                | Self::Heterodyne2Port { .. }
        )
    }

    #[inline]
    #[must_use]
    pub const fn direct_slot_span(&self) -> Option<usize> {
        match self {
            Self::FisherDiode { slots, .. }
            | Self::NullsafeDeficitPedal { slots, .. }
            | Self::Heterodyne2Port { slots, .. } => Some(*slots),
            Self::SkewJudo2Slot { .. } => Some(2),
            Self::LaminarTransport { .. }
            | Self::NopeRelationalBridge { .. }
            | Self::SemanticDarkControl { .. }
            | Self::OvCotangentPullback { .. }
            | Self::RanIntersectionSvd { .. } => None,
        }
    }

    #[must_use]
    pub fn requires_checkpoint(&self, bound_inputs: &BTreeMap<String, String>) -> bool {
        match self {
            Self::LaminarTransport { .. }
            | Self::NopeRelationalBridge { .. }
            | Self::SemanticDarkControl { .. }
            | Self::OvCotangentPullback { .. } => true,
            Self::FisherDiode { .. } => false,
            Self::RanIntersectionSvd {
                protect_w_u_top, ..
            } => *protect_w_u_top && !bound_inputs.contains_key("w_u_top_basis"),
            Self::NullsafeDeficitPedal { .. }
            | Self::SkewJudo2Slot { .. }
            | Self::Heterodyne2Port { .. } => !bound_inputs.contains_key("w_u_top_basis"),
        }
    }

    pub fn outputs(&self) -> &'static [&'static str] {
        match self {
            Self::FisherDiode { .. }
            | Self::NullsafeDeficitPedal { .. }
            | Self::SkewJudo2Slot { .. }
            | Self::Heterodyne2Port { .. } => &["gate", "up", "down"],
            Self::LaminarTransport { .. } => &["basis", "transported", "singular_gains"],
            Self::SemanticDarkControl { .. } => &["controls"],
            Self::NopeRelationalBridge { .. } => &[
                "key_gate",
                "key_up",
                "key_down",
                "query_gate",
                "query_up",
                "query_down",
            ],
            Self::OvCotangentPullback { .. } => &["pulled_cotangent"],
            Self::RanIntersectionSvd { .. } => &["dark_subspace", "guild_cosines"],
        }
    }
    pub fn inputs(&self) -> &'static [&'static str] {
        match self {
            Self::FisherDiode { .. } => &["activations", "residuals", "target"],
            Self::LaminarTransport { .. } => &["probe_ids", "probe_offsets", "forbidden"],
            Self::SemanticDarkControl { .. } => {
                &["activations", "targets", "frame", "twin_ids", "readout"]
            }
            Self::NopeRelationalBridge { .. } => &[
                "ddl_residuals",
                "query_residuals",
                "decoy_residuals",
                "ddl_positive",
                "query_positive",
                "decoys",
                "decoy_offsets",
                "ddl_off",
                "query_off",
                "background",
                "forbidden",
            ],
            Self::NullsafeDeficitPedal { .. } => &[
                "activations",
                "residuals",
                "native_margins",
                "target",
                "world_ids",
                "row_weights",
            ],
            Self::OvCotangentPullback { .. } => &["cotangent_dst"],
            Self::RanIntersectionSvd { .. } => &["activations", "guild_ids", "world_ids"],
            Self::SkewJudo2Slot { .. } => &[
                "activations",
                "residuals",
                "u_protector",
                "v_scout",
                "world_ids",
                "row_weights",
            ],
            Self::Heterodyne2Port { .. } => &[
                "activations",
                "port_ab_mask",
                "residuals",
                "target",
                "world_ids",
                "row_weights",
            ],
        }
    }
    pub fn optional_inputs(&self) -> &'static [&'static str] {
        match self {
            Self::FisherDiode { .. } => &[
                "world_ids",
                "row_weights",
                "pair_gram",
                "physical_gate_band",
                "same_mode_fit_siblings",
                "w_u_top_basis",
                "q_preserve_gate",
            ],
            Self::LaminarTransport { .. }
            | Self::NopeRelationalBridge { .. }
            | Self::SemanticDarkControl { .. } => &[],
            Self::NullsafeDeficitPedal { .. } => &[
                "b_carrier",
                "w_u_top_basis",
                "same_mode_fit_siblings",
                "q_preserve_gate",
            ],
            Self::OvCotangentPullback { .. } => &["pre_attn_residuals", "w_u_top_basis"],
            Self::RanIntersectionSvd { .. } => &["w_u_top_basis", "row_weights"],
            Self::SkewJudo2Slot { .. } => &[
                "w_u_top_basis",
                "same_mode_fit_siblings",
                "q_preserve_gate",
            ],
            Self::Heterodyne2Port { .. } => &["w_u_top_basis", "q_preserve_gate"],
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitSelectors {
    pub fit_positive: Vec<usize>,
    pub fit_negative: Vec<usize>,
    pub fit_background: Vec<usize>,
    pub guard_positive: Vec<usize>,
    pub guard_negative: Vec<usize>,
    pub guard_background: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedKernel {
    pub key: String,
    pub layer: LayerIndex,
    pub kernel: FitKernel,
    pub inputs: BTreeMap<String, String>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Named native receivers for an analytical fit spanning multiple physical leaves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub receivers: Vec<FitReceiver>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "operand", rename_all = "snake_case", deny_unknown_fields)]
pub enum FitReceiver {
    Clipboard {
        leaf: String,
        slot: portia_arch::ir_id::ClipboardSlotId,
    },
    Transport {
        leaf: String,
        column: usize,
        at_destination: bool,
    },
    Key {
        leaf: String,
        channel: usize,
    },
    Query {
        leaf: String,
        channel: usize,
    },
}
impl FitReceiver {
    pub fn leaf(&self) -> &str {
        match self {
            Self::Clipboard { leaf, .. } | Self::Transport { leaf, .. } | Self::Key { leaf, .. } | Self::Query { leaf, .. } => {
                leaf
            }
        }
    }
    pub(super) fn leaf_mut(&mut self) -> &mut String {
        match self {
            Self::Clipboard { leaf, .. } | Self::Transport { leaf, .. } | Self::Key { leaf, .. } | Self::Query { leaf, .. } => {
                leaf
            }
        }
    }
}

/// Domain authoring metadata belongs to the serialized lowered circuit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FitProgram {
    /// Require every scoped leaf in the resolved allocation and every declared numerical kernel.
    #[serde(default, skip_serializing_if="std::ops::Not::not")]
    pub require_all_leaves: bool,
    /// Predeclared semantic duties remain visible even when a capture finds no target direction.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub required_stages: BTreeSet<String>,
    #[serde(default)]
    pub required_packs: BTreeSet<String>,
    #[serde(default)]
    pub kernels: Vec<PlannedKernel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar_only: Option<super::NativeGrammarProgram>,
}

impl FitProgram {
    pub fn required_inventory(&self, allocation: &crate::ir::regalloc::RegisterAllocationPlan) -> BTreeSet<String> {
        let mut duties=self.required_stages.clone();
        if self.require_all_leaves {
            duties.extend(allocation.allocated_wires.iter().map(|wire|wire.label.clone()));
            duties.extend(self.kernels.iter().map(|kernel|kernel.key.clone()));
        }
        duties
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceFold {
    Fit,
    Guard,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceRole {
    Positive,
    Negative,
    Background,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceRow {
    pub world_id: String,
    pub pack: String,
    pub fold: EvidenceFold,
    pub role: EvidenceRole,
    pub row: usize,
}
impl EvidenceRow {
    pub fn from_history(row:usize,h:&crate::lowering::CaptureHistory)->Self{
        Self{row,role:h.role,fold:h.fold,world_id:h.world_id.clone(),pack:h.pack.clone()}
    }
}
/// Actual last sampled token of a censored own-thought, kept with its complete consumed history.
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostThinkReadout {
    pub close: portia_core::TokenId,
    pub polarity: PostThinkPolarity,
    pub continuation_histories: BTreeSet<usize>,
}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PostThinkPolarity { CloseOverContinuation, ContinuationOverClose }

/// Catalog-witnessed matching identifier and same-declaration controls. Indices
/// refer to complete token histories, never to synthetic hidden-state rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationalCursors {
    pub table: String,
    pub column: String,
    pub key: usize,
    pub query: usize,
    pub decoys: Vec<usize>,
    pub key_off: usize,
    pub key_background: usize,
    pub query_off: usize,
    pub background: usize,
}

/// A two-arm semantic measurement on one registered world and fold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticTwin {
    pub source: String,
    pub cursors: [usize; 2],
}

/// Per-slot control arms and independently registered diode supervision. Native
/// port rows use the slot's ternary event. Each sensor has its own binary target.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticControlHistories {
    /// Optional slot-local reader basis in the bound activation file at this receiver.
    /// Otherwise derive its span from the scoped fit-fold recurrent inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reader_frame: Option<String>,
    pub pairs: Vec<SemanticTwin>,
    pub ports: BTreeMap<String, BTreeSet<usize>>,
    pub sensors: BTreeMap<String, Vec<[usize; 2]>>,
}

/// Independent source-world counts before the native headwind fitter admits paired worlds.
#[derive(Debug,Clone,Default,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntryHeadwindSupport {
    pub failed_worlds:usize,
    pub passed_worlds:usize,
    pub matched_worlds:usize,
    #[serde(default)]
    pub matched_by_prediction_ordinal:BTreeMap<usize,usize>,
    pub disjoint_background_worlds:usize,
}

/// Token/bank prefixes at observed receiver cursors, interned across leaves and counterfactual arms.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalFitHistories {
    /// Original worker mount shared by these reference and rollout histories.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acquisition: Option<AcquisitionMount>,
    /// Exact report bytes and their sealed CalibrationTrain bank, including reports
    /// whose verified rooms contributed no additional router rows.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rollout_reports: BTreeMap<String, String>,
    /// Imported router rows index the same physical activation matrices as reference rows.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rollout_rows: BTreeMap<usize, RolloutRowSource>,
    /// Last model-owned token of a budget-censored Post thought -> authenticated CalibrationTrain reports.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rollout_forced_thoughts: BTreeMap<usize, BTreeSet<String>>,
    /// Legal next-token contrasts at the pre-token tape, grouped by authored receiver.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub payload_readouts: BTreeMap<String, BTreeMap<usize, BTreeSet<PayloadTokenPair>>>,
    /// Semantic and grammar evidence for each pair, preserving independent reports of one cursor.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub payload_forks: BTreeMap<usize, BTreeSet<PayloadForkSource>>,
    /// Complete physical prefixes for registered semantic duties, before the
    /// allocator chooses the layers at which to measure their actual rows.
    #[serde(default, skip_serializing_if="BTreeMap::is_empty")]
    pub native_cursors: BTreeMap<String, Vec<usize>>,
    /// Frozen failed/passed early thought predictions on the same native world and ordinal.
    #[serde(default, skip_serializing_if="BTreeMap::is_empty")]
    pub entry_headwinds: BTreeMap<String, Vec<SemanticTwin>>,
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub entry_headwind_support: BTreeMap<String,BTreeMap<EvidenceFold,EntryHeadwindSupport>>,
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub precommitment: BTreeMap<String, BTreeMap<crate::discovery::epistemic::stance::StanceDomain,String>>,
    #[serde(default, skip_serializing_if="BTreeMap::is_empty")]
    pub relational: BTreeMap<String, Vec<RelationalCursors>>,
    #[serde(default, skip_serializing_if="BTreeMap::is_empty")]
    pub semantic_twins: BTreeMap<String, SemanticControlHistories>,
    /// Explicit native port or source-key cursor histories, indexed by physical stage and receiver operand ordinal.
    #[serde(default, skip_serializing_if="BTreeMap::is_empty")]
    pub receiver_rows: BTreeMap<usize,BTreeMap<usize,Vec<usize>>>,
    pub tapes: Vec<crate::lowering::CaptureHistory>,
    pub rows: BTreeMap<String,Vec<Option<usize>>>,
}

/// Chronological evidence establishing the teacher at the last consumed router token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlRolloutGate { Uninspected, SettledRead, SqlRejection }

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RolloutRowSource {
    pub report_sha256: String,
    pub bank_sha256: String,
    pub transcript_sha256: String,
    /// Other authenticated reports observing this same fork, each with its own room seal.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub additional_report_transcripts: BTreeMap<String, String>,
    pub pre_action_sqlite_sha256: String,
    pub tree_id: String,
    pub node_id: usize,
    pub turn_index: usize,
    pub gate: SqlRolloutGate,
    pub attempted: portia_core::Mode,
    pub warranted: portia_sql_types::EpistemicRuleTag,
}

impl FitEvidence {
    /// Only these original row ordinals participate in a paired headwind fit. The
    /// signed stage and tape tables are always retained in full for sidecar verification.
    pub(crate) fn fit_rows<'a>(
        &'a self, key: &str, rows: &'a [EvidenceRow],
    ) -> Result<impl Iterator<Item = (usize, &'a EvidenceRow)> + 'a, crate::V2CompilerError> {
        let selected = self.headwind_fit_rows.get(key);
        let mut seen = BTreeSet::new();
        if selected.is_some_and(|ids| ids.iter().any(|&i| i >= rows.len() || !seen.insert(i))) {
            return Err(crate::V2CompilerError::WireIntegrity(format!(
                "{key}: invalid headwind fit row selection"
            )));
        }
        Ok((0..selected.map_or(rows.len(), Vec::len)).map(move |j| {
            let i = selected.map_or(j, |ids| ids[j]);
            (i, &rows[i])
        }))
    }

    /// Seal source lineage, row roles, operand file and per-scope rails before making the SQL capture visible.
    pub fn semantic_binding(&self) -> Result<Option<Vec<f64>>, serde_json::Error> {
        use sha2::{Digest, Sha256};
        let histories = &self.physical_histories;
        if histories.acquisition.is_none() && histories.semantic_twins.is_empty() && histories.payload_readouts.is_empty() && histories.payload_forks.is_empty() && histories.rollout_rows.is_empty() && histories.rollout_reports.is_empty() && histories.rollout_forced_thoughts.is_empty()
            && histories.entry_headwinds.is_empty() && histories.precommitment.is_empty() {
            return Ok(None);
        }
        let mut hash=Sha256::new();
        hash.update(b"portia-semantic-twin-source-v1");
        serde_json::to_writer(&mut hash,&(&self.physical_histories,&self.stages,&self.receiver_rails,&self.operands))?;
        if !self.margin_floors.is_empty() {
            hash.update(b"registered-margin-floors");
            serde_json::to_writer(&mut hash, &self.margin_floors)?;
        }
        Ok(Some(hash.finalize().iter().copied().map(f64::from).collect()))
    }
    pub fn verify_semantic_binding(&self, observed:Option<&[Vec<f64>]>) -> anyhow::Result<()> {
        let binding=self.semantic_binding()?;
        anyhow::ensure!(binding.as_ref().map(std::slice::from_ref)==observed,
            "semantic twins, cursor roles, rail or source operand digest differ from the measured activation sidecar");
        Ok(())
    }
}

impl PhysicalFitHistories {
    /// Bind the complete observed row-to-tape assignment, including every
    /// per-lane projection, into the same immutable sidecar as the measured gates.
    pub fn deflation_binding(&self) -> Result<Option<Vec<f64>>, serde_json::Error> {
        use sha2::{Digest, Sha256};
        if self.tapes.iter().all(|h| h.intervention.is_none()) { return Ok(None); }
        let mut hash = Sha256::new();
        serde_json::to_writer(&mut hash, self)?;
        Ok(Some(hash.finalize().iter().map(|&b| f64::from(b)).collect()))
    }

    pub fn is_empty(&self) -> bool { self.acquisition.is_none() && self.payload_readouts.is_empty() && self.payload_forks.is_empty() && self.rollout_rows.is_empty() && self.rollout_reports.is_empty() && self.rollout_forced_thoughts.is_empty() && self.tapes.is_empty() && self.rows.is_empty() && self.receiver_rows.is_empty() && self.native_cursors.is_empty() && self.relational.is_empty() && self.semantic_twins.is_empty() && self.entry_headwinds.is_empty() && self.precommitment.is_empty() }

    pub fn from_stages(stages:BTreeMap<String,Vec<Option<crate::lowering::CaptureHistory>>>) -> Self {
        let mut interned=BTreeMap::new();
        let mut out=Self::default();
        for (key,rows) in stages {
            out.rows.insert(key, rows.into_iter().map(|maybe| maybe.map(|row| {
                *interned.entry(row.clone()).or_insert_with(|| { let i=out.tapes.len(); out.tapes.push(row); i })
            })).collect());
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitSiblingPair {
    pub pair_id: String,
    pub world_id: String,
    /// Both normalized gate matrices have one row for this comparison at this index.
    pub gate_row: usize,
}
/// Original measurements and installed W0, authenticated independently from a later overlay capture.
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeFitSource {
    pub capture: TensorFile,
    pub checkpoint: PathBuf,
    pub source_substrate_sha256: String,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub numerical:Option<NativeNumericalFiles>,
    /// Independent static placement confirmation when the source has fitted placement.
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub placement_evidence: Option<TensorFile>,
}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeNumericalFiles {pub request:TensorFile,pub response:TensorFile}

/// Stock preview of one registered phase's token-zero emitter, relative to the capture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseCarrierMeasurement {
    pub preview_checkpoint: PathBuf,
    pub rail: portia_arch::wire::RailConsumerWitness,
}

/// A direction measured against the output head and the token identities that define it.
#[derive(Debug, Clone, PartialEq)]
pub enum MeasuredSqlReadout {
    Measured {
        direction: Vec<f64>,
        contrast: Option<crate::cartridge_compile::TokenReadoutContrastSpec>,
    },
    Degenerate,
    NoFitCompetitor,
}

impl MeasuredSqlReadout {
    pub(crate) fn from_direction(
        direction: Option<Vec<f64>>,
        contrast: Option<crate::cartridge_compile::TokenReadoutContrastSpec>,
    ) -> Self {
        match direction {
            Some(direction) => Self::Measured { direction, contrast },
            None => Self::Degenerate,
        }
    }

    pub(crate) fn direction(&self) -> Option<&[f64]> {
        match self {
            Self::Measured { direction, .. } => Some(direction),
            Self::Degenerate | Self::NoFitCompetitor => None,
        }
    }

    pub(crate) fn contrast(&self) -> Option<&crate::cartridge_compile::TokenReadoutContrastSpec> {
        match self {
            Self::Measured { contrast, .. } => contrast.as_ref(),
            Self::Degenerate | Self::NoFitCompetitor => None,
        }
    }

    pub(crate) fn omission(&self) -> Option<FitOmission> {
        match self {
            Self::Measured { .. } => None,
            Self::Degenerate => Some(FitOmission::DegenerateReadout),
            Self::NoFitCompetitor => Some(FitOmission::NoFitCompetitor),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitEvidence {
    /// Derived from registered world, fold and cursor roles, and never deserialized.
    #[serde(skip)]
    pub headwind_fit_rows: BTreeMap<String, Vec<usize>>,
    /// Derived from verified W_U rows, never accepted as a submitted omission.
    #[serde(skip)]
    pub measured_readouts: BTreeMap<String, MeasuredSqlReadout>,
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub post_think_readouts: BTreeMap<String,PostThinkReadout>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub phase_carriers: BTreeMap<String, PhaseCarrierMeasurement>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub native_source:Option<NativeFitSource>,
    /// Cold/warm capture of the installed token-zero producer, keyed by the allocated native receiver leaf.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub receiver_rails: BTreeMap<String, portia_arch::wire::RailConsumerWitness>,
    /// Required signed logit advantage at an allocated MarginAssist receiver.
    /// Omitting a receiver preserves its physical tie boundary.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub margin_floors: BTreeMap<String, f64>,
    #[serde(default,skip_serializing_if="PhysicalFitHistories::is_empty")]
    pub physical_histories: PhysicalFitHistories,
    /// In capture-matrix order, each post-divergence pair names its positive and negative gate row.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub paired_midpoints: BTreeMap<String, Vec<FitSiblingPair>>,
    pub stages: BTreeMap<String, Vec<EvidenceRow>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_replay: Option<crate::lowering::StageEvidenceArchive>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_substrate_sha256: Option<String>,
    /// Independent token histories and phase interventions for the installed recurrent register.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrent_shutter_request: Option<TensorFile>,
    /// Native token IDs, offsets, frames and other typed numerical operands bound by the capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operands: Option<TensorFile>,
}
impl FitEvidence {
    pub fn post_think_readout(&self,scoped_leaf:&str) -> anyhow::Result<Option<crate::cartridge_compile::TokenReadoutContrastSpec>> {
        use anyhow::{ensure,Context};
        use portia_core::{TokenId,CartridgeBank};
        let Some(entry)=self.post_think_readouts.get(scoped_leaf) else{return Ok(None)};
        ensure!(!entry.continuation_histories.is_empty(),"empty PostThink contrast registration");
        let mut continued=BTreeSet::new();
        for &i in &entry.continuation_histories {
            let h=self.physical_histories.tapes.get(i).context("unregistered PostThink sample")?;
            let span=h.spans.last().context("empty PostThink sample")?;
            let token=TokenId::new(*span.token_ids.last().context("missing executed continuation token")?);
            ensure!(h.fold==EvidenceFold::Fit && h.role==EvidenceRole::Positive &&
                span.requested_bank==CartridgeBank::ThinkingStance && token!=entry.close,
                "PostThink direction requires fit-only censored native continuations");
            if let Some(reports) = self.physical_histories.rollout_forced_thoughts.get(&i) {
                ensure!(self.physical_histories.acquisition.is_some() && !reports.is_empty() && reports.iter().all(|s| self.physical_histories.rollout_reports.contains_key(s)),
                    "censored rollout thought has no registered CalibrationTrain report");
            }
            self.physical_histories.verify_source_history(h)?;
            continued.insert(token);
        }
        let (promote_token_ids,suppress_token_ids)=match entry.polarity {
            PostThinkPolarity::CloseOverContinuation=>(vec![entry.close],continued.into_iter().collect()),
            PostThinkPolarity::ContinuationOverClose=>(continued.into_iter().collect(),vec![entry.close])
        };
        Ok(Some(crate::cartridge_compile::TokenReadoutContrastSpec{promote_token_ids,suppress_token_ids,competitor_by_row:Default::default(),suppress_weight:1.}))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitStage {
    pub key: String,
    pub layer: LayerIndex,
    pub kernel: FitKernel,
    pub inputs: BTreeMap<String, String>,
    pub selectors: FitSelectors,
    pub outputs: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorFile {
    pub path: PathBuf,
    pub sha256: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureFile {
    pub path: PathBuf,
    pub sha256: String,
    pub logical_sha256: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitCheckpoint {
    pub compatibility: CheckpointCompatibilityKey,
    pub revision: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitRequest {
    #[serde(default, skip_serializing_if = "super::FitKnobs::is_empty")]
    pub fit_knobs: super::FitKnobs,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_knobs_sha256: Option<String>,
    pub schema_version: String,
    pub compilation_mode: CompilationMode,
    pub plan_sha256: String,
    pub source_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_substrate_sha256: Option<String>,
    /// Independent token histories and phase interventions for the installed recurrent register.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrent_shutter_request: Option<TensorFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub micro_probe: Option<crate::rail_base::MicroProbeSpecWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_probe_sha256: Option<String>,
    pub checkpoint: FitCheckpoint,
    pub capture: CaptureFile,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supplemental: Option<TensorFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operands: Option<TensorFile>,
    pub stages: Vec<FitStage>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitResponse {
    pub schema_version: String,
    pub request_sha256: String,
    pub coefficients: TensorFile,
    pub measurements: BTreeMap<String, BTreeMap<String, f64>>,
}

pub struct PreparedFit {
    pub(crate) frozen_numerical: Option<crate::lowering::FrozenNumerical>,
    pub(super) rapid_selection: Option<crate::wire::fitting::RapidSelectionReceipt>,
    pub(super) stance_fragments: BTreeSet<String>,
    pub(crate) margin_floors: BTreeMap<String, f64>,
    pub(super) phase_carriers: BTreeMap<String,super::operations::phase::Carrier>,
    pub(super) native_source:Option<NativeFitSource>,
    pub(super) native_origin:Option<Box<crate::wire::fitting::NativeOrigin>>,
    pub request: FitRequest,
    pub required_packs: BTreeSet<String>,
    pub packs: BTreeMap<String, WorldFolds>,
    pub outcomes: BTreeMap<String, FitDisposition>,
    pub obligations: BTreeMap<String, PipeSlotObligationSpec>,
    pub measured_kernels: Vec<PlannedKernel>,
    pub(super) active_groups: Option<BTreeSet<usize>>,
    pub(super) receiver_rails: BTreeMap<String, portia_arch::wire::RailConsumerWitness>,
    pub(super) operation_rows: BTreeMap<String, Vec<EvidenceRow>>,
    /// Original registration matched to the actual predecessor history, by Fisher input ordinal.
    pub(super) fisher_histories: BTreeMap<String, Vec<Option<usize>>>,
    pub(super) semantic_history_indices: BTreeMap<String, Vec<usize>>,
    pub native_groups:BTreeSet<usize>,
    pub(crate) partial:bool,
    pub circuit: crate::ir::Circuit,
    pub allocation: crate::ir::regalloc::RegisterAllocationPlan,
    pub stage_replay: Option<crate::lowering::StageEvidenceArchive>,
    pub source_path: PathBuf,
    pub source_directory: PathBuf,
    pub stage_directory:PathBuf,
    pub installed_substrate_sha256: Option<String>,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub placement_profile: Option<PlacementProfileReceipt>,
    pub allocated: BTreeMap<String, (MountTarget, usize, usize)>,
    pub routing: Option<portia_arch::wire::deployment::BankRoutingPlan>,
    pub(super) wire_stage_keys: Vec<String>,
    pub capture: crate::cartridge_compile::TensorPipeCaptureResponse,
}

impl PreparedFit {
    /// Logical receipt key for each allocated wire in allocation order.
    pub fn wire_stage_keys(&self) -> &[String] {
        &self.wire_stage_keys
    }
}

#[cfg(test)]
mod w2c_kernel_wire_tests {
    use super::*;

    #[test]
    fn w2c_fit_kernels_serialize_byte_for_byte_matching_python_stages_wire() {
        let kernels = [
            (
                FitKernel::NullsafeDeficitPedal {
                    slots: 2,
                    angle_rad: 0.10,
                    tau: 1.5,
                    delta_sat: 1.0,
                    g_pos: 4.2,
                    g_neg: -8.4,
                    max_l2_leak: 0.25,
                    gate_softcap: None,
                    up_softcap: None,
                },
                "nullsafe_deficit_pedal",
            ),
            (
                FitKernel::OvCotangentPullback {
                    attn_layer: LayerIndex::new(15),
                    heads: vec![0, 3],
                    include_residual_identity: true,
                },
                "ov_cotangent_pullback",
            ),
            (
                FitKernel::RanIntersectionSvd {
                    subspace_rank_per_guild: 8,
                    output_rank: 2,
                    min_worst_guild_cos: 0.30,
                    protect_w_u_top: true,
                },
                "ran_intersection_svd",
            ),
            (
                FitKernel::SkewJudo2Slot {
                    angle_rad: 0.12,
                    g_pos: 4.2,
                    g_neg: -8.2,
                    max_l2_leak: 0.25,
                    gate_softcap: None,
                    up_softcap: None,
                },
                "skew_judo_2slot",
            ),
            (
                FitKernel::Heterodyne2Port {
                    slots: 2,
                    angle_rad: 0.11,
                    g_pos: 4.2,
                    g_neg: -8.6,
                    max_l2_leak: 0.25,
                    gate_softcap: Some(4.0),
                    up_softcap: Some(25.0),
                },
                "heterodyne_2port",
            ),
        ];

        for (kernel, expected_kind) in kernels {
            let val = serde_json::to_value(&kernel).expect("serialize FitKernel");
            assert_eq!(val["kind"].as_str(), Some(expected_kind));
            if expected_kind == "skew_judo_2slot" || expected_kind == "nullsafe_deficit_pedal" {
                assert!(
                    val.get("gate_softcap").is_none(),
                    "None softcaps must be omitted rather than serialized as null"
                );
            }
            let roundtrip: FitKernel =
                serde_json::from_value(val).expect("deserialize FitKernel roundtrip");
            assert_eq!(roundtrip, kernel);
        }
    }
}
