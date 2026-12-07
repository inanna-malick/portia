//! Concrete `Axis 1` input leaves (`ModelTopology`, `MicroStemInput`, `RolloutCaptureInput`,
//! `DonorBridgeInput`, `ShardDiffInput`) with **`0` LCD super-traits**.

use super::{AcquireInput, InputSlot, InputSpec, RailRuntime, StageRailRt};
use crate::cartridge_compile::gpu_fit::FitCheckpoint;
use crate::error::V2CompilerError;
use crate::export_safetensors::ProjectedDenseEditSpec;
use crate::lowering::tables::ModelGeometryTables;
use crate::lowering::{
    CaptureRegistry, StageCaptureRequest, StageDriver, StageObservation, StagePass,
};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::StateMatrix;
use crate::solvers::deltanet::scrub::RetentionSchedule;
use crate::wire::WireCartridgeManifestJson;
use portia_core::LayerIndex;
use safetensors_surgeon::DenseDeltaSource2D;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

// ── 1. ModelTopology (`0` forward passes, `0` CaptureRegistry) ───────────────

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetLayerTopology {
    pub layer: LayerIndex,
    pub hidden_dim: usize,
    pub num_v_heads: usize,
    pub idle_retention_alphas: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GqaLayerTopology {
    pub layer: LayerIndex,
    pub hidden_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
}

#[derive(Debug, Clone)]
pub struct ModelTopologySnapshot {
    pub model_id: String,
    pub base_intermediate_size: usize,
    pub widened_slot_capacity: usize,
    pub deltanet_layers: BTreeMap<LayerIndex, DeltaNetLayerTopology>,
    pub gqa_layers: BTreeMap<LayerIndex, GqaLayerTopology>,
    pub w_u_top_basis: Option<OrthonormalSubspace>,
}

impl ModelTopologySnapshot {
    #[must_use]
    pub fn from_geometry_tables(geom: &ModelGeometryTables) -> Self {
        let deltanet_layers = geom
            .deltanet_layers
            .iter()
            .map(|(&idx, dn)| {
                let n = dn.num_heads();
                let idle_retention_alphas = match dn.retention() {
                    RetentionSchedule::PerHead(_) => {
                        let alphas: Vec<f64> =
                            (0..n).filter_map(|h| dn.idle_alpha(h).ok()).collect();
                        (alphas.len() == n).then_some(alphas)
                    }
                    RetentionSchedule::Uniform => None,
                };
                let layer = LayerIndex::new(idx);
                (
                    layer,
                    DeltaNetLayerTopology {
                        layer,
                        hidden_dim: dn.hidden_dim(),
                        num_v_heads: n,
                        idle_retention_alphas,
                    },
                )
            })
            .collect();
        let gqa_layers = geom
            .gqa_layers
            .iter()
            .map(|(&idx, g)| {
                let layer = LayerIndex::new(idx);
                (
                    layer,
                    GqaLayerTopology {
                        layer,
                        hidden_dim: g.hidden_dim,
                        num_q_heads: g.num_q_heads,
                        num_kv_heads: g.num_kv_heads,
                        head_dim: g.head_dim,
                        rotary_dim: g.rotary_dim,
                    },
                )
            })
            .collect();
        Self {
            model_id: geom.model_id.clone(),
            base_intermediate_size: geom.base_intermediate_size,
            widened_slot_capacity: geom.widened_slot_capacity,
            deltanet_layers,
            gqa_layers,
            w_u_top_basis: geom.w_u_top_basis.clone(),
        }
    }
}

/// Static checkpoint & attention/DeltaNet topology input leaf (`Query = ()`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelTopology;

impl InputSpec for ModelTopology {
    type Query = ();
    type CacheState = Option<Arc<ModelTopologySnapshot>>;
    type Data = Arc<ModelTopologySnapshot>;
}

impl<Rt: RailRuntime> AcquireInput<Rt> for ModelTopology {
    type Error = Rt::Error;

    fn acquire(
        rt: &mut Rt,
        slot: &mut InputSlot<Self>,
        _req: &(),
    ) -> Result<Self::Data, Self::Error> {
        if let Some(cached) = &slot.state {
            return Ok(Arc::clone(cached));
        }
        let snap = Arc::new(ModelTopologySnapshot::from_geometry_tables(rt.geometry()));
        slot.state = Some(Arc::clone(&snap));
        Ok(snap)
    }
}

// ── 2. MicroStemInput (`Edge 1`: `< 0.4s` inline VRAM `micro_probe`, `0` disk ferry) ──

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicroProbeHook {
    ResidPre,
    #[default]
    PreMlpNormalized,
    ResidPost,
    ResidualAfterAttention,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicroProbeSpanWire {
    pub bank: String,
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicroProbeStemWire {
    pub stem_id: String,
    pub spans: Vec<MicroProbeSpanWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor_pos: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaseDeltaWire {
    pub base_checkpoint: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_substrate_sha256: Option<String>,
    pub tensor_names: Vec<String>,
    pub top_k: usize,
}

/// Wire format matching `scripts/mech_interp/circuit_gpu_fitter/stage_forward/mount.py:read_layer_a_dense_deltas`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerAProjectedDeltaWire {
    pub tensor_name: String,
    pub rows: usize,
    pub cols: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<NonZeroUsize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_rows_by_rank: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right_rank_by_cols: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_row_major: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_input_basis_rows: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_rank: Option<usize>,
}

impl From<&ProjectedDenseEditSpec> for LayerAProjectedDeltaWire {
    fn from(spec: &ProjectedDenseEditSpec) -> Self {
        let (q_rank_raw, basis_rows) = spec.basis_rows_flat();
        let (q_rank, protected_input_basis_rows) = if q_rank_raw > 0 {
            (Some(q_rank_raw), basis_rows)
        } else {
            (None, Vec::new())
        };
        match &spec.source {
            DenseDeltaSource2D::LowRankFactors {
                rank,
                left_rows_by_rank,
                right_rank_by_cols,
            } => Self {
                tensor_name: spec.tensor_name.clone(),
                rows: spec.rows,
                cols: spec.cols,
                rank: Some(*rank),
                left_rows_by_rank: Some(left_rows_by_rank.clone()),
                right_rank_by_cols: Some(right_rank_by_cols.clone()),
                delta_row_major: None,
                protected_input_basis_rows,
                q_rank,
            },
            DenseDeltaSource2D::MaterializedRowMajor(flat) => Self {
                tensor_name: spec.tensor_name.clone(),
                rows: spec.rows,
                cols: spec.cols,
                rank: None,
                left_rows_by_rank: None,
                right_rank_by_cols: None,
                delta_row_major: Some(flat.clone()),
                protected_input_basis_rows,
                q_rank,
            },
        }
    }
}

/// Wire format matching `scripts/mech_interp/circuit_gpu_fitter/stage_forward/micro_probe/__init__.py:parse_micro_probe_spec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicroProbeSpecWire {
    pub stems: Vec<MicroProbeStemWire>,
    pub layers: Vec<usize>,
    #[serde(default)]
    pub hook: MicroProbeHook,
    #[serde(default = "default_true")]
    pub capture_residuals: bool,
    #[serde(default)]
    pub capture_final_norm: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocab_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub w_u_top_k: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_window: Option<usize>,
    #[serde(default = "default_probe_prefix")]
    pub output_prefix: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub layer_outputs: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount_manifest: Option<WireCartridgeManifestJson>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_a_dense_deltas: Vec<LayerAProjectedDeltaWire>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_delta: Option<BaseDeltaWire>,
}

const fn default_true() -> bool {
    true
}

const fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

fn default_probe_prefix() -> String {
    "probe".to_string()
}

/// Standalone `"op": "micro_probe"` RPC request (`portia-micro-probe-request-v1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicroProbeRpcRequest {
    pub schema_version: String,
    pub installed_substrate_sha256: String,
    pub checkpoint: FitCheckpoint,
    pub micro_probe: MicroProbeSpecWire,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_id: Option<String>,
}

impl MicroProbeRpcRequest {
    #[must_use]
    pub fn new(
        installed_substrate_sha256: impl Into<String>,
        checkpoint: FitCheckpoint,
        micro_probe: MicroProbeSpecWire,
    ) -> Self {
        Self {
            schema_version: "portia-micro-probe-request-v1".to_string(),
            installed_substrate_sha256: installed_substrate_sha256.into(),
            checkpoint,
            micro_probe,
            probe_id: None,
        }
    }
}

/// Standalone `"op": "micro_probe"` RPC acknowledgement (`portia-micro-probe-response-v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MicroProbeRpcResponse {
    pub schema_version: String,
    pub request_sha256: String,
    pub probe_sha256: String,
    pub tensor_shapes: BTreeMap<String, Vec<usize>>,
    pub measurements: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MicroStemObservation {
    pub activation: Vec<f64>,
    pub residual: Option<Vec<f64>>,
    pub vram_probe_sha256: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct MicroProbeBatchResult {
    pub vram_probe_sha256: Option<String>,
    /// Keyed by `(stem_id, layer, hook)`.
    pub observations: BTreeMap<(String, LayerIndex, MicroProbeHook), MicroStemObservation>,
    pub measurements: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MicroStemLookup {
    pub stem: MicroProbeStemWire,
    pub layer: LayerIndex,
    pub hook: MicroProbeHook,
}

#[derive(Debug, Clone, Default)]
pub struct MicroStemCache {
    /// Epoch-scoped cache: `(predecessor_epoch, stem_id, layer, hook) -> MicroStemObservation`.
    /// Advancing `predecessor.epoch` across `Seq(>>)` automatically isolates downstream reads!
    pub by_epoch: BTreeMap<(u64, String, LayerIndex, MicroProbeHook), MicroStemObservation>,
    pub batches_dispatched: usize,
}

/// Inline VRAM stem probe leaf (`Edge 1`, `< 64` stems per Haxl batch).
#[derive(Debug, Clone, Copy, Default)]
pub struct MicroStemInput;

impl InputSpec for MicroStemInput {
    type Query = MicroStemLookup;
    type CacheState = MicroStemCache;
    type Data = MicroStemObservation;
}

impl<Rt: RailRuntime> AcquireInput<Rt> for MicroStemInput {
    type Error = Rt::Error;

    fn acquire(
        rt: &mut Rt,
        slot: &mut InputSlot<Self>,
        req: &MicroStemLookup,
    ) -> Result<Self::Data, Self::Error> {
        let epoch = rt.predecessor().epoch;
        let cache_key = (epoch, req.stem.stem_id.clone(), req.layer, req.hook);
        if let Some(hit) = slot.state.by_epoch.get(&cache_key) {
            return Ok(hit.clone());
        }
        let pred = rt.predecessor();
        let spec = MicroProbeSpecWire {
            stems: vec![req.stem.clone()],
            layers: vec![req.layer.get()],
            hook: req.hook,
            capture_residuals: true,
            capture_final_norm: false,
            vocab_token_ids: Vec::new(),
            w_u_top_k: 0,
            prefix_window: None,
            output_prefix: "probe".to_string(),
            layer_outputs: BTreeMap::new(),
            mount_manifest: pred.manifest.clone(),
            layer_a_dense_deltas: pred
                .layer_a_dense_deltas
                .iter()
                .map(LayerAProjectedDeltaWire::from)
                .collect(),
            base_delta: None,
        };
        let batch = rt.execute_micro_probe(&spec)?;
        slot.state.batches_dispatched += 1;
        for ((stem_id, ly, hk), obs) in batch.observations {
            slot.state.by_epoch.insert((epoch, stem_id, ly, hk), obs);
        }
        slot.state.by_epoch.get(&cache_key).cloned().ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!(
                "micro_probe response omitted requested stem {:?} at L{}",
                req.stem.stem_id, req.layer
            ))
            .into()
        })
    }
}

// ── 3. RolloutCaptureInput (`StageTraversal` / `StageDriver` stage forward) ──

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct StageCaptureQuery {
    pub stage_index: usize,
    pub pass: StagePass,
}

#[derive(Default)]
pub struct RolloutCaptureCache {
    pub by_epoch: BTreeMap<(u64, StageCaptureQuery), Arc<StageObservation>>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RolloutCaptureInput;

impl InputSpec for RolloutCaptureInput {
    type Query = StageCaptureQuery;
    type CacheState = RolloutCaptureCache;
    type Data = Arc<StageObservation>;
}

impl<D: StageDriver> AcquireInput<StageRailRt<'_, D>> for RolloutCaptureInput {
    type Error = D::Error;

    fn acquire(
        rt: &mut StageRailRt<'_, D>,
        slot: &mut InputSlot<Self>,
        req: &StageCaptureQuery,
    ) -> Result<Self::Data, Self::Error> {
        if !rt.active_predecessor.layer_a_dense_deltas.is_empty() {
            return Err(V2CompilerError::InvalidConfig {
                context: "RolloutCaptureInput",
                reason: format!(
                    "StageCaptureRequest cannot replay {} committed Layer-A PermanentDenseDelta predecessor edit(s); use MicroStemInput (`micro_probe`) or export a Layer-A trunk checkpoint before StageTraversal capture",
                    rt.active_predecessor.layer_a_dense_deltas.len()
                ),
            }
            .into());
        }
        let epoch = rt.active_predecessor.epoch;
        if let Some(hit) = slot.state.by_epoch.get(&(epoch, *req)) {
            return Ok(Arc::clone(hit));
        }
        let stage = rt
            .traversal
            .stages()
            .iter()
            .find(|s| s.stage_index == req.stage_index)
            .ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!(
                    "RolloutCaptureInput requested unknown stage_index {}",
                    req.stage_index
                ))
            })?;
        let empty_registry = CaptureRegistry::new();
        let capture_req = StageCaptureRequest {
            resident: rt.traversal.resident(),
            pass: req.pass,
            stage,
            allocation: rt.traversal.allocation_plan(),
            mounted_groups: &stage.predecessor_groups,
            replay_histories: None,
        };
        let obs = Arc::new(rt.driver.capture(
            &capture_req,
            rt.active_predecessor.manifest.as_ref(),
            (req.pass == StagePass::Deployed).then_some(&empty_registry),
        )?);
        slot.state
            .by_epoch
            .insert((epoch, *req), Arc::clone(&obs));
        Ok(obs)
    }
}

// ── 4. DonorBridgeInput (4B -> 0.8B/2B cross-scale shared-prefix states) ─────

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct DonorBridgeQuery {
    pub shared_prefix_id: String,
    pub donor_layer: LayerIndex,
    pub recip_layer: LayerIndex,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DonorBridgePair {
    pub donor_states: StateMatrix,
    pub recip_states: StateMatrix,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DonorBridgeInput;

impl InputSpec for DonorBridgeInput {
    type Query = DonorBridgeQuery;
    type CacheState = BTreeMap<DonorBridgeQuery, DonorBridgePair>;
    type Data = DonorBridgePair;
}

impl<Rt: RailRuntime> AcquireInput<Rt> for DonorBridgeInput {
    type Error = Rt::Error;

    fn acquire(
        _rt: &mut Rt,
        slot: &mut InputSlot<Self>,
        req: &DonorBridgeQuery,
    ) -> Result<Self::Data, Self::Error> {
        slot.state.get(req).cloned().ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!(
                "DonorBridgeInput missing preloaded donor/recipient pair {:?} (L{} -> L{})",
                req.shared_prefix_id, req.donor_layer, req.recip_layer
            ))
            .into()
        })
    }
}

// ── 5. ShardDiffInput (`svd(W_post - W_base)` static Layer-A diff factors) ───

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ShardDiffQuery {
    pub tensor_name: String,
    pub top_k: NonZeroUsize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShardDiffFactors {
    pub tensor_name: String,
    pub rows: usize,
    pub cols: usize,
    pub rank: NonZeroUsize,
    /// Row-major `[rows, rank]` left singular vectors scaled by `singular_values`.
    pub left_rows_by_rank: Vec<f32>,
    /// Row-major `[rank, cols]` right singular vectors `V^T`.
    pub right_rank_by_cols: Vec<f32>,
    pub singular_values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ShardDiffInput;

impl InputSpec for ShardDiffInput {
    type Query = ShardDiffQuery;
    type CacheState = BTreeMap<String, ShardDiffFactors>;
    type Data = ShardDiffFactors;
}

impl<Rt: RailRuntime> AcquireInput<Rt> for ShardDiffInput {
    type Error = Rt::Error;

    fn acquire(
        _rt: &mut Rt,
        slot: &mut InputSlot<Self>,
        req: &ShardDiffQuery,
    ) -> Result<Self::Data, Self::Error> {
        let found = slot.state.get(&req.tensor_name).ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!(
                "ShardDiffInput missing preloaded diff factors for {:?}",
                req.tensor_name
            ))
        })?;
        let k = req.top_k.get().min(found.rank.get());
        let rank = NonZeroUsize::new(k).ok_or_else(|| {
            V2CompilerError::WireIntegrity("ShardDiffInput top_k resolved to zero".into())
        })?;
        if rank == found.rank {
            return Ok(found.clone());
        }
        let orig_r = found.rank.get();
        let mut left = Vec::with_capacity(found.rows * k);
        for r in 0..found.rows {
            left.extend_from_slice(&found.left_rows_by_rank[r * orig_r..r * orig_r + k]);
        }
        let right = found.right_rank_by_cols[..k * found.cols].to_vec();
        Ok(ShardDiffFactors {
            tensor_name: found.tensor_name.clone(),
            rows: found.rows,
            cols: found.cols,
            rank,
            left_rows_by_rank: left,
            right_rank_by_cols: right,
            singular_values: found.singular_values[..k].to_vec(),
        })
    }
}

/// Extend `StageTraversal` with read-only access to its `RegisterAllocationPlan` for `RolloutCaptureInput`.
impl crate::lowering::StageTraversal<'_> {
    #[inline]
    #[must_use]
    pub fn allocation_plan(&self) -> &crate::ir::regalloc::RegisterAllocationPlan {
        self.raw_allocation_plan()
    }
}
