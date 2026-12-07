//! Concrete `Axis 3` intervention leaves (`PermanentDenseDelta`, `RecurrentSpanGate`,
//! `SwiGlu2SlotPedal`) and `0`-`CaptureRegistry` organ constructors (`compile_deltanet_mmu`).

use super::drain::DrainableIntervention;
use super::inputs::{ModelTopology, ModelTopologySnapshot};
use super::{
    HasInput, HasIntervention, InterventionSlot, InterventionSpec, MountIntervention, RailRuntime,
};
use crate::error::V2CompilerError;
use crate::export_safetensors::ProjectedDenseEditSpec;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::wire::{
    WireCartridgeManifestJson, WireDeltaNetHeadGateBiasJson, WireSlotEntryJson,
};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy, PrefillSegmentKind, WireBankKey};
use safetensors_surgeon::DenseDeltaSource2D;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

// ── 1. PermanentDenseDelta (`Layer A` static `.safetensors` low-rank delta) ──

#[derive(Debug, Clone, PartialEq)]
pub struct PermanentDenseDelta {
    pub tensor_name: String,
    pub rows: usize,
    pub cols: usize,
    pub rank: NonZeroUsize,
    /// Row-major `[rows, rank]`.
    pub left_rows_by_rank: Vec<f32>,
    /// Row-major `[rank, cols]`.
    pub right_rank_by_cols: Vec<f32>,
    pub protected_input_subspace: OrthonormalSubspace,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermanentDenseReceipt {
    pub tensor_name: String,
    pub rows: usize,
    pub cols: usize,
    pub rank: NonZeroUsize,
    pub protected_rank: usize,
}

impl PermanentDenseDelta {
    pub fn into_projected_spec(self) -> Result<ProjectedDenseEditSpec, V2CompilerError> {
        let r = self.rank.get();
        if self.tensor_name.trim().is_empty() || self.rows == 0 || self.cols == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "PermanentDenseDelta",
                reason: "tensor_name must be non-empty and rows, cols > 0".into(),
            });
        }
        if self.left_rows_by_rank.len() != self.rows.saturating_mul(r)
            || self.right_rank_by_cols.len() != r.saturating_mul(self.cols)
        {
            return Err(V2CompilerError::DimensionMismatch {
                context: "PermanentDenseDelta(LowRankFactors)",
                expected: self.rows * r + r * self.cols,
                actual: self.left_rows_by_rank.len() + self.right_rank_by_cols.len(),
            });
        }
        if self
            .left_rows_by_rank
            .iter()
            .chain(&self.right_rank_by_cols)
            .any(|v| !v.is_finite())
        {
            return Err(V2CompilerError::NonFiniteValue {
                context: "PermanentDenseDelta(LowRankFactors)",
            });
        }
        if self.protected_input_subspace.hidden_dim() != self.cols {
            return Err(V2CompilerError::DimensionMismatch {
                context: "PermanentDenseDelta(protected_input_subspace)",
                expected: self.cols,
                actual: self.protected_input_subspace.hidden_dim(),
            });
        }
        Ok(ProjectedDenseEditSpec {
            tensor_name: self.tensor_name,
            rows: self.rows,
            cols: self.cols,
            source: DenseDeltaSource2D::LowRankFactors {
                rank: self.rank,
                left_rows_by_rank: self.left_rows_by_rank,
                right_rank_by_cols: self.right_rank_by_cols,
            },
            protected_input_subspace: self.protected_input_subspace,
        })
    }
}

impl InterventionSpec for PermanentDenseDelta {
    type Staged = Vec<ProjectedDenseEditSpec>;
    type Receipt = PermanentDenseReceipt;
}

impl<Rt: RailRuntime> MountIntervention<Rt> for PermanentDenseDelta {
    type Error = Rt::Error;

    fn stage_mount(
        rt: &mut Rt,
        slot: &mut InterventionSlot<Self>,
        intv: Self,
    ) -> Result<Self::Receipt, Self::Error> {
        let rank = intv.rank;
        let spec = intv.into_projected_spec()?;
        if slot
            .staged
            .iter()
            .any(|existing| existing.tensor_name == spec.tensor_name)
        {
            return Err(V2CompilerError::WireIntegrity(format!(
                "duplicate PermanentDenseDelta mounted for tensor {:?}",
                spec.tensor_name
            ))
            .into());
        }
        let receipt = PermanentDenseReceipt {
            tensor_name: spec.tensor_name.clone(),
            rows: spec.rows,
            cols: spec.cols,
            rank,
            protected_rank: spec.protected_input_subspace.rank(),
        };
        rt.predecessor_mut().record_pending_dense(spec.clone());
        slot.staged.push(spec);
        Ok(receipt)
    }
}

impl DrainableIntervention for PermanentDenseDelta {
    fn drain_staged(
        staged: Vec<ProjectedDenseEditSpec>,
        dense_out: &mut Vec<ProjectedDenseEditSpec>,
        _manifest_out: &mut WireCartridgeManifestJson,
    ) -> Result<(), V2CompilerError> {
        for spec in staged {
            if dense_out.iter().any(|e| e.tensor_name == spec.tensor_name) {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "duplicate drained PermanentDenseDelta target {:?}",
                    spec.tensor_name
                )));
            }
            dense_out.push(spec);
        }
        Ok(())
    }
}

// ── 2. RecurrentSpanGate (`Edge 4` Gated-DeltaNet per-bank `in_proj_{a,b}` bias) ──

#[derive(Debug, Clone, PartialEq)]
pub struct RecurrentSpanGate {
    pub deltanet_layer: LayerIndex,
    pub n_v_heads: usize,
    pub by_bank: BTreeMap<CartridgeBank, WireDeltaNetHeadGateBiasJson>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecurrentSpanGateReceipt {
    pub deltanet_layer: LayerIndex,
    pub n_v_heads: usize,
    pub steered_banks: Vec<CartridgeBank>,
    pub slow_heads_frozen: usize,
}

impl RecurrentSpanGate {
    pub fn validate(&self) -> Result<(), V2CompilerError> {
        if self.n_v_heads == 0 || self.by_bank.is_empty() {
            return Err(V2CompilerError::WireIntegrity(
                "RecurrentSpanGate requires n_v_heads > 0 and >= 1 steered bank".into(),
            ));
        }
        for (&bank, bias) in &self.by_bank {
            if bank == CartridgeBank::Base {
                return Err(V2CompilerError::WireIntegrity(
                    "Base bank is forbidden in RecurrentSpanGate (ColdSeam4 Base passthrough must remain exact zero)"
                        .into(),
                ));
            }
            bias.verify_integrity(Some(self.n_v_heads))?;
            if !bias.has_nonzero_bias() {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "RecurrentSpanGate L{} bank {} carries an all-zero no-op bias",
                    self.deltanet_layer,
                    bank.wire_key()
                )));
            }
        }
        Ok(())
    }
}

impl InterventionSpec for RecurrentSpanGate {
    type Staged = Vec<Self>;
    type Receipt = RecurrentSpanGateReceipt;
}

impl<Rt: RailRuntime> MountIntervention<Rt> for RecurrentSpanGate {
    type Error = Rt::Error;

    fn stage_mount(
        rt: &mut Rt,
        slot: &mut InterventionSlot<Self>,
        intv: Self,
    ) -> Result<Self::Receipt, Self::Error> {
        intv.validate()?;
        let mut slow_heads_frozen = 0usize;
        for (&bank, bias) in &intv.by_bank {
            let frozen = bias
                .in_proj_a_bias
                .iter()
                .zip(&bias.in_proj_b_bias)
                .filter(|(&da, &db)| da < 0.0 || db < 0.0)
                .count();
            slow_heads_frozen = slow_heads_frozen.max(frozen);
            rt.predecessor_mut().record_pending_recurrent(
                intv.deltanet_layer,
                bank,
                bias.clone(),
            );
        }
        let receipt = RecurrentSpanGateReceipt {
            deltanet_layer: intv.deltanet_layer,
            n_v_heads: intv.n_v_heads,
            steered_banks: intv.by_bank.keys().copied().collect(),
            slow_heads_frozen,
        };
        slot.staged.push(intv);
        Ok(receipt)
    }
}

impl DrainableIntervention for RecurrentSpanGate {
    fn drain_staged(
        staged: Vec<Self>,
        _dense_out: &mut Vec<ProjectedDenseEditSpec>,
        manifest_out: &mut WireCartridgeManifestJson,
    ) -> Result<(), V2CompilerError> {
        for gate in staged {
            gate.validate()?;
            for (bank, bias) in gate.by_bank {
                let bank_map = manifest_out
                    .recurrent_span_gates
                    .entry(WireBankKey(bank))
                    .or_default();
                if let Some(prev) = bank_map.layers.insert(gate.deltanet_layer, bias.clone()) {
                    if prev != bias {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "conflicting RecurrentSpanGate biases at bank {} layer {}",
                            bank.wire_key(),
                            gate.deltanet_layer
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

// ── 3. SwiGlu2SlotPedal (`Layer B` 2-slot SwiGLU intervention) ───────────────

#[derive(Debug, Clone, PartialEq)]
pub struct SwiGlu2SlotPedal {
    pub mount: MountPolicy,
    pub layer: LayerIndex,
    pub hidden_dim: usize,
    pub entry: WireSlotEntryJson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwiGluPedalReceipt {
    pub mount: MountPolicy,
    pub layer: LayerIndex,
    pub slot_lo: usize,
    pub slot_hi: usize,
}

impl SwiGlu2SlotPedal {
    pub fn validate(&self, base_intermediate_size: usize) -> Result<(), V2CompilerError> {
        if self.mount == MountPolicy::DynamicBank(CartridgeBank::Base) {
            return Err(V2CompilerError::WireIntegrity(
                "ColdSeam4 forbids mounting SwiGlu2SlotPedal on CartridgeBank::Base".into(),
            ));
        }
        if self.entry.slot_lo < base_intermediate_size
            || self.entry.slot_hi != self.entry.slot_lo.saturating_add(2)
        {
            return Err(V2CompilerError::WireIntegrity(format!(
                "SwiGlu2SlotPedal at L{} requires a contiguous 2-slot widened interval >= {base_intermediate_size}, got [{}..{})",
                self.layer, self.entry.slot_lo, self.entry.slot_hi
            )));
        }
        self.entry.verify_dimensions(self.hidden_dim)
    }
}

impl InterventionSpec for SwiGlu2SlotPedal {
    type Staged = Vec<Self>;
    type Receipt = SwiGluPedalReceipt;
}

impl<Rt: RailRuntime> MountIntervention<Rt> for SwiGlu2SlotPedal {
    type Error = Rt::Error;

    fn stage_mount(
        rt: &mut Rt,
        slot: &mut InterventionSlot<Self>,
        intv: Self,
    ) -> Result<Self::Receipt, Self::Error> {
        let base_m = rt.geometry().base_intermediate_size;
        intv.validate(base_m)?;
        for existing in &slot.staged {
            if existing.layer == intv.layer
                && existing.mount.co_mounted_with(intv.mount)
                && intv.entry.slot_lo < existing.entry.slot_hi
                && existing.entry.slot_lo < intv.entry.slot_hi
            {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "overlapping SwiGlu2SlotPedal slot interval [{}..{}) on L{} ({})",
                    intv.entry.slot_lo,
                    intv.entry.slot_hi,
                    intv.layer,
                    intv.mount.wire_key()
                ))
                .into());
            }
        }
        let receipt = SwiGluPedalReceipt {
            mount: intv.mount,
            layer: intv.layer,
            slot_lo: intv.entry.slot_lo,
            slot_hi: intv.entry.slot_hi,
        };
        rt.predecessor_mut()
            .record_pending_swiglu(intv.mount, intv.layer, intv.entry.clone());
        slot.staged.push(intv);
        Ok(receipt)
    }
}

impl DrainableIntervention for SwiGlu2SlotPedal {
    fn drain_staged(
        staged: Vec<Self>,
        _dense_out: &mut Vec<ProjectedDenseEditSpec>,
        manifest_out: &mut WireCartridgeManifestJson,
    ) -> Result<(), V2CompilerError> {
        for pedal in staged {
            pedal.validate(manifest_out.base_intermediate_size)?;
            let needed_widened = pedal
                .entry
                .slot_hi
                .saturating_sub(manifest_out.base_intermediate_size);
            if needed_widened > manifest_out.widened_slots {
                manifest_out.widened_slots = needed_widened;
            }
            let layers = match pedal.mount {
                MountPolicy::PermanentStatic => &mut manifest_out.permanent_static,
                MountPolicy::DynamicBank(b) => {
                    manifest_out.banks.entry(WireBankKey(b)).or_default()
                }
            };
            layers.entry(pedal.layer).or_default().push(pedal.entry);
        }
        Ok(())
    }
}

// ── 4. Zero-CaptureRegistry `compile_deltanet_mmu` Organ (`Quot.lift h_mmu`) ─

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetMmuOrganSpec {
    pub deltanet_layer: LayerIndex,
    /// Idle retention threshold separating slow `Carry` heads (`α₀ >= slow_alpha_floor`) from fast `Scratch` heads.
    pub slow_alpha_floor: f64,
    /// Dual `(Δa <= -6, Δb <= -4)` freeze applied to slow `Carry` heads during `ThinkingStance` & `ModePlan:*`.
    pub think_in_proj_a_bias: f32,
    pub think_in_proj_b_bias: f32,
    /// Banks frozen during transient scratchpad generation (`ThinkingStance`, `ModePlan:*`).
    pub scratch_freeze_banks: Vec<CartridgeBank>,
    /// Optional `Prefill:ToolObsError` `(Δa_flush > 0, Δb_block < 0)` scrub on slow `Carry` heads.
    pub flush_on_tool_obs_error: Option<(f32, f32)>,
}

impl DeltaNetMmuOrganSpec {
    #[must_use]
    pub fn canonical_thinking_mmu(deltanet_layer: LayerIndex) -> Self {
        Self {
            deltanet_layer,
            slow_alpha_floor: 0.95,
            think_in_proj_a_bias: -6.0,
            think_in_proj_b_bias: -4.0,
            scratch_freeze_banks: vec![CartridgeBank::ThinkingStance],
            flush_on_tool_obs_error: Some((4.0, -5.0)),
        }
    }

    pub fn synthesize_gate(
        &self,
        topo: &ModelTopologySnapshot,
    ) -> Result<RecurrentSpanGate, V2CompilerError> {
        let dn = topo
            .deltanet_layers
            .get(&self.deltanet_layer)
            .ok_or_else(|| V2CompilerError::InvalidConfig {
                context: "compile_deltanet_mmu",
                reason: format!(
                    "model {:?} has no Gated-DeltaNet topology at layer {}",
                    topo.model_id, self.deltanet_layer
                ),
            })?;
        let n = dn.num_v_heads;
        if n == 0
            || !self.slow_alpha_floor.is_finite()
            || !self.think_in_proj_a_bias.is_finite()
            || !self.think_in_proj_b_bias.is_finite()
            || (self.think_in_proj_a_bias == 0.0 && self.think_in_proj_b_bias == 0.0)
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "compile_deltanet_mmu",
                reason: "expected finite nonzero think biases and num_v_heads > 0".into(),
            });
        }
        let slow_mask: Vec<bool> = match &dn.idle_retention_alphas {
            Some(alphas) if alphas.len() == n => {
                let mask: Vec<bool> = alphas.iter().map(|&a| a >= self.slow_alpha_floor).collect();
                if mask.iter().any(|&b| b) {
                    mask
                } else {
                    vec![true; n]
                }
            }
            _ => vec![true; n],
        };

        let freeze_bias = WireDeltaNetHeadGateBiasJson {
            in_proj_a_bias: slow_mask
                .iter()
                .map(|&slow| if slow { self.think_in_proj_a_bias } else { 0.0 })
                .collect(),
            in_proj_b_bias: slow_mask
                .iter()
                .map(|&slow| if slow { self.think_in_proj_b_bias } else { 0.0 })
                .collect(),
        };

        let mut by_bank = BTreeMap::new();
        for &bank in &self.scratch_freeze_banks {
            by_bank.insert(bank, freeze_bias.clone());
        }
        if let Some((flush_da, flush_db)) = self.flush_on_tool_obs_error {
            if !flush_da.is_finite() || !flush_db.is_finite() || (flush_da == 0.0 && flush_db == 0.0)
            {
                return Err(V2CompilerError::InvalidConfig {
                    context: "compile_deltanet_mmu(ToolObsError)",
                    reason: "flush_on_tool_obs_error requires finite nonzero biases".into(),
                });
            }
            by_bank.insert(
                CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObsError),
                WireDeltaNetHeadGateBiasJson {
                    in_proj_a_bias: slow_mask
                        .iter()
                        .map(|&slow| if slow { flush_da } else { 0.0 })
                        .collect(),
                    in_proj_b_bias: slow_mask
                        .iter()
                        .map(|&slow| if slow { flush_db } else { 0.0 })
                        .collect(),
                },
            );
        }

        Ok(RecurrentSpanGate {
            deltanet_layer: self.deltanet_layer,
            n_v_heads: n,
            by_bank,
        })
    }
}

/// Compile a `Quot.lift h_mmu` `Gated-DeltaNet` span gate requiring **only**
/// `HasInput<ModelTopology, _> + HasIntervention<RecurrentSpanGate, _>` (`0` `RolloutCaptureInput`,
/// `0` fake `CaptureRegistry`!).
pub fn compile_deltanet_mmu<B, IdxTopo, IdxGate>(
    bus: &mut B,
    spec: &DeltaNetMmuOrganSpec,
) -> Result<RecurrentSpanGateReceipt, B::Error>
where
    B: HasInput<ModelTopology, IdxTopo> + HasIntervention<RecurrentSpanGate, IdxGate>,
{
    let topo = bus.load_input(&())?;
    let gate = spec.synthesize_gate(&topo)?;
    bus.mount(gate)
}
