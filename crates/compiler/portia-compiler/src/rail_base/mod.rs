//! `3`-Axis `frunk_core` Heterogeneous Compiler Bus (`RailBase<Rt, InH, SigH, IntH>`).
//!
//! Composes arbitrary organ compilation passes over stock [`frunk_core::hlist::Selector`]
//! (`frunk_core::indices::{Here, There}` Peano witnesses) and [`frunk_core::hlist::HFoldLeftable`]
//! (`Poly(DrainStep)`) with **`0` central monolith traits**, **`0` LCD super-traits**, and
//! **`0` custom `HCons` / `HNil` recursion traits**, while wrapping all `517` LOC of
//! [`crate::lowering::StageTraversal`] placement and detached archive custody.

pub mod circuit_eval;
pub mod drain;
pub mod inputs;
pub mod interventions;
pub mod signals;

pub use circuit_eval::{
    eval_circuit_plan_on_rail, CircuitNodePlan, CoalescedSodKey, EvaluatedCircuitStageReceipt,
    LeafEvalAction, ParallelProbeBatcher, SeqBarrierCommitter,
};
pub use drain::{
    build_projected_dense_patch_plan, DrainAcc, DrainStep, DrainableIntervention,
};
pub use inputs::{
    BaseDeltaWire, DeltaNetLayerTopology, DonorBridgeInput, DonorBridgePair, DonorBridgeQuery,
    GqaLayerTopology, LayerAProjectedDeltaWire, MicroProbeBatchResult, MicroProbeHook,
    MicroProbeRpcRequest, MicroProbeRpcResponse, MicroProbeSpanWire, MicroProbeSpecWire,
    MicroProbeStemWire, MicroStemInput, MicroStemLookup, MicroStemObservation, ModelTopology,
    ModelTopologySnapshot, RolloutCaptureInput, ShardDiffFactors, ShardDiffInput, ShardDiffQuery,
    StageCaptureQuery,
};
pub use interventions::{
    compile_deltanet_mmu, DeltaNetMmuOrganSpec, PermanentDenseDelta, PermanentDenseReceipt,
    RecurrentSpanGate, RecurrentSpanGateReceipt, SwiGlu2SlotPedal, SwiGluPedalReceipt,
};
pub use signals::{
    GuildContrastPair, PlatoBridge, PlatoBridgeObs, Ran4GuildObs, Ran4GuildSubspace,
    TuningForkAxis, TuningForkObs,
};

use crate::error::V2CompilerError;
use crate::export_safetensors::ProjectedDenseEditSpec;
use crate::lowering::tables::ModelGeometryTables;
use crate::lowering::{StageDriver, StageTraversal};
use crate::wire::{
    WireCartridgeManifestJson, WireDeltaNetHeadGateBiasJson, WireSlotEntryJson,
};
use frunk_core::hlist::{HNil, Selector};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy, WireBankKey};
use std::collections::{BTreeMap, BTreeSet};

/// Heterogeneous `3`-axis compiler bus (`Runtime × Inputs × Signals × Interventions`).
pub struct RailBase<Rt, InH, SigH, IntH> {
    pub rt: Rt,
    pub inputs: InH,
    pub signals: SigH,
    pub interventions: IntH,
}

impl<Rt, InH, SigH, IntH> RailBase<Rt, InH, SigH, IntH> {
    #[inline]
    #[must_use]
    pub const fn new(rt: Rt, inputs: InH, signals: SigH, interventions: IntH) -> Self {
        Self {
            rt,
            inputs,
            signals,
            interventions,
        }
    }
}

impl<Rt> RailBase<Rt, HNil, HNil, HNil> {
    #[inline]
    #[must_use]
    pub const fn empty(rt: Rt) -> Self {
        Self::new(rt, HNil, HNil, HNil)
    }
}

impl<Rt, InH: Default, SigH: Default, IntH: Default> RailBase<Rt, InH, SigH, IntH> {
    #[inline]
    #[must_use]
    pub fn with_defaults(rt: Rt) -> Self {
        Self {
            rt,
            inputs: InH::default(),
            signals: SigH::default(),
            interventions: IntH::default(),
        }
    }
}

/// Shared error carrier so multi-bound organs (`HasInput + HasIntervention`) avoid `Error = ...` noise.
pub trait RailBus {
    type Error: From<V2CompilerError>;
}

/// Typed read-only / cached input specification (`Axis 1`).
pub trait InputSpec: Sized {
    type Query: ?Sized;
    type CacheState: Default;
    type Data;
}

/// Per-leaf mutable cache cell stored inside `InH`.
#[derive(Debug, Clone)]
pub struct InputSlot<I: InputSpec> {
    pub state: I::CacheState,
}

impl<I: InputSpec> Default for InputSlot<I> {
    fn default() -> Self {
        Self {
            state: I::CacheState::default(),
        }
    }
}

/// Typed derived latent signal specification (`Axis 2`).
pub trait SignalSpec: Sized {
    type CacheState: Default;
    type Obs;
}

/// Per-leaf mutable signal memoization cell stored inside `SigH`.
#[derive(Debug, Clone)]
pub struct SignalSlot<S: SignalSpec> {
    pub state: S::CacheState,
}

impl<S: SignalSpec> Default for SignalSlot<S> {
    fn default() -> Self {
        Self {
            state: S::CacheState::default(),
        }
    }
}

/// Typed physical weight or recurrent span-gate intervention specification (`Axis 3`).
pub trait InterventionSpec: Sized {
    type Staged: Default;
    type Receipt;
}

/// Per-leaf staged intervention accumulator stored inside `IntH`.
#[derive(Debug, Clone)]
pub struct InterventionSlot<V: InterventionSpec> {
    pub staged: V::Staged,
}

impl<V: InterventionSpec> Default for InterventionSlot<V> {
    fn default() -> Self {
        Self {
            staged: V::Staged::default(),
        }
    }
}

/// Leaf-scoped input acquisition against minimal `Rt` capabilities.
pub trait AcquireInput<Rt>: InputSpec {
    type Error: From<V2CompilerError>;
    fn acquire(
        rt: &mut Rt,
        slot: &mut InputSlot<Self>,
        req: &Self::Query,
    ) -> Result<Self::Data, Self::Error>;
}

/// Leaf-scoped signal computation against minimal `Rt` capabilities.
pub trait ReadSignal<Rt>: SignalSpec {
    type Error: From<V2CompilerError>;
    fn compute(
        rt: &mut Rt,
        slot: &mut SignalSlot<Self>,
        sig: &Self,
    ) -> Result<Self::Obs, Self::Error>;
}

/// Leaf-scoped intervention staging against minimal `Rt` capabilities.
pub trait MountIntervention<Rt>: InterventionSpec {
    type Error: From<V2CompilerError>;
    fn stage_mount(
        rt: &mut Rt,
        slot: &mut InterventionSlot<Self>,
        intv: Self,
    ) -> Result<Self::Receipt, Self::Error>;
}

/// Peano-indexed (`Here` / `There<Idx>`) input capability bound via stock [`Selector`].
pub trait HasInput<I: InputSpec, Idx>: RailBus {
    fn load_input(&mut self, req: &I::Query) -> Result<I::Data, Self::Error>;
}

/// Peano-indexed (`Here` / `There<Idx>`) signal capability bound via stock [`Selector`].
pub trait HasSignal<S: SignalSpec, Idx>: RailBus {
    fn read_signal(&mut self, sig: &S) -> Result<S::Obs, Self::Error>;
}

/// Peano-indexed (`Here` / `There<Idx>`) intervention capability bound via stock [`Selector`].
pub trait HasIntervention<V: InterventionSpec, Idx>: RailBus {
    fn mount(&mut self, intv: V) -> Result<V::Receipt, Self::Error>;
}

impl<Rt: RailRuntime, InH, SigH, IntH> RailBus for RailBase<Rt, InH, SigH, IntH> {
    type Error = Rt::Error;
}

impl<Rt, InH, SigH, IntH, I, Idx> HasInput<I, Idx> for RailBase<Rt, InH, SigH, IntH>
where
    Rt: RailRuntime,
    I: AcquireInput<Rt, Error = Rt::Error>,
    InH: Selector<InputSlot<I>, Idx>,
{
    #[inline]
    fn load_input(&mut self, req: &I::Query) -> Result<I::Data, Self::Error> {
        let slot = <InH as Selector<InputSlot<I>, Idx>>::get_mut(&mut self.inputs);
        I::acquire(&mut self.rt, slot, req)
    }
}

impl<Rt, InH, SigH, IntH, S, Idx> HasSignal<S, Idx> for RailBase<Rt, InH, SigH, IntH>
where
    Rt: RailRuntime,
    S: ReadSignal<Rt, Error = Rt::Error>,
    SigH: Selector<SignalSlot<S>, Idx>,
{
    #[inline]
    fn read_signal(&mut self, sig: &S) -> Result<S::Obs, Self::Error> {
        let slot = <SigH as Selector<SignalSlot<S>, Idx>>::get_mut(&mut self.signals);
        S::compute(&mut self.rt, slot, sig)
    }
}

impl<Rt, InH, SigH, IntH, V, Idx> HasIntervention<V, Idx> for RailBase<Rt, InH, SigH, IntH>
where
    Rt: RailRuntime,
    V: MountIntervention<Rt, Error = Rt::Error>,
    IntH: Selector<InterventionSlot<V>, Idx>,
{
    #[inline]
    fn mount(&mut self, intv: V) -> Result<V::Receipt, Self::Error> {
        let slot = <IntH as Selector<InterventionSlot<V>, Idx>>::get_mut(&mut self.interventions);
        V::stage_mount(&mut self.rt, slot, intv)
    }
}

/// Saved incoming predecessor state at the entry to a mixed `Parallel(lhs, rhs)` subtree
/// containing at least one internal `Seq` barrier.
#[derive(Debug, Clone)]
pub struct PredecessorBranchSnapshot {
    base_epoch: u64,
    base_mounted_groups: BTreeSet<usize>,
    base_layer_a_dense_deltas: Vec<ProjectedDenseEditSpec>,
    base_manifest: Option<WireCartridgeManifestJson>,
    outer_pending_layer_a: Vec<ProjectedDenseEditSpec>,
    outer_pending_recurrent: Vec<(LayerIndex, CartridgeBank, WireDeltaNetHeadGateBiasJson)>,
    outer_pending_swiglu: Vec<(MountPolicy, LayerIndex, WireSlotEntryJson)>,
    log_marks: (usize, usize, usize),
}

/// Active upstream interventions replayed in `stage_forward` & `micro_probe` across `Seq(a, b)`
/// barriers (`Edge 2`: automatic `DarkLens.put_put` preventing `L1B + L2` double-steering).
#[derive(Debug, Clone, Default)]
pub struct PredecessorOverlayState {
    /// Monotone causal barrier counter incremented on every `Seq(a, b)` commit.
    pub epoch: u64,
    /// Monotone high-water epoch counter so sibling `Parallel(Seq(..), Seq(..))` branches
    /// never alias `(epoch, stem_id, layer, hook)` keys in `MicroStemCache`.
    epoch_high_water: u64,
    pub mounted_groups: BTreeSet<usize>,
    /// Upstream `Layer A` projected dense deltas replayed in-place before downstream hooks.
    pub layer_a_dense_deltas: Vec<ProjectedDenseEditSpec>,
    /// Upstream `RecurrentSpanGate` (`recurrent_span_gates`) and `2`-slot `SwiGLU` entries
    /// staged but not yet committed across a `Seq(>>)` barrier.
    pending_layer_a: Vec<ProjectedDenseEditSpec>,
    pending_recurrent: Vec<(LayerIndex, CartridgeBank, WireDeltaNetHeadGateBiasJson)>,
    pending_swiglu: Vec<(MountPolicy, LayerIndex, WireSlotEntryJson)>,
    /// Monotone slot upper-bound reservations `(mount, layer, slot_hi)` across all branches so
    /// sibling `Parallel(Seq(..), ..)` branches allocate disjoint widened MLP slot ranges even
    /// while replaying only the shared incoming predecessor manifest.
    allocated_swiglu_hi: Vec<(MountPolicy, LayerIndex, usize)>,
    /// Append-only staging log used to slice exact per-branch overlay deltas across mixed
    /// `Parallel(lhs, rhs)` subtrees containing internal `Seq` barriers.
    logged_layer_a: Vec<ProjectedDenseEditSpec>,
    logged_recurrent: Vec<(LayerIndex, CartridgeBank, WireDeltaNetHeadGateBiasJson)>,
    logged_swiglu: Vec<(MountPolicy, LayerIndex, WireSlotEntryJson)>,
    /// Committed overlay manifest replayed by `stage_forward` and `micro_probe`.
    pub manifest: Option<WireCartridgeManifestJson>,
}

impl PredecessorOverlayState {
    pub fn record_pending_dense(&mut self, spec: ProjectedDenseEditSpec) {
        self.logged_layer_a.push(spec.clone());
        self.pending_layer_a.push(spec);
    }

    pub fn record_pending_recurrent(
        &mut self,
        layer: LayerIndex,
        bank: CartridgeBank,
        bias: WireDeltaNetHeadGateBiasJson,
    ) {
        self.logged_recurrent.push((layer, bank, bias.clone()));
        self.pending_recurrent.push((layer, bank, bias));
    }

    pub fn record_pending_swiglu(
        &mut self,
        mount: MountPolicy,
        layer: LayerIndex,
        entry: WireSlotEntryJson,
    ) {
        self.allocated_swiglu_hi.push((mount, layer, entry.slot_hi));
        self.logged_swiglu.push((mount, layer, entry.clone()));
        self.pending_swiglu.push((mount, layer, entry));
    }

    #[must_use]
    pub fn next_free_slot_lo(
        &self,
        mount: MountPolicy,
        layer: LayerIndex,
        base_intermediate_size: usize,
    ) -> usize {
        let mut max_hi = base_intermediate_size;
        if let Some(m) = &self.manifest {
            if let Some(entries) = m.permanent_static.get(&layer) {
                for e in entries {
                    max_hi = max_hi.max(e.slot_hi);
                }
            }
            for (bk, layers) in &m.banks {
                if mount.co_mounted_with(MountPolicy::DynamicBank(bk.bank())) {
                    if let Some(entries) = layers.get(&layer) {
                        for e in entries {
                            max_hi = max_hi.max(e.slot_hi);
                        }
                    }
                }
            }
        }
        for (p_mount, p_layer, e) in &self.pending_swiglu {
            if *p_layer == layer && mount.co_mounted_with(*p_mount) {
                max_hi = max_hi.max(e.slot_hi);
            }
        }
        for &(a_mount, a_layer, slot_hi) in &self.allocated_swiglu_hi {
            if a_layer == layer && mount.co_mounted_with(a_mount) {
                max_hi = max_hi.max(slot_hi);
            }
        }
        max_hi
    }

    #[must_use]
    pub fn has_pending_writes(&self) -> bool {
        !self.pending_layer_a.is_empty()
            || !self.pending_recurrent.is_empty()
            || !self.pending_swiglu.is_empty()
    }

    /// Snapshot the incoming committed predecessor state before evaluating the LHS of a mixed
    /// `Parallel(lhs, rhs)` subtree, setting aside any outer uncommitted writes so internal
    /// `Seq` barriers inside `lhs` or `rhs` never commit them prematurely.
    pub fn begin_parallel_branch(&mut self) -> PredecessorBranchSnapshot {
        self.epoch_high_water = self.epoch_high_water.max(self.epoch);
        PredecessorBranchSnapshot {
            base_epoch: self.epoch,
            base_mounted_groups: self.mounted_groups.clone(),
            base_layer_a_dense_deltas: self.layer_a_dense_deltas.clone(),
            base_manifest: self.manifest.clone(),
            outer_pending_layer_a: std::mem::take(&mut self.pending_layer_a),
            outer_pending_recurrent: std::mem::take(&mut self.pending_recurrent),
            outer_pending_swiglu: std::mem::take(&mut self.pending_swiglu),
            log_marks: (
                self.logged_layer_a.len(),
                self.logged_recurrent.len(),
                self.logged_swiglu.len(),
            ),
        }
    }

    /// Restore the shared incoming predecessor state before evaluating the RHS sibling of a mixed
    /// `Parallel(lhs, rhs)` subtree while keeping epoch and slot-allocation watermarks monotonic.
    pub fn rewind_parallel_sibling(&mut self, snap: &PredecessorBranchSnapshot) {
        self.epoch_high_water = self.epoch_high_water.max(self.epoch);
        self.epoch = snap.base_epoch;
        self.mounted_groups = snap.base_mounted_groups.clone();
        self.layer_a_dense_deltas = snap.base_layer_a_dense_deltas.clone();
        self.manifest = snap.base_manifest.clone();
        self.pending_layer_a.clear();
        self.pending_recurrent.clear();
        self.pending_swiglu.clear();
    }

    /// Merge both branches' staged deltas back onto the incoming committed predecessor state so
    /// downstream `Seq(Parallel(lhs, rhs), downstream)` commits the union of both branches while
    /// any outer enclosing `Parallel` still sees `base_*` untouched.
    pub fn finish_parallel_branches(
        &mut self,
        snap: PredecessorBranchSnapshot,
    ) -> Result<(), V2CompilerError> {
        self.epoch_high_water = self.epoch_high_water.max(self.epoch);
        let (m_dense, m_rec, m_swiglu) = snap.log_marks;
        let branch_dense = self.logged_layer_a[m_dense..].to_vec();
        let branch_recurrent = self.logged_recurrent[m_rec..].to_vec();
        let branch_swiglu = self.logged_swiglu[m_swiglu..].to_vec();

        let mut seen_dense: BTreeSet<&str> = snap
            .base_layer_a_dense_deltas
            .iter()
            .chain(&snap.outer_pending_layer_a)
            .map(|d| d.tensor_name.as_str())
            .collect();
        for d in &branch_dense {
            if !seen_dense.insert(d.tensor_name.as_str()) {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "duplicate Layer-A PermanentDenseDelta target {:?} across Parallel branches",
                    d.tensor_name
                )));
            }
        }

        let mut seen_rec: BTreeMap<(CartridgeBank, LayerIndex), &WireDeltaNetHeadGateBiasJson> =
            BTreeMap::new();
        if let Some(m) = &snap.base_manifest {
            for (bk, gates) in &m.recurrent_span_gates {
                for (&ly, bias) in &gates.layers {
                    seen_rec.insert((bk.bank(), ly), bias);
                }
            }
        }
        for (ly, bank, bias) in snap.outer_pending_recurrent.iter().chain(&branch_recurrent) {
            if let Some(prev) = seen_rec.insert((*bank, *ly), bias) {
                if *prev != *bias {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "conflicting RecurrentSpanGate at bank {} layer {ly} across Parallel branches",
                        bank.wire_key()
                    )));
                }
            }
        }

        self.epoch = snap.base_epoch;
        self.mounted_groups = snap.base_mounted_groups;
        self.layer_a_dense_deltas = snap.base_layer_a_dense_deltas;
        self.manifest = snap.base_manifest;

        self.pending_layer_a = snap.outer_pending_layer_a;
        self.pending_layer_a.extend(branch_dense);
        self.pending_recurrent = snap.outer_pending_recurrent;
        self.pending_recurrent.extend(branch_recurrent);
        self.pending_swiglu = snap.outer_pending_swiglu;
        self.pending_swiglu.extend(branch_swiglu);
        Ok(())
    }

    /// Commit all staged interventions from the LHS of `Seq(a, b)` into the active predecessor
    /// overlay (`epoch = epoch_high_water + 1`), so `b` observes post-`a` `h_pre` (`DarkLens.put_put`).
    pub fn commit_barrier(
        &mut self,
        model_id: &str,
        base_intermediate_size: usize,
        widened_slot_capacity: usize,
    ) -> Result<u64, V2CompilerError> {
        if !self.has_pending_writes() {
            return Ok(self.epoch);
        }
        for dense in self.pending_layer_a.drain(..) {
            if self
                .layer_a_dense_deltas
                .iter()
                .any(|existing| existing.tensor_name == dense.tensor_name)
            {
                return Err(V2CompilerError::WireIntegrity(format!(
                    "duplicate Layer-A PermanentDenseDelta target {:?} across Seq barrier",
                    dense.tensor_name
                )));
            }
            self.layer_a_dense_deltas.push(dense);
        }

        if !self.pending_recurrent.is_empty() || !self.pending_swiglu.is_empty() {
            let manifest = self.manifest.get_or_insert_with(|| WireCartridgeManifestJson {
                model_id: (!model_id.is_empty()).then(|| model_id.to_string()),
                base_intermediate_size,
                widened_slots: widened_slot_capacity,
                ..Default::default()
            });
            for (layer, bank, bias) in self.pending_recurrent.drain(..) {
                let bank_entry = manifest
                    .recurrent_span_gates
                    .entry(WireBankKey(bank))
                    .or_default();
                if let Some(prev) = bank_entry.layers.insert(layer, bias.clone()) {
                    if prev != bias {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "conflicting RecurrentSpanGate at bank {} layer {layer} across Seq barrier",
                            bank.wire_key()
                        )));
                    }
                }
            }
            for (mount, layer, entry) in self.pending_swiglu.drain(..) {
                let rel_hi = entry.slot_hi.saturating_sub(manifest.base_intermediate_size);
                if rel_hi > manifest.widened_slots {
                    manifest.widened_slots = rel_hi;
                }
                let layers = match mount {
                    MountPolicy::PermanentStatic => &mut manifest.permanent_static,
                    MountPolicy::DynamicBank(b) => manifest.banks.entry(WireBankKey(b)).or_default(),
                };
                layers.entry(layer).or_default().push(entry);
            }
        }
        self.epoch_high_water = self.epoch_high_water.max(self.epoch) + 1;
        self.epoch = self.epoch_high_water;
        Ok(self.epoch)
    }
}

/// Minimal runtime surface required by [`RailBase`] leaves and `Seq` / `Parallel` combinators.
pub trait RailRuntime {
    type Error: From<V2CompilerError>;

    fn geometry(&self) -> &ModelGeometryTables;
    fn predecessor(&self) -> &PredecessorOverlayState;
    fn predecessor_mut(&mut self) -> &mut PredecessorOverlayState;

    /// Execute a batched `< 0.4s` inline `micro_probe` forward under the current
    /// [`PredecessorOverlayState`] (`mount_manifest` + `layer_a_dense_deltas`).
    fn execute_micro_probe(
        &mut self,
        spec: &MicroProbeSpecWire,
    ) -> Result<MicroProbeBatchResult, Self::Error> {
        let _ = spec;
        Err(V2CompilerError::WireIntegrity(
            "this RailRuntime has no live micro_probe backend attached".into(),
        )
        .into())
    }
}

/// Lightweight topology-only runtime for `0`-rollout organs (such as [`compile_deltanet_mmu`])
/// and fast offline unit tests.
pub struct GeometryRailRt<'a> {
    pub geom: &'a ModelGeometryTables,
    pub active_predecessor: PredecessorOverlayState,
    #[allow(clippy::type_complexity)]
    pub micro_probe_fn: Option<
        Box<dyn FnMut(&MicroProbeSpecWire) -> Result<MicroProbeBatchResult, V2CompilerError> + 'a>,
    >,
}

impl<'a> GeometryRailRt<'a> {
    #[must_use]
    pub fn new(geom: &'a ModelGeometryTables) -> Self {
        Self {
            geom,
            active_predecessor: PredecessorOverlayState::default(),
            micro_probe_fn: None,
        }
    }

    #[must_use]
    pub fn with_micro_probe(
        mut self,
        runner: impl FnMut(&MicroProbeSpecWire) -> Result<MicroProbeBatchResult, V2CompilerError> + 'a,
    ) -> Self {
        self.micro_probe_fn = Some(Box::new(runner));
        self
    }
}

impl RailRuntime for GeometryRailRt<'_> {
    type Error = V2CompilerError;

    #[inline]
    fn geometry(&self) -> &ModelGeometryTables {
        self.geom
    }

    #[inline]
    fn predecessor(&self) -> &PredecessorOverlayState {
        &self.active_predecessor
    }

    #[inline]
    fn predecessor_mut(&mut self) -> &mut PredecessorOverlayState {
        &mut self.active_predecessor
    }

    fn execute_micro_probe(
        &mut self,
        spec: &MicroProbeSpecWire,
    ) -> Result<MicroProbeBatchResult, Self::Error> {
        match &mut self.micro_probe_fn {
            Some(runner) => runner(spec),
            None => Err(V2CompilerError::WireIntegrity(
                "GeometryRailRt has no micro_probe callback configured".into(),
            )),
        }
    }
}

/// Full staged runtime wrapping existing [`StageTraversal`] (`517` LOC placement & detached
/// archive custody) and [`StageDriver`].
pub struct StageRailRt<'a, D: StageDriver> {
    pub traversal: &'a StageTraversal<'a>,
    pub driver: &'a mut D,
    pub geom: &'a ModelGeometryTables,
    pub active_predecessor: PredecessorOverlayState,
    #[allow(clippy::type_complexity)]
    pub micro_probe_fn:
        Option<Box<dyn FnMut(&MicroProbeSpecWire) -> Result<MicroProbeBatchResult, D::Error> + 'a>>,
}

impl<'a, D: StageDriver> StageRailRt<'a, D> {
    pub fn new(
        traversal: &'a StageTraversal<'a>,
        driver: &'a mut D,
        geom: &'a ModelGeometryTables,
    ) -> Self {
        Self {
            traversal,
            driver,
            geom,
            active_predecessor: PredecessorOverlayState::default(),
            micro_probe_fn: None,
        }
    }

    pub fn with_micro_probe(
        mut self,
        runner: impl FnMut(&MicroProbeSpecWire) -> Result<MicroProbeBatchResult, D::Error> + 'a,
    ) -> Self {
        self.micro_probe_fn = Some(Box::new(runner));
        self
    }
}

impl<D: StageDriver> RailRuntime for StageRailRt<'_, D> {
    type Error = D::Error;

    #[inline]
    fn geometry(&self) -> &ModelGeometryTables {
        self.geom
    }

    #[inline]
    fn predecessor(&self) -> &PredecessorOverlayState {
        &self.active_predecessor
    }

    #[inline]
    fn predecessor_mut(&mut self) -> &mut PredecessorOverlayState {
        &mut self.active_predecessor
    }

    fn execute_micro_probe(
        &mut self,
        spec: &MicroProbeSpecWire,
    ) -> Result<MicroProbeBatchResult, Self::Error> {
        match &mut self.micro_probe_fn {
            Some(runner) => runner(spec),
            None => Err(V2CompilerError::WireIntegrity(
                "StageRailRt has no micro_probe callback configured".into(),
            )
            .into()),
        }
    }
}

#[cfg(test)]
mod tests;
