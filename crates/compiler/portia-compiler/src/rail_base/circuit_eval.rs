//! `Circuit` (`recursion::MappableFrame`) `Parallel(&)` vs. `Seq(>>)` Lowering over [`RailBase`]
//! (`Edge 1` Haxl `< 0.4s` `micro_probe` batching + $\mathfrak{so}(d)$ coalescing $\bowtie$
//! `Edge 2` automatic `DarkLens.put_put` predecessor barrier commits).

use super::inputs::{
    LayerAProjectedDeltaWire, MicroProbeHook, MicroProbeSpecWire, MicroProbeStemWire,
    MicroStemInput, MicroStemLookup, ModelTopology,
};
use super::interventions::{
    compile_deltanet_mmu, DeltaNetMmuOrganSpec, PermanentDenseDelta, RecurrentSpanGate,
    SwiGlu2SlotPedal,
};
use super::{
    HasInput, HasIntervention, InputSlot, PredecessorBranchSnapshot, RailBase, RailBus,
    RailRuntime,
};
use crate::error::V2CompilerError;
use crate::ir::TriggerHandle;
use crate::numerics::sod::{
    quantize_and_polish_bf16_nullspace, ChordalAngleRad, SubmergedFiberFrame,
};
use crate::numerics::{l2_norm, normalize_unit_vec, StateMatrix};
use crate::wire::{CompiledSlotBf16, WireSlotEntryJson};
use frunk_core::hlist::Selector;
use half::bf16;
use portia_core::hylo::{Collapsible, CollapsibleExt, Expandable, MappableFrame, PartiallyApplied};
use portia_core::{LayerIndex, MountPolicy};
use std::collections::{BTreeMap, BTreeSet};

const MAX_SOD_PILEUP_RAD: f64 = 1.40;
const SOD_EXACT_CANCELLATION_TOL: f64 = 1e-12;

/// Equivalence key for co-triggered, co-mounted, same-layer `2`-slot $\mathfrak{so}(d)$ coalescing
/// within one `Parallel(&)` stage frontier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CoalescedSodKey {
    pub trigger: TriggerHandle,
    pub mount: MountPolicy,
    pub layer: LayerIndex,
}

/// Concrete organ action at a leaf of [`CircuitNodePlan`].
#[derive(Debug, Clone)]
pub enum LeafEvalAction {
    /// Stage a `Layer A` low-rank dense delta (`0` runtime hooks).
    LayerADense(PermanentDenseDelta),
    /// Synthesize and stage a `Gated-DeltaNet` `RecurrentSpanGate` (`Quot.lift h_mmu`).
    DeltaNetMmu(DeltaNetMmuOrganSpec),
    /// Measure positive/off stems via batched `MicroStemInput` (`Edge 1`) and coalesce compatible
    /// `2`-slot $\mathfrak{so}(d)$ generators in $T_{\mathbf{h}} S^{d-1}$.
    Sod2Slot {
        key: CoalescedSodKey,
        positive_stems: Vec<MicroProbeStemWire>,
        off_stems: Vec<MicroProbeStemWire>,
        /// Target tangent direction in $\mathbb{R}^d$ (scaled by signed chordal angle $\theta$, or unit + `angle_rad`).
        target_dir: Vec<f64>,
        angle_rad: f64,
    },
}

/// Compositional `Parallel(&)` / `Seq(>>)` DAG over [`RailBase`] parameterized via [`MappableFrame`].
#[derive(Debug, Clone)]
pub enum CircuitNodeFrame<Child> {
    Leaf(Box<LeafEvalAction>),
    Parallel(Child, Child),
    Seq(Child, Child),
}

impl MappableFrame for CircuitNodeFrame<PartiallyApplied> {
    type Frame<X> = CircuitNodeFrame<X>;

    fn map_frame<A, B>(input: Self::Frame<A>, mut f: impl FnMut(A) -> B) -> Self::Frame<B> {
        match input {
            CircuitNodeFrame::Leaf(action) => CircuitNodeFrame::Leaf(action),
            CircuitNodeFrame::Parallel(a, b) => CircuitNodeFrame::Parallel(f(a), f(b)),
            CircuitNodeFrame::Seq(a, b) => CircuitNodeFrame::Seq(f(a), f(b)),
        }
    }
}

#[derive(Debug, Clone)]
pub enum CircuitNodePlan {
    Leaf(Box<LeafEvalAction>),
    Parallel(Box<Self>, Box<Self>),
    Seq(Box<Self>, Box<Self>),
}

impl CircuitNodePlan {
    #[must_use]
    pub fn leaf(action: LeafEvalAction) -> Self {
        Self::Leaf(Box::new(action))
    }

    #[must_use]
    pub fn and(self, rhs: Self) -> Self {
        Self::Parallel(Box::new(self), Box::new(rhs))
    }

    #[must_use]
    pub fn then(self, downstream: Self) -> Self {
        Self::Seq(Box::new(self), Box::new(downstream))
    }
}

impl Expandable for CircuitNodePlan {
    type FrameToken = CircuitNodeFrame<PartiallyApplied>;

    fn from_frame(val: CircuitNodeFrame<Self>) -> Self {
        match val {
            CircuitNodeFrame::Leaf(a) => Self::Leaf(a),
            CircuitNodeFrame::Parallel(a, b) => Self::Parallel(Box::new(a), Box::new(b)),
            CircuitNodeFrame::Seq(a, b) => Self::Seq(Box::new(a), Box::new(b)),
        }
    }
}

impl Collapsible for &CircuitNodePlan {
    type FrameToken = CircuitNodeFrame<PartiallyApplied>;

    fn into_frame(self) -> CircuitNodeFrame<Self> {
        match self {
            CircuitNodePlan::Leaf(a) => CircuitNodeFrame::Leaf(a.clone()),
            CircuitNodePlan::Parallel(a, b) => CircuitNodeFrame::Parallel(a.as_ref(), b.as_ref()),
            CircuitNodePlan::Seq(a, b) => CircuitNodeFrame::Seq(a.as_ref(), b.as_ref()),
        }
    }
}

/// Haxl `FreeApplicative` micro-probe batching capability (`Edge 1`).
pub trait ParallelProbeBatcher<IdxStem>: RailBus {
    /// Batch `stems` across `layers` into `< 0.4s` inline VRAM `micro_probe` RPC(s) (`<= 64` stems/call)
    /// under the current predecessor overlay, populating `InputSlot<MicroStemInput>`.
    fn batch_micro_probes(
        &mut self,
        stems: Vec<MicroProbeStemWire>,
        layers: Vec<LayerIndex>,
        hook: MicroProbeHook,
    ) -> Result<usize, Self::Error>;
}

impl<Rt, InH, SigH, IntH, IdxStem> ParallelProbeBatcher<IdxStem>
    for RailBase<Rt, InH, SigH, IntH>
where
    Rt: RailRuntime,
    InH: Selector<InputSlot<MicroStemInput>, IdxStem>,
{
    fn batch_micro_probes(
        &mut self,
        stems: Vec<MicroProbeStemWire>,
        layers: Vec<LayerIndex>,
        hook: MicroProbeHook,
    ) -> Result<usize, Self::Error> {
        if stems.is_empty() || layers.is_empty() {
            return Ok(0);
        }
        let epoch = self.rt.predecessor().epoch;
        let slot = <InH as Selector<InputSlot<MicroStemInput>, IdxStem>>::get_mut(&mut self.inputs);

        // Deduplicate stems by `stem_id` and filter out stems already cached for `(epoch, layer, hook)`.
        let mut unique_layers: Vec<usize> = layers.iter().map(|l| l.get()).collect();
        unique_layers.sort_unstable();
        unique_layers.dedup();

        let mut dedup_stems: BTreeMap<String, MicroProbeStemWire> = BTreeMap::new();
        for stem in stems {
            let needs_any = unique_layers.iter().any(|&l| {
                !slot
                    .state
                    .by_epoch
                    .contains_key(&(epoch, stem.stem_id.clone(), LayerIndex::new(l), hook))
            });
            if needs_any {
                if let Some(prev) = dedup_stems.get(&stem.stem_id) {
                    if prev != &stem {
                        return Err(V2CompilerError::WireIntegrity(format!(
                            "conflicting MicroProbeStemWire token spans for stem_id {:?}",
                            stem.stem_id
                        ))
                        .into());
                    }
                } else {
                    dedup_stems.insert(stem.stem_id.clone(), stem);
                }
            }
        }
        if dedup_stems.is_empty() {
            return Ok(0);
        }

        let ordered_stems: Vec<MicroProbeStemWire> = dedup_stems.into_values().collect();
        let mut rpc_calls = 0usize;
        for chunk in ordered_stems.chunks(64) {
            let pred = self.rt.predecessor();
            let spec = MicroProbeSpecWire {
                stems: chunk.to_vec(),
                layers: unique_layers.clone(),
                hook,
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
            let batch = self.rt.execute_micro_probe(&spec)?;
            slot.state.batches_dispatched += 1;
            rpc_calls += 1;
            for ((sid, ly, hk), obs) in batch.observations {
                slot.state.by_epoch.insert((epoch, sid, ly, hk), obs);
            }
        }
        Ok(rpc_calls)
    }
}

/// Causal `Seq(a, b)` barrier committer (`Edge 2`: automatic `DarkLens.put_put`) and mixed
/// `Parallel(lhs, rhs)` branch-isolation controller.
pub trait SeqBarrierCommitter: RailBus {
    fn current_predecessor_epoch(&self) -> u64;
    fn commit_predecessor_barrier(&mut self) -> Result<u64, Self::Error>;
    fn next_free_slot_lo(&self, mount: MountPolicy, layer: LayerIndex) -> usize;
    fn begin_parallel_branch(&mut self) -> PredecessorBranchSnapshot;
    fn rewind_parallel_sibling(&mut self, snap: &PredecessorBranchSnapshot);
    fn finish_parallel_branches(
        &mut self,
        snap: PredecessorBranchSnapshot,
    ) -> Result<(), Self::Error>;
}

impl<Rt: RailRuntime, InH, SigH, IntH> SeqBarrierCommitter for RailBase<Rt, InH, SigH, IntH> {
    fn current_predecessor_epoch(&self) -> u64 {
        self.rt.predecessor().epoch
    }

    fn commit_predecessor_barrier(&mut self) -> Result<u64, Self::Error> {
        let model_id = self.rt.geometry().model_id.clone();
        let base_m = self.rt.geometry().base_intermediate_size;
        let cap = self.rt.geometry().widened_slot_capacity;
        self.rt
            .predecessor_mut()
            .commit_barrier(&model_id, base_m, cap)
            .map_err(Into::into)
    }

    fn next_free_slot_lo(&self, mount: MountPolicy, layer: LayerIndex) -> usize {
        let base_m = self.rt.geometry().base_intermediate_size;
        self.rt
            .predecessor()
            .next_free_slot_lo(mount, layer, base_m)
    }

    fn begin_parallel_branch(&mut self) -> PredecessorBranchSnapshot {
        self.rt.predecessor_mut().begin_parallel_branch()
    }

    fn rewind_parallel_sibling(&mut self, snap: &PredecessorBranchSnapshot) {
        self.rt.predecessor_mut().rewind_parallel_sibling(snap);
    }

    fn finish_parallel_branches(
        &mut self,
        snap: PredecessorBranchSnapshot,
    ) -> Result<(), Self::Error> {
        self.rt
            .predecessor_mut()
            .finish_parallel_branches(snap)
            .map_err(Into::into)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvaluatedCircuitStageReceipt {
    pub micro_probe_rpcs: usize,
    pub seq_barriers_committed: usize,
    pub dense_deltas_mounted: usize,
    pub recurrent_gates_mounted: usize,
    pub coalesced_sod_pedals_mounted: usize,
    pub cancelled_sod_groups: usize,
}

struct PendingSodGroup {
    positive_stems: Vec<MicroProbeStemWire>,
    off_stems: Vec<MicroProbeStemWire>,
    summed_generator: Vec<f64>,
}

/// Evaluate a [`CircuitNodePlan`] over [`RailBase`]:
/// - Flattens maximal `Parallel(&)` frontiers via `MappableFrame` (`CollapsibleExt::collapse_frames`)
///   so sibling `MicroStemInput` queries batch into **one** `< 0.4s` `micro_probe` RPC (`Edge 1`)
///   and sibling `2`-slot $\mathfrak{so}(d)$ generators coalesce in $T_{\mathbf{h}} S^{d-1}$.
/// - Enforces `Seq(a, b)` barriers (`Edge 2`), committing `a`'s `PermanentDenseDelta`,
///   `RecurrentSpanGate`, and `SwiGlu2SlotPedal` writes into `active_predecessor` before `b`
///   probes `h_pre` (`automatic DarkLens.put_put`).
pub fn eval_circuit_plan_on_rail<B, IdxTopo, IdxStem, IdxDense, IdxGate, IdxPedal>(
    plan: &CircuitNodePlan,
    bus: &mut B,
) -> Result<EvaluatedCircuitStageReceipt, B::Error>
where
    B: ParallelProbeBatcher<IdxStem>
        + SeqBarrierCommitter
        + HasInput<ModelTopology, IdxTopo>
        + HasInput<MicroStemInput, IdxStem>
        + HasIntervention<PermanentDenseDelta, IdxDense>
        + HasIntervention<RecurrentSpanGate, IdxGate>
        + HasIntervention<SwiGlu2SlotPedal, IdxPedal>,
{
    let mut receipt = EvaluatedCircuitStageReceipt::default();
    eval_node(plan, bus, &mut receipt)?;
    Ok(receipt)
}

fn collect_parallel_leaves(plan: &CircuitNodePlan) -> Option<Vec<LeafEvalAction>> {
    // Returns `Some(leaves)` iff this subtree contains NO `Seq` barrier (pure `Parallel` frontier).
    plan.collapse_frames(|frame: CircuitNodeFrame<Option<Vec<LeafEvalAction>>>| match frame {
        CircuitNodeFrame::Leaf(action) => Some(vec![*action]),
        CircuitNodeFrame::Parallel(lhs, rhs) => {
            let mut l = lhs?;
            l.extend(rhs?);
            Some(l)
        }
        CircuitNodeFrame::Seq(_, _) => None,
    })
}

fn eval_node<B, IdxTopo, IdxStem, IdxDense, IdxGate, IdxPedal>(
    node: &CircuitNodePlan,
    bus: &mut B,
    receipt: &mut EvaluatedCircuitStageReceipt,
) -> Result<(), B::Error>
where
    B: ParallelProbeBatcher<IdxStem>
        + SeqBarrierCommitter
        + HasInput<ModelTopology, IdxTopo>
        + HasInput<MicroStemInput, IdxStem>
        + HasIntervention<PermanentDenseDelta, IdxDense>
        + HasIntervention<RecurrentSpanGate, IdxGate>
        + HasIntervention<SwiGlu2SlotPedal, IdxPedal>,
{
    if let Some(frontier) = collect_parallel_leaves(node) {
        return eval_parallel_frontier(frontier, bus, receipt);
    }
    match node {
        CircuitNodePlan::Seq(lhs, rhs) => {
            eval_node(lhs, bus, receipt)?;
            let prev_epoch = bus.current_predecessor_epoch();
            let new_epoch = bus.commit_predecessor_barrier()?;
            if new_epoch != prev_epoch {
                receipt.seq_barriers_committed += 1;
            }
            eval_node(rhs, bus, receipt)
        }
        CircuitNodePlan::Parallel(lhs, rhs) => {
            // Mixed parallel tree containing an internal `Seq`: isolate incoming predecessor
            // state across `lhs` and `rhs`, then merge both branches' post-branch overlays.
            let snap = bus.begin_parallel_branch();
            eval_node(lhs, bus, receipt)?;
            bus.rewind_parallel_sibling(&snap);
            eval_node(rhs, bus, receipt)?;
            bus.finish_parallel_branches(snap)
        }
        CircuitNodePlan::Leaf(action) => eval_parallel_frontier(vec![(**action).clone()], bus, receipt),
    }
}

fn eval_parallel_frontier<B, IdxTopo, IdxStem, IdxDense, IdxGate, IdxPedal>(
    leaves: Vec<LeafEvalAction>,
    bus: &mut B,
    receipt: &mut EvaluatedCircuitStageReceipt,
) -> Result<(), B::Error>
where
    B: ParallelProbeBatcher<IdxStem>
        + SeqBarrierCommitter
        + HasInput<ModelTopology, IdxTopo>
        + HasInput<MicroStemInput, IdxStem>
        + HasIntervention<PermanentDenseDelta, IdxDense>
        + HasIntervention<RecurrentSpanGate, IdxGate>
        + HasIntervention<SwiGlu2SlotPedal, IdxPedal>,
{
    let mut batch_stems = Vec::new();
    let mut batch_layers = BTreeSet::new();
    let mut coalesced: BTreeMap<CoalescedSodKey, PendingSodGroup> = BTreeMap::new();

    for leaf in leaves {
        match leaf {
            LeafEvalAction::LayerADense(dense) => {
                bus.mount(dense)?;
                receipt.dense_deltas_mounted += 1;
            }
            LeafEvalAction::DeltaNetMmu(mmu) => {
                compile_deltanet_mmu(bus, &mmu)?;
                receipt.recurrent_gates_mounted += 1;
            }
            LeafEvalAction::Sod2Slot {
                key,
                positive_stems,
                off_stems,
                target_dir,
                angle_rad,
            } => {
                if !angle_rad.is_finite() || target_dir.is_empty() || target_dir.iter().any(|v| !v.is_finite()) {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "LeafEvalAction::Sod2Slot",
                        reason: "expected finite target_dir and angle_rad".into(),
                    }
                    .into());
                }
                let unit = normalize_unit_vec(&target_dir).ok_or_else(|| {
                    V2CompilerError::DegenerateProjectedTarget {
                        rule: format!("Sod2Slot@L{}", key.layer),
                        norm: 0.0,
                    }
                })?;
                batch_layers.insert(key.layer);
                batch_stems.extend(positive_stems.iter().cloned());
                batch_stems.extend(off_stems.iter().cloned());

                let group = coalesced.entry(key).or_insert_with(|| PendingSodGroup {
                    positive_stems: Vec::new(),
                    off_stems: Vec::new(),
                    summed_generator: vec![0.0_f64; unit.len()],
                });
                if group.summed_generator.len() != unit.len() {
                    return Err(V2CompilerError::DimensionMismatch {
                        context: "CoalescedSodKey::target_dir",
                        expected: group.summed_generator.len(),
                        actual: unit.len(),
                    }
                    .into());
                }
                for s in positive_stems {
                    if !group.positive_stems.iter().any(|e| e.stem_id == s.stem_id) {
                        group.positive_stems.push(s);
                    }
                }
                for s in off_stems {
                    if !group.off_stems.iter().any(|e| e.stem_id == s.stem_id) {
                        group.off_stems.push(s);
                    }
                }
                for (acc, &u) in group.summed_generator.iter_mut().zip(&unit) {
                    *acc += angle_rad * u;
                }
            }
        }
    }

    // Edge 1: Single Haxl `< 0.4s` `micro_probe` RPC for the entire parallel frontier!
    if !batch_stems.is_empty() {
        receipt.micro_probe_rpcs += bus.batch_micro_probes(
            batch_stems,
            batch_layers.into_iter().collect(),
            MicroProbeHook::PreMlpNormalized,
        )?;
    }

    let topo = <B as HasInput<ModelTopology, IdxTopo>>::load_input(bus, &())?;
    for (key, group) in coalesced {
        let theta = l2_norm(&group.summed_generator);
        if theta <= SOD_EXACT_CANCELLATION_TOL {
            receipt.cancelled_sod_groups += 1;
            continue;
        }
        if theta > MAX_SOD_PILEUP_RAD {
            return Err(V2CompilerError::InvalidConfig {
                context: "CoalescedSodKey(so(d) pileup)",
                reason: format!(
                    "coalesced rotation angle {theta:.4} rad exceeds ceiling {MAX_SOD_PILEUP_RAD:.2} rad at L{}",
                    key.layer
                ),
            }
            .into());
        }
        let d = group.summed_generator.len();
        let mut pos_acts = Vec::with_capacity(group.positive_stems.len());
        let mut pos_res = Vec::with_capacity(group.positive_stems.len());
        for stem in &group.positive_stems {
            let obs = <B as HasInput<MicroStemInput, IdxStem>>::load_input(
                bus,
                &MicroStemLookup {
                    stem: stem.clone(),
                    layer: key.layer,
                    hook: MicroProbeHook::PreMlpNormalized,
                },
            )?;
            pos_res.push(obs.residual.unwrap_or_else(|| obs.activation.clone()));
            pos_acts.push(obs.activation);
        }
        let mut off_acts = Vec::with_capacity(group.off_stems.len());
        for stem in &group.off_stems {
            let obs = <B as HasInput<MicroStemInput, IdxStem>>::load_input(
                bus,
                &MicroStemLookup {
                    stem: stem.clone(),
                    layer: key.layer,
                    hook: MicroProbeHook::PreMlpNormalized,
                },
            )?;
            off_acts.push(obs.activation);
        }

        let entry = synthesize_clamped_sod_2slot(
            &pos_acts,
            &pos_res,
            &off_acts,
            &group.summed_generator,
            theta,
            topo.w_u_top_basis.as_ref(),
            topo.base_intermediate_size,
            bus.next_free_slot_lo(key.mount, key.layer),
        )?;
        bus.mount(SwiGlu2SlotPedal {
            mount: key.mount,
            layer: key.layer,
            hidden_dim: d,
            entry,
        })?;
        receipt.coalesced_sod_pedals_mounted += 1;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn synthesize_clamped_sod_2slot(
    pos_acts: &[Vec<f64>],
    pos_res: &[Vec<f64>],
    off_acts: &[Vec<f64>],
    generator: &[f64],
    theta: f64,
    q_forb: Option<&crate::numerics::subspace::OrthonormalSubspace>,
    base_intermediate_size: usize,
    abs_slot_lo: usize,
) -> Result<WireSlotEntryJson, V2CompilerError> {
    if pos_acts.is_empty() || pos_res.len() != pos_acts.len() {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_clamped_sod_2slot",
            reason: "requires >= 1 positive micro-stem observation".into(),
        });
    }
    let d = generator.len();
    let res_mat = StateMatrix::from_rows("sod_pos_res", pos_res)?;
    let target_dark = match q_forb {
        Some(q) if q.rank() > 0 => q.project_out(generator),
        _ => generator.to_vec(),
    };
    let target_hat = normalize_unit_vec(&target_dark).ok_or_else(|| {
        V2CompilerError::DegenerateProjectedTarget {
            rule: "synthesize_clamped_sod_2slot".into(),
            norm: 0.0,
        }
    })?;
    let frame = SubmergedFiberFrame::construct(
        "synthesize_clamped_sod_2slot",
        &res_mat,
        &target_hat,
        ChordalAngleRad::try_new(theta)?,
        q_forb,
    )?;

    // Contrastive gate direction `mean(pos) - mean(off)` scaled to `g_pos >= +4.2` and `g_off <= -8.0` (`neg_up = 0` on off).
    let mut mu_pos = vec![0.0_f64; d];
    for row in pos_acts {
        for (m, &v) in mu_pos.iter_mut().zip(row) {
            *m += v / (pos_acts.len() as f64);
        }
    }
    let pos_norm = l2_norm(&mu_pos);
    if !pos_norm.is_finite() || pos_norm <= 1e-12 {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_clamped_sod_2slot",
            reason: "zero mean positive activation".into(),
        });
    }
    let p_hat = normalize_unit_vec(&mu_pos).ok_or_else(|| V2CompilerError::InvalidConfig {
        context: "synthesize_clamped_sod_2slot",
        reason: "zero mean positive activation".into(),
    })?;
    let mut gate_dir = p_hat.clone();
    let mut up_dir = mu_pos.clone();
    let mut mu_off_for_polish: Option<Vec<f64>> = None;
    let mut q_off_subspace: Option<crate::numerics::subspace::OrthonormalSubspace> = None;
    if !off_acts.is_empty() {
        let mut mu_off = vec![0.0_f64; d];
        for row in off_acts {
            for (m, &v) in mu_off.iter_mut().zip(row) {
                *m += v / (off_acts.len() as f64);
            }
        }
        // Orthogonalize `w_up` against `mu_off` (`SubconePrism.miss_id`: `w_up · mu_off == 0`)
        // and steer `w_gate` along the unit-sphere bisector `p_hat - o_hat` so every non-collinear
        // or antipodal pair `(mu_pos, mu_off)` achieves symmetric positive/reverse-bias separation.
        let off_norm_sq: f64 = mu_off.iter().map(|v| v * v).sum();
        if let Some(o_hat) = normalize_unit_vec(&mu_off) {
            for (g, &o) in gate_dir.iter_mut().zip(&o_hat) {
                *g -= o;
            }
            let proj: f64 =
                mu_pos.iter().zip(&mu_off).map(|(a, b)| a * b).sum::<f64>() / off_norm_sq;
            let mut projected_up = mu_pos.clone();
            for (u, &o) in projected_up.iter_mut().zip(&mu_off) {
                *u -= proj * o;
            }
            if l2_norm(&projected_up) > 1e-9 * pos_norm {
                up_dir = projected_up;
                let off_mat = StateMatrix::from_rows("sod_mu_off", std::slice::from_ref(&mu_off))?;
                let q_off = crate::numerics::subspace::OrthonormalSubspace::from_row_space_svd(
                    "sod_mu_off",
                    &off_mat,
                    1e-9,
                    1,
                )?;
                if q_off.rank() > 0 {
                    q_off_subspace = Some(q_off);
                    mu_off_for_polish = Some(mu_off);
                }
            }
        }
    }
    let g_hat = normalize_unit_vec(&gate_dir).ok_or_else(|| V2CompilerError::InvalidConfig {
        context: "synthesize_clamped_sod_2slot",
        reason: "degenerate positive/off gate separation".into(),
    })?;
    let min_pos_dot = pos_acts
        .iter()
        .map(|r| r.iter().zip(&g_hat).map(|(a, b)| a * b).sum::<f64>())
        .fold(f64::INFINITY, f64::min);
    if !min_pos_dot.is_finite() || min_pos_dot <= 1e-6 {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_clamped_sod_2slot",
            reason: "positive stems are not separable from off-cursor stems by a single half-space".into(),
        });
    }
    let mut scale_g = 4.5 / min_pos_dot;
    for row in off_acts {
        let d_off: f64 = row.iter().zip(&g_hat).map(|(a, b)| a * b).sum();
        if d_off >= 0.0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "synthesize_clamped_sod_2slot",
                reason: "off-cursor stem violates strict reverse-bias gate cone".into(),
            });
        }
        scale_g = scale_g.max(-8.2 / d_off);
    }

    let u_hat = normalize_unit_vec(&up_dir).ok_or_else(|| V2CompilerError::InvalidConfig {
        context: "synthesize_clamped_sod_2slot",
        reason: "zero mean positive activation".into(),
    })?;
    let w_gate_bf16: Vec<bf16> = g_hat.iter().map(|&v| bf16::from_f64(v * scale_g)).collect();
    let mut w_up_bf16: Vec<bf16> =
        quantize_and_polish_bf16_nullspace(&u_hat, q_off_subspace.as_ref(), 8);
    if let (Some(mu_off), Some(q_off)) = (&mu_off_for_polish, q_off_subspace.as_ref()) {
        let off_dot = |cand: &[bf16]| -> f64 {
            cand.iter()
                .zip(mu_off)
                .map(|(w, &m)| w.to_f64() * m)
                .sum::<f64>()
                .abs()
        };
        let mut best_err = off_dot(&w_up_bf16);
        if best_err > 1e-7 {
            // Exploit SwiGLU scale invariance (`mean_act` normalizes `w_down` below) across
            // `[0.75, 1.25]` so low-dimensional BF16 lattices also achieve `< 1e-6` `miss_id` leakage.
            let mut scaled_u = vec![0.0_f64; d];
            for step in 1..=64 {
                let alpha = 0.75 + 0.5 * (f64::from(step) / 64.0);
                for (dst, &u) in scaled_u.iter_mut().zip(&u_hat) {
                    *dst = alpha * u;
                }
                let cand = quantize_and_polish_bf16_nullspace(&scaled_u, Some(q_off), 8);
                let err = off_dot(&cand);
                if err < best_err {
                    best_err = err;
                    w_up_bf16 = cand;
                    if best_err <= 1e-7 {
                        break;
                    }
                }
            }
        }
    }

    let probe_slot = CompiledSlotBf16 {
        slot_offset: 0,
        w_gate: w_gate_bf16.clone(),
        w_up: w_up_bf16.clone(),
        w_down: vec![bf16::ZERO; d],
    };
    let mean_act: f64 = pos_acts
        .iter()
        .map(|r| probe_slot.eval_gate_and_act(r).1)
        .sum::<f64>()
        / (pos_acts.len() as f64);
    if !mean_act.is_finite() || mean_act <= 1e-6 {
        return Err(V2CompilerError::InvalidConfig {
            context: "synthesize_clamped_sod_2slot",
            reason: "non-positive post-BF16 SwiGLU slot activation".into(),
        });
    }

    let down_rad =
        quantize_and_polish_bf16_nullspace(&frame.scaled_radial_down(mean_act), q_forb, 4);
    let down_tan =
        quantize_and_polish_bf16_nullspace(&frame.scaled_tangential_down(mean_act), q_forb, 4);
    let rel_lo = abs_slot_lo - base_intermediate_size;
    let s0 = CompiledSlotBf16 {
        slot_offset: rel_lo,
        w_gate: w_gate_bf16.clone(),
        w_up: w_up_bf16.clone(),
        w_down: down_rad,
    };
    let s1 = CompiledSlotBf16 {
        slot_offset: rel_lo + 1,
        w_gate: w_gate_bf16,
        w_up: w_up_bf16,
        w_down: down_tan,
    };
    WireSlotEntryJson::from_contiguous_slots(&[s0, s1], base_intermediate_size)
}
