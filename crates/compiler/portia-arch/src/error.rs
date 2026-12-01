//! Unified error taxonomy for `portia-compiler` (zero `nalgebra` leakage, strict `#[must_use]`).

use thiserror::Error;

/// Errors emitted across subspace geometry, auto-discovery, conic solving, register allocation,
/// circuit linking, and runtime wire verification in `portia-compiler`.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum V2CompilerError {
    #[error("empty state matrix ({context}): nrows={nrows}, ncols={ncols}")]
    EmptyMatrix {
        context: &'static str,
        nrows: usize,
        ncols: usize,
    },

    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("non-finite value detected in {context}")]
    NonFiniteValue { context: &'static str },

    #[error("degenerate target vector in `{rule}`: residual norm after nullspace projection is {norm:.3e}")]
    DegenerateProjectedTarget { rule: String, norm: f64 },

    #[error(
        "insufficient free-fiber radius in `{rule}`: free_radius={free_radius:.4} <= 0.25 * residual_radius={residual_radius:.4} outside forbidden subspace"
    )]
    InsufficientFreeFiberRadius {
        rule: String,
        free_radius: f64,
        residual_radius: f64,
    },

    #[error(
        "mandatory forbidden-subspace rank {mandatory_rank} on `{rule}` exceeds free-fiber budget {max_rank}"
    )]
    MandatoryForbiddenRankExceeded {
        rule: String,
        mandatory_rank: usize,
        max_rank: usize,
    },

    #[error("SVD decomposition failed in `{context}`")]
    SvdConvergence { context: &'static str },

    #[error(
        "infeasible diode `{rule}` (status={status}): min_pos_gate_bf16={min_pos_gate_bf16:.4} (req >= {req_min_pos:.4}), max_neg_gate_bf16={max_neg_gate_bf16:.4} (req <= {req_max_neg:.4})"
    )]
    InfeasibleDiode {
        rule: String,
        status: String,
        min_pos_gate_bf16: f64,
        req_min_pos: f64,
        max_neg_gate_bf16: f64,
        req_max_neg: f64,
    },

    #[error(
        "infeasible ternary `w_up` on `{rule}` (status={status}): min_signed_active={min_signed_active:.4}, max_neutral_abs={max_neutral_abs:.4} (limit <= {neutral_tol:.4})"
    )]
    InfeasibleTernaryUp {
        rule: String,
        status: String,
        min_signed_active: f64,
        max_neutral_abs: f64,
        neutral_tol: f64,
    },

    #[error("non-causal layer hop in `{rule}`: upstream MLP layer {upstream} must be < downstream layer {downstream}")]
    NonCausalLayerHop {
        rule: String,
        upstream: usize,
        downstream: usize,
    },

    #[error("native headwind attribution at layer {layer} requires one joint collateral audit")]
    NativeHeadwindHostOccupied { layer: usize },

    #[error("slot register capacity exhausted on bank `{bank}` layer {layer}: requested {requested} slots, limit {capacity}")]
    SlotCapacityExhausted {
        bank: String,
        layer: usize,
        requested: usize,
        capacity: usize,
    },

    #[error("GQA query head {head} out of range for a layer with {num_q_heads} query heads")]
    HeadOutOfRange { head: usize, num_q_heads: usize },

    #[error("GQA head {head} is listed in both symbolic_copy and broad_semantic partitions")]
    HeadPartitionOverlap { head: usize },

    #[error("epistemic bus `{bridge}` reader `{reader}` projects unstamped axis `{axis}`")]
    UnstampedEpistemicAxis {
        bridge: String,
        reader: String,
        axis: String,
    },

    #[error("epistemic bus `{bus}` on GQA layer {gqa_layer} stamps axes with zero readers")]
    UnreadEpistemicBus { bus: String, gqa_layer: usize },

    #[error(
        "epistemic bus channel collision on GQA layer {gqa_layer} kv_head {kv_head} axis `{axis}` between `{bus_a}` and `{bus_b}`"
    )]
    EpistemicBusChannelCollision {
        gqa_layer: usize,
        kv_head: usize,
        axis: String,
        bus_a: String,
        bus_b: String,
    },

    #[error("duplicate co-mounted epistemic stamp on bus `{bus}` axis `{axis}` trigger `{trigger}`")]
    DuplicateCoMountedEpistemicStamp {
        bus: String,
        axis: String,
        trigger: String,
    },

    #[error(
        "co-mounted epistemic stamp and reader share identical trigger `{trigger}` on bus `{bus}` (layer {layer})"
    )]
    SelfInhibitingStampReaderConflict {
        bus: String,
        trigger: String,
        layer: usize,
    },

    #[error(
        "self-loop natural-key capture on `{key_span}` (GQA layer {gqa_layer}): target key residuals alias cursor trigger `{trigger}`"
    )]
    SelfLoopNaturalKeyCapture {
        key_span: String,
        trigger: String,
        gqa_layer: usize,
    },

    #[error("unlinked natural-key span `{key_span}` (needed at GQA layer {gqa_layer}) in CaptureRegistry")]
    UnlinkedKeySpan { key_span: String, gqa_layer: usize },

    #[error(
        "vacuous `.inhibits(...)` combinator: `{high_scope}` and `{low_scope}` share zero co-mounted same-layer leaves"
    )]
    VacuousInhibition {
        high_scope: String,
        low_scope: String,
    },

    #[error(
        "coalesced so(d) generator norm {coalesced_rad:.4} rad on `{rule}` (layer {layer}) exceeds safe geodesic limit {max_rad:.4} rad"
    )]
    CoalescedAngleExceedsSafeGeodesic {
        rule: String,
        layer: usize,
        coalesced_rad: f64,
        max_rad: f64,
    },

    #[error("duplicate or empty leaf label `{rule}` in circuit")]
    DuplicateRuleName { rule: String },

    #[error("unlinked trigger `{trigger}` (needed at host MLP layer {layer}) in CaptureRegistry")]
    UnlinkedTrigger { trigger: String, layer: usize },

    #[error(
        "wrong-layer capture for trigger `{trigger}`: organ requires host MLP layer {requested_layer}, but CaptureRegistry only holds layers {bound_layers:?}"
    )]
    WrongLayerCapture {
        trigger: String,
        requested_layer: usize,
        bound_layers: Vec<usize>,
    },

    #[error(
        "non-causal sequential composition `upstream.then(downstream)`: upstream layer {upstream} (`{upstream_rule}`) must be strictly < downstream layer {downstream} (`{downstream_rule}`)"
    )]
    NonCausalSequentialOrder {
        upstream_rule: String,
        upstream: usize,
        downstream_rule: String,
        downstream: usize,
    },

    #[error(
        "unstaged capture on sequential leaf `{downstream_rule}` (layer {downstream_layer}): missing upstream mounted layer {missing_upstream_layer} in CaptureStageProvenance"
    )]
    UnstagedSequentialCapture {
        downstream_rule: String,
        downstream_layer: usize,
        missing_upstream_layer: usize,
    },

    #[error("invalid configuration in `{context}`: {reason}")]
    InvalidConfig {
        context: &'static str,
        reason: String,
    },

    #[error(
        "bisimulation off-cursor SwiGLU leak ({actual:.6}) exceeded ceiling ({ceiling:.6})"
    )]
    LeakCeilingExceeded {
        actual: f64,
        ceiling: f64,
        manifest: Box<crate::wire::WireCartridgeManifestJson>,
    },

    #[error("wire serialization / bisimulation error: {0}")]
    WireIntegrity(String),

    #[error("universal conic carrier infeasible on `{context}`: origin lies inside projected convex hull (hull_residual_l2={hull_residual_l2:.3e}, min_margin={min_margin:.4})")]
    CarrierInfeasible {
        context: String,
        hull_residual_l2: f64,
        min_margin: f64,
    },

    #[error("sidecar SHA-256 binding mismatch on `{path}`: expected {expected}, got {actual}")]
    SidecarBindingMismatch {
        path: String,
        expected: String,
        actual: String,
    },

    #[error("missing strict pre-divergence cursor on pair `{pair_id}` (k_div={k_div:?}): post-divergence fallback is forbidden for decision detectors")]
    MissingPreDivergenceCursor {
        pair_id: String,
        k_div: Option<usize>,
    },

    #[error("unsupported organ `{organ}` on model topology `{model_family}`: {reason}")]
    UnsupportedTopologyOrgan {
        organ: String,
        model_family: String,
        reason: String,
    },
}
