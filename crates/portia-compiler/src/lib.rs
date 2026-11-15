//! `portia-compiler` — Compositional All-Isometric 6-Organ `Circuit` Algebra & Subspace Weight
//! Compiler (`faer` + `clarabel`).
//!
//! Modular `<= 350 LOC`-per-file architecture (`Define ⊥ Compose ⊥ Link`):
//! - [`numerics`]: Math-free `StateMatrix` boundary + `faer` thin-SVD subspaces + `SubmergedFiberFrame` `SO(d)` frames + 1-ULP `bf16` polish + `.safetensors` loaders.
//! - [`discovery`]: Contextual-secant anti-echo suppressor discovery + role-asymmetric submerged GQA pointer bus + factored 4-axis [`EpistemicCodebook`].
//! - [`solvers`]: `AlphaEdit` / `AlphaEdit+` conic nullspace policies + 2-slot `SwiGLU` Stiefel rotations + `DeltaNetControl` (`DecayScrub`, `WriteShield`) + contrastive `ReflexGateClamp`.
//! - [`ir`]: Hygienic `Locus` / `Axis` / `KeySpanLocus` handles, 6-variant isometric [`Organ`], [`EpistemicBus`], compositional [`Circuit`], [`HostSpan`], `capture_plan()`, and $\mathfrak{so}(d)$ register allocator.
//! - [`lowering`]: Self-located [`CaptureRegistry`] linker + Lie-algebra $\mathfrak{so}(d)$ coalescer + Kleisli `compile_circuit_staged` emitting [`wire::WireCartridgeManifestJson`].
//! - [`concolic`]: White-box `MAP-Elites` cliff-margin & `ker(w_gate) ∩ Ω_dark` diversity explorer.

pub mod concolic;
pub mod discovery;
pub mod error;
pub mod ir;
pub mod lowering;
pub mod numerics;
pub mod phase_mmu;
pub mod solvers;
pub mod wire;
pub mod wire_layer;
pub mod wire_manifest;
pub mod wire_receipt;

#[cfg(test)]
mod wave6_unit_tests;

pub use discovery::epistemic_ops::IntoEpistemicProjection;
pub use discovery::gqa_bus::{EpistemicAxis, EpistemicCodebook, EpistemicProjection, EpistemicWeights};
pub use error::V2CompilerError;
pub use ir::{
    Axis, CapturePlan, CaptureStageSpec, Circuit, CircuitFrame, DeltaNetActuation, DeltaNetWindow,
    DownstreamMlpTarget, EpistemicBridgeAudit, EpistemicBus, EpistemicBusPlan, GqaWindow,
    HeadPartition, HostSpan, KeySpanLocus, Locus, ModeGrammarBinding, NonEmptyHeads, Organ,
    PointerActuation, Sign, TriggerHandle, WireLeaf, WireSymbolTable,
};
pub use lowering::{
    compile_circuit, compile_circuit_staged, compile_scoped_circuit, AxisCapture, CaptureRegistry,
    CaptureStageProvenance, CompiledCircuit, KeySpanCapture, LocusCapture,
};
pub use solvers::clarabel_ternary::{CursorPolarity, TernaryPolarity};
pub use solvers::deltanet_control::{DeltaNetControlAudit, DeltaNetControlAuditKind};
pub use solvers::deltanet_scrub::{DeltaNetGateLayer, PerHeadDecay, RetentionSchedule};
pub use solvers::mlp_control::ReflexClampAudit;
