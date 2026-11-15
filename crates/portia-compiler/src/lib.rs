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

pub mod cartridge_compile;
pub mod concolic;
pub mod discovery;
pub mod error;
pub mod export_safetensors;
pub mod ir;
pub mod lowering;
pub mod model_identity;
pub mod numerics;
pub mod phase_mmu;
pub mod solvers;
pub mod wire;
pub mod wire_layer;
pub mod wire_manifest;
pub mod wire_receipt;

#[cfg(test)]
mod wave6_unit_tests;

pub use cartridge_compile::bisimulation;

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
pub use numerics::deltanet_eval::{DeltaNetRecurrentSnapshot, Qwen35GatedDeltaNetLayer};
pub use numerics::gqa_eval::{
    apply_partial_rope_in_place, load_qwen35_gqa_eval_block, GqaCandidateForwardResult,
    Qwen35GqaEvalBlock,
};
pub use numerics::qwen_checkpoint::{
    extract_compiler_weight_geometry_from_checkpoint, extract_compiler_weight_geometry_with_options,
    CheckpointGeometryOptions, ExtractedAntiEchoSlice, ExtractedCompilerWeightGeometry,
    LayerExtractionScope, Qwen35CheckpointConfig, QWEN35_NATURAL_TOKENIZER_LEN,
};
pub use numerics::safetensors_io::{
    compute_deltanet_wz_head_means, find_latest_hf_snapshot, inspect_safetensor_matrix_2d_shape,
    load_optional_safetensor_f64, load_qwen35_deltanet_layer, load_qwen35_downstream_swiglu_block,
    load_qwen35_gqa_pointer_layer, load_qwen35_rmsnorm_scale_1p, load_safetensor_f64,
    load_safetensor_matrix_2d, load_selective_bf16_rows, load_w_u_top_singular_subspace,
    resolve_hf_hub_cache_root, stream_safetensor_2d_chunks_f64,
};
pub use numerics::{
    apply_qwen35_rmsnorm_1p_weight, qwen35_rmsnorm_1p_scale, read_activation_sidecar,
    rms_norm_qwen35_1p, rotate_chordal_submerged, write_f64_activation_sidecar,
    write_f64_row_matrices_sidecar,
};
pub use solvers::clarabel_ternary::{CursorPolarity, TernaryPolarity};
pub use solvers::deltanet_control::{DeltaNetControlAudit, DeltaNetControlAuditKind};
pub use solvers::deltanet_scrub::{DeltaNetGateLayer, PerHeadDecay, RetentionSchedule};
pub use solvers::mlp_control::ReflexClampAudit;
