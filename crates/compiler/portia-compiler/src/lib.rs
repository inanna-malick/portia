//! `portia-compiler` — Compositional All-Isometric 6-Organ `Circuit` Algebra & Subspace Weight
//! Compiler (`faer` + `clarabel`).
//!
//! Pass-oriented room architecture (`Define ⊥ Measure ⊥ Solve ⊥ Link ⊥ Verify`):
//! - [`numerics`]: Math-free [`numerics::StateMatrix`] boundary, `faer` thin-SVD subspaces, [`numerics::sod::SubmergedFiberFrame`] `SO(d)` frames, 1-ULP `bf16` polish, `.safetensors` checkpoint loaders (`numerics::checkpoint`), and Qwen3.5 layer evaluators (`numerics::eval`).
//! - [`discovery`]: Contextual-secant anti-echo suppressor discovery, role-asymmetric submerged GQA pointer bus (`discovery::gqa_bus`), and factored 4-axis [`EpistemicCodebook`] (`discovery::epistemic`).
//! - [`ir`]: Hygienic [`Locus`] / [`Axis`] / [`KeySpanLocus`] handles, 6-variant isometric [`Organ`], [`EpistemicBus`], compositional [`Circuit`], [`HostSpan`], [`CapturePlan`], and $\mathfrak{so}(d)$ register allocator (`ir::regalloc`).
//! - [`solvers`]: `AlphaEdit` / `AlphaEdit+` conic SOCP kernel (`solvers::conic`), 2-slot `SwiGLU` Stiefel pairs (`solvers::swiglu`), `DeltaNetControl` gate solvers (`solvers::deltanet`), and contrastive `ReflexGateClamp` (`solvers::mlp`).
//! - [`phase_mmu`]: Deterministic host-phase 4-color `ASID` MMU multiplexing 7 phase banks into 2 physical `SwiGLU` slots.
//! - [`lowering`]: Backend [`CaptureRegistry`] linker, Lie-algebra $\mathfrak{so}(d)$ coalescer (`lowering::extract`), post-`bf16` organ audits (`lowering::audit`), and Kleisli [`compile_circuit_staged`].
//! - [`wire`]: Runtime JSON cartridge manifest (`wire::manifest`), canonical [`wire::LayerMap`] serde (`wire::layer`), and sealed [`wire::WireBisimulationReceipt`] (`wire::receipt`).
//! - [`cartridge_compile`]: Mutability-scoped obligation preparation (`cartridge_compile::prepare`), obligation-to-`Circuit` frontend elaboration, and `bf16` [`bisimulation`] verification.
//! - [`concolic`], [`model_identity`], & [`export_safetensors`]: White-box `MAP-Elites` cliff explorer, checkpoint provenance attestation, and bounded-memory streaming `.safetensors` exporter.
//! - [`in_weight`]: Native Qwen3.5 register heads (`RamHeadWeights`), `LexicalReceiver`, and `BF16` `certify_semantic_controls`.

#[cfg(test)]
use crate::cartridge_compile as native_api;
#[cfg(test)]
#[path = "../tests/support/native_fixture.rs"]
mod native_fixture;

pub mod cartridge_compile;
pub mod concolic;
pub mod discovery;
pub use portia_arch::error;
pub mod export_safetensors;
pub mod ir;
pub mod lowering;
pub use portia_arch::{model_identity, report};
pub mod numerics;
pub mod phase_mmu;
pub mod rail_base;
pub mod solvers;
pub mod in_weight;
pub mod wire;

pub use lowering::bisimulation;
pub use wire::layer as wire_layer;

pub use discovery::epistemic::ops::IntoEpistemicProjection;
pub use discovery::gqa_bus::{EpistemicAxis, EpistemicCodebook, EpistemicProjection, EpistemicWeights, NoPe16Codebook, NOPE16_BITS};
pub use error::V2CompilerError;
pub use ir::{
    bind_and_verify_activation_sidecar, Axis, CapturePlan, CaptureStageSpec, Circuit,
    CircuitDomainSpec, CircuitFrame, CircuitPlacementKind, DeltaNetActuation, DeltaNetWindow,
    DownstreamMlpTarget, EpistemicBridgeAudit, EpistemicBus, EpistemicBusPlan, GqaWindow,
    HeadPartition, HostSpan, KeySpanLocus, Locus, LoweredCircuitPlan, ModeGrammarBinding,
    NonEmptyHeads, Organ, PlanTopologyWitness, PointerActuation, SidecarBindingReceipt, Sign,
    StaticPlacementMode, TriggerHandle, WireLeaf, IrBindings, IrDocument, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
    BallastSlotPlan, DiagonalSynapse, LoweredBallastLatch, LoweredNoPe16Route, LoweredSynapsePlan,
    NoPeTag16, PkFkRole4b, SqlColType4b, SynapseLoweringInput, SynapsePhaseCoord, SynapseTransport,
};
pub use lowering::{
    compile_circuit, compile_circuit_staged, compile_circuit_staged_with_profile, compile_scoped_circuit, AxisCapture, CaptureRegistry,
    CaptureStageProvenance, CompiledCircuit, KeySpanCapture, LocusCapture,
};
pub use numerics::checkpoint::io::{
    compute_deltanet_wz_head_means, find_latest_hf_snapshot,
    inspect_exact_safetensor_matrix_2d_shape, inspect_safetensor_matrix_2d_shape,
    load_downstream_swiglu_block_with_convention, load_exact_safetensor_f64,
    load_exact_safetensor_matrix_2d, load_exact_selective_bf16_rows,
    load_exact_selective_raw_rows, load_optional_safetensor_f64, load_qwen35_deltanet_layer,
    load_qwen35_downstream_swiglu_block, load_qwen35_gqa_pointer_layer,
    load_qwen35_rmsnorm_scale_1p, load_qwen_attention_layer, load_rmsnorm_scale_with_convention,
    load_safetensor_f64, load_safetensor_matrix_2d, load_selective_bf16_rows,
    load_w_u_top_singular_subspace, load_w_u_top_singular_subspace_with_layout,
    resolve_checkpoint_layout, resolve_hf_hub_cache_root, stream_exact_safetensor_2d_chunks_f64,
    stream_safetensor_2d_chunks_f64, QwenAttentionLayerWeights, ResolvedCheckpointLayout,
};
pub use numerics::checkpoint::qwen_geometry::{
    compute_qwen3_fim_rows_sha256, extract_compiler_weight_geometry_from_checkpoint,
    extract_compiler_weight_geometry_with_options, is_qwen35_hybrid_model_type,
    is_qwen3_dense_model_type, verify_qwen3_tool_and_stop_tokens, CheckpointGeometryOptions,
    ExtractedAntiEchoSlice, ExtractedCompilerWeightGeometry, LayerExtractionScope,
    Qwen35CheckpointConfig, QwenCheckpointConfig, QwenToolTokenWitness,
    QWEN35_NATURAL_TOKENIZER_LEN, QWEN3_NATURAL_TOKENIZER_LEN, QWEN3_VOCAB_SIZE,
};
pub use numerics::eval::deltanet::{DeltaNetRecurrentSnapshot, Qwen35GatedDeltaNetLayer};
pub use numerics::eval::gqa::{
    apply_partial_rope_in_place, load_qwen35_gqa_eval_block, load_qwen_gqa_eval_block,
    GqaCandidateForwardResult, Qwen35GqaEvalBlock, QwenGqaEvalBlock,
};
pub use numerics::{
    apply_qwen35_rmsnorm_1p_weight, effective_rmsnorm_scale, qwen35_rmsnorm_1p_scale,
    raw_from_effective_rmsnorm_scale, read_activation_sidecar, read_activation_sidecar_with_sha256,
    rms_norm_bf16_ref, rms_norm_qwen35_1p, rms_norm_with_convention, rotate_chordal_submerged,
    write_f64_row_matrices_sidecar, write_f64_sidecar_views, CaptureRows, LayerAttentionKind,
    OutputHeadBinding, QueryLayout, RmsNormWeightConvention, SidecarRows, SplitMix64,
};
pub use solvers::deltanet::control::{DeltaNetControlAudit, DeltaNetControlAuditKind};
pub use solvers::deltanet::ballast_ram::{BallastDataSlot, BallastHeadMode, BallastWriteKind, Bf16BallastRecurrence, SilentCarrierBallast, BALLAST_CARRIER_DIM, BALLAST_DATA_SLOTS, BALLAST_HEAD_DIM, BALLAST_PAYLOAD_DIM};
pub use solvers::deltanet::scrub::{DeltaNetGateLayer, PerHeadDecay, RetentionSchedule};
pub use solvers::mlp::control::ReflexClampAudit;
pub use solvers::swiglu::ternary::{CursorPolarity, TernaryPolarity};

#[cfg(test)]
mod downstream_api_witness {
    //! Compile-time `$H = 0$` witness pinning every module path imported by downstream workspace crates.
    #[allow(unused_imports)]
    use crate::{
        apply_partial_rope_in_place,
        cartridge_compile::{
            verify_wire_cartridge_bisimulation, CompileSessionMutability, MountTarget,
            PipeSlotObligationSpec, SlotRange, TargetReadoutPolicy, TokenReadoutContrastSpec,
        },
        in_weight::RamHeadWeights as _,
        concolic::{ConcolicDiodeLens, ConcolicMapElitesArchive},
        discovery::{
            discover_and_project_anti_echo,
            epistemic::{
                ops::IntoEpistemicProjection as _, types::EpistemicAxis as _,
                synthesize_epistemic_codebook as _,
            },
            gqa_bus::{synthesize_epistemic_codebook, EpistemicAxis, GqaPointerLayer},
            DownstreamSwigluBlock,
        },
        export_safetensors::export_cartridge_to_safetensors_dir_with_receipt,
        find_latest_hf_snapshot,
        ir::{
            regalloc::allocate_neural_registers,
            scope_types::{ScopedCircuit, StaticPermanentScope},
            Axis, Circuit, HeadPartition, HostSpan, Locus, NonEmptyHeads, Organ,
        },
        lowering::{
            bisimulation::verify_wire_cartridge_bisimulation as _, build_union_forbidden_subspace,
            AxisCapture, CompiledProgramV2, RuleCaptureData,
        },
        model_identity::{
            inspect_cartridge, is_executable_python_candidate, normalize_model_identifier,
            resolve_default_worker_python, InspectedCartridge, WorkerLaunchOptions,
        },
        numerics::{
            activation_sidecar::read_activation_sidecar,
            checkpoint::{
                qwen_geometry::ExtractedCompilerWeightGeometry as _,
                rows::load_selective_bf16_rows as _,
                wu_svd::load_w_u_top_singular_subspace as _,
            },
            deltanet_eval::Qwen35GatedDeltaNetLayer as _,
            eval::gqa::Qwen35GqaEvalBlock as _,
            hf_cache::find_latest_hf_snapshot as _,
            qwen_config::Qwen35CheckpointConfig,
            safetensors_io::load_qwen35_gqa_pointer_layer,
            sod::{quantize_and_polish_bf16_nullspace, ChordalAngleRad},
            subspace::OrthonormalSubspace,
            dot_f64, l2_norm, normalize_unit_vec, rms_norm_slice, silu_f64, slice_to_bf16_vec,
            SplitMix64 as _, StateMatrix,
        },
        solvers::{
            clarabel_ternary::{
                compile_coupled_ternary_pair, CompiledTernaryPair, CursorPolarity as _,
            },
            conic::qp::solve_conic_linear_vector as _,
            deltanet_control::synthesize_write_shield_generator,
            deltanet_layer::{DeltaNetGateLayer as _, RetentionSchedule as _},
            deltanet_scrub::{
                compile_deltanet_head_partition_scrubber, synthesize_decay_scrub_generator,
            },
            mlp::audit::ReflexClampAudit as _,
            mlp_control::synthesize_reflex_gate_clamp_generator,
            NullspacePolicy, V2SolverConfig,
        },
        wire::{
            manifest::WireCartridgeManifest as _, receipt::ModeDecodeAudit as _, CompiledSlotBf16,
            PublishedCartridge as _, RapidUnsealed as _, ResidualSource, RoutedSlotGate,
            SealGuardEvidence as _, Sealed as _, WireCartridgeHeader, WireCartridgeManifestJson,
            WireDeltaNetHeadGateBiasJson as _, WireRecurrentSpanGateJson as _,
            WireRecurrentSpanGatesJson as _, WireSlotEntryJson, TOTAL_RESERVED_SLOTS,
        },
        wire_layer::{banks_keyed_by_layer, keyed_by_layer, LayerMap},
        write_f64_row_matrices_sidecar, DeltaNetRecurrentSnapshot, Qwen35GatedDeltaNetLayer,
        V2CompilerError,
    };
}
