# `portia-compiler` — Agent Map (`crates/portia-compiler/AGENTS.md`)

> **STOP — Read Before Editing Solver Parameters or Weight Math:**
> Do **not** do exploratory weight-space research or blind scalar knob-tweaking (`gate_target`, `theta_rad`, `gamma`) inside this Rust crate. Per root [`AGENTS.md`](../../AGENTS.md) (`Weight-Space Autoresearch Loop`), all exploratory ML, visual `.png` circuit inspection (`Patchscopes`, `AtP*`, `DLA`, 24-layer cohomology curves, `Gated-DeltaNet` scope), and rapid Fisher `G_pair` / spherical sub-cone / `L15 -> L22` dark-ribbon compilation live in Python (`scripts/portia_mech_interp_workbench.py` & `scripts/mech_interp/`), which emits `WireCartridgeManifestJson` directly. Only port a mechanism into Rust once Python X-rays and held-out evaluations have proven it works.

`portia-compiler` is Portia's pure-Rust weight-space linker, `WireCartridgeManifestJson` validator, `.safetensors` exporter bridge, and production solver (`faer` + `clarabel`). It lowers activation captures (`CompileCartridgeInputSpec` JSON + `.safetensors` matrix sidecars) and declarative `ir::Circuit` programs into `bf16` `SwiGLU`, `DeltaNet`, and `GQA` weight patches verified by post-`bf16` bisimulation.

---

## Module Map (`Define -> Measure -> Solve -> Link -> Verify`)

- `model_identity`, manifest serde/receipt validation, and the shared error types are re-exported from `portia-arch`. Preserve these API paths. `inkling::d1_bundle::{states_io,lock}` likewise re-export the single slab/lock implementation used by runtime.

- `src/ir/` — Declarative circuit DSL:
  - `mod.rs`, `organ.rs`, `scope_types.rs` — `Circuit` (`then` / `>>`, `all` / `|`, `inhibits` / `&`, `subcone_union`, `mounted_on`), `HostSpan` (`HostSpan::to_span_cartridge`), 6-variant `Organ` (`ResidualRotation`, `SubmergedPointer`, `EpistemicStamp`, `EpistemicRead`, `DeltaNetControl`, `ReflexGateClamp`), `Locus`, `Axis`, `KeySpanLocus`.
  - `scale_recipe.rs` — Multi-scale `SharedEpistemicCore + ModelScaleTier` (`Sub1B`, `Mid2B`, `Mid4B`, `Large9BPlus`) declarative `Circuit` recipe with `EpistemicRuleTag` wire identities, domain-typed `StepZeroObligationDiodeSpec` / `StepZeroInductionLedgeSpec` (`CartridgeBank`, `TokenId`), per-tier `ScaleTierOverlay` activation targets and lexical starter contrasts (`DarkRibbonBridgePlan` `10` wires, binary `EyelidDisposition` `GqaHabitGateUnblendPlan`, `ModeWideRouterPlan`, `SentencePeriodDiodePlan`, `PayloadSpanDiodePlan`; `readonly_plan_step0_diode` and `plan_abstain_refusal_step0` mounted strictly on `Sub1B`/`Mid2B` and graduated off on `Mid4B+`, with zero `payload_abstain_refusal_step0` forcing), and compact `< 32 KB` `LoweredSqlCircuitPlan` JSON exporter (`emit_sql_circuit_plan_from_capture_json`, omitting the dense `unit_axis` `Circuit` tree on the wire while validating `circuit.capture_plan()`) consumed by PyTorch/CUDA tensor backends. Period and payload readouts record distinct per-row empirical competitors (`competitor_by_row`) and the structured result grammar owns result termination.
  - `handles/`, `bus/`, `gqa/`, `regalloc/`, `capture_plan.rs` — Symbol tables, epistemic bus plans, and `so(d)` slot register allocation (`allocate_neural_registers`).
- `src/numerics/` — Linear algebra & checkpoint geometry:
  - Re-exports [`portia-numerics`](../portia-numerics/AGENTS.md); `stratify` stays here because it uses conic solver quotas.
  - `checkpoint/` — HuggingFace `.safetensors` shard discovery (`checkpoint::hf_cache`), `Qwen35CheckpointConfig`, `wu_top_k = 96` top singular subspace, `RMSNorm` `1 + w` scaling, raw `target_post_attention_layernorm_weight` extraction, and `extract_compiler_weight_geometry_from_checkpoint`.
  - `eval/` — Exact Rust reference evaluators for `Qwen35GatedDeltaNetLayer` and `Qwen35GqaEvalBlock` (with partial RoPE).
- `src/discovery/` — Contextual-secant anti-echo suppressor (`discover_and_project_anti_echo`), `gqa_bus` codebook pullback, and `epistemic` 4-axis projections.
- `src/solvers/` — Conic interior-point & analytic solvers (`V2SolverConfig`):
  - `conic/` — `Clarabel` quadratic/second-order cone solver (`qp.rs`), two-sided active-set KKT cutting-plane loop (`active_set.rs`), row-space `w = Uz` subspace reduction (`subspace.rs`), and class-balanced row budgets (`scale.rs`).
  - `swiglu/` — Coupled 2-slot `SwiGLU` Stiefel pairs (`compile_coupled_ternary_pair` in `ternary.rs`, `separable.rs`, `polarity.rs`) and `pub(crate)` **two-tier same-mode sub-cone solver (`sibling_subcones.rs`)** invoked via `V2SolverConfig::same_mode_sibling_rows` so co-mounted unimodal diodes on `OrientTrunk` (`R0..R10`) reverse-bias disjoint sibling rules (`neg_bound = g_neg_ceiling - bf16_neg_pad`, preventing `-1.28` `SiLU`-trough cancellation and `> pi/2` double-firing).
  - `deltanet/`, `mlp/` — `DeltaNet` decay/write-shield gate scrubbers and `ReflexGateClamp` (`control.rs`, `audit.rs`).
- `src/phase_mmu/` — 4-color `ASID` phase MMU packing disjoint runtime banks into minimal physical slots, with dimension-scaled SwiGLU leak ceiling `0.25 * sqrt(d / 1024).min(2.0)` (`<= 0.50` in `cursor_slots.rs`).
- `src/lowering/` — `CaptureRegistry`, Lie-algebra `so(d)` coalescer (`extract/`), post-`bf16` organ audits (`audit/`), post-`bf16` forward `bisimulation/` (`verify_wire_cartridge_bisimulation`, `decoded_mode_matches`, `coverage.rs`, re-exported as `portia_compiler::bisimulation`), and live linker entrypoints **`compile_circuit`** (`lowering/mod.rs:310`, used by `cartridge_compile`), **`compile_scoped_circuit`** (`lowering/mod.rs:320`, used by `portia-garak`), and `compile_circuit_staged`.
- `src/cartridge_compile/` — End-to-end JSON cartridge compilation (`compile_cartridge`, `compile_cartridge_command`, `compile_cartridge_for_tables`, `category_v2::compile_category_v2_bundle`, and `pipeline::compile_cartridge_pipeline` over `CompileCartridgeInputSpec`):
  - `category_v2/` (`mod.rs`, `spec.rs`, `slot_fit/`, `native_replace.rs`, `controls.rs`) — `portia-circuit-plan-v2` bundle compiler (`CategoryV2CompileInputSpec`, `CategoryCompileBundleOutput`, `is_category_v2_compile_input`, `condition_readout_with_sibling_cov`), per-obligation `bf16` diode fitting & deployed `bf16` audits (`CompiledObligationRecord`, `NativeSlotDeltaNorm`), zero-widening `NativeSlotReplace` joint ablation certification, and `sham_c1` / `label_permuted` / `slot_ablation` control emitters.
  - `input_specs/`, `prepare/` — Input DTOs, `sidecar_hydration.rs` (`memmap2` + IEEE-754 bit-exact matrix digest), and obligation preparation.
  - `elaborate/` — Lowers `PipeSlotObligationSpec`s into `Circuit` (`OrientTrunk` unimodal sub-cones, `ModePlan`, `ModePayload`).
  - `tests/` -- In-module unit suites (`bisimulation.rs`, `mode_union.rs`, `multiscale.rs`, `pipeline.rs`, `prepare_and_geometry.rs`, `scale.rs`, etc.), complemented by 10 consolidated integration suites in `crates/portia-compiler/tests/*_suite.rs` (`activation_sidecar`, `circuit_organs_lowering`, `inkling_compiler`, `model_identity`, `phase_mmu`, `pointer_isa_invariants`, `qwen35_safetensors_e2e`, `scale_aware_diode`, `sparse_conic_bisimulation`, `type_witness_and_acceptance`) and `examples/compiler_dyno.rs`.
- `inkling` — Public crate re-export of [`portia-compiler-inkling`](../portia-compiler-inkling/AGENTS.md). Its production and test dependencies never point back here. The cross-crate export weld test lives in `tests/inkling_export_suite.rs`.
- `src/export_safetensors/` — Native base witnesses and options; `dense_edits` decodes and verifies manifest edits, `qwen` builds the patch, `staging` handles checkpoint publication and Inkling 3D export.
- `src/concolic/sham_c1/` — Placement controls, `active_deltas`, emission and deployed-bf16 checks. `category_v2/slot_fit/{fit,assemble}` handles individual fits and obligation assembly.
- `tensor_vm` — Compatibility re-export of [`portia-tensor-vm`](../portia-tensor-vm/AGENTS.md); make VM, table, and parity changes in that crate.
- `wire`, `error`, `src/export_safetensors/`, `src/concolic/`, `model_identity` -- Parametric `WireCartridgeManifest<K: ManifestCoordKey = LayerIndex>` (cross-checking `provenance_record: Option<ArtifactProvenanceRecord>` `ArtifactKind::CompiledCartridge` against `checkpoint_compatibility`), `WireSlotEntryJson` (`physical_slot_span`, `routed_slot_gate`, `SlotEvalBf16`, `eval_gates_acts_and_delta_h` / `eval_delta_h` failing closed on routed MoE slots), `V2CompilerError`, single-pass `inspect_cartridge` (`InspectedCartridge::{UnpatchedBase, Layer, Site}`) across `model_identity` and `export_safetensors`, `MAP-Elites` cliff explorer, and `safetensors_surgeon`-delegated shard/header discovery (`shard_hash.rs`).

---

## Trunk-Grafting Guidance & Invariants

- **Threading a New `Organ` Requires 6 Coordinated Sites:** `Organ` + `required_slot_span` (`src/ir/organ.rs`) -> `allocate_neural_registers_with_kv_groups` (`src/ir/regalloc/mod.rs`) -> `compile_groups_parallel` (`src/lowering/mod.rs`) -> `PendingOrganAudit` (`src/lowering/audit/organ.rs`) -> receipt fields & `compute_acceptance` (`src/wire/mod.rs`, `src/wire/receipt.rs`) -> `src/lowering/bisimulation/coverage.rs`. Skipping the audit/receipt leg silently omits the organ from acceptance checks.
- **Extend Sub-Cone / Polarity Behavior via `V2SolverConfig`:** `sibling_subcones` and `separable` are `pub(crate)`; callers configure sibling suppression through `V2SolverConfig::same_mode_sibling_rows` and gate/band fields on `V2SolverConfig::default()` (`src/solvers/mod.rs`), never hardcoded magic numbers or parallel solver files.
- **Stratum & Mode Coupling:** `elaborate/on_cursor.rs` encodes rule strata at `STRATUM_POS_RULE_BASE = 200` vs. sibling strata `100 + 1 + mode` (supports `< 100` rules), and `CompileSessionMutability::READ_ONLY_MODES` (`src/cartridge_compile/mod.rs`) must move in lockstep with `portia_core::Mode::ALL`.
- **Load-Bearing Module Re-Exports:** Downstream crates (`portia-garak`, `portia-nursery`, `portia-lab`) import `wire_layer`, `clarabel_ternary`, `safetensors_io`, and `deltanet_scrub` (pinned by `mod downstream_api_witness` in `src/lib.rs`).

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-compiler"
```
