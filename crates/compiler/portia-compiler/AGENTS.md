# `portia-compiler` — Agent Map (`crates/compiler/portia-compiler/AGENTS.md`)

> **STOP — Read Before Editing Solver Parameters or Weight Math:**
> Do **not** do exploratory weight-space research or blind scalar knob-tweaking (`gate_target`, `theta_rad`, `gamma`) inside this Rust crate. Per root [`AGENTS.md`](../../../AGENTS.md) (`Weight-Space Autoresearch Loop`), all exploratory ML, visual `.png` circuit inspection (`Patchscopes`, `AtP*`, `DLA`, 24-layer cohomology curves, `Gated-DeltaNet` scope), and rapid Fisher `G_pair` / spherical sub-cone / `L15 -> L22` dark-ribbon compilation live in Python (`scripts/portia_mech_interp_workbench.py` & `scripts/mech_interp/`), which emits `WireCartridgeManifestJson` directly. Only port a mechanism into Rust once Python X-rays and held-out evaluations have proven it works.

`portia-compiler` is Portia's pure-Rust weight-space linker, `WireCartridgeManifestJson` validator, `.safetensors` exporter bridge, and production solver (`faer` + `clarabel`). It lowers activation captures (`CompileCartridgeInputSpec` JSON + `.safetensors` matrix sidecars) and declarative `ir::Circuit` programs into `bf16` `SwiGLU`, `DeltaNet`, and `GQA` weight patches verified by post-`bf16` bisimulation.

---

Damping evidence in `solvers/mlp/headwind/evidence.rs` binds the ordered failed and passing worlds, background controls and native readout to their measured row digests. Physical verification gates fitted native projections and spare-lane brakes on distinct held-out worlds.

Paired stance captures use the category-v2 `slot_obligations[].contrastive_stance` field. `discovery/epistemic/stance.rs` measures raw and scaffolded trials against one native oracle at calibration time. The slot fitter reads the gate evidence in `stance.raw_pre_mlp.<layer>` and the posture contrast in `stance.{raw_residual,scaffolded_residual}.<layer>`, checks world folds and checkpoint revision, and compiles the shared Math/SQL posture shift into a permanent widened slot. The emitted cartridge contains the fitted weights and capture digest. Supply `{"math":"math.json","sql":"sql.json"}` in the same obligation field to consume the independent producer fragments. Run each domain’s calibration harvest with `--stance-probe FILE`. Its JSON supplies `habit`, `scaffold`, `within_domain_ridge` and `out_json`. Each relative output is resolved beside the probe file, and each relative fragment input beside the compiler input. Optional `coding_guard` rows are evaluated after fitting. InternalDev Math roots and one eligible SQL cursor per held-out world are measured in both conditions regardless of the raw answer. Domain fragments publish rescued, regressed, unchanged-pass and unchanged-fail counts. A compiled stance requires both preserved baseline passes and directional rescues in each evaluated domain, with zero scaffold regressions.

## Module Map (`Define -> Measure -> Solve -> Link -> Verify`)

- `phase_mmu/dc_slots/{one_sided_gate,seven_bank}.rs` separate conic solving from bank assembly. `numerics/checkpoint/io/layer_weights.rs` loads layer weights against the resolved checkpoint layout.
- `model_identity`, manifest serde/receipt validation, and the shared error types are re-exported from `portia-arch`. Preserve these API paths. `inkling::d1_bundle::{states_io,lock}` likewise re-export the single slab/lock implementation used by runtime.

- `src/ir/` — Declarative circuit DSL:
  - `mod.rs`, `organ.rs`, `scope_types.rs` — `Circuit` (`then` / `>>`, `all` / `|`, `inhibits` / `&`, `subcone_union`, `mounted_on`), `HostSpan` (`HostSpan::to_span_cartridge`), `Organ` (`ResidualRotation`, `SubmergedPointer`, `EpistemicStamp`, `EpistemicRead`, `DeltaNetControl`, `ReflexGateClamp`, `DampHeadwind`, `PinIntent`, `MarginAssist`), `Locus`, `Axis`, `KeySpanLocus`.
  - `capture_plan/placement.rs` expands candidate visits before allocation and binds `Circuit<StagePlacement>` to `Circuit<LoopSiteCoord>` by exact interval dynamic programming. The solver respects sequence, co-mounted inhibition and shared bus geometry.
  - `lowered_plan.rs` — Generic `LoweredCircuitPlan<D>` validates circuits, placements, and domain-supplied topology requirements. The SQL adapter and scale recipes live in `portia-sql/src/recipes/`.
  - `handles/`, `bus/`, `gqa/`, `regalloc/`, `capture_plan.rs` — Symbol tables, epistemic bus plans, and `so(d)` slot register allocation (`allocate_neural_registers`). A canonical `locus#N` refers to the reproducible numeric locus of a scale recipe. Fresh Rust-created loci serialize as `locus#local:N` so they can coexist with any imported numeric recipe ID. `WireSymbolTable` preserves authored aliases across a scoped round trip. Key capture evidence by the full typed handle and layer.
- Category physical circuit obligations bind each scoped leaf name to `physical_capture` matrix keys for normalized inputs, pre-norm residuals, off-cursor controls and mounted precursor layers. The category CLI uses the ordinary circuit compiler for causal composition, signed axes and mixed organs. Missing physical evidence fails before publication. Each physical capture needs an expected raw or logical sidecar digest and the exact precursor layer set. A nonempty residual-rotation direction must agree with any measured raw readout before conditioning. An empty direction delegates that choice to the measured category readout.
- Stance programs sequence a native headwind release, measured readers and a downstream handoff. `solvers/mlp/headwind.rs` ranks native channels on same-hook failed/passed twins and checks projected writes on background controls. When benign contexts use those channels, the spare pair preserves the native weights and penalizes the measured sibling-midpoint covariance in the conic solve. `solvers/mlp/margin.rs` realizes a saturated native-margin deficit with two deployed SwiGLU hinges and verifies clear, deficient and released rows.
- `Organ::PinIntent` emits a static Qwen3.5 gated-DeltaNet clipboard. `export_safetensors/pin_intent.rs` lowers its latched obligation heads through `Qwen35HybridWidenPlan`. Unexported native edits require physical checkpoint export.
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
- `src/cartridge_compile/` — End-to-end JSON cartridge compilation (`compile_cartridge`, `compile_cartridge_command`, `category_v2::compile_category_v2_bundle`, and `compile_cartridge_with_plan_validator` (required for embedded domain plans) over `CompileCartridgeInputSpec`):
  - `category_v2/` (`mod.rs`, `spec.rs`, `slot_fit/`, `native_replace.rs`, `controls.rs`) — `portia-circuit-plan-v2` bundle compiler (`CategoryV2CompileInputSpec`, `CategoryCompileBundleOutput`, `is_category_v2_compile_input`, `condition_readout_with_sibling_cov`), per-obligation `bf16` diode fitting & deployed `bf16` audits (`CompiledObligationRecord`, `NativeSlotDeltaNorm`), zero-widening `NativeSlotReplace` joint ablation certification, and `sham_c1` / `label_permuted` / `slot_ablation` control emitters.
  - `input_specs/`, `prepare/` — Input DTOs, `sidecar_hydration.rs` (`memmap2` + IEEE-754 bit-exact matrix digest), and obligation preparation. `input_specs/matched_lanes.rs` binds both signed post-observation lane tensors on every layer to the producer’s verified pair order, warranted raw router decisions and physical activation rows. The sidecar receipt hashes both tensors. The canonical capture digest binds their verified coordinates and source vectors.
  - `elaborate/` — Lowers `PipeSlotObligationSpec`s into `Circuit` (`OrientTrunk` unimodal sub-cones, `ModePlan`, `ModePayload`).
  - `tests/` -- In-module unit suites (`bisimulation.rs`, `mode_union.rs`, `multiscale.rs`, `pipeline.rs`, `prepare_and_geometry.rs`, `scale.rs`, etc.), complemented by 17 grouped integration suites across `crates/compiler/portia-compiler/tests/{.,category,checkpoint,invariants}/*_suite.rs` (including cross-crate `inkling_export_suite.rs`) and `examples/compiler_dyno.rs`. The Qwen3 export and control suites share the tokenizer fixture with contiguous model and added-token rows in `tests/checkpoint/qwen3_tokenizer.rs`.
- `inkling` — Public crate re-export of [`portia-compiler-inkling`](../portia-compiler-inkling/AGENTS.md). Its production and test dependencies never point back here. The cross-crate export weld test lives in `tests/inkling_export_suite.rs`.
- `src/export_safetensors/` — Native base witnesses (`expected_base_triplet_sha256`), tied-embedding parity, and options; `dense_edits` decodes and verifies manifest edits, `qwen` builds the patch, `staging` handles checkpoint publication and Inkling 3D export.
- `src/concolic/` — `MAP-Elites` cliff explorer and `sham_c1/` (`active_deltas`, placement controls, emission, and deployed-`bf16` checks). `category_v2/slot_fit/{fit,assemble}` handles individual fits and obligation assembly.
- `tensor_vm` — Compatibility re-export of [`portia-tensor-vm`](../portia-tensor-vm/AGENTS.md); make VM, table, and parity changes in that crate.
- `wire`, `error`, `model_identity` — Compatibility re-exports from [`portia-arch`](../portia-arch/AGENTS.md) (`WireCartridgeManifest<K>`, `WireSlotEntryJson`, `V2CompilerError`, `inspect_cartridge`, and `shard_hash`).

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

`export_safetensors/pin_intent.rs` maps the manifest clipboard onto head groups in a stock Qwen3.5 DeltaNet layer and composes the result with the other checkpoint edits.

- `cartridge_compile/input_specs/margin_assist.rs` resolves a measured one-token assist into consecutive physical obligations before capture hydration is consumed. It requires per-site direction, native margin, commitment, and upstream mount evidence.

`export_safetensors/qwen/certified.rs` verifies each audited native or widened BF16 gate, up and down triplet in the staged checkpoint before publication. Certified exports require the full measured bank set and reject additional export-only edits.

Static placement candidates use `export_safetensors/receipt/placement/` to verify the exact manifest and checkpoint against a pinned operator result. The verifier recalculates the registered static SQL writer's held-out mode repairs, bilateral gains, background and ablation gates on the original and COUNT projections. `--placement-diagnostic` enables export to collect this evidence. Read the typed `placement_custody` in the export receipt to distinguish supervised release from a diagnostic checkpoint.

Category gate inputs can select obligation-scoped positive/negative sidecar matrices and a checked subset of sibling IDs. Missing halves, duplicate IDs and mismatched layers fail before solving.

- `cartridge_compile/gpu_fit/` binds numerical stage requests and physical evidence rows to the native circuit allocation. Python returns keyed tensors and measurements. Rust owns the executable.
`export_safetensors/pin_intent.rs` lowers checked lexical events into grouped DeltaNet heads and verifies source/staged checkpoint vocabulary and norm operands. Its stock oracle is `pin_intent_stock_hf_export_latches_independently_until_discharge_or_close`.
