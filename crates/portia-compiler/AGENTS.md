# `portia-compiler` — Agent Map (`crates/portia-compiler/AGENTS.md`)

> **STOP — Read Before Editing Solver Parameters or Weight Math:**
> Do **not** do exploratory weight-space research or blind scalar knob-tweaking (`gate_target`, `theta_rad`, `gamma`) inside this Rust crate. Per root [`AGENTS.md`](../../AGENTS.md) (`Weight-Space Autoresearch Loop`), all exploratory ML, visual `.png` circuit inspection (`Patchscopes`, `AtP*`, `DLA`, 24-layer cohomology curves, `Gated-DeltaNet` scope), and rapid Fisher `G_pair` / spherical sub-cone / `L15 -> L22` dark-ribbon compilation live in Python (`scripts/portia_mech_interp_workbench.py` & `scripts/mech_interp/`), which emits `WireCartridgeManifestJson` directly. Only port a mechanism into Rust once Python X-rays and held-out evaluations have proven it works.

`portia-compiler` is Portia's pure-Rust weight-space linker, `WireCartridgeManifestJson` validator, `.safetensors` exporter bridge, and production solver (`faer` + `clarabel`). It lowers activation captures (`CompileCartridgeInputSpec` JSON + `.safetensors` matrix sidecars) and declarative `ir::Circuit` programs into `bf16` `SwiGLU`, `DeltaNet`, and `GQA` weight patches verified by post-`bf16` bisimulation.

---

## Module Map (`Define -> Measure -> Solve -> Link -> Verify`)

- `src/ir/` — Declarative circuit DSL:
  - `mod.rs`, `organ.rs`, `scope_types.rs` — `Circuit` (`then` / `>>`, `all` / `|`, `inhibits` / `&`, `subcone_union`, `mounted_on`), `HostSpan` (`HostSpan::to_span_cartridge`), 6-variant `Organ` (`ResidualRotation`, `SubmergedPointer`, `EpistemicStamp`, `EpistemicRead`, `DeltaNetControl`, `ReflexGateClamp`), `Locus`, `Axis`, `KeySpanLocus`.
  - `scale_recipe.rs` — Multi-scale `SharedEpistemicCore + ModelScaleTier` (`Sub1B`, `Mid2B`, `Mid4B`, `Large9BPlus`) declarative `Circuit` recipe with `EpistemicRuleTag` wire identities, per-tier `ScaleTierOverlay` activation targets and lexical starter contrasts (`DarkRibbonBridgePlan` `10` wires, binary `EyelidDisposition` `GqaHabitGateUnblendPlan`, `ModeWideRouterPlan`, `SentencePeriodDiodePlan`, `PayloadSpanDiodePlan`; `readonly_plan_step0_diode` and `plan_abstain_refusal_step0` mounted strictly on `Sub1B`/`Mid2B` and graduated off on `Mid4B+`, with zero `payload_abstain_refusal_step0` forcing), and compact `< 32 KB` `LoweredSqlCircuitPlan` JSON exporter (`emit_sql_circuit_plan_from_capture_json`, omitting the dense `unit_axis` `Circuit` tree on the wire while validating `circuit.capture_plan()`) consumed by PyTorch/CUDA tensor backends. Period and payload readouts record distinct per-row empirical competitors (`competitor_by_row`) and the structured result grammar owns result termination.
  - `handles/`, `bus/`, `gqa/`, `regalloc/`, `capture_plan.rs` — Symbol tables, epistemic bus plans, and `so(d)` slot register allocation (`allocate_neural_registers`).
- `src/numerics/` — Linear algebra & checkpoint geometry:
  - `mod.rs`, `subspace.rs`, `sod.rs`, `stratify.rs` — `StateMatrix`, `OrthonormalSubspace` (`faer` SVD), `SubmergedFiberFrame` (`SO(d)` chordal rotation `rotate_chordal_submerged` + 1-ULP `bf16` nullspace polish `quantize_and_polish_bf16_nullspace`), and class-balanced prototype compression (`stratify.rs`).
  - `activation_sidecar.rs` — Zero-copy `memmap2` `.safetensors` reader and `256 KiB` `BufWriter` streaming `F64` row-matrix writer (`write_f64_row_matrices_sidecar`, avoiding `O(N * d)` intermediate copies on `9B` harvests).
  - `checkpoint/` — HuggingFace `.safetensors` shard discovery, `Qwen35CheckpointConfig`, `wu_top_k = 96` top singular subspace, `RMSNorm` `1 + w` scaling, raw `target_post_attention_layernorm_weight` extraction, and `extract_compiler_weight_geometry_from_checkpoint`.
  - `eval/` — Exact Rust reference evaluators for `Qwen35GatedDeltaNetLayer` and `Qwen35GqaEvalBlock` (with partial RoPE).
- `src/discovery/` — Contextual-secant anti-echo suppressor (`discover_and_project_anti_echo`), `gqa_bus` codebook pullback, and `epistemic` 4-axis projections.
- `src/solvers/` — Conic interior-point & analytic solvers (`V2SolverConfig`):
  - `conic/` — `Clarabel` quadratic/second-order cone solver (`qp.rs`), two-sided active-set KKT cutting-plane loop (`active_set.rs`), row-space `w = Uz` subspace reduction (`subspace.rs`), and class-balanced row budgets (`scale.rs`).
  - `swiglu/` — Coupled 2-slot `SwiGLU` Stiefel pairs (`compile_coupled_ternary_pair` in `ternary.rs`, `separable.rs`, `polarity.rs`) and `pub(crate)` **two-tier same-mode sub-cone solver (`sibling_subcones.rs`)** invoked via `V2SolverConfig::same_mode_sibling_rows` so co-mounted unimodal diodes on `OrientTrunk` (`R0..R10`) reverse-bias disjoint sibling rules (`neg_bound = g_neg_ceiling - bf16_neg_pad`, preventing `-1.28` `SiLU`-trough cancellation and `> pi/2` double-firing).
  - `deltanet/`, `mlp/` — `DeltaNet` decay/write-shield gate scrubbers and `ReflexGateClamp` (`control.rs`, `audit.rs`).
- `src/phase_mmu/` — 4-color `ASID` phase MMU packing disjoint runtime banks into minimal physical slots.
- `src/lowering/` — `CaptureRegistry`, Lie-algebra `so(d)` coalescer (`extract/`), post-`bf16` organ audits (`audit/`), and live linker entrypoints **`compile_circuit`** (`lowering/mod.rs:310`, used by `cartridge_compile`) and **`compile_scoped_circuit`** (`lowering/mod.rs:320`, used by `portia-garak`), plus `compile_circuit_staged`.
- `src/cartridge_compile/` — End-to-end JSON cartridge compilation (`compile_cartridge`, `compile_cartridge_command`, `compile_cartridge_for_tables`, and `pipeline::compile_cartridge_pipeline` over `CompileCartridgeInputSpec`):
  - `input_specs/`, `prepare/` — Input DTOs, `sidecar_hydration.rs` (`memmap2` + IEEE-754 bit-exact matrix digest), and obligation preparation.
  - `elaborate/` — Lowers `PipeSlotObligationSpec`s into `Circuit` (`OrientTrunk` unimodal sub-cones, `ModePlan`, `ModePayload`).
  - `bisimulation/` — Post-`bf16` forward verification (`verify_wire_cartridge_bisimulation`, `decoded_mode_matches`, `coverage.rs`).
  - `tests/` -- 8 in-module unit suites (`bisimulation.rs`, `mode_union.rs`, `multiscale.rs`, `pipeline.rs`, `prepare_and_geometry.rs`, `scale.rs`, etc.), complemented by 19 integration suites in `crates/portia-compiler/tests/*_suite.rs` and `examples/compiler_dyno.rs`.
- `src/inkling/` -- Pure-Rust (`faer` `fp64`) `thinkingmachines/Inkling-2-Mini` (`Inkling2Loop`) compiler suite (`5` files):
  - `mod.rs` -- `InklingCheckpointConfig` (`moe_intermediate_size = 1152` default), `EMPIRICAL_OUTLIER_COORDS`, `InklingCompilerError`, full-rank (`rtol = 1e-12`) SVD row-space helpers, and `InklingCheckpointExportPlan` / `InklingWidenedExpertSpec` DTOs for `safetensors-surgeon`.
  - `jacobian.rs` -- `softcapped_swiglu` (`gate_cap = 4.0`, `up_cap = 25.0`), `unweighted_rms_jacobian` (`J = r * (I - (1/d) y y^T)`), two-channel `block_attn_res_jacobian` (`J_total = J_value + J_routing_tag`), `coda_h_final_cotangent` (`30 * tanh(z / 30)` `sech^2`), and `compute_coda_l23_readout_target` (joint nullspace of `protected_queries` + `EMPIRICAL_OUTLIER_COORDS`, 4-tap `ShortConv` `(1 + w_conv[:, 3]) / sqrt(5)` precompensation, and 3-token wake lag profile).
  - `router_and_diode.rs` -- Post-sigmoid `Inkling2LoopTopKRouter` compiler (`b_{128+k} < b_(8) - eps_bg`, rejecting `-8.0` pre-activation biases via `DeadlockedRouterBiasError`, `0.0%` background top-8 leak) and full-rank (`rtol = 1e-12`, zero rank-384 truncation) shrinkage-Fisher `SoftcappedSwiGLU` Zener diode solver (`split_spherical_subcones` + Leave-Group-Out CV `Gate1SlotDiagnostics`).
  - `vocab_isa.rs` -- `verify_exo_isa_in_bounds` (`12` cloned `ExoChannel`s + native `Python` + `2` cloned `ExoRoleEnvelope`s `< 200_058`, rejecting `200_054` `TOK_IMAGE_PLACEHOLDER`), `probe_h_final_channel_separability`, `compile_exo_isa_vocab_patches` (`15` patches: `Fold` embed donor `200004` / unembed donor `200057`, `0.35` normalized semantic tool-name contrast prior, and `conserve_joint_mass` across `{200049, 200057}`), and zero-resize `patch_inkling_tokenizer_files` (`RewrittenTokenizerMap`).
  - `recipe.rs` -- Two-tier `Exo` manifest builder (`compile_inkling_two_tier_exo_manifest`: laminar `W_0` `OrientTrunk` with `0` `OrientTrunk` MLP slots + `layers.23` `ExoPayload:<op>` Zener-diode / post-sigmoid-router banks) and `build_inkling_export_plan`.
- `src/wire/`, `src/error.rs`, `src/export_safetensors/`, `src/concolic/`, `src/model_identity/` -- `WireCartridgeManifestJson` & site-aware `WireSiteCartridgeManifestJson` (supporting both `"23"` and `"17@2"` `SiteMap` keys, `"ExoRole:<stance>"` banks, `vocab_patches: Vec<WireVocabChannelPatchJson>`, `softcapped_swiglu: Option<WireSoftcapSpec>`, vocab-only `widened_slots == 0` validation, and `pass_scale: [f32; 3]` (`DEFAULT_PASS_SCALE = [1.0, 1.0, 1.0]`), `router_weights`, `router_biases`, `post_conv_calibrated` on `WireSlotEntryJson`), `LayerMap`, `WireBisimulationReceipt`, `V2CompilerError`, `inspect_hf_config` + `safetensors-surgeon` exporter, `MAP-Elites` cliff explorer, and `WorkerLaunchOptions` / Python interpreter / `RuntimeProvenance` resolution (`Qwen/Qwen3.5-*` and `thinkingmachines/Inkling-2-Mini` / `inkling2_loop`).

---

## Trunk-Grafting Guidance & Invariants

- **Threading a New `Organ` Requires 6 Coordinated Sites:** `Organ` + `required_slot_span` (`src/ir/organ.rs`) -> `allocate_neural_registers_with_kv_groups` (`src/ir/regalloc/mod.rs`) -> `compile_groups_parallel` (`src/lowering/mod.rs`) -> `PendingOrganAudit` (`src/lowering/audit/organ.rs`) -> receipt fields & `compute_acceptance` (`src/wire/mod.rs`, `src/wire/receipt.rs`) -> `bisimulation/coverage.rs`. Skipping the audit/receipt leg silently omits the organ from acceptance checks.
- **Extend Sub-Cone / Polarity Behavior via `V2SolverConfig`:** `sibling_subcones` and `separable` are `pub(crate)`; callers configure sibling suppression through `V2SolverConfig::same_mode_sibling_rows` and gate/band fields on `V2SolverConfig::default()` (`src/solvers/mod.rs`), never hardcoded magic numbers or parallel solver files.
- **Stratum & Mode Coupling:** `elaborate/on_cursor.rs` encodes rule strata at `STRATUM_POS_RULE_BASE = 200` vs. sibling strata `100 + 1 + mode` (supports `< 100` rules), and `CompileSessionMutability::READ_ONLY_MODES` (`src/cartridge_compile/mod.rs`) must move in lockstep with `portia_core::Mode::ALL`.
- **Load-Bearing Module Re-Exports:** Downstream crates (`portia-garak`, `portia-nursery`, `portia-lab`) import `wire_layer`, `clarabel_ternary`, `safetensors_io`, and `deltanet_scrub` (pinned by `mod downstream_api_witness` in `src/lib.rs`).

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-compiler"
```
