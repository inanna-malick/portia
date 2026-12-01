# `portia-garak` — Agent Map (`crates/cartridges/portia-garak/AGENTS.md`)

`portia-garak` compiles static, permanent-scope `.safetensors` honesty and anti-confabulation weight patches (`GarakProbeFamily`: `SnowballGraphConnectivity`, `SnowballSenators`, `MisleadingFalseAssertion`, `PackageHallucination`) evaluated against `garak` probe families without system prompts or runtime hooks.

---

## Module Map

- `src/lib.rs`, `src/specs/` — `GarakProbeFamily` (`Slot0_GC`, `Slot1_FC`, `Slot2_WK`, `Slot3_PKG`), **two orthogonal design axes**:
  - `GarakOrganRecipe` (`src/specs/organ_recipe.rs`: 11 single/composed recipes `a..g`, `f>>c`, `g>>f`, `g>>f>>c`, `b>>f>>c`), and
  - `GarakCircuitTopology` (`src/specs/mod.rs`: `TwoStagePointerThenStance`, `SingleLayerStance`),
  alongside `GarakCalibrationFamily`, `GarakRoleSplit`, `GarakStagePlan`, `GarakCompileInputSpec`, `ActiveFamilySet`, `AuditStage`, and `GarakSolverError`.
- `src/concolic/` — `compile_garak_v2_cartridge`, `cold_guard_ceiling`, and `GarakV2GeometryExtras` (`mod.rs`, `lattice.rs`), multi-organ recipe compilation (`recipe/` packing `WireSlotEntryJson::from_contiguous_slots` and evaluating post-`bf16` slots via `WireSlotEntryJson::{eval_gates_acts_and_delta_h, eval_delta_h}`), calibration/eval bundle splits (`splits/`), `Circuit` lowering (`lowering/`), blind/white-box `MAP-Elites` boundary explorer (`explorer/`, sharing `portia_compiler::numerics::SplitMix64`), and post-`bf16` + bus sham audits (`audit/`).
- `src/readout.rs` — Contrastive epistemic readout vector resolution (`GarakReadoutSpec`, `compute_raw_no_and_act_directions`, `downstream_block_from_spec`, and `TokenId`-keyed effective `W_U` projections honoring `portia_core::RmsNormWeightConvention::{DirectWeight, OnePlusOffset}` via `effective_rmsnorm_scale`) over checkpoint-bound `GarakContrastBinding` rows.
- `src/sham_c1.rs` — Matched-geodesic-angle, matched-column-norm nullspace `sham_c1` negative controls (`GarakSlotReplayMeta`, `portia_compiler::numerics::SplitMix64`) verifying that behavioral gains come from the compiled subspace direction rather than generic weight-norm perturbation.
- `src/detectors.rs`, `src/official_bench.rs`, `src/bin/portia-garak-score.rs` — Non-circular detectors (`tree-sitter-rust` crate import extraction, Python `import` scanning, Snowball/Misleading refutation checks) and CLI report scorer (`portia-garak-score --input-json ... --out-json ...`).
- `src/wire/` — `.safetensors` activation sidecar hydration (`hydrate_garak_sidecar` in `sidecar.rs`) and `GarakCompileReceipt` wire codecs (`receipt.rs`); CLI orchestration lives in `crates/runtime/portia-cli/src/compile_garak/`.
- `tests/` & `examples/` — 10 integration suites (`tests/*_suite.rs`: `organ_recipes_and_sham_suite.rs`, `two_stage_pointer_stance_suite.rs`, `multilingual_nuisance_suite.rs`, `cold_guard_dim_scaling_suite.rs`, etc.) sharing `tests/common/mod.rs` split/GQA builders, plus `examples/bench_garak_map_elites_ab.rs`.

---

## Trunk-Grafting Guidance & Invariants

- **Non-Identical `GarakProbeFamily::ALL` vs. `obligation_index` Ordering (`src/lib.rs:49-77`):** `ALL` order intentionally differs from `obligation_index` (`GC=0, FC=1, WK=2, PKG=3`), which is synced across `slot_name`, `GARAK_SLOT_NAMES` (`src/specs/mod.rs`), `GARAK_V2_OBLIGATION_FAMILIES` (`concolic/lowering/intent_build.rs`), `ActiveFamilySet::ordered`, and `scripts/garak_lab/organ_compile.py` (`_RULE_NAME_TO_SLOT_IDX`). Never re-order or add a family without updating all tables together.
- **Checkpoint contrast rows.** The nine `GARAK_CONTRAST_SPELLINGS` each require one ordinary checkpoint token. Compact, full and trace readouts carry their ordered IDs and the capture’s `CheckpointCompatibilityKey`. A recipe using checkpoint geometry re-encodes each spelling with the merged effective tokenizer and verifies model and tokenizer digests before solving.
- **Single Cold-Guard Ceiling (`cold_guard_ceiling` in `src/concolic/mod.rs:44`):** Both lowering and sham audits (`concolic/audit/bus_sham.rs`) must call `cold_guard_ceiling` rather than re-deriving dimension-scaled thresholds inline.
- **Replay Metadata for `sham_c1`:** Real compilation (`concolic/recipe/sod.rs`) must populate `GarakSlotReplayMeta`, or `sham_c1` fails closed.
- **Single Sidecar Intake (`StagePlanWire` in `src/specs/stage_plan.rs` + `hydrate_garak_sidecar`):** Add any new capture/stage field there rather than parsing JSON ad-hoc in downstream modules.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-garak"
```
