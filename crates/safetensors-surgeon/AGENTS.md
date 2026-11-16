# `safetensors-surgeon` — Agent Map (`crates/safetensors-surgeon/AGENTS.md`)

`safetensors-surgeon` is a bounded-memory Rust library (`#![deny(unsafe_op_in_unsafe_fn)]`, `#![warn(clippy::undocumented_unsafe_blocks)]`) for reading, widening (`M -> M + K` SwiGLU MLP slots), and patching single-file (`model.safetensors`) or sharded (`model.safetensors.index.json`) HuggingFace `.safetensors` checkpoints (`BF16`, `F16`, `F32`) without PyTorch.

---

## Public Surface (`src/lib.rs`)

- **Declarative Patch Plans:**
  - `CheckpointPatchPlan` (`insert_edit` in `src/lib.rs` fails closed with `SurgeonError::DuplicateTensorTarget` on duplicate tensor names), `TensorEdit` (`AddDense2D`, `AppendRows2D`, `AppendCols2D`), `RowFill`, `ColFill`, `OutputStrategy` (`CopyUnmodifiedShards`, `HardlinkUnmodifiedShards`), and `ConfigIntermediateSizeUpdate`.
- **High-Level MLP Widening (`MlpWidenPlan`):**
  - `MlpWidenPlan`, `LayerMlpAppendSpec` (`gate_rows`, `up_rows`, `down_cols`), and `MlpWideningScope` (`UniformAllLayers` vs. `TargetLayersOnly`), lowered via `MlpWidenPlan::into_patch_plan()` (`src/plan.rs`) and consumed by `portia-compiler::export_safetensors`.
- **Execution & Receipts:**
  - `apply_checkpoint_patch(input_dir, output_dir, &plan) -> Result<PatchReceipt, SurgeonError>` returning `PatchReceipt`, `CheckpointTopology` (`SingleFile`, `ShardedIndex`), `ShardReceipt` (with per-shard SHA-256 and signed `byte_delta`), and `ShardDisposition`.
  - `read_checkpoint_tensor_f64` (`src/read.rs`) for full-tensor `f64` inspection.

---

## Internal Module Map

- `src/plan.rs` — Lowers `MlpWidenPlan` into a validated `CheckpointPatchPlan` (overflow-checked dimensions, per-layer bounds, finite-value checks, and `config.json` `intermediate_size` update rules).
- `src/read.rs` — Checkpoint topology discovery (`SingleFile` vs. `ShardedIndex`), path-traversal and duplicate-shard guards, 13-file `AUXILIARIES` copy allowlist (including `tokenizer.json`, `config.json`, and `portia_model_provenance.json`), and `read_checkpoint_tensor_f64`.
- `src/mmap.rs` — Bounded `8 MiB` windowed `memmap2` reader (`100 MiB` header cap; every `unsafe` mapping block documents its immutable-file precondition).
- `src/tensor.rs` — Two-phase tensor validation (`tensor::validate` computes exact output shape and byte length for `data_offsets`) and `64 KiB`-chunked `bf16` / `f16` / `f32` payload writer (`tensor::write`, re-decoding encoded floats to reject target-dtype rounding to `±inf`).
- `src/checkpoint.rs` — `weight_map` vs. on-disk shard ownership verification, header repacking & alignment (`100 MiB` header cap), dual top-level / `text_config.intermediate_size` `config.json` patching, and absent-vs-empty output directory orchestration.
- `src/output.rs` — `1 MiB` `BufWriter` shard streaming with live SHA-256 hashing, `CrossesDevices` (`EXDEV`) hardlink-to-copy fallback, and staged temp-dir atomic rename/rollback publishing.
- `tests/` — `tests/checkpoints.rs` (single/sharded/VLM layouts, rollback, auxiliaries), `tests/operations.rs` (`256`-case `proptest` algebra), and `tests/memory.rs` (Linux `64 MiB` peak-RSS subprocess gate).

---

## Trunk-Grafting Guidance & Invariants

- **Two-Phase `tensor::validate` <-> `tensor::write` Lockstep (`src/tensor.rs`):** `tensor::validate` determines the exact output shape and byte length written into the `.safetensors` header `data_offsets` before any payload bytes stream. Any new `TensorEdit` variant must update `tensor::validate`, `tensor::write`, and `encoded_finite` together so headers and payloads never desynchronize.
- **Stage-Set & Auxiliary Publishing (`src/read.rs`, `src/output.rs`):** Absent `output_dir` publishes via a single directory rename, whereas an existing empty `output_dir` publishes file-by-file (`config.json` and `model.safetensors.index.json` last) with rollback. Any newly emitted metadata/sidecar file must be registered in `AUXILIARIES` (`src/read.rs`) and the stage set (`src/output.rs`), never copied via an external sidecar script.
- **Memory Bound Scope:** Streaming `apply_checkpoint_patch` stays within an `8 MiB` mmap input window + `1 MiB` `BufWriter` (`tests/memory.rs` enforces `< 64 MiB` RSS), whereas `read_checkpoint_tensor_f64` intentionally materializes the full requested tensor in RAM for offline inspection.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p safetensors-surgeon"
```
