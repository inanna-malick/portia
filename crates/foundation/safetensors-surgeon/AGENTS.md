# safetensors-surgeon

Use this library to edit a single-file or indexed, sharded Hugging Face checkpoint. `CheckpointPatchPlan` names the tensor edits. `apply_checkpoint_patch` validates the source, streams the output shards and returns a `PatchReceipt` containing tensor byte counts, shard dispositions and SHA-256 digests. Source files and their symlink targets must remain immutable while mapped.

## Choose a plan

| Edit | Entry point |
| --- | --- |
| Widen SwiGLU or replace native slots | `MlpWidenPlan::into_patch_plan` and `NativeMlpSlotReplacePlan::into_patch_plan` lower gate/up rows together with down columns. Use `NativeMlpSlotReplacePlan::apply_before_widen` when replacing existing slots and appending new ones to the same tensors. See `src/lib.rs` and `src/plan.rs`. |
| Add Qwen3.5 attention heads or compose attention and MLP edits | `src/plan/hybrid/layout.rs::Qwen35GeometryWitness::read` measures the checkpoint configuration. `Qwen35HybridWidenPlan::into_patch_plan` checks the shard headers and layer schedule. A DeltaNet key head adds its original value-head group. A GQA KV head adds its original query-head group. `append_attention_to` composes the attention edits with an existing plan while checking source shape requirements. |
| Protect input directions during a weight update | `TensorEdit::AddProjectedDense2D` accepts a dense or low-rank source and an orthonormal input basis. `src/projection.rs` validates the basis and projects the update. `compute_post_quant_input_subspace_leak_frob` reads the original and installed values and measures the change on that basis after dtype rounding. |
| Change Inkling experts or token rows | `src/inkling/plan/` lowers `InklingMoEWidenPlan`; `src/inkling/alcove/` lowers `InklingAlcovePatchPlan` into existing experts. Use `detect_inkling_key_layout`, `GateUpPacking` and the checkpoint's actual dtype/layout for packed projections. `src/inkling/mxfp8.rs` owns the 1×32 block codec. `patch_inkling_tokenizer_dir` validates the requested replacement IDs and updates tokenizer files together. |
| Open tokenizer or tensor metadata | `src/read.rs` resolves the shard owning a tensor and validates checkpoint headers. `src/read/tokenizer.rs` reads and validates the effective tokenizer, including sibling decoder metadata. `read_checkpoint_tensor_f64` materializes a full selected tensor for inspection. |

## Implement or publish an edit

Add each new `TensorEdit` to both `src/tensor/validation.rs` and `src/tensor/stream.rs`. Validation computes the output shape and byte length used in the safetensors header. The streaming writer must produce exactly those bytes. `CheckpointPatchPlan::insert_edit` rejects duplicate tensor targets. Represent large constant bands with the existing streaming fills.

`src/checkpoint.rs` coordinates shard ownership, headers, auxiliary files and config updates. The writer uses 8 MiB input mappings and a 1 MiB output buffer, excluding edit payloads and metadata. Use `stage_checkpoint_patch_no_clobber` when a caller must add metadata or verify the complete checkpoint before the destination becomes visible. `StagedCheckpointPublication::verify_open_fds_and_reload_headers` checks the staged shards; `publish_no_clobber` commits the directory.

## Verification

`tests/hybrid.rs` checks layer layouts, dtype conversions and rollback. `tests/operations.rs` exercises tensor edits, `tests/inkling.rs` covers expert formats and tokenizer edits, and `tests/memory.rs` checks the streaming memory bound. `tests/hf_qwen35.rs` drives the local stock Hugging Face reload test. The compiler's native register and shutter tests also consume the synthetic stock fixtures in `tests/hf_dark_pin.py` and `tests/shutter.py`.

```bash
nix-shell --run 'CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p safetensors-surgeon --test hybrid --test checkpoints --test operations'
nix-shell --run 'CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p safetensors-surgeon --test inkling --test memory'
```
