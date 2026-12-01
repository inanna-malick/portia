# `safetensors-surgeon` — Agent Map (`crates/foundation/safetensors-surgeon/AGENTS.md`)

`safetensors-surgeon` is a standalone, bounded-memory Rust library (`#![deny(unsafe_op_in_unsafe_fn)]`, `#![warn(clippy::undocumented_unsafe_blocks)]`) for reading, widening (`2D` `Qwen3.5` SwiGLU slots and `3D` `Inkling-2-Mini` `MXFP8` / `NVFP4` / `BF16` MoE experts), furnishing native dormant MoE alcoves in-place with zero parameter widening (`tensor_byte_delta == 0`), replacing Modula-projected untied vocabulary rows ($S^{d-1}(\sqrt{d}) \times S^{d-1}(1.0)$), and rewriting special-token tokenizers on single-file (`model.safetensors`) or sharded (`model.safetensors.index.json`) HuggingFace `.safetensors` checkpoints without PyTorch.

---

## Public Surface (`src/lib.rs`, `src/inkling/mod.rs`)

- **Declarative Patch Plans & Streaming Tensor Edits:**
  - `CheckpointPatchPlan` (`insert_edit` fails closed with `SurgeonError::DuplicateTensorTarget` on duplicate tensor names), `OutputStrategy` (`CopyUnmodifiedShards`, `ShareUnmodifiedShards`), `ConfigIntermediateSizeUpdate`, and `ConfigNumExpertsUpdate`.
  - `TensorEdit` supports dense or projected updates (including low-rank factors), sparse row/column/vector/expert replacements, native row/column replacement with single-pass widening, raw matrix replacement, and zero/deterministic widening. `tensor/validation.rs` checks shapes and dtypes before `tensor/stream.rs` applies bounded writes; `tensor.rs` owns shared scalar conversion.
- **Qwen3.5 hybrid widening** uses `Qwen35HybridWidenPlan::into_patch_plan(checkpoint_dir)` in `src/plan/hybrid/`. `Qwen35GeometryWitness::read` binds the dense model family, grouped heads, widths, positive RMSNorm epsilon and layer schedule to the source configuration. An `Axis0SpliceBand` describes the original rows before each insertion. `SpliceAxis0Bands` copies any final suffix, preserving the projection and depthwise convolution bands for unchanged heads. `append_attention_to` composes attention edits with native damping and static MLP plans. GQA appends complete per-head query/gate blocks. Per-layer SwiGLU payloads share a uniform physical width so stock Hugging Face can reload the result.
- **2D SwiGLU MLP Widening & Native Slot Replacement (`MlpWidenPlan`, `NativeMlpSlotReplacePlan`):**
  - `MlpWidenPlan` (including `MlpWidenPlan::zero_widen_identity` for `+64` / `+128` uniform zero-padded controls), `LayerMlpAppendSpec`, and `MlpWideningScope` (`UniformAllLayers` vs. `TargetLayersOnly`), lowered via `MlpWidenPlan::into_patch_plan()` (`src/plan.rs`).
  - `NativeMlpSlotReplacePlan` and `LayerNativeMlpReplaceSpec` (`tensor_byte_delta == 0` paired `gate_proj`/`up_proj` `ReplaceRows2D` + `down_proj` `ReplaceCols2D`), lowered via `NativeMlpSlotReplacePlan::into_patch_plan()` (`src/plan.rs`).
- **3D `Inkling-2-Mini` (`Inkling2Loop`) MoE Widening, Dormant Alcove Surgery, Modula Projection, `MXFP8` Codec, & Zero-Resize Tokenizer (`src/inkling/`):**
  - `LayerIndex`, `ExpertIndex` (`< 255`), and `ExoPatchableTokenId` (`< 200_058` and `!= 200_054` `INKLING_IMAGE_TOKEN_ID` enforced at construction and serde boundaries).
  - `quantize_mxfp8_1x32`, `quantize_mxfp8_1x32_into`, `dequantize_mxfp8_1x32`, `encode_f8_e4m3fn`, `decode_f8_e4m3fn`, and `e8m0_to_f32` (`OCP MXFP8` `E4M3` max `448.0`, `1x32` trailing-axis blocks, `E8M0` `2^(scale - 127)`, neutral `scale = 127` / `0x00` on zero blocks).
  - `project_sphere_f64_to_f32`, `project_modula_embed_row` ($S^{d-1}(\sqrt{d})$, `48.0000` at $d = 2304$), `project_modula_unembed_row` ($S^{d-1}(1.0)$), `verify_modula_vocab_patch_norms`, and `VocabRowPatchSpec::new_modula_projected`.
  - `VerifiedQuietAlcove` (`L18.e4`, `L18.e78`, `L20.e33`, `L21.e8`, `L22.e113`, and `L23.{4, 39, 56, 122}`), `L23_LAW7_QUARTET_ALCOVES`, `UPSTREAM_QUIET_ALCOVES`, `InklingAlcovePayload` (`SingleSlot`, `MultiSlice`), `InklingDormantAlcoveSpec` (typed over `LayerIndex` and `ExpertIndex`), `L23AttentionGeodesicPatchSpec` (`CW-2` `L23` `self_attn.{sink_proj, o_proj.gate_proj}` / `TmlRaw` `attn.{attn_sink_proj, gate_attn}` geodesic row replacement across `BF16`/`F16`/`F32` and `MXFP8 1x32`), `AlcoveRouterBiasGate` ($-1.0 < b_e < b_{(8),\text{untouched}} - \varepsilon_{\text{bg}}$), and `InklingAlcovePatchPlan::into_patch_plan(checkpoint_dir)` (`tensor_byte_delta == 0` across `Stacked3D`, `HfSplitFused2D`, and `HfSplitSeparate2D` in `MXFP8` and `BF16`/`F16`/`F32`).
  - `InklingKeyLayout` (`TmlRaw`, `HfConditionalGen`, `HfCausalLm`), `detect_inkling_key_layout`, `GateUpPacking` (`AutoFromCheckpoint`, `ConcatenatedHalves`, `InterleavedPairs`), `VocabRowPatchSpec` (typed over `ExoPatchableTokenId`), `InklingExpertPayload` (`SingleSlotPerExpert`, `MultiSlicePerExpert`), `InklingLayerExpertSpec`, and `InklingMoEWidenPlan::into_patch_plan(checkpoint_dir)` (supporting optional `l23_attention_patch` alongside `128 -> 128 + K` 3D expert widening and vocab-only `added_experts == 0` plans).
  - `patch_inkling_tokenizer_dir(input_dir, output_dir, specs: &[SpecialTokenRewriteSpec]) -> Result<RewrittenSpecialTokens, SurgeonError>` — zero-resize special-token rewriter for `tokenizer.json`, `tokenizer_config.json`, and optional `special_tokens_map.json` (`14` rewritten unused special tokens in the `15`-token Parent-Hub ISA typed over `ExoPatchableTokenId`; rejecting `INKLING_IMAGE_TOKEN_ID = 200_054`, `>= INKLING_UNPADDED_VOCAB_SIZE = 200_058`, collisions, and vocabulary length changes).
- **Execution, Staged Publication (`R2-16`), & Receipts:**
  - `apply_checkpoint_patch(input_dir, output_dir, &plan) -> Result<PatchReceipt, SurgeonError>` returning `PatchReceipt`, `CheckpointTopology`, `ShardReceipt` (per-shard SHA-256 and signed `byte_delta`), and `ShardDisposition`.
  - `stage_checkpoint_patch_no_clobber(input_dir, output_dir, &plan) -> Result<StagedCheckpointPublication, SurgeonError>` staging shards and auxiliaries into `.safetensors-surgeon-stage-*` while rejecting pre-existing `output_dir` with `DestinationAlreadyExists`, verifying open-FD SHA-256 + shard header/JSON reload via `verify_open_fds_and_reload_headers()`, and publishing atomically via Linux `renameat2(..., RENAME_NOREPLACE)` (`publish_no_clobber()`).
  - `discover_checkpoint_shards`, `discover_safetensors_shards`, `validate_shard_filename`, `read_safetensors_header`, `read_safetensors_header_bytes`, `load_checkpoint_headers`, `resolve_checkpoint_tensor_shard`, and `read_checkpoint_tensor_f64` (`src/read.rs`) for validated shard discovery, header-only provenance hashing, and offline `f64` tensor inspection.
  - `read_checkpoint_tokenizer` and `read_checkpoint_tokenizer_value` (`src/read/tokenizer.rs`) load the checkpoint tokenizer and sibling added-token decoder. Omitted match flags inherit checkpoint values. Explicit conflicts are errors. Both paths apply `validate_effective_tokenizer`, also available for remote backend exports, which checks native ID bijection and contiguous added rows. Unchanged tokenizers retain their original bytes on the bytes path.

---

## Internal Module Map (`<= 8` `.rs` Files per Directory)

- `src/plan.rs` — Lowers 2D `MlpWidenPlan` and `NativeMlpSlotReplacePlan` into a validated `CheckpointPatchPlan`.
- `src/plan/hybrid/mod.rs` lowers DeltaNet, GQA, and SwiGLU together. `layout.rs` validates the text geometry, source headers, and mirrored head counts before publication. Its `GroupedQueryHeads` witness binds nonzero query and KV counts with an integral group ratio for checkpoint widening and recipe allocation.
- `src/projection.rs` — Two-pass DGKS right-orthogonal input subspace projection (`project_dense_delta_right_orthogonal_f64`), low-rank right-factor pre-projection, and bounded-memory `compute_post_quant_input_subspace_leak_frob`.
- `src/inkling/mod.rs` — Public surface for `Inkling-2-Mini` `MXFP8` quantization, 3D MoE lowering, zero-widening alcove surgery, Modula hypersphere projection, and tokenizer surgery (`6 <= 8` `.rs` files):
  - `src/inkling/coords.rs` — Standalone validated `LayerIndex`, `ExpertIndex` (`< 255`), and `ExoPatchableTokenId` (`< 200_058` and `!= 200_054`).
  - `src/inkling/alcove/` — Modula hypersphere projections ($S^{d-1}(\sqrt{d}) \times S^{d-1}(1.0)$), `VerifiedQuietAlcove`, `AlcoveRouterBiasGate`, and zero-widening `InklingAlcovePatchPlan` across `Stacked3D` and `HfSplit` (`MXFP8` and `BF16`/`F16`/`F32`).
  - `src/inkling/mxfp8.rs` — Bit-exact `OCP MXFP8` (`F8_E4M3` + `E8M0` `1x32`) encoder and decoder.
  - `src/inkling/plan/` — Header-only discovery and lowering of `InklingMoEWidenPlan` across `TmlRaw` (`w13_weight` / `_scale` / `_amax` with `Interleave(dim=1)` row pairing) and HuggingFace (`.blocks` / `.scales` / `.global_scale` and dense `BF16` / `F16` / `F32`) checkpoints.
  - `src/inkling/tokenizer.rs` — Zero-resize `patch_inkling_tokenizer_dir` with `image_token` (`200_054`) and collision guards.
- `src/read.rs` — Checkpoint topology discovery (`SingleFile` vs. `ShardedIndex`), path-traversal and duplicate-shard guards, 14-file `AUXILIARIES` copy allowlist (including `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `processor_config.json`, `chat_template.jinja`, `config.json`, and `portia_model_provenance.json`), and `read_checkpoint_tensor_f64`.
- `src/mmap.rs` — Bounded `8 MiB` windowed `memmap2` reader (`100 MiB` header cap; every `unsafe` mapping block documents its immutable-file precondition).
- `src/tensor.rs` — Two-phase tensor validation (`tensor::validate` computes exact 1D/2D/3D output shapes, byte lengths, `F8_E4M3` `0x7f`/`0xff` NaN checks, and float rounding finiteness) and `64 KiB`-chunked streaming payload writer (`tensor::write`).
- `src/checkpoint.rs` — `weight_map` vs. on-disk shard ownership verification, header repacking & alignment (`100 MiB` header cap), `config.json` `intermediate_size` and `num_local_experts` / `n_routed_experts` patching, and absent-vs-empty output directory orchestration.
- `src/output.rs` — `1 MiB` `BufWriter` shard streaming with live SHA-256 hashing, `CrossesDevices` (`EXDEV`) digest-verified cross-filesystem blob references, and staged temp-dir atomic rename/rollback publishing.
- `tests/` — `tests/checkpoints.rs` (single/sharded/VLM layouts, rollback, auxiliaries), `tests/operations.rs` (`256`-case 2D `proptest` algebra), `tests/inkling.rs` (`MXFP8` `1x32` roundtrip, 1D/2D/3D streaming `proptest`, sharded `TmlRaw` `NVFP4 + MXFP8` & `HfConditionalGen` forward-oracle suite, and zero-resize tokenizer suite), and `tests/memory.rs` (Linux `64 MiB` peak-RSS subprocess gate including `201,024 x 2,304` `BF16` `ReplaceRows2D` streaming).

---

## Trunk-Grafting Guidance & Invariants

- **Two-Phase `tensor::validate` <-> `tensor::write` Lockstep (`src/tensor.rs`):** `tensor::validate` determines the exact output shape and byte length written into `.safetensors` header `data_offsets` before any payload bytes stream. Any new `TensorEdit` variant must update `tensor::validate` and `tensor::write` together so headers and payloads never desynchronize.
- **Zero-Allocation Dead-Expert Streaming:** Untouched `NVFP4` (`layers.0..19`) and `MXFP8` (`layers.20..23`) padding uses `RawSliceFill::Zeros` and `RawSliceFill::RepeatedByte { byte: 127 }` rather than heap-allocated `Vec<u8>` buffers so `CheckpointPatchPlan` stays small regardless of layer count.
- **Raw `TmlRaw` `w13_weight` Interleaving vs. `gate_up_proj` Concatenation:** `transformers` applies `Interleave(dim=1)` when loading raw `TmlRaw` `w13_weight` tensors (`[gate_0, up_0, gate_1, up_1, ...]`), whereas `gate_up_proj*` stores concatenated halves (`[gate_0..gate_{I-1}, up_0..up_{I-1}]`). `GateUpPacking::AutoFromCheckpoint` selects the matching row layout automatically from the checkpoint tensor key.
- **Memory Bound Scope:** Streaming `apply_checkpoint_patch` stays within an `8 MiB` mmap input window + `1 MiB` `BufWriter` (`tests/memory.rs` enforces `< 64 MiB` RSS even across `926 MiB` `201,024 x 2,304` `BF16` embedding tables), whereas `read_checkpoint_tensor_f64` intentionally materializes the full requested tensor in RAM for offline inspection.

`tests/hybrid.rs` checks raw bytes, both layer prefixes, both shard layouts, dtype conversion, and rollback. `tests/memory.rs` measures Linux child-process RSS across all three floating dtypes. `tests/hf_qwen35.rs` drives the offline PyTorch `Qwen3_5ForCausalLM` reload, prefill, and cached decode oracle in `tests/hf_qwen35.py`. The exact-logit fixture uses 128 → 256 MLP width and checks every logit on CPU. Changing a contracted width can also change the backend’s FP32 accumulation order. The 256 → 384 MLP fixture on PyTorch 2.15.0 CPU exhibited a maximum FP32 prefill difference of 2.98e-7.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p safetensors-surgeon --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p safetensors-surgeon"
```

`tests/hf_dark_pin.py` exercises the compiler-installed native clipboard against stock tied BF16 Qwen3.5, including disarmed vocabulary logits, two independent register readouts, and 1,000-token hold drift.

The shared CPU fixtures in `tests/hf_dark_pin.py` and `tests/shutter.py` build a tiny nonzero tied checkpoint. Source semantic captures use intrinsic lexical variation and ordinary stock forwards. The companion bank capture replays identical end tokens in active and inactive phases against the installed register. Both Rust compiler and CLI tests use these physical hooks.
