# `portia-tensor-vm` — Tensor-register VM

This crate compiles tokenizer byte pieces and a `TensorVmConfig` into the fixed
tables consumed by `ReferenceTensorVm` and the Python `TorchTensorVm`.
The in-weight backend lowers native head payloads through safetensors-surgeon. The crate remains independent of weight solvers and the lab CLI.

- `src/lib.rs`: public configuration, manifest types, and `TensorVmError`.
- `src/lexer/`: `mod.rs` defines token rows; `vocabulary.rs` uses the validated effective checkpoint tokenizer (including the sibling decoder) to decode tokenizer
  JSON and builds example vocabularies; `compile.rs` maps bytes to micro-ops and emission rows.
- `src/alu/`: `mod.rs` owns shared lane state, stack RAM, and dispatch;
  `base1000.rs` owns fixed-point operations and formatting. `arith_guards.rs`, `arithmetic.rs`, and
  `symbolic.rs` execute lexical/unit/percentage pre-guards and the arithmetic and Boolean/Dyck/sort instructions.
- `src/automaton/`: `mod.rs` defines the table schema and constraint constants;
  `mask_and_rescue.rs` evaluates state-exact `[vocab_size]` masks and EOS-rescue drains.
  `layout_and_kw.rs` compiles layout and keyword profiles; `structure_and_turn.rs`
  and `prompt_latch.rs` define byte transitions. `tables.rs` assembles the bundle's Mealy tables.
- `src/in_weight/` lowers categorical address and value ports into native Qwen3.5 DeltaNet head weights. The stock Hugging Face oracle lives on the real compiler export path in `portia-compiler::export_safetensors::tests` and `safetensors-surgeon/tests/hf_dark_pin.py`.
- `src/bundle.rs`: compile, serialize, and verify the manifest and safetensors payload.
- `src/vm/`: `mod.rs` executes batched reference steps; `decode_guards.rs` builds
  decode masks, EOS-rescue drains, and residual/logit writes; `prompt_capture.rs`
  and `prompt_rules.rs` update prompt word/letter captures and rule-latch hits.

Token IDs, class order, tensor names/shapes, and serialized bytes are part of the
Rust/Python contract. Preserve the compiler's `tensor_vm` re-export for callers.
Run `cargo test -p portia-tensor-vm` in the project nix-shell. The integration suite
keeps its independent oracles in `tests/suite/`. Keep the fixture exporters at
the integration test root: `scripts/tests/tensor_vm/` invokes them by exact name.
`tests/compile_budget.rs` runs the timed 65k-token builds apart from the property tests.

The native lexical receiver streams every effective BF16 embedding row. It resolves a positive homogeneous reference and signed read/write projections at the real first-layer input RMSNorm. The native card parks dormant keys at the last, unqueried address, calibrates each read channel against its checkpoint gain, and checks staged operand and tokenizer identity. The stock oracle compares tied BF16 logits, FP32-cloned cache drift after 1,000 cached and chunked holds, and stock greedy token recovery.

`in_weight/semantic.rs` independently checks fitted write/state/read/rail controls against BF16 post-input-RMSNorm pairs, split IDs and the observed frame, before the native heads consume the returned directions. The native value code duplicates a signed one-hot pair in private ballast channels. Positive and negative symbols permute the same code at equal magnitude. Bounded BF16 write-amplitude error and 1,000-step state drift are measured separately. The two output channels share the checkpoint-rounded gate `32 * read - rail`, and certify its signed margin at the actual consumer.

The optional reference teardown installs one additional private head at the last native DeltaNet layer after the registered interior consumers. It reads the positive compensated reference using the measured stock gain and emits its opposite residual. BF16 readout drift is measured on the complete corrected checkpoint.
