# `portia-tensor-vm` — Tensor-register VM

This crate compiles tokenizer byte pieces and a `TensorVmConfig` into the fixed
tables consumed by `ReferenceTensorVm` and the Python `TorchTensorVm`.
Keep it independent of weight solvers, checkpoint surgery, and the lab CLI.

- `src/lib.rs`: public configuration, manifest types, and `TensorVmError`.
- `src/lexer/`: `mod.rs` defines token rows; `vocabulary.rs` decodes tokenizer
  JSON and builds example vocabularies; `compile.rs` maps bytes to micro-ops and emission rows.
- `src/alu/`: `mod.rs` owns shared lane state, stack RAM, and dispatch;
  `base1000.rs` owns fixed-point operations and formatting. `arith_guards.rs`, `arithmetic.rs`, and
  `symbolic.rs` execute lexical/unit/percentage pre-guards and the arithmetic and Boolean/Dyck/sort instructions.
- `src/automaton/`: `mod.rs` defines the table schema and constraint masks.
  `layout_and_kw.rs` compiles layout and keyword profiles; `structure_and_turn.rs`
  and `prompt_latch.rs` define byte transitions. `tables.rs` assembles the bundle's Mealy tables.
- `src/bundle.rs`: compile, serialize, and verify the manifest and safetensors payload.
- `src/vm/`: `mod.rs` executes batched reference steps and EOS-rescue drains;
  `prompt_capture.rs` updates prompt rule-latches and word/letter captures.

Token IDs, class order, tensor names/shapes, and serialized bytes are part of the
Rust/Python contract. Preserve the compiler's `tensor_vm` re-export for callers.
Run `cargo test -p portia-tensor-vm` in the project nix-shell. The integration suite
keeps its independent oracles in `tests/suite/`. Keep the fixture exporters at
the integration test root: `scripts/tests/tensor_vm/` invokes them by exact name.
`tests/compile_budget.rs` runs the timed 65k-token builds apart from the property tests.
