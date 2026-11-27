# `portia-tensor-vm` — Tensor-register VM

This crate compiles tokenizer byte pieces and a `TensorVmConfig` into the fixed
tables consumed by `ReferenceTensorVm` and the Python `TorchTensorVm`.
Keep it independent of weight solvers, checkpoint surgery, and the lab CLI.

- `src/lib.rs`: public configuration, manifest types, and `TensorVmError`.
- `src/lexer/`: token-piece decoding, micro-op classification, and digit emission tables.
- `src/alu/`: base-1000 fixed-point math and arithmetic, Boolean, Dyck, and sort stack execution.
- `src/automaton/`: layout, keyword, structural, JSON, and prompt-latch Mealy tables.
- `src/bundle.rs`: compile, serialize, and verify the manifest and safetensors payload.
- `src/vm.rs`: batched reference execution over compiled tables.

Token IDs, class order, tensor names/shapes, and serialized bytes are part of the
Rust/Python contract. Preserve the compiler's `tensor_vm` re-export for callers.
Run `cargo test -p portia-tensor-vm` in the project nix-shell. The integration suite
also exports the reference fixtures used by `scripts/tests/tensor_vm/`.
