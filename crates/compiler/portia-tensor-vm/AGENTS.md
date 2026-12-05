# portia-tensor-vm

This crate compiles fixed BPE token, arithmetic, stack and Mealy constraint tables into `.safetensors` bundles and steps a batched reference VM for runtime workers. Public types and `TensorVmError` are exported by `src/lib.rs`. Native Qwen3.5 recurrent register heads live in [portia-compiler](../portia-compiler/AGENTS.md).

## Token-table bundles

- Start with `TensorVmConfig` and `compile_tensor_vm_from_tokenizer_json` in `src/bundle.rs`. Use `compile_tensor_vm_bundle` when the caller already holds vocabulary entries. `TensorVmBundle::save_to_dir` writes `manifest.json` and `tables.safetensors`. `load_from_dir` checks the schema version and verifies the payload against the manifest.
- `src/lexer/vocabulary.rs` reads the effective tokenizer. `lexer/compile.rs` maps the actual byte pieces to token-indexed instructions and emission rows. Keep token IDs, table names, dimensions and column order in sync with the worker.
- `src/alu/` implements the reference arithmetic, Boolean, Dyck and sequence-sort operations. `src/automaton/` builds the Mealy layout, keyword and prompt-latch tables. `src/vm/` steps `ReferenceTensorVm`, applies the decode mask and executes EOS recovery. The Python counterpart is `worker_common.tensor_vm.TorchTensorVm`.
- The operator command is `portia-wsm compile-tensor-vm`. Its CLI adapter lives in `crates/worlds/portia-wsm/src/wsm_cli/tensor_vm.rs`.

## Verification

`tests/tensor_vm_proptest_suite.rs` exercises the token tables and reference VM. The Python parity suites in `scripts/tests/tensor_vm/` invoke named fixture exporters from this Rust test target. `tests/compile_budget.rs` measures compilation with a large vocabulary.

```bash
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-tensor-vm --test tensor_vm_proptest_suite'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-tensor-vm --test compile_budget'
```
