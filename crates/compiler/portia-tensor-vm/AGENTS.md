# portia-tensor-vm

This crate has two consumers. A worker loads fixed token tables into a batched VM. The physical cartridge compiler uses `in_weight` to construct native Qwen3.5 register heads. Public types and `TensorVmError` are exported by `src/lib.rs`.

## Token-table bundles

- Start with `TensorVmConfig` and `compile_tensor_vm_from_tokenizer_json` in `src/bundle.rs`. Use `compile_tensor_vm_bundle` when the caller already holds vocabulary entries. `TensorVmBundle::save_to_dir` writes `manifest.json` and `tables.safetensors`. `load_from_dir` checks the schema version and verifies the payload against the manifest.
- `src/lexer/vocabulary.rs` reads the effective tokenizer. `lexer/compile.rs` maps the actual byte pieces to token-indexed instructions and emission rows. Keep token IDs, table names, dimensions and column order in sync with the worker.
- `src/alu/` implements the reference arithmetic, Boolean, Dyck and sequence-sort operations. `src/automaton/` builds the Mealy layout, keyword and prompt-latch tables. `src/vm/` steps `ReferenceTensorVm`, applies the decode mask and executes EOS recovery. The Python counterpart is `worker_common.tensor_vm.TorchTensorVm`.
- The existing operator command is `portia-wsm compile-tensor-vm`. Its options are defined in `crates/worlds/portia-wsm/src/wsm_cli/mod.rs`.

## Native register heads

`src/in_weight/mod.rs` exposes `RamHeadWeights`. Construct it with the checkpoint's `Qwen35GeometryWitness`; its `pin_intent`, `teardown_rail` and `into_payload` methods create the value/state controls and the `Qwen35DeltaPayload` consumed by `safetensors-surgeon`. Physical placement, fitting, export and publication belong to `portia-compiler`.

`src/in_weight/ports.rs` binds a `LexicalReceiver` to the checkpoint's actual embedding and normalization data, or to measured consumer captures. `in_weight/semantic.rs::certify_semantic_controls` verifies fitted controls against post-normalization measurements and independent folds. Preserve both polarities of each register port and the distinction between producer and consumer measurement sites.

## Verification

`tests/tensor_vm_proptest_suite.rs` exercises the token tables and reference VM. The Python parity suites in `scripts/tests/tensor_vm/` invoke named fixture exporters from this Rust test target. `tests/compile_budget.rs` measures compilation with a large vocabulary. Native clipboard forward tests run through the compiler's checkpoint exporter and the generated `safetensors-surgeon/tests/hf_dark_pin.py` fixture.

```bash
nix-shell --run 'CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p portia-tensor-vm --test tensor_vm_proptest_suite'
nix-shell --run 'CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p portia-tensor-vm --test compile_budget'
```
