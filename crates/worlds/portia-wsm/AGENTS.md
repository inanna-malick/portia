# portia-wsm

`portia-wsm` and `portia-lab wsm` both dispatch `WsmSubcommand` through `execute_wsm_subcommand`. Define CLI arguments in `src/wsm_cli/mod.rs` and put the implementation with the existing command. Category and quantitative worlds come from `portia-worlds-extra`. This crate owns data acquisition, evaluation and custody. Use the compiler's regular fit and export paths to manufacture a cartridge.

## Command map

| Command | Implementation and output |
| --- | --- |
| `export-fit-bank` | `src/wsm_cli/cue_and_fit_bank.rs` exports deterministic `CalibrationFit` twins and reference observations. |
| `harvest` | `src/wsm_cli/harvest_runner.rs` writes a `CategoryV2CompileInputSpec` containing a lowered circuit, fitting evidence and a binding to the measured activation sidecar. `harvest_runner/root_rows.rs` collects same-root observations. `supervision.rs` attaches signed roles, scoped measurements and physical histories to each obligation. |
| `stream` | `src/wsm_cli/epoch_executor.rs` connects the worker to `src/category/stream_epochs/`. `records.rs`, `anchors.rs` and `storage.rs` own the persisted observations, replay anchors and resume checks. A resumed stream must use the recorded renderer and generator configuration. |
| `cue-falsifier` | `src/wsm_cmd/cue_falsifier.rs` aggregates paired onset controls. `src/wsm_cli/cue_and_fit_bank.rs` drives acquisition. |
| `bf16-gate` | `src/wsm_cmd/bf16_gate/` owns live-worker silence, restored-input measurements and physical checkpoint forwarding. `live_worker_gate.rs` reports each mounted bank separately. `physical_gate.rs::run_bf16_physical_gate` compares stock, zero-widened, active and optional sham arms. |
| `custody-eval` | `src/wsm_cmd/custody_preflight/` checks checkpoint, repository and vault identities. `custody_runner/` owns arm claims, attestation, per-suite scoring and aggregate reports. Use synthetic rows and a temporary vault for development. Keep sealed inputs inside the registered custody boundary. |
| `compile-tensor-vm` | `src/wsm_cli/tensor_vm_and_custody.rs` dispatches the token-table compiler. Bundle format and VM operations belong to `portia-tensor-vm`. |

## Measurement contracts

- Harvest draws fit roots from `CalibrationFit`. `--guard-roots` adds independent `InternalDev` roots. For `--world-source quantitative`, select `standard`, `gsm-hard` or `mixed` with `--magnitude-band`. Quantitative generation uses the Fit and Dev inventories.
- `harvest_runner/boundary.rs` acquires the passing and failing endpoints of an observed quantitative intervention. Keep the latent root, prefix, grade and activation row together. `stance.rs` measures a configured habit and its same-family control. `--precommitment-files` binds registered cross-domain fragments to their declared duties.
- Signed correction directions derive from fit measurements. Keep normalized MLP input, incoming residual and post-block outputs at their recorded token and hook. Downstream actuators require a fresh forward under their actual mounted predecessors. Preserve source hashes, intervention receipts, requested and resolved banks, and per-root fit/guard identities in the compiler input.
- Epoch, BF16 and custody workers resolve lexical and stop boundaries through the loaded checkpoint tokenizer and stop profile. The padded output width and model name do not establish token eligibility. Use `src/wsm_cli/prompt.rs` for the checkpoint's prompt template and `src/wsm_cmd/register_mux.rs` for bank selection.

## Verification

Use the epoch and mux suites for stream changes and the harvest and scorer parity suite for compiler-input changes. The custody reducer tests exercise synthetic envelope and attestation failures.

```bash
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo run -p portia-wsm -- --help'
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-wsm --test wsm_harvest_and_scorer_parity_suite --test wsm_stream_resume_and_coverage_suite --test wsm_custody_and_reducer_suite'
```
