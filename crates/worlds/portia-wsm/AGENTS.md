# portia-wsm — standalone weight-space experiments

`portia-wsm <command>` and `portia-lab wsm <command>` use the same `WsmSubcommand` and executor. Keep the standalone dependency tree free of SQL worlds, sqlx, Exo, sandbox, gix and jj-lib (including test dependencies).

- `wsm_cli/harvest_runner/{root_rows,twin_fallback}.rs` collect same-world and fallback supervision. In `wsm_cmd/`, `bf16_gate/manifest_and_sidecar/{sidecar_logits,static_export}.rs` verify logits and exports; `custody_runner/bbh/{completion,verdicts}.rs` and `topic_fence/judgment.rs` score custody rows.
- `src/wsm_cli/`: argument definitions (`mod.rs`), epoch worker (`epoch_executor.rs`), fit-bank export (`cue_and_fit_bank.rs`), harvest (`harvest_runner.rs`, `harvest_support.rs`), and Tensor-VM / custody dispatch (`tensor_vm_and_custody.rs`). `export-fit-bank`, `harvest`, and `stream` (`InternalDev`) support `--world-source category | luna-word-shells` with `--magnitude-band standard | gsm-hard | mixed` (`InternalFresh` fails closed on `luna-word-shells`).
- `src/category/`: independent discourse/reduction renderers and `stream_epochs/` (driver, records, resume storage and anchor replay). Domain types come from `portia-worlds-extra`.
- `src/wsm_cmd/bf16_gate/`, `cue_falsifier.rs`, `register_mux.rs`: physical/live-worker gates, paired onset evidence and branchless bank routing.
- `src/wsm_cmd/custody_preflight/`: provenance, checkpoint fingerprint, vault permissions, isolated arm allocation and restricted paths. Never inspect real sealed benchmark rows while developing.
- `src/wsm_cmd/custody_runner/`: suite scorers, row-A2 generation, attestation verification, one-shot arm claims and aggregate-only reporting. `audited_rows.rs` validates envelope metadata and requires object rows in every input format. It rejects mixed row/envelope inputs and repeated `finish`, `strict`, `loose`, `key`, or `response` fields before scoring. IFEval generation and grading share one object-only dataset header reader (541 unique keys for All541; 299 selected odd keys for Odd299). Each reduced row must match its pinned instruction count and its pre-reducer generation’s normalized `finish` by key. Only BBH/GSM accept an omitted `finish` (recorded as `unknown`); all three reject explicit null or `unknown` and normalize stop/eos and length/max_tokens after trimming and ASCII case folding.
- IFEval imports validate every supplied `finish` before selection; only discarded rows may omit it. Staging escapes literal Unicode line separators for the Python reducer without changing the decoded response or the attested input. Selected prompts must have at least one instruction. Use field names and row coordinates, not sealed values, in input errors.
- `write_json_atomic_persist` re-exports the shared report writer from `portia-arch`.
- `tests/wsm_*/main.rs`: standalone integration targets. Use synthetic/temporary custody fixtures; preserve the sealed-data boundary and avoid holdout leakage.

In `nix-shell`, run `CARGO_BUILD_JOBS=2 cargo test -p portia-wsm` and inspect `cargo tree -p portia-wsm` after dependency changes.

Epoch and custody workers use `portia_core::NormalizedWireChunk` for wire input; preserve its transparent string representation.
