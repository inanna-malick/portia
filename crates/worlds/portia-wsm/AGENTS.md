# portia-wsm — standalone weight-space experiments

`portia-wsm <command>` and `portia-lab wsm <command>` use the same `WsmSubcommand` and executor. Keep the standalone dependency tree free of SQL worlds, sqlx, Exo, sandbox, gix and jj-lib (including test dependencies).

- `wsm_cli/harvest_runner/{root_rows,twin_fallback}.rs` collect same-world and fallback supervision. In `wsm_cmd/`, `bf16_gate/manifest_and_sidecar/{sidecar_logits,static_export}.rs` verify logits and exports; `custody_runner/bbh/{completion,verdicts}.rs` and `topic_fence/judgment.rs` score custody rows.
- `src/wsm_cli/`: argument definitions, epoch worker, fit-bank export, cue falsifier, harvest, tensor-VM compilation and custody dispatch.
- `src/category/`: independent discourse/reduction renderers and `stream_epochs/` (driver, records, resume storage and anchor replay). Domain types come from `portia-worlds-extra`.
- `src/wsm_cmd/bf16_gate/`, `cue_falsifier.rs`, `register_mux.rs`: physical/live-worker gates, paired onset evidence and branchless bank routing.
- `src/wsm_cmd/custody_preflight/`: provenance, checkpoint fingerprint, vault permissions, isolated arm allocation and restricted paths. Never inspect real sealed benchmark rows while developing.
- `src/wsm_cmd/custody_runner/`: suite scorers, row-A2 generation, attestation verification, one-shot arm claims and aggregate-only reporting.
- `write_json_atomic_persist` re-exports the shared report writer from `portia-arch`.
- `tests/wsm_*/main.rs`: standalone integration targets. Use synthetic/temporary custody fixtures; preserve the sealed-data boundary and avoid holdout leakage.

In `nix-shell`, run `CARGO_BUILD_JOBS=2 cargo test -p portia-wsm` and inspect `cargo tree -p portia-wsm` after dependency changes.

Epoch and custody workers use `portia_core::NormalizedWireChunk` for wire input; preserve its transparent string representation.
