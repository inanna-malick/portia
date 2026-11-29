# `portia-cli` — Agent Map (`crates/runtime/portia-cli/AGENTS.md`)

`portia-cli` is the user-facing command-line binary wrapping `portia-sql`, `portia-runtime`, `portia-rpc`, `portia-tui` (optional default `tui` feature), `portia-compiler`, and `portia-garak`. **`portia-nursery` and `portia-lab` are intentionally NOT dependencies of `portia-cli`**, keeping the production binary lean.

---

## Module Map

- `src/main.rs`, `src/lib.rs` — Binary entrypoint and re-exported daily-driver library facade.
- `src/cli_commands/` (`6` files + `interactive/`) — `clap` subcommand definitions and dispatch:
  - `mod.rs` — `Cli`, `Commands`, per-subcommand `--db`, and shared `WorkerRuntimeArgs` (`--model`, `--isolate-copy`, `--read-only`, `--yolo`, `--model-family`, `--allow-cartridge-model-mismatch`, `--max-turns`, `--trace-jsonl`, `--ask-reply`, `--cartridge`, `--worker-cmd`).
  - `run_cmd.rs` — `portia-cli run` (`--summary-only`, `--tui`) and `portia-cli inspect` (read-only schema JSON dump).
  - `interactive/` — `repl_tui.rs` (`portia-cli repl` and `portia-cli tui --inline/--width/--height/--prompt` entrypoints), `repl_controller.rs` (shared slash-command executor), and `line_input.rs` (`rustyline` prompt reader).
  - `session_cmd.rs` — `portia-cli session {open,prompt,resume,inspect,query,list,reset,close,shutdown-daemon}` (`--socket`) Unix-socket client commands talking to `portia-rpc` (anchoring client `--db`, `--cartridge`, and local `--model` paths against `std::env::current_dir()` before `DaemonSpawnConfig` / `session.open`).
  - `compile_cmds.rs` — `compile` (including `--emit-circuit-plan` lowering `portia_sql::recipes` to JSON), `compile-garak`, unified `export-safetensors` (streaming both 2D `Qwen3.5` `MlpWidenPlan` and 3D `Inkling-2-Mini` `InklingMoEWidenPlan` checkpoints via `WireBankKey::FromStr` & `ExportBankSelection { All, StaticOnly, DynamicSubset(BTreeSet<WireBankKey>) }`, `--copy-unmodified-shards`, `--patch-exo-tokenizer`, `--skeleton-safetensors`, `--pad-experts-to-multiple`), `fingerprint` (`run_fingerprint` inspecting local snapshots via `compute_snapshot_compatibility_key` and both 2D `Layer` and `"17@2"` `Site` cartridge manifests directly when `--model` is omitted with `model_mismatch_override == false`, sorting `BTreeSet<LayerIndex>` / `BTreeSet<LoopSiteCoord>` coordinates numerically), `verify-schedule`, and `rpc` subcommands.
  - `inkling_cmd/` (`dispatch`, `manifest`, `local_lab`, `remote_lab`) — `portia-cli inkling {verify-isa,patch-tokenizer,patch-alcoves,compile-manifest,extract-skeleton,simulate-skeleton,hippocratic-preflight,lab-capture,lab-eval-patch}` with boundary-parsed `NonBaseCartridgeBank`, `VisitStepIndex` (`< 48`), `D1ExperimentArm`, `InklingCompileInputSource { SpecJson, D1BundleDir }`, `LayerMap<InklingLayerRouterSpec>` on `InklingFullStackManifestSpec`, `InklingLabBackend { ResidentWorkerHttp, LocalCheckpoint }`, and `AlcovePatchReceipt` / `TokenizerPatchOutcome`, driving `portia_compiler::inkling` (`verify_exo_isa_in_bounds`, `canonical_exo_isa_tokenizer_rewrite_specs`, pure-Rust `load_hydrated_d1_bundle` Parquet/Arrow + `safetensors` `D1` bundle reader -> `run_inkling_compile_d1_bundle` / `compile_inkling_from_d1_bundle` gating publication on both Leave-Repo-Out conformal pass and deployed-slot checks while binding `capture_sha256` & `certified_manifest_sha256` in the receipt, and `run_inkling_patch_alcoves_from_d1_bundle` / `compile_quiet_alcoves_from_d1_bundle` on `patch-alcoves --bundle-dir [--l23-geodesic-antitilt]`, `compile_inkling_full_stack_exo_manifest`, `extract_inkling_skeleton`, `simulate_surgery_from_skeleton_path`), `safetensors_surgeon` (`patch_inkling_tokenizer_dir`, `apply_checkpoint_patch`), and either the local Nix/CUDA `LD_LIBRARY_PATH`-equipped `python -m inkling_lab` GPU worker bridge (`--checkpoint-dir`, with `build_local_lab_capture_py_args` forwarding `--cartridge-json`) or remote content-addressed `/blobs/{sha256}` + `/lab/{hippocratic,capture,eval_patch}` execution (`--worker-url` via `portia_runtime::HttpBlobClient`, atomically staging and sealing `bundle_blobs` via `install_verified_d1_generation_from_staging` and updating `current` without requiring `--checkpoint-dir`).
  - `session_init.rs` — Shared worker spawn & SQL driver initialization helpers (`CartridgeRequestSpec`, `WorkerEndpointSpec`, `SessionWritePolicy`).
- `src/batch_cmd.rs` — `portia-cli batch` running a JSONL task file over one warm worker process (parsing per-task write policies fail-closed via `SessionWritePolicy::try_from_dto_flags`).
- `src/compile.rs`, `src/compile_garak/` — CLI bridges (validate embedded SQL plans without rewriting capture metadata) into `portia_compiler::cartridge_compile` and `portia_garak` (`compile_garak_v2_command`).
- `src/worker/` — Headless episode loop (`headless_loop.rs`) plus `src/worker/tests/{manifest,runtime}/` (`12` test modules).
- `src/cli_tests/`, `tests/`, & `examples/` — Unit suites (`dispatch/`, `interactive/`, `session/`), 8 integration suites in `tests/` (`live_postgres_multi_db_suite.rs`, `live_postgres_driver_suite.rs` + `tests/pg_support/mod.rs`, `macos_and_cwd_launch_suite.rs`, `session_unix_socket_cli_suite.rs`, `rpc_breakpoint_and_cancel_suite.rs`, `rpc_multi_session_suite.rs`, `workmanlike_real_sqlite_suite.rs`), and `examples/bench_hex_asid_ab.rs`.

---

## Trunk-Grafting Guidance & Invariants

- **SQL plan export:** `compile --emit-circuit-plan --model 4b-base --out-json plan.json` needs no capture, weights, or network. `CompileArgs` accepts Qwen3.5 Base 0.8B/2B/4B/9B aliases, canonical IDs, and identifiable local snapshots. `compile.rs` uses the shared family resolver and scale geometry, then calls the SQL recipe; the JSON schema is unchanged. `--model` is exclusive to standalone plan export. Use `--input-json` without `--model` for capture-based plans and cartridge compilation. `--out-json` must be a UTF-8 path for the JSON receipt. Starter token IDs remain numeric: the CLI has no token-ID decoder.
- An existing relative checkpoint directory takes precedence over a catalog alias of the same name. Both plan geometry and local tokenizer discovery use the same classified `ModelSourceSpec`.
- **Linux packaging:** After building `portia-cli` and `portia-lab` for x86_64 Linux, run `scripts/package_portable_linux_bins.sh` from the repository root to stage patched copies and `SHA256SUMS` in `target/portable-linux-x86_64`. Before replacing any files, the packager verifies that all three destinations are absent or regular files (not symlinks). The destination still needs a compatible glibc and standard runtime libraries.
- **Propagating a New Runtime Flag Requires 4 Sites:** `WorkerRuntimeArgs` (`src/cli_commands/mod.rs`) -> `session_init.rs` & `batch_cmd.rs` -> `portia-rpc`'s `DaemonSpawnConfig` (`crates/runtime/portia-rpc/src/transport/client.rs`) & `RpcServerCliArgs` / `OpenSessionArgs` (`crates/runtime/portia-rpc/src/types.rs`, which uses `#[serde(deny_unknown_fields)]`) -> `session_cmd.rs` (`session open`).
- **`SessionWritePolicy` (`--yolo` vs. `--read-only`) Safety Gate:** Enforced both at the `clap` layer (`conflicts_with = "read_only"` in `mod.rs`) and fail-closed via `SessionWritePolicy::try_from_dto_flags` across `WorkerRuntimeArgs::parse_write_policy`, `BatchTaskSpec::{validate_write_policy, resolve_write_policy}` (`batch_cmd.rs`), and `session_cmd.rs` (`session open`).
- **Headless `--no-default-features` Target:** Cloud GPU pods build `portia-cli` without `portia-tui`. Keep `#[cfg(feature = "tui")]` gates and `MISSING_TUI_FEATURE_MSG` (`run_cmd.rs:15`) intact, and always check `--no-default-features` alongside default tests.

- The line input frontend converts user-entered confirmation and clarification text to typed interrupt replies. Terminal results render the shared row table and summary. The PostgreSQL RPC integration suite checks exact decimal and nested JSON cells on reads and the structured result on resume.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-cli"
nix-shell --run "CARGO_BUILD_JOBS=2 cargo check --no-default-features -p portia-cli"
```
