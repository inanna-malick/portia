# portia-cli

The production binary opens SQL sessions, drives workers, compiles measured programs and exports checkpoints. Keep world generation and evaluation in `portia-lab`.

## Command entry points

| Task | Open first |
| --- | --- |
| Add a command, runtime option, session operation or database target | `src/cli_commands/mod.rs`, `run_cmd.rs`, `session_cmd.rs` and `session_init.rs` in the same directory |
| Change the interactive entry or batch driver | `src/cli_commands/interactive/`, `src/batch_cmd.rs`, `src/worker/` |
| Lower a SQL recipe, request placement/rail measurements, fit a cartridge, fingerprint it or export HF weights | `src/cli_commands/compile_cmds.rs`, `src/compile.rs` and `src/cli_commands/compile_cmds/` |
| Drive Inkling ISA validation, surgery or lab workers | `src/cli_commands/inkling_cmd/` |
| Compile the Garak cartridge | `src/compile_garak/` |

`run`, `repl`, `tui` and `batch` use the runtime worker configuration. `session` sends RPCs to the daemon. Resolve client-local model, database and cartridge paths before sending them over the socket. Keep headless paths available without the default TUI feature.

## Compile and fit

Use `portia-cli compile --input-json capture.json --emit-circuit-plan --out-json plan.json` to inspect the program recorded in a capture. Use `--model MODEL --emit-circuit-plan` with `--out-json` for a standalone SQL recipe. `--emit-placement-request`, `--emit-rail-capture-request` and `--emit-rail-frame-request` produce operator measurement requests for their respective inputs. `--materialize-rail-preview-width` realizes a registered phase carrier for stock measurements. `--rail-teardown-calibration` supplies the measured uncompensated producer when preparing a compensated preview.

```sh
portia-cli compile --input-json capture.json --installed-checkpoint "$snapshot" \
  --compilation-mode wind-tunnel-rapid --fit-device cpu --out-json candidate.json
portia-cli fingerprint --model "$snapshot" --cartridge candidate.json
portia-cli export-safetensors --checkpoint-dir "$snapshot" --cartridge-json candidate.json \
  --include-bank ThinkingStance --out-dir "$export_dir"
```

`src/cli_commands/compile_cmds/fit.rs` binds the original capture, installed checkpoint and numerical operands. WindTunnelRapid fits supported obligations and exposes omitted duties. ReleaseSealed requires the registered physical evidence and release checks. An online Rapid fit accepts repeatable `--enable` and `--disable` arguments, each naming a scoped leaf or a canonical bank. Selection retains producer dependencies, original group IDs and physical slot ranges. Disabling a required producer fails. `--fit-knobs FILE` supplies scoped fit-only overrides.

`fit/staged.rs` implements the compiler's `StageDriver` interface for `StageTraversal`. It measures receivers against the installed predecessors, fits the scheduled groups and rechecks the deployed projection. `fit/staged/relational.rs` handles the coordinated key/query measurements. `--stage-observation-cache DIR` reuses matching verified forward measurements. `--stage-archive FILE` opens the digest-named detached stage-evidence manifest with its adjacent members and binds it to the installed checkpoint. Preserve the complete archive when moving it. The archive supports refitting from matching forwards under new fit-only options. `fit/native_source.rs` and `fit/pin_projection.rs` verify the native checkpoint and read back its physical projection.

For a split-process numerical fit on a shared filesystem, emit `--emit-fit-request`, run `PYTHONPATH=scripts python3 -m mech_interp.circuit_gpu_fitter --request REQUEST --response RESPONSE`, then compile with `--fit-request REQUEST --fit-response RESPONSE`. Preserve the referenced operand sidecars. Static exports with placement confirmation take `--placement-evidence FILE --placement-evidence-sha256 SHA`. A dynamic mount verifies its checkpoint and bank-release identity through `fingerprint`.

## Verification

```sh
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-cli'
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo check -p portia-cli --no-default-features'
```

`tests/postthink_staged.rs` exercises generated stock Post checkpoints, staged compilation, export and verified mount. Set `PORTIA_LAB_BIN` to the built lab application and `PORTIA_LAB_TEST_BIN` to its matching library-test executable to use the procedural bank writer without spawning Cargo inside that test. `tests/fit_publication.rs`, `tests/relational_publication.rs`, `tests/semantic_publication.rs` and `tests/dynamic_bank_mount.rs` cover numerical, staged relational, semantic and installed-bank publication.
