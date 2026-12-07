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

`run`, `repl`, `tui` and `batch` use the runtime worker configuration. `session` sends RPCs to the daemon. Resolve client-local model, database and cartridge paths before sending them over the socket. Keep headless paths available without the default TUI feature. Open a new session to use a different access mode.

## Compile and fit

Use `portia-cli compile --input-json capture.json --emit-circuit-plan --out-json plan.json` for SQL and TopicFence captures. For a quantitative WSM harvest, inspect its `lowered_circuit_plan_v2` field. Use `--model "$snapshot" --emit-circuit-plan --out-json plan.json` for a standalone SQL recipe. [Plan dispatch](src/cli_commands/compile_cmds.rs) · [Quantitative harvest](../../worlds/portia-wsm/AGENTS.md)

`--emit-placement-request`, `--emit-rail-capture-request` and `--emit-rail-frame-request` produce measurement requests. `--materialize-rail-preview-width` realizes a registered phase carrier for stock measurements. `--rail-teardown-calibration` supplies the measured uncompensated producer for a compensated preview.

```sh
portia-cli compile --input-json capture.json --installed-checkpoint "$snapshot" \
  --compilation-mode wind-tunnel-rapid --fit-device cpu --out-json candidate.json
portia-cli fingerprint --model "$snapshot" --cartridge candidate.json
```

`src/cli_commands/compile_cmds/fit.rs` binds the original capture, installed checkpoint and numerical operands. WindTunnelRapid fits supported obligations and exposes omitted duties. ReleaseSealed requires the registered physical evidence and release checks. An online Rapid fit accepts repeatable `--enable` and `--disable` arguments, each naming a scoped leaf or a canonical bank. Selection retains producer dependencies, original group IDs and physical slot ranges. Disabling a required producer fails. `--fit-knobs FILE` supplies scoped fit-only overrides. Passing `--out-trunk-dir DIR` reads `"projected_dense_edits"` from `--input-json` (falling back to the published `--out-json` manifest when `--input-json` omits them) and writes Layer-A `AddProjectedDense2D` (`LowRankFactors` or materialized dense delta) `.safetensors` trunk patches against `--installed-checkpoint` alongside `--out-json` in a single pass.

`compile --scorecard-out-json PATH` publishes a deterministic per-stage scorecard. Its rows join logical fold coverage, numerical measurements and recomputed guard bounds to the original physical receiver group and replay stage. The optional BF16 summary carries the manifest’s bisimulation verdict and measurements. Online fits, cached forwards and detached replay share the same report path. The operator table goes to stderr and stdout carries the one-line compilation receipt.

The staged CLI uses one resident worker for placement, capture and fitting. Rust registers each retained rule's signed Fit and Guard cursors, then probes candidates in causal order. A sensor must retain a positive signed Guard contrast before it can be fitted as a precursor to a downstream probe. The worker measures four-degree actuator transmission under the resulting mounted predecessor. Expanding a bank selection reuses a probe when its checkpoint, predecessor, cursors and contrast match. The final traversal verifies the winning allocation and its mounted executable. [CLI stage driver](src/cli_commands/compile_cmds/fit/staged.rs) · [Placement acquisition](src/cli_commands/compile_cmds/fit/staged/placement.rs) · [Resident checkpoint](../../../scripts/mech_interp/circuit_gpu_fitter/worker.py)

One SQL compile binds its parsed capture, authored plan and authenticated activation sidecar before placement and reuses them across candidate, stage and final fits. Sensor pairs are shareable only for the same fit program, selection and allocation. Stage observations and detached archives retain their own verification, and an independent compile reauthenticates its files. [Compile source custody](src/cli_commands/compile_cmds/fit/capture.rs)

`FitterBackend` resolves the scripts directory once for backend fingerprinting and Python imports. Set `PORTIA_SCRIPTS_DIR` to the directory containing `mech_interp/circuit_gpu_fitter/` to select an explicit installation. An invalid override fails. With the variable unset, a hosted `bin/portia-cli` looks in the package's adjacent `scripts/` directory first, then the build checkout's `scripts/`. [Package lookup](../../compiler/portia-compiler/src/cartridge_compile/gpu_fit/backend.rs)

`fit/staged/relational.rs` coordinates key/query measurements. `--stage-observation-cache DIR` reuses verified forwards and placement observations. The detached stage archive includes the placement registration, measurements and original selection. Pass its digest-named manifest to `--stage-archive FILE` with the adjacent members for replay or refitting. `fit/native_source.rs` and `fit/pin_projection.rs` verify the native checkpoint and read back its physical projection.

For a measured SQL payload fork, `--enable` takes the exact scoped receiver name from the capture's circuit plan. The compiler fits the token contrast only on Fit worlds and measures the preferred-minus-sampled logit difference on the held-out Guard prefix. The published stage receipt identifies the source acquisition and original, predecessor and deployed cursors separately. The normal public Read fixture reopens a published bank in a fresh worker and verifies its logits at that prefix. It also runs the SQLite-fitted bank against a held-out PostgreSQL world, checking the measured worker mount, Post wire, opening socket, and live query result. [Public compile and reload fixture](tests/fit_fixtures/payload.rs) · [Stage receipt](../../compiler/portia-arch/src/wire/stage_replay.rs)

The Post shared-habit CPU fixture measures arithmetic and SQLite trials at the installed thought-opening BPE cursor, harvests their registered fragments, fits `thinking_entry/isolate_distractors` in Rapid and fingerprints the published bank. Both folds have four primary worlds and two separately replayed arithmetic controls. The fixture uses generated weights and a restricted 3/7 answer readout. Run `cargo test -p portia-cli --test postthink_staged post_quantitative_registration` inside the project Nix shell. [CLI fixture](tests/fit_fixtures/precommitment.rs)

For a split-process fit, keep the request, coefficient archive and operand sidecars together on a shared filesystem. The numerical fitter uses the complete installed checkpoint for physical transport and relational bridge stages. The issuance and publication commands must agree on compile mode, input and substrate.

```sh
portia-cli compile --input-json capture.json --installed-checkpoint "$snapshot" \
  --compilation-mode wind-tunnel-rapid --emit-fit-request --out-json request.json
CUDA_VISIBLE_DEVICES="" PYTHONPATH=scripts python3 -m mech_interp.circuit_gpu_fitter \
  --request request.json --response response.json --checkpoint "$snapshot"
portia-cli compile --input-json capture.json --installed-checkpoint "$snapshot" \
  --compilation-mode wind-tunnel-rapid --fit-request request.json --fit-response response.json --out-json candidate.json
```

For certified static export, supply one `--include-bank` argument per measured nonempty named bank. This command applies to a measured ThinkingStance-only cartridge. For a placement-confirmed export, also supply `--placement-evidence FILE --placement-evidence-sha256 SHA`. Dynamic `fingerprint` checks checkpoint and bank-release identity. A resident Qwen worker invokes the same verifier on its private fingerprint stream and reuses authenticated shard hashes while their file identities remain unchanged. [Bank-set verification](../../compiler/portia-compiler/src/export_safetensors/qwen/certified.rs)

```sh
portia-cli export-safetensors --checkpoint-dir "$snapshot" --cartridge-json thinking-only.json \
  --include-bank ThinkingStance --out-dir "$export_dir"
```

## Inkling compilation

`inkling compile-manifest --bundle-dir DIR` compiles a D1 Parquet generation. For physical stage captures, `inkling compile --capture-json FILE --checkpoint-dir DIR --compilation-mode wind-tunnel-rapid --stage-archive FILE --out-json FILE` runs the selected stages against one resident checkpoint. Each forward starts with fresh KV and follows the recorded token-bank history. Repeat `--enable` and `--disable` to select Rapid targets. Rapid accepts `--fit-knobs FILE`. ReleaseSealed checks the full recipe and disjoint Guard evidence with fixed fit controls. The manifest's adjacent `.stages.json` file records the stage measurements and load counts. [Staged CLI](src/cli_commands/inkling_cmd/staged.rs) · [Inkling compiler](../../compiler/portia-compiler-inkling/AGENTS.md)

For offline refits, pass the existing `--stage-archive FILE` and its matching `--skeleton-safetensors FILE` with the capture. The CLI verifies the archived requests and loads the sparse geometry once. A refit that needs an uncached physical observation requires the checkpoint. `scripts/package_portable_linux_bins.sh --with-scripts` installs this command and the worker scripts together. [Package script](../../../scripts/package_portable_linux_bins.sh)

## Verification

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test --locked --offline -p portia-compiler --lib cartridge_compile::gpu_fit::backend::tests::hosted_geometry_and_forward_import_the_packaged_fitter_with_no_source_checkout -- --exact'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test -p portia-cli'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo check -p portia-cli --no-default-features'
```

The short compiler test imports the packaged and explicitly configured fitter from an unrelated working directory. The `postthink_staged` integration test `refit::eight_relocated_refits_reuse_physical_observations_and_keep_sparse_stage_ordinals` traces one fitter PID per traversal, one checkpoint load when forwards run and zero loads for cached, model-free rotation fits. The suite also covers generated stock Post checkpoints, staged compilation, export and verified mount. Set `PORTIA_LAB_BIN` to the built lab application and `PORTIA_LAB_TEST_BIN` to its matching `oracle_capture_integration` test executable to run the procedural bank writer directly. [Public CLI refit fixture](tests/fit_fixtures/refit.rs)

`tests/fit_publication.rs`, `tests/relational_publication.rs`, `tests/semantic_publication.rs` and `tests/dynamic_bank_mount.rs` cover numerical, staged relational, semantic and installed-bank publication.

Qwen SQL turns stream thinking, mode, a retained plan, and the route payload. Automatic worker launch uses unpatched Base for the Qwen3.5 0.8B, 2B and 4B Base models. Frozen provenance cartridges are available only through an explicit selection.
