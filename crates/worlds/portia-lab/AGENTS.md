# portia-lab

`portia-lab nursery` executes procedural SQL scenario trees, grades live sessions, and captures calibration activations for the compiler. Start with [the nursery generator and oracle](../portia-nursery/AGENTS.md) for changes to physical worlds, authored tasks, or structural grading.

## Command and module map

| Work | Source |
| --- | --- |
| Add or change a command option | `src/main.rs` parses `LabCli`. `src/lab_cli/mod.rs` declares clap options, `nursery_mode.rs` checks combinations and paths, and `nursery_run.rs` executes the chosen `NurseryCommandMode`. Cover the public parser in `src/lab_cli/tests/`. |
| Build or load SQL banks | `src/nursery_cmd/scenario_tree/bank_io.rs` materializes `NurseryScenarioBankJson` from nursery trees. `bank_io/identity.rs` binds the bank contents and tree inventory; `bank_io/grammar.rs` checks reference actions at their real discovery and consent state. `twinned_bank.rs` verifies matching physical worlds before publishing requested surfaces. |
| Execute or recover a room | `scenario_tree/scheduler.rs` dispatches parent-ready rooms. `node_runner/` drives `LiveSqlSessionDriver`, records the actual operator interrupt and retains the SQLite and worker state. `node_runner/lineage.rs` checks the token and effective-bank history before reusing a resident parent KV. Other workers replay the recorded spans. |
| Grade or regrade | `scenario_tree/rubric/` evaluates the client-visible session. `scenario_tree/regrade/` reconstructs physical and public evidence from a bank-bound report. `forensics.rs` describes failed rooms and in-flight aborts, and `playtest/` drives interactive continuations. |
| Collect calibration activations | `src/nursery_cmd/oracle_capture/` builds the Rust SQL scale plan, collects measured pre-MLP and residual rows, and emits the capture JSON and bound sidecars. `procedural.rs` defines the tree work units, `parallel.rs` schedules them, and `obligations.rs` maps measured rows to the recipe. |
| Run other lab commands | `lab_cli/dispatch.rs` routes `flight`, `gym` and `trace` to [portia-exo-lab](../portia-exo-lab/AGENTS.md), and `wsm` to [portia-wsm](../portia-wsm/AGENTS.md). `lab_cli/runner.rs` runs the [Rust AST worlds](../portia-worlds-extra/AGENTS.md). `src/synth_user/` owns deterministic and remote user transports. `src/lib.rs` exposes the crate API. |

Paths starting with `scenario_tree/` or `oracle_capture/` are inside `src/nursery_cmd/`.

## SQL execution and grading

The standard held-out portfolio contains six families, twelve independent worlds per family, and three rooms per world. `--act development`, `--act controls`, and `--act transfer` select their own portfolios. `--load-bank-json BANK` replays the stored inventory. `--difficulty-tier` filters scored rooms while their ancestors execute as setup. `--self-check` runs the authored actions against SQLite. Bank identity covers the full source inventory, even when the run selects individual nodes. `--prompt-surface canonical|luna` selects verified stored prompt bytes. `bank_io/{surfaces,register}.rs` binds the requested surface and actual rewriter response.

A receipt carries the displayed request, acknowledged actions and observations, delivered operator replies, and physical lineage. The host's `SessionInterruptReply` distinguishes a partial clarification, a settled answer and a nudge even when two visible replies match. The structural oracle grades observed SQL evidence and durable changes. The colleague rubric grades the client-visible result. A needed semantic judgment produces `NeedsReview` until a bound ruling exists. `--from-report-json REPORT --load-bank-json BANK` regrades recorded evidence. `--human-reviews-json FILE` imports decisions keyed by the bank, room and reconstructed Ask or bounded-answer digest. A later judgment can change the score while preserving the original operator response, SQLite state and lineage.

`ProceduralTreeSweepReport` contains `ScenarioNodeReceipt` entries, the selected decode policy, `source_tree_shape`, stratified scores, and `parent_kv` counts for cold, resident and replayed entries. `scenario_tree/scoreboard/` computes operational room and complete-unbroken-world totals. Read `passed`, `fully_observed` and `available` together to account for ungraded rooms. `overall.pass_rate` uses graded rooms. `scenario_tree/progress.rs` reports completions to stderr. `--progress-file PATH` writes separate atomic snapshots with depth, nodes released and completed, pass/fail counts, active work and elapsed time. `--failures-jsonl` exports failure packets.

## Calibration and rollout capture

A calibration bank uses `WorldPartition::CalibrationTrain` and at most `MAX_ORACLE_TRAIN_EPISODES` independent worlds. Fit and guard keep distinct physical world seeds. A physical projection retains its SQLite and pair-neutral digests. A capture work unit spans one tree and resets its prefix cache at the tree boundary. `PreThinkWithPlan` and `PostThinkDirect` use their own measured turn wire and token boundaries.

Record a live report from a sealed calibration bank:

```sh
portia-lab nursery --app sql --record-calibration-rollout --load-bank-json BANK --out-json REPORT
```

Harvest the reference trajectories with `--load-bank-json BANK --oracle-capture-out CAPTURE`. Supply zero, one or several `--rollout-report REPORT` options to that same command. Zero reports preserves the reference-only capture. Each additional report must identify the same verified bank and measured worker origin. `OracleCaptureHarvestConfig::rollout_reports` carries the inputs. The importer freezes report bytes before acquisition, registers reports by SHA-256, and retains their room transcript digests. Renaming, reordering or repeating files with matching contents preserves their physical measurements. An overlapping pre-action SQLite and token prefix can reuse a measured activation while preserving distinct attempted targets. Contradictory teachers or transcript seals fail verification.

`scenario_tree/node_runner/rollout.rs` binds each room's public turns to its measured model, effective tokenizer, installed checkpoint and exact consumed spans. Ordinary cold-root receipts retain the first actual environment socket in `sql_socket_span`. `oracle_capture/procedural/rollout.rs` and `rollout/{replay,warrant}.rs` replay the original SQLite prestate, typed interrupts and worker spans before the router decision. Replay checks the recorded BPE stream incrementally, including split UTF-8 and empty decoded pieces. Historical sockets retain their issued tokens and must describe the same environment and resolved routing. Read-only supervision requires an observed access disclosure. Imported uninspected, settled-read, and SQL-repair warrants keep the reference world's pack and fold.

- `oracle_capture/checkpoint/` retains completed reference trees under `.portia-reference-captures/run_<digest>/tree_####` beside the capture output. Sibling outputs can reuse these physical rows with different rollout reports. The source digest binds the sealed bank when supplied, every materialized tree and fold, the installed checkpoint, effective tokenizer, executable, worker command and reported provenance. Recovery verifies the saved receipts and F64 matrix checksums. A mixed or unidentified worker pool uses per-invocation storage. The final writer reads sealed matrices in bounded windows and original row order. Allow disk space for the reference cache and final sidecars. Publication syncs the sidecar before replacing the public JSON. `checkpoint/tokenizer.rs` binds the SHA-256 of the worker’s exact effective tokenizer to the tree checkpoints and final JSON. Every worker must report that digest. The writer compares the checkpoint vocabulary to the worker export and uses the same tokenizer for obligations, tapes, sibling pairs and shrink replay. `open_capture_tokenizer` reopens the published sibling file and checks its digest. If replacing a published sidecar with different bytes, the new JSON references a content-addressed sidecar and earlier readers retain the old file.

- `checkpoint/worker.rs` fingerprints local Python launches using the interpreter, entrypoint, relative Python module names and contents, ordered arguments, numerical settings and measured worker provenance. Moving the same installed checkpoint and worker inputs preserves their identity. Remote commands, unknown launchers and shell expressions use per-invocation storage. Custom Python workers must declare their external inputs for a shared cache to identify those inputs.

- A procedural worker rejection before the PostThinkDirect router is kept in `rejected/<sha256>.json` inside its reference source directory. `checkpoint/rejected.rs` binds the observed tokens, stop, requested and resolved banks, teacher cursor, calibrated world and fold to the worker, checkpoint source and work unit. These diagnostics follow the same source across sibling publications. A rejected attempt still returns its original typed error and contributes no supervision rows.

`OracleCaptureHarvestReceipt::reference_trees_acquired` and `reference_trees_reused` count fresh acquisitions and validated recoveries. To inspect model and teacher decisions use `oracle_decisions`, `sibling_pairs`, `rule_support` and `capture_scope` in the capture. `oracle_capture/harvester/tape/` retains the complete ordered prefix, original bytes and BPE IDs, requested and resolved banks, actual tool receipts and the router, plan and payload cursors. `harvester/tape/stage.rs` reconstructs the receiver prefix. Compile the bound plan and sidecars through `portia-cli compile`.

`oracle_capture/isobar_bridge/` validates physical sibling contrasts against their shared history. Its `access.rs` checks the warm permission-change socket and subsequent tool evidence. `--stance-probe FILE` replays a warranted cursor via `procedural/stance.rs`. `--receiver-rails REGISTRATION` binds a scoped receiver to its measured request and witness through `procedural/rails.rs`. `--precommitment-files REGISTRATION` binds named cross-domain SHW fragments and their sidecars. Read `capture_scope.reasons` and rejected siblings before using activation rows for fitting.

## Verification

```sh
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-lab --lib'
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-lab --test scenario_bank_identity --test alternative_valid_agent_suite --test playtest_result_cursor'
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo clippy -p portia-lab --all-targets -- -D warnings'
```

`src/nursery_cmd/tests/oracle_capture_tests/rollout_reports.rs` covers the ordinary scheduler and harvester with zero, one, multiple and duplicate reports, including worker reuse counts and sidecar equality. `parallel_jobs.rs` checks serial versus parallel captures and incomplete checkpoint recovery. `oracle_capture/procedural/rollout/tests.rs` checks measured replay, typed clarifications and conflicting evidence. `tests/alternative_valid_agent_suite.rs` runs bounded public-agent controls with a local tokenizer fixture. Its explicit release cases require the configured checkpoint and sealed banks.
