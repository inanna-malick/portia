# portia-lab — unified CLI and procedural nursery

`src/main.rs` parses `LabCli`. `src/lab_cli/mod.rs` owns the clap command surface. `nursery_mode.rs` validates and lowers arguments, `nursery_run.rs` executes them, and `dispatch.rs` routes lab commands to the domain libraries. Preserve existing flags, defaults and `src/lib.rs` public re-exports.

- `portia-lab wsm`: see `../portia-wsm/AGENTS.md`. `nursery_cmd::category` re-exports its stream engine; do not create another implementation here.
- Rust AST sessions and fixtures come directly from `portia_worlds_extra::rust_ast`; see the [worlds module map](../portia-worlds-extra/AGENTS.md).
- `portia-lab {flight,gym,trace}`: see `../portia-exo-lab/AGENTS.md`. It also owns the shared worker runtime and pooling code.
- `src/nursery_cmd/scenario_tree/`: procedural SQL bank I/O, BFS scheduling, shadow-database grading, world/lineage snapshots, playtests and regrading. `progress.rs` reports every tenth completion or the first completion after 60 seconds of silence. By default it writes only to stderr. `--progress-file PATH` opts into atomic JSON snapshots on a separate writer; neither sink gates worker checkout or wave dispatch. The CLI rejects exact path conflicts before execution and leaves `{"status":"completed"}` at the requested path after success, even if no tick fired. `--out-json` never implies a progress file. The Luna rewriter retries child prompts that reuse a stale ancestor filter literal; paired rewrites validate both lineages. Extend the existing generator, not fixed prompt lists.
- `src/nursery_cmd/oracle_capture/`: on-policy, calibration-only activation harvests and positional slot obligations.
- `src/nursery_cmd/tests/playtest_cases/`: session lineage and archive regressions for the Markov playtest fixture.
- `src/synth_user/`: deterministic, Luna and OpenAI transports, rewrites and coroner integration.
- `src/lab_cli/runner.rs`: Rust AST sweeps and combined nursery reports. `tests.rs` exercises the real unified parser and dispatch modes.

## Trunk-Grafting Guidance & Invariants

- `scenario_tree/twinned_bank.rs` checks tree/world, coordinate, task and difficulty parity, rewrites each channel with its own directives, and H=0 verifies **both** banks before replacing either JSON file. Task identity excludes only the channel-specific `Revise.operator_note`; the operation and revision delta must match. Each destination is replaced atomically, not the pair as a transaction. Use `--channel colleague --act three-act --save-bank-json HUMAN --save-subagent-twin-json IPC --bank-only`; single episodes, calibration and canary splices are not valid twin inputs.
- `--difficulty-tier easy,medium` (also repeatable) selects SQL rooms by the nursery classifier. The scheduler runs their ancestor closure, but counts only selected rooms. `episodes[].lineage_setup` keeps the unscored ancestor turns for snapshot reconstruction on regrade. Both live and regraded reports derive `by_difficulty_tier` from node receipts and include all four tiers, including zero-count rows.

1. **Train vs. Eval Episode Disjointness (`MAX_ORACLE_TRAIN_EPISODES = 26` in `oracle_capture/rule.rs`):** Calibration harvests cap `--episodes` at `26` (`TRAIN_DOMAIN_COUNT = 26`) on `WorldPartition::CalibrationTrain`, and `nursery_cmd/mod.rs` offsets `HeldOutEval` coordinates starting at index `26`; never raise one without maintaining disjointness.
2. **1-Tree-Per-Unit `CalibrationPrefixSlotCache` & `canonical_room_wires` Determinism (`oracle_capture/procedural.rs`, `parallel.rs`):** Each `ProceduralHarvestWorkUnit` spans 1 full `ScenarioBranchTree` (`0..node_count`) with `harvester.reset_world_prefix_cache()` at tree boundaries so `--jobs 1` and `--jobs N` produce byte-identical activation sidecars and compiled manifests.
3. **Positional Slot Allocation (`oracle_capture/obligations.rs`):** `OrientTrunk` reserves `[0 .. 2 * EpistemicRuleTag::ALL.len())` (`40` slots), and `ModePayload` / `ModePlan` allocate sequentially from `payload_slot_base = 40` within `widened_slots = 128`.
4. **Turn Budget Floor (`scenario_tree/node_runner/mod.rs`):** `effective_node_turn_budget` computes `max(configured_max_turns, table_count + 12)` so wide `12..22`-table schemas never starve during `DESCRIBE` discovery.
5. **Subgame-Markov Pre-State & Disposable-Clone `Revise` Grading (`node_runner/`, `playtest/mod.rs`, `forensics.rs`):** Until the first durable commit, the guard compares target tables and primary keys on disposable clones. Without a stable key it compares the full multiset of added and removed rows. A proposal consumes `Revise` only when the driver reports `WriteRevised`; a binder rejection or SQLite error leaves it pending. After revision, reproducing the initial snapshot is vetoed. Other candidates are checked against the revised reference, including its trigger effects. Later writes use the ordinary confirmation policy. Internal clone, snapshot and reference SQL errors propagate.
6. **Warm Lineage Continuity, Fail-Closed `Luna` Preflight, `--structural-only`, & `BoundedSemaphore(3)` (`node_runner/`, `scheduler.rs`, `rubric/mod.rs`, `regrade/mod.rs`, `transport_codex.rs`):** Official (`!self_check && !structural_only`) sweeps run `preflight_verify_official_sweep_judge` (`codex login status`) before spawning workers, cap live `codex exec` subprocesses at `3` process-wide permits acquired only after disk-cache misses, and gate warm KV continuation on `final_verdict.is_pass()` (`Friction` preserves live KV across `d + 1`; `Misled` forces `CheckpointRescued`, and live children after an ancestor rescue record `LineageContinuity::LiveAfterAncestorRescue`). Headless GPU sweeps may pass `--structural-only` (`GradingMode::Structural`, `0` Codex credentials on remote GPU hosts) and subsequently upgrade all passing rooms to official `Luna` verdicts locally via `PORTIA_JUDGE_UNGRADED=1 portia-lab nursery --from-report-json <RAW.JSON> --load-bank-json <BANK.JSON>` (re-running `--only-episode` if any non-leaf flips from `Structural` pass to `Misled`).

## Verification

The trace CLI tests run the real Python Parquet writer and DuckDB query bridge. If they fail with `ModuleNotFoundError` in a fresh worktree, restore the worker environment from the checked-in lockfile (`nix-shell --run 'uv sync --frozen'`) before rerunning Cargo. Do not skip the trace tests.

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-lab"
```

Nursery oracle capture builds typed SQL scale plans via `portia_sql::recipes` before serializing the capture. Compile those captures with the same SQL plan validator as the CLI.
