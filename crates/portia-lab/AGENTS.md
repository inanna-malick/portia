# `portia-lab` — Agent Map (`crates/portia-lab/AGENTS.md`)

`portia-lab` is the evaluation and calibration CLI crate for Portia, exposing a single unified subcommand: `portia-lab nursery`. It drives two domain harnesses:

1. **Procedural SQL Scenario-Tree Engine (`--app sql` & `--oracle-capture-out`):** Multi-turn counterfactual branching evaluation (`ScenarioBranchTree`), optional `luna` / `openai` natural-language prompt rewriting, shadow-SQLite `NodeOracleSpec` grading, self-contained `ForensicFailurePacket` retention, and 20-rule `OrientTrunk` + `ModePayload` + `ModePlan` activation capture.
2. **Rust AST Daily-Driver Harness (`--app rust-ast`):** Multi-turn `tree-sitter-rust` + `syn` + `rustc --test` coding episodes (`LiveRustAstDailyDriver`).

---

## Single-Tree Architecture Rule

- **One SQL evaluation runner:** `src/nursery_cmd/scenario_tree/` is the single SQL evaluation path across all `--synth-user` modes (`deterministic`, `oracle`, `luna`, `openai`), all `--act` 3-Act Roguelite curriculum suites (`early`, `main`, `xhard`, `xhard-enterprise`, `xhard-dungeon`, `three-act` / `all-acts`), cached scenario banks (`--save-bank-json` / `--load-bank-json`), and all `--scale-band` settings (`stratified`, `sub-sweet-spot`, `sweet-spot`, `deep-dungeon`, `boss-floor` -> `Option<BiasedScaleBand>`). `AppType::Sql` is hard-rejected from legacy non-tree runners.
- **Schema visibility and cached prose:** `--blind-schema` constructs blind sessions before task and hazard synthesis for act, branching, playtest and calibration runs. A selected named lineage in a saved bank requires an explicit Luna/OpenAI rewrite to regenerate blind canonical requests and reference traces. Compatible rewritten rooms keep their recorded prose and canonical intents. Matched clarification siblings share one user rewrite, and their anaphoric children share a second rewrite validated against both histories. Detective, ambiguous and memory-dependent prompts withhold protected keys and groups from rewrite context, retries and output.
- **One SQL calibration harvester:** `src/nursery_cmd/oracle_capture/procedural.rs` harvests on-policy `(pre_mlp, residual)` states strictly from `WorldPartition::CalibrationTrain` procedural trees (`--episodes 1..=26`, enforced by `MAX_ORACLE_TRAIN_EPISODES = 26`, defaulting to the 24-world `build_calibration_corpus_v2` weighted 3-archetype + `SELECT *` fanout when `--scale-band` is stratified), keeping `WorldPartition::HeldOutEval` worlds disjoint.
- **No parallel SQL harnesses or canned prompt lists:** Never add separate SQL subcommands, hand-scripted scenario lists, or parallel beam-tree runners. Add new schema, query, or stress axes directly to `portia_nursery::procedural_sql`.
- **Exact `H = 0` checks over substring blacklists:** Validate prompts and outputs with real parsers (`sqlparser`, `portia-sql` binders, `tree-sitter-rust`, `syn`, `rustc`, shadow-SQLite `TableDiff`) rather than English word blacklists or LOC assertions.

---

## Module Map (`<= 8` `.rs` Files per Directory)

- `src/lab_cli/` (`mod.rs`, `runner.rs`, `tests.rs`) — `clap` definition for `portia-lab nursery` (`--episodes`, `--app`, `--synth-user`, `--scale-band`, `--act`, `--build-calibration-bank`, `--save-bank-json`, `--bank-only`, `--load-bank-json`, `--self-check`, `--seed`, `--only-episode`, `--only-node`, `--blind-schema`, `--failures-jsonl`, `--model`, `--model-family`, `--allow-cartridge-model-mismatch`, `--trace-jsonl`, `--cartridge`, `--worker-cmd`, `--openai-model`, `--max-turns`, `--followup-waves`, `--branch-factor`, `--beam-width`, `--user-turns`, `--max-nodes`, `--luna-concurrency`, `--coroner`, `--out-json`, `--out-md`, `--from-report-json`, `--oracle-capture-out`, `--target-layer`, `--jobs`).
  - *Dispatch precedence:* `--from-report-json` renders an existing `ProceduralTreeSweepReport` directly to `--out-md`; `--save-bank-json --bank-only` verifies every generated node on live SQLite (`H = 0`) and exits `0` without spawning GPU workers; `--oracle-capture-out` returns early at the top of `execute_lab_command` (always harvesting SQL `CalibrationTrain` worlds); `--synth-user oracle` automatically enables CPU `effective_self_check`.
- `src/nursery_cmd/`
  - `mod.rs` — Shared CLI filter enums (`NurseryAppFilter`, `NurserySynthMode`, `NurseryActFilter`), `parse_nursery_act_filter`, `parse_nursery_scale_band` / `format_scale_band_cli_slug` (`Option<BiasedScaleBand>`), and `RustAstHylo` coordinate helpers.
  - `turn_step.rs` — Incremental ChatML wire delta stepper (`NurseryTranscriptStepper`) and `WorkerTurnDecisionSource`.
  - `scenario_tree/`
    - `mod.rs`, `bank_io.rs`, `markdown_appendix.rs` — `ProceduralTreeRunConfig`, `NurseryScenarioBankJson` (`portia-nursery-bank-v2` + `H = 0` live-SQLite verification), `BucketStats` (`passed`, `perfect`, `cleared`, `unbroken_passed`, `unbroken_pass_rate`), `ScenarioNodeReceipt` (`unbroken_lineage`, `verdict_tier`, `clearance_notes`, `act`, `act_flavor`, `schema_archetype`, `persona`, `modifiers`), `ProceduralTreeSweepReport` (`by_act`, `by_act_flavor`, `by_archetype`), and `render_markdown_appendix()` (`docs/eval_data/*_data.md` emitter).
    - `scoreboard/` and `regrade/` — structural leaf and matched-pair passage/coverage, plus historical grading on isolated snapshots reconstructed from recorded writes and checkpoint entries.
    - `scheduler.rs` — BFS depth-by-depth scheduler driving `--jobs` prewarmed Qwen workers across `--act` portfolios, `--load-bank-json` cached banks, or $O(b^d)$ trees, optional `--beam-width K` pruning, `--only-episode` / `--only-node` single-path replay, `--coroner` post-mortems, and buffered `--failures-jsonl` output.
    - `node_runner.rs` — Per-node `.sqlite` pre-state materialization (`ep{ep}_node_{nid}_pre.sqlite`), warm `EpisodeWireSpan` KV replay across all passed ancestors (including `ChitchatAsk` greetings), deterministic ancestor `reference_steps` wire synthesis for checkpoint rescue (`!parent.parent_passed` or direct `depth > 0` entry), effective turn floor `max(max_turns, table_count + 12)`, live `EpisodeMachine` vs. `--self-check` execution, and Subgame-Markov shadow-SQLite `evaluate_node_submission` grading.
    - `luna_rewriter.rs` — `SharedRewriteTransport` (`CodexExecChatTransport` for `luna`, `AutoOpenAiTransport` for `openai`, or unit-test mock transports) rewriting `ScenarioBranchNode` specs into idiomatic 8-language human requests conditioned on `PersonaCard` + `ModifierCard` directives (`sqlparser` bare-SQL check + `blind_schema` identifier isolation) and `diagnose_failed_scenario_packet`.
    - `forensics.rs` — Self-contained `ForensicFailurePacket` construction, `<= 512`-char head+tail mid-turn abort payload previews, and Subgame-Markov expected-vs-actual `TableDiff` extraction (`open_node_effective_pre_state_backend`).
    - `playtest.rs` — Blind turn-by-turn interactive scenario-path playtester (`--playtest-dir <DIR>` + `--playtest-mode` / `--playtest-payload`) over `active_room_pre.sqlite` + `active_room.sqlite`, multi-beat `Mode::Ask -> CLARIFIED -> Mode::Write -> Mode::Result` clarification turns, `LiveSqlSessionDriver`, `TurnCycleDetector`, `WriteApprovalPolicy`, and `evaluate_node_submission`.
  - `oracle_capture/`
    - `mod.rs`, `rule.rs`, `parallel.rs` — End-to-end capture orchestration (`MAX_ORACLE_TRAIN_EPISODES = 26`, `widened_slots = 128`), 1-tree-per-unit `--jobs` shard execution + `CalibrationPrefixSlotCache` per-world reset + row-index rebasing, pure-Rust checkpoint geometry extraction, `row_trajectory_ids` world-lineage tagging, and dual-layer (`activations.{aux_layer}` + `activations.{resolved_layer}`) `<out>.activations.safetensors` sidecar emission (`< 500 KB` JSON).
    - `procedural.rs` — `CalibrationTrain` `ScenarioBranchTree` (`build_calibration_corpus_v2` / `--load-bank-json`) traversal, ancestor fast-forwarding via `rule.natural_plan_line()`, optional `luna`/`openai` prompt rewriting, and `CalibrationTrajectoryVariant` turn capture. Canonical, two-hop scratchpad and warm direct-commit paths replay independent database state and retain their original Fisher world ID.
    - `harvester.rs`, `obligations.rs`, `contract_tests.rs` — Turn-local activation deduplication, 6-slot LRU `CalibrationPrefixSlotCache` reuse (`drive_calibration_turn_with_prefix_cache`), and 20-rule unimodal `OrientTrunk` (`40` slots, `theta_rad = 0.72`, `gate_target = 4.2`, `gate_neg_target = -8.3`) + `ModePayload` (`CloseTag[0]` + `Mode::Write` DML verb-starter `Opener`, preserving pure `W_0` column induction after `SELECT` and inside `<result>`) + post-catalog `plan_probe_post_catalog` (starter contrasts resolved by the checkpoint tokenizer) & sentence-punctuated `ModePlan` obligation assembly.
  - `offline_sweep/` — Pure-driver `RustAstHylo` episode runner (`execute_rust_ast_hylo_nursery_episode`) and deterministic `RustAstHylo` reference policy (sequential across episodes).
  - `tests/` — In-module test suites (`luna_rewriter_tests.rs`, `scenario_tree_and_lexicon.rs`, `subgame_markov_and_playtest_tests.rs`, `live_clarification/` (scripted live twin choices and terminal greetings), `worker_and_cli_tests.rs`, `offline_sweep_tests.rs`, `oracle_capture_tests/`).
- `src/rust_driver/` (`mod.rs`, `domain_env.rs`, `hylo_fanout.rs`, `turn_exec.rs`, `tests.rs`) — `LiveRustAstDailyDriver` implementing `EpistemicDomainEnv` over Rust `todo!()` skeletons with `rustc` verification.
- `src/synth_user/` — `transport_codex.rs` (`codex exec`), `transport_http.rs`, `openai_env/` (`coroner.rs`, `dynamic_schema.rs`, `prompt_builders.rs`, `three_stance.rs`), `deterministic_env.rs`, `domain_grounding.rs`, `episode_runner.rs`, and `tests/`.
- `src/worker_pool.rs` — Shared Tokio runtime and prewarmed `StdioQwenWorkerClient` slot pool.
- `tests/` — Integration suites (`roguelite_workflow_proptest.rs`, `proptest_transcript_stepper_and_oracle_seam.rs`, `rust_ast_worker_bridge.rs`).

---

## Trunk-Grafting Guidance & Invariants

1. **Train vs. Eval Episode Disjointness (`MAX_ORACLE_TRAIN_EPISODES = 26` in `oracle_capture/rule.rs`):** Calibration harvests cap `--episodes` at `26` (`TRAIN_DOMAIN_COUNT = 26`) on `WorldPartition::CalibrationTrain`, and `nursery_cmd/mod.rs` offsets `HeldOutEval` coordinates starting at index `26`; never raise one without maintaining disjointness.
2. **1-Tree-Per-Unit `CalibrationPrefixSlotCache` Determinism (`oracle_capture/procedural.rs`, `parallel.rs`):** Each `ProceduralHarvestWorkUnit` spans 1 full `ScenarioBranchTree` (`0..node_count`) with `harvester.reset_world_prefix_cache()` at tree boundaries so `--jobs 1` and `--jobs N` produce byte-identical activation sidecars and compiled manifests.
3. **Positional Slot Allocation (`oracle_capture/obligations.rs`):** `OrientTrunk` reserves `[0 .. 2 * OracleRule::ALL.len())` (`40` slots), and `ModePayload` / `ModePlan` allocate sequentially from `payload_slot_base = 40` within `widened_slots = 128`.
4. **Turn Budget Floor (`scenario_tree/node_runner.rs`):** `effective_node_turn_budget` computes `max(configured_max_turns, table_count + 12)` so wide `12..22`-table schemas never starve during `DESCRIBE` discovery.
5. **Subgame-Markov Pre-State Grading (`node_runner.rs`, `playtest.rs`, `forensics.rs`):** Every room snapshots its entering SQLite file (`ep{ep}_node_{nid}_pre.sqlite` in `node_runner.rs`, `active_room_pre.sqlite` in `playtest.rs`) before `LiveSqlSessionDriver` executes any turns and passes `pre_sqlite_path: Some(...)` to `evaluate_node_submission` and `compute_expected_vs_actual_diff`, preventing `Cleared` parent rooms (e.g., custom values on unmentioned `DEFAULT` columns) from poisoning child-room diffs.
6. **Warm Lineage Continuity & Unbroken Run Survival (`node_runner.rs`, `scheduler.rs`, `bank_io.rs`, `markdown_appendix.rs`):** Passed rooms (including `ChitchatAsk` / `AwaitingClarification` greetings) always append `EpisodeWireSpan`s to `next_wire`; when an ancestor fails (`!parent.parent_passed`) or `--only-node` enters `depth > 0` without live wire spans, `synthesize_checkpoint_lineage` replays ancestor `0..depth` `reference_steps` to populate warm KV history for anaphoric follow-ups while marking `ScenarioNodeReceipt::unbroken_lineage = false` so `BucketStats::unbroken_passed` separates true multi-room survival from checkpoint-rescued clears.

- Oracle capture, playtest and Rust AST session adapters pass typed operator decisions into the episode machine.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=24 cargo test -p portia-nursery -p portia-lab"
```
