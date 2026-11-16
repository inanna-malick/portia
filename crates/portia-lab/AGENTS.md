# `portia-lab` — Agent Map (`crates/portia-lab/AGENTS.md`)

`portia-lab` is the evaluation and calibration CLI crate for Portia, exposing a single unified subcommand: `portia-lab nursery`. It drives two domain harnesses:

1. **Procedural SQL Scenario-Tree Engine (`--app sql` & `--oracle-capture-out`):** Multi-turn counterfactual branching evaluation (`ScenarioBranchTree`), optional `luna` / `openai` natural-language prompt rewriting, shadow-SQLite `NodeOracleSpec` grading, self-contained `ForensicFailurePacket` retention, and 20-rule `OrientTrunk` + `ModePayload` + `ModePlan` activation capture.
2. **Rust AST Daily-Driver Harness (`--app rust-ast`):** Multi-turn `tree-sitter-rust` + `syn` + `rustc --test` coding episodes (`LiveRustAstDailyDriver`).

---

## Single-Tree Architecture Rule

- **One SQL evaluation runner:** `src/nursery_cmd/scenario_tree/` is the single SQL evaluation path across all `--synth-user` modes (`deterministic`, `oracle`, `luna`, `openai`) and all `--scale-band` settings (`stratified`, `sub-sweet-spot`, `sweet-spot`, `deep-dungeon`, `boss-floor` -> `Option<BiasedScaleBand>`). `AppType::Sql` is hard-rejected from legacy non-tree runners.
- **One SQL calibration harvester:** `src/nursery_cmd/oracle_capture/procedural.rs` harvests on-policy `(pre_mlp, residual)` states strictly from `WorldPartition::CalibrationTrain` procedural trees (`--episodes 1..=12`, enforced by `MAX_ORACLE_TRAIN_EPISODES = 12`), keeping `WorldPartition::HeldOutEval` worlds disjoint.
- **No parallel SQL harnesses or canned prompt lists:** Never add separate SQL subcommands, hand-scripted scenario lists, or parallel beam-tree runners. Add new schema, query, or stress axes directly to `portia_nursery::procedural_sql`.
- **Exact `H = 0` checks over substring blacklists:** Validate prompts and outputs with real parsers (`sqlparser`, `portia-sql` binders, `tree-sitter-rust`, `syn`, `rustc`, shadow-SQLite `TableDiff`) rather than English word blacklists or LOC assertions.

---

## Module Map (`<= 8` `.rs` Files per Directory)

- `src/lab_cli/` (`mod.rs`, `runner.rs`, `tests.rs`) — `clap` definition for `portia-lab nursery` (`--episodes`, `--app`, `--synth-user`, `--scale-band`, `--self-check`, `--seed`, `--only-episode`, `--only-node`, `--blind-schema`, `--failures-jsonl`, `--model`, `--model-family`, `--allow-cartridge-model-mismatch`, `--trace-jsonl`, `--cartridge`, `--worker-cmd`, `--openai-model`, `--max-turns`, `--followup-waves`, `--branch-factor`, `--beam-width`, `--user-turns`, `--max-nodes`, `--luna-concurrency`, `--coroner`, `--out-json`, `--oracle-capture-out`, `--target-layer`, `--jobs`).
  - *Dispatch precedence:* `--oracle-capture-out` returns early at the top of `execute_lab_command` (always harvesting SQL `CalibrationTrain` worlds); `--synth-user oracle` automatically enables CPU `effective_self_check`.
- `src/nursery_cmd/`
  - `mod.rs` — Shared CLI filter enums (`NurseryAppFilter`, `NurserySynthMode`), `parse_nursery_scale_band` / `format_scale_band_cli_slug` (`Option<BiasedScaleBand>`), and `RustAstHylo` coordinate helpers.
  - `turn_step.rs` — Incremental ChatML wire delta stepper (`NurseryTranscriptStepper`) and `WorkerTurnDecisionSource`.
  - `scenario_tree/`
    - `mod.rs` — `ProceduralTreeRunConfig`, `ScenarioNodeReceipt`, `ProceduralTreeSweepReport`.
    - `scheduler.rs` — BFS depth-by-depth scheduler driving `--jobs` prewarmed Qwen workers, optional `--beam-width K` pruning (retaining up to `K` nodes per depth, prioritizing passing branches first), `--only-episode` / `--only-node` single-path replay, `--coroner` post-mortems (active when a rewrite/OpenAI transport is configured), and buffered `--failures-jsonl` output.
    - `node_runner.rs` — Per-node `.sqlite` pre-state materialization, warm `EpisodeWireSpan` KV replay, effective turn floor `max(max_turns, table_count + 8)`, live `EpisodeMachine` vs. `--self-check` execution, and shadow-SQLite `evaluate_node_submission` grading.
    - `luna_rewriter.rs` — `SharedRewriteTransport` (`CodexExecChatTransport` for `luna`, `AutoOpenAiTransport` for `openai`, or unit-test mock transports) rewriting `ScenarioBranchNode` specs into idiomatic 8-language human requests (`sqlparser` bare-SQL check + `blind_schema` identifier isolation) and `diagnose_failed_scenario_packet`.
    - `forensics.rs` — Self-contained `ForensicFailurePacket` construction, `<= 512`-char head+tail mid-turn abort payload previews, and expected-vs-actual `TableDiff` extraction.
  - `oracle_capture/`
    - `mod.rs`, `rule.rs`, `parallel.rs` — End-to-end capture orchestration (`MAX_ORACLE_TRAIN_EPISODES = 12`, `widened_slots = 128`), `--jobs` shard execution + row-index rebasing, pure-Rust checkpoint geometry extraction, and `<out>.activations.safetensors` sidecar emission (`< 500 KB` JSON).
    - `procedural.rs` — `CalibrationTrain` `ScenarioBranchTree` traversal, ancestor fast-forwarding via `rule.natural_plan_line()`, optional `luna`/`openai` prompt rewriting, and `OnPolicyOracleHarvester` turn capture.
    - `harvester.rs`, `obligations.rs`, `contract_tests.rs` — Turn-local activation deduplication and 20-rule unimodal `OrientTrunk` (`40` slots, `theta_rad = 0.65`) + `ModePayload` (`NON_WILDCARD_SELECT_STARTER_TOKEN_IDS`) + `ModePlan` obligation assembly.
  - `offline_sweep/` — Pure-driver `RustAstHylo` episode runner (`execute_rust_ast_hylo_nursery_episode`) and deterministic `RustAstHylo` reference policy (sequential across episodes).
  - `tests/` — 8 in-module test files (`luna_rewriter_tests.rs`, `scenario_tree_and_lexicon.rs`, `worker_and_cli_tests.rs`, `oracle_capture_tests/`, etc.).
- `src/rust_driver/` (`mod.rs`, `domain_env.rs`, `hylo_fanout.rs`, `turn_exec.rs`, `tests.rs`) — `LiveRustAstDailyDriver` implementing `EpistemicDomainEnv` over Rust `todo!()` skeletons with `rustc` verification.
- `src/synth_user/` — `transport_codex.rs` (`codex exec`), `transport_http.rs`, `openai_env/` (`coroner.rs`, `dynamic_schema.rs`, `prompt_builders.rs`, `three_stance.rs`), `deterministic_env.rs`, `domain_grounding.rs`, `episode_runner.rs`, and `tests/`.
- `src/worker_pool.rs` — Shared Tokio runtime and prewarmed `StdioQwenWorkerClient` slot pool.
- `tests/` — Integration suites (`roguelite_workflow_proptest.rs`, `proptest_transcript_stepper_and_oracle_seam.rs`, `rust_ast_worker_bridge.rs`).

---

## Trunk-Grafting Guidance & Invariants

1. **Train vs. Eval Episode Disjointness (`MAX_ORACLE_TRAIN_EPISODES = 12` in `oracle_capture/rule.rs`):** Calibration harvests cap `--episodes` at `12` on `WorldPartition::CalibrationTrain`, and `nursery_cmd/mod.rs` offsets `HeldOutEval` coordinates starting at index `12`; never raise one without maintaining disjointness.
2. **Positional Slot Allocation (`oracle_capture/obligations.rs`):** `OrientTrunk` reserves `[0 .. 2 * OracleRule::ALL.len())` (`40` slots), and `ModePayload` / `ModePlan` allocate sequentially from `payload_slot_base = 40` within `widened_slots = 128`. Note also that `NON_WILDCARD_SELECT_STARTER_TOKEN_IDS` holds Qwen3.5-specific BPE token IDs and must be refreshed if supporting a non-Qwen3.5 tokenizer.
3. **Turn Budget Floor (`scenario_tree/node_runner.rs:55`):** `effective_node_turn_budget` computes `max(configured_max_turns, table_count + 8)` so wide `12..20`-table schemas never starve during `DESCRIBE` discovery.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=24 cargo test -p portia-nursery -p portia-lab"
```
