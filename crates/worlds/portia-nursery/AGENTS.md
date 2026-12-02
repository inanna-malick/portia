# portia-nursery

This crate materializes procedural SQL worlds on SQLite and grades what an agent observed and changed. The same `ScenarioBranchTree` supplies bank export, live evaluation and calibration. The lab owns scheduling, measured worker captures and report serialization. Category worlds come from `portia-worlds-extra` through the `category` re-export.

## Generate a scenario

| Work | Entry point |
| --- | --- |
| Select a partition, channel and portfolio | `src/partition.rs` defines `WorldPartition` and `InteractionChannel`. In `src/procedural_sql/tree/portfolio.rs`, `calibration_corpus_for_channel` selects training worlds and `build_three_act_eval_portfolio_for_channel` selects evaluation worlds. Development, control and external transfer portfolios have separate constructors. |
| Change the physical database | `src/procedural_sql/schema/causal/` defines each projection's schema, records, disturbances and counterfactuals. `schema/physical/` materializes `ProceduralSqlWorld`, validates the SQLite witnesses and derives the public catalog. Reproduce a world with its recorded partition, purpose, seed and projection. |
| Author a task and its oracle | `src/procedural_sql/tasks/causal.rs` defines `CausalTurn`, `ReadObligation`, `AskGrounding` and `PredicateMutant`. Domain-specific obligations live under `tasks/causal/`. `tree/operational.rs` builds the reference steps on the materialized world. |
| Add a paired calibration intervention | Use `tree/calibration.rs` and its `operational.rs` and `receiving.rs` modules. Preserve the physical seed, channel, public request and common history of the arms when the intervention holds them fixed. Each arm retains its own episode and node coordinates. |
| Render a public request or reply | `src/procedural_sql/prompts/operational/` owns localized colleague requests, English subagent briefs, commissioning variants and operator dialogue. Bind literals through the authored task and its prompt contract. Preserve the same evidence and approval policy across channel twins. |

`ScenarioBranchTree::lineage_to` resolves the parent chain. Roots have depth zero. A child's dense node index follows its parent's index and increases depth by one. Use `write_node_pre_state_sqlite_file` and `replay_lineage_on_live_driver` for the SQLite prestate and reference replay.

## Grade a trajectory

- Start at `src/procedural_sql/oracle/grading/mod.rs::evaluate_node_submission_with_ancestry`. Supply `NodeSubmission::TurnTrace` with `TraceSteps::Recorded` for observed actions and replies. `TraceSteps::Synthetic` exercises the reference trajectory by executing actions on a shadow database. The recorded path relies on the actual tool observation, including truncation, aborted reads and operator replies.
- `oracle/grading/ledger.rs` reconstructs catalog disclosure, read cursors and earlier evidence. `grading/evidence/relations/` proves facts from visible relations. `grading/kripke/fiber.rs` checks submitted SQL and column bindings on the effective SQLite state and the declared predicate mutants. Extend the corresponding proof when adding a new permitted derivation.
- `oracle/grading/ask.rs` checks whether the public evidence supports a clarification. `grading/commit_and_veto/timeline.rs` inspects intermediate writes and their effects, including trigger changes. Keep approval, revision and veto attached to the observed proposal and database state.
- `oracle/trace.rs` defines `ObservedTurnStep`. `oracle/rubric/capture.rs::ClientVisibleSession::capture` derives the client-facing request, dialogue, outcome, and any verified bounds using observed turns and pre/post SQLite snapshots. The `ColleagueRubricEvaluator` consumes that view. Portia Lab composes the resulting reaction with `NodeEvalVerdict` in its scenario-tree reports.

## Verify a change

`tests/procedural_sql_suite.rs` exercises calibration, portfolio selection, topology and lineage replay. `tests/subagent_channel_suite.rs` checks channel contracts. `tests/external_transfer_suite.rs` checks the pinned external worlds. The crate's `oracle/grading/` and `tasks/causal/` modules contain focused unit tests for physical grading laws.

```bash
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-nursery --lib'
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-nursery --test procedural_sql_suite --test subagent_channel_suite --test external_transfer_suite'
```

Use `src/roguelite_lattice/shrinking/hylo_shrinker.rs` to minimize a failing causal pair. Retain the failing outcome and replay both projections after changing a row budget, disturbance, modifier or stress coordinate.
