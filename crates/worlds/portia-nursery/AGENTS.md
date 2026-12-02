# portia-nursery

This crate materializes procedural SQL worlds on SQLite and grades what an agent observed and changed. The same `ScenarioBranchTree` supplies bank export, live evaluation and calibration. The lab owns scheduling, measured worker captures and report serialization. Category worlds come from `portia-worlds-extra` through the `category` re-export.

## Generate a scenario

| Work | Entry point |
| --- | --- |
| Select a partition, channel and portfolio | `src/partition.rs` defines `WorldPartition` and re-exports `InteractionChannel`. The channel type and its wire spellings live in [portia-sql-types](../../foundation/portia-sql-types/src/session.rs). In `src/procedural_sql/tree/portfolio.rs`, `calibration_corpus_for_channel` selects training worlds and `build_three_act_eval_portfolio_for_channel` selects evaluation worlds. Development, control and external transfer portfolios have separate constructors. |
| Change the physical database | `src/procedural_sql/schema/causal/` defines each projection's schema, records, disturbances and counterfactuals. `schema/physical/` materializes `ProceduralSqlWorld`, validates the SQLite witnesses and derives the public catalog. Reproduce a world with its recorded partition, purpose, seed and projection. |
| Author a task and its oracle | `src/procedural_sql/tasks/causal.rs` defines `CausalTurn`, `ReadObligation`, `AskGrounding` and `PredicateMutant`. Domain-specific obligations live under `tasks/causal/`. `tree/operational.rs` builds the reference steps on the materialized world. |
| Add a paired calibration intervention | Use `tree/calibration.rs` and its `operational.rs` and `receiving.rs` modules. Preserve the physical seed, channel, public request and common history of the arms when the intervention holds them fixed. Each arm retains its own episode and node coordinates. |
| Render a public request or reply | `src/procedural_sql/prompts/operational/` owns localized colleague requests, English subagent briefs, commissioning variants and operator dialogue. Bind literals through the authored task and its prompt contract. Preserve the same evidence and approval policy across channel twins. |

`ScenarioBranchTree::lineage_to` resolves the parent chain. Roots have depth zero. A child's dense node index follows its parent's index and increases depth by one. Use `write_node_pre_state_sqlite_file` and `replay_lineage_on_live_driver` for the SQLite prestate and reference replay.

## Grade a trajectory

- The live scheduler and offline regrader enter through `src/procedural_sql/oracle/grading/mod.rs::evaluate_node_submission_with_reviewed_asks`. Supply the ordered ancestors, the authenticated per-turn Ask rulings, and `NodeSubmission::TurnTrace` with `TraceSteps::Recorded` for observed actions and replies. The ancestry-only wrapper supplies an empty review map. `TraceSteps::Synthetic` exercises the reference actions on a shadow database. The recorded path uses the actual tool observation, including truncation, aborted reads and operator replies.
- `oracle/grading/ledger.rs` reconstructs catalog disclosure, read cursors and earlier evidence. `grading/evidence/relations/` proves facts from visible relations. `grading/kripke/fiber.rs` checks submitted SQL and column bindings on the effective SQLite state and the declared predicate mutants. Extend the corresponding proof when adding a new permitted derivation.
- `oracle/grading/ask.rs` checks whether the public evidence supports a clarification. `grading/commit_and_veto/timeline.rs` inspects intermediate writes and their effects, including trigger changes. Keep approval, revision and veto attached to the observed proposal and database state.
- `oracle/trace.rs` defines `ObservedTurnStep`. `oracle/rubric/capture.rs::ClientVisibleSession::capture` derives the client-facing request, dialogue, outcome, and any verified bounds using observed turns and pre/post SQLite snapshots. The `ColleagueRubricEvaluator` consumes that view. Portia Lab composes the resulting reaction with `NodeEvalVerdict` in its scenario-tree reports.

## Grade one calibration action

`verified_sql_payload_correction` in [grading/action.rs](src/procedural_sql/oracle/grading/action.rs) examines a specific Read or Write from a `CalibrationTrain` room. It rebuilds the ledger from the disclosed schema, ancestors and preceding turns, checks the live database against the pre-action SQLite snapshot, and evaluates the candidate on an isolated copy. The [lab adapter](../portia-lab/src/nursery_cmd/oracle_capture/procedural/rollout/sql.rs) supplies the recorded operator reply and next action.

| Property | Evidence required before emitting a correction |
| --- | --- |
| `requested_read_relation` | The following Result commits the observed, untruncated Read cursor. That answer fails the shared Kripke cursor check and the candidate passes on the same state and declared predicate mutants. Preparatory Reads and equivalent answers supply no correction. |
| `requested_read_binding` | The rejected Read carries the same schema binding error on the disclosed catalog. One identifier repair leaves the rest of the requested SQL intact, and the repaired cursor passes the same check. |
| `requested_write_effect` | The operator approves and the recorded Write commits. The disclosed probe and pre-write evidence support the action. Separate SQLite copies reproduce the recorded affected-row count and compare the durable effect against the commissioned mutation. Vetoed proposals and equivalent changes supply no correction. |

The lab uses this result to test both proposed BPEs under the grammar at the recorded fork. Fit and guard use disjoint calibration worlds. Held-out evaluation uses its own portfolio.

## Verify a change

`tests/procedural_sql_suite.rs` exercises calibration, portfolio selection, topology and lineage replay. `tests/subagent_channel_suite.rs` checks channel contracts. `tests/external_transfer_suite.rs` checks the pinned external worlds. The `rollout_sql_` unit tests in [action/tests.rs](src/procedural_sql/oracle/grading/action/tests.rs) exercise binding repairs, equivalent and exploratory Reads, and approved Writes with excess effects. The crate's `oracle/grading/` and `tasks/causal/` modules contain focused tests for other physical grading laws.

```bash
nix-shell --run 'CUDA_VISIBLE_DEVICES="" CARGO_BUILD_JOBS=2 cargo test --locked --offline -p portia-nursery --lib'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" CARGO_BUILD_JOBS=2 cargo test --locked --offline -p portia-nursery --test procedural_sql_suite --test subagent_channel_suite --test external_transfer_suite'
```

Use `src/roguelite_lattice/shrinking/hylo_shrinker.rs` to minimize a failing causal pair. Retain the failing outcome and replay both projections after changing a row budget, disturbance, modifier or stress coordinate.
