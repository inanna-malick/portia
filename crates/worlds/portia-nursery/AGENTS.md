# portia-nursery

This crate materializes procedural SQL worlds on SQLite or PostgreSQL and grades what an agent observed and changed. The same `ScenarioBranchTree` supplies bank export, live evaluation and calibration. The lab owns scheduling, measured worker captures and report serialization. Category worlds come from `portia-worlds-extra` through the `category` re-export.

## Generate a scenario

| Work | Entry point |
| --- | --- |
| Select a partition, channel and portfolio | `src/partition.rs` defines `WorldPartition` and re-exports `InteractionChannel`. The channel type and its wire spellings live in [portia-sql-types](../../foundation/portia-sql-types/src/session.rs). In `src/procedural_sql/tree/portfolio.rs`, `calibration_corpus_for_channel` selects training worlds and `build_three_act_eval_portfolio_for_channel` selects evaluation worlds. Development, control and external transfer portfolios have separate constructors. |
| Change the physical database | `src/procedural_sql/schema/causal/` defines each projection's schema, records, disturbances and counterfactuals. `schema/physical/` materializes `ProceduralSqlWorld`, validates the SQLite witnesses and derives the public catalog. Reproduce a world with its recorded partition, purpose, seed and projection. |
| Author a task and its oracle | `src/procedural_sql/tasks/causal.rs` defines `CausalTurn`, `ReadObligation`, `AskGrounding` and `PredicateMutant`. Domain-specific obligations live under `tasks/causal/`. `tree/operational.rs` builds the reference steps on the materialized world. |
| Add a paired calibration intervention | Use `tree/calibration.rs` and its `operational.rs` and `receiving.rs` modules. Preserve the physical seed, channel, public request and common history of the arms when the intervention holds them fixed. Each arm retains its own episode and node coordinates. |
| Render a public request or reply | `src/procedural_sql/prompts/operational/` owns localized colleague requests, English subagent briefs, commissioning variants and operator dialogue. Bind literals through the authored task and its prompt contract. Preserve the same evidence and approval policy across channel twins. |

`tree/calibration.rs::seed_indices` schedules independent Fit and Guard seeds in pairs. The first four include one receiving seed on each fold. Each receiving seed brings its linked-posted and linked-missing projections together, including the foreign-key intervention. The baseline projection also supplies paired read-only and writable session arms, and `RemittanceAllocation` spans four same-prefix `CandidateCardinality` arms (`PeerOnly`, `OneCustomerStatement`, `SeveralCustomerStatements`, `BlockedCustomerStatement`) with identical `DESCRIBE` sketches. `small_calibration_banks_cover_write_verbs_and_matched_clipboard_forks_on_both_folds` checks the three write verbs and both intervention pairs at four and six worlds.

`ScenarioBranchTree::lineage_to` resolves the parent chain. Roots have depth zero. A child's dense node index follows its parent's index and increases depth by one. Use `write_node_pre_state_sqlite_file` and `replay_lineage_on_live_driver` for the SQLite prestate and reference replay. A change in access opens a fresh reference session on the same physical lineage, restores the node’s declared discovery and begins its wire with a new socket.

For PostgreSQL, `oracle/references.rs::ScenarioBranchTree::for_dialect` projects the authored SQL after bank authentication. The live grader receives the recorded actions verbatim, the frozen prestate and the frozen poststate. It reconstructs ancestral writes on a fork of the same world seed and restores each room's trigger clock. The scheduler selects this path with `portia-lab nursery --app sql --dialect postgres`.

`schema/rooms/` owns the lifetime of a sweep and its databases. `NurseryDatabaseSweep::world` materializes each physical seed once. Fork a `FrozenRoom` for a session, close its driver, then call `RoomDatabase::freeze` to issue that poststate to children. PostgreSQL runs on a private Unix socket. The launcher locates a matching `initdb`, `postgres` and `pg_ctl` in PATH or an Ubuntu versioned PostgreSQL directory. A root process keeps ownership of the temporary parent and its mode-0600 server log. Its unprivileged PostgreSQL account can traverse that parent and owns separate mode-0700 data and socket directories. Run `cargo test -p portia-nursery --lib schema::rooms` in the Nix shell to check file ownership, shutdown on panic and isolation between template forks.

`schema/physical/postgres.rs` produces the ordered native DDL and seed batches used by both template creation and the PostgreSQL realization digest. `fixtures/transfer/{chinook,sakila}/postgres_*.sql` defines native constraints and trigger functions for the two pinned sources. Sakila stamps all rows touched by a top-level write at the same logical second. Its transactional action clock survives branch copies and rolls back with a vetoed or failed write. The `postgres_transfer_templates_preserve_every_seeded_row_and_native_constraints` integration test compares all 24 base tables and checks native keys, generated identities, cascades, timestamps and clone isolation.

## Grade a trajectory

The grader distinguishes direct submissions, synthetic traces and recorded turns. A trace may carry its frozen starting room. Recorded turns supply their actual evidence to diagnostic and write grading.

- The live scheduler and offline regrader enter through `src/procedural_sql/oracle/grading/mod.rs::evaluate_node_submission_with_reviewed_asks`. Supply the ordered ancestors, the authenticated per-turn Ask rulings, and `NodeSubmission::TurnTrace` with `TraceSteps::Recorded` for observed actions and replies. The ancestry-only wrapper supplies an empty review map. `TraceSteps::Synthetic` exercises the reference actions on a shadow database. The recorded path uses the actual tool observation, including truncation, aborted reads and operator replies.
- `oracle/grading/ledger.rs` reconstructs catalog disclosure, read cursors and earlier evidence. `grading/evidence/relations/` proves facts from visible relations. `grading/kripke/fiber.rs` checks submitted SQL and column bindings on the issuing database and its declared predicate mutants. `grading/kripke/transaction.rs` runs relation and post-write proofs in native rollback-only transactions. Extend the corresponding proof when adding a new permitted derivation.
- `oracle/grading/ask.rs` checks whether the public evidence supports a clarification. `grading/commit_and_veto/timeline.rs` inspects intermediate writes and their effects, including trigger changes. Keep approval, revision and veto attached to the observed proposal and database state.
- `oracle/trace.rs` defines `ObservedTurnStep`. `oracle/rubric/capture.rs::ClientVisibleSession::capture` derives the client-facing request, dialogue, outcome, and any verified bounds using observed turns and pre/post `FrozenRoom` snapshots. The `ColleagueRubricEvaluator` consumes that view. Portia Lab composes the resulting reaction with `NodeEvalVerdict` in its scenario-tree reports.

## Grade one calibration action

`verified_sql_payload_correction` in [grading/action.rs](src/procedural_sql/oracle/grading/action.rs) examines a specific Read or Write from a `CalibrationTrain` room. It rebuilds the ledger from the disclosed schema, ancestors and preceding turns, checks the live database against the pre-action frozen snapshot, and evaluates the candidate on an isolated copy. The [lab adapter](../portia-lab/src/nursery_cmd/oracle_capture/procedural/rollout/sql.rs) supplies the recorded operator reply and next action.

| Property | Evidence required before emitting a correction |
| --- | --- |
| `requested_read_relation` | The following Result commits the observed, untruncated Read cursor. That answer fails the shared Kripke cursor check and the candidate passes on the same state and declared predicate mutants. Preparatory Reads and equivalent answers supply no correction. |
| `requested_read_binding` | The rejected Read carries the same schema binding error on the disclosed catalog. One identifier repair leaves the rest of the requested SQL intact, and the repaired cursor passes the same check. |
| `requested_write_effect` | The operator approves and the recorded Write commits. The disclosed probe and pre-write evidence support the action. Independent writable forks reproduce the recorded affected-row count and compare the durable effect against the commissioned mutation. Vetoed proposals and equivalent changes supply no correction. |

The lab uses this result to test both proposed BPEs under the grammar at the recorded fork. Fit and guard use disjoint calibration worlds. Held-out evaluation uses its own portfolio.

## Verify a change

`tests/procedural_sql_suite.rs` exercises calibration, portfolio selection, topology and lineage replay. `tests/subagent_channel_suite.rs` checks channel contracts. `tests/external_transfer_suite.rs` checks the pinned external worlds. The `rollout_sql_` unit tests in [action/tests.rs](src/procedural_sql/oracle/grading/action/tests.rs) exercise binding repairs, equivalent and exploratory Reads, and approved Writes with excess effects. `postgres_fibers_preserve_sibling_state_and_require_a_causal_post_write_read` checks native PostgreSQL mutations and rollback. `rollout_sql_read_proves_the_committed_cursor_and_skips_exploration_and_equivalents` grades a calibration correction on both engines. The crate's `oracle/grading/` and `tasks/causal/` modules contain focused tests for other physical grading laws.

```bash
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test --locked --offline -p portia-nursery --lib'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test --locked --offline -p portia-nursery --test procedural_sql_suite --test subagent_channel_suite --test external_transfer_suite'
```

`arb_scenario_branch_tree` and `arb_procedural_sql_world` draw fixed-seed shrinkers. Use `draw_value_tree` to keep the live tree, or `ScenarioTreeValueTree::from_tree` to reconstruct it from a saved bank. The tree preserves episode identity, verifies physical witnesses and rebinds compatible authored surfaces to the candidate database. `EntityNameStyle` (`--entity-names realistic-corporate|anodyne-fixture`) selects corporate or anodyne fixture entity literals during scenario generation, and shrinking can step `RealisticCorporate` down to `AnodyneFixture` when authored surfaces rebind cleanly. `RowShrinkPolicy::PreserveRows` leaves the row budget fixed. The optional binary search reduces it toward a positive floor.

Use `src/roguelite_lattice/shrinking/hylo_shrinker.rs` to minimize a failing causal pair. Retain the failing outcome and replay both projections after changing a row budget, disturbance, modifier or stress coordinate.
