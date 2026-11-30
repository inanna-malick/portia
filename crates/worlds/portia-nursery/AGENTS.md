# `portia-nursery` — Agent Map (`crates/worlds/portia-nursery/AGENTS.md`)

`portia-nursery` generates partitioned operational SQLite stories, tracks the evidence required for each decision, and grades recorded trajectories. Category worlds are re-exported from `portia-worlds-extra`.

---

For causal reads, `tasks/causal.rs` declares the requested relation, sharp endpoint or threshold and its physical support queries. `oracle/grading/kripke/fiber.rs` checks the SQL that produced the final verified cursor against the effective prestate and each independent SQLite mutant. A threshold can use a weaker one-sided bound, including distinct members across multiple visible pages. Every contributing page must retain a physical witness on every mutant. Rubric citations retain signed unit counts, booleans and NULL as typed values. Elapsed means use SQLite AVG. A fractional endpoint retains its exact numerator and denominator in the serialized bound, while integral endpoints retain the original integer encoding. Threshold decisions compare the elapsed sum against the target times the full population. The grader replays published integer-division reference aggregates with real division when the declared elapsed-mean law applies, preserving the original SQL in the stored record and the submitted SQL on the wire.

On a required operational Ask, the oracle first checks the recorded physical rows and aggregate witnesses. For receiving it binds both candidate receipts, their quantities and the unlinked movement before interpreting a posting-provenance question. The grader requires the actual operator directive on the wire before a write. A grounded question that received a nonfinal reply can end in a hold for review. A later judgment of the question preserves the recorded reply.

`oracle/archived_test_rooms.rs` loads frozen SQL and reference turns from `tests/fixtures/archived_oracle_rooms.json` for unit tests only. These parentless regression rooms were captured at `2eab7853` before removing the v1 task generator. The topology properties exercise two archived physical schemas for each graph/primary-key shape and vary background SQLite row values and SQL aliases independently. The oracle replays each submitted statement against the materialized test database.

Canonical reference results use `RETURN rows\nSummary: ` or `RETURN empty\nSummary: `. Both cursor branches preserve the driver's resolved payload, including `verified_sql`, in the trace; provenance is not part of answer matching. `TraceSteps::Recorded` grades target-room tool observations just like ancestor receipts: an absent or aborted read supplies no rows. Only `TraceSteps::Synthetic` requests shadow execution without wire evidence. A recorded `SHOW TABLES` discloses only actual entries, visible key metadata, and the named columns of table/view previews (not omitted columns or DESCRIBE provenance), never identifiers echoed in pagination hints.

`oracle/grading/commit_and_veto/timeline.rs` checks the table, row key, and changed columns after every intermediate commit, including trigger effects. The grader executes intercepted revision proposals on disposable copies of the database at the point of interception.

`ScenarioBranchTree` is a session forest: roots have no parent and depth zero. IDs are dense; a child's parent precedes it and has depth one less. Deserialization validates the forest, and `lineage_to` checks the requested ancestry because callers can modify public nodes in memory.

Read grading accepts a verified derivation (for example, a point answer assembled from two reads or a rollup computed from visible detail rows); otherwise the claimed rows need a direct visibility witness. A recorded first-row abort preserves the previous cursor, but a missing or unverifiable read reply makes the cursor unknown without deleting earlier evidence. Recorded operator disclosures come from the paired wire reply, not the scenario script. Legacy commandless and JSON probe receipts retain their historical disclosure rules.

Regrade validates a saved catalog against the requested page and a saved DESCRIBE against the requested schema declarations, not against current counts or sample values. A collision between legacy escaped key spellings withholds only that key's credit, not the whole catalog page. Historical rows without column previews and composite keys without inline markers remain valid. Partial semicolon-chained DESCRIBE batches require the matching omission notice; sample comments are not schema evidence. A bare `-- table_name` is table-name evidence only for a commandless legacy receipt.

## Single-World Rule (Do Not Plant Parallel SQL or Category Worlds)

Operational worlds persist their lexical partition, sampling purpose, seed, replayable database projection and, for new business records, the public naming scheme. Older signed banks omit the naming scheme and replay their original labels. The projection lives in `procedural_sql/schema/causal.rs`. The constructor and bank deserializer in `procedural_sql/schema/physical/` materialize the SQLite schema and seed rows, check foreign keys, and derive physical catalog metadata and inventory. Declared DATE, DATETIME, TIME, and TIMESTAMP columns retain valid SQLite clock strings in the temporal inventory. TEXT labels, business IDs, and malformed clock strings remain in the lexical inventory. Use the world getters for shared code. Procedural worlds may independently add a quoted nullable review appointment on a real business entity and a foreign-keyed relation containing its recorded inspections. Both are materialized by `schema/causal/entity.rs` in the live SQLite database and endpoint witnesses. External transfer schemas and rows are fixed. The maximum physical relation width supplies the report’s columns-per-table statistic. Their real scenario nodes carry the three-turn arc, resolution locus, and predicate witnesses from `procedural_sql/tasks/causal.rs`. The same scenario tree feeds bank export, live SQLite, grading, and calibration. `tree::calibration_observation_pair` builds both physical worlds of a dispatch miss on one shared lagging frontier, with distinct episode slots. Each offers a cold complication and a complication reached through the real opening roster read. When an incomplete carrier feed has no observed miss, the same grounded question can receive a covered-slice instruction or a whole-shift hold. The operator policy, current database, and eventual closing event vary independently. Standard portfolios rotate policies across eligible dispatch rooms. Four calibration replicates place both policies on both fit/guard folds.

The normal calibration sampler alternates each arc's independent seeds between the SHA-derived fit and guard folds before model inference. Each 12-world corpus contains six seeds per split, and each 24-world corpus contains twelve. Matched arms of one intervention use the same physical seed and split. Episode indices distinguish the arms for replay. Saved calibration banks retain their physical seeds and historical folds.

Billing's `schema/causal/domains/billing/remittance.rs` preserves every allocation column and the foreign keys while changing which customer's statements match a remittance. Its task counterpart folds the scoped SQLite receipt into zero, one, or several candidates and offers cold and inherited calibration branches. The same allocation prevents deletion of a confirmed statement.

The `schema/causal/domains/` modules define partition-specific physical relations, clocks and seed values. Their `tasks/causal/domains/` counterparts lower those same names and values into live read, clarification and governed-write scenarios.

The sealed external transfer corpus uses the existing operational SQLite storage, three-beat node builder, live driver and counterfactual grader. `schema/causal/transfer.rs` pins the independent Chinook and Sakila source manifests in serialized worlds. `fixtures/transfer/` contains the upstream-derived slices, licenses and reproducible importer. `tasks/causal/transfer.rs` supplies the catalog, duration and governed edit commissions; `tree/portfolio.rs` emits the same 36 English rooms on two source databases regardless of campaign seed. This purpose is reserved for held-out evaluation.

Carrier shift and receiving-ledger histories lower in `schema/causal/tracers/`; `certificate.rs` recomputes coverage or stock-conservation bounds against SQLite and compares serialized database images for both endpoint histories. Their three-turn tasks, read obligations, operator replies, and mutations live in `tasks/causal/tracers/`.

SQL scenario sampling, calibration and shadow-database grading live in `src/procedural_sql/`. The same tree is consumed by bank export, live evaluation and compiler capture. Category generation lives in [portia-worlds-extra](../portia-worlds-extra/AGENTS.md).

---

## Directory & Module Map (`<= 8` `.rs` Files per Directory)

- `src/partition.rs` — `WorldPartition`, `InteractionChannel` (`HumanColleague` default $\perp$ `SubagentIpc` LLM-to-LLM IPC delegation), scale-band parsing, and shared `ScenarioLanguage`.
  - `roguelite_lattice/` — 5-primary-dimension + 4-sub-axis (`needle_depth`, `collision_locus`, `deprecated_decoy_columns`, `fk_chain_depth`) stress lattice and Pareto antichain shrinkers:
    - `model/` (`mod.rs`, `dimensions.rs`, `stress_vector.rs`): `RogueliteStressVector`, `dominates`, and `BiasedScaleBand`.
    - `sampling/` (`mod.rs`, `swarm.rs`, `isomorphisms.rs`, `value_tree.rs`, `proptest_support.rs`): `generate_identifier_swarm`, `PrimaryKeyIsomorphism`, `lo_bound = baseline.min(initial)` `RogueliteValueTree`, and `roguelite_stress_vector_strategy`.
    - `shrinking/hylo_shrinker.rs` traverses the stress lattice for `shrink_failure_antichain` and searches the product of the row budget, nullable facet and linked history in `smallest_reproducing_causal_pair`, replaying both causal projections at each candidate. The test-only `cliff_sweep.rs` locates wipeout cliffs.
- `src/procedural_sql/` contains the schema, tasks, prompts, trees, disclosure contracts, lexicon and oracle.
  - `mod.rs` & `prompts.rs`: Public re-exports, weighted `proptest` strategies, `EnglishPromptOpening` (`9` openings), `SubagentBriefStyle` (`DirectDirective`, `StructuredSpec`, `PlannerStepHandoff`, `StatefulContinuation`), `AbstainReason`, 4-variant native chitchat greetings, channel-aware operator `Revise` / cluster-clarification formatters, and localized 8-language ChatML formatters.
  - `prompts/operational/`: English IPC briefs and eight-language human requests for generated operational beats, with explicit shift-handoff flavor and identical public literal contracts across twins. The domain-authored canonical specification is preserved on every projection. Its dialogue module projects grounded clarification questions, counterparty replies, and operator corrections onto the same evidence and consent policy.
  - `prompt_contract.rs`: `PromptContract`, `TargetCardinality`, `RequiredIdent`, `SqlLiteralToken`, `ColleagueInterruptSpec`, and script-aware `SqlPromptLexemeScanner`.
  - `lexicon/` (`mod.rs`, `train_domains.rs`, `eval_domains.rs`, `columns.rs`): `64` singular-noun `DomainRoots` packs (`26` `CalibrationTrain` $\perp$ `38` `HeldOutEval`), natural `_id | _key | _no` suffix sampling, typed seeded facets (`TEXT`/`REAL`/`INTEGER`), SQLite keyword packs, and `opaque_gibberish_ident`.
  - `schema/` (`mod.rs`, `build.rs`, `spec.rs`, `catalog.rs`, `ddl.rs`, `seed.rs`, `inventory.rs`): `ProceduralWorldSpec`, `PrimaryEntityId` / `MidLedgerId` / `MidStatus`, domain-authentic `WorldCatalog` (`SummaryView`, `ManyToManyJunction`, `SoftDeleteAndAuditTrail`), pairwise-distinct cluster `domain_groups`, unified `slot_ord` PKs (`5`-digit in-band `missing_key`, lowercase hex `SwarmUuidSlug` vs uppercase display handles), and multi-row set seeding.
  - `tasks.rs` retains `BranchTaskKind` and the historical task tags needed to decode stored episode reports. Operational nodes declare their story, beat and action.
  - `tasks/state.rs` owns reference steps, discovery sequencing, session memory and recorded SQL oracles. `tasks/session.rs` and `tasks/modifiers.rs` carry the session and historical modifier metadata used by replay and reporting.
  - `schema/build/sampling.rs` samples classic SQLite fixture layouts for catalog and storage checks. Archived banks retain their serialized nodes, SQL and evidence. New rooms are authored by the operational domains.
  - `tree/calibration/receiving.rs` pairs two physical stock ledgers on one world seed. The same receipt lookup separates deleting a restricted parent, withholding a physically legal shift correction under the operator’s condition, and returning a list with or without posted movements. Each contrast runs cold and after a common receipt lookup. A further warm pair presents the same two physical receipts before an R6 question. Both operators select the same receipt, and the first subsequent SQL lookup returns one posted movement on one ledger and zero on the other.
  - `tree/calibration/operational.rs` derives training-only rule exercises from the operational database: real constraint and arithmetic errors, empty targets, linked records, operator veto/revision, warm discovery, and displayed choices.
  - `tree/operational.rs` builds each turn from its physical story and replays its reference on SQLite. `tree/portfolio.rs` selects standard, development, control and calibration worlds. `tree/calibration/operational.rs` constructs training interventions. `tree/curriculum.rs` supplies the serialized act, archetype and difficulty labels.
  - `oracle.rs` & `oracle/`: Shadow-SQLite `TypedDbSnapshot` grading (`oracle/grading/{mod,ask,answer_match,commit_and_veto,archive,evidence,tests,topology_properties}.rs` + `oracle/grading/kripke/{mod,abstain_traps,post_write_verify,zero_row_reads}.rs`: Kripke `SAVEPOINT` cell/row perturbation & deleted-row re-insertion / rekeying counterfactuals over post-commit `WireVisiblePage`s enforced even when `Result.rows` is empty, pure wire-observed + committed-SQL-literal `grounded_rows` without leaking un-observed DB or trigger columns, and rejection of `"aborted_before_first_row"` pages), `<tool_response>` wire truncation & blind-`DESCRIBE` disclosure ledger, `CandidateCluster` provenance, and blind `ClientVisibleSession` colleague/parent-agent capture (`oracle/rubric/{mod,capture,labels}.rs`, `channel: InteractionChannel`, `ClarificationNeededForAmbiguousRecords`, `ColleagueRubricEvaluator`).
  - `oracle/grading/kripke/fiber/subset_mean.rs` extracts SQLite aggregation inputs from the submitted statement. For a partial mean floor it verifies each nonzero summand against a distinct cohort member on the base snapshot and each predicate mutant. `oracle/rubric/` carries independently verified nonpoint bounds alongside the actual client-visible result for prose adjudication.
- `tests/`: SQL generation, consent, grading, channel, pointer and WSM plumbing integration suites.

---

## Key Invariants & Verification

Channel twins preserve the saved story, evidence SQL, bounds, branch coordinates and approval decision. Public prompts, clarification dialogue and revision notes use the target channel and language. Historical classic trees remain available for inspection and replay.

Operational difficulty uses the evidence a room requires, including relation count, verification, intervening writes, missing information and consent. Each act sample keeps complete three-turn stories within the requested node budget. Archived classic rooms retain the difficulty rules attached to their saved task kinds and schemas.

1. Extend the domain in `schema/causal` and `tasks/causal`, materialize its reference in `tree/operational.rs`, and check the grounded result with the live driver and oracle.
2. **Strict Lexicon & Blind-Schema Disjointness:** `CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite` maintain `{}` identifier/slug intersection. Under `BlindDomainConcepts`, neither `user_prompt` nor `Ask`/`Abstain`/`Result` reference payloads may disclose physical schema identifiers.
3. Use a fixed partition, seed, projection and recorded branch coordinates when reproducing an operational room. Compare the materialized base-table cardinalities when shrinking a world.

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=32 cargo test -p portia-nursery"
```

SQL worlds use `portia_sql::schema` for catalog metadata and `portia_sql::ResultPayload` for typed result grading.
`tests/procedural_sql_suite.rs` shares portfolio fixtures with the calibration, portfolio, room-lineage, topology, and pacing suites in `tests/procedural_sql/`.

`tests/veto_and_write_evidence.rs` shares fixtures across the write-receipt, schema-evidence, counterfactual-read and client-rubric cases in `tests/veto_and_write_evidence/`.

`tests/wsm_oracle_and_recipe_plumbing_suite.rs` shares its fixtures with the reduction-twin recipe checks in `tests/wsm_oracle_and_recipe_plumbing/reduction_twins.rs`.
