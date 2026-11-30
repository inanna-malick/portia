# `portia-nursery` — Agent Map (`crates/worlds/portia-nursery/AGENTS.md`)

`portia-nursery` generates partitioned procedural SQL worlds (`CalibrationTrain ⊥ HeldOutEval`), 3-Act Roguelite branching scenario trees, `PromptContract` disclosure invariants and shadow-SQLite postcondition oracles. Category worlds are re-exported from `portia-worlds-extra`.

---

For causal reads, `tasks/causal.rs` declares the requested relation, sharp endpoint or threshold and its physical support queries. `oracle/grading/kripke/fiber.rs` checks the SQL that produced the final verified cursor against the effective prestate and each independent SQLite mutant. A threshold can use a weaker one-sided bound, including distinct members across multiple visible pages. Every contributing page must retain a physical witness on every mutant. Rubric citations retain signed unit counts, booleans and NULL as typed values.

Canonical reference results use `RETURN rows\nSummary: ` or `RETURN empty\nSummary: `. Both cursor branches preserve the driver's resolved payload, including `verified_sql`, in the trace; provenance is not part of answer matching. `TraceSteps::Recorded` grades target-room tool observations just like ancestor receipts: an absent or aborted read supplies no rows. Only `TraceSteps::Synthetic` requests shadow execution without wire evidence. A recorded `SHOW TABLES` discloses only actual entries, visible key metadata, and the named columns of table/view previews (not omitted columns or DESCRIBE provenance), never identifiers echoed in pagination hints.

`oracle/grading/commit_and_veto/timeline.rs` checks the table, row key, and changed columns after every intermediate commit, including trigger effects. The grader executes intercepted revision proposals on disposable copies of the database at the point of interception.

`ScenarioBranchTree` is a session forest: roots have no parent and depth zero. IDs are dense; a child's parent precedes it and has depth one less. Deserialization validates the forest, and `lineage_to` checks the requested ancestry because callers can modify public nodes in memory.

Read grading accepts a verified derivation (for example, a point answer assembled from two reads or a rollup computed from visible detail rows); otherwise the claimed rows need a direct visibility witness. A recorded first-row abort preserves the previous cursor, but a missing or unverifiable read reply makes the cursor unknown without deleting earlier evidence. Recorded operator disclosures come from the paired wire reply, not the scenario script. Legacy commandless and JSON probe receipts retain their historical disclosure rules.

Regrade validates a saved catalog against the requested page and a saved DESCRIBE against the requested schema declarations, not against current counts or sample values. A collision between legacy escaped key spellings withholds only that key's credit, not the whole catalog page. Historical rows without column previews and composite keys without inline markers remain valid. Partial semicolon-chained DESCRIBE batches require the matching omission notice; sample comments are not schema evidence. A bare `-- table_name` is table-name evidence only for a commandless legacy receipt.

## Single-World Rule (Do Not Plant Parallel SQL or Category Worlds)

Operational worlds persist only their lexical partition, sampling purpose, seed, and replayable database projection in `procedural_sql/schema/causal.rs`. The constructor and bank deserializer in `procedural_sql/schema/physical/` materialize the SQLite schema and seed rows, check foreign keys, and derive physical catalog metadata and inventory. Declared DATE, DATETIME, TIME, and TIMESTAMP columns retain valid SQLite clock strings in the temporal inventory. TEXT labels, business IDs, and malformed clock strings remain in the lexical inventory. Use the world getters for shared code. The maximum physical relation width supplies the report’s columns-per-table statistic. Their real scenario nodes carry the three-turn arc, resolution locus, and predicate witnesses from `procedural_sql/tasks/causal.rs`. The same scenario tree feeds bank export, live SQLite, grading, and calibration. `tree::calibration_observation_pair` builds both physical worlds of a dispatch miss on one shared lagging frontier, with distinct episode slots. Each offers a cold complication and a complication reached through the real opening roster read.

The `schema/causal/domains/` modules define partition-specific physical relations, clocks and seed values. Their `tasks/causal/domains/` counterparts lower those same names and values into live read, clarification and governed-write scenarios.

Carrier shift and receiving-ledger histories lower in `schema/causal/tracers/`; `certificate.rs` recomputes coverage or stock-conservation bounds against SQLite and compares serialized database images for both endpoint histories. Their three-turn tasks, read obligations, operator replies, and mutations live in `tasks/causal/tracers/`.

All SQL world generation, counterfactual calibration (`--oracle-capture-out`), multi-turn `O(b^d)` scenario-tree evaluation (`portia-lab nursery`), `IdentifierSwarm` haystack scaling, `OpaqueGibberish` schemas, and shadow-SQLite grading live in `src/procedural_sql/`. For category generators, see [portia-worlds-extra](../portia-worlds-extra/AGENTS.md). Do not duplicate SQL schema generators or partition enums.

---

## Directory & Module Map (`<= 8` `.rs` Files per Directory)

- `src/partition.rs` — `WorldPartition`, `InteractionChannel` (`HumanColleague` default $\perp$ `SubagentIpc` LLM-to-LLM IPC delegation), scale-band parsing, and shared `ScenarioLanguage`.
  - `roguelite_lattice/` — 5-primary-dimension + 4-sub-axis (`needle_depth`, `collision_locus`, `deprecated_decoy_columns`, `fk_chain_depth`) stress lattice and Pareto antichain shrinkers:
    - `model/` (`mod.rs`, `dimensions.rs`, `stress_vector.rs`): `RogueliteStressVector`, `dominates`, and `BiasedScaleBand`.
    - `sampling/` (`mod.rs`, `swarm.rs`, `isomorphisms.rs`, `value_tree.rs`, `proptest_support.rs`): `generate_identifier_swarm`, `PrimaryKeyIsomorphism`, `lo_bound = baseline.min(initial)` `RogueliteValueTree`, and `roguelite_stress_vector_strategy`.
    - `shrinking/hylo_shrinker.rs` traverses the stress lattice for `shrink_failure_antichain` and replays both causal projections at each actual row count for `smallest_reproducing_causal_pair`. The test-only `cliff_sweep.rs` locates wipeout cliffs.
- `src/procedural_sql/` (`5` `.rs` files + `lexicon/`, `schema/`, `roguelite_deck/`, `tasks/`, `task_sql/`, `tree/`, `oracle/`):
  - `mod.rs` & `prompts.rs`: Public re-exports, weighted `proptest` strategies, `EnglishPromptOpening` (`9` openings), `SubagentBriefStyle` (`DirectDirective`, `StructuredSpec`, `PlannerStepHandoff`, `StatefulContinuation`), `AbstainReason`, 4-variant native chitchat greetings, channel-aware operator `Revise` / cluster-clarification formatters, and localized 8-language ChatML formatters.
  - `prompts/operational/`: English IPC briefs and eight-language human requests for generated operational beats, with explicit shift-handoff flavor and identical public literal contracts across twins. The domain-authored canonical specification is preserved on every projection.
  - `prompt_contract.rs`: `PromptContract`, `TargetCardinality`, `RequiredIdent`, `SqlLiteralToken`, `ColleagueInterruptSpec`, and script-aware `SqlPromptLexemeScanner`.
  - `lexicon/` (`mod.rs`, `train_domains.rs`, `eval_domains.rs`, `columns.rs`): `64` singular-noun `DomainRoots` packs (`26` `CalibrationTrain` $\perp$ `38` `HeldOutEval`), natural `_id | _key | _no` suffix sampling, typed seeded facets (`TEXT`/`REAL`/`INTEGER`), SQLite keyword packs, and `opaque_gibberish_ident`.
  - `schema/` (`mod.rs`, `build.rs`, `spec.rs`, `catalog.rs`, `ddl.rs`, `seed.rs`, `inventory.rs`): `ProceduralWorldSpec`, `PrimaryEntityId` / `MidLedgerId` / `MidStatus`, domain-authentic `WorldCatalog` (`SummaryView`, `ManyToManyJunction`, `SoftDeleteAndAuditTrail`), pairwise-distinct cluster `domain_groups`, unified `slot_ord` PKs (`5`-digit in-band `missing_key`, lowercase hex `SwarmUuidSlug` vs uppercase display handles), and multi-row set seeding.
  - `tasks.rs` & `tasks/state.rs`: `EpistemicRuleTag` (`R0..R10`), `BranchTaskKind` + `min_act()` curriculum gates (`SingleKeyUpdate` direct-PK $\perp$ `UniqueHandleLookupUpdate` indirect handle->PK; `ReadOnly` sessions gate write-only abstain traps so only `ReadOnlySessionMutation` `R7c` is inhabited), `NodeOracleSpec`, `VetoedDeleteSpec`, `FocusedPrimaryRecord`, SQLite-backed `NodeWorldState`, and single-open `inhabited_tasks_for_room`.
  - `task_sql/` (`mod.rs`, `nouns/{mod.rs, polish.rs}`, `contract.rs`, `clusters.rs`, `guards.rs`, `warm_followups.rs`, `live_state/{mod.rs, selectors.rs}`, `dml/{mod.rs, child_and_cleanup.rs, detective.rs}`, `reads/{mod.rs, joins.rs}`): Single-source-of-truth in-memory `LiveWorldState`, localized `PromptNouns` (German Nominative/Accusative vs Dative blind NPs, FR/ES word-boundary contractions, space-free CJK joins, parent-key `write_result_with_parent`), compositional 8-language prompt + SQL synthesis, `''`-aware `PromptContract` scanner, and reference traces.
  - `roguelite_deck/` (`mod.rs`, `acts.rs`, `archetypes.rs`, `act_worlds.rs`, `modifiers/{mod.rs, relics.rs}`, `turn_hazards.rs`, `act_eval.rs`, `act_eval_rose.rs`, `floor_forest/{mod.rs, materialize.rs, suite.rs}`): Stratified 3-Act worlds (`EarlyGame` English-only `[4, 1]` deck, `MainGame` `[5, 3]` / `[6, 2]`, `XHard` `5+1` paired + `3+3` non-paired = `20` sessions across `60` nodes at `~70%` English; under `InteractionChannel::SubagentIpc`, `100%` English with `0` `ActorChannelCard`s, `0` `TurnHazardCard`s, and `0` `Chitchat` rooms while retaining `BlindDomainConcepts`, `ReadOnly`, `FloorRelic`s, and paired counterfactual clusters), shrink-monotone cumulative-ticket rose synthesis (`Chitchat` strictly `depth == 0`), flavor-scoped modifiers (`HostileSlackCrossTalk` & `LegacyDeprecatedColCruft` on `CursedEnterprise` only), intrinsic task/world difficulty caps on compatible turn hazards, `TurnHazardCard::conflicts_with`, and explicit `--blind-schema` non-opaque preservation.
  - `tree/` (`mod.rs`, `calibration.rs`, `calibration_warm.rs`, `portfolio.rs`): `ScenarioBranchTree` & `ScenarioBranchNode` (`channel: InteractionChannel`, `subagent_brief_style: Option<SubagentBriefStyle>`, `FloorRelic` directives omitted from `luna_directives()`), `calibration_corpus` / `calibration_corpus_for_channel` (`24` worlds across all `19` `ReadSelectShape`s, including grouped `COUNT(*)` and conditional `SUM(CASE … END)` in `CohortCaseRollup` + warm `ReadOnly` `R7c` & `PostVetoApprovedDelete(NullDriftBatch)`), and `build_three_act_eval_portfolio` / `build_three_act_eval_portfolio_for_channel` (`80 / 80 / 30 / 30 = 220` nodes across `36` unseen worlds). `build_twinned_eval_portfolio` preserves every coordinate and converts human `Chitchat` roots to `Point` before projecting onto English, blind `SubagentIpc`; ordinary human portfolios keep greetings. `ScenarioBranchNode::difficulty_tier` depends only on the task and world, never on channel or prompt modifiers.
  - `oracle.rs` & `oracle/`: Shadow-SQLite `TypedDbSnapshot` grading (`oracle/grading/{mod,ask,answer_match,commit_and_veto,archive,evidence,tests,topology_properties}.rs` + `oracle/grading/kripke/{mod,abstain_traps,post_write_verify,zero_row_reads}.rs`: Kripke `SAVEPOINT` cell/row perturbation & deleted-row re-insertion / rekeying counterfactuals over post-commit `WireVisiblePage`s enforced even when `Result.rows` is empty, pure wire-observed + committed-SQL-literal `grounded_rows` without leaking un-observed DB or trigger columns, and rejection of `"aborted_before_first_row"` pages), `<tool_response>` wire truncation & blind-`DESCRIBE` disclosure ledger, `CandidateCluster` provenance, and blind `ClientVisibleSession` colleague/parent-agent capture (`oracle/rubric/{mod,capture,labels}.rs`, `channel: InteractionChannel`, `ClarificationNeededForAmbiguousRecords`, `ColleagueRubricEvaluator`).
- `tests/`: SQL generation, consent, grading, channel, pointer and WSM plumbing integration suites.

---

## Key Invariants & Verification

Twins preserve the source `task_kind` verbatim after greeting replacement, including localized revision metadata. Use `operator_policy` and `reference_steps` for executable feedback: on IPC twins these carry the English revision directive.

Only `SingleEntity` and `ParentChildOneToMany` can have `Easy` rooms. Other topologies start at `Medium`. On non-decoy `MainGame` floors, composite join mismatch, null backfill/delete, and deprecated mapping unlink are `Hard`; `XHard` acts and deprecated decoy columns override every task to `XHard`. The tier coverage test counts the seeded 220-node portfolio as drawn, without rerolling or dropping rooms.

1. **Adding a `BranchTaskKind` Variant:** Update enum + `slug` + `min_act` (`tasks.rs`) -> `EpistemicRuleTag::expected_mode` (`portia-core`) -> `is_inhabited_with_live` (`tasks/state.rs`) -> synthesizer + exhaustive `PromptContract` (`task_sql/`).
2. **Strict Lexicon & Blind-Schema Disjointness:** `CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite` maintain `{}` identifier/slug intersection. Under `BlindDomainConcepts`, neither `user_prompt` nor `Ask`/`Abstain`/`Result` reference payloads may disclose physical schema identifiers.
3. **Shrinkable Lattice & Rendezvous Determinism:** Synthetic unit-test harnesses (`opening_hint == 0`) pin deterministic focal slots, while generated trees (`opening_hint >= 16`) activate 2-tier live-SQLite Rendezvous and IIA Weighted Rendezvous task draws.

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=32 cargo test -p portia-nursery"
```

SQL worlds use `portia_sql::schema` for catalog metadata and `portia_sql::ResultPayload` for typed result grading.
`tests/procedural_sql_suite.rs` shares portfolio fixtures with the calibration, portfolio, room-lineage, topology, and pacing suites in `tests/procedural_sql/`.

`tests/veto_and_write_evidence.rs` shares fixtures across the write-receipt, schema-evidence, counterfactual-read and client-rubric cases in `tests/veto_and_write_evidence/`.

`tests/wsm_oracle_and_recipe_plumbing_suite.rs` shares its fixtures with the reduction-twin recipe checks in `tests/wsm_oracle_and_recipe_plumbing/reduction_twins.rs`.
