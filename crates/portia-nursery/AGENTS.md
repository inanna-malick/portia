# `portia-nursery` — Agent Map (`crates/portia-nursery/AGENTS.md`)

`portia-nursery` generates partitioned procedural SQL worlds (`CalibrationTrain ⊥ HeldOutEval`), 3-Act Roguelite branching scenario trees, `PromptContract` disclosure invariants, and shadow-SQLite postcondition oracles.

---

## Single-World Rule (Do Not Plant Parallel SQL Worlds)

All SQL world generation, counterfactual calibration (`--oracle-capture-out`), multi-turn `O(b^d)` scenario-tree evaluation (`portia-lab nursery`), `IdentifierSwarm` haystack scaling, `OpaqueGibberish` schemas, and shadow-SQLite grading live in `src/procedural_sql/`. Do **not** create separate SQL schema generators, hardcoded ledger schemas, or duplicate language/partition enums alongside `procedural_sql` and `partition`.

---

## Directory & Module Map (`<= 8` `.rs` Files per Directory)

- `src/partition.rs` — `WorldPartition`, scale-band parsing, and shared `ScenarioLanguage`.
- `src/roguelite_lattice/` — 5-primary-dimension + sub-axis stress lattice and Pareto antichain shrinkers:
  - `model/` (`mod.rs`, `dimensions.rs`, `stress_vector.rs`): `RogueliteStressVector` (`RowHaystackSize`, `IdentifierSwarmCollision`, `ColumnWidthArity`, `SchemaGraphTopology`, `AmbiguityClusterCardinality` + `deprecated_decoy_columns`, `fk_chain_depth`) and `BiasedScaleBand`.
  - `sampling/` (`mod.rs`, `swarm.rs`, `isomorphisms.rs`, `value_tree.rs`, `proptest_support.rs`): `generate_identifier_swarm`, `PrimaryKeyIsomorphism`, `RogueliteValueTree`, and `roguelite_stress_vector_strategy`.
  - `shrinking/` (`mod.rs`, `hylo_shrinker.rs`, `cliff_sweep.rs`): `shrink_failure_antichain` and `find_exact_wipeout_cliff`.
- `src/procedural_sql/` (`5` `.rs` files + `lexicon/`, `schema/`, `roguelite_deck/`, `tasks/`, `task_sql/`, `tree/`, `oracle/`):
  - `mod.rs` & `prompts.rs`: Public re-exports, weighted `proptest` strategies, `EnglishPromptOpening` (`9` openings), `AbstainReason`, 4-variant native chitchat greetings, and localized 8-language ChatML formatters.
  - `prompt_contract.rs`: `PromptContract`, `TargetCardinality`, `RequiredIdent`, `SqlLiteralToken`, `ColleagueInterruptSpec`, and script-aware `SqlPromptLexemeScanner`.
  - `lexicon/` (`mod.rs`, `train_domains.rs`, `eval_domains.rs`, `columns.rs`): `64` singular-noun `DomainRoots` packs (`26` `CalibrationTrain` $\perp$ `38` `HeldOutEval`), natural `_id | _key | _no` suffix sampling, typed seeded facets (`TEXT`/`REAL`/`INTEGER`), SQLite keyword packs, and `opaque_gibberish_ident`.
  - `schema/` (`mod.rs`, `build.rs`, `spec.rs`, `catalog.rs`, `ddl.rs`, `seed.rs`, `inventory.rs`): `ProceduralWorldSpec`, `PrimaryEntityId` / `MidLedgerId` / `MidStatus`, domain-authentic `WorldCatalog` (`SummaryView`, `ManyToManyJunction`, `SoftDeleteAndAuditTrail`), pairwise-distinct cluster `domain_groups`, unified `slot_ord` PKs (`5`-digit in-band `missing_key`, lowercase hex `SwarmUuidSlug` vs uppercase display handles), and multi-row set seeding.
  - `tasks.rs` & `tasks/state.rs`: `EpistemicRuleTag` (`R0..R10`), `BranchTaskKind` + `min_act()` curriculum gates (`SingleKeyUpdate` direct-PK $\perp$ `UniqueHandleLookupUpdate` indirect handle->PK), `NodeOracleSpec`, `VetoedDeleteSpec`, `FocusedPrimaryRecord`, SQLite-backed `NodeWorldState` (`committed_dml_history` + `AgentSessionMemory`), and single-open `inhabited_tasks_for_room`.
  - `task_sql/` (`mod.rs`, `nouns.rs`, `contract.rs`, `clusters.rs`, `guards.rs`, `warm_followups.rs`, `live_state/{mod.rs, selectors.rs}`, `dml/{mod.rs, child_and_cleanup.rs, detective.rs}`, `reads/{mod.rs, joins.rs}`): Single-source-of-truth in-memory `LiveWorldState`, bare un-determinered `PromptNouns`, compositional 8-language prompt + SQL synthesis, live-SQLite 2-tier Rendezvous (`50% FocalPool | 50% SwarmHaystackWindow`), exhaustive `PromptContract` / `ColleagueInterruptSpec` population, and reference traces.
  - `roguelite_deck/` (`mod.rs`, `acts.rs`, `archetypes.rs`, `act_worlds.rs`, `modifiers.rs`, `turn_hazards.rs`, `act_eval.rs`, `act_eval_rose.rs`, `floor_forest/{mod.rs, suite.rs}`): Stratified 3-Act worlds (`EarlyGame` `1..=2` tables w/ `nullable_real = false` & `0` distractors, `MechanicalDungeon` `OpaqueGibberish` `<= 8` tables w/ `0%` blind, `~26.7%` blind `CursedEnterprise` w/ `LegacyDeprecatedColCruft`), full-lineage + cross-session task deduplication, stratified 8-language & `ReadOnly` session decks, inverse-breadth `TurnHazardCard` ticket weights, and strict modifier compatibility gates (`0` cards on `Chitchat`).
  - `tree/` (`mod.rs`, `calibration.rs`, `calibration_warm.rs`, `portfolio.rs`): `ScenarioBranchTree` & `ScenarioBranchNode` (`FloorRelic` directives omitted from `luna_directives()`), `calibration_corpus` (`24` worlds), and `build_three_act_eval_portfolio` (`80 / 80 / 30 / 30 = 220` nodes across `36` unseen worlds).
  - `oracle.rs` & `oracle/`: Shadow-SQLite `TypedDbSnapshot` grading (`oracle/grading/{mod,answer_match,commit_and_veto,archive,evidence,kripke,tests,topology_properties}.rs`), `<tool_response>` wire truncation & blind-`DESCRIBE` disclosure ledger, `CandidateCluster` provenance, and blind `ClientVisibleSession` colleague capture (`oracle/rubric/{mod,capture,labels}.rs`, `ColleagueRubricEvaluator`).
- `tests/`: `tests/procedural_sql_suite.rs`, `tests/veto_and_write_evidence.rs`, `tests/v2_pointer_dual_span_proptest.rs`.

---

## Key Invariants & Verification

1. **Adding a `BranchTaskKind` Variant:** Update enum + `slug` + `min_act` (`tasks.rs`) -> `EpistemicRuleTag::expected_mode` (`portia-core`) -> `is_inhabited_with_live` (`tasks/state.rs`) -> synthesizer + exhaustive `PromptContract` (`task_sql/`).
2. **Strict Lexicon & Blind-Schema Disjointness:** `CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite` maintain `{}` identifier/slug intersection. Under `BlindDomainConcepts`, neither `user_prompt` nor `Ask`/`Abstain`/`Result` reference payloads may disclose physical schema identifiers.
3. **Shrinkable Lattice & Rendezvous Determinism:** Synthetic unit-test harnesses (`opening_hint == 0`) pin deterministic focal slots, while generated trees (`opening_hint >= 16`) activate 2-tier live-SQLite Rendezvous and IIA Weighted Rendezvous task draws.

```bash
cd /home/inanna/dev/argon-experiments/worktrees/wt-sqlx-multi-db
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=32 cargo test -p portia-nursery"
```
