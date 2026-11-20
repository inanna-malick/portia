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
  - `mod.rs` & `prompts.rs`: Public re-exports, weighted `proptest` strategies, `EnglishPromptOpening` (`9` openings), and localized 8-language ChatML formatters.
  - `prompt_contract.rs`: `PromptContract`, `TargetCardinality`, `RequiredIdent`, `SqlLiteralToken`, `ColleagueInterruptSpec`, and script-aware `SqlPromptLexemeScanner`.
  - `lexicon/` (`mod.rs`, `train_domains.rs`, `eval_domains.rs`, `columns.rs`): `64` singular-noun `DomainRoots` packs (`26` `CalibrationTrain` $\perp$ `38` `HeldOutEval`), natural `_id | _key | _no` suffix sampling, typed seeded facets (`TEXT`/`REAL`/`INTEGER`), SQLite keyword packs, and `opaque_gibberish_ident`.
  - `schema/` (`mod.rs`, `build.rs`, `spec.rs`, `catalog.rs`, `ddl.rs`, `seed.rs`, `inventory.rs`): `ProceduralWorldSpec`, domain-authentic `WorldCatalog` (`SummaryView`, `ManyToManyJunction`, `SoftDeleteAndAuditTrail`), `~40%` `CHECK` prevalence, unified `slot_ord` PKs (`5`-digit in-band `missing_key`, lowercase hex `SwarmUuidSlug` vs uppercase display handles), and multi-row set seeding.
  - `tasks.rs` & `tasks/entities.rs`: `EpistemicRuleTag` (`R0..R10`), `BranchTaskKind`, `NodeOracleSpec`, `NodeWorldState`, and `inhabited_tasks_for_room`.
  - `task_sql/` (`mod.rs`, `contract.rs`, `read_select.rs`, `read_joins.rs`, `commit_dml.rs`, `detective_dml.rs`, `guards_and_warm.rs`, `warm_followups.rs`): Compositional 8-language prompt + SQL synthesis, live-SQLite 2-tier Rendezvous (`50% FocalPool | 50% SwarmHaystackWindow`), `PromptContract` / `ColleagueInterruptSpec` population, and reference traces (`fast_forward_distractor_probes = false`).
  - `roguelite_deck/` (`mod.rs`, `acts.rs`, `archetypes.rs`, `act_worlds.rs`, `modifiers.rs`, `turn_hazards.rs`, `act_eval.rs`, `floor_forest.rs`): Stratified 3-Act worlds (`EarlyGame` `1..=2` tables w/ `0` distractors, `MechanicalDungeon` `OpaqueGibberish` `<= 8` tables, `25%` blind `CursedEnterprise`), shrink-monotone IIA Weighted Rendezvous task draw, orthogonal `WriteApprovalPolicy` rolls, light `<= 1..2`-card signature anchoring, and strict task/script/key modifier gates (`0` cards on `Chitchat`).
  - `tree/` (`mod.rs`, `calibration.rs`, `portfolio.rs`): `ScenarioBranchTree` & `ScenarioBranchNode` (`FloorRelic` directives omitted from `luna_directives()`), `calibration_corpus` (`24` worlds), and `build_three_act_eval_portfolio` (`80 / 80 / 30 / 30 = 220` nodes across `36` unseen worlds).
  - `oracle.rs` & `oracle/`: Shadow-SQLite `TypedDbSnapshot` grading, `<tool_response>` wire truncation checks, `CandidateCluster` provenance, and `ColleagueRubricEvaluator` / `ProseRubricEvaluator`.
- `tests/`: `tests/procedural_sql_suite.rs`, `tests/veto_and_write_evidence.rs`, `tests/v2_pointer_dual_span_proptest.rs`.

---

## Key Invariants & Verification

1. **Adding a `BranchTaskKind` Variant:** Update enum + `slug` (`tasks.rs`) -> `EpistemicRuleTag::expected_mode` (`portia-core`) -> `is_inhabited` (`tasks.rs`) -> synthesizer + `PromptContract` (`task_sql/`).
2. **Strict Lexicon & Blind-Schema Disjointness:** `CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite` maintain `{}` identifier/slug intersection. Under `BlindDomainConcepts`, neither `user_prompt` nor `Ask`/`Abstain`/`Result` reference payloads may disclose physical schema identifiers.
3. **Shrinkable Lattice & Rendezvous Determinism:** Synthetic unit-test harnesses (`opening_hint == 0`) pin deterministic focal slots, while generated trees (`opening_hint >= 16`) activate 2-tier live-SQLite Rendezvous and IIA Weighted Rendezvous task draws.

```bash
cd /home/inanna/dev/argon-experiments/worktrees/wt-sqlx-multi-db
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=32 cargo test -p portia-nursery"
```
