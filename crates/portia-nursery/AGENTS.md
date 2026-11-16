# `portia-nursery` — Agent Map (`crates/portia-nursery/AGENTS.md`)

`portia-nursery` generates procedural scenarios, stress lattices, and ground-truth reference oracles for evaluating and calibrating Portia across two task families (depending on `portia-core`, `portia-sql`, and `portia-compiler`):

1. **Relational SQL (`procedural_sql`):** One unified procedural SQLite world and multi-turn branching scenario-tree engine (`ProceduralSqlWorld` + `ScenarioBranchTree`) driven by `RogueliteStressVector`.
2. **Rust AST Typed Holes (`rust_ast_lens` & `v2_ternary_hylo`):** `syn` / `tree-sitter-rust` `todo!("...")` hole extraction, interactive `UnifiedRustAstScenarioSession`, hylomorphic fanout/merge, and ternary `FORK / ASK / INLINE` + `DeltaNet` rollback corpora.

---

## Single-World Rule (Do Not Plant Parallel SQL Worlds)

All SQL world generation, counterfactual calibration (`--oracle-capture-out`), multi-turn `O(b^d)` scenario-tree evaluation (`portia-lab nursery`), `IdentifierSwarm` haystack scaling, `OpaqueGibberish` schemas, and shadow-SQLite postcondition grading live in `src/procedural_sql/`. Do **not** create separate SQL schema generators, toy hardcoded ledger schemas, or duplicate language/partition enums alongside `procedural_sql` and `nursery_scenario`.

---

## Directory & Module Map (`<= 8` `.rs` Files per Directory)

- `src/nursery_scenario/` (`8` files — at directory cap, incl. `tests.rs`) — Shared coordinate spine across SQL and Rust tasks:
  - `coordinate.rs`: `AppType { Sql, RustAstHylo }`, `WorldPartition { CalibrationTrain, HeldOutEval }`, `ScenarioLanguage` (`8` languages: `English, Chinese, Spanish, Japanese, Russian, German, French, Indonesian`), `DomainSkin`, `ScenarioCoordinate`, and `parse_scale_band_flexible`.
  - `builders.rs`, `coroner.rs`, `sql_shapes.rs`, `rust_hylo_spec.rs`, `rustc_harness.rs`: `ScenarioCoordinate::build_sql_world`, `UnifiedScenarioTrapModifier`, `SqlQueryShape`, `ScenarioWipeoutDiagnosis` / `Wave1Disposition`, `CleanroomRustHyloSpec`, and `evaluate_nursery_candidate_with_rustc` (`rustc --test` verification).
- `src/roguelite_lattice/` — 7-primary-dimension + 7-sub-axis stress lattice and poset shrinkers:
  - `model/`: `RogueliteStressVector` (7 shrinkable primary dimensions via `RogueliteDimension::ALL` / `NUM_ROGUELITE_DIMENSIONS` + 7 sub-axis modifiers; `with_dimension`, `dominates`, `join`, `highest_band`), `BiasedScaleBand` (`SubSweetSpotFloor`, `TacticalSweetSpot`, `DeepDungeon`, `ExtremeBossFloor`), and empirical BPE token estimation (`bpe_counter.rs`).
  - `sampling/`: `generate_identifier_swarm` (`IdentifierSwarm` Hamming-distance lookalike slugs), `PrimaryKeyIsomorphism`, `PredicateClauseMatrix`, `IntentTrajectoryKind`, `OperationalSurfaceIso`, `WavePermutation` (`isomorphisms.rs`), `value_tree.rs`, and `roguelite_stress_vector_strategy` (`proptest_support.rs`).
  - `shrinking/`: `shrink_stress_vector_to_irreducible_cliff` (`hylo_shrinker.rs`) and `find_exact_wipeout_cliff` / `find_multi_axis_ray_wipeout_cliff` (`cliff_sweep.rs`).
- `src/procedural_sql/` — Unified SQL world, branching scenario-tree generator, and shadow-SQLite oracle:
  - `mod.rs`: Public re-exports and `proptest` `Arbitrary` strategies (`arb_world_partition`, `arb_procedural_world_spec`, `arb_procedural_sql_world`, `arb_scenario_branch_tree`).
  - `lexicon.rs`: Partition-disjoint domain packs (`8` calibration domains, `8` held-out evaluation domains), ANSI-quoted SQL reserved-keyword / spaced-header packs, and vowel-free `opaque_gibberish_ident` (`tk_*/ck_*` vs. `tx_*/cx_*`).
  - `schema.rs`: `ProceduralWorldSpec` (`from_stress_vector`, `PkStorageKind { SingleIntegerPk, SwarmUuidSlug, CompositeTwoColWithoutRowid }`, `QuotingStyle { CleanSnakeCase, AnsiQuotedKeywordsAndSpaces, OpaqueGibberish }`, `RelationalTopology`), and `ProceduralSqlWorld` (`DDL`, `[SeededPrimaryRow; 6]` + `IdentifierSwarm` haystack rows ordered by `NeedleDepth`, `SqlxMultiDbBackend` SQLite materializers, `identifier_inventory()`).
  - `tasks.rs`: `EpistemicRuleTag` (`20` rules `R0..R10` + `natural_plan_line()`), `BranchTaskKind`, `NodeOracleSpec`, `NodeWorldState`, and `adapt_task_to_world`.
  - `prompts.rs`: `EnglishPromptOpening` (`9` openings) and bounded ChatML terminal-prose formatters across all `8` `ScenarioLanguage`s.
  - `task_sql/` (`mod.rs`, `read_select.rs`, `read_joins.rs`, `commit_dml.rs`, `guards_and_warm.rs`): Deterministic 8-language prompt synthesis (including schema-identifier-free `blind_schema: true` semantic role descriptions), reference SQL + turn traces, and adversarial flawed SQL candidates.
  - `tree.rs`: `ScenarioBranchTree`, `ScenarioBranchNode`, `BranchTreeConfig` (with `scale_band: Option<BiasedScaleBand>`), `stratified_world_spec_for_band`, `build_calibration_corpus_for_band`, `build_eval_branching_tree`, `build_procedural_eval_suite_for_band`, and `build_eval_tree_from_stress_vector`.
  - `oracle.rs`: `DbSnapshot` / `DbDiff` shadow-SQLite diffing over `SqlxMultiDbBackend` (`Sqlite`), SQLite authorizer table-read verification, `1e-6` float-tolerant `ReadQuery` cell comparison (`cells_approx_equal`, `rows_approx_equal`), outcome-based `CommitWrite` verification, `evaluate_node_submission`, and `replay_lineage_on_live_driver`.
- `src/rust_ast_lens/` — Interactive Rust AST typed-hole environment:
  - `cst_extract.rs`, `outline.rs`, `grammar.rs`, `span.rs`, `splice_merge.rs`: `tree-sitter-rust` / `syn` CST span extraction, outline rendering, hole grammars, and parallel splice merge.
  - `scenario/` (`mod.rs`, `affordances.rs`, `write.rs`): Stateful `UnifiedRustAstScenarioSession` (`step_turn`, `hole_grammar_cartridge`, `RustAstTurnOutcome`, `RustAstTurnStatus`) consumed by `portia-lab/src/rust_driver/`.
- `src/v2_ternary_hylo/` (`7` files: `mod.rs`, `ast_seam.rs`, `builders.rs`, `capture_bridge.rs`, `crowding_metrics.rs`, `rollback_harness.rs`, `worlds.rs`) — Convex-midpoint ternary `FORK / ASK / INLINE` seam classification, `DeltaNet-1` recurrent rollback scrubbers, and background collateral audits.
- `tests/` — 3 integration/property suites: `tests/procedural_sql_suite.rs` (`{}` lexicon disjointness, counterfactual/tree invariants, shrinkers), `tests/v2_pointer_dual_span_proptest.rs` (cross-testing `portia_sql::v2_pointer_bridge` GQA pointers), and `tests/v2_ternary_hylo_suite.rs`.

---

## Trunk-Grafting Guidance & Invariants

1. **Adding a `BranchTaskKind` Variant Requires 4 Coupled Edits:** Enum + `slug` (`src/procedural_sql/tasks.rs`) -> `EpistemicRuleTag::expected_mode` (`tasks.rs`) -> `adapt_task_to_world` (`tasks.rs`) -> synthesizer dispatch (`src/procedural_sql/task_sql/mod.rs`).
2. **Primary Target Row Arity (`[SeededPrimaryRow; 6]`):** `ProceduralSqlWorld.primary_rows` (`schema.rs`) and `NodeWorldState.row_metrics: [i64; 6]` (`tasks.rs`) share positional role slots (`0..6`, with haystack padding `haystack_row_count.saturating_sub(6)`); update `schema.rs`, `tasks.rs`, and `task_sql/` together if changing target-row slots.
3. **Shrinkable Axes Belong on `RogueliteStressVector`, Not Hidden Seed Bits:** Any new stress modifier must be clamped in `with_dimension` and combined monotonically in `join` (`roguelite_lattice/model/stress_vector.rs`) — plus `RogueliteDimension` (`dimensions.rs`) if shrinkable — rather than derived ad-hoc from `seed` inside `build_eval_tree_from_stress_vector`, so `cliff_sweep` / `hylo_shrinker` attribute failures to the true axis.
4. **Strict Lexicon Disjointness (`{}` Intersection) & True `--blind-schema`:** `CalibrationTrain`, `HeldOutEval`, and `examples/*.sqlite` must stay pairwise identifier- and literal-disjoint (`tests/procedural_sql_suite.rs`). When `blind_schema == true`, `node.user_prompt` uses semantic domain roles with zero leaked identifiers from `world.identifier_inventory()`.

## Verification

```bash
cd /home/inanna/dev/argon-experiments/worktrees/wt-sqlx-multi-db
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery --tests -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=24 cargo test -p portia-nursery"
```
