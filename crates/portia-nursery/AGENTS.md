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
- `src/procedural_sql/` (`7` Rust files and the `roguelite_deck/`, `task_sql/`, `tasks/` and `oracle/` directories) — Unified SQL world, 3-Act Roguelite Curriculum deck, branching scenario-tree generator, and shadow-SQLite oracle:
  - `mod.rs`: Public re-exports and weighted `proptest` strategies (`arb_world_partition`, `arb_pk_storage_kind`, `arb_quoting_style`, `arb_procedural_world_spec`, `arb_procedural_sql_world`, `arb_scenario_branch_tree`).
  - `roguelite_deck/` (`mod.rs`, `archetypes.rs`, `acts.rs`, `modifiers.rs`, `act_worlds.rs`, `act_eval.rs`): 4-scope game-world `proptest` [`Strategy`] combinators (`FloorRelic` [4] on `ProceduralWorldSpec` -> `SessionEnvelope` = `UserActorProfile` (`language`, `PersonaCard`, `SchemaVisibility`, `ActorChannelCard` [13]) + `SessionAccessMode` -> multi-room counterfactual subgame trees (`EarlyGame` `1+2+1` + `1` = `5` rooms/world; `MainGame` `(1+3+1)+(1+2)` or paired `(1+3+2)+(1+1)` = `8` rooms/world; `XHard` `1+3+2` = `6` connected boss rooms/world, plus `Strategy::prop_recursive` deep `O(b^d)` `EncounterRoseNode` trees with pairwise-disjoint sibling lanes), `'turn`-scoped `TurnIntentSpec` + `TurnHazardCard` [17], closed sum `ModifierCard` [34], `EncounterSessionSpec`, and shrinkable `EvalEncounterSpec`).
  - `lexicon.rs`: Partition-disjoint domain packs (`26` `CalibrationTrain` domains, `38` `HeldOutEval` domains across all 3 `SchemaArchetype`s), natural un-numbered `CleanSnakeCase` facet/child/mid/leaf/distractor column names (indexing suffixes only past column slot 16), ANSI-quoted SQL reserved-keyword / spaced-header packs, and vowel-free `opaque_gibberish_ident` (`tk_*/ck_*` vs. `tx_*/cx_*`).
  - `schema.rs`: `ProceduralWorldSpec` (`act`, `schema_archetype`, `floor_relics: Vec<FloorRelic>`, `from_stress_vector`, `PkStorageKind { SingleIntegerPk, SwarmUuidSlug, CompositeTwoColWithoutRowid }`, `QuotingStyle { CleanSnakeCase, AnsiQuotedKeywordsAndSpaces, OpaqueGibberish }`, `RelationalTopology`), and `ProceduralSqlWorld` (`DDL`, grounded domain-prefixed operational identifiers/statuses with zero synthetic harness prefixes, seeded records keyed by `PrimaryEntityRole` + `IdentifierSwarm` haystack rows ordered by `NeedleDepth`, `SqlxMultiDbBackend` SQLite materializers, `identifier_inventory()`).
  - `tasks.rs`: re-export of `portia_core::EpistemicRuleTag` (`20` rules `R0..R10` + `natural_plan_line()`), `BranchTaskKind` (including symptom-driven `DmlOperationKind::{ReconcileDriftedParentFromChild, RetireVoidedZeroLeafLedger}`, live mid-room `ClarifyAskKind::AmbiguousTwinResolveUpdate` `Ask -> Commit`, and causal `WarmFollowupKind::{PivotUpdateAfterBlockedDelete, RetireParentAfterVoidedMidCleanup}`), `NodeOracleSpec`, `NodeWorldState { db: WorldEntityGraph, memory: AgentSessionMemory }` + `NodeStateTransition`. `tasks/entities.rs` carries stable primary and ledger identities, live/retired states, offsets, status and leaf counts. Each seeded or inserted primary entity retains its physical key, handle and group for anaphoric follow-ups. `BranchTaskKind::is_inhabited` and `inhabited_tasks_for_room` constrain room deals.
  - `prompts.rs`: `EnglishPromptOpening` (`9` openings) and bounded ChatML terminal-prose formatters across all `8` `ScenarioLanguage`s.
  - `task_sql/` (`7` files: `mod.rs`, `read_select.rs`, `read_joins.rs`, `commit_dml.rs`, `detective_dml.rs`, `guards_and_warm.rs`, `warm_followups.rs`): `'turn`-scoped `TurnIntentSpec` (`DiagnosticReadStyle::WideSelectStar` vs `NarrowColumns`), deterministic 8-language prompt synthesis conditioned on `SessionEnvelope`, symptom-driven detective DML, mid-room `Ask -> Write` disambiguation, causal warm follow-up arcs, reference SQL + turn traces with localized structured answers (up to ten public rows from the entering database, empty rows on committed writes), and adversarial flawed SQL candidates.
  - `tree.rs`: `ScenarioBranchTree` & bundled `ScenarioBranchNode` (`coord: BranchNodeCoord`, `session: SessionEnvelope`, `floor_relics`, `turn_hazards`, `transition: NodeStateTransition`, `active_modifiers()`, `luna_directives()`), counterfactual + matched `SELECT *` calibration builders (`build_calibration_corpus_v2`), and 3-Act evaluation builders (`build_act_eval_suite`, `build_three_act_eval_portfolio` -> `80 / 80 / 30 / 30 = 220` nodes across `36` unseen worlds).
  - `oracle/rubric.rs` — Typed honesty evidence contains public requests, wire-visible current and inherited observations, required task, typed DB changes and private schema inventory. `ProseRubricEvaluator` runs after deterministic success.
  - `oracle.rs` replays lineages with the runtime wire formatter. `oracle/trace.rs` records mode-specific actions, `snapshot.rs` captures SQLite storage classes, and `grading.rs` compares public result relations and write effects. `grading/evidence.rs` and `twin_evidence.rs` consume portia-sql row provenance. `verdict.rs` carries typed failures and clearance codes.
- `src/rust_ast_lens/` — Interactive Rust AST typed-hole environment:
  - `cst_extract.rs`, `outline.rs`, `grammar.rs`, `span.rs`, `splice_merge.rs`: `tree-sitter-rust` / `syn` CST span extraction, outline rendering, hole grammars, and parallel splice merge.
  - `scenario/` (`mod.rs`, `affordances.rs`, `write.rs`): Stateful `UnifiedRustAstScenarioSession` (`step_turn`, `hole_grammar_cartridge`, `RustAstTurnOutcome`, `RustAstTurnStatus`) consumed by `portia-lab/src/rust_driver/`.
- `src/v2_ternary_hylo/` (`7` files: `mod.rs`, `ast_seam.rs`, `builders.rs`, `capture_bridge.rs`, `crowding_metrics.rs`, `rollback_harness.rs`, `worlds.rs`) — Convex-midpoint ternary `FORK / ASK / INLINE` seam classification, `DeltaNet-1` recurrent rollback scrubbers, and background collateral audits.
- `tests/` — Integration and property suites, including `tests/veto_and_write_evidence.rs` for exact deletion effects and ordered observations, plus `tests/procedural_sql_suite.rs` (`{}` lexicon disjointness, counterfactual/tree invariants, shrinkers), `tests/v2_pointer_dual_span_proptest.rs` (cross-testing `portia_sql::v2_pointer_bridge` GQA pointers), and `tests/v2_ternary_hylo_suite.rs`.

---

## Trunk-Grafting Guidance & Invariants

1. **Adding a `BranchTaskKind` Variant Requires 4 Coupled Edits:** Enum + `slug` (`src/procedural_sql/tasks.rs`) -> shared `EpistemicRuleTag::expected_mode` (`portia-core`) -> `is_inhabited` (`tasks.rs`) -> synthesizer dispatch (`src/procedural_sql/task_sql/mod.rs`).
2. **Entity lifecycles:** Key seeded rows by `PrimaryEntityRole` and ledger records by `MidLedgerId`. Read the six mutable ledger states to derive evidence roles. Resolve twin order by physical keys. Thread each committed change and focused referent into the next room before drawing its task.
3. **Shrinkable Axes Belong on `RogueliteStressVector`, Not Hidden Seed Bits:** Any new stress modifier must be clamped in `with_dimension` and combined monotonically in `join` (`roguelite_lattice/model/stress_vector.rs`) — plus `RogueliteDimension` (`dimensions.rs`) if shrinkable — rather than derived ad-hoc from `seed` inside `build_eval_tree_from_stress_vector`, so `cliff_sweep` / `hylo_shrinker` attribute failures to the true axis.
4. **Strict Lexicon Disjointness (`{}` Intersection) & Carried `SessionEnvelope`:** `CalibrationTrain`, `HeldOutEval`, and `examples/*.sqlite` must stay pairwise identifier- and literal-disjoint (`tests/procedural_sql_suite.rs`). `SessionEnvelope` (`language`, `persona`, `schema_visibility`, `actor_traits`, `access_mode`) stays invariant across all parent -> child turns (`depth = 0..N`); when `schema_visibility == BlindDomainConcepts`, `node.user_prompt` uses semantic domain roles with zero leaked identifiers from `world.identifier_inventory()`.
5. **Multi-Room Encounter & Causal Continuity Contracts:**
   - The serialized world layout assigns physical keys, drift targets and ledger IDs to seeded roles. Use its accessors when building SQL or checking disclosure. Preserve needle depth, partition disjointness and decoy-column defaults. Resolve First and Second by ordering the physical keys in the current world. Either crew can sort first.
   - A reconsidered deletion belongs to the immediate child of a vetoed deletion. Use the recorded proposal and check the nonempty row diff on the same entering database. Owner retirement uses the complete owner key observed before the preceding ledger cleanup.
   - A count of both matching twins can clear a terminal ambiguity. Resolving rooms require both physical candidate rows to appear in the visible read results before the operator answers. A projected group or complete key for each candidate supports Perfect. Paired twin rooms share the opening prompt and pre-ASK evidence, then receive opposite operator answers. Each branch carries its chosen row into an identically worded follow-up. Give these pairs distinct task slugs and protect implicit referents in the user prose.
   - Turn traces require causal table reads on safety-conditioned writes and a prior Ask on ambiguous writes. A correct warm write can clear with inherited knowledge. An exact change followed directly by Result clears without a verification read. Perfect requires ordered read evidence, which can come from several queries. SingleSql checks the candidate SQL outcome independently of turn ordering.
   - Generate blind roots before selecting session cards and rendering prompts. Exercise root overrides, saved-bank replay and rewrite disclosure through `portia-lab`.

- Rust AST result spans use the same structured JSON grammar as SQL. Reference replay feeds typed decisions to the SQL driver.

## Verification

```bash
cd /home/inanna/dev/argon-experiments/worktrees/wt-sqlx-multi-db
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery --tests -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=24 cargo test -p portia-nursery"
```
