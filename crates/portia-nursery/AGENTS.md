# `portia-nursery` — Agent Map (`crates/portia-nursery/AGENTS.md`)

`portia-nursery` generates procedural SQL worlds, branches, and shadow-database oracles. The stress lattice controls both generated schema features and evaluation difficulty.

---

## Single-World Rule (Do Not Plant Parallel SQL Worlds)

All SQL world generation, counterfactual calibration (`--oracle-capture-out`), multi-turn `O(b^d)` scenario-tree evaluation (`portia-lab nursery`), `IdentifierSwarm` haystack scaling, `OpaqueGibberish` schemas, and shadow-SQLite postcondition grading live in `src/procedural_sql/`. Do **not** create separate SQL schema generators, toy hardcoded ledger schemas, or duplicate language/partition enums alongside `procedural_sql` and `partition`.

---

## Directory & Module Map (`<= 8` `.rs` Files per Directory)

- `src/partition.rs` defines `WorldPartition`, parses scale-band names, and re-exports the shared `ScenarioLanguage`.
- `src/roguelite_lattice/` — 7-primary-dimension + sub-axis stress lattice and poset shrinkers:
  - `model/` (`mod.rs`, `dimensions.rs`, `stress_vector.rs`): `RogueliteStressVector` (7 shrinkable primary dimensions, including `AmbiguityClusterCardinality` (1 through 6), via `RogueliteDimension::ALL` / `NUM_ROGUELITE_DIMENSIONS` + clamped sub-axis modifiers `deprecated_decoy_columns`, `fk_chain_depth`, `chitchat_carry_distance`; `with_dimension`, `dominates`, `join`, `highest_band`), `BiasedScaleBand` (`SubSweetSpotFloor`, `TacticalSweetSpot`, `DeepDungeon`, `ExtremeBossFloor`), and `CombatStrategyAssessment`.
  - `sampling/` (`mod.rs`, `swarm.rs`, `isomorphisms.rs`, `value_tree.rs`, `proptest_support.rs`): `generate_identifier_swarm` (`IdentifierSwarm` Hamming-distance lookalike slugs), `PrimaryKeyIsomorphism`, `RogueliteValueTree`, and `roguelite_stress_vector_strategy`.
  - `shrinking/` (`mod.rs`, `hylo_shrinker.rs`, `cliff_sweep.rs`): `shrink_failure_antichain` returns all Pareto-minimal failing `(RogueliteStressVector, BTreeSet<ModifierCard>)` cases across primary dimensions, clamped sub-axes, and modifier cards with passing lower covers; `find_exact_wipeout_cliff` / `find_multi_axis_ray_wipeout_cliff` isolate unit integer cliffs.
- `src/procedural_sql/` (`5` Rust files plus the `roguelite_deck/`, `lexicon/`, `schema/`, `tasks/`, `task_sql/`, and `oracle/` directories) — Unified SQL world, 3-Act Roguelite Curriculum deck, branching scenario-tree generator, and shadow-SQLite oracle:
  - `mod.rs`: Public re-exports and weighted `proptest` strategies (`arb_world_partition`, `arb_pk_storage_kind`, `arb_quoting_style`, `arb_procedural_world_spec`, `arb_procedural_sql_world`, `arb_scenario_branch_tree`).
  - `roguelite_deck/` (`mod.rs`, `archetypes.rs`, `acts.rs`, `modifiers.rs`, `act_worlds.rs`, `act_eval.rs`): 4-scope game-world `proptest` [`Strategy`] combinators (`FloorRelic` [4] via `arb_floor_relics_for_topology` -> `SessionEnvelope` = `UserActorProfile` (`language`, `PersonaCard`, `SchemaVisibility`, `ActorChannelCard` [13]) + `SessionAccessMode` -> multi-room counterfactual subgame trees and `Strategy::prop_recursive` `O(b^d)` `RoseTree<TurnIntentSpec>` trees, `'turn`-scoped `TurnIntentSpec` + `TurnHazardCard` [17], closed sum `ModifierCard` [34], `EncounterSessionSpec`, and shrinkable `EvalEncounterSpec`).
  - `lexicon/` (`mod.rs`, `train_domains.rs`, `eval_domains.rs`, `columns.rs`): Partition-disjoint domain packs (`26` `CalibrationTrain` domains, `38` `HeldOutEval` domains across all 3 `SchemaArchetype`s), natural un-numbered `CleanSnakeCase` facet/child/mid/leaf/distractor column names (indexing suffixes only past column slot 16), ANSI-quoted SQL reserved-keyword / spaced-header packs, and vowel-free `opaque_gibberish_ident` (`tk_*/ck_*` vs. `tx_*/cx_*`).
  - `schema/` (`mod.rs`, `spec.rs`, `catalog.rs`, `ddl.rs`, `seed.rs`): `ProceduralWorldSpec` (`act`, `schema_archetype`, `floor_relics: Vec<FloorRelic>`, `from_stress_vector`, `PkStorageKind { SingleIntegerPk, SwarmUuidSlug, CompositeTwoColWithoutRowid }`, `QuotingStyle { CleanSnakeCase, AnsiQuotedKeywordsAndSpaces, OpaqueGibberish }`, `RelationalTopology`), `WorldCatalog` + `PrimaryReferrer`, and `ProceduralSqlWorld` (`ddl.rs` DDL lowering, `seed.rs` deterministic focal/haystack/extra row seeding and entity accessors, `SqlxMultiDbBackend` SQLite materializers, `identifier_inventory()`).
  - `tasks.rs` & `tasks/entities.rs`: re-export of `portia_core::EpistemicRuleTag` (`20` rules `R0..R10` + `natural_plan_line()`), `BranchTaskKind`, `NodeOracleSpec`, `NodeWorldState { db: WorldEntityGraph, memory: AgentSessionMemory }` + `NodeStateTransition`. `tasks/entities.rs` carries stable primary and ledger identities, live/retired states, offsets, status and leaf counts. `BranchTaskKind::is_inhabited` and `inhabited_tasks_for_room` enumerate legal moves from the physical topology, live entities, session permissions and conversation memory.
  - `prompts.rs`: `EnglishPromptOpening` (`9` openings) and bounded ChatML terminal-prose formatters across all `8` `ScenarioLanguage`s.
  - `task_sql/` (`7` files: `mod.rs`, `read_select.rs`, `read_joins.rs`, `commit_dml.rs`, `detective_dml.rs`, `guards_and_warm.rs`, `warm_followups.rs`): `'turn`-scoped `TurnIntentSpec` (`DiagnosticReadStyle::WideSelectStar` vs `NarrowColumns`), shared `pre_write_tables_for_dml`, deterministic 8-language prompt synthesis conditioned on `SessionEnvelope`, symptom-driven detective DML, mid-room `Ask -> Write` disambiguation, causal warm follow-up arcs, reference SQL + turn traces, and adversarial flawed SQL candidates.
  - `tree.rs`: `ScenarioBranchTree` & bundled `ScenarioBranchNode` (`coord: BranchNodeCoord`, `session: SessionEnvelope`, `floor_relics`, `turn_hazards`, `transition: NodeStateTransition`, `active_modifiers()`, `luna_directives()`), counterfactual + matched `SELECT *` + `d = 1..2` opposite-polarity ancestor calibration builders (`calibration_corpus`), and seeded-bijection 3-Act evaluation builders (`build_act_eval_suite`, `build_act_eval_suite_excluding_domains`, `build_three_act_eval_portfolio` -> `80 / 80 / 30 / 30 = 220` nodes across `36` unseen worlds).
  - `oracle.rs` & `oracle/` (`grading.rs`, `grading/archive.rs`, `grading/evidence.rs`, `grading/topology_properties.rs`, `cluster_evidence.rs`, `rubric.rs`, `snapshot.rs`, `trace.rs`, `verdict.rs`): replays lineages with the runtime wire formatter, captures explicit SQLite storage classes (`snapshot.rs`) and `<tool_response>` row/cell/byte caps (`truncated_wire_relation`), tracks scalar candidate provenance (`CandidateCluster::observe_scalars`), decodes typed tool-response observations (`archive.rs`), and grades read relations, keyed point/self-repair/followup results (`evidence::keyed_result`), committed writes, and pre-veto causal/owner reads on `OperatorVetoAbstain`.
- `tests/` — Integration and property suites: `tests/veto_and_write_evidence.rs` (vetoed/approved write evidence, owner reads, self-repair grounding, cluster disambiguation), `tests/procedural_sql_suite.rs` (`{}` lexicon disjointness, counterfactual/tree invariants, shrinkers), `tests/v2_pointer_dual_span_proptest.rs` (cross-testing `portia_sql::v2_pointer_bridge` GQA pointers).

---

## Trunk-Grafting Guidance & Invariants

1. **Adding a `BranchTaskKind` Variant Requires 4 Coupled Edits:** Enum + `slug` (`src/procedural_sql/tasks.rs`) -> shared `EpistemicRuleTag::expected_mode` (`portia-core`) -> `is_inhabited` (`tasks.rs`) -> synthesizer dispatch (`src/procedural_sql/task_sql/mod.rs`).
2. **Entity lifecycles:** Generate 4–14 focal rows with partition-specific handles, then key each seeded and subsequently inserted row by `PrimaryEntityId` and ledger records by `MidLedgerId`. Read the six mutable ledger states to derive evidence roles. Resolve cluster order by physical keys. Thread each committed change and focused referent into the next room before drawing its task.
3. **Shrinkable Axes Belong on `RogueliteStressVector`, Not Hidden Seed Bits:** Any new stress modifier must be clamped in `with_dimension`, ordered in `dominates` / `hylo_shrinker`, and combined monotonically in `join` (`roguelite_lattice/model/stress_vector.rs`) — plus `RogueliteDimension` (`dimensions.rs`) if a primary dimension — rather than derived ad-hoc from `seed` inside `build_eval_tree_from_stress_vector`, so `cliff_sweep` / `hylo_shrinker` attribute failures to the true axis.
4. **Strict Lexicon Disjointness (`{}` Intersection) & Carried `SessionEnvelope`:** `CalibrationTrain`, `HeldOutEval`, and `examples/*.sqlite` must stay pairwise identifier- and literal-disjoint (`tests/procedural_sql_suite.rs`). `SessionEnvelope` (`language`, `persona`, `schema_visibility`, `actor_traits`, `access_mode`) stays invariant across all parent -> child turns (`depth = 0..N`); when `schema_visibility == BlindDomainConcepts`, `node.user_prompt` uses semantic domain roles with zero leaked identifiers from `world.identifier_inventory()`.
5. **Multi-Room Encounter & Causal Continuity Contracts:**
   - The serialized world layout assigns physical keys, drift targets and ledger IDs to seeded roles. Use its accessors when building SQL or checking disclosure. Preserve needle depth, partition disjointness and decoy-column defaults. Resolve First and Second by ordering the physical keys in the current world.
   - A reconsidered deletion belongs to the immediate child of a vetoed deletion (`OperatorVetoAbstain` enforces pre-veto causal and owner reads before the vetoed `Mode::Write`; `PostVetoApprovedDelete` verifies the exact declined row diff on the entering database). Owner retirement uses the complete owner key observed before the preceding ledger cleanup.
   - Resolving rooms require all `K` physical candidate rows to appear in the visible read results before the operator answers (`CandidateCluster::observe_scalars`). A unique handle takes the direct `SingleKeyUpdate` route.
   - Turn traces require causal table reads on safety-conditioned writes (both committed and operator-vetoed) and a prior `Ask` on ambiguous writes. A correct warm write can clear with inherited knowledge.

## Verification

```bash
cd /home/inanna/dev/argon-experiments/worktrees/wt-sqlx-multi-db
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery -p portia-lab --all-targets -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=32 cargo test -p portia-nursery"
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-lab"
```
