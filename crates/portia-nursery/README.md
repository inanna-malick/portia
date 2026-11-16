# `portia-nursery`

Procedural SQL worlds, multi-turn `O(b^d)` branching scenario trees, 7-dimensional stress lattices, shadow-SQLite reference oracles, and verified Rust AST hole lenses for `portia-lab`.

See [`AGENTS.md`](AGENTS.md) for the full module map, type flow, and invariants.

## Modules

- **`nursery_scenario`** — Shared coordinate types (`AppType`, `WorldPartition`, 8-language `ScenarioLanguage`, `DomainSkin`, `ScenarioCoordinate`) and `rustc --test` verification harnesses.
- **`roguelite_lattice`** — 7-dimensional `RogueliteStressVector`, `BiasedScaleBand` (`SubSweetSpotFloor`, `TacticalSweetSpot`, `DeepDungeon`, `ExtremeBossFloor`) samplers, `IdentifierSwarm` Hamming-distance lookalike generators, and hylomorphic multi-axis cliff shrinkers (`shrink_stress_vector_to_irreducible_cliff`, `find_exact_wipeout_cliff`).
- **`procedural_sql`** — Unified partitioned SQLite world generator (`CalibrationTrain` disjoint from `HeldOutEval` and `examples/*.sqlite`), counterfactual `R0..R10` calibration fanout, `O(b^d)` multi-turn `ScenarioBranchTree` generator, and shadow-SQLite `NodeOracleSpec` evaluator.
- **`rust_ast_lens`** & **`v2_ternary_hylo`** — `syn` and `tree-sitter-rust` `todo!("...")` hole extraction, Lark hole grammars, octo-merge splicing, and ternary `FORK / ASK / INLINE` seam corpora.

## Running Tests

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy -p portia-nursery --tests -- -D warnings"
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=24 cargo test -p portia-nursery"
```
