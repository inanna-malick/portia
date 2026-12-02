# portia-worlds-extra

The public modules are `category` and `rust_ast`. `portia-nursery::category` re-exports the former. This crate uses the shared runtime and tabular result types and stays independent of SQL database drivers and the SQL nursery.

## Category generation and grading

| Work | Entry point |
| --- | --- |
| Reproduce a generated world or pair | `src/category/tape.rs` defines `LatentRootId` and `ChoiceTape`. Preserve the draw labels, their order and fork paths. `category/morphism.rs` records the change between arms. `category/shrink.rs` minimizes a failing case. |
| Read or validate a bank | `category/world/bank.rs` defines `CategoryWorldSpec` and `CategoryScenarioBankJson`. Use `validate_fit_bank` for `CalibrationFit`, `validate_for_dev_eval_export` for `InternalDev`, or `validate_partition_bank` to check a bank and the partition membership of its worlds and twins. |
| Change a discourse or reduction world | `category/discourse/` owns frames, output contracts, witnesses and the primary renderer. `category/reduction/` owns premise DAGs, algebraic certificates, options and the primary reduction renderer. Keep rendering choices separate from witnesses used for grading. |
| Change a quantitative intervention | `category/reduction/quantitative/seed.rs` replays `QuantitativeSeed` through the choice tape. `dag.rs` defines the underlying arithmetic, `render/` realizes the language and narrative register, `twins.rs` regenerates the pair, and `evidence.rs` supplies measured-duty definitions and matched habit controls. Quantitative domains have separate Fit and Dev inventories. |
| Grade model output | `category/oracle/mod.rs::ModelObservation::from_generation` takes the emitted BPE IDs, text, worker stop reason, token budget and the loaded `ResolvedStopProfile`. `StandardCategoryGrader` checks the typed world and observation for routing, content, contract and termination. |

## Rust typed-hole worlds

`src/rust_ast/spec/` defines `CleanroomRustHyloSpec` and the `RustVerifyIsolation` policy. `rust_ast_lens/` uses tree-sitter and syn for hole coordinates, grammar construction and splice checks. `rust_driver/` implements `LiveRustAstDailyDriver`, including the interactive edit and approval path. Start at `rust_ast/offline_sweep/mod.rs` for recorded turns, worker-backed episodes and counterexample receipts.

## Verification

The category partition and twin tests check provenance through the normal generators and graders. The Rust bridge suite exercises the worker protocol and the transcript-stepper suite checks the oracle boundary.

```bash
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-worlds-extra --test category_partition_firewall_suite --test category_twin_recipes_and_oracle_suite'
nix-shell --run 'CARGO_BUILD_JOBS=2 cargo test -p portia-worlds-extra --test rust_ast_worker_bridge --test proptest_transcript_stepper_and_oracle_seam'
```
