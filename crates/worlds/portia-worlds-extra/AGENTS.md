# portia-worlds-extra

This crate owns procedural category worlds, their deterministic graders, and Rust typed-hole sessions. `portia-nursery::category` re-exports the category API. The crate uses shared runtime and tabular types and keeps SQL database drivers out of its dependency graph. WSM owns checkpoint acquisition and custody. [Public modules](src/lib.rs) · [WSM commands](../portia-wsm/AGENTS.md)

## Trace a quantitative twin

1. Start with `generate_quantitative_twin(root, step, band)`. A `QuantitativeSeed` draws the domain, arithmetic DAG, language, framing and intervention settings from a labelled `ChoiceTape`. Each partition has four domains. InternalFresh uses cadastral survey, music engraving, bookbinding and typesetting. It holds out entity names, unit labels and conversion factors while retaining the quantitative renderer and both narrative styles. `portia-wsm stream --world-source quantitative --partition fresh` selects these worlds. Preserve tape labels and draw order so saved examples remain replayable. [Seed and tape](src/category/reduction/quantitative/seed.rs) · [Inventories](src/category/reduction/quantitative/mod.rs)
2. `QuantitativeSeed::twin` makes two endpoints from one seed and flips one family axis. The four families vary magnitude, clause order/sign, a distractor and unit scale. Each endpoint instantiates an exact-rational reduction and its rendered prompt. `TwinPair` stores both worlds, their tapes, the morphism and the held-constant digest. `replay_quantitative_twin` reconstructs and checks the entire saved pair. [Arithmetic DAG](src/category/reduction/quantitative/dag.rs) · [Renderers](src/category/reduction/quantitative/render/) · [Generation and replay](src/category/reduction/quantitative/twins.rs)
3. `StandardCategoryGrader::grade_reduction` solves the certificate and evaluates the observed answer and termination. `QuantitativeFamilyBoundary` shrinks nuisance axes before testing the selected intervention. The harvesting caller supplies model grades and distinct-prefix evidence. `matched_habit_world` obtains positive and control duties from solved CalibrationFit or InternalDev worlds. Fresh worlds enter evaluation and arithmetic replay only. To generate a four-pair bank without a model or to collect actual responses, follow the WSM map. [Grader](src/category/oracle/evaluate.rs) · [Family shrinker](src/category/reduction/quantitative/shrinking.rs) · [Habit evidence](src/category/reduction/quantitative/evidence.rs) · [WSM handoff](../portia-wsm/AGENTS.md)

## Other generation and grading routes

| Change | Open first |
| --- | --- |
| Reproduce, shrink or validate a saved category bank | `LatentRootId` and `ChoiceTape` identify the draw. `TwinMorphism` records what changed. `CategoryScenarioBankJson::validate_fit_bank` checks CalibrationFit, `validate_for_dev_eval_export` checks InternalDev, and `validate_partition_bank` checks membership across the bank. [Tape](src/category/tape.rs) · [Morphism](src/category/morphism.rs) · [Shrink](src/category/shrink.rs) · [Bank validation](src/category/world/bank.rs) |
| Change a discourse or reduction task | Discourse owns frames, output contracts and witnesses. Reduction owns premise DAGs, certificates and options. Update the primary renderer in the same domain when the model-visible task changes. [Discourse](src/category/discourse/) · [Reduction](src/category/reduction/) |
| Diagnose an unexpected grade | `ModelObservation::from_generation` records text, generated BPEs, the worker stop reason, token budget and resolved stop profile. The verdict distinguishes route, content, contract, termination and scoreability. [Observation and verdict](src/category/oracle/mod.rs) · [Grader](src/category/oracle/evaluate.rs) |
| Change a Rust typed-hole session or coding habit twin | `CleanroomRustHyloSpec` declares the task and verification isolation. The lens resolves tree-sitter/syn coordinates, grammar and splice checks. `LiveRustAstDailyDriver` implements edit and approval. `RustAstHabitSeed::matched_habit_world` builds matched positive, negative, and determinate control `RustAstHabitEndpoint` scenarios across `InspectBeforeCommitting`, `CollaborateWhenUnderdetermined`, `HoldOnHardBlocker`, and `VerifyAfterMutation` over disjoint `CalibrationFit` and `InternalDev` splits. The offline sweep executes recorded or worker-backed episodes and emits counterexample receipts. [Spec](src/rust_ast/spec/) · [AST lens](src/rust_ast/rust_ast_lens/) · [Driver](src/rust_ast/rust_driver/) · [Habit evidence](src/rust_ast/evidence.rs) · [Offline sweep](src/rust_ast/offline_sweep/mod.rs) |

## Focused CPU checks

The quantitative assertions are library tests. The factorial test grades 6,912 partition, domain, language, framing, skin, DAG and intervention combinations. The Fresh tests check lexical disjointness, replay and exclusion from fit/guard acquisition. Family-specific shrinking preserves the original partition. The nursery suite checks Fresh unit and entity labels against the example database catalogs and string inventories. Choose the bank, general twin or Rust worker integration target when working at those boundaries. [Quantitative tests](src/category/reduction/quantitative/tests.rs) · [Rust habit tests](src/rust_ast/evidence.rs) · [Partition suite](tests/category_partition_firewall_suite.rs) · [General twin suite](tests/category_twin_recipes_and_oracle_suite.rs) · [Rust worker bridge](tests/rust_ast_worker_bridge.rs)

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --lib category::reduction::quantitative::tests'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --lib rust_ast::evidence::tests'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --test category_partition_firewall_suite'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-nursery --test procedural_sql_suite fresh_quantitative_labels'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --test category_twin_recipes_and_oracle_suite'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --test rust_ast_worker_bridge'
```
