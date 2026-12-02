# portia-worlds-extra

This crate owns procedural category worlds, their deterministic graders, and Rust typed-hole sessions. `portia-nursery::category` re-exports the category API. The crate uses shared runtime and tabular types and keeps SQL database drivers out of its dependency graph. WSM owns checkpoint acquisition and custody. [Public modules](src/lib.rs) · [WSM commands](../portia-wsm/AGENTS.md)

## Trace a quantitative twin

1. Start with `generate_quantitative_twin(root, step, band)`. A `QuantitativeSeed` draws the domain, arithmetic DAG, language, framing and intervention settings from a labelled `ChoiceTape`. Four domains belong to CalibrationFit and four different domains to InternalDev. InternalFresh has no quantitative inventory. Preserve tape labels and draw order so saved examples remain replayable. [Seed and tape](src/category/reduction/quantitative/seed.rs) · [Inventories](src/category/reduction/quantitative/mod.rs)
2. `QuantitativeSeed::twin` makes two endpoints from one seed and flips one family axis. The four families vary magnitude, clause order/sign, a distractor and unit scale. Each endpoint instantiates an exact-rational reduction and its rendered prompt. `TwinPair` stores both worlds, their tapes, the morphism and the held-constant digest. `replay_quantitative_twin` reconstructs and checks the entire saved pair. [Arithmetic DAG](src/category/reduction/quantitative/dag.rs) · [Renderers](src/category/reduction/quantitative/render/) · [Generation and replay](src/category/reduction/quantitative/twins.rs)
3. `StandardCategoryGrader::grade_reduction` solves the certificate and evaluates the observed answer and termination. `QuantitativeFamilyBoundary` shrinks nuisance axes before testing the selected intervention. The harvesting caller supplies model grades and distinct-prefix evidence. `matched_habit_world` obtains the positive and control duties from the solved world. To generate a four-pair bank without a model or to collect actual responses, follow the WSM map. [Grader](src/category/oracle/evaluate.rs) · [Family shrinker](src/category/reduction/quantitative/shrinking.rs) · [Habit evidence](src/category/reduction/quantitative/evidence.rs) · [WSM handoff](../portia-wsm/AGENTS.md)

## Other generation and grading routes

| Change | Open first |
| --- | --- |
| Reproduce, shrink or validate a saved category bank | `LatentRootId` and `ChoiceTape` identify the draw. `TwinMorphism` records what changed. `CategoryScenarioBankJson::validate_fit_bank` checks CalibrationFit, `validate_for_dev_eval_export` checks InternalDev, and `validate_partition_bank` checks membership across the bank. [Tape](src/category/tape.rs) · [Morphism](src/category/morphism.rs) · [Shrink](src/category/shrink.rs) · [Bank validation](src/category/world/bank.rs) |
| Change a discourse or reduction task | Discourse owns frames, output contracts and witnesses. Reduction owns premise DAGs, certificates and options. Update the primary renderer in the same domain when the model-visible task changes. [Discourse](src/category/discourse/) · [Reduction](src/category/reduction/) |
| Diagnose an unexpected grade | `ModelObservation::from_generation` records text, generated BPEs, the worker stop reason, token budget and resolved stop profile. The verdict distinguishes route, content, contract, termination and scoreability. [Observation and verdict](src/category/oracle/mod.rs) · [Grader](src/category/oracle/evaluate.rs) |
| Change a Rust typed-hole session | `CleanroomRustHyloSpec` declares the task and verification isolation. The lens resolves tree-sitter/syn coordinates, grammar and splice checks. `LiveRustAstDailyDriver` implements edit and approval. The offline sweep executes recorded or worker-backed episodes and emits counterexample receipts. [Spec](src/rust_ast/spec/) · [AST lens](src/rust_ast/rust_ast_lens/) · [Driver](src/rust_ast/rust_driver/) · [Offline sweep](src/rust_ast/offline_sweep/mod.rs) |

## Focused CPU checks

The quantitative assertions are library tests. They compare both endpoints with independently computed arithmetic, reject changed evidence and cross-partition seeds, and exercise family-specific shrinking. Choose the bank, general twin or Rust worker integration target when working at those boundaries. [Quantitative tests](src/category/reduction/quantitative/tests.rs) · [Partition suite](tests/category_partition_firewall_suite.rs) · [General twin suite](tests/category_twin_recipes_and_oracle_suite.rs) · [Rust worker bridge](tests/rust_ast_worker_bridge.rs)

```sh
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --lib category::reduction::quantitative::tests'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --test category_partition_firewall_suite'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --test category_twin_recipes_and_oracle_suite'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-worlds-extra --test rust_ast_worker_bridge'
```
