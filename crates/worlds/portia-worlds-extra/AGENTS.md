# `portia-worlds-extra` — category and Rust AST worlds

This crate owns both implementations. Keep it independent of `portia-nursery`, `portia-sql` and `sqlx` (including test dependencies).
`portia-nursery::category` re-exports the category world; Rust AST callers use `portia_worlds_extra::rust_ast` directly.

## Category worlds (`src/category/`)

- `tape.rs`: partitioned `LatentRootId` and label-keyed `ChoiceTape` replay. Preserve draw labels, order, and fork paths.
- `world/` (`mod.rs`, `values.rs`, `bank.rs`), `lexicon.rs`: typed values (`RationalValue`, `SemanticValue`), scenario bank (`CategoryScenarioBankJson`), and disjoint `CalibrationFit`, `InternalDev`, `InternalFresh` inventories. Never fit on `InternalFresh`.
- `morphism.rs`, `shrink.rs`: Hamming-1 twins, held-constant digests, and container-before-leaf shrinking.
- `discourse/`: discourse frames, output contracts, and the primary renderer. `generate/` builds worlds, paired recipes (`twins.rs`), witnesses and reference responses (`witness.rs`).
- `reduction/`: typed premise DAGs (`dag.rs`), exact algebraic certificates (`algebra/`), and the primary renderer (`render_primary.rs`). `generate/` separates algebra-specific premise builders, option construction, upstream stages and twin transformations.
- `reduction/quantitative/` generates exact rational reductions for four Fit and four Dev ontologies. The seed pins the domain, language, framing, narrative register (reconciliation or shift handover), computation and four intervention coordinates. `dag.rs` lowers unit-normalized postings, `render/` supplies the matching six-language narratives, and `twins.rs` verifies each recorded pair against both seed tapes. `evidence.rs` retains the exact result, intermediate balance and distractor witness with the shared epistemic projection. Its quantitative precommitment trials use solved one-premise reductions for underdetermination and contradiction, and single-coordinate DAG twins for distractors and verified outliers. The paired control must lack the target warrant. `shrinking.rs` preserves the original generator and one-axis intervention during minimization. Fresh has no quantitative inventory and fails closed.
- `oracle/mod.rs`: observation and verdict types and the `CategoryGrader` contract. Use `ModelObservation::from_generation` with the checkpoint’s `ResolvedStopProfile` before grading or storing an observation. Grade the semantic stop reason. Never pass rendered prompts to the grader.
- `oracle/evaluate.rs` combines discourse witness/termination checks (`discourse.rs`), committed choices (`options.rs`), conclusion parsing (`anchors.rs`), and semantic matching (`semantic.rs`).

The native DAG uses language-independent domain entity slugs. Narrative register, report/question order, and language affect rendering only. Targeted boundary mining removes non-target nuisance axes while the original failure reproduces, then accepts the single authored family flip.

## Rust typed holes (`src/rust_ast/`)

- `spec/`: fixture generation and rustc verification with explicit compile-only, Docker, or trusted in-tree isolation.
- `rust_ast_lens/`: tree-sitter/syn hole discovery, grammar synthesis, splicing and structural sandbox checks.
- `rust_driver/`: interactive editing, dialogic affordances and operator consent through `EpistemicDomainEnv`.
- `offline_sweep/`: deterministic or worker-backed transcript stepping and divergence receipts.

## Verification

`cargo test -p portia-worlds-extra` runs the category suites, Rust AST unit/proptests and worker bridge. Use the repository's Nix build shell.

The Rust AST result grammar uses shared tabular output from `portia-sql-types`; do not link SQL catalog, database or compiler code here.
