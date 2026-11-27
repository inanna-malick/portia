# `portia-worlds-extra` — category and Rust AST worlds

This crate owns both implementations. Keep it independent of `portia-nursery`, `portia-sql` and `sqlx` (including test dependencies).
`portia-nursery::category` re-exports the category world; Rust AST callers use `portia_worlds_extra::rust_ast` directly.

## Category worlds (`src/category/`)

- `tape.rs`: partitioned `LatentRootId` and label-keyed `ChoiceTape` replay. Preserve draw labels, order, and fork paths.
- `world.rs`, `lexicon.rs`: typed values, scenario bank, and disjoint `CalibrationFit`, `InternalDev`, `InternalFresh` inventories. Never fit on `InternalFresh`.
- `morphism.rs`, `shrink.rs`: Hamming-1 twins, held-constant digests, and container-before-leaf shrinking.
- `discourse/`: discourse frames, output contracts, and the primary renderer. `generate/` builds worlds, paired recipes (`twins.rs`), witnesses and reference responses (`witness.rs`).
- `reduction/`: typed premise DAGs, exact algebraic certificates, and the primary renderer. `generate/` separates algebra-specific premise builders, option construction, upstream stages and twin transformations.
- `oracle/mod.rs`: observation and verdict types and the `CategoryGrader` contract. Never pass rendered prompts to the grader.
- `oracle/evaluate.rs` combines discourse witness/termination checks (`discourse.rs`), committed choices (`options.rs`), conclusion parsing (`anchors.rs`), and semantic matching (`semantic.rs`).

## Rust typed holes (`src/rust_ast/`)

- `spec/`: fixture generation and rustc verification with explicit compile-only, Docker, or trusted in-tree isolation.
- `rust_ast_lens/`: tree-sitter/syn hole discovery, grammar synthesis, splicing and structural sandbox checks.
- `rust_driver/`: interactive editing, dialogic affordances and operator consent through `EpistemicDomainEnv`.
- `offline_sweep/`: deterministic or worker-backed transcript stepping and divergence receipts.

## Verification

`cargo test -p portia-worlds-extra` runs the category suites, Rust AST unit/proptests and worker bridge. Use the repository's Nix build shell.

The Rust AST result grammar uses shared tabular output from `portia-sql-types`; do not link SQL catalog, database or compiler code here.
