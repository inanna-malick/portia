# `portia-worlds-extra` — category and Rust AST worlds

This crate owns both implementations. Keep it independent of `portia-nursery`, `portia-sql` and `sqlx` (including test dependencies).
`portia-nursery::category` and `portia-rust-ast` are compatibility exports, not alternate implementations.

## Category worlds (`src/category/`)

- `tape.rs`: partitioned `LatentRootId` and label-keyed `ChoiceTape` replay. Preserve draw labels, order, and fork paths.
- `world.rs`, `lexicon.rs`: typed values, scenario bank, and disjoint `CalibrationFit`, `InternalDev`, `InternalFresh` inventories. Never fit on `InternalFresh`.
- `morphism.rs`, `shrink.rs`: Hamming-1 twins, held-constant digests, and container-before-leaf shrinking.
- `discourse/`: discourse frames, output contracts, world/twin generation, and the primary renderer.
- `reduction/`: typed premise DAGs, exact algebraic certificates, world/twin generation, and the primary renderer.
- `oracle/`: observation and verdict types plus prompt-free grading; never pass rendered prompts to the grader.

## Rust typed holes (`src/rust_ast/`)

- `spec/`: fixture generation and rustc verification with explicit compile-only, Docker, or trusted in-tree isolation.
- `rust_ast_lens/`: tree-sitter/syn hole discovery, grammar synthesis, splicing and structural sandbox checks.
- `rust_driver/`: interactive editing, dialogic affordances and operator consent through `EpistemicDomainEnv`.
- `offline_sweep/`: deterministic or worker-backed transcript stepping and divergence receipts.

## Verification

`cargo test -p portia-worlds-extra` runs the category suites, Rust AST unit/proptests and worker bridge. Use the repository's Nix build shell.
