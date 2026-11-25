# `portia-rust-ast` — Agent Map (`crates/portia-rust-ast/AGENTS.md`)

`portia-rust-ast` implements Rust typed-hole generation, `RustAstHoleGrammarCartridge` structural `.lark` grammars, and live AST editing sessions. It plugs into `portia-runtime` through `EpistemicDomainEnv` and `EpisodeObservation`, and `portia-lab` invokes its driver for `--app rust-ast`.

- `src/spec/` — Builds a `CleanroomRustHyloSpec` from a `RustFixture` with a language, `RustDomain`, hole count, and seed, defining typed `RustAstFailure` diagnoses and running sealed-witness checks via `rustc --test`.
- `src/rust_ast_lens/` — Uses `tree-sitter-rust` and `syn` for hole discovery, outlines, `RustAstHoleGrammarCartridge` synthesis, and body splicing. The session's outline phase and answered operator affordances determine legal steps.
- `src/rust_driver/` — Adapts AST sessions to `portia-runtime` (`WorkspaceSource`, `has_pending_dialogic_affordances` scoped to `spec.dialogic_affordances`, and `WriteConfirmState::OperatorVetoed` sealing `Write` / `Ask` / `Result` in `legal_modes`), persisting edited source, tracking `RustFnName` versions, and verifying the final module with `rustc`.
- `src/offline_sweep/` — Drives deterministic or worker-backed episodes and records divergence receipts.
- `tests/` — Verifies the live worker protocol over pipes (`rust_ast_worker_bridge.rs`) and `proptest` transcript stepper / oracle seam invariants (`proptest_transcript_stepper_and_oracle_seam.rs`).

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-rust-ast && CARGO_BUILD_JOBS=2 cargo clippy -p portia-rust-ast --all-targets -- -D warnings"
```
