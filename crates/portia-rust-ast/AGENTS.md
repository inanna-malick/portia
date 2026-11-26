# `portia-rust-ast` — Agent Map (`crates/portia-rust-ast/AGENTS.md`)

`portia-rust-ast` implements Rust typed-hole generation, `RustAstHoleGrammarCartridge` structural `.lark` grammars, and live AST editing sessions. It plugs into `portia-runtime` through `EpistemicDomainEnv` and `EpisodeObservation`, and `portia-lab` invokes its driver for `--app rust-ast`.

- `src/spec/` — Builds a `CleanroomRustHyloSpec` from a `RustFixture` with a language, `RustDomain`, hole count, and seed, defining typed `RustAstFailure` diagnoses and running unified `verify_rust_source_with_rustc` verification under explicit `RustVerifyIsolation { CompileOnlyMetadata, DockerSandboxedExec, TrustedInTreeSelfTest }` with `killpg` wall-clock process-group timeouts (`10s` `rustc`, `5s` binary/container exec).
- `src/rust_ast_lens/` — Uses `tree-sitter-rust` and `syn` for hole discovery, outlines, `RustAstHoleGrammarCartridge` synthesis, body splicing, and structural AST sandbox guards (`validate_hole_replacement_block_ast` & `validate_rust_module_sandbox_ast` rejecting `unsafe`, `include_str!`/`include_bytes!`/`env!`/`option_env!`/`asm!`, and `std::{process, fs, net}`). The session's outline phase and answered operator affordances determine legal steps.
- `src/rust_driver/` — Adapts AST sessions to `portia-runtime` (`WorkspaceSource`, `has_pending_dialogic_affordances` scoped to `spec.dialogic_affordances`, and `WriteConfirmState::OperatorVetoed` sealing `Write` / `Ask` / `Result` in `legal_modes`), with test-only scripted fanout fixtures in `hylo_fanout.rs`, persisting edited source, tracking `RustFnName` versions, and delegating final `rustc` checks to `spec::verify_rust_source_with_rustc`.
- `src/offline_sweep/` — Drives deterministic (`TrustedInTreeSelfTest`) or live worker-backed (`CompileOnlyMetadata` default) episodes and records divergence receipts.
- `tests/` — Verifies the live worker protocol over pipes (`rust_ast_worker_bridge.rs`) and `proptest` transcript stepper / oracle seam invariants (`proptest_transcript_stepper_and_oracle_seam.rs`).

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-rust-ast && CARGO_BUILD_JOBS=2 cargo clippy -p portia-rust-ast --all-targets -- -D warnings"
```
