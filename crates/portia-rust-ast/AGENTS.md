# Rust AST research harness

This crate implements Rust typed-hole generation, live editing and ternary hylo experiments. It plugs into the runtime through `EpistemicDomainEnv` and `EpisodeObservation`. The lab CLI invokes its driver for `--app rust-ast`.

- `src/spec/` builds a `CleanroomRustHyloSpec` from a `RustFixture` with a language, Rust domain, hole count and seed. It defines typed failure diagnoses and runs the sealed-witness checks with `rustc --test`.
- `src/rust_ast_lens/` uses tree-sitter-rust and syn for hole discovery, outlines and body splicing. The session's outline phase and set of answered operator affordances determine legal steps.
- `src/rust_driver/` adapts those sessions to the runtime (`WorkspaceSource`, `has_pending_dialogic_affordances` scoped to `spec.dialogic_affordances`, and `WriteConfirmState::OperatorVetoed` sealing `Write` / `Ask` / `Result` in `legal_modes`). It persists edited source, tracks `RustFnName` versions and can verify the final module with rustc.
- `src/offline_sweep/` drives deterministic or worker-backed episodes and records divergence receipts.
- `src/v2_ternary_hylo/` tests FORK, ASK and INLINE seam classification, recurrent-state rollback, `tempfile::TempDir`-isolated PyTorch activation capture (`capture_bridge.rs`), and collateral effects.
- `tests/` checks the live worker protocol over pipes and the ternary compilation and rollback invariants.

Run `nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-rust-ast"` for the full crate suite.
