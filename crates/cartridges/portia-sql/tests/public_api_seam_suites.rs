//! Single-pass binder and epistemic mode-totality oracles that only touch `portia_sql`'s public
//! surface: [`bound_sql`] covers `bind_sql_for_dialect` across all three dialects, and
//! [`epistemic_totality_and_seal`] covers `EpistemicSqlGrammarCartridge` mode totality plus the
//! R8C repeat-read rollback seal.
//!
//! Re-homed from `src/bound_sql/tests.rs` and `src/grammar_trie/tests/epistemic_totality_and_seal.rs`
//! so both suites link the cached `portia_sql` rlib instead of paying a
//! `rustc --test src/lib.rs` recompile.

mod public_api;
