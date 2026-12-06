//! Programmatic per-table `UPDATE`/`INSERT` arity & type specialization and homonym-safe
//! cross-table `SELECT`/`WHERE` column partitioning, verified under pure-Rust `llguidance` +
//! `toktrie` (synthetic BPE and a cached `Qwen3.5` HF `tokenizer.json` when available).
//!
//! Re-homed from `src/grammar_trie/tests/typed_numeric/` so the suite links the cached
//! `portia_sql` rlib instead of paying a `rustc --test src/lib.rs` recompile.

mod typed_numeric;
