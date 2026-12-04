# portia-sql-types

This solver-free crate owns the SQL session facts, rule names, result values and wire contracts shared by the relay, SQL driver and recorded histories. Catalog relations, key constraints and backend execution live in `portia-sql`. The relay re-exports the shared mode labels and routes. Typed SQL action names and observation receipt verbs have their own vocabulary.

## Modules

- `src/session.rs` defines `SqlDialectKind`, `SessionAccessMode`, `InteractionChannel` and `SqlSessionSocket`. At byte zero, the socket identifies dialect, lifetime database access and caller. `src/affordance.rs` describes the loaded modes and their payloads in display order. Read-only sessions omit Write. `strip_system_envelope` checks the entire table against the declared session and returns the unconsumed wire. For recorded observations, `SessionAccessMode::deserialize_observed` recovers typed read-only/read-write evidence and the historical true flag. An absent field or historical false flag means access was unobserved.
- `src/rule.rs` defines `EpistemicRuleTag`, its signed wire inventory, and the `SqlRuleModes` trait. `src/mode.rs` defines the implementing `Mode`, its wire labels, router coordinates and payload routes.
- The optional `sql-parser` feature enables `src/lexer.rs`. It maps each SQL dialect to its parser and exposes literal-aware wire delimiter checks and the source byte offsets of a SELECT projection used by calibration.
- `src/result/mod.rs` defines ordered row objects, duplicate-key checks, `ResultWireCommit` and `ResultPayload`. A cursor commit uses `RETURN rows` or `RETURN empty` followed by a newline, the literal prefix `Summary: ` and safe prose. The SQL driver resolves the rows from its cursor. A self-contained explicit answer carries `rows` and `summary`. Its Lark grammar supplies vocabulary slices for the bounded summary head and body so the worker can admit ordinary text in bulk. Resolved results may store driver-supplied `verified_sql`. `ResultPayload::selector_byte` identifies the first differing byte of the two cursor directives for checkpoint and tape alignment.
- `src/result/scalar.rs`, `relation.rs` and `prose.rs` own canonical SQL scalars and blob displays, typed projection comparison, and terminal prose validation respectively. `src/result/tests.rs` checks row ordering, cursor bounds, reserved framing and grammar/parser agreement.

Run `nix-shell --run "CUDA_VISIBLE_DEVICES= cargo test -p portia-sql-types --all-features"` when changing shared wire or SQL tokenization semantics.
