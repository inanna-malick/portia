# portia-sql-types

This is the shared tabular result wire contract, not a database driver. Keep it independent of `portia-core`, `portia-sql`, and the compiler.

- `src/result/mod.rs`: ordered rows, duplicate-key rejection, result JSON schema, bounded Lark grammar, and terminal payload parsing. Generated SQL commits use `RETURN rows` or `RETURN empty` followed by `\nSummary: ` and validated prose. Parsing accepts legacy unanchored prose and returns only the summary body. Resolved cursor results may serialize `verified_sql` as driver provenance. Explicit model JSON must be an object with only `rows` and `summary` (never a positional array); answer equality compares those two fields.
- `scalar.rs` and `relation.rs`: canonical SQL scalars, blob display, and typed projection comparison.
- `prose.rs`: terminal prose validation shared with the relay; `tests.rs` checks grammar/parser agreement.
- Keep table catalog and foreign-key definitions in `portia-sql/src/schema/`.

- `src/session.rs` owns SQL dialect, access, interaction channel and physical session socket. New cold sessions disclose the connected SQL tool. Readers accept both byte-exact socket forms in recorded histories.
- `src/rule.rs` owns the signed SQL rule inventory and its action interpretation. `portia-core::Mode` implements `SqlRuleModes`.
- The optional `sql-parser` feature exposes `lexer` for dialect parsing, literal-aware relay delimiters and SELECT calibration byte offsets. Solver-free consumers can use session and result types independently.


`ResultPayload::selector_byte` locates the first differing byte of a cursor-based RETURN directive so the runtime and saved tape can project the physical checkpoint token. Explicit JSON rows use the separate JSON wire grammar.
