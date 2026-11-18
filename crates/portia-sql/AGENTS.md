# `portia-sql` — Agent Map (`crates/portia-sql/AGENTS.md`)

`portia-sql` implements Portia's 3-dialect (`SQLite`, `PostgreSQL`, `MySQL`) relational database backend, single-pass `sqlparser` binder, progressive schema-discovery grammar cartridge (`EpistemicSqlGrammarCartridge`), programmatic ANSI SQL `.lark` assembler, and `LiveSqlSessionDriver`.

---

## Module Map

- `src/backend/` — Multi-database `sqlx` + `sea-schema` execution (`SqlxMultiDbBackend`):
  - `connection/` — 5-variant `DbTarget` (`SqliteMemory`, `SqliteFile`, `SqliteUrl`, `PostgresUrl`, `MySqlUrl`), `VACUUM INTO` SQLite sandbox cloning (`sandbox.rs`), `PRAGMA data_version` + table-digest epoch tracking (`sqlite_epoch.rs`), and credential redaction (`redaction.rs`).
  - `discovery/` — Live catalog introspection (`sqlite.rs`, `sqlite_view_types.rs`, `postgres_mysql.rs`, `type_norm.rs`) normalizing native SQLite/Postgres/MySQL base tables and views into `TableSchema { relation_kind, .. }` (`SHOW TABLES;` and `DESCRIBE <table>;` row formatters incl. `has_default`, plus two-pass SQLite view dependency ordering and recursive `sqlparser` `CREATE VIEW` column-type inference whenever `PRAGMA table_info` `ctype` is empty).
  - `execution/` — Streaming read-only queries with row/byte/timeout budgets (`executor.rs`, `sqlite_read.rs`, `row_decode.rs`) and `SAVEPOINT`-guarded transactional writes (`write_tx.rs`, `write_error.rs`, `max_write_rows` rollback).
- `src/bound_sql/` (`8` files — at directory cap) — Canonical single-pass `sqlparser` AST binder (`bind_sql_for_dialect` -> `BoundSqlStatement { Probe, Read, Write }`) with reachable catalog-bound physical column references, wildcard references and explicit INSERT target columns, plus normalized `SHOW TABLES;` / `DESCRIBE <table>;` probe command parser (`src/bound_sql/mod.rs:141`).
- `src/grammar_trie/` — Turn-stateful `H = 0` epistemic grammar cartridge:
  - `cartridge/automaton.rs`, `cartridge/span_grammar.rs` — `EpistemicSqlGrammarCartridge`, `CatalogDiscovery { Undiscovered, Discovered }`, `SessionMutability { ReadOnly, ReadWrite }`, and `EpistemicPhaseState`. Discovery, pending rollback/revision, operator consent, and write verification are independent. Pending writes seal Result, and an unverified commit allows only empty Result rows.
  - `lark/` — Programmatic dialect-aware `.lark` specialization over compile-time `include_str!` templates `grammars/portable_sql_{expr_core,dml}.lark` (required `FROM` clause, 1-level bounded `subquery_stmt`, column-free `insert_num_val` / `insert_any_val` `VALUES` tuples, `LIMIT`/`OFFSET` `NUMERIC_LITERAL`, no `--` double-unary comment gadget, canonical lowercase/ALL-CAPS identifiers, `PORTABLE_SQL_RESERVED_KEYWORDS` + column-disjoint `ALIAS_DOT_PREFIX`, and `numeric_exprs.rs` homonym-safe numeric partitioning).
  - `tests/portable_lark/` — Common-dialect keyword, view and native BPE acceptance suites.
  - `clause_scan.rs`, `catalog_bridge.rs` — Top-level SQL clause/join/where shape scanner (`inspect_top_level_sql_clauses`) and schema catalog helpers.
- `src/engine/` — SQLite `EXPLAIN`/authorizer table-read provenance (`collect_read_tables_via_sqlite_authorizer` in `authorizer.rs`), wire-visible primary-key witnesses and isolated missing-key counterfactuals (`row_provenance/`), `SqlScalar`-keyed shadow database diffing (`shadow_diff.rs`), and thin SQLite table-target helpers (`query_ast.rs`) delegating to `bound_sql`.
- `src/relational_ast/` — Typed predicate AST (`predicate/`), SQLite `CHECK` constraint importer & FK schema graph (`schema/`), and row evaluator (`eval/`).
- `src/session/` — Stateful OODA-SQL session driver (`LiveSqlSessionDriver` implementing `portia_runtime::EpistemicDomainEnv`):
  - `sql_session/` — `probe_exec.rs` (increments `task_probes_executed` only), `read_exec.rs` (tracks wire-visible observations and suppresses unchanged repeats within a database epoch), `write_exec.rs` (`Approve | Veto | Revise(note)` + `yolo`), `ask_exec.rs`, `epoch_state.rs` (`with_epistemic_cartridge`, `begin_new_task()`), and `types.rs` (`TaskEpistemicState`).
  - `observation/` — `DriverObservation` (`envelope.rs`), `<tool_response>` JSON serializer (`wire.rs`: `format_observation_wire_chunk`, `format_live_schema_summary`), and `ops.rs`.
  - `ask_protocol/` — `AskInteractionMode`, `AskUserReply`, `CoroutineStepEffect`, and `widget.rs`.
- `src/table_name.rs` — Dialect-aware identifier case-folding (`TableName`, `IdentifierCaseSemantics`).
- `src/schema_normalizer.rs` — `<schema>` DDL normalization, FK-cardinality annotations, and compact table-directory rendering.
- `src/v2_pointer_bridge/` — Dual-span FK pointer routing helpers bridging `portia-compiler` GQA numerics.
- `tests/` — 5 integration/property suites (`cleanroom_sql_suite.rs`, `proptest_episode_sql_seam.rs`, `proptest_lark_binder_sqlite_seam.rs`, `v2_lark_bpe_straddle_suite.rs`, etc.) alongside in-module `src/*/tests/`.

---

## Trunk-Grafting Guidance & Invariants

- **Single Epistemic Derivation Door (`src/session/sql_session/epoch_state.rs:164-179`):** `LiveSqlSessionDriver::with_epistemic_cartridge` constructs `EpistemicSqlGrammarCartridge` for both `legal_modes()` and `payload_grammar_spec()`. Widen `TaskEpistemicState` (`sql_session/types.rs`) + `EpistemicPhaseState` (`automaton.rs`) rather than adding separate legality checks in `session/` or `portia-cli`.
- **Dual-Consumer Keyword & Binder Lockstep:** `PORTABLE_SQL_RESERVED_KEYWORDS` (`keywords_and_idents.rs:50`) drives both `.lark` identifier exclusions and `bound_sql/scope_cols.rs:124-125` validation. Any SQL accepted by `grammar_trie` must also be accepted by `bind_sql_for_dialect` (verified by `tests/proptest_lark_binder_sqlite_seam.rs`).
- **Compile-Time `include_str!` `.lark` Templates:** Editing `grammars/portable_sql_*.lark` requires rebuilding `portia-sql` and running `tests/v2_lark_bpe_straddle_suite.rs` + `proptest_lark_binder_sqlite_seam.rs`.
- **Write-Confirm Observation Byte-Equality:** `yolo = false` + `WriteConfirmReply::Approve` must emit the exact same `<tool_response>` wire bytes as `yolo = true` (`src/session/ask_protocol/mod.rs:19-22`).
- **Dialect Widening Fan-Out:** Adding or modifying `SqlDialectKind` (`backend/connection/target.rs`) requires matching arms in `TableName::for_dialect` (`table_name.rs`), `bound_sql/scope_cols.rs`, and `grammar_trie/lark/keywords_and_idents.rs`.

- `inspect_sql_for_dialect` inspects CTE-prefixed writes and conflict policies. `bind_sql_for_dialect` applies execution policy. `engine/order.rs` computes SQL tie ranks. `engine/row_provenance/` checks physical projection origins and wire-visible candidate tuples, and checks whether removing the supplied primary keys under a rolled-back savepoint on a disposable SQLite copy empties the result or falsifies an existence read. Its shared `probe_mutation` returns the bound read outcome from a trigger-isolated savepoint for causal comparisons.

PostgreSQL and MySQL JSON cells retain the database document text on the flat wire, including nested numeric literals. SQLite BOOLEAN affinity maps stored integers 0 and 1 to booleans and preserves other storage classes.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=32 cargo test -p portia-sql"
```
