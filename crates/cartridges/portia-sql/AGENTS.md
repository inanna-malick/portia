# portia-sql

This crate owns dialect-aware SQL masks, binding and execution on SQLite, PostgreSQL and MySQL. A live session specializes its grammar from the facts already disclosed to the model. Schema-independent steering recipes for a checkpoint and wire framing live in the sibling [portia-sql-recipes](../portia-sql-recipes/AGENTS.md) crate.

## Where to investigate

| Observed symptom | Start here | Regression |
| --- | --- | --- |
| A legal token disappears or an out-of-scope qualifier survives after a JOIN | `src/grammar_trie/cartridge/span_grammar.rs` selects the live tier. `src/grammar_trie/lark/dml_builder.rs` dispatches by disclosed relation count. `select_scoping/` implements the source and expression rules. | `wide_post_from_`, `wide_using_paths_` and `tests/v2_lark_bpe_straddle_suite.rs` |
| The mask accepts a query but its reference, type or mutation target is wrong | `src/bound_sql/` resolves the parsed AST against the dialect and visible schemas. `src/backend/discovery/` supplies the catalog types. | `tests/proptest_lark_binder_sqlite_seam.rs` and `tests/multi_dialect_seams_proptest.rs` |
| A mode, permission, cursor or transaction fact changes unexpectedly | `src/session/sql_session/epoch_state.rs` constructs the live cartridge. Inspect the matching action in `sql_session/`, `src/session/observation/` and `src/backend/execution/`. | `src/session/tests/driver/`, `src/session/tests/stateful_proptest/` and `tests/multi_dialect_write_closure_and_ledger_suite.rs` |
| A fitted receiver is absent, armed on the wrong bank or lacks a guard measurement | [portia-sql-recipes](../portia-sql-recipes/AGENTS.md) authors the circuit, duties, placement and capture evidence. The lab supplies the signed worlds and the compiler verifies the fitted release. | `bounded_placement_follows_scoped_twin_readers_and_bank_specific_motors` and the public staged payload fixture there |

## SQL masks and query scope

The mounted entry point is `EpistemicSqlGrammarCartridge`. `LiveSqlSessionDriver::with_epistemic_cartridge` derives both the legal modes and the payload grammar from the same discovery, consent, read-history and write state. `specialize_portable_lark_for_schemas_with_tier` also supports isolated catalog-only checks. `src/session/sql_session/grammar_cache.rs` keys recent live specializations by dialect, disclosed schemas and epistemic state.

`src/grammar_trie/lark/select_scoping/` separates the candidates offered in a SELECT projection from the sources in scope after FROM. The dispatch counts distinct disclosed relations, including tables that the query never joins.

| Disclosed relations | Projection and source ownership |
| --- | --- |
| 1–4 | `single_table.rs` and `multi_join/physical.rs` bind physical projection owners to the eventual sources. `multi_join/projection/{first,residual}.rs` share the bounded lists and their continuations. |
| 5–6 | The Route B projection in `multi_join/projection/catalog.rs` shares typed catalog expressions. Direct qualified physical fields and qualified wildcards constrain the eventual FROM/JOIN. A compound projection can admit a disclosed operand whose owner is absent from that query. The dialect binder rejects an absent owner before the driver reads the database. Concrete physical source frames govern the JOIN prefix and following clauses. An inferred CTE with a computed single-table projection keeps that table's WHERE and ORDER BY scope. |
| 7–64 | Pre-FROM projections still draw from the disclosed catalog. `multi_join/wide.rs` and `analytical/joins.rs` carry the physical names visible after FROM in a native `u64` rule argument. Each JOIN adds its relation before checking ON. WHERE, GROUP BY, HAVING and ORDER BY receive the completed source set. The 64th relation occupies bit 63. |
| 65 and above | The grammar uses the catalog-based fallback for wide physical qualifiers. The binder checks the actual FROM/JOIN frame. The table count is never wrapped into a lower bit. |

For example, after `FROM Invoice INNER JOIN InvoiceLine ON`, a wide-schema physical predicate permits `Invoice.` and `InvoiceLine.`. Even if discovery includes `Track`, the first discriminating BPE for `Track.` is masked. A JOIN that introduces `Track` makes its qualifier available. Check the token bitmap at that cursor as well as acceptance of the complete SQL.

`select_scoping/using_pairs.rs` shares expressions for eligible coalesced keys. A third relation joined with ON can make its own same-named column ambiguous again. `nested/wide.rs` carries the outer frame into correlated subqueries and accounts for inner bindings and the remaining scalar-call depth. `analytical/named.rs` handles CTEs, derived tables and aliases. Physical names remain tied to the source frame, including relations whose columns are unknown. Free analytical aliases need AST resolution. A query can spell `absent.id` using a disclosed `id` and still fail binding because the alias has no declaration.

The mask allows one outer derived source. Its query, CTE bodies and subqueries use flat sources. A Read can contain one set operator. A CTE body uses a single query arm, and the outer WITH query can take the compound tail. Each SELECT frame permits at most four JOINs. On catalogs with up to seventeen relations, the mask rejects a third occurrence of a physical relation even when each occurrence uses a different alias. A CTE name must differ from every disclosed physical relation name. A Write can declare one CTE.

Outer SELECT projection heads and shared list productions admit at most ten entries. Scoped arithmetic, concatenation and CASE branches use compact loop-free repeated tails in the mask without shadow-grammar counters. Scalar parentheses in the mask have at most two levels. Each Boolean predicate permits up to eight ANDs and three ORs. A parenthesized Boolean group permits up to three ANDs and three ORs, counts toward the whole predicate, and contains no further Boolean group.

The static expression template lives in [grammars/portable_sql_expr_core.lark](../../../grammars/portable_sql_expr_core.lark). Its build check roots every declaration, passing `0` to a parameterized `name::_` rule. Keep one declaration per line. `src/grammar_trie/lark/scoped_rules/` shares repeated expression and layout productions. `PORTABLE_SQL_RESERVED_KEYWORDS` governs both identifier emission and binder validation. Date, JSON and aggregate signatures follow the dialect across model scales. Preserve separate numeric, text, Boolean and temporal operands, the scalar-call budget on nested paths, and the requirement for ORDER BY inside ranking windows.

## Open dialect-valid identifiers

Training Wheels Off means that before `SHOW TABLES;` surfaces the full catalog (or while a paged catalog still has unsurfaced relations), a statement may name a relation or column that discovery never disclosed. Once `SHOW TABLES;` surfaces the complete catalog, `.lark` closes relation names over those surfaced relations (keeping un-`DESCRIBE`d surfaced relations open over dialect-valid column names while masking non-existent relation names), and `Mode::Probe` goes directly to `DESCRIBE` over remaining unprobed relations. Probed relations remain closed over their disclosed columns unless the query also introduces an unprobed source, and read-only views remain blocked in DML. The database decides existence of unprobed targets at execution: SQLite reports `no such table` or `no such column` and PostgreSQL reports `relation ... does not exist`. Everything checked before execution still holds: dialect identifier rules and reserved keywords from `PORTABLE_SQL_RESERVED_KEYWORDS`, single-space non-clause-starter `IMPLICIT_ALIAS` rules, omission of `ORDER BY` on ungrouped scalar aggregates without an output alias, the expression and statement budgets, the CTE-name collision check against disclosed physical tables, the one-set-operator Read and one-CTE Write limits, `dml_binder` target ownership plus generated-column policy, and post-commit write-verification closure.

`tests/proptest_lark_binder_sqlite_seam/analytical.rs` and `antipattern_bounds.rs` verify mask and binder acceptance of undisclosed sources alongside closed column checks on purely probed frames, `tests/multi_dialect_seams_proptest.rs` verifies Turn-0 reads and writes on undescribed relations together with inherited write-verification exclusion, and `tests/multi_dialect_write_closure_and_ledger_suite.rs` verifies that the write ledger and commit receipts preserve write-verification obligations across `/reset`. See [Binding, provenance and execution](#binding-provenance-and-execution).

## Binding, provenance and execution

`inspect_sql_for_dialect` classifies the statement, including a WITH prefix on a write. `bind_sql_for_dialect` resolves it against the session's disclosed schemas and returns `BoundSqlStatement::{Probe, Read, Write}`. In `src/bound_sql/`, `query_binder.rs` and `select_binder.rs` build query frames, `scope_cols.rs` resolves the nearest visible relation, and `expr_binder.rs` checks expression types. Explicit CTE output lists, inferred column names, alias shadowing, correlated references and dialect-specific quoted identifiers all pass through this path. The binder rejects a third occurrence of a physical table in a SELECT frame and rejects CTE names that collide with disclosed physical tables under dialect identifier rules. Catalog collision checks use the disclosed schemas when supplied. For `SELECT *` with USING, PostgreSQL and MySQL put merged keys first in list order, while SQLite preserves left-hand positions. A qualified wildcard preserves its own relation's column order.

The SQL parse-and-bind path in `src/bound_sql/expr_binder.rs` enforces expression and statement budgets even when binding a parsed AST without a catalog. It counts arithmetic and concatenation operators across parentheses and unary operators (at most four binary operators per connected tree) and bounds scalar parenthesis nesting to two levels. Comparison operands, projection and list items, function arguments, CASE branches and subqueries have separate arithmetic budgets. The binder permits at most four WHEN branches per CASE expression and rejects nested CASE expressions. For a Read, it counts set operators across the entire statement, including CTEs and scalar subqueries, and permits at most one. For a Write, it permits at most one CTE across the statement.

`dml_binder.rs` checks target ownership and generated-column policy before consent. The INSERT emitter and binder share `ColumnSchema::requires_explicit_insert_key`. `src/table_name.rs` owns dialect identifier semantics, including SQLite ASCII case folding. `src/backend/discovery/` discovers physical base tables, views, keys, generated columns and triggers. SQLite view discovery shares the binder's projection/type logic. `src/relational_ast/` supplies the typed schema/predicate representation. `src/schema_normalizer.rs` renders canonical DDL.

`src/backend/connection/` opens the typed target, isolates SQLite copies and checks external epochs. `backend/execution/` streams reads under byte, row and time limits and commits writes in native transactions. SQLite observes net row changes, including triggered changes. PostgreSQL drains deferred constraints and compares transaction counters. MySQL reports direct target effects. `aggregate_inputs.rs` observes actual SQLite unary aggregate inputs, including FILTER. `aggregate_inputs/server/` instruments supported PostgreSQL/MySQL single scalar aggregate shapes and evaluates each observed operand once. SQLSTATE 01003 requires witnessed NULL elimination in the same execution. Unsupported shapes retain `NullElimination::Unobserved`.

`src/engine/authorizer.rs` records physical SQLite reads. `engine/row_provenance/` maps visible tuples to source keys and tests missing-key explanations on an isolated copy with rollback. `engine/order.rs` computes tie ranks on the original paged, ordered result. Preserve DISTINCT and report an unrecoverable sort key when the projection cannot identify its rank. `engine/row_provenance/origins.rs::projected_origins` resolves PostgreSQL result-column origins from the prepared statement's relation OID and attribute number in the active schema. Computed columns have no physical origin. `backend::query_postgres_readonly_in_transaction` reads a counterfactual inside a rollback-only savepoint with the live reader's budgets and aggregate NULL observations. The nursery regression `postgres_transfer_templates_preserve_every_seeded_row_and_native_constraints` checks quoted Chinook column origins, expression aliases, uncommitted data, and recovery after a failed read. The nursery owns scenario generation, accepted alternatives and action grading. See [portia-nursery](../../worlds/portia-nursery/AGENTS.md).

## Live session and observations

- Discovery begins with `SHOW TABLES;`, rendering `-- <table> (<count> rows)` and `-- <view> (view)` without inline key or column previews so visible catalog relations match legal `.lark` scope. Pages surface at most 40 sorted identifiers within the wire budget. A partial page can use LIKE, LIMIT and OFFSET up to 100000. DESCRIBE admits up to four distinct surfaced, unprobed relations. Its disclosure updates the visible metadata snapshot. `TableRowCount` carries exact, lower-bound, estimated and unknown counts, rendered `N`, `>=N`, `~N` and `?`. A saturated SQLite sample gives a lower bound. PostgreSQL and MySQL catalog statistics give estimates.
- `src/grammar_trie/cartridge/automaton.rs` owns `EpistemicPhaseState` and `ResultForm::check`. Explicit JSON and cursor-backed `RETURN rows` or `RETURN empty` use the same phase guards in routing, masking and execution. Cursor references additionally require a qualifying previously observed result. A read aborted before its first row preserves the last non-aborted cursor. A failed SQLite external-version probe makes the cursor ineligible for reuse.
- `session/sql_session/` keeps task-local evidence separate from session discovery and the durable write ledger. Version changes expire read and rejection witnesses. `TaskCommitState` distinguishes no commit, awaiting verification and verified. `SessionWritePolicy` supports ReadOnly, ConfirmWrites and YoloWrites. Explicit approval and automatic approval produce the same tool wire for the same committed write. A veto or revision leaves the database unchanged. `session/ask_protocol/` handles clarification and operator replies.
- `session/observation/` renders and parses `DriverObservation` and `WriteCommitReceipt`. `DriverObservation::session_access` carries an optional `SessionAccessMode`. The rendered read-only trailer can attest access to the model. An omitted or truncated trailer supplies no such evidence to the rollout importer. The parser distinguishes factual access, bounded session transaction evidence, SQLSTATE diagnostics and table cells. `cartridge/evidence.rs` derives teacher warrants from facts visible at the decision cursor. `session/plan_synth/` produces step-grounded plans from the parsed action and those facts.

## SQL steering recipes

Schema-independent steering recipes live in the sibling [portia-sql-recipes](../portia-sql-recipes/AGENTS.md) crate. This crate stays solver-free and owns masks, binding, execution and session state only.

## Verification

Run these selectors in `nix-shell` from the workspace root. Use the project lockfile and an offline CPU environment.

~~~bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cargo test --locked --offline -p portia-sql --test proptest_lark_binder_sqlite_seam --test v2_lark_bpe_straddle_suite
cargo test --locked --offline -p portia-sql --lib wide_
cargo test --locked --offline -p portia-sql --test multi_dialect_write_closure_and_ledger_suite
~~~

For native checkpoint evidence, populate the Base tokenizer cache for `Qwen/Qwen3.5-0.8B-Base` first. The first command below requires the actual tokenizer. The result-span property in the second command can otherwise fall back to a synthetic tokenizer. Keep both checks together when reporting native result-span latency.

~~~bash
PORTIA_REQUIRE_QWEN_TOKENIZER=1 cargo test --locked --offline --release -p portia-sql --lib wide_schema_projection_aliases_continue_under_qwen_masks
cargo test --locked --offline --release -p portia-sql --lib result_json_accepts_qwen_partitions
PORTIA_SQL_PLAN_TEST_TOKENIZER="$snapshot/tokenizer.json" cargo test --locked --offline -p portia-lab --test bank_grammar_integration fully_disclosed_six_relation_billing_accepts_the_overflow_commission -- --exact --ignored
PORTIA_SQL_PLAN_TEST_TOKENIZER="$snapshot/tokenizer.json" cargo test --locked --offline -p portia-lab --test bank_grammar_integration sakila_post_from_masks_an_unjoined_qualifier_on_the_full_disclosure -- --exact
~~~

Set `snapshot` to the installed checkpoint directory for the two direct-path commands. The Sakila fixture checks a legal `film JOIN film_actor` and the forbidden `staff.` qualifier after both ON and WHERE on all 15 disclosed tables. The lab bank verifier normally uses synthetic BPE. Its ignored `checkpoint_masks_replay_cohort_chinook_and_sakila_references`, `checkpoint_masks_replay_heldout_operational_roots` and `checkpoint_masks_replay_public_transfer_blueprints` fixtures replay the reference SQL at its recorded disclosure and tier. Keep Base and Post tokenizer results identifiable. Wide post-FROM tests add the first discriminating token, the valid JOIN, qualifier visibility at bit 63 and the 65-relation fallback. For size, compare the emitted strict and actually mounted analytical sources on the same complete 9-, 15- and 20-relation shapes.

Measure Rust schema-to-Lark specialization, cold worker `LLMatcher` construction, warm acquisition of a fresh equal source string and per-token mask work separately. The lab's `tests/fixtures/public_worker/grammar_timing.py` measures the worker path. The deployed matcher budgets are 6,000 Earley items per row, 250,000 per token step and 500,000 lexer-fuel units per step. The grammar builder's 500,000-symbol limit and the pinned native optimizer's 65,524-entry ceiling count different objects. Report both counts when diagnosing capacity. The wide-schema source growth target is under 150 kB per shape and tier relative to its baseline. Cold construction and warm acquisition have separate targets of 350 ms and under 5 ms. Record observed timings, tokenizer, source digest and build profile for each shape.

## Qualifier budget

`MAX_SCOPED_QUALIFIER_RELATIONS` is four. Native Lark parameters reserve one
bit per relation for qualified column refs and one per relation for self-FK
aliases, which leaves 56 USING-key bits in a u64. A catalog wider than four
relations stops speculating frame membership: qualified refs are emitted
through `QUALIFIER_DOT`/`QUALIFIED_STAR` with an unbound table qualifier, so the
grammar accepts whatever the SQL binder accepts. Never mask a query the binder
accepts, because the binder runs before SQLite and rejects the bad refs anyway.
`physical_using_keys_keep_native_guards_distinct_at_capacity` pins the 56-bit
key ceiling; the six-relation scoped tests pin the deferral behaviour.

Wide inner SELECTs mask inherited counters at their FROM boundary and count local JOIN occurrences in bits `n..2*n`, so `outer_shadow_entries` is skipped for up to 26 relations.
