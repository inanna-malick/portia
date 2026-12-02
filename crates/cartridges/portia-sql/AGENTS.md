# portia-sql

This crate owns dialect-aware SQL masks, binding and execution on SQLite, PostgreSQL and MySQL. A live session specializes its grammar from the facts already disclosed to the model. The optional compiler bridge lowers schema-independent steering recipes for the checkpoint and wire framing selected by the operator.

## Where to investigate

| Observed symptom | Start here | Regression |
| --- | --- | --- |
| A legal token disappears or an out-of-scope qualifier survives after a JOIN | `src/grammar_trie/cartridge/span_grammar.rs` selects the live tier. `src/grammar_trie/lark/dml_builder.rs` dispatches by disclosed relation count. `select_scoping/` implements the source and expression rules. | `wide_post_from_`, `wide_using_paths_` and `tests/v2_lark_bpe_straddle_suite.rs` |
| The mask accepts a query but its reference, type or mutation target is wrong | `src/bound_sql/` resolves the parsed AST against the dialect and visible schemas. `src/backend/discovery/` supplies the catalog types. | `tests/proptest_lark_binder_sqlite_seam.rs` and `tests/multi_dialect_seams_proptest.rs` |
| A mode, permission, cursor or transaction fact changes unexpectedly | `src/session/sql_session/epoch_state.rs` constructs the live cartridge. Inspect the matching action in `sql_session/`, `src/session/observation/` and `src/backend/execution/`. | `src/session/tests/driver/`, `src/session/tests/stateful_proptest/` and `tests/multi_dialect_write_closure_and_ledger_suite.rs` |
| A fitted receiver is absent, armed on the wrong bank or lacks a guard measurement | `src/recipes/elaborate/` authors the circuit and duties. `src/recipes/adapter.rs` and `export.rs` bind allocations and capture evidence. The lab supplies the signed worlds and the compiler verifies the fitted release. | `bounded_placement_follows_scoped_twin_readers_and_bank_specific_motors` and the public staged payload fixture below |

## SQL masks and query scope

The mounted entry point is `EpistemicSqlGrammarCartridge`. `LiveSqlSessionDriver::with_epistemic_cartridge` derives both the legal modes and the payload grammar from the same discovery, consent, read-history and write state. `specialize_portable_lark_for_schemas_with_tier` also supports isolated catalog-only checks. `src/session/sql_session/grammar_cache.rs` keys recent live specializations by dialect, disclosed schemas and epistemic state.

`src/grammar_trie/lark/select_scoping/` separates the candidates offered in a SELECT projection from the sources in scope after FROM. The dispatch counts distinct disclosed relations, including tables that the query never joins.

| Disclosed relations | Projection and source ownership |
| --- | --- |
| 1–4 | `single_table.rs` and `multi_join/physical.rs` bind physical projection owners to the eventual sources. `multi_join/projection/{first,residual}.rs` share the bounded lists and their continuations. |
| 5–6 | The Route B projection in `multi_join/projection/catalog.rs` shares typed catalog expressions. Direct qualified physical fields and qualified wildcards constrain the eventual FROM/JOIN. A compound projection can admit a disclosed operand whose owner is absent from that query. The dialect binder checks that owner before execution. Concrete physical source frames govern the JOIN prefix and following clauses. |
| 7–64 | Pre-FROM projections still draw from the disclosed catalog. `multi_join/wide.rs` and `analytical/joins.rs` carry the physical names visible after FROM in a native `u64` rule argument. Each JOIN adds its relation before checking ON. WHERE, GROUP BY, HAVING and ORDER BY receive the completed source set. The 64th relation occupies bit 63. |
| 65 and above | The grammar uses the catalog-based fallback for wide physical qualifiers. The binder checks the actual FROM/JOIN frame. The table count is never wrapped into a lower bit. |

For example, after `FROM Invoice INNER JOIN InvoiceLine ON`, a wide-schema physical predicate permits `Invoice.` and `InvoiceLine.`. Even if discovery includes `Track`, the first discriminating BPE for `Track.` is masked. A JOIN that introduces `Track` makes its qualifier available. Check the token bitmap at that cursor as well as acceptance of the complete SQL.

`select_scoping/using_pairs.rs` shares expressions for eligible coalesced keys. A third relation joined with ON can make its own same-named column ambiguous again. `nested/wide.rs` carries the outer frame into correlated subqueries and accounts for inner bindings and the remaining scalar-call depth. `analytical/named.rs` handles CTEs, derived tables and aliases. Physical names remain tied to the source frame, including relations whose columns are unknown. Free analytical aliases need AST resolution. A query can spell `absent.id` using a disclosed `id` and still fail binding because the alias has no declaration.

The static expression template lives in [grammars/portable_sql_expr_core.lark](../../../grammars/portable_sql_expr_core.lark). Its build check roots every declaration, passing `0` to a parameterized `name::_` rule. Keep one declaration per line. `src/grammar_trie/lark/scoped_rules/` shares repeated expression and layout productions. `PORTABLE_SQL_RESERVED_KEYWORDS` governs both identifier emission and binder validation. Date, JSON and aggregate signatures follow the dialect across model scales. Preserve separate numeric, text, Boolean and temporal operands, the scalar-call budget on nested paths, and the requirement for ORDER BY inside ranking windows.

## Binding, provenance and execution

`inspect_sql_for_dialect` classifies the statement, including a WITH prefix on a write. `bind_sql_for_dialect` resolves it against the session's disclosed schemas and returns `BoundSqlStatement::{Probe, Read, Write}`. In `src/bound_sql/`, `query_binder.rs` and `select_binder.rs` build query frames, `scope_cols.rs` resolves the nearest visible relation, and `expr_binder.rs` checks expression types. Explicit CTE output lists, inferred column names, alias shadowing, correlated references and dialect-specific quoted identifiers all pass through this path. For `SELECT *` with USING, PostgreSQL and MySQL put merged keys first in list order, while SQLite preserves left-hand positions. A qualified wildcard preserves its own relation's column order.

`dml_binder.rs` checks target ownership and generated-column policy before consent. The INSERT emitter and binder share `ColumnSchema::requires_explicit_insert_key`. `src/table_name.rs` owns dialect identifier semantics, including SQLite ASCII case folding. `src/backend/discovery/` discovers physical base tables, views, keys, generated columns and triggers. SQLite view discovery shares the binder's projection/type logic. `src/relational_ast/` supplies the typed schema/predicate representation. `src/schema_normalizer.rs` renders canonical DDL.

`src/backend/connection/` opens the typed target, isolates SQLite copies and checks external epochs. `backend/execution/` streams reads under byte, row and time limits and commits writes in native transactions. SQLite observes net row changes, including triggered changes. PostgreSQL drains deferred constraints and compares transaction counters. MySQL reports direct target effects. `aggregate_inputs.rs` observes actual SQLite unary aggregate inputs, including FILTER. `aggregate_inputs/server/` instruments supported PostgreSQL/MySQL single scalar aggregate shapes and evaluates each observed operand once. SQLSTATE 01003 requires witnessed NULL elimination in the same execution. Unsupported shapes retain `NullElimination::Unobserved`.

`src/engine/authorizer.rs` records physical SQLite reads. `engine/row_provenance/` maps visible tuples to source keys and tests missing-key explanations on an isolated copy with rollback. `engine/order.rs` computes tie ranks on the original paged, ordered result. Preserve DISTINCT and report an unrecoverable sort key when the projection cannot identify its rank. The nursery owns scenario generation, accepted alternatives and action grading. See [portia-nursery](../../worlds/portia-nursery/AGENTS.md).

## Live session and observations

- Discovery begins with `SHOW TABLES;`. Pages surface at most 40 sorted identifiers within the wire budget. A partial page can use LIKE, LIMIT and OFFSET up to 100000. DESCRIBE admits up to four distinct surfaced, unprobed relations. Its disclosure updates the visible metadata snapshot. `TableRowCount` carries exact, lower-bound, estimated and unknown counts, rendered `N`, `>=N`, `~N` and `?`. A saturated SQLite sample gives a lower bound. PostgreSQL and MySQL catalog statistics give estimates.
- `src/grammar_trie/cartridge/automaton.rs` owns `EpistemicPhaseState` and `ResultForm::check`. Explicit JSON and cursor-backed `RETURN rows` or `RETURN empty` use the same phase guards in routing, masking and execution. Cursor references additionally require a qualifying previously observed result. A read aborted before its first row preserves the last non-aborted cursor. A failed SQLite external-version probe makes the cursor ineligible for reuse.
- `session/sql_session/` keeps task-local evidence separate from session discovery and the durable write ledger. Version changes expire read and rejection witnesses. `TaskCommitState` distinguishes no commit, awaiting verification and verified. `SessionWritePolicy` supports ReadOnly, ConfirmWrites and YoloWrites. Explicit approval and automatic approval produce the same tool wire for the same committed write. A veto or revision leaves the database unchanged. `session/ask_protocol/` handles clarification and operator replies.
- `session/observation/` renders and parses `DriverObservation` and `WriteCommitReceipt`. `DriverObservation::session_access` carries an optional `SessionAccessMode`. The rendered read-only trailer can attest access to the model. An omitted or truncated trailer supplies no such evidence to the rollout importer. The parser distinguishes factual access, bounded session transaction evidence, SQLSTATE diagnostics and table cells. `cartridge/evidence.rs` derives teacher warrants from facts visible at the decision cursor. `session/plan_synth/` produces step-grounded plans from the parsed action and those facts.

## SQL steering recipes

The default `compiler-bridge` feature exposes `src/recipes/` and `src/v2_pointer_bridge/`. Solver-free runtime callers disable default features. `SqlRecipe` combines the shared epistemic circuit with `ModelScaleTier` and `ScaleTierOverlay`. Base `PreThinkWithPlan` has a ModePlan bank. Post `PostThinkDirect` goes from thinking to routing. `recipes/starter_tokens.rs` derives starter token IDs from the effective checkpoint tokenizer. `recipes/elaborate/stance.rs` authors the sensor, bank-specific motors and Post thinking brake. `measure.rs` maps scoped physical leaves to their native calibration duties. `fit.rs` declares the required kernel inputs, including paired sources for transported controls.

`LoweredSqlCircuitPlan` in `recipes/adapter.rs` wraps `LoweredCircuitPlan<SqlPlanDomain>`. `recipes/export.rs` validates topology, tokenizer and capture bindings and publishes the shared `portia-circuit-plan-v2` envelope. `portia-cli compile --emit-circuit-plan` exposes the authored plan. Normal `portia-cli compile` uses the capture and selected allocation to fit and publish the cartridge. The lab owns DAgger rollout acquisition. Rust owns the scoped recipe, legality witnesses and publication checks. The numerical worker consumes the declared tensors.

`payload_diodes.rollout_corrections` declares bounded Read/Write payload receivers, validated Ask/Result/Abstain closers, and Base Plan closers for those three terminal modes. A plan recorded without that declaration keeps its original allocation. A Read or Write correction uses the first warranted interior divergence where both BPEs were legal on that exact prefix. The numerical fit uses Fit worlds. A separate Guard world supplies the preferred-versus-sampled logit margin with the deployed bank, along with off-cursor controls. The release receipt binds source acquisition, original cursor, predecessor and deployed cursor separately. An observation of an unallocated straddled closer remains a capture observation.

`payload::two_live_stock_read_forks_fit_and_reload_the_warranted_payload_receiver` in the portia-cli `postthink_staged` integration suite exercises a bounded Read receiver. Two procedural stock calibration worlds supply one Fit and one Guard cursor. The fixture calls the public capture and compile paths and reloads the installed bank to compare its native margin with the receipt. For the source-report, checkpoint and tokenizer requirements, see [portia-lab](../../worlds/portia-lab/AGENTS.md).

## Verification

Run these selectors in `nix-shell` from the workspace root. Use the project lockfile and an offline CPU environment.

~~~bash
export CUDA_VISIBLE_DEVICES="" CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cargo test --locked --offline -p portia-sql --test proptest_lark_binder_sqlite_seam --test v2_lark_bpe_straddle_suite
cargo test --locked --offline -p portia-sql --lib wide_
cargo test --locked --offline -p portia-sql --test multi_dialect_write_closure_and_ledger_suite
~~~

For native checkpoint evidence, populate the Base tokenizer cache for `Qwen/Qwen3.5-0.8B-Base` first. The first command below requires the actual tokenizer. The result-span property in the second command can otherwise fall back to a synthetic tokenizer. Keep both checks together when reporting native result-span latency.

~~~bash
PORTIA_REQUIRE_QWEN_TOKENIZER=1 cargo test --locked --offline --release -p portia-sql --lib wide_schema_projection_aliases_continue_under_qwen_masks
cargo test --locked --offline --release -p portia-sql --lib result_json_accepts_qwen_partitions
PORTIA_SQL_PLAN_TEST_TOKENIZER="$snapshot/tokenizer.json" cargo test --locked --offline -p portia-lab --lib fully_disclosed_six_relation_billing_accepts_the_overflow_commission -- --ignored
PORTIA_SQL_PLAN_TEST_TOKENIZER="$snapshot/tokenizer.json" cargo test --locked --offline -p portia-lab --lib sakila_post_from_masks_an_unjoined_qualifier_on_the_full_disclosure
~~~

Set `snapshot` to the installed checkpoint directory for the two direct-path commands. The Sakila fixture checks a legal `film JOIN film_actor` and the forbidden `staff.` qualifier after both ON and WHERE on all 15 disclosed tables. The lab bank verifier normally uses synthetic BPE. Its ignored `checkpoint_masks_replay_cohort_chinook_and_sakila_references`, `checkpoint_masks_replay_heldout_operational_roots` and `checkpoint_masks_replay_public_transfer_blueprints` fixtures replay the reference SQL at its recorded disclosure and tier. Keep Base and Post tokenizer results identifiable. Wide post-FROM tests add the first discriminating token, the valid JOIN, qualifier visibility at bit 63 and the 65-relation fallback. For size, compare the emitted strict and actually mounted analytical sources on the same complete 9-, 15- and 20-relation shapes.

Measure Rust schema-to-Lark specialization, cold worker `LLMatcher` construction, warm acquisition of a fresh equal source string and per-token mask work separately. The lab's `tests/fixtures/public_worker/grammar_timing.py` measures the worker path. The deployed matcher budgets are 6,000 Earley items per row, 250,000 per token step and 500,000 lexer-fuel units per step. The grammar builder's 500,000-symbol limit and the pinned native optimizer's 65,524-entry ceiling count different objects. Report both counts when diagnosing capacity. The wide-schema source growth target is under 150 kB per shape and tier relative to its baseline. Cold construction and warm acquisition have separate targets of 350 ms and under 5 ms. Record observed timings, tokenizer, source digest and build profile for each shape.
