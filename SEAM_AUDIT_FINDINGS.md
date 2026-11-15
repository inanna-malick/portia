# Wave 12 Cross-Seam Property-Test Audit Findings (`wave12-seam-proptest`)

Cross-seam adversarial `proptest` verification across `portia-core`, `portia-runtime`, and `portia-sql` (`Seam A`, `Seam B`, and `Seam C`), keeping every modified and newly added `.rs` file `<= 350` LOC with `0` new `_ =>` wildcards.

---

## Seam A — `portia-core::relay` $\leftrightarrow$ `portia-runtime::{wire_chunks, spans, replay}`

**Adversarial Suite:** [`crates/portia-runtime/tests/proptest_relay_wire_replay_seam.rs`](crates/portia-runtime/tests/proptest_relay_wire_replay_seam.rs) (`345` LOC, `256` proptest cases across arbitrary UTF-8 chunk-split points, `271 -> 198` `\n\n` boundary healing, SQL quotes/comments/dollar-quotes, JSON even/odd backslash runs, and `WorkerRequest::Prefill` JSON-RPC round-trips).

### Bugs Caught & Cleared
1. **A1a — `<schema>...</schema>\n` User Prompt Partition Stripped Trailing Newline & Split Inside SQL Quotes (`wire_chunks.rs`):**
   - `partition_user_prompt_prefill_spans` previously split on the first literal `</schema>` (which could sit inside a quoted SQL `DEFAULT '</schema>'` literal) and left `\n<|im_end|>\n` as the trailing `Prefill:User` slice, where `LotlNormalizedWireChunk::normalize("\n<|im_end|>\n", None)` stripped the leading `\n` during JSON-RPC `WorkerRequest::Prefill` deserialization.
   - **Fix:** Added `find_schema_close_outside_sql_quotes` and absorbed a trailing `\n` before `<|im_end|>\n` into the `Prefill:Schema` slice so `partition_user_prompt_prefill_spans` round-trips byte-for-byte identically to `format_lotl_user_prompt_envelope`.
2. **A1b — `normalize_lotl_wire_chunk` Rewrote Literal `<tool_response>` Inside Assistant SQL/Prose (`scanners.rs`, `spans.rs`):**
   - `EpisodeWireSpan::to_lotl_chunk` previously routed `AssistantRelaySpan` and `AssistantCollapsedSpan` through `LotlNormalizedWireChunk::normalize`, and `normalize_lotl_wire_chunk` lacked a fast-path guard for structured assistant/schema spans, mutating SQL strings or prose mentioning `<tool_response>\n{...}\n</tool_response>`.
   - **Fix:** Preserved `AssistantRelaySpan` / `AssistantCollapsedSpan` verbatim in `EpisodeWireSpan::to_lotl_chunk` and added `is_verbatim_structured_span` in `portia_core::relay::scanners`.
3. **A1c — Non-JSON `{` Prose in `Mode::Ask` / `Mode::Result` / `Mode::Abstain` Misclassified as Unclosed JSON (`scanners.rs`):**
   - `find_close_tag_outside_literals` treated any payload starting with `{` (such as `{Context}: 24" rack — proceed?` containing a single `"` inch mark) as a JSON object with an unclosed string literal, masking `</to_user>` indefinitely.
   - **Fix:** Added `looks_like_json_object_open` (`{` followed by whitespace + `"` or `}` or EOF) so non-JSON `{...` prose closes cleanly at `</to_user>` (and fails closed at `TypedTurnAction::parse_for_mode` on `Result`/`Abstain` when invalid), while genuine JSON payloads keep string-escaped `\"</to_user>\"` masked.
4. **A1d — Replay Span Whitespace Drift vs. Live `RelayMachine` (`replay.rs`):**
   - `emit_replay_spans_for_turn` and `fast_forward_turn_in_env` called `.trim()` on `plan` and `payload`, stripping significant leading/trailing spaces preserved by live `RelayMachine` chunks and breaking byte-exact parity with `partition_calibration_prefix_wire`.
   - **Fix:** Trimmed only terminal line breaks (`trim_end_matches(['\r', '\n'])` on `plan`, `strip_suffix('\n')` on `payload`).

---

## Seam B — `portable_sql_dml.lark` $\leftrightarrow$ `BoundSqlStatement` $\leftrightarrow$ Live `SQLite` & VDBE Authorizer

**Adversarial Suite:** [`crates/portia-sql/tests/proptest_lark_binder_sqlite_seam.rs`](crates/portia-sql/tests/proptest_lark_binder_sqlite_seam.rs) (`330` LOC, `256` positive straddled-BPE cases + `256` negative mutant cases across `GuardedMixed`, `PlainAllNumeric`, and `ReservedAndSpecialIdent` schemas).

### Bugs Caught & Cleared
1. **B1a — `INSERT` Column/Source Arity, Compound `UNION`/`INTERSECT`/`EXCEPT` Arity, Multi-Row `VALUES` Arity, & SQLite Qualified `SET tbl.col` (`dml_binder.rs`, `query_binder.rs`, `select_binder.rs`, `scope_cols.rs`):**
   - `BoundSqlStatement` previously accepted `INSERT INTO t (a, b) VALUES (1)`, `INSERT INTO t VALUES (1)` (fewer values than table columns), `SELECT a, b FROM t1 UNION SELECT a FROM t2`, ragged `VALUES (1, 2), (3)`, and SQLite-invalid `UPDATE accounts SET accounts.score = 1.0`, as well as `WITH c AS (SELECT * FROM t1) SELECT c.nonexistent FROM c` (wildcard `SELECT *` / `t.*` previously erased output column tracking to `None`) and compound-query `ORDER BY out_of_scope_col`.
   - **Fix:** Propagated `InferredProj = (Option<BTreeSet<String>>, Option<usize>)` through `SelectBoundScope` (including `Physical` wildcard expansion via `append_known_cols_and_arity`), enforced `INSERT` / `SetOperation` / `VALUES` arity and compound `ORDER BY` column scope, and rejected table-qualified `SET` targets on SQLite (and mismatched qualifiers on Postgres/MySQL).
2. **B1b — MySQL Mixed-Case Cross-Table Numeric Partition Collision (`lark_numeric.rs`):**
   - `classify_typed_column_partition` previously keyed MySQL columns case-sensitively while SQL column names are case-insensitive in MySQL, failing to detect cross-table numeric/text collisions (`t_num.Val INT` vs `t_txt.val TEXT`) and blocking valid `UPDATE t_txt SET val = 'hello'`.
   - **Fix:** Folded column-partition collision keys with `to_ascii_lowercase()` across all 3 dialects so mixed-case cross-table type conflicts safely fall back to untyped `column_name`.
3. **B1c — `ORDER BY <column_alias>` Garden-Path Mask Rejection in `portable_sql_dml.lark`:**
   - `result_column` permitted `proj_expr AS column_alias` (`column_alias : IDENTIFIER`), and both `BoundSqlStatement` and SQLite/Postgres/MySQL accept `ORDER BY <column_alias> DESC`, but `ordering_term : expr ( K_ASC | K_DESC )?` only allowed schema `col_ref`s — causing `llguidance` to parse `ORDER BY bumped` as `qual_name` expecting `.` and mask-reject `DESC` / `;`.
   - **Fix:** Widened `ordering_term` to `( expr | column_alias ) ( K_ASC | K_DESC )?` in [`grammars/portable_sql_dml.lark`](grammars/portable_sql_dml.lark).
4. **B1d — `INSERT INTO ... SELECT` Literal-Mixed Projections Rejected by `Mode::Read` Non-Literal Guard (`portable_sql_dml.lark`):**
   - `insert_stmt` previously delegated `INSERT INTO ... SELECT ...` to `select_stmt`, whose `result_column` bans bare literal projections (`SELECT 1010, acct_id, 10, '' FROM accounts ...` rejected at the first comma after `1010`).
   - **Fix:** Added `insert_select_stmt` (`insert_result_col : "*" | qual_name "." "*" | expr ( K_AS? column_alias )?` with required `K_FROM`) for `insert_stmt`, preserving the strict bare-literal ban on `Mode::Read` while allowing literal constants mixed with columns in `INSERT ... SELECT ... FROM ...`.

---

## Seam C — `portia_runtime::EpisodeMachine` $\leftrightarrow$ `portia_sql::LiveSqlSessionDriver`

**Adversarial Suites:** [`crates/portia-sql/tests/proptest_episode_sql_seam.rs`](crates/portia-sql/tests/proptest_episode_sql_seam.rs) (`345` LOC, `200` stateful coroutine-vs-batch commutation cases) & [`crates/portia-sql/src/session/tests/stateful_proptest.rs`](crates/portia-sql/src/session/tests/stateful_proptest.rs) (`256` cases $\times$ `32` ops).

### Bugs Caught & Cleared
1. **C1a — Exploratory `ObservedRowLock` Recovery Clobbered Prior `PendingAsk` (`types.rs`, `read_exec.rs`, `write_exec.rs`, `ask_exec.rs`):**
   - Reading an `ASK`-gated row (`PendingAsk`), then touching an all-`DENY` row (`ObservedRowLock`), and subsequently reading an `ALLOW` row previously reset `steward_auth` to `NotRequired` instead of restoring `PendingAsk`, prematurely reopening `Mode::Write` in `legal_modes()`.
   - **Fix:** Added `auth_before_row_lock: StewardAuthState` on `TaskEpistemicState` and `StewardWindow` with monotonic transition helpers (`latch_ask_requirement`, `latch_observed_row_lock`, `clear_observed_row_lock`, `record_operator_veto`).
2. **C1b — Exploratory `ObservedRowLock` After Unexecuted `ALLOW` Grant Unsealed `Mode::Result` (`epistemic_cartridge.rs`, `probe_exec.rs`, `types.rs`):**
   - When an operator granted `ALLOW` (`Granted`, `task_write_executed = false`) and the model subsequently hit a transient `ObservedRowLock` before executing `Mode::Write`, `steward_auth` became `Denied`, hiding the unexecuted grant from `result_legal()` and allowing premature `Mode::Result` without committing the authorized write.
   - **Fix:** Added `has_recorded_grant()` checking both live `Granted` and `ObservedRowLock`-masked `auth_before_row_lock.is_granted()` in `StewardWindow::has_recorded_grant`, `EpistemicSqlGrammarCartridge::result_legal`, and `LiveSqlSessionDriver` probe/result guards, while splitting [`epistemic_span_grammar.rs`](crates/portia-sql/src/grammar_trie/epistemic_span_grammar.rs) (`167` LOC) from [`epistemic_cartridge.rs`](crates/portia-sql/src/grammar_trie/epistemic_cartridge.rs) (`272` LOC) to keep every module well under `350` LOC.
