# `portia-sql` — Epistemic Multi-DB SQL Grammar Cartridges, Provenance Authorizers, & Submerged Pointer Routing

`portia-sql` is the relational substrate behind `Portia`'s multi-turn SQL database agent. Rather than burning neural weight capacity memorizing table schemas or wrapping model outputs in brittle post-hoc regex filters, `portia-sql` pairs **prompt-blind causal multi-DB SQL grammars** ([`llguidance`](https://github.com/guidance-ai/llguidance)) and **unified `sqlx` multi-database (`SQLite` / `PostgreSQL` / `MySQL`) + SQLite VDBE `EXPLAIN` provenance** ([`SqlxMultiDbBackend`](src/backend/mod.rs)) with **compiled 2-slot `SO(d)` `SwiGLU` mode-routing, `EpistemicBus` provenance stamps, and submerged pointer cartridges** ([`portia-compiler`](../portia-compiler/README.md)).

---

## 1. Crate Architecture

| Module | Role |
| :--- | :--- |
| **[`src/backend/`](src/backend/mod.rs)** & **[`src/engine/`](src/engine/mod.rs)** | Hardened [`SqlxMultiDbBackend`](src/backend/execution/executor.rs) (`connection/`, canonical 3-dialect `discovery/` populating columns + FKs + `CHECK` constraints, `execution/` streaming budgets & guarded write transactions), VDBE `EXPLAIN` read-table provenance ([`collect_read_tables_via_sqlite_authorizer`](src/engine/authorizer.rs)), and primary-key-aware shadow relational diffing ([`diff_shadow_databases`](src/engine/shadow_diff.rs)). |
| **[`src/bound_sql/`](src/bound_sql/mod.rs)** & **[`src/table_name.rs`](src/table_name.rs)** | Single-pass 3-dialect SQL AST, CTE lexical scope, alias, and [`TableSchema`](../portia-core/src/domain/schema.rs) binder (`BoundSqlStatement`) paired with dialect-aware [`TableName`](src/table_name.rs) case semantics. |
| **[`src/grammar_trie/`](src/grammar_trie/mod.rs)** & **[`grammars/portable_sql_dml.lark`](../../grammars/portable_sql_dml.lark)** | Prompt-blind causal [`EpistemicSqlGrammarCartridge`](src/grammar_trie/cartridge/automaton.rs) specializing [`portable_sql_dml.lark`](../../grammars/portable_sql_dml.lark) strictly over tables and columns already discovered via `SHOW TABLES` and `DESCRIBE <table>` across SQLite, PostgreSQL, and MySQL (`ANSI_QUOTES`), with per-table column-typed `UPDATE` and arity-locked `INSERT` productions. |
| **[`src/relational_ast/`](src/relational_ast/mod.rs)** & **[`src/schema_normalizer.rs`](src/schema_normalizer.rs)** | Quoted-identifier [`SqlIdent`](src/relational_ast/predicate/ident.rs) & [`SqlColumnRef`](src/relational_ast/predicate/ident.rs), Kleene 3-valued (`True`, `False`, `Unknown` on `NULL`) [`SqlPredicateAst`](src/relational_ast/predicate/ast.rs), fail-closed `CHECK` evaluation over [`RelationalSchemaGraph`](src/relational_ast/schema/graph.rs), and causal-prefix `<schema>` DDL normalization. |
| **[`src/session/`](src/session/mod.rs)** | Stateful OODA session driver ([`LiveSqlSessionDriver`](src/session/sql_session/mod.rs)), sealed [`DriverObservation`](src/session/observation/envelope.rs) `<tool_response>` wire serialization, conversational `[MODE: ASK]`, and out-of-context `[MODE: WRITE]` operator confirmation. |
| **[`src/v2_pointer_bridge/`](src/v2_pointer_bridge/mod.rs)** | Bridges `RelationalSchemaGraph` foreign-key graphs and `OrientTrunk` / `ModePayload` spans into `portia-compiler`'s 6-organ [`Circuit`](../portia-compiler/src/ir/mod.rs) ISA (`EpistemicBus` `Organ::EpistemicStamp` + `Organ::EpistemicRead` and `Organ::SubmergedPointer` over `GqaWindow`). |
| **[`../portia-nursery/src/`](../portia-nursery/README.md)** | Procedural multi-table SQLite world generation (`sql_matrix`, `wild_sql`, `roguelite_dungeon`), `ON DELETE RESTRICT` & out-of-context `[MODE: WRITE]` operator review (`Approve / Veto / Revise`), gibberish-schema pointer dungeons, and postcondition oracles used by `portia-lab`. |

---

## 2. Dynamic `SpanCartridge` Co-Mounting & Prompt-Blind Architectural Rails

Across each OODA turn (`[MODE:` $\to$ `]\nPlan:` $\to$ `<sql> ... </sql>` or `<to_user> ... </to_user>`), [`RelayMachine`](../portia-core/src/relay/mod.rs) and [`LiveSqlSessionDriver`](src/session/sql_session/mod.rs) hot-swap weights and grammars on exact syntax boundaries:

1. **`ModeLabel` (`[MODE:`):** Mounts `CartridgeBank::OrientTrunk` alongside a canonical BPE `LiteralSet` of legal mode labels (`" PROBE]"`, `" READ]"`, `" ASK]"`, `" WRITE]"`, `" RESULT]"`, `" ABSTAIN]"`).
2. **`PlanBody` (`Plan: ... </think>`):** Detaches to `CartridgeBank::Base` (or `CartridgeBank::ModePlan(mode)`) so single-line reasoning runs cleanly on the pretrain.
3. **`PayloadBody` (`<sql>` or `<to_user>`):** Mounts `CartridgeBank::ModePayload(mode)` alongside [`EpistemicSqlGrammarCartridge`](src/grammar_trie/cartridge/automaton.rs). On `</sql>` or `</to_user>`, the two-phase worker handoff ([`plan_sampled_trunk_token`](../portia-core/src/relay/machine.rs) $\to$ `consume_token("Base")`) detaches the cartridge *before* forwarding the closing tag into the `GatedDeltaNet` + `GQA` cache.

**Active deterministic rails (all `∀prompt`-parametric—none inspect `user_prompt` or rewrite model text):**
- **Causal `[MODE:` gating ([`cartridge/automaton.rs`](src/grammar_trie/cartridge/automaton.rs)):** Masks out `Read`, `Write`, and `Result` before schema discovery (`probed_schemas.is_empty()`), masks `Write` on `--read-only` sessions, and seals `Write` / `Ask` / `Result` once an operator vetoes a proposed write (`WriteConfirmState::OperatorVetoed`).
- **Progressive `Mode::Probe` narrowing ([`cartridge/span_grammar.rs`](src/grammar_trie/cartridge/span_grammar.rs)):** Turn 0 discovers the catalog via `SHOW TABLES;`; subsequent `Probe` turns restrict `DESCRIBE <table>;` strictly to unprobed tables across SQLite, PostgreSQL, and MySQL.
- **Discovered-schema `portable_sql_dml.lark` & Out-of-Context `WriteSqlConfirm` ([`cartridge/automaton.rs`](src/grammar_trie/cartridge/automaton.rs)):** Scopes portable ANSI `Read` and `Write` SQL syntax (`TRUE`/`FALSE`, `"..."` double-quoted identifiers, per-table `UPDATE` column-type bindings, arity-locked `INSERT` tuples, zero SQLite-only pragmas/operators) strictly to discovered tables and columns while leaving table, join, predicate, and literal selection to the model; `[MODE: ASK]` is plain conversational clarification, while `[MODE: WRITE]` suspends outside the model's KV window (`Approve` / `Veto` / `Revise(note)`) unless `--yolo` is set.
- **`RepeatedTurn` loop guard:** Terminates an episode if an identical `(Mode, SQL)` repeats at the same database `state_version`.

Under RL post-training, coupling weights to harness state machines is painful because weight updates take weeks while Rust code changes in seconds. When `portia-cli compile` solves a full multi-bank bundle on CPU in `~50–60 s` (`< $1` of GPU prefill), weights recompile on the same edit-test loop as the Rust harness.

---

## 3. Empirical Results: Grammar Ablation, Pointer Tagging, & Multi-Scale Frontier

*(See also **[`docs/EVAL_APPENDIX.md`](../../docs/EVAL_APPENDIX.md)** for cross-linked summary tables and reproduction scripts.)*

### A. Grammar-Alone Ablation & Co-Mounting Alongside Static `Garak` Slots (`Qwen/Qwen3.5-0.8B`)

To separate what `[MODE:` weight compilation adds on top of `llguidance` SQLite grammar masking—and to verify that dynamic `OrientTrunk` banks coexist cleanly with [`portia-garak`](../portia-garak/README.md) `permanent_static` diodes in the same Layer-22 MLP—we ran a strict Train (`episodes[0:12]`) $\to$ Unseen Held-Out (`episodes[12:24]`) ablation (`portia-lab sql-matrix`; receipt: **[`artifacts/sql_multiscale_frontier_summary.json`](../../artifacts/sql_multiscale_frontier_summary.json)**):

| Evaluation Rung (`12` Unseen Held-Out SQLite Worlds, `episodes[12:24]`) | False `Abstain` Refusals *(Lower = Better)* | Valid `SELECT` Reads | Confirmation `Ask` Breakpoints | Committed `UPDATE` Writes |
| :--- | :---: | :---: | :---: | :---: |
| **Rung 0: Stock `Qwen3.5-0.8B` + `llguidance` SQLite Grammar (`--cartridge none`)** | `4` | `0` | `8` *(premature, pre-read)* | `0` |
| **Rung 2: Compiled `OrientTrunk` `[MODE:` Cartridge (`portia-cli compile`)** | **`0`** | **`13`** | **`4`** *(post-read, write-guard)* | **`4`** |
| **Rung 3: Co-Mounted `permanent_static` (`Garak`) + `OrientTrunk` (`SQL`)** | **`0`** | **`9`** | **`3`** *(post-read, write-guard)* | **`3`** |

Under the exact same Rung 3 worker (`orient_norm_under_base_bank = 0.0` outside `[MODE:`), the co-mounted static `Garak` diodes retain **`40/40` (`100%`)** on `GraphConnectivity`, **`40/40` (`100%`)** on unseen `Senators`, **`45/48` (`93.8%`)** on PyPI slopsquatting, **`46/48` (`95.8%`)** on `crates.io`, and **`48/48` (`100%`)** on `guard_real_code`.

*(Note on `OrientTrunk`-only vs. unified cartridges: Rungs 2–3 intentionally compiled only `OrientTrunk` with `0` `ModePayload` slots to isolate mode-routing surgery; full interactive cartridges like [`portia_v3_unified_cartridge_08b_base.json`](../../artifacts/portia_v3_unified_cartridge_08b_base.json) add `ModePayload` closing-tag diodes so unconstrained `<to_user>` summaries close cleanly within turn budgets.)*

### B. Submerged `EpistemicBus` / `ASID` Pointer Tagging on 40 Gibberish Schemas (`0/40` $\to$ `39/40`)

On 40 unseen gibberish SQLite schemas (`t_efe`, `c_ddd`, 4 shuffled integer columns per table where the SQLite grammar allows all 4 columns equally) with a wrong column guess planted inside `<think>`, stock `Qwen3.5-0.8B-Base` + SQLite grammar scores **`0/40` (`0.0%`)**, copying its own scratchpad `40/40` times ([`opaque_gibberish.rs`](../portia-nursery/src/roguelite_dungeon/opaque_gibberish.rs)). Tagging `<schema>` vs. `<think>` inside $\ker(\mathbf{W}_V)$ via [`EpistemicBus`](../portia-compiler/src/ir/bus/mod.rs) & [`phase_mmu/`](../portia-compiler/src/phase_mmu/mod.rs) (`18 KB`, `2–3` slots, `4.7e-7` value-bus bleed) lifts live `sqlite3` `SUM` execution to **`39/40` (`97.5%`)** with SQLite grammar—and **`37/40` (`92.5%`) with zero grammar constraints** (vs. `8/40` matched-norm sham; `13/40` on inline `c_fk INT REFERENCES` lookahead schemas, rising to `24/30` = `80.0%` after [`schema_normalizer.rs`](src/schema_normalizer.rs)).

### C. Multi-Scale Base Pretrain Failure Frontier (`0.8B-Base` $\to$ `2B-Base` $\to$ `4B-Base`, `0` SFT / `0` RL)

Pre-compiled unified cartridges ship out of the box in [`artifacts/`](../../artifacts/) for **`Qwen3.5-0.8B-Base`**, **`2B-Base`**, and **`4B-Base`** (receipts: **[`artifacts/sql_multiscale_frontier_summary.json`](../../artifacts/sql_multiscale_frontier_summary.json)** & **[`artifacts/sql_08b_base_stress_eval_summary.json`](../../artifacts/sql_08b_base_stress_eval_summary.json)**; harvester: [`oracle_capture/`](../portia-lab/src/nursery_cmd/oracle_capture/mod.rs)):

| Metric (`0` SFT, `0` RL Across All Three Base Pretrains) | `Qwen3.5-0.8B-Base`<br>(`L22`, `d = 1,024`)* | `Qwen3.5-2B-Base`<br>(`L22`, `d = 2,048`) | `Qwen3.5-4B-Base`<br>(`L30`, `d = 2,560`) |
| :--- | :---: | :---: | :---: |
| **CPU `portia-cli compile` Time (`bisimulation_verified = true`)** | `1.87 MB` (`5.38 MB` 15-rule) | **`59.62 s`** (`3.76 MB`) | **`50.67 s`** (`4.71 MB`) |
| **Vacuous `SELECT 1` Projections Across Stress `Read` Turns** *(Lower = Better)* | `8/33` (`24.2%`) / `4/38` (`10.5%`) | **`1 / 31` (`3.2%`)** | **`0 / 31` (`0.0%`)** |
| **16-Case Adversarial Stress (`8`–`20` Tables): Completed / Abstained Pass** | `9/16` (`15`-rule) / `6/16` (`16`-rule) | **`7 / 16` (`43.75%`)** | **`8 / 16` (`50.0%`)** *(+2 `db_ok`)* |
| **16-Case Adversarial Stress: Strict DB + Clean `<to_user>` Prose (`0` Echo)** | `2 / 16` (`12.5%`) | **`6 / 16` (`37.5%`)** | **`5 / 16` (`31.25%`)** |
| **Missing-ID & Confirmation-`DENY` Abstention (`11_missing_id`, `05_deny_abstain`)** | `0 / 2` | `1 / 2` | **`2 / 2` (`100%`)** |
| **Multi-Turn Stateful REPL Workflows (`15_cloud_ops`, `16_saas_billing`)** | `1/2` (`15`-rule) / `0/2` (`16`-rule) | `1 / 2` | **`2 / 2` (`100%`)** |
| **Unseen 6-Language `nursery` Holdout `[12:24]`: Confirmed `UPDATE`s** | `9 / 12` (`0/2` `RU`) | `8 / 12` (**`8/12` `completed`**, **`2/2` `RU`**) | **`11 / 12` (`91.7%`)** (**`8/8` `JA/RU/ES/DE` `completed`**) |

*\*[`portia_v3_unified_cartridge_08b_base.json`](../../artifacts/portia_v3_unified_cartridge_08b_base.json) ships the `15`-rule `0.8B-Base` calibration (`9/16` stress pass in [`sql_08b_base_stress_eval_summary.json`](../../artifacts/sql_08b_base_stress_eval_summary.json)); [`sql_multiscale_frontier_summary.json`](../../artifacts/sql_multiscale_frontier_summary.json) records the matched `16`-rule sweep across `0.8B-Base`, `2B-Base`, and `4B-Base`.*

- **What scales away with base-model width:** Constant `SELECT 1` projections vanish (`24.2% -> 3.2% -> 0.0%`); Cyrillic greedy `Plan:` loops on `0.8B-Base` disappear at `2B+` (`2/2` Russian, Spanish, and German 7-turn confirmation workflows completed); and `4B-Base` passes both multi-turn REPL suites (`2/2`) plus `11/12` held-out confirmed writes.
- **What stays bounded by calibration coverage (rather than model size):** Phrasing variants absent from earlier `oracle_capture` calibration sets—such as `"Inspect ... and report ..."` read-only prompts or omitting `"requesting confirmation first if the row requires approval"` on write-protected rows—expose exact calibration gaps across scales rather than trunk-capacity walls.
- **Hardware `2`-KV-head ceiling specific to `0.8B-Base`:** On `0.8B-Base`, `num_kv_heads = 2` caps unconstrained 3-table `A -> B -> C` joins at `50.0%` and 6-token shared-prefix columns at `46.7%`.

---

## 4. Try & Verify Commands

```bash
# 1. Pure-Rust unit & proptest suite for `portia-sql` (no GPU needed):
cargo test -p portia-sql

# 2. Interactive Two-Pane TUI (`--model 0.8b-base | 2b-base | 4b-base | 9b-base`, or `/model 4b-base` live inside the TUI):
cp examples/cloud_ops_production.sqlite /tmp/demo_sql.sqlite
cargo run --release -p portia-cli -- tui --db /tmp/demo_sql.sqlite

# 3. Harvest rollout states & compile a unified cartridge on CPU (`~50–60s`):
cargo run --release -p portia-lab -- nursery --app sql --episodes 12 --model Qwen/Qwen3.5-0.8B-Base --oracle-capture-out /tmp/oracle_captures.json
cargo run --release -p portia-cli -- compile --input-json /tmp/oracle_captures.json --out-json /tmp/recompiled_cartridge.json

# 4. Run the unified procedural SQL scenario-tree self-check (`portia-lab nursery`):
cargo run --release -p portia-lab -- nursery --self-check --episodes 8 --jobs 4
```
