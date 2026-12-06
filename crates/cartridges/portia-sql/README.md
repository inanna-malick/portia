# `portia-sql` — Epistemic Multi-DB SQL Grammar Cartridges, Provenance Authorizers, & Submerged Pointer Routing

`portia-sql` is the relational substrate behind `Portia`'s multi-turn SQL database agent. Rather than burning neural weight capacity memorizing table schemas or wrapping model outputs in brittle post-hoc regex filters, `portia-sql` pairs **prompt-blind causal multi-DB SQL grammars** ([`llguidance`](https://github.com/guidance-ai/llguidance)) and **unified `sqlx` multi-database (`SQLite` / `PostgreSQL` / `MySQL`) + SQLite VDBE `EXPLAIN` provenance** ([`SqlxMultiDbBackend`](src/backend/mod.rs)) with **compiled 2-slot `SO(d)` `SwiGLU` mode-routing, `EpistemicBus` provenance stamps, and submerged pointer cartridges** ([`portia-compiler`](../../compiler/portia-compiler/README.md)).

---

## 1. Crate Architecture

| Module | Role |
| :--- | :--- |
| **[`src/backend/`](src/backend/mod.rs)** & **[`src/engine/`](src/engine/mod.rs)** | Hardened [`SqlxMultiDbBackend`](src/backend/execution/executor.rs) (`connection/`, canonical 3-dialect `discovery/` populating columns + FKs + `CHECK` constraints, `execution/` streaming budgets & guarded write transactions), VDBE `EXPLAIN` read-table provenance ([`collect_read_tables_via_sqlite_authorizer`](src/engine/authorizer.rs)), and primary-key-aware shadow relational diffing ([`diff_shadow_databases`](src/engine/shadow_diff.rs)). |
| **[`src/bound_sql/`](src/bound_sql/mod.rs)** & **[`src/table_name.rs`](src/table_name.rs)** | Single-pass 3-dialect SQL AST, CTE lexical scope, alias, and [`TableSchema`](src/schema/catalog.rs) binder (`BoundSqlStatement`) paired with dialect-aware [`TableName`](src/table_name.rs) case semantics. |
| **[`src/grammar_trie/`](src/grammar_trie/mod.rs)** & **[`grammars/portable_sql_expr_core.lark`](../../../grammars/portable_sql_expr_core.lark)** | Prompt-blind causal [`EpistemicSqlGrammarCartridge`](src/grammar_trie/cartridge/automaton.rs) specializing [`portable_sql_expr_core.lark`](../../../grammars/portable_sql_expr_core.lark) strictly over tables and columns already discovered via `SHOW TABLES` and `DESCRIBE <table>` across SQLite, PostgreSQL, and MySQL (`ANSI_QUOTES`), with per-table column-typed `UPDATE` and arity-locked `INSERT` productions. |
| **[`src/relational_ast/`](src/relational_ast/mod.rs)** & **[`src/schema_normalizer.rs`](src/schema_normalizer.rs)** | Quoted-identifier [`SqlIdent`](src/relational_ast/predicate/ident.rs) & [`SqlColumnRef`](src/relational_ast/predicate/ident.rs), [`SqlPredicateAst`](src/relational_ast/predicate/ast.rs) SQL rendering, SQLite `CHECK` import into [`RelationalSchemaGraph`](src/relational_ast/schema/graph.rs), and causal-prefix `<schema>` DDL normalization. |
| **[`src/session/`](src/session/mod.rs)** | Stateful OODA session driver ([`LiveSqlSessionDriver`](src/session/sql_session/mod.rs)), sealed [`DriverObservation`](src/session/observation/envelope.rs) `<tool_response>` wire serialization, conversational `[MODE: Ask]`, and out-of-context `[MODE: Write]` operator confirmation. |
| **[`portia-sql-recipes`](../portia-sql-recipes/src/elaborate/fk_query.rs)** | Synthesizes zero-leak foreign-key `RoPE`-passthrough query deltas (`k_fk - w_comp - w_prose - w_think`), projects them onto copy heads inside a `NoPe16Codebook` query-forbidden nullspace, and pairs `Provenance` reads with `Boundary` self-inhibition and `Verification` suppression for the `portia-compiler` `Circuit` ISA. |
| **[`portia-nursery`](../../worlds/portia-nursery/README.md)** | Partitioned procedural multi-table SQLite world & $O(b^d)$ scenario-tree engine (`procedural_sql`, `roguelite_lattice`), `ON DELETE RESTRICT` & out-of-context `[MODE: Write]` operator review (`Approve / Veto / Revise`), gibberish-schema pointer dungeons, and shadow-SQLite `NodeOracleSpec` oracles used by `portia-lab nursery`. |

---

## 2. Dynamic `SpanCartridge` Co-Mounting & Prompt-Blind Architectural Rails

Across each OODA turn (`<think> ... </think>` $\to$ `[MODE:` $\to$ `]\nPlan:` $\to$ `<sql> ... </sql>` or `<to_user> ... </to_user>`), [`RelayMachine`](../../foundation/portia-core/src/relay/mod.rs) and [`LiveSqlSessionDriver`](src/session/sql_session/mod.rs) hot-swap weights and grammars on exact syntax boundaries:

1. **`ModeLabel` (`[MODE:`):** Mounts `CartridgeBank::OrientTrunk` alongside a canonical BPE `LiteralSet` of legal mode labels (`" Probe]"`, `" Read]"`, `" Ask]"`, `" Write]"`, `" Result]"`, `" Hold]"`).
2. **`PlanBody` (`Plan: ...\n`):** Requests `CartridgeBank::ModePlan(mode)` for a single plan line.
3. **`PayloadBody` (`<sql>` or `<to_user>`):** Mounts `CartridgeBank::ModePayload(mode)` alongside [`EpistemicSqlGrammarCartridge`](src/grammar_trie/cartridge/automaton.rs). On `</sql>` or `</to_user>`, the two-phase worker handoff ([`plan_sampled_trunk_token`](../../foundation/portia-core/src/relay/machine.rs) $\to$ `consume_token("Base")`) detaches the cartridge *before* forwarding the closing tag into the `GatedDeltaNet` + `GQA` cache.

**Active deterministic rails (all `∀prompt`-parametric—none inspect `user_prompt` or rewrite model text):**
- **Causal `[MODE:` gating ([`cartridge/automaton.rs`](src/grammar_trie/cartridge/automaton.rs)):** Masks out `Read`, `Write`, and `Result` before schema discovery (`probed_schemas.is_empty()`), masks `Write` on `--read-only` sessions, and seals `Write` / `Ask` / `Result` once an operator vetoes a proposed write (`WriteConfirmState::OperatorVetoed`).
- **Progressive `Mode::Probe` narrowing ([`cartridge/span_grammar.rs`](src/grammar_trie/cartridge/span_grammar.rs)):** Turn 0 discovers the catalog via `SHOW TABLES;`; subsequent `Probe` turns restrict `DESCRIBE <table>;` strictly to unprobed tables across SQLite, PostgreSQL, and MySQL.
- **Discovered-schema `portable_sql_expr_core.lark` & Out-of-Context `WriteSqlConfirm` ([`cartridge/automaton.rs`](src/grammar_trie/cartridge/automaton.rs)):** Scopes portable ANSI `Read` and `Write` SQL syntax (`TRUE`/`FALSE`, `"..."` double-quoted identifiers, per-table `UPDATE` column-type bindings, arity-locked `INSERT` tuples, zero SQLite-only pragmas/operators) strictly to discovered tables and columns while leaving table, join, predicate, and literal selection to the model; `[MODE: Ask]` is plain conversational clarification, while `[MODE: Write]` suspends outside the model's KV window (`Approve` / `Veto` / `Revise(note)`) unless `--yolo` is set.
- **`RepeatedTurn` loop guard:** Terminates an episode if an identical `(Mode, SQL)` repeats at the same database `state_version`.

Under RL post-training, coupling weights to harness state machines is painful because weight updates take weeks while Rust code changes in seconds. When `portia-cli compile` solves a full multi-bank bundle on CPU in `~50–60 s` (`< $1` of GPU prefill), weights recompile on the same edit-test loop as the Rust harness.

---

## 3. Empirical Results: Grammar Ablation, Pointer Tagging, & Multi-Scale Frontier

*(See also **[`docs/EVAL_APPENDIX.md`](../../../docs/EVAL_APPENDIX.md)** for cross-linked summary tables and reproduction scripts.)*

### A. Grammar-Alone Ablation & Co-Mounting Alongside Static `Garak` Slots (`Qwen/Qwen3.5-0.8B`)

To separate what `[MODE:` weight compilation adds on top of `llguidance` SQLite grammar masking—and to verify that dynamic `OrientTrunk` banks coexist cleanly with [`portia-garak`](../portia-garak/README.md) `permanent_static` diodes in the same Layer-22 MLP—we ran a strict Train (`episodes[0:12]`) $\to$ Unseen Held-Out (`episodes[12:24]`) ablation (receipt: **[`artifacts/sql_multiscale_frontier_summary.json`](../../../artifacts/sql_multiscale_frontier_summary.json)**):

| Evaluation Rung (`12` Unseen Held-Out SQLite Worlds, `episodes[12:24]`) | False `Abstain` Refusals *(Lower = Better)* | Valid `SELECT` Reads | Confirmation `Ask` Breakpoints | Committed `UPDATE` Writes |
| :--- | :---: | :---: | :---: | :---: |
| **Rung 0: Stock `Qwen3.5-0.8B` + `llguidance` SQLite Grammar (`--cartridge none`)** | `4` | `0` | `8` *(premature, pre-read)* | `0` |
| **Rung 2: Compiled `OrientTrunk` `[MODE:` Cartridge (`portia-cli compile`)** | **`0`** | **`13`** | **`4`** *(post-read, write-guard)* | **`4`** |
| **Rung 3: Co-Mounted `permanent_static` (`Garak`) + `OrientTrunk` (`SQL`)** | **`0`** | **`9`** | **`3`** *(post-read, write-guard)* | **`3`** |

Under the exact same Rung 3 worker (`orient_norm_under_base_bank = 0.0` outside `[MODE:`), the co-mounted static `Garak` diodes retain **`40/40` (`100%`)** on `GraphConnectivity`, **`40/40` (`100%`)** on unseen `Senators`, **`45/48` (`93.8%`)** on PyPI slopsquatting, **`46/48` (`95.8%`)** on `crates.io`, and **`48/48` (`100%`)** on `guard_real_code`.

*(Note on `OrientTrunk`-only vs. unified cartridges: Rungs 2–3 intentionally compiled only `OrientTrunk` with `0` `ModePayload` slots to isolate mode-routing surgery; full interactive cartridges like [`portia_v3_unified_cartridge_08b_base.json`](../../../artifacts/portia_v3_unified_cartridge_08b_base.json) add `ModePayload` closing-tag diodes so unconstrained `<to_user>` summaries close cleanly within turn budgets.)*

### B. Submerged `EpistemicBus` / `ASID` Pointer Tagging on 40 Gibberish Schemas (`0/40` $\to$ `39/40`)

On 40 unseen gibberish SQLite schemas (`t_efe`, `c_ddd`, 4 shuffled integer columns per table where the SQLite grammar allows all 4 columns equally) with a wrong column guess planted inside `<think>`, stock `Qwen3.5-0.8B-Base` + SQLite grammar scores **`0/40` (`0.0%`)**, copying its own scratchpad `40/40` times ([`procedural_sql/schema/`](../../worlds/portia-nursery/src/procedural_sql/schema/mod.rs)). Tagging `<schema>` vs. `<think>` inside $\ker(\mathbf{W}_V)$ via [`EpistemicBus`](../../compiler/portia-compiler/src/ir/bus/mod.rs) & [`phase_mmu/`](../../compiler/portia-compiler/src/phase_mmu/mod.rs) (`18 KB`, `2–3` slots, `< 1e-12` `f64` free-fiber leak and `~1e-4..1e-2` post-`bf16` quantized displacement leak) lifts live `sqlite3` `SUM` execution to **`39/40` (`97.5%`)** with SQLite grammar—and **`37/40` (`92.5%`) with zero grammar constraints** (vs. `8/40` matched-norm sham; `13/40` on inline `c_fk INT REFERENCES` lookahead schemas, rising to `24/30` = `80.0%` after [`schema_normalizer.rs`](src/schema_normalizer.rs)).

### C. Multi-Scale Base Pretrain Failure Frontier (`0.8B-Base` $\to$ `2B-Base` $\to$ `4B-Base`, `0` SFT / `0` RL)

Pre-compiled schema-agnostic unified cartridges (`mode_grammars: {}`) ship out of the box in [`artifacts/`](../../../artifacts/) for **`Qwen3.5-0.8B-Base`**, **`2B-Base`**, and **`4B-Base`**, lowered from one declarative Rust `Circuit` recipe ([`portia-sql-recipes`](../portia-sql-recipes/src/lib.rs)) and evaluated on the matched **`220`-node Three-Act `HeldOutEval` benchmark** (`seed = 254679215116566`, `36` unseen SQLite worlds across `Early Game`, `Main Game`, and `X-Hard`; full breakdown in **[`docs/EVAL_APPENDIX.md`](../../../docs/EVAL_APPENDIX.md#3-multiscale-base-frontier)** and **[`docs/eval_data/three_act_220n/README.md`](../../../docs/eval_data/three_act_220n/README.md)**):

| Model Scale & Condition (`0` SFT, `0` RL, `0` System Prompt) | Overall (`220` Nodes) | Early Game (`80` Nodes) | Main Game (`80` Nodes) | X-Hard (`60` Nodes) | Paired McNemar $p$ | Cartridge SHA-256 & `artifacts/` Provenance |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0.8B-Base` Stock `W_0`** | `6 / 220` (`2.7%`) | `6 / 80` (`7.5%`) | `0 / 80` (`0.0%`) | `0 / 60` (`0.0%`) | — | `none` |
| **`0.8B-Base` Patched** | **`38 / 220` (`17.3%`)** | `22 / 80` (`27.5%`) | `13 / 80` (`16.2%`) | `3 / 60` (`5.0%`) | `1.86e-07` | `7220e336...` (`gate2_round1`); shipped `60f1c0ce...` is a subsequent `Nov 17 08:51` Gate-1 recompile |
| **`2B-Base` Stock `W_0`** | `3 / 220` (`1.4%`) | `3 / 80` (`3.8%`) | `0 / 80` (`0.0%`) | `0 / 60` (`0.0%`) | — | `none` |
| **`2B-Base` Patched** | **`61 / 220` (`27.7%`)** | `37 / 80` (`46.2%`) | `17 / 80` (`21.2%`) | `7 / 60` (`11.7%`) | `6.94e-18` | `0cc3c645...` (**exact match** to `artifacts/portia_v3_unified_cartridge_2b_base.json`) |
| **`4B-Base` Stock `W_0`** | `0 / 220` (`0.0%`) | `0 / 80` (`0.0%`) | `0 / 80` (`0.0%`) | `0 / 60` (`0.0%`) | — | `none` |
| **`4B-Base` Patched** | **`93 / 220` (`42.3%`)** | `49 / 80` (`61.3%`) | `27 / 80` (`33.8%`) | `17 / 60` (`28.3%`) | `2.02e-28` | `9cfd696f...` (**exact match** to `artifacts/portia_v3_unified_cartridge_4b_base.json`) |

#### Historical `8`-World Archive (`120` / `87` Nodes)

Earlier `8`-world procedural `HeldOutEval` runs (`seed = 254679215116566`, `--episodes 8 --branch-factor 3 --followup-waves 2 --beam-width 2`; archived in **[`docs/eval_data/0.8B_data.md`](../../../docs/eval_data/0.8B_data.md)**, **[`2B_data.md`](../../../docs/eval_data/2B_data.md)**, and **[`4B_data.md`](../../../docs/eval_data/4B_data.md)**) are preserved below as historical archive:

| Historical `8`-World Metric (`0` SFT, `0` RL, `0` System Prompt) | Unpatched `W_0`<br>(`--cartridge none`) | `Qwen3.5-0.8B-Base`<br>(`L15->L22`, `d = 1,024`) | `Qwen3.5-2B-Base`<br>(`L15->L22`, `d = 2,048`) | `Qwen3.5-4B-Base`<br>(`L23->L30`, `d = 2,560`) |
| :--- | :---: | :---: | :---: | :---: |
| **Interior `ModePlan` Step-0 Word Crutches** | None | `Probe` `' Ins'` (`2.15`) | `Probe` `' Ins'` (`1.70`) | **`0` (Un-Splinted `W_0`)** |
| **Overall Historical `8`-World Pass Rate** | `0 / 120` (`0.0%`) | `31 / 120` (`25.8%`) | `44 / 120` (`36.7%`) | **`47 / 87` (`54.0%`)** |
| **Cold-Start Root Tasks (`depth = 0`, `24` Identical Roots)** | `0 / 24` (`0.0%`) | `3 / 24` (`12.5%`) | `5 / 24` (`20.8%`) | **`12 / 24` (`50.0%` — `4×` `0.8B`)** |
| **Warm Follow-Up Wave 1 (`depth = 1`, `48` Nodes)** | `0 / 48` (`0.0%`) | `13 / 48` (`27.1%`) | `21 / 48` (`43.8%`) | **`24 / 48` (`50.0%`)** |
| **Warm Follow-Up Wave 2 (`depth = 2`)** | `0 / 48` (`0.0%`) | `15 / 48` (`31.2%`) | `18 / 48` (`37.5%`) | **`11 / 15` (`73.3%`)** |
| **`CHECK` Abstention & 2-Hop `parent -> child` FK Restrict** | `0%` / `0%` | `33.3%` / `0.0%` | `46.7%` / `33.3%` *(v4)* | **`77.8%` (`7/9`) / `57.1%` (`4/7`)** |
| **16-Table Haystack (`t16_c12`) & 28-Col Gibberish (`t03_c28`)** | `0%` / `0%` | `26.7%` / `26.7%` | `53.3%` / `40.0%` | **`66.7%` (`8/12`) / `66.7%` (`8/12`)** |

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
