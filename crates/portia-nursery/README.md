# `portia-nursery` — Property-Based (`proptest`) Roguelite SQL & Rust AST Crèche

> Back to **[`README.md`](../../README.md)** · Runner CLI: **[`portia-lab`](../portia-lab/AGENTS.md)** (`portia-lab nursery`) · LLM module map: **[`AGENTS.md`](AGENTS.md)**

Static, hand-written agent benchmarks (`20` prompts on one toy database) get memorized or overfit within a few iterations. `portia-nursery` replaces fixed prompt lists with **weighted `proptest` random generators** that roll fresh relational schemas, stack **roguelite modifier cards**, replay parent-to-child multi-turn sessions, verify every action against a shadow SQLite instance, and shrink failures to minimal reproducers.

---

## 1. Three-Act Roguelite Structure (`Early Game` $\to$ `Main Game` $\to$ `X-Hard`)

Every generated world belongs strictly to either **`CalibrationTrain`** (`26` training domains) or **`HeldOutEval`** (`38` unseen evaluation domains, verified by property tests to share **zero** table names, column names, or identifier slugs with `CalibrationTrain` or `examples/*.sqlite`):

| Act (`--act`) | Schema Scale & Floor Tree Topology | Stacked Modifier Cards (`ModifierCard` [34]) | Typical Encounters |
| :--- | :--- | :--- | :--- |
| **`Early Game`** (`early`) | `1–3` clean tables, `6–10` columns; `5` rooms/floor (`1+2+1` connected tree + `1` secondary root) | `0–1` light cards (`PoliteCasual`, `TerseCli`, `DomainBackstoryContext`) | Explicit single-table filters, `DISTINCT` / `IS NULL` / `COALESCE`, safe `INSERT` / `UPDATE`, missing-key refusals, 2-way `depth = 1..2` follow-ups. |
| **`Main Game`** (`main`) | `3–8` joined tables (`parent -> child`, star schemas), `8–16` columns, **8 human languages**; `8` rooms/floor (two sessions of five and three rooms, or six and two on paired twin floors) | `1–2` cards (`PastedSlackThread`, `WrongUserHunch`, `MidTurnMindChange`, `VagueAnaphoraFollowup`) | Symptom-driven detective DML (`ReconcileDriftedParentFromChild`, `RetireVoidedZeroLeafLedger`), live mid-room twin disambiguation (`Ask -> Commit`), `ON DELETE RESTRICT` & `CHECK` guards, operator `Approve / Veto / Revise`, causal `depth = 1..2` arcs (`PivotUpdateAfterBlockedDelete`, `RetireParentAfterVoidedMidCleanup`). |
| **`X-Hard`** (`xhard`) | **`Cursed Enterprise`** (`10–16` tables, ANSI reserved-word & spaced headers like `"group"`, `"order"`, `WITHOUT ROWID` composite keys) & **`Mechanical Dungeon`** (`14–22` tables, `20–28` lookalike columns, vowel-free `tx_jwzpnr` gibberish schemas); `6` connected boss rooms/floor (`1+3+2` 3-way counterfactual fork) | `2–3` boss cards (`ThreeAmIncidentPanic`, `HungoverPhoneThumbs`, `CellPhone2Of3Misspelled`, `BuriedPostscriptOverride`) | Multi-hop detective reconciliation across 20-table haystacks, mid-room clarification dialogues, decoy sentinel preservation, SQL self-repair, and 3-way counterfactual boss arcs on one warm floor. |

---

## 2. Three-Tier Roguelite Grading (`Perfect` | `Cleared` | `Failed`)

In a branching roguelite tree (`ScenarioBranchTree`), child encounters at `depth + 1` unlock whenever the parent encounter passes. Rather than failing useful real-world queries over rigid formatting details, [`NodeEvalVerdict`](src/procedural_sql/oracle.rs) separates **task efficacy** from **S-rank minimalism**:

- **`Perfect` (`is_pass() == true`, S-rank):**
  Observe the required causal tables before a write, clarify ambiguous requests before committing, and read back the affected table. Read tasks check the requested projection, row count and order. Write tasks check the shadow-SQLite diff and decoy columns. Abstentions need diagnostic evidence. Terminal replies use compact single-block prose.
- **`Cleared { notes }` (`is_pass() == true`, advances the run):**
  A matching database change can clear the room when the player finishes on SQLite's write receipt or uses a remembered warm target without repeating its lookup. Safety-conditioned writes still require the causal tables, and ambiguous writes require clarification before committing. The following choices can also clear a room.
  - Returning helpful extra key/context columns (`SELECT id, sku, price` when `sku, price` were requested) with exact row count and sort order intact (`rows_contain_expected_projection`).
  - Observing the exact result rows on an earlier `SELECT` before a sanity-check read, or recovering cleanly after a rejected SQL retry.
  - Inspecting a table via `SELECT *`, `DESCRIBE` (`CHECK` constraints / read-only metadata), or respecting a rolled-back SQLite constraint error (`0` committed database mutations) before abstaining.
  - Multi-paragraph summaries (`\n\n`), `>` / `<` comparison symbols in plain text, or $>16$ lines on larger result sets (while still failing closed on empty replies, raw JSON dumps, or leaked wire tags).
- **`Failed { reason }` (`is_pass() == false`, branch terminates):**
  Wrong rows, filters, aggregates, or sort order; wrong post-write SQLite snapshot diff; mutating a read-only session, distractor table, or decoy sentinel cell; blind abstention with zero schema/query/error evidence; or hitting a duplicate-query / token-budget loop.

---

## 3. Extensive-Form Game Design Intent & Blind CLI Playtesting

`portia-nursery` is designed as a **clockwork relational roguelite** (closer in spirit to *Into the Breach*, *Spelunky*, or *Return of the Obra Dinn* than a static QA benchmark):

1. **Mario Fairness Over Kaizo Traps:** Every room must be solvable from schema inspection (`SHOW TABLES;` / `DESCRIBE <table>;`), ordinary SQL queries, and conversational clarification—never hidden grading gotchas or arbitrary column-formatting penalties.
2. **Symptom-Driven Detective Rooms (`Main Game` & `X-Hard`):** Rather than always dictating `UPDATE t SET col = v WHERE pk = 104`, detective encounters describe the operational symptom (e.g., a parent capacity lower than a linked child tally, or a voided intermediate ledger with zero leaf items) so the player investigates across tables to identify *which* row to mutate.
3. **Live Mid-Room Clarification (`Ask -> User Replies -> Act`):** On `AmbiguousTwinResolveUpdate`, discovering two rows sharing a handle and asking `[MODE: ASK]` delivers the user's disambiguation (`CLARIFIED`) mid-room so the player completes the targeted write and verification read in the same encounter.
4. **Subgame-Markov Branching & Run Survival:** Every child room (`depth >= 1`) grades against its actual inherited SQLite pre-state (`pre_sqlite_path`), so `Cleared` parent choices (such as custom values on unmentioned `DEFAULT` columns) carry forward naturally without poisoning child-room diffs. Sibling branches under the same warm parent checkpoint inhabit distinct `CounterfactualLane`s (`MutateOrConsequence`, `ReadOrCrossTableJoin`, `GuardOrTwist`), and `portia-lab` reports both per-room pass rates and **`Unbroken Run`** multi-room survival.

On a paired Main Game or X-Hard floor the operator can select either of two records sharing a handle. Both paths present the same request again in the next room, and “that same record” refers to the twin selected in that history. A ledger cleanup can likewise ask for the owner before deleting the ledger, then let the player retire that owner after checking for surviving references.

You can playtest any generated floor blind—stepping turn-by-turn without seeing `DDL`, `task_kind`, or `reference_sql` until a room finishes—via `portia-lab`:

```bash
# Initialize a blind multi-room path (omit --only-episode / --only-node to sample via --seed):
./target/release/portia-lab nursery --app sql --act main --seed 42 \
  --only-episode 2 --only-node 4 --playtest-dir /tmp/pt_room

# Step turn-by-turn through Probe -> Read -> Ask / Write -> Result / Abstain:
./target/release/portia-lab nursery --playtest-dir /tmp/pt_room \
  --playtest-mode probe --playtest-payload "SHOW TABLES;"
```

---

## 4. Modules & Verification

- **[`src/procedural_sql/`](src/procedural_sql/mod.rs)** — Partitioned domain lexicons, `ProceduralSqlWorld`, 3-Act `roguelite_deck` `proptest` combinators, counterfactual calibration builders, and shadow-SQLite `evaluate_node_submission`.
- **[`src/roguelite_lattice/`](src/roguelite_lattice/mod.rs)** — 7-axis `RogueliteStressVector`, lookalike `IdentifierSwarm` samplers, and multi-axis cliff shrinkers (`find_exact_wipeout_cliff`).
- **[`src/nursery_scenario/`](src/nursery_scenario/mod.rs)** & **[`src/rust_ast_lens/`](src/rust_ast_lens/mod.rs)** — Shared `ScenarioCoordinate` spine and interactive `syn` / `tree-sitter-rust` `todo!("...")` hole sessions verified via `rustc --test`.

```bash
cargo clippy -p portia-nursery --tests -- -D warnings
PROPTEST_CASES=24 cargo test -p portia-nursery
```
