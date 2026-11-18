# How `Portia` Works: Bank-Switched Weight Cartridges, Single-Pen Ownership, & Scaling

> Back to **[`README.md`](../README.md)** · Evidence tables: **[`docs/EVAL_APPENDIX.md`](EVAL_APPENDIX.md)** · Uncompressed matrix & `file:line` specs for LLMs/specialists: **[`LLMs.txt`](../LLMs.txt)** · **[`docs/DSL_AND_HYLO.md`](DSL_AND_HYLO.md)** · **[`docs/ARCHITECTURE_AND_EXPLOITS.md`](ARCHITECTURE_AND_EXPLOITS.md)** · **[`docs/VISION.md`](VISION.md)**

---

## 1. Dynamic `SpanCartridge` Bank-Switching vs. Static `.safetensors` Patches

Can you patch an open-weights language model directly—like linking a small binary diff—instead of running gradient descent across billions of parameters?

Rikiya T.'s *[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)* demonstrated that you can wire a single logic gate inside a neural network layer without backpropagation. `Portia` scales that physical mechanism up into a pure-Rust convex weight compiler (**[`portia-compiler`](../crates/portia-compiler/README.md)**) and a multi-turn coroutine runtime (**[`portia-core`](../crates/portia-core/src/lib.rs)** + **[`portia-cli`](../crates/portia-cli/src/main.rs)**) operating in two modes:

1. **Dynamic `SpanCartridge` Co-Mounting (Like Game Boy ROM Bank-Switching):**
   An interactive database or code agent has to perform opposing jobs across consecutive turns: discover tables on Turn 0 (`PROBE`), inspect rows on Turn 1 (`READ`), ask a clarifying question when targets are ambiguous (`ASK`), propose a mutation (`WRITE`, which pauses outside the model's context window for human `Approve / Deny / Revise` review unless `--yolo` is set), and summarize the answer in plain English (`RESULT`). A permanent weight patch strong enough to push Turn 0 into `SELECT` would actively fight later turns when the model needs to ask a question or write a summary.
   `Portia` leaves **100% of the pretrained base model untouched** (`0` fine-tuning, `0` reinforcement learning) and hot-swaps compact add-on neuron banks ([`CartridgeBank`](../crates/portia-core/src/lib.rs), a few dozen active neurons per phase) paired with optional syntax filters ([`GrammarCartridgeSpec`](../crates/portia-core/src/relay/mod.rs) via [`llguidance`](https://github.com/guidance-ai/llguidance)) on exact syntax boundaries (`[MODE:`, `Plan:`, `<sql> ... </sql>`, `<to_user> ... </to_user>`). The instant a closing tag lands, both the weight bank and syntax filter click back off (`0.0`), leaving the model's working memory intact across turns.
2. **Static `.safetensors` Weight Patches (`0` Runtime Hooks):**
   Each compiled neuron pair ([`Organ`](../crates/portia-compiler/src/ir/organ.rs)) acts like a reverse-biased hardware diode: it stays shut on ordinary prose (`~0.002` leak) and opens only when the model's internal state enters its calibrated target pattern. When a bug lives at a fixed boundary—such as people-pleasing sycophancy or inventing nonexistent software packages at Turn 0 (**[`portia-garak`](../crates/portia-garak/README.md)**)—you can bake those extra neurons straight into standard HuggingFace `.safetensors` files via `portia-cli export-safetensors` (`< 16 MiB` streaming RAM, zero Python). Stock `Transformers`, `vLLM`, `MLX`, or `llama.cpp` runtimes load and run the patched model with zero `Portia` code at inference.

---

## 2. Single-Writer Token Ownership (`|ActivePen(t)| == 1`)

Multi-turn tool use mixes two fundamentally different kinds of tokens:
- **Deterministic framing and live schema rules (`0` bits of semantic guesswork):** XML/ChatML turn headers (`<|im_start|>assistant\n<think>\n[MODE:`), closing tags, portable ANSI SQL syntax ([`grammars/portable_sql_dml.lark`](../grammars/portable_sql_dml.lark)), normalized `SHOW TABLES;` / `DESCRIBE <table>;` discovery commands, and which columns actually exist in the live database catalog across SQLite, PostgreSQL, and MySQL (normalized to 7 column types: `INTEGER`, `REAL`, `BOOLEAN`, `JSON`, `TIMESTAMP`, `BLOB`, `TEXT`). Spending model capacity trying to memorize punctuation or avoid typos in column names is wasted effort when a fast parser enforces them directly.
- **Actual judgment calls:** Deciding *whether* a request calls for reading rows (`READ`), asking a clarifying question (`ASK`), mutating data (`WRITE`), or refusing (`ABSTAIN`)—and choosing *which* discovered tables, joins, `WHERE` filters, or plain-English explanations answer the user's request.

[`RelayMachine`](../crates/portia-core/src/relay/mod.rs) uses Rust typestate to enforce **single-pen ownership** (`|ActivePen(t)| == 1`) so only one writer holds the output stream at any token step:

| [`RelayPhase`](../crates/portia-core/src/relay/mod.rs) | Active Writer | Weight Bank ([`CartridgeBank`](../crates/portia-core/src/lib.rs)) | Syntax Filter ([`GrammarCartridgeSpec`](../crates/portia-core/src/relay/mod.rs)) | Job in the Turn |
| :--- | :--- | :--- | :--- | :--- |
| **`TurnOpen` / `PostMode` / `PostPlan` Prefill** | `HarnessPen` (Rust) | `Base` $\to$ `OrientTrunk` / `ModePayload(m)` | Fixed framing string | Prints `<|im_start|>assistant\n<think>\n[MODE:`, `]\nPlan:`, and `</think>\n<sql>\n` or `</think>\n<to_user>\n`. |
| **`ModeLabel`** | `RouterPen` (Model) | `OrientTrunk` | Legal mode word set | Picks `" PROBE]"`, `" READ]"`, `" ASK]"`, `" WRITE]"`, `" RESULT]"`, or `" ABSTAIN]"` (filtered by turn-order legality). |
| **`PlanBody`** | `PayloadPen` (Model) | `ModePlan(m)` | Single-line `Plan:` filter | Writes one grounded planning sentence on the untouched base model, then stops cleanly at `.` $\to$ `\n`. |
| **`PayloadBody` (`<sql>` SQLite / Postgres / MySQL)** | `PayloadPen` (Model) | `ModePayload(Probe \| Read \| Write)` | [`portable_sql_dml.lark`](../grammars/portable_sql_dml.lark) + [`EpistemicSqlGrammarCartridge`](../crates/portia-sql/src/grammar_trie/mod.rs) | Restricts SQL strictly to tables and columns already unlocked via `SHOW TABLES;` and `DESCRIBE <table>;` while the model chooses joins, filters, and values up to `</sql>`. |
| **`PayloadBody` (`<sql>` Rust AST)** | `PayloadPen` (Model) | `ModePayload(Probe \| Read \| Write)` | [`rust_ast_lens`](../crates/portia-nursery/src/rust_ast_lens/mod.rs) (`tree-sitter-rust` + `syn`) | Scopes code inspection and `todo!("...")` hole patches to valid Rust expressions. |
| **`PayloadBody` (`<to_user>`)** | `PayloadPen` (Model) | `ModePayload(Ask \| Result \| Abstain)` | Unconstrained text | Writes plain-English questions, answers, or refusals up to `</to_user>`, clicking back to `Base` on the closing tag. |

---

## 3. Six Hardware-Style Weight Primitives (`Organ`s in `portia-compiler`)

Instead of treating a model as one opaque blob of numbers, [`portia-compiler`](../crates/portia-compiler/src/ir/organ.rs) exposes six composable weight primitives—each compiled in milliseconds by a convex solver without changing vector norms (which would otherwise throw off downstream layer scaling):

| # | [`Organ`](../crates/portia-compiler/src/ir/organ.rs) Primitive | Systems / Compiler Analogy | Rust Module | What It Solves in Practice |
| :- | :--- | :--- | :--- | :--- |
| **1** | **`Organ::ResidualRotation` (Mode & Branch Switches)** | **Constant-voltage mux / branch jump:** steers the model's internal state toward a target action (`WRITE`, `RESULT`, `ABSTAIN`) along a constant-norm arc so downstream layers aren't over-driven. | [`sod.rs`](../crates/portia-compiler/src/numerics/sod.rs), [`ternary.rs`](../crates/portia-compiler/src/solvers/swiglu/ternary.rs) | Solves multi-way mode decisions (`0` rows $\to$ `ABSTAIN`, `1` row $\to$ `WRITE`, `2` rows $\to$ `ASK`) and mid-network bypass wires in 2 neuron slots per sub-pattern. |
| **2** | **`Organ::SubmergedPointer` (Attention Focus & Habit Mute)** | **Per-channel volume fader & address pointer:** nudges copy heads toward relevant context spans or gently turns down late "echo" heads that reflexively repeat the previous turn's `[MODE: READ]`. | [`pointer_actuation.rs`](../crates/portia-compiler/src/ir/gqa/pointer_actuation.rs), [`scale_recipe.rs`](../crates/portia-compiler/src/ir/scale_recipe.rs) | Breaks multi-turn `READ -> READ -> READ` echo loops after data has already been observed, using internal control wires that never print stray words. |
| **3–4** | **`Organ::EpistemicStamp` & `Organ::EpistemicRead` (Provenance Tags)** | **Hardware memory-protection / `ASID` tags:** `Qwen3.5` has spare attention address wires that participate in lookup matching without changing the copied payload bytes. We stamp `<schema>` as *authoritative* and `<think>` as *draft scratchpad*. | [`bus/mod.rs`](../crates/portia-compiler/src/ir/bus/mod.rs), [`phase_mmu/mod.rs`](../crates/portia-compiler/src/phase_mmu/mod.rs) | Stops the model from confusing its own speculative `<think>` guess with the real database schema—lifting 40 unseen vowel-free gibberish schemas (`tx_wssdjz`) from **`0/40` $\to$ `39/40` (`97.5%`)**. |
| **5** | **`Organ::DeltaNetControl` (`DecayScrub` & `WriteShield`)** | **Scratchpad cache flush & write-protect bit:** `Qwen3.5` uses fast rolling memory matrices across three-quarters of its layers; this primitive flushes stale scratchpad state at turn boundaries or write-protects memory during noisy dumps. | [`deltanet/scrub.rs`](../crates/portia-compiler/src/solvers/deltanet/scrub.rs), [`deltanet/control.rs`](../crates/portia-compiler/src/solvers/deltanet/control.rs) | Prevents abandoned ideas or bulky tool dumps in earlier turns from polluting later follow-up queries. |
| **6** | **`Organ::ReflexGateClamp` + Prompt-Blind SQL Grammars** | **Circuit breaker + parser typechecker:** damps people-pleasing "always say Yes" neurons on false premises while [`EpistemicSqlGrammarCartridge`](../crates/portia-sql/src/grammar_trie/mod.rs) enforces discovered table/column types without ever seeing `user_prompt`. | [`mlp/control.rs`](../crates/portia-compiler/src/solvers/mlp/control.rs), [`grammar_trie/`](../crates/portia-sql/src/grammar_trie/mod.rs) | Rejects fake US Senators (`0/40 -> 38/40` on `0.8B`) and nonexistent PyPI/`crates.io` packages with zero runtime hooks, and makes hallucinated SQL columns unrepresentable. |

*(For the exact matrix equations, nullspace proofs, and `Clarabel` second-order cone formulations behind all six primitives, see **[`LLMs.txt`](../LLMs.txt)** and **[`docs/ARCHITECTURE_AND_EXPLOITS.md`](ARCHITECTURE_AND_EXPLOITS.md)**.)*

---

## 4. Why Weight Compilation Gets Cleaner as Models Scale (`0.8B` $\to$ `2B` $\to$ `4B` $\to$ `9B`)

As a model's internal vector width grows (`1,024` floats on `0.8B` $\to$ `2,048` on `2B` $\to$ `2,560` on `4B` $\to$ `4,096` on `9B`), the number of directions occupied by everyday vocabulary words stays roughly fixed (`~430`). That means **spare, collision-free routing room grows faster than model size**:

| Metric | `Qwen3.5-0.8B-Base` (`1,024` wide) | `Qwen3.5-4B-Base` (`2,560` wide) | What Changes (`0.8B -> 4B`) |
| :--- | :---: | :---: | :--- |
| **Spare Routing Dimensions** | `594` free dims | **`1,994` free dims** | **`3.36×` more room to wire switches without side effects** |
| **SQL Mode Routing (`288` cases)** | `288/288` (`100%`) · margin `+0.91` | **`288/288` (`100%`)** · margin **`+1.92`** | **`2.11×` wider safety margin on worst-case edge cases** |
| **Zero-Shot Unseen Languages (`64` turns)** | `64/64` (`100%`) · margin `+2.11` | **`64/64` (`100%`)** · margin **`+45.37`** | **`21.5×` cleaner separation in languages not in calibration** |

---

## 5. Compile Speed, Cartridge Size, & Compute Footprint

- **Single Switch Solve (`Clarabel` Convex Solver on CPU):** **`0.7 ms` (`0.8B`) to `9.7 ms` (`4B`)** per neuron pair on a laptop CPU with `0` gradient steps (`cargo run --release -p portia-compiler --example compiler_dyno`).
- **Full Multi-Bank Agent Cartridge (`0.8B` $\to$ `9B`):** Compiles in **under `60` seconds** once boundary activations are harvested, producing a **`2–9 MB`** schema-agnostic JSON cartridge (reusable across any SQLite, PostgreSQL, or MySQL database) or a **`< 250 KB`** standalone `Garak` `.safetensors` honesty patch.
