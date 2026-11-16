# How `Portia` Works: Runtime, 6-Organ `Qwen3.5` Architecture, & Scaling

> Back to **[`README.md`](../README.md)** · Evidence tables: **[`docs/EVAL_APPENDIX.md`](EVAL_APPENDIX.md)** · Deeper specs: **[`docs/DSL_AND_HYLO.md`](DSL_AND_HYLO.md)** · **[`docs/ARCHITECTURE_AND_EXPLOITS.md`](ARCHITECTURE_AND_EXPLOITS.md)** · **[`docs/VISION.md`](VISION.md)**

---

## 1. Dynamic `SpanCartridge` Bank-Switching vs. Static `.safetensors` Patches

Can you patch a language model's weights directly—like compiling a small binary diff—instead of running gradient descent across billions of parameters?

Rikiya T.'s *[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)* demonstrated that you can wire a single logic gate inside a transformer MLP layer without backpropagation. `Portia` scales that physical mechanism up into a pure-Rust convex weight compiler (**[`portia-compiler`](../crates/portia-compiler/README.md)**) and a multi-turn coroutine runtime (**[`portia-core`](../crates/portia-core/src/lib.rs)** + **[`portia-cli`](../crates/portia-cli/src/main.rs)**) operating in two modes:

1. **Dynamic `SpanCartridge` Co-Mounting (Like Game Boy ROM Bank-Switching):**
   An interactive database or code agent has to perform opposing actions across consecutive turns: discover tables on Turn 0 (`PROBE`), inspect rows on Turn 1 (`READ`), ask a conversational question when targets are ambiguous (`ASK`), propose a mutation (`WRITE`, which suspends outside the model's KV window for operator `Approve / Veto / Revise` unless `--yolo` is set), and answer in plain English (`RESULT`). A permanent weight edit strong enough to steer Turn 0 into `SELECT` would actively fight later turns when the model needs to ask a question or summarize results.
   `Portia` leaves **100% of the pretrained trunk untouched** (`0` SFT, `0` RL) and hot-swaps compact 2-slot `SO(d)` weight banks ([`CartridgeBank`](../crates/portia-core/src/lib.rs), `2–32` active neuron slots per phase) paired with optional constrained grammars ([`GrammarCartridgeSpec`](../crates/portia-core/src/relay/mod.rs) via [`llguidance`](https://github.com/guidance-ai/llguidance)) on exact syntax boundaries (`[MODE:`, `<sql> ... </sql>`, `<to_user> ... </to_user>`). The instant a closing tag lands, both the weight bank and grammar mask detach—while all `GatedDeltaNet` recurrent states and `GQA` KV-caches stay warm in GPU memory.
2. **Static `.safetensors` Weight Patches (`0` Runtime Hooks):**
   Each compiled 2-slot [`Organ`](../crates/portia-compiler/src/ir/organ.rs) uses a reverse-biased `SwiGLU` gate ($\le -8.0 \implies \operatorname{SiLU}(g) \approx -0.0027$) that stays closed on ordinary tokens and opens only inside its calibrated hidden-state cone. When a behavior lives at a fixed decision boundary—such as refusing nonexistent packages or refuting false premises at Turn 0 (**[`portia-garak`](../crates/portia-garak/README.md)**)—you can bake those neuron pairs straight into a standard HuggingFace `.safetensors` directory via `portia-cli export-safetensors` (`< 12 MiB` streaming RAM, zero Python). Unmodified `Transformers`, `vLLM`, `MLX`, or `llama.cpp` runtimes execute the patched checkpoint with zero hooks.

---

## 2. The Single-Pen Handoff (`|ActivePen(t)| == 1`)

Multi-turn tool use mixes two fundamentally different kinds of tokens:
- **Deterministic structure and live schema facts (`0` bits of semantic choice):** Turn framing (`<|im_start|>assistant\n<think>\n[MODE:`), closing tags, portable ANSI SQL DML syntax (`164`-line [`grammars/portable_sql_dml.lark`](../grammars/portable_sql_dml.lark)), normalized `SHOW TABLES;` / `DESCRIBE <table>;` discovery commands, and which columns actually exist in `sea-schema` catalog inspection across SQLite, PostgreSQL, and MySQL (normalized to 7 canonical column types: `INTEGER`, `REAL`, `BOOLEAN`, `JSON`, `TIMESTAMP`, `BLOB`, `TEXT`). Burning neural weight capacity trying to memorize live column names or SQL punctuation is wasted work when a deterministic grammar automaton enforces them cleanly.
- **Semantic and epistemic choices (`> 0` bits):** Deciding *whether* a request calls for reading rows (`READ`), asking a clarifying question (`ASK`), mutating data (`WRITE`), or refusing (`ABSTAIN`)—and choosing *which* grammatically legal tables, joins, predicates, or natural-language explanations satisfy the user's goal.

[`RelayMachine`](../crates/portia-core/src/relay/mod.rs) enforces a compile-time typestate handoff (`|ActivePen(t)| == 1`) so only one controller writes to the token stream at any step:

| [`RelayPhase`](../crates/portia-core/src/relay/mod.rs) | Active Pen | Weight Bank ([`CartridgeBank`](../crates/portia-core/src/lib.rs)) | Grammar Spec ([`GrammarCartridgeSpec`](../crates/portia-core/src/relay/mod.rs)) | Role in Turn |
| :--- | :--- | :--- | :--- | :--- |
| **`TurnOpen` / `PostMode` / `PostPlan` Prefill** | `HarnessPen` | `OrientTrunk` $\to$ `ModePayload(m)` | Fixed framing literal | Prefills `<|im_start|>assistant\n<think>\n[MODE:`, `]\nPlan:`, and `</think>\n<sql>\n` or `</think>\n<to_user>\n` into the live cache. |
| **`ModeLabel`** | `RouterPen` | `OrientTrunk` | `LiteralSet` over legal natural BPE modes | Selects `" PROBE]"`, `" READ]"`, `" ASK]"`, `" WRITE]"`, `" RESULT]"`, or `" ABSTAIN]"` (filtered by causal `legal_modes()`). |
| **`PlanBody`** | `PayloadPen` | `Base` / `ModePlan(m)` | Single-line `Plan:` `.lark` | Generates a single-line natural-language plan on the untouched pretrain up to `\n`. |
| **`PayloadBody` (`<sql>` SQLite / Postgres / MySQL)** | `PayloadPen` | `ModePayload(Probe \| Read \| Write)` | [`portable_sql_dml.lark`](../grammars/portable_sql_dml.lark) + [`EpistemicSqlGrammarCartridge`](../crates/portia-sql/src/grammar_trie/mod.rs) | Restricts `SHOW TABLES;` / `DESCRIBE <table>;` and portable ANSI SQL DML strictly to discovered tables and columns while weights steer query semantics up to `</sql>`. |
| **`PayloadBody` (`<sql>` Rust AST)** | `PayloadPen` | `ModePayload(Probe \| Read \| Write)` | [`rust_ast_lens`](../crates/portia-nursery/src/rust_ast_lens/mod.rs) (`tree-sitter-rust` + `syn`) | Scopes inspection and `todo!("...")` hole patches to valid Rust AST expressions. |
| **`PayloadBody` (`<to_user>`)** | `PayloadPen` | `ModePayload(Ask \| Result \| Abstain)` | `Unconstrained` prose | Emits natural-language clarifications, answers, or abstentions up to `</to_user>`, detaching to `Base` on the closing tag (while `[MODE: WRITE]` suspends out-of-context before `SAVEPOINT` execution unless `--yolo` is active). |

---

## 3. All-Isometric 6-Organ `Circuit` Mechanisms in `Qwen3.5` (`0.8B` $\to$ `9B`)

`Qwen3.5` interleaves `GatedDeltaNet` linear-attention recurrent layers (`18` of `24` layers on `0.8B`/`2B`; `24` of `32` on `4B`/`9B`) with grouped-query softmax attention (`GQA`, `4:1` query-to-KV head ratio, `75%` un-rotated RoPE pass-through dimensions). Every leaf in `Portia`'s [`Circuit`](../crates/portia-compiler/src/ir/mod.rs) algebra pairs a unipolar [`Locus`](../crates/portia-compiler/src/ir/handles/mod.rs) (`0 / +θ`) or bipolar [`Axis`](../crates/portia-compiler/src/ir/handles/mod.rs) (`-θ / 0 / +θ`) trigger with one of six 2-slot isometric `SO(d)` [`Organ`](../crates/portia-compiler/src/ir/organ.rs) variants over [`SubmergedFiberFrame`](../crates/portia-compiler/src/numerics/sod.rs) (co-triggered same-layer leaves coalesce via $\mathfrak{so}(d)$ generator summation in [`lowering/coalesce.rs`](../crates/portia-compiler/src/lowering/extract/coalesce.rs)):

| # | [`Organ`](../crates/portia-compiler/src/ir/organ.rs) / Mechanism | Target Layer(s) | Rust Implementation | Verified Live Receipt |
| :- | :--- | :--- | :--- | :--- |
| **1** | **`Organ::ResidualRotation` (Unipolar `Locus` & 3-State `Axis` Forks)** | `L22` (`0.8B`/`2B`) · `L30` (`4B`/`9B`) `mlp` | [`sod.rs`](../crates/portia-compiler/src/numerics/sod.rs), [`clarabel_ternary.rs`](../crates/portia-compiler/src/solvers/swiglu/ternary.rs), [`discovery/mod.rs`](../crates/portia-compiler/src/discovery/mod.rs) | Rotates residual vectors along a [`SubmergedFiberFrame`](../crates/portia-compiler/src/numerics/sod.rs) small circle at constant L2 norm with anti-echo projection; solves **`430/430`** multilingual/SQL routes and **`60/60`** convex-midpoint `-θ / 0 / +θ` forks in `2` slots. |
| **2** | **`Organ::SubmergedPointer` (`GazePull`, `FocusHeadGates`, `AttendNaturalKeys`)** | Pre-`GQA` MLP (`GqaWindow`: `L14->L15`, `L18->L19`, `L22->L23`) | [`pointer_actuation.rs`](../crates/portia-compiler/src/ir/gqa/pointer_actuation.rs), [`gqa_bus.rs`](../crates/portia-compiler/src/discovery/gqa_bus/mod.rs) | Steers RoPE-passthrough `W_Q` queries toward [`KeySpanLocus`](../crates/portia-compiler/src/ir/handles/mod.rs) spans and opens/squelches `W_{Q,gate}` copy vs. distractor heads strictly inside $\ker(\mathbf{W}_V \cup \mathbf{W}_{U,\text{top}})$. |
| **3–4** | **`Organ::EpistemicStamp` & `Organ::EpistemicRead` (`EpistemicBus`)** | Shared [`EpistemicBus`](../crates/portia-compiler/src/ir/bus/mod.rs) (`L14->L15` / `L22->L23`) + [`phase_mmu.rs`](../crates/portia-compiler/src/phase_mmu/mod.rs) | [`epistemic_bus.rs`](../crates/portia-compiler/src/ir/bus/mod.rs), [`epistemic_codebook.rs`](../crates/portia-compiler/src/discovery/epistemic/mod.rs), [`v2_pointer_bridge.rs`](../crates/portia-sql/src/v2_pointer_bridge/mod.rs) | Stamps `W_K` provenance axes (`<schema>` vs. `<think>`) and queries biorthogonal `W_Q` projections in $\ker(\mathbf{W}_V)$; lifts unseen gibberish-schema `SUM` from **`0/40` $\to$ `39/40` (`97.5%`)** (`4.7e-7` `bf16` value bleed). |
| **5** | **`Organ::DeltaNetControl` (`DecayScrub` & `WriteShield`)** | Pre-`DeltaNet` MLP (`DeltaNetWindow`) | [`deltanet_scrub.rs`](../crates/portia-compiler/src/solvers/deltanet/scrub.rs), [`deltanet_control.rs`](../crates/portia-compiler/src/solvers/deltanet/control.rs) | Flushes/locks `in_proj_a` retention decay (`DecayScrub`) with **`0.000`** `in_proj_b` cross-talk, or shields `in_proj_b` writes (`WriteShield`) while guarding `in_proj_a` and `in_proj_z`. |
| **6** | **`Organ::ReflexGateClamp` + Prompt-Blind Grammar Cartridges** | `DownstreamMlpTarget` + `PayloadBody` (`llguidance`) | [`mlp_control.rs`](../crates/portia-compiler/src/solvers/mlp/control.rs), [`grammar_trie/`](../crates/portia-sql/src/grammar_trie/mod.rs), [`portable_sql_dml.lark`](../grammars/portable_sql_dml.lark) | Contrastive cotangent gate clamp suppresses downstream sycophantic reflex drivers (`ReflexClampAudit`), while `EpistemicSqlGrammarCartridge` enforces causal `DESCRIBE` schemas without ever receiving `user_prompt`. |

---

## 4. Why Weight Surgery Gets Easier as Models Scale (`0.8B` $\to$ `4B` $\to$ `9B`)

As hidden width $d_{\text{model}}$ grows (`1,024` on `0.8B` $\to$ `2,048` on `2B` $\to$ `2,560` on `4B` $\to$ `4,096` on `9B`), the rank of active token directions we need to avoid disturbing stays roughly constant (`~430` dimensions), so **collision-free nullspace grows super-linearly in practical routing margin**:

| Metric | `Qwen3.5-0.8B-Base` (`d = 1,024`) | `Qwen3.5-4B-Base` (`d = 2,560`) | Scaling Shift (`0.8B -> 4B`) |
| :--- | :---: | :---: | :--- |
| **Collision-Free Subspace** | `594` free dims | **`1,994` free dims** | **`3.36×` wider safe routing room** |
| **SQL Mode Routing (`288` cases)** | `288/288` (`100%`) · min margin `+0.91` | **`288/288` (`100%`)** · min margin **`+1.92`** | **`2.11×` wider worst-case margin** |
| **Multilingual Chat (`78` turns, `6` langs)** | `78/78` (`100%`) · min margin `+34.06` | **`78/78` (`100%`)** · min margin **`+82.66`** | **`2.43×` wider worst-case margin** |
| **Zero-Shot Unseen Languages (`64` turns)** | `64/64` (`100%`) · min margin `+2.11` | **`64/64` (`100%`)** · min margin **`+45.37`** | **`21.5×` jump in zero-shot margin** |

---

## 5. Compile Speed, Cartridge Footprint, & Compute Spend

- **Single Slot-Pair Solve (`Clarabel` Sparse SOCP + Orthonormal Row-Space Projection):** **`0.73 ms` (`0.8B`) to `8.7 ms` (`4B`)** per `w_up` pair on CPU with `0` gradient steps (`cargo run --release -p portia-compiler --example compiler_dyno`).
- **Full Multi-Bank Agent Bundle (`portia-cli compile`, `16` rules + `half::bf16` forward bisimulation check):** **`~50–60 seconds`** end-to-end on multi-core CPU, emitting a **`1.8–4.7 MB`** JSON cartridge manifest (or **`< 250 KB`** for a standalone 8-column `Garak` static patch).
- **Total Project GPU Spend:** **`~$100`** renting consumer GPUs on RunPod (`~$40` of which went to early unbatched activation captures before adding `logits_to_keep=1` and moving the KKT solver to Rust). Once amortized, capturing boundary activations for a full cartridge suite costs **under `$1` of GPU prefill**.
