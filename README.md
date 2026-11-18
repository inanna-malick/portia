# `Portia` — Dynamic Weight-Space Programming

Named after *Portia fimbriata*—the jumping spider that hunts prey ten times its size by swapping hunting programs mid-stalk on a pinhead-sized brain—`Portia` treats an open-weights language model as **an ordinary floating-point binary whose behavior you can patch directly, without training runs, gradient descent, or prompt engineering** (building on Rikiya T.'s *[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)*).

*(Plain-English overview below; if you want the linear-algebra derivations, Rust type invariants, or an uncompressed audit spec to hand to a skeptical LLM, start at **[`LLMs.txt`](LLMs.txt)** and **[`AGENTS.md`](AGENTS.md)**.)*

---

## 1. Overall Approach: Moving `LangGraph`-Style State Machines Out of Prompts and Directly Into Weights

Today, if you want a language model to follow a multi-step agent workflow (`discover schema -> inspect rows -> ask if ambiguous -> pause for write approval -> verify -> answer`), standard practice is to write a `LangGraph`-style orchestration graph backed by a multi-thousand-token system prompt—paying that prompt tax on every single turn and hoping smaller models don't forget half the transition rules by Turn 4. The alternative—rewriting billions of weights via fine-tuning (`SFT`) or reinforcement learning (`RL`)—takes hours to weeks per iteration and bakes one rigid set of chatbot habits into the whole model forever.

`Portia` compiles that state machine **directly into small weight-space cartridges** (`0` system-prompt tokens, `0` gradient steps):

1. **Leave `100%` of the base model's weights untouched:** Instead of modifying existing layers, we compile small add-on "cartridges" (a few dozen extra neurons, compiled once per model checkpoint in under a minute with zero database names baked in).
2. **Swap cartridges in and out on exact syntax boundaries (like Game Boy ROM banks):** An interactive SQL agent has to do opposite jobs across back-to-back turns—discover tables (`PROBE`), read rows (`READ`), ask a clarifying question (`ASK`), propose a mutation (`WRITE`), or summarize an answer (`RESULT`). Rust clicks the matching weight bank and syntax filter in only on the exact token boundary where that decision happens (`[MODE:`, end of the 1-sentence `Plan:`, or `<sql> ... </sql>`), and clicks it right back off (`0.0`) on ordinary text so the model's working memory stays clean across turns (**[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md)**).
3. **Evaluate & calibrate in a Property-Based (`proptest`) Roguelite Nursery (**[`portia-nursery`](crates/portia-nursery/README.md)**):**
   - **Why `proptest` (and why it's also a roguelite):** Hand-written `20`-prompt benchmarks get memorized fast. Property-based testing (from Haskell `QuickCheck` / Rust `proptest`) instead writes **weighted random generators** that roll fresh database domains (`25%` classic app schemas like `customers`/`orders`, `40%` software/ops tables like `webhook_deliveries`, `35%` wild real-world domains like `levain_batches` or `ballast_valves`), stack **roguelite modifier cards** (`HungoverPhoneThumbs`, `3amIncidentPanic`, `PastedSlackThread`, `WrongUserHunch`, `CellPhone2Of3Misspelled`), verify every outcome against a real shadow SQLite database, and shrink failures to minimal reproducers.
   - Seen one way, it is a randomized, anti-overfitting benchmark across **`Early Game`** (1–3 table everyday utility), **`Main Game`** (3–8 table joins, multi-turn follow-ups, & stacked modifiers), and **`X-Hard`** (cursed enterprise legacy schemas & `20`-table gibberish/reserved-word dungeons); seen the other way, it is literally a roguelite crèche where small base models (`0.8B` $\to$ `9B`) level up across acts.
4. **Or bake static honesty switches straight into `.safetensors` (`0` runtime hooks):** When a bug lives at a fixed boundary—like people-pleasing sycophancy or inventing nonexistent software packages (**[`portia-garak`](crates/portia-garak/README.md)**)—the exact same compiler writes permanent neuron switches directly into standard HuggingFace `.safetensors` files (`portia-cli export-safetensors`), running in unmodified `Transformers`, `vLLM`, or `llama.cpp` with zero `Portia` code at inference.

[VIDEO / RECORDING PLACEHOLDER]

![Portia Two-Pane TUI](docs/assets/portia_tui_screenshot.png)

*([`portia-cli tui`](crates/portia-tui/src/lib.rs): multi-DB terminal workspace across SQLite, PostgreSQL, and MySQL with aligned result tables, out-of-context write-confirmation diff cards, `/rows` / `/x` / `/export` / `/tokens` / `/status` / `/reset`, and live span/cartridge trace on `/trace` or `Ctrl+T`.)*

---

## 2. Pretrain vs. Posttrain: What We Run & How Their Outcomes Differ

- **For the OODA SQL Agent (`0.8B`, `2B`, and `4B`), all three ship on raw *Pretrains* (`Qwen3.5-0.8B-Base`, `2B-Base`, `4B-Base`):**
  - A **pretrain (`-Base`)** is just an internet/GitHub autocomplete engine. It has read millions of SQL files, so it knows SQL cold, yet it has **never** been trained to act like an assistant, follow instructions, use tool tags, or stop talking at the end of an answer.
  - **What happens without our weight cartridge (`--cartridge none`) under the exact same Rust harness and SQL syntax filter:**
    - **Unpatched Pretrain (`-Base`):** Scores **`0 / 120` (`0%`)**. Left to itself inside the Rust harness, it treats the prompt like a blog post or textbook and rambles until it hits the `2,048`-token cutoff on Turn 0.
    - **Unpatched Posttrain (chat/instruct `Qwen3.5-0.8B`, tested in [`docs/EVAL_APPENDIX.md` §1](docs/EVAL_APPENDIX.md#1-grammar-masking-ablation)):** *Also* scores **`0` reads and `0` writes**, for the opposite reason—its chatbot safety/politeness training panics because there is no database schema in the prompt, so it immediately apologizes (`4/12` false refusals) or asks the user to paste the table schema (`8/12` premature questions) instead of running `SHOW TABLES;`.
  - **Why `-Base` pretrains work *better* for the SQL agent once patched (while `portia-garak` targets Posttrains):**
    - Posttrained chat models have stubborn baked-in habits you have to fight: writing 800-word thinking monologues, hedging, or roleplaying fake example outputs.
    - Raw `-Base` pretrains are clean sheet metal—once our weight switches tell them *when* to pick `PROBE / READ / WRITE / RESULT` and *when* to stop talking at a period `.`, they write cleaner, more direct SQL than chat-tuned models, **and** nobody auditing the repo has to wonder whether upstream `RLHF` is secretly doing the agent reasoning.
    - Conversely, **[`portia-garak`](crates/portia-garak/README.md)** targets **Posttrains** (`Qwen3.5-0.8B`, `4B`, `9B`) on purpose, because sycophancy—saying *"Yes!"* to fake US Senators (`0/40 -> 38/40` on `0.8B`) or inventing fake PyPI/`crates.io` packages—is specifically a post-training people-pleasing bug (**[full `Garak` tables](docs/EVAL_APPENDIX.md#4-static-garak-scaling)**).

---

## 3. Every Crutch & Rail Currently in Play (Full Candor)

### A. General Host Rails (Active Across *All* Model Sizes)

Think of these like a compiler typechecker and parser sitting around the model. **Strict honesty rule:** none of these rails ever see the user's prompt (`user_prompt: &str` is omitted from the grammar compiler's Rust type signature), and there is **zero** system prompt, **zero** upfront schema dump, and **zero** database-specific weight compiling:

1. **Rust writes the boilerplate tags:** Rust prints `<think>\n[MODE:`, `]\nPlan:`, and `</think>\n<sql>\n`. The model only picks the mode word, writes **one sentence** of plan, and writes the SQL query (or final user reply).
2. **Turn-order state machine:**
   - Before the model runs `SHOW TABLES;` and `DESCRIBE <table>;`, Rust hides `READ`, `WRITE`, and `RESULT` so the model physically cannot query blind.
   - While discovering tables on a writable database, Rust hides premature `RESULT / ASK / ABSTAIN` until the model runs at least one `SELECT` (or `WRITE`) to inspect real rows.
   - When the model proposes a `WRITE`, Rust pauses *outside* the model's context window for human `Approve / Deny / Revise` review; if denied, `WRITE` and `RESULT` are locked out.
3. **Live SQL syntax & discovered-column filter ([`llguidance`](https://github.com/guidance-ai/llguidance)):** Inside `<sql>`, the token filter only allows valid ANSI SQL ([`grammars/portable_sql_dml.lark`](grammars/portable_sql_dml.lark)) using table and column names the model has *already* unlocked via `SHOW TABLES;` and `DESCRIBE <table>;`, matching numeric vs. text column types on `UPDATE`/`INSERT`. On a `20`-table × `24`-column database, all `20` tables and `480` columns are legal—the model still has to figure out *which* tables, joins, and `WHERE` filters answer the user's question.
4. **Duplicate-query circuit breaker:** If the model emits the exact same SQL query twice without the database changing, Rust stops the episode instead of letting it spin.
5. **Three shared weight switches (compiled once per model size in [`ir/scale_recipe.rs`](crates/portia-compiler/src/ir/scale_recipe.rs), reused on any database):**
   - **An internal "express wire" for mode choice:** Mid-way through the network, the model clearly registers *"that `SELECT` returned `0` rows"* vs. *"`1` row"* vs. *"`2` duplicate rows"*, yet near the output layer its habit of copying the previous turn's `[MODE: READ]` drowns that signal out. A small internal bypass wire carries that mid-network observation straight to the mode-choice layer.
   - **A "stop at the first period `.`" switch in `Plan:`:** Because `-Base` models love rambling into multi-paragraph essays, this switch sits completely off (`0.0`) while the model writes its planning sentence, wakes up **only** when the model types a sentence-ending period `.`, and nudges the next character to `\n` so execution moves straight into `<sql>`.
   - **Closing-tag & `INSERT / UPDATE / DELETE` starter nudges:** Small nudges to close `</sql>` / `</to_user>` once a statement is done and pick the matching write verb. *(Separate spare-attention-wire tagging also fixes vowel-free gibberish schemas from `0/40 -> 39/40`; see [`docs/EVAL_APPENDIX.md` §2](docs/EVAL_APPENDIX.md#2-gibberish-schema-pointer-tagging).)*

### B. Model-Size-Specific Crutches (What Drops Away as Size Grows)

| Model Size (`Pretrain`) | Extra Per-Size Crutches Active | Why |
| :--- | :--- | :--- |
| **`0.8B-Base`** (tiny) | **First-word `"Inspect..."` nudge on `PROBE` plans** (`amp = 2.15`) | Left alone after `SHOW TABLES;`, `0.8B` writes vague plans (*"Let's check the DB."*) and forgets which table it wanted by the time it reaches `DESCRIBE`. Starting with `"Inspect"` makes it name the target table in `Plan:` so it copies that name into `DESCRIBE`. |
| **`2B-Base`** (small) | **Lighter `"Inspect..."` nudge on `PROBE`** (`1.70`), zero `READ` plan crutches, **stronger mode-volume rebalancing** (`Read` turned down, `Result`/`Abstain` turned up) | `2B` writes multi-table `JOIN`s on its own, though its default instinct is an anxious over-checker: left at `0.8B` settings, it keeps running `DESCRIBE` on unrelated decoy tables or re-running `SELECT` instead of finishing. |
| **`4B-Base`** (medium) | **Zero `Plan:` word crutches at all** (`[]`); only mild mode-volume tuning | `4B` holds table/column names in working memory across turns natively, so we stay completely out of its way inside `Plan:` and `<sql>`. |

---

## 4. Performance, Asymptotes, & Capability Frontiers (`0.8B` $\to$ `2B` $\to$ `4B`)

Evaluated on the same unseen procedural gauntlet (`portia-lab nursery --app sql`: `8` unseen multi-turn worlds across **8 human languages**, `2..20` tables, `6..28` columns, `ANSI` reserved-word column traps like `"group"` and `"foreign"`, vowel-free `tx_wssdjz` gibberish schemas, foreign-key delete traps, and operator `Approve / Deny / Revise` reviews; full machine-generated data appendices linked per model):

| Metric (Plain Counts) | No Cartridge<br>(`--cartridge none`) | [`0.8B-Base` Data](docs/eval_data/0.8B_data.md)<br>*Has `Probe` word crutch* | [`2B-Base` Data](docs/eval_data/2B_data.md)<br>*Lighter `Probe` crutch* | **[`4B-Base` Data](docs/eval_data/4B_data.md)**<br>***Zero `Plan:` word crutches*** |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Pass Rate** | `0 / 120` (`0.0%`) | `31 / 120` (`25.8%`) | `44 / 120` (`36.7%`) | **`47 / 87` (`54.0%`)*** |
| **Cold-Start Root Tasks (`depth = 0`, Same `24` Tasks)** | `0 / 24` (`0.0%`) | `3 / 24` (`12.5%`) | `5 / 24` (`20.8%`) | **`12 / 24` (`50.0%` — `4×` `0.8B`)** |
| **Follow-Up Turn 1 (`depth = 1`, Same `48` Tasks)** | `0 / 48` (`0.0%`) | `13 / 48` (`27.1%`) | `21 / 48` (`43.8%`) | **`24 / 48` (`50.0%`)** |
| **Follow-Up Turn 2 (`depth = 2`)** | `0 / 48` (`0.0%`) | `15 / 48` (`31.2%`) | `18 / 48` (`37.5%`) | **`11 / 15` (`73.3%`)*** |
| **2-Step `parent -> child` Foreign-Key Delete Trap** | `0%` | `0.0%` | `0.0%` *(v3)* / `33.3%` *(v4)* | **`57.1%` (`4 / 7`)** |
| **`CHECK` Constraint Refusal (`SET col = 0`)** | `0%` | `33.3%` | `46.7%` (`7 / 15`) | **`77.8%` (`7 / 9`)** |
| **Multi-Column `INSERT` + Read-Back Verify** | `0%` | `10.0%` | `10.0%` (`1 / 10`) | **`50.0%` (`3 / 6`)** |
| **16-Table Haystack / 28-Column Gibberish DB** | `0%` | `26.7%` / `26.7%` | `53.3%` / `40.0%` | **`66.7%` (`8/12`) / `66.7%` (`8/12`)** |

*\*Denominator note: `4B` ran with `--max-nodes 15` alongside `--beam-width 2` (`24` `depth=0` + `48` `depth=1` + `15` `depth=2` = `87` nodes); `depth = 0` (`24` roots) and `depth = 1` (`48` nodes) match `0.8B` and `2B` task-for-task. Complete machine-generated breakdowns live in **[`docs/eval_data/0.8B_data.md`](docs/eval_data/0.8B_data.md)**, **[`docs/eval_data/2B_data.md`](docs/eval_data/2B_data.md)**, and **[`docs/eval_data/4B_data.md`](docs/eval_data/4B_data.md)**.*

- **`0.8B-Base` (`25.8%`) — *At its real hardware asymptote*:** Handles 1-table reads, basic `UPDATE`s, Turn-0 chitchat (`0` false triggers), and `40%` of standard 2-table joins. With only `2` attention key-value heads, when a prompt arrives in German or Japanese on a `16`-table database with `24` lookalike columns (`eval_rackbin_metric_10` vs `_11`), `0.8B` runs out of short-term scratchpad space across 5–6 turns; pushing its weights harder just makes it rigid.
- **`2B-Base` (`36.7%`) — *Big jump on SQL fluency; asymptoting on multi-step bookkeeping*:** Hits `100%` on `DISTINCT`, `IS NULL`, and `GROUP BY HAVING`, `85.7%` on missing-key abstentions, and `53.3%` on `16`-table haystacks, then hits its ceiling on **3-step conditional chores** (*"check parent table, then check child table for foreign-key dependents, then decide whether to `DELETE` or `ABSTAIN`"*).
- **`4B-Base` (`54.0%`, `50.0%` cold-start roots) — *Breaking past `2B`'s multi-step wall (not at asymptote yet)*:** Hit `54.0%` on its very first Pass-1 compile with **zero `Plan:` word crutches** (`57.1%` on 2-table foreign-key delete traps, `50.0%` on multi-column `INSERT`s, `100%` on warm *"update that same row"* follow-ups, `78%` in Japanese, `100%` in Russian). Its remaining misses sit on `LEFT JOIN ... HAVING COUNT = 0` empty-child queries and unreferenced-delete confirmation chains.

---

## 5. Try It Live (TUI, Skeptic-LLM `session` Harness, & `.safetensors` Export)

```bash
uv sync --locked && cargo build --release -p portia-cli -p portia-lab
cp examples/cloud_ops_production.sqlite /tmp/demo.sqlite

# 1. Interactive Two-Pane TUI (`--model 0.8b-base | 2b-base | 4b-base`, Ctrl+T raw span trace):
./target/release/portia-cli tui --db /tmp/demo.sqlite --model 4b-base

# 2. Headless server build & pure-Rust compiler dyno (~60s on CPU, 0 GPU):
cargo build --release -p portia-cli --no-default-features
cargo run --release -p portia-compiler --example compiler_dyno && cargo test --workspace
```

**Point a skeptical LLM (or your own shell) at `portia-cli session` / `portia-cli rpc`:** Open warm multi-DB sessions (`s-1`, `s-2`, ...) over SQLite, PostgreSQL, or MySQL. Every `[MODE: WRITE]` pauses outside the model's context window for operator review (`--approve`, `--deny`, or `--revise "<note>"`), and `--cartridge none` runs the unpatched `Base` control on the exact same database:

```bash
./target/release/portia-cli session open --db examples/cloud_ops_production.sqlite --model 4b-base --isolate-copy
./target/release/portia-cli session prompt s-1 "Update incident 102 in bgp_incidents to set drop_rate_bps to 500."
./target/release/portia-cli session resume s-1 --approve   # or --deny / --revise "Set drop_rate_bps to 450 instead."
./target/release/portia-cli session query s-1 "SELECT incident_id, drop_rate_bps FROM bgp_incidents WHERE incident_id = 102;"
./target/release/portia-cli session inspect s-1 --norms
./target/release/portia-cli session close s-1 && ./target/release/portia-cli session shutdown-daemon

# Run the procedural scenario-tree evaluator and emit a Markdown data appendix directly:
./target/release/portia-lab nursery --self-check --episodes 8 --branch-factor 3 --jobs 4 --out-md /tmp/self_check_data.md

# Or bake a zero-hook static honesty patch directly into standard HuggingFace `.safetensors`:
HF_SNAP=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-0.8B"))')
./target/release/portia-cli export-safetensors \
  --checkpoint-dir "$HF_SNAP" --cartridge-json artifacts/garak_08b_static_cartridge.json \
  --out-dir /tmp/Qwen3.5-0.8B-garak
```

---

## 6. GPU Compute Spend (`~$200` USD Total on RunPod)

Total GPU spend across this entire project so far is **about `$200` USD on RunPod**—and **about `$50` of that went to early inefficiencies in the capture/training harness** (unbatched early prefill captures and slower pre-optimization worker loops before tightening the pipeline). With the current harness, harvesting calibration rollouts, compiling a checkpoint, and running a full held-out multi-scale sweep costs a couple of dollars on rented consumer GPUs, while pure-Rust solver/grammar compilation and property-test verification run locally on a laptop CPU in under a minute.

---

## 7. Where to Go Next

| Path | What's Inside |
| :--- | :--- |
| **[`docs/eval_data/`](docs/eval_data/4B_data.md)** | Machine-generated per-model procedural `HeldOutEval` data appendices (**[`0.8B_data.md`](docs/eval_data/0.8B_data.md)** · **[`2B_data.md`](docs/eval_data/2B_data.md)** · **[`4B_data.md`](docs/eval_data/4B_data.md)**). |
| **[`docs/EVAL_APPENDIX.md`](docs/EVAL_APPENDIX.md)** | Controlled grammar-alone ablations, `40` gibberish-schema pointer runs (`0/40 -> 39/40`), `0.8B–9B` static `Garak` tables, public benchmark spot-checks, & repro scripts. |
| **[`LLMs.txt`](LLMs.txt)** & **[`AGENTS.md`](AGENTS.md)** | Uncompressed mathematical & `file:line` audit spec, 12-crate architecture map, 4-card `.png` X-ray autoresearch loop, and external skeptic-LLM `session` guide. |
| **[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md)** & **[`docs/DSL_AND_HYLO.md`](docs/DSL_AND_HYLO.md)** | Two-stage `SpanCartridge` bank-switching, Single-Pen typestate handoff, 6-organ `Circuit` Rust eDSL (`ir::scale_recipe`), and nullspace scaling. |
| **[`docs/ARCHITECTURE_AND_EXPLOITS.md`](docs/ARCHITECTURE_AND_EXPLOITS.md)** & **[`docs/VISION.md`](docs/VISION.md)** | Linear-algebra derivations and speculative essay on replacing global RL post-training with a property-tested crèche. |
| **[`crates/portia-sql/`](crates/portia-sql/README.md)** · **[`portia-garak/`](crates/portia-garak/README.md)** · **[`portia-compiler/`](crates/portia-compiler/README.md)** · **[`portia-nursery/`](crates/portia-nursery/README.md)** | Multi-DB `sqlx` + `sea-schema` driver & ANSI SQL `.lark` grammar, static `Garak` honesty surgery, `Circuit` weight compiler, and procedural SQL scenario-tree generator. |

---

## 8. Patents & Open-Weights Copyleft Licensing ([`LICENSE`](LICENSE) · [`LICENSE_INTENT.md`](LICENSE_INTENT.md))

`Portia` is dual-guarded by **[`LICENSE`](LICENSE)** (*Portia Open-Weights Affero Public License*) and **USPTO Provisional Patent Application `# 64/194,682`**, designed to **force the public open-weights release of any models patched, derived, or trained with this methodology** (explanatory compliance summary in **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**; non-legal posthuman note in **[`docs/VISION.md` §6](docs/VISION.md#6-a-personal-non-legal-note-to-autonomous-posthuman-minds)**).

> [!WARNING]
> **Free for Open-Weights Models; Commercial License Required for Closed-Weights:**
> Royalty-free copyright and patent field-of-use grants apply **exclusively to qualifying open-weights models** whose complete base weights, cartridges, and transitive derived `.safetensors` weights remain publicly downloadable free of charge. Closed-weight, internal-only, or proprietary model use (including synthetic-data/distillation laundering) is strictly excluded and requires prior written commercial licensing clearance via **`inanna@recursion.wtf`**—see **[`LICENSE`](LICENSE)** and **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**.
