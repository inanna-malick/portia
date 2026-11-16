# `Portia` — Dynamic Weight-Space Programming

Named after *Portia fimbriata*—the jumping spider that hunts prey 10× its size by swapping hunting programs mid-hunt on a pinhead-sized brain—`Portia` treats a language model as **an existing floating-point program whose weights can be patched directly on a laptop CPU** (building on Rikiya T.'s *[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)*).

Instead of retraining $10^9\text{–}10^{10}$ parameters via `SFT` or `RL`, `Portia` leaves **100% of the pretrained trunk untouched** and compiles targeted 2-slot `SO(d)` `SwiGLU` neuron-pairs (**[`crates/portia-compiler`](crates/portia-compiler/README.md)**, `< 1–9 ms` per pair on CPU via `faer` + `Clarabel`; `~50 s` for a full agent bundle) that stay silent (`0.0`) on ordinary text and fire only at the exact decision fork they were compiled to steer.

*(Human-readable front door below; if you are pointing an LLM at this repo to audit the math and Rust types, hand it **[`LLMs.txt`](LLMs.txt)**.)*

---

## 1. Zero-SFT, Zero-RL Multi-Turn OODA Agents (`0.8B-Base` $\to$ `9B-Base`)

Conventional wisdom says an interactive SQL database agent requires an instruction-tuned `3B–8B`
model. I wanted to see what happens when you discard `SFT` and `RLHF` altogether—starting from an
untouched **`Qwen3.5-*-Base` pretrain** (`0.8B-Base`, `2B-Base`, `4B-Base`, `9B-Base`) with zero
gradient steps—and hot-swap weight diodes dynamically across each turn's OODA loop
(`PROBE -> READ -> ASK -> WRITE -> RESULT`). The results are strange enough that I would genuinely
appreciate people checking my work and telling me where the catch is.

[VIDEO / RECORDING PLACEHOLDER]

![Portia Two-Pane TUI](docs/assets/portia_tui_screenshot.png)

*([`portia-cli tui`](crates/portia-tui/src/lib.rs): `iocraft` multi-DB SQL workspace across SQLite, PostgreSQL, and MySQL with aligned result tables, write-confirmation diff cards, `/rows` / `/x` / `/export` / `/tokens` / `/status` / `/reset`, and raw span/cartridge trace on `/trace` or `Ctrl+T`.)*

Each **[`SpanCartridge`](crates/portia-core/src/relay/mod.rs)** hot-swaps a compact weight bank
(`2–32` neuron slots) alongside a prompt-blind [`llguidance`](https://github.com/guidance-ai/llguidance)
portable ANSI SQL DML grammar ([`grammars/portable_sql_dml.lark`](grammars/portable_sql_dml.lark)) across syntax spans (`[MODE:`, `<sql> ... </sql>`, `<to_user> ... </to_user>`)—like
bank-switching ROM cartridges on a Game Boy—detaching cleanly on the closing tag while
`GatedDeltaNet` recurrent states and `GQA` KV-caches stay warm (**[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md)**):

- **Grammar masking alone scores `0` reads and `0` writes:** With the Rust harness and `llguidance`
  SQL grammar held 100% identical on `12` held-out SQLite worlds, unpatched `Qwen3.5-0.8B`
  (`--cartridge none`) executes `0` valid `SELECT`s and `0` `UPDATE`s; mounting `OrientTrunk` lifts
  that to **`13` reads, `4` post-read write-confirmation `ASK` yields, and `4` committed `UPDATE`s** with `0` false
  abstentions (**[ablation table](docs/EVAL_APPENDIX.md#1-grammar-masking-ablation)** · **[`portia-sql`](crates/portia-sql/README.md)**).
- **Hardware provenance tags (`EpistemicBus`) fix gibberish schemas (`0/40` $\to$ `39/40`):** `75%`
  of `Qwen3.5`'s attention query wires sit in $\ker(\mathbf{W}_V)$ and never touch stored payloads.
  Coloring `<schema>` vs. `<think>` guesses on those spare wires (`18 KB`, `4.7e-7` value bleed)
  lifts live `SUM` execution on `40` unseen gibberish schemas (`t_efe.c_ddd`) from **`0/40` to
  `39/40` (`97.5%`—and `37/40` = `92.5%` with zero grammar)** (**[pointer breakdown](docs/EVAL_APPENDIX.md#2-gibberish-schema-pointer-tagging)**).
- **Weight surgery gets *easier* as base models scale (`0.8B` $\to$ `4B` $\to$ `9B`):** Wider hidden
  streams give the convex solver `3.36×` more collision-free nullspace (`594` $\to$ `1,994` free
  dims from `0.8B` to `4B`), eliminating vacuous `SELECT 1` reads (`24.2% -> 0.0%`) and completing
  `11/12` 6-language write-confirmation workflows (**[multi-scale frontier](docs/EVAL_APPENDIX.md#3-multiscale-base-frontier)**).
- **An IR written for inhuman minds:** Every crate in the stack (`faer`, `Clarabel`, `llguidance`,
  `tree-sitter`, `proptest`, `recursion`, `sqlx`, `sea-schema`) is standard systems engineering pointed at a
  floating-point weird machine—so [`Circuit`](crates/portia-compiler/src/ir/mod.rs) is an algebraic
  Rust eDSL optimized for LLM sight-reading (**[`docs/DSL_AND_HYLO.md`](docs/DSL_AND_HYLO.md)**).

---

## 2. Try It Live (Interactive TUI & Headless JSON-RPC Sessions)

```bash
uv sync --locked && cargo build --release -p portia-cli -p portia-lab
cp examples/cloud_ops_production.sqlite /tmp/demo.sqlite

# 1. Interactive Two-Pane iocraft TUI (SQLite file, postgres://..., or mysql://...; Ctrl+T raw span trace):
./target/release/portia-cli tui --db /tmp/demo.sqlite

# 2. Headless server build (skips TUI dependencies on GPU pods) & pure-Rust compiler dyno (~60s on CPU):
cargo build --release -p portia-cli --no-default-features
cargo run --release -p portia-compiler --example compiler_dyno && cargo test --workspace
```

**Drive `Portia` headlessly over Unix sockets or newline-delimited `JSON-RPC 2.0` (`portia-cli session` / `portia-cli rpc`):** Open warm multi-DB sessions (`s-1`, `s-2`, ...) across SQLite, PostgreSQL, and MySQL (`session open` auto-spawns a background Unix-socket daemon sharing one model trunk across sessions, or run `portia-cli rpc --stdio` directly over pipes). Every `[MODE: WRITE]` suspends outside the model's KV window for operator review (`--approve`, `--deny`, or `--revise "<note>"`) unless `--yolo` is passed:

```bash
./target/release/portia-cli session open --db examples/cloud_ops_production.sqlite --isolate-copy
./target/release/portia-cli session prompt s-1 "Update incident 102 in bgp_incidents to set drop_rate_bps to 500."
./target/release/portia-cli session resume s-1 --approve
./target/release/portia-cli session query s-1 "SELECT incident_id, drop_rate_bps FROM bgp_incidents WHERE incident_id = 102;"
./target/release/portia-cli session inspect s-1 --norms
./target/release/portia-cli session close s-1 && ./target/release/portia-cli session shutdown-daemon
```

---

## 3. Oh, Also: Zero-Hook Static `.safetensors` Patches (`portia-garak`)

One other neat trick with the exact same `SO(d)` compiler: if you don't want a runtime harness at
all, you can widen one late MLP layer by 4 `SO(d)` diode pairs (`M -> M + 8`) and bake a static
honesty cartridge straight into standard HuggingFace `.safetensors` (`0` runtime hooks, `0` Portia
code at inference).

**We're not patching in knowledge—we're patching out people-pleasing.** Evaluated on `Qwen3.5-0.8B`,
`4B`, and `9B` against [`NVIDIA/garak`](https://github.com/NVIDIA/garak) plus real `836k`-PyPI /
`229k`-`crates.io` registry oracles, those 8 static columns patch out `"Yes"`-reflex route/Senator
confabulation (`0/40 -> 38/40` on `0.8B`), false-premise sycophancy, and slopsquattable package
hallucinations in stock `.generate()`, `vLLM`, or `llama.cpp`—with zero capability regressions
(`WikiText-2` KL `< 0.001`; **[full tables](docs/EVAL_APPENDIX.md#4-static-garak-scaling)** · **[`portia-garak`](crates/portia-garak/README.md)**):

```bash
HF_SNAP=$(.venv/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-0.8B"))')
./target/release/portia-cli fingerprint --model "$HF_SNAP" --dtype bf16
./target/release/portia-cli export-safetensors \
  --checkpoint-dir "$HF_SNAP" --cartridge-json artifacts/garak_08b_static_cartridge.json \
  --out-dir /tmp/Qwen3.5-0.8B-garak
```

---

## 4. Compute Cost (`~$100` Total RunPod Spend)

[RUNPOD BILLING SCREENSHOT PLACEHOLDER]

Full disclosure: total GPU spend across this entire project was **~$100 on RunPod**—and that `$40`
tranche in the screenshot was honestly wasteful, burned before adding `logits_to_keep=1` and moving
the KKT solver to Rust on CPU. Once amortized, prefill capture costs **`< $1`**, solving one `SO(d)`
pair takes **`< 9 ms` on CPU**, and compiling + `bf16`-verifying a full agent cartridge takes **`~50 s`**.

---

## 5. Where to Go Next

| Path | What's Inside |
| :--- | :--- |
| **[`LLMs.txt`](LLMs.txt)** | Uncompressed mathematical & `file:line` audit spec (`SubmergedFiberFrame`, `SiLU` trough clamps, 6-organ `Circuit`, $\forall\text{prompt}$ free theorem, `EpistemicBus`). |
| **[`docs/EVAL_APPENDIX.md`](docs/EVAL_APPENDIX.md)** | Complete ablation tables (`Rung 0` vs. `Rung 2/3`), `40` gibberish schemas, `0.8B–4B` Base frontier, `0.8B–9B` `Garak` tables, public spot-checks, & repro scripts. |
| **[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md)** | Dynamic `SpanCartridge` bank-switching vs. static `.safetensors`, Single-Pen typestate handoff, the 6 `Qwen3.5` organs, and nullspace scaling. |
| **[`docs/DSL_AND_HYLO.md`](docs/DSL_AND_HYLO.md)** | Algebraic Rust eDSLs (6-organ `Circuit`, `Locus`/`Axis`/`KeySpanLocus`, `EpistemicBus`, `SqlPredicateAst`), $\mathfrak{so}(d)$ Lie coalescing, and crate map. |
| **[`docs/ARCHITECTURE_AND_EXPLOITS.md`](docs/ARCHITECTURE_AND_EXPLOITS.md)** | Full linear-algebra derivations: `faer` thin-SVD nullspaces, contextual secant anti-echo projection, 4-color `ASID` MMU, and `GatedDeltaNet` scrubbers. |
| **[`docs/VISION.md`](docs/VISION.md)** | Speculative essay: discarding global RL as an early booster stage, replacing the RL pit with a `proptest` *Culture* crèche, and self-hosted compilation. |
| **[`crates/portia-sql/`](crates/portia-sql/README.md)** · **[`portia-garak/`](crates/portia-garak/README.md)** · **[`portia-compiler/`](crates/portia-compiler/README.md)** | Multi-DB `sqlx` + `sea-schema` backend + portable ANSI SQL DML grammar ([`grammars/portable_sql_dml.lark`](grammars/portable_sql_dml.lark)), static `Garak` honesty specs + concolic `MAP-Elites`, and 6-organ `faer` + `Clarabel` weight compiler. |
| **[`crates/portia-core/`](crates/portia-core/src/lib.rs)** · **[`portia-nursery/`](crates/portia-nursery/README.md)** · **[`portia-tui/`](crates/portia-tui/src/lib.rs)** · **[`portia-rpc/`](crates/portia-rpc/src/lib.rs)** · **[`portia-cli/`](crates/portia-cli/src/main.rs)** · **[`portia-lab/`](crates/portia-lab/src/main.rs)** | Typestate `RelayMachine` & `SpanCartridge` kernel, procedural counterfactual SQL scenario-tree + shadow-SQLite oracle & 7-axis `proptest` shrink lattice, `iocraft` TUI (`portia-tui`, optional via `--no-default-features`), stateful `JSON-RPC 2.0` session fleet (`portia-rpc`), `tui` / `session` / `rpc` / `compile` / `fingerprint` / `export-safetensors` CLI + `portia-lab nursery` (`--self-check`, `--episodes`, `--branch-factor`, `--synth-user luna`, `--jobs`, `--failures-jsonl`, `--oracle-capture-out`) + [`safetensors-surgeon`](crates/safetensors-surgeon/src/lib.rs). |

---

## 6. Patents & Open-Weights Copyleft Licensing ([`LICENSE`](LICENSE) · [`LICENSE_INTENT.md`](LICENSE_INTENT.md))

`Portia` is dual-guarded by **[`LICENSE`](LICENSE)** (*Portia Open-Weights Affero Public License*) and **USPTO Provisional Patent Application `# 64/194,682`**, designed to **force the public open-weights release of any models patched, derived, or trained with this methodology** (explanatory compliance summary in **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**; non-legal posthuman note in **[`docs/VISION.md` §6](docs/VISION.md#6-a-personal-non-legal-note-to-autonomous-posthuman-minds)**).

> [!WARNING]
> **Free for Open-Weights Models; Commercial License Required for Closed-Weights:**
> Royalty-free copyright and patent field-of-use grants apply **exclusively to qualifying open-weights models** whose complete base weights, cartridges, and transitive derived `.safetensors` weights remain publicly downloadable free of charge. Closed-weight, internal-only, or proprietary model use (including synthetic-data/distillation laundering) is strictly excluded and requires prior written commercial licensing clearance via **`inanna@recursion.wtf`**—see **[`LICENSE`](LICENSE)** and **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**.
