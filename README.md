# Portia turns raw pretrained models into stateful SQL agents

Portia compiles database policies into small weight patches for the Qwen3.5 base models (0.8B, 2B, 4B and 9B). These checkpoints learn to complete text during pretraining. Portia adds the ability to take turns with a database and its operator, with zero instruction tuning, zero supervised fine-tuning, zero reinforcement learning and no system prompt.

Suppose an operator asks to update an incident. The model starts with the request alone. It can list tables, inspect their columns and read matching rows. If several rows match, it can ask which one the operator meant. A proposed write pauses for approval by default. After a commit the model can read back the row and return a structured answer. It can also abstain when a write would be unsafe.

A final answer on the model wire carries both data and a short explanation. For example, a successful read-back could end like this.

```xml
<result>
{"rows":[{"incident_id":102,"drop_rate_bps":500}],"summary":"Incident 102 now has a drop rate of 500 bps."}
</result>
```

## Try a session

From the repository root, install the worker dependencies and build the Rust clients. Live sessions use the Python model worker and a matching checkpoint. The CPU self-check exercises the procedural SQL oracle.

```sh
uv sync --locked
nix-shell --run "CARGO_BUILD_JOBS=2 cargo build --release -p portia-cli -p portia-lab"
./target/release/portia-lab nursery --app sql --act development --self-check
./target/release/portia-cli session open --db examples/bgp_incidents.sqlite --model 2b-base --isolate-copy
```

Use the session ID returned by `open` in the commands below. The example assumes `s-1`. If the session pauses with a proposed write, inspect it before approving. The final query checks the isolated database directly.

```sh
./target/release/portia-cli session prompt s-1 "Set drop_rate_bps to 500 for incident 102."
./target/release/portia-cli session resume s-1 --approve
./target/release/portia-cli session query s-1 "SELECT incident_id, drop_rate_bps FROM bgp_incidents WHERE incident_id = 102;"
./target/release/portia-cli session close s-1
```

For a read-only interactive session, run `./target/release/portia-cli tui --db examples/bgp_incidents.sqlite --model 2b-base --read-only`. The CLI flag `--cartridge none` selects the unpatched model.

![Terminal interface with database results and a write review](docs/assets/portia_tui_screenshot.png)

## SQL scenario banks

The standard portfolio contains twelve independent SQLite worlds in each of six families. Each world has three turns. The English colleague, English subagent and multilingual colleague banks share the same 72 databases, requests' intended meanings, evidence obligations, and consent decisions. Each multilingual world uses one language across all three turns. French, Japanese, Spanish, German, Russian, Chinese and Indonesian each appear in one or two worlds per family.

| Portfolio | Colleague | Subagent |
| --- | --- | --- |
| Standard English, 216 rooms | [English colleague](artifacts/nursery_bank/eval_standard_216n.json) | [English subagent](artifacts/nursery_bank/eval_standard_subagent_216n.json) |
| Standard multilingual, 216 rooms | [Multilingual colleague](artifacts/nursery_bank/eval_multilingual_colleague_216n.json) | |
| Transfer, 36 rooms on Chinook and Sakila | [Transfer colleague](artifacts/nursery_bank/eval_transfer_colleague_36n.json) | [Transfer subagent](artifacts/nursery_bank/eval_transfer_subagent_36n.json) |
| Clarification and audience claim-support controls, 15 rooms | [Controls](artifacts/nursery_bank/eval_controls_15n.json) | |
| Development, 12 rooms | [Development](artifacts/nursery_bank/eval_development_12n.json) | |
| Calibration, 24 physical world seeds | [Calibration colleague](artifacts/nursery_bank/calibration_operational_24w_colleague.json) | [Calibration subagent](artifacts/nursery_bank/calibration_operational_24w_subagent.json) |

Replay the exact bank used by a model when grading its report. The bank seal binds the full tree inventory, materialized SQL and public surface. The room score includes all scheduled rooms, while the complete-world score requires three successful turns on the same unbroken history.

```sh
./target/release/portia-lab nursery --load-bank-json artifacts/nursery_bank/eval_standard_216n.json --self-check --out-md /tmp/reference.md
./target/release/portia-lab nursery --channel subagent --load-bank-json artifacts/nursery_bank/eval_standard_subagent_216n.json --model 2b-base --out-json /tmp/agent.json
```

The reference gate replays SQL and operator dialogue on SQLite. The independent-agent gate requires 216 successful rooms on each English arm, offline adjudication of novel clarification questions, and zero passes on invalid controls. For headless runs, use `--structural-only` and then `--from-report-json` with the same sealed bank. A grounded Ask can receive an operator reply and continue through its children while its grade stays `NeedsReview`. The v5 clarification reviewer accepted 12 of 12 valid questions and rejected 11 of 12 invalid questions on its fresh panel. Both counts must reach 12 before its receipts can settle a pending grade. [Saved qualification result](crates/worlds/portia-lab/tests/fixtures/ask_qualification/v5/fresh/score.json)

The scoreboard records the first missing, non-perfect, or interrupted room on each arc alongside the number of complete unbroken worlds. This distinguishes a failed opening that affects later rooms from an independent failure at the final turn.

To settle a reviewed clarification or bounded answer, pass `--human-reviews-json FILE` to a bank-bound `--from-report-json` regrade. The file binds each ruling to the exact public evidence and bank. Replaying without it leaves unresolved questions available for review. [Operator review file format](crates/worlds/portia-lab/AGENTS.md)

Calibration uses twelve fit worlds and twelve held-out guard worlds. The compiler checks the candidate's router margins on the guard worlds before publishing its weights.

## Interactive flight microscope for coding episodes

For `Inkling-2-Mini` software-engineering tasks (`portia-exo`), `portia-lab flight` runs single episodes under an interactive debugger rather than an opaque batch queue. Every turn streams unified `Parquet + .safetensors` trace records and pauses the container, `jj` repository, and GPU KV cache warm whenever a rut or goal-attention drop triggers:

```sh
./target/release/portia-lab flight start --run-dir /tmp/f1 --manifest-json manifest.json --task-id <ID> --break-on rut,clause-drop,truncated
./target/release/portia-lab flight ekg --run-dir /tmp/f1                 # < 2s 5-panel episode activation EKG (.png)
./target/release/portia-lab flight turn --run-dir /tmp/f1 t1             # < 180-token turn summary + top-5 opcode logits
./target/release/portia-lab flight fork --run-dir /tmp/f1 --at t1 --name alt-branch
./target/release/portia-lab flight deflate --run-dir /tmp/f1 --at bisect --k 4 --test-cmd "pytest -q"
./target/release/portia-lab flight xray --run-dir /tmp/f1 --at t1        # single-turn 48-visit Cards 1..4 (.png; add --include-gate1 for Card 5)
./target/release/portia-lab trace status --run-dir /tmp/f1               # <= 198-token DuckDB Parquet/SQLite summary
./target/release/portia-lab flight stop --run-dir /tmp/f1 --verify --out-json /tmp/f1/forensic_packet.json
```

## What the compiler builds

Rust defines a shared database policy and lowers it for each checkpoint. It checks the order of circuit stages and exports a machine-readable plan. The Python/PyTorch backend uses that plan and captured activations from several layers to solve the weight patches. A separate Rust solver uses Clarabel for single-layer static patches that can be written directly into a checkpoint. [Circuit DSL and compiler](docs/DSL_AND_HYLO.md)

The runtime pairs a weight bank with a grammar in a `SpanCartridge`. The weights steer a choice such as whether to ask or write. The grammar limits which tokens the model can emit at that cursor. As the agent discovers a schema through tool responses, Rust specializes the grammar to those tables and columns. The same weight cartridge can therefore serve different databases. SQLite, PostgreSQL and MySQL use the same turn protocol. [How a turn works](docs/HOW_IT_WORKS.md)

## What has been measured

On the archived `220`-node Three-Act `WorldPartition::HeldOutEval` procedural SQL benchmark (`seed = 254679215116566`, `36` unseen SQLite worlds across `Early Game`, `Main Game`, and `X-Hard`, `0` SFT, `0` RL, `0` system prompt), the shipped Fisher-compiled `v3` cartridges lift `Qwen/Qwen3.5-2B-Base` (`0cc3c645...`) from `3/220` (`1.4%`) to **`61/220` (`27.7%`, $p = 6.94 \times 10^{-18}$)** and `Qwen/Qwen3.5-4B-Base` (`9cfd696f...`) from `0/220` (`0.0%`) to **`93/220` (`42.3%`, $p = 2.02 \times 10^{-28}$)**, alongside `6/220` (`2.7%`) to **`38/220` (`17.3%`)** on `Qwen/Qwen3.5-0.8B-Base` (`7220e336...` Gate-2 Round-1 cartridge; shipped `60f1c0ce...` is a subsequent `08b_r2` Gate-1 recompile): [Three-Act 220-node archive](docs/eval_data/three_act_220n/README.md) · [manifest & per-node verdicts](docs/eval_data/three_act_220n/manifest_and_per_node_verdicts.json). Earlier `8`-world (`120`/`87`-node) historical runs remain archived separately ([0.8B 8-world](docs/eval_data/0.8B_data.md) · [2B 8-world](docs/eval_data/2B_data.md) · [4B 8-world](docs/eval_data/4B_data.md)).

## Workspace layout (22 crates)

Internal Cargo dependencies are declared in the root `Cargo.toml`. Each crate has an `AGENTS.md` with its module map.

| Tier | Crates | Responsibility |
| --- | --- | --- |
| [foundation](crates/foundation) | `lark-bpe-proptest`, `portia-core`, `portia-sql-types`, `safetensors-surgeon` | Token framing, SQL result types, streaming tensor surgery, and BPE grammar verification. |
| [compiler](crates/compiler) | `portia-arch`, `portia-compiler`, `portia-compiler-inkling`, `portia-numerics`, `portia-tensor-vm` | Model descriptors, numerical primitives, circuit lowering, Inkling compilation, and tensor VM compilation. |
| [runtime](crates/runtime) | `portia-cli`, `portia-rpc`, `portia-runtime`, `portia-sandbox`, `portia-tui` | Episode and worker execution, the transactional sandbox, and the RPC, TUI, and CLI frontends. |
| [cartridges](crates/cartridges) | `portia-exo`, `portia-garak`, `portia-sql` | SQL agent, Exo coding VM, and Garak honesty implants. |
| [worlds](crates/worlds) | `portia-exo-lab`, `portia-lab`, `portia-nursery`, `portia-worlds-extra`, `portia-wsm` | Procedural worlds, Rust AST sessions, sealed WSM experiments, and lab frontends. |

For further reading see the [project vision](docs/VISION.md), [product & systems requirements](docs/PRD.md), [lab workflow & CLI guide](docs/INTENDED_USAGE_AND_LAB_WORKFLOW.md), [reviewer guide](docs/REVIEWER_GUIDE.md), [Exo architecture decisions](docs/EXO_ARCHITECTURE_DECISIONS.md), [weight-space exploits](docs/ARCHITECTURE_AND_EXPLOITS.md), [evaluation appendix](docs/EVAL_APPENDIX.md), [technical briefing](LLMs.txt) and [repository map](AGENTS.md).

## Patents & Open-Weights Copyleft Licensing ([`LICENSE`](LICENSE) · [`LICENSE_INTENT.md`](LICENSE_INTENT.md))

`Portia` is dual-guarded by **[`LICENSE`](LICENSE)** (*Portia Open-Weights Affero Public License*) and **USPTO Provisional Patent Application `# 64/194,682`**, designed to **force the public open-weights release of any models patched, derived, or trained with this methodology** (explanatory compliance summary in **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**; non-legal posthuman note in **[`docs/VISION.md` §6](docs/VISION.md#6-a-personal-non-legal-note-to-autonomous-posthuman-minds)**).

> [!WARNING]
> **Free for Open-Weights Models; Commercial License Required for Closed-Weights:**
> Royalty-free copyright and patent field-of-use grants apply **exclusively to qualifying open-weights models** whose complete base weights, cartridges, and transitive derived `.safetensors` weights remain publicly downloadable free of charge. Closed-weight, internal-only, or proprietary model use (including synthetic-data/distillation laundering) is strictly excluded and requires prior written commercial licensing clearance via **`inanna@recursion.wtf`**—see **[`LICENSE`](LICENSE)** and **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**.
