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

The development bank contains four three-turn workflows. The standard bank samples twelve independent SQLite worlds for each of six families, including dispatch handoffs, pallet reconciliation and billing history. Each follow-up runs against the database and conversation inherited from its parent. The score reports individual rooms and complete, unbroken world arcs. Use the signed bank with its report when comparing models or regrading a run. The repository ships the [216-room evaluation bank](artifacts/nursery_bank/eval_standard_216n.json) and the [24-world calibration bank](artifacts/nursery_bank/calibration_operational_24w.json).

```sh
./target/release/portia-lab nursery --load-bank-json artifacts/nursery_bank/eval_standard_216n.json --self-check --out-md /tmp/reference.md
./target/release/portia-lab nursery --load-bank-json artifacts/nursery_bank/eval_standard_216n.json --model 2b-base --out-json /tmp/agent.json
```

The self-check runs the authored SQL and dialogue on SQLite. The last command runs the model. Separate `--act controls` and `--act transfer` portfolios cover clarification behavior and public Chinook and Sakila data. A saved `NeedsReview` records the question and its evidence while the agent continues. Use `--from-report-json` with the matching `--load-bank-json` to adjudicate saved evidence.

On the shipped evaluation seed, SQLite reference replay passed all 216 rooms on each channel. All 144 follow-ups per channel inherited the parent's state, and offline regrading reproduced every room's verdict and lineage. On each 24-world calibration bank, the harvester verified 36 observation forks across 12 fit and 12 guard worlds using the checkpoint tokenizer and a deterministic CPU worker.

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
