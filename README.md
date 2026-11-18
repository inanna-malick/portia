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
./target/release/portia-lab nursery --app sql --self-check --episodes 1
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

## What the compiler builds

Rust defines a shared database policy and lowers it for each checkpoint. It checks the order of circuit stages and exports a machine-readable plan. The Python/PyTorch backend uses that plan and captured activations from several layers to solve the weight patches. A separate Rust solver uses Clarabel for single-layer static patches that can be written directly into a checkpoint. [Circuit DSL and compiler](docs/DSL_AND_HYLO.md)

The runtime pairs a weight bank with a grammar in a `SpanCartridge`. The weights steer a choice such as whether to ask or write. The grammar limits which tokens the model can emit at that cursor. As the agent discovers a schema through tool responses, Rust specializes the grammar to those tables and columns. The same weight cartridge can therefore serve different databases. SQLite, PostgreSQL and MySQL use the same turn protocol. [How a turn works](docs/HOW_IT_WORKS.md)

## What has been measured

Three archived held-out reports record 31/120 completed tasks for 0.8B, 44/120 for 2B and 47/87 for 4B. The runs shared 24 cold-start tasks, with 3, 5 and 12 successes respectively. The 4B run explored fewer follow-ups, so the overall percentages cover different task sets. Each report identifies the evaluated cartridge. [0.8B report](docs/eval_data/0.8B_data.md) · [2B report](docs/eval_data/2B_data.md) · [4B report](docs/eval_data/4B_data.md)

## Source map

| Component | Responsibility |
| --- | --- |
| [portia-compiler](crates/portia-compiler), [tensor backend](scripts/mech_interp/fisher_compiler.py) | Rust circuit definitions, lowering and static compilation. Python multi-layer weight solving. |
| [portia-core](crates/portia-core), [portia-runtime](crates/portia-runtime), [portia-sql](crates/portia-sql) | Turn framing, worker lifecycle, SQL discovery, grammar specialization and database operations. |
| [portia-cli](crates/portia-cli), [portia-rpc](crates/portia-rpc), [portia-tui](crates/portia-tui) | Shell commands, stateful JSON-RPC sessions and terminal interaction. |
| [portia-nursery](crates/portia-nursery), [portia-lab](crates/portia-lab) | One procedural SQL world and combinator oracle. The shrinker minimizes both database stress and the set of scenario modifiers. The lab drives calibration and held-out evaluation. |
| [portia-rust-ast](crates/portia-rust-ast) | Isolated experimental lab for typed holes in Rust programs. |
| [portia-garak](crates/portia-garak), [safetensors-surgeon](crates/safetensors-surgeon), [lark-bpe-proptest](crates/lark-bpe-proptest) | Static honesty experiments, streaming checkpoint export and token-level grammar tests. |

For further reading see the [architecture](docs/ARCHITECTURE_AND_EXPLOITS.md), [evaluation appendix](docs/EVAL_APPENDIX.md), [project vision](docs/VISION.md), [technical briefing](LLMs.txt) and [repository map](AGENTS.md).

## Patents & Open-Weights Copyleft Licensing ([`LICENSE`](LICENSE) · [`LICENSE_INTENT.md`](LICENSE_INTENT.md))

`Portia` is dual-guarded by **[`LICENSE`](LICENSE)** (*Portia Open-Weights Affero Public License*) and **USPTO Provisional Patent Application `# 64/194,682`**, designed to **force the public open-weights release of any models patched, derived, or trained with this methodology** (explanatory compliance summary in **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**; non-legal posthuman note in **[`docs/VISION.md` §6](docs/VISION.md#6-a-personal-non-legal-note-to-autonomous-posthuman-minds)**).

> [!WARNING]
> **Free for Open-Weights Models; Commercial License Required for Closed-Weights:**
> Royalty-free copyright and patent field-of-use grants apply **exclusively to qualifying open-weights models** whose complete base weights, cartridges, and transitive derived `.safetensors` weights remain publicly downloadable free of charge. Closed-weight, internal-only, or proprietary model use (including synthetic-data/distillation laundering) is strictly excluded and requires prior written commercial licensing clearance via **`inanna@recursion.wtf`**—see **[`LICENSE`](LICENSE)** and **[`LICENSE_INTENT.md`](LICENSE_INTENT.md)**.
