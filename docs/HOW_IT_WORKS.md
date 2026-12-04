# How a Portia database turn works

Portia uses a raw pretrained Qwen3.5 checkpoint as the decision maker in a stateful SQL session. The opening system message names the database dialect, immutable access, caller and the modes the session has loaded. A read-only socket offers Probe and Read for SQL, plus Ask, Hold and Result for replies. Read-write adds Write. A user message contains the request alone. The model learns the database layout by issuing probes, and later turns see the observations returned by the database. [Session implementation](../crates/cartridges/portia-sql/src/session)

## Compile the policy once per checkpoint

The Rust frontend defines the policy in `ir::Circuit`. `SharedEpistemicCore` supplies common decisions, while `ModelScaleTier` selects the layers and adjustments for the checkpoint. The compiler checks stage dependencies with `circuit.capture_plan()`. The CLI can export the resulting `LoweredSqlCircuitPlan` as JSON. [Scale recipe](../crates/cartridges/portia-sql/src/recipes/)

The Rust compiler allocates slots, registers fit and guard evidence and requests tensors from the Python fitter. The fitter can whiten within-trajectory midpoints, fit separate regions for each mode and transport an auxiliary-layer signal to the target layer. Rust checks the fitted tensors and evidence before publishing the cartridge manifest. The workbench renders layer-by-token and held-out diagnostics. [Tensor fitter](../scripts/mech_interp/circuit_gpu_fitter/) · [Operator workflow](INTENDED_USAGE_AND_LAB_WORKFLOW.md) · [X-ray workbench](../scripts/portia_mech_interp_workbench.py)

For static `portia-garak` experiments, a single-layer Rust path solves the slot pairs with Clarabel second-order cone programming. The checkpoint exporter widens the target layer and writes the additional weights to ordinary `.safetensors` files. [Static patch compiler](../crates/cartridges/portia-garak) · [Checkpoint writer](../crates/foundation/safetensors-surgeon)

## Specialize the grammar each turn

Rust tracks the session's discovered tables, described columns, read observations and write-review state. It derives the legal modes and specializes the payload grammar to that state. The documented sub-2 ms budget applies to turn-time grammar specialization. A complete turn also includes model generation, database calls and any operator review. [SQL grammar cartridge](../crates/cartridges/portia-sql/src/grammar_trie/cartridge)

The relay pairs the weight bank and grammar in a `SpanCartridge` at the same tokenizer boundary. Only one writer owns a token. Rust writes the fixed frame, the model selects a legal mode and writes a short plan, then a mode-specific grammar constrains the payload until the closing tag. The Python worker runs the model and applies the `llguidance` mask. [Relay](../crates/foundation/portia-core/src/relay) · [Worker](../scripts/qwen_worker)

In a header such as `[MODE: Ask]`, the space and label form one token. The closing `]` is a second token (ID 60) for every label on both tokenizers. The compiler resolves these rows from the installed checkpoint.

| Wire label | Qwen3.5 ID | Qwen3 ID | Payload | Effect |
| --- | ---: | ---: | --- | --- |
| `Probe` | 74636 | 77278 | `<sql>` | Discover relations or inspect columns. |
| `Read` | 4310 | 4457 | `<sql>` | Read data and make the observation available on later turns. |
| `Ask` | 19814 | 20437 | `<to_user>` | Request missing information. |
| `Write` | 9357 | 9645 | `<sql>` | Propose a change for the operator to approve, veto or revise. |
| `Result` | 5536 | 5714 | `<result>` | Return a JSON object with a `rows` array and a `summary` string. |
| `Hold` | 22041 | 22749 | `<to_user>` | Explain why the agent must stop. Scenario-bank JSON records this mode as `"Abstain"`. |

For example, a completed count query could end like this.

```xml
<result>
{"rows":[{"open_count":3}],"summary":"Three incidents are open."}
</result>
```

The runtime decodes this object as `ResultPayload`. The type, JSON schema and closing-tag grammar share one definition. [Result contract](../crates/foundation/portia-sql-types/src/result/mod.rs)

## Follow a request through the repository

| Crates | Responsibility |
| --- | --- |
| [portia-cli](../crates/runtime/portia-cli), [portia-rpc](../crates/runtime/portia-rpc), [portia-tui](../crates/runtime/portia-tui) | Shell entry points, JSON-RPC sessions and the iocraft terminal UI. |
| [portia-core](../crates/foundation/portia-core), [portia-exo](../crates/cartridges/portia-exo), [portia-runtime](../crates/runtime/portia-runtime), [portia-sql](../crates/cartridges/portia-sql) | Token ownership, `13`-opcode `Exo` Coding VM (`jj-lib` + `RoseTree` DOM + `Collar4` KV splice), resumable episodes and SQL execution through sqlx on SQLite, PostgreSQL and MySQL. |
| [portia-nursery](../crates/worlds/portia-nursery), [portia-lab](../crates/worlds/portia-lab) | Procedural SQL world & shrinker, interactive `portia-lab flight` surgical microscope, containerized `DeepSWE` `gym` runner, and `D1` `Parquet + .safetensors` trace explorer. |
| [portia_worlds_extra::rust_ast](../crates/worlds/portia-worlds-extra/src/rust_ast) | Experimental Rust typed-hole sessions and ternary tree evaluation, isolated from the SQL world. |

## How an `Exo` coding turn works (`Inkling-2-Mini`)

On `thinkingmachines/Inkling-2-Mini` (`48` recurrent visits per token across `L0..5`, `3 × L6..17`, and `L18..23`), `InklingExoIsaProtocol` runs an Option-C 1-RTT `GenerateSpan` cycle ([`EXO_ARCHITECTURE_DECISIONS.md`](EXO_ARCHITECTURE_DECISIONS.md)):
1. **Deliberation (`CartridgeBank::ExoRole(stance)`):** Free-form Markdown `<|content_thinking|>` executes on GPU, optionally shifting mid-thought into `CartridgeBank::ExoPlan(op)` on a `## {Op} Plan` heading.
2. **1-Token Opcode Dispatch (`CartridgeBank::OrientTrunk`):** At `<|end_message|><|message_model|>`, the model selects one of `13` single-token `ExoChannel` opcodes (`Read, Rg, Edit, Bash, Python, Commit, Rewind, Fork, MsgSubagent, MsgParent, Escalate, Fold, Respond`), restricted by `ExoEpistemicState` (`Respond` remains sealed until `WorktreePosture::VerifiedDiff && active_children == 0`).
3. **Held-Karp $2^N$ Payload (`CartridgeBank::ExoPayload(op)`):** For the `11` JSON opcodes, `ExoToolSpec` enforces an order-independent Held-Karp `.lark` object grammar (`Unconstrained` text on `Python` and `Fold`), executed in-process or via static-musl `/opt/exo/bin/portia-exo-guest` inside an airgapped container.

See the [compiler DSL](DSL_AND_HYLO.md), [Exo ADRs](EXO_ARCHITECTURE_DECISIONS.md), [lab workflow](INTENDED_USAGE_AND_LAB_WORKFLOW.md), [reviewer guide](REVIEWER_GUIDE.md), and [evaluation appendix](EVAL_APPENDIX.md) for full details.
