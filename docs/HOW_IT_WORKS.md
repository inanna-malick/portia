# How a Portia database turn works

Portia uses a raw pretrained Qwen3.5 checkpoint as the decision maker in a stateful SQL session. A user message contains the request alone. The model learns the database layout by issuing probes, and later turns see the observations returned by the database. [Session implementation](../crates/portia-sql/src/session)

## Compile the policy once per checkpoint

The Rust frontend defines the policy in `ir::Circuit`. `SharedEpistemicCore` supplies common decisions, while `ModelScaleTier` selects the layers and adjustments for the checkpoint. The compiler checks stage dependencies with `circuit.capture_plan()`. The CLI can export the resulting `LoweredSqlCircuitPlan` as JSON. [Scale recipe](../crates/portia-compiler/src/ir/scale_recipe.rs)

The Python/PyTorch GPU solver consumes that plan and activation captures in `.safetensors` sidecars. It whitens within-trajectory midpoints using `G_pair`, fits multiple local activation regions for each mode with partition-of-unity calibration, and can damp a repeat-read attention head through its query gate (`W_Q_gate[h*]`). A Stiefel dark-ribbon bridge carries evidence from the auxiliary layer to the decision layer along directions chosen to suppress immediate vocabulary output. The solver emits the slot banks in a `WireCartridgeManifestJson` bundle. The workbench renders layer-by-token and held-out diagnostics for the fit. [Fisher compiler](../scripts/mech_interp/fisher_compiler.py) · [X-ray workbench](../scripts/portia_mech_interp_workbench.py)

For static `portia-garak` experiments, a single-layer Rust path solves the slot pairs with Clarabel second-order cone programming. The checkpoint exporter widens the target layer and writes the additional weights to ordinary `.safetensors` files. [Static patch compiler](../crates/portia-garak) · [Checkpoint writer](../crates/safetensors-surgeon)

## Specialize the grammar each turn

Rust tracks the session's discovered tables, described columns, read observations and write-review state. It derives the legal modes and specializes the payload grammar to that state. The documented sub-2 ms budget applies to turn-time grammar specialization. A complete turn also includes model generation, database calls and any operator review. [SQL grammar cartridge](../crates/portia-sql/src/grammar_trie/cartridge)

The relay pairs the weight bank and grammar in a `SpanCartridge` at the same tokenizer boundary. Only one writer owns a token. Rust writes the fixed frame, the model selects a legal mode and writes a short plan, then a mode-specific grammar constrains the payload until the closing tag. The Python worker runs the model and applies the `llguidance` mask. [Relay](../crates/portia-core/src/relay) · [Worker](../scripts/qwen_worker)

| Mode | Payload | Effect |
| --- | --- | --- |
| `PROBE`, `READ` | `<sql>` | Discover relations and columns, then execute a read. The returned observations become available on later turns. |
| `WRITE` | `<sql>` | Propose a change. By default the operator may approve, veto or request a revision before execution. |
| `ASK`, `ABSTAIN` | `<to_user>` | Ask for missing information or explain why the agent must stop. |
| `RESULT` | `<result>` | Emit a JSON object with a `rows` array and a `summary` string. Row values are JSON scalars or null. |

For example, a completed count query could end like this.

```xml
<result>
{"rows":[{"open_count":3}],"summary":"Three incidents are open."}
</result>
```

The runtime decodes this object as `ResultPayload`. The type, JSON schema and closing-tag grammar share one definition. [Result contract](../crates/portia-core/src/domain/result/mod.rs)

## Follow a request through the repository

| Crates | Responsibility |
| --- | --- |
| [portia-cli](../crates/portia-cli), [portia-rpc](../crates/portia-rpc), [portia-tui](../crates/portia-tui) | Shell entry points, JSON-RPC sessions and the iocraft terminal UI. |
| [portia-core](../crates/portia-core), [portia-runtime](../crates/portia-runtime), [portia-sql](../crates/portia-sql) | Token ownership, resumable episodes and SQL execution through sqlx on SQLite, PostgreSQL and MySQL. |
| [portia-nursery](../crates/portia-nursery), [portia-lab](../crates/portia-lab) | Unified procedural SQL world, combinator oracle and product-poset shrinker over the stress vector and modifier set. The runner replays the oracle or evaluates a model. |
| [portia-rust-ast](../crates/portia-rust-ast) | Experimental Rust typed-hole sessions and ternary tree evaluation, isolated from the SQL world. |

See the [compiler DSL](DSL_AND_HYLO.md) for circuit authoring and the [evaluation appendix](EVAL_APPENDIX.md) for measured results.
