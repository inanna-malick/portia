# Portia repository map

Portia compiles gradient-free weight edits and runs them alongside stateful token grammars. SQL uses Qwen3.5 Post and Base at 0.8B, 2B, 4B and 9B. The SQL wire, `QwenTurnWireStyle::PostThinkDirect`, opens thinking under `ThinkingStance` before the mode decision and emits a single plan line before the action. Committed KV history keeps the recorded decision and action tokens, not the turn’s thinking trace. The quantitative worlds exercise Qwen reasoning. Inkling-2-Mini uses its native `tml_v0` Exo coding VM, Markdown thinking grammar and multi-visit workers. Read the owning crate map before editing. For Exo, Inkling or DeepSWE also read the [Exo architecture decisions](docs/EXO_ARCHITECTURE_DECISIONS.md).

## Follow a SQL decision end to end

1. **World and warrant.** The SQL nursery materializes each branch in SQLite (default) or a local Unix-socket PostgreSQL cluster (`--dialect postgres`). Source banks retain their identity across engines. Reports bind the physical realization used to execute and regrade a room. The live session executes SQL. The grader uses the disclosed evidence, recorded actions and counterfactual databases to decide what the agent could establish. The scheduler owns replies to Ask, usable parent state, conditional lineage and deferred adjudication. Start with the [world generator](crates/worlds/portia-nursery/AGENTS.md) and [lab scheduler, harvester and regrader](crates/worlds/portia-lab/AGENTS.md).
2. **What the model can see and emit.** `SqlSessionSocket` discloses dialect, access, caller, optional `IsoDate` `current_date` and the loaded SQL modes at KV start. Access is fixed for that session. A scenario child with different access starts a fresh KV from its declared database and discovery state. Schema knowledge comes from tool observations. The router spells the six mode labels `Probe`, `Read`, `Ask`, `Write`, `Result`, and `Hold`. The last maps to `Mode::Abstain` in scenario banks and manifests. The session automaton determines the admissible modes, the schema-specialized `.lark` constrains BPE generation, and the SQL binder resolves actual statement scope and dialect before execution. Keep prompt content out of these decisions. Start with the [SQL wire types](crates/foundation/portia-sql-types/AGENTS.md) and [SQL cartridge](crates/cartridges/portia-sql/AGENTS.md).
3. **What gets measured.** The relay records who owns each span, its token IDs, its requested phase bank and the resolved bank. The harvester binds physical observations to a checkpoint, world, cursor and tape. Reference captures and verified on-policy `CalibrationTrain` rollout reports enter the same fit. Repeated `--rollout-report` inputs share reference-tree measurements. The [runtime](crates/runtime/portia-runtime/AGENTS.md), [lab](crates/worlds/portia-lab/AGENTS.md) and [Python worker and X-ray map](scripts/AGENTS.md) describe these boundaries.
4. **How the cartridge is built.** Rust owns the `Circuit` DSL, stage traversal, allocation, fit/guard split, verification and publication. `StageTraversal::execute` drives both in-process and CLI compilation through `StageDriver`. The Python fitter executes numerical operations on the designated checkpoint and returns keyed tensors and measurements. `WindTunnelRapid` records selected, required and omitted obligations. `ReleaseSealed` requires complete support and independent guard evidence. See the [compiler](crates/compiler/portia-compiler/AGENTS.md) and [operator CLI](crates/runtime/portia-cli/AGENTS.md).
5. **What is resident at inference.** `InstalledSubstrate` identifies checkpoint contents. Native export widens recurrent heads with `safetensors-surgeon`. The shared `u_0` reference rail has one physical emitter for compatible co-mounted consumers. `PinIntent` keeps its state in a read-gated recurrent head. Dynamic MLP banks switch at the recorded cursor through `ThinkingStance`, `OrientTrunk`, `ModePlan` and `ModePayload`. Every reachable requested phase has a declared steered or Base-passthrough disposition. Replay binds the substrate and effective bank sequence. Static export writes physical edits to checkpoint shards. See [manifest and loader contracts](crates/compiler/portia-arch/AGENTS.md), [native register lowering](crates/compiler/portia-tensor-vm/AGENTS.md) and [streaming shard export](crates/foundation/safetensors-surgeon/AGENTS.md).

## Find the owner

| Change or symptom | Start here |
| --- | --- |
| Phase, pen, bank, model wire or token ownership | [portia-core](crates/foundation/portia-core/AGENTS.md) for the relay and protocols, [portia-runtime](crates/runtime/portia-runtime/AGENTS.md) for the episode, worker and replay drivers |
| A legal query is masked, or an illegal query executes | [portia-sql](crates/cartridges/portia-sql/AGENTS.md) for grammar generation, bound SQL, automaton and live driver, [lark-bpe-proptest](crates/foundation/lark-bpe-proptest/AGENTS.md) for token-mask witnesses |
| An equivalent answer fails or a lucky guess passes | [portia-nursery](crates/worlds/portia-nursery/AGENTS.md) for the oracle and scenario, [portia-lab](crates/worlds/portia-lab/AGENTS.md) for the saved public evidence and review decision |
| Schema-independent SQL recipes, scoped buses, placement or staged fitting | [SQL recipes](crates/cartridges/portia-sql/src/recipes/), [compiler IR and lowering](crates/compiler/portia-compiler/AGENTS.md), [solver-independent geometry](crates/compiler/portia-numerics/AGENTS.md) |
| Weight export, checkpoint vocabulary, physical compatibility or loading | [portia-arch](crates/compiler/portia-arch/AGENTS.md), [safetensors-surgeon](crates/foundation/safetensors-surgeon/AGENTS.md), [portia-cli](crates/runtime/portia-cli/AGENTS.md) |
| Quantitative twins, arithmetic grading or math fit evidence | [portia-worlds-extra](crates/worlds/portia-worlds-extra/AGENTS.md) owns the generator and oracle. [portia-wsm](crates/worlds/portia-wsm/AGENTS.md) exports twin banks, harvests fit and guard worlds, and records experiment inputs. |
| Rust AST tasks, typed holes or AST evaluation | [portia-worlds-extra](crates/worlds/portia-worlds-extra/AGENTS.md) owns the world and typed-hole driver. [portia-lab](crates/worlds/portia-lab/AGENTS.md) runs it through `nursery --app rust-ast`. |
| Exo tools, constrained Markdown, Inkling compilation or DeepSWE traces | [portia-exo](crates/cartridges/portia-exo/AGENTS.md), [Inkling compiler](crates/compiler/portia-compiler-inkling/AGENTS.md), [sandbox](crates/runtime/portia-sandbox/AGENTS.md), [flight and gym](crates/worlds/portia-exo-lab/AGENTS.md) |
| Static honesty and anti-confabulation cartridges | [portia-garak](crates/cartridges/portia-garak/AGENTS.md) |
| Daemon or interactive session behavior | [production CLI](crates/runtime/portia-cli/AGENTS.md), [JSON-RPC](crates/runtime/portia-rpc/AGENTS.md), [TUI](crates/runtime/portia-tui/AGENTS.md) |
| Python worker, conditioning, plotting or GPU-host packaging | [scripts](scripts/AGENTS.md) |

## Engineering rules

- Extend the existing domain type or execution path. Coordinate changes that cross subsystem boundaries with the root agent and the other owner. Remove superseded internal entry points and maintain the owning map with the code. Library errors in `portia-core`, `portia-runtime` and `portia-exo` use typed errors. Command-line drivers supply operator context.
- Represent mutually exclusive states with enums and validate physical identifiers at their input boundary. Keep logical declarations, allocated sites and measured receipts distinct. Keep pure domain transitions independent of I/O so sync, async and tape drivers share their semantics.
- Use structural ASTs, catalog evidence and `GrammarVerifier` for SQL checks. Use established ecosystem crates for parsing, linear algebra, persistence and transport. Keep behavioral coaching and upfront schema dumps off the wire.
- Keep each Rust source directory to at most eight sibling Rust files. Group related modules by responsibility. Follow the workspace tier DAG. Runtime substrates are solver-free, and the production CLI and world harnesses have distinct dependency boundaries.
- Run engineering checks inside the project Nix shell. Use deterministic synthetic checkpoints for CPU integration. The operator owns real-model experiments. The [workspace hygiene suite](crates/foundation/portia-core/tests/workspace_tier_dag_and_hygiene_suite.rs) exercises the crate graph and repository layout.

On a configured swarm-01 checkout, run `just buck-test` with the targets covering your change. For one case, run `just buck-case TARGET FILTER` on the worker without downloading a test binary. Use `--exact` with a full test name. Use `just buck-python` for all Python suites. For full qualification, run `just buck-test` for Rust and Python, followed by `just buck-build //:workspace_build`. [Subsystem test commands and checkout setup](docs/BUCK2_BUILD_AND_CACHE.md#build-and-run-tests)

Cargo uses its available CPUs and honors `CARGO_BUILD_JOBS` when supplied. The full-workspace Cargo and Python checks run separately.

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo clippy --workspace --all-targets -- -D warnings'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" cargo test --workspace'
nix-shell --run "CUDA_VISIBLE_DEVICES='' python3 -m unittest discover -s scripts -p 'test_*.py'"
```

## Remote GPU execution

Package the Rust executables on x86-64 Linux. The packager checks dynamic dependencies and writes both executables and their checksums to the output directory.

```sh
nix-shell --run 'cargo build --release -p portia-cli -p portia-lab --bins && scripts/package_portable_linux_bins.sh --src-dir "${CARGO_TARGET_DIR:-target}/release" --out-dir target/portable-linux-x86_64'
```

Add `--with-scripts` to build a fresh package containing `bin/{portia-cli,portia-lab}`, the matching Python modules under `scripts/`, and a checksum inventory covering both. Transfer the complete package to the GPU host. Run `sha256sum -c SHA256SUMS` in the package directory. **Run the Rust CLI or nursery and its Python worker on that same host.** They exchange per-token sample and consume messages through local pipes. Use SSH to launch the job and retrieve its receipts. For staged fitting, install matching sources in the package’s `scripts/` directory beside `bin/`, or set `PORTIA_SCRIPTS_DIR` to their location. A staged compile keeps one Python process and authenticated checkpoint resident through compatible forward and numerical fit requests. Exo Docker flights also require the verified guest-tool bundle. [Binary packager](scripts/package_portable_linux_bins.sh) · [Exo guest prerequisites](crates/worlds/portia-exo-lab/AGENTS.md)

## Operator measurement loop

- Run branching evals against generated held-out worlds. Inspect room grades, pending reviews, unbroken arcs, and rescued or conditional descendants separately. `examples/` is for interactive demos and identifier-disjointness checks.
- Index a report with `python3 scripts/portia_mech_interp_workbench.py index-runs --db frontier.sqlite --round "$round" --run "$scale:$report" --bank-json "$bank"`. Use the exact source bank for that run. Render its five lenses with `python3 scripts/portia_mech_interp_workbench.py branch-xray --eval-json "$report" --out-dir "$figures" --lenses all`. Compare the overview, neuron attribution, head heatmap, DeltaNet erasure and payload divergence across stock, patched and control arms at the same measured cursor. Historical reconstructions carry an inference marker.
- Record a prediction before a weight change or GPU run. Check fit-world and disjoint guard margins, off-cursor leakage and warm replay, then examine held-out multi-scale and transfer behavior. Keep the grammar, task and checkpoint fixed when comparing stock and fitted arms. The [Python map](scripts/AGENTS.md) identifies the entry points.
