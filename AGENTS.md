# Portia — Repository Map & Agent Guidelines (`AGENTS.md`)

Portia is a gradient-free weight-space compiler and epistemic agent runtime supporting both `Qwen3.5` base models (`0.8B-Base`, `2B-Base`, `4B-Base`, `9B-Base`) on multi-dialect SQL / Rust AST tasks and `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini`) via the native `tml_v0` **`Exo` Coding VM** (`crates/cartridges/portia-exo`, `portia-lab gym`, `scripts/inkling_worker/`). Instead of relying on ad-hoc prompt coaching or fine-tuning, Portia pairs continuous weight-space patches ("cartridges") with stateful `llguidance` BPE token grammars and pure algebraic/coalgebraic state machines.

Read this root index first, read [`docs/EXO_ARCHITECTURE_DECISIONS.md`](docs/EXO_ARCHITECTURE_DECISIONS.md) (`ADR-01` .. `ADR-15`) whenever working on `Exo` / `Inkling-2-Mini` / `portia-lab gym`, and read the `AGENTS.md` inside any crate you plan to modify.

---

## Core Engineering Rules

1. **Codebases Are Trees, Not Forests (Zero Parallel Saplings & Flinch Escalation):**
   - Before creating a new module, struct, CLI subcommand, or evaluation harness, inspect the crate's `AGENTS.md` and existing types.
   - When an existing engine or domain type lacks an axis, **widen the existing type and update its callers (`rustc` errors are free GPS)** rather than carving a sidecar path or parallel harness to avoid touching callers.
   - **Flinch Escalation (`Subagent -> Root Agent -> User`):** If grafting onto the real trunk crosses your assigned crate/file scope, overlaps an existing module you discovered, or hits a larger blast radius than expected, **stop and message the coordinating root agent (who will check in with the user)**—never silently carve a parallel path inside your assigned box to avoid touching outside callers.
   - Delete superseded internal code and backcompat aliases in the same change.
2. **Zero Prompt Stuffing on the Model Wire:**
   - SQL sessions disclose physical dialect, access, caller and the connected SQL tool once at KV start in the one-line `env:` ChatML system envelope. A change of access is disclosed at the beginning of the next warm user turn. Keep schema dumps, behavioral instructions and routing hints off the wire. Other domains retain their native envelopes.
3. **Use Real Ecosystem Crates & Structural AST Checks:**
   - Conserve custom code for weight-space math and epistemic state machines. Use `sqlx`, `sea-schema`, `sqlparser`, `llguidance`, `toktrie`, `faer`, `clarabel`, `safetensors`, `memmap2`, `tokio`, `futures`, `reqwest`, `iocraft`, `tree-sitter-rust`, `syn`, `clap`, `csv`, and `proptest`.
   - Never write brittle English-word substring blacklists or regex heuristics where `sqlparser`, `llguidance`, `tree-sitter`, or `rustc` provides an exact structural check.
4. **Tidy Module Rooms (`<= 8` `.rs` Files per `src/` Directory):**
   - When a directory accumulates 4+ sibling files sharing a concept prefix, group them into a cohesive `concept/mod.rs` submodule rather than letting flat directories sprawl.
5. **Keep `AGENTS.md` Synchronized:**
   - Whenever you add, rename, or merge modules in a crate, update that crate's `AGENTS.md` (and this root index if top-level responsibilities changed) in the same commit.
6. **Build & Test Environment:**
   - Always run Cargo and Python tests inside `nix-shell` with bounded build jobs (note: `--lib` runs fast unit suites; omit `--lib` or pass `-p <crate>` to run `tests/*.rs` integration/proptest suites too):
     ```bash
     nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings"
     nix-shell --run "CARGO_BUILD_JOBS=2 cargo test --workspace"
     nix-shell --run "python3 -m unittest discover -s scripts -p 'test_*.py'"
     ```
7. **LLVM-Style Frontend / Backend Split (`100%` Declarative DSL in Rust, `100%` Tensor/X-Ray Lab in Python):**
   - **Frontend (`100%` Rust):** All declarative `Circuit` DSL definitions, multi-scale recipes (`SharedEpistemicCore + ModelScaleTier` in `crates/cartridges/portia-sql/src/recipes/`), causal stage verification (`circuit.capture_plan()`), and `LoweredSqlCircuitPlan` JSON export (`portia-cli compile --emit-circuit-plan`) live in Rust. Never duplicate the circuit DSL in Python.
   - **Numerical fitting and exploratory tomography (Python).** `mech_interp.circuit_gpu_fitter` reads a Rust-issued request and bound tensor archives. It returns named coefficients and measurements. Rust allocates their physical slots, verifies the deployed BF16 operations and publishes `WireCartridgeManifestJson`. The X-ray workbench reads that manifest and measured activations for Patchscopes, AtP*, DLA, Gated-DeltaNet state decomposition and cross-domain analysis. Systems execution uses Rust for SQL, grammar masks, JSON-RPC, the TUI and checkpoint export.
   - Never tune scalar solver knobs (`gate_target`, `theta_rad`, `gamma`) in the dark. Whenever a cartridge misroutes or regresses, render `.png` circuit X-rays first (`scripts/portia_mech_interp_workbench.py` / `scripts/mech_interp/`) and inspect every `.png` directly (`read_file`) before modifying recipes or solver weights.
8. **Pure Logic (Algebra / Coalgebra) Separate From Execution Drivers (`ADR-05`, `ADR-11` .. `ADR-15`):**
   - Keep pure domain equations (`0` I/O, `0` `tokio`, `0` subprocesses, `0` FFI) strictly separated from I/O drivers: indexed continuation coalgebras (`portia-core/src/machine.rs`, `portia-runtime/src/episode/coalgebra.rs`), `recursion::MappableFrame` schema and DOM catamorphisms (`portia-exo/src/{schema,dom}/`), and `ExoEpistemicState` transitions (`portia-exo/src/automaton/coalgebra.rs`) run identically under sync stdio, async `tokio`, `proptest`, and `< 2 ms` CPU `EpisodeReplayTape` drivers (`portia-runtime/src/episode/driver/`).
   - Library crates (`portia-core`, `portia-runtime`, `portia-exo`) expose exhaustive `thiserror` v2 error enums with zero `anyhow` dependencies. `portia-exo` enforces `#![forbid(unsafe_code)]`, `#![deny(clippy::wildcard_enum_match_arm)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`.

---

## Where to Graft New Work (Extension Map — Do Not Carve Parallel Paths)

| If you need to add or fix... | Graft onto this existing trunk | Never do this (anti-pattern) |
| :--- | :--- | :--- |
| **Multi-scale circuit recipes or per-tier overlays (`0.8B / 2B / 4B / 9B`)** | `crates/cartridges/portia-sql/src/recipes/` (`ModelScaleTier`, `ScaleTierOverlay`, `LoweredSqlCircuitPlan`) -> `portia-cli compile --emit-circuit-plan` | Do not create a parallel Python DSL or per-checkpoint ad-hoc scripts |
| **Circuit diagnosis, `.png` activation X-rays, or GPU Fisher / dark-ribbon solving** | `scripts/portia_mech_interp_workbench.py` + `scripts/mech_interp/` (`Patchscopes`, `AtP*`, `DLA`, `deltanet_state_scope`, Rust-issued `circuit_gpu_fitter` requests and measured manifests) | Do not tweak scalar solver targets blindly or delete `.py` mech-interp visualizers |
| **Phase/mode/bank types or single-pen framing** | `Mode` / `CartridgeBank` / `RelayMachine` in `crates/foundation/portia-core` | Do not invent parallel string tags or duplicate turn framing outside `portia-core` |
| **SQL syntax, quoting, composite PKs, or dialect quirks** | `grammars/portable_sql_*.lark` + `crates/cartridges/portia-sql/src/grammar_trie/lark/` + `crates/cartridges/portia-sql/src/bound_sql/` | Do not add prompt hints, regex post-filters, or fallback string patching |
| **Grammar / straddled-BPE token-partition verification** | `GrammarVerifier` & `GrammarAuditSuite` in `crates/foundation/lark-bpe-proptest` | Do not write ad-hoc per-crate `llguidance` matcher test loops |
| **Turn-order / premature-exit / confirmation guards** | `EpistemicPhaseState` & `EpistemicSqlGrammarCartridge` in `crates/cartridges/portia-sql/src/grammar_trie/cartridge/automaton.rs` | Do not bolt ad-hoc mode checks onto `portia-cli`, `portia-tui`, or `portia-lab` |
| **Non-convex / multi-regime mode or payload steering** | `Circuit::subcone_union` (`crates/compiler/portia-compiler/src/ir/`) + `V2SolverConfig::same_mode_sibling_rows` (`sibling_subcones.rs`) | Do not merge non-convex regimes into 1 hyperplane or weaken `bisimulation` |
| **New SQL evaluation worlds, uncertainty, or operational modifiers** | `ProceduralSqlWorld` and its causal projection in `portia-nursery/src/procedural_sql/schema`, story obligations in `tasks` and `tree`, and evidence-based grading in `oracle` | Do not create canned `N = 24` episode lists, handcoded trajectory scripts, or a second SQL world |
| **Natural-language SQL prompt variety or eval sweeps** | `portia-lab nursery` (`crates/worlds/portia-lab/src/nursery_cmd/scenario_tree/` + `luna_rewriter.rs`) | Do not add parallel SQL subcommands or English-word substring blacklists |
| **`Exo` coding tools, Held-Karp `.lark` schemas, `ContextTree` DOM, surgical flights, or `DeepSWE` runs** | `ExoToolSpec` / `JsonSchemaFrame` / `ContextTree` / `ActorScheduler` / `JjSandbox<P>` (`crates/cartridges/portia-exo`) + `portia-lab flight` / `gym` (`crates/worlds/portia-exo-lab/src/{flight_cmd,gym_cmd}/`) + `docs/EXO_ARCHITECTURE_DECISIONS.md` | Do not use fixed-order `%json`, `{"name","args"}` JSON wrappers, duplicate turn loops, or `docker rmi` |
| **Worker KV/grammar span lifecycle** | `WireProtocol` + `EpisodeStep` / `EpisodeMachine` (`crates/foundation/portia-core`, `crates/runtime/portia-runtime`) + `scripts/{qwen_worker,inkling_worker}/` | Do not duplicate turn loops outside `EpisodeStep` / `EpisodeMachine` / `RelayMachine` |

---

## Weight-Space Autoresearch Loop (Mandatory Methodology — Never Edit Weights Blind)

Whenever working on cartridges, routing accuracy, or payload steering, execute this rhythm on every iteration (never guess from black-box `x/N` pass rates, never rely on text-only `.jsonl` skimming alone, and never turn scalar knobs blind):

0. **Beat 0 — Unbroken Multi-Scale (`0.8B / 2B / 4B`) Branching-Tree Sweep & Context-Window Spot-Check:**
   - Run unpruned `ScenarioBranchTree` evaluation locally with fail-closed `codex login status` preflight (`0` silent `Ungraded` fallbacks) and `--worker-cmd` over SSH for remote GPUs so passing `d = 0` roots hand genuine `unbroken` live KV context to `d = 1..2` children (while failed `d = 0` roots `checkpoint_rescue` children to explore `100%` of downstream failure modes). Climb `EarlyGame` across `0.8B + 2B + 4B` first before widening to `MainGame` and `XHard`.
   - Spot-check `eval_*.json` after every run to verify `ungraded == 0` and real `lineage == "unbroken"` `inherited_history` across `d = 1..2`, and decode every hardcoded BPE token ID in `portia-sql/src/recipes/` against the live checkpoint tokenizer.
1. **Beat 1 — 5-Lens Differential Adjacent-Branch `.png` Activation X-Rays (`branch-xray --lenses all`, `read_file` Visual Inspection):**
   - Index multi-scale runs into `frontier.sqlite` (`portia_mech_interp_workbench.py index-runs` -> `runs`, `room_runs`, `room_tags`, `v_multiscale_frontier`), slice orthogonal failure phenomena by SQL predicate (`--db frontier.sqlite --where "r.tags_csv LIKE '%mech:...%'"`), and render + visually inspect (`read_file`) all 5 `.png` X-ray lenses (`--lenses all`; parallelizable as 1 read-only subagent per phenomenon slice):
   - **Lens 1 (`overview`):** 3-arm (`Sibling PASS Cartridge` vs `Sibling FAIL Base W_0` vs `Sibling FAIL Cartridge`) `(Layer × Token)` `Patchscopes + DLA` grid + upstream context-span `AtP*` bars, separating mid-layer comprehension misses from late-`GQA` overwrites.
   - **Lens 2 (`neuron_atp`):** Individual `Base SwiGLU` (`Lxx.cyyyy`) + compiled `Cartridge Slot` (`Lxx.SLOT#zz`) trapezoidal `AtP*` paired with 6-token open-ended Multi-Token `Patchscopes` (`Next Action` / `Observed State` across layers).
   - **Lens 3 (`head_heatmap`):** Per-head `Full-GQA` value-weighted source-token `DLA_src` heatmap (`head_and_patchscope.py`) + Top-20 `Gated-DeltaNet` heads + upstream receptor decomposition into Lens 2's `#1` misfiring neuron/slot.
   - **Lens 4 (`deltanet_erasure`):** Unrolled fp32 Yang et al. 3-term `Gated-DeltaNet` state split (`Stale Carryover` vs `Householder Key-Erasure` vs `Fresh Write`, `deltanet_state_scope.py`) + `3:1 DeltaNet <-> Full-GQA` handoff on `PASS` vs `FAIL`.
   - **Lens 5 (`payload_divergence`):** Mid-`<sql>` / `<to_user>` BPE Longest Common Prefix (`LCP`) divergence cursor X-ray (`logit(ref_tok) - logit(obs_tok)` inside `ModePayload`), plus Gate-1 held-out `guard` margins for the declared unimodal `raw_r` sub-cones and sentence-ending `.` `ModePlan` diodes with anti-echo projection. Check `aux_bg_max < 0.02` on incremental-KV replay.
2. **Beat 2 — Pre-Register Quantitative Predictions Before Every GPU Run:**
   - State concrete circuit gates (`min_guard_margin >= +1.5`, `aux_bg_max < 0.02`, specific failing task kinds expected to flip, and passing control buckets that must not regress) before launching live GPU sweeps.
3. **Beat 3 — Two-Speed Verification (`Gate 1 ~30s X-Ray -> Gate 2 Full Procedural Nursery`):**
   - Run Gate-1 leave-worlds-out CV compilation + `.png` X-ray first; only launch Gate-2 (`portia-lab nursery --app sql` against `WorldPartition::HeldOutEval` with `--failures-jsonl`) once Gate-1 clears with zero competitor/prefill smear.
4. **Beat 4 — External Audit & Interactive `portia-cli session` Driving (For Peer/Skeptic LLMs):**
   - Any agent auditing Portia interactively can drive live stateful multi-turn OODA SQL sessions over SQLite, PostgreSQL, or MySQL via `portia-cli session`:
     ```bash
     ./target/release/portia-cli session open --db examples/bgp_incidents.sqlite --model 2b-base --isolate-copy
     ./target/release/portia-cli session prompt s-1 "Inspect bgp_incidents and update incident 102 drop_rate_bps to 500."
     ./target/release/portia-cli session resume s-1 --approve   # or --deny / --revise "Set to 450 instead."
     ./target/release/portia-cli session query s-1 "SELECT incident_id, drop_rate_bps FROM bgp_incidents WHERE incident_id = 102;"
     ./target/release/portia-cli session inspect s-1 --norms
     ./target/release/portia-cli session shutdown-daemon
     ```
   - To verify what the compiled weight cartridge contributes above `llguidance` SQL grammar masking alone, run the exact same command with `--cartridge none` (unpatched `Base W_0` under the identical Rust harness and `.lark` grammar).

---

## Two-Stage `SpanCartridge` Architecture

Portia separates **compile-time weight compilation** from **turn-time grammar specialization**, welding them together at runtime on exact BPE token boundaries:

1. **Stage 1 — Compile-Time Weight Slots (`crates/compiler/portia-compiler`):**
   - Compiled **once per base model checkpoint** (`0.8B`, `2B`, `4B`, `9B`) and **schema-agnostic** (reusable on any database without recompiling).
   - Maps unimodal `Locus` activation obligations (`OrientTrunk`, `ModePlan`, `ModePayload`) to coupled `SwiGLU` slot pairs (`w_gate, w_up, w_down`) via `Clarabel` conic SOCP + `SO(d)` chordal frames (`sibling_subcones`).
2. **Stage 2 — Turn-Time Epistemic Grammar (`crates/cartridges/portia-sql`):**
   - `EpistemicSqlGrammarCartridge` (`EpistemicPhaseState` with independent discovery, pending-write, consent, and verification axes) tracks live session discovery (`SHOW TABLES;` -> `DESCRIBE <table>;` -> `SELECT` -> `Write / Ask / Result / Abstain`) and lowers discovered `TableSchema`s into dialect-invariant ANSI SQL `.lark` grammars (`< 2 ms` per turn via `llguidance`).
3. **Runtime Weld (`crates/foundation/portia-core` + `crates/runtime/portia-runtime` + `scripts/qwen_worker`):**
   - `RelayMachine` enforces single-pen ownership (`HarnessPen` deterministic framing vs. `RouterPen` / `PayloadPen` model generation) and mounts each `CartridgeBank` + `GrammarCartridgeSpec` on the exact same BPE cursor.

---

## Workspace Directory & Crate Index

### Tier 1 — `foundation/`
- [`crates/foundation/lark-bpe-proptest/AGENTS.md`](crates/foundation/lark-bpe-proptest/AGENTS.md) — Pure-Rust `llguidance` + `toktrie` BPE token-partition grammar verifier and `proptest` fuzzing harness.
- [`crates/foundation/portia-core/AGENTS.md`](crates/foundation/portia-core/AGENTS.md) — Checkpoint-validated `PlainBpeTokens`, shared domain types (`Mode`, `WriteConfirmState`), `CartridgeBank` / `ExoRoleStance` / `MountPolicy` / `PenOwner`, `coords/` (`LayerIndex`, `LoopSiteCoord`, `LayerMap`, `SiteMap`, `RecurrentLoopTopology::INKLING_2_MINI_3PASS`), `exo/` (`15`-token `ExoChannel` & `ExoRoleEnvelope` ISA, `InklingPlainBpeTokens`, `FramedWireTokens`, `Collar4SpliceWireSpec`, `Visit41DeflationWireSpec`), `IndexedContinuation` / `TurnCoalgebraStep<P>`, `WireProtocol` (`QwenChatMlProtocol`, `InklingExoIsaProtocol`), and `RelayMachine`.
- [`crates/foundation/portia-sql-types/AGENTS.md`](crates/foundation/portia-sql-types/AGENTS.md) — Solver-free tabular result values, SQL rule and session types, row grammar and validation shared by SQL, Rust AST, and the relay. Its optional parser powers SQL projection and literal-boundary checks.
- [`crates/foundation/safetensors-surgeon/AGENTS.md`](crates/foundation/safetensors-surgeon/AGENTS.md) — Standalone bounded-memory (`8 MiB` mmap window) `.safetensors` shard reader, streaming 2D `Qwen3.5` SwiGLU & 3D `Inkling-2-Mini` `MXFP8`/`NVFP4`/`BF16` MoE widening, sparse vocabulary row replacement, and zero-resize special-token tokenizer rewriter without PyTorch.

### Tier 2 — `compiler/`
- [`crates/compiler/portia-arch/AGENTS.md`](crates/compiler/portia-arch/AGENTS.md) — Solver-free model hardware descriptors (`Qwen35CheckpointConfig`), `model_identity` (`inspect_cartridge`, `WorkerLaunchOptions`, `RuntimeProvenance`), `WireCartridgeManifestJson` / `WireSiteCartridgeManifestJson` serde manifests, and shared `D1` `.safetensors` slab & reentrant lock I/O (`states_io`, `lock`).
- [`crates/compiler/portia-compiler/AGENTS.md`](crates/compiler/portia-compiler/AGENTS.md) — Gradient-free `Circuit` IR, `faer` SVD/subspace numerics, two-sided `clarabel` SOCP + `sibling_subcones` `SwiGLU` solver, `inkling/` (`SoftcappedSwiGLU`, post-sigmoid MoE router, `Coda-Lens` Jacobian, `15`-token ISA `vocab_patches`, `pass_scale`), `DeltaNet` / `GQA` organs, `.safetensors` geometry sidecar hydration, and `bf16` bisimulation verification.
- [`crates/compiler/portia-compiler-inkling/AGENTS.md`](crates/compiler/portia-compiler-inkling/AGENTS.md) — Inkling-specific compiler organs and checkpoint lowering.
- [`crates/compiler/portia-numerics/AGENTS.md`](crates/compiler/portia-numerics/AGENTS.md) — Solver-independent numerical primitives and subspace geometry.
- [`crates/compiler/portia-tensor-vm/AGENTS.md`](crates/compiler/portia-tensor-vm/AGENTS.md) — Standalone (`0` `clarabel`/`faer`) declarative Tensor-Register VM compiler lowering HuggingFace `tokenizer.json` vocabularies into `Base-1000` fixed-point ALU, `BBH` symbolic stack, and single-bundle `IFEval` Mealy `.safetensors` lookup tables.

### Tier 3 — `runtime/`

`portia-runtime` and `portia-sandbox` are solver-free substrates. Session shells (`portia-rpc`, `portia-tui`) may also use the solver-free SQL cartridge. Only the production CLI may link compilers and cartridges freely; it never links worlds. Cartridges and worlds may use substrates, not the shells or CLI.

- [`crates/runtime/portia-cli/AGENTS.md`](crates/runtime/portia-cli/AGENTS.md) — Daily-driver CLI (`run`, `repl`, `tui`, `inspect`, `batch`, `session`, `rpc`, `compile`, `compile-garak`, `export-safetensors`, `fingerprint`, `verify-schedule`, `inkling`).
- [`crates/runtime/portia-rpc/AGENTS.md`](crates/runtime/portia-rpc/AGENTS.md) — Newline-delimited `JSON-RPC 2.0` multi-session daemon (`--stdio` and Unix domain socket; `session.{open,prompt,resume,inspect,query,list,reset,close}`; zero MCP protocol).
- [`crates/runtime/portia-runtime/AGENTS.md`](crates/runtime/portia-runtime/AGENTS.md) — `thiserror` v2 `RuntimeError` (`0` `portia-compiler` dependency), pure `EpisodeStep<P, Obs, EnvState>` coalgebra + `< 2 ms` CPU `EpisodeReplayTape`, resumable `EpisodeMachine<Obs, P>`, `EpistemicDomainEnv<P>`, `StdioQwenWorkerClient` / batched `GenerateRawTokensBatch` / Option C 1-RTT `GenerateSpan`, `ReplayFromSnapshot`, `SpliceKvSlot`, & `PageInactiveSlots` protocol, 4-span KV replay, and calibration capture driver.
- [`crates/runtime/portia-sandbox/AGENTS.md`](crates/runtime/portia-sandbox/AGENTS.md) — Standalone Exo-free transactional `jj-lib` + `gix` + `grep-searcher` workspace & POSIX guest container substrate (`GuestExecPort`, `JjSandbox`, `SandboxError`, `standalone_vcs`, and `portia-exo-guest`).
- [`crates/runtime/portia-tui/AGENTS.md`](crates/runtime/portia-tui/AGENTS.md) — `tokio` + `iocraft` split-drawer fullscreen and `--inline` terminal UI, background SQL/worker actor, `WriteSqlConfirm` modal dock, `sqlparser` syntax highlighting, and CSV/JSON export.

### Tier 4 — `cartridges/`
- [`crates/cartridges/portia-exo/AGENTS.md`](crates/cartridges/portia-exo/AGENTS.md) — Pure `13`-opcode `Exo` Coding VM (`ExoToolSpec` + `JsonSchemaFrame` -> Held-Karp $2^N$ `.lark`, freeform `ExoEpistemicState` coalgebra, `RoseTree<ContextNode>` DOM (`Context ⊥ VCS`) with `MarkdownDoc` & `Collar4SplicePlan`, Parent-Hub `ActorScheduler` couplers, and `portia-sandbox` tool bridge).
- [`crates/cartridges/portia-garak/AGENTS.md`](crates/cartridges/portia-garak/AGENTS.md) — Static permanent-scope `.safetensors` honesty & anti-confabulation surgery (`Snowball`, `Misleading`, `PackageHallucination`), `sham_c1` matched-norm falsifiers, and `tree-sitter-rust` / Python AST import detectors.
- [`crates/cartridges/portia-sql/AGENTS.md`](crates/cartridges/portia-sql/AGENTS.md) — Multi-dialect (`SQLite`, `PostgreSQL`, `MySQL`) `sqlx` + `sea-schema` backend, `EpistemicPhaseState` causal grammar cartridge, programmatic ANSI SQL `.lark` assembler, `sqlparser` `BoundSqlStatement` binder, and `LiveSqlSessionDriver` (`WriteSqlConfirm` `Approve | Veto | Revise`).

### Tier 5 — `worlds/`
- [`crates/worlds/portia-exo-lab/AGENTS.md`](crates/worlds/portia-exo-lab/AGENTS.md) — Flight, gym, trace, and worker-pool execution for Exo experiments.
- [`crates/worlds/portia-lab/AGENTS.md`](crates/worlds/portia-lab/AGENTS.md) — Unified evaluation, surgical flight microscope, & trace CLI: `portia-lab nursery` (`ScenarioBranchTree` SQL & Rust AST evaluator + `--oracle-capture-out`), `portia-lab flight {start,resume,status,turn,ekg,fork,deflate,xray,stop}` (`FlightSession` warm breakpoint microscope, `flight_ekg.png`, `O(log_2 M)` `jj` bisect + `k_div` Phenomenon Vault, reset-clean `visit48` X-rays), `portia-lab gym` (`DeepSWE v1.1` `Canary-5` / `Dev-30` runner & `--patch-eval-spec` multi-arm A/B), and `portia-lab trace {status,tree,flares,sql,bisect,html}`.
- [`crates/worlds/portia-nursery/AGENTS.md`](crates/worlds/portia-nursery/AGENTS.md) — Seeded, partitioned operational SQLite stories, typed evidence and reference trajectories, branch calibration, shadow-SQLite grading, and archived fixture inspection. The standard bank contains 72 independent worlds across six families. Each world has three turns. Development, clarification controls and externally sourced transfer runs have separate score tables.
- [`crates/worlds/portia-worlds-extra/AGENTS.md`](crates/worlds/portia-worlds-extra/AGENTS.md) — SQL-free procedural worlds (`category/` discourse & reduction generators/oracles and `rust_ast/` typed-hole AST sessions).
- [`crates/worlds/portia-wsm/AGENTS.md`](crates/worlds/portia-wsm/AGENTS.md) — Sealed weight-space experiments, custody checks, and standalone CLI.

### Python workers and lab tools
- [`scripts/AGENTS.md`](scripts/AGENTS.md) — Dumb-tensor PyTorch + `llguidance` workers (`portia_qwen_stdio_worker.py`, `portia_inkling_stdio_worker.py`, `worker_common/`), `inkling_lab/` (`bundle_io.py` canonical 4-file `D1` Parquet/safetensors writer + `trace_queries.py`), `mech_interp/` (`scopes/` subspace/AtP*/2-hop receptor/DeltaNet lenses + `inkling_xray/` skeleton-true `48`-visit Cards 1..5 & `flight_ekg.png`), and `garak_lab/`.

### Top-Level Assets & Docs
- `grammars/` — Shared dialect-invariant ANSI SQL `.lark` template (`portable_sql_expr_core.lark`).
- `examples/` — Sample `.sqlite` databases (`bgp_incidents.sqlite`, `alpine_levain.sqlite`, `cloud_ops_production.sqlite`, `saas_workspace_billing.sqlite`, `xhard_noc_12tables.sqlite`, `xhard_orbital_20tables.sqlite`), strictly identifier-disjoint from `CalibrationTrain` and `HeldOutEval`. **WARNING (`0` Overfitting Rule):** `examples/*.sqlite` are strictly for interactive human `tui`/`repl` demos and `procedural_sql_suite` disjointness tests—**never** build or run autoresearch/evaluation loops against `examples/*.sqlite`; always evaluate and iterate against the full procedural generator (`portia-lab nursery --app sql`).
- `artifacts/` — Shipped compiled base-model cartridges (`portia_v3_unified_cartridge_{08b,2b,4b}_base.json` with `mode_grammars: {}` resolved dynamically at turn time, plus `garak_08b_static_cartridge.json`).
- `docs/` — Architectural decision records, requirements, workflow, and reference docs ([`docs/EXO_ARCHITECTURE_DECISIONS.md`](docs/EXO_ARCHITECTURE_DECISIONS.md) `ADR-01..ADR-15`, [`docs/PRD.md`](docs/PRD.md), [`docs/INTENDED_USAGE_AND_LAB_WORKFLOW.md`](docs/INTENDED_USAGE_AND_LAB_WORKFLOW.md), [`docs/REVIEWER_GUIDE.md`](docs/REVIEWER_GUIDE.md), [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md), [`docs/DSL_AND_HYLO.md`](docs/DSL_AND_HYLO.md), [`docs/ARCHITECTURE_AND_EXPLOITS.md`](docs/ARCHITECTURE_AND_EXPLOITS.md), [`docs/EVAL_APPENDIX.md`](docs/EVAL_APPENDIX.md), [`docs/VISION.md`](docs/VISION.md)).
