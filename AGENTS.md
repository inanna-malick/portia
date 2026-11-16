# Portia — Repository Map & Agent Guidelines (`AGENTS.md`)

Portia is a gradient-free weight-space compiler and database agent runtime for `Qwen3.5` base models (`0.8B-Base`, `2B-Base`, `4B-Base`, `9B-Base`). Instead of relying on system prompts or fine-tuning, Portia compiles behavioral policies directly into small `SwiGLU` MLP weight-slot patches ("cartridges") paired with stateful `llguidance` BPE token grammars.

Read this root index first, then read the `AGENTS.md` inside any crate you plan to modify.

---

## Core Engineering Rules

1. **Codebases Are Trees, Not Forests (Zero Parallel Saplings & Flinch Escalation):**
   - Before creating a new module, struct, CLI subcommand, or evaluation harness, inspect the crate's `AGENTS.md` and existing types.
   - When an existing engine or domain type lacks an axis, **widen the existing type and update its callers (`rustc` errors are free GPS)** rather than carving a sidecar path or parallel harness to avoid touching callers.
   - **Flinch Escalation (`Subagent -> Root Agent -> User`):** If grafting onto the real trunk crosses your assigned crate/file scope, overlaps an existing module you discovered, or hits a larger blast radius than expected, **stop and message the coordinating root agent (who will check in with the user)**—never silently carve a parallel path inside your assigned box to avoid touching outside callers.
   - Delete superseded internal code and backcompat aliases in the same change.
2. **Zero Prompt Stuffing on the Model Wire:**
   - Base-model runs emit raw `<|im_start|>user\n{prompt}<|im_end|>\n` followed by `<|im_start|>assistant\n<think>\n[MODE:`. Never add `<|im_start|>system` blocks, upfront schema dumps, or behavioral coaching hints into runtime user envelopes or `<tool_response>` payloads.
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

---

## Where to Graft New Work (Extension Map — Do Not Carve Parallel Paths)

| If you need to add or fix... | Graft onto this existing trunk | Never do this (anti-pattern) |
| :--- | :--- | :--- |
| **Phase/mode/bank types or single-pen framing** | `Mode` / `CartridgeBank` / `RelayMachine` in `crates/portia-core` | Do not invent parallel string tags or duplicate turn framing outside `portia-core` |
| **SQL syntax, quoting, composite PKs, or dialect quirks** | `grammars/portable_sql_*.lark` + `crates/portia-sql/src/grammar_trie/lark/` + `crates/portia-sql/src/bound_sql/` | Do not add prompt hints, regex post-filters, or fallback string patching |
| **Grammar / straddled-BPE token-partition verification** | `GrammarVerifier` & `GrammarAuditSuite` in `crates/lark-bpe-proptest` | Do not write ad-hoc per-crate `llguidance` matcher test loops |
| **Turn-order / premature-exit / confirmation guards** | `TaskEpistemicPhase` & `EpistemicSqlGrammarCartridge` in `crates/portia-sql/src/grammar_trie/cartridge/automaton.rs` | Do not bolt ad-hoc mode checks onto `portia-cli`, `portia-tui`, or `portia-lab` |
| **Non-convex / multi-regime mode or payload steering** | `Circuit::subcone_union` (`crates/portia-compiler/src/ir/`) + `V2SolverConfig::same_mode_sibling_rows` (`sibling_subcones.rs`) | Do not merge non-convex regimes into 1 hyperplane or weaken `bisimulation` |
| **New SQL schema stress axes, traps, or eval cases** | `RogueliteStressVector` (`roguelite_lattice`) + `ProceduralSqlWorld` / `BranchTaskKind` (`crates/portia-nursery`) | Do not create canned `N = 24` episode lists, handcoded trajectory scripts, or a second SQL world |
| **Natural-language prompt variety or eval sweeps** | `portia-lab nursery` (`crates/portia-lab/src/nursery_cmd/scenario_tree/` + `luna_rewriter.rs`) | Do not add a second `portia-lab` subcommand or English-word substring blacklists |
| **Worker KV/grammar span lifecycle** | `EpisodeMachine` + `replay.rs` (`crates/portia-runtime`) + `scripts/qwen_worker/engine.py` | Do not duplicate turn loops outside `EpisodeMachine` / `RelayMachine` |

---

## Two-Stage `SpanCartridge` Architecture

Portia separates **compile-time weight compilation** from **turn-time grammar specialization**, welding them together at runtime on exact BPE token boundaries:

1. **Stage 1 — Compile-Time Weight Slots (`crates/portia-compiler`):**
   - Compiled **once per base model checkpoint** (`0.8B`, `2B`, `4B`, `9B`) and **schema-agnostic** (reusable on any database without recompiling).
   - Maps unimodal `Locus` activation obligations (`OrientTrunk`, `ModePlan`, `ModePayload`) to coupled `SwiGLU` slot pairs (`w_gate, w_up, w_down`) via `Clarabel` conic SOCP + `SO(d)` chordal frames (`sibling_subcones`).
2. **Stage 2 — Turn-Time Epistemic Grammar (`crates/portia-sql`):**
   - `EpistemicSqlGrammarCartridge` (`TaskEpistemicPhase { TaskStart, Probing, DataObserved }`) tracks live session discovery (`SHOW TABLES;` -> `DESCRIBE <table>;` -> `SELECT` -> `Write / Ask / Result / Abstain`) and lowers discovered `TableSchema`s into dialect-invariant ANSI SQL `.lark` grammars (`< 2 ms` per turn via `llguidance`).
3. **Runtime Weld (`crates/portia-core` + `crates/portia-runtime` + `scripts/qwen_worker`):**
   - `RelayMachine` enforces single-pen ownership (`HarnessPen` deterministic framing vs. `RouterPen` / `PayloadPen` model generation) and mounts each `CartridgeBank` + `GrammarCartridgeSpec` on the exact same BPE cursor.

---

## Workspace Directory & 12-Crate Index

### Core Spine, Compiler, & Low-Level Utilities
- [`crates/portia-core/AGENTS.md`](crates/portia-core/AGENTS.md) — Shared domain types (`Mode`, `TableSchema`, `WriteConfirmState`), `CartridgeBank` / `MountPolicy` / `PenOwner`, `LayerIndex` / `TokenId`, `SpanCartridge`, and `RelayMachine` token-boundary state machine.
- [`crates/portia-compiler/AGENTS.md`](crates/portia-compiler/AGENTS.md) — Gradient-free `Circuit` IR, `faer` SVD/subspace numerics, two-sided `clarabel` SOCP + `sibling_subcones` `SwiGLU` solver, `DeltaNet` / `GQA` organs, `.safetensors` geometry sidecar hydration, and `bf16` bisimulation verification.
- [`crates/safetensors-surgeon/AGENTS.md`](crates/safetensors-surgeon/AGENTS.md) — Standalone bounded-memory (`8 MiB` mmap window) `.safetensors` shard reader and streaming 2D row/column widening + additive patch writer without PyTorch.
- [`crates/lark-bpe-proptest/AGENTS.md`](crates/lark-bpe-proptest/AGENTS.md) — Pure-Rust `llguidance` + `toktrie` BPE token-partition grammar verifier and `proptest` fuzzing harness.

### Runtime, Wire Protocol, SQL Engine, & User Interfaces
- [`crates/portia-runtime/AGENTS.md`](crates/portia-runtime/AGENTS.md) — Resumable `EpisodeMachine` coroutine, `EpistemicDomainEnv` trait, `StdioQwenWorkerClient` JSON-over-stdio transport, 4-span KV replay, and teacher-forced/on-policy calibration capture driver.
- [`crates/portia-sql/AGENTS.md`](crates/portia-sql/AGENTS.md) — Multi-dialect (`SQLite`, `PostgreSQL`, `MySQL`) `sqlx` + `sea-schema` backend, `TaskEpistemicPhase` causal grammar cartridge, programmatic ANSI SQL `.lark` assembler, `sqlparser` `BoundSqlStatement` binder, and `LiveSqlSessionDriver` (`WriteSqlConfirm` `Approve | Veto | Revise`).
- [`crates/portia-rpc/AGENTS.md`](crates/portia-rpc/AGENTS.md) — Newline-delimited `JSON-RPC 2.0` multi-session daemon (`--stdio` and Unix domain socket; `session.{open,prompt,resume,inspect,query,list,reset,close}`; zero MCP protocol).
- [`crates/portia-tui/AGENTS.md`](crates/portia-tui/AGENTS.md) — `tokio` + `iocraft` split-drawer fullscreen and `--inline` terminal UI, background SQL/worker actor, `WriteSqlConfirm` modal dock, `sqlparser` syntax highlighting, and CSV/JSON export.
- [`crates/portia-cli/AGENTS.md`](crates/portia-cli/AGENTS.md) — Daily-driver CLI (`run`, `repl`, `tui`, `inspect`, `batch`, `session`, `rpc`, `compile`, `compile-garak`, `export-safetensors`, `fingerprint`, `verify-schedule`).

### Procedural Worlds, Lab Evaluator, Static Anti-Confabulation, & Python Worker
- [`crates/portia-nursery/AGENTS.md`](crates/portia-nursery/AGENTS.md) — Partitioned (`CalibrationTrain` vs. `HeldOutEval`) `RogueliteStressVector` + `ProceduralSqlWorld` generator, $O(b^d)$ `ScenarioBranchTree` + counterfactual calibration fanout, shadow-SQLite `DbSnapshot` oracle, `hylo_shrinker` cliff finder, and `rust_ast_lens` `todo!()` hole sessions.
- [`crates/portia-lab/AGENTS.md`](crates/portia-lab/AGENTS.md) — Single `portia-lab nursery` runner: `--jobs` prewarmed worker pool, `ScenarioBranchTree` evaluator (`oracle`, `deterministic`, and `luna` / `openai` natural-language intent rewriter), `ForensicFailurePacket` retention + `--only-node` replay, counterfactual `--oracle-capture-out` harvester, and `LiveRustAstDailyDriver`.
- [`crates/portia-garak/AGENTS.md`](crates/portia-garak/AGENTS.md) — Static permanent-scope `.safetensors` honesty & anti-confabulation surgery (`Snowball`, `Misleading`, `PackageHallucination`), `sham_c1` matched-norm falsifiers, and `tree-sitter-rust` / Python AST import detectors.
- [`scripts/AGENTS.md`](scripts/AGENTS.md) — Dumb-tensor PyTorch + `llguidance` stdio worker (`portia_qwen_stdio_worker.py` / `qwen_worker/`) and `garak` GPU lab runner (`portia_six_organ_gpu_lab.py` / `garak_lab/`).

### Top-Level Assets & Docs
- `grammars/` — Shared dialect-invariant ANSI SQL `.lark` templates (`portable_sql_expr_core.lark`, `portable_sql_dml.lark`).
- `examples/` — Sample `.sqlite` databases (`bgp_incidents.sqlite`, `alpine_levain.sqlite`, `cloud_ops_production.sqlite`, `saas_workspace_billing.sqlite`, `xhard_noc_12tables.sqlite`, `xhard_orbital_20tables.sqlite`), strictly identifier-disjoint from `CalibrationTrain` and `HeldOutEval`.
- `artifacts/` — Shipped compiled base-model cartridges (`portia_v3_unified_cartridge_{08b,2b,4b}_base.json` with `mode_grammars: {}` resolved dynamically at turn time, plus `garak_08b_static_cartridge.json`).
- `docs/` — Focused reference docs (`HOW_IT_WORKS.md`, `DSL_AND_HYLO.md`, `ARCHITECTURE_AND_EXPLOITS.md`, `EVAL_APPENDIX.md`, `VISION.md`).
