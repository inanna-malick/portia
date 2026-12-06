# Two-Stage `SpanCartridge` Architecture, 6-Organ `Circuit` Algebra, & Hylomorphic Compilation

> Back to **[`README.md`](../README.md)** · See also: **[`docs/HOW_IT_WORKS.md`](HOW_IT_WORKS.md)** · **[`docs/EVAL_APPENDIX.md`](EVAL_APPENDIX.md)** · **[`docs/ARCHITECTURE_AND_EXPLOITS.md`](ARCHITECTURE_AND_EXPLOITS.md)** · **[`docs/VISION.md`](VISION.md)**

---

## 0. Two stages of specialization (`Compile-Time Circuit ⋉ Turn-Time Automaton`)

A [`SpanCartridge`](../crates/foundation/portia-core/src/relay/wire_spec.rs) pairs continuous residual-stream steering (`ΔW` slots) with discrete BPE logit masking (`llguidance` Lark / `LiteralSet`). Those two halves share **one** vocabulary and phase-addressing spine in [`portia-core`](../crates/foundation/portia-core/src/lib.rs)—[`Mode`](../crates/foundation/portia-core/src/lib.rs), [`RouteTag`](../crates/foundation/portia-core/src/lib.rs), [`CartridgeBank`](../crates/foundation/portia-core/src/mount_policy.rs) (`OrientTrunk`, `ModePlan(m)`, `ModePayload(m)`, `PrefillSegment(s)`), [`LayerIndex`](../crates/foundation/portia-core/src/coords/slot_types.rs), [`TokenId`](../crates/foundation/portia-core/src/coords/slot_types.rs), [`LoopSiteCoord`](../crates/foundation/portia-core/src/coords/loop_topology.rs), and [`SpanGrammarSource`](../crates/foundation/portia-core/src/relay/wire_spec.rs)—while staging compilation across **two distinct times**:

| Stage | Authoring Surface | Output Artifact | When It Runs | Why It Lives at This Stage |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 — Continuous Weight Space (`H > 0`)** | [`portia_compiler::ir::Circuit`](../crates/compiler/portia-compiler/src/ir/mod.rs) (`Locus` / `Axis` $\to$ `Organ` $\to$ `HostSpan`) | `WireCartridgeManifestJson` (`bf16` `(w_gate, w_up, w_down)` slot banks) | **Once per base checkpoint** (`CompileTime`: `0.8B`, `2B`, `4B`, `9B`) | **Schema-agnostic:** semantic routing (`OrientTrunk`), concise single-sentence planning (`ModePlan`), and DML verb/close-tag commitment (`ModePayload`) depend on model geometry, *not* table names—so one compiled cartridge works on **any** SQLite/Postgres/MySQL database with zero per-DB weight compilation. |
| **Stage 2 — Discrete Token Boundary (`H = 0`)** | [`PayloadGrammarAutomaton`](../crates/foundation/portia-core/src/relay/wire_spec.rs) + [`portable_sql_expr_core.lark`](../grammars/portable_sql_expr_core.lark) (e.g. [`EpistemicSqlGrammarCartridge`](../crates/cartridges/portia-sql/src/grammar_trie/cartridge/automaton.rs)) | [`GrammarCartridgeSpec`](../crates/foundation/portia-core/src/relay/wire_spec.rs) (`toktrie` BPE bitmask) | **Every turn (`< 2 ms` `TurnTime`)** — or statically via `HostSpan::with_mode_grammar` ([`SpanGrammarSource`](../crates/foundation/portia-core/src/relay/wire_spec.rs)) | **Turn-stateful:** legal modes, discovered tables, and typed column partitions change *inside* a live session as `SHOW TABLES;`, `DESCRIBE <table>;`, and operator `--approve / --revise / --deny` breakpoints advance. |

At runtime, [`RelayMachine`](../crates/foundation/portia-core/src/relay/machine.rs) welds Stage 1 and Stage 2 on the **exact same BPE token cursor** (`|ActivePen(t)| == 1`): opening `<sql>\n` simultaneously mounts `CartridgeBank::ModePayload(Read)` at the checkpoint’s target layer and activates `Mode::Read`'s specialized Lark grammar at `lm_head`, and `\n</sql>` detaches both together (`0` context tokens consumed, `0` DeltaNet washout). Fusing both into a single static compile-time file would force weight recompilation every time a user pointed `portia-cli` at a new database.

---

## 1. Commuting Homomorphism Squares (`Define ⊥ Compose ⊥ Link`)

Under the hood, [`crates/foundation/portia-core/src/hylo.rs`](../crates/foundation/portia-core/src/hylo.rs) and [`crates/compiler/portia-compiler/src/ir/mod.rs`](../crates/compiler/portia-compiler/src/ir/mod.rs) use the [`recursion`](https://docs.rs/recursion/latest/recursion/) crate (`expand_and_collapse`, `try_expand_and_collapse`, and `collapse_frames` over `MappableFrame`) to compile symbolic specifications directly into verified 2-slot `SO(d)` weight circuits across commuting homomorphism squares:

1. **Compositional 6-Organ `Circuit`s to `Clarabel` Conic Weight Manifests ([`crates/compiler/portia-compiler/src/ir/mod.rs`](../crates/compiler/portia-compiler/src/ir/mod.rs) & [`crates/compiler/portia-compiler/src/lowering/mod.rs`](../crates/compiler/portia-compiler/src/lowering/mod.rs)):**
   $$\text{decode}_{\text{mode}}\!\big(\text{MLP}_{W_0 \oplus \Delta W}(\mathbf{x}_s)\big) \;=\; m^*(s) \quad \forall s \in \mathcal{S}_{\text{capture}}$$
   Lowers hygienic [`Locus`](../crates/compiler/portia-compiler/src/ir/handles/mod.rs) / [`Axis`](../crates/compiler/portia-compiler/src/ir/handles/mod.rs) / [`KeySpanLocus`](../crates/compiler/portia-compiler/src/ir/handles/mod.rs) / [`EpistemicBus`](../crates/compiler/portia-compiler/src/ir/bus/mod.rs) wires into [`ScopedCircuit<DynamicSpanScope>`](../crates/compiler/portia-compiler/src/ir/scope_types.rs) & [`Circuit`](../crates/compiler/portia-compiler/src/ir/mod.rs) (`compile_circuit` / `compile_circuit_staged`), coalescing co-triggered same-layer leaves in $\mathfrak{so}(d)$ (`allocate_neural_registers` + `compile_coalesced_group`), allocating disjoint 2-slot `SubmergedFiberFrame` pairs, and verifying forward `bf16` SwiGLU bisimulation ([`verify_wire_cartridge_bisimulation`](../crates/compiler/portia-compiler/src/lowering/bisimulation/mod.rs)).
2. **Causal Provenance Lattice & Hylomorphic AST/Poset Folding ([`crates/foundation/portia-core/src/hylo.rs`](../crates/foundation/portia-core/src/hylo.rs), [`crates/cartridges/portia-sql/src/grammar_trie/mod.rs`](../crates/cartridges/portia-sql/src/grammar_trie/mod.rs), & [`crates/cartridges/portia-sql/src/relational_ast/mod.rs`](../crates/cartridges/portia-sql/src/relational_ast/mod.rs)):**
   Enforces causal `SHOW TABLES;` $\to$ `DESCRIBE <table>;` provenance gating in [`EpistemicSqlGrammarCartridge`](../crates/cartridges/portia-sql/src/grammar_trie/mod.rs) (`legal_modes()` + prompt-blind `portable_sql_expr_core.lark` masking) while stack-safe [`recursion`](https://docs.rs/recursion/latest/recursion/) hylomorphisms fold `Circuit` ASTs, compositional [`SqlPredicateAst`](../crates/cartridges/portia-sql/src/relational_ast/mod.rs) expressions, Rust AST hole merges, and 7-axis poset shrinkers.

---

## 2. Authoring 6-Organ `Circuit`s, `EpistemicBus` Channels, and Relational ASTs in Rust

All embedded DSLs in `portia-compiler` and `portia-sql` implement `recursion::MappableFrame` and overload standard Rust operators (`!`, `&`, `|`, `>>`) so you can author, stage, and compile new behaviors in pure Rust without stringly-typed cursor keys or manual slot-offset bookkeeping.

Run the standalone `faer` + `EpistemicBus` dyno and compiler test suites with:
```bash
cargo run --release -p portia-compiler --example compiler_dyno
cargo test -p portia-compiler
```

### Compositional 6-Organ `Circuit` & `EpistemicBus` Authoring ([`crates/compiler/portia-compiler/src/ir/mod.rs`](../crates/compiler/portia-compiler/src/ir/mod.rs))

```rust
use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::scope_types::{DynamicSpanScope, ScopedCircuit};
use portia_compiler::ir::{
    Axis, Circuit, EpistemicBus, GqaWindow, HostSpan, Locus, NonEmptyHeads, Organ,
};
use portia_compiler::lowering::compile_circuit;
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_core::{LayerIndex, Mode};
use portia_sql::relational_ast::col;

// 1. Hygienic opaque handles (`Locus` for 0/+θ, `Axis` for -θ/0/+θ, `EpistemicBus` for ker(W_V) tags):
let read_cursor = Locus::new();
let result_cursor = Locus::new();
let ask_dipole = Axis::new();
let schema_tok = Locus::new();
let think_tok = Locus::new();
let sql_cursor = Locus::new();

let win15 = GqaWindow::before_gqa(LayerIndex::new(15))?;
let bus = EpistemicBus::new(win15, NonEmptyHeads::try_new([0, 1])?);

// `high | low` (`Circuit::inhibits`) propagates `-8.0` reverse-bias clamps onto `low`,
// `>>` (`Circuit::then`) enforces causal `upstream < downstream` staged capture provenance,
// and `&` (`Circuit::and`) coalesces co-triggered same-layer leaves in `so(d)` (`<= 2` slots):
let orient_router = (read_cursor
    .rotates_to(LayerIndex::new(22), v_read, ChordalAngleRad::new(0.45))
    .named("read_before_result")
    | result_cursor
        .rotates_to(LayerIndex::new(22), v_result, ChordalAngleRad::new(0.45))
        .named("emit_result"))
    .mounted_on(HostSpan::orient_trunk());

let provenance_bridge = (bus.stamp(EpistemicAxis::Provenance, schema_tok, ChordalAngleRad::new(0.42))
    & bus.stamp(EpistemicAxis::Verification, think_tok, ChordalAngleRad::new(0.42)))
    .mounted_on(HostSpan::permanent_static())
    & bus
        .try_read(
            EpistemicAxis::Provenance - 0.75 * EpistemicAxis::Verification,
            sql_cursor,
            ChordalAngleRad::new(0.45),
        )?
        .mounted_on(HostSpan::mode_payload(Mode::Read));

let ask_ternary = ask_dipole
    .drives(Organ::ResidualRotation {
        layer: LayerIndex::new(22),
        target_dir: v_ask_axis,
        angle: ChordalAngleRad::new(0.35),
    })
    .mounted_on(HostSpan::mode_payload(Mode::Ask));

let circuit: Circuit = (provenance_bridge >> orient_router) & ask_ternary;
let _plan = circuit.capture_plan()?; // Static topological DAG check before touching GPU/Clarabel!
let scoped = ScopedCircuit::<DynamicSpanScope>::new_dynamic(circuit);
let compiled = compile_circuit(&scoped.circuit, &registry, &geom)?;

// 2. Compositional SQL Predicate AST (`SqlPredicateAst`) rendered for database execution:
let where_clause = col("delay_minutes").ge(30) & !col("change_freeze").eq_str("LOCKED");
assert_eq!(
    where_clause.render_sql(),
    "delay_minutes >= 30 AND NOT (change_freeze = 'LOCKED')"
);
```

The Rust frontend combines `SharedEpistemicCore` with a `ModelScaleTier` for 0.8B, 2B, 4B or 9B. It verifies stage order through `circuit.capture_plan()`. Given a calibration capture, `portia-cli compile --emit-circuit-plan --input-json capture.json --out-json plan.json` writes a `LoweredSqlCircuitPlan`. [Scale recipe](../crates/cartridges/portia-sql-recipes/src/)

Run `portia-cli compile --input-json capture.json --compilation-mode wind-tunnel-rapid --out-json manifest.json` for a targeted fit. Rust resolves the physical receivers and assigns fit and guard evidence by world. The PyTorch fitter reads keyed activations, residuals and checkpoint geometry, then returns numerical coefficients and measurements. Rust checks the coefficients on the captured rows, including BF16 writes and OFF-cursor leakage, before publishing the manifest. For an offline fit, add `--emit-fit-request`, run the numerical worker on that request, and pass the archived `--fit-request` and `--fit-response` to the same compile command. The X-ray workbench consumes the resulting manifest and activations. [Fit planner](../crates/compiler/portia-compiler/src/cartridge_compile/gpu_fit/mod.rs) · [Numerical worker](../scripts/mech_interp/circuit_gpu_fitter/worker.py) · [Workbench](../scripts/portia_mech_interp_workbench.py)

---

## 3. Type-Level Exoskeleton & Lie-Algebra Coalescing (`ir/`, `numerics/sod.rs`, `lowering/`)

Beyond runtime `Clarabel` conic guarantees, `portia-compiler` and `portia-core` enforce physical and protocol invariants directly in Rust's type system (`|WireLeaf| == |ValidStates|`):

1. **Unified 6-Organ All-Isometric Algebra ([`ir/organ.rs`](../crates/compiler/portia-compiler/src/ir/organ.rs), [`ir/handles/mod.rs`](../crates/compiler/portia-compiler/src/ir/handles/mod.rs)):**
   Both unipolar [`Locus`](../crates/compiler/portia-compiler/src/ir/handles/mod.rs) (`0 / +θ`) and bipolar [`Axis`](../crates/compiler/portia-compiler/src/ir/handles/mod.rs) (`-θ / 0 / +θ`) handles drive all 6 isometric 2-slot [`Organ`](../crates/compiler/portia-compiler/src/ir/organ.rs) variants (`ResidualRotation`, `SubmergedPointer`, `EpistemicStamp`, `EpistemicRead`, `DeltaNetControl`, `ReflexGateClamp`), while [`KeySpanLocus`](../crates/compiler/portia-compiler/src/ir/handles/mod.rs) is a distinct type for `t_key < t_cursor` natural-key spans (`PointerActuation::AttendNaturalKeys`).
2. **Sealed Causal Hardware Windows & Staged `CapturePlan` ([`GqaWindow`](../crates/compiler/portia-compiler/src/ir/gqa/mod.rs), [`DeltaNetWindow`](../crates/compiler/portia-compiler/src/ir/organ.rs), [`DownstreamMlpTarget`](../crates/compiler/portia-compiler/src/ir/organ.rs), [`capture_plan.rs`](../crates/compiler/portia-compiler/src/ir/capture_plan.rs)):**
   `TryFrom`-validated window types enforce `upstream_mlp < target_layer` on construction and deserialization, while `circuit.capture_plan()` and `compile_circuit_staged` ([`lowering/staged.rs`](../crates/compiler/portia-compiler/src/lowering/staged.rs)) verify strict causal `Seq` ordering (`a >> b`) and `AfterUpstreamStages` activation provenance.
3. **Lie-Algebra $\mathfrak{so}(d)$ Coalescing & Static-First Disjoint Register Allocation ([`ir/regalloc/mod.rs`](../crates/compiler/portia-compiler/src/ir/regalloc/mod.rs), [`lowering/extract/coalesce.rs`](../crates/compiler/portia-compiler/src/lowering/extract/coalesce.rs)):**
   Co-triggered, co-mounted, co-inhibited same-layer leaves (`AllocatedCoalescedGroup`) sum their tangent generators in $T_{\mathbf{h}} S^{d-1}$ (deduplicating shared `(GqaWindow, head)` gate pullbacks idempotently, emitting `0` slots on exact inverse cancellation, and failing closed above `1.40 rad`), lowering `M` parallel leaves into **a single 2-slot [`SubmergedFiberFrame`](../crates/compiler/portia-numerics/src/sod.rs) pair**. Static slots reserve `[0 .. static_floor[layer])` before dynamic phase banks so `permanent_static ∩ dynamic_banks == ∅` holds across every layer.
4. **Manifold-Exact `SubmergedFiberFrame` & Role-Asymmetric `EpistemicBus` Nullspaces ([`numerics/sod.rs`](../crates/compiler/portia-numerics/src/sod.rs), [`discovery/gqa_bus/mod.rs`](../crates/compiler/portia-compiler/src/discovery/gqa_bus/mod.rs)):**
   `SubmergedFiberFrame::construct` rotates along the free-fiber small circle inside $\ker(\mathcal{Q}_{\text{forb}}^\top)$ (`< 1e-12` `f64` free-fiber leak before quantization, and `~1e-4..1e-2` post-`bf16` forbidden-subspace leak after 1-ULP `bf16` coordinate-descent nullspace polish under `DEFAULT_POST_BF16_FORBIDDEN_LEAK_CEILING = 0.05`), while `EpistemicBus` builds role-asymmetric key (`ker(W_V ∪ W_U ∪ W_{K,rot})`) and query (`ker(W_V ∪ W_U ∪ mean(W_{Q,gate}) ∪ W_{Q,rot})`) bases.
5. **Static vs. Dynamic Scope & Wire Normalization Witnesses ([`ScopedCircuit<S>`](../crates/compiler/portia-compiler/src/ir/scope_types.rs), [`LotlNormalizedWireChunk`](../crates/foundation/portia-core/src/relay/mod.rs)):**
   `ScopedCircuit<StaticPermanentScope>` vs. `ScopedCircuit<DynamicSpanScope>` index harness-free `.safetensors` circuits separately from runtime `SpanCartridge` circuits, and `StdioQwenWorkerClient` requires `LotlNormalizedWireChunk` at compile time.

---

## 4. Crate-by-Crate Architecture

| Component | Path | Core Responsibilities & Compile-Time Invariants |
| :--- | :--- | :--- |
| **`portia-core`** | [`crates/foundation/portia-core`](../crates/foundation/portia-core/src/lib.rs) | Canonical 6-mode vocabulary (`Mode`: natural BPE tokens `" Probe"`, `" Read"`, `" Ask"`, `" Write"`, `" Result"`, `" Hold"`) and `RouteTag` (`<sql>`, `<to_user>`, `<result>`), phase-specialized `CartridgeBank` & `HostSpan` mounts, Single-Pen typestate [`RelayMachine`](../crates/foundation/portia-core/src/relay/mod.rs) & 3-phase [`SpanCartridge`](../crates/foundation/portia-core/src/relay/mod.rs) (`ModeLabel`, `PlanBody`, `PayloadBody`), canonical `TableSchema` & `ColumnSchema` ([`schema/`](../crates/cartridges/portia-sql/src/schema/catalog.rs)), Qwen3.5 BPE `\n\n` (`271`) boundary healer ([`bpe.rs`](../crates/foundation/portia-core/src/bpe.rs)), and stack-safe `recursion` hylomorphism kernel ([`hylo.rs`](../crates/foundation/portia-core/src/hylo.rs)). |
| **`portia-compiler`** | [`crates/compiler/portia-compiler`](../crates/compiler/portia-compiler/src/lib.rs) | Unified 6-Organ `Circuit` compiler: `faer` thin-SVD subspaces ([`numerics/subspace.rs`](../crates/compiler/portia-numerics/src/subspace.rs)), manifold-exact [`SubmergedFiberFrame`](../crates/compiler/portia-numerics/src/sod.rs) + 1-ULP `bf16` polish, pure-Rust `.safetensors` readers ([`numerics/checkpoint/`](../crates/compiler/portia-compiler/src/numerics/checkpoint/mod.rs)), contextual secant anti-echo & role-asymmetric `EpistemicCodebook` ([`discovery/`](../crates/compiler/portia-compiler/src/discovery/mod.rs)), 7-bank/2-slot phase-multiplexed `ASID` MMU ([`phase_mmu/`](../crates/compiler/portia-compiler/src/phase_mmu/mod.rs)), `Clarabel` SOCP solvers ([`solvers/conic/`](../crates/compiler/portia-compiler/src/solvers/conic/mod.rs), [`solvers/swiglu/`](../crates/compiler/portia-compiler/src/solvers/swiglu/mod.rs)), `DeltaNetControl` & `ReflexGateClamp` solvers ([`solvers/deltanet/`](../crates/compiler/portia-compiler/src/solvers/deltanet/mod.rs), [`solvers/mlp/`](../crates/compiler/portia-compiler/src/solvers/mlp/mod.rs)), [`Circuit`](../crates/compiler/portia-compiler/src/ir/mod.rs) / [`regalloc/`](../crates/compiler/portia-compiler/src/ir/regalloc/mod.rs) / [`lowering/`](../crates/compiler/portia-compiler/src/lowering/mod.rs), [`ConcolicDiodeLens`](../crates/compiler/portia-compiler/src/concolic/mod.rs), and [`WireCartridgeManifestJson`](../crates/compiler/portia-compiler/src/wire/mod.rs). |
| **`portia-sql`** | [`crates/cartridges/portia-sql`](../crates/cartridges/portia-sql/src/lib.rs) | Multi-DB `sqlx` + `sea-schema` relational backend ([`backend/`](../crates/cartridges/portia-sql/src/backend/mod.rs): `SqlxMultiDbBackend` across SQLite, PostgreSQL, and MySQL, 7 `CanonicalSqlType` column types, dialect-invariant `SHOW TABLES;` / `DESCRIBE <table>;` formatting), read/write provenance & shadow-diff helpers ([`engine/`](../crates/cartridges/portia-sql/src/engine/mod.rs): `sqlparser` AST & SQLite bytecode provenance, transaction rollback, shadow database diffs), [`RelationalSchemaGraph`](../crates/cartridges/portia-sql/src/relational_ast/mod.rs) & compositional `SqlPredicateAst`, [`grammars/portable_sql_expr_core.lark`](../grammars/portable_sql_expr_core.lark) + prompt-blind causal [`EpistemicSqlGrammarCartridge`](../crates/cartridges/portia-sql/src/grammar_trie/mod.rs), zero-leak foreign-key `RoPE`-passthrough query deltas and `NoPe16Codebook` query-selector nullspaces ([`recipes/elaborate/fk_query.rs`](../crates/cartridges/portia-sql-recipes/src/elaborate/fk_query.rs)), and DDL normalizer ([`schema_normalizer.rs`](../crates/cartridges/portia-sql/src/schema_normalizer.rs)). |
| **`portia-exo` & `portia-runtime`** | [`crates/cartridges/portia-exo`](../crates/cartridges/portia-exo/src/lib.rs) & [`crates/runtime/portia-runtime`](../crates/runtime/portia-runtime/src/lib.rs) | `Inkling-2-Mini` (`Inkling2Loop`) 13-opcode Exocortex ISA runtime (`Fork` / `OctoMerge` / `Rewind` / `Fold` over `jj` workspaces + `kv_slot` snapshots in [`portia-exo`](../crates/cartridges/portia-exo/src/lib.rs)) and shared worker/coroutine episode driver ([`portia-runtime`](../crates/runtime/portia-runtime/src/lib.rs)). |
| **`portia-nursery`** | [SQL nursery](../crates/worlds/portia-nursery) | Unified procedural SQL world, combinator oracle and product-poset shrinking over `RogueliteStressVector` and a modifier-card set. |
| **`portia_worlds_extra::rust_ast`** | [Rust AST lab](../crates/worlds/portia-worlds-extra/src/rust_ast) | Isolated experimental Rust hole sessions, ternary tree evaluation and AST driver. |
| **`portia-garak`** | [Garak](../crates/cartridges/portia-garak) | Static single-layer honesty experiments and concolic exploration. |
| **`safetensors-surgeon` & `lark-bpe-proptest`** | [`crates/foundation/safetensors-surgeon`](../crates/foundation/safetensors-surgeon/src/lib.rs) & [`crates/foundation/lark-bpe-proptest`](../crates/foundation/lark-bpe-proptest/src/lib.rs) | Streaming `mmap` `.safetensors` checkpoint exporter (`Qwen3.5` SwiGLU & `Inkling2Loop` MXFP8 / `SoftcappedSwiGLU` / `ShortConv`) and property-based `llguidance` BPE Lark verifier. |
| **`portia-lab`** | [`crates/worlds/portia-lab`](../crates/worlds/portia-lab/src/main.rs) | Interactive `FlightSession` surgical microscope (`portia-lab flight`), containerized SWE gym (`portia-lab gym`), unified `D1` Parquet/safetensors trace deck (`portia-lab trace`), procedural SQL scenario-tree evaluator (`portia-lab nursery`), `tokio` worker pool ([`worker_pool.rs`](../crates/worlds/portia-exo-lab/src/worker_pool.rs)), and simulated-user coalgebra ([`synth_user/`](../crates/worlds/portia-lab/src/synth_user/mod.rs)). |
| **`portia-tui` & `portia-rpc`** | [`crates/runtime/portia-tui`](../crates/runtime/portia-tui/src/lib.rs) & [`crates/runtime/portia-rpc`](../crates/runtime/portia-rpc/src/lib.rs) | Standalone `iocraft` multi-DB SQL workspace TUI ([`portia-tui`](../crates/runtime/portia-tui/src/lib.rs): aligned result tables, confirmation docks, `/rows` / `/x` / `/export` / `/tokens` / `/trace`) and stateful newline-delimited `JSON-RPC 2.0` session fleet server & `tokio` Unix-socket client ([`portia-rpc`](../crates/runtime/portia-rpc/src/lib.rs): `ping`, `session.open`, `session.prompt`, `session.resume`, `session.inspect`, `session.query`, `session.list`, `session.reset`, `session.close`, `daemon.shutdown`). |
| **`portia-cli` + Stdio Worker** | [`crates/runtime/portia-cli`](../crates/runtime/portia-cli/src/main.rs) & [`scripts/portia_qwen_stdio_worker.py`](../scripts/portia_qwen_stdio_worker.py) | Thin daily-driver `clap-derive` CLI (`tui`, `repl`, `run`, `batch`, `inspect`, `session`, `rpc`, `compile`, `compile-garak`, `fingerprint`, `export-safetensors`, `verify-schedule`; [`main.rs`](../crates/runtime/portia-cli/src/main.rs); supports `--no-default-features` headless builds skipping `portia-tui`) and cartridge compilers ([`cli_commands/compile_cmds.rs`](../crates/runtime/portia-cli/src/cli_commands/compile_cmds.rs), [`compile_garak/`](../crates/runtime/portia-cli/src/compile_garak/mod.rs)). |
