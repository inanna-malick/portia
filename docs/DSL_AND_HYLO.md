# Algebraic Rust eDSLs, 6-Organ `Circuit` Algebra, & Hylomorphic Compilation

> Back to **[`README.md`](../README.md)** · See also: **[`docs/HOW_IT_WORKS.md`](HOW_IT_WORKS.md)** · **[`docs/EVAL_APPENDIX.md`](EVAL_APPENDIX.md)** · **[`docs/ARCHITECTURE_AND_EXPLOITS.md`](ARCHITECTURE_AND_EXPLOITS.md)** · **[`docs/VISION.md`](VISION.md)**

---

## 1. Commuting Homomorphism Squares (`Define ⊥ Compose ⊥ Link`)

Under the hood, [`crates/portia-core/src/hylo.rs`](../crates/portia-core/src/hylo.rs) and [`crates/portia-compiler/src/ir/mod.rs`](../crates/portia-compiler/src/ir/mod.rs) use the [`recursion`](https://docs.rs/recursion/latest/recursion/) crate (`expand_and_collapse`, `try_expand_and_collapse`, and `collapse_frames` over `MappableFrame`) to compile symbolic specifications directly into verified 2-slot `SO(d)` weight circuits across commuting homomorphism squares:

1. **Epistemic Regimes & Compositional `Circuit`s to `Clarabel` Conic Weight Manifests ([`crates/portia-core/src/pocket_dsl/mod.rs`](../crates/portia-core/src/pocket_dsl/mod.rs), [`crates/portia-compiler/src/ir/mod.rs`](../crates/portia-compiler/src/ir/mod.rs), & [`crates/portia-compiler/src/lowering/mod.rs`](../crates/portia-compiler/src/lowering/mod.rs)):**
   $$\text{decode}_{\text{mode}}\!\big(\text{MLP}_{W_0 \oplus \Delta W}(\mathbf{x}_s)\big) \;=\; \text{select\_mode}(R, s) \quad \forall s \in \text{PocketObsState}$$
   Lowers Futamura-specialized epistemic regime formulas ([`RegimeExpr`](../crates/portia-core/src/pocket_dsl/mod.rs)) and hygienic [`Locus`](../crates/portia-compiler/src/ir/handles.rs) / [`Axis`](../crates/portia-compiler/src/ir/handles.rs) / [`KeySpanLocus`](../crates/portia-compiler/src/ir/handles.rs) / [`EpistemicBus`](../crates/portia-compiler/src/ir/epistemic_bus.rs) wires into [`ScopedCircuit<DynamicSpanScope>`](../crates/portia-compiler/src/ir/scope_types.rs) & [`Circuit`](../crates/portia-compiler/src/ir/mod.rs) (`compile_circuit` / `compile_circuit_staged`), coalescing co-triggered same-layer leaves in $\mathfrak{so}(d)$ (`allocate_neural_registers` + `compile_coalesced_group`), allocating disjoint 2-slot `SubmergedFiberFrame` pairs, and verifying forward `bf16` SwiGLU bisimulation ([`verify_wire_cartridge_bisimulation`](../crates/portia-compiler/src/cartridge_compile/bisimulation/mod.rs)).
2. **Monotonic Observation Lattice & Trace Diffing ([`crates/portia-core/src/pocket_dsl/mod.rs`](../crates/portia-core/src/pocket_dsl/mod.rs) & [`crates/portia-core/src/steward_coalgebra/mod.rs`](../crates/portia-core/src/steward_coalgebra/mod.rs)):**
   Unfolds reference agent trees (`Free`) in lockstep against stateful environment observations (`Cofree`) to verify monotonic invariants across all reachable future transitions (`prop_specialize_monotonic_invariants_valid_across_all_future_transitions`) alongside Kleene 3-valued relational AST evaluation ([`SqlPredicateAst`](../crates/portia-sql/src/relational_ast/mod.rs)).

---

## 2. Authoring & Specializing Regimes, 6-Organ `Circuit`s, and Relational ASTs in Rust

All embedded DSLs in `portia-core`, `portia-compiler`, and `portia-sql` implement `recursion::MappableFrame` and overload standard Rust operators (`!`, `&`, `|`, `>>`) so you can author, specialize, and compile new behaviors in pure Rust without stringly-typed cursor keys or manual slot-offset bookkeeping.

Run the standalone `faer` + `EpistemicBus` dyno and compiler test suites with:
```bash
cargo run --release -p portia-compiler --example compiler_dyno
cargo test -p portia-compiler
```

### Compositional `RegimeExpr`, 6-Organ `Circuit`, & `EpistemicBus` Authoring ([`crates/portia-compiler/src/ir/mod.rs`](../crates/portia-compiler/src/ir/mod.rs))

```rust
use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::scope_types::{DynamicSpanScope, ScopedCircuit};
use portia_compiler::ir::{
    Axis, Circuit, EpistemicBus, GqaWindow, HostSpan, Locus, NonEmptyHeads, Organ,
};
use portia_compiler::lowering::compile_circuit;
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_core::pocket_dsl::*;
use portia_core::{LayerIndex, Mode};
use portia_sql::relational_ast::col;

// 1. Epistemic Regime eDSL (`RegimeExpr`): build with !, &, |, >> and Futamura-specialize:
let regime = (!has_schema_probe() >> Mode::Probe)
    | (!candidates_observed() >> Mode::Read)
    | ((is_locked_or_denied() & !steward_decision_is(Some(true))) >> Mode::Ask)
    | (!post_write_verified() >> Mode::Write)
    | emit_mode(Mode::Result);

let ro_regime = regime.specialize_for_schema_invariants(true, false, false, true);
assert_eq!(ro_regime.active_modes(), vec![Mode::Read, Mode::Result]);

// 2. Hygienic opaque handles (`Locus` for 0/+θ, `Axis` for -θ/0/+θ, `EpistemicBus` for ker(W_V) tags):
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

// 3. Compositional SQL Predicate AST (`SqlPredicateAst`) with Kleene 3-valued truth:
let where_clause = col("delay_minutes").ge(30) & !col("change_freeze").eq_str("LOCKED");
assert_eq!(
    where_clause.render_sql(),
    "delay_minutes >= 30 AND NOT (change_freeze = 'LOCKED')"
);
```

---

## 3. Type-Level Exoskeleton & Lie-Algebra Coalescing (`ir/`, `numerics/sod.rs`, `lowering/`)

Beyond runtime `Clarabel` conic guarantees, `portia-compiler` and `portia-core` enforce physical and protocol invariants directly in Rust's type system (`|WireLeaf| == |ValidStates|`):

1. **Unified 6-Organ All-Isometric Algebra ([`ir/organ.rs`](../crates/portia-compiler/src/ir/organ.rs), [`ir/handles.rs`](../crates/portia-compiler/src/ir/handles.rs)):**
   Both unipolar [`Locus`](../crates/portia-compiler/src/ir/handles.rs) (`0 / +θ`) and bipolar [`Axis`](../crates/portia-compiler/src/ir/handles.rs) (`-θ / 0 / +θ`) handles drive all 6 isometric 2-slot [`Organ`](../crates/portia-compiler/src/ir/organ.rs) variants (`ResidualRotation`, `SubmergedPointer`, `EpistemicStamp`, `EpistemicRead`, `DeltaNetControl`, `ReflexGateClamp`), while [`KeySpanLocus`](../crates/portia-compiler/src/ir/handles.rs) is a distinct type for `t_key < t_cursor` natural-key spans (`PointerActuation::AttendNaturalKeys`).
2. **Sealed Causal Hardware Windows & Staged `CapturePlan` ([`GqaWindow`](../crates/portia-compiler/src/ir/gqa_window.rs), [`DeltaNetWindow`](../crates/portia-compiler/src/ir/organ.rs), [`DownstreamMlpTarget`](../crates/portia-compiler/src/ir/organ.rs), [`capture_plan.rs`](../crates/portia-compiler/src/ir/capture_plan.rs)):**
   `TryFrom`-validated window types enforce `upstream_mlp < target_layer` on construction and deserialization, while `circuit.capture_plan()` and `compile_circuit_staged` ([`lowering/staged.rs`](../crates/portia-compiler/src/lowering/staged.rs)) verify strict causal `Seq` ordering (`a >> b`) and `AfterUpstreamStages` activation provenance.
3. **Lie-Algebra $\mathfrak{so}(d)$ Coalescing & Static-First Disjoint Register Allocation ([`ir/regalloc.rs`](../crates/portia-compiler/src/ir/regalloc.rs), [`lowering/coalesce.rs`](../crates/portia-compiler/src/lowering/coalesce.rs)):**
   Co-triggered, co-mounted, co-inhibited same-layer leaves (`AllocatedCoalescedGroup`) sum their tangent generators in $T_{\mathbf{h}} S^{d-1}$ (deduplicating shared `(GqaWindow, head)` gate pullbacks idempotently, emitting `0` slots on exact inverse cancellation, and failing closed above `1.40 rad`), lowering `M` parallel leaves into **a single 2-slot [`SubmergedFiberFrame`](../crates/portia-compiler/src/numerics/sod.rs) pair**. Static slots reserve `[0 .. static_floor[layer])` before dynamic phase banks so `permanent_static ∩ dynamic_banks == ∅` holds across every layer.
4. **Manifold-Exact `SubmergedFiberFrame` & Role-Asymmetric `EpistemicBus` Nullspaces ([`numerics/sod.rs`](../crates/portia-compiler/src/numerics/sod.rs), [`discovery/gqa_bus.rs`](../crates/portia-compiler/src/discovery/gqa_bus.rs)):**
   `SubmergedFiberFrame::construct` rotates along the free-fiber small circle inside $\ker(\mathcal{Q}_{\text{forb}}^\top)$ (`0.0` radial leak + 1-ULP `bf16` coordinate-descent nullspace polish), while `EpistemicBus` builds role-asymmetric key (`ker(W_V ∪ W_U ∪ W_{K,rot})`) and query (`ker(W_V ∪ W_U ∪ mean(W_{Q,gate}) ∪ W_{Q,rot})`) bases.
5. **Static vs. Dynamic Scope & Wire Normalization Witnesses ([`ScopedCircuit<S>`](../crates/portia-compiler/src/ir/scope_types.rs), [`LotlNormalizedWireChunk`](../crates/portia-core/src/relay/mod.rs)):**
   `ScopedCircuit<StaticPermanentScope>` vs. `ScopedCircuit<DynamicSpanScope>` index harness-free `.safetensors` circuits separately from runtime `SpanCartridge` circuits, and `StdioQwenWorkerClient` requires `LotlNormalizedWireChunk` at compile time.

---

## 4. Crate-by-Crate Architecture (`0` Clippy Warnings)

| Component | Path | Core Responsibilities & Compile-Time Invariants |
| :--- | :--- | :--- |
| **`portia-core`** | [`crates/portia-core`](../crates/portia-core/src/lib.rs) | Canonical 6-mode vocabulary (`Mode`: natural BPE tokens `" PRO"`, `" READ"`, `" ASK"`, `" WRITE"`, `" RESULT"`, `" AB"`) and `RouteTag` (`<sql>`, `<to_user>`), phase-specialized `MountPolicy`, Single-Pen typestate [`RelayMachine`](../crates/portia-core/src/relay/mod.rs) & 3-phase [`SpanCartridge`](../crates/portia-core/src/relay/mod.rs) (`ModeLabel`, `PlanBody`, `PayloadBody`), canonical `TableSchema` & `ColumnSchema` ([`domain/`](../crates/portia-core/src/domain/mod.rs)), Qwen3.5 BPE `\n\n` (`271`) boundary healer ([`bpe.rs`](../crates/portia-core/src/bpe.rs)), stack-safe recursion engine & `RegimeExpr` eDSL ([`hylo.rs`](../crates/portia-core/src/hylo.rs), [`pocket_dsl/`](../crates/portia-core/src/pocket_dsl/mod.rs)), and lockstep Steward negotiation trace differ ([`steward_coalgebra/`](../crates/portia-core/src/steward_coalgebra/mod.rs)). |
| **`portia-compiler`** | [`crates/portia-compiler`](../crates/portia-compiler/src/lib.rs) | Unified `<= 350`-LOC 6-Organ `Circuit` compiler: `faer` thin-SVD subspaces ([`numerics/subspace.rs`](../crates/portia-compiler/src/numerics/subspace.rs)), manifold-exact [`SubmergedFiberFrame`](../crates/portia-compiler/src/numerics/sod.rs) + 1-ULP `bf16` polish, pure-Rust `.safetensors` readers ([`numerics/safetensors_io.rs`](../crates/portia-compiler/src/numerics/safetensors_io.rs)), contextual secant anti-echo & role-asymmetric `EpistemicCodebook` ([`discovery/mod.rs`](../crates/portia-compiler/src/discovery/mod.rs), [`discovery/gqa_bus.rs`](../crates/portia-compiler/src/discovery/gqa_bus.rs)), 7-bank/2-slot phase-multiplexed `ASID` MMU ([`phase_mmu.rs`](../crates/portia-compiler/src/phase_mmu.rs)), `Clarabel` SOCP solvers ([`solvers/conic_qp.rs`](../crates/portia-compiler/src/solvers/conic_qp.rs), [`solvers/clarabel_ternary.rs`](../crates/portia-compiler/src/solvers/clarabel_ternary.rs)), `DeltaNetControl` & `ReflexGateClamp` solvers ([`solvers/deltanet_control.rs`](../crates/portia-compiler/src/solvers/deltanet_control.rs), [`solvers/mlp_control.rs`](../crates/portia-compiler/src/solvers/mlp_control.rs)), [`Circuit`](../crates/portia-compiler/src/ir/mod.rs) / [`EpistemicBus`](../crates/portia-compiler/src/ir/epistemic_bus.rs) / [`regalloc.rs`](../crates/portia-compiler/src/ir/regalloc.rs) / [`lowering/coalesce.rs`](../crates/portia-compiler/src/lowering/coalesce.rs), [`ConcolicDiodeLens`](../crates/portia-compiler/src/concolic/mod.rs), and [`WireCartridgeManifestJson`](../crates/portia-compiler/src/wire.rs). |
| **`portia-sql`** | [`crates/portia-sql`](../crates/portia-sql/src/lib.rs) | Multi-DB `sqlx` + `sea-schema` relational backend ([`backend/`](../crates/portia-sql/src/backend/mod.rs): `SqlxMultiDbBackend` across SQLite, PostgreSQL, and MySQL, 7 `CanonicalSqlType` column types, dialect-invariant `SHOW TABLES;` / `DESCRIBE <table>;` formatting), read/write provenance & shadow-diff helpers ([`engine/`](../crates/portia-sql/src/engine/mod.rs): `sqlparser` AST & SQLite bytecode provenance, transaction rollback, shadow database diffs), [`RelationalSchemaGraph`](../crates/portia-sql/src/relational_ast/mod.rs) & Kleene 3-valued `SqlPredicateAst`, `164`-line [`grammars/portable_sql_dml.lark`](../grammars/portable_sql_dml.lark) + prompt-blind causal [`EpistemicSqlGrammarCartridge`](../crates/portia-sql/src/grammar_trie/mod.rs), `EpistemicBus` + `SubmergedPointer` SQL bridge ([`v2_pointer_bridge.rs`](../crates/portia-sql/src/v2_pointer_bridge.rs)), and DDL normalizer ([`schema_normalizer.rs`](../crates/portia-sql/src/schema_normalizer.rs)). |
| **`portia-nursery` & `portia-garak`** | [`crates/portia-nursery`](../crates/portia-nursery/README.md) & [`crates/portia-garak`](../crates/portia-garak/README.md) | 7-axis `proptest` stress lattice ([`roguelite_lattice/`](../crates/portia-nursery/src/roguelite_lattice/mod.rs)), multilingual `ScenarioCoordinate`s & composable `sql_matrix` ([`nursery_scenario/`](../crates/portia-nursery/src/nursery_scenario/mod.rs)), 3-state ternary & `DeltaNetControl` rollback evaluators ([`v2_ternary_hylo.rs`](../crates/portia-nursery/src/v2_ternary_hylo.rs)), `tree-sitter-rust` + `syn` AST hole lens ([`rust_ast_lens/`](../crates/portia-nursery/src/rust_ast_lens/mod.rs)), and `Garak` `StaticPermanentScope` honesty specs + white-box concolic `MAP-Elites` explorer ([`v2_concolic.rs`](../crates/portia-garak/src/v2_concolic.rs)). |
| **`portia-lab`** | [`crates/portia-lab`](../crates/portia-lab/src/main.rs) | Lab & crèche runner (`nursery`, `sql-matrix`; [`nursery_cmd/`](../crates/portia-lab/src/nursery_cmd/mod.rs)), cleanroom Rust AST typed-hole driver ([`rust_driver/`](../crates/portia-lab/src/rust_driver/mod.rs)), and pure-Rust 3-stance simulated-user coalgebra ([`synth_user/`](../crates/portia-lab/src/synth_user/mod.rs)). |
| **`portia-tui` & `portia-rpc`** | [`crates/portia-tui`](../crates/portia-tui/src/lib.rs) & [`crates/portia-rpc`](../crates/portia-rpc/src/lib.rs) | Standalone `iocraft` multi-DB SQL workspace TUI ([`portia-tui`](../crates/portia-tui/src/lib.rs): aligned result tables, confirmation docks, `/rows` / `/x` / `/export` / `/tokens` / `/trace`) and stateful newline-delimited `JSON-RPC 2.0` session fleet server & Unix-socket client ([`portia-rpc`](../crates/portia-rpc/src/lib.rs): `ping`, `session.open`, `session.prompt`, `session.resume`, `session.inspect`, `session.list`, `session.reset`, `session.close`, `daemon.shutdown`). |
| **`portia-cli` + Stdio Worker** | [`crates/portia-cli`](../crates/portia-cli/src/main.rs) & [`scripts/portia_qwen_stdio_worker.py`](../scripts/portia_qwen_stdio_worker.py) | Thin daily-driver `clap-derive` CLI (`tui`, `repl`, `run`, `batch`, `inspect`, `session`, `rpc`, `compile`, `compile-garak`, `fingerprint`, `export-safetensors`, `verify-schedule`; [`main.rs`](../crates/portia-cli/src/main.rs); supports `--no-default-features` headless builds skipping `portia-tui`), cartridge compilers ([`compile.rs`](../crates/portia-cli/src/compile.rs), [`compile_garak.rs`](../crates/portia-cli/src/compile_garak.rs)), and streaming `.safetensors` exporter ([`export_safetensors.rs`](../crates/portia-cli/src/export_safetensors.rs)). |
