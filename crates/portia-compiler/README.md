# `portia-compiler` — All-Isometric 6-Organ `Circuit` Algebra, `EpistemicBus`, & `faer` + `Clarabel` Weight Compiler

`portia-compiler` compiles compositional weight-space [`Circuit`](src/ir/mod.rs) specifications into biasless 2-slot `SO(d)` `SwiGLU` neuron banks using SIMD/Rayon linear algebra (`faer 0.24`), [`Clarabel`](https://github.com/oxfordcontrol/Clarabel.rs) interior-point second-order cone programming (`SOCP`), submerged `GQA` address-bus pointer routing + 4-axis [`EpistemicBus`](src/ir/epistemic_bus.rs) tagging, Lie-algebra $\mathfrak{so}(d)$ generator coalescing, and white-box concolic `MAP-Elites` boundary exploration—keeping every `.rs` module strictly `<= 350` lines.

---

## 1. Module Map (`<= 350` LOC per file)

| Module | Role |
| :--- | :--- |
| **[`src/numerics/`](src/numerics/mod.rs)** | `StateMatrix`, `faer` thin-SVD [`OrthonormalSubspace`](src/numerics/subspace.rs), manifold-exact [`SubmergedFiberFrame`](src/numerics/sod.rs) (`StiefelChordalFrame`) & [`ChordalAngleRad`](src/numerics/sod.rs) $\operatorname{SO}(d)$ 2-frames with 1-ULP `bf16` nullspace polish, and pure-Rust `.safetensors` readers ([`safetensors_io.rs`](src/numerics/safetensors_io.rs)). |
| **[`src/discovery/`](src/discovery/mod.rs)** | Contextual chordal-secant suppressor discovery ([`DownstreamSwigluBlock`](src/discovery/mod.rs)) and role-asymmetric submerged GQA pointer routing + 4-axis [`EpistemicCodebook`](src/discovery/epistemic_codebook.rs) inside $\ker(\mathbf{W}_V) \cap \ker(\mathbf{W}_{U,\text{top}})$ ([`gqa_bus.rs`](src/discovery/gqa_bus.rs)). |
| **[`src/phase_mmu.rs`](src/phase_mmu.rs)**, **[`src/phase_mmu/dc_slots.rs`](src/phase_mmu/dc_slots.rs)**, & **[`src/phase_mmu/cursor_slots.rs`](src/phase_mmu/cursor_slots.rs)** | **Deterministic Phase-Multiplexed 4-Color `ASID` MMU:** Compiles `7` host-known phase banks (`Prefill:Schema`, `Prefill:User`, `Prefill:ToolObs`, `ModePlan:Read`, `ModePayload:Read`, `ModePlan:Result`, `ModePayload:Result`) into **just `2` physical `SwiGLU` neuron slots (`M -> M + 2`)** using either DC-carrier constant-on slots or `Clarabel` intra-phase 1-token Kronecker cursor diodes (`< 1e-13` `f64` `W_V` bleed). |
| **[`src/solvers/`](src/solvers/mod.rs)** | `AlphaEdit` (`StrictZeroCone`) & `AlphaEdit+` (`BoundedSocSlack`) sparse diagonal-`P` `Clarabel` SOCP solvers ([`conic_qp.rs`](src/solvers/conic_qp.rs)) with exact orthonormal row-space reduction $\mathbf{w} = \mathbf{U}\mathbf{z}$ ([`conic_subspace.rs`](src/solvers/conic_subspace.rs)), 2-slot unipolar/ternary `SO(d)` Stiefel pairs ([`clarabel_ternary.rs`](src/solvers/clarabel_ternary.rs)), `DeltaNetControl` `DecayScrub` & `WriteShield` solvers ([`deltanet_scrub.rs`](src/solvers/deltanet_scrub.rs), [`deltanet_control.rs`](src/solvers/deltanet_control.rs)), and sign-fixed contrastive [`ReflexGateClamp`](src/solvers/mlp_control.rs) (`ReflexClampAudit`). |
| **[`src/ir/`](src/ir/mod.rs)** & **[`src/lowering/`](src/lowering/mod.rs)** | Stack-safe `recursion` `MappableFrame` [`Circuit`](src/ir/mod.rs) (`CircuitFrame`, `WireLeaf`), hygienic [`Locus`](src/ir/handles.rs) / [`Axis`](src/ir/handles.rs) / [`KeySpanLocus`](src/ir/handles.rs) handles, first-class [`EpistemicBus`](src/ir/epistemic_bus.rs), 6-variant isometric [`Organ`](src/ir/organ.rs) (`ResidualRotation`, `SubmergedPointer`, `EpistemicStamp`, `EpistemicRead`, `DeltaNetControl`, `ReflexGateClamp`), scope witnesses ([`ScopedCircuit<S>`](src/ir/scope_types.rs): `StaticPermanentScope`, `DynamicSpanScope`), static [`CapturePlan`](src/ir/capture_plan.rs), $\mathfrak{so}(d)$ Lie-algebra coalescer & static-first register allocator ([`regalloc.rs`](src/ir/regalloc.rs), [`lowering/coalesce.rs`](src/lowering/coalesce.rs)), and Kleisli `compile_circuit_staged` ([`lowering/staged.rs`](src/lowering/staged.rs)) emitting [`WireCartridgeManifestJson`](src/wire.rs). |
| **[`src/concolic/`](src/concolic/mod.rs)** | White-box [`ConcolicDiodeLens`](src/concolic/mod.rs) (`cliff_margin = w_gate · x`) & 4-axis $\ker(w_{\text{gate}}) \cap \ker(\mathbf{W}_{U,\text{top}})$ `MAP-Elites` archive for discrete structured boundary fuzzing. |

---

## 2. Quick Verification & Dyno Commands

```bash
# Unit & invariant test suites (enforcing <= 350 LOC per file, Lie coalescing, wire roundtrips, and < 1e-12 W_V isolation):
cargo test -p portia-compiler

# Pure-Rust faer thin-SVD, Clarabel sparse SOCP, EpistemicBus codebook, & Qwen3.5 .safetensors compilation dyno:
cargo run --release -p portia-compiler --example compiler_dyno
```
