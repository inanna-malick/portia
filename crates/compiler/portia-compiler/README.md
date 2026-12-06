# `portia-compiler` — All-Isometric 6-Organ `Circuit` Algebra, `EpistemicBus`, & `faer` + `Clarabel` Weight Compiler

`portia-compiler` compiles compositional weight-space [`Circuit`](src/ir/mod.rs) specifications into biasless 2-slot `SO(d)` `SwiGLU` neuron banks using SIMD/Rayon linear algebra (`faer 0.24`), [`Clarabel`](https://github.com/oxfordcontrol/Clarabel.rs) interior-point second-order cone programming (`SOCP`), submerged `GQA` address-bus pointer routing + 4-axis [`EpistemicBus`](src/ir/bus/mod.rs) tagging, Lie-algebra $\mathfrak{so}(d)$ generator coalescing, and white-box concolic `MAP-Elites` boundary exploration.

---

## 1. Compiler Pass & Module Map

| Room | Role |
| :--- | :--- |
| **[`src/numerics/`](src/numerics/mod.rs)** | `StateMatrix`, `faer` thin-SVD [`OrthonormalSubspace`](../portia-numerics/src/subspace.rs), manifold-exact [`SubmergedFiberFrame`](../portia-numerics/src/sod.rs) & [`ChordalAngleRad`](../portia-numerics/src/sod.rs) $\operatorname{SO}(d)$ 2-frames with 1-ULP `bf16` nullspace polish, stratified prototype compression ([`stratify.rs`](src/numerics/stratify.rs)), `mmap` activation sidecars ([`activation_sidecar.rs`](../portia-numerics/src/activation_sidecar.rs)), pure-Rust `.safetensors` checkpoint readers ([`checkpoint/`](src/numerics/checkpoint/mod.rs)), and exact Qwen3.5 `DeltaNet` / `GQA` evaluators ([`eval/`](src/numerics/eval/mod.rs)). |
| **[`src/discovery/`](src/discovery/mod.rs)** | Contextual chordal-secant suppressor discovery ([`DownstreamSwigluBlock`](src/discovery/mod.rs)) and role-asymmetric submerged GQA pointer routing ([`gqa_bus/`](src/discovery/gqa_bus/mod.rs)) + 4-axis [`EpistemicCodebook`](src/discovery/epistemic/mod.rs) inside $\ker(\mathbf{W}_V) \cap \ker(\mathbf{W}_{U,\text{top}})$. |
| **[`src/ir/`](src/ir/mod.rs)** | Stack-safe `recursion` `MappableFrame` [`Circuit`](src/ir/mod.rs) (`CircuitFrame`, `WireLeaf`), multi-scale [`scale_recipe`](../../cartridges/portia-sql-recipes/src/lib.rs) (`SharedEpistemicCore + ModelScaleTier` $\to$ [`LoweredSqlCircuitPlan`](../../cartridges/portia-sql-recipes/src/lib.rs) JSON via `portia-cli compile --emit-circuit-plan`), hygienic [`Locus`](src/ir/handles/mod.rs) / [`Axis`](src/ir/handles/mod.rs) / [`KeySpanLocus`](src/ir/handles/mod.rs) handles, [`GqaWindow`](src/ir/gqa/mod.rs), [`EpistemicBus`](src/ir/bus/mod.rs), 6-variant isometric [`Organ`](src/ir/organ.rs), scope witnesses ([`ScopedCircuit<S>`](src/ir/scope_types.rs)), static [`CapturePlan`](src/ir/capture_plan.rs), and static-first neural register allocator ([`regalloc/`](src/ir/regalloc/mod.rs)). |
| **[`src/solvers/`](src/solvers/mod.rs)** | `AlphaEdit` (`StrictZeroCone`) & `AlphaEdit+` (`BoundedSocSlack`) sparse diagonal-`P` `Clarabel` SOCP kernel with orthonormal row-space reduction $\mathbf{w} = \mathbf{U}\mathbf{z}$ ([`conic/`](src/solvers/conic/mod.rs)), 2-slot unipolar/ternary `SO(d)` Stiefel pairs ([`swiglu/`](src/solvers/swiglu/mod.rs)), `DeltaNetControl` `DecayScrub` & `WriteShield` solvers ([`deltanet/`](src/solvers/deltanet/mod.rs)), and sign-fixed contrastive [`ReflexGateClamp`](src/solvers/mlp/control.rs) ([`mlp/`](src/solvers/mlp/mod.rs)). |
| **[`src/phase_mmu/`](src/phase_mmu/mod.rs)** | Joint-KV 4-color submerged `ASID` codebooks, strict universal-conic-carrier DC slots ([`dc_slots.rs`](src/phase_mmu/dc_slots.rs)), one-sided conic gates ([`one_sided_gate.rs`](src/phase_mmu/dc_slots/one_sided_gate.rs)), and intra-phase Kronecker cursor diodes ([`cursor_slots.rs`](src/phase_mmu/cursor_slots.rs)). |
| **[`src/in_weight/`](src/in_weight/mod.rs)** | Native Qwen3.5 Householder register heads (`RamHeadWeights`), `BF16` `LexicalReceiver`, and post-normalization `certify_semantic_controls`. |
| **[`src/lowering/`](src/lowering/mod.rs)** | Backend [`CaptureRegistry`](src/lowering/tables.rs) linker, Lie-algebra $\mathfrak{so}(d)$ generator extractor & coalescer ([`extract/`](src/lowering/extract/mod.rs)), post-`bf16` organ & chordal audits ([`audit/`](src/lowering/audit/mod.rs)), and Kleisli [`compile_circuit_staged`](src/lowering/staged.rs) emitting [`WireCartridgeManifestJson`](../portia-arch/src/wire/manifest.rs). |
| **[`src/wire/`](src/wire/mod.rs)** | Executable JSON cartridge manifest ([`manifest.rs`](../portia-arch/src/wire/manifest.rs)), canonical decimal [`LayerMap`](../../foundation/portia-core/src/coords/site_map.rs) serde, and sealed [`WireBisimulationReceipt`](../portia-arch/src/wire/receipt.rs) acceptance invariants. |
| **[`src/cartridge_compile/`](src/cartridge_compile/mod.rs)** | Staged numerical & native compilation boundary ([`gpu_fit/`](src/cartridge_compile/gpu_fit/mod.rs), [`category_v2/`](src/cartridge_compile/category_v2/mod.rs)), sidecar & readout hydration ([`prepare/`](src/cartridge_compile/prepare/mod.rs)), and independent `bf16` [`bisimulation/`](src/lowering/bisimulation/mod.rs) verification. |
| **[`src/concolic/`](src/concolic/mod.rs)** | White-box [`ConcolicDiodeLens`](src/concolic/mod.rs) (`cliff_margin = w_gate · x`) & 4-axis $\ker(w_{\text{gate}}) \cap \ker(\mathbf{W}_{U,\text{top}})$ `MAP-Elites` archive for discrete structured boundary fuzzing. |
| **[`portia-arch/src/model_identity/`](../portia-arch/src/model_identity/mod.rs)** & **[`src/export_safetensors/`](src/export_safetensors/mod.rs)** | Model family resolution, cryptographic checkpoint/cartridge provenance attestation ([`provenance.rs`](../portia-arch/src/model_identity/provenance.rs)), and `< 12 MiB` bounded-memory streaming `.safetensors` checkpoint export via `safetensors-surgeon`. |

---

## 2. Quick Verification & Dyno Commands

```bash
# Unit & invariant test suites (Lie coalescing, wire roundtrips, bf16 bisimulation, < 1e-12 f64 free-fiber W_V isolation, and ~1e-4..1e-2 post-bf16 quantized displacement bounds):
cargo test -p portia-compiler

# Pure-Rust faer thin-SVD, Clarabel sparse SOCP, EpistemicBus codebook, & Qwen3.5 .safetensors compilation dyno:
cargo run --release -p portia-compiler --example compiler_dyno
```
