# portia-compiler-inkling

Inkling-2-Mini checkpoint surgery, D1 calibration and export planning. `portia_compiler::inkling` re-exports this crate; do not depend back on the compiler. Read the root AGENTS.md and the Exo architecture decisions before changing a recipe.

- `src/lib.rs`: public surface, checkpoint contracts and shared linear algebra. Matrix/subspace primitives come from `portia-numerics`.
- `src/recipe/`: full-stack manifest and D1 recipe compilation, counterfactual distillation and export plans.
- `src/router_and_diode/`: post-sigmoid routing and Zener diode calibration.
- `src/vocab_isa/`: sparse vocabulary rows, ISA geometry, multidepth calibration and held-out evaluation.
- `src/skeleton/`: streaming extraction, mmap hydration and CPU surgery simulation.
- `src/d1_bundle/`: Arrow/Parquet I/O, generation publication/verification and append/merge. Both `lock` and `states_io` must re-export `portia_arch::inkling::d1_bundle`; never introduce another lock table.
- `src/alcove.rs`, `jacobian.rs`: native MoE edits and causal Coda readout math.
- `tests/inkling_compiler_suite.rs`: standalone compiler integration/property tests. The test also exercising the final safetensors exporter belongs in `portia-compiler`.
