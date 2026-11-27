# portia-compiler-inkling

Inkling-2-Mini checkpoint surgery, D1 calibration and export planning. `portia_compiler::inkling` re-exports this crate; do not depend back on the compiler. Read the root AGENTS.md and the Exo architecture decisions before changing a recipe.

- `d1_bundle/parquet_io/` separates record-batch construction and atomic writes (`write_batch`) from open-file decoding (`read_records`).
- `src/lib.rs`: public surface, checkpoint contracts and shared linear algebra. Matrix/subspace primitives come from `portia-numerics`.
- `src/recipe/`: export plans and pass regimes; `full_stack`, `anchors`, `readout`, `calibration`, `compile` and `alcoves` cover the D1 path from anchor rows to verified manifest.
- `src/router_and_diode/`: routing audit, Fisher solves, static router rows, diode fitting and conformal CV.
- `src/vocab_isa/`: sparse vocabulary rows, ISA geometry, multidepth calibration and held-out evaluation.
- `src/skeleton/`: key mapping, stream I/O, extraction, mmap hydration and CPU surgery simulation.
- `src/d1_bundle/`: Arrow/Parquet I/O, generation verification; `publish/{generation,upsert,merge}` owns transaction and retry semantics. Both `lock` and `states_io` must re-export `portia_arch::inkling::d1_bundle`; never introduce another lock table.
- `src/alcove/`: biorthogonal router edits, quiet alcoves, L23 antitilt and patch plans.
- `src/jacobian/`: normalization, attention Jacobians, short convolution, Coda readout and causal reader queries.
- `tests/inkling_compiler_suite.rs`: standalone compiler integration/property tests. The test also exercising the final safetensors exporter belongs in `portia-compiler`.
