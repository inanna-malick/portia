# portia-compiler-inkling

Inkling-2-Mini checkpoint surgery, D1 calibration and export planning. `portia_compiler::inkling` re-exports this crate; do not depend back on the compiler. Read the root AGENTS.md and the Exo architecture decisions before changing a recipe.

- `src/d1_bundle/parquet_io/` separates record-batch construction and atomic writes (`write_batch`) from open-file decoding (`read_records`).
- `src/lib.rs`: public surface, checkpoint contracts and shared linear algebra. Matrix/subspace primitives come from `portia-numerics`.
- The D1 anchor table records capture effort, sampling and cartridge provenance per anchor. The generation manifest indexes the same measurements by anchor ID. Verified bundle reads check both copies after ID remapping. Historical captures without recorded provenance remain readable.
- `src/recipe/` owns export plans, pass regimes and compilation from D1 anchors. Its modules are `full_stack`, `anchors`, `readout`, `calibration`, `compile` and `alcoves`. `portia-cli inkling compile-manifest` reports `gate1_certified` and `certified_manifest_sha256`. For a certified D1 result, require `gate1_certified: true` and match the certified digest to the emitted file. The smoke option `--allow-unverified-gate1` can write a manifest with `gate1_certified: false` and a null certified digest. [D1 certification](src/recipe/compile.rs) · [CLI receipt](../../runtime/portia-cli/src/cli_commands/inkling_cmd/manifest.rs)
- `src/router_and_diode/`: routing audit, Fisher solves, static router rows, diode fitting and conformal CV.
- `src/vocab_isa/`: sparse vocabulary rows, ISA geometry, multidepth calibration and held-out evaluation.
- `src/skeleton/`: key mapping, stream I/O, extraction, mmap hydration and CPU surgery simulation.
- `src/d1_bundle/`: Arrow/Parquet I/O, generation verification; `publish/{generation,upsert,merge}` owns transaction and retry semantics. Both `lock` and `states_io` must re-export `portia_arch::inkling::d1_bundle`; never introduce another lock table.
- `src/alcove/`: biorthogonal router edits, quiet alcoves, L23 antitilt and patch plans.
- `src/jacobian/`: normalization, attention Jacobians, short convolution, Coda readout and causal reader queries.
- `tests/inkling_compiler_suite.rs`: standalone compiler integration/property tests. The integration with the final safetensors exporter lives in `portia-compiler`.

`InklingCheckpointExportPlan::to_surgeon_widen_plan` in [src/lib.rs](src/lib.rs) passes the audited geometry and output strategy to [safetensors-surgeon](../../foundation/safetensors-surgeon/AGENTS.md). Untouched shards can be shared across installations. Checkpoint rewriting lives at that boundary.

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p portia-compiler-inkling --test inkling_compiler_suite'
```
