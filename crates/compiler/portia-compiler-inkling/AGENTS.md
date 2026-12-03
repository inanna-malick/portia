# portia-compiler-inkling

Inkling-2-Mini checkpoint surgery, D1 calibration and export planning. `portia_compiler::inkling` re-exports this crate; do not depend back on the compiler. Read the root AGENTS.md and the Exo architecture decisions before changing a recipe.

- `src/d1_bundle/parquet_io/` separates record-batch construction and atomic writes (`write_batch`) from open-file decoding (`read_records`).
- `src/lib.rs`: public surface, checkpoint contracts and shared linear algebra. Matrix/subspace primitives come from `portia-numerics`.
- The D1 anchor table records capture effort, sampling and cartridge provenance per anchor. The generation manifest indexes the same measurements by anchor ID. Verified bundle reads check both copies after ID remapping. Historical captures without recorded provenance remain readable.
- `src/recipe/` owns export plans, pass regimes and compilation from D1 anchors. Tier-2 counterfactual siblings supply pre-divergence cursors for an optional ExoPlan slot and divergent states for ExoPayload. `portia-cli inkling compile-manifest` reports `gate1_certified` and `certified_manifest_sha256`. For a certified D1 result, require `gate1_certified: true` and match the certified digest to the emitted file. The smoke option `--allow-unverified-gate1` can write a manifest with `gate1_certified: false` and a null certified digest. [D1 certification](src/recipe/compile.rs) · [CLI receipt](../../runtime/portia-cli/src/cli_commands/inkling_cmd/manifest.rs)
- `src/staged/` validates physical visits and Fit/Guard histories, closes selected targets over their required producers and drives predecessor-mounted observations. The stage receipt records stock, predecessor and deployed Guard margins at the same cursor, finite-tail bounds from distinct background repositories, and the entropy-weighted KL for the L23 brake. The receipt also identifies each prefit brake executable, the deployed L23 rotation angles, quiet-expert bias and interference audits, and the signed log-mass drift on the neutral Fit carrier. [Capture schema](src/staged/capture.rs) · [Stage traversal](src/staged/traversal.rs)
- `src/recipe/margin.rs` uses the receiver inputs and softcapped Coda cotangents from the same Fit cursor to size a post-convolution slot. Cursors above the target train zero up drive. The numerical fit reports its linearized error. The staged traversal measures the published slot on independent Guard prefixes.
- `src/recipe/stage_native/` fits quiet experts from labeled room, green and background cursors. L23 attention fitting uses the actual attention input. Vocabulary fitting installs the 15 input rows before the receiver stages and checks the final serialized channel rows against the two donors on the measured carrier.
- `InklingExportOptions` selects export geometry and bank scope. `D1AlcoveOptions` defaults to a measured readout at the first supported quiet expert. Explicit room selection drives multi-expert D1 fitting. [Export](src/recipe/mod.rs) · [D1 alcoves](src/recipe/alcoves.rs)
- `src/router_and_diode/`: routing audit, Fisher solves, static router rows, diode fitting and conformal CV.
- `src/vocab_isa/`: sparse vocabulary rows, ISA geometry, multidepth calibration and held-out evaluation.
- `src/skeleton/`: key mapping, stream I/O, extraction, mmap hydration and CPU surgery simulation.
- `src/d1_bundle/`: Arrow/Parquet I/O, generation verification; `publish/{generation,upsert,merge}` owns transaction and retry semantics. Both `lock` and `states_io` must re-export `portia_arch::inkling::d1_bundle`; never introduce another lock table.
- `src/recipe/stage_native/guard.rs` checks the deployed Top-8 membership and per-expert score margin on Guard quiet-room histories, the untouched bias window and background sigmoid ceiling. ISA Guard verification replays the serialized FP32 donor partition on the independent neutral Coda carrier.
- `src/alcove/`: biorthogonal router edits, quiet alcoves, L23 antitilt and patch plans.
- `src/jacobian/`: normalization, attention Jacobians, short convolution, Coda readout and causal reader queries.
- [Sealed native regression](src/staged/sealed_tests.rs) publishes all five upstream quiet experts on a synthetic checkpoint with 399 independent Guard repositories at the default significance level. It exercises serialized router and expert coefficients, Coda RMS normalization, and both ISA stages.
- `tests/inkling_compiler_suite.rs`: standalone compiler integration/property tests. The integration with the final safetensors exporter lives in `portia-compiler`.

`InklingCheckpointExportPlan::to_surgeon_widen_plan` in [src/lib.rs](src/lib.rs) passes the audited geometry and output strategy to [safetensors-surgeon](../../foundation/safetensors-surgeon/AGENTS.md). Untouched shards can be shared across installations. Checkpoint rewriting lives at that boundary.

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p portia-compiler-inkling --test inkling_compiler_suite'
```
