# portia-numerics

Solver-free numerical building blocks shared by the Qwen and Inkling compilers. Never depend on either compiler, including in tests.

- The crate root defines row-major `StateMatrix`, RMS normalization, chordal rotations, BF16 conversions and deterministic `SplitMix64`. [src/lib.rs](src/lib.rs)
- `OrthonormalSubspace` implements projections and tiered unions. Its tall-matrix SVD uses a private chunked implementation. Checkpoint tensor access belongs to the caller. [src/subspace.rs](src/subspace.rs), [src/chunked_svd.rs](src/chunked_svd.rs)
- The `sod` module constructs submerged rotation frames and polishes BF16 projections against a forbidden subspace. [src/sod.rs](src/sod.rs)
- The HF cache adapter selects cached Hugging Face snapshots with checkpoint weights through `portia_arch::hf_cache`. [src/hf_cache.rs](src/hf_cache.rs)

## Activation sidecars

The `activation_sidecar` module owns the activation `.safetensors` format. `activation_sidecar_digests` reads one file mapping, validates nonempty two-dimensional F64, F32, BF16 or F16 tensors, and returns their shapes, the raw file SHA-256 and the logical SHA-256 while retaining one decoded row at a time. `read_bound_activation_sidecar` also returns the decoded matrices. The logical digest uses tensor-name order, finite row-major F64 values and canonical positive zero. `write_f64_sidecar_views` writes the canonical archive from geometry rows and sharded capture rows. [src/activation_sidecar.rs](src/activation_sidecar.rs)

`CaptureRows` owns active row buffers and completed shards. Active captures append in memory and spill to private, headerless, little-endian F64 shards. Reopening a completed shard requires its row count and width. Appending segments preserves their row order. A `CaptureRow` keeps its borrowed data or mapped window alive for the reader. [src/activation_sidecar/rows.rs](src/activation_sidecar/rows.rs)

The compiler binds expected raw and logical digests to its plan. Its numerics module re-exports this crate and owns the checkpoint geometry, GQA and DeltaNet evaluation, and stratification adapters. Shared numerical errors use `portia_arch::error::V2CompilerError`. [Plan binding](../portia-compiler/src/ir/lowered_plan.rs), [compiler numerics](../portia-compiler/src/numerics/mod.rs)
