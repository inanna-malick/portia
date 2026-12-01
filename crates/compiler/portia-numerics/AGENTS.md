# portia-numerics

Solver-free numerical building blocks shared by the Qwen and Inkling compilers. Never depend on either compiler, including in tests.

- `src/lib.rs`: validated row-major `StateMatrix`, normalization, chordal rotations, bf16 helpers and deterministic `SplitMix64`.
- `src/subspace.rs`, `chunked_svd.rs`: `OrthonormalSubspace`, projections and bounded-memory tall-matrix SVD. Checkpoint tensor access belongs to the caller.
- `src/sod.rs`: submerged rotation frames and bf16 polish.
- `src/activation_sidecar.rs`: typed activation matrix I/O and single-file raw/logical SHA-256 verification. Export can verify the file with one decoded row in memory. Its `rows` module owns active row buffers and sealed, memory-mapped calibration shards.
- `src/hf_cache.rs`: checkpoint-weight artifact selection using `portia_arch::hf_cache`.

Errors come from `portia-arch`. Compiler-dependent model geometry, GQA/DeltaNet evaluation and stratification remain in `portia_compiler::numerics`, which also re-exports this crate.
