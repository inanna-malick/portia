# `portia-arch` — checkpoint identity and provenance

This crate is shared by compiler and runtime consumers. Never depend on `portia-compiler`, `faer`, or `clarabel` here.

- `src/bpe_encoder.rs`: shared plain-token encoders and tokenizer artifact selection. `src/hf_cache.rs` searches cache roots in order and checks every shard of an indexed snapshot before selecting it. RPC and the Python worker must select the same revision; a partial `refs/main` cannot mask a complete fallback. Keep model-visible error policy in the Exo adapter.
- `src/model_identity/mod.rs`: family resolution, cartridge sentinels, worker launch options and Python executable selection.
- `src/model_identity/provenance.rs`: model-type checks, runtime provenance and compatibility errors. Resolved checkpoint and cartridge families use `ModelFamily` and serialize as strings. The launch request and checkpoint path retain their original text.
- `src/model_identity/shard_hash.rs`: raw config/tokenizer digests and sampled checkpoint identity using `safetensors-surgeon`.

- `src/model_identity/inspect.rs`: fail-closed manifest inspection and worker hello verification.
- `src/qwen_config.rs`, `src/inkling/mod.rs`: typed architecture config parsing; Inkling also hydrates Visit-41 basis files.
- `src/wire/`: runtime manifest and receipt serde, including validated `audit/` types. Coordinate-keyed serde and cartridge headers belong to `portia-core`.
- `src/inkling/d1_bundle/`: `states_io/` (checked tensor views, owned tensors, optional rows, hydration, atomic writes and slab append), hydrated lab states, and the one reentrant lock table used by both append and compiler publication.
- `src/error.rs`: shared typed failure contract, re-exported at the compiler's original path.
- `src/report.rs`: atomic JSON report writer shared by WSM and Exo lab.

Keep model identity out of task content. Share `portia-core` coordinate maps and provenance wire types rather than introducing a second JSON contract.

- `src/wire/placement.rs` owns checkpoint-bounded visit bands, separate readability and causal measurements, and independently validated placement receipts.
