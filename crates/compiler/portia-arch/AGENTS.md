# `portia-arch` — checkpoint identity and provenance

This crate is shared by compiler and runtime consumers. Never depend on `portia-compiler`, `faer`, or `clarabel` here.

- `src/bpe_encoder.rs`: checkpoint-bound natural-vocabulary encoders, framed-wire encoding and tokenizer artifact selection. Plain encoding returns the core `PlainBpeTokens` witness. Its vocabulary excludes reserved IDs, including holes below the natural ceiling; explicit wire encoding retains delimiter IDs. `src/hf_cache.rs` searches cache roots in order and checks every shard of an indexed snapshot before selecting it. RPC and the Python worker must select the same revision; a partial `refs/main` cannot mask a complete fallback. Keep model-visible error policy in the Exo adapter. The `capture` module atomically publishes the worker’s immutable effective tokenizer and verifies its checksum for offline export and replay.
- `src/model_identity/mod.rs`: family resolution, cartridge sentinels, worker launch options and Python executable selection.
- `src/model_identity/provenance.rs`: model-type checks, runtime provenance and compatibility errors. Resolved checkpoint and cartridge families use `ModelFamily` and serialize as strings. The launch request and checkpoint path retain their original text.
- `src/model_identity/shard_hash.rs`: raw config/tokenizer digests and sampled checkpoint identity using `safetensors-surgeon`.

- `src/model_identity/tokenizer.rs`: `EffectiveTokenizer` validates locally merged or authenticated worker vocabulary. `ResolvedStopProfile` maps EOS, message ends, atomic and split roles, tool markers, and usable logit widths.
- `src/model_identity/chat_template.rs`: select and compile the default checkpoint Jinja template from standalone files or tokenizer metadata. The shared renderer probes actual role delimiter surfaces and formats checkpoint-native chat messages. Standalone Jinja templates participate in the framed tokenizer digest.
- `src/model_identity/inspect.rs`: fail-closed manifest inspection and worker hello verification.
- `src/qwen_config.rs`, `src/inkling/mod.rs`: typed architecture config parsing; Inkling also hydrates Visit-41 basis files.
- `src/wire/`: runtime manifest and receipt serde, including validated `audit/` types. `wire/pin_intent.rs` binds lexical events to effective-tokenizer rows and semantic pulses and readouts to scoped circuit loci for native Qwen3.5 clipboards. Coordinate-keyed serde and cartridge headers belong to `portia-core`.
- `src/ir_id.rs` defines the solver-free scoped symbol IDs used in compiler documents and executable clipboard slot manifests.
- `src/inkling/d1_bundle/`: `states_io/` (checked tensor views, owned tensors, optional rows, hydration, atomic writes and slab append), hydrated lab states, and the one reentrant lock table used by both append and compiler publication.
- `src/error.rs`: shared typed failure contract, re-exported at the compiler's original path.
- `src/report.rs`: atomic JSON report writer shared by WSM and Exo lab.

Keep model identity out of task content. Share `portia-core` coordinate maps and provenance wire types rather than introducing a second JSON contract.

- `src/wire/placement.rs` owns checkpoint-bounded visit bands. Its `placement/evidence.rs` validates signed whitened readability and physical four-degree motor measurements, disjoint fit/guard worlds and replayable allocation choices.

`wire/manifest/executable.rs` binds every executable field of a headwind- or margin-certified manifest to its physical audit, including companion bank slots, native replacements and recurrent controls. Physical layer coordinates have the same binding after site-manifest conversion. Each conditional headwind identifies its mount, layer and absolute two-slot interval. Sealed conditional brakes bind their original native evidence and the deployed group's input digest to the compilation's stage report. A dynamic bank release binds its ordered headwind records and the complete compilation receipt, including the fit transaction, staged replay, world folds, and measured effects of co-mounted Fisher writers. Historical native projections retain their original layer and channel identity. Earlier conditional records require recapture because they omitted the mounted interval. `MarginAssistAudit` in `wire/mod.rs` records the requested turn, the count and extrema of observed saturated turns, and the largest unsaturated turn and overshoot in degrees. `wire/receipt.rs` validates these measurements with the pivot and release counts.

- Placement measurements can carry checkpoint, hook, target polarity, and disjoint fit/guard world provenance. The compiled manifest records studies selected outside the DP in `placement_study`. A donor observation certifies only its own intervention.

`wire/dark_frame.rs` defines orthonormal residual frames, exact-linear and finite low-leakage claims, gain-compensated readers, and the native squared-norm SwiGLU bootstrap.

- `wire/fitting.rs` records the Rust fitting mode, per-stage evidence and omissions, pack/fold custody, and the exact executable digest. Its optional numerical transaction binds the request, response and coefficient files for tensor-bearing stages. A grammar-only release authenticates the protocol and concrete mode overrides. Release requires at least twelve disjoint fit and guard worlds and coverage of every declared pack. A marked native checkpoint carries the original complete fitting receipt, signed physical slot census, source and installed substrate digests, and independent overlay fold custody through `wire/fitting/native_origin.rs`.
- `wire/deployment/` binds an exhaustive protocol bank policy and its executable coefficients to the full installed shard and tokenizer identity. Replay uses that binding across layer/site manifest conversions. A marked recurrent substrate also binds the original native compilation, its world folds, and the independently replayed phase-shutter measurements into the release SHA.
`wire/stage_replay.rs` carries immutable receiver interference reports bound to the final executable and physical allocation. The compiler checks their raw paired matrices and token/bank histories against the resolved circuit before publication.

`wire/pin_intent.rs` represents resolved semantic clipboard slots by scoped ID with measured BF16 controls and the common fitter transaction, plus the installed producer witness when a later layer reads the rail.

A marked installed checkpoint records its resident register inventory in `config.json.portia_recurrent_host`. Each phase-restricted slot identifies its physical layer, grouped heads, address and latch, clear or read roles. The inventory records other private heads under `protected_siblings` for armed interference checks. Publication binds the original substrate, raw static manifest, fit receipt and stage assignment of each fitted register. Intermediate stage checkpoints carry a measurement-only tag. The released banks bind their coefficients and the measured activity, isolation and off-phase effects for each reachable phase. The passive carrier guard may suppress only the commissioned slot's output columns on both stock checkpoints. All siblings stay armed. The signed phase replay reads the intact host. Native input rails and homogeneous margin witnesses require the whole-model guard.


`wire/pin_intent.rs` represents resolved semantic clipboard slots by scoped ID with measured BF16 controls and the common fitter transaction, plus the installed producer witness when a later layer reads the rail. The executable digest binds the installed substrate and each scoped native slot's actual coefficients. Independent stage receipts bind acquisition/fit provenance without feeding later observations back into a precursor identity.

A sparse Rapid dynamic release records its original exhaustive bank policy, full allocation digest, and the explicit stage omissions for every whole bank projected to Base in `wire/deployment/rapid.rs`. The solver-free verifier checks that census against the fitted dispositions and signed group replay.
