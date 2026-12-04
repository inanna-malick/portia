# Python workers, fitting and measurement

Rust issues the circuit, physical allocation, stage request and publication decision. Python runs tensor operations on the requested checkpoint, returns measurements and coefficients, and renders diagnostic figures. Start from the [operator CLI](../crates/runtime/portia-cli/AGENTS.md) for a fit or export and the [lab](../crates/worlds/portia-lab/AGENTS.md) for a harvest.

## Worker execution

| Responsibility | Entry point |
| --- | --- |
| Qwen stdio and resident HTTP, slot state and bank switching | [stdio entrypoint](portia_qwen_stdio_worker.py), [HTTP entrypoint](portia_qwen_http_worker.py), [HTTP daemon](qwen_worker/http_daemon/), [MLP banks](qwen_worker/mlp_banks.py) |
| Shared checkpoint vocabulary, stop reasons, sampling, BPE admission and UTF-8 buffering | [worker_common](worker_common/), [grammar.py](worker_common/grammar.py), [utf8_stream.py](worker_common/utf8_stream.py) |
| Inkling `tml_v0` protocol, constrained Markdown, per-slot overlays, batching and snapshot restore | [portia_inkling_stdio_worker.py](portia_inkling_stdio_worker.py), [inkling_worker](inkling_worker/), [Markdown grammar](inkling_worker/markdown_doc.lark), [KV snapshots](inkling_worker/kv_snapshots.py) |
| Inkling experiment bundles, trace queries and patch evaluation | [inkling_lab](inkling_lab/), [bundle I/O](inkling_lab/bundle_io/), [Rust flight and gym](../crates/worlds/portia-exo-lab/AGENTS.md) |
| Wire schemas and archive validation | [portia_schemas](portia_schemas/) |
| Garak provenance and HF release datasets | [garak_lab](garak_lab/), [hf_release](hf_release/) |
| Colab job and lease orchestration | [wsm_cavalry](wsm_cavalry/) |

On a matcher cache miss, `GrammarCache` adds the Lark source’s `// llguidance-slice: REGEX` hints to the tokenizer’s native slices. Both workers use the resulting mask.

Keep `worker_common` independent of both model workers. Keep runtime sampling, consume acknowledgments, KV entry and checkpoint identity aligned with the [Rust protocol](../crates/runtime/portia-runtime/AGENTS.md). Inkling's sidecar banks support different overlays in separate slots. For Qwen, the installed checkpoint owns permanent native heads. The worker checks its identity before mounting or reloading a switched MLP bank. Its routing manifest explicitly declares the phases that pass through to Base.

For Qwen workers advertising `isolated_kv_slots`, nursery jobs share one loaded checkpoint. Each job has its own KV/DeltaNet cache, parser state, UTF-8 decoder and calibration forks. The worker mounts the requested bank before the serialized model forward. A forced slot reset affects that slot. A failed physical bank rollback invalidates the process. With an explicit sampling seed, token-step draws include the effective bank and BPE prefix in their seed. Unseeded clients use the normal random generator. [Worker slot lifecycle](qwen_worker/engine/kv_slots.py) · [Rust worker leases](../crates/worlds/portia-lab/src/nursery_cmd/mod.rs)

Workers advertising `frontier_slot_batch` also coalesce compatible warm prefills, captured cursor forwards and raw or grammar-constrained token steps. They gather and scatter only the lanes that actually forward. The named slots preserve their own token/bank history, sampling state, matcher and UTF-8 cursor, and sibling lanes continue if one slot fails. Replies report measured physical forward widths by operation. [Frontier worker](qwen_worker/frontier/) · [Hybrid cache](qwen_worker/frontier/cache.py)

Run `python scripts/bench_qwen_frontier.py --model-path /path/to/checkpoint --tokens 32` in the project shell to compare synchronized serial and width-16 raw decode throughput, including actual model forward widths. [Benchmark](bench_qwen_frontier.py)

The worker keeps Hugging Face's default attention choice unless `PORTIA_ATTN_IMPLEMENTATION` explicitly
selects `eager`, `sdpa`, or `flash_attention_2`. On NVIDIA Ampere or newer with the native FlashAttention-2
package and BF16 or FP16, use `PORTIA_ATTN_IMPLEMENTATION=flash_attention_2` for the nursery or the benchmark.
Ragged full-attention lanes then use HF's native variable-length unpadding and bottom-right causal mask.
DeltaNet uses a separate query mask. The numerical-backend identity records the selected implementation
and the bound FlashAttention-2 functions. [Physical forward](qwen_worker/frontier/cache.py) ·
[Numerical backend](qwen_worker/numerics.py)

In `ThinkingBody`, the Qwen raw worker stops on the BPE that completes a spelled-out `</think>`. Its `stop_delimiter` reply includes the consumed BPEs and their decoded text. The nursery requests the native close as a separate `stop_token` for the runtime to consume. [Raw generation](qwen_worker/siblings/raw_tokens.py)

Run the Rust process and its Python stdio worker together on the machine that hosts the model. Transfer [the packaged Rust binaries](package_portable_linux_bins.sh), matching Python sources and artifacts before launching a remote job. Sampling and consuming tokens use local pipes on that host.

For resident Qwen, start `portia_qwen_http_worker.py --model-path MODEL --http-port 18881` on the model host and connect the nursery with `--worker-url`. The HTTP worker loads the checkpoint once and mounts content-addressed cartridge manifests between runs. A switch requires idle inference and no warm non-default slot. It starts a fresh default slot and unmount restores the original MLP projection geometry so stock forwards keep the cold model’s numerical path. HTTP health reports the worker PID and successful checkpoint load count. [Qwen HTTP dispatch](qwen_worker/http_daemon/) · [Wire operations](qwen_worker/protocol.py)

Stateful HTTP RPCs, reloads and cancellation carry `X-Portia-Mount-Epoch` and `X-Portia-Bank-Release` from the current handshake. Each daemon starts with a randomized epoch and advances it on every successful mount or unmount. An exact retry with the same idempotency key, body and prior guard replays the most recent switch receipt. Stateful keyed replies share a 32 MiB byte cache. Compact retry identities survive reply eviction for ten minutes, so a duplicate receives its retained reply or a replay error without repeating the action. Admission limits the device queue to 64 requests with eight separate cancellation reservations. A blob PUT streams up to 256 MiB under the configured store quota. JSON RPC bodies are limited to 16 MiB. Stale guards receive HTTP 409. Idle drain permits slot cleanup and a lease heartbeat can resume work while warm slots remain. The wall deadline closes admission and lets accepted work finish before the engine closes.

## Harvest, fit and reopen a measured stage

1. `portia-lab nursery` writes physical reference measurements for a `CalibrationTrain` bank. A repeatable `--rollout-report` adds verified on-policy observations. Output captures for the same reference inputs can reuse completed trees. The [harvester](../crates/worlds/portia-lab/src/nursery_cmd/oracle_capture/) owns verification, token/bank histories, fold assignment and source identity. Keep precommitment fragments and tensor sidecars with the capture.
2. `portia-cli compile` runs the Rust stage traversal. [circuit_gpu_fitter](mech_interp/circuit_gpu_fitter/) consumes its issued requests. [stage_forward](mech_interp/circuit_gpu_fitter/stage_forward/) installs the specified substrate and projected banks, replays histories (`PORTIA_STAGE_BATCH_SIZE` sets the `[B, T]` batch size for non-intervened stock text histories, defaulting to `32` on CUDA and `16` on CPU), and returns the hooked activations, optional logit contrasts and content digests. [fisher](mech_interp/circuit_gpu_fitter/fisher/) fits the declared gates. [transport](mech_interp/circuit_gpu_fitter/transport/) measures the inter-layer response. [rail_capture](mech_interp/circuit_gpu_fitter/rail_capture/) measures the residual frame against the tied word table. Co-active checks use the physically rounded producer and gain-compensated consumer directions. [dark_control.py](mech_interp/circuit_gpu_fitter/dark_control.py) fits matched semantic controls. The reference rail has unit target amplitude independent of the detector margin.
   Stage batches compare the live gate row, up row and down column at the projected slot coordinates. Stage replay and live frontier forwards route each token through the complete SwiGLU projections for its bank, with the switched rows installed before any dot product and restored afterward. An always-on native edit stays in Base. [Shared SwiGLU routing](worker_common/qwen_mlp.py)
   Cursor contrasts project the unique promoted and suppressed token rows of an unhooked linear vocabulary head. On supported Qwen decoders, placement probes compute the stock residual through the actuator layer once per batch and replay the upper layers for turn and sham. [Cursor logits](mech_interp/sql_organs/cursor_logits.py) · [Actuator replay](mech_interp/circuit_gpu_fitter/stage_forward/suffix_replay.py)
3. In Rapid mode, an organ selection includes its hard clipboard, bus or rail producers. Disabling one of those producers gives a pre-fit error. A predecessor that only orders stages can be omitted. A matching physical measurement can serve another fit angle or target margin. If the effective upstream weights change at a receiver, that receiver needs a matching observation for the changed mount. A detached stage archive retains the original measurement and producer. The normal CLI accepts it through `--stage-archive`. Rust checks the mounted executable, tensor hashes, guards and release disposition before publication.
4. `WindTunnelRapid` receipts describe the inhabited subset and its omissions. `ReleaseSealed` requires full support and disjoint fit and guard worlds. The [compiler map](../crates/compiler/portia-compiler/AGENTS.md) describes the exact input types. The [CLI map](../crates/runtime/portia-cli/AGENTS.md) covers native checkpoint installation, overlay fitting and static export.

From a shell with the Rust binaries on `PATH`, these commands expose the public flag definitions and fit one diagnostic arm from an existing capture. `capture` is the issued capture JSON, `checkpoint` is the installed model directory and `output` is a fresh manifest path.

```sh
portia-lab nursery --help
portia-cli compile --help
portia-cli compile --input-json "$capture" --installed-checkpoint "$checkpoint" \
  --compilation-mode wind-tunnel-rapid --enable OrientTrunk --out-json "$output"
```

The NoPE relational bridge measures the full query-gate, V and forbidden row spaces in FP64. If their joint nullity is below twice the planned rank, it can restrict gate protection to the allocated copy heads while preserving V and the forbidden basis. Fit chooses the amplitude with the largest signed margin gain per unit of write. Both folds report maximum and median incremental write norms relative to the matching raw pre-attention residuals, including same-DDL decoys. A ratio above 0.18 rejects the fit. [Relational fitter](mech_interp/circuit_gpu_fitter/transport/relational_bridge.py)

## Inkling visit captures

Every Exo turn and lab capture carries an explicit thinking effort. The Rust framer emits the tml_v0 system message. Standalone capture requests obtain the same bytes through `portia-cli inkling frame-effort` and validate a recorded tokenized header before replay. D1 anchors record the effort, sampling parameters and cartridge digest used for the measurement. Readers verify those records against the generation manifest. [Capture framing](inkling_lab/capture_runner/prompt.py) · [Generation verifier](inkling_lab/bundle_io/generations.py)

A budget-forced orient retains every sampled token ID and closes the thinking envelope before the opcode. An already-entered plan keeps its header and sampled plan tokens on forced closure. The worker marks the closing handoff span. An abort restores the slot's pre-turn KV, ShortConv state and logits so other batch members can finish and the slot can retry. [Step batcher](inkling_worker/batching/step_batcher/) · [Slot rollback tests](tests/inkling/test_option_c_and_snapshots.py)

A visit48 sidecar records the manifest SHA-256 for its actual slot overlay, the input token prefix digest, and the measured visits. `visit48-xray --cartridge FILE` accepts a relocated copy of the recorded manifest. To compare a fresh stock capture of the same prefix, use `--sidecar STOCK_CAPTURE --recorded-sidecar ORIGINAL_CAPTURE --counterfactual-cartridge none`. The plate headers and `inkling_xray_summary.json` carry the source and analyzed identities. Historical captures without a digest carry a legacy-unverified label. The flight command can replay the recorded turn under explicitly selected comparison weights. [Replay identity](mech_interp/inkling_xray/provenance.py) · [Visit capture](inkling_worker/visit48_capture/capture.py)

The resident stage worker replays each token-bank history from fresh KV, measures every requested visit and verifies restoration after each mounted predecessor. The release proof packages both Rust executables, hides the checkout and compares the published Guard receipt against a fresh Python worker. Run `PYTHONPATH=scripts python3 -m tests.inkling.stages.release_proof --bin-dir "$CARGO_TARGET_DIR/debug" --out-dir "$fresh_dir"` inside the project shell. [Resident worker](inkling_lab/stage_worker.py) · [Physical brakes](inkling_worker/sidecar_banks/brakes.py) · [Release proof](tests/inkling/stages/release_proof.py)

## SQL wire and X-rays

`branch-xray` checks the cartridge file against the recorded `cartridge_sha256` before loading the model. Use `--cartridge "$relocated_manifest"` for a byte-identical copy. To replay the recorded tokens under different weights, use `--counterfactual-cartridge "$other_manifest"` or `--counterfactual-cartridge none`. Figure headers identify the comparison, and `branch_xray_summary.json` records the source and analyzed identities. A legacy named cartridge without a recorded digest carries `LegacyUnverified`; keep the original manifest with its report. [Replay identity](mech_interp/branch_tree_xray/harvest.py) · [CLI arguments](mech_interp/workbench/__init__.py)

Qwen's `runtime_metadata` request accepts `include_installed_substrate`. The worker measures the complete checkpoint descriptor on demand and checks its load-time file identity before reusing it across slots. Ordinary handshakes read the framed metadata without reading every shard. A measured numerical backend fingerprint lets frontier captures distinguish hardware and active kernel implementations without storing host IDs. [Worker metadata](qwen_worker/protocol.py) · [Numerical backend](qwen_worker/numerics.py) · [Checkpoint identity](worker_common/checkpoint/digests.py)

The public SQL Read fixture builds its small stock HF checkpoint from the generated room vocabulary. Its checkpoint and tokenizer builders live together in [tests/hf_release](tests/hf_release/).

Stage-forward [source acquisition verification](mech_interp/circuit_gpu_fitter/stage_forward/mount.py) checks each recorded effective bank against the original Qwen manifest bytes and installed source checkpoint. It reuses the live worker's release and slot validation, including sealed placement confirmations. The reported stage measurements come from the separately requested predecessor or deployed projection.

The [resident fitter](mech_interp/circuit_gpu_fitter/worker.py) shares one complete source authentication across forwards, placement probes and physical fits. It checks file identities, including change times, before reuse and before publishing results. Keep checkpoint storage stable during a run. Runtime overlay manifests and live coefficient readbacks still get independent Rust executable checks. Private PIN projections still reopen their transitive fit evidence and verify the export.

The same resident worker measures profile-guided placement on each rule's registered Fit and Guard cursors under its projected predecessors. Readers fit a signed axis on Fit residuals. A registered semantic reader uses its exact post-attention residual pairs and reports the weakest Guard pair in each world. Actuators compare stock logits against a four-degree residual turn and its equal-angle orthogonal sham at the same final cursor. Standalone placement captures with `source.rule_cohorts` key their `worlds` and `registration` file bindings by the same rules. Each registration names its rule and its ordered Fit and Guard world IDs. [Placement probes](mech_interp/circuit_gpu_fitter/stage_forward/placement.py) · [Capture reducer](mech_interp/circuit_gpu_fitter/placement.py)

For stock Qwen3 and Qwen3.5 stage replays, a contrast-only read projects just the requested vocabulary rows when the LM head is an unmodified linear layer. Supported actuator batches keep one stock residual at the edit layer, then rerun only the upper decoder blocks for the turn and sham with the original causal masks and RoPE arguments. Custom or intervened forwards retain the reference paths. [Sparse logits](mech_interp/sql_organs/cursor_logits.py) · [Actuator suffix](mech_interp/circuit_gpu_fitter/stage_forward/suffix_replay.py)

- [branch_tree_xray/lineage.py](mech_interp/branch_tree_xray/lineage.py) slices measured rollout spans to the selected `ModeLabel`. It keeps the original token IDs and requested bank, including `ThinkingStance` on Post. [span_forward.py](mech_interp/branch_tree_xray/span_forward.py) validates recorded token IDs against span text, resolves the cursor's target token, and mounts each requested bank for the selected analysis arm. The wire says Hold for the typed Abstain mode, including when its terminal payload ends the turn. [SQL mode vocabulary](portia_schemas/sql_modes.py) The next genuine user prompt and a tool reply have distinct roles even though both use the ChatML user envelope. Historical compact reconstructions carry an inference marker.
- For a Post thinking span clipped at its sample budget, replay and X-rays use the acknowledged token range. A final incomplete UTF-8 scalar can contribute a token to KV without contributing visible text. Completed scalars retain their physical byte offsets. [Operational replay](mech_interp/sql_organs/operational_replay.py) · [X-ray forward](mech_interp/branch_tree_xray/span_forward.py)
- Recorded SQL sockets must match the complete affordance table for the declared dialect, access and caller. On a Read, [wire_templates.py](mech_interp/sql_organs/wire_templates.py) removes the access, transaction and `SQLSTATE 01003` trailers in reverse emission order. [operational_replay.py](mech_interp/sql_organs/operational_replay.py) preserves non-Read feedback. [frontier_db](mech_interp/frontier_db/) requests archive row-count parsing for historical one-row footers and checks the visible row count.
- [portia_mech_interp_workbench.py](portia_mech_interp_workbench.py) exposes `index-runs` and `branch-xray`. Its [overview](mech_interp/branch_tree_xray/overview.py) computes Patchscopes, direct logit attribution and span saliency at the selected cursor across stock and fitted arms. The other lenses cover neuron attribution, head heatmaps, DeltaNet erasure and payload divergence. [scopes](mech_interp/scopes/), [wire_friction](mech_interp/wire_friction/) and [inkling_xray](mech_interp/inkling_xray/) contain the corresponding diagnostics. Profile-guided placement records passive readability and compiled actuator transmission separately.

## Verification

Run from the repository root. The Nix shell sets `PORTIA_PYTHON` to the lock-matched worktree interpreter or a verified shared environment. Use tiny deterministic CPU fixtures for engineering checks. The SQL tokenizer fixture exercises token masks independently of model inference. The workspace hygiene suite bounds the number of sibling Python modules, and the package tests enforce source-size and ownership limits for individual worker and X-ray packages. [Directory checks](../crates/foundation/portia-core/tests/workspace_tier_dag_and_hygiene_suite.rs) · [Package checks](tests/test_package_boundaries.py)

```sh
nix-shell --run "CUDA_VISIBLE_DEVICES='' python3 -m unittest discover -s scripts -p 'test_*.py'"
nix-shell --run "CUDA_VISIBLE_DEVICES='' python3 -m unittest discover -s scripts/tests/circuit_gpu_fitter -p 'test_*.py'"
nix-shell --run "CUDA_VISIBLE_DEVICES='' cargo test -p portia-cli --test postthink_staged"
```

For a release dataset, `python3 -m scripts.hf_release.export_hf_eval_dataset --help` exposes the transcript requirements. [Garak's provenance verifier](garak_lab/verify_garak_artifact_provenance.py) checks an exported checkpoint against its manifest and spot-check receipt.
