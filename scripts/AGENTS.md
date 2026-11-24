# `scripts` — Python Worker & GPU Lab Map (`scripts/AGENTS.md`)

`scripts/` owns **two** critical Python surfaces: (1) **Exploratory ML, visual `.png` mechanistic interpretability (`Patchscopes`, Goodfire Block-4 `Coda-Lens`, `AtP*`, `DLA`, `Gated-DeltaNet` scope, `48`-visit `Inkling2Loop` tomography), and the `weight-space-lab` Fisher `G_pair` + `L15 -> L22` dark-ribbon cartridge compiler (`mech_interp/` & `portia_mech_interp_workbench.py`)**, which emits standard `WireCartridgeManifestJson` bundles directly; and (2) the dumb-tensor PyTorch/`llguidance` stdio inference workers (`qwen_worker/`, `inkling_worker/`, `worker_common/`) and `garak` lab harnesses (`garak_lab/`). Systems execution (`sqlx`, `llguidance` grammar automata, `EpisodeMachine`, `JSON-RPC`, `iocraft` TUI, `safetensors-surgeon` mmap export) lives in Rust; exploratory ML and weight-space circuit discovery stay first-class in Python.

---

## Directory Map

- `portia_qwen_stdio_worker.py` & `qwen_worker/` — Dumb-tensor JSON-over-stdio Qwen3.5 inference worker spawned by `portia-runtime`:
  - `protocol.py` — Dispatches JSON-line ops: `runtime_metadata`, `clone_kv_slot` (`src_kv_slot` -> `dst_kv_slot`), `drop_kv_slot`, `reset_session`, `begin_task` (Rust `reset_task_state`), `prefill` (with `reset_kv: bool` and optional `token_batches` for exact recorded forwards), `sample_token`, and `consume_token`.
  - `engine.py` — `QwenWorkerEngine` forward pass, per-slot KV/logits/`active_ll_matcher`/`rope_deltas` management (`clone_kv_slot`, `drop_kv_slot`, `select_kv_slot`, `reset_session`, & `prefill(..., reset_kv=True)`), `post_attention_layernorm` activation hooks (`pre_mlp` + `residual`, returning `captured_layers` and `top_token_ids`), incremental UTF-8 BPE decoding, and pinned-memory `llguidance.torch` logit bitmasking.
  - `kv_slot.py` — Per-session KV slot dataclass and `_clone_past_key_values` deep tensor cloner (`Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA` `LinearAttentionLayer` / `DynamicLayer` caches and tuple caches with zero shared mutable tensor storage).
  - `mlp_banks.py`, `cartridge.py` — Widened `SwiGLU` (`gate_proj`, `up_proj`, `down_proj`) bank swapping (`Base`, `OrientTrunk`, `ModePlan:*`, `ModePayload:*`).
  - `checkpoint.py`, `grammar.py`, `self_test.py` — Checkpoint loader (`Qwen3.5` text + VLM wrappers on CUDA/MPS/CPU), `llguidance` matcher setup, and `--self-test`.
- `worker_common/` (`banks.py`, `checkpoint.py`, `grammar.py`, `utf8_stream.py`) — Shared canonical `"22"` / `"17@2"` `LoopSiteCoord` & `CartridgeBank` (`Base`, `OrientTrunk`, `ExoRole:{coordinator,spec_tester,implementer,reviewer}`, `ExoPlan:{op}`, `ExoPayload:{op}`, `ModePlan:*`, `ModePayload:*`) parsers across the `13` `ExoChannel` opcodes (`INKLING_2_MINI_3PASS` `0..47` & `visit_to_cache_idx`, `ADR-03`), local-first HF checkpoint resolution, LRU `LLMatcher.deep_copy` `GrammarCache`, `PinnedGpuBitmaskBuffer`, and `IncrementalUtf8Decoder`.
- `portia_inkling_stdio_worker.py` & `inkling_worker/` (`engine.py`, `attention_kernels.py`, `sidecar_banks.py`, `deflation.py`, `kv_snapshots.py`, `visit48_capture.py`, `self_test.py`) — Dumb-tensor `48`-visit `Inkling2Loop` JSON-over-stdio worker (`ADR-01`..`ADR-15`):
  - `attention_kernels.py` — Static `[B_pad, 1, D]` `SwaRingAttention` (`40` SWA visits) and online-softmax `SplitLseGlobalAttention` (`8` Global visits: `5, 11, 17, 23, 29, 35, 41, 47`).
  - `engine.py` — JSON-line request dispatcher (`handle_inkling_worker_request`), `15`-token Parent-Hub `tml_v0` ISA wire tokenizer (`13` outbound `ExoChannel` opcodes `< 200_058` + `<|message_child|>=200042` & `<|message_parent|>=200044`, `200_054` sealed), seeded `T=1.0 / min_p=0.02` stochastic sampler, 1-RTT Option-C `4`-beat `GenerateSpan` (`Orient` -> `Lookahead Opcode Latch` -> `< 0.01 ms` `crop_tip_exact(2)` intra-CoT `plan_gear_shift` -> `LLMatcher.compute_ff_tokens()` `Payload`), `SpliceKvSlot`, and `PageInactiveSlots` CPU RAM paging.
  - `sidecar_banks.py` — `SidecarMoEWrapper` (`0-D` `pass_scale_buf[pass_idx]` tensor indexing outside `torch.compile` with `0` Dynamo graph breaks & `< 0.02 ms` `.copy_()` bank swaps), reversible untied `vocab_patches` ($S^{D-1}(1.0) \times S^{D-1}(\sqrt{D})$), `SoftcappedSwiGLU(4.0, 25.0)` Zener diodes (`[-0.270, +4.0]`), `(1 + w_conv[:, 3]) / sqrt(5)` `ShortConv` cursor precompensation, and post-`post_mlp_convolution` `VisitStepSidecarBank` (`0.0` `conv_states[3]` bleed).
  - `deflation.py` — Ledoit-Wolf background whitening, `SymmetricQrDeflator` ($\|\mathbf{I} - \gamma \mathbf{Q}_k \mathbf{Q}_k^\top\|_2 = 1.0$), Vovk split-conformal Fisher gating, `shannon_entropy_weighted_kl`, and `Visit41DeflationStepper` (`visit_idx == 41 == 17@2`, `cos(h_t, h_{t-1}) > 0.98` rut breaker + outlier RMS coordinate protection).
  - `kv_snapshots.py` — `TurnBoundarySnapshotStore` (`ReplayFromSnapshot`), `< 0.01 ms` `TipCropCheckpoint` / `crop_tip_exact`, CPU/GPU cache mover, and zero-RoPE `4`-token `ShortConv`-collared `SWA` K/V tail reuse + `8`-visit `SelectiveGlobalRefresh`.
  - `visit48_capture.py`, `self_test.py` — Full-sequence Goodfire Block-4 (`layers.18..23 + final_input`) `Coda-Lens` `< 50 MB` chunked exporter (`portia-inkling-visit48-v1` `.safetensors` with `[3, T, 4]` `MessageGate` + $\beta_2/\beta_3$, top-`16` RMS outlier trajectories, sidecar `AtP*`, `L23 sink_proj` post-sink clause attention, and `LLMatcher` `unforced_token_mask`) and deterministic miniature `D = 64` `--self-test`.
- `portia_six_organ_gpu_lab.py` & `garak_lab/` — Activation capture, Rust `portia-cli compile-garak` bridge, static `.safetensors` export, and multi-organ evaluation:
  - `lab_runner.py`, `cpu_self_check.py` — Top-level GPU lab and `--self-check` CPU pipeline drivers.
  - `capture_lib.py`, `model_capture.py`, `epistemic_readout.py`, `lexical_stance.py`, `boundary_specs.py`, `bundle_splits.py` — Contrastive readout extraction, layer activation capture (with `CONT_CACHE_SCHEMA_VERSION` + `state_bundle_fingerprint` cache invalidation), and `.safetensors` sidecar serialization.
  - `organ_compile.py`, `rust_cli_bridge.py` — Bridges recipe aliases (`_RECIPE_ALIASES`) and slot names (`_RULE_NAME_TO_SLOT_IDX`) into `portia-cli compile-garak`.
  - `eval_lib.py`, `inline_spans.py`, `capability_eval.py`, `semantic_nli_judge.py` — Post-surgery probe generation, capability retention checks (`datasets`), and NLI scoring.
- `portia_mech_interp_workbench.py` & `mech_interp/` — Ported `weight-space-lab` mechanistic interpretability, visual `.png` X-ray cartography (`compile`, `index-runs`, `query-frontier`, `branch-xray`, & `visit48-xray` subcommands), and Python Fisher `G_pair` cartridge compiler:
  - `branch_tree_xray.py`, `frontier_db.py` — Normalized SQLite Roguelite run telemetry ledger (`frontier.sqlite`) and 5-Lens SQL-predicate-to-X-ray microscope (`overview`, `neuron_atp`, `head_heatmap`, `deltanet_erasure`, `payload_divergence`).
  - `latent_scope.py`, `head_and_patchscope.py` — Google Research `Patchscopes` + `TransformerLens` Direct Logit Attribution (`DLA`) `(Layer × Token)` annotated heatmaps, `6`-GQA + `288`-`Gated-DeltaNet` per-head source-token attribution, and open-ended multi-token Patchscopes.
  - `attribution_patching.py`, `deltanet_state_scope.py` — Google DeepMind Attribution Patching (`AtP*`), 2-hop upstream SwiGLU receptor attribution, causal path patching, and `Gated-DeltaNet` recurrent carryover vs. fresh-write decomposition.
  - `subspace.py`, `model_hooks.py`, `fisher_compiler.py` — Stiefel `Subspace` algebra, in-place `CartridgeBankMounter`, and pure-tensor PyTorch/CUDA solver backend lowering Rust `portia_compiler::ir::LoweredSqlCircuitPlan` into `WireCartridgeManifestJson`.
  - `inkling_xray/` (`sidecar_schema.py`, `lenses.py`, `plates.py`) — `4`-card `(48 Visits × Token)` `.png` X-ray suite (`Block-4 Coda-Lens + FirstUnforcedLocus + DLA`, `Stepwise Drift + [3, T, 4] MessageGate & beta_3`, `MoE Router Jaccard + Visit AtP* + Sidecar pass_scale Attribution`, `5-Tower BlockAttnRes + Top-16 RMS Outliers + L23 Post-Sink Clause Attention`) over `portia-inkling-visit48-v1` `.safetensors` sidecars.
- `portia_remote_luna_eval.py` — Ergonomic 1-command multi-scale (`0.8B / 2B / 4B`) remote-GPU `portia-lab nursery` runner tunneling `PORTIA_CODEX_BIN` over ephemeral loopback `ssh -R`.
- `portia_garak_official_bench.py` & `portia_senator_provenance.json` — Evaluates `artifacts/garak_splits_bundle.json` against base vs. patched checkpoints and invokes `portia-garak-score`.
- `tests/` (`<= 8` `.py` files per directory across `tests/`, `tests/garak/`, and `tests/inkling/`) — `unittest` + `hypothesis` suites covering Qwen3.5 worker parity, `garak` / `.safetensors` sidecars, and `48`-visit `Inkling2Loop` Option-C, `SpliceKvSlot`, `SidecarMoEWrapper`, `Visit-41` QR deflation, and Block-4 `Coda-Lens` `.png` X-rays.

---

## Trunk-Grafting Guidance & Invariants

- **Worker Capture & Option-C Wire Contracts (`qwen_worker/protocol.py`, `inkling_worker/engine.py` <-> `crates/portia-runtime/src/stdio_client/protocol.rs` & `crates/portia-core/src/relay/protocol/inkling_exo_isa.rs`):** Keep `ExoIsaTurnRequestSpec` / `ExoIsaTurnOutput` (emitting pre-strip `ThinkingBody` / `PlanBody` spans even when `strip_completed_thinking_from_kv == true` so `InklingExoIsaProtocol::finalize_span_output` verifies bank attribution and budgets before stripping), `SpliceKvSlot`, `PageInactiveSlots`, `capture_sites`, `capture_layers`, and `top_token_ids` synchronized across Python and Rust.
- **Rust <-> Python `garak` Tables (`garak_lab/organ_compile.py`):** `_RULE_NAME_TO_SLOT_IDX` and `_RECIPE_ALIASES` / `CANONICAL_RECIPES` mirror `crates/portia-garak/src/specs/` and `crates/portia-cli/src/compile_garak/mod.rs`; update both sides together when adding recipes or slots.
- **Activation Cache Invalidation (`garak_lab/model_capture.py`):** Cached captures key on `CONT_CACHE_SCHEMA_VERSION` + `state_bundle_fingerprint`; bump `CONT_CACHE_SCHEMA_VERSION` whenever capture hook semantics change.

## Verification

```bash
nix-shell --run "OMP_NUM_THREADS=2 .venv/bin/python scripts/portia_inkling_stdio_worker.py --self-test"
nix-shell --run "OMP_NUM_THREADS=2 .venv/bin/python scripts/portia_qwen_stdio_worker.py --self-test"
nix-shell --run "OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s scripts -p 'test_*.py'"
```
