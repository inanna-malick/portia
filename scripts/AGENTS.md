# `scripts` — Python Worker & GPU Lab Map (`scripts/AGENTS.md`)

`scripts/` owns **two** critical Python surfaces: (1) **Exploratory ML, visual `.png` mechanistic interpretability (`Patchscopes`, `AtP*`, `DLA`, `Gated-DeltaNet` scope, 24-layer cohomology curves), and the `weight-space-lab` Fisher `G_pair` + `L15 -> L22` dark-ribbon cartridge compiler (`mech_interp/` & `portia_mech_interp_workbench.py`)**, which emits standard `WireCartridgeManifestJson` bundles directly; and (2) the dumb-tensor PyTorch/`llguidance` stdio inference worker (`qwen_worker/`) and `garak` lab harnesses (`garak_lab/`). Systems execution (`sqlx`, `llguidance` grammar automata, `EpisodeMachine`, `JSON-RPC`, `iocraft` TUI, `safetensors-surgeon` mmap export) lives in Rust; exploratory ML and weight-space circuit discovery stay first-class in Python.

---

## Directory Map

- `portia_qwen_stdio_worker.py` & `qwen_worker/` — Dumb-tensor JSON-over-stdio Qwen3.5 inference worker spawned by `portia-runtime`:
  - `protocol.py` — Dispatches JSON-line ops: `runtime_metadata`, `clone_kv_slot` (`src_kv_slot` -> `dst_kv_slot`), `drop_kv_slot`, `reset_session`, `begin_task` (Rust `reset_task_state`), `prefill` (with `reset_kv: bool` and optional `token_batches` for exact recorded forwards), `sample_token`, and `consume_token`.
  - `engine.py` — `QwenWorkerEngine` forward pass, per-slot KV/logits/`active_ll_matcher`/`rope_deltas` management (`clone_kv_slot`, `drop_kv_slot`, `select_kv_slot`, `reset_session`, & `prefill(..., reset_kv=True)`), `post_attention_layernorm` activation hooks (`pre_mlp` + `residual`, returning `captured_layers` and `top_token_ids`), incremental UTF-8 BPE decoding, and pinned-memory `llguidance.torch` logit bitmasking.
  - `kv_slot.py` — Per-session KV slot dataclass and `_clone_past_key_values` deep tensor cloner (`Qwen3.5` hybrid `Gated-DeltaNet + Full-GQA` `LinearAttentionLayer` / `DynamicLayer` caches and tuple caches with zero shared mutable tensor storage).
  - `mlp_banks.py`, `cartridge.py` — Widened `SwiGLU` (`gate_proj`, `up_proj`, `down_proj`) bank swapping (`Base`, `OrientTrunk`, `ModePlan:*`, `ModePayload:*`).
  - `checkpoint.py`, `grammar.py`, `self_test.py` — Checkpoint loader (`Qwen3.5` text + VLM wrappers on CUDA/MPS/CPU), `llguidance` matcher setup, and `--self-test`.
- `worker_common/` (`banks.py`, `checkpoint.py`, `grammar.py`, `utf8_stream.py`) — Shared canonical `"22"` / `"17@2"` `LoopSiteCoord` parsers (`INKLING_2_MINI_3PASS` `0..47` & `visit_to_cache_idx`, `ADR-03`), local-first HF checkpoint resolution, LRU `LLMatcher.deep_copy` `GrammarCache`, `PinnedGpuBitmaskBuffer`, and `IncrementalUtf8Decoder`.
- `portia_inkling_stdio_worker.py` & `inkling_worker/` (`protocol.py`, `engine.py`, `attention_kernels.py`, `sidecar_banks.py`, `kv_snapshots.py`, `visit48_capture.py`, `self_test.py`) — Dumb-tensor `48`-visit `Inkling2Loop` JSON-over-stdio worker (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`):
  - `attention_kernels.py` — Static `[B_pad, 1, D]` `SwaRingAttention` (`40` SWA visits) and online-softmax `SplitLseGlobalAttention` (`8` Global visits: `5, 11, 17, 23, 29, 35, 41, 47`).
  - `engine.py` — 1-RTT `GenerateSpan` with two-stage `RoutedSpanBranch` switching (`OrientTrunk -> ExoPayload(tool)`) and pre-thinking `TurnBoundarySnapshot` rollback (`ΔKV == 0.0`).
  - `sidecar_banks.py`, `kv_snapshots.py`, `visit48_capture.py` — Post-`post_mlp_convolution` `VisitStepSidecarBank` (`0..47`, `0.0` `conv_states[3]` bleed), `TurnBoundarySnapshotStore` (`ReplayFromSnapshot`), and `portia-inkling-visit48-v1` `.safetensors` sidecar capture.
- `portia_six_organ_gpu_lab.py` & `garak_lab/` (`13` modules) — Activation capture, Rust `portia-cli compile-garak` bridge, static `.safetensors` export, and multi-organ evaluation:
  - `lab_runner.py`, `cpu_self_check.py` — Top-level GPU lab and `--self-check` CPU pipeline drivers.
  - `capture_lib.py`, `model_capture.py`, `epistemic_readout.py`, `lexical_stance.py`, `boundary_specs.py`, `bundle_splits.py` — Contrastive readout extraction, layer activation capture (with `CONT_CACHE_SCHEMA_VERSION` + `state_bundle_fingerprint` cache invalidation), and `.safetensors` sidecar serialization.
  - `organ_compile.py`, `rust_cli_bridge.py` — Bridges recipe aliases (`_RECIPE_ALIASES`) and slot names (`_RULE_NAME_TO_SLOT_IDX`) into `portia-cli compile-garak`.
  - `eval_lib.py`, `inline_spans.py`, `capability_eval.py`, `semantic_nli_judge.py` — Post-surgery probe generation, capability retention checks (`datasets`), and NLI scoring.
- `portia_mech_interp_workbench.py` & `mech_interp/` (`10` modules) — Ported `weight-space-lab` mechanistic interpretability, visual `.png` X-ray cartography (`compile`, `index-runs`, `query-frontier`, & `branch-xray` subcommands), and Python Fisher `G_pair` cartridge compiler:
  - `branch_tree_xray.py`, `frontier_db.py` — Normalized SQLite Roguelite run telemetry ledger (`frontier.sqlite`: `runs`, `room_runs`, `room_tags`, `v_multiscale_frontier` indexing `persona`, `stance`, `modifiers`, `floor_relics`, `turn_hazards`, decomposed `schema_trait` stress axes, `ancestor_terminal_mode`, `mode_trace`, and derived mechanism tags like `mech:warm_abstain_echo` / `mech:unprobed_table_in_plan` / `mech:plan_contradicts_mode` / `mech:sql_payload_divergence`), context-window spot-checker, and 5-Lens SQL-predicate-to-X-ray microscope (`branch-xray --db frontier.sqlite --where "..." --lenses all`: `overview`, `neuron_atp`, `head_heatmap`, `deltanet_erasure`, `payload_divergence`).
  - `latent_scope.py`, `head_and_patchscope.py` — Google Research `Patchscopes` + `TransformerLens` Direct Logit Attribution (`DLA`) `(Layer × Token)` annotated heatmaps, `6`-GQA + `288`-`Gated-DeltaNet` per-head source-token attribution, and open-ended multi-token Patchscopes.
  - `attribution_patching.py`, `deltanet_state_scope.py` — Google DeepMind Attribution Patching (`AtP*`), 2-hop upstream SwiGLU receptor attribution, causal path patching, and `Gated-DeltaNet` recurrent carryover vs. fresh-write decomposition.
  - `subspace.py`, `model_hooks.py`, `fisher_compiler.py` — Stiefel `Subspace` algebra, in-place `CartridgeBankMounter`, and pure-tensor PyTorch/CUDA solver backend (`0%` DSL in Python) lowering Rust `portia_compiler::ir::LoweredSqlCircuitPlan` (`portia-cli compile --emit-circuit-plan`) into `WireCartridgeManifestJson` + held-out `guard` margin plots.
  - `inkling_xray/` (`sidecar_schema.py`, `lenses.py`, `plates.py`) — `4`-card `(48 Visits × Token)` `.png` X-ray suite (`Patchscopes + DLA`, `Loop-Visit Drift + MessageGate`, `MoE Router Jaccard + AtP*`, `5-Tower BlockAttnRes + L23 Sink`) over `portia-inkling-visit48-v1` `.safetensors` sidecars (`ADR-03`, `ADR-10`).
- `portia_remote_luna_eval.py` — Ergonomic 1-command multi-scale (`0.8B / 2B / 4B`) remote-GPU `portia-lab nursery` runner tunneling `PORTIA_CODEX_BIN` over ephemeral loopback `ssh -R` to local authenticated `codex-cli` (`0` credentials on remote GPUs, `0.02 ms` local GPU token pipes, real-time `Luna` grading with `0` `Ungraded` nodes, and optional `--auto-branch-xray`).
- `portia_garak_official_bench.py` & `portia_senator_provenance.json` — Evaluates `artifacts/garak_splits_bundle.json` against base vs. patched checkpoints and invokes the pure-Rust `portia-garak-score` binary.
- `tests/` — `unittest` suite (`test_qwen_worker_*.py`, `test_safetensors_sidecar.py`, `test_six_organ_*.py`, `test_garak_official_bench.py`, `test_semantic_nli_judge.py`, `six_organ_test_support.py`).

---

## Trunk-Grafting Guidance & Invariants

- **Worker Capture Wire Contract (`qwen_worker/protocol.py` <-> `engine.py` <-> `crates/portia-runtime/src/stdio_client/`):** Keep `capture_layers` (plus single-layer `capture_layer` alias used by `portia-rpc`), `capture_residual`, `captured_layers`, and `top_token_ids` synchronized across Python and Rust `protocol.rs`.
- **Rust <-> Python `garak` Tables (`garak_lab/organ_compile.py`):** `_RULE_NAME_TO_SLOT_IDX` and `_RECIPE_ALIASES` / `CANONICAL_RECIPES` mirror `crates/portia-garak/src/specs/` and `crates/portia-cli/src/compile_garak/mod.rs`; update both sides together when adding recipes or slots.
- **Activation Cache Invalidation (`garak_lab/model_capture.py`):** Cached captures key on `CONT_CACHE_SCHEMA_VERSION` + `state_bundle_fingerprint`; bump `CONT_CACHE_SCHEMA_VERSION` whenever capture hook semantics change.

## Verification

```bash
nix-shell --run "python3 -m unittest discover -s scripts -p 'test_*.py'"
nix-shell --run "python3 scripts/portia_qwen_stdio_worker.py --self-test"
```
