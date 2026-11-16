# `scripts` — Python Worker & GPU Lab Map (`scripts/AGENTS.md`)

`scripts/` contains the Python PyTorch/llguidance inference worker and the `garak` capture/evaluation lab scripts. All conic optimization (`clarabel`), SQL execution (`sqlx`), `.safetensors` surgery (`safetensors-surgeon`), report scoring (`portia-garak-score`), and episode state machines (`RelayMachine`, `EpisodeMachine`) live in Rust; keep Python focused on PyTorch forward passes, HuggingFace model/dataset loading, and `llguidance` bitmask application.

---

## Directory Map

- `portia_qwen_stdio_worker.py` & `qwen_worker/` — Dumb-tensor JSON-over-stdio inference worker spawned by `portia-runtime`:
  - `protocol.py` — Dispatches JSON-line ops: `runtime_metadata`, `drop_kv_slot`, `reset_session`, `begin_task` (Rust `reset_task_state`), `prefill` (with `reset_kv: bool` request field), `sample_token`, and `consume_token`.
  - `engine.py` — `QwenWorkerEngine` forward pass, per-slot KV/logits/`active_ll_matcher`/`rope_deltas` clearing (`reset_session` & `prefill(..., reset_kv=True)`), `post_attention_layernorm` activation hooks (`pre_mlp` + `residual`, returning `captured_layers` and `top_token_ids`), incremental UTF-8 BPE decoding, and pinned-memory `llguidance.torch` logit bitmasking.
  - `kv_slot.py` — Per-session KV slot dataclass managed by `engine.py`.
  - `mlp_banks.py`, `cartridge.py` — Widened `SwiGLU` (`gate_proj`, `up_proj`, `down_proj`) bank swapping (`Base`, `OrientTrunk`, `ModePlan:*`, `ModePayload:*`).
  - `checkpoint.py`, `grammar.py`, `self_test.py` — Checkpoint loader (`Qwen3.5` text + VLM wrappers on CUDA/MPS/CPU), `llguidance` matcher setup, and `--self-test`.
- `portia_six_organ_gpu_lab.py` & `garak_lab/` (`13` modules) — Activation capture, Rust `portia-cli compile-garak` bridge, static `.safetensors` export, and multi-organ evaluation:
  - `lab_runner.py`, `cpu_self_check.py` — Top-level GPU lab and `--self-check` CPU pipeline drivers.
  - `capture_lib.py`, `model_capture.py`, `epistemic_readout.py`, `lexical_stance.py`, `boundary_specs.py`, `bundle_splits.py` — Contrastive readout extraction, layer activation capture (with `CONT_CACHE_SCHEMA_VERSION` + `state_bundle_fingerprint` cache invalidation), and `.safetensors` sidecar serialization.
  - `organ_compile.py`, `rust_cli_bridge.py` — Bridges recipe aliases (`_RECIPE_ALIASES`) and slot names (`_RULE_NAME_TO_SLOT_IDX`) into `portia-cli compile-garak`.
  - `eval_lib.py`, `inline_spans.py`, `capability_eval.py`, `semantic_nli_judge.py` — Post-surgery probe generation, capability retention checks (`datasets`), and NLI scoring.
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
