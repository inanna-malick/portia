# `portia-runtime` — Agent Map (`crates/portia-runtime/AGENTS.md`)

`portia-runtime` drives multi-turn episodes between any `EpistemicDomainEnv` (`portia-sql`'s `LiveSqlSessionDriver` or `portia-rust-ast`'s `LiveRustAstDailyDriver`) and the Python PyTorch/llguidance stdio worker (`scripts/portia_qwen_stdio_worker.py`). It depends on `portia-core` and `portia-compiler` (`LayerMap`, `model_identity`, `WireCartridgeManifestJson`).

---

## Module Map

- `src/env.rs` — Prompt-blind `EpistemicDomainEnv` and `EpisodeObservation` traits, `TurnStepDisposition` (`AutoContinueDb`, `SuspendForAsk`, `YieldToPrompt`), `AskWidgetKind` (`WriteSqlConfirm`, `ConversationalClarify`), `AskChitchatPolicy`, and `CachedTurnGrammar`.
- `src/episode/` — Resumable OODA episode state machine:
  - `mod.rs`, `steps.rs`, `types.rs` — `EpisodeMachine` (`poll_step_with`, `resume_ask_reply`), `EpisodeYield` (`AwaitingAsk`, `Finished`), `SessionResetPolicy` (`ResetModelAndEnvSession` vs. `PreserveWarmSessionKv`), and `EpisodeStreamEvent`.
  - `relay_driver.rs` — Drives one assistant turn (`[MODE:` -> `ModePlan` -> `ModePayload` -> `</close_tag>` + `<|im_end|>\n`) via `portia_core::relay::RelayMachine` with once-per-phase grammar mounting (`grammar_mounted_for_phase`).
  - `cycle.rs` — `SessionEvent<Obs>`, `SessionOutcomeStatus`, `RunCompletionState`, `SessionRunError`, `summarize_session_outcome`, `emit_session_outcome_stderr`, `attach_session_error`, `TurnCycleDetector`, and `SessionSummaryReceipt`.
- `src/stdio_client/` — Subprocess worker transport (`6` files):
  - `protocol.rs`, `pipes.rs`, `mod.rs`, `session_ops.rs`, `mount_state.rs`, `launch.rs` — `WorkerTransport` trait, `StdioQwenWorkerClient` (`prefill`, `prefill_untraced`, `sample_token`, `consume_token`, `reset_session`, `reset_task_state` / wire `begin_task`, `select_kv_slot`, `clone_kv_slot`, `drop_kv_slot`), `SharedStdioWorkerHandle` (`kv_slot` multiplexing & `clone_kv_slot`), `runtime_metadata` startup handshake, JSONL wire tracing, and `spawn_configured_worker` (honoring `PORTIA_PYTHON`, `PORTIA_CARTRIDGE_JSON`, and worker timeout env vars).
- `src/wire/` — Exact ChatML framing & branch replay:
  - `mod.rs`, `sanitize.rs` — `format_lotl_user_prompt_envelope` (`<|im_start|>user\n{safe_prompt}<|im_end|>\n`, zero system prompt), `partition_user_prompt_prefill_spans` / `PlannedPrefillSpan`, `ObservationWireChunk`, `allocate_unique_json_column_keys`, `truncate_wire_cell_value`, and `MAX_WIRE_*` caps.
  - `spans.rs`, `replay.rs` — `EpisodeWireSpan` (live turns record variable-length `EpisodeSpanKind::AssistantRelaySpan` steps, while replay/calibration synthesize the 4 canonical `AssistantCollapsedSpan`s via `emit_replay_spans_for_turn` / `emit_replay_spans_for_episode`), `replay_wire_spans_into_worker`, and `fast_forward_turn_in_env`. Live-history replay coalesces adjacent resolved bank/pen runs into `prefill.token_batches` requests, preserving each model forward and the IDs consumed at healed or split boundaries. Synthetic calibration history uses text prefill.
- `src/calibration/` — Calibration activation harvester (`drive_teacher_forced_or_on_policy_capture_turn` & `drive_calibration_turn_with_prefix_cache`):
  - `mod.rs`, `prefix_cache.rs`, `types.rs`, `plan.rs`, `forced.rs`, `tests.rs` — Bounded 6-slot LRU `CalibrationPrefixSlotCache` (`"cal_pfx_0" .. "cal_pfx_5"` via `clone_kv_slot` / `drop_kv_slot`), `prefill_untraced` suffix prefill, `OrientTrunk` capture at `TURN_OPEN_PREFILL`, `ModePlan` stepping, UTF-8/multibyte-safe `ModePayload` token forcing, and `CaptureBoundary` classification (`RouterDecision`, `RouterBackground`, `Opener`, `AfterSelect` strictly disjoint from `Background` at `pos = 1`, `Field`, `Value`, `Background`, `CloseTag`). `CloseTag(0)` predicts the first token of the full newline-prefixed route suffix. Captured replay spans keep each preceding suffix token under `ModePayload` and switch to `Base` when the tag completes.
- `tests/` — 6 integration/property test suites (`episode_calibration_replay_tests.rs`, `proptest_relay_wire_replay_seam.rs`, etc.) plus `tests/common/{mod,worker}.rs` mock worker harness.

---

## Trunk-Grafting Guidance & Invariants

- **CRITICAL `prefill` vs. `prefill_untraced` Gotcha (`src/stdio_client/mod.rs:237-239`, `pipes.rs:257`):** Passing `CaptureRequest::none()` to `worker.prefill(...)` falls back to the client's `default_capture`! Any history/replay/close-suffix prefill that must NOT record activations MUST call `worker.prefill_untraced(...)` (`calibration/mod.rs`, `wire/replay.rs`).
- **KV Disposition Drill Order:** On any multi-span prefill or branch replay, only the **first** span carries `initial_disposition` (`ResetSessionKv` or `PreserveStatefulSessionKv`); every subsequent span in that turn/replay must pass `KvPrefillDisposition::AppendIntraTurnKv` (`replay.rs:186-191`, `calibration/mod.rs:49-62`).
- **Single Replay Formatter (`src/wire/replay.rs:55-88`):** Replay bytes must match live `RelayMachine` output byte-for-byte, including conditional plan separators and payload whitespace preceding the close-tag delimiter. Any new `EpisodeSpanKind` must update both `spans.rs` (`to_lotl_chunk`) and `replay.rs`.
- **Once-Per-Phase Grammar Mounting (`src/episode/relay_driver.rs:103-108`):** `grammar_mounted_for_phase` ensures a grammar spec is mounted once at the start of each relay phase; re-sending grammar specs mid-span resets `llguidance` matcher state in Python.

- `resume_ask_reply`, environment callbacks and fast-forward replay take `SessionInterruptReply`. A terminal ask records a completed exchange and closes the task without an observation prefill.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=32 cargo test -p portia-runtime"
```
