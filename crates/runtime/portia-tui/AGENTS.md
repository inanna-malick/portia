# `portia-tui` — Agent Map (`crates/runtime/portia-tui/AGENTS.md`)

`portia-tui` is Portia's terminal UI built on `tokio` + `iocraft 0.9` + `crossterm` + `sqlparser`. It supports split-drawer fullscreen mode (`portia-cli tui`) and `--inline` scrollback mode (`--width` / `--height` / `COLUMNS` / `LINES`), streaming live token generation and pausing cleanly on out-of-context `[MODE: Write]` confirmation docks.

---

## Module Map

- Use the SQL runtime without default features: the UI does not build FK pointer circuits or depend directly on the weight compiler.

- `src/app/` (`7` files) — `iocraft` component tree & input dispatch:
  - `mod.rs`, `chrome.rs`, `workspace_view.rs` — `PortiaTuiApp`, `PortiaWorkspaceSnapshot`, header scale/cartridge badges, and two-pane layout.
  - `confirm_dock.rs`, `ask_session.rs` — `WriteSqlConfirm` (`WriteConfirmMenuChoice { Approve, Deny, Revise }`) and `ConversationalClarify` interactive docks communicating typed `SessionInterruptReply` values over `mpsc::Sender<Option<SessionInterruptReply>>`.
  - `key_dispatch.rs` — Keybindings (`Ctrl+T` sidebar toggle, `Ctrl+Q`/`Ctrl+C`/`Ctrl+D`, `Ctrl+U`/`Ctrl+W`/`Ctrl+A`/`Ctrl+E`, `Esc` cancel, `PageUp`/`PageDown`, `Shift+Up`/`Shift+Down`).
  - `snapshot.rs` — Headless frame renderer (`render_two_pane_tui_frame`), `detect_terminal_size`, and surfaced error formatters.
- `src/runtime/` houses the background SQL actor, worker, and command channels. `engine.rs` calls `portia_rpc::session_driver::drive_sql_session` and renders its `SqlSessionUpdate` stream. The shared Qwen runtime streams thinking and retained planning separately. The trace drawer shows active turn spans rather than the folded KV cache. The runtime applies `TurnDecodePolicy::default()` with separate thinking and payload budgets. `actor.rs` handles token-boundary cancellation. Set `PORTIA_SESSION_LOG` to record session frames.
- `src/state/` (`7` files) — `TwoPaneTuiState` (carrying `write_policy: SessionWritePolicy`), `InteractionItem::AssistantTurn` (carrying pre-parsed `Option<portia_sql::ResultPayload>`), grapheme-safe `ComposerBuffer`, `PromptHistory`, `PaneScrollViewport`, `ask_effect.rs` (`latest_write_confirm_state`, `classify_coroutine_step_effect`), `model_scale.rs` (`TuiModelScaleSpec` re-exporting `portia_rpc::ModelScaleSpec`), and `recording.rs` (`AnnotatedContextSpan`).
- `src/transcript/` (`8` files — at directory cap) — Left-pane rendering:
  - `workspace.rs` — Default `SidebarMode::Hidden` clean workspace renderer (`build_clean_workspace_lines`).
  - `ooda.rs`, `sql_highlight.rs` (`sqlparser`), `result_table.rs` (Unicode grids), `result_cards.rs` (`/x` vertical record cards), `prose_cards.rs`, and `export.rs` (`/export <path.csv|path.json>` reusing `portia_runtime::allocate_unique_json_column_keys`).
- `src/trace/` (`4` files) — Right-pane inspector (`Ctrl+T` / `/trace`): `drawer.rs`, `epochs.rs` (`CartridgeEpoch` backed by `portia_rpc::coalesce_span_epochs`), and `tokens.rs` (`ControlTokenBadge`).
- `src/tests/` (`8` files) & `tests/proptest_composer_and_ansi_sanitization.rs` — Unit, streaming-span, wrapping, multi-scale, and `proptest` ANSI/control-sequence sanitization suites.

---

## Trunk-Grafting Guidance & Invariants

- **Worker snapshots and local presentation:** `TuiSessionSnapshot` carries the worker's session facts. `TwoPaneTuiState` retains the operator's display preferences when the UI installs a new frame. Adjacent snapshots coalesce before each control event. The access mode and model profile are pinned at session open, and Qwen3.5 token annotations require a Qwen3.5 profile.
- `run_actor_task_turn` resets `TurnCancelSignal` before each turn. Its atomic flag signals cancellation to the SQL driver. Its watch channel wakes `await_ui_ask_reply` when an operator cancels a pending confirmation. [Turn setup and reply handling](src/runtime/actor.rs) · [Cancellation signal](src/runtime/commands.rs)
- **KV Coherence & Durable Write Receipts (`WarmKvSessionState`, `src/runtime/actor.rs`):** The shared session driver invalidates KV on cancellation, error and turn-limit truncation. The actor rolls back the streaming display on interruption. Interactive shells emit `WorkerToUiEvent::InlineTurnCompleted` + explicit `HarnessNote` durable-write banners whenever `>= 1` Portia SQL writes committed (`EpisodeObservation::write_committed`) before cancel/error, and pass `SessionResetPolicy::ResetKvPreserveDbSession` on the subsequent prompt so wiped worker KV is reset cleanly while `SessionDbWriteLedger` (`driver.has_unverified_writes()`) and probed schemas survive (`reset_interactive_sql_session` in `runner.rs` is the single `/reset` trunk, clearing candidate read/probe state while preserving `SessionDbWriteLedger`). `result_table.rs`, `result_cards.rs`, `workspace.rs`, and `ooda.rs` surface `ReadCompleteness::{AbortedBeforeFirstRow, TruncatedAfterRows}` explicitly instead of `"0 rows returned"`.
- Apply `sanitize_terminal_text` or `sanitize_terminal_single_line` to untrusted text before display. Remove wire framing when presenting model envelopes. Parse the outer Result envelope and render its row values with terminal sanitization so a literal `<sql>` in a cell survives. [Cell rendering](src/transcript/result_cards.rs) · [Literal-tag regression](src/tests/streaming.rs) · [ANSI sanitization tests](tests/proptest_composer_and_ansi_sanitization.rs)

- Terminal result cards show the committed rows above the summary. The SQL actor returns typed interrupt replies to the episode machine.

## Verification

```bash
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-tui'
```
