# `portia-exo` — Agent Map (`crates/portia-exo/AGENTS.md`)

`portia-exo` implements Portia's 14-opcode `Exo` Recursive Actor-VM for `Inkling2Loop` (`thinkingmachines/Inkling-2-Mini`) and multi-agent coding sessions, pairing `portia-core::exo::ExoChannel` with stateful `llguidance` Kleene-`*` grammars, an immutable Rose-Tree `ContextTree` DOM, colocated Jujutsu (`jj`) workspaces, and a coroutine `ActorScheduler`.

---

## Module Map (`<= 8` `.rs` Files per Directory)

- `src/lib.rs` — Public doorway re-exports across `automaton`, `dom`, `jj_sandbox`, `combinators`, and `scheduler`.
- `src/automaton/` — Prompt-free (`∀prompt` Free Theorem) 5-register `ExoModeAutomaton::legal_channels(state)`, Kleene-`*` `.lark` payload grammars (`channel_payload_lark`), and H=0 capability-lease & oracle-sealed field admission (`ExoAdmissionGate`).
- `src/dom/` — Immutable Rose-Tree `ContextTree`, Markdown thinking AST, `ctx` lens mutations (`FoldCommandSpec`, mutating-turn receipt stubs preventing `del ctx.tN` epistemic self-amnesia, `ReadResult` `.lines` slicing), `REWIND` tail cropping, and ephemeral `FOLD` SWA HUD rendering.
- `src/jj_sandbox.rs` — Colocated `jj` + `git` workspace engine (`checkout_workspace`, `seal_checkpoint` with dirty-child auto-rebase, `create_integration_merge` OctoMerge conflict detection, `rewind_workspace`).
- `src/combinators.rs` — Workspace execution combinators (`read`, `rg`, `bash` with worktree `PYTHONPATH`, byte-diff-guarded no-op-safe `edit`, `commit`, `rewind`, `fork`, IPC envelopes, `escalate`, `respond`).
- `src/scheduler/` — `EpisodeDriver` and lockstep/race `ActorScheduler` implementing **Doorway-Preloaded `< 450`-Token Fresh Boot** on `ExoForkKind::{Subtasks, Helper}` (shared Byte-0 `tool_declare + Kernel Card` KV prefix + `S_0` doorway & `owned_paths` excerpts) and **CPU-Paged 48-Visit KV Clone** on `ExoForkKind::Speculative`.

---

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-exo"
```
