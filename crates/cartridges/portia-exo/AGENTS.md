# Exo coding VM

Exo runs Inkling-2-Mini's native `tml_v0` protocol. Read the [architecture decisions](../../../docs/EXO_ARCHITECTURE_DECISIONS.md) and the [core token and channel contracts](../../foundation/portia-core/AGENTS.md). A turn retains constrained Markdown thinking, selects one outbound `ExoChannel` opcode and decodes the channel-specific payload. Parent and child messages use distinct inbound role tokens.

| Change | Owner |
| --- | --- |
| Tool declaration, request decoding or payload grammar | `ExoToolSpec` ties each operation to its schema. Live turns use `ExoWireProfile::LegacyJson`. Callers can select `NativeSympathetic` through the explicit profile APIs. Both use the fluent Fold grammar. See the [tool schemas](src/schema/), [wire builder and decoder](src/automaton/exo_isa_wire.rs), [codecs](src/schema/wire_codec/) and [grammar algebra](src/schema/lark_algebra.rs). |
| Available actions and required verification | `ExoEpistemicState` tracks worktree posture, mutation epoch and inspection. Successful Read/Rg marks the current epoch as observed. An applied edit advances the epoch. Respond requires zero active children. In `ReadWrite` the root and writable speculative children require `VerifiedDiff`. Other writable children can also report a clean tree after one turn with zero consecutive check failures. A child without a write lease can report after one turn. `VerifiedExoTurnActuation` (`VerifiedSeededThink` and `VerifiedGuidedExoTurn`) checks guided turn requests against `legal_channels`, the active `ExoWireProfile` codec and `.lark` grammar, `MarkdownDoc::GENERATION_LARK`, and the active thinking budget before worker or sandbox execution. See [`can_respond_cleanly`](src/automaton/mod.rs), the [action mask](src/automaton/coalgebra.rs) and [guided turn verification](src/automaton/guided_turn.rs). |
| Thinking, Fold and resume | [dom](src/dom/). `MarkdownDoc::GENERATION_LARK` governs thinking. [Fold evaluation](src/dom/algebra.rs) transforms the context tree, and [snapshot cursors](src/dom/snapshot_cursor.rs) bind retained token and bank prefixes. The sandbox owns VCS state. |
| Fork, join, mailbox, pause, injection or replay | [scheduler](src/scheduler/) and its [engine](src/scheduler/engine/). `ActorScheduler` enforces role and path leases and executes `stage_guided_turn` / `step_injected_turn` (`SeededThink` and `GuidedReplay`) through the single turn coalgebra, recording `ExoTurnOrigin` across stream records, D1 provenance and CPU replay tapes. Account for warm and cold KV paths, collared splices, Visit-41 interventions and verified integration when changing a transition. |
| Guest filesystem, VCS or process execution | [portia-sandbox](../../runtime/portia-sandbox/AGENTS.md). The [Exo sandbox bridge](src/sandbox/) maps typed guest replies to tool outcomes. |
| DeepSWE rollout, trace or worker implementation | [flight and gym](../../worlds/portia-exo-lab/AGENTS.md) and [Python workers](../../../scripts/AGENTS.md) |

The scheduler builds fork charters with the active BPE encoder and preserves oversized scaffold diffs in the child spill file. It binds `ExoWireProfile` to the Byte-0 declaration, `ExoBranchOptions`, strict channel decoder and CPU tape. Fresh actor boots emit one role-framed effort message. Cached clones inherit the parent’s effort frame and value. Fold, Rewind and cold replay preserve the physical IDs. The stream records the verified thinking closure, selected-channel termination and effective capture provenance. A thinking-budget abort identifies the actor and sampled phase before tool dispatch.

Pure schema and domain transitions stay independent of subprocess and transport I/O. The [public crate](src/lib.rs) enforces exhaustive enum handling and its safety lints. Keep recoverable tool errors distinct from harness faults.

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-exo'
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo clippy -p portia-exo --all-targets -- -D warnings'
```

Start with [grammar conformance](tests/native_wire_hlist_proptest.rs), [episode replay](tests/automaton_episode.rs) or [scheduler properties](tests/actor_scheduler_proptest.rs) according to the boundary under investigation.
