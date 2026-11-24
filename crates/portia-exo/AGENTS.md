# `portia-exo` — Agent Map (`crates/portia-exo/AGENTS.md`)

`portia-exo` implements the `Exo` Coding VM for `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini`) over the `15`-token Parent-Hub Special-Token ISA (`13` outbound `ExoChannel` opcodes + `2` cloned inbound `ExoRoleEnvelope` tokens), strictly separating pure `recursion::MappableFrame` algebras and prompt-free coalgebras (`schema/`, `automaton/`, `dom/`, `scheduler/`) from container execution drivers (`sandbox/`, `bin/portia_exo_guest.rs`). Read [`../../docs/EXO_ARCHITECTURE_DECISIONS.md`](../../docs/EXO_ARCHITECTURE_DECISIONS.md) (`ADR-01` .. `ADR-15`) before modifying any module in this crate.

---

## Compiler-Enforced Crate Rails (`ADR-14`)

`src/lib.rs` enforces `#![forbid(unsafe_code)]`, `#![deny(clippy::wildcard_enum_match_arm)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, with exhaustive `thiserror` v2 error hierarchies (`ModelVisibleToolError`, `HarnessInternalError`, `SchedulerError`) and `<= 8` `.rs` files per directory.

---

## Module Map (`<= 8` `.rs` Files per Directory)

- `src/lib.rs`, `src/error.rs`, `src/types.rs` — Public doorway re-exports, recoverable `ModelVisibleToolError` vs. fail-closed `HarnessInternalError`, canonical `13`-variant `ExoToolCall` & `ExoToolOutcome` unified over `portia_core::exo::ExoChannel` (`Read, Rg, Edit, Bash, Python, Fold, Commit, Rewind, Fork, MsgSubagent, MsgParent, Escalate, Respond`), `ActorId` (`"impl/parser"` <-> `"exo/impl/parser.__exo"` <-> `"impl+parser"` bijection, `ADR-02`), `WorkspaceLease`, `OwnedPathSet`, `ForkBootMode` (`CachedClone`, `DoorwayFresh`), `SubtaskSpec`, `NonEmptyVec<T>`, `WorkspaceRelPath`, and `EpisodeObservation<InklingExoIsaProtocol>`.
- `src/schema/` (`5` files: `mod.rs`, `defs.rs`, `lark_algebra.rs`, `declare_algebra.rs`, `proptest_support.rs`) — Pure `0`-I/O schema layer (`ADR-06`, `ADR-13`, `ADR-15`):
  - `JsonSchemaFrame<A>: recursion::MappableFrame`, `SchemaNode`, and `trait ExoToolSpec` implemented across all `13` `ExoChannel` request types.
  - Three `collapse_frames` catamorphisms: direct `start: ws obj_0 ws` Held-Karp $2^N$ subset-DFA `UnorderedJsonObjectLark`, Byte-0 `EXO_TOOL_DECLARE_JSON` (`render_exo_tool_declare_json`, matching `portia_core::exo::EXO_TOOL_DECLARE_XML`), and key-permuted `proptest` generators, plus `FoldFluentLark` (`compile_fold_fluent_lark` `O(1)` cyclic Kleene-`*` grammar for `Fold`) and `proptest_support` (`arb_actor_id`, `arb_workspace_rel_path`, `arb_hostile_tml_string`).
- `src/automaton/` (`3` files: `mod.rs`, `coalgebra.rs`, `exo_isa_wire.rs`) — Prompt-free (`∀prompt` Free Theorem) `ExoEpistemicState` & `ExoEpisodeState` (`CoalgebraDomainEnv<InklingExoIsaProtocol>`, default `TmlReasoningEffort::XHigh099` and `strip_completed_thinking_from_kv = false`, `clause_token_spans`, `uncommitted_dirty_paths` / `dirty_base_rev_short`, `apply_fold_program` + `take_pending_kv_splice`), `ExoActorRole` (`RootSupervisor | Subagent`), `WorktreePosture` (`Clean | DirtyUnverified | DirtyCheckFailed | VerifiedDiff | IntegrationUnverified` over tracked `jj` paths, `ADR-07`), freeform Turn-0 `legal_channels` & `advance` (`Fork` open when `!posture.is_dirty()`, `Fold`/`Rewind` gated on `turns_elapsed >= 1`, `consecutive_check_failures >= 2` or `Rewind` arming `Visit41DeflationWireSpec`), Option C `build_exo_isa_branches` / `build_exo_isa_branches_with_hud` (`ExoPlanGearShiftSpec` on `{Fork, Fold, Rewind, Commit, MsgParent, MsgSubagent}` + live `[kv=...]` HUD on `Fold`), and strict `parse_channel_payload`.
- `src/dom/` (`6` files: `mod.rs`, `markdown_ast.rs`, `algebra.rs`, `fold_ast.rs`, `fold_parser.rs`, `snapshot_cursor.rs`) — Pure `RoseTree<ContextNode>` Context DOM (`Context ⊥ VCS`: `{ RootSession, Byte0System, UserGoal, TurnRecord, FoldedSection, PinnedFileExcerpt }`, `ADR-08`, `ADR-12`), `MarkdownDoc` / `MarkdownSection` (`MarkdownSectionFrame: recursion::MappableFrame`, lossless untouched round-trip, signed Python `[i]`/`[lo:hi]` indexing, `replace_section`, `drop_sections_except`, `trim_thinking`, `trim_for_child_boot`) / `BracketKey` / `ThinkingLensOp` structured CoT lens AST, pure-Rust `fold` eDSL parser (`MAX_FOLD_AST_NODES = 256`), exact `SnapshotReplayPlan`, and `4`-token `ShortConv`-collared `Collar4SplicePlan` (`compute_collar4_splice_plan`).
- `src/scheduler/` (`4` files: `mod.rs`, `bpe_encoder.rs`, `boot.rs`, `engine.rs`) — Typed Parent-Hub `ActorScheduler` couplers (`ActorNodeId`, `SupervisorMailboxMsg`, `ActorTurnOutcome`, `ActorSchedulerConfig`, `SchedulerError`, `ADR-02`), `PlainBpeEncoder` (`HfPlainBpeEncoder` + `BytePlusOneBpeEncoder` + `resolve_tokenizer_json_for_model`), `DoorwayFresh` / `CachedClone + BOOT_TRIM` child boot, and coalgebraic `ActorScheduler` (`SchedulerRunReceipt` retaining `last_turn_pre_state` & `last_turn_tokens`).
- `src/sandbox/` (`6` `.rs` files: `mod.rs`, `guest_protocol.rs`, `guest_wire.rs`, `guest_client.rs`, `jj_dag.rs`, `combinators.rs`, plus `guest_exec/{mod,read_rg,edit,python_repl,run_cmd}.rs`) & `src/bin/portia_exo_guest.rs` — End-to-end typed `GuestOp` / `GuestOpReply` (`Read`, `Rg`, `Edit`, `PythonRepl` / `PythonDone`, `RunCommand`, `CaptureDirModes`, `RestoreDirModes`) over bounded `8 MiB` `4`-byte BE length-prefixed frames (`BoundedFrameBuf`, `ADR-09`), `< 1s` host `InProcessGuestPort`, persistent `ContainerGuestClient` (`killpg` reaper), colocated `JjSandbox<P: GuestExecPort>`, and single-workspace `execute_exo_tool_call` combinators.

---

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-exo && CARGO_BUILD_JOBS=2 cargo clippy -p portia-exo --all-targets -- -D warnings"
```
