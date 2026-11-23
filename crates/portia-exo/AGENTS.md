# `portia-exo` — Agent Map (`crates/portia-exo/AGENTS.md`)

`portia-exo` implements the `Exo` Coding VM for `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini`) over native `tml_v0` control tokens, strictly separating pure `recursion::MappableFrame` algebras and prompt-free coalgebras (`schema/`, `automaton/`, `dom/`) from container execution drivers (`sandbox/`, `bin/portia_exo_guest.rs`). Read [`../../docs/EXO_ARCHITECTURE_DECISIONS.md`](../../docs/EXO_ARCHITECTURE_DECISIONS.md) (`ADR-01` .. `ADR-15`) before modifying any module in this crate.

---

## Compiler-Enforced Crate Rails (`ADR-14`)

`src/lib.rs` enforces `#![forbid(unsafe_code)]`, `#![deny(clippy::wildcard_enum_match_arm)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, with `thiserror` v2 error hierarchies (`ModelVisibleToolError` vs. `HarnessInternalError`) and `<= 8` `.rs` files per directory.

---

## Module Map (`<= 8` `.rs` Files per Directory)

- `src/lib.rs`, `src/error.rs`, `src/types.rs` — Public doorway re-exports, recoverable `ModelVisibleToolError` vs. fail-closed `HarnessInternalError`, Wave-1 `ExoTool` (8 variants: `Read, Rg, Edit, Bash, Fold, Commit, Rewind, Respond`), Wave-2 `@scaffold` capabilities (`ActorId` `"exo/<id>.__exo"` / `"impl+parser"` bijection, `WorkspaceLease`, `OwnedPathSet`, `ADR-02`), `NonEmptyVec<T>`, `WorkspaceRelPath`, and typed request/outcome structs.
- `src/schema/` (`5` files: `mod.rs`, `defs.rs`, `lark_algebra.rs`, `declare_algebra.rs`, `proptest_support.rs`) — Pure `0`-I/O schema layer (`ADR-06`, `ADR-13`, `ADR-15`):
  - `JsonSchemaFrame<A>: recursion::MappableFrame`, `SchemaNode`, and `trait ExoToolSpec` implemented across all 8 Wave-1 request types.
  - Three `collapse_frames` catamorphisms: Held-Karp $2^N$ subset-DFA `UnorderedJsonObjectLark`, Byte-0 `EXO_WAVE1_TOOL_DECLARE_JSON`, and key-permuted `proptest` generators, plus `proptest_support` (`arb_actor_id`, `arb_workspace_rel_path`, `arb_hostile_tml_string`).
- `src/automaton/` (`3` files: `mod.rs`, `coalgebra.rs`, `tml_v0_wire.rs`) — Prompt-free (`∀prompt` Free Theorem) `ExoEpistemicState` & `ExoEpisodeState` (`CoalgebraDomainEnv<InklingTmlV0Protocol>`), `WorktreePosture` (`Clean | DirtyUnverified | DirtyCheckFailed | VerifiedDiff` over tracked `jj` paths, `ADR-07`), pure `legal_tools` / `advance`, two-stage `build_routed_span_branches` (`OrientTrunk -> ExoPayload(tool)`), and duplicate-key-rejecting `parse_tool_invoke_json`.
- `src/dom/` (`5` files: `mod.rs`, `algebra.rs`, `fold_ast.rs`, `fold_parser.rs`, `snapshot_cursor.rs`) — Pure `RoseTree<ContextNode>` Context DOM storing sealed `FramedWireTokens` on every leaf (`ADR-12`), `MutationStamp` / indestructible `MutationReceiptStub` anti-self-amnesia receipts, pure-Rust `fold` eDSL parser (`MAX_FOLD_AST_NODES = 256`), and exact `SnapshotReplayPlan` cursor (`ADR-08`).
- `src/sandbox/` (`6` `.rs` files: `mod.rs`, `guest_protocol.rs`, `guest_wire.rs`, `guest_client.rs`, `jj_dag.rs`, `combinators.rs`, plus `guest_exec/{mod,read_rg,edit,run_cmd}.rs`) & `src/bin/portia_exo_guest.rs` — End-to-end typed `GuestOp` / `GuestOpReply` `4`-byte BE length-prefixed wire (`0` `serde_json::Value`, `ADR-09`), `< 1s` host `InProcessGuestPort`, persistent `docker exec -i` `ContainerGuestClient` (`8 KiB` `stderr` ring + `PendingRequestCancelGuard` + `killpg` reaper), colocated `JjSandbox<P: GuestExecPort>` seeding `.git/info/exclude` (`TRACKED_GIT_EXCLUDE_PATTERNS`, `ADR-07`), and Wave-1 `ExoToolExecResult` combinators.

---

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 PROPTEST_CASES=64 cargo test -p portia-exo"
```
