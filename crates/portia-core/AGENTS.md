# `portia-core` — Agent Map (`crates/portia-core/AGENTS.md`)

`portia-core` is the zero-IO foundation crate defining Portia's shared domain vocabulary, phase-bank coordinates, provenance keys, BPE boundary healing, and the single-pen `RelayMachine` token-boundary automaton. Every other `portia-*` crate depends on `portia-core`; keep it small, deterministic, and free of database, network, or solver dependencies.

---

## Module Map

- `src/lib.rs` — `Mode` (`Mode::ALL`: `Probe`, `Read`, `Ask`, `Write`, `Result`, `Abstain`), `RouteTag` (`ToDatabase` = `<sql>..</sql>`, `ToInquirer` = `<to_user>..</to_user>`, `Result` = `<result>..</result>`), Qwen3.5 `[MODE:` first and continuation BPE token IDs (`qwen35_first_token_id`, `qwen35_continuation_token_ids`), `RouterSlotPair`, and `CoreProtocolError`.
- `src/language.rs` defines the eight scenario languages shared by the SQL nursery and Rust fixtures. It owns their ISO codes, flexible CLI parsing and localized task preambles.
- `src/slot_types.rs` — Strongly-typed coordinate newtypes (`LayerIndex`, `TokenId`, `BaseIntermediateSize`, `RelativeSlotOffset`, `PhysicalSlotIndex`) preventing raw `usize` / `u32` mix-ups across compiler and runtime seams.
- `src/exo/mod.rs` — `Inkling2Loop` / `Exo` 14-opcode single-token ISA (`ExoChannel` `200039..200057`, keeping `200054` reserved as `image_token`), inbound `ExoRoleEnvelope`s (`200042..200044`), `ExoForkKind` (`Subtasks`/`Helper` doorway-preloaded `< 450`-tok fresh boot vs `Speculative` CPU-paged KV clone), `EXO_TOOL_DECLARE_XML`, and `ExoSpliceReceipt`.
- `src/mount_policy.rs` — `CartridgeBank` (`Base`, `OrientTrunk`, `ModePlan(Mode)`, `ModePayload(Mode)`, `ExoPlan(ExoChannel)`, `ExoPayload(ExoChannel)`, `PrefillSegment(PrefillSegmentKind)`), `MountPolicy`, `PenOwner` (`HarnessPen`, `RouterPen`, `PayloadPen`), `BankResolutionPolicy`, and persisted `WireBankKey` (`wire_key` / `from_wire_key`).
- `src/domain/` — Shared database schema, scale-band, & confirmation types:
  - `result/` — Flat public result rows, canonical SQL scalar values, and typed relation comparison.
  - `epistemic.rs` — The 20 shared calibration and compiler rules, mode decisions, stable wire slugs, and natural-language plans.
  - `schema.rs`, `foreign_key.rs` — `TableSchema` with `RelationKind::{BaseTable, View}`, `ColumnSchema` (incl. `has_default`), `CanonicalSqlType`, `ColumnConstraint`, `ForeignKeyEdge` (`foreign_keys` + incoming `referenced_by`), `unique_constraints`, `triggers`, `view_definition`, `ForeignKeyDeleteRule`.
  - `write_confirm.rs` — `WriteConfirmState { Ready, OperatorVetoed }`, typed `SessionInterruptReply`, and `WriteConfirmReply { Approve, Veto, Revise(String) }`.
  - `scale_bands.rs` — 4-band `BiasedScaleBand` (`SubSweetSpotFloor`, `TacticalSweetSpot`, `DeepDungeon`, `ExtremeBossFloor`), `NeedleDepthBand`, and `CollisionLocus` shared with `portia-nursery`.
  - `benchmark_decoys.rs` — Quarantined decoy column classifiers (`ColumnAliasClass`, `matched_decoy_pattern`, `is_quarantined_decoy_column_name`) used strictly by evaluation/test oracles (never runtime `.lark` generation).
- `src/relay/` — Single-pen turn framing & `SpanCartridge` seam (`8` files in `src/relay/` + `src/relay/tests/`):
  - `mod.rs` — `TURN_OPEN_PREFILL` (`<|im_start|>assistant\n<think>\n[MODE:`), `POST_MODE_FRAMING`, `TURN_CLOSE_SUFFIX` (`<|im_end|>\n`), `PLAN_BODY_SINGLE_LINE_LARK`, and `format_assistant_turn_payload_framing`.
  - `wire_spec.rs` — `GrammarCartridgeSpec` (`Unconstrained`, `LiteralSet`, `Regex`, `JsonSchema`, `LarkGrammar`), `PayloadGrammarAutomaton` trait, `SpanGrammarSource { TurnStatefulAutomaton, StaticEmbeddedManifest }`, `SpanCartridge`, and `LotlNormalizedWireChunk`.
  - `types.rs` — `TypedTurnAction` (`ProbeSchema`, `ReadQuery`, `WriteMutation`, `AskUser`, `SubmitResult`, `AbstainTask`), `PenSpanRecord`, and `RelayStreamEvent`.
  - `machine.rs`, `machine_steps.rs`, `typestate.rs`, `scanners.rs`, `plan_lark_tests.rs` — `RelayMachine` stepping `ModeLabel -> PlanBody -> PayloadBody -> Completed`, `verify_single_pen_schedule` DFA verifier, and balanced SQL/wire quote scanners (`is_verbatim_structured_span`).
- `src/bpe.rs` — Qwen3.5 ChatML/delimiter BPE token constants plus straddled BPE boundary healing (`heal_delimiter_crossing`, `BoundaryHealSplit`, `heal_mode_label_buffer`, `is_valid_mode_label_prefix`).
- `src/provenance.rs` — 4-axis `CheckpointCompatibilityKey` (`model-family`, `checkpoint-sha`, `tokenizer-sha`, `compute-dtype`), `ArtifactProvenanceRecord`, and `git_tree_digest`.
- `src/hylo.rs` — Rose-tree unfold-then-fold combinators (`expand_and_collapse`, `try_expand_and_collapse`, `RoseFrame`, `RoseTree`, `FallibleFrame`) over `recursion`.

---

## Trunk-Grafting Guidance & Invariants

- **Do not add I/O, `sqlx`, `clarabel`, or `tokio` to `portia-core`.** Note also that `src/relay/` already holds 8 `.rs` files; group into a submodule before adding new files there.
- **Persisted `CartridgeBank::wire_key` Format (`src/mount_policy.rs`):** Shipped `artifacts/*.json` index banks by string keys (`"OrientTrunk"`, `"ModePlan:Read"`, `"ModePayload:Write"`). Renaming wire keys silently breaks artifact loading without a compile error.
- **4-Site Phase -> Bank -> Pen Lockstep:** Any change to phase/bank/pen routing must update `active_pen` (`src/relay/machine.rs`), `active_requested_cartridge_bank` (`machine.rs`), `PenSpanRecord` (`src/relay/types.rs`), and the `verify_single_pen_schedule` DFA (`src/relay/typestate.rs`) together, and replay/telemetry spans must build via `plan_sampled_trunk_token` so `verify_single_pen_schedule` passes.
- **Outbound Wire Pass-Through Registration:** `normalize_lotl_wire_chunk` (`src/relay/wire_spec.rs`) gates verbatim pass-through on `is_verbatim_structured_span` (`scanners.rs`) and `is_user_prompt_envelope` (`wire_spec.rs`); register any new structured wire tag there so it is not rewritten.
- **Widening `Mode`:** Touching `Mode` requires coordinated updates across `src/lib.rs`, `src/bpe.rs` (`is_valid_mode_label_prefix`), `src/mount_policy.rs`, `src/relay/types.rs` (`TypedTurnAction`), and `WriteConfirmState::OperatorVetoed` sealing rules.

- The relay mounts the domain’s Result grammar at the payload cursor. The default flat JSON grammar includes the closing `</result>` tag. SQL specializes its row bound while a committed write awaits verification.

## Verification

```bash
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-core"
```
