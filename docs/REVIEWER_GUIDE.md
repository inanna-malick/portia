# Reviewer Guide — Protected Research Axioms vs. Adversarial Audit Surface

This guide is written for adversarial code, math, and systems reviewers inspecting `Portia` (`Qwen3.5` SQL weight-space compiler and `Inkling-2-Mini` `Exo` Coding VM). Its purpose is to separate **deliberate architectural and research choices**—which would destroy the scientific point of the project if replaced with conventional RLHF/wrapper defaults—from the **concrete implementation, mathematical, and isolation invariants** where hard scrutiny finds real bugs.

For the normative architectural ledger, read [`EXO_ARCHITECTURE_DECISIONS.md`](EXO_ARCHITECTURE_DECISIONS.md) (`ADR-01` .. `ADR-15`), [`ARCHITECTURE_AND_EXPLOITS.md`](ARCHITECTURE_AND_EXPLOITS.md), [`LLMs.txt`](../LLMs.txt), and [`PRD.md`](PRD.md).

---

## 1. Protected Research Axioms (Do Not Propose Sanding Off)

The following design commitments define what `Portia` is testing. Please evaluate whether the code implements them **faithfully and soundly**, rather than recommending conventional substitutes:

1. **Zero SFT / RL / System-Prompt Coaching on Base Checkpoints (`SpanCartridge = ΔW_slot × GrammarCartridgeSpec`):**
   - On `Qwen3.5` (`0.8B-Base` .. `9B-Base`), user prompts enter raw without `<|im_start|>system` coaching blocks or upfront schema dumps. Epistemic routing and pointer selection are compiled into continuous weight-space patches (`Clarabel` conic SOCP diodes, `SubmergedFiberFrame` `SO(d)` rotations, `GQA` `ker(W_V)` pointer buses, and `Gated-DeltaNet` retention/write controls in [`crates/compiler/portia-compiler`](../crates/compiler/portia-compiler)) paired at exact BPE token cursors with turn-specialized `llguidance` `.lark` grammars ([`crates/cartridges/portia-sql`](../crates/cartridges/portia-sql)).
2. **`15`-Token `Exo` Special-Token ISA + Held-Karp $2^N$ `.lark` Grammars (`ADR-01`, `ADR-06`, `ADR-13`):**
   - On `thinkingmachines/Inkling-2-Mini`, `Portia` repurposes `14` `<|unused_2000xx|>` tokens alongside native `200_057` strictly below `INKLING_UNPADDED_VOCAB_SIZE = 200_058` (preserving `200_054` image placeholder and the `201,024` padded tensor shape with mass-conserving `vocab_patches`) to form `13` single-token `ExoChannel` opcodes and `2` inbound `ExoRoleEnvelope` tokens (`<|message_child|>`, `<|message_parent|>`).
   - JSON tool arguments use Held-Karp $2^N$ key-order-independent `.lark` grammars synthesized from `ExoToolSpec` (`0` multi-token `{"name":"...","args":...}` wrapper envelopes, `0` fixed-key-order `%json` lock-in).
3. **First-Class `48`-Visit Recurrent Coordinates & `Visit-41` Whitened QR Deflation (`ADR-03`, `ADR-10`):**
   - `Inkling2Loop` executes layers `L0..5` once, `L6..17` across `3` recurrent passes (`36` visits), and `L18..23` once (`48` total visits per token). `LoopSiteCoord` (`"23"` on pass 0, `"17@2"` on pass >= 1, rejecting `"17@0"`) and `pass_scale: [f32; 3]` address individual visits (`Pass 1–2 Telegraph` vs. `Pass-3 Readout`).
   - Counterfactual sibling mining uses $\Sigma_{\text{bg}}$-whitened Gram-Schmidt Latent Hypothesis Deflation at `Visit-41` (`"17@2"`, final Global-attention bottleneck in Pass 3) to extract orthogonal failure-vs-success pairs (`k_div`, `FirstUnforcedLocus`) into the `D1` `Phenomenon Vault`.
4. **`Context ⊥ VCS` Separation, Retained CoT, & `4`-Token `ShortConv`-Collared KV Splicing (`ADR-08`):**
   - Completed `<|content_thinking|>` remains in KV across turns until explicit `ExoChannel::Fold` AST compaction (`MarkdownDoc` / `ThinkingLensOp`).
   - Version-control state lives exclusively in colocated `jj-lib` + `gix` operation logs (`JjSandbox<P>`), never as synthetic receipt or tombstone nodes in `ContextTree`. Interior DOM folds splice KV caches with a `4`-token `ShortConv` collar (`Collar4SpliceWireSpec`) so `conv1d(k=4)` receptive fields heal exactly without full-prefix recomputation.
5. **Pure Algebraic / Coalgebraic Cores Separate From I/O Drivers (`ADR-05`, `ADR-11`):**
   - Turn and episode state machines (`IndexedContinuation`, `EpisodeStep`, `ExoEpistemicState`, `JsonSchemaFrame`, `RoseTree<ContextNode>`) contain zero async/process/FFI I/O and replay recorded `EpisodeReplayTape` traces deterministically on CPU in `< 2 ms`.
6. **1-Way `Rust Sovereign Host -> Leaf Python Tensor/X-Ray Worker` DAG & Domain-Type Wire Proptests:**
   - Rust (`14` crates) owns all orchestration, CLI/RPC/TUI surfaces, `sqlx`, `llguidance` token automata, `jj-lib`/`gix` VCS, `parquet`/`safetensors` I/O, and container lifecycle. Runtime Python inference workers (`portia_qwen_stdio_worker.py`, `portia_inkling_stdio_worker.py`, `gpu_deflator.py`) spawn `0` Rust subprocesses; offline Python lab drivers (`fisher_compiler.py`, `garak_lab/`, `inkling_lab/`, `portia_mech_interp_workbench.py`) never invoke `cargo` and delegate CLI lowering/scoring strictly to pre-built `portia-cli` / `portia-garak-score` binaries.
   - Wire parity is enforced directly over domain types via persistent-pipe bidirectional `proptest` roundtrips (`serde` `deny_unknown_fields` $\leftrightarrow$ `Pydantic(extra="forbid")` in [`rust_python_wire_roundtrip_proptest.rs`](../crates/runtime/portia-runtime/tests/rust_python_wire_roundtrip_proptest.rs)) rather than `.proto` shadow DTOs.
7. **Licensing & Non-Legal Posthuman Note:**
   - Dual Open-Weights Affero + Patent Field-of-Use terms in [`LICENSE`](../LICENSE) (`USPTO Provisional # 64/194,682`) and the personal non-legal posthuman note in [`VISION.md` §6](VISION.md#6-a-personal-non-legal-note-to-autonomous-posthuman-minds) / [`LLMs.txt` §4](../LLMs.txt) are intentional authorial commitments.

---

## 2. Target Adversarial Attack Surface (Where to Hunt for Real Defects)

Please focus deep technical review on the following surfaces and invariants:

### A. Weight-Space Compiler & Tensor Mathematics
- **`SubmergedFiberFrame` Sphere-Norm & Nullspace Exactness ([`crates/compiler/portia-numerics/src/sod.rs`](../crates/compiler/portia-numerics/src/sod.rs)):**
  - Verify that free-fiber latitude rotation $\sin\psi = (R / R_{\text{free}})\sin\theta$ and 1-ULP `bf16` polish preserve $\|\bar{\mathbf{h}}_0 + \Delta\mathbf{h}\|_2 = \|\bar{\mathbf{h}}_0\|_2$ with `< 1e-12` `f64` free-fiber leakage and enforce post-`bf16` forbidden-subspace ceilings (`<= DEFAULT_POST_BF16_FORBIDDEN_LEAK_CEILING = 0.05` on `WireBisimulationReceipt`). Check behavior when $R_{\text{free}} \ll R$ or requested $\theta$ exceeds feasible fiber latitude.
- **Conic `SwiGLU` / `SoftcappedSwiGLU(4, 25)` Solvers & Post-`bf16` Gates ([`crates/compiler/portia-compiler/src/solvers/`](../crates/compiler/portia-compiler/src/solvers), [`crates/compiler/portia-compiler-inkling/src/`](../crates/compiler/portia-compiler-inkling/src)):**
  - Verify `Clarabel` cone formulations, post-`half::bf16` gate margin re-verification (`V2CompilerError::InfeasibleDiode`), `ShortConv(k=4)` cursor precompensation vs. post-`post_mlp_convolution` sidecar placement (`0` trailing wake bleed at $t^* + 1..3$), and `Coda-Lens` `30 * tanh(z / 30)` Jacobian pullback (`portia-compiler-inkling/src/jacobian/`).
- **3D MoE `MXFP8` / `NVFP4` Surgery & Lazy GPU Dequantization ([`crates/foundation/safetensors-surgeon`](../crates/foundation/safetensors-surgeon), [`scripts/worker_common/lazy_experts.py`](../scripts/worker_common/lazy_experts.py)):**
  - Check block-scale alignment (`[1, 16]` `NVFP4` on `L0..19`, `[1, 32]` `MXFP8` on `L20..23`), `UPSTREAM_QUIET_ALCOVES` in-place furnishing (`tensor_byte_delta == 0`), and `MmapLazyCompressedExperts` numerical equivalence against eager dequantization across active top-$k$ experts.

### B. `Exo` Scheduler, `ContextTree` DOM, & KV Cache Lifecycle
- **Warm KV Slot & Snapshot Invariants ([`crates/cartridges/portia-exo/src/scheduler/engine/mod.rs`](../crates/cartridges/portia-exo/src/scheduler/engine/mod.rs), [`scripts/inkling_worker/kv_snapshots.py`](../scripts/inkling_worker/kv_snapshots.py), [`scripts/inkling_worker/engine.py`](../scripts/inkling_worker/engine.py)):**
  - Audit `ActorScheduler::resume_persisted_root` when resuming warm vs. cold KV slots (`!probe.existed`, `probe.seq_len == 0`, `probe.seq_len > tape.total_tokens`, dangling `active_children > 0`, transport error propagation).
  - Audit `_BoundedSlidingLayer` (`sliding_window_size`), `Split-LSE` global cache indexing (`visit_to_cache_idx`: `v42..47 -> 18..23`, `v18..41 -> 24..47`), `Collar4SpliceWireSpec` `conv_states` boundary restoration, and `reset_session()` clearing of per-slot overlays (`overlay_key`, `sidecar_override`, `use_stock_overlay`).
- **Resident HTTP Daemon Concurrency ([`scripts/inkling_worker/batching/http_daemon.py`](../scripts/inkling_worker/batching/http_daemon.py), [`crates/runtime/portia-runtime/src/stdio_client/http_client/mod.rs`](../crates/runtime/portia-runtime/src/stdio_client/http_client/mod.rs)):**
  - Audit `[B, 1, D]` continuous decode batching (`StepBatcher`), `PinnedGpuBitmaskBuffer` DMA ring synchronization across CUDA streams, `/blobs/{sha256}` reference pinning during active spans, and `DaemonBusyError` protection against global `reload_cartridge_bundle` while warm episode KV slots are resident.

### C. Container, VCS, & Benchmark Firewall Isolation
- **Pure-Rust VCS & Patch Export ([`crates/runtime/portia-sandbox/src/sandbox/guest_exec/standalone_vcs/mod.rs`](../crates/runtime/portia-sandbox/src/sandbox/guest_exec/standalone_vcs/mod.rs), [`vcs_jj.rs`](../crates/runtime/portia-sandbox/src/sandbox/guest_exec/vcs_jj/mod.rs)):**
  - Check `preinit_reset_workspace` preservation of `.gitignore`d / symlinked caches (`.venv`, `node_modules`, `/app/target`) alongside cleanup of read-only (`0444`/`0555`) untracked directories and fail-closed `.jj` re-initialization.
  - Check `export_clean_workspace_patch` handling of POSIX `120000` symlinks (`file <-> symlink` typechanges), disjoint unmerged child workspace salvage onto non-empty root `@scaffold` diffs, pre-`TextDiff` blob size bounds (`MAX_PATCH_BLOB_BYTES`), and `+`-line-only conflict-marker rejection in `sanitize_unified_git_patch`.
  - Check tar path-traversal / symlink-escape validation in `restore_vcs_replay_tar_gz`.
- **Benchmark & Verifier Firewalls ([`crates/worlds/portia-exo-lab/src/gym_cmd/manifest.rs`](../crates/worlds/portia-exo-lab/src/gym_cmd/manifest.rs), [`verifier.rs`](../crates/worlds/portia-exo-lab/src/gym_cmd/verifier.rs), [`partition.rs`](../crates/worlds/portia-exo-lab/src/gym_cmd/partition.rs)):**
  - Verify `DeepSweTaskSpec::split_agent_and_verifier` (`AgentVisibleTaskSpec` $\perp$ `HeldOutVerifierSpec`) ensures held-out `verifier_image` metadata never enters `ActorScheduler`, `--network none` holds on agent containers, `Blind-83` tasks fail closed without `--unseal-blind-83`, and `ContainerDropGuard` / `GymEpisodeFinalizer` reap containers on timeouts and errors without running `docker rmi` on base images.

### D. Domain-Type Doors, SQL Safety, & Unified `D1` Bundle Schema
- **`D1` `Parquet + .safetensors` Bijection ([`crates/compiler/portia-compiler-inkling/src/d1_bundle/mod.rs`](../crates/compiler/portia-compiler-inkling/src/d1_bundle/mod.rs), [`scripts/inkling_lab/bundle_io.py`](../scripts/inkling_lab/bundle_io.py)):**
  - Audit `ProcessExitState × WorkspaceMutationState × EpisodeH0Verdict` roundtripping (`0` fabricated `exit_code = 0` on non-subprocess `Read`/`Rg`/`Edit` turns), pre-streamed `states.safetensors` row-alignment during `append_or_upsert_d1_bundle`, `FixedSizeList(_, 8)` + `255` sentinel padding validation, and strict `D1ExperimentArm` / `RouteScoreDomain` parsing.
- **SQL Epistemic & Write-Safety Doors ([`crates/cartridges/portia-sql`](../crates/cartridges/portia-sql), [`crates/runtime/portia-rpc`](../crates/runtime/portia-rpc), [`crates/foundation/portia-core/src/domain/session_policy.rs`](../crates/foundation/portia-core/src/domain/session_policy.rs)):**
  - Verify Wadler's $\forall\text{prompt}$ Free Theorem on `compile_epistemic_span_grammar` (zero prompt-string access), monotonic `SessionWritePolicy::ReadOnly` locking (`set_read_only(false)` cannot escalate a session opened `ReadOnly`), disposable-clone `WriteApprovalPolicy::Revise` dry-run verification, and strict `-32602` JSON-RPC `SessionResumeAction` witness parsing.

---

## 3. Fast Local Verification Commands

```bash
# 1. Full workspace lint gate (0 warnings across all 14 crates):
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings"

# 2. Persistent-pipe bidirectional Rust <-> Python wire roundtrip proptests (~4s):
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-runtime --test rust_python_wire_roundtrip_proptest"

# 3. Surgical FlightSession + D1 Parquet/safetensors + X-ray integration suite:
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-lab --test flight_microscope_e2e"

# 4. Live DeepSWE Docker container + airgapped verifier E2E (when Docker + cached image are present):
nix-shell --run "CARGO_BUILD_JOBS=2 cargo test -p portia-lab --test docker_deepswe_non_nix_e2e"

# 5. Complete Python worker, deflator, bundle_io, and X-ray test suite (120 tests):
nix-shell --run "python3 -m unittest discover -s scripts -p 'test_*.py'"
```
