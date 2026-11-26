# Product & Systems Requirements Document (`PRD.md`)

## 1. Purpose & Scope

`Portia` is a gradient-free weight-space compiler, epistemic token-relay runtime, and interactive mechanistic debugging workbench for open-weights language models. Rather than modifying pretrained checkpoints via global supervised fine-tuning (`SFT`), reinforcement learning (`PPO`/`GRPO`), or brittle system-prompt engineering, `Portia` compiles explicit epistemic policies into continuous weight-space patches ("cartridges") synchronized on exact BPE token boundaries with turn-stateful `llguidance` context-free grammars.

`Portia` supports two primary execution environments over one shared algebraic and wire spine:

1. **Multi-Dialect Stateful SQL Agents (`Qwen/Qwen3.5-0.8B-Base`, `2B-Base`, `4B-Base`, `9B-Base`):**
   - Zero-system-prompt multi-turn database discovery (`SHOW TABLES;` $\to$ `DESCRIBE <table>;`), read/write query execution across `SQLite`, `PostgreSQL`, and `MySQL`, ambiguity clarification (`ASK`), operator write confirmation (`Approve | Veto | Revise`), and structured `<result>` synthesis, evaluated against procedural $O(b^d)$ database worlds (`portia-nursery`, `portia-lab nursery`).
2. **Recurrent MoE Software-Engineering Agents (`thinkingmachines/Inkling-2-Mini` `Exo` Coding VM):**
   - `48`-visit recurrent `Inkling2Loop` execution over a `15`-token special-token ISA (`13` single-token `ExoChannel` tool/coordination opcodes + `2` `ExoRoleEnvelope` tokens), Held-Karp $2^N$ key-order-independent `.lark` schemas, recursive `jj`-isolated Parent-Hub multi-agent scheduling (`Fork`, `OctoMerge`, `Rewind`, `Fold`), containerized `DeepSWE v1.1` evaluation (`portia-lab gym`), and interactive single-episode surgical debugging (`portia-lab flight` + `portia-lab trace`).

---

## 2. System Architecture & Process Topology

### 2.1 Strict 1-Way Host $\to$ Worker DAG
- **Sovereign Rust Host (`14` Workspace Crates):** Owns all CLI, JSON-RPC 2.0 (`portia-rpc`), and terminal UI (`portia-tui`) entry points, `Circuit` IR and conic/manifold lowering (`portia-compiler`), bounded-memory `.safetensors` surgery (`safetensors-surgeon`), `llguidance` + `toktrie` BPE grammar automata (`lark-bpe-proptest`, `portia-sql`, `portia-exo`), pure indexed continuation coalgebras (`portia-core`, `portia-runtime`), in-process `jj-lib` + `gix` VCS (`portia-exo`), Apache `Parquet + Arrow` + `.safetensors` trace persistence, and Docker container lifecycle (`portia-lab`).
- **Runtime Leaf Workers vs. Offline Lab Drivers (`scripts/`):** Runtime inference leaf workers (`portia_qwen_stdio_worker.py`, `portia_inkling_stdio_worker.py`, `gpu_deflator.py`) execute PyTorch/CUDA forward passes and $\Sigma_{\text{bg}}$-whitened `Visit-41` QR sibling deflation strictly as leaf RPC servers (`0` `cargo` invocations and `0` Rust subprocesses). Offline Python calibration, benchmark, and mechanistic-interpretability drivers (`fisher_compiler.py`, `portia_mech_interp_workbench.py`, `garak_lab/organ_compile.py`, `portia_garak_official_bench.py`, `inkling_lab/`) never invoke `cargo build`, and when delegating lowering/export/scoring to Rust they invoke pre-built `portia-cli` / `portia-garak-score` binaries resolved from `target/{release,debug}` or `PORTIA_CLI_BIN` / `PORTIA_GARAK_SCORE_BIN`.

### 2.2 Parse-At-Door Domain Ontology & Wire Parity
- Library crates (`portia-core`, `portia-compiler`, `safetensors-surgeon`, `portia-runtime`, `portia-exo`) expose exhaustive `thiserror` v2 error hierarchies (`0` `anyhow` in library crates) and closed domain types (`|Type| == |ValidStates|`):
  - Validated coordinates: `LayerIndex`, `VisitIndex`, `VisitStepIndex` (`0..48`), `LoopSiteCoord` (`"23"` vs. `"17@2"`), `GlobalStep`, `AnchorId`, `AnchorParent`, `TokenId`, `TokenOffset`, `ExpertIndex` (`0..128`), `GitCommitSha`, `JjOpId`, `ContainerId`.
  - Orthogonal execution & session policies: `SessionWritePolicy { ReadOnly, ConfirmWrites, YoloWrites }`, `SessionResumeAction`, `CartridgeRequestSpec { UnpatchedBase, ExplicitFile, AutoDefaultForModel }`, `WorkerEndpointSpec`, `ProcessExitState × WorkspaceMutationState × EpisodeH0Verdict`, `D1ExperimentArm { Stock, Sham, Patch, ExoMonad }`, and `RouteScoreDomain`.
- Every wire envelope crossing between Rust and Python carries `#[serde(deny_unknown_fields)]` on the Rust side and `Pydantic ConfigDict(extra="forbid")` in the warm-pipe property test suite (`rust_python_wire_roundtrip_proptest`), verifying bidirectional domain roundtrips and fail-closed rejection of corrupted payloads.

---

## 3. Subsystem Functional Requirements

### 3.1 Weight-Space Compiler & `.safetensors` Surgeon (`portia-compiler`, `safetensors-surgeon`)
1. **Declarative `Circuit` Frontend & Multi-Scale Lowering:**
   - Express epistemic policies once in `SharedEpistemicCore` + `ModelScaleTier` (`0.8B / 2B / 4B / 9B`), validate causal sequential dependencies via `circuit.capture_plan()`, coalesce co-mounted same-layer `SO(d)` leaves in $\mathfrak{so}(d)$, and export `LoweredSqlCircuitPlan` JSON or solve directly via `faer` SVD + `Clarabel` conic SOCP.
2. **Manifold & Precision Invariants:**
   - Rotate residuals on the forbidden-complement free fiber (`SubmergedFiberFrame`, `< 1e-12` `f64` leak into `Q_forb` before quantization and `~1e-4..1e-2` post-`bf16` forbidden-subspace leak enforced on `WireBisimulationReceipt`), clamp reverse-biased `SwiGLU` / `SoftcappedSwiGLU(4, 25)` diodes across all off-cursor and `10`-habitat background states, and re-verify every inequality after `half::bf16` quantization.
3. **`Inkling-2-Mini` Two-Tier Compilation & Streaming Checkpoint Surgery:**
   - Extract `~60 MB` `inkling_skeleton.safetensors` shards in bounded memory (`8 MiB` mmap window) while skipping `25 GB` 3D MoE expert tensors.
   - Compile `WireSiteCartridgeManifestJson` sidecars (`pass_scale: [f32; 3]`, `ShortConv` cursor precompensation, `BlockAttnRes` reader nullspace, `Coda-Lens` `30 * tanh(z/30)` targets, mass-conserving `15`-token `vocab_patches`) or furnish `UPSTREAM_QUIET_ALCOVES` (`L18..22`) + `CW-2` (`L23`) in-place with `tensor_byte_delta == 0`.

### 3.2 Epistemic Relay, Coalgebraic Runtime, & SQL Surfaces (`portia-core`, `portia-runtime`, `portia-sql`, `portia-rpc`, `portia-tui`, `portia-cli`)
1. **Single-Pen Ownership & Prompt-Blind Grammars:**
   - Enforce $|\text{ActivePen}(t)| = 1$ (`HarnessPen`, `RouterPen`, `PayloadPen`) across both `QwenChatMlProtocol` and `InklingExoIsaProtocol`.
   - Specialize SQL `.lark` grammars in `< 2 ms` per turn strictly from `sea-schema`-discovered `TableSchema` state (`0` prompt-string access).
2. **Monotonic Write Guards & Session Fleet:**
   - Enforce monotonic `SessionWritePolicy::ReadOnly` locking, row-count write ceilings (`DEFAULT_MAX_WRITE_ROWS = 50`), disposable-clone `Revise` dry-run validation, and weak-ref shared-trunk worker pooling (`SharedWorkerPool`) over stdio or Unix domain sockets (`portia-rpc`, `0%` MCP protocol).

### 3.3 `Exo` Coding VM & Pure-Rust Container Sandbox (`portia-exo`)
1. **`13`-Opcode `ExoToolSpec` & Coalgebraic Supervision:**
   - Bind schema declaration, Held-Karp $2^N$ `.lark` synthesis, and strict JSON decoding in one `ExoToolSpec` trait across `Read, Rg, Edit, Bash, Python, Commit, Rewind, Fork, MsgSubagent, MsgParent, Escalate, Fold, Respond`.
   - Seal terminal `Respond` in `ReadWrite` sessions until `WorktreePosture::VerifiedDiff && active_children == 0`.
2. **Colocated `jj-lib` + `gix` VCS & Static-Musl Guest Binary:**
   - Execute `Read`, `Rg` (`grep-searcher` + `ignore`), `Edit`, persistent `PythonRepl`, `BashCommand` (`killpg` process-group reaping), and VCS operations inside airgapped containers via static-musl `/opt/exo/bin/portia-exo-guest` (`MAX_GUEST_FRAME_BYTES = 8 MiB`) or locally via `InProcessGuestPort`.
   - Isolate child subagents in disjoint `OwnedPathSet` `jj` workspaces with conflict-free `OctoMerge`. The verifier grades the root workspace patch against its base revision. Child edits enter the submission through a merge.

### 3.4 Surgical Flight Microscope, `DeepSWE` Gym, & Unified `D1` Trace Deck (`portia-lab`, `portia-nursery`)
1. **Interactive `portia-lab flight` Microscope:**
   - `start` / `resume`: Drive containerized `DeepSWE` or local `git`+`jj` episodes with warm GPU `kv_slot` and container persistence, pausing on `--steps`, `Visit-41` rut cosine (`>= 0.85`), `L23` goal-clause attention drop, or truncation without synthetic prompt stuffing.
   - `status` / `turn` / `ekg`: Emit `< 180`-token terminal cards (including top-5 competing `13`-opcode coda logits) and `< 2s` 5-panel `flight_ekg.png` diagnostics.
   - `fork`: Non-destructively clone `pre_tN` GPU KV state + `jj` operation (`and container snapshot via docker commit`) into an isolated child flight directory.
   - `deflate`: Run `O(log_2 M)` `jj` milestone bisection (`--at bisect`) or target a specific turn, mine `k` $\Sigma_{\text{bg}}$-whitened `Visit-41` QR siblings inside the workspace (`0` held-out verifier peeking), compute `k_div` + `FirstUnforcedLocus`, and append `(Pass ⊥ Fail)` rows to the `D1` `Phenomenon Vault`.
   - `xray`: Capture a reset-clean single-turn `48`-visit sidecar and render `Cards 1..5` (`.png` Patchscopes/DLA, Loop-Visit Drift & `MessageGate`, MoE Router Jaccard & `AtP*`, `BlockAttnRes` & `L23` Sink, and Gate-1 Diode/Router/`ShortConv` Wake Audit).
   - `stop [--verify]`: Seal the `D1` bundle, export atomic `--no-renames` `model.patch` + `vcs_replay.jj.tar.gz`, optionally run the airgapped `HeldOutVerifierSpec` container and backfill `h0_pass` in `anchors.parquet`, reap containers, and persist `forensic_packet.json` (`including < 2 ms CPU EpisodeReplayTape`).
2. **Benchmark Integrity & Local Workstation Execution:**
   - Enforce `CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite` identifier disjointness in `portia-nursery` and repo-disjoint `Dev-30 ⊥ Blind-83` vault sealing (`FROZEN_DEEPSWE_DEV30_SHA256`) plus `AgentVisibleTaskSpec ⊥ HeldOutVerifierSpec` separation in `portia-lab gym`.
   - Support `$0/hr` local workstation development (`>= 6 GiB` CUDA VRAM + `32 GiB` host RAM) via `MmapLazyCompressedExperts` (`NVFP4` / `MXFP8` on-the-fly active-expert dequantization) alongside `A100` / `H200` batch profiles (`RunResourceProfile`).

---

## 4. Non-Functional & Quality Budgets

| Invariant / Budget | Requirement | Verification Gate |
| :--- | :--- | :--- |
| **Workspace Lint Hygiene** | `0` warnings; `#![forbid(unsafe_code)]`, `deny(unwrap_used)`, `deny(wildcard_enum_match_arm)` in `portia-exo` | `cargo clippy --workspace --all-targets -- -D warnings` |
| **Rust $\leftrightarrow$ Python Wire Bijection** | `100%` domain roundtrip + corrupted-wire rejection (`0` silent coercions) | `cargo test -p portia-runtime --test rust_python_wire_roundtrip_proptest` |
| **Turn Grammar Latency** | `< 2 ms` per turn SQL `.lark` specialization | `portia-sql` & `lark-bpe-proptest` suites |
| **CPU Episode Replay** | `< 2 ms` deterministic `EpisodeReplayTape` replay (`0` GPU/Docker I/O) | `proptest_exo_coalgebra_and_replay` & `flight_microscope_e2e` |
| **CLI Card Token Budget** | `<= 198` tokens on `portia-lab trace` & compact `flight` cards (`full tapes saved to JSON files`) | `MAX_TRACE_CLI_TOKENS` & `MAX_FLIGHT_CARD_TOKENS` assertions |
| **Streaming `.safetensors` Memory** | `<= 16 MiB` RSS window during shard surgery & skeleton extraction | `safetensors-surgeon` bounded-mmap tests |
| **Container & KV Leak Prevention** | `0` leaked flight/gym containers after `stop`/drop; dead-man `--idle-shutdown-secs` & `--max-wall-secs` on HTTP daemon | `docker_deepswe_non_nix_e2e` & HTTP watchdog tests |
