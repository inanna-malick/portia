# Intended Usage & Lab Workflow (`INTENDED_USAGE_AND_LAB_WORKFLOW.md`)

This guide documents the concrete command-line workflows for building `Portia`, piloting interactive SQL and `Exo` coding sessions, running local workstation `cuda:0` + Docker surgical flights (`$0/hr` without cloud pod overhead), querying unified `D1` `Parquet + .safetensors` traces, and compiling weight-space cartridges.

Every command and flag below matches the live binaries in `./target/release/{portia-cli, portia-lab}`.

---

## 1. Environment Setup & Release Build

On NixOS or standard Linux with `nix` + `uv` + Docker:

```bash
# Install locked Python worker dependencies (.venv) and build host release binaries:
uv sync --locked
nix-shell --run "CARGO_BUILD_JOBS=2 cargo build --release -p portia-cli -p portia-lab -p safetensors-surgeon"

# One-time containerized Exo setup: build static-musl portia-exo-guest (staged into target/exo-static-bins/
# alongside static jj/rg/fd on next nix-shell entry) and import a local DeepSWE v1.1 task manifest offline:
nix-shell --run "\$EXO_MUSL_CARGO build --release --target x86_64-unknown-linux-musl -p portia-exo --bin portia-exo-guest"
nix-shell --run "true"  # stages target/exo-static-bins/{portia-exo-guest,jj,rg,fd}
# When a local DeepSWE v1.1 checkout is available:
# nix-shell --run "./target/release/portia-lab gym --import-from-deepswe <DEEPSWE_DIR> --manifest-json data/deepswe_dev30_manifest.json"

# Verify workspace lint and fast CPU oracle self-check:
nix-shell --run "CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets -- -D warnings"
nix-shell --run "./target/release/portia-lab nursery --app sql --self-check --episodes 1"
```

> [!TIP]
> Always wrap `portia-cli`, `portia-lab`, and Python worker commands inside `nix-shell --run "..."` on NixOS so PyTorch/CUDA and `sqlx` find `libstdc++.so.6` and system shared libraries cleanly.

---

## 2. Interactive `portia-lab flight` Surgical Microscope (`Inkling-2-Mini` / `Exo`)

Instead of treating multi-turn coding episodes as opaque batch jobs that only emit pass/fail at the end, `portia-lab flight` drives a single containerized `DeepSWE` task (or local `git`+`jj` repository) like an interactive debugger with an activation oscilloscope attached.

### 2.1 Start a Resident Local or Remote GPU Worker

On a local developer workstation (`>= 6 GiB` CUDA VRAM + `32 GiB` host RAM; `MmapLazyCompressedExperts` streams `NVFP4`/`MXFP8` routed experts on demand while keeping dense weights in `BF16` VRAM) or an `A100`/`H200` node:

```bash
# Optional: extract compact ~60 MB skeleton shard (routers, norms, ShortConv, BlockAttnRes, ISA rows):
nix-shell --run "./target/release/portia-cli inkling verify-isa"
nix-shell --run "./target/release/portia-cli inkling extract-skeleton \
  --checkpoint-dir <CHECKPOINT_DIR> \
  --out-safetensors /tmp/inkling_skeleton.safetensors"

# Boot resident FastAPI + PyTorch + llguidance HTTP worker with dead-man idle/wall watchdogs:
nix-shell --run "python3 scripts/portia_inkling_stdio_worker.py \
  --model <CHECKPOINT_DIR_OR_HF_ID> \
  --device cuda:0 \
  --http-port 18880 \
  --blob-dir /tmp/portia_blobs \
  --idle-shutdown-secs 600 \
  --max-wall-secs 3600"

# Check worker health, VRAM dtype, and active KV slot count:
curl -sS http://127.0.0.1:18880/health
```

### 2.2 Launch, Inspect, & Step a Surgical Flight

```bash
# 1. Start a containerized DeepSWE flight, running 2 turns and pausing warm:
nix-shell --run "./target/release/portia-lab flight start \
  --run-dir /tmp/f1 \
  --manifest-json data/deepswe_dev30_manifest.json \
  --task-id bandit-incremental-cache-control \
  --worker-url http://127.0.0.1:18880 \
  --skeleton /tmp/inkling_skeleton.safetensors \
  --profile workstation \
  --arm stock \
  --break-on rut,clause-drop,truncated \
  --steps 2"

# (Alternative: run container-free against any local colocated git+jj workspace)
# nix-shell --run "./target/release/portia-lab flight start \
#   --run-dir /tmp/f_local --workspace /path/to/repo \
#   --prompt 'Fix off-by-one in parse_header' --test-cmd 'cargo test' \
#   --worker-url http://127.0.0.1:18880 --steps 2"

# 2. Print < 180-token Flight Status card and single-turn zoom cards (with top-5 13-opcode coda logits):
nix-shell --run "./target/release/portia-lab flight status --run-dir /tmp/f1"
nix-shell --run "./target/release/portia-lab flight turn --run-dir /tmp/f1 t0"
nix-shell --run "./target/release/portia-lab flight turn --run-dir /tmp/f1 t1"

# 3. Render 5-panel Episode-Horizon Activation EKG (/tmp/f1/flight_ekg.png):
nix-shell --run "./target/release/portia-lab flight ekg \
  --run-dir /tmp/f1 \
  --skeleton /tmp/inkling_skeleton.safetensors"

# 4. Resume warm from existing GPU KV cache + container state (with optional operator directive):
nix-shell --run "./target/release/portia-lab flight resume \
  --run-dir /tmp/f1 \
  --steps 2 \
  --directive 'Inspect setup.cfg entry points before editing.' \
  --worker-url http://127.0.0.1:18880"
```

### 2.3 Counterfactual Branching, `Visit-41` QR Deflation, & Single-Turn `48`-Visit X-Rays

```bash
# 5. Non-destructively fork pre_t1 GPU KV slot + jj op + container snapshot into a child flight:
nix-shell --run "./target/release/portia-lab flight fork \
  --run-dir /tmp/f1 \
  --at t1 \
  --name alt-branch \
  --worker-url http://127.0.0.1:18880"

# 6. Mine k=4 whitened Visit-41 QR-deflated siblings at t1 (or `--at bisect` O(log_2 M) jj bisect)
#    using a workspace-local test command (zero held-out verifier peeking) and append Pass/Fail
#    k_div rows to the Phenomenon Vault (/tmp/f1/bundle/anchors.parquet):
nix-shell --run "./target/release/portia-lab flight deflate \
  --run-dir /tmp/f1 \
  --at t1 \
  --k 4 \
  --test-cmd 'pytest -q tests/unit' \
  --phenomenon-tag mech:rut_escape \
  --worker-url http://127.0.0.1:18880"

# 7. Capture reset-clean single-turn 48-visit sidecar and render Cards 1..5 (.png) in /tmp/f1/xrays/t1/:
nix-shell --run "./target/release/portia-lab flight xray \
  --run-dir /tmp/f1 \
  --at t1 \
  --skeleton /tmp/inkling_skeleton.safetensors \
  --worker-url http://127.0.0.1:18880"

# 8. Stop child + parent flights, export atomic model.patch + vcs_replay.jj.tar.gz,
#    optionally run airgapped held-out verifier (`--verify`) + backfill h0_pass, and reap containers:
nix-shell --run "./target/release/portia-lab flight stop \
  --run-dir /tmp/f1/branches/alt-branch \
  --worker-url http://127.0.0.1:18880"
nix-shell --run "./target/release/portia-lab flight stop \
  --run-dir /tmp/f1 \
  --verify \
  --out-json /tmp/f1/forensic_packet.json \
  --worker-url http://127.0.0.1:18880"
```

---

## 3. Compact `<= 198`-Token DuckDB Trace Explorer (`portia-lab trace`)

Every `portia-lab flight` and `portia-lab gym --capture-bundle-dir` run writes a canonical 4-file `D1` bundle (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`, `states.safetensors`) plus `turns_stream.jsonl` and `trace.sqlite`:

```bash
# Pass either `--run-dir /tmp/f1` or `--bundle-dir /tmp/f1/bundle`:
nix-shell --run "./target/release/portia-lab trace status --run-dir /tmp/f1"
nix-shell --run "./target/release/portia-lab trace tree --run-dir /tmp/f1 --task bandit-incremental-cache-control"
nix-shell --run "./target/release/portia-lab trace flares --run-dir /tmp/f1"
nix-shell --run "./target/release/portia-lab trace phenomena --run-dir /tmp/f1"

# Ad-hoc read-only DuckDB SQL over mounted Parquet/JSONL/SQLite views:
nix-shell --run "./target/release/portia-lab trace sql --run-dir /tmp/f1 \
  'SELECT anchor_id, anchor_kind, channel, exit_code, mutated, h0_pass, phenomenon_tag FROM anchors ORDER BY anchor_id'"

# Offline O(log_2 M) jj op-log bisection over exported vcs_replay.jj.tar.gz:
nix-shell --run "./target/release/portia-lab trace bisect \
  --run-dir /tmp/f1 \
  --cmd 'pytest -q tests/unit'"

# Standalone interactive SVG/HTML timeline:
nix-shell --run "./target/release/portia-lab trace html --run-dir /tmp/f1 --out /tmp/f1/timeline.html"
```

---

## 4. `Inkling-2-Mini` Cartridge Compilation & `DeepSWE` Multi-Arm Evaluation

```bash
# Compile a two-tier WireSiteCartridgeManifestJson from a Phenomenon Vault / D1 bundle:
nix-shell --run "./target/release/portia-cli inkling compile-manifest \
  --bundle-dir /tmp/vault_bundle \
  --skeleton-safetensors /tmp/inkling_skeleton.safetensors \
  --out-json /tmp/exo_cartridge.json"

# Inspect manifest provenance, banks, and numeric site coordinates ("17@2", "23"):
nix-shell --run "./target/release/portia-cli fingerprint --cartridge /tmp/exo_cartridge.json"

# Run multi-arm A/B evaluation (`stock` vs `sham` vs `patch` / `exomonad`) on Canary-5 or Dev-30
# (Blind-83 holdout vault remains sealed unless `--unseal-blind-83` is explicitly passed):
nix-shell --run "./target/release/portia-lab gym \
  --manifest-json data/deepswe_dev30_manifest.json \
  --suite canary5 \
  --patch-eval-spec specs/canary5_ab.json \
  --worker-url http://127.0.0.1:18880 \
  --out-json /tmp/canary5_ab_summary.json"
```

---

## 5. Multi-Dialect Stateful SQL Sessions & Procedural Nursery (`Qwen3.5` Base Models)

### 5.1 Interactive Daemon / CLI / TUI SQL Sessions

> [!IMPORTANT]
> `examples/*.sqlite` databases are strictly for interactive human CLI/TUI testing and `proptest` identifier-disjointness checks. Never use `examples/*.sqlite` for calibration harvesting or benchmark evaluation; always use `portia-lab nursery --app sql` (`CalibrationTrain` vs. `HeldOutEval`).

```bash
# Inspect shipped Qwen3.5 cartridge provenance and slot layout without loading weights:
nix-shell --run "./target/release/portia-cli fingerprint \
  --cartridge artifacts/portia_v3_unified_cartridge_08b_base.json"

# Open a stateful isolated-copy SQLite session over the JSON-RPC 2.0 daemon:
nix-shell --run "./target/release/portia-cli session open \
  --db examples/bgp_incidents.sqlite \
  --model 08b-base \
  --isolate-copy"

# Send a natural-language request (zero system prompt; model discovers schema via SHOW TABLES / DESCRIBE):
nix-shell --run "./target/release/portia-cli session prompt s-1 \
  'Inspect bgp_incidents and set drop_rate_bps to 500 for incident 102.'"

# Approve, deny, or revise a suspended `[MODE: WRITE]` confirmation breakpoint:
nix-shell --run "./target/release/portia-cli session resume s-1 --approve"

# Run a read-only ground-truth SQL verification query directly against the session DB:
nix-shell --run "./target/release/portia-cli session query s-1 \
  'SELECT incident_id, drop_rate_bps FROM bgp_incidents WHERE incident_id = 102;'"

# Inspect live KV/epistemic state and close the daemon cleanly:
nix-shell --run "./target/release/portia-cli session inspect s-1 --norms"
nix-shell --run "./target/release/portia-cli session shutdown-daemon"

# Compare compiled weight cartridge vs. unpatched Base W_0 under identical llguidance SQL grammars:
nix-shell --run "./target/release/portia-cli tui \
  --db examples/bgp_incidents.sqlite --model 2b-base --read-only --cartridge none"
```

### 5.2 Procedural `ScenarioBranchTree` Evaluation & Calibration Capture

```bash
# Harvest on-policy activations strictly from CalibrationTrain procedural worlds (<= 26 episodes):
nix-shell --run "./target/release/portia-lab nursery \
  --app sql \
  --model 08b-base \
  --episodes 24 \
  --oracle-capture-out /tmp/qwen08b_capture.json"

# Evaluate on unseen HeldOutEval worlds (`early`, `main`, `xhard`) with forensic failure packets:
nix-shell --run "./target/release/portia-lab nursery \
  --app sql \
  --act early \
  --model 08b-base \
  --cartridge artifacts/portia_v3_unified_cartridge_08b_base.json \
  --failures-jsonl /tmp/early_failures.jsonl \
  --out-json /tmp/early_eval.json"
```

### Compile a captured circuit

Set `CAPTURE` to the harvest JSON, keep its signed tensor sidecars at their recorded paths, and set `CHECKPOINT` to the installed local checkpoint for that capture. Use a fresh output path for each manifest. For a staged program, the online compiler invokes the numerical fitter and runs the physical forward passes in dependency order.

```sh
nix-shell --run './target/release/portia-cli compile --input-json "$CAPTURE" --installed-checkpoint "$CHECKPOINT" --compilation-mode wind-tunnel-rapid --fit-device cuda --out-json "$RAPID_MANIFEST"'
nix-shell --run './target/release/portia-cli compile --input-json "$RELEASE_CAPTURE" --installed-checkpoint "$CHECKPOINT" --compilation-mode release-sealed --fit-device cuda --out-json "$RELEASE_MANIFEST"'
```

Use Rapid for a small capture with measured positive and contrast rows. Its manifest identifies fitted and omitted obligations. Sealed compilation checks each required obligation, its independent fit and guard worlds, and the recipe's pack coverage. A phased overlay is bound to the installed substrate and its bank routing. At a staged cursor, the fitter records both the phase requested by the wire and the bank that executed its tokens.

The following CPU fixtures build their own weights. They exercise the publication interface independently of model quality.

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 CARGO_BUILD_JOBS=2 cargo test -p portia-cli --test fit_publication --test semantic_publication --test transport_publication --test relational_publication'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 CARGO_BUILD_JOBS=2 cargo test -p portia-cli --test postthink_staged'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 CARGO_BUILD_JOBS=2 cargo test -p portia-compiler --lib physical_recurrent_shutter_disarms_off_phase_and_preserves_warm_state'
nix-shell --run 'CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONPATH=scripts python3 -m unittest discover -s scripts/tests/circuit_gpu_fitter -p test_rail_frame.py'
```

The staged CLI fixture harvests two procedural SQLite roots and fits a two-leaf circuit over the recorded SQL decisions. Set `PORTIA_POSTTHINK_SMOKE_OUT` to a fresh directory to retain its checkpoint, staged evidence, export and runtime mount receipts. The recurrent fixture checks the physical clipboard through a phase switch and measures disarmed output at the surrounding cursors.

### Timing the SQL grammar

Measure the grammars mounted on the signed operational and external transfer banks, including the Chinook and Sakila scopes. Record the bank hashes and the provenance of the deduplicated grammar files. Use both local checkpoint tokenizers (Base and Post). Each grammar must compile successfully, with every cold wall-time sample at or below 350 ms and every warm sample below 5 ms.

```sh
nix-shell --run 'python3 crates/worlds/portia-lab/tests/fixtures/public_worker/grammar_timing.py "$GRAMMARS" "$BASE_CHECKPOINT" "$POST_CHECKPOINT" --out "$TIMING_RECEIPT"'
```

The receipt records every sample, p50, p95, and maximum wall and thread CPU times for native construction, full cold acquisition, and warm cloning. Set aside one physical CPU core, including its SMT sibling, when collecting release timings. Samples from reconstructed schemas and from recorded worker requests belong in separate receipts.
