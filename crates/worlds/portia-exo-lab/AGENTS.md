# portia-exo-lab — DeepSWE, flight sessions and trace inspection

This library implements the `gym`, `flight` and `trace` commands exposed by `portia-lab`. Keep top-level CLI parsing and nursery dispatch in `portia-lab`. Read `docs/EXO_ARCHITECTURE_DECISIONS.md` before changing VM or episode behavior.

- `lab_cli/flight_cli/{command,dispatch}.rs` define and dispatch flight subcommands (`start`, `resume`, `inject-turn`, `status`, `turn`, `ekg`, `fork`, `deflate`, `xray`, `stop`); worker connection, container launch and slice resumption remain in `flight_cli.rs`. `flight inject-turn` parses mutually exclusive `--seed-think`, `--seed-think-file` and `--assistant-turn-json` inputs into `ExoGuidedTurnMode`, validates `VerifiedExoTurnActuation` before worker or sandbox attachment, and steps one turn through `ActorScheduler`.
- `src/gym_cmd/`: manifests, frozen vault partitions, finalization, forensics and separate verifier containers. Do not expose held-out verifier assets to the agent.
- Containerized gym and flight runs mount four executable static binaries at `/opt/exo/bin`. Stage `portia-exo-guest` from `portia-sandbox` for `x86_64-unknown-linux-musl` alongside dereferenced `jj`, `rg` and `fd`. The resolver verifies the staged `exo-static-bins` directory or the bundle supplied in `PORTIA_EXO_BINS_DIR`. [Guest package](../../runtime/portia-sandbox/Cargo.toml) · [Staging and verification](src/gym_cmd/execution/static_tools.rs) · [Task lifecycle](src/gym_cmd/execution/)
- A standalone gym sweep persists its effective model, cartridge, task manifest and generation settings in `<out_json>.run_binding.json`. A/B arms use `arm_run_binding.json` in each arm directory. Existing nonempty ledgers or summaries require their matching binding before reuse. Failed attempts remain eligible for retry.
- Live gym and flight start bind `--wire-profile`, effort, sampling and `--thinking-budget-policy` before tokenization. A patch-eval arm may override the wire profile. Flight resume checks these coordinates against the saved actor tree and verifies the mounted cartridge digest.
- Gym and flight traces record `turn_origin` (`Stock | DeflatedSibling | SeededThink | GuidedReplay`), `termination` and `thinking_budget_forced` across `FlightTurnCheckpoint`, `turns_stream.jsonl`, `exo_turns` and D1 `capture_provenance`. A pre-opcode budget abort occupies an attempt row with a null channel. Forensic packets preserve these attempts alongside completed turns and their termination counts. Historical SQLite decks migrate when opened.
- `gym_cmd/trace_deck/`: SQLite episode store, first-unforced loci, sibling receipts and the Visit-41 mining request shared by gym and flight, D1 bundles and phenomenon vault publication.
- `src/flight_cmd/session/`: persisted state, session boot/resume and scheduler stepping. Flight checkpoints preserve observed Git and Jujutsu IDs as strings, missing coordinates as null, and malformed historical IDs as `{"invalid_raw": "..."}`. Rewinds require a usable operation ID. `actions/` implements status cards, fork, deflation, X-ray and shutdown. Keep RAII cleanup intact; never remove Docker images.
- `src/lab_cli/`: flight commands, fault-isolated gym ledgers/resume, typed DuckDB trace queries, attempt selection and Jujutsu replay/bisect. Only the Python bridge encodes the positional query arguments.
- `src/worker_pool.rs` shares the lab runtime and worker pool with the nursery. Flight and single-tree gym runs step `ActorScheduler` through `WorkerTransport`. A single turn uses `generate_span`. Compatible turn-zero speculative siblings use `generate_deflated_siblings`, which records the intervention for each lane. Other eligible sibling batches use `generate_span_batch_settled`. SQL Base/Post routing and the rapid decode preset belong to the Qwen runtime. [Flight stepping](src/flight_cmd/session/stepping.rs) · [Scheduler dispatch](../../cartridges/portia-exo/src/scheduler/engine/turns/run.rs)
- `tests/`: gym verification, partition/trace properties, flight microscope and non-Nix Docker end-to-end tests. Router parsing checks exercise the real `portia-lab` facade.

The crate suite skips the Docker trajectory if the daemon or required DeepSWE image is unavailable. To require the container, patch export and separate verifier to run, use the second command. Its scripted worker exercises the harness on CPU. The test emits `LIVE_NON_NIX_DEEPSWE_E2E_PASS` after completing the trajectory. [Docker fixture](tests/docker_deepswe_non_nix_e2e.rs)

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES= cargo test -p portia-exo-lab'
nix-shell --run 'CUDA_VISIBLE_DEVICES= PORTIA_REQUIRE_LIVE_DOCKER_E2E=1 cargo test -p portia-exo-lab --test docker_deepswe_non_nix_e2e -- --nocapture'
```

Use `portia_core::NormalizedWireChunk` when replaying normalized wire prefixes.

Flight X-ray verifies the acquisition digest and accepts a byte-identical relocated manifest through `--cartridge FILE`. With `--counterfactual-cartridge FILE|none`, it replays the recorded prefix in a fresh worker slot and writes comparison plates under the selected turn's `counterfactual-<digest>` directory. The flight EKG and Gate-1 use the recorded D1 acquisition. [Flight X-ray](src/flight_cmd/actions/xray.rs)

Flight fork and sibling mining bypass token-only snapshot restore for intervention-bearing prefixes. They use the scheduler’s intervention-aware cold rebuild, as does flight X-ray. A failed fork rebuild drops the child slot.
