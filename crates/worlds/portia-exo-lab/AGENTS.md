# portia-exo-lab — DeepSWE, flight sessions and trace inspection

This library implements the `gym`, `flight` and `trace` commands exposed by `portia-lab`. Keep top-level CLI parsing and nursery dispatch in `portia-lab`. Read `docs/EXO_ARCHITECTURE_DECISIONS.md` before changing VM or episode behavior.

- `lab_cli/flight_cli/{command,dispatch}.rs` define and dispatch flight subcommands; worker connection, container launch and slice resumption remain in `flight_cli.rs`.
- `src/gym_cmd/`: manifests, frozen vault partitions, finalization, forensics and separate verifier containers. Do not expose held-out verifier assets to the agent.
- `gym_cmd/execution/`: static tool validation/staging, actor episodes, task/container lifecycle and parallel sweeps.
- A standalone gym sweep persists its effective model, cartridge, task manifest and generation settings in `<out_json>.run_binding.json`. A/B arms use `arm_run_binding.json` in each arm directory. Existing nonempty ledgers or summaries require their matching binding before reuse. Failed attempts remain eligible for retry.
- `gym_cmd/trace_deck/`: SQLite episode store, first-unforced loci, sibling receipts/mining, D1 bundles and phenomenon vault publication.
- `src/flight_cmd/session/`: persisted state, session boot/resume and scheduler stepping. Flight checkpoints preserve observed Git and Jujutsu IDs as strings, missing coordinates as null, and malformed historical IDs as `{"invalid_raw": "..."}`. Rewinds require a usable operation ID. `actions/` implements status cards, fork, deflation, X-ray and shutdown. Keep RAII cleanup intact; never remove Docker images.
- `src/lab_cli/`: flight commands, fault-isolated gym ledgers/resume, trace queries, attempt selection and Jujutsu replay/bisect.
- `src/worker_pool.rs` shares the lab runtime and worker pool with the nursery. Inkling flights enter `src/flight_cmd/session/stepping.rs`, where `ActorScheduler` advances a single turn or a batch of runnable siblings. The scheduler sends native `generate_span` or `generate_span_batch_settled` through `portia_runtime::WorkerTransport`, carrying each actor's Inkling turn specification and sampling parameters. SQL Base/Post routing and its rapid decode preset belong to the Qwen runtime.
- `tests/`: gym verification, partition/trace properties, flight microscope and non-Nix Docker end-to-end tests. Router parsing checks exercise the real `portia-lab` facade.

In `nix-shell`, run `CARGO_BUILD_JOBS=2 cargo test -p portia-exo-lab`. The Docker trajectory requires its DeepSWE image; compilation alone is not a live result.

Use `portia_core::NormalizedWireChunk` when replaying normalized wire prefixes.

Flight fork and sibling mining bypass token-only snapshot restore for intervention-bearing prefixes. They use the scheduler’s intervention-aware cold rebuild, as does flight X-ray. A failed fork rebuild drops the child slot.
