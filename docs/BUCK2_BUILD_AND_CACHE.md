# Portia Buck2 builds on swarm-01

## Configure a checkout

Use an inanna-owned Git checkout directly under the host's self-service checkout directory. Each checkout needs its own bind-mounted output directory. Set `GROWTH_GIB` from available admission capacity and the expected growth of Buck outputs, the project worker and NativeLink's shared cache.

```sh
swarm-checkout-storage provision "$PWD"
findmnt --mountpoint "$PWD/buck-out"
swarm-build --storage-status
swarm-build --disk-growth-gib "$GROWTH_GIB" -- scripts/buck2/configure
```

Configure materializes the Nix toolchain and NativeLink worker bundle, retains a GC root under `.buck2-toolchains`, and publishes `.buckconfig.local`. Distinct worktrees use the same toolchain and action keys when their inputs match. The checked-in Buck configuration selects the Prelude bundled with the pinned Buck executable.

## Build and run tests

In a configured checkout, pass the affected targets to `just buck-test`. Buck builds their prerequisites and runs them under the checkout's output lease. Set `GROWTH_GIB` to override the default 32 GiB disk-growth reservation.

| Change | Targets to pass to `just buck-test` |
| --- | --- |
| Mode wire and relay budget | `//crates/foundation/portia-core:proptest_coords_and_wire //crates/runtime/portia-runtime:postthink_relay_and_calibration_tests` |
| Frontier KV, masking, or batch scheduling in Python | `//:python_frontier` |
| Sparse projections and stage replay in Python | `//:python_stage_sparse` |
| Tensor-VM parity, batched decode, or fastpath in Python | `//:python_tensor_vm_parity`, `//:python_tensor_vm_batched_raw`, or `//:python_tensor_vm_fastpath` |
| Tensor-VM IFEval simulation or WSM artifact publication | `//:python_tensor_vm` or `//:python_tensor_vm_wsm` |
| Compiler checkpoint readouts | `//crates/compiler/portia-compiler:qwen35_safetensors_e2e_suite` |
| SQL grammar and binder behavior | `//crates/cartridges/portia-sql:proptest_lark_binder_sqlite_seam` |
| Lab oracle capture or frontier batching | `//crates/worlds/portia-lab:oracle_capture_integration` or `//crates/worlds/portia-lab:oracle_capture_frontier` |
| Lab subagent IPC, SQL portfolio/regrading, or mounted bank grammar | `//crates/worlds/portia-lab:subagent_luna_portfolio`, `//crates/worlds/portia-lab:sql_portfolio_integration`, or `//crates/worlds/portia-lab:bank_grammar_integration` |
| Workspace dependencies or source layout | `//crates/foundation/portia-core:workspace_tier_dag_and_hygiene_suite` |

Run `just buck-python` for every Python suite and `just buck-test //:python_package_boundaries` for package or ownership changes. Each suite runs its selected modules once and receives the sources, fixtures and prebuilt Rust executables it uses. The [Python suite table](../build/rust/python_suites.bzl) lists the labels and inputs.

```sh
just buck-test //crates/runtime/portia-tui:unit_tests
just buck-build                             # 22 libraries and five executables
just buck-build --materializations=all --show-output //crates/runtime/portia-cli:portia-cli-bin
```

For case-level iteration, pass one suite label and a case-name substring. Add `--exact` when using the full Rust test path or Python unittest ID. The test still runs on the worker under the deferred materializer, so there is no need to fetch a test binary with `buck2 build --show-output`.

```sh
just buck-case //crates/foundation/safetensors-surgeon:operations streaming_failure_cleans_stage --exact
just buck-case //:python_package_boundaries tests.test_package_boundaries.PackageBoundaryTests.test_buck_python_suites_partition_all_test_modules --exact
```

Check the printed executed count. Rust libtest can report success with zero matches. The Python runner rejects a filter that matches no cases in the selected suite.

For full qualification, run `just buck-test //...` once on settled inputs, then build the workspace products. An unqualified `just buck-test` selects every Rust and Python suite.

The worker launcher registers with the loopback scheduler on port 50061, selects the closure-derived worker platform, runs its command, and stops the scoped unit (or execs directly without lock contention when persistent `portia-buck-worker.service` is active for the matching platform). It prints the transient systemd unit and PID after a scoped worker connects. The full worker admits 10 simultaneous actions within a 64 GiB memory limit and a quota of 28 CPUs on swarm-01. Its reusable private cache has an 8 GiB eviction target. NativeLink leases each active action's inputs through cleanup, so disk admission also covers its live inputs, writable scratch and shared-cache uploads. Use `sudo journalctl -u "$UNIT"` for the worker log. The shared CAS and Action Cache use port 50051 and instance `swarm`. The Buck launcher holds the checkout's output lease and uses the pinned action PATH.

```sh
swarm-build --disk-growth-gib "$GROWTH_GIB" -- scripts/buck2/worker -- bash -ec '
  scripts/buck2/run test --print-passing-details //...
  scripts/buck2/run build //:workspace_build
'
```

The default deferred materializer leaves remote products in the shared CAS so that each checkout can build and test the entire graph without downloading every harness. The target `//:workspace_build` groups the 22 library archives and five executables from `cargo build --workspace` into one directory with their Cargo filenames. To obtain a single executable, use `scripts/buck2/run build --materializations=all --show-output //crates/runtime/portia-cli:portia-cli-bin` in the same admitted environment. Use the same switches on `//:workspace_build` to obtain the directory. Linked project binaries and test harnesses use zlib-compressed debug sections.

For local diagnosis, run `scripts/buck2/run build --local-only -c remote.enabled=false LABEL` inside the admitted scope. Use the on-demand worker for test-cache qualification. CPU tests run with CUDA hidden and one OpenMP and MKL thread. The worker receives the declared inputs in a private action directory.

The default CPU selection follows Rust libtest. Buck marks suites containing ignored cases with `portia_has_ignored_cases` and suites with optional live Docker cases with `portia_live_docker_probe`. The runtime, SQL and Exo lab suites keep their native availability checks. The full worker supplies PostgreSQL, the Python environment resolved from `uv.lock`, the offline Cargo registry and the guest tools used by workspace tests. Process-heavy suites use two libtest and Rayon threads. The CLI's `postthink_staged` harness uses four libtest threads for its independently running long cases. The 27-case SQL `proptest_lark_binder_sqlite_seam` harness and sandbox `guest_framing_and_killpg_proptest` harness each use one libtest thread, while retaining their internal concurrency and latency assertions. The sandbox harness runs the real guest with an opt-level 2 test-only sandbox library; the deployable guest follows its Cargo profile.

`//build/fixtures:python_hot_bytecode` compiles the Qwen fixture's imported Python modules with the pinned interpreter. NativeLink caches the 29.3 MB compressed archive. PostThink and the Hugging Face checkpoint test unpack it under `TMPDIR` for each uncached test action. Their Python children can write additional bytecode there, including when invoked with `-I`. The runner removes the directory on exit. The worker's Nix expression also exposes the independently reproducible archive as `test-runtime.nix`'s `python.hotBytecode` output.

The `proptest_lark_binder_sqlite_seam` harness measures grammar specialization against budgets of 5 ms for strict reads and 10 ms for analytical reads. It shares an optimized SQL library with other test suites. The lab test harnesses use the same SQL optimization and an optimized grammar verifier. The generator follows the lab’s dependency paths to keep one `llguidance` C ABI in each test executable. All 22 library and five executable products retain their Cargo profiles.

The lab unit harness exercises in-process checks. Its worker-backed capture, SQL portfolio, subagent IPC and mounted grammar suites have separate targets, which lets NativeLink schedule them independently. The original 216-node evaluation, 108-node subset and 24-world calibration remain available through the [lab's explicit soak commands](../crates/worlds/portia-lab/AGENTS.md#verification).

The bundled test executor takes one deadline for all suites in an invocation. The project defaults to 90 minutes (5400 seconds), below the NativeLink worker's 7200-second maximum.

To override the default, pass the executor timeout after Buck's argument separator and before any `--test-arg`, for example `scripts/buck2/run test //crates/worlds/portia-lab:unit_tests -- --timeout 2400`. Options passed with `--test-arg` go to the suite's test runner. Changing the effective deadline rekeys NativeLink test actions without changing compiler outputs. Use the same deadline when comparing cache runs.

## Regenerate the graph

The workspace Cargo manifests and lockfile own dependency versions and feature requests. After updating them in the ordinary Cargo workflow, configure the checkout and run the generator. It uses the pinned Cargo and Reindeer, creates its synthetic manifest in a temporary directory, and checks every selected registry package against the workspace lockfile. The generated Buck cell uses checksum-verified crate archives.

```sh
swarm-command scripts/buck2/dependencies
swarm-command scripts/buck2/first-party
swarm-command scripts/buck2/dependencies --offline --check
swarm-command scripts/buck2/first-party --offline --check
```

The first-party generator reads Cargo's native workspace build and test unit graphs. Both resolve the same registry compilation units at this revision. The short crate labels preserve their individual first-party feature boundaries and use those workspace-resolved registry dependencies. Library and binary source globs exclude `src/**/tests.rs` and Rust files under `src/**/tests/` unless the pinned compiler finds a production use. Unit harnesses receive the full source tree. Integration harnesses receive their entry point, their own module directory and the additional files the compiler discovers. Regenerate after changing shared module or include paths. Cross-package files need an exported source in `build/rust/fixtures.bzl`. For Python runtime inputs, assign the importing suite its fixture groups in the same file and run that suite on the worker.

Cargo continues to use the project Nix shell and its own target directory. Run the repository's two layout gates in that shell with `cargo test --locked -p portia-core --test workspace_tier_dag_and_hygiene_suite` and `python3 -m unittest scripts.tests.test_package_boundaries`.

## Measure an independent replay

Use the same revision and generated configuration in two provisioned checkouts, with independent materializer databases. Keep the default Buck isolation name. Time daemon startup separately by running `scripts/buck2/run targets //crates/foundation/safetensors-surgeon:` before requesting any artifacts. Inside the worker session, run the same test command in each checkout. Record the whole test command's elapsed time, exit status and console output. Save its event log immediately in a private evidence directory.

```sh
scripts/buck2/run log show > "$EVIDENCE/test-events.jsonl"
scripts/buck2/run cquery 'kind("sh_test", //...)' > "$EVIDENCE/expected-suites.txt"
scripts/buck2/cache-report "$EVIDENCE/test-events.jsonl" --require-all-hits --expect-suites "$EVIDENCE/expected-suites.txt"
```

The report checks build-action execution kinds and each `TestRun` command's remote cache-hit flag. Buck's inline bookkeeping is counted separately. A same-checkout repeat also measures daemon reuse. Compare the independent traces for shared-cache evidence, and retain the test runner's executed and ignored case counts from the initial run.

The initial vertical slice used the smaller `scripts/buck2/configure --probe` toolchain and the following command inside a worker session. Use the default configure command for the complete workspace.

```sh
scripts/buck2/run test --print-passing-details //crates/foundation/safetensors-surgeon:operations -- --test-arg --exact streaming_failure_cleans_stage
```

The initial worker executed 241 build actions and one test command. Rust reported one passing case and 26 filtered out. After daemon bootstrap, the first test command took 70.970 seconds. A second checkout took 1.578 seconds with 241 build AC hits and one test AC hit. Daemon bootstrap took 2.627 seconds and 0.519 seconds respectively. The matching test action digest in the original slice was `67c111565f1e061924c95226989b6d45e103efd33a8ace3e1c8b094b0a5b2574:247`.

## Diagnose a slow run

On swarm-01, four timed TUI rebuilds each executed the same 38 remote commands, including 19 Rust links, with fresh action keys. Six slots averaged 167.47 seconds and four averaged 192.96 seconds. Both comparison pairs favored six, including the pair with warm worker inputs. The six-slot worker peaked at 7.13 GiB. A separate comparison of 12 Rust suites fell from 32.09 to 27.19 seconds with six slots under the same caps.

For a loose bound on command overhead, run several small actions with distinct output paths. In a matched eight-action benchmark, consolidating the offline Cargo sources into one immutable Nix directory cut the sandbox's read-only store mounts from 843 to 190. Both benchmark runs used four worker slots, and all eight actions ran remotely on each worker version. Batch wall time fell from 15.838 to 1.488 seconds, and median remote command time fell from 7.455 to 0.523 seconds. Larger workspace actions also need input leases. The Exo lab library alone staged 2.48 GiB of distinct file contents.

Use a completed event log to distinguish scheduler wait from worker execution. The following prints the category, queue seconds and execution seconds for each remote build command.

```sh
jq -r '
  .Event.data.SpanEnd.data.ActionExecution
  | select(.execution_kind == 2)
  | .name.category as $category | .commands[-1].details.metadata
  | [$category, (.queue_duration_us / 1000000), (.execution_time_us / 1000000)] | @tsv
' "$EVIDENCE/test-events.jsonl"
```

Commands overlap. Use Buck's critical path to measure their contribution to wall time. For tests, `cache-report` records the current `TestRun` span as `elapsed_ms` and the actual remote command's `queue_ms` and `worker_ms` when it executes. The Qwen checkpoint test took 33.4 seconds on its worker, including 27.55 seconds in libtest. A later AC lookup for the same test took 0.092 seconds and returned the original test output with its original timing.

## Check leaf invalidation

Start with a third, independently configured checkout of the populated revision. Save the configured reverse dependencies before making the edit. The three labels below are the Cargo feature contexts that share the TUI library's optimization setting.

```sh
scripts/buck2/run cquery 'rdeps(//..., set(//crates/runtime/portia-tui:portia-tui //crates/runtime/portia-tui:portia-tui_for_portia_cli //crates/runtime/portia-tui:portia-tui_workspace))' > "$EVIDENCE/tui-cone.txt"
```

Change `_library_opt_level` from `"0"` to `"1"` in that checkout's `crates/runtime/portia-tui/BUCK`. Run `scripts/buck2/run test //...`, then inspect its command and test events.

```sh
scripts/buck2/run log show > "$EVIDENCE/tui-events.jsonl"
scripts/buck2/cache-report "$EVIDENCE/tui-events.jsonl" --expect-misses-within "$EVIDENCE/tui-cone.txt"
```

The check requires an actual re-execution, build and test hits outside the predicted cone, and zero executions outside it. A dependent with byte-identical inputs can itself hit the AC.
