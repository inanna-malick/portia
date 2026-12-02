# portia-compiler

This crate lowers a measured Rust `Circuit` into physical weight edits and verifies the executable. For an operator fit, start at the CLI dispatch, follow the issued request into `gpu_fit`, and inspect the Rust compilation receipt. For a change to the algebra or a native solver, start at the circuit leaf and its allocated group. [CLI dispatch](../../runtime/portia-cli/src/cli_commands/compile_cmds/fit.rs) · [Public Rust API](src/lib.rs)

## Follow a fit from capture to publication

1. **Read the domain capture.** SQL binds its recipe and measured obligations through the SQL adapter. WSM harvest writes a `CategoryV2CompileInputSpec` containing `lowered_circuit_plan_v2`, per-world evidence and raw/logical activation-sidecar digests. Its `domain_spec` distinguishes category and quantitative twins. TopicFence authors its plan from the capture. Keep the capture with its relative sidecars and any registered stance fragments. For plan inspection use `--emit-circuit-plan` for SQL or TopicFence, and `jq '.lowered_circuit_plan_v2' "$capture"` for a WSM harvest. [SQL adapter](../../cartridges/portia-sql/src/recipes/export.rs) · [WSM capture](../../worlds/portia-wsm/AGENTS.md) · [TopicFence](src/cartridge_compile/category_v2/topic_fence.rs)
2. **Resolve placement and evidence.** Rust names leaves in their IR document, chooses physical sites, allocates slots and binds the observed rows to a world, pack, fold, role and cursor. Profile-guided placement retains the complete site assignment when comparing mounted precursors. Narrow the measured candidate bands if their join exceeds the search limit. Inspect signed capture measurements before changing a solver knob. [Scoped identities](src/ir/handles/document.rs) · [Site selection](src/ir/capture_plan/placement.rs) · [Register allocation](src/ir/regalloc/mod.rs) · [Fit preparation](src/cartridge_compile/gpu_fit/prepare.rs)
3. **Measure and fit at the allocated site.** In-process staged compilation and online CLI fitting both call `StageTraversal::execute`. It shares `CausalFitSchedule` with the Inkling visit driver to validate receiver ownership and predecessor order before the first fit. Drivers capture a receiver under its mounted predecessors, fit a group at its original slot address, and replay the deployed group with the same BPE and bank histories. A bare resident substrate and a projected overlay have distinct mount witnesses. Direct native or numerical fits without online histories, frozen archive reproduction and a grammar-only release have their own dispatch paths. [Traversal](src/lowering/staged/traversal.rs) · [In-process driver](src/lowering/staged.rs) · [CLI driver and archive reproduction](../../runtime/portia-cli/src/cli_commands/compile_cmds/fit/staged.rs) · [Stage mount and bank policy](src/lowering/staged/online/mount.rs)
4. **Verify and publish.** The Python fitter returns tensors keyed by the request, a coefficient digest and measured values. Native realization supplies its groups in memory. Rust reconstructs the complete executable, verifies co-mounted BF16 effects, receipt coverage and staged evidence where required, binds routed banks to the installed checkpoint, and publishes the manifest. The explicit sealed grammar program instead verifies the native tokenizer, mode overrides and Base routes and emits a zero-width manifest. [Python fitter](../../../scripts/mech_interp/circuit_gpu_fitter/worker.py) · [Coefficient publisher](src/cartridge_compile/gpu_fit/publish.rs) · [Grammar release](src/cartridge_compile/gpu_fit/grammar.rs)

The payload fork contract in `cartridge_compile/gpu_fit/types/payload.rs` verifies that measured correction pairs name the positive pre-token tapes, historical report, grammar mask and physical world. Readout hydration gives each Fit world equal mass and uses its ordered checkpoint token contrasts. Guard tape pairs are replayed on the isolated and deployed projections by `lowering/staged/online/margin/`. Each deployed guard must favor its witnessed preferred token and preserve the predecessor margin. Publication binds these pair-specific logits to the fitted receiver and exact pivot history.

## Run or reproduce a fit

Use an existing capture and its matching local installed checkpoint. From the repository root, with the binaries on `PATH` and a fresh output path, this diagnostic fit selects CPU for the fitter and hides CUDA from subprocesses.

```sh
CUDA_VISIBLE_DEVICES= portia-cli compile --input-json "$capture" --installed-checkpoint "$checkpoint" \
  --compilation-mode wind-tunnel-rapid --fit-device cpu --out-json "$candidate"
portia-cli fingerprint --model "$checkpoint" --cartridge "$candidate"
```

`WindTunnelRapid` reports which obligations had support and why others were omitted. With registered online histories, repeated `--enable` or `--disable` selects a bank or scoped leaf. Hard clipboard, rail and bus producers enter with their consumers. A sequencing edge preserves stage order. `--fit-knobs` is Rapid-only. The default `ReleaseSealed` weight fit requires all required stages, at least twelve distinct fit and twelve disjoint guard worlds overall, and both folds in each required pack. A multi-group release also needs independent deployed receiver histories. Repeated samples from a world keep its identity. [Selection](src/cartridge_compile/gpu_fit/prepare/selection.rs) · [Coverage verifier](../portia-arch/src/wire/fitting.rs)

SQL opener contrasts use competitors observed on Fit rows. A guard-only competitor leaves its selected Rapid receiver out of the executable with the receipt reason `no_fit_competitor`. If the operator excludes that receiver, its reason is `operator_disabled`. A selection with no supported receivers fails before starting the fitter. Sealed compilation requires Fit support for each authored contrast. The CPU regression `guard_only_write_competitors_respect_rapid_selection_and_sealed_custody` checks narrow and default selection, sealed admission and row provenance.

For a numerical fit that can use a single request on a shared filesystem, use the same capture, checkpoint and mode in both Rust calls. Supply the checkpoint explicitly to Python for LaminarTransport and the NoPE relational bridge. Keep the response beside its content-addressed coefficient file. Set `work` to a fresh directory for the request, response and manifest. [Request flags and dispatch](../../runtime/portia-cli/src/cli_commands/compile_cmds/fit.rs) · [Worker interface](../../../scripts/mech_interp/circuit_gpu_fitter/__main__.py)

```sh
CUDA_VISIBLE_DEVICES= portia-cli compile --input-json "$capture" --installed-checkpoint "$checkpoint" \
  --compilation-mode wind-tunnel-rapid --emit-fit-request --out-json "$work/request.json"
CUDA_VISIBLE_DEVICES= PYTHONPATH=scripts python3 -m mech_interp.circuit_gpu_fitter \
  --request "$work/request.json" --response "$work/response.json" --checkpoint "$checkpoint" --device cpu
CUDA_VISIBLE_DEVICES= portia-cli compile --input-json "$capture" --installed-checkpoint "$checkpoint" \
  --compilation-mode wind-tunnel-rapid --fit-request "$work/request.json" \
  --fit-response "$work/response.json" --out-json "$work/verified.json"
```

For online staged fits, `--stage-observation-cache DIR` reuses measurements with the same backend, mount, hooks, interventions and histories. A completed run writes a detached `stage-evidence/<sha256>.stage-evidence.json` index. It includes the measured placement profile, the worker transactions for each acquired candidate and the published numerical request, response and coefficients for a guided fit. Frozen replay verifies the original transaction against the relocated capture and operand digests. Move the entire evidence directory, capture tree and matching installed checkpoint. Reopen the index with `--stage-archive FILE` and the original compile mode for frozen reproduction. Changing fit knobs or selecting other Rapid groups reuses matching observations and acquires missing ones. [Archive identity and replay](src/lowering/staged/archive.rs) · [Placement transactions](src/lowering/staged/online/observations/placement.rs)

The online placement search keeps each authored site constraint and original slot ordinal. Rapid admission determines which guided leaves need measurements and which fitted predecessors are present at their cursors. Candidate allocations can prepare a partial precursor fit. The final fit binds its measured allocation to the same authored plan digest. [Online placement](src/lowering/staged/online/placement.rs)

## Locate a change

| Work | Owner and invariant |
| --- | --- |
| Add an organ or change its scope | Carry the leaf and slot footprint through allocation, lowering, audit, receipt acceptance and bisimulation. `IrDocument` isolates symbol identity across imports. `compile_scoped_circuit` applies the caller’s cartridge-scope leak ceiling, including Garak’s permanent recipes. [Organ](src/ir/organ.rs) · [Lowering entry points](src/lowering/mod.rs) · [Audit](src/lowering/audit/organ.rs) · [Bisimulation](src/lowering/bisimulation/) · [Receipt](../portia-arch/src/wire/receipt.rs) |
| Fit a diode, brake or margin | `solvers/conic` and `solvers/swiglu` own coupled fits and sibling suppression. Headwind and margin use held-out, co-mounted BF16 actuator measurements. `phase_mmu` packs bank slots. Checkpoint geometry and reference layer evaluation live here. Shared subspace math and capture rows live in portia-numerics. [Solvers](src/solvers/) · [Physical actuation](src/solvers/mlp/actuation.rs) · [Phase packing](src/phase_mmu/) · [Geometry](src/numerics/) · [Numerics map](../portia-numerics/AGENTS.md) |
| Fit WSM or cross-domain stance | Authenticate scoped siblings, fit-only directions, native physical captures and measured control arms in CategoryV2. Post thinking duties bind independent Math and SQL fragments at the same opening and layer. Replayed Fit failure and pass arms supply the native gate's positive and negative rows. Held-out arms enter the deployed gate audits under their observed verdicts. [Scoped rows](src/cartridge_compile/category_v2/scoped.rs) · [Native realization](src/cartridge_compile/category_v2/physical/) · [Registered stance](src/cartridge_compile/category_v2/stance_capture/precommitment.rs) |
| Install or switch a native register | `PinIntent` widens Qwen recurrent heads. `PhaseCarrier` identifies an installed slot by scoped ID and allocates a banked L0 emitter. Compatible consumers may share the reference producer. Each needs its own signed active, disarmed and sibling-isolation replay. Preserve the source checkpoint, installed substrate identity, bank policy and actual coefficients. [Allocator](src/ir/regalloc/phase_carrier.rs) · [Native export](src/export_safetensors/pin_intent.rs) · [Shutter replay](src/export_safetensors/receipt/shutter_probe.rs) · [Substrate contracts](../portia-arch/AGENTS.md) |
| Export or change model-specific lowering | `export_cartridge_to_safetensors_dir_with_receipt` returns the installed checkpoint receipt, including its physical patch. Certified Qwen export checks the selected set of nonempty measured banks and reads back installed BF16 triplets. Inkling D1 recipes, routers, vocabulary and Jacobians live in the Inkling compiler, re-exported as `portia_compiler::inkling`. Native tensor tables and register heads live in portia-tensor-vm. Keep shared manifest and model identity APIs in portia-arch. [Certified Qwen export](src/export_safetensors/qwen/certified.rs) · [Inkling compiler](../portia-compiler-inkling/AGENTS.md) · [Exo decisions](../../../docs/EXO_ARCHITECTURE_DECISIONS.md) · [Tensor VM](../portia-tensor-vm/AGENTS.md) · [Shard writer](../../foundation/safetensors-surgeon/AGENTS.md) |

## Focused CPU checks

Run the line that exercises the change. The placement property compares assignments with an independent oracle. The staged fixture publishes a sealed bank containing three conditional brakes and a Fisher receiver. The shutter fixture exercises a physically installed register. The Inkling suite checks the checkpoint export boundary. [Placement test](src/ir/capture_plan/placement/tests.rs) · [Staged publication](src/lowering/staged/tests/) · [Installed register](src/export_safetensors/pin_intent/shutter_test.rs) · [Inkling export](tests/inkling_export_suite.rs)

```sh
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-compiler --lib exact_assignment_matches_independent_constrained_oracle'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-compiler --lib three_conditional_brakes_keep -- --nocapture'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-compiler --lib physical_recurrent_shutter_disarms_off_phase'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-compiler --test inkling_export_suite'
```

To retain a synthetic checkpoint and capture for an operator reproduction, set `PORTIA_KEEP_STAGE_FIXTURES_IN` to an existing directory before running the staged publication test with `--nocapture`. It prints the retained fixture directory. The normal CLI sealed-fit test separately exercises request preparation, publication and rejection of a crossed world ID. [Fixture source](src/lowering/staged/tests/source.rs) · [CLI round trip](../../runtime/portia-cli/tests/fit_publication.rs)

```sh
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-cli --test fit_publication true_cpu_fitter_round_trip'
```
