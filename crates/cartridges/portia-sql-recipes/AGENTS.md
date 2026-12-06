# portia-sql-recipes

This crate owns the schema-independent SQL steering recipe: the declarative `portia-compiler` `Circuit` for the checkpoint and wire framing selected by the operator, its lowered `LoweredSqlCircuitPlan` wire form, and the capture binding that turns measured evidence into placed receivers. It is the only SQL cartridge that depends on `portia-compiler`; the sibling [portia-sql](../portia-sql/AGENTS.md) crate stays solver-free and owns masks, binding, execution and session state.

## Where to investigate

| Observed symptom | Start here | Regression |
| --- | --- | --- |
| A fitted receiver is absent, armed on the wrong bank or lacks a guard measurement | `src/elaborate/` authors the circuit and duties. `src/adapter.rs` and `src/export.rs` bind allocations and capture evidence. The lab supplies the signed worlds and the compiler verifies the fitted release. | `bounded_placement_follows_scoped_twin_readers_and_bank_specific_motors` and the public staged payload fixture below |
| A phase or payload closer speaks on the wrong turn, or a plan starter drifts | `src/lib.rs` composes the shared epistemic core with `ModelScaleTier`. `src/readouts.rs` derives the shared router, ribbon and sentence-period plans. `src/starter_tokens.rs` resolves token identities. | `tests/recipe_checkpoint_token_starter_suite.rs` with a cached checkpoint |
| A published plan disagrees with its capture or fails validation on load | `src/export.rs` parses the capture, rebuilds the `Circuit` and re-verifies stage order. `src/adapter.rs` rechecks a recorded plan against the capture. | `portia-cli` `tests/postthink_staged.rs` and `fit_fixtures/` |

## Recipe composition

`SqlRecipe` combines the shared epistemic circuit with `ModelScaleTier` and `ScaleTierOverlay` under `PostThinkDirect`, mounting ThinkingStance, OrientTrunk, ModePlan and ModePayload in that order with zero `ModePlan` lexical starter mouth-scripting across model scales. `src/starter_tokens.rs` resolves structural newline boundaries, the `RETURN rows`/`RETURN empty` divergence offset, DML statement openers and the `ModePayload:Abstain` contrast against the effective checkpoint tokenizer. The router uses `Hold` for typed `Mode::Abstain`; receipt verbs such as `WRITE` are not router labels.

`src/elaborate/stance.rs` authors the sensor, bank-specific motors and cold-entry thinking brake. Its native clipboard slot tracks dynamic foreign-key restrictions: verified nonempty child reads latch it, verified empty child reads discharge it, and task boundaries clear it. Access comes from the opening socket rather than recurrent clipboard state. `src/elaborate/fk_query.rs` synthesizes zero-leak foreign-key `RoPE`-passthrough query deltas (`k_fk - w_comp - w_prose - w_think`), projects query selectors through `NoPe16Codebook` nullspaces (`ker(W_V U W_U_top)`), and pairs `Provenance` reads with `Boundary` self-inhibition and `Verification` suppression. `src/elaborate/measure.rs` maps scoped physical leaves to their native calibration duties, and `src/elaborate/fit.rs` declares the required kernel inputs, including `NopeRelationalBridge` (`sql_schema_nope`) and paired sources for transported controls.

## Capture binding and publication

`src/export.rs` binds physical evidence to the receivers in `LoweredSqlCircuitPlan`. Thinking close and R8a use adiabatic residual rotations on stock checkpoints, and registered pre-MLP rails in `stance.motor_rails` promote motor occurrences to `MarginAssist` at their measured layers while fitting each Orient decision on the recorded OrientTrunk and ThinkingStance bank history. `portia-cli compile --emit-circuit-plan` exposes the authored plan.

Bounded Read/Write payload correction receivers, terminal Ask/Result/Abstain closers and `DampHeadwind` repeat brakes, and terminal `ModePlan` closers are authored directly in `src/elaborate/mod.rs`. A Read or Write correction uses the first warranted interior divergence where both BPEs were legal on that exact prefix. Fit worlds drive the numerical solve while disjoint Guard worlds supply the preferred-versus-sampled logit margin and off-cursor controls under the deployed bank.

SQL plans with a last reader at layer six or later place the stance brake after the second Full-GQA block and restrict readers to at most four layers between the brake and their last legal site; an early router target without two upstream Full-GQA blocks fails validation. Direct SQL plans omit any `ModePayload:Probe` closer leaf so `ModePayload:Probe` executes with Base passthrough while SQL probes also run through Read.

On gated Qwen geometries where all query gates and value rows would consume the native NoPE carrier budget, `sql_schema_nope` uses a single declared copy head. The symbolic provenance bus retains its declared head set. The native fit and publication protect all value and forbidden rows and every gate when their measured rank leaves enough carrier directions. Only otherwise does protection fall back to the declared copy heads, with off-head leakage reported separately. Publication bounds the incremental bridge write relative to the recorded raw GQA residual on Fit and Guard.

`payload::two_live_stock_read_forks_fit_and_reload_the_warranted_payload_receiver` in the portia-cli `postthink_staged` integration suite exercises a bounded Read receiver. Two procedural stock calibration worlds supply one Fit and one Guard cursor. The fixture calls the public capture and compile paths and reloads the installed bank to compare its native margin with the receipt. For the source-report, checkpoint and tokenizer requirements, see [portia-lab](../../worlds/portia-lab/AGENTS.md).

The SQL fit reader selects one censored/completed thought pair per world for the native runaway headwind. Independent worlds supply background controls in both folds. Rapid can still fit the thought reader and close actuators when the capture has too few worlds for the native brake. The six-layer `placement::six_layer_post_capture_places_retained_stages` test reopens both bank selections on a fresh worker.

## Verification

Run these selectors in `nix-shell` from the workspace root. Use the project lockfile and an offline CPU environment.

~~~bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cargo test --locked --offline -p portia-sql-recipes --lib
cargo test --locked --offline -p portia-sql-recipes --test recipe_checkpoint_token_starter_suite -- --ignored
~~~

The second selector needs the cached Base tokenizer for `Qwen/Qwen3.5-0.8B-Base`. On a `swarm-01` checkout, qualify with `just buck-test //crates/cartridges/portia-sql-recipes:unit_tests` and `just buck-build //:workspace_build`; see [build and cache notes](../../../docs/BUCK2_BUILD_AND_CACHE.md).
