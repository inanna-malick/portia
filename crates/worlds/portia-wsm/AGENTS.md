# portia-wsm

`portia-wsm` and `portia-lab wsm` share `WsmSubcommand` and `execute_wsm_subcommand`. This crate collects worker measurements, runs evaluation streams and handles sealed scorer custody. World definitions and graders live in worlds-extra. The compiler fits and publishes the captured circuit. [Command definitions](src/wsm_cli/mod.rs) · [Generator and oracle](../portia-worlds-extra/AGENTS.md) · [Compiler](../../compiler/portia-compiler/AGENTS.md)

## Generate and inspect quantitative twins

From the repository root, this checkpoint-free example writes four CalibrationFit pairs to a fresh temporary directory. Each pair changes one of the four quantitative interventions. The JSON includes the world bank, both rendered prompts and their reference responses. The default source is `category`, so select `quantitative` explicitly. Operand magnitude profiles are `standard`, `gsm-hard` and `mixed` (default). [Fit-bank export](src/wsm_cli/cue_and_fit_bank.rs)

```sh
run_dir=$(mktemp -d)
export run_dir
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo run -p portia-wsm -- export-fit-bank \
  --world-source quantitative --pairs 4 --seed 7 --out-json "$run_dir/twins.json"'
jq -r '.rendered_twins[].stratum_key' "$run_dir/twins.json"
```

## Harvest a compiler input

For operator acquisition, set `checkpoint` to the local snapshot, `layer` to a valid inspection layer and `run_dir` to a fresh output directory. Quantitative harvest uses two consecutive motor layers by default. Choose a layer with room for both. The worker attests its checkpoint, dtype and tokenizer. `harvest` emits a measured JSON spec and a digest-bound activation sidecar. Keep both together with relative artifacts. [Harvester](src/wsm_cli/harvest_runner.rs) · [Host selection and signed row ownership](src/wsm_cli/harvest_runner/supervision.rs)

```sh
portia-wsm harvest --world-source quantitative --model "$checkpoint" --inspect-layer "$layer" \
  --roots 8 --guard-roots 0 --out-spec-json "$run_dir/capture.json" \
  --out-sidecar-safetensors "$run_dir/activations.safetensors"
jq '.lowered_circuit_plan_v2.domain_spec, .harvest_metadata.supervision' "$run_dir/capture.json"
```

For the default eight CalibrationFit roots, four lanes per root and zero InternalDev guard roots, use explicit `--compilation-mode wind-tunnel-rapid` to fit duties with measured support. The CLI’s default `release-sealed` weight fit requires all registered duties and at least twelve distinct fit and twelve disjoint guard worlds overall, with both folds in each required pack. Request both `--roots` and `--guard-roots` for a release harvest. Inspect which roots actually supplied passing/failing evidence for each pack. Multiple lanes count as one root. For a small CPU fixture use the following fit. [Row collection](src/wsm_cli/harvest_runner/root_rows.rs) · [Release coverage](../../compiler/portia-arch/src/wire/fitting.rs)

```sh
CUDA_VISIBLE_DEVICES= portia-cli compile --input-json "$run_dir/capture.json" \
  --installed-checkpoint "$checkpoint" --compilation-mode wind-tunnel-rapid \
  --fit-device cpu --out-json "$run_dir/candidate.json"
```

To trace a missing quantitative duty, follow the observed one-edit PASS/FAIL pair into its two prefix, grade and activation records, then into `harvest_metadata.supervision`. A boundary requires a clean, certificate-scored completion on each endpoint. `--stance-probe FILE` measures a configured quantitative habit. `--precommitment-files FILE` requires a **Post** quantitative harvest and registers the cross-domain fragments. The activation sidecar binds the registered fragment digests and their observed histories, including the two successful arms of each matched determinate control. Reharvest older archives from their signed fragments to include those control histories. A Post harvest with a qualified registration can publish its thinking evidence when no motor correction qualified. In that case `harvest_metadata.supervision` is empty and only supported registered duties can fit in Rapid. Sealed compilation still requires the full declared inventory. The default harvest model is Base. Downstream actuators must be remeasured when the actual mounted predecessor changes. [Boundary acquisition](src/wsm_cli/harvest_runner/boundary.rs) · [Post stance and same-family control](src/wsm_cli/harvest_runner/stance.rs)

## Other commands

| Command | Implementation and output |
| --- | --- |
| `stream` | The executor generates alternating endpoints, grades worker output and persists epochs, anchors and resume state. A quantitative stream defaults to Dev. `--world-source quantitative --partition fresh` evaluates the four reserved domains with the quantitative renderer. Add `--cartridge FILE` to attest one fixed artifact or omit it for stock. Fresh stamps its inventory, renderer and loaded weight digest and permits one epoch per run directory. `--watch-cartridge` selects a reloadable Dev stream. `--independent-renderer` belongs to category worlds. [Worker driver](src/wsm_cli/epoch_executor.rs) · [Epoch records and validation](src/category/stream_epochs/) |
| `cue-falsifier` and `bf16-gate` | The cue experiment compares paired continuation onsets. The BF16 gate accepts explicit or tokenizer-sampled prefixes and reports silence and restored inputs per mounted bank. Its options select precision qualification and physical checkpoint arms. Token eligibility comes from the effective tokenizer and stop profile. [Cue aggregation](src/wsm_cmd/cue_falsifier.rs) · [BF16 gate](src/wsm_cmd/bf16_gate/) · [Prompt](src/wsm_cli/prompt.rs) · [Bank selection](src/wsm_cmd/register_mux.rs) |
| `custody-eval` | Preflight checks checkpoint, repository and vault identities. The runner owns arm claims, attestations and scoring. Use a temporary vault and synthetic rows for development. [Preflight](src/wsm_cmd/custody_preflight/) · [Custody runner](src/wsm_cmd/custody_runner/) |
| `compile-tensor-vm` | Dispatches the token-table compiler and writes the VM bundle. [CLI adapter](src/wsm_cli/tensor_vm_and_custody.rs) · [Tensor VM owner](../../compiler/portia-tensor-vm/AGENTS.md) |

## Focused CPU checks

The quantitative boundary fixture drives a mock worker through measured PASS/FAIL acquisition and checks the fit rows. For stream and custody changes, select the corresponding integration target. [Boundary fixture](src/wsm_cli/harvest_runner/boundary.rs) · [Stream suite](tests/wsm_stream_resume_and_coverage_suite/) · [Custody suite](tests/wsm_custody_and_reducer_suite/)

The WSM integration suites share a small harvest checkpoint, paired prompt lookup and dense Qwen3 tokenizer. Each suite declares its own model family, norm, added tokens and ordinary vocabulary overrides. [Shared fixtures](tests/fixtures/)

```sh
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-wsm --lib quantitative_greedy_checkpoint_cover'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-wsm --test wsm_stream_resume_and_coverage_suite'
nix-shell --run 'CARGO_BUILD_JOBS=2 CUDA_VISIBLE_DEVICES= cargo test -p portia-wsm --test wsm_custody_and_reducer_suite'
```

The `quantitative_fresh_publishes_one_verified_stock_or_pinned_epoch` library test exercises both frozen arms, incorrect mount rejection, redaction and single-epoch custody.
