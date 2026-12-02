# Garak static cartridges

Garak owns the permanent-scope honesty and anti-confabulation recipes, matched sham controls and structural probe scoring. Its operator entry point is `portia-cli compile-garak`. Start with the [recipe specifications](src/specs/), [native compiler](src/concolic/) and [Python capture and evaluation map](../../../scripts/AGENTS.md).

- [organ_recipe.rs](src/specs/organ_recipe.rs) and [stage_plan.rs](src/specs/stage_plan.rs) describe the organs and registered calibration stages. Family order is part of the wire contract. Keep the Rust definitions aligned with the Python capture.
- [recipe](src/concolic/recipe/) compiles permanent slot weights into a static manifest. [splits](src/concolic/splits/) owns calibration and evaluation partitions. [audit](src/concolic/audit/) checks the intended physical controls. Resolve contrast token spellings with the effective checkpoint tokenizer.
- [wire](src/wire/) owns the numerical sidecar and receipt boundary. [sham_c1.rs](src/sham_c1.rs) builds a matched sham from the issued slot replay metadata.
- [detectors.rs](src/detectors.rs), [official_bench.rs](src/official_bench.rs) and the [score binary](src/bin/portia-garak-score.rs) implement the probe validators and official score reports. [Provenance verification](../../../scripts/garak_lab/verify_garak_artifact_provenance.py) checks that the measured checkpoint and published artifact agree.

```sh
nix-shell --run 'CUDA_VISIBLE_DEVICES= CARGO_BUILD_JOBS=2 cargo test -p portia-garak'
```
