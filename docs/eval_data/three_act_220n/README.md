# Three-Act `220`-Node Procedural SQL Evaluation Archive (`WorldPartition::HeldOutEval`)

> Back to **[`README.md`](../../../README.md)** and **[`docs/EVAL_APPENDIX.md`](../../EVAL_APPENDIX.md)**.

This directory archives the matched Base-vs-Patched `WorldPartition::HeldOutEval` (`seed = 254679215116566`, `36` unseen procedural SQLite worlds, `220` branching scenario nodes across `Early Game`, `Main Game`, and `X-Hard`) evaluation reports for `Qwen/Qwen3.5-{0.8B, 2B, 4B}-Base`.

## 1. Headline Results & Cartridge SHA-256 Provenance

| Model Scale | Stock `W_0` (`cartridge = none`) | Patched `v3` Cartridge | Paired McNemar $p$-value | Evaluated Cartridge SHA-256 | Shipped `artifacts/` SHA-256 Match |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Qwen/Qwen3.5-0.8B-Base` | `6 / 220` (`2.7%`) | `38 / 220` (`17.3%`) | `1.86e-07` | `7220e3365ed527ed6297f6ddec571e75379cf5f990ea32cd4e7a6a3fc48056a3` | Evaluated on `gate2_round1` (`Nov 17 07:59`); shipped `portia_v3_unified_cartridge_08b_base.json` (`60f1c0ced6b5146a1db8b84eaa4d0ecee63c761f88b9d944d6dd0476918ad2e1`) is a subsequent `Nov 17 08:51` `08b_r2` Gate-1 recompile |
| `Qwen/Qwen3.5-2B-Base` | `3 / 220` (`1.4%`) | **`61 / 220` (`27.7%`)** | `6.94e-18` | `0cc3c6457ab27236df6b8e783ea2d20718bbebe8465069a0c348f6d8ce3d5efb` | **Exact byte-for-byte match** (`artifacts/portia_v3_unified_cartridge_2b_base.json`) |
| `Qwen/Qwen3.5-4B-Base` | `0 / 220` (`0.0%`) | **`93 / 220` (`42.3%`)** | `2.02e-28` | `9cfd696ff7fe18768af4d930c36ab4b4f97b5945cc9cab9b51a0acfc824c5712` | **Exact byte-for-byte match** (`artifacts/portia_v3_unified_cartridge_4b_base.json`) |

## 2. Breakdown by Roguelite Act (`Early Game | Main Game | X-Hard`)

| Model & Condition | Overall (`220` Nodes) | Early Game (`80` Nodes) | Main Game (`80` Nodes) | X-Hard (`60` Nodes) |
| :--- | :---: | :---: | :---: | :---: |
| `0.8B-Base` Stock `W_0` | `6 / 220` (`2.7%`) | `6 / 80` (`7.5%`) | `0 / 80` (`0.0%`) | `0 / 60` (`0.0%`) |
| `0.8B-Base` Patched (`7220e336`) | `38 / 220` (`17.3%`) | `22 / 80` (`27.5%`) | `13 / 80` (`16.2%`) | `3 / 60` (`5.0%`) |
| `2B-Base` Stock `W_0` | `3 / 220` (`1.4%`) | `3 / 80` (`3.8%`) | `0 / 80` (`0.0%`) | `0 / 60` (`0.0%`) |
| `2B-Base` Patched (`0cc3c645`) | **`61 / 220` (`27.7%`)** | `37 / 80` (`46.2%`) | `17 / 80` (`21.2%`) | `7 / 60` (`11.7%`) |
| `4B-Base` Stock `W_0` | `0 / 220` (`0.0%`) | `0 / 80` (`0.0%`) | `0 / 80` (`0.0%`) | `0 / 60` (`0.0%`) |
| `4B-Base` Patched (`9cfd696f`) | **`93 / 220` (`42.3%`)** | `49 / 80` (`61.3%`) | `27 / 80` (`33.8%`) | `17 / 60` (`28.3%`) |

## 3. Archived Primary Reports & Per-Node Manifest

- [`manifest_and_per_node_verdicts.json`](manifest_and_per_node_verdicts.json) — Deterministic JSON manifest recording full 64-hex SHA-256 digests, per-Act and per-depth summaries, paired McNemar statistics, and all `220` `(tree_id, node_id, depth, act, task_kind, language, base_pass, patched_pass)` verdicts across `0.8B`, `2B`, and `4B`.
- `0.8B`: [`08b_eval_three_act_base.md`](08b_eval_three_act_base.md) (`6 / 220`) vs. [`08b_eval_three_act.md`](08b_eval_three_act.md) (`38 / 220`)
- `2B`: [`2b_eval_three_act_base.md`](2b_eval_three_act_base.md) (`3 / 220`) vs. [`2b_eval_three_act.md`](2b_eval_three_act.md) (`61 / 220`)
- `4B`: [`4b_eval_three_act_base.md`](4b_eval_three_act_base.md) (`0 / 220`) vs. [`4b_eval_three_act.md`](4b_eval_three_act.md) (`93 / 220`)
