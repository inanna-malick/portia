# SQL campaign replay at the Wave 1 handoff

The comparison starts at `a8f09e99df38da47138a4edaff62d04c1658a427`. It measures the text a model sees before a decision and the label the compiler assigns to a saved activation.

## Catalog observations

The revised `SHOW TABLES` renderer reserves 22 bytes for a row count when choosing tables and preview columns. It emits only the actual count token. The two extra reserved bytes can drop a column from a preview even when SQLite returns an exact, unchanged count. For example, the initial catalog for `aquifer_weir_gates_snapshots` loses the visible column `max_batch_rows` and its overflow marker changes from `+4 more` to `+5 more`.

Each procedural bank's setup SQL was executed in fresh SQLite databases. Both Rust renderers were applied to the discovered schemas and the framed tool responses were encoded with the cached Qwen3.5 tokenizers. Across 96 distinct initial schemas, 26 changed their encoded observation. Every change shortened a column preview. Every table retained its page membership. The measured banks all fit on one page. The fast-eight evaluation file contained zero worlds.

| Bank | Bank SHA-256 prefix | Worlds with changed previews | Changed table lines | Framed Base tokens, before → after |
| --- | --- | ---: | ---: | ---: |
| `calibration_v2_24w.json` | `26cd26f5923191c9` | 8 / 24 | 10 | 9,074 → 9,024 |
| `eval_three_act_220n.json` | `0769ba42f1b755f0` | 7 / 36 | 12 | 20,557 → 20,505 |
| `calibration_v2_24w_full1069_v52.json` | `dc1317a28683a7bd` | 8 / 24 | 10 | 9,074 → 9,024 |
| `calibration_12w_fast_v52.json` | `87da512dfb58d072` | 2 / 12 | 3 | 4,859 → 4,841 |
| `eval_human_twinned_v52.json` | `6103c6b430e35bc1` | 11 / 36 | 21 | 13,133 → 13,073 |
| `eval_llm_twinned_v52.json` | `e2ddfd2f9058f826` | 11 / 36 | 21 | 13,133 → 13,073 |
| `calibration_8w_fast_v52.json` | `959a20f0aac9f02c` | 1 / 8 | 1 | 2,454 → 2,450 |

The Base tokenizer used for this table has SHA-256 `fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927`. The post-trained tokenizer has SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`. Both agreed on the token-count change for every world.

Nine v52 evaluation logs contained 605 recorded `SHOW TABLES` responses. Accounting for each recorded read-only trailer, 96 occurrences matched both renderers, 40 matched the Wave 1 bytes and changed under the new reserve, and 469 used an older metadata-only layout. The revised catalog witness recognized all 80 distinct archived responses. This preserves the evidence of which identifiers a recorded session saw. A newly rendered observation can still give the model a different context. Publishing evaluations of the revised wire requires a model run on that wire.

## AfterSelect activation labels

For each of the four retained capture headers below, 278 READ spans were matched to oracle payloads and all 10,233 indexed READ positions were checked. The revised classifier assigned the same label to every position, including all 241 `AfterSelect` positives and 8,602 `Background` rows per header.

| Capture | Metadata SHA-256 prefix | Activation sidecar SHA-256 prefix |
| --- | --- | --- |
| `postthink_flagship/captures/captures_4b_post.json` | `681b09ed688292ce` | `75b9cd89f3e381ce` |
| `postthink_flagship/captures/captures_9b_post.json` | `885cec8dad82af9c` | `edbc92a90a739da0` |
| `sql_v5_climb/captures/captures_4b_12w_v5.json` | `b1920d93dbe3cc1b` | Unavailable locally |
| `sql_v5_climb/captures_first/captures_4b_12w_v5.json` | `112d201e19c20ced` | `a7075f6cf8e83ec5` |

The generated SQL in those nine eval logs exercised more cases. Re-tokenizing 7,445 recorded READ actions produced 300 newly labeled cursors and removed 178 previous labels. Those logs record action text. A newly identified cursor needs a saved activation at that position before it can supply a fitting row. The remote v52 Base calibration slabs were unavailable locally, and the retained sidecars do not identify the exact preceding tool response for every row. This CPU comparison measured replay compatibility and label changes. Model behavior on the revised wire remains unmeasured.
