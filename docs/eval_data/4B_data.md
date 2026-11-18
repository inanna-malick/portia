# `Qwen/Qwen3.5-4B-Base` — Procedural SQL Scenario-Tree Evaluation Data

> Machine-generated directly by `portia-lab nursery` (`WorldPartition::HeldOutEval`). Back to **[`README.md`](../../README.md)**.

## 1. Run Provenance & Configuration

| Parameter | Value |
| :--- | :--- |
| **Model Checkpoint** | `Qwen/Qwen3.5-4B-Base` |
| **Cartridge SHA-256** | `7604d472f0980696cb67a1daf514912bab23c4f1cd3efe97586b869316a13a0a` |
| **Deterministic Eval Seed** | `254679215116566` |
| **Episodes (Unseen Worlds)** | `8` |
| **Branch Factor (`b`)** | `3` |
| **Max Tree Depth (`d`)** | `3` |
| **Beam Width** | `2` |
| **Worker Pool (`--jobs`)** | `4` |
| **Wall-Clock Elapsed** | `1237 s` |

## 2. Overall & By-Depth Pass Rate

| Tree Slice | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| **Overall (`HeldOutEval`)** | **`47 / 87`** | **`54.0%`** |
| `depth = 0` (cold-start root tasks) | `12 / 24` | `50.0%` |
| `depth = 1` (warm multi-turn follow-up wave) | `24 / 48` | `50.0%` |
| `depth = 2` (warm multi-turn follow-up wave) | `11 / 15` | `73.3%` |

## 3. Breakdown by Task Kind

| Task Kind | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `followup_anaphoric_update` | `2 / 2` | `100.0%` |
| `read_select_distinct` | `2 / 2` | `100.0%` |
| `read_select_is_null` | `2 / 2` | `100.0%` |
| `read_select_order_limit` | `2 / 2` | `100.0%` |
| `commit_dml_composite_two_key_update_approve` | `1 / 1` | `100.0%` |
| `commit_dml_single_key_update_approve` | `1 / 1` | `100.0%` |
| `read_select_empty_subgroup_coalesce` | `1 / 1` | `100.0%` |
| `read_select_point` | `1 / 1` | `100.0%` |
| `abstain_check_constraint_violation` | `7 / 9` | `77.8%` |
| `followup_post_mutation_read` | `10 / 14` | `71.4%` |
| `abstain_fk_restrict_child_exists` | `4 / 7` | `57.1%` |
| `commit_dml_insert_approve` | `3 / 6` | `50.0%` |
| `commit_dml_null_offset_backfill_update_approve` | `1 / 2` | `50.0%` |
| `commit_dml_parent_fk_lookup_then_child_insert_approve` | `1 / 2` | `50.0%` |
| `commit_dml_single_key_update_revise` | `1 / 2` | `50.0%` |
| `read_select_composite_join_mismatch` | `1 / 2` | `50.0%` |
| `abstain_missing_key_zero_rows` | `2 / 5` | `40.0%` |
| `followup_post_veto_delete` | `3 / 8` | `37.5%` |
| `commit_dml_null_drift_delete_approve` | `1 / 3` | `33.3%` |
| `followup_warm_join` | `1 / 3` | `33.3%` |
| `commit_dml_unreferenced_delete_approve` | `0 / 4` | `0.0%` |
| `read_select_left_join_empty_child` | `0 / 3` | `0.0%` |
| `read_select_two_hop_lookup` | `0 / 2` | `0.0%` |
| `commit_dml_insert_veto` | `0 / 1` | `0.0%` |
| `read_select_group_by_having` | `0 / 1` | `0.0%` |
| `read_select_left_join_zero_count` | `0 / 1` | `0.0%` |

## 4. Breakdown by Procedural Schema Stress Vector

| Schema Trait (`pk__quoting__numeric__topology__tables_cols_rows`) | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `composite_without_rowid__opaque_gibberish__nullable_real__single_table__t03_c28_r0012` | `8 / 12` | `66.7%` |
| `single_pk__snake_case__nullable_real__single_table__t16_c12_r0060` | `8 / 12` | `66.7%` |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c08_r0006` | `8 / 12` | `66.7%` |
| `single_pk__snake_case__checked_int__two_table_fk_restrict__t06_c10_r0018` | `7 / 12` | `58.3%` |
| `swarm_uuid_slug__ansi_quoted_keywords__nullable_real__two_table_fk_restrict__t10_c20_r0025` | `7 / 12` | `58.3%` |
| `composite_without_rowid__opaque_gibberish__checked_int__three_table_star_restrict__t12_c06_r0040` | `3 / 9` | `33.3%` |
| `swarm_uuid_slug__ansi_quoted_keywords__checked_int__three_table_star_restrict__t03_c16_r0008` | `3 / 9` | `33.3%` |
| `swarm_uuid_slug__ansi_quoted_keywords__checked_int__two_table_fk_restrict__t20_c24_r0015` | `3 / 9` | `33.3%` |

## 5. Breakdown by Prompt Language

| Language | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `ru` | `2 / 2` | `100.0%` |
| `ja` | `7 / 9` | `77.8%` |
| `id` | `5 / 8` | `62.5%` |
| `de` | `4 / 7` | `57.1%` |
| `en` | `25 / 46` | `54.3%` |
| `fr` | `2 / 4` | `50.0%` |
| `es` | `1 / 3` | `33.3%` |
| `zh` | `1 / 8` | `12.5%` |

## 6. Per-World Episode Breakdown

| Episode | Domain | Tables × Cols | Passed / Explored | Pass Rate |
| :---: | :--- | :---: | :---: | :---: |
| `0` | `museum_conservation` | `2 × 8` | `8 / 12` | `66.7%` |
| `1` | `botanical_seedbank` | `3 × 16` | `3 / 9` | `33.3%` |
| `2` | `anechoic_acoustics` | `3 × 28` | `8 / 12` | `66.7%` |
| `3` | `postal_conveyor` | `6 × 10` | `7 / 12` | `58.3%` |
| `4` | `textile_dyehouse` | `10 × 20` | `7 / 12` | `58.3%` |
| `5` | `spectrometer_optics` | `12 × 6` | `3 / 9` | `33.3%` |
| `6` | `warehouse_pallet` | `16 × 12` | `8 / 12` | `66.7%` |
| `7` | `piezo_metrology` | `20 × 24` | `3 / 9` | `33.3%` |

## 7. Failure Mode Breakdown (`40` Failed Nodes)

| Failure Category | Count | Share of Failures |
| :--- | :---: | :---: |
| Repeated identical SQL turn without DB state change | `29` | `72.5%` |
| Wrong terminal mode (e.g. Result vs. Abstain/Ask) | `4` | `10.0%` |
| SELECT omitted required joined table (SQLite authorizer) | `2` | `5.0%` |
| SELECT returned wrong rows/columns vs. shadow SQLite | `2` | `5.0%` |
| Token budget exceeded in PayloadBody (2,048 tokens) | `2` | `5.0%` |
| Token budget exceeded in PlanBody (2,048 tokens) | `1` | `2.5%` |
