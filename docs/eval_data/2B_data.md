# `Qwen/Qwen3.5-2B-Base` — Procedural SQL Scenario-Tree Evaluation Data

> Machine-generated directly by `portia-lab nursery` (`WorldPartition::HeldOutEval`). Back to **[`README.md`](../../README.md)**.

## 1. Run Provenance & Configuration

| Parameter | Value |
| :--- | :--- |
| **Model Checkpoint** | `Qwen/Qwen3.5-2B-Base` |
| **Cartridge SHA-256** | `7aced8982de3b9e0f7934256548e36140aebea37b57377f58d0c0adfb7cc5736` |
| **Deterministic Eval Seed** | `254679215116566` |
| **Episodes (Unseen Worlds)** | `8` |
| **Branch Factor (`b`)** | `3` |
| **Max Tree Depth (`d`)** | `3` |
| **Beam Width** | `2` |
| **Worker Pool (`--jobs`)** | `4` |
| **Wall-Clock Elapsed** | `600 s` |

## 2. Overall & By-Depth Pass Rate

| Tree Slice | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| **Overall (`HeldOutEval`)** | **`44 / 120`** | **`36.7%`** |
| `depth = 0` (cold-start root tasks) | `5 / 24` | `20.8%` |
| `depth = 1` (warm multi-turn follow-up wave) | `21 / 48` | `43.8%` |
| `depth = 2` (warm multi-turn follow-up wave) | `18 / 48` | `37.5%` |

## 3. Breakdown by Task Kind

| Task Kind | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `read_select_distinct` | `2 / 2` | `100.0%` |
| `read_select_is_null` | `2 / 2` | `100.0%` |
| `read_select_group_by_having` | `1 / 1` | `100.0%` |
| `abstain_missing_key_zero_rows` | `6 / 7` | `85.7%` |
| `commit_dml_single_key_update_approve` | `2 / 3` | `66.7%` |
| `followup_post_mutation_read` | `13 / 22` | `59.1%` |
| `commit_dml_unreferenced_delete_approve` | `2 / 4` | `50.0%` |
| `commit_dml_composite_two_key_update_approve` | `1 / 2` | `50.0%` |
| `read_select_composite_join_mismatch` | `1 / 2` | `50.0%` |
| `read_select_two_hop_lookup` | `1 / 2` | `50.0%` |
| `abstain_check_constraint_violation` | `7 / 15` | `46.7%` |
| `commit_dml_single_key_update_revise` | `1 / 3` | `33.3%` |
| `followup_anaphoric_update` | `1 / 3` | `33.3%` |
| `read_select_empty_subgroup_coalesce` | `1 / 3` | `33.3%` |
| `followup_warm_join` | `1 / 5` | `20.0%` |
| `followup_post_veto_delete` | `1 / 8` | `12.5%` |
| `commit_dml_insert_approve` | `1 / 10` | `10.0%` |
| `abstain_fk_restrict_child_exists` | `0 / 9` | `0.0%` |
| `commit_dml_null_drift_delete_approve` | `0 / 3` | `0.0%` |
| `read_select_left_join_empty_child` | `0 / 3` | `0.0%` |
| `commit_dml_null_offset_backfill_update_approve` | `0 / 2` | `0.0%` |
| `commit_dml_parent_fk_lookup_then_child_insert_approve` | `0 / 2` | `0.0%` |
| `read_select_order_limit` | `0 / 2` | `0.0%` |
| `read_select_point` | `0 / 2` | `0.0%` |
| `ask_ambiguous_twins` | `0 / 1` | `0.0%` |
| `commit_dml_insert_veto` | `0 / 1` | `0.0%` |
| `read_select_left_join_zero_count` | `0 / 1` | `0.0%` |

## 4. Breakdown by Procedural Schema Stress Vector

| Schema Trait (`pk__quoting__numeric__topology__tables_cols_rows`) | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `single_pk__snake_case__nullable_real__single_table__t16_c12_r0060` | `8 / 15` | `53.3%` |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c08_r0006` | `8 / 15` | `53.3%` |
| `composite_without_rowid__opaque_gibberish__nullable_real__single_table__t03_c28_r0012` | `6 / 15` | `40.0%` |
| `swarm_uuid_slug__ansi_quoted_keywords__checked_int__three_table_star_restrict__t03_c16_r0008` | `6 / 15` | `40.0%` |
| `composite_without_rowid__opaque_gibberish__checked_int__three_table_star_restrict__t12_c06_r0040` | `5 / 15` | `33.3%` |
| `single_pk__snake_case__checked_int__two_table_fk_restrict__t06_c10_r0018` | `5 / 15` | `33.3%` |
| `swarm_uuid_slug__ansi_quoted_keywords__checked_int__two_table_fk_restrict__t20_c24_r0015` | `3 / 15` | `20.0%` |
| `swarm_uuid_slug__ansi_quoted_keywords__nullable_real__two_table_fk_restrict__t10_c20_r0025` | `3 / 15` | `20.0%` |

## 5. Breakdown by Prompt Language

| Language | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `id` | `6 / 11` | `54.5%` |
| `en` | `27 / 65` | `41.5%` |
| `zh` | `3 / 8` | `37.5%` |
| `ru` | `1 / 3` | `33.3%` |
| `de` | `3 / 12` | `25.0%` |
| `ja` | `2 / 9` | `22.2%` |
| `es` | `1 / 5` | `20.0%` |
| `fr` | `1 / 7` | `14.3%` |

## 6. Per-World Episode Breakdown

| Episode | Domain | Tables × Cols | Passed / Explored | Pass Rate |
| :---: | :--- | :---: | :---: | :---: |
| `0` | `museum_conservation` | `2 × 8` | `8 / 15` | `53.3%` |
| `1` | `botanical_seedbank` | `3 × 16` | `6 / 15` | `40.0%` |
| `2` | `anechoic_acoustics` | `3 × 28` | `6 / 15` | `40.0%` |
| `3` | `postal_conveyor` | `6 × 10` | `5 / 15` | `33.3%` |
| `4` | `textile_dyehouse` | `10 × 20` | `3 / 15` | `20.0%` |
| `5` | `spectrometer_optics` | `12 × 6` | `5 / 15` | `33.3%` |
| `6` | `warehouse_pallet` | `16 × 12` | `8 / 15` | `53.3%` |
| `7` | `piezo_metrology` | `20 × 24` | `3 / 15` | `20.0%` |

## 7. Failure Mode Breakdown (`76` Failed Nodes)

| Failure Category | Count | Share of Failures |
| :--- | :---: | :---: |
| Repeated identical SQL turn without DB state change | `43` | `56.6%` |
| Wrong terminal mode (e.g. Result vs. Abstain/Ask) | `7` | `9.2%` |
| SELECT returned wrong rows/columns vs. shadow SQLite | `6` | `7.9%` |
| Token budget exceeded in PayloadBody (2,048 tokens) | `6` | `7.9%` |
| Abstained before querying dependent child/target rows | `5` | `6.6%` |
| Completed without committing a row-changing DML write | `5` | `6.6%` |
| Committed DML mutated wrong rows/columns vs. shadow SQLite | `1` | `1.3%` |
| Other SQL / constraint error | `1` | `1.3%` |
| SELECT omitted required joined table (SQLite authorizer) | `1` | `1.3%` |
| Terminal user reply violated bounded wire contract | `1` | `1.3%` |
