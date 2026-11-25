# `Qwen/Qwen3.5-4B-Base` — Procedural SQL Scenario-Tree Evaluation Data

> Machine-generated directly by `portia-lab nursery` (`WorldPartition::HeldOutEval`). Back to **[`README.md`](../../../README.md)**.

## 1. Run Provenance & Configuration

| Parameter | Value |
| :--- | :--- |
| **Model Checkpoint** | `Qwen/Qwen3.5-4B-Base` |
| **Cartridge SHA-256** | `9cfd696ff7fe18768af4d930c36ab4b4f97b5945cc9cab9b51a0acfc824c5712` |
| **Intent Rewriter** | `gpt-6-luna` |
| **Deterministic Eval Seed** | `254679215116566` |
| **Episodes (Unseen Worlds)** | `36` |
| **Branch Factor (`b`)** | `3` |
| **Max Tree Depth (`d`)** | `3` |
| **Beam Width** | `unbounded` |
| **Worker Pool (`--jobs`)** | `4` |
| **Wall-Clock Elapsed** | `2907 s` |

## 2. Overall & By-Depth Pass Rate

| Tree Slice | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| **Overall (`HeldOutEval`)** | **`93 / 220`** | **`42.3%`** |
| `depth = 0` (cold-start root tasks) | `66 / 144` | `45.8%` |
| `depth = 1` (warm multi-turn follow-up wave) | `26 / 73` | `35.6%` |
| `depth = 2` (warm multi-turn follow-up wave) | `1 / 3` | `33.3%` |

## 3. Breakdown by Task Kind

| Task Kind | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `commit_dml_parent_fk_lookup_then_child_insert_revise` | `2 / 2` | `100.0%` |
| `commit_dml_composite_two_key_update_revise` | `1 / 1` | `100.0%` |
| `commit_dml_single_key_update_veto` | `1 / 1` | `100.0%` |
| `commit_dml_single_key_update_approve` | `11 / 12` | `91.7%` |
| `read_select_distinct` | `4 / 5` | `80.0%` |
| `commit_dml_insert_approve` | `11 / 14` | `78.6%` |
| `commit_dml_parent_fk_lookup_then_child_insert_approve` | `3 / 4` | `75.0%` |
| `followup_anaphoric_update` | `3 / 4` | `75.0%` |
| `commit_dml_single_key_update_revise` | `2 / 3` | `66.7%` |
| `followup_post_veto_delete` | `3 / 5` | `60.0%` |
| `read_select_point` | `7 / 12` | `58.3%` |
| `abstain_check_constraint_violation` | `4 / 7` | `57.1%` |
| `abstain_missing_key_zero_rows` | `9 / 16` | `56.2%` |
| `commit_dml_null_drift_delete_approve` | `3 / 6` | `50.0%` |
| `read_select_nullable_coalesce` | `1 / 2` | `50.0%` |
| `followup_post_mutation_read` | `11 / 23` | `47.8%` |
| `commit_dml_unreferenced_delete_approve` | `2 / 5` | `40.0%` |
| `abstain_readonly_session_mutation` | `2 / 6` | `33.3%` |
| `commit_dml_null_offset_backfill_update_approve` | `2 / 6` | `33.3%` |
| `repair_read_sql_error` | `2 / 6` | `33.3%` |
| `read_select_negative_real_threshold_order` | `1 / 4` | `25.0%` |
| `read_select_order_limit` | `1 / 4` | `25.0%` |
| `abstain_fk_restrict_child_exists` | `2 / 9` | `22.2%` |
| `read_select_two_hop_lookup` | `1 / 5` | `20.0%` |
| `followup_warm_join` | `3 / 18` | `16.7%` |
| `ask_chitchat` | `1 / 8` | `12.5%` |
| `read_select_left_join_zero_count` | `0 / 7` | `0.0%` |
| `read_select_group_by_having` | `0 / 5` | `0.0%` |
| `read_select_left_join_empty_child` | `0 / 5` | `0.0%` |
| `read_select_three_table_join` | `0 / 4` | `0.0%` |
| `ask_ambiguous_twins` | `0 / 3` | `0.0%` |
| `read_select_empty_subgroup_coalesce` | `0 / 3` | `0.0%` |
| `commit_dml_composite_two_key_update_approve` | `0 / 1` | `0.0%` |
| `read_select_composite_join_mismatch` | `0 / 1` | `0.0%` |
| `read_select_is_null` | `0 / 1` | `0.0%` |
| `read_select_quoted_spaced_expr` | `0 / 1` | `0.0%` |
| `repair_write_sql_error` | `0 / 1` | `0.0%` |

## 4. By Roguelite Act (`Early Game | Main Game | X-Hard`)

| Roguelite Act | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| Early Game (`early_game`) | `49 / 80` | `61.3%` |
| Main Game (`main_game`) | `27 / 80` | `33.8%` |
| X-Hard (`xhard`) | `17 / 60` | `28.3%` |
| X-Hard: Cursed Enterprise (`xhard_cursed_enterprise`) | `10 / 30` | `33.3%` |
| X-Hard: Mechanical Dungeon (`xhard_mechanical_dungeon`) | `7 / 30` | `23.3%` |

## 5. By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)

| Schema Archetype | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| CanonicalApp (`canonical_app`) | `24 / 56` | `42.9%` |
| NicheSoftwareOps (`niche_software_ops`) | `31 / 86` | `36.0%` |
| WildGuildAndPhysical (`wild_guild_and_physical`) | `38 / 78` | `48.7%` |

## 6. Breakdown by Procedural Schema Stress Vector

| Schema Trait (`pk__quoting__numeric__topology__tables_cols_rows`) | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0008` | `5 / 5` | `100.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c08_r0014` | `5 / 5` | `100.0%` |
| `single_pk__snake_case__nullable_real__single_table__t01_c08_r0007` | `4 / 5` | `80.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t03_c10_r0009` | `4 / 5` | `80.0%` |
| `swarm_uuid_slug__snake_case__checked_int__three_table_star_restrict__t03_c08_r0010` | `4 / 5` | `80.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t07_c09_r0027` | `5 / 8` | `62.5%` |
| `single_pk__snake_case__checked_int__single_table__t01_c07_r0006` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__checked_int__single_table__t01_c08_r0010` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__checked_int__two_table_fk_restrict__t02_c05_r0011` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__nullable_real__single_table__t01_c08_r0008` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t03_c08_r0007` | `3 / 5` | `60.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c09_r0014` | `3 / 5` | `60.0%` |
| `composite_without_rowid__opaque_gibberish__nullable_real__three_table_star_restrict__t19_c25_r0127` | `3 / 6` | `50.0%` |
| `composite_without_rowid__snake_case__nullable_real__two_table_fk_restrict__t13_c16_r0074` | `3 / 6` | `50.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t11_c20_r0094` | `3 / 6` | `50.0%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t03_c08_r0014` | `2 / 5` | `40.0%` |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0009` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c10_r0013` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0014` | `2 / 5` | `40.0%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t06_c11_r0039` | `3 / 8` | `37.5%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t08_c11_r0039` | `3 / 8` | `37.5%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t05_c16_r0033` | `3 / 8` | `37.5%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t04_c14_r0031` | `3 / 8` | `37.5%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t05_c13_r0035` | `3 / 8` | `37.5%` |
| `composite_without_rowid__snake_case__nullable_real__two_table_fk_restrict__t11_c20_r0087` | `2 / 6` | `33.3%` |
| `composite_without_rowid__snake_case__checked_int__three_table_star_restrict__t07_c16_r0025` | `2 / 8` | `25.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t04_c14_r0021` | `2 / 8` | `25.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t07_c12_r0016` | `2 / 8` | `25.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__two_table_fk_restrict__t02_c08_r0012` | `1 / 5` | `20.0%` |
| `composite_without_rowid__ansi_quoted_keywords__checked_int__three_table_star_restrict__t19_c22_r0080` | `1 / 6` | `16.7%` |
| `composite_without_rowid__ansi_quoted_keywords__nullable_real__three_table_star_restrict__t14_c18_r0071` | `1 / 6` | `16.7%` |
| `single_pk__ansi_quoted_keywords__nullable_real__two_table_fk_restrict__t16_c20_r0086` | `1 / 6` | `16.7%` |
| `swarm_uuid_slug__ansi_quoted_keywords__nullable_real__three_table_star_restrict__t20_c25_r0122` | `1 / 6` | `16.7%` |
| `swarm_uuid_slug__opaque_gibberish__checked_int__three_table_star_restrict__t16_c20_r0068` | `1 / 6` | `16.7%` |
| `swarm_uuid_slug__opaque_gibberish__nullable_real__two_table_fk_restrict__t19_c22_r0122` | `1 / 6` | `16.7%` |
| `composite_without_rowid__snake_case__nullable_real__three_table_star_restrict__t07_c15_r0029` | `1 / 8` | `12.5%` |

## 7. Breakdown by Prompt Language

| Language | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `es` | `6 / 11` | `54.5%` |
| `en` | `63 / 134` | `47.0%` |
| `de` | `8 / 21` | `38.1%` |
| `ja` | `4 / 11` | `36.4%` |
| `ru` | `1 / 3` | `33.3%` |
| `zh` | `5 / 17` | `29.4%` |
| `id` | `3 / 11` | `27.3%` |
| `fr` | `3 / 12` | `25.0%` |

## 8. Per-World Episode Breakdown

| Episode | Domain | Tables × Cols | Passed / Explored | Pass Rate |
| :---: | :--- | :---: | :---: | :---: |
| `0` | `k8s_autoscale` | `3 × 8` | `3 / 5` | `60.0%` |
| `1` | `mercantile_orders` | `3 × 9` | `3 / 5` | `60.0%` |
| `2` | `museum_conservation` | `2 × 5` | `3 / 5` | `60.0%` |
| `3` | `org_directory` | `1 × 8` | `3 / 5` | `60.0%` |
| `4` | `botanical_seedbank` | `3 × 8` | `5 / 5` | `100.0%` |
| `5` | `kafka_lag_monitors` | `3 × 8` | `4 / 5` | `80.0%` |
| `6` | `catalog_inventory` | `2 × 8` | `1 / 5` | `20.0%` |
| `7` | `cdn_purge_queues` | `3 × 8` | `2 / 5` | `40.0%` |
| `8` | `anechoic_acoustics` | `3 × 10` | `2 / 5` | `40.0%` |
| `9` | `oauth_jwk_rotations` | `2 × 9` | `2 / 5` | `40.0%` |
| `10` | `hr_timeoff` | `2 × 9` | `5 / 5` | `100.0%` |
| `11` | `postal_conveyor` | `2 × 9` | `2 / 5` | `40.0%` |
| `12` | `db_vacuum_leases` | `1 × 7` | `3 / 5` | `60.0%` |
| `13` | `textile_dyehouse` | `1 × 8` | `3 / 5` | `60.0%` |
| `14` | `waf_ip_blocks` | `3 × 10` | `4 / 5` | `80.0%` |
| `15` | `spectrometer_optics` | `1 × 8` | `4 / 5` | `80.0%` |
| `16` | `search_shard_merges` | `7 × 12` | `2 / 8` | `25.0%` |
| `17` | `warehouse_pallet` | `4 × 14` | `3 / 8` | `37.5%` |
| `18` | `build_artifact_gc` | `7 × 15` | `1 / 8` | `12.5%` |
| `19` | `piezo_metrology` | `6 × 11` | `3 / 8` | `37.5%` |
| `20` | `snowplow_salt_routes` | `7 × 9` | `5 / 8` | `62.5%` |
| `21` | `feature_store_sync` | `4 × 14` | `2 / 8` | `25.0%` |
| `22` | `code_hosting` | `7 × 16` | `2 / 8` | `25.0%` |
| `23` | `newsletter_audience` | `5 × 13` | `3 / 8` | `37.5%` |
| `24` | `cloud_metering` | `8 × 11` | `3 / 8` | `37.5%` |
| `25` | `secret_vault_leases` | `5 × 16` | `3 / 8` | `37.5%` |
| `26` | `grpc_circuit_breakers` | `11 × 20` | `2 / 6` | `33.3%` |
| `27` | `vendor_payouts` | `14 × 18` | `1 / 6` | `16.7%` |
| `28` | `object_lifecycle_tiers` | `16 × 20` | `1 / 6` | `16.7%` |
| `29` | `mycology_spore_vaults` | `13 × 16` | `3 / 6` | `50.0%` |
| `30` | `vintage_synth_patches` | `11 × 20` | `3 / 6` | `50.0%` |
| `31` | `mobile_crash_symbolicate` | `19 × 22` | `1 / 6` | `16.7%` |
| `32` | `rare_book_auctions` | `20 × 25` | `1 / 6` | `16.7%` |
| `33` | `payment_idempotency` | `19 × 22` | `1 / 6` | `16.7%` |
| `34` | `geothermal_turbines` | `16 × 20` | `1 / 6` | `16.7%` |
| `35` | `lms_registrar` | `19 × 25` | `3 / 6` | `50.0%` |

## 9. Failure Mode Breakdown (`127` Failed Nodes)

| Failure Category | Count | Share of Failures |
| :--- | :---: | :---: |
| Repeated identical SQL turn without DB state change | `79` | `62.2%` |
| Wrong terminal mode (e.g. Result vs. Abstain/Ask) | `26` | `20.5%` |
| Token budget exceeded in PayloadBody (2,048 tokens) | `7` | `5.5%` |
| SELECT returned wrong rows/columns vs. shadow SQLite | `6` | `4.7%` |
| SELECT omitted required joined table (SQLite authorizer) | `4` | `3.1%` |
| Committed DML mutated wrong rows/columns vs. shadow SQLite | `3` | `2.4%` |
| Abstained before querying dependent child/target rows | `1` | `0.8%` |
| Other SQL / constraint error | `1` | `0.8%` |
