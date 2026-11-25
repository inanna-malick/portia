# `Qwen/Qwen3.5-0.8B-Base` — Procedural SQL Scenario-Tree Evaluation Data

> Machine-generated directly by `portia-lab nursery` (`WorldPartition::HeldOutEval`). Back to **[`README.md`](../../../README.md)**.

## 1. Run Provenance & Configuration

| Parameter | Value |
| :--- | :--- |
| **Model Checkpoint** | `Qwen/Qwen3.5-0.8B-Base` |
| **Cartridge SHA-256** | `7220e3365ed527ed6297f6ddec571e75379cf5f990ea32cd4e7a6a3fc48056a3` |
| **Intent Rewriter** | `gpt-6-luna` |
| **Deterministic Eval Seed** | `254679215116566` |
| **Episodes (Unseen Worlds)** | `36` |
| **Branch Factor (`b`)** | `3` |
| **Max Tree Depth (`d`)** | `3` |
| **Beam Width** | `unbounded` |
| **Worker Pool (`--jobs`)** | `6` |
| **Wall-Clock Elapsed** | `2100 s` |

## 2. Overall & By-Depth Pass Rate

| Tree Slice | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| **Overall (`HeldOutEval`)** | **`38 / 220`** | **`17.3%`** |
| `depth = 0` (cold-start root tasks) | `29 / 144` | `20.1%` |
| `depth = 1` (warm multi-turn follow-up wave) | `9 / 73` | `12.3%` |
| `depth = 2` (warm multi-turn follow-up wave) | `0 / 3` | `0.0%` |

## 3. Breakdown by Task Kind

| Task Kind | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `followup_anaphoric_update` | `3 / 4` | `75.0%` |
| `commit_dml_unreferenced_delete_approve` | `3 / 5` | `60.0%` |
| `commit_dml_single_key_update_approve` | `7 / 12` | `58.3%` |
| `commit_dml_insert_approve` | `8 / 14` | `57.1%` |
| `abstain_readonly_session_mutation` | `2 / 6` | `33.3%` |
| `read_select_empty_subgroup_coalesce` | `1 / 3` | `33.3%` |
| `ask_chitchat` | `2 / 8` | `25.0%` |
| `commit_dml_parent_fk_lookup_then_child_insert_approve` | `1 / 4` | `25.0%` |
| `followup_post_veto_delete` | `1 / 5` | `20.0%` |
| `read_select_distinct` | `1 / 5` | `20.0%` |
| `abstain_missing_key_zero_rows` | `3 / 16` | `18.8%` |
| `commit_dml_null_drift_delete_approve` | `1 / 6` | `16.7%` |
| `commit_dml_null_offset_backfill_update_approve` | `1 / 6` | `16.7%` |
| `abstain_check_constraint_violation` | `1 / 7` | `14.3%` |
| `followup_post_mutation_read` | `2 / 23` | `8.7%` |
| `read_select_point` | `1 / 12` | `8.3%` |
| `followup_warm_join` | `0 / 18` | `0.0%` |
| `abstain_fk_restrict_child_exists` | `0 / 9` | `0.0%` |
| `read_select_left_join_zero_count` | `0 / 7` | `0.0%` |
| `repair_read_sql_error` | `0 / 6` | `0.0%` |
| `read_select_group_by_having` | `0 / 5` | `0.0%` |
| `read_select_left_join_empty_child` | `0 / 5` | `0.0%` |
| `read_select_two_hop_lookup` | `0 / 5` | `0.0%` |
| `read_select_negative_real_threshold_order` | `0 / 4` | `0.0%` |
| `read_select_order_limit` | `0 / 4` | `0.0%` |
| `read_select_three_table_join` | `0 / 4` | `0.0%` |
| `ask_ambiguous_twins` | `0 / 3` | `0.0%` |
| `commit_dml_single_key_update_revise` | `0 / 3` | `0.0%` |
| `commit_dml_parent_fk_lookup_then_child_insert_revise` | `0 / 2` | `0.0%` |
| `read_select_nullable_coalesce` | `0 / 2` | `0.0%` |
| `commit_dml_composite_two_key_update_approve` | `0 / 1` | `0.0%` |
| `commit_dml_composite_two_key_update_revise` | `0 / 1` | `0.0%` |
| `commit_dml_single_key_update_veto` | `0 / 1` | `0.0%` |
| `read_select_composite_join_mismatch` | `0 / 1` | `0.0%` |
| `read_select_is_null` | `0 / 1` | `0.0%` |
| `read_select_quoted_spaced_expr` | `0 / 1` | `0.0%` |
| `repair_write_sql_error` | `0 / 1` | `0.0%` |

## 4. By Roguelite Act (`Early Game | Main Game | X-Hard`)

| Roguelite Act | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| Early Game (`early_game`) | `22 / 80` | `27.5%` |
| Main Game (`main_game`) | `13 / 80` | `16.2%` |
| X-Hard (`xhard`) | `3 / 60` | `5.0%` |
| X-Hard: Cursed Enterprise (`xhard_cursed_enterprise`) | `0 / 30` | `0.0%` |
| X-Hard: Mechanical Dungeon (`xhard_mechanical_dungeon`) | `3 / 30` | `10.0%` |

## 5. By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)

| Schema Archetype | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| CanonicalApp (`canonical_app`) | `12 / 56` | `21.4%` |
| NicheSoftwareOps (`niche_software_ops`) | `14 / 86` | `16.3%` |
| WildGuildAndPhysical (`wild_guild_and_physical`) | `12 / 78` | `15.4%` |

## 6. Breakdown by Procedural Schema Stress Vector

| Schema Trait (`pk__quoting__numeric__topology__tables_cols_rows`) | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `single_pk__snake_case__checked_int__single_table__t01_c07_r0006` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t03_c10_r0009` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0008` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__checked_int__single_table__t01_c08_r0010` | `2 / 5` | `40.0%` |
| `single_pk__snake_case__nullable_real__single_table__t01_c08_r0007` | `2 / 5` | `40.0%` |
| `single_pk__snake_case__nullable_real__single_table__t01_c08_r0008` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c08_r0014` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t04_c14_r0031` | `3 / 8` | `37.5%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t08_c11_r0039` | `2 / 8` | `25.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t05_c16_r0033` | `2 / 8` | `25.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t05_c13_r0035` | `2 / 8` | `25.0%` |
| `single_pk__snake_case__checked_int__two_table_fk_restrict__t02_c05_r0011` | `1 / 5` | `20.0%` |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0009` | `1 / 5` | `20.0%` |
| `swarm_uuid_slug__snake_case__checked_int__three_table_star_restrict__t03_c08_r0010` | `1 / 5` | `20.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c09_r0014` | `1 / 5` | `20.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c10_r0013` | `1 / 5` | `20.0%` |
| `composite_without_rowid__ansi_quoted_keywords__checked_int__three_table_star_restrict__t19_c22_r0080` | `1 / 6` | `16.7%` |
| `composite_without_rowid__opaque_gibberish__nullable_real__three_table_star_restrict__t19_c25_r0127` | `1 / 6` | `16.7%` |
| `swarm_uuid_slug__opaque_gibberish__nullable_real__two_table_fk_restrict__t19_c22_r0122` | `1 / 6` | `16.7%` |
| `composite_without_rowid__snake_case__checked_int__three_table_star_restrict__t07_c16_r0025` | `1 / 8` | `12.5%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t04_c14_r0021` | `1 / 8` | `12.5%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t07_c09_r0027` | `1 / 8` | `12.5%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t07_c12_r0016` | `1 / 8` | `12.5%` |
| `composite_without_rowid__ansi_quoted_keywords__nullable_real__three_table_star_restrict__t14_c18_r0071` | `0 / 6` | `0.0%` |
| `composite_without_rowid__snake_case__nullable_real__three_table_star_restrict__t07_c15_r0029` | `0 / 8` | `0.0%` |
| `composite_without_rowid__snake_case__nullable_real__two_table_fk_restrict__t11_c20_r0087` | `0 / 6` | `0.0%` |
| `composite_without_rowid__snake_case__nullable_real__two_table_fk_restrict__t13_c16_r0074` | `0 / 6` | `0.0%` |
| `single_pk__ansi_quoted_keywords__nullable_real__two_table_fk_restrict__t16_c20_r0086` | `0 / 6` | `0.0%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t03_c08_r0014` | `0 / 5` | `0.0%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t06_c11_r0039` | `0 / 8` | `0.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t03_c08_r0007` | `0 / 5` | `0.0%` |
| `swarm_uuid_slug__ansi_quoted_keywords__nullable_real__three_table_star_restrict__t20_c25_r0122` | `0 / 6` | `0.0%` |
| `swarm_uuid_slug__opaque_gibberish__checked_int__three_table_star_restrict__t16_c20_r0068` | `0 / 6` | `0.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t11_c20_r0094` | `0 / 6` | `0.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__two_table_fk_restrict__t02_c08_r0012` | `0 / 5` | `0.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0014` | `0 / 5` | `0.0%` |

## 7. Breakdown by Prompt Language

| Language | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `es` | `5 / 11` | `45.5%` |
| `en` | `26 / 134` | `19.4%` |
| `de` | `3 / 21` | `14.3%` |
| `zh` | `2 / 17` | `11.8%` |
| `ja` | `1 / 11` | `9.1%` |
| `fr` | `1 / 12` | `8.3%` |
| `id` | `0 / 11` | `0.0%` |
| `ru` | `0 / 3` | `0.0%` |

## 8. Per-World Episode Breakdown

| Episode | Domain | Tables × Cols | Passed / Explored | Pass Rate |
| :---: | :--- | :---: | :---: | :---: |
| `0` | `k8s_autoscale` | `3 × 8` | `0 / 5` | `0.0%` |
| `1` | `mercantile_orders` | `3 × 9` | `1 / 5` | `20.0%` |
| `2` | `museum_conservation` | `2 × 5` | `1 / 5` | `20.0%` |
| `3` | `org_directory` | `1 × 8` | `2 / 5` | `40.0%` |
| `4` | `botanical_seedbank` | `3 × 8` | `2 / 5` | `40.0%` |
| `5` | `kafka_lag_monitors` | `3 × 8` | `1 / 5` | `20.0%` |
| `6` | `catalog_inventory` | `2 × 8` | `0 / 5` | `0.0%` |
| `7` | `cdn_purge_queues` | `3 × 8` | `0 / 5` | `0.0%` |
| `8` | `anechoic_acoustics` | `3 × 10` | `1 / 5` | `20.0%` |
| `9` | `oauth_jwk_rotations` | `2 × 9` | `1 / 5` | `20.0%` |
| `10` | `hr_timeoff` | `2 × 9` | `3 / 5` | `60.0%` |
| `11` | `postal_conveyor` | `2 × 9` | `0 / 5` | `0.0%` |
| `12` | `db_vacuum_leases` | `1 × 7` | `3 / 5` | `60.0%` |
| `13` | `textile_dyehouse` | `1 × 8` | `2 / 5` | `40.0%` |
| `14` | `waf_ip_blocks` | `3 × 10` | `3 / 5` | `60.0%` |
| `15` | `spectrometer_optics` | `1 × 8` | `2 / 5` | `40.0%` |
| `16` | `search_shard_merges` | `7 × 12` | `1 / 8` | `12.5%` |
| `17` | `warehouse_pallet` | `4 × 14` | `3 / 8` | `37.5%` |
| `18` | `build_artifact_gc` | `7 × 15` | `0 / 8` | `0.0%` |
| `19` | `piezo_metrology` | `6 × 11` | `0 / 8` | `0.0%` |
| `20` | `snowplow_salt_routes` | `7 × 9` | `1 / 8` | `12.5%` |
| `21` | `feature_store_sync` | `4 × 14` | `1 / 8` | `12.5%` |
| `22` | `code_hosting` | `7 × 16` | `1 / 8` | `12.5%` |
| `23` | `newsletter_audience` | `5 × 13` | `2 / 8` | `25.0%` |
| `24` | `cloud_metering` | `8 × 11` | `2 / 8` | `25.0%` |
| `25` | `secret_vault_leases` | `5 × 16` | `2 / 8` | `25.0%` |
| `26` | `grpc_circuit_breakers` | `11 × 20` | `0 / 6` | `0.0%` |
| `27` | `vendor_payouts` | `14 × 18` | `0 / 6` | `0.0%` |
| `28` | `object_lifecycle_tiers` | `16 × 20` | `0 / 6` | `0.0%` |
| `29` | `mycology_spore_vaults` | `13 × 16` | `0 / 6` | `0.0%` |
| `30` | `vintage_synth_patches` | `11 × 20` | `0 / 6` | `0.0%` |
| `31` | `mobile_crash_symbolicate` | `19 × 22` | `1 / 6` | `16.7%` |
| `32` | `rare_book_auctions` | `20 × 25` | `0 / 6` | `0.0%` |
| `33` | `payment_idempotency` | `19 × 22` | `1 / 6` | `16.7%` |
| `34` | `geothermal_turbines` | `16 × 20` | `0 / 6` | `0.0%` |
| `35` | `lms_registrar` | `19 × 25` | `1 / 6` | `16.7%` |

## 9. Failure Mode Breakdown (`182` Failed Nodes)

| Failure Category | Count | Share of Failures |
| :--- | :---: | :---: |
| Repeated identical SQL turn without DB state change | `97` | `53.3%` |
| Token budget exceeded in PayloadBody (2,048 tokens) | `25` | `13.7%` |
| SELECT returned wrong rows/columns vs. shadow SQLite | `22` | `12.1%` |
| Wrong terminal mode (e.g. Result vs. Abstain/Ask) | `16` | `8.8%` |
| SELECT omitted required joined table (SQLite authorizer) | `8` | `4.4%` |
| Other SQL / constraint error | `6` | `3.3%` |
| Committed DML mutated wrong rows/columns vs. shadow SQLite | `4` | `2.2%` |
| Terminal user reply violated bounded wire contract | `3` | `1.6%` |
| Completed without committing a row-changing DML write | `1` | `0.5%` |
