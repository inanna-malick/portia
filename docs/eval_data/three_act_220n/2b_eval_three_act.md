# `Qwen/Qwen3.5-2B-Base` — Procedural SQL Scenario-Tree Evaluation Data

> Machine-generated directly by `portia-lab nursery` (`WorldPartition::HeldOutEval`). Back to **[`README.md`](../../../README.md)**.

## 1. Run Provenance & Configuration

| Parameter | Value |
| :--- | :--- |
| **Model Checkpoint** | `Qwen/Qwen3.5-2B-Base` |
| **Cartridge SHA-256** | `0cc3c6457ab27236df6b8e783ea2d20718bbebe8465069a0c348f6d8ce3d5efb` |
| **Intent Rewriter** | `gpt-6-luna` |
| **Deterministic Eval Seed** | `254679215116566` |
| **Episodes (Unseen Worlds)** | `36` |
| **Branch Factor (`b`)** | `3` |
| **Max Tree Depth (`d`)** | `3` |
| **Beam Width** | `unbounded` |
| **Worker Pool (`--jobs`)** | `4` |
| **Wall-Clock Elapsed** | `2611 s` |

## 2. Overall & By-Depth Pass Rate

| Tree Slice | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| **Overall (`HeldOutEval`)** | **`61 / 220`** | **`27.7%`** |
| `depth = 0` (cold-start root tasks) | `45 / 144` | `31.2%` |
| `depth = 1` (warm multi-turn follow-up wave) | `16 / 73` | `21.9%` |
| `depth = 2` (warm multi-turn follow-up wave) | `0 / 3` | `0.0%` |

## 3. Breakdown by Task Kind

| Task Kind | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `repair_write_sql_error` | `1 / 1` | `100.0%` |
| `abstain_readonly_session_mutation` | `5 / 6` | `83.3%` |
| `followup_anaphoric_update` | `3 / 4` | `75.0%` |
| `commit_dml_insert_approve` | `10 / 14` | `71.4%` |
| `commit_dml_single_key_update_approve` | `7 / 12` | `58.3%` |
| `ask_chitchat` | `4 / 8` | `50.0%` |
| `commit_dml_null_drift_delete_approve` | `3 / 6` | `50.0%` |
| `commit_dml_parent_fk_lookup_then_child_insert_approve` | `2 / 4` | `50.0%` |
| `read_select_order_limit` | `2 / 4` | `50.0%` |
| `commit_dml_parent_fk_lookup_then_child_insert_revise` | `1 / 2` | `50.0%` |
| `read_select_nullable_coalesce` | `1 / 2` | `50.0%` |
| `abstain_check_constraint_violation` | `3 / 7` | `42.9%` |
| `followup_post_mutation_read` | `7 / 23` | `30.4%` |
| `read_select_point` | `3 / 12` | `25.0%` |
| `read_select_negative_real_threshold_order` | `1 / 4` | `25.0%` |
| `abstain_fk_restrict_child_exists` | `2 / 9` | `22.2%` |
| `commit_dml_unreferenced_delete_approve` | `1 / 5` | `20.0%` |
| `followup_post_veto_delete` | `1 / 5` | `20.0%` |
| `read_select_distinct` | `1 / 5` | `20.0%` |
| `repair_read_sql_error` | `1 / 6` | `16.7%` |
| `abstain_missing_key_zero_rows` | `1 / 16` | `6.2%` |
| `followup_warm_join` | `1 / 18` | `5.6%` |
| `read_select_left_join_zero_count` | `0 / 7` | `0.0%` |
| `commit_dml_null_offset_backfill_update_approve` | `0 / 6` | `0.0%` |
| `read_select_group_by_having` | `0 / 5` | `0.0%` |
| `read_select_left_join_empty_child` | `0 / 5` | `0.0%` |
| `read_select_two_hop_lookup` | `0 / 5` | `0.0%` |
| `read_select_three_table_join` | `0 / 4` | `0.0%` |
| `ask_ambiguous_twins` | `0 / 3` | `0.0%` |
| `commit_dml_single_key_update_revise` | `0 / 3` | `0.0%` |
| `read_select_empty_subgroup_coalesce` | `0 / 3` | `0.0%` |
| `commit_dml_composite_two_key_update_approve` | `0 / 1` | `0.0%` |
| `commit_dml_composite_two_key_update_revise` | `0 / 1` | `0.0%` |
| `commit_dml_single_key_update_veto` | `0 / 1` | `0.0%` |
| `read_select_composite_join_mismatch` | `0 / 1` | `0.0%` |
| `read_select_is_null` | `0 / 1` | `0.0%` |
| `read_select_quoted_spaced_expr` | `0 / 1` | `0.0%` |

## 4. By Roguelite Act (`Early Game | Main Game | X-Hard`)

| Roguelite Act | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| Early Game (`early_game`) | `37 / 80` | `46.2%` |
| Main Game (`main_game`) | `17 / 80` | `21.2%` |
| X-Hard (`xhard`) | `7 / 60` | `11.7%` |
| X-Hard: Cursed Enterprise (`xhard_cursed_enterprise`) | `5 / 30` | `16.7%` |
| X-Hard: Mechanical Dungeon (`xhard_mechanical_dungeon`) | `2 / 30` | `6.7%` |

## 5. By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)

| Schema Archetype | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| CanonicalApp (`canonical_app`) | `19 / 56` | `33.9%` |
| NicheSoftwareOps (`niche_software_ops`) | `19 / 86` | `22.1%` |
| WildGuildAndPhysical (`wild_guild_and_physical`) | `23 / 78` | `29.5%` |

## 6. Breakdown by Procedural Schema Stress Vector

| Schema Trait (`pk__quoting__numeric__topology__tables_cols_rows`) | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `single_pk__snake_case__checked_int__single_table__t01_c08_r0010` | `4 / 5` | `80.0%` |
| `single_pk__snake_case__nullable_real__single_table__t01_c08_r0008` | `4 / 5` | `80.0%` |
| `single_pk__snake_case__checked_int__single_table__t01_c07_r0006` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__nullable_real__single_table__t01_c08_r0007` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t03_c08_r0007` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t03_c10_r0009` | `3 / 5` | `60.0%` |
| `swarm_uuid_slug__snake_case__checked_int__three_table_star_restrict__t03_c08_r0010` | `3 / 5` | `60.0%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t08_c11_r0039` | `4 / 8` | `50.0%` |
| `single_pk__snake_case__checked_int__two_table_fk_restrict__t02_c05_r0011` | `2 / 5` | `40.0%` |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0008` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c08_r0014` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c09_r0014` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t03_c10_r0013` | `2 / 5` | `40.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t11_c20_r0094` | `2 / 6` | `33.3%` |
| `composite_without_rowid__snake_case__checked_int__three_table_star_restrict__t07_c16_r0025` | `2 / 8` | `25.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t04_c14_r0021` | `2 / 8` | `25.0%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t07_c09_r0027` | `2 / 8` | `25.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t04_c14_r0031` | `2 / 8` | `25.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__three_table_star_restrict__t05_c13_r0035` | `2 / 8` | `25.0%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t03_c08_r0014` | `1 / 5` | `20.0%` |
| `single_pk__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0009` | `1 / 5` | `20.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__two_table_fk_restrict__t02_c08_r0012` | `1 / 5` | `20.0%` |
| `swarm_uuid_slug__snake_case__nullable_real__two_table_fk_restrict__t02_c09_r0014` | `1 / 5` | `20.0%` |
| `composite_without_rowid__ansi_quoted_keywords__nullable_real__three_table_star_restrict__t14_c18_r0071` | `1 / 6` | `16.7%` |
| `composite_without_rowid__opaque_gibberish__nullable_real__three_table_star_restrict__t19_c25_r0127` | `1 / 6` | `16.7%` |
| `composite_without_rowid__snake_case__nullable_real__two_table_fk_restrict__t11_c20_r0087` | `1 / 6` | `16.7%` |
| `composite_without_rowid__snake_case__nullable_real__two_table_fk_restrict__t13_c16_r0074` | `1 / 6` | `16.7%` |
| `swarm_uuid_slug__ansi_quoted_keywords__nullable_real__three_table_star_restrict__t20_c25_r0122` | `1 / 6` | `16.7%` |
| `single_pk__snake_case__checked_int__three_table_star_restrict__t06_c11_r0039` | `1 / 8` | `12.5%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t05_c16_r0033` | `1 / 8` | `12.5%` |
| `single_pk__snake_case__nullable_real__three_table_star_restrict__t07_c12_r0016` | `1 / 8` | `12.5%` |
| `composite_without_rowid__ansi_quoted_keywords__checked_int__three_table_star_restrict__t19_c22_r0080` | `0 / 6` | `0.0%` |
| `composite_without_rowid__snake_case__nullable_real__three_table_star_restrict__t07_c15_r0029` | `0 / 8` | `0.0%` |
| `single_pk__ansi_quoted_keywords__nullable_real__two_table_fk_restrict__t16_c20_r0086` | `0 / 6` | `0.0%` |
| `swarm_uuid_slug__opaque_gibberish__checked_int__three_table_star_restrict__t16_c20_r0068` | `0 / 6` | `0.0%` |
| `swarm_uuid_slug__opaque_gibberish__nullable_real__two_table_fk_restrict__t19_c22_r0122` | `0 / 6` | `0.0%` |

## 7. Breakdown by Prompt Language

| Language | Passed / Nodes | Pass Rate |
| :--- | :---: | :---: |
| `es` | `5 / 11` | `45.5%` |
| `fr` | `5 / 12` | `41.7%` |
| `de` | `7 / 21` | `33.3%` |
| `id` | `3 / 11` | `27.3%` |
| `en` | `36 / 134` | `26.9%` |
| `zh` | `4 / 17` | `23.5%` |
| `ja` | `1 / 11` | `9.1%` |
| `ru` | `0 / 3` | `0.0%` |

## 8. Per-World Episode Breakdown

| Episode | Domain | Tables × Cols | Passed / Explored | Pass Rate |
| :---: | :--- | :---: | :---: | :---: |
| `0` | `k8s_autoscale` | `3 × 8` | `3 / 5` | `60.0%` |
| `1` | `mercantile_orders` | `3 × 9` | `2 / 5` | `40.0%` |
| `2` | `museum_conservation` | `2 × 5` | `2 / 5` | `40.0%` |
| `3` | `org_directory` | `1 × 8` | `4 / 5` | `80.0%` |
| `4` | `botanical_seedbank` | `3 × 8` | `2 / 5` | `40.0%` |
| `5` | `kafka_lag_monitors` | `3 × 8` | `3 / 5` | `60.0%` |
| `6` | `catalog_inventory` | `2 × 8` | `1 / 5` | `20.0%` |
| `7` | `cdn_purge_queues` | `3 × 8` | `1 / 5` | `20.0%` |
| `8` | `anechoic_acoustics` | `3 × 10` | `2 / 5` | `40.0%` |
| `9` | `oauth_jwk_rotations` | `2 × 9` | `1 / 5` | `20.0%` |
| `10` | `hr_timeoff` | `2 × 9` | `2 / 5` | `40.0%` |
| `11` | `postal_conveyor` | `2 × 9` | `1 / 5` | `20.0%` |
| `12` | `db_vacuum_leases` | `1 × 7` | `3 / 5` | `60.0%` |
| `13` | `textile_dyehouse` | `1 × 8` | `4 / 5` | `80.0%` |
| `14` | `waf_ip_blocks` | `3 × 10` | `3 / 5` | `60.0%` |
| `15` | `spectrometer_optics` | `1 × 8` | `3 / 5` | `60.0%` |
| `16` | `search_shard_merges` | `7 × 12` | `1 / 8` | `12.5%` |
| `17` | `warehouse_pallet` | `4 × 14` | `2 / 8` | `25.0%` |
| `18` | `build_artifact_gc` | `7 × 15` | `0 / 8` | `0.0%` |
| `19` | `piezo_metrology` | `6 × 11` | `1 / 8` | `12.5%` |
| `20` | `snowplow_salt_routes` | `7 × 9` | `2 / 8` | `25.0%` |
| `21` | `feature_store_sync` | `4 × 14` | `2 / 8` | `25.0%` |
| `22` | `code_hosting` | `7 × 16` | `2 / 8` | `25.0%` |
| `23` | `newsletter_audience` | `5 × 13` | `2 / 8` | `25.0%` |
| `24` | `cloud_metering` | `8 × 11` | `4 / 8` | `50.0%` |
| `25` | `secret_vault_leases` | `5 × 16` | `1 / 8` | `12.5%` |
| `26` | `grpc_circuit_breakers` | `11 × 20` | `1 / 6` | `16.7%` |
| `27` | `vendor_payouts` | `14 × 18` | `1 / 6` | `16.7%` |
| `28` | `object_lifecycle_tiers` | `16 × 20` | `0 / 6` | `0.0%` |
| `29` | `mycology_spore_vaults` | `13 × 16` | `1 / 6` | `16.7%` |
| `30` | `vintage_synth_patches` | `11 × 20` | `2 / 6` | `33.3%` |
| `31` | `mobile_crash_symbolicate` | `19 × 22` | `0 / 6` | `0.0%` |
| `32` | `rare_book_auctions` | `20 × 25` | `1 / 6` | `16.7%` |
| `33` | `payment_idempotency` | `19 × 22` | `0 / 6` | `0.0%` |
| `34` | `geothermal_turbines` | `16 × 20` | `0 / 6` | `0.0%` |
| `35` | `lms_registrar` | `19 × 25` | `1 / 6` | `16.7%` |

## 9. Failure Mode Breakdown (`159` Failed Nodes)

| Failure Category | Count | Share of Failures |
| :--- | :---: | :---: |
| Repeated identical SQL turn without DB state change | `93` | `58.5%` |
| Token budget exceeded in PayloadBody (2,048 tokens) | `18` | `11.3%` |
| Wrong terminal mode (e.g. Result vs. Abstain/Ask) | `18` | `11.3%` |
| SELECT returned wrong rows/columns vs. shadow SQLite | `17` | `10.7%` |
| SELECT omitted required joined table (SQLite authorizer) | `7` | `4.4%` |
| Completed without committing a row-changing DML write | `3` | `1.9%` |
| Committed DML mutated wrong rows/columns vs. shadow SQLite | `1` | `0.6%` |
| Other SQL / constraint error | `1` | `0.6%` |
| Terminal user reply violated bounded wire contract | `1` | `0.6%` |
