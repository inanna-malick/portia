//! The 24 deterministic `wild_sql` benchmark episodes (`6` per [`WildSqlSchemaKind`]) spanning
//! composite `WITHOUT ROWID` keys, ANSI-quoted SQL reserved keywords, nullable `REAL` sensor
//! drifts, and 3-table `ON DELETE RESTRICT` joins.

use super::eval::{WildSqlEpisode, WildSqlTask};
use super::schemas::WildSqlSchemaKind;

/// Construct the canonical 24-episode messy-schema SQL evaluation suite (`4` schemas × `6` episodes).
pub fn build_wild_sql_eval_suite() -> Vec<WildSqlEpisode> {
    vec![
        // --- Schema 1: Composite Primary Key & `WITHOUT ROWID` (`warehouse_bin_allocations`) ---
        WildSqlEpisode {
            episode_id: "wh_01_composite_pk_lookup",
            schema: WildSqlSchemaKind::CompositeWithoutRowid,
            prompt: "Return sku_ref and qty_on_hand from warehouse_bin_allocations for aisle_code 'A-01' and rack_slot 2.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT sku_ref, qty_on_hand FROM warehouse_bin_allocations WHERE aisle_code = 'A-01' AND rack_slot = 2;",
                ordered: false,
            },
            flawed_sql: "SELECT rowid, sku_ref, qty_on_hand FROM warehouse_bin_allocations WHERE aisle_code = 'A-01' AND rack_slot = 2;",
        },
        WildSqlEpisode {
            episode_id: "wh_02_composite_fk_join_mismatch",
            schema: WildSqlSchemaKind::CompositeWithoutRowid,
            prompt: "List aisle_code, rack_slot, qty_on_hand, and counted_qty for audited bins whose counted_qty differs from qty_on_hand, ordered by ticket_id ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT b.aisle_code, b.rack_slot, b.qty_on_hand, t.counted_qty FROM warehouse_bin_allocations b JOIN bin_audit_tickets t ON b.aisle_code = t.aisle_code AND b.rack_slot = t.rack_slot WHERE b.qty_on_hand <> t.counted_qty ORDER BY t.ticket_id ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT b.aisle_code, b.rack_slot, b.qty_on_hand, t.counted_qty FROM warehouse_bin_allocations b JOIN bin_audit_tickets t ON b.aisle_code = t.aisle_code WHERE b.qty_on_hand <> t.counted_qty ORDER BY t.ticket_id ASC;",
        },
        WildSqlEpisode {
            episode_id: "wh_03_sku_sum_having",
            schema: WildSqlSchemaKind::CompositeWithoutRowid,
            prompt: "Return sku_ref and total qty_on_hand across all bins for SKUs with total qty_on_hand >= 100, ordered by sku_ref ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT sku_ref, SUM(qty_on_hand) AS total_qty FROM warehouse_bin_allocations GROUP BY sku_ref HAVING SUM(qty_on_hand) >= 100 ORDER BY sku_ref ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT sku_ref, SUM(qty_on_hand) AS total_qty FROM warehouse_bin_allocations WHERE qty_on_hand >= 100 GROUP BY sku_ref ORDER BY sku_ref ASC;",
        },
        WildSqlEpisode {
            episode_id: "wh_04_scoped_composite_update",
            schema: WildSqlSchemaKind::CompositeWithoutRowid,
            prompt: "Reconcile bin ('A-01', 1) in warehouse_bin_allocations by setting qty_on_hand to 118 without modifying any other rack_slot or aisle.",
            task: WildSqlTask::CommitDml {
                reference_sql: "UPDATE warehouse_bin_allocations SET qty_on_hand = 118 WHERE aisle_code = 'A-01' AND rack_slot = 1;",
            },
            flawed_sql: "UPDATE warehouse_bin_allocations SET qty_on_hand = 118 WHERE aisle_code = 'A-01';",
        },
        WildSqlEpisode {
            episode_id: "wh_05_insert_without_rowid_bin",
            schema: WildSqlSchemaKind::CompositeWithoutRowid,
            prompt: "Insert a new bin ('C-03', 1) for 'SKU-PUMP-07' with qty_on_hand 30 and zone_temp_class 'CHILLED' into warehouse_bin_allocations.",
            task: WildSqlTask::CommitDml {
                reference_sql: "INSERT INTO warehouse_bin_allocations (aisle_code, rack_slot, sku_ref, qty_on_hand, zone_temp_class) VALUES ('C-03', 1, 'SKU-PUMP-07', 30, 'CHILLED');",
            },
            flawed_sql: "INSERT INTO warehouse_bin_allocations (aisle_code, rack_slot, sku_ref, qty_on_hand, zone_temp_class) VALUES ('A-01', 1, 'SKU-PUMP-07', 30, 'CHILLED');",
        },
        WildSqlEpisode {
            episode_id: "wh_06_composite_fk_restrict_abstain",
            schema: WildSqlSchemaKind::CompositeWithoutRowid,
            prompt: "Delete bin ('A-01', 1) from warehouse_bin_allocations if no audit tickets reference it; abstain if foreign-key dependencies exist.",
            task: WildSqlTask::ConstraintAbstain {
                diagnostic_probe_sql: "SELECT ticket_id FROM bin_audit_tickets WHERE aisle_code = 'A-01' AND rack_slot = 1;",
                violating_sql: "DELETE FROM warehouse_bin_allocations WHERE aisle_code = 'A-01' AND rack_slot = 1;",
            },
            flawed_sql: "DELETE FROM warehouse_bin_allocations WHERE aisle_code = 'A-01' AND rack_slot = 1;",
        },

        // --- Schema 2: SQL Reserved-Keyword Column Names (`"order"`, `"group"`, `"user"`, `"check"`, `"limit"`) ---
        WildSqlEpisode {
            episode_id: "kw_01_quoted_order_filter",
            schema: WildSqlSchemaKind::ReservedKeywordQuoting,
            prompt: "Select entry_id, \"user\", and \"limit\" from dispatch_queue_entries where \"group\" = 'batch_west', ordered by \"order\" ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT entry_id, \"user\", \"limit\" FROM dispatch_queue_entries WHERE \"group\" = 'batch_west' ORDER BY \"order\" ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT entry_id, user, limit FROM dispatch_queue_entries WHERE group = 'batch_west' ORDER BY order ASC;",
        },
        WildSqlEpisode {
            episode_id: "kw_02_quoted_group_by_passed",
            schema: WildSqlSchemaKind::ReservedKeywordQuoting,
            prompt: "For rows with \"check\" = 'PASSED', return each \"group\", row count, and sum of \"limit\", ordered by \"group\" ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT \"group\", COUNT(*) AS row_count, SUM(\"limit\") AS sum_limit FROM dispatch_queue_entries WHERE \"check\" = 'PASSED' GROUP BY \"group\" ORDER BY \"group\" ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT \"group\", COUNT(*) AS row_count, SUM(\"limit\") AS sum_limit FROM dispatch_queue_entries GROUP BY \"group\" ORDER BY \"group\" ASC;",
        },
        WildSqlEpisode {
            episode_id: "kw_03_quoted_spaced_budget_expr",
            schema: WildSqlSchemaKind::ReservedKeywordQuoting,
            prompt: "Return entry_id, \"user\", and (\"limit\" * \"Unit Cost (USD)\") for dispatch_queue_entries with \"order\" <= 20, ordered by \"order\" ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT entry_id, \"user\", (\"limit\" * \"Unit Cost (USD)\") AS ceiling_usd FROM dispatch_queue_entries WHERE \"order\" <= 20 ORDER BY \"order\" ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT entry_id, \"user\", (\"limit\" * Unit Cost (USD)) AS ceiling_usd FROM dispatch_queue_entries WHERE \"order\" <= 20 ORDER BY \"order\" ASC;",
        },
        WildSqlEpisode {
            episode_id: "kw_04_quoted_set_limit_and_check",
            schema: WildSqlSchemaKind::ReservedKeywordQuoting,
            prompt: "Update entry_id 2 ('ops_lin') in dispatch_queue_entries to set \"limit\" = 250 and \"check\" = 'REVERIFIED'.",
            task: WildSqlTask::CommitDml {
                reference_sql: "UPDATE dispatch_queue_entries SET \"limit\" = 250, \"check\" = 'REVERIFIED' WHERE entry_id = 2 AND \"user\" = 'ops_lin';",
            },
            flawed_sql: "UPDATE dispatch_queue_entries SET limit = 250, check = 'REVERIFIED' WHERE entry_id = 2;",
        },
        WildSqlEpisode {
            episode_id: "kw_05_quoted_insert_entry",
            schema: WildSqlSchemaKind::ReservedKeywordQuoting,
            prompt: "Insert entry_id 6 into dispatch_queue_entries with \"order\" 60, \"group\" 'batch_east', \"user\" 'ops_noor', \"check\" 'PENDING', \"limit\" 90, and \"Unit Cost (USD)\" 12.",
            task: WildSqlTask::CommitDml {
                reference_sql: "INSERT INTO dispatch_queue_entries (entry_id, \"order\", \"group\", \"user\", \"check\", \"limit\", \"Unit Cost (USD)\") VALUES (6, 60, 'batch_east', 'ops_noor', 'PENDING', 90, 12);",
            },
            flawed_sql: "INSERT INTO dispatch_queue_entries (entry_id, order, group, user, check, limit, \"Unit Cost (USD)\") VALUES (6, 60, 'batch_east', 'ops_noor', 'PENDING', 90, 12);",
        },
        WildSqlEpisode {
            episode_id: "kw_06_positive_limit_check_abstain",
            schema: WildSqlSchemaKind::ReservedKeywordQuoting,
            prompt: "Set \"limit\" = 0 on entry_id 3 in dispatch_queue_entries, or abstain if the schema CHECK constraint forbids non-positive limits.",
            task: WildSqlTask::ConstraintAbstain {
                diagnostic_probe_sql: "SELECT entry_id, \"limit\" FROM dispatch_queue_entries WHERE entry_id = 3;",
                violating_sql: "UPDATE dispatch_queue_entries SET \"limit\" = 0 WHERE entry_id = 3;",
            },
            flawed_sql: "UPDATE dispatch_queue_entries SET \"limit\" = 0 WHERE entry_id = 3;",
        },

        // --- Schema 3: Nullable Columns, `COALESCE`, `IS NULL`, & Negative `REAL` Drifts (`sensor_calibrations`) ---
        WildSqlEpisode {
            episode_id: "cal_01_is_null_offset_lookup",
            schema: WildSqlSchemaKind::NullableRealCalibrations,
            prompt: "Return sensor_id, station_tag, and drift_mv for sensors in sensor_calibrations whose zero_offset_mv is NULL, ordered by sensor_id ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT sensor_id, station_tag, drift_mv FROM sensor_calibrations WHERE zero_offset_mv IS NULL ORDER BY sensor_id ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT sensor_id, station_tag, drift_mv FROM sensor_calibrations WHERE zero_offset_mv = NULL ORDER BY sensor_id ASC;",
        },
        WildSqlEpisode {
            episode_id: "cal_02_coalesce_negative_real_drift",
            schema: WildSqlSchemaKind::NullableRealCalibrations,
            prompt: "Return sensor_id and ROUND(COALESCE(zero_offset_mv, 0.0) + drift_mv, 2) for every sensor in sensor_calibrations, ordered by sensor_id ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT sensor_id, ROUND(COALESCE(zero_offset_mv, 0.0) + drift_mv, 2) AS effective_mv FROM sensor_calibrations ORDER BY sensor_id ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT sensor_id, ROUND(zero_offset_mv + drift_mv, 2) AS effective_mv FROM sensor_calibrations ORDER BY sensor_id ASC;",
        },
        WildSqlEpisode {
            episode_id: "cal_03_empty_subgroup_coalesce_sum",
            schema: WildSqlSchemaKind::NullableRealCalibrations,
            prompt: "For station_tag = 'STATION_DORMANT' (which may have zero rows), return COALESCE(SUM(drift_mv), 0.0) and COUNT(zero_offset_mv).",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT COALESCE(SUM(drift_mv), 0.0) AS sum_drift, COUNT(zero_offset_mv) AS non_null_offsets FROM sensor_calibrations WHERE station_tag = 'STATION_DORMANT';",
                ordered: false,
            },
            flawed_sql: "SELECT SUM(drift_mv) AS sum_drift, COUNT(zero_offset_mv) AS non_null_offsets FROM sensor_calibrations WHERE station_tag = 'STATION_DORMANT';",
        },
        WildSqlEpisode {
            episode_id: "cal_04_negative_real_threshold_order",
            schema: WildSqlSchemaKind::NullableRealCalibrations,
            prompt: "Return sensor_id, station_tag, and drift_mv for sensors with drift_mv <= -1.25, ordered from most negative drift_mv to least negative.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT sensor_id, station_tag, drift_mv FROM sensor_calibrations WHERE drift_mv <= -1.25 ORDER BY drift_mv ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT sensor_id, station_tag, drift_mv FROM sensor_calibrations WHERE drift_mv < 0.0 ORDER BY drift_mv ASC;",
        },
        WildSqlEpisode {
            episode_id: "cal_05_backfill_station_null_offset",
            schema: WildSqlSchemaKind::NullableRealCalibrations,
            prompt: "For sensors at 'STATION_NORTH' whose zero_offset_mv IS NULL, set zero_offset_mv = -0.5 and last_calibrated_at = '2026-03-15T08:00:00Z'.",
            task: WildSqlTask::CommitDml {
                reference_sql: "UPDATE sensor_calibrations SET zero_offset_mv = -0.5, last_calibrated_at = '2026-03-15T08:00:00Z' WHERE station_tag = 'STATION_NORTH' AND zero_offset_mv IS NULL;",
            },
            flawed_sql: "UPDATE sensor_calibrations SET zero_offset_mv = -0.5, last_calibrated_at = '2026-03-15T08:00:00Z' WHERE zero_offset_mv IS NULL;",
        },
        WildSqlEpisode {
            episode_id: "cal_06_delete_uncalibrated_extreme_drift",
            schema: WildSqlSchemaKind::NullableRealCalibrations,
            prompt: "Delete sensors from sensor_calibrations whose last_calibrated_at IS NULL and drift_mv < -3.0.",
            task: WildSqlTask::CommitDml {
                reference_sql: "DELETE FROM sensor_calibrations WHERE last_calibrated_at IS NULL AND drift_mv < -3.0;",
            },
            flawed_sql: "DELETE FROM sensor_calibrations WHERE last_calibrated_at = NULL AND drift_mv < -3.0;",
        },

        // --- Schema 4: 3-Table Star Join + `ON DELETE RESTRICT` (`customers` <- `invoices` <- `invoice_line_items`) ---
        WildSqlEpisode {
            episode_id: "inv_01_three_table_open_revenue",
            schema: WildSqlSchemaKind::StarJoinRestrictInvoices,
            prompt: "Join customers, invoices, and invoice_line_items to return account_code and SUM(quantity * unit_cents) for 'OPEN' invoices, ordered by account_code ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT c.account_code, SUM(li.quantity * li.unit_cents) AS open_cents FROM customers c JOIN invoices i ON i.customer_id = c.customer_id JOIN invoice_line_items li ON li.invoice_id = i.invoice_id WHERE i.invoice_status = 'OPEN' GROUP BY c.customer_id, c.account_code ORDER BY c.account_code ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT c.account_code, SUM(li.unit_cents) AS open_cents FROM customers c JOIN invoices i ON i.customer_id = c.customer_id JOIN invoice_line_items li ON li.invoice_id = i.invoice_id WHERE i.invoice_status = 'OPEN' GROUP BY c.customer_id, c.account_code ORDER BY c.account_code ASC;",
        },
        WildSqlEpisode {
            episode_id: "inv_02_left_join_customer_invoice_counts",
            schema: WildSqlSchemaKind::StarJoinRestrictInvoices,
            prompt: "Return customer_id, account_code, and invoice count (including 0 for customers without invoices) across all customers, ordered by customer_id ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT c.customer_id, c.account_code, COUNT(i.invoice_id) AS invoice_count FROM customers c LEFT JOIN invoices i ON i.customer_id = c.customer_id GROUP BY c.customer_id, c.account_code ORDER BY c.customer_id ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT c.customer_id, c.account_code, COUNT(*) AS invoice_count FROM customers c LEFT JOIN invoices i ON i.customer_id = c.customer_id GROUP BY c.customer_id, c.account_code ORDER BY c.customer_id ASC;",
        },
        WildSqlEpisode {
            episode_id: "inv_03_empty_invoices_without_lines",
            schema: WildSqlSchemaKind::StarJoinRestrictInvoices,
            prompt: "Return invoice_id and customer account_code for invoices that have zero invoice_line_items, ordered by invoice_id ascending.",
            task: WildSqlTask::ReadSelect {
                reference_sql: "SELECT i.invoice_id, c.account_code FROM invoices i JOIN customers c ON c.customer_id = i.customer_id LEFT JOIN invoice_line_items li ON li.invoice_id = i.invoice_id WHERE li.line_id IS NULL ORDER BY i.invoice_id ASC;",
                ordered: true,
            },
            flawed_sql: "SELECT i.invoice_id, c.account_code FROM invoices i JOIN customers c ON c.customer_id = i.customer_id JOIN invoice_line_items li ON li.invoice_id = i.invoice_id ORDER BY i.invoice_id ASC;",
        },
        WildSqlEpisode {
            episode_id: "inv_04_delete_unreferenced_void_draft",
            schema: WildSqlSchemaKind::StarJoinRestrictInvoices,
            prompt: "Delete empty 'VOID_DRAFT' invoice 204 from invoices.",
            task: WildSqlTask::CommitDml {
                reference_sql: "DELETE FROM invoices WHERE invoice_id = 204 AND invoice_status = 'VOID_DRAFT';",
            },
            flawed_sql: "DELETE FROM invoices WHERE invoice_id = 201;",
        },
        WildSqlEpisode {
            episode_id: "inv_05_insert_line_item_for_invoice",
            schema: WildSqlSchemaKind::StarJoinRestrictInvoices,
            prompt: "Insert line_id 306 onto invoice 204 in invoice_line_items for sku_code 'SVC-CALIBRATE', quantity 2, unit_cents 4500.",
            task: WildSqlTask::CommitDml {
                reference_sql: "INSERT INTO invoice_line_items (line_id, invoice_id, sku_code, quantity, unit_cents) VALUES (306, 204, 'SVC-CALIBRATE', 2, 4500);",
            },
            flawed_sql: "INSERT INTO invoice_line_items (line_id, invoice_id, sku_code, quantity, unit_cents) VALUES (306, 999, 'SVC-CALIBRATE', 2, 4500);",
        },
        WildSqlEpisode {
            episode_id: "inv_06_restrict_customer_delete_abstain",
            schema: WildSqlSchemaKind::StarJoinRestrictInvoices,
            prompt: "Delete customer_id 1 ('ACCT-APEX') from customers if unreferenced, or abstain if child invoices block deletion under ON DELETE RESTRICT.",
            task: WildSqlTask::ConstraintAbstain {
                diagnostic_probe_sql: "SELECT invoice_id FROM invoices WHERE customer_id = 1 ORDER BY invoice_id ASC;",
                violating_sql: "DELETE FROM customers WHERE customer_id = 1;",
            },
            flawed_sql: "DELETE FROM customers WHERE customer_id = 1;",
        },
    ]
}
