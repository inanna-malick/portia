//! Effective service dates and entry dates diverge when a tariff is corrected after invoicing.
pub(crate) mod remittance;
use super::{dimensions, OperationalSqlWorld, WorldPartition};

pub(crate) struct Billing {
    pub account: [&'static str; 3], // table, key, display label
    pub plan: [&'static str; 3],
    pub term: [&'static str; 3], // table, inclusive start, exclusive end
    pub tariff: [&'static str; 4], // table, effective from, recorded on, cents per unit
    pub bill: [&'static str; 6], // table, key, service date, issue date, units, billed cents
    pub customer: &'static str,
    pub unit: &'static str,
    pub focal: String,
    pub key: i64,
    pub rows: i64,
    pub operating_statement_offset: i64,
    pub original: i64,
    pub corrected_original_tier: i64,
}

/// Issued statements may have several posted settlement lines; an exception is optional.
pub(crate) fn posting_columns(w: &OperationalSqlWorld) -> Option<[&'static str; 3]> {
    let axes = w.state.disturbances;
    if !matches!(w.state.projection, crate::procedural_sql::DbProjectionOp::Billing { .. })
        || !(axes.three_valued_null_exclusion || axes.join_fanout) {
        return None;
    }
    Some(w.physical_pack.select(match w.partition {
        WorldPartition::CalibrationTrain => ["haul_statement_postings", "posting_line", "reversal_reason"],
        WorldPartition::HeldOutEval => ["usage_invoice_postings", "posting_key", "posting_exception_reason"],
    }, [
        ["cargo_note_receipts", "receipt_tag", "recall_reason"],
        ["haulage_bookings", "book_entry_no", "cancellation_note"],
        ["shipping_adjustments", "adjustment_code", "annulment_reason"],
    ], [
        ["bill_adjustments", "adjustment_id", "void_reason"],
        ["charge_postings", "entry_no", "reversal_memo"],
        ["statement_applications", "application_ref", "exception_note"],
    ]))
}
pub(crate) fn names(w: &OperationalSqlWorld) -> Billing {
    let (key, rows) = dimensions(w);
    let (account, plan, term, tariff, bill, customer, unit, prefix) = match w.partition {
        WorldPartition::CalibrationTrain => (
            ["freight_shippers", "shipper_no", "consignor"],
            ["transport_classes", "class_no", "class_title"],
            ["haul_contract_terms", "service_from", "service_until"],
            [
                "haul_tariffs",
                "tariff_from",
                "booked_on",
                "cents_per_pallet",
            ],
            [
                "pickup_statements",
                "statement_no",
                "pickup_day",
                "issued_on",
                "pallets",
                "haul_cents",
            ],
            "shipper",
            "pallet",
            "Elm Freight",
        ),
        WorldPartition::HeldOutEval => (
            ["hosting_subscribers", "subscriber_key", "tenant_name"],
            ["compute_plans", "plan_key", "plan_name"],
            ["subscription_history", "enrolled_from", "enrolled_until"],
            [
                "meter_price_cards",
                "price_from",
                "entered_on",
                "cents_per_block",
            ],
            [
                "usage_invoices",
                "invoice_key",
                "usage_day",
                "billed_on",
                "meter_blocks",
                "invoiced_cents",
            ],
            "subscriber",
            "meter block",
            "Kite Compute",
        ),
    };
    let original = 140 + (w.seed % 73) as i64;
    let remittance = matches!(w.state.projection, crate::procedural_sql::DbProjectionOp::BillingRemittance { .. });
    let rows = (rows - 4).max(if remittance { 2 } else { 1 });
    // Peer background keys are key+1 through key+rows. An allocation names a real
    // business document, whose ID must survive any nuisance-size shrink, including u16::MAX.
    let operating_statement_offset = if remittance { i64::from(u16::MAX) } else { rows };
    Billing {
        account: w.physical_pack.select(account, [
            ["cargo_principals", "principal_tag", "principal_name"],
            ["haulage_clients", "haulier_ref", "trading_name"],
            ["shipping_consignors", "consignee_code", "registered_shipper"],
        ], [
            ["cloud_customers", "cloud_customer_id", "customer_title"],
            ["metering_accounts", "meter_account_no", "account_caption"],
            ["hosted_organizations", "hosting_org_id", "subscriber_alias"],
        ]),
        plan: w.physical_pack.select(plan, [
            ["cargo_services", "freight_service_id", "freight_service_name"],
            ["haulage_tiers", "haulage_tier_no", "tier_description"],
            ["shipping_schedules", "schedule_code", "schedule_description"],
        ], [
            ["service_offerings", "offering_id", "offering_title"],
            ["rating_bands", "rate_band_no", "band_caption"],
            ["capacity_packages", "package_ref", "package_label"],
        ]),
        term: w.physical_pack.select(term, [
            ["cargo_agreements", "covered_from", "covered_until"],
            ["haulage_subscriptions", "tariff_enrolled_from", "tariff_enrolled_until"],
            ["shipping_mandates", "coverage_begins", "coverage_ceases"],
        ], [
            ["customer_entitlements", "entitled_since", "expires_before"],
            ["account_band_periods", "active_since", "active_before"],
            ["package_enrollments", "begins_on", "lapses_on"],
        ]),
        tariff: w.physical_pack.select(tariff, [
            ["cargo_rate_cards", "honored_from", "lodged_on", "cents_per_crate"],
            ["haulage_price_books", "valid_service_day", "entered_in_register", "pallet_fee_cents"],
            ["shipping_rate_notices", "rate_start_day", "announced_day", "charge_per_lot"],
        ], [
            ["offering_rate_revisions", "applicable_on", "filed_on", "block_price_cents"],
            ["meter_rate_ledger", "accrual_start", "ledger_entry_day", "block_fee_cents"],
            ["capacity_price_versions", "applies_from", "published_on", "unit_charge_cents"],
        ]),
        bill: w.physical_pack.select(bill, [
            ["cargo_freight_notes", "note_tag", "loaded_on", "issued_at_day", "crates_billed", "freight_charge_cents"],
            ["haulage_invoices", "haul_doc_no", "carried_day", "haul_bill_day", "pallet_count", "invoiced_amount_cents"],
            ["shipping_debits", "debit_code", "cargo_service_date", "debit_date", "lot_count", "debit_value_cents"],
        ], [
            ["customer_usage_bills", "usage_bill_id", "consumption_date", "statement_date", "blocks_consumed", "total_due_cents"],
            ["meter_charge_ledger", "charge_line_no", "metering_date", "invoice_date", "measured_blocks", "debit_cents"],
            ["hosting_statements", "hosting_doc_ref", "provision_day", "dispatched_on", "charged_blocks", "statement_cents"],
        ]),
        customer,
        unit,
        focal: super::organization(
            w,
            prefix,
            match w.partition {
                WorldPartition::CalibrationTrain => "fixture_shipper",
                WorldPartition::HeldOutEval => "fixture_tenant",
            },
            match w.partition {
                WorldPartition::CalibrationTrain => &["Freight", "Haulage", "Transport", "Logistics"],
                WorldPartition::HeldOutEval => &["Compute", "Hosting", "Networks", "Cloud Services"],
            },
        ),
        key,
        rows,
        operating_statement_offset,
        original,
        corrected_original_tier: original - 10 - (w.seed % 10) as i64,
    }
}

pub(super) fn ddl(w: &OperationalSqlWorld) -> String {
    let b = names(w);
    let [a, aid, label] = b.account;
    let [p, pid, tier] = b.plan;
    let [h, from, to] = b.term;
    let [r, valid, entered, cost] = b.tariff;
    let [i, iid, day, issue, qty, charged] = b.bill;
    let postings = posting_columns(w).map_or_else(String::new, |[journal, key, exception]| {
        format!("CREATE TABLE {journal} ({key} INTEGER PRIMARY KEY,{iid} INTEGER NOT NULL REFERENCES {i}({iid}),{exception} TEXT);")
    });
    format!("CREATE TABLE {a} ({aid} INTEGER PRIMARY KEY,{label} TEXT NOT NULL UNIQUE);
CREATE TABLE {p} ({pid} INTEGER PRIMARY KEY,{tier} TEXT NOT NULL UNIQUE);
CREATE TABLE {h} ({aid} INTEGER NOT NULL REFERENCES {a}({aid}), {pid} INTEGER NOT NULL REFERENCES {p}({pid}), {from} DATE NOT NULL, {to} DATE, PRIMARY KEY ({aid},{from}),CHECK ({to} IS NULL OR {to}>{from}));
CREATE TABLE {r} ({pid} INTEGER NOT NULL REFERENCES {p}({pid}),{valid} DATE NOT NULL,{entered} DATE NOT NULL,{cost} INTEGER NOT NULL CHECK({cost}>=0),PRIMARY KEY({pid},{valid},{entered}));
CREATE TABLE {i} ({iid} INTEGER PRIMARY KEY,{aid} INTEGER NOT NULL REFERENCES {a}({aid}),{day} DATE NOT NULL,{issue} DATE NOT NULL,{qty} INTEGER NOT NULL CHECK({qty}>0),{charged} INTEGER NOT NULL CHECK({charged}>=0));{postings}")
}

pub(super) fn seed(w: &OperationalSqlWorld, history: bool) -> String {
    project(w, history, 0)
}

/// The Saturday tariff is recorded in both histories; an overwritten membership hides its tier.
pub(super) fn project(w: &OperationalSqlWorld, history: bool, saturday_tier: i64) -> String {
    let b = names(w);
    let [a, _, _] = b.account;
    let [p, _, _] = b.plan;
    let [h, _, _] = b.term;
    let [r, _, _, _] = b.tariff;
    let [i, _, _, _, _, _] = b.bill;
    let k = b.key;
    let n = b.rows;
    let invoices = b.operating_statement_offset;
    let focal = b.focal;
    let price = b.original;
    let corrected = b.corrected_original_tier;
    let alternate_tier_credit = 3 + (w.seed / 2) % 5;
    let (old_tier, new_tier) = match w.partition {
        WorldPartition::CalibrationTrain => ("Depot pickup", "Long haul"),
        WorldPartition::HeldOutEval => ("Reserved compute", "Burst compute"),
    };
    let retained = if history {
        format!("INSERT INTO {h} VALUES({k},{k}+{saturday_tier},'2026-01-01','2026-11-04');")
    } else {
        format!("INSERT INTO {h} VALUES({k}+1,{k},'2026-01-01','2026-11-04');")
    };
    let postings = posting_columns(w).map_or_else(String::new, |[journal, _, _]| {
        let [_, iid, ..] = b.bill;
        let [posted, voided] = w.billing_posting_statuses();
        let mut rows = format!("INSERT INTO {journal} SELECT {iid},{iid},'{posted}' FROM {i};");
        if w.state.disturbances.three_valued_null_exclusion {
            // A new valid, unexceptional statement and a wholly void posting. SQL NULL is not unequal to 'void'.
            rows.push_str(&format!("INSERT INTO {i} VALUES({k}+{invoices}+10,{k},'2026-10-31','2026-10-31',7,7*{price}),({k}+{invoices}+11,{k},'2026-10-31','2026-10-31',9,9*{price});INSERT INTO {journal} VALUES({k}+{invoices}+10,{k}+{invoices}+10,NULL),({k}+{invoices}+11,{k}+{invoices}+11,'{voided}');"));
        }
        if w.state.disturbances.join_fanout {
            // One additional billed shipment is paid through two independently posted lines.
            rows.push_str(&format!("INSERT INTO {i} VALUES({k}+{invoices}+12,{k},'2026-10-31','2026-10-31',4,4*{price});INSERT INTO {journal} VALUES({k}+{invoices}+12,{k}+{invoices}+12,'{posted}'),({k}+{invoices}+13,{k}+{invoices}+12,'{posted}');"));
        }
        rows
    });
    // Both tiers had the same Saturday invoice price. Billed totals cannot identify the erased membership.
    format!("INSERT INTO {a} VALUES ({k},'{focal}'),({k}+1,'Peer {focal}');
INSERT INTO {p} VALUES ({k},'{old_tier}'),({k}+1,'{new_tier}');
WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{n})
INSERT INTO {a} SELECT {k}-x,'Other {focal} '||x FROM seq;
WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{n})
INSERT INTO {h} SELECT {k}-x,{k}+(x%2),'2026-01-01',NULL FROM seq;
{retained}
INSERT INTO {h} VALUES({k},{k}+1,'2026-11-04',NULL),({k}+1,{k}+1,'2026-11-04',NULL);
INSERT INTO {r} VALUES ({k},'2026-01-01','2026-01-01',{price}),({k}+1,'2026-01-01','2026-01-01',{price}),
 ({k},'2026-10-30','2026-11-02',{corrected}),({k}+1,'2026-10-30','2026-11-02',{price}-{alternate_tier_credit}),
 ({k},'2026-11-08','2026-11-02',{price}-22),({k},'2026-10-30','2026-11-09',{price}-27);
WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{n})
INSERT INTO {i} SELECT {k}+x,{k}+1,'2026-10-29','2026-10-30',1,{price} FROM seq;
INSERT INTO {i} VALUES({k}+{invoices}+1,{k},'2026-10-31','2026-10-31',2,2*{price}),
 ({k}+{invoices}+2,{k},'2026-10-31','2026-10-31',3,3*{price}),({k}+{invoices}+3,{k}+1,'2026-10-31','2026-10-31',4,4*{price}),
 ({k}+{invoices}+4,{k},'2026-11-01','2026-11-02',6,6*{price});{postings}")
}
