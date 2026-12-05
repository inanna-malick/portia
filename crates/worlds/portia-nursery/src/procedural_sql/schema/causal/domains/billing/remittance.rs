//! Posted remittances match customer statements through real foreign keys.
use super::{names, Billing, OperationalSqlWorld, WorldPartition};
use crate::procedural_sql::{query_sqlite_relation, RemittanceAllocation};
use anyhow::{ensure, Result};
use portia_sql::{SqlScalar, SqlxMultiDbBackend};
use std::fmt::Write;

pub(crate) struct Allocations {
    pub ledger: &'static str,
    pub entry: &'static str,
    pub reference_column: &'static str,
    pub status_column: &'static str,
    pub statuses: [&'static str; 2],
    pub reference: i64,
    pub billing: Billing,
}

impl Allocations {
    pub(crate) fn new(world: &OperationalSqlWorld) -> Self {
        let billing = names(world);
        let (ledger, entry, reference_column, status_column, statuses) = world.physical_pack.select(
            match world.partition {
                WorldPartition::CalibrationTrain => (
                    "haul_payment_applications",
                    "haul_payment_line",
                    "carrier_remittance",
                    "application_state",
                    ["cleared", "disputed_hold"],
                ),
                WorldPartition::HeldOutEval => (
                    "subscription_settlements",
                    "allocation_key",
                    "bank_advice_number",
                    "settlement_flag",
                    ["released", "compliance_lock"],
                ),
            },
            [
                (
                    "cargo_note_allocations",
                    "allocation_tag",
                    "cargo_payment_reference",
                    "clearance_state",
                    ["cleared", "tariff_hold"],
                ),
                (
                    "haulage_payment_lines",
                    "payment_item_no",
                    "carrier_advice_no",
                    "posting_disposition",
                    ["cleared", "audit_hold"],
                ),
                (
                    "shipping_cash_receipts",
                    "cash_receipt_code",
                    "payment_notice_code",
                    "application_status",
                    ["cleared", "claim_hold"],
                ),
            ],
            [
                (
                    "customer_remittances",
                    "remittance_id",
                    "payment_reference",
                    "clearance_flag",
                    ["released", "review_lock"],
                ),
                (
                    "meter_payment_allocations",
                    "payment_line_no",
                    "bank_transfer_no",
                    "settlement_status",
                    ["released", "dispute_lock"],
                ),
                (
                    "hosting_receipt_applications",
                    "receipt_application_ref",
                    "deposit_advice_ref",
                    "release_state",
                    ["released", "holdback_lock"],
                ),
            ],
        );
        Self {
            ledger,
            entry,
            reference_column,
            status_column,
            statuses,
            reference: 100_000 + (world.seed % 800_000) as i64,
            billing,
        }
    }

    pub(crate) fn candidates(&self) -> String {
        let [accounts, customer, name] = self.billing.account;
        let [bills, statement, ..] = self.billing.bill;
        let Self {
            ledger,
            reference_column,
            status_column,
            reference,
            ..
        } = self;
        format!(
            "SELECT {bills}.{statement},{ledger}.{status_column} FROM {accounts} JOIN {bills} ON {accounts}.{customer}={bills}.{customer} JOIN {ledger} ON {ledger}.{statement}={bills}.{statement} WHERE {accounts}.{name}='{}' AND {ledger}.{reference_column}={reference} ORDER BY {bills}.{statement};",
            self.billing.focal
        )
    }

    pub(crate) fn statement(&self, offset: i64) -> i64 {
        self.billing.key + self.billing.operating_statement_offset + offset
    }
}

pub(crate) fn ddl(world: &OperationalSqlWorld) -> String {
    let a = Allocations::new(world);
    let [bills, statement, ..] = a.billing.bill;
    let Allocations {
        ledger,
        entry,
        reference_column,
        status_column,
        ..
    } = a;
    format!(
        "{}\nCREATE TABLE {ledger} ({entry} INTEGER PRIMARY KEY, {reference_column} INTEGER NOT NULL, {statement} INTEGER NOT NULL REFERENCES {bills}({statement}) ON DELETE RESTRICT, {status_column} TEXT NOT NULL, UNIQUE ({reference_column},{statement}));",
        super::ddl(world)
    )
}

pub(crate) fn seed(world: &OperationalSqlWorld, allocation: RemittanceAllocation) -> String {
    let a = Allocations::new(world);
    let k = a.billing.key;
    let n = a.billing.rows;
    let Allocations {
        ledger,
        reference,
        statuses: [cleared, blocked],
        ..
    } = a;
    let other = reference + 1;
    let mut out = super::seed(world, true);
    // Keep every column's contents, distinct values, min/max bounds, and cardinalities fixed
    // across all four allocations; only the pairing of reference and status on the last six rows changes.
    let background = (n - 2).max(1);
    writeln!(
        out,
        "WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{background}) INSERT INTO {ledger} SELECT {k}+x,{reference}+10+x,{k}+x,'{cleared}' FROM seq;"
    )
    .unwrap();
    let ledger_pairs = [
        (a.statement(1), a.statement(3)),
        (a.statement(2), k + 1),
        (a.statement(4), k + 2),
    ];
    let tail_assignments: [(i64, &str, i64, &str); 3] = match allocation {
        RemittanceAllocation::PeerOnly => [
            (other, cleared, reference, blocked),
            (other, cleared, reference, cleared),
            (other, cleared, reference, cleared),
        ],
        RemittanceAllocation::OneCustomerStatement => [
            (reference, cleared, other, blocked),
            (other, cleared, reference, cleared),
            (other, cleared, reference, cleared),
        ],
        RemittanceAllocation::SeveralCustomerStatements => [
            (reference, cleared, other, blocked),
            (reference, cleared, other, cleared),
            (reference, cleared, other, cleared),
        ],
        RemittanceAllocation::BlockedCustomerStatement => [
            (reference, blocked, other, cleared),
            (other, cleared, reference, cleared),
            (other, cleared, reference, cleared),
        ],
    };
    for (j, ((focal, peer), (left_ref, left_status, right_ref, right_status))) in
        ledger_pairs.into_iter().zip(tail_assignments).enumerate()
    {
        let line = k + n + 2 * j as i64 + 1;
        writeln!(
            out,
            "INSERT INTO {ledger} VALUES ({line},{left_ref},{focal},'{left_status}'),({line}+1,{right_ref},{peer},'{right_status}');"
        )
        .unwrap();
    }
    out
}

pub(crate) fn verify(
    world: &OperationalSqlWorld,
    db: &SqlxMultiDbBackend,
    allocation: RemittanceAllocation,
) -> Result<()> {
    let a = Allocations::new(world);
    let [cleared, blocked] = a.statuses;
    let expected: Vec<(i64, &str)> = match allocation {
        RemittanceAllocation::PeerOnly => vec![],
        RemittanceAllocation::OneCustomerStatement => vec![(a.statement(1), cleared)],
        RemittanceAllocation::SeveralCustomerStatements => vec![
            (a.statement(1), cleared),
            (a.statement(2), cleared),
            (a.statement(4), cleared),
        ],
        RemittanceAllocation::BlockedCustomerStatement => vec![(a.statement(1), blocked)],
    };
    let rows = query_sqlite_relation(db, &a.candidates())?.rows;
    ensure!(
        rows == expected
            .into_iter()
            .map(|(n, st)| vec![SqlScalar::Int(n), SqlScalar::Text(st.to_owned())])
            .collect::<Vec<_>>(),
        "remittance allocation disagrees with the owning customer's statement list"
    );
    Ok(())
}
