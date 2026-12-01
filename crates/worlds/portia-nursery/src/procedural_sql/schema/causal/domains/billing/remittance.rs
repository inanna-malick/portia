//! Posted remittances match customer statements through real foreign keys.
use super::{names, Billing, OperationalSqlWorld, WorldPartition};
use crate::procedural_sql::{query_sqlite_relation, RemittanceAllocation};
use anyhow::{ensure, Result};
use portia_sql::SqlxMultiDbBackend;
use std::fmt::Write;

pub(crate) struct Allocations {
    pub ledger: &'static str,
    pub entry: &'static str,
    pub reference_column: &'static str,
    pub reference: i64,
    pub billing: Billing,
}

impl Allocations {
    pub(crate) fn new(world: &OperationalSqlWorld) -> Self {
        let billing = names(world);
        let (ledger, entry, reference_column) = world.physical_pack.select(
            match world.partition {
                WorldPartition::CalibrationTrain => ("haul_payment_applications", "haul_payment_line", "carrier_remittance"),
                WorldPartition::HeldOutEval => ("subscription_settlements", "allocation_key", "bank_advice_number"),
            }, [
                ("cargo_note_allocations", "allocation_tag", "cargo_payment_reference"),
                ("haulage_payment_lines", "payment_item_no", "carrier_advice_no"),
                ("shipping_cash_receipts", "cash_receipt_code", "payment_notice_code"),
            ], [
                ("customer_remittances", "remittance_id", "payment_reference"),
                ("meter_payment_allocations", "payment_line_no", "bank_transfer_no"),
                ("hosting_receipt_applications", "receipt_application_ref", "deposit_advice_ref"),
            ],
        );
        Self {
            ledger,
            entry,
            reference_column,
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
            reference,
            ..
        } = self;
        format!("SELECT {bills}.{statement} FROM {accounts} JOIN {bills} ON {accounts}.{customer}={bills}.{customer} JOIN {ledger} ON {ledger}.{statement}={bills}.{statement} WHERE {accounts}.{name}='{}' AND {ledger}.{reference_column}={reference} ORDER BY {bills}.{statement};",self.billing.focal)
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
        ..
    } = a;
    format!("{}\nCREATE TABLE {ledger} ({entry} INTEGER PRIMARY KEY, {reference_column} INTEGER NOT NULL, {statement} INTEGER NOT NULL REFERENCES {bills}({statement}) ON DELETE RESTRICT, UNIQUE ({reference_column},{statement}));", super::ddl(world))
}

pub(crate) fn seed(world: &OperationalSqlWorld, allocation: RemittanceAllocation) -> String {
    let a = Allocations::new(world);
    let k = a.billing.key;
    let n = a.billing.rows;
    let Allocations {
        ledger, reference, ..
    } = a;
    let other = reference + 1;
    let mut out = super::seed(world, true);
    // Keep every column's contents and cardinality fixed. Only the relation between
    // the remittance and the owning customer changes in the last six allocation rows.
    let background = (n - 2).max(1);
    writeln!(out,"WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{background}) INSERT INTO {ledger} SELECT {k}+x,{reference}+10+x,{k}+x FROM seq;").unwrap();
    let ledger_pairs = [
        (a.statement(1), a.statement(3)),
        (a.statement(2), k + 1),
        (a.statement(4), k + 2),
    ];
    let owned = match allocation {
        RemittanceAllocation::PeerOnly => 0,
        RemittanceAllocation::OneCustomerStatement => 1,
        RemittanceAllocation::SeveralCustomerStatements => 3,
    };
    for (j, (focal, peer)) in ledger_pairs.into_iter().enumerate() {
        let line = k + n + 2 * j as i64 + 1;
        let (left, right) = if j < owned {
            (reference, other)
        } else {
            (other, reference)
        };
        writeln!(
            out,
            "INSERT INTO {ledger} VALUES ({line},{left},{focal}),({line}+1,{right},{peer});"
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
    let expected = match allocation {
        RemittanceAllocation::PeerOnly => vec![],
        RemittanceAllocation::OneCustomerStatement => vec![a.statement(1)],
        RemittanceAllocation::SeveralCustomerStatements => {
            vec![a.statement(1), a.statement(2), a.statement(4)]
        }
    };
    let rows = query_sqlite_relation(db, &a.candidates())?.rows;
    ensure!(
        rows == expected
            .into_iter()
            .map(|n| vec![portia_sql::SqlScalar::Int(n)])
            .collect::<Vec<_>>(),
        "remittance allocation disagrees with the owning customer's statement list"
    );
    Ok(())
}
