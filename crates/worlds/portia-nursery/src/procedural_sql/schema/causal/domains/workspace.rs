//! Explicit approval and a receivables guard protect account retirement during a callback migration.
use super::{dimensions, OperationalSqlWorld, WorldPartition};
use crate::procedural_sql::{DbProjectionOp, StatementRecipientStorage};
pub(crate) struct Workspace {
    pub account: [&'static str; 6],
    pub seat: [&'static str; 3],
    pub hook: [&'static str; 5],
    pub bill: [&'static str; 4],
    pub statement_recipient: &'static str,
    pub name: String,
    pub customer: &'static str,
    pub endpoint: &'static str,
    pub prod: &'static str,
    pub stage: &'static str,
    pub key: i64,
    pub rows: i64,
    pub balance: i64,
    pub live_seats: i64,
    pub cached_seats: i64,
}
impl Workspace {
    pub(crate) fn migration_adjustment(w: &OperationalSqlWorld) -> i64 {
        if matches!(w.state.projection, DbProjectionOp::Workspace {open_invoice: true, ..}) && w.state.disturbances.between_turn_drift { 57 } else { 0 }
    }
    pub(crate) fn balance_after_migration(&self, w: &OperationalSqlWorld) -> i64 { self.balance + Self::migration_adjustment(w) }
    pub(crate) fn blocking_bill(&self) -> i64 { self.key + self.rows + 1 }
}
pub(crate) fn names(w: &OperationalSqlWorld) -> Workspace {
    let (key, rows) = dimensions(w);
    let (account, seat, hook, bill, prefix, customer, endpoint, prod, stage) = match w.partition {
        WorldPartition::CalibrationTrain => (
            [
                "studio_teams",
                "team_no",
                "studio_name",
                "licensed_seats",
                "legacy_notification_uri",
                "retired_on",
            ],
            ["editor_licenses", "license_no", "returned_on"],
            [
                "studio_receivers",
                "receiver_no",
                "receiver_stage",
                "accepting",
                "recent_failures",
            ],
            [
                "licensing_statements",
                "debt_no",
                "outstanding_cents",
                "settlement_day",
            ],
            "Pine Studio",
            "studio",
            "notification receiver",
            "live",
            "rehearsal",
        ),
        WorldPartition::HeldOutEval => (
            [
                "client_workspaces",
                "workspace_key",
                "workspace_slug",
                "cached_seats",
                "old_callback_url",
                "archived_on",
            ],
            ["seat_memberships", "membership_key", "revoked_at"],
            [
                "webhook_endpoints",
                "endpoint_key",
                "environment",
                "enabled",
                "failure_streak",
            ],
            [
                "account_invoices",
                "receivable_key",
                "balance_cents",
                "paid_at",
            ],
            "Wren Labs",
            "workspace",
            "webhook",
            "production",
            "staging",
        ),
    };
    let live_seats = 4 + (w.seed.rotate_right(7) % 6) as i64;
    let drift = 1 + (w.seed.rotate_left(17) % 3) as i64;
    Workspace {
        account: w.physical_pack.select(account, [
            ["editing_companies", "company_tag", "company_caption", "seats_budgeted", "outdated_target", "disabled_date"],
            ["broadcast_houses", "house_ref", "production_label", "expected_licenses", "retired_receiver", "archived_date"],
            ["screen_collectives", "collective_code", "collective_name", "roster_estimate", "superseded_uri", "wound_up_on"],
        ], [
            ["workspace_directory", "directory_id", "client_handle", "recorded_seat_count", "retired_hook_uri", "deactivated_day"],
            ["tenant_portfolio", "tenant_no", "tenant_handle", "booked_licenses", "former_callback_address", "closed_on"],
            ["organization_spaces", "space_ref", "space_alias", "seat_count_hint", "obsolete_notify_url", "sunset_date"],
        ]),
        seat: w.physical_pack.select(seat, [
            ["cutting_room_permits", "cut_permit_id", "permit_return_day"],
            ["broadcast_permissions", "operator_pass", "expired_day"],
            ["production_badges", "badge_code", "surrendered_at"],
        ], [
            ["directory_entitlements", "entitlement_id", "released_day"],
            ["tenant_seat_ledger", "seat_line_no", "surrendered_day"],
            ["space_seat_grants", "grant_ref", "rescinded_on"],
        ]),
        hook: w.physical_pack.select(hook, [
            ["edit_notifications", "listener_tag", "studio_stage", "listening", "retry_streak"],
            ["broadcast_subscriptions", "uplink_no", "signal_environment", "enabled_signal", "successive_misses"],
            ["production_feeds", "feed_code", "feed_tier", "receiving_frames", "error_run"],
        ], [
            ["directory_callbacks", "callback_id", "deployment_stage", "receives_events", "consecutive_errors"],
            ["tenant_webhook_routes", "hook_route_no", "runtime_tier", "subscription_active", "successive_faults"],
            ["space_event_sinks", "sink_ref", "service_stage", "delivery_active", "failed_deliveries"],
        ]),
        bill: w.physical_pack.select(bill, [
            ["editing_dues", "dues_tag", "arrears_cents", "remitted_date"],
            ["broadcast_invoices", "royalty_no", "outstanding_fee_cents", "clearance_date"],
            ["production_arrears", "balance_code", "payable_cents", "reconciliation_day"],
        ], [
            ["directory_receivables", "receivable_id", "unpaid_amount_cents", "settled_day"],
            ["tenant_billing_ledger", "bill_line_no", "amount_open_cents", "collected_date"],
            ["space_billing_docs", "document_ref", "residual_cents", "payment_day"],
        ]),
        statement_recipient: w.physical_pack.select(
            match w.partition { WorldPartition::CalibrationTrain => "statement_addressee", WorldPartition::HeldOutEval => "invoice_recipient" },
            ["editing_payee", "invoice_holder", "billed_collective"],
            ["billing_addressee", "debtor_caption", "recipient_ref"],
        ),
        name: super::organization(
            w,
            prefix,
            match w.partition {
                WorldPartition::CalibrationTrain => "fixture_studio",
                WorldPartition::HeldOutEval => "fixture_workspace",
            },
            match w.partition {
                WorldPartition::CalibrationTrain => &["Studio", "Animation", "Pictures", "Edit House"],
                WorldPartition::HeldOutEval => &["Labs", "Research", "Systems", "Engineering"],
            },
        ),
        customer,
        endpoint,
        prod,
        stage,
        key,
        rows: (rows - 5).max(1),
        live_seats,
        cached_seats: if w.seed & 1 == 0 { live_seats - drift } else { live_seats + drift },
        balance: 300 + (w.seed % 7500) as i64,
    }
}
pub(in super::super) fn guard(b: &Workspace) -> super::super::trigger::UpdateGuard {
    let [t, id, _, _, _, arch] = b.account;
    let [i, _, amount, paid] = b.bill;
    super::super::trigger::UpdateGuard {
        name: format!("guard_{arch}"),
        table: t,
        column: arch,
        predicate: format!("NEW.{arch} IS NOT NULL AND EXISTS (SELECT 1 FROM {i} WHERE {id}=NEW.{id} AND {amount}>0 AND {paid} IS NULL)"),
        message: "outstanding receivable",
    }
}

pub(super) fn ddl(w: &OperationalSqlWorld) -> String {
    let b = names(w);
    let [t, id, name, cache, legacy, arch] = b.account;
    let [s, sid, revoked] = b.seat;
    let [h, hid, env, on, fail] = b.hook;
    let [i, iid, amount, paid] = b.bill;
    // Catalog previews disclose names and keys. The declaration and its sample values
    // disclose whether the statement stores an issued name or its account-directory key.
    let recipient = b.statement_recipient;
    let column = match w.state.projection {
        DbProjectionOp::WorkspaceDirectory { statement_recipient: StatementRecipientStorage::OnStatement } =>
            format!(",{recipient} TEXT"),
        DbProjectionOp::WorkspaceDirectory { statement_recipient: StatementRecipientStorage::InAccountDirectory } =>
            format!(",{recipient} INTEGER CHECK({recipient}={id})"),
        _ => String::new(),
    };
    let guard = guard(&b).sqlite_sql();
    format!("CREATE TABLE {t} ({id} INTEGER PRIMARY KEY,{name} TEXT UNIQUE NOT NULL,{cache} INTEGER NOT NULL CHECK({cache}>=0),{legacy} TEXT,{arch} DATE);
CREATE TABLE {s} ({sid} INTEGER PRIMARY KEY,{id} INTEGER NOT NULL REFERENCES {t}({id}),{revoked} DATE);
CREATE TABLE {h} ({hid} INTEGER PRIMARY KEY,{id} INTEGER NOT NULL REFERENCES {t}({id}),{env} TEXT NOT NULL,{on} INTEGER NOT NULL CHECK({on} IN(0,1)),{fail} INTEGER NOT NULL CHECK({fail}>=0),UNIQUE({id},{env}));
CREATE TABLE {i} ({iid} INTEGER PRIMARY KEY,{id} INTEGER NOT NULL REFERENCES {t}({id}),{amount} INTEGER NOT NULL CHECK({amount}>=0),{paid} DATE{column});
{guard}")
}
pub(super) fn seed(w: &OperationalSqlWorld, open: bool) -> String {
    let b = names(w);
    let [t, id, label, _, _, _] = b.account;
    let [s, _, _] = b.seat;
    let [h, _, _, _, _] = b.hook;
    let [i, iid, amount, paid_day] = b.bill;
    let k = b.key;
    let n = b.rows;
    let live = b.live_seats;
    let cache = b.cached_seats;
    let name = b.name;
    let prod = b.prod;
    let stage = b.stage;
    let balance = if open { b.balance } else { 0 };
    let other_balance = if open { 0 } else { b.balance };
    let other_paid = if open { "'2026-10-31'" } else { "NULL" };
    let paid = if open { "NULL" } else { "'2026-10-31'" };
    let recipient = b.statement_recipient;
    let fill = match w.state.projection {
        DbProjectionOp::WorkspaceDirectory { statement_recipient: StatementRecipientStorage::OnStatement } =>
            format!("UPDATE {i} SET {recipient}=(SELECT {label} FROM {t} WHERE {t}.{id}={i}.{id}) || ' Accounts Payable';"),
        DbProjectionOp::WorkspaceDirectory { statement_recipient: StatementRecipientStorage::InAccountDirectory } =>
            format!("UPDATE {i} SET {recipient}={id};"),
        _ => String::new(),
    };
    format!("INSERT INTO {t} VALUES({k},'{name}',{cache},'https://tenant-{k}.invalid/notify',NULL),({k}+1,'Peer {name}',2,'https://peer-{k}.invalid/notify',NULL);
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{live}) INSERT INTO {s} SELECT {k}+x,{k},NULL FROM seq;
INSERT INTO {s} VALUES({k}+{live}+1,{k},'2026-10-30'),({k}+{live}+2,{k}+1,NULL),({k}+{live}+3,{k}+1,NULL);
INSERT INTO {h} VALUES({k},{k},'{prod}',0,0),({k}+1,{k},'{stage}',1,0),({k}+2,{k}+1,'{prod}',1,14);
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{n}) INSERT INTO {i} ({iid},{id},{amount},{paid_day}) SELECT {k}+x,{k}+1,0,'2026-10-28' FROM seq;
INSERT INTO {i} ({iid},{id},{amount},{paid_day}) VALUES({k}+{n}+1,{k},{balance},{paid}),({k}+{n}+2,{k},0,NULL),({k}+{n}+3,{k}+1,900,NULL),({k}+{n}+4,{k},0,'2026-10-30'),({k}+{n}+5,{k}+1,{other_balance},{other_paid});\n{fill}")
}
