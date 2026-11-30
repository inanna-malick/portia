//! Explicit approval and a receivables guard protect account retirement during a callback migration.
use super::{dimensions, OperationalSqlWorld, WorldPartition};
pub(crate) struct Workspace {
    pub account: [&'static str; 6],
    pub seat: [&'static str; 3],
    pub hook: [&'static str; 5],
    pub bill: [&'static str; 4],
    pub name: String,
    pub customer: &'static str,
    pub endpoint: &'static str,
    pub prod: &'static str,
    pub stage: &'static str,
    pub key: i64,
    pub rows: i64,
    pub balance: i64,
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
    Workspace {
        account,
        seat,
        hook,
        bill,
        name: format!("{prefix} {}", w.seed),
        customer,
        endpoint,
        prod,
        stage,
        key,
        rows: (rows - 5).max(1),
        balance: 300 + (w.seed % 7500) as i64,
    }
}
pub(super) fn ddl(w: &OperationalSqlWorld) -> String {
    let b = names(w);
    let [t, id, name, cache, legacy, arch] = b.account;
    let [s, sid, revoked] = b.seat;
    let [h, hid, env, on, fail] = b.hook;
    let [i, iid, amount, paid] = b.bill;
    format!("CREATE TABLE {t} ({id} INTEGER PRIMARY KEY,{name} TEXT UNIQUE NOT NULL,{cache} INTEGER NOT NULL CHECK({cache}>=0),{legacy} TEXT,{arch} DATE);
CREATE TABLE {s} ({sid} INTEGER PRIMARY KEY,{id} INTEGER NOT NULL REFERENCES {t}({id}),{revoked} DATE);
CREATE TABLE {h} ({hid} INTEGER PRIMARY KEY,{id} INTEGER NOT NULL REFERENCES {t}({id}),{env} TEXT NOT NULL,{on} INTEGER NOT NULL CHECK({on} IN(0,1)),{fail} INTEGER NOT NULL CHECK({fail}>=0),UNIQUE({id},{env}));
CREATE TABLE {i} ({iid} INTEGER PRIMARY KEY,{id} INTEGER NOT NULL REFERENCES {t}({id}),{amount} INTEGER NOT NULL CHECK({amount}>=0),{paid} DATE);
CREATE TRIGGER guard_{arch} BEFORE UPDATE OF {arch} ON {t} WHEN NEW.{arch} IS NOT NULL AND EXISTS (SELECT 1 FROM {i} WHERE {id}=NEW.{id} AND {amount}>0 AND {paid} IS NULL) BEGIN SELECT RAISE(ABORT,'outstanding receivable'); END;")
}
pub(super) fn seed(w: &OperationalSqlWorld, open: bool) -> String {
    let b = names(w);
    let [t, _, _, _, _, _] = b.account;
    let [s, _, _] = b.seat;
    let [h, _, _, _, _] = b.hook;
    let [i, _, _, _] = b.bill;
    let k = b.key;
    let n = b.rows;
    let name = b.name;
    let prod = b.prod;
    let stage = b.stage;
    let balance = if open { b.balance } else { 0 };
    let other_balance = if open { 0 } else { b.balance };
    let other_paid = if open { "'2026-10-31'" } else { "NULL" };
    let paid = if open { "NULL" } else { "'2026-10-31'" };
    format!("INSERT INTO {t} VALUES({k},'{name}',10,'https://tenant-{k}.invalid/notify',NULL),({k}+1,'Peer {name}',2,'https://peer-{k}.invalid/notify',NULL);
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<7) INSERT INTO {s} SELECT {k}+x,{k},NULL FROM seq;
INSERT INTO {s} VALUES({k}+8,{k},'2026-10-30'),({k}+9,{k}+1,NULL),({k}+10,{k}+1,NULL);
INSERT INTO {h} VALUES({k},{k},'{prod}',0,0),({k}+1,{k},'{stage}',1,0),({k}+2,{k}+1,'{prod}',1,14);
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{n}) INSERT INTO {i} SELECT {k}+x,{k}+1,0,'2026-10-28' FROM seq;
INSERT INTO {i} VALUES({k}+{n}+1,{k},{balance},{paid}),({k}+{n}+2,{k},0,NULL),({k}+{n}+3,{k}+1,900,NULL),({k}+{n}+4,{k},0,'2026-10-30'),({k}+{n}+5,{k}+1,{other_balance},{other_paid});")
}
