//! The same authored predicate guards a single-column update in either backend.
use super::super::OperationalSqlWorld;
use super::{domains, tracers, DbProjectionOp};

pub(super) struct UpdateGuard {
    pub name: String,
    pub table: &'static str,
    pub column: &'static str,
    pub predicate: String,
    pub message: &'static str,
}

impl UpdateGuard {
    pub(super) fn sqlite_sql(&self) -> String {
        let Self { name, table, column, predicate, message } = self;
        format!("CREATE TRIGGER {name} BEFORE UPDATE OF {column} ON {table} WHEN {predicate} BEGIN SELECT RAISE(ABORT,'{message}'); END;")
    }

    fn postgres_sql(&self) -> String {
        let Self { name, table, column, predicate, message } = self;
        format!("CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $guard$
BEGIN
    IF {predicate} THEN
        RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = '{message}';
    END IF;
    RETURN NEW;
END;
$guard$;
CREATE TRIGGER {name} BEFORE UPDATE OF {column} ON {table} FOR EACH ROW EXECUTE FUNCTION {name}();")
    }
}

pub(crate) fn postgres_triggers(world: &OperationalSqlWorld) -> String {
    match world.state.projection {
        DbProjectionOp::Rollup { .. } => domains::rollup::guard(&domains::rollup::names(world)).postgres_sql(),
        DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => {
            domains::workspace::guard(&domains::workspace::names(world)).postgres_sql()
        }
        DbProjectionOp::Receiving { .. } => tracers::receiving_postgres_triggers(world),
        DbProjectionOp::Transfer { .. } | DbProjectionOp::Dispatch { .. } | DbProjectionOp::Billing { .. }
        | DbProjectionOp::BillingRemittance { .. } | DbProjectionOp::Cohort { .. }
        | DbProjectionOp::CohortRollup { .. } => String::new(),
    }
}
