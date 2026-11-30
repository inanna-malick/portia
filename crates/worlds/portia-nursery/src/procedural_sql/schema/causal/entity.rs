//! The physical entity that a domain's operational records describe.
use super::{domains, tracers::Tracer};
use crate::procedural_sql::{qi, DbProjectionOp, OperationalDisturbances, OperationalSqlWorld};

pub(crate) struct BusinessEntity {
    pub table: String,
    pub key: String,
    pub label: String,
    pub child: String,
    pub noun: &'static str,
    pub dependents: &'static str,
    anchor: i64,
    inspection: &'static str,
}

impl BusinessEntity {
    fn new(names: [&str; 3], child: &str, noun: &'static str, dependents: &'static str,
           anchor: i64, inspection: &'static str) -> Self {
        Self {
            table: names[0].into(), key: names[1].into(), label: names[2].into(), child: child.into(),
            noun, dependents, anchor, inspection,
        }
    }

    pub(super) fn for_tracer(t: &Tracer) -> Self {
        match t.projection {
            DbProjectionOp::Dispatch { .. } => Self::new(
                [&t.name("sites"), &t.name("site"), &t.name("name")],
                &t.name("frontiers"), "dispatch hub", "coverage certificates", t.tag.into(), "handoff",
            ),
            DbProjectionOp::Receiving { .. } => Self::new(
                [&t.name("bins"), &t.name("bin"), &t.name("label")],
                &t.name("movements"), "receiving bay", "inventory movements", t.site.into(), "cycle_count",
            ),
            _ => unreachable!("Tracer only holds dispatch and receiving projections"),
        }
    }

    pub(crate) fn for_world(world: &OperationalSqlWorld) -> Option<Self> {
        Some(match world.state.projection {
            DbProjectionOp::Transfer { .. } => return None,
            DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } =>
                Self::for_tracer(&Tracer::from_world(world)),
            DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. } => {
                let n = domains::billing::names(world);
                Self::new(n.account, n.bill[0], n.customer, "billing statements", n.key, "statement_review")
            }
            DbProjectionOp::Cohort { .. } => {
                let n = domains::jobs::names(world);
                Self::new([n.release[0], n.release[1], n.release[2]], n.lease[0], n.batch,
                    "equipment assignments", n.key, "equipment_check")
            }
            DbProjectionOp::CohortRollup { .. } => {
                let n = domains::audience::names(world);
                Self::new(n.window, n.totals[0], n.campaign, "daily audience tallies", n.key, "meter_check")
            }
            DbProjectionOp::Rollup { .. } => {
                let n = domains::rollup::names(world);
                Self::new(n.group, n.item[0], n.report.group_noun(), "transit records", n.key, "transit_audit")
            }
            DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => {
                let n = domains::workspace::names(world);
                Self::new([n.account[0], n.account[1], n.account[2]], n.bill[0], n.customer,
                    "billing statements", n.key, "access_review")
            }
        })
    }

    pub(crate) fn facet_name(&self) -> String {
        format!("{} {} scheduled minute", self.key, self.inspection)
    }

    pub(crate) fn history_name(&self) -> String {
        format!("{}_{}_history", self.table, self.inspection)
    }

    pub(crate) fn history_minute_name(&self) -> String {
        format!("{}_{}_at_min", self.key, self.inspection)
    }

    /// The schedule assigns one named entity a review slot. Its peers have no assigned
    /// appointment. The separately removable relation records two completed inspections
    /// of that entity. Their timestamps precede the scheduled appointment.
    pub(crate) fn disturbance_sql(&self, axes: OperationalDisturbances) -> (String, String) {
        let mut ddl = String::new();
        let mut seed = String::new();
        let table = qi(&self.table);
        let key = qi(&self.key);
        let anchor = self.anchor;
        let appointment = 540 + anchor % 60;
        if axes.nullable_facet {
            let facet = qi(&self.facet_name());
            ddl.push_str(&format!(
                "\nALTER TABLE {table} ADD COLUMN {facet} INTEGER GENERATED ALWAYS AS \
                 (CASE WHEN {key} = {anchor} THEN {appointment} END) VIRTUAL;"
            ));
        }
        if axes.linked_history {
            let history = qi(&self.history_name());
            let minute = qi(&self.history_minute_name());
            ddl.push_str(&format!(
                "\nCREATE TABLE {history} ({key} INTEGER NOT NULL REFERENCES {table}({key}) \
                 ON DELETE CASCADE ON UPDATE CASCADE, {minute} INTEGER NOT NULL CHECK({minute} >= 0), \
                 PRIMARY KEY({key}, {minute}));"
            ));
            seed.push_str(&format!(
                "\nINSERT INTO {history} ({key}, {minute}) VALUES ({anchor}, {}), ({anchor}, {});",
                appointment - 120, appointment - 60
            ));
        }
        (ddl, seed)
    }
}
