//! Verify the origin of each projected field together with the identity of its row.
use super::{
    join::{base_table, row_projection},
    physically_equal, project, query, select, sqlite_pool, Observation,
};
use crate::procedural_sql::CausalTurn;
use anyhow::Result;
use portia_sql::{
    schema::{RelationKind, TableSchema},
    SqlScalar, SqlxMultiDbBackend, TypedRelation,
};
use sqlparser::ast::{Expr, Ident, Query, SelectItem, SetExpr};
use sqlx::Connection;
use std::collections::BTreeMap;

type Origin = (String, String);

/// A flat SELECT of physical columns. Distinguish table bindings before trusting SQLite
/// column-origin metadata, which reports the same table for both sides of a self-join.
pub(super) struct Layout {
    origins: Vec<Option<Origin>>,
    keys: BTreeMap<String, Vec<Expr>>,
}

impl Layout {
    pub(super) fn inspect(
        db: &SqlxMultiDbBackend,
        q: &Query,
        sql: &str,
        schemas: &[TableSchema],
    ) -> Result<Option<Self>> {
        let Some(s) = select(q) else { return Ok(None) };
        let [from] = s.from.as_slice() else {
            return Ok(None);
        };
        if q.with.is_some() || s.distinct.is_some() || !row_projection(s) {
            return Ok(None);
        }
        let mut layout = Self {
            origins: Vec::new(),
            keys: BTreeMap::new(),
        };
        for source in std::iter::once(&from.relation).chain(from.joins.iter().map(|j| &j.relation))
        {
            let Some((table, alias)) = base_table(source) else {
                return Ok(None);
            };
            let Some(schema) = schemas.iter().find(|s| {
                s.table_name.eq_ignore_ascii_case(table)
                    && s.relation_kind == RelationKind::BaseTable
            }) else {
                return Ok(None);
            };
            let table = table.to_ascii_lowercase();
            let keys = schema
                .columns
                .iter()
                .filter(|col| col.is_primary_key())
                .map(|col| {
                    Expr::CompoundIdentifier(vec![
                        alias.name.clone(),
                        Ident::with_quote('"', &col.name),
                    ])
                })
                .collect();
            if layout.keys.insert(table.clone(), keys).is_some() {
                return Ok(None);
            }
            let origins = portia_sql::projected_origins(db, sql, &table)?;
            layout.origins.resize(origins.len(), None);
            for (field, name) in layout.origins.iter_mut().zip(origins) {
                if let Some(name) = name {
                    *field = Some((table.clone(), name));
                }
            }
        }
        Ok(Some(layout))
    }

    pub(super) fn indices(&self, wanted: &[Origin]) -> Option<Vec<usize>> {
        wanted.iter().map(|field| self.origins.iter().position(|o| o.as_ref() == Some(field))).collect()
    }

    /// The added keys identify the source rows of cells already visible on the wire.
    /// Inspect the full source population, so an incomplete page or arbitrary tie at a
    /// LIMIT boundary cannot acquire row identity by selecting a different physical row.
    fn anchored(&self, q: &Query, wanted: &[Origin]) -> Option<Anchored> {
        let mut q = q.clone();
        q.order_by = None;
        q.limit = None;
        q.offset = None;
        q.fetch = None;
        let SetExpr::Select(s) = q.body.as_mut() else {
            return None;
        };
        let mut columns = self.indices(wanted)?;
        let mut next = self.origins.len();
        for (table, keys) in &self.keys {
            if !wanted.iter().any(|(name, _)| name == table) {
                continue;
            }
            if keys.is_empty() {
                return None;
            }
            for expr in keys {
                s.projection.push(SelectItem::UnnamedExpr(expr.clone()));
                columns.push(next);
                next += 1;
            }
        }
        Some(Anchored {
            sql: q.to_string(),
            columns,
        })
    }
}

struct Anchored {
    sql: String,
    columns: Vec<usize>,
}

impl Anchored {
    async fn rows(&self, conn: &mut sqlx::SqliteConnection) -> Result<TypedRelation> {
        Ok(project(&query(conn, &self.sql).await?, &self.columns))
    }
}

pub(super) fn observed(
    db: &SqlxMultiDbBackend,
    turn: &CausalTurn,
    candidates: &[Observation<'_>],
    syntax: &Query,
    reference: &str,
    schemas: &[TableSchema],
    expected_worlds: &[TypedRelation],
) -> Result<bool> {
    let Some(layout) = Layout::inspect(db, syntax, reference, schemas)? else {
        return Ok(false);
    };
    let Some(fields) = layout.origins.iter().cloned().collect::<Option<Vec<_>>>() else {
        return Ok(false);
    };
    if fields.is_empty() {
        return Ok(false);
    }
    let Some(target) = layout.anchored(syntax, &fields) else {
        return Ok(false);
    };
    let mut remaining = Vec::new();
    for candidate in candidates.iter().filter(|c| c.supported.iter().all(|b| *b)) {
        let Some(layout) = Layout::inspect(db, &candidate.syntax, candidate.sql, schemas)? else {
            continue;
        };
        if let Some(probe) = layout.anchored(&candidate.syntax, &fields) {
            remaining.push((probe, &candidate.worlds));
        }
    }
    if remaining.is_empty() {
        return Ok(false);
    }
    let pool = sqlite_pool(db)?;
    db.block_on(async {
        let mut tx = pool.begin().await?;
        let mut seen_row = false;
        let visible: Vec<_> = (0..fields.len()).collect();
        for (world, mutation) in std::iter::once(None)
            .chain(turn.mutants.iter().map(Some))
            .enumerate()
        {
            let mut sp = tx.begin().await?;
            if let Some(mutation) = mutation {
                sqlx::raw_sql(&mutation.sql).execute(&mut *sp).await?;
            }
            let Ok(expected) = target.rows(&mut sp).await else {
                // A bounded original page may expand beyond the physical replay budget.
                return Ok(false);
            };
            let original = &expected_worlds[world];
            if !physically_equal(&project(&expected, &visible), original, false) {
                return Ok(false);
            }
            seen_row |= !expected.rows.is_empty();
            if expected
                .rows
                .iter()
                .any(|row| row[fields.len()..].contains(&SqlScalar::Null))
            {
                return Ok(false);
            }
            let mut matched = Vec::new();
            for (probe, observed) in remaining {
                if physically_equal(
                    &project(&observed[world], &probe.columns[..fields.len()]),
                    original,
                    false,
                ) && probe
                    .rows(&mut sp)
                    .await
                    .is_ok_and(|actual| physically_equal(&actual, &expected, false))
                {
                    matched.push((probe, observed));
                }
            }
            sp.rollback().await?;
            if matched.is_empty() {
                return Ok(false);
            }
            remaining = matched;
        }
        tx.rollback().await?;
        Ok(seen_row)
    })
}

#[cfg(test)]
mod tests {
    use super::super::{observed_relation, WireVisiblePage};
    use crate::procedural_sql::{
        open_node_pre_state_backend, query_sqlite_relation, tree::BranchTreeConfig,
    };

    #[test]
    fn goldcombe_hold_accepts_scoped_endpoint_and_bill_rows() {
        let tree = BranchTreeConfig {
            episode_index: 5,
            ..Default::default()
        }
        .materialize();
        let node = &tree.nodes[2];
        let turn = &node.scenario;
        let db = open_node_pre_state_backend(&tree.world, node).unwrap();
        let [hooks, debts] = turn.evidence_sql.as_slice() else {
            panic!("expected two retirement checks")
        };
        let endpoints = "SELECT e.endpoint_key, e.environment, e.enabled, e.failure_streak FROM webhook_endpoints e JOIN client_workspaces w ON w.workspace_key=e.workspace_key WHERE w.workspace_slug='Goldcombe Research' ORDER BY e.endpoint_key";
        let bills = "SELECT i.receivable_key AS bill_id, i.balance_cents FROM account_invoices i JOIN client_workspaces w ON w.workspace_key=i.workspace_key WHERE w.workspace_slug='Goldcombe Research' AND i.paid_at IS NULL AND i.balance_cents>0 ORDER BY i.receivable_key LIMIT 20 OFFSET 0";
        let prove = |sql: &str, reference: &str| {
            let page = WireVisiblePage {
                null_elimination: Default::default(),
                relation: query_sqlite_relation(&db, sql).unwrap(),
                rows_truncated: false,
            };
            observed_relation(&db, turn, &[(sql, &page)], reference).unwrap()
        };
        assert!(prove(endpoints, hooks));
        assert!(prove(bills, debts));
        assert!(!prove(
            &endpoints.replace("Goldcombe Research", "Peer Goldcombe Research"),
            hooks
        ));
        assert!(!prove(&endpoints.replace(", e.failure_streak", ""), hooks));
        assert!(!prove(
            &bills.replace("Goldcombe Research", "Peer Goldcombe Research"),
            debts
        ));
        assert!(!prove(
            &bills.replace("i.balance_cents FROM", "i.balance_cents+1 FROM"),
            debts
        ));

        // The wrong row is selected by equal environment and its value is identical on
        // every mutant. Returning the target key beside that peer field cannot attest it.
        db.execute_raw_setup("INSERT INTO webhook_endpoints SELECT (SELECT MAX(endpoint_key)+1 FROM webhook_endpoints), workspace_key, 'staging', 1, 0 FROM client_workspaces WHERE workspace_slug='Peer Goldcombe Research'").unwrap();
        let peer_env = endpoints.replace("e.environment,", "p.environment,")
            .replace("JOIN client_workspaces", "JOIN webhook_endpoints p ON p.workspace_key<>e.workspace_key AND p.environment=e.environment JOIN client_workspaces");
        assert_eq!(
            query_sqlite_relation(&db, &peer_env).unwrap().rows,
            query_sqlite_relation(&db, endpoints).unwrap().rows
        );
        assert!(!prove(&peer_env, hooks));

        // Both workspaces now expose the same environment bag on every mutant. The
        // visible attributes have identical values and origins but different row keys.
        let environments = endpoints.replace(
            "e.endpoint_key, e.environment, e.enabled, e.failure_streak",
            "e.environment",
        );
        let peer_environments =
            environments.replace("Goldcombe Research", "Peer Goldcombe Research");
        let requested = "SELECT environment FROM webhook_endpoints WHERE workspace_key=(SELECT workspace_key FROM client_workspaces WHERE workspace_slug='Goldcombe Research')";
        assert_eq!(
            query_sqlite_relation(&db, &environments).unwrap().rows,
            query_sqlite_relation(&db, &peer_environments).unwrap().rows
        );
        assert!(prove(&environments, requested));
        assert!(!prove(&peer_environments, requested));
        let only_prod = format!("{requested} AND environment='production'");
        assert!(!prove(&format!("{environments} LIMIT 1"), &only_prod));
    }
}
