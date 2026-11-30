//! SQLite `CREATE TABLE` and `CREATE VIEW` DDL lowering for [`ProceduralSqlWorld`].

use crate::procedural_sql::lexicon::{facet_column_ddl_type, WorldPartition};
use super::{qi, PrimaryKeyColumns, ProceduralSqlWorld, TableBlueprint};

impl ProceduralSqlWorld {
    /// Generate `CREATE TABLE` and `CREATE VIEW` DDL statements for the world.
    #[must_use]
    pub fn ddl_sql(&self) -> String {
        if let Some(sql) = self.operational_ddl() {
            return sql.to_owned();
        }
        self.catalog
            .tables
            .iter()
            .map(|t| t.definition.as_str())
            .chain(self.catalog.views.iter().map(|v| v.definition.as_str()))
            .collect()
    }

    pub(super) fn lower_tables(&self) -> Vec<TableBlueprint> {
        let mut tables = Vec::new();
        let part = self.spec.partition;
        let sentinel = part.decoy_sentinel();
        let mut ddl = String::new();

        // 1. Primary table (`~40%` CHECK prevalence; `0` CHECKs on the remaining `~60%`!)
        ddl.push_str(&format!("CREATE TABLE {} (", qi(&self.primary_table)));
        match &self.pk {
            PrimaryKeyColumns::Single { col } => {
                ddl.push_str(&format!("{} INTEGER PRIMARY KEY", qi(col)));
            }
            PrimaryKeyColumns::TextSlug { col } => {
                ddl.push_str(&format!("{} TEXT PRIMARY KEY NOT NULL", qi(col)));
            }
            PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col } => {
                ddl.push_str(&format!(
                    "{} TEXT NOT NULL, {} INTEGER NOT NULL",
                    qi(k1_col),
                    qi(k2_col)
                ));
            }
        }
        if self.has_metric_check_constraint() {
            ddl.push_str(&format!(
                ", {} TEXT NOT NULL, {} TEXT NOT NULL, {} INTEGER NOT NULL CHECK ({} > 0), {} INTEGER NOT NULL",
                qi(&self.handle_col),
                qi(&self.group_col),
                qi(&self.metric_col),
                qi(&self.metric_col),
                qi(&self.rate_col),
            ));
        } else {
            ddl.push_str(&format!(
                ", {} TEXT NOT NULL, {} TEXT NOT NULL, {} INTEGER NOT NULL, {} INTEGER NOT NULL",
                qi(&self.handle_col),
                qi(&self.group_col),
                qi(&self.metric_col),
                qi(&self.rate_col),
            ));
        }
        if let Some(q) = &self.quoted_extras {
            ddl.push_str(&format!(
                ", {} INTEGER NOT NULL, {} TEXT NOT NULL",
                qi(&q.order_kw_col),
                qi(&q.check_kw_col),
            ));
        }
        if let Some(r) = &self.nullable_real_cols {
            ddl.push_str(&format!(
                ", {} REAL NULL, {} REAL NOT NULL, {} TEXT NULL",
                qi(&r.offset_col),
                qi(&r.drift_col),
                qi(&r.stamp_col),
            ));
        }
        if let Some(audit) = self.audit() {
            ddl.push_str(&format!(", {} INTEGER", qi(&audit.archived_at_col)));
        }
        append_facets_and_decoys(
            &mut ddl,
            part,
            &self.primary_facet_cols,
            &self.primary_decoy_cols,
            sentinel,
        );
        if let PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col } = &self.pk {
            ddl.push_str(&format!(
                ", PRIMARY KEY ({}, {})) WITHOUT ROWID;\n",
                qi(k1_col),
                qi(k2_col)
            ));
        } else {
            ddl.push_str(");\n");
        }

        let mut columns: Vec<_> = self.pk.names().into_iter().map(str::to_owned).collect();
        columns.extend([
            self.handle_col.clone(),
            self.group_col.clone(),
            self.metric_col.clone(),
            self.rate_col.clone(),
        ]);
        if let Some(q) = &self.quoted_extras {
            columns.extend([q.order_kw_col.clone(), q.check_kw_col.clone()]);
        }
        if let Some(r) = &self.nullable_real_cols {
            columns.extend([r.offset_col.clone(), r.drift_col.clone(), r.stamp_col.clone()]);
        }
        if let Some(a) = self.audit() {
            columns.push(a.archived_at_col.clone());
        }
        columns.extend_from_slice(&self.primary_facet_cols);
        columns.extend_from_slice(&self.primary_decoy_cols);
        tables.push(TableBlueprint::new(
            &self.primary_table,
            columns,
            std::mem::take(&mut ddl),
        ));

        // 2. Two-table child schema
        if let Some(child) = self.child_schema() {
            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY",
                qi(&child.table_name),
                qi(&child.pk_col)
            ));
            append_fk_columns_def(&mut ddl, &child.fk_cols);
            ddl.push_str(&format!(
                ", {} INTEGER NOT NULL CHECK ({} >= 0), {} TEXT NOT NULL",
                qi(&child.counted_col),
                qi(&child.counted_col),
                qi(&child.note_col),
            ));
            append_facets_and_decoys(&mut ddl, part, &child.facet_cols, &child.decoy_cols, sentinel);
            append_fk_constraint(&mut ddl, &child.fk_cols, &self.primary_table);
            ddl.push_str(");\n");
            let mut columns = vec![child.pk_col.clone()];
            columns.extend(child.fk_cols.names().into_iter().map(str::to_owned));
            columns.extend([child.counted_col.clone(), child.note_col.clone()]);
            columns.extend_from_slice(&child.facet_cols);
            columns.extend_from_slice(&child.decoy_cols);
            tables.push(TableBlueprint::new(
                &child.table_name,
                columns,
                std::mem::take(&mut ddl),
            ));
        }

        // 3. Three-table star/chain schema
        if let Some(star) = self.star_schema() {
            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY",
                qi(&star.mid_table),
                qi(&star.mid_pk_col)
            ));
            append_fk_columns_def(&mut ddl, &star.mid_fk_cols);
            ddl.push_str(&format!(
                ", {} TEXT NOT NULL, {} TEXT NOT NULL",
                qi(&star.mid_status_col),
                qi(&star.mid_stamp_col),
            ));
            append_facets_and_decoys(
                &mut ddl,
                part,
                &star.mid_facet_cols,
                &star.mid_decoy_cols,
                sentinel,
            );
            append_fk_constraint(&mut ddl, &star.mid_fk_cols, &self.primary_table);
            ddl.push_str(");\n");
            let mut columns = vec![star.mid_pk_col.clone()];
            columns.extend(star.mid_fk_cols.names().into_iter().map(str::to_owned));
            columns.extend([star.mid_status_col.clone(), star.mid_stamp_col.clone()]);
            columns.extend_from_slice(&star.mid_facet_cols);
            columns.extend_from_slice(&star.mid_decoy_cols);
            tables.push(TableBlueprint::new(
                &star.mid_table,
                columns,
                std::mem::take(&mut ddl),
            ));

            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY, {} INTEGER NOT NULL, {} TEXT NOT NULL, {} INTEGER NOT NULL CHECK ({} > 0), {} INTEGER NOT NULL CHECK ({} >= 0)",
                qi(&star.leaf_table),
                qi(&star.leaf_pk_col),
                qi(&star.leaf_mid_fk_col),
                qi(&star.leaf_item_col),
                qi(&star.leaf_qty_col),
                qi(&star.leaf_qty_col),
                qi(&star.leaf_unit_col),
                qi(&star.leaf_unit_col),
            ));
            append_facets_and_decoys(
                &mut ddl,
                part,
                &star.leaf_facet_cols,
                &star.leaf_decoy_cols,
                sentinel,
            );
            ddl.push_str(&format!(
                ", FOREIGN KEY ({}) REFERENCES {} ({}) ON DELETE RESTRICT);\n",
                qi(&star.leaf_mid_fk_col),
                qi(&star.mid_table),
                qi(&star.mid_pk_col),
            ));
            let mut columns = vec![
                star.leaf_pk_col.clone(),
                star.leaf_mid_fk_col.clone(),
                star.leaf_item_col.clone(),
                star.leaf_qty_col.clone(),
                star.leaf_unit_col.clone(),
            ];
            columns.extend_from_slice(&star.leaf_facet_cols);
            columns.extend_from_slice(&star.leaf_decoy_cols);
            tables.push(TableBlueprint::new(
                &star.leaf_table,
                columns,
                std::mem::take(&mut ddl),
            ));
        }

        self.catalog.graph.lower_extra_tables(self, &mut tables);

        // 4. Distractor tables (mixed SQLite types via `facet_column_ddl_type`)
        for d in &self.distractors {
            ddl.push_str(&format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY",
                qi(&d.table_name),
                qi(&d.pk_col)
            ));
            append_facets_and_decoys(&mut ddl, part, &d.facet_cols, &d.decoy_cols, sentinel);
            ddl.push_str(");\n");
            let mut columns = vec![d.pk_col.clone()];
            columns.extend_from_slice(&d.facet_cols);
            columns.extend_from_slice(&d.decoy_cols);
            tables.push(TableBlueprint::new(
                &d.table_name,
                columns,
                std::mem::take(&mut ddl),
            ));
        }

        tables
    }
}

fn append_facets_and_decoys(
    ddl: &mut String,
    partition: WorldPartition,
    facets: &[String],
    decoys: &[String],
    sentinel: i64,
) {
    for (slot, f) in facets.iter().enumerate() {
        let ty_clause = facet_column_ddl_type(partition, f, slot);
        ddl.push_str(&format!(", {} {ty_clause}", qi(f)));
    }
    for d in decoys {
        ddl.push_str(&format!(", {} INTEGER NOT NULL DEFAULT {sentinel}", qi(d)));
    }
}

pub(super) fn append_fk_columns_def(ddl: &mut String, fk: &PrimaryKeyColumns) {
    match fk {
        PrimaryKeyColumns::Single { col } => {
            ddl.push_str(&format!(", {} INTEGER NOT NULL", qi(col)));
        }
        PrimaryKeyColumns::TextSlug { col } => {
            ddl.push_str(&format!(", {} TEXT NOT NULL", qi(col)));
        }
        PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col } => {
            ddl.push_str(&format!(
                ", {} TEXT NOT NULL, {} INTEGER NOT NULL",
                qi(k1_col),
                qi(k2_col)
            ));
        }
    }
}

pub(super) fn append_fk_constraint(ddl: &mut String, fk: &PrimaryKeyColumns, parent_table: &str) {
    let cols: Vec<String> = fk.names().into_iter().map(qi).collect();
    let joined = cols.join(", ");
    ddl.push_str(&format!(
        ", FOREIGN KEY ({joined}) REFERENCES {} ({joined}) ON DELETE RESTRICT",
        qi(parent_table)
    ));
}
