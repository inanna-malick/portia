//! Physical tables and views lowered from one procedural graph.
use super::*;
use crate::procedural_sql::lexicon::{label_suffix, pk_suffix};
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableBlueprint {
    pub name: String,
    pub columns: Vec<String>,
    pub definition: String,
}

impl TableBlueprint {
    pub(super) fn new(name: &str, columns: Vec<String>, definition: String) -> Self {
        Self {
            name: name.to_owned(),
            columns,
            definition,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewBlueprint {
    pub name: String,
    pub definition: String,
    pub aggregate_col: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JunctionLink {
    pub owner: PrimaryEntityId,
    pub right_id: i64,
    pub right_label: String,
    pub weight: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JunctionSchema {
    pub right_table: String,
    pub right_pk_col: String,
    pub right_active_col: String,
    pub right_label_col: String,
    pub link_table: String,
    pub left_fk_cols: PrimaryKeyColumns,
    pub right_fk_col: String,
    pub weight_col: String,
    pub active_right_id: i64,
    pub insert: JunctionLink,
    pub unlink: JunctionLink,
    pub links: Vec<JunctionLink>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditTrailSchema {
    pub archived_at_col: String,
    pub audit_table: String,
    pub event_pk_col: String,
    pub owner_fk_cols: PrimaryKeyColumns,
    pub event_kind_col: String,
    pub event_epoch_col: String,
    pub archive_target: PrimaryEntityId,
    pub archived_owner: PrimaryEntityId,
    pub archived_epoch: i64,
    pub archive_epoch: i64,
    pub archive_kind: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum SchemaGraphSpec {
    SingleEntity,
    ParentChildOneToMany(ChildTableSchema),
    ThreeTableHierarchy(StarChainSchema),
    ManyToManyJunction(JunctionSchema),
    BaseTablesWithSummaryView(ChildTableSchema),
    SoftDeleteAndAuditTrail(AuditTrailSchema),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldCatalog {
    pub tables: Vec<TableBlueprint>,
    pub views: Vec<ViewBlueprint>,
    pub(super) graph: SchemaGraphSpec,
}

/// Dependent relation, projected key column, and parent foreign-key columns referencing the primary table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrimaryReferrer<'a> {
    pub table: &'a str,
    pub projected_col: &'a str,
    pub parent_fk: &'a PrimaryKeyColumns,
}

impl WorldCatalog {
    /// Relation, projected key and foreign key for checking references before deleting a primary row.
    #[must_use]
    pub fn primary_referrer(&self) -> Option<PrimaryReferrer<'_>> {
        match &self.graph {
            SchemaGraphSpec::SingleEntity => None,
            SchemaGraphSpec::ParentChildOneToMany(child)
            | SchemaGraphSpec::BaseTablesWithSummaryView(child) => Some(PrimaryReferrer {
                table: &child.table_name,
                projected_col: &child.pk_col,
                parent_fk: &child.fk_cols,
            }),
            SchemaGraphSpec::ThreeTableHierarchy(star) => Some(PrimaryReferrer {
                table: &star.mid_table,
                projected_col: &star.mid_pk_col,
                parent_fk: &star.mid_fk_cols,
            }),
            SchemaGraphSpec::ManyToManyJunction(junction) => Some(PrimaryReferrer {
                table: &junction.link_table,
                projected_col: &junction.right_fk_col,
                parent_fk: &junction.left_fk_cols,
            }),
            SchemaGraphSpec::SoftDeleteAndAuditTrail(audit) => Some(PrimaryReferrer {
                table: &audit.audit_table,
                projected_col: &audit.event_pk_col,
                parent_fk: &audit.owner_fk_cols,
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        spec: &ProceduralWorldSpec,
        pk: &PrimaryKeyColumns,
        primary: &str,
        handle: &str,
        metric: &str,
        child: impl FnOnce(&mut dyn FnMut(bool, usize) -> String) -> ChildTableSchema,
        hierarchy: impl FnOnce(&mut dyn FnMut(bool, usize) -> String) -> StarChainSchema,
        opaque: &mut impl FnMut(bool, usize) -> String,
    ) -> Self {
        let pack = domain_pack(spec.partition, spec.domain_index);
        let is_opaque = spec.quoting == QuotingStyle::OpaqueGibberish;
        let mut views = Vec::new();
        let graph = match spec.topology {
            RelationalTopology::SingleEntity => SchemaGraphSpec::SingleEntity,
            RelationalTopology::ParentChildOneToMany => {
                SchemaGraphSpec::ParentChildOneToMany(child(opaque))
            }
            RelationalTopology::ThreeTableHierarchy => {
                SchemaGraphSpec::ThreeTableHierarchy(hierarchy(opaque))
            }
            RelationalTopology::BaseTablesWithSummaryView => {
                let view = if is_opaque {
                    opaque(true, 6000)
                } else {
                    let sfx = ["rollup_view", "tally_view"][(mix64(spec.seed, 0x606) % 2) as usize];
                    format!("{}_{sfx}", pack.singular_noun)
                };
                let total = if is_opaque {
                    opaque(false, 6001)
                } else {
                    let sfx = ["rollup_sum", "total_val"][(mix64(spec.seed, 0x607) % 2) as usize];
                    format!("{}_{sfx}", pack.child_noun)
                };
                let child = child(opaque);
                let keys = pk
                    .names()
                    .iter()
                    .map(|k| format!("p.{}", qi(k)))
                    .collect::<Vec<_>>()
                    .join(", ");
                let definition = format!(
                    "CREATE VIEW {} AS SELECT {keys}, p.{}, p.{}, SUM(c.{}) AS {} FROM {} AS p JOIN {} AS c ON {} GROUP BY {keys};\n",
                    qi(&view),
                    qi(handle),
                    qi(metric),
                    qi(&child.counted_col),
                    qi(&total),
                    qi(primary),
                    qi(&child.table_name),
                    pk.qualified_join_on("p", "c"),
                );
                views.push(ViewBlueprint {
                    name: view,
                    definition,
                    aggregate_col: total,
                });
                SchemaGraphSpec::BaseTablesWithSummaryView(child)
            }
            RelationalTopology::ManyToManyJunction => {
                let ord = shuffled_ranks::<4>(spec.seed, 0x5249_4748);
                // Keep `UNREFERENCED_TARGET` (`PrimaryEntityId(2)`) completely unlinked so
                // `UnreferencedDelete` has a live unreferenced row on `ManyToManyJunction` too!
                let roles = [
                    PrimaryEntityId::BASELINE_ALPHA,
                    PrimaryEntityId::BASELINE_BETA,
                    PrimaryEntityId::LEDGER_OWNER,
                ];
                let owners = shuffled_ranks::<3>(spec.seed, 0x4f57_4e52);
                let label_order = shuffled_ranks::<4>(spec.seed, 0x4c41_424c);
                let labels = ["R1", "R2", "R3", "R4"];
                let id_base = 101 + (mix64(spec.seed, 0x4a55_4e43) % 1800) as i64;
                let link = |owner: usize, endpoint: usize, offset: u64| {
                    let right_id = id_base + ord[endpoint] as i64;
                    JunctionLink {
                        owner: roles[owners[owner]],
                        right_id,
                        right_label: format!(
                            "{}-{}",
                            pack.slug_prefix, labels[label_order[endpoint]]
                        ),
                        weight: 1 + (mix64(spec.seed, offset) % 19) as i64,
                    }
                };
                let shared = link(0, 0, 5);
                let insert = link(1, 2, 6);
                let unlink = link(0, 1, 7);
                let links = vec![
                    shared.clone(),
                    link(1, 0, 8),
                    unlink.clone(),
                    link(0, 3, 9),
                    link(2, 1, 11),
                ];
                let r_pk_sfx = pk_suffix(spec.seed, 0x404);
                let r_lbl_sfx = label_suffix(spec.seed, 0x405);
                let right_pk_col = if is_opaque {
                    opaque(false, 6003)
                } else {
                    format!("{}_{r_pk_sfx}", pack.right_noun)
                };
                let right_fk_col = if is_opaque {
                    opaque(false, 6007)
                } else {
                    format!("{}_{r_pk_sfx}", pack.right_noun)
                };
                SchemaGraphSpec::ManyToManyJunction(JunctionSchema {
                    right_table: if is_opaque {
                        opaque(true, 6002)
                    } else {
                        pack.right_table.to_string()
                    },
                    right_pk_col,
                    right_active_col: if is_opaque {
                        opaque(false, 6004)
                    } else {
                        format!("{}_active", pack.right_noun)
                    },
                    right_label_col: if is_opaque {
                        opaque(false, 6005)
                    } else {
                        format!("{}_{r_lbl_sfx}", pack.right_noun)
                    },
                    link_table: if is_opaque {
                        opaque(true, 6006)
                    } else {
                        pack.link_table.to_string()
                    },
                    left_fk_cols: pk.clone(),
                    right_fk_col,
                    weight_col: if is_opaque {
                        opaque(false, 6008)
                    } else {
                        format!("{}_weight", pack.right_noun)
                    },
                    active_right_id: shared.right_id,
                    insert,
                    unlink,
                    links,
                })
            }
            RelationalTopology::SoftDeleteAndAuditTrail => {
                // Keep `UNREFERENCED_TARGET` (`PrimaryEntityId(2)`) unarchived & unreferenced,
                // while pairing `BASELINE_BETA` + `LEDGER_OWNER` (both in `group_beta`) so
                // `UpdateActiveGroup` has both an active member and an archived trap member!
                let pair = [
                    PrimaryEntityId::BASELINE_BETA,
                    PrimaryEntityId::LEDGER_OWNER,
                ];
                let order = shuffled_ranks::<2>(spec.seed, 0x4152_4348);
                let archived_epoch =
                    1_700_000_000 + (mix64(spec.seed, 0x4550_4f43) % 50_000_000) as i64;
                let evt_sfx = pk_suffix(spec.seed, 0x505);
                SchemaGraphSpec::SoftDeleteAndAuditTrail(AuditTrailSchema {
                    archived_at_col: if is_opaque {
                        opaque(false, 6009)
                    } else {
                        format!("{}_archived_at", pack.singular_noun)
                    },
                    audit_table: if is_opaque {
                        opaque(true, 6010)
                    } else {
                        pack.audit_table.to_string()
                    },
                    event_pk_col: if is_opaque {
                        opaque(false, 6011)
                    } else {
                        format!("{}_evt_{evt_sfx}", pack.singular_noun)
                    },
                    owner_fk_cols: pk.clone(),
                    event_kind_col: if is_opaque {
                        opaque(false, 6012)
                    } else {
                        format!("{}_evt_kind", pack.singular_noun)
                    },
                    event_epoch_col: if is_opaque {
                        opaque(false, 6013)
                    } else {
                        format!("{}_evt_epoch", pack.singular_noun)
                    },
                    archive_target: pair[order[0]],
                    archived_owner: pair[order[1]],
                    archived_epoch,
                    archive_epoch: archived_epoch + 86400,
                    archive_kind: format!("{}-archived", pack.slug_prefix),
                })
            }
        };
        Self {
            tables: Vec::new(),
            views,
            graph,
        }
    }
}

impl SchemaGraphSpec {
    pub(super) fn child(&self) -> Option<&ChildTableSchema> {
        match self {
            Self::ParentChildOneToMany(c) | Self::BaseTablesWithSummaryView(c) => Some(c),
            Self::SingleEntity
            | Self::ThreeTableHierarchy(_)
            | Self::ManyToManyJunction(_)
            | Self::SoftDeleteAndAuditTrail(_) => None,
        }
    }

    pub(super) fn star(&self) -> Option<&StarChainSchema> {
        if let Self::ThreeTableHierarchy(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub(super) fn junction(&self) -> Option<&JunctionSchema> {
        if let Self::ManyToManyJunction(j) = self {
            Some(j)
        } else {
            None
        }
    }

    pub(super) fn audit(&self) -> Option<&AuditTrailSchema> {
        if let Self::SoftDeleteAndAuditTrail(a) = self {
            Some(a)
        } else {
            None
        }
    }

    pub(super) fn lower_extra_tables(
        &self,
        world: &ProceduralSqlWorld,
        tables: &mut Vec<TableBlueprint>,
    ) {
        if let Some(j) = self.junction() {
            let right_cols = vec![
                j.right_pk_col.clone(),
                j.right_label_col.clone(),
                j.right_active_col.clone(),
            ];
            let right = format!(
                "CREATE TABLE {} ({} INTEGER PRIMARY KEY, {} TEXT UNIQUE NOT NULL, {} INTEGER NOT NULL CHECK ({} IN (0,1)));\n",
                qi(&j.right_table),
                qi(&j.right_pk_col),
                qi(&j.right_label_col),
                qi(&j.right_active_col),
                qi(&j.right_active_col),
            );
            tables.push(TableBlueprint::new(&j.right_table, right_cols, right));
            let mut link = format!(
                "CREATE TABLE {} ({} INTEGER NOT NULL, {} INTEGER NOT NULL CHECK ({} > 0)",
                qi(&j.link_table),
                qi(&j.right_fk_col),
                qi(&j.weight_col),
                qi(&j.weight_col),
            );
            append_fk_columns_def(&mut link, &j.left_fk_cols);
            append_fk_constraint(&mut link, &j.left_fk_cols, &world.primary_table);
            let mut keys: Vec<_> = j.left_fk_cols.names().into_iter().map(qi).collect();
            keys.push(qi(&j.right_fk_col));
            writeln!(
                link,
                ", FOREIGN KEY ({}) REFERENCES {} ({}) ON DELETE RESTRICT, PRIMARY KEY ({})) WITHOUT ROWID;",
                qi(&j.right_fk_col),
                qi(&j.right_table),
                qi(&j.right_pk_col),
                keys.join(", "),
            )
            .unwrap();
            let mut cols = vec![j.right_fk_col.clone(), j.weight_col.clone()];
            cols.extend(j.left_fk_cols.names().into_iter().map(str::to_owned));
            tables.push(TableBlueprint::new(&j.link_table, cols, link));
        }
        if let Some(a) = self.audit() {
            let table = qi(&a.audit_table);
            let mut ddl = format!(
                "CREATE TABLE {table} ({} INTEGER PRIMARY KEY, {} TEXT NOT NULL, {} INTEGER NOT NULL",
                qi(&a.event_pk_col),
                qi(&a.event_kind_col),
                qi(&a.event_epoch_col),
            );
            append_fk_columns_def(&mut ddl, &a.owner_fk_cols);
            append_fk_constraint(&mut ddl, &a.owner_fk_cols, &world.primary_table);
            ddl.push_str(");\n");
            for op in ["UPDATE", "DELETE"] {
                writeln!(
                    ddl,
                    "CREATE TRIGGER {} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT, 'append-only history'); END;",
                    qi(&format!("{}_{op}", a.audit_table)),
                )
                .unwrap();
            }
            let key_names: Vec<_> = a.owner_fk_cols.names().into_iter().map(qi).collect();
            let cols = key_names.join(", ");
            let values = key_names
                .iter()
                .map(|k| format!("NEW.{k}"))
                .collect::<Vec<_>>()
                .join(", ");
            let timestamp = qi(&a.archived_at_col);
            writeln!(
                ddl,
                "CREATE TRIGGER {} AFTER UPDATE OF {timestamp} ON {} WHEN OLD.{timestamp} IS NULL AND NEW.{timestamp} IS NOT NULL BEGIN INSERT INTO {table} ({cols}, {}, {}) VALUES ({values}, {}, NEW.{timestamp}); END;",
                qi(&format!("{}_log", a.audit_table)),
                qi(&world.primary_table),
                qi(&a.event_kind_col),
                qi(&a.event_epoch_col),
                sql_str(&a.archive_kind),
            )
            .unwrap();
            let mut names = vec![
                a.event_pk_col.clone(),
                a.event_kind_col.clone(),
                a.event_epoch_col.clone(),
            ];
            names.extend(a.owner_fk_cols.names().into_iter().map(str::to_owned));
            tables.push(TableBlueprint::new(&a.audit_table, names, ddl));
        }
    }

    pub(super) fn seed_extras(&self, world: &ProceduralSqlWorld, sql: &mut String) {
        if let Some(j) = self.junction() {
            let mut rights = std::collections::BTreeMap::new();
            for l in j.links.iter().chain(std::iter::once(&j.insert)) {
                rights.insert(l.right_id, &l.right_label);
            }
            for (id, label) in rights {
                writeln!(
                    sql,
                    "INSERT INTO {} VALUES ({id}, {}, {});",
                    qi(&j.right_table),
                    sql_str(label),
                    i64::from(id != j.unlink.right_id),
                )
                .unwrap();
            }
            let mut cols = j
                .left_fk_cols
                .names()
                .into_iter()
                .map(qi)
                .collect::<Vec<_>>();
            cols.extend([qi(&j.right_fk_col), qi(&j.weight_col)]);
            for link in &j.links {
                let mut values = key_sql_literals(&world.primary_rows[&link.owner].key);
                values.extend([link.right_id.to_string(), link.weight.to_string()]);
                writeln!(
                    sql,
                    "INSERT INTO {} ({}) VALUES ({});",
                    qi(&j.link_table),
                    cols.join(", "),
                    values.join(", "),
                )
                .unwrap();
            }
        }
        if let Some(a) = self.audit() {
            let key = &world.primary_rows[&a.archived_owner].key;
            writeln!(
                sql,
                "UPDATE {} SET {} = {} WHERE {};",
                qi(&world.primary_table),
                qi(&a.archived_at_col),
                a.archived_epoch,
                world.pk.where_eq(key, world.spec.quoting),
            )
            .unwrap();
        }
    }

    pub(super) fn add_literals(&self, slugs: &mut BTreeSet<String>) {
        if let Some(j) = self.junction() {
            slugs.extend(
                j.links
                    .iter()
                    .chain(std::iter::once(&j.insert))
                    .map(|l| l.right_label.to_ascii_lowercase()),
            );
        }
        if let Some(a) = self.audit() {
            slugs.insert(a.archive_kind.to_ascii_lowercase());
        }
    }
}
