//! Deterministic row seeding, entity ordering, and drift target accessors for [`ProceduralSqlWorld`].

use crate::procedural_sql::lexicon::{domain_pack, facet_seed_sql_literal, mix64, WorldPartition};
use crate::procedural_sql::{MidLedgerId, MidStatus, PrimaryEntityId};
use super::{format_real_sql, key_sql_literals, qi, sql_str, ProceduralSqlWorld};

impl ProceduralSqlWorld {
    /// Generate deterministic edge-case `INSERT` statements for the world, including typed
    /// non-zero values across all operational facet and distractor columns.
    #[must_use]
    pub fn seed_sql(&self) -> String {
        if let Some(sql) = self.operational_seeds() {
            return sql.to_owned();
        }
        let mut sql = String::new();
        let part = self.spec.partition;
        let mut p_cols: Vec<String> = self.pk.names().into_iter().map(qi).collect();
        p_cols.extend([
            qi(&self.handle_col),
            qi(&self.group_col),
            qi(&self.metric_col),
            qi(&self.rate_col),
        ]);
        if let Some(q) = &self.quoted_extras {
            p_cols.push(qi(&q.order_kw_col));
            p_cols.push(qi(&q.check_kw_col));
        }
        if let Some(r) = &self.nullable_real_cols {
            p_cols.push(qi(&r.offset_col));
            p_cols.push(qi(&r.drift_col));
            p_cols.push(qi(&r.stamp_col));
        }
        p_cols.extend(self.primary_facet_cols.iter().map(|c| qi(c)));
        let col_list = p_cols.join(", ");

        // Insert in physical PK order across all storage kinds so table scans respect `NeedleDepth`.
        let mut ordered_primary_rows: Vec<_> = self
            .primary_rows
            .values()
            .chain(&self.haystack_rows)
            .collect();
        ordered_primary_rows.sort_by(|a, b| a.key.cmp(&b.key));
        for (chunk_idx, chunk) in ordered_primary_rows.chunks(64).enumerate() {
            let tuples: Vec<String> = chunk
                .iter()
                .enumerate()
                .map(|(in_chunk, row)| {
                    let row_idx = chunk_idx * 64 + in_chunk;
                    let mut vals = key_sql_literals(&row.key);
                    vals.push(sql_str(&row.handle));
                    vals.push(sql_str(&row.group_val));
                    vals.push(row.metric_val.to_string());
                    vals.push(row.rate_val.to_string());
                    if self.quoted_extras.is_some() {
                        vals.push(row.order_rank.to_string());
                        vals.push(sql_str(&row.check_val));
                    }
                    if self.nullable_real_cols.is_some() {
                        vals.push(
                            row.offset_real
                                .map_or_else(|| "NULL".to_string(), format_real_sql),
                        );
                        vals.push(format_real_sql(row.drift_real));
                        vals.push(
                            row.stamp_val
                                .as_deref()
                                .map_or_else(|| "NULL".to_string(), sql_str),
                        );
                    }
                    for (f_slot, f_col) in self.primary_facet_cols.iter().enumerate() {
                        vals.push(facet_seed_sql_literal(
                            part,
                            f_col,
                            f_slot,
                            self.spec.seed ^ 0x0A01,
                            row_idx,
                        ));
                    }
                    format!("({})", vals.join(", "))
                })
                .collect();
            sql.push_str(&format!(
                "INSERT INTO {} ({col_list}) VALUES {};\n",
                qi(&self.primary_table),
                tuples.join(", ")
            ));
        }

        if let Some(child) = self.child_schema() {
            let mut c_cols = vec![qi(&child.pk_col)];
            c_cols.extend(child.fk_cols.names().into_iter().map(qi));
            c_cols.push(qi(&child.counted_col));
            c_cols.push(qi(&child.note_col));
            c_cols.extend(child.facet_cols.iter().map(|c| qi(c)));
            let c_col_list = c_cols.join(", ");

            let pack = domain_pack(part, self.spec.domain_index);
            let parents = [
                PrimaryEntityId::BASELINE_ALPHA,
                PrimaryEntityId::BASELINE_ALPHA,
                PrimaryEntityId::BASELINE_BETA,
                self.drift_parent_role(),
            ];
            // Split `BASELINE_ALPHA`'s two child rows cleanly so `part_a + part_b == alpha.metric_val`
            // while `drift_parent_role()` (`!= ALPHA, BETA, UNREFERENCED_TARGET`) has a single child row
            // exceeding its parent metric. Thus `JOIN`, `HAVING SUM`, `HAVING MAX`, scalar subquery,
            // and `SummaryView` (`SUM`) all agree 100% on the exact 1 drifted parent and target value!
            let alpha_metric = self.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].metric_val;
            let alpha_part_a = (alpha_metric / 2).max(1);
            let alpha_part_b = (alpha_metric - alpha_part_a).max(1);
            let counts = [
                alpha_part_a,
                alpha_part_b,
                self.primary_rows[&PrimaryEntityId::BASELINE_BETA].metric_val,
                self.drift_counted_value(),
            ];
            let mut child_roles = [0, 1, 2, 3];
            let ranks = self.layout.child_ranks;
            child_roles.sort_by_key(|&role| ranks[role]);
            for (row_idx, role) in child_roles.into_iter().enumerate() {
                let rank = ranks[role];
                let cid = self.child_base_id + 1 + rank as i64;
                let parent_key = &self.primary_rows[&parents[role]].key;
                let counted = counts[role];
                let note = pack.child_note_literal(["a", "b", "c", "d"][rank]);
                let mut vals = vec![cid.to_string()];
                vals.extend(key_sql_literals(parent_key));
                vals.push(counted.to_string());
                vals.push(sql_str(&note));
                for (f_slot, f_col) in child.facet_cols.iter().enumerate() {
                    vals.push(facet_seed_sql_literal(
                        part,
                        f_col,
                        f_slot,
                        self.spec.seed ^ 0x0B02,
                        row_idx,
                    ));
                }
                sql.push_str(&format!(
                    "INSERT INTO {} ({c_col_list}) VALUES ({});\n",
                    qi(&child.table_name),
                    vals.join(", ")
                ));
            }
        }

        if let Some(star) = self.star_schema() {
            let mut m_cols = vec![qi(&star.mid_pk_col)];
            m_cols.extend(star.mid_fk_cols.names().into_iter().map(qi));
            m_cols.push(qi(&star.mid_status_col));
            m_cols.push(qi(&star.mid_stamp_col));
            m_cols.extend(star.mid_facet_cols.iter().map(|c| qi(c)));
            let m_col_list = m_cols.join(", ");
            let dates = self.mid_dates();
            let mut ids = MidLedgerId::ALL;
            ids.sort_by_key(|&id| self.mid_id(id));
            for (row_idx, id) in ids.into_iter().enumerate() {
                let mid_id = self.mid_id(id);
                let (parent, status, _) = id.initial();
                let parent_key = &self.primary_rows[&parent].key;
                let status = match status {
                    MidStatus::Open => &star.mid_open_val,
                    MidStatus::Settled => &star.mid_settled_val,
                    MidStatus::Voided => &star.mid_void_val,
                };
                let dt = &dates[self.layout.mid_ranks[&id]];
                let mut vals = vec![mid_id.to_string()];
                vals.extend(key_sql_literals(parent_key));
                vals.push(sql_str(status));
                vals.push(sql_str(dt));
                for (f_slot, f_col) in star.mid_facet_cols.iter().enumerate() {
                    vals.push(facet_seed_sql_literal(
                        part,
                        f_col,
                        f_slot,
                        self.spec.seed ^ 0x0C03,
                        row_idx,
                    ));
                }
                sql.push_str(&format!(
                    "INSERT INTO {} ({m_col_list}) VALUES ({});\n",
                    qi(&star.mid_table),
                    vals.join(", ")
                ));
            }

            let [item_a, item_b, item_c, _] = self.leaf_item_codes();
            let mut l_cols = vec![
                qi(&star.leaf_pk_col),
                qi(&star.leaf_mid_fk_col),
                qi(&star.leaf_item_col),
                qi(&star.leaf_qty_col),
                qi(&star.leaf_unit_col),
            ];
            l_cols.extend(star.leaf_facet_cols.iter().map(|c| qi(c)));
            let l_col_list = l_cols.join(", ");
            let unit_base = 120 + ((mix64(self.spec.seed, 0x1EAF) % 8) as i64) * 35;
            let leaf_rows = [
                (
                    self.leaf_base_id + 1,
                    self.mid_id(MidLedgerId::AlphaOperating),
                    item_a.as_str(),
                    3,
                    unit_base + 180,
                ),
                (
                    self.leaf_base_id + 2,
                    self.mid_id(MidLedgerId::AlphaOperating),
                    item_b.as_str(),
                    2,
                    unit_base + 40,
                ),
                (
                    self.leaf_base_id + 3,
                    self.mid_id(MidLedgerId::AlphaSettled),
                    item_a.as_str(),
                    2,
                    unit_base + 180,
                ),
                (
                    self.leaf_base_id + 4,
                    self.mid_id(MidLedgerId::BetaOperating),
                    item_b.as_str(),
                    4,
                    unit_base,
                ),
                (
                    self.leaf_base_id + 5,
                    self.mid_id(MidLedgerId::BetaOperating),
                    item_c.as_str(),
                    1,
                    unit_base + 95,
                ),
                (
                    self.leaf_base_id + 6,
                    self.mid_id(MidLedgerId::BetaVoided),
                    item_c.as_str(),
                    2,
                    unit_base + 95,
                ),
            ];
            for (row_idx, (lid, mid_fk, item, qty, unit)) in leaf_rows.into_iter().enumerate() {
                let mut vals = vec![
                    lid.to_string(),
                    mid_fk.to_string(),
                    sql_str(item),
                    qty.to_string(),
                    unit.to_string(),
                ];
                for (f_slot, f_col) in star.leaf_facet_cols.iter().enumerate() {
                    vals.push(facet_seed_sql_literal(
                        part,
                        f_col,
                        f_slot,
                        self.spec.seed ^ 0x0D04,
                        row_idx,
                    ));
                }
                sql.push_str(&format!(
                    "INSERT INTO {} ({l_col_list}) VALUES ({});\n",
                    qi(&star.leaf_table),
                    vals.join(", "),
                ));
            }
        }

        for (idx, d) in self.distractors.iter().enumerate() {
            let table_seed = mix64(self.spec.seed, 0xd150 + idx as u64);
            let count = (3 + table_seed % 3) as usize;
            let mut columns = vec![qi(&d.pk_col)];
            columns.extend(d.facet_cols.iter().map(|name| qi(name)));
            let tuples: Vec<_> = (0..count)
                .map(|row| {
                    let pk = 101 + table_seed % 893 + 7 * row as u64;
                    let mut values = vec![pk.to_string()];
                    for (f_slot, f_col) in d.facet_cols.iter().enumerate() {
                        values.push(facet_seed_sql_literal(
                            part, f_col, f_slot, table_seed, row,
                        ));
                    }
                    format!("({})", values.join(", "))
                })
                .collect();
            sql.push_str(&format!(
                "INSERT INTO {} ({}) VALUES {};\n",
                qi(&d.table_name),
                columns.join(", "),
                tuples.join(", ")
            ));
        }

        self.catalog.graph.seed_extras(self, &mut sql);
        sql
    }

    /// Candidate order in the diagnostic SELECT ordered by the complete primary key.
    #[must_use]
    pub fn sorted_candidate_ids(&self) -> Vec<PrimaryEntityId> {
        let mut slots: Vec<_> = self
            .primary_rows
            .iter()
            .filter(|(_, row)| row.handle == self.cluster_handle)
            .map(|(&id, _)| id)
            .collect();
        slots.sort_by_key(|&slot| &self.primary_rows[&slot].key);
        slots
    }

    pub(crate) fn leaf_item_codes(&self) -> [String; 4] {
        let pack = domain_pack(self.spec.partition, self.spec.domain_index);
        let tag = pack.leaf_item_tag;
        let base = 10 + ((mix64(self.spec.seed, 0x1EA0) % 70) as usize);
        [
            format!("{}-{tag}-{}", pack.slug_prefix, base),
            format!("{}-{tag}-{}", pack.slug_prefix, base + 3),
            format!("{}-{tag}-{}", pack.slug_prefix, base + 7),
            format!("{}-{tag}-ADD", pack.slug_prefix),
        ]
    }

    pub(super) fn mid_dates(&self) -> [String; 6] {
        let day_shift = (mix64(self.spec.seed, 0xDA7E) % 5) as u8;
        let month = match self.spec.partition {
            WorldPartition::CalibrationTrain => "2026-04",
            WorldPartition::HeldOutEval => "2026-02",
        };
        [1u8, 5, 9, 13, 17, 21].map(|d| format!("{month}-{:02}", d + day_shift))
    }

    pub fn mid_id(&self, role: MidLedgerId) -> i64 {
        self.mid_base_id + 1 + self.layout.mid_ranks[&role] as i64
    }

    pub(crate) fn mid_status_and_stamp(&self, role: MidLedgerId) -> (&str, String) {
        let star = self.star_schema().expect("star_schema");
        let (_, status, _) = role.initial();
        let status_str = match status {
            MidStatus::Open => star.mid_open_val.as_str(),
            MidStatus::Settled => star.mid_settled_val.as_str(),
            MidStatus::Voided => star.mid_void_val.as_str(),
        };
        let dates = self.mid_dates();
        (status_str, dates[self.layout.mid_ranks[&role]].clone())
    }

    pub(crate) fn mid_referenced_id(&self) -> i64 {
        self.mid_id(MidLedgerId::AlphaOperating)
    }

    pub(crate) fn mid_empty_open_id(&self) -> i64 {
        self.mid_id(MidLedgerId::AlphaReserve)
    }

    #[must_use]
    pub fn mid_void_id(&self) -> i64 {
        self.mid_id(MidLedgerId::OwnerCleanup)
    }

    #[must_use]
    pub fn drift_parent_role(&self) -> PrimaryEntityId {
        self.layout.drift_role
    }

    #[must_use]
    pub fn drift_counted_value(&self) -> i64 {
        self.primary_rows[&self.drift_parent_role()].metric_val + self.layout.drift_excess
    }

    /// Seed-jittered negative `REAL` drift cutoff for `NullDriftDelete` (`[-1.5, -1.75, -2.0, -2.25, -2.5]`).
    #[must_use]
    pub fn null_drift_cutoff(&self) -> f64 {
        -1.5 - 0.25 * ((mix64(self.spec.seed, 0xD21F_7701) % 5) as f64)
    }

    /// Seed-jittered `REAL` backfill value for `NullOffsetBackfillUpdate` (`[0.0, 0.25, 0.5, 1.0]`).
    #[must_use]
    pub fn backfill_offset_val(&self) -> f64 {
        [0.0, 0.25, 0.5, 1.0][(mix64(self.spec.seed, 0xBACF_1102) % 4) as usize]
    }

    /// Complete SQLite setup script (`PRAGMA foreign_keys = ON;` + DDL + seed rows).
    #[must_use]
    pub fn setup_sql(&self) -> String {
        if let Some(sql) = self.operational_setup_sql() {
            return sql;
        }
        format!(
            "PRAGMA foreign_keys = ON;\n{}{}",
            self.ddl_sql(),
            self.seed_sql()
        )
    }
}
