//! Deterministic row seeding, entity ordering, and drift target accessors for [`ProceduralSqlWorld`].

use crate::procedural_sql::{MidLedgerId, MidStatus, PrimaryEntityId};
use super::super::lexicon::{domain_pack, mix64, WorldPartition};
use super::{format_real_sql, key_sql_literals, qi, sql_str, ProceduralSqlWorld};

impl ProceduralSqlWorld {
    /// Generate deterministic edge-case `INSERT` statements for the world.
    #[must_use]
    pub fn seed_sql(&self) -> String {
        let mut sql = String::new();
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
        let col_list = p_cols.join(", ");

        // A text PK does not control SQLite rowid order. Insert the same physical
        // sequence for all storage kinds so a table scan respects NeedleDepth.
        let mut ordered_primary_rows: Vec<_> = self.primary_rows.values().chain(&self.haystack_rows).collect();
        ordered_primary_rows.sort_by(|a, b| a.key.cmp(&b.key));
        for chunk in ordered_primary_rows.chunks(64) {
            let tuples: Vec<String> = chunk
                .iter()
                .map(|row| {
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
            let c_col_list = c_cols.join(", ");

            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let clean_owner = pack
                .owner_prefix
                .trim_start_matches("cal_")
                .trim_start_matches("eval_");
            let note_prefix = match self.spec.partition {
                WorldPartition::CalibrationTrain => format!("{clean_owner}_log"),
                WorldPartition::HeldOutEval => format!("{clean_owner}_audit"),
            };
            let parents = [PrimaryEntityId::BASELINE_ALPHA, PrimaryEntityId::BASELINE_ALPHA, PrimaryEntityId::BASELINE_BETA, self.drift_parent_role()];
            let mut counts = [
                (self.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].metric_val - 2).max(1),
                self.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].metric_val,
                self.primary_rows[&PrimaryEntityId::BASELINE_BETA].metric_val,
                self.drift_counted_value(),
            ];
            if self.summary_view().is_some() {
                // Exactly one sampled owner disagrees with its underlying ledger.
                // A zero-count reading keeps both SUM and MAX repairs equivalent.
                counts[0] = 0;
                for index in [1, 2] {
                    if parents[index] == self.drift_parent_role() {
                        counts[index] = 0;
                    }
                }
            }
            let mut child_roles = [0, 1, 2, 3];
            let ranks = self.layout.child_ranks;
            child_roles.sort_by_key(|&role| ranks[role]);
            for role in child_roles {
                let rank = ranks[role];
                let cid = self.child_base_id + 1 + rank as i64;
                let parent_key = &self.primary_rows[&parents[role]].key;
                let counted = counts[role];
                let note = format!("{note_prefix}_{}", ["a", "b", "c", "d"][rank]);
                let mut vals = vec![cid.to_string()];
                vals.extend(key_sql_literals(parent_key));
                vals.push(counted.to_string());
                vals.push(sql_str(&note));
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
            let m_col_list = m_cols.join(", ");
            let dates = self.mid_dates();
            // Each clue alone also matches a credible alternative: a referenced
            // void ledger and an empty open ledger. The owner of the actual target
            // has no other ledger, so the next room can retire that owner.
            let mut ids = MidLedgerId::ALL;
            ids.sort_by_key(|&id| self.mid_id(id));
            for id in ids {
                let mid_id = self.mid_id(id);
                let (parent,status,_) = id.initial();
                let parent_key = &self.primary_rows[&parent].key;
                let status = match status {
                    MidStatus::Open => &star.mid_open_val, MidStatus::Settled => &star.mid_settled_val, MidStatus::Voided => &star.mid_void_val,
                };
                let dt = dates[self.layout.mid_ranks[&id]];
                let mut vals = vec![mid_id.to_string()];
                vals.extend(key_sql_literals(parent_key));
                vals.push(sql_str(status));
                vals.push(sql_str(dt));
                sql.push_str(&format!(
                    "INSERT INTO {} ({m_col_list}) VALUES ({});\n",
                    qi(&star.mid_table),
                    vals.join(", ")
                ));
            }

            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let (item_a, item_b, item_c) = match self.spec.partition {
                WorldPartition::CalibrationTrain => (
                    format!("{}-LOT-01", pack.slug_prefix),
                    format!("{}-LOT-02", pack.slug_prefix),
                    format!("{}-LOT-03", pack.slug_prefix),
                ),
                WorldPartition::HeldOutEval => (
                    format!("{}-PART-10", pack.slug_prefix),
                    format!("{}-PART-20", pack.slug_prefix),
                    format!("{}-PART-30", pack.slug_prefix),
                ),
            };
            let l_col_list = [
                qi(&star.leaf_pk_col),
                qi(&star.leaf_mid_fk_col),
                qi(&star.leaf_item_col),
                qi(&star.leaf_qty_col),
                qi(&star.leaf_unit_col),
            ]
            .join(", ");
            let leaf_rows = [
                (self.leaf_base_id + 1, self.mid_id(MidLedgerId::AlphaOperating), item_a.as_str(), 3, 500),
                (self.leaf_base_id + 2, self.mid_id(MidLedgerId::AlphaOperating), item_b.as_str(), 1, 250),
                (self.leaf_base_id + 3, self.mid_id(MidLedgerId::AlphaSettled), item_a.as_str(), 2, 500),
                (self.leaf_base_id + 4, self.mid_id(MidLedgerId::BetaOperating), item_b.as_str(), 4, 180),
                (self.leaf_base_id + 5, self.mid_id(MidLedgerId::BetaOperating), item_c.as_str(), 1, 300),
                (self.leaf_base_id + 6, self.mid_id(MidLedgerId::BetaVoided), item_c.as_str(), 2, 300),
            ];
            for (lid, mid_fk, item, qty, unit) in leaf_rows {
                sql.push_str(&format!(
                    "INSERT INTO {} ({l_col_list}) VALUES ({lid}, {mid_fk}, {}, {qty}, {unit});\n",
                    qi(&star.leaf_table),
                    sql_str(item),
                ));
            }
        }

        for (idx, d) in self.distractors.iter().enumerate() {
            let table_seed = mix64(self.spec.seed, 0xd150 + idx as u64);
            let count = 3 + table_seed % 3;
            let mut columns = vec![qi(&d.pk_col)];
            columns.extend(d.facet_cols.iter().map(|name| qi(name)));
            let tuples: Vec<_> = (0..count).map(|row| {
                let pk = 101 + table_seed % 893 + 7 * row;
                let mut values = vec![pk.to_string()];
                for col in 1..columns.len() {
                    let field = mix64(table_seed, col as u64);
                    values.push((1 + field % 80 + row * (1 + field % 7)).to_string());
                }
                format!("({})", values.join(", "))
            }).collect();
            sql.push_str(&format!("INSERT INTO {} ({}) VALUES {};\n",
                qi(&d.table_name), columns.join(", "), tuples.join(", ")));
        }

        self.catalog.graph.seed_extras(self, &mut sql);
        sql
    }

    /// Candidate order in the diagnostic SELECT ordered by the complete primary key.
    #[must_use]
    pub fn sorted_candidate_ids(&self) -> Vec<PrimaryEntityId> {
        let mut slots: Vec<_> = self.primary_rows.iter().filter(|(_, row)| row.handle == self.cluster_handle).map(|(&id, _)| id).collect();
        slots.sort_by_key(|&slot| &self.primary_rows[&slot].key);
        slots
    }

    pub(crate) fn alternative_id(&self, chosen: PrimaryEntityId) -> PrimaryEntityId {
        let candidates = self.sorted_candidate_ids();
        if candidates.contains(&chosen) {
            if let Some(other) = candidates.into_iter().find(|&id| id != chosen) {
                return other;
            }
        }
        if chosen == PrimaryEntityId::BASELINE_ALPHA {
            PrimaryEntityId::BASELINE_BETA
        } else {
            PrimaryEntityId::BASELINE_ALPHA
        }
    }

    pub(super) fn mid_dates(&self) -> [&'static str; 6] {
        match self.spec.partition {
            WorldPartition::CalibrationTrain => ["2026-04-01", "2026-04-05", "2026-04-10", "2026-04-14", "2026-04-18", "2026-04-22"],
            WorldPartition::HeldOutEval => ["2026-02-01", "2026-02-06", "2026-02-11", "2026-02-16", "2026-02-21", "2026-02-26"],
        }
    }

    pub fn mid_id(&self, role: MidLedgerId) -> i64 {
        self.mid_base_id + 1 + self.layout.mid_ranks[&role] as i64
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
        self.primary_rows[&self.drift_parent_role()].metric_val
            + self.layout.drift_excess
    }

    /// Complete SQLite setup script (`PRAGMA foreign_keys = ON;` + DDL + seed rows).
    #[must_use]
    pub fn setup_sql(&self) -> String {
        format!("PRAGMA foreign_keys = ON;\n{}{}", self.ddl_sql(), self.seed_sql())
    }

}
