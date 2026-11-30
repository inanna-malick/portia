//! Identifier and string-literal extraction (`WorldIdentifierInventory`) for strict partition
//! disjointness verification (`CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite`).

use crate::procedural_sql::lexicon::{
    domain_pack, extend_facet_text_slugs, WorldIdentifierInventory,
};
use super::{PrimaryKeyValue, ProceduralSqlWorld};

impl ProceduralSqlWorld {
    /// Extract every lowercased table name, column name, and string literal/slug for
    /// strict partition disjointness verification (`CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite`).
    #[must_use]
    pub fn identifier_inventory(&self) -> WorldIdentifierInventory {
        if let Some(inventory) = self.operational_inventory() {
            return inventory.clone();
        }
        let mut inv = WorldIdentifierInventory::default();
        let part = self.spec.partition;

        for t in self.all_table_names() {
            inv.tables_lower.insert(t.to_ascii_lowercase());
        }
        for table in &self.catalog.tables {
            inv.columns_lower
                .extend(table.columns.iter().map(|name| name.to_ascii_lowercase()));
        }
        for view in &self.catalog.views {
            inv.columns_lower
                .insert(view.aggregate_col.to_ascii_lowercase());
        }

        self.catalog.graph.add_literals(&mut inv.slugs_lower);

        for (slot, col) in self.primary_facet_cols.iter().enumerate() {
            extend_facet_text_slugs(part, col, slot, &mut inv.slugs_lower);
        }
        if let Some(q) = &self.quoted_extras {
            inv.slugs_lower.extend(
                [
                    &q.check_passed_val,
                    &q.check_pending_val,
                    &q.check_reverified_val,
                ]
                .into_iter()
                .map(|s| s.to_ascii_lowercase()),
            );
        }
        if let Some(ch) = self.child_schema() {
            let pack = domain_pack(part, self.spec.domain_index);
            for suffix in ["a", "b", "c", "d"] {
                inv.slugs_lower
                    .insert(pack.child_note_literal(suffix).to_ascii_lowercase());
            }
            for (slot, col) in ch.facet_cols.iter().enumerate() {
                extend_facet_text_slugs(part, col, slot, &mut inv.slugs_lower);
            }
        }
        if let Some(st) = self.star_schema() {
            inv.slugs_lower
                .extend(self.mid_dates().into_iter().map(|s| s.to_ascii_lowercase()));
            for s in [&st.mid_open_val, &st.mid_settled_val, &st.mid_void_val] {
                inv.slugs_lower.insert(s.to_ascii_lowercase());
            }
            for item in self.leaf_item_codes() {
                inv.slugs_lower.insert(item.to_ascii_lowercase());
            }
            for (slot, col) in st.mid_facet_cols.iter().enumerate() {
                extend_facet_text_slugs(part, col, slot, &mut inv.slugs_lower);
            }
            for (slot, col) in st.leaf_facet_cols.iter().enumerate() {
                extend_facet_text_slugs(part, col, slot, &mut inv.slugs_lower);
            }
        }
        for d in &self.distractors {
            for (slot, col) in d.facet_cols.iter().enumerate() {
                extend_facet_text_slugs(part, col, slot, &mut inv.slugs_lower);
            }
        }
        for row in self.primary_rows.values().chain(&self.haystack_rows) {
            match &row.key {
                PrimaryKeyValue::Composite { k1, .. } => {
                    inv.slugs_lower.insert(k1.to_ascii_lowercase());
                }
                PrimaryKeyValue::TextSlug(s) => {
                    inv.slugs_lower.insert(s.to_ascii_lowercase());
                }
                PrimaryKeyValue::Single(_) => {}
            }
            inv.slugs_lower.insert(row.handle.to_ascii_lowercase());
            inv.slugs_lower.insert(row.group_val.to_ascii_lowercase());
            inv.slugs_lower.insert(row.check_val.to_ascii_lowercase());
            if let Some(st) = &row.stamp_val {
                inv.slugs_lower.insert(st.to_ascii_lowercase());
            }
        }
        for s in &self.identifier_swarm.identifiers {
            inv.slugs_lower.insert(s.to_ascii_lowercase());
        }
        for key in [&self.missing_key, &self.base_insert_key] {
            match key {
                PrimaryKeyValue::Composite { k1, .. } => {
                    inv.slugs_lower.insert(k1.to_ascii_lowercase());
                }
                PrimaryKeyValue::TextSlug(s) => {
                    inv.slugs_lower.insert(s.to_ascii_lowercase());
                }
                PrimaryKeyValue::Single(_) => {}
            }
        }
        inv.slugs_lower
            .insert(self.dormant_group.to_ascii_lowercase());
        inv.slugs_lower
            .insert(self.base_insert_handle.to_ascii_lowercase());
        inv.slugs_lower
            .insert(self.backfill_stamp.to_ascii_lowercase());
        inv
    }
}
