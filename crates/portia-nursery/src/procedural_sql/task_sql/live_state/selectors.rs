//! Sequential insert-key allocation (`next_primary_insert_spec`, `next_child_insert_id`,
//! `next_leaf_insert_id`) and 2-tier Rendezvous (`50% FocalPool | 50% SwarmHaystackWindow`)
//! primary-row selectors on [`LiveWorldState`].

use std::collections::BTreeMap;

use portia_core::SqlScalar;

use super::{LivePrimaryRow, LiveWorldState};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::schema::{qi, PkStorageKind, PrimaryKeyValue, ProceduralSqlWorld};
use crate::procedural_sql::task_sql::TurnSynthCtx;
use crate::procedural_sql::tasks::PrimaryEntityId;

fn hash_pk(key: &PrimaryKeyValue) -> u64 {
    let bytes = match key {
        PrimaryKeyValue::Single(v) => v.to_le_bytes().to_vec(),
        PrimaryKeyValue::TextSlug(s) => s.as_bytes().to_vec(),
        PrimaryKeyValue::Composite { k1, k2 } => {
            let mut b = k1.as_bytes().to_vec();
            b.push(0xFF);
            b.extend_from_slice(&k2.to_le_bytes());
            b
        }
    };
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for byte in bytes {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

impl LiveWorldState {
    #[must_use]
    pub fn next_primary_insert_spec(
        &self,
        world: &ProceduralSqlWorld,
    ) -> (PrimaryKeyValue, String, usize) {
        let mut offset = 0usize;
        loop {
            let seq = offset + 1;
            let cand_key = match &world.base_insert_key {
                PrimaryKeyValue::Single(base) => PrimaryKeyValue::Single(base + offset as i64),
                PrimaryKeyValue::TextSlug(base) => PrimaryKeyValue::TextSlug(if offset == 0 {
                    base.clone()
                } else {
                    format!("{base}-{offset}")
                }),
                PrimaryKeyValue::Composite { k1, k2 } => PrimaryKeyValue::Composite {
                    k1: k1.clone(),
                    k2: k2 + offset as i64,
                },
            };
            let cand_handle = format!("{}-{seq:02}", world.base_insert_handle);
            if !self.primary_exists(&cand_key) && !self.handle_counts.contains_key(&cand_handle) {
                return (cand_key, cand_handle, seq);
            }
            offset += 1;
        }
    }

    #[must_use]
    pub fn next_child_insert_id(&self, world: &ProceduralSqlWorld) -> (i64, i64) {
        let ch = world.child_schema().expect("inhabited child_schema");
        let floor = world.child_base_id + 500;
        let sql = format!(
            "SELECT COALESCE(MAX({}), {floor}) FROM {};",
            qi(&ch.pk_col),
            qi(&ch.table_name)
        );
        let SqlScalar::Int(curr_max) = self.query(&sql).rows[0][0] else {
            panic!("expected int child max");
        };
        let next_id = curr_max.max(floor) + 1;
        (next_id, (next_id - floor).max(1))
    }

    #[must_use]
    pub fn next_leaf_insert_id(&self, world: &ProceduralSqlWorld) -> (i64, i64) {
        let st = world.star_schema().expect("inhabited star_schema");
        let floor = world.leaf_base_id + 500;
        let sql = format!(
            "SELECT COALESCE(MAX({}), {floor}) FROM {};",
            qi(&st.leaf_pk_col),
            qi(&st.leaf_table)
        );
        let SqlScalar::Int(curr_max) = self.query(&sql).rows[0][0] else {
            panic!("expected int leaf max");
        };
        let next_id = curr_max.max(floor) + 1;
        (next_id, (next_id - floor).max(1))
    }

    fn pick_rendezvous(
        &self,
        world: &ProceduralSqlWorld,
        candidates: Vec<LivePrimaryRow>,
        turn_seed: u64,
        salt: u64,
    ) -> Option<LivePrimaryRow> {
        if candidates.is_empty() {
            return None;
        }
        let needle_target = world
            .spec
            .stress_vector
            .needle_depth
            .needle_row_index(candidates.len().max(world.spec.haystack_row_count));
        let mut focal = Vec::new();
        let mut haystack = Vec::new();
        for row in candidates {
            if row.is_focal {
                focal.push(row);
            } else {
                haystack.push(row);
            }
        }
        haystack.sort_by_key(|r| r.scan_idx.abs_diff(needle_target));
        haystack.truncate(8);
        let use_haystack = !haystack.is_empty()
            && (focal.is_empty() || mix64(turn_seed, salt ^ 0x71E2_5050) % 2 == 1);
        let pool = if use_haystack { &haystack } else { &focal };
        pool.iter()
            .min_by_key(|row| mix64(turn_seed ^ salt, hash_pk(&row.key)))
            .cloned()
    }

    fn fallback_slot(&self, world: &ProceduralSqlWorld, slot: PrimaryEntityId) -> LivePrimaryRow {
        let want_key = &world.primary_rows[&slot].key;
        self.primary_row(want_key)
            .filter(|r| !r.archived)
            .cloned()
            .or_else(|| self.active_primary_rows().into_iter().next())
            .expect("at least one active primary row")
    }

    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn select_primary_target_with_default(
        &self,
        world: &ProceduralSqlWorld,
        ctx: TurnSynthCtx<'_>,
        salt: u64,
        preserve_composite_sibling: bool,
        default_slot: PrimaryEntityId,
    ) -> LivePrimaryRow {
        if ctx.opening_hint == 0 {
            return self.fallback_slot(world, default_slot);
        }
        let mut rows = self.active_primary_rows();
        if preserve_composite_sibling
            && world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid
        {
            let mut k1_counts = BTreeMap::<String, usize>::new();
            for r in &rows {
                if let PrimaryKeyValue::Composite { k1, .. } = &r.key {
                    *k1_counts.entry(k1.clone()).or_default() += 1;
                }
            }
            let shared: Vec<_> = rows
                .iter()
                .filter(|r| match &r.key {
                    PrimaryKeyValue::Composite { k1, .. } => {
                        k1_counts.get(k1).copied().unwrap_or(0) >= 2
                    }
                    PrimaryKeyValue::Single(_) | PrimaryKeyValue::TextSlug(_) => true,
                })
                .cloned()
                .collect();
            if !shared.is_empty() {
                rows = shared;
            }
        }
        self.pick_rendezvous(world, rows, ctx.turn_seed(), salt)
            .unwrap_or_else(|| self.fallback_slot(world, default_slot))
    }

    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn select_primary_target(
        &self,
        world: &ProceduralSqlWorld,
        ctx: TurnSynthCtx<'_>,
        salt: u64,
        preserve_composite_sibling: bool,
    ) -> LivePrimaryRow {
        self.select_primary_target_with_default(
            world,
            ctx,
            salt,
            preserve_composite_sibling,
            PrimaryEntityId::BASELINE_ALPHA,
        )
    }

    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn select_unique_handle_target(
        &self,
        world: &ProceduralSqlWorld,
        ctx: TurnSynthCtx<'_>,
        salt: u64,
    ) -> LivePrimaryRow {
        let rows = self.unique_handle_active_rows();
        if ctx.opening_hint == 0 {
            let alpha_key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
            if let Some(alpha) = rows.iter().find(|r| &r.key == alpha_key) {
                return alpha.clone();
            }
            return rows.into_iter().next().expect("inhabited unique-handle row");
        }
        self.pick_rendezvous(world, rows.clone(), ctx.turn_seed(), salt)
            .or_else(|| rows.into_iter().next())
            .expect("inhabited unique-handle row")
    }

    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn select_parent_for_child_insert(
        &self,
        world: &ProceduralSqlWorld,
        ctx: TurnSynthCtx<'_>,
    ) -> LivePrimaryRow {
        let unref_key = &world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key;
        let rows: Vec<_> = self
            .unique_handle_active_rows()
            .into_iter()
            .filter(|r| &r.key != unref_key && !r.offset_missing)
            .collect();
        if ctx.opening_hint == 0 {
            let alpha_key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
            if let Some(alpha) = rows.iter().find(|r| &r.key == alpha_key) {
                return alpha.clone();
            }
        }
        self.pick_rendezvous(world, rows.clone(), ctx.turn_seed(), 0xC811_D004)
            .or_else(|| rows.into_iter().next())
            .unwrap_or_else(|| self.fallback_slot(world, PrimaryEntityId::BASELINE_ALPHA))
    }

    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn select_unreferenced_target(
        &self,
        world: &ProceduralSqlWorld,
        ctx: TurnSynthCtx<'_>,
    ) -> LivePrimaryRow {
        let rows = self.unreferenced_active_rows(world);
        if ctx.opening_hint == 0 {
            let unref_key = &world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key;
            if let Some(u) = rows.iter().find(|r| &r.key == unref_key) {
                return u.clone();
            }
        }
        self.pick_rendezvous(world, rows.clone(), ctx.turn_seed(), 0xD31E_7E01)
            .or_else(|| rows.into_iter().next())
            .expect("inhabited unreferenced row")
    }

    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn select_referenced_parent(
        &self,
        world: &ProceduralSqlWorld,
        ctx: TurnSynthCtx<'_>,
    ) -> LivePrimaryRow {
        let rows = self.referenced_parent_rows(world);
        if ctx.opening_hint == 0 {
            let alpha_key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
            if let Some(alpha) = rows.iter().find(|r| &r.key == alpha_key) {
                return alpha.clone();
            }
        }
        self.pick_rendezvous(world, rows.clone(), ctx.turn_seed(), 0xB10C_4ED1)
            .or_else(|| rows.into_iter().next())
            .expect("inhabited referenced parent")
    }
}
