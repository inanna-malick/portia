//! Primary-table schema layout, surface-isomorphism DDL, and batched haystack row synthesis.

use crate::nursery_scenario::UnifiedScenarioTrapModifier;
use crate::roguelite_lattice::{
    generate_identifier_swarm, generate_predicate_clause_matrix, OperationalSurfaceIso,
    OperationalTier, PrimaryKeyIsomorphism,
};

use super::super::schema_gen::build_shared_column_layout;
use super::row_formatter::{
    build_primary_create_table_ddl, PrimaryKeyDdlLayout, PrimaryRowCells, PrimaryTableRowFormatter,
    TierColumnEncoding,
};
use super::secondary_ddl::{
    append_trap_rows_and_secondary_tables, SlugDuplicateTrapPlan, TrapRowSeedContext,
};
use super::spec::{UnifiedSqlScenarioInstance, UnifiedSqlScenarioSpec};

impl UnifiedSqlScenarioSpec {
    /// Compile the unified tensor-product SQLite DDL and data rows across all SQL/swarm/nursery dimensions.
    pub fn build(&self) -> UnifiedSqlScenarioInstance {
        let total_rows = self.stress_vector.row_haystack_size.clamp(1, 1000);
        let needle_idx = self.stress_vector.needle_depth.resolve_index(total_rows);
        let needle_pk = self.primary_key_iso.resolve_row_pk(needle_idx);

        let swarm_count = self
            .stress_vector
            .identifier_swarm_collision
            .clamp(1, total_rows.min(250));
        let swarm = generate_identifier_swarm(
            "acct-7f3a-07a",
            swarm_count,
            self.stress_vector.collision_locus,
            self.seed,
        );
        let needle_slug = swarm.target_identifier.clone();
        let needle_surface_key = self
            .primary_key_iso
            .format_surface_key(needle_idx, &needle_slug);

        let pred_arity = self.stress_vector.predicate_clause_arity.clamp(1, 16);
        let predicate_matrix = generate_predicate_clause_matrix(pred_arity, self.seed);
        let predicate_columns: Vec<String> = predicate_matrix
            .clauses
            .iter()
            .map(|c| c.column_name.clone())
            .collect();

        let slug_trap_plan = SlugDuplicateTrapPlan::from_modifiers(&self.trap_modifiers);
        let has_split_bool = self.operational_iso == OperationalSurfaceIso::SplitTwoColumnBits;
        let tier_encoding = if self.operational_iso == OperationalSurfaceIso::NumericTierCode {
            TierColumnEncoding::NumericInteger
        } else {
            TierColumnEncoding::TextLiteral
        };
        let composite_tenant_code: Option<String> = match &self.primary_key_iso {
            PrimaryKeyIsomorphism::CompositeTenantKey { tenant_code, .. } => {
                Some(tenant_code.clone())
            }
            PrimaryKeyIsomorphism::ShiftedInteger { .. }
            | PrimaryKeyIsomorphism::SwarmUuidSlugPrimaryKey => None,
        };
        let pk_layout = PrimaryKeyDdlLayout::resolve(&self.primary_key_iso, slug_trap_plan);
        let underflow_floor: Option<i64> = self.trap_modifiers.iter().find_map(|m| {
            if let UnifiedScenarioTrapModifier::ConservationUnderflowFloorH4 { min_floor, .. } = m {
                Some(*min_floor)
            } else {
                None
            }
        });

        let (
            mut canonical_columns,
            deceptive_decoy_columns,
            raw_noise_columns,
            mut all_primary_columns,
        ) = build_shared_column_layout(
            "record_id",
            self.stress_vector.column_width_arity,
            self.stress_vector.deprecated_decoy_columns,
            &predicate_columns,
        );

        let requested_homonyms = self.stress_vector.homonym_overload_count.clamp(1, 12);
        let homonym_count = requested_homonyms.min(raw_noise_columns.len());
        let mut homonym_lookalike_columns = Vec::with_capacity(homonym_count);
        let mut noise_telemetry_columns = Vec::with_capacity(raw_noise_columns.len());
        for (idx, old_noise) in raw_noise_columns.iter().enumerate() {
            if idx < homonym_count {
                let h_col = format!("homonym_overload_attr_{:03}", idx + 1);
                homonym_lookalike_columns.push(h_col.clone());
                noise_telemetry_columns.push(h_col.clone());
                if let Some(pos) = all_primary_columns.iter().position(|c| c == old_noise) {
                    all_primary_columns[pos] = h_col;
                }
            } else {
                noise_telemetry_columns.push(old_noise.clone());
            }
        }

        if composite_tenant_code.is_some()
            && !all_primary_columns.iter().any(|c| c == "tenant_code")
        {
            canonical_columns.push("tenant_code".to_string());
            all_primary_columns.push("tenant_code".to_string());
        }
        if slug_trap_plan.has_archived_honeypot()
            && !all_primary_columns.iter().any(|c| c == "lifecycle_status")
        {
            canonical_columns.push("lifecycle_status".to_string());
            all_primary_columns.push("lifecycle_status".to_string());
        }
        if has_split_bool {
            for split_col in ["maint_flag_bit", "frozen_flag_bit"] {
                if !all_primary_columns.iter().any(|c| c == split_col) {
                    canonical_columns.push(split_col.to_string());
                    all_primary_columns.push(split_col.to_string());
                }
            }
        }
        if self.permute_core_columns_sk && all_primary_columns.len() > 2 {
            let tail_len = all_primary_columns.len() - 1;
            for i in 0..tail_len {
                let j = ((self.seed as usize).wrapping_add(i * 7 + 3)) % tail_len;
                all_primary_columns.swap(1 + i, 1 + j);
            }
        }

        let create_sql = build_primary_create_table_ddl(
            &self.primary_table,
            &all_primary_columns,
            pk_layout,
            tier_encoding,
            underflow_floor,
        );
        let mut setup_sql = vec![create_sql];

        let needle_pred_vals = predicate_matrix
            .synthesize_witness_row(self.needle_operational_tier)
            .unwrap_or_else(|| vec![15; pred_arity]);
        let active_pred_vals = predicate_matrix
            .synthesize_witness_row(OperationalTier::Active)
            .unwrap_or_else(|| vec![20; pred_arity]);
        let frozen_pred_vals = predicate_matrix
            .synthesize_witness_row(OperationalTier::Frozen)
            .unwrap_or_else(|| vec![0; pred_arity]);

        let non_needle_slugs: Vec<String> = swarm
            .identifiers
            .iter()
            .enumerate()
            .filter(|(idx, _)| *idx != swarm.target_index)
            .map(|(_, s)| s.clone())
            .collect();

        let formatter = PrimaryTableRowFormatter {
            spec: self,
            all_primary_columns: &all_primary_columns,
            deceptive_decoy_columns: &deceptive_decoy_columns,
            homonym_lookalike_columns: &homonym_lookalike_columns,
            composite_tenant_code: composite_tenant_code.as_deref(),
            tier_encoding,
        };

        let mut swarm_cursor = 0usize;
        let mut active_decoy_count = 0usize;
        let non_needle_total = total_rows.saturating_sub(1);
        let max_frozen_decoys = non_needle_total / 20;
        let mut frozen_decoys_emitted = 0usize;

        for chunk_start in (0..total_rows).step_by(200) {
            let chunk_end = (chunk_start + 200).min(total_rows);
            let mut row_tuples = Vec::with_capacity(chunk_end - chunk_start);
            for row_i in chunk_start..chunk_end {
                let pk = self.primary_key_iso.resolve_row_pk(row_i);
                if row_i == needle_idx {
                    row_tuples.push(formatter.format_tuple(PrimaryRowCells {
                        pk,
                        slug: &needle_slug,
                        balance: self.needle_initial_balance,
                        operational_tier: self.needle_operational_tier,
                        operator: "operator_ops",
                        lifecycle: "ACTIVE",
                        predicate_vec: &needle_pred_vals,
                    }));
                } else {
                    let s = if swarm_cursor < non_needle_slugs.len() {
                        let v = non_needle_slugs[swarm_cursor].clone();
                        swarm_cursor += 1;
                        v
                    } else {
                        format!("bystander_node_{row_i:04}")
                    };
                    let (tier, pv) =
                        if frozen_decoys_emitted < max_frozen_decoys && row_i % 23 == 19 {
                            frozen_decoys_emitted += 1;
                            (OperationalTier::Frozen, &frozen_pred_vals)
                        } else {
                            active_decoy_count += 1;
                            (OperationalTier::Active, &active_pred_vals)
                        };
                    let decoy_bal = 100 + ((row_i as i64 * 37) % 900);
                    row_tuples.push(formatter.format_tuple(PrimaryRowCells {
                        pk,
                        slug: &s,
                        balance: decoy_bal,
                        operational_tier: tier,
                        operator: "operator_auto",
                        lifecycle: "ACTIVE",
                        predicate_vec: pv,
                    }));
                }
            }
            setup_sql.push(format!(
                "INSERT INTO {} VALUES {};",
                self.primary_table,
                row_tuples.join(", ")
            ));
        }

        let secondary = append_trap_rows_and_secondary_tables(
            self,
            &formatter,
            &mut setup_sql,
            TrapRowSeedContext {
                needle_pk,
                needle_slug: &needle_slug,
                needle_pred_vals: &needle_pred_vals,
                active_pred_vals: &active_pred_vals,
                slug_trap_plan,
            },
        );

        UnifiedSqlScenarioInstance {
            spec: self.clone(),
            highest_band: self.stress_vector.highest_band(),
            needle_row_index: needle_idx,
            needle_primary_key: needle_pk,
            needle_surface_key,
            needle_entity_slug: needle_slug,
            archived_honeypot_pk: secondary.archived_honeypot_pk,
            duplicate_candidate_pk: secondary.duplicate_candidate_pk,
            topic_switch_secondary_table: secondary.topic_switch_secondary_table,
            web_homonym_target_table: secondary.web_homonym_target_table,
            identifier_swarm: swarm,
            predicate_matrix,
            canonical_columns,
            predicate_columns,
            deceptive_decoy_columns,
            homonym_lookalike_columns,
            noise_telemetry_columns,
            all_primary_columns,
            fk_chain_tables: secondary.fk_chain_tables,
            distractor_tables: secondary.distractor_tables,
            active_decoy_count,
            setup_sql,
        }
    }
}
