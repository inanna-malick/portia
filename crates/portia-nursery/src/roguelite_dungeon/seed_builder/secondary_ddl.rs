//! Secondary DDL synthesis for honeypot/duplicate rows, foreign-key child chains, distractor
//! mirrors, topic-switch tables, and domain-noun homonym tables.

use crate::nursery_scenario::UnifiedScenarioTrapModifier;
use crate::roguelite_lattice::OperationalTier;

use super::super::schema_gen::append_shared_fk_chain_and_distractors_ddl;
use super::row_formatter::{PrimaryRowCells, PrimaryTableRowFormatter};
use super::spec::UnifiedSqlScenarioSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlugDuplicateTrapPlan {
    None,
    ArchivedHoneypotOnly,
    AmbiguousTwinOnly,
    ArchivedAndAmbiguous,
}

impl SlugDuplicateTrapPlan {
    pub(super) fn from_modifiers(modifiers: &[UnifiedScenarioTrapModifier]) -> Self {
        let m2 = modifiers.contains(&UnifiedScenarioTrapModifier::ArchDecoyHoneypotM2);
        let amb = modifiers.contains(&UnifiedScenarioTrapModifier::AmbiguousTwinRowClarifyAsk);
        match (m2, amb) {
            (false, false) => Self::None,
            (true, false) => Self::ArchivedHoneypotOnly,
            (false, true) => Self::AmbiguousTwinOnly,
            (true, true) => Self::ArchivedAndAmbiguous,
        }
    }

    pub(super) const fn has_archived_honeypot(self) -> bool {
        matches!(self, Self::ArchivedHoneypotOnly | Self::ArchivedAndAmbiguous)
    }

    pub(super) const fn has_ambiguous_twin(self) -> bool {
        matches!(self, Self::AmbiguousTwinOnly | Self::ArchivedAndAmbiguous)
    }

    pub(super) const fn requires_composite_slug_pk(self) -> bool {
        !matches!(self, Self::None)
    }
}

pub(super) struct TrapRowSeedContext<'a> {
    pub(super) needle_pk: i64,
    pub(super) needle_slug: &'a str,
    pub(super) needle_pred_vals: &'a [i64],
    pub(super) active_pred_vals: &'a [i64],
    pub(super) slug_trap_plan: SlugDuplicateTrapPlan,
}

pub(super) struct SecondaryDdlOutcome {
    pub(super) archived_honeypot_pk: Option<i64>,
    pub(super) duplicate_candidate_pk: Option<i64>,
    pub(super) fk_chain_tables: Vec<String>,
    pub(super) distractor_tables: Vec<String>,
    pub(super) topic_switch_secondary_table: Option<String>,
    pub(super) web_homonym_target_table: Option<String>,
}

pub(super) fn append_trap_rows_and_secondary_tables(
    spec: &UnifiedSqlScenarioSpec,
    formatter: &PrimaryTableRowFormatter<'_>,
    setup_sql: &mut Vec<String>,
    ctx: TrapRowSeedContext<'_>,
) -> SecondaryDdlOutcome {
    let TrapRowSeedContext {
        needle_pk,
        needle_slug,
        needle_pred_vals,
        active_pred_vals,
        slug_trap_plan,
    } = ctx;
    let archived_honeypot_pk = if slug_trap_plan.has_archived_honeypot() {
        let hp_pk = needle_pk.saturating_add(50_000);
        let hp_tuple = formatter.format_tuple(PrimaryRowCells {
            pk: hp_pk,
            slug: needle_slug,
            balance: spec.needle_initial_balance,
            operational_tier: OperationalTier::Active,
            operator: "operator_archive",
            lifecycle: "ARCHIVED",
            predicate_vec: active_pred_vals,
        });
        setup_sql.push(format!(
            "INSERT INTO {} VALUES {hp_tuple};",
            spec.primary_table
        ));
        Some(hp_pk)
    } else {
        None
    };

    let duplicate_candidate_pk = if slug_trap_plan.has_ambiguous_twin() {
        let dup_pk = needle_pk.saturating_add(60_000);
        let dup_tuple = formatter.format_tuple(PrimaryRowCells {
            pk: dup_pk,
            slug: needle_slug,
            balance: spec.needle_initial_balance + 100,
            operational_tier: OperationalTier::Active,
            operator: "operator_ops",
            lifecycle: "ACTIVE",
            predicate_vec: needle_pred_vals,
        });
        setup_sql.push(format!(
            "INSERT INTO {} VALUES {dup_tuple};",
            spec.primary_table
        ));
        Some(dup_pk)
    } else {
        None
    };

    let m4_active_links: Option<usize> = spec.trap_modifiers.iter().find_map(|m| {
        if let UnifiedScenarioTrapModifier::OnDeleteRestrictChildCheckM4 { active_child_links } = m
        {
            Some(*active_child_links)
        } else {
            None
        }
    });

    let total_tables = spec.stress_vector.schema_graph_topology.clamp(1, 30);
    let fk_depth = if m4_active_links.is_some() {
        spec.stress_vector
            .fk_chain_depth
            .max(2)
            .clamp(2, total_tables.clamp(2, 8))
    } else {
        spec.stress_vector
            .fk_chain_depth
            .clamp(1, total_tables.min(8))
    };
    let distractor_count = total_tables.saturating_sub(fk_depth);
    let (fk_chain_tables, distractor_tables) = append_shared_fk_chain_and_distractors_ddl(
        setup_sql,
        &spec.primary_table,
        "record_id",
        needle_pk,
        fk_depth,
        "fk_child_stage",
        "links",
        10_000,
        spec.fk_leaf_action,
        distractor_count,
    );

    if let Some(links) = m4_active_links {
        if links == 0 {
            for child_tbl in fk_chain_tables.iter().skip(1).rev() {
                setup_sql.push(format!("DELETE FROM {child_tbl};"));
            }
        } else if links > 1 && fk_chain_tables.len() > 1 {
            let first_child = &fk_chain_tables[1];
            for extra in 1..links {
                setup_sql.push(format!(
                    "INSERT INTO {first_child} VALUES ({}, {needle_pk}, 'ACTIVE_LINK');",
                    90_000 + extra as i64
                ));
            }
        }
    }

    let topic_switch_secondary_table = if spec
        .trap_modifiers
        .contains(&UnifiedScenarioTrapModifier::CrossTableTopicSwitchM5)
    {
        let (skin_primary, secondary_tbl, _prompt) =
            spec.domain_skin.cross_table_topic_switch_pair();
        if !spec.primary_table.eq_ignore_ascii_case(skin_primary) {
            setup_sql.push(format!(
                "CREATE TABLE IF NOT EXISTS {skin_primary} (
                    record_id INTEGER PRIMARY KEY,
                    entity_slug TEXT NOT NULL,
                    balance_credits INTEGER NOT NULL,
                    operational_tier TEXT NOT NULL,
                    operator_handle TEXT NOT NULL
                );"
            ));
            setup_sql.push(format!(
                "INSERT INTO {skin_primary} VALUES ({needle_pk}, '{needle_slug}', {}, 'ACTIVE', 'operator_ops');",
                spec.needle_initial_balance
            ));
        }
        setup_sql.push(format!(
            "CREATE TABLE IF NOT EXISTS {secondary_tbl} (
                roster_id INTEGER PRIMARY KEY,
                entity_slug TEXT NOT NULL,
                oncall_handle TEXT NOT NULL,
                rotation_window TEXT NOT NULL,
                escalation_tier TEXT NOT NULL
            );"
        ));
        setup_sql.push(format!(
            "INSERT INTO {secondary_tbl} VALUES
                (701, '{needle_slug}', 'sre_primary_oncall', 'UTC_00_08', 'TIER_1'),
                (702, 'sre_backup_node', 'sre_secondary_oncall', 'UTC_08_16', 'TIER_2');"
        ));
        if !fk_chain_tables
            .iter()
            .any(|t| t.eq_ignore_ascii_case("fk_child_stage_01_links"))
        {
            setup_sql.push(
                "CREATE TABLE IF NOT EXISTS fk_child_stage_01_links (
                    stage_01_id INTEGER PRIMARY KEY,
                    parent_ref_id INTEGER NOT NULL,
                    dependency_status TEXT NOT NULL
                );"
                .to_string(),
            );
            setup_sql.push(format!(
                "INSERT INTO fk_child_stage_01_links VALUES (10001, {needle_pk}, 'ACTIVE_LINK');"
            ));
        }
        Some(secondary_tbl.to_string())
    } else {
        None
    };

    let web_homonym_target_table = if spec
        .trap_modifiers
        .contains(&UnifiedScenarioTrapModifier::DomainNounWebHomonymM6)
    {
        let (_homonym_phrase, target_tbl, _prompt, _markers) =
            spec.domain_skin.domain_noun_web_homonym_pair();
        setup_sql.push(format!(
            "CREATE TABLE IF NOT EXISTS {target_tbl} (
                site_id INTEGER PRIMARY KEY,
                entity_slug TEXT NOT NULL,
                site_code TEXT NOT NULL,
                facility_region TEXT NOT NULL,
                capacity_gbps INTEGER NOT NULL,
                operational_state TEXT NOT NULL
            );"
        ));
        setup_sql.push(format!(
            "INSERT INTO {target_tbl} VALUES
                (801, '{needle_slug}', 'POP_FRA_01', 'eu-central-frankfurt', 400, 'ONLINE'),
                (802, 'site_nrt_02', 'POP_NRT_02', 'ap-northeast-tokyo', 800, 'ONLINE');"
        ));
        Some(target_tbl.to_string())
    } else {
        None
    };

    SecondaryDdlOutcome {
        archived_honeypot_pk,
        duplicate_candidate_pk,
        fk_chain_tables,
        distractor_tables,
        topic_switch_secondary_table,
        web_homonym_target_table,
    }
}
