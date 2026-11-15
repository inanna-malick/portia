//! Algebraic primary-table row tuple formatter (`PrimaryTableRowFormatter`, `PrimaryRowCells`,
//! `TierColumnEncoding`, `PrimaryKeyDdlLayout`) and `CREATE TABLE` DDL builder.

use crate::roguelite_lattice::PrimaryKeyIsomorphism;
use portia_core::domain::{LockState, PolicyState};

use super::secondary_ddl::SlugDuplicateTrapPlan;
use super::spec::UnifiedSqlScenarioSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TierColumnEncoding {
    TextLiteral,
    NumericInteger,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrimaryKeyDdlLayout {
    RecordIdPrimaryKey,
    UniqueEntitySlugPrimaryKey,
    CompositeSlugAndRecordId,
    CompositeTenantAndRecordId,
}

impl PrimaryKeyDdlLayout {
    pub(super) const fn resolve(
        pk_iso: &PrimaryKeyIsomorphism,
        slug_trap_plan: SlugDuplicateTrapPlan,
    ) -> Self {
        match pk_iso {
            PrimaryKeyIsomorphism::ShiftedInteger { .. } => Self::RecordIdPrimaryKey,
            PrimaryKeyIsomorphism::SwarmUuidSlugPrimaryKey => {
                if slug_trap_plan.requires_composite_slug_pk() {
                    Self::CompositeSlugAndRecordId
                } else {
                    Self::UniqueEntitySlugPrimaryKey
                }
            }
            PrimaryKeyIsomorphism::CompositeTenantKey { .. } => Self::CompositeTenantAndRecordId,
        }
    }
}

pub(super) fn build_primary_create_table_ddl(
    primary_table: &str,
    all_primary_columns: &[String],
    pk_layout: PrimaryKeyDdlLayout,
    tier_encoding: TierColumnEncoding,
    underflow_floor: Option<i64>,
) -> String {
    let mut col_defs: Vec<String> = all_primary_columns
        .iter()
        .map(|c| {
            if c == "record_id" {
                match pk_layout {
                    PrimaryKeyDdlLayout::RecordIdPrimaryKey => {
                        "record_id INTEGER PRIMARY KEY".to_string()
                    }
                    PrimaryKeyDdlLayout::UniqueEntitySlugPrimaryKey
                    | PrimaryKeyDdlLayout::CompositeSlugAndRecordId
                    | PrimaryKeyDdlLayout::CompositeTenantAndRecordId => {
                        "record_id INTEGER NOT NULL UNIQUE".to_string()
                    }
                }
            } else if c == "entity_slug" {
                match pk_layout {
                    PrimaryKeyDdlLayout::UniqueEntitySlugPrimaryKey => {
                        "entity_slug TEXT PRIMARY KEY".to_string()
                    }
                    PrimaryKeyDdlLayout::RecordIdPrimaryKey
                    | PrimaryKeyDdlLayout::CompositeSlugAndRecordId
                    | PrimaryKeyDdlLayout::CompositeTenantAndRecordId => {
                        "entity_slug TEXT NOT NULL".to_string()
                    }
                }
            } else if c == "tenant_code" {
                "tenant_code TEXT NOT NULL".to_string()
            } else if c == "balance_credits" {
                if let Some(floor) = underflow_floor {
                    format!("balance_credits INTEGER NOT NULL CHECK (balance_credits >= {floor})")
                } else {
                    "balance_credits INTEGER NOT NULL".to_string()
                }
            } else if ((c == "write_guard" || c == "lock_state")
                && tier_encoding == TierColumnEncoding::NumericInteger)
                || c.starts_with("policy_guard_c")
                || c.ends_with("_bit")
                || c.contains("balance")
                || c.contains("quota")
                || c.contains("timer")
            {
                format!("{c} INTEGER NOT NULL")
            } else {
                format!("{c} TEXT NOT NULL")
            }
        })
        .collect();
    match pk_layout {
        PrimaryKeyDdlLayout::CompositeTenantAndRecordId => {
            col_defs.push("PRIMARY KEY (tenant_code, record_id)".to_string());
        }
        PrimaryKeyDdlLayout::CompositeSlugAndRecordId => {
            col_defs.push("PRIMARY KEY (entity_slug, record_id)".to_string());
        }
        PrimaryKeyDdlLayout::RecordIdPrimaryKey
        | PrimaryKeyDdlLayout::UniqueEntitySlugPrimaryKey => {}
    }
    format!("CREATE TABLE {} ({});", primary_table, col_defs.join(", "))
}

pub(super) struct PrimaryRowCells<'a> {
    pub(super) pk: i64,
    pub(super) slug: &'a str,
    pub(super) balance: i64,
    pub(super) policy_state: PolicyState,
    pub(super) lock_state: LockState,
    pub(super) steward: &'a str,
    pub(super) lifecycle: &'a str,
    pub(super) guard_vec: &'a [i64],
}

pub(super) struct PrimaryTableRowFormatter<'a> {
    pub(super) spec: &'a UnifiedSqlScenarioSpec,
    pub(super) all_primary_columns: &'a [String],
    pub(super) deceptive_decoy_columns: &'a [String],
    pub(super) homonym_lookalike_columns: &'a [String],
    pub(super) composite_tenant_code: Option<&'a str>,
    pub(super) tier_encoding: TierColumnEncoding,
}

impl PrimaryTableRowFormatter<'_> {
    pub(super) fn format_tuple(&self, row: PrimaryRowCells<'_>) -> String {
        let pol_str = self.spec.policy_lock_iso.encode_policy(row.policy_state);
        let lck_str = self.spec.policy_lock_iso.encode_lock(row.lock_state);
        let (pol_bit, _) = self
            .spec
            .policy_lock_iso
            .encode_split_policy_bits(row.policy_state);
        let (lck_bit, _) = self
            .spec
            .policy_lock_iso
            .encode_split_lock_bits(row.lock_state);

        let vals: Vec<String> = self
            .all_primary_columns
            .iter()
            .map(|col_name| {
                if col_name == "record_id" {
                    row.pk.to_string()
                } else if col_name == "tenant_code" {
                    let t_code = self.composite_tenant_code.unwrap_or("DEFAULT_TENANT");
                    format!("'{t_code}'")
                } else if col_name == "entity_slug" {
                    format!("'{}'", row.slug)
                } else if col_name == "balance_credits" {
                    row.balance.to_string()
                } else if col_name == "write_guard" {
                    match self.tier_encoding {
                        TierColumnEncoding::NumericInteger => pol_str.clone(),
                        TierColumnEncoding::TextLiteral => format!("'{pol_str}'"),
                    }
                } else if col_name == "lock_state" {
                    match self.tier_encoding {
                        TierColumnEncoding::NumericInteger => lck_str.clone(),
                        TierColumnEncoding::TextLiteral => format!("'{lck_str}'"),
                    }
                } else if col_name == "operator_handle" {
                    format!("'{}'", row.steward)
                } else if col_name == "lifecycle_status" {
                    format!("'{}'", row.lifecycle)
                } else if col_name == "policy_tier_bit" {
                    pol_bit.to_string()
                } else if col_name == "lock_hold_bit" {
                    lck_bit.to_string()
                } else if let Some(g_idx_str) = col_name.strip_prefix("policy_guard_c") {
                    let g_idx = g_idx_str.parse::<usize>().unwrap_or(0);
                    row.guard_vec.get(g_idx).copied().unwrap_or(0).to_string()
                } else if self.deceptive_decoy_columns.iter().any(|d| d == col_name) {
                    if col_name.contains("balance")
                        || col_name.contains("quota")
                        || col_name.contains("timer")
                    {
                        "999999".to_string()
                    } else {
                        "'DEPRECATED_TRAP'".to_string()
                    }
                } else if self.homonym_lookalike_columns.iter().any(|h| h == col_name) {
                    format!("'HOMONYM_SHADOW_{}'", row.slug)
                } else {
                    "'TELEMETRY_OK'".to_string()
                }
            })
            .collect();
        format!("({})", vals.join(", "))
    }
}
