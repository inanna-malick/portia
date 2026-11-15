//! Algebraic primary-table row tuple formatter (`PrimaryTableRowFormatter`, `PrimaryRowCells`,
//! `TierColumnEncoding`) shared across primary and secondary roguelite DDL synthesis.

use portia_core::domain::{LockState, PolicyState};

use super::spec::UnifiedSqlScenarioSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TierColumnEncoding {
    TextLiteral,
    NumericInteger,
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
                } else if col_name == "policy_decision" {
                    match self.tier_encoding {
                        TierColumnEncoding::NumericInteger => pol_str.clone(),
                        TierColumnEncoding::TextLiteral => format!("'{pol_str}'"),
                    }
                } else if col_name == "lock_state" {
                    match self.tier_encoding {
                        TierColumnEncoding::NumericInteger => lck_str.clone(),
                        TierColumnEncoding::TextLiteral => format!("'{lck_str}'"),
                    }
                } else if col_name == "steward_handle" {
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
