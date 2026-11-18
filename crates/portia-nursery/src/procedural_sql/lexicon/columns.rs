//! Partition-disjoint column, qualifier, decoy, and distractor naming tables.

use super::{mix64, DomainLexiconPack, QuotingStyle, WorldPartition};

/// Reserved SQLite keywords and spaced metric headers partitioned strictly across `CalibrationTrain` vs `HeldOutEval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuotedColumnPack {
    /// Strict SQLite reserved keyword for integer ordering/rank (`SELECT kw FROM t` fails unquoted).
    pub order_kw_col: &'static str,
    /// Strict SQLite reserved keyword for text cohort/group (`SELECT kw FROM t` fails unquoted).
    pub group_kw_col: &'static str,
    /// Quoted handle/actor column (`CalibrationTrain` vs `HeldOutEval` strictly disjoint).
    pub handle_kw_col: &'static str,
    /// Strict SQLite reserved keyword for status/check tag (`SELECT kw FROM t` fails unquoted).
    pub check_kw_col: &'static str,
    /// Strict SQLite reserved keyword for positive-checked integer metric (`CHECK ("..." > 0)`).
    pub limit_kw_col: &'static str,
    /// Space-and-parentheses header column requiring ANSI double quotes.
    pub spaced_rate_col: &'static str,
}

const TRAIN_QUOTED_PACKS: [QuotedColumnPack; 4] = [
    QuotedColumnPack {
        order_kw_col: "index",
        group_kw_col: "distinct",
        handle_kw_col: "collate",
        check_kw_col: "default",
        limit_kw_col: "having",
        spaced_rate_col: "Cycle Cost (EUR)",
    },
    QuotedColumnPack {
        order_kw_col: "alter",
        group_kw_col: "escape",
        handle_kw_col: "notnull",
        check_kw_col: "isnull",
        limit_kw_col: "values",
        spaced_rate_col: "Batch Rate (kW)",
    },
    QuotedColumnPack {
        order_kw_col: "index",
        group_kw_col: "collate",
        handle_kw_col: "escape",
        check_kw_col: "distinct",
        limit_kw_col: "having",
        spaced_rate_col: "Slot Cap (Units)",
    },
    QuotedColumnPack {
        order_kw_col: "alter",
        group_kw_col: "default",
        handle_kw_col: "notnull",
        check_kw_col: "isnull",
        limit_kw_col: "values",
        spaced_rate_col: "Stage Margin (Pct)",
    },
];

const EVAL_QUOTED_PACKS: [QuotedColumnPack; 4] = [
    QuotedColumnPack {
        order_kw_col: "order",
        group_kw_col: "group",
        handle_kw_col: "user",
        check_kw_col: "check",
        limit_kw_col: "limit",
        spaced_rate_col: "Unit Cost (USD)",
    },
    QuotedColumnPack {
        order_kw_col: "union",
        group_kw_col: "unique",
        handle_kw_col: "foreign",
        check_kw_col: "references",
        limit_kw_col: "constraint",
        spaced_rate_col: "Net Drift (mV)",
    },
    QuotedColumnPack {
        order_kw_col: "order",
        group_kw_col: "union",
        handle_kw_col: "references",
        check_kw_col: "constraint",
        limit_kw_col: "limit",
        spaced_rate_col: "Line Tariff (CHF)",
    },
    QuotedColumnPack {
        order_kw_col: "unique",
        group_kw_col: "group",
        handle_kw_col: "user",
        check_kw_col: "check",
        limit_kw_col: "foreign",
        spaced_rate_col: "Rack Fee (CAD)",
    },
];

const TRAIN_QUALIFIERS: [&str; 8] = [
    "hearth", "sagger", "borehole", "reticle", "quay", "dewar", "crucible", "penstock",
];

const EVAL_QUALIFIERS: [&str; 8] = [
    "vitrine", "seedlot", "anechoic", "chute", "mordant", "echelle", "rackbin", "rosette",
];

const TRAIN_DISTRACTOR_ROLES: [&str; 8] = [
    "staging", "snapshots", "outbox", "manifest", "journal", "buffer", "rollup", "checkpoint",
];

const EVAL_DISTRACTOR_ROLES: [&str; 8] = [
    "catalog", "spool", "digests", "register", "chronicle", "backlog", "summary", "mirror",
];

/// Realistic un-numbered `snake_case` extra facet columns for `CalibrationTrain` (`16` primary slots).
const TRAIN_CLEAN_FACET_COLS: [&str; 16] = [
    "created_at_iso",
    "retry_budget",
    "region_code",
    "priority_tier",
    "batch_checksum",
    "updated_by_actor",
    "schema_rev_no",
    "retention_days",
    "source_channel",
    "trace_sample_bp",
    "lock_version_no",
    "archived_flag",
    "owner_team_tag",
    "checksum_crc32",
    "payload_bytes",
    "sla_window_mins",
];

/// Realistic un-numbered `snake_case` extra facet columns for `HeldOutEval` (`16` primary slots).
const EVAL_CLEAN_FACET_COLS: [&str; 16] = [
    "recorded_at_iso",
    "attempt_limit",
    "zone_label",
    "severity_rank",
    "lot_digest",
    "modified_by_user",
    "format_version",
    "ttl_horizon_days",
    "origin_medium",
    "audit_sample_pct",
    "etag_revision",
    "suppressed_flag",
    "steward_group_id",
    "digest_sha256",
    "record_octets",
    "grace_period_mins",
];


#[must_use]
pub fn quoted_column_pack(partition: WorldPartition, seed: u64) -> QuotedColumnPack {
    let idx = (mix64(seed, 0xA11C_E001) as usize) % 4;
    match partition {
        WorldPartition::CalibrationTrain => TRAIN_QUOTED_PACKS[idx],
        WorldPartition::HeldOutEval => EVAL_QUOTED_PACKS[idx],
    }
}

#[must_use]
pub fn qualifier_token(partition: WorldPartition, seed: u64, slot: usize) -> &'static str {
    let idx = (mix64(seed, 0xB22D_F002 ^ (slot as u64)) as usize) % 8;
    match partition {
        WorldPartition::CalibrationTrain => TRAIN_QUALIFIERS[idx],
        WorldPartition::HeldOutEval => EVAL_QUALIFIERS[idx],
    }
}

#[must_use]
pub fn distractor_table_name(
    partition: WorldPartition,
    quoting: QuotingStyle,
    pack: &DomainLexiconPack,
    seed: u64,
    index: usize,
) -> String {
    if quoting == QuotingStyle::CleanSnakeCase {
        if index == 0 {
            return pack.distractor_stem.to_string();
        }
        if index <= 8 {
            let role = match partition {
                WorldPartition::CalibrationTrain => TRAIN_DISTRACTOR_ROLES[index - 1],
                WorldPartition::HeldOutEval => EVAL_DISTRACTOR_ROLES[index - 1],
            };
            return format!("{}_{role}", pack.distractor_stem);
        }
    }
    let qual = qualifier_token(partition, seed, index + 17);
    let suffix = match partition {
        WorldPartition::CalibrationTrain => format!("c{:02}", index + 1),
        WorldPartition::HeldOutEval => format!("e{:02}", index + 1),
    };
    format!("{}_{qual}_{suffix}", pack.distractor_stem)
}

fn sampled_facet_name(pool: &[&str], seed: u64, local_index: usize) -> String {
    let start = (mix64(seed, 0xFACE_7001) as usize) % pool.len();
    let base = pool[(start + local_index) % pool.len()];
    if local_index < pool.len() {
        base.to_string()
    } else {
        format!("{base}_{:02}", local_index + 1)
    }
}

/// Seeded INTEGER facets on operational side tables hold counts, capacities and durations.
pub(crate) fn distractor_facet_column_name(
    partition: WorldPartition, quoting: QuotingStyle, seed: u64, local_index: usize,
) -> String {
    if quoting != QuotingStyle::CleanSnakeCase {
        return extra_facet_column_name_for_quoting(partition, quoting, seed, local_index);
    }
    let pool = match partition {
        WorldPartition::CalibrationTrain => [
            "retry_budget", "retention_days", "trace_sample_bp", "lock_version_no",
            "payload_bytes", "sla_window_mins", "schema_rev_no", "queue_capacity",
            "processed_units", "retry_wait_secs", "max_batch_rows", "queued_units",
            "allocated_bytes", "sample_count", "flush_delay_ms", "batch_total",
        ],
        WorldPartition::HeldOutEval => [
            "attempt_limit", "ttl_horizon_days", "etag_revision", "record_octets",
            "grace_period_mins", "format_version", "backlog_limit", "reserved_quantity",
            "completed_entries", "recheck_interval_s", "bulk_size_limit", "pending_items",
            "buffer_octets", "observation_count", "drain_timeout_ms", "shipment_volume",
        ],
    };
    sampled_facet_name(&pool, seed, local_index)
}

/// Generate an extra non-decoy facet column name at per-table `local_index`:
/// - When `quoting == QuotingStyle::CleanSnakeCase`, columns `0..16` use natural un-numbered
///   `snake_case` identifiers (`created_at_iso`, `retry_budget`, ... vs `recorded_at_iso`,
///   `attempt_limit`, ...), falling back to indexed suffixes only past column slot 16!
/// - When `quoting != QuotingStyle::CleanSnakeCase`, retains legacy numbered qualifier columns
///   for cursed/quoted schemas.
#[must_use]
pub fn extra_facet_column_name_for_quoting(
    partition: WorldPartition,
    quoting: QuotingStyle,
    seed: u64,
    local_index: usize,
) -> String {
    if quoting == QuotingStyle::CleanSnakeCase {
        let pool = match partition {
            WorldPartition::CalibrationTrain => &TRAIN_CLEAN_FACET_COLS,
            WorldPartition::HeldOutEval => &EVAL_CLEAN_FACET_COLS,
        };
        sampled_facet_name(pool, seed, local_index)
    } else {
        let qual = qualifier_token(partition, seed, local_index + 41);
        match partition {
            WorldPartition::CalibrationTrain => format!("{qual}_reading_{:02}", local_index + 1),
            WorldPartition::HeldOutEval => format!("{qual}_metric_{:02}", local_index + 1),
        }
    }
}

#[must_use]
pub fn extra_facet_column_name(partition: WorldPartition, seed: u64, index: usize) -> String {
    extra_facet_column_name_for_quoting(partition, QuotingStyle::CleanSnakeCase, seed, index)
}

#[must_use]
pub fn decoy_column_name(partition: WorldPartition, index: usize) -> String {
    match partition {
        WorldPartition::CalibrationTrain => format!("legacy_obsolete_pad_{:02}", index + 1),
        WorldPartition::HeldOutEval => format!("legacy_deprecated_col_{:02}", index + 1),
    }
}

#[must_use]
pub fn child_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "detail_row_no",
        WorldPartition::HeldOutEval => "child_entry_key",
    }
}

#[must_use]
pub fn child_counted_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "observed_tally",
        WorldPartition::HeldOutEval => "counted_quantity",
    }
}

#[must_use]
pub fn child_note_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "reviewer_memo",
        WorldPartition::HeldOutEval => "auditor_remark",
    }
}

#[must_use]
pub fn mid_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "subrecord_seq_no",
        WorldPartition::HeldOutEval => "document_row_key",
    }
}

#[must_use]
pub fn mid_status_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "workflow_phase",
        WorldPartition::HeldOutEval => "record_disposition",
    }
}

#[must_use]
pub fn mid_stamp_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "logged_on_date",
        WorldPartition::HeldOutEval => "issued_on_date",
    }
}

#[must_use]
pub fn leaf_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "entry_seq_no",
        WorldPartition::HeldOutEval => "line_item_key",
    }
}

#[must_use]
pub fn leaf_item_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "part_lot_code",
        WorldPartition::HeldOutEval => "item_sku_code",
    }
}

#[must_use]
pub fn leaf_qty_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "batch_units",
        WorldPartition::HeldOutEval => "line_unit_qty",
    }
}

#[must_use]
pub fn leaf_unit_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "unit_millicents",
        WorldPartition::HeldOutEval => "unit_price_cents",
    }
}

#[must_use]
pub fn distractor_pk_column_name(partition: WorldPartition) -> &'static str {
    match partition {
        WorldPartition::CalibrationTrain => "aux_record_no",
        WorldPartition::HeldOutEval => "side_entry_key",
    }
}

