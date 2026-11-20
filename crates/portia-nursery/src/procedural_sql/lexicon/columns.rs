//! Partition-disjoint quoted keyword packs, natural key/label suffix combinators,
//! typed operational facet columns, and distractor naming tables.

use super::{mix64, DomainLexiconPack, QuotingStyle, WorldPartition};

/// Strict SQLite reserved keywords (`SELECT kw FROM t` and `UPDATE t SET kw = ...` both fail
/// unquoted) and spaced rate headers partitioned across `CalibrationTrain` vs `HeldOutEval`.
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
        group_kw_col: "distinct",
        handle_kw_col: "collate",
        check_kw_col: "default",
        limit_kw_col: "having",
        spaced_rate_col: "Batch Rate (kW)",
    },
    QuotedColumnPack {
        order_kw_col: "index",
        group_kw_col: "default",
        handle_kw_col: "collate",
        check_kw_col: "distinct",
        limit_kw_col: "having",
        spaced_rate_col: "Slot Cap (Units)",
    },
    QuotedColumnPack {
        order_kw_col: "alter",
        group_kw_col: "default",
        handle_kw_col: "collate",
        check_kw_col: "distinct",
        limit_kw_col: "having",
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
        order_kw_col: "group",
        group_kw_col: "order",
        handle_kw_col: "user",
        check_kw_col: "limit",
        limit_kw_col: "check",
        spaced_rate_col: "Net Drift (mV)",
    },
    QuotedColumnPack {
        order_kw_col: "order",
        group_kw_col: "limit",
        handle_kw_col: "user",
        check_kw_col: "check",
        limit_kw_col: "group",
        spaced_rate_col: "Line Tariff (CHF)",
    },
    QuotedColumnPack {
        order_kw_col: "group",
        group_kw_col: "check",
        handle_kw_col: "user",
        check_kw_col: "limit",
        limit_kw_col: "order",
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

/// Truthful SQLite column storage & value family for operational facet and distractor columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FacetValueKind {
    PositiveInt,
    BoolFlag,
    RealRatio,
    TimestampIso,
    TextTag(&'static [&'static str]),
}

#[derive(Debug, Clone, Copy)]
struct FacetSpec {
    name: &'static str,
    kind: FacetValueKind,
}

const TRAIN_ISO_SLUGS: [&str; 4] = [
    "2026-05-04T09:15:00Z",
    "2026-05-09T13:40:00Z",
    "2026-05-14T17:25:00Z",
    "2026-05-19T21:10:00Z",
];
const EVAL_ISO_SLUGS: [&str; 4] = [
    "2026-01-06T08:20:00Z",
    "2026-01-11T12:45:00Z",
    "2026-01-16T16:30:00Z",
    "2026-01-21T20:05:00Z",
];

const TRAIN_REGION_SLUGS: [&str; 4] = ["eu_north_1", "us_central_2", "ap_south_3", "ca_west_1"];
const TRAIN_PRIO_SLUGS: [&str; 4] = ["prio_p1", "prio_p2", "prio_p3", "prio_p4"];
const TRAIN_CRC_SLUGS: [&str; 4] = ["crc_9a41f0", "crc_7b22c8", "crc_5d19e4", "crc_3e88b2"];
const TRAIN_ACTOR_SLUGS: [&str; 4] = [
    "svc_ingester",
    "svc_compactor",
    "svc_reconciler",
    "svc_scheduler",
];
const TRAIN_CHAN_SLUGS: [&str; 4] = [
    "chan_grpc_v2",
    "chan_http_edge",
    "chan_batch_s3",
    "chan_cdc_wal",
];
const TRAIN_TEAM_SLUGS: [&str; 4] = [
    "squad_core_a",
    "squad_infra_b",
    "squad_data_c",
    "squad_trust_d",
];
const TRAIN_HEX_SLUGS: [&str; 4] = ["0x8f12c4a1", "0x4d93b7e2", "0x2a65f9c3", "0x6e31a8d4"];

const EVAL_ZONE_SLUGS: [&str; 4] = ["az_zurich_a", "az_osaka_b", "az_dublin_c", "az_virginia_d"];
const EVAL_RANK_SLUGS: [&str; 4] = ["rank_s1", "rank_s2", "rank_s3", "rank_s4"];
const EVAL_LOT_SLUGS: [&str; 4] = ["sha_c418a9", "sha_e729d1", "sha_b503f6", "sha_a914c2"];
const EVAL_USER_SLUGS: [&str; 4] = ["usr_steward", "usr_auditor", "usr_operator", "usr_curator"];
const EVAL_MEDIUM_SLUGS: [&str; 4] = [
    "med_kafka_bus",
    "med_envoy_rpc",
    "med_cron_sync",
    "med_webhook_in",
];
const EVAL_GROUP_SLUGS: [&str; 4] = [
    "grp_platform_w",
    "grp_storage_x",
    "grp_network_y",
    "grp_compute_z",
];
const EVAL_SHA_SLUGS: [&str; 4] = [
    "sha256_1b7e90",
    "sha256_3c8f21",
    "sha256_5d9a42",
    "sha256_7f0b63",
];

const TRAIN_CLEAN_FACETS: [FacetSpec; 16] = [
    FacetSpec { name: "created_at_iso", kind: FacetValueKind::TimestampIso },
    FacetSpec { name: "retry_budget", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "region_code", kind: FacetValueKind::TextTag(&TRAIN_REGION_SLUGS) },
    FacetSpec { name: "priority_tier", kind: FacetValueKind::TextTag(&TRAIN_PRIO_SLUGS) },
    FacetSpec { name: "batch_checksum", kind: FacetValueKind::TextTag(&TRAIN_CRC_SLUGS) },
    FacetSpec { name: "updated_by_actor", kind: FacetValueKind::TextTag(&TRAIN_ACTOR_SLUGS) },
    FacetSpec { name: "schema_rev_no", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "retention_days", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "source_channel", kind: FacetValueKind::TextTag(&TRAIN_CHAN_SLUGS) },
    FacetSpec { name: "trace_sample_ratio", kind: FacetValueKind::RealRatio },
    FacetSpec { name: "lock_version_no", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "archived_flag", kind: FacetValueKind::BoolFlag },
    FacetSpec { name: "owner_team_tag", kind: FacetValueKind::TextTag(&TRAIN_TEAM_SLUGS) },
    FacetSpec { name: "checksum_crc32", kind: FacetValueKind::TextTag(&TRAIN_HEX_SLUGS) },
    FacetSpec { name: "payload_bytes", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "sla_window_mins", kind: FacetValueKind::PositiveInt },
];

const EVAL_CLEAN_FACETS: [FacetSpec; 16] = [
    FacetSpec { name: "recorded_at_iso", kind: FacetValueKind::TimestampIso },
    FacetSpec { name: "attempt_limit", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "zone_label", kind: FacetValueKind::TextTag(&EVAL_ZONE_SLUGS) },
    FacetSpec { name: "severity_rank", kind: FacetValueKind::TextTag(&EVAL_RANK_SLUGS) },
    FacetSpec { name: "lot_digest", kind: FacetValueKind::TextTag(&EVAL_LOT_SLUGS) },
    FacetSpec { name: "modified_by_user", kind: FacetValueKind::TextTag(&EVAL_USER_SLUGS) },
    FacetSpec { name: "format_version", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "ttl_horizon_days", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "origin_medium", kind: FacetValueKind::TextTag(&EVAL_MEDIUM_SLUGS) },
    FacetSpec { name: "audit_sample_pct", kind: FacetValueKind::RealRatio },
    FacetSpec { name: "etag_revision", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "suppressed_flag", kind: FacetValueKind::BoolFlag },
    FacetSpec { name: "steward_group_id", kind: FacetValueKind::TextTag(&EVAL_GROUP_SLUGS) },
    FacetSpec { name: "digest_sha256", kind: FacetValueKind::TextTag(&EVAL_SHA_SLUGS) },
    FacetSpec { name: "record_octets", kind: FacetValueKind::PositiveInt },
    FacetSpec { name: "grace_period_mins", kind: FacetValueKind::PositiveInt },
];

/// Sample natural primary/foreign-key suffixes (`50% _id, 30% _key, 20% _no`) identically across
/// both `CalibrationTrain` and `HeldOutEval` (disjointness is carried by singular domain nouns).
#[must_use]
pub(crate) const fn pk_suffix(seed: u64, salt: u64) -> &'static str {
    match mix64(seed, salt) % 10 {
        0..=4 => "id",
        5..=7 => "key",
        _ => "no",
    }
}

/// Sample natural handle/label suffixes (`_code | _ref | _tag`) identically across both partitions.
#[must_use]
pub(crate) const fn label_suffix(seed: u64, salt: u64) -> &'static str {
    match mix64(seed, salt) % 3 {
        0 => "code",
        1 => "ref",
        _ => "tag",
    }
}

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
    _quoting: QuotingStyle,
    pack: &DomainLexiconPack,
    seed: u64,
    index: usize,
) -> String {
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
    let qual = qualifier_token(partition, seed, index + 17);
    let suffix = match partition {
        WorldPartition::CalibrationTrain => format!("t{}", index + 11),
        WorldPartition::HeldOutEval => format!("e{}", index + 11),
    };
    format!("{}_{qual}_{suffix}", pack.distractor_stem)
}

fn facet_pool(partition: WorldPartition) -> &'static [FacetSpec; 16] {
    match partition {
        WorldPartition::CalibrationTrain => &TRAIN_CLEAN_FACETS,
        WorldPartition::HeldOutEval => &EVAL_CLEAN_FACETS,
    }
}

fn shuffled_facet_indices(seed: u64) -> [usize; 16] {
    let mut order: [usize; 16] = std::array::from_fn(|i| i);
    let mut draw = mix64(seed, 0xFACE_7001);
    for end in (1..16).rev() {
        draw = mix64(draw, end as u64);
        order.swap(end, (draw % (end as u64 + 1)) as usize);
    }
    order
}

/// Sample `count` operational facet columns without replacement across `0..16` (using indexed
/// overflow `>= 17` only on wide tables with `> 16` facet columns). When `first_must_be_int` is
/// set (`primary_table`), slot `0` is guaranteed to be `PositiveInt` so custom integer `INSERT` /
/// `UPDATE` overrides (`777`, `999`) preserve exact integer affinity.
#[must_use]
pub(crate) fn sample_facet_columns(
    partition: WorldPartition,
    seed: u64,
    count: usize,
    first_must_be_int: bool,
) -> Vec<String> {
    if count == 0 {
        return Vec::new();
    }
    let pool = facet_pool(partition);
    let mut order = shuffled_facet_indices(seed);
    if first_must_be_int && pool[order[0]].kind != FacetValueKind::PositiveInt {
        if let Some(pos) = order
            .iter()
            .position(|&idx| pool[idx].kind == FacetValueKind::PositiveInt)
        {
            order.swap(0, pos);
        }
    }
    (0..count)
        .map(|local_idx| {
            let spec = pool[order[local_idx % 16]];
            if local_idx < 16 {
                spec.name.to_string()
            } else {
                format!("{}_{}", spec.name, local_idx + 1)
            }
        })
        .collect()
}

/// Resolve the [`FacetValueKind`] of any operational or opaque facet column.
#[must_use]
pub(crate) fn classify_facet_column(
    partition: WorldPartition,
    col_name: &str,
    col_slot: usize,
) -> FacetValueKind {
    for spec in facet_pool(partition) {
        if col_name == spec.name
            || col_name
                .strip_prefix(spec.name)
                .is_some_and(|rest| rest.starts_with('_'))
        {
            return spec.kind;
        }
    }
    // Opaque gibberish (`ck_*` / `cx_*`) mixed-type columns (`slot 0` stays `PositiveInt`):
    if col_slot == 0 {
        return FacetValueKind::PositiveInt;
    }
    match col_slot % 5 {
        0 | 1 => FacetValueKind::PositiveInt,
        2 => FacetValueKind::RealRatio,
        3 => FacetValueKind::BoolFlag,
        _ => match partition {
            WorldPartition::CalibrationTrain => FacetValueKind::TextTag(&TRAIN_REGION_SLUGS),
            WorldPartition::HeldOutEval => FacetValueKind::TextTag(&EVAL_ZONE_SLUGS),
        },
    }
}

/// Emit truthful SQLite column type + `NOT NULL DEFAULT ...` clause (`has_default == true`).
#[must_use]
pub(crate) fn facet_column_ddl_type(
    partition: WorldPartition,
    col_name: &str,
    col_slot: usize,
) -> String {
    match classify_facet_column(partition, col_name, col_slot) {
        FacetValueKind::PositiveInt => "INTEGER NOT NULL DEFAULT 1".to_string(),
        FacetValueKind::BoolFlag => "INTEGER NOT NULL DEFAULT 0".to_string(),
        FacetValueKind::RealRatio => "REAL NOT NULL DEFAULT 0.5".to_string(),
        FacetValueKind::TimestampIso => {
            let dflt = match partition {
                WorldPartition::CalibrationTrain => TRAIN_ISO_SLUGS[0],
                WorldPartition::HeldOutEval => EVAL_ISO_SLUGS[0],
            };
            format!("TEXT NOT NULL DEFAULT '{dflt}'")
        }
        FacetValueKind::TextTag(slugs) => format!("TEXT NOT NULL DEFAULT '{}'", slugs[0]),
    }
}

/// Emit a deterministic, non-zero / realistic SQL literal for a seeded row's facet column.
#[must_use]
pub(crate) fn facet_seed_sql_literal(
    partition: WorldPartition,
    col_name: &str,
    col_slot: usize,
    seed: u64,
    row_idx: usize,
) -> String {
    let h = mix64(seed ^ ((col_slot as u64).wrapping_mul(0x9E37)), row_idx as u64);
    match classify_facet_column(partition, col_name, col_slot) {
        FacetValueKind::PositiveInt => (2 + (h % 180)).to_string(),
        FacetValueKind::BoolFlag => ((h.wrapping_add(row_idx as u64)) % 2).to_string(),
        FacetValueKind::RealRatio => {
            const RATIOS: [&str; 6] = ["0.125", "0.25", "0.375", "0.625", "0.75", "0.875"];
            RATIOS[(h as usize) % RATIOS.len()].to_string()
        }
        FacetValueKind::TimestampIso => {
            let pool = match partition {
                WorldPartition::CalibrationTrain => &TRAIN_ISO_SLUGS,
                WorldPartition::HeldOutEval => &EVAL_ISO_SLUGS,
            };
            format!("'{}'", pool[(h as usize) % pool.len()])
        }
        FacetValueKind::TextTag(slugs) => {
            format!("'{}'", slugs[(h as usize) % slugs.len()])
        }
    }
}

/// Record any `TEXT` literals that `col_name` may emit (via `DEFAULT` or `seed_sql`) into `slugs`.
pub(crate) fn extend_facet_text_slugs(
    partition: WorldPartition,
    col_name: &str,
    col_slot: usize,
    slugs: &mut std::collections::BTreeSet<String>,
) {
    match classify_facet_column(partition, col_name, col_slot) {
        FacetValueKind::PositiveInt | FacetValueKind::BoolFlag | FacetValueKind::RealRatio => {}
        FacetValueKind::TimestampIso => {
            let pool = match partition {
                WorldPartition::CalibrationTrain => &TRAIN_ISO_SLUGS,
                WorldPartition::HeldOutEval => &EVAL_ISO_SLUGS,
            };
            slugs.extend(pool.iter().map(|s| s.to_ascii_lowercase()));
        }
        FacetValueKind::TextTag(pool) => {
            slugs.extend(pool.iter().map(|s| s.to_ascii_lowercase()));
        }
    }
}

/// Generate an extra non-decoy facet column name at per-table `local_index` using shuffled
/// sampling without replacement across `0..16`.
#[must_use]
pub fn extra_facet_column_name_for_quoting(
    partition: WorldPartition,
    _quoting: QuotingStyle,
    seed: u64,
    local_index: usize,
) -> String {
    let pool = facet_pool(partition);
    let order = shuffled_facet_indices(seed);
    let spec = pool[order[local_index % 16]];
    if local_index < 16 {
        spec.name.to_string()
    } else {
        format!("{}_{}", spec.name, local_index + 1)
    }
}

#[must_use]
pub fn extra_facet_column_name(partition: WorldPartition, seed: u64, index: usize) -> String {
    extra_facet_column_name_for_quoting(partition, QuotingStyle::CleanSnakeCase, seed, index)
}

#[must_use]
pub fn decoy_column_name(partition: WorldPartition, index: usize) -> String {
    match partition {
        WorldPartition::CalibrationTrain => format!("legacy_obsolete_pad_{}", index + 11),
        WorldPartition::HeldOutEval => format!("legacy_deprecated_col_{}", index + 11),
    }
}
