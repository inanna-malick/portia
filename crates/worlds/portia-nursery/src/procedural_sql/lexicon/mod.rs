//! Partitioned procedural SQL lexicons (`CalibrationTrain` vs `HeldOutEval`) across
//! `SchemaArchetype { CanonicalApp, NicheSoftwareOps, WildGuildAndPhysical }` (`26` Train
//! domains, `38` Eval domains) built from singular-noun `DomainRoots` combinators with
//! strictly empty `{}` identifier and entity-slug intersection across partitions and
//! `examples/*.sqlite`.

use std::collections::BTreeSet;

pub use crate::partition::WorldPartition;
use super::roguelite_deck::SchemaArchetype;
use super::schema::QuotingStyle;

macro_rules! domain_roots {
    (
        $(
            (
                $arch:ident, $slug:literal, $concept:literal, $p_metric_concept:literal, $c_metric_concept:literal,
                $singular:literal, $slug_pfx:literal,
                primary: ($p_tbl:literal, $k1:literal, $k2:literal, $hdl:literal, $grp:literal, $met:literal, $rate:literal, $off_r:literal, $drf_r:literal, $stamp:literal),
                child: ($c_tbl:literal, $c_noun:literal, $c_cnt:literal, $c_note:literal, $m_status:literal, $m_stamp:literal, [$m_open:literal, $m_settled:literal, $m_void:literal]),
                leaf: ($l_tbl:literal, $l_noun:literal, $l_item:literal, $l_qty:literal, $l_unit:literal, $l_tag:literal),
                aux: ($r_tbl:literal, $r_noun:literal, $link_tbl:literal, $audit_tbl:literal, $dist_tbl:literal),
                groups: ([$g0:literal, $g1:literal, $g2:literal, $g3:literal, $g4:literal, $g5:literal], $dormant:literal)
            )
        ),+ $(,)?
    ) => {
        [
            $(
                DomainLexiconPack {
                    archetype: SchemaArchetype::$arch,
                    domain_slug: $slug,
                    domain_concept: $concept,
                    primary_metric_concept: $p_metric_concept,
                    child_metric_concept: $c_metric_concept,
                    singular_noun: $singular,
                    slug_prefix: $slug_pfx,
                    primary_stem: $p_tbl,
                    composite_k1_stem: $k1,
                    composite_k2_stem: $k2,
                    handle_stem: $hdl,
                    group_stem: $grp,
                    metric_stem: $met,
                    rate_stem: $rate,
                    offset_real_stem: $off_r,
                    drift_real_stem: $drf_r,
                    stamp_stem: $stamp,
                    child_stem: $c_tbl,
                    child_noun: $c_noun,
                    child_counted_col: $c_cnt,
                    child_note_col: $c_note,
                    mid_status_col: $m_status,
                    mid_stamp_col: $m_stamp,
                    mid_states: [$m_open, $m_settled, $m_void],
                    leaf_stem: $l_tbl,
                    leaf_noun: $l_noun,
                    leaf_item_col: $l_item,
                    leaf_qty_col: $l_qty,
                    leaf_unit_col: $l_unit,
                    leaf_item_tag: $l_tag,
                    right_table: $r_tbl,
                    right_noun: $r_noun,
                    link_table: $link_tbl,
                    audit_table: $audit_tbl,
                    distractor_stem: $dist_tbl,
                    domain_groups: [$g0, $g1, $g2, $g3, $g4, $g5],
                    dormant_group: $dormant,
                }
            ),+
        ]
    };
}

mod columns;
mod eval_domains;
mod train_domains;

pub use columns::*;
use eval_domains::EVAL_DOMAINS;
use train_domains::TRAIN_DOMAINS;

const VOWEL_FREE_CONSONANTS: &[u8; 20] = b"bcdfghjklmnpqrstvwxz";

/// Synthesize a partition-disjoint, vowel-free opaque gibberish SQL table or column identifier
/// (`tk_qvxkmz` / `ck_kpmzvr` in `CalibrationTrain`, `tx_jwzpnr` / `cx_bvntql` in `HeldOutEval`).
#[must_use]
pub fn opaque_gibberish_ident(
    partition: WorldPartition,
    is_table: bool,
    seed: u64,
    slot: usize,
    used: &mut BTreeSet<String>,
) -> String {
    let pfx = match (partition, is_table) {
        (WorldPartition::CalibrationTrain, true) => "tk",
        (WorldPartition::CalibrationTrain, false) => "ck",
        (WorldPartition::HeldOutEval, true) => "tx",
        (WorldPartition::HeldOutEval, false) => "cx",
    };
    let mut attempt = 0u64;
    loop {
        let h = mix64(seed ^ ((slot as u64).wrapping_mul(0x517C_C1B7)), attempt);
        let mut chars = [0u8; 6];
        let mut rem = h;
        for slot_ch in &mut chars {
            *slot_ch = VOWEL_FREE_CONSONANTS[(rem % 20) as usize];
            rem /= 20;
        }
        let code = std::str::from_utf8(&chars).expect("ascii consonants");
        let cand = format!("{pfx}_{code}");
        if used.insert(cand.clone()) {
            return cand;
        }
        attempt += 1;
    }
}

/// Deterministic splitmix64 hash mixer.
#[must_use]
pub const fn mix64(seed: u64, salt: u64) -> u64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Domain-rooted semantic concepts, singular noun roots, and authentic secondary table/column
/// blueprints for one partition slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomainLexiconPack {
    pub archetype: SchemaArchetype,
    pub domain_slug: &'static str,
    pub domain_concept: &'static str,
    pub primary_metric_concept: &'static str,
    pub child_metric_concept: &'static str,
    pub singular_noun: &'static str,
    pub slug_prefix: &'static str,
    pub primary_stem: &'static str,
    pub composite_k1_stem: &'static str,
    pub composite_k2_stem: &'static str,
    pub handle_stem: &'static str,
    pub group_stem: &'static str,
    pub metric_stem: &'static str,
    pub rate_stem: &'static str,
    pub offset_real_stem: &'static str,
    pub drift_real_stem: &'static str,
    pub stamp_stem: &'static str,
    pub child_stem: &'static str,
    pub child_noun: &'static str,
    pub child_counted_col: &'static str,
    pub child_note_col: &'static str,
    pub mid_status_col: &'static str,
    pub mid_stamp_col: &'static str,
    pub mid_states: [&'static str; 3],
    pub leaf_stem: &'static str,
    pub leaf_noun: &'static str,
    pub leaf_item_col: &'static str,
    pub leaf_qty_col: &'static str,
    pub leaf_unit_col: &'static str,
    pub leaf_item_tag: &'static str,
    pub right_table: &'static str,
    pub right_noun: &'static str,
    pub link_table: &'static str,
    pub audit_table: &'static str,
    pub distractor_stem: &'static str,
    pub domain_groups: [&'static str; 6],
    pub dormant_group: &'static str,
}

impl DomainLexiconPack {
    /// Hyphen-delimited child remark literal (`inv-lot-memo-d`) guaranteed never to substring-match
    /// snake_case/spaced physical column names (`inv_lot_no`) under `BlindDomainConcepts`.
    #[must_use]
    pub fn child_note_literal(&self, slot_suffix: &str) -> String {
        format!("{}-memo-{slot_suffix}", self.child_noun.replace('_', "-"))
    }
}

pub const TRAIN_DOMAIN_COUNT: usize = 26;
pub const EVAL_DOMAIN_COUNT: usize = 38;
/// Minimum guaranteed domain count per partition (`TRAIN_DOMAIN_COUNT = 26`, `EVAL_DOMAIN_COUNT = 38`).
pub const DOMAIN_COUNT_PER_PARTITION: usize = TRAIN_DOMAIN_COUNT;

#[must_use]
pub const fn domain_count(partition: WorldPartition) -> usize {
    match partition {
        WorldPartition::CalibrationTrain => TRAIN_DOMAIN_COUNT,
        WorldPartition::HeldOutEval => EVAL_DOMAIN_COUNT,
    }
}

#[must_use]
pub fn domain_pack(partition: WorldPartition, domain_index: usize) -> DomainLexiconPack {
    match partition {
        WorldPartition::CalibrationTrain => TRAIN_DOMAINS[domain_index % TRAIN_DOMAIN_COUNT],
        WorldPartition::HeldOutEval => EVAL_DOMAINS[domain_index % EVAL_DOMAIN_COUNT],
    }
}

/// Return all `(domain_index, DomainLexiconPack)` entries in `partition` matching `archetype`.
#[must_use]
pub fn domains_for_archetype(
    partition: WorldPartition,
    archetype: SchemaArchetype,
) -> Vec<(usize, DomainLexiconPack)> {
    let slice: &[DomainLexiconPack] = match partition {
        WorldPartition::CalibrationTrain => &TRAIN_DOMAINS,
        WorldPartition::HeldOutEval => &EVAL_DOMAINS,
    };
    slice
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, p)| p.archetype == archetype)
        .collect()
}

/// Resolve a concrete `domain_index` within `partition` belonging to `archetype` at `archetype_slot`.
#[must_use]
pub fn domain_index_for_archetype(
    partition: WorldPartition,
    archetype: SchemaArchetype,
    archetype_slot: usize,
) -> usize {
    let matching = domains_for_archetype(partition, archetype);
    debug_assert!(!matching.is_empty(), "every archetype has >= 6 domains");
    matching[archetype_slot % matching.len()].0
}

/// Complete lowercased identifier and string-literal inventory extracted from a world for
/// empty-intersection verification (`Train ⊥ Eval ⊥ examples/*.sqlite`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorldIdentifierInventory {
    pub tables_lower: BTreeSet<String>,
    pub columns_lower: BTreeSet<String>,
    pub slugs_lower: BTreeSet<String>,
    /// Clock values from declared temporal columns, kept separately from domain vocabulary.
    pub temporal_values_lower: BTreeSet<String>,
}

impl WorldIdentifierInventory {
    #[must_use]
    pub fn all_identifiers_lower(&self) -> BTreeSet<String> {
        self.tables_lower
            .iter()
            .chain(self.columns_lower.iter())
            .cloned()
            .collect()
    }

    pub fn extend_from(&mut self, other: &Self) {
        self.tables_lower.extend(other.tables_lower.iter().cloned());
        self.columns_lower
            .extend(other.columns_lower.iter().cloned());
        self.slugs_lower.extend(other.slugs_lower.iter().cloned());
        self.temporal_values_lower.extend(other.temporal_values_lower.iter().cloned());
    }
}
