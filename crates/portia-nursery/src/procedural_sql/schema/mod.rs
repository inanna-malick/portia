//! Orthogonal procedural SQLite schema and edge-case seed-row generator (`ProceduralSqlWorld`).
//!
//! Covers `1..=20` tables, `5..=25` columns per table, distractor tables, decoy sentinel columns,
//! single-column integer PKs vs 2-column composite `WITHOUT ROWID` PKs/FKs, clean `snake_case` vs
//! ANSI double-quoted SQL reserved-keyword and space-containing column names, nullable/negative
//! `REAL` offsets & drifts (`-3.75`, `-1.25`), `0`-row dormant subgroups, and 1/2/3-table
//! `ON DELETE RESTRICT` + `CHECK` constraints across strict `CalibrationTrain` / `HeldOutEval`
//! lexical partitions.

use crate::procedural_sql::{MidLedgerId, PrimaryEntityId};
use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::{generate_identifier_swarm, IdentifierSwarm};

use super::lexicon::{
    child_counted_column_name, child_note_column_name, child_pk_column_name, decoy_column_name,
    distractor_facet_column_name, distractor_pk_column_name, distractor_table_name, domain_pack,
    extra_facet_column_name_for_quoting, leaf_item_column_name, leaf_pk_column_name,
    leaf_qty_column_name, leaf_unit_column_name, mid_pk_column_name, mid_stamp_column_name,
    mid_status_column_name, mix64, opaque_gibberish_ident, quoted_column_pack,
    WorldIdentifierInventory, WorldPartition,
};

mod catalog;
mod ddl;
mod seed;
mod spec;

pub use catalog::{
    AuditTrailSchema, JunctionLink, JunctionSchema, PrimaryReferrer, TableBlueprint, ViewBlueprint,
    WorldCatalog,
};
pub use spec::*;
use ddl::{append_fk_columns_def, append_fk_constraint};


/// Physical key ranks and child evidence captured in the serialized floor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SeededRowLayout {
    pub(super) mid_ranks: std::collections::BTreeMap<MidLedgerId,usize>,
    pub(super) child_ranks: [usize; 4],
    pub(super) drift_role: PrimaryEntityId,
    pub(super) drift_excess: i64,
}

pub(super) fn shuffled_ranks<const N: usize>(seed: u64, salt: u64) -> [usize; N] {
    let mut ranks = std::array::from_fn(|idx| idx);
    shuffle_ranks(&mut ranks, seed, salt);
    ranks
}

fn shuffle_ranks(ranks: &mut [usize], seed: u64, salt: u64) {
    let mut draw = mix64(seed, salt);
    for end in (1..ranks.len()).rev() {
        draw = mix64(draw, end as u64);
        ranks.swap(end, (draw % (end as u64 + 1)) as usize);
    }
}

/// Fully materialized procedural SQL world: authentic SQLite DDL, deterministic edge-case rows,
/// Hamming-distance [`IdentifierSwarm`] haystack rows, distractor tables, decoy sentinel columns,
/// and partition-isolated identifiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProceduralSqlWorld {
    pub spec: ProceduralWorldSpec,
    pub domain_slug: String,
    pub domain_concept: String,
    pub primary_metric_concept: String,
    pub child_metric_concept: String,
    pub primary_table: String,
    pub pk: PrimaryKeyColumns,
    pub handle_col: String,
    pub group_col: String,
    pub metric_col: String,
    pub rate_col: String,
    pub quoted_extras: Option<QuotedKeywordExtraColumns>,
    pub nullable_real_cols: Option<NullableRealColumns>,
    pub primary_facet_cols: Vec<String>,
    pub primary_decoy_cols: Vec<String>,
    pub catalog: WorldCatalog,
    pub distractors: Vec<DistractorTableSchema>,
    /// Six canonical primary rows: `[0]=allow, [1]=ask, [2]=unref(NULL/-3.75), [3]=empty_mid_owner(NULL/+2.25), [4]=cluster_a, [5]=cluster_b`.
    pub primary_rows: std::collections::BTreeMap<PrimaryEntityId,SeededPrimaryRow>,
    /// Near-colliding entity handle swarm centered on `primary_rows[&PrimaryEntityId::BASELINE_ALPHA].handle`.
    pub identifier_swarm: IdentifierSwarm,
    /// Additional haystack rows (`row_haystack_size - 6`) positioned around `primary_rows` by `NeedleDepth`.
    pub haystack_rows: Vec<SeededPrimaryRow>,
    pub group_alpha: String,
    pub group_beta: String,
    pub dormant_group: String,
    pub cluster_handle: String,
    pub having_threshold: i64,
    pub missing_key: PrimaryKeyValue,
    pub base_insert_key: PrimaryKeyValue,
    pub base_insert_handle: String,
    layout: SeededRowLayout,
    pub mid_base_id: i64,
    pub leaf_base_id: i64,
    pub child_base_id: i64,
    pub backfill_stamp: String,
}

#[must_use]
pub fn qi(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

#[must_use]
pub fn sql_ident(ident: &str, quoting: QuotingStyle) -> String {
    let requires_quotes = quoting == QuotingStyle::AnsiQuotedKeywordsAndSpaces
        || ident.contains(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    if requires_quotes {
        qi(ident)
    } else {
        ident.to_string()
    }
}

#[must_use]
pub fn sql_str(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "''"))
}

pub fn format_real_sql(val: f64) -> String {
    if val.fract() == 0.0 {
        format!("{val:.1}")
    } else {
        format!("{val}")
    }
}


impl ProceduralSqlWorld {
    #[must_use]
    pub fn new(mut spec: ProceduralWorldSpec) -> Self {
        let k = spec.stress_vector.ambiguity_cluster_cardinality.clamp(1, 6);
        spec.stress_vector.ambiguity_cluster_cardinality = k;
        let min_focal = minimum_focal_rows(k);
        spec.haystack_row_count = spec.haystack_row_count.clamp(min_focal, MAX_PROCEDURAL_HAYSTACK_ROWS);
        spec.stress_vector.row_haystack_size = spec.haystack_row_count;
        let pack = domain_pack(spec.partition, spec.domain_index);
        let qpack = quoted_column_pack(spec.partition, spec.seed);
        let is_opaque = spec.quoting == QuotingStyle::OpaqueGibberish;
        let mut used_opaque = BTreeSet::new();
        let mut next_opaque = |is_table: bool, slot: usize| -> String {
            opaque_gibberish_ident(spec.partition, is_table, spec.seed, slot, &mut used_opaque)
        };

        let primary_table = if is_opaque {
            next_opaque(true, 0)
        } else {
            pack.primary_stem.to_string()
        };

        let pk = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => PrimaryKeyColumns::Single {
                col: if is_opaque {
                    next_opaque(false, 1)
                } else {
                    pack.pk_stem.to_string()
                },
            },
            PkStorageKind::SwarmUuidSlug => PrimaryKeyColumns::TextSlug {
                col: if is_opaque {
                    next_opaque(false, 1)
                } else {
                    pack.pk_stem.to_string()
                },
            },
            PkStorageKind::CompositeTwoColWithoutRowid => {
                PrimaryKeyColumns::CompositeWithoutRowid {
                    k1_col: if is_opaque {
                        next_opaque(false, 1)
                    } else {
                        pack.composite_k1_stem.to_string()
                    },
                    k2_col: if is_opaque {
                        next_opaque(false, 2)
                    } else {
                        pack.composite_k2_stem.to_string()
                    },
                }
            }
        };

        let (handle_col, group_col, metric_col, rate_col, quoted_extras) = match spec.quoting {
            QuotingStyle::CleanSnakeCase => (
                pack.handle_stem.to_string(),
                pack.group_stem.to_string(),
                pack.metric_stem.to_string(),
                pack.rate_stem.to_string(),
                None,
            ),
            QuotingStyle::OpaqueGibberish => (
                next_opaque(false, 3),
                next_opaque(false, 4),
                next_opaque(false, 5),
                next_opaque(false, 6),
                None,
            ),
            QuotingStyle::AnsiQuotedKeywordsAndSpaces => {
                let (passed, pending, rev) = match spec.partition {
                    WorldPartition::CalibrationTrain => (
                        "GATE_CLEARED".to_string(),
                        "GATE_QUEUED".to_string(),
                        "GATE_RECHECKED".to_string(),
                    ),
                    WorldPartition::HeldOutEval => (
                        "AUDIT_PASSED".to_string(),
                        "AUDIT_STAGED".to_string(),
                        "AUDIT_REVERIFIED".to_string(),
                    ),
                };
                (
                    qpack.handle_kw_col.to_string(),
                    qpack.group_kw_col.to_string(),
                    qpack.limit_kw_col.to_string(),
                    qpack.spaced_rate_col.to_string(),
                    Some(QuotedKeywordExtraColumns {
                        order_kw_col: qpack.order_kw_col.to_string(),
                        check_kw_col: qpack.check_kw_col.to_string(),
                        check_passed_val: passed,
                        check_pending_val: pending,
                        check_reverified_val: rev,
                    }),
                )
            }
        };

        let nullable_real_cols = spec.nullable_real.then(|| NullableRealColumns {
            offset_col: if is_opaque {
                next_opaque(false, 7)
            } else {
                pack.offset_real_stem.to_string()
            },
            drift_col: if is_opaque {
                next_opaque(false, 8)
            } else {
                pack.drift_real_stem.to_string()
            },
            stamp_col: if is_opaque {
                next_opaque(false, 9)
            } else {
                pack.stamp_stem.to_string()
            },
        });

        let decoy_cols: Vec<String> = (0..spec.decoy_column_count)
            .map(|i| {
                if is_opaque {
                    next_opaque(false, 20 + i)
                } else {
                    decoy_column_name(spec.partition, i)
                }
            })
            .collect();

        let core_primary_count = pk.count()
            + 4
            + quoted_extras.as_ref().map_or(0, |_| 2)
            + nullable_real_cols.as_ref().map_or(0, |_| 3);
        let primary_facet_count = spec
            .columns_per_table
            .saturating_sub(core_primary_count + decoy_cols.len());
        let primary_facet_cols: Vec<String> = (0..primary_facet_count)
            .map(|i| {
                if is_opaque {
                    next_opaque(false, 60 + i)
                } else {
                    extra_facet_column_name_for_quoting(spec.partition, spec.quoting, spec.seed, i)
                }
            })
            .collect();

        let build_child = |next_opaque: &mut dyn FnMut(bool, usize) -> String| {
            let core = 1 + pk.count() + 2;
            let n_decoys = decoy_cols.len().min(spec.columns_per_table.saturating_sub(core));
            let decoys: Vec<String> = (0..n_decoys)
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 200 + i)
                    } else {
                        decoy_cols[i].clone()
                    }
                })
                .collect();
            let facets = (0..spec.columns_per_table.saturating_sub(core + decoys.len()))
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 240 + i)
                    } else {
                        extra_facet_column_name_for_quoting(
                            spec.partition,
                            spec.quoting,
                            spec.seed ^ 0x1111,
                            i,
                        )
                    }
                })
                .collect();
            ChildTableSchema {
                table_name: if is_opaque {
                    next_opaque(true, 190)
                } else {
                    pack.child_stem.to_string()
                },
                pk_col: if is_opaque {
                    next_opaque(false, 191)
                } else {
                    child_pk_column_name(spec.partition).to_string()
                },
                fk_cols: pk.clone(),
                counted_col: if is_opaque {
                    next_opaque(false, 192)
                } else {
                    child_counted_column_name(spec.partition).to_string()
                },
                note_col: if is_opaque {
                    next_opaque(false, 193)
                } else {
                    child_note_column_name(spec.partition).to_string()
                },
                facet_cols: facets,
                decoy_cols: decoys,
            }
        };

        let build_hierarchy = |next_opaque: &mut dyn FnMut(bool, usize) -> String| {
            let mid_core = 1 + pk.count() + 2;
            let n_mid_decoys = decoy_cols
                .len()
                .min(spec.columns_per_table.saturating_sub(mid_core));
            let mid_decoys: Vec<String> = (0..n_mid_decoys)
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 350 + i)
                    } else {
                        decoy_cols[i].clone()
                    }
                })
                .collect();
            let mid_facets = (0..spec.columns_per_table.saturating_sub(mid_core + mid_decoys.len()))
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 390 + i)
                    } else {
                        extra_facet_column_name_for_quoting(
                            spec.partition,
                            spec.quoting,
                            spec.seed ^ 0x2222,
                            i,
                        )
                    }
                })
                .collect();

            let leaf_core = 5;
            let n_leaf_decoys = decoy_cols
                .len()
                .min(spec.columns_per_table.saturating_sub(leaf_core));
            let leaf_decoys: Vec<String> = (0..n_leaf_decoys)
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 520 + i)
                    } else {
                        decoy_cols[i].clone()
                    }
                })
                .collect();
            let leaf_facets = (0..spec.columns_per_table.saturating_sub(leaf_core + leaf_decoys.len()))
                .map(|i| {
                    if is_opaque {
                        next_opaque(false, 560 + i)
                    } else {
                        extra_facet_column_name_for_quoting(
                            spec.partition,
                            spec.quoting,
                            spec.seed ^ 0x3333,
                            i,
                        )
                    }
                })
                .collect();

            let (open_v, settled_v, void_v) = match spec.partition {
                WorldPartition::CalibrationTrain => (
                    "MANIFEST_LIVE".to_string(),
                    "MANIFEST_CLOSED".to_string(),
                    "MANIFEST_CANCELLED".to_string(),
                ),
                WorldPartition::HeldOutEval => (
                    "LEDGER_OPEN".to_string(),
                    "LEDGER_SETTLED".to_string(),
                    "LEDGER_VOIDED".to_string(),
                ),
            };
            let mid_pk_c = if is_opaque {
                next_opaque(false, 341)
            } else {
                mid_pk_column_name(spec.partition).to_string()
            };
            let leaf_fk_c = if is_opaque {
                next_opaque(false, 512)
            } else {
                mid_pk_column_name(spec.partition).to_string()
            };
            StarChainSchema {
                mid_table: if is_opaque {
                    next_opaque(true, 340)
                } else {
                    pack.child_stem.to_string()
                },
                mid_pk_col: mid_pk_c,
                mid_fk_cols: pk.clone(),
                mid_status_col: if is_opaque {
                    next_opaque(false, 342)
                } else {
                    mid_status_column_name(spec.partition).to_string()
                },
                mid_stamp_col: if is_opaque {
                    next_opaque(false, 343)
                } else {
                    mid_stamp_column_name(spec.partition).to_string()
                },
                mid_open_val: open_v,
                mid_settled_val: settled_v,
                mid_void_val: void_v,
                mid_facet_cols: mid_facets,
                mid_decoy_cols: mid_decoys,
                leaf_table: if is_opaque {
                    next_opaque(true, 510)
                } else {
                    pack.leaf_stem.to_string()
                },
                leaf_pk_col: if is_opaque {
                    next_opaque(false, 511)
                } else {
                    leaf_pk_column_name(spec.partition).to_string()
                },
                leaf_mid_fk_col: leaf_fk_c,
                leaf_item_col: if is_opaque {
                    next_opaque(false, 513)
                } else {
                    leaf_item_column_name(spec.partition).to_string()
                },
                leaf_qty_col: if is_opaque {
                    next_opaque(false, 514)
                } else {
                    leaf_qty_column_name(spec.partition).to_string()
                },
                leaf_unit_col: if is_opaque {
                    next_opaque(false, 515)
                } else {
                    leaf_unit_column_name(spec.partition).to_string()
                },
                leaf_facet_cols: leaf_facets,
                leaf_decoy_cols: leaf_decoys,
            }
        };
        let catalog = WorldCatalog::new(&spec, &pk, &primary_table, &handle_col, &metric_col,
            build_child, build_hierarchy, &mut next_opaque);

        let distractor_count = spec.table_count.saturating_sub(spec.topology.min_tables());
        let distractors: Vec<DistractorTableSchema> = (0..distractor_count)
            .map(|idx| {
                let n_d_decoys = decoy_cols
                    .len()
                    .min(spec.columns_per_table.saturating_sub(2));
                let d_decoys: Vec<String> = (0..n_d_decoys)
                    .map(|i| {
                        if is_opaque {
                            next_opaque(false, 1_000 + idx * 140 + i)
                        } else {
                            decoy_cols[i].clone()
                        }
                    })
                    .collect();
                let d_facets = (0..spec.columns_per_table.saturating_sub(1 + d_decoys.len()))
                    .map(|c| {
                        if is_opaque {
                            next_opaque(false, 1_030 + idx * 140 + c)
                        } else {
                            distractor_facet_column_name(
                                spec.partition,
                                spec.quoting,
                                spec.seed ^ (0x4400 + idx as u64),
                                c,
                            )
                        }
                    })
                    .collect();
                DistractorTableSchema {
                    table_name: if is_opaque {
                        next_opaque(true, 900 + idx)
                    } else {
                        distractor_table_name(spec.partition, spec.quoting, &pack, spec.seed, idx)
                    },
                    pk_col: if is_opaque {
                        next_opaque(false, 950 + idx)
                    } else {
                        distractor_pk_column_name(spec.partition).to_string()
                    },
                    facet_cols: d_facets,
                    decoy_cols: d_decoys,
                }
            })
            .collect();

        // Uniform trailing-digit jitter so BPE numeric tails cover `0..9` uniformly.
        let jitter = (mix64(spec.seed, 0x517C_C1B7) % 30) as i64;
        let pk_base = 10_000
            + 1_000 * (spec.domain_index as i64 + 1)
            + ((mix64(spec.seed, 0x77) % 9) as i64 + 1);
        let slug_low = pack.slug_prefix.to_ascii_lowercase();
        let dom = spec.domain_index + 1;
        let id_pfx = format!("{slug_low}-{dom:02}");
        let (slug_slot_char, slug_pre_char, slug_post_char) = match spec.partition {
            WorldPartition::CalibrationTrain => ('n', 'a', 'z'),
            WorldPartition::HeldOutEval => ('w', 'b', 'y'),
        };
        let (k1_pre_hay, k1_a, k1_b, k1_c, k1_post_hay, k1_missing) = match spec.partition {
            WorldPartition::CalibrationTrain => (
                format!("{}-SEC-A0", pack.slug_prefix),
                format!("{}-SEC-N1", pack.slug_prefix),
                format!("{}-SEC-N2", pack.slug_prefix),
                format!("{}-SEC-N3", pack.slug_prefix),
                format!("{}-SEC-Z0", pack.slug_prefix),
                format!("{}-SEC-Z9", pack.slug_prefix),
            ),
            WorldPartition::HeldOutEval => (
                format!("{}-BAY-A0", pack.slug_prefix),
                format!("{}-BAY-B1", pack.slug_prefix),
                format!("{}-BAY-B2", pack.slug_prefix),
                format!("{}-BAY-B3", pack.slug_prefix),
                format!("{}-BAY-Y0", pack.slug_prefix),
                format!("{}-BAY-Y9", pack.slug_prefix),
            ),
        };

        let make_key = |slot: usize| -> PrimaryKeyValue {
            match spec.pk_storage {
                PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + slot as i64),
                PkStorageKind::SwarmUuidSlug => {
                    PrimaryKeyValue::TextSlug(format!("{id_pfx}-{slug_slot_char}{:02}", slot + 1))
                }
                PkStorageKind::CompositeTwoColWithoutRowid => {
                    let (k1, k2) = if slot < 3 {
                        (k1_a.clone(), slot as i64 + 1)
                    } else {
                        (k1_b.clone(), slot as i64 - 2)
                    };
                    PrimaryKeyValue::Composite { k1, k2 }
                }
            }
        };

        let missing_key = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => {
                PrimaryKeyValue::Single(999_991 + (spec.domain_index as i64))
            }
            PkStorageKind::SwarmUuidSlug => {
                PrimaryKeyValue::TextSlug(format!("{id_pfx}-{slug_post_char}999"))
            }
            PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                k1: k1_missing,
                k2: 99,
            },
        };
        let base_insert_key = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + 50),
            PkStorageKind::SwarmUuidSlug => {
                PrimaryKeyValue::TextSlug(format!("{id_pfx}-{slug_slot_char}50"))
            }
            PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                k1: k1_c,
                k2: 1,
            },
        };

        let clean_owner = pack
            .owner_prefix
            .trim_start_matches("cal_")
            .trim_start_matches("eval_");
        let (group_alpha, group_beta, dormant_group) = match spec.partition {
            WorldPartition::CalibrationTrain => (
                format!("{clean_owner}_north"),
                format!("{clean_owner}_south"),
                format!("{clean_owner}_reserve"),
            ),
            WorldPartition::HeldOutEval => (
                format!("{clean_owner}_west"),
                format!("{clean_owner}_east"),
                format!("{clean_owner}_standby"),
            ),
        };

        let tag_num = (mix64(spec.seed, 0x99) % 89) + 10;
        // Sample one neutral lane per distinct handle. Keep the domain prefix outside
        // the swarm mutations so every near miss belongs to this partition.
        let lanes = shuffled_ranks::<32>(spec.seed, 0x4c41_4e45);
        let stem = |i: usize| format!("{tag_num}-u{:02}", lanes[i] + 1);
        let handle = |i| format!("{}-{}", pack.slug_prefix, stem(i).to_ascii_uppercase());
        let [allow_handle, ask_handle, unref_handle, empty_mid_handle, shared_handle, base_insert_handle] =
            std::array::from_fn(handle);
        let cluster_handle = if k == 1 { allow_handle.clone() } else { shared_handle };
        let focal_limit = spec.haystack_row_count.min(14);
        let mut focal_runner = super::roguelite_deck::seeded_test_runner(mix64(spec.seed, 0x464f_4341));
        let focal_count = super::roguelite_deck::draw_strategy(&mut focal_runner, min_focal..=focal_limit);
        let swarm_stem = stem(0);

        let raw_swarm = generate_identifier_swarm(
            &swarm_stem,
            spec.stress_vector.identifier_swarm_collision.max(2),
            spec.stress_vector.collision_locus,
            spec.seed,
        );
        let prefixed_swarm_ids: Vec<String> = raw_swarm
            .identifiers
            .iter()
            .map(|s| format!("{}-{}", pack.slug_prefix, s.to_ascii_uppercase()))
            .collect();
        let identifier_swarm = IdentifierSwarm {
            target_identifier: allow_handle.clone(),
            target_index: raw_swarm.target_index,
            locus: raw_swarm.locus,
            identifiers: prefixed_swarm_ids,
            min_hamming_distance: raw_swarm.min_hamming_distance,
        };

        let (check_ok, check_hold) = match &quoted_extras {
            Some(q) => (q.check_passed_val.clone(), q.check_pending_val.clone()),
            None => match spec.partition {
                WorldPartition::CalibrationTrain => {
                    ("STATUS_ACTIVE".to_string(), "STATUS_HOLD".to_string())
                }
                WorldPartition::HeldOutEval => {
                    ("STATE_READY".to_string(), "STATE_PAUSED".to_string())
                }
            },
        };

        let (s1, s2, s3, s4, s5, backfill_stamp) = match spec.partition {
            WorldPartition::CalibrationTrain => (
                "2026-04-02T07:00:00Z".to_string(),
                "2026-04-06T11:30:00Z".to_string(),
                "2026-04-09T15:15:00Z".to_string(),
                "2026-04-12T09:45:00Z".to_string(),
                "2026-04-15T18:00:00Z".to_string(),
                "2026-04-20T08:00:00Z".to_string(),
            ),
            WorldPartition::HeldOutEval => (
                "2026-02-03T09:00:00Z".to_string(),
                "2026-02-08T14:30:00Z".to_string(),
                "2026-02-14T11:15:00Z".to_string(),
                "2026-02-19T16:20:00Z".to_string(),
                "2026-02-24T08:10:00Z".to_string(),
                "2026-03-15T08:00:00Z".to_string(),
            ),
        };

        let extra_haystack_count = spec.haystack_row_count.saturating_sub(focal_count);
        let needle_index = spec.stress_vector.needle_depth.needle_row_index(extra_haystack_count + focal_count);
        let mut primary_ranks: Vec<_> = (0..focal_count).collect();
        shuffle_ranks(&mut primary_ranks, spec.seed, 0x5241_4e4b);
        // Each possible role-0 rank must leave enough haystack keys on either side.
        let low = needle_index.saturating_sub(extra_haystack_count);
        let high = needle_index.min(focal_count - 1);
        let needle_rank = low + (mix64(spec.seed, 0x4e45_4544) % (high - low + 1) as u64) as usize;
        let old_position = primary_ranks.iter().position(|&rank| rank == needle_rank).unwrap();
        primary_ranks.swap(0, old_position);
        let pre_hay_count = needle_index - needle_rank;
        let reserved_handles = [
            allow_handle.as_str(),
            ask_handle.as_str(),
            unref_handle.as_str(),
            empty_mid_handle.as_str(),
            cluster_handle.as_str(),
            base_insert_handle.as_str(),
        ];
        let near_misses: Vec<String> = identifier_swarm
            .identifiers
            .iter()
            .enumerate()
            .filter(|(idx, s)| {
                *idx != identifier_swarm.target_index && !reserved_handles.contains(&s.as_str())
            })
            .map(|(_, s)| s.clone())
            .collect();
        let mut haystack_rows = Vec::with_capacity(extra_haystack_count);
        for h_idx in 0..extra_haystack_count {
            let is_pre = h_idx < pre_hay_count;
            let h_key = match spec.pk_storage {
                PkStorageKind::SingleIntegerPk => {
                    if is_pre {
                        PrimaryKeyValue::Single(1_000 + h_idx as i64)
                    } else {
                        PrimaryKeyValue::Single(pk_base + 100 + h_idx as i64)
                    }
                }
                PkStorageKind::SwarmUuidSlug => {
                    let band_char = if is_pre { slug_pre_char } else { slug_post_char };
                    PrimaryKeyValue::TextSlug(format!("{id_pfx}-{band_char}{:03}", h_idx + 1))
                }
                PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                    k1: if is_pre {
                        k1_pre_hay.clone()
                    } else {
                        k1_post_hay.clone()
                    },
                    k2: (h_idx + 1) as i64,
                },
            };
            let h_handle = if h_idx < near_misses.len() {
                near_misses[h_idx].clone()
            } else if let Some(first_miss) = near_misses.first() {
                format!("{first_miss}-H{:04}", h_idx + 1)
            } else {
                format!("{}-{tag_num}-HAY{:04}", pack.slug_prefix, h_idx + 1)
            };
            haystack_rows.push(SeededPrimaryRow {
                key: h_key,
                handle: h_handle,
                group_val: if h_idx % 2 == 0 {
                    group_alpha.clone()
                } else {
                    group_beta.clone()
                },
                metric_val: 12 + (((h_idx as i64) * 7 + jitter) % 24),
                rate_val: 5 + (((h_idx as i64) * 3) % 15),
                order_rank: 50 + h_idx as i64,
                check_val: check_ok.clone(),
                offset_real: Some(0.25),
                drift_real: 0.5 + ((h_idx % 4) as f64) * 0.25,
                stamp_val: Some(s1.clone()),
            });
        }

        // Having threshold: Row 0 (`140 + 2*jitter`) >= threshold (`115 + 2*jitter`),
        // A shared handle qualifies on its aggregate while each individual candidate remains below the threshold.
        // Rows 1, 2, 3 (`45 + jitter`, `25 + jitter`, `35 + jitter`) individually < threshold.
        let having_threshold = 115 + 2 * jitter;
        let mut primary_rows = vec![
            SeededPrimaryRow {
                key: make_key(primary_ranks[0]),
                handle: allow_handle,
                group_val: group_alpha.clone(),
                metric_val: 140 + 2 * jitter,
                rate_val: 15 + (jitter % 9),
                order_rank: 30,
                check_val: check_ok.clone(),
                offset_real: Some(1.25),
                drift_real: -0.5,
                stamp_val: Some(s1),
            },
            SeededPrimaryRow {
                key: make_key(primary_ranks[1]),
                handle: ask_handle,
                group_val: group_beta.clone(),
                metric_val: 45 + jitter,
                rate_val: 25 + (jitter % 7),
                order_rank: 10,
                check_val: check_hold,
                offset_real: Some(-0.25),
                drift_real: -1.25,
                stamp_val: Some(s2),
            },
            SeededPrimaryRow {
                key: make_key(primary_ranks[2]),
                handle: unref_handle,
                group_val: group_alpha.clone(),
                metric_val: 25 + jitter,
                rate_val: 40 + (jitter % 5),
                order_rank: 20,
                check_val: check_ok.clone(),
                offset_real: None,
                drift_real: -3.75,
                stamp_val: None,
            },
            SeededPrimaryRow {
                key: make_key(primary_ranks[3]),
                handle: empty_mid_handle,
                group_val: group_beta.clone(),
                metric_val: 35 + jitter,
                rate_val: 12 + (jitter % 6),
                order_rank: 40,
                check_val: check_ok.clone(),
                offset_real: None,
                drift_real: 2.25,
                stamp_val: Some(s3),
            },
        ];
        for (idx, &rank) in primary_ranks.iter().enumerate().skip(4) {
            let slot = idx - 4;
            let candidate = k >= 2 && slot < k;
            let group_val = match slot {
                0 => group_alpha.clone(),
                1 => group_beta.clone(),
                _ => format!("{clean_owner}_{}", ["central", "coastal", "upland", "valley"][slot % 4]),
            };
            primary_rows.push(SeededPrimaryRow {
                key: make_key(rank),
                handle: if candidate { cluster_handle.clone() } else { format!("{}-F{}", pack.slug_prefix, idx) },
                group_val,
                metric_val: if candidate { 60 + 5 * slot as i64 + jitter } else { 12 + slot as i64 },
                rate_val: 18 + slot as i64 + jitter % 8,
                order_rank: 15 + 10 * slot as i64,
                check_val: check_ok.clone(),
                offset_real: Some(slot as f64 / 2.0),
                drift_real: 0.75 * (slot + 1) as f64,
                stamp_val: Some(if slot % 2 == 0 { s4.clone() } else { s5.clone() }),
            });
        }
        let drift_targets: Vec<_> = (0..primary_rows.len())
            .filter(|i| *i < 2 || *i >= 4)
            .map(PrimaryEntityId)
            .collect();

        let layout = SeededRowLayout {
            mid_ranks: MidLedgerId::ALL.into_iter().zip(shuffled_ranks::<6>(spec.seed, 0x4d49_4453)).collect(),
            child_ranks: shuffled_ranks(spec.seed, 0x4348_4944),
            drift_role: drift_targets[(mix64(spec.seed, 0x4452_4946) as usize) % drift_targets.len()],
            drift_excess: 1 + (mix64(spec.seed, 0x4558_4353) % 9) as i64,
        };
        let domain_idx = spec.domain_index as i64;
        let mut world = Self {
            spec,
            domain_slug: pack.domain_slug.to_string(),
            domain_concept: pack.domain_concept.to_string(),
            primary_metric_concept: pack.primary_metric_concept.to_string(),
            child_metric_concept: pack.child_metric_concept.to_string(),
            primary_table,
            pk,
            handle_col,
            group_col,
            metric_col,
            rate_col,
            quoted_extras,
            nullable_real_cols,
            primary_facet_cols,
            primary_decoy_cols: decoy_cols,
            catalog,
            distractors,
            primary_rows: primary_rows.into_iter().enumerate().map(|(idx, row)| (PrimaryEntityId(idx), row)).collect(),
            identifier_swarm,
            haystack_rows,
            group_alpha,
            group_beta,
            dormant_group,
            cluster_handle,
            having_threshold,
            missing_key,
            base_insert_key,
            base_insert_handle,
            layout,
            mid_base_id: 200 + 10 * domain_idx,
            leaf_base_id: 300 + 10 * domain_idx,
            child_base_id: 100 + 10 * domain_idx,
            backfill_stamp,
        };
        world.catalog.tables = world.lower_tables();
        world
    }

    pub fn child_schema(&self) -> Option<&ChildTableSchema> { self.catalog.graph.child() }
    pub fn star_schema(&self) -> Option<&StarChainSchema> { self.catalog.graph.star() }
    pub fn junction(&self) -> Option<&JunctionSchema> { self.catalog.graph.junction() }
    pub fn audit(&self) -> Option<&AuditTrailSchema> { self.catalog.graph.audit() }
    pub fn summary_view(&self) -> Option<&ViewBlueprint> { self.catalog.views.first() }

    /// Ordered list of all user table names in DDL creation order.
    #[must_use]
    pub fn all_table_names(&self) -> Vec<String> {
        self.catalog.tables.iter().map(|t| &t.name)
            .chain(self.catalog.views.iter().map(|v| &v.name)).cloned().collect()
    }

    /// All decoy sentinel column names present across the world's tables.
    #[must_use]
    pub fn decoy_columns(&self) -> &[String] {
        &self.primary_decoy_cols
    }


    /// Open a fresh in-memory `SqlxMultiDbBackend` populated with [`Self::setup_sql`].
    pub fn open_in_memory(&self) -> Result<SqlxMultiDbBackend> {
        let conn = SqlxMultiDbBackend::open_in_memory().context("open in-memory SQLite")?;
        conn.execute_raw_setup(&self.setup_sql())
            .context("execute procedural setup_sql")?;
        Ok(conn)
    }

    /// Materialize [`Self::setup_sql`] into a SQLite file at `path`.
    pub fn write_sqlite_file(&self, path: &Path) -> Result<()> {
        if path.exists() {
            std::fs::remove_file(path)
                .with_context(|| format!("remove existing sqlite file {path:?}"))?;
        }
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.to_path_buf()))
            .with_context(|| format!("open sqlite file {path:?}"))?;
        conn.execute_raw_setup(&self.setup_sql())
            .with_context(|| format!("seed sqlite file {path:?}"))?;
        Ok(())
    }

    /// Open an undiscovered `LiveSqlSessionDriver` on this world with optional `additional_dml`.
    pub fn open_session_driver(
        &self,
        read_only: bool,
        yolo: bool,
        additional_dml: &[String],
    ) -> Result<LiveSqlSessionDriver> {
        let mut setup = self.setup_sql();
        for stmt in additional_dml {
            setup.push_str(stmt);
            if !stmt.trim_end().ends_with(';') {
                setup.push(';');
            }
            setup.push('\n');
        }
        let mut driver = LiveSqlSessionDriver::from_setup_sql(&setup, DEFAULT_DRIVER_MAX_WRITE_ROWS)
            .context("open LiveSqlSessionDriver on ProceduralSqlWorld")?
            .with_yolo(yolo);
        driver.set_read_only(read_only)?;
        Ok(driver)
    }

    /// Extract every lowercased table name, column name, and string literal/slug for
    /// strict partition disjointness verification (`CalibrationTrain ⊥ HeldOutEval ⊥ examples/*.sqlite`).
    #[must_use]
    pub fn identifier_inventory(&self) -> WorldIdentifierInventory {
        let mut inv = WorldIdentifierInventory::default();
        for t in self.all_table_names() {
            inv.tables_lower.insert(t.to_ascii_lowercase());
        }
        for table in &self.catalog.tables {
            inv.columns_lower.extend(table.columns.iter().map(|name| name.to_ascii_lowercase()));
        }
        for view in &self.catalog.views {
            inv.columns_lower.insert(view.aggregate_col.to_ascii_lowercase());
        }
        self.catalog.graph.add_literals(&mut inv.slugs_lower);
        if let Some(q) = &self.quoted_extras {
            inv.slugs_lower.extend([&q.check_passed_val, &q.check_pending_val, &q.check_reverified_val].into_iter().map(|s| s.to_ascii_lowercase()));
        }
        if self.child_schema().is_some() {
            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let clean_owner = pack
                .owner_prefix
                .trim_start_matches("cal_")
                .trim_start_matches("eval_");
            let note_prefix = match self.spec.partition {
                WorldPartition::CalibrationTrain => format!("{clean_owner}_log"),
                WorldPartition::HeldOutEval => format!("{clean_owner}_audit"),
            };
            for suffix in ["a", "b", "c", "d"] {
                inv.slugs_lower
                    .insert(format!("{note_prefix}_{suffix}").to_ascii_lowercase());
            }
        }
        if let Some(st) = self.star_schema() {
            inv.slugs_lower.extend(self.mid_dates().into_iter().map(str::to_owned));
            for s in [&st.mid_open_val, &st.mid_settled_val, &st.mid_void_val] {
                inv.slugs_lower.insert(s.to_ascii_lowercase());
            }
            let pack = domain_pack(self.spec.partition, self.spec.domain_index);
            let items = match self.spec.partition {
                WorldPartition::CalibrationTrain => ["LOT-01", "LOT-02", "LOT-03", "LOT-ADD"],
                WorldPartition::HeldOutEval => ["PART-10", "PART-20", "PART-30", "PART-ADD"],
            };
            for item_sfx in items {
                inv.slugs_lower
                    .insert(format!("{}-{item_sfx}", pack.slug_prefix).to_ascii_lowercase());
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
        inv.slugs_lower.insert(self.dormant_group.to_ascii_lowercase());
        inv.slugs_lower.insert(self.base_insert_handle.to_ascii_lowercase());
        inv.slugs_lower.insert(self.backfill_stamp.to_ascii_lowercase());
        inv
    }
}


pub fn key_sql_literals(key: &PrimaryKeyValue) -> Vec<String> {
    match key {
        PrimaryKeyValue::Single(id) => vec![id.to_string()],
        PrimaryKeyValue::TextSlug(s) => vec![sql_str(s)],
        PrimaryKeyValue::Composite { k1, k2 } => vec![sql_str(k1), k2.to_string()],
    }
}
