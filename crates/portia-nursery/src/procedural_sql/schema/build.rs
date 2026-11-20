//! `ProceduralSqlWorld::new` constructor: singular-noun `DomainRoots` lowering, `~40%` `CHECK`
//! prevalence, unified `slot_ord` PK combinator, `IdentifierSwarm` near-miss centering around
//! `NeedleDepth`, and multi-row set-predicate seeding.

use std::collections::BTreeSet;

use crate::procedural_sql::{MidLedgerId, PrimaryEntityId};
use crate::roguelite_lattice::{generate_identifier_swarm, IdentifierSwarm};

use super::catalog::WorldCatalog;
use super::lexicon::{
    decoy_column_name, distractor_table_name, domain_pack, mix64, opaque_gibberish_ident,
    pk_suffix, quoted_column_pack, sample_facet_columns, DomainLexiconPack, WorldPartition,
};
use super::{
    ChildTableSchema, DistractorTableSchema, NullableRealColumns, PkStorageKind, PrimaryKeyColumns,
    PrimaryKeyValue, ProceduralSqlWorld, ProceduralWorldSpec, QuotedKeywordExtraColumns,
    QuotingStyle, SeededPrimaryRow, SeededRowLayout, StarChainSchema,
    MAX_PROCEDURAL_HAYSTACK_ROWS, minimum_focal_rows,
};

pub(crate) fn shuffled_ranks<const N: usize>(seed: u64, salt: u64) -> [usize; N] {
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

fn fill_decoys_and_facets(
    spec: &ProceduralWorldSpec,
    core_cols: usize,
    base_decoys: &[String],
    opaque_decoy_base: usize,
    opaque_facet_base: usize,
    facet_salt: u64,
    next_opaque: &mut dyn FnMut(bool, usize) -> String,
) -> (Vec<String>, Vec<String>) {
    let is_opaque = spec.quoting == QuotingStyle::OpaqueGibberish;
    let n_decoys = base_decoys
        .len()
        .min(spec.columns_per_table.saturating_sub(core_cols));
    let decoys: Vec<String> = (0..n_decoys)
        .map(|i| {
            if is_opaque {
                next_opaque(false, opaque_decoy_base + i)
            } else {
                base_decoys[i].clone()
            }
        })
        .collect();
    let n_facets = spec
        .columns_per_table
        .saturating_sub(core_cols + decoys.len());
    let facets = if is_opaque {
        (0..n_facets)
            .map(|i| next_opaque(false, opaque_facet_base + i))
            .collect()
    } else {
        sample_facet_columns(spec.partition, spec.seed ^ facet_salt, n_facets, false)
    };
    (decoys, facets)
}

fn build_child_schema(
    spec: &ProceduralWorldSpec,
    pack: &DomainLexiconPack,
    pk: &PrimaryKeyColumns,
    base_decoys: &[String],
    next_opaque: &mut dyn FnMut(bool, usize) -> String,
) -> ChildTableSchema {
    let is_opaque = spec.quoting == QuotingStyle::OpaqueGibberish;
    let (decoys, facets) = fill_decoys_and_facets(
        spec,
        1 + pk.count() + 2,
        base_decoys,
        200,
        240,
        0x1111,
        next_opaque,
    );
    let c_pk_sfx = pk_suffix(spec.seed, 0x202);
    ChildTableSchema {
        table_name: if is_opaque {
            next_opaque(true, 190)
        } else {
            pack.child_stem.to_string()
        },
        pk_col: if is_opaque {
            next_opaque(false, 191)
        } else {
            format!("{}_{c_pk_sfx}", pack.child_noun)
        },
        fk_cols: pk.clone(),
        counted_col: if is_opaque {
            next_opaque(false, 192)
        } else {
            pack.child_counted_col.to_string()
        },
        note_col: if is_opaque {
            next_opaque(false, 193)
        } else {
            pack.child_note_col.to_string()
        },
        facet_cols: facets,
        decoy_cols: decoys,
    }
}

fn build_star_hierarchy(
    spec: &ProceduralWorldSpec,
    pack: &DomainLexiconPack,
    pk: &PrimaryKeyColumns,
    base_decoys: &[String],
    next_opaque: &mut dyn FnMut(bool, usize) -> String,
) -> StarChainSchema {
    let is_opaque = spec.quoting == QuotingStyle::OpaqueGibberish;
    let (mid_decoys, mid_facets) = fill_decoys_and_facets(
        spec,
        1 + pk.count() + 2,
        base_decoys,
        350,
        390,
        0x2222,
        next_opaque,
    );
    let (leaf_decoys, leaf_facets) =
        fill_decoys_and_facets(spec, 5, base_decoys, 520, 560, 0x3333, next_opaque);
    let m_pk_sfx = pk_suffix(spec.seed, 0x202);
    let l_pk_sfx = pk_suffix(spec.seed, 0x303);
    let mid_pk_c = if is_opaque {
        next_opaque(false, 341)
    } else {
        format!("{}_{m_pk_sfx}", pack.child_noun)
    };
    let leaf_fk_c = if is_opaque {
        next_opaque(false, 512)
    } else {
        format!("{}_{m_pk_sfx}", pack.child_noun)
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
            pack.mid_status_col.to_string()
        },
        mid_stamp_col: if is_opaque {
            next_opaque(false, 343)
        } else {
            pack.mid_stamp_col.to_string()
        },
        mid_open_val: pack.mid_states[0].to_string(),
        mid_settled_val: pack.mid_states[1].to_string(),
        mid_void_val: pack.mid_states[2].to_string(),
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
            format!("{}_{l_pk_sfx}", pack.leaf_noun)
        },
        leaf_mid_fk_col: leaf_fk_c,
        leaf_item_col: if is_opaque {
            next_opaque(false, 513)
        } else {
            pack.leaf_item_col.to_string()
        },
        leaf_qty_col: if is_opaque {
            next_opaque(false, 514)
        } else {
            pack.leaf_qty_col.to_string()
        },
        leaf_unit_col: if is_opaque {
            next_opaque(false, 515)
        } else {
            pack.leaf_unit_col.to_string()
        },
        leaf_facet_cols: leaf_facets,
        leaf_decoy_cols: leaf_decoys,
    }
}

impl ProceduralSqlWorld {
    #[must_use]
    pub fn new(mut spec: ProceduralWorldSpec) -> Self {
        let k = spec.stress_vector.ambiguity_cluster_cardinality.clamp(1, 6);
        spec.stress_vector.ambiguity_cluster_cardinality = k;
        let min_focal = minimum_focal_rows(k);
        spec.haystack_row_count = spec
            .haystack_row_count
            .clamp(min_focal, MAX_PROCEDURAL_HAYSTACK_ROWS);
        spec.stress_vector.row_haystack_size = spec.haystack_row_count;

        let pack = domain_pack(spec.partition, spec.domain_index);
        let qpack = quoted_column_pack(spec.partition, spec.seed);
        let is_opaque = spec.quoting == QuotingStyle::OpaqueGibberish;
        let mut used_opaque = BTreeSet::new();
        let mut next_opaque = |is_table: bool, slot: usize| -> String {
            opaque_gibberish_ident(spec.partition, is_table, spec.seed, slot, &mut used_opaque)
        };

        let check_salt =
            0xC8EC_4001_u64.wrapping_add((spec.domain_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let has_metric_check = (spec.partition == WorldPartition::CalibrationTrain
            && spec.domain_index == 0)
            || (mix64(spec.seed, check_salt) % 100 < 40);

        let primary_table = if is_opaque {
            next_opaque(true, 0)
        } else {
            pack.primary_stem.to_string()
        };

        let p_pk_col = format!("{}_{}", pack.singular_noun, pk_suffix(spec.seed, 0x101));
        let pk = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => PrimaryKeyColumns::Single {
                col: if is_opaque { next_opaque(false, 1) } else { p_pk_col },
            },
            PkStorageKind::SwarmUuidSlug => PrimaryKeyColumns::TextSlug {
                col: if is_opaque { next_opaque(false, 1) } else { p_pk_col },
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
                        "gate_cleared".to_string(),
                        "gate_queued".to_string(),
                        "gate_rechecked".to_string(),
                    ),
                    WorldPartition::HeldOutEval => (
                        "audit_passed".to_string(),
                        "audit_staged".to_string(),
                        "audit_reverified".to_string(),
                    ),
                };
                (
                    pack.handle_stem.to_string(),
                    pack.group_stem.to_string(),
                    pack.metric_stem.to_string(),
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
            offset_col: if is_opaque { next_opaque(false, 7) } else { pack.offset_real_stem.to_string() },
            drift_col: if is_opaque { next_opaque(false, 8) } else { pack.drift_real_stem.to_string() },
            stamp_col: if is_opaque { next_opaque(false, 9) } else { pack.stamp_stem.to_string() },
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
        let primary_facet_cols: Vec<String> = if is_opaque {
            (0..primary_facet_count)
                .map(|i| next_opaque(false, 60 + i))
                .collect()
        } else {
            sample_facet_columns(spec.partition, spec.seed, primary_facet_count, true)
        };

        let catalog = WorldCatalog::new(
            &spec,
            &pk,
            &primary_table,
            &handle_col,
            &metric_col,
            |next| build_child_schema(&spec, &pack, &pk, &decoy_cols, next),
            |next| build_star_hierarchy(&spec, &pack, &pk, &decoy_cols, next),
            &mut next_opaque,
        );

        let distractor_count = spec.table_count.saturating_sub(spec.topology.min_tables());
        let distractors: Vec<DistractorTableSchema> = (0..distractor_count)
            .map(|idx| {
                let (d_decoys, d_facets) = fill_decoys_and_facets(
                    &spec,
                    1,
                    &decoy_cols,
                    1_000 + idx * 140,
                    1_030 + idx * 140,
                    0x4400 + idx as u64,
                    &mut next_opaque,
                );
                let d_pk_sfx = pk_suffix(spec.seed, 0x707 + idx as u64);
                DistractorTableSchema {
                    table_name: if is_opaque {
                        next_opaque(true, 900 + idx)
                    } else {
                        distractor_table_name(spec.partition, spec.quoting, &pack, spec.seed, idx)
                    },
                    pk_col: if is_opaque {
                        next_opaque(false, 950 + idx)
                    } else {
                        format!("{}_aux_{d_pk_sfx}", pack.singular_noun)
                    },
                    facet_cols: d_facets,
                    decoy_cols: d_decoys,
                }
            })
            .collect();

        let focal_limit = spec.haystack_row_count.min(14);
        let mut focal_runner =
            crate::procedural_sql::roguelite_deck::seeded_test_runner(mix64(spec.seed, 0x464f_4341));
        let focal_count =
            crate::procedural_sql::roguelite_deck::draw_strategy(&mut focal_runner, min_focal..=focal_limit);
        let extra_haystack_count = spec.haystack_row_count.saturating_sub(focal_count);
        let needle_index = spec
            .stress_vector
            .needle_depth
            .needle_row_index(extra_haystack_count + focal_count);
        let mut primary_ranks: Vec<_> = (0..focal_count).collect();
        shuffle_ranks(&mut primary_ranks, spec.seed, 0x5241_4e4b);
        let low = needle_index.saturating_sub(extra_haystack_count);
        let high = needle_index.min(focal_count - 1);
        let needle_rank = low + (mix64(spec.seed, 0x4e45_4544) % (high - low + 1) as u64) as usize;
        let old_position = primary_ranks.iter().position(|&r| r == needle_rank).unwrap();
        primary_ranks.swap(0, old_position);
        let pre_hay_count = needle_index - needle_rank;

        let jitter = (mix64(spec.seed, 0x517C_C1B7) % 30) as i64;
        let pk_base = 10_000
            + 1_200 * (spec.domain_index as i64 + 1)
            + ((mix64(spec.seed, 0x77) % 400) as i64);
        let hex_band: u32 = match spec.partition {
            WorldPartition::CalibrationTrain => 0x018a_0000,
            WorldPartition::HeldOutEval => 0x018d_0000,
        };
        let hex_base: u32 = hex_band
            + (((spec.domain_index as u32) << 12)
                | (((mix64(spec.seed, 0x5555) & 0x03FF) as u32) * 4));
        let make_slug_from_ord = |slot_ord: usize| -> String {
            let word = hex_base.wrapping_add(slot_ord as u32);
            let tail = ((mix64(spec.seed, (slot_ord as u64) ^ 0x9999) % 200) + 16) as u8;
            format!("{}_{word:08x}_{tail:02x}", pack.singular_noun)
        };

        let [k1_pre_hay, k1_a, k1_b, k1_c, k1_post_hay] = match spec.partition {
            WorldPartition::CalibrationTrain => ["P1", "P3", "P5", "P7", "P9"],
            WorldPartition::HeldOutEval => ["S1", "S3", "S5", "S7", "S9"],
        }
        .map(|s| format!("{}-{s}", pack.slug_prefix));

        let focal_ord = |rank: usize| -> usize { 2 * pre_hay_count + 2 * rank };
        let make_key = |rank: usize| -> PrimaryKeyValue {
            let ord = focal_ord(rank);
            match spec.pk_storage {
                PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + ord as i64),
                PkStorageKind::SwarmUuidSlug => PrimaryKeyValue::TextSlug(make_slug_from_ord(ord)),
                PkStorageKind::CompositeTwoColWithoutRowid => {
                    let (k1, k2) = if rank < 3 {
                        (k1_a.clone(), 12 + 2 * (rank as i64))
                    } else {
                        (k1_b.clone(), 12 + 2 * ((rank - 3) as i64))
                    };
                    PrimaryKeyValue::Composite { k1, k2 }
                }
            }
        };

        let gap_rank = ((mix64(spec.seed, 0x6A90) as usize) % focal_count.saturating_sub(1).max(1))
            .min(focal_count.saturating_sub(1));
        let missing_ord = focal_ord(gap_rank) + 1;
        let missing_key = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + missing_ord as i64),
            PkStorageKind::SwarmUuidSlug => PrimaryKeyValue::TextSlug(make_slug_from_ord(missing_ord)),
            PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                k1: k1_a.clone(),
                k2: 13,
            },
        };

        let insert_ord = 2 * (extra_haystack_count + focal_count) + 12;
        let base_insert_key = match spec.pk_storage {
            PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + insert_ord as i64),
            PkStorageKind::SwarmUuidSlug => PrimaryKeyValue::TextSlug(make_slug_from_ord(insert_ord)),
            PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                k1: k1_c,
                k2: 11,
            },
        };

        let group_alpha = pack.domain_groups[0].to_string();
        let group_beta = pack.domain_groups[1].to_string();
        let dormant_group = pack.dormant_group.to_string();

        let tag_num = (mix64(spec.seed, 0x99) % 89) + 10;
        let lanes = shuffled_ranks::<32>(spec.seed, 0x4c41_4e45);
        let stem = |i: usize| format!("{tag_num}-u{:02}", lanes[i % 32] + 1);
        let handle = |i: usize| format!("{}-{}", pack.slug_prefix, stem(i).to_ascii_uppercase());
        let [allow_handle, ask_handle, unref_handle, empty_mid_handle, shared_handle, base_insert_handle] =
            std::array::from_fn(handle);
        let cluster_handle = if k == 1 { allow_handle.clone() } else { shared_handle };

        let raw_swarm = generate_identifier_swarm(
            &stem(0),
            spec.stress_vector.identifier_swarm_collision.max(2),
            spec.stress_vector.collision_locus,
            spec.seed,
        );
        let identifier_swarm = IdentifierSwarm {
            target_identifier: allow_handle.clone(),
            target_index: raw_swarm.target_index,
            locus: raw_swarm.locus,
            identifiers: raw_swarm
                .identifiers
                .iter()
                .map(|s| format!("{}-{}", pack.slug_prefix, s.to_ascii_uppercase()))
                .collect(),
            min_hamming_distance: raw_swarm.min_hamming_distance,
        };

        let (check_ok, check_hold) = match &quoted_extras {
            Some(q) => (q.check_passed_val.clone(), q.check_pending_val.clone()),
            None => (pack.mid_states[0].to_string(), pack.mid_states[1].to_string()),
        };

        let day_shift = (mix64(spec.seed, 0x57A0) % 5) as u8;
        let min_slot = ["00", "15", "30", "45"][(mix64(spec.seed, 0x57A1) % 4) as usize];
        let (s1, s2, s3, s4, s5, backfill_stamp) = match spec.partition {
            WorldPartition::CalibrationTrain => (
                format!("2026-04-{:02}T07:{min_slot}:00Z", 2 + day_shift),
                format!("2026-04-{:02}T11:{min_slot}:00Z", 6 + day_shift),
                format!("2026-04-{:02}T15:{min_slot}:00Z", 10 + day_shift),
                format!("2026-04-{:02}T09:{min_slot}:00Z", 14 + day_shift),
                format!("2026-04-{:02}T18:{min_slot}:00Z", 18 + day_shift),
                format!("2026-04-{:02}T08:{min_slot}:00Z", 23 + day_shift),
            ),
            WorldPartition::HeldOutEval => (
                format!("2026-02-{:02}T09:{min_slot}:00Z", 3 + day_shift),
                format!("2026-02-{:02}T14:{min_slot}:00Z", 8 + day_shift),
                format!("2026-02-{:02}T11:{min_slot}:00Z", 12 + day_shift),
                format!("2026-02-{:02}T16:{min_slot}:00Z", 17 + day_shift),
                format!("2026-02-{:02}T08:{min_slot}:00Z", 21 + day_shift),
                format!("2026-03-{:02}T08:{min_slot}:00Z", 11 + day_shift),
            ),
        };
        let drift_cutoff = -1.5 - 0.25 * ((mix64(spec.seed, 0xD21F_7701) % 5) as f64);

        let reserved_handles: BTreeSet<&str> = [
            allow_handle.as_str(),
            ask_handle.as_str(),
            unref_handle.as_str(),
            empty_mid_handle.as_str(),
            cluster_handle.as_str(),
            base_insert_handle.as_str(),
        ]
        .into_iter()
        .collect();
        let near_misses: Vec<String> = identifier_swarm
            .identifiers
            .iter()
            .enumerate()
            .filter(|(idx, s)| {
                *idx != identifier_swarm.target_index && !reserved_handles.contains(s.as_str())
            })
            .map(|(_, s)| s.clone())
            .collect();

        // Place `near_misses[0]` at `haystack_rows[0]` and center `near_misses[1..]` around
        // `pre_hay_count` so the 8-row Rendezvous window around `NeedleDepth` carries pure
        // Hamming-distance lookalike handles with zero duplicate handles!
        let mut hay_handles: Vec<Option<String>> = vec![None; extra_haystack_count];
        if extra_haystack_count > 0 && !near_misses.is_empty() {
            hay_handles[0] = Some(near_misses[0].clone());
            let mut next_miss = 1usize;
            let mut order: Vec<usize> = (1..extra_haystack_count).collect();
            order.sort_by_key(|&idx| idx.abs_diff(pre_hay_count));
            for idx in order {
                if next_miss >= near_misses.len() {
                    break;
                }
                hay_handles[idx] = Some(near_misses[next_miss].clone());
                next_miss += 1;
            }
        }

        let mut haystack_rows = Vec::with_capacity(extra_haystack_count);
        let mut extra_null_alpha_seeded = 0usize;
        for (h_idx, assigned_handle) in hay_handles.into_iter().enumerate() {
            let is_pre = h_idx < pre_hay_count;
            let h_ord = if is_pre {
                2 * h_idx
            } else {
                2 * pre_hay_count + 2 * focal_count + 2 + 2 * (h_idx - pre_hay_count)
            };
            let h_key = match spec.pk_storage {
                PkStorageKind::SingleIntegerPk => PrimaryKeyValue::Single(pk_base + h_ord as i64),
                PkStorageKind::SwarmUuidSlug => PrimaryKeyValue::TextSlug(make_slug_from_ord(h_ord)),
                PkStorageKind::CompositeTwoColWithoutRowid => PrimaryKeyValue::Composite {
                    k1: if is_pre { k1_pre_hay.clone() } else { k1_post_hay.clone() },
                    k2: 10 + (h_idx as i64),
                },
            };
            let h_handle = assigned_handle.unwrap_or_else(|| {
                if let Some(first_miss) = near_misses.first() {
                    format!("{first_miss}-H{:04}", h_idx + 1)
                } else {
                    format!("{}-{tag_num}-HAY{:04}", pack.slug_prefix, h_idx + 1)
                }
            });
            let is_alpha_group = h_idx % 2 == 0;
            let (offset_real, drift_real, stamp_val) =
                if is_alpha_group && extra_null_alpha_seeded < 3 {
                    let k_slot = extra_null_alpha_seeded;
                    extra_null_alpha_seeded += 1;
                    (None, drift_cutoff - 0.5 - 0.5 * (k_slot as f64), None)
                } else {
                    (
                        Some(0.25 + ((h_idx % 3) as f64) * 0.25),
                        0.5 + ((h_idx % 4) as f64) * 0.25,
                        Some(s1.clone()),
                    )
                };
            haystack_rows.push(SeededPrimaryRow {
                key: h_key,
                handle: h_handle,
                group_val: if is_alpha_group { group_alpha.clone() } else { group_beta.clone() },
                metric_val: 12 + (((h_idx as i64) * 7 + jitter) % 24),
                rate_val: 5 + (((h_idx as i64) * 3) % 15),
                order_rank: 50 + h_idx as i64,
                check_val: check_ok.clone(),
                offset_real,
                drift_real,
                stamp_val,
            });
        }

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
                drift_real: -0.75,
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
                drift_real: drift_cutoff - 1.25,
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
        let cand_group_ranks = shuffled_ranks::<6>(spec.seed, 0x4752_5053);
        let mut seen_cand_groups = BTreeSet::new();
        let mut extra_null_ids = BTreeSet::new();
        for (idx, &rank) in primary_ranks.iter().enumerate().skip(4) {
            let slot = idx - 4;
            let candidate = k >= 2 && slot < k;
            let group_val = if candidate {
                let g = pack.domain_groups[cand_group_ranks[slot]].to_string();
                let inserted = seen_cand_groups.insert(g.clone());
                debug_assert!(inserted, "all k cluster candidates must carry distinct domain_groups");
                g
            } else {
                pack.domain_groups[slot % pack.domain_groups.len()].to_string()
            };
            let is_extra_null_alpha =
                !candidate && extra_null_alpha_seeded == 0 && group_val == group_alpha;
            if is_extra_null_alpha {
                extra_null_alpha_seeded += 1;
                extra_null_ids.insert(PrimaryEntityId(idx));
            }
            primary_rows.push(SeededPrimaryRow {
                key: make_key(rank),
                handle: if candidate { cluster_handle.clone() } else { handle(6 + idx) },
                group_val,
                metric_val: if candidate { 60 + 5 * slot as i64 + jitter } else { 14 + slot as i64 },
                rate_val: 18 + slot as i64 + jitter % 8,
                order_rank: 15 + 10 * slot as i64,
                check_val: check_ok.clone(),
                offset_real: if is_extra_null_alpha { None } else { Some((slot as f64 + 1.0) * 0.5) },
                drift_real: if is_extra_null_alpha {
                    drift_cutoff - 0.75
                } else {
                    0.75 * (slot + 1) as f64
                },
                stamp_val: if is_extra_null_alpha {
                    None
                } else {
                    Some(if slot % 2 == 0 { s4.clone() } else { s5.clone() })
                },
            });
        }

        let drift_targets: Vec<_> = (3..primary_rows.len())
            .map(PrimaryEntityId)
            .filter(|id| !extra_null_ids.contains(id))
            .collect();
        let layout = SeededRowLayout {
            mid_ranks: MidLedgerId::ALL
                .into_iter()
                .zip(shuffled_ranks::<6>(spec.seed, 0x4d49_4453))
                .collect(),
            child_ranks: shuffled_ranks(spec.seed, 0x4348_4944),
            drift_role: drift_targets[(mix64(spec.seed, 0x4452_4946) as usize) % drift_targets.len()],
            drift_excess: 3 + (mix64(spec.seed, 0x4558_4353) % 14) as i64,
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
            has_metric_check,
            quoted_extras,
            nullable_real_cols,
            primary_facet_cols,
            primary_decoy_cols: decoy_cols,
            catalog,
            distractors,
            primary_rows: primary_rows
                .into_iter()
                .enumerate()
                .map(|(idx, row)| (PrimaryEntityId(idx), row))
                .collect(),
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
}
