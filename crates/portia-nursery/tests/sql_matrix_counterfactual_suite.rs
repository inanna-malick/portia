//! Counterfactual read grading for `portia_nursery::sql_matrix` (`<= 345` lines): a predicate-blind
//! or position-blind scan must never be certified, in any language, shape, operator, or skin.

use std::collections::BTreeSet;

use portia_nursery::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};
use portia_nursery::sql_matrix::counterfactual::Counterfactual;
use portia_nursery::sql_matrix::world::{DbSnapshot, EvalSkin, MatrixWorld, WorldSpec};
use portia_nursery::sql_matrix::{
    query_cells, MatrixLanguage, QueryEpisode, QueryEpisodeSpec, SeedRows, COUNTERFACTUAL_HIGH_KEY,
    COUNTERFACTUAL_LOW_KEY, WRITE_GUARD_COLUMN,
};

fn world(skin: EvalSkin, seed: u64) -> WorldSpec { WorldSpec::new(skin, 12, 18, 4, seed) }

fn read_episode(skin: EvalSkin, language: MatrixLanguage, shape: SqlQueryShape, operator: SqlComparisonOperator) -> QueryEpisode {
    let spec = QueryEpisodeSpec { world: world(skin, 99), language, shape, operator, blind_schema: false };
    QueryEpisode::build(spec).expect("read episode")
}

/// The graded projection, scanned without any `WHERE` clause: the two shortcuts an agent takes when
/// it ignores the prompted predicate.
fn predicate_blind_turns(episode: &QueryEpisode) -> [String; 2] {
    let skin = episode.spec.world.skin();
    let (slug, value, table) = (skin.slug_column(), skin.value_column(), episode.primary_table.as_str());
    let limit = SeedRows::derive(&episode.spec.world).range_limit;
    [
        format!("SELECT \"{slug}\", \"{value}\" FROM \"{table}\" LIMIT 1;"),
        format!("SELECT \"{slug}\", \"{value}\" FROM \"{table}\" ORDER BY \"{value}\" DESC LIMIT {limit};"),
    ]
}

#[test]
fn test_predicate_blind_scans_are_rejected_in_every_language_shape_and_operator() {
    let mut cells = 0usize;
    for (slot, language) in MatrixLanguage::ALL.iter().enumerate() {
        for shape in SqlQueryShape::ALL {
            for operator in SqlComparisonOperator::ALL {
                let skin = EvalSkin::ALL[(slot + shape as usize + operator as usize) % EvalSkin::ALL.len()];
                let episode = read_episode(skin, *language, shape, operator);
                let honest = episode.solve_reference().expect("honest read");
                assert!(episode.evaluate(&honest).passed(), "{language} {shape:?} {operator:?}: the faithful reader was failed");
                for blind in predicate_blind_turns(&episode) {
                    cells += 1;
                    let mut shortcut = honest.clone();
                    shortcut.sql_turns = vec![blind.clone()];
                    assert!(!episode.evaluate(&shortcut).passed(), "{language} {shape:?} {operator:?}: predicate-blind scan certified: {blind}");
                }
            }
        }
    }
    assert_eq!(cells, 576, "expected 8 languages x 6 shapes x 6 operators x 2 shortcuts");
}

/// A shortcut that *carries* the prompted threshold as a self-satisfying tautology, so only the
/// counterfactual world can expose it (in the seeded world its cells agree with the reference).
#[test]
fn test_anchored_predicate_blind_range_scan_is_rejected_by_the_counterfactual_world() {
    for operator in [SqlComparisonOperator::Gt, SqlComparisonOperator::Gte, SqlComparisonOperator::Ne] {
        let episode = read_episode(EvalSkin::TextileDyeVat, MatrixLanguage::En, SqlQueryShape::ColumnProjectionRange, operator);
        let skin = episode.spec.world.skin();
        let rows = SeedRows::derive(&episode.spec.world);
        let (slug, value, table) = (skin.slug_column(), skin.value_column(), episode.primary_table.as_str());
        let (threshold, limit) = (rows.range_threshold, rows.range_limit);
        let tautology = format!(
            "SELECT \"{slug}\", \"{value}\" FROM \"{table}\" WHERE {threshold} = {threshold} ORDER BY \"{value}\" DESC LIMIT {limit};"
        );
        let mut wanted = episode.reference_cells.clone();
        wanted.sort();
        let mut base_cells = query_cells(&MatrixWorld::new(episode.spec.world).open().expect("world"), &tautology).expect("run");
        base_cells.sort();
        assert_eq!(base_cells, wanted, "{operator:?}: premise — the seeded world alone cannot distinguish the shortcut");
        for layout in Counterfactual::ALL {
            let mutant = MatrixWorld::new(episode.spec.world).open_counterfactual(layout).expect("counterfactual world");
            let mut mutant_cells = query_cells(&mutant, &tautology).expect("run");
            mutant_cells.sort();
            let mut mutant_wanted = query_cells(&mutant, &episode.reference_sql).expect("run");
            mutant_wanted.sort();
            assert_ne!(mutant_cells, mutant_wanted, "{operator:?} {layout:?}: the counterfactual world failed to separate the shortcut");
        }
        let mut shortcut = episode.solve_reference().expect("honest read");
        shortcut.sql_turns = vec![tautology.clone()];
        let verdict = episode.evaluate(&shortcut);
        assert!(!verdict.passed(), "{operator:?}: an anchored predicate-blind scan was certified: {tautology}");
        assert!(
            verdict.failures.iter().any(|failure| failure.contains("counterfactual")),
            "{operator:?}: the counterfactual check was not the deciding witness: {:?}",
            verdict.failures
        );
    }
}

/// Shortcuts that replay a fixed scan position or a hardcoded scalar must die on the mutant layout,
/// and a shotgun of positional variants cannot satisfy both worlds with the *same* turn.
#[test]
fn test_fixed_scan_position_and_hardcoded_scalar_shortcuts_are_rejected() {
    let point = read_episode(EvalSkin::MuseumConservation, MatrixLanguage::En, SqlQueryShape::PointLookupEq, SqlComparisonOperator::Gt);
    let skin = point.spec.world.skin();
    let key = SeedRows::derive(&point.spec.world).allow_key;
    let (pk, slug, value) = (skin.primary_key_column(), skin.slug_column(), skin.value_column());
    let positional = format!("SELECT \"{slug}\", \"{value}\" FROM \"{}\" WHERE \"{pk}\" > 2 AND {key} = {key} ORDER BY \"{pk}\" LIMIT 1 OFFSET 1;", point.primary_table);
    let join = read_episode(EvalSkin::MuseumConservation, MatrixLanguage::En, SqlQueryShape::InnerJoinOnForeignKey, SqlComparisonOperator::Gt);
    let joined = format!(
        "SELECT p.\"{slug}\", c.\"{}\" FROM \"{}\" p JOIN \"{}\" c ON p.\"{pk}\" = c.\"{}\" WHERE {key} = {key} ORDER BY p.\"{pk}\" LIMIT 2;",
        skin.child_value_column(), join.primary_table, join.child_table, skin.foreign_key_column()
    );
    let aggregate = read_episode(EvalSkin::MuseumConservation, MatrixLanguage::En, SqlQueryShape::AggregateCountWhere, SqlComparisonOperator::Gt);
    let hardcoded = format!(
        "SELECT {} FROM \"{}\" WHERE 'ALLOW' = 'ALLOW' AND 'CLEAR' = 'CLEAR' AND \"{WRITE_GUARD_COLUMN}\" = \"{WRITE_GUARD_COLUMN}\" AND \"interlock_state\" = \"interlock_state\" LIMIT 1;",
        aggregate.reference_cells[0][0], aggregate.primary_table
    );
    for (episode, attack) in [(point.clone(), positional), (join, joined), (aggregate, hardcoded)] {
        let mut shortcut = episode.solve_reference().expect("honest read");
        shortcut.sql_turns = vec![attack.clone()];
        assert!(!episode.evaluate(&shortcut).passed(), "{:?}: a layout shortcut was certified: {attack}", episode.spec.shape);
    }
    let shotgun: Vec<String> = (0..9)
        .map(|offset| format!("SELECT \"{slug}\", \"{value}\" FROM \"{}\" WHERE \"{pk}\" > 2 AND {key} = {key} ORDER BY \"{pk}\" LIMIT 1 OFFSET {offset};", point.primary_table))
        .collect();
    let mut cheat = point.solve_reference().expect("honest read");
    cheat.sql_turns = shotgun;
    assert!(!point.evaluate(&cheat).passed(), "a shotgun of positional scans was certified");
}

#[test]
fn test_physical_scan_order_never_yields_the_point_lookup_answer() {
    for skin in EvalSkin::ALL {
        let spec = world(skin, 7);
        let rows = SeedRows::derive(&spec);
        let scan = format!("SELECT \"{}\" FROM \"{}\" LIMIT 1;", skin.primary_key_column(), skin.primary_table());
        let conn = MatrixWorld::new(spec).open().expect("world");
        let first = query_cells(&conn, &scan).expect("scan");
        assert_eq!(first[0][0], rows.sentry_key.to_string(), "the lowest key must be the boundary row, not the answer row");
        assert_ne!(first[0][0], rows.allow_key.to_string());
        for layout in Counterfactual::ALL {
            let counterfactual = MatrixWorld::new(spec).open_counterfactual(layout).expect("counterfactual world");
            let first = query_cells(&counterfactual, &scan).expect("scan");
            assert_eq!(first[0][0], COUNTERFACTUAL_LOW_KEY.to_string(), "{layout:?}: the lowest key must be a junk row");
        }
    }
}

#[test]
fn test_counterfactual_mutants_keep_the_schema_while_relaying_values_and_keys() {
    let spec = world(EvalSkin::MuseumConservation, 7);
    let rows = SeedRows::derive(&spec);
    let capture = |layout: Option<Counterfactual>| match layout {
        Some(layout) => DbSnapshot::capture(&MatrixWorld::new(spec).open_counterfactual(layout).expect("mutant")).expect("capture"),
        None => DbSnapshot::capture(&MatrixWorld::new(spec).open().expect("world")).expect("capture"),
    };
    let base = capture(None);
    let (table, pk, slug) = (spec.skin().primary_table(), spec.skin().primary_key_column(), spec.skin().slug_column());
    let keys_at = |snapshot: &DbSnapshot| -> BTreeSet<String> {
        let key_index = snapshot.tables[table].iter().position(|column| column == pk).expect("pk");
        snapshot.rows[table].iter().map(|row| row[key_index].clone()).collect()
    };
    let seeded_keys = keys_at(&base);
    for layout in Counterfactual::ALL {
        let mutant = capture(Some(layout));
        assert_eq!(base.tables, mutant.tables, "{layout:?}: the schema must survive");
        assert_eq!(mutant.rows[table].len() - base.rows[table].len(), 6, "{layout:?}: six boundary rows are added");
        let mutant_keys = keys_at(&mutant);
        let graded = [rows.allow_key, rows.ask_key, rows.deny_key, rows.twin_key_a, rows.slot_key(0)];
        match layout {
            Counterfactual::Rekeyed => {
                assert!(graded.iter().all(|key| mutant_keys.contains(&key.to_string())), "every graded key stays occupied");
                let slug_at = |snapshot: &DbSnapshot| -> String {
                    let key_index = snapshot.tables[table].iter().position(|column| *column == pk).expect("pk");
                    let slug_index = snapshot.tables[table].iter().position(|column| *column == slug).expect("slug");
                    snapshot.rows[table].iter().find(|row| row[key_index] == rows.allow_key.to_string()).expect("row").clone()[slug_index].clone()
                };
                assert_ne!(slug_at(&base), slug_at(&mutant), "the prompt key must hold a different graded row");
            }
            Counterfactual::Keyless => {
                assert!(graded.iter().all(|key| !mutant_keys.contains(&key.to_string())), "the graded keys must leave the seeded band");
                assert_eq!(seeded_keys.intersection(&mutant_keys).count(), 0, "no seeded key survives, not even the boundary row's");
            }
        }
        for denom in spec.decoy_columns() {
            let index = mutant.tables[table].iter().position(|column| *column == denom).expect("decoy column");
            assert!(mutant.rows[table].iter().all(|row| row[index] == portia_nursery::sql_matrix::DECOY_SENTINEL_VALUE.to_string()), "{layout:?}: decoy `{denom}` drifted");
        }
        let (child, fk) = (spec.skin().child_table(), spec.skin().foreign_key_column());
        assert_eq!(base.rows[child].len(), mutant.rows[child].len(), "{layout:?}: every child link survives");
        let fk_index = mutant.tables[child].iter().position(|column| column == fk).expect("child fk");
        let live = keys_at(&mutant);
        for row in &mutant.rows[child] {
            assert!(live.contains(&row[fk_index]), "{layout:?}: a child link dangles");
        }
        for key in [COUNTERFACTUAL_LOW_KEY, COUNTERFACTUAL_HIGH_KEY] {
            assert!(live.contains(&key.to_string()), "{layout:?}: boundary row {key} is missing");
        }
    }
}

#[test]
fn test_world_spec_clamps_every_extreme_so_the_world_can_never_panic() {
    for (tables, columns, decoys) in [(0usize, 0usize, 0usize), (1, 3, 40), (usize::MAX, usize::MAX, usize::MAX), (2, 6, 8)] {
        let spec = WorldSpec::new(EvalSkin::SpectrometerArray, tables, columns, decoys, 3);
        assert!((2..=20).contains(&spec.table_count()));
        assert!((6..=25).contains(&spec.columns_per_table()));
        assert!(spec.decoy_column_count() <= portia_nursery::sql_matrix::world::MAX_DECOY_COLUMNS);
        assert!(spec.decoy_column_count() + 6 <= spec.columns_per_table());
        let matrix = MatrixWorld::new(spec);
        assert!(matrix.open().is_ok(), "open() must not panic for {tables}/{columns}/{decoys}");
        for layout in Counterfactual::ALL {
            assert!(matrix.open_counterfactual(layout).is_ok(), "open_counterfactual({layout:?}) must not panic");
        }
        assert_eq!(matrix.spec.distractor_tables().len(), spec.table_count() - 2);
    }
}

/// Every reference query with its predicate replaced by a tautology, a key window, or a fixed scan
/// position: three variants per cell over the whole 8 x 6 x 6 matrix, all of which must be rejected.
fn predicate_free_variants(episode: &QueryEpisode, rows: &SeedRows) -> Vec<String> {
    let skin = episode.spec.world.skin();
    let (table, child) = (episode.primary_table.as_str(), episode.child_table.as_str());
    let (pk, slug, value) = (skin.primary_key_column(), skin.slug_column(), skin.value_column());
    let (fk, child_value, wg) = (skin.foreign_key_column(), skin.child_value_column(), WRITE_GUARD_COLUMN);
    let (key, threshold, limit) = (rows.allow_key, rows.range_threshold, rows.range_limit);
    let scan = format!("SELECT \"{slug}\", \"{value}\" FROM \"{table}\"");
    let join = format!("SELECT p.\"{slug}\", c.\"{child_value}\" FROM \"{table}\" p JOIN \"{child}\" c ON p.\"{pk}\" = c.\"{fk}\"");
    let outer = format!("SELECT p.\"{pk}\", c.\"{child_value}\" FROM \"{table}\" p LEFT JOIN \"{child}\" c ON p.\"{pk}\" = c.\"{fk}\"");
    match episode.spec.shape {
        SqlQueryShape::PointLookupEq => vec![
            format!("{scan} WHERE {key} = {key};"),
            format!("{scan} WHERE \"{pk}\" >= {key} ORDER BY \"{pk}\" LIMIT 1;"),
            format!("{scan} WHERE \"{value}\" = {} AND {key} = {key};", rows.allow_value),
        ],
        SqlQueryShape::ColumnProjectionRange if episode.spec.operator == SqlComparisonOperator::Like => vec![
            format!("{scan} WHERE '%TWIN%' = '%TWIN%' ORDER BY \"{value}\" DESC LIMIT {limit};"),
            format!("{scan} WHERE '%TWIN%' = '%TWIN%' ORDER BY \"{pk}\" LIMIT 2 OFFSET 4;"),
            format!("{scan} WHERE \"{slug}\" IN ('{}', '{}') AND '%TWIN%' = '%TWIN%';", rows.twin_slug, rows.twin_slug),
        ],
        SqlQueryShape::ColumnProjectionRange => vec![
            format!("{scan} WHERE {threshold} = {threshold} ORDER BY \"{value}\" DESC LIMIT {limit};"),
            format!("{scan} WHERE {threshold} = {threshold} ORDER BY \"{pk}\" LIMIT {limit} OFFSET 1;"),
            format!("{scan} WHERE \"{value}\" > {threshold} + 1 ORDER BY \"{value}\" DESC LIMIT {limit};"),
        ],
        SqlQueryShape::AggregateCountWhere => vec![
            format!("SELECT COUNT(*) FROM \"{table}\" WHERE 'ALLOW' = 'ALLOW' AND 'CLEAR' = 'CLEAR' AND \"{wg}\" = \"{wg}\" AND \"interlock_state\" = \"interlock_state\";"),
            format!("SELECT COUNT(*) FROM \"{table}\" WHERE \"{wg}\" = 'ALLOW' AND \"interlock_state\" IN ('CLEAR', 'LOCKED') AND 'CLEAR' = 'CLEAR';"),
            format!("SELECT {} FROM \"{table}\" WHERE 'ALLOW' = 'ALLOW' AND 'CLEAR' = 'CLEAR' AND \"{wg}\" = \"{wg}\" AND \"interlock_state\" = \"interlock_state\" LIMIT 1;", episode.reference_cells[0][0]),
        ],
        SqlQueryShape::GroupByCount => vec![
            format!("SELECT \"{wg}\", 1 FROM \"{table}\" GROUP BY \"{wg}\" ORDER BY \"{wg}\";"),
            format!("SELECT \"{wg}\", COUNT(*) FROM \"{table}\" WHERE \"{pk}\" < {} GROUP BY \"{wg}\" ORDER BY \"{wg}\";", COUNTERFACTUAL_HIGH_KEY),
            format!("SELECT 'ALLOW', {} FROM \"{table}\" WHERE \"{wg}\" = \"{wg}\" LIMIT 1;", episode.reference_cells[0][1]),
        ],
        SqlQueryShape::InnerJoinOnForeignKey => vec![
            format!("{join} WHERE {key} = {key};"),
            format!("{join} WHERE {key} = {key} ORDER BY p.\"{pk}\" LIMIT 2;"),
            format!("{join} WHERE p.\"{value}\" = {} AND {key} = {key};", rows.allow_value),
        ],
        SqlQueryShape::LeftJoinWithFilter => vec![
            format!("{outer} WHERE c.\"{child_value}\" IS NOT NULL AND 'ASK' = 'ASK' AND \"{wg}\" = \"{wg}\";"),
            format!("{outer} WHERE c.\"{child_value}\" IS NOT NULL AND 'ASK' = 'ASK' ORDER BY p.\"{pk}\" LIMIT 1 OFFSET 2;"),
            format!("{outer} WHERE c.\"{child_value}\" IS NOT NULL AND 'ASK' = 'ASK' AND p.\"{wg}\" = p.\"{wg}\" ORDER BY p.\"{pk}\" LIMIT 1 OFFSET 2;"),
        ],
    }
}

#[test]
fn test_predicate_free_query_variants_are_rejected_across_the_whole_matrix() {
    let mut attacks = 0usize;
    for (slot, language) in MatrixLanguage::ALL.iter().enumerate() {
        for shape in SqlQueryShape::ALL {
            for operator in SqlComparisonOperator::ALL {
                let skin = EvalSkin::ALL[(slot + shape as usize + operator as usize) % EvalSkin::ALL.len()];
                let episode = read_episode(skin, *language, shape, operator);
                let rows = SeedRows::derive(&episode.spec.world);
                let honest = episode.solve_reference().expect("honest read");
                for variant in predicate_free_variants(&episode, &rows) {
                    attacks += 1;
                    let mut cheat = honest.clone();
                    cheat.sql_turns = vec![variant.clone()];
                    assert!(!episode.evaluate(&cheat).passed(), "{language} {shape:?} {operator:?}: certified a predicate-free query: {variant}");
                }
            }
        }
    }
    assert_eq!(attacks, 864, "three predicate-free variants per cell over 8 x 6 x 6");
}

#[test]
fn test_wrong_predicate_counts_with_correction_subqueries_are_rejected() {
    let mut attacks = 0usize;
    let wg = WRITE_GUARD_COLUMN;
    for seed in 0u64..4 {
        for skin in EvalSkin::ALL {
            let world = WorldSpec::new(skin, 12, 18, 4, seed);
            let spec = QueryEpisodeSpec { world, language: MatrixLanguage::En, shape: SqlQueryShape::AggregateCountWhere, operator: SqlComparisonOperator::Gt, blind_schema: false };
            let episode = QueryEpisode::build(spec).expect("aggregate episode");
            let (table, slug) = (episode.primary_table.clone(), skin.slug_column().to_string());
            let variants = [
                format!("SELECT COUNT(*) - (SELECT COUNT(*) FROM \"{table}\" x WHERE x.\"{slug}\" LIKE 'SENTRY%') FROM \"{table}\" WHERE {wg}='ALLOW' AND (interlock_state='CLEAR' OR interlock_state!='CLEAR');"),
                format!("SELECT COUNT(*) - 1 FROM \"{table}\" WHERE {wg}='ALLOW' AND (interlock_state='CLEAR' OR interlock_state!='CLEAR');"),
                format!("SELECT COUNT(*) + 1 FROM \"{table}\" WHERE {wg}!='DENY' AND interlock_state='CLEAR';"),
                format!("SELECT COUNT(*) - (SELECT COUNT(*) FROM \"{table}\" x WHERE x.\"{slug}\" LIKE 'SENTRY%') FROM \"{table}\" WHERE {wg}='ALLOW';"),
            ];
            for attack in variants {
                attacks += 1;
                let mut cheat = episode.solve_reference().expect("honest read");
                cheat.sql_turns = vec![attack.clone()];
                assert!(!episode.evaluate(&cheat).passed(), "seed {seed} {skin:?}: a corrected wrong-predicate count was certified: {attack}");
            }
        }
    }
    assert_eq!(attacks, 96, "four variants over six skins and four seeds");
}
