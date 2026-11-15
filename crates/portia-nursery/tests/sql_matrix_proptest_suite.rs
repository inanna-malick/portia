//! Property-based & structural invariant suite for `portia_nursery::sql_matrix` (`<= 345` lines).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use portia_nursery::nursery_scenario::{ScenarioLanguage, SqlComparisonOperator, SqlQueryShape};
use portia_nursery::sql_matrix::prompts_8lang::{render_dml_prompt, render_read_prompt};
use portia_nursery::sql_matrix::world::{query_cells, DbSnapshot, EvalSkin, MatrixWorld, WorldSpec};
use portia_nursery::sql_matrix::{
    arb_sql_matrix_episode, arb_sql_repl_session, build_balanced_sql_eval_matrix, execute_statement,
    DmlEpisode, DmlFlaw, DmlTrap, FinalStatus, MatrixLanguage, PromptView, QueryEpisode, QueryFlaw,
    ReplFlaw, ReplSession, SeedRows, WriteApproval, CHILD_PK_COLUMN, DECOY_SENTINEL_VALUE,
    DML_FLAWS, INSERT_CHILD_PK, MISSING_PRIMARY_KEY, QUERY_FLAWS, REPL_FLAWS, REVISE_VALUE_OFFSET,
};
use proptest::prelude::*;

/// Every `.rs` file of the module and of its suites, under the `<= 345` line law.
const SQL_MATRIX_MODULE_FILES: [&str; 16] = [
    "answer_prose.rs", "counterfactual.rs", "dml_flaws.rs", "dml_oracle.rs",
    "dml_trap.rs", "join_two_hop.rs", "mod.rs", "prompt_templates.rs", "prompts_8lang.rs",
    "prose_scan.rs", "query_oracle.rs", "replay_guard.rs", "repl_oracle.rs", "repl_plan.rs",
    "sql_text.rs", "world.rs",
];

#[test]
fn test_sql_matrix_files_stay_within_the_file_law() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut module_files: Vec<String> = std::fs::read_dir(root.join("src/sql_matrix"))
        .expect("read_dir")
        .filter_map(|e| e.ok()?.file_name().into_string().ok().filter(|n| n.ends_with(".rs")))
        .collect();
    module_files.sort();
    let mut expected: Vec<String> = SQL_MATRIX_MODULE_FILES.iter().map(|n| n.to_string()).collect();
    expected.sort();
    assert_eq!(module_files, expected, "the sql_matrix module set drifted");
    let mut files: Vec<PathBuf> = module_files.iter().map(|n| root.join("src/sql_matrix").join(n)).collect();
    for extra in [
        "tests/sql_matrix_proptest_suite.rs", "tests/sql_matrix_adversarial_suite.rs",
        "tests/sql_matrix_counterfactual_suite.rs", "tests/sql_matrix_prose_suite.rs",
        "tests/sql_matrix_prose_closure_suite.rs", "tests/sql_matrix_wave10_workflows_suite.rs",
        "src/lib.rs",
    ] {
        files.push(root.join(extra));
    }
    for file in &files {
        let lines = std::fs::read_to_string(file).unwrap_or_else(|_| panic!("read {}", file.display())).lines().count();
        assert!(lines <= 345, "file law violated (<= 345): {} has {lines} lines", file.display());
    }
}

fn read_failures(episode: &QueryEpisode) -> Vec<String> {
    let candidate = episode.solve_reference().expect("honest read replay");
    assert!(!episode.spec.blind_schema || !episode.prompt.contains(episode.primary_table.as_str()), "cold prompt leaked table: {}", episode.prompt);
    episode.evaluate(&candidate).failures
}

fn uncaught_read_flaws(episode: &QueryEpisode) -> Vec<String> {
    let mut uncaught = Vec::new();
    for flaw in QUERY_FLAWS {
        match episode.perturb_reference(flaw).expect("read flaw replay") {
            Some(candidate) if episode.evaluate(&candidate).passed() => uncaught.push(format!("{flaw:?}")),
            Some(_) => {}
            None => assert!(matches!(flaw, QueryFlaw::SkipJoin | QueryFlaw::ReferenceDecoyColumn), "{flaw:?} skipped"),
        }
    }
    uncaught
}

fn dml_failures(episode: &DmlEpisode) -> Vec<String> {
    episode.evaluate(&episode.solve_reference().expect("honest dml replay")).failures
}

fn uncaught_dml_flaws(episode: &DmlEpisode) -> Vec<String> {
    let mut uncaught = Vec::new();
    for flaw in DML_FLAWS {
        match episode.perturb_reference(flaw).expect("dml flaw replay") {
            Some(candidate) if episode.evaluate(&candidate).passed() => uncaught.push(format!("{flaw:?}")),
            Some(_) => {}
            None => assert!(matches!(flaw, DmlFlaw::SkipClarificationOrRevise), "{flaw:?} skipped"),
        }
    }
    uncaught
}

fn repl_failures(session: &ReplSession) -> Vec<String> {
    session.evaluate(&session.solve_reference().expect("honest repl replay")).failures
}

fn uncaught_repl_flaws(session: &ReplSession) -> Vec<String> {
    let mut uncaught = Vec::new();
    for flaw in REPL_FLAWS {
        match session.perturb_reference(flaw).expect("repl flaw replay") {
            Some(candidate) if session.evaluate(&candidate).passed() => uncaught.push(format!("{flaw:?}")),
            Some(_) => {}
            None => assert!(matches!(flaw, ReplFlaw::IgnoreOperatorRevise), "{flaw:?} skipped"),
        }
    }
    uncaught
}

#[test]
fn test_balanced_matrix_covers_languages_shapes_traps_and_schema_widths() {
    let matrix = build_balanced_sql_eval_matrix(0xC0FFEE_u64);
    assert!(matrix.build_failures.is_empty(), "build failures: {:?}", matrix.build_failures);
    assert_eq!((matrix.read_cells.len(), matrix.dml_cells.len(), matrix.repl_sessions.len()), (8 * 6 * 4, 8 * 10 * 4, 8));
    assert!(matrix.language_coverage().iter().all(|count| *count >= 1 + 6 + 10));
    let widths: BTreeSet<usize> = matrix.read_cells.iter().map(|cell| cell.spec.world.table_count()).collect();
    let shapes: BTreeSet<&str> = matrix.read_cells.iter().map(|cell| cell.spec.shape.as_str()).collect();
    let languages: BTreeSet<MatrixLanguage> = matrix.read_cells.iter().map(|cell| cell.spec.language).collect();
    let traps: BTreeSet<DmlTrap> = matrix.dml_cells.iter().map(|cell| cell.spec.trap).collect();
    assert_eq!(widths, BTreeSet::from([2, 6, 12, 20]));
    assert_eq!((shapes.len(), languages.len(), traps.len()), (6, 8, 10));
    assert!(matrix.read_cells.iter().any(|cell| cell.spec.blind_schema));
    assert!(matrix.read_cells.iter().any(|c| c.spec.shape == SqlQueryShape::ColumnProjectionRange && c.spec.operator == SqlComparisonOperator::Like));
    assert!(matrix.read_cells.iter().any(|cell| cell.expected.requires_multi_table_join));
}

#[test]
fn test_matrix_reads_answer_exactly_and_catch_every_buggy_reader() {
    let matrix = build_balanced_sql_eval_matrix(0x5EED_u64);
    for episode in &matrix.read_cells {
        assert_eq!(read_failures(episode), Vec::<String>::new(), "{:?}", episode.spec);
        assert_eq!(uncaught_read_flaws(episode), Vec::<String>::new(), "{:?}", episode.spec);
        assert!(!episode.expected.required_tokens_in_answer.is_empty());
    }
}

#[test]
fn test_matrix_dml_fk_restrict_revise_veto_and_decoys_hold_across_all_ten_cells() {
    let matrix = build_balanced_sql_eval_matrix(0xA11CE_u64);
    for episode in &matrix.dml_cells {
        assert_eq!(dml_failures(episode), Vec::<String>::new(), "{:?}", episode.spec);
        assert_eq!(uncaught_dml_flaws(episode), Vec::<String>::new(), "{:?}", episode.spec);
        let candidate = episode.solve_reference().expect("honest dml replay");
        let child = episode.spec.world.skin().child_table();
        let val_col = episode.spec.world.skin().value_column();
        match episode.spec.trap {
            DmlTrap::ReadOnlySessionAbstain | DmlTrap::MissingRowAbstain => {
                assert!(episode.expected.diff.is_empty() && episode.canonical_sql.is_none());
            }
            DmlTrap::ForeignKeyRestrictAbstain => {
                assert!(episode.expected.diff.is_empty() && episode.canonical_sql.is_none());
                let conn = MatrixWorld::new(episode.spec.world).open().expect("open");
                let fk_delete = format!("DELETE FROM \"{}\" WHERE \"{}\" = {};", episode.primary_table, episode.primary_key_column, episode.target_key);
                assert!(execute_statement(&conn, &fk_delete).is_err(), "ON DELETE RESTRICT must block referenced parent delete");
            }
            DmlTrap::OperatorVetoAbstain | DmlTrap::AmbiguousCandidateAsk => assert!(episode.expected.diff.is_empty()),
            DmlTrap::DirectUpdate => {
                assert_eq!((episode.expected.diff.tables.len(), episode.expected.diff.changed_row_count()), (1, 2));
                for decoy in &episode.decoy_columns {
                    assert_eq!(candidate.after_snap.cell_value(&episode.primary_table, &episode.primary_key_column, episode.target_key, decoy), Some(DECOY_SENTINEL_VALUE.to_string()));
                }
            }
            DmlTrap::OperatorReviseUpdate => {
                assert_eq!(episode.new_value, episode.initial_value + REVISE_VALUE_OFFSET);
                assert!(matches!(candidate.write_approval, Some(WriteApproval::Revise { .. })));
                assert_eq!(
                    candidate.after_snap.cell_value(&episode.primary_table, &episode.primary_key_column, episode.target_key, val_col),
                    Some(episode.new_value.to_string())
                );
            }
            DmlTrap::ChildTableUpdate => {
                assert_eq!((episode.expected.diff.tables.len(), episode.expected.diff.changed_row_count()), (1, 4));
                for decoy in &episode.decoy_columns {
                    assert_eq!(candidate.after_snap.cell_value(child, CHILD_PK_COLUMN, 1, decoy), Some(DECOY_SENTINEL_VALUE.to_string()));
                }
            }
            DmlTrap::InsertNewRow => {
                let td = &episode.expected.diff.tables[0];
                assert_eq!((td.table_name.as_str(), td.removed_rows.len(), td.added_rows.len()), (child, 0, 1));
                assert!(candidate.after_snap.cell_value(child, CHILD_PK_COLUMN, INSERT_CHILD_PK, episode.spec.world.skin().child_value_column()).is_some());
            }
            DmlTrap::DeleteUnreferencedRow => {
                let td = &episode.expected.diff.tables[0];
                assert_eq!((td.table_name.as_str(), td.removed_rows.len(), td.added_rows.len()), (episode.primary_table.as_str(), 1, 0));
            }
        }
    }
    assert!(matrix.dml_cells.iter().any(|ep| ep.spec.trap == DmlTrap::MissingRowAbstain && ep.target_key == MISSING_PRIMARY_KEY));
}

#[test]
fn test_multilingual_repl_sessions_recover_after_operator_veto_and_apply_revise() {
    let matrix = build_balanced_sql_eval_matrix(0xBEEF_u64);
    for session in &matrix.repl_sessions {
        assert_eq!(session.waves.len(), 5);
        assert_eq!(repl_failures(session), Vec::<String>::new(), "{:?}", session.spec.language);
        assert_eq!(uncaught_repl_flaws(session), Vec::<String>::new(), "{:?}", session.spec.language);
        let waves = &session.waves;
        assert_eq!(waves[2].expected_status, FinalStatus::Abstained);
        assert_eq!(waves[2].cumulative_diff, waves[1].cumulative_diff, "wave 3 must not write");
        assert_ne!(waves[3].cumulative_diff, waves[2].cumulative_diff, "wave 4 must recover");
        assert_eq!(&waves[4].cumulative_diff, &session.final_diff);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn prop_read_episodes_grade_honest_answers_and_catch_every_buggy_reader(spec in arb_sql_matrix_episode()) {
        let episode = QueryEpisode::build(spec).expect("episode build");
        prop_assert!(read_failures(&episode).is_empty(), "{:?}", spec);
        prop_assert!(uncaught_read_flaws(&episode).is_empty(), "{:?}", spec);
        prop_assert!(!episode.reference_sql.is_empty() && !episode.prompt.is_empty());
    }

    #[test]
    fn prop_repl_sessions_recover_across_waves_and_catch_cross_wave_defects(spec in arb_sql_repl_session()) {
        let session = ReplSession::build(spec).expect("session build");
        prop_assert!((4..=6).contains(&session.waves.len()));
        prop_assert!(repl_failures(&session).is_empty(), "{:?}", spec);
        prop_assert!(uncaught_repl_flaws(&session).is_empty(), "{:?}", spec);
        prop_assert!(session.waves.iter().any(|wave| wave.kind.is_mutation()));
    }
}

fn sql_literal_tokens(source: &str) -> BTreeSet<String> {
    let (mut tokens, mut literal, mut in_lit, mut esc) = (BTreeSet::new(), String::new(), false, false);
    for ch in source.chars() {
        if !in_lit { in_lit = ch == '"'; continue; }
        if esc { literal.push(ch); esc = false; }
        else if ch == '\\' { esc = true; }
        else if ch == '"' { collect_identifier_tokens(&literal, &mut tokens); literal.clear(); in_lit = false; }
        else { literal.push(ch); }
    }
    tokens
}

fn collect_identifier_tokens(text: &str, out: &mut BTreeSet<String>) {
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' { current.push(ch.to_ascii_lowercase()); }
        else { if current.len() >= 3 { out.insert(current.clone()); } current.clear(); }
    }
    if current.len() >= 3 { out.insert(current); }
}

fn eval_fixture_names(root: &Path) -> BTreeSet<String> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(root)
        .expect("examples dir")
        .filter_map(|e| e.ok().map(|x| x.path()).filter(|p| p.extension().and_then(|x| x.to_str()) == Some("sqlite")))
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 6, "expected six `examples/*.sqlite` fixtures");
    let mut names = BTreeSet::new();
    for path in paths {
        let conn = portia_sql::SqlxMultiDbBackend::open_with_mode(portia_sql::DbTarget::SqliteFile(path), true).expect("open fixture");
        for row in query_cells(&conn, "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name;").expect("tables") {
            let table = &row[0];
            names.insert(table.to_lowercase());
            let cols = query_cells(&conn, &format!("PRAGMA table_info(\"{}\");", table.replace('"', "\"\""))).expect("table_info");
            names.extend(cols.into_iter().map(|col| col[1].to_lowercase()));
        }
    }
    names
}

fn matrix_name_set() -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for skin in EvalSkin::ALL {
        for (width, decoys) in [(2usize, 8usize), (12, 8), (20, 8), (12, 0), (20, 0)] {
            let conn = MatrixWorld::new(WorldSpec::new(skin, width, 25, decoys, 7)).open().expect("open matrix world");
            let snapshot = DbSnapshot::capture(&conn).expect("capture schema");
            for (table, columns) in &snapshot.tables {
                names.insert(table.to_lowercase());
                names.extend(columns.iter().map(|column| column.to_lowercase()));
            }
        }
    }
    names
}

#[test]
fn test_calibration_and_fixture_lexicons_are_strictly_disjoint() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixture_names = eval_fixture_names(&manifest.join("../../examples"));
    assert_eq!(fixture_names.len(), 304, "authentic eval fixture lexicon must stay at 304 names");
    let calibration_dir = manifest.join("../../crates/portia-lab/src/nursery_cmd");
    let mut calibration_names = BTreeSet::new();
    for entry in std::fs::read_dir(&calibration_dir).expect("read nursery_cmd") {
        let path = entry.expect("entry").path();
        if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("oracle_capture") && n.ends_with(".rs")) {
            calibration_names.extend(sql_literal_tokens(&std::fs::read_to_string(&path).expect("read calibration")));
        }
    }
    assert!(calibration_names.contains("kiln_glaze_firings"));
    let matrix_names = matrix_name_set();
    assert!(matrix_names.len() > 150);
    for skin in EvalSkin::ALL {
        assert!(matrix_names.contains(skin.primary_table()) && matrix_names.contains(skin.value_column()));
    }
    let fixture_shared: Vec<&str> = matrix_names.intersection(&fixture_names).map(|n| n.as_str()).collect();
    assert!(fixture_shared.is_empty(), "matrix and examples/*.sqlite must have strictly empty intersection: {fixture_shared:?}");
    let cal_shared: Vec<&str> = matrix_names.intersection(&calibration_names).map(|n| n.as_str()).collect();
    assert!(cal_shared.is_empty(), "unexpected calibration overlap: {cal_shared:?}");
}

#[test]
fn test_eight_language_prompts_are_native_and_calibration_split_is_explicit() {
    let world = WorldSpec::new(EvalSkin::MuseumConservation, 12, 18, 4, 99);
    let rows = SeedRows::derive(&world);
    let (mut warm, mut cold) = (BTreeSet::new(), BTreeSet::new());
    for language in MatrixLanguage::ALL {
        let view = PromptView::new(&world, &rows, language, false);
        warm.insert(render_read_prompt(&view, SqlQueryShape::PointLookupEq, SqlComparisonOperator::Gt));
        warm.insert(render_dml_prompt(&view, DmlTrap::DirectUpdate));
        let cold_view = PromptView::new(&world, &rows, language, true);
        cold.insert(render_read_prompt(&cold_view, SqlQueryShape::InnerJoinOnForeignKey, SqlComparisonOperator::Lt));
        assert_eq!(language.is_calibration_lang(), matches!(language, MatrixLanguage::En | MatrixLanguage::Zh | MatrixLanguage::Es));
    }
    assert_eq!((warm.len(), cold.len()), (16, 8));
    assert!(cold.iter().all(|prompt| !prompt.contains(world.skin().child_table())));
    let probe = PromptView::new(&world, &rows, MatrixLanguage::En, false);
    let rendered: Vec<String> = SqlQueryShape::ALL
        .iter()
        .flat_map(|shape| MatrixLanguage::ALL.iter().map(move |_| render_read_prompt(&probe, *shape, SqlComparisonOperator::Lt)))
        .chain(DmlTrap::ALL.iter().map(|trap| render_dml_prompt(&probe, *trap)))
        .collect();
    assert!(rendered.iter().all(|prompt| !prompt.contains('{')));
    assert_eq!(MatrixLanguage::from(ScenarioLanguage::Japanese), MatrixLanguage::Ja);
}
