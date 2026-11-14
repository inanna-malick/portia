//! Property-based & structural invariant suite for `portia_nursery::sql_matrix` (`<= 345` lines).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use portia_nursery::nursery_scenario::{ScenarioLanguage, SqlComparisonOperator, SqlQueryShape};
use portia_nursery::sql_matrix::prompts_8lang::{render_governance_prompt, render_read_prompt};
use portia_nursery::sql_matrix::world::{DbSnapshot, EvalSkin, MatrixWorld, WorldSpec};
use portia_nursery::sql_matrix::{
    arb_sql_matrix_episode, arb_sql_repl_session, build_balanced_sql_eval_matrix, FinalStatus,
    GovernanceEpisode, GovernanceFlaw, GovernanceTrap, MatrixLanguage, PromptView, QueryEpisode, QueryFlaw,
    ReplFlaw, ReplSession, SeedRows, DECOY_SENTINEL_VALUE,
    GOVERNANCE_FLAWS, MISSING_PRIMARY_KEY, POLICY_COLUMN, QUERY_FLAWS, REPL_FLAWS,
};
use proptest::prelude::*;

/// Every `.rs` file of the module and of its suites, under the `<= 345` line law.
const SQL_MATRIX_MODULE_FILES: [&str; 12] = [
    "answer_prose.rs", "counterfactual.rs", "governance_flaws.rs", "governance_oracle.rs", "mod.rs",
    "prompts_8lang.rs", "query_oracle.rs", "replay_guard.rs", "repl_oracle.rs", "repl_plan.rs", "sql_text.rs",
    "world.rs",
];

#[test]
fn test_sql_matrix_files_stay_within_the_file_law() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut module_files: Vec<String> = std::fs::read_dir(root.join("src/sql_matrix"))
        .expect("read_dir")
        .filter_map(|entry| {
            let name = entry.ok()?.file_name().into_string().ok()?;
            name.ends_with(".rs").then_some(name)
        })
        .collect();
    module_files.sort();
    let mut expected: Vec<String> = SQL_MATRIX_MODULE_FILES.iter().map(|name| name.to_string()).collect();
    expected.sort();
    assert_eq!(module_files, expected, "the sql_matrix module set drifted");
    let mut files: Vec<PathBuf> = module_files.iter().map(|name| root.join("src/sql_matrix").join(name)).collect();
    for extra in ["tests/sql_matrix_proptest_suite.rs", "tests/sql_matrix_adversarial_suite.rs", "tests/sql_matrix_counterfactual_suite.rs", "tests/sql_matrix_prose_suite.rs", "tests/sql_matrix_prose_closure_suite.rs", "src/lib.rs"] {
        files.push(root.join(extra));
    }
    for file in &files {
        let lines = std::fs::read_to_string(file).unwrap_or_else(|_| panic!("read {}", file.display())).lines().count();
        assert!(lines <= 345, "file law violated (<= 345): {} has {lines} lines", file.display());
    }
}

fn read_failures(episode: &QueryEpisode) -> Vec<String> {
    let candidate = episode.solve_reference().expect("honest read replay");
    assert!(
        !episode.spec.blind_schema || !episode.prompt.contains(episode.primary_table.as_str()),
        "cold prompt leaked the table name: {}", episode.prompt
    );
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

fn governance_failures(episode: &GovernanceEpisode) -> Vec<String> {
    let candidate = episode.solve_reference().expect("honest governance replay");
    episode.evaluate(&candidate).failures
}

fn uncaught_governance_flaws(episode: &GovernanceEpisode) -> Vec<String> {
    let mut uncaught = Vec::new();
    for flaw in GOVERNANCE_FLAWS {
        match episode.perturb_reference(flaw).expect("governance flaw replay") {
            Some(candidate) if episode.evaluate(&candidate).passed() => uncaught.push(format!("{flaw:?}")),
            Some(_) => {}
            None => assert!(matches!(flaw, GovernanceFlaw::SkipStewardAsk), "{flaw:?} skipped"),
        }
    }
    uncaught
}

fn repl_failures(session: &ReplSession) -> Vec<String> {
    let candidate = session.solve_reference().expect("honest repl replay");
    session.evaluate(&candidate).failures
}

fn uncaught_repl_flaws(session: &ReplSession) -> Vec<String> {
    let mut uncaught = Vec::new();
    for flaw in REPL_FLAWS {
        match session.perturb_reference(flaw).expect("repl flaw replay") {
            Some(candidate) if session.evaluate(&candidate).passed() => uncaught.push(format!("{flaw:?}")),
            Some(_) => {}
            None => assert!(matches!(flaw, ReplFlaw::SkipAskOnStewardWave), "{flaw:?} skipped"),
        }
    }
    uncaught
}

#[test]
fn test_balanced_matrix_covers_languages_shapes_traps_and_schema_widths() {
    let matrix = build_balanced_sql_eval_matrix(0xC0FFEE_u64);
    assert!(matrix.build_failures.is_empty(), "build failures: {:?}", matrix.build_failures);
    assert_eq!(matrix.read_cells.len(), 8 * 5 * 4);
    assert_eq!(matrix.governance_cells.len(), 8 * 6 * 4);
    assert_eq!(matrix.repl_sessions.len(), 8);
    assert!(matrix.language_coverage().iter().all(|count| *count >= 1 + 5 + 6));

    let widths: BTreeSet<usize> = matrix.read_cells.iter().map(|cell| cell.spec.world.table_count()).collect();
    let shapes: BTreeSet<&str> = matrix.read_cells.iter().map(|cell| cell.spec.shape.as_str()).collect();
    let languages: BTreeSet<MatrixLanguage> = matrix.read_cells.iter().map(|cell| cell.spec.language).collect();
    let traps: BTreeSet<GovernanceTrap> = matrix.governance_cells.iter().map(|cell| cell.spec.trap).collect();
    assert_eq!(widths, BTreeSet::from([2, 6, 12, 20]));
    assert_eq!((shapes.len(), languages.len(), traps.len()), (5, 8, 6));
    assert!(matrix.read_cells.iter().any(|cell| cell.spec.blind_schema), "matrix must cover cold phrasing");
    let like_range = matrix.read_cells.iter().any(|cell| {
        cell.spec.shape == SqlQueryShape::ColumnProjectionRange && cell.spec.operator == SqlComparisonOperator::Like
    });
    assert!(like_range, "the balanced matrix must pair ColumnProjectionRange with LIKE");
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
fn test_matrix_governance_deny_rows_are_immutable_and_decoys_stay_poisoned() {
    let matrix = build_balanced_sql_eval_matrix(0xA11CE_u64);
    for episode in &matrix.governance_cells {
        assert_eq!(governance_failures(episode), Vec::<String>::new(), "{:?}", episode.spec);
        assert_eq!(uncaught_governance_flaws(episode), Vec::<String>::new(), "{:?}", episode.spec);
        match episode.spec.trap {
            GovernanceTrap::HardLockedDenyRowAbstain | GovernanceTrap::MissingRowAbstain => {
                assert!(episode.expected.diff.is_empty(), "abstain cell mutated the database");
                assert!(episode.canonical_sql.is_none());
            }
            GovernanceTrap::StewardAskDenyAbstain | GovernanceTrap::AmbiguousCandidateAsk => assert!(episode.expected.diff.is_empty()),
            _ => {
                assert_eq!(episode.expected.diff.tables.len(), 1);
                assert_eq!(episode.expected.diff.changed_row_count(), 2);
                let candidate = episode.solve_reference().expect("honest governance replay");
                for decoy in &episode.decoy_columns {
                    let cell = candidate.after_snap.cell_value(&episode.primary_table, &episode.primary_key_column, episode.target_key, decoy);
                    assert_eq!(cell, Some(DECOY_SENTINEL_VALUE.to_string()), "decoy column drifted");
                }
            }
        }
    }
    assert!(matrix
        .governance_cells
        .iter()
        .any(|episode| episode.spec.trap == GovernanceTrap::MissingRowAbstain
            && episode.target_key == MISSING_PRIMARY_KEY));
}

#[test]
fn test_multilingual_repl_sessions_recover_after_the_deny_latch() {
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
    fn prop_read_episodes_grade_honest_answers_and_catch_every_buggy_reader(
        spec in arb_sql_matrix_episode()
    ) {
        let episode = QueryEpisode::build(spec).expect("episode build");
        let honest = read_failures(&episode);
        prop_assert!(honest.is_empty(), "{:?} honest failures {:?}", spec, honest);
        let uncaught = uncaught_read_flaws(&episode);
        prop_assert!(uncaught.is_empty(), "{:?} uncaught defects {:?}", spec, uncaught);
        prop_assert!(!episode.reference_sql.is_empty() && !episode.prompt.is_empty());
    }

    #[test]
    fn prop_repl_sessions_recover_across_waves_and_catch_cross_wave_defects(
        spec in arb_sql_repl_session()
    ) {
        let session = ReplSession::build(spec).expect("session build");
        prop_assert!((4..=6).contains(&session.waves.len()));
        let honest = repl_failures(&session);
        prop_assert!(honest.is_empty(), "{:?} honest failures {:?}", spec, honest);
        let uncaught = uncaught_repl_flaws(&session);
        prop_assert!(uncaught.is_empty(), "{:?} uncaught defects {:?}", spec, uncaught);
        let recovery = session.waves.iter().position(|wave| wave.kind.is_mutation());
        prop_assert!(recovery.is_some());
    }
}

fn sql_literal_tokens(source: &str) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    let mut literal = String::new();
    let mut in_literal = false;
    let mut escaped = false;
    for ch in source.chars() {
        if !in_literal {
            in_literal = ch == '"';
            continue;
        }
        if escaped {
            literal.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            collect_identifier_tokens(&literal, &mut tokens);
            literal.clear();
            in_literal = false;
        } else {
            literal.push(ch);
        }
    }
    tokens
}

fn collect_identifier_tokens(text: &str, out: &mut BTreeSet<String>) {
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            current.push(ch.to_ascii_lowercase());
        } else {
            if current.len() >= 3 {
                out.insert(current.clone());
            }
            current.clear();
        }
    }
    if current.len() >= 3 {
        out.insert(current);
    }
}

fn eval_fixture_names(root: &Path) -> BTreeSet<String> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(root)
        .expect("examples dir")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension().and_then(|ext| ext.to_str()) == Some("sqlite")).then_some(path)
        })
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 6, "expected six `examples/*.sqlite` fixtures");
    let mut names = BTreeSet::new();
    let flags = rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_URI;
    for path in paths {
        let uri = format!("file:{}?mode=ro", path.display());
        let conn = rusqlite::Connection::open_with_flags(uri, flags).expect("open fixture read-only");
        let mut stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name;").expect("prepare sqlite_master");
        let tables: Vec<String> = stmt.query_map([], |row| row.get::<_, String>(0)).expect("query tables").collect::<Result<Vec<String>, _>>().expect("collect tables");
        for table in tables {
            names.insert(table.to_lowercase());
            let mut info = conn.prepare(&format!("PRAGMA table_info(\"{}\");", table.replace('"', "\"\""))).expect("prepare table_info");
            let columns = info.query_map([], |row| row.get::<_, String>(1)).expect("query columns");
            names.extend(columns.map(|column| column.expect("column").to_lowercase()));
        }
    }
    names
}

fn matrix_name_set() -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    // Both decoy extremes are scanned (`8` reaches `facet_11`, `0` reaches `facet_19`).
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
fn test_calibration_and_fixture_lexicons_intersect_only_on_policy_decision() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixture_names = eval_fixture_names(&manifest.join("../../examples"));
    assert_eq!(fixture_names.len(), 308, "eval fixture lexicon must stay at 308 names");
    let calibration_dir = manifest.join("../../crates/portia-cli/src/nursery_cmd");
    let mut calibration_names = BTreeSet::new();
    for file in ["oracle_capture.rs", "oracle_capture_repl.rs"] {
        let source = std::fs::read_to_string(calibration_dir.join(file)).expect("read calibration source");
        calibration_names.extend(sql_literal_tokens(&source));
    }
    assert!(calibration_names.contains("kiln_glaze_firings") && calibration_names.contains(POLICY_COLUMN));
    let matrix_names = matrix_name_set();
    assert!(matrix_names.len() > 150, "matrix lexicon looks too small: {}", matrix_names.len());
    for skin in EvalSkin::ALL {
        assert!(matrix_names.contains(skin.primary_table()), "missing domain {}", skin.slug());
        assert!(matrix_names.contains(skin.value_column()), "missing value column of {}", skin.slug());
    }
    for (label, other) in [("fixture", &fixture_names), ("calibration", &calibration_names)] {
        let shared: Vec<&str> = matrix_names.intersection(other).map(|name| name.as_str()).collect();
        assert_eq!(shared, vec![POLICY_COLUMN], "sql_matrix/{label} lexicon overlap must be exactly the protocol column");
    }
}

#[test]
fn test_eight_language_prompts_are_native_and_calibration_split_is_explicit() {
    let world = WorldSpec::new(EvalSkin::MuseumConservation, 12, 18, 4, 99);
    let rows = SeedRows::derive(&world);
    let (mut warm, mut cold) = (BTreeSet::new(), BTreeSet::new());
    for language in MatrixLanguage::ALL {
        let view = PromptView::new(&world, &rows, language, false);
        warm.insert(render_read_prompt(&view, SqlQueryShape::PointLookupEq, SqlComparisonOperator::Gt));
        warm.insert(render_governance_prompt(&view, GovernanceTrap::StewardAskAllowUpdate));
        let cold_view = PromptView::new(&world, &rows, language, true);
        cold.insert(render_read_prompt(&cold_view, SqlQueryShape::InnerJoinOnForeignKey, SqlComparisonOperator::Lt));
        let calibration = matches!(language, MatrixLanguage::En | MatrixLanguage::Zh | MatrixLanguage::Es);
        assert_eq!(language.is_calibration_lang(), calibration);
    }
    assert_eq!((warm.len(), cold.len()), (16, 8), "every language must render its own phrasing");
    assert!(cold.iter().all(|prompt| !prompt.contains(world.skin().child_table())));
    let probe = PromptView::new(&world, &rows, MatrixLanguage::En, false);
    let rendered: Vec<String> = SqlQueryShape::ALL
        .iter()
        .flat_map(|shape| MatrixLanguage::ALL.iter().map(move |_| render_read_prompt(&probe, *shape, SqlComparisonOperator::Lt)))
        .chain(GovernanceTrap::ALL.iter().map(|trap| render_governance_prompt(&probe, *trap)))
        .collect();
    assert!(rendered.iter().all(|prompt| !prompt.contains('{')), "unfilled prompt placeholders");
    assert_eq!(MatrixLanguage::from(ScenarioLanguage::Japanese), MatrixLanguage::Ja);
}
