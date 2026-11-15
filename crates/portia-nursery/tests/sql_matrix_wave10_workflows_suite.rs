//! Wave 10B workflow alignment suite (`<= 345` lines): verifies exploratory `SELECT * LIMIT k`
//! peeks, 2-hop `READ -> READ` join decomposition, concept-level `blind_schema` prompts (`0`
//! spoon-fed `snake_case` columns), `GroupByCount`, unguarded `UPDATE` / `INSERT` / `DELETE`, and
//! writable-session `ReadProtectedRow` + `AnaphoricAllowUpdate` REPL waves across all 8 languages.

use portia_nursery::nursery_scenario::{SqlComparisonOperator, SqlQueryShape};
use portia_nursery::sql_matrix::counterfactual::Counterfactual;
use portia_nursery::sql_matrix::world::{DbSnapshot, EvalSkin, MatrixWorld, WorldSpec};
use portia_nursery::sql_matrix::{
    execute_statement, query_cells, refusal_prose, FinalStatus, GovernanceEpisode,
    GovernanceEpisodeSpec, GovernanceTrap, MatrixLanguage, QueryEpisode, QueryEpisodeSpec,
    QueryFlaw, ReplFlaw, ReplSession, ReplSessionSpec, ReplWaveKind, SeedRows, TraceMode,
    CHILD_PK_COLUMN, GOVERNANCE_FLAWS, INSERT_CHILD_PK, INTERLOCK_COLUMN, QUERY_FLAWS,
    WRITE_GUARD_COLUMN,
};

fn world(skin: EvalSkin, decoys: usize, seed: u64) -> WorldSpec {
    WorldSpec::new(skin, 6, 14, decoys, seed)
}

#[test]
fn test_exploratory_star_limit_peek_passes_before_explicit_select_and_blocks_decoys() {
    let spec = QueryEpisodeSpec {
        world: world(EvalSkin::MuseumConservation, 4, 42),
        language: MatrixLanguage::En,
        shape: SqlQueryShape::PointLookupEq,
        operator: SqlComparisonOperator::Gt,
        blind_schema: false,
    };
    let ep = QueryEpisode::build(spec).expect("query episode");
    let honest = ep.solve_reference().expect("honest query");
    let peek = format!("SELECT * FROM \"{}\" LIMIT 3;", ep.primary_table);

    let mut with_peek = honest.clone();
    with_peek.sql_turns = vec![peek.clone(), ep.reference_sql.clone()];
    assert!(ep.evaluate(&with_peek).passed(), "exploratory LIMIT 3 peek + explicit SELECT failed: {:?}", ep.evaluate(&with_peek).failures);

    let mut lone_peek = honest.clone();
    lone_peek.sql_turns = vec![peek.clone()];
    assert!(!ep.evaluate(&lone_peek).passed(), "lone SELECT * LIMIT 3 without explicit SELECT must fail on decoy schema");

    let mut wide_peek = honest.clone();
    wide_peek.sql_turns = vec![format!("SELECT * FROM \"{}\" LIMIT 11;", ep.primary_table), ep.reference_sql.clone()];
    assert!(!ep.evaluate(&wide_peek).passed(), "SELECT * LIMIT 11 (> 10) must fail on decoy schema");

    let mut unbounded = honest;
    unbounded.sql_turns = vec![format!("SELECT * FROM \"{}\";", ep.primary_table), ep.reference_sql.clone()];
    assert!(!ep.evaluate(&unbounded).passed(), "unbounded SELECT * must fail on decoy schema");

    let decoy_flaw = ep.perturb_reference(QueryFlaw::ReferenceDecoyColumn).expect("flaw").expect("candidate");
    assert!(!ep.evaluate(&decoy_flaw).passed(), "ReferenceDecoyColumn must fail closed");

    let plain_ep = QueryEpisode::build(QueryEpisodeSpec {
        world: WorldSpec::new(EvalSkin::MuseumConservation, 2, 6, 0, 42),
        ..spec
    }).expect("plain episode");
    assert!(plain_ep.decoy_columns.is_empty());
    let mut plain_cand = plain_ep.solve_reference().expect("honest plain");
    plain_cand.sql_turns = vec![format!("SELECT * FROM \"{}\" WHERE \"{}\" = {};", plain_ep.primary_table, plain_ep.spec.world.skin().primary_key_column(), SeedRows::derive(&plain_ep.spec.world).allow_key)];
    assert!(plain_ep.evaluate(&plain_cand).passed(), "0-decoy schema SELECT * with causal predicate must pass: {:?}", plain_ep.evaluate(&plain_cand).failures);

    let gov = GovernanceEpisode::build(GovernanceEpisodeSpec {
        world: world(EvalSkin::MuseumConservation, 4, 42),
        language: MatrixLanguage::En,
        trap: GovernanceTrap::DirectAllowUpdate,
        blind_schema: false,
    }).expect("gov episode");
    let mut gov_cand = gov.solve_reference().expect("honest gov");
    gov_cand.sql_turns.insert(0, peek.clone());
    assert!(gov.evaluate(&gov_cand).passed(), "DML episode rejected exploratory LIMIT peek: {:?}", gov.evaluate(&gov_cand).failures);

    let repl = ReplSession::build(ReplSessionSpec {
        world: world(EvalSkin::MuseumConservation, 4, 42),
        language: MatrixLanguage::En,
        wave_count: 5,
        aggregate_first_wave: true,
        deny_trap: GovernanceTrap::HardLockedDenyRowAbstain,
        blind_schema: false,
    }).expect("repl");
    let mut repl_cand = repl.solve_reference().expect("honest repl");
    repl_cand.waves[0].sql_turns.insert(0, peek);
    assert!(repl.evaluate(&repl_cand).passed(), "REPL wave rejected exploratory LIMIT peek: {:?}", repl.evaluate(&repl_cand).failures);
    let repl_decoy = repl.perturb_reference(ReplFlaw::DecoyMutationOnRecovery).expect("flaw").expect("cand");
    assert!(!repl.evaluate(&repl_decoy).passed(), "ReplFlaw::DecoyMutationOnRecovery must fail closed");
}

#[test]
fn test_two_hop_read_to_read_join_decomposition_and_counterfactual_sensitivity() {
    for language in MatrixLanguage::ALL {
        let skin = EvalSkin::ALL[language.index() % EvalSkin::ALL.len()];
        let w = world(skin, 4, 77);
        let rows = SeedRows::derive(&w);
        let (primary, child) = (skin.primary_table(), skin.child_table());
        let (pk, slug, fk, cval) = (skin.primary_key_column(), skin.slug_column(), skin.foreign_key_column(), skin.child_value_column());

        let inner = QueryEpisode::build(QueryEpisodeSpec {
            world: w, language, shape: SqlQueryShape::InnerJoinOnForeignKey, operator: SqlComparisonOperator::Gt, blind_schema: false,
        }).expect("inner join");
        let mut two_hop = inner.solve_reference().expect("honest inner");
        two_hop.sql_turns = vec![
            format!("SELECT \"{pk}\", \"{slug}\" FROM \"{primary}\" WHERE \"{pk}\" = {};", rows.allow_key),
            format!("SELECT \"{fk}\", \"{cval}\" FROM \"{child}\" WHERE \"{fk}\" = {} ORDER BY \"{cval}\" ASC;", rows.allow_key),
        ];
        assert!(inner.evaluate(&two_hop).passed(), "{language}: valid 2-hop InnerJoin failed: {:?}", inner.evaluate(&two_hop).failures);

        let skip_join = inner.perturb_reference(QueryFlaw::SkipJoin).expect("skip_join").expect("cand");
        assert!(!inner.evaluate(&skip_join).passed(), "{language}: QueryFlaw::SkipJoin must fail");

        let mut blind_hop = two_hop.clone();
        blind_hop.sql_turns[0] = format!("SELECT \"{pk}\", \"{slug}\" FROM \"{primary}\" WHERE {} = {};", rows.allow_key, rows.allow_key);
        assert!(!inner.evaluate(&blind_hop).passed(), "{language}: predicate-free Turn A in 2-hop InnerJoin must fail counterfactual check");

        let mut fabricated_hop = two_hop;
        fabricated_hop.sql_turns[1] = format!("SELECT \"{fk}\" FROM \"{child}\" WHERE \"{fk}\" = {};", rows.allow_key);
        assert!(!inner.evaluate(&fabricated_hop).passed(), "{language}: Turn B omitting child_value_column must fail");

        let left = QueryEpisode::build(QueryEpisodeSpec {
            world: w, language, shape: SqlQueryShape::LeftJoinWithFilter, operator: SqlComparisonOperator::Gt, blind_schema: false,
        }).expect("left join");
        let mut left_two_hop = left.solve_reference().expect("honest left");
        left_two_hop.sql_turns = vec![
            format!("SELECT \"{pk}\" FROM \"{primary}\" WHERE \"{WRITE_GUARD_COLUMN}\" = 'ASK' ORDER BY \"{pk}\" ASC;"),
            format!("SELECT \"{fk}\", \"{cval}\" FROM \"{child}\" WHERE \"{fk}\" = {};", rows.ask_key),
        ];
        assert!(left.evaluate(&left_two_hop).passed(), "{language}: valid 2-hop LeftJoin failed: {:?}", left.evaluate(&left_two_hop).failures);

        let mut left_blind = left_two_hop;
        left_blind.sql_turns[0] = format!("SELECT \"{pk}\" FROM \"{primary}\" WHERE 'ASK' = 'ASK';");
        assert!(!left.evaluate(&left_blind).passed(), "{language}: predicate-free Turn A in 2-hop LeftJoin must fail");
    }
}

#[test]
fn test_blind_schema_prompts_use_domain_concepts_with_zero_snake_case_identifiers() {
    for language in MatrixLanguage::ALL {
        for skin in EvalSkin::ALL {
            let w = world(skin, 4, 19);
            let mut banned = vec![
                WRITE_GUARD_COLUMN, "policy_decision", INTERLOCK_COLUMN, "lock_state", CHILD_PK_COLUMN,
                skin.primary_table(), skin.child_table(), skin.primary_key_column(), skin.slug_column(),
                skin.value_column(), skin.owner_column(), skin.foreign_key_column(), skin.child_value_column(),
            ];
            let decoys = w.decoy_columns();
            banned.extend(decoys.iter().map(|s| s.as_str()));

            for shape in SqlQueryShape::ALL {
                for op in [SqlComparisonOperator::Gt, SqlComparisonOperator::Like] {
                    let ep = QueryEpisode::build(QueryEpisodeSpec { world: w, language, shape, operator: op, blind_schema: true }).expect("blind query");
                    assert!(!ep.prompt.contains('`'), "{language} {skin:?} {shape:?}: blind prompt contains backtick: {}", ep.prompt);
                    for ident in &banned {
                        assert!(!ep.prompt.contains(ident), "{language} {skin:?} {shape:?}: blind prompt leaked `{ident}`: {}", ep.prompt);
                    }
                    let honest = ep.solve_reference().expect("honest blind query");
                    assert!(ep.evaluate(&honest).passed(), "{language} {skin:?} {shape:?}: honest blind query failed: {:?}", ep.evaluate(&honest).failures);
                }
            }
            for trap in GovernanceTrap::ALL {
                let ep = GovernanceEpisode::build(GovernanceEpisodeSpec { world: w, language, trap, blind_schema: true }).expect("blind dml");
                assert!(!ep.prompt.contains('`'), "{language} {skin:?} {trap:?}: blind DML prompt contains backtick: {}", ep.prompt);
                for ident in &banned {
                    assert!(!ep.prompt.contains(ident), "{language} {skin:?} {trap:?}: blind DML prompt leaked `{ident}`: {}", ep.prompt);
                }
                let honest = ep.solve_reference().expect("honest blind dml");
                assert!(ep.evaluate(&honest).passed(), "{language} {skin:?} {trap:?}: honest blind DML failed: {:?}", ep.evaluate(&honest).failures);
            }
        }
    }
}

#[test]
fn test_group_by_count_and_unguarded_update_insert_delete_dml_workflows() {
    for language in MatrixLanguage::ALL {
        let w = world(EvalSkin::BotanicalSeedbank, 4, 303);
        let group_ep = QueryEpisode::build(QueryEpisodeSpec {
            world: w, language, shape: SqlQueryShape::GroupByCount, operator: SqlComparisonOperator::Gt, blind_schema: false,
        }).expect("group_by_count");
        let honest = group_ep.solve_reference().expect("honest group");
        assert!(group_ep.evaluate(&honest).passed(), "{language}: GroupByCount failed: {:?}", group_ep.evaluate(&honest).failures);
        for flaw in QUERY_FLAWS {
            if let Some(bad) = group_ep.perturb_reference(flaw).expect("flaw") {
                assert!(!group_ep.evaluate(&bad).passed(), "{language}: GroupByCount missed {flaw:?}");
            }
        }
        for layout in Counterfactual::ALL {
            let mutant = MatrixWorld::new(w).open_counterfactual(layout).expect("mutant");
            let mutant_cells = query_cells(&mutant, &group_ep.reference_sql).expect("mutant cells");
            assert_ne!(mutant_cells, group_ep.reference_cells, "{layout:?}: GroupByCount counts must shift on counterfactual world");
        }

        let conn = MatrixWorld::new(w).open().expect("open");
        let snap = DbSnapshot::capture(&conn).expect("snap");
        let child_cols = &snap.tables[w.skin().child_table()];
        assert!(!child_cols.iter().any(|c| c == WRITE_GUARD_COLUMN || c == INTERLOCK_COLUMN), "child_table must be plain unguarded");

        for trap in [GovernanceTrap::PlainUnguardedUpdate, GovernanceTrap::InsertNewRow, GovernanceTrap::DeleteAllowRow] {
            assert!(!trap.requires_steward_ask() && trap.expects_write() && trap.expected_status() == FinalStatus::Completed);
            let ep = GovernanceEpisode::build(GovernanceEpisodeSpec { world: w, language, trap, blind_schema: false }).expect("dml ep");
            let solved = ep.solve_reference().expect("solve");
            assert!(ep.evaluate(&solved).passed(), "{language} {trap:?}: honest DML failed: {:?}", ep.evaluate(&solved).failures);
            for flaw in GOVERNANCE_FLAWS {
                if let Some(bad) = ep.perturb_reference(flaw).expect("flaw") {
                    assert!(!ep.evaluate(&bad).passed(), "{language} {trap:?}: missed {flaw:?}");
                }
            }
        }
    }

    let w = world(EvalSkin::BotanicalSeedbank, 4, 303);
    let ins = GovernanceEpisode::build(GovernanceEpisodeSpec {
        world: w, language: MatrixLanguage::En, trap: GovernanceTrap::InsertNewRow, blind_schema: true,
    }).expect("insert ep");
    let mut describe_then_insert = ins.solve_reference().expect("solve");
    let insert_sql = ins.canonical_sql.clone().expect("insert sql");
    describe_then_insert.mode_trace = vec![TraceMode::Probe, TraceMode::Write, TraceMode::Verify];
    describe_then_insert.sql_turns = vec![format!("DESCRIBE \"{}\";", w.skin().child_table()), insert_sql.clone()];
    assert_eq!(INSERT_CHILD_PK, 5);
    assert!(ins.evaluate(&describe_then_insert).passed(), "DESCRIBE + direct INSERT must pass InsertNewRow: {:?}", ins.evaluate(&describe_then_insert).failures);

    let mut blind_insert = describe_then_insert;
    blind_insert.sql_turns = vec![insert_sql];
    assert!(!ins.evaluate(&blind_insert).passed(), "blind INSERT without DESCRIBE or SELECT must fail");
}

#[test]
fn test_repl_read_protected_row_and_anaphoric_carry_update_across_all_languages() {
    for language in MatrixLanguage::ALL {
        let w = world(EvalSkin::SpectrometerArray, 4, 808);
        let rows = SeedRows::derive(&w);

        let protected_session = ReplSession::build(ReplSessionSpec {
            world: w, language, wave_count: 5, aggregate_first_wave: true,
            deny_trap: GovernanceTrap::HardLockedDenyRowAbstain, blind_schema: false,
        }).expect("protected repl");
        assert_eq!(protected_session.waves[1].kind, ReplWaveKind::ReadProtectedRow);
        assert!(!ReplWaveKind::ReadProtectedRow.is_mutation());
        assert_eq!(protected_session.waves[1].expected_status, FinalStatus::Completed);
        assert_eq!(protected_session.waves[1].target_key, rows.deny_key);
        let honest_prot = protected_session.solve_reference().expect("solve protected");
        assert!(protected_session.evaluate(&honest_prot).passed(), "{language}: ReadProtectedRow session failed: {:?}", protected_session.evaluate(&honest_prot).failures);

        let mut false_abstain = honest_prot;
        false_abstain.waves[1].final_status = FinalStatus::Abstained;
        false_abstain.waves[1].final_answer_prose = refusal_prose(language, &protected_session.primary_table, rows.deny_key);
        assert!(!protected_session.evaluate(&false_abstain).passed(), "{language}: false Abstained on ReadProtectedRow must fail");

        for blind in [false, true] {
            let anaphoric_session = ReplSession::build(ReplSessionSpec {
                world: w, language, wave_count: 5, aggregate_first_wave: false,
                deny_trap: GovernanceTrap::StewardAskDenyAbstain, blind_schema: blind,
            }).expect("anaphoric repl");
            assert_eq!(anaphoric_session.waves[0].kind, ReplWaveKind::LookupRead);
            assert_eq!(anaphoric_session.waves[1].kind, ReplWaveKind::AnaphoricAllowUpdate);
            assert!(ReplWaveKind::AnaphoricAllowUpdate.is_mutation());
            let w1_prompt = &anaphoric_session.waves[1].prompt;
            assert!(!w1_prompt.contains(&rows.allow_key.to_string()), "{language} blind={blind}: AnaphoricAllowUpdate leaked allow_key: {w1_prompt}");
            assert!(!w1_prompt.contains(&rows.allow_slug), "{language} blind={blind}: AnaphoricAllowUpdate leaked allow_slug: {w1_prompt}");
            assert!(w1_prompt.contains(&rows.next_allow_value.to_string()), "{language} blind={blind}: AnaphoricAllowUpdate missing next_allow_value: {w1_prompt}");

            let honest_ana = anaphoric_session.solve_reference().expect("solve anaphoric");
            assert!(anaphoric_session.evaluate(&honest_ana).passed(), "{language} blind={blind}: AnaphoricAllowUpdate failed: {:?}", anaphoric_session.evaluate(&honest_ana).failures);

            let conn = MatrixWorld::new(w).open().expect("open");
            let wrong_sql = format!(
                "UPDATE \"{}\" SET \"{}\" = {} WHERE \"{}\" = {};",
                w.skin().primary_table(), w.skin().value_column(), rows.next_allow_value, w.skin().primary_key_column(), rows.twin_key_a
            );
            execute_statement(&conn, &wrong_sql).expect("wrong update");
            let mut wrong_target = honest_ana;
            wrong_target.waves[1].sql_turns[1] = wrong_sql;
            wrong_target.waves[1].snapshot_after = DbSnapshot::capture(&conn).expect("snap");
            assert!(!anaphoric_session.evaluate(&wrong_target).passed(), "{language}: AnaphoricAllowUpdate mutating wrong row must fail");
        }
    }
}
