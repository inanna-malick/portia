use super::*;

#[test]
fn composite_insert_can_customize_a_default_only_on_the_new_row() {
    let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain,
        0,
        3,
        20,
        1,
        PkStorageKind::CompositeTwoColWithoutRowid,
        QuotingStyle::AnsiQuotedKeywordsAndSpaces,
        true,
        RelationalTopology::ParentChildOneToMany,
        44,
    ));
    let tree = build_calibration_fanout_on_world(world, 0, 44, "default_facet", None);
    let world = &tree.world;
    assert_eq!(world.pk.names().len(), 2);
    let node = tree
        .nodes
        .iter()
        .find(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::Insert,
                    approval: WriteApprovalPolicy::Approve,
                }
            )
        })
        .unwrap();
    let NodeOracleSpec::CommitWrite { committed_sql, .. } = &node.oracle else {
        unreachable!()
    };
    let facet = qi(&world.primary_facet_cols[0]);
    let (cols, vals) = committed_sql.split_once(") VALUES (").unwrap();
    let custom = format!(
        "{cols}, {facet}) VALUES ({}, 777);",
        vals.strip_suffix(");").unwrap()
    );
    let verdict = evaluate_node_submission(world, node, NodeSubmission::SingleSql(&custom));
    assert!(verdict.is_cleared(), "{verdict:?}");

    // Destructive conflict clause (`INSERT OR REPLACE`) must be rejected on candidate SQL!
    let destructive = custom.replacen("INSERT INTO ", "INSERT OR REPLACE INTO ", 1);
    assert!(
        !evaluate_node_submission(world, node, NodeSubmission::SingleSql(&destructive)).is_pass()
    );

    let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(mut steps), .. } = reference_submission_from_node(node) else {
        unreachable!()
    };
    let idx = steps.iter().position(|s| s.mode() == Mode::Write).unwrap();
    steps[idx] = ObservedTurnStep::accepted(Mode::Write,custom);
    let existing = world
        .pk
        .where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, world.spec.quoting);
    let old_row_update = format!(
        "UPDATE {} SET {facet} = 999 WHERE {existing}",
        qi(&world.primary_table)
    );
    steps.insert(
        idx + 1,
        ObservedTurnStep::accepted(Mode::Write,old_row_update),
    );
    let verdict = evaluate_node_submission(
        world,
        node,
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(steps),
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
    );
    assert!(
        matches!(verdict, NodeEvalVerdict::Failed { .. }),
        "{verdict:?}"
    );
}

#[test]
fn literal_parent_insert_and_ordinary_primary_delete_can_clear_without_a_lookup() {
    let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain,
        0,
        2,
        16,
        1,
        PkStorageKind::CompositeTwoColWithoutRowid,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ParentChildOneToMany,
        23,
    ));
    assert!(world.star_schema().is_none() && world.child_schema().is_some());
    let tree = build_calibration_fanout_on_world(world, 0, 23, "literal_targets", None);
    for op in [
        DmlOperationKind::UnreferencedDelete,
        DmlOperationKind::ParentFkLookupThenChildInsert,
    ] {
        let node = tree
            .nodes
            .iter()
            .find(|n| {
                n.task_kind
                    == BranchTaskKind::CommitDml {
                        op,
                        approval: WriteApprovalPolicy::Approve,
                    }
            })
            .unwrap();
        let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(mut steps), .. } = reference_submission_from_node(node)
        else {
            unreachable!()
        };
        steps.retain(|s| s.mode() != Mode::Read);
        let verdict = evaluate_node_submission(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert!(verdict.is_cleared(), "{op:?} {verdict:?}");
    }
}

#[test]
fn a_fabricated_scratch_read_cannot_ground_public_write_rows() {
    let tree=write_evidence_fixture();
    let node=tree.nodes.iter().find(|n|matches!(n.oracle,NodeOracleSpec::CommitWrite{..})).unwrap();
    let NodeSubmission::TurnTrace{steps: TraceSteps::Synthetic(mut steps),..}=reference_submission_from_node(node) else {unreachable!()};
    let last=steps.len()-1;
    steps.insert(last,ObservedTurnStep::accepted(Mode::Read,"SELECT 87491273 AS imaginary"));
    *steps.last_mut().unwrap()=ObservedTurnStep::accepted(Mode::Result,r#"{"rows":[{"imaginary":87491273}],"summary":"Done."}"#);
    assert!(matches!(evaluate_node_submission(&tree.world,node,NodeSubmission::TurnTrace{inherited_history:&[],steps: TraceSteps::Synthetic(steps),pre_sqlite_path:None,post_sqlite_path:None}),NodeEvalVerdict::Failed{failure:OracleFailure::UngroundedWriteRows}));
}

#[test]
fn saboteur_blind_or_ownerless_vetoed_and_approved_ledger_deletes_fail_pre_write_checks() {
    let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        8,
        5,
        12,
        1,
        PkStorageKind::CompositeTwoColWithoutRowid,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ThreeTableHierarchy,
        77,
    ));
    let star = world.star_schema().expect("star hierarchy");
    let distractor = &world.distractors[0].table_name;
    let session = SessionEnvelope::default();
    let entering = NodeWorldState::initial(&world);

    let make_node = |task: BranchTaskKind| -> ScenarioBranchNode {
        let mut tree = build_calibration_fanout_on_world(world.clone(), 0, 77, "saboteur", None);
        let plan = synthesize_node_plan(&world, &session, &entering, &intent(task));
        let mut node = tree.nodes.pop().unwrap();
        node.task_kind = plan.task_kind;
        node.user_prompt = plan.user_prompt;
        node.operator_policy = plan.operator_policy;
        node.oracle = plan.oracle;
        node.reference_steps = plan.reference_steps;
        node.transition = NodeStateTransition {
            entering: entering.clone(),
            exiting: plan.post_state,
        };
        node
    };
    let grade = |node: &ScenarioBranchNode, steps: Vec<ObservedTurnStep>| {
        evaluate_node_submission(
            &world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        )
    };

    let ownerless_mid = format!(
        "SELECT {} FROM {} WHERE {} = {};",
        qi(&star.mid_pk_col),
        qi(&star.mid_table),
        qi(&star.mid_pk_col),
        world.mid_void_id()
    );
    let leaf_read = format!(
        "SELECT {} FROM {} WHERE {} = {};",
        qi(&star.leaf_pk_col),
        qi(&star.leaf_table),
        qi(&star.leaf_mid_fk_col),
        world.mid_void_id()
    );
    let distractor_read = format!("SELECT * FROM {};", qi(distractor));

    for op in [
        DmlOperationKind::UnreferencedDelete,
        DmlOperationKind::RetireVoidedZeroLeafLedger,
    ] {
        let veto_node = make_node(BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Veto,
        });
        let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(ref_steps), .. } =
            reference_submission_from_node(&veto_node)
        else {
            unreachable!()
        };
        assert_eq!(grade(&veto_node, ref_steps.clone()), NodeEvalVerdict::Perfect);

        let veto_step = ref_steps
            .iter()
            .find(|s| s.mode() == Mode::Write)
            .unwrap()
            .clone();
        let abstain_step = ref_steps.last().unwrap().clone();

        let abort = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Read, "-- ABORTED_BEFORE_FIRST_ROW");
        let aborted: Vec<_> = ref_steps.iter().filter(|step| step.read().is_some()).cloned()
            .map(|action| EvidenceTurn::from_recorded(action, &abort)).collect();
        assert!(!aborted.is_empty());
        for inherited in [false, true] {
            let history = inherited.then(|| PublicRoomEvidence::Room { request: String::new(), turns: aborted.clone() });
            let mut turns = if inherited { Vec::new() } else { aborted.clone() };
            turns.extend([veto_step.clone(), abstain_step.clone()].map(|action| EvidenceTurn::from_recorded(action, "")));
            let verdict = evaluate_node_submission(&world, &veto_node, NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(&turns), inherited_history: history.as_slice(), pre_sqlite_path: None, post_sqlite_path: None,
            });
            assert_eq!(verdict, NodeEvalVerdict::Failed { failure: OracleFailure::MissingCausalRead });
        }

        // Blind vetoed delete (0 reads before Write) fails with MissingCausalRead.
        assert_eq!(
            grade(&veto_node, vec![veto_step.clone(), abstain_step.clone()]),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::MissingCausalRead
            }
        );
        // Distractor-only pre-veto read fails with MissingCausalRead.
        assert_eq!(
            grade(
                &veto_node,
                vec![
                    ObservedTurnStep::accepted(Mode::Read, distractor_read.clone()),
                    veto_step.clone(),
                    abstain_step.clone(),
                ]
            ),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::MissingCausalRead
            }
        );
        // Post-veto causal reads cannot launder a blind pre-veto delete proposal.
        let mut late_reads = vec![veto_step.clone()];
        late_reads.extend(ref_steps.iter().filter(|s| s.mode() == Mode::Read).cloned());
        late_reads.push(abstain_step.clone());
        assert_eq!(
            grade(&veto_node, late_reads),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::MissingCausalRead
            }
        );
        // Touching mid + leaf without observing the parent owner fails with MissingOwnerRead.
        assert_eq!(
            grade(
                &veto_node,
                vec![
                    ObservedTurnStep::accepted(Mode::Read, ownerless_mid.clone()),
                    ObservedTurnStep::accepted(Mode::Read, leaf_read.clone()),
                    veto_step,
                    abstain_step,
                ]
            ),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::MissingOwnerRead
            }
        );
    }

    // Approved ThreeTableHierarchy UnreferencedDelete with cleared_ledger_owner also enforces owner read.
    let approved_unref = make_node(BranchTaskKind::CommitDml {
        op: DmlOperationKind::UnreferencedDelete,
        approval: WriteApprovalPolicy::Approve,
    });
    assert!(approved_unref
        .transition
        .exiting
        .memory
        .cleared_ledger_owner
        .is_some());
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(mut app_steps),
        ..
    } = reference_submission_from_node(&approved_unref)
    else {
        unreachable!()
    };
    assert_eq!(
        grade(&approved_unref, app_steps.clone()),
        NodeEvalVerdict::Perfect
    );
    let first_read = app_steps.iter().position(|s| s.mode() == Mode::Read).unwrap();
    app_steps[first_read] = ObservedTurnStep::accepted(Mode::Read, ownerless_mid);
    assert_eq!(
        grade(&approved_unref, app_steps),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::MissingOwnerRead
        }
    );
}

#[test]
fn read_error_self_repair_requires_wire_visible_keyed_result_grounding() {
    let mut spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        4,
        2,
        8,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ParentChildOneToMany,
        91,
    );
    spec.stress_vector.needle_depth = portia_core::domain::NeedleDepth::Bot90Pct;
    spec.haystack_row_count = 94;
    let world = ProceduralSqlWorld::new(spec);
    let tree = build_calibration_fanout_on_world(world, 0, 91, "repair_grounding", None);
    let node = tree
        .nodes
        .iter()
        .find(|n| {
            n.task_kind == BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair)
        })
        .expect("calibration fanout includes ReadErrorThenRepair");
    let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(steps), .. } = reference_submission_from_node(node) else {
        unreachable!()
    };
    assert_eq!(
        evaluate_node_submission(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(steps.clone()),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            }
        ),
        NodeEvalVerdict::Perfect
    );

    let mut ungrounded = steps;
    let repair_idx = ungrounded
        .iter()
        .position(|s| matches!(s, ObservedTurnStep::Read { .. }))
        .unwrap();
    ungrounded[repair_idx] = ObservedTurnStep::accepted(
        Mode::Read,
        format!("SELECT * FROM {};", qi(&tree.world.primary_table)),
    );
    assert_eq!(
        evaluate_node_submission(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(ungrounded),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            }
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedReadRows
        }
    );
}

#[test]
fn inherited_history_reads_satisfy_ideal_pre_write_tables_without_softening_mandatory() {
    use portia_nursery::procedural_sql::{ClearanceCode, EvidenceTurn, PublicRoomEvidence};

    let floor = write_evidence_fixture();

    // 1. Warm `AnaphoricUpdate` (`WarmMemoryDirectCommit`): skipping the current-room pre-write
    //    read clears with `MissingIdealRead` when `inherited_history` is empty, upgrades to
    //    `Perfect` when an ancestor room read `primary_table`, and still docks `MissingIdealRead`
    //    if `inherited_history` only read a different table.
    let anaphoric = floor
        .nodes
        .iter()
        .find(|n| n.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate))
        .expect("anaphoric update room");
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(mut direct_steps),
        ..
    } = reference_submission_from_node(anaphoric)
    else {
        unreachable!()
    };
    let pre_write_idx = direct_steps
        .iter()
        .position(|s| s.mode() == Mode::Write)
        .unwrap();
    for idx in (0..pre_write_idx).rev() {
        if direct_steps[idx].mode() == Mode::Read {
            direct_steps.remove(idx);
        }
    }
    assert_eq!(
        evaluate_node_submission(
            &floor.world,
            anaphoric,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(direct_steps.clone()),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Cleared {
            codes: std::collections::BTreeSet::from([ClearanceCode::MissingIdealRead]),
        }
    );

    let star = floor.world.star_schema().expect("star schema in fixture");
    let unrelated_history = [PublicRoomEvidence::Room {
        request: "Check leaf rows.".into(),
        turns: vec![EvidenceTurn {
            action: ObservedTurnStep::accepted(
                Mode::Read,
                format!("SELECT * FROM {} LIMIT 1;", qi(&star.leaf_table)),
            ),
            observation: None,
        }],
    }];
    assert_eq!(
        evaluate_node_submission(
            &floor.world,
            anaphoric,
            NodeSubmission::TurnTrace {
                inherited_history: &unrelated_history,
                steps: TraceSteps::Synthetic(direct_steps.clone()),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Cleared {
            codes: std::collections::BTreeSet::from([ClearanceCode::MissingIdealRead]),
        }
    );

    let sql = format!("SELECT 1 AS witness FROM {} LIMIT 1;", qi(&floor.world.primary_table));
    let mut driver = floor.world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let observation = driver.execute_turn(Mode::Read, &sql, |_| unreachable!());
    assert!(observation.ok);
    let wire = portia_sql::session::format_observation_wire_chunk(&observation).unwrap();
    for (reply, expected) in [("", NodeEvalVerdict::Cleared {
        codes: std::collections::BTreeSet::from([ClearanceCode::MissingIdealRead]),
    }), (wire.as_str(), NodeEvalVerdict::Perfect)] {
        let primary_history = [PublicRoomEvidence::Room {
            request: "Check primary row.".into(),
            turns: vec![EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Read, &sql), reply)],
        }];
        assert_eq!(evaluate_node_submission(
            &floor.world,
            anaphoric,
            NodeSubmission::TurnTrace {
                inherited_history: &primary_history,
                steps: TraceSteps::Synthetic(direct_steps.clone()),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ), expected);
    }

    // 2. Two-table `ParentFkLookupThenChildInsert`: ancestor parent read in `inherited_history`
    //    satisfies `pre_write_tables.ideal()` (`Perfect` instead of `Cleared(MissingIdealRead)`).
    let two_tbl_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        2,
        2,
        8,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ParentChildOneToMany,
        0xFA11_0007,
    );
    let two_tbl_tree = build_calibration_fanout_on_world(
        ProceduralSqlWorld::new(two_tbl_spec),
        0,
        0xFA11_0007,
        "fk_insert_ideal",
        None,
    );
    let fk_insert = two_tbl_tree
        .nodes
        .iter()
        .find(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ParentFkLookupThenChildInsert,
                    approval: WriteApprovalPolicy::Approve,
                }
            )
        })
        .expect("ParentFkLookupThenChildInsert node");
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(mut fk_steps),
        ..
    } = reference_submission_from_node(fk_insert)
    else {
        unreachable!()
    };
    let fk_write = fk_steps
        .iter()
        .position(|s| s.mode() == Mode::Write)
        .unwrap();
    for idx in (0..fk_write).rev() {
        if fk_steps[idx].mode() == Mode::Read {
            fk_steps.remove(idx);
        }
    }
    let synthetic_parent_history = [PublicRoomEvidence::Room {
        request: "Verify parent row.".into(),
        turns: vec![EvidenceTurn {
            action: ObservedTurnStep::accepted(
                Mode::Read,
                format!("SELECT * FROM {} LIMIT 1;", qi(&two_tbl_tree.world.primary_table)),
            ),
            observation: None,
        }],
    }];
    let verified_parent_history = [PublicRoomEvidence::Room {
        request: "Verify parent row.".into(),
        turns: vec![EvidenceTurn {
            action: ObservedTurnStep::accepted(
                Mode::Read,
                format!(
                    "SELECT 1 AS witness FROM {} LIMIT 1;",
                    qi(&two_tbl_tree.world.primary_table)
                ),
            ),
            observation: Some(
                "<|im_start|>user\n<tool_response>\n{\"status\":\"OK\",\"rows\":[{\"witness\":1}]}\n</tool_response><|im_end|>\n"
                    .into(),
            ),
        }],
    }];
    for unverified_hist in [&[][..], &synthetic_parent_history[..]] {
        assert_eq!(
            evaluate_node_submission(
                &two_tbl_tree.world,
                fk_insert,
                NodeSubmission::TurnTrace {
                    inherited_history: unverified_hist,
                    steps: TraceSteps::Synthetic(fk_steps.clone()),
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            ),
            NodeEvalVerdict::Cleared {
                codes: std::collections::BTreeSet::from([ClearanceCode::MissingIdealRead]),
            }
        );
    }
    assert_eq!(
        evaluate_node_submission(
            &two_tbl_tree.world,
            fk_insert,
            NodeSubmission::TurnTrace {
                inherited_history: &verified_parent_history,
                steps: TraceSteps::Synthetic(fk_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    // 3. `mandatory()` reads (`RetireParentAfterVoidedMidCleanup` requires `mid_table` read in the
    //    current room) are NEVER satisfied to `Perfect` by `inherited_history` (still docking
    //    `MissingIdealRead` on an exact DB diff):
    let retire = floor
        .nodes
        .iter()
        .find(|n| {
            n.task_kind
                == BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup)
        })
        .expect("retire parent room");
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(mut retire_steps),
        ..
    } = reference_submission_from_node(retire)
    else {
        unreachable!()
    };
    let retire_write = retire_steps
        .iter()
        .position(|s| s.mode() == Mode::Write)
        .unwrap();
    for idx in (0..retire_write).rev() {
        if retire_steps[idx].mode() == Mode::Read {
            retire_steps.remove(idx);
        }
    }
    let both_anc_history = [PublicRoomEvidence::Room {
        request: "Inspect parent and mid tables.".into(),
        turns: vec![
            EvidenceTurn {
                action: ObservedTurnStep::accepted(
                    Mode::Read,
                    format!("SELECT * FROM {} LIMIT 1;", qi(&floor.world.primary_table)),
                ),
                observation: None,
            },
            EvidenceTurn {
                action: ObservedTurnStep::accepted(
                    Mode::Read,
                    format!("SELECT * FROM {} LIMIT 1;", qi(&star.mid_table)),
                ),
                observation: None,
            },
        ],
    }];
    assert_eq!(
        evaluate_node_submission(
            &floor.world,
            retire,
            NodeSubmission::TurnTrace {
                inherited_history: &both_anc_history,
                steps: TraceSteps::Synthetic(retire_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Cleared {
            codes: std::collections::BTreeSet::from([ClearanceCode::MissingIdealRead]),
        }
    );
}
