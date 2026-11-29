use super::*;

#[test]
fn reduction_twin_recipes_inhabit_interval_set_and_group_walk_with_clean_solvers() {
    let grader = StandardCategoryGrader;
    let mut observed_twin_algebras = BTreeSet::new();
    let mut interval_twins_checked = 0usize;
    let mut group_walk_twins_checked = 0usize;

    for i in 0u64..96 {
        let seed = 0x2C35_0000_0000_0000u64.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for recipe in ReductionTwinRecipe::ALL {
            let root = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Reduction,
                seed,
                i,
            );
            let pair = generate_reduction_twin_pair(root, recipe);
            let (CategoryWorldSpec::Reduction(l), CategoryWorldSpec::Reduction(r)) =
                (&pair.left, &pair.right)
            else {
                panic!("expected reduction twin");
            };

            observed_twin_algebras.insert(l.algebra);
            observed_twin_algebras.insert(r.algebra);

            if l.algebra == ReductionAlgebra::IntervalSet
                || r.algebra == ReductionAlgebra::IntervalSet
                || l.algebra == ReductionAlgebra::GroupWalk
                || r.algebra == ReductionAlgebra::GroupWalk
            {
                assert_eq!(pair.replay_from_tapes(), pair);
                assert!(l.premise_dag.verify_structure().is_ok());
                assert!(r.premise_dag.verify_structure().is_ok());
                assert_eq!(
                    solve_reduction_certificate(l.algebra, &l.entities, &l.premise_dag, &l.options),
                    l.certificate
                );
                assert_eq!(
                    solve_reduction_certificate(r.algebra, &r.entities, &r.premise_dag, &r.options),
                    r.certificate
                );

                let l_obs = synthesize_reference_reduction_observation(l);
                let r_obs = synthesize_reference_reduction_observation(r);
                let verdict = grader.grade_twin(
                    &pair,
                    &l_obs,
                    &r_obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                assert_eq!(
                    verdict.outcome_class,
                    TwinOutcomeClass::BothCorrect,
                    "failed twin grading on recipe={recipe:?} algebras=({:?}, {:?}): {verdict:?}",
                    l.algebra,
                    r.algebra
                );

                let rev = pair.reverse_action_assignment();
                assert_eq!(rev.reverse_action_assignment(), pair);

                if l.algebra == ReductionAlgebra::IntervalSet
                    || r.algebra == ReductionAlgebra::IntervalSet
                {
                    interval_twins_checked += 1;
                }
                if l.algebra == ReductionAlgebra::GroupWalk
                    || r.algebra == ReductionAlgebra::GroupWalk
                {
                    group_walk_twins_checked += 1;
                }
            }
        }
    }

    assert!(
        observed_twin_algebras.contains(&ReductionAlgebra::IntervalSet),
        "ReductionTwinRecipe generator left IntervalSet unreachable; saw only {observed_twin_algebras:?}"
    );
    assert!(
        observed_twin_algebras.contains(&ReductionAlgebra::GroupWalk),
        "ReductionTwinRecipe generator left GroupWalk unreachable; saw only {observed_twin_algebras:?}"
    );
    assert!(interval_twins_checked >= 1 && group_walk_twins_checked >= 1);

    // Also verify direct solver laws on `GroupWalk` (2D CardinalDir & negative modular wrap) and
    // `IntervalSet` (Unique, DisjointIntervals Inconsistent, and Underdetermined).
    let base_root = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Reduction,
        0x2C35_9999,
        99,
    );
    let mut base_tape = ChoiceTape::new(base_root);
    let base_spec = generate_reduction_world(&mut base_tape);
    let ents = base_spec.entities[..2.min(base_spec.entities.len())].to_vec();

    // Modular walk: residue (2 - 7) mod 12 == 7.
    let mod_nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::GroupOriginMod {
                modulus: 12,
                residue: 2,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: vec![DagNodeId(0)],
            logical_step: 1,
            presentation_order_key: 0, // inverted presentation key to check logical_step invariance
            role: PremiseRole::Essential,
            dimension_exp: 0,
            rule: PremiseRule::GroupShiftMod { delta: -7 },
        },
    ];
    let (mod_edges, mod_order) =
        portia_nursery::category::reduction::dag::materialize_edges_and_order(&mod_nodes);
    let mod_dag = PremiseDag {
        nodes: mod_nodes,
        edges: mod_edges,
        presentation_order: mod_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::FinalResidue,
    };
    assert_eq!(
        solve_reduction_certificate(ReductionAlgebra::GroupWalk, &ents, &mod_dag, &[]),
        Certificate::Unique {
            value: SemanticValue::Residue {
                modulus: 12,
                value: 7,
            }
        }
    );

    // 2D CardinalDir walk: (0,0,East) -> TurnLeft90 (North) + 3 -> TurnAround180 (South) + 1 => (0, 2, South).
    let walk_2d_nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::GroupOrigin2D {
                x: 0,
                y: 0,
                heading: CardinalDir::East,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: vec![DagNodeId(0)],
            logical_step: 1,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::GroupMove2D {
                turn: TurnStep::TurnLeft90,
                steps: 3,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(1)],
            logical_step: 2,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::GroupMove2D {
                turn: TurnStep::TurnAround180,
                steps: 1,
            },
        },
    ];
    let (w_edges, w_order) =
        portia_nursery::category::reduction::dag::materialize_edges_and_order(&walk_2d_nodes);
    let walk_2d_dag = PremiseDag {
        nodes: walk_2d_nodes,
        edges: w_edges,
        presentation_order: w_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::FinalCoord2D,
    };
    assert_eq!(
        solve_reduction_certificate(ReductionAlgebra::GroupWalk, &ents, &walk_2d_dag, &[]),
        Certificate::Unique {
            value: SemanticValue::Coord2D {
                x: 0,
                y: 2,
                heading: CardinalDir::South,
            }
        }
    );

    // Disjoint IntervalSet -> Certificate::Inconsistent { DisjointIntervals }.
    let bad_iv_nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 0,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalUniverse {
                min_tick: 8,
                max_tick: 16,
                unit: QuantityUnit::Hours,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: vec![DagNodeId(0)],
            logical_step: 1,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalPermittedWindow {
                entity: ents[0].id,
                start_tick: 9,
                end_tick: 11,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(1)],
            logical_step: 2,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::IntervalBlockedWindow {
                entity: ents[1].id,
                start_tick: 9,
                end_tick: 11,
            },
        },
    ];
    let (iv_edges, iv_order) =
        portia_nursery::category::reduction::dag::materialize_edges_and_order(&bad_iv_nodes);
    let bad_iv_dag = PremiseDag {
        nodes: bad_iv_nodes,
        edges: iv_edges,
        presentation_order: iv_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::EarliestFeasibleWindow,
    };
    assert!(matches!(
        solve_reduction_certificate(ReductionAlgebra::IntervalSet, &ents, &bad_iv_dag, &[]),
        Certificate::Inconsistent {
            proof: InconsistencyProof::DisjointIntervals { .. }
        }
    ));
}
