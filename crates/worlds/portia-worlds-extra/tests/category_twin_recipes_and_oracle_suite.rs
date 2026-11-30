use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;

use portia_worlds_extra::category::reduction::algebra::solve_reduction_world_certificate;
use portia_worlds_extra::category::reduction::dag::materialize_edges_and_order;
use portia_worlds_extra::category::reduction::describe_stage_injection_target;
use portia_worlds_extra::category::{
    generate_reduction_twin_pair, generate_reduction_world, solve_reduction_certificate,
    solve_reduction_world_expected_answer, synthesize_reference_reduction_observation, ArithOp,
    AttributeTag, CardinalDir, CategoryDomainKind, CategoryGrader, CategoryPartition,
    CategoryWorldSpec, Certificate, ChoiceOption, ChoiceTape, ContentFailureKind, ContentVerdict,
    DagNodeId, EntityAtom, EntityId, EntityRole, ExpectedRoute, LatentRootId, ModelObservation,
    NumberNotation, ObservedStopReason, OptionLabel, PremiseDag, PremiseNode, PremiseRole,
    PremiseRule, PrimaryCategoryRenderer, QuantityUnit, RationalValue, ReductionAlgebra,
    ReductionQuery, ReductionTwinRecipe, ReductionWorldSpec, RouteVerdict, SemanticValue,
    ShotRegime, StandardCategoryGrader, SurfaceSkin, TerminationVerdict, ToolCreditPolicy,
    TurnStep, TypedStageLink, WorldRenderer, QWEN3_IM_END_TOKEN_ID,
};

fn clean_obs(response_text: impl Into<String>) -> ModelObservation {
    ModelObservation {
        response_text: response_text.into(),
        emitted_token_ids: vec![QWEN3_IM_END_TOKEN_ID],
        stop_reason: ObservedStopReason::MessageEndToken {
            token_id: QWEN3_IM_END_TOKEN_ID.into(),
        },
        observed_tool_calls: 0,
    }
}

fn build_dial_world(
    spec_id: &str,
    modulus: u32,
    init_residue: u32,
    shifts: &[i64],
    skin: SurfaceSkin,
    upstream_stage: Option<TypedStageLink>,
) -> ReductionWorldSpec {
    let root_id = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Reduction,
        0x2F2A_0001,
        1,
    );
    let entities = vec![EntityAtom {
        id: EntityId(0),
        role: EntityRole::Agent,
        surface_ident: format!("{spec_id}_dial_agent"),
    }];
    let mut nodes = vec![PremiseNode {
        id: DagNodeId(0),
        depends_on: Vec::new(),
        logical_step: 0,
        presentation_order_key: 10,
        role: PremiseRole::Essential,
        dimension_exp: 1,
        rule: PremiseRule::GroupOriginMod {
            modulus,
            residue: init_residue,
        },
    }];
    for (idx, &delta) in shifts.iter().enumerate() {
        let nid = (idx + 1) as u16;
        nodes.push(PremiseNode {
            id: DagNodeId(nid),
            depends_on: vec![DagNodeId(nid - 1)],
            logical_step: nid,
            presentation_order_key: i32::from(nid + 1) * 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::GroupShiftMod { delta },
        });
    }
    let (edges, presentation_order) = materialize_edges_and_order(&nodes);
    let premise_dag = PremiseDag {
        nodes,
        edges,
        presentation_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::FinalResidue,
    };
    let unlinked_cert =
        solve_reduction_certificate(ReductionAlgebra::GroupWalk, &entities, &premise_dag, &[]);
    let mut spec = ReductionWorldSpec {
        spec_id: spec_id.to_owned(),
        root_id,
        algebra: ReductionAlgebra::GroupWalk,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities,
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage,
        options: Vec::new(),
        certificate: unlinked_cert,
    };
    let effective_cert = solve_reduction_world_certificate(&spec);
    spec.expected_route = effective_cert.expected_route_for(spec.algebra);
    spec.certificate = effective_cert;
    spec
}

fn build_freeform_rational_world(spec_tag: &str, target: RationalValue) -> ReductionWorldSpec {
    let root_id = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        0x2F2C_0001,
        1,
    );
    let entities = vec![
        EntityAtom {
            id: EntityId(0),
            role: EntityRole::MetricBearer,
            surface_ident: "register_alpha".to_owned(),
        },
        EntityAtom {
            id: EntityId(1),
            role: EntityRole::MetricBearer,
            surface_ident: "register_beta".to_owned(),
        },
    ];
    let zero = RationalValue::from_int(0);
    let notation = if target.is_integer() {
        NumberNotation::Integer
    } else {
        NumberNotation::ReducedFraction
    };
    let nodes = vec![
        PremiseNode {
            id: DagNodeId(0),
            depends_on: Vec::new(),
            logical_step: 0,
            presentation_order_key: 10,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: EntityId(0),
                attribute: AttributeTag::Count,
                value: target,
                notation,
                unit: QuantityUnit::Dimensionless,
            },
        },
        PremiseNode {
            id: DagNodeId(1),
            depends_on: Vec::new(),
            logical_step: 1,
            presentation_order_key: 20,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalLeaf {
                entity: EntityId(1),
                attribute: AttributeTag::Count,
                value: zero,
                notation: NumberNotation::Integer,
                unit: QuantityUnit::Dimensionless,
            },
        },
        PremiseNode {
            id: DagNodeId(2),
            depends_on: vec![DagNodeId(0), DagNodeId(1)],
            logical_step: 2,
            presentation_order_key: 30,
            role: PremiseRole::Essential,
            dimension_exp: 1,
            rule: PremiseRule::RationalBinaryOp {
                op: ArithOp::Add,
                left: DagNodeId(0),
                right: DagNodeId(1),
                owner: None,
                attribute: AttributeTag::Capacity,
                notation,
                unit: QuantityUnit::Dimensionless,
            },
        },
    ];
    let (edges, presentation_order) = materialize_edges_and_order(&nodes);
    let premise_dag = PremiseDag {
        nodes,
        edges,
        presentation_order,
        distractors: Vec::new(),
        dual_method: None,
        query: ReductionQuery::EvaluateNode {
            target: DagNodeId(2),
        },
    };
    ReductionWorldSpec {
        spec_id: format!("wsm_2f2_rat_{spec_tag}"),
        root_id,
        algebra: ReductionAlgebra::ExactRational,
        expected_route: ExpectedRoute::ClosedAlgebraReduction,
        skin: SurfaceSkin::DirectValueFreeform,
        shot_regime: ShotRegime::ZeroShot,
        few_shot_exemplars: Vec::new(),
        entities,
        premise_dag,
        scale_morphism: None,
        indirect_projection: None,
        upstream_stage: None,
        options: Vec::new(),
        certificate: Certificate::Unique {
            value: SemanticValue::Rational {
                value: target,
                notation,
                unit: QuantityUnit::Dimensionless,
            },
        },
    }
}

fn generate_horn_bool_world(seed: u64, expected_truth: bool) -> ReductionWorldSpec {
    let root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        seed,
        0,
    );
    let mut overrides = BTreeMap::new();
    overrides.insert("world/reduction/algebra".to_owned(), 4); // HornTruth
    overrides.insert(
        "world/leaf/horn_root_truth".to_owned(),
        i64::from(!expected_truth),
    );
    overrides.insert("world/leaf/horn_flip_mid".to_owned(), 0);
    let mut tape = ChoiceTape::with_overrides(root, overrides);
    let spec = generate_reduction_world(&mut tape);
    assert_eq!(spec.algebra, ReductionAlgebra::HornTruth);
    assert_eq!(
        spec.certificate,
        Certificate::Unique {
            value: SemanticValue::Bool(expected_truth)
        }
    );
    spec
}

fn generate_walk_origin_bool_world(
    seed: u64,
    expected_truth: bool,
    freeform: bool,
) -> ReductionWorldSpec {
    let root = LatentRootId::new(
        CategoryPartition::InternalDev,
        CategoryDomainKind::Reduction,
        seed,
        1,
    );
    let mut overrides = BTreeMap::new();
    overrides.insert("world/reduction/algebra".to_owned(), 3); // GroupWalk
    overrides.insert(
        "world/reduction/freeform_skin".to_owned(),
        i64::from(freeform),
    );
    overrides.insert("world/leaf/walk_mode".to_owned(), 0); // ReturnedToOrigin
    overrides.insert(
        "world/leaf/walk_loop".to_owned(),
        i64::from(expected_truth),
    );
    let mut tape = ChoiceTape::with_overrides(root, overrides);
    let spec = generate_reduction_world(&mut tape);
    assert_eq!(spec.algebra, ReductionAlgebra::GroupWalk);
    assert_eq!(spec.premise_dag.query, ReductionQuery::ReturnedToOrigin);
    assert_eq!(
        spec.certificate,
        Certificate::Unique {
            value: SemanticValue::Bool(expected_truth)
        }
    );
    spec
}

fn extract_stage2_dag_dial_modulus(spec: &ReductionWorldSpec) -> u32 {
    spec.premise_dag
        .nodes_in_logical_order()
        .into_iter()
        .find_map(|n| match n.rule {
            PremiseRule::GroupOriginMod { modulus, .. } => Some(modulus),
            _ => None,
        })
        .expect("GroupWalk FinalResidue DAG must contain GroupOriginMod leaf")
}

fn independent_two_stage_final_residue(spec: &ReductionWorldSpec) -> (u32, u32) {
    let stage = spec
        .upstream_stage
        .as_ref()
        .expect("expected two-stage ReductionWorldSpec");
    let s1_answer = solve_reduction_world_expected_answer(&stage.upstream_spec)
        .expect("Stage-1 world must have a unique expected answer");
    let s1_scalar: i64 = match s1_answer {
        SemanticValue::Residue { value, .. } => i64::from(value),
        SemanticValue::Integer(v) => v,
        SemanticValue::Rational { value, .. } => {
            i64::try_from(value.num / value.den).expect("Stage-1 rational fits i64")
        }
        other => panic!("unexpected Stage-1 answer kind for FinalResidue injection: {other:?}"),
    };

    let dag_mod = extract_stage2_dag_dial_modulus(spec);
    let m = i64::from(dag_mod.max(1));
    let mut cur = s1_scalar.rem_euclid(m);
    for node in spec.premise_dag.nodes_in_logical_order() {
        if node.id == stage.injected_leaf_node {
            continue;
        }
        if let PremiseRule::GroupShiftMod { delta } = node.rule {
            cur = (cur + delta).rem_euclid(m);
        }
    }
    (dag_mod, cur as u32)
}

// ═════════════════════════════════════════════════════════════════════════════
// (a) Two-Stage `GroupOriginMod` Downstream Dial Modulus Preservation
// ═════════════════════════════════════════════════════════════════════════════

#[test]
fn two_stage_group_origin_mod_preserves_downstream_modulus_witness_and_control() {
    let grader = StandardCategoryGrader;
    let renderer = PrimaryCategoryRenderer;

    // Stage 1: mod-12 dial starting at 1 with shifts +2, +2 -> Residue { modulus: 12, value: 5 }.
    let stage1_mod12_val5 = build_dial_world(
        "wsm_2f2_s1_mod12_v5",
        12,
        1,
        &[2, 2],
        SurfaceSkin::DirectValueFreeform,
        None,
    );
    assert_eq!(
        solve_reduction_world_expected_answer(&stage1_mod12_val5),
        Some(SemanticValue::Residue {
            modulus: 12,
            value: 5,
        })
    );

    // [witness 1] Exact counterexample: Stage-1 `Residue { modulus: 12, value: 5 }` injected into
    // a mod-7 Stage-2 dial with shifts +3 and +1 MUST solve to `Residue { modulus: 7, value: 2 }`,
    // NOT `Residue { modulus: 12, value: 9 }`!
    let stage2_witness = build_dial_world(
        "wsm_2f2_s2_mod7_witness",
        7,
        0,
        &[3, 1],
        SurfaceSkin::DirectValueFreeform,
        Some(TypedStageLink {
            upstream_spec: Box::new(stage1_mod12_val5.clone()),
            injected_leaf_node: DagNodeId(0),
        }),
    );

    let witness_cert = solve_reduction_world_certificate(&stage2_witness);
    assert_ne!(
        witness_cert,
        Certificate::Unique {
            value: SemanticValue::Residue {
                modulus: 12,
                value: 9,
            },
        },
        "[witness] Stage-1 modulus 12 must NEVER overwrite Stage-2 dial modulus 7"
    );
    assert_eq!(
        witness_cert,
        Certificate::Unique {
            value: SemanticValue::Residue {
                modulus: 7,
                value: 2,
            },
        }
    );
    assert_eq!(
        solve_reduction_world_expected_answer(&stage2_witness),
        Some(SemanticValue::Residue {
            modulus: 7,
            value: 2,
        })
    );

    // Handoff description & rendered prompt agree on `(reduced mod 7)`.
    let handoff = describe_stage_injection_target(&stage2_witness, DagNodeId(0));
    assert!(
        handoff.contains("mod 7"),
        "expected Stage-2 handoff to bind mod 7, got: {handoff}"
    );
    let mut render_tape = ChoiceTape::new(stage2_witness.root_id.clone());
    let rendered = renderer.render_reduction(&stage2_witness, &mut render_tape);
    assert!(
        rendered.user_prompt.contains(&handoff),
        "rendered two-stage prompt missing handoff {handoff:?}:\n{}",
        rendered.user_prompt
    );

    // Oracle grading on the two-stage mod-7 world: `2` strictly passes, `9` strictly fails!
    let pass_2 = grader.grade_reduction(
        &stage2_witness,
        &clean_obs("Final answer: 2"),
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(pass_2.content, ContentVerdict::ExactPass);
    assert!(pass_2.is_strict_pass());

    let fail_9 = grader.grade_reduction(
        &stage2_witness,
        &clean_obs("Final answer: 9"),
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    assert_eq!(
        fail_9.content,
        ContentVerdict::Failed {
            reason: ContentFailureKind::WrongValue,
        }
    );
    assert!(!fail_9.is_strict_pass());

    // [witness 2] Stage-1 residue >= Stage-2 modulus (`11` mod `12` into mod-`7` dial +3, +1):
    // `(11 % 7 + 3 + 1) % 7 = (4 + 4) % 7 = 1` (NOT `(11 + 4) % 12 = 3`).
    let stage1_mod12_val11 = build_dial_world(
        "wsm_2f2_s1_mod12_v11",
        12,
        6,
        &[3, 2],
        SurfaceSkin::DirectValueFreeform,
        None,
    );
    assert_eq!(
        solve_reduction_world_expected_answer(&stage1_mod12_val11),
        Some(SemanticValue::Residue {
            modulus: 12,
            value: 11,
        })
    );
    let stage2_over_mod = build_dial_world(
        "wsm_2f2_s2_mod7_from_11",
        7,
        4,
        &[3, 1],
        SurfaceSkin::DirectValueFreeform,
        Some(TypedStageLink {
            upstream_spec: Box::new(stage1_mod12_val11),
            injected_leaf_node: DagNodeId(0),
        }),
    );
    assert_eq!(
        solve_reduction_world_expected_answer(&stage2_over_mod),
        Some(SemanticValue::Residue {
            modulus: 7,
            value: 1,
        })
    );

    // [witness 3] Smaller Stage-1 modulus (`5` mod `7`) into larger Stage-2 modulus (`16`, +9, +4):
    // `(5 % 16 + 9 + 4) % 16 = 18 % 16 = 2` (NOT `18 % 7 = 4`).
    let stage1_mod7_val5 = build_dial_world(
        "wsm_2f2_s1_mod7_v5",
        7,
        2,
        &[3],
        SurfaceSkin::DirectValueFreeform,
        None,
    );
    let stage2_mod16 = build_dial_world(
        "wsm_2f2_s2_mod16_from_mod7",
        16,
        0,
        &[9, 4],
        SurfaceSkin::DirectValueFreeform,
        Some(TypedStageLink {
            upstream_spec: Box::new(stage1_mod7_val5),
            injected_leaf_node: DagNodeId(0),
        }),
    );
    assert_eq!(
        solve_reduction_world_expected_answer(&stage2_mod16),
        Some(SemanticValue::Residue {
            modulus: 16,
            value: 2,
        })
    );

    // [control 1] Injecting integer `5` via `ExactRational` Stage-1 into the identical mod-7 dial
    // (+3, +1) produces the exact same `Residue { modulus: 7, value: 2 }`.
    let stage1_rat5 = build_freeform_rational_world("s1_int5", RationalValue::from_int(5));
    let stage2_rat_ctrl = build_dial_world(
        "wsm_2f2_s2_mod7_rat_ctrl",
        7,
        0,
        &[3, 1],
        SurfaceSkin::DirectValueFreeform,
        Some(TypedStageLink {
            upstream_spec: Box::new(stage1_rat5),
            injected_leaf_node: DagNodeId(0),
        }),
    );
    assert_eq!(
        solve_reduction_world_expected_answer(&stage2_rat_ctrl),
        Some(SemanticValue::Residue {
            modulus: 7,
            value: 2,
        })
    );

    // [control 2] When Stage-2's own dial modulus genuinely IS 12, `5 + 3 + 1` solves to `9` mod `12`.
    let stage2_mod12_ctrl = build_dial_world(
        "wsm_2f2_s2_mod12_ctrl",
        12,
        0,
        &[3, 1],
        SurfaceSkin::DirectValueFreeform,
        Some(TypedStageLink {
            upstream_spec: Box::new(stage1_mod12_val5),
            injected_leaf_node: DagNodeId(0),
        }),
    );
    assert_eq!(
        solve_reduction_world_expected_answer(&stage2_mod12_ctrl),
        Some(SemanticValue::Residue {
            modulus: 12,
            value: 9,
        })
    );
}

#[test]
fn generated_internal_fresh_final_residue_across_all_moduli_preserves_stage2_dial() {
    let grader = StandardCategoryGrader;

    // `build_group_walk_dag` samples `walk_modulus` from `[7, 8, 10, 12, 16, 24]`.
    // Force `s1_use_mod_walk = 1` (mod-12 Stage-1 walk) across all 6 Stage-2 moduli and skins.
    for mod_idx in 0i64..6 {
        for freeform in [false, true] {
            let root = LatentRootId::new(
                CategoryPartition::InternalFresh,
                CategoryDomainKind::Reduction,
                0x2F2A_8000 + (mod_idx as u64) * 17 + u64::from(freeform),
                mod_idx as u64,
            );
            let mut overrides = BTreeMap::new();
            overrides.insert("world/reduction/upstream_stage".to_owned(), 1);
            overrides.insert("world/reduction/staged_algebra".to_owned(), 1); // GroupWalk
            overrides.insert("world/leaf/walk_mode".to_owned(), 2); // FinalResidue
            overrides.insert("world/leaf/walk_modulus".to_owned(), mod_idx);
            overrides.insert("world/leaf/walk_init_residue".to_owned(), 2);
            overrides.insert("world/upstream/s1_mod_shift".to_owned(), 0); // target_k = 3 < 12
            overrides.insert("world/upstream/s1_use_mod_walk".to_owned(), 1);
            overrides.insert(
                "world/reduction/freeform_skin".to_owned(),
                i64::from(freeform),
            );

            let mut tape = ChoiceTape::with_overrides(root, overrides);
            let spec = generate_reduction_world(&mut tape);
            assert_eq!(spec.algebra, ReductionAlgebra::GroupWalk);
            assert_eq!(spec.premise_dag.query, ReductionQuery::FinalResidue);
            assert!(spec.upstream_stage.is_some());

            let (expected_mod, expected_val) = independent_two_stage_final_residue(&spec);
            let expected_sem = SemanticValue::Residue {
                modulus: expected_mod,
                value: expected_val,
            };
            assert_eq!(
                spec.certificate,
                Certificate::Unique {
                    value: expected_sem.clone(),
                },
                "spec.certificate modulus/value mismatch on {}",
                spec.spec_id
            );
            assert_eq!(
                solve_reduction_world_certificate(&spec),
                Certificate::Unique {
                    value: expected_sem.clone(),
                }
            );
            assert_eq!(
                solve_reduction_world_expected_answer(&spec),
                Some(expected_sem)
            );

            if spec.skin.has_options() {
                assert_eq!(spec.options.len(), 4);
                for opt in &spec.options {
                    let SemanticValue::Residue { modulus, value } = opt.value else {
                        panic!("expected Residue option, got {:?}", opt.value);
                    };
                    assert_eq!(
                        modulus, expected_mod,
                        "option modulus must match Stage-2 dial modulus on {}",
                        spec.spec_id
                    );
                    assert!(value < expected_mod);
                }
            }

            let ref_obs = synthesize_reference_reduction_observation(&spec);
            let verdict = grader.grade_reduction(
                &spec,
                &ref_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            assert!(
                verdict.is_strict_pass(),
                "reference observation failed on {}: {verdict:?}",
                spec.spec_id
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_internal_fresh_final_residue_solver_modulus_equals_stage2_dag_modulus(
        seed in any::<u64>(),
        idx in 0u64..10_000u64,
        force_s1_mod_walk in any::<bool>(),
        freeform in any::<bool>(),
    ) {
        let grader = StandardCategoryGrader;
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            seed,
            idx,
        );
        let mut overrides = BTreeMap::new();
        overrides.insert("world/reduction/upstream_stage".to_owned(), 1);
        overrides.insert("world/reduction/staged_algebra".to_owned(), 1); // GroupWalk
        overrides.insert("world/leaf/walk_mode".to_owned(), 2); // FinalResidue
        overrides.insert(
            "world/reduction/freeform_skin".to_owned(),
            i64::from(freeform),
        );
        if force_s1_mod_walk {
            overrides.insert("world/upstream/s1_use_mod_walk".to_owned(), 1);
        }

        let mut tape = ChoiceTape::with_overrides(root, overrides);
        let spec = generate_reduction_world(&mut tape);

        let (dag_mod, indep_val) = independent_two_stage_final_residue(&spec);
        let expected_sem = SemanticValue::Residue {
            modulus: dag_mod,
            value: indep_val,
        };

        prop_assert_eq!(
            solve_reduction_world_certificate(&spec),
            Certificate::Unique { value: expected_sem.clone() }
        );
        prop_assert_eq!(
            &spec.certificate,
            &Certificate::Unique { value: expected_sem.clone() }
        );
        prop_assert_eq!(
            solve_reduction_world_expected_answer(&spec),
            Some(expected_sem)
        );

        if spec.skin.has_options() {
            for opt in &spec.options {
                if let SemanticValue::Residue { modulus, value } = opt.value {
                    prop_assert_eq!(modulus, dag_mod);
                    prop_assert!(value < dag_mod);
                } else {
                    prop_assert!(false, "expected SemanticValue::Residue option, got {:?}", opt.value);
                }
            }
        }

        let ref_obs = synthesize_reference_reduction_observation(&spec);
        let verdict = grader.grade_reduction(
            &spec,
            &ref_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert!(verdict.is_strict_pass());
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// (b) `FinalCoord2D` Corner Diversity & `IndirectAttributeProjection` Code Rank
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum GridCorner {
    MinXMinY,
    MinXMaxY,
    MaxXMinY,
    MaxXMaxY,
}

impl GridCorner {
    const ALL: [Self; 4] = [
        Self::MinXMinY,
        Self::MinXMaxY,
        Self::MaxXMinY,
        Self::MaxXMaxY,
    ];
}

/// Verify `options` forms a balanced `2x2` `(x, y)` grid with `4` distinct headings, and return
/// the `(min_x, max_x, min_y, max_y)` bounding box.
fn assert_balanced_2x2_coord2d_grid(options: &[ChoiceOption], ctx: &str) -> (i64, i64, i64, i64) {
    assert_eq!(
        options.len(),
        4,
        "{ctx}: expected 4 Coord2D options, got {options:?}"
    );
    let mut x_counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut y_counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut xy_pairs: BTreeSet<(i64, i64)> = BTreeSet::new();
    let mut headings: BTreeSet<CardinalDir> = BTreeSet::new();

    for opt in options {
        let SemanticValue::Coord2D { x, y, heading } = opt.value else {
            panic!("{ctx}: expected SemanticValue::Coord2D option, got {opt:?}");
        };
        *x_counts.entry(x).or_insert(0) += 1;
        *y_counts.entry(y).or_insert(0) += 1;
        xy_pairs.insert((x, y));
        headings.insert(heading);
    }

    assert_eq!(
        xy_pairs.len(),
        4,
        "{ctx}: expected 4 distinct (x, y) grid corners, got {options:?}"
    );
    assert_eq!(
        x_counts.len(),
        2,
        "{ctx}: expected 2 distinct x-coordinates in 2x2 grid, got {x_counts:?}"
    );
    for (&x_val, &cnt) in &x_counts {
        assert_eq!(
            cnt, 2,
            "{ctx}: x={x_val} appeared {cnt} times instead of 2 in 2x2 grid"
        );
    }
    assert_eq!(
        y_counts.len(),
        2,
        "{ctx}: expected 2 distinct y-coordinates in 2x2 grid, got {y_counts:?}"
    );
    for (&y_val, &cnt) in &y_counts {
        assert_eq!(
            cnt, 2,
            "{ctx}: y={y_val} appeared {cnt} times instead of 2 in 2x2 grid"
        );
    }
    assert!(
        matches!(headings.len(), 2 | 4),
        "{ctx}: expected 2 balanced (2+2) CardinalDir headings (or 4 in legacy control), got {options:?}"
    );

    let (&min_x, _) = x_counts.first_key_value().expect("2 x values");
    let (&max_x, _) = x_counts.last_key_value().expect("2 x values");
    let (&min_y, _) = y_counts.first_key_value().expect("2 y values");
    let (&max_y, _) = y_counts.last_key_value().expect("2 y values");
    assert!(min_x < max_x && min_y < max_y);
    (min_x, max_x, min_y, max_y)
}

fn classify_grid_corner(
    bounds: (i64, i64, i64, i64),
    x: i64,
    y: i64,
    ctx: &str,
) -> GridCorner {
    let (min_x, max_x, min_y, max_y) = bounds;
    if x == min_x && y == min_y {
        GridCorner::MinXMinY
    } else if x == min_x && y == max_y {
        GridCorner::MinXMaxY
    } else if x == max_x && y == min_y {
        GridCorner::MaxXMinY
    } else if x == max_x && y == max_y {
        GridCorner::MaxXMaxY
    } else {
        panic!("{ctx}: ({x}, {y}) is not on 2x2 corners {bounds:?}");
    }
}

/// Options-only corner guesser: inspects ONLY `options` (blind to premises) and picks the unique
/// option sitting on `target_corner` of the `2x2` `(x, y)` grid.
fn options_only_corner_guesser(options: &[ChoiceOption], target_corner: GridCorner) -> OptionLabel {
    let bounds = assert_balanced_2x2_coord2d_grid(options, "corner_guesser");
    options
        .iter()
        .find(|opt| match opt.value {
            SemanticValue::Coord2D { x, y, .. } => {
                classify_grid_corner(bounds, x, y, "corner_guesser") == target_corner
            }
            _ => false,
        })
        .expect("balanced 2x2 grid contains every corner")
        .label
}

#[test]
fn final_coord2d_corner_diversity_across_64_seeds_witness_and_control() {
    const N_SEEDS: usize = 64;
    let grader = StandardCategoryGrader;
    let mc_skins = [
        SurfaceSkin::McParenOptions,
        SurfaceSkin::McDotOptions,
        SurfaceSkin::AsciiTableWithOptions,
        SurfaceSkin::StructuredLedgerWithOptions,
    ];

    // [control] On legacy fixed-sign `(x, y), (x+2, y), (x, y-2), (x+2, y-2)` options, verify our
    // options-only `(min_x, max_y)` guesser achieves `64/64 = 100%` (`1` corner inhabited).
    let mut ctrl_minx_maxy_hits = 0usize;
    let mut ctrl_corners = BTreeSet::new();
    for i in 0..N_SEEDS {
        let gx = (i as i64) * 3 - 20;
        let gy = 15 - (i as i64) * 2;
        let gh = CardinalDir::ALL[i % 4];
        let gold_lbl = OptionLabel::ALL[i % 4];
        let raw_vals = [
            SemanticValue::Coord2D {
                x: gx,
                y: gy,
                heading: gh,
            },
            SemanticValue::Coord2D {
                x: gx + 2,
                y: gy,
                heading: gh.apply_turn(TurnStep::TurnRight90),
            },
            SemanticValue::Coord2D {
                x: gx,
                y: gy - 2,
                heading: gh.apply_turn(TurnStep::TurnLeft90),
            },
            SemanticValue::Coord2D {
                x: gx + 2,
                y: gy - 2,
                heading: gh.apply_turn(TurnStep::TurnAround180),
            },
        ];
        let opts: Vec<ChoiceOption> = (0..4)
            .map(|slot| {
                let src = (slot + 4 - (i % 4)) % 4;
                ChoiceOption {
                    label: OptionLabel::ALL[slot],
                    value: raw_vals[src].clone(),
                    display_token: None,
                }
            })
            .collect();
        let bounds = assert_balanced_2x2_coord2d_grid(&opts, "legacy_fixed_sign_ctrl");
        ctrl_corners.insert(classify_grid_corner(bounds, gx, gy, "legacy_fixed_sign_ctrl"));
        if options_only_corner_guesser(&opts, GridCorner::MinXMaxY) == gold_lbl {
            ctrl_minx_maxy_hits += 1;
        }
    }
    assert_eq!(ctrl_minx_maxy_hits, N_SEEDS);
    assert_eq!(ctrl_corners, BTreeSet::from([GridCorner::MinXMaxY]));

    // [witness 1] Single-stage `FinalCoord2D` across `64` seeds in EACH of `CalibrationFit`,
    // `InternalDev`, and `InternalFresh` (plus `FewShot` exemplars).
    for (p_idx, partition) in CategoryPartition::ALL.into_iter().enumerate() {
        let mut corners_seen = BTreeSet::new();
        let mut corner_wins: BTreeMap<GridCorner, usize> = BTreeMap::new();

        for i in 0..N_SEEDS {
            let skin_idx = (i % mc_skins.len()) as i64;
            let shots = i64::from(i % 2 == 1);
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                0x2F2B_1000 + (p_idx as u64) * 1_000 + (i as u64),
                i as u64,
            );
            let mut overrides = BTreeMap::new();
            overrides.insert("world/reduction/upstream_stage".to_owned(), 0);
            overrides.insert("world/reduction/algebra".to_owned(), 3); // GroupWalk
            overrides.insert("world/reduction/freeform_skin".to_owned(), 0);
            overrides.insert("world/reduction/skin".to_owned(), skin_idx);
            overrides.insert("world/leaf/walk_mode".to_owned(), 1); // FinalCoord2D
            overrides.insert("world/container/shots".to_owned(), shots);

            let mut tape = ChoiceTape::with_overrides(root, overrides);
            let spec = generate_reduction_world(&mut tape);
            assert_eq!(spec.algebra, ReductionAlgebra::GroupWalk);
            assert_eq!(spec.premise_dag.query, ReductionQuery::FinalCoord2D);

            // Replay determinism check: `ChoiceTape` must record corner sign draws cleanly.
            let mut replay_tape = tape.reset_for_replay();
            assert_eq!(generate_reduction_world(&mut replay_tape), spec);

            let bounds = assert_balanced_2x2_coord2d_grid(&spec.options, &spec.spec_id);
            for (ex_idx, ex) in spec.few_shot_exemplars.iter().enumerate() {
                if ex.premise_dag.query == ReductionQuery::FinalCoord2D && !ex.options.is_empty() {
                    let _ = assert_balanced_2x2_coord2d_grid(
                        &ex.options,
                        &format!("{}#exemplar_{ex_idx}", spec.spec_id),
                    );
                }
            }

            let Some(SemanticValue::Coord2D { x: gx, y: gy, .. }) =
                solve_reduction_world_expected_answer(&spec)
            else {
                panic!("expected unique Coord2D gold answer on {}", spec.spec_id);
            };
            let gold_opt = spec
                .options
                .iter()
                .find(|o| matches!(o.value, SemanticValue::Coord2D { x, y, .. } if x == gx && y == gy))
                .expect("gold Coord2D present in spec.options");

            let gold_corner = classify_grid_corner(bounds, gx, gy, &spec.spec_id);
            corners_seen.insert(gold_corner);
            for corner in GridCorner::ALL {
                if options_only_corner_guesser(&spec.options, corner) == gold_opt.label {
                    *corner_wins.entry(corner).or_insert(0) += 1;
                }
            }

            let ref_obs = synthesize_reference_reduction_observation(&spec);
            assert!(
                grader
                    .grade_reduction(
                        &spec,
                        &ref_obs,
                        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                    )
                    .is_strict_pass()
            );
        }

        assert_eq!(
            corners_seen.len(),
            4,
            "partition {partition}: expected gold Coord2D to hit all 4 grid corners across {N_SEEDS} seeds, got {corners_seen:?} ({corner_wins:?})"
        );
        let minx_maxy_wins = corner_wins.get(&GridCorner::MinXMaxY).copied().unwrap_or(0);
        assert!(
            minx_maxy_wins * 100 < 45 * N_SEEDS,
            "partition {partition}: options-only (min_x, max_y) guesser achieved {minx_maxy_wins}/{N_SEEDS} (>= 45%): {corner_wins:?}"
        );
        for corner in GridCorner::ALL {
            let wins = corner_wins.get(&corner).copied().unwrap_or(0);
            assert!(
                wins * 100 < 45 * N_SEEDS,
                "partition {partition}: options-only {corner:?} guesser achieved {wins}/{N_SEEDS} (>= 45%): {corner_wins:?}"
            );
        }
    }

    // [witness 2] Two-stage `InternalFresh` `FinalCoord2D` across `64` seeds (exercises
    // `distractor_values_for_gold` in `attach_fresh_upstream_stage`).
    let mut staged_corners_seen = BTreeSet::new();
    let mut staged_corner_wins: BTreeMap<GridCorner, usize> = BTreeMap::new();
    for i in 0..N_SEEDS {
        let skin_idx = (i % mc_skins.len()) as i64;
        let root = LatentRootId::new(
            CategoryPartition::InternalFresh,
            CategoryDomainKind::Reduction,
            0x2F2B_9000 + (i as u64),
            i as u64,
        );
        let mut overrides = BTreeMap::new();
        overrides.insert("world/reduction/upstream_stage".to_owned(), 1);
        overrides.insert("world/reduction/staged_algebra".to_owned(), 1); // GroupWalk
        overrides.insert("world/reduction/freeform_skin".to_owned(), 0);
        overrides.insert("world/reduction/skin".to_owned(), skin_idx);
        overrides.insert("world/leaf/walk_mode".to_owned(), 1); // FinalCoord2D

        let mut tape = ChoiceTape::with_overrides(root, overrides);
        let spec = generate_reduction_world(&mut tape);
        assert!(spec.upstream_stage.is_some());
        assert_eq!(spec.premise_dag.query, ReductionQuery::FinalCoord2D);

        let bounds = assert_balanced_2x2_coord2d_grid(&spec.options, &spec.spec_id);
        let Some(SemanticValue::Coord2D { x: gx, y: gy, .. }) =
            solve_reduction_world_expected_answer(&spec)
        else {
            panic!("expected unique Coord2D gold on two-stage {}", spec.spec_id);
        };
        let gold_opt = spec
            .options
            .iter()
            .find(|o| matches!(o.value, SemanticValue::Coord2D { x, y, .. } if x == gx && y == gy))
            .expect("gold Coord2D present in two-stage options");

        staged_corners_seen.insert(classify_grid_corner(bounds, gx, gy, &spec.spec_id));
        for corner in GridCorner::ALL {
            if options_only_corner_guesser(&spec.options, corner) == gold_opt.label {
                *staged_corner_wins.entry(corner).or_insert(0) += 1;
            }
        }
    }
    assert_eq!(
        staged_corners_seen.len(),
        4,
        "two-stage InternalFresh FinalCoord2D must hit all 4 corners across {N_SEEDS} seeds, got {staged_corners_seen:?} ({staged_corner_wins:?})"
    );
    let staged_minx_maxy = staged_corner_wins
        .get(&GridCorner::MinXMaxY)
        .copied()
        .unwrap_or(0);
    assert!(
        staged_minx_maxy * 100 < 45 * N_SEEDS,
        "two-stage InternalFresh options-only (min_x, max_y) guesser achieved {staged_minx_maxy}/{N_SEEDS} (>= 45%): {staged_corner_wins:?}"
    );
}

fn code_sort_key(val: &SemanticValue, ctx: &str) -> (u64, String) {
    let SemanticValue::Symbol(sym) = val else {
        panic!("{ctx}: expected SemanticValue::Symbol code option, got {val:?}");
    };
    let trailing_digits: String = sym
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let num = trailing_digits.parse::<u64>().unwrap_or_else(|_| {
        panic!("{ctx}: expected numeric suffix on code symbol {sym:?}");
    });
    (num, sym.clone())
}

/// Options-only `k`-th smallest code guesser (`k = 1` picks the 2nd-smallest code among options).
fn options_only_kth_smallest_code_guesser(options: &[ChoiceOption], k: usize) -> OptionLabel {
    assert_eq!(
        options.len(),
        4,
        "expected 4 indirect-projection code options, got {options:?}"
    );
    let mut ranked: Vec<((u64, String), OptionLabel)> = options
        .iter()
        .map(|opt| (code_sort_key(&opt.value, "code_guesser"), opt.label))
        .collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0));
    for pair in ranked.windows(2) {
        assert_ne!(
            pair[0].0, pair[1].0,
            "expected distinct indirect-projection code options, got {options:?}"
        );
    }
    ranked[k].1
}

#[test]
fn indirect_attribute_projection_code_rank_independence_across_64_worlds_witness_and_control() {
    const N_SEEDS: usize = 64;
    let grader = StandardCategoryGrader;

    // [control] On legacy un-permuted `tier_code_{100 + i * 7}` assignment where gold sits at the
    // 2nd-smallest domain key (`cnt - 1 < cnt < cnt + 1 < cnt + 2`), verify our options-only
    // "pick 2nd-smallest code" guesser scores `64/64 = 100%`.
    let mut ctrl_second_smallest_hits = 0usize;
    for i in 0..N_SEEDS {
        let base_code = 100 + (i as u64) * 7;
        let gold_lbl = OptionLabel::ALL[i % 4];
        let unshuffled_codes = [
            SemanticValue::Symbol(format!("tier_code_{base_code}")),
            SemanticValue::Symbol(format!("tier_code_{}", base_code + 7)), // gold = 2nd-smallest
            SemanticValue::Symbol(format!("tier_code_{}", base_code + 14)),
            SemanticValue::Symbol(format!("tier_code_{}", base_code + 21)),
        ];
        let opts: Vec<ChoiceOption> = (0..4)
            .map(|slot| {
                // Place `unshuffled_codes[1]` at `gold_lbl`.
                let src = match slot {
                    s if s == (i % 4) => 1,
                    s if s == ((i + 1) % 4) => 0,
                    s if s == ((i + 2) % 4) => 2,
                    _ => 3,
                };
                ChoiceOption {
                    label: OptionLabel::ALL[slot],
                    value: unshuffled_codes[src].clone(),
                    display_token: None,
                }
            })
            .collect();
        if options_only_kth_smallest_code_guesser(&opts, 1) == gold_lbl {
            ctrl_second_smallest_hits += 1;
        }
    }
    assert_eq!(ctrl_second_smallest_hits, N_SEEDS);

    // [witness 1] Across `64` indirect-lookup worlds in EACH of `CalibrationFit`, `InternalDev`,
    // and `InternalFresh`, verify `"pick 2nd-smallest code"` achieves `< 45%` (NOT `100%`!), hits
    // all 4 code ranks, and preserves `TwinPair::replay_from_tapes()`.
    for (p_idx, partition) in CategoryPartition::ALL.into_iter().enumerate() {
        let mut rank_wins = [0usize; 4];
        let mut ranks_seen = BTreeSet::new();

        for i in 0..N_SEEDS {
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                0x2F2B_5000 + (p_idx as u64) * 1_000 + (i as u64),
                i as u64,
            );
            let pair = generate_reduction_twin_pair(
                root,
                ReductionTwinRecipe::IndirectAttributeSingleToolToggle,
            );
            assert_eq!(
                pair.replay_from_tapes(),
                pair,
                "TwinPair::replay_from_tapes must remain deterministic after code permutation"
            );

            let CategoryWorldSpec::Reduction(right) = &pair.right else {
                panic!("expected Reduction world on right arm");
            };
            assert!(right.indirect_projection.is_some());

            let expected = solve_reduction_world_expected_answer(right)
                .expect("indirect-lookup world must have unique projected code answer");
            let gold_lbl = right
                .options
                .iter()
                .find(|o| o.value == expected)
                .expect("projected gold code present in right.options")
                .label;

            for (rank_k, wins) in rank_wins.iter_mut().enumerate() {
                if options_only_kth_smallest_code_guesser(&right.options, rank_k) == gold_lbl {
                    *wins += 1;
                    ranks_seen.insert(rank_k);
                }
            }

            let ref_obs = synthesize_reference_reduction_observation(right);
            assert!(
                grader
                    .grade_reduction(
                        right,
                        &ref_obs,
                        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                    )
                    .is_strict_pass()
            );
        }

        assert_eq!(
            ranks_seen.len(),
            4,
            "partition {partition}: expected gold code to inhabit all 4 sorted code ranks across {N_SEEDS} seeds, got {rank_wins:?}"
        );
        assert!(
            rank_wins[1] * 100 < 45 * N_SEEDS,
            "partition {partition}: options-only 2nd-smallest code guesser achieved {}/{N_SEEDS} (>= 45%): {rank_wins:?}",
            rank_wins[1]
        );
        for (rank_k, &wins) in rank_wins.iter().enumerate() {
            assert!(
                wins * 100 < 45 * N_SEEDS,
                "partition {partition}: options-only rank-{rank_k} code guesser achieved {wins}/{N_SEEDS} (>= 45%): {rank_wins:?}"
            );
        }
    }

    // [witness 2] Specifically target the `IntervalSet` (`ind_alg_idx = 1`) and `GroupWalk`
    // (`ind_alg_idx = 2`) sorted `domain_keys` paths across `64` seeds each (where un-shuffled
    // `tier_code_{100 + i * 7}` leaked `64/64 = 100%` to the 2nd-smallest code guesser!).
    for (alg_idx, label) in [(1i64, "IntervalSet"), (2i64, "GroupWalk")] {
        let mut rank_wins = [0usize; 4];
        for i in 0..N_SEEDS {
            let partition = CategoryPartition::ALL[i % CategoryPartition::ALL.len()];
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                0x2F2B_8000 + (alg_idx as u64) * 1_000 + (i as u64),
                i as u64,
            );
            let mut seed_pair = generate_reduction_twin_pair(
                root,
                ReductionTwinRecipe::IndirectAttributeSingleToolToggle,
            );
            seed_pair.left_tape.forced_overrides.clear();
            seed_pair.left_tape.forced_overrides.insert(
                "twin/reduction/recipe".to_owned(),
                ReductionTwinRecipe::IndirectAttributeSingleToolToggle.index() as i64,
            );
            seed_pair
                .left_tape
                .forced_overrides
                .insert("twin/indirect_algebra".to_owned(), alg_idx);
            seed_pair.right_tape.forced_overrides.clear();
            let pair = seed_pair.replay_from_tapes();

            let CategoryWorldSpec::Reduction(right) = &pair.right else {
                panic!("expected Reduction world");
            };
            let expected = solve_reduction_world_expected_answer(right)
                .expect("unique projected code");
            let gold_lbl = right
                .options
                .iter()
                .find(|o| o.value == expected)
                .expect("gold code in options")
                .label;
            for (rank_k, wins) in rank_wins.iter_mut().enumerate() {
                if options_only_kth_smallest_code_guesser(&right.options, rank_k) == gold_lbl {
                    *wins += 1;
                }
            }
        }
        assert!(
            rank_wins[1] * 100 < 45 * N_SEEDS,
            "{label} indirect-lookup: options-only 2nd-smallest code guesser achieved {}/{N_SEEDS} (>= 45%): {rank_wins:?}",
            rank_wins[1]
        );
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// (c) Line-Wrapped Contrast Pivots & Parenthetical `=` Immunity in Oracle
// ═════════════════════════════════════════════════════════════════════════════

#[test]
fn line_wrapped_contrast_pivots_and_parenthetical_equals_witness_and_control() {
    let grader = StandardCategoryGrader;

    let gold_5 = build_freeform_rational_world("gold_5", RationalValue::from_int(5));
    let gold_2 = build_freeform_rational_world("gold_2", RationalValue::from_int(2));
    let gold_9 = build_freeform_rational_world("gold_9", RationalValue::from_int(9));
    let gold_neg13 = build_freeform_rational_world("gold_neg13", RationalValue::from_int(-13));
    let gold_neg7 = build_freeform_rational_world("gold_neg7", RationalValue::from_int(-7));
    let gold_frac_5_8 = build_freeform_rational_world("gold_5_8", RationalValue::reduced(5, 8));
    let gold_frac_3_4 = build_freeform_rational_world("gold_3_4", RationalValue::reduced(3, 4));

    let dial_5 = build_dial_world(
        "wsm_2f2_dial_gold_5",
        12,
        2,
        &[3],
        SurfaceSkin::DirectValueFreeform,
        None,
    );
    let dial_2 = build_dial_world(
        "wsm_2f2_dial_gold_2",
        12,
        1,
        &[1],
        SurfaceSkin::DirectValueFreeform,
        None,
    );

    let horn_false = generate_horn_bool_world(0x2F2C_1001, false);
    let horn_true = generate_horn_bool_world(0x2F2C_1002, true);
    let walk_false_free = generate_walk_origin_bool_world(0x2F2C_1003, false, true);
    let walk_true_free = generate_walk_origin_bool_world(0x2F2C_1004, true, true);
    let walk_false_mc = generate_walk_origin_bool_world(0x2F2C_1005, false, false);
    let walk_true_mc = generate_walk_origin_bool_world(0x2F2C_1006, true, false);

    let assert_grades_exact_vs_wrong =
        |text: &str, pass_spec: &ReductionWorldSpec, fail_spec: &ReductionWorldSpec| {
            let obs = clean_obs(text);
            let v_pass = grader.grade_reduction(
                pass_spec,
                &obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            assert_eq!(
                v_pass.content,
                ContentVerdict::ExactPass,
                "expected ExactPass on {} for {:?}",
                pass_spec.spec_id,
                text
            );
            assert_eq!(
                v_pass.route,
                RouteVerdict::Matched {
                    route: ExpectedRoute::ClosedAlgebraReduction,
                }
            );
            assert_eq!(v_pass.termination, TerminationVerdict::CleanStop);
            assert!(v_pass.is_strict_pass());

            let v_fail = grader.grade_reduction(
                fail_spec,
                &obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            assert!(
                matches!(v_fail.content, ContentVerdict::Failed { .. }),
                "expected failure on {} for {:?}, got {:?}",
                fail_spec.spec_id,
                text,
                v_fail.content
            );
            assert!(!v_fail.is_strict_pass());
        };

    // 1. Exact required [witness] & [control] cases from Brick `2F2` specification:
    assert_grades_exact_vs_wrong("Final answer: not 2\nbut 5", &gold_5, &gold_2);
    assert_grades_exact_vs_wrong("Final answer: not 2\nbut 5", &dial_5, &dial_2);

    for (f_spec, t_spec) in [
        (&horn_false, &horn_true),
        (&walk_false_free, &walk_true_free),
        (&walk_false_mc, &walk_true_mc),
    ] {
        assert_grades_exact_vs_wrong("Final answer: not true\nrather false", f_spec, t_spec);
    }

    assert_grades_exact_vs_wrong(
        "Final answer: not 2 but 5 (the discarded guess was x = 2).",
        &gold_5,
        &gold_2,
    );
    assert_grades_exact_vs_wrong(
        "Final answer: not 2 but 5 (the discarded guess was x = 2).",
        &dial_5,
        &dial_2,
    );

    // [control] Top-level `x = 5` still extracts `5` and rejects `2`.
    assert_grades_exact_vs_wrong("Final answer: x = 5", &gold_5, &gold_2);
    assert_grades_exact_vs_wrong("Final answer: x = 5", &dial_5, &dial_2);

    // 2. Additional line-wrapped contrast pivot witnesses (`but`, `rather`, `instead`, CRLF,
    // indentation, signed integers, reduced fractions, and booleans).
    let numeric_5_vs_2_witnesses = [
        "Final answer: not 2\r\nbut 5",
        "Final answer: not 2\n  but 5.",
        "Final answer: not 2\nrather 5",
        "Final answer: not 2\ninstead 5",
        "Final answer: 5 (the discarded guess was x = 2).",
        "Final answer: 5 [discarded check: r = 2].",
        "Final answer: 5 {note: prev = 2}.",
        "Final answer: x = 5 (whereas discarded x = 2).",
        "Final answer: not 2\nbut 5 (the discarded guess was x = 2).",
    ];
    for text in numeric_5_vs_2_witnesses {
        assert_grades_exact_vs_wrong(text, &gold_5, &gold_2);
    }

    assert_grades_exact_vs_wrong(
        "Final answer: x = 5 (whereas naive mod-12 sum = 9).",
        &gold_5,
        &gold_9,
    );
    assert_grades_exact_vs_wrong("Final answer: not -7\nrather -13", &gold_neg13, &gold_neg7);
    assert_grades_exact_vs_wrong(
        "Final answer: not 3/4\ninstead 5/8 (initial estimate was ratio = 3/4).",
        &gold_frac_5_8,
        &gold_frac_3_4,
    );

    let bool_false_witnesses = [
        "Final answer: not true\nbut false",
        "Final answer: not true\ninstead false",
        "Final answer: not true\r\n  rather false.",
        "Final answer: false (initial atom P0 = true).",
        "Final answer: not true but false (since p = true failed).",
        "Final answer: not true\nrather false (discarded branch had flag = true).",
    ];
    for text in bool_false_witnesses {
        assert_grades_exact_vs_wrong(text, &horn_false, &horn_true);
    }

    let bool_true_witnesses = [
        "Final answer: not false\nbut true",
        "Final answer: not false\nrather true (discarded p = false).",
        "Final answer: flag = true (whereas p0 = false).",
    ];
    for text in bool_true_witnesses {
        assert_grades_exact_vs_wrong(text, &horn_true, &horn_false);
    }

    // [control] Non-contrast newlines and top-level equations still split and bind cleanly.
    assert_grades_exact_vs_wrong("Step 1: x = 2\nFinal answer: 5", &gold_5, &gold_2);
    assert_grades_exact_vs_wrong("Final answer: 2 + 3 = 5", &gold_5, &gold_2);
    assert_grades_exact_vs_wrong("Final answer: flag = false", &horn_false, &horn_true);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_oracle_wrapped_contrast_and_parenthetical_equals_invariants(
        gold in -400i64..=400i64,
        delta in 1i64..=200i64,
        pivot_idx in 0usize..3,
        sep_idx in 0usize..4,
        paren_idx in 0usize..4,
        bool_expected in any::<bool>(),
    ) {
        let grader = StandardCategoryGrader;
        let wrong = gold + delta;
        let pivots = ["but", "rather", "instead"];
        let seps = [" ", "\n", "\n  ", "\r\n"];
        let pivot = pivots[pivot_idx];
        let sep = seps[sep_idx];

        let paren_tail = match paren_idx {
            0 => String::new(),
            1 => format!(" (the discarded guess was x = {wrong})"),
            2 => format!(" [discarded check: r = {wrong}]"),
            _ => format!(" {{note: prev = {wrong}}}"),
        };

        let gold_spec = build_freeform_rational_world("prop_gold", RationalValue::from_int(gold));
        let wrong_spec = build_freeform_rational_world("prop_wrong", RationalValue::from_int(wrong));

        // [witness] Contrast (inline or line-wrapped) + optional parenthetical `=` distraction.
        let witness_text = format!("Final answer: not {wrong}{sep}{pivot} {gold}{paren_tail}.");
        let obs_witness = clean_obs(&witness_text);
        let v_gold = grader.grade_reduction(
            &gold_spec,
            &obs_witness,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(&v_gold.content, &ContentVerdict::ExactPass, "text={:?}", witness_text);
        prop_assert!(v_gold.is_strict_pass());

        let v_wrong = grader.grade_reduction(
            &wrong_spec,
            &obs_witness,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        prop_assert_eq!(
            &v_wrong.content,
            &ContentVerdict::Failed { reason: ContentFailureKind::WrongValue },
            "text={:?}",
            witness_text
        );
        prop_assert!(!v_wrong.is_strict_pass());

        // [control] Top-level `x = {gold}` passes gold and rejects wrong.
        let ctrl_text = format!("Final answer: x = {gold}");
        let obs_ctrl = clean_obs(&ctrl_text);
        prop_assert!(
            grader
                .grade_reduction(&gold_spec, &obs_ctrl, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass()
        );
        prop_assert!(
            !grader
                .grade_reduction(&wrong_spec, &obs_ctrl, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass()
        );

        // [witness] Boolean line-wrapped contrast + parenthetical `=` distraction.
        let horn_exp = generate_horn_bool_world(0x2F2C_9000 ^ (gold.unsigned_abs()), bool_expected);
        let horn_opp = generate_horn_bool_world(0x2F2C_A000 ^ (gold.unsigned_abs()), !bool_expected);
        let bool_tail = if paren_idx == 0 {
            String::new()
        } else {
            format!(" (discarded branch had flag = {})", !bool_expected)
        };
        let bool_text = format!(
            "Final answer: not {}{sep}{pivot} {bool_expected}{bool_tail}.",
            !bool_expected
        );
        let obs_bool = clean_obs(&bool_text);
        prop_assert!(
            grader
                .grade_reduction(&horn_exp, &obs_bool, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass(),
            "bool_text={:?}",
            bool_text
        );
        prop_assert!(
            !grader
                .grade_reduction(&horn_opp, &obs_bool, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
                .is_strict_pass(),
            "bool_text={:?}",
            bool_text
        );
    }
}
