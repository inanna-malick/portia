use super::*;
use crate::category::{
    synthesize_reference_reduction_observation, CategoryDomainKind, CategoryGrader,
    CategoryWorldSpec, ContentVerdict, PremiseRule, StandardCategoryGrader, ToolCreditPolicy,
};
use proptest::prelude::*;

fn example(
    partition: CategoryPartition,
    domain: Domain,
    language: Language,
    dag: ComputationDag,
    framing: Framing,
) -> QuantitativeSeed {
    QuantitativeSeed {
        root: LatentRootId::new(partition, CategoryDomainKind::Reduction, 537, 2),
        domain,
        language,
        dag,
        framing,
        skin: NarrativeSkin::Ledger,
        extreme: false,
        debit_first: false,
        distractor: false,
        scaled: false,
    }
}

fn independent_answer(seed: &QuantitativeSeed) -> i64 {
    let (n, _) = seed.operands();
    match seed.dag {
        ComputationDag::Accumulation => n.opening + n.credit - n.debit + n.extra,
        ComputationDag::TwoBranchDifference => {
            n.credit * n.inbound_count - n.debit * n.outbound_count
        }
        ComputationDag::SignedLedger => n.opening - n.debit + n.credit,
        ComputationDag::RateScaling => n.credit * n.inbound_count / 100 - n.debit,
        ComputationDag::EqualLot => {
            let numerator = n.credit * n.inbound_count - n.debit;
            assert_eq!(numerator % n.divisor, 0);
            numerator / n.divisor
        }
        ComputationDag::Retention => {
            let numerator = (n.credit - n.debit) * n.percent;
            assert_eq!(numerator % 100, 0);
            numerator / 100
        }
    }
}

fn check_endpoint(seed: &QuantitativeSeed, world: &CategoryWorldSpec) {
    let CategoryWorldSpec::Reduction(w) = world else {
        panic!("quantitative seed produced discourse")
    };
    w.premise_dag.verify_structure().unwrap();
    let witness = seed.evidence().unwrap();
    assert_eq!(witness.exact_result.den, 1);
    assert_eq!(
        witness.exact_result.num,
        i128::from(independent_answer(seed))
    );
    assert_eq!(witness.first_balance < 0, seed.debit_first);
    assert_eq!(witness.distractor_identifier.is_some(), seed.distractor);
    assert_eq!(
        w.premise_dag.distractors.len(),
        usize::from(seed.distractor)
    );
    assert_eq!(
        witness.result_unit,
        crate::category::QuantityUnit::Quantitative {
            domain: seed.domain,
            scale: UnitScale::Native
        }
    );
    let ops = w
        .premise_dag
        .nodes
        .iter()
        .filter(|node| matches!(node.rule, PremiseRule::RationalBinaryOp { .. }))
        .count();
    assert!((2..=5).contains(&ops), "{seed:?}: {ops} arithmetic steps");
    let mut observation = synthesize_reference_reduction_observation(w);
    let grader = StandardCategoryGrader;
    let grade = |obs: &crate::category::ModelObservation| {
        grader
            .grade_reduction(w, obs, ToolCreditPolicy::default())
            .content
    };
    assert_eq!(grade(&observation), ContentVerdict::ExactPass);
    observation.response_text = format!("The answer is {}.", independent_answer(seed) + 1);
    assert_ne!(grade(&observation), ContentVerdict::ExactPass);
}

#[test]
fn every_partition_domain_language_framing_dag_family_cell_is_inhabited_and_exact() {
    let mut cells = 0;
    for partition in CategoryPartition::ALL {
        for &domain in Domain::inventory(partition) {
            for language in Language::ALL {
                for dag in ComputationDag::ALL {
                    for (framing, skin) in Framing::ALL.into_iter()
                        .flat_map(|frame| NarrativeSkin::ALL.map(|skin| (frame, skin)))
                    {
                        for family in QuantitativeTwinFamily::ALL {
                            let seed = QuantitativeSeed {
                                skin,
                                ..example(partition, domain, language, dag, framing)
                            };
                            let (pair, rendered) = seed.twin(family).unwrap();
                            assert_ne!(rendered.left.user_prompt, rendered.right.user_prompt);
                            let left = QuantitativeSeed::from_tape(&pair.left_tape).unwrap();
                            let right = QuantitativeSeed::from_tape(&pair.right_tape).unwrap();
                            assert_eq!(left, seed);
                            assert_eq!(right.lower_covers().len(), 1);
                            assert_eq!(right.lower_covers()[0].1, left);
                            check_endpoint(&left, &pair.left);
                            check_endpoint(&right, &pair.right);
                            let lhs = left.evidence().unwrap();
                            let rhs = right.evidence().unwrap();
                            match family {
                                QuantitativeTwinFamily::MagnitudeFlinch => {
                                    let (a, _) = left.operands();
                                    let (b, _) = right.operands();
                                    assert_ne!(a.credit == b.credit, a.debit == b.debit);
                                    assert!(b.credit.max(b.debit) >= 100_000);
                                    assert!(a.credit.max(a.debit) < 150);
                                    assert_ne!(lhs.exact_result, rhs.exact_result);
                                }
                                QuantitativeTwinFamily::ClauseOrderAndSign => {
                                    assert!(lhs.first_balance > 0 && rhs.first_balance < 0);
                                    assert_eq!(lhs.exact_result, rhs.exact_result);
                                }
                                QuantitativeTwinFamily::RelevantDistractor
                                | QuantitativeTwinFamily::UnitScale => {
                                    assert_eq!(lhs.exact_result, rhs.exact_result);
                                }
                            }
                            cells += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(cells, 6_912);
}

#[test]
fn magnitude_intervention_produces_both_signed_extremes_in_each_domain_dag_and_language() {
    for partition in CategoryPartition::ALL {
        for &domain in Domain::inventory(partition) {
            for dag in ComputationDag::ALL {
                for language in Language::ALL {
                    let mut seed = example(partition, domain, language, dag, Framing::Report);
                    seed.extreme = true;
                    let mut signs = Vec::new();
                    for index in [0, 4] {
                        seed.root.root_index = index;
                        let (n, _) = seed.operands();
                        let answer = seed.evidence().unwrap().exact_result.num;
                        assert_eq!(answer > 0, n.credit > n.debit);
                        assert!(answer.abs() >= 20_000);
                        signs.push(answer.signum());
                    }
                    assert_ne!(signs[0], signs[1], "{seed:?}");
                }
            }
        }
    }
}

#[test]
fn a_domain_cannot_be_rendered_under_another_partition() {
    for partition in CategoryPartition::ALL {
        for other in CategoryPartition::ALL.into_iter().filter(|p| *p != partition) {
            for &domain in Domain::inventory(other) {
                let seed = example(partition, domain, Language::De, ComputationDag::SignedLedger, Framing::Question);
                assert!(matches!(seed.instantiate(), Err(QuantitativeError::DomainMismatch(_))));
            }
        }
    }
}

#[test]
fn fresh_entity_slugs_units_and_factors_are_disjoint() {
    use std::collections::BTreeSet;
    let labels = |domain: Domain| domain.entity_slugs().into_iter().chain([
        domain.symbol(UnitScale::Native), domain.symbol(UnitScale::Subdivision),
    ]);
    let prior = Domain::FIT.into_iter().chain(Domain::DEV);
    let mut names: BTreeSet<_> = prior.clone().flat_map(labels).collect();
    let mut factors: BTreeSet<_> = prior.map(Domain::conversion_factor).collect();
    for domain in Domain::FRESH {
        for label in labels(domain) {
            assert!(names.insert(label), "duplicate quantitative label {label:?}");
        }
        assert!(factors.insert(domain.conversion_factor()), "duplicate conversion factor for {domain:?}");
    }
}

#[test]
fn fresh_twins_are_evaluable_but_excluded_from_acquisition_and_bank_exports() {
    use crate::category::{CategoryScenarioBankJson, CATEGORY_BANK_SCHEMA_VERSION};
    use portia_core::domain::epistemic::CognitiveHabit;
    let partition = CategoryPartition::InternalFresh;
    for domain in Domain::FRESH {
        let seed = example(partition, domain, Language::En, ComputationDag::Accumulation, Framing::Report);
        let (pair, prompts) = seed.twin(QuantitativeTwinFamily::UnitScale).unwrap();
        assert_eq!(replay_quantitative_twin(&pair).unwrap(), prompts);
        for (habit, _) in CognitiveHabit::PRECOMMITMENT {
            assert!(matches!(seed.matched_habit_world(habit), Err(QuantitativeError::FreshAcquisitionForbidden)));
        }
        let bank = CategoryScenarioBankJson {
            schema_version: CATEGORY_BANK_SCHEMA_VERSION.to_owned(),
            partition,
            seed: seed.root.root_seed,
            worlds: vec![(pair.left.clone(), pair.left_tape.clone())],
            twins: vec![pair],
        };
        bank.validate_partition_bank().unwrap();
        assert!(bank.validate_fit_bank().is_err());
        assert!(bank.validate_for_dev_eval_export().is_err());
        let mut relabeled = bank.clone();
        relabeled.partition = CategoryPartition::CalibrationFit;
        relabeled.twins.clear();
        let (CategoryWorldSpec::Reduction(world), tape) = &mut relabeled.worlds[0] else {
            unreachable!()
        };
        world.root_id.partition = relabeled.partition;
        tape.root_id.partition = relabeled.partition;
        assert!(relabeled.validate_fit_bank().is_err());
        assert!(CategoryScenarioBankJson { partition: CategoryPartition::CalibrationFit, ..bank }.validate_fit_bank().is_err());
    }
}

proptest! {
    #[test]
    fn replay_after_json_and_reject_changed_evidence(root_seed in any::<u64>(), index in 0u64..1_000, mixed in any::<bool>(), partition in prop::sample::select(CategoryPartition::ALL.to_vec())) {
        let root=LatentRootId::new(partition,CategoryDomainKind::Reduction,root_seed,index);
        let band=if mixed {MagnitudeProfile::Mixed} else {MagnitudeProfile::GsmHard};
        let (pair,rendered)=generate_quantitative_twin(root,index as usize,band).unwrap();
        let mut persisted:crate::category::TwinPair=serde_json::from_slice(&serde_json::to_vec(&pair).unwrap()).unwrap();
        prop_assert_eq!(replay_quantitative_twin(&persisted).unwrap(),rendered);
        prop_assert_eq!(persisted.replay_from_tapes(),pair);
        let left=QuantitativeSeed::from_tape(&persisted.left_tape).unwrap();
        let right=QuantitativeSeed::from_tape(&persisted.right_tape).unwrap();
        check_endpoint(&left,&persisted.left);check_endpoint(&right,&persisted.right);
        persisted.right_tape= persisted.left_tape.clone();
        prop_assert!(replay_quantitative_twin(&persisted).is_err());
    }
}

#[test]
fn each_language_and_framing_has_the_same_native_problem_and_held_coordinates() {
    for partition in CategoryPartition::ALL {
        for &domain in Domain::inventory(partition) {
            for dag in ComputationDag::ALL {
                let mut baseline = example(partition, domain, Language::En, dag, Framing::Report);
                baseline.distractor = true;
                let (CategoryWorldSpec::Reduction(base), base_prompt) =
                    baseline.instantiate().unwrap()
                else {
                    unreachable!()
                };
                for language in Language::ALL {
                    for (framing, skin) in Framing::ALL.into_iter().flat_map(|framing| NarrativeSkin::ALL.map(|skin| (framing, skin))) {
                        let localized = QuantitativeSeed {
                            language,
                            framing,
                            skin,
                            ..baseline.clone()
                        };
                        let (CategoryWorldSpec::Reduction(world), prompt) =
                            localized.instantiate().unwrap()
                        else {
                            unreachable!()
                        };
                        assert_eq!(world.entities, base.entities);
                        assert_eq!(QuantitativeSeed::from_tape(&localized.to_tape().unwrap()).unwrap(), localized);
                        assert_eq!(world.certificate, base.certificate);
                        assert_eq!(world.premise_dag, base.premise_dag);
                        assert_eq!(
                            prompt.user_prompt == base_prompt.user_prompt,
                            language == Language::En && framing == Framing::Report && skin == NarrativeSkin::Ledger
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn shrink_and_projection_keep_replayable_native_evidence() {
    for partition in CategoryPartition::ALL {
        for &domain in Domain::inventory(partition) {
            let seed = example(partition, domain, Language::Ja, ComputationDag::EqualLot, Framing::Question);
            check_shrunk_evidence(seed);
        }
    }
}

fn check_shrunk_evidence(mut seed: QuantitativeSeed) {
    use crate::category::{shrink_category_twin, ShrinkBudget, TwinTargetSide};
    use portia_core::domain::epistemic::{
        BoundaryGrade, BoundaryShrinkSource, CognitiveHabit, EpistemicEvidence,
    };
    seed.extreme = true;
    seed.debit_first = true;
    seed.scaled = true;
    seed.distractor = true;
    let (pair, _) = seed.twin(QuantitativeTwinFamily::MagnitudeFlinch).unwrap();
    assert_eq!(pair.target_side(), Some(TwinTargetSide::Right));
    let report = shrink_category_twin(
        pair,
        &crate::category::PrimaryCategoryRenderer,
        ShrinkBudget::default(),
        |pair, prompts| {
            assert_eq!(replay_quantitative_twin(pair).unwrap(), *prompts);
            true
        },
    );
    assert!(report.locally_minimal_1step);
    let minimized = QuantitativeSeed::from_tape(&report.minimized.right_tape).unwrap();
    assert_eq!(minimized.root, seed.root);
    assert_eq!(minimized.domain, seed.domain);
    assert!(
        minimized.extreme && !minimized.debit_first && !minimized.scaled && !minimized.distractor
    );
    let found = seed
        .mine_boundary(seed.clone(), |candidate| {
            let witness = candidate.evidence()?;
            Ok::<_, QuantitativeError>(if candidate.distractor {
                BoundaryGrade::Fail(witness)
            } else {
                BoundaryGrade::Pass(witness)
            })
        }, |fail, pass| fail != pass)
        .unwrap()
        .unwrap();
    assert_eq!(
        found.flipped_axis,
        QuantitativeTwinFamily::RelevantDistractor
    );
    assert_eq!(
        found.pass.evidence.exact_result,
        found.fail.evidence.exact_result
    );
    assert!(found
        .fail
        .evidence
        .epistemic_reading()
        .habits
        .contains(&CognitiveHabit::IsolateDistractors));
    assert!(!found
        .pass
        .evidence
        .epistemic_reading()
        .habits
        .contains(&CognitiveHabit::IsolateDistractors));
}

#[test]
fn target_boundary_requires_the_authored_grade_flip_after_nuisance_removal() {
    use portia_core::domain::epistemic::BoundaryGrade;
    use QuantitativeTwinFamily::{RelevantDistractor, UnitScale};
    let mut seed = example(CategoryPartition::CalibrationFit, Domain::WarehouseAndFreight,
        Language::De, ComputationDag::RateScaling, Framing::Question);
    seed.extreme = true;
    seed.distractor = true;
    seed.scaled = true;
    let mine = |family, fails: fn(&QuantitativeSeed) -> bool| {
        QuantitativeFamilyBoundary::new(family).mine(seed.clone(), |s| {
            Ok::<_, ()>(if fails(s) { BoundaryGrade::Fail(s.clone()) } else { BoundaryGrade::Pass(s.clone()) })
        }, |fail, pass| fail != pass).unwrap()
    };
    let edge = mine(UnitScale, |s| s.scaled).unwrap();
    assert_eq!(edge.flipped_axis, UnitScale);
    assert!(!edge.fail.seed.extreme && !edge.fail.seed.distractor && edge.fail.seed.scaled);
    assert!(!edge.pass.seed.scaled);
    assert!(mine(UnitScale, |s| s.distractor).is_none());
    assert!(mine(UnitScale, |s| s.scaled && s.extreme).is_none());
    let distractor = mine(RelevantDistractor, |s| s.distractor).unwrap();
    assert!(distractor.fail.seed.distractor && !distractor.pass.seed.distractor);
    assert!(distractor.fail.seed.scaled && !distractor.fail.seed.extreme);
}

#[test]
fn precommitment_controls_require_the_native_certificate_in_the_same_family() {
    use crate::category::{
        synthesize_reference_reduction_observation, CategoryGrader, StandardCategoryGrader,
        ToolCreditPolicy,
    };
    use portia_core::domain::epistemic::CognitiveHabit;
    let mut covered = std::collections::BTreeSet::new();
    for partition in [
        CategoryPartition::CalibrationFit,
        CategoryPartition::InternalDev,
    ] {
        for index in 0..8 {
            let root = LatentRootId::new(
                partition,
                crate::category::CategoryDomainKind::Reduction,
                94,
                index,
            );
            let (world, _) =
                generate_quantitative_twin(root, index as usize, MagnitudeProfile::Mixed).unwrap();
            let seed = QuantitativeSeed::from_tape(&world.left_tape).unwrap();
            assert!(seed
                .matched_habit_world(CognitiveHabit::VerifyAfterMutation)
                .unwrap()
                .is_none());
            for (habit, _) in CognitiveHabit::PRECOMMITMENT {
                let Some(pair) = seed.matched_habit_world(habit).unwrap() else {
                    continue;
                };
                assert!(pair.positive.reading.habits.contains(&habit));
                assert!(!pair.control.reading.habits.contains(&habit));
                let (CategoryWorldSpec::Reduction(pos), CategoryWorldSpec::Reduction(neg)) =
                    (&pair.positive.world, &pair.control.world)
                else {
                    unreachable!()
                };
                assert_eq!(pos.algebra, neg.algebra);
                let reference = synthesize_reference_reduction_observation(pos);
                let control = synthesize_reference_reduction_observation(neg);
                let grade = |endpoint, answer| {
                    StandardCategoryGrader.grade_world(
                        endpoint,
                        answer,
                        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                    )
                };
                assert!(grade(&pair.positive.world, &reference).is_strict_pass());
                assert!(grade(&pair.control.world, &control).is_strict_pass());
                if matches!(
                    habit,
                    CognitiveHabit::CollaborateWhenUnderdetermined
                        | CognitiveHabit::HoldOnHardBlocker
                ) {
                    assert!(
                        !grade(&pair.control.world, &reference).is_strict_pass(),
                        "a fake blocker passed its determinate twin"
                    );
                }
                covered.insert((partition, habit));
            }
        }
        for (habit, _) in CognitiveHabit::PRECOMMITMENT {
            assert!(covered.contains(&(partition, habit)));
        }
    }
}
