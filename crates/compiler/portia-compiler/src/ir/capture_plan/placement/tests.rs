use super::*;
use crate::ir::{Locus, OrganRole, StageBand};
use crate::numerics::sod::ChordalAngleRad;
use crate::wire::placement::{
    ConsecutiveStep, MotorContrast, PhysicalPlacementMeasurement, PlacementCohort, PlacementCohorts, PlacementMeasurementSource,
    PlacementObservation, SensorContrast,
};
use portia_core::{LayerHookPoint, LayerIndex};
use proptest::prelude::*;

pub(crate) fn measured(
    c: &Circuit,
    topology: RecurrentLoopTopology,
    capacity: usize,
    value: impl Fn(&PlacementProbe) -> f64,
) -> PlacementMeasurements {
    let p = c
        .placement_measurement_requests(topology, capacity, None)
        .unwrap();
    let source = PlacementMeasurementSource {
        checkpoint_revision: "test-checkpoint".into(),
        hook: LayerHookPoint::PreMlpNormalized,
        cohorts: PlacementCohorts::Shared(PlacementCohort {
            registration_sha256: "a".repeat(64),
            worlds_sha256: "b".repeat(64),
            fit_worlds: vec!["fit".into()],
            guard_worlds: vec!["guard".into()],
        }),
    };
    let observations = p
        .probes
        .into_iter()
        .map(|probe| {
            let fit = value(&probe);
            let folds = [("fit".to_string(), fit), ("guard".into(), -fit)];
            let measurement = match probe.role {
                OrganRole::Readability => PhysicalPlacementMeasurement::Readability {
                    readout_sha256: "d".repeat(64),
                    worlds: folds
                        .into_iter()
                        .map(|(id, v)| {
                            (
                                id,
                                SensorContrast {
                                    positive_projection: v,
                                    negative_projection: 0.,
                                },
                            )
                        })
                        .collect(),
                },
                OrganRole::ActuatorTransmission => {
                    PhysicalPlacementMeasurement::ActuatorTransmission {
                        readout_sha256: "e".repeat(64),
                        motor_executable_sha256: "f".repeat(64),
                        angle_rad: 4.0_f64.to_radians(),
                        promote_token: 3,
                        suppress_token: 1,
                        worlds: folds
                            .into_iter()
                            .map(|(id, v)| {
                                (
                                    id,
                                    MotorContrast {
                                        stock_margin: 2.,
                                        turn_margin: 2. + v,
                                        sham_margin: 2.,
                                    },
                                )
                            })
                            .collect(),
                    }
                }
            };
            let upstream_executable_sha256 =
                (!probe.predecessor_groups.is_empty()).then(|| "c".repeat(64));
            PlacementObservation {
                probe,
                upstream_executable_sha256,
                measurement,
            }
        })
        .collect();
    PlacementMeasurements {
        source,
        topology,
        observations,
        guarded_readability: false,
    }
}

#[test]
fn rejected_early_sensor_needs_no_actuator_measurement_and_cannot_win() {
    let t = RecurrentLoopTopology::feed_forward(4);
    let c = wire("reader", guided(t, 0, 1, OrganRole::Readability))
        .then(wire("motor", guided(t, 2, 3, OrganRole::ActuatorTransmission)));
    let plan = c.placement_measurement_requests(t, 4, None).unwrap();
    assert_eq!(plan.feasible.len(), 4);
    let rejected: BTreeSet<_> = plan.feasible.iter().filter(|a| a.sites[0].layer.get() == 0)
        .map(|a| plan.probes[a.probes[1].unwrap()].clone()).collect();
    let mut study = measured(&c, t, 4, |p| if p.rule == "reader" && p.site.layer.get() == 0 { 100. } else { 2. });
    study.guarded_readability = true;
    study.observations.retain(|o| !rejected.contains(&o.probe));
    for o in &mut study.observations {
        if o.probe.rule == "reader" && o.probe.site.layer.get() == 1 {
            let PhysicalPlacementMeasurement::Readability { worlds, .. } = &mut o.measurement else { unreachable!() };
            worlds.get_mut("guard").unwrap().positive_projection = 1.;
        }
    }
    let (_, receipt) = c.place_with_resources(&study, 4, None).unwrap();
    assert_eq!(receipt.feasible.len(), 2);
    assert_eq!(receipt.leaves[0].chosen.layer.get(), 1);
    assert_eq!(receipt.leaves[1].chosen.layer.get(), 2);
    assert_eq!(receipt.measurements.observations.len(), 4);
    c.verify_placement(&receipt, 4, None).unwrap();

    let mut removed = study.clone();
    removed.observations.retain(|o| o.probe.rule != "reader" || o.probe.site.layer.get() != 0);
    assert!(c.place_with_resources(&removed, 4, None).is_err(), "unmeasured is not Guard-rejected");
    let mut neither = study.clone();
    neither.observations.iter_mut().find(|o| o.probe.rule == "reader" && o.probe.site.layer.get() == 1)
        .unwrap().measurement = PhysicalPlacementMeasurement::DegenerateReadability;
    assert!(c.place_with_resources(&neither, 4, None).unwrap_err().to_string().contains("no guard-valid placement remains"));
    let mut changed = receipt;
    let guard = changed.measurements.observations.iter_mut().find(|o| o.probe.rule == "reader" && o.probe.site.layer.get() == 0).unwrap();
    let PhysicalPlacementMeasurement::Readability { worlds, .. } = &mut guard.measurement else { unreachable!() };
    worlds.get_mut("guard").unwrap().positive_projection = 1.;
    assert!(c.verify_placement(&changed, 4, None).is_err());
}

fn guided(t: RecurrentLoopTopology, lo: usize, hi: usize, role: OrganRole) -> StagePlacement {
    StagePlacement::ProfileGuided {
        role,
        constraint: StageBand::new(t, VisitStepIndex::new(lo), VisitStepIndex::new(hi)).unwrap(),
    }
}
fn wire(name: &str, site: StagePlacement) -> Circuit {
    Circuit::wire(
        WireLeaf::new(
            Locus::new().into(),
            Organ::ResidualRotation {
                layer: LayerIndex::new(0),
                target_dir: vec![1.],
                angle: ChordalAngleRad::new(0.2),
            },
        )
        .with_name(name)
        .with_placement(site),
    )
}

#[test]
fn crossed_sensor_motor_optima_and_guard_are_independent() {
    let t = RecurrentLoopTopology::feed_forward(3);
    let c = wire("r", guided(t, 0, 2, OrganRole::Readability))
        & wire("t", guided(t, 0, 2, OrganRole::ActuatorTransmission));
    let m = measured(&c, t, 4, |p| match p.role {
        OrganRole::Readability => [3., 2., 1.][p.site.layer.get()],
        OrganRole::ActuatorTransmission => [1., 2., 8.][p.site.layer.get()],
    });
    let (_, r) = c.place_with_resources(&m, 4, None).unwrap();
    assert_eq!(
        r.leaves
            .iter()
            .map(|l| l.chosen.layer.get())
            .collect::<Vec<_>>(),
        [0, 2]
    );
    assert_eq!((r.total_score, r.guard_score), (11., -11.));
    assert!(c.verify_placement(&r, 4, None).is_ok());

    let mut separate = m.clone();
    let reader = m.source.cohort("r").unwrap().clone();
    let mut motor = reader.clone();
    motor.fit_worlds = vec!["motor_fit".into()];
    motor.guard_worlds = vec!["motor_guard".into()];
    separate.source.cohorts = PlacementCohorts::PerRule { rule_cohorts: [
        ("r".into(), reader.clone()), ("t".into(), motor),
    ].into() };
    for o in &mut separate.observations {
        if let PhysicalPlacementMeasurement::ActuatorTransmission { worlds, .. } = &mut o.measurement {
            for (old, new) in [("fit", "motor_fit"), ("guard", "motor_guard")] {
                let contrast = worlds.remove(old).unwrap();
                worlds.insert(new.into(), contrast);
            }
        }
    }
    let (_, scoped) = c.place_with_resources(&separate, 4, None).unwrap();
    assert_eq!((scoped.selected, scoped.total_score, scoped.guard_score), (r.selected, 11., -11.));
    let raw = serde_json::to_value(&separate.source).unwrap();
    assert_eq!(serde_json::from_value::<PlacementMeasurementSource>(raw.clone()).unwrap(), separate.source);
    let mut crossed = raw.clone();
    crossed["rule_cohorts"]["t"]["guard_worlds"][0] = serde_json::json!("fit");
    assert!(serde_json::from_value::<PlacementMeasurementSource>(crossed).unwrap().validate().is_err());
    let mut mixed_registration = serde_json::to_value(&m.source).unwrap();
    mixed_registration["rule_cohorts"] = raw["rule_cohorts"].clone();
    assert!(serde_json::from_value::<PlacementMeasurementSource>(mixed_registration).is_err());
    assert_eq!(separate.source.restrict(&[separate.observations[0].probe.clone()]).unwrap().cohort("r").unwrap(), &reader);

    let mut inferior = r.clone();
    inferior.selected = 0;
    assert!(inferior.validate().is_err());
    let mut truncated = r.clone();
    truncated.feasible.pop();
    assert!(c.verify_placement(&truncated, 4, None).is_err());
    let mut incomplete = m.clone();
    incomplete.observations.pop();
    assert!(c.place_with_resources(&incomplete, 4, None).is_err());
    let mut mixed = m.clone();
    mixed.observations[0].measurement = m
        .observations
        .iter()
        .find(|o| o.probe.role == OrganRole::ActuatorTransmission)
        .unwrap()
        .measurement
        .clone();
    assert!(c.place_with_resources(&mixed, 4, None).is_err());
    let mut donor = m;
    for o in &mut donor.observations {
        if let PhysicalPlacementMeasurement::ActuatorTransmission { angle_rad, .. } =
            &mut o.measurement
        {
            *angle_rad = 0.;
        }
    }
    assert!(c.place_with_resources(&donor, 4, None).is_err());
}

#[test]
fn scarce_slots_and_signed_predecessors_change_the_feasible_optimum() {
    let t = RecurrentLoopTopology::feed_forward(3);
    let a = wire("r", guided(t, 0, 1, OrganRole::Readability));
    let b = wire("t", guided(t, 1, 2, OrganRole::ActuatorTransmission));
    let c = a >> b;
    let mut m = measured(&c, t, 2, |p| p.site.layer.get() as f64);
    let req = c.placement_measurement_requests(t, 2, None).unwrap();
    let alt = req
        .feasible
        .iter()
        .find(|a| a.sites.iter().map(|s| s.layer.get()).eq([0, 2]))
        .unwrap();
    let wanted = alt.probes[1].unwrap();
    // Same downstream site with a different preceding physical reader produces opposite gains.
    let PhysicalPlacementMeasurement::ActuatorTransmission { worlds, .. } =
        &mut m.observations[wanted].measurement
    else {
        panic!()
    };
    worlds.get_mut("fit").unwrap().turn_margin = 12.;
    let (_, r) = c.place_with_resources(&m, 2, None).unwrap();
    assert_eq!(
        r.leaves
            .iter()
            .map(|l| l.chosen.layer.get())
            .collect::<Vec<_>>(),
        [0, 2]
    );
    assert!(r.verify_upstream("t", Some(&"c".repeat(64))).is_ok());
    assert!(r.verify_upstream("t", Some(&"d".repeat(64))).is_err());
    assert!(r.verify_upstream("r", Some(&"c".repeat(64))).is_err());
    m.observations[wanted].upstream_executable_sha256 = None;
    assert!(c.place_with_resources(&m, 2, None).is_err());

    let c = wire("a", guided(t, 0, 1, OrganRole::Readability))
        & wire("b", guided(t, 0, 1, OrganRole::Readability));
    let m = measured(&c, t, 2, |p| if p.site.layer.get() == 0 { 2. } else { 1. });
    let (_, r) = c.place_with_resources(&m, 2, None).unwrap();
    assert_eq!(
        r.leaves
            .iter()
            .map(|l| l.chosen.layer.get())
            .collect::<Vec<_>>(),
        [0, 1]
    );
    assert_eq!(r.feasible.len(), 2);
    assert!(c.placement_measurement_requests(t, 1, None).is_err());
}

#[test]
fn complete_three_turn_window_and_execution_visits_survive_replay() {
    let t = RecurrentLoopTopology::feed_forward(5);
    let band = StageBand::new(t, VisitStepIndex::new(0), VisitStepIndex::new(4)).unwrap();
    let make = |i, name| {
        wire(
            name,
            StagePlacement::ProfileGuided {
                role: OrganRole::ActuatorTransmission,
                constraint: band
                    .in_sequence(ConsecutiveStep {
                        group: ConsecutiveGroupId::sql_recipe(std::num::NonZeroU64::new(1).unwrap()),
                        offset: i,
                        length: 3,
                    })
                    .unwrap(),
            },
        )
    };
    let c = make(0, "a") >> make(1, "b") >> make(2, "c");
    let m = measured(&c, t, 2, |p| match p.rule.as_str() {
        "a" => [10., 9., 0., 0., 0.][p.site.layer.get()],
        "b" => [0., 0., 9., 0., 0.][p.site.layer.get()],
        _ => [0., 0., 0., 9., 10.][p.site.layer.get()],
    });
    let (_, r) = c.place_with_resources(&m, 2, None).unwrap();
    assert_eq!(r.total_score, 27.);
    assert_eq!(
        r.leaves
            .iter()
            .map(|l| l.chosen.layer.get())
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    let t = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
    let c = wire("a", guided(t, 17, 19, OrganRole::Readability));
    let m = measured(&c, t, 2, |p| t.site_to_step(p.site).unwrap().get() as f64);
    let (bound, r) = c.place_with_resources(&m, 2, None).unwrap();
    assert_eq!(r.leaves[0].chosen.to_string(), "7@1");
    assert!(bound.into_physical().is_err());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn exact_assignment_matches_independent_constrained_oracle(weights in prop::array::uniform12(-4i8..=4i8), shape in 0..3usize) {
        let t=RecurrentLoopTopology::feed_forward(3);
        let [a,b,c,d]=std::array::from_fn(|i|wire(&i.to_string(),guided(t,0,2,OrganRole::Readability)));
        let c=match shape{0=>(a&b)>>(c&d),1=>(a>>b)&(c>>d),_=>(a&b).inhibits(c>>d)};
        let m=measured(&c,t,8,|p|weights[3*p.rule.parse::<usize>().unwrap()+p.site.layer.get()] as f64);
        let (_,r)=c.place_with_resources(&m,8,None).unwrap();
        let mut best=None;
        for a in 0..3 { for b in 0..3 { for c in 0..3 { for d in 0..3 {
            let ok=match shape{0=>a.max(b)<c.min(d),1=>a<b && c<d,_=>c<d && (a==c||a==d||b==c||b==d)};
            let coords=[a,b,c,d];
            let value=coords.iter().enumerate().map(|(i,s)|f64::from(weights[i*3+s])).sum::<f64>();
            if ok && best.as_ref().is_none_or(|(v,_)|value>*v){best=Some((value,coords));}
        }}}}
        let (value,coords)=best.unwrap();
        prop_assert_eq!(r.total_score,value);
        prop_assert_eq!(r.leaves.iter().map(|l|l.chosen.layer.get()).collect::<Vec<_>>(),coords.to_vec());
    }
}

#[test]
fn separate_fragment_imports_choose_independent_consecutive_turn_windows() {
    use crate::ir::IrBindings;
    let topology=RecurrentLoopTopology::feed_forward(5);
    let group=ConsecutiveGroupId::new_local();
    let turns=(0..2).map(|offset|{
        let band=StageBand::new(topology,VisitStepIndex::new(0),VisitStepIndex::new(4)).unwrap()
            .in_sequence(ConsecutiveStep{group,offset,length:2}).unwrap();
        wire(&format!("t{offset}"),StagePlacement::ProfileGuided{role:OrganRole::ActuatorTransmission,constraint:band})
    }).reduce(Circuit::then).unwrap();
    let left=crate::ir::IrBindings::default().instantiate(&turns).unwrap().scoped("left");
    let right=IrBindings::default().instantiate(&turns).unwrap().scoped("right");
    let probes=(left & right).placement_measurement_requests(topology,4,None).unwrap();
    assert!(probes.feasible.iter().any(|a|a.sites.iter().map(|s|s.layer.get()).collect::<Vec<_>>()==[0,1,3,4]));
}
