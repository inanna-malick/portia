use super::*;
use crate::cartridge_compile::gpu_fit::{
    AcquisitionMount, EvidenceFold, EvidenceRole, EvidenceRow, FitKnobs,
};
use crate::ir::{
    CIRCUIT_PLAN_V2_SCHEMA_VERSION, CircuitPlacementKind, Locus, Organ, PlanTopologyWitness,
    StaticPlacementMode, regalloc::allocate_neural_registers,
};
use crate::lowering::StageEvidenceArchive;
use crate::numerics::sod::ChordalAngleRad;
use crate::wire::fitting::CompilationMode::WindTunnelRapid;
use portia_core::{
    CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, QueryLayout,
    RmsNormWeightConvention,
};
use serde::Serializer;
use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    fs,
};

#[derive(Default)]
struct CountedDomain {
    validated: Cell<usize>,
    hashed: Cell<usize>,
}

impl PlanDomain for CountedDomain {
    fn validate_topology(&self, _: &PlanTopologyWitness) -> Result<(), crate::V2CompilerError> {
        self.validated.set(self.validated.get() + 1);
        Ok(())
    }
}

impl Serialize for CountedDomain {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.hashed.set(self.hashed.get() + 1);
        serializer.serialize_str("test-domain")
    }
}

fn leaf(name: &str) -> crate::ir::Circuit {
    Locus::new()
        .drives(Organ::ResidualRotation {
            layer: 0.into(),
            target_dir: vec![0., 0., 1., 0.],
            angle: ChordalAngleRad::new(0.07),
        })
        .named(name)
}

struct Fixture {
    dir: tempfile::TempDir,
    input: PathBuf,
    sidecar: PathBuf,
    plan: LoweredCircuitPlan<CountedDomain>,
    evidence: FitEvidence,
}

impl Fixture {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("capture.json");
        let sidecar = dir.path().join("tensors/capture.safetensors");
        fs::create_dir(sidecar.parent().unwrap())?;
        let mut evidence = FitEvidence {
            stages: BTreeMap::from([(
                "observed".into(),
                vec![
                    EvidenceRow {
                        world_id: "fit".into(),
                        pack: "numeric".into(),
                        row: 0,
                        fold: EvidenceFold::Fit,
                        role: EvidenceRole::Positive,
                    },
                    EvidenceRow {
                        world_id: "fit".into(),
                        pack: "numeric".into(),
                        row: 1,
                        fold: EvidenceFold::Fit,
                        role: EvidenceRole::Negative,
                    },
                ],
            )]),
            ..Default::default()
        };
        let acquisition = AcquisitionMount::stock("a".repeat(64))?;
        evidence.installed_substrate_sha256 = Some(acquisition.substrate_sha256().to_owned());
        evidence.physical_histories.acquisition = Some(acquisition);
        let activations = [vec![20., 0., 0., 0.], vec![-64., 0., 0., 0.]];
        let residuals = [vec![0., 1., 0., 0.], vec![0., 1., 0., 0.]];
        let signed = [evidence.semantic_binding()?.unwrap()];
        crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar(
            &sidecar,
            &BTreeMap::from([
                ("activations.0".into(), activations.as_slice()),
                ("residuals.0".into(), residuals.as_slice()),
                ("semantic_history_sha256".into(), signed.as_slice()),
            ]),
        )?;
        let (mut binding, _) = bind_and_verify_activation_sidecar(&sidecar, None, None)?;
        binding.sidecar_rel_path = "tensors/capture.safetensors".into();
        let plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
            fitting: Some(FitProgram {
                required_packs: BTreeSet::from(["numeric".into()]),
                ..Default::default()
            }),
            bank_routing: None,
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 4 },
            },
            topology: Some(PlanTopologyWitness {
                compatibility: CheckpointCompatibilityKey::new(
                    "Qwen/Qwen3.5-0.8B-Base",
                    &"1".repeat(64),
                    &"2".repeat(64),
                    ComputeDtype::Bfloat16,
                    None,
                )?,
                rmsnorm_convention: RmsNormWeightConvention::OnePlusOffset,
                query_layout: QueryLayout::InterleavedOutputGate,
                layer_attention_kinds: vec![LayerAttentionKind::GatedDeltaNet],
                tie_word_embeddings: true,
                passthrough_rotary_dim: 0,
            }),
            domain_spec: CountedDomain::default(),
            circuit: Some(leaf("observed")),
            capture_stages: Vec::new(),
            sidecar_bindings: vec![binding],
        };
        fs::write(&input, b"{}")?;
        Ok(Self {
            dir,
            input,
            sidecar,
            plan,
            evidence,
        })
    }

    fn source(&self) -> FitSource<'_, CountedDomain> {
        FitSource {
            input: &self.input,
            plan: &self.plan,
            evidence: &self.evidence,
            checkpoint_revision: "fixture",
            base_intermediate_size: 8,
            widened_slots: 4,
            placement: None,
            obligations: &[],
            scoped_gates: Default::default(),
        }
    }
}

#[test]
fn fit_source_authenticates_once_and_rejects_a_different_replay_or_fresh_sidecar() -> Result<()> {
    let f = Fixture::new()?;
    let original = fs::read(&f.sidecar)?;
    let source = VerifiedFitSource::bind(f.source())?;
    let prepare = |replay| {
        source.prepare_at(
            WindTunnelRapid,
            f.dir.path(),
            &BTreeSet::new(),
            None,
            None,
            &FitKnobs::default(),
            None,
            replay,
        )
    };
    let first = prepare(None)?;
    let layout = source
        .online_layout()?
        .expect("physical acquisition requires a stage layout");
    assert_eq!(layout.plan_sha256, first.request.plan_sha256);
    assert_eq!(
        source.capture_binding().sidecar_rel_path,
        "tensors/capture.safetensors"
    );
    let mut changed_rows = layout.clone();
    changed_rows.evidence.stages.get_mut("observed").unwrap()[0].world_id = "invented".into();
    let stage = &layout.circuit.capture_plan()?.stages[0];
    assert!(
        source
            .bind_semantic_sensor_targets(
                &changed_rows,
                &FitSelection::default(),
                stage,
                &mut CaptureRegistry::new(),
                &[],
                false
            )
            .unwrap_err()
            .to_string()
            .contains("signed source histories or roles")
    );

    let wrong_replay = StageEvidenceArchive {
        selection: FitSelection::default(),
        fit_batches: Vec::new(),
        frozen_executable_sha256: None,
        retained_groups: None,
        plan_sha256: "e".repeat(64),
        checkpoint_config_sha256: first
            .request
            .checkpoint
            .compatibility
            .checkpoint_config_sha256()
            .into(),
        allocation_sha256: first.allocation.physical_sha256()?,
        histories: Vec::new(),
        stages: Vec::new(),
    };
    assert!(
        prepare(Some(&wrong_replay))
            .err()
            .unwrap()
            .to_string()
            .contains("pinned plan")
    );
    let mut wrong_layout = layout;
    wrong_layout.evidence.installed_substrate_sha256 = Some("3".repeat(64));
    assert!(
        source
            .prepare_at(
                WindTunnelRapid,
                f.dir.path(),
                &BTreeSet::new(),
                None,
                None,
                &FitKnobs::default(),
                Some(&wrong_layout),
                None
            )
            .err()
            .unwrap()
            .to_string()
            .contains("checkpoint differs")
    );

    // An in-flight session has already bound the bytes. A new compile and the
    // numerical worker still require the original sidecar digest on disk.
    fs::write(&f.sidecar, b"different raw file")?;
    let next = prepare(None)?;
    assert_eq!(
        serde_json::to_vec(&first.request)?,
        serde_json::to_vec(&next.request)?
    );
    assert!(next.stage_replay.is_none());
    assert_eq!(f.plan.domain_spec.validated.get(), 1);
    assert_eq!(f.plan.domain_spec.hashed.get(), 1);
    assert!(VerifiedFitSource::bind(f.source()).is_err());
    fs::write(&f.sidecar, original)?;

    let mut modified = f.evidence.clone();
    modified.stages.get_mut("observed").unwrap()[0].world_id = "wrong-world".into();
    let bad = VerifiedFitSource::bind(FitSource {
        evidence: &modified,
        ..f.source()
    });
    assert!(bad.err().unwrap().to_string().contains("cursor roles"));

    let mut alias = f.plan.sidecar_bindings[0].clone();
    alias.sidecar_rel_path = "tensors/other.safetensors".into();
    fs::copy(&f.sidecar, f.dir.path().join(&alias.sidecar_rel_path))?;
    let copied = VerifiedActivationSidecar::open(&f.input, &alias)?;
    assert!(
        VerifiedFitSource::bind_with_artifacts(f.source(), b"{}", copied)
            .err()
            .unwrap()
            .to_string()
            .contains("different path")
    );
    Ok(())
}

#[test]
fn sensor_memoization_is_local_to_exact_source_selection_and_structural_layout() -> Result<()> {
    let f = Fixture::new()?;
    let source = VerifiedFitSource::bind(f.source())?;
    let program = f.plan.fitting.as_ref().unwrap();
    let selection = FitSelection::default();
    let first = allocate_neural_registers(f.plan.circuit.as_ref().unwrap(), 4)?;
    let same_physics = allocate_neural_registers(&leaf("relabelled"), 4)?;
    assert_eq!(first.physical_sha256()?, same_physics.physical_sha256()?);
    let cached = source.sensor_pairs(program, &first, &selection)?;
    assert!(Rc::ptr_eq(
        &cached,
        &source.sensor_pairs(program, &first, &selection)?
    ));
    assert!(!Rc::ptr_eq(
        &cached,
        &source.sensor_pairs(program, &same_physics, &selection)?
    ));

    let chosen = FitSelection {
        enable: BTreeSet::from(["observed".into()]),
        ..Default::default()
    };
    let scoped = source.sensor_pairs(program, &first, &chosen)?;
    assert!(!Rc::ptr_eq(
        &scoped,
        &source.sensor_pairs(program, &first, &selection)?
    ));
    let other_source = VerifiedFitSource::bind(f.source())?;
    assert!(!Rc::ptr_eq(
        &cached,
        &other_source.sensor_pairs(program, &first, &selection)?
    ));
    Ok(())
}
