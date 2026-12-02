use super::*;
use crate::wire::WireCartridgeManifestJson;
use portia_arch::{
    ir_id::{IrScope, LocusId},
    wire::{
        deployment::InstalledSubstrate,
        fitting::{CompilationMode, CompilationReceipt, FitDisposition, WorldFolds},
        FittedPinReceiver, FittedPinSlot, RailConsumerWitness,
    },
};
use portia_tensor_vm::in_weight::{certify_semantic_controls, SemanticControlEvidence};
use std::collections::BTreeMap;

/// Assemble a bounded two-prefix physical fit from the actual post-input-RMSNorm
/// evidence. Native coefficients should reconstruct exactly the lexical fixture's
/// exported private registers; only the origin of the signed control rows differs.
pub(in crate::export_safetensors) fn semantic_fixture(
    source: &Path,
    dir: &Path,
    mut spec: PinIntentSpec,
    w: RailConsumerWitness,
    measured_inputs: bool,
) -> WireCartridgeManifestJson {
    let geometry = Qwen35GeometryWitness::read(source).unwrap();
    let h = geometry.hidden_size();
    let vocab = EffectiveTokenizer::read(source)
        .unwrap()
        .effective_vocab_size();
    let receiver =
        transport::receiver(source, dir, &w, spec.layer.get(), &geometry, vocab).unwrap();
    let selectors: Vec<_> = spec
        .slots
        .iter()
        .map(|s| LexicalCommands {
            latch: s.latch.token_rows().unwrap().values().copied().collect(),
            clear: s
                .discharge
                .token_rows()
                .unwrap()
                .values()
                .chain(spec.span_close.token_rows().unwrap().values())
                .copied()
                .collect(),
            read: s.read.token_rows().unwrap().values().copied().collect(),
        })
        .collect();
    let capture = std::fs::read(dir.join(&w.capture_file)).unwrap();
    let archive = safetensors::SafeTensors::deserialize(&capture).unwrap();
    let matrix = archive.tensor("consumer").unwrap();
    let physical = matrix
        .data()
        .chunks_exact(2)
        .map(|a| half::bf16::from_le_bytes([a[0], a[1]]).to_f32())
        .collect::<Vec<_>>();
    let read_rows = |file: &str, key: String| -> Vec<f32> {
        let file = std::fs::read(dir.join(file)).unwrap();
        let archive = safetensors::SafeTensors::deserialize(&file).unwrap();
        let tensor = archive.tensor(&key).unwrap();
        match tensor.dtype() {
            safetensors::Dtype::F64 => tensor
                .data()
                .chunks_exact(8)
                .map(|x| f64::from_le_bytes(x.try_into().unwrap()) as f32)
                .collect(),
            safetensors::Dtype::F32 => tensor
                .data()
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect(),
            other => panic!("unexpected stock fixture dtype: {other:?}"),
        }
    };
    let lexical = (!measured_inputs).then(|| receiver.cards(&selectors).unwrap());
    let mut slots = BTreeMap::new();
    let mut stages = BTreeMap::new();
    let folds = WorldFolds {
        fit: ["fixture:cold".into()].into(),
        guard: ["fixture:warm".into()].into(),
    };
    let locus = |n| {
        LocusId::recipe(
            IrScope::recipe("fixture:measured-receiver"),
            std::num::NonZeroU64::new(n).unwrap(),
        )
    };
    let drive = |n| PulseDriver::SemanticTwinDiode { locus: locus(n) };
    for (i, (s, cmd)) in spec.slots.iter_mut().zip(&selectors).enumerate() {
        let mut x = Vec::new();
        let mut y = Vec::new();
        let (frame, candidate, ids, fit_indices, guard_indices, readout) =
            if let Some(cards) = &lexical {
                for prefix in 0..2 {
                    for (id, label) in [
                        (*cmd.latch.first().unwrap(), [1., 1., -1., 1.]),
                        (*cmd.read.first().unwrap(), [-1., 0., 1., 1.]),
                        (*cmd.clear.first().unwrap(), [1., -1., -1., 1.]),
                        (25, [-1., 0., -1., 1.]),
                    ] {
                        let lo = (prefix * vocab + id as usize) * h;
                        x.extend_from_slice(&physical[lo..lo + h]);
                        y.extend_from_slice(&label);
                    }
                }
                let card = &cards[i];
                let PinReadout::PhysicalVector { direction } = &s.readout else {
                    panic!("expected physical readout");
                };
                (
                    (0..h * h)
                        .map(|k| f32::from(k / h == k % h))
                        .collect::<Vec<_>>(),
                    [
                        &card.write[..],
                        &card.latch[..],
                        &card.read[..],
                        &card.rail[..],
                    ]
                    .concat(),
                    vec![1, 1, 2, 2, 3, 3, 4, 4],
                    (0..4).collect::<Vec<_>>(),
                    (4..8).collect::<Vec<_>>(),
                    direction.clone(),
                )
            } else {
                x = read_rows("base.safetensors", format!("{i}.recurrent"));
                y = read_rows("base.safetensors", format!("{i}.targets"));
                (
                    read_rows("base.safetensors", format!("{i}.frame")),
                    read_rows("numeric-controls.safetensors", format!("{i}.controls")),
                    vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                    (0..6).collect(),
                    (6..12).collect(),
                    read_rows("operands.safetensors", format!("{i}.readout")),
                )
            };
        let evidence = |indices| SemanticControlEvidence {
            hidden: h,
            activations: &x,
            targets: &y,
            frame: &frame,
            twin_ids: &ids,
            fit_indices: &fit_indices,
            guard_indices: indices,
        };
        let mut wrong = candidate.clone();
        for v in &mut wrong[..h] {
            *v = -*v;
        }
        assert!(certify_semantic_controls(&wrong, evidence(&guard_indices)).is_err());
        assert!(certify_semantic_controls(&candidate, evidence(&fit_indices)).is_err());
        let v = certify_semantic_controls(&candidate, evidence(&guard_indices)).unwrap();
        assert_eq!(v.fit.pairs, fit_indices.len() / 2);
        assert_eq!(v.guard.as_ref().unwrap().pairs, guard_indices.len() / 2);
        let frame_sha256 = format!(
            "{:x}",
            Sha256::digest(
                frame
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            )
        );
        let stage_key = format!("pin.{}", s.id);
        let card = v.controls;
        slots.insert(
            s.id,
            FittedPinSlot {
                phase_roles: s.phase_roles.clone(),
                stage_key: stage_key.clone(),
                controls: [card.write, card.latch, card.read, card.rail],
                control_sha256: v.control_sha256,
                frame_sha256: frame_sha256.clone(),
                readout,
            },
        );
        stages.insert(
            stage_key,
            FitDisposition::Fitted {
                worlds: folds.clone(),
            },
        );
        let start = i as u64 * 10 + 1;
        s.latch = drive(start);
        s.discharge = drive(start + 1);
        s.read = drive(start + 2);
        s.readout = PinReadout::CapturedLocus {
            locus: locus(start + 3),
        };
    }
    spec.span_close = drive(100);
    let fixture_digest = |label: &[u8]| format!("{:x}", Sha256::digest(label));
    let artifact_digest = |name: &str| fixture_digest(&std::fs::read(dir.join(name)).unwrap());
    let fit = FittedPinReceiver {
        installed_substrate_sha256: InstalledSubstrate::read(source).unwrap().sha256,
        plan_sha256: fixture_digest(b"plan"),
        capture_sha256: if measured_inputs {
            artifact_digest("base.safetensors")
        } else {
            fixture_digest(&capture)
        },
        request_sha256: if measured_inputs {
            artifact_digest("bounded-stock-fit.json")
        } else {
            fixture_digest(b"request")
        },
        response_sha256: if measured_inputs {
            artifact_digest("bounded-stock-measurements.json")
        } else {
            fixture_digest(b"response")
        },
        coefficients_sha256: if measured_inputs {
            artifact_digest("numeric-controls.safetensors")
        } else {
            fixture_digest(b"fixture coefficients")
        },
        rail: Some(w),
        slots,
    };
    let mut compilation = CompilationReceipt {
        native_origin: None,
        mode: CompilationMode::WindTunnelRapid,
        plan_sha256: fit.plan_sha256.clone(),
        rapid_selection: None,
        fit_knobs_sha256: None,
        capture_sha256: fit.capture_sha256.clone(),
        numerical: Some(portia_arch::wire::fitting::NumericalFitTransaction {
            request_sha256: fit.request_sha256.clone(),
            response_sha256: fit.response_sha256.clone(),
            coefficients_sha256: fit.coefficients_sha256.clone(),
        }),
        measurements: Default::default(),
        executable_sha256: String::new(),
        interference: None,
        required_packs: Default::default(),
        packs: BTreeMap::from([("stock".into(), folds)]),
        stages,
    };
    spec.rail_init = RailInitPolicy::FittedSemantic(Box::new(fit));
    let mut result = WireCartridgeManifestJson {
        model_id: Some("custom/qwen3.5".into()),
        base_intermediate_size: 96,
        pin_intents: vec![spec],
        ..Default::default()
    };
    compilation.executable_sha256 = result.physical_executable_sha256().unwrap();
    result.compilation = Some(compilation);
    result
}
