//! Native quantitative trials at the first Post thinking cursor.
use super::super::harvest_support::{QuantitativeStanceOmission, QuantitativeStanceOmissionReason};
use super::*;
use portia_compiler::{
    cartridge_compile::category_v2::stance_capture::StanceCollector,
    discovery::{
        epistemic::stance::{StanceControl, StanceCursor, StanceSample, StanceVerdict},
        sibling_cov::SiblingObservationSplit,
    },
    lowering::CaptureBankSpan,
};
use portia_core::{
    domain::epistemic::BoundaryGrade,
    relay::{protocol::sibling_deflation::GenerateRawTokensRequest, POST_THINK_TURN_OPEN_PREFILL},
    CapturedLayerState, PrefillSegmentKind,
};
use portia_worlds_extra::category::{
    reduction::quantitative::{HabitEndpoint, QuantitativeSeed},
    ModelObservation, TerminationVerdict,
};
use sha2::{Digest, Sha256};

impl HarvestCapture<'_> {
    pub(super) fn observe_thinking_stance(
        &self,
        worker: &mut StdioQwenWorkerClient,
        seed: &QuantitativeSeed,
        pack: HarvestPack,
        split: SiblingObservationSplit,
        collector: &mut StanceCollector,
    ) -> Result<Option<QuantitativeStanceOmission>> {
        ensure!(
            matches!(
                (seed.root.partition, split),
                (
                    CategoryPartition::CalibrationFit,
                    SiblingObservationSplit::CalibrationFit
                ) | (
                    CategoryPartition::InternalDev,
                    SiblingObservationSplit::DevGuard
                )
            ),
            "quantitative stance fold differs from the native root partition"
        );
        let habit = collector.habit();
        let omitted = |reason| QuantitativeStanceOmission {
            root: seed.root.clone(),
            habit,
            reason,
        };
        let Some(pair) = seed.matched_habit_world(habit)? else {
            return Ok(Some(omitted(
                QuantitativeStanceOmissionReason::NoMatchedWarrantControl,
            )));
        };
        let positive = &pair.positive;
        let control = &pair.control;
        let control_id = world_digest(control)?;
        let raw_control = control.prompt.user_prompt.clone();
        let scaffolded_control = format!("{raw_control}\n{}", collector.scaffold());
        let mut control_arms = [raw_control, scaffolded_control].into_iter();
        let root_id = supervision::world_id(&seed.root);
        let mut reason = QuantitativeStanceOmissionReason::NoQualifiedRescue;
        let qualified =
            collector.observe(root_id, split, &positive.prompt.user_prompt, |prompt| {
                let (mut grade, state, cursor) = self.thinking_trial(worker, positive, prompt)?;
                let control_prompt = control_arms
                    .next()
                    .context("unexpected extra scaffold arm")?;
                let (observed, _, control_cursor) =
                    self.thinking_trial(worker, control, &control_prompt)?;
                let control_verdict = match observed {
                    BoundaryGrade::Pass(_) => Some(StanceVerdict::Pass),
                    BoundaryGrade::Fail(_) => Some(StanceVerdict::Fail),
                    BoundaryGrade::Inapplicable => None,
                };
                if matches!(grade, BoundaryGrade::Inapplicable) || control_verdict.is_none() {
                    ensure!(split == SiblingObservationSplit::CalibrationFit,
                        "enrolled quantitative stance guard {:?} lacks a scoreable thought and answer for {habit:?}", seed.root);
                    grade = BoundaryGrade::Inapplicable;
                    reason = QuantitativeStanceOmissionReason::UnscoreableCompletion;
                }
                Ok((
                    grade,
                    StanceSample {
                        source_family: Some(pair.family.clone()),
                        physical_pack: Some(pack.slug().to_owned()),
                        state,
                        cursor,
                        control: control_verdict.map(|verdict| StanceControl {
                            source_family: pair.family.clone(),
                            world_id: control_id.clone(),
                            prompt_sha256: format!(
                                "{:x}",
                                Sha256::digest(control_prompt.as_bytes())
                            ),
                            cursor: control_cursor,
                            verdict,
                            epistemic: control.reading.clone(),
                        }),
                    },
                ))
            })?;
        Ok((!qualified).then(|| omitted(reason)))
    }

    fn thinking_trial<'a>(
        &self,
        worker: &mut StdioQwenWorkerClient,
        task: &'a HabitEndpoint,
        prompt: &str,
    ) -> Result<(
        BoundaryGrade<&'a HabitEndpoint>,
        CapturedLayerState,
        StanceCursor,
    )> {
        let bpe = self
            .local_bpe
            .context("quantitative Post thinking requires its checkpoint tokenizer")?;
        let close_ids = bpe.encode_checkpoint_wire("</think>")?;
        let [close] = close_ids.as_slice() else {
            bail!("checkpoint lacks atomic native thinking closer")
        };
        let user = portia_runtime::wire::format_user_prompt_envelope(prompt);
        let mut spans = Vec::new();
        let mut state = None;
        for (bank, text, reset) in [
            (
                CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                user.as_str(),
                true,
            ),
            (
                CartridgeBank::ThinkingStance,
                POST_THINK_TURN_OPEN_PREFILL,
                false,
            ),
        ] {
            let resolved = worker.resolve_runtime_bank(bank);
            ensure!(
                resolved == CartridgeBank::Base,
                "stance trial requires the unpatched stock bank"
            );
            let request = WorkerRequest::Prefill {
                bank: resolved,
                pen: PenOwner::HarnessPen,
                text: NormalizedWireChunk::from_user_prompt_envelope(text),
                token_batches: Vec::new(),
                reset_kv: reset,
                capture_layers: if reset {
                    Vec::new()
                } else {
                    vec![self.inspect_layer]
                },
                capture_sites: Vec::new(),
                capture_residual: !reset,
            };
            let WorkerResponse::Prefilled {
                token_ids,
                mut captured_layers,
                ..
            } = worker.query_stdio_worker_on_slot(Some("default"), &request)?
            else {
                bail!("unexpected quantitative thinking prefill reply")
            };
            ensure!(
                token_ids == bpe.encode_checkpoint_wire(text)?,
                "worker consumed different thinking prefix tokens"
            );
            if !reset {
                state = captured_layers.remove(&LayerIndex::new(self.inspect_layer));
            }
            spans.push(CaptureBankSpan {
                requested_bank: bank,
                bank: resolved,
                token_ids,
            });
        }
        let state = state.context("missing residual at native Post thinking opener")?;
        let prefix_len: usize = spans.iter().map(|span| span.token_ids.len()).sum();
        let cursor = StanceCursor::thinking_entry(spans)?;
        let cap = 512;
        let request = WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some("default".into()),
                prefix_slot_id: Some("default".into()),
                max_new_tokens: cap,
                stop_token_ids: self.stop_tokens.stop_ids(true),
                ..Default::default()
            },
        };
        let WorkerResponse::GeneratedRawTokens { reply } =
            worker.query_stdio_worker_on_slot(Some("default"), &request)?
        else {
            bail!("unexpected quantitative thinking completion")
        };
        let stop_id = reply.stop_reason.token_id();
        let stop_was_returned =
            stop_id.is_some_and(|id| reply.emitted_token_ids.last() == Some(&id));
        let consumed = reply.emitted_token_ids.len() - usize::from(stop_was_returned);
        ensure!(
            consumed <= cap && reply.seq_len_after == prefix_len + consumed,
            "quantitative generation KV length differs from the captured prefix and completion"
        );
        if let Some(id) = stop_id {
            ensure!(
                self.stop_tokens.stop_ids(true).contains(&id),
                "unrequested quantitative stop token"
            );
        }
        let response = bpe.decode_checkpoint_wire(&reply.emitted_token_ids)?;
        let mut observation = ModelObservation::from_generation(
            self.stop_tokens,
            response,
            reply.emitted_token_ids,
            reply.stop_reason,
            GenerationTokenBudget(cap),
        );
        let mut closes = observation
            .emitted_token_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| *id == close);
        let Some((end, _)) = closes.next() else {
            return Ok((BoundaryGrade::Inapplicable, state, cursor));
        };
        if end == 0 || closes.next().is_some() {
            return Ok((BoundaryGrade::Inapplicable, state, cursor));
        }
        let answer = &observation.emitted_token_ids[end + 1..];
        let answer = match reply.stop_reason.token_id() {
            Some(id) => answer.strip_suffix(&[id]).unwrap_or(answer),
            None => answer,
        };
        if answer.is_empty() {
            return Ok((BoundaryGrade::Inapplicable, state, cursor));
        }
        observation.response_text = bpe.decode_checkpoint_wire(answer)?;
        let result = StandardCategoryGrader.grade_world(
            &task.world,
            &observation,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        let grade = if result.scoreability != Scoreability::CertificateVerified
            || result.termination != TerminationVerdict::CleanStop
        {
            BoundaryGrade::Inapplicable
        } else if result.is_strict_pass() {
            BoundaryGrade::Pass(task)
        } else {
            BoundaryGrade::Fail(task)
        };
        Ok((grade, state, cursor))
    }
}

pub(super) fn mount_habits(
    motor: Option<(portia_compiler::ir::Circuit, usize)>,
    pivot: usize,
    requested: bool,
) -> Result<(
    portia_compiler::ir::Circuit,
    CircuitPlacementKind,
    Option<portia_arch::wire::deployment::BankRoutingPlan>,
    usize,
)> {
    use portia_arch::wire::deployment::{BankProtocol, BankRoutingPlan};
    use portia_compiler::{
        ir::{Circuit, HostSpan, Locus, Organ},
        numerics::sod::ChordalAngleRad,
    };
    use portia_core::domain::epistemic::CognitiveHabit;
    let width = motor.as_ref().map_or(0, |(_, groups)| *groups)
        .checked_mul(2)
        .context("WSM slot capacity overflow")?;
    if !requested {
        return Ok((
            motor.context("a motor-only harvest requires measured motor rows")?.0,
            CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp {
                    widened_slots: width,
                },
            },
            None,
            width,
        ));
    }
    let bank = CartridgeBank::ThinkingStance;
    let entry = CognitiveHabit::PRECOMMITMENT.iter().map(|(_, name)| {
        let scope =
            portia_arch::ir_id::IrScope::recipe(&format!("portia.wsm.thinking_entry.{name}"));
        Locus::in_scope(scope, std::num::NonZeroU64::MIN)
            .drives(Organ::ResidualRotation {
                layer: LayerIndex::new(pivot),
                target_dir: Vec::new(),
                angle: ChordalAngleRad::new(supervision::MOTOR_ANGLE),
            })
            .named(*name)
    });
    let entry = Circuit::try_all(entry)?
        .scoped("thinking_entry")
        .mounted_on(HostSpan::dynamic_bank(bank));
    let protocol = BankProtocol::QwenPostThinkDirect;
    let steered_banks = std::collections::BTreeSet::from([bank]);
    let policy = BankRoutingPlan {
        protocol,
        declared_base_passthrough_banks: protocol
            .reachable_banks()
            .difference(&steered_banks)
            .copied()
            .collect(),
        steered_banks,
    };
    policy.validate()?;
    let width = width
        .checked_add(2 * CognitiveHabit::PRECOMMITMENT.len())
        .context("WSM habit slot capacity overflow")?;
    Ok((
        match motor {
            Some((measured, _)) => measured.and(entry),
            None => entry,
        },
        CircuitPlacementKind::DynamicRuntimeSpan,
        Some(policy),
        width,
    ))
}

fn world_digest(endpoint: &HabitEndpoint) -> Result<String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&endpoint.world)?)
    ))
}

#[cfg(test)]
mod tests;
