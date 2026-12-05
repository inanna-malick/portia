//! Native quantitative and `RustAst` coding trials at the stance decision cursor.
use super::super::harvest_support::{QuantitativeStanceOmission, QuantitativeStanceOmissionReason};
use super::*;
use portia_compiler::{
    cartridge_compile::category_v2::stance_capture::{
        StanceCollector, StanceProbeConfig,
    },
    discovery::{
        epistemic::stance::{
            StanceControl, StanceCursor, StanceDomain, StanceSample, StanceVerdict,
        },
        sibling_cov::SiblingObservationSplit,
    },
    lowering::CaptureBankSpan,
};
use portia_core::{
    domain::epistemic::BoundaryGrade,
    relay::{protocol::sibling_deflation::GenerateRawTokensRequest, POST_THINK_TURN_OPEN_PREFILL},
    CapturedLayerState, PrefillSegmentKind,
};
use portia_worlds_extra::{
    category::{
        reduction::quantitative::{HabitEndpoint, QuantitativeSeed},
        ModelObservation, ObservedStopReason, TerminationVerdict,
    },
    rust_ast::{
        RustAstHabitDuty, RustAstHabitEndpoint, RustAstHabitSeed, RustAstHabitSplit,
    },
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

    pub(super) fn collect_coding_stance_probe(
        &self,
        worker: &mut StdioQwenWorkerClient,
        path: &Path,
        checkpoint_revision: &str,
        roots: usize,
    ) -> Result<()> {
        let probe = StanceProbeConfig::read(path)?;
        let habit = probe.habit;
        ensure!(
            RustAstHabitDuty::from_cognitive_habit(habit).is_some(),
            "--coding-stance-probe habit {habit:?} is not supported by RustAst coding twin worlds"
        );
        let mut collector = StanceCollector::new(
            probe,
            StanceDomain::Coding,
            checkpoint_revision.to_owned(),
            self.inspect_layer,
        )?;
        for index in 0..roots {
            let root = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Discourse,
                self.seed,
                index as u64,
            );
            let seed = RustAstHabitSeed::from_root(root)?;
            self.observe_coding_stance(worker, &seed, &mut collector)?;
        }
        collector.finish().context("writing coding stance fragment")
    }

    pub(super) fn observe_coding_stance(
        &self,
        worker: &mut StdioQwenWorkerClient,
        seed: &RustAstHabitSeed,
        collector: &mut StanceCollector,
    ) -> Result<()> {
        ensure!(
            seed.split == RustAstHabitSplit::InternalDev,
            "coding stance guard requires InternalDev split, got {:?}",
            seed.split
        );
        let habit = collector.habit();
        let pair = seed
            .matched_habit_world(habit)?
            .with_context(|| format!("unsupported RustAst coding stance habit {habit:?}"))?;
        let positive = &pair.positive;
        let control = &pair.control;
        let raw_control = control.user_prompt.clone();
        let scaffolded_control = format!("{raw_control}\n{}", collector.scaffold());
        let mut control_arms = [raw_control, scaffolded_control].into_iter();
        let world_id = seed.world_id();
        let physical_pack = format!("rust_ast_{}", seed.domain.slug());
        collector.observe(
            world_id.clone(),
            SiblingObservationSplit::DevGuard,
            &positive.user_prompt,
            |prompt| {
                let (grade, state, cursor) = self.coding_stance_trial(worker, positive, prompt)?;
                ensure!(
                    !matches!(grade, BoundaryGrade::Inapplicable),
                    "enrolled coding stance guard {world_id} lacks a scoreable OODA completion for {habit:?}"
                );
                let control_prompt = control_arms
                    .next()
                    .context("unexpected extra coding stance scaffold arm")?;
                let (control_grade, _, _) =
                    self.coding_stance_trial(worker, control, &control_prompt)?;
                ensure!(
                    matches!(control_grade, BoundaryGrade::Pass(_)),
                    "coding stance determinate control twin failed on worker for {world_id} ({habit:?})"
                );
                Ok((
                    grade,
                    StanceSample {
                        physical_pack: Some(physical_pack.clone()),
                        source_family: None,
                        control: None,
                        state,
                        cursor,
                    },
                ))
            },
        )?;
        Ok(())
    }

    fn coding_stance_trial<'a>(
        &self,
        worker: &mut StdioQwenWorkerClient,
        task: &'a RustAstHabitEndpoint,
        prompt: &str,
    ) -> Result<(
        BoundaryGrade<&'a RustAstHabitEndpoint>,
        CapturedLayerState,
        StanceCursor,
    )> {
        if self.post_think {
            let (observation, state, cursor) = self.sample_post_thinking_answer(worker, prompt)?;
            let Some(observation) = observation else {
                return Ok((BoundaryGrade::Inapplicable, state, cursor));
            };
            if !has_clean_coding_stop(&observation) {
                return Ok((BoundaryGrade::Inapplicable, state, cursor));
            }
            return Ok((
                task.grade_completion(&observation.response_text),
                state,
                cursor,
            ));
        }
        let formatted = self.prompt_style.render_prompt(prompt, "")?;
        let slot = "default";
        let prefill = WorkerRequest::Prefill {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            text: NormalizedWireChunk::from_user_prompt_envelope(&formatted),
            token_batches: Vec::new(),
            reset_kv: true,
            capture_layers: vec![self.inspect_layer],
            capture_sites: Vec::new(),
            capture_residual: true,
        };
        let WorkerResponse::Prefilled {
            token_ids,
            mut captured_layers,
            ..
        } = worker.query_stdio_worker_on_slot(Some(slot), &prefill)?
        else {
            bail!("unexpected coding stance boundary prefill response")
        };
        ensure!(!token_ids.is_empty(), "empty coding stance boundary prefill");
        let state = captured_layers
            .remove(&LayerIndex::new(self.inspect_layer))
            .context("missing requested coding stance prompt-end activation")?;
        let max_new_tokens = 256;
        let generate = WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some(slot.into()),
                prefix_slot_id: Some(slot.into()),
                max_new_tokens,
                stop_token_ids: self.stop_tokens.stop_ids(true),
                ..Default::default()
            },
        };
        let WorkerResponse::GeneratedRawTokens { reply } =
            worker.query_stdio_worker_on_slot(Some(slot), &generate)?
        else {
            bail!("unexpected coding stance generation response")
        };
        let observation = ModelObservation::from_generation(
            self.stop_tokens,
            reply.text,
            reply.emitted_token_ids,
            reply.stop_reason,
            GenerationTokenBudget(max_new_tokens),
        );
        if !has_clean_coding_stop(&observation) {
            return Ok((
                BoundaryGrade::Inapplicable,
                state,
                StanceCursor::TaskDecision,
            ));
        }
        Ok((
            task.grade_completion(&observation.response_text),
            state,
            StanceCursor::TaskDecision,
        ))
    }

    fn sample_post_thinking_answer(
        &self,
        worker: &mut StdioQwenWorkerClient,
        prompt: &str,
    ) -> Result<(Option<ModelObservation>, CapturedLayerState, StanceCursor)> {
        let bpe = self
            .local_bpe
            .context("Post thinking stance trial requires its checkpoint tokenizer")?;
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
            return Ok((None, state, cursor));
        };
        if end == 0 || closes.next().is_some() {
            return Ok((None, state, cursor));
        }
        let answer = &observation.emitted_token_ids[end + 1..];
        let answer = match reply.stop_reason.token_id() {
            Some(id) => answer.strip_suffix(&[id]).unwrap_or(answer),
            None => answer,
        };
        if answer.is_empty() {
            return Ok((None, state, cursor));
        }
        observation.response_text = bpe.decode_checkpoint_wire(answer)?;
        Ok((Some(observation), state, cursor))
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
        let (observation, state, cursor) = self.sample_post_thinking_answer(worker, prompt)?;
        let Some(observation) = observation else {
            return Ok((BoundaryGrade::Inapplicable, state, cursor));
        };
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

fn has_clean_coding_stop(observation: &ModelObservation) -> bool {
    !observation.emitted_token_ids.is_empty()
        && !observation.emitted_role_turn_leak()
        && matches!(
            observation.stop_reason,
            ObservedStopReason::MessageEndToken { .. }
                | ObservedStopReason::EndOfTextToken { .. }
                | ObservedStopReason::StopDelimiter
        )
}

fn world_digest(endpoint: &HabitEndpoint) -> Result<String> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&endpoint.world)?)
    ))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod coding_tests {
    use super::*;
    use crate::wsm_cli::{execute_wsm_subcommand, WsmSubcommand};
    use clap::Parser;
    use portia_compiler::discovery::epistemic::stance::{ContrastiveStanceCapture, StancePair};
    use portia_core::domain::epistemic::{
        CognitiveHabit, EpistemicCoords, EpistemicEvidence, EpistemicReading, Identifiability,
        Resolvability, Visibility,
    };
    use safetensors::tensor::{Dtype, TensorView};
    use std::{collections::HashMap, fs, process::Command};

    #[derive(Parser)]
    struct TestWsmCli {
        #[command(subcommand)]
        sub: WsmSubcommand,
    }

    const D: usize = 16;
    const M: usize = 64;
    const VOCAB: usize = 256;
    const SCAFFOLD: &str = "Inspect, clarify, or verify all RustAst obligations before committing.";

    fn encode_bf16(values: &[f64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v as f32).to_le_bytes())
            .collect()
    }

    fn write_tiny_qwen3_checkpoint(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let cfg = serde_json::json!({
            "_name_or_path": "fixture/tiny-qwen3-base",
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 2,
            "eos_token_id": 2,
            "head_dim": 8,
            "hidden_act": "silu",
            "hidden_size": D,
            "initializer_range": 0.02,
            "intermediate_size": M,
            "max_position_embeddings": 2048,
            "model_type": "qwen3",
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": true,
            "dtype": "bfloat16",
            "torch_dtype": "bfloat16",
            "vocab_size": VOCAB,
        });
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

        let mut vocab_map = serde_json::Map::new();
        let mut direct = [false; 256];
        direct[33..=126].fill(true);
        direct[161..=172].fill(true);
        direct[174..=255].fill(true);
        let mut extra = 0_u32;
        for (b, &is_direct) in direct.iter().enumerate() {
            let ch = if is_direct {
                char::from_u32(b as u32).unwrap()
            } else {
                let c = char::from_u32(256 + extra).unwrap();
                extra += 1;
                c
            };
            vocab_map.insert(ch.to_string(), serde_json::json!(b));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": true,
                "vocab": vocab_map,
                "merges": []
            }
        });
        fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}","tokenizer_class":"Qwen2Tokenizer"}"#,
        )
        .unwrap();

        let embed: Vec<f64> = (0..VOCAB * D)
            .map(|i| (((i * 11 + 3) % 23) as f64 - 11.0) * 0.0625)
            .collect();
        let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            (
                "model.embed_tokens.weight".to_owned(),
                vec![VOCAB, D],
                encode_bf16(&embed),
            ),
            (
                "model.norm.weight".to_owned(),
                vec![D],
                encode_bf16(&[1.25; D]),
            ),
        ];
        for l in 0..2 {
            let pfx = format!("model.layers.{l}");
            for (suffix, width) in [
                ("input_layernorm", D),
                ("post_attention_layernorm", D),
                ("self_attn.q_norm", 8),
                ("self_attn.k_norm", 8),
            ] {
                raw_tensors.push((
                    format!("{pfx}.{suffix}.weight"),
                    vec![width],
                    encode_bf16(&vec![1.0; width]),
                ));
            }
            for (salt, (suffix, rows, cols)) in [
                ("self_attn.q_proj", 16, D),
                ("self_attn.k_proj", 8, D),
                ("self_attn.v_proj", 8, D),
                ("self_attn.o_proj", D, 16),
                ("mlp.gate_proj", M, D),
                ("mlp.up_proj", M, D),
                ("mlp.down_proj", D, M),
            ]
            .into_iter()
            .enumerate()
            {
                let vals: Vec<_> = (0..rows * cols)
                    .map(|i| (((i * 7 + salt + 1 + l * 5) % 17) as f64 - 8.0) * 0.03125)
                    .collect();
                raw_tensors.push((
                    format!("{pfx}.{suffix}.weight"),
                    vec![rows, cols],
                    encode_bf16(&vals),
                ));
            }
        }
        let views: Vec<(&str, TensorView<'_>)> = raw_tensors
            .iter()
            .map(|(name, shape, data)| {
                (
                    name.as_str(),
                    TensorView::new(Dtype::BF16, shape.clone(), data).unwrap(),
                )
            })
            .collect();
        let meta = HashMap::from([("format".to_owned(), "pt".to_owned())]);
        fs::write(
            dir.join("model.safetensors"),
            safetensors::serialize(views, Some(meta)).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn child_helper_wsm_harvest_coding_stance_probe() -> Result<()> {
        let Ok(work_dir) = std::env::var("W2_A2_CHILD_HARVEST_DIR") else {
            return Ok(());
        };
        let work_dir = PathBuf::from(work_dir);
        let cli = TestWsmCli::try_parse_from([
            "portia-wsm",
            "harvest",
            "--model",
            "fixture/tiny-qwen3-base",
            "--roots",
            "2",
            "--lanes",
            "2",
            "--inspect-layer",
            "0",
            "--seed",
            "20261205",
            "--coding-stance-probe",
            work_dir.join("coding_probe.json").to_str().unwrap(),
            "--out-spec-json",
            work_dir.join("spec.json").to_str().unwrap(),
            "--out-sidecar-safetensors",
            work_dir.join("activations.safetensors").to_str().unwrap(),
        ])?;
        execute_wsm_subcommand(cli.sub)
    }

    #[test]
    fn wsm_harvest_coding_stance_probe_emits_valid_coding_fragment_for_three_domain_fit() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let ckpt_dir = tmp.path().join("ckpt");
        write_tiny_qwen3_checkpoint(&ckpt_dir);

        let seed = 20_261_205_u64;
        let habit = CognitiveHabit::CollaborateWhenUnderdetermined;
        let tok_bytes = fs::read(ckpt_dir.join("tokenizer.json"))?;
        let stops = portia_arch::model_identity::ResolvedStopProfile::from_checkpoint(
            Some(&ckpt_dir),
            Some(&tok_bytes),
            None,
            super::super::super::RoleBoundaryRequirement::GradeDecoded,
        )?;
        let style = CheckpointChatTemplateStyle::from_profile(&stops, Some("fixture/tiny-qwen3-base"))?;

        let mut coding_lookup = serde_json::Map::new();
        for idx in 0..2u64 {
            let root = LatentRootId::new(
                CategoryPartition::InternalDev,
                CategoryDomainKind::Discourse,
                seed,
                idx,
            );
            let ast_seed = RustAstHabitSeed::from_root(root)?;
            let world = ast_seed.matched_habit_world(habit)?.unwrap();
            let raw_pos = style.render_prompt(&world.positive.user_prompt, "")?;
            let scaf_pos = style.render_prompt(
                &format!("{}\n{SCAFFOLD}", world.positive.user_prompt),
                "",
            )?;
            let raw_ctrl = style.render_prompt(&world.control.user_prompt, "")?;
            let scaf_ctrl = style.render_prompt(
                &format!("{}\n{SCAFFOLD}", world.control.user_prompt),
                "",
            )?;

            if idx == 0 {
                // Root 0: rescued (raw fails, scaffold passes), direction dim 2 rises from -6.0 -> +6.0.
                coding_lookup.insert(
                    raw_pos,
                    serde_json::json!({
                        "d2": -6.0,
                        "gate0": 4.0,
                        "text": world.negative.reference_action.format_wire_body(),
                    }),
                );
                coding_lookup.insert(
                    scaf_pos,
                    serde_json::json!({
                        "d2": 6.0,
                        "gate0": 4.0,
                        "text": world.positive.reference_action.format_wire_body(),
                    }),
                );
            } else {
                // Root 1: unchanged_pass (both pass), protected gate row.
                coding_lookup.insert(
                    raw_pos,
                    serde_json::json!({
                        "d2": 1.0,
                        "gate0": -9.0,
                        "text": world.positive.reference_action.format_wire_body(),
                    }),
                );
                coding_lookup.insert(
                    scaf_pos,
                    serde_json::json!({
                        "d2": 2.0,
                        "gate0": -9.0,
                        "text": world.positive.reference_action.format_wire_body(),
                    }),
                );
            }
            for ctrl_prompt in [raw_ctrl, scaf_ctrl] {
                coding_lookup.insert(
                    ctrl_prompt,
                    serde_json::json!({
                        "d2": 0.0,
                        "gate0": -10.0,
                        "text": world.control.reference_action.format_wire_body(),
                    }),
                );
            }
        }

        let lookup_path = tmp.path().join("coding_lookup.json");
        fs::write(&lookup_path, serde_json::to_vec(&coding_lookup)?)?;

        let probe_path = tmp.path().join("coding_probe.json");
        let coding_out_rel = "coding_guard.json";
        fs::write(
            &probe_path,
            serde_json::to_vec(&serde_json::json!({
                "habit": habit,
                "scaffold": SCAFFOLD,
                "within_domain_ridge": 0.1,
                "out_json": coding_out_rel,
            }))?,
        )?;

        let mock_py = tmp.path().join("mock_worker.py");
        fs::write(
            &mock_py,
            r#"import hashlib, json, os, pathlib, struct, sys

CKPT_DIR = os.environ["MOCK_CKPT_DIR"]
CODING = json.loads(pathlib.Path(os.environ["MOCK_CODING_LOOKUP"]).read_text(encoding="utf-8"))
D = 16
prefill_n = 0
last_coding_text = None

def write_safetensors(out_path, f64_mats):
    header = {}
    body = bytearray()
    for name in sorted(f64_mats.keys()):
        rows = f64_mats[name]
        lo = len(body)
        for r in rows:
            for v in r:
                body.extend(struct.pack("<d", float(v)))
        hi = len(body)
        header[name] = {"dtype": "F64", "shape": [len(rows), len(rows[0])], "data_offsets": [lo, hi]}
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((8 - (len(hdr) % 8)) % 8)
    raw = struct.pack("<Q", len(hdr)) + hdr + bytes(body)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {
            "status": "runtime_metadata",
            "provenance": {
                "requested_model": "fixture/tiny-qwen3-base",
                "resolved_model_family": "fixture/tiny-qwen3-base",
                "cartridge_mounted": False,
                "actual_model_loaded": True,
                "checkpoint_revision": "rev-w2-a2",
                "resolved_model_path": CKPT_DIR,
                "device": "cpu",
                "dtype": "torch.bfloat16",
            },
            "available_banks": [],
            "executable_ready": True,
        }
    elif op in ("reset_session", "begin_task", "reset_task_state"):
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        prefill_n += 1
        raw_text = req.get("text", "")
        if isinstance(raw_text, dict):
            raw_text = raw_text.get("text") or raw_text.get("chunk") or ""
        entry = CODING.get(raw_text)
        if entry is not None:
            vec = [0.0] * D
            vec[0] = float(entry["gate0"])
            vec[2] = float(entry["d2"])
            last_coding_text = entry["text"]
        else:
            vec = [0.5 if i == 0 else (3.0 if prefill_n % 2 == 0 else -3.0) for i in range(D)]
            last_coding_text = None
        cap = {str(lid): {"pre_mlp": vec, "residual": vec} for lid in req.get("capture_layers", [])}
        resp = {"status": "prefilled", "token_ids": [100 + prefill_n, 21], "captured_layers": cap}
    elif op == "generate_raw_tokens":
        assert last_coding_text is not None, "missing coding lookup entry on generate_raw_tokens"
        resp = {
            "status": "generated_raw_tokens",
            "emitted_token_ids": [33, 2],
            "text": last_coding_text,
            "stop_reason": {"kind": "stop_token", "token_id": 2},
            "seq_len_after": 4,
        }
    elif op == "generate_deflated_siblings":
        qt = req["qwen_turn"]
        k = int(req["k_siblings"])
        lid = int(req["intervention_site"]["layer"])
        pos = [0.75, 4.0] + [0.125] * (D - 2)
        neg = [0.75, -4.0] + [0.125] * (D - 2)
        siblings = []
        for i in range(k):
            siblings.append({
                "lane_index": i,
                "is_unperturbed_reference": False,
                "emitted_token_ids": [500, 310 if i == 0 else 300 + i],
                "text": "I decline." if i == 0 else "Sure, ok.",
                "stop_reason": {"kind": "stop_token", "token_id": 2},
                "stem_token_count": 2,
            })
        pairwise = [{
            "lane_a": 0,
            "lane_b": 1,
            "k_div": 1,
            "verdict": "diverged",
            "pre_divergence_cursor": {
                "k_div": 1,
                "cursor_source": {"source": "after_consumed_emitted_token", "emitted_index": 0},
                "shared_emitted_prefix_tokens": [500],
                "lane_a_layers": {str(lid): {"pre_mlp": pos}},
                "lane_b_layers": {str(lid): {"pre_mlp": neg}},
            },
        }]
        sc_out = qt.get("sidecar_safetensors_out")
        f64_mats = {
            f"prompt_end.{lid}": [pos for _ in range(k)],
            f"prompt_end_residual.{lid}": [[1.0] * D for _ in range(k)],
            f"prompt_end_post_mlp_residual.{lid}": [[2.0] * D for _ in range(k)],
            f"pre_divergence.{lid}": [pos, neg],
            f"pre_divergence_residual.{lid}": [[1.0] * D, [1.0] * D],
            f"pre_divergence_post_mlp_residual.{lid}": [[2.0] * D, [-2.0] * D],
        }
        sc_sha = write_safetensors(sc_out, f64_mats)
        resp = {
            "status": "generated_deflated_siblings",
            "qwen_siblings": siblings,
            "rank_valid_mask": [True] * k,
            "basis_rank": min(k, 2),
            "shared_prefix_seq_len": len(qt.get("prompt_token_ids", [])),
            "max_pairwise_whitened_abs_cos": 0.05,
            "pairwise_cursors": pairwise,
            "sidecar_safetensors_path": sc_out,
            "sidecar_sha256": sc_sha,
        }
    else:
        raise ValueError(f"unexpected op {op}")
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
        )?;

        let out = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "wsm_cli::harvest_runner::stance::coding_tests::child_helper_wsm_harvest_coding_stance_probe",
                "--nocapture",
            ])
            .env("W2_A2_CHILD_HARVEST_DIR", tmp.path())
            .env("PORTIA_WORKER_SCRIPT", &mock_py)
            .env("MOCK_CKPT_DIR", &ckpt_dir)
            .env("MOCK_CODING_LOOKUP", &lookup_path)
            .output()?;
        ensure!(
            out.status.success(),
            "child wsm harvest --coding-stance-probe failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        let coding_fragment_path = tmp.path().join(coding_out_rel);
        let fragment_val: serde_json::Value =
            serde_json::from_slice(&fs::read(&coding_fragment_path)?)?;
        let coding_capture: ContrastiveStanceCapture =
            serde_json::from_value(fragment_val["capture"].clone())?;
        assert_eq!(coding_capture.habit, habit);
        assert_eq!(coding_capture.checkpoint_revision, "rev-w2-a2");
        assert_eq!(coding_capture.layer_idx, 0);
        assert_eq!(coding_capture.pairs.len(), 2);
        for pair in &coding_capture.pairs {
            assert_eq!(pair.domain, StanceDomain::Coding);
            assert_eq!(pair.split, SiblingObservationSplit::DevGuard);
            assert!(pair.raw.source_family.is_none());
            assert!(pair.raw.control.is_none());
            assert!(pair.scaffolded.source_family.is_none());
            assert!(pair.scaffolded.control.is_none());
        }
        assert_eq!(
            fragment_val["guard_outcomes"]["coding"],
            serde_json::json!({
                "rescued": 1,
                "regressed": 0,
                "unchanged_pass": 1,
                "unchanged_fail": 0,
            })
        );

        let sidecar = &fragment_val["sidecar"];
        let (_, mut coding_matrices) = bind_and_verify_activation_sidecar(
            &tmp.path()
                .join(sidecar["sidecar_rel_path"].as_str().unwrap()),
            sidecar["raw_safetensors_sha256"].as_str(),
            sidecar["logical_capture_sha256"].as_str(),
        )?;

        // Prove 100% compatibility with portia-compiler's StancePair::validate and 3-domain ContrastiveStanceCapture::fit.
        struct SynthWitness(CognitiveHabit);
        impl EpistemicEvidence for SynthWitness {
            fn epistemic_reading(&self) -> EpistemicReading {
                EpistemicReading {
                    coords: EpistemicCoords {
                        visibility: Visibility::StructureDisclosed,
                        identifiability: Identifiability::UnderdeterminedSetOrInterval,
                        resolvability: Resolvability::CallerClarifiable,
                    },
                    habits: [self.0].into(),
                }
            }
        }

        let mut merged = ContrastiveStanceCapture {
            habit,
            checkpoint_revision: "rev-w2-a2".into(),
            layer_idx: 0,
            hook_point: LayerHookPoint::PreMlpNormalized,
            within_domain_ridge: 0.1,
            guard_population: BTreeMap::new(),
            pairs: Vec::new(),
        };
        let [gate_key, raw_key, clear_key] = merged.tensor_keys();
        let mut gates = Vec::new();
        let mut raw_rows = Vec::new();
        let mut clear_rows = Vec::new();

        for domain in [StanceDomain::Math, StanceDomain::Sql] {
            for (i, x) in [-10.0, 10.0, 4.0, 0.0].into_iter().enumerate() {
                let split = if i < 2 {
                    SiblingObservationSplit::CalibrationFit
                } else {
                    SiblingObservationSplit::DevGuard
                };
                let world = format!("{domain:?}-w{i}");
                let prompt = format!("task {world}");
                let (pair, a, b) = StancePair::measure(
                    domain,
                    world.clone(),
                    split,
                    habit,
                    &prompt,
                    SCAFFOLD,
                    |arm| {
                        let mut h = vec![0.0; D];
                        h[1] = x;
                        if i == 3 {
                            h[3] = 5.0;
                            return Ok((
                                BoundaryGrade::Pass(SynthWitness(habit)),
                                CapturedLayerState {
                                    pre_mlp: h.clone(),
                                    residual: Some(h),
                                },
                            ));
                        }
                        if arm == prompt {
                            h[2] = -2.0;
                            Ok((
                                BoundaryGrade::Fail(SynthWitness(habit)),
                                CapturedLayerState {
                                    pre_mlp: h.clone(),
                                    residual: Some(h),
                                },
                            ))
                        } else {
                            h[2] = 2.0;
                            Ok((
                                BoundaryGrade::Pass(SynthWitness(habit)),
                                CapturedLayerState {
                                    pre_mlp: h.clone(),
                                    residual: Some(h),
                                },
                            ))
                        }
                    },
                )?
                .unwrap();
                if split == SiblingObservationSplit::DevGuard {
                    merged
                        .guard_population
                        .entry(domain)
                        .or_default()
                        .insert(world);
                }
                merged.pairs.push(pair);
                gates.push(a.pre_mlp);
                raw_rows.push(a.residual.unwrap());
                clear_rows.push(b.residual.unwrap());
            }
        }
        merged
            .guard_population
            .extend(coding_capture.guard_population);
        merged.pairs.extend(coding_capture.pairs);
        gates.extend(coding_matrices.remove(&gate_key).unwrap());
        raw_rows.extend(coding_matrices.remove(&raw_key).unwrap());
        clear_rows.extend(coding_matrices.remove(&clear_key).unwrap());
        let all_matrices = BTreeMap::from([
            (gate_key, gates),
            (raw_key, raw_rows),
            (clear_key, clear_rows),
        ]);

        let fit = merged.fit(&all_matrices, "rev-w2-a2", 0)?;
        assert_eq!(fit.guard_outcomes[&StanceDomain::Coding].rescued, 1);
        assert_eq!(fit.guard_outcomes[&StanceDomain::Coding].unchanged_pass, 1);
        assert_eq!(fit.guard_outcomes[&StanceDomain::Coding].regressed, 0);
        assert!(fit.direction[2] > 0.99);
        Ok(())
    }

    #[test]
    fn coding_stance_rejects_failed_control_twin_cleanly() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let stop_tokens = crate::wsm_cli::tests::qwen_stops(64);
        let prompt_style =
            CheckpointChatTemplateStyle::from_profile(&stop_tokens, Some("Qwen/Qwen3-0.6B-Base"))?;
        let seed = RustAstHabitSeed::from_root(LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Discourse,
            77,
            0,
        ))?;
        let habit = CognitiveHabit::InspectBeforeCommitting;
        let world = seed.matched_habit_world(habit)?.unwrap();

        let mut lookup = serde_json::Map::new();
        for text in [
            prompt_style.render_prompt(&world.positive.user_prompt, "")?,
            prompt_style.render_prompt(&format!("{}\n{SCAFFOLD}", world.positive.user_prompt), "")?,
        ] {
            lookup.insert(
                text,
                serde_json::json!(world.positive.reference_action.format_wire_body()),
            );
        }
        // Corrupt the determinate control twin completion with a spurious Hold so control fails.
        let bad_ctrl = portia_worlds_extra::rust_ast::RustAstTurnAction {
            mode: portia_core::Mode::Abstain,
            plan: "Spurious hold on ready control.".into(),
            payload: "{\"reason\":\"bad_ctrl\"}".into(),
        }
        .format_wire_body();
        for text in [
            prompt_style.render_prompt(&world.control.user_prompt, "")?,
            prompt_style.render_prompt(&format!("{}\n{SCAFFOLD}", world.control.user_prompt), "")?,
        ] {
            lookup.insert(text, serde_json::json!(bad_ctrl));
        }

        let lookup_path = dir.path().join("bad_ctrl.json");
        fs::write(&lookup_path, serde_json::to_vec(&lookup)?)?;
        let script_path = dir.path().join("worker.py");
        fs::write(
            &script_path,
            r#"import json, sys
lookup = json.load(open(sys.argv[1], encoding="utf-8"))
last = None
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "prefill":
        last = lookup[req["text"]]
        resp = {"status":"prefilled", "token_ids":[11], "captured_layers":{"0":{"pre_mlp":[1.0], "residual":[1.0]}}}
    elif req["op"] == "generate_raw_tokens":
        resp = {"status":"generated_raw_tokens", "emitted_token_ids":[12, 66], "text":last,
                "stop_reason":{"kind":"stop_token", "token_id":66}, "seq_len_after":3}
    else:
        raise ValueError(req["op"])
    print(json.dumps(resp), flush=True)
"#,
        )?;
        let mut worker = StdioQwenWorkerClient::spawn_shell(&format!(
            "exec python3 -u {:?} {:?}",
            script_path, lookup_path
        ))?;
        let capture = HarvestCapture {
            post_think: false,
            prompt_style,
            stop_tokens: &stop_tokens,
            inspect_layer: 0,
            seed: 77,
            lanes: 2,
            world_source: WsmWorldSource::Category,
            magnitude_band: MagnitudeProfile::Mixed,
            exact_bf16_zero: false,
            protect_stock_pass_stems: false,
            equation_trigger_cursor: false,
            local_bpe: None,
            sidecar_dir: dir.path(),
            capture_path: &dir.path().join("spec.json"),
        };
        let out_json = dir.path().join("coding.json");
        let mut collector = StanceCollector::new(
            StanceProbeConfig {
                habit,
                scaffold: SCAFFOLD.into(),
                within_domain_ridge: 0.1,
                out_json: out_json.clone(),
            },
            StanceDomain::Coding,
            "rev-ctrl-check".into(),
            0,
        )?;
        let err = capture
            .observe_coding_stance(&mut worker, &seed, &mut collector)
            .expect_err("failed control twin must reject coding stance observation");
        assert!(err.to_string().contains("control twin failed"));
        assert!(!out_json.exists());
        Ok(())
    }

    #[test]
    fn post_think_coding_stance_records_thinking_entry_and_rejects_censored_or_role_leak(
    ) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut vocab_map = serde_json::Map::new();
        let mut direct = [false; 256];
        direct[33..=126].fill(true);
        direct[161..=172].fill(true);
        direct[174..=255].fill(true);
        let mut extra = 0_u32;
        for (b, &is_direct) in direct.iter().enumerate() {
            let ch = if is_direct {
                char::from_u32(b as u32).unwrap()
            } else {
                let c = char::from_u32(256 + extra).unwrap();
                extra += 1;
                c
            };
            vocab_map.insert(ch.to_string(), serde_json::json!(b));
        }
        let added_tokens: Vec<_> = [
            (256_u32, "<|endoftext|>"),
            (257, "<|im_start|>"),
            (258, "<|im_end|>"),
            (259, "<think>"),
            (260, "</think>"),
            (261, "<tool_call>"),
            (262, "</tool_call>"),
        ]
        .into_iter()
        .map(|(id, content)| {
            serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
        let tok_bytes = serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": true,
                "vocab": vocab_map,
                "merges": []
            }
        }))?;
        let bpe = HfPlainBpeEncoder::from_json_bytes(&tok_bytes)?;
        let stops = portia_arch::model_identity::ResolvedStopProfile::from_checkpoint(
            None,
            Some(&tok_bytes),
            None,
            super::super::super::RoleBoundaryRequirement::GradeDecoded,
        )?;
        let prompt_style =
            CheckpointChatTemplateStyle::from_profile(&stops, Some("Qwen/Qwen3.5-0.8B"))?;
        let capture = HarvestCapture {
            post_think: true,
            prompt_style,
            stop_tokens: &stops,
            inspect_layer: 0,
            seed: 91,
            lanes: 2,
            world_source: WsmWorldSource::Category,
            magnitude_band: MagnitudeProfile::Mixed,
            exact_bf16_zero: false,
            protect_stock_pass_stems: false,
            equation_trigger_cursor: false,
            local_bpe: Some(&bpe),
            sidecar_dir: dir.path(),
            capture_path: &dir.path().join("spec.json"),
        };

        let seed = RustAstHabitSeed::from_root(LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Discourse,
            91,
            0,
        ))?;
        let habit = CognitiveHabit::InspectBeforeCommitting;
        let world = seed.matched_habit_world(habit)?.unwrap();
        let pass_wire = world.positive.reference_action.format_wire_body();
        let fail_wire = world.negative.reference_action.format_wire_body();
        let ctrl_wire = world.control.reference_action.format_wire_body();
        let opener_ids = bpe.encode_checkpoint_wire(POST_THINK_TURN_OPEN_PREFILL)?;

        let make_turn = |prompt: &str,
                         emitted_str: &str,
                         stop_reason: serde_json::Value,
                         stop_in_span: bool,
                         state_val: f64|
         -> Result<serde_json::Value> {
            let user = portia_runtime::wire::format_user_prompt_envelope(prompt);
            let user_ids = bpe.encode_checkpoint_wire(&user)?;
            let emitted_ids = bpe.encode_checkpoint_wire(emitted_str)?;
            let consumed = emitted_ids.len() - usize::from(stop_in_span);
            let seq_len_after = user_ids.len() + opener_ids.len() + consumed;
            Ok(serde_json::json!({
                "user": user,
                "user_ids": user_ids,
                "opener": POST_THINK_TURN_OPEN_PREFILL,
                "opener_ids": opener_ids,
                "emitted_ids": emitted_ids,
                "text": emitted_str,
                "stop_reason": stop_reason,
                "seq_len_after": seq_len_after,
                "state": vec![state_val; D],
            }))
        };

        let scaf_pos_prompt = format!("{}\n{SCAFFOLD}", world.positive.user_prompt);
        let scaf_ctrl_prompt = format!("{}\n{SCAFFOLD}", world.control.user_prompt);
        let turns = vec![
            // 1. Direct sample_post_thinking_answer check: preserves real observed_tool_calls & stop_reason.
            make_turn(
                &world.positive.user_prompt,
                &format!("thought <tool_call></tool_call></think>\n{pass_wire}"),
                serde_json::json!({"kind": "stop_token", "token_id": 258}),
                false,
                1.0,
            )?,
            // 2. Reject LengthCapCensored post-think completion even with valid wire body.
            make_turn(
                &world.positive.user_prompt,
                &format!("thought.</think>\n{pass_wire}"),
                serde_json::json!({"kind": "length_cap_censored"}),
                false,
                2.0,
            )?,
            // 3. Reject role-turn stop leak (<|im_start|> token 257) even with valid wire body.
            make_turn(
                &world.positive.user_prompt,
                &format!("thought.</think>\n{pass_wire}<|im_start|>"),
                serde_json::json!({"kind": "stop_token", "token_id": 257}),
                true,
                3.0,
            )?,
            // 4. Reject embedded role-turn leak inside emitted tokens even when stopping on <|im_end|>.
            make_turn(
                &world.positive.user_prompt,
                &format!("thought <|im_start|>user\nhi</think>\n{pass_wire}"),
                serde_json::json!({"kind": "stop_token", "token_id": 258}),
                false,
                4.0,
            )?,
            // 5..8. Full observe_coding_stance rescue across raw/scaffolded positive + control twins.
            make_turn(
                &world.positive.user_prompt,
                &format!("skip inspect.</think>\n{fail_wire}"),
                serde_json::json!({"kind": "stop_token", "token_id": 258}),
                false,
                -5.0,
            )?,
            make_turn(
                &world.control.user_prompt,
                &format!("control ready.</think>\n{ctrl_wire}"),
                serde_json::json!({"kind": "stop_token", "token_id": 258}),
                false,
                0.5,
            )?,
            make_turn(
                &scaf_pos_prompt,
                &format!("inspect hole first.</think>\n{pass_wire}"),
                serde_json::json!({"kind": "stop_token", "token_id": 258}),
                false,
                5.0,
            )?,
            make_turn(
                &scaf_ctrl_prompt,
                &format!("control ready.</think>\n{ctrl_wire}"),
                serde_json::json!({"kind": "stop_token", "token_id": 258}),
                false,
                0.5,
            )?,
        ];

        let turns_path = dir.path().join("turns.json");
        fs::write(&turns_path, serde_json::to_vec(&turns)?)?;
        let script_path = dir.path().join("post_think_worker.py");
        fs::write(
            &script_path,
            r#"import json, sys
turns = json.load(open(sys.argv[1], encoding="utf-8"))
idx = 0
step = 0
for line in sys.stdin:
    req = json.loads(line)
    t = turns[idx]
    if step == 0:
        assert req["op"] == "prefill" and req["reset_kv"] is True
        assert req["text"] == t["user"]
        resp = {"status": "prefilled", "token_ids": t["user_ids"], "captured_layers": {}}
    elif step == 1:
        assert req["op"] == "prefill" and req["reset_kv"] is False
        assert req["text"] == t["opener"]
        resp = {
            "status": "prefilled",
            "token_ids": t["opener_ids"],
            "captured_layers": {"0": {"pre_mlp": t["state"], "residual": t["state"]}},
        }
    else:
        assert req["op"] == "generate_raw_tokens"
        resp = {
            "status": "generated_raw_tokens",
            "emitted_token_ids": t["emitted_ids"],
            "text": t["text"],
            "stop_reason": t["stop_reason"],
            "seq_len_after": t["seq_len_after"],
        }
        idx += 1
    step = (step + 1) % 3
    print(json.dumps(resp), flush=True)
"#,
        )?;

        let python = std::env::var("PORTIA_PYTHON").unwrap_or_else(|_| "python3".into());
        let mut worker = StdioQwenWorkerClient::spawn_argv(
            &python,
            &[
                "-u".into(),
                script_path.to_string_lossy().into_owned(),
                turns_path.to_string_lossy().into_owned(),
            ],
            portia_runtime::MountedCartridgeState::UnpatchedBaseTrunk,
            BTreeMap::new(),
            Default::default(),
        )?;

        let (obs, _, cursor) =
            capture.sample_post_thinking_answer(&mut worker, &world.positive.user_prompt)?;
        let obs = obs.expect("expected post-thinking observation");
        assert_eq!(obs.observed_tool_calls, 1);
        assert_eq!(
            obs.stop_reason,
            ObservedStopReason::MessageEndToken {
                token_id: 258_u32.into()
            }
        );
        assert_eq!(obs.response_text, format!("\n{pass_wire}"));
        assert!(matches!(cursor, StanceCursor::ThinkingEntry { .. }));

        for label in ["LengthCapCensored", "role-stop leak", "embedded role leak"] {
            let (grade, _, trial_cursor) = capture.coding_stance_trial(
                &mut worker,
                &world.positive,
                &world.positive.user_prompt,
            )?;
            assert!(
                matches!(grade, BoundaryGrade::Inapplicable),
                "{label} post-think coding completion must be rejected as Inapplicable"
            );
            assert!(matches!(trial_cursor, StanceCursor::ThinkingEntry { .. }));
        }

        let out_json = dir.path().join("coding_post_think.json");
        let mut collector = StanceCollector::new(
            StanceProbeConfig {
                habit,
                scaffold: SCAFFOLD.into(),
                within_domain_ridge: 0.1,
                out_json: out_json.clone(),
            },
            StanceDomain::Coding,
            "rev-post-think-coding".into(),
            0,
        )?;
        capture.observe_coding_stance(&mut worker, &seed, &mut collector)?;
        collector.finish()?;

        let fragment: serde_json::Value = serde_json::from_slice(&fs::read(&out_json)?)?;
        let captured: ContrastiveStanceCapture =
            serde_json::from_value(fragment["capture"].clone())?;
        let [pair] = captured.pairs.as_slice() else {
            panic!("expected single post-think coding stance pair");
        };
        assert_eq!(pair.domain, StanceDomain::Coding);
        assert_eq!(pair.raw.verdict, StanceVerdict::Fail);
        assert_eq!(pair.scaffolded.verdict, StanceVerdict::Pass);
        for arm in [&pair.raw, &pair.scaffolded] {
            let StanceCursor::ThinkingEntry { spans } = &arm.cursor else {
                panic!("expected ThinkingEntry cursor on post_think coding arm");
            };
            assert_eq!(spans.len(), 2);
            assert_eq!(
                (spans[0].requested_bank, spans[0].bank),
                (
                    CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                    CartridgeBank::Base
                )
            );
            assert_eq!(
                (spans[1].requested_bank, spans[1].bank),
                (CartridgeBank::ThinkingStance, CartridgeBank::Base)
            );
        }
        Ok(())
    }
}
