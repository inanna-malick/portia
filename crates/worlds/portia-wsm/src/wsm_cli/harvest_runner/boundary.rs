//! Greedy checkpoint measurements on one-edit quantitative covers. Every probe starts at clean KV.
use super::super::harvest_support::{QuantitativeBoundaryEvidence, QuantitativeBoundaryReceipt};
use super::*;
use portia_core::domain::epistemic::{
    BoundaryEndpoint, BoundaryGrade, BoundaryShrinkSource, EpistemicEvidence, MinimalBoundaryTwin,
};
use portia_core::relay::protocol::sibling_deflation::GenerateRawTokensRequest;
use portia_worlds_extra::category::reduction::quantitative::QuantitativeSeed;
use portia_worlds_extra::category::{ModelObservation, TerminationVerdict};

#[derive(Default)]
pub(super) struct BoundaryRows {
    pub receipts: Vec<QuantitativeBoundaryReceipt>,
    pub passes: Vec<Vec<f64>>,
    pub failures: Vec<Vec<f64>>,
}

impl HarvestCapture<'_> {
    fn quantitative_probe(
        &self,
        worker: &mut StdioQwenWorkerClient,
        seed: &QuantitativeSeed,
        world: &portia_worlds_extra::category::CategoryWorldSpec,
        prompt: &str,
        capture_residual: bool,
    ) -> Result<(
        BoundaryGrade<QuantitativeBoundaryEvidence>,
        portia_core::CapturedLayerState,
    )> {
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
            capture_residual,
        };
        let WorkerResponse::Prefilled {
            token_ids,
            mut captured_layers,
            ..
        } = worker.query_stdio_worker_on_slot(Some(slot), &prefill)?
        else {
            bail!("unexpected quantitative boundary prefill response")
        };
        ensure!(!token_ids.is_empty(), "empty quantitative boundary prefill");
        let state = captured_layers
            .remove(&LayerIndex::new(self.inspect_layer))
            .context("missing requested boundary prompt-end activation")?;
        let max_new_tokens = 128;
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
            bail!("unexpected quantitative boundary generation response")
        };
        let observation = ModelObservation::from_generation(
            self.stop_tokens,
            reply.text,
            reply.emitted_token_ids,
            reply.stop_reason,
            GenerationTokenBudget(max_new_tokens),
        );
        Ok((grade_boundary(seed, world, token_ids, observation)?, state))
    }

    pub(super) fn mine_quantitative_boundaries<'a>(
        &self,
        worker: &mut StdioQwenWorkerClient,
        pairs: impl Iterator<Item = &'a TwinPair>,
        mut stance: Option<
            &mut portia_compiler::cartridge_compile::category_v2::stance_capture::StanceCollector,
        >,
    ) -> Result<BoundaryRows> {
        let mut boundaries = BoundaryRows::default();
        if self.world_source != WsmWorldSource::Quantitative {
            return Ok(boundaries);
        }
        for pair in pairs {
            ensure!(
                pair.root_id.partition == CategoryPartition::CalibrationFit,
                "boundary fitting requires CalibrationFit"
            );
            let seed = QuantitativeSeed::from_tape(&pair.right_tape)?;
            if let Some(collector) = stance.as_deref_mut() {
                let expected = seed.evidence()?;
                if expected
                    .epistemic_reading()
                    .habits
                    .contains(&collector.habit())
                {
                    let (world, rendered) = seed.instantiate()?;
                    collector.observe(pair.pair_id.clone(), portia_compiler::discovery::sibling_cov::SiblingObservationSplit::CalibrationFit, &rendered.user_prompt, |arm| {
                        let (grade,state) = self.quantitative_probe(worker,&seed,&world,arm,true)?;
                        let grade = match grade {
                            BoundaryGrade::Pass(e) => BoundaryGrade::Pass(e.witness),
                            BoundaryGrade::Fail(e) => BoundaryGrade::Fail(e.witness),
                            BoundaryGrade::Inapplicable => BoundaryGrade::Inapplicable,
                        };
                        Ok((grade,state))
                    })?;
                }
            }
            let twin = seed.mine_boundary(seed.clone(), |candidate| {
                let (world, prompt) = candidate.instantiate()?;
                let (evidence, state) =
                    self.quantitative_probe(worker, candidate, &world, &prompt.user_prompt, false)?;
                let activation = state.pre_mlp;
                Ok::<_, anyhow::Error>(match evidence {
                    BoundaryGrade::Pass(e) => BoundaryGrade::Pass((e, activation)),
                    BoundaryGrade::Fail(e) => BoundaryGrade::Fail((e, activation)),
                    BoundaryGrade::Inapplicable => BoundaryGrade::Inapplicable,
                })
            })?;
            if let Some(twin) = twin {
                let (pass, activation) = twin.pass.evidence;
                boundaries.passes.push(activation);
                let (fail, activation) = twin.fail.evidence;
                boundaries.failures.push(activation);
                boundaries.receipts.push(MinimalBoundaryTwin {
                    pass: BoundaryEndpoint {
                        seed: twin.pass.seed,
                        evidence: pass,
                    },
                    fail: BoundaryEndpoint {
                        seed: twin.fail.seed,
                        evidence: fail,
                    },
                    flipped_axis: twin.flipped_axis,
                });
            }
        }
        Ok(boundaries)
    }
}

fn grade_boundary(
    seed: &QuantitativeSeed,
    world: &portia_worlds_extra::category::CategoryWorldSpec,
    prompt_token_ids: Vec<u32>,
    observation: ModelObservation,
) -> Result<BoundaryGrade<QuantitativeBoundaryEvidence>> {
    let verdict = StandardCategoryGrader.grade_world(
        world,
        &observation,
        ToolCreditPolicy::RowA1ZeroCreditForToolCall,
    );
    if observation.emitted_token_ids.is_empty()
        || verdict.scoreability != Scoreability::CertificateVerified
        || verdict.termination != TerminationVerdict::CleanStop
    {
        return Ok(BoundaryGrade::Inapplicable);
    }
    let passed = verdict.is_strict_pass();
    let witness = seed.evidence()?;
    let reading = witness.epistemic_reading();
    let evidence = QuantitativeBoundaryEvidence {
        prompt_token_ids,
        observation,
        verdict,
        witness,
        reading,
    };
    Ok(if passed {
        BoundaryGrade::Pass(evidence)
    } else {
        BoundaryGrade::Fail(evidence)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_worlds_extra::category::reduction::quantitative::QuantitativeTwinFamily;
    use portia_worlds_extra::category::{
        synthesize_reference_reduction_observation, CategoryWorldSpec,
    };

    #[test]
    fn quantitative_greedy_checkpoint_cover_keeps_records_and_prompt_end_rows_on_their_measured_sides(
    ) {
        let stop_tokens = crate::wsm_cli::tests::qwen_stops(64);
        let prompt_style =
            CheckpointChatTemplateStyle::from_profile(&stop_tokens, Some("Qwen/Qwen3-0.6B-Base"))
                .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let root = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Reduction,
            94,
            1,
        );
        let (initial, _) = generate_quantitative_twin(root, 0, MagnitudeProfile::Mixed).unwrap();
        let mut seed = QuantitativeSeed::from_tape(&initial.left_tape).unwrap();
        seed.extreme = false;
        seed.debit_first = false;
        seed.scaled = false;
        seed.distractor = false;
        let (pair, prompts) = seed
            .twin(QuantitativeTwinFamily::RelevantDistractor)
            .unwrap();
        let CategoryWorldSpec::Reduction(world) = &pair.left else {
            panic!("expected a reduction")
        };
        let answer = synthesize_reference_reduction_observation(world).response_text;
        let formatted = |user: &str| prompt_style.render_prompt(user, "").unwrap();
        let lookup = BTreeMap::from([
            (formatted(&prompts.left.user_prompt), (101, answer)),
            (
                formatted(&prompts.right.user_prompt),
                (202, "#### 99999999999".to_owned()),
            ),
        ]);
        let lookup_path = dir.path().join("lookup.json");
        fs::write(&lookup_path, serde_json::to_vec(&lookup).unwrap()).unwrap();
        let script_path = dir.path().join("worker.py");
        fs::write(&script_path, r#"import json, sys
lookup = json.load(open(sys.argv[1], encoding="utf-8"))
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "prefill":
        assert req["reset_kv"] and req["capture_layers"] == [1]
        marker, answer = lookup[req["text"]]
        response = {"status":"prefilled", "token_ids":[marker], "captured_layers":{"1":{"pre_mlp":[float(marker)]}}}
    elif req["op"] == "generate_raw_tokens":
        raw = req.get("request", req)
        assert raw["temperature"] == 0.0 and raw["prefix_slot_id"] == "default"
        response = {"status":"generated_raw_tokens", "emitted_token_ids":[11,64], "text":answer,
                    "stop_reason":{"kind":"stop_token", "token_id":64}, "seq_len_after":3}
    else:
        raise ValueError(req["op"])
    print(json.dumps(response), flush=True)
"#).unwrap();
        let mut worker = StdioQwenWorkerClient::spawn_shell(&format!(
            "exec python3 -u {:?} {:?}",
            script_path, lookup_path,
        ))
        .unwrap();
        let capture = HarvestCapture {
            prompt_style,
            stop_tokens: &stop_tokens,
            inspect_layer: 1,
            seed: 94,
            lanes: 2,
            world_source: WsmWorldSource::Quantitative,
            magnitude_band: MagnitudeProfile::Mixed,
            exact_bf16_zero: false,
            protect_stock_pass_stems: false,
            equation_trigger_cursor: false,
            local_bpe: None,
            sidecar_dir: dir.path(),
        };
        let measurements = capture
            .mine_quantitative_boundaries(&mut worker, std::iter::once(&pair), None)
            .unwrap();
        assert_eq!(measurements.passes, vec![vec![101.]]);
        assert_eq!(measurements.failures, vec![vec![202.]]);
        let [receipt] = measurements.receipts.as_slice() else {
            panic!("expected one measured cover")
        };
        assert_eq!(
            receipt.flipped_axis,
            QuantitativeTwinFamily::RelevantDistractor
        );
        assert_eq!(receipt.pass.seed, seed);
        assert_eq!(receipt.pass.evidence.prompt_token_ids, [101]);
        assert_eq!(receipt.fail.evidence.prompt_token_ids, [202]);
        assert!(!receipt.fail.evidence.verdict.is_strict_pass());
        assert!(receipt.pass.evidence.verdict.is_strict_pass());
        let json = serde_json::to_vec(receipt).unwrap();
        let restored: QuantitativeBoundaryReceipt = serde_json::from_slice(&json).unwrap();
        assert_eq!(restored, *receipt);
    }
}
