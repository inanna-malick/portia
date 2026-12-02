use super::*;
use portia_arch::model_identity::{ResolvedStopProfile, RoleBoundaryRequirement};
use portia_compiler::{
    cartridge_compile::category_v2::stance_capture::StanceProbeConfig,
    discovery::epistemic::stance::{ContrastiveStanceCapture, StanceDomain},
};
use portia_core::domain::epistemic::CognitiveHabit;
use portia_worlds_extra::category::{
    reduction::quantitative::MatchedHabitWorld, synthesize_reference_reduction_observation,
    CategoryWorldSpec,
};
use serde_json::json;
use std::{fs, process::Command};

const SCAFFOLD: &str = "Check the evidence before committing.";
const WRONG: &str = "#### 999999999999999999999";
const HELPER: &str = r#"import json, sys
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

root = Path(sys.argv[1])
if len(sys.argv) == 2:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    t = Tokenizer(models.BPE({c:i for i,c in enumerate(alphabet)}, []))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens(["<|endoftext|>","<|im_start|>","<|im_end|>","<think>","</think>"])
    t.save(str(root / "tokenizer.json"))
    sys.exit(0)

t = Tokenizer.from_file(str(root / "tokenizer.json"))
arms = json.loads((root / "arms.json").read_bytes())
index = 0
step = 0
for line in sys.stdin:
    req = json.loads(line)
    arm = arms[index]
    if step < 2:
        assert req["op"] == "prefill" and req["bank"] == "Base"
        text = req["text"]
        assert text == arm["user" if step == 0 else "opener"]
        assert req["reset_kv"] == (step == 0)
        assert (req.get("capture_layers") or []) == ([] if step == 0 else [1])
        assert bool(req.get("capture_residual")) == (step == 1)
        ids = t.encode(text, add_special_tokens=False).ids
        if step == 0 and arm["bad_ack"]:
            ids = ids[:-1]
        prefix_len = len(ids) if step == 0 else prefix_len + len(ids)
        marker = 10 * (index + 1)
        states = {"1":{"pre_mlp":[marker], "residual":[marker+1]}} if step == 1 else {}
        response = {"status":"prefilled", "token_ids":ids, "captured_layers":states}
    else:
        assert req["op"] == "generate_raw_tokens"
        r = req.get("request",req)
        assert r["temperature"] == 0 and r["prefix_slot_id"] == "default"
        eos = t.token_to_id("<|im_end|>")
        assert eos in r["stop_token_ids"] and t.token_to_id("</think>") not in r["stop_token_ids"]
        completion = "check." + ("</think>" if arm["close"] else "") + "\n" + arm["answer"]
        ids = t.encode(completion, add_special_tokens=False).ids
        assert t.decode(ids, skip_special_tokens=False) == completion
        display = completion if arm["forged_display"] is None else "check.</think>\n" + arm["forged_display"]
        response = {"status":"generated_raw_tokens", "emitted_token_ids":ids, "text":display,
                    "stop_reason":{"kind":"stop_token","token_id":eos}, "seq_len_after":prefix_len+len(ids)+int(arm["bad_kv_length"])}
        index += 1
    step = (step + 1) % 3
    with (root / "journal").open("a") as f:
        print(req["op"], file=f)
    print(json.dumps(response), flush=True)
"#;

fn seed_pair(habit: CognitiveHabit) -> Result<(QuantitativeSeed, MatchedHabitWorld, HarvestPack)> {
    for index in 0..8 {
        let root = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Reduction,
            94,
            index,
        );
        let (twin, _) = generate_quantitative_twin(root, index as usize, MagnitudeProfile::Mixed)?;
        let seed = QuantitativeSeed::from_tape(&twin.left_tape)?;
        if let Some(pair) = seed.matched_habit_world(habit)? {
            return Ok((seed, pair, HarvestPack::of(&twin)));
        }
    }
    bail!("missing measured topology for habit {habit:?}")
}

fn reference(endpoint: &HabitEndpoint) -> String {
    let CategoryWorldSpec::Reduction(world) = &endpoint.world else {
        panic!("expected native reduction")
    };
    synthesize_reference_reduction_observation(world).response_text
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Trial {
    AllValid,
    NoThinkingClose,
    NoControlClose,
    FakeBlocker,
    WrongControlAnswer,
    IncorrectPrefillAck,
    IncorrectGeneratedKvLength,
}

fn exercise(habit: CognitiveHabit, trial: Trial) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let helper = dir.path().join("worker.py");
    fs::write(&helper, HELPER)?;
    let python = std::env::var("PORTIA_PYTHON").unwrap_or_else(|_| "python3".into());
    ensure!(
        Command::new(&python)
            .arg(&helper)
            .arg(dir.path())
            .status()?
            .success(),
        "creating ByteLevel checkpoint"
    );
    let bytes = fs::read(dir.path().join("tokenizer.json"))?;
    let bpe = HfPlainBpeEncoder::from_json_bytes(&bytes)?;
    let stops = ResolvedStopProfile::from_checkpoint(
        None,
        Some(&bytes),
        None,
        RoleBoundaryRequirement::GradeDecoded,
    )?;
    let capture = HarvestCapture {
        prompt_style: CheckpointChatTemplateStyle::from_profile(&stops, Some("Qwen/Qwen3.5-0.8B"))?,
        post_think: true,
        stop_tokens: &stops,
        inspect_layer: 1,
        seed: 94,
        lanes: 2,
        world_source: WsmWorldSource::Quantitative,
        magnitude_band: MagnitudeProfile::Mixed,
        exact_bf16_zero: false,
        protect_stock_pass_stems: false,
        equation_trigger_cursor: false,
        local_bpe: Some(&bpe),
        sidecar_dir: dir.path(),
        capture_path: &dir.path().join("out.json"),
    };
    let (seed, pair, pack) = seed_pair(habit)?;
    let positive = reference(&pair.positive);
    let control = reference(&pair.control);
    let tasks = [&pair.positive, &pair.control, &pair.positive, &pair.control];
    let mut prompts = Vec::new();
    let mut arms = Vec::new();
    for (index, endpoint) in tasks.iter().enumerate() {
        let task = &endpoint.prompt.user_prompt;
        let prompt = if index < 2 {
            task.to_owned()
        } else {
            format!("{task}\n{SCAFFOLD}")
        };
        let answer = match index {
            0 => WRONG,
            1 if trial == Trial::FakeBlocker => &positive,
            2 => &positive,
            3 if trial == Trial::WrongControlAnswer => WRONG,
            _ => &control,
        };
        let user = portia_runtime::wire::format_user_prompt_envelope(&prompt);
        arms.push(
            json!({"user":user, "opener":POST_THINK_TURN_OPEN_PREFILL, "answer":answer,
            "close":!matches!((trial,index), (Trial::NoThinkingClose, 0) | (Trial::NoControlClose, 1)),
            "bad_ack":trial==Trial::IncorrectPrefillAck && index==0,
            "bad_kv_length":trial==Trial::IncorrectGeneratedKvLength && index==2,
            "forged_display": (trial == Trial::WrongControlAnswer && index == 3).then_some(&control)}),
        );
        prompts.push(user);
    }
    fs::write(dir.path().join("arms.json"), serde_json::to_vec(&arms)?)?;
    let mut worker = StdioQwenWorkerClient::spawn_argv(
        &python,
        &[
            "-u".into(),
            helper.to_string_lossy().into_owned(),
            dir.path().to_string_lossy().into_owned(),
            "trial".into(),
        ],
        portia_runtime::MountedCartridgeState::UnpatchedBaseTrunk,
        BTreeMap::new(),
        Default::default(),
    )?;
    let out = dir.path().join("stance.json");
    let mut collector = StanceCollector::new(
        StanceProbeConfig {
            habit,
            scaffold: SCAFFOLD.into(),
            within_domain_ridge: 0.1,
            out_json: out.clone(),
        },
        StanceDomain::Math,
        "tiny-byte-bpe".into(),
        1,
    )?;
    let result = capture.observe_thinking_stance(
        &mut worker,
        &seed,
        pack,
        SiblingObservationSplit::CalibrationFit,
        &mut collector,
    );
    if trial == Trial::IncorrectPrefillAck {
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("different thinking prefix"));
        return Ok(());
    }
    if trial == Trial::IncorrectGeneratedKvLength {
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("generation KV length"));
        assert!(!out.exists());
        return Ok(());
    }
    let omission = result?;
    if trial != Trial::AllValid {
        let skipped = omission.context("expected an explicit rejected fit world")?;
        assert_eq!(
            skipped.reason,
            if matches!(trial, Trial::NoThinkingClose | Trial::NoControlClose) {
                QuantitativeStanceOmissionReason::UnscoreableCompletion
            } else {
                QuantitativeStanceOmissionReason::NoQualifiedRescue
            }
        );
        assert_eq!(skipped.habit, habit);
        assert_eq!(skipped.root, seed.root);
        assert!(collector
            .finish()
            .unwrap_err()
            .to_string()
            .contains("no oracle-confirmed"));
        assert!(!out.exists());
        return Ok(());
    }
    assert!(omission.is_none());
    collector.finish()?;
    assert_eq!(
        fs::read_to_string(dir.path().join("journal"))?,
        "prefill\nprefill\ngenerate_raw_tokens\n".repeat(4)
    );
    let fragment: serde_json::Value = serde_json::from_slice(&fs::read(&out)?)?;
    let captured: ContrastiveStanceCapture = serde_json::from_value(fragment["capture"].clone())?;
    let [row] = captured.pairs.as_slice() else {
        panic!("expected one measured world")
    };
    assert_eq!(row.raw.verdict, StanceVerdict::Fail);
    assert_eq!(row.scaffolded.verdict, StanceVerdict::Pass);
    let root = &seed.root;
    assert_eq!(
        row.world_id,
        format!(
            "{}/{}/{}/{}",
            root.partition, root.domain, root.root_seed, root.root_index
        )
    );
    for (index, arm) in [&row.raw, &row.scaffolded].into_iter().enumerate() {
        let twin = arm.control.as_ref().unwrap();
        assert_eq!(arm.source_family.as_ref(), Some(&pair.family));
        assert_eq!(arm.physical_pack.as_deref(), Some(pack.slug()));
        assert_eq!(twin.source_family, pair.family);
        assert_eq!(twin.world_id, world_digest(&pair.control)?);
        assert_eq!(twin.verdict, StanceVerdict::Pass);
        assert_eq!(arm.epistemic, pair.positive.reading);
        assert_eq!(twin.epistemic, pair.control.reading);
        for (i, cursor) in [&arm.cursor, &twin.cursor].into_iter().enumerate() {
            let StanceCursor::ThinkingEntry { spans } = cursor else {
                panic!("missing thinking opener")
            };
            let [user, opener] = spans.as_slice() else {
                panic!("expected the two physical prefix spans")
            };
            assert_eq!(
                (user.requested_bank, user.bank),
                (
                    CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
                    CartridgeBank::Base
                )
            );
            assert_eq!(
                (opener.requested_bank, opener.bank),
                (CartridgeBank::ThinkingStance, CartridgeBank::Base)
            );
            assert_eq!(
                bpe.decode_checkpoint_wire(&user.token_ids)?,
                prompts[index * 2 + i]
            );
            assert_eq!(
                bpe.decode_checkpoint_wire(&opener.token_ids)?,
                POST_THINK_TURN_OPEN_PREFILL
            );
        }
    }
    let sidecar = &fragment["sidecar"];
    let (_, rows) = bind_and_verify_activation_sidecar(
        &dir.path()
            .join(sidecar["sidecar_rel_path"].as_str().unwrap()),
        sidecar["raw_safetensors_sha256"].as_str(),
        sidecar["logical_capture_sha256"].as_str(),
    )?;
    assert_eq!(rows["stance.raw_pre_mlp.1"], [[10.]]);
    assert_eq!(rows["stance.raw_residual.1"], [[11.]]);
    assert_eq!(rows["stance.scaffolded_residual.1"], [[31.]]);
    Ok(())
}

#[test]
fn post_thinking_worker_records_four_real_prefixes_for_each_precommitment_habit() -> Result<()> {
    for (habit, _) in CognitiveHabit::PRECOMMITMENT {
        exercise(habit, Trial::AllValid)?;
    }
    Ok(())
}

#[test]
fn post_thinking_worker_rejects_incomplete_thoughts_false_blockers_and_altered_controls(
) -> Result<()> {
    for trial in [
        Trial::NoThinkingClose,
        Trial::NoControlClose,
        Trial::FakeBlocker,
        Trial::WrongControlAnswer,
        Trial::IncorrectPrefillAck,
        Trial::IncorrectGeneratedKvLength,
    ] {
        exercise(CognitiveHabit::HoldOnHardBlocker, trial)?;
    }
    Ok(())
}

#[test]
fn post_thinking_worker_mounts_only_the_four_scoped_entry_habits() -> Result<()> {
    use portia_arch::wire::deployment::BankProtocol;
    use portia_compiler::ir::{regalloc::allocate_neural_registers, Locus, Organ};
    use portia_compiler::numerics::sod::ChordalAngleRad;
    use std::collections::BTreeSet;

    let pivot = 2;
    let motor = Locus::new()
        .drives(Organ::ResidualRotation {
            layer: LayerIndex::new(pivot),
            target_dir: vec![1.],
            angle: ChordalAngleRad::try_new(supervision::MOTOR_ANGLE)?,
        })
        .named("isolate_distractors");
    let (legacy, kind, routing, legacy_width) = mount_habits(Some((motor.clone(), 1)), pivot, false)?;
    assert_eq!(
        kind,
        CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 2 }
        }
    );
    assert_eq!(legacy_width, 2);
    assert!(routing.is_none());
    let legacy_stages = legacy.capture_plan()?.stages;
    let [legacy_stage] = legacy_stages.as_slice() else {
        panic!("expected one stock motor stage")
    };
    assert_eq!(legacy_stage.mount, MountPolicy::PermanentStatic);
    assert_eq!(legacy_stage.receiver_groups.len(), 1);

    let bank = CartridgeBank::ThinkingStance;
    let (combined, kind, routing, width) = mount_habits(Some((motor, 1)), pivot, true)?;
    assert_eq!(kind, CircuitPlacementKind::DynamicRuntimeSpan);
    assert_eq!(width, legacy_width + 8);
    let policy = routing.context("Post habit circuit lacks its bank routing plan")?;
    assert_eq!(policy.protocol, BankProtocol::QwenPostThinkDirect);
    assert_eq!(policy.steered_banks, BTreeSet::from([bank]));
    assert_eq!(
        policy.declared_base_passthrough_banks,
        BankProtocol::QwenPostThinkDirect
            .reachable_banks()
            .difference(&BTreeSet::from([bank]))
            .copied()
            .collect()
    );

    let allocated = allocate_neural_registers(&combined, width)?;
    assert_eq!(allocated.coalesced_groups.len(), 5);
    assert_eq!(allocated.max_widened_slots_used, width);
    assert!(allocate_neural_registers(&combined, width - 1).is_err());
    let expected = BTreeSet::from([
        "thinking_entry/collaborate_when_underdetermined",
        "thinking_entry/hold_on_hard_blocker",
        "thinking_entry/isolate_distractors",
        "thinking_entry/trust_verified_outliers",
    ]);
    let mut thinking_labels = BTreeSet::new();
    let mut thinking_groups = BTreeSet::new();
    for leaf in &allocated.allocated_wires {
        assert_eq!(leaf.host_mlp_layer, pivot);
        assert_eq!(leaf.rel_slot_hi - leaf.rel_slot_lo, 2);
        if leaf.span.mount == MountPolicy::PermanentStatic {
            assert_eq!(leaf.label, "isolate_distractors");
            assert_eq!(leaf.rel_slot_lo, 0);
        } else {
            assert_eq!(leaf.span.mount, MountPolicy::DynamicBank(bank));
            assert!(leaf.rel_slot_lo >= legacy_width);
            thinking_labels.insert(leaf.label.as_str());
            thinking_groups.insert(leaf.coalesce_group_id);
        }
    }
    assert_eq!(thinking_labels, expected);
    let capture = combined.capture_plan()?;
    assert_eq!(capture.all_triggers.len(), 5);
    assert_eq!(capture.stages.len(), 2);
    assert!(capture
        .stages
        .iter()
        .all(|s| s.predecessor_groups.is_empty()));
    let stage = capture
        .stages
        .iter()
        .find(|s| s.mount == MountPolicy::DynamicBank(bank))
        .unwrap();
    assert_eq!(stage.triggers.len(), 4);
    assert!(stage
        .triggers
        .iter()
        .all(|&(_, layer)| layer == LayerIndex::new(pivot)));
    assert_eq!(stage.receiver_groups, thinking_groups);
    let motor_stage = capture
        .stages
        .iter()
        .find(|s| s.mount == MountPolicy::PermanentStatic)
        .unwrap();
    assert_eq!(motor_stage.receiver_groups, legacy_stage.receiver_groups);
    Ok(())
}
