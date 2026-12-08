use super::exo_wire::arb_exo_sampling_params;
use super::{
    arb_d1_experiment_arm, arb_exo_anchor_kind, arb_exo_patchable_token_id, arb_exo_role_stance,
    arb_hostile_tml_string, arb_nonempty_hostile_string, arb_nonempty_rel_path,
    arb_tml_reasoning_effort, arb_trimmed_id_string,
};
use crate::coords::{ExoPatchableTokenId, VisitStepIndex};
use crate::exo::{
    CaptureSpecItem, CaptureSpecManifest, NamedTokenSpan, PatchEvalArmSpec, PatchEvalArmWeights,
    PatchEvalPromptItem, PatchEvalSpecManifest, PatchEvalTargetSpec,
};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;
use std::collections::BTreeMap;

fn arb_named_token_span() -> BoxedStrategy<NamedTokenSpan> {
    let kind = prop_oneof![
        Just("goal_clause_0".to_string()),
        Just("self_prev_edits".to_string()),
        Just("live_traceback".to_string()),
        arb_nonempty_hostile_string(),
    ];
    (kind, 0usize..=1_024, 0usize..=256)
        .prop_map(|(span_kind, start_token, len)| NamedTokenSpan {
            span_kind,
            start_token,
            end_token: start_token + len,
        })
        .boxed()
}

fn arb_capture_spec_item() -> BoxedStrategy<CaptureSpecItem> {
    let prompt_ids = proptest::collection::vec(
        arb_exo_patchable_token_id().prop_map(ExoPatchableTokenId::get),
        0..=6,
    );
    (
        (
            arb_nonempty_hostile_string(),
            arb_trimmed_id_string(),
            prop::option::of(arb_hostile_tml_string()),
            prompt_ids,
            proptest::collection::vec(arb_named_token_span(), 0..=3),
            proptest::collection::vec(arb_exo_anchor_kind(), 0..=4),
            proptest::collection::vec(0usize..=128, 0..=3),
            prop::option::of(0usize..=512),
            arb_tml_reasoning_effort(),
            prop::option::of(arb_exo_sampling_params()),
        ),
        (
            prop::option::of(arb_trimmed_id_string()),
            prop::option::of(arb_trimmed_id_string()),
            prop::option::of(arb_exo_role_stance()),
            prop::option::of(0i32..=32),
            prop::option::of(-1i32..=2),
            prop::option::of(any::<bool>()),
            prop::option::of(any::<bool>()),
            prop::option::of(arb_hostile_tml_string()),
        ),
    )
        .prop_map(
            |(
                (
                    item_id,
                    habitat,
                    prompt_wire,
                    prompt_token_ids,
                    named_token_spans,
                    anchor_kinds,
                    anchor_token_offsets,
                    rollout_max_tokens,
                    effort,
                    sampling,
                ),
                (
                    parent_item_id,
                    actor_id,
                    role_stance,
                    turn_seq,
                    exit_code,
                    mutated,
                    h0_pass,
                    obs_preview,
                ),
            )| CaptureSpecItem {
                item_id,
                habitat,
                prompt_wire,
                prompt_token_ids,
                named_token_spans,
                anchor_kinds,
                anchor_token_offsets,
                rollout_max_tokens,
                effort,
                sampling,
                parent_item_id,
                actor_id,
                role_stance,
                turn_seq,
                exit_code,
                mutated,
                h0_pass,
                obs_preview,
            },
        )
        .boxed()
}

/// Generates capture manifests with one to three items and site steps drawn from `0..48`.
/// Each named token span starts at or before its end.
pub fn arb_capture_spec_manifest() -> BoxedStrategy<CaptureSpecManifest> {
    let site_steps = proptest::collection::btree_set(0usize..48, 0..=6)
        .prop_map(|s| s.into_iter().map(VisitStepIndex).collect::<Vec<_>>());
    (
        proptest::collection::vec(arb_capture_spec_item(), 1..=3),
        proptest::collection::vec(arb_exo_anchor_kind(), 0..=5),
        arb_nonempty_rel_path(),
        site_steps,
        prop::option::of(any::<u64>()),
    )
        .prop_map(
            |(items, anchor_kinds, out_dir, site_steps, seed)| CaptureSpecManifest {
                items,
                anchor_kinds,
                out_dir,
                site_steps,
                seed,
            },
        )
        .boxed()
}

fn arb_patch_eval_arm_weights() -> BoxedStrategy<PatchEvalArmWeights> {
    prop_oneof![
        Just(PatchEvalArmWeights::UnpatchedStock),
        (arb_nonempty_rel_path(), any::<bool>()).prop_map(|(safetensors_path, is_delta)| {
            PatchEvalArmWeights::SafetensorsOverlay {
                safetensors_path,
                is_delta,
            }
        }),
        arb_nonempty_rel_path()
            .prop_map(|manifest_path| PatchEvalArmWeights::CartridgeManifest { manifest_path }),
    ]
    .boxed()
}

fn arb_patch_eval_prompt_item() -> BoxedStrategy<PatchEvalPromptItem> {
    (
        arb_nonempty_hostile_string(),
        arb_trimmed_id_string(),
        arb_hostile_tml_string(),
        prop::option::of(1usize..=256),
        arb_tml_reasoning_effort(),
        prop::option::of(arb_exo_sampling_params()),
        prop::option::of(arb_hostile_tml_string()),
        proptest::collection::vec(arb_nonempty_hostile_string(), 0..=2),
        prop::option::of(arb_nonempty_hostile_string()),
        proptest::collection::vec(arb_named_token_span(), 0..=3),
    )
        .prop_map(
            |(
                item_id,
                habitat,
                prompt_wire,
                max_new_tokens,
                effort,
                sampling,
                expected_substring,
                expected_any_substrings,
                forbidden_substring,
                named_token_spans,
            )| PatchEvalPromptItem {
                item_id,
                habitat,
                prompt_wire,
                max_new_tokens,
                effort,
                sampling,
                expected_substring,
                expected_any_substrings,
                forbidden_substring,
                named_token_spans,
            },
        )
        .boxed()
}

/// Generates patch-evaluation manifests targeting either prompts or gym tasks.
/// Each experiment arm uses stock weights, a safetensors overlay, or a cartridge manifest.
pub fn arb_patch_eval_spec_manifest() -> BoxedStrategy<PatchEvalSpecManifest> {
    let arm_spec = (
        arb_patch_eval_arm_weights(),
        prop::option::of(arb_hostile_tml_string()),
        prop::option::of(prop_oneof![
            Just(crate::exo::ExoWireProfile::LegacyJson),
            Just(crate::exo::ExoWireProfile::NativeSympathetic),
            Just(crate::exo::ExoWireProfile::TmlNativeBash),
            Just(crate::exo::ExoWireProfile::TmlNativeTools),
        ]),
    )
        .prop_map(|(weights, description, wire_profile)| PatchEvalArmSpec {
            wire_profile,
            weights,
            description,
        });
    let arms = proptest::collection::btree_map(
        arb_d1_experiment_arm().prop_map(|a| a.as_str().to_string()),
        arm_spec,
        1..=4,
    )
    .prop_map(|m: BTreeMap<String, PatchEvalArmSpec>| m);
    let target = prop_oneof![
        3 => proptest::collection::vec(arb_patch_eval_prompt_item(), 1..=3)
            .prop_map(|prompts| PatchEvalTargetSpec::Prompts { prompts }),
        2 => (
            proptest::collection::vec(arb_trimmed_id_string(), 1..=3),
            prop::option::of(1usize..=64),
        )
            .prop_map(|(task_ids, max_turns)| PatchEvalTargetSpec::GymTasks {
                task_ids,
                max_turns,
            }),
    ];
    let site_steps = proptest::collection::btree_set(0usize..48, 0..=6)
        .prop_map(|s| s.into_iter().map(VisitStepIndex).collect::<Vec<_>>());
    (
        arms,
        target,
        any::<u64>(),
        prop::option::of(arb_nonempty_rel_path()),
        proptest::collection::vec(arb_exo_anchor_kind(), 0..=5),
        site_steps,
    )
        .prop_map(
            |(arms, tasks_or_prompts, seed, out_dir, anchor_kinds, site_steps)| {
                PatchEvalSpecManifest {
                    arms,
                    tasks_or_prompts,
                    seed,
                    out_dir,
                    anchor_kinds,
                    site_steps,
                }
            },
        )
        .boxed()
}
