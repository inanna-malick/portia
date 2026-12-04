"""Checkpoint topology for synthetic SQL plan fixtures consumed by Python solvers."""
from __future__ import annotations


def post_think_framing():
    return dict(kind="post_think_direct", step_zero_induction_ledges=[], step_zero_obligation_diodes=[],
                sentence_period_diode=dict(promote_token_id=13, newline_family_token_ids=[198],
                                           manager_subtract_scale=1.0, base_amp=1.0),
                readonly_plan_step0_diode=None)


def as_sql_plan(recipe, *, family="Qwen/Qwen3.5-0.8B-Base", sidecar_bindings=()):
    interleaved = "Qwen3.5" in family
    layers = max(recipe.get("target_layer", 0), recipe.get("aux_layer") or 0) + 1
    schedule = ["gated_delta_net" if interleaved and i % 4 != 3 else "full_gqa" for i in range(layers)]
    return {
        "schema_version": "portia-circuit-plan-v2",
        "placement": {"placement_kind": "dynamic_runtime_span"},
        "topology": {
            "compatibility": {
                "canonical_model_family": family,
                "checkpoint_config_sha256": "1" * 64,
                "tokenizer_sha256": "2" * 64,
                "compute_dtype": "bfloat16",
            },
            "rmsnorm_convention": "one_plus_offset" if interleaved else "direct_weight",
            "query_layout": "interleaved_output_gate" if interleaved else "plain",
            "layer_attention_kinds": schedule,
            "tie_word_embeddings": True,
            "passthrough_rotary_dim": 0,
        },
        "domain_spec": {"domain": "sql", **recipe},
        "sidecar_bindings": list(sidecar_bindings),
    }


def recorded_turns(turns, world_ids, result_selectors):
    """Write the per-turn ranges and Result cursor receipts for a synthetic capture."""
    receipts = []
    turns = sorted(turns, key=lambda turn: turn[2])
    for (rule, mode, start), end in zip(turns, [turn[2] for turn in turns[1:]] + [len(world_ids)], strict=True):
        receipt = dict(rule=rule, expected_mode=mode, router_row=start, world_id=world_ids[start],
                       capture_row_count=end - start, positive_router_row=start, warranted=True,
                       entry="cold", episode_index=start, node_id=0, tree_id=f"tree-{start}",
                       variant="canonical_primary", trajectory_id=f"{start:064x}")
        if mode == "Result":
            row, presence, prefix, token = result_selectors[start]
            receipt["result_selector"] = dict(result_payload_row=row, presence=presence,
                                              return_prefix_token_ids=prefix, target_token_id=token)
        receipts.append(receipt)
    return receipts
