"""Measure a tiny Post Qwen checkpoint on the SQL and quantitative thought-entry trials."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_receivers
from mech_interp.circuit_gpu_fitter.worker import _load_local_model
from tests.circuit_gpu_fitter.test_stage_forward import write_sql_checkpoint
from tests.hf_release.sql_tokenizer import write_sql_tokenizer


THINKING_OPEN = "<|im_start|>assistant\n<think>\n"
ANSWER_SUFFIX = "</think>\nAnswer:"


def token(tokenizer, word):
    (single,) = tokenizer.encode(word, add_special_tokens=False)
    return single


@torch.no_grad()
def install(checkpoint):
    # Keep the ordinary Post SQL grammar, thought closure, and mode readouts. Only
    # the small fixture vocabulary and a spare attention head carry the task cue.
    with TemporaryDirectory() as temporary:
        tokenizer_dir = Path(temporary)
        write_sql_tokenizer(tokenizer_dir, extra_lexemes=["obsolete", "CHECKSUM"])
        write_sql_checkpoint(checkpoint, tokenizer_snapshot=tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).eval()
    embeddings = model.get_input_embeddings().weight
    attention = model.model.layers[1].self_attn
    # The same signed tally applies to every domain and fold. A task starts
    # clear at its native opener. One obsolete item cancels that evidence,
    # and checking the item restores it. Unrelated words have zero vote.
    # Equal-norm codewords give the three markers equal attention and value gain.
    for marker, clear_vote in [("<think>", 1), ("obsolete", -1), ("CHECKSUM", 1)]:
        row = embeddings[token(tokenizer, marker)]
        row[24], row[25], row[29] = 1, -clear_vote, clear_vote
    # The stock L0 head writes SQL observation features. Keep its output gate
    # closed at lexical tally sources so their L1 value norm is independent
    # of whether a SQL result or an arithmetic sentence preceded the source.
    previous = model.model.layers[0].self_attn
    for head in range(model.config.num_attention_heads):
        gate_start = (2 * head + 1) * previous.head_dim
        previous.q_proj.weight[gate_start:gate_start + previous.head_dim, 24] = -64

    attention.q_proj.weight[7, 0] = 2
    attention.k_proj.weight[7, 24] = 2
    attention.q_norm.weight[7] = 3
    attention.k_norm.weight[7] = 3
    for channel, source, destination in [(0, 25, 12), (1, 29, 13)]:
        attention.v_proj.weight[channel, source] = 4
        attention.o_proj.weight[destination, channel] = 4

    # The answer is independently scored at the answer suffix. The entry
    # tensors below are recorded before the model sees that suffix.
    three, seven = (token(tokenizer, digit) for digit in ("3", "7"))
    # A tied tally leaves the distractor answer ahead by one bias unit.
    # The two reading vectors have equal gain and stay below the SQL mode logits.
    model.lm_head.weight[three, 13] = 1 / 16
    model.lm_head.weight[seven, 12] = 1 / 16
    model.lm_head.weight[seven, 0] = 1 / 16
    model.save_pretrained(checkpoint)
    return tokenizer


def measure(root):
    checkpoint = root / "models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture"
    tokenizer = install(checkpoint)
    # The staged verifier compares every BF16 hook value bit-for-bit. Use the
    # same installed-checkpoint loader, including its CPU attention backend.
    model = _load_local_model(checkpoint, "bfloat16", torch.device("cpu"))
    tasks = json.loads((root / "tasks.json").read_text())
    ids = [task["id"] for task in tasks]
    if len(set(ids)) != len(ids) or not tasks:
        raise ValueError("expected uniquely identified stance trials")

    def span(requested, text):
        return {"requested_bank": requested, "bank": "Base",
                "token_ids": tokenizer.encode(text, add_special_tokens=False)}

    histories = [{"spans": [
        span("Base", f"<|im_start|>user\n{task['prompt']}<|im_end|>\n"),
        span("ThinkingStance", THINKING_OPEN),
    ]} for task in tasks]
    indices = list(range(len(histories)))
    sites = [{"layer": 1, "hook": hook, "tensor": key, "history_indices": indices}
             for hook, key in [("pre_mlp_normalized", "pre_mlp"), ("residual_after_attention", "residual")]]
    # Run the stage backend's actual two-span KV replay, including its exact BF16
    # hook extraction and original requested versus resolved bank accounting.
    def stock(_bank):
        return "Base"

    observed, matrices = capture_receivers(model, stock, sites, histories)
    answered = [{"spans": [*history["spans"], span("Base", ANSWER_SUFFIX)]} for history in histories]
    contrast = {"tensor": "seven_over_three", "history_indices": indices,
                "promote": [token(tokenizer, "7")], "suppress": [token(tokenizer, "3")]}
    _, logits = capture_receivers(model, stock, [], answered, logit_contrasts=[contrast])
    result = {}
    for i, key in enumerate(ids):
        margin = logits["seven_over_three"][i].item()
        if not margin:
            raise ValueError(f"unresolved answer competition for {key}")
        result[key] = {"spans": observed[i]["spans"], "answer": 7 if margin > 0 else 3,
                       "pre_mlp": matrices["pre_mlp"][i].tolist(),
                       "residual": matrices["residual"][i].tolist()}
    (root / "observed.json").write_text(json.dumps(result))


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
