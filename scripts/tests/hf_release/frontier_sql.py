"""Tiny, locally saved hybrid Qwen3.5 for the Rust SQLite frontier integration."""
import argparse
import json
import os
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))


def write_checkpoint(checkpoint, manifest, lexicon):
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from tests.hf_release.payload_read import configure_payload_read, payload_lexemes, public_tables
    from tests.hf_release.sql_tokenizer import write_sql_tokenizer

    tables = public_tables(lexicon)
    tokenizer, _ = write_sql_tokenizer(checkpoint, extra_lexemes=payload_lexemes(tables))
    width, base = 24, 32
    torch.manual_seed(7319)
    config = Qwen3_5TextConfig(
        vocab_size=len(tokenizer), hidden_size=width, intermediate_size=base, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=["full_attention", "linear_attention", "full_attention"], dtype="float32",
        tie_word_embeddings=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen3_5ForCausalLM(config).eval()
    # Keep a real, randomly initialized recurrent layer and perturb the planted
    # stock routes so attention, recurrence and the measured hooks are nontrivial.
    linear = model.model.layers[1].linear_attn
    recurrent = {name: value.clone() for name, value in linear.state_dict().items()}
    configure_payload_read(model, tokenizer, tables)
    linear.load_state_dict(recurrent)

    def token(piece):
        (tid,) = tokenizer.encode(piece, add_special_tokens=False)
        assert tokenizer.decode([tid], clean_up_tokenization_spaces=False) == piece
        return tid

    with torch.no_grad():
        recurrent_parameters = {id(p) for p in linear.parameters()}
        for parameter in model.parameters():
            if id(parameter) not in recurrent_parameters:
                parameter.add_(torch.randn_like(parameter), alpha=0.001)
        head = model.get_output_embeddings().weight
        # The Read bank changes the greedy choice after SELECT, whereas the
        # thinking bank competes at every free-thinking cursor and never closes.
        head[token(" COUNT("), 8] = 2
        head[token(" *"), 18] = 5
        head[token("."), 17] = 5
        head[token("!"), 17] = 4.97
        for i, table in enumerate(tables):
            head[token(" " + table), 6] = 4 - 0.1 * i
            head[token(", " + table), 7] = 5 - 0.05 * i
    model.save_pretrained(checkpoint)

    def slot(probe, writer, gain):
        basis = lambda axis, scale: [scale if i == axis else 0. for i in range(width)]
        return {"slot_lo": base, "slot_hi": base + 1, "w_gate": [basis(probe, 1.)],
                "w_up": [basis(probe, 1.)], "w_down": [[x] for x in basis(writer, gain)]}

    manifest.write_text(json.dumps({
        "model_id": "Qwen/Qwen3.5-0.8B", "base_intermediate_size": base, "widened_slots": 1,
        "banks": {
            "ThinkingStance": {"0": [slot(0, 17, 1.5)]},
            "ModePayload:Read": {"0": [slot(8, 18, 1.5)]},
        },
    }) + "\n")


def serve():
    """Observe genuine HF forwards while leaving stdio request handling untouched."""
    import portia_qwen_stdio_worker as worker
    import qwen_worker.frontier as frontier

    real_request = worker.handle_worker_request
    real_forward = frontier.forward_slot_batch
    real_mask = frontier.sample_logits
    checkpoint = Path(sys.argv[sys.argv.index("--model-path") + 1])
    trace = checkpoint.parent / "forward-traces" / f"{os.getpid()}.jsonl"
    with trace.open("w", buffering=1) as output:
        def observed(engine, request):
            widths = []
            captures = []
            masks = []

            def capture_forward(engine, rows):
                result = real_forward(engine, rows)
                captures.append(sum(bool(row.captures) for row in result))
                return result

            def sample_logits(engine, draws):
                result = real_mask(engine, draws)
                masks.append(sum(draw.slot.active_ll_matcher is not None and not isinstance(logits, Exception)
                                 for draw, logits in zip(draws, result, strict=True)))
                return result

            def forward(_model, args, kwargs):
                ids = kwargs.get("input_ids", args[0] if args else None)
                if ids is not None:
                    widths.append(list(ids.shape))

            hook = engine.model.register_forward_pre_hook(forward, with_kwargs=True)
            frontier.forward_slot_batch = capture_forward
            frontier.sample_logits = sample_logits
            try:
                response = real_request(engine, request)
            finally:
                hook.remove()
                frontier.forward_slot_batch = real_forward
                frontier.sample_logits = real_mask
            requests = request.get("requests", [request])
            print(json.dumps({
                "op": request["op"], "widths": widths,
                "lanes": [dict(op=r["op"], phase=r.get("phase"),
                               source=r.get("src_kv_slot"), destination=r.get("dst_kv_slot"),
                               grammar=r.get("grammar_spec") is not None) for r in requests],
                "status": response["status"], "error": response.get("message"),
                "measured": response.get("actual_max_batch_size_by_operation"),
                "capture_rows": max(captures, default=0), "masked_rows": max(masks, default=0),
            }), file=output)
            return response

        worker.handle_worker_request = observed
        return worker.main()


def check_banks(checkpoint, manifest):
    """Prove each loaded bank changes a token at the same physical history."""
    from qwen_worker.engine import LiveQwen35Engine
    from qwen_worker.protocol import handle_worker_request

    engine = LiveQwen35Engine(str(checkpoint), str(manifest))
    cases = [
        ("Base", "ThinkingStance", ".", "</think>", ".", "ThinkingBody"),
        ("Base", "ModePayload:Read", "SELECT", " COUNT(", " *", "PayloadBody"),
    ]
    for base, bank, history, expected_stock, expected_steered, phase in cases:
        allowed = [engine.tokenizer.encode(piece, add_special_tokens=False)[0]
                   for piece in (expected_stock, expected_steered)]
        for selection, expected in zip((base, bank), allowed, strict=True):
            handle_worker_request(engine, {"op": "prefill", "text": history, "bank": "Base", "reset_kv": True})
            response = handle_worker_request(engine, {"op": "sample_token", "bank": selection, "phase": phase,
                                                       "allowed_token_ids": allowed})
            assert response["token_id"] == expected, (history, selection, response)
    engine.close()


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        del sys.argv[1]
        raise SystemExit(serve())
    if sys.argv[1] == "check-banks":
        check_banks(*map(Path, sys.argv[2:]))
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("lexicon", type=Path)
    write_checkpoint(**vars(parser.parse_args()))
