"""Tiny, locally saved hybrid Qwen3.5 for the Rust SQLite frontier integration."""
import argparse
import json
import os
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))


def write_checkpoint(checkpoint, manifest, lexicon, order_key=None, resident_parity=False, stance_router=False):
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from tests.hf_release.payload_read import configure_payload_read, payload_lexemes, public_tables
    from tests.hf_release.sql_tokenizer import write_sql_tokenizer

    tables = public_tables(lexicon)
    lexical = [*payload_lexemes(tables), "Plan:"]
    aggregate_tails = [f" COUNT(*) FROM {table};\n</sql>" for table in tables] if resident_parity else []
    lexical.extend(aggregate_tails)
    courtesy = " Thank you."
    if not resident_parity:
        lexical.append(courtesy)
    if order_key is not None:
        lexical.extend([" ORDER BY", " " + order_key])
    tokenizer, _ = write_sql_tokenizer(checkpoint, extra_lexemes=lexical)
    width, base = 24, 32
    torch.manual_seed(7319)
    layers = ["full_attention", "linear_attention", "full_attention"]
    if stance_router:
        layers.append("full_attention")
    config = Qwen3_5TextConfig(
        vocab_size=len(tokenizer), hidden_size=width, intermediate_size=base, num_hidden_layers=len(layers),
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=layers, dtype="float32",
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
        # thinking bank competes at each free-thinking cursor.
        head[token(" COUNT("), 8] = 2
        head[token(" *"), 18] = 5
        head[token("."), 17] = 5
        head[token("!"), 17] = 4.97
        embeddings = model.get_input_embeddings().weight
        # The unified relay's plan cursor needs a real constrained continuation
        # and a newline. Keep these scores off the Think, courtesy, and payload axes.
        head[token(" COUNT("), 9] = 0
        embeddings[token("Plan:"), 3] = 1
        head[token(" Check"), 3] = 8
        embeddings[token(" Check"), 9] = 1
        head[token("\n"), 9] = 8
        if not resident_parity:
            # A second full-attention head reads a courtesy phrase in some rooms.
            # A sampled punctuation token queries it and closes that room early.
            courtesy_id = token(courtesy)
            assert courtesy_id in tokenizer.encode("result." + courtesy, add_special_tokens=False)
            embeddings[courtesy_id, 21] = 1
            for punctuation in (".", "!"):
                embeddings[token(punctuation), 23] = 1
            # Read the embedding before the widened stance MLP can attenuate its
            # direction. Head zero in this layer already carries SQL list history.
            attn = model.model.layers[0].self_attn
            attn.q_norm.weight[7] = 4
            attn.k_norm.weight[7] = 4
            attn.q_proj.weight[23, 0] = -1
            attn.q_proj.weight[23, 23] = 4
            # Per-head RMS normalization would amplify random near-zero keys.
            # Give ordinary tokens the opposite sign from the marked phrase.
            attn.k_proj.weight[15, 0] = -1
            attn.k_proj.weight[15, 21] = 2
            attn.v_proj.weight[8, 21] = 2
            attn.o_proj.weight[22, 8] = 2
            head[token("</think>"), 22] = 80
        for i, table in enumerate(tables):
            head[token(" " + table), 6] = 4 - 0.1 * i
            head[token(", " + table), 7] = 5 - 0.05 * i
        if order_key is not None:
            order, column, limit = map(token, (" ORDER BY", " " + order_key, " LIMIT 1"))
            head[order, 7] = 8
            embeddings[order, 19] = 1
            head[column, 19] = 8
            embeddings[column, 20] = 1
            head[limit, 20] = 8
        if resident_parity:
            # The native thought closer needs no free-body KV forward. Live
            # schedules can now compare full physical receipts across transports.
            head[token("</think>"), 1] = 20
            # Finish the stock COUNT route; the mounted Read overlay selects *.
            # Both arms submit SQL to the same evaluator and reach a verdict.
            for i, tail in enumerate(aggregate_tails):
                head[token(tail), 8] = 3 - 0.05 * i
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
            constrained = []
            requests = request.get("requests", [request])
            pending = set()
            for row in requests:
                if row["op"] != "consume_token":
                    continue
                slot = engine._kv_slots.get(row.get("kv_slot", "default"))
                tid = row["token_id"]
                if (slot is not None and slot.past_key_values is not None and slot.active_ll_matcher is not None
                        and slot.active_grammar_span_key is not None and slot.active_grammar_span_key[1] == "PayloadBody"
                        and slot.last_step_token_ids == [tid]):
                    pending.add((id(slot.past_key_values), tid))

            def capture_forward(engine, rows):
                result = real_forward(engine, rows)
                captures.append(sum(bool(row.captures) for row in result))
                constrained.append(sum(len(row.token_ids) == 1 and (id(row.past_key_values), row.token_ids[0]) in pending
                                       for row in rows))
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
            print(json.dumps({
                "op": request["op"], "widths": widths,
                "lanes": [dict(op=r["op"], phase=r.get("phase"),
                               source=r.get("src_kv_slot"), destination=r.get("dst_kv_slot"),
                               slot=r.get("kv_slot"), prefix=r.get("prefix_slot_id"),
                               persistence=r.get("kv_persistence", "commit_slot")) for r in requests],
                "status": response["status"], "error": response.get("message"),
                "captured_slots": [lane["kv_slot"] for lane in response.get("outcomes", [])
                                   if lane["response"].get("captured_layers")],
                "capture_rows": max(captures, default=0), "masked_rows": max(masks, default=0),
                "constrained_consumes": max(constrained, default=0),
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
    parser.add_argument("--order-key")
    parser.add_argument("--resident-parity", action="store_true")
    parser.add_argument("--stance-router", action="store_true")
    write_checkpoint(**vars(parser.parse_args()))
