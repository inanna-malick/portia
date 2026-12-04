"""Physical stdio worker for the Rust two-turn rollback and replay regression."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from qwen_worker.protocol import handle_worker_request
from test_hybrid_cache import READ, THINK, engine, resident_tensors


def checkpoint(slot, trace):
    """Freeze the physical cursor before the episode advances to its next token."""
    def tensor_image(tensor):
        return (tuple(tensor.shape), tensor.dtype, tensor.contiguous().view(torch.uint8).numpy().tobytes())

    assert slot.last_logits.dtype == torch.bfloat16
    digest = slot.resident_prefix_sha256(None)
    assert digest
    assert slot.session_token_ids == [tid for _, ids in trace for tid in ids]
    assert slot.session_token_banks == [bank for bank, ids in trace for _ in ids]
    return {
        "forwards": trace.copy(),
        "ids": slot.session_token_ids.copy(),
        "banks": slot.session_token_banks.copy(),
        "resident_prefix_sha256": digest,
        "logits": tensor_image(slot.last_logits),
        "cache": [tensor_image(t) for t in resident_tensors(slot.past_key_values)],
    }


def main(cache, samples_json, receipt):
    torch.set_num_threads(1)
    samples = iter(json.loads(samples_json))
    eng = engine(torch.bfloat16, dense=cache == "dense", vocab_size=248070)
    eng.cartridges.update({
        "OrientTrunk": eng.cartridges[THINK],
        "ModePlan:Probe": eng.cartridges[READ],
        "ModePlan:Read": eng.cartridges[READ],
        "ModePayload:Probe": eng.cartridges[THINK],
    })
    eng.tokenizer = SimpleNamespace(encode=lambda text, **_: [
        198 if byte == 10 else byte for byte in text.encode()
    ])

    def sample(*args, **kwargs):
        tid, piece, _ = next(samples)
        eng._last_step_token_ids = [tid]
        return tid, piece

    eng.sample_token = sample
    traces = {"live": [], "cold_first": [], "cold": []}
    live_openers = {}
    snapshots, restored = [], []

    def record(_model, _args, kwargs):
        ids, = kwargs["input_ids"].tolist()
        traces[eng._active_kv_slot_id].append((eng.active_bank, ids))

    eng.model.register_forward_pre_hook(record, with_kwargs=True)
    for line in sys.stdin:
        req = json.loads(line)
        op, slot = req["op"], req.get("kv_slot")
        if op == "reset_session" or (op == "prefill" and req.get("reset_kv")):
            traces[slot].clear()
        reply = handle_worker_request(eng, req)
        if op == "clone_kv_slot":
            src, dst = req["src_kv_slot"], req["dst_kv_slot"]
            assert reply["existed"] and not reply["reprefilled"]
            traces[dst] = traces[src].copy()
            if ".__pre_turn_" in dst:
                snapshots.append(dst)
            elif src in snapshots and dst == "live":
                restored.append(src)
        if op == "prefill" and req.get("text") == "<|im_start|>assistant\n<think>\n":
            if slot == "live" and restored:
                assert len(restored) not in live_openers
                live_openers[len(restored)] = checkpoint(eng._kv_slots[slot], traces[slot])
            elif slot in ("cold_first", "cold"):
                turn = 1 if slot == "cold_first" else 2
                assert len(set(snapshots)) == 2 and restored == snapshots
                assert set(snapshots).isdisjoint(eng._kv_slots)
                assert next(samples, None) is None
                cold = checkpoint(eng._kv_slots[slot], traces[slot])
                for field, value in live_openers[turn].items():
                    assert value == cold[field], (cache, turn, field)
                Path(receipt, slot + ".json").write_text(json.dumps(cold["forwards"]))
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
