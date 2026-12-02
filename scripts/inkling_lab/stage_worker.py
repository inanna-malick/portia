"""Serialized, digest-acknowledged Inkling stage observations on a resident checkpoint."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

from inkling_worker.engine import LiveInkling2LoopEngine
from inkling_worker.kv_snapshots import create_inkling_loop_cache
from inkling_worker.sidecar_banks import VisitStepSidecarBank
from worker_common.banks import canonical_manifest_bank
from worker_common.checkpoint.digests import compute_installed_substrate_sha256, installed_substrate_stamp
from worker_common.inkling_loop_pass import run_48_visit_pass, unwrap_inkling_text_backbone


def _weight_digest(model):
    """Hash exact bytes, including frozen router bias buffers, in bounded device transfers."""
    digest = hashlib.sha256()
    tensors = list(model.named_parameters())
    tensors.extend((k, v) for k, v in model.named_buffers() if k.endswith("e_score_correction_bias"))
    for name, value in tensors:
        digest.update(name.encode() + b"\0")
        raw = value.detach().contiguous().view(torch.uint8).flatten()
        for chunk in raw.split(4 * 1024 * 1024):
            digest.update(chunk.cpu().numpy())
    return digest.digest()


@contextmanager
def _predecessor(engine, manifest):
    if manifest is None:
        yield engine.sidecar_bank
        return
    bank = VisitStepSidecarBank.from_cartridge_manifest(
        manifest, d_model=engine.d_model, base_m=engine.base_intermediate_size,
        topology=engine.topology, device=engine.device,
    )
    try:
        bank.bind_model(engine.model, engine.text_model)
        yield bank
    finally:
        bank.unbind_model()


def _index(value, maximum):
    if type(value) is not int or not 0 <= value < maximum:
        raise ValueError(f"coordinate {value!r} outside 0..{maximum}")
    return value


def _observe(engine, bank, history):
    cfg = engine.text_config
    vocab = cfg.unpadded_vocab_size
    preferred = _index(history["preferred_token_id"], vocab)
    competitor = _index(history["competitor_token_id"], vocab)
    if preferred == competitor:
        raise ValueError("preferred and competitor tokens must differ")
    step = _index(history["visit_step"], engine.topology.total_visit_steps)
    spans = []
    token_ids = []
    for span in history["spans"]:
        start = len(token_ids)
        token_ids.extend(_index(tid, vocab) for tid in span["token_ids"])
        if len(token_ids) == start:
            raise ValueError("empty stage history span")
        group = bank.resolve_bank_key(canonical_manifest_bank(span["bank"]))
        spans.append((start, len(token_ids), group))
    if not token_ids or history["cursor_offset"] != len(token_ids) - 1:
        raise ValueError("stage history must end at its measured cursor")

    backbone = unwrap_inkling_text_backbone(bank.effective_model(engine.model))
    device = engine.device
    cache = create_inkling_loop_cache(cfg, device=device)
    # Retain autograd only for the receiver chunk. Long multi-turn histories
    # replay their earlier tokens in the same bounded chunks used for prefill.
    limit = engine.prefill_chunk_tokens
    if len(token_ids) > limit:
        last = len(token_ids) - 1
        with torch.no_grad():
            for lo, hi, group in spans:
                def apply(visit, _layer, post, receiver):
                    return bank.apply_visit_step(group, visit, post, pre_mlp_input=receiver)
                for start in range(lo, min(hi, last), limit):
                    ids = token_ids[start:min(start + limit, hi, last)]
                    run_48_visit_pass(
                        backbone, torch.tensor([ids], device=device), cache=cache, use_cache=True,
                        return_logits=False, post_mlp_hook=apply, embed_overlay_fn=bank.embed_overlay_fn,
                        topology=engine.topology,
                    )
        token_ids = token_ids[-1:]
        spans = [(0, 1, spans[-1][2])]
    vectors = {}
    # A differentiable zero write isolates the physical receiver's Coda cotangent.
    write = torch.zeros(engine.d_model, device=device, dtype=engine.load_dtype, requires_grad=True)

    def sidecar(visit, _layer, post, receiver):
        parts = []
        for lo, hi, group in spans:
            parts.append(bank.apply_visit_step(group, visit, post[:, lo:hi], pre_mlp_input=receiver[:, lo:hi]))
        activated = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        if visit == step:
            tip = activated[:, -1:] + write
            activated = torch.cat((activated[:, :-1], tip), dim=1)
        return activated

    def observe(visit, residual, trace):
        if visit == step:
            vectors["mlp_in"] = trace.mlp_in[0, -1].detach().float().tolist()
            vectors["resid_post"] = residual[0, -1].detach().float().tolist()
            if trace.router_indices is not None:
                vectors["router_top8"] = trace.router_indices.reshape(-1, trace.router_indices.shape[-1])[-1].tolist()
                gate = backbone.text_model.layers[trace.layer_idx].mlp.gate
                with torch.no_grad():
                    logits, _, indices = gate(trace.mlp_in)
                    if not torch.equal(indices[-1], trace.router_indices.reshape(-1, indices.shape[-1])[-1]):
                        raise ValueError("captured router winner set differs on replay")
                    vectors["router_scores"] = (gate.score_fn(logits[-1]) + gate.e_score_correction_bias).tolist()
        if visit == 47:
            vectors["l23_attention_input"] = trace.q_in[0, -1].detach().float().tolist()

    with torch.enable_grad():
        result = run_48_visit_pass(
            backbone, torch.tensor([token_ids], device=device),
            cache=cache, use_cache=True,
            logits_to_keep=1, capture_coda_norm_input=True, visit_observer=observe,
            post_mlp_hook=sidecar, capture_router_in_observer=step in (42, 44, 45, 46),
            embed_overlay_fn=bank.embed_overlay_fn,
            unembed_overlay_fn=bank.unembed_overlay_fn, topology=engine.topology,
        )
        logits = result.logits[0, -1]
        margin = logits[preferred] - logits[competitor]
        cotangent, = torch.autograd.grad(margin, write)
    return {
        "id": history["id"], **vectors,
        **({"logits": logits[:vocab].detach().float().tolist()} if history.get("include_distribution") else {}),
        "h_final": result.coda_block4_norm_input[0, -1].detach().float().tolist(),
        "margin_cotangent": cotangent.detach().float().tolist(),
        "preferred_logit": logits[preferred].item(), "competitor_logit": logits[competitor].item(),
        "margin": margin.item(),
    }


class StageCapture:
    """One engine, an authenticated disk inventory and immutable native parameters."""

    def __init__(self, checkpoint: Path, device: str):
        self.checkpoint = checkpoint.resolve(strict=True)
        self.stamp = installed_substrate_stamp(self.checkpoint)
        self.sha256 = compute_installed_substrate_sha256(self.checkpoint)
        self.model_loads = 0
        self.engine = LiveInkling2LoopEngine(str(self.checkpoint), device=device, use_compile=False)
        self.model_loads += 1
        if self.stamp != installed_substrate_stamp(self.checkpoint):
            raise ValueError("checkpoint changed during model load")
        self.engine.model.requires_grad_(False)
        self.stock = _weight_digest(self.engine.model)

    def capture(self, request):
        if request["checkpoint_sha256"] != self.sha256 or self.stamp != installed_substrate_stamp(self.checkpoint):
            raise ValueError("resident checkpoint identity differs from issued request")
        histories = request["histories"]
        if not histories or len({row["id"] for row in histories}) != len(histories):
            raise ValueError("stage histories require distinct observation IDs")
        with _predecessor(self.engine, request["predecessor_manifest"]) as bank:
            observations = [_observe(self.engine, bank, row) for row in histories]
        if _weight_digest(self.engine.model) != self.stock:
            raise RuntimeError("stage capture changed stock parameters")
        return {"checkpoint_sha256": self.sha256, "observations": observations,
                "worker_pid": os.getpid(), "model_loads": self.model_loads, "max_weight_drift": 0.0}


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--checkpoint", type=Path, required=True)
    args.add_argument("--device", required=True)
    config = args.parse_args()
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        session = StageCapture(config.checkpoint, config.device)
        for line in sys.stdin:
            frame = json.loads(line)
            raw = Path(frame["request"]).read_bytes()
            issued = hashlib.sha256(raw).hexdigest()
            if frame["request_sha256"] != issued:
                raise ValueError("request changed after issue")
            reply = session.capture(json.loads(raw))
            body = json.dumps(reply, separators=(",", ":"), allow_nan=False).encode()
            output = Path(frame["response"])
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                staged = Path(tmp) / "response"
                staged.write_bytes(body)
                os.replace(staged, output)
            ack = {"request_sha256": issued, "response_sha256": hashlib.sha256(body).hexdigest()}
            print(json.dumps(ack), file=protocol, flush=True)


if __name__ == "__main__":
    main()
