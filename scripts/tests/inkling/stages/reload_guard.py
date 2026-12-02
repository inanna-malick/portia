"""Reload the published file on a fresh model process and verify its held-out cursor."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys


def render_xrays(engine, guard, manifest_path, pool):
    from inkling_worker.visit48_capture import capture_visit48_safetensors

    root = manifest_path.parent / "xray"
    root.mkdir(exist_ok=True)
    spans = [{"consumer_bank": s["bank"], "token_ids": s["token_ids"]} for s in guard["spans"]]
    recorded, stock = root / "acquired.safetensors", root / "counterfactual.safetensors"
    relocated = root / "relocated-cartridge.json"
    shutil.copyfile(manifest_path, relocated)
    def render(mode, measured, options):
        output = root / mode
        argv = [sys.executable, "-m", "portia_mech_interp_workbench", "visit48-xray",
                "--sidecar", measured, "--out-dir", output, *options]
        run = subprocess.run(argv, capture_output=True, text=True, env=dict(os.environ, MPLCONFIGDIR=str(root / f"mpl-{mode}")))
        if run.returncode:
            raise RuntimeError(run.stderr)
        data = json.loads(run.stdout)
        assert data["comparison_mode"] == mode
        summary = json.loads((output / "inkling_xray_summary.json").read_bytes())
        assert summary["comparison_mode"] == mode and summary["source_cartridge_sha256"] == engine.runtime_provenance["cartridge_sha256"]
        assert data["cards"] and all(Path(path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in data["cards"])
        return len(data["cards"])

    pending = {}
    for mode, measured, bank, options in [
        ("matched", recorded, engine.sidecar_bank, ["--cartridge", relocated]),
        ("counterfactual", stock, engine._stock_sidecar_bank,
         ["--recorded-sidecar", recorded, "--counterfactual-cartridge", "none"]),
    ]:
        capture_visit48_safetensors(engine, measured, kv_slot="xray", spans=spans, sidecar_bank=bank,
                                    top_k_coda_logits=2)
        pending[mode] = pool.submit(render, mode, measured, options)
    return pending


def verify(checkpoint: Path, manifest_path: Path, capture_path: Path):
    from inkling_lab.stage_worker import _observe
    from inkling_worker.engine import LiveInkling2LoopEngine

    engine = LiveInkling2LoopEngine(str(checkpoint), str(manifest_path), device="cpu", use_compile=False)
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        capture = json.loads(capture_path.read_text())
        stage = next(s for s in capture["stages"] if s["target"] == "ExoPayload:read")
        guard = next(h for h in stage["histories"] if h["fold"] == "guard" and h["pivot"] == "code_fence_hinge")
        plates = render_xrays(engine, guard, manifest_path, pool)
        request = dict(guard, visit_step=stage["visit_step"],
                       cursor_offset=sum(len(s["token_ids"]) for s in guard["spans"]) - 1)
        replay = _observe(engine, engine.sidecar_bank, request)
        receipt = json.loads(Path(str(manifest_path) + ".stages.json").read_text())
        measured_stage = next(s for s in receipt["stages"] if s["key"] == "ExoPayload:read@47")
        recorded = next(h for h in measured_stage["guard"] if h["id"] == guard["id"])
        gain = replay["margin"] - recorded["stock_margin"]
        assert gain > 0.0 and replay["margin"] == recorded["deployed_margin"], (replay["margin"], recorded)
        assert measured_stage["predecessor_sha256"], measured_stage

        for arm in ("active", "reference"):
            for idx, span in enumerate(guard["spans"]):
                bank = span["bank"]
                # Isolate the last token's payload drive. Both arms use exactly the same
                # resident ISA and previously active role bank on the same KV history.
                if bank == stage["target"] and arm == "reference":
                    bank = "Base"
                engine.prefill(bank, slot_id=arm, token_batches=[span["token_ids"]], reset_kv=(idx == 0))
        a = engine._kv_slots["active"]
        r = engine._kv_slots["reference"]
        pref, comp = request["preferred_token_id"], request["competitor_token_id"]
        live_margin = (a.last_logits[pref] - a.last_logits[comp]).item()
        assert abs(live_margin - replay["margin"]) < 1e-4
        assert live_margin > (r.last_logits[pref] - r.last_logits[comp]).item()
        max_logit = 0.0
        max_conv = 0.0
        count = 0
        for token in (200010, 200003, 200004, 59):
            for arm in ("active", "reference"):
                engine.consume_token("Base", token, slot_id=arm)
            max_logit = max(max_logit, float((a.last_logits - r.last_logits).abs().max()))
            for left, right in zip(a.cache.layers, r.cache.layers, strict=True):
                for k, state in left.conv_states.items():
                    if state is not None:
                        max_conv = max(max_conv, (state - right.conv_states[k]).abs().max().item())
                        count += 1
        assert count and max_conv < 1e-4 and max_logit < 1e-4, (count, max_conv, max_logit)
        return dict(guard_gain=gain, live_margin=live_margin, max_off_cursor_logit=max_logit,
                    max_shortconv=max_conv, observed_conv_states=count,
                    xray_cards={mode: render.result() for mode, render in plates.items()})
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        engine.close()


if __name__ == "__main__":
    print(json.dumps(verify(*(Path(a) for a in sys.argv[1:]))))
