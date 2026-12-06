"""CLI entrypoint for `python3 -m crystal_compiler` (`extract-sql-tapes` & `compile-sql`)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .adapters.qwen import QwenArchAdapter
from .emit import emit_compilation_artifacts
from .recipes.sql import build_sql_open_crystal_program
from .solver import compile_crystal_program
from .tape import extract_tapes_from_sql_capture, load_episode_tapes_jsonl, save_episode_tapes_jsonl


def _load_qwen_model_and_tokenizer(model_id_or_dir: str, *, device: str = "auto"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    eff_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dt = torch.bfloat16 if eff_dev.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id_or_dir, local_files_only=Path(model_id_or_dir).is_dir())
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        dtype=dt,
        low_cpu_mem_usage=True,
        local_files_only=Path(model_id_or_dir).is_dir(),
    ).to(eff_dev)
    model.eval()
    return model, tok, Path(model.config._name_or_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crystal_compiler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-sql-tapes", help="Extract plain EpisodeTapes JSONL from an OracleCaptureBundleJson")
    p_ext.add_argument("--capture-json", required=True)
    p_ext.add_argument("--out-jsonl", required=True)
    p_ext.add_argument("--guard-fraction", type=float, default=0.25)

    p_comp = sub.add_parser("compile-sql", help="Compile SQL Open-Crystal in-VRAM into Cartridge JSON & .safetensors")
    p_comp.add_argument("--model", required=True, help="HuggingFace repo ID or local snapshot directory")
    p_comp.add_argument("--model-id", default="", help="Canonical model_id tag (e.g. Qwen/Qwen3.5-0.8B)")
    p_comp.add_argument("--tapes-jsonl", default="", help="Plain EpisodeTapes JSONL path")
    p_comp.add_argument("--capture-json", default="", help="Or legacy OracleCaptureBundleJson path")
    p_comp.add_argument("--posture-only", action="store_true", help="Compile Rung 1 (3-Subcone + core posture) only")
    p_comp.add_argument("--batch-size", type=int, default=16)
    p_comp.add_argument("--device", default="auto")
    p_comp.add_argument("--no-guard-gate", action="store_true")
    p_comp.add_argument("--out-cartridge", required=True)
    p_comp.add_argument("--out-scorecard", required=True)
    p_comp.add_argument("--out-sham-cartridge", default="")
    p_comp.add_argument("--out-static-checkpoint-dir", default="")
    p_comp.add_argument("--out-dynamic-on-static-cartridge", default="")

    args = parser.parse_args(argv)
    if args.cmd == "extract-sql-tapes":
        tapes = extract_tapes_from_sql_capture(args.capture_json, guard_fraction=args.guard_fraction)
        dst = save_episode_tapes_jsonl(tapes, args.out_jsonl)
        fit_n = sum(1 for t in tapes if t.fold == "fit")
        grd_n = sum(1 for t in tapes if t.fold == "guard")
        print(json.dumps({"status": "ok", "out_jsonl": str(dst), "total": len(tapes), "fit": fit_n, "guard": grd_n}))
        return 0

    if not args.tapes_jsonl and not args.capture_json:
        raise ValueError("Provide either --tapes-jsonl or --capture-json")
    tapes = (
        load_episode_tapes_jsonl(args.tapes_jsonl)
        if args.tapes_jsonl
        else extract_tapes_from_sql_capture(args.capture_json)
    )
    model, tok, resolved_dir = _load_qwen_model_and_tokenizer(args.model, device=args.device)
    canon_id = args.model_id.strip() or str(args.model)
    adapter = QwenArchAdapter()
    program = build_sql_open_crystal_program(posture_only=bool(args.posture_only))
    res = compile_crystal_program(
        model,
        tok,
        adapter,
        program,
        tapes,
        model_id=canon_id,
        batch_size=args.batch_size,
        enforce_guard=not bool(args.no_guard_gate),
        emit_sham=bool(args.out_sham_cartridge),
    )
    src_ckpt = resolved_dir if resolved_dir.is_dir() else None
    summary = emit_compilation_artifacts(
        res,
        adapter=adapter,
        out_cartridge_json=args.out_cartridge,
        out_scorecard_json=args.out_scorecard,
        out_sham_cartridge_json=args.out_sham_cartridge or None,
        src_checkpoint_dir=src_ckpt,
        out_static_checkpoint_dir=args.out_static_checkpoint_dir or None,
        out_dynamic_on_static_cartridge_json=args.out_dynamic_on_static_cartridge or None,
    )
    print(json.dumps({"status": "ok", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
