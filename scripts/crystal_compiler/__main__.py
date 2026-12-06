"""CLI entrypoint for `python3 -m crystal_compiler` (`extract-sql-tapes` & `compile-sql`)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .adapters.qwen import QwenArchAdapter
from .emit import emit_compilation_artifacts
from .recipes.sql import VALID_SQL_CRYSTAL_RUNGS, SqlCrystalRung, build_sql_open_crystal_program
from .solver import compile_crystal_program
from .tape import extract_tapes_from_sql_capture, load_episode_tapes_jsonl, save_episode_tapes_jsonl


def _infer_canonical_qwen_model_id(raw_arg: str, ckpt_dir: Path | None) -> str:
    cand = raw_arg.strip()
    if not Path(cand).exists() and "/" in cand and not cand.startswith(("/", ".")):
        return cand
    if ckpt_dir is not None and (ckpt_dir / "config.json").is_file():
        try:
            from worker_common.checkpoint.family import _infer_measured_canonical_family

            cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
            inferred = _infer_measured_canonical_family(cfg, str(ckpt_dir))
            if inferred:
                return inferred
        except Exception:
            pass
    return cand


def _load_qwen_model_and_tokenizer(model_id_or_dir: str, *, device: str = "auto"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from worker_common.checkpoint.loading import (
            _install_fast_qwen35_kernels_if_available,
            resolve_local_or_hf_checkpoint,
        )

        _install_fast_qwen35_kernels_if_available()
        resolved_dir: Path | None = Path(
            resolve_local_or_hf_checkpoint(model_id_or_dir, allow_remote_download=not Path(model_id_or_dir).is_dir()).resolved_dir
        )
    except Exception:
        resolved_dir = Path(model_id_or_dir).resolve() if Path(model_id_or_dir).is_dir() else None

    load_target = str(resolved_dir) if resolved_dir is not None and resolved_dir.is_dir() else model_id_or_dir
    is_local = Path(load_target).is_dir()
    eff_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if eff_dev.startswith("cuda") and torch.cuda.is_available():
        dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dt = torch.float32
    tok = AutoTokenizer.from_pretrained(load_target, local_files_only=is_local)
    model = AutoModelForCausalLM.from_pretrained(
        load_target,
        dtype=dt,
        low_cpu_mem_usage=True,
        local_files_only=is_local,
    ).to(eff_dev)
    model.eval()
    return model, tok, resolved_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crystal_compiler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-sql-tapes", help="Extract plain EpisodeTapes JSONL from OracleCaptureBundleJson(s)")
    p_ext.add_argument("--capture-json", nargs="+", required=True)
    p_ext.add_argument("--out-jsonl", required=True)
    p_ext.add_argument("--guard-fraction", type=float, default=0.25)

    p_comp = sub.add_parser("compile-sql", help="Compile SQL Open-Crystal in-VRAM into Cartridge JSON & .safetensors")
    p_comp.add_argument("--model", required=True, help="HuggingFace repo ID or local snapshot directory")
    p_comp.add_argument("--model-id", default="", help="Canonical model_id tag (e.g. Qwen/Qwen3.5-0.8B)")
    p_comp.add_argument("--tapes-jsonl", default="", help="Plain EpisodeTapes JSONL path")
    p_comp.add_argument("--capture-json", default="", help="Or legacy OracleCaptureBundleJson path")
    p_comp.add_argument(
        "--rung",
        choices=VALID_SQL_CRYSTAL_RUNGS,
        default="r2_core_crystal",
        help="Compositional SQL Crystal rung (default: r2_core_crystal)",
    )
    p_comp.add_argument("--posture-only", action="store_true", help="Compile Rung 1 (3-Subcone ThinkingStance) only")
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
        cap_paths = [Path(p) for p in args.capture_json]
        tapes: list = []
        for i, cp in enumerate(cap_paths):
            tag = f"src{i}" if len(cap_paths) > 1 else ""
            tapes.extend(extract_tapes_from_sql_capture(cp, guard_fraction=args.guard_fraction, source_tag=tag))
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
    canon_id = args.model_id.strip() or _infer_canonical_qwen_model_id(args.model, resolved_dir)
    adapter = QwenArchAdapter()
    eff_rung: SqlCrystalRung = "r1_thinking_3subcone" if args.posture_only else args.rung
    program = build_sql_open_crystal_program(eff_rung, posture_only=bool(args.posture_only))
    res = compile_crystal_program(
        model,
        tok,
        adapter,
        program,
        tapes,
        model_id=canon_id,
        checkpoint_dir=resolved_dir,
        batch_size=args.batch_size,
        enforce_guard=not bool(args.no_guard_gate),
        emit_sham=bool(args.out_sham_cartridge),
    )
    summary = emit_compilation_artifacts(
        res,
        adapter=adapter,
        out_cartridge_json=args.out_cartridge,
        out_scorecard_json=args.out_scorecard,
        out_sham_cartridge_json=args.out_sham_cartridge or None,
        src_checkpoint_dir=resolved_dir,
        out_static_checkpoint_dir=args.out_static_checkpoint_dir or None,
        out_dynamic_on_static_cartridge_json=args.out_dynamic_on_static_cartridge or None,
    )
    print(json.dumps({"status": "ok", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
