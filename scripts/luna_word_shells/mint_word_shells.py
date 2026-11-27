#!/usr/bin/env python3
"""CLI driver invoking `codex exec -m gpt-6-luna` to mint or regenerate word-problem shells."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from luna_word_shells.lexicon import (
        DEFAULT_CODEX_BIN,
        DEFAULT_LUNA_MODEL,
        SCHEMA_VERSION,
        build_shell_specs,
    )
    from luna_word_shells.validate_and_prompt import build_batch_prompt, validate_shell_template
else:
    from .lexicon import (
        DEFAULT_CODEX_BIN,
        DEFAULT_LUNA_MODEL,
        SCHEMA_VERSION,
        build_shell_specs,
    )
    from .validate_and_prompt import build_batch_prompt, validate_shell_template

BATCH_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "shells": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "shell_id": {"type": "string"},
                    "template": {"type": "string"},
                },
                "required": ["shell_id", "template"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["shells"],
    "additionalProperties": False,
}


def preflight_codex(codex_bin: str) -> None:
    proc = subprocess.run(
        [codex_bin, "login", "status"],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = f"{proc.stdout} {proc.stderr}".strip()
    if proc.returncode != 0 or "not logged in" in combined.lower():
        raise RuntimeError(f"codex login status failed: {combined}")


def run_codex_json(
    codex_bin: str,
    model: str,
    prompt: str,
    output_schema: dict[str, Any],
    timeout_sec: int = 240,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="luna_ws_empty_") as tmpdir:
        schema_path = os.path.join(tmpdir, "schema.json")
        out_path = os.path.join(tmpdir, "out.json")
        with open(schema_path, "w", encoding="utf-8") as sf:
            json.dump(output_schema, sf)
        work_empty = os.path.join(tmpdir, "work")
        os.makedirs(work_empty, exist_ok=True)

        full_stdin = (
            "Do NOT run shell commands; reply directly in plain text matching the JSON schema.\n\n"
            "[USER]\n"
            + prompt
            + "\n"
        )
        cmd = [
            codex_bin,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-C",
            work_empty,
            "-m",
            model,
            "--output-schema",
            schema_path,
            "-o",
            out_path,
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=full_stdin,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"codex exec failed ({proc.returncode}): stderr={proc.stderr[-400:]}"
            )
        return json.loads(Path(out_path).read_text(encoding="utf-8").strip())


def mint_batch_with_retries(
    batch_idx: int,
    batch_specs: list[dict[str, Any]],
    codex_bin: str,
    model: str,
    max_rounds: int = 6,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    pending: dict[str, dict[str, Any]] = {sp["shell_id"]: sp for sp in batch_specs}
    accepted: dict[str, str] = {}
    feedback: dict[str, list[str]] = {}

    for attempt in range(1, max_rounds + 1):
        if not pending:
            break
        prompt = build_batch_prompt(list(pending.values()), feedback or None)
        resp = run_codex_json(codex_bin, model, prompt, BATCH_OUTPUT_SCHEMA)
        by_id = {row["shell_id"]: row["template"].strip() for row in resp.get("shells", [])}

        next_feedback: dict[str, list[str]] = {}
        for sid, sp in list(pending.items()):
            cand = by_id.get(sid)
            if not cand:
                next_feedback[sid] = ["missing shell_id in response"]
                continue
            errs = validate_shell_template(sp, cand)
            if not errs:
                accepted[sid] = cand
                del pending[sid]
            else:
                next_feedback[sid] = errs
        feedback = next_feedback
        print(
            f"[batch {batch_idx:02d} round {attempt}] accepted={len(accepted)}/{len(batch_specs)} remaining={len(pending)}",
            flush=True,
        )

    return accepted, feedback


def write_bank_json(out_path: Path, model: str, specs: list[dict[str, Any]], templates: dict[str, str]) -> None:
    shells = [
        {
            "shell_id": sp["shell_id"],
            "partition": sp["partition"],
            "language": sp["language"],
            "framing": sp["framing"],
            "dag_shape": sp["dag_shape"],
            "has_distractor": sp["has_distractor"],
            "noun_triple": sp["noun_triple"],
            "template": templates[sp["shell_id"]],
        }
        for sp in specs
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "generator_model": model,
                "total_shells": len(shells),
                "shells": shells,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex-bin", default=DEFAULT_CODEX_BIN)
    parser.add_argument("--model", default=DEFAULT_LUNA_MODEL)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--out",
        default="crates/worlds/portia-worlds-extra/src/category/reduction/word_shells/luna_word_shells_v1.json",
    )
    parser.add_argument("--regenerate-ids", default="")
    parser.add_argument("--dry-run-check", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    specs = build_shell_specs(repo_root)

    if args.dry_run_check:
        from collections import Counter

        print("Total specs:", len(specs))
        print("By partition:", Counter(s["partition"] for s in specs))
        print("By language:", Counter(s["language"] for s in specs))
        return 0

    preflight_codex(args.codex_bin)
    out_path = repo_root / args.out
    all_failures: dict[str, list[str]] = {}

    if args.regenerate_ids.strip():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        templates_by_id = {row["shell_id"]: row["template"] for row in existing["shells"]}
        if args.regenerate_ids.strip() == "AUTO":
            target_specs = [
                sp for sp in specs if validate_shell_template(sp, templates_by_id[sp["shell_id"]])
            ]
        else:
            regen_set = {x.strip() for x in args.regenerate_ids.split(",") if x.strip()}
            target_specs = [sp for sp in specs if sp["shell_id"] in regen_set]
        batches = [
            target_specs[i : i + args.batch_size]
            for i in range(0, len(target_specs), args.batch_size)
        ]
    else:
        templates_by_id = {}
        batches = [specs[i : i + args.batch_size] for i in range(0, len(specs), args.batch_size)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(mint_batch_with_retries, idx, b, args.codex_bin, args.model): idx
            for idx, b in enumerate(batches)
        }
        for fut in concurrent.futures.as_completed(futs):
            acc, fb = fut.result()
            templates_by_id.update(acc)
            all_failures.update(fb)

    if len(templates_by_id) == len(specs):
        write_bank_json(out_path, args.model, specs, templates_by_id)
    if all_failures:
        raise RuntimeError(f"Validation failures: {all_failures}")

    seen_norm: set[str] = set()
    for sp in specs:
        sid = sp["shell_id"]
        tmpl = templates_by_id[sid]
        errs = validate_shell_template(sp, tmpl)
        if errs:
            raise RuntimeError(f"Final validation failed on {sid}: {errs}")
        norm = tmpl.strip().lower()
        if norm in seen_norm:
            raise RuntimeError(f"Duplicate template on {sid}")
        seen_norm.add(norm)

    print(f"Wrote 300/300 validated shells to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
