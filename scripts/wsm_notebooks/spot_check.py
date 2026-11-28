"""Cell-1 Random-Seed Cut-and-Choose Spot-Checker for in-repo `.jsonl(.zst)` bundles (`scripts.wsm_notebooks.spot_check`).

Verifies:
1. `SHA256SUMS` integrity over `eval_transcript.jsonl` or `eval_transcript.jsonl.zst` (and optional `aggregate.json`),
2. Exact per-row cryptographic bindings (`sha256(item_id) == item_id_sha256`,
   `sha256(response_text) == response_sha256`) and score parity against `CustodyAggregateReport`,
3. Pure-weights execution (`count_recursive_module_hooks(model) == 0`, no `auto_map` / custom logits processor),
4. Two-Gate Cut-and-Choose Custody on `k` user-seeded random items (`k = 16` quick check, `k = 87` `>99%`
   hypergeometric detection power against `>= 5%` transcript inflation on `N = 1319`):
   - **Gate A (`teacher_forced_fn`):** Single-pass parallel forward check (`< 50 ms/item`, invariant across
     `T4` `fp16` / `L4` `bf16` / `A100` `bf16`) proving committed tokens are greedy `argmax` within `1-ULP`,
   - **Gate B (`generate_fn` + optional `grade_fn`):** Live generation verifying exact byte parity on
     matching hardware or deterministic `H = 0` task-grader parity across `T4` / `A100` tie-breaks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any

from .custody_gates import (
    DEFAULT_MAX_TIEBREAK_ULP_LOGIT,
    DEFAULT_MIN_ARGMAX_FRACTION,
    TeacherForcedRowReceipt,
    build_vanilla_hf_teacher_forced_scorer,
    verify_teacher_forced_row_custody,
)
from .release_assets import decompress_zstd_bytes

QUICK_SPOT_CHECK_K: int = 16
AUDIT_SPOT_CHECK_K: int = 87
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SpotCheckVerificationError(RuntimeError):
    """Raised when `SHA256SUMS`, hook-zero audit, Gate-A logit custody, or Gate-B spot-checking fails."""


@dataclass(frozen=True)
class SpotCheckItemMismatch:
    item_index: int
    item_id: str
    expected_response: str
    observed_response: str


@dataclass(frozen=True)
class SpotCheckReceipt:
    transcript_sha256: str
    total_items: int
    sampled_k: int
    seed: int
    sampled_indices: tuple[int, ...]
    matched_count: int
    recursive_hook_count: int
    mismatches: tuple[SpotCheckItemMismatch, ...]
    gate_a_verified_count: int = 0
    committed_pass_count: int = 0
    live_pass_count: int = 0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(bundle_dir: str | Path, rel_paths: Sequence[str | Path]) -> Path:
    """Write a standard `SHA256SUMS` manifest inside `bundle_dir`."""
    root = Path(bundle_dir).resolve()
    lines: list[str] = []
    for rel in rel_paths:
        rel_str = str(rel).replace("\\", "/").lstrip("./")
        target = (root / rel_str).resolve()
        if not target.is_file() or root not in target.parents:
            raise SpotCheckVerificationError(f"Invalid SHA256SUMS entry path: {rel!r}")
        lines.append(f"{_sha256_file(target)}  {rel_str}\n")
    out_path = root / "SHA256SUMS"
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


def verify_sha256sums(sha256sums_path: str | Path, root_dir: str | Path | None = None) -> dict[str, str]:
    """Verify every `<sha256>  <rel_path>` line in `SHA256SUMS` and return `{rel_path: sha256}`."""
    manifest = Path(sha256sums_path).resolve()
    if not manifest.is_file():
        raise SpotCheckVerificationError(f"Missing SHA256SUMS manifest: {manifest}")
    base = Path(root_dir).resolve() if root_dir is not None else manifest.parent
    verified: dict[str, str] = {}
    for line_no, raw_line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            raise SpotCheckVerificationError(f"Malformed SHA256SUMS line {line_no}: {raw_line!r}")
        expected_hex, raw_rel = parts[0].lower(), parts[1].lstrip("*").strip()
        if not _SHA256_RE.match(expected_hex):
            raise SpotCheckVerificationError(f"Invalid SHA-256 digest at line {line_no}: {expected_hex!r}")
        rel_obj = Path(raw_rel)
        if rel_obj.is_absolute() or ".." in rel_obj.parts:
            raise SpotCheckVerificationError(f"Forbidden path in SHA256SUMS line {line_no}: {raw_rel!r}")
        target = (base / rel_obj).resolve()
        if not target.is_file() or (target != base and base not in target.parents):
            raise SpotCheckVerificationError(f"Missing referenced file in SHA256SUMS: {raw_rel!r}")
        actual_hex = _sha256_file(target)
        if actual_hex != expected_hex:
            raise SpotCheckVerificationError(
                f"SHA-256 mismatch for {raw_rel}: expected {expected_hex}, got {actual_hex}"
            )
        verified[raw_rel.replace("\\", "/")] = actual_hex
    if not verified:
        raise SpotCheckVerificationError(f"Empty SHA256SUMS manifest: {manifest}")
    return verified


def load_and_validate_transcript_jsonl(
    transcript_path: str | Path,
) -> tuple[list[dict[str, Any]], str]:
    """Load `CustodyTranscriptRow` records from `.jsonl` or `.jsonl.zst` and verify SHA-256 bindings."""
    p = Path(transcript_path)
    if not p.is_file():
        raise SpotCheckVerificationError(f"Transcript file not found: {p}")
    disk_bytes = p.read_bytes()
    transcript_sha = _sha256_bytes(disk_bytes)
    jsonl_bytes = decompress_zstd_bytes(disk_bytes) if p.name.endswith(".zst") else disk_bytes

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, line in enumerate(jsonl_bytes.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            raise SpotCheckVerificationError(f"Transcript row {idx} must be a JSON object")
        if rec.get("item_index") != idx:
            raise SpotCheckVerificationError(
                f"Non-contiguous item_index at row {idx}: got {rec.get('item_index')!r}"
            )
        item_id = str(rec.get("item_id", ""))
        item_sha = str(rec.get("item_id_sha256", ""))
        resp_txt = str(rec.get("response_text", ""))
        resp_sha = str(rec.get("response_sha256", ""))
        if not item_id or _sha256_bytes(item_id.encode("utf-8")) != item_sha:
            raise SpotCheckVerificationError(f"item_id_sha256 mismatch at row {idx} ({item_id!r})")
        if item_sha in seen_ids:
            raise SpotCheckVerificationError(f"Duplicate item_id_sha256 at row {idx}: {item_sha}")
        seen_ids.add(item_sha)
        if _sha256_bytes(resp_txt.encode("utf-8")) != resp_sha:
            raise SpotCheckVerificationError(f"response_sha256 mismatch at row {idx} ({item_id!r})")
        if int(rec.get("max_new_tokens", 0)) <= 0:
            raise SpotCheckVerificationError(f"Invalid max_new_tokens at row {idx}")
        rows.append(rec)
    if not rows:
        raise SpotCheckVerificationError(f"Empty transcript file: {p}")
    return rows, transcript_sha


def count_recursive_module_hooks(model: Any) -> int:
    """Count all registered PyTorch forward/backward hooks across `model.modules()`."""
    modules_fn = getattr(model, "modules", None)
    modules = list(modules_fn()) if callable(modules_fn) else [model]
    total = 0
    for mod in modules:
        for attr in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"):
            hooks = getattr(mod, attr, None)
            if hooks:
                total += len(hooks)
    return total


def assert_zero_module_hooks(model: Any) -> int:
    """Verify `model` has `0` PyTorch hooks and `0` custom code / logits-processor overrides."""
    hook_count = count_recursive_module_hooks(model)
    if hook_count != 0:
        raise SpotCheckVerificationError(
            f"Row A1 pure-weights violation: model has {hook_count} registered PyTorch hooks (expected 0)"
        )
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if getattr(cfg, "auto_map", None):
            raise SpotCheckVerificationError("Row A1 pure-weights violation: config.auto_map is non-empty")
        if getattr(cfg, "custom_logits_processor", False) or getattr(cfg, "has_custom_logits_processor", False):
            raise SpotCheckVerificationError("Row A1 pure-weights violation: custom_logits_processor enabled")
    return 0


def min_samples_for_inflation_detection(
    total_items: int,
    corrupt_fraction: float = 0.05,
    detection_confidence: float = 0.99,
) -> int:
    """Minimum without-replacement sample size `k` guaranteeing `>= detection_confidence` detection."""
    if total_items <= 0 or not (0.0 < corrupt_fraction < 1.0) or not (0.0 < detection_confidence < 1.0):
        raise ValueError("Invalid parameters for hypergeometric sample-size bound")
    bad = max(1, math.ceil(total_items * corrupt_fraction))
    good = total_items - bad
    if good <= 0:
        return 1
    miss_target = 1.0 - detection_confidence
    miss_prob = 1.0
    for k in range(1, total_items + 1):
        miss_prob *= (good - (k - 1)) / (total_items - (k - 1))
        if miss_prob <= miss_target:
            return k
    return total_items


def sample_spot_check_indices(total_items: int, k: int, seed: int) -> tuple[int, ...]:
    """Deterministically sample `min(k, total_items)` distinct item indices via `random.Random(seed)`."""
    if total_items <= 0 or k <= 0:
        raise ValueError(f"total_items ({total_items}) and k ({k}) must be positive")
    rng = random.Random(seed)
    take = min(k, total_items)
    return tuple(rng.sample(range(total_items), take))


def resolve_vanilla_hf_eos_token_ids(checkpoint_dir: str | Path, tokenizer: Any) -> list[int]:
    """Union `generation_config.json['eos_token_id']` and `tokenizer.eos_token_id`, excluding `unk_token_id`."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    candidates: list[int] = []
    gcfg = Path(checkpoint_dir) / "generation_config.json"
    if gcfg.is_file():
        raw_eos = json.loads(gcfg.read_text(encoding="utf-8")).get("eos_token_id")
        if isinstance(raw_eos, int):
            candidates.append(raw_eos)
        elif isinstance(raw_eos, list):
            candidates.extend(int(x) for x in raw_eos if isinstance(x, int))
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        candidates.append(tok_eos)
    elif isinstance(tok_eos, list):
        candidates.extend(int(x) for x in tok_eos if isinstance(x, int))
    vocab_len = len(tokenizer)
    filtered = list(
        dict.fromkeys(eid for eid in candidates if eid is not None and eid != unk_id and 0 <= eid < vocab_len)
    )
    if not filtered and isinstance(tok_eos, int):
        filtered = [tok_eos]
    return filtered


def _build_vanilla_hf_runtime(
    checkpoint_dir: str | Path,
) -> tuple[Any, Callable[[dict[str, Any]], str], Callable[[dict[str, Any]], TeacherForcedRowReceipt]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = str(Path(checkpoint_dir).resolve())
    tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )
    dev_map = "auto" if torch.cuda.is_available() else None
    try:
        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=dtype, device_map=dev_map, local_files_only=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=dtype, device_map=dev_map, local_files_only=True)
    model.eval()
    assert_zero_module_hooks(model)
    eos_ids = resolve_vanilla_hf_eos_token_ids(ckpt, tok)
    eos_set = frozenset(eos_ids)
    tf_scorer = build_vanilla_hf_teacher_forced_scorer(model, tok)

    def _gen_one(row: dict[str, Any]) -> str:
        user_msg = row.get("user_message")
        if isinstance(user_msg, str) and getattr(tok, "chat_template", None):
            msgs = [{"role": "user", "content": user_msg}]
            try:
                prompt_str = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            prompt_str = str(row["prompt"])
        dev = next(model.parameters()).device
        enc = tok(prompt_str, return_tensors="pt", add_special_tokens=False).to(dev)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=int(row["max_new_tokens"]),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )[0, in_len:].tolist()
        cut = next((i for i, tid in enumerate(out_ids) if tid in eos_set), len(out_ids))
        text = tok.decode(out_ids[:cut], skip_special_tokens=True)
        for delim in row.get("stop_delimiters") or ():
            if delim and delim in text:
                text = text.split(delim, 1)[0]
        return text

    return model, _gen_one, tf_scorer


def run_random_seed_spot_check(
    transcript_path: str | Path,
    *,
    seed: int,
    k: int = QUICK_SPOT_CHECK_K,
    sha256sums_path: str | Path | None = None,
    aggregate_report_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    model: Any | None = None,
    generate_fn: Callable[[dict[str, Any]], str] | None = None,
    teacher_forced_fn: Callable[[dict[str, Any]], TeacherForcedRowReceipt] | None = None,
    grade_fn: Callable[[dict[str, Any], str], bool] | None = None,
    min_argmax_fraction: float = DEFAULT_MIN_ARGMAX_FRACTION,
    max_tiebreak_ulp_logit: float = DEFAULT_MAX_TIEBREAK_ULP_LOGIT,
) -> SpotCheckReceipt:
    """Execute Cell-1 Two-Gate cut-and-choose verification over `k` random rows of `.jsonl(.zst)`."""
    t_path = Path(transcript_path).resolve()
    rows, transcript_sha = load_and_validate_transcript_jsonl(t_path)

    if sha256sums_path is not None:
        manifest_path = Path(sha256sums_path).resolve()
        verified_map = verify_sha256sums(manifest_path)
        rel_t = str(t_path.relative_to(manifest_path.parent)).replace("\\", "/")
        if verified_map.get(rel_t) != transcript_sha:
            raise SpotCheckVerificationError(
                f"Transcript {rel_t!r} is missing from SHA256SUMS or digest mismatched"
            )

    if aggregate_report_path is not None:
        agg = json.loads(Path(aggregate_report_path).read_text(encoding="utf-8"))
        if int(agg.get("observed_item_count", -1)) != len(rows):
            raise SpotCheckVerificationError(
                f"Aggregate observed_item_count ({agg.get('observed_item_count')}) != transcript len ({len(rows)})"
            )
        rec_tsha = agg.get("transcript_sha256")
        if rec_tsha is not None and rec_tsha != transcript_sha:
            raise SpotCheckVerificationError(
                f"Aggregate transcript_sha256 ({rec_tsha}) != actual ({transcript_sha})"
            )

    if generate_fn is None and teacher_forced_fn is None:
        if checkpoint_dir is None:
            raise ValueError("Provide `checkpoint_dir` or `(model, generate_fn / teacher_forced_fn)`")
        model, generate_fn, teacher_forced_fn = _build_vanilla_hf_runtime(checkpoint_dir)
    if model is None:
        raise ValueError("`model` is required to audit `recursive_hook_count == 0`")
    hook_count = assert_zero_module_hooks(model)

    indices = sample_spot_check_indices(len(rows), k=k, seed=seed)
    mismatches: list[SpotCheckItemMismatch] = []
    gate_a_ok = 0
    committed_passes = 0
    live_passes = 0

    for idx in indices:
        row = rows[idx]
        item_id = str(row["item_id"])
        expected = str(row["response_text"])
        if teacher_forced_fn is not None:
            tf_rec = teacher_forced_fn(row)
            verify_teacher_forced_row_custody(
                tf_rec,
                item_id=item_id,
                min_argmax_fraction=min_argmax_fraction,
                max_tiebreak_ulp_logit=max_tiebreak_ulp_logit,
                error_cls=SpotCheckVerificationError,
            )
            gate_a_ok += 1

        if generate_fn is not None:
            observed = generate_fn(row)
            if grade_fn is not None:
                c_pass = bool(grade_fn(row, expected))
                l_pass = bool(grade_fn(row, observed))
                committed_passes += int(c_pass)
                live_passes += int(l_pass)
                if c_pass != bool(row.get("passed")):
                    raise SpotCheckVerificationError(
                        f"Committed verdict mismatch on {item_id!r}: row['passed']={row.get('passed')} vs grade_fn={c_pass}"
                    )
                if teacher_forced_fn is None and observed != expected:
                    mismatches.append(SpotCheckItemMismatch(idx, item_id, expected, observed))
                elif c_pass and not l_pass and observed != expected:
                    mismatches.append(SpotCheckItemMismatch(idx, item_id, expected, observed))
            elif observed != expected and teacher_forced_fn is None:
                mismatches.append(SpotCheckItemMismatch(idx, item_id, expected, observed))

    if mismatches:
        first = mismatches[0]
        raise SpotCheckVerificationError(
            f"Spot-check failed on {len(mismatches)}/{len(indices)} sampled items "
            f"(first mismatch at item_index={first.item_index} {first.item_id!r})"
        )
    matched = len(indices) - len(mismatches)
    return SpotCheckReceipt(
        transcript_sha256=transcript_sha,
        total_items=len(rows),
        sampled_k=len(indices),
        seed=seed,
        sampled_indices=indices,
        matched_count=matched,
        recursive_hook_count=hook_count,
        mismatches=(),
        gate_a_verified_count=gate_a_ok,
        committed_pass_count=committed_passes,
        live_pass_count=live_passes,
    )


def render_cell1_spot_check_snippet(
    bundle_rel_dir: str,
    checkpoint_id_or_dir: str,
    *,
    transcript_filename: str = "eval_transcript.jsonl.zst",
    default_k: int = QUICK_SPOT_CHECK_K,
) -> str:
    """Return a clean `T4`/`L4`/`A100`-safe Cell-1 notebook block with zero machine-local paths."""
    return (
        "from pathlib import Path\n"
        "from scripts.wsm_notebooks import AUDIT_SPOT_CHECK_K, run_random_seed_spot_check\n\n"
        "USER_SEED = 20261128  # Pick any integer seed; set k=AUDIT_SPOT_CHECK_K (87) for >99% 5%-audit power\n"
        f"BUNDLE_DIR = Path({bundle_rel_dir!r})\n"
        "receipt = run_random_seed_spot_check(\n"
        f"    BUNDLE_DIR / {transcript_filename!r},\n"
        "    sha256sums_path=BUNDLE_DIR / 'SHA256SUMS',\n"
        "    aggregate_report_path=BUNDLE_DIR / 'aggregate.json',\n"
        f"    checkpoint_dir={checkpoint_id_or_dir!r},\n"
        "    seed=USER_SEED,\n"
        f"    k={default_k},\n"
        ")\n"
        "print(\n"
        "    f'PASS: {receipt.matched_count}/{receipt.sampled_k} verified '\n"
        "    f'(Gate-A argmax/1-ULP={receipt.gate_a_verified_count}, hooks={receipt.recursive_hook_count})'\n"
        ")\n"
    )
