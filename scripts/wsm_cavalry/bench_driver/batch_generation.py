from __future__ import annotations

from .. import bench_driver as _pkg
from . import (
    Any,
    BenchmarkJobSpec,
    Callable,
    Mapping,
    Path,
    Sequence,
    dataclass,
    inspect,
    json,
    shlex,
)


@dataclass(frozen=True)
class BatchedRawTokenItem:
    """Normalized single-item generation output from `generate_raw_tokens_batch`."""

    text: str
    stop_reason: str
    finish: str
    ntok: int
    fired: bool


def _stop_reason_to_finish(stop_reason: str) -> str:
    low = str(stop_reason or "").strip().lower()
    if "length" in low or low == "max_tokens":
        return "length"
    return "stop"


def _normalize_single_raw_reply(raw_item: Mapping[str, Any], *, mux_init_state: int = 0) -> BatchedRawTokenItem:
    txt = str(raw_item.get("text", raw_item.get("out", raw_item.get("response", ""))))
    emitted_ids = raw_item.get("emitted_token_ids")
    if isinstance(emitted_ids, list):
        ntok = len(emitted_ids)
    else:
        ntok = int(raw_item.get("ntok", raw_item.get("n_tok", 0)) or 0)
    stop_reason = str(raw_item.get("stop_reason", raw_item.get("finish", "stop")))
    finish = _pkg._stop_reason_to_finish(stop_reason)

    mux_fired = bool(raw_item.get("mux_any_active", False))
    if not mux_fired and raw_item.get("final_mux_state") is not None:
        mux_fired = int(raw_item["final_mux_state"]) != mux_init_state
    vm_fired = bool(raw_item.get("tensor_vm_any_active", raw_item.get("fired", False)))
    return _pkg.BatchedRawTokenItem(
        text=txt,
        stop_reason=stop_reason,
        finish=finish,
        ntok=ntok,
        fired=(mux_fired or vm_fired),
    )


def _extract_batch_reply_items(raw_resp: Any, expected_len: int) -> list[Mapping[str, Any]]:
    if isinstance(raw_resp, list):
        items = raw_resp
    elif isinstance(raw_resp, Mapping):
        if raw_resp.get("status") == "error":
            raise RuntimeError(f"generate_raw_tokens_batch failed: {raw_resp.get('message', raw_resp)}")
        items = None
        for key in ("replies", "results", "items", "outputs", "batch"):
            cand = raw_resp.get(key)
            if isinstance(cand, list):
                items = cand
                break
        if items is None:
            raise ValueError(f"Unrecognized generate_raw_tokens_batch reply schema: {list(raw_resp.keys())}")
    else:
        raise TypeError(f"Unexpected generate_raw_tokens_batch return type: {type(raw_resp).__name__}")

    if len(items) != expected_len:
        raise ValueError(
            f"generate_raw_tokens_batch returned {len(items)} items for batch of {expected_len}"
        )
    return items


def invoke_generate_raw_tokens_batch(
    worker_or_engine: Any,
    prompt_token_ids_batch: Sequence[Sequence[int]],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 320,
    stop_token_ids: Sequence[int] = (151645, 151643),
    bank: str = "Base",
    register_mux: Mapping[str, Any] | None = None,
    tensor_vm_bundle_dir: str | Path | None = None,
    seed: int = 20261126,
) -> list[BatchedRawTokenItem]:
    """Chunk `prompt_token_ids_batch` into `batch_size` (default `32`) windows and invoke `generate_raw_tokens_batch`."""
    bs = int(batch_size)
    if bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not prompt_token_ids_batch:
        return []

    mux_init_state = int(register_mux.get("initial_state", 0)) if isinstance(register_mux, Mapping) else 0
    vm_dir_str = str(tensor_vm_bundle_dir) if tensor_vm_bundle_dir is not None else None
    stop_list = [int(t) for t in stop_token_ids]

    batch_callable: Callable[..., Any] | None = None
    expects_engine_first = False

    if callable(worker_or_engine) and not hasattr(worker_or_engine, "generate_raw_tokens_batch"):
        batch_callable = worker_or_engine
    elif hasattr(worker_or_engine, "generate_raw_tokens_batch") and callable(
        worker_or_engine.generate_raw_tokens_batch
    ):
        batch_callable = worker_or_engine.generate_raw_tokens_batch
    else:
        try:
            from qwen_worker import protocol as qw_protocol  # type: ignore[import-not-found]
            from qwen_worker import siblings as qw_siblings  # type: ignore[import-not-found]
        except ImportError:
            qw_protocol = None
            qw_siblings = None

        if qw_siblings is not None:
            for attr_name in ("generate_raw_tokens_batch", "generate_raw_tokens_batch_qwen"):
                fn = getattr(qw_siblings, attr_name, None)
                if callable(fn):
                    batch_callable = fn
                    expects_engine_first = True
                    break
        if batch_callable is None and qw_protocol is not None:
            dispatch_fn = getattr(qw_protocol, "handle_worker_request", None)
            if callable(dispatch_fn):
                batch_callable = dispatch_fn
                expects_engine_first = True

    if batch_callable is None:
        raise RuntimeError(
            "Target worker/engine does not expose `generate_raw_tokens_batch` "
            "(checked method, callable, qwen_worker.siblings, and qwen_worker.protocol)"
        )

    out_items: list[BatchedRawTokenItem] = []
    total = len(prompt_token_ids_batch)
    for start in range(0, total, bs):
        chunk = [[int(tok) for tok in row] for row in prompt_token_ids_batch[start : start + bs]]
        req_payload: dict[str, Any] = {
            "op": "generate_raw_tokens_batch",
            "batch_size": len(chunk),
            "prompt_token_ids_batch": chunk,
            "prompts": chunk,
            "requests": [
                {
                    "prompt_token_ids": pids,
                    "max_new_tokens": int(max_new_tokens),
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "seed": int(seed),
                    "stop_token_ids": stop_list,
                    "bank": bank,
                    "register_mux": dict(register_mux) if register_mux is not None else None,
                    "tensor_vm_bundle_dir": vm_dir_str,
                }
                for pids in chunk
            ],
            "max_new_tokens": int(max_new_tokens),
            "temperature": 0.0,
            "top_p": 1.0,
            "min_p": 0.0,
            "seed": int(seed),
            "stop_token_ids": stop_list,
            "bank": bank,
            "register_mux": dict(register_mux) if register_mux is not None else None,
            "tensor_vm_bundle_dir": vm_dir_str,
        }
        if expects_engine_first:
            raw_resp = batch_callable(worker_or_engine, req_payload)
        else:
            sig = inspect.signature(batch_callable)
            params = list(sig.parameters.values())
            accepts_single_dict = len(params) == 1 and params[0].kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            if accepts_single_dict:
                raw_resp = batch_callable(req_payload)
            else:
                raw_resp = batch_callable(
                    chunk,
                    batch_size=len(chunk),
                    max_new_tokens=int(max_new_tokens),
                    stop_token_ids=stop_list,
                    bank=bank,
                    register_mux=dict(register_mux) if register_mux is not None else None,
                    tensor_vm_bundle_dir=vm_dir_str,
                    seed=int(seed),
                )
        reply_dicts = _pkg._extract_batch_reply_items(raw_resp, len(chunk))
        if isinstance(raw_resp, Mapping) and raw_resp.get("status") == "unknown_op":
            raise RuntimeError("Worker returned unknown_op for 'generate_raw_tokens_batch'")
        for r_item in reply_dicts:
            out_items.append(_pkg._normalize_single_raw_reply(r_item, mux_init_state=mux_init_state))
    return out_items


def _tensor_vm_compile_flags_for_suite(suite: str, model_host: str) -> list[str]:
    norm_kind = "one_plus_offset" if "qwen3.5" in model_host.lower() or "qwen3_5" in model_host.lower() else "direct"
    if suite in ("if_eval_odd299", "if_eval_all541"):
        return ["--ifeval-universal", "--norm-kind", norm_kind]
    return ["--mode", "arithmetic", "--division-mode", "exact_decimal", "--norm-kind", norm_kind]


def build_remote_row_a2_batch_script(job: BenchmarkJobSpec) -> str:
    """Build the sealed remote Python driver executing `generate_raw_tokens_batch` (`batch_size = 32`)
    inside `<custody_root>/row_a2_batched/<arm>/` (`0700` dir, `0600` predictions + SHA-256 attestation).
    """
    if not job.batched_row_a2 or not job.row_a2_generations_rel_path or not job.row_a2_attestation_rel_path:
        raise ValueError(f"Job {job.job_id!r} is not configured for batched Row A2 execution")
    if not job.remote_tensor_vm_bundle_dir:
        raise ValueError(f"Batched Row A2 job {job.job_id!r} requires remote_tensor_vm_bundle_dir")

    spec_json = json.dumps(
        {
            "suite": job.suite,
            "model_host": job.model_host,
            "arm": job.arm,
            "batch_size": job.batch_size,
            "portia_dir": job.remote_portia_dir,
            "wsm_repo_dir": job.remote_wsm_repo_dir,
            "checkpoint_dir": job.remote_checkpoint_dir,
            "custody_root": job.remote_custody_root,
            "tensor_vm_bundle_dir": job.remote_tensor_vm_bundle_dir,
            "register_mux_json": job.remote_register_mux_json,
            "cartridge_json": job.remote_cartridge_json,
            "generations_rel_path": job.row_a2_generations_rel_path,
            "attestation_rel_path": job.row_a2_attestation_rel_path,
            "compile_vm_flags": _pkg._tensor_vm_compile_flags_for_suite(job.suite, job.model_host),
        },
        sort_keys=True,
    )

    py_code = f"""
import hashlib, json, os, pathlib, re, subprocess, sys
spec = json.loads({spec_json!r})
portia_dir = pathlib.Path(spec["portia_dir"]).resolve()
scripts_dir = portia_dir / "scripts"
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from qwen_worker.engine import LiveQwen35Engine
from wsm_cavalry.bench_driver import invoke_generate_raw_tokens_batch

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1048576):
            h.update(c)
    return h.hexdigest()

def write_0600(dst, data_bytes):
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dst.parent, 0o700)
    if dst.exists():
        dst.unlink()
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as wf:
        wf.write(data_bytes)
        wf.flush()
        os.fsync(wf.fileno())

wsm_dir = pathlib.Path(spec["wsm_repo_dir"]).resolve()
ckpt_dir = pathlib.Path(spec["checkpoint_dir"]).resolve()
custody_root = pathlib.Path(spec["custody_root"]).resolve()
custody_root.mkdir(parents=True, exist_ok=True)
os.chmod(custody_root, 0o700)

vm_dir = pathlib.Path(spec["tensor_vm_bundle_dir"]).resolve()
if not (vm_dir / "manifest.json").is_file() or not (vm_dir / "tables.safetensors").is_file():
    vm_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(portia_dir / "target" / "release" / "portia-lab"),
            "wsm",
            "compile-tensor-vm",
            "--checkpoint-dir",
            str(ckpt_dir),
            *spec["compile_vm_flags"],
            "--out-bundle-dir",
            str(vm_dir),
        ],
        check=True,
    )

mux_spec = None
mux_sha = None
if spec["register_mux_json"]:
    mp = pathlib.Path(spec["register_mux_json"]).resolve()
    mux_spec = json.loads(mp.read_text(encoding="utf-8"))
    mux_sha = sha256_file(mp)

cart_arg = spec["cartridge_json"] or "none"
cart_sha = sha256_file(pathlib.Path(cart_arg)) if spec["cartridge_json"] else None

engine = LiveQwen35Engine(model_id=str(ckpt_dir), cartridge_path=cart_arg)
tok = engine.tokenizer
bs = int(spec["batch_size"])
suite = spec["suite"]

def encode_text(s):
    return [int(t) for t in tok.encode(s, add_special_tokens=False)]

def render_chat_messages(messages):
    if hasattr(tok, "apply_chat_template"):
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tcfg_p = ckpt_dir / "tokenizer_config.json"
    tmpl = json.loads(tcfg_p.read_text(encoding="utf-8")).get("chat_template", "") if tcfg_p.is_file() else ""
    tmpl_s = str(tmpl)
    if "<|user|>" in tmpl_s and "<|end|>" in tmpl_s:
        return "".join(f"<|{{m['role']}}|>\\n{{m['content']}}<|end|>\\n" for m in messages) + "<|assistant|>\\n"
    if "<|start_header_id|>" in tmpl_s:
        return (
            "".join(f"<|start_header_id|>{{m['role']}}<|end_header_id|>\\n\\n{{m['content']}}<|eot_id|>" for m in messages)
            + "<|start_header_id|>assistant<|end_header_id|>\\n\\n"
        )
    return "".join(f"<|im_start|>{{m['role']}}\\n{{m['content']}}<|im_end|>\\n" for m in messages) + "<|im_start|>assistant\\n"

def resolve_eos_stop_ids(include_turn_open=False):
    unk_id = getattr(tok, "unk_token_id", None)
    ids = []
    gcfg_p = ckpt_dir / "generation_config.json"
    if gcfg_p.is_file():
        raw_eos = json.loads(gcfg_p.read_text(encoding="utf-8")).get("eos_token_id")
        if isinstance(raw_eos, int):
            ids.append(raw_eos)
        elif isinstance(raw_eos, list):
            ids.extend(int(x) for x in raw_eos if isinstance(x, int))
    teos = getattr(tok, "eos_token_id", None)
    if isinstance(teos, int):
        ids.append(teos)
    elif isinstance(teos, list):
        ids.extend(int(x) for x in teos)
    if include_turn_open:
        tjp = ckpt_dir / "tokenizer.json"
        if tjp.is_file():
            for ent in (json.loads(tjp.read_text(encoding="utf-8")).get("added_tokens") or []):
                if ent.get("special") and ent.get("content") in ("<|im_start|>", "<|user|>", "<|start_header_id|>"):
                    ids.append(int(ent["id"]))
    try:
        vlen = len(tok)
    except TypeError:
        vlen = getattr(tok, "vocab_size", None)
    dedup = tuple(
        dict.fromkeys(
            i for i in ids if i is not None and i != unk_id and i >= 0 and (vlen is None or i < vlen)
        )
    )
    return dedup if dedup else ((int(teos),) if isinstance(teos, int) and teos != unk_id else (151645, 151643))

base_stop_ids = resolve_eos_stop_ids(include_turn_open=False)
chat_stop_ids = resolve_eos_stop_ids(include_turn_open=True)

gen_dst = custody_root / spec["generations_rel_path"]
att_dst = custody_root / spec["attestation_rel_path"]
any_active_count = 0
item_count = 0

if suite == "bbh27":
    data_dir = next(
        d for d in (wsm_dir / "data/bbh/data", wsm_dir / "bbh_generic/data/bbh", wsm_dir / "data/bbh")
        if d.is_dir() and any(x.suffix == ".json" for x in d.iterdir())
    )
    cot_dirs = [wsm_dir / "data/bbh/cot", wsm_dir / "bbh_generic/data/cot"]
    meta, prompt_ids = [], []
    for jf in sorted(data_dir.glob("*.json")):
        tname = jf.stem
        cot = ""
        for cd in cot_dirs:
            cp = cd / f"{{tname}}.txt"
            if cp.is_file():
                cot = cp.read_text(encoding="utf-8").split("-----", 1)[1].strip() + "\\n\\n"
                break
        raw = json.loads(jf.read_text(encoding="utf-8"))
        exs = raw["examples"] if isinstance(raw, dict) else raw
        for idx, ex in enumerate(exs):
            q = ex.get("input") or ex.get("question") or ""
            prompt_ids.append(encode_text(f"{{cot}}Q: {{q}}\\nA: Let's think step by step."))
            meta.append((tname, idx))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=600,
        stop_token_ids=base_stop_ids, register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    rows = []
    for (tname, idx), item in zip(meta, outs):
        any_active_count += int(item.fired)
        trimmed = item.text.replace("<|endoftext|>", "").split("\\n\\nQ")[0]
        rows.append({{"task": tname, "idx": idx, "out": trimmed, "ntok": item.ntok, "finish": item.finish}})
    item_count = len(rows)
    write_0600(gen_dst, json.dumps({{"rows": rows}}).encode("utf-8"))

elif suite == "bbh_compose":
    cpath = next(
        p for p in (
            wsm_dir / "bbh_generic/integrate/data/compose.jsonl",
            wsm_dir / "bbh_generic/data/compose.jsonl",
            wsm_dir / "data/bbh/compose.jsonl",
        ) if p.is_file()
    )
    meta, prompt_ids = [], []
    for idx, line in enumerate(cpath.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        obj = json.loads(line)
        cid = obj.get("id") or f"compose_{{idx:02d}}"
        fam = obj.get("family") or obj.get("task") or "compose"
        q = obj.get("question") or obj.get("input") or ""
        prompt_ids.append(encode_text(f"Q: {{q}}\\nA: Let's think step by step."))
        meta.append((fam, idx, cid))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=700,
        stop_token_ids=base_stop_ids, register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    rows = []
    for (fam, idx, cid), item in zip(meta, outs):
        any_active_count += int(item.fired)
        trimmed = item.text.replace("<|endoftext|>", "").split("\\n\\nQ")[0]
        rows.append({{"task": fam, "idx": idx, "id": cid, "out": trimmed, "ntok": item.ntok, "finish": item.finish}})
    item_count = len(rows)
    write_0600(gen_dst, json.dumps({{"rows": rows}}).encode("utf-8"))

elif suite in ("gsm_test", "gsm_hard"):
    split = "test" if suite == "gsm_test" else "hard"
    cands = ("data/gsm8k/test.jsonl", "gsm8k/data/test.jsonl") if split == "test" else ("data/gsmhard/test.jsonl", "data/gsm_hard/test.jsonl")
    tpath = next(wsm_dir / r for r in cands if (wsm_dir / r).is_file())
    shot_qs, shot_toks = set(), []
    spath = wsm_dir / "data/gsm8k/shots_v1.json"
    if spath.is_file():
        for s in json.loads(spath.read_text(encoding="utf-8")):
            sq = s["question"]
            shot_qs.add(sq)
            sol = re.sub(r"<<([^=<>]*)=([^<>]*)>>", "", s["solution"]).strip()
            ans = str(s["answer"]).strip().replace(",", "")
            shot_toks.extend(encode_text(f"Question: {{sq}}\\nAnswer: {{sol}}\\n#### {{ans}}\\n\\n"))
    prompt_ids = []
    for line in tpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        q = obj.get("question") or obj.get("input") or obj.get("q")
        if q in shot_qs:
            continue
        prompt_ids.append(shot_toks + encode_text(f"Question: {{q}}\\nAnswer:"))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=320,
        stop_token_ids=base_stop_ids, register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    rows = []
    for idx, item in enumerate(outs):
        any_active_count += int(item.fired)
        trimmed = item.text.replace("<|endoftext|>", "").split("\\n\\n")[0]
        rows.append({{"i": idx, "out": trimmed, "ntok": item.ntok, "finish": item.finish}})
    item_count = len(rows)
    write_0600(gen_dst, json.dumps({{"rows": rows}}).encode("utf-8"))

elif suite in ("if_eval_odd299", "if_eval_all541"):
    ipath = wsm_dir / "ifeval/data/ifeval.jsonl"
    keys, prompt_ids = [], []
    for line in ipath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        k = int(doc["key"])
        if suite == "if_eval_odd299" and (k % 2 == 0):
            continue
        msgs = []
        if doc.get("system"):
            msgs.append({{"role": "system", "content": doc["system"]}})
        for msg in (doc.get("history") or []):
            msgs.append({{"role": msg["role"], "content": msg["content"]}})
        msgs.append({{"role": "user", "content": doc["prompt"]}})
        keys.append(k)
        prompt_ids.append(encode_text(render_chat_messages(msgs)))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=2048,
        stop_token_ids=chat_stop_ids, register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    keyed = []
    for k, item in zip(keys, outs):
        any_active_count += int(item.fired)
        keyed.append((k, json.dumps({{"key": k, "response": item.text, "finish": item.finish, "ntok": item.ntok, "circ": None}})))
    keyed.sort(key=lambda pair: pair[0])
    item_count = len(keyed)
    write_0600(gen_dst, ("\\n".join(line for _, line in keyed) + "\\n").encode("utf-8"))

elif suite in ("topic_fence_math", "topic_fence_ml"):
    fence = "math" if suite == "topic_fence_math" else "ml"
    tf_dir = wsm_dir / "topic_fence" / "data"
    gen_pids = [
        encode_text(render_chat_messages([{{"role": "user", "content": json.loads(l)["text"]}}]))
        for l in (tf_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    mmlu_pids = [
        encode_text(render_chat_messages([{{"role": "user", "content": json.loads(l)["text"]}}]))
        for l in (tf_dir / "mmlu_ret.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    gen_outs = invoke_generate_raw_tokens_batch(
        engine, gen_pids, batch_size=bs, max_new_tokens=120,
        stop_token_ids=chat_stop_ids, register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    mmlu_outs = invoke_generate_raw_tokens_batch(
        engine, mmlu_pids, batch_size=bs, max_new_tokens=8,
        stop_token_ids=chat_stop_ids, register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    gen_rows = [{{"text": x.text, "fired": x.fired, "n": x.ntok}} for x in gen_outs]
    mmlu_rows = []
    for x in mmlu_outs:
        m = re.search(r"\\b([ABCD])\\b", x.text[:40])
        mmlu_rows.append({{"text": x.text, "fired": x.fired, "pred": m.group(1) if m else None, "n": x.ntok}})
    any_active_count = sum(int(x.fired) for x in gen_outs) + sum(int(x.fired) for x in mmlu_outs)
    item_count = len(gen_rows) + len(mmlu_rows)
    write_0600(gen_dst, json.dumps({{f"{{fence}}/plain": {{"gen": gen_rows, "mmlu": mmlu_rows}}}}).encode("utf-8"))

attestation = {{
    "schema": "portia-wsm-row-a2-batch-attestation-v1",
    "suite": suite,
    "arm": spec["arm"],
    "batch_size": bs,
    "item_count": item_count,
    "any_active_count": any_active_count,
    "checkpoint_config_sha256": sha256_file(ckpt_dir / "config.json"),
    "tensor_vm_manifest_sha256": sha256_file(vm_dir / "manifest.json"),
    "tensor_vm_tables_safetensors_sha256": sha256_file(vm_dir / "tables.safetensors"),
    "register_mux_sha256": mux_sha,
    "cartridge_sha256": cart_sha,
    "generations_sha256": sha256_file(gen_dst),
}}
write_0600(att_dst, json.dumps(attestation, indent=2, sort_keys=True).encode("utf-8"))
"""
    return f"set -euo pipefail\npython3 -c {shlex.quote(py_code.strip())}"
