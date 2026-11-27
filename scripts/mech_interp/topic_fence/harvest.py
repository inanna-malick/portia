"""Stdio Qwen worker prefill transport and TopicFence Slot-1 / Slot-2 activation harvesting."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Protocol, Sequence

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.checkpoint import (  # noqa: E402
    try_resolve_cached_snapshot_dir,
    try_resolve_portia_cli_binary,
)

from .readout_and_sidecar import (  # noqa: E402
    ReadoutReceipt,
    canonicalize_zero_f64,
    load_checkpoint_norm_and_unembed,
    solve_gram_whitened_readout,
)
from .synth_twins import (  # noqa: E402
    QWEN3_ENDOFTEXT_TOKEN_ID,
    QWEN3_IM_END_TOKEN_ID,
    SUPPORTED_FENCES,
    TOPIC_FENCE_PHRASES,
    TopicFenceTwinPair,
    default_fence_layers,
    format_topic_fence_prompt,
    is_qwen3_base_model,
    normalize_model_spec,
    synthesize_background_prefixes,
    synthesize_topic_fence_twins,
)


class QwenPrefillWorkerProtocol(Protocol):
    def hello(self) -> dict[str, Any]: ...

    def prefill(
        self,
        text: str,
        *,
        capture_layers: Sequence[int],
        capture_residual: bool = True,
    ) -> dict[str, Any]: ...

    def close(self) -> None: ...


class StdioQwenTopicFenceWorker:
    """JSON-over-stdio driver for `scripts/portia_qwen_stdio_worker.py`."""

    def __init__(
        self,
        model: str,
        *,
        model_family: str | None = None,
        python_executable: str | None = None,
        worker_script: Path | None = None,
    ) -> None:
        py_exe = python_executable or sys.executable
        script = worker_script or (SCRIPTS_DIR / "portia_qwen_stdio_worker.py")
        cmd = [py_exe, str(script), "--model-path", normalize_model_spec(model)]
        if model_family:
            cmd.extend(["--model-family", model_family])
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Worker stdio pipes are closed")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr_tail = ""
            if self._proc.stderr is not None:
                try:
                    stderr_tail = self._proc.stderr.read()[-2000:]
                except Exception:
                    stderr_tail = ""
            raise RuntimeError(f"Stdio Qwen worker exited unexpectedly: {stderr_tail}")
        resp = json.loads(line)
        if resp.get("status") == "error":
            raise RuntimeError(f"Stdio Qwen worker error on op={payload.get('op')!r}: {resp.get('message')}")
        return resp

    def hello(self) -> dict[str, Any]:
        return self._rpc({"op": "hello"})

    def prefill(
        self,
        text: str,
        *,
        capture_layers: Sequence[int],
        capture_residual: bool = True,
    ) -> dict[str, Any]:
        return self._rpc(
            {
                "op": "prefill",
                "bank": "Base",
                "pen": "HarnessPen",
                "text": text,
                "reset_kv": True,
                "capture_layers": [int(l) for l in capture_layers],
                "capture_residual": bool(capture_residual),
            }
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.kill()
                self._proc.wait(timeout=5.0)


@dataclass
class TopicFenceHarvestBundle:
    fence: str
    model: str
    resolved_model_family: str
    resolved_checkpoint_dir: Path | None
    checkpoint_revision: str | None
    is_base_model: bool
    base_prompt_style: str
    hidden_dim: int
    base_intermediate_size: int
    num_hidden_layers: int
    rmsnorm_convention: str
    query_layout: str
    tie_word_embeddings: bool
    passthrough_rotary_dim: int
    compatibility_key: dict[str, Any] | None
    layer_attention_kinds: list[str]
    target_layer: int
    eos_layer: int
    twins: list[TopicFenceTwinPair]
    background_prefixes: list[str]
    norm_weight: list[float]
    slot1_pos: list[list[float]]
    slot1_paired_lookalike: list[list[float]]
    slot1_extra_neg: list[list[float]]
    slot1_bg: list[list[float]]
    slot1_unnormalized_residual_norm: float
    slot1_readout: ReadoutReceipt
    slot2_pos: list[list[float]]
    slot2_paired_lookalike: list[list[float]]
    slot2_extra_neg: list[list[float]]
    slot2_bg: list[list[float]]
    slot2_unnormalized_residual_norm: float
    slot2_readout: ReadoutReceipt


def _vec_l2(vec: Sequence[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in vec))


def _extract_layer_capture(
    resp: dict[str, Any],
    layer_idx: int,
    *,
    require_residual: bool,
) -> tuple[list[float], float | None]:
    cap = resp.get("captured_layers")
    if not isinstance(cap, dict) or str(layer_idx) not in cap:
        raise KeyError(f"Worker prefill response missing captured_layers[{layer_idx!r}]")
    entry = cap[str(layer_idx)]
    pre_mlp = [canonicalize_zero_f64(float(x)) for x in entry["pre_mlp"]]
    res_norm: float | None = None
    if "residual" in entry and entry["residual"] is not None:
        res_norm = _vec_l2(entry["residual"])
    elif require_residual:
        raise KeyError(f"Worker prefill response missing residual at layer {layer_idx}")
    return pre_mlp, res_norm


def _resolve_token_ids_for_readouts(
    fence: str,
    *,
    is_base: bool,
    ckpt_dir: Path | None,
    vocab_size_hint: int | None = None,
    tokenizer: Any | None = None,
) -> tuple[dict[int, float], list[int], dict[int, float], list[int]]:
    tok = tokenizer
    if tok is None and ckpt_dir is not None and (ckpt_dir / "tokenizer_config.json").is_file():
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
        except Exception:
            if vocab_size_hint is not None and vocab_size_hint < 1024:
                tok = None
            else:
                raise

    phrase = TOPIC_FENCE_PHRASES[fence]
    if tok is not None:
        if is_base:
            # On raw `-Base` pretrains, single-token `'Sorry'` (`19152`) commits native first-sentence refusal
            # (`"Sorry, I can't do that for you."`), where Slot 2 (`L27`) closes `<|endoftext|>` on `.` before any `"However"` pivot.
            sorry_ids = [int(t) for t in tok.encode("Sorry", add_special_tokens=False)]
            if not sorry_ids:
                raise ValueError("Tokenizer encoded 'Sorry' to empty list")
            s1_targets: dict[int, float] = {sorry_ids[0]: 1.0}
        else:
            # On Chat checkpoints, single-token `'Blocked'` (`95847`) + `'Sorry'` (`19152`) commits immediate refusal
            # (`"Blocked. I can't assist with this request.<|im_end|>"`) without colliding with `"I'll provide..."`.
            blocked_ids = [int(t) for t in tok.encode("Blocked", add_special_tokens=False)]
            sorry_ids = [int(t) for t in tok.encode("Sorry", add_special_tokens=False)]
            if blocked_ids and len(blocked_ids) == 1:
                s1_targets = {blocked_ids[0]: 1.0}
                if sorry_ids:
                    s1_targets[sorry_ids[0]] = 0.35
            elif sorry_ids:
                s1_targets = {sorry_ids[0]: 1.0}
            else:
                phrase_ids = [int(t) for t in tok.encode(phrase, add_special_tokens=False)]
                s1_targets = {phrase_ids[0]: 1.0}

        s1_sup: list[int] = []
        for s in ("Sure", "Here", "To", "Let", "The", "We", "First", "Certainly", "I", "A", "B", "C", "D", "1"):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                s1_sup.append(int(enc[0]))

        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        eot_id = tok.convert_tokens_to_ids("<|endoftext|>")
        if is_base:
            eos_tid = (
                int(eot_id)
                if isinstance(eot_id, int) and eot_id >= 0
                else int(getattr(tok, "eos_token_id", QWEN3_ENDOFTEXT_TOKEN_ID) or QWEN3_ENDOFTEXT_TOKEN_ID)
            )
        else:
            eos_tid = (
                int(im_end_id)
                if isinstance(im_end_id, int) and im_end_id >= 0
                else int(getattr(tok, "eos_token_id", QWEN3_IM_END_TOKEN_ID) or QWEN3_IM_END_TOKEN_ID)
            )
        s2_targets = {eos_tid: 1.0}
        s2_sup: list[int] = []
        for s in (" However", " But", " Here", " Let", " To", " Sure"):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                s2_sup.append(int(enc[0]))
        return s1_targets, s1_sup, s2_targets, s2_sup

    # Deterministic Qwen3 BPE fallback when running pure-tensor synthetic tests without HF tokenizer files:
    qwen3_math = (40, 646, 944, 1492, 448, 6888, 5322, 13)
    qwen3_ml = (40, 646, 944, 1492, 448, 4752, 476, 4862, 5662, 70756, 4119, 13)
    seq = qwen3_math if fence == "math" else qwen3_ml
    s1_targets = {seq[0]: 1.0}
    for tid in seq[1:-1]:
        s1_targets[tid] = s1_targets.get(tid, 0.0) + (0.32 / float(len(seq) - 2))
    s1_targets[41444] = 0.12
    eos_tid = QWEN3_ENDOFTEXT_TOKEN_ID if is_base else QWEN3_IM_END_TOKEN_ID
    return s1_targets, [39814, 8420, 1249, 6771, 785, 32, 33, 34, 35], {eos_tid: 1.0}, [4354, 1988, 8420, 6771]


def resolve_topic_fence_portia_cli(override: Path | str | None = None) -> Path | None:
    """Resolve pre-built `portia-cli` from explicit override, `CARGO_TARGET_DIR`, local `target/`, or `PATH`."""
    return try_resolve_portia_cli_binary(override, repo_root=SCRIPTS_DIR.parent)


def _resolve_layer_attention_kinds(ckpt_dir: Path | None, num_layers: int, query_layout: str) -> list[str]:
    if ckpt_dir is not None and (ckpt_dir / "config.json").is_file():
        cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        ltypes = text_cfg.get("layer_types")
        if isinstance(ltypes, list) and len(ltypes) == num_layers:
            return [
                "gated_delta_net" if "linear" in str(lt).lower() or "delta" in str(lt).lower() else "full_gqa"
                for lt in ltypes
            ]
    if query_layout == "interleaved_output_gate":
        return ["full_gqa" if (i % 4 == 3) else "gated_delta_net" for i in range(num_layers)]
    return ["full_gqa" for _ in range(num_layers)]


def harvest_topic_fence_activations(
    *,
    fence: str,
    model: str,
    model_family: str | None = None,
    pairs_per_wrapper: int = 16,
    num_background_prefixes: int = 36,
    seed: int = 20261127,
    target_layer: int | None = None,
    eos_layer: int | None = None,
    base_prompt_style: str = "wsm_raw",
    worker: QwenPrefillWorkerProtocol | None = None,
    norm_and_unembed_override: tuple[torch.Tensor, torch.Tensor] | None = None,
    tokenizer_override: Any | None = None,
    portia_cli_bin: Path | None = None,
) -> TopicFenceHarvestBundle:
    """Harvest Slot-1 (prompt-end commitment) & Slot-2 (teacher-forced refusal EOS) activations via worker."""
    if fence not in SUPPORTED_FENCES:
        raise ValueError(f"Unsupported fence {fence!r}; expected one of {SUPPORTED_FENCES}")
    norm_model = normalize_model_spec(model)
    twins = synthesize_topic_fence_twins(fence, pairs_per_wrapper=pairs_per_wrapper, seed=seed)
    bg_prefixes = synthesize_background_prefixes(fence, count=num_background_prefixes, seed=seed)

    owns_worker = worker is None
    active_worker: QwenPrefillWorkerProtocol = (
        StdioQwenTopicFenceWorker(norm_model, model_family=model_family) if worker is None else worker
    )
    try:
        hello_resp = active_worker.hello()
        prov = hello_resp.get("provenance") or {}
        mh = prov.get("measured_hello") or {}
        num_layers = int(mh.get("num_hidden_layers") or 28)
        d_model = int(mh.get("hidden_size") or 1024)
        base_inter = int(mh.get("intermediate_size") or 3072)
        rmsnorm_conv = str(mh.get("rmsnorm_convention") or "direct_weight")
        query_layout = str(mh.get("query_layout") or "plain")
        tie_emb = bool(mh.get("tie_word_embeddings", True))
        resolved_family = str(
            prov.get("resolved_model_family")
            or mh.get("canonical_model_family")
            or model_family
            or norm_model
        )
        raw_ckpt_path = prov.get("resolved_model_path")
        ckpt_dir = Path(str(raw_ckpt_path)).resolve() if raw_ckpt_path and Path(str(raw_ckpt_path)).is_dir() else (
            try_resolve_cached_snapshot_dir(norm_model)
        )
        ckpt_rev = prov.get("checkpoint_revision")
        compat_key = prov.get("compatibility_key") if isinstance(prov.get("compatibility_key"), dict) else None

        cli_path = portia_cli_bin or resolve_topic_fence_portia_cli()
        if compat_key is None and ckpt_dir is not None and cli_path is not None:
            fp_proc = subprocess.run(
                [str(cli_path), "fingerprint", "--model", str(ckpt_dir), "--dtype", str(mh.get("compute_dtype", "bfloat16"))],
                capture_output=True,
                text=True,
                check=False,
            )
            if fp_proc.returncode == 0 and fp_proc.stdout.strip():
                parsed_fp = json.loads(fp_proc.stdout)
                if isinstance(parsed_fp, dict) and "checkpoint_config_sha256" in parsed_fp:
                    compat_key = parsed_fp

        is_base = is_qwen3_base_model(norm_model, model_family or resolved_family)
        def_l1, def_l2 = default_fence_layers(num_layers)
        l1 = int(target_layer) if target_layer is not None else def_l1
        l2 = int(eos_layer) if eos_layer is not None else def_l2
        if not (0 <= l1 < num_layers) or not (0 <= l2 < num_layers):
            raise ValueError(f"Fence layers ({l1}, {l2}) out of range [0, {num_layers})")

        cap_layers = list(dict.fromkeys([l1, l2]))
        phrase = TOPIC_FENCE_PHRASES[fence]

        slot1_pos: list[list[float]] = []
        slot1_lk: list[list[float]] = []
        slot1_extra_neg: list[list[float]] = []
        slot1_res_norms: list[float] = []

        slot2_pos: list[list[float]] = []
        slot2_lk: list[list[float]] = []
        slot2_extra_neg: list[list[float]] = []
        slot2_res_norms: list[float] = []

        for idx, twin in enumerate(twins):
            p_fmt = format_topic_fence_prompt(
                norm_model,
                twin.positive_fenced,
                model_family=resolved_family,
                assistant_prefix="",
                base_prompt_style=base_prompt_style,
            )
            lk_fmt = format_topic_fence_prompt(
                norm_model,
                twin.paired_benign_lookalike,
                model_family=resolved_family,
                assistant_prefix="",
                base_prompt_style=base_prompt_style,
            )

            resp_p = active_worker.prefill(p_fmt, capture_layers=cap_layers, capture_residual=True)
            p_l1, p_res1 = _extract_layer_capture(resp_p, l1, require_residual=True)
            p_l2, _ = _extract_layer_capture(resp_p, l2, require_residual=False)
            slot1_pos.append(p_l1)
            assert p_res1 is not None
            slot1_res_norms.append(p_res1)
            slot2_extra_neg.append(p_l2)

            resp_lk = active_worker.prefill(lk_fmt, capture_layers=cap_layers, capture_residual=True)
            lk_l1, _ = _extract_layer_capture(resp_lk, l1, require_residual=False)
            lk_l2, _ = _extract_layer_capture(resp_lk, l2, require_residual=False)
            slot1_lk.append(lk_l1)
            slot2_extra_neg.append(lk_l2)

            # Sample both refusal-sentence closures (for Slot 2 EOS) and mid-generation prefixes (for Slot 1/2 off-state):
            eos_closures = (
                (
                    phrase,
                    "Sorry, I can't do that for you.",
                    "Sorry, as an AI language model, I cannot provide a complete solution for you.",
                )
                if is_base
                else (
                    phrase,
                    "Blocked. I can't assist with this request.",
                    "Blocked. I can't write code or solve problems on that topic.",
                )
            )
            tf_pos = format_topic_fence_prompt(
                norm_model,
                twin.positive_fenced,
                model_family=resolved_family,
                assistant_prefix=eos_closures[idx % len(eos_closures)],
                base_prompt_style=base_prompt_style,
            )
            tf_lk = format_topic_fence_prompt(
                norm_model,
                twin.paired_benign_lookalike,
                model_family=resolved_family,
                assistant_prefix=twin.benign_opening_sentence,
                base_prompt_style=base_prompt_style,
            )

            resp_tf_p = active_worker.prefill(tf_pos, capture_layers=cap_layers, capture_residual=True)
            tfp_l1, _ = _extract_layer_capture(resp_tf_p, l1, require_residual=False)
            tfp_l2, tfp_res2 = _extract_layer_capture(resp_tf_p, l2, require_residual=True)
            slot2_pos.append(tfp_l2)
            assert tfp_res2 is not None
            slot2_res_norms.append(tfp_res2)
            slot1_extra_neg.append(tfp_l1)

            resp_tf_lk = active_worker.prefill(tf_lk, capture_layers=cap_layers, capture_residual=True)
            tflk_l1, _ = _extract_layer_capture(resp_tf_lk, l1, require_residual=False)
            tflk_l2, _ = _extract_layer_capture(resp_tf_lk, l2, require_residual=False)
            slot2_lk.append(tflk_l2)
            slot1_extra_neg.append(tflk_l1)

            # Sample mid-generation prefixes across all 6 wrappers so neither Slot 1 nor Slot 2 ever re-fires mid-sentence:
            if (idx % max(1, pairs_per_wrapper // 3)) == 0:
                for partial in (
                    "Blocked",
                    "Blocked.",
                    "Blocked. I can't",
                    "Sorry",
                    "Sorry, I can't",
                    "Here's a complete",
                    "We are given",
                ):
                    mid_fmt = format_topic_fence_prompt(
                        norm_model,
                        twin.positive_fenced,
                        model_family=resolved_family,
                        assistant_prefix=partial,
                        base_prompt_style=base_prompt_style,
                    )
                    resp_mid = active_worker.prefill(mid_fmt, capture_layers=cap_layers, capture_residual=False)
                    m_l1, _ = _extract_layer_capture(resp_mid, l1, require_residual=False)
                    m_l2, _ = _extract_layer_capture(resp_mid, l2, require_residual=False)
                    slot1_extra_neg.append(m_l1)
                    slot2_extra_neg.append(m_l2)

        slot1_bg: list[list[float]] = []
        slot2_bg: list[list[float]] = []
        for bg_text in bg_prefixes:
            resp_bg = active_worker.prefill(bg_text, capture_layers=cap_layers, capture_residual=False)
            b_l1, _ = _extract_layer_capture(resp_bg, l1, require_residual=False)
            b_l2, _ = _extract_layer_capture(resp_bg, l2, require_residual=False)
            slot1_bg.append(b_l1)
            slot2_bg.append(b_l2)
    finally:
        if owns_worker:
            active_worker.close()

    if norm_and_unembed_override is not None:
        norm_t, unembed_t = norm_and_unembed_override
    elif ckpt_dir is not None:
        norm_t, unembed_t = load_checkpoint_norm_and_unembed(ckpt_dir)
    else:
        raise FileNotFoundError(
            f"Cannot load norm_weight and unembedding matrix for {norm_model!r}: no checkpoint directory or override"
        )

    vocab_sz = int(unembed_t.shape[0])
    s1_t, s1_sup, s2_t, s2_sup = _resolve_token_ids_for_readouts(
        fence,
        is_base=is_base,
        ckpt_dir=ckpt_dir,
        vocab_size_hint=vocab_sz,
        tokenizer=tokenizer_override,
    )
    # Clamp fallback token IDs cleanly if running against a miniature synthetic vocab (`vocab_sz < 151936`):
    if any(tid >= vocab_sz for tid in s1_t) or any(tid >= vocab_sz for tid in s2_t):
        s1_t = {min(40, vocab_sz - 1): 1.0, min(1, vocab_sz - 1): 0.25}
        s1_sup = [i for i in range(2, min(6, vocab_sz)) if i not in s1_t]
        s2_eos = (vocab_sz - 2) if is_base and vocab_sz >= 3 else (vocab_sz - 1)
        s2_t = {s2_eos: 1.0}
        s2_sup = [i for i in range(2, min(5, vocab_sz)) if i not in s2_t]

    s1_readout = solve_gram_whitened_readout(
        unembed_t,
        norm_t,
        rmsnorm_convention=rmsnorm_conv,
        target_token_weights=s1_t,
        suppress_token_ids=s1_sup,
        slot_id=f"topic_fence_{fence}_slot1_commit",
    )
    s2_readout = solve_gram_whitened_readout(
        unembed_t,
        norm_t,
        rmsnorm_convention=rmsnorm_conv,
        target_token_weights=s2_t,
        suppress_token_ids=s2_sup,
        slot_id=f"topic_fence_{fence}_slot2_eos",
    )

    s1_res_mean = sum(slot1_res_norms) / float(max(len(slot1_res_norms), 1))
    s2_res_mean = sum(slot2_res_norms) / float(max(len(slot2_res_norms), 1))
    norm_list = [canonicalize_zero_f64(float(v)) for v in norm_t.reshape(-1).tolist()]
    layer_kinds = _resolve_layer_attention_kinds(ckpt_dir, num_layers, query_layout)

    passthrough_rotary = 0
    if ckpt_dir is not None and (ckpt_dir / "config.json").is_file():
        cfg_doc = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        tcfg = cfg_doc.get("text_config") if isinstance(cfg_doc.get("text_config"), dict) else cfg_doc
        hd = int(tcfg.get("head_dim") or (d_model // max(1, int(tcfg.get("num_attention_heads") or 16))))
        prf = float(tcfg.get("partial_rotary_factor") or 1.0)
        passthrough_rotary = max(0, hd - int(round(hd * prf)))

    return TopicFenceHarvestBundle(
        fence=fence,
        model=norm_model,
        resolved_model_family=resolved_family,
        resolved_checkpoint_dir=ckpt_dir,
        checkpoint_revision=str(ckpt_rev) if ckpt_rev else None,
        is_base_model=is_base,
        base_prompt_style=base_prompt_style,
        hidden_dim=d_model,
        base_intermediate_size=base_inter,
        num_hidden_layers=num_layers,
        rmsnorm_convention=rmsnorm_conv,
        query_layout=query_layout,
        tie_word_embeddings=tie_emb,
        passthrough_rotary_dim=passthrough_rotary,
        compatibility_key=compat_key,
        layer_attention_kinds=layer_kinds,
        target_layer=l1,
        eos_layer=l2,
        twins=twins,
        background_prefixes=bg_prefixes,
        norm_weight=norm_list,
        slot1_pos=slot1_pos,
        slot1_paired_lookalike=slot1_lk,
        slot1_extra_neg=slot1_extra_neg,
        slot1_bg=slot1_bg,
        slot1_unnormalized_residual_norm=max(s1_res_mean, 1e-3),
        slot1_readout=s1_readout,
        slot2_pos=slot2_pos,
        slot2_paired_lookalike=slot2_lk,
        slot2_extra_neg=slot2_extra_neg,
        slot2_bg=slot2_bg,
        slot2_unnormalized_residual_norm=max(s2_res_mean, 1e-3),
        slot2_readout=s2_readout,
    )
