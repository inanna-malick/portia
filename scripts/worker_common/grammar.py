"""LRU `llguidance` `LLMatcher.deep_copy` cache, `PlainVocabCodec` (`< 199_998`), and pinned H2D logit bitmask buffer (`ADR-06`, `ADR-12`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from qwen_worker.grammar import _grammar_to_lark, _is_unconstrained_grammar_spec, llguidance

INKLING_NATURAL_VOCAB_LIMIT: int = 199_998
TOK_ENDOFTEXT_DEFAULT: int = 199_999
TOK_END_MESSAGE_DEFAULT: int = 200_010


def _strip_reserved_special_tokens_json(
    raw_json_str: str,
    *,
    natural_vocab_limit: int = INKLING_NATURAL_VOCAB_LIMIT,
    keep_eos_token_id: int = TOK_ENDOFTEXT_DEFAULT,
) -> str:
    """Strip reserved tokens with `id >= natural_vocab_limit` (retaining `<|endoftext|>` as EOS)
    from both `added_tokens` and `model.vocab`."""
    if not isinstance(raw_json_str, str) or not raw_json_str.lstrip().startswith("{"):
        return raw_json_str
    try:
        payload = json.loads(raw_json_str)
    except Exception:
        return raw_json_str
    if not isinstance(payload, dict):
        return raw_json_str

    limit = int(natural_vocab_limit)
    keep_eos = int(keep_eos_token_id)
    changed = False

    added = payload.get("added_tokens")
    if isinstance(added, list):
        filtered_added = [
            entry
            for entry in added
            if not (
                isinstance(entry, dict)
                and int(entry.get("id", -1)) >= limit
                and int(entry.get("id", -1)) != keep_eos
                and entry.get("content") != "<|endoftext|>"
            )
        ]
        if len(filtered_added) != len(added):
            payload["added_tokens"] = filtered_added
            changed = True

    model_obj = payload.get("model")
    if isinstance(model_obj, dict):
        model_vocab = model_obj.get("vocab")
        if isinstance(model_vocab, dict):
            filtered_vocab = {
                tok_str: tid
                for tok_str, tid in model_vocab.items()
                if not (
                    isinstance(tid, int)
                    and not isinstance(tid, bool)
                    and tid >= limit
                    and tid != keep_eos
                    and tok_str != "<|endoftext|>"
                )
            }
            if len(filtered_vocab) != len(model_vocab):
                model_obj["vocab"] = filtered_vocab
                changed = True

    return json.dumps(payload) if changed else raw_json_str


class _NaturalVocabTokenizerProxy:
    """Fallback `llguidance.TokenizerWrapper` adapter stripping reserved special tokens `>= 199_998`."""

    def __init__(
        self,
        inner: Any,
        *,
        natural_vocab_limit: int = INKLING_NATURAL_VOCAB_LIMIT,
        keep_eos_token_id: int = TOK_ENDOFTEXT_DEFAULT,
    ) -> None:
        self._inner = inner
        self._limit = int(natural_vocab_limit)
        self._keep_eos = int(keep_eos_token_id)

        raw_tokens = getattr(inner, "tokens", None)
        if isinstance(raw_tokens, (list, tuple)):
            raw_v = len(raw_tokens)
        elif hasattr(inner, "get_vocab"):
            vocab_map = inner.get_vocab()
            raw_v = (max(int(v) for v in vocab_map.values()) + 1) if vocab_map else 0
        else:
            raw_v = int(getattr(inner, "vocab_size", len(inner) if hasattr(inner, "__len__") else self._limit))

        eff_v = min(raw_v, self._limit)
        raw_eos = getattr(inner, "eos_token_id", None)
        if isinstance(raw_eos, int) and 0 <= raw_eos < eff_v:
            self.eos_token_id = int(raw_eos)
        elif raw_v > self._keep_eos:
            # Retain `<|endoftext|>` as EOS while marking any gap slots `[limit..keep_eos]` special so
            # natural BPE grammars never match `>= 199_998`.
            eff_v = self._keep_eos + 1
            self.eos_token_id = self._keep_eos
        else:
            eff_v = max(1, eff_v)
            self.eos_token_id = eff_v - 1

        raw_bos = getattr(inner, "bos_token_id", None)
        self.bos_token_id: int | None = (
            int(raw_bos) if isinstance(raw_bos, int) and 0 <= raw_bos < self._limit else None
        )

        tokens_out: list[bytes] = []
        special_ids: set[int] = {
            int(s)
            for s in (getattr(inner, "special_token_ids", None) or getattr(inner, "all_special_ids", None) or ())
            if 0 <= int(s) < eff_v
        }
        for tid in range(eff_v):
            if tid >= self._limit:
                special_ids.add(tid)
                if tid == self.eos_token_id:
                    tokens_out.append(b"<|endoftext|>")
                else:
                    tokens_out.append(f"\xff<|reserved_{tid}|>".encode("latin1", errors="ignore"))
                continue
            if isinstance(raw_tokens, (list, tuple)) and tid < len(raw_tokens):
                item = raw_tokens[tid]
                tokens_out.append(item if isinstance(item, bytes) else str(item).encode("utf-8"))
            else:
                try:
                    piece = inner.decode([tid], skip_special_tokens=False)
                except TypeError:
                    piece = inner.decode([tid])
                tokens_out.append(str(piece).encode("utf-8"))
        special_ids.add(self.eos_token_id)
        self.tokens = tokens_out
        self.special_token_ids = sorted(special_ids)

    def __call__(self, text_or_bytes: str | bytes) -> list[int]:
        text = text_or_bytes.decode("utf-8", errors="replace") if isinstance(text_or_bytes, bytes) else str(text_or_bytes)
        if hasattr(self._inner, "encode"):
            try:
                raw_ids = self._inner.encode(text, add_special_tokens=False)
            except TypeError:
                raw_ids = self._inner.encode(text)
            if hasattr(raw_ids, "ids"):
                raw_ids = raw_ids.ids
            return [int(t) for t in raw_ids if 0 <= int(t) < self._limit]
        res = self._inner(text)
        if isinstance(res, dict) and "input_ids" in res:
            res = res["input_ids"]
        return [int(t) for t in res if 0 <= int(t) < self._limit]


def build_ll_tokenizer(
    tokenizer: Any,
    *,
    natural_vocab_limit: int = INKLING_NATURAL_VOCAB_LIMIT,
    keep_eos_token_id: int = TOK_ENDOFTEXT_DEFAULT,
) -> Any:
    """Construct an `llguidance.LLTokenizer` with reserved special tokens `>= 199_998` stripped (`ADR-06`, `ADR-12`)."""
    if llguidance is None:
        raise RuntimeError("llguidance is required to build LLTokenizer")
    if isinstance(tokenizer, llguidance.LLTokenizer):
        return tokenizer

    def _strip(raw: str) -> str:
        return _strip_reserved_special_tokens_json(
            raw,
            natural_vocab_limit=natural_vocab_limit,
            keep_eos_token_id=keep_eos_token_id,
        )

    if isinstance(tokenizer, Path):
        tok_file = tokenizer / "tokenizer.json" if tokenizer.is_dir() else tokenizer
        if tok_file.is_file():
            return llguidance.LLTokenizer(_strip(tok_file.read_text(encoding="utf-8")))
        tokenizer = str(tokenizer)
    if isinstance(tokenizer, str):
        if tokenizer.lstrip().startswith("{"):
            return llguidance.LLTokenizer(_strip(tokenizer))
        cand_path = Path(tokenizer)
        cand_file = cand_path / "tokenizer.json" if cand_path.is_dir() else cand_path
        if cand_file.is_file():
            return llguidance.LLTokenizer(_strip(cand_file.read_text(encoding="utf-8")))
        try:
            from transformers.utils.hub import cached_file

            cf = cached_file(tokenizer, "tokenizer.json", local_files_only=True)
            if cf is not None and Path(cf).is_file():
                return llguidance.LLTokenizer(_strip(Path(cf).read_text(encoding="utf-8")))
        except Exception:
            pass
        return llguidance.LLTokenizer(_strip(tokenizer))
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        return llguidance.LLTokenizer(_strip(backend.to_str()))
    if hasattr(tokenizer, "to_str"):
        return llguidance.LLTokenizer(_strip(tokenizer.to_str()))
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str) and name_or_path.strip():
        tok_json_path = Path(name_or_path) / "tokenizer.json"
        if tok_json_path.is_file():
            return llguidance.LLTokenizer(_strip(tok_json_path.read_text(encoding="utf-8")))
    if hasattr(tokenizer, "save_pretrained"):
        import tempfile

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tokenizer.save_pretrained(tmp_dir)
                saved_json = Path(tmp_dir) / "tokenizer.json"
                if saved_json.is_file():
                    return llguidance.LLTokenizer(_strip(saved_json.read_text(encoding="utf-8")))
        except Exception:
            pass
    return llguidance.LLTokenizer(
        llguidance.TokenizerWrapper(
            _NaturalVocabTokenizerProxy(
                tokenizer,
                natural_vocab_limit=natural_vocab_limit,
                keep_eos_token_id=keep_eos_token_id,
            )
        )
    )


@dataclass(slots=True)
class PlainVocabCodec:
    """Natural-vocabulary BPE codec enforcing `< INKLING_NATURAL_VOCAB_LIMIT` (`199_998`, `ADR-12`)."""

    tokenizer: Any
    natural_vocab_limit: int = INKLING_NATURAL_VOCAB_LIMIT

    def validate_plain_ids(self, token_ids: Iterable[int]) -> list[int]:
        out: list[int] = []
        limit = int(self.natural_vocab_limit)
        for idx, raw_tid in enumerate(token_ids):
            if isinstance(raw_tid, bool) or not isinstance(raw_tid, int):
                raise TypeError(f"Token at index {idx} must be int, got {raw_tid!r}")
            if raw_tid < 0 or raw_tid >= limit:
                raise ValueError(
                    f"Plain BPE token at index {idx} carries reserved/control ID {raw_tid} >= {limit}"
                )
            out.append(raw_tid)
        return out

    def encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        tok = self.tokenizer
        raw_ids: Any
        try:
            raw_ids = tok.encode(text, add_special_tokens=False, split_special_tokens=True)
        except TypeError:
            raw_ids = tok.encode(text, add_special_tokens=False)
        if hasattr(raw_ids, "ids"):
            raw_ids = raw_ids.ids
        ids = [int(t) for t in raw_ids]
        return self.validate_plain_ids(ids)

    def decode_plain(self, token_ids: Iterable[int]) -> str:
        ids = self.validate_plain_ids(token_ids)
        if not ids:
            return ""
        try:
            return str(self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        except TypeError:
            return str(self.tokenizer.decode(ids, skip_special_tokens=False))


@dataclass(slots=True)
class GrammarCache:
    """Bounded LRU cache of compiled `llguidance` matchers cloned via `deep_copy()`."""

    max_entries: int = 64
    ll_tokenizer: Any = None
    tokenizer: Any = None
    _cache: OrderedDict[str, Any] = field(default_factory=OrderedDict)

    def bind_tokenizer(self, tokenizer: Any, ll_tokenizer: Any = None) -> None:
        self.tokenizer = tokenizer
        self.ll_tokenizer = ll_tokenizer if ll_tokenizer is not None else build_ll_tokenizer(tokenizer)
        self._cache.clear()

    def _resolve_ll_tokenizer(self, ll_tokenizer: Any = None, tokenizer: Any = None) -> Any:
        if ll_tokenizer is not None:
            return ll_tokenizer
        if self.ll_tokenizer is not None:
            return self.ll_tokenizer
        tok = tokenizer if tokenizer is not None else self.tokenizer
        if tok is None:
            raise RuntimeError("GrammarCache requires an initialized ll_tokenizer or tokenizer")
        self.ll_tokenizer = build_ll_tokenizer(tok)
        return self.ll_tokenizer

    def acquire_matcher(
        self,
        grammar_spec: dict[str, Any] | str | None,
        *,
        ll_tokenizer: Any = None,
        tokenizer: Any = None,
    ) -> Any:
        if _is_unconstrained_grammar_spec(grammar_spec):
            return None
        if llguidance is None:
            raise RuntimeError("llguidance is required to compile grammar_spec")
        tok_obj = tokenizer if tokenizer is not None else self.tokenizer
        lark = _grammar_to_lark(grammar_spec, tok_obj)
        if lark is None:
            return None
        ll_tok = self._resolve_ll_tokenizer(ll_tokenizer=ll_tokenizer, tokenizer=tok_obj)
        cache_key = f"{id(ll_tok)}:{lark}"
        proto = self._cache.get(cache_key)
        if proto is not None:
            self._cache.move_to_end(cache_key)
            return proto.deep_copy()
        proto = llguidance.LLMatcher(ll_tok, lark, log_level=0)
        if proto.is_error():
            raise ValueError(f"Invalid llguidance grammar: {proto.get_error()}")
        if self.max_entries > 0:
            self._cache[cache_key] = proto
            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)
        return proto.deep_copy()

    def fast_forward_prefix(
        self,
        matcher: Any,
        *,
        header_prefix_text: str = "",
        header_token_ids: Iterable[int] = (),
        ll_tokenizer: Any = None,
    ) -> Any:
        """Advance `matcher` across `header_prefix_text` / `header_token_ids` (`ADR-06`)."""
        if matcher is None:
            return None
        tids = [int(t) for t in header_token_ids]
        if not tids and not header_prefix_text:
            return matcher
        last_err = ""
        if tids:
            trial = matcher.deep_copy()
            if trial.consume_tokens(tids) and not trial.is_error():
                return trial
            last_err = str(trial.get_error() or last_err)
        if header_prefix_text:
            if not tids and self.tokenizer is not None:
                try:
                    plain_tids = PlainVocabCodec(self.tokenizer).encode_plain(header_prefix_text)
                except Exception:
                    plain_tids = []
                if plain_tids:
                    trial = matcher.deep_copy()
                    if trial.consume_tokens(plain_tids) and not trial.is_error():
                        return trial
                    last_err = str(trial.get_error() or last_err)
            ll_tok = self._resolve_ll_tokenizer(ll_tokenizer=ll_tokenizer)
            if hasattr(ll_tok, "tokenize_str"):
                str_tids = [int(t) for t in ll_tok.tokenize_str(header_prefix_text)]
                if str_tids:
                    trial = matcher.deep_copy()
                    if trial.consume_tokens(str_tids) and not trial.is_error():
                        return trial
                    last_err = str(trial.get_error() or last_err)
            byte_tids: list[int] = []
            if hasattr(ll_tok, "tokenize_bytes"):
                byte_tids = [int(t) for t in ll_tok.tokenize_bytes(header_prefix_text.encode("utf-8"))]
            if byte_tids:
                trial = matcher.deep_copy()
                if trial.consume_tokens(byte_tids) and not trial.is_error():
                    return trial
                last_err = str(trial.get_error() or last_err)
        err = last_err or str(matcher.get_error() or "")
        raise ValueError(
            f"LLMatcher rejected fast-forward prefix {header_prefix_text!r} (tokens={tids}): {err}"
        )


class PinnedGpuBitmaskBuffer:
    """Reusable pinned CPU -> GPU int32 bitmask buffer (`0` `[V]` logits D2H sync)."""

    def __init__(
        self,
        vocab_size: int,
        device: str | Any = "cuda",
        *,
        natural_vocab_limit: int = INKLING_NATURAL_VOCAB_LIMIT,
        ll_tokenizer: Any = None,
    ) -> None:
        import torch

        self._torch = torch
        resolved_v = int(getattr(ll_tokenizer, "vocab_size", vocab_size))
        self.vocab_size = resolved_v
        self.device = str(device)
        self.natural_vocab_limit = int(natural_vocab_limit)
        self._cpu_mask: Any = None
        self._gpu_mask: Any = None
        self._gpu_device_str: str | None = None

    def _ensure_buffers(self, target_vocab: int, logits_device: Any) -> tuple[Any, Any | None]:
        if llguidance is None:
            raise RuntimeError("llguidance is required for PinnedGpuBitmaskBuffer")
        dev_type = getattr(logits_device, "type", "cpu")
        use_cuda = dev_type == "cuda" and bool(
            getattr(self._torch, "cuda", None) and self._torch.cuda.is_available()
        )
        if self._cpu_mask is None or int(self._cpu_mask.shape[-1]) != ((target_vocab + 31) // 32):
            cpu_mask = llguidance.torch.allocate_token_bitmask(1, target_vocab)
            if use_cuda and hasattr(cpu_mask, "is_pinned") and not cpu_mask.is_pinned():
                try:
                    cpu_mask = cpu_mask.pin_memory()
                except RuntimeError:
                    pass
            self._cpu_mask = cpu_mask
            self._gpu_mask = None
            self._gpu_device_str = None
        if use_cuda:
            dev_str = str(logits_device)
            if self._gpu_mask is None or self._gpu_device_str != dev_str:
                self._gpu_mask = self._torch.empty_like(self._cpu_mask, device=logits_device)
                self._gpu_device_str = dev_str
        return self._cpu_mask, self._gpu_mask if use_cuda else None

    def apply_plain_and_stop_seal_inplace(
        self,
        logits_1d: Any,
        *,
        allow_stop: bool,
        legal_stop_token_ids: Iterable[int] = (TOK_END_MESSAGE_DEFAULT,),
    ) -> Any:
        """Mask `>= natural_vocab_limit` (`199_998`) to `-inf`, preserving `legal_stop_token_ids` iff `allow_stop`."""
        v_len = int(logits_1d.shape[-1])
        limit = min(self.natural_vocab_limit, v_len)
        saved_stops: list[tuple[int, Any]] = []
        if allow_stop:
            for raw_tid in legal_stop_token_ids:
                tid = int(raw_tid)
                if 0 <= tid < v_len:
                    saved_stops.append((tid, logits_1d[tid].clone()))
        if limit < v_len:
            logits_1d[limit:] = float("-inf")
        for tid, val in saved_stops:
            logits_1d[tid] = val
        return logits_1d

    def apply_matcher_mask_inplace(
        self,
        matcher: Any,
        logits_1d: Any,
        *,
        legal_stop_token_ids: Iterable[int] = (TOK_END_MESSAGE_DEFAULT,),
    ) -> Any:
        """Apply `llguidance` token bitmask in-place, sealing `>= 199_998` except legal stop tokens when `matcher.is_accepting()`."""
        v_len = int(logits_1d.shape[-1])
        if matcher is None:
            return self.apply_plain_and_stop_seal_inplace(
                logits_1d,
                allow_stop=True,
                legal_stop_token_ids=legal_stop_token_ids,
            )
        accepting = bool(matcher.is_accepting())
        saved_stops: list[tuple[int, Any]] = []
        if accepting:
            for raw_tid in legal_stop_token_ids:
                tid = int(raw_tid)
                if 0 <= tid < v_len:
                    saved_stops.append((tid, logits_1d[tid].clone()))

        cpu_mask, gpu_mask = self._ensure_buffers(self.vocab_size, logits_1d.device)
        llguidance.torch.fill_next_token_bitmask(matcher, cpu_mask, 0)
        if gpu_mask is not None and getattr(logits_1d.device, "type", "cpu") == "cuda":
            gpu_mask.copy_(cpu_mask, non_blocking=True)
            llguidance.torch.apply_token_bitmask_inplace(logits_1d, gpu_mask)
        elif getattr(logits_1d.device, "type", "cpu") == "cpu" and logits_1d.dtype == self._torch.float32:
            llguidance.torch.apply_token_bitmask_inplace(logits_1d, cpu_mask)
        else:
            tmp_cpu = logits_1d.detach().to("cpu", dtype=self._torch.float32).clone()
            llguidance.torch.apply_token_bitmask_inplace(tmp_cpu, cpu_mask)
            logits_1d.copy_(tmp_cpu.to(device=logits_1d.device, dtype=logits_1d.dtype))

        limit = min(self.natural_vocab_limit, v_len)
        if limit < v_len:
            logits_1d[limit:] = float("-inf")
        for tid, val in saved_stops:
            logits_1d[tid] = val
        return logits_1d
