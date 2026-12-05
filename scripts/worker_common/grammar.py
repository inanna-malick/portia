"""Thread-safe LRU `llguidance` `LLMatcher.deep_copy` cache, NUL-guarded synthetic EOS + hole-free `LLTokenizer`,
checkpoint-bound `PlainVocabCodec`, and batch-indexed `[B_max, ceil(V/32)]` pinned PCIe H2D bitmask ring (`ADR-06`, `ADR-12`, `S2-2B`, `D-10`, `A2 P1-6`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
import ctypes
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import sys
import threading
from typing import Any

try:
    import llguidance
    import llguidance.hf
    import llguidance.torch

    if hasattr(llguidance.torch.apply_token_bitmask_inplace_kernel, "_torchdynamo_orig_callable"):
        llguidance.torch.apply_token_bitmask_inplace_kernel = (
            llguidance.torch.apply_token_bitmask_inplace_kernel._torchdynamo_orig_callable
        )
except ImportError:
    llguidance = None  # type: ignore[assignment]

INKLING_NATURAL_VOCAB_LIMIT: int = 199_998
INKLING_ENDOFTEXT_ID: int = 199_999
SYNTHETIC_LLG_EOS_TOKEN: str = "\x00__llg_eos__\x00"
DEFAULT_GRAMMAR_CACHE_ENTRIES: int = 12
MAX_SLICED_TOKENIZER_ENTRIES: int = 4
DEFAULT_PINNED_BITMASK_RING_SLOTS: int = 32
MATCHER_PARSER_LIMITS = {"step_max_items": 250_000, "max_items_in_row": 6_000, "step_lexer_fuel": 500_000}


def _trim_libc_heap() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _is_unconstrained_grammar_spec(gspec: Any) -> bool:
    if gspec is None or (isinstance(gspec, str) and gspec.strip().lower() in ("", "unconstrained", "none")):
        return True
    return isinstance(gspec, dict) and (
        ("Unconstrained" in gspec and len(gspec) == 1)
        or ("kind" in gspec and str(gspec.get("kind", "")).strip().lower() in ("", "unconstrained", "none"))
    )


def _grammar_to_lark(grammar_spec: Any, tok_obj: Any) -> str | None:
    if _is_unconstrained_grammar_spec(grammar_spec):
        return None
    if isinstance(grammar_spec, str):
        return grammar_spec
    if not isinstance(grammar_spec, dict):
        raise TypeError(f"Invalid grammar_spec type: {type(grammar_spec)!r}")
    for tag, mapped in (("LarkGrammar", "lark_grammar"), ("JsonSchema", "json_schema"), ("LiteralSet", "literal_set")):
        if tag in grammar_spec:
            kind, spec = mapped, grammar_spec[tag]
            break
    else:
        kind, spec = str(grammar_spec.get("kind", "")).strip().lower(), grammar_spec.get("spec")
    if kind == "lark_grammar":
        return str(spec)
    if kind == "json_schema":
        if llguidance is None:
            raise RuntimeError("llguidance is required to mount json_schema")
        return str(llguidance.LLMatcher.grammar_from_json_schema(spec if isinstance(spec, str) else json.dumps(spec)))
    if kind == "literal_set":
        literals = [str(s) for s in (spec or []) if str(s)]
        if not literals:
            return None
        branches = []
        for lit in literals:
            tids: list[int] = []
            if hasattr(tok_obj, "encode"):
                try:
                    raw_ids = tok_obj.encode(lit, add_special_tokens=False, split_special_tokens=True)
                except TypeError:
                    raw_ids = tok_obj.encode(lit, add_special_tokens=False)
                if hasattr(raw_ids, "ids"):
                    raw_ids = raw_ids.ids
                tids = [int(t) for t in raw_ids]
            esc = lit.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
            branches.append(" ".join(f"<[{t}]>" for t in tids) if tids else f'"{esc}"')
        return "start: " + " | ".join(branches)
    raise ValueError(f"Unsupported grammar_spec kind: {kind!r}")


def _make_special_added_token_entry(tid: int, content: str) -> dict[str, Any]:
    return {
        "id": int(tid),
        "content": content,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    }


def _sanitize_tokenizer_json_with_eos(
    raw_json_str: str,
    *,
    natural_vocab_limit: int,
    keep_eos_token_id: int | None = None,
    synthetic_eos_token: str = SYNTHETIC_LLG_EOS_TOKEN,
) -> tuple[str, int | None]:
    """Keep checkpoint-native tokens below the ceiling and the requested EOS.

    Replace the EOS surface with a NUL-guarded token, fill vocabulary holes, and
    prune merges that refer to removed tokens.
    """
    if not isinstance(raw_json_str, str) or not raw_json_str.lstrip().startswith("{"):
        return raw_json_str, None
    try:
        payload = json.loads(raw_json_str)
    except Exception:
        return raw_json_str, None
    if not isinstance(payload, dict):
        return raw_json_str, None

    limit = int(natural_vocab_limit)
    changed = False
    resolved_eos_id: int | None = None

    model_obj = payload.get("model")
    model_vocab: dict[str, int] | None = (
        model_obj.get("vocab") if isinstance(model_obj, dict) and isinstance(model_obj.get("vocab"), dict) else None
    )
    added_raw = payload.get("added_tokens")
    added_list: list[dict[str, Any]] = (
        [dict(e) for e in added_raw if isinstance(e, dict)] if isinstance(added_raw, list) else []
    )

    # Filter `added_tokens` to `< limit` (plus synthetic NUL EOS at `keep_eos` when present):
    filtered_added: list[dict[str, Any]] = []
    added_by_id: dict[int, dict[str, Any]] = {}
    for entry in added_list:
        tid_raw = entry.get("id", -1)
        if isinstance(tid_raw, bool) or not isinstance(tid_raw, int) or tid_raw < 0:
            continue
        tid = int(tid_raw)
        if tid == keep_eos_token_id:
            added_by_id[tid] = _make_special_added_token_entry(tid, synthetic_eos_token)
            resolved_eos_id = tid
            changed = True
            continue
        if tid >= limit:
            changed = True
            continue
        added_by_id[tid] = entry

    if model_vocab is not None:
        new_vocab: dict[str, int] = {}
        occupied_ids: set[int] = set()
        for tok_str, tid_raw in model_vocab.items():
            if isinstance(tid_raw, bool) or not isinstance(tid_raw, int) or tid_raw < 0:
                continue
            tid = int(tid_raw)
            if tid == keep_eos_token_id:
                new_vocab[synthetic_eos_token] = tid
                occupied_ids.add(tid)
                added_by_id[tid] = _make_special_added_token_entry(tid, synthetic_eos_token)
                resolved_eos_id = tid
                changed = True
                continue
            if tid >= limit:
                changed = True
                continue
            new_vocab[tok_str] = tid
            occupied_ids.add(tid)

        for tid, a_entry in list(added_by_id.items()):
            occupied_ids.add(tid)
            c_str = str(a_entry.get("content", ""))
            if c_str and c_str not in new_vocab:
                new_vocab[c_str] = tid
                changed = True

        if occupied_ids:
            natural_cap = min(limit, max(occupied_ids) + 1)
            upper_bound = (resolved_eos_id + 1) if (resolved_eos_id is not None and resolved_eos_id >= natural_cap) else natural_cap
            for hole_tid in range(upper_bound):
                if hole_tid in occupied_ids:
                    continue
                hole_tok = f"\x00__llg_hole_{hole_tid}__\x00"
                new_vocab[hole_tok] = hole_tid
                occupied_ids.add(hole_tid)
                changed = True

        if new_vocab != model_vocab:
            model_obj["vocab"] = new_vocab  # type: ignore[index]
            changed = True

        # Prune dangling BPE merges referencing stripped/renamed tokens:
        merges = model_obj.get("merges") if isinstance(model_obj, dict) else None
        if isinstance(merges, list) and merges:
            pruned_merges: list[Any] = []
            for m_entry in merges:
                parts: list[str] | None = None
                if isinstance(m_entry, str):
                    sp = m_entry.split(" ", 1)
                    if len(sp) == 2:
                        parts = sp
                elif isinstance(m_entry, (list, tuple)) and len(m_entry) == 2:
                    parts = [str(m_entry[0]), str(m_entry[1])]
                if (
                    parts is not None
                    and parts[0] in new_vocab
                    and parts[1] in new_vocab
                    and (parts[0] + parts[1]) in new_vocab
                ):
                    pruned_merges.append(m_entry)
                else:
                    changed = True
            if len(pruned_merges) != len(merges):
                model_obj["merges"] = pruned_merges  # type: ignore[index]
                changed = True

    filtered_added = [added_by_id[k] for k in sorted(added_by_id)]
    if isinstance(added_raw, list) or filtered_added:
        if filtered_added != added_raw:
            payload["added_tokens"] = filtered_added
            changed = True

    out_str = json.dumps(payload) if changed else raw_json_str
    return out_str, resolved_eos_id


def _strip_reserved_special_tokens_json(
    raw_json_str: str,
    *,
    natural_vocab_limit: int,
    keep_eos_token_id: int | None = None,
) -> str:
    """Build the bounded grammar vocabulary, preserving an explicitly requested EOS."""
    out_str, _ = _sanitize_tokenizer_json_with_eos(
        raw_json_str,
        natural_vocab_limit=natural_vocab_limit,
        keep_eos_token_id=keep_eos_token_id,
    )
    return out_str


class _NaturalVocabTokenizerProxy:
    """Fallback `llguidance.TokenizerWrapper` adapter stripping reserved special tokens `>= natural_vocab_limit`."""

    def __init__(
        self,
        inner: Any,
        *,
        natural_vocab_limit: int,
        keep_eos_token_id: int | None = None,
    ) -> None:
        self._inner = inner
        self._limit = int(natural_vocab_limit)
        self._keep_eos = keep_eos_token_id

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
        if self._keep_eos is not None and 0 <= self._keep_eos < raw_v:
            self.eos_token_id = self._keep_eos
            eff_v = max(eff_v, self._keep_eos + 1)
        elif isinstance(raw_eos, int) and 0 <= raw_eos < eff_v:
            self.eos_token_id = int(raw_eos)
        else:
            self.eos_token_id = eff_v
            eff_v += 1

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
        eos_bytes = SYNTHETIC_LLG_EOS_TOKEN.encode("utf-8")
        for tid in range(eff_v):
            if tid >= self._limit or tid >= raw_v:
                special_ids.add(tid)
                if tid == self.eos_token_id:
                    tokens_out.append(eos_bytes)
                else:
                    tokens_out.append(f"\x00__llg_hole_{tid}__\x00".encode("utf-8"))
                continue
            if isinstance(raw_tokens, (list, tuple)) and tid < len(raw_tokens):
                item = raw_tokens[tid]
                b_piece = item if isinstance(item, bytes) else str(item).encode("utf-8")
            else:
                try:
                    piece = inner.decode([tid], skip_special_tokens=False)
                except TypeError:
                    piece = inner.decode([tid])
                b_piece = str(piece).encode("utf-8")
            if tid == self.eos_token_id:
                b_piece = eos_bytes
            tokens_out.append(b_piece)
        special_ids.add(self.eos_token_id)
        self.tokens = tokens_out
        self.special_token_ids = sorted(special_ids)

    def __call__(self, text_or_bytes: str | bytes) -> list[int]:
        text = text_or_bytes.decode("utf-8", errors="replace") if isinstance(text_or_bytes, bytes) else str(text_or_bytes)
        if hasattr(self._inner, "encode"):
            try:
                raw_ids = self._inner.encode(text, add_special_tokens=False, split_special_tokens=True)
            except TypeError:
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
    natural_vocab_limit: int,
    keep_eos_token_id: int | None = None,
) -> Any:
    """Construct an `llguidance.LLTokenizer` with reserved special tokens `>= natural_vocab_limit` stripped and NUL-guarded EOS (`ADR-06`, `ADR-12`, `D-10`)."""
    if llguidance is None:
        raise RuntimeError("llguidance is required to build LLTokenizer")
    if isinstance(tokenizer, llguidance.LLTokenizer):
        return tokenizer

    if keep_eos_token_id is None:
        keep_eos_token_id = getattr(tokenizer, "eos_token_id", None)

    def _from_json_str(raw: str) -> Any:
        sanitized, eos_id = _sanitize_tokenizer_json_with_eos(
            raw,
            natural_vocab_limit=natural_vocab_limit,
            keep_eos_token_id=keep_eos_token_id,
        )
        if eos_id is not None:
            return llguidance.LLTokenizer(sanitized, eos_token=eos_id)
        return llguidance.LLTokenizer(sanitized)

    if isinstance(tokenizer, Path):
        tok_file = tokenizer / "tokenizer.json" if tokenizer.is_dir() else tokenizer
        if tok_file.is_file():
            return _from_json_str(tok_file.read_text(encoding="utf-8"))
        tokenizer = str(tokenizer)
    if isinstance(tokenizer, str):
        if tokenizer.lstrip().startswith("{"):
            return _from_json_str(tokenizer)
        cand_path = Path(tokenizer)
        cand_file = cand_path / "tokenizer.json" if cand_path.is_dir() else cand_path
        if cand_file.is_file():
            return _from_json_str(cand_file.read_text(encoding="utf-8"))
        try:
            from transformers.utils.hub import cached_file

            cf = cached_file(tokenizer, "tokenizer.json", local_files_only=True)
            if cf is not None and Path(cf).is_file():
                return _from_json_str(Path(cf).read_text(encoding="utf-8"))
        except Exception:
            pass
        return _from_json_str(tokenizer)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        return _from_json_str(backend.to_str())
    if hasattr(tokenizer, "to_str"):
        return _from_json_str(tokenizer.to_str())
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str) and name_or_path.strip():
        tok_json_path = Path(name_or_path) / "tokenizer.json"
        if tok_json_path.is_file():
            return _from_json_str(tok_json_path.read_text(encoding="utf-8"))
    if hasattr(tokenizer, "save_pretrained"):
        import tempfile

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tokenizer.save_pretrained(tmp_dir)
                saved_json = Path(tmp_dir) / "tokenizer.json"
                if saved_json.is_file():
                    return _from_json_str(saved_json.read_text(encoding="utf-8"))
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
    """Natural-vocabulary BPE codec bound to the loaded checkpoint."""

    tokenizer: Any
    natural_vocab_limit: int
    _special_ids: frozenset[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        declared = set(getattr(self.tokenizer, "all_special_ids", None) or ())
        backend = getattr(self.tokenizer, "backend_tokenizer", self.tokenizer)
        decoder = getattr(backend, "get_added_tokens_decoder", None)
        if decoder is not None:
            declared.update(tid for tid, token in decoder().items() if token.special)
        self._special_ids = frozenset(declared)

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
            if raw_tid in self._special_ids:
                raise ValueError(f"Plain BPE token at index {idx} carries special ID {raw_tid}")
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
    """Thread-safe bounded LRU cache of compiled `llguidance` matchers cloned via `deep_copy()`."""

    natural_vocab_limit: int
    max_entries: int = DEFAULT_GRAMMAR_CACHE_ENTRIES
    ll_tokenizer: Any = None
    tokenizer: Any = None
    _cache: OrderedDict[tuple[Any, str], Any] = field(default_factory=OrderedDict)
    _sliced_tokenizers: OrderedDict[tuple[int, tuple[str, ...]], tuple[Any, Any]] = field(default_factory=OrderedDict)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    def clear(self) -> None:
        with self._lock:
            had_entries = bool(self._cache or self._sliced_tokenizers)
            self._cache.clear()
            self._sliced_tokenizers.clear()
        if had_entries:
            _trim_libc_heap()

    def bind_tokenizer(
        self,
        tokenizer: Any,
        ll_tokenizer: Any = None,
        *,
        natural_vocab_limit: int,
    ) -> None:
        with self._lock:
            self.natural_vocab_limit = int(natural_vocab_limit)
            self.tokenizer = tokenizer
            self.ll_tokenizer = (
                ll_tokenizer
                if ll_tokenizer is not None
                else build_ll_tokenizer(tokenizer, natural_vocab_limit=self.natural_vocab_limit)
            )
            had_entries = bool(self._cache or self._sliced_tokenizers)
            self._cache.clear()
            self._sliced_tokenizers.clear()
        if had_entries:
            _trim_libc_heap()

    def _resolve_ll_tokenizer(self, ll_tokenizer: Any = None, tokenizer: Any = None) -> Any:
        with self._lock:
            if ll_tokenizer is not None:
                return ll_tokenizer
            if self.ll_tokenizer is not None:
                return self.ll_tokenizer
            tok = tokenizer if tokenizer is not None else self.tokenizer
            if tok is None:
                raise RuntimeError("GrammarCache requires an initialized ll_tokenizer or tokenizer")
            self.ll_tokenizer = build_ll_tokenizer(tok, natural_vocab_limit=self.natural_vocab_limit)
            return self.ll_tokenizer

    def _resolve_sliced_tokenizer(self, ll_tok: Any, lark: str) -> Any:
        prefix = "// llguidance-slice: "
        if prefix not in lark:
            return ll_tok
        slices = tuple(line[len(prefix):] for line in lark.splitlines() if line.startswith(prefix))
        if not slices:
            return ll_tok
        key = (id(ll_tok), slices)
        cached = self._sliced_tokenizers.get(key)
        if cached is not None and cached[0] is ll_tok:
            self._sliced_tokenizers.move_to_end(key)
            return cached[1]
        sliced = ll_tok.with_slices(ll_tok.general_slices() + list(slices))
        self._sliced_tokenizers[key] = (ll_tok, sliced)
        while len(self._sliced_tokenizers) > MAX_SLICED_TOKENIZER_ENTRIES:
            self._sliced_tokenizers.popitem(last=False)
        return sliced

    @staticmethod
    def _compile_matcher(ll_tok: Any, lark: str, *, pre_sliced: bool = False) -> Any:
        limits = (
            llguidance.LLParserLimits(**MATCHER_PARSER_LIMITS)
            if hasattr(llguidance, "LLParserLimits")
            else None
        )
        if not pre_sliced:
            prefix = "// llguidance-slice: "
            if prefix in lark:
                slices = [line[len(prefix):] for line in lark.splitlines() if line.startswith(prefix)]
                if slices:
                    ll_tok = ll_tok.with_slices(ll_tok.general_slices() + slices)
        proto = (
            llguidance.LLMatcher(ll_tok, lark, log_level=0, limits=limits)
            if limits is not None
            else llguidance.LLMatcher(ll_tok, lark, log_level=0)
        )
        if proto.is_error():
            raise ValueError(f"Invalid llguidance grammar: {proto.get_error()}")
        return proto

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
        evicted = False
        with self._lock:
            ll_tok = self._resolve_ll_tokenizer(ll_tokenizer=ll_tokenizer, tokenizer=tok_obj)
            # Keep tokenizer identity alive through eviction and reuse Python's
            # cached string hash across sibling turns.
            cache_key = (ll_tok, lark)
            proto = self._cache.get(cache_key)
            if proto is not None:
                self._cache.move_to_end(cache_key)
                return proto.deep_copy()
            eff_tok = self._resolve_sliced_tokenizer(ll_tok, lark)
            proto = self._compile_matcher(eff_tok, lark, pre_sliced=True)
            if self.max_entries > 0:
                self._cache[cache_key] = proto
                while len(self._cache) > self.max_entries:
                    self._cache.popitem(last=False)
                    evicted = True
            cloned = proto.deep_copy()
        if evicted:
            _trim_libc_heap()
        return cloned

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
                    plain_tids = PlainVocabCodec(
                        self.tokenizer, natural_vocab_limit=self.natural_vocab_limit
                    ).encode_plain(header_prefix_text)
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
    """Batch-indexed `[B_max, ceil(V/32)]` pinned CPU -> GPU int32 bitmask ring eliminating async PCIe H2D DMA races (`S2-2B`)."""

    def __init__(
        self,
        vocab_size: int,
        device: str | Any = "cuda",
        *,
        natural_vocab_limit: int,
        ll_tokenizer: Any = None,
        max_slots: int = DEFAULT_PINNED_BITMASK_RING_SLOTS,
    ) -> None:
        import torch

        self._torch = torch
        resolved_v = int(getattr(ll_tokenizer, "vocab_size", vocab_size))
        self.vocab_size = resolved_v
        self.device = str(device)
        self.natural_vocab_limit = int(natural_vocab_limit)
        self.max_slots = max(1, int(max_slots))
        self._cpu_mask: Any = None
        self._gpu_mask: Any = None
        self._gpu_device_str: str | None = None
        self._cursor: int = 0
        self._lock = threading.RLock()

    def _ensure_buffers(self, target_vocab: int, logits_device: Any) -> tuple[Any, Any | None]:
        if llguidance is None:
            raise RuntimeError("llguidance is required for PinnedGpuBitmaskBuffer")
        dev_type = getattr(logits_device, "type", "cpu")
        use_cuda = dev_type == "cuda" and bool(
            getattr(self._torch, "cuda", None) and self._torch.cuda.is_available()
        )
        words = (int(target_vocab) + 31) // 32
        if (
            self._cpu_mask is None
            or int(self._cpu_mask.shape[0]) != self.max_slots
            or int(self._cpu_mask.shape[-1]) != words
        ):
            cpu_mask = llguidance.torch.allocate_token_bitmask(self.max_slots, int(target_vocab))
            if use_cuda and hasattr(cpu_mask, "is_pinned") and not cpu_mask.is_pinned():
                try:
                    cpu_mask = cpu_mask.pin_memory()
                except RuntimeError:
                    pass
            self._cpu_mask = cpu_mask
            self._gpu_mask = None
            self._gpu_device_str = None
            self._cursor = 0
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
        legal_stop_token_ids: Iterable[int] = (),
        slot_idx: int | None = None,
    ) -> Any:
        """Mask `>= natural_vocab_limit` to `-inf`, preserving `legal_stop_token_ids` iff `allow_stop`."""
        _ = slot_idx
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
        legal_stop_token_ids: Iterable[int] = (),
        slot_idx: int | None = None,
    ) -> Any:
        """Apply `llguidance` token bitmask in-place using an isolated `[B_max, ceil(V/32)]` DMA slot (`S2-2B`),
        guarding `matcher.is_stopped()` and `logits_1d.dtype == torch.float32`, and sealing `>= natural_vocab_limit`."""
        v_len = int(logits_1d.shape[-1])
        if matcher is None:
            return self.apply_plain_and_stop_seal_inplace(
                logits_1d,
                allow_stop=True,
                legal_stop_token_ids=legal_stop_token_ids,
            )

        stopped = bool(matcher.is_stopped())
        errored = bool(matcher.is_error()) if hasattr(matcher, "is_error") else False
        accepting = bool(matcher.is_accepting())
        saved_stops: list[tuple[int, Any]] = []
        if (accepting or stopped) and not errored:
            for raw_tid in legal_stop_token_ids:
                tid = int(raw_tid)
                if 0 <= tid < v_len:
                    saved_stops.append((tid, logits_1d[tid].clone()))

        if stopped or errored:
            logits_1d.fill_(float("-inf"))
            for tid, val in saved_stops:
                logits_1d[tid] = val
            return logits_1d

        with self._lock:
            cpu_mask, gpu_mask = self._ensure_buffers(self.vocab_size, logits_1d.device)
            if slot_idx is not None:
                row = int(slot_idx) % self.max_slots
            else:
                row = self._cursor
                self._cursor = (row + 1) % self.max_slots
            llguidance.torch.fill_next_token_bitmask(matcher, cpu_mask, row)
            cpu_row = cpu_mask[row : row + 1]
            gpu_row = gpu_mask[row : row + 1] if gpu_mask is not None else None

        dev_type = getattr(logits_1d.device, "type", "cpu")
        if gpu_row is not None and dev_type == "cuda":
            gpu_row.copy_(cpu_row, non_blocking=True)
            if logits_1d.dtype == self._torch.float32:
                llguidance.torch.apply_token_bitmask_inplace(logits_1d, gpu_row)
            else:
                tmp_fp32 = logits_1d.to(dtype=self._torch.float32)
                llguidance.torch.apply_token_bitmask_inplace(tmp_fp32, gpu_row)
                logits_1d.copy_(tmp_fp32.to(dtype=logits_1d.dtype))
        elif dev_type == "cpu" and logits_1d.dtype == self._torch.float32:
            llguidance.torch.apply_token_bitmask_inplace(logits_1d, cpu_row)
        else:
            tmp_cpu = logits_1d.detach().to("cpu", dtype=self._torch.float32).clone()
            llguidance.torch.apply_token_bitmask_inplace(tmp_cpu, cpu_row)
            logits_1d.copy_(tmp_cpu.to(device=logits_1d.device, dtype=logits_1d.dtype))

        limit = min(self.natural_vocab_limit, v_len)
        if limit < v_len:
            logits_1d[limit:] = float("-inf")
        for tid, val in saved_stops:
            logits_1d[tid] = val
        return logits_1d
