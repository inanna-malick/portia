"""`llguidance` automaton initialization and wire `GrammarSpec` -> Lark lowering."""
from __future__ import annotations

import json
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
