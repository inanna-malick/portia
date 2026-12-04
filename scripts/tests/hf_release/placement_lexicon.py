"""Losslessly compact the placement fixture's public wire, without training on Guard."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from .sql_tokenizer import MODE_LABELS, SQL_OBSERVATIONS


GUARD_SEEDS = frozenset({713, 715})
PROTECTED = tuple(sorted({
    *MODE_LABELS, *SQL_OBSERVATIONS, *map(str, range(10)),
    "-- session_access: READ_ONLY (writes disabled)", "-- session_tx: committed", "(APPLIED)",
    "_name", "_units \n", "posted_movements", "pk:", " row)", "0 rows)",
    "user", " user", "system", "assistant", " SHOW TABLES", " DESCRIBE", " SELECT",
    " I", " Check", " Verify", " Return", "\n", "\n\n", ";", "[MODE:", "Plan:", " Proceed.",
    "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>", "<sql>", "</sql>", "<to_user>", "</to_user>", "<result>", "</result>",
}, key=lambda text: (-len(text), text)))
_BOUNDARY = re.compile("|".join(map(re.escape, PROTECTED)))
_MAX_LITERALS = 96


def _observed_worlds(path):
    worlds = defaultdict(set)
    for row in json.loads(Path(path).read_bytes()):
        seed, texts = row["seed"], row["texts"]
        if type(seed) is not int or not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise ValueError("invalid placement world lexicon")
        worlds[seed].update(texts)
    if not GUARD_SEEDS <= worlds.keys() or len(worlds.keys() - GUARD_SEEDS) < 2:
        raise ValueError("placement lexicon lacks independent Fit and Guard worlds")
    return worlds


def _fit_literals(tokenizer, worlds):
    support = defaultdict(set)
    counts = Counter()
    for seed, texts in worlds.items():
        if seed in GUARD_SEEDS:
            continue
        for text in texts:
            for part in _BOUNDARY.split(text):
                if part.isascii() and len(part) >= 5 and part.strip():
                    support[part].add(seed)
                    counts[part] += 1
    candidates = [part for part, seeds in support.items() if len(seeds) >= 2]
    candidates.sort(key=lambda part: (
        -(len(tokenizer.encode(part, add_special_tokens=False).ids) - 1) * counts[part],
        -len(support[part]), part,
    ))
    return candidates[:_MAX_LITERALS]


def _check_tokens(original, compact, worlds):
    old_ids = {s: original.encode(s, add_special_tokens=False).ids for s in PROTECTED}
    new_ids = {s: compact.encode(s, add_special_tokens=False).ids for s in PROTECTED}
    if old_ids != new_ids:
        raise ValueError("placement literals changed a protected tokenizer coordinate")
    whole_tokens = {ids[0] for ids in old_ids.values() if len(ids) == 1}
    for seed, texts in sorted(worlds.items()):
        for text in sorted(texts):
            old = original.encode(text, add_special_tokens=False).ids
            new = compact.encode(text, add_special_tokens=False).ids
            if compact.decode(new, skip_special_tokens=False) != text:
                raise ValueError(f"placement literals failed to round-trip public wire for seed {seed}")
            if Counter(t for t in old if t in whole_tokens) != Counter(t for t in new if t in whole_tokens):
                raise ValueError(f"placement literals hid a protected feature on public wire for seed {seed}")


def compact_placement_tokenizer(original, path):
    from tokenizers import Tokenizer

    worlds = _observed_worlds(path)
    literals = _fit_literals(original, worlds)
    if not literals:
        raise ValueError("placement lexicon has no shared inert Fit fragments")
    document = json.loads(original.to_str())
    vocab = document["model"]["vocab"]
    # These are unused, otherwise individually decodable natural rows. Keep
    # the entire canonical Qwen width and all registered IDs unchanged.
    for index, literal in enumerate(literals):
        row = 100_000 + index
        if literal in vocab or vocab.pop(f"~{row:x}~") != row:
            raise ValueError("placement literal conflicts with the natural vocabulary")
        vocab[literal] = row
        document["added_tokens"].append({
            "id": row, "content": literal, "single_word": False, "lstrip": False, "rstrip": False,
            "normalized": False, "special": False,
        })
    compact = Tokenizer.from_str(json.dumps(document))
    if compact.get_vocab_size() != original.get_vocab_size():
        raise ValueError("placement literals changed the Qwen vocabulary width")
    _check_tokens(original, compact, worlds)
    return compact
