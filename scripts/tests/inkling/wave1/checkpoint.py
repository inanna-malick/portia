"""Build the offline 48-visit checkpoint for the live wire/replay closure proof."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
from tokenizers import AddedToken, Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from inkling_worker.engine import (
    INKLING_NATURAL_VOCAB_LIMIT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_INVOKE_PYTHON,
    TOK_MESSAGE_MODEL,
)
from inkling_worker.self_test import save_miniature_inkling_checkpoint


def install_prompt_tokens(path: Path, fields: list[str]) -> Tokenizer:
    # Reuse unused miniature vocabulary rows. Register the exact plain strings
    # with the tokenizer before byte splitting, including embedded newlines.
    spec = json.loads(path.read_text(encoding="utf-8"))
    vocabulary = spec["model"]["vocab"]
    # llguidance packs parent depth into a small integer in its token trie.
    # Bound each prompt piece while keeping every UTF-8 code point intact.
    pieces = []
    for field in fields:
        chunk = ""
        for character in field:
            if len((chunk + character).encode("utf-8")) > 512:
                pieces.append(chunk)
                chunk = ""
            chunk += character
        if chunk:
            pieces.append(chunk)
    extra = [piece for piece in dict.fromkeys(pieces) if piece not in vocabulary]
    for row, piece in enumerate(extra, start=256):
        assert row < INKLING_NATURAL_VOCAB_LIMIT
        assert vocabulary.pop(f"¤{row}") == row
        vocabulary[piece] = row
    tokenizer = Tokenizer.from_str(json.dumps(spec))
    tokenizer.add_tokens([AddedToken(piece, normalized=False, special=False) for piece in extra])
    for piece in pieces:
        ids = tokenizer.encode(piece, add_special_tokens=False).ids
        assert ids == [vocabulary[piece]] and ids[0] < INKLING_NATURAL_VOCAB_LIMIT
    for field in fields:
        assert tokenizer.decode(tokenizer.encode(field, add_special_tokens=False).ids) == field
    staged = path.with_suffix(".json.tmp")
    tokenizer.save(str(staged))
    staged.replace(path)
    return tokenizer


def write_closure_checkpoint(directory: Path, prompt_fields: list[str]) -> None:
    save_miniature_inkling_checkpoint(directory, release_proof=True)
    tokenizer = install_prompt_tokens(
        directory / "tokenizer.json",
        [
            "tool_declare",
            "exo_kernel",
            "Thinking effort level: 0.99",
            "Run Python.",
            "[t0 op=python kv=",
            "]\nexit_code=Some(0) duration_ms=",
            "\n[stdout]\n",
            *prompt_fields,
        ],
    )
    thinking = tokenizer.encode("é", add_special_tokens=False).ids
    payload = tokenizer.encode("1", add_special_tokens=False).ids
    first, last = thinking
    (one,) = payload
    transitions = (
        (TOK_CONTENT_THINKING, first),
        (first, last),
        (last, TOK_END_MESSAGE),
        (TOK_MESSAGE_MODEL, TOK_INVOKE_PYTHON),
        (TOK_INVOKE_PYTHON, one),
        (one, TOK_END_MESSAGE),
    )

    model_file = directory / "model.safetensors"
    weights = load_file(model_file)
    embed = weights["model.embed_tokens.weight"]
    head = weights["lm_head.weight"]
    # The final residual attention has the original embedding among its keys.
    # A shared coordinate selects that key on the six transition inputs, so
    # the LM head can read their distinct coordinates after all 48 visits.
    tag = len(transitions)
    query = weights["model.final_input.query"]
    query.zero_()
    query[tag] = 96.0
    for target in {target for _, target in transitions}:
        head[target].zero_()
    for axis, (source, target) in enumerate(transitions):
        embed[source].zero_()
        embed[source, tag] = 4.0
        embed[source, axis] = 1.0
        head[target, axis] = 32.0

    staged = directory / "closure.safetensors.tmp"
    save_file(weights, staged)
    staged.replace(model_file)
    (directory / "closure_tokens.json").write_text(
        json.dumps({"thinking": thinking, "payload": payload}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prompt-token", action="append", default=[], metavar="TEXT")
    args = parser.parse_args()
    write_closure_checkpoint(args.directory, args.prompt_token)
