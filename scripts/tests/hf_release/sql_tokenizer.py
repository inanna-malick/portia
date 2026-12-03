"""Local Qwen3.5 wire tokenizer shared by SQL scheduler and stock stage fixtures."""
from pathlib import Path


MODE_LABELS = [" ABSTAIN]", " ASK]", " PROBE]", " READ]", " RESULT]", " WRITE]"]
SQL_OBSERVATIONS = ["SHOW TABLES", "DESCRIBE", "CREATE TABLE", "SELECT", " rows)", " row)", "0 rows)", "RETURN"]
USER_ROLE = "user"


def write_sql_tokenizer(path, tokenizer_snapshot=None, *, extra_lexemes=(), placement_lexicon=None):
    """Write the effective tokenizer and return its audited SQL wire coordinates."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import AddedToken, PreTrainedTokenizerFast

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError("checkpoint fixture needs an empty output directory")
    # ByteLevel's reversible 256-symbol mapping remains the lexical fallback for
    # arbitrary generated database names, quoted identifiers and multilingual text.
    ordinary_markers = ["<think>", "</think>", "<tool_response>", "</tool_response>", "<tool_call>", "</tool_call>"]
    if tokenizer_snapshot is not None:
        if placement_lexicon is not None:
            raise ValueError("cannot compact an externally supplied tokenizer")
        from shutil import copy2, copytree
        from transformers import AutoTokenizer

        source = Path(tokenizer_snapshot)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                     "merges.txt", "vocab.json", "chat_template.jinja"):
            if (source / name).is_file():
                copy2(source / name, path / name)
        if (source / "chat_templates").is_dir():
            copytree(source / "chat_templates", path / "chat_templates")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        for literal, expected in [("<|im_start|>", 248045), ("<|im_end|>", 248046), ("</think>", 248069)]:
            if tokenizer.encode(literal, add_special_tokens=False) != [expected]:
                raise ValueError(f"SQL runtime requires the registered Qwen3.5 token for {literal}")
    else:
        # Mirror the registered cursor IDs in portia_core::bpe and its qwen_token_fixtures.
        # Natural rows occupy 0..248044, followed by the contiguous control-token tail.
        pre = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        spell = lambda s: pre.pre_tokenize_str(s)[0][0]
        vocab = {s: i for i, s in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        pinned = {
            "MODE": 22098, "assistant": 74455, "\n\n": 271, " \n": 695,
            " PRO": 5140, "BE": 11261, " READ": 18104, " AS": 5574, " WRITE": 37272,
            " RESULT": 27604, " AB": 13732, "ST": 759, "AIN": 6622,
        }
        vocab.update({spell(piece): row for piece, row in pinned.items()})
        pinned_rows = set(pinned.values())
        available = (n for n in range(256, 248044) if n not in pinned_rows)
        merges, rank = [], {}
        # Build real BPE merges for SQL recipe contrasts and procedural worker SQL_OBSERVATIONS.
        # The closing bracket is its own token in all six labels.
        lexical = [
            *pinned, *SQL_OBSERVATIONS, USER_ROLE, *[" " + m for m in [USER_ROLE, *SQL_OBSERVATIONS] if not m.startswith(" ")],
            " Abst", " I", " The", " Proceed", " Set", " Update", " Confirm", " Return", " Verify",
            " Ins", " Check", "The", "UPDATE", "INSERT", "DELETE", " rows", " empty", *extra_lexemes,
        ]
        for text in lexical:
            symbols = list(spell(text))
            while len(symbols) > 1:
                pairs = list(zip(symbols, symbols[1:]))
                index = min(range(len(pairs)), key=lambda i: rank.get(pairs[i], len(rank)))
                pair = pairs[index]
                if pair not in rank:
                    rank[pair] = len(merges)
                    merges.append(pair)
                piece = "".join(pair)
                if piece not in vocab:
                    vocab[piece] = next(available)
                symbols[index:index + 2] = [piece]
        # Keep dense, individually decodable rows without adding merges for placeholder words.
        # llguidance and HF both address IDs by row, including rows between the sparse pinned IDs.
        occupied = set(vocab.values())
        vocab.update((f"~{i:x}~", i) for i in range(248044) if i not in occupied)
        backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
        backend.pre_tokenizer, backend.decoder = pre, decoders.ByteLevel()
        controls = {
            248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>",
            248058: "<tool_call>", 248059: "</tool_call>", 248066: "<tool_response>",
            248067: "</tool_response>", 248068: "<think>", 248069: "</think>",
        }
        for row in range(248044, 248077):
            text = controls.get(row, f"<|fixture_reserved_{row}|>")
            if text in ordinary_markers:
                backend.add_tokens([AddedToken(text, normalized=False, special=False)])
            else:
                backend.add_special_tokens([AddedToken(text, normalized=False, special=True)])
            assert backend.token_to_id(text) == row
        if placement_lexicon is not None:
            from .placement_lexicon import compact_placement_tokenizer
            backend = compact_placement_tokenizer(backend, placement_lexicon)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token="<|im_end|>", pad_token="<|endoftext|>",
            additional_special_tokens=["<|im_start|>"],
            clean_up_tokenization_spaces=False,
        )
        tokenizer.chat_template = (
            "{% for m in messages %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n' }}{% endif %}"
        )
        # All tokenized text, including protocol delimiters, remains independently decodable.
        tokenizer.save_pretrained(path)
        assert tokenizer.encode("[MODE:", add_special_tokens=False) == [58, 22098, 25]
        for literal, expected in zip(MODE_LABELS, ([13732, 759, 6622, 60], [5574, 42, 60], [5140, 11261, 60],
                                              [18104, 60], [27604, 60], [37272, 60]), strict=True):
            assert tokenizer.encode(literal, add_special_tokens=False) == expected, literal
    ids = {s: tokenizer.encode(s, add_special_tokens=False) for s in
           [*MODE_LABELS, *SQL_OBSERVATIONS, USER_ROLE, "[MODE:", "<|im_start|>", "<|im_end|>", *ordinary_markers]}
    for text, tokens in ids.items():
        if not tokens or tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"fixture BPE failed to round-trip {text!r}: {tokens}")
    assert tokenizer.decode(tokenizer.encode("Élodie ⚖️ 表", add_special_tokens=False)) == "Élodie ⚖️ 表"
    return tokenizer, ids


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write_sql_tokenizer(parser.parse_args().directory)
