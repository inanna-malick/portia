"""Stock Qwen weights for a grammar-masked, single-row SQL reader."""
import json
from pathlib import Path

import torch


def public_tables(path):
    names = json.loads(Path(path).read_text())
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.isidentifier() for n in names):
        raise ValueError("the payload fixture requires an array of public SQL table identifiers")
    return sorted(set(names))


def payload_lexemes(tables):
    return [
        " *", " COUNT(", " FROM", " LIMIT 1", ";\n</sql>", "\nSummary: ", "Done.", "\n</result>",
        *tables, *[" " + name for name in tables], *[", " + name for name in tables],
    ]


@torch.no_grad()
def configure_payload_read(model, tokenizer, tables):
    """Give every known table equal weight. The live mask selects disclosed names.

    The public probe grammar admits comma-separated distinct DESCRIBE targets. A
    stock attention head carries these previously consumed list items to SELECT's
    residual, distinguishing a batch-discovery history from a single-table probe.
    """
    for parameter in model.parameters():
        parameter.zero_()
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    if emb.data_ptr() == head.data_ptr():
        raise ValueError("the payload fixture uses separate input and output rows")
    emb[:, 0] = 1

    def token(piece):
        ids = tokenizer.encode(piece, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != piece:
            raise ValueError(f"expected a single round-tripping lexical piece: {piece!r}, got {ids}")
        return ids[0]

    def feature(pieces, axis):
        for piece in pieces:
            emb[token(piece), axis] = 1

    def predicts(axis, scores):
        for piece, weight in scores.items():
            head[token(piece), axis] = weight

    feature(["\n"], 1)
    # A fresh thought emits a period followed by the native thinking closer.
    # At the same newline under a payload grammar only legal openers compete.
    predicts(0, {"</think>": 8})
    predicts(1, {".": 12, "SHOW TABLES": 4, "DESCRIBE": 3, "SELECT": 2, "RETURN": 2})
    feature([":"], 2)
    predicts(2, {" PRO": 6, " RESULT": 5, " READ": 4, " WRITE": 3, " AS": 2, " AB": 1})
    feature([" PRO"], 3)
    predicts(3, {"BE": 1})
    feature(["BE", " READ", " RESULT"], 4)
    predicts(4, {"]": 2})

    feature(["SHOW TABLES", " LIMIT 1"], 5)
    predicts(5, {";\n</sql>": 4})
    feature(["DESCRIBE", " FROM"], 6)
    predicts(6, {" " + name: 4 for name in tables})
    listed = [", " + name for name in tables]
    feature([" " + name for name in tables] + listed, 7)
    predicts(7, {" LIMIT 1": 6, **{piece: 5 for piece in listed}, ";\n</sql>": 4})

    # After SELECT the legal '*' and COUNT alternatives differ by just one
    # BF16 step. Their output directions disagree on an initially dark axis.
    feature(["SELECT"], 8)
    predicts(8, {" *": 1 + 1 / 128, " COUNT(": 1})
    predicts(9, {" COUNT(": 4})
    feature([" *"], 10)
    predicts(10, {" FROM": 4})
    feature(["RETURN"], 11)
    predicts(11, {" rows": 4, " empty": 3})
    feature([" rows", " empty"], 12)
    predicts(12, {"\nSummary: ": 4})
    feature(["\nSummary: "], 13)
    predicts(13, {"Done.": 4})
    feature(["Done."], 14)
    predicts(14, {"\n</result>": 4})

    feature(listed, 15)
    attn = model.model.layers[0].self_attn
    attn.q_norm.weight[7] = 4
    attn.k_norm.weight[7] = 4
    attn.q_proj.weight[7, 8] = 2
    attn.k_proj.weight[7, 15] = 2
    attn.v_proj.weight[0, 15] = 2
    attn.o_proj.weight[16, 0] = 1
