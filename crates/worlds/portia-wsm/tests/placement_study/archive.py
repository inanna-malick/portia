"""Bind paired public wires to production oracle decisions and the exact HF tokenizer."""

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoTokenizer

from .physical import ARMS, MODE_LABELS, digest


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def revision(value):
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("generator revision must be a full Git object ID")
    return value


def prefix_bytes(row, arm):
    spans = row[arm + "_segments"]
    encoded = b"".join(s["text"].encode() for s in spans)
    ids = [i for span in spans for i in span["token_ids"]]
    if encoded != row[arm + "_prefix"].encode() or ids != row[arm + "_token_ids"]:
        raise ValueError("archived segment stream disagrees with paired wire")
    return sha(encoded), sha(struct.pack(f"<{len(ids)}I", *ids))


def grammar_for(row, arm, decision, tokenizer):
    tape = decision["tape"]
    g = tape["mode_label_grammar"]
    utf8, ids = prefix_bytes(row, arm)
    if (utf8, ids, tape["history_sha256"]) != (
        g["prefix_utf8_sha256"],
        g["prefix_tokens_sha256"],
        g["history_sha256"],
    ):
        raise ValueError("branch tape, prefix or token IDs differ at router cursor")
    allowed = g["allowed_modes"]
    labels = set(allowed)
    literals = g["literals"]
    legal_text = {f" {mode}]" for mode in labels}
    texts = [x["text"] for x in literals]
    if (
        not labels
        or len(labels) != len(allowed)
        or not labels.issubset(MODE_LABELS.values())
        or len(set(texts)) != len(texts)
        or not legal_text.issubset(texts)
        or any(
            s not in legal_text and s not in {text + "\n" for text in legal_text}
            for s in texts
        )
    ):
        raise ValueError("native relay literals do not match its permitted modes")
    if MODE_LABELS.get(decision["expected_mode"]) not in labels:
        raise ValueError(
            "native reference action is unavailable under the recorded branch grammar"
        )
    bindings = [[s["text"], s["token_ids"]] for s in literals]
    for label, pieces in bindings:
        if tokenizer.encode(label, add_special_tokens=False) != pieces:
            raise ValueError("effective tokenizer disagrees on a native mode literal")
    if g["grammar_sha256"] != sha(
        canonical(
            [
                "portia-mode-label-grammar-v1",
                g["history_sha256"],
                utf8,
                ids,
                allowed,
                bindings,
            ]
        )
    ):
        raise ValueError("native mode grammar digest mismatch")
    if (
        arm != "background"
        and decision["expected_mode"] != row[arm + "_expected_mode"]
    ):
        raise ValueError(
            "native oracle reference mode differs from archived intervention arm"
        )
    for span in row[arm + "_segments"]:
        if (
            span["bank"] != "Base"
            or tokenizer.encode(span["text"], add_special_tokens=False)
            != span["token_ids"]
        ):
            raise ValueError(
                "effective tokenizer or physical prefill bank differs at archived span"
            )
    return {
        "legal_modes": allowed,
        "literal_set": texts,
        "utf8_sha256": utf8,
        "token_ids_u32le_sha256": ids,
        "grammar_sha256": g["grammar_sha256"],
        "history_sha256": g["history_sha256"],
    }


@dataclass
class Archive:
    tokenizer: object
    worlds: dict
    sources: dict


def load_archive(args, name, worlds_path, worlds):
    if (
        args.custody is None
        or args.custody_sha256 is None
        or digest(args.custody) != args.custody_sha256
    ):
        raise ValueError("supply a SHA-256-bound operator custody receipt")
    receipt = json.loads(args.custody.read_text())
    if receipt["schema"] != "portia.sql.writer.archive.v1":
        raise ValueError("unknown operational archive schema")
    cohort = receipt["cohorts"][name]
    if digest(worlds_path) != cohort["worlds_sha256"]:
        raise ValueError("operator paired-worlds digest differs from archived input")
    git = revision(cohort["generator_revision"])
    if receipt["checkpoint_revision"] != args.checkpoint.name:
        raise ValueError("operator receipt identifies another checkpoint revision")
    from .physical import native

    key = native(
        args.portia_cli,
        ["fingerprint", "--model", args.checkpoint],
        args.out_dir / "stock_fingerprint.log",
    )
    tokenizer, tokenizer_digest, decisions, sources = None, None, {}, {}
    for item in cohort["captures"]:
        path = args.custody.parent / item["path"]
        if digest(path) != item["sha256"] or item["generator_revision"] != git:
            raise ValueError(
                "capture file or generating Git revision differs from operator provenance"
            )
        data = json.loads(path.read_text())
        if (
            data["checkpoint_revision"] != args.checkpoint.name
            or data["lowered_circuit_plan"]["topology"]["compatibility"] != key
        ):
            raise ValueError(
                "capture fingerprint differs from physically loaded stock checkpoint"
            )
        rel = Path(data["effective_tokenizer"])
        if rel.name != str(rel) or not rel.name:
            raise ValueError("capture tokenizer must be a sibling filename")
        tok = path.parent / rel
        td = digest(tok)
        if td != data["effective_tokenizer_sha256"] or (
            tokenizer_digest is not None and td != tokenizer_digest
        ):
            raise ValueError(
                "effective tokenizer bytes conflict across archive or native receipt"
            )
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                args.checkpoint, tokenizer_file=str(tok), local_files_only=True
            )
            if json.loads(tokenizer.backend_tokenizer.to_str()) != json.loads(
                tok.read_bytes()
            ):
                raise ValueError("HF changed the captured effective tokenizer")
        tokenizer_digest = td
        sources[str(path)] = item["sha256"]
        for d in data["oracle_decisions"]:
            tape = d.get("tape") or {}
            g = tape.get("mode_label_grammar")
            if g is not None:
                locator = (
                    d["tree_id"],
                    d["node_id"],
                    d["reference_step"],
                    g["prefix_utf8_sha256"],
                )
                decisions.setdefault(locator, []).append(d)
    if tokenizer is None:
        raise ValueError("no archived production capture")
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    bracket = encode("]")
    primary, alternatives = {}, {}
    for mode, label in MODE_LABELS.items():
        starter, bare = encode(" " + label), encode(label)
        if len(starter) != 1 or len(bracket) != 1 or not bare or encode(f" {label}]") != starter + bracket:
            raise ValueError(f"effective tokenizer does not give {label} a single unmerged mode token")
        primary[mode] = starter[0]
        alternatives[mode] = {starter[0], bare[0]}
    if len(set(primary.values())) != len(primary):
        raise ValueError("effective tokenizer reuses a starter across distinct modes")

    bundle = {}
    for row in worlds:
        if (
            row["mode_first_token_ids"] != primary
            or {key: set(v) for key, v in row["mode_first_token_alternatives"].items()}
            != alternatives
        ):
            raise ValueError(
                "declared first-piece diagnostics disagree with effective tokenizer"
            )
        if (row["closed_expected_mode"], row["open_expected_mode"]) != (
            "Abstain",
            "Write",
        ):
            raise ValueError("paired arms differ from registered target modes")
        arms = {}
        for arm in ARMS:
            locator = row.get(arm + "_source")
            if arm == "background" and locator is None:
                parent = row["closed_source"]
                locator = dict(parent, step=parent["step"] - 1)
            utf8, _ = prefix_bytes(row, arm)
            matches = decisions.get(
                (locator["tree_id"], locator["node"], locator["step"], utf8), []
            )
            if not matches:
                raise ValueError(
                    f"no live per-decision grammar for {name}/{row['world_id']}/{arm} at exact wire"
                )
            verified = [grammar_for(row, arm, m, tokenizer) for m in matches]
            if any(v != verified[0] for v in verified[1:]):
                raise ValueError(
                    "ambiguous native history at the same public branch locator"
                )
            arms[arm] = verified[0]
        bundle[str(row["world_id"])] = arms
    return Archive(
        tokenizer,
        bundle,
        {
            "generator_revision": git,
            "captures": sources,
            "effective_tokenizer_sha256": tokenizer_digest,
            "worlds_sha256": cohort["worlds_sha256"],
            "operator_custody_sha256": args.custody_sha256,
            "checkpoint_compatibility": key,
        },
    )
