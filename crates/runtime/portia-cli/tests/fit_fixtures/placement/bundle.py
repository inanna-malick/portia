"""Transport the genuine, authenticated stock input for six-layer placement.

The Rust SQL adapter verifies the source and the reconstructed stock checkpoint
as usual. The archive contains no fits, acquired probes, or placement results.
"""

import argparse
from hashlib import sha256
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


CAPTURE = "capture.json"
LEXICON = "placement-source-lexicon.json"
CHECKPOINT = Path("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture")
CHECKPOINT_FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "stage_fixture.json",
    "tokenizer_config.json",
)
CHECKPOINT_TOKENIZER_DIGEST = "checkpoint/tokenizer.sha256"


def members(capture):
    spec = json.loads(capture)
    evidence = spec["fit_evidence"]
    if any(evidence.get(key) for key in ("native_source", "operands", "recurrent_shutter_request")):
        raise ValueError("placement archive expects one activation sidecar and no native sidecars")
    if spec.get("background_activations") or spec.get("placement_measurements"):
        raise ValueError("archive must contain a stock capture, not background or placement results")
    bound = (spec["effective_tokenizer"], spec["activations_safetensors"])
    if any(not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or name in (".", "..") for name in bound):
        raise ValueError("capture auxiliaries must be named within the capture directory")
    ordered = (CAPTURE, LEXICON, *bound)
    if len(set(ordered)) != len(ordered):
        raise ValueError("capture auxiliary names must be distinct")
    return ordered


def checkpoint_tokenizer(effective):
    # The checkpoint writer persists this same tokenizer with two-space JSON
    # formatting. Verify exact bytes at pack time and the full digest on load.
    return json.dumps(json.loads(effective), ensure_ascii=False, indent=2).encode()


def verify_sampled_plan(capture, effective):
    vocab = json.loads(effective)["model"]["vocab"]
    plans = [span for span in json.loads(capture)["operational_tape"]["spans"]
             if span["requested_bank"].startswith("ModePlan:")]
    if not plans:
        raise ValueError("placement acquisition lacks the checkpoint's sampled plan")
    expected = [vocab["Ċ"], vocab["Plan:"], vocab["ĠProceed."], vocab["Ċ"]]
    if any(span["text"] != "\nPlan: Proceed.\n" or span["token_ids"] != expected for span in plans):
        raise ValueError("sampled placement plan lost its physical leading-space token")


def write_member(archive, name, data):
    entry = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data, ZIP_DEFLATED, compresslevel=9)


def pack(capture, archive, checkpoint):
    body = capture.read_bytes()
    parts = members(body)
    expected = (checkpoint / "tokenizer.json").read_bytes()
    effective = capture.with_name(parts[2]).read_bytes()
    verify_sampled_plan(body, effective)
    if checkpoint_tokenizer(effective) != expected:
        raise ValueError("serialized effective tokenizer did not reproduce the exact checkpoint bytes")
    with ZipFile(archive, "w") as out:
        for part in parts:
            data = body if part == CAPTURE else capture.with_name(part).read_bytes()
            write_member(out, part, data)
        for name in CHECKPOINT_FILES:
            write_member(out, f"checkpoint/{name}", (checkpoint / name).read_bytes())
        write_member(out, CHECKPOINT_TOKENIZER_DIGEST, sha256(expected).hexdigest().encode())


def unpack(archive, target):
    with ZipFile(archive) as source:
        body = source.read(CAPTURE)
        parts = members(body)
        exact_members = (*parts, *[f"checkpoint/{name}" for name in CHECKPOINT_FILES], CHECKPOINT_TOKENIZER_DIGEST)
        if len(exact_members) != len(source.namelist()) or set(exact_members) != set(source.namelist()):
            raise ValueError("archive does not contain precisely its declared source files")
        effective = source.read(parts[2])
        verify_sampled_plan(body, effective)
        tokenizer = checkpoint_tokenizer(effective)
        if sha256(tokenizer).hexdigest().encode() != source.read(CHECKPOINT_TOKENIZER_DIGEST):
            raise ValueError("reconstructed checkpoint tokenizer digest differs")
        for part in parts:
            data = body if part == CAPTURE else source.read(part)
            (target / part).write_bytes(data)
        checkpoint = target / CHECKPOINT
        checkpoint.mkdir(parents=True, exist_ok=True)
        for name in CHECKPOINT_FILES:
            (checkpoint / name).write_bytes(source.read(f"checkpoint/{name}"))
        (checkpoint / "tokenizer.json").write_bytes(tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "unpack"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.operation == "pack":
        if args.checkpoint is None:
            parser.error("pack requires --checkpoint")
        pack(args.source, args.target, args.checkpoint)
    else:
        unpack(args.source, args.target)


if __name__ == "__main__":
    main()
