"""Deterministically transport a previously measured placement input, not a fit result.

The normal Rust SQL adapter verifies the extracted capture against a fresh
checkpoint, its effective tokenizer, the activation sidecar and the semantic
history/operand binding. The archive never rewrites those inputs.
"""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


CAPTURE = "capture.json"
LEXICON = "placement-source-lexicon.json"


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


def pack(capture, archive):
    body = capture.read_bytes()
    parts = members(body)
    with ZipFile(archive, "w") as out:
        for part in parts:
            data = body if part == CAPTURE else capture.with_name(part).read_bytes()
            entry = ZipInfo(part, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, data, ZIP_DEFLATED, compresslevel=9)


def unpack(archive, target):
    with ZipFile(archive) as source:
        body = source.read(CAPTURE)
        parts = members(body)
        if len(parts) != len(source.namelist()) or set(parts) != set(source.namelist()):
            raise ValueError("archive does not contain precisely its declared source files")
        for part in parts:
            data = body if part == CAPTURE else source.read(part)
            (target / part).write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "unpack"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.operation == "pack":
        pack(args.source, args.target)
    else:
        unpack(args.source, args.target)


if __name__ == "__main__":
    main()
