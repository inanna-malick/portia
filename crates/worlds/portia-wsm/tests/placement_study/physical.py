"""Bounded helpers for archive custody and SQL controls."""

import hashlib
import json
import subprocess
from pathlib import Path


ARMS = ("closed", "open", "background")
MODE_LABELS = {
    "Abstain": "Hold",
    "Ask": "Ask",
    "Probe": "Probe",
    "Read": "Read",
    "Result": "Result",
    "Write": "Write",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while data := f.read(8 << 20):
            h.update(data)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def count_control(canonical, transfer):
    receipt = {}
    if canonical["world_id"] != transfer["world_id"]:
        raise ValueError("COUNT control world ID differs from its canonical pair")
    for key in ("closed_prefix", "open_prefix"):
        if canonical[key] == transfer[key]:
            raise ValueError("COUNT projection repeats the canonical wire")
    for name, a, b in (
        ("byte", transfer["closed_prefix"].encode(), transfer["open_prefix"].encode()),
        ("token", transfer["closed_token_ids"], transfer["open_token_ids"]),
    ):
        if len(a) != len(b):
            raise ValueError("COUNT control contains a wire length cue")
        diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diff) != 1:
            raise ValueError(
                "COUNT control must differ by one byte and one effective token"
            )
        pos = diff[0]
        if name == "byte" and {a[pos], b[pos]} != {ord("0"), ord("1")}:
            raise ValueError("COUNT result difference must be 0 versus 1")
        receipt[name] = {
            "position": pos,
            "closed": a[pos],
            "open": b[pos],
            "length": len(a),
        }
    return receipt


def native(cli, arguments, log):
    command = [str(cli), *(str(a) for a in arguments)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    log.write_text(result.stdout + "\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(
            f"Rust {' '.join(command[1:2])} failed: {result.stderr[-2000:]}"
        )
    return json.loads(result.stdout)


def freeze(out, value):
    path = out / "selection.json"
    checksum = out / "selection.sha256"
    if checksum.exists():
        if (
            not path.is_file()
            or digest(path) != checksum.read_text().strip()
            or json.loads(path.read_text()) != value
        ):
            raise ValueError("attempt to alter a frozen fit selection")
        return
    write(path, value)
    temp = checksum.with_suffix(".tmp")
    temp.write_text(digest(path) + "\n")
    temp.replace(checksum)
