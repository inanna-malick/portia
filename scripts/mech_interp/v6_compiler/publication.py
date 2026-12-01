"""Checkpoint scale selection, bank slot placement and atomic compile outputs."""
from contextlib import contextmanager
import fcntl
import json
import math

SCALE_MODELS = {tag: f"Qwen/Qwen3.5-{size}" for tag, size in (
    ("08b", "0.8B"), ("2b", "2B"), ("4b", "4B"), ("9b", "9B"))}


def resolve_scale_model(tag: str, model: str | None = None) -> str:
    post = SCALE_MODELS[tag]
    allowed = (post + "-Base", post)
    if model is None:
        return allowed[0]
    if model not in allowed:
        raise ValueError(f"--tag {tag} requires --model in {allowed}, got {model!r}")
    return model


def add_machine_entries(manifest, bank, layer, additions):
    entries = manifest['banks'].setdefault(bank, {}).setdefault(str(layer), [])
    cursor = max((e['slot_hi'] for e in entries), default=manifest['base_intermediate_size'])
    placed = []
    for entry in additions:
        width = len(entry['w_gate'])
        placed.append(dict(entry, slot_lo=cursor, slot_hi=cursor + width))
        cursor += width
    entries.extend(placed)
    return placed


def write_json(path, obj, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, allow_nan=False, indent=None if compact else 2)
        f.write('\n')
    tmp.replace(path)


def _report_values(value):
    """Keep non-finite measurements legible in diagnostic JSON, never in weights."""
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('Inf' if value > 0 else '-Inf')
    if isinstance(value, dict):
        return {key: _report_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_report_values(item) for item in value]
    return value


@contextmanager
def _reserve_tag(root, tag):
    """Keep the lock inode stable; closing the descriptor releases it even on process exit."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / f'.compile_{tag}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FileExistsError(f'active SQL compilation for {tag} in {root}') from error
        yield
