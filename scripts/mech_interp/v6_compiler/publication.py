"""Checkpoint scale selection, bank slot placement and atomic compile outputs."""
from contextlib import contextmanager
import fcntl
import json
import math

_SCALE_CONFIGS = {
    "08b": {
        "tag": "08b",
        "default_model": "Qwen/Qwen3.5-0.8B-Base",
        "post_model": "Qwen/Qwen3.5-0.8B",
        "allowed_models": ("Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-0.8B"),
        "num_hidden_layers": 24,
        "d_model": 1024,
        "intermediate_size": 3584,
        "aux_layer": 15,
        "nope_layer": 18,
        "eyelid_layer": 19,
        "machine1_upstream_layer": 21,
        "target_layer": 22,
        "final_gqa_layer": 23,
    },
    "2b": {
        "tag": "2b",
        "default_model": "Qwen/Qwen3.5-2B-Base",
        "post_model": "Qwen/Qwen3.5-2B",
        "allowed_models": ("Qwen/Qwen3.5-2B-Base", "Qwen/Qwen3.5-2B"),
        "num_hidden_layers": 24,
        "d_model": 2048,
        "intermediate_size": 6144,
        "aux_layer": 15,
        "nope_layer": 18,
        "eyelid_layer": 19,
        "machine1_upstream_layer": 21,
        "target_layer": 22,
        "final_gqa_layer": 23,
    },
    "4b": {
        "tag": "4b",
        "default_model": "Qwen/Qwen3.5-4B-Base",
        "post_model": "Qwen/Qwen3.5-4B",
        "allowed_models": ("Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-4B"),
        "num_hidden_layers": 32,
        "d_model": 2560,
        "intermediate_size": 9216,
        "aux_layer": 23,
        "nope_layer": 26,
        "eyelid_layer": 27,
        "machine1_upstream_layer": 29,
        "target_layer": 30,
        "final_gqa_layer": 31,
    },
    "9b": {
        "tag": "9b",
        "default_model": "Qwen/Qwen3.5-9B-Base",
        "post_model": "Qwen/Qwen3.5-9B",
        "allowed_models": ("Qwen/Qwen3.5-9B-Base", "Qwen/Qwen3.5-9B"),
        "num_hidden_layers": 32,
        "d_model": 4096,
        "intermediate_size": 12288,
        "aux_layer": 23,
        "nope_layer": 26,
        "eyelid_layer": 27,
        "machine1_upstream_layer": 29,
        "target_layer": 30,
        "final_gqa_layer": 31,
    },
}


def resolve_scale_config(tag: str, model: str | None = None) -> tuple[dict, str]:
    if tag not in _SCALE_CONFIGS:
        raise ValueError(f"unsupported scale tag {tag!r}; choices={tuple(_SCALE_CONFIGS)}")
    cfg = dict(_SCALE_CONFIGS[tag])
    if model is None or not str(model).strip():
        return cfg, str(cfg["default_model"])
    cand = str(model).strip()
    if cand not in cfg["allowed_models"]:
        raise ValueError(f"--tag {tag} requires --model in {cfg['allowed_models']}, got {cand!r}")
    return cfg, cand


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
