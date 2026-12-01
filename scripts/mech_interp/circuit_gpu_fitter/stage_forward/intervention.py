"""Replay the exact ordered CGS2 columns consumed by one measured Qwen sibling."""
from contextlib import contextmanager
import hashlib
import struct
from pathlib import Path

from portia_schemas._json import Field
from qwen_worker.siblings.common import MAX_QWEN_STEM_TOKENS, _register_site_hook
from worker_common.deflation import load_deflation_safetensors_cached, project_whitened_deflation

from ..wire import identifier, members, sha256


def read_deflation_bases(request):
    files = request.get("deflation_bases", {}).obj()
    for digest, name in files.items():
        sha256(Field(digest))
        if not Path(identifier(Field(name))).is_absolute():
            raise ValueError("deflation basis requires an absolute file path")
    used = set()
    for history in request.get("histories").items():
        arm = history.get("intervention", None)
        if arm.value is None:
            continue
        count = sum(len(span.get("token_ids").value) for span in history.get("spans").items())
        if "reference_prompt_tokens" in arm.obj():
            members(arm, {"reference_prompt_tokens"})
            if not 0 < arm.get("reference_prompt_tokens").uint() <= count:
                arm.fail("reference replay requires the complete measured prompt")
            continue
        members(arm, {"basis_sha256", "site", "prompt_tokens", "preceding_siblings"})
        used.add(sha256(arm.get("basis_sha256")))
        if not 0 < arm.get("prompt_tokens").uint() <= count:
            arm.fail("intervention requires the complete measured prompt")
        arm.get("preceding_siblings").uint()
        site = arm.get("site")
        members(site, {"layer", "stem_lo", "stem_hi", "hook_point"})
        site.get("layer").uint()
        site.get("hook_point").one_of({"pre_mlp_normalized"})
        if not 0 < site.get("stem_hi").uint() - site.get("stem_lo").uint() <= MAX_QWEN_STEM_TOKENS:
            site.fail("invalid intervention stem window")
    if used != files.keys():
        raise ValueError("history interventions and declared deflation bases differ")


def load_bases(request, width):
    return {digest: load_deflation_safetensors_cached(path, expected_sha256=digest,
                                                     measured_sibling_archive=True, d_model=width)
            for digest, path in request.get("deflation_bases", {}).items()}


@contextmanager
def replay_history(layers, history, bases, family):
    """Yield physical forwards with their original requested bank and span."""
    spans = history["spans"]
    arm = history.get("intervention")
    if arm is None:
        yield ((span, span["requested_bank"], span["token_ids"]) for span in spans)
        return
    position = 0
    n = arm["reference_prompt_tokens"] if "reference_prompt_tokens" in arm else arm["prompt_tokens"]

    def pieces():
        nonlocal position
        for span in spans:
            ids = span["token_ids"]
            start = 0
            while start < len(ids):
                # The sibling worker prefills prompt[:-1], then steps each decode token.
                size = min(len(ids) - start, max(n - 1 - position, 1))
                yield span, span["requested_bank"], ids[start:start + size]
                position += size
                start += size

    if "reference_prompt_tokens" in arm:
        yield pieces()
        return
    basis = bases[arm["basis_sha256"]]
    k, site = arm["preceding_siblings"], arm["site"]
    layer, lo, hi = site["layer"], site["stem_lo"], site["stem_hi"]
    if layer >= len(layers) or not 0 <= k < len(basis.rank_valid_mask):
        raise ValueError("intervention layer or preceding sibling count outside measured archive")
    prompt = [tid for span in spans for tid in span["token_ids"]][:n]
    prompt_sha = hashlib.sha256(struct.pack(f"<{len(prompt)}I", *prompt)).hexdigest()
    expected = dict(schema_version="portia-deflation-basis-v2", arm="deflated", unit_deflation="true",
                    site=str(layer), stem_lo=str(lo), stem_hi=str(hi), hook_point=site["hook_point"],
                    prompt_tokens_sha256=prompt_sha, canonical_model_family=family)
    if any(basis.metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("measured deflation basis metadata differs from registered history or site")
    columns = basis.basis[:k][list(basis.rank_valid_mask[:k])].T.contiguous()

    def transform(value):
        if columns.shape[1] == 0 or not lo <= position - (n - 1) < hi:
            return value
        if value.shape[1] != 1:
            raise ValueError("sibling projection requires a single decode cursor")
        return project_whitened_deflation(value, None, columns, keep_mask=basis.retained_mask)

    with _register_site_hook(layers[layer], site["hook_point"], transform):
        yield pieces()
