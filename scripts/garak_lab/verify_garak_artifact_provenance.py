"""Verify a static Garak manifest against its public capability spot-check receipt."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from portia_schemas import CartridgeManifestHeader
from portia_schemas._json import Field, parse_json, read_json_object


def exported_shard_digests(directory: Path) -> dict[str, str]:
    """Hash the exact weight shards a checkpoint loader will select, including unmodified shards."""
    from worker_common.checkpoint.digests import indexed_shards
    index = directory / 'model.safetensors.index.json'
    single = directory / 'model.safetensors'
    if single.is_file() and index.is_file():
        raise ValueError(f'ambiguous indexed and unsharded weights in {directory}')
    names = indexed_shards(index, index.read_bytes()) if index.is_file() else {single.name}
    result = {}
    for name in sorted(names):
        with (directory / name).open('rb') as handle:
            result[name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    return result


def verify_garak_artifact_provenance(manifest_path: Path, spotchecks_path: Path, checkpoint: Path | None = None) -> dict:
    """The receipt's cartridge_sha256 fingerprints the exact shipped JSON bytes."""
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = Field(parse_json(raw, manifest_path))
    header = CartridgeManifestHeader.from_dict(manifest.value)
    spotchecks = read_json_object(spotchecks_path)
    compiled = Field(spotchecks).get('garak_compiler_receipt')
    model_id = header.model_id
    if (not model_id or model_id != spotchecks.get('model_id')
            or compiled.get('model_id', model_id).text() != model_id):
        raise ValueError('manifest and spot-check model_id must agree')
    for suite in ('gsm8k_200_cot', 'boolq_400_balanced', 'mmlu_570_stratified',
                  'arc_challenge_400', 'wikitext2_ppl_and_kl'):
        if not isinstance(spotchecks.get(suite), dict) or not spotchecks[suite]:
            raise ValueError(f'missing capability spot-check: {suite}')

    base = header.base_intermediate_size
    added = header.widened_slots
    layer = compiled.get('target_layer_idx' if 'target_layer_idx' in compiled.obj() else 'target_layer').uint()
    layers = manifest.get('permanent_static')
    if header.banks or not layers.obj().get(str(layer)):
        raise ValueError(f'expected a permanent static cartridge for target layer {layer}')
    for layer_key in layers.obj():
        for entry in layers.get(layer_key).items():
            lo, hi = entry.get('slot_lo').uint(), entry.get('slot_hi').uint()
            if not base <= lo < hi <= base + added:
                raise ValueError(f'static slot range at layer {layer_key} exceeds manifest geometry')

    receipt_base = compiled.get('base_intermediate_size').uint()
    receipt_added = (compiled.get('widened_intermediate_size').uint() - receipt_base
                     if 'widened_intermediate_size' in compiled.obj() else compiled.get('widened_slots').uint())
    if receipt_base != base:
        raise ValueError(f'base_intermediate_size mismatch: manifest={base}, receipt={receipt_base}')
    if 'widened_slots' in compiled.obj() and compiled.get('widened_slots').uint() != receipt_added:
        raise ValueError('receipt widened_slots disagrees with its intermediate sizes')
    errors = []
    if receipt_added != added:
        errors.append(f'added_slots mismatch: manifest={added}, receipt={receipt_added}')
    if spotchecks.get('cartridge_sha256') != digest:
        errors.append(f'cartridge_sha256 mismatch: manifest={digest}, receipt={spotchecks.get("cartridge_sha256")!r}')
    if errors:
        raise ValueError('; '.join(errors))
    if checkpoint is None:
        raise ValueError('specify the exported checkpoint to verify its weight shards')
    actual = exported_shard_digests(checkpoint)
    if spotchecks.get('exported_shards_sha256') != actual:
        raise ValueError('exported_shards_sha256 differs from the evaluated checkpoint')
    return {'model_id': model_id, 'added_slots': added, 'cartridge_sha256': digest, 'exported_shards_sha256': actual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='static cartridge JSON')
    parser.add_argument('--spotchecks', type=Path, required=True, help='public capability receipt JSON')
    parser.add_argument('--checkpoint', type=Path, help='exported Hugging Face checkpoint directory')
    args = parser.parse_args()
    try:
        verified = verify_garak_artifact_provenance(args.manifest, args.spotchecks, args.checkpoint)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(verified, sort_keys=True))


if __name__ == '__main__':
    main()
