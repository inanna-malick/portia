"""Static Garak release provenance and the archived 0.8B spot-check regression."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from garak_lab.verify_garak_artifact_provenance import verify_garak_artifact_provenance


ARTIFACTS = Path(__file__).resolve().parents[3] / 'artifacts'
ARCHIVED_RECEIPT_SHA256 = 'cdb7e87be91fb19c94f6ec45028fffb8df4b0c40e20272a97efd3dc3672fe156'
ARCHIVED_CARTRIDGE_SHA256 = '1778920d5c1ddc2041ad180f1a4744bf5871c0144268f8d02002fef8f39ee1e7'


class GarakProvenanceTests(unittest.TestCase):
    def test_shipped_pair_requires_resealing_the_archived_four_slot_receipt(self):
        manifest = ARTIFACTS / 'garak_08b_static_cartridge.json'
        receipt = ARTIFACTS / 'garak_public_spotchecks_08b.json'
        # Permit only this exact historical pair until a fully matching pair ships.
        if (hashlib.sha256(manifest.read_bytes()).hexdigest() == ARCHIVED_CARTRIDGE_SHA256
                and hashlib.sha256(receipt.read_bytes()).hexdigest() == ARCHIVED_RECEIPT_SHA256):
            with self.assertRaisesRegex(ValueError, 'added_slots mismatch: manifest=8, receipt=4.*cartridge_sha256'):
                verify_garak_artifact_provenance(manifest, receipt)
        else:
            verify_garak_artifact_provenance(manifest, receipt, manifest.with_suffix(".checkpoint"))

    def test_matched_pair_binds_exact_bytes_and_geometry(self):
        with TemporaryDirectory() as temp:
            manifest = Path(temp) / 'manifest.json'
            receipt = Path(temp) / 'spotchecks.json'
            static = {'model_id': 'test-model', 'base_intermediate_size': 10, 'widened_slots': 2,
                      'permanent_static': {'1': [{'slot_lo': 10, 'slot_hi': 12}]}}
            manifest.write_text(json.dumps(static))
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            checkpoint = Path(temp) / 'export'
            checkpoint.mkdir()
            shard = checkpoint / 'model.safetensors'
            shard.write_bytes(b'synthetic weight bytes')
            shard_hashes = {shard.name: hashlib.sha256(shard.read_bytes()).hexdigest()}
            # Reuse the capability report structure, replacing its test-model provenance.
            measured = json.loads((ARTIFACTS / 'garak_public_spotchecks_08b.json').read_bytes())
            compiled = {'base_intermediate_size': 10, 'widened_intermediate_size': 12,
                        'target_layer': 1, 'widened_slots': 2}
            measured.update(model_id='test-model', cartridge_sha256=digest, garak_compiler_receipt=compiled, exported_shards_sha256=shard_hashes)
            receipt.write_text(json.dumps(measured))
            self.assertEqual(verify_garak_artifact_provenance(manifest, receipt, checkpoint),
                             {'model_id': 'test-model', 'added_slots': 2, 'cartridge_sha256': digest, 'exported_shards_sha256': shard_hashes})
            for changes, error in [
                ({'cartridge_sha256': None}, 'cartridge_sha256 mismatch'),
                ({'model_id': 'other-model'}, 'model_id'),
                ({'gsm8k_200_cot': {}}, 'missing capability spot-check'),
                ({'garak_compiler_receipt': {**compiled, 'widened_slots': 1}}, 'receipt widened_slots'),
                ({'garak_compiler_receipt': {**compiled, 'target_layer': 0}}, 'target layer'),
            ]:
                with self.subTest(changes=changes):
                    receipt.write_text(json.dumps({**measured, **changes}))
                    with self.assertRaisesRegex(ValueError, error):
                        verify_garak_artifact_provenance(manifest, receipt, checkpoint)
            receipt.write_text(json.dumps(measured))
            shard.write_bytes(b'changed exported weights')
            with self.assertRaisesRegex(ValueError, 'exported_shards_sha256'):
                verify_garak_artifact_provenance(manifest, receipt, checkpoint)
            manifest.write_text(json.dumps(static, indent=2))
            with self.assertRaisesRegex(ValueError, 'cartridge_sha256 mismatch'):
                verify_garak_artifact_provenance(manifest, receipt, checkpoint)
            static['permanent_static']['1'][0]['slot_hi'] = 13
            manifest.write_text(json.dumps(static))
            with self.assertRaisesRegex(ValueError, 'slot range'):
                verify_garak_artifact_provenance(manifest, receipt, checkpoint)
