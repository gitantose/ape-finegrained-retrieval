"""Offline test of the pinned acquisition and byte validation path."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ape_retrieval.training_data import generation_inputs as inputs


class PropositionizerAcquisitionTests(unittest.TestCase):
    def test_pin_file_allowlist_and_wrong_bytes(self):
        with TemporaryDirectory() as temporary:
            target = Path(temporary) / 'model'
            config = inputs.generation_config()
            spec = config['propositionizer']
            spec['directory'] = str(target)
            names = inputs.SETTINGS['propositionizer_sha256'].keys()
            expected = {name: hashlib.sha256(name.encode()).hexdigest() for name in names}

            def download(repo, *, revision, local_dir, allow_patterns):
                self.assertEqual(repo, 'chentong00/propositionizer-wiki-flan-t5-large')
                self.assertEqual(revision, 'aaa3ddeef7ac710cdbfa3ae306fa2c6fec21884a')
                self.assertEqual(local_dir, target)
                self.assertEqual(set(allow_patterns), set(expected))
                metadata = target / '.cache/huggingface/download'
                metadata.mkdir(parents=True, exist_ok=True)
                for name in allow_patterns:
                    (metadata / (name + '.metadata')).write_text(revision + '\n')
                    (target / name).write_bytes(name.encode())

            with patch.object(inputs, 'generation_config', return_value=config), patch.dict(
                    inputs.SETTINGS, {'propositionizer_sha256': expected}), patch(
                    'huggingface_hub.snapshot_download', side_effect=download):
                inputs.acquire_model()
                (target / 'model.safetensors').write_bytes(b'wrong')
                with self.assertRaisesRegex(ValueError, 'model.safetensors'):
                    inputs.verify_model_files(spec, target)
                download(spec['model_id'], revision=spec['revision'], local_dir=target, allow_patterns=expected)
                (target / '.cache/huggingface/download/spiece.model.metadata').write_text('wrong\n')
                with self.assertRaisesRegex(ValueError, 'spiece.model'):
                    inputs.verify_model_files(spec, target)
