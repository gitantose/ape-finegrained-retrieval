"""Checks for CPU preservation when scanning a mixed-device run."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ape_retrieval.encode import atomic_json
from ape_retrieval.propsearch import sha256
from ape_retrieval.training_data.generation import scan


class MixedGenerationTests(unittest.TestCase):
    def test_scan_checks_distinct_execution_identities(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outputs = root / 'decompositions'
            outputs.mkdir()
            flags = {'output_sha256': 'output-digest', 'format_valid': True, 'token_cap_hit': False,
                     'eos_reached': True, 'potentially_incomplete': False}
            atomic_json(outputs / 'a.json', {**flags, 'spec': {'device': 'cpu'}})
            body = {**flags, 'spec': {'device': 'cuda:0'}}
            atomic_json(outputs / 'b.json', {**body, 'execution_config_sha256': 'cuda-execution'})
            documents = [{'context_sha256': key, 'split': 'train', 'source_occurrences': [{'dataset': 'nq'}]}
                         for key in ('a', 'b')]
            identities = {'cpu': ({'device': 'cpu'}, 'cpu-preflight', False),
                          'cuda:0': ({'device': 'cuda:0'}, 'cuda-execution', True)}
            with patch('ape_retrieval.training_data.generation.validate_output') as validate:
                index, counts, _ = scan(root, documents, None, identities, lambda: False)
                self.assertEqual([row['device'] for row in index], ['cpu', 'cuda:0'])
                self.assertEqual(index[0]['generation_file_sha256'], sha256(outputs / 'a.json'))
                self.assertEqual([call.args[-1] for call in validate.call_args_list],
                                 [{'device': 'cpu'}, {'device': 'cuda:0'}])
                self.assertEqual(counts['all', 'train']['contexts'], 2)
                atomic_json(outputs / 'b.json', body)
                with self.assertRaisesRegex(ValueError, 'Execution identity differs'):
                    scan(root, documents, None, identities, lambda: False)
