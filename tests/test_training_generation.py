"""Focused structural checks for training Propositionizer recovery."""

from pathlib import Path
import tempfile
import unittest

from ape_retrieval.encode import atomic_json
from ape_retrieval.supportqa import parse_decomposition, text_hash
from ape_retrieval.training_data.generation_inputs import TEMPLATE, validate_output
from ape_retrieval.training_data.generation import scan


class TokenizerFixture:
    def __call__(self, prompt, *, truncation):
        if truncation:
            raise ValueError('Fixture received a truncation request')
        return {'input_ids': [7, 1]}

    def decode(self, ids, *, skip_special_tokens):
        return '["A proposition."]' if ids[1] == 2 else '['


class TrainingGenerationTests(unittest.TestCase):
    def setUp(self):
        text = 'A context.'
        digest = text_hash(text)
        self.doc = {'document': text, 'context_sha256': digest, 'document_id': 'd:' + digest,
                    'split': 'validation', 'source_occurrences': [{'dataset': 'nq'}]}
        self.tokenizer = TokenizerFixture()
        self.identity = {'propositionizer': {'max_input_tokens': 512, 'max_new_tokens': 3, 'device': 'cpu'},
                         'model_vocab_size': 8, 'eos_token_id': 1, 'decoder_start_token_id': 0}

    def output(self, tokens):
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True)
        parsed = parse_decomposition(raw, 1 in tokens[1:], len(tokens) == 4)
        return {'context_sha256': self.doc['context_sha256'], 'document_id': self.doc['document_id'],
                'spec': self.identity['propositionizer'], 'input_text': TEMPLATE.format(context=self.doc['document']),
                'input_tokens': [7, 1], 'output_token_ids': tokens, 'raw_output': raw,
                'generated_tokens': len(tokens) - 1, 'reference_n_atoms': len(parsed['reference_propositions']),
                'annotation_status': 'automatic_draft', 'output_sha256': text_hash(raw), **parsed}

    def test_valid_output_and_configuration_mismatch(self):
        record = self.output([0, 2, 1])
        validate_output(record, self.doc, self.tokenizer, self.identity)
        record['input_text'] += '\nA question accidentally appended.'
        with self.assertRaisesRegex(ValueError, 'input or configuration'):
            validate_output(record, self.doc, self.tokenizer, self.identity)

    def test_malformed_capped_without_eos_preserved_and_tampering_detected(self):
        record = self.output([0, 3, 3, 3])
        validate_output(record, self.doc, self.tokenizer, self.identity)
        self.assertTrue(record['potentially_incomplete'])
        self.assertTrue(record['token_cap_hit'])
        self.assertFalse(record['eos_reached'])
        self.assertFalse(record['format_valid'])
        record['raw_output'] = '[]'
        with self.assertRaisesRegex(ValueError, 'flags or hash'):
            validate_output(record, self.doc, self.tokenizer, self.identity)

    def test_partial_file_is_not_counted_and_foreign_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            folder = root / 'decompositions'
            folder.mkdir()
            final = folder / (self.doc['context_sha256'] + '.json')
            final.with_suffix('.json.tmp').write_text('{')
            identities = {'cpu': (self.identity, 'execution', False)}
            index, _, partial = scan(root, [self.doc], self.tokenizer, identities, lambda: False)
            self.assertEqual((len(index), partial), (0, 1))
            atomic_json(final, self.output([0, 2, 1]))
            index, counts, partial = scan(root, [self.doc], self.tokenizer, identities, lambda: False)
            self.assertEqual((len(index), counts['nq', 'validation']['contexts'], partial), (1, 1, 0))
            atomic_json(folder / 'foreign.json', self.output([0, 2, 1]))
            with self.assertRaisesRegex(ValueError, 'Unexpected generation'):
                scan(root, [self.doc], self.tokenizer, identities, lambda: False)
