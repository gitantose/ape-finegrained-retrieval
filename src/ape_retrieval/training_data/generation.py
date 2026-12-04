"""Prepare, run or verify a question-blind training generation."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import time

import torch

from ape_retrieval.benchmarks.data import json_lines
from ape_retrieval.benchmarks.runtime import run_context
from ape_retrieval.encode import atomic_json
from ape_retrieval.model import configure_reference
from ape_retrieval.propsearch import sha256
from ape_retrieval.run_layout import receipt_hashes
from ape_retrieval.supportqa import write_rows
from ape_retrieval.training_data import SETTINGS, SETTINGS_PATH
from ape_retrieval.training_data.decoding import decode, device_snapshot, load_model
from ape_retrieval.training_data.generation_inputs import (
    acquire_model, check_input_lengths, generation_inputs, population, split_inputs, validate_output,
)
from ape_retrieval.training_data.split import read_json
from ape_retrieval.training_data.split_verify import require


def inputs(split_path):
    manifest, verified, hashes = split_inputs(split_path)
    documents = population(split_path, manifest, verified, hashes)
    counts = {source: {split: table[split] for split in ('train', 'validation')}
              for source, table in manifest['counts'].items()}
    return documents, counts, hashes


def prepare(output, split_path, device):
    require(not output.exists(), 'Choose a new generation output directory')
    documents, counts, hashes = inputs(split_path)
    config, tokenizer, identity = generation_inputs(device)
    lengths = check_input_lengths(documents, tokenizer, identity['propositionizer'])
    require(lengths['over_limit'] == 0, 'A frozen context exceeds the input limit')
    output.mkdir(parents=True)
    write_rows(output / 'documents.jsonl', documents)
    atomic_json(output / 'preflight.json', {'status': 'passed', 'split_path': str(split_path),
                'input_sha256': hashes, 'documents_sha256': sha256(output / 'documents.jsonl'),
                'generation_identity': identity, 'counts': counts, 'input_lengths': lengths})
    print(json.dumps({'counts': counts, 'input_lengths': lengths}), flush=True)


def read_preflight(output, default_split):
    preflight = read_json(output / 'preflight.json')
    require(preflight['status'] == 'passed', 'Generation preflight did not pass')
    split_path = Path(preflight.get('split_path', default_split))
    documents, counts, hashes = inputs(split_path)
    require(hashes == receipt_hashes(preflight['input_sha256']) and counts == preflight['counts']
            and sha256(output / 'documents.jsonl') == preflight['documents_sha256']
            and list(json_lines(output / 'documents.jsonl')) == documents, 'Frozen generation inputs or links changed')
    frozen = preflight['generation_identity']
    config, tokenizer, identity = generation_inputs(frozen['propositionizer']['device'], archived='split_path' not in preflight)
    require(all(frozen.get(key) == value for key, value in identity.items()), 'Generation configuration changed')
    return preflight, config, tokenizer, documents


def scan(output, documents, tokenizer, identities, guard):
    allowed = {doc['context_sha256']: doc for doc in documents}
    rows, counts, temporary = [], defaultdict(Counter), 0
    for path in sorted((output / 'decompositions').iterdir()):
        require(path.is_file() and not path.is_symlink(), f'Unexpected generation entry: {path}')
        if path.name.endswith('.json.tmp') and path.name.removesuffix('.json.tmp') in allowed:
            temporary += 1
            continue
        require(path.suffix == '.json' and path.stem in allowed, f'Unexpected generation: {path}')
        if len(rows) % 512 == 0 and guard():
            raise InterruptedError('Stopped during saved-output verification')
        saved = read_json(path)
        device = saved['spec']['device']
        require(device in identities, f'Unexpected execution device: {path}')
        identity, execution_sha, recorded_key = identities[device]
        if recorded_key:
            require(saved.get('execution_config_sha256') == execution_sha, f'Execution identity differs: {path}')
        doc = allowed[path.stem]
        validate_output(saved, doc, tokenizer, identity)
        rows.append({'context_sha256': path.stem, 'device': device, 'execution_config_sha256': execution_sha,
                     'raw_output_sha256': saved['output_sha256'], 'generation_file_sha256': sha256(path)})
        for source in sorted({'all'} | {src['dataset'] for src in doc['source_occurrences']}):
            counts[source, doc['split']].update({
                'contexts': 1, 'cpu': int(device == 'cpu'), 'cuda': int(device != 'cpu'),
                'malformed': int(not saved['format_valid']), 'capped': int(saved['token_cap_hit']),
                'missing_eos': int(not saved['eos_reached']), 'potentially_incomplete': int(saved['potentially_incomplete']),
                'missing_eos_below_cap': int(not saved['eos_reached'] and not saved['token_cap_hit']),
            })
    return rows, counts, temporary


def verify(output, documents, tokenizer, identities, preflight, guard, historical=False):
    index, counts, temporary = scan(output, documents, tokenizer, identities, guard)
    require(len(index) == len(documents), f'Expected {len(documents)} generations, found {len(index)}')
    summary = {}
    for source, splits in preflight['counts'].items():
        summary[source] = {}
        for split, expected in splits.items():
            actual = counts[source, split]
            require(actual['contexts'] == expected['raw_contexts'], f'{source}/{split} verification count mismatch')
            summary[source][split] = {**actual, 'retained_queries': expected['rows']}
    receipt = output / 'verification.json'
    index_path = output / 'generation-index.jsonl'
    if receipt.exists():
        saved = read_json(receipt)
        require(saved['status'] == 'passed' and saved['generation_index_sha256'] == sha256(index_path)
                and list(json_lines(index_path)) == index and summary == saved['counts']
                and temporary == saved['partial_temporary_files_ignored'], 'Saved generation hashes or counts differ')
    else:
        require(not historical, 'Original generation verification receipt is required')
        write_rows(index_path, index)
        atomic_json(receipt, {'status': 'passed', 'counts': summary, 'unique_contexts_verified': len(index),
                            'preflight_sha256': sha256(output / 'preflight.json'),
                            'generation_index_sha256': sha256(index_path),
                            'partial_temporary_files_ignored': temporary})
    print(f'Verified {len(index):,} generations and their split and source links', flush=True)


def archived_identities(output, preflight):
    receipt_path = output / 'verification.json'
    require(sha256(receipt_path) == SETTINGS['frozen_sha256'][SETTINGS['generation_output'] + '/verification.json'],
            'Historical generation receipt differs')
    receipt = read_json(receipt_path)
    cuda = output / 'cuda-execution.json'
    require(receipt['preflight_sha256'] == sha256(output / 'preflight.json')
            and receipt['cuda_execution_sha256'] == sha256(cuda)
            and receipt['context_and_query_links_sha256'] == preflight['documents_sha256']
            and receipt['training_split_manifest_sha256'] == receipt_hashes(preflight['input_sha256'])[
                SETTINGS['split_output'] + '/manifest.jsonl'], 'Historical generation provenance differs')
    return {'cpu': (preflight['generation_identity'], receipt['preflight_sha256'], False),
            'cuda:0': (read_json(cuda)['generation_identity'], receipt['cuda_execution_sha256'], True)}


def run(output, documents, tokenizer, preflight, config):
    require('split_path' in preflight, 'Archived generations are read-only')
    identity = preflight['generation_identity']
    name = identity['propositionizer']['device']
    device = configure_reference(read_json(Path(config['reference'])), name)
    hardware = device_snapshot(device) if name != 'cpu' else {}
    policy_path = Path(SETTINGS['cuda_policy'])
    policy = read_json(policy_path)
    if name != 'cpu':
        require(torch.cuda.get_per_process_memory_fraction(device) == 1.0, 'CUDA allocator fraction differs')
    execution = output / 'execution.json'
    current = {'identity': identity, 'preflight_sha256': sha256(output / 'preflight.json'),
               'policy_sha256': sha256(policy_path), 'settings_sha256': sha256(SETTINGS_PATH),
               'implementation_sha256': {path.name: sha256(path) for path in
                                         sorted(Path(__file__).parent.glob('*.py'))},
               'hardware': {key: value for key, value in hardware.items()
                            if key in ('name', 'uuid', 'driver', 'cuda_runtime', 'cuda_visible_total_bytes')}}
    if execution.exists():
        require(read_json(execution) == current, 'Restart execution identity differs')
    else:
        atomic_json(execution, current)
    execution_sha = sha256(execution)
    identities = {name: (identity, execution_sha, True)}
    guarded = {'runs_dir': str(output), 'storage_roots': [str(output)],
               'exclusive_allocated_storage': True, 'execution_sha256': execution_sha,
               'limits': {'host_memory_bytes': policy['host_memory_bytes'], 'storage_bytes': policy['storage_bytes'],
                          'minimum_free_disk_bytes': policy['minimum_free_disk_bytes'],
                          'cuda_allocated_bytes': hardware.get('cuda_visible_total_bytes', 0)}}
    destination = output / 'decompositions'
    destination.mkdir(exist_ok=True)
    with run_context(output, guarded, None, until_complete=True) as guard:
        index, _, _ = scan(output, documents, tokenizer, identities, guard)
        saved = {row['context_sha256'] for row in index}
        pending = [doc for doc in documents if doc['context_sha256'] not in saved]
        atomic_json(output / 'execution-device.json', hardware)
        if pending:
            model = load_model(identity, device)
            guard(True)
            start, last = time.monotonic(), 0
            for completed, doc in enumerate(pending, 1):
                row = decode(model, tokenizer, doc, identity, device, guard)
                atomic_json(destination / (doc['context_sha256'] + '.json'),
                            {**row, 'execution_config_sha256': execution_sha})
                now = time.monotonic()
                if now - last >= 45 or completed == len(pending) or row['potentially_incomplete']:
                    rate = completed / (now - start)
                    print(json.dumps({'decomposed_contexts': len(saved) + completed, 'total': len(documents),
                                      'device': name, 'contexts_per_hour': round(3600 * rate, 1)}), flush=True)
                    last = now
        verify(output, documents, tokenizer, identities, preflight, guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('acquire-model', 'prepare', 'run', 'verify'))
    parser.add_argument('--output', type=Path, default=Path(SETTINGS['generation_output']))
    parser.add_argument('--split', type=Path, default=Path(SETTINGS['split_output']))
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    args = parser.parse_args()
    if args.action == 'acquire-model':
        acquire_model()
    elif args.action == 'prepare':
        prepare(args.output, args.split, args.device)
    else:
        if args.action == 'verify':
            preflight, _, tokenizer, documents = read_preflight(args.output, args.split)
            historical = 'split_path' not in preflight
            if historical:
                identities = archived_identities(args.output, preflight)
            else:
                execution = args.output / 'execution.json'
                identity = preflight['generation_identity']
                require(read_json(execution)['identity'] == identity
                        and read_json(args.output / 'verification.json')['preflight_sha256'] ==
                        sha256(args.output / 'preflight.json'), 'Execution or preflight differs')
                identities = {identity['propositionizer']['device']: (identity, sha256(execution), True)}
            verify(args.output, documents, tokenizer, identities, preflight, lambda: False, historical)
        else:
            with (args.output / 'control.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                preflight, config, tokenizer, documents = read_preflight(args.output, args.split)
                run(args.output, documents, tokenizer, preflight, config)


if __name__ == '__main__':
    main()
