"""Check saved ranking results against their receipts without running models."""

import argparse
from itertools import chain
import hashlib
import json
import math
from pathlib import Path

from ape_retrieval.benchmarks.data import json_lines, processed_location
from ape_retrieval.benchmarks.metrics import aggregate_splits
from ape_retrieval.propsearch import sha256
from ape_retrieval.run_layout import receipt_path
from ape_retrieval.supportqa import annotation_hash_matches, dataset_path
from ape_retrieval.supportqa.bge import support_metrics_from_ranks


def read(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if not path.exists():
        raise FileNotFoundError(f'Missing saved artifact: {path}. Restore its cache from the Drive bundle if archived.')
    if sha256(path) != expected:
        raise ValueError(f'Checksum differs: {path}')


def metric_match(current, previous):
    if isinstance(previous, dict):
        return current.keys() == previous.keys() and all(metric_match(current[k], v) for k, v in previous.items())
    return math.isclose(current, previous, abs_tol=1e-14, rel_tol=0) if isinstance(previous, float) else current == previous


def verify_ranks(folder, cutoffs, expected=None, *, checksums_only=False):
    progress = read(folder / 'progress.json')
    if progress['status'].lower() not in ('complete', 'completed'):
        raise ValueError(f'Incomplete saved rankings: {folder}')
    path = folder / 'metrics.json'
    checked(path, progress['metrics_sha256'])
    if expected is not None:
        checked(path, expected)
    saved = read(path)['by_split']
    rules = tuple(next(iter(saved.values())))
    rank_files = []
    for block in progress['blocks']:
        rank_file = folder / block['file']
        checked(rank_file, block['sha256'])
        rank_files.append(rank_file)
    if checksums_only:
        return
    calculated = aggregate_splits(chain.from_iterable(json_lines(path) for path in rank_files), rules, cutoffs)
    if not metric_match(calculated, saved):
        raise ValueError(f'Saved metrics do not recompute: {folder}')


def verify_human(path):
    audit = read(path)
    for name, expected in audit['input_sha256'].items():
        origin = Path(name)
        if origin.is_absolute():
            # Historical receipts used an absolute path for the completion script.
            origin = Path('runs/supportqa-human-v1/final-audit') / origin.name
        if origin == Path('runs/supportqa-human-v1/primary/evaluation/position.json'):
            # Navigation updates the cursor independently of the judgments and predictions.
            continue
        origin = receipt_path(origin)
        if origin.name == 'annotations.jsonl' and annotation_hash_matches(origin, expected):
            continue
        checked(origin, expected)
    checked(path.with_name('new-predictions.json'), audit['new_predictions_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--human-audit', type=Path, help='Also verify the held-out human audit input and prediction hashes')
    parser.add_argument('--checksums-only', action='store_true', help='Check saved ranking and prediction bytes without recomputing metrics')
    args = parser.parse_args()
    benchmark = read(Path('configs/benchmarks.json'))
    bge = read(Path('configs/bge.json'))
    suite = Path(benchmark['runs_dir'])
    support = Path(bge['supportqa_run'])
    bge_output = Path(bge['runs_dir'])
    original = read(receipt_path(suite / 'closure-verification.json'))
    compatibility = read(receipt_path(suite / 'layout-compatibility.json'))
    reference = read(Path(benchmark['reference']))
    for name in benchmark['datasets']:
        record = original['benchmarks'][name]
        processed, _ = processed_location(benchmark, name)
        saved = compatibility['completed_encodings'][name]['identity']
        if saved['reference'] != reference or saved['processed_manifest_sha256'] != sha256(processed / 'manifest.json'):
            raise ValueError(f'Frozen APE inputs differ: {name}')
        key = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
        verify_ranks(receipt_path(suite / name / key / 'retrieval'), benchmark['ks'], record['metrics_sha256'], checksums_only=args.checksums_only)
        for root, method in ((support, 'simcse'), (support, 'contriever'), (bge_output, 'bge')):
            verify_ranks(receipt_path(root / 'retrieval' / method / name), benchmark['ks'], checksums_only=args.checksums_only)
    checked(receipt_path(support / 'support/metrics.json'), read(receipt_path(support / 'verification.json'))['metrics_sha256'])
    checked(receipt_path(bge_output / 'results.json'), read(receipt_path(bge_output / 'verification.json'))['results_sha256'])
    if args.checksums_only:
        for former in (support / 'support/metrics.json', bge_output / 'support/metrics.json'):
            metrics = read(receipt_path(former))
            annotations = dataset_path(receipt_path(support)) / 'annotations.jsonl'
            if not annotation_hash_matches(annotations, metrics['input_annotations_sha256']):
                raise ValueError('Frozen SupportQA annotation checksum differs')
            for prediction in metrics['predictions'].values():
                checked(receipt_path(prediction['file']), prediction['sha256'])
    else:
        support_results = support_metrics_from_ranks(bge, bge_output, bge['retrieval']['ks'])
        if support_results != read(receipt_path(bge_output / 'results.json'))['within_context_support']:
            raise ValueError('BGE support metric record differs')
    if args.human_audit:
        verify_human(args.human_audit)
    print(('Verified twelve saved document ranking sets and SupportQA prediction checksums' if args.checksums_only else
           'Verified twelve saved document rankings, SupportQA prediction coverage and BGE support aggregates')
          + (', and human-audit scientific input and prediction checksums' if args.human_audit else ''))


if __name__ == '__main__':
    main()
