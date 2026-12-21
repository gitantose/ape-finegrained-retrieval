"""Query-independent teacher-space matching and sufficient-set metrics."""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def assignment(similarity):
    """Use SciPy optimal assignment, with exact lexicographic optimum tie resolution.

    A constrained sequence of library solves fixes the first feasible optimal
    pair; no custom Hungarian solver, epsilon or query-dependent positives.
    """
    similarity = np.asarray(similarity, dtype=np.float64)
    if similarity.ndim != 2 or not np.isfinite(similarity).all():
        raise ValueError('Expected finite reference-by-slot cosine matrix')
    nrows, ncols = similarity.shape
    size = min(nrows, ncols)
    if not size:
        return []
    rows, cols = linear_sum_assignment(similarity, maximize=True)
    target = math.fsum(similarity[rows, cols].tolist())
    fixed, available = [], list(range(ncols))
    start = 0
    while len(fixed) < size:
        remaining = size - len(fixed) - 1
        found = False
        for row in range(start, nrows):
            for col in available:
                later_rows = list(range(row + 1, nrows))
                later_cols = [c for c in available if c != col]
                if min(len(later_rows), len(later_cols)) < remaining:
                    continue
                rest = []
                if remaining:
                    sub = similarity[np.ix_(later_rows, later_cols)]
                    ri, ci = linear_sum_assignment(sub, maximize=True)
                    rest = sub[ri, ci].tolist()
                total = math.fsum([similarity[r, c] for r, c in fixed] + [similarity[row, col]] + rest)
                if total == target:
                    fixed.append((row, col))
                    available.remove(col)
                    start = row + 1
                    found = True
                    break
            if found:
                break
        if not found:
            raise ValueError('Exact assignment tie resolution failed; no approximate fallback')
    return fixed


def support_metrics(sufficient_sets, mapping, ranked_slots, ks=(1, 3, 5), *, success_ks=None):
    positions = {slot: i + 1 for i, slot in enumerate(ranked_slots)}
    alternatives = []
    for support in sufficient_sets:
        if not support or len(set(support)) != len(support):
            raise ValueError('Support sets must be nonempty unique proposition IDs')
        ranks = [positions[mapping[p]] if p in mapping else None for p in support]
        present = [r for r in ranks if r is not None]
        metrics = {'mapped_support_coverage': len(present) / len(support),
                   'first_support_reciprocal_rank': 1 / min(present) if present else 0,
                   'completion_rank': max(present) if len(present) == len(support) else None}
        for k in ks:
            metrics[f'Recall@{k}'] = sum(r is not None and r <= k for r in ranks) / len(support)
        for k in ks if success_ks is None else success_ks:
            metrics[f'all_required_Success@{k}'] = float(all(r is not None and r <= k for r in ranks))
        alternatives.append({'support_ids': support, 'ranks': ranks, 'metrics': metrics})
    if not alternatives:
        return None
    best = {key: max(a['metrics'][key] for a in alternatives)
            for key in alternatives[0]['metrics'] if key != 'completion_rank'}
    complete = [a['metrics']['completion_rank'] for a in alternatives if a['metrics']['completion_rank'] is not None]
    best['completion_rank'] = min(complete) if complete else None
    return {'alternatives': alternatives, 'best_sufficient_set_per_metric': best}
