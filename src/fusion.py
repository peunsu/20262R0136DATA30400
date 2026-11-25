from collections import defaultdict


def weighted_rrf(run_a, run_b, alpha, depth):
    fused = {}
    for q in run_a:
        scores = defaultdict(float)
        for rank, pid in enumerate(run_a[q], start=1):
            scores[pid] += alpha / rank
        for rank, pid in enumerate(run_b[q], start=1):
            scores[pid] += (1 - alpha) / rank
        fused[q] = sorted(scores, key=scores.get, reverse=True)[:depth]
    return fused
