import argparse
import itertools

import numpy as np

from scripts.run_rerank import ALPHAS, rerank
from src.config import RUN_DIR
from src.data import load_catalog, load_split, load_test
from src.runs import evaluate, finish, load_run
from src.utils import load_json, set_seed


def znorm(scores):
    out = {}
    for q, s in scores.items():
        s = np.asarray(s, dtype=np.float64)
        out[q] = (s - s.mean()) / (s.std() or 1.0)
    return out


def combine(normed, weights):
    return {q: sum(w * n[q] for w, n in zip(weights, normed)).tolist() for q in normed[0]}


def simplex(n, step):
    units = round(1 / step)
    for c in itertools.product(range(units + 1), repeat=n - 1):
        if sum(c) <= units:
            yield tuple(round(x * step, 4) for x in (*c, units - sum(c)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True)
    parser.add_argument("--first-stage", default="dense_ltr_tuned")
    parser.add_argument("--name", required=True)
    parser.add_argument("--ks", default="100")
    parser.add_argument("--step", type=float, default=0.1)
    args = parser.parse_args()

    set_seed()
    names = args.scores.split(",")
    catalog_ids = {it["item_id"] for it in load_catalog()}
    _, val = load_split()
    test = load_test()
    gold = {x["query_id"]: x["item_id"] for x in val}

    firsts, normed = {}, {}
    for split in ("val", "test"):
        firsts[split] = load_run(args.first_stage, split)
        normed[split] = [znorm(load_json(RUN_DIR.parent / "ce_scores" / f"{n}.{split}.json")) for n in names]

    grid = {}
    for weights in simplex(len(names), args.step):
        if 0 in weights:
            continue
        scores = combine(normed["val"], weights)
        for k in (int(k) for k in args.ks.split(",")):
            for a in ALPHAS:
                grid[weights, k, a] = evaluate(rerank(firsts["val"], scores, k, a), gold)["R@10"]
        best = max((v, a) for (w, _, a), v in grid.items() if w == weights)
        print(f"[{args.name}] weights {dict(zip(names, weights))} best val R@10 {best[0]:.4f} (first-stage weight {best[1]})")
    weights, k, a = max(grid, key=grid.get)
    print(f"[{args.name}] chosen weights = {dict(zip(names, weights))}, depth = {k}, first-stage weight = {a}")
    finish(
        args.name,
        rerank(firsts["val"], combine(normed["val"], weights), k, a),
        rerank(firsts["test"], combine(normed["test"], weights), k, a),
        val,
        test,
        catalog_ids,
    )
