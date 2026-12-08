import argparse
import math

from tqdm import tqdm

from src.config import RUN_DIR
from src.cross import load_reranker
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.config import SUBMISSION_DIR
from src.runs import evaluate, finish, load_run, log_results, save_run, write_submission
from src.utils import load_json, save_json, set_seed

ALPHAS = [round(0.1 * i, 1) for i in range(10)]
AGGREGATES = {
    "mean": lambda s: sum(s) / len(s),
    "max": max,
    "lse": lambda s: max(s) + math.log(sum(math.exp(v - max(s)) for v in s)),
}


def rerank(first, scores, k, alpha):
    out = {}
    for q, ranked in first.items():
        ce_rank = {i: r for r, i in enumerate(sorted(range(k), key=lambda i: -scores[q][i]), start=1)}
        fused = sorted(range(k), key=lambda i: -(alpha / (i + 1) + (1 - alpha) / ce_rank[i]))
        out[q] = [ranked[i] for i in fused] + ranked[k:]
    return out


def compute_scores(ce, docs, split, first, depth, chunk, start=0):
    queries = ce.tokenize_queries([review_texts(x) for x in split])
    scores = {}
    for s in tqdm(range(0, len(split), chunk), desc="rerank"):
        part = split[s : s + chunk]
        pairs = [(queries[s + j], docs[d]) for j, x in enumerate(part) for d in first[x["query_id"]][start:depth]]
        out = ce.score(pairs)
        out = out.view(len(part), depth - start, *out.shape[1:])
        for j, x in enumerate(part):
            scores[x["query_id"]] = out[j].tolist()
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--first-stage", default="dense_ltr_hn")
    parser.add_argument("--name", required=True)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--ks", default="20,50,100")
    parser.add_argument("--review-len", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--input-mode", default="concat")
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--scores-from", default=None)
    parser.add_argument("--extend-scores", default=None)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--test-only-weight", type=float, default=None)
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    catalog_ids = {it["item_id"] for it in catalog}
    _, val = load_split()
    test = load_test()

    if args.scores_from is None:
        mode = {"mode": args.input_mode} if args.input_mode != "concat" else {}
        ce = load_reranker(args.model, max_len=args.max_len, review_len=args.review_len, **mode)
        docs = dict(zip((it["item_id"] for it in catalog), ce.tokenize_docs([product_text(it) for it in catalog])))

    firsts, all_scores = {}, {}
    splits = (("val", val), ("test", test))
    if args.val_only:
        splits = splits[:1]
    elif args.test_only_weight is not None:
        splits = splits[1:]
    for split_name, split in splits:
        firsts[split_name] = load_run(args.first_stage, split_name)
        if args.scores_from:
            all_scores[split_name] = load_json(RUN_DIR.parent / "ce_scores" / f"{args.scores_from}.{split_name}.json")
        else:
            prev_path = RUN_DIR.parent / "ce_scores" / f"{args.extend_scores}.{split_name}.json"
            prev = load_json(prev_path) if args.extend_scores and prev_path.exists() else {}
            start = min(map(len, prev.values())) if prev else 0
            if start >= args.depth:
                new = {q: [] for q in prev}
            else:
                new = compute_scores(ce, docs, split, firsts[split_name], args.depth, args.chunk, start)
            all_scores[split_name] = {q: prev.get(q, [])[:start] + v for q, v in new.items()}
            save_json(all_scores[split_name], RUN_DIR.parent / "ce_scores" / f"{args.name}.{split_name}.json")

    if args.test_only_weight is not None:
        run = rerank(firsts["test"], all_scores["test"], args.depth, args.test_only_weight)
        save_run(args.name, "test", run)
        path = SUBMISSION_DIR / f"{args.name}.csv"
        write_submission(run, [x["query_id"] for x in test], catalog_ids, path)
        print(f"[{args.name}] test only, depth = {args.depth}, first-stage weight = {args.test_only_weight}, submission: {path}")
        raise SystemExit
    raw = isinstance(next(iter(all_scores["val"].values()))[0], list)
    aggregated = {}
    for agg, f in AGGREGATES.items() if raw else (("", None),):
        aggregated[agg] = {sp: {q: [f(x) for x in v] for q, v in s.items()} if f else s for sp, s in all_scores.items()}

    gold = {x["query_id"]: x["item_id"] for x in val}
    grid = {}
    for agg, scores in aggregated.items():
        for k in (int(k) for k in args.ks.split(",")):
            for a in ALPHAS:
                grid[agg, k, a] = evaluate(rerank(firsts["val"], scores["val"], k, a), gold)["R@10"]
            print(f"[{args.name}] {agg + ' ' if agg else ''}depth {k} val R@10 by first-stage weight: "
                  + " ".join(f"{a}:{grid[agg, k, a]:.4f}" for a in ALPHAS))
    agg, k, a = max(grid, key=grid.get)
    all_scores = aggregated[agg]
    print(f"[{args.name}] chosen {'aggregate = ' + agg + ', ' if agg else ''}depth = {k}, first-stage weight = {a}")
    if args.val_only:
        run = rerank(firsts["val"], all_scores["val"], k, a)
        save_run(args.name, "val", run)
        metrics = evaluate(run, gold)
        log_results(args.name, metrics)
        print(f"[{args.name}] val " + " ".join(f"{m}={v:.4f}" for m, v in metrics.items()))
        raise SystemExit
    finish(
        args.name,
        rerank(firsts["val"], all_scores["val"], k, a),
        rerank(firsts["test"], all_scores["test"], k, a),
        val,
        test,
        catalog_ids,
    )
