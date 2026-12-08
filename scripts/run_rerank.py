import argparse

from tqdm import tqdm

from src.config import RUN_DIR, SUBMISSION_DIR
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.rankt5 import MODES, RankT5
from src.runs import evaluate, finish, load_run, log_results, save_run, write_submission
from src.utils import save_json, set_seed

ALPHAS = [round(0.1 * i, 1) for i in range(10)]


def rerank(first, scores, k, alpha):
    out = {}
    for q, ranked in first.items():
        ce_rank = {i: r for r, i in enumerate(sorted(range(k), key=lambda i: -scores[q][i]), start=1)}
        fused = sorted(range(k), key=lambda i: -(alpha / (i + 1) + (1 - alpha) / ce_rank[i]))
        out[q] = [ranked[i] for i in fused] + ranked[k:]
    return out


def compute_scores(ce, docs, split, first, depth, chunk, batch_size):
    queries = ce.tokenize_queries([review_texts(x) for x in split])
    scores = {}
    for s in tqdm(range(0, len(split), chunk), desc="rerank"):
        part = split[s : s + chunk]
        pairs = [(queries[s + j], docs[d]) for j, x in enumerate(part) for d in first[x["query_id"]][:depth]]
        out = ce.score(pairs, batch_size).view(len(part), depth)
        for j, x in enumerate(part):
            scores[x["query_id"]] = out[j].tolist()
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/rankt5-large-ltr2-fid")
    parser.add_argument("--first-stage", default="dense_ltr_tuned")
    parser.add_argument("--name", required=True)
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--ks", default="50,100")
    parser.add_argument("--input-mode", choices=MODES, default="fid")
    parser.add_argument("--review-len", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--test-only-weight", type=float, default=None)
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    catalog_ids = {it["item_id"] for it in catalog}
    _, val = load_split()
    test = load_test()

    ce = RankT5(args.model, max_len=args.max_len, review_len=args.review_len, mode=args.input_mode)
    docs = dict(zip((it["item_id"] for it in catalog), ce.tokenize_docs([product_text(it) for it in catalog])))

    splits = (("val", val), ("test", test))
    if args.val_only:
        splits = splits[:1]
    elif args.test_only_weight is not None:
        splits = splits[1:]
    firsts, all_scores = {}, {}
    for split_name, split in splits:
        firsts[split_name] = load_run(args.first_stage, split_name)
        all_scores[split_name] = compute_scores(ce, docs, split, firsts[split_name], args.depth, args.chunk, args.batch_size)
        save_json(all_scores[split_name], RUN_DIR.parent / "ce_scores" / f"{args.name}.{split_name}.json")

    if args.test_only_weight is not None:
        run = rerank(firsts["test"], all_scores["test"], args.depth, args.test_only_weight)
        save_run(args.name, "test", run)
        path = SUBMISSION_DIR / f"{args.name}.csv"
        write_submission(run, [x["query_id"] for x in test], catalog_ids, path)
        print(f"[{args.name}] test only, depth = {args.depth}, first-stage weight = {args.test_only_weight}, submission: {path}")
        raise SystemExit

    gold = {x["query_id"]: x["item_id"] for x in val}
    grid = {}
    for k in (int(k) for k in args.ks.split(",")):
        for a in ALPHAS:
            grid[k, a] = evaluate(rerank(firsts["val"], all_scores["val"], k, a), gold)["R@10"]
        print(f"[{args.name}] depth {k} val R@10 by first-stage weight: "
              + " ".join(f"{a}:{grid[k, a]:.4f}" for a in ALPHAS))
    k, a = max(grid, key=grid.get)
    print(f"[{args.name}] chosen depth = {k}, first-stage weight = {a}")
    val_run = rerank(firsts["val"], all_scores["val"], k, a)
    if args.val_only:
        save_run(args.name, "val", val_run)
        metrics = evaluate(val_run, gold)
        log_results(args.name, metrics)
        print(f"[{args.name}] val " + " ".join(f"{m}={v:.4f}" for m, v in metrics.items()))
        raise SystemExit
    finish(args.name, val_run, rerank(firsts["test"], all_scores["test"], k, a), val, test, catalog_ids)
