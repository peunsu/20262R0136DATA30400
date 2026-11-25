import argparse

from tqdm import tqdm

from src.config import RUN_DIR
from src.cross import load_reranker
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.runs import evaluate, finish, load_run
from src.utils import load_json, save_json, set_seed

ALPHAS = [round(0.1 * i, 1) for i in range(10)]


def rerank(first, scores, k, alpha):
    out = {}
    for q, ranked in first.items():
        ce_rank = {i: r for r, i in enumerate(sorted(range(k), key=lambda i: -scores[q][i]), start=1)}
        fused = sorted(range(k), key=lambda i: -(alpha / (i + 1) + (1 - alpha) / ce_rank[i]))
        out[q] = [ranked[i] for i in fused] + ranked[k:]
    return out


def compute_scores(ce, docs, split, first, depth, chunk):
    queries = ce.tokenize_queries([review_texts(x) for x in split])
    scores = {}
    for s in tqdm(range(0, len(split), chunk), desc="rerank"):
        part = split[s : s + chunk]
        pairs = [(queries[s + j], docs[d]) for j, x in enumerate(part) for d in first[x["query_id"]][:depth]]
        out = ce.score(pairs).view(len(part), depth)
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
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--scores-from", default=None)
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    catalog_ids = {it["item_id"] for it in catalog}
    _, val = load_split()
    test = load_test()

    if args.scores_from is None:
        ce = load_reranker(args.model, review_len=args.review_len)
        docs = dict(zip((it["item_id"] for it in catalog), ce.tokenize_docs([product_text(it) for it in catalog])))

    firsts, all_scores = {}, {}
    for split_name, split in (("val", val), ("test", test)):
        firsts[split_name] = load_run(args.first_stage, split_name)
        if args.scores_from:
            all_scores[split_name] = load_json(RUN_DIR.parent / "ce_scores" / f"{args.scores_from}.{split_name}.json")
        else:
            all_scores[split_name] = compute_scores(ce, docs, split, firsts[split_name], args.depth, args.chunk)
            save_json(all_scores[split_name], RUN_DIR.parent / "ce_scores" / f"{args.name}.{split_name}.json")

    gold = {x["query_id"]: x["item_id"] for x in val}
    grid = {}
    for k in (int(k) for k in args.ks.split(",")):
        for a in ALPHAS:
            grid[k, a] = evaluate(rerank(firsts["val"], all_scores["val"], k, a), gold)["R@10"]
        print(f"[{args.name}] depth {k} val R@10 by first-stage weight: "
              + " ".join(f"{a}:{grid[k, a]:.4f}" for a in ALPHAS))
    k, a = max(grid, key=grid.get)
    print(f"[{args.name}] chosen depth = {k}, first-stage weight = {a}")
    finish(
        args.name,
        rerank(firsts["val"], all_scores["val"], k, a),
        rerank(firsts["test"], all_scores["test"], k, a),
        val,
        test,
        catalog_ids,
    )
