import argparse
import random

import torch
from tqdm import tqdm

from src.config import SEED
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.lit5index import IndexReranker
from src.runs import evaluate, finish, load_run, log_results, save_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--run", default="monot5_ltr2_fid")
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--slots", choices=["random", "fid"], default="random")
    parser.add_argument("--mode", choices=["concat", "fid"], default="concat")
    parser.add_argument("--review-len", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    _, val = load_split()
    items = val if args.split == "val" else load_test()
    if args.limit:
        items = items[: args.limit]
    qids = [x["query_id"] for x in items]
    gold = {x["query_id"]: x["item_id"] for x in items} if args.split == "val" else {}
    base = load_run(args.run, args.split)
    tops = {q: base[q][: args.k] for q in qids}

    model = IndexReranker(args.model, k=args.k, max_len=args.max_len, review_len=args.review_len, mode=args.mode,
                          device=args.device)
    model.model.eval()
    catalog = {it["item_id"]: it for it in load_catalog()}
    need = sorted({i for t in tops.values() for i in t})
    docs = dict(zip(need, model.tokenize_docs([product_text(catalog[i]) for i in need])))
    queries = dict(zip(qids, model.tokenize_queries([review_texts(x) for x in items])))

    rng = random.Random(SEED)
    slots = {q: rng.sample(tops[q], len(tops[q])) if args.slots == "random" else tops[q] for q in qids}
    scores = {}
    with torch.no_grad():
        for s in tqdm(range(0, len(qids), args.batch), desc="lit5-index"):
            part = qids[s : s + args.batch]
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
                logits = model.logits([(queries[q], [docs[i] for i in slots[q]]) for q in part]).float().cpu()
            for q, row in zip(part, logits.tolist()):
                scores[q] = dict(zip(slots[q], row))

    order = {q: sorted(tops[q], key=lambda i: (-scores[q][i], tops[q].index(i))) for q in qids}
    run = {q: order[q] + base[q][args.k :] for q in qids}
    if not gold:
        if not args.limit:
            finish(args.name, load_run(args.name, "val"), run, val, items, set(catalog))
        raise SystemExit
    rank = {q: {i: r for r, i in enumerate(order[q], start=1)} for q in qids}
    print(f"[{args.name}] base R@10 {evaluate(base, gold)['R@10']:.4f}; fusion weight on fid rank -> R@10: " + " ".join(
        f"{w:.1f}:" + "{:.4f}".format(evaluate({q: sorted(tops[q], key=lambda i: -(w / (tops[q].index(i) + 1) + (1 - w) / rank[q][i]))
                                                + base[q][args.k :] for q in gold}, gold)["R@10"])
        for w in [x / 10 for x in range(11)]), flush=True)
    metrics = evaluate(run, gold)
    if not args.limit:
        save_run(args.name, "val", run)
        log_results(args.name, metrics)
    print(f"[{args.name}] val " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
