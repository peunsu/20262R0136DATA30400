import argparse
import random

from tqdm import tqdm

from src.config import SEED
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.listt5 import M, ListT5, tournament
from src.runs import evaluate, finish, load_run, log_results, save_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Soyoung97/ListT5-base")
    parser.add_argument("--run", default="monot5_ltr2_fid")
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--method", choices=["tournament", "borda"], default="tournament")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--mode", choices=["fid", "concat"], default="fid")
    parser.add_argument("--review-len", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    assert args.top % M == 0

    _, val = load_split()
    items = val if args.split == "val" else load_test()
    if args.limit:
        items = items[: args.limit]
    qids = [x["query_id"] for x in items]
    gold = {x["query_id"]: x["item_id"] for x in items} if args.split == "val" else {}
    base = load_run(args.run, args.split)
    tops = {q: base[q][: args.top] for q in qids}

    model = ListT5(args.model, max_len=args.max_len, review_len=args.review_len, mode=args.mode, device=args.device)
    catalog = {it["item_id"]: it for it in load_catalog()}
    need = sorted({i for t in tops.values() for i in t})
    docs = dict(zip(need, model.tokenize_docs([product_text(catalog[i]) for i in need])))
    queries = dict(zip(qids, model.tokenize_queries([review_texts(x) for x in items])))

    hits = {"listt5": 0, "fid": 0, "groups": 0, "calls": 0}

    def run_groups(part):
        orders = model.order([(queries[q], [docs[i] for i in grp]) for q, grp in part])
        hits["calls"] += len(part)
        for (q, grp), order in zip(part, orders):
            if q in gold and gold[q] in grp and len(set(grp)) == M:
                hits["groups"] += 1
                hits["listt5"] += grp[order[-1]] == gold[q]
                hits["fid"] += min(grp, key=tops[q].index) == gold[q]
        return orders

    if args.method == "tournament":
        gens = {q: tournament(args.top, 10) for q in qids}
        pending, final = {}, {}
        for q, g in gens.items():
            pending[q] = next(g)
        bar = tqdm(desc="listt5 calls")
        while pending:
            waiting = list(pending.items())
            pending = {}
            for s in range(0, len(waiting), args.batch):
                part = waiting[s : s + args.batch]
                orders = run_groups([(q, [tops[q][p] for p in idx]) for q, idx in part])
                for (q, _), order in zip(part, orders):
                    try:
                        pending[q] = gens[q].send(order)
                    except StopIteration as stop:
                        final[q] = [tops[q][p] for p in stop.value]
                bar.update(len(part))
        lt_rank = {q: {i: r for r, i in enumerate(final[q], start=1)} for q in qids}
    else:
        rng = random.Random(SEED)
        tasks = []
        for q, top in tops.items():
            for _ in range(args.rounds):
                perm = rng.sample(top, len(top))
                tasks += [(q, perm[s : s + M]) for s in range(0, len(perm), M)]
        points = {q: dict.fromkeys(top, 0) for q, top in tops.items()}
        for s in tqdm(range(0, len(tasks), args.batch), desc="listt5"):
            part = tasks[s : s + args.batch]
            for (q, grp), order in zip(part, run_groups(part)):
                for pos, k in enumerate(order):
                    points[q][grp[k]] += pos
        lt_rank = {q: {i: r for r, i in enumerate(sorted(top, key=lambda i: (-points[q][i], top.index(i))), start=1)}
                   for q, top in tops.items()}

    run = {q: sorted(tops[q], key=lt_rank[q].get) + base[q][args.top :] for q in qids}
    print(f"[{args.name}] {args.split}: {hits['calls'] / len(qids):.1f} calls/query", flush=True)
    if not gold:
        if not args.limit:
            finish(args.name, load_run(args.name, "val"), run, val, items, set(catalog))
        raise SystemExit
    print(f"[{args.name}] groups with gold {hits['groups']}: top-1 in group "
          f"listt5 {hits['listt5'] / hits['groups']:.4f}, fid {hits['fid'] / hits['groups']:.4f}, random {1 / M:.4f}", flush=True)
    print(f"[{args.name}] base R@10 {evaluate(base, gold)['R@10']:.4f}; fusion weight on fid rank -> R@10: " + " ".join(
        f"{w:.1f}:" + "{:.4f}".format(evaluate({q: sorted(tops[q], key=lambda i: -(w / (tops[q].index(i) + 1) + (1 - w) / lt_rank[q][i]))
                                                + base[q][args.top :] for q in gold}, gold)["R@10"])
        for w in [x / 10 for x in range(11)]), flush=True)

    metrics = evaluate(run, gold)
    if not args.limit:
        save_run(args.name, "val", run)
        log_results(args.name, metrics)
    print(f"[{args.name}] val " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
