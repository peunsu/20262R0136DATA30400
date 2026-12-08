import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import RUN_DIR, SUBMISSION_DIR
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.runs import evaluate, finish, load_run, save_run, write_submission
from src.utils import load_json, set_seed
from scripts.run_rerank import ALPHAS, rerank

MEMORY = RUN_DIR.parent / "memory"
LEVELS = (2, 3, 4)
LAMBDAS = (0.25, 0.5, 1.0, 1.5, 2.0)


def review_embeddings(tag, model, splits, device):
    path = MEMORY / f"reviews_{tag}.pt"
    if path.exists():
        return torch.load(path)
    from src.dense import Encoder

    enc = Encoder(model, device=device)
    out = {}
    for name, split in splits.items():
        flat = [t for x in split for t in review_texts(x)]
        out[name] = F.normalize(enc.encode(flat, desc=name).view(len(split), 5, -1), dim=-1).half().cpu()
    MEMORY.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def catalog_embeddings(tag, model, catalog, device):
    path = MEMORY / f"catalog_{tag}.pt"
    if not path.exists():
        from src.dense import Encoder

        docs = Encoder(model, device=device).encode([product_text(it) for it in catalog], desc="products")
        MEMORY.mkdir(parents=True, exist_ok=True)
        torch.save(docs.half().cpu(), path)
    return F.normalize(torch.load(path).float(), dim=-1)


def fit(X, y, n_classes, epochs=3, scale=20.0):
    model = nn.Linear(X.shape[1], n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for s in range(0, len(X), 512):
            b = perm[s : s + 512]
            loss = F.cross_entropy(model(X[b] * scale), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return lambda Z: F.log_softmax(model(Z * scale), -1).detach()


def same_category(labelled, q_feats, item_feats, paths, levels):
    cid = {p: i for i, p in enumerate(paths)}
    y = torch.tensor([cid[x["category_path"]] for x in labelled])
    rows = torch.tensor([INDEX[x["item_id"]] for x in labelled])
    p_query = F.softmax(sum(fit(X, y, len(paths))(Z) for X, Z in q_feats) / len(q_feats), -1)
    p_item = F.softmax(fit(item_feats[rows], y, len(paths))(item_feats), -1)
    p_item[rows] = F.one_hot(y, len(paths)).float()
    out = {}
    for L in levels:
        keys = sorted({" > ".join(p.split(" > ")[:L]) for p in paths})
        kid = {k: i for i, k in enumerate(keys)}
        M = torch.zeros(len(paths), len(keys))
        for i, p in enumerate(paths):
            M[i, kid[" > ".join(p.split(" > ")[:L])]] = 1
        out[L] = (p_query @ M, p_item @ M)
    return out


def fused_scores(first, ce, probs, qids, depth, lam):
    p_query, p_item = probs
    out = {}
    for n, q in enumerate(qids):
        cand = torch.tensor([INDEX[i] for i in first[q][:depth]])
        same = p_item[cand] @ p_query[n]
        out[q] = (torch.tensor(ce[q][:depth]) + lam * torch.log(same + 1e-4)).tolist()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="rankt5_ltr2_fid")
    parser.add_argument("--first-stage", default="dense_ltr_tuned")
    parser.add_argument("--name", default="rankt5_ltr2_fid_cat")
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--query-models", default="contriever-ltr-tuned=models/contriever-ltr-tuned,contriever-msmarco=facebook/contriever-msmarco")
    parser.add_argument("--item-model", default="contriever-ltr-tuned=models/contriever-ltr-tuned")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fixed", default="")
    args = parser.parse_args()

    set_seed()
    torch.set_num_threads(16)
    catalog = load_catalog()
    catalog_ids = {it["item_id"] for it in catalog}
    INDEX = {it["item_id"]: n for n, it in enumerate(catalog)}
    train, val = load_split()
    test = load_test()
    paths = sorted({x["category_path"] for x in train + val})

    qmem = []
    for spec in args.query_models.split(","):
        tag, model = spec.split("=")
        m = review_embeddings(tag, model, {"train": train, "val": val, "test": test}, args.device)
        qmem.append({k: F.normalize(v.float().mean(1), dim=-1) for k, v in m.items()})
    tag, model = args.item_model.split("=")
    items = catalog_embeddings(tag, model, catalog, args.device)

    if args.fixed:
        L, lam, a = args.fixed.split(",")
        L, lam, a = int(L), float(lam), float(a)
    else:
        val_probs = same_category(train, [(m["train"], m["val"]) for m in qmem], items, paths, LEVELS)
        first_val = load_run(args.first_stage, "val")
        ce_val = load_json(RUN_DIR.parent / "ce_scores" / f"{args.scores}.val.json")
        gold = {x["query_id"]: x["item_id"] for x in val}
        qids = [x["query_id"] for x in val]
        grid = {(0, 0.0, a): evaluate(rerank(first_val, ce_val, args.depth, a), gold)["R@10"] for a in ALPHAS}
        for L in LEVELS:
            for lam in LAMBDAS:
                scores = fused_scores(first_val, ce_val, val_probs[L], qids, args.depth, lam)
                for a in ALPHAS:
                    grid[L, lam, a] = evaluate(rerank(first_val, scores, args.depth, a), gold)["R@10"]
                print(f"[{args.name}] L{L} lambda {lam} val R@10 by first-stage weight: "
                      + " ".join(f"{a}:{grid[L, lam, a]:.4f}" for a in ALPHAS), flush=True)
        L, lam, a = max(grid, key=grid.get)
        print(f"[{args.name}] chosen level L{L}, lambda = {lam}, first-stage weight = {a}")

    test_probs = same_category(train + val, [(torch.cat([m["train"], m["val"]]), m["test"]) for m in qmem], items, paths, (L,)) if L else None
    first_test = load_run(args.first_stage, "test")
    ce_test = load_json(RUN_DIR.parent / "ce_scores" / f"{args.scores}.test.json")
    test_scores = fused_scores(first_test, ce_test, test_probs[L], [x["query_id"] for x in test], args.depth, lam) if L else ce_test
    test_run = rerank(first_test, test_scores, args.depth, a)
    if args.fixed:
        save_run(args.name, "test", test_run)
        path = SUBMISSION_DIR / f"{args.name}.csv"
        write_submission(test_run, [x["query_id"] for x in test], catalog_ids, path)
        print(f"[{args.name}] test only, level L{L}, lambda = {lam}, first-stage weight = {a}, submission: {path}")
    else:
        val_scores = fused_scores(first_val, ce_val, val_probs[L], qids, args.depth, lam) if L else ce_val
        finish(args.name, rerank(first_val, val_scores, args.depth, a), test_run, val, test, catalog_ids)
