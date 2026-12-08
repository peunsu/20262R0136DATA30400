import argparse

import numpy as np

from src.bm25 import BM25, tokenize_all
from src.config import RUN_DIR
from src.data import load_catalog, load_split, load_synth, product_text, review_texts
from src.dense import Encoder, search
from src.utils import save_json, set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["dense", "bm25", "random"], default="dense")
    parser.add_argument("--model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--similarity", choices=["dot", "cos"], default="cos")
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--synth", default=None)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    catalog_ids = [it["item_id"] for it in catalog]
    train, val = load_split()
    if args.full:
        train = train + val
    if args.synth:
        train += load_synth(args.synth)

    if args.method == "random":
        top = [np.random.choice(len(catalog_ids), args.depth + 1, replace=False) for _ in train]
    elif args.method == "bm25":
        bm25 = BM25(tokenize_all([product_text(it) for it in catalog]))
        top = bm25.search(tokenize_all(["\n".join(review_texts(x)) for x in train]), args.depth + 1)
    else:
        encoder = Encoder(args.model)
        docs = encoder.encode([product_text(it) for it in catalog], desc="products")
        queries = encoder.encode_groups([review_texts(x) for x in train], desc="train reviews")
        top = search(queries, docs, args.depth + 1, args.similarity)

    negatives, gold_ranks = {}, []
    for x, row in zip(train, top):
        ranked = [catalog_ids[i] for i in row]
        gold_ranks.append(ranked.index(x["item_id"]) + 1 if x["item_id"] in ranked else None)
        negatives[x["query_id"]] = [i for i in ranked if i != x["item_id"]][: args.depth]
    save_json(negatives, RUN_DIR.parent / "negatives" / f"{args.out}.json")

    found = [r for r in gold_ranks if r is not None]
    print(f"queries={len(train)} gold@1={sum(r == 1 for r in found) / len(train):.4f} "
          f"gold@10={sum(r <= 10 for r in found) / len(train):.4f} gold@{args.depth + 1}={len(found) / len(train):.4f}")
