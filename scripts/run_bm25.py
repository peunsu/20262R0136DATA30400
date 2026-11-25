import argparse

from src.bm25 import BM25, tokenize_all
from src.config import RUN_DEPTH
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.runs import finish
from src.utils import set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bm25")
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    catalog_ids = [it["item_id"] for it in catalog]
    _, val = load_split()
    test = load_test()

    bm25 = BM25(tokenize_all([product_text(it) for it in catalog]), k1=args.k1, b=args.b)
    runs = []
    for split in (val, test):
        top = bm25.search(tokenize_all(["\n".join(review_texts(x)) for x in split]), RUN_DEPTH)
        runs.append({x["query_id"]: [catalog_ids[i] for i in row] for x, row in zip(split, top)})
    finish(args.name, *runs, val, test, set(catalog_ids))
