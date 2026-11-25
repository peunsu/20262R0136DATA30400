import argparse

from src.config import RUN_DEPTH
from src.data import load_catalog, load_split, load_test, product_text, review_texts
from src.dense import Encoder, search
from src.runs import finish
from src.utils import set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/contriever-msmarco")
    parser.add_argument("--name", default="dense_zeroshot")
    parser.add_argument("--similarity", choices=["dot", "cos"], default="dot")
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    catalog_ids = [it["item_id"] for it in catalog]
    _, val = load_split()
    test = load_test()

    encoder = Encoder(args.model)
    docs = encoder.encode([product_text(it) for it in catalog], desc="products")
    runs = []
    for split, desc in ((val, "val reviews"), (test, "test reviews")):
        queries = encoder.encode_groups([review_texts(x) for x in split], desc=desc)
        top = search(queries, docs, RUN_DEPTH, args.similarity)
        runs.append({x["query_id"]: [catalog_ids[i] for i in row] for x, row in zip(split, top)})
    finish(args.name, *runs, val, test, set(catalog_ids))
