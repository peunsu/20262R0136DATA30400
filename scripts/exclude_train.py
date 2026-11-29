import argparse

from src.data import load_catalog, load_split, load_test
from src.runs import finish, load_run
from src.utils import set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    set_seed()
    catalog_ids = {it["item_id"] for it in load_catalog()}
    train, val = load_split()
    test = load_test()
    seen_val = {x["item_id"] for x in train}
    seen_test = seen_val | {x["item_id"] for x in val}

    runs = {}
    for split, seen in (("val", seen_val), ("test", seen_test)):
        run = load_run(args.run, split)
        hit = sum(i in seen for ids in run.values() for i in ids[:10]) / (10 * len(run))
        print(f"[{args.run}] {split}: share of top-10 that are train items = {hit:.4f}")
        runs[split] = {q: [i for i in ids if i not in seen] for q, ids in run.items()}
    finish(args.name or f"{args.run}_excl", runs["val"], runs["test"], val, test, catalog_ids)
