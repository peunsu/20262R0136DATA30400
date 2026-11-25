import argparse

from src.config import RUN_DEPTH
from src.data import load_catalog, load_split, load_test
from src.fusion import weighted_rrf
from src.runs import evaluate, finish, load_run

ALPHAS = [round(0.1 * i, 1) for i in range(1, 10)]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-a", default="bm25")
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    catalog_ids = {it["item_id"] for it in load_catalog()}
    _, val = load_split()
    test = load_test()
    gold = {x["query_id"]: x["item_id"] for x in val}

    a_val, b_val = load_run(args.run_a, "val"), load_run(args.run_b, "val")
    scores = {a: evaluate(weighted_rrf(a_val, b_val, a, RUN_DEPTH), gold)["R@10"] for a in ALPHAS}
    best = max(ALPHAS, key=lambda a: scores[a])
    print(f"[{args.name}] val R@10 by {args.run_a} weight: " + " ".join(f"{a}:{s:.4f}" for a, s in scores.items()))
    print(f"[{args.name}] chosen {args.run_a} weight = {best}")

    val_run = weighted_rrf(a_val, b_val, best, RUN_DEPTH)
    test_run = weighted_rrf(load_run(args.run_a, "test"), load_run(args.run_b, "test"), best, RUN_DEPTH)
    finish(args.name, val_run, test_run, val, test, catalog_ids)
