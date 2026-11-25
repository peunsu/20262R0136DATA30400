import csv

from .config import RESULTS_PATH, RUN_DEPTH, RUN_DIR, SUBMISSION_DIR, TOP_K
from .utils import load_json, save_json

METRIC_KS = (1, 10, 100)


def evaluate(run, gold, ks=METRIC_KS):
    metrics = {f"R@{k}": sum(gold[q] in run[q][:k] for q in gold) / len(gold) for k in ks}
    rr = [1 / (run[q].index(gold[q]) + 1) if gold[q] in run[q] else 0.0 for q in gold]
    metrics["MRR"] = sum(rr) / len(rr)
    return metrics


def log_results(name, metrics):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open(newline="") as f:
            rows = {r["run"]: r for r in csv.DictReader(f)}
    rows[name] = {"run": name, **{k: f"{v:.4f}" for k, v in metrics.items()}}
    fields = ["run", *(f"R@{k}" for k in METRIC_KS), "MRR"]
    with RESULTS_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())


def write_submission(run, query_ids, catalog_ids, path):
    fields = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for q in query_ids:
            writer.writerow([q] + run[q][:TOP_K])

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == fields
    assert [r["query_id"] for r in rows] == list(query_ids)
    for r in rows:
        ids = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(ids)) == TOP_K
        assert all(i in catalog_ids for i in ids)


def save_run(name, split, run):
    save_json({q: ids[:RUN_DEPTH] for q, ids in run.items()}, RUN_DIR / f"{name}.{split}.json")


def load_run(name, split):
    return load_json(RUN_DIR / f"{name}.{split}.json")


def finish(name, val_run, test_run, val, test, catalog_ids):
    save_run(name, "val", val_run)
    save_run(name, "test", test_run)
    metrics = evaluate(val_run, {x["query_id"]: x["item_id"] for x in val})
    log_results(name, metrics)
    path = SUBMISSION_DIR / f"{name}.csv"
    write_submission(test_run, [x["query_id"] for x in test], catalog_ids, path)
    print(f"[{name}] val " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    print(f"[{name}] submission: {path}")
