import argparse

from src.config import RUN_DIR
from src.data import load_split
from src.runs import load_run
from src.utils import load_json, save_json


def confident(run_name, scores_name, first_stage, split, depth, min_margin):
    run, first = load_run(run_name, split), load_run(first_stage, split)
    ce = load_json(RUN_DIR.parent / "ce_scores" / f"{scores_name}.{split}.json")
    out = {}
    for q, ranked in run.items():
        scores = dict(zip(first[q][:depth], ce[q]))
        top = ranked[0]
        if scores[top] - max(v for i, v in scores.items() if i != top) >= min_margin:
            out[q] = top
    return out, first


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="monot5_ltr2_fid")
    parser.add_argument("--scores", default=None)
    parser.add_argument("--first-stage", default="dense_ltr_tuned")
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--min-margin", type=float, default=4.0)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    _, val = load_split()
    gold = {x["query_id"]: x["item_id"] for x in val}
    val_items = set(gold.values())
    scores = args.scores or args.run

    sel, _ = confident(args.run, scores, args.first_stage, "val", args.depth, args.min_margin)
    precision = sum(gold[q] == i for q, i in sel.items()) / len(sel)
    print(f"[{args.name}] val: coverage {len(sel) / len(gold):.3f}, top-1 precision {precision:.4f}")

    sel, first = confident(args.run, scores, args.first_stage, "test", args.depth, args.min_margin)
    labels = {
        q: {"item_id": i, "negatives": [d for d in first[q][: args.depth + 1] if d != i][: args.depth]}
        for q, i in sel.items()
        if i not in val_items
    }
    print(f"[{args.name}] test: {len(sel)} confident ({len(sel) / len(first):.3f}), "
          f"{len(sel) - len(labels)} dropped as val-split items, {len(labels)} pseudo-labels")
    save_json(labels, RUN_DIR.parent / "pseudo" / f"{args.name}.json")
