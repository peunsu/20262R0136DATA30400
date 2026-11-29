import argparse
import csv
import itertools
import subprocess
import sys

from src.config import MODEL_DIR, RESULTS_PATH, ROOT

LOG = RESULTS_PATH.parent / "tuning_stage1.csv"


def key(batch_size, lr, epochs, scale, similarity, warmup_ratio, negatives, neg_start, neg_end, batching, refresh=""):
    neg = (negatives, int(neg_start), int(neg_end)) if negatives else ("", "", "")
    return int(batch_size), float(lr), int(epochs), float(scale), similarity, float(warmup_ratio), *neg, batching, refresh


def finished():
    if not LOG.exists():
        return set()
    with LOG.open(newline="") as f:
        return {key(r["batch_size"], r["lr"], r["epochs"], r["scale"], r["similarity"], r["warmup_ratio"], r["negatives"],
                    r["neg_start"], r["neg_end"], r["batching"], r.get("refresh_from", "")) for r in csv.DictReader(f)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", default="64,128,256")
    parser.add_argument("--lrs", default="1e-5,2e-5,5e-5")
    parser.add_argument("--epochs", default="2,3,5,10")
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--similarity", choices=["cos", "dot"], default="cos")
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--negatives", default=None)
    parser.add_argument("--neg-start", type=int, default=2)
    parser.add_argument("--neg-ends", default="50")
    parser.add_argument("--batchings", default="random")
    args = parser.parse_args()

    grid = itertools.product(
        [int(e) for e in args.epochs.split(",")],
        [int(b) for b in args.batch_sizes.split(",")],
        [float(lr) for lr in args.lrs.split(",")],
        [int(n) for n in args.neg_ends.split(",")] if args.negatives else [args.neg_start],
        args.batchings.split(","),
    )
    log_dir = ROOT / "outputs" / "logs" / "tune_stage1"
    log_dir.mkdir(parents=True, exist_ok=True)
    for epochs, batch_size, lr, neg_end, batching in grid:
        k = key(batch_size, lr, epochs, args.scale, args.similarity, args.warmup_ratio, args.negatives, args.neg_start,
                neg_end, batching)
        if k in finished():
            print(f"skip {k}", flush=True)
            continue
        name = f"b{batch_size}_lr{lr:g}_e{epochs}_s{args.scale:g}_{args.similarity}_w{args.warmup_ratio:g}" + (
            f"_{args.negatives}_n{args.neg_start}-{neg_end}" if args.negatives else "") + (
            f"_{batching}" if batching != "random" else "")
        cmd = [sys.executable, "-m", "scripts.train_ltr", "--batch-size", str(batch_size), "--lr", str(lr),
               "--epochs", str(epochs), "--scale", str(args.scale), "--similarity", args.similarity,
               "--warmup-ratio", str(args.warmup_ratio), "--batching", batching, "--no-save", "--eval", "--out", str(MODEL_DIR / "tune-tmp")]
        if args.negatives:
            cmd += ["--negatives", args.negatives, "--neg-start", str(args.neg_start), "--neg-end", str(neg_end)]
        print(f"run {name}", flush=True)
        with (log_dir / f"{name}.log").open("w") as f:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        with (log_dir / f"{name}.log").open() as f:
            result = [line.strip() for line in f if line.startswith("val ")]
        print(f"done {name} exit={code} {result[-1] if result else ''}", flush=True)
