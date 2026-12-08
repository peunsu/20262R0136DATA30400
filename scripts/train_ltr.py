import argparse
import csv
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.checkpoint import load_checkpoint, save_checkpoint
from src.config import MODEL_DIR, RESULTS_PATH, RUN_DIR, SEED
from src.data import load_catalog, load_pseudo, load_split, load_synth, product_text, review_texts
from src.dense import N_REVIEWS, Encoder, search
from src.runs import evaluate
from src.utils import load_json, set_seed

TUNING_FIELDS = ["batch_size", "lr", "epochs", "scale", "similarity", "warmup_ratio", "negatives", "neg_start",
                 "neg_end", "batching", "refresh_from", "R@10", "R@50", "R@100", "MRR", "train_min"]


def log_tuning(path, row):
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TUNING_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="facebook/contriever-msmarco")
    parser.add_argument("--out", default=str(MODEL_DIR / "contriever-ltr"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--similarity", choices=["cos", "dot"], default="cos")
    parser.add_argument("--negatives", default=None)
    parser.add_argument("--neg-start", type=int, default=2)
    parser.add_argument("--neg-end", type=int, default=50)
    parser.add_argument("--batching", choices=["random", "category"], default="random")
    parser.add_argument("--refresh-from", type=int, default=0)
    parser.add_argument("--pseudo", default=None)
    parser.add_argument("--synth", default=None)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--tuning-log", default=str(RESULTS_PATH.parent / "tuning_stage1.csv"))
    args = parser.parse_args()

    set_seed()
    products = {it["item_id"]: product_text(it) for it in load_catalog()}
    ids = list(products)
    train, val = load_split()
    if args.full:
        train = train + val
    negatives = load_json(RUN_DIR.parent / "negatives" / f"{args.negatives}.json") if args.negatives else None
    if args.pseudo:
        extra, extra_negatives = load_pseudo(args.pseudo)
        train += extra
        if negatives:
            negatives.update(extra_negatives)
        print(f"added {len(extra)} pseudo-labeled test queries", flush=True)
    if args.synth:
        extra = load_synth(args.synth)
        train += extra
        print(f"added {len(extra)} synthetic-review queries", flush=True)

    encoder = Encoder(args.base)
    encoder.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    encoder.model.train()

    def mine(depth):
        docs = encoder.encode([products[i] for i in ids], desc="refresh products")
        queries = encoder.encode_groups([review_texts(x) for x in train], desc="refresh train")
        top = search(queries, docs, depth + 1, args.similarity)
        encoder.model.train()
        return {x["query_id"]: [ids[j] for j in row if ids[j] != x["item_id"]][:depth] for x, row in zip(train, top)}

    def category_batches(epoch):
        rng = random.Random(SEED + epoch)
        rank = {}

        def key(i):
            parts = train[i]["category_path"].split(" > ")
            return [rank.setdefault(" > ".join(parts[: d + 1]), rng.random()) for d in range(len(parts))] + [rng.random()]

        order = sorted(range(len(train)), key=key)
        batches = [order[s : s + args.batch_size] for s in range(0, len(order) - args.batch_size + 1, args.batch_size)]
        rng.shuffle(batches)
        return batches

    def make_batches(epoch):
        if args.batching == "category":
            return category_batches(epoch)
        loader = DataLoader(
            list(range(len(train))),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(SEED + epoch),
        )
        return [idx.tolist() for idx in loader]

    steps_per_epoch = len(make_batches(0))
    total_steps = steps_per_epoch * args.epochs
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in encoder.model.named_parameters() if not n.endswith(no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in encoder.model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_steps * args.warmup_ratio), total_steps)

    out = Path(args.out)
    ckpt_path = out / "checkpoint.pt"
    start_epoch = 0 if args.no_save else load_checkpoint(ckpt_path, encoder.model, optimizer, scheduler)

    started = time.time()
    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        rng = random.Random(SEED + epoch)
        if args.refresh_from and epoch + 1 >= args.refresh_from:
            negatives = mine(args.neg_end)
            print(f"refreshed negatives for epoch {epoch + 1}", flush=True)
        bar = tqdm(make_batches(epoch), desc=f"epoch {epoch + 1}/{args.epochs}")
        for idx in bar:
            batch = [train[i] for i in idx]
            doc_ids = [x["item_id"] for x in batch]
            if negatives:
                doc_ids += [rng.choice(negatives[x["query_id"]][args.neg_start : args.neg_end]) for x in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = encoder([t for x in batch for t in review_texts(x)]).view(len(batch), N_REVIEWS, -1).mean(1)
                p = encoder([products[i] for i in doc_ids])
            q, p = q.float(), p.float()
            if args.similarity == "cos":
                q, p = F.normalize(q, dim=-1), F.normalize(p, dim=-1)
            scores = args.scale * q @ p.T
            dup = torch.tensor([[d == x["item_id"] for d in doc_ids] for x in batch], device=scores.device)
            dup.fill_diagonal_(False)
            scores = scores.masked_fill(dup, float("-inf"))
            loss = F.cross_entropy(scores, torch.arange(len(batch), device=scores.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            bar.set_postfix(loss=f"{loss.item():.4f}")
            if step % 50 == 0:
                print(f"step {step}/{total_steps} loss {loss.item():.4f}", flush=True)

        if not args.no_save:
            save_checkpoint(ckpt_path, encoder.model, optimizer, scheduler, epoch + 1)
    train_min = (time.time() - started) / 60

    if not args.no_save:
        encoder.model.save_pretrained(out)
        encoder.tokenizer.save_pretrained(out)
        ckpt_path.unlink()
        print(f"saved {out}")

    if args.eval:
        docs = encoder.encode([products[i] for i in ids], desc="products")
        queries = encoder.encode_groups([review_texts(x) for x in val], desc="val reviews")
        top = search(queries, docs, 100, args.similarity)
        run = {x["query_id"]: [ids[i] for i in row] for x, row in zip(val, top)}
        metrics = evaluate(run, {x["query_id"]: x["item_id"] for x in val}, ks=(10, 50, 100))
        log_tuning(args.tuning_log, {
            "batch_size": args.batch_size, "lr": args.lr, "epochs": args.epochs, "scale": args.scale,
            "similarity": args.similarity, "warmup_ratio": args.warmup_ratio, "negatives": args.negatives or "",
            "neg_start": args.neg_start if negatives else "", "neg_end": args.neg_end if negatives else "",
            "batching": args.batching, "refresh_from": args.refresh_from or "",
            **{k: f"{v:.4f}" for k, v in metrics.items()}, "train_min": f"{train_min:.1f}",
        })
        print("val " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()) + f" train_min={train_min:.1f}", flush=True)
