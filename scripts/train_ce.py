import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from transformers.optimization import Adafactor

from src.checkpoint import load_checkpoint, save_checkpoint
from src.config import MODEL_DIR, RUN_DIR, SEED
from src.cross import load_reranker
from src.data import load_catalog, load_pseudo, load_split, load_synth, product_text, review_texts
from src.utils import load_json, set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--negatives", default="contriever-ltr-hn")
    parser.add_argument("--out", default=str(MODEL_DIR / "ce-minilm"))
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--neg-start", type=int, default=0)
    parser.add_argument("--neg-end", type=int, default=100)
    parser.add_argument("--queries-per-step", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--review-len", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--input-mode", default="concat")
    parser.add_argument("--micro-queries", type=int, default=0)
    parser.add_argument("--pseudo", default=None)
    parser.add_argument("--synth", default=None)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--loss", choices=["listwise", "pointwise"], default="listwise")
    parser.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--rankt5-head", action="store_true")
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    train, val = load_split()
    if args.full:
        train = train + val
    negatives = load_json(RUN_DIR.parent / "negatives" / f"{args.negatives}.json")
    if args.pseudo:
        extra, extra_negatives = load_pseudo(args.pseudo)
        train += extra
        negatives.update(extra_negatives)
        print(f"added {len(extra)} pseudo-labeled test queries", flush=True)
    if args.synth:
        extra = load_synth(args.synth)
        train += extra
        print(f"added {len(extra)} synthetic-review queries", flush=True)

    mode = {"mode": args.input_mode} if args.input_mode != "concat" else {}
    if args.rankt5_head:
        mode["rankt5"] = True
    ce = load_reranker(args.base, max_len=args.max_len, review_len=args.review_len, **mode)
    docs = dict(zip((it["item_id"] for it in catalog), ce.tokenize_docs([product_text(it) for it in catalog])))
    queries = ce.tokenize_queries([review_texts(x) for x in train])
    if args.grad_checkpointing:
        ce.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ce.model.train()

    def make_loader(epoch):
        return DataLoader(
            list(range(len(train))),
            batch_size=args.queries_per_step,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(SEED + epoch),
        )

    steps_per_epoch = len(make_loader(0))
    total_steps = steps_per_epoch * args.epochs
    if args.optimizer == "adafactor":
        optimizer = Adafactor(
            ce.model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
            scale_parameter=False, relative_step=False, warmup_init=False,
        )
    else:
        optimizer = torch.optim.AdamW(ce.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_steps * args.warmup_ratio), total_steps)

    out = Path(args.out)
    ckpt_path = out / "checkpoint.pt"
    start_epoch = load_checkpoint(ckpt_path, ce.model, optimizer, scheduler)

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        rng = random.Random(SEED + epoch)
        bar = tqdm(make_loader(epoch), desc=f"epoch {epoch + 1}/{args.epochs}")
        for idx in bar:
            pairs = []
            for i in idx.tolist():
                x = train[i]
                pool = negatives[x["query_id"]][args.neg_start : args.neg_end]
                for d in [x["item_id"], *rng.sample(pool, args.group_size - 1)]:
                    pairs.append((queries[i], docs[d]))
            micro = args.micro_queries or len(idx)
            total = 0.0
            for s in range(0, len(idx), micro):
                part = pairs[s * args.group_size : (s + micro) * args.group_size]
                n = len(part) // args.group_size
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if args.loss == "listwise":
                        logits = ce(part).float().view(n, args.group_size)
                        loss = F.cross_entropy(logits, torch.zeros(n, dtype=torch.long, device=logits.device))
                    elif getattr(ce, "rankt5", False):
                        logits = ce(part).float().view(n, args.group_size)
                        targets = torch.zeros_like(logits)
                        targets[:, 0] = 1
                        loss = F.binary_cross_entropy_with_logits(logits, targets)
                    else:
                        labels = torch.tensor([1] + [0] * (args.group_size - 1)).repeat(n)
                        loss = ce.pointwise_loss(part, labels)
                (loss * n / len(idx)).backward()
                total += loss.item() * n / len(idx)
            torch.nn.utils.clip_grad_norm_(ce.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            bar.set_postfix(loss=f"{total:.4f}")
            if step % 100 == 0:
                print(f"step {step}/{total_steps} loss {total:.4f}", flush=True)
        save_checkpoint(ckpt_path, ce.model, optimizer, scheduler, epoch + 1)

    ce.model.save_pretrained(out)
    ce.tokenizer.save_pretrained(out)
    ckpt_path.unlink()
    print(f"saved {out}")
