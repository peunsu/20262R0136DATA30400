import argparse
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from transformers.optimization import Adafactor

from src.checkpoint import load_checkpoint, save_checkpoint
from src.config import MODEL_DIR, RUN_DIR, SEED
from src.data import load_catalog, load_split, product_text, review_texts
from src.listt5 import M, ListT5
from src.utils import load_json, set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Soyoung97/ListT5-base")
    parser.add_argument("--negatives", default="contriever-ltr-tuned")
    parser.add_argument("--out", default=str(MODEL_DIR / "listt5-ltr"))
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--neg-start", type=int, default=0)
    parser.add_argument("--neg-end", type=int, default=100)
    parser.add_argument("--queries-per-step", type=int, default=16)
    parser.add_argument("--micro-groups", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--mode", choices=["fid", "concat"], default="concat")
    parser.add_argument("--review-len", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    set_seed()
    catalog = load_catalog()
    train, _ = load_split()
    if args.limit:
        train = train[: args.limit]
    negatives = load_json(RUN_DIR.parent / "negatives" / f"{args.negatives}.json")

    model = ListT5(args.base, max_len=args.max_len, review_len=args.review_len, mode=args.mode, device=args.device)
    need = {x["item_id"] for x in train} | {d for x in train for d in negatives[x["query_id"]][args.neg_start : args.neg_end]}
    text = {it["item_id"]: product_text(it) for it in catalog if it["item_id"] in need}
    docs = dict(zip(text, model.tokenize_docs(list(text.values()))))
    queries = model.tokenize_queries([review_texts(x) for x in train])
    if args.grad_checkpointing:
        model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model.train()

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
    optimizer = Adafactor(model.model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                          scale_parameter=False, relative_step=False, warmup_init=False)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_steps * args.warmup_ratio), total_steps)

    out = Path(args.out)
    ckpt_path = out / "checkpoint.pt"
    start_epoch = load_checkpoint(ckpt_path, model.model, optimizer, scheduler)

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        rng = random.Random(SEED + epoch)
        bar = tqdm(make_loader(epoch), desc=f"epoch {epoch + 1}/{args.epochs}")
        for idx in bar:
            lists, targets = [], []
            for i in idx.tolist():
                x = train[i]
                pool = negatives[x["query_id"]][args.neg_start : args.neg_end]
                for _ in range(args.groups):
                    ranks = sorted(rng.sample(range(len(pool)), M - 1), reverse=True)
                    order = [pool[r] for r in ranks] + [x["item_id"]]
                    slots = rng.sample(range(M), M)
                    placed = [None] * M
                    for k, item in enumerate(order):
                        placed[slots[k]] = item
                    lists.append((queries[i], [docs[d] for d in placed]))
                    targets.append(slots)
            micro = args.micro_groups or len(lists)
            total = 0.0
            for s in range(0, len(lists), micro):
                n = len(lists[s : s + micro])
                with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
                    loss = model.loss(lists[s : s + micro], targets[s : s + micro])
                (loss * n / len(lists)).backward()
                total += loss.item() * n / len(lists)
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            bar.set_postfix(loss=f"{total:.4f}")
            if step % 100 == 0:
                print(f"step {step}/{total_steps} loss {total:.4f}", flush=True)
        save_checkpoint(ckpt_path, model.model, optimizer, scheduler, epoch + 1)

    model.model.save_pretrained(out)
    model.tokenizer.save_pretrained(out)
    ckpt_path.unlink()
    print(f"saved {out}")
