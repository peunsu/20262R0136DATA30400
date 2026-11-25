import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.checkpoint import load_checkpoint, save_checkpoint
from src.config import MODEL_DIR, RUN_DIR, SEED
from src.data import load_catalog, load_split, product_text, review_texts
from src.dense import N_REVIEWS, Encoder
from src.utils import load_json, set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="facebook/contriever-msmarco")
    parser.add_argument("--out", default=str(MODEL_DIR / "contriever-ltr"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--negatives", default=None)
    parser.add_argument("--neg-start", type=int, default=2)
    parser.add_argument("--neg-end", type=int, default=50)
    args = parser.parse_args()

    set_seed()
    products = {it["item_id"]: product_text(it) for it in load_catalog()}
    train, _ = load_split()
    negatives = load_json(RUN_DIR.parent / "negatives" / f"{args.negatives}.json") if args.negatives else None

    encoder = Encoder(args.base)
    encoder.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    encoder.model.train()

    def make_loader(epoch):
        return DataLoader(
            list(range(len(train))),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(SEED + epoch),
        )

    steps_per_epoch = len(make_loader(0))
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
    start_epoch = load_checkpoint(ckpt_path, encoder.model, optimizer, scheduler)

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        rng = random.Random(SEED + epoch)
        bar = tqdm(make_loader(epoch), desc=f"epoch {epoch + 1}/{args.epochs}")
        for idx in bar:
            batch = [train[i] for i in idx.tolist()]
            doc_ids = [x["item_id"] for x in batch]
            if negatives:
                doc_ids += [rng.choice(negatives[x["query_id"]][args.neg_start : args.neg_end]) for x in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = encoder([t for x in batch for t in review_texts(x)]).view(len(batch), N_REVIEWS, -1).mean(1)
                p = encoder([products[i] for i in doc_ids])
            scores = args.scale * F.normalize(q.float(), dim=-1) @ F.normalize(p.float(), dim=-1).T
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

        save_checkpoint(ckpt_path, encoder.model, optimizer, scheduler, epoch + 1)

    encoder.model.save_pretrained(out)
    encoder.tokenizer.save_pretrained(out)
    ckpt_path.unlink()
    print(f"saved {out}")
