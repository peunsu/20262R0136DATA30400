import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.config import MODEL_DIR, SEED
from src.data import load_catalog, load_split, product_text, review_texts
from src.dense import N_REVIEWS, Encoder
from src.utils import set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="facebook/contriever-msmarco")
    parser.add_argument("--out", default=str(MODEL_DIR / "contriever-ltr"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--scale", type=float, default=20.0)
    args = parser.parse_args()

    set_seed()
    products = {it["item_id"]: product_text(it) for it in load_catalog()}
    train, _ = load_split()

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
    start_epoch = 0
    if ckpt_path.exists():
        state = torch.load(ckpt_path, weights_only=False)
        encoder.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_epoch = state["epoch"]
        print(f"resumed from epoch {start_epoch}")

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        bar = tqdm(make_loader(epoch), desc=f"epoch {epoch + 1}/{args.epochs}")
        for idx in bar:
            batch = [train[i] for i in idx.tolist()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = encoder([t for x in batch for t in review_texts(x)]).view(len(batch), N_REVIEWS, -1).mean(1)
                p = encoder([products[x["item_id"]] for x in batch])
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

        out.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "model": encoder.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "epoch": epoch + 1,
            },
            tmp,
        )
        tmp.replace(ckpt_path)
        print(f"checkpoint saved after epoch {epoch + 1}", flush=True)

    encoder.model.save_pretrained(out)
    encoder.tokenizer.save_pretrained(out)
    ckpt_path.unlink()
    print(f"saved {out}")
