import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from src.config import ROOT
from src.data import load_catalog, load_split, product_text
from src.dense import Encoder
from src.llm import LLM_DIR
from src.runs import load_run


def recall(ranks, k):
    return sum(r <= k for r in ranks) / len(ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/contriever-ltr-tuned")
    parser.add_argument("--run", default="dense_ltr_tuned")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synth", default="synth.jsonl")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    tag = Path(args.model).name
    synth = {}
    for line in open(LLM_DIR / args.synth, encoding="utf-8"):
        rec = json.loads(line)
        synth[rec["item_id"]] = rec
    if args.only:
        keep = {json.loads(l)["item_id"] for l in open(LLM_DIR / args.only, encoding="utf-8")}
        synth = {i: v for i, v in synth.items() if i in keep}
    _, val = load_split()
    row = {x["item_id"]: r for r, x in enumerate(val)}
    items = [i for i in synth if i in row]
    print(f"synth items {len(synth)}, val items {len(items)}")

    words = [len(r.split()) for i in items for r in synth[i]["reviews"]]
    print(f"synthetic review words mean {statistics.mean(words):.1f} median {statistics.median(words)}")

    catalog = load_catalog()
    index = {it["item_id"]: n for n, it in enumerate(catalog)}
    enc = Encoder(args.model, device=args.device)
    cache = ROOT / "outputs" / "memory" / f"catalog_{tag}.pt"
    if cache.exists():
        docs = torch.load(cache).float().to(args.device)
    else:
        docs = enc.encode([product_text(it) for it in catalog], desc="products")
        torch.save(docs.half().cpu(), cache)
    docs = F.normalize(docs, dim=-1)
    flat = enc.encode([r for i in items for r in synth[i]["reviews"]], desc="synthetic").view(len(items), 5, -1)
    synth_q = F.normalize(flat.mean(1), dim=-1)

    scores = synth_q @ docs.T
    gold = torch.tensor([index[i] for i in items], device=scores.device)
    own = scores.gather(1, gold[:, None])
    synth_rank = ((scores > own).sum(1) + 1).tolist()
    base = load_run(args.run, "val")
    real_rank = [base[val[row[i]]["query_id"]].index(i) + 1 if i in base[val[row[i]]["query_id"]] else 10**6 for i in items]
    for k in (1, 10, 50, 100):
        print(f"item retrieval R@{k}: synthetic reviews {recall(synth_rank, k):.3f}, real reviews {recall(real_rank, k):.3f}")
    pos = [synth[i]["pos"] for i in items]
    for lo, hi in ((0, 12), (12, 24), (24, 100)):
        sel = [r for r, p in zip(synth_rank, pos) if lo <= p < hi]
        if sel:
            print(f"synthetic R@10 at batch position {lo}-{hi - 1}: {recall(sel, 10):.3f} (n={len(sel)})")

    mem_path = ROOT / "outputs" / "memory" / f"reviews_{tag}.pt"
    if not mem_path.exists():
        raise SystemExit
    mem = torch.load(mem_path)["val"].float().to(args.device)
    real_q = F.normalize(mem[[row[i] for i in items]].mean(1), dim=-1)
    synth_r = F.normalize(F.normalize(flat, dim=-1).mean(1), dim=-1)
    sim = real_q @ synth_r.T
    diag = sim.diag()
    print(f"real-vs-synthetic cosine: same item {diag.mean():.3f}, other items {(sim.sum() - diag.sum()) / (len(items) ** 2 - len(items)):.3f}")
    r2s = ((sim > diag[:, None]).sum(1) + 1).tolist()
    pool = docs[gold]
    r2p_sim = real_q @ pool.T
    r2p = ((r2p_sim > r2p_sim.diag()[:, None]).sum(1) + 1).tolist()
    for k in (1, 10):
        print(f"real query among {len(items)} items R@{k}: vs synthetic reviews {recall(r2s, k):.3f}, vs product text {recall(r2p, k):.3f}")
