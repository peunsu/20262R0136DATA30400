import argparse

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, T5ForConditionalGeneration

from src.data import load_catalog, load_split, product_text, review_texts
from src.dense import N_REVIEWS
from src.runs import evaluate, load_run, log_results, save_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="castorini/LiT5-Score-base")
    parser.add_argument("--run", default="monot5_ltr2_fid")
    parser.add_argument("--name", required=True)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--mode", choices=["fid", "concat"], default="fid")
    parser.add_argument("--review-len", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--answer-len", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    _, val = load_split()
    if args.limit:
        val = val[: args.limit]
    gold = {x["query_id"]: x["item_id"] for x in val}
    base = load_run(args.run, "val")
    tops = {q: base[q][: args.top] for q in gold}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = T5ForConditionalGeneration.from_pretrained(args.model, attn_implementation="eager").to(args.device).eval()
    eos, pad, start = tok.eos_token_id, tok.pad_token_id, model.config.decoder_start_token_id

    def ids(text):
        out = tok(text, add_special_tokens=False)["input_ids"]
        return out[1:] if out[0] == tok.convert_tokens_to_ids("▁") else out

    catalog = {it["item_id"]: it for it in load_catalog()}
    need = sorted({i for t in tops.values() for i in t})
    context = ids("context:")
    docs = {i: context + d for i, d in zip(need, tok([product_text(catalog[i]) for i in need], add_special_tokens=False,
                                                     truncation=True, max_length=args.max_len)["input_ids"])}
    question = ids("question:")
    flat = tok([t for x in val for t in review_texts(x)], add_special_tokens=False, truncation=True,
               max_length=args.review_len)["input_ids"]
    groups = [flat[s : s + N_REVIEWS] for s in range(0, len(flat), N_REVIEWS)]
    queries = {q: [question + r for r in g] if args.mode == "fid" else [question + [t for r in g for t in r]]
               for q, g in zip(gold, groups)}

    @torch.no_grad()
    def score(part):
        seqs, qlens = [], []
        for q in part:
            for c in tops[q]:
                for r in queries[q]:
                    s = (r + docs[c])[: args.max_len - 1] + [eos]
                    seqs.append(s)
                    qlens.append(min(len(r), len(s)))
        n, width = len(part), max(map(len, seqs))
        ids_t = torch.full((len(seqs), width), pad)
        mask = torch.zeros_like(ids_t)
        keep = torch.zeros_like(ids_t, dtype=torch.bool)
        for k, s in enumerate(seqs):
            ids_t[k, : len(s)] = torch.tensor(s)
            mask[k, : len(s)] = 1
            keep[k, qlens[k] : len(s)] = True
        ids_t, mask, keep = ids_t.to(args.device), mask.to(args.device), keep.to(args.device)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
            hidden = model.get_encoder()(input_ids=ids_t, attention_mask=mask).last_hidden_state
            hidden, mask = hidden.reshape(n, -1, hidden.shape[-1]), mask.reshape(n, -1)
            dec = torch.full((n, 1), start, device=args.device)
            done = torch.zeros(n, dtype=torch.bool, device=args.device)
            past = None
            for _ in range(args.answer_len - 1):
                out = model(encoder_outputs=(hidden,), attention_mask=mask, decoder_input_ids=dec[:, -1:],
                            past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = torch.where(done, pad, out.logits[:, -1].argmax(-1))
                dec = torch.cat([dec, nxt[:, None]], 1)
                done |= nxt == eos
                if done.all():
                    break
            is_eos = dec == eos
            length = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full_like(is_eos[:, 0], dec.shape[1], dtype=torch.long))
            live = torch.arange(dec.shape[1], device=args.device)[None] < length[:, None]
            out = model(encoder_outputs=(hidden,), attention_mask=mask, decoder_input_ids=dec, output_attentions=True)
            total = torch.zeros(n, hidden.shape[1], device=args.device)
            for block, att in zip(model.decoder.block, out.cross_attentions):
                xattn = block.layer[1].EncDecAttention
                norm = xattn.v(hidden).view(n, -1, xattn.n_heads, xattn.key_value_proj_dim).float().norm(dim=-1)
                weight = (att.float() * norm.permute(0, 2, 1)[:, :, None, :]).mean(1)
                total += (weight * live[:, :, None]).sum(1)
        total = (total.view(len(seqs), width) * keep).sum(-1).view(n, args.top, -1).sum(-1)
        return total.tolist()

    lit_score = {}
    qids = list(gold)
    for s in tqdm(range(0, len(qids), args.batch), desc="lit5-score"):
        part = qids[s : s + args.batch]
        for q, row in zip(part, score(part)):
            lit_score[q] = dict(zip(tops[q], row))

    lt_rank = {q: {i: r for r, i in enumerate(sorted(tops[q], key=lambda i: -lit_score[q][i]), start=1)} for q in gold}
    print(f"[{args.name}] base R@10 {evaluate(base, gold)['R@10']:.4f}; fusion weight on fid rank -> R@10: " + " ".join(
        f"{w:.1f}:" + "{:.4f}".format(evaluate({q: sorted(tops[q], key=lambda i: -(w / (tops[q].index(i) + 1) + (1 - w) / lt_rank[q][i]))
                                                + base[q][args.top :] for q in gold}, gold)["R@10"])
        for w in [x / 10 for x in range(11)]), flush=True)

    run = {q: sorted(tops[q], key=lt_rank[q].get) + base[q][args.top :] for q in gold}
    metrics = evaluate(run, gold)
    if not args.limit:
        save_run(args.name, "val", run)
        log_results(args.name, metrics)
    print(f"[{args.name}] val " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
