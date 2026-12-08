from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from .dense import N_REVIEWS

M = 5


def load_model(name):
    if Path(name).exists():
        return T5ForConditionalGeneration.from_pretrained(name)
    state = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    state = {k.replace("encoder.encoder.", "encoder.").replace(".module.", "."): v for k, v in state.items()}
    model = T5ForConditionalGeneration(T5Config.from_pretrained(name))
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all("embed_tokens" in k for k in missing), (missing, unexpected)
    return model


def tournament(n, k, out_k=2, dummy=21):
    cache, exclude = {}, []

    def out(index, kk=out_k):
        if len(set(index)) == 1:
            return index[:kk]
        index = sorted(index)
        key = frozenset(index)
        if key not in cache:
            order = yield index
            cache[key] = [index[p] for p in order]
        return cache[key][-kk:]

    def leftover(taken, kk, full):
        banned = set(taken) | set(exclude)
        allow = not set(full) - banned
        picked, i = [], 0
        while len(picked) != kk:
            if i == len(full):
                i = 0
            if allow or full[i] not in banned:
                picked.append(full[i])
            i += 1
        return picked

    def one_loop(full):
        saved = []
        for s in range(0, len(full), M):
            cut = full[s : s + M]
            if len(cut) < M:
                saved += yield from out(cut + leftover(cut, M - len(cut), full))
            elif len(set(cut)) == 1:
                saved.append(cut[0])
            else:
                saved += yield from out(cut)
        if len(saved) < M:
            return (yield from out(saved + leftover(saved, M - len(saved), full)))[-1]
        if len(saved) > M:
            return (yield from one_loop(saved))
        if len(saved) == 1:
            return saved[0]
        return (yield from out(saved))[-1]

    full, top = list(range(n)), []
    for _ in range(min(k, n)):
        best = yield from one_loop(full)
        exclude.append(best)
        top.append(best)
        if len(exclude) == n:
            break
        full[full.index(best)] = (best + dummy) % n
        for e in exclude:
            while e in full:
                new = (e + 1) % n
                while new in exclude:
                    new = (new + 1) % n
                full[full.index(e)] = new
    return top + [i for i in range(n) if i not in top]


class ListT5:
    def __init__(self, name, max_len=512, review_len=256, mode="fid", device="cuda"):
        assert mode in ("fid", "concat")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = load_model(name).to(device).eval()
        self.max_len, self.review_len, self.mode, self.device = max_len, review_len, mode, device
        self.prefix = self._ids("Query:")
        self.middle = [self._ids(f", Index: {i + 1}, Context:") for i in range(M)]
        self.index_ids = torch.tensor(self._ids(" ".join(str(i + 1) for i in range(M))), device=device)
        assert len(self.index_ids) == M

    def _ids(self, text):
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return ids[1:] if ids[0] == self.tokenizer.convert_tokens_to_ids("▁") else ids

    def tokenize_queries(self, groups):
        flat = [t for g in groups for t in g]
        ids = self.tokenizer(flat, add_special_tokens=False, truncation=True, max_length=self.review_len)["input_ids"]
        groups = [ids[s : s + N_REVIEWS] for s in range(0, len(ids), N_REVIEWS)]
        return groups if self.mode == "fid" else [[[t for r in g for t in r]] for g in groups]

    def tokenize_docs(self, texts):
        return self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self.max_len)["input_ids"]

    def _seq(self, q, i, d):
        head = [*self.prefix, *q, *self.middle[i]]
        return [*head, *d[: max(self.max_len - len(head) - 1, 0)], self.tokenizer.eos_token_id]

    def _encode(self, lists):
        seqs = [self._seq(r, i, d) for q, docs in lists for i, d in enumerate(docs) for r in q]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        for k, s in enumerate(seqs):
            ids[k, : len(s)] = torch.tensor(s)
            mask[k, : len(s)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        hidden = self.model.get_encoder()(input_ids=ids, attention_mask=mask).last_hidden_state
        n = len(lists)
        return hidden.reshape(n, -1, hidden.shape[-1]), mask.reshape(n, -1)

    def loss(self, lists, targets):
        hidden, mask = self._encode(lists)
        eos = torch.full((len(targets), 1), self.tokenizer.eos_token_id, device=self.device)
        labels = torch.cat([self.index_ids[torch.tensor(targets, device=self.device)], eos], 1)
        return self.model(encoder_outputs=(hidden,), attention_mask=mask, labels=labels).loss

    @torch.no_grad()
    def order(self, lists):
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            hidden, mask = self._encode(lists)
            n = len(lists)
            used = torch.zeros(n, M, dtype=torch.bool, device=self.device)
            dec = torch.full((n, 1), self.model.config.decoder_start_token_id, device=self.device)
            past, picks = None, []
            for _ in range(M):
                out = self.model(encoder_outputs=(hidden,), attention_mask=mask, decoder_input_ids=dec,
                                 past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, self.index_ids].float().masked_fill(used, float("-inf"))
                pick = logits.argmax(-1)
                used[torch.arange(n), pick] = True
                picks.append(pick)
                dec = self.index_ids[pick][:, None]
        return torch.stack(picks, 1).tolist()
