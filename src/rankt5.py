import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .dense import N_REVIEWS

MODES = ("fid", "concat")


class RankT5:
    def __init__(self, name, max_len=512, review_len=256, mode="fid", device="cuda"):
        assert mode in MODES
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device)
        self.max_len = max_len
        self.review_len = review_len
        self.mode = mode
        self.device = device
        self.score_id = self.tokenizer.get_vocab()["<extra_id_10>"]
        self.prefix = self._ids("Query:")
        self.middle = self._ids(" Document:")

    def _ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def tokenize_queries(self, groups):
        flat = [t for g in groups for t in g]
        ids = self.tokenizer(flat, add_special_tokens=False, truncation=True, max_length=self.review_len)["input_ids"]
        groups = [ids[s : s + N_REVIEWS] for s in range(0, len(ids), N_REVIEWS)]
        if self.mode == "fid":
            return groups
        return [[t for r in g for t in r] for g in groups]

    def tokenize_docs(self, texts):
        return self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self.max_len)["input_ids"]

    def _seq(self, q, d):
        d = d[: max(self.max_len - len(self.prefix) - len(self.middle) - 1 - len(q), 0)]
        return [*self.prefix, *q, *self.middle, *d, self.tokenizer.eos_token_id]

    def _pad(self, seqs):
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return ids.to(self.device), mask.to(self.device)

    def __call__(self, pairs):
        n = len(pairs)
        start = torch.full((n, 1), self.model.config.decoder_start_token_id, device=self.device)
        if self.mode == "fid":
            ids, mask = self._pad([self._seq(r, d) for q, d in pairs for r in q])
            hidden = self.model.get_encoder()(input_ids=ids, attention_mask=mask).last_hidden_state
            hidden = hidden.reshape(n, -1, hidden.shape[-1])
            out = self.model(encoder_outputs=(hidden,), attention_mask=mask.reshape(n, -1), decoder_input_ids=start)
        else:
            ids, mask = self._pad([self._seq(q, d) for q, d in pairs])
            out = self.model(input_ids=ids, attention_mask=mask, decoder_input_ids=start)
        return out.logits[:, 0, self.score_id]

    @torch.no_grad()
    def score(self, pairs, batch_size=256):
        self.model.eval()
        if self.mode == "fid":
            batch_size //= N_REVIEWS
        out = []
        for s in range(0, len(pairs), batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self(pairs[s : s + batch_size]).float().cpu())
        return torch.cat(out)
