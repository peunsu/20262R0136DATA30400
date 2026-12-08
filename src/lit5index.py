import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from .dense import N_REVIEWS


class IndexReranker:
    def __init__(self, name, k=20, max_len=512, review_len=64, mode="concat", device="cuda"):
        assert mode in ("concat", "fid")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = T5ForConditionalGeneration.from_pretrained(name).to(device)
        self.k, self.max_len, self.review_len, self.mode, self.device = k, max_len, review_len, mode, device
        self.question, self.index, self.context = self._ids("question:"), self._ids("index:"), self._ids("context:")
        self.labels = [self._ids(f" {i + 1}") for i in range(k)]
        assert all(len(l) == 1 for l in self.labels) and len({l[0] for l in self.labels}) == k
        self.label_ids = torch.tensor([l[0] for l in self.labels], device=device)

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

    def _seq(self, r, i, d):
        head = [*self.question, *r, *self.index, *self.labels[i], *self.context]
        return [*head, *d[: max(self.max_len - len(head) - 1, 0)], self.tokenizer.eos_token_id]

    def logits(self, lists):
        seqs = [self._seq(r, i, d) for q, docs in lists for i, d in enumerate(docs) for r in q]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            mask[j, : len(s)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        n = len(lists)
        hidden = self.model.get_encoder()(input_ids=ids, attention_mask=mask).last_hidden_state
        hidden, mask = hidden.reshape(n, -1, hidden.shape[-1]), mask.reshape(n, -1)
        start = torch.full((n, 1), self.model.config.decoder_start_token_id, device=self.device)
        out = self.model(encoder_outputs=(hidden,), attention_mask=mask, decoder_input_ids=start)
        return out.logits[:, 0, self.label_ids]
