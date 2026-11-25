import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .dense import N_REVIEWS


class MonoT5:
    def __init__(self, name, max_len=512, review_len=64, device="cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device)
        self.max_len = max_len
        self.review_len = review_len
        self.device = device
        vocab = self.tokenizer.get_vocab()
        self.false_id, self.true_id = vocab["▁false"], vocab["▁true"]
        self.prefix = self._ids("Query:")
        self.middle = self._ids(" Document:")
        self.suffix = self._ids(" Relevant:")

    def _ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def tokenize_queries(self, groups):
        flat = [t for g in groups for t in g]
        ids = self.tokenizer(flat, add_special_tokens=False, truncation=True, max_length=self.review_len)["input_ids"]
        return [[t for review in ids[s : s + N_REVIEWS] for t in review] for s in range(0, len(ids), N_REVIEWS)]

    def tokenize_docs(self, texts):
        return self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self.max_len)["input_ids"]

    def _first_step_logits(self, pairs):
        fixed = len(self.prefix) + len(self.middle) + len(self.suffix) + 1
        seqs = []
        for q, d in pairs:
            d = d[: self.max_len - fixed - len(q)]
            seqs.append([*self.prefix, *q, *self.middle, *d, *self.suffix, self.tokenizer.eos_token_id])
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        start = torch.full((len(seqs), 1), self.model.config.decoder_start_token_id)
        out = self.model(
            input_ids=ids.to(self.device), attention_mask=mask.to(self.device), decoder_input_ids=start.to(self.device)
        )
        return out.logits[:, 0]

    def __call__(self, pairs):
        logits = self._first_step_logits(pairs)
        return logits[:, self.true_id] - logits[:, self.false_id]

    def pointwise_loss(self, pairs, labels):
        targets = torch.where(labels.bool(), self.true_id, self.false_id).to(self.device)
        return F.cross_entropy(self._first_step_logits(pairs).float(), targets)

    @torch.no_grad()
    def score(self, pairs, batch_size=256):
        self.model.eval()
        out = []
        for s in range(0, len(pairs), batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self(pairs[s : s + batch_size]).float().cpu())
        return torch.cat(out)
