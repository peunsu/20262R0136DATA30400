import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .dense import N_REVIEWS


class CrossEncoder:
    def __init__(self, name, max_len=512, review_len=64, device="cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1).to(device)
        self.max_len = max_len
        self.review_len = review_len
        self.device = device

    def tokenize_queries(self, groups):
        flat = [t for g in groups for t in g]
        ids = self.tokenizer(flat, add_special_tokens=False, truncation=True, max_length=self.review_len)["input_ids"]
        queries = []
        for s in range(0, len(ids), N_REVIEWS):
            q = []
            for review in ids[s : s + N_REVIEWS]:
                if q:
                    q.append(self.tokenizer.sep_token_id)
                q.extend(review)
            queries.append(q)
        return queries

    def tokenize_docs(self, texts):
        return self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self.max_len)["input_ids"]

    def _batch(self, pairs):
        cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        seqs, types = [], []
        for q, d in pairs:
            d = d[: self.max_len - 3 - len(q)]
            seqs.append([cls, *q, sep, *d, sep])
            types.append([0] * (len(q) + 2) + [1] * (len(d) + 1))
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id)
        token_types = torch.zeros_like(ids)
        mask = torch.zeros_like(ids)
        for i, (s, t) in enumerate(zip(seqs, types)):
            ids[i, : len(s)] = torch.tensor(s)
            token_types[i, : len(t)] = torch.tensor(t)
            mask[i, : len(s)] = 1
        return {
            "input_ids": ids.to(self.device),
            "token_type_ids": token_types.to(self.device),
            "attention_mask": mask.to(self.device),
        }

    def __call__(self, pairs):
        return self.model(**self._batch(pairs)).logits.squeeze(-1)

    def pointwise_loss(self, pairs, labels):
        return F.binary_cross_entropy_with_logits(self(pairs).float(), labels.float().to(self.device))

    @torch.no_grad()
    def score(self, pairs, batch_size=512):
        self.model.eval()
        out = []
        for s in range(0, len(pairs), batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self(pairs[s : s + batch_size]).float().cpu())
        return torch.cat(out)


def load_reranker(name, **kwargs):
    if AutoConfig.from_pretrained(name).model_type == "t5":
        from .monot5 import MonoT5

        return MonoT5(name, **kwargs)
    return CrossEncoder(name, **kwargs)
