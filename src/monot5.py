import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .dense import N_REVIEWS

MODES = ("concat", "flex", "per-review", "fid")


def flex_cap(lengths, budget):
    used = 0
    for i, n in enumerate(sorted(lengths)):
        left = len(lengths) - i
        if used + n * left > budget:
            return (budget - used) // left
        used += n
    return max(lengths)


class MonoT5:
    def __init__(self, name, max_len=512, review_len=64, mode="concat", device="cuda", rankt5=False):
        assert mode in MODES
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name).to(device)
        self.max_len = max_len
        self.review_len = review_len
        self.mode = mode
        self.device = device
        vocab = self.tokenizer.get_vocab()
        self.false_id, self.true_id = vocab["▁false"], vocab["▁true"]
        self.rankt5 = rankt5 or "rankt5" in str(name).lower() or getattr(self.model.config, "rankt5", False)
        self.model.config.rankt5 = self.rankt5
        self.score_id = vocab["<extra_id_10>"]
        self.prefix = self._ids("Query:")
        self.middle = self._ids(" Document:")
        self.suffix = [] if self.rankt5 else self._ids(" Relevant:")

    def _ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def tokenize_queries(self, groups):
        flat = [t for g in groups for t in g]
        if self.mode == "flex":
            ids = self.tokenizer(flat, add_special_tokens=False)["input_ids"]
        else:
            ids = self.tokenizer(flat, add_special_tokens=False, truncation=True, max_length=self.review_len)["input_ids"]
        groups = [ids[s : s + N_REVIEWS] for s in range(0, len(ids), N_REVIEWS)]
        if self.mode in ("per-review", "fid"):
            return groups
        if self.mode == "flex":
            caps = [flex_cap([len(r) for r in g], N_REVIEWS * self.review_len) for g in groups]
            return [[t for r in g for t in r[:c]] for g, c in zip(groups, caps)]
        return [[t for r in g for t in r] for g in groups]

    def tokenize_docs(self, texts):
        return self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self.max_len)["input_ids"]

    def _seq(self, q, d):
        fixed = len(self.prefix) + len(self.middle) + len(self.suffix) + 1
        d = d[: max(self.max_len - fixed - len(q), 0)]
        return [*self.prefix, *q, *self.middle, *d, *self.suffix, self.tokenizer.eos_token_id]

    def _pad(self, seqs):
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.tokenizer.pad_token_id)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        return ids.to(self.device), mask.to(self.device)

    def _first_step_logits(self, pairs):
        if self.mode in ("per-review", "fid"):
            ids, mask = self._pad([self._seq(r, d) for q, d in pairs for r in q])
        else:
            ids, mask = self._pad([self._seq(q, d) for q, d in pairs])
        n = len(pairs) if self.mode == "fid" else ids.shape[0]
        start = torch.full((n, 1), self.model.config.decoder_start_token_id, device=self.device)
        if self.mode == "fid":
            hidden = self.model.get_encoder()(input_ids=ids, attention_mask=mask).last_hidden_state
            hidden = hidden.reshape(n, -1, hidden.shape[-1])
            out = self.model(encoder_outputs=(hidden,), attention_mask=mask.reshape(n, -1), decoder_input_ids=start)
        else:
            out = self.model(input_ids=ids, attention_mask=mask, decoder_input_ids=start)
        return out.logits[:, 0]

    def __call__(self, pairs, reduce=True):
        logits = self._first_step_logits(pairs)
        scores = logits[:, self.score_id] if self.rankt5 else logits[:, self.true_id] - logits[:, self.false_id]
        if self.mode == "per-review":
            scores = scores.view(len(pairs), -1)
            return scores.mean(-1) if reduce else scores
        return scores

    def pointwise_loss(self, pairs, labels):
        assert self.mode in ("concat", "flex") and not self.rankt5
        targets = torch.where(labels.bool(), self.true_id, self.false_id).to(self.device)
        return F.cross_entropy(self._first_step_logits(pairs).float(), targets)

    @torch.no_grad()
    def score(self, pairs, batch_size=256):
        self.model.eval()
        if self.mode in ("per-review", "fid"):
            batch_size //= N_REVIEWS
        out = []
        for s in range(0, len(pairs), batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self(pairs[s : s + batch_size], reduce=False).float().cpu())
        return torch.cat(out)
