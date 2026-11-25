import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

N_REVIEWS = 5


class Encoder:
    def __init__(self, name, max_len=512, device="cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device)
        self.max_len = max_len
        self.device = device

    def _pool(self, batch):
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def __call__(self, texts, chunk_size=128):
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_len)
        order = sorted(range(len(texts)), key=lambda i: len(enc["input_ids"][i]))
        parts = []
        for s in range(0, len(order), chunk_size):
            idx = order[s : s + chunk_size]
            batch = self.tokenizer.pad({k: [v[i] for i in idx] for k, v in enc.items()}, return_tensors="pt")
            parts.append(self._pool(batch.to(self.device)))
        out = torch.cat(parts)
        return out[torch.argsort(torch.tensor(order, device=out.device))]

    @torch.no_grad()
    def encode(self, texts, batch_size=256, desc="encode"):
        self.model.eval()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = torch.empty(len(texts), self.model.config.hidden_size, device=self.device)
        for s in tqdm(range(0, len(texts), batch_size), desc=desc):
            idx = order[s : s + batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[idx] = self([texts[i] for i in idx]).float()
        return out

    def encode_groups(self, groups, **kwargs):
        assert all(len(g) == N_REVIEWS for g in groups)
        flat = [t for g in groups for t in g]
        return self.encode(flat, **kwargs).view(len(groups), N_REVIEWS, -1).mean(1)


@torch.no_grad()
def search(queries, docs, k, similarity="dot", batch_size=2048):
    if similarity == "cos":
        queries, docs = F.normalize(queries, dim=-1), F.normalize(docs, dim=-1)
    top = []
    for s in range(0, queries.shape[0], batch_size):
        top.append((queries[s : s + batch_size] @ docs.T).topk(k, dim=1).indices.cpu())
    return torch.cat(top).numpy()
