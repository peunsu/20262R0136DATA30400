# 20262R0136DATA30400
Big Data Analysis (DATA304) - 2026 Fall Final Project

Match a group of five user reviews to the product they describe, returning the top-10 product IDs from a 50,000-item catalog (metric: Recall@10).

## Setup

Tested with Python 3.12, PyTorch 2.11.0 (CUDA 12.8), and an NVIDIA RTX 5090 (32 GB).

```bash
pip install -r requirements.txt
```

The provided data files must be in `data/`: `catalog.json`, `train_gold.json`, `test_queries.json`, and `category_taxonomy.txt`.

## Reproduce

```bash
./run_all.sh
```

The script runs each step in order:

| Step | Command | Output name |
|---|---|---|
| Train/val split (18,000 / 2,000, stratified by category, seed 42) | `python -m scripts.make_split` | `splits/val_query_ids.json` |
| Random baseline | `python -m scripts.run_dummy` | `dummy` |
| BM25 (k1=1.5, b=0.75) | `python -m scripts.run_bm25` | `bm25` |
| Dense retrieval, zero-shot `facebook/contriever-msmarco` | `python -m scripts.run_dense` | `dense_zeroshot` |
| Fine-tuning with learning-to-rank (MultipleNegativesRankingLoss, in-batch negatives) | `python -m scripts.train_ltr` | `models/contriever-ltr` |
| Dense retrieval with the fine-tuned model | `python -m scripts.run_dense --model models/contriever-ltr --name dense_ltr --similarity cos` | `dense_ltr` |
| BM25 + dense hybrid (weighted reciprocal rank fusion) | `python -m scripts.run_hybrid --run-b <run> --name <name>` | `hybrid_zeroshot`, `hybrid_ltr` |

Each run writes:
- a Kaggle submission to `outputs/submissions/<name>.csv`
- its top-200 rankings to `outputs/runs/`
- its validation scores to `results/val_results.csv`

Random seeds are fixed to 42 for Python, NumPy, and PyTorch.
