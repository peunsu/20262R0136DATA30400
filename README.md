# 20262R0136DATA30400
Big Data Analysis (DATA304) - 2026 Fall Final Project

Given five user reviews of one unidentified product, return the ten most likely product IDs, ranked, from a 50,000-item catalog. The metric is Recall@10.

## Final pipeline

```
5 reviews ──► Stage 1: fine-tuned Contriever bi-encoder ──► top 100 products
              (query = mean of the 5 review embeddings,      │
               cosine similarity to product embeddings)      ▼
              Stage 2: RankT5-large Fusion-in-Decoder reranker
              (each review is encoded with the product separately,
               the decoder reads all five; score = logit of <extra_id_10>)
                                                             │
              final rank = weighted RRF of stage-1 rank (0.1) and reranker rank (0.9) ──► top 10
```

- **Stage 1** fine-tunes `facebook/contriever-msmarco` with an in-batch softmax loss (MultipleNegativesRankingLoss: scale 20, cosine similarity), batch 128, lr 1e-4, 5 epochs, warmup 6%.
- **Stage 2** fine-tunes `Soyoung97/RankT5-large` with a listwise softmax loss over 16 candidates per query: the gold product plus 15 negatives sampled from the stage-1 ranks 1–100 of that query. It uses Adafactor with lr 3e-4, weight decay 5e-5, 16 queries per step, and 2 epochs. Inputs are `Query: <review> Document: <product>`, with 256 tokens per review and 512 per input.
- Settings were selected on a 2,000-query validation split (models trained on the other 18,000). The submitted models are retrained with the same recipe on all 20,000 labelled queries.

| System | val R@10 | val R@1 | val MRR | Kaggle public R@10 |
|---|---|---|---|---|
| BM25 (k1 1.5, b 0.75) | 0.3960 | 0.1575 | 0.2372 | 0.40517 |
| Dense retrieval, zero-shot Contriever | 0.3685 | 0.1255 | 0.2068 | 0.39319 |
| Fine-tuned Contriever (learning to rank, stage 1 only) | 0.6660 | 0.3170 | 0.4341 | 0.69785 |
| + RankT5-large FiD reranker (trained on 18k) | 0.7815 | 0.4605 | 0.5708 | 0.82284 |
| + both stages retrained on all 20k (**final**) | – | – | – | **0.82485** |

The final row has no val score because val is part of its training data.

## Setup

Tested on Linux with Python 3.12, PyTorch 2.11.0 (CUDA 12.8), and one NVIDIA RTX 5090 (32 GB).

```bash
pip install -r requirements.txt
```

Put the provided data files in `data/`: `catalog.json`, `train_gold.json`, `test_queries.json`, and `category_taxonomy.txt`.

## Reproduce

```bash
./run_all.sh            # train everything from scratch
./run_all.sh download   # use the trained models from Google Drive
```

Both modes write the final submission to `outputs/submissions/2021170827_final.csv`.

Approximate times on an RTX 5090:

| Step | Time |
|---|---|
| BM25, zero-shot dense retrieval, train/val split | a few minutes |
| Stage-1 training (each of 18k and 20k) | 15 min |
| Stage-2 training, RankT5-large (18k / 20k) | 16.5 h / 18.5 h |
| Stage-2 reranking of val / test (top 100) | 1.3 h / 13 h |

`train` mode takes about 50 h. `download` mode skips training and takes about 15 h, most of it test reranking.

### Trained models (Google Drive)

All four are in [this Drive folder](https://drive.google.com/drive/folders/1R7Y3gA8MjKg2V0nDO5zjKLVqRITYgjIK?usp=sharing).

| Model | Used for | Link |
|---|---|---|
| `contriever-ltr-tuned` | stage 1, trained on 18k (val results, LTR baseline) | [contriever-ltr-tuned.tar](https://drive.google.com/file/d/1bUMQ7atlr89ri-Bb8e_mZ-uiJiHt6JrE/view) |
| `rankt5-large-ltr2-fid` | stage 2, trained on 18k (val results) | [rankt5-large-ltr2-fid.tar](https://drive.google.com/file/d/1FiwboPQsj8FRF-5bWN174W8ed4gUbIW1/view) |
| `contriever-ltr-all` | stage 1, trained on 20k (final submission) | [contriever-ltr-all.tar](https://drive.google.com/file/d/1ESNyASLPWmm7RZ_sV0xGmvf4F_cDTOVT/view) |
| `rankt5-large-ltr2-fid-all` | stage 2, trained on 20k (final submission) | [rankt5-large-ltr2-fid-all.tar](https://drive.google.com/file/d/1Z22bxmiSc5oUbjGNX-isxGH2vu2xQvZ1/view) |

`./run_all.sh download` fetches them with `gdown` into `models/`. To download by hand, extract each `.tar` into `models/` so that `models/<name>/config.json` exists; `run_all.sh` then skips the download.

### Steps

| Step | Command | Output |
|---|---|---|
| Train/val split (18,000 / 2,000, stratified by category, seed 42) | `python -m scripts.make_split` | `splits/val_query_ids.json` |
| Random baseline | `python -m scripts.run_dummy` | `dummy` |
| BM25 | `python -m scripts.run_bm25` | `bm25` |
| Zero-shot dense retrieval | `python -m scripts.run_dense --model facebook/contriever-msmarco --name dense_zeroshot --similarity dot` | `dense_zeroshot` |
| Stage-1 training | `python -m scripts.train_ltr [--full] --out models/<name>` | `models/contriever-ltr-{tuned,all}` |
| Stage-1 retrieval | `python -m scripts.run_dense --model models/<name> --name <run> --similarity cos` | `dense_ltr_{tuned,all}` |
| Negatives for stage 2 (top 200 non-gold products per train query) | `python -m scripts.mine_negatives --model models/<name> [--full] --depth 200 --out <name>` | `outputs/negatives/<name>.json` |
| Stage-2 training | `python -m scripts.train_ce [--full] --negatives <name> --out models/<name>` | `models/rankt5-large-ltr2-fid[-all]` |
| Stage-2 reranking, val (selects depth and stage-1 weight) | `python -m scripts.run_rerank --model <model> --first-stage <run> --name <run> --val-only` | `rankt5_large_ltr2_fid` |
| Stage-2 reranking, test only with fixed settings | `python -m scripts.run_rerank ... --depth 100 --test-only-weight 0.1` | `rankt5_large_ltr2_fid_all` |

`--full` trains on train + val (20k). Each retrieval or reranking run writes:
- its top-200 ranking to `outputs/runs/<run>.{val,test}.json`
- reranker scores to `outputs/ce_scores/`
- a validated Kaggle submission to `outputs/submissions/<run>.csv`
- its val R@1/R@10/R@100/MRR to `results/val_results.csv`

The val row of `dense_ltr_all` is not a real val score, because that model was trained on val.

Training scripts save a checkpoint after every epoch; rerunning the same command resumes from it.

Random seeds are fixed at the start of every script: `random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)`. GPU kernels are not fully deterministic, so retrained models can differ slightly from ours.

## Pretrained models and their training data

Course rules allow a pretrained model only when its training data is documented and contains no Amazon product data.

| Model | Role | Training data |
|---|---|---|
| `facebook/contriever-msmarco` | stage 1 initialization | Contriever: unsupervised contrastive pre-training on Wikipedia and CCNet (Izacard et al., 2022), then fine-tuned on MS MARCO passage ranking |
| `Soyoung97/RankT5-large` | stage 2 initialization | The official RankT5 checkpoint (Zhuang et al., SIGIR 2023) converted to PyTorch: T5 (C4 plus the T5 supervised mixture: GLUE, SuperGLUE, CNN/DM, SQuAD, WMT; Raffel et al., 2020), fine-tuned on MS MARCO passage ranking with a listwise softmax loss |
| `Soyoung97/RankT5-base` | ablations only | Same as RankT5-large, base size |
| `google-t5/t5-base` | ablation only (no ranking pre-training) | T5 pre-training data as above |

## Ablations

All ablations are scored on val with models trained on the 18k train split. Unless stated otherwise, each one changes a single setting of the commands in `run_all.sh`.

| Ablation | Change |
|---|---|
| Reranker without fine-tuning | `run_rerank --model Soyoung97/RankT5-large --name rankt5_large_zs_fid --val-only` |
| Stage 1 replaced by zero-shot Contriever / BM25 | `run_rerank --first-stage dense_zeroshot` / `--first-stage bm25` |
| Reranking depth and stage-1 weight | printed as a grid by every `run_rerank` val run (depths 50 and 100, weights 0.0–0.9) |
| RankT5-base instead of large | `train_ce --base Soyoung97/RankT5-base --micro-queries 3 --out models/rankt5-ltr2-fid` |

These ablations all use RankT5-base:

| Ablation | Change |
|---|---|
| Pointwise loss (sigmoid cross-entropy per candidate) | `train_ce --loss pointwise` |
| Random negatives | `mine_negatives --method random --out random`, then `train_ce --negatives random` |
| Original T5 initialization | `train_ce --base google-t5/t5-base` |
| Concatenated reviews instead of FiD (64 tokens per review) | `train_ce --input-mode concat --review-len 64` and `run_rerank --input-mode concat --review-len 64` |
| Stage-1 hyperparameter grid | `python -m scripts.tune_stage1` (writes `results/tuning_stage1.csv`) |

## LLM usage (GPT-4o mini)

We used GPT-4o mini only for one experiment, and it is not part of the final pipeline. The experiment generated five synthetic reviews per product for products without training reviews, to use as extra training queries. It gave no gain on val or on the public leaderboard.

- Only catalog metadata (title, store, features, description) was sent. No review text was sent.
- `src/llm.py` enforces a hard cap of 1,000 calls in code. 926 calls were used.
- Every call is stored in `llm/`:
  - `llm/calls/NNNN.json`: one file per call, with the full input prompt (system and user messages), parameters, output, finish reason, and token usage.
  - `llm/calls.jsonl`: the call ledger that the cap is counted from.
  - `llm/targets.json`: the products to generate reviews for.
  - `llm/synth_v4.jsonl`: the generated reviews used in the experiment.
  - `llm/synth*_pilot.jsonl`, `llm/synth.jsonl`, `llm/synth_v4_test.jsonl`, and `llm/synth_v5_test.jsonl`: outputs of the prompt pilots.
- To rerun it, set `OPENAI_API_KEY` in the environment or in a `.env` file, then run `python -m scripts.make_synth_targets` and `python -m scripts.gpt_synth --split all --prompt v4 --out synth_v4.jsonl --max-calls <n>`.
- The training scripts take `--synth synth_v4` to add the synthetic queries.

## Repository layout

```
run_all.sh               full pipeline
scripts/                 entry points (python -m scripts.<name>)
  make_split.py          train/val split
  run_dummy.py           random baseline
  run_bm25.py            BM25 retrieval
  run_dense.py           bi-encoder retrieval
  train_ltr.py           stage-1 bi-encoder training
  tune_stage1.py         stage-1 hyperparameter grid
  mine_negatives.py      stage-2 training negatives
  train_ce.py            stage-2 RankT5 training
  run_rerank.py          stage-2 reranking and rank fusion
  make_synth_targets.py  GPT experiment: product list
  gpt_synth.py           GPT experiment: synthetic reviews
src/                     BM25, encoder, RankT5 reranker, data loading, evaluation, submission checks
results/                 val scores, stage-1 grid, Kaggle public scores
splits/                  val query IDs
llm/                     all GPT-4o mini prompts and outputs
notebooks/               provided random baseline
```
